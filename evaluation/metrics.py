"""The measurements: speech to text, draft notes and red flags, for one case at a time. Every
function takes plain data (the case and what the scribe produced), so it's tested without models.

Speech to text compares the whole consultation, not line by line (the AI splits lines
differently from the annotator). With one channel per speaker, each speaker's speech is compared
on its own and the errors added up: comparing one time-ordered stream would count every line the
AI put in a different order (its time stamps drift over silences) as deleted and inserted. A
mono recording is compared as one stream.

To say which reference line an AI line transcribes (for "speaker right" and a red flag's line),
lines are matched on their words, not their time stamps (see match_lines).

Notes are scored two ways:
- automatically, as an estimate: a reference fact counts as found when a note line (any field)
  contains most of its words and all of its numbers. Cross-language paraphrase fools this both
  ways, so it's only a guide;
- by a person, from the marking sheets (score.py writes them): the real figures.

Red flags are scored per category per consultation, as the doctor sees them (one alert per
category): a category is a positive when a "current" statement of it was labelled. A flag on a
category that was only denied, hypothetical, past or a family member's is a false alarm on a trap.
"""
from collections import Counter

import numpy as np

from .text import NEGATION_CUES, letters_by_script, normalise, numbers_in, words

DOCTOR_ONLY = {"assessment", "plan", "follow_up"}
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "at", "by", "from", "as", "is", "are", "was",
    "were", "be", "been", "has", "have", "had", "it", "its", "this", "that", "these", "those", "he", "she", "they",
    "his", "her", "their", "patient", "patients", "doctor", "reports", "reported", "says", "said", "states", "stated",
    "mentions", "mentioned", "also", "since", "about", "which", "who", "there", "when", "then", "than", "into", "per",
}
NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())} | {
    "fifteen": "15", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100", "single": "1", "once": "1", "twice": "2"}
# Number words in what was said (Roman Urdu and Urdu script), for checking a note's numbers
# against the transcript lines it cites ("do din" supports "2 days").
SPOKEN_NUMBERS = NUMBER_WORDS | {
    "ek": "1", "do": "2", "teen": "3", "char": "4", "chaar": "4", "paanch": "5", "panch": "5", "chhe": "6", "che": "6",
    "chay": "6", "saat": "7", "aath": "8", "nau": "9", "das": "10", "gyarah": "11", "barah": "12", "pandrah": "15",
    "bees": "20", "tees": "30", "chalees": "40", "pachas": "50", "pachaas": "50", "sau": "100",
    "ایک": "1", "دو": "2", "تین": "3", "چار": "4", "پانچ": "5", "چھ": "6", "سات": "7", "آٹھ": "8", "نو": "9",
    "دس": "10", "بیس": "20", "تیس": "30", "چالیس": "40", "پچاس": "50", "سو": "100",
}
FACT_MATCH = 0.6  # share of a fact's content words a note line must contain to count as found
OVERLAP_TOLERANCE_MS = 500
MATCH_WINDOW_MS = 30_000  # how far apart in time an AI line and the reference line it transcribes may be
MATCH_SHARE = 0.5  # share of an AI line's words a reference line must hold to be the line it transcribes


# ---- edit distances

def word_errors(ref: list[str], hyp: list[str]) -> dict:
    """Substitutions, deletions and insertions turning `ref` into `hyp` (Levenshtein, with the
    operations counted on one optimal path)."""
    n, m = len(ref), len(hyp)
    if n == 0 or m == 0:
        return {"ref": n, "sub": 0, "del": n, "ins": m}
    prev = list(range(m + 1))
    back = [bytearray(m + 1) for _ in range(n + 1)]  # 0 diag, 1 up (deletion), 2 left (insertion)
    for j in range(1, m + 1):
        back[0][j] = 2
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        back[i][0] = 1
        r = ref[i - 1]
        for j in range(1, m + 1):
            diag = prev[j - 1] + (r != hyp[j - 1])
            up = prev[j] + 1
            left = cur[j - 1] + 1
            if diag <= up and diag <= left:
                cur[j], back[i][j] = diag, 0
            elif up <= left:
                cur[j], back[i][j] = up, 1
            else:
                cur[j], back[i][j] = left, 2
        prev = cur
    sub = dele = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        step = back[i][j]
        if step == 0:
            sub += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif step == 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return {"ref": n, "sub": sub, "del": dele, "ins": ins}


def edit_distance(a: str, b: str) -> int:
    """Character edit distance, one numpy row at a time (long transcripts: tens of thousands of
    characters). Insertions within a row are a running minimum: cur[j] = min_k(tmp[k] + j - k)."""
    if not a or not b:
        return max(len(a), len(b))
    aa = np.frombuffer(a.encode("utf-32-le"), dtype=np.uint32)
    bb = np.frombuffer(b.encode("utf-32-le"), dtype=np.uint32)
    m = len(bb)
    idx = np.arange(m + 1, dtype=np.int64)
    prev = idx.copy()
    for i, ch in enumerate(aa, 1):
        tmp = np.empty(m + 1, dtype=np.int64)
        tmp[0] = i
        tmp[1:] = np.minimum(prev[1:] + 1, prev[:-1] + (bb != ch))
        prev = np.minimum.accumulate(tmp - idx) + idx
    return int(prev[-1])


def _rate(errors: int, total: int) -> float | None:
    return round(errors / total, 4) if total else None


# ---- speech to text

def _overlap(a_start, a_end, b_start, b_end, tol=0) -> int:
    return max(0, min(a_end + tol, b_end + tol) - max(a_start - tol, b_start - tol))


def match_lines(ref_lines: list[dict], hyp_lines: list[dict]) -> list[int | None]:
    """For each AI line, the index of the reference line it transcribes: the one (within
    MATCH_WINDOW_MS, when both are timed) holding the largest share of its words, if at least
    MATCH_SHARE; None if no reference line does (an invented line, or one in another script).
    Words, not time stamps: Whisper's time stamps drift over long silences, so a line can
    "overlap" several things that were said."""
    ref_words = [Counter(words(r["text"], True)) for r in ref_lines]
    out: list[int | None] = []
    for h in hyp_lines:
        hw = Counter(words(h["text"], True))
        n = sum(hw.values())
        best, best_key = None, (0.0, 0)
        for i, r in enumerate(ref_lines):
            timed = r.get("start_ms") is not None and h.get("start_ms") is not None
            if timed and not (r["start_ms"] - MATCH_WINDOW_MS < h["end_ms"] and h["start_ms"] < r["end_ms"] + MATCH_WINDOW_MS):
                continue
            share = sum(min(c, ref_words[i][w]) for w, c in hw.items()) / n if n else 0.0
            key = (share, _overlap(h["start_ms"], h["end_ms"], r["start_ms"], r["end_ms"]) if timed else 0)
            if key > best_key:
                best, best_key = i, key
        out.append(best if best_key[0] >= MATCH_SHARE else None)
    return out


def _clipped_recall(ref_tokens: list[str], hyp_tokens: list[str], wanted) -> tuple[int, int]:
    """(found, total) for the tokens in `wanted`: each reference occurrence found at most once."""
    total = found = 0
    hyp_counts: dict[str, int] = {}
    for t in hyp_tokens:
        if t in wanted:
            hyp_counts[t] = hyp_counts.get(t, 0) + 1
    for t in ref_tokens:
        if t in wanted:
            total += 1
            if hyp_counts.get(t, 0) > 0:
                hyp_counts[t] -= 1
                found += 1
    return found, total


def _phrase_count(tokens: list[str], phrase: list[str]) -> int:
    k = len(phrase)
    return sum(tokens[i:i + k] == phrase for i in range(len(tokens) - k + 1)) if k else 0


def asr_scores(ref_lines: list[dict], hyp_lines: list[dict], key_terms: list[str] | None = None) -> dict:
    """ref_lines / hyp_lines: [{speaker, text, start_ms, end_ms}], in time order (start_ms may be
    None in the reference: then the time-based measures are left out)."""
    out: dict = {}
    ref_all = " ".join(r["text"] for r in ref_lines)
    hyp_all = " ".join(h["text"] for h in hyp_lines)
    stereo = bool(hyp_lines) and {h["speaker"] for h in hyp_lines} <= {"doctor", "patient"}  # one channel per speaker
    if stereo:
        streams = [(sp, " ".join(x["text"] for x in ref_lines if x["speaker"] == sp),
                    " ".join(x["text"] for x in hyp_lines if x["speaker"] == sp)) for sp in ("doctor", "patient")]
    else:
        streams = [(None, ref_all, hyp_all)]
    out["per_speaker"] = {}
    for lenient in (False, True):
        total = {"ref": 0, "sub": 0, "del": 0, "ins": 0}
        for sp, r, h in streams:
            e = word_errors(words(r, lenient), words(h, lenient))
            total = {k: total[k] + e[k] for k in total}
            if sp and not lenient:
                out["per_speaker"][sp] = {**e, "wer": _rate(e["sub"] + e["del"] + e["ins"], e["ref"])}
        out["lenient" if lenient else "all"] = {**total, "wer": _rate(total["sub"] + total["del"] + total["ins"], total["ref"])}
    chars = errors = 0
    for _, r, h in streams:
        rc, hc = normalise(r).replace(" ", ""), normalise(h).replace(" ", "")
        chars += len(rc)
        errors += edit_distance(rc, hc)
    out["all"].update(chars=chars, char_errors=errors, cer=_rate(errors, chars))

    ref_tok, hyp_tok = words(ref_all), words(hyp_all)
    found, total = _clipped_recall(ref_tok, hyp_tok, NEGATION_CUES)
    out["negation"] = {"found": found, "total": total, "recall": _rate(found, total)}
    terms = {"found": 0, "total": 0, "missed": []}
    for term in key_terms or []:
        phrase = words(term)
        want, got = _phrase_count(ref_tok, phrase), _phrase_count(hyp_tok, phrase)
        terms["total"] += want
        terms["found"] += min(want, got)
        if want > got:
            terms["missed"].append(term)
    terms["recall"] = _rate(terms["found"], terms["total"])
    out["key_terms"] = terms

    scripts = letters_by_script(hyp_all)
    letters = sum(scripts.values())
    out["hindi_script_share"] = _rate(scripts["devanagari"], letters)
    out["lines"] = len(hyp_lines)
    out["low_confidence_lines"] = sum(bool(h.get("low_confidence")) for h in hyp_lines)

    timed = ref_lines and all(r.get("start_ms") is not None for r in ref_lines)
    if timed and hyp_lines:
        # An invented line: matches no reference line's words and overlaps nothing said.
        nobody = agree = attributed = 0
        for h, m in zip(hyp_lines, match_lines(ref_lines, hyp_lines)):
            if m is None:
                if not any(_overlap(h["start_ms"], h["end_ms"], r["start_ms"], r["end_ms"], OVERLAP_TOLERANCE_MS)
                           for r in ref_lines):
                    nobody += 1
            elif h["speaker"] in ("doctor", "patient"):
                n = len(words(h["text"]))
                attributed += n
                agree += n if ref_lines[m]["speaker"] == h["speaker"] else 0
        out["lines_where_nobody_spoke"] = nobody
        out["speaker_right"] = _rate(agree, attributed)
    return out


# ---- draft notes

def _with_digits(text: str, spoken: bool = False) -> str:
    """Number words as digits ("two days" -> "2 days"; with `spoken`, also Roman-Urdu and Urdu
    ones: "do din" -> "2 din"), so facts, notes and transcript lines compare."""
    table = SPOKEN_NUMBERS if spoken else NUMBER_WORDS
    return " ".join(table.get(w, w) for w in words(text))


def content_words(text: str) -> list[str]:
    out = []
    for w in words(_with_digits(text)):
        if w in STOPWORDS or (len(w) < 3 and not w.isdigit()):
            continue
        out.append(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def fact_match(fact: str, line: str) -> float:
    """How well a note line covers a reference fact: the share of the fact's content words in
    the line; 0 if a number in the fact is missing from the line."""
    want = content_words(fact)
    if not want:
        return 0.0
    if not numbers_in(_with_digits(fact)) <= numbers_in(_with_digits(line)):
        return 0.0
    have = set(content_words(line))
    return sum(w in have for w in want) / len(want)


def note_scores(facts: list[dict], items: list[dict], segments: list[dict]) -> dict:
    """facts: [{field, fact, critical}]; items: the AI's lines [{field, text, seg_ids}];
    segments: the transcript the notes cite [{seg_id, speaker, text}]."""
    by_id = {s["seg_id"]: s for s in segments}
    lines = [i for i in items if i["field"] != "summary"]
    matched = []
    for f in facts:
        best, best_score = None, 0.0
        for line in lines:
            s = fact_match(f["fact"], line["text"])
            if s > best_score:
                best, best_score = line, s
        found = best_score >= FACT_MATCH
        matched.append({**f, "auto_found": found, "best_line": best["text"] if best else "",
                        "best_field": best["field"] if best else "", "score": round(best_score, 2)})
    checked = []
    for item in items:
        cited = [by_id[i] for i in item.get("seg_ids", []) if i in by_id]
        issues = []
        if not item.get("seg_ids"):
            issues.append("no citation")
        elif len(cited) != len(item["seg_ids"]):
            issues.append("cites a line that doesn't exist")
        if item["field"] in DOCTOR_ONLY and not any(c["speaker"] == "doctor" for c in cited):
            issues.append("doctor-only field without a doctor line")
        said = set().union(*(numbers_in(_with_digits(c["text"], spoken=True)) for c in cited)) if cited else set()
        loose = numbers_in(_with_digits(item["text"])) - said if cited else set()
        if loose:
            issues.append("number not in the cited lines: " + ", ".join(sorted(loose)))
        checked.append({**item, "cited_text": " | ".join(f"[{c['seg_id']}] {c['text']}" for c in cited), "issues": issues})
    ref_fields = {f["field"] for f in facts}
    invented = [i for i in checked if i["field"] != "summary" and i["field"] not in ref_fields]
    crit = [m for m in matched if m["critical"]]
    return {
        "facts": len(facts),
        "auto_found": sum(m["auto_found"] for m in matched),
        "auto_recall": _rate(sum(m["auto_found"] for m in matched), len(facts)),
        "critical": len(crit),
        "critical_auto_found": sum(m["auto_found"] for m in crit),
        "lines": len(items),
        "lines_by_field": {f: sum(i["field"] == f for i in items) for f in dict.fromkeys(i["field"] for i in items)},
        "lines_with_issues": sum(bool(c["issues"]) for c in checked),
        "lines_in_fields_not_discussed": len(invented),
        "matched": matched,
        "checked": checked,
    }


# ---- red flags

def flag_scores(labels: list[dict], predicted: dict[str, list[dict]]) -> dict:
    """labels: [{category, context, seg_id}]; predicted: {source: [{category, seg_ids}]}, source
    = rules | ai | combined. Per source: caught, missed, false alarms (on a trap or unlabelled),
    and whether a caught flag cites one of the labelled lines (when seg ids are comparable)."""
    positives = {lab["category"] for lab in labels if lab["context"] == "current"}
    traps = {lab["category"]: lab["context"] for lab in labels if lab["context"] != "current" and lab["category"] not in positives}
    current_lines = {}
    for lab in labels:
        if lab["context"] == "current":
            current_lines.setdefault(lab["category"], set()).add(lab["seg_id"])
    out = {"positives": sorted(positives), "traps": traps}
    for source, flags in predicted.items():
        got = {}
        for f in flags:
            got.setdefault(f["category"], set()).update(f.get("seg_ids") or [])
        caught = sorted(positives & set(got))
        out[source] = {
            "caught": caught,
            "missed": sorted(positives - set(got)),
            "false_on_trap": sorted(c for c in got if c in traps),
            "false_unlabelled": sorted(c for c in got if c not in positives and c not in traps),
            "right_line": sorted(c for c in caught if got[c] & current_lines.get(c, set())),
        }
    return out
