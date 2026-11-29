"""Red-flag candidates from the transcript: a transparent rules engine (no AI model).

For each transcript line, find the rule terms (English, Urdu script, Roman Urdu) and read the
context cues in the same clause (a clause ends at sentence punctuation or a contrast word such
as "lekin"):

- denied ("seene mein dard nahi hai") or hypothetical ("agar seene mein dard ho…") -> no flag;
- otherwise a flag, labelled "uncertain", "past" or "family" when those cues are there.

A term in the patient's own words is a flag. A term in the doctor's question ("seene mein dard
hai?") is a flag only if the patient's next line says yes ("haan", "ji") and doesn't deny it;
the flag then cites both lines. A line the speech recognition wasn't sure of is passed on as
such (the server marks the flag "low audio confidence").

Rules and cues live in rules/red_flags.yaml (a starter list for clinical and native-speaker
review). Misses are worse than extra flags, so ambiguous cues are left out of that list.
"""
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_RULES = Path(__file__).resolve().parent.parent / "rules" / "red_flags.yaml"

# Arabic code points Whisper sometimes writes in Urdu text -> the Urdu letters.
_URDU_LETTERS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ة": "ہ", "ۀ": "ہ"})
# Harakat (zabar, zer, pesh, tashdeed, …) and tatweel.
_DIACRITICS = re.compile(r"[ً-ٰٟـ]")
_SENTENCE_END = re.compile(r"[.!?؟۔\n]+")
_NON_WORD = re.compile(r"[^\w\s']+")
_SPACES = re.compile(r"\s+")
# How far after the doctor's question the patient's "yes" may come.
ANSWER_WINDOW_MS = 20_000


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_URDU_LETTERS)
    text = _DIACRITICS.sub("", text).lower().replace("’", "'")
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def _phrases(by_language: dict[str, list[str]] | list[str] | None) -> list[str]:
    """Normalised phrases, longest first. A trailing * (a word prefix) is kept."""
    words = by_language.values() if isinstance(by_language, dict) else [by_language or []]
    out = set()
    for group in words:
        for p in group:
            p = str(p)
            norm = normalise(p.rstrip("*"))
            if norm:
                out.add(norm + ("*" if p.endswith("*") else ""))
    return sorted(out, key=len, reverse=True)


def _pattern(phrases: list[str]) -> re.Pattern | None:
    if not phrases:
        return None
    # Whole words only (Urdu script included: \w covers its letters); "phool*" = any word starting so.
    alts = [re.escape(p[:-1]) + r"\w*" if p.endswith("*") else re.escape(p) for p in phrases]
    return re.compile(r"(?<!\w)(?:" + "|".join(alts) + r")(?!\w)")


Span = tuple[int, int]


@dataclass
class Near:
    a: re.Pattern
    b: re.Pattern
    within: int  # words apart, at most

    def find(self, clause: str) -> list[Span] | None:
        def at(m: re.Match) -> int:
            return clause.count(" ", 0, m.start())

        bs = list(self.b.finditer(clause))
        for ma in self.a.finditer(clause):
            for mb in bs:
                overlap = ma.start() < mb.end() and mb.start() < ma.end()
                if not overlap and abs(at(ma) - at(mb)) <= self.within:
                    return [ma.span(), mb.span()]
        return None


@dataclass
class Rule:
    id: str
    category: str
    pattern: re.Pattern | None
    near: list[Near] = field(default_factory=list)

    def find(self, clause: str) -> list[Span] | None:
        """Where the rule matches in the clause (the words that triggered it), or None."""
        if self.pattern is not None and (m := self.pattern.search(clause)):
            return [m.span()]
        for near in self.near:
            if spans := near.find(clause):
                return spans
        return None


def _mask(clause: str, spans: list[Span]) -> str:
    """The clause with the trigger words blanked: a "nahi" inside the trigger itself
    ("jeene ko dil nahi karta") doesn't deny it."""
    chars = list(clause)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


@dataclass
class Flag:
    rule_id: str
    category: str
    seg_ids: list[str]
    labels: list[str] = field(default_factory=list)


class RuleEngine:
    def __init__(self, path: Path = DEFAULT_RULES):
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        self.version: str = str(data["version"])
        ctx = data["context"]
        self.cues = {name: _pattern(_phrases(ctx.get(name))) for name in
                     ("negation", "hypothetical", "uncertainty", "historical", "family", "affirmation")}
        terminators = _phrases(ctx.get("terminators"))
        self.terminator = _pattern(terminators)
        self.rules = []
        for r in data["rules"]:
            near = [
                Near(_pattern(_phrases(n["a"])), _pattern(_phrases(n["b"])), int(n.get("within", 4)))
                for n in r.get("near") or []
                if _phrases(n.get("a")) and _phrases(n.get("b"))
            ]
            rule = Rule(r["id"], r["category"], _pattern(_phrases(r.get("terms"))), near)
            if rule.pattern is not None or rule.near:
                self.rules.append(rule)

    def _clauses(self, text: str) -> list[str]:
        """The line cut at sentence ends and contrast words, each piece normalised."""
        out = []
        for sentence in _SENTENCE_END.split(text):
            norm = normalise(sentence)
            if not norm:
                continue
            pieces = self.terminator.split(norm) if self.terminator else [norm]
            out += [p.strip() for p in pieces if p.strip()]
        return out

    def _has(self, cue: str, clause: str) -> bool:
        pattern = self.cues.get(cue)
        return bool(pattern and pattern.search(clause))

    def _negated(self, clause: str) -> bool:
        """A denial in the clause. Uncertainty phrases that contain a "not" ("not sure",
        "pata nahi") are taken out first: they make a statement uncertain, not denied."""
        uncertainty = self.cues.get("uncertainty")
        if uncertainty is not None:
            clause = uncertainty.sub(" ", clause)
        return self._has("negation", clause)

    def _matches(self, text: str) -> list[tuple[Rule, str]]:
        """(rule, its clause with the trigger words blanked) for each rule found in the line,
        once per rule. The blanked clause is what the context cues are read from."""
        found: dict[str, tuple[Rule, str]] = {}
        for clause in self._clauses(text):
            for rule in self.rules:
                if rule.id not in found and (spans := rule.find(clause)):
                    found[rule.id] = (rule, _mask(clause, spans))
        return list(found.values())

    def _labels(self, clause: str) -> list[str]:
        labels = []
        if self._has("uncertainty", clause):
            labels.append("uncertain")
        if self._has("historical", clause):
            labels.append("past")
        if self._has("family", clause):
            labels.append("family")
        return labels

    def find(self, segments: list[dict]) -> list[Flag]:
        """`segments`: transcript lines in time order, each {seg_id, speaker, start_ms, text}."""
        flags: list[Flag] = []
        flagged: set[tuple[str, str]] = set()  # (rule, patient line): once each
        for i, seg in enumerate(segments):
            for rule, clause in self._matches(seg["text"]):
                if self._negated(clause) or self._has("hypothetical", clause):
                    continue
                if seg["speaker"] in ("patient", "unknown"):
                    key = (rule.id, seg["seg_id"])
                    if key not in flagged:
                        flagged.add(key)
                        flags.append(Flag(rule.id, rule.category, [seg["seg_id"]], self._labels(clause)))
                    continue
                # The doctor asked about it: a flag only if the patient's next line says yes.
                answer = next(
                    (s for s in segments[i + 1:] if s["speaker"] != "doctor"
                     and s["start_ms"] - seg["start_ms"] <= ANSWER_WINDOW_MS),
                    None,
                )
                if answer is None:
                    continue
                said = " ".join(self._clauses(answer["text"]))
                if self._has("affirmation", said) and not self._negated(said):
                    key = (rule.id, answer["seg_id"])
                    if key not in flagged:
                        flagged.add(key)
                        flags.append(Flag(rule.id, rule.category, [seg["seg_id"], answer["seg_id"]], self._labels(said)))
        return flags
