"""Score a run of the scribe (evaluation/run.py) against the evaluation set's references.

    python -m evaluation.score CASES_DIR runs/2026-12-06-baseline --backend ../medconnect-backend

Writes into the run's folder:
- report.md: the results, overall and per language condition (en / ur / mixed);
- metrics.json: the same figures, for evaluation/compare.py;
- mark_facts.csv and mark_lines.csv: sheets for a person to mark (open them in Excel or
  LibreOffice). In mark_facts.csv say for each reference fact whether the notes contain it; in
  mark_lines.csv whether the transcript lines a note line cites support it (yes / partly / no).
  Score again afterwards: the marked figures replace the automatic estimates in the report. Marks
  are kept when the sheets are written again (rows are matched on case, field and text).

Red flags: --backend points at medconnect-backend so the server's own red-flag rules run on the
transcript (as they do during a call), alone and together with the AI model's suggestions (the
doctor sees both). Without it only the AI model's suggestions are scored. --backend also runs the
server's medicine / number check on every note line ("server warns: …" in mark_lines.csv, and
how many lines it warns about in the report): marked lines then show how often its warnings
were right. Run this with a Python
that has the backend's packages (e.g. medconnect-backend/venv/bin/python); scoring needs no
models.
"""
import argparse
import csv
import json
import os
import statistics
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .cases import Case, CaseError, load_cases
from .metrics import asr_scores, flag_scores, match_lines, note_scores

PERSON = {"yes": 1.0, "y": 1.0, "partly": 0.5, "partial": 0.5, "p": 0.5, "no": 0.0, "n": 0.0}
FACT_SHEET, LINE_SHEET = "mark_facts.csv", "mark_lines.csv"
FACT_COLUMNS = ["case", "condition", "field", "fact", "critical", "found_automatically", "closest_note_line", "found_by_person"]
LINE_COLUMNS = ["case", "condition", "field", "note_line", "cited_lines", "automatic_issues", "supported_by_person"]
SOURCES = ("rules", "ai", "combined")


# ---- the server's red-flag rules

@contextmanager
def _in_folder(folder: str):
    before = os.getcwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(before)


class RulesEngine:
    """medconnect-backend's transcript analysis, imported from its folder."""

    def __init__(self, backend: Path):
        backend = backend.resolve()
        if not (backend / "app" / "services" / "clinical" / "analysis.py").exists():
            raise SystemExit(f"--backend: {backend} isn't the medconnect-backend folder")
        sys.path.insert(0, str(backend))
        # The backend's settings are required at import but unused here; no .env is read.
        for key, value in {"DB_URL": "postgresql+asyncpg://scoring:unused@localhost/unused", "JWT_SECRET": "scoring-only",
                           "LIVEKIT_API_KEY": "unused", "LIVEKIT_API_SECRET": "unused", "LIVEKIT_URL": "ws://localhost"}.items():
            os.environ.setdefault(key, value)
        with tempfile.TemporaryDirectory() as empty, _in_folder(empty):
            try:
                from app.services.clinical import analysis, red_flags
                try:
                    from app.services import scribe_check
                    scribe_check.unverified_terms("", [])  # (loads its lists inside the empty folder)
                except ImportError:  # (a backend from before the check)
                    scribe_check = None
            except ImportError as e:
                raise SystemExit(f"--backend: can't load the backend's rules ({e}). Run with the backend's Python "
                                 f"(medconnect-backend/venv/bin/python).") from None
        self.analysis = analysis
        self.scribe_check = scribe_check
        self.rules = red_flags.load()
        self.version = self.rules.version

    def categories(self) -> set[str]:
        return set(self.rules.categories())

    def unverified(self, text: str, cited: list[str]) -> list[str] | None:
        """The server's warning for a note line (None if this backend hasn't the check)."""
        return self.scribe_check.unverified_terms(text, cited) if self.scribe_check else None

    def flags(self, segments: list[dict], ai_flags: list[dict] | None = None) -> list[dict]:
        result = self.analysis.analyse(segments, None, ai_flags=ai_flags or [])
        return [{"category": a.key.split(":")[-1], "seg_ids": list(a.seg_ids)}
                for a in result.alerts if a.kind == "red_flag" and not a.key.startswith("red_flag:combo:")]


# ---- marking sheets

def _sheet_marks(path: Path, key_columns: list[str], mark_column: str) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {tuple(row.get(k, "") for k in key_columns): (row.get(mark_column) or "").strip()
                for row in csv.DictReader(f)}


def _write_sheet(path: Path, columns: list[str], rows: list[dict]) -> bool:
    try:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            w.writerows(rows)
        return True
    except PermissionError:  # (open in Excel)
        print(f"Couldn't rewrite {path.name} (open in another program?): its marks were still read.")
        return False


def _person(value: str) -> float | None:
    return PERSON.get(value.strip().lower()) if value else None


# ---- aggregation

def _rate(n, d):
    return round(n / d, 4) if d else None


def _median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 3) if values else None


def aggregate_asr(per_case: list[dict]) -> dict | None:
    rows = [c["asr"] for c in per_case if c.get("asr")]
    if not rows:
        return None
    s = lambda path: sum(_get(r, path) or 0 for r in rows)  # noqa: E731
    errors = s("all.sub") + s("all.del") + s("all.ins")
    lenient = s("lenient.sub") + s("lenient.del") + s("lenient.ins")
    timed = [r for r in rows if "lines_where_nobody_spoke" in r]
    return {
        "cases": len(rows),
        "words": s("all.ref"),
        "wer": _rate(errors, s("all.ref")),
        "substitutions": s("all.sub"), "deletions": s("all.del"), "insertions": s("all.ins"),
        "wer_lenient": _rate(lenient, s("lenient.ref")),
        "cer": _rate(s("all.char_errors"), s("all.chars")),
        "doctor_wer": _rate(sum(_ws(r, "doctor") for r in rows), sum(_wr(r, "doctor") for r in rows)),
        "patient_wer": _rate(sum(_ws(r, "patient") for r in rows), sum(_wr(r, "patient") for r in rows)),
        "negation_recall": _rate(s("negation.found"), s("negation.total")),
        "negation_words": s("negation.total"),
        "key_term_recall": _rate(s("key_terms.found"), s("key_terms.total")),
        "key_terms": s("key_terms.total"),
        "hindi_script_share": _median([r.get("hindi_script_share") for r in rows]),
        "lines": s("lines"),
        "lines_where_nobody_spoke": sum(r["lines_where_nobody_spoke"] for r in timed) if timed else None,
        "speaker_right": _median([r.get("speaker_right") for r in timed]),
        "low_confidence_lines": s("low_confidence_lines"),
    }


def _get(d, path):
    for p in path.split("."):
        d = d.get(p) if isinstance(d, dict) else None
    return d


def _ws(r, sp):
    e = r.get("per_speaker", {}).get(sp)
    return e["sub"] + e["del"] + e["ins"] if e else 0


def _wr(r, sp):
    e = r.get("per_speaker", {}).get(sp)
    return e["ref"] if e else 0


def aggregate_notes(per_case: list[dict]) -> dict | None:
    rows = [c["notes"] for c in per_case if c.get("notes")]
    if not rows:
        return None
    fact_marks = [m for r in rows for m in r["fact_marks"] if m is not None]
    crit_marks = [m for r in rows for m in r["critical_marks"] if m is not None]
    line_marks = [m for r in rows for m in r["line_marks"] if m is not None]
    facts = sum(r["facts"] for r in rows)
    return {
        "cases": len(rows),
        "facts": facts,
        "auto_recall": _rate(sum(r["auto_found"] for r in rows), facts),
        "critical": sum(r["critical"] for r in rows),
        "critical_auto_recall": _rate(sum(r["critical_auto_found"] for r in rows), sum(r["critical"] for r in rows)),
        "person_marked_facts": len(fact_marks),
        "person_recall": _rate(sum(fact_marks), len(fact_marks)),
        "person_critical_recall": _rate(sum(crit_marks), len(crit_marks)),
        "lines": sum(r["lines"] for r in rows),
        "lines_with_issues": sum(r["lines_with_issues"] for r in rows),
        "lines_server_warns": (sum(r["lines_server_warns"] for r in rows)
                               if all(r.get("lines_server_warns") is not None for r in rows) else None),
        "lines_in_fields_not_discussed": sum(r["lines_in_fields_not_discussed"] for r in rows),
        "person_marked_lines": len(line_marks),
        "person_supported": _rate(sum(line_marks), len(line_marks)),
    }


def aggregate_flags(per_case: list[dict]) -> dict | None:
    rows = [(c["case"], c["flags"]) for c in per_case if c.get("flags")]
    if not rows:
        return None
    out = {}
    for source in SOURCES:
        have = [(cid, f, f[source]) for cid, f in rows if source in f]
        if not have:
            continue
        positives = sum(len(r["caught"]) + len(r["missed"]) for _, _, r in have)
        caught = sum(len(r["caught"]) for _, _, r in have)
        traps = sum(len(r["false_on_trap"]) for _, _, r in have)
        other = sum(len(r["false_unlabelled"]) for _, _, r in have)
        out[source] = {
            "positives": positives, "caught": caught, "recall": _rate(caught, positives),
            "false_on_trap": traps, "false_unlabelled": other, "precision": _rate(caught, caught + traps + other),
            "right_line": _rate(sum(len(r["right_line"]) for _, _, r in have), caught),
            "missed": [f"{cid}: {c}" for cid, _, r in have for c in r["missed"]],
            "false_alarms": [f"{cid}: {c} ({f['traps'].get(c, 'not labelled')})"
                             for cid, f, r in have for c in r["false_on_trap"] + r["false_unlabelled"]],
        }
    categories: dict[str, dict] = {}
    for _, f in rows:
        for c in f["positives"]:
            row = categories.setdefault(c, {"positives": 0, **{s: 0 for s in SOURCES if s in f}})
            row["positives"] += 1
            for s in SOURCES:
                if s in f and c in f[s]["caught"]:
                    row[s] = row.get(s, 0) + 1
    out["by_category"] = dict(sorted(categories.items()))
    return out


def speed(per_case: list[dict]) -> dict:
    t = [c["timings"] for c in per_case]
    audio = sum(x.get("audio_s") or 0 for x in t)
    return {
        "audio_minutes": round(audio / 60, 1),
        "speech_x_real_time_median": _median([x.get("speech_x_real_time") for x in t]),
        "speech_x_real_time_max": max((x["speech_x_real_time"] for x in t if x.get("speech_x_real_time") is not None), default=None),
        "notes_seconds_median": _median([x.get("notes_s") for x in t]),
        "notes_seconds_max": max((x["notes_s"] for x in t if x.get("notes_s") is not None), default=None),
        "flags_seconds_median": _median([x.get("flags_s") for x in t]),
        "peak_memory_mb": max((c["peak_memory_mb"] for c in per_case if c.get("peak_memory_mb")), default=None),
    }


# ---- one case

def _ref_ids_for(hyp_ids: list[str], hyp: dict, matched: dict, case: Case) -> list[str]:
    """The reference lines a flag's cited (AI-transcript) lines transcribe: matched on words
    (metrics.match_lines); a line that matches none falls back to the lines it overlaps in time."""
    out = []
    for i in hyp_ids:
        h = hyp.get(i)
        if not h:
            continue
        if matched.get(i) is not None:
            out.append(case.transcript[matched[i]].seg_id)
        elif case.timed:
            out += [r.seg_id for r in case.transcript
                    if r.start_ms < h["end_ms"] + 500 and h["start_ms"] - 500 < r.end_ms]
    return sorted(set(out))


def score_case(case: Case, result: dict, engine: RulesEngine | None, fact_marks: dict, line_marks: dict) -> tuple[dict, list, list]:
    segments = result.get("segments") or []
    from_reference = result.get("transcript_source") == "reference"
    out = {"case": case.id, "condition": case.condition, "timings": result.get("timings", {}),
           "peak_memory_mb": result.get("peak_memory_mb"), "problems": result.get("problems", [])}
    ref_lines = [{"speaker": r.speaker, "text": r.text, "start_ms": r.start_ms, "end_ms": r.end_ms} for r in case.transcript]
    if not from_reference and segments:
        out["asr"] = asr_scores(ref_lines, segments, case.key_terms)

    fact_rows, line_rows = [], []
    if result.get("notes_done"):
        facts = [{"field": f.field, "fact": f.fact, "critical": f.critical} for f in case.facts]
        n = note_scores(facts, result.get("items", []), segments)
        text_of = {s["seg_id"]: s["text"] for s in segments}
        n["lines_server_warns"] = None
        if engine is not None and engine.scribe_check is not None:
            n["lines_server_warns"] = 0
            for c in n["checked"]:
                warned = engine.unverified(c["text"], [text_of[i] for i in c.get("seg_ids", []) if i in text_of])
                if warned:
                    c["issues"].append("server warns: " + ", ".join(warned))
                    n["lines_server_warns"] += 1
        fm, cm, lm = [], [], []
        for m in n.pop("matched"):
            key = (case.id, m["field"], m["fact"])
            mark = fact_marks.get(key, "")
            fact_rows.append({"case": case.id, "condition": case.condition, "field": m["field"], "fact": m["fact"],
                              "critical": "yes" if m["critical"] else "", "found_automatically": "yes" if m["auto_found"] else "no",
                              "closest_note_line": m["best_line"], "found_by_person": mark})
            fm.append(_person(mark))
            if m["critical"]:
                cm.append(_person(mark))
        for c in n.pop("checked"):
            key = (case.id, c["field"], c["text"])
            mark = line_marks.get(key, "")
            line_rows.append({"case": case.id, "condition": case.condition, "field": c["field"], "note_line": c["text"],
                              "cited_lines": c["cited_text"], "automatic_issues": "; ".join(c["issues"]), "supported_by_person": mark})
            lm.append(_person(mark))
        out["notes"] = {**n, "fact_marks": fm, "critical_marks": cm, "line_marks": lm}

    if result.get("flags_done") or engine is not None:
        hyp = {s["seg_id"]: s for s in segments}
        matched = {} if from_reference else {s["seg_id"]: m for s, m in zip(segments, match_lines(ref_lines, segments))}

        def to_ref(flags):
            if from_reference:
                return flags
            return [{"category": f["category"], "seg_ids": _ref_ids_for(f["seg_ids"], hyp, matched, case)} for f in flags]

        ai_raw = result.get("ai_flags", [])
        predicted = {}
        if engine is not None:
            predicted["rules"] = to_ref(engine.flags(segments))
            if result.get("flags_done"):
                predicted["combined"] = to_ref(engine.flags(segments, ai_raw))
        if result.get("flags_done"):
            predicted["ai"] = to_ref([{"category": f["rule_id"], "seg_ids": f.get("seg_ids", [])} for f in ai_raw])
        labels = [{"category": f.category, "context": f.context, "seg_id": f.seg_id} for f in case.flags]
        out["flags"] = flag_scores(labels, predicted)
    return out, fact_rows, line_rows


# ---- the report

def _pct(v):
    return "—" if v is None else f"{100 * v:.1f}%"


def _num(v):
    return "—" if v is None else str(v)


def report(name: str, config: dict, groups: dict, flags: dict | None, spd: dict, per_case: list[dict], rules_version) -> str:
    st = config.get("settings", {})
    lines = [f"# Scribe evaluation: {name}", ""]
    lines += [
        f"- Transcript: **{'the annotator’s (reference)' if st.get('transcript') == 'reference' else 'speech to text'}**"
        + (f", {st.get('asr_mode')} mode, model `{st.get('asr_model')}`" if st.get("transcript") == "asr" else ""),
        f"- Note model: `{st.get('note_model')}` (context {st.get('note_context')} tokens)",
        f"- Red-flag rules: {rules_version or 'not run (no --backend)'}",
        f"- Worker version: {config.get('worker_commit')}; machine: {config.get('machine', {}).get('system')}, "
        f"{config.get('machine', {}).get('threads')} threads",
        f"- Cases: {', '.join(f'{k} {v}' for k, v in _counts(per_case).items())}",
        "",
        "Simulated consultations. Small numbers: read differences of a few cases as noise, not as findings.",
        "",
    ]
    conditions = [c for c in ("all", "en", "ur", "mixed") if c in groups]
    if any(groups[c]["asr"] for c in conditions):
        lines += ["## Speech to text", "",
                  "| Condition | Cases | Words | WER | WER (lenient spelling) | CER | Doctor WER | Patient WER | Negation words kept | Key terms heard | Hindi script | Lines where nobody spoke | Speaker right |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in conditions:
            a = groups[c]["asr"]
            if a:
                lines.append(f"| {c} | {a['cases']} | {a['words']} | {_pct(a['wer'])} | {_pct(a['wer_lenient'])} | {_pct(a['cer'])} | "
                             f"{_pct(a['doctor_wer'])} | {_pct(a['patient_wer'])} | {_pct(a['negation_recall'])} of {a['negation_words']} | "
                             f"{_pct(a['key_term_recall'])} of {a['key_terms']} | {_pct(a['hindi_script_share'])} | "
                             f"{_num(a['lines_where_nobody_spoke'])} of {a['lines']} | {_pct(a['speaker_right'])} |")
        lines += ["", "WER/CER: word/character errors per reference word/character (lower is better). Negation words kept: "
                  "no / nahi / نہیں … in the reference that the AI also wrote; a lost one turns \"no chest pain\" into \"chest pain\".", ""]
    if any(groups[c]["notes"] for c in conditions):
        lines += ["## Draft notes", "",
                  "| Condition | Cases | Reference facts | Found (automatic estimate) | Critical found (automatic) | Found (marked by a person) | Note lines | Lines with automatic issues | Lines the server warns about | Lines in fields nobody discussed | Supported (marked by a person) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in conditions:
            n = groups[c]["notes"]
            if n:
                person = f"{_pct(n['person_recall'])} of {n['person_marked_facts']} marked" if n["person_marked_facts"] else "not marked yet"
                supported = f"{_pct(n['person_supported'])} of {n['person_marked_lines']} marked" if n["person_marked_lines"] else "not marked yet"
                lines.append(f"| {c} | {n['cases']} | {n['facts']} | {_pct(n['auto_recall'])} | {_pct(n['critical_auto_recall'])} of {n['critical']} | "
                             f"{person} | {n['lines']} | {n['lines_with_issues']} | {_num(n.get('lines_server_warns'))} | "
                             f"{n['lines_in_fields_not_discussed']} | {supported} |")
        lines += ["", f"Mark `{FACT_SHEET}` and `{LINE_SHEET}` (yes / partly / no) and score again for the real figures; "
                  "the automatic estimate only checks words and numbers.", ""]
    if flags:
        lines += ["## Red flags", "",
                  "| Found by | Labelled red flags | Caught | Recall | False alarms on denied / hypothetical / past / family | Other false alarms | Precision | Cites the right line |",
                  "|---|---|---|---|---|---|---|---|"]
        names = {"rules": "Server rules", "ai": "AI model alone", "combined": "What the doctor sees (both)"}
        for s in SOURCES:
            if s in flags:
                f = flags[s]
                lines.append(f"| {names[s]} | {f['positives']} | {f['caught']} | {_pct(f['recall'])} | {f['false_on_trap']} | "
                             f"{f['false_unlabelled']} | {_pct(f['precision'])} | {_pct(f['right_line'])} |")
        if flags.get("by_category"):
            present = [s for s in SOURCES if s in flags]
            lines += ["", "| Category | Labelled | " + " | ".join(names[s] for s in present) + " |", "|---|---|" + "---|" * len(present)]
            for cat, row in flags["by_category"].items():
                lines.append(f"| {cat} | {row['positives']} | " + " | ".join(str(row.get(s, 0)) for s in present) + " |")
        for s in SOURCES:
            if s in flags and (flags[s]["missed"] or flags[s]["false_alarms"]):
                lines += ["", f"**{names[s]}**: missed " + (", ".join(flags[s]["missed"]) or "none")
                          + "; false alarms " + (", ".join(flags[s]["false_alarms"]) or "none")]
        lines.append("")
    lines += ["## Speed and memory", ""]
    if spd["speech_x_real_time_median"] is not None:
        lines += [f"- Audio: {spd['audio_minutes']} minutes",
                  f"- Speech to text: {_num(spd['speech_x_real_time_median'])} × real time (median), "
                  f"{_num(spd['speech_x_real_time_max'])} (slowest)"]
    lines += [f"- Notes: {_num(spd['notes_seconds_median'])} s per consultation (median), {_num(spd['notes_seconds_max'])} s (slowest); "
              f"red flags {_num(spd['flags_seconds_median'])} s (median)",
              f"- Peak memory: {_num(spd['peak_memory_mb'])} MB", ""]
    problems = [(c["case"], p) for c in per_case for p in c.get("problems", [])]
    if problems:
        lines += ["## Note-model problems", ""] + [f"- {cid}: {p}" for cid, p in problems] + [""]
    return "\n".join(lines)


def _counts(per_case):
    out = {}
    for c in per_case:
        out[c["condition"]] = out.get(c["condition"], 0) + 1
    return out


def score(cases_dir: Path, run_dir: Path, backend: Path | None = None) -> dict:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    engine = RulesEngine(backend) if backend else None
    done = {p.stem for p in (run_dir / "cases").glob("*.json")}
    cases = [c for c in load_cases(cases_dir, categories=engine.categories() if engine else None) if c.id in done]
    if not cases:
        raise SystemExit(f"{run_dir}: no results for the cases in {cases_dir}")
    fact_marks = _sheet_marks(run_dir / FACT_SHEET, ["case", "field", "fact"], "found_by_person")
    line_marks = _sheet_marks(run_dir / LINE_SHEET, ["case", "field", "note_line"], "supported_by_person")
    per_case, fact_rows, line_rows = [], [], []
    for case in cases:
        result = json.loads((run_dir / "cases" / f"{case.id}.json").read_text(encoding="utf-8"))
        out, fr, lr = score_case(case, result, engine, fact_marks, line_marks)
        per_case.append(out)
        fact_rows += fr
        line_rows += lr
    if fact_rows:
        _write_sheet(run_dir / FACT_SHEET, FACT_COLUMNS, fact_rows)
    if line_rows:
        _write_sheet(run_dir / LINE_SHEET, LINE_COLUMNS, line_rows)

    groups = {}
    for cond in ("all", "en", "ur", "mixed"):
        rows = per_case if cond == "all" else [c for c in per_case if c["condition"] == cond]
        if rows:
            groups[cond] = {"asr": aggregate_asr(rows), "notes": aggregate_notes(rows)}
    flags = aggregate_flags(per_case)
    spd = speed(per_case)
    metrics = {
        "run": run_dir.name, "settings": config.get("settings"), "worker_commit": config.get("worker_commit"),
        "rules_version": engine.version if engine else None, "groups": groups, "flags": flags, "speed": spd,
        "per_case": [{k: v for k, v in c.items() if k != "notes"} | ({"notes": {k: v for k, v in c["notes"].items()
                                                                             if not k.endswith("_marks")}} if c.get("notes") else {})
                     for c in per_case],
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    text = report(run_dir.name, config, groups, flags, spd, per_case, metrics["rules_version"])
    (run_dir / "report.md").write_text(text, encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a scribe run against the evaluation set (see evaluation/README.md).")
    parser.add_argument("cases", type=Path)
    parser.add_argument("run", type=Path, help="the run's folder (evaluation/run.py --out)")
    parser.add_argument("--backend", type=Path, help="the medconnect-backend folder, to run the server's red-flag rules")
    args = parser.parse_args()
    try:
        score(args.cases.resolve(), args.run.resolve(), args.backend)
    except CaseError as e:
        sys.exit(f"The evaluation set has problems:\n{e}")
    print((args.run / "report.md").read_text(encoding="utf-8"))
    print(f"Saved: {args.run / 'report.md'}, metrics.json, {FACT_SHEET}, {LINE_SHEET}")


if __name__ == "__main__":
    main()
