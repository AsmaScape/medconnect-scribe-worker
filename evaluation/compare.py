"""Two scored runs side by side (e.g. before and after a change), from their metrics.json.

    python -m evaluation.compare runs/baseline runs/turbo-final-pass [--condition ur]

Each line shows both values and whether the change is better or worse. With ~30 simulated
consultations a difference of one or two cases is noise: look at the report's case lists before
believing a small change.
"""
import argparse
import json
import sys
from pathlib import Path

# (label, where in metrics.json, "lower" or "higher" is better, percentage?)
ROWS = [
    ("Speech: WER", "groups.{c}.asr.wer", "lower", True),
    ("Speech: WER (lenient spelling)", "groups.{c}.asr.wer_lenient", "lower", True),
    ("Speech: CER", "groups.{c}.asr.cer", "lower", True),
    ("Speech: negation words kept", "groups.{c}.asr.negation_recall", "higher", True),
    ("Speech: key terms heard", "groups.{c}.asr.key_term_recall", "higher", True),
    ("Speech: Hindi script", "groups.{c}.asr.hindi_script_share", "lower", True),
    ("Speech: lines where nobody spoke", "groups.{c}.asr.lines_where_nobody_spoke", "lower", False),
    ("Speech: speaker right", "groups.{c}.asr.speaker_right", "higher", True),
    ("Notes: facts found (automatic)", "groups.{c}.notes.auto_recall", "higher", True),
    ("Notes: critical facts found (automatic)", "groups.{c}.notes.critical_auto_recall", "higher", True),
    ("Notes: facts found (marked)", "groups.{c}.notes.person_recall", "higher", True),
    ("Notes: lines supported (marked)", "groups.{c}.notes.person_supported", "higher", True),
    ("Notes: lines with automatic issues", "groups.{c}.notes.lines_with_issues", "lower", False),
    ("Notes: lines the server warns about", "groups.{c}.notes.lines_server_warns", "lower", False),
    ("Notes: lines in fields nobody discussed", "groups.{c}.notes.lines_in_fields_not_discussed", "lower", False),
    ("Red flags (rules): recall", "flags.rules.recall", "higher", True),
    ("Red flags (rules): precision", "flags.rules.precision", "higher", True),
    ("Red flags (AI): recall", "flags.ai.recall", "higher", True),
    ("Red flags (AI): precision", "flags.ai.precision", "higher", True),
    ("Red flags (both): recall", "flags.combined.recall", "higher", True),
    ("Red flags (both): precision", "flags.combined.precision", "higher", True),
    ("Red flags (both): false alarms on traps", "flags.combined.false_on_trap", "lower", False),
    ("Speed: speech × real time (median)", "speed.speech_x_real_time_median", "lower", False),
    ("Speed: notes seconds (median)", "speed.notes_seconds_median", "lower", False),
    ("Memory: peak MB", "speed.peak_memory_mb", "lower", False),
]


def _get(d, path):
    for p in path.split("."):
        d = d.get(p) if isinstance(d, dict) else None
    return d


def _fmt(v, pct):
    if v is None:
        return "—"
    return f"{100 * v:.1f}%" if pct else f"{v:g}"


def compare(a: dict, b: dict, condition: str = "all") -> list[tuple[str, str, str, str]]:
    out = []
    for label, path, better, pct in ROWS:
        path = path.format(c=condition)
        va, vb = _get(a, path), _get(b, path)
        if va is None and vb is None:
            continue
        verdict = ""
        if va is not None and vb is not None and va != vb:
            verdict = "better" if (vb < va) == (better == "lower") else "worse"
        out.append((label, _fmt(va, pct), _fmt(vb, pct), verdict))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two scored scribe runs.")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--condition", choices=("all", "en", "ur", "mixed"), default="all")
    args = parser.parse_args()
    runs = []
    for r in (args.before, args.after):
        path = r / "metrics.json"
        if not path.exists():
            sys.exit(f"{path} not found: score the run first (python -m evaluation.score CASES {r})")
        runs.append(json.loads(path.read_text(encoding="utf-8")))
    rows = compare(*runs, condition=args.condition)
    for name, m in zip((args.before, args.after), runs):
        st = m.get("settings") or {}
        print(f"{name.name}: speech {st.get('asr_model')} ({st.get('asr_mode')}), notes {st.get('note_model')}, "
              f"rules {m.get('rules_version')}, worker {m.get('worker_commit')}")
    width = max(len(r[0]) for r in rows) if rows else 10
    print(f"\n{'(' + args.condition + ')':<{width}}  {'before':>10}  {'after':>10}")
    for label, va, vb, verdict in rows:
        print(f"{label:<{width}}  {va:>10}  {vb:>10}  {verdict}")


if __name__ == "__main__":
    main()
