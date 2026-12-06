"""Run the scribe on the evaluation set and save what it produced (scoring is a separate step:
evaluation/score.py). Needs the models, like the worker; nothing is sent anywhere.

    venv/bin/python -m evaluation.run CASES_DIR --out runs/2026-12-06-baseline
    venv/bin/python -m evaluation.run CASES_DIR --out runs/notes-only --transcript reference

--transcript asr (default): speech to text on each case's audio, then notes and red flags on
    that transcript: the whole pipeline, as doctors get it.
--transcript reference: notes and red flags on the annotator's transcript: separates the note
    model's mistakes from the speech model's.
--asr-mode live (default): as the worker does it during a call: 30-second windows while recording
    (a channel's language fixed once known, a line still going on at a window's end held back),
    then the rest at the end. --asr-mode whole: the whole recording at once.

Each model is loaded once for all cases (speech first, then the note model: one at a time, as on
the 4 GB machine). A case's result is saved as soon as it's done, so an interrupted run carries
on where it stopped when started again with the same --out (--force redoes everything).
Settings come from the environment / .env, as for the worker (WHISPER_MODEL_DIR, NOTE_MODEL_PATH,
THREADS, NOTE_CONTEXT).
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from scribe import asr as asr_module
from scribe import notes as notes_module
from scribe.asr import hold_back, numbered, window
from scribe.audio import SAMPLE_RATE, load_channels
from scribe.notes import suggest_flags

from .cases import AUDIO_TYPES, Case, CaseError, load_cases

LIVE_STEP_MS = 30_000
STAGES = ("asr", "notes", "flags")


def peak_memory_mb() -> float | None:
    """This process's peak memory so far (Linux / macOS), else None."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def live_transcript(stt, doctor, patient, stereo: bool, step_ms: int = LIVE_STEP_MS) -> list:
    """Transcript lines as the worker makes them for a call: live windows, then the rest."""
    total = len(doctor) * 1000 // SAMPLE_RATE
    languages: dict[str, str] = {}
    until, lines = 0, []
    for end in range(step_ms, total, step_ms):
        cut = end * SAMPLE_RATE // 1000
        new = stt.transcribe(window(doctor[:cut], until), window(patient[:cut], until), stereo, offset_ms=until,
                             languages=languages)
        keep, until = hold_back(new, end, until)
        lines += keep
    lines += stt.transcribe(window(doctor, until), window(patient, until), stereo, offset_ms=until)  # (finish())
    return lines


def transcribe_case(stt, case: Case, mode: str) -> tuple[list[dict], dict]:
    pieces = [case.audio.read_bytes()]
    doctor, patient, stereo = load_channels(pieces, AUDIO_TYPES[case.audio.suffix.lower()])
    seconds = len(doctor) / SAMPLE_RATE
    t0 = time.monotonic()
    if mode == "live":
        lines = live_transcript(stt, doctor, patient, stereo)
    else:
        lines = stt.transcribe(doctor, patient, stereo)
    elapsed = time.monotonic() - t0
    lines = sorted(lines, key=lambda line: (line.start_ms, line.speaker != "doctor"))
    timings = {"audio_s": round(seconds, 1), "stereo": stereo, "speech_to_text_s": round(elapsed, 1),
               "speech_x_real_time": round(elapsed / max(seconds, 1), 3)}
    return numbered(lines), timings


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10,
                             cwd=Path(__file__).resolve().parent.parent)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=10,
                               cwd=Path(__file__).resolve().parent.parent)
        return out.stdout.strip() + ("+changes" if dirty.stdout.strip() else "") if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def settings(transcript: str, asr_mode: str, stages: list[str], categories: dict) -> dict:
    """What the results depend on: a run's settings, saved with it (and compared on resume)."""
    whisper = os.environ.get("WHISPER_MODEL_DIR", "models/faster-whisper-small")
    note_model = os.environ.get("NOTE_MODEL_PATH", "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
    return {
        "transcript": transcript,
        "asr_mode": asr_mode if transcript == "asr" else None,
        "stages": stages,
        "asr_model": Path(whisper).name if transcript == "asr" else None,
        "note_model": Path(note_model).name if "notes" in stages or "flags" in stages else None,
        "asr_settings": {k: getattr(asr_module, k) for k in ("DROP_NO_SPEECH", "DROP_LOGPROB", "LOW_LOGPROB", "LOW_NO_SPEECH",
                                                            "HOLD_MS", "MAX_WINDOW_MS", "LANGUAGE_SURE_SECONDS", "ECHO_SIMILARITY",
                                                            "MIN_SILENCE_MS", "SPEECH_PAD_MS", "JOIN_GAP_S", "MAX_STRETCH_S")},
        "note_context": notes_module.context_size(),
        "flag_categories": sorted(categories),
    }


def run(cases: list[Case], out: Path, *, transcript: str = "asr", asr_mode: str = "live", stages: list[str] | None = None,
        categories: dict | None = None, make_stt=None, make_writer=None, flagger=suggest_flags, force: bool = False,
        log=print) -> Path:
    """Runs the stages on the cases; results in out/cases/<id>.json, settings in out/config.json.
    make_stt() / make_writer() build the models (tests pass stand-ins)."""
    from worker import DEFAULT_CATEGORIES

    stages = [s for s in STAGES if s in (stages or STAGES)]
    if transcript == "reference":
        stages = [s for s in stages if s != "asr"]
    categories = categories or DEFAULT_CATEGORIES
    wanted = settings(transcript, asr_mode, stages, categories)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists() and not force:
        before = json.loads(config_path.read_text(encoding="utf-8"))
        if before.get("settings") != wanted:
            raise SystemExit(f"{out} holds a run with other settings: use a new --out, or --force to redo it")
    config = {"settings": wanted, "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "worker_commit": _git_commit(), "machine": {"system": platform.platform(), "cpus": os.cpu_count(),
                                                          "threads": int(os.environ.get("THREADS", os.cpu_count() or 2))},
              "cases": [c.id for c in cases]}
    config_path.write_text(json.dumps(config, indent=1), encoding="utf-8")

    def path(case):
        return out / "cases" / f"{case.id}.json"

    def load(case) -> dict:
        p = path(case)
        return {} if force or not p.exists() else json.loads(p.read_text(encoding="utf-8"))

    def save(case, result):
        path(case).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    results = {c.id: load(c) for c in cases}

    if "asr" in stages:
        todo = [c for c in cases if "segments" not in results[c.id]]
        missing = [c.id for c in todo if c.audio is None]
        if missing:
            raise SystemExit(f"no audio for {', '.join(missing)}: run those with --transcript reference")
        if todo:
            stt = make_stt()
            try:
                for n, case in enumerate(todo, 1):
                    segments, timings = transcribe_case(stt, case, asr_mode)
                    results[case.id] = {"case": case.id, "transcript_source": "asr", "segments": segments,
                                        "timings": timings, "peak_memory_mb": peak_memory_mb()}
                    save(case, results[case.id])
                    log(f"[speech {n}/{len(todo)}] {case.id}: {len(segments)} lines, {timings['audio_s']:.0f} s of audio "
                        f"in {timings['speech_to_text_s']:.0f} s")
            finally:
                stt.close()
    elif transcript == "reference":
        for case in cases:
            if "segments" not in results[case.id]:
                results[case.id] = {"case": case.id, "transcript_source": "reference", "segments": case.segments(),
                                    "timings": {}}
                save(case, results[case.id])

    note_stages = [s for s in stages if s in ("notes", "flags")]
    todo = [c for c in cases if any(f"{s}_done" not in results[c.id] for s in note_stages)]
    if note_stages and todo:
        writer = make_writer()
        try:
            for n, case in enumerate(todo, 1):
                r = results[case.id]
                segments = r.get("segments") or []
                problems = list(r.get("problems", []))
                if "notes" in note_stages and "notes_done" not in r:
                    t0 = time.monotonic()
                    items, found = writer.write(segments)
                    r.update(items=items, notes_done=True)
                    problems += found
                    r["timings"]["notes_s"] = round(time.monotonic() - t0, 1)
                if "flags" in note_stages and "flags_done" not in r:
                    t0 = time.monotonic()
                    flags, found = flagger(writer, segments, categories)
                    r.update(ai_flags=flags, flags_done=True)
                    problems += found
                    r["timings"]["flags_s"] = round(time.monotonic() - t0, 1)
                r["problems"] = problems
                r["peak_memory_mb"] = max(filter(None, [r.get("peak_memory_mb"), peak_memory_mb()]), default=None)
                save(case, r)
                log(f"[notes {n}/{len(todo)}] {case.id}: {len(r.get('items', []))} note lines, "
                    f"{len(r.get('ai_flags', []))} AI red flags" + (f", problems: {problems}" if problems else ""))
        finally:
            writer.close()
    config["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    config_path.write_text(json.dumps(config, indent=1), encoding="utf-8")
    return out


def main() -> None:
    from worker import load_env_file

    parser = argparse.ArgumentParser(description="Run the scribe on the evaluation set (see evaluation/README.md).")
    parser.add_argument("cases", type=Path, help="the folder holding one folder per case")
    parser.add_argument("--out", type=Path, required=True, help="where to save this run (e.g. runs/2026-12-06-baseline)")
    parser.add_argument("--transcript", choices=("asr", "reference"), default="asr")
    parser.add_argument("--asr-mode", choices=("live", "whole"), default="live")
    parser.add_argument("--stages", default=",".join(STAGES), help="comma-separated: asr, notes, flags")
    parser.add_argument("--case", action="append", help="only this case (repeat for more)")
    parser.add_argument("--categories", type=Path,
                        help="red-flag categories as the server sends them: a JSON {id: name} (see the README)")
    parser.add_argument("--force", action="store_true", help="redo every case, replacing results in --out")
    args = parser.parse_args()
    cases_dir, out_dir = args.cases.resolve(), args.out.resolve()
    categories_file = args.categories.resolve() if args.categories else None
    os.chdir(Path(__file__).resolve().parent.parent)  # model paths in .env are relative to the worker folder
    load_env_file(Path(".env"))
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if not stages or set(stages) - set(STAGES):
        parser.error(f"--stages: choose from {', '.join(STAGES)}")
    categories = json.loads(categories_file.read_text(encoding="utf-8")) if categories_file else None
    try:
        cases = load_cases(cases_dir, args.case, set(categories) if categories else None)
    except CaseError as e:
        sys.exit(f"The evaluation set has problems:\n{e}")
    threads = int(os.environ.get("THREADS", str(os.cpu_count() or 2)))

    def make_stt():
        return asr_module.SpeechToText(os.environ.get("WHISPER_MODEL_DIR", "models/faster-whisper-small"), threads)

    def make_writer():
        return notes_module.NoteWriter(os.environ.get("NOTE_MODEL_PATH", "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"), threads)

    out = run(cases, out_dir, transcript=args.transcript, asr_mode=args.asr_mode, stages=stages,
              categories=categories, make_stt=make_stt, make_writer=make_writer, force=args.force)
    print(f"Done: {out}\nScore it: python -m evaluation.score {args.cases} {args.out}")


if __name__ == "__main__":
    main()
