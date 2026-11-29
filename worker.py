"""MedConnect consultation scribe: the AI worker.

Asks MedConnect for the next recorded consultation (outgoing HTTPS only, with the worker
token), downloads its audio, and sends back the transcript, draft notes and red-flag
candidates. One model in memory at a time: speech to text, then the note model.

Settings come from the environment (see .env.example). Run:

    venv/bin/python worker.py            # keeps polling
    venv/bin/python worker.py --once     # one job (or none), then exit

Logs carry ids, sizes, timings and error types only, never what was said.
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import httpx

from scribe.asr import SpeechToText, numbered
from scribe.audio import AudioError, load_channels
from scribe.notes import NoteWriter, suggest_flags
from scribe.rules import RuleEngine

log = logging.getLogger("scribe-worker")


def _env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value is None or value == "":
        sys.exit(f"Set {name} (see .env.example)")
    return value


def load_env_file(path: Path) -> None:
    """KEY=VALUE lines into the environment (what's already set wins)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


CONTENT_TYPES = {".webm": "audio/webm", ".ogg": "audio/ogg", ".m4a": "audio/mp4", ".mp4": "audio/mp4"}


def run_pipeline(pieces: list[bytes], content_type: str, whisper_dir: str, note_model: str, threads: int,
                 rules: RuleEngine) -> tuple[dict, dict]:
    """Audio pieces -> (result for the server, timings). One model in memory at a time."""
    t0 = time.monotonic()
    doctor, patient, stereo = load_channels(pieces, content_type)
    seconds = len(doctor) / 16000
    stt = SpeechToText(whisper_dir, threads)
    try:
        lines = stt.transcribe(doctor, patient, stereo)
    finally:
        stt.close()
    del doctor, patient
    segments = numbered(lines)
    t1 = time.monotonic()
    flags = [
        {"rule_id": f.rule_id, "category": f.category, "seg_ids": f.seg_ids, "labels": f.labels}
        for f in rules.find(segments)
    ]
    writer = NoteWriter(note_model, threads)
    try:
        items, problems = writer.write(segments)
        if os.environ.get("LLM_FLAGS", "1") != "0":
            ai_flags, flag_problems = suggest_flags(writer, segments, {r.id: r.category for r in rules.rules})
            problems += flag_problems
            flags = merge_flags(flags, ai_flags, segments)
    finally:
        writer.close()
    t2 = time.monotonic()
    timings = {"audio_s": round(seconds), "stereo": stereo, "speech_to_text_s": round(t1 - t0), "notes_s": round(t2 - t1),
               "total_s": round(t2 - t0), "x_real_time": round((t2 - t0) / max(seconds, 1), 2), "note_problems": problems}
    return {"segments": segments, "items": items, "flags": flags}, timings


def merge_flags(rule_flags: list[dict], ai_flags: list[dict], segments: list[dict]) -> list[dict]:
    """The rules' flags, then the model's, once per (category, patient line)."""
    speaker = {s["seg_id"]: s["speaker"] for s in segments}

    def key(f: dict) -> tuple[str, str]:
        patient = next((i for i in f["seg_ids"] if speaker.get(i) != "doctor"), f["seg_ids"][0])
        return f["rule_id"], patient

    seen, out = set(), []
    for f in rule_flags + ai_flags:
        if key(f) not in seen:
            seen.add(key(f))
            out.append(f)
    return out


class Worker:
    def __init__(self):
        self.api = _env("MEDCONNECT_API").rstrip("/")
        self.token = _env("SCRIBE_WORKER_TOKEN")
        self.whisper_dir = _env("WHISPER_MODEL_DIR", "models/faster-whisper-small")
        self.note_model = _env("NOTE_MODEL_PATH", "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
        self.threads = int(_env("THREADS", str(os.cpu_count() or 2)))
        self.poll = float(_env("POLL_SECONDS", "10"))
        self.asr_name = _env("ASR_MODEL_NAME", f"faster-whisper:{Path(self.whisper_dir).name}:int8")
        self.note_name = _env("NOTE_MODEL_NAME", Path(self.note_model).stem)
        self.rules = RuleEngine()
        self.http = httpx.Client(
            base_url=self.api,
            headers={"Authorization": f"Bearer {self.token}", "User-Agent": "medconnect-scribe-worker"},
            timeout=httpx.Timeout(60.0, connect=15.0),
        )

    def claim(self) -> dict | None:
        r = self.http.post("/internal/scribe/jobs/claim")
        r.raise_for_status()
        return r.json()["job"]

    def _fail(self, job: dict, error: str, retry: bool) -> None:
        try:
            self.http.post(f"/internal/scribe/jobs/{job['session_id']}/fail", json={"error": error[:255], "retry": retry})
        except httpx.HTTPError:
            log.warning("job %s: couldn't report the failure (the server retries it later)", job["session_id"])

    def process(self, job: dict) -> None:
        sid = job["session_id"]
        t0 = time.monotonic()
        pieces = []
        for seq in job["chunk_seqs"]:
            r = self.http.get(f"/internal/scribe/jobs/{sid}/chunks/{seq}")
            r.raise_for_status()
            pieces.append(r.content)
        log.info("job %s (attempt %s): %d pieces, %d KB", sid, job["attempt"], len(pieces), sum(map(len, pieces)) // 1024)

        result, timings = run_pipeline(pieces, job["content_type"], self.whisper_dir, self.note_model, self.threads, self.rules)
        if timings["note_problems"]:
            log.warning("job %s: note model problems: %s", sid, "; ".join(timings["note_problems"]))
        log.info("job %s: %s s of audio (%s): %d lines, %d note items, %d flags; speech to text %s s, notes %s s",
                 sid, timings["audio_s"], "stereo" if timings["stereo"] else "mono", len(result["segments"]),
                 len(result["items"]), len(result["flags"]), timings["speech_to_text_s"], timings["notes_s"])
        seconds = timings["audio_s"]
        segments, items, flags = result["segments"], result["items"], result["flags"]

        r = self.http.post(f"/internal/scribe/jobs/{sid}/result", json={
            "segments": segments,
            "items": items,
            "flags": flags,
            "asr_model": self.asr_name[:100],
            "note_model": self.note_name[:100],
            "rules_version": (self.rules.version + ("+ai" if os.environ.get("LLM_FLAGS", "1") != "0" else ""))[:40],
        })
        if r.status_code == 409:
            log.info("job %s: deleted meanwhile, result dropped", sid)
            return
        r.raise_for_status()
        log.info("job %s: done in %.0f s total (%.2f x real time)", sid, time.monotonic() - t0,
                 (time.monotonic() - t0) / max(seconds, 1))

    def run_once(self) -> bool:
        """Process one job if there is one; True if there was."""
        job = self.claim()
        if job is None:
            return False
        try:
            self.process(job)
        except AudioError as e:
            log.warning("job %s: unreadable audio", job["session_id"])
            self._fail(job, str(e), retry=False)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 409:
                log.info("job %s: deleted meanwhile", job["session_id"])
            else:
                self._fail(job, f"HTTP {e.response.status_code} talking to MedConnect", retry=True)
        except Exception as e:  # noqa: BLE001 — report it, keep the worker alive
            log.exception("job %s failed", job["session_id"])
            self._fail(job, f"{type(e).__name__}", retry=True)
        return True

    def run(self) -> None:
        log.info("polling %s every %.0f s (%d threads)", self.api, self.poll, self.threads)
        while True:
            try:
                if not self.run_once():
                    time.sleep(self.poll)
            except httpx.HTTPError as e:
                log.warning("can't reach MedConnect (%s); retrying", type(e).__name__)
                time.sleep(max(self.poll, 30))


def main() -> None:
    os.chdir(Path(__file__).resolve().parent)
    load_env_file(Path(".env"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # not a line per poll
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="process at most one job, then exit")
    parser.add_argument("--file", help="test: run the pipeline on a local recording and print the result (nothing is sent)")
    args = parser.parse_args()
    if args.file:
        import json

        path = Path(args.file)
        result, timings = run_pipeline(
            [path.read_bytes()], CONTENT_TYPES.get(path.suffix.lower(), "audio/webm"),
            os.environ.get("WHISPER_MODEL_DIR", "models/faster-whisper-small"),
            os.environ.get("NOTE_MODEL_PATH", "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
            int(os.environ.get("THREADS", str(os.cpu_count() or 2))), RuleEngine(),
        )
        print(json.dumps({"timings": timings, **result}, ensure_ascii=False, indent=1))
        return
    worker = Worker()
    if args.once:
        worker.run_once()
    else:
        worker.run()


if __name__ == "__main__":
    main()
