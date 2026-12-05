"""MedConnect consultation scribe: the AI worker.

Asks MedConnect for work (outgoing HTTPS only, with the worker token):

- live, during a call: new audio pieces of a recording -> transcript lines, sent at once. The
  server runs its red-flag rules and the doctor's clinical checks on them, so alerts reach the
  doctor while the consultation is going on (about a minute after something is said).
  Optionally (LIVE_LLM=1, needs more memory/CPU than a 2-vCPU, 4 GB machine has) the AI model
  also suggests red flags on the new lines.
- at the end: the rest of the transcript, draft notes over the whole of it, and the AI model's
  red-flag suggestions.

Live work goes first (it's time-critical). One big model in memory at a time: the speech model
stays loaded while calls are being recorded and is released before the note model loads.

Settings come from the environment (see .env.example). Run:

    venv/bin/python worker.py                 # keeps polling
    venv/bin/python worker.py --once          # one job (or none), then exit
    venv/bin/python worker.py --file F.webm   # test: the whole pipeline on a file (nothing sent)
    venv/bin/python worker.py --live-file F.webm   # test: live windows on a file (nothing sent)

Logs carry ids, sizes, timings and error types only, never what was said.
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import httpx

from scribe.asr import SpeechToText, as_dicts, hold_back, numbered, window
from scribe.audio import SAMPLE_RATE, AudioError, load_channels
from scribe.notes import NoteWriter, suggest_flags

log = logging.getLogger("scribe-worker")
VERSION = "2026-12-01-live"
# Red-flag categories for the AI model when the server didn't send any (an older server).
DEFAULT_CATEGORIES = {
    "chest_pain": "Chest pain or pressure", "breathlessness": "Breathlessness",
    "self_harm": "Thoughts of self-harm or suicide", "fainting": "Fainting or loss of consciousness",
    "seizure": "Seizure or fits", "facial_droop": "Face drooping or uneven",
    "limb_weakness": "Weakness of an arm, leg or one side", "speech_difficulty": "Difficulty speaking",
    "vomiting_blood": "Vomiting blood", "heavy_bleeding": "Heavy bleeding",
    "throat_swelling": "Throat or tongue swelling", "allergic_reaction": "Allergic reaction",
    "worst_headache": "Sudden or \"worst ever\" headache", "infant_fever": "Fever in a baby or young child",
}
LIVE_IDLE_RELEASE = 180  # s without live work before the speech model is released
MIN_NEW_AUDIO_MS = 3000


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


CONTENT_TYPES = {".webm": "audio/webm", ".ogg": "audio/ogg", ".m4a": "audio/mp4", ".mp4": "audio/mp4",
                 ".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg"}


def _flags_on() -> bool:
    return os.environ.get("LLM_FLAGS", "1") != "0"


def finish(stt: SpeechToText, note_model: str, threads: int, pieces: list[bytes], content_type: str, *,
           live_until_ms: int = 0, transcript: list[dict] | None = None, categories: dict | None = None,
           release_stt=None) -> tuple[dict, dict]:
    """The end of a consultation: the transcript's remainder (after what live transcription
    did), notes over all of it, the AI model's red flags. -> (result for the server, timings)."""
    t0 = time.monotonic()
    transcript = transcript or []
    doctor, patient, stereo = load_channels(pieces, content_type)
    seconds = len(doctor) / SAMPLE_RATE
    start = live_until_ms if transcript else 0
    lines = stt.transcribe(window(doctor, start), window(patient, start), stereo, offset_ms=start)
    del doctor, patient
    if release_stt:
        release_stt()  # (memory for the note model)
    first = max((int(s["seg_id"][1:]) for s in transcript), default=0) + 1
    added = numbered(lines, first)
    everything = sorted(transcript + added, key=lambda s: (s["start_ms"], s["seg_id"]))
    t1 = time.monotonic()
    writer = NoteWriter(note_model, threads)
    flags: list[dict] = []
    try:
        items, problems = writer.write(everything)
        if _flags_on():
            flags, flag_problems = suggest_flags(writer, everything, categories or DEFAULT_CATEGORIES)
            problems += flag_problems
    finally:
        writer.close()
    t2 = time.monotonic()
    timings = {"audio_s": round(seconds), "stereo": stereo, "live_lines": len(transcript), "new_lines": len(added),
               "speech_to_text_s": round(t1 - t0), "notes_s": round(t2 - t1), "total_s": round(t2 - t0),
               "x_real_time": round((t2 - t0) / max(seconds, 1), 2), "note_problems": problems}
    return {"segments": added, "items": items, "flags": flags, "all_segments": everything}, timings


class LiveSession:
    """What the worker keeps between live windows of one recording."""

    def __init__(self, content_type: str):
        self.content_type = content_type
        self.pieces: dict[int, bytes] = {}
        self.languages: dict[str, str] = {}  # channel -> "ur" | "en", once sure
        self.lines: list[dict] = []  # sent so far, with the server's numbers (for the AI model's context)
        self.touched = time.monotonic()


class Worker:
    def __init__(self):
        self.api = _env("MEDCONNECT_API").rstrip("/")
        self.token = _env("SCRIBE_WORKER_TOKEN")
        self.whisper_dir = _env("WHISPER_MODEL_DIR", "models/faster-whisper-small")
        self.note_model = _env("NOTE_MODEL_PATH", "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
        self.threads = int(_env("THREADS", str(os.cpu_count() or 2)))
        self.poll = float(_env("POLL_SECONDS", "10"))
        self.live_poll = float(_env("LIVE_POLL_SECONDS", "5"))
        self.live_on = os.environ.get("LIVE", "1") != "0"
        self.live_llm = os.environ.get("LIVE_LLM", "0") == "1"
        self.asr_name = _env("ASR_MODEL_NAME", f"faster-whisper:{Path(self.whisper_dir).name}:int8")
        self.note_name = _env("NOTE_MODEL_NAME", Path(self.note_model).stem)
        self.http = httpx.Client(
            base_url=self.api,
            headers={"Authorization": f"Bearer {self.token}", "User-Agent": "medconnect-scribe-worker",
                     "X-Worker-Version": VERSION},
            timeout=httpx.Timeout(60.0, connect=15.0),
        )
        self._stt: SpeechToText | None = None
        self._writer: NoteWriter | None = None  # live AI flags only (LIVE_LLM=1)
        self.live: dict[int, LiveSession] = {}
        self._last_live = 0.0
        self._last_final_claim = 0.0

    # ---- models

    def stt(self) -> SpeechToText:
        if self._stt is None:
            self._stt = SpeechToText(self.whisper_dir, self.threads)
        return self._stt

    def release_stt(self) -> None:
        if self._stt is not None:
            self._stt.close()
            self._stt = None
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    # ---- downloads

    def _pieces(self, sid: int, seqs: list[int], cache: dict[int, bytes] | None = None) -> list[bytes]:
        cache = cache if cache is not None else {}
        for seq in seqs:
            if seq not in cache:
                r = self.http.get(f"/internal/scribe/jobs/{sid}/chunks/{seq}")
                r.raise_for_status()
                cache[seq] = r.content
        return [cache[s] for s in sorted(seqs)]

    # ---- live

    def claim_live(self) -> dict | None:
        r = self.http.post("/internal/scribe/live/claim")
        if r.status_code == 404:  # an older server without live transcription
            self.live_on = False
            return None
        r.raise_for_status()
        return r.json()["job"]

    def process_live(self, job: dict) -> None:
        sid = job["session_id"]
        t0 = time.monotonic()
        state = self.live.setdefault(sid, LiveSession(job["content_type"]))
        state.touched = time.monotonic()
        pieces = self._pieces(sid, job["chunk_seqs"], state.pieces)
        doctor, patient, stereo = load_channels(pieces, job["content_type"])
        end_ms = len(doctor) * 1000 // SAMPLE_RATE
        start_ms = job["live_until_ms"]
        newest = max(job["chunk_seqs"])
        if end_ms - start_ms < MIN_NEW_AUDIO_MS:
            self._send_live(sid, [], newest, start_ms)
            return
        lines = self.stt().transcribe(window(doctor, start_ms), window(patient, start_ms), stereo,
                                      offset_ms=start_ms, languages=state.languages)
        keep, until = hold_back(lines, end_ms, start_ms)
        ids = self._send_live(sid, as_dicts(keep), newest, until)
        sent = [{**line, "seg_id": i} for line, i in zip(as_dicts(keep), ids)]
        state.lines += sent
        log.info("live %s: %.0f s of new audio -> %d lines in %.1f s (%d held back)", sid, (end_ms - start_ms) / 1000,
                 len(keep), time.monotonic() - t0, len(lines) - len(keep))
        if self.live_llm and sent and _flags_on():
            self._live_flags(sid, state, job.get("flag_categories") or DEFAULT_CATEGORIES)

    def _send_live(self, sid: int, segments: list[dict], live_seq: int, until: int) -> list[str]:
        r = self.http.post(f"/internal/scribe/live/{sid}/segments",
                           json={"segments": segments, "live_seq": live_seq, "live_until_ms": until})
        if r.status_code == 409:
            log.info("live %s: no longer live (stopped or deleted)", sid)
            return []
        r.raise_for_status()
        return r.json()["seg_ids"]

    def _live_flags(self, sid: int, state: LiveSession, categories: dict) -> None:
        if self._writer is None:
            self._writer = NoteWriter(self.note_model, self.threads)
        recent = state.lines[-40:]
        flags, problems = suggest_flags(self._writer, recent, categories)
        if problems:
            log.warning("live %s: AI flag problems: %s", sid, "; ".join(problems))
        if flags:
            r = self.http.post(f"/internal/scribe/live/{sid}/flags", json={"flags": flags})
            if r.status_code not in (200, 409):
                r.raise_for_status()

    def run_live_once(self) -> bool:
        if not self.live_on:
            return False
        job = self.claim_live()
        if job is None:
            return False
        self._last_live = time.monotonic()
        try:
            self.process_live(job)
        except AudioError:
            log.warning("live %s: audio not decodable yet", job["session_id"])
        except httpx.HTTPStatusError as e:
            log.warning("live %s: HTTP %s", job["session_id"], e.response.status_code)
        return True

    # ---- the end of a consultation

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
        state = self.live.pop(sid, None)
        pieces = self._pieces(sid, job["chunk_seqs"], state.pieces if state else None)
        log.info("job %s (attempt %s): %d pieces, %d KB, %d live lines", sid, job["attempt"], len(pieces),
                 sum(map(len, pieces)) // 1024, len(job.get("transcript") or []))
        result, timings = finish(
            self.stt(), self.note_model, self.threads, pieces, job["content_type"],
            live_until_ms=job.get("live_until_ms", 0), transcript=job.get("transcript") or [],
            categories=job.get("flag_categories"), release_stt=self.release_stt,
        )
        if timings["note_problems"]:
            log.warning("job %s: note model problems: %s", sid, "; ".join(timings["note_problems"]))
        log.info("job %s: %s s of audio (%s): %d live + %d new lines, %d note items, %d AI flags; speech to text %s s, "
                 "notes %s s", sid, timings["audio_s"], "stereo" if timings["stereo"] else "mono", timings["live_lines"],
                 timings["new_lines"], len(result["items"]), len(result["flags"]), timings["speech_to_text_s"], timings["notes_s"])
        r = self.http.post(f"/internal/scribe/jobs/{sid}/result", json={
            "segments": result["segments"],
            "items": result["items"],
            "flags": result["flags"],
            "asr_model": self.asr_name[:100],
            "note_model": self.note_name[:100],
            "rules_version": ("server+ai" if _flags_on() else "server")[:40],
        })
        if r.status_code == 409:
            log.info("job %s: deleted meanwhile, result dropped", sid)
            return
        r.raise_for_status()
        seconds = timings["audio_s"]
        log.info("job %s: done in %.0f s total (%.2f x real time)", sid, time.monotonic() - t0,
                 (time.monotonic() - t0) / max(seconds, 1))

    def run_once(self) -> bool:
        """Process one finished recording if there is one; True if there was."""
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

    def _tidy(self) -> None:
        now = time.monotonic()
        for sid in [s for s, st in self.live.items() if now - st.touched > 30 * 60]:
            del self.live[sid]  # (a call that ended long ago without a final job reaching us)
        if self._stt is not None and now - self._last_live > LIVE_IDLE_RELEASE:
            self.release_stt()

    def run(self) -> None:
        log.info("polling %s (live every %.0f s%s, finished recordings every %.0f s, %d threads)", self.api,
                 self.live_poll, ", with AI flags" if self.live_llm else "", self.poll, self.threads)
        while True:
            try:
                if self.run_live_once():
                    continue
                if time.monotonic() - self._last_final_claim >= self.poll:
                    self._last_final_claim = time.monotonic()
                    if self.run_once():
                        continue
                self._tidy()
                time.sleep(self.live_poll if self.live_on else self.poll)
            except httpx.HTTPError as e:
                log.warning("can't reach MedConnect (%s); retrying", type(e).__name__)
                time.sleep(max(self.poll, 30))


def _local(path: Path) -> tuple[list[bytes], str, str, str, int]:
    return ([path.read_bytes()], CONTENT_TYPES.get(path.suffix.lower(), "audio/webm"),
            os.environ.get("WHISPER_MODEL_DIR", "models/faster-whisper-small"),
            os.environ.get("NOTE_MODEL_PATH", "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
            int(os.environ.get("THREADS", str(os.cpu_count() or 2))))


def main() -> None:
    os.chdir(Path(__file__).resolve().parent)
    load_env_file(Path(".env"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # not a line per poll
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="process at most one finished recording, then exit")
    parser.add_argument("--file", help="test: the whole pipeline on a local recording, printed (nothing is sent)")
    parser.add_argument("--live-file", help="test: live 30 s windows on a local recording, printed (nothing is sent)")
    args = parser.parse_args()
    if args.file or args.live_file:
        import json

        pieces, content_type, whisper_dir, note_model, threads = _local(Path(args.file or args.live_file))
        stt = SpeechToText(whisper_dir, threads)
        if args.live_file:
            doctor, patient, stereo = load_channels(pieces, content_type)
            total = len(doctor) * 1000 // SAMPLE_RATE
            languages: dict[str, str] = {}
            until, out = 0, []
            for end in list(range(30_000, total, 30_000)) + [total]:
                t0 = time.monotonic()
                lines = stt.transcribe(window(doctor[: end * SAMPLE_RATE // 1000], until),
                                       window(patient[: end * SAMPLE_RATE // 1000], until), stereo,
                                       offset_ms=until, languages=languages)
                keep, new_until = hold_back(lines, end, until) if end < total else (lines, end)
                out.append({"window_ms": [until, end], "seconds": round(time.monotonic() - t0, 1),
                            "lines": as_dicts(keep), "held_back": len(lines) - len(keep)})
                until = new_until
            print(json.dumps({"languages": languages, "windows": out}, ensure_ascii=False, indent=1))
            return
        result, timings = finish(stt, note_model, threads, pieces, content_type, release_stt=stt.close)
        print(json.dumps({"timings": timings, "segments": result["all_segments"], "items": result["items"],
                          "flags": result["flags"]}, ensure_ascii=False, indent=1))
        return
    worker = Worker()
    if args.once:
        worker.run_once()
    else:
        worker.run()


if __name__ == "__main__":
    main()
