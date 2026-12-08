"""MedConnect consultation scribe: the AI worker.

Asks MedConnect for work (outgoing HTTPS only, with the worker token):

- live, during a call: new audio pieces of a recording -> transcript lines, sent at once. The
  server runs its red-flag rules and the doctor's clinical checks on them, so alerts reach the
  doctor while the consultation is going on (about a minute after something is said).
  Optionally (LIVE_LLM=1, needs more memory/CPU than a 2-vCPU, 4 GB machine has) the AI model
  also suggests red flags on the new lines.
- at the end: the rest of the transcript, draft notes over the whole of it, and the AI model's
  red-flag suggestions.
- optionally (FINAL_WHISPER_MODEL_DIR), also at the end: a final transcript, the whole recording
  transcribed again by a more accurate but slower speech model (large-v3-turbo: about half the
  word errors on Urdu and mixed speech, but about 1.3 x the call's length on 2 vCPUs). The notes
  are then written from it and cite it (F001, …). The live lines stay, and the red flags work on
  them. It is skipped when it wouldn't finish within FINAL_MAX_SECONDS, and given up if it runs
  past that; the notes then come from the live transcript as before.

Live work goes first (it's time-critical). Two ways to run:

- one at a time (LIVE_THREADS unset or 0; a 2-vCPU, 4 GB machine): between stretches of speech
  the final pass hands over to any call waiting to be transcribed, but while the notes are being
  written, calls in progress wait. Models in memory: the live speech model stays loaded while
  calls are being recorded (and during the final pass, beside the final model: about 2.8 GB
  together), and both are released before the note model loads.
- split (LIVE_THREADS=n, a bigger machine, e.g. 8 vCPU / 16 GB with THREADS=6 LIVE_THREADS=2):
  live work runs on its own thread with its own models and n CPU threads, so it never waits for
  a finished call; the finished calls get THREADS CPU threads and their own models.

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
import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np

from scribe.asr import Line, SpeechToText, as_dicts, hold_back, numbered, window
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
# The final pass: its time limit (s; the server hands a claimed job out again after 40 min, and
# the notes still have to be written) and its expected time per second of recording.
FINAL_MAX_SECONDS = 1200
FINAL_X_REAL_TIME = 1.3

FinalPass = Callable[[np.ndarray, np.ndarray, bool], "list[Line] | None"]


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


class FinalPassStopped(Exception):
    """The final pass ran past its time limit."""


def final_transcript(model_dir: str, threads: int, doctor: np.ndarray, patient: np.ndarray, stereo: bool, *,
                     max_seconds: float = FINAL_MAX_SECONDS, x_real_time: float = FINAL_X_REAL_TIME,
                     live_first: Callable[[], None] | None = None) -> list[Line] | None:
    """The whole recording transcribed again by the final (slower, more accurate) speech model,
    or None: skipped when it wouldn't finish within `max_seconds` at `x_real_time`, given up when
    it runs past that anyway. `live_first` is called between stretches of speech (live calls go
    first; that time counts too)."""
    seconds = len(doctor) / SAMPLE_RATE
    if seconds * x_real_time > max_seconds:
        log.info("final pass skipped: %.0f s of audio would take about %.0f s (limit %.0f s)", seconds,
                 seconds * x_real_time, max_seconds)
        return None
    deadline = time.monotonic() + max_seconds

    def between() -> None:
        if live_first:
            live_first()
        if time.monotonic() > deadline:
            raise FinalPassStopped

    stt = SpeechToText(model_dir, threads)
    try:
        return stt.transcribe(doctor, patient, stereo, between=between)
    except FinalPassStopped:
        log.warning("final pass given up after %.0f s (the notes use the live transcript)", max_seconds)
        return None
    finally:
        stt.close()


def finish(stt: SpeechToText, note_model: str, threads: int, pieces: list[bytes], content_type: str, *,
           live_until_ms: int = 0, transcript: list[dict] | None = None, categories: dict | None = None,
           release_stt=None, final_pass: FinalPass | None = None) -> tuple[dict, dict]:
    """The end of a consultation: the transcript's remainder (after what live transcription
    did), the final transcript if `final_pass` gives one, notes over the final transcript (or
    else the live one), the AI model's red flags (on the live one, which the alerts quote).
    -> (result for the server, timings)."""
    t0 = time.monotonic()
    transcript = transcript or []
    doctor, patient, stereo = load_channels(pieces, content_type)
    seconds = len(doctor) / SAMPLE_RATE
    start = live_until_ms if transcript else 0
    lines = stt.transcribe(window(doctor, start), window(patient, start), stereo, offset_ms=start)
    t1 = time.monotonic()
    final_lines = final_pass(doctor, patient, stereo) if final_pass else None
    final = numbered(final_lines, prefix="F") if final_lines else []
    del doctor, patient
    if release_stt:
        release_stt()  # (memory for the note model)
    first = max((int(s["seg_id"][1:]) for s in transcript), default=0) + 1
    added = numbered(lines, first)
    everything = sorted(transcript + added, key=lambda s: (s["start_ms"], s["seg_id"]))
    t2 = time.monotonic()
    writer = NoteWriter(note_model, threads)
    flags: list[dict] = []
    try:
        items, problems = writer.write(final or everything)
        if _flags_on():
            flags, flag_problems = suggest_flags(writer, everything, categories or DEFAULT_CATEGORIES)
            problems += flag_problems
    finally:
        writer.close()
    t3 = time.monotonic()
    timings = {"audio_s": round(seconds), "stereo": stereo, "live_lines": len(transcript), "new_lines": len(added),
               "final_lines": len(final), "speech_to_text_s": round(t1 - t0), "final_s": round(t2 - t1),
               "notes_s": round(t3 - t2), "total_s": round(t3 - t0), "x_real_time": round((t3 - t0) / max(seconds, 1), 2),
               "note_problems": problems}
    return {"segments": added, "final_segments": final, "items": items, "flags": flags, "all_segments": everything}, timings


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
        # Live work on its own thread with this many CPU threads (0: one thing at a time).
        self.live_threads = int(os.environ.get("LIVE_THREADS", "0") or 0)
        self.asr_name = _env("ASR_MODEL_NAME", f"faster-whisper:{Path(self.whisper_dir).name}:int8")
        self.final_dir = os.environ.get("FINAL_WHISPER_MODEL_DIR") or None
        self.final_max_s = float(os.environ.get("FINAL_MAX_SECONDS", str(FINAL_MAX_SECONDS)))
        self.final_rate = float(os.environ.get("FINAL_X_REAL_TIME", str(FINAL_X_REAL_TIME)))
        self.final_name = (os.environ.get("FINAL_ASR_MODEL_NAME") or f"faster-whisper:{Path(self.final_dir).name}:int8"
                           if self.final_dir else None)
        self.note_name = _env("NOTE_MODEL_NAME", Path(self.note_model).stem)
        self.http = self._client()
        # (each thread its own connection)
        self.live_http = self._client() if self.split else self.http
        self._stt: SpeechToText | None = None  # the live speech model
        self._writer: NoteWriter | None = None  # live AI flags only (LIVE_LLM=1)
        self.live: dict[int, LiveSession] = {}
        self._live_lock = threading.Lock()  # (self.live, when split)
        self._last_live = 0.0
        self._last_final_claim = 0.0

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.api,
            headers={"Authorization": f"Bearer {self.token}", "User-Agent": "medconnect-scribe-worker",
                     "X-Worker-Version": VERSION},
            timeout=httpx.Timeout(60.0, connect=15.0),
        )

    @property
    def split(self) -> bool:
        """Live work on its own thread (LIVE_THREADS > 0)."""
        return self.live_on and self.live_threads > 0

    @property
    def _live_cpu(self) -> int:
        return self.live_threads if self.split else self.threads

    # ---- models

    def stt(self) -> SpeechToText:
        """The live speech model (one at a time: also the finished calls' one)."""
        if self._stt is None:
            self._stt = SpeechToText(self.whisper_dir, self._live_cpu)
        return self._stt

    def release_stt(self) -> None:
        """The live models (one at a time: to make room for the note model)."""
        if self._stt is not None:
            self._stt.close()
            self._stt = None
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    # ---- downloads

    def _pieces(self, sid: int, seqs: list[int], cache: dict[int, bytes] | None = None,
                http: httpx.Client | None = None) -> list[bytes]:
        cache = cache if cache is not None else {}
        for seq in seqs:
            if seq not in cache:
                r = (http or self.http).get(f"/internal/scribe/jobs/{sid}/chunks/{seq}")
                r.raise_for_status()
                cache[seq] = r.content
        return [cache[s] for s in sorted(seqs)]

    # ---- live

    def claim_live(self) -> dict | None:
        r = self.live_http.post("/internal/scribe/live/claim")
        if r.status_code == 404:  # an older server without live transcription
            self.live_on = False
            return None
        r.raise_for_status()
        return r.json()["job"]

    def process_live(self, job: dict) -> None:
        sid = job["session_id"]
        t0 = time.monotonic()
        with self._live_lock:
            state = self.live.setdefault(sid, LiveSession(job["content_type"]))
            state.touched = time.monotonic()
        pieces = self._pieces(sid, job["chunk_seqs"], state.pieces, self.live_http)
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
        r = self.live_http.post(f"/internal/scribe/live/{sid}/segments",
                                json={"segments": segments, "live_seq": live_seq, "live_until_ms": until})
        if r.status_code == 409:
            log.info("live %s: no longer live (stopped or deleted)", sid)
            return []
        r.raise_for_status()
        return r.json()["seg_ids"]

    def _live_flags(self, sid: int, state: LiveSession, categories: dict) -> None:
        t0 = time.monotonic()
        if self._writer is None:
            self._writer = NoteWriter(self.note_model, self._live_cpu)
        recent = state.lines[-40:]
        flags, problems = suggest_flags(self._writer, recent, categories)
        if problems:
            log.warning("live %s: AI flag problems: %s", sid, "; ".join(problems))
        if flags:
            r = self.live_http.post(f"/internal/scribe/live/{sid}/flags", json={"flags": flags})
            if r.status_code not in (200, 409):
                r.raise_for_status()
        log.info("live %s: AI flags on %d lines -> %d in %.1f s", sid, len(recent), len(flags), time.monotonic() - t0)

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

    def _tidy_live(self) -> None:
        now = time.monotonic()
        with self._live_lock:
            for sid in [s for s, st in self.live.items() if now - st.touched > 30 * 60]:
                del self.live[sid]  # (a call that ended long ago without a final job reaching us)
        if self._stt is not None and now - self._last_live > LIVE_IDLE_RELEASE:
            self.release_stt()

    def run_live(self) -> None:
        """The live thread (split): calls in progress, never waiting for a finished one."""
        log.info("live: own thread, %d CPU threads%s", self.live_threads, ", with AI flags" if self.live_llm else "")
        while self.live_on:
            try:
                if not self.run_live_once():
                    self._tidy_live()
                    time.sleep(self.live_poll)
            except httpx.HTTPError as e:
                log.warning("live: can't reach MedConnect (%s); retrying", type(e).__name__)
                time.sleep(max(self.live_poll, 30))
            except Exception:  # noqa: BLE001 — keep live transcription going for the next window
                log.exception("live: unexpected error")
                time.sleep(max(self.live_poll, 30))
        log.info("live: off (the server has no live transcription)")

    # ---- the end of a consultation

    def _live_first(self) -> None:
        """Between stretches of the final pass: calls in progress get their live windows first."""
        try:
            while self.run_live_once():
                pass
        except httpx.HTTPError as e:
            log.warning("live check during the final pass failed (%s)", type(e).__name__)

    def final_pass(self, doctor: np.ndarray, patient: np.ndarray, stereo: bool) -> list[Line] | None:
        if not self.final_dir:
            return None
        return final_transcript(self.final_dir, self.threads, doctor, patient, stereo, max_seconds=self.final_max_s,
                                x_real_time=self.final_rate, live_first=None if self.split else self._live_first)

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
        with self._live_lock:
            state = self.live.pop(sid, None)
        pieces = self._pieces(sid, job["chunk_seqs"], state.pieces if state else None)
        log.info("job %s (attempt %s): %d pieces, %d KB, %d live lines", sid, job["attempt"], len(pieces),
                 sum(map(len, pieces)) // 1024, len(job.get("transcript") or []))
        if self.split:  # (its own speech model; the live ones stay for the calls in progress)
            stt = SpeechToText(self.whisper_dir, self.threads)
            release = stt.close
        else:
            stt, release = self.stt(), self.release_stt
        try:
            result, timings = finish(
                stt, self.note_model, self.threads, pieces, job["content_type"],
                live_until_ms=job.get("live_until_ms", 0), transcript=job.get("transcript") or [],
                categories=job.get("flag_categories"), release_stt=release, final_pass=self.final_pass,
            )
        finally:
            if self.split:
                stt.close()  # (also when it failed before the notes)
        if timings["note_problems"]:
            log.warning("job %s: note model problems: %s", sid, "; ".join(timings["note_problems"]))
        log.info("job %s: %s s of audio (%s): %d live + %d new lines, %d final lines, %d note items, %d AI flags; "
                 "speech to text %s s, final pass %s s, notes %s s", sid, timings["audio_s"],
                 "stereo" if timings["stereo"] else "mono", timings["live_lines"], timings["new_lines"],
                 timings["final_lines"], len(result["items"]), len(result["flags"]), timings["speech_to_text_s"],
                 timings["final_s"], timings["notes_s"])
        asr = f"{self.asr_name}; final {self.final_name}" if result["final_segments"] else self.asr_name
        r = self.http.post(f"/internal/scribe/jobs/{sid}/result", json={
            "segments": result["segments"],
            "final_segments": result["final_segments"],
            "items": result["items"],
            "flags": result["flags"],
            "asr_model": asr[:100],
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

    def run(self) -> None:
        log.info("polling %s (live every %.0f s%s%s, finished recordings every %.0f s, %d threads)", self.api,
                 self.live_poll, ", with AI flags" if self.live_llm else "",
                 f", on its own thread with {self.live_threads} threads" if self.split else "", self.poll, self.threads)
        if self.split:
            threading.Thread(target=self.run_live, name="live", daemon=True).start()
        while True:
            try:
                if not self.split and self.run_live_once():
                    continue
                if time.monotonic() - self._last_final_claim >= self.poll:
                    self._last_final_claim = time.monotonic()
                    if self.run_once():
                        continue
                if not self.split:
                    self._tidy_live()
                time.sleep(self.poll if self.split or not self.live_on else self.live_poll)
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
        final_dir = os.environ.get("FINAL_WHISPER_MODEL_DIR")
        final_pass = (lambda d, p, s: final_transcript(
            final_dir, threads, d, p, s, max_seconds=float(os.environ.get("FINAL_MAX_SECONDS", str(FINAL_MAX_SECONDS))),
            x_real_time=float(os.environ.get("FINAL_X_REAL_TIME", str(FINAL_X_REAL_TIME))))) if final_dir else None
        result, timings = finish(stt, note_model, threads, pieces, content_type, release_stt=stt.close, final_pass=final_pass)
        print(json.dumps({"timings": timings, "segments": result["all_segments"], "final_segments": result["final_segments"],
                          "items": result["items"], "flags": result["flags"]}, ensure_ascii=False, indent=1))
        return
    worker = Worker()
    if args.once:
        worker.run_once()
    else:
        worker.run()


if __name__ == "__main__":
    main()
