"""The worker's end-of-call job with the optional final transcript (no models, no server):
python -m pytest tests"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402
import numpy as np  # noqa: E402

import worker  # noqa: E402
from scribe.asr import Line  # noqa: E402
from scribe.audio import SAMPLE_RATE  # noqa: E402


def line(start, speaker, text):
    return Line(speaker, start, start + 1000, text, "ur", -0.2, False)


LIVE = [
    {"seg_id": "S001", "speaker": "doctor", "start_ms": 0, "end_ms": 1000, "text": "kya masla hai", "lang": "ur",
     "avg_logprob": -0.2, "low_confidence": False},
]


class FakeStt:
    def __init__(self, calls):
        self.calls = calls

    def transcribe(self, doctor, patient, stereo, offset_ms=0, **kw):
        self.calls.append("live tail")
        return [line(offset_ms + 500, "patient", "seene mein dard")]


class FakeWriter:
    def __init__(self, calls):
        self.calls = calls

    def __call__(self, model_path, threads):  # (stands in for the NoteWriter class)
        self.calls.append("note model loaded")
        return self

    def write(self, segments):
        self.calls.append(("notes from", [s["seg_id"] for s in segments]))
        return [{"field": "summary", "text": "x", "seg_ids": [segments[0]["seg_id"]]}], []

    def close(self):
        pass


def run_finish(monkeypatch, final_lines):
    calls = []
    audio = np.zeros(60 * SAMPLE_RATE, dtype=np.float32)
    monkeypatch.setattr(worker, "load_channels", lambda pieces, ct: (audio, audio, True))
    monkeypatch.setattr(worker, "NoteWriter", FakeWriter(calls))

    def flags(writer, segments, categories):
        calls.append(("flags from", [s["seg_id"] for s in segments]))
        return [], []

    monkeypatch.setattr(worker, "suggest_flags", flags)

    def final_pass(doctor, patient, stereo):
        calls.append("final pass")
        return final_lines

    result, timings = worker.finish(FakeStt(calls), "notes.gguf", 2, [b"x"], "audio/webm", live_until_ms=30_000,
                                    transcript=LIVE, release_stt=lambda: calls.append("speech models released"),
                                    final_pass=final_pass)
    return result, timings, calls


def test_with_a_final_transcript_the_notes_cite_it_and_the_flags_stay_on_the_live_lines(monkeypatch):
    final = [line(0, "doctor", "Kya masla hai?"), line(30_500, "patient", "Seene mein dard hai.")]
    result, timings, calls = run_finish(monkeypatch, final)
    assert [s["seg_id"] for s in result["final_segments"]] == ["F001", "F002"]
    assert result["final_segments"][1]["text"] == "Seene mein dard hai."
    assert [s["seg_id"] for s in result["segments"]] == ["S002"]  # the live tail continues the numbering
    assert ("notes from", ["F001", "F002"]) in calls
    assert ("flags from", ["S001", "S002"]) in calls  # (the alerts quote the live lines)
    assert result["items"][0]["seg_ids"] == ["F001"]
    # The live tail first, then the final pass (the live model still loaded for calls), then the
    # speech models released before the note model loads.
    assert calls[:4] == ["live tail", "final pass", "speech models released", "note model loaded"]
    assert timings["final_lines"] == 2 and "final_s" in timings


def test_without_a_final_transcript_the_notes_use_the_live_one(monkeypatch):
    for nothing in (None, []):
        result, timings, calls = run_finish(monkeypatch, nothing)
        assert result["final_segments"] == []
        assert ("notes from", ["S001", "S002"]) in calls
        assert timings["final_lines"] == 0


class FakeFinalModel:
    made = []

    def __init__(self, model_dir, threads, stretches=3):
        self.closed = False
        self.stretches = stretches
        FakeFinalModel.made.append(self)

    def transcribe(self, doctor, patient, stereo, between=None):
        out = []
        for i in range(self.stretches):
            out.append(line(i * 2000, "doctor", f"line {i}"))
            between()
        return out

    def close(self):
        self.closed = True


def audio(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def test_the_final_pass_is_skipped_when_it_would_not_finish_in_time(monkeypatch):
    FakeFinalModel.made = []
    monkeypatch.setattr(worker, "SpeechToText", FakeFinalModel)
    # 15 minutes at 1.3 x = 1170 s: within 1200 s; 16 minutes isn't.
    assert worker.final_transcript("turbo", 2, audio(16 * 60), audio(16 * 60), True, max_seconds=1200,
                                   x_real_time=1.3) is None
    assert FakeFinalModel.made == []  # (not even loaded)
    lines = worker.final_transcript("turbo", 2, audio(15 * 60), audio(15 * 60), True, max_seconds=1200, x_real_time=1.3)
    assert [x.text for x in lines] == ["line 0", "line 1", "line 2"]
    assert FakeFinalModel.made[-1].closed


def test_live_calls_go_first_between_stretches(monkeypatch):
    monkeypatch.setattr(worker, "SpeechToText", FakeFinalModel)
    live = []
    lines = worker.final_transcript("turbo", 2, audio(60), audio(60), True, live_first=lambda: live.append(1))
    assert len(lines) == 3 and len(live) == 3


def test_a_final_pass_running_past_its_limit_is_given_up(monkeypatch):
    FakeFinalModel.made = []
    monkeypatch.setattr(worker, "SpeechToText", FakeFinalModel)
    clock = iter([0.0, 10.0, 70.0, 130.0, 190.0])  # the start, then after each stretch
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    # 60 s of audio at 1.3 x = 78 s, within the 100 s limit; but it's still going at 130 s.
    assert worker.final_transcript("turbo", 2, audio(60), audio(60), True, max_seconds=100, x_real_time=1.3) is None
    assert FakeFinalModel.made[-1].closed  # (its memory released either way)


def bare_worker(**attrs):
    w = worker.Worker.__new__(worker.Worker)
    w.__dict__.update(attrs)
    return w


def test_the_worker_hands_over_to_every_waiting_live_call_and_survives_a_network_error():
    waiting = iter([True, True, False])
    w = bare_worker()
    w.run_live_once = lambda: next(waiting)
    w._live_first()
    assert next(waiting, "done") == "done"  # asked until nothing was waiting

    def down():
        raise httpx.ConnectError("no route")

    w.run_live_once = down
    w._live_first()  # (logged, not raised: the final pass carries on)


def test_no_final_model_means_no_final_pass():
    w = bare_worker(final_dir=None)
    assert w.final_pass(audio(1), audio(1), True) is None


# ---- split: live work on its own thread (LIVE_THREADS)

class FakeHttp:
    def __init__(self):
        self.posts = []

    def get(self, url):
        return SimpleNamespace(content=b"piece", raise_for_status=lambda: None)

    def post(self, url, json=None):
        self.posts.append(url)
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {})


def job_worker(monkeypatch, live_threads):
    """A worker (no server, no models) that records which speech models it used for a finished call."""
    made, calls = [], []

    class Model:
        def __init__(self, model_dir, threads):
            self.threads, self.closed = threads, False
            made.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(worker, "SpeechToText", Model)

    def finish(stt, note_model, threads, pieces, content_type, *, release_stt, final_pass, **kw):
        calls.append({"stt": stt, "threads": threads, "released": release_stt})
        return {"segments": [], "final_segments": [], "items": [], "flags": []}, {
            "note_problems": [], "audio_s": 60, "stereo": True, "live_lines": 0, "new_lines": 0, "final_lines": 0,
            "speech_to_text_s": 1, "final_s": 0, "notes_s": 1}

    monkeypatch.setattr(worker, "finish", finish)
    w = bare_worker(live_on=True, live_threads=live_threads, threads=6, whisper_dir="small", note_model="n.gguf",
                    note_name="n", asr_name="small", final_name=None, final_dir=None, http=FakeHttp(),
                    _stt=None, _writer=None, live={}, _live_lock=worker.threading.Lock())
    w.live_http = FakeHttp() if live_threads else w.http
    return w, made, calls


JOB = {"session_id": 7, "attempt": 1, "chunk_seqs": [0], "content_type": "audio/webm"}


def test_split_a_finished_call_gets_its_own_speech_model_and_leaves_the_live_ones_loaded(monkeypatch):
    w, made, calls = job_worker(monkeypatch, live_threads=2)
    live_model = w.stt()
    assert live_model.threads == 2  # (the live share of the CPU)
    w.process(JOB)
    own = calls[0]["stt"]
    assert own is not live_model and own.threads == 6 and own.closed
    calls[0]["released"]()  # what finish() calls before the note model loads
    assert w._stt is live_model and not live_model.closed  # calls in progress keep theirs
    assert w.http.posts == ["/internal/scribe/jobs/7/result"] and w.live_http.posts == []


def test_one_at_a_time_a_finished_call_uses_the_live_model_and_releases_it_for_the_notes(monkeypatch):
    w, made, calls = job_worker(monkeypatch, live_threads=0)
    w.process(JOB)
    assert calls[0]["stt"] is made[0] and made[0].threads == 6 and len(made) == 1
    calls[0]["released"]()
    assert w._stt is None and made[0].closed


def test_split_the_final_pass_does_not_hand_over_to_live_calls(monkeypatch):
    seen = {}
    monkeypatch.setattr(worker, "final_transcript", lambda *a, live_first=None, **kw: seen.setdefault("lf", live_first))
    for live_threads, handover in ((2, False), (0, True)):
        seen.clear()
        w = bare_worker(final_dir="turbo", threads=6, final_max_s=1200, final_rate=1.3, live_on=True,
                        live_threads=live_threads)
        w.final_pass(audio(1), audio(1), True)
        assert (seen["lf"] is not None) == handover


def test_split_needs_live_on():
    assert bare_worker(live_on=True, live_threads=2).split
    assert not bare_worker(live_on=False, live_threads=2).split
    assert not bare_worker(live_on=True, live_threads=0).split


def test_the_live_thread_survives_errors_and_stops_when_the_server_has_no_live_transcription(monkeypatch):
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: 0.0, sleep=lambda s: None))
    w = bare_worker(live_on=True, live_threads=2, live_llm=False, live_poll=5, live={}, _stt=None,
                    _last_live=0.0, _live_lock=worker.threading.Lock())
    steps = iter(["work", "network", "bug", "idle", "off"])

    def once():
        step = next(steps)
        if step == "network":
            raise httpx.ConnectError("no route")
        if step == "bug":
            raise ValueError("unexpected")
        if step == "off":
            w.live_on = False  # (a 404 from an older server)
        return step == "work"

    w.run_live_once = once
    w.run_live()  # returns: live transcription is off
    assert next(steps, "done") == "done"
