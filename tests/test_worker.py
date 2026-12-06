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
