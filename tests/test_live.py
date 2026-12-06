"""Live transcription's window logic (no models needed): python -m pytest tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from scribe.asr import Line, hold_back, numbered, window  # noqa: E402
from scribe.audio import SAMPLE_RATE  # noqa: E402


def line(start, end, speaker="patient", text="x"):
    return Line(speaker, start, end, text, "ur", -0.2, False)


def test_a_line_still_going_at_the_window_end_waits_for_the_next_window():
    lines = [line(31_000, 35_000), line(40_000, 59_200)]
    keep, until = hold_back(lines, window_end_ms=60_000, window_start_ms=30_000)
    assert keep == lines[:1] and until == 40_000


def test_a_window_with_nothing_at_its_end_is_taken_whole():
    lines = [line(31_000, 35_000), line(40_000, 50_000)]
    assert hold_back(lines, 60_000, 30_000) == (lines, 60_000)


def test_a_long_window_is_never_held_forever():
    lines = [line(0, 89_900)]
    assert hold_back(lines, 90_000, 0) == (lines, 90_000)


def test_window_cuts_the_track_at_the_right_sample():
    track = np.arange(SAMPLE_RATE * 3, dtype=np.float32)
    assert window(track, 1500)[0] == SAMPLE_RATE * 1.5


def test_numbering_continues_after_the_live_transcript():
    segs = numbered([line(0, 1000), line(2000, 3000)], first=42)
    assert [s["seg_id"] for s in segs] == ["S042", "S043"]


# ---- speech stretches (each transcribed on its own)

from types import SimpleNamespace  # noqa: E402

from scribe import asr  # noqa: E402
from scribe.asr import SpeechToText, join_stretches  # noqa: E402

S = SAMPLE_RATE


def test_stretches_close_together_are_joined_but_never_past_the_limit():
    assert join_stretches([]) == []
    # 0.5 s apart -> one; 3 s apart -> separate.
    assert join_stretches([(0, 2 * S), (int(2.5 * S), 4 * S), (7 * S, 8 * S)]) == [(0, 4 * S), (7 * S, 8 * S)]
    # Close together but the joined stretch would pass MAX_STRETCH_S: kept apart.
    long = int(asr.MAX_STRETCH_S * S)
    assert join_stretches([(0, long - S), (long - S // 2, long + 2 * S)]) == [(0, long - S), (long - S // 2, long + 2 * S)]
    # One stretch longer than the limit stays whole.
    assert join_stretches([(0, 40 * S)]) == [(0, 40 * S)]


class FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **kw):
        self.calls.append((len(audio), kw))
        seg = SimpleNamespace(text=" hello ", start=0.5, end=1.5, no_speech_prob=0.1, avg_logprob=-0.3)
        junk = SimpleNamespace(text="Thanks.", start=1.6, end=1.9, no_speech_prob=0.9, avg_logprob=-1.5)
        return iter([seg, junk]), None


def test_each_stretch_is_transcribed_alone_with_times_in_the_whole_recording():
    stt = SpeechToText.__new__(SpeechToText)
    stt.model, stt.beam_size = FakeModel(), 2
    stt._stretches = lambda audio: [(10 * S, 12 * S), (30 * S, 33 * S)]
    audio = np.full(40 * S, 0.1, dtype=np.float32)
    lines = stt._lines(audio, "doctor", offset_ms=60_000, languages={"doctor": "en"})
    assert [(x.start_ms, x.end_ms, x.text) for x in lines] == [(70_500, 71_500, "hello"), (90_500, 91_500, "hello")]
    assert [n for n, _ in stt.model.calls] == [2 * S, 3 * S]  # only the speech, a stretch at a time
    assert all(kw["vad_filter"] is False and kw["condition_on_previous_text"] is False for _, kw in stt.model.calls)


def test_transcribe_gives_both_speakers_in_time_order():
    stt = SpeechToText.__new__(SpeechToText)
    stt.model, stt.beam_size = FakeModel(), 2
    stt._stretches = lambda audio: [(2 * S, 4 * S)] if audio[0] > 0.15 else [(5 * S, 7 * S)]
    doctor = np.full(10 * S, 0.2, dtype=np.float32)
    patient = np.full(10 * S, 0.1, dtype=np.float32)
    lines = stt.transcribe(doctor, patient, True, offset_ms=0, languages={"doctor": "en", "patient": "ur"})
    assert [(x.speaker, x.start_ms) for x in lines] == [("doctor", 2_500), ("patient", 5_500)]
    assert [x.lang for x in lines] == ["en", "ur"]
    mono = stt.transcribe(doctor, patient, False, languages={"unknown": "ur"})
    assert [x.speaker for x in mono] == ["unknown"]


def test_the_final_transcript_is_numbered_f001_on():
    segs = numbered([line(0, 1000), line(2000, 3000)], prefix="F")
    assert [s["seg_id"] for s in segs] == ["F001", "F002"]


def test_between_is_called_after_each_stretch_and_can_stop_the_pass():
    stt = SpeechToText.__new__(SpeechToText)
    stt.model, stt.beam_size = FakeModel(), 2
    stt._stretches = lambda audio: [(1 * S, 2 * S), (3 * S, 4 * S), (5 * S, 6 * S)]
    audio = np.full(8 * S, 0.1, dtype=np.float32)
    seen = []
    lines = stt.transcribe(audio, audio, False, languages={"unknown": "ur"}, between=lambda: seen.append(len(stt.model.calls)))
    assert seen == [1, 2, 3] and len(lines) == 3  # after each stretch, never before the first

    class Stop(Exception):
        pass

    def stop():
        raise Stop

    stt.model = FakeModel()
    try:
        stt.transcribe(audio, audio, False, languages={"unknown": "ur"}, between=stop)
        raise AssertionError("not stopped")
    except Stop:
        assert len(stt.model.calls) == 1  # stopped after the first stretch
