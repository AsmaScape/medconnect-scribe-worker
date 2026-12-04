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
