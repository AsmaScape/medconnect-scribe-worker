"""Speech to text (faster-whisper) and the transcript the notes and flags cite.

Each channel is transcribed on its own, so every line knows its speaker: left = doctor,
right = patient (a mono recording gives "unknown"). Settings follow the technical review:
VAD on (silence is where Whisper invents text), no conditioning on the previous text (stops
runaway repetition).

Each stretch of speech is transcribed on its own: VAD finds where someone speaks, stretches
less than JOIN_GAP_S apart are joined (up to MAX_STRETCH_S), and Whisper gets one stretch at a
time. faster-whisper's own VAD option instead glues all the speech together into 30-second
blocks; on a channel that is silent while the other person talks, Whisper then skipped whole
sentences (6 of 48 in our FLEURS test; transcribing stretch by stretch lost none, and WER fell
from 30.5% to 23.7%, for about 40% more time).

Language: Urdu or English only, chosen per channel. Whisper can't tell spoken Urdu from Hindi:
left to itself it called 84 of 100 FLEURS Urdu clips Hindi and wrote Devanagari (143% WER
against 37% with Urdu set). So its Hindi score counts as Urdu, and nothing else is allowed.

Lines Whisper was unsure of are kept but marked low-confidence; lines that are most likely
invented (high no-speech probability and low confidence together) are dropped. The thresholds
are starting values to tune on the evaluation set.

Live transcription works on a window of the recording (from where the transcript reaches to the
newest audio): `transcribe(..., offset_ms=…, languages=…)` gives times in the whole recording
and reuses each channel's language once known (detecting it on a few seconds of speech is
unreliable). `hold_back` keeps a line that may still be going on at the window's end for the next
window, so a sentence isn't cut in two.

`transcribe(..., between=f)` calls f after each stretch: the worker's final pass uses it to give
live calls priority and to stop at its time limit (f raises).
"""
import difflib
import gc
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE

DROP_NO_SPEECH = 0.6
DROP_LOGPROB = -1.0
LOW_LOGPROB = -0.8
LOW_NO_SPEECH = 0.4
# Live windows: a line ending this close to the window's end waits for the next window; a window
# this long is taken as it is. A channel's language is fixed once this much audio was heard.
HOLD_MS = 1500
MAX_WINDOW_MS = 75_000
LANGUAGE_SURE_SECONDS = 8
# The doctor's microphone can pick up the patient from the speakers: a doctor line overlapping a
# patient line with (nearly) the same words is that echo, and dropped.
ECHO_SIMILARITY = 0.6
# Stretches of speech: a pause this long ends one (VAD), stretches closer than JOIN_GAP_S are
# transcribed together, but never more than MAX_STRETCH_S at once (Whisper's window is 30 s).
MIN_SILENCE_MS = 500
SPEECH_PAD_MS = 300
JOIN_GAP_S = 1.0
MAX_STRETCH_S = 28.0


@dataclass
class Line:
    speaker: str
    start_ms: int
    end_ms: int
    text: str
    lang: str | None
    avg_logprob: float
    low_confidence: bool


class SpeechToText:
    def __init__(self, model_dir: str, threads: int, beam_size: int = 2):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=threads)
        self.beam_size = beam_size

    def language(self, audio: np.ndarray) -> str:
        """"ur" or "en" for this channel: Whisper's language scores with Hindi counted as Urdu."""
        try:
            _, _, scores = self.model.detect_language(audio, vad_filter=True, language_detection_segments=3)
        except Exception:  # (too little speech to judge)
            return "ur"
        p = dict(scores)
        return "en" if p.get("en", 0.0) > p.get("ur", 0.0) + p.get("hi", 0.0) else "ur"

    def close(self) -> None:
        self.model = None  # (twice is fine)
        gc.collect()

    def _lines(self, audio: np.ndarray, speaker: str, *, offset_ms: int = 0, languages: dict | None = None,
               between: Callable[[], None] | None = None) -> list[Line]:
        if audio.size < SAMPLE_RATE // 2 or float(np.max(np.abs(audio))) < 1e-4:
            return []  # (a silent side: nothing to transcribe)
        if languages is not None and speaker in languages:
            language = languages[speaker]
        else:
            language = self.language(audio)
            if languages is not None and audio.size >= LANGUAGE_SURE_SECONDS * SAMPLE_RATE:
                languages[speaker] = language
        out = []
        for start, end in self._stretches(audio):
            segments, _ = self.model.transcribe(
                audio[start:end],
                language=language,
                beam_size=self.beam_size,
                vad_filter=False,  # (already speech)
                condition_on_previous_text=False,
            )
            at_ms = offset_ms + start * 1000 // SAMPLE_RATE
            for s in segments:
                text = s.text.strip()
                if not text:
                    continue
                if s.no_speech_prob > DROP_NO_SPEECH and s.avg_logprob < DROP_LOGPROB:
                    continue
                out.append(Line(
                    speaker=speaker,
                    start_ms=at_ms + int(s.start * 1000),
                    end_ms=at_ms + int(s.end * 1000),
                    text=text,
                    lang=language,
                    avg_logprob=round(float(s.avg_logprob), 3),
                    low_confidence=s.avg_logprob < LOW_LOGPROB or s.no_speech_prob > LOW_NO_SPEECH,
                ))
            if between:
                between()
        return out

    def _stretches(self, audio: np.ndarray) -> list[tuple[int, int]]:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        found = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=MIN_SILENCE_MS, speech_pad_ms=SPEECH_PAD_MS))
        return join_stretches([(t["start"], t["end"]) for t in found])

    def transcribe(self, doctor: np.ndarray, patient: np.ndarray, stereo: bool, *, offset_ms: int = 0,
                   languages: dict | None = None, between: Callable[[], None] | None = None) -> list[Line]:
        """Both channels (already cut to the window that starts `offset_ms` into the recording)."""
        kw = {"offset_ms": offset_ms, "languages": languages, "between": between}
        if not stereo:
            return self._lines(doctor, "unknown", **kw)
        return merge(self._lines(doctor, "doctor", **kw), self._lines(patient, "patient", **kw))


def join_stretches(stretches: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """(start, end) sample ranges of speech, in order: those less than JOIN_GAP_S apart joined,
    as long as the result stays within MAX_STRETCH_S (a longer single stretch stays as it is)."""
    out: list[tuple[int, int]] = []
    for start, end in stretches:
        if out and start - out[-1][1] < JOIN_GAP_S * SAMPLE_RATE and end - out[-1][0] <= MAX_STRETCH_S * SAMPLE_RATE:
            out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out


def window(track: np.ndarray, start_ms: int) -> np.ndarray:
    """The track from `start_ms` on."""
    return track[start_ms * SAMPLE_RATE // 1000:]


def hold_back(lines: list[Line], window_end_ms: int, window_start_ms: int) -> tuple[list[Line], int]:
    """(lines to keep now, where the transcript now reaches). A line ending within HOLD_MS of
    the window's end may still be going on: it and everything after it wait for the next
    window — unless the window is already long (the speaker never paused)."""
    if window_end_ms - window_start_ms >= MAX_WINDOW_MS:
        return lines, window_end_ms
    cut = next((i for i, line in enumerate(lines) if line.end_ms >= window_end_ms - HOLD_MS), None)
    if cut is None:
        return lines, window_end_ms
    return lines[:cut], max(window_start_ms, lines[cut].start_ms)


def _overlaps(a: Line, b: Line) -> bool:
    return a.start_ms < b.end_ms and b.start_ms < a.end_ms


def merge(doctor: list[Line], patient: list[Line]) -> list[Line]:
    """Both speakers' lines in time order, without the doctor-side echo of the patient."""
    kept = [
        d for d in doctor
        if not any(
            _overlaps(d, p) and difflib.SequenceMatcher(None, d.text.lower(), p.text.lower()).ratio() >= ECHO_SIMILARITY
            for p in patient
        )
    ]
    return sorted(kept + patient, key=lambda line: (line.start_ms, line.speaker != "doctor"))


def as_dicts(lines: list[Line]) -> list[dict]:
    """Lines as the server takes them during the call (it numbers them)."""
    return [
        {
            "speaker": line.speaker,
            "start_ms": line.start_ms,
            "end_ms": max(line.end_ms, line.start_ms),
            "text": line.text[:2000],
            "lang": (line.lang or None) and line.lang[:8],
            "avg_logprob": line.avg_logprob,
            "low_confidence": line.low_confidence,
        }
        for line in lines
    ]


def numbered(lines: list[Line], first: int = 1, prefix: str = "S") -> list[dict]:
    """The transcript as the server takes it at the end: S001, S002, … in time order (numbers
    continue after the live transcript's); the final transcript is F001, F002, …"""
    return [
        {
            "seg_id": f"{prefix}{i + first:03d}",
            "speaker": line.speaker,
            "start_ms": line.start_ms,
            "end_ms": max(line.end_ms, line.start_ms),
            "text": line.text[:2000],
            "lang": (line.lang or None) and line.lang[:8],
            "avg_logprob": line.avg_logprob,
            "low_confidence": line.low_confidence,
        }
        for i, line in enumerate(lines)
    ]
