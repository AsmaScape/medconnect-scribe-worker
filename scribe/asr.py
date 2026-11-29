"""Speech to text (faster-whisper) and the transcript the notes and flags cite.

Each channel is transcribed on its own, so every line knows its speaker: left = doctor,
right = patient (a mono recording gives "unknown"). Settings follow the technical review:
VAD on (silence is where Whisper invents text), no conditioning on the previous text (stops
runaway repetition).

Language: Urdu or English only, chosen per channel. Whisper can't tell spoken Urdu from Hindi:
left to itself it called 84 of 100 FLEURS Urdu clips Hindi and wrote Devanagari (143% WER
against 37% with Urdu set). So its Hindi score counts as Urdu, and nothing else is allowed.

Lines Whisper was unsure of are kept but marked low-confidence; lines that are most likely
invented (high no-speech probability and low confidence together) are dropped. The thresholds
are starting values to tune on the evaluation set.
"""
import difflib
import gc
from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE

DROP_NO_SPEECH = 0.6
DROP_LOGPROB = -1.0
LOW_LOGPROB = -0.8
LOW_NO_SPEECH = 0.4
# The doctor's microphone can pick up the patient from the speakers: a doctor line overlapping a
# patient line with (nearly) the same words is that echo, and dropped.
ECHO_SIMILARITY = 0.6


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
        del self.model
        gc.collect()

    def _lines(self, audio: np.ndarray, speaker: str) -> list[Line]:
        if audio.size < SAMPLE_RATE // 2 or float(np.max(np.abs(audio))) < 1e-4:
            return []  # (a silent side: nothing to transcribe)
        language = self.language(audio)
        segments, _ = self.model.transcribe(
            audio,
            language=language,
            beam_size=self.beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
        )
        out = []
        for s in segments:
            text = s.text.strip()
            if not text:
                continue
            if s.no_speech_prob > DROP_NO_SPEECH and s.avg_logprob < DROP_LOGPROB:
                continue
            out.append(Line(
                speaker=speaker,
                start_ms=int(s.start * 1000),
                end_ms=int(s.end * 1000),
                text=text,
                lang=language,
                avg_logprob=round(float(s.avg_logprob), 3),
                low_confidence=s.avg_logprob < LOW_LOGPROB or s.no_speech_prob > LOW_NO_SPEECH,
            ))
        return out

    def transcribe(self, doctor: np.ndarray, patient: np.ndarray, stereo: bool) -> list[Line]:
        if not stereo:
            return self._lines(doctor, "unknown")
        return merge(self._lines(doctor, "doctor"), self._lines(patient, "patient"))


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


def numbered(lines: list[Line]) -> list[dict]:
    """The transcript as the server takes it: S001, S002, … in time order."""
    return [
        {
            "seg_id": f"S{i + 1:03d}",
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
