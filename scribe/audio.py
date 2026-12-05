"""From the recording's pieces to two 16 kHz mono tracks: the doctor (left) and the patient (right).

The browser hands over the recording in ~30 s pieces; in order they make one file. If the doctor
left and rejoined the call, recording started again: a new run, whose first piece carries its
own header. Each run is decoded on its own (ffmpeg) and the runs are joined end to end.
"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
EXTENSIONS = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".m4a",
              # local files only (the evaluation tool, worker.py --file): the server sends the above
              "audio/wav": ".wav", "audio/flac": ".flac", "audio/mpeg": ".mp3"}
# Left and right this alike = one mono source copied to both (no speaker separation possible).
SAME_CHANNEL_TOLERANCE = 1e-3


class AudioError(Exception):
    """The recording can't be decoded (not worth retrying)."""


def _starts_run(piece: bytes, content_type: str) -> bool:
    if content_type == "audio/webm":
        return piece[:4] == b"\x1a\x45\xdf\xa3"  # EBML header
    if content_type == "audio/mp4":
        return piece[4:8] == b"ftyp"
    if content_type == "audio/ogg":
        return b"OpusHead" in piece[:80]
    return False


def split_runs(pieces: list[bytes], content_type: str) -> list[bytes]:
    """The pieces (in order) grouped into recording runs, each a whole file."""
    runs: list[bytearray] = []
    for piece in pieces:
        if not runs or _starts_run(piece, content_type):
            runs.append(bytearray())
        runs[-1] += piece
    return [bytes(r) for r in runs if r]


def _decode(data: bytes, extension: str) -> np.ndarray:
    """One run -> int16 samples, shape (n, 2), 16 kHz."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"in{extension}"
        src.write_bytes(data)
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(src), "-ac", "2", "-ar", str(SAMPLE_RATE),
             "-f", "s16le", "-"],
            capture_output=True,
            timeout=600,
        )
    if result.returncode != 0 or not result.stdout:
        raise AudioError(f"ffmpeg couldn't decode the recording: {result.stderr.decode(errors='replace')[-200:]}")
    samples = np.frombuffer(result.stdout, dtype=np.int16)
    return samples[: len(samples) // 2 * 2].reshape(-1, 2)


def load_channels(pieces: list[bytes], content_type: str) -> tuple[np.ndarray, np.ndarray, bool]:
    """(doctor track, patient track, stereo?) as float32 in [-1, 1] at 16 kHz.

    `stereo` is False when both channels hold the same sound (a mono recording): then speaker
    labels can't come from the channels."""
    extension = EXTENSIONS.get(content_type)
    if extension is None:
        raise AudioError(f"Unsupported audio type {content_type}")
    runs = split_runs(pieces, content_type)
    if not runs:
        raise AudioError("The recording is empty")
    decoded = []
    for run in runs:
        try:
            decoded.append(_decode(run, extension))
        except AudioError:
            if len(runs) == 1:
                raise
            # A damaged run (e.g. its last piece never arrived) doesn't spoil the others.
    if not decoded:
        raise AudioError("None of the recording could be decoded")
    both = np.concatenate(decoded).astype(np.float32) / 32768.0
    left, right = np.ascontiguousarray(both[:, 0]), np.ascontiguousarray(both[:, 1])
    stereo = float(np.mean(np.abs(left - right))) > SAME_CHANNEL_TOLERANCE
    return left, right, stereo
