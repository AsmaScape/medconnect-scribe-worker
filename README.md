# MedConnect scribe worker

The AI side of MedConnect's consultation scribe. It runs on its own machine, asks MedConnect for
work (outgoing HTTPS only, with a secret worker token), and sends back:

- **live, during the call**: the transcript of each new 30-second audio piece (speech to text with
  faster-whisper, one channel per speaker: doctor left, patient right). MedConnect's server runs
  its red-flag rules and the doctor's allergy / medicine / history checks on every new line, so
  alerts reach the doctor within about a minute of something being said;
- **at the end**: the rest of the transcript, **draft notes and a summary** from a local model
  (Qwen3-4B-Instruct, GGUF, llama.cpp; each line citing the transcript lines it came from), and
  the model's **red-flag suggestions** (it catches indirect phrasings the rules miss);
- **optionally, also at the end**: a **final transcript**, the whole recording transcribed again
  by a more accurate, slower speech model (`FINAL_WHISPER_MODEL_DIR`, large-v3-turbo). The notes
  are written from it and cite it; the live lines and their alerts stay as they were.

The red-flag rules themselves live on the server (medconnect-backend, app/data/clinical/), so
they work even when this worker's model fails; the doctor's panel says plainly when this worker
is offline.

Nothing goes to an outside AI service. MedConnect deletes the audio once the result is in, and
the transcript once the doctor has reviewed the notes (or after 24 hours).

## Files

| Path | What |
|---|---|
| `worker.py` | The polling loop: live windows first, then finished recordings (or both side by side, `LIVE_THREADS`); `--file` / `--live-file` tests |
| `scribe/audio.py` | Joins the 30 s pieces, decodes them (ffmpeg), splits the two channels |
| `scribe/asr.py` | Speech to text per channel (whole recording or a live window), low-confidence marking, echo removal, numbering |
| `scribe/notes.py` | Draft notes and summary, and red-flag suggestions, with the local model |
| `evaluation/` | Measures quality on a recorded test set: speech-to-text errors, note facts, red flags (see `evaluation/README.md`) |
| `tests/` | `python -m pytest tests` (live window logic, the evaluation tool; no models needed) |

Memory: on a 4 GB machine only one big model fits at a time. The speech model stays loaded while
calls are recorded and is released before the note model loads; writing the notes delays live work
for other calls until it finishes.

**A bigger machine** (8 vCPU / 16 GB) runs live and after-call work side by side, so a call in
progress never waits for another call's notes:

```bash
# in .env (8 vCPU / 16 GB):
THREADS=6            # finished calls: the final pass, the notes, the AI flags
LIVE_THREADS=2       # live work on its own thread, with its own models
NOTE_CONTEXT=8192    # fewer split notes
LIVE_LLM=1           # the AI model's red flags during the call too
```

With all of it on, an estimated 9 GB is in use at the busiest moment (the live speech and note
models, plus the after-call note model; the after-call speech models are released first). Unset `LIVE_THREADS` (or 0) to go back to one
thing at a time.

**Final transcript** (optional). In our FLEURS test (read speech, about 9 minutes) large-v3-turbo
had 14% word errors against small's 24% (Urdu 20% against 34%, mixed 12% against 24%, English
about the same), but it took about 1.3 x the audio's length on 2 vCPUs and 2 GB of memory. So the
notes of a 10-minute call arrive about 13 minutes later. To switch it on:

```bash
venv/bin/python download_models.py --final     # models/faster-whisper-large-v3-turbo (1.6 GB)
# in .env:
FINAL_WHISPER_MODEL_DIR=models/faster-whisper-large-v3-turbo
```

- **Limit:** `FINAL_MAX_SECONDS` (default 1200) caps it. A recording it wouldn't finish in time
  (at `FINAL_X_REAL_TIME`, default 1.3) is skipped, and a pass that runs past the limit is given up.
  The notes then come from the live transcript.
- **Live calls first:** between stretches of speech it hands over to any call waiting to be
  transcribed. The live speech model stays loaded beside it (about 2.8 GB together). With
  `LIVE_THREADS` set, live work runs beside it instead, on its own CPU threads.
- **Server:** the backend must have the `scribe_segments.final` column (migration `d4a8f1c3e9b2`)
  before this is switched on; an older backend ignores the final lines and marks the notes citing
  them unsupported.

## Set up (Ubuntu)

```bash
sudo apt-get install -y ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 venv
uv pip install --python venv/bin/python -r requirements.txt \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
venv/bin/python download_models.py
cp .env.example .env        # set MEDCONNECT_API and SCRIBE_WORKER_TOKEN
venv/bin/python worker.py --once
sudo cp scribe-worker.service /etc/systemd/system/ && sudo systemctl enable --now scribe-worker
```

The backend needs the same token in its `.env` (`SCRIBE_WORKER_TOKEN`) and the scribe switched on
(`SCRIBE_ENABLED=true`).
