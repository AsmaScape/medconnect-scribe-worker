# MedConnect scribe worker

The AI side of MedConnect's consultation scribe. It runs on its own machine, asks MedConnect for
work (outgoing HTTPS only, with a secret worker token), and sends back:

- **live, during the call**: the transcript of each new 30-second audio piece (speech to text with
  faster-whisper, one channel per speaker: doctor left, patient right). MedConnect's server runs
  its red-flag rules and the doctor's allergy / medicine / history checks on every new line, so
  alerts reach the doctor within about a minute of something being said;
- **at the end**: the rest of the transcript, **draft notes and a summary** from a local model
  (Qwen3-4B-Instruct, GGUF, llama.cpp; each line citing the transcript lines it came from), and
  the model's **red-flag suggestions** (it catches indirect phrasings the rules miss).

The red-flag rules themselves live on the server (medconnect-backend, app/data/clinical/), so
they work even when this worker's model fails; the doctor's panel says plainly when this worker
is offline.

Nothing goes to an outside AI service. MedConnect deletes the audio once the result is in, and
the transcript once the doctor has reviewed the notes (or after 24 hours).

## Files

| Path | What |
|---|---|
| `worker.py` | The polling loop: live windows first, then finished recordings; `--file` / `--live-file` tests |
| `scribe/audio.py` | Joins the 30 s pieces, decodes them (ffmpeg), splits the two channels |
| `scribe/asr.py` | Speech to text per channel (whole recording or a live window), low-confidence marking, echo removal, numbering |
| `scribe/notes.py` | Draft notes and summary, and red-flag suggestions, with the local model |
| `evaluation/` | Measures quality on a recorded test set: speech-to-text errors, note facts, red flags (see `evaluation/README.md`) |
| `tests/` | `python -m pytest tests` (live window logic, the evaluation tool; no models needed) |

Memory: on a 4 GB machine only one model fits at a time. The speech model stays loaded while calls
are recorded and is released before the note model loads; a long final job delays live work for
other calls until it finishes. A bigger machine (8 vCPU / 16 GB) can run `LIVE_LLM=1`.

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
