# MedConnect scribe worker

The AI side of MedConnect's consultation scribe. It runs on its own machine, asks MedConnect for
recorded consultations (outgoing HTTPS only, with a secret worker token), and sends back:

- the **transcript**: speech to text with faster-whisper, one channel per speaker (doctor left,
  patient right);
- **red-flag candidates**: a rules engine with English, Urdu and Roman-Urdu terms and context cues
  (`rules/red_flags.yaml`, a starter list for clinical and native-speaker review);
- **draft notes and a summary**: a small local model (Qwen2.5-1.5B-Instruct, GGUF, llama.cpp),
  each line citing the transcript lines it came from.

Nothing goes to an outside AI service. MedConnect deletes the audio once the result is in, and
the transcript once the doctor has reviewed the notes (or after 24 hours).

## Files

| Path | What |
|---|---|
| `worker.py` | The polling loop: claim a job, process it, send the result or report a failure |
| `scribe/audio.py` | Joins the 30 s pieces, decodes them (ffmpeg), splits the two channels |
| `scribe/asr.py` | Speech to text per channel, low-confidence marking, echo removal, S001… numbering |
| `scribe/rules.py` | The red-flag rules engine |
| `scribe/notes.py` | Draft notes and summary with the local model, held to a JSON schema |
| `rules/red_flags.yaml` | Rule terms and context cues (versioned) |
| `tests/` | `python -m pytest tests` (rules; no models needed) |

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
