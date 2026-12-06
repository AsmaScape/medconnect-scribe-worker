"""Download the models into models/ (once): Whisper small (CTranslate2, MIT) and the note model,
Qwen3-4B-Instruct-2507 Q4_K_M (GGUF, Apache 2.0; quantised by Unsloth, the Qwen team publishes no
GGUF of it). Qwen2.5-1.5B-Instruct (Qwen's own GGUF) is the small fallback: faster, but its notes
were much worse in our first test (it invented history and misplaced facts).

`--final` also downloads Whisper large-v3-turbo (CTranslate2, MIT) for the optional final
transcript (FINAL_WHISPER_MODEL_DIR)."""
import sys

from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download("Systran/faster-whisper-small", local_dir="models/faster-whisper-small")
hf_hub_download("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", local_dir="models")
if "--final" in sys.argv:
    snapshot_download("mobiuslabsgmbh/faster-whisper-large-v3-turbo", local_dir="models/faster-whisper-large-v3-turbo")
print("models ready")
