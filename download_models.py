"""Download the models into models/ (once): Whisper small (CTranslate2, MIT) and the note model,
Qwen3-4B-Instruct-2507 Q4_K_M (GGUF, Apache 2.0; quantised by Unsloth, the Qwen team publishes no
GGUF of it). Qwen2.5-1.5B-Instruct (Qwen's own GGUF) is the small fallback: faster, but its notes
were much worse in our first test (it invented history and misplaced facts)."""
from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download("Systran/faster-whisper-small", local_dir="models/faster-whisper-small")
hf_hub_download("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", local_dir="models")
print("models ready")
