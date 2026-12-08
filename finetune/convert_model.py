"""Converts the fine-tuned model (finetune_whisper.py's hf/ folder) into the worker's format
(CTranslate2, as in models/faster-whisper-small), then checks that faster-whisper loads it the
way the worker does (int8 on the CPU) and transcribes a clip.

Needs transformers, torch, ctranslate2 and faster-whisper, the same ctranslate2 version as the
AI machine (requirements.txt), so the converted model loads there:

    python finetune/convert_model.py out/hf models/faster-whisper-small-ur-ft [--check clip.wav]
"""
import argparse
import shutil
from pathlib import Path


def convert(hf_dir: Path, out_dir: Path) -> None:
    from ctranslate2.converters import TransformersConverter

    TransformersConverter(str(hf_dir), copy_files=["tokenizer.json", "preprocessor_config.json"]).convert(
        str(out_dir), quantization="float16", force=True)
    results = hf_dir.parent / "results.json"
    if results.exists():
        shutil.copy(results, out_dir / "finetune-results.json")  # (how it was made, beside it)


def check(out_dir: Path, clip: Path | None) -> str:
    import numpy as np
    from faster_whisper import WhisperModel

    model = WhisperModel(str(out_dir), device="cpu", compute_type="int8", cpu_threads=2)
    audio = (str(clip) if clip else np.zeros(16000, dtype=np.float32))
    segments, info = model.transcribe(audio, language="ur", beam_size=2, vad_filter=False,
                                      condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segments)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("hf_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--check", help="a clip to transcribe after converting (default: a second of silence)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    convert(Path(args.hf_dir), out_dir)
    print("converted:", sorted(p.name for p in out_dir.iterdir()))
    print("faster-whisper loads it; transcript:", repr(check(out_dir, Path(args.check) if args.check else None)))


if __name__ == "__main__":
    main()
