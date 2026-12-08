"""The fine-tuning experiment's scoring and notebook (no models, no downloads): python -m pytest tests"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finetune import finetune_whisper as ft  # noqa: E402
from finetune import make_notebook  # noqa: E402


def clip(text, seconds=1.0, lang="ur"):
    return {"lang": lang, "file": "x.wav", "text": text, "audio": np.zeros(int(seconds * ft.SR), np.float32)}


def test_word_errors_use_the_evaluation_tools_normalisation():
    items = [clip("سینے میں درد ہے۔"), clip("Chest pain, since yesterday.", lang="en")]
    # Punctuation (including the Urdu full stop) and case don't count; one word wrong out of 8 does.
    hyps = ["سینے میں درد ہے", "chest pain since today"]
    assert ft.wer(items, hyps) == {"ref": 8, "sub": 1, "del": 0, "ins": 0, "wer": 12.5, "clips": 2}
    assert ft.wer([clip("ایک دو")], [""])["wer"] == 100.0  # (nothing heard: all deleted)


def test_hours():
    assert ft.hours([clip("a", 1800), clip("b", 1800)]) == 1.0


def test_the_notebook_carries_the_current_code():
    committed = (ROOT / "finetune" / "whisper_finetune.ipynb").read_text(encoding="utf-8")
    assert committed == make_notebook.build(), "run: python finetune/make_notebook.py"
    cells = ["".join(c["source"]) for c in json.loads(committed)["cells"]]
    script = (ROOT / "finetune" / "finetune_whisper.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert any(c == "%%writefile medconnect/finetune/finetune_whisper.py\n" + script for c in cells)
    assert any("finetune_whisper.py --out" in c for c in cells)
