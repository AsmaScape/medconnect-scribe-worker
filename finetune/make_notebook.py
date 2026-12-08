"""Writes finetune/whisper_finetune.ipynb: one notebook to upload to Colab or Kaggle and run, with
the training script and the evaluation tool's scoring code inside it (so nothing else needs
uploading). Run it again after changing any of those files; tests/test_finetune.py checks that
the notebook matches them.

    python finetune/make_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "finetune" / "whisper_finetune.ipynb"
FILES = ["evaluation/__init__.py", "evaluation/text.py", "evaluation/metrics.py", "finetune/finetune_whisper.py"]

INTRO = """# MedConnect: fine-tuning the live speech model on Urdu (experiment)

Fine-tunes Whisper small, the model behind the live transcript and its red-flag alerts, on Google
FLEURS Urdu read speech (CC BY 4.0), with some English so it keeps its English. It scores the
original and the fine-tuned model on the FLEURS test parts, which are never trained on.

**How to run**
1. Colab: *Runtime → Change runtime type → T4 GPU*. Kaggle: *Settings → Accelerator → GPU T4*, and
   *Internet on* (needs a verified phone number).
2. *Run all*. A quick check with a few clips runs first (a few minutes), then the real run (about
   an hour); the log shows progress. If the quick check fails, stop and send Claude its error.
3. At the end it downloads `whisper-small-ur-ft.zip` (about 500 MB; on Kaggle, from the *Output*
   panel). Put it in the `medconnect-scribe-worker` folder and tell Claude: it converts the model
   and runs the evaluation tool on the AI machine.

Nothing here touches MedConnect or any patient data."""

DOWNLOAD = """import shutil
shutil.make_archive("whisper-small-ur-ft", "zip", "out")
print(open("out/results.json", encoding="utf-8").read())
try:
    from google.colab import files  # Colab: download it
    files.download("whisper-small-ur-ft.zip")
except ImportError:
    print("Kaggle: download whisper-small-ur-ft.zip from the Output panel (/kaggle/working).")"""


def _code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def build() -> str:
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)},
        _code("!nvidia-smi -L\n%pip install -q soundfile\n"
              "import os\nfor d in ('medconnect/evaluation', 'medconnect/finetune'):\n    os.makedirs(d, exist_ok=True)"),
    ]
    for name in FILES:
        text = (ROOT / name).read_text(encoding="utf-8").replace("\r\n", "\n") or "# (a package)\n"
        cells.append(_code(f"%%writefile medconnect/{name}\n{text}"))
    # A quick check with a few clips first (a couple of minutes), so a problem shows before the hour-long run.
    cells.append(_code("!cd medconnect && python finetune/finetune_whisper.py --out ../out-smoke --smoke"))
    cells.append(_code("!cd medconnect && python finetune/finetune_whisper.py --out ../out"))
    cells.append(_code(DOWNLOAD))
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i}"  # (nbformat 4.5)
    notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                             "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    NOTEBOOK.write_text(build(), encoding="utf-8", newline="\n")
    print("wrote", NOTEBOOK)
