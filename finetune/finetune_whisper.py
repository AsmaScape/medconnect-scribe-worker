"""Fine-tunes the live speech model (Whisper small) on Urdu read speech: a documented experiment.

Data (Google FLEURS, CC BY 4.0, downloaded from Hugging Face):
- training: the Urdu (ur_pk) "train" part, plus a smaller share of English (en_us) "train" so
  the model doesn't forget English (doctors switch between the two);
- choosing the best epoch: the Urdu "dev" part;
- the result: the Urdu and English "test" parts, which are never trained on. Our evaluation
  cases (evaluation/, fleurs-ur, fleurs-en, fleurs-mixed) are built from the same test parts, so
  they stay unseen too. Training sentences that also occur in a test part are dropped.

Words are scored with the evaluation tool's own normalisation (evaluation/text.py), so the
figures compare with its reports. This is read speech, not consultations: a gain here is a hint,
and the model is used only if our evaluation tool confirms it on the AI machine.

Out (in --out): hf/ (the fine-tuned model, float16, Hugging Face format: convert it for the
worker with convert_model.py) and results.json (before/after word error rates, data sizes,
settings, versions).

Run on a GPU (Colab or Kaggle, T4; about an hour):  python finetune/finetune_whisper.py --out out
Check on a CPU with a few clips (minutes):           python finetune/finetune_whisper.py --out out-smoke --smoke
"""
import argparse
import io
import json
import math
import platform
import random
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.metrics import word_errors  # noqa: E402
from evaluation.text import normalise, words  # noqa: E402

BASE = "openai/whisper-small"
SR = 16000
CONFIGS = {"ur": "ur_pk", "en": "en_us"}
NAMES = {"ur": "urdu", "en": "english"}
MAX_LABEL_TOKENS = 440  # (Whisper's limit is 448, with the start tokens)


# ---- data

def _rows(config: str, split: str) -> list[tuple[str, str]]:
    """(audio file name, transcript) per recording; FLEURS has several speakers per sentence."""
    from huggingface_hub import hf_hub_download

    tsv = hf_hub_download("google/fleurs", f"data/{config}/{split}.tsv", repo_type="dataset")
    out = []
    with open(tsv, encoding="utf-8") as f:
        for line in f:
            r = line.rstrip("\n").split("\t")
            if len(r) > 2 and r[2].strip():
                out.append((r[1], r[2].strip()))  # file name, raw transcription
    return out


def _decode(data: bytes) -> np.ndarray:
    import soundfile

    audio, rate = soundfile.read(io.BytesIO(data), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != SR:
        raise ValueError(f"expected {SR} Hz audio, got {rate}")
    return audio


def load(lang: str, split: str, pick=None) -> list[dict]:
    """FLEURS clips: [{"lang", "file", "text", "audio"}]; `pick` chooses rows before decoding."""
    from huggingface_hub import hf_hub_download

    config = CONFIGS[lang]
    rows = _rows(config, split)
    if pick:
        rows = pick(rows)
    wanted = dict(rows)
    tar = hf_hub_download("google/fleurs", f"data/{config}/audio/{split}.tar.gz", repo_type="dataset")
    out = []
    with tarfile.open(tar) as t:
        for m in t:
            name = m.name.split("/")[-1]
            if name in wanted:
                out.append({"lang": lang, "file": name, "text": wanted[name], "audio": _decode(t.extractfile(m).read())})
    return out


def hours(items: list[dict]) -> float:
    return round(sum(len(x["audio"]) for x in items) / SR / 3600, 2)


# ---- model

def labels_for(tok, items: list[dict]):
    import torch

    seqs = []
    for x in items:
        tok.set_prefix_tokens(language=NAMES[x["lang"]], task="transcribe", predict_timestamps=False)
        ids = tok(x["text"]).input_ids
        if ids and ids[0] == tok.convert_tokens_to_ids("<|startoftranscript|>"):
            ids = ids[1:]  # (the model adds it back as the decoder's first token)
        seqs.append(ids)
    width = max(len(s) for s in seqs)
    out = torch.full((len(seqs), width), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s)
    return out


def features(fe, items: list[dict]):
    return fe([x["audio"] for x in items], sampling_rate=SR, return_tensors="pt").input_features


def transcribe(model, fe, tok, items: list[dict], device: str, batch: int) -> list[str]:
    import torch

    model.eval()
    out = []
    for i in range(0, len(items), batch):
        chunk = items[i: i + batch]
        lang = chunk[0]["lang"]
        assert all(x["lang"] == lang for x in chunk)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            ids = model.generate(input_features=features(fe, chunk).to(device), language=lang, task="transcribe",
                                 max_new_tokens=220)
        out += tok.batch_decode(ids, skip_special_tokens=True)
    return out


def wer(items: list[dict], hyps: list[str]) -> dict:
    total = {"ref": 0, "sub": 0, "del": 0, "ins": 0}
    for x, h in zip(items, hyps):
        for k, v in word_errors(words(x["text"]), words(h)).items():
            total[k] += v
    errors = total["sub"] + total["del"] + total["ins"]
    return {**total, "wer": round(100 * errors / max(total["ref"], 1), 1), "clips": len(items)}


def score(model, fe, tok, sets: dict[str, list[dict]], device: str, batch: int) -> dict:
    return {name: wer(items, transcribe(model, fe, tok, items, device, batch)) for name, items in sets.items()}


# ---- the experiment

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--en-share", type=float, default=0.3, help="English clips per Urdu clip in training")
    ap.add_argument("--en-test", type=int, default=400, help="English test clips scored (all Urdu ones are)")
    ap.add_argument("--dev-clips", type=int, default=250, help="Urdu dev clips scored after each epoch")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--smoke", action="store_true", help="a few clips on the CPU: checks the code, not the model")
    args = ap.parse_args()

    import torch
    import transformers
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizerFast

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() and not args.smoke else "cpu"
    t0 = time.monotonic()
    log = lambda *a: print(f"[{time.monotonic() - t0:6.0f} s]", *a, flush=True)  # noqa: E731
    log("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else platform.processor())

    # Data. (The smoke test trains on a few "dev" clips to keep the downloads small.)
    first = lambda n: (lambda rows: rows[:n])  # noqa: E731
    if args.smoke:
        args.epochs, args.batch, args.en_test, args.dev_clips = 1, 2, 3, 3
        train_ur = load("ur", "dev", first(6))
        train_en = load("en", "dev", first(2))
        dev = load("ur", "dev", lambda rows: rows[6:9])
        test = {"ur": load("ur", "test", first(3)), "en": load("en", "test", first(3))}
    else:
        sample = lambda n: (lambda rows: random.Random(args.seed).sample(rows, min(n, len(rows))))  # noqa: E731
        test = {"ur": load("ur", "test"), "en": load("en", "test", sample(args.en_test))}
        held_out = {normalise(x["text"]) for items in test.values() for x in items}
        train_ur = [x for x in load("ur", "train") if normalise(x["text"]) not in held_out]
        want_en = int(len(train_ur) * args.en_share)
        train_en = load("en", "train", sample(want_en))
        train_en = [x for x in train_en if normalise(x["text"]) not in held_out]
        dev = load("ur", "dev")
        random.Random(args.seed).shuffle(dev)
        dev = dev[: args.dev_clips]
    train = train_ur + train_en
    data = {"train_ur": [len(train_ur), hours(train_ur)], "train_en": [len(train_en), hours(train_en)],
            "dev_ur": [len(dev), hours(dev)], **{f"test_{k}": [len(v), hours(v)] for k, v in test.items()}}
    log("clips, hours:", data)

    fe = WhisperFeatureExtractor.from_pretrained(BASE)
    tok = WhisperTokenizerFast.from_pretrained(BASE)
    model = WhisperForConditionalGeneration.from_pretrained(BASE)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.config.apply_spec_augment, model.config.mask_time_prob = True, 0.05  # (a little regularisation)
    model.to(device)
    train = [x for x in train if len(labels_for(tok, [x])[0]) <= MAX_LABEL_TOKENS]

    log("scoring the original model…")
    before = score(model, fe, tok, {**test, "dev_ur": dev}, device, args.batch)
    log("before:", before)

    steps = args.epochs * math.ceil(len(train) / args.batch)
    warmup = max(1, steps // 10)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(steps - warmup, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best_state, best_epoch, best_wer = None, 0, math.inf
    epochs = []
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train)
        losses = []
        for i in range(0, len(train), args.batch):
            chunk = train[i: i + args.batch]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = model(input_features=features(fe, chunk).to(device), labels=labels_for(tok, chunk).to(device)).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            losses.append(float(loss))
            if step % 50 == 0:
                log(f"epoch {epoch} step {step}/{steps} loss {np.mean(losses[-50:]):.3f}")
        dev_wer = score(model, fe, tok, {"dev_ur": dev}, device, args.batch)["dev_ur"]["wer"]
        epochs.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 4), "dev_ur_wer": dev_wer})
        log(f"epoch {epoch}: loss {epochs[-1]['loss']}, Urdu dev WER {dev_wer}% (original {before['dev_ur']['wer']}%)")
        if dev_wer < best_wer:
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            best_epoch, best_wer = epoch, dev_wer

    # The epoch with the lowest Urdu dev WER (saved and reported even if it's worse than the original).
    model.load_state_dict(best_state)
    log(f"scoring epoch {best_epoch} on the test parts…")
    after = score(model, fe, tok, test, device, args.batch)
    log("after:", after)

    hf_dir = out_dir / "hf"
    model.config.apply_spec_augment = False
    model.to(torch.float16).save_pretrained(hf_dir)
    fe.save_pretrained(hf_dir)
    tok.save_pretrained(hf_dir)
    results = {
        "experiment": "Whisper small fine-tuned on FLEURS Urdu (+ some English) read speech",
        "base_model": BASE, "saved_epoch": best_epoch, "beat_original_on_dev": best_wer < before["dev_ur"]["wer"],
        "data_clips_hours": data, "settings": {k: v for k, v in vars(args).items() if k != "out"},
        "steps": steps, "epochs": epochs, "before": before, "after": after,
        "change_points": {k: round(after[k]["wer"] - before[k]["wer"], 1) for k in after},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "minutes": round((time.monotonic() - t0) / 60, 1),
        "licence": "FLEURS: CC BY 4.0 (Google). Whisper: MIT (OpenAI).",
    }
    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    log("saved", hf_dir, "and results.json; WER change (points):", results["change_points"])


if __name__ == "__main__":
    main()
