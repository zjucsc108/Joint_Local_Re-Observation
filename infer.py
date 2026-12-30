"""Predict masks without ground truth for a test clip or a custom clip."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF

from jlr.data import Dataset, collate, _semantic_audio
from jlr.model import ROOT, load_model


def load_clip(folder, task, native):
    """Custom format with one RGB image per aligned audio segment."""
    paths = sorted(p for p in (folder / "frames").iterdir()
                   if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    n = len(paths)
    slots = 10 if task == "avss" else 5
    if n not in {5, slots}:
        raise ValueError(f"Unexpected number of frames for {task}: {n}")
    audio = _semantic_audio(folder / "audio.wav")
    if len(audio) != n or not torch.isfinite(audio).all():
        raise ValueError(f"Expected {n} aligned 0.96 s log-mel blocks, got {len(audio)}")
    images = torch.zeros(slots, 3, 224, 224)
    originals = []
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            if native:
                originals.append(np.array(rgb))
            pixels = TF.to_tensor(TF.resize(rgb, [224, 224]))
            images[i] = TF.normalize(pixels, [.485, .456, .406], [.229, .224, .225])
    item = {"images": images, "valid": torch.arange(slots) < n, "name": folder.resolve().name or "clip",
            "audio": torch.cat([audio, audio.new_zeros(slots - n, 1, 96, 64)])}
    if native:
        item["native"] = originals + [np.zeros((224, 224, 3), np.uint8)] * (slots - n)
    return item


def save(logits, directory, keep_logits):
    directory.mkdir(parents=True, exist_ok=True)
    if logits.size(1) == 1:
        masks = (logits[:, 0].cpu().sigmoid() > .5).byte() * 255
    else:
        masks = logits.softmax(1).argmax(1).byte().cpu()
    for i, pixels in enumerate(masks.numpy()):
        Image.fromarray(pixels).save(directory / f"{i:02}.png")
    if keep_logits:
        np.save(directory / "logits.npy", logits.cpu().numpy(), allow_pickle=False)
    print(f"Saved {len(masks)} masks in {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["ms3", "s4", "avss"], required=True)
    parser.add_argument("--backbone", choices=["r50", "b5"], required=True)
    parser.add_argument("--mode", choices=["global", "refined", "both"], default="both")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Task root containing CSV")
    source.add_argument("--clip", type=Path, help="Folder containing frames/ and audio.wav")
    parser.add_argument("--index", type=int, help="Zero-based test clip index (default 0)")
    parser.add_argument("--output", type=Path, default=Path("predictions"))
    parser.add_argument("--save-logits", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required.")
    native = args.mode != "global"
    if args.clip is not None:
        if args.index is not None:
            parser.error("--index applies to --data only")
        item = load_clip(args.clip, args.task, native)
    else:
        clips = Dataset(args.task, args.data, labels=False, native=native)
        index = args.index or 0
        if not 0 <= index < len(clips):
            parser.error(f"Choose an index from 0 to {len(clips)-1}")
        item = clips[index]
    batch = collate([item])
    model = load_model(args.task, args.backbone, args.weights)
    outputs = model(batch["images"], batch["audio"], batch["valid"], batch.get("native"))
    prefix = args.output / f"{args.task}_{args.backbone}" / item["name"]
    for name, prediction in outputs.items():
        if args.mode in ("both", name.lower()):
            save(prediction[0, :int(item["valid"].sum())], prefix / name, args.save_logits)


if __name__ == "__main__":
    main()
