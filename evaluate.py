"""Recompute JLR Table 1 from the test split and check every reported digit."""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from jlr.data import Dataset, collate
from jlr.metrics import Meter
from jlr.model import ROOT, WEIGHTS, load_model

FOLDERS = {"ms3": "AVSBench_data/Multi-sources", "s4": "AVSBench_data/Single-source",
           "avss": "AVSBench_Semantic"}
FRAMES = {"ms3": 320, "s4": 3700, "avss": 11520}


def compare(task, backbone, scores):
    with (ROOT / "table1.csv").open(newline="") as f:
        expected = {row["mode"]: row for row in csv.DictReader(f)
                    if row["task"] == task and row["backbone"] == backbone}
    return all(format(scores[mode][key], ".2f") == expected[mode][key]
               for mode in ("Global", "Refined") for key in ("J", "F"))


def evaluate(task, backbone, root, args):
    dataset = Dataset(task, root)
    batch = 1 if backbone == "b5" else (4 if task == "avss" else 2)
    loader = DataLoader(dataset, batch_size=batch, shuffle=False,
                        num_workers=args.workers, collate_fn=collate)
    model = load_model(task, backbone, args.weights)
    meters = {name: Meter(task) for name in ("Global", "Refined")}
    print(f"{task} {backbone} | {len(dataset)} test clips | batch {batch}", flush=True)
    count = 0
    for data in loader:
        if data["name"] != dataset.ids[count:count + batch]:
            raise RuntimeError("Unexpected clip order")
        outputs = model(data["images"], data["audio"], data["valid"], data["native"])
        for name, meter in meters.items():
            meter.update(outputs[name], data["target"], data["valid"])
        del outputs
        count += len(data["name"])
        if count % 50 == 0 or count == len(dataset):
            print(f"  {count}/{len(dataset)}", flush=True)
    if count != len(dataset) or any(meter.frames != FRAMES[task] for meter in meters.values()):
        raise RuntimeError("Incomplete test split")
    scores = {name: meter.compute() for name, meter in meters.items()}
    match = compare(task, backbone, scores)
    report = {
        "task": task, "backbone": backbone, "split": "test", "status": "DEV",
        "clips": count, "valid_frames": FRAMES[task], "inference_batch": batch,
        "score_group": meters["Global"].group_size, "order_sha256": dataset.order_sha256,
        "weights": {name: WEIGHTS[name] for name in model.weight_files},
        "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "scores_percent": scores, "matches_table1": match,
    }
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / f"{task}_{backbone}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, result in scores.items():
        print(f"{task} {backbone} {name}   J {result['J']:.6f}   F {result['F']:.6f}")
    print(f"Table 1: {'PASS' if match else 'MISMATCH'} | {path}", flush=True)
    return match


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=[*FOLDERS, "all"], default="all")
    p.add_argument("--backbone", choices=["r50", "b5", "all"], default="all")
    p.add_argument("--data", type=Path, required=True,
                   help="Dataset parent when --task all, specific task root otherwise (see DATA.md)")
    p.add_argument("--weights", type=Path, default=ROOT / "weights")
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        p.error("A CUDA device is required.")
    tasks = FOLDERS if args.task == "all" else [args.task]
    backbones = ["r50", "b5"] if args.backbone == "all" else [args.backbone]
    matches = []
    for task in tasks:
        root = args.data / FOLDERS[task] if args.task == "all" else args.data
        for backbone in backbones:
            matches.append(evaluate(task, backbone, root, args))
    if not all(matches):
        raise SystemExit("One or more scores differ from Table 1. See the measured JSON results.")


if __name__ == "__main__":
    main()
