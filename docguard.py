"""Run DocGuard baseline, receipt and formal evaluation stages."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from filelock import FileLock
import numpy as np
from PIL import Image

from core.sampling import stratified_ids
from core.experiment_metrics import curves, gallery, histogram, score, write_csv

HERE = Path(__file__).resolve().parent


def record_environment(root, out):
    import torch

    trufor = root / "TruFor"
    weights = trufor / "TruFor_train_test/pretrained_models/weights/trufor.pth.tar"
    with weights.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    revision = subprocess.run(
        ["git", "-C", str(trufor), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    packages = [
        "torch",
        "torchvision",
        "timm",
        "numpy",
        "Pillow",
        "rapidocr-onnxruntime",
        "onnxruntime",
    ]
    metadata = dict(
        python=platform.python_version(),
        gpu=torch.cuda.get_device_name(0),
        packages={p: importlib.metadata.version(p) for p in packages},
        trufor_revision=revision.stdout.strip() or None,
        weights_sha256=digest,
    )
    (out / "environment.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def call(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=HERE, check=True)


def expected_keys(root, split, count):
    import pickle

    totals = {"TrainingSet": 120000, "TestingSet": 30000, "FCD": 2000}
    total = totals[split]
    if split == "TrainingSet":
        return sorted(random.Random(0).sample(range(total), count))
    with (root / "ref" / "tampering_types" / f"DocTamperV1-{split}.pk").open("rb") as f:
        labels = pickle.load(f)
    return stratified_ids(labels, total, count, 0)


def dataset(root, split, count):
    folder = root / "subsets" / f"{split}_raw"
    expected = expected_keys(root, split, count)
    manifest = folder / "meta.csv"
    if not manifest.exists():
        call(
            "experiments.prepare_data",
            "--data_root",
            root / "DocTamper",
            "--ref_root",
            root / "ref",
            "--out_root",
            root / "subsets",
            "--subset",
            split,
            "--n",
            count,
        )
    rows = read_rows(manifest)
    if [int(r["index"]) for r in rows] != expected:
        raise ValueError(f"{manifest}: expected the {count} seed-0 keys for {split}")
    return folder, rows


def collect(folder, records, runs):
    results = read_rows(runs / "results.csv")
    by_name = {row["file"]: row for row in results}
    if len(by_name) != len(results):
        raise ValueError(f"Duplicate result IDs in {runs}")
    missing = [
        r["file"]
        for r in records
        if r["file"] not in by_name
        or not (runs / "maps" / (Path(r["file"]).stem + ".npz")).is_file()
    ]
    if missing:
        raise ValueError(f"{runs}: missing predictions {missing}")
    for row in records:
        stem = Path(row["file"]).stem
        with np.load(runs / "maps" / (stem + ".npz")) as entry:
            heat = entry["map"]
        mask = np.asarray(Image.open(folder / "masks" / (stem + ".png"))) > 0
        with Image.open(folder / "images" / row["file"]) as img:
            if img.size != (mask.shape[1], mask.shape[0]):
                raise ValueError(f"{stem}: image/mask shape mismatch")
        yield row, histogram(heat, mask), float(by_name[row["file"]]["seconds"])


def baseline(root, out):
    train, val = dataset(root, "TrainingSet", 200)
    run_root = root / "runs" / "b0_seed0_v1"

    def infer(folder, limit=None):
        args = [
            "--data",
            folder,
            "--out_root",
            run_root,
            "--trufor",
            root / "TruFor" / "TruFor_train_test",
        ]
        if limit:
            args += ["--limit", limit]
        call("experiments.run_baseline", *args)
        return run_root / folder.name

    test, records = dataset(root, "TestingSet", 500)
    smoke = list(collect(test, records[:20], infer(test, 20)))
    write_csv(
        out / "smoke20.csv",
        [dict(file=r["file"], **score(h, 0.5)) for r, h, _ in smoke],
    )
    h = sum(item[1] for item in collect(train, val, infer(train)))
    _, f1, _ = curves(h)
    # Prefer the highest threshold among ties.
    code = int(np.flatnonzero(f1 == f1.max())[-1])
    threshold = float(np.uint16(code).view(np.float16))
    frozen = dict(
        threshold=threshold,
        split=train.name,
        seed=0,
        validation_ids=[r["index"] for r in val],
        selection="maximum pooled pixel F1; highest threshold breaks ties",
    )
    (out / "threshold.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    details, totals = [], []
    for split in ["TestingSet", "FCD"]:
        folder, records = dataset(root, split, 500)
        runs = infer(folder)
        groups = defaultdict(list)
        current = []
        for row, hist, sec in collect(folder, records, runs):
            area = hist[0].sum() / hist.sum()
            entry = dict(
                split=split,
                file=row["file"],
                type=row["type"],
                area=area,
                threshold=threshold,
                **score(hist, threshold),
                forward_s=sec,
            )
            current.append(entry)
            groups["all"].append((hist, entry))
            if area < 0.005:
                groups["area<0.5%"].append((hist, entry))
        details.extend(current)
        for key, pairs in groups.items():
            summary = score(sum(h for h, _ in pairs), threshold)
            totals.append(
                dict(
                    split=split,
                    group=key,
                    n=len(pairs),
                    threshold=threshold,
                    **{"pooled_" + k: v for k, v in summary.items()},
                    **{
                        "mean_page_" + k: np.mean([e[k] for _, e in pairs])
                        for k in ["AP", "F1", "IoU"]
                    },
                )
            )
        ordered = sorted(current, key=lambda r: r["F1"])
        examples = []
        for r in [ordered[-1], ordered[len(ordered) // 2], ordered[0]]:
            name = r["file"]
            stem = Path(name).stem
            with np.load(runs / "maps" / (stem + ".npz")) as z:
                heat = z["map"].astype("float32")
            examples.append(
                (
                    f"{name} F1={r['F1']:.3f}",
                    [
                        (
                            "document",
                            np.asarray(
                                Image.open(folder / "images" / name).convert("RGB")
                            ),
                        ),
                        (
                            "ground truth",
                            np.asarray(Image.open(folder / "masks" / (stem + ".png"))),
                        ),
                        ("TruFor", (255 * heat).astype("uint8")),
                    ],
                )
            )
        gallery(out / (split + "_cases.jpg"), examples)
        write_csv(out / "baseline_pages.csv", details)
        write_csv(out / "baseline_summary.csv", totals)
        write_csv(out / (split + "_manifest.csv"), records)
    print("Baseline complete", out, flush=True)


if __name__ == "__main__":
    from full_eval.cli import STAGES, main

    if len(sys.argv) > 1 and sys.argv[1] in STAGES:
        main()
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["baseline", "receipts", "calibration", "benchmark", "all", *STAGES])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "experiment")
    parser.add_argument("--unet-checkpoint", type=Path, help="Optional U-Net weights with provenance sidecars")
    parser.add_argument("--trufor-only", action="store_true", help="Prepare only the TruFor benchmark cache")
    args = parser.parse_args()
    if args.stage != "benchmark" and (args.unet_checkpoint or args.trufor_only):
        parser.error("--unet-checkpoint and --trufor-only require the benchmark stage")
    if args.unet_checkpoint and args.trufor_only:
        parser.error("--unet-checkpoint cannot be used with --trufor-only")
    root = args.root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (root / "runs").mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "runs" / "experiment.lock"), timeout=0):
        if args.stage == "benchmark":
            from experiments.benchmark import run

            run(root, out, external=args.unet_checkpoint, trufor_only=args.trufor_only)
            raise SystemExit(0)
        if args.stage == "calibration":
            from experiments.calibration import experiment as calibrate

            destination = out / "calibration"
            destination.mkdir(exist_ok=True)
            record_environment(root, destination)
            calibrate(root, out, destination)
            raise SystemExit(0)
        record_environment(root, out)
        if args.stage in ["baseline", "all"]:
            baseline(root, out)
        if args.stage in ["receipts", "all"]:
            from experiments.receipts import experiment

            experiment(root, out)
