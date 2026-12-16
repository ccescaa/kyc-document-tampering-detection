"""Select operating thresholds on the original development receipts and validate on fresh pages."""

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from core.detector import Detector
from core.experiment_metrics import curves, score, write_csv
from experiments.receipts import METHODS, cache_prediction


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def previous_names(out, split, expected):
    with (out / f"receipts_{split}_pages.csv").open(newline="") as f:
        names = sorted({row["file"] for row in csv.DictReader(f)})
    if len(names) != expected:
        raise ValueError(f"Expected {expected} previous {split} receipts")
    return names


def freeze_json(path, value):
    if path.exists():
        if json.loads(path.read_text("utf8")) != value:
            raise ValueError(
                f"Frozen inputs differ from {path}. Check inputs before resuming."
            )
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), "utf8")
    tmp.replace(path)


def select_pages(src, images, dev, test):
    excluded_names = set(dev) | set(test)
    seen = {
        digest(src / split / name)
        for split, names in (("train", dev), ("test", test))
        for name in names
    }
    eligible = []
    for name in sorted(images):
        if name in excluded_names:
            continue
        sha = digest(src / "train" / name)
        if sha not in seen:
            eligible.append(dict(file=name, sha256=sha))
            seen.add(sha)
    selected = sorted(random.Random(1).sample(eligible, 120), key=lambda r: r["file"])
    return selected, len(eligible)


def fit_thresholds(cache, dev, original):
    candidates = [
        0.025,
        0.05,
        0.075,
        0.1,
        0.125,
        original,
        0.175,
        0.2,
        0.25,
        0.3,
        0.4,
        0.5,
    ]
    idx = np.asarray(candidates, dtype=np.float16).view(np.uint16)
    totals = np.zeros((len(METHODS), len(candidates)))
    for name in dev:
        with np.load(cache / (Path(name).stem + ".npz")) as f:
            for j, hist in enumerate(f["hists"]):
                totals[j] += curves(hist)[1][idx]
    averages = totals / len(dev)
    chosen = {m: candidates[int(np.argmax(averages[j]))] for j, m in enumerate(METHODS)}
    scan = [
        dict(method=m, threshold=t, mean_page_F1=float(averages[j, k]))
        for j, m in enumerate(METHODS)
        for k, t in enumerate(candidates)
    ]
    return candidates, chosen, scan


def summarize(rows):
    summaries = []
    for m in METHODS:
        for policy in ("original", "calibrated"):
            selected = [r for r in rows if r["method"] == m and r["policy"] == policy]
            if len({r["file"] for r in selected}) != 120 or len(selected) != 120:
                raise ValueError(f"Incomplete or duplicate rows: {m} {policy}")
            summaries.append(
                dict(
                    method=m,
                    policy=policy,
                    n=len(selected),
                    threshold=selected[0]["threshold"],
                    **{
                        "mean_page_" + k: float(np.mean([r[k] for r in selected]))
                        for k in ("F1", "IoU", "AP")
                    },
                )
            )
    return summaries


def decide(rows):
    calibrated = defaultdict(dict)
    for r in rows:
        if r["policy"] == "calibrated":
            calibrated[r["file"]][r["method"]] = r
    result = {}
    draws = np.random.default_rng(0).integers(
        len(calibrated), size=(5000, len(calibrated))
    )
    for other in ("whole", "grid"):
        effects = {}
        for metric in ("F1", "AP", "IoU"):
            diff = np.array(
                [p["ocr"][metric] - p[other][metric] for p in calibrated.values()]
            )
            effects[metric] = dict(
                delta=float(diff.mean()),
                ci95=np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            )
        result["ocr_vs_" + other] = effects
    primary = result["ocr_vs_whole"]
    if primary["F1"]["ci95"][0] > 0 and primary["AP"]["delta"] > 0:
        action = "Adopt calibrated OCR."
    elif primary["F1"]["delta"] < 0:
        action = "Investigate fusion weights on development receipts."
    else:
        action = (
            "Adoption criterion was not met. A calibrated OCR advantage is unconfirmed."
        )
    return dict(comparisons=result, decision=action)


def experiment(root, old, out):
    src = root / "sroie"
    dev = previous_names(old, "train", 50)
    test = previous_names(old, "test", 360)
    label_path = src / "sroie_train_1011.json"
    labels = json.loads(label_path.read_text("utf8"))
    images = {im["file_name"]: im for im in labels["images"]}
    selected, eligible = select_pages(src, images, dev, test)
    manifest = out / "manifest.csv"
    if manifest.exists():
        with manifest.open(newline="") as f:
            if list(csv.DictReader(f)) != selected:
                raise ValueError("Frozen calibration manifest mismatch")
    write_csv(manifest, selected)
    original = json.loads((old / "threshold.json").read_text())["threshold"]
    previous = root / "runs" / "receipt_v1" / "train"
    annotations = defaultdict(list)
    for ann in labels["annotations"]:
        annotations[ann["image_id"]].append(ann)
    detector = ocr = None

    def ensure_page(folder, name):
        nonlocal detector, ocr
        path = folder / (Path(name).stem + ".npz")
        if not path.exists():
            if detector is None:
                detector = Detector(root / "TruFor" / "TruFor_train_test")
                from rapidocr_onnxruntime import RapidOCR

                ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
            cache_prediction(
                src / "train" / name, images[name], annotations, path, detector, ocr
            )
        return path

    previous.mkdir(parents=True, exist_ok=True)
    for name in dev:
        ensure_page(previous, name)
    candidates, chosen, scan = fit_thresholds(previous, dev, original)
    if chosen != {"whole": 0.4, "grid": 0.5, "ocr": 0.4}:
        raise ValueError(
            f"Threshold scan disagrees with the preregistered choices: {chosen}"
        )
    config = dict(
        seed=1,
        development_n=50,
        excluded_test_n=360,
        eligible=eligible,
        n=120,
        candidates=candidates,
        original_threshold=original,
        thresholds=chosen,
        selection="Highest mean development-page F1, lower threshold breaks ties",
        fusion_local_weight=0.5,
        max_windows=4,
        window_size=512,
        manifest_sha256=digest(manifest),
        annotations_sha256=digest(label_path),
        weights_sha256=json.loads((out / "environment.json").read_text())[
            "weights_sha256"
        ],
        primary="calibrated OCR minus calibrated whole",
        secondary="calibrated OCR minus calibrated grid",
        adoption="lower 95% paired bootstrap bound of primary F1 > 0 and primary mean AP difference > 0",
        bootstrap_seed=0,
        bootstrap_resamples=5000,
    )
    freeze_json(out / "frozen.json", config)
    write_csv(out / "development_scan.csv", scan)
    cache = root / "runs" / "receipt_calibration_v1" / digest(out / "frozen.json")[:16]
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, item in enumerate(selected, 1):
        name = item["file"]
        path = ensure_page(cache, name)
        with np.load(path) as data:
            hists = data["hists"]
            image = images[name]
            if hists.shape[0] != 3 or not np.all(
                hists.sum(axis=(1, 2)) == image["width"] * image["height"]
            ):
                raise ValueError(f"Incomplete page histogram: {name}")
            for m, hist in zip(METHODS, hists):
                pair = []
                for policy, t in [("original", original), ("calibrated", chosen[m])]:
                    pair.append(
                        dict(
                            file=name,
                            method=m,
                            policy=policy,
                            threshold=t,
                            **score(hist, t),
                        )
                    )
                if pair[0]["AP"] != pair[1]["AP"]:
                    raise ValueError(f"AP parity failed: {name} {m}")
                rows.extend(pair)
        if i % 10 == 0:
            print(f"Calibration {i}/{len(selected)}", flush=True)
    summary = summarize(rows)
    verdict = decide(rows)
    write_csv(out / "pages.csv", rows)
    write_csv(out / "summary.csv", summary)
    (out / "decision.json").write_text(json.dumps(verdict, indent=2), "utf8")
    print(verdict["decision"], flush=True)
