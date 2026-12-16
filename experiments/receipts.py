"""Full-page T-SROIE comparison. Window selection takes only image-derived inputs."""

import csv
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from core.detector import Detector
from core.experiment_metrics import BINS, gallery, histogram, score, write_csv

SIDE = 512
METHODS = ("whole", "grid", "ocr")


def grid_windows(h, w):
    nx, ny = math.ceil(w / SIDE), math.ceil(h / SIDE)
    xs = np.linspace(0, max(w - SIDE, 0), nx).round().astype(int)
    ys = np.linspace(0, max(h - SIDE, 0), ny).round().astype(int)
    candidates = [(int(x), int(y)) for y in ys for x in xs]
    selected = [candidates[0]]
    while len(selected) < min(len(candidates), 4):

        def distance(pt):
            return min((pt[0] - x) ** 2 + (pt[1] - y) ** 2 for x, y in selected)

        selected.append(max(candidates, key=distance))
    return selected


def text_windows(rgb, ocr, grid):
    h, w = rgb.shape[:2]
    boxes, _ = ocr(np.ascontiguousarray(rgb[:, :, ::-1]), use_rec=False, use_cls=False)
    if not boxes:
        return grid.copy()
    centers = np.asarray(boxes).mean(axis=1)
    candidates = list(
        dict.fromkeys(
            [
                (
                    int(np.clip(x - SIDE / 2, 0, max(w - SIDE, 0))),
                    int(np.clip(y - SIDE / 2, 0, max(h - SIDE, 0))),
                )
                for x, y in centers
            ]
            + grid
        )
    )
    covered = np.zeros(len(centers), bool)
    selected = []
    for _ in grid:

        def inside(pt):
            x, y = pt
            return (
                (centers[:, 0] >= x)
                & (centers[:, 0] < x + SIDE)
                & (centers[:, 1] >= y)
                & (centers[:, 1] < y + SIDE)
            )

        best = max(candidates, key=lambda pt: np.count_nonzero(inside(pt) & ~covered))
        if not (inside(best) & ~covered).any():
            best = next(pt for pt in grid if pt not in selected)
        covered |= inside(best)
        selected.append(best)
        candidates.remove(best)
    return selected


def fuse(detector, rgb, whole, windows):
    h, w = rgb.shape[:2]
    sums = np.zeros((h, w), np.float32)
    counts = np.zeros((h, w), np.uint8)
    for x, y in windows:
        tile = rgb[y : y + SIDE, x : x + SIDE]
        th, tw = tile.shape[:2]
        if (th, tw) != (SIDE, SIDE):
            tile = cv2.copyMakeBorder(
                tile, 0, SIDE - th, 0, SIDE - tw, 0, cv2.BORDER_REPLICATE
            )
        heat = detector.predict(tile)[0]
        sums[y : y + th, x : x + tw] += heat[:th, :tw]
        counts[y : y + th, x : x + tw] += 1
    region = counts > 0
    result = whole.copy()
    result[region] = (
        whole[region].astype("float32") + sums[region] / counts[region]
    ) * 0.5
    return result, region


def preview(rgb, grid, ocr, truth, maps, name, path):
    def thumb(array):
        im = Image.fromarray(array)
        im.thumbnail((255, 245))
        return np.asarray(im)

    def rects(boxes):
        im = Image.fromarray(rgb)
        draw = ImageDraw.Draw(im)
        for x, y in boxes:
            draw.rectangle((x, y, x + SIDE - 1, y + SIDE - 1), outline="red", width=5)
        im.thumbnail((255, 245))
        return np.asarray(im)

    views = [
        ("grid windows", rects(grid)),
        ("OCR windows", rects(ocr)),
        ("ground truth", thumb(truth.astype("uint8") * 255)),
    ]
    for method in METHODS:
        views.append(
            (method, thumb((maps[method].astype("float32") * 255).astype("uint8")))
        )
    gallery(path, [(name, views)])


def predict_page(source, detector, ocr):
    start = time.perf_counter()
    rgb = np.array(Image.open(source).convert("RGB"))
    whole = detector.predict(rgb)[0]
    whole_s = time.perf_counter() - start
    maps = {"whole": whole}
    # The shared decode and whole-page forward cost is charged to all methods.
    windows = {}
    coverage = {}
    elapsed = [whole_s]
    for method in ["grid", "ocr"]:
        start = time.perf_counter()
        grid = grid_windows(*rgb.shape[:2])
        windows[method] = grid if method == "grid" else text_windows(rgb, ocr, grid)
        maps[method], coverage[method] = fuse(detector, rgb, whole, windows[method])
        elapsed.append(whole_s + time.perf_counter() - start)
    return rgb, maps, windows, coverage, elapsed


def score_page(source, prediction, annotations, cache):
    rgb, maps, windows, coverage, elapsed = prediction
    mask = np.zeros(rgb.shape[:2], np.uint8)
    for ann in annotations:
        if ann["category_id"] == 2:
            for polygon in ann["segmentation"]:
                cv2.fillPoly(mask, [np.asarray(polygon, np.int32).reshape(-1, 2)], 1)
    truth = mask.astype(bool)
    hists = np.stack([histogram(maps[m], truth) for m in METHODS])
    hits = [int(truth.sum())] + [
        int((truth & coverage[m]).sum()) for m in ["grid", "ocr"]
    ]
    preview(
        rgb,
        windows["grid"],
        windows["ocr"],
        truth,
        maps,
        source.name,
        cache.with_suffix(".jpg"),
    )
    tmp = cache.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f, hists=hists, hits=hits, elapsed=elapsed, windows=json.dumps(windows)
        )
    tmp.replace(cache)


def cache_prediction(source, im, annotations, f, detector, ocr):
    if not f.exists():
        with Image.open(source) as img:
            if img.size != (im["width"], im["height"]):
                raise ValueError(f"Annotation size mismatch: {source.name}")
        prediction = predict_page(source, detector, ocr)
        score_page(source, prediction, annotations[im["id"]], f)
        del prediction


def compare(root, out, split, detector, ocr, threshold):
    src = root / "sroie"
    labels = json.loads((src / f"sroie_{split}_1011.json").read_text("utf-8"))
    images = sorted(labels["images"], key=lambda im: im["file_name"])
    images = (
        sorted(random.Random(0).sample(images, 50), key=lambda im: im["file_name"])
        if split == "train"
        else images
    )
    annotations = defaultdict(list)
    for ann in labels["annotations"]:
        annotations[ann["image_id"]].append(ann)
    cache = root / "runs" / "receipt_v1" / split
    cache.mkdir(parents=True, exist_ok=True)
    details = []
    paired = []
    totals = {m: np.zeros((2, BINS), np.int64) for m in METHODS}
    for i, im in enumerate(images):
        name = im["file_name"]
        source = src / split / name
        f = cache / (Path(name).stem + ".npz")
        cache_prediction(source, im, annotations, f, detector, ocr)
        page = {}
        with np.load(f) as z:
            windows = json.loads(str(z["windows"]))
            for j, m in enumerate(METHODS):
                hist = z["hists"][j]
                totals[m] += hist
                pos = int(hist[0].sum())
                page[m] = dict(
                    file=name,
                    method=m,
                    **score(hist, threshold),
                    seconds=float(z["elapsed"][j]),
                    coverage=float(z["hits"][j]) / pos if pos else float("nan"),
                    positive_pixels=pos,
                    windows=json.dumps(windows.get(m, [])),
                )
                details.append(page[m])
        paired.append(
            dict(
                file=name,
                delta_AP=page["ocr"]["AP"] - page["grid"]["AP"],
                delta_coverage=page["ocr"]["coverage"] - page["grid"]["coverage"],
            )
        )
        if (i + 1) % 10 == 0:
            print(split, i + 1, "/", len(images), flush=True)
    rows = []
    for m in METHODS:
        subset = [e for e in details if e["method"] == m]
        rows.append(
            dict(
                method=m,
                n=len(subset),
                threshold=threshold,
                **{
                    "mean_page_" + k: float(np.nanmean([e[k] for e in subset]))
                    for k in ["AP", "F1", "IoU"]
                },
                **{"pooled_" + k: v for k, v in score(totals[m], threshold).items()},
                mean_seconds=float(np.mean([e["seconds"] for e in subset])),
                mean_coverage=float(np.nanmean([e["coverage"] for e in subset])),
            )
        )
    prefix = "receipts_" + split
    write_csv(out / (prefix + "_summary.csv"), rows)
    write_csv(out / (prefix + "_pages.csv"), details)
    write_csv(out / (prefix + "_paired.csv"), paired)
    valid = [p for p in paired if np.isfinite(p["delta_AP"])]
    for label, case in [
        ("lowest", min(valid, key=lambda p: p["delta_AP"])),
        ("highest", max(valid, key=lambda p: p["delta_AP"])),
    ]:
        src_file = cache / (Path(case["file"]).stem + ".jpg")
        (out / (prefix + "_" + label + ".jpg")).write_bytes(src_file.read_bytes())
    return rows


def paired_effects(out, split):
    with (out / f"receipts_{split}_paired.csv").open(newline="") as handle:
        pairs = list(csv.DictReader(handle))
    effects = {}
    for field in ("delta_AP", "delta_coverage"):
        values = np.array([float(row[field]) for row in pairs])
        values = values[np.isfinite(values)]
        rng = np.random.default_rng(0)
        draws = rng.choice(values, size=(5000, len(values)), replace=True).mean(axis=1)
        effects[field] = {
            "mean": float(values.mean()),
            "paired_bootstrap_95pct": np.quantile(draws, [0.025, 0.975]).tolist(),
            "positive_pages": int((values > 0).sum()),
            "negative_pages": int((values < 0).sum()),
            "tied_pages": int((values == 0).sum()),
        }
    return effects


def save_decision(out):
    dev = paired_effects(out, "train")
    gate = all(value["mean"] > 0 for value in dev.values())
    held_out = paired_effects(out, "test") if gate else None
    evidence = held_out or dev
    coverage = evidence["delta_coverage"]["mean"]
    ap = evidence["delta_AP"]["mean"]
    if coverage > 0 and ap > 0:
        action = "Continue OCR-guided localization. Compare the benefit with its measured latency."
    elif coverage > 0:
        action = "Inspect the local predictions and fusion on development pages. Added coverage did not improve mean AP."
    else:
        action = "Prioritize domain and tamper-size analysis. OCR did not improve mean coverage."
    result = dict(
        development=dev, held_out=held_out, held_out_triggered=gate, next_step=action
    )
    (out / "decision.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return action


def experiment(root, out):
    frozen = json.loads((out / "threshold.json").read_text("utf-8"))
    threshold = frozen["threshold"]
    detector = Detector(root / "TruFor" / "TruFor_train_test")
    from rapidocr_onnxruntime import RapidOCR

    ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    detector.predict(np.zeros((512, 512, 3), np.uint8))
    ocr(np.full((512, 512, 3), 255, np.uint8), use_rec=False, use_cls=False)
    whole, grid, text = compare(root, out, "train", detector, ocr, threshold)
    cov = text["mean_coverage"] - grid["mean_coverage"]
    ap = text["mean_page_AP"] - grid["mean_page_AP"]
    if cov > 0 and ap > 0:
        compare(root, out, "test", detector, ocr, threshold)
    print(save_decision(out), flush=True)
