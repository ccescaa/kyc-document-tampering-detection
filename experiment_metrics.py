"""Pixel metrics from an exact histogram of the saved float16 probability maps."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BINS = int(np.float16(1).view(np.uint16)) + 1


def histogram(scores, truth):
    if (
        scores.shape != truth.shape
        or not np.isfinite(scores).all()
        or scores.min() < 0
        or scores.max() > 1
    ):
        raise ValueError(
            f"Invalid probability map {scores.shape}, expected {truth.shape} in [0,1]"
        )
    codes = scores.astype(np.float16).view(np.uint16)
    return np.stack(
        [
            np.bincount(codes[truth], minlength=BINS),
            np.bincount(codes[~truth], minlength=BINS),
        ]
    )


def curves(hist):
    pos, neg = hist[:, ::-1].cumsum(axis=1)
    positives = pos[-1]
    precision = pos / np.maximum(pos + neg, 1)
    ap = float(hist[0, ::-1] @ precision / positives) if positives else float("nan")
    f1 = 2 * pos / np.maximum(pos + neg + positives, 1)
    iou = pos / np.maximum(positives + neg, 1)
    return ap, f1[::-1], iou[::-1]


def score(hist, threshold):
    code = int(np.float16(threshold).view(np.uint16))
    ap, f1, iou = curves(hist)
    return dict(AP=ap, F1=float(f1[code]), IoU=float(iou[code]))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def gallery(path, examples):
    panels = []
    for title, views in examples:
        canvas = Image.new("RGB", (270 * len(views), 300), "white")
        ImageDraw.Draw(canvas).text((5, 4), title, fill="black")
        for i, (label, view) in enumerate(views):
            ImageDraw.Draw(canvas).text((270 * i + 5, 23), label, fill="black")
            im = Image.fromarray(view)
            im.thumbnail((264, 252))
            canvas.paste(im, (270 * i + 3, 44))
        panels.append(canvas)
    out = Image.new("RGB", (panels[0].width, sum(p.height for p in panels)), "white")
    for i, panel in enumerate(panels):
        out.paste(panel, (0, i * panel.height))
    out.save(path)
