"""Shared RGB generation, frozen validation and content-addressed prediction store."""

import gc
import io
import time
import zipfile

import cv2
import numpy as np
from PIL import Image

from experiments.benchmark import trufor_setup, unet_factory

from .cli import Interrupted
from .common import OLD, fingerprint, freeze, key, save
from .data import Reader, sha
from .metrics import CUTS, HISTORICAL, best, counts

CONDITIONS = (
    "original",
    "jpeg95",
    "jpeg90",
    "jpeg80",
    "jpeg75",
    "jpeg50",
    "resize0.75",
    "resize0.5",
    "blur1",
    "blur2",
)
MODELS = ("trufor", "unet")


def jpeg(rgb, q):
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q]
    )
    if not ok:
        raise ValueError("JPEG encode failed")
    return buf


def degrade(rgb, condition):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    if condition == "original":
        return rgb
    if condition.startswith("jpeg"):
        encoded = jpeg(rgb, int(condition[4:]))
        return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if condition.startswith("resize"):
        f = float(condition[6:])
        h, w = rgb.shape[:2]
        small = cv2.resize(
            rgb, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA
        )
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(rgb, (0, 0), sigmaX=float(condition[4:]))


def verify_grid(rgb):
    qt = {}
    for q, want in [(95, 5.77), (90, 11.50), (80, 23.08), (75, 29.03), (50, 57.62)]:
        with Image.open(io.BytesIO(jpeg(rgb, q))) as img:
            val = float(np.mean(img.quantization[0]))
        if abs(val - want) > 0.1:
            raise ValueError("JPEG quality check failed")
        qt[str(q)] = val
    for cond in CONDITIONS:
        img = degrade(rgb, cond)
        if img.shape != rgb.shape or img.dtype != np.uint8:
            raise ValueError(cond)
    if not np.array_equal(rgb, degrade(rgb, "original")):
        raise ValueError("Original changed")
    return qt


def write_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def get_map(path, identifier, truth):
    with np.load(path, allow_pickle=False) as z:
        heat, c, elapsed = z["heat"], z["counts"], float(z["elapsed"])
        if (
            str(z["identifier"]) != identifier
            or heat.shape != truth.shape
            or heat.dtype != np.float16
            or not np.isfinite(heat).all()
            or heat.min() < 0
            or heat.max() > 1
            or c.dtype != np.int64
            or c.shape != (2, len(CUTS))
            or np.any(c < 0)
            or np.any(c[0] > truth.sum())
            or np.any(c[1] > (truth.size - truth.sum()))
            or not np.isfinite(elapsed)
            or elapsed < 0
        ):
            raise ValueError(f"Damaged prediction {path}")
        return heat, c, elapsed


class Predictor:
    def __init__(self, ctx, model, descriptor, factory, readonly):
        self.ctx, self.model, self.factory, self.readonly = (
            ctx,
            model,
            factory,
            readonly,
        )
        self.base = ctx.cache / model / key(descriptor)
        self.fn = None
        self.hits = self.calls = 0
        self.seconds = 0.0
        self.peak = 0
        self.start = time.monotonic()

    def get(self, r, condition, image, truth):
        stamp = sha(image.tobytes())
        token = key(
            [
                stamp,
                sha(truth.tobytes()),
                r["image_sha256"],
                r["mask_sha256"],
                condition,
            ]
        )
        path = self.base / token[:2] / (token + ".npz")
        if path.exists():
            try:
                heat, c, t = get_map(path, token, truth)
                self.hits += 1
                return stamp, heat, c, t
            except (ValueError, KeyError, EOFError, OSError, zipfile.BadZipFile):
                if self.readonly:
                    raise
                self.ctx.log.event("cache_rebuild", path=str(path))
        if self.readonly:
            raise ValueError(f"Replay missing {path}")
        import torch

        if self.fn is None:
            self.fn = self.factory()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        heat = self.fn(image)
        t = time.perf_counter() - t0
        self.peak = max(self.peak, torch.cuda.max_memory_allocated())
        if (
            heat.shape != truth.shape
            or not np.isfinite(heat).all()
            or heat.min() < 0
            or heat.max() > 1
        ):
            raise ValueError(f"Invalid prediction {token}")
        c = counts(heat, truth)
        heat = heat.astype(np.float16)
        write_npz(path, identifier=token, heat=heat, counts=c, elapsed=t)
        self.calls += 1
        self.seconds += t
        if self.ctx.interrupt == "prediction" and self.calls == 17:
            raise Interrupted(f"17 new {self.model} predictions persisted")
        return stamp, heat, c, t

    def stats(self):
        return dict(
            model=self.model,
            hits=self.hits,
            new=self.calls,
            infer_s=self.seconds,
            peak_mib=round(self.peak / 2**20),
            wall_s=time.monotonic() - self.start,
        )

    def release(self):
        import torch

        self.fn = None
        gc.collect()
        torch.cuda.empty_cache()


def predictors(ctx, info):
    tr, t, factory, _ = trufor_setup(ctx.log.root, OLD)
    if t != HISTORICAL:
        raise ValueError("Unexpected historical threshold")
    signature = fingerprint(
        "full_eval/inference.py",
        "full_eval/metrics.py",
        "core/detector.py",
        "core/unet_training.py",
        "experiments/benchmark.py",
    )
    specs = {
        "trufor": tr,
        "unet": {"sha256": info["weights"], "origin": info["origin"]},
    }
    for spec in specs.values():
        spec.update(inference=signature, env=ctx.log.env)
    freeze(ctx.out / "models.json", specs)
    return {
        "trufor": Predictor(ctx, "trufor", specs["trufor"], factory, ctx.replay),
        "unet": Predictor(
            ctx,
            "unet",
            specs["unet"],
            lambda: unet_factory(ctx.ckpt / "best.pth"),
            ctx.replay,
        ),
    }


def thresholds(ctx, preds, info):
    """Validate and freeze before reading a single test prediction."""
    path = ctx.out / "frozen.json"
    if ctx.replay and not path.exists():
        raise ValueError("Missing thresholds")
    result = {
        "validation_keys": ctx.val_keys,
        "manifest": ctx.spec["seal"],
        "selection": "Pooled F1 on validation, ascending grid, first maximum. Historical TruFor uses >=.",
        "unet": {
            "fixed": float(info["threshold"]),
            "val_F1": float(info["F1"]),
            "epoch": info["epoch"],
        },
    }
    tr = preds["trufor"]
    if ctx.cfg["trufor_policy"] == "historical":
        result["trufor"] = {
            "fixed": HISTORICAL,
            "source": "200 historical development images",
        }
        result["unet"]["reference"] = ctx.cfg["additional_unet_threshold"]
    else:
        reader = Reader(ctx.log.root)
        totals = np.zeros((2, len(CUTS)), np.int64)
        pos = 0
        try:
            for i, r in enumerate(ctx.val, 1):
                image, truth = reader.get(r)
                _, _, c, _ = tr.get(r, "original", image, truth)
                totals += c
                pos += int(truth.sum())
                if i % 100 == 0:
                    ctx.log.event("validation", completed=i, total=len(ctx.val))
        finally:
            reader.close()
        metric = best(totals, pos)
        result["trufor"] = {
            "fixed": metric["threshold"],
            "val_F1": metric["F1"],
            "reference": ctx.cfg["additional_trufor_threshold"],
        }
    # Recompute from validation counts on each resume. Do not trust a modified
    # threshold file or let an interrupted calibration reach the test set.
    freeze(path, result)
    ctx.log.event("thresholds_frozen", trufor=result["trufor"], unet=result["unet"])
    return result


def cohort(ctx, task):
    if task == "robustness":
        return ctx.grid, CONDITIONS
    if task == "generalization":
        return ctx.cross, ("original",)
    raise ValueError(task)


def generate(ctx, preds, task):
    reader = Reader(ctx.log.root)
    pages, conditions = cohort(ctx, task)
    if ctx.replay:
        reader.close()
        return
    try:
        if task == "robustness":
            save(ctx.out / "jpeg_checks.json", verify_grid(reader.get(pages[0])[0]))
        for m in MODELS:
            pred = preds[m]
            before = pred.stats()
            for i, r in enumerate(pages, 1):
                rgb, truth = reader.get(r)
                for cond in conditions:
                    pred.get(r, cond, degrade(rgb, cond), truth)
                if i % 100 == 0 or i == len(pages):
                    ctx.log.event(
                        "predict",
                        task=task,
                        completed=i,
                        total=len(pages),
                        **pred.stats(),
                    )
            after = pred.stats()
            ctx.log.event(
                "prediction_stage",
                task=task,
                model=m,
                peak_mib=after["peak_mib"],
                **{
                    k: after[k] - before[k]
                    for k in ["hits", "new", "infer_s", "wall_s"]
                },
            )
            pred.release()
    finally:
        reader.close()
