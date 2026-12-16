"""Controls and independent re-scoring of existing page-level experiments."""

import io
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.experiment_metrics import score

from .common import OLD, digest, fingerprint, key, load, rows, save, table
from .data import Reader, sha
from .inference import write_npz
from .metrics import HISTORICAL, Summary, bootstrap, counts, page_metrics

LABELS = ["test", "fcd", "scd"]


def features(rgb, raw):
    with Image.open(io.BytesIO(raw)) as im:
        q = getattr(im, "quantization", {}).get(0, [0])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return dict(
        size=len(raw),
        quant_mean=float(np.mean(q)),
        quant_std=float(np.std(q)),
        **{f"{channel}_mean": rgb[:, :, i].mean() for i, channel in enumerate("rgb")},
        intensity_std=gray.std(),
        black_fraction=(gray < 64).mean(),
        white_fraction=(gray > 224).mean(),
        laplacian_var=cv2.Laplacian(gray, cv2.CV_32F).var().item(),
    )


def classify(samples, folder):
    names = list(samples[0]["features"])
    x = np.array([[r["features"][n] for n in names] for r in samples])
    y = np.array([r["split"] for r in samples])
    groups = np.array([r["hash"] for r in samples])
    folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    output = []
    predicted = np.empty_like(y)
    for fold, (tr, te) in enumerate(folds.split(x, y, groups)):
        if set(groups[tr]) & set(groups[te]) or set(y[tr]) != set(LABELS):
            raise ValueError("Invalid grouped classification split")
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0),
        )
        model.fit(x[tr], y[tr])
        predicted[te] = model.predict(x[te])
        for i in te:
            r = samples[i]
            output.append(
                dict(
                    split=y[i],
                    key=r["key"],
                    sha256=groups[i],
                    fold=fold,
                    predicted=predicted[i],
                    **r["features"],
                )
            )
    table(folder / "source_predictions.csv", output)
    save(
        folder / "source_classifier.json",
        dict(
            features=names,
            n=len(y),
            labels=LABELS,
            balanced_accuracy=float(balanced_accuracy_score(y, predicted)),
            folds=3,
            confusion=confusion_matrix(y, predicted, labels=LABELS).tolist(),
        ),
    )


def controls(ctx):
    from rapidocr_onnxruntime import RapidOCR

    ocr = None
    reader = Reader(ctx.log.root)
    classifier = []
    pages = []
    summaries = defaultdict(Summary)
    storage = (
        ctx.cache
        / "all_text"
        / key([ctx.log.env, fingerprint("full_eval/diagnostics.py")])
    )
    try:
        for i, r in enumerate(ctx.cross, 1):
            rgb, truth = reader.get(r)
            token = key([r["image_sha256"], sha(rgb.tobytes())])
            path = storage / token[:2] / (token + ".npz")
            heat = None
            if path.exists():
                try:
                    with np.load(path) as z:
                        if (
                            str(z["id"]) == token
                            and z["mask"].shape == truth.shape
                            and z["mask"].dtype == np.uint8
                        ):
                            heat = z["mask"]
                except (ValueError, OSError, KeyError, EOFError, zipfile.BadZipFile):
                    heat = None
            if heat is None:
                if ctx.replay:
                    raise ValueError(f"Missing text cache {path}")
                if ocr is None:
                    ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
                t0 = time.perf_counter()
                boxes, _ = ocr(
                    np.ascontiguousarray(rgb[:, :, ::-1]), use_rec=False, use_cls=False
                )
                heat = np.zeros(truth.shape, np.uint8)
                for box in boxes or []:
                    cv2.fillPoly(heat, [np.round(box).astype(np.int32)], 1)
                write_npz(path, mask=heat, id=token, seconds=time.perf_counter() - t0)
            split = r["split"]
            if split in LABELS:
                with reader.dbs[r["folder"]].begin() as txn:
                    raw = txn.get(f"image-{int(r['key']):09d}".encode())
                classifier.append(
                    dict(
                        split=split,
                        key=r["key"],
                        hash=r["image_sha256"],
                        features=features(rgb, raw),
                    )
                )
            if truth.any():
                c = counts(heat, truth)
                h, scores = page_metrics(heat, truth, c, 0.5)
                summaries[split].add(h, c, scores)
            else:
                scores = {"F1": "", "IoU": "", "AP": ""}
            pages.append(
                dict(
                    split=split,
                    key=r["key"],
                    sha256=r["image_sha256"],
                    edited=int(truth.any()),
                    F1=scores["F1"],
                    IoU=scores["IoU"],
                    AP=scores["AP"],
                    predicted_fraction=heat.mean(),
                )
            )
            if i % 250 == 0:
                ctx.log.event("all_text", pages=i, total=len(ctx.cross))
    finally:
        reader.close()
    classify(classifier, ctx.out)
    table(ctx.out / "all_text_pages.csv", pages)
    table(
        ctx.out / "all_text.csv",
        [dict(split=k, **v.compute(0.5)) for k, v in summaries.items()],
    )


def receipts(ctx):
    from experiments.calibration import fit_thresholds
    from experiments.receipts import METHODS

    old = ctx.log.root / "runs"
    dev = sorted({r["file"] for r in rows(OLD / "receipts_train_pages.csv")})
    expected = load(OLD / "calibration/frozen.json")
    if (
        expected["weights_sha256"]
        != load(ctx.out / "models.json")["trufor"]["weights_sha256"]
    ):
        raise ValueError("Historical TruFor revision mismatch")
    if (
        len(dev) != 50
        or digest(ctx.log.root / "sroie/sroie_train_1011.json")
        != expected["annotations_sha256"]
    ):
        raise ValueError("Development input mismatch")
    sources = {(r["split"], r["file"]): r for r in rows(ctx.manifests / "receipts.csv")}
    test = sorted(k for s, k in sources if s == "test")
    hold = rows(OLD / "calibration/manifest.csv")
    if len(hold) != 120 or len(test) != 360 or len({r["sha256"] for r in hold}) != 120:
        raise ValueError("Invalid page cohort")
    other = {
        sources[s, n]["sha256"]
        for s, names in [("train", dev), ("test", test)]
        for n in names
    }
    for r in hold:
        if r["sha256"] != sources["train", r["file"]]["sha256"] or r["sha256"] in other:
            raise ValueError("Inconsistent calibration cohort")
    base = old / "receipt_v1"
    if not ctx.smoke:
        _, thresholds, scan = fit_thresholds(base / "train", dev, HISTORICAL)
        if thresholds != expected["thresholds"]:
            raise ValueError("Threshold replay failed")
        table(ctx.out / "ocr_development_scan.csv", scan)
    historical = {
        (r["file"], r["method"], "original"): r
        for r in rows(OLD / "receipts_test_pages.csv")
    }
    historical.update(
        {
            (r["file"], r["method"], r["policy"]): r
            for r in rows(OLD / "calibration/pages.csv")
        }
    )
    cohorts = [
        ("test", "test", test, base / "test"),
        (
            "holdout",
            "train",
            [r["file"] for r in hold],
            old
            / "receipt_calibration_v1"
            / digest(OLD / "calibration/frozen.json")[:16],
        ),
    ]
    output = []
    for split, origin, names, cache in cohorts:
        for name in names[:4] if ctx.smoke else names:
            page = sources[origin, name]
            file = cache / (Path(name).stem + ".npz")
            with np.load(file) as z:
                hist = z["hists"]
                if (
                    hist.shape[0] != 3
                    or not (
                        hist.sum((1, 2)) == int(page["width"]) * int(page["height"])
                    ).all()
                ):
                    raise ValueError(f"Page pixels mismatch {name}")
                for i, m in enumerate(METHODS):
                    for policy, t in [
                        ("original", HISTORICAL),
                        ("calibrated", expected["thresholds"][m]),
                    ]:
                        metrics = score(hist[i], t)
                        ref = historical.get((name, m, policy))
                        if ref is None and not (
                            split == "test" and policy == "calibrated"
                        ):
                            raise ValueError(f"Missing historical scores {name}")
                        if ref and any(
                            abs(float(ref[k]) - v) > 1e-10 for k, v in metrics.items()
                        ):
                            raise ValueError(f"Historical prediction mismatch {name}")
                        output.append(
                            dict(
                                cohort=split,
                                file=name,
                                method=m,
                                policy=policy,
                                threshold=t,
                                sha256=page["sha256"],
                                cache_sha256=digest(file),
                                seconds=float(z["elapsed"][i]),
                                coverage=float(z["hits"][i] / max(1, z["hits"][0])),
                                **metrics,
                            )
                        )
    table(ctx.out / "ocr_pages.csv", output)
    summary = []
    intervals = []
    for cohort, _, names, _ in cohorts:
        for policy in ("original", "calibrated"):
            results = {}
            for method in METHODS:
                group = [
                    r
                    for r in output
                    if (r["cohort"], r["method"], r["policy"])
                    == (cohort, method, policy)
                ]
                results[method] = np.array(
                    [
                        [r[k] for k in ("AP", "F1", "IoU", "seconds", "coverage")]
                        for r in group
                    ]
                )
                summary.append(
                    dict(
                        cohort=cohort,
                        policy=policy,
                        method=method,
                        n=len(group),
                        threshold=group[0]["threshold"],
                        **dict(
                            zip(
                                ("AP", "F1", "IoU", "seconds", "coverage"),
                                results[method].mean(0),
                                strict=True,
                            )
                        ),
                    )
                )
            for ref in ("whole", "grid"):
                delta = results["ocr"] - results[ref]
                lo, hi = bootstrap(
                    delta, [r["sha256"] for r in group], ctx.cfg["bootstrap_resamples"]
                )
                for j, k in enumerate(("AP", "F1", "IoU", "seconds", "coverage")):
                    intervals.append(
                        dict(
                            cohort=cohort,
                            policy=policy,
                            vs=ref,
                            metric=k,
                            delta=delta[:, j].mean(),
                            ci95_low=lo[j],
                            ci95_high=hi[j],
                        )
                    )
    table(ctx.out / "ocr.csv", summary)
    table(ctx.out / "ocr_ci.csv", intervals)


def diagnostics(ctx):
    t = time.perf_counter()
    controls(ctx)
    ctx.log.event("controls_ready", n=len(ctx.cross), wall_s=time.perf_counter() - t)
    receipts(ctx)
    ctx.log.event("receipt_cache_verified", pages=8 if ctx.smoke else 480)
