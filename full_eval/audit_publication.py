"""Replay formal01 table calculations offline. Run after verify_publication.py."""

import random
from collections import Counter, defaultdict
from math import isclose

import numpy as np
import yaml

from .analysis import changes, estimates
from .common import HERE, OLD, OUTPUT, PROTOCOLS, digest, load, rows
from .data import PLAN, SIZES, area_bin, audit, deduplicate, partition, require_clean
from .metrics import bootstrap

MAN = OUTPUT / "manifests"
CMP = OUTPUT / "comparison/formal01"


def check(ok, context):
    if not ok:
        raise ValueError(context)


def close(actual, expected, context):
    check(
        isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-12),
        (context, actual, expected),
    )


def compare(records, path):
    for actual, saved in zip(records, rows(path), strict=True):
        check(actual.keys() == saved.keys(), path)
        for k, v in actual.items():
            if isinstance(v, str):
                check(v == saved[k], (path, k, v, saved[k]))
            else:
                close(v, saved[k], (path, k))


def samples():
    report = load(OUTPUT / "audit/b63a855df1ce5351/audit.json")
    check(report["seal"] == digest(MAN / "seal.json"), "seal")
    raw = []
    for source, (_, n) in PLAN.items():
        data = rows(MAN / "sources" / (source + ".csv"))
        keys = random.Random(42).sample(range(SIZES[source]), n)
        check([int(r["key"]) for r in data] == keys, source)
        raw.extend(data)
    check(raw == rows(MAN / "v1/manifest.csv"), "V1 order")
    pool = [
        r for r in raw if r["folder"].endswith("TrainingSet") and r["fmt"] == "JPEG"
    ]
    ids = np.random.RandomState(42).permutation(len(pool))[:2000]
    check(
        {pool[i]["key"] for i in ids} == {r["key"] for r in partition(raw)["val"]},
        "validation",
    )
    masks = {}
    for r in raw:
        check(
            masks.setdefault(r["image_sha256"], r["mask_sha256"]) == r["mask_sha256"],
            r["key"],
        )
        check(area_bin(int(r["tamper_px"])) == r["area_bin"], r["key"])
    receipts = rows(MAN / "receipts.csv")
    test = {r["file"]: r["sha256"] for r in receipts if r["split"] == "test"}
    check(len({r["sha256"] for r in receipts}) == len(receipts) == 986, "receipts")
    tiles = rows(MAN / "sroie_test.csv")
    check(len({r["key"] for r in tiles}) == 1885, "coordinates")
    for r in tiles:
        check(
            test[r["file"]] == r["parent_sha256"]
            and int(r["x"]) % 8 == int(r["y"]) % 8 == 0,
            r["key"],
        )
        check(int(r["tamper_px"]) == 0 or int(r["tamper_px"]) >= 100, r["key"])
    clean = sum(int(r["tamper_px"]) == 0 for r in tiles)
    check(
        report["receipts"]
        == dict(
            test=len(test),
            usable=len(set(r["file"] for r in tiles)),
            crops=len(tiles),
            edited=len(tiles) - clean,
            clean=clean,
        ),
        "receipt totals",
    )
    extra = set(test.values())
    kept, excluded = deduplicate(raw, extra)
    check(kept == rows(MAN / "v2/manifest.csv"), "V2 retention order")
    compare(excluded, MAN / "excluded_v2.csv")
    check(Counter(r["split"] for r in excluded) == report["removed"], "exclusions")
    keys = [int(r["key"]) for r in partition(raw)["test"]]
    grid = sorted(np.random.default_rng(0).choice(keys, 1000, replace=False).tolist())
    grid_set = set(grid)
    hashes = {
        r["image_sha256"] for r in partition(raw)["test"] if int(r["key"]) in grid_set
    }
    frequencies = Counter(
        r["image_sha256"] for r in raw if r["split"] != "excluded_nonjpeg"
    )
    check(
        [r for r in raw if frequencies[r["image_sha256"]] > 1]
        == rows(MAN / "duplicates.csv"),
        "duplicates",
    )
    check(len(test) == 360 and len(receipts) - len(test) == 626, "receipt split")
    dev = {r["file"] for r in rows(OLD / "receipts_train_pages.csv")}
    hold = {r["file"] for r in rows(OLD / "calibration/manifest.csv")}
    train = {r["file"] for r in receipts if r["split"] == "train"}
    check(
        len(dev) == 50
        and len(hold) == 120
        and dev.isdisjoint(hold)
        and dev | hold <= train
        and train.isdisjoint(test),
        "OCR cohorts",
    )
    old = {int(r["index"]) for r in rows(OLD / "TestingSet_manifest.csv")}
    print(
        "Grid unique hashes, overlap with V1 train, val and pilot IDs",
        len(hashes),
        *(
            len(hashes & {r["image_sha256"] for r in partition(raw)[s]})
            for s in ("train", "val")
        ),
        len(set(grid) & old),
    )
    for v, records in (("v1", raw), ("v2", kept)):
        stats = audit(records, extra)
        check(stats == report[v], v)
        if v == "v2":
            require_clean(stats)
        parts = partition(records)
        cross = parts["test"] + parts["fcd"] + parts["scd"] + tiles
        selected = dict(
            train=[int(r["key"]) for r in parts["train"]],
            validation=[int(r["key"]) for r in parts["val"][:1000]],
            grid=grid,
            cross=[[r["split"], r["key"]] for r in cross],
        )
        check(load(MAN / v / "grid_keys.json") == grid, v)
        check(load(MAN / v / "validation_keys.json") == selected["validation"], v)
        out = OUTPUT / PROTOCOLS[v] / "formal01"
        check(selected == load(out / "selected_keys.json"), v + " selection")
        yield v, out, cross, set(grid)


def controls(out, draws):
    src = load(out / "source_classifier.json")
    folds = {}
    counts = Counter()
    for r in rows(out / "source_predictions.csv"):
        check(folds.setdefault(r["sha256"], r["fold"]) == r["fold"], "source leakage")
        counts[r["split"], r["predicted"]] += 1
    matrix = np.array([[counts[a, b] for b in src["labels"]] for a in src["labels"]])
    check(matrix.tolist() == src["confusion"] and matrix.sum() == 9000, "source matrix")
    close(
        np.mean(matrix.diagonal() / matrix.sum(1)),
        src["balanced_accuracy"],
        "source accuracy",
    )
    clean = rows(out / "clean_crops.csv")
    for r in rows(out / "false_alarms.csv"):
        group = [p for p in clean if p["model"] == r["model"]]
        flags = np.array([int(p["flagged_pixels"]) for p in group])
        check(
            len(group) == int(r["n"])
            and len({p["cluster"] for p in group}) == int(r["receipts"]),
            r,
        )
        close(flags.mean() / 512**2, r["mean_false_pixel_rate"], r)
        close(np.mean(flags > 0), r["fraction_any_flag"], r)
    scan = rows(out / "ocr_development_scan.csv")
    thresholds = load(OLD / "calibration/frozen.json")["thresholds"]
    for method, threshold in thresholds.items():
        scores = [
            (float(r["mean_page_F1"]), -float(r["threshold"]))
            for r in scan
            if r["method"] == method
        ]
        close(-max(scores)[1], threshold, method)
    metrics = ["AP", "F1", "IoU", "seconds", "coverage"]
    pages = rows(out / "ocr_pages.csv")
    values = {}
    for r in rows(out / "ocr.csv"):
        threshold = (
            thresholds[r["method"]]
            if r["policy"] == "calibrated"
            else load(OLD / "threshold.json")["threshold"]
        )
        close(r["threshold"], threshold, r)
        keys = ("cohort", "policy", "method")
        group = sorted(
            (p for p in pages if all(p[k] == r[k] for k in keys)),
            key=lambda p: p["sha256"],
        )
        data = np.array([[float(p[k]) for k in metrics] for p in group])
        hashes = [p["sha256"] for p in group]
        check(len(set(hashes)) == len(group) == int(r["n"]), r)
        values[tuple(r[k] for k in keys)] = data, hashes
        for k, val in zip(metrics, data.mean(0), strict=True):
            close(val, r[k], r)
    for r in rows(out / "ocr_ci.csv"):
        key = r["cohort"], r["policy"]
        a, ids = values[key + ("ocr",)]
        b, other = values[key + (r["vs"],)]
        check(ids == other, key)
        delta = (a - b)[:, metrics.index(r["metric"])]
        lo, hi = bootstrap(delta, ids, draws)
        for k, val in zip(
            ("delta", "ci95_low", "ci95_high"),
            (delta.mean(), lo[0], hi[0]),
            strict=True,
        ):
            close(val, r[k], r)


def run(v, out, cross, grid):
    name = "reproduction" if v == "v1" else "deduplicated"
    cfg = yaml.safe_load((HERE / "configs" / (name + ".yaml")).read_text())
    spec = load(out / "protocol.json")
    check(spec["config"] == cfg and spec["peer"] is None, v + " configuration")
    frozen = load(out / "frozen.json")
    history = rows(out / "training.csv")
    winner = max(history, key=lambda x: float(x["F1"]))
    best = load(out / "best.json")
    check(
        len(history) == cfg["epochs"]
        and int(winner["epoch"]) == best["epoch"] == frozen["unet"]["epoch"],
        v,
    )
    close(winner["F1"], frozen["unet"]["val_F1"], v)
    close(winner["threshold"], frozen["unet"]["fixed"], v)
    check(best["history"] == digest(out / "training.csv"), v + " history")
    expected = {(r["split"], r["key"]): r for r in cross}
    groups = defaultdict(list)
    pages = rows(out / "pages.csv")
    for r in pages + rows(out / "clean_crops.csv"):
        ref = expected[r["split"], r["key"]]
        check(
            all(
                ref[k] == r[k]
                for k in ("image_sha256", "mask_sha256", "area_bin", "tamper_px")
            ),
            r["key"],
        )
        check(r["cluster"] == ref.get("parent_sha256", ref["image_sha256"]), r["key"])
        if r["task"] == "robustness":
            check(int(r["key"]) in grid, r["key"])
        if "F1" in r:
            for k in ("F1", "IoU", "AP", "oracle_F1"):
                r[k] = float(r[k])
            for group in ("all", r["area_bin"]):
                groups[r["task"], r["split"], r["condition"], r["model"], group].append(
                    r
                )
    summary = rows(out / "summary.csv")
    for r in summary:
        group = groups[
            tuple(r[k] for k in ("task", "split", "condition", "model", "group"))
        ]
        check(len(group) == int(r["n"]), r)
        close(r["threshold"], frozen[r["model"]][r["policy"]], r)
        for k in ("F1", "IoU", "AP"):
            if r["policy"] == "fixed" or k == "AP":
                close(np.mean([p[k] for p in group]), r["mean_" + k], r)
        f = float(r["pooled_F1"])
        close(f / (2 - f), r["pooled_IoU"], r)
        p, rec = float(r["pooled_precision"]), float(r["pooled_recall"])
        close(2 * p * rec / (p + rec) if p + rec else 0, f, r)
    draws = cfg["bootstrap_resamples"]
    intervals = estimates(pages, draws)
    compare(intervals, out / "paired_ci.csv")
    keys = ("task", "split", "condition")

    def group_id(r):
        return tuple(r[k] for k in keys)

    contrasts = {
        group_id(r): r
        for r in intervals
        if r["contrast"] == "unet_minus_trufor" and r["metric"] == "mean_F1"
    }
    pooled = {
        (group_id(r), r["model"]): r["pooled_F1"]
        for r in summary
        if r["group"] == "all" and r["policy"] == "fixed"
    }
    for r in rows(CMP / "head_to_head.csv"):
        if r["protocol"] != v:
            continue
        ci = contrasts.pop(group_id(r))
        for model in ("trufor", "unet"):
            close(r[model + "_pooled_F1"], pooled[group_id(r), model], r)
        for k in ("n", "clusters", "ci95_low", "ci95_high"):
            close(r["mean_delta_" + k if k.startswith("ci") else k], ci[k], r)
    check(not contrasts, "missing comparisons")
    numeric = [
        {k: float(x) if k.startswith(("mean_", "pooled_")) else x for k, x in r.items()}
        for r in summary
    ]
    compare(changes(numeric), out / "drops.csv")
    controls(out, draws)
    print(
        v,
        "verified splits, training metadata, means, pooled identities, intervals, drops and controls",
    )
    return [dict(protocol=v, **r) for r in summary]


if __name__ == "__main__":
    combined = []
    for args in samples():
        combined.extend(run(*args))
    compare(combined, CMP / "protocols.csv")
