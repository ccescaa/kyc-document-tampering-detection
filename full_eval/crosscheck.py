"""Check both local training runs and join their paired comparisons after full."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
import re

from PIL import Image

from .common import OUTPUT, PROTOCOLS, digest, freeze, key, load, rows, table
from .evidence import check_tables


def require(ok, what):
    if not ok:
        raise ValueError(what)


def checkpoints(out, folder, spec):
    best = load(out / "best.json")
    latest = load(folder / "latest.json")
    epochs = spec["config"]["epochs"]
    history = rows(out / "training.csv")
    require(
        best == load(folder / "complete.json")
        and digest(folder / "best.pth") == best["weights"]
        == load(out / "models.json")["unet"]["sha256"]
        and digest(out / "training.csv") == best["history"]
        == digest(folder / "training.csv"),
        "Training artifact mismatch",
    )
    require(
        [int(r["epoch"]) for r in history] == list(range(1, epochs + 1))
        and latest["epoch"] == epochs
        and latest["best"]["epoch"] == best["epoch"]
        and max(float(r["F1"]) for r in history) == best["F1"],
        "Incomplete training or incorrect best epoch",
    )
    points = {}
    for path in sorted(folder.glob("step-*.pth")):
        signature = load(path.with_suffix(".json"))
        points[path.name] = digest(path)
        require(signature == dict(sha256=points[path.name], spec=best["spec"]), path)
    require(len(points) == 2 and latest["file"] == max(points), "Recovery points")
    return dict(best_weights=best["weights"], recovery=points)


def paired(out, version):
    frozen = load(out / "frozen.json")
    inputs = {}
    values = defaultdict(list)
    for name in ("pages.csv", "clean_crops.csv"):
        for r in rows(out / name):
            group = (r["task"], r["split"], r["condition"])
            model = r["model"]
            require(float(r["threshold"]) == frozen[model]["fixed"], "Threshold")
            uid = (*group, r["key"], r["occurrence"], model)
            inputs[uid] = (name, r["image_sha256"], r["input_sha256"],
                           r["mask_sha256"], r["cluster"], r["tamper_px"])
            if name == "pages.csv":
                values[group, model].append(float(r["F1"]))
    means = {}
    for r in rows(out / "summary.csv"):
        if (r["policy"], r["group"]) != ("fixed", "all"):
            continue
        group = (r["task"], r["split"], r["condition"])
        index = group, r["model"]
        scores = values[index]
        require(len(scores) == int(r["n"]) > 0 and index not in means, index)
        require(isclose(sum(scores) / len(scores), float(r["mean_F1"]), abs_tol=1e-10), index)
        means[index] = r
    results, seen = [], set()
    for r in rows(out / "paired_ci.csv"):
        if r["contrast"] != "unet_minus_trufor" or r["metric"] != "mean_F1":
            continue
        group = (r["task"], r["split"], r["condition"])
        require(group not in seen, "Repeated contrast")
        seen.add(group)
        u, t = means[group, "unet"], means[group, "trufor"]
        delta = float(u["mean_F1"]) - float(t["mean_F1"])
        require(isclose(delta, float(r["delta"]), abs_tol=1e-10), group)
        require(r["resamples"] == "5000" and r["n"] == u["n"] == t["n"], group)
        results.append(dict(
            protocol=version, task=group[0], split=group[1], condition=group[2],
            n=r["n"], clusters=r["clusters"], unet_pooled_F1=u["pooled_F1"],
            trufor_pooled_F1=t["pooled_F1"], unet_mean_F1=u["mean_F1"],
            trufor_mean_F1=t["mean_F1"], mean_F1_unet_minus_trufor=r["delta"],
            mean_delta_ci95_low=r["ci95_low"], mean_delta_ci95_high=r["ci95_high"],
        ))
    require(len(results) == 14 and len(means) == len(values) == 28, "Missing contrasts")
    return inputs, results


def verify(root, run):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", run), "Run ID")
    dest = OUTPUT / "comparison" / run
    sources = load(dest / "sources.json")
    evidence, combined, contrasts = {}, [], []
    previous = None
    for version, name in PROTOCOLS.items():
        out = OUTPUT / name / run
        spec = load(out / "protocol.json")
        require((spec["scope"], spec["protocol"], spec["run_id"]) ==
                ("formal", version, run), "Wrong protocol")
        checked = check_tables(out)
        require(sources[version] == digest(out / "summary.csv"), "Source mismatch")
        combined.extend(dict(protocol=version, **r) for r in rows(out / "summary.csv"))
        folder = root / "runs/full_evaluation/checkpoints" / run / version
        proof = checkpoints(out, folder, spec)
        inputs, results = paired(out, version)
        require(previous is None or previous == inputs, "Protocol input mismatch")
        previous = inputs
        contrasts.extend(results)
        figures = {}
        for file in sorted((out / "figures").glob("*")):
            with Image.open(file) as im:
                im.load()
            figures[file.name] = digest(file)
        require(len(figures) >= 7, "Missing figures")
        evidence[version] = dict(**proof, tables=len(checked["hashes"]),
                                 predictions=len(inputs), figures=figures,
                                 paired_input_hash=key(sorted(inputs.items())))
    require(rows(dest / "protocols.csv") == combined, "Changed comparison")
    comparison = dest / "head_to_head.csv"
    if comparison.exists():
        require(rows(comparison) == contrasts, "Changed paired comparison")
    else:
        table(comparison, contrasts)
    freeze(dest / "crosscheck.json", dict(
        protocols=evidence, same_inputs=True, resamples=5000,
        head_to_head_sha256=digest(comparison),
        protocols_sha256=digest(dest / "protocols.csv"),
    ))
    print(f"Verified {len(contrasts)} contrasts and {len(previous):,} rows per protocol")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    verify(args.root, args.run_id)
