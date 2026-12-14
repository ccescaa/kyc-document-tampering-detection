"""Audit saved outputs and produce a short per-attempt lab note."""

from collections import Counter

from .common import atomic, digest, load, rows


def check_tables(path):
    verified = load(path / "verified.json")
    for name, expected in verified["hashes"].items():
        if digest(path / name) != expected:
            raise ValueError(f"Changed score table {name}")
    if (
        digest(path / "frozen.json") != verified["thresholds"]
        or digest(path / "models.json") != verified["model_hashes"]
    ):
        raise ValueError("Model or threshold fingerprint changed")
    spec = load(path / "protocol.json")
    if verified["scope"] != spec["scope"] or verified["seal"] != spec["seal"]:
        raise ValueError("Run output provenance mismatch")
    pairs = {}
    counts = Counter()
    for file in ("pages.csv", "clean_crops.csv"):
        for r in rows(path / file):
            uid = (
                r["task"],
                r["split"],
                r["key"],
                r.get("occurrence", "1"),
                r["condition"],
            )
            pair = pairs.setdefault(uid, {})
            if r["model"] in pair:
                raise ValueError("Repeated prediction")
            pair[r["model"]] = (r["input_sha256"], r["mask_sha256"])
            counts[r["task"]] += 1
    if any(
        set(p) != {"trufor", "unet"} or p["trufor"] != p["unet"] for p in pairs.values()
    ):
        raise ValueError("Unmatched predictions")
    if counts != verified["counts"] or counts != {
        "robustness": 20 * spec["grid_count"],
        "generalization": 2 * spec["cross_count"],
    }:
        raise ValueError("Unexpected row count")
    return verified


def record(ctx):
    log = ctx.log
    checked = check_tables(ctx.out)
    title = f"{log.id} / {ctx.version} / {checked['scope']}"
    lines = [
        f"# {title}",
        "",
        f"Git {log.commit}. Attempt {log.attempt}.",
        f"Input inventory SHA-256 {checked['seal']}.",
        f"Verified {checked['counts']['robustness']:,} grid rows and {checked['counts']['generalization']:,} cross-source rows against paired RGB and mask hashes.",
        "",
    ]
    if ctx.smoke:
        lines += [
            "Pipeline verification only. Neither model was evaluated here for scientific conclusions. The small U-Net is discarded for formal work.",
            "",
        ]
    elif ctx.version == "v1":
        lines += [
            "Historical reproduction only. Identical original images occur in separate splits. Refer to V2 for the held-out comparison.",
            "",
        ]
    else:
        lines += [
            "Primary held-out comparison. The receipt table separates tampered crops from clean regions of edited pages.",
            "",
        ]
    lines += [
        "| Model | Condition | Pooled F1 | Original minus condition | Mean AP |",
        "|---|---|---:|---:|---:|",
    ]
    summary = [
        r
        for r in rows(ctx.out / "summary.csv")
        if r["task"] == "robustness" and r["policy"] == "fixed" and r["group"] == "all"
    ]
    raw = {
        r["model"]: float(r["pooled_F1"])
        for r in summary
        if r["condition"] == "original"
    }
    for r in summary:
        f1 = float(r["pooled_F1"])
        lines.append(
            f"| {r['model']} | {r['condition']} | {f1:.5f} | {raw[r['model']] - f1:+.5f} | {float(r['mean_AP']):.5f} |"
        )
    if not ctx.smoke:
        for model in raw:
            low = min(
                (
                    r
                    for r in summary
                    if r["model"] == model and r["condition"] != "original"
                ),
                key=lambda r: float(r["pooled_F1"]),
            )
            lines += [
                "",
                f"{model} reached its lowest degraded pooled F1 under {low['condition']} ({float(low['pooled_F1']):.4f}).",
            ]
    lines += [
        "",
        "Use paired_ci.csv for image-level paired uncertainty. Absolute pooled drops and relative drops are in drops.csv. Post-hoc thresholds are diagnostic bounds only.",
    ]
    note = "\n".join(lines) + "\n"
    atomic(log.logs / (log.attempt + "-" + ctx.version + ".md"), note)
    log.event(
        "artifacts_checked",
        tables=len(checked["hashes"]),
        paired_rows=sum(checked["counts"].values()),
        summary_sha256=checked["hashes"]["summary.csv"],
        scope=checked["scope"],
    )
