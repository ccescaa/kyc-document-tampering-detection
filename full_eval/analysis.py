"""Cache-only scoring. Histograms are reduced online, never retained per cohort."""

from collections import Counter, defaultdict

import numpy as np

from .common import digest, fingerprint, git, load, save, table
from .data import Reader
from .inference import CONDITIONS, MODELS, cohort, degrade
from .metrics import CUTS, Summary, bootstrap, page_metrics, score_counts


def cluster(r):
    return r.get("parent_sha256", r["image_sha256"])


def occurrences(pages):
    """Keep repeated notebook draws distinct without changing the input cache key."""
    seen = Counter()
    for r in pages:
        identity = (r["split"], r["key"])
        seen[identity] += 1
        if seen[identity] > 1 and r["split"] != "sroie":
            raise ValueError(f"Unexpected repeated document key {identity}")
        yield r, seen[identity]


def estimates(items, draws):
    """Sample clusters once for each contrast, retaining all rows within a cluster."""
    groups = defaultdict(dict)
    for r in items:
        k = (r["task"], r["split"], r["condition"])
        pair = groups[k].setdefault((r["key"], r.get("occurrence", 1)), {})
        if r["model"] in pair:
            raise ValueError("Duplicate result")
        pair[r["model"]] = r
    intervals = []
    metrics = ["F1", "IoU", "AP"]
    for (task, split, cond), pages in groups.items():
        ids = sorted(pages)
        hashes = [pages[k]["trufor"]["cluster"] for k in ids]
        for pair in pages.values():
            if (
                set(pair) != set(MODELS)
                or len({(r["input_sha256"], r["mask_sha256"]) for r in pair.values()})
                != 1
            ):
                raise ValueError("Incomplete or unpaired predictions")

        def values(group, m):
            return np.array([[group[i][m][q] for q in metrics] for i in ids])

        scores = {m: values(pages, m) for m in MODELS}
        diff = {"unet_minus_trufor": scores["unet"] - scores["trufor"]}
        if cond != "original":
            base = groups[task, split, "original"]
            if set(base) != set(ids):
                raise ValueError("Incomplete grid")
            for m in MODELS:
                diff[m + "_change"] = scores[m] - values(base, m)
            diff["difference_of_changes"] = diff["unet_change"] - diff["trufor_change"]
        for label, delta in diff.items():
            lo, hi = bootstrap(delta, hashes, draws)
            for j, q in enumerate(metrics):
                intervals.append(
                    dict(
                        task=task,
                        split=split,
                        condition=cond,
                        contrast=label,
                        metric="mean_" + q,
                        n=len(ids),
                        clusters=len(set(hashes)),
                        delta=delta[:, j].mean(),
                        ci95_low=lo[j],
                        ci95_high=hi[j],
                        resamples=draws,
                    )
                )
    return intervals


def changes(summary):
    records = []
    grid = {
        (r["model"], r["condition"]): r
        for r in summary
        if r["task"] == "robustness" and r["group"] == "all" and r["policy"] == "fixed"
    }
    for m in MODELS:
        for cond in CONDITIONS[1:]:
            for q in (
                "pooled_F1",
                "pooled_IoU",
                "pooled_AP",
                "pooled_precision",
                "pooled_recall",
                "mean_F1",
                "mean_IoU",
                "mean_AP",
            ):
                orig = grid[m, "original"][q]
                cur = grid[m, cond][q]
                records.append(
                    dict(
                        model=m,
                        condition=cond,
                        metric=q,
                        original=orig,
                        degraded=cur,
                        absolute_drop=orig - cur,
                        relative_drop=(orig - cur) / orig if orig else "",
                    )
                )
    return records


def summarize(ctx, preds, frozen):
    from .plots import plots

    ctx.log.event(
        "scoring_source",
        revision=git("rev-parse", "HEAD"),
        code=fingerprint("full_eval/analysis.py", "full_eval/evidence.py"),
    )
    reader = Reader(ctx.log.root)
    summaries = defaultdict(Summary)
    items = []
    clean = []
    replay = {}
    try:
        for task in ["robustness", "generalization"]:
            pages, conditions = cohort(ctx, task)
            before = len(items) + len(clean)
            for i, (r, occurrence) in enumerate(occurrences(pages), 1):
                rgb, mask = reader.get(r)
                for condition in conditions:
                    image = degrade(rgb, condition)
                    for model in MODELS:
                        stamp, heat, c, seconds = preds[model].get(
                            r, condition, image, mask
                        )
                        policy = frozen[model]
                        base = dict(
                            task=task,
                            split=r["split"],
                            key=r["key"],
                            model=model,
                            condition=condition,
                            image_sha256=r["image_sha256"],
                            mask_sha256=r["mask_sha256"],
                            input_sha256=stamp,
                            cluster=cluster(r),
                            area_bin=r["area_bin"],
                            tamper_px=int(r["tamper_px"]),
                            seconds=seconds,
                        )
                        if not ctx.smoke:
                            base["occurrence"] = occurrence
                        if not mask.any():
                            idx = list(CUTS).index(policy["fixed"])
                            clean.append(
                                dict(
                                    **base,
                                    threshold=policy["fixed"],
                                    flagged_pixels=int(c[1, idx]),
                                    false_pixel_rate=c[1, idx] / mask.size,
                                )
                            )
                            continue
                        h, fixed = page_metrics(heat, mask, c, policy["fixed"])
                        items.append(dict(**base, threshold=policy["fixed"], **fixed))
                        for name in ("fixed", "reference"):
                            if name not in policy:
                                continue
                            values = (
                                fixed
                                if name == "fixed"
                                else {
                                    **fixed,
                                    **score_counts(c, mask.sum(), policy[name]),
                                }
                            )
                            for group in ("all", r["area_bin"]):
                                summaries[
                                    task, r["split"], condition, model, name, group
                                ].add(h, c, values)
                if i % 500 == 0:
                    ctx.log.event("scoring", task=task, pages=i, total=len(pages))
            emitted = len(items) + len(clean) - before
            if emitted != len(pages) * len(conditions) * 2:
                raise ValueError("Missing predictions")
            replay[task] = emitted
        summary = []
        for (task, split, cond, m, policy, group), s in summaries.items():
            summary.append(
                dict(
                    task=task,
                    split=split,
                    condition=cond,
                    model=m,
                    policy=policy,
                    group=group,
                    **s.compute(frozen[m][policy]),
                )
            )
        false = []
        for m in MODELS:
            cr = [r for r in clean if r["model"] == m]
            if not cr:
                raise ValueError("No clean controls")
            false.append(
                dict(
                    model=m,
                    n=len(cr),
                    receipts=len({r["cluster"] for r in cr}),
                    mean_false_pixel_rate=np.mean([r["false_pixel_rate"] for r in cr]),
                    fraction_any_flag=np.mean([r["flagged_pixels"] > 0 for r in cr]),
                )
            )
        if len(
            {
                (r["key"], r.get("occurrence", 1), r["input_sha256"], r["mask_sha256"])
                for r in clean
            }
        ) * 2 != len(clean):
            raise ValueError("Unmatched clean controls")
        tables = {
            "pages": items,
            "summary": summary,
            "clean_crops": clean,
            "false_alarms": false,
            "paired_ci": estimates(items, ctx.cfg["bootstrap_resamples"]),
            "drops": changes(summary),
        }
        for name, records in tables.items():
            table(ctx.out / (name + ".csv"), records)
        plots(ctx, reader, preds, items, summary)
        artifacts = {p.name: digest(p) for p in sorted(ctx.out.glob("*.csv"))}
        verification = dict(
            scope=ctx.spec["scope"],
            counts=replay,
            hashes=artifacts,
            paired_inputs=True,
            seal=ctx.spec["seal"],
            model_hashes=digest(ctx.out / "models.json"),
            thresholds=digest(ctx.out / "frozen.json"),
        )
        path = ctx.out / "verified.json"
        if path.is_file() and load(path) != verification:
            raise ValueError("Statistics differ from previous replay")
        save(path, verification)
        ctx.log.event(
            "cache_verification", **replay, summary=digest(ctx.out / "summary.csv")
        )
    finally:
        reader.close()
