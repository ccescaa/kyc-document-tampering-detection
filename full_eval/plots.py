"""Render only measured values and matched examples. Original pixels stay local."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import rows, table
from .inference import CONDITIONS, MODELS, degrade

COLORS = ["#05756d", "#b1482a"]
NAMES = ["TruFor", "ResNet34 U-Net"]


def plots(ctx, reader, preds, items, summary):
    dest = ctx.out / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    scope = (
        "SMOKE TEST  /  pipeline checks only"
        if ctx.smoke
        else "DocGuard  /  " + ctx.version.upper()
    )

    def finish(fig, name, title, ext="png"):
        fig.suptitle(
            f"{title}     ·     {scope}",
            fontsize=13,
            fontweight="bold",
            color="#19314b",
        )
        target = dest / (name + "." + ext)
        tmp = target.with_suffix(".tmp")
        fig.savefig(tmp, dpi=155, format=ext, facecolor="white")
        tmp.replace(target)
        plt.close(fig)

    def axes():
        return plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")

    def style(ax, title):
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(0.02, ax.get_ylim()[1] * 1.13))
        ax.legend(frameon=False, fontsize=9)

    grid = {
        (r["model"], r["condition"]): r
        for r in summary
        if r["task"] == "robustness" and r["group"] == "all" and r["policy"] == "fixed"
    }
    for filename, title, sets in [
        (
            "jpeg",
            "JPEG recompression",
            [
                ("Pooled pixel F1", CONDITIONS[:6], "pooled_F1"),
                ("Mean image AP", CONDITIONS[:6], "mean_AP"),
            ],
        ),
        (
            "resize_blur",
            "Resolution and blur",
            [
                (
                    "Pooled F1 by resize factor",
                    ("original", "resize0.75", "resize0.5"),
                    "pooled_F1",
                ),
                (
                    "Pooled F1 by Gaussian sigma",
                    ("original", "blur1", "blur2"),
                    "pooled_F1",
                ),
            ],
        ),
    ]:
        fig, axs = axes()
        for ax, (label, conds, q) in zip(axs, sets, strict=True):
            for j, m in enumerate(MODELS):
                ax.plot(
                    [
                        s.replace("jpeg", "Q")
                        .replace("original", "Raw")
                        .replace("resize", "")
                        .replace("blur", "")
                        for s in conds
                    ],
                    [grid[m, c][q] for c in conds],
                    marker=["o", "s"][j],
                    color=COLORS[j],
                    label=NAMES[j],
                )
            style(ax, label)
        finish(fig, filename, title)
    cross = {
        (r["model"], r["split"], r["group"]): r
        for r in summary
        if r["task"] == "generalization" and r["policy"] == "fixed"
    }
    for filename, title, keys, labels in [
        (
            "domains",
            "Document source",
            [(s, "all") for s in ["test", "fcd", "scd", "sroie"]],
            ["Test", "FCD", "SCD", "Receipts"],
        ),
        (
            "area",
            "TestingSet by annotated area",
            [("test", s) for s in ["<0.5%", "0.5-2%", ">2%"]],
            ["<0.5%", "0.5–2%", ">2%"],
        ),
    ]:
        fig, axs = axes()
        for ax, q, label in zip(
            axs,
            ["pooled_F1", "mean_AP"],
            ["Pooled pixel F1", "Mean image AP"],
            strict=True,
        ):
            for j, m in enumerate(MODELS):
                ax.bar(
                    np.arange(len(keys)) + (j - 0.5) * 0.37,
                    [cross.get((m, *k), {}).get(q, np.nan) for k in keys],
                    0.36,
                    color=COLORS[j],
                    label=NAMES[j],
                )
            ax.set_xticks(range(len(keys)), labels)
            style(ax, label)
        finish(fig, filename, title)
    fig, axs = axes()
    ocr = rows(ctx.out / "ocr.csv")
    for ax, q, label in zip(
        axs, ["F1", "seconds"], ["Mean page F1", "Seconds per page"], strict=True
    ):
        for j, (cohort, policy) in enumerate(
            [("test", "original"), ("holdout", "calibrated")]
        ):
            group = [r for r in ocr if r["cohort"] == cohort and r["policy"] == policy]
            ax.bar(
                np.arange(3) + (j - 0.5) * 0.37,
                [float(r[q]) for r in group],
                0.36,
                color=COLORS[j],
                label=f"{cohort}, {policy} (n={group[0]['n']})",
            )
        ax.set_xticks(range(3), ["Whole", "Grid", "OCR"])
        style(ax, label)
    finish(fig, "ocr", "Full-page T-SROIE cohorts")
    choices = []
    for task, cond in [("generalization", "original"), ("robustness", "jpeg75")]:
        ranked = {}
        for r in items:
            if r["task"] == task and r["split"] == "test" and r["condition"] == cond:
                ranked.setdefault(r["key"], {})[r["model"]] = r["F1"]
        order = sorted(ranked, key=lambda k: (sum(ranked[k].values()), int(k)))
        ref = {
            r["key"]: r
            for r in (ctx.cross if task == "generalization" else ctx.grid)
            if r["split"] == "test"
        }
        fig, axs = plt.subplots(3, 4, figsize=(10, 8.7), layout="constrained")
        for axes_row, rank, index in zip(
            axs, ["High", "Median", "Low"], [-1, len(order) // 2, 0], strict=True
        ):
            k = order[index]
            r = ref[k]
            rgb, truth = reader.get(r)
            img = degrade(rgb, cond)
            choices.append(dict(condition=cond, rank=rank, key=k, **ranked[k]))
            axes_row[0].imshow(img)
            axes_row[0].set_title(f"{rank}   /   {k}", fontsize=10)
            axes_row[1].imshow(truth, cmap="gray", vmin=0, vmax=1)
            axes_row[1].set_title("Annotation", fontsize=10)
            for j, m in enumerate(MODELS):
                _, heat, _, _ = preds[m].get(r, cond, img, truth)
                ax = axes_row[j + 2]
                ax.imshow(heat.astype(np.float32), cmap="inferno", vmin=0, vmax=1)
                ax.set_title(f"{NAMES[j]}  F1 {ranked[k][m]:.3f}", fontsize=10)
            for ax in axes_row:
                ax.set_axis_off()
        finish(fig, "cases_" + cond, "TestingSet · " + cond, "jpg")
    table(ctx.out / "cases.csv", choices)
