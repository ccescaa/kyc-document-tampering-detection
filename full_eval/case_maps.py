"""Plot mask and prediction arrays only, from a local formal prediction cache."""
import argparse
from types import SimpleNamespace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import OUTPUT, load, rows
from .data import Reader
from .inference import Predictor, degrade


def render(root, run):
    out = OUTPUT / "v2_deduplicated" / run
    work = root / "runs/full_evaluation"
    ctx = SimpleNamespace(cache=work / "prediction_cache/formal")
    models = load(out / "models.json")
    readers = {m: Predictor(ctx, m, models[m], None, True) for m in models}
    test = {r["key"]: r for r in rows(work / "manifests/v2/manifest.csv")
            if r["split"] == "test"}
    reader = Reader(root)
    try:
        for condition in ("original", "jpeg75"):
            choices = [r for r in rows(out / "cases.csv") if r["condition"] == condition]
            fig, axes = plt.subplots(3, 3, figsize=(9.4, 9.5), layout="constrained")
            for panels, case in zip(axes, choices, strict=True):
                r = test[case["key"]]
                image, truth = reader.get(r)
                image = degrade(image, condition)
                panels[0].imshow(truth, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                panels[0].set_title(f"{case['rank']}   ·   mask #{r['key']}", fontsize=11)
                for ax, m, label in zip(panels[1:], ("unet", "trufor"), ("U-Net", "TruFor")):
                    _, heat, _, _ = readers[m].get(r, condition, image, truth)
                    layer = ax.imshow(heat.astype(np.float32), cmap="inferno", vmin=0, vmax=1)
                    ax.set_title(f"{label}   ·   F1 {float(case[m]):.3f}", fontsize=11)
                for ax in panels:
                    ax.axis("off")
            fig.suptitle("TestingSet   /   " + ("Original" if condition == "original" else "JPEG Q75"))
            fig.colorbar(layer, ax=axes[:, 1:], shrink=0.56, aspect=30, label="Model score")
            fig.savefig(out / f"maps_{condition}.png", dpi=135)
            plt.close(fig)
    finally:
        reader.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--run-id", default="formal01")
    args = p.parse_args()
    render(args.root, args.run_id)
