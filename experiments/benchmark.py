"""Matched DocTamper evaluation of two detectors under single JPEG re-encoding."""

import hashlib
import importlib.metadata
import io
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, features

from docguard import dataset, read_rows
from core.experiment_metrics import BINS, histogram, score, write_csv
from core.unet_training import (
    PHASE2,
    TRAIN_COUNT,
    VAL_COUNT,
    file_hash,
    spec_key,
    write_json,
)

SPLITS = ("TestingSet", "FCD")
MODELS = ("trufor", "unet")
CONDITIONS = {"raw": None, "jpeg_q95": 95, "jpeg_q75": 75}
METRICS = ("AP", "F1", "IoU")
SAMPLES_PER_SPLIT = 500
RESAMPLES = 5000
JPEG_SUBSAMPLING = "4:2:0"


def cohort(root):
    pages = []
    for split in SPLITS:
        folder, rows = dataset(root, split, SAMPLES_PER_SPLIT)
        if len(rows) != SAMPLES_PER_SPLIT or len({row["file"] for row in rows}) != len(
            rows
        ):
            raise ValueError(f"Incomplete or duplicate test keys in {split}")
        for row in rows:
            image = folder / "images" / row["file"]
            mask = folder / "masks" / f"{image.stem}.png"
            pages.append(
                {
                    "split": split,
                    "key": int(row["index"]),
                    "file": image.name,
                    "type": row["type"],
                    "image": image,
                    "mask": mask,
                    "image_sha256": file_hash(image),
                    "mask_sha256": file_hash(mask),
                }
            )
    return pages


def jpeg_variant(rgb, quality):
    encoded = io.BytesIO()
    rgb.save(encoded, format="JPEG", quality=quality, subsampling=JPEG_SUBSAMPLING)
    data = encoded.getvalue()
    with Image.open(io.BytesIO(data)) as decoded:
        result = np.asarray(decoded.convert("RGB"))
    return result, hashlib.sha256(data).hexdigest()


def load_page(page):
    with Image.open(page["image"]) as image:
        rgb = image.convert("RGB")
    with Image.open(page["mask"]) as mask_file:
        mask = np.asarray(mask_file) > 0
    if (
        rgb.size != (512, 512)
        or mask.shape != (512, 512)
        or not mask.any()
        or mask.all()
    ):
        raise ValueError(
            f"Invalid image or annotation for {page['split']}/{page['file']}"
        )
    return rgb, mask


def checkpoint_info(checkpoint, metadata_path, manifest, test_hashes):
    info = json.loads(metadata_path.read_text(encoding="utf-8"))
    if info["phase2_commit"] != PHASE2 or info["architecture"] != "resnet34_unet":
        raise ValueError("U-Net checkpoint provenance does not match Phase 2")
    if info["checkpoint_sha256"] != file_hash(checkpoint) or info[
        "manifest_sha256"
    ] != file_hash(manifest):
        raise ValueError(
            "U-Net checkpoint or its training manifest does not match its recorded hash"
        )
    digest = set()
    keys = set()
    by_split = defaultdict(int)
    for row in read_rows(manifest):
        image_hash = row["sha256"]
        key = int(row["key"])
        if len(image_hash) != 64 or any(
            c not in "0123456789abcdef" for c in image_hash
        ):
            raise ValueError("Invalid SHA-256 in the U-Net training manifest")
        if (
            image_hash in digest
            or image_hash in test_hashes
            or key in keys
            or not 0 <= key < 120000
        ):
            raise ValueError(
                "Duplicate or held-out sample in the U-Net training manifest"
            )
        digest.add(image_hash)
        keys.add(key)
        by_split[row["split"]] += 1
    if (
        by_split != {"train": TRAIN_COUNT, "val": VAL_COUNT}
        or not 0 < info["threshold"] <= 1
    ):
        raise ValueError(
            "Expected 6,000 train and 600 validation images and a frozen threshold"
        )
    return info


def trufor_setup(root, out):
    model_root = root / "TruFor" / "TruFor_train_test"
    weights = model_root / "pretrained_models" / "weights" / "trufor.pth.tar"
    revision = subprocess.run(
        ["git", "-C", str(model_root.parent), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    changes = subprocess.run(
        [
            "git",
            "-C",
            str(model_root.parent),
            "status",
            "--porcelain",
            "--untracked-files=no",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if changes:
        raise ValueError(
            "TruFor has source changes. Restore or use the frozen upstream revision."
        )
    trufor = {
        "revision": revision,
        "weights_sha256": file_hash(weights),
        "max_side": 2048,
        "torch": importlib.metadata.version("torch"),
    }
    previous = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    threshold = json.loads((out / "threshold.json").read_text(encoding="utf-8"))[
        "threshold"
    ]
    if (previous["trufor_revision"], previous["weights_sha256"]) != (
        revision,
        trufor["weights_sha256"],
    ):
        raise ValueError(
            "TruFor source and weights must match the frozen DocTamper baseline"
        )
    previous_packages_match = all(
        importlib.metadata.version(name) == previous["packages"][name]
        for name in ("torch", "torchvision", "timm", "numpy", "Pillow")
    )

    def predict_factory():
        from core.detector import Detector

        model = Detector(model_root, max_side=trufor["max_side"])
        return lambda image: model.predict(image)[0]

    return trufor, threshold, predict_factory, previous_packages_match


def unet_factory(checkpoint):
    import torch

    from core.unet_training import new_model, normalize

    model = new_model()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.cuda().eval()

    @torch.inference_mode()
    def predict(image):
        with torch.amp.autocast("cuda"):
            logits = model(torch.from_numpy(normalize(image))[None].cuda())
        return logits[0, 0].float().sigmoid().cpu().numpy()

    return predict


def old_prediction(root, page, mask, threshold, old_rows):
    paths = root / "runs" / "b0_seed0_v1" / f"{page['split']}_raw" / "maps"
    path = paths / f"{Path(page['file']).stem}.npz"
    original = old_rows.get((page["split"], page["file"]))
    if not path.is_file() or original is None:
        return None
    with np.load(path) as saved:
        hist = histogram(saved["map"], mask)
    metrics = score(hist, threshold)
    if all(
        np.isclose(value, float(original[name]), rtol=0, atol=1e-10)
        for name, value in metrics.items()
    ):
        return hist
    return None


def cached_histogram(path, pixel_count, positives):
    with np.load(path) as saved:
        hist = saved["hist"]
        input_sha = str(saved["input_sha256"])
    if (
        hist.shape != (2, BINS)
        or hist.dtype.kind not in "iu"
        or np.any(hist < 0)
        or hist.sum() != pixel_count
        or hist[0].sum() != positives
        or len(input_sha) != 64
    ):
        raise ValueError(f"Invalid benchmark cache entry {path}")
    return hist, input_sha


def evaluate(root, cache, pages, model, threshold, factory, old_rows, cache_only=False):
    predict = None
    results = []
    if not cache_only:
        cache.mkdir(parents=True, exist_ok=True)
    for idx, page in enumerate(pages, start=1):
        rgb, mask = load_page(page)
        positives = int(mask.sum())
        for condition, quality in CONDITIONS.items():
            cache_id = spec_key([page["image_sha256"], page["mask_sha256"], condition])
            path = cache / f"{cache_id}.npz"
            if path.is_file():
                hist, input_sha = cached_histogram(path, mask.size, positives)
            else:
                if cache_only:
                    raise ValueError(f"Missing smoke cache entry {path}")
                hist = None
                if condition == "raw" and old_rows:
                    hist = old_prediction(root, page, mask, threshold, old_rows)
                if quality is None:
                    image = np.asarray(rgb)
                    input_sha = page["image_sha256"]
                else:
                    image, input_sha = jpeg_variant(rgb, quality)
                if hist is None:
                    if predict is None:
                        predict = factory()
                    hist = histogram(predict(image), mask)
                temporary = path.with_suffix(".tmp")
                with temporary.open("wb") as handle:
                    np.savez_compressed(
                        handle, hist=hist.astype(np.int32), input_sha256=input_sha
                    )
                temporary.replace(path)
            entry = {
                k: page[k]
                for k in ("split", "key", "file", "type", "image_sha256", "mask_sha256")
            }
            results.append(
                (
                    {
                        **entry,
                        "model": model,
                        "condition": condition,
                        "input_sha256": input_sha,
                        "threshold": threshold,
                        "edited_fraction": positives / mask.size,
                        **score(hist, threshold),
                    },
                    hist,
                )
            )
        if len(pages) > 20 and (idx % 100 == 0 or idx == len(pages)):
            print(
                f"{model}: {idx}/{len(pages)} pages across {len(CONDITIONS)} conditions",
                flush=True,
            )
    return results


def summarize(results):
    groups = defaultdict(list)
    for row, hist in results:
        groups[(row["split"], row["model"], row["condition"])].append((row, hist))
    summary = []
    for (split, model, condition), pairs in groups.items():
        rows, hists = zip(*pairs)
        threshold = rows[0]["threshold"]
        pooled = score(np.sum(hists, axis=0, dtype=np.int64), threshold)
        summary.append(
            dict(
                split=split,
                model=model,
                condition=condition,
                n=len(rows),
                threshold=threshold,
                **{
                    f"mean_page_{metric}": float(np.mean([r[metric] for r in rows]))
                    for metric in METRICS
                },
                **{f"pooled_{metric}": pooled[metric] for metric in METRICS},
            )
        )
    return summary


def cluster_ci(deltas, hashes, resamples=RESAMPLES):
    """Resample original images; keep all rows in each sampled image cluster."""
    _, groups, counts = np.unique(hashes, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), deltas.shape[1]))
    np.add.at(sums, groups, deltas)
    rng = np.random.default_rng(0)
    draws = rng.integers(len(counts), size=(resamples, len(counts)))
    bootstrap = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    return np.quantile(bootstrap, [0.025, 0.975], axis=0)


def paired_changes(rows):
    index = {(r["split"], r["key"], r["model"], r["condition"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate benchmark score rows")
    output = []
    for split in SPLITS:
        keys = sorted({r["key"] for r in rows if r["split"] == split})
        hashes = [index[split, k, MODELS[0], "raw"]["image_sha256"] for k in keys]
        for condition in CONDITIONS:
            scores = {}
            for model in MODELS:
                matched = [index[split, key, model, condition] for key in keys]
                scores[model] = np.array(
                    [[row[metric] for metric in METRICS] for row in matched]
                )
            if condition == "raw":
                differences = {"unet_minus_trufor": scores["unet"] - scores["trufor"]}
                raw = scores
            else:
                differences = {model: scores[model] - raw[model] for model in MODELS}
                differences["unet_minus_trufor_change"] = (
                    differences["unet"] - differences["trufor"]
                )
            for comparison, values in differences.items():
                lower, upper = cluster_ci(values, hashes)
                for i, metric in enumerate(METRICS):
                    output.append(
                        {
                            "split": split,
                            "condition": condition,
                            "comparison": comparison,
                            "metric": metric,
                            "n": len(keys),
                            "distinct_images": len(set(hashes)),
                            "delta": float(values[:, i].mean()),
                            "ci95_low": lower[i],
                            "ci95_high": upper[i],
                        }
                    )
    return output


def draw_curves(path, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {(r["split"], r["model"], r["condition"]): r for r in summary}
    fig, axes = plt.subplots(
        2, 2, figsize=(9, 6), sharex=True, sharey="row", layout="constrained"
    )
    styles = {"trufor": ("TruFor", "#166b74", "o"), "unet": ("U-Net", "#a7412b", "s")}
    for col, split in enumerate(SPLITS):
        axes[0, col].set_title("DocTamper " + split)
        for row, metric in enumerate(("AP", "F1")):
            ax = axes[row, col]
            for model, (label, color, marker) in styles.items():
                values = [
                    data[split, model, c][f"mean_page_{metric}"] for c in CONDITIONS
                ]
                ax.plot(
                    range(len(CONDITIONS)),
                    values,
                    label=label,
                    color=color,
                    marker=marker,
                    linewidth=2,
                )
            ax.set_ylabel(f"Mean per-page pixel {metric}")
            ax.grid(axis="y", alpha=0.25)
            ax.set_xticks(range(len(CONDITIONS)), ["Original", "JPEG Q95", "JPEG Q75"])
    axes[0, 0].legend(frameon=False)
    temporary = path.with_suffix(".tmp")
    fig.savefig(temporary, format="png", dpi=180)
    temporary.replace(path)
    plt.close(fig)


def run(root, out, external=None, trufor_only=False):
    from core.unet_training import train

    destination = out / "benchmark"
    work = root / "runs" / "docguard_benchmark_v1"
    pages = cohort(root)
    test_hashes = {page["image_sha256"] for page in pages}
    trufor, threshold, factory, use_old = trufor_setup(root, out)
    old_rows = {}
    if use_old and (out / "baseline_pages.csv").is_file():
        old_rows = {
            (r["split"], r["file"]): r for r in read_rows(out / "baseline_pages.csv")
        }
    models = [("trufor", trufor, threshold, factory, old_rows)]
    protocol = {
        "phase2_commit": PHASE2,
        "samples_per_split": SAMPLES_PER_SPLIT,
        "conditions": CONDITIONS,
        "jpeg_subsampling": JPEG_SUBSAMPLING,
        "jpeg_library": features.version_codec("jpg"),
        "pillow": importlib.metadata.version("Pillow"),
        "trufor": {**trufor, "threshold": threshold},
        "bootstrap": {
            "unit": "SHA-256 of original test image",
            "seed": 0,
            "resamples": RESAMPLES,
        },
    }
    if not trufor_only:
        if external:
            checkpoint = Path(external).resolve()
            metadata_path = checkpoint.with_suffix(".json")
            manifest = checkpoint.with_name("training_manifest.csv")
            log_path = checkpoint.with_name("training_log.csv")
        else:
            checkpoint, metadata_path, manifest, log_path = train(
                root, work, test_hashes
            )
        unet = checkpoint_info(checkpoint, metadata_path, manifest, test_hashes)
        unet["segmentation_models_pytorch"] = importlib.metadata.version(
            "segmentation-models-pytorch"
        )
        protocol["unet"] = unet
        models.append(
            ("unet", unet, unet["threshold"], lambda: unet_factory(checkpoint), {})
        )

    results = []
    smoke_pages = []
    for split in SPLITS:
        smoke_pages.extend([page for page in pages if page["split"] == split][:10])
    for model, provenance, frozen, model_factory, baseline in models:
        cache = (
            work
            / model
            / spec_key(
                [
                    provenance,
                    CONDITIONS,
                    protocol["pillow"],
                    protocol["jpeg_library"],
                    JPEG_SUBSAMPLING,
                ]
            )
        )
        sample = evaluate(
            root, cache, smoke_pages, model, frozen, model_factory, baseline
        )
        replay = evaluate(
            root,
            cache,
            smoke_pages,
            model,
            frozen,
            model_factory,
            baseline,
            cache_only=True,
        )
        if not all(
            a == b and np.array_equal(x, y)
            for (a, x), (b, y) in zip(sample, replay, strict=True)
        ):
            raise ValueError(f"Smoke run cache replay mismatch for {model}")
        print(f"{model}: smoke test and cache replay passed on 20 pages.", flush=True)
        results.extend(
            evaluate(root, cache, pages, model, frozen, model_factory, baseline)
        )

    if trufor_only:
        print("TruFor predictions are ready for the matched benchmark.", flush=True)
        return

    rows = [entry for entry, _ in results]
    summary = summarize(results)
    matches = defaultdict(set)
    for row in rows:
        key = (row["split"], row["key"], row["condition"])
        matches[key].add((row["input_sha256"], row["mask_sha256"]))
    expected_pairs = len(pages) * len(CONDITIONS)
    if (
        len(rows) != expected_pairs * len(MODELS)
        or len(matches) != expected_pairs
        or len(summary) != len(SPLITS) * len(MODELS) * len(CONDITIONS)
        or any(len(pair) != 1 for pair in matches.values())
        or any(row["n"] != SAMPLES_PER_SPLIT for row in summary)
    ):
        raise ValueError("Incomplete or mismatched benchmark")
    paired = paired_changes(rows)
    protocol["test_manifest_sha256"] = spec_key(
        [[p[k] for k in ("split", "key", "image_sha256", "mask_sha256")] for p in pages]
    )
    write_csv(destination / "pages.csv", rows)
    write_csv(destination / "summary.csv", summary)
    write_csv(destination / "paired_changes.csv", paired)
    write_csv(destination / "training_manifest.csv", read_rows(manifest))
    if log_path.is_file():
        write_csv(destination / "training_log.csv", read_rows(log_path))
    draw_curves(destination / "jpeg_robustness.png", summary)
    write_json(destination / "protocol.json", protocol)
    print(
        f"Matched benchmark complete: {len(rows)} scores, {len(summary)} groups in {destination}",
        flush=True,
    )
