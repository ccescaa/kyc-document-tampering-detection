import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from experiments.benchmark import cluster_ci
from full_eval.analysis import estimates, occurrences
from full_eval.cli import arguments
from full_eval.common import freeze, table
from full_eval.crosscheck import paired
from full_eval.data import area_bin, audit, deduplicate, positions, require_clean
from full_eval.inference import CONDITIONS, Predictor, degrade, verify_grid
from full_eval.metrics import CUTS, HISTORICAL, best, bootstrap, counts
from full_eval.training import checkpoint, peer_inputs, recover


class TestFormalComparison(unittest.TestCase):
    def test_recompute_mean_and_reject_modified_contrast(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            models = {"unet": 0.8, "trufor": 0.2}
            freeze(out / "frozen.json", {m: dict(fixed=t) for m, t in models.items()})
            pages, summary, contrasts = [], [], []
            for i in range(14):
                group = dict(task="robustness", split="test", condition=str(i))
                for model, score in models.items():
                    pages.append(dict(
                        **group, model=model, threshold=score, F1=score, key="3",
                        occurrence=1, image_sha256="a", input_sha256="b",
                        mask_sha256="c", cluster="a", tamper_px=2,
                    ))
                    summary.append(dict(
                        **group, model=model, policy="fixed", group="all",
                        n=1, mean_F1=score, pooled_F1=score,
                    ))
                contrasts.append(dict(
                    **group, contrast="unet_minus_trufor", metric="mean_F1", n=1,
                    clusters=1, resamples=5000, delta=0.6, ci95_low=0.6, ci95_high=0.6,
                ))
            table(out / "pages.csv", pages)
            table(out / "clean_crops.csv", [], fields=list(pages[0]))
            table(out / "summary.csv", summary)
            table(out / "paired_ci.csv", contrasts)
            self.assertEqual(len(paired(out, "v1")[0]), 28)
            contrasts[0]["delta"] = 0.7
            table(out / "paired_ci.csv", contrasts)
            with self.assertRaises(ValueError):
                paired(out, "v1")


class TestInput(unittest.TestCase):
    def test_split_priority_and_same_key_different_database(self):
        def r(s, k, h):
            return {"split": s, "key": k, "image_sha256": h}

        data = [
            r("train", 1, "a"),
            r("train", 2, "b"),
            r("train", 3, "b"),
            r("train", 4, "c"),
            r("val", 5, "a"),
            r("val", 6, "a"),
            r("val", 7, "d"),
            r("test", 1, "c"),
            r("fcd", 1, "d"),
            r("train", 8, "receipt"),
            r("scd", 3, "d"),
        ]
        with self.assertRaises(ValueError):
            require_clean(audit(data))
        kept, excluded = deduplicate(data, ["receipt"])
        self.assertEqual([r["key"] for r in kept], [2, 5, 1, 1, 3])
        self.assertEqual(len(excluded), len(data) - len(kept))
        self.assertEqual({r["key"] for r in excluded}, {1, 3, 4, 6, 7, 8})
        require_clean(audit(kept, ["receipt"]))

    def test_tiling_and_bins(self):
        self.assertEqual(positions(512), [0])
        self.assertEqual(positions(1700), [0, 512, 1024, 1184])
        self.assertEqual(
            [area_bin(n) for n in [1310, 1311, 5243]], ["<0.5%", "0.5-2%", ">2%"]
        )

    def test_degradation_parity(self):
        img = np.random.default_rng(7).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        orig = img.copy()
        self.assertEqual(len(verify_grid(img)), 5)
        for cond in CONDITIONS:
            out = degrade(img, cond)
            self.assertEqual(out.shape, img.shape)
            self.assertTrue(np.array_equal(img, orig))
        for q in [95, 90, 80, 75, 50]:
            ok, buf = cv2.imencode(
                ".jpg", orig[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q]
            )
            self.assertTrue(ok)
            self.assertTrue(
                np.array_equal(
                    degrade(img, f"jpeg{q}"), cv2.imdecode(buf, 1)[:, :, ::-1]
                )
            )
        with self.assertRaises(ValueError):
            degrade(img, "jpeg0")

    def test_protocol_lock(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "spec.json"
            freeze(p, {"a": 1})
            freeze(p, {"a": 1})
            with self.assertRaises(ValueError):
                freeze(p, {"a": 2})
            with self.assertRaises(ValueError):
                peer_inputs_missing(Path(d))

    def test_review_gate(self):
        import contextlib
        import io

        with contextlib.redirect_stderr(io.StringIO()):
            for argv in [
                ["full"],
                ["train", "--run-id", "formal01"],
                ["full", "--approve-full"],
                ["smoke", "--approve-full"],
                ["smoke", "--run-id", "trial"],
            ]:
                with self.assertRaises(SystemExit):
                    arguments(argv)
        self.assertEqual(
            arguments(["full", "--run-id", "formal01", "--approve-full"]).protocol,
            "both",
        )
        self.assertEqual(arguments(["smoke"]).protocol, "v2")


def peer_inputs_missing(d):
    (d / "manifest.csv").write_text("split,key\ntrain,2\n")
    peer_inputs(d / "missing", d)


class TestScoring(unittest.TestCase):
    def test_repeated_receipt_draws_remain_paired_and_clustered(self):
        r = dict(
            task="generalization",
            split="sroie",
            condition="original",
            key="same-coordinates",
            cluster="receipt",
            input_sha256="i",
            mask_sha256="m",
            F1=0.2,
            AP=0.4,
            IoU=0.1,
        )
        items = [
            dict(row, occurrence=n, model=m)
            for row, n in occurrences([r, r])
            for m in ("trufor", "unet")
        ]
        self.assertEqual([i["occurrence"] for i in items], [1, 1, 2, 2])
        result = estimates(items, 10)
        self.assertTrue(all(a["n"] == 2 and a["clusters"] == 1 for a in result))
        with self.assertRaises(ValueError):
            estimates(items + items[:1], 10)
        with self.assertRaises(ValueError):
            list(occurrences([dict(r, split="test")] * 2))

    def test_strict_thresholds_pre_quantization(self):
        x = np.array([[0.0, 0.5, 0.50001, 0.55, 0.145, HISTORICAL, 1]], np.float32)
        y = x > 0.4
        c = counts(x, y)
        for j, t in enumerate(CUTS):
            a = (x.astype(float) > t) if t != HISTORICAL else (x >= t)
            np.testing.assert_array_equal(c[:, j], [(y & a).sum(), (~y & a).sum()])
        self.assertEqual(best(c, y.sum())["F1"], 1.0)

    def test_group_bootstrap(self):
        diff = np.array([[0.1, 0.2], [0.3, 0.4], [-0.6, -0.2], [0.5, 0.4]])
        ids = ["a", "a", "b", "c"]
        np.testing.assert_allclose(bootstrap(diff, ids, 5000), cluster_ci(diff, ids))

    def test_reject_unpaired_or_missing(self):
        a = dict(
            task="robustness",
            split="test",
            condition="original",
            key=12,
            model="trufor",
            cluster="p",
            input_sha256="aa",
            mask_sha256="i",
        )
        for group in [[a], [a, a], [a, dict(a, model="unet", input_sha256="bb")]]:
            with self.assertRaises(ValueError):
                estimates(group, 10)

    def test_cache_reuse_integrity_and_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = SimpleNamespace(
                cache=Path(d),
                log=SimpleNamespace(event=lambda *a, **k: None),
                interrupt=None,
            )
            image = np.zeros((10, 10, 3), np.uint8)
            truth = np.zeros((10, 10), bool)
            truth[:2] = True
            r = {"image_sha256": "i", "mask_sha256": "m"}
            spec = {"preprocessing": "rgb", "weights": "1"}
            p = Predictor(ctx, "m", spec, lambda: None, True)
            from full_eval.common import key
            from full_eval.data import sha
            from full_eval.inference import write_npz

            token = key(
                [sha(image.tobytes()), sha(truth.tobytes()), "i", "m", "original"]
            )
            out = p.base / token[:2] / (token + ".npz")
            heat = truth.astype(np.float16)
            write_npz(
                out,
                identifier=token,
                heat=heat,
                counts=counts(heat, truth),
                elapsed=0.2,
            )
            p.get(r, "original", image, truth)
            self.assertEqual(p.hits, 1)
            self.assertNotEqual(
                Predictor(ctx, "m", {**spec, "weights": "2"}, None, True).base, p.base
            )
            with self.assertRaises(ValueError):
                p.get(r, "original", image + 1, truth)
            out.write_bytes(b"partial")
            with self.assertRaises(ValueError):
                p.get(r, "original", image, truth)

    def test_checkpoint_fallback_and_config(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            log = SimpleNamespace(event=lambda *a, **k: None)
            for i in range(3):
                checkpoint(
                    folder,
                    dict(
                        model=torch.tensor([i]),
                        step=i,
                        batch=i,
                        epoch=0,
                        best=None,
                        spec="one",
                    ),
                )
            paths = sorted(folder.glob("step-*.pth"))
            self.assertEqual(len(paths), 2)
            paths[-1].write_bytes(b"partial")
            self.assertEqual(recover(folder, "one", log)["step"], 1)
            with self.assertRaises(ValueError):
                recover(folder, "two", log)
