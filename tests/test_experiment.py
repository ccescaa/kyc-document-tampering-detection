import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, jaccard_score

from docguard import collect
from core.experiment_metrics import histogram, score
from core.sampling import stratified_ids


class ExperimentTests(unittest.TestCase):
    def test_metrics_match_independent_implementation_with_ties(self):
        heat = np.array([[0, 0.5, 0.125], [1, 0.5, 0.5]], dtype=np.float16)
        truth = np.array([[0, 1, 1], [1, 0, 0]], dtype=bool)
        result = score(histogram(heat, truth), 0.5)
        labels = truth.ravel()
        predictions = heat.ravel().astype(np.float32)
        self.assertAlmostEqual(
            result["AP"], average_precision_score(labels, predictions)
        )
        self.assertAlmostEqual(result["F1"], f1_score(labels, predictions >= 0.5))
        self.assertAlmostEqual(result["IoU"], jaccard_score(labels, predictions >= 0.5))

    def test_stratification_returns_exact_requested_count(self):
        types = ["CM", "SP", "GE"] * 8
        ids = stratified_ids(types, len(types), 5, 0)
        self.assertEqual(len(set(ids)), 5)
        self.assertEqual(ids, stratified_ids(types, len(types), 5, 0))

    def test_local_budget_and_fusion_on_small_and_tall_receipts(self):
        from experiments.receipts import fuse, grid_windows, text_windows

        class Ones:
            def predict(self, tile):
                assert tile.shape == (512, 512, 3)
                return (np.ones((512, 512), dtype=np.float16),)

        for height, width in [(10, 20), (512, 512), (2000, 380)]:
            page = np.zeros((height, width, 3), dtype=np.uint8)
            grid = grid_windows(height, width)
            for boxes in [None, [[[10, 10], [15, 10], [15, 20], [10, 20]]]]:

                def detect(image, **kwargs):
                    return boxes, None

                windows = text_windows(page, detect, grid)
                self.assertEqual(len(set(windows)), len(grid))
                self.assertLessEqual(len(windows), 4)
                whole = np.zeros((height, width), dtype=np.float16)
                heat, inspected = fuse(Ones(), page, whole, windows)
                self.assertTrue((heat[inspected] == 0.5).all())
                self.assertTrue((heat[~inspected] == 0).all())

    def test_calibration_split_excludes_previous_hashes_and_duplicate_pages(self):
        from experiments.calibration import select_pages

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train").mkdir()
            (root / "test").mkdir()
            names = [f"{i}.jpg" for i in range(121)] + ["dev.jpg", "duplicate.jpg"]
            for name in names:
                (root / "train" / name).write_bytes(name.encode())
            (root / "test" / "previous.jpg").write_bytes(b"0.jpg")
            (root / "train" / "duplicate.jpg").write_bytes(b"1.jpg")
            pages, eligible = select_pages(root, names, ["dev.jpg"], ["previous.jpg"])
            self.assertEqual(eligible, 120)
            self.assertEqual(len({p["sha256"] for p in pages}), 120)
            self.assertFalse({"dev.jpg", "0.jpg"} & {p["file"] for p in pages})
            self.assertEqual(
                pages, select_pages(root, names[::-1], ["dev.jpg"], ["previous.jpg"])[0]
            )

    def test_calibrated_decision_requires_positive_f1_interval_and_ap(self):
        from experiments.calibration import decide

        def decision(f1s, ap):
            rows = []
            for i, f1 in enumerate(f1s):
                for method in ("whole", "grid", "ocr"):
                    rows.append(
                        dict(
                            file=str(i),
                            policy="calibrated",
                            method=method,
                            F1=f1 if method == "ocr" else 0.5,
                            AP=ap if method == "ocr" else 0.5,
                            IoU=0.5,
                        )
                    )
            return decide(rows)["decision"]

        self.assertIn("Adopt", decision([0.6] * 8, 0.6))
        self.assertIn("unconfirmed", decision([0.4, 0.7], 0.6))
        self.assertIn("unconfirmed", decision([0.6] * 8, 0.4))
        self.assertIn("fusion", decision([0.4] * 8, 0.6))

    def test_incomplete_run_names_every_missing_prediction(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "results.csv").write_text(
                "file,seconds\na.jpg,1\n", encoding="utf-8"
            )
            rows = [{"file": "a.jpg"}, {"file": "b.jpg"}]
            with self.assertRaisesRegex(ValueError, r"a.jpg.*b.jpg"):
                list(collect(run, rows, run))



    def test_benchmark_reuses_exact_jpeg_inputs_on_resume(self):
        from unittest.mock import Mock

        from PIL import Image

        from experiments.benchmark import CONDITIONS, evaluate
        from core.unet_training import file_hash

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "image.jpg"
            mask = root / "mask.png"
            pixels = np.random.default_rng(1).integers(0, 256, (512, 512, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(image)
            truth = np.zeros((512, 512), dtype=np.uint8)
            truth[40:60, 150:180] = 255
            Image.fromarray(truth).save(mask)
            page = {
                "split": "TestingSet",
                "key": 1,
                "file": image.name,
                "type": "SP",
                "image": image,
                "mask": mask,
                "image_sha256": file_hash(image),
                "mask_sha256": file_hash(mask),
            }

            def infer(rgb):
                return rgb[:, :, 0].astype(np.float32) / 255

            factory = Mock(return_value=infer)
            cache = root / "cache"
            first = evaluate(root, cache, [page], "trufor", .5, factory, {})
            replay = evaluate(root, cache, [page], "trufor", .5, factory, {}, cache_only=True)
            second = evaluate(root, root / "unet", [page], "unet", .25, factory, {})
            self.assertEqual([r["condition"] for r, _ in first], list(CONDITIONS))
            self.assertEqual(len({r["input_sha256"] for r, _ in first}), 3)
            for (r1, h1), (r2, h2), (r3, _) in zip(first, replay, second, strict=True):
                self.assertEqual(r1, r2)
                np.testing.assert_array_equal(h1, h2)
                self.assertEqual(r1["input_sha256"], r3["input_sha256"])
                self.assertEqual(r1["AP"], r3["AP"])
            self.assertEqual(factory.call_count, 2)

    def test_cluster_bootstrap_samples_duplicate_originals_together(self):
        from experiments.benchmark import cluster_ci

        # The two rows from one image stay together. A mixed draw averages all three rows.
        values = np.array([[0.0], [2.0], [7.0]])
        interval = cluster_ci(values, ["a", "a", "b"])
        np.testing.assert_allclose(interval[:, 0], [1.0, 7.0])

    def test_training_manifest_hashes_exclude_test_and_validation_repeats(self):
        import hashlib
        import random
        from contextlib import nullcontext
        from unittest.mock import Mock, patch

        from core.unet_training import choose_splits

        pool = random.Random(42).sample(range(120000), 20000)
        permutation = np.random.RandomState(42).choice(len(pool), len(pool), replace=False)
        held_out = set(permutation[:2000])
        train = next(key for i, key in enumerate(pool) if i not in held_out)
        val_0, val_1, val_2 = (pool[i] for i in permutation[:3])
        test_image = b"\xff\xd8test"
        shared_image = b"\xff\xd8shared"
        special = {val_0: test_image, val_1: shared_image, val_2: shared_image, train: shared_image}

        def get_value(key):
            if key == b"num-samples":
                return b"120000"
            if key.startswith(b"image-"):
                index = int(key[6:])
                return special.get(index, b"\xff\xd8" + str(index).encode())
            return b"mask"

        database = Mock()
        database.begin.return_value = nullcontext(Mock(get=get_value))
        test_hash = hashlib.sha256(test_image).hexdigest()
        with patch("core.unet_training.open_training", return_value=nullcontext(database)):
            rows = choose_splits(Path("unused"), {test_hash}, train_count=2, val_count=2)
        self.assertEqual([row["split"] for row in rows], ["val", "val", "train", "train"])
        self.assertEqual(len({row["sha256"] for row in rows}), 4)
        self.assertNotIn(test_hash, [row["sha256"] for row in rows])
        self.assertIn(val_1, [row["key"] for row in rows])
        self.assertNotIn(val_2, [row["key"] for row in rows])
        self.assertNotIn(train, [row["key"] for row in rows])



if __name__ == "__main__":
    unittest.main()
