import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, jaccard_score

from docguard import collect
from experiment_metrics import histogram, score
from sampling import stratified_ids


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
        from receipts import fuse, grid_windows, text_windows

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

    def test_incomplete_run_names_every_missing_prediction(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "results.csv").write_text(
                "file,seconds\na.jpg,1\n", encoding="utf-8"
            )
            rows = [{"file": "a.jpg"}, {"file": "b.jpg"}]
            with self.assertRaisesRegex(ValueError, r"a.jpg.*b.jpg"):
                list(collect(run, rows, run))


if __name__ == "__main__":
    unittest.main()
