"""Count positives at original score precision. AP uses the project's float16 histograms."""

import numpy as np

from core.experiment_metrics import BINS, curves, histogram
from core.unet_training import THRESHOLDS

HISTORICAL = 0.1461181640625
GRID = np.array(THRESHOLDS, dtype=np.float64)
CUTS = np.append(GRID, HISTORICAL)


def counts(heat, truth):
    # The notebook uses strict >, including for 0.5. Historical TruFor used >=.
    result = []
    for selected in (heat[truth], heat[~truth]):
        bins = np.searchsorted(GRID, selected, side="left")
        numbers = np.bincount(bins, minlength=len(GRID) + 1)[1:][::-1].cumsum()[::-1]
        result.append(np.append(numbers, np.count_nonzero(selected >= HISTORICAL)))
    return np.array(result, dtype=np.int64)


def rates(c, pos):
    tp, fp = c
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(pos), 1)
    return (
        2 * tp / np.maximum(tp + fp + pos, 1),
        tp / np.maximum(pos + fp, 1),
        precision,
        recall,
    )


def best(c, pos):
    f1, iou, _, _ = rates(c, pos)
    idx = int(np.argmax(f1[: len(GRID)]))
    return dict(threshold=float(GRID[idx]), F1=float(f1[idx]), IoU=float(iou[idx]))


def score_counts(c, pos, threshold):
    idx = list(CUTS).index(threshold)
    return {
        name: float(values[idx])
        for name, values in zip(
            ("F1", "IoU", "precision", "recall"), rates(c, pos), strict=True
        )
    }


class Summary:
    def __init__(self):
        self.hist = np.zeros((2, BINS), np.int64)
        self.counts = np.zeros((2, len(CUTS)), np.int64)
        self.n = 0
        self.totals = np.zeros(4)

    def add(self, h, c, metrics):
        self.hist += h
        self.counts += c
        self.n += 1
        self.totals += np.array([metrics[x] for x in ("F1", "IoU", "AP", "oracle_F1")])

    def compute(self, threshold):
        pos = self.hist[0].sum()
        fixed = score_counts(self.counts, pos, threshold)
        oracle = best(self.counts, pos)
        return dict(
            n=self.n,
            threshold=threshold,
            **{"pooled_" + k: v for k, v in fixed.items()},
            pooled_AP=float(curves(self.hist)[0]),
            mean_F1=self.totals[0] / self.n,
            mean_IoU=self.totals[1] / self.n,
            mean_AP=self.totals[2] / self.n,
            oracle_mean_F1=self.totals[3] / self.n,
            oracle_pooled_F1=max(oracle["F1"], fixed["F1"]),
            oracle_gap=max(0.0, oracle["F1"] - fixed["F1"]),
        )


def page_metrics(heat, mask, c, threshold):
    h = histogram(heat, mask)
    fixed = score_counts(c, mask.sum(), threshold)
    return h, dict(
        **fixed,
        AP=float(curves(h)[0]),
        oracle_F1=max(best(c, mask.sum())["F1"], fixed["F1"]),
    )


def bootstrap(deltas, clusters, n=5000):
    """Limit peak memory independently of cohort size and number of resamples."""
    _, indices, sizes = np.unique(clusters, return_inverse=True, return_counts=True)
    data = np.asarray(deltas, dtype=np.float64).reshape(len(indices), -1)
    sums = np.zeros((len(sizes), data.shape[1]))
    np.add.at(sums, indices, data)
    rng = np.random.default_rng(0)
    samples = []
    for start in range(0, n, 64):
        draw = rng.integers(len(sizes), size=(min(n - start, 64), len(sizes)))
        samples.append(sums[draw].sum(1) / sizes[draw].sum(1)[:, None])
    return np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
