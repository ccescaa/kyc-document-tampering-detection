# DocGuard · Checkpoint 3 review checklist

**Historical checkpoint.** At 13:31 on 14 December 2026, the last recorded state of `review01` was `awaiting_review`. Work up to that point covered data preparation, auditing, unit tests and smoke runs for both protocols. The separate formal run `formal01` received approval at 13:34. See the [experiment log](EXPERIMENT_LOG.md). Smoke thresholds, weights and caches do not count as formal results.

## Three decisions to review first

1. **Use V2 for the primary results.** V1 reconstructs our teammate’s code. The original training set and TestingSet shared 157 image hashes. V2 keeps the same test inputs and reduces the training set to 16,883 images and the validation pool to 1,966. Validation uses the first 1,000 images. See the [data audit](../DATA_AUDIT.md).
2. **Report the threshold policies separately.** The [V1 configuration](../../configs/reproduction.yaml) keeps the historical TruFor threshold and reports U-Net at both its validation-selected threshold and 0.50. The [V2 configuration](../../configs/deduplicated.yaml) selects a threshold for each model on the same validation samples and records the historical TruFor threshold for comparison. Thresholds remain fixed during testing.
3. **Train locally if our teammate’s files are unavailable.** If the 5 Kaggle files arrive before launch, place them in `D:/DocGuard_data/peer_phase2/` or specify their location with `--peer-dir`. The program checks manifest row order, `split_keys`, `grid_keys`, the 12-epoch log, model architecture and validation scores. Only V1 can load our teammate’s weights. A validation mismatch stops the run and logs the reason. At review time the directory was absent, so both protocols defaulted to 12 epochs of local training each.

## Acceptance checks

| Check | Result |
|---|---|
| Original work | The historical baseline is archived. The historical `results/experiment` directory is unchanged. Mainline commit `f18365cb` is an ancestor of this branch. |
| Automated tests | All 19 passed, covering threshold boundaries, stratified sampling, deduplication, corrupt caches, paired scoring, bootstrapping, checkpoint fallback and formal launch safeguards. |
| Sample consistency | The test manifests match row for row. The reconstructed grid shares 17 images with the earlier 500-image test manifest. Input and mask hashes match across models for every pair. |
| Training recovery | V2 training resumed after batch 2 following a single interruption. In both epochs, weight tensor hashes, loss, learning rate, threshold, F1 and IoU matched uninterrupted training. |
| Inference recovery | A forced interruption followed the first 17 TruFor prediction writes. The resumed run reused all 17. V1 also reused the same TruFor test predictions. |
| Both smoke runs | Each protocol produced 20 × 10 × 2 = 400 degradation records and 44 × 2 = 88 cross-domain records, comprising 476 positive results and 12 clean-crop predictions. |
| Replay and statistics | Each protocol regenerated 14 CSV files with identical hashes. An independent calculation from the per-image tables confirmed each fixed-threshold group mean. Each protocol had 159 group summary rows and 123 paired interval rows. |
| Checkpoints and figures | File hashes were checked for each protocol’s latest two recovery points and best model. Each protocol’s 5 statistical plots and 2 case figures were verified. JPGs containing original images remain local and excluded from Git. |

[Machine-readable checks](https://github.com/ccescaa/kyc-document-tampering-detection/blob/1674e5a87ffb8ab5598ee83f26a22207c21a6d71/results/full_evaluation/smoke/review01/checks.json) · [Run timeline](EXPERIMENT_LOG.md) · [Code history](CHANGELOG.md)

| Smoke run | Results | Paired intervals | Training record | Figures |
|---|---|---|---|---|
| V1 original | [Group summary](https://github.com/ccescaa/kyc-document-tampering-detection/blob/1674e5a87ffb8ab5598ee83f26a22207c21a6d71/results/full_evaluation/smoke/review01/v1/summary.csv) | [CSV](https://github.com/ccescaa/kyc-document-tampering-detection/blob/1674e5a87ffb8ab5598ee83f26a22207c21a6d71/results/full_evaluation/smoke/review01/v1/paired_ci.csv) | [Training](https://github.com/ccescaa/kyc-document-tampering-detection/blob/1674e5a87ffb8ab5598ee83f26a22207c21a6d71/results/full_evaluation/smoke/review01/v1/training.csv) | [Figure directory](https://github.com/ccescaa/kyc-document-tampering-detection/tree/1674e5a87ffb8ab5598ee83f26a22207c21a6d71/results/full_evaluation/smoke/review01/v1/figures) |
| V2 deduplicated | [Group summary](https://github.com/ccescaa/kyc-document-tampering-detection/blob/1674e5a87ffb8ab5598ee83f26a22207c21a6d71/results/full_evaluation/smoke/review01/v2/summary.csv) | [CSV](https://github.com/ccescaa/kyc-document-tampering-detection/blob/1674e5a87ffb8ab5598ee83f26a22207c21a6d71/results/full_evaluation/smoke/review01/v2/paired_ci.csv) | [Recovery check](https://github.com/ccescaa/kyc-document-tampering-detection/blob/1674e5a87ffb8ab5598ee83f26a22207c21a6d71/results/full_evaluation/smoke/review01/v2/training_replay.json) | [Figure directory](https://github.com/ccescaa/kyc-document-tampering-detection/tree/1674e5a87ffb8ab5598ee83f26a22207c21a6d71/results/full_evaluation/smoke/review01/v2/figures) |

## Resource estimates and outstanding checks

- This work used about 16 GiB of additional storage, including 6.4 GB of compressed archives, the extracted databases, and checkpoints and caches for both smoke runs. About 86 GiB remained on drive D.
- Each formal protocol has 20,000 degradation records and 21,774 cross-domain records. Training and validation are counted separately. The original grid images also appear in the cross-domain table. Predictions are reused by input hash, so the 83,548 evaluation records across both protocols need fewer than 83,548 inference passes.
- Average smoke cache sizes suggest that formal inference will require about 22 GiB of additional space. Reserve 35–45 GiB for inference, recovery points, best weights saved across epochs, logs and temporary files. Historical training times per epoch and measured smoke inference and OCR times suggest 3–5 hours for a complete local run. External power, GPU load and disk throughput can affect runtime.
- At review time, full runtime, formal multiprocess data loading, importing our teammate’s weights and checking all 480 historical receipts remained untested. The smoke checks covered only 4 full pages per cohort. The full run will check thresholds on 50 development pages and verify 360 test receipts and 120 independent validation receipts. If data or weights change, preserve the current version and use a new run ID.

To reproduce the experiment in a new environment, follow the [run instructions](../REPRODUCE.md).
