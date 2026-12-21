# DocGuard experiment log

**14 December 2026 · Beijing time.** Local logs supply the timings, cache counts and interruption history. The [evidence audit](../RESULTS.md#6-what-the-audit-established) distinguishes these observations from checks reproducible from published tables.

## Formal run `formal01`

| Time | Recorded event |
|---|---|
| 13:34:56 | Training began at milestone L13 with the data seal from checkpoint 3. Both protocols trained independently because the original Kaggle weights were unavailable. |
| 13:59:46–15:05 | V1 peaked at epoch 12 (validation pooled F1 0.605112 at 0.65). Both detectors completed the degradation grid and four test sources. Aggregation resumed after device sleep. |
| 15:05–16:02 | A cache check identified repeated receipt draws. Milestone L14 added 1-based `occurrence` to pairing. The local `scoring_source` event records the change. All 20 tests at this stage passed. |
| 16:52:33 | V1 passed [table and pairing checks](../../results/full_evaluation/v1_reproduction/formal01/verified.json). V2 started. |
| 17:26:46–17:33:25 | V2 U-Net peaked at epoch 12 (0.610239 at 0.80). TruFor scored 0.104437 at 0.20 on the same 1,000 validation images. |
| 17:40:44–17:48:14 | A low-battery pause interrupted inference. Processing resumed without retraining. |
| 17:59:29–18:16:00 | V2 completed inference and controls, then verified caches for 480 full-page receipts. TruFor reused 20,887 predictions. U-Net computed 19,736 and reused 1,151. Both protocols used the same scoring code. |
| 18:28:12 | All six stages completed in 4 h 53 min 16 s including pauses. The final suite recorded 21 passing tests. |

**Repeated draws.** Eight-pixel edge alignment produced 1,887 draws at 1,885 locations. On `X51006619567.jpg`, the positive crop at (376, 1024) and clean crop at (0, 1024) each occurred twice in (x, y) coordinates. Both draws retained their original masks, predictions and receipt cluster. No resampling or threshold changes occurred.

**Completion checks.** Each protocol retained two recovery points and passed SHA-256 checks on final weights and training histories. Checks covered 15 CSVs and 41,774 prediction records per protocol (20,000 robustness and 21,774 generalization). Corresponding records matched on image, input, mask, cluster and edited pixel count.

### formal01 results index

[Comparison by condition](../../results/full_evaluation/comparison/formal01/head_to_head.csv) · [Full statistics for both protocols](../../results/full_evaluation/comparison/formal01/protocols.csv) · [Cross-check](../../results/full_evaluation/comparison/formal01/crosscheck.json) · [V2 figures](../../results/full_evaluation/v2_deduplicated/formal01/figures/) · [Paired intervals](../../results/full_evaluation/v2_deduplicated/formal01/paired_ci.csv)

The table uses frozen V2 thresholds. The first two score columns pool all pixels. The final column gives the paired mean difference in per-image F1 (U-Net minus TruFor), with 95% intervals from 5,000 cluster resamples in brackets.

| Source | Samples | U-Net pooled F1 | TruFor pooled F1 | Mean per-image F1 difference and interval |
|---|---:|---:|---:|---:|
| TestingSet | 4,000 | 0.6656 | 0.0914 | +0.2038 [0.1922, 0.2157] |
| FCD | 2,000 | 0.5060 | 0.2636 | +0.2004 [0.1837, 0.2169] |
| SCD | 3,000 | 0.5096 | 0.1117 | +0.0449 [0.0335, 0.0570] |
| T-SROIE edited crops | 1,236 | 0.1565 | 0.5470 | −0.5357 [−0.5576, −0.5139] |

- **Reproduction limits.** The original notebook reported pooled F1 of 0.698 on original images. On 1,000 originals sampled by the same rules, V1 scored 0.6768 at 0.50 and 0.6783 at the locally selected validation threshold of 0.65. The missing original weights and manifest preclude identifying the cause. Training data, validation samples, final models and thresholds all differed between V1 and V2, so the score difference cannot be attributed solely to deduplication.
- **Degradation and edit size.** On the fixed grid of 1,000 original images, V2 U-Net pooled F1 was 0.6651. It fell to 0.1474 at JPEG Q75, 0.0921 at Q50 and 0.0866 under Gaussian blur with σ=2. The corresponding TruFor scores were 0.0987, 0.0662, 0.0555 and 0.0103. At Q50 the ranking reversed for mean per-image F1, with U-Net at 0.0577 and TruFor at 0.0817. On the full TestingSet, U-Net pooled F1 was 0.3305 for edits covering less than 0.5% of the image and 0.7761 for edits covering more than 2%.
- **Receipt false alarms.** The [651 unedited crops](../../results/full_evaluation/v2_deduplicated/formal01/false_alarms.csv) came from 329 tampered receipts. Mean false-positive pixel fractions were 14.105% for TruFor and 0.041% for U-Net. These crops cannot estimate the page-level false alarm rate on genuine, unaltered receipts.
- **Full-page OCR.** On [360 test receipts](../../results/full_evaluation/v2_deduplicated/formal01/ocr.csv), calibrated mean F1 for whole-page, grid-window and OCR-window inference was 0.5305, 0.5560 and 0.5713, respectively. The historical cache recorded mean runtimes of 4.38, 4.81 and 5.42 seconds. Corresponding scores on 120 holdout receipts were 0.5034, 0.5216 and 0.5344. The validation interval for OCR minus grid included zero. At the original threshold, OCR scored 0.4322 on the test set, below whole-page inference at 0.4576.

## Version and run history

| Date and time (Beijing time) | Entry | Outcome |
|---|---|---|
| 29–30 November | Historical baseline and calibration | The [original log](../../results/experiment/LOG.md) covers 500 TestingSet images, 500 FCD images, 360 test receipts and 120 receipts for calibration validation. |
| 5 December | L06 | The historical JPEG comparison used 6,000 training images, 600 validation images, 8 epochs and three conditions. It remains a pilot experiment. |
| 12 December | f18365cb | The original [notebook](../../notebooks/03_doctamper_training_and_degradation.ipynb) used 17,675 training images, 12 epochs and ten conditions. It recorded a threshold of 0.55 at peak validation performance and used 0.50 for final testing. |
| 14 December 13:10–13:22 | Chunked downloads | The 3 ZIP archives totaled 6,401,832,729 bytes. Downloads retried automatically after a network interruption. CRC and database size checks completed. |
| 13:22–13:25 | data01 | The [data audit](../DATA_AUDIT.md) covered four sources and receipt crops. The review rechecked the data seal against the recorded source version. |
| 13:25:09–13:25:18 | review01 / V2, attempt 1 | Injected a failure at batch 2 of epoch 1. Expected exit code 75. |
| 13:25:19–13:25:43 | review01 / V2, attempt 2 | Resumed and completed batches 3 through 8. Model tensor hashes and every metric matched the uninterrupted control for both epochs. Simulated another interruption after writing the 17th TruFor cache entry. |
| 13:25:45–13:28:10 | review01 / V2, attempt 3 | Reused predictions for 16 validation images and 1 degradation test image. Computed the remaining 199 TruFor degradation predictions and generated all smoke outputs. |
| 13:28:24–13:30:24 | review01 / V1 | Trained a separate V1 smoke model. Reused the same 244 TruFor test inputs. V2 U-Net weights were excluded. |
| From 13:30:27 | review01 / both protocols | Used `--replay` with read-only prediction caches to recompute scores table by table and independently check sample counts and model pairing. See the [review checklist](REVIEW_CHECKLIST.md). |

Local attempt logs under `ROOT/runs/full_evaluation/logs/<run-id>/` record commands, environment, timings and failures in `events.jsonl` and `history.md`. The initial 11-row deduplication fixture expected five exclusions instead of six. After correction, all 19 tests at that stage passed.

## Interpreting the smoke runs

V1 and V2 each used the first 128 training rows and first 16 validation rows from their respective manifests. Each ran for two epochs of 4 batches each. Degradation tests used the same first 20 grid keys. Cross-domain tests used those 20 original images, 6 FCD images, 6 SCD images, 6 positive receipt crops and 6 negative receipt crops. The full-page OCR check also used 4 test pages and 4 calibration validation pages.

The 12 clean predictions per protocol contributed only to false-alarm analysis. Smoke scores are unsuitable for formal threshold selection.

| Smoke metric | V1 | V2 |
|---|---:|---:|
| Epoch 2 validation pooled F1 | 0.09318 | 0.07591 |
| Selected U-Net smoke threshold | 0.95 | 0.95 |
| Primary TruFor smoke threshold | 0.146118 | 0.30 |
| Degradation records | 400 | 400 |
| Cross-domain records | 88 | 88 |

Peak GPU memory allocated by PyTorch during smoke training was about 2,159 MiB. In the V2 degradation test, mean forward-pass times were 99.7 ms per image for TruFor and 25.0 ms per image for U-Net. Including disk writes and model loading, the stages took 29.2 seconds and 13.3 seconds, respectively. The 44 OCR controls and source feature calculations took about 7.3 seconds, excluding initial library loading. Importing some statistical dependencies for the first time added about a minute.

## Statistical interpretation and reproduction limits

- `fixed` denotes each model’s primary threshold frozen during validation. V1 retains the historical TruFor threshold. V1 also reports U-Net at 0.50, and V2 also reports TruFor at its historical threshold. The notebook uses a strict greater-than comparison, while historical TruFor scoring uses greater than or equal to. AP uses the repository’s saved float16 score histograms. Formal F1, IoU, precision and recall use threshold counts saved before quantization.
- `oracle` is a diagnostic upper bound over 23 candidate thresholds and the corresponding fixed operating points. The mean of per-image optima and the optimum at a single global threshold are reported separately. Neither determines the formal threshold. A positive `absolute_drop` indicates a decline from the original. In `paired_ci`, `change` is degraded minus original, so a negative value indicates a decline.
- `paired_ci.csv` uses 5,000 bootstrap resamples clustered by original image or receipt. Intervals apply to paired differences in per-image means and do not describe uncertainty in pooled metrics. Source classification uses three-fold cross-validation grouped by image hash across TestingSet, FCD and SCD. The all-text control uses only OCR detection boxes.

Windows data loading and random sequences may differ from Kaggle. The [reproduction guide](../REPRODUCE.md) lists external inputs and recovery requirements.
