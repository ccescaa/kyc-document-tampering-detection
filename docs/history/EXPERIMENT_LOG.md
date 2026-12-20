# DocGuard experiment log

> This is a historical operator log. See the [audit findings](../RESULTS.md#6-what-the-audit-established) for the independently checkable results, archive evidence and limits on reconstructing local events.

**2026-12-14.** The earlier entries below preserve the original state at Checkpoint 3. The formal run ID is `formal01`.

## Formal run formal01

13:34:56 — The run started on the user’s instructions, using L13 and the same data seal as CP3. Our teammate’s weights were unavailable, so each protocol trained independently. V1 training finished at 13:59:46. Epoch 12 of 12 achieved the best validation F1 of 0.605112 at the primary threshold of 0.65. Additional scoring used our teammate’s threshold of 0.50. Both models completed inference across the ten degradation conditions at 14:32 and across domains at 15:05. The device briefly went to sleep during V1 aggregation. The same process continued on wake without retraining.

15:05 — A cache-hit check revealed that the 1,887 T-SROIE manifest entries represented 1,885 distinct crop locations. In X51006619567.jpg, (x=376, y=1024) and (x=0, y=1024) each appeared twice, corresponding to a positive and a negative crop, respectively. Rounding the extra window at the edge down to a multiple of 8 can place it over the last window. The original sample stayed unchanged. L14 introduced `occurrence` in the formal tables to distinguish repeated draws at the same location. Inference still reused cached predictions by content, and intervals remained clustered by receipt. Models, thresholds and manifests stayed unchanged. All 20 tests in the expanded regression suite passed. At 16:02 the formal aggregation module loaded the fix. The `scoring_source` event records the exact version and code hash.

16:52:33 — V1 passed [checks on 15 CSV files](../../results/full_evaluation/v1_reproduction/formal01/verified.json) and model pairing checks across 41,774 records. V2 then started.

17:26:46 — V2 completed all 12 epochs. Epoch 12 achieved the best validation F1 of 0.610239 at a U-Net threshold of 0.80. At 17:33:25, the same 1,000 validation images yielded a fixed TruFor threshold of 0.20 and validation F1 of 0.104437. The historical threshold of 0.146118 served as an additional reference. At 17:40:44 the battery reached 14%, temporarily pausing formal01. The last progress entry showed TruFor at 700/1,000 degradation grid images with 7,000 cache hits. Training and validation results for both protocols were already on disk. Power events are recorded in `logs/formal01/power.log`.

17:48:14 — The run resumed automatically when power returned, without restarting training. V2 completed inference for all ten degradation conditions at 17:59:29 and across four sources at 18:12:25. Across both stages, TruFor reused 20,887 predictions. U-Net computed 19,736 new predictions and reused 1,151 cached predictions for identical model and input pairs. The source and all-text controls finished at 18:15:54. At 18:16:00 the run verified historical caches for 480 receipts and began aggregation. Both scoring passes used code with the same SHA-256 hash.

**18:28:12 — E01–E06 finished with status `complete`.** Total elapsed time was 4 hours 53 minutes 16 seconds, including device sleep and the low-battery pause. Checks covered 15 CSV files, 20,000 degradation records and 21,774 cross-domain records per protocol. All 41,774 corresponding records matched across protocols on original image, model input, mask, cluster and tampered pixel count. Each protocol retained its latest two recovery points. SHA-256 checks passed for final weights and training histories. All 21 regression and unit tests passed.

### formal01 results index

[Comparison by condition](../../results/full_evaluation/comparison/formal01/head_to_head.csv) · [Full statistics for both protocols](../../results/full_evaluation/comparison/formal01/protocols.csv) · [Cross-check](../../results/full_evaluation/comparison/formal01/crosscheck.json) · [V2 figures](../../results/full_evaluation/v2_deduplicated/formal01/figures/) · [Paired intervals](../../results/full_evaluation/v2_deduplicated/formal01/paired_ci.csv)

The table uses frozen V2 thresholds. The first two score columns pool all pixels. The final column gives the paired mean difference in per-image F1 (U-Net minus TruFor), with 95% intervals from 5,000 cluster resamples in brackets.

| Source | Samples | U-Net pooled F1 | TruFor pooled F1 | Mean per-image F1 difference and interval |
|---|---:|---:|---:|---:|
| TestingSet | 4,000 | 0.6656 | 0.0914 | +0.2038 [0.1922, 0.2157] |
| FCD | 2,000 | 0.5060 | 0.2636 | +0.2004 [0.1837, 0.2169] |
| SCD | 3,000 | 0.5096 | 0.1117 | +0.0449 [0.0335, 0.0570] |
| T-SROIE edited crops | 1,236 | 0.1565 | 0.5470 | −0.5357 [−0.5576, −0.5139] |

- **Reproduction limits.** Our teammate’s notebook reported pooled F1 of 0.698 on original images. On 1,000 originals sampled by the same rules, V1 scored 0.6768 at 0.50 and 0.6783 at the locally selected validation threshold of 0.65. Without our teammate’s original weights and manifest, we cannot identify the cause of the difference. Training data, validation samples, final models and thresholds all differed between V1 and V2, so the score difference cannot be attributed solely to deduplication.
- **Degradation and edit size.** On the fixed grid of 1,000 original images, V2 U-Net pooled F1 was 0.6651. It fell to 0.1474 at JPEG Q75, 0.0921 at Q50 and 0.0866 under Gaussian blur with σ=2. The corresponding TruFor scores were 0.0987, 0.0662, 0.0555 and 0.0103. At Q50 the ranking reversed for mean per-image F1, with U-Net at 0.0577 and TruFor at 0.0817. On the full TestingSet, U-Net pooled F1 was 0.3305 for edits covering less than 0.5% of the image and 0.7761 for edits covering more than 2%.
- **Receipt false alarms.** The [651 unedited crops](../../results/full_evaluation/v2_deduplicated/formal01/false_alarms.csv) came from 329 tampered receipts. Mean false-positive pixel fractions were 14.105% for TruFor and 0.041% for U-Net. These crops cannot estimate the page-level false alarm rate on genuine, unaltered receipts.
- **Full-page OCR.** On [360 test receipts](../../results/full_evaluation/v2_deduplicated/formal01/ocr.csv), calibrated mean F1 for whole-page, grid-window and OCR-window inference was 0.5305, 0.5560 and 0.5713, respectively. The historical cache recorded mean runtimes of 4.38, 4.81 and 5.42 seconds. Corresponding scores on 120 independent validation receipts were 0.5034, 0.5216 and 0.5344. The validation interval for OCR minus grid included zero. At the original threshold, OCR scored 0.4322 on the test set, below whole-page inference at 0.4576.
- **Simple baselines.** The [source classifier](../../results/full_evaluation/v2_deduplicated/formal01/source_classifier.json) achieved 86.16% balanced accuracy. The sources are distinguishable, but this does not establish whether the detectors used source information. The [all-text baseline](../../results/full_evaluation/v2_deduplicated/formal01/all_text.csv) achieved recall of 0.8985, precision of only 0.0337 and pooled F1 of 0.0649 on TestingSet.

From the repository root, run `.venv\Scripts\python.exe -m full_eval.crosscheck --root D:/DocGuard_data --run-id formal01` to recheck weights, recovery points, image pairing, figures, summary tables and mean per-image differences. Full predictions and training recovery points remain on drive D. Cases containing original images are stored only in each protocol’s local `figures` directory.

## Version and run history

| Date and time (Beijing time) | Entry | Outcome |
|---|---|---|
| 29–30 November | Historical baseline and calibration | The [original log](../../results/experiment/LOG.md) covers 500 TestingSet images, 500 FCD images, 360 test receipts and 120 receipts for calibration validation. |
| 5 December | L06 | The historical JPEG comparison used 6,000 training images, 600 validation images, 8 epochs and three conditions. It remains a pilot experiment. |
| 12 December | f18365cb | Our teammate’s [notebook](../../notebooks/03_doctamper_training_and_degradation.ipynb) used 17,675 training images, 12 epochs and ten conditions. It recorded a threshold of 0.55 at peak validation performance and used 0.50 for final testing. |
| 14 December 13:10–13:22 | Chunked downloads | The 3 ZIP archives totaled 6,401,832,729 bytes. Downloads retried automatically after a network interruption. CRC and database size checks completed. |
| 13:22–13:25 | data01 | The [data audit](../DATA_AUDIT.md) covered four sources and receipt crops. CP2 still had uncommitted files while the CP1 data code ran. The final review rechecked the seal using committed code. |
| 13:25:09–13:25:18 | review01 / V2, attempt 1 | Injected a failure at batch 2 of epoch 1. Expected exit code 75. |
| 13:25:19–13:25:43 | review01 / V2, attempt 2 | Resumed and completed batches 3 through 8. Model tensor hashes and every metric matched the uninterrupted control for both epochs. Simulated another interruption after writing the 17th TruFor cache entry. |
| 13:25:45–13:28:10 | review01 / V2, attempt 3 | Reused predictions for 16 validation images and 1 degradation test image. Computed the remaining 199 TruFor degradation predictions and generated all smoke outputs. |
| 13:28:24–13:30:24 | review01 / V1 | Trained a separate V1 smoke model. Reused the same 244 TruFor test inputs. V2 U-Net weights were excluded. |
| From 13:30:27 | review01 / both protocols | Used `--replay` with read-only prediction caches to recompute scores table by table and independently check sample counts and model pairing. See the [review checklist](REVIEW_CHECKLIST.md). |

Each launch appends to `D:/DocGuard_data/runs/full_evaluation/logs/<run-id>/events.jsonl` and `history.md`. Launches sharing a run ID each receive a unique attempt ID. The JSONL records exact times, environment, commands, Git state, failure causes and performance measurements. Each verified protocol also produces a Markdown run summary. The initial hand-built 11-row deduplication test incorrectly expected 5 exclusions. The correct count was 6. The revised test checks that row counts balance and asserts specific IDs. All 19 unit and regression tests passed.

## Interpreting the smoke runs

V1 and V2 each used the first 128 training rows and first 16 validation rows from their respective manifests. Each ran for two epochs of 4 batches each. Degradation tests used the same first 20 grid keys. Cross-domain tests used those 20 original images, 6 FCD images, 6 SCD images, 6 positive receipt crops and 6 negative receipt crops. The full-page OCR check also used 4 test pages and 4 calibration validation pages.

Each protocol produced 400 degradation records and 88 cross-domain records. The 12 clean-crop predictions contributed only to the false alarm table. Each smoke run trained for just 8 batches, leaving few samples per stratum. Smoke scores and intervals are unsuitable for publication or formal threshold selection.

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
- Formal training reuses the existing local ResNet34 U-Net implementation and verified ImageNet encoder. It uses a fixed sample order for each epoch, batch Dice and BCE, AdamW and OneCycleLR. Data loading and random sequences on Windows may differ from Kaggle. Without our teammate’s weights, this qualifies only as an independent reproduction.
- The smoke records above preserve the state at approval. See the top of this page for formal progress. At that point, no one had trained DINOv2, changed earlier experiments or published any results.
