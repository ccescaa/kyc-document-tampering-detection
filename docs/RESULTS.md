# DocGuard formal01 — Document tampering localization

**Run formal01 · 14 December 2026**
[Reproduction guide](REPRODUCE.md) · [Paired results](../results/full_evaluation/comparison/formal01/head_to_head.csv) · [All metrics](../results/full_evaluation/comparison/formal01/protocols.csv) · [Experiment log](history/EXPERIMENT_LOG.md)

**Main finding.** U-Net localized edits better on all three DocTamper sources. TruFor found substantially more of the edits on receipt crops, at the cost of more false alarms. JPEG recompression sharply reduced U-Net performance. These experiments measure pixel localization on edited documents. They cannot establish a rejection threshold for genuine KYC submissions.

## What changed since main

The comparison baseline is [main at f18365c](https://github.com/ccescaa/kyc-document-tampering-detection/tree/f18365cb63e94ce118afd9b4e0a35001a8f3b684), the source recorded in both YAML files. It contained three notebooks, preparation notes, a README, ignore rules and the notebook environment. The [notebooks](../notebooks/) retain the same bytes under clearer names. Notebook 01 explores data and crops, 02 checks TruFor on four then five images, and 03 trains U-Net and evaluates a degradation grid.

The [formal pipeline](../full_eval/pipeline.py) adds reproducible splits, overlap checks, independent training, matched model inputs, threshold selection, cross-domain controls, uncertainty estimates and a published evidence bundle. [Shared code](../core/) supplies the model and metrics. The [earlier experiments](../experiments/) supply loaders, the historical TruFor threshold and receipt controls. Their 6,000/600 training/validation pilot ran for eight epochs on a different benchmark. Its 500-image TestingSet sample shares just 17 IDs with the formal grid. The historical CLI stage `all` runs the baseline and receipts. Use `full` for the formal comparison. DINOv2 appears only in the [original plan](history/PROJECT_BRIEF.md).

## From data to frozen predictions

1. **Sample and seal.** [Data preparation](../full_eval/data.py) resets Python `Random(42)` for each LMDB. It draws 20,000/4,000/2,000/3,000 keys from TrainingSet/TestingSet/FCD/SCD respectively, decodes those samples, checks 512 × 512 dimensions and nonconstant binary masks, and hashes original image and label bytes. The local database check reads counts and boundary keys. Only 29,000 of 170,000 records enter the sampled audit.
2. **Reconstruct V1.** Exclude 325 non-JPEG training rows. Select 2,000 validation members from 19,675 JPEGs with NumPy `RandomState(42)`, reproducing the notebook’s pandas selection. Preserve manifest order. Both protocols use the first 1,000 retained validation rows for model and threshold selection. V1 shares 110 original hashes between training and the validation pool, including 58 in the selected subset. Training and validation respectively share 157 and 27 hashes with TestingSet.
3. **Build V2.** Reserve the 360 test receipt file hashes and all three DocTamper test sources. Keep all test rows, then the first unseen validation and training hashes in order. [Exclusions](../results/full_evaluation/manifests/excluded_v2.csv) account for 34 validation and 792 training rows. The [duplicate inventory](../results/full_evaluation/manifests/duplicates.csv) includes all 1,674 sampled rows in duplicate groups, including retained members. V2 has zero shared original file hashes across training, validation and test roles. This check cannot exclude re-encodings, related templates or prior exposure during external pretraining.
4. **Fix the test populations.** Draw 1,000 TestingSet keys without replacement using NumPy `default_rng(0)` in manifest order, then sort. Both protocols use the same grid of 998 distinct original hashes. Of these, 42 occur in V1 training and 8 in its validation pool. These intersections may overlap. The full tests retain 98 duplicate rows within sources. The [data audit](DATA_AUDIT.md) gives exact hashes and counts.
5. **Generate receipt crops.** Rasterize category-2 polygons. Consume one `default_rng(42)` stream over 626 train then 360 test receipts, keeping only test draws. All 986 file hashes are distinct. At native resolution, 351 test receipts fit 512 × 512 windows aligned to eight pixels. Keep up to four crops with at least 100 edited pixels and two with zero per receipt. There are 1,236 positive and 651 clean draws. Edge alignment repeats two locations, giving 1,885 distinct coordinates. Pair on occurrence as well as key and cluster by parent receipt.
6. **Train and freeze.** Train a separate ImageNet ResNet34 U-Net for each protocol. Freeze thresholds before test scoring, run both detectors on identical transformations and aggregate the cached predictions. Each protocol contributes 1,000 × 10 × 2 = 20,000 robustness records and (9,000 + 1,887) × 2 = 21,774 generalization records. Of these 41,774 rows, 40,472 are in `pages.csv` and 1,302 in `clean_crops.csv`. The original grid overlaps generalization. These counts include repeated inputs and exclude full-page OCR.

| Population | V1 rows / distinct hashes | V2 rows / distinct hashes |
|---|---:|---:|
| Train | 17,675 / 17,150 | 16,883 / 16,883 |
| Validation pool | 2,000 / 1,993 | 1,966 / 1,966 |
| TestingSet | 4,000 / 3,961 | 4,000 / 3,961 |
| FCD | 2,000 / 1,945 | 2,000 / 1,945 |
| SCD | 3,000 / 2,996 | 3,000 / 2,996 |

## Protocols and scoring

| Policy | [V1 reproduction](../configs/reproduction.yaml) | [V2 primary](../configs/deduplicated.yaml) |
|---|---|---|
| U-Net fixed threshold / validation pooled F1 | 0.65 / 0.605112 | 0.80 / 0.610239 |
| TruFor fixed threshold | 0.1461181640625 from [200 historical development images](../results/experiment/threshold.json) | 0.20, recorded validation pooled F1 0.104437 |
| Additional reference | U-Net 0.50 | TruFor 0.1461181640625 |

Both stored configurations match the YAML values. [Training](../full_eval/training.py) uses seed 0, 12 epochs, batch size 32, 256 × 256 training crops, BCE plus batch Dice, AdamW with weight decay 0.0001, and OneCycleLR peaking at 0.0003. The checkpoint interval is 100 batches. Incomplete batches are dropped. Crop selection may retry with another training key. Counts describe eligible rows. Both histories peak at epoch 12. TruFor uses frozen external weights. The YAML `source` and `selection` fields document provenance and intent. The split implementation lives in Python.

[Formal scoring](../full_eval/metrics.py) maximizes validation pooled F1 over 23 ascending thresholds, choosing the first maximum. Grid comparisons use strict `>`. Historical TruFor uses `>=`. [Inference](../full_eval/inference.py) saves threshold counts before casting maps to float16. Precision is TP/(TP+FP), recall is TP/(TP+FN), F1 is 2TP/(2TP+FP+FN), and IoU is TP/(TP+FP+FN). Zero denominators yield zero. [Average precision](../core/experiment_metrics.py) sums precision weighted by positive mass at each descending float16 score. The full-page study uses histogram thresholds. Oracle scores optimize on evaluation labels and serve only as diagnostics.

## 1. Document source changes the ranking

On DocTamper, the locally trained ResNet34 U-Net led on TestingSet, FCD and SCD. On edited receipt crops, pretrained TruFor led by 0.3905 pooled pixel F1. This reversal limits what the DocTamper scores can tell us about deployment on receipts.

| V2 evaluation | Samples | U-Net pooled F1 | TruFor pooled F1 | Mean image F1 difference [95% CI] |
|---|---:|---:|---:|---:|
| TestingSet | 4,000 | **0.6656** | 0.0914 | +0.2038 [0.1922, 0.2157] |
| FCD | 2,000 | **0.5060** | 0.2636 | +0.2004 [0.1837, 0.2169] |
| SCD | 3,000 | **0.5096** | 0.1117 | +0.0449 [0.0335, 0.0570] |
| Edited receipt crops | 1,236 | 0.1565 | **0.5470** | −0.5357 [−0.5576, −0.5139] |

Pooled F1 combines true positives, false positives and false negatives across all pixels before computing F1. Mean image F1 weights each evaluation image equally. The last column subtracts TruFor from U-Net using this second metric. The paired bootstrap draws 5,000 resamples clustered by original image hash or source receipt. Rows from the same cluster stay together.

For comparison, the V1 fixed-threshold results below use the original overlapping split. The [paired tables](../results/full_evaluation/comparison/formal01/head_to_head.csv) also report all ten grid conditions for each protocol.

| V1 source | U-Net pooled F1 | TruFor pooled F1 | Mean image F1 difference [95% CI] |
|---|---:|---:|---:|
| TestingSet | 0.6729 | 0.0868 | +0.1894 [0.1781, 0.2009] |
| FCD | 0.4595 | 0.2686 | +0.1668 [0.1507, 0.1832] |
| SCD | 0.5177 | 0.0961 | +0.0591 [0.0475, 0.0711] |
| Edited receipt crops | 0.1057 | 0.4494 | −0.5382 [−0.5588, −0.5162] |

On V2 edited receipt crops, U-Net had high pooled precision (0.8238) and low recall (0.0865). TruFor reached 0.4148 precision and 0.8030 recall. The [V2 summary](../results/full_evaluation/v2_deduplicated/formal01/summary.csv) gives pooled IoU of 0.0849 versus 0.3765 and pooled AP of 0.2185 versus 0.6911, respectively. On TestingSet the corresponding IoU values were 0.4988 versus 0.0479 and AP was 0.6715 versus 0.0433.

[Paired intervals](../full_eval/analysis.py) use seed 0 and the 2.5th and 97.5th percentiles. They quantify variation across sampled clusters conditional on these trained models. They do not measure variation across training seeds. In `drops.csv`, positive means original minus degraded is positive. In `paired_ci.csv`, negative change indicates a decline.

![Domain comparison](../results/full_evaluation/v2_deduplicated/formal01/figures/domains.png)

**False alarms matter.** On 651 clean regions from 329 edited receipts, TruFor flagged 14.105% of pixels on average and U-Net flagged 0.041%. At least one pixel was flagged in 99.39% of clean crops by TruFor and 11.37% by U-Net. These regions come from edited documents. Estimating a false rejection rate on genuine documents would require an independent pristine set. [Clean controls](../results/full_evaluation/v2_deduplicated/formal01/false_alarms.csv)

## 2. Compression and blur erode the advantage

Each variant starts from the original RGB image. OpenCV re-encodes JPEG once at each quality, downsamples with area interpolation and restores with linear interpolation, or applies Gaussian blur. The original mask stays aligned. Both models receive the same pixels. The 1,000-image grid belongs to TestingSet, so its original score differs slightly from the 4,000-image score.

| Grid condition | U-Net pooled F1 | TruFor pooled F1 |
|---|---:|---:|
| Original | 0.6651 | 0.0987 |
| JPEG Q95 | 0.4531 | 0.0740 |
| JPEG Q90 | 0.2559 | 0.0713 |
| JPEG Q80 | 0.1719 | 0.0641 |
| JPEG Q75 | 0.1474 | 0.0662 |
| JPEG Q50 | 0.0921 | 0.0555 |
| Resize to 75% | 0.4604 | 0.0567 |
| Resize to 50% | 0.4600 | 0.0280 |
| Blur σ=1 | 0.4118 | 0.0184 |
| Blur σ=2 | 0.0866 | 0.0103 |

U-Net lost 77.8% of its pooled F1 at Q75. At Q50 its pooled F1 remained higher, but its mean image F1 was lower by 0.0240 [−0.0379, −0.0100]. Choosing an aggregation method changes the answer to which detector performs better on a typical page.

![JPEG sweep](../results/full_evaluation/v2_deduplicated/formal01/figures/jpeg.png)
![Resize and blur](../results/full_evaluation/v2_deduplicated/formal01/figures/resize_blur.png)

## 3. Small edits are easy to miss

U-Net pooled F1 increased from 0.3305 on the 1,489 TestingSet images with under 0.5% edited area to 0.7761 on the 690 above 2%. Source comparisons mix differences in edit size with other changes. Source alone cannot explain the measured gaps.

![Area bins](../results/full_evaluation/v2_deduplicated/formal01/figures/area.png)

The following cases rank images by the sum of the two fixed-threshold F1 scores. Rows show the highest, middle and lowest ranked examples. The first column shows the annotation. The color scale shows model scores before thresholding. The original examples come from 4,000 images and the JPEG examples from 1,000, so matching rows across panels need not represent the same image. [Selection and scores](../results/full_evaluation/v2_deduplicated/formal01/cases.csv)

![Original mask and prediction maps](../results/full_evaluation/v2_deduplicated/formal01/maps_original.png)
![JPEG Q75 mask and prediction maps](../results/full_evaluation/v2_deduplicated/formal01/maps_jpeg75.png)

## 4. OCR improves localization after calibration

This separate TruFor experiment scores full receipts. Thresholds were chosen on 50 development pages. The 120 holdout pages were disjoint from development and test by file hash. The 360 test pages had already been examined in the pilot, so the holdout is the stronger check on calibration. Both protocols reuse this study. Timing comes from the historical cache.

| Method | Test AP | Test F1 at 0.146118 | Calibrated threshold | Test F1 | Holdout F1 | Test seconds/page |
|---|---:|---:|---:|---:|---:|---:|
| Whole | 0.5594 | 0.4576 | 0.40 | 0.5305 | 0.5034 | 4.38 |
| Grid | 0.5767 | 0.3793 | 0.50 | 0.5560 | 0.5216 | 4.81 |
| OCR | 0.5988 | 0.4322 | 0.40 | 0.5713 | 0.5344 | 5.42 |

OCR windows covered 80.3% of edited pixels on the test set versus 59.0% for grid windows. Calibrated OCR gained 0.0408 mean F1 over whole-page inference [0.0323, 0.0499] at about one extra second per page. Its advantage over grid on the 120-page holdout was uncertain [−0.0042, 0.0310]. The historical threshold favored whole-page F1. [Full results](../results/full_evaluation/v2_deduplicated/formal01/ocr.csv) · [Intervals](../results/full_evaluation/v2_deduplicated/formal01/ocr_ci.csv)

![Page methods by cohort and threshold policy](../results/full_evaluation/v2_deduplicated/formal01/figures/ocr.png)

## 5. What the controls establish

- A logistic regression on file size, JPEG quantization, color and simple image statistics reached **86.16% balanced accuracy** predicting the source of 9,000 DocTamper images in three hash-grouped folds. Source cues are available. Whether either detector exploits them remains open. [Confusion matrix](../results/full_evaluation/v2_deduplicated/formal01/source_classifier.json)
- Treating every RapidOCR text box as suspicious achieved 89.85% recall and 3.37% precision on TestingSet. Its 0.0649 pooled F1 indicates that text location alone is a weak localization rule. [All-text control](../results/full_evaluation/v2_deduplicated/formal01/all_text.csv)

## 6. What the audit established

Run both commands from the repository root. The first uses only Python 3.12’s standard library. The second uses the project’s Python dependencies, including NumPy, PyYAML, OpenCV and the LMDB binding. Neither opens the original databases or requires a GPU.

```bash
python verify_publication.py
python -m full_eval.audit_publication
```

| Evidence | What can be checked |
|---|---|
| [Offline verifier](../verify_publication.py) | Passed the manifest seal, V2 role separation, model metadata and frozen policy hashes, 15 CSV checksums per protocol and pair identities across 83,548 rows. It recomputed 28 mean F1 contrasts from the positive rows. Clean rows contribute to pairing, not F1. |
| [Extended audit](../full_eval/audit_publication.py) | Reconstructed key draws, validation order, V2 exclusions and selected inputs. Reconciled YAML, training histories, 336 summary rows and the comparison table. Recomputed fixed per-image means, 246 paired interval rows, 288 drop rows, 80 OCR interval rows, false alarm rates and source accuracy. The audit reuses the project’s bootstrap implementation. |
| Published aggregates | Pooled F1 agrees with pooled precision, recall and IoU. The summaries and page tables cannot recover all false positives on zero-hit pages or the underlying score histograms. Pooled scores, reference-threshold scores, oracle optima and validation maxima require saved counts, maps or new inference for direct verification. |
| Local evidence | Raw documents, annotation bytes, full prediction caches, model weights, recovery files and private logs are absent. Matching hashes in the bundle establish internal consistency. Independent verification against the source bytes requires the original files. |

### Corrections and provenance limits

- **Notebook baseline.** [Notebook 03](../notebooks/03_doctamper_training_and_degradation.ipynb) shows a best validation threshold of 0.55 and a grid call at 0.50 with original pooled F1 0.698. [V1](../results/full_evaluation/v1_reproduction/formal01/summary.csv) records 0.6768 at 0.50 and 0.6783 at 0.65. The exported Kaggle weights and manifest are unavailable. V1 is an independent reconstruction. V1 and V2 change training membership, validation selection, fitted weights and threshold policy together.
- **Data checks.** [Notebook 01](../notebooks/01_doctamper_and_tsroie_preparation.ipynb) uses a separate exploratory survey. Its decoding examples do not establish exhaustive RGB validation. The formal scanner explicitly converts BGR to RGB. The current [download code](../full_eval/download.py) specifies three archives totaling 6,401,832,729 bytes and checks CRC on extraction. Existing databases skip download. The historical download receipts and separate pandas cross-check are unavailable. The [local audit](../full_eval/data.py) checks file size and modification time for database changes, plus manifest digests. Rehash source bytes before relying on an external copy.
- **Historical log.** The [archived smoke records](https://github.com/ccescaa/kyc-document-tampering-detection/tree/1674e5a87ffb8ab5598ee83f26a22207c21a6d71/results/full_evaluation/smoke/review01/) support the two-epoch validation scores, interruption checks and 400 + 88 rows per protocol. The 12 clean predictions are included in those 488 rows. The formal tables contain 19,736 distinct condition/input/source/mask combinations per model, consistent with 1,151 repeats. Actual cache hits, battery and sleep events, the reported 4 h 53 min 16 s, intermediate test counts, local milestone labels and detailed timings cannot all be reconstructed from the public bundle.
- **Source identity.** At [1674e5a](https://github.com/ccescaa/kyc-document-tampering-detection/tree/1674e5a87ffb8ab5598ee83f26a22207c21a6d71), the stored data and training fingerprints reproduce from Git blobs. The inference fingerprint matches when the original root-level `benchmark.py` uses CRLF line endings. Its LF Git blob gives a different fingerprint. The reorganized imports and paths also change code hashes. Use a fresh run ID. The published hashes describe the historical run.
- **Interpretation.** Exact-byte deduplication covers the sampled roles only. The historical TruFor threshold comes from a different 200-image development sample. The published IDs alone cannot prove full hash separation for that historical sample. V2 primary scoring avoids dependence on that threshold. The two full-page OCR tables repeat one experiment. Counting them twice would overstate the evidence.

## 7. Reproduce or extend the experiment

Follow the [environment setup, external files and complete PowerShell commands](REPRODUCE.md#measured-environment) before attempting a rerun. The recorded machine used Python 3.12.6, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, LMDB 3.0.0 and an RTX 4060 Laptop GPU with 8,188 MiB and driver 616.56. The recorded OpenCV package and later imported binary versions differ. The exact training-time binary is unknown. The logger needs `nvidia-smi` even for data preparation. Windows paths below are examples.

After installing [the formal dependencies](../requirements-formal01.txt), supplying TrainingSet, T-SROIE, TruFor and the encoder, run the following in a fresh clone. Keep the receipt cache setup because formal diagnostics depend on it.

```powershell
$root = "D:/DocGuard_data"
python docguard.py prepare --root $root --run-id data02
python docguard.py audit --root $root --run-id data02
$prior = Join-Path $root "receipt_reproduction"
if (!(Test-Path $prior)) { Copy-Item -Recurse results/experiment $prior }
python docguard.py receipts --root $root --out $prior
python docguard.py calibration --root $root --out $prior
python docguard.py smoke --root $root --run-id review02 --protocol both
python docguard.py smoke --root $root --run-id review02 --protocol both --replay
```

Inspect the smoke checks before approving the full run. Keep both protocols for the final cross-check and V2 case maps.

```powershell
python docguard.py full --root $root --run-id formal02 --protocol both --approve-full
python docguard.py status --root $root --run-id formal02
python -m full_eval.crosscheck --root $root --run-id formal02
python -m full_eval.case_maps --root $root --run-id formal02
```

The formal CLI writes tables under `results/full_evaluation/<protocol>/<run-id>/` and keeps working manifests, checkpoints and caches in `ROOT/runs/full_evaluation/`. The offline checks above always examine the published `formal01` bundle. Compare a new run by sample keys and hashes before interpreting score changes.

## 8. Next steps

1. Evaluate on independently collected pristine and edited documents with realistic capture and compression. Measure page-level false alarms and missed edits by document type.
2. Check near-duplicates and shared templates before splitting. Repeat training across seeds and isolate deduplication by holding evaluation and threshold policy constant.
3. Publish per-image confusion counts, pooled histograms, validation sweeps and the imported OpenCV binary identity for future runs. These would make more results independently reproducible without distributing original images.

See the [manifest for main](MAIN_MANIFEST.md) for the exact proposed PR contents and exclusions.
