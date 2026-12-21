# DocGuard pilot experiments · 29 November–5 December 2026

These pilot measurements predate [formal01](../../docs/RESULTS.md). The JPEG benchmark used smaller samples, eight epochs and three conditions. The formal receipt analysis reuses the full-page study below. Its two protocol copies represent one experiment.

## 2026-11-29 to 2026-11-30 — TruFor baseline and OCR window selection

The pilot ran the baseline and receipt comparison on one RTX 4060 Laptop GPU using the same pretrained TruFor weights. The run environment records the package versions, upstream revision and checkpoint hash. [Environment](environment.json)
The baseline selected threshold 0.146118 on 200 TrainingSet images and checked alignment on 20 test images. The table reports [mean per-page scores](baseline_summary.csv) at the [frozen threshold](threshold.json).

| DocTamper subset | Images | Pixel AP | F1 | IoU |
| --- | ---: | ---: | ---: | ---: |
| TestingSet | 500 | 0.240 | 0.195 | 0.147 |
| TestingSet, edits under 0.5% of page | 187 | 0.105 | 0.068 | 0.048 |
| FCD | 500 | 0.296 | 0.217 | 0.161 |
| FCD, edits under 0.5% of page | 25 | 0.111 | 0.067 | 0.054 |

- On 50 development receipts, OCR increased coverage from 64.5% to 88.4% and mean per-page AP from 0.643 to 0.657 versus grid windows. The paired interval for the development AP gain included zero. This run met the predefined gate for evaluating the same configuration on all 360 held-out receipts. [Development summary](receipts_train_summary.csv)
- The evaluation resumed the held-out run from 328 saved page results and completed the remaining 32. Checks confirmed that all 360 receipts had results for all three methods, and the grid and OCR methods used the same number of windows on each page. All four regression tests passed. [Held-out page results](receipts_test_pages.csv)
- On held-out pages, OCR increased mean per-page AP from 0.577 to 0.599 and coverage from 59.0% to 80.3% versus grid. The paired AP gain was 0.022 (95% interval 0.015 to 0.029). OCR added 0.61 seconds per page on average. Whole-page inference retained the highest F1 at the frozen threshold (0.458 versus 0.432 with OCR windows). [Held-out summary](receipts_test_summary.csv) · [Paired analysis](decision.json)
- Coverage rose by 21.3 percentage points (95% paired interval 18.1 to 24.3). AP increased on 246 pages and decreased on 114. Case X51007846360 gained 75.2 percentage points of coverage but lost 0.344 AP. [Paired page differences](receipts_test_paired.csv)

| T-SROIE test method | Mean page AP | Mean page F1 | Edit coverage | Mean seconds per page |
| --- | ---: | ---: | ---: | ---: |
| Whole page | 0.559 | 0.458 | 100% | 4.38 |
| Whole page + grid windows | 0.577 | 0.379 | 59.0% | 4.81 |
| Whole page + OCR windows | 0.599 | 0.432 | 80.3% | 5.42 |

## 2026-11-30 — Threshold calibration on 120 fresh T-SROIE receipts

The 12-point threshold scan used the same 50 development receipts for each method. Maximizing mean per-page F1 selected 0.40 for whole-page and OCR-guided inference and 0.50 for grid inference. The original DocTamper threshold was 0.146118. The seed-1 manifest drew 120 pages from the 576 eligible training-folder receipts after excluding all previous development and test filenames and SHA-256 hashes. The protocol fixed the manifest and thresholds before holdout inference. [Development scan](calibration/development_scan.csv) · [Configuration](calibration/frozen.json) · [Manifest](calibration/manifest.csv)

| Method | Original F1 | Calibrated F1 | Calibrated IoU | AP at either threshold |
| --- | ---: | ---: | ---: | ---: |
| Whole page | 0.433 | 0.503 | 0.383 | 0.529 |
| Grid | 0.359 | 0.522 | 0.402 | 0.540 |
| OCR | 0.398 | 0.534 | 0.406 | 0.562 |

The primary comparison met the adoption rule. Calibrated OCR gained 0.031 F1 over calibrated whole-page inference (95% paired bootstrap interval 0.015 to 0.046) and 0.033 AP (0.020 to 0.045). Against calibrated grid inference, the F1 difference was 0.013 (−0.005 to 0.031), and the AP difference was 0.022 (0.012 to 0.032). The T-SROIE OCR protocol retained 0.40. AP differences between methods come from their probability maps. Calibration changes the operating point on each map. [Summary](calibration/summary.csv) · [Decision and intervals](calibration/decision.json)

Validation covered 120 receipts × three methods × two threshold policies. Every one of the 360 map pairs had identical AP across thresholds. A cache replay reproduced the page CSV, summary CSV and decision JSON byte for byte. [Per-page scores](calibration/pages.csv)

## 2026-12-05 — Matched TruFor and U-Net JPEG robustness

Local training of the Phase 2 ImageNet-initialized ResNet34 U-Net used the 6,000 training and 600 validation images in the audited manifest. Validation pooled pixel F1 peaked at **0.4711** in epoch 8, with a threshold of **0.85**. The unmodified TruFor checkpoint used its frozen DocTamper threshold of **0.146118**. The benchmark used the original 500 TestingSet and 500 FCD keys for both models. All 3,000 model pairs received identical image and mask inputs. [Protocol](benchmark/protocol.json) · [Training trace](benchmark/training_log.csv) · [Training manifest](benchmark/training_manifest.csv)

| Test split | Input | TruFor AP | U-Net AP | TruFor F1 | U-Net F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| TestingSet | Original | 0.2398 | 0.3252 | 0.1953 | 0.2157 |
| TestingSet | JPEG Q95 | 0.1600 | 0.2253 | 0.1213 | 0.1195 |
| TestingSet | JPEG Q75 | 0.1068 | 0.1619 | 0.0844 | 0.0554 |
| FCD | Original | 0.2962 | 0.4136 | 0.2170 | 0.2860 |
| FCD | JPEG Q95 | 0.2504 | 0.3783 | 0.1803 | 0.2054 |
| FCD | JPEG Q75 | 0.2041 | 0.2862 | 0.1348 | 0.0892 |

The table reports averages of per-page pixel metrics. U-Net had higher AP in all six conditions. At Q75, U-Net lost **0.0303** more AP than TruFor on TestingSet (95% paired interval for the extra loss **0.0009 to 0.0603**) and **0.0353** more on FCD (**0.0124 to 0.0577**). TruFor also had higher F1 at the frozen thresholds in both Q75 cohorts. Bootstrap intervals group the 500 test rows by original image SHA-256 into 499 distinct TestingSet images and 494 distinct FCD images. [Metric summary](benchmark/summary.csv) · [Paired estimates](benchmark/paired_changes.csv) · [JPEG robustness plot](benchmark/jpeg_robustness.png)

The original TruFor scores reproduced the previous baseline. Verification checked the training, validation and test hashes for overlap, the 6,000 per-page scores, the 12 cohort summaries, and the cache replay. [Per-page results](benchmark/pages.csv)

## Pilot reproduction

Use the [CUDA environment and external inputs](../../docs/REPRODUCE.md#measured-environment) plus the reference type files at `ROOT/ref/tampering_types/DocTamperV1-{TestingSet,FCD}.pk`. Run from the repository root with a separate output directory to protect the archived tables.

```powershell
$root = "D:/DocGuard_data"
$out = Join-Path $root "pilot_reproduction"
python docguard.py all --root $root --out $out
python docguard.py calibration --root $root --out $out
python docguard.py benchmark --root $root --out $out
```

The `all` stage runs `baseline` then `receipts`. The latter reads the frozen threshold from the same output directory. Calibration rebuilds missing development histograms. The benchmark reuses the seed-0 TestingSet and FCD exports under `ROOT/subsets` or recreates missing exports from the databases and reference files. Raw exports retain original image bytes. Resume only with unchanged data, weights and settings. Otherwise use a fresh data root.

### Sampling and scoring

- **Baseline.** Uniform seed-0 sampling provided 200 validation keys. Pooled validation F1 selected the higher threshold on ties. The test samples used proportional sampling by edit type with largest-remainder rounding. AP used distinct stored float16 scores. [Per-page scores](baseline_pages.csv) determined the good, median and poor examples.
- **Receipts.** Seed 0 selected 50 development pages from sorted training filenames. Category-2 polygons defined the masks. Whole-page inference limited the long edge to 2,048 pixels. Grid selection spread up to four 512-pixel windows by farthest-point sampling. RapidOCR selected the same count by covering previously uncovered text-box centers, with grid fallback. Small images used edge padding.
- **Fusion and timing.** Covered pixels averaged the whole-page score and the mean local score. Other pixels retained the whole-page score. Timing included decoding, whole-page inference, selection, local inference and fusion. It excluded model loading, scoring and file writes.
- **Decision rule.** Gains in both mean page AP and edited-pixel coverage on development pages triggered test evaluation. Paired 95% intervals used 5,000 receipt resamples. Coverage averages only pages with edits.
- **JPEG benchmark.** The [training recipe](../../notebooks/03_doctamper_training_and_degradation.ipynb) used 256-pixel crops, BCE plus batch Dice, AdamW and OneCycleLR. Ties favored higher thresholds within epochs and earlier checkpoints across epochs. Both RGB JPEG variants used one 4:2:0 encode from the original, unlike the multi-round grayscale protocol. Negative changes indicate declines.

An existing U-Net requires `--unet-checkpoint PATH` with a nearby `training_manifest.csv` (`split,key,sha256`) and a same-stem JSON recording the Phase 2 commit, architecture, fixed threshold and manifest and checkpoint SHA-256. The benchmark verifies those fields and checks the manifest for overlap. The `--trufor-only` flag populates the TruFor cache ahead of training.
