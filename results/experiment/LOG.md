# DocGuard experiment log

## 2026-11-29 to 2026-11-30 — TruFor baseline and OCR window selection

- Ran the baseline and receipt comparison on one RTX 4060 Laptop GPU using the same pretrained TruFor weights. The run environment records the package versions, upstream revision and checkpoint hash. [Environment](environment.json)
- Froze the pixel threshold at 0.146118 on 200 DocTamper training-split images and verified image, mask and prediction alignment on 20 test images. Evaluated 500 TestingSet and 500 FCD images. Mean per-page F1 was 0.195 and 0.217, respectively. For edited regions smaller than 0.5% of the page, F1 was 0.068 and 0.067. [Baseline summary](baseline_summary.csv) · [Frozen threshold](threshold.json)
- On 50 development receipts, OCR increased coverage from 64.5% to 88.4% and mean per-page AP from 0.643 to 0.657 versus grid windows. The paired interval for the development AP gain included zero. This run met the predefined gate for evaluating the same configuration on all 360 held-out receipts. [Development summary](receipts_train_summary.csv)
- Resumed the held-out run from 328 saved page results and completed the remaining 32. Verified all 360 receipts had results for all three methods, and the grid and OCR methods used the same number of windows on each page. All four regression tests passed. [Held-out page results](receipts_test_pages.csv)
- On held-out pages, OCR increased mean per-page AP from 0.577 to 0.599 and coverage from 59.0% to 80.3% versus grid. The paired AP gain was 0.022 (95% interval 0.015 to 0.029). OCR added 0.61 seconds per page on average. Whole-page inference retained the highest F1 at the frozen threshold (0.458 versus 0.432 with OCR windows). [Held-out summary](receipts_test_summary.csv) · [Paired analysis](decision.json)
- Keep OCR for window selection. Use development pages to investigate how local and global scores combine, starting with cases where OCR finds more edited pixels and AP falls. Case X51007846360 illustrates the failure on the held-out set (+75.2 percentage points of coverage, -0.344 AP). [Paired page differences](receipts_test_paired.csv)

The [reproduction instructions](../../README.md#6-reproduce-the-frozen-trufor-baseline-and-full-page-experiment) document the data layout, scoring and commands.

## 2026-11-30 — Threshold calibration on 120 fresh T-SROIE receipts

The 12-point threshold scan used the same 50 development receipts for each method. Maximizing mean per-page F1 selected 0.40 for whole-page and OCR-guided inference and 0.50 for grid inference. The original DocTamper threshold was 0.146118. The seed-1 manifest drew 120 pages from the 576 eligible training-folder receipts after excluding all previous development and test filenames and SHA-256 hashes. We froze the manifest and thresholds before holdout inference. [Development scan](calibration/development_scan.csv) · [Configuration](calibration/frozen.json) · [Manifest](calibration/manifest.csv)

| Method | Original F1 | Calibrated F1 | Calibrated IoU | AP at either threshold |
| --- | ---: | ---: | ---: | ---: |
| Whole page | 0.433 | 0.503 | 0.383 | 0.529 |
| Grid | 0.359 | 0.522 | 0.402 | 0.540 |
| OCR | 0.398 | 0.534 | 0.406 | 0.562 |

The primary comparison met the adoption rule. Calibrated OCR gained 0.031 F1 over calibrated whole-page inference (95% paired bootstrap interval 0.015 to 0.046) and 0.033 AP (0.020 to 0.045). Against calibrated grid inference, the F1 difference was 0.013 (−0.005 to 0.031), and the AP difference was 0.022 (0.012 to 0.032). We adopt the 0.40 operating threshold for this T-SROIE OCR protocol. AP differences between methods come from their probability maps. Calibration changes the operating point on each map. [Summary](calibration/summary.csv) · [Decision and intervals](calibration/decision.json)

Validation covered 120 receipts × three methods × two threshold policies. Every one of the 360 map pairs had identical AP across thresholds. A cache replay reproduced the page CSV, summary CSV and decision JSON byte for byte. [Per-page scores](calibration/pages.csv)

## 2026-12-05 — Matched TruFor and U-Net JPEG robustness

We reproduced the Phase 2 ImageNet-initialized ResNet34 U-Net locally using the 6,000 training and 600 validation images in the audited manifest. Validation pooled pixel F1 peaked at **0.4711** in epoch 8, with a threshold of **0.85**. The unmodified TruFor checkpoint used its frozen DocTamper threshold of **0.146118**. The benchmark used the original 500 TestingSet and 500 FCD keys for both models. All 3,000 model pairs received identical image and mask inputs. [Protocol](benchmark/protocol.json) · [Training trace](benchmark/training_log.csv) · [Training manifest](benchmark/training_manifest.csv)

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
