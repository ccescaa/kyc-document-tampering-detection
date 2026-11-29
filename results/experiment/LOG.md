# DocGuard experiment log

## 2026-11-29 to 2026-11-30 — TruFor baseline and OCR window selection

- Ran the baseline and receipt comparison on one RTX 4060 Laptop GPU using the same pretrained TruFor weights. The run environment records the package versions, upstream revision and checkpoint hash. [Environment](environment.json)
- Froze the pixel threshold at 0.146118 on 200 DocTamper training-split images and verified image, mask and prediction alignment on 20 test images. Evaluated 500 TestingSet and 500 FCD images. Mean per-page F1 was 0.195 and 0.217, respectively. For edited regions smaller than 0.5% of the page, F1 was 0.068 and 0.067. [Baseline summary](baseline_summary.csv) · [Frozen threshold](threshold.json)
- On 50 development receipts, OCR increased coverage from 64.5% to 88.4% and mean per-page AP from 0.643 to 0.657 versus grid windows. The paired interval for the development AP gain included zero. This run met the predefined gate for evaluating the same configuration on all 360 held-out receipts. [Development summary](receipts_train_summary.csv)
- Resumed the held-out run from 328 saved page results and completed the remaining 32. Verified all 360 receipts had results for all three methods, and the grid and OCR methods used the same number of windows on each page. All four regression tests passed. [Held-out page results](receipts_test_pages.csv)
- On held-out pages, OCR increased mean per-page AP from 0.577 to 0.599 and coverage from 59.0% to 80.3% versus grid. The paired AP gain was 0.022 (95% interval 0.015 to 0.029). OCR added 0.61 seconds per page on average. Whole-page inference retained the highest F1 at the frozen threshold (0.458 versus 0.432 with OCR windows). [Held-out summary](receipts_test_summary.csv) · [Paired analysis](decision.json)
- Keep OCR for window selection. Use development pages to investigate how local and global scores combine, starting with cases where OCR finds more edited pixels and AP falls. Case X51007846360 illustrates the failure on the held-out set (+75.2 percentage points of coverage, -0.344 AP). [Paired page differences](receipts_test_paired.csv)

The [reproduction instructions](../../README.md#6-reproduce-the-frozen-trufor-baseline-and-full-page-experiment) document the data layout, scoring and commands.
