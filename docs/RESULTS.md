# Where the two detectors fail

**Run formal01 · 14 December 2026**
[Reproduction guide](REPRODUCE.md) · [Paired results](../results/full_evaluation/comparison/formal01/head_to_head.csv) · [All metrics](../results/full_evaluation/comparison/formal01/protocols.csv) · [Experiment log](history/EXPERIMENT_LOG.md)

## 1. Document source changes the ranking

On DocTamper, the locally trained ResNet34 U-Net led on TestingSet, FCD and SCD. On edited receipt crops, pretrained TruFor led by 0.3905 pooled pixel F1. This reversal limits what the DocTamper scores can tell us about deployment on receipts.

| V2 evaluation | Samples | U-Net pooled F1 | TruFor pooled F1 | Mean image F1 difference [95% CI] |
|---|---:|---:|---:|---:|
| TestingSet | 4,000 | **0.6656** | 0.0914 | +0.2038 [0.1922, 0.2157] |
| FCD | 2,000 | **0.5060** | 0.2636 | +0.2004 [0.1837, 0.2169] |
| SCD | 3,000 | **0.5096** | 0.1117 | +0.0449 [0.0335, 0.0570] |
| Edited receipt crops | 1,236 | 0.1565 | **0.5470** | −0.5357 [−0.5576, −0.5139] |

Pooled F1 combines true positives, false positives and false negatives across all pixels before computing F1. Mean image F1 weights each evaluation image equally. The last column subtracts TruFor from U-Net using this second metric. The paired bootstrap draws 5,000 resamples clustered by original image hash or source receipt. Rows from the same cluster stay together.

![Domain comparison](../results/full_evaluation/v2_deduplicated/formal01/figures/domains.png)

**False alarms matter.** On 651 clean regions from 329 edited receipts, TruFor flagged 14.105% of pixels on average and U-Net flagged 0.041%. These regions come from edited documents. Estimating a false rejection rate on genuine documents would require an independent pristine set. [Clean controls](../results/full_evaluation/v2_deduplicated/formal01/false_alarms.csv)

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

This separate TruFor experiment scores full receipts. Thresholds were chosen on 50 development pages. The 120 holdout and 360 test pages were scored independently. Timing comes from the historical cache.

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

## 6. Protocol and interpretation

The [original sample](../configs/reproduction.yaml) included 157 training image hashes also in TestingSet. The [primary protocol](../configs/deduplicated.yaml) retained all test rows, then retained unique validation images and finally unique training images. Exact-byte SHA-256 checks left 16,883 training examples and 1,966 validation candidates. Re-encoded near-duplicates may remain. The T-SROIE generator retained two repeated coordinates among 1,887 crop draws to match the notebook. Each draw has its own occurrence number. [Audit](DATA_AUDIT.md)

Both U-Nets were trained locally from ImageNet ResNet34 weights for 12 epochs, with 256 × 256 crops, batch size 32, BCE plus batch Dice, AdamW, peak learning rate 0.0003 and OneCycleLR. The best epoch was 12 for both. V2 froze thresholds on the same 1,000 validation images, maximizing pooled F1 for each model. U-Net selected 0.80 and TruFor 0.20. The historical TruFor threshold remains a secondary comparison. AP uses float16 score histograms. Fixed-threshold counts use the original score precision.

V1 independently reproduced the notebook recipe. At threshold 0.50 it reached 0.6768 on the original grid versus 0.698 in the notebook. Its locally selected threshold of 0.65 yielded 0.6783. The peer weights and exported sample list were unavailable. Changes in training membership, optimization and threshold selection prevent attributing the V1 to V2 difference solely to leakage removal.

**Practical implication.** Evaluate the intended document type and compression pipeline before selecting a detector. Measure false alarms on genuine pages and validate calibration separately for each inference method. The experiments do not establish a universally superior detector.
