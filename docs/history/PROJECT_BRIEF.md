# Original project brief and final scope

**Historical plan · Six-week computer vision project.** The original objective was to test whether a document tampering detector could localize altered text across document sources and image quality levels. A change to a date or amount may affect only a small fraction of a page.

## How the scope changed

| Initial objective | Outcome in [formal01](../RESULTS.md) |
|---|---|
| Compare pretrained TruFor with a frozen DINOv2 encoder and a trained decoder. Consider fine-tuning TruFor. | The final comparison used frozen TruFor and a locally trained ResNet34 U-Net from the [Phase 2 notebook](../../notebooks/03_doctamper_training_and_degradation.ipynb). DINOv2 and TruFor fine-tuning remained proposals. |
| Evaluate pixel localization and a secondary document-level decision. | Pixel localization became the primary endpoint. Clean regions from edited receipts support a false-alarm analysis. A genuine-document rejection rate remains unmeasured. |
| Compare detectors across document sources and degradations. | [Split analysis](../DATA_AUDIT.md) identified 157 training hashes in TestingSet. V1 preserves the overlap for historical comparison. V2 reserves test hashes first and provides the primary estimates. |
| Investigate possible shortcuts. | A source classifier and an all-text baseline probe alternative explanations. Neither establishes which cues a detector used. |

## Research questions and evaluation

| Question | Evaluation |
|---|---|
| Does the ranking transfer across sources? | Compare matched inputs on TestingSet, FCD, SCD and edited T-SROIE crops. |
| How sensitive is localization to image quality? | Evaluate 1,000 TestingSet images under the original condition, five JPEG qualities, two resize factors and two blur strengths. |
| How does edit size affect performance? | Group samples by the fraction of annotated pixels below 0.5%, from 0.5% through 2%, and above 2%. |
| Do fixed thresholds transfer? | Freeze operating points before evaluation. Compare with diagnostic oracle scores. Evaluate full-page OCR calibration separately. |

## Data and measurement

### DocTamper (main dataset)

| Split | Size | Role |
|---|---|---|
| TrainingSet | 120,000 | Training |
| TestingSet | 30,000 | In-distribution test |
| FCD | 2,000 | Cross-source test  |
| SCD | 18,000 | Cross-source test  |

These are database sizes. The [formal audit](../DATA_AUDIT.md) describes the 29,000 sampled records. [Exploratory preparation](../DATA_PREPARATION.md) used a smaller survey. DocTamper stores 512 × 512 images and label masks in LMDB. Positive mask values mark annotated edits.

T-SROIE contains 626 training-folder and 360 test receipts. Category-2 polygons define edited regions. Native-resolution crops preserve local detail. Full-page OCR uses a separate development and holdout design.

The primary measurements are pixel-pooled F1 and intersection over union (IoU), their per-image means, and average precision. The [results report](../RESULTS.md#protocols-and-scoring) defines operating thresholds and aggregation.

## Interpretation limits

- Annotated regions may include background around edited characters. Scores measure overlap with those annotations.
- Receipt crops differ from DocTamper in scale, edit method, compression and edit size. A source comparison cannot isolate one factor.
- The sampled DocTamper masks contain edits. Image-level ROC-AUC and false rejection rates require an independent pristine class.
- The formal estimates describe sampled data and one training seed per protocol. Near-duplicates and shared templates may remain.
