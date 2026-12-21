# Do Document Tampering Detectors Generalize?


**DocGuard** evaluates pixel-level document tampering localization and robustness for KYC workflows by comparing a locally trained ResNet34 U-Net against pretrained TruFor across multiple document sources, image degradations, and receipt crops. Its `formal01` evaluation separates exact-hash deduplicated testing (V2) from historical split-overlap reproduction (V1) and pairs localization scores with OCR-guided receipt checks and unedited-crop false-alarm measurements.


[Findings and figures](docs/RESULTS.md) · [Methods and setup](docs/REPRODUCE.md) · [Data and splits](results/full_evaluation/manifests/) · [All comparisons](results/full_evaluation/comparison/formal01/head_to_head.csv) · [Experiment log](docs/history/EXPERIMENT_LOG.md) · [Data audit](docs/DATA_AUDIT.md)

ResNet34 U-Net led on all three DocTamper test sources. TruFor led on edited receipt crops, with more false-positive pixels on unedited regions. On the 1,000-image TestingSet robustness grid, JPEG Q75 recompression reduced U-Net pooled F1 from 0.6651 to 0.1474. The table reports 0.6656 for the full 4,000-image TestingSet sample.

| Held-out data | Samples | U-Net pooled F1 | TruFor pooled F1 |
|---|---:|---:|---:|
| DocTamper TestingSet | 4,000 | **0.6656** | 0.0914 |
| FCD | 2,000 | **0.5060** | 0.2636 |
| SCD | 3,000 | **0.5096** | 0.1117 |
| T-SROIE edited crops | 1,236 | 0.1565 | **0.5470** |

![Cross-source results](results/full_evaluation/v2_deduplicated/formal01/figures/domains.png)

## Scope and limitations

The primary protocol, [V2](results/full_evaluation/v2_deduplicated/formal01/), separates training, validation and test roles by exact file hash. Thresholds were fixed on 1,000 validation images (U-Net 0.80, TruFor 0.20). [V1](results/full_evaluation/v1_reproduction/formal01/) reconstructs the original sampling procedure, including 157 hashes shared by training and TestingSet. The [data audit](docs/DATA_AUDIT.md) explains the limits of exact matching.

The robustness grid covers 1,000 TestingSet images under ten conditions. The [paired intervals](results/full_evaluation/v2_deduplicated/formal01/paired_ci.csv) describe differences in per-image means. On 651 unedited crops from edited receipts, U-Net flagged 0.041% of pixels and TruFor 14.105% on average. These measurements cannot establish rejection rates for genuine KYC submissions.

[Original prediction maps](results/full_evaluation/v2_deduplicated/formal01/maps_original.png) · [JPEG Q75 maps](results/full_evaluation/v2_deduplicated/formal01/maps_jpeg75.png) · [Changes from the initial plan](docs/history/PROJECT_BRIEF.md)

## Verification and reproduction

From the repository root, run `py -3.12 verify_publication.py` in PowerShell or `python3.12 verify_publication.py` on macOS/Linux. Offline verification uses only the Python 3.12 standard library. The [reproduction guide](docs/REPRODUCE.md) covers the statistical audit and a full CUDA run, including [formal dependencies](requirements-formal01.txt), external datasets, model weights and receipt caches. `requirements.txt` records a local environment freeze and does not specify the original Kaggle environment.

## Repository guide

| Location | Contents |
|---|---|
| [Notebooks](notebooks/) | Original exploration, [data preparation](docs/DATA_PREPARATION.md), TruFor checks and U-Net training |
| [Shared code](core/) | Detector, sampling, scoring and training utilities |
| [Experiments](experiments/) | Baseline, receipt calibration and JPEG benchmark |
| [Formal evaluation](full_eval/) | Data audit, training, inference, diagnostics and reporting |
| [Tests](tests/) | Activate the formal environment with OpenCV (`cv2`) installed, then run `python -m pytest -q tests` from the repository root |

## Pilot experiments

The [pilot log and instructions](results/experiment/LOG.md) cover the frozen TruFor baseline, full-page OCR calibration and an eight-epoch JPEG benchmark with 6,000 training and 600 validation images. Calibrated OCR reached mean page F1 of 0.5713 versus 0.5305 for whole-page inference on 360 test receipts. The same receipt study appears in both formal bundles.

The CLI stage `all` runs the pilot baseline and receipts. The `full` stage runs the formal comparison. `python docguard.py --help` lists individual stages. The [smoke review](docs/history/REVIEW_CHECKLIST.md) and [change history](docs/history/CHANGELOG.md) document earlier checkpoints.
