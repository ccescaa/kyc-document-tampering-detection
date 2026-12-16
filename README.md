# Do Document Tampering Detectors Generalize?

**DocGuard · Completed experiments · 14 December 2026**

[Findings and figures](docs/RESULTS.md) · [Methods and setup](docs/REPRODUCE.md) · [Data and splits](results/full_evaluation/manifests/) · [All comparisons](results/full_evaluation/comparison/formal01/head_to_head.csv) · [Experiment log](docs/history/EXPERIMENT_LOG.md) · [Data audit](docs/DATA_AUDIT.md)

ResNet34 U-Net led on all three DocTamper test sources. TruFor led on edited receipt crops, with more false positive pixels on unedited regions. Recompressing the same images at JPEG Q75 reduced U-Net pooled F1 from 0.6651 to 0.1474.

| Held-out data | Samples | U-Net pooled F1 | TruFor pooled F1 |
|---|---:|---:|---:|
| DocTamper TestingSet | 4,000 | **0.6656** | 0.0914 |
| FCD | 2,000 | **0.5060** | 0.2636 |
| SCD | 3,000 | **0.5096** | 0.1117 |
| T-SROIE edited crops | 1,236 | 0.1565 | **0.5470** |

![Cross-source results](results/full_evaluation/v2_deduplicated/formal01/figures/domains.png)

### Inspect the evidence

- [V2 primary results](results/full_evaluation/v2_deduplicated/formal01/) use hash-disjoint training, validation and test roles. [V1 reproduction](results/full_evaluation/v1_reproduction/formal01/) uses the original sampling recipe with known overlap.
- [Model and scoring code](full_eval/) · [Configurations](configs/) · [Training history](results/full_evaluation/v2_deduplicated/formal01/training.csv) · [Paired intervals](results/full_evaluation/v2_deduplicated/formal01/paired_ci.csv) · [Original cases](results/full_evaluation/v2_deduplicated/formal01/maps_original.png) · [JPEG cases](results/full_evaluation/v2_deduplicated/formal01/maps_jpeg75.png)
- Run `python verify_publication.py` with Python 3.12 to check the published data and scores offline. For training use [the experiment environment](requirements-formal01.txt) and [reproduction steps](docs/REPRODUCE.md).
- The [smoke checks](docs/history/REVIEW_CHECKLIST.md), [iteration history](docs/history/CHANGELOG.md) and [pilot runs](results/experiment/LOG.md) document development separately. The [original project brief](docs/history/PROJECT_BRIEF.md) preserves the original team plan. The completed comparison covers TruFor and U-Net. DINOv2 was outside this run.

## Repository guide

| Location | Contents |
|---|---|
| [Notebooks](notebooks/) | Original exploration, [data preparation](docs/DATA_PREPARATION.md), TruFor checks and U-Net training |
| [Shared code](core/) | Detector, sampling, scoring and training utilities |
| [Experiments](experiments/) | Baseline, receipt calibration and JPEG benchmark |
| [Formal evaluation](full_eval/) | Data audit, training, inference, diagnostics and reporting |
| [Tests](tests/) | Run `python -m unittest discover -s tests` from the repository root |

Use `python docguard.py --help` to list stages. The historical `all` stage runs the baseline and receipt comparison. See the [reproduction guide](docs/REPRODUCE.md) for the formal `full` stage.

<a id="6-reproduce-the-frozen-trufor-baseline-and-full-page-experiment"></a>

## Reproduce the frozen TruFor baseline and full-page experiment

[Notebook 01](notebooks/01_doctamper_and_tsroie_preparation.ipynb) contains DocTamper inspection and the T-SROIE crop generator. [Notebook 02](notebooks/02_trufor_smoke_test.ipynb) contains the nine-image TruFor smoke run. Use the scripts below for the measured experiments.

Install the CUDA PyTorch build for your GPU and the packages in `requirements-formal01.txt`. Set up the project data root with the official TruFor checkout and checkpoint, the DocTamper reference type files and both datasets. The measured run used [DocTamper on Kaggle](https://www.kaggle.com/datasets/dinmkeljiame/doctamper) and [Tampered-SROIE on Kaggle](https://www.kaggle.com/datasets/kylianronfleuxcorail/tampered-sroie).

    ROOT/DocTamper/DocTamperV1-{TrainingSet,TestingSet,FCD}/data.mdb
    ROOT/ref/tampering_types/DocTamperV1-{TestingSet,FCD}.pk
    ROOT/TruFor/TruFor_train_test/pretrained_models/weights/trufor.pth.tar
    ROOT/sroie/{train,test}/
    ROOT/sroie/sroie_{train,test}_1011.json

Run from the repository root with a CUDA-enabled Python environment. Use the same separate output directory for all three commands below to preserve the published evidence.

```powershell
python docguard.py all --root D:/DocGuard_data --out D:/DocGuard_data/pilot_reproduction
```

Use `baseline` or `receipts` in place of `all` for an individual stage. The receipt stage reads the validation threshold in the selected output directory. Override `--out` to change the default `results/experiment`. Existing exported seed-0 manifests under `ROOT/subsets` are checked against the expected keys. Raw export preserves the source image bytes. Keep the same inputs and weights when resuming a run. For a changed dataset, checkpoint or inference configuration use a fresh data root.

**Baseline.** The first 20 selected test keys are checked against images, masks and predictions. The 200 training-split validation keys are sampled uniformly with seed 0. Choose the pixel threshold maximizing pooled validation F1, with ties resolved toward the higher threshold. TestingSet and FCD each use 500 seed-0 keys sampled proportionally by manipulation type with largest-remainder rounding. Summary rows report pooled-pixel and mean-page scores for all images and for edits covering less than 0.5% of the image. AP uses every distinct stored float16 score. Good, median and poor case panels are ranked by fixed-threshold F1.

**Receipts.** Select 50 sorted training-folder filenames with seed 0. Score complete native-coordinate pages, with category-2 polygons rasterized as the positive area. TruFor limits the long edge of the whole-page input to 2048 pixels. Grid inspection uses up to four 512-pixel tiles spread over the page using farthest-point selection. RapidOCR's text detector selects the same number of windows by greedily covering the most previously uncovered text-box centers, with grid fallback. Small images use edge padding without rescaling. Covered pixels average the whole prediction and the mean of overlapping local predictions. Uncovered pixels retain the whole-page score. Each method is charged the shared decode and full-page inference time, plus its own selection, local inference and fusion. One-time model loading, metric computation and writing files are excluded.

**Decision.** Compare mean per-page AP and mean fraction of annotated edit pixels inside the windows. When both improve on the 50 development pages, evaluate the identical configuration on every receipt in the independent test folder. The paired CSV and the two cases with the largest AP differences show when OCR selection helps or hurts. The decision file includes a 95% paired bootstrap interval from 5,000 resamples of receipts. Coverage is averaged over pages with edits. Whole-page inference covers the entire image.

---

### Measured results

See the [experiment log](results/experiment/LOG.md) for the run history and verification.

We fixed the pixel threshold at 0.146118 using 200 DocTamper validation images and verified the first 20 test images against their masks and predictions. The table reports per-page means.

| DocTamper subset | Images | Pixel AP | F1 | IoU |
| --- | ---: | ---: | ---: | ---: |
| TestingSet | 500 | 0.240 | 0.195 | 0.147 |
| TestingSet, edits under 0.5% of page | 187 | 0.105 | 0.068 | 0.048 |
| FCD | 500 | 0.296 | 0.217 | 0.161 |
| FCD, edits under 0.5% of page | 25 | 0.111 | 0.067 | 0.054 |

See the [DocTamper summary](results/experiment/baseline_summary.csv), [per-page scores](results/experiment/baseline_pages.csv) and [frozen threshold](results/experiment/threshold.json).

On 50 development receipts, OCR increased local coverage from 64.5% to 88.4% and mean per-page AP from 0.643 to 0.657 relative to grid selection. That triggered evaluation on all 360 T-SROIE test receipts with the same protocol.

| T-SROIE test method | Mean page AP | Mean page F1 | Local edit coverage | Mean seconds per page |
| --- | ---: | ---: | ---: | ---: |
| Whole page | 0.559 | 0.458 | | 4.38 |
| Whole page + grid windows | 0.577 | 0.379 | 59.0% | 4.81 |
| Whole page + OCR windows | 0.599 | 0.432 | 80.3% | 5.42 |

OCR improved mean page AP by 0.022 versus grid (95% paired bootstrap interval 0.015 to 0.029) and coverage by 21.3 percentage points (18.1 to 24.3), adding 0.61 seconds per page on average. AP rose on 246 test receipts and fell on 114. On X51007846360, OCR covered 75.2 additional percentage points of the edit area while AP fell by 0.344. Coverage measures where the model looked, and AP measures how well it ranked the edited pixels after fusion. Whole-page TruFor achieved the highest mean page F1 at the frozen threshold. These results support keeping OCR as a candidate selector and studying the score fusion and threshold on development pages.

See the [T-SROIE test summary](results/experiment/receipts_test_summary.csv), [paired page results](results/experiment/receipts_test_paired.csv), [paired intervals](results/experiment/decision.json) and [run environment](results/experiment/environment.json). Re-running the experiment generates local visual examples alongside the CSV files.

---

### Threshold calibration on fresh receipts

Run `python docguard.py calibration --root D:/DocGuard_data --out D:/DocGuard_data/pilot_reproduction` to reproduce the follow-up. The stage reads the original development and test page lists and frozen baseline threshold from `--out` (default `results/experiment`). It recreates any missing development histograms, fits one threshold per method on the original 50 development receipts, and freezes the threshold scan and new sample manifest before validation inference. The seed-1 sample excludes previously used receipts by filename and SHA-256 and contains 120 distinct images. Each receipt supplies one probability map per method for both operating thresholds. The [experiment log](results/experiment/LOG.md) records the outcome.

### Matched DocTamper benchmark

Use the CUDA-enabled environment described above. The benchmark needs the DocTamper TrainingSet LMDB for local U-Net training and the same 500-key TestingSet and FCD exports as the frozen baseline. If the test exports are missing, the existing sampler recreates them from the corresponding LMDBs and reference files. The [DocTamper Kaggle dataset](https://www.kaggle.com/datasets/dinmkeljiame/doctamper) provides the LMDBs. The baseline output directory supplies the frozen TruFor threshold and environment record.

```powershell
python docguard.py benchmark --root D:/DocGuard_data --out D:/DocGuard_data/pilot_reproduction
```

The [Phase 2 notebook](https://github.com/ccescaa/kyc-document-tampering-detection/blob/fed9875a4787e625886ff30eae351b7ba5482954/phase2.ipynb) supplies the ResNet34 U-Net recipe. Sample 20,000 TrainingSet keys with seed 42, retain JPEGs and set aside the shuffled 2,000-key validation pool as in the notebook. Select 600 validation and 6,000 training images, checking SHA-256 against both test splits and all other selected images. Use 256-pixel training crops, batch BCE plus Dice, AdamW and a OneCycle schedule for eight epochs. Select the best checkpoint and a pixel threshold by pooled validation F1, preferring the higher threshold within an epoch and the earlier checkpoint across epochs when tied. The local reproduction records its own validation score. Install the benchmark dependency in `requirements-formal01.txt` and fetch the pinned ImageNet encoder from the Hugging Face Hub. For offline reuse, place its `model.safetensors` under `ROOT/runs/benchmark_encoder/`.

To use an existing U-Net, pass `--unet-checkpoint PATH` with a nearby `training_manifest.csv` (`split,key,sha256`) and a same-stem JSON recording the Phase 2 commit, architecture, fixed threshold and manifest and checkpoint SHA-256. The benchmark verifies those fields and checks the manifest for overlap. Use `--trufor-only` to populate the TruFor cache ahead of training.

Each model receives the same images and masks under raw, single RGB JPEG Q95 and single RGB JPEG Q75 conditions. Both encodes start from the original, use 4:2:0 chroma subsampling, and preserve pixel coordinates. This single-round setting differs from the official DocTamper multi-round grayscale compression protocol. No threshold is refit on test images. The benchmark writes per-page and pooled metrics and a JPEG robustness plot to the `benchmark/` subdirectory of `--out`. The paired intervals resample original image hashes within each split, retaining duplicate rows in the same cluster. Negative JPEG deltas indicate a drop from the original condition. Downloaded data, checkpoints, and the resumable prediction cache live under the data root.

The measured run is documented in the [experiment log](results/experiment/LOG.md#2026-12-05--matched-trufor-and-u-net-jpeg-robustness). [Benchmark summary](results/experiment/benchmark/summary.csv) · [JPEG robustness plot](results/experiment/benchmark/jpeg_robustness.png)
