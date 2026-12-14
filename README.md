# Do Document Tampering Detectors Generalize?

**DocGuard · Completed experiments · 14 December 2026**

[Findings and figures](docs/RESULTS.md) · [Methods and setup](docs/REPRODUCE.md) · [Data and splits](results/full_evaluation/manifests/) · [All comparisons](results/full_evaluation/comparison/formal01/head_to_head.csv) · [中文实验记录](docs/EXPERIMENT_LOG.md) · [数据审计](docs/DATA_AUDIT.md)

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
- The [smoke checks](docs/REVIEW_CHECKLIST.md), [iteration history](docs/CHANGELOG.md) and [pilot runs](results/experiment/LOG.md) document development separately. The project brief below preserves the original team plan. The completed comparison covers TruFor and U-Net. DINOv2 was outside this run.

---

## Original project brief and earlier experiments

A university computer vision project (2 people, 6 weeks). We test whether detectors of tampered text in document images still work when the data changes: new document sources, recompression, resizing and blur.

>A detector that scores well on the data it was built for can fail on a different kind of document or a re-saved image, and we measure how much, how fast, and why.

---

## 1. The idea

### The problem

People edit documents: they change an amount on a receipt, a date on an invoice, a number on a form. These edits are often invisible to the eye, because the forger replaces a few characters and the rest of the page looks untouched. Companies that process expense claims, insurance claims, loan applications and identity checks therefore want software that looks at the image of a document and answers two questions:

1. **Has it been edited?**
2. **Where?** 

### Why generalization is the real question

Published detectors report strong numbers on the dataset they were trained on. In practice, documents arrive from many sources, and almost every upload is re-compressed by a messaging app, an email client or a scanner. A detector can look excellent in the lab and fail in production for reasons that have nothing to do with tampering itself. For example, it may have learned that "this JPEG quality means fake", or "this layout means fake".

### What this project does

We do **not** try to build a new state-of-the-art detector. We build a controlled experiment around existing ones:

- take detectors of different kinds (a classical forensic model, a foundation-model model, a content-free baseline),
- evaluate them on data they were trained on and on data that differs in a known, controlled way,
- fix every decision (thresholds, preprocessing) in advance so the comparison is fair,
- explain the failures with evidence.

A careful measurement of *where and why detectors break* is a legitimate result even if the models perform badly.

### Research questions

| # | Question | How we test it |
|---|---|---|
| RQ1 | Does performance survive a change of **document source**? | DocTamper test set vs. its cross-source subsets (FCD, SCD) vs. T-SROIE receipts |
| RQ2 | Does it survive **degradation** (recompression, resize, blur)? | A grid of degraded copies of the test images |
| RQ3 | Is a model's score explained by a **shortcut** (compression traces, file properties, "just find text")? | Content-free baselines and controls |
| RQ4 | Does a threshold chosen on in-distribution data still work on shifted data? | One threshold per model, fixed on validation data and never changed |


---

## 2. Task definition

- **Input:** an image of a document (512x512 pixels in the main dataset).
- **Output:** a map with one value per pixel, "how likely is this pixel edited", plus one image-level score.
- **Ground truth:** a binary *mask*, white where text was really edited and black elsewhere.
- **Primary metric:** how well the predicted map overlaps the true mask (F1 and IoU, see section 5).

---

## 3. Data

### DocTamper (main dataset)

| Split | Size | Role |
|---|---|---|
| TrainingSet | 120,000 | Training |
| TestingSet | 30,000 | In-distribution test |
| FCD | 2,000 | Cross-source test  |
| SCD | 18,000 | Cross-source test  |

FCD and SCD as cross-domain test subsets. 
Everything below was measured on 2,000 random samples per split unless stated otherwise.

| Finding | Value |
|---|---|
| Image size | 512x512, all splits |
| Storage format | LMDB database; image bytes under `image-000000000`, masks under `label-000000000` (0-indexed), plus `num-samples` |
| Pristine (all-black mask) images | **0%** in every split |
| Tampered area, median | 0.73% (train), 0.72% (test), 3.11% (FCD), 0.58% (SCD) |
| Tampered area, 95th percentile | 8.6% (train), 4.1% (test), 7.8% (FCD), 2.7% (SCD) |
| JPEG quantization table | identical in all splits (mean 1.00, i.e. quality 100) |
| Mask values | mostly 0/255, some 0/1 (binarize with `mask > 0`) |
| Non-JPEG files | 26 of 2,000 sampled train images are PNG (excluded from training) |

### T-SROIE (unseen test set, never trained on)

- 986 receipts (626 in the `train` folder, 360 in `test`), JPEG at quality about 95 (quantization-table mean 5.77, identical for every file).
- Receipts are large (median about 812x1,700 pixels, up to 4961x7016).
- COCO-style annotations (4-point boxes). There are two categories: **category 2 is the tampered text** (about 0.96% of image area, about 6 boxes per receipt, boxes on numbers) and category 1 is all other text (about 21.6% of area, about 47 boxes per receipt). The dataset ships without a README, so this was established from area statistics and visual inspection.
- We cut each receipt into 512x512 crops at native resolution (no resizing, offsets multiples of 8 to keep the JPEG block grid): 963 receipts used, 23 skipped (too small), **5,152 crops** (3,383 tampered, 1,769 clean). The "clean" crops are untouched regions of tampered receipts, not truly pristine documents.

### What "no pristine images" means for the project

Every image in both datasets contains at least one edit. So:

- **Pixel-level metrics are primary.** The ~98% of untouched pixels, often untouched text in the same document, are a good set of negatives.
- **Image-level ROC-AUC and false-positive rate cannot be measured on DocTamper.** We report a detection rate only (share of tampered images flagged) and say so explicitly.
- **False alarms** are approximated by pixel-level precision, the rate of untouched pixels flagged, and the clean T-SROIE crops.
- Optionally, a small hand-made set of original/forged pairs gives true pristine documents.

---

## 4. Approach

### Models

| # | Model | What it represents |
|---|---|---|
| 1 | **TruFor** (pretrained, zero-shot; optionally briefly fine-tuned) | Forensic approach: low-level traces such as noise and compression inconsistencies. Trained on natural photos, so poor transfer to documents is plausible and would itself be a finding. |
| 2 | **DINOv2 (frozen) + small trained decoder** | Foundation-model approach: structure and semantics. Only the decoder is trained, with binary cross-entropy + Dice loss (needed because edited pixels are a tiny minority). |
| 3 | **Shortcut diagnostics** (content-free baselines) | Checks whether file-level or "text is present" cues explain scores. Since there is no pristine class, planned designs are: predicting which split an image came from using file-level and simple pixel statistics, and a baseline that marks all text blocks as tampered. |

### Fair-comparison rules

1. **One threshold per model**, chosen once on that model's own in-distribution validation set, then never changed for any other test set.
2. Validation data is separated from training data before any training.
3. Test sets are never used for training or threshold selection.
4. Degraded test sets are always made from the **original** images, never from an already degraded copy.
5. Original JPEG bytes are never re-encoded when exporting data (re-encoding destroys the traces forensic models rely on).
6. The same sampled keys (stored in a shared file with a fixed seed) are used by every experiment.

### Test conditions

| Axis | Conditions |
|---|---|
| Document source | DocTamper TestingSet (in-distribution), FCD, SCD, T-SROIE crops |
| Compression | JPEG recompression at quality 90, 80, 75 and 50 (the first three are in the range the DocTamper authors use for their own robustness tests) |
| Resolution | Downscale by 0.75 and 0.5, then resize back so masks stay aligned (masks use nearest-neighbour) |
| Blur | Gaussian blur at one or two strengths |
| Control | DocTamper test images recompressed once at quality 95, to separate the effect of T-SROIE's compression from its different source and tampering method |

The degradation grid is applied to a fixed 1,000-image subset of the test set to keep compute manageable.

### Metrics

- **Pixel level (primary):** F1 and IoU, both pooled over all pixels and averaged per image, plus pixel-level average precision. Accuracy is never used, because about 98% of pixels are untouched.
- **Stratification:** all pixel metrics are also reported by tampered-area bin (for example below 0.5%, 0.5 to 2%, above 2%), because FCD and SCD differ from training in region size as well as source.
- **Image level (secondary):** detection rate only on DocTamper; false-alarm estimates from clean T-SROIE crops, with the caveat above.
- **Calibration:** gap between "best possible threshold per image" (an upper bound, not a result) and the fixed validation threshold.

---

## 5. Plan and team split

| Week | Focus | Person A | Person B |
|---|---|---|---|
| 1 | Data feasibility and toolchain | DocTamper inspection, metric decision record | T-SROIE masks and crops, TruFor toolchain test |
| 2 | Pipeline | Sampling script, shared key files, raw export | Degradation grid; both write and test metrics code |
| 3 | Forensic baseline | TruFor inference on all conditions (validation first) | Scoring rules, thresholds from validation, metrics |
| 4 | Foundation model and diagnostics | Shortcut diagnostics | DINOv2 + decoder training |
| 5 | Full evaluation | Remaining runs, degradation curves | Master tables, calibration analysis |
| 6 | Analysis and writing | Failure gallery | Report, limitations, slides; both freeze the repo |


---


## 6. Reproduce the frozen TruFor baseline and full-page experiment

The original notebook filenames are historical. Notebook 01 (`01_doctamper_inspection.ipynb.ipynb`) contains DocTamper inspection and the T-SROIE crop generator. Notebook 02 (`02_tsroie_masks_and_crops.ipynb`) contains the nine-image TruFor smoke run. Use the scripts below for the measured experiments.

Install the CUDA PyTorch build for your GPU and the packages in `requirements-formal01.txt`. Set up the project data root with the official TruFor checkout and checkpoint, the DocTamper reference type files and both datasets. The measured run used [DocTamper on Kaggle](https://www.kaggle.com/datasets/dinmkeljiame/doctamper) and [Tampered-SROIE on Kaggle](https://www.kaggle.com/datasets/kylianronfleuxcorail/tampered-sroie).

    ROOT/DocTamper/DocTamperV1-{TrainingSet,TestingSet,FCD}/data.mdb
    ROOT/ref/tampering_types/DocTamperV1-{TestingSet,FCD}.pk
    ROOT/TruFor/TruFor_train_test/pretrained_models/weights/trufor.pth.tar
    ROOT/sroie/{train,test}/
    ROOT/sroie/sroie_{train,test}_1011.json

Run from the repository with a CUDA-enabled Python environment.

```powershell
python docguard.py all --root D:/DocGuard_data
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

Run `python docguard.py calibration --root D:/DocGuard_data` to reproduce the follow-up. The stage reads the original development and test page lists and frozen baseline threshold from `--out` (default `results/experiment`). It recreates any missing development histograms, fits one threshold per method on the original 50 development receipts, and freezes the threshold scan and new sample manifest before validation inference. The seed-1 sample excludes previously used receipts by filename and SHA-256 and contains 120 distinct images. Each receipt supplies one probability map per method for both operating thresholds. The [experiment log](results/experiment/LOG.md) records the outcome.

### Matched DocTamper benchmark

Use the CUDA-enabled environment described above. The benchmark needs the DocTamper TrainingSet LMDB for local U-Net training and the same 500-key TestingSet and FCD exports as the frozen baseline. If the test exports are missing, the existing sampler recreates them from the corresponding LMDBs and reference files. The [DocTamper Kaggle dataset](https://www.kaggle.com/datasets/dinmkeljiame/doctamper) provides the LMDBs. The baseline output directory supplies the frozen TruFor threshold and environment record.

```powershell
python docguard.py benchmark --root D:/DocGuard_data
```

The [Phase 2 notebook](https://github.com/ccescaa/kyc-document-tampering-detection/blob/fed9875a4787e625886ff30eae351b7ba5482954/phase2.ipynb) supplies the ResNet34 U-Net recipe. Sample 20,000 TrainingSet keys with seed 42, retain JPEGs and set aside the shuffled 2,000-key validation pool as in the notebook. Select 600 validation and 6,000 training images, checking SHA-256 against both test splits and all other selected images. Use 256-pixel training crops, batch BCE plus Dice, AdamW and a OneCycle schedule for eight epochs. Select the best checkpoint and a pixel threshold by pooled validation F1, preferring the higher threshold within an epoch and the earlier checkpoint across epochs when tied. The local reproduction records its own validation score. Install the benchmark dependency in `requirements-formal01.txt` and fetch the pinned ImageNet encoder from the Hugging Face Hub. For offline reuse, place its `model.safetensors` under `ROOT/runs/benchmark_encoder/`.

To use an existing U-Net, pass `--unet-checkpoint PATH` with a nearby `training_manifest.csv` (`split,key,sha256`) and a same-stem JSON recording the Phase 2 commit, architecture, fixed threshold and manifest and checkpoint SHA-256. The benchmark verifies those fields and checks the manifest for overlap. Use `--trufor-only` to populate the TruFor cache ahead of training.

Each model receives the same images and masks under raw, single RGB JPEG Q95 and single RGB JPEG Q75 conditions. Both encodes start from the original, use 4:2:0 chroma subsampling, and preserve pixel coordinates. This single-round setting differs from the official DocTamper multi-round grayscale compression protocol. No threshold is refit on test images. The benchmark writes per-page and pooled metrics and a JPEG robustness plot to `results/experiment/benchmark`. The paired intervals resample original image hashes within each split, retaining duplicate rows in the same cluster. Negative JPEG deltas indicate a drop from the original condition. Downloaded data, checkpoints, and the resumable prediction cache live under the data root.

The measured run is documented in the [experiment log](results/experiment/LOG.md#2026-12-05--matched-trufor-and-u-net-jpeg-robustness). [Benchmark summary](results/experiment/benchmark/summary.csv) · [JPEG robustness plot](results/experiment/benchmark/jpeg_robustness.png)

## 7. Known limitations and threats to validity

- **Subsets, not full data.** We use random subsets for compute reasons, and results are single-seed unless repeated.
- **No pristine class.** False-alarm behaviour on genuine documents is only approximated.
- **Domain shift is confounded.** T-SROIE differs from DocTamper in source, tampering method, JPEG quality (about 95 vs. 100), image scale and region size at the same time. The quality-95 control and the area stratification reduce, but do not remove, this.
- **FCD and SCD differ in tampered-region size**, so a score change there is not purely a document-source effect.
- **Masks are boxes**, so pixel-level scores measure overlap with boxes around edited text, not exact edited pixels.
- **TruFor was trained on natural photographs.** Weak zero-shot performance partly reflects the domain, not forensic detection in general.
- **"Clean" T-SROIE crops come from tampered receipts**, not pristine documents.

---



## 8. Team

<Francesca Maltoni>, <name 2>. Course: <Deep Learning for Computer Vision>, <Hong Kong University>.
