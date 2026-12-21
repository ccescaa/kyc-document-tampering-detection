# Reproducing DocGuard formal01

Run commands from the repository root. The first two procedures inspect [published evidence](RESULTS.md#6-what-the-audit-established). The third generates new measurements.

## 1. Offline verification

Run these commands from the repository root with Python 3.12. Verification uses only the standard library.

| Task | Windows PowerShell | macOS/Linux (POSIX shell) |
|---|---|---|
| Verify published files | `py -3.12 verify_publication.py` | `python3.12 verify_publication.py` |
| Inspect the V2 summary | `Get-Content results/full_evaluation/v2_deduplicated/formal01/summary.csv -TotalCount 6` | `head -n 6 results/full_evaluation/v2_deduplicated/formal01/summary.csv` |

The verifier checks the manifest seal, V2 split separation, frozen policies, table hashes and image/mask pairing across 83,548 prediction records. It recomputes 28 paired mean F1 contrasts on positive samples. Clean crops count toward pairing only. No GPU, network or original images are required.

| Published material | Use |
|---|---|
| [Manifests](../results/full_evaluation/manifests/) | Keys, dimensions, tampered area, source hashes, grid, validation selection, exclusions and duplicates |
| [V1](../results/full_evaluation/v1_reproduction/formal01/) and [V2](../results/full_evaluation/v2_deduplicated/formal01/) | Training histories, model and data fingerprints, scores, controls and plots |
| [Comparison](../results/full_evaluation/comparison/formal01/) | Cross-protocol checks, all metrics and paired differences |
| [Historical runs](../results/experiment/LOG.md) and [smoke checks](https://github.com/ccescaa/kyc-document-tampering-detection/tree/1674e5a87ffb8ab5598ee83f26a22207c21a6d71/results/full_evaluation/smoke/review01/) | Pilot experiments, calibration and interruption checks. Keep these separate from formal scores. |

## 2. Statistical audit

After offline verification, run `python -m full_eval.audit_publication` with NumPy, PyYAML, OpenCV, LMDB, Pillow, filelock and requests installed. The audit reconstructs sampling and exclusions, checks stored configurations and histories, and replays per-image means, paired intervals and controls from the tables. It uses the project bootstrap implementation without opening source databases or running inference.

Both checks assess internal consistency. Independent reconstruction of pooled scores, oracle optima and validation maxima requires saved counts, maps or fresh predictions.

## 3. Full reproduction

Full training and inference require external data, pretrained weights and CUDA. The `docguard.py prepare` and `docguard.py audit` stages run no CUDA kernels, but both initialize the formal run logger. Working manifests, predictions and recovery files reside under `ROOT/runs/full_evaluation/`. New tables appear under `results/full_evaluation/<protocol>/<run-id>/`.

The [original formal01 snapshot](https://github.com/ccescaa/kyc-document-tampering-detection/tree/1674e5a87ffb8ab5598ee83f26a22207c21a6d71) preserves the original source paths and archived smoke outputs. Reconstructing the stored inference fingerprint requires CRLF for the original `benchmark.py`. The reorganized modules have new source fingerprints. Use fresh run IDs and a separate data root for new measurements. Keep the published manifests and results unchanged.

Run commands from the repository root. The CLI loads [V1](../configs/reproduction.yaml) and [V2](../configs/deduplicated.yaml) automatically. Use `python docguard.py full --help` to inspect formal options. For standalone baseline tools, use `python -m experiments.prepare_data --help`, `python -m experiments.run_baseline --help` and `python -m experiments.evaluate --help`. These legacy scripts assume Windows paths by default. The standalone evaluator uses `>= 0.5` by default, reports mean per-image F1 separately from `DT_F` (the harmonic mean of mean precision and recall), and subsamples large maps for AUC. Use [formal scoring](../full_eval/metrics.py) for V1 and V2 comparisons.

### Measured environment

Windows 11, Python 3.12.6, RTX 4060 Laptop GPU with 8 GB, driver 616.56, PyTorch 2.5.1+cu121 and torchvision 0.20.1+cu121. The [formal pins](../requirements-formal01.txt) describe direct packages observed on the machine. The [local environment freeze](../requirements.txt) is incomplete for the Kaggle notebooks. It omits `lmdb` and `segmentation-models-pytorch`. [Protocol metadata](../results/full_evaluation/v2_deduplicated/formal01/protocol.json) records the run.

The tests import OpenCV (`cv2`), NumPy, PyTorch and scikit-learn. Install the formal dependencies in the active environment before running pytest.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-formal01.txt
python -m pytest -q tests
python -c "import torch, cv2; print(torch.__version__, torch.cuda.is_available(), cv2.__version__)"
```

**Check the imported OpenCV binary.** The run recorded package metadata for opencv-python 4.11.0.86. The source environment also contains opencv-python-headless 4.10.0.84 and opencv-contrib-python 4.13.0.90. At publication the imported cv2 reported 4.13.0. Its Windows binary SHA-256 was `1417e23fbcc0eec64a38f633b3f6a46e6da8ea644e3b8885b7c0fd1fce46f864`. The original process did not log its binary hash. Avoid installing three overlapping providers just to match the package list. Check [JPEG quantization](../results/full_evaluation/v2_deduplicated/formal01/jpeg_checks.json) and the input_sha256 fields before interpreting small differences. No clean-machine training rerun is claimed.

### External inputs

Use a separate local data directory. The snapshot provides derived data and links to the original sources. Obtain source documents and pretrained files from their providers under their own terms. Raw images, receipt text, model binaries, caches, private development history and machine logs are outside this publication.

1. Extract [DocTamper](https://www.kaggle.com/datasets/dinmkeljiame/doctamper) TrainingSet into `ROOT/DocTamper/DocTamperV1-TrainingSet/data.mdb`. The prepare command can fetch TestingSet, FCD and SCD. The four LMDB counts are 120,000 / 30,000 / 2,000 / 18,000.
2. Place [Tampered-SROIE](https://www.kaggle.com/datasets/kylianronfleuxcorail/tampered-sroie) under `ROOT/sroie/{train,test}/` and `ROOT/sroie/sroie_{train,test}_1011.json`. Use the original folder names.
3. Check out [TruFor](https://github.com/grip-unina/TruFor/tree/ae54475df6f41a491d7615100feb19263dec13f7) at the recorded revision into `ROOT/TruFor`. Put the official checkpoint in `TruFor_train_test/pretrained_models/weights/trufor.pth.tar` within that checkout. Compare [model hashes](../results/full_evaluation/v2_deduplicated/formal01/models.json).
4. Save the [pinned ResNet34 encoder](https://huggingface.co/smp-hub/resnet34.imagenet/tree/7a57b34f723329ff020b3f8bc41771163c519d0c) at `ROOT/runs/benchmark_encoder/model.safetensors`. The loader checks its SHA-256. For independent training, start with a fresh data root without imported Kaggle checkpoints.

### Running the experiments

Use a fresh, non-shallow clone for new measurements. The logger must resolve both `HEAD` and its parent `HEAD^`. It requires `nvidia-smi` on `PATH` but does not check its exit status. All 14 distributions listed in [`environment()`](../full_eval/common.py#L81-L110) must have installed package metadata, even for `prepare` and `audit`. These requirements do not apply to offline verification.

Keep the published historical tables and create the full-page OCR caches separately. The receipt stage needs the archived baseline threshold. It does not require re-running the historical 500-image benchmark. Run the following from the repository root. Change the example root if necessary.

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

The OCR checks expect the same historical samples, model and scores. If they fail, investigate the input, checkpoint and library differences before using the results. The local manifest seal includes file metadata and may differ between installations. Compare sample hashes and keys directly. The public manifest directory is a reference to audit against.

After checking smoke outputs, start a new formal run with a distinct ID. A full run trains both U-Nets. The measured run took about 4 h 53 min with interruptions and pre-existing receipt caches. Rebuilding caches adds time.

```powershell
python docguard.py full --root $root --run-id formal02 --protocol both --approve-full
python docguard.py status --root $root --run-id formal02
python -m full_eval.crosscheck --root $root --run-id formal02
python -m full_eval.case_maps --root $root --run-id formal02
```

For an interrupted run repeat the same full command. The training state includes the sample order, RNGs, optimizer, scheduler and AMP scaler. Two recovery points are retained. Predictions are keyed by model, input and condition. Use `summarize` in place of `full` to replay intact caches with the same flags. Use a new run ID for changed settings. Published `crosscheck.json` includes the original local gallery hashes for provenance. The public case maps contain only label masks and score heatmaps.

## Reading individual records

- In `pages.csv` match by task, split, key, occurrence and condition. The model field identifies the two sides. Some original images also occur in the degradation grid. Row totals count evaluations.
- `summary.csv` uses `fixed` for primary thresholds and `reference` for historical alternatives. Use `group=all` for the headline scores. Oracle thresholds are diagnostic upper bounds.
- `clean_crops.csv` is separate from positive localization scores. `false_alarms.csv` reports both the pixel fraction and the fraction of crops with at least one flag.
- `paired_ci.csv` contains differences of per-image means. `drops.csv` uses original minus degraded. The change contrasts in the confidence interval table use degraded minus original.
- `ocr_pages.csv` and `ocr_ci.csv` refer to whole receipts. Development, holdout and test sets contain 50, 120 and 360 pages respectively. The test crop evaluation uses 351 eligible receipts.
