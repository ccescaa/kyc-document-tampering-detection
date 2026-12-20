# Manifest for main

Recommended final tree for the `organize/formal01` PR against `origin/main` at `f18365cb63e94ce118afd9b4e0a35001a8f3b684`. This list includes the Phase 4 working-tree changes and this manifest. It contains 166 repository-relative files, including 115 evidence files. It describes the desired tree after merging, so the unchanged notebook requirements are included too.

## Review scope

- **Code and configuration.** Keep both verifiers, both test suites, both protocols and the independent notebook and formal environments. The [report](RESULTS.md#6-what-the-audit-established) distinguishes checked outputs from claims requiring local inputs. An offline pass does not certify training on a fresh machine.
- **Evidence.** Keep the complete 29-file pilot bundle because the formal loader and OCR checks read historical thresholds, identities and calibration records. Keep all 86 formal evidence files, including protocol-specific copies of common controls, in place for links, checksums and paired comparisons. Historical logs describe earlier observations. Some machine records are private.
- **Existing main content.** Replace the root paths `01_doctamper_inspection.ipynb.ipynb`, `02_tsroie_masks_and_crops.ipynb`, `03_doctamper_training_and_degradation.ipynb` and `PHASE1_DATA_PREPARATION.md` with the notebook and preparation paths below. The three notebooks match the original main blobs and contain embedded outputs. Review permissions before widening access to notebook images or sample IDs. File verification does not establish redistribution rights.

## Exclude from main

- `results/full_evaluation/smoke/`, including all 57 archived `review01` files, and any unreviewed runs, local audit folders or replay outputs. Historical smoke checks remain accessible at [1674e5a](https://github.com/ccescaa/kyc-document-tampering-detection/tree/1674e5a87ffb8ab5598ee83f26a22207c21a6d71/results/full_evaluation/smoke/review01/). A normal merge may retain those files in earlier commits. Use a squash merge if they must stay out of main’s new commit history.
- `local-only/1792385085.webp`, `local-only/dataset-phase1.ipynb`, `local-only/phase2-Training-DataLoader.ipynb`, all other personal drafts, `.DS_Store`, `env/`, `.venv/`, notebook checkpoints and Python caches.
- Raw LMDBs, receipts, annotations, download archives, external model repositories, model weights, training recovery points, prediction arrays, original-image galleries, event logs, credentials and machine-specific state. Keep them outside the checkout.

## Exact paths to retain

### Root (7)

```text
.gitattributes
.gitignore
README.md
docguard.py
requirements-formal01.txt
requirements.txt
verify_publication.py
```

### Configuration (2)

```text
configs/deduplicated.yaml
configs/reproduction.yaml
```

### Shared modules (5)

```text
core/__init__.py
core/detector.py
core/experiment_metrics.py
core/sampling.py
core/unet_training.py
```

### Historical and supporting experiments (7)

```text
experiments/__init__.py
experiments/benchmark.py
experiments/calibration.py
experiments/evaluate.py
experiments/prepare_data.py
experiments/receipts.py
experiments/run_baseline.py
```

### Formal evaluation and audit (16)

```text
full_eval/__init__.py
full_eval/analysis.py
full_eval/audit_publication.py
full_eval/case_maps.py
full_eval/cli.py
full_eval/common.py
full_eval/crosscheck.py
full_eval/data.py
full_eval/diagnostics.py
full_eval/download.py
full_eval/evidence.py
full_eval/inference.py
full_eval/metrics.py
full_eval/pipeline.py
full_eval/plots.py
full_eval/training.py
```

### Tests (2)

```text
tests/test_experiment.py
tests/test_full_eval.py
```

### Notebooks (3)

```text
notebooks/01_doctamper_and_tsroie_preparation.ipynb
notebooks/02_trufor_smoke_test.ipynb
notebooks/03_doctamper_training_and_degradation.ipynb
```

### Documentation (9)

```text
docs/DATA_AUDIT.md
docs/DATA_PREPARATION.md
docs/MAIN_MANIFEST.md
docs/REPRODUCE.md
docs/RESULTS.md
docs/history/CHANGELOG.md
docs/history/EXPERIMENT_LOG.md
docs/history/PROJECT_BRIEF.md
docs/history/REVIEW_CHECKLIST.md
```

### Pilot evidence (29)

```text
results/experiment/FCD_manifest.csv
results/experiment/LOG.md
results/experiment/TestingSet_manifest.csv
results/experiment/baseline_pages.csv
results/experiment/baseline_summary.csv
results/experiment/benchmark/jpeg_robustness.png
results/experiment/benchmark/pages.csv
results/experiment/benchmark/paired_changes.csv
results/experiment/benchmark/protocol.json
results/experiment/benchmark/summary.csv
results/experiment/benchmark/training_log.csv
results/experiment/benchmark/training_manifest.csv
results/experiment/calibration/decision.json
results/experiment/calibration/development_scan.csv
results/experiment/calibration/environment.json
results/experiment/calibration/frozen.json
results/experiment/calibration/manifest.csv
results/experiment/calibration/pages.csv
results/experiment/calibration/summary.csv
results/experiment/decision.json
results/experiment/environment.json
results/experiment/receipts_test_pages.csv
results/experiment/receipts_test_paired.csv
results/experiment/receipts_test_summary.csv
results/experiment/receipts_train_pages.csv
results/experiment/receipts_train_paired.csv
results/experiment/receipts_train_summary.csv
results/experiment/smoke20.csv
results/experiment/threshold.json
```

### Audit (2)

```text
results/full_evaluation/audit/b63a855df1ce5351/audit.json
results/full_evaluation/audit/b63a855df1ce5351/seal.json
```

### Data manifests (22)

```text
results/full_evaluation/manifests/duplicates.csv
results/full_evaluation/manifests/excluded_v2.csv
results/full_evaluation/manifests/receipts.csv
results/full_evaluation/manifests/receipts.json
results/full_evaluation/manifests/seal.json
results/full_evaluation/manifests/sources/FCD.csv
results/full_evaluation/manifests/sources/FCD.json
results/full_evaluation/manifests/sources/SCD.csv
results/full_evaluation/manifests/sources/SCD.json
results/full_evaluation/manifests/sources/TestingSet.csv
results/full_evaluation/manifests/sources/TestingSet.json
results/full_evaluation/manifests/sources/TrainingSet.csv
results/full_evaluation/manifests/sources/TrainingSet.json
results/full_evaluation/manifests/sroie_test.csv
results/full_evaluation/manifests/v1/grid_keys.json
results/full_evaluation/manifests/v1/manifest.csv
results/full_evaluation/manifests/v1/split_keys.json
results/full_evaluation/manifests/v1/validation_keys.json
results/full_evaluation/manifests/v2/grid_keys.json
results/full_evaluation/manifests/v2/manifest.csv
results/full_evaluation/manifests/v2/split_keys.json
results/full_evaluation/manifests/v2/validation_keys.json
```

### V1 reproduction (28)

```text
results/full_evaluation/v1_reproduction/formal01/all_text.csv
results/full_evaluation/v1_reproduction/formal01/all_text_pages.csv
results/full_evaluation/v1_reproduction/formal01/best.json
results/full_evaluation/v1_reproduction/formal01/cases.csv
results/full_evaluation/v1_reproduction/formal01/clean_crops.csv
results/full_evaluation/v1_reproduction/formal01/drops.csv
results/full_evaluation/v1_reproduction/formal01/false_alarms.csv
results/full_evaluation/v1_reproduction/formal01/figures/area.png
results/full_evaluation/v1_reproduction/formal01/figures/domains.png
results/full_evaluation/v1_reproduction/formal01/figures/jpeg.png
results/full_evaluation/v1_reproduction/formal01/figures/ocr.png
results/full_evaluation/v1_reproduction/formal01/figures/resize_blur.png
results/full_evaluation/v1_reproduction/formal01/frozen.json
results/full_evaluation/v1_reproduction/formal01/jpeg_checks.json
results/full_evaluation/v1_reproduction/formal01/models.json
results/full_evaluation/v1_reproduction/formal01/ocr.csv
results/full_evaluation/v1_reproduction/formal01/ocr_ci.csv
results/full_evaluation/v1_reproduction/formal01/ocr_development_scan.csv
results/full_evaluation/v1_reproduction/formal01/ocr_pages.csv
results/full_evaluation/v1_reproduction/formal01/pages.csv
results/full_evaluation/v1_reproduction/formal01/paired_ci.csv
results/full_evaluation/v1_reproduction/formal01/protocol.json
results/full_evaluation/v1_reproduction/formal01/selected_keys.json
results/full_evaluation/v1_reproduction/formal01/source_classifier.json
results/full_evaluation/v1_reproduction/formal01/source_predictions.csv
results/full_evaluation/v1_reproduction/formal01/summary.csv
results/full_evaluation/v1_reproduction/formal01/training.csv
results/full_evaluation/v1_reproduction/formal01/verified.json
```

### V2 primary (30)

```text
results/full_evaluation/v2_deduplicated/formal01/all_text.csv
results/full_evaluation/v2_deduplicated/formal01/all_text_pages.csv
results/full_evaluation/v2_deduplicated/formal01/best.json
results/full_evaluation/v2_deduplicated/formal01/cases.csv
results/full_evaluation/v2_deduplicated/formal01/clean_crops.csv
results/full_evaluation/v2_deduplicated/formal01/drops.csv
results/full_evaluation/v2_deduplicated/formal01/false_alarms.csv
results/full_evaluation/v2_deduplicated/formal01/figures/area.png
results/full_evaluation/v2_deduplicated/formal01/figures/domains.png
results/full_evaluation/v2_deduplicated/formal01/figures/jpeg.png
results/full_evaluation/v2_deduplicated/formal01/figures/ocr.png
results/full_evaluation/v2_deduplicated/formal01/figures/resize_blur.png
results/full_evaluation/v2_deduplicated/formal01/frozen.json
results/full_evaluation/v2_deduplicated/formal01/jpeg_checks.json
results/full_evaluation/v2_deduplicated/formal01/maps_jpeg75.png
results/full_evaluation/v2_deduplicated/formal01/maps_original.png
results/full_evaluation/v2_deduplicated/formal01/models.json
results/full_evaluation/v2_deduplicated/formal01/ocr.csv
results/full_evaluation/v2_deduplicated/formal01/ocr_ci.csv
results/full_evaluation/v2_deduplicated/formal01/ocr_development_scan.csv
results/full_evaluation/v2_deduplicated/formal01/ocr_pages.csv
results/full_evaluation/v2_deduplicated/formal01/pages.csv
results/full_evaluation/v2_deduplicated/formal01/paired_ci.csv
results/full_evaluation/v2_deduplicated/formal01/protocol.json
results/full_evaluation/v2_deduplicated/formal01/selected_keys.json
results/full_evaluation/v2_deduplicated/formal01/source_classifier.json
results/full_evaluation/v2_deduplicated/formal01/source_predictions.csv
results/full_evaluation/v2_deduplicated/formal01/summary.csv
results/full_evaluation/v2_deduplicated/formal01/training.csv
results/full_evaluation/v2_deduplicated/formal01/verified.json
```

### Protocol comparison (4)

```text
results/full_evaluation/comparison/formal01/crosscheck.json
results/full_evaluation/comparison/formal01/head_to_head.csv
results/full_evaluation/comparison/formal01/protocols.csv
results/full_evaluation/comparison/formal01/sources.json
```
