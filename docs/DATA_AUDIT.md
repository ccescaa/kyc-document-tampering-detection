# DocGuard data audit · 14 December 2026

Run `data01` reconstructed sampling from [Notebook 03](../notebooks/03_doctamper_training_and_degradation.ipynb). The original Kaggle exports are unavailable for byte-level comparison. V1 preserves historical overlap. V2 supplies the primary results.

## Counting units

A **row** identifies a source database and key. A **distinct hash** counts one SHA-256 value of the original encoded image bytes. An **overlap** counts distinct hashes shared by two roles. Multiple keys can share one hash.

| Split | V1 rows | V1 distinct hashes | V2 rows | V2 distinct hashes |
|---|---:|---:|---:|---:|
| Train | 17,675 | 17,150 | 16,883 | 16,883 |
| Validation pool | 2,000 | 1,993 | 1,966 | 1,966 |
| TestingSet | 4,000 | 3,961 | 4,000 | 3,961 |
| FCD | 2,000 | 1,945 | 2,000 | 1,945 |
| SCD | 3,000 | 2,996 | 3,000 | 2,996 |

## Findings

- **V1.** Training shared 157 hashes with TestingSet and 110 with the validation pool. Of the latter, 58 appeared in the 1,000 validation rows used for selection. The validation pool shared 27 hashes with TestingSet.
- **Robustness grid.** The 1,000 TestingSet rows contain 998 distinct hashes. Of these, 42 occur in V1 training and eight in its validation pool. These groups may overlap.
- **V2.** All test rows and test receipt hashes took priority, followed by validation and then training in manifest order. Removing 34 validation rows and 792 training rows left no shared hashes across roles. Both protocols used the first 1,000 retained validation rows.
- **Within-source repeats.** TestingSet, FCD and SCD contain 39, 55 and four rows beyond the first row per hash, respectively. All 98 remain in scoring. The bootstrap groups them by hash. Repeated DocTamper images had identical mask bytes. Re-encodings and related templates can evade exact matching.

## Reconstructing the samples

1. Initialize Python’s `Random(42)` separately for each DocTamper LMDB and sample 20,000 TrainingSet, 4,000 TestingSet, 2,000 FCD and 3,000 SCD keys. Decode the sampled records, check dimensions, verify that each mask contains both positive and negative pixels, and compute SHA-256 hashes of the original image and annotation bytes. The audit checked each database’s record count and first and last keys without decoding all 170,000 images.
2. Exclude 325 non-JPEG images from the training pool. The notebook uses pandas with seed 42. The formal code reproduces that selection with NumPy `RandomState(42).choice` without replacement to select 2,000 validation candidates. Take the first 1,000 in original manifest order for validation. The historical log reports a separate pandas check. Its output is unavailable. The [offline audit](RESULTS.md#6-what-the-audit-established) verifies the NumPy selection against the published membership and order.
3. Use NumPy’s `default_rng(0)` to draw 1,000 rows without replacement from TestingSet in original manifest order, then sort the selection. Do not sort TestingSet by key before sampling. Only 17 IDs overlap with the earlier stratified sample of 500 test images.
4. For T-SROIE, follow [Notebook 01](../notebooks/01_doctamper_and_tsroie_preparation.ipynb) and use a single random stream for train and then test. Extract 512×512 crops at native resolution on an 8-pixel grid. Retain only test crops. Each receipt contributes up to 4 positive crops with at least 100 edited pixels each and 2 negative crops with 0 edited pixels. The 986 receipts had 986 distinct original image hashes. Of 360 test receipts, 351 met the size requirements, yielding 1,236 positive and 651 clean crop draws. Negative crops estimate false alarms in unedited regions only. They cannot represent genuine, unaltered documents.
5. The earlier full-page study and the new crop study use different units for inference and evaluation. Report the earlier cohorts separately (50 development, 120 holdout and 360 test receipts). Only independent DocTamper validation data determine the formal V2 thresholds.

## Supporting files

The [published manifests](../results/full_evaluation/manifests/) include sample IDs, sources, tampered areas, hashes, exclusions and original verification files for both protocols.

- [Audit results](../results/full_evaluation/audit/b63a855df1ce5351/audit.json) and [file checksums](../results/full_evaluation/audit/b63a855df1ce5351/seal.json).

- [Duplicate inventory](../results/full_evaluation/manifests/duplicates.csv) includes all 1,674 rows in repeated-hash groups, including retained rows. [V2 exclusions](../results/full_evaluation/manifests/excluded_v2.csv) links 826 removed rows to retained counterparts. The 325 non-JPEG exclusions are separate. V1 records 29,000 sampled rows including non-JPEG entries. V2 contains 27,849 retained rows.
- Both `manifests/v1/` and `manifests/v2/` contain `manifest`, `split_keys`, `grid_keys` and `validation_keys`. The file `sroie_test.csv` records receipt IDs, coordinates, mask hashes and hashes of decoded RGB crops.
- Historical records indicate that all three additional database downloads passed ZIP member CRC, length and LMDB checks. Each archive’s download URL, archive hash and extracted file hash are recorded locally in `downloads/<split>/source.json`. These download receipts are outside the publication.
- The SHA-256 of the full manifest seal is `b63a855df1ce5351f95c519c0d63a05d55f52000d4f6f50a2d166bcf44b458ce`. Both `grid_keys` files have SHA-256 `42e4b90733662ef04e8bd4923eaecd90bd57ceee9da1f969b7a23e48e65dd9d7`.
