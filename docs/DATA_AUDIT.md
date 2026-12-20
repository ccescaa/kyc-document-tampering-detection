# DocGuard data audit · 2026-12-14

The local run `data01` reconstructed the sampling order from our teammate’s [Notebook 03](https://github.com/ccescaa/kyc-document-tampering-detection/blob/f18365cb63e94ce118afd9b4e0a35001a8f3b684/03_doctamper_training_and_degradation.ipynb). Without the original Kaggle outputs, we cannot confirm that the manifests match byte for byte.

## Findings

In V1, training and TestingSet shared 157 original image hashes. Validation and TestingSet shared 27. The fixed grid of 1,000 images for degradation tests contained 998 distinct original image hashes. Of these, 42 also appeared in training and 8 in the validation pool. These groups may overlap, so their counts should not be added. Use V1 only for reproduction and V2 for the primary comparison.

| Split | V1 rows | V1 unique originals | V2 rows | V2 unique originals |
|---|---:|---:|---:|---:|
| Train | 17,675 | 17,150 | 16,883 | 16,883 |
| Validation | 2,000 | 1,993 | 1,966 | 1,966 |
| TestingSet | 4,000 | 3,961 | 4,000 | 3,961 |
| FCD | 2,000 | 1,945 | 2,000 | 1,945 |
| SCD | 3,000 | 2,996 | 3,000 | 2,996 |

In V1, training and the validation pool shared 110 original image hashes, including 58 among the first 1,000 rows used for model selection. V2 retained every test row, then kept the first occurrence of each remaining image in manifest order, processing validation before training. V2 excluded 792 training rows and 34 validation rows. Training and validation share no original image SHA-256 hashes with each other or with any test source. The test manifests match row for row across protocols.

All 98 duplicate test rows still contribute to scoring. Interval estimation resamples entire groups defined by original image hash. Across all sampled DocTamper records, duplicate images always had identical mask bytes. The check detects byte-identical images only. Re-encoding or other transformations may leave near-duplicates undetected.

## Reconstructing the samples

1. Initialize Python’s `Random(42)` separately for each DocTamper LMDB and sample 20,000 TrainingSet, 4,000 TestingSet, 2,000 FCD and 3,000 SCD keys. Decode the sampled records, check dimensions, verify that each mask contains both positive and negative pixels, and compute SHA-256 hashes of the original image and annotation bytes. The audit checked each database’s record count and first and last keys without decoding all 170,000 images.
2. Exclude 325 non-JPEG images from the training pool. The notebook uses pandas with seed 42. The formal code reproduces that selection with NumPy `RandomState(42).choice` without replacement to select 2,000 validation candidates. Take the first 1,000 in original manifest order for validation. The historical log reports a separate pandas check. Its output is unavailable. The [offline audit](RESULTS.md#6-what-the-audit-established) verifies the NumPy selection against the published membership and order.
3. Use NumPy’s `default_rng(0)` to draw 1,000 images without replacement from TestingSet in original manifest order, then sort the selection. Do not sort TestingSet by key before sampling. Only 17 IDs overlap with the earlier stratified sample of 500 test images.
4. For T-SROIE, follow Notebook 01 and use a single random stream for train and then test. Extract 512×512 crops at native resolution on an 8-pixel grid. Retain only test crops. Each receipt contributes up to 4 positive crops with at least 100 edited pixels each and 2 negative crops with 0 edited pixels. The 986 receipts had 986 distinct original image hashes. Of 360 test receipts, 351 met the size requirements, yielding 1,236 positive and 651 negative crops. Negative crops estimate false alarms in unedited regions only. They cannot represent genuine, unaltered documents.
5. The earlier full-page study and the new crop study use different units for inference and evaluation. Report the earlier cohorts separately (50 development, 120 independent validation and 360 test receipts). Only independent DocTamper validation data determine the formal V2 thresholds.

## Supporting files

The [published manifests](../results/full_evaluation/manifests/) include sample IDs, sources, tampered areas, hashes, exclusions and original verification files for both protocols.

- [Audit results](../results/full_evaluation/audit/b63a855df1ce5351/audit.json) and [file checksums](../results/full_evaluation/audit/b63a855df1ce5351/seal.json).
- The data root is `D:/DocGuard_data/runs/full_evaluation/`. The file `manifests/duplicates.csv` lists all 1,674 rows in duplicate groups. The file `manifests/excluded_v2.csv` pairs each of the 826 excluded samples with its retained counterpart. The two counts measure different populations.
- Both `manifests/v1/` and `manifests/v2/` contain `manifest`, `split_keys`, `grid_keys` and `validation_keys`. The file `sroie_test.csv` records receipt IDs, coordinates, mask hashes and hashes of decoded RGB crops.
- The original operator reported that all three additional database downloads passed ZIP member CRC, length and LMDB checks. Each archive’s download URL, archive hash and extracted file hash are recorded locally in `downloads/<split>/source.json`. These download receipts are outside the publication.
- The SHA-256 of the full manifest seal is `b63a855df1ce5351f95c519c0d63a05d55f52000d4f6f50a2d166bcf44b458ce`. Both `grid_keys` files have SHA-256 `42e4b90733662ef04e8bd4923eaecd90bd57ceee9da1f969b7a23e48e65dd9d7`.
