# Exploratory data preparation

[Notebook 01](../notebooks/01_doctamper_and_tsroie_preparation.ipynb) contains the original DocTamper inspection and Tampered-SROIE (T-SROIE) crop preparation. The [reproduction guide](REPRODUCE.md#external-inputs) lists the current external paths and dependencies.

## DocTamper

The notebook opened the TrainingSet, TestingSet, FCD and SCD LMDB databases in read-only mode. It inspected record counts, key formats such as `image-000000000` and matching `label-000000000`, and sample decodes into 512 × 512 × 3 arrays.

The exploratory survey sampled up to 2,000 records per source with seed 0. The [formal scanner](../full_eval/data.py) samples separately with seed 42 and explicitly converts OpenCV BGR to RGB. The [data audit](DATA_AUDIT.md) documents formal sample sizes and split membership. Example decodes establish no guarantee about unsampled records.

## T-SROIE

Notebook 01 rasterized only the first polygon of each category-2 annotation. The [formal mask generator](../full_eval/data.py#L178-L179) rasterizes every polygon in each such annotation. The masks can therefore differ for multi-polygon annotations. Preparation extracted matching 512 × 512 image and mask crops at native resolution. Crop offsets follow an eight-pixel grid. The [formal evaluation](RESULTS.md#from-data-to-frozen-predictions) preserves repeated draws and separates positive crops from clean regions of edited receipts.

## Subsequent experiments

[Notebook 02](../notebooks/02_trufor_smoke_test.ipynb) checked TruFor inference on four images and scored five additional images against their masks. [Notebook 03](../notebooks/03_doctamper_training_and_degradation.ipynb) records U-Net training and the degradation grid. The [pilot log](../results/experiment/LOG.md) covers the separate baseline and receipt experiments.
