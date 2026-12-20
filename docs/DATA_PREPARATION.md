# Exploratory data preparation

This phase covers the exploratory analysis, structural verification, and initial preprocessing of the document tampering datasets used in the project (**DocTamper** and **Tampered-SROIE**).

---

## 1. Objectives
* Inspect the internal storage structure, key-value schemas, and image formats of the **DocTamper** LMDB archives.
* Analyze **Tampered-SROIE (tSROIE)** annotations and generate pixel-level tampering masks and image crops suitable for model training and evaluation.
* Establish clean, reproducible data pipelines in preparation for baseline modeling in Phase 2.

---

## 2. Deliverables & Notebooks

### [Notebook 01](../notebooks/01_doctamper_and_tsroie_preparation.ipynb) — DocTamper LMDB Analysis
* **Environment & Dependencies:** Configured LMDB reading support (`lmdb`, `numpy`, `cv2`/`PIL`) to parse read-only database environments.
* **Split Verification:** Audited the available dataset splits (`DocTamperV1-TrainingSet`, `DocTamperV1-TestingSet`, `DocTamperV1-FCD`, `DocTamperV1-SCD`).
* **Schema & Key-Value Decoding:** Inspected LMDB cursor entries and key naming conventions (e.g., `image-000000000`), checking sample counts and decoding examples into 512 × 512 × 3 arrays. Notebook 01 surveys up to 2,000 records per source with seed 0. The [formal scanner](../full_eval/data.py) separately samples with seed 42 and explicitly converts OpenCV BGR to RGB. See the [formal splits](DATA_AUDIT.md).

### T-SROIE masks and crops (later cells of notebook 01)
* **Annotation Parsing:** Extracted tampered region coordinates and segmentation polygons from the Tampered-SROIE dataset.
* **Binary Mask Generation:** Converted region annotations into pixel-level binary ground-truth masks highlighting manipulated areas on receipts/documents.
* **Patch & Crop Extraction:** Generated standardized image crops alongside their corresponding mask crops to handle varying document resolutions and preserve local tampering artifacts.

### TruFor smoke run

The file [Notebook 02](../notebooks/02_trufor_smoke_test.ipynb) contains the original four-image inference check and five additional images scored against their masks.
