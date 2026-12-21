# DocGuard change history

CP denotes a development checkpoint. L01–L18 are local milestone labels, distinct from Git revisions and run IDs. The table records the steps leading to `formal01`. Local event logs under `ROOT/runs/full_evaluation/logs/<run-id>/` are outside the published evidence.

| Checkpoint or stage | Local milestone | Change |
|---|---|---|
| CP0 · Notebook integration | L06–L07 | Integrated the Kaggle notebook from revision `f18365cb` and preserved the JPEG and receipt pilots. |
| CP1 · Data integrity | L07–L08 | Added resumable downloads, sealed manifests and a test-first split after detecting identical image bytes across roles. |
| CP2 · Evaluation | L08–L09 | Added both protocols, mid-epoch recovery, prediction caching, strict grid thresholds, receipt checks, controls and plots. Separated smoke runs from formal execution. |
| CP2 · Recovery | L10–L11 | Rechecked validation counts on resume, separated epoch and attempt timing, and added status reporting. Both smoke runs generated predictions at L11. |
| CP3 · Review | L12 | Added pairing checks, run notes and consistent cuDNN restart settings. Replayed both smoke runs from cache and recorded the [review checklist](REVIEW_CHECKLIST.md). |
| Formal launch | L13 | Started both protocols with independent training and the reviewed data seal. |
| Scoring | L14 | Added 1-based occurrence numbers within each split and key to preserve repeated crop draws. Inputs, thresholds and sampling stayed fixed. |
| V1 results | L15 | Archived training metadata, tables, intervals and plots. |
| V2 training | L16 | Recorded training history, validation thresholds and the low-battery pause. |
| Verification and completion | L17 | Checked recovery points, weights and matched inputs. Recomputed mean F1 differences and archived V2 with all 28 comparisons. |

[Experiment log](EXPERIMENT_LOG.md) · [Reproduction guide](../REPRODUCE.md)
