# DocGuard iteration log

These milestones were recorded during local development. The public branch packages the completed work in a single commit. Run evidence lives in `D:/DocGuard_data/runs/full_evaluation/logs/<run-id>/`. L01 through L18 are local milestone labels. Private development commits and machine logs are excluded.

| Milestone | Development stage | Change and reason |
|---|---|---|
| CP0 | L06 + f18365cb | L07 merges the peer's Kaggle notebook into an isolated branch. Preserve historical JPEG and receipt results. |
| CP1 | L07 | Introduce resumable archives, frozen input manifests, an independent hash audit, and a held-out-first alternative because the original split assigns identical image bytes to different roles. |
| CP2 | L08 | Add the two experiment protocols, mid-epoch checkpoint recovery, shared prediction cache, strict notebook thresholds, receipt verification, controls, statistics and plots. Keep smoke runs separate and block implicit formal execution. |
| CP2 checks | L09 | L10 rechecks thresholds against validation counts on resume. L11 separates epoch and attempt timers and exposes status. Both sets of smoke predictions were generated at L11. |
| CP3 verification | L11 | L12 adds an independent table and pairing audit, Markdown run notes and consistent cuDNN settings on restart. Both smoke runs replayed from cache at this revision. |
| CP3 review | L12 | Store the measured smoke evidence, audit and review checklist. Formal runs remain pending. |
| Formal launch | L13 | Run formal01 on both protocols after approval. Neither protocol uses smoke weights. |
| Formal scoring | L14 | Preserve repeated crops from notebook 01 using a 1-based occurrence number within a split and key. Same model inputs and thresholds. No resampling. |
| V1 results | L15 | Archive the reproduction tables, paired intervals, training metadata and plots. |
| V2 model | L16 | Record the independent training history, validation thresholds and low-battery pause. |
| Independent checks | L17 | Verify the recovery points and final weights, compare every evaluated input across protocols, recompute fixed mean F1 from the page tables and check the reported difference. |
| Formal completion | L17 | Archive V2 and the verified 28 comparisons across both protocols. Keep model weights, raw documents and example images on the local machine outside Git. |

See [reproduction instructions](../REPRODUCE.md) and the [experiment log](EXPERIMENT_LOG.md).
