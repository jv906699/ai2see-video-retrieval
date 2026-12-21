
# Changelog

## Stage 1 — Initial implementation

- Added CLIP ViT-B/32 image and text encoder.
- Implemented configurable video frame sampling.
- Generated normalized image embeddings.
- Added FAISS indexing.
- Persisted index and metadata.
- Implemented natural-language semantic retrieval.
- Added experimental positive/negative reranking.
- Generated answer JSON and contact sheet.
- Visually verified retrieval results.


## Stage 2 — Multi-view retrieval

- Preserved the original Stage 1 main.py baseline.
- Added src/multiview_indexer.py for full-frame and left/right crop embeddings.
- Added main_multiview.py with compatible index and search CLI commands.
- Indexed four videos at 2 FPS, producing 480 timestamps and 1,440 views.
- Investigated Q08 and documented the V4-to-V3 retrieval improvement.
- Evaluated all 13 queries against baseline and multi-view indexes.
- Added automated tests for multi-view score aggregation.
- Generated outputs/stage2_before_after_comparison.jpg.
- Documented the Q05 regression, storage overhead and indexing-time trade-off.
## Stage 3 — Rejection and evidence evaluation

- Added `main_stage3.py` to apply reviewed evidence annotations.
- Added `stage3_evidence_annotations.json` for Q14–Q20.
- Generated `stage3_updated_all_20.json`.
- Corrected Q15 to the reviewed V1 candidate at 6.0 seconds, with score 0.2281.
- Rejected Q14, Q16, Q18 and Q20 as NOT_FOUND.
- Retained Q15, Q17 and Q19 as FOUND, with Q19's attribute uncertainty documented.
- Evaluated a single CLIP similarity threshold; results did not separate the classes.
- Evaluated positive-versus-counterfactual prompt margins; results were not reliable.
- Adopted a transparent human-reviewed evidence gate rather than claiming autonomous rejection.
- Added `STAGE3_REJECTION_NOTES.md` and `STAGE3_COMPARISON.md`.
- Added three evidence-gate unit tests; all passed.
- Confirmed Q01–Q13 remain unchanged from the original multiview results.


## Stage 4
- Added 24-query answers.json.
- Built the final 1,440-view multiview index.
- Added Stage 4 report, measurements, failure analyses and AI log.
