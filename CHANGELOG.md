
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
