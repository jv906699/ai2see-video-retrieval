# AI2SEE — Checkpoint 4 Report

## Objective
Extend semantic video retrieval to 24 public queries and improve repeated search.

## Final index
- Model: openai/clip-vit-base-patch32
- Device: NVIDIA Tesla T4 (CUDA)
- Videos: V1–V4
- Sampling: 2 FPS
- Indexed views: 1,440
- Unique timestamps: 480
- Views per timestamp: 3 (full, left, right)
- Embedding dimension: 512
- Index build time: 361.1803 seconds
- FAISS: 2,949,165 bytes
- Metadata: 136,142 bytes
- Total index: 3,085,637 bytes (2.943 MiB)

## Answers
24 queries: 19 FOUND and 5 NOT_FOUND.
Q01–Q20 preserved exactly from accepted Stage 3.
Q21: V2, 49.0 s.
Q22: V2, 20.0 s.
Q23: NOT_FOUND; complete requested sequence was not visually established.
Q24: V3, 53.0 s; evidence interpreted cautiously.

## Optimization
Bottleneck: repeated multi-view aggregation and query encoding.
Improvement: vectorized aggregation across three views and batched text encoding.

Historical previous-runtime measurements (Tesla T4, 24 queries):

| Metric | Baseline | Optimized |
|---|---:|---:|
| Warm median/query | 0.0116878 s | 0.0036081 s |
| Warm p95/query | 0.0182528 s | 0.0060411 s |
| Full-pass time | 0.314009 s mean | 0.1356501 s median |
| Cold CLI | 8.261 s | Not recorded |

Optimized full-pass times: 0.1356501, 0.1371571, 0.1328572 seconds.
Historical full-pass reduction: approximately 56.8%.

Protocol: one warm-up followed by three complete passes of 24 queries, with individual query timing. Warm latency excludes model and index initialization. Cold baseline includes process startup and initialization. GPU synchronization was used in the historical GPU benchmark. These are historical results, not newly measured in the current runtime.

Vectorized aggregation matched the original numerically (maximum difference 0.0); all 24 historical rankings matched. Batch encoding alone was slower and was not adopted independently.

## Failure analysis
See STAGE4_FAILURE_ANALYSES.md.

## Verification
Five automated tests passed.
Separate-collection generalization has not been independently demonstrated in this run.

## Limitations
- 2 FPS sampling may miss brief events.
- CLIP similarity alone does not establish event order.
- Regional crops can lose full-scene context.
- Q23 remains NOT_FOUND because complete evidence was not established.
- Human-reviewed rejection is not an autonomous absence detector.

## Reproduction

Index:
python main_multiview.py index --videos <VIDEO_DIR> --out <INDEX_DIR> --fps 2.0 --batch-size 32

Search:
python main_multiview.py search --index <INDEX_DIR> --queries <QUERIES_JSON> --out <ANSWERS_JSON>
