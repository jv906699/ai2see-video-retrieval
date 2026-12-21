# Stage 1 Experiments and Observations

## Baseline
- Model: openai/clip-vit-base-patch32
- Device: NVIDIA Tesla T4 (CUDA)
- Sampling rate: 2 frames per second
- Videos: 2
- Frames indexed: 240
- Embedding dimension: 512
- Similarity: cosine similarity using normalized CLIP embeddings and FAISS inner product.

## Retrieval results

| Query | Video | Timestamp |
|---|---|---:|
| Q01 | V1 | 47.0 s |
| Q02 | V2 | 18.5 s |
| Q03 | V2 | 35.5 s |
| Q04 | V1 | 8.5 s |
| Q05 | V2 | 56.5 s |

## Temporal query experiment

The initial CLIP similarity result for Q05 did not adequately satisfy the
temporal condition that the bus and bicycle should be gone.

A heuristic reranking strategy was tested:
- Retain the full-query similarity.
- Encode the positive scene description separately.
- Encode the objects that should no longer be visible as a negative description.
- Combine these signals using a weighted score.

The final heuristic score is:
0.5 * full_query_similarity + positive_similarity - 0.5 * negative_similarity

The resulting V2 frame at 56.5 seconds was visually inspected and showed
the pedestrian after the bus and bicycle had left the relevant scene.

This is a heuristic, not a formal temporal reasoning model. It is documented
as an experiment and should not be interpreted as guaranteed temporal
understanding.

## Performance observations

- Indexing time for the two supplied videos: 173.607 seconds.
- Total indexed frames: 240.
- Warm query latency after model initialization was approximately 0.007–0.032 seconds
  for the tested queries. First-query latency includes additional runtime overhead.
- The model is loaded separately by each CLI process.

## Limitations

- Sampling at 2 FPS can miss short events between sampled frames.
- CLIP similarity is not a dedicated temporal video understanding model.
- The Q05 reranking rule handles a specific natural-language pattern and is
  not a general solution for every temporal expression.
- Results should be evaluated on unseen videos and queries.
