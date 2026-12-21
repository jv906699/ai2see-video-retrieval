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



# Stage 2 — Multi-view Retrieval Experiment

## Setup
- Model: openai/clip-vit-base-patch32
- Device: NVIDIA Tesla T4 (CUDA)
- Videos: V1, V2, V3, V4
- Sampling: 2 FPS
- Unique timestamps: 480
- Embedding dimension: 512
- Views per timestamp: 3 (full, left, right)
- Baseline embeddings: 480
- Multi-view embeddings: 1,440

## Investigated failure: Q08

Query: Find the silver drink dispensers on a table near the gym bleachers.

The baseline returned V4 at 11.5 seconds, showing an unrelated hallway
scene. Inspection of the original footage identified the relevant gym
scene in V3.

Hypothesis: Global CLIP embeddings can underrepresent small objects when
the surrounding scene dominates the image. Regional crops may expose
localized visual details.

Multi-view retrieval returned V3 at 28.0 seconds. Visual inspection
supported this as an improvement for the investigated query.

## Results

| Query | Baseline | Multi-view |
|---|---|---|
| Q01 | V1, 47.0 s | V1, 47.0 s |
| Q02 | V2, 18.5 s | V2, 20.0 s |
| Q03 | V2, 35.5 s | V2, 37.5 s |
| Q04 | V1, 8.5 s | V1, 18.5 s |
| Q05 | V2, 56.5 s | V4, 47.5 s |
| Q06 | V1, 39.5 s | V1, 50.5 s |
| Q07 | V2, 55.0 s | V2, 55.0 s |
| Q08 | V4, 11.5 s | V3, 28.0 s |
| Q09 | V4, 21.0 s | V4, 0.0 s |
| Q10 | V3, 0.0 s | V3, 8.0 s |
| Q11 | V1, 4.0 s | V1, 58.5 s |
| Q12 | V3, 8.0 s | V3, 7.0 s |
| Q13 | V4, 58.0 s | V4, 58.0 s |

Q05 is a regression: the improved pipeline returns a different video.
Changed timestamps are not automatically improvements; relevance requires
visual inspection.

## Storage and indexing

| Metric | Baseline | Multi-view |
|---|---:|---:|
| Embeddings | 480 | 1,440 |
| FAISS index | 960.04 KB | 2,880.04 KB |
| Metadata | 34.79 KB | 132.95 KB |
| Indexing time | 366.432 s | 385.201 s |

Multi-view uses three times the FAISS storage. Indexing time increased
by approximately 5.1% in these runs.

## Search latency

Warm baseline ordinary-query latency was approximately 0.007–0.009 s.
Warm multi-view ordinary-query latency was approximately 0.012–0.014 s.
The first query includes model/runtime initialization overhead. Q05 uses
additional positive/negative scoring and took longer.

These are single-run observations, not statistical benchmarks.

## Automated tests

Two tests in tests/test_multiview_aggregation.py passed:
- Maximum-similarity aggregation across three views.
- Empty-group handling.

## Conclusion and limitations

Multi-view retrieval improved the investigated Q08 result, but Q05
regressed. Other timestamp changes require relevance review. The maximum
over views can favor a strong local crop without preserving full-scene
context. The method increases index storage and metadata.

The multi-view pipeline is retained as an experimental implementation.
The original Stage 1 baseline remains unchanged. No universal improvement
is claimed.
# Stage 3 — Rejection and Evidence Evaluation

## Setup

- Videos: V1–V4
- Queries: Q01–Q20
- Baseline: frozen CLIP ViT-B/32 retrieval
- Improved retrieval: full-frame, left-half and right-half views
- Rejection evaluation: Q14–Q20

## Why similarity thresholding was not adopted

A single CLIP similarity threshold was evaluated using Q14–Q17 as
the development subset and Q18–Q20 as the reporting holdout.

The scores overlapped. For example, missing-match Q14 scored 0.3141,
while genuine-match Q17 scored 0.2544. Missing-match Q18 scored 0.3084.

The selected threshold was 1.0 and produced balanced accuracy of 0.5
on both subsets, rejecting all examples. It was not useful.

## Positive-versus-counterfactual prompt experiment

Positive and counterfactual text prompts were compared on candidate
frames. The margins did not separate genuine and missing matches
reliably. Q14, a missing match, had a positive margin of +0.0107,
while genuine Q15 had a negative margin of -0.0273.

This approach was not adopted as a rejection rule.
Raw measurements are saved in `stage3_contrastive_scores.json`.

## Adopted evidence gate

The implemented rule is human-reviewed:

1. CLIP proposes candidate frames.
2. A reviewer inspects the visual evidence against the query.
3. Unsupported requests are labelled NOT_FOUND.
4. Supported requests retain FOUND with the reviewed video and timestamp.
5. Unannotated queries retain their original retrieval result.

This is not an autonomous rejection model.

## Q14–Q20 reviewed outcomes

| Query | Decision | Reviewed candidate |
|---|---|---|
| Q14 | NOT_FOUND | Gym scene, but no cyclist on the wooden floor observed |
| Q15 | FOUND | V1, 6.0 s — sign beside pale wall |
| Q16 | NOT_FOUND | Bus was light-coloured, not bright yellow |
| Q17 | FOUND | V1, 8.5 s — handbag, seated person and black bench |
| Q18 | NOT_FOUND | Yellow motorcycle helmet not observed |
| Q19 | FOUND, qualified | V4, 20.0 s — snack-table interaction; sunglasses uncertain |
| Q20 | NOT_FOUND | Red bicycle beside pink bench not observed |

Decisions are based on inspected visual samples and candidate frames,
not exhaustive frame-by-frame proof of absence. Q19 is qualified because
the sunglasses attribute could not be independently confirmed.

## Baseline and updated comparison

| System | Queries | FOUND | NOT_FOUND |
|---|---:|---:|---:|
| Baseline CLIP | 20 | 20 | 0 |
| Multi-view CLIP | 20 | 20 | 0 |
| Updated evidence gate | 20 | 16 | 4 |

The four rejected retrievals are Q14, Q16, Q18 and Q20.
Q15, Q17 and Q19 were retained.

Q01–Q13 were not independently ground-truth reviewed in Stage 3.
Consequently, full-dataset precision, recall and accuracy are not claimed.

The development subset was Q14–Q17 and the reporting holdout was
Q18–Q20. The holdout labels had already been provisionally inspected
during broader initial review, so this was not a fully blinded evaluation.

## Automated verification

Three tests in `tests/test_stage3_evidence_gate.py` passed:

- NOT_FOUND annotations reject retrieval results.
- FOUND annotations use reviewed video, timestamp and score.
- Unannotated retrieval results are preserved.

See `STAGE3_REJECTION_NOTES.md` for the full methodology and limitations.


# Stage 4
See STAGE4_REPORT.md and STAGE4_MEASUREMENTS.md for final index measurements, historical search benchmarks, methodology and limitations.
