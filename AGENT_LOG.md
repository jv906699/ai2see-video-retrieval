
# AI Assistance Log — Stage 1

## Instruction
Implement a reproducible CLIP-based semantic video retrieval baseline.

## Check
Verified 240 frame embeddings, each with 512 dimensions.
Reloaded the saved FAISS index and metadata in a separate process.

## Decision
Used 2 FPS sampling. Tested positive/negative reranking for
the temporal exclusion query Q05 and visually verified the result.

# Stage 2 — AI Assistance and Engineering Log

## Investigation
Evaluated the frozen baseline on four videos and 13 queries.
Investigated Q08, where the baseline retrieved a hallway scene
instead of the gym scene containing the silver drink dispensers.

## Hypothesis
Global image embeddings may underrepresent small localized objects.
Adding left- and right-half crops may expose relevant regional details.

## Implementation
Added MultiViewVideoIndexer and a separate main_multiview.py.
Each sampled timestamp produces full-frame, left-half and right-half views.
The search pipeline groups views by video and timestamp and uses maximum
cosine similarity across the views.

## Verification
- Python compilation passed.
- Both CLI help commands were checked.
- Multi-view index contains 1,440 views across 480 timestamps.
- All 13 queries completed on both indexes.
- Two automated aggregation tests passed.
- Before/after retrieval frames were assembled for visual inspection.

## Findings
Q08 changed from V4 at 11.5 seconds to V3 at 28.0 seconds.
Q05 regressed from V2 at 56.5 seconds to V4 at 47.5 seconds.
Other changed timestamps require relevance review.

## Trade-offs
FAISS index: 960.04 KB baseline vs 2,880.04 KB multi-view.
Metadata: 34.79 KB baseline vs 132.95 KB multi-view.
Indexing: 366.432 seconds baseline vs 385.201 seconds multi-view.

## Decision
Retain the original baseline unchanged. Keep multi-view as a separate
experimental implementation and report both improvements and regressions.
# Stage 3 — AI Assistance and Engineering Log

## Investigation

Extended evaluation to Q14–Q20, using the four supplied videos and
the existing baseline and multiview retrieval indexes.

Saved the original baseline and multiview results for all 20 queries
before applying rejection decisions.

## Rejection experiments

Evaluated a single CLIP similarity threshold. Scores overlapped between
genuine and missing-match examples, and the selected threshold rejected
all examples. The threshold was not adopted.

Evaluated positive-versus-counterfactual prompt margins. These also
failed to separate the reviewed examples reliably.

## Engineering decision

Implemented a human-reviewed visual evidence gate in `main_stage3.py`.
The gate applies explicit annotations and preserves unannotated results.
It is intentionally documented as human-in-the-loop rather than an
autonomous CLIP rejection classifier.

## Evidence review

- Q14: NOT_FOUND.
- Q15: FOUND, V1 at 6.0 seconds; verified score 0.2281.
- Q16: NOT_FOUND.
- Q17: FOUND, V1 at 8.5 seconds.
- Q18: NOT_FOUND.
- Q19: FOUND, V4 at 20.0 seconds; sunglasses detail uncertain.
- Q20: NOT_FOUND.

Visual decisions are based on inspected samples, not exhaustive
frame-by-frame proof of absence. The holdout was not fully blinded.

## Verification

- Generated 20 updated query results.
- Confirmed Q01–Q13 are unchanged from multiview results.
- Confirmed 16 FOUND and 4 NOT_FOUND.
- Three tests in `tests/test_stage3_evidence_gate.py` passed.
- Saved rejection notes and the three-system comparison report.

## Limitations

The current rejection gate requires human review. Similarity thresholding
and the tested prompt-margin approach were not sufficiently reliable.
No full-dataset accuracy claim is made because Q01–Q13 lack independent
Stage 3 ground-truth review.


# Stage 4 — AI Assistance Log

Record time: 2026-12-21 19:18:50 IST

## Decisions
- Reviewed the Checkpoint 4 requirements.
- Accepted vectorized multi-view aggregation after historical numerical equivalence testing (maximum difference 0.0).
- Accepted batched query encoding only as part of the combined optimization; batch encoding alone was slower.
- Retained the human-reviewed evidence gate because threshold and contrastive experiments did not reliably separate genuine and missing matches.
- Preserved Q01–Q20 exactly from Stage 3.
- Added Q21, Q22 and Q24 using retrieved candidates and visual evidence.
- Changed Q23 to NOT_FOUND because the complete requested sequence was not supported.
- Documented Q05 as a multi-view regression rather than claiming every ranking change is an improvement.

## Verification
- 1,440 indexed views across 480 timestamps.
- Index build time: 361.1803 seconds.
- All 24 answer IDs validated.
- Five automated tests passed.
- Historical optimization timings are explicitly disclosed as historical.

