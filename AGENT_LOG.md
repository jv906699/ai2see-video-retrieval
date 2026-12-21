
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
