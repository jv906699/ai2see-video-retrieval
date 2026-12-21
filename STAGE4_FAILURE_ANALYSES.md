# Stage 4 — Timestamped Failure Analyses

Record time: 2026-12-21 19:18:50 IST

## Failure 1 — Q23: Incomplete temporal evidence

- Retrieved candidate: V1 at 58.0 seconds.
- Score: 0.2448.
- Failure: The complete sequence of bending over a black bag and subsequently standing upright with the bag on the shoulder at the snack table was not visually established.
- Decision: NOT_FOUND.
- Reason: Partial evidence is insufficient to establish the requested event sequence.
- Limitation: This does not prove the event is absent from every frame.
- Follow-up: Inspect consecutive frames and apply temporal verification.

## Failure 2 — Q05: Multi-view retrieval regression

- Record time: 2026-12-21 19:18:50 IST
- Earlier baseline: V2 at 56.5 seconds.
- Multi-view candidate: V4 at 47.5 seconds.
- Failure: The multi-view result changed to a different video and did not preserve the earlier visually supported temporal-exclusion result.
- Impact: Maximum similarity across regional crops can prioritize local similarity over scene context.
- Decision: Retain multi-view as an experimental implementation and preserve the original baseline separately.
- Evidence: Previously documented Stage 2 comparison and visual review.
