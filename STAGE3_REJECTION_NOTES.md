# Stage 3 — Rejection and Calibration Notes

## 1. Objective

Stage 3 evaluates when video retrieval should return `NOT_FOUND` instead of
returning a visually plausible but unsupported match.

The evaluation extends the original V1–V4 dataset from 13 to 20 queries.

## 2. Experiments

### 2.1 Single CLIP similarity threshold

A single similarity threshold was evaluated using Q14–Q17 as the
development subset and Q18–Q20 as the reporting holdout.

The scores overlapped between genuine and missing-match examples. In
particular, Q14 (a missing match) scored 0.3141, while Q17 (a genuine
match) scored 0.2544. Q18 (a missing match) also scored 0.3084.

Threshold selection did not produce useful separation. The selected
threshold was 1.0, resulting in balanced accuracy of 0.5 on both subsets
and rejecting all queries.

**Conclusion:** raw CLIP similarity is not a reliable standalone
NOT_FOUND decision rule for this dataset.

### 2.2 Positive-versus-counterfactual prompt comparison

Positive and counterfactual prompts were compared on the extracted
candidate frames. The resulting margins did not reliably separate
genuine matches from missing matches.

Examples include:
- Q14, a missing match, had a positive margin of +0.0107.
- Q15, a genuine match, had a negative margin of -0.0273.
- Q20, a missing match, had a margin of -0.0033.

**Conclusion:** this contrastive margin was not adopted as a rejection
threshold.

The raw measurements are retained in `stage3_contrastive_scores.json`.

## 3. Adopted rejection rule: human-reviewed visual evidence gate

The system uses CLIP retrieval to propose candidate video frames.
A human reviewer then checks the candidate against the requested
objects, attributes, and scene relationships.

- If the required visual evidence is not supported, return
  `{"id":"demo","status":"NOT_FOUND"}`.
- If the requested evidence is visibly supported, return the original
  `FOUND` structure with the reviewed video ID, timestamp, and score.
- Queries without an evidence annotation retain their original
  retrieval result.

The implementation is in `main_stage3.py`, and its behavior is tested
in `tests/test_stage3_evidence_gate.py`.

**Important limitation:** this is a human-in-the-loop evidence gate,
not an autonomous learned rejection classifier. CLIP proposes candidates;
the reviewer makes the final evidence decision.

## 4. Calibration and evaluation subsets

- Development subset: Q14–Q17.
- Reporting holdout: Q18–Q20.

The holdout examples were excluded from threshold selection. However,
their visual labels had already been provisionally inspected during the
broader initial review. Therefore, this is not a fully blinded holdout
evaluation.

The threshold and contrastive experiments were not used to tune the
final human-reviewed decisions.

## 5. Visual evidence decisions

| Query | Decision | Reviewed evidence |
|---|---|---|
| Q14 | NOT_FOUND | Gym scene retrieved, but no cyclist riding across the wooden gym floor was observed. |
| Q15 | FOUND | Small freestanding sign on a slim pole beside the pale waiting-room wall; V1 at 6.0 seconds. |
| Q16 | NOT_FOUND | A light-coloured bus was visible, but the requested bright yellow school bus was not supported. |
| Q17 | FOUND | Light-coloured handbag, seated person in a light top, and black bench; V1 at 8.5 seconds. |
| Q18 | NOT_FOUND | No bright yellow motorcycle helmet was observed in the locker-lined hallway. |
| Q19 | FOUND, qualified | Snack-table interaction is visible in V4 around 20.0 seconds. The sunglasses detail could not be independently confirmed at the inspected resolution. |
| Q20 | NOT_FOUND | No red bicycle beside a pink bench was observed in the waiting room. |

These decisions are based on inspected visual samples and candidate
frames, not exhaustive frame-by-frame proof that an object never
appears anywhere in a video. Q19 is a qualified match because its
sunglasses attribute remains uncertain.

## 6. Updated result summary

The updated 20-query output contains:

- 16 FOUND
- 4 NOT_FOUND

For the seven new Stage 3 queries:
- 3 are retained as FOUND (Q15, Q17, Q19).
- 4 are rejected as NOT_FOUND (Q14, Q16, Q18, Q20).

The original Q01–Q13 multiview results are preserved unchanged.

The full output is saved in `stage3_updated_all_20.json`.
Baseline and multiview retrieval outputs remain available separately
for comparison.

## 7. Limitations and future work

The current gate requires human review and is not suitable as a fully
automated production rejection mechanism.

A future automated approach should evaluate richer visual evidence,
including object-level detection, attribute verification, temporal
consistency, and calibrated uncertainty. It should be evaluated on a
larger independently labelled dataset before replacing human review.
