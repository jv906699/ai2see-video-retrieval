# Stage 3 — Baseline vs Improved Comparison

## Overall retrieval outcomes

| System | Queries | FOUND | NOT_FOUND |
|---|---:|---:|---:|
| Baseline CLIP | 20 | 20 | 0 |
| Multiview CLIP | 20 | 20 | 0 |
| Updated with evidence gate | 20 | 16 | 4 |

## Query-level comparison

| Query | Baseline | Multiview | Updated | Evidence review |
|---|---|---|---|---|
| Q01 | FOUND | FOUND | FOUND | Not reviewed |
| Q02 | FOUND | FOUND | FOUND | Not reviewed |
| Q03 | FOUND | FOUND | FOUND | Not reviewed |
| Q04 | FOUND | FOUND | FOUND | Not reviewed |
| Q05 | FOUND | FOUND | FOUND | Not reviewed |
| Q06 | FOUND | FOUND | FOUND | Not reviewed |
| Q07 | FOUND | FOUND | FOUND | Not reviewed |
| Q08 | FOUND | FOUND | FOUND | Not reviewed |
| Q09 | FOUND | FOUND | FOUND | Not reviewed |
| Q10 | FOUND | FOUND | FOUND | Not reviewed |
| Q11 | FOUND | FOUND | FOUND | Not reviewed |
| Q12 | FOUND | FOUND | FOUND | Not reviewed |
| Q13 | FOUND | FOUND | FOUND | Not reviewed |
| Q14 | FOUND | FOUND | NOT_FOUND | NOT_FOUND |
| Q15 | FOUND | FOUND | FOUND | FOUND |
| Q16 | FOUND | FOUND | NOT_FOUND | NOT_FOUND |
| Q17 | FOUND | FOUND | FOUND | FOUND |
| Q18 | FOUND | FOUND | NOT_FOUND | NOT_FOUND |
| Q19 | FOUND | FOUND | FOUND | FOUND |
| Q20 | FOUND | FOUND | NOT_FOUND | NOT_FOUND |

## Interpretation

- Both retrieval systems returned FOUND for all 20 queries.
- The evidence gate rejected Q14, Q16, Q18, and Q20.
- Q15, Q17, and Q19 were retained as FOUND.
- Q01–Q13 were not independently ground-truth reviewed in Stage 3.
- Therefore, full-dataset precision, recall, and accuracy cannot be claimed from these results.
- Among the seven newly reviewed queries, four unsupported retrieval matches were rejected and three candidate matches were retained.
- Q19 remains qualified because the sunglasses detail was not independently confirmed at the inspected resolution.

The evidence gate is human-reviewed, not an autonomous CLIP rejection classifier. See STAGE3_REJECTION_NOTES.md.
