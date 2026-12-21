
# AI2SEE — Semantic Video Retrieval

A CLIP-based semantic video retrieval system that searches video archives
using natural-language queries.

## Features

- Video frame sampling at a configurable FPS.
- Image embeddings using OpenAI CLIP ViT-B/32.
- Normalized 512-dimensional embeddings.
- FAISS inner-product index for cosine-similarity retrieval.
- Persistent index and metadata storage.
- Natural-language query processing.
- Experimental positive/negative reranking for temporal exclusion queries.
- JSON search results with video IDs and timestamps.

## Architecture

1. VideoIndexer extracts frames at the configured sampling rate.
2. CLIPEncoder converts frames into normalized image embeddings.
3. FAISS stores the embeddings for efficient similarity search.
4. Query text is encoded using the same CLIP model.
5. The highest-scoring frame is mapped to its video ID and timestamp.

## Model

- Model: openai/clip-vit-base-patch32
- Embedding dimension: 512
- Similarity: cosine similarity using normalized embeddings
- Default sampling rate: 2 FPS
- Default batch size: 32

## Installation

Python 3.11 is recommended.

```bash
python -m venv .venv

## Stage 2 — Multi-view retrieval experiment

The original main.py remains the frozen Stage 1 baseline.

Stage 2 introduces a separate experimental implementation:

- src/multiview_indexer.py: extracts full-frame, left-half and right-half views.
- main_multiview.py: indexes and searches multi-view embeddings.
- tests/test_multiview_aggregation.py: automated aggregation tests.
- outputs/stage2_before_after_comparison.jpg: visual comparison of all 13 query results.

### Multi-view CLI

Build the multi-view index:

```bash
python main_multiview.py index --videos videos --out stage2_multiview_index --fps 2 --batch-size 32
## Stage 3 — Evidence-based NOT_FOUND handling

Stage 3 evaluates seven additional queries (Q14–Q20), bringing the
evaluation set to 20 queries across V1–V4.

The original `main.py` baseline and `main_multiview.py` implementation
remain separate. Stage 3 adds:

- `main_stage3.py`: applies reviewed evidence annotations to retrieval results.
- `stage3_evidence_annotations.json`: records reviewed decisions.
- `stage3_updated_all_20.json`: updated 20-query output.
- `STAGE3_REJECTION_NOTES.md`: rejection experiments and methodology.
- `STAGE3_COMPARISON.md`: baseline, multiview and updated result comparison.
- `tests/test_stage3_evidence_gate.py`: evidence-gate unit tests.

### Rejection approach

CLIP retrieves candidate frames. A human reviewer checks whether the
requested objects, attributes and scene relationships are visibly
supported. Unsupported requests receive `NOT_FOUND`; supported requests
retain the `FOUND` format.

This is a human-in-the-loop evidence gate, not an autonomous learned
rejection classifier. The inspected samples do not establish exhaustive
absence across every frame.

### Stage 3 result summary

| System | FOUND | NOT_FOUND |
|---|---:|---:|
| Baseline CLIP | 20 | 0 |
| Multi-view CLIP | 20 | 0 |
| Updated evidence gate | 16 | 4 |

See `STAGE3_REJECTION_NOTES.md` and `STAGE3_COMPARISON.md` for details.


## Stage 4 — Final repeated search

Final answers: `answers.json`.

Documentation: `STAGE4_REPORT.md`, `STAGE4_MEASUREMENTS.md`, `STAGE4_FAILURE_ANALYSES.md`, `STAGE4_AI_LOG.md`.

Index: `python main_multiview.py index --videos <VIDEO_DIR> --out <INDEX_DIR> --fps 2.0 --batch-size 32`

Search: `python main_multiview.py search --index <INDEX_DIR> --queries <QUERIES_JSON> --out <ANSWERS_JSON>`

Original MP4 videos remain outside the repository.
