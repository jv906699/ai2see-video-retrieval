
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
