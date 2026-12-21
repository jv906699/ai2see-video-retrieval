
# AI Assistance Log — Stage 1

## Instruction
Implement a reproducible CLIP-based semantic video retrieval baseline.

## Check
Verified 240 frame embeddings, each with 512 dimensions.
Reloaded the saved FAISS index and metadata in a separate process.

## Decision
Used 2 FPS sampling. Tested positive/negative reranking for
the temporal exclusion query Q05 and visually verified the result.
