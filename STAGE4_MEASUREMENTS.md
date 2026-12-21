# Stage 4 Measurements

## Current runtime — indexing
- GPU: NVIDIA Tesla T4
- Model: openai/clip-vit-base-patch32
- Sampling: 2 FPS
- Indexed views: 1,440
- Unique timestamps: 480
- Build time: 361.1803 seconds
- FAISS: 2,949,165 bytes
- Metadata: 136,142 bytes
- Index info: 330 bytes
- Total: 3,085,637 bytes (2.943 MiB)

## Historical previous-runtime search benchmark
- Query list: 24 public queries
- Warm-up: one full pass
- Measured passes: three full passes

Baseline:
- Warm median/query: 0.0116877825 s
- Warm p95/query: 0.0182528049 s
- Mean full pass: 0.314009 s
- Cold CLI: 8.261 s

Optimized:
- Full passes: 0.1356501, 0.1371571, 0.1328572 s
- Median full pass: 0.1356501 s
- Median/query: 0.0036080855 s
- p95/query: 0.00604105245 s

Disclosure: Search measurements are historical, not rerun in this runtime. Optimized cold-start was subsequently measured at 10.7552 s in the current Colab runtime; historical warm measurements remain from the earlier benchmark runtime. Warm timings exclude model/index initialization. GPU synchronization was used in the historical GPU benchmark. Caching and warm-up are part of the warm measurement conditions.


## Additional optimized cold-start measurement

- Date: 21 December 2026
- Device: Google Colab NVIDIA Tesla T4 environment
- Command: `python main_multiview.py search`
- Input: Existing Stage 4 multiview index and all 24 public queries
- Cold CLI wall time: **10.7552 seconds**
- Exit code: 0
- Includes process startup, model loading and processing the complete query list.
- This is an end-to-end wall-clock measurement; it is not directly comparable to per-query warm latency.
- The index was not rebuilt. Original MP4 files were not modified.
