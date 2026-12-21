import argparse
import json
import re
import time

from pathlib import Path

import faiss
import numpy as np

from src.clip_encoder import CLIPEncoder
from src.multiview_indexer import MultiViewVideoIndexer


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def aggregate_view_scores(view_scores, group_indices):
    """Select the highest-scoring view for each timestamp."""
    return np.asarray([
        float(np.max(view_scores[indices]))
        for indices in group_indices
    ], dtype=np.float32)


def temporal_query_parts(text):
    pattern = r"\bafter\s+(.+?)\s+(?:are|is)\s+gone\b"
    match = re.search(pattern, text, flags=re.IGNORECASE)

    if not match:
        return None

    excluded = match.group(1).strip()
    positive = re.sub(pattern, "", text, flags=re.IGNORECASE)
    positive = re.sub(r"\s+", " ", positive).strip(" ,.")
    return positive, f"{excluded} visible in the scene"


def build_index(args):
    video_dir = Path(args.videos)
    output_dir = Path(args.out)

    if not video_dir.is_dir():
        raise FileNotFoundError(video_dir)

    videos = sorted(video_dir.glob("*.mp4"))
    if not videos:
        raise RuntimeError(f"No MP4 files found in {video_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    encoder = CLIPEncoder()
    indexer = MultiViewVideoIndexer(
        encoder, args.fps, args.batch_size
    )

    all_embeddings, all_metadata = [], []
    start = time.perf_counter()

    for video in videos:
        print(f"\nIndexing: {video.name}")
        embeddings, metadata = indexer.extract_frames(video)
        all_embeddings.append(embeddings)
        all_metadata.extend(metadata)
        print("Frame views indexed:", len(metadata))

    embeddings = np.concatenate(all_embeddings).astype(np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(output_dir / "frames.faiss"))
    save_json(all_metadata, output_dir / "metadata.json")

    elapsed = time.perf_counter() - start

    info = {
        "model": "openai/clip-vit-base-patch32",
        "device": str(encoder.device),
        "sampling_fps": args.fps,
        "batch_size": args.batch_size,
        "total_frame_views": len(all_metadata),
        "unique_timestamps": len(all_metadata) // 3,
        "views_per_timestamp": 3,
        "embedding_dimension": embeddings.shape[1],
        "similarity": "max_cosine_similarity_across_full_left_right_views",
        "indexing_time_seconds": round(elapsed, 4)
    }
    save_json(info, output_dir / "index_info.json")

    print("\nMulti-view indexing completed.")
    print("Total frame views:", index.ntotal)
    print("Unique timestamps:", len(all_metadata) // 3)
    print("Embedding dimensions:", embeddings.shape[1])
    print("Indexing time:", round(elapsed, 3), "seconds")
    print("Saved to:", output_dir)


def search_index(args):
    index_dir = Path(args.index)
    index = faiss.read_index(str(index_dir / "frames.faiss"))
    metadata = load_json(index_dir / "metadata.json")
    queries = load_json(args.queries)

    if not isinstance(queries, list) or not queries:
        raise ValueError("Queries must be a non-empty JSON array.")

    if index.ntotal != len(metadata):
        raise RuntimeError("Index and metadata counts do not match.")

    # Group full, left and right view vectors by video timestamp.
    groups = {}
    for i, item in enumerate(metadata):
        key = (item["video_id"], item["time_s"])
        groups.setdefault(key, []).append(i)

    group_keys = list(groups.keys())
    group_indices = list(groups.values())

    stored = index.reconstruct_n(0, index.ntotal)
    encoder = CLIPEncoder()
    results = []

    for query in queries:
        query_id, query_text = query["id"], query["text"]
        print(f"\nSearching: {query_id}")
        start = time.perf_counter()

        temporal = temporal_query_parts(query_text)

        if temporal:
            positive_text, negative_text = temporal
            full = encoder.encode_texts([query_text]).numpy().astype(np.float32)[0]
            positive = encoder.encode_texts([positive_text]).numpy().astype(np.float32)[0]
            negative = encoder.encode_texts([negative_text]).numpy().astype(np.float32)[0]

            full_scores = aggregate_view_scores(stored @ full, group_indices)
            positive_scores = aggregate_view_scores(stored @ positive, group_indices)
            negative_scores = aggregate_view_scores(stored @ negative, group_indices)

            ranking_scores = 0.5 * full_scores + positive_scores - 0.5 * negative_scores
            score_type = "positive_minus_0.5_negative"

        else:
            vector = encoder.encode_texts([query_text]).numpy().astype(np.float32)[0]
            ranking_scores = aggregate_view_scores(stored @ vector, group_indices)
            score_type = "max_cosine_similarity_across_views"

        best_idx = int(np.argmax(ranking_scores))
        video_id, time_s = group_keys[best_idx]
        best_score = float(ranking_scores[best_idx])
        latency = time.perf_counter() - start

        results.append({
            "id": query_id,
            "status": "FOUND",
            "video_id": video_id,
            "time_s": round(float(time_s), 2),
            "score": round(best_score, 4)
        })

        print(f"Result: {video_id} at {time_s} seconds")
        print("Score:", round(best_score, 4))
        print("Score type:", score_type)
        print("Query latency:", round(latency, 4), "seconds")

    output = Path(args.out)
    if output.suffix.lower() != ".json":
        output.mkdir(parents=True, exist_ok=True)
        output = output / "answers.json"

    save_json(results, output)
    print("\nSearch completed.")
    print("Answers saved to:", output)


def main():
    parser = argparse.ArgumentParser(description="AI2SEE multi-view video retrieval")
    sub = parser.add_subparsers(dest="command", required=True)

    index_parser = sub.add_parser("index")
    index_parser.add_argument("--videos", required=True)
    index_parser.add_argument("--out", required=True)
    index_parser.add_argument("--fps", type=float, default=2.0)
    index_parser.add_argument("--batch-size", type=int, default=32)
    index_parser.set_defaults(func=build_index)

    search_parser = sub.add_parser("search")
    search_parser.add_argument("--index", required=True)
    search_parser.add_argument("--queries", required=True)
    search_parser.add_argument("--out", required=True)
    search_parser.set_defaults(func=search_index)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
