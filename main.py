
import argparse
import json
import re
import time

from pathlib import Path

import cv2
import faiss
import numpy as np

from PIL import Image, ImageDraw

from src.clip_encoder import CLIPEncoder
from src.video_indexer import VideoIndexer


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_index(args):

    video_dir = Path(args.videos)
    output_dir = Path(args.out)

    if not video_dir.is_dir():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")

    video_paths = sorted(video_dir.glob("*.mp4"))

    if not video_paths:
        raise RuntimeError(f"No MP4 videos found in {video_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    encoder = CLIPEncoder()
    indexer = VideoIndexer(
        encoder=encoder,
        sampling_fps=args.fps,
        batch_size=args.batch_size
    )

    all_embeddings = []
    all_metadata = []

    start_time = time.perf_counter()

    for video_path in video_paths:
        print(f"\nIndexing: {video_path.name}")

        embeddings, metadata = indexer.extract_frames(video_path)

        all_embeddings.append(embeddings)
        all_metadata.extend(metadata)

        print(f"Frames indexed: {len(metadata)}")

    embeddings = np.concatenate(
        all_embeddings, axis=0
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(
        index,
        str(output_dir / "frames.faiss")
    )

    save_json(
        all_metadata,
        output_dir / "metadata.json"
    )

    elapsed = time.perf_counter() - start_time

    info = {
        "model": "openai/clip-vit-base-patch32",
        "device": str(encoder.device),
        "sampling_fps": args.fps,
        "batch_size": args.batch_size,
        "total_frames": len(all_metadata),
        "embedding_dimension": embeddings.shape[1],
        "similarity": "cosine_similarity_via_inner_product",
        "indexing_time_seconds": round(elapsed, 4)
    }

    save_json(info, output_dir / "index_info.json")

    print("\nIndexing completed.")
    print("Total frames:", index.ntotal)
    print("Embedding dimensions:", embeddings.shape[1])
    print("Indexing time:", round(elapsed, 3), "seconds")
    print("Saved to:", output_dir)


def temporal_query_parts(text):
    """
    Detect a generic temporal exclusion phrase such as:
    'after the bus and bicycle are gone'.
    """

    pattern = r"\bafter\s+(.+?)\s+(?:are|is)\s+gone\b"
    match = re.search(pattern, text, flags=re.IGNORECASE)

    if not match:
        return None

    excluded_objects = match.group(1).strip()

    positive_text = re.sub(
        pattern,
        "",
        text,
        flags=re.IGNORECASE
    )

    positive_text = re.sub(
        r"\s+",
        " ",
        positive_text
    ).strip(" ,.")

    negative_text = f"{excluded_objects} visible in the scene"

    return positive_text, negative_text


def search_index(args):

    index_dir = Path(args.index)
    output_dir = Path(args.out)

    faiss_path = index_dir / "frames.faiss"
    metadata_path = index_dir / "metadata.json"

    if not faiss_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Saved index or metadata not found.")

    index = faiss.read_index(str(faiss_path))
    metadata = load_json(metadata_path)

    queries = load_json(args.queries)

    if not isinstance(queries, list):
        raise ValueError("Queries must be a JSON array.")

    if not queries:
        raise ValueError("No queries provided.")

    encoder = CLIPEncoder()

    # Reconstruct stored normalized vectors for reranking.
    stored_embeddings = index.reconstruct_n(
        0, index.ntotal
    )

    results = []

    for query in queries:

        query_id = query["id"]
        query_text = query["text"]

        print(f"\nSearching: {query_id}")

        start = time.perf_counter()

        temporal_parts = temporal_query_parts(query_text)

        if temporal_parts:

            positive_text, negative_text = temporal_parts

            # Preserve the original query's complete scene context.
            full_query = encoder.encode_texts(
                [query_text]
            ).numpy().astype("float32")[0]

            positive = encoder.encode_texts(
                [positive_text]
            ).numpy().astype("float32")[0]

            negative = encoder.encode_texts(
                [negative_text]
            ).numpy().astype("float32")[0]

            full_scores = stored_embeddings @ full_query
            positive_scores = stored_embeddings @ positive
            negative_scores = stored_embeddings @ negative

            # Combine full-query relevance with positive and negative evidence.
            ranking_scores = (
        0.5 * full_scores
        + positive_scores
        - 0.5 * negative_scores
    )
            best_idx = int(np.argmax(ranking_scores))
            best_score = float(ranking_scores[best_idx])

            score_type = "positive_minus_0.5_negative"

        else:

            embedding = encoder.encode_texts(
                [query_text]
            ).numpy().astype("float32")

            scores, indices = index.search(embedding, 1)

            best_idx = int(indices[0][0])
            best_score = float(scores[0][0])

            score_type = "cosine_similarity"

        latency = time.perf_counter() - start

        match = metadata[best_idx]

        results.append({
            "id": query_id,
            "status": "FOUND",
            "video_id": match["video_id"],
            "time_s": round(float(match["time_s"]), 2),
            "score": round(best_score, 4)
        })

        print(
            f"Result: {match['video_id']} "
            f"at {match['time_s']} seconds"
        )
        print("Score:", round(best_score, 4))
        print("Score type:", score_type)
        print("Query latency:", round(latency, 4), "seconds")

    output_path = Path(args.out)

    if output_path.suffix.lower() == ".json":
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_path.mkdir(parents=True, exist_ok=True)
        output_path = output_path / "answers.json"

    save_json(results, output_path)

    print("\nSearch completed.")
    print("Answers saved to:", output_path)


def main():

    parser = argparse.ArgumentParser(
        description="AI2SEE semantic video retrieval"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    index_parser = subparsers.add_parser(
        "index",
        help="Index videos"
    )

    index_parser.add_argument(
        "--videos", required=True
    )

    index_parser.add_argument(
        "--out", required=True
    )

    index_parser.add_argument(
        "--fps", type=float, default=2.0
    )

    index_parser.add_argument(
        "--batch-size", type=int, default=32
    )

    index_parser.set_defaults(func=build_index)

    search_parser = subparsers.add_parser(
        "search",
        help="Search indexed videos"
    )

    search_parser.add_argument(
        "--index", required=True
    )

    search_parser.add_argument(
        "--queries", required=True
    )

    search_parser.add_argument(
        "--out", required=True
    )

    search_parser.set_defaults(func=search_index)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
