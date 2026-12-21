
import json
from pathlib import Path


def apply_evidence_gate(results, annotations):
    """
    Apply human-reviewed visual evidence annotations to retrieval results.
    Original retrieval results remain unchanged on disk.
    """
    output = []

    for result in results:
        query_id = result["id"]
        annotation = annotations.get(query_id)

        if annotation is None:
            output.append(result.copy())
            continue

        if annotation["status"] == "NOT_FOUND":
            output.append({
                "id": query_id,
                "status": "NOT_FOUND"
            })
        else:
            output.append({
                "id": query_id,
                "status": "FOUND",
                "video_id": annotation["video_id"],
                "time_s": annotation["time_s"],
                "score": annotation.get("score", result["score"])
            })

    return output


def main():
    repo = Path(__file__).resolve().parent

    with open(repo / "stage3_multiview_all_20.json") as f:
        results = json.load(f)

    with open(repo / "stage3_evidence_annotations.json") as f:
        annotations = json.load(f)

    updated = apply_evidence_gate(results, annotations)

    output_path = repo / "stage3_updated_all_20.json"
    with open(output_path, "w") as f:
        json.dump(updated, f, indent=2)

    print("Updated results saved:", output_path)
    print("Total queries:", len(updated))
    print("FOUND:", sum(x["status"] == "FOUND" for x in updated))
    print("NOT_FOUND:", sum(x["status"] == "NOT_FOUND" for x in updated))


if __name__ == "__main__":
    main()
