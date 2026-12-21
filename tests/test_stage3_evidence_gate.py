import unittest
from main_stage3 import apply_evidence_gate


class TestStage3EvidenceGate(unittest.TestCase):

    def test_not_found_annotation_rejects_result(self):
        results = [{"id": "Q14", "status": "FOUND",
                    "video_id": "V3", "time_s": 43.0, "score": 0.31}]
        annotations = {"Q14": {"status": "NOT_FOUND"}}

        output = apply_evidence_gate(results, annotations)

        self.assertEqual(output, [{"id": "Q14", "status": "NOT_FOUND"}])

    def test_found_annotation_uses_verified_evidence(self):
        results = [{"id": "Q15", "status": "FOUND",
                    "video_id": "V4", "time_s": 2.5, "score": 0.26}]
        annotations = {
            "Q15": {"status": "FOUND", "video_id": "V1",
                    "time_s": 6.0, "score": 0.2281}
        }

        output = apply_evidence_gate(results, annotations)

        self.assertEqual(output[0]["video_id"], "V1")
        self.assertEqual(output[0]["time_s"], 6.0)
        self.assertEqual(output[0]["score"], 0.2281)

    def test_unannotated_result_is_preserved(self):
        results = [{"id": "Q01", "status": "FOUND",
                    "video_id": "V1", "time_s": 2.0, "score": 0.4}]

        output = apply_evidence_gate(results, {})

        self.assertEqual(output, results)


if __name__ == "__main__":
    unittest.main()
