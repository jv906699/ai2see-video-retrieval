import unittest
import numpy as np

from main_multiview import aggregate_view_scores


class TestMultiViewAggregation(unittest.TestCase):

    def test_max_similarity_aggregates_three_views(self):
        view_scores = np.array(
            [0.20, 0.80, 0.18, 0.55, 0.52, 0.50],
            dtype=np.float32
        )

        groups = [[0, 1, 2], [3, 4, 5]]
        scores = aggregate_view_scores(view_scores, groups)

        self.assertAlmostEqual(float(scores[0]), 0.80, places=5)
        self.assertAlmostEqual(float(scores[1]), 0.55, places=5)
        self.assertGreater(float(scores[0]), float(scores[1]))

    def test_empty_groups_return_empty_scores(self):
        scores = aggregate_view_scores(
            np.array([], dtype=np.float32), []
        )
        self.assertEqual(len(scores), 0)


if __name__ == "__main__":
    unittest.main()
