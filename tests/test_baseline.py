import unittest

from src.baselines.iupred_baseline import hydropathy_baseline_scores


class TestBaseline(unittest.TestCase):
    def test_hydropathy_baseline_scores_disorder_prone_residues(self):
        scores = hydropathy_baseline_scores("MKTSDQER")
        self.assertEqual(len(scores), 8)
        self.assertGreater(scores[4], 0.8)
        self.assertLess(scores[0], 0.5)


if __name__ == "__main__":
    unittest.main()
