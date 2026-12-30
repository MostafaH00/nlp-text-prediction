"""Check exports on small arrays without running a notebook or training a model."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import reports
from preprocessing import PUBMED_LABELS


class ReportTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_comparison(self):
        base = pd.DataFrame({"Model": ["MLP", "KNN"], "MAE": [0.4, 0.6]}).set_index("Model")
        table = reports.benchmark_table(pd.concat({"BoW": base, "TF-IDF": base}, axis=1))
        reports.save_table(self.root, "yelp_01", table)
        scores = reports.yelp_table(self.root, "01")
        self.assertEqual(scores.at[("TF-IDF", "MLP"), "MAE"], 0.4)
        self.assertEqual(len(scores), 4)
        reports.yelp_leaderboard(self.root, scores)
        self.assertTrue((self.root / "assets/figures/yelp_comparison.png").is_file())

    def test_yelp_errors(self):
        actual = pd.Series([1, 1, 2, 3, 4, 5])
        errors = reports.yelp_errors(self.root, "04", actual, np.array([3, 1, 2, 3, 4, 4]))
        self.assertEqual(errors.loc[0, "Off by 2+ (%)"], 50)
        self.assertEqual(errors.loc[4, "Bias (predicted - actual)"], -1)
        self.assertEqual(np.average(errors["MAE"], weights=errors["Reviews"]), 0.5)

    def test_multilabel_counts(self):
        y = pd.DataFrame([[0] * 14, [1] * 14, [1] * 14], columns=PUBMED_LABELS)
        predicted = y.to_numpy().copy()
        predicted[0, 0] = 1
        predicted[1, 1] = 0
        counts = reports.pubmed_errors(self.root, y, predicted, "fixed")
        self.assertEqual(counts.iloc[0].tolist(), ["A", 0, 1, 0, 2])
        self.assertEqual(counts.iloc[1].tolist(), ["B", 1, 0, 1, 1])
        self.assertTrue((counts.iloc[:, 1:].sum(axis=1) == 3).all())


if __name__ == "__main__":
    unittest.main()
