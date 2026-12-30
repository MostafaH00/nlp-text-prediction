"""Fast notebook API checks. No notebook execution, downloads or model fitting."""

import ast
import inspect
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import utils as ut


class NotebookCompatibility(unittest.TestCase):
    def test_notebook_calls(self):
        notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 6)
        for path in notebooks:
            for cell in json.loads(path.read_bytes())["cells"]:
                if cell["cell_type"] != "code":
                    continue
                code = "".join(cell["source"])
                with self.subTest(notebook=path.name, cell=cell["id"]):
                    compile(code, path.name, "exec")
                    for node in ast.walk(ast.parse(code)):
                        if isinstance(node, ast.Attribute) and ast.unparse(node.value) == "ut":
                            self.assertIn(node.attr, ut.__all__)
                        if not isinstance(node, ast.Call) or not isinstance(
                            node.func, ast.Attribute
                        ):
                            continue
                        if ast.unparse(node.func.value) != "ut":
                            continue
                        signature = inspect.signature(getattr(ut, node.func.attr))
                        keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                        bind = (
                            signature.bind
                            if len(keywords) == len(node.keywords)
                            else signature.bind_partial
                        )
                        bind(*node.args, **keywords)

    def test_text_rules(self):
        self.assertEqual(ut.preprocess("I didn't like it!"), ["not", "like"])
        self.assertEqual(
            ut.preprocess_pubmed("No change in HIV-1, p53 or 2.5 mg."),
            ["no", "change", "hiv-1", "p53", "2.5", "mg"],
        )

    def test_embedding_average(self):
        train, test, bow = ut.vectorize_bow(
            pd.Series([["food", "food", "great"]]), pd.Series([["unknown"]])
        )
        self.assertEqual(bow.get_feature_names_out().tolist(), ["food", "great"])
        vectors = np.array([[3.0, 0.0], [0.0, 3.0]])
        np.testing.assert_allclose(ut.average_embeddings(train, vectors=vectors), [[2.0, 1.0]])
        np.testing.assert_allclose(ut.average_embeddings(test, vectors=vectors), [[0.0, 0.0]])

    def test_decision_rules(self):
        np.testing.assert_array_equal(
            ut.arrondir_notes(np.array([0.0, 2.5, 3.5, 6.0])), [1, 2, 4, 5]
        )
        targets = pd.DataFrame([[0] * 14, [1] * 14], columns=ut.PUBMED_LABELS)
        probabilities = np.array([[0.5] * 14, [0.6] * 14])
        thresholds, _ = ut.optimiser_seuils_pubmed(targets, probabilities)
        np.testing.assert_array_equal(thresholds, np.full(14, 0.5))
        score, _ = ut.scores_pubmed(targets, probabilities > thresholds.to_numpy())
        self.assertEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
