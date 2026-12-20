import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import gnn_experiment as G  # noqa: E402


class TestGnnExperimentHelpers(unittest.TestCase):
    def test_tfidf_svd_and_knn_graph(self):
        texts = [
            "MacBook Air A2179 ekran LCD original",
            "MacBook Air A2179 displej panel",
            "MacBook Air A2179 tastatura US",
            "Punjac za MacBook Air 30W",
            "MacBook Pro A1708 baterija nova",
            "MacBook Air A2179 delovi ekran ispravan",
        ]
        mat = G.build_tfidf_matrix(texts)
        self.assertEqual(mat.shape[0], len(texts))
        svd = G.svd_reduce(mat, dim=4)
        self.assertEqual(svd.shape, (len(texts), 4))
        edge_index, edge_weight = G.build_knn_graph(mat, k=2)
        self.assertEqual(edge_index.shape[0], 2)
        self.assertEqual(edge_index.shape[1], edge_weight.shape[0])
        self.assertGreater(edge_index.shape[1], 0)
        self.assertTrue(np.all(edge_index[0] != edge_index[1]))

    def test_metrics_and_threshold(self):
        y = np.array([1, 1, 0, 0, 0])
        s = np.array([0.9, 0.7, 0.4, 0.2, 0.1])
        self.assertAlmostEqual(G.roc_auc_score(y, s), 1.0, places=6)
        self.assertAlmostEqual(G.pr_auc_score(y, s), 1.0, places=6)
        t = G.tune_threshold(y, s)
        m = G.binary_metrics(y, (s >= t).astype(np.int64))
        self.assertEqual(m["f1"], 1.0)
        self.assertEqual(m["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
