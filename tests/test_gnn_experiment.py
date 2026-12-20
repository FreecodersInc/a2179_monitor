import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import gnn_experiment as G  # noqa: E402
from a2179.target import load_target  # noqa: E402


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

    def test_de_jobs_target_features_and_dense_discovery(self):
        tg = load_target("de_jobs")
        rows = G.load_rows(ROOT / tg.eval["data"])
        self.assertEqual(len(rows), 462)
        self.assertEqual(sum(int(r["label"]) for r in rows), 213)

        dense_paths = G.find_dense_files(None, target_name=tg.name)
        self.assertIn("minilm", dense_paths)
        dense_map = {}
        for name, p in dense_paths.items():
            pairs = G.load_dense_pairs(p, rows)
            if pairs is not None:
                dense_map[name] = pairs
        self.assertIn("minilm", dense_map)

        sample = rows[:12]
        sample_dense = {k: v[:12] for k, v in dense_map.items()}
        texts = [f"{r.get('title', '')} {r.get('snippet', '')}".strip() for r in sample]
        mat = G.build_tfidf_matrix(texts)
        svd = G.svd_reduce(mat, dim=4)
        x, names, gates = G.build_node_features(sample, svd, sample_dense, target=tg)
        self.assertEqual(x.shape, (len(sample), len(names)))
        self.assertEqual(len(gates), len(sample))
        self.assertIn("other_analyst", names)
        self.assertIn("dense_minilm_margin", names)

    def test_format_markdown_uses_target_label(self):
        report = {
            "generated_utc": "2026-12-20T00:00:00Z",
            "dataset": {"target": "de_jobs", "label": "DE jobs", "rows": 10, "positives": 5, "negatives": 5, "embedders": ["minilm"]},
            "graph": {"k": 8, "nodes": 10, "directed_edges": 20, "undirected_edges": 10, "avg_degree": 2.0, "feature_dim": 16},
            "cv": {"folds": 5, "repeats": 3, "seed": 42},
            "runtime": {"python": "3.11", "torch": "2.2.2", "torch_geometric": "2.8.1", "device": "cpu", "machine": "x86_64"},
            "models": {
                "mlp_baseline": {
                    "roc_auc": 0.9,
                    "pr_auc": 0.85,
                    "best_f1": {"accuracy": 0.8, "precision": 0.8, "recall": 0.8, "f1": 0.8, "macro_f1": 0.8, "tp": 4, "fp": 1, "fn": 1, "tn": 4},
                    "high_recall_95": {"precision": 0.5, "recall": 1.0, "f1": 0.6667, "fp": 5, "fn": 0},
                    "repeat_f1_mean": 0.8,
                    "repeat_f1_sd": 0.01,
                }
            },
        }
        md = G.format_markdown(report)
        self.assertIn("# PyTorch Geometric GNN vs Embedder Classification (DE jobs)", md)
        self.assertIn("| mlp_baseline |", md)


if __name__ == "__main__":
    unittest.main()
