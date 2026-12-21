"""Unit tests for EXP-033 (H-53/H-54/H-55): error diversity, leak-free OOF stacking/gating,
and cleanlab-style / consensus label-noise audit. Pure NumPy, no torch required."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import exp033_stacking_gating as E33  # noqa: E402


class TestErrorDiversity(unittest.TestCase):
    def test_identical_vs_complementary_members(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        # m1 and m2 make identical errors on indices 0 and 4
        m1 = np.array([0, 1, 1, 1, 1, 0, 0, 0])
        m2 = np.array([0, 1, 1, 1, 1, 0, 0, 0])
        # m3 makes complementary errors on indices 1 and 5
        m3 = np.array([1, 0, 1, 1, 0, 1, 0, 0])
        div = E33.compute_error_diversity(y, {"m1": m1, "m2": m2, "m3": m3})
        by_pair = {p["pair"]: p for p in div["pairs"]}
        self.assertAlmostEqual(by_pair["m1 vs m2"]["disagreement"], 0.0)
        self.assertAlmostEqual(by_pair["m1 vs m2"]["yule_q"], 1.0)
        self.assertAlmostEqual(by_pair["m1 vs m2"]["error_corr"], 1.0)
        self.assertGreater(by_pair["m1 vs m3"]["disagreement"], 0.0)
        self.assertLess(by_pair["m1 vs m3"]["yule_q"], 0.0)
        # Oracle resolves every error because m1/m3 never fail on the same row
        self.assertAlmostEqual(div["oracle_f1"], 1.0)
        self.assertEqual(div["oracle_errors_left"], 0)


class TestStackingAndGating(unittest.TestCase):
    def test_moe_gating_learns_regime_routing(self):
        rng = np.random.RandomState(7)
        n = 120
        # Regime z > 0 -> expert A is accurate, expert B is noisy; z <= 0 -> vice versa
        z = rng.randn(n, 1)
        y = rng.randint(0, 2, size=n)
        p_a = np.where(z[:, 0] > 0, np.where(y == 1, 0.92, 0.08), 0.5 + 0.05 * rng.randn(n))
        p_b = np.where(z[:, 0] <= 0, np.where(y == 1, 0.92, 0.08), 0.5 + 0.05 * rng.randn(n))
        P = np.column_stack([np.clip(p_a, 0.01, 0.99), np.clip(p_b, 0.01, 0.99)])

        W, b = E33.fit_moe_gater(z[:80], P[:80], y[:80], Z_val=z[80:], P_val=P[80:], y_val=y[80:], l2=0.5, epochs=150)
        p_moe, w_moe = E33.predict_moe_gater(z[80:], P[80:], W, b)
        # On z > 0 test rows, expert A should get higher weight than expert B
        pos_reg = z[80:, 0] > 0.3
        neg_reg = z[80:, 0] < -0.3
        self.assertGreater(float(w_moe[pos_reg, 0].mean()), float(w_moe[pos_reg, 1].mean()))
        self.assertGreater(float(w_moe[neg_reg, 1].mean()), float(w_moe[neg_reg, 0].mean()))
        acc = float(np.mean((p_moe >= 0.5) == y[80:]))
        self.assertGreater(acc, 0.90)

    def test_evaluate_oof_meta_zero_leakage_shapes(self):
        rng = np.random.RandomState(11)
        n = 60
        y = np.array([1] * 25 + [0] * 35, dtype=np.int64)
        folds = [list(range(i, n, 5)) for i in range(5)]
        p1 = np.clip(np.where(y == 1, 0.85, 0.15) + 0.1 * rng.randn(n), 0.02, 0.98)
        p2 = np.clip(np.where(y == 1, 0.80, 0.20) + 0.12 * rng.randn(n), 0.02, 0.98)
        p3 = np.clip(np.where(y == 1, 0.70, 0.30) + 0.15 * rng.randn(n), 0.02, 0.98)
        oof_p = [{"m1": p1, "m2": p2, "m3": p3}]
        oof_pr = [{"m1": (p1 >= 0.5).astype(int), "m2": (p2 >= 0.5).astype(int), "m3": (p3 >= 0.5).astype(int)}]
        meta_X = rng.randn(n, 9)
        res = E33.evaluate_oof_meta(y, [folds], oof_p, oof_pr, meta_X, seed=42)
        for k in ("stack_logreg", "stack_convex", "moe_gating"):
            self.assertIn("best_f1", res[k])
            self.assertGreater(res[k]["best_f1"], 0.80)
        w_sum = sum(res["stack_convex"]["mean_member_weights"].values())
        self.assertAlmostEqual(w_sum, 1.0, places=3)
        self.assertEqual(len(res["stack_oof_mean_per_row"]), n)


class TestLabelNoiseAudit(unittest.TestCase):
    def test_flags_flipped_labels_without_relabeling(self):
        rows = [{"id": f"r{i}", "title": f"item {i}", "source": "s"} for i in range(10)]
        y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int64)
        # Row 0 has y=1 but all models say ~0.05; Row 9 has y=0 but all models say ~0.95
        base = np.array([0.05, 0.92, 0.90, 0.88, 0.91, 0.08, 0.10, 0.07, 0.12, 0.95])
        member_probs = {f"m{k}": np.clip(base + 0.01 * (k - 2), 0.01, 0.99) for k in range(5)}
        thresh = {f"m{k}": 0.5 for k in range(5)}
        res = E33.audit_label_noise(rows, y, member_probs, thresh, base)
        self.assertEqual(res["counts"]["cleanlab_total"], 2)
        self.assertEqual(res["counts"]["majority_total"], 2)
        self.assertEqual(res["counts"]["strong_consensus_total"], 2)
        flagged_ids = {s["id"] for s in res["suspects"]}
        self.assertEqual(flagged_ids, {"r0", "r9"})
        # Original rows and y must remain untouched
        self.assertEqual(int(y[0]), 1)
        self.assertEqual(int(y[9]), 0)


class TestTargetResolutionRegression(unittest.TestCase):
    def test_resolve_bundle_target_and_rule_member_for_both_cases(self):
        from a2179.target import load_target

        sample_rows = [
            {"id": "1", "title": "MacBook Pro A2179 2020 i5 16GB", "snippet": "450 EUR Belgrade"},
            {"id": "2", "title": "Senior Data Engineer Python Spark", "snippet": "Remote Germany"},
        ]
        for target_name, expected_member, expected_cols in (
            ("a2179_screen", "regex_rule", 3),
            ("de_jobs", "cv_score", 1),
        ):
            real_tg = load_target(target_name)
            # Matches HQ.load_case_bundle shape: b["target"] is str, b["tg"] is Target
            bundle = {"target": real_tg.name, "tg": real_tg}
            tg = E33.resolve_bundle_target(bundle, target_name)
            self.assertFalse(isinstance(tg, str))
            self.assertEqual(tg.name, target_name)
            # Fallback when only string target is present
            tg_fb = E33.resolve_bundle_target({"target": target_name}, target_name)
            self.assertFalse(isinstance(tg_fb, str))
            self.assertEqual(tg_fb.name, target_name)
            rule_raw, rule_name, members, _ = E33.build_rule_member(target_name, sample_rows, tg)
            self.assertEqual(rule_name, expected_member)
            self.assertEqual(rule_raw.shape, (2, expected_cols))
            self.assertIn(expected_member, members)


if __name__ == "__main__":
    unittest.main()
