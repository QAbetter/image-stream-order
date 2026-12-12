"""Unit checks use artificial numbers only to test logic, never as experimental data."""
import json
import math
from pathlib import Path
import unittest

import numpy as np

from src.admission_metrics import align, block_counts, paired_counts, summarize
from src.controllers import past_decisions, quota, replay_online, scan_choice, top_cut
from src.scenarios import Scenario, make_orders, random_ranks


CFG = json.loads((Path(__file__).resolve().parents[1] / "configs/controllers.json")
                 .read_text(encoding="utf-8"))


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(184)
        self.x = self.rng.uniform(size=(18, 50))
        self.cal = self.rng.uniform(size=500)
        self.ranks = random_ranks("val", 17, self.x.shape, CFG)

    def policies(self, x, c=0.8):
        return past_decisions(x, self.cal, c, self.ranks[:len(x)], CFG)

    def test_warmup_all_causal_and_inclusive_ties(self):
        outcomes = self.policies(np.full((1, 50), .8))
        expected = float(sorted(self.cal, reverse=True)[399])
        self.assertEqual(set(outcomes), set(CFG["primary"] + CFG["ablation"]))
        for name, pred in outcomes.items():
            if name not in ("random", "oracle"):
                self.assertEqual(pred.cutoff[0], expected, name)
        outcomes = self.policies(np.full((18, 50), .625))
        for name in ("lag1", "lag4", "scan", "ew"):
            self.assertTrue(outcomes[name].accepted[1:].all(), name)
        self.assertEqual(outcomes["scan"].window[-1], 4)
        self.assertEqual(outcomes["scan"].scan_stat[-1], 0.)
        self.assertTrue(outcomes["oracle"].accepted[:, :40].all())
        self.assertFalse(outcomes["oracle"].accepted[:, 40:].any())
        self.assertEqual(quota(.8, 150), 120)
        self.assertEqual(quota(.8, 7), 6)

    def test_exact_nonconfidence_controls(self):
        for c in (.8, .9):
            result = self.policies(self.x, c)
            for name in ("random", "oracle"):
                np.testing.assert_array_equal(result[name].accepted.sum(1), round(50*c))
            for v, a in zip(self.x, result["oracle"].accepted):
                self.assertGreaterEqual(v[a].min(), v[~a].max())

    def test_no_current_or_future_blocks_affect_cutoff(self):
        origin = self.policies(self.x)
        for t in [0, 1, 2, 4, 7, 8, 12, 17]:
            changed = self.x.copy()
            changed[t:] = self.rng.uniform(size=changed[t:].shape) * .1
            after = self.policies(changed)
            for method, before in origin.items():
                if method != "oracle":
                    np.testing.assert_array_equal(before.accepted[:t], after[method].accepted[:t])
                    np.testing.assert_array_equal(before.cutoff[:t+1], after[method].cutoff[:t+1])
                    np.testing.assert_array_equal(before.window[:t+1], after[method].window[:t+1])

    def test_scalar_reference_quantiles_and_scan(self):
        for target in (.8, .9):
            result = self.policies(self.x, target)
            for method, h, z0 in [("lag1", 1, math.inf), ("lag4", 4, math.inf),
                                  ("scan", 4, 2), ("scan_h2", 2, 2), ("scan_h8", 8, 2),
                                  ("scan_z1", 4, 1), ("scan_z3", 4, 3)]:
                for t in range(1, len(self.x)):
                    hist = self.x[max(0, t-h):t]
                    n = hist.size
                    k = math.ceil(n * target)
                    q = sorted(hist.ravel(), reverse=True)[k-1]
                    marked = hist.ravel() >= q
                    share = sum(marked) / n
                    length = len(hist)
                    best = z0
                    for m in range(50, n, 50):
                        z = abs(sum(marked[-m:])-share*m) / math.sqrt(
                            m*share*(1-share)*(n-m)/(n-1))
                        if z > best:
                            best, length = z, m // 50
                    chosen = hist[-length:].ravel()
                    expected = sorted(chosen, reverse=True)[math.ceil(target*len(chosen))-1]
                    self.assertEqual(result[method].window[t], length)
                    self.assertEqual(result[method].cutoff[t], expected)

    def test_online_vs_batched_replay(self):
        for c in (.8, .9):
            for x in (self.x, np.round(self.x, 1)):
                result = self.policies(x, c)
                for name in ("fixed", "lag1", "lag4", "scan", "ew", "sgd"):
                    cuts, masks = replay_online(name, x, float(top_cut(self.cal, c)), c, CFG)
                    np.testing.assert_array_equal(cuts, result[name].cutoff)
                    np.testing.assert_array_equal(masks, result[name].accepted)

    def test_shift_uses_suffix_and_sgd_sign(self):
        x = self.x.copy() / 10 + .85
        x[4:] -= .7
        result = self.policies(x)
        self.assertEqual(result["scan"].window[5], 1)
        self.assertEqual(result["scan"].cutoff[5], result["lag1"].cutoff[5])
        self.assertGreater(result["scan"].scan_stat[5], 2.)
        self.assertGreater(result["sgd"].cutoff[1], result["sgd"].cutoff[0])
        self.assertLess(result["sgd"].cutoff[5], result["sgd"].cutoff[4])

    def test_invalid_input_is_not_silently_admitted(self):
        for bad in (np.nan, -1., 1.1, np.inf):
            z = self.x.copy()
            z[0, 0] = bad
            with self.assertRaises(ValueError):
                self.policies(z)


class PairTest(unittest.TestCase):
    def test_schedules_pair_exact_tokens_within_each_sweep_and_across_draws(self):
        for split, n, T in (("val", 5000, 98), ("test", 10000, 196)):
            fixed_tokens = None
            for order in range(24):
                pair = make_orders(n, split, order, CFG)
                a, b = pair["blocked"], pair["interleaved"]
                self.assertEqual(a.origin.shape, (T, 50))
                self.assertTrue(np.all(a.condition == a.condition[:, :1]))
                self.assertTrue(np.all(np.diff(a.condition[::7, 0]) != 0))
                p = align(a, b)
                np.testing.assert_array_equal(p // 2450, np.arange(p.size) // 2450)
                np.testing.assert_array_equal(np.bincount(b.condition.ravel()), T*50//7)
                token = np.sort((7*a.origin + a.condition).ravel())
                if fixed_tokens is None:
                    fixed_tokens = token
                np.testing.assert_array_equal(fixed_tokens, token)
                again = make_orders(n, split, order, CFG)
                np.testing.assert_array_equal(b.origin, again["interleaved"].origin)
                if order == 0:
                    ref = b.origin
                else:
                    self.assertFalse(np.array_equal(ref, b.origin))

    def test_reject_changed_view_and_duplicate_ids(self):
        p = make_orders(5000, "val", 0, CFG)
        a, b = p["blocked"], p["interleaved"]
        for candidate in (Scenario(b.origin, (b.condition + 1) % 7, b.episode_offset),
                          Scenario(np.zeros_like(b.origin), b.condition, b.episode_offset)):
            with self.assertRaises(ValueError):
                align(a, candidate)

    def test_joint_counts_and_error_delta(self):
        a = np.array([1, 1, 1, 0, 0], bool)
        b = np.array([0, 1, 0, 1, 0], bool)
        e = np.array([1, 0, 1, 1, 0], bool)
        p = paired_counts(a, b, e)
        self.assertEqual(p["flip_rate"], 3 / 5)
        self.assertEqual(p["jaccard"], 1 / 4)
        self.assertEqual(p["errors_blocked_only"] - p["errors_interleaved_only"],
                         int((a & e).sum() - (b & e).sum()))
        self.assertEqual(paired_counts(a, a, e)["flip_rate"], 0)

    def test_stream_gap_denominators_episode_positions_and_zero_admissions(self):
        k = np.array([2, 2, 0, 1])
        e = np.array([1, 0, 0, 1])
        all_e = np.array([1, 0, 2, 2])
        d = summarize(k, e, all_e, 2, .5, np.array([0, 1, 0, 1]))
        self.assertEqual(d["risk"], 2/5)
        self.assertEqual(d["wrong_admission_rate"], 2/8)
        self.assertEqual(d["local_gap"], 3/8)
        self.assertEqual(d["global_gap"], 1/8)
        self.assertEqual(d["cancellation"], 2/8)
        self.assertEqual(d["onset_gap"], .5)
        self.assertEqual(d["steady_gap"], .25)
        z = np.zeros_like(k)
        inactive = summarize(z, z, all_e, 2, .5, -np.ones_like(k))
        for field in ["risk", "onset_gap", "steady_gap"]:
            self.assertIsNone(inactive[field])

    def test_actual_mask_count_shapes(self):
        a = np.array([[1, 1], [0, 1]], bool)
        e = np.array([[0, 1], [1, 0]], bool)
        k, wrong = block_counts(a, e)
        np.testing.assert_array_equal(k, [2, 1])
        np.testing.assert_array_equal(wrong, [1, 0])


if __name__ == "__main__":
    unittest.main()
