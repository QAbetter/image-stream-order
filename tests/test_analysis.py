"""Hand-computable checks of the paired analysis, not benchmark measurements."""
from itertools import product
import unittest

import numpy as np
import pandas as pd
from scipy.stats import t

from scripts.audit_decisions import check_pair_counts, geometry, representation
from scripts.analyze import comparisons, mc_contrast, summarize, validate_pairs, validate_summary


class AnalysisTests(unittest.TestCase):
    def test_order_is_the_only_interval_unit(self):
        records = []
        for schedule, order, seed, method in product(
                ["blocked", "interleaved"], range(3), range(2), ["lag1", "lag4", "scan"]):
            # A large fit main effect should cancel within a matched contrast.
            local = .3 * seed + {"lag1": .1, "lag4": .3, "scan": .1 * order}[method]
            records.append(dict(dataset="x", split="val", score="msp", order=order,
                                schedule=schedule, target=.8, seed=seed, method=method,
                                local_gap=local))
        d = pd.DataFrame(records).sample(frac=1, random_state=31)
        estimates, orders, cells = comparisons(d)
        self.assertEqual(len(estimates), 4)
        self.assertEqual(len(orders), 12)
        self.assertEqual(len(cells), 24)
        self.assertTrue((orders.n_cells == 2).all())
        self.assertTrue((estimates.n_orders == 3).all())
        np.testing.assert_allclose(estimates["mean"], [0, -.2, 0, -.2], atol=1e-14)
        np.testing.assert_allclose(estimates.sd_order, .1)
        np.testing.assert_allclose(estimates.mc_se, .1 / np.sqrt(3))
        np.testing.assert_allclose(estimates.hi - estimates["mean"],
                                   t.ppf(.99375, 2) * .1 / np.sqrt(3))
        self.assertAlmostEqual(estimates.loo_min.iloc[0], -.05)
        self.assertAlmostEqual(estimates.loo_max.iloc[0], .05)
        self.assertAlmostEqual(estimates.p_bonferroni.iloc[0], 1.0)
        with self.assertRaisesRegex(ValueError, "missing paired"):
            comparisons(d.iloc[1:])

    def test_mc_constant_not_overconfident(self):
        result = mc_contrast([.02] * 24)
        for key in ["lo", "hi", "p_bonferroni"]:
            self.assertTrue(np.isnan(result[key]))
        self.assertAlmostEqual(result["mean"], .02)
        with self.assertRaises(ValueError):
            mc_contrast([np.nan, 0])

    def test_descriptive_fit_not_stream_sd(self):
        d = pd.DataFrame({"seed": [0, 0, 1, 1], "method": ["lag4"] * 4,
                          "risk": [0, .4, .4, .6], "n": [2, 2, 2, 2]})
        a = summarize(d, ["method"], ["risk"], ["n"]).iloc[0]
        self.assertAlmostEqual(a.risk_mean, .35)
        self.assertAlmostEqual(a.risk_sd, .3 / np.sqrt(2))
        self.assertEqual(a.n_total, 8)
        self.assertEqual(a.risk_defined, 4)
        b = summarize(d.assign(risk=np.nan), ["method"], ["risk"], ["n"]).iloc[0]
        self.assertTrue(np.isnan(b.risk_mean))
        self.assertEqual(b.risk_defined, 0)

    def test_cell_accounting_and_sign(self):
        pair = dict(dataset="x", seed=0, split="val", order=0, score="msp",
                    target=.8, method="lag1", n=10)
        f = pd.DataFrame([{**pair, "both": 5, "neither": 1, "blocked_only": 1,
                           "interleaved_only": 3, "errors_both": 2, "errors_neither": 1,
                           "errors_blocked_only": 0, "errors_interleaved_only": 1,
                           "flip_rate": .4, "jaccard": 5/9}])
        d = pd.DataFrame([{**pair, "all_errors": 4, "accepted": a, "accepted_errors": e,
                           "schedule": s} for s, a, e in
                          [("interleaved", 8, 3), ("blocked", 6, 2)]])
        validate_pairs(d, f)
        for k, value in [("signed_change", -.2), ("wrong_change", -.1),
                         ("volume", -.08), ("reallocation", -.02)]:
            self.assertAlmostEqual(f[k].iloc[0], value)
        with self.assertRaisesRegex(ValueError, "fixed policy flipped"):
            validate_pairs(d.assign(method="fixed"), f.assign(method="fixed"))
        with self.assertRaisesRegex(ValueError, "total errors"):
            validate_pairs(d, f.assign(errors_neither=0))
        with self.assertRaisesRegex(ValueError, "population"):
            validate_pairs(d.assign(order=1), f)

    def test_summary_checks_definition_not_just_range(self):
        cfg = dict(datasets=["x"], seeds=[0], scores=["msp"], targets=[.8],
                   schedule=["blocked", "interleaved"], orders=1, primary=["fixed"],
                   ablation=[], block_size=5, conditions=["a", "b"], episode_blocks=2,
                   split_sweeps={"val": 1})
        d = pd.DataFrame([dict(dataset="x", seed=0, score="msp", target=.8, order=0,
                               split="val", schedule=s, method="fixed", n=20, n_blocks=4,
                               block_size=5, accepted=16, all_errors=6, accepted_errors=3,
                               risk=3/16, wrong_admission_rate=.15, coverage=.8,
                               signed_gap=0, global_gap=0, local_gap=m, cancellation=m,
                               onset_gap=o, steady_gap=o)
                          for s, m, o in [("blocked", .2, .2), ("interleaved", 0, np.nan)]])
        validate_summary(d, cfg, "val")
        self.assertTrue((d.full_error == .3).all())
        with self.assertRaisesRegex(ValueError, "wrong|arrival"):
            validate_summary(d.assign(wrong_admission_rate=.09), cfg, "val")
        with self.assertRaisesRegex(ValueError, "duplicate stream"):
            validate_summary(pd.concat([d, d]), cfg, "val")
        with self.assertRaisesRegex(ValueError, "cancellation"):
            validate_summary(d.assign(cancellation=.05), cfg, "val")


class MaskAuditTests(unittest.TestCase):
    def test_pairs_catch_swapped_errors_even_if_totals_match(self):
        # Same accepted count on both sides; an error changes admissions.
        masks = [np.array([[0, 0, 1, 1]], dtype="uint8"),
                 np.array([[0, 1, 0, 1]], dtype="uint8")]
        y = np.array([False, True, False, True])
        true = pd.DataFrame([dict(neither=1, blocked_only=1, interleaved_only=1, both=1,
                                  errors_neither=0, errors_blocked_only=0,
                                  errors_interleaved_only=1, errors_both=1)])
        check_pair_counts(true, masks, [y, y])
        with self.assertRaises(AssertionError):
            check_pair_counts(true, masks[::-1], [y, y])

    def test_first_block_excluded_from_switches(self):
        # B=10, t=0 has error 80 pp; t=2 (the sole switch) has error 10 pp.
        d = pd.DataFrame([dict(target=.8, schedule="blocked", local_gap=.275, global_gap=.175,
                               signed_gap=-.175, cancellation=.10, excess=.05,
                               deficit=.225, onset_gap=.1, steady_gap=.1)])
        counts = np.array([[0, 8, 7, 10]])
        cfg = {"episode_blocks": 2, "block_size": 10}
        geometry(d, counts, cfg)
        with self.assertRaises(AssertionError):
            geometry(d.assign(onset_gap=.45), counts, cfg)

    def test_same_origin_view_assignment_across_orders(self):
        cfg = dict(base_seed=77, conditions=["clean", "shift"], split_sweeps={"val": 2},
                   episode_blocks=2, block_size=3)
        blocks, shuffle = representation(cfg, "val", 0, 30)
        again, _ = representation(cfg, "val", 9, 30)
        self.assertFalse(np.array_equal(blocks, shuffle))
        self.assertFalse(np.array_equal(blocks, again))
        self.assertEqual(len(np.unique(blocks % 30)), 24)
        np.testing.assert_array_equal(np.sort(again), np.sort(blocks))
        np.testing.assert_array_equal(np.sort(shuffle), np.sort(blocks))


if __name__ == "__main__":
    unittest.main()
