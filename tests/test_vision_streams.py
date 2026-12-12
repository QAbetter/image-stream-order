"""Offline regression checks. No downloads or access to benchmark test data."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from src import vision_streams as v

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/vision.json").read_text(encoding="utf-8"))


class VisionChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_split_uniqueness_and_stratification(self):
        y = np.repeat(np.arange(10), 6000)
        first, second = [v.split_origins(y, CFG) for _ in range(2)]
        self.assertEqual(list(map(len, first.values())), [50000, 5000, 5000])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(first.values()))), np.arange(len(y)))
        for k in first:
            np.testing.assert_array_equal(first[k], second[k])
            np.testing.assert_array_equal(np.bincount(y[first[k]]), np.full(10, len(first[k]) // 10))

    def test_transform_pairs_and_ranges(self):
        a = np.full((32, 28, 28), .5, np.float32)
        def make(name, split="val"):
            return v.view(a, CFG, "mnist", split, name)
        for c in CFG["conditions"]:
            x = make(c)
            np.testing.assert_array_equal(x, make(c))
            self.assertEqual(x.shape, a.shape)
            self.assertTrue((x >= 0).all() and (x <= 1).all())
        self.assertFalse(np.array_equal(make("noise1"), make("noise1", "test")))
        expected = np.clip(.5 + (make("noise1") - .5) * (.35 / .15), 0, 1)
        np.testing.assert_allclose(make("noise2"), expected, atol=2e-7)
        np.testing.assert_allclose(make("blur1"), a)

    def test_cardinal_direction_shared_severity_and_no_wrap(self):
        a = np.zeros((20, 28, 28), dtype=np.float32)
        a[:, 14, 14] = 1
        offsets = []
        for d, c in [(2, "translate1"), (5, "translate2")]:
            b = v.view(a, CFG, "fashion", "val", c)
            dr = np.argwhere(b == 1)[:, 1:] - 14
            np.testing.assert_array_equal(np.abs(dr).sum(1), np.full(20, d))
            offsets.append(dr / d)
            edge = v.view(np.ones_like(a), CFG, "fashion", "val", c)
            np.testing.assert_array_equal(edge.sum((1, 2)), np.full(20, (28 - d) * 28))
        np.testing.assert_array_equal(*offsets)

    def test_analytic_confidence_and_no_pickle_roundtrip(self):
        x = np.zeros((11, 28, 28), np.float32)
        model = v.network(CFG)
        model.requires_grad_(False)
        for param in model.parameters():
            param.zero_()
        model[-1].bias[3] = np.log(2.)
        score, margin, pred = v.infer(model, x, 7)
        np.testing.assert_allclose(score, 2 / 11, rtol=1e-6)
        np.testing.assert_allclose(margin, 1 / 11, rtol=1e-6)
        np.testing.assert_array_equal(pred, np.full(len(x), 3))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            v.save_arrays(path, **{k: a.numpy() for k, a in model.state_dict().items()})
            restored = v.restore(path, CFG)
            for left, right in zip((score, margin, pred), v.infer(restored, x, 7)):
                np.testing.assert_array_equal(left, right)

    def test_reject_unverified_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mnist/train-images-idx3-ubyte.gz"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"not an IDX archive")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                v.source_file(tmp, CFG, "mnist", path.name)

    def test_no_cross_row_blur(self):
        a = np.zeros((3, 28, 28), np.float32)
        a[1] = 1
        np.testing.assert_array_equal(v.view(a, CFG, "mnist", "val", "blur2"), a)


if __name__ == "__main__":
    unittest.main()
