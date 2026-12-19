"""miniai.nn 逐模块测试：Adam、clip_grad、MLP、Dense、LayerNorm。"""
import unittest

import numpy as np

from miniai.autograd import param
from miniai.nn import Adam, Dense, LayerNorm, MLP, clip_grad


class TestAdam(unittest.TestCase):
    def test_accepts_generator_of_params(self):
        p = param(np.zeros(2))
        opt = Adam((q for q in [p]), lr=0.1)
        p.grad = np.ones(2)
        opt.step()
        self.assertTrue(np.all(p.data < 0))

    def test_rejects_bad_hyperparams(self):
        p = param(np.zeros(1))
        for kw in ({"lr": -0.1}, {"b1": 1.0}, {"b2": 1.0}, {"b1": -0.1}, {"eps": 0}):
            with self.assertRaises(ValueError, msg=str(kw)):
                Adam([p], **kw)

    def test_step_skips_params_without_grad(self):
        p, q = param(np.zeros(1)), param(np.zeros(1))
        opt = Adam([p, q], lr=0.1)
        p.grad = np.ones(1)
        opt.step()
        np.testing.assert_allclose(q.data, [0.0])
        opt.zero_grad()
        self.assertIsNone(p.grad)

    def test_minimizes_quadratic(self):
        p = param(np.array([3.0]))
        opt = Adam([p], lr=0.1)
        for _ in range(200):
            opt.zero_grad()
            (p * p).sum().backward()
            opt.step()
        self.assertLess(abs(float(p.data[0])), 0.1)


class TestClipGrad(unittest.TestCase):
    def test_clips_to_max_norm(self):
        p = param(np.zeros(2))
        p.grad = np.array([3.0, 4.0])
        norm = clip_grad([p], 1.0)
        self.assertAlmostEqual(norm, 5.0)
        self.assertAlmostEqual(float(np.linalg.norm(p.grad)), 1.0)

    def test_rejects_negative_max_norm(self):
        p = param(np.zeros(2))
        p.grad = np.array([3.0, 4.0])
        with self.assertRaises(ValueError):
            clip_grad([p], -1.0)

    def test_zero_max_norm_zeroes_grads_and_empty_ok(self):
        p = param(np.zeros(2))
        p.grad = np.array([3.0, 4.0])
        clip_grad([p], 0.0)
        np.testing.assert_allclose(p.grad, [0.0, 0.0])
        self.assertEqual(clip_grad([], 1.0), 0.0)


class TestLayers(unittest.TestCase):
    def test_mlp_rejects_bad_sizes(self):
        for sizes in ([2], [], [2, 0, 3], [2, -1], [2.5, 3]):
            with self.assertRaises(ValueError, msg=str(sizes)):
                MLP(sizes)

    def test_dense_rejects_bad_dims(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            Dense(0, 3, rng)
        with self.assertRaises(ValueError):
            Dense(3, 0, rng)

    def test_layernorm_normalizes_and_validates(self):
        ln = LayerNorm(4)
        x = param(np.array([[1.0, 2.0, 3.0, 4.0]]))
        out = ln(x).data
        self.assertAlmostEqual(float(out.mean()), 0.0, places=6)
        self.assertAlmostEqual(float(out.var()), 1.0, places=4)
        with self.assertRaises(ValueError):
            LayerNorm(0)
        with self.assertRaises(ValueError):
            ln(param(np.ones((2, 5))))


if __name__ == "__main__":
    unittest.main()
