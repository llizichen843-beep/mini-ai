"""miniai.cnn / gpt / rl 逐模块测试：形状、边界与输入校验。"""
import unittest

import numpy as np

from miniai.cnn import CNN, make_shapes
from miniai.gpt import GPT
from miniai.nn import MLP
from miniai.rl import CartPole, render_cartpole, rollout


class TestCNNModule(unittest.TestCase):
    def test_make_shapes_validation(self):
        X, y = make_shapes(6, seed=0)
        self.assertEqual(X.shape, (6, 1, 12, 12))
        self.assertTrue(set(y.tolist()) <= {0, 1, 2, 3})
        for kw in ({"n": 0}, {"size": 0}, {"noise": -1.0}):
            n = kw.pop("n", 4)
            with self.assertRaises(ValueError, msg=str(kw)):
                make_shapes(n, **kw)

    def test_cnn_rejects_wrong_input_size_clearly(self):
        cnn = CNN(seed=0)
        with self.assertRaises(ValueError):
            cnn(np.zeros((2, 1, 16, 16)))
        with self.assertRaises(ValueError):
            cnn(np.zeros((2, 3, 12, 12)))

    def test_cnn_custom_size(self):
        cnn = CNN(seed=0, size=16)
        self.assertEqual(cnn(np.zeros((2, 1, 16, 16))).data.shape, (2, 4))


class TestGPTModule(unittest.TestCase):
    def test_rejects_indivisible_heads(self):
        with self.assertRaises(ValueError):
            GPT(vocab=10, block=8, d=18, heads=4, layers=1)
        with self.assertRaises(ValueError):
            GPT(vocab=0, block=8, d=16, heads=2, layers=1)

    def test_forward_validation(self):
        gpt = GPT(vocab=10, block=4, d=16, heads=2, layers=1, seed=0)
        with self.assertRaises(ValueError):   # 超过上下文长度
            gpt(np.array([[1, 2, 3, 4, 5]]))
        with self.assertRaises(ValueError):   # 负 id 不能静默回绕
            gpt(np.array([[-1, 2]]))
        with self.assertRaises(ValueError):   # id 超词表
            gpt(np.array([[10, 2]]))

    def test_generate_validation(self):
        gpt = GPT(vocab=10, block=8, d=16, heads=2, layers=1, seed=0)
        with self.assertRaises(ValueError):
            gpt.generate([], 3)
        with self.assertRaises(ValueError):
            gpt.generate([1], 3, temperature=0)
        with self.assertRaises(ValueError):
            gpt.generate([1], -1)
        with self.assertRaises(ValueError):
            gpt.generate([-1], 2)
        self.assertEqual(gpt.generate([1, 2], 0), [1, 2])

    def test_causal_mask_no_future_leak(self):
        gpt = GPT(vocab=10, block=8, d=16, heads=2, layers=1, seed=0)
        a = gpt(np.array([[1, 2, 3, 4]])).data
        b = gpt(np.array([[1, 2, 9, 9]])).data
        np.testing.assert_allclose(a[0, :2], b[0, :2], atol=1e-10)


class TestRLModule(unittest.TestCase):
    def test_step_before_reset_and_bad_action(self):
        env = CartPole(seed=0)
        with self.assertRaises(RuntimeError):
            env.step(1)
        env.reset()
        with self.assertRaises(ValueError):
            env.step(2)
        with self.assertRaises(ValueError):
            env.step(-1)

    def test_max_steps_terminates(self):
        env = CartPole(seed=0, max_steps=3)
        env.reset()
        dones = [env.step(0)[2] for _ in range(3)]
        self.assertEqual(dones, [False, False, True])
        with self.assertRaises(ValueError):
            CartPole(max_steps=0)

    def test_rollout_greedy_deterministic_lengths(self):
        env = CartPole(seed=0, max_steps=50)
        policy = MLP([4, 8, 2], seed=0)
        rng = np.random.default_rng(0)
        S, A, R = rollout(env, policy, rng, greedy=True)
        self.assertEqual(len(S), len(A))
        self.assertEqual(len(A), len(R))
        self.assertLessEqual(len(R), 50)

    def test_render_width(self):
        out = render_cartpole(np.array([0.0, 0.0, 0.0, 0.0]), width=21)
        self.assertEqual([len(r) for r in out.split("\n")], [21, 21])
        with self.assertRaises(ValueError):
            render_cartpole(np.zeros(4), width=0)


if __name__ == "__main__":
    unittest.main()
