"""mini-ai 自动化测试（标准库 unittest，零额外依赖）。

运行：python -m unittest discover -s tests -v
"""
import unittest

import numpy as np

from miniai import (
    CNN,
    GPT,
    MLP,
    Adam,
    CartPole,
    LayerNorm,
    Tensor,
    conv2d,
    cross_entropy,
    gelu,
    gradcheck,
    kmeans,
    make_shapes,
    make_spirals,
    max_pool2,
)


class TestGradients(unittest.TestCase):
    """反向传播 vs 数值微分：拆分后梯度必须仍然正确。"""

    def test_matmul_grad(self):
        self.assertTrue(gradcheck("matmul", lambda a, b: a @ b, (2, 3, 4), (4, 5)))

    def test_softmax_grad(self):
        self.assertTrue(gradcheck("softmax", lambda a: a.softmax(-1), (3, 5)))

    def test_layernorm_grad(self):
        ln = LayerNorm(4)
        self.assertTrue(gradcheck("layernorm", lambda a: ln(a), (3, 4)))

    def test_conv2d_grad(self):
        self.assertTrue(
            gradcheck("conv2d", lambda x, w, b: conv2d(x, w, b, 1),
                      (2, 2, 5, 5), (3, 2, 3, 3), (3,))
        )

    def test_max_pool_grad(self):
        self.assertTrue(gradcheck("pool", lambda a: max_pool2(a), (1, 2, 4, 4)))

    def test_gelu_grad(self):
        self.assertTrue(gradcheck("gelu", lambda a: gelu(a), (3, 4)))

    def test_cross_entropy_grad(self):
        y = np.array([1, 0, 3, 2])
        self.assertTrue(gradcheck("ce", lambda a: cross_entropy(a, y), (4, 5)))

    def test_broadcast_add_grad(self):
        # 广播梯度还原：(3,1) + (1,4)
        self.assertTrue(gradcheck("broadcast", lambda a, b: a + b, (3, 1), (1, 4)))


class TestModels(unittest.TestCase):
    def test_mlp_learns_spirals(self):
        X, y = make_spirals(n=60, seed=0)
        net = MLP([2, 32, 3], seed=0)
        opt = Adam(net.params, lr=0.01)
        first = last = None
        for step in range(300):
            loss = cross_entropy(net(X), y)
            if step == 0:
                first = float(loss.data)
            last = float(loss.data)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(last, first * 0.5)
        acc = (net(X).data.argmax(axis=1) == y).mean()
        self.assertGreater(acc, 0.8)

    def test_kmeans_recovers_clusters(self):
        rng = np.random.default_rng(0)
        centers = np.array([[0.0, 0.0], [5.0, 5.0], [0.0, 5.0]])
        X = np.vstack([c + rng.normal(0, 0.3, (40, 2)) for c in centers])
        labels, found = kmeans(X, 3, seed=0)
        # 每个真实簇应主要落入同一个预测簇
        for i in range(3):
            chunk = labels[i * 40:(i + 1) * 40]
            majority = np.bincount(chunk, minlength=3).max()
            self.assertGreaterEqual(majority, 36)
        self.assertEqual(found.shape, (3, 2))

    def test_cnn_forward_shape(self):
        X, y = make_shapes(8, seed=0)
        cnn = CNN(seed=0)
        logits = cnn(X)
        self.assertEqual(logits.data.shape, (8, 4))
        self.assertEqual(cnn.predict(X).shape, (8,))

    def test_gpt_forward_and_generate(self):
        gpt = GPT(vocab=10, block=8, d=16, heads=2, layers=1, seed=0)
        logits = gpt(np.array([[1, 2, 3]]))
        self.assertEqual(logits.data.shape, (1, 3, 10))
        ids = gpt.generate([1, 2], 5, seed=0)
        self.assertEqual(len(ids), 7)
        self.assertTrue(all(0 <= i < 10 for i in ids))

    def test_cartpole_step(self):
        env = CartPole(seed=0)
        s = env.reset()
        self.assertEqual(s.shape, (4,))
        s2, reward, done = env.step(1)
        self.assertEqual(s2.shape, (4,))
        self.assertEqual(reward, 1.0)
        self.assertIsInstance(done, (bool, np.bool_))

    def test_tensor_backward_simple(self):
        x = Tensor(np.array([2.0]), requires_grad=True)
        y = (x * x).sum()
        y.backward()
        self.assertAlmostEqual(float(x.grad[0]), 4.0)


class TestCompatibility(unittest.TestCase):
    def test_legacy_single_file_imports(self):
        import mini_ai

        for name in ["Tensor", "MLP", "CNN", "GPT", "CartPole", "kmeans", "selftest",
                     "line_chart_svg", "decision_boundary_svg", "demo_viz",
                     "save_weights", "load_weights", "load_model",
                     "inspect_weights", "CheckpointError", "demo_weights",
                     "save_checkpoint", "load_checkpoint",
                     "inspect_checkpoint", "periodic_checkpoint_path"]:
            self.assertTrue(hasattr(mini_ai, name), name)
        self.assertEqual(
            sorted(mini_ai.DEMOS),
            ["cnn", "gpt", "kmeans", "mlp", "rl", "selftest", "viz", "weights"],
        )


if __name__ == "__main__":
    unittest.main()
