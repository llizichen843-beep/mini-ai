"""miniai.tools 逐模块测试：螺旋数据、K-Means、终端可视化。"""
import unittest
import warnings

import numpy as np

from miniai.tools import ascii_map, kmeans, make_spirals, sparkline


class TestMakeSpirals(unittest.TestCase):
    def test_shape_and_labels(self):
        X, y = make_spirals(n=10, k=3, seed=0)
        self.assertEqual(X.shape, (30, 2))
        self.assertEqual(sorted(set(y.tolist())), [0, 1, 2])

    def test_rejects_bad_args(self):
        for kw in ({"n": 0}, {"k": 0}, {"noise": -0.1}):
            with self.assertRaises(ValueError, msg=str(kw)):
                make_spirals(**kw)


class TestKMeans(unittest.TestCase):
    def test_identical_points_do_not_crash(self):
        labels, centers = kmeans(np.ones((10, 2)), 3, seed=0)
        self.assertEqual(centers.shape, (3, 2))
        self.assertTrue(np.all(np.isfinite(centers)))
        self.assertEqual(len(labels), 10)

    def test_more_clusters_than_distinct_points(self):
        X = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0], [5.0, 5.0]])
        labels, centers = kmeans(X, 4, seed=0)
        self.assertEqual(centers.shape, (4, 2))
        self.assertTrue(np.all(np.isfinite(centers)))

    def test_rejects_bad_args(self):
        X = np.arange(12.0).reshape(6, 2)
        for kw in ({"k": 0}, {"k": 7}, {"n_init": 0}, {"iters": 0}):
            k = kw.pop("k", 2)
            with self.assertRaises(ValueError, msg=str(kw)):
                kmeans(X, k, **kw)
        with self.assertRaises(ValueError):
            kmeans(np.ones(5), 2)          # 不是二维
        with self.assertRaises(ValueError):
            kmeans(np.array([[np.nan, 0.0], [1.0, 1.0]]), 2)

    def test_extreme_finite_scales_do_not_overflow_or_underflow(self):
        # 1e200 直接平方溢出为 inf (概率变 NaN 报错), 1e-200
        # 平方下溢为 0 (距离全为 0, 标签全挤到一类); 缩放后
        # 应与单位量级得到同样的左右两簇, 且无 RuntimeWarning.
        base = np.array([[1.0, 0.0], [-1.0, 0.0],
                         [1.0, 1.0], [-1.0, 1.0]])
        for factor in (1e200, 1e-200):
            with self.subTest(factor=factor):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    labels, centers = kmeans(base * factor, 2, seed=0)
                self.assertEqual(labels[0], labels[2])
                self.assertEqual(labels[1], labels[3])
                self.assertNotEqual(labels[0], labels[1])
                order = np.argsort(centers[:, 0])
                np.testing.assert_allclose(
                    centers[order] / factor,
                    [[-1.0, 0.5], [1.0, 0.5]], rtol=1e-12)

    def test_deterministic_with_seed(self):
        X = np.random.default_rng(0).normal(size=(30, 2))
        a = kmeans(X, 3, seed=1)
        b = kmeans(X, 3, seed=1)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_allclose(a[1], b[1])


class TestViz(unittest.TestCase):
    def test_sparkline_empty_and_constant(self):
        self.assertEqual(sparkline([]), "")
        self.assertEqual(len(sparkline([1.0, 1.0, 1.0])), 3)
        self.assertEqual(sparkline([0.0, 1.0])[-1], "█")

    def test_ascii_map_multidigit_labels_keep_width(self):
        rows = ascii_map(lambda X: np.zeros(len(X), dtype=int),
                         np.array([[0.0, 0.0], [1.0, 1.0]]),
                         np.array([0, 10]), w=5, h=3).split("\n")
        self.assertEqual([len(r) for r in rows], [5, 5, 5])

    def test_ascii_map_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            ascii_map(lambda X: np.zeros(len(X), dtype=int),
                      np.empty((0, 2)), np.array([], dtype=int))

    def test_sparkline_extreme_finite_values(self):
        # hi-lo 直接作差溢出为 inf 时比例变 NaN, 曾抛 ValueError
        self.assertEqual(sparkline([-1e308, 0.0, 1e308]), "▁▅█")
        self.assertEqual(sparkline([1e308, -1e308]), "█▁")

    def test_sparkline_rejects_non_numeric(self):
        with self.assertRaises(ValueError):
            sparkline(["a", "b"])

    def test_ascii_map_float_labels_keep_width(self):
        rows = ascii_map(lambda X: np.zeros(len(X), dtype=int),
                         np.array([[0.0, 0.0], [1.0, 1.0]]),
                         np.array([1.5, 2.0]), w=5, h=3).split("\n")
        self.assertEqual([len(r) for r in rows], [5, 5, 5])
        self.assertIn("2", "".join(rows))  # 整数值浮点标签显示整数位

    def test_ascii_map_rejects_non_finite_and_bad_size(self):
        predict = lambda X: np.zeros(len(X), dtype=int)  # noqa: E731
        with self.assertRaises(ValueError):
            ascii_map(predict, np.array([[0.0, np.nan]]), np.array([0]))
        for kw in ({"w": 2.5}, {"h": True}, {"w": 0}):
            with self.assertRaises(ValueError, msg=str(kw)):
                ascii_map(predict, np.array([[0.0, 0.0]]), np.array([0]), **kw)


if __name__ == "__main__":
    unittest.main()
