"""miniai.autograd 逐模块测试：运算、广播、边界与输入校验。"""
import unittest

import numpy as np

from miniai.autograd import Tensor, conv2d, cross_entropy, gelu, max_pool2, param
from miniai.demos import gradcheck


class TestTensorOps(unittest.TestCase):
    def test_division_scalar_and_tensor(self):
        x = param(np.array([4.0, 9.0]))
        y = param(np.array([2.0, 3.0]))
        out = (x / y + 8.0 / x).sum()
        out.backward()
        # d/dx: 1/y - 8/x^2 ; d/dy: -x/y^2
        np.testing.assert_allclose(x.grad, [0.5 - 0.5, 1 / 3 - 8 / 81])
        np.testing.assert_allclose(y.grad, [-1.0, -1.0])
        self.assertTrue(gradcheck("div", lambda a, b: a / b, (3,), (3,)))

    def test_matmul_plain_array_and_rmatmul(self):
        x = param(np.ones((2, 2)))
        ((x @ np.ones((2, 3))).sum()).backward()
        np.testing.assert_allclose(x.grad, np.full((2, 2), 3.0))
        y = param(np.ones((2, 2)))
        ((np.ones((3, 2)) @ y).sum()).backward()
        np.testing.assert_allclose(y.grad, np.full((2, 2), 3.0))

    def test_mean_tuple_and_negative_axis(self):
        x = param(np.arange(6.0).reshape(2, 3))
        self.assertAlmostEqual(float(x.mean(axis=(0, 1)).data), 2.5)
        np.testing.assert_allclose(x.mean(axis=-1).data, [1.0, 4.0])
        x.mean(axis=(0, 1)).backward()
        np.testing.assert_allclose(x.grad, np.full((2, 3), 1 / 6))

    def test_sum_tuple_axis_backward(self):
        x = param(np.ones((2, 3, 4)))
        x.sum(axis=(0, 2)).backward()
        np.testing.assert_allclose(x.grad, np.ones((2, 3, 4)))

    def test_max_keepdims_and_ties(self):
        x = param(np.array([[1.0, 3.0, 3.0]]))
        out = x.max(axis=1, keepdims=True)
        self.assertEqual(out.data.shape, (1, 1))
        out.sum().backward()
        np.testing.assert_allclose(x.grad, [[0.0, 0.5, 0.5]])

    def test_pow_zero_gradient_at_zero(self):
        x = param(np.array([0.0, 2.0]))
        (x ** 0).sum().backward()
        np.testing.assert_allclose(x.grad, [0.0, 0.0])

    def test_backward_twice_accumulates_leaf_only(self):
        x = param(np.array([2.0]))
        y = (x * x).sum()
        y.backward()
        y.backward()
        # 叶子梯度累加 4+4；中间节点不能把旧梯度再传播一遍（旧实现得 12）
        np.testing.assert_allclose(x.grad, [8.0])

    def test_gradient_accumulation_across_graphs(self):
        x = param(np.array([3.0]))
        (x * 2).sum().backward()
        (x * 5).sum().backward()
        np.testing.assert_allclose(x.grad, [7.0])

    def test_relu_tanh_softmax_values(self):
        x = Tensor(np.array([-1.0, 0.0, 2.0]))
        np.testing.assert_allclose(x.relu().data, [0.0, 0.0, 2.0])
        s = Tensor(np.array([[1000.0, 1000.0]])).softmax(-1)
        np.testing.assert_allclose(s.data, [[0.5, 0.5]])
        self.assertTrue(np.all(np.isfinite(Tensor(np.array([500.0])).tanh().data)))

    def test_gelu_at_zero(self):
        self.assertAlmostEqual(float(gelu(Tensor(np.array([0.0]))).data[0]), 0.0)


class TestCrossEntropyValidation(unittest.TestCase):
    def test_rejects_negative_and_oob_labels(self):
        logits = Tensor(np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            cross_entropy(logits, np.array([-1, 0]))
        with self.assertRaises(ValueError):
            cross_entropy(logits, np.array([3, 0]))

    def test_rejects_empty_and_bad_weights(self):
        with self.assertRaises(ValueError):
            cross_entropy(Tensor(np.zeros((0, 3))), np.array([], dtype=int))
        with self.assertRaises(ValueError):
            cross_entropy(Tensor(np.zeros((2, 3))), np.array([0, 1]),
                          weights=np.ones(3))
        with self.assertRaises(ValueError):
            cross_entropy(Tensor(np.zeros(3)), np.array([0]))

    def test_accepts_list_labels(self):
        loss = cross_entropy(Tensor(np.zeros((2, 3))), [0, 2])
        self.assertAlmostEqual(float(loss.data), np.log(3))


class TestConvPool(unittest.TestCase):
    def test_rectangular_kernel(self):
        x = param(np.random.default_rng(0).normal(size=(2, 2, 5, 6)))
        w = param(np.random.default_rng(1).normal(size=(3, 2, 3, 5)))
        b = param(np.zeros(3))
        out = conv2d(x, w, b, pad=1)
        self.assertEqual(out.data.shape, (2, 3, 5, 4))
        self.assertTrue(gradcheck("conv-rect", lambda a, k, c: conv2d(a, k, c, 1),
                                  (1, 2, 4, 5), (2, 2, 3, 5), (2,)))

    def test_conv_validation(self):
        x, w, b = Tensor(np.zeros((1, 1, 4, 4))), param(np.zeros((2, 1, 3, 3))), param(np.zeros(2))
        with self.assertRaises(ValueError):
            conv2d(x, w, b, pad=-1)
        with self.assertRaises(ValueError):  # 通道不匹配
            conv2d(x, param(np.zeros((2, 3, 3, 3))), b)
        with self.assertRaises(ValueError):  # 核比填充后输入还大
            conv2d(x, param(np.zeros((2, 1, 9, 9))), b, pad=0)
        with self.assertRaises(ValueError):  # bias 形状不对
            conv2d(x, w, param(np.zeros(5)))

    def test_max_pool_odd_size_crops(self):
        x = param(np.arange(20.0).reshape(1, 1, 5, 4))
        out = max_pool2(x)
        self.assertEqual(out.data.shape, (1, 1, 2, 2))
        out.sum().backward()
        # 被裁掉的最后一行梯度为 0
        np.testing.assert_allclose(x.grad[0, 0, 4], np.zeros(4))
        self.assertEqual(float(x.grad.sum()), 4.0)

    def test_max_pool_too_small(self):
        with self.assertRaises(ValueError):
            max_pool2(Tensor(np.ones((1, 1, 1, 4))))


if __name__ == "__main__":
    unittest.main()
