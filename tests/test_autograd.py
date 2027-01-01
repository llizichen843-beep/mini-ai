"""miniai.autograd 逐模块测试：运算、广播、边界与输入校验。"""
import unittest
import warnings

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

    def test_matmul_1d_operands_backward(self):
        # NumPy 把一维操作数提升为行/列向量再挤掉补的轴; 旧实现
        # 反向对一维数组 swapaxes(-1, -2) 直接抛 AxisError, 即
        # 向量 @ 权重矩阵前向正常、backward 全崩
        x = param(np.array([1.0, 2.0, 3.0]))
        w = param(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
        ((x @ w) * np.array([2.0, -1.0])).sum().backward()
        np.testing.assert_allclose(x.grad, [2.0, -1.0, 1.0])
        np.testing.assert_allclose(w.grad, [[2.0, -1.0], [4.0, -2.0], [6.0, -3.0]])

        a = param(np.array([[1.0, 2.0], [3.0, 4.0]]))
        v = param(np.array([1.0, -1.0]))
        ((a @ v) * np.array([2.0, 3.0])).sum().backward()
        np.testing.assert_allclose(a.grad, [[2.0, -2.0], [3.0, -3.0]])
        np.testing.assert_allclose(v.grad, [11.0, 16.0])

        x = param(np.array([1.0, 2.0]))
        v = param(np.array([3.0, 4.0]))
        (x @ v).backward()  # 一维 @ 一维得标量
        np.testing.assert_allclose(x.grad, [3.0, 4.0])
        np.testing.assert_allclose(v.grad, [1.0, 2.0])

        # 一维与批量矩阵相乘: 向量梯度须跨批量轴累加
        x = param(np.array([1.0, 2.0]))
        b = param(np.arange(12.0).reshape(2, 2, 3))
        (x @ b).sum().backward()
        np.testing.assert_allclose(x.grad, [24.0, 42.0])
        np.testing.assert_allclose(
            b.grad, [[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]] * 2)

        a = param(np.arange(12.0).reshape(2, 3, 2))
        v = param(np.array([1.0, -1.0]))
        (a @ v).sum().backward()
        np.testing.assert_allclose(v.grad, [30.0, 36.0])
        np.testing.assert_allclose(a.grad, np.broadcast_to([1.0, -1.0], (2, 3, 2)))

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

    def test_relu_neg_inf_clamps_to_zero(self):
        # 旧实现 data * (data > 0): -Inf * 0 = NaN, 本应钳到 0
        # 的 -Inf 变 NaN 静默毒化下游, 还刷 RuntimeWarning
        x = param(np.array([-np.inf, -1.0, 0.0, 2.0, np.inf, np.nan]))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            y = x.relu()
            y.sum().backward()
        np.testing.assert_allclose(y.data[:5], [0.0, 0.0, 0.0, 2.0, np.inf])
        self.assertTrue(np.isnan(y.data[5]))  # NaN 仍透传, 不被吞掉
        np.testing.assert_allclose(x.grad, [0.0, 0.0, 0.0, 1.0, 1.0, 0.0])

    def test_softmax_rejects_nonfinite_slice_max(self):
        # 旧实现对 NaN/+Inf/全 -Inf 切片静默给出整行 NaN 与 NaN 梯度
        for bad in (np.nan, np.inf):
            with self.assertRaises(ValueError):
                Tensor(np.array([[bad, 0.0]])).softmax(-1)
        with self.assertRaises(ValueError):
            Tensor(np.array([[-np.inf, -np.inf]])).softmax(-1)
        # 只有一行坏也要拒绝, 不能让好行掩盖坏行; axis=0 同理
        with self.assertRaises(ValueError):
            Tensor(np.array([[0.0, 1.0], [np.nan, 0.0]])).softmax(-1)
        with self.assertRaises(ValueError):
            Tensor(np.array([[0.0, -np.inf], [1.0, -np.inf]])).softmax(axis=0)

    def test_softmax_neg_inf_mask_and_extreme_finite(self):
        # -Inf 掩码位仍可用: 概率恰为 0, 梯度也恰为 0
        x = param(np.array([[0.0, -np.inf, 0.0]]))
        s = x.softmax(-1)
        np.testing.assert_allclose(s.data, [[0.5, 0.0, 0.5]])
        (s * np.array([[1.0, 5.0, -1.0]])).sum().backward()
        np.testing.assert_allclose(x.grad, [[0.5, 0.0, -0.5]])
        # 有限极端值相减溢出为 -inf 是正确饱和, 不应刷 RuntimeWarning
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            s = Tensor(np.array([[1e308, -1e308]])).softmax(-1)
        np.testing.assert_allclose(s.data, [[1.0, 0.0]])

    def test_transpose_negative_axes_gradient(self):
        # 负轴与正轴是同一置换, 梯度必须一致 (旧实现 argsort 未归一化,
        # transpose(-1, 0) 的梯度形状和值都错)
        w = np.arange(6.0).reshape(3, 2)
        x = param(np.arange(6.0).reshape(2, 3))
        (x.transpose(-1, 0) * w).sum().backward()
        np.testing.assert_allclose(x.grad, w.T)
        y = param(np.arange(24.0).reshape(2, 3, 4))
        w3 = np.arange(24.0).reshape(4, 2, 3)
        (y.transpose(-1, 0, -2) * w3).sum().backward()
        np.testing.assert_allclose(y.grad, w3.transpose(1, 2, 0))

    def test_transpose_tuple_and_list_form(self):
        # NumPy 允许 transpose((1, 0)) / transpose([1, 0]), Tensor 应一致
        for axes in ((1, 0), [1, 0], (-1, 0)):
            x = param(np.arange(6.0).reshape(2, 3))
            out = x.transpose(axes)
            np.testing.assert_allclose(out.data, x.data.T)
            out.sum().backward()
            np.testing.assert_allclose(x.grad, np.ones((2, 3)))
        self.assertTrue(gradcheck(
            "transpose-neg", lambda a: a.transpose(-1, 0, -2), (2, 3, 4)))

    def test_transpose_invalid_axes_rejected(self):
        x = Tensor(np.zeros((2, 3)))
        with self.assertRaises((ValueError, TypeError)):
            x.transpose(0, 0)      # 重复轴
        with self.assertRaises((ValueError, TypeError)):
            x.transpose(0, 2)      # 越界轴
        with self.assertRaises((ValueError, TypeError)):
            x.transpose(0)         # 轴数不足
        with self.assertRaises((ValueError, TypeError)):
            x.transpose(())        # 空元组不是"无参逆序"
        # 无参逆序与标量 transpose 仍须可用
        np.testing.assert_allclose(
            Tensor(np.arange(6.0).reshape(2, 3)).transpose().data,
            np.arange(6.0).reshape(2, 3).T)
        self.assertEqual(float(Tensor(np.array(3.0)).transpose().data), 3.0)

    def test_list_fancy_index_duplicate_gradient_accumulates(self):
        # 列表花式索引与 ndarray 索引等价: 重复位置的梯度要累加,
        # 不能被后一次赋值覆盖 (旧实现只认 ndarray, 列表走赋值分支)
        x = param(np.zeros((3, 2)))
        x[[0, 0, 2]].sum().backward()
        np.testing.assert_allclose(x.grad, [[2.0, 2.0], [0.0, 0.0], [1.0, 1.0]])
        self.assertTrue(gradcheck(
            "list-idx", lambda a: a[[2, 0, 2]], (4, 3)))

    def test_tuple_list_index_and_basic_index_gradients(self):
        x = param(np.zeros((3, 2)))
        x[([0, 0], [1, 1])].sum().backward()
        np.testing.assert_allclose(x.grad, [[0.0, 2.0], [0.0, 0.0], [0.0, 0.0]])
        # 切片/布尔掩码/newaxis 等基本索引在统一累加后仍须正确
        y = param(np.zeros((3, 2)))
        (y[1:].sum() + y[np.array([True, False, True])].sum()
         + y[None].sum()).backward()
        np.testing.assert_allclose(
            y.grad, [[2.0, 2.0], [2.0, 2.0], [3.0, 3.0]])

    def test_gelu_at_zero(self):
        self.assertAlmostEqual(float(gelu(Tensor(np.array([0.0]))).data[0]), 0.0)

    def test_gelu_finite_extremes_no_nan_gradient(self):
        # 有限大输入旧实现 x**3 溢出 inf: 前向饱和正确, 反向
        # inf * 0 却给 NaN 梯度并刷 RuntimeWarning. |x| >= 10
        # 时 tanh 近似已精确饱和, 裁剪三次项自变量不改变
        # 任何前向/梯度值, 极端处梯度应恰为 1 / 0.
        import warnings
        vals = np.array([1e200, -1e200, 1e308, -1e308, 10.0, -10.0, 1.0, -1.0])
        x = param(vals.copy())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            y = gelu(x)
            y.sum().backward()
        np.testing.assert_array_equal(
            y.data, [1e200, -0.0, 1e308, -0.0, 10.0, -0.0,
                     y.data[6], y.data[7]])
        # 常规区与未裁剪公式逐位一致
        ref = vals[6:] * 0.5 * (np.tanh(
            (vals[6:] + vals[6:] ** 3 * 0.044715) * 0.7978845608028654) + 1.0)
        np.testing.assert_array_equal(y.data[6:], ref)
        np.testing.assert_array_equal(x.grad[:6], [1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
        self.assertTrue(np.all(np.isfinite(x.grad)))

    def test_gelu_infinite_inputs_limit_values(self):
        # 旧实现 gelu(-Inf) = -Inf * 0 = NaN (极限应为 -0,
        # 与有限大负输入及 relu 对 -Inf 的钳制一致),
        # gelu(+Inf) 前向虽为 Inf, 反向 inf * 0 却给 NaN
        # 梯度 (极限应为 1), 两者都刷 RuntimeWarning.
        x = param(np.array([-np.inf, np.inf, np.nan, -1.0, 1.0]))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            y = gelu(x)
            y.sum().backward()
        np.testing.assert_array_equal(y.data[:2], [-0.0, np.inf])
        self.assertTrue(np.signbit(y.data[0]))
        self.assertTrue(np.isnan(y.data[2]))  # NaN 仍透传
        np.testing.assert_array_equal(x.grad[:2], [0.0, 1.0])
        self.assertTrue(np.isnan(x.grad[2]))
        self.assertTrue(np.all(np.isfinite(x.grad[3:])))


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

    def test_rejects_nonfinite_logits_and_weights(self):
        # NaN/+Inf logits 旧实现静默给 NaN loss 与 NaN 梯度, 手写 SGD
        # 会把参数污染成 NaN; 与本仓其它入口一致, 在源头明确报错.
        # -Inf 也不例外: 全 -Inf 行同样是 NaN, 统一要求有限, 不留
        # "某些位置能用"的隐含约定.
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                cross_entropy(Tensor(np.array([[bad, 0.0]])), np.array([0]))
            with self.assertRaises(ValueError):
                cross_entropy(Tensor(np.zeros((1, 2))), np.array([0]),
                              weights=np.array([bad]))

    def test_extreme_finite_logits_and_zero_weight(self):
        # 有限极端值仍须可用: 减最大值后不溢出
        logits = param(np.array([[1000.0, -1000.0]]))
        loss = cross_entropy(logits, np.array([1]))
        self.assertAlmostEqual(float(loss.data), 2000.0)
        loss.backward()
        np.testing.assert_allclose(logits.grad, [[1.0, -1.0]])
        logits = param(np.array([[1e308, 1e308]]))
        loss = cross_entropy(logits, np.array([0]))
        self.assertAlmostEqual(float(loss.data), np.log(2))
        loss.backward()
        np.testing.assert_allclose(logits.grad, [[-0.5, 0.5]])
        # 权重为 0 的样本不贡献 loss: 即使目标 logp 因极端有限
        # logits 溢出为 -inf, 也不能算出 0 * -inf = NaN
        logits = param(np.array([[1e308, -1e308]]))
        loss = cross_entropy(logits, np.array([1]),
                             weights=np.array([0.0]))
        self.assertEqual(float(loss.data), 0.0)
        loss.backward()
        np.testing.assert_allclose(logits.grad, [[0.0, 0.0]])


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
        with self.assertRaises(ValueError):  # bool 不是 pad=1 的合法写法
            conv2d(x, w, b, pad=True)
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
