"""miniai.nn 逐模块测试：Adam、clip_grad、MLP、Dense、LayerNorm。"""
import unittest
import warnings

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

    def test_rejects_duplicate_and_non_tensor_params(self):
        # 同一参数出现两次会被 step 更新两遍 (一步走两倍), 必须拒绝
        p = param(np.zeros(1))
        with self.assertRaises(ValueError):
            Adam([p, p])
        with self.assertRaises(TypeError):
            Adam([np.zeros(1)])

    def test_rejects_bool_and_array_hyperparams(self):
        p = param(np.zeros(1))
        for kw in ({"lr": True}, {"b1": np.array([0.9])},
                   {"eps": "1e-8"}):
            with self.assertRaises(ValueError, msg=str(kw)):
                Adam([p], **kw)

    def test_step_rejects_wrong_shape_grad_without_mutating(self):
        # (3,) / 标量梯度对 (2,3) 参数本会被广播静默更新全部元素
        for bad_grad in (np.ones(3), np.array(1.0), [1.0, 2.0, 3.0]):
            p = param(np.ones((2, 3)))
            opt = Adam([p], lr=0.1)
            p.grad = bad_grad
            with self.assertRaises(ValueError, msg=repr(bad_grad)):
                opt.step()
            np.testing.assert_allclose(p.data, np.ones((2, 3)))
            self.assertEqual(opt.t, 0)
            np.testing.assert_allclose(opt.m[0], np.zeros((2, 3)))

    def test_step_error_does_not_partially_update_earlier_params(self):
        a, b = param(np.array([1.0])), param(np.ones((2, 3)))
        a.grad = np.ones(1)
        b.grad = np.ones(4)  # 不可广播: 旧实现先更新 a、t 已 +1 才报错
        opt = Adam([a, b], lr=0.1)
        with self.assertRaises(ValueError):
            opt.step()
        np.testing.assert_allclose(a.data, [1.0])
        self.assertEqual(opt.t, 0)

    def test_step_rejects_nonfinite_grad_without_mutating(self):
        p = param(np.array([1.0]))
        p.grad = np.array([np.inf])
        opt = Adam([p], lr=0.1)
        with self.assertRaises(ValueError):
            opt.step()
        np.testing.assert_allclose(p.data, [1.0])
        self.assertEqual(opt.t, 0)

    def test_huge_finite_grad_does_not_overflow_state(self):
        # 旧实现直接平方: g=1e200 时 v 溢出为 inf, 更新静默
        # 变 0 (Adam 本应走约一个 lr), 且 inf 状态让之后每
        # 一步都报状态损坏. 缩放单位后应与单位梯度等价.
        import os
        import tempfile

        from miniai.checkpoint import load_checkpoint, save_checkpoint

        p = param(np.zeros(2))
        opt = Adam([p], lr=0.1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            p.grad = np.array([1e200, -1e200])
            opt.step()
            p.grad = np.array([1e200, -1e200])
            opt.step()
            p.grad = np.array([1.0, -1.0])  # 回到常规量级不报错
            opt.step()
        ref = param(np.zeros(2))
        ropt_ref = Adam([ref], lr=0.1, eps=1e-68)  # eps 随单位缩放
        for gval in (1.0, 1.0, 1e-200):  # 同轨迹的单位量级版本
            ref.grad = np.array([gval, -gval])
            ropt_ref.step()
        np.testing.assert_allclose(p.data, ref.data, rtol=1e-12)
        self.assertTrue(np.all(np.isfinite(opt.m[0])))
        self.assertTrue(np.all(np.isfinite(opt.v[0])))
        # checkpoint 必须带上 scale: 恢复后继续与不间断一致
        model = MLP([2, 3], seed=0)
        mopt = Adam(model.params, lr=0.1)
        for q in model.params:
            q.grad = np.full(q.data.shape, 1e200)
        mopt.step()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ckpt.npz")
            save_checkpoint(model, path, optimizer=mopt)
            resumed = MLP([2, 3], seed=99)
            ropt = Adam(resumed.params, lr=0.1)
            load_checkpoint(path, model=resumed, optimizer=ropt)
        self.assertEqual(ropt.scale, mopt.scale)
        for q in model.params:
            q.grad = np.ones(q.data.shape)
        for q in resumed.params:
            q.grad = np.ones(q.data.shape)
        mopt.step()
        ropt.step()
        for a, b in zip(model.params, resumed.params):
            np.testing.assert_array_equal(a.data, b.data)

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

    def test_rejects_duplicate_params(self):
        # 重复参数会让范数重复计数且缩放两遍: 范数 5 裁到 2.5
        # 旧实现实际得到 0.625, 必须拒绝而不是静默算错
        p = param(np.zeros(2))
        p.grad = np.array([3.0, 4.0])
        with self.assertRaises(ValueError):
            clip_grad([p, p], 2.5)
        np.testing.assert_allclose(p.grad, [3.0, 4.0])

    def test_rejects_wrong_shape_and_nonfinite_grads_unchanged(self):
        p = param(np.ones((2, 3)))
        for bad_grad in (np.ones(3), np.full((2, 3), np.inf)):
            p.grad = bad_grad.copy()
            with self.assertRaises(ValueError):
                clip_grad([p], 1.0)
            np.testing.assert_allclose(p.grad, bad_grad)
        p.grad = np.ones((2, 3))
        for bad_norm in (True, np.array([1.0]), "1.0"):
            with self.assertRaises(ValueError, msg=repr(bad_norm)):
                clip_grad([p], bad_norm)

    def test_huge_finite_grads_do_not_overflow_to_zero(self):
        # 旧实现直接平方: 3e307 的平方溢出为 inf, 范数误报 inf,
        # 明明未超 max_norm=1e308 却把梯度整体清零
        p = param(np.zeros(1))
        p.grad = np.array([3e307])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            norm = clip_grad([p], 1e308)
        self.assertEqual(norm, 3e307)
        np.testing.assert_allclose(p.grad, [3e307])
        # 真超限时应裁到 max_norm, 而不是清零
        p = param(np.zeros(2))
        p.grad = np.array([1e308, 1e308])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            norm = clip_grad([p], 1.0)
        self.assertAlmostEqual(norm / 1e308, np.sqrt(2.0))
        np.testing.assert_allclose(
            p.grad, [np.sqrt(0.5), np.sqrt(0.5)], rtol=1e-12)
        # 真范数超过 float 上限时 norm 为 inf 属实, 但裁剪仍须生效
        p = param(np.zeros(2))
        p.grad = np.array([1.7e308, 1.7e308])
        norm = clip_grad([p], 1.7e308)
        self.assertTrue(np.isinf(norm))
        np.testing.assert_allclose(
            p.grad, [1.7e308 / np.sqrt(2.0)] * 2, rtol=1e-12)

    def test_tiny_grads_do_not_underflow_past_clipping(self):
        # 旧实现平方下溢: 1e-320 的平方为 0, 范数误报 0,
        # max_norm=0 时梯度没被清零
        p = param(np.zeros(1))
        p.grad = np.array([1e-320])
        norm = clip_grad([p], 0.0)
        self.assertEqual(norm, 1e-320)
        np.testing.assert_allclose(p.grad, [0.0])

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

    def test_layernorm_extreme_finite_rows(self):
        # 有限极端行旧实现 var/mean 溢出: [1e200,-1e200,0] 静默
        # 变全 0, 常量行 [1.7e308]*3 变 NaN (含梯度), 还刷
        # RuntimeWarning. 缩放后应与单位量级同形状的结果一致
        # (eps 相对 var 可忽略), 梯度按 1/量级缩放; 常量行
        # 前向为 0, 梯度为 (I - 1/d)/sqrt(eps) 作用于上游.
        ln = LayerNorm(3)
        w = np.array([1.0, 2.0, 3.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            x = param(np.array([[1e200, -1e200, 0.0]]))
            out = ln(x)
            (out * w).sum().backward()
            np.testing.assert_allclose(
                out.data, [[np.sqrt(1.5), -np.sqrt(1.5), 0.0]],
                rtol=1e-12, atol=0)
            ref = param(np.array([[1.0, -1.0, 0.0]]))
            (ln(ref) * w).sum().backward()
            np.testing.assert_allclose(x.grad, ref.grad / 1e200,
                                       rtol=1e-4, atol=0)
            x = param(np.array([[1.7e308, 1.7e308, 1.7e308]]))
            out = ln(x)
            (out * w).sum().backward()
            np.testing.assert_array_equal(out.data, np.zeros((1, 3)))
            np.testing.assert_allclose(
                x.grad, [1e-5 ** -0.5 * (w - w.mean())], rtol=1e-12)
            # 混合批次里非极端行结果逐位不变
            mixed = ln(param(np.array([[1.0, 2.0, 3.0],
                                        [1e200, -1e200, 0.0]]))).data
            alone = ln(param(np.array([[1.0, 2.0, 3.0]]))).data
            np.testing.assert_array_equal(mixed[0], alone[0])


if __name__ == "__main__":
    unittest.main()
