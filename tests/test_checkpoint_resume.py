"""训练 checkpoint（version 2）测试：断点续训等价性与错误路径。

核心断言：确定性种子下，训练中途存 checkpoint（含 Adam m/v/t、
GPT 词表、随机数状态）后恢复继续训练，与不间断训练的 loss 序列
和最终参数逐元素完全相等（float64 无损存取 + 相同运算顺序）。
旧 version 1 纯权重文件兼容加载权重；要求恢复它没有的状态时
明确报错且目标对象保持原样。
"""
import json
import os
import tempfile
import unittest

import numpy as np

from miniai.autograd import cross_entropy
from miniai.checkpoint import (CheckpointError, inspect_checkpoint,
                               load_checkpoint, load_model, load_weights,
                               named_parameters, save_checkpoint,
                               save_weights)
from miniai.gpt import GPT
from miniai.nn import Adam, MLP
from miniai.tools import make_spirals


def _rewrite(src, dst, mutate):
    """读出 npz 全部条目，mutate(dict, meta) 后写到 dst（构造坏文件用）。"""
    with np.load(src, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    meta = json.loads(str(raw["__meta__"]))
    mutate(raw, meta)
    raw["__meta__"] = np.array(json.dumps(meta))
    with open(dst, "wb") as f:
        np.savez(f, **raw)


class ResumeCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "ckpt.npz")
        self.X, self.y = make_spirals(90, seed=0)

    def train_mlp(self, model, opt, rng, steps):
        losses = []
        for _ in range(steps):
            idx = rng.integers(0, len(self.X), 16)
            opt.zero_grad()
            loss = cross_entropy(model(self.X[idx]), self.y[idx])
            loss.backward()
            opt.step()
            losses.append(float(loss.data))
        return losses

    def assert_params_exact(self, a, b):
        na, nb = named_parameters(a), named_parameters(b)
        self.assertEqual(list(na), list(nb))
        for name in na:
            np.testing.assert_array_equal(na[name].data, nb[name].data,
                                          err_msg=name)

    def snapshot(self, model, opt):
        return ([p.data.copy() for p in model.params],
                [m.copy() for m in opt.m], [v.copy() for v in opt.v],
                opt.t, opt.lr)

    def assert_unchanged(self, model, opt, snap):
        params, ms, vs, t, lr = snap
        for p, s in zip(model.params, params):
            np.testing.assert_array_equal(p.data, s)
        for m, s in zip(opt.m, ms):
            np.testing.assert_array_equal(m, s)
        for v, s in zip(opt.v, vs):
            np.testing.assert_array_equal(v, s)
        self.assertEqual((opt.t, opt.lr), (t, lr))


class TestResumeEquivalence(ResumeCase):
    def test_mlp_resume_matches_uninterrupted_exactly(self):
        model = MLP([2, 16, 3], seed=0)
        opt = Adam(model.params, lr=0.05)
        rng = np.random.default_rng(7)
        self.train_mlp(model, opt, rng, 12)
        save_checkpoint(model, self.path, optimizer=opt, step=12, rng=rng)
        losses_full = self.train_mlp(model, opt, rng, 18)

        resumed = MLP([2, 16, 3], seed=99)
        resumed_opt = Adam(resumed.params, lr=0.001)  # 超参应被文件覆盖
        resumed_rng = np.random.default_rng(123)
        info = load_checkpoint(self.path, model=resumed,
                               optimizer=resumed_opt, rng=resumed_rng)
        self.assertEqual(info["step"], 12)
        self.assertTrue(info["optimizer_restored"])
        self.assertTrue(info["rng_restored"])
        self.assertEqual(resumed_opt.t, 12)
        self.assertEqual(resumed_opt.lr, 0.05)
        losses_resumed = self.train_mlp(resumed, resumed_opt, resumed_rng, 18)

        self.assertEqual(losses_full, losses_resumed)
        self.assert_params_exact(model, resumed)
        self.assertEqual(opt.t, resumed_opt.t)
        for a, b in zip(opt.m, resumed_opt.m):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(opt.v, resumed_opt.v):
            np.testing.assert_array_equal(a, b)

    def test_gpt_resume_with_vocab_matches_uninterrupted(self):
        corpus = "the cat sat on the mat. the dog ran. "
        chars = sorted(set(corpus))
        stoi = {c: i for i, c in enumerate(chars)}
        data = np.array([stoi[c] for c in corpus])
        block, batch = 8, 4

        def train(model, opt, rng, steps):
            losses = []
            for _ in range(steps):
                ix = rng.integers(0, len(data) - block - 1, batch)
                xb = np.stack([data[i:i + block] for i in ix])
                yb = np.stack([data[i + 1:i + block + 1] for i in ix])
                opt.zero_grad()
                loss = cross_entropy(
                    model(xb).reshape(batch * block, len(chars)),
                    yb.reshape(-1))
                loss.backward()
                opt.step()
                losses.append(float(loss.data))
            return losses

        model = GPT(len(chars), block=block, d=16, heads=2, layers=1, seed=0)
        opt = Adam(model.params, lr=0.01)  # params 顺序与命名顺序不同
        rng = np.random.default_rng(3)
        train(model, opt, rng, 6)
        save_checkpoint(model, self.path, optimizer=opt, vocab=chars,
                        step=6, rng=rng)
        losses_full = train(model, opt, rng, 6)

        resumed = GPT(len(chars), block=block, d=16, heads=2, layers=1,
                      seed=42)
        resumed_opt = Adam(resumed.params, lr=0.5)
        resumed_rng = np.random.default_rng(9)
        info = load_checkpoint(self.path, model=resumed,
                               optimizer=resumed_opt, rng=resumed_rng,
                               vocab=chars)
        self.assertEqual(info["vocab"], chars)
        self.assertEqual(info["stoi"], stoi)
        losses_resumed = train(resumed, resumed_opt, resumed_rng, 6)
        self.assertEqual(losses_full, losses_resumed)
        self.assert_params_exact(model, resumed)
        prompt = [stoi[c] for c in "the "]
        self.assertEqual(model.generate(prompt, 10, seed=0),
                         resumed.generate(prompt, 10, seed=0))

    def test_partial_optimizer_resume_exactly(self):
        # 优化器只覆盖部分参数时同样按名保存/恢复，不错位
        model = MLP([2, 8, 3], seed=0)
        opt = Adam(model.params[:2], lr=0.05)
        rng = np.random.default_rng(1)
        self.train_mlp(model, opt, rng, 5)
        save_checkpoint(model, self.path, optimizer=opt, rng=rng)
        self.train_mlp(model, opt, rng, 5)

        resumed = MLP([2, 8, 3], seed=8)
        resumed_opt = Adam(resumed.params[:2], lr=0.5)
        resumed_rng = np.random.default_rng(2)
        load_checkpoint(self.path, model=resumed, optimizer=resumed_opt,
                        rng=resumed_rng)
        self.train_mlp(resumed, resumed_opt, resumed_rng, 5)
        self.assert_params_exact(model, resumed)

    def test_hyperparams_step_and_inspect(self):
        model = MLP([2, 4, 3], seed=0)
        opt = Adam(model.params, lr=0.03, b1=0.8, b2=0.95, eps=1e-6)
        rng = np.random.default_rng(0)
        self.train_mlp(model, opt, rng, 3)
        save_checkpoint(model, self.path, optimizer=opt, step=3, rng=rng)
        meta = inspect_checkpoint(self.path)
        self.assertEqual(meta["version"], 2)
        self.assertEqual(meta["step"], 3)
        self.assertIsNone(meta["vocab"])
        self.assertEqual(meta["optimizer"]["type"], "Adam")
        self.assertEqual(meta["optimizer"]["t"], 3)
        self.assertEqual(meta["optimizer"]["params"],
                         list(named_parameters(model)))
        self.assertEqual(meta["rng_state"]["bit_generator"], "PCG64")

        resumed = MLP([2, 4, 3], seed=1)
        resumed_opt = Adam(resumed.params)
        info = load_checkpoint(self.path, model=resumed,
                               optimizer=resumed_opt)
        self.assertEqual(
            (resumed_opt.lr, resumed_opt.b1, resumed_opt.b2, resumed_opt.eps),
            (0.03, 0.8, 0.95, 1e-6))
        self.assertFalse(info["rng_restored"])  # 未要求恢复，如实报告
        self.assertIsNotNone(info["rng_state"])

    def test_mt19937_rng_state_round_trip(self):
        model = MLP([2, 3], seed=0)
        rng = np.random.Generator(np.random.MT19937(5))
        rng.random(10)
        save_checkpoint(model, self.path, rng=rng)
        expected = rng.random(5)
        restored_rng = np.random.Generator(np.random.MT19937(999))
        load_checkpoint(self.path, model=MLP([2, 3], seed=1),
                        rng=restored_rng)
        np.testing.assert_array_equal(restored_rng.random(5), expected)

    def test_load_checkpoint_builds_model_when_none(self):
        chars = list("abcd")
        model = GPT(4, block=4, d=8, heads=2, layers=1, seed=0)
        save_checkpoint(model, self.path, vocab=chars, step=7)
        info = load_checkpoint(self.path)
        self.assertIsInstance(info["model"], GPT)
        self.assert_params_exact(model, info["model"])
        self.assertEqual(info["vocab"], chars)
        self.assertEqual(info["step"], 7)
        with self.assertRaises(CheckpointError):
            load_checkpoint(self.path, optimizer=Adam(model.params))

    def test_v2_weights_only_loaders_still_work(self):
        model = MLP([2, 4, 3], seed=0)
        opt = Adam(model.params)
        self.train_mlp(model, opt, np.random.default_rng(0), 2)
        save_checkpoint(model, self.path, optimizer=opt, step=2)
        other = MLP([2, 4, 3], seed=9)
        load_weights(other, self.path)
        self.assert_params_exact(model, other)
        self.assert_params_exact(model, load_model(self.path))

    def test_exact_path_no_suffix_appended(self):
        path = os.path.join(self.dir.name, "sub", "my-ckpt")
        self.assertEqual(save_checkpoint(MLP([2, 3], seed=0), path), path)
        self.assertTrue(os.path.isfile(path))
        self.assertFalse(os.path.exists(path + ".npz"))


class TestV1Compatibility(ResumeCase):
    def setUp(self):
        super().setUp()
        self.model = MLP([2, 4, 3], seed=0)
        save_weights(self.model, self.path)  # version 1 纯权重

    def test_v1_load_checkpoint_weights_only(self):
        other = MLP([2, 4, 3], seed=5)
        info = load_checkpoint(self.path, model=other)
        self.assertEqual(info["version"], 1)
        self.assertIsNone(info["step"])
        self.assertIsNone(info["vocab"])
        self.assertFalse(info["optimizer_restored"])
        self.assertFalse(info["rng_restored"])
        self.assert_params_exact(self.model, other)

    def test_v1_requiring_missing_state_errors_and_unchanged(self):
        other = MLP([2, 4, 3], seed=5)
        opt = Adam(other.params, lr=0.02)
        snap = self.snapshot(other, opt)
        with self.assertRaises(CheckpointError):  # 优化器状态不存在
            load_checkpoint(self.path, model=other, optimizer=opt)
        with self.assertRaises(CheckpointError):  # 随机数状态不存在
            load_checkpoint(self.path, model=other,
                            rng=np.random.default_rng(0))
        self.assert_unchanged(other, opt, snap)

        gpt = GPT(4, block=4, d=8, heads=2, layers=1, seed=0)
        gpt_path = os.path.join(self.dir.name, "gpt-v1.npz")
        save_weights(gpt, gpt_path)
        with self.assertRaises(CheckpointError):  # 词表映射不存在
            load_checkpoint(gpt_path, model=GPT(4, block=4, d=8, heads=2,
                                                layers=1, seed=1),
                            vocab=list("abcd"))

    def test_v2_without_optimizer_requiring_it_errors(self):
        save_checkpoint(self.model, self.path, step=10)  # optimizer 为 null
        other = MLP([2, 4, 3], seed=5)
        opt = Adam(other.params)
        snap = self.snapshot(other, opt)
        with self.assertRaises(CheckpointError):
            load_checkpoint(self.path, model=other, optimizer=opt)
        self.assert_unchanged(other, opt, snap)
        info = load_checkpoint(self.path, model=other)
        self.assertEqual(info["step"], 10)
        self.assertIsNone(info["optimizer_state"])


class TestSaveValidation(ResumeCase):
    def test_optimizer_foreign_or_duplicate_params(self):
        model = MLP([2, 4, 3], seed=0)
        foreign = MLP([2, 4, 3], seed=1)
        with self.assertRaises(CheckpointError):
            save_checkpoint(model, self.path,
                            optimizer=Adam(foreign.params))
        # 重复参数现在 Adam 构造时就拒绝; 事后篡改 opt.p 绕过
        # 构造校验时, 保存层仍须拒绝
        with self.assertRaises(ValueError):
            Adam([model.params[0], model.params[0]])
        opt = Adam([model.params[0]])
        opt.p.append(model.params[0])
        opt.m.append(opt.m[0].copy())
        opt.v.append(opt.v[0].copy())
        with self.assertRaises(CheckpointError):
            save_checkpoint(model, self.path, optimizer=opt)

    def test_wrong_argument_types_and_step(self):
        model = MLP([2, 3], seed=0)
        with self.assertRaises(TypeError):
            save_checkpoint(model, self.path, optimizer=object())
        with self.assertRaises(TypeError):
            save_checkpoint(model, self.path, rng=np.random.RandomState(0))
        with self.assertRaises(TypeError):
            save_checkpoint(model, self.path, step=1.5)
        with self.assertRaises(CheckpointError):
            save_checkpoint(model, self.path, step=-1)

    def test_vocab_validation(self):
        gpt = GPT(4, block=4, d=8, heads=2, layers=1, seed=0)
        with self.assertRaises(CheckpointError):  # 长度不对
            save_checkpoint(gpt, self.path, vocab=list("abc"))
        with self.assertRaises(CheckpointError):  # 重复 token
            save_checkpoint(gpt, self.path, vocab=list("abca"))
        with self.assertRaises(TypeError):  # 字符串不是 token 列表
            save_checkpoint(gpt, self.path, vocab="abcd")
        with self.assertRaises(CheckpointError):  # 非 GPT 不接受 vocab
            save_checkpoint(MLP([2, 3], seed=0), self.path,
                            vocab=list("abc"))

    def test_tampered_adam_state_rejected_on_save(self):
        model = MLP([2, 4, 3], seed=0)
        opt = Adam(model.params)
        self.train_mlp(model, opt, np.random.default_rng(0), 2)

        opt.v[0][0, 0] = -1.0  # 二阶矩不可能为负
        with self.assertRaises(CheckpointError):
            save_checkpoint(model, self.path, optimizer=opt)
        opt.v[0][0, 0] = 0.0
        opt.m[0][0, 0] = np.nan
        with self.assertRaises(CheckpointError):
            save_checkpoint(model, self.path, optimizer=opt)
        opt.m[0][0, 0] = 0.0
        opt.lr = -0.1
        with self.assertRaises(CheckpointError):
            save_checkpoint(model, self.path, optimizer=opt)

        fresh = Adam(model.params)  # t=0 但 m 非零自相矛盾
        fresh.m[0][0, 0] = 1.0
        with self.assertRaises(CheckpointError):
            save_checkpoint(model, self.path, optimizer=fresh)


class TestLoadValidation(ResumeCase):
    def setUp(self):
        super().setUp()
        self.model = MLP([2, 4, 3], seed=0)
        self.opt = Adam(self.model.params, lr=0.05)
        self.rng = np.random.default_rng(0)
        self.train_mlp(self.model, self.opt, self.rng, 3)
        save_checkpoint(self.model, self.path, optimizer=self.opt, step=3,
                        rng=self.rng)

    def bad_path(self, mutate):
        dst = os.path.join(self.dir.name, "bad.npz")
        _rewrite(self.path, dst, mutate)
        return dst

    def assert_load_fails_unchanged(self, path, **kwargs):
        target = MLP([2, 4, 3], seed=5)
        target_opt = Adam(target.params, lr=0.02)
        snap = self.snapshot(target, target_opt)
        with self.assertRaises(CheckpointError):
            load_checkpoint(path, model=target, optimizer=target_opt,
                            **kwargs)
        self.assert_unchanged(target, target_opt, snap)

    def test_missing_and_extra_optimizer_arrays(self):
        self.assert_load_fails_unchanged(
            self.bad_path(lambda raw, meta: raw.pop("o.m.layers.0.weight")))

        def extra(raw, meta):
            raw["o.v.bogus"] = np.zeros(3)
        self.assert_load_fails_unchanged(self.bad_path(extra))

    def test_optimizer_array_shape_and_values(self):
        def shape(raw, meta):
            raw["o.m.layers.0.weight"] = np.zeros((4, 2))
        self.assert_load_fails_unchanged(self.bad_path(shape))

        def negative_v(raw, meta):
            arr = raw["o.v.layers.0.bias"].copy()
            arr[0, 0] = -1.0
            raw["o.v.layers.0.bias"] = arr
        self.assert_load_fails_unchanged(self.bad_path(negative_v))

        def nan_m(raw, meta):
            arr = raw["o.m.layers.0.bias"].copy()
            arr[0, 0] = np.inf
            raw["o.m.layers.0.bias"] = arr
        self.assert_load_fails_unchanged(self.bad_path(nan_m))

    def test_optimizer_meta_tampering(self):
        self.assert_load_fails_unchanged(self.bad_path(
            lambda raw, meta: meta["optimizer"].update(t=-1)))
        self.assert_load_fails_unchanged(self.bad_path(
            lambda raw, meta: meta["optimizer"].update(b1=1.0)))
        self.assert_load_fails_unchanged(self.bad_path(
            lambda raw, meta: meta["optimizer"].update(type="SGD")))
        self.assert_load_fails_unchanged(self.bad_path(
            lambda raw, meta: meta.update(step=-2)))

    def test_rng_state_tampering(self):
        self.assert_load_fails_unchanged(self.bad_path(
            lambda raw, meta: meta["rng_state"].update(
                bit_generator="NoSuchGenerator")))
        self.assert_load_fails_unchanged(self.bad_path(
            lambda raw, meta: meta["rng_state"].update(bogus_field=1)))

    def test_unknown_meta_key_and_future_version(self):
        self.assert_load_fails_unchanged(self.bad_path(
            lambda raw, meta: meta.update(future_field=1)))
        self.assert_load_fails_unchanged(self.bad_path(
            lambda raw, meta: meta.update(version=3)))

        v1 = os.path.join(self.dir.name, "v1.npz")
        save_weights(self.model, v1)
        bad = os.path.join(self.dir.name, "v1-bad.npz")
        _rewrite(v1, bad, lambda raw, meta: meta.update(optimizer=None))
        self.assert_load_fails_unchanged(bad)

    def test_vocab_tampering_in_file(self):
        chars = list("abcd")
        gpt = GPT(4, block=4, d=8, heads=2, layers=1, seed=0)
        save_checkpoint(gpt, self.path, vocab=chars)
        for mutate in (
                lambda raw, meta: meta.update(vocab=list("abca")),
                lambda raw, meta: meta.update(vocab=list("abc")),
                lambda raw, meta: meta.update(vocab="abcd")):
            with self.assertRaises(CheckpointError):
                load_checkpoint(self.bad_path(mutate))

    def test_target_mismatches_unchanged(self):
        # 目标优化器只覆盖部分参数，文件是全量：拒绝部分恢复
        target = MLP([2, 4, 3], seed=5)
        partial = Adam(target.params[:2])
        snap = self.snapshot(target, partial)
        with self.assertRaises(CheckpointError):
            load_checkpoint(self.path, model=target, optimizer=partial)
        self.assert_unchanged(target, partial, snap)

        # 优化器绑的是另一个模型实例
        foreign_opt = Adam(MLP([2, 4, 3], seed=6).params)
        with self.assertRaises(CheckpointError):
            load_checkpoint(self.path, model=target, optimizer=foreign_opt)

        # rng BitGenerator 类型不匹配
        target_opt = Adam(target.params)
        snap = self.snapshot(target, target_opt)
        with self.assertRaises(CheckpointError):
            load_checkpoint(
                self.path, model=target, optimizer=target_opt,
                rng=np.random.Generator(np.random.MT19937(0)))
        self.assert_unchanged(target, target_opt, snap)

    def test_expected_vocab_reordered_rejected(self):
        chars = list("abcd")
        gpt = GPT(4, block=4, d=8, heads=2, layers=1, seed=0)
        save_checkpoint(gpt, self.path, vocab=chars)
        target = GPT(4, block=4, d=8, heads=2, layers=1, seed=1)
        snap = [p.data.copy() for p in target.params]
        with self.assertRaises(CheckpointError):  # 同长度、不同顺序
            load_checkpoint(self.path, model=target, vocab=list("abdc"))
        for p, s in zip(target.params, snap):
            np.testing.assert_array_equal(p.data, s)


if __name__ == "__main__":
    unittest.main()
