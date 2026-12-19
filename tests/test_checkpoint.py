"""miniai.checkpoint 测试：权重往返一致性与错误路径。

往返容差：float64 数组经 .npz 无损存取，期望逐元素完全相等
（最大差为 0），断言用 assert_array_equal 而非近似比较。
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import mini_ai
from miniai.checkpoint import (FORMAT_VERSION, CheckpointError,
                               inspect_weights, load_model, load_weights,
                               named_parameters, save_weights)
from miniai.cnn import CNN, make_shapes
from miniai.gpt import Block, GPT
from miniai.nn import Dense, LayerNorm, MLP
from miniai.autograd import Tensor


def _rewrite(src, dst, mutate):
    """读出 npz 全部条目，mutate(dict, meta) 后写到 dst（构造坏文件用）。"""
    with np.load(src, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    meta = json.loads(str(raw["__meta__"]))
    mutate(raw, meta)
    raw["__meta__"] = np.array(json.dumps(meta))
    with open(dst, "wb") as f:
        np.savez(f, **raw)


class CheckpointCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "weights.npz")

    def bad_path(self, mutate):
        dst = os.path.join(self.dir.name, "bad.npz")
        _rewrite(self.path, dst, mutate)
        return dst


class TestRoundTrip(CheckpointCase):
    def assert_params_equal(self, a, b):
        na, nb = named_parameters(a), named_parameters(b)
        self.assertEqual(list(na), list(nb))
        for name in na:
            np.testing.assert_array_equal(na[name].data, nb[name].data,
                                          err_msg=name)

    def test_mlp_round_trip_exact(self):
        model = MLP([2, 16, 3], seed=1)
        X = np.random.default_rng(0).normal(size=(5, 2))
        save_weights(model, self.path)
        restored = load_model(self.path)
        self.assertIsInstance(restored, MLP)
        self.assert_params_equal(model, restored)
        np.testing.assert_array_equal(model(X).data, restored(X).data)
        # 加载进不同种子的已有实例同样精确
        other = MLP([2, 16, 3], seed=99)
        load_weights(other, self.path)
        np.testing.assert_array_equal(model(X).data, other(X).data)

    def test_cnn_round_trip_exact(self):
        model = CNN(seed=1)
        X, _ = make_shapes(4, seed=2)
        save_weights(model, self.path)
        restored = load_model(self.path)
        self.assertIsInstance(restored, CNN)
        self.assertEqual(restored.size, 12)
        self.assert_params_equal(model, restored)
        np.testing.assert_array_equal(model(X).data, restored(X).data)

    def test_cnn_custom_size_round_trip(self):
        save_weights(CNN(seed=0, size=16), self.path)
        restored = load_model(self.path)
        self.assertEqual(restored.size, 16)
        self.assertEqual(restored(np.zeros((1, 1, 16, 16))).data.shape, (1, 4))

    def test_gpt_round_trip_exact(self):
        model = GPT(vocab=11, block=8, d=16, heads=2, layers=2, seed=1)
        idx = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
        save_weights(model, self.path)
        restored = load_model(self.path)
        self.assertIsInstance(restored, GPT)
        self.assert_params_equal(model, restored)
        np.testing.assert_array_equal(model(idx).data, restored(idx).data)
        self.assertEqual(model.generate([1, 2], 5, seed=0),
                         restored.generate([1, 2], 5, seed=0))

    def test_dense_layernorm_block_round_trip(self):
        rng = np.random.default_rng(0)
        for model in (Dense(4, 3, rng), LayerNorm(6),
                      Block(8, 2, np.random.default_rng(1))):
            save_weights(model, self.path)
            restored = load_model(self.path)
            self.assertIs(type(restored), type(model))
            self.assert_params_equal(model, restored)

    def test_metadata_contents(self):
        save_weights(MLP([2, 4, 3], seed=0), self.path)
        meta = inspect_weights(self.path)
        self.assertEqual(meta["format"], "mini-ai-weights")
        self.assertEqual(meta["version"], FORMAT_VERSION)
        self.assertEqual(meta["model_type"], "MLP")
        self.assertEqual(meta["config"], {"sizes": [2, 4, 3]})
        self.assertEqual(
            [(p["name"], p["shape"], p["dtype"]) for p in meta["params"]],
            [("layers.0.weight", [2, 4], "float64"),
             ("layers.0.bias", [1, 4], "float64"),
             ("layers.1.weight", [4, 3], "float64"),
             ("layers.1.bias", [1, 3], "float64")])

    def test_exact_path_no_suffix_appended_and_parent_created(self):
        path = os.path.join(self.dir.name, "sub", "dir", "my-weights")
        returned = save_weights(MLP([2, 3], seed=0), path)
        self.assertEqual(returned, path)
        self.assertTrue(os.path.isfile(path))
        self.assertFalse(os.path.exists(path + ".npz"))
        self.assertIsInstance(load_model(path), MLP)

    def test_load_preserves_tensor_identity_and_clears_grad(self):
        save_weights(MLP([2, 4, 3], seed=0), self.path)
        target = MLP([2, 4, 3], seed=7)
        before = list(target.params)
        for p in target.params:
            p.grad = np.ones_like(p.data)
        load_weights(target, self.path)
        self.assertTrue(all(a is b for a, b in zip(before, target.params)))
        self.assertTrue(all(p.grad is None for p in target.params))


class TestErrorPaths(CheckpointCase):
    def setUp(self):
        super().setUp()
        self.model = MLP([2, 4, 3], seed=0)
        save_weights(self.model, self.path)

    def assert_load_fails_and_model_unchanged(self, path, model=None):
        model = model or MLP([2, 4, 3], seed=5)
        snapshot = [p.data.copy() for p in model.params]
        with self.assertRaises(CheckpointError):
            load_weights(model, path)
        for p, snap in zip(model.params, snapshot):
            np.testing.assert_array_equal(p.data, snap)

    def test_version_mismatch(self):
        bad = self.bad_path(lambda raw, meta: meta.update(version=999))
        self.assert_load_fails_and_model_unchanged(bad)
        with self.assertRaises(CheckpointError):
            load_model(bad)

    def test_format_mismatch(self):
        bad = self.bad_path(lambda raw, meta: meta.update(format="other"))
        self.assert_load_fails_and_model_unchanged(bad)

    def test_missing_param_array(self):
        bad = self.bad_path(lambda raw, meta: raw.pop("p.layers.0.weight"))
        self.assert_load_fails_and_model_unchanged(bad)

    def test_extra_param_array_not_in_manifest(self):
        def mutate(raw, meta):
            raw["p.bogus"] = np.zeros(3)
        self.assert_load_fails_and_model_unchanged(self.bad_path(mutate))

    def test_extra_param_in_manifest_and_file(self):
        def mutate(raw, meta):
            raw["p.bogus"] = np.zeros(3)
            meta["params"].append(
                {"name": "bogus", "shape": [3], "dtype": "float64"})
        self.assert_load_fails_and_model_unchanged(self.bad_path(mutate))

    def test_duplicate_manifest_entry(self):
        def mutate(raw, meta):
            meta["params"].append(dict(meta["params"][0]))
        self.assert_load_fails_and_model_unchanged(self.bad_path(mutate))

    def test_shape_mismatch_against_model(self):
        # 清单与数组自洽、config 不变，但形状与模型对不上
        def mutate(raw, meta):
            raw["p.layers.0.weight"] = np.zeros((4, 2))
            meta["params"][0]["shape"] = [4, 2]
        self.assert_load_fails_and_model_unchanged(self.bad_path(mutate))

    def test_shape_mismatch_against_manifest(self):
        def mutate(raw, meta):
            meta["params"][0]["shape"] = [99, 4]
        self.assert_load_fails_and_model_unchanged(self.bad_path(mutate))

    def test_dtype_mismatch_not_silently_cast(self):
        def mutate(raw, meta):
            raw["p.layers.0.weight"] = raw["p.layers.0.weight"].astype(
                np.float32)
            meta["params"][0]["dtype"] = "float32"
        self.assert_load_fails_and_model_unchanged(self.bad_path(mutate))

    def test_non_finite_rejected(self):
        def mutate(raw, meta):
            arr = raw["p.layers.0.bias"].copy()
            arr[0, 0] = np.nan
            raw["p.layers.0.bias"] = arr
        self.assert_load_fails_and_model_unchanged(self.bad_path(mutate))

    def test_model_type_mismatch(self):
        cnn = CNN(seed=0)
        snapshot = [p.data.copy() for p in cnn.params]
        with self.assertRaises(CheckpointError):
            load_weights(cnn, self.path)
        for p, snap in zip(cnn.params, snapshot):
            np.testing.assert_array_equal(p.data, snap)

    def test_config_mismatch_different_width(self):
        self.assert_load_fails_and_model_unchanged(
            self.path, model=MLP([2, 8, 3], seed=0))

    def test_gpt_heads_mismatch_same_shapes(self):
        # heads 不改变任何参数形状，只比形状会静默错位，必须靠 config 拦下
        gpt = GPT(vocab=11, block=8, d=16, heads=2, layers=1, seed=0)
        path = os.path.join(self.dir.name, "gpt.npz")
        save_weights(gpt, path)
        other = GPT(vocab=11, block=8, d=16, heads=4, layers=1, seed=0)
        with self.assertRaises(CheckpointError):
            load_weights(other, path)

    def test_corrupted_and_truncated_files(self):
        text = os.path.join(self.dir.name, "text.npz")
        with open(text, "w") as f:
            f.write("not a zip archive at all")
        with self.assertRaises(CheckpointError):
            load_model(text)
        with open(self.path, "rb") as f:
            data = f.read()
        trunc = os.path.join(self.dir.name, "trunc.npz")
        with open(trunc, "wb") as f:
            f.write(data[:len(data) // 2])
        with self.assertRaises(CheckpointError):
            load_model(trunc)

    def test_missing_metadata(self):
        plain = os.path.join(self.dir.name, "plain.npz")
        with open(plain, "wb") as f:
            np.savez(f, w=np.zeros(3))
        with self.assertRaises(CheckpointError):
            load_model(plain)

    def test_missing_file_is_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            load_model(os.path.join(self.dir.name, "nope.npz"))

    def test_save_rejects_non_finite_and_unsupported(self):
        model = MLP([2, 3], seed=0)
        model.params[0].data[0, 0] = np.inf
        with self.assertRaises(CheckpointError):
            save_weights(model, self.path)
        with self.assertRaises(TypeError):
            save_weights(Tensor([1.0]), self.path)
        with self.assertRaises(TypeError):
            named_parameters(object())


class TestWeightsCli(CheckpointCase):
    def test_cli_weights_out_routing_and_guard(self):
        calls = []
        demos = {"weights": lambda fast=False, out=None:
                 calls.append((fast, out)),
                 "mlp": lambda fast=False: None}
        with mock.patch.object(
                sys, "argv",
                ["mini_ai.py", "weights", "--fast", "--out", "w.npz"]), \
                mock.patch.object(mini_ai, "DEMOS", demos):
            mini_ai.main()
        self.assertEqual(calls, [(True, "w.npz")])
        with mock.patch.object(
                sys, "argv", ["mini_ai.py", "mlp", "--out", "w.npz"]), \
                mock.patch.object(mini_ai, "DEMOS", demos):
            with self.assertRaises(SystemExit):  # --out 不对 mlp 有效
                mini_ai.main()

    def test_demo_weights_writes_loadable_file(self):
        from miniai.checkpoint import demo_weights
        out = os.path.join(self.dir.name, "demo.npz")
        self.assertEqual(demo_weights(fast=True, out=out), out)
        self.assertIsInstance(load_model(out), MLP)


if __name__ == "__main__":
    unittest.main()
