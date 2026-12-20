"""GPT 仅生成模式（--generate-only）测试。

加载 checkpoint 只生成文本：不训练、不更新参数、不写新
checkpoint；词表随 checkpoint 恢复（可不带 --text），带 --text
时须与 checkpoint 词表完全一致。损坏 / 缺失 / 旧 v1 / 词表不
一致 / 与训练参数冲突都必须明确报错，不静默忽略。
"""
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from miniai.checkpoint import (CheckpointError, load_model, save_weights)
from miniai.gpt import CORPUS, GPT, demo_gpt
from miniai.nn import MLP

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_cli(args):
    return subprocess.run(
        [sys.executable, os.path.join(REPO, "mini_ai.py")] + args,
        capture_output=True, text=True, cwd=REPO, timeout=300)


def generated(stdout):
    m = re.search(r"--- 模型生成的文字 \(提示词: .*?\) ---\n(.*?)\n\n注:",
                  stdout, re.S)
    assert m, stdout
    return m.group(1)


def file_digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class TestGptGenerateOnly(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = lambda name: os.path.join(self.dir.name, name)
        self.ckpt = self.path("ckpt.npz")
        self.trained = demo_gpt(steps=3, seed=7, gen_tokens=20,
                                checkpoint=self.ckpt)
        self.digest = file_digest(self.ckpt)

    def test_generate_only_params_and_file_unchanged_deterministic(self):
        kw = dict(generate_only=True, resume=self.ckpt, prompt="A neural",
                  seed=42, gen_tokens=20)
        a = demo_gpt(**kw)
        b = demo_gpt(**kw)
        self.assertEqual(a["generated"], b["generated"])  # 同种子确定
        self.assertTrue(a["generated"].startswith("A neural"))
        self.assertEqual(len(a["generated"]), len("A neural") + 20)
        self.assertEqual(a["losses"], [])
        self.assertEqual((a["start_step"], a["end_step"]), (3, 3))
        self.assertTrue(a["generate_only"])
        self.assertIsNone(a["checkpoint"])
        # 参数与 checkpoint 中逐元素一致：生成没有更新任何参数
        ref = load_model(self.ckpt)
        for pa, pb in zip(a["model"].params, ref.params):
            self.assertTrue(np.array_equal(pa.data, pb.data))
        # checkpoint 文件本身未被改写，也没有新文件产生
        self.assertEqual(file_digest(self.ckpt), self.digest)
        self.assertEqual(os.listdir(self.dir.name), ["ckpt.npz"])

    def test_generate_only_without_seed_uses_checkpoint_rng(self):
        # 训练结束时 checkpoint 在生成之前保存、生成消费训练 rng；
        # 仅生成不给 seed 时恢复该 rng 状态，结果与训练时生成一致
        r = demo_gpt(generate_only=True, resume=self.ckpt,
                     prompt="A neural network ", gen_tokens=20)
        self.assertEqual(r["generated"], self.trained["generated"])
        r2 = demo_gpt(generate_only=True, resume=self.ckpt,
                      prompt="A neural network ", gen_tokens=20)
        self.assertEqual(r2["generated"], r["generated"])

    def test_cli_generate_only_new_process(self):
        args = ["gpt", "--generate-only", "--resume", self.ckpt,
                "--prompt", "A neural", "--seed", "42",
                "--gen-tokens", "20", "--temperature", "0.8"]
        a = run_cli(args)
        self.assertEqual(a.returncode, 0, a.stderr)
        b = run_cli(args)
        self.assertEqual(b.returncode, 0, b.stderr)
        self.assertEqual(generated(a.stdout), generated(b.stdout))
        self.assertNotIn("loss", a.stdout)  # 没有训练
        self.assertEqual(file_digest(self.ckpt), self.digest)

    def test_vocab_from_checkpoint_and_text_mismatch(self):
        text_a, text_b = self.path("a.txt"), self.path("b.txt")
        with open(text_a, "w", encoding="utf-8") as f:
            f.write("abcd efgh ijkl mnop " * 20)
        with open(text_b, "w", encoding="utf-8") as f:
            f.write("wxyz uvwx stuv qrsp " * 20)
        demo_gpt(steps=1, text=text_a, gen_tokens=5, seed=1,
                 checkpoint=self.path("a.npz"))
        # 不带 --text：词表随 checkpoint 恢复，直接生成
        r = demo_gpt(generate_only=True, resume=self.path("a.npz"),
                     prompt="abcd", seed=0, gen_tokens=10)
        self.assertTrue(r["generated"].startswith("abcd"))
        self.assertTrue(set(r["generated"]) <= set("abcd efgh ijkl mnop"))
        # 带同一 --text 核对通过；不同词表明确报错
        demo_gpt(generate_only=True, resume=self.path("a.npz"),
                 text=text_a, prompt="abcd", seed=0, gen_tokens=5)
        with self.assertRaises(CheckpointError):
            demo_gpt(generate_only=True, resume=self.path("a.npz"),
                     text=text_b, prompt="wxyz", seed=0, gen_tokens=5)
        # prompt 含词表外字符：明确报错，不静默删字
        with self.assertRaises(ValueError):
            demo_gpt(generate_only=True, resume=self.path("a.npz"),
                     prompt="abcz", seed=0, gen_tokens=5)

    def test_error_paths(self):
        chars = sorted(set(CORPUS))
        save_weights(GPT(len(chars), block=32, d=64, heads=4, layers=2),
                     self.path("v1.npz"))
        save_weights(MLP([4, 8, 2], seed=0), self.path("mlp.npz"))
        with open(self.path("bad.npz"), "wb") as f:
            f.write(b"not a checkpoint at all")
        for target in (self.path("v1.npz"), self.path("mlp.npz"),
                       self.path("bad.npz"), self.path("missing.npz")):
            with self.assertRaises((CheckpointError, OSError), msg=target):
                demo_gpt(generate_only=True, resume=target, seed=0,
                         gen_tokens=5)
            r = run_cli(["gpt", "--generate-only", "--resume", target])
            self.assertNotEqual(r.returncode, 0, target)
            self.assertTrue(r.stderr.strip(), target)

    def test_conflicts_and_validation(self):
        # demo 层：与训练语义冲突的参数一律明确报错
        for kw in (dict(steps=1), dict(checkpoint=self.path("x.npz")),
                   dict(checkpoint_every=2), dict(fast=True)):
            with self.assertRaises(ValueError, msg=str(kw)):
                demo_gpt(generate_only=True, resume=self.ckpt, **kw)
        with self.assertRaises(ValueError):  # 必须给 resume
            demo_gpt(generate_only=True)
        for kw in (dict(gen_tokens=-1), dict(gen_tokens=1.5),
                   dict(temperature=0), dict(temperature=-0.5),
                   dict(temperature=float("nan")),
                   dict(temperature=float("inf")), dict(seed=-1)):
            with self.assertRaises(ValueError, msg=str(kw)):
                demo_gpt(generate_only=True, resume=self.ckpt, **kw)
        self.assertFalse(os.path.exists(self.path("x.npz")))
        # CLI 层：冲突 / 缺 resume / 非 gpt / 非法生成参数都非零退出
        for args in (["gpt", "--generate-only"],
                     ["gpt", "--generate-only", "--resume", self.ckpt,
                      "--steps", "1"],
                     ["gpt", "--generate-only", "--resume", self.ckpt,
                      "--checkpoint", self.path("y.npz")],
                     ["gpt", "--generate-only", "--resume", self.ckpt,
                      "--checkpoint", self.path("y.npz"),
                      "--checkpoint-every", "2"],
                     ["gpt", "--generate-only", "--resume", self.ckpt,
                      "--fast"],
                     ["mlp", "--generate-only", "--resume", self.ckpt],
                     ["gpt", "--generate-only", "--resume", self.ckpt,
                      "--gen-tokens", "-1"],
                     ["gpt", "--generate-only", "--resume", self.ckpt,
                      "--temperature", "0"],
                     ["gpt", "--generate-only", "--resume", self.ckpt,
                      "--temperature", "nan"],
                     ["gpt", "--gen-tokens", "-1"],
                     ["gpt", "--temperature", "-1"]):
            r = run_cli(args)
            self.assertNotEqual(r.returncode, 0, args)
        self.assertFalse(os.path.exists(self.path("y.npz")))
        self.assertEqual(file_digest(self.ckpt), self.digest)

    def test_gen_tokens_zero_returns_prompt_only(self):
        r = demo_gpt(generate_only=True, resume=self.ckpt,
                     prompt="A neural", seed=0, gen_tokens=0)
        self.assertEqual(r["generated"], "A neural")


if __name__ == "__main__":
    unittest.main()
