"""GPT 演示 CLI 的 --checkpoint / --resume 端到端测试。

核心等价性：确定性种子下，训练若干步存 checkpoint、新进程
--resume 继续，与不间断训练的最终 loss、生成文本、参数逐元素
一致（--steps 是本次运行步数，学习率按绝对步数衰减）。
词表不一致 / 文件损坏 / 旧 v1 缺续训状态必须明确报错退出，
不假装续训。
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from miniai.checkpoint import (CheckpointError, inspect_checkpoint,
                               load_model, save_weights)
from miniai.gpt import CORPUS, GPT, demo_gpt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_cli(args):
    return subprocess.run(
        [sys.executable, os.path.join(REPO, "mini_ai.py")] + args,
        capture_output=True, text=True, cwd=REPO, timeout=300)


def final_loss(stdout):
    hits = re.findall(r"step\s+(\d+)\s+loss ([0-9.]+)", stdout)
    assert hits, stdout
    return hits[-1]


def generated(stdout):
    m = re.search(r"--- 模型生成的文字 \(提示词: .*?\) ---\n(.*?)\n\n注:",
                  stdout, re.S)
    assert m, stdout
    return m.group(1)


class TestGptCliResume(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = lambda name: os.path.join(self.dir.name, name)

    def test_cli_resume_in_new_process_matches_uninterrupted(self):
        full = run_cli(["gpt", "--steps", "6", "--seed", "7",
                        "--checkpoint", self.path("full.npz")])
        self.assertEqual(full.returncode, 0, full.stderr)
        part = run_cli(["gpt", "--steps", "4", "--seed", "7",
                        "--checkpoint", self.path("part.npz")])
        self.assertEqual(part.returncode, 0, part.stderr)
        resumed = run_cli(["gpt", "--steps", "2",
                           "--resume", self.path("part.npz"),
                           "--checkpoint", self.path("resumed.npz")])
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertIn("恢复", resumed.stdout)
        # 最终 loss（绝对步数 6）与生成文本完全一致
        self.assertEqual(final_loss(full.stdout), ("6", final_loss(full.stdout)[1]))
        self.assertEqual(final_loss(resumed.stdout), final_loss(full.stdout))
        self.assertEqual(generated(resumed.stdout), generated(full.stdout))
        # 参数逐元素一致，checkpoint 元数据含步数与词表映射
        a, b = load_model(self.path("full.npz")), load_model(self.path("resumed.npz"))
        for pa, pb in zip(a.params, b.params):
            self.assertTrue(np.array_equal(pa.data, pb.data))
        meta = inspect_checkpoint(self.path("resumed.npz"))
        self.assertEqual(meta["step"], 6)
        self.assertEqual(meta["vocab"], sorted(set(CORPUS)))
        self.assertEqual(meta["optimizer"]["t"], 6)
        self.assertIsNotNone(meta["rng_state"])

    def test_demo_gpt_resume_losses_exact(self):
        kw = dict(seed=3, gen_tokens=20)
        full = demo_gpt(steps=5, **kw)
        demo_gpt(steps=3, checkpoint=self.path("p.npz"), **kw)
        resumed = demo_gpt(steps=2, resume=self.path("p.npz"), **kw)
        self.assertEqual(resumed["start_step"], 3)
        self.assertEqual(resumed["end_step"], 5)
        self.assertEqual(resumed["losses"], full["losses"][3:])
        self.assertEqual(resumed["generated"], full["generated"])

    def test_resume_and_checkpoint_same_path_advances_step(self):
        demo_gpt(steps=2, seed=1, gen_tokens=5, checkpoint=self.path("c.npz"))
        demo_gpt(steps=1, gen_tokens=5, resume=self.path("c.npz"),
                 checkpoint=self.path("c.npz"))
        self.assertEqual(inspect_checkpoint(self.path("c.npz"))["step"], 3)

    def test_vocab_mismatch_errors_not_silent(self):
        text_a = self.path("a.txt")
        text_b = self.path("b.txt")
        with open(text_a, "w", encoding="utf-8") as f:
            f.write("abcd efgh ijkl mnop " * 20)
        with open(text_b, "w", encoding="utf-8") as f:
            f.write("wxyz uvwx stuv qrsp " * 20)  # 同长度、不同词表
        demo_gpt(steps=1, text=text_a, gen_tokens=5,
                 checkpoint=self.path("a.npz"))
        with self.assertRaises(CheckpointError):
            demo_gpt(steps=1, text=text_b, gen_tokens=5,
                     resume=self.path("a.npz"))
        # 不带 --text（默认语料词表不同）同样明确报错
        r = run_cli(["gpt", "--steps", "1", "--resume", self.path("a.npz")])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("词表", r.stderr)

    def test_v1_weights_file_cannot_resume(self):
        chars = sorted(set(CORPUS))
        save_weights(GPT(len(chars), block=32, d=64, heads=4, layers=2),
                     self.path("v1.npz"))
        r = run_cli(["gpt", "--steps", "1", "--resume", self.path("v1.npz"),
                     "--checkpoint", self.path("out.npz")])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("version=1", r.stderr)
        self.assertFalse(os.path.exists(self.path("out.npz")))

    def test_corrupt_and_missing_resume_file_error(self):
        with open(self.path("bad.npz"), "wb") as f:
            f.write(b"not a checkpoint at all")
        for target in (self.path("bad.npz"), self.path("missing.npz")):
            r = run_cli(["gpt", "--steps", "1", "--resume", target])
            self.assertNotEqual(r.returncode, 0, target)
            self.assertTrue(r.stderr.strip(), target)

    def test_cli_validation(self):
        for args in (["mlp", "--checkpoint", "x.npz"],
                     ["mlp", "--resume", "x.npz"],
                     ["mlp", "--steps", "3"],
                     ["gpt", "--steps", "0"],
                     ["gpt", "--steps", "-2"],
                     ["gpt", "--seed", "-1"]):
            r = run_cli(args)
            self.assertNotEqual(r.returncode, 0, args)


    def test_generate_accepts_generator_and_consumes_it(self):
        gpt = GPT(10, block=8, d=16, heads=2, layers=1, seed=0)
        a = gpt.generate([1, 2], 5, seed=np.random.default_rng(42))
        b = gpt.generate([1, 2], 5, seed=np.random.default_rng(42))
        self.assertEqual(a, b)
        rng = np.random.default_rng(42)
        gpt.generate([1, 2], 5, seed=rng)
        self.assertNotEqual(rng.bit_generator.state,
                            np.random.default_rng(42).bit_generator.state)


if __name__ == "__main__":
    unittest.main()
