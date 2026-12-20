"""GPT 周期存档 --checkpoint-every 测试。

语义：--checkpoint 给出基础路径，训练中绝对步数每逢 N 的倍数，
另存一份派生文件 <stem>.step<六位步数><ext>（如 ckpt.npz ->
ckpt.step000004.npz），互不覆盖、已存在则拒绝（训练开始前预检，
保存时亦不覆盖）；训练结束仍按原语义把最终 checkpoint 写到
--checkpoint 原路径（可覆盖，供 --resume 同一文件推进）。
周期文件是完整 version 2 checkpoint，可直接 --resume，且存档
本身不消费随机数、不改变训练轨迹。
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import miniai.checkpoint as checkpoint_mod
from miniai.checkpoint import (CheckpointError, inspect_checkpoint,
                               load_model, periodic_checkpoint_path,
                               save_checkpoint)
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
    m = re.search(r"--- 模型生成的文字 \(提示词: .*?\) ---\n(.*?)"
                  r"\n\n注:", stdout, re.S)
    assert m, stdout
    return m.group(1)


def assert_params_equal(case, path_a, path_b):
    a, b = load_model(path_a), load_model(path_b)
    case.assertEqual(len(a.params), len(b.params))
    for pa, pb in zip(a.params, b.params):
        case.assertTrue(np.array_equal(pa.data, pb.data))


class CheckpointEveryCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = lambda name: os.path.join(self.dir.name, name)


class TestPeriodicNaming(CheckpointEveryCase):
    def test_derived_names(self):
        self.assertEqual(periodic_checkpoint_path("ckpt.npz", 4),
                         "ckpt.step000004.npz")
        self.assertEqual(periodic_checkpoint_path("ckpt", 4),
                         "ckpt.step000004")
        self.assertEqual(
            periodic_checkpoint_path(os.path.join("a", "b.tar.npz"), 12),
            os.path.join("a", "b.tar.step000012.npz"))
        # 超过六位不截断
        self.assertEqual(periodic_checkpoint_path("ckpt.npz", 1234567),
                         "ckpt.step1234567.npz")

    def test_derived_name_validation(self):
        for bad in (0, -1, True, 2.5, "4"):
            with self.assertRaises((ValueError, TypeError)):
                periodic_checkpoint_path("ckpt.npz", bad)
        with self.assertRaises((ValueError, TypeError)):
            periodic_checkpoint_path("", 4)

    def test_save_checkpoint_no_overwrite(self):
        chars = sorted(set(CORPUS))
        model = GPT(len(chars), block=32, d=64, heads=4, layers=2)
        target = self.path("keep.npz")
        with open(target, "wb") as f:
            f.write(b"sentinel")
        with self.assertRaises(FileExistsError):
            save_checkpoint(model, target, step=1, overwrite=False)
        with open(target, "rb") as f:
            self.assertEqual(f.read(), b"sentinel")
        # 默认仍可覆盖（--resume 与 --checkpoint 同一文件的既有语义）
        save_checkpoint(model, target, step=1)
        self.assertEqual(inspect_checkpoint(target)["step"], 1)


class TestDemoCheckpointEvery(CheckpointEveryCase):
    def test_periodic_files_and_trajectory_unchanged(self):
        kw = dict(seed=7, gen_tokens=20)
        full = demo_gpt(steps=6, checkpoint=self.path("full.npz"), **kw)
        run = demo_gpt(steps=6, checkpoint=self.path("ckpt.npz"),
                       checkpoint_every=2, **kw)
        # 存档不扰动轨迹：loss 与生成文本与无周期存档逐字一致
        self.assertEqual(run["losses"], full["losses"])
        self.assertEqual(run["generated"], full["generated"])
        self.assertEqual(
            run["periodic_checkpoints"],
            [{"step": s, "path": self.path(f"ckpt.step{s:06d}.npz")}
             for s in (2, 4, 6)])
        for s in (2, 4, 6):
            meta = inspect_checkpoint(self.path(f"ckpt.step{s:06d}.npz"))
            self.assertEqual(meta["step"], s)
            self.assertEqual(meta["optimizer"]["t"], s)
            self.assertEqual(meta["vocab"], sorted(set(CORPUS)))
            self.assertIsNotNone(meta["rng_state"])
        # 结束步恰逢周期：周期档案与最终文件并存、内容一致，
        # 最终文件仍是 --checkpoint 原路径
        self.assertEqual(inspect_checkpoint(self.path("ckpt.npz"))["step"], 6)
        assert_params_equal(self, self.path("ckpt.npz"),
                            self.path("ckpt.step000006.npz"))
        assert_params_equal(self, self.path("ckpt.npz"),
                            self.path("full.npz"))
        # 从中途周期文件续训与不间断训练等价
        resumed = demo_gpt(steps=2, resume=self.path("ckpt.step000004.npz"),
                           checkpoint=self.path("resumed.npz"),
                           gen_tokens=20)
        self.assertEqual(resumed["start_step"], 4)
        self.assertEqual(resumed["losses"], full["losses"][4:])
        self.assertEqual(resumed["generated"], full["generated"])
        assert_params_equal(self, self.path("resumed.npz"),
                            self.path("full.npz"))

    def test_periodic_on_absolute_step_after_resume(self):
        demo_gpt(steps=3, seed=1, gen_tokens=5,
                 checkpoint=self.path("base.npz"))
        run = demo_gpt(steps=5, gen_tokens=5,
                       resume=self.path("base.npz"),
                       checkpoint=self.path("out.npz"), checkpoint_every=2)
        # 绝对步数 4/6/8 触发（不是本次第 2/4 步即绝对 5/7）
        self.assertEqual([p["step"] for p in run["periodic_checkpoints"]],
                         [4, 6, 8])
        for s in (4, 6, 8):
            self.assertTrue(
                os.path.exists(self.path(f"out.step{s:06d}.npz")))
        self.assertEqual(inspect_checkpoint(self.path("out.npz"))["step"], 8)

    def test_every_larger_than_run_saves_only_final(self):
        run = demo_gpt(steps=3, seed=1, gen_tokens=5,
                       checkpoint=self.path("ckpt.npz"), checkpoint_every=10)
        self.assertEqual(run["periodic_checkpoints"], [])
        self.assertEqual(inspect_checkpoint(self.path("ckpt.npz"))["step"], 3)
        self.assertEqual(sorted(os.listdir(self.dir.name)), ["ckpt.npz"])

    def test_existing_periodic_file_refused_before_training(self):
        sentinel = self.path("ckpt.step000002.npz")
        with open(sentinel, "wb") as f:
            f.write(b"previous archive")
        with self.assertRaises(CheckpointError):
            demo_gpt(steps=4, seed=1, gen_tokens=5,
                     checkpoint=self.path("ckpt.npz"), checkpoint_every=2)
        with open(sentinel, "rb") as f:
            self.assertEqual(f.read(), b"previous archive")
        # 预检在训练前：最终文件也没有被写出
        self.assertFalse(os.path.exists(self.path("ckpt.npz")))

    def test_periodic_save_failure_aborts_keeps_earlier(self):
        real_save = checkpoint_mod.save_checkpoint

        def flaky(model, path, **kwargs):
            if kwargs.get("step") == 4 and kwargs.get("overwrite") is False:
                raise OSError("disk full (simulated)")
            return real_save(model, path, **kwargs)

        with mock.patch.object(checkpoint_mod, "save_checkpoint", flaky):
            with self.assertRaises(OSError):
                demo_gpt(steps=6, seed=1, gen_tokens=5,
                         checkpoint=self.path("ckpt.npz"),
                         checkpoint_every=2)
        # 更早的周期档案完好可续训；不假装完成、最终文件不存在
        self.assertEqual(
            inspect_checkpoint(self.path("ckpt.step000002.npz"))["step"], 2)
        self.assertFalse(os.path.exists(self.path("ckpt.npz")))

    def test_demo_validation(self):
        for bad in (0, -2, True, 2.5, "2"):
            with self.assertRaises(ValueError):
                demo_gpt(steps=2, gen_tokens=5,
                         checkpoint=self.path("c.npz"),
                         checkpoint_every=bad)
        with self.assertRaises(ValueError):
            demo_gpt(steps=2, gen_tokens=5, checkpoint_every=2)


class TestCliCheckpointEvery(CheckpointEveryCase):
    def test_cli_periodic_then_resume_from_periodic(self):
        full = run_cli(["gpt", "--steps", "6", "--seed", "7",
                        "--checkpoint", self.path("full.npz")])
        self.assertEqual(full.returncode, 0, full.stderr)
        run = run_cli(["gpt", "--steps", "6", "--seed", "7",
                       "--checkpoint", self.path("ckpt.npz"),
                       "--checkpoint-every", "4"])
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("ckpt.step000004.npz", run.stdout)
        self.assertEqual(final_loss(run.stdout), final_loss(full.stdout))
        self.assertEqual(generated(run.stdout), generated(full.stdout))
        # 新进程从周期文件续训，结果与不间断一致
        resumed = run_cli(["gpt", "--steps", "2",
                           "--resume", self.path("ckpt.step000004.npz"),
                           "--checkpoint", self.path("resumed.npz")])
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertEqual(final_loss(resumed.stdout),
                         final_loss(full.stdout))
        self.assertEqual(generated(resumed.stdout), generated(full.stdout))
        assert_params_equal(self, self.path("resumed.npz"),
                            self.path("full.npz"))

    def test_cli_existing_periodic_file_errors(self):
        sentinel = self.path("ckpt.step000002.npz")
        with open(sentinel, "wb") as f:
            f.write(b"previous archive")
        r = run_cli(["gpt", "--steps", "4", "--checkpoint",
                     self.path("ckpt.npz"), "--checkpoint-every", "2"])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("已存在", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        with open(sentinel, "rb") as f:
            self.assertEqual(f.read(), b"previous archive")
        self.assertFalse(os.path.exists(self.path("ckpt.npz")))

    def test_cli_validation(self):
        for args in (["mlp", "--checkpoint-every", "2"],
                     ["gpt", "--steps", "2", "--checkpoint-every", "0",
                      "--checkpoint", self.path("c.npz")],
                     ["gpt", "--steps", "2", "--checkpoint-every", "-1",
                      "--checkpoint", self.path("c.npz")],
                     ["gpt", "--steps", "2", "--checkpoint-every", "2"]):
            r = run_cli(args)
            self.assertNotEqual(r.returncode, 0, args)
            self.assertTrue(r.stderr.strip(), args)


if __name__ == "__main__":
    unittest.main()
