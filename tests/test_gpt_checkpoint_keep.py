"""GPT 周期档案保留策略 --checkpoint-keep 测试。

语义：--checkpoint 给出基础路径，--checkpoint-keep N（正整数，
默认不给即不删除任何档案）只保留步数最大的 N 个规范命名周期
档案 <stem>.step<六位步数><ext>，超出删除最旧。每次周期存档
后与训练结束最终 checkpoint 保存后各清理一次（含本次运行前
已存在的同名规则档案；不带 --checkpoint-every 时在训练结束
清理）。只删同目录规范命名的普通文件：最终 checkpoint 本身、
其他文件、未零填充名字、同名目录与符号链接永不删除；按步数
而非修改时间判定新旧；删除失败明确报错，不静默忽略。
"""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import miniai
import miniai.checkpoint as checkpoint_mod
from miniai.checkpoint import (CheckpointError, inspect_checkpoint,
                               list_periodic_checkpoints,
                               prune_periodic_checkpoints)
from miniai.gpt import demo_gpt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_cli(args):
    return subprocess.run(
        [sys.executable, os.path.join(REPO, "mini_ai.py")] + args,
        capture_output=True, text=True, cwd=REPO, timeout=300)


class CheckpointKeepCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = lambda name: os.path.join(self.dir.name, name)

    def touch(self, name, content=b"sentinel"):
        with open(self.path(name), "wb") as f:
            f.write(content)
        return self.path(name)

    def listing(self):
        return sorted(os.listdir(self.dir.name))


class TestPruneFunction(CheckpointKeepCase):
    def test_keeps_newest_by_step_only_deletes_canonical(self):
        for step in (2, 4, 6, 8):
            self.touch(f"ckpt.step{step:06d}.npz")
        decoys = ["ckpt.npz",                 # 最终 checkpoint 本身
                  "ckpt.step2.npz",           # 未零填充
                  "ckpt.step000000.npz",      # 步数 0
                  "ckpt.step000010.npz.bak",  # 额外后缀
                  "other.step000002.npz",     # 其他 stem
                  "ckpt.stepabcdef.npz",      # 非数字
                  "ckpt.step000012.txt"]      # 其他 ext
        for name in decoys:
            self.touch(name)
        os.mkdir(self.path("ckpt.step000014.npz"))     # 同名目录
        target = self.touch("elsewhere.bin")
        os.symlink(target, self.path("ckpt.step000016.npz"))  # 符号链接
        os.mkdir(self.path("sub"))
        with open(os.path.join(self.dir.name, "sub",
                               "ckpt.step000002.npz"), "wb") as f:
            f.write(b"nested")                          # 子目录不递归

        archives = list_periodic_checkpoints(self.path("ckpt.npz"))
        self.assertEqual([a["step"] for a in archives], [2, 4, 6, 8])

        deleted = prune_periodic_checkpoints(self.path("ckpt.npz"), 2)
        self.assertEqual([d["step"] for d in deleted], [2, 4])
        self.assertEqual(
            self.listing(),
            sorted(decoys + ["ckpt.step000006.npz", "ckpt.step000008.npz",
                             "ckpt.step000014.npz", "ckpt.step000016.npz",
                             "elsewhere.bin", "sub"]))
        with open(target, "rb") as f:      # 符号链接目标原样
            self.assertEqual(f.read(), b"sentinel")
        self.assertTrue(os.path.exists(
            os.path.join(self.dir.name, "sub", "ckpt.step000002.npz")))

    def test_keep_at_least_count_deletes_nothing(self):
        for step in (2, 4):
            self.touch(f"ckpt.step{step:06d}.npz")
        for keep in (2, 5):
            self.assertEqual(
                prune_periodic_checkpoints(self.path("ckpt.npz"), keep),
                [])
        self.assertEqual(self.listing(),
                         ["ckpt.step000002.npz", "ckpt.step000004.npz"])

    def test_newest_judged_by_step_not_mtime(self):
        old = self.touch("ckpt.step000002.npz")
        self.touch("ckpt.step000004.npz")
        future = time.time() + 3600
        os.utime(old, (future, future))  # 旧步数文件修改时间更新
        deleted = prune_periodic_checkpoints(self.path("ckpt.npz"), 1)
        self.assertEqual([d["step"] for d in deleted], [2])
        self.assertEqual(self.listing(), ["ckpt.step000004.npz"])

    def test_validation_and_missing_directory(self):
        for bad in (0, -1, True, 2.5, "2", None):
            with self.assertRaises(ValueError):
                prune_periodic_checkpoints(self.path("ckpt.npz"), bad)
        with self.assertRaises(ValueError):
            prune_periodic_checkpoints("", 1)
        # 目录尚不存在：无档案可删，返回空而不是报错
        missing = os.path.join(self.dir.name, "nope", "ckpt.npz")
        self.assertEqual(list_periodic_checkpoints(missing), [])
        self.assertEqual(prune_periodic_checkpoints(missing, 1), [])

    def test_delete_failure_is_explicit_and_others_still_tried(self):
        for step in (2, 4, 6):
            self.touch(f"ckpt.step{step:06d}.npz")
        real_unlink = os.unlink

        def flaky(path):
            if path.endswith("ckpt.step000002.npz"):
                raise PermissionError("denied (simulated)")
            return real_unlink(path)

        with mock.patch.object(checkpoint_mod.os, "unlink", flaky):
            with self.assertRaises(CheckpointError) as ctx:
                prune_periodic_checkpoints(self.path("ckpt.npz"), 1)
        self.assertIn("ckpt.step000002.npz", str(ctx.exception))
        # 失败不静默、也不连累其余删除：步数 4 已删，2 与 6 还在
        self.assertEqual(self.listing(),
                         ["ckpt.step000002.npz", "ckpt.step000006.npz"])

    def test_exported_from_package(self):
        self.assertIs(miniai.prune_periodic_checkpoints,
                      prune_periodic_checkpoints)
        self.assertIs(miniai.list_periodic_checkpoints,
                      list_periodic_checkpoints)


class TestDemoCheckpointKeep(CheckpointKeepCase):
    def test_keep_prunes_during_training_trajectory_unchanged(self):
        kw = dict(seed=7, gen_tokens=20)
        full = demo_gpt(steps=6, checkpoint=self.path("full.npz"),
                        checkpoint_every=2, **kw)
        run = demo_gpt(steps=6, checkpoint=self.path("ckpt.npz"),
                       checkpoint_every=2, checkpoint_keep=2, **kw)
        # 保留策略不扰动轨迹
        self.assertEqual(run["losses"], full["losses"])
        self.assertEqual(run["generated"], full["generated"])
        self.assertEqual(run["checkpoint_keep"], 2)
        self.assertEqual(run["pruned_checkpoints"],
                         [{"step": 2,
                           "path": self.path("ckpt.step000002.npz")}])
        self.assertEqual(
            [p["step"] for p in run["periodic_checkpoints"]], [2, 4, 6])
        # 只剩最近 2 个周期档案 + 最终文件，最终文件永不被删
        self.assertEqual(
            sorted(n for n in self.listing() if n.startswith("ckpt")),
            ["ckpt.npz", "ckpt.step000004.npz", "ckpt.step000006.npz"])
        self.assertEqual(inspect_checkpoint(self.path("ckpt.npz"))["step"],
                         6)

    def test_default_keeps_everything(self):
        run = demo_gpt(steps=6, seed=1, gen_tokens=5,
                       checkpoint=self.path("ckpt.npz"), checkpoint_every=2)
        self.assertIsNone(run["checkpoint_keep"])
        self.assertEqual(run["pruned_checkpoints"], [])
        self.assertEqual(self.listing(),
                         ["ckpt.npz", "ckpt.step000002.npz",
                          "ckpt.step000004.npz", "ckpt.step000006.npz"])

    def test_keep_without_every_prunes_existing_at_end(self):
        for step in (2, 4, 6):
            self.touch(f"ckpt.step{step:06d}.npz", b"old archive")
        run = demo_gpt(steps=2, seed=1, gen_tokens=5,
                       checkpoint=self.path("ckpt.npz"), checkpoint_keep=1)
        self.assertEqual([d["step"] for d in run["pruned_checkpoints"]],
                         [2, 4])
        self.assertEqual(self.listing(),
                         ["ckpt.npz", "ckpt.step000006.npz"])
        self.assertEqual(inspect_checkpoint(self.path("ckpt.npz"))["step"],
                         2)

    def test_keep_with_resume(self):
        demo_gpt(steps=3, seed=1, gen_tokens=5,
                 checkpoint=self.path("base.npz"))
        run = demo_gpt(steps=5, gen_tokens=5,
                       resume=self.path("base.npz"),
                       checkpoint=self.path("out.npz"), checkpoint_every=2,
                       checkpoint_keep=1)
        # 绝对步数 4/6/8 周期存档，只保留最近 1 个
        self.assertEqual([p["step"] for p in run["periodic_checkpoints"]],
                         [4, 6, 8])
        self.assertEqual([d["step"] for d in run["pruned_checkpoints"]],
                         [4, 6])
        self.assertEqual(
            sorted(n for n in self.listing() if n.startswith("out")),
            ["out.npz", "out.step000008.npz"])
        self.assertEqual(inspect_checkpoint(self.path("out.npz"))["step"],
                         8)

    def test_prune_failure_aborts_explicitly(self):
        real_unlink = os.unlink

        def denied(path):
            # 只拒绝删周期档案本身，不影响存档的临时文件清理
            if os.path.basename(path) == "ckpt.step000002.npz":
                raise PermissionError("denied (simulated)")
            return real_unlink(path)

        with mock.patch.object(checkpoint_mod.os, "unlink", denied):
            with self.assertRaises(CheckpointError):
                demo_gpt(steps=6, seed=1, gen_tokens=5,
                         checkpoint=self.path("ckpt.npz"),
                         checkpoint_every=2, checkpoint_keep=1)
        # 中止时刚存的周期档案完好可续训，不假装训练完成
        self.assertEqual(
            inspect_checkpoint(self.path("ckpt.step000004.npz"))["step"], 4)
        self.assertFalse(os.path.exists(self.path("ckpt.npz")))
        self.assertIs(os.unlink, real_unlink)

    def test_demo_validation(self):
        for bad in (0, -2, True, 2.5, "2"):
            with self.assertRaises(ValueError):
                demo_gpt(steps=2, gen_tokens=5,
                         checkpoint=self.path("c.npz"),
                         checkpoint_keep=bad)
        with self.assertRaises(ValueError):
            demo_gpt(steps=2, gen_tokens=5, checkpoint_keep=2)
        # 仅生成模式与保留策略冲突，明确报错不静默忽略
        with self.assertRaises(ValueError):
            demo_gpt(generate_only=True, resume=self.path("c.npz"),
                     checkpoint_keep=2)


class TestCliCheckpointKeep(CheckpointKeepCase):
    def test_cli_keep_prunes_and_reports(self):
        run = run_cli(["gpt", "--steps", "6", "--seed", "7",
                       "--checkpoint", self.path("ckpt.npz"),
                       "--checkpoint-every", "2",
                       "--checkpoint-keep", "2"])
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("保留策略", run.stdout)
        self.assertIn("ckpt.step000002.npz", run.stdout)
        self.assertEqual(self.listing(),
                         ["ckpt.npz", "ckpt.step000004.npz",
                          "ckpt.step000006.npz"])

    def test_cli_keep_without_every(self):
        for step in (2, 4):
            self.touch(f"ckpt.step{step:06d}.npz", b"old archive")
        run = run_cli(["gpt", "--steps", "2", "--seed", "1",
                       "--checkpoint", self.path("ckpt.npz"),
                       "--checkpoint-keep", "1"])
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(self.listing(),
                         ["ckpt.npz", "ckpt.step000004.npz"])

    def test_cli_validation(self):
        for args in (["mlp", "--checkpoint-keep", "2"],
                     ["gpt", "--steps", "2", "--checkpoint-keep", "0",
                      "--checkpoint", self.path("c.npz")],
                     ["gpt", "--steps", "2", "--checkpoint-keep", "-1",
                      "--checkpoint", self.path("c.npz")],
                     ["gpt", "--steps", "2", "--checkpoint-keep", "2"],
                     ["gpt", "--generate-only", "--resume",
                      self.path("c.npz"), "--checkpoint-keep", "2"]):
            r = run_cli(args)
            self.assertNotEqual(r.returncode, 0, args)
            self.assertTrue(r.stderr.strip(), args)
            self.assertNotIn("Traceback", r.stderr, args)


if __name__ == "__main__":
    unittest.main()
