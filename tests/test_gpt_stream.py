"""GPT 大语料流式读取（--stream）测试。

流式模式两遍分块读文件：第一遍扫描词表/长度/开头，第二遍逐块
编码进临时 memmap，训练按随机下标切 batch。全文永不进内存，
但抽 batch 的随机数消费与全量读取完全相同——同文本/同种子/
同步数下 loss、生成文本、续训轨迹必须逐元素一致。参数冲突、
文件两遍之间被改动、临时文件残留都必须被明确处理。
"""
import glob
import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from miniai.checkpoint import CheckpointError
from miniai.gpt import (_encoded_corpus_memmap, demo_gpt,
                        generate_from_checkpoint, iter_text_chunks,
                        scan_text_corpus)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT = "你好世界 hello world, 流式读取 streaming test! 0123456789\n" * 30


def run_cli(args):
    return subprocess.run(
        [sys.executable, os.path.join(REPO, "mini_ai.py")] + args,
        capture_output=True, text=True, cwd=REPO, timeout=300)


def generated(stdout):
    m = re.search(r"--- 模型生成的文字 \(提示词: .*?\) ---\n(.*?)\n\n注:",
                  stdout, re.S)
    assert m, stdout
    return m.group(1)


class TestGptStream(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = lambda name: os.path.join(self.dir.name, name)
        self.text = self.path("corpus.txt")
        with open(self.text, "w", encoding="utf-8") as f:
            f.write(TEXT)

    def test_iter_chunks_bounded_and_lossless(self):
        chunks = list(iter_text_chunks(self.text, chunk_chars=7))
        self.assertTrue(all(1 <= len(c) <= 7 for c in chunks))
        self.assertEqual("".join(chunks), TEXT)  # 多字节字符不切坏
        self.assertGreater(len(chunks), 100)
        for bad in (0, -1, True, 1.5, "7"):
            with self.assertRaises(ValueError):  # 参数非法立即报错
                iter_text_chunks(self.text, chunk_chars=bad)
        with self.assertRaises(OSError):
            list(iter_text_chunks(self.path("missing.txt")))

    def test_scan_matches_full_read(self):
        chars, length, head = scan_text_corpus(self.text, chunk_chars=5)
        self.assertEqual(chars, sorted(set(TEXT)))
        self.assertEqual(length, len(TEXT))
        self.assertEqual(head, TEXT[:17])
        empty = self.path("empty.txt")
        open(empty, "w").close()
        self.assertEqual(scan_text_corpus(empty), ([], 0, ""))

    def test_memmap_encoding_values_dtype_and_cleanup(self):
        chars, length, _ = scan_text_corpus(self.text, chunk_chars=9)
        stoi = {c: i for i, c in enumerate(chars)}
        old_tempdir = tempfile.tempdir
        tempfile.tempdir = self.dir.name
        self.addCleanup(setattr, tempfile, "tempdir", old_tempdir)
        with _encoded_corpus_memmap(self.text, stoi, length, 9) as data:
            self.assertIsInstance(data, np.memmap)
            self.assertEqual(data.dtype, np.uint8)  # 词表 <= 256
            self.assertEqual(data.shape, (length,))
            self.assertTrue(np.array_equal(
                np.asarray(data), [stoi[c] for c in TEXT]))
            self.assertEqual(
                len(glob.glob(self.path("mini-ai-corpus-*.bin"))), 1)
        # 退出上下文后临时编码文件被删除，不残留
        self.assertEqual(glob.glob(self.path("mini-ai-corpus-*.bin")), [])

    def test_memmap_rejects_file_changed_between_passes(self):
        chars, length, _ = scan_text_corpus(self.text)
        stoi = {c: i for i, c in enumerate(chars)}
        old_tempdir = tempfile.tempdir
        tempfile.tempdir = self.dir.name
        self.addCleanup(setattr, tempfile, "tempdir", old_tempdir)
        # 变长 / 变短 / 出现词表外字符：都明确报错且不残留临时文件
        for mutated in (TEXT + "x", TEXT[:-10], "Ω" + TEXT[1:]):
            with open(self.text, "w", encoding="utf-8") as f:
                f.write(mutated)
            with self.assertRaises(ValueError):
                with _encoded_corpus_memmap(self.text, stoi, length, 64):
                    pass
            self.assertEqual(
                glob.glob(self.path("mini-ai-corpus-*.bin")), [])

    def test_stream_training_matches_full_read_exactly(self):
        kw = dict(steps=4, text=self.text, seed=5, gen_tokens=12)
        full = demo_gpt(**kw)
        streamed = demo_gpt(stream=True, chunk_chars=7, **kw)
        self.assertEqual(streamed["losses"], full["losses"])
        self.assertEqual(streamed["generated"], full["generated"])
        self.assertTrue(streamed["stream"])
        self.assertEqual(streamed["chunk_chars"], 7)
        self.assertFalse(full["stream"])
        self.assertIsNone(full["chunk_chars"])
        # 默认分块大小生效值如实回报
        default = demo_gpt(steps=1, text=self.text, seed=5, gen_tokens=1,
                           stream=True)
        self.assertEqual(default["chunk_chars"], 65536)

    def test_stream_resume_matches_uninterrupted(self):
        ckpt = self.path("ckpt.npz")
        demo_gpt(steps=3, text=self.text, seed=3, gen_tokens=5,
                 stream=True, chunk_chars=11, checkpoint=ckpt)
        resumed = demo_gpt(steps=3, text=self.text, seed=3, gen_tokens=10,
                           stream=True, chunk_chars=11, resume=ckpt)
        whole = demo_gpt(steps=6, text=self.text, seed=3, gen_tokens=10)
        self.assertEqual(resumed["losses"], whole["losses"][3:])
        self.assertEqual(resumed["generated"], whole["generated"])
        # 旧 checkpoint（全量读取训练）也可流式续训，轨迹一致
        ckpt2 = self.path("ckpt2.npz")
        demo_gpt(steps=3, text=self.text, seed=3, gen_tokens=5,
                 checkpoint=ckpt2)
        resumed2 = demo_gpt(steps=3, text=self.text, gen_tokens=10,
                            stream=True, resume=ckpt2)
        self.assertEqual(resumed2["losses"], whole["losses"][3:])

    def test_stream_generate_only_vocab_check(self):
        ckpt = self.path("ckpt.npz")
        demo_gpt(steps=2, text=self.text, seed=1, gen_tokens=5,
                 checkpoint=ckpt)
        kw = dict(resume=ckpt, text=self.text, prompt="你好", seed=0,
                  gen_tokens=10)
        full = generate_from_checkpoint(**kw)
        streamed = generate_from_checkpoint(stream=True, chunk_chars=3,
                                            **kw)
        self.assertEqual(streamed["generated"], full["generated"])
        self.assertTrue(streamed["stream"])
        other = self.path("other.txt")
        with open(other, "w", encoding="utf-8") as f:
            f.write("wxyz uvwx stuv qrsp " * 20)
        with self.assertRaises(CheckpointError):  # 词表不一致仍拦截
            generate_from_checkpoint(resume=ckpt, text=other, stream=True,
                                     prompt="wxyz", seed=0, gen_tokens=5)

    def test_stream_parameter_validation(self):
        for kw in (dict(stream=True),                      # 无 text
                   dict(stream=True, chunk_chars=0, text=self.text),
                   dict(stream=True, chunk_chars=True, text=self.text),
                   dict(chunk_chars=10, text=self.text),   # 无 stream
                   dict(stream="yes", text=self.text),
                   dict(generate_only=True, stream=True,
                        resume=self.path("x.npz"))):       # 仅生成无 text
            with self.assertRaises(ValueError, msg=str(kw)):
                demo_gpt(steps=1, gen_tokens=1, **kw)

    def test_stream_short_and_missing_text(self):
        short = self.path("short.txt")
        with open(short, "w", encoding="utf-8") as f:
            f.write("太短了" * 5)
        with self.assertRaises(SystemExit):  # 与全量读取同一错误
            demo_gpt(steps=1, text=short, stream=True, gen_tokens=1)
        with self.assertRaises(OSError):
            demo_gpt(steps=1, text=self.path("missing.txt"), stream=True,
                     gen_tokens=1)

    def test_stream_temp_file_cleaned_after_training_and_error(self):
        old_tempdir = tempfile.tempdir
        tempfile.tempdir = self.dir.name
        self.addCleanup(setattr, tempfile, "tempdir", old_tempdir)
        demo_gpt(steps=2, text=self.text, seed=0, gen_tokens=3,
                 stream=True, chunk_chars=13)
        self.assertEqual(glob.glob(self.path("mini-ai-corpus-*.bin")), [])
        # 周期档案已存在导致开训前报错：不编码、不残留临时文件
        ckpt = self.path("ckpt.npz")
        open(self.path("ckpt.step000001.npz"), "w").close()
        with self.assertRaises(CheckpointError):
            demo_gpt(steps=2, text=self.text, seed=0, gen_tokens=3,
                     stream=True, checkpoint=ckpt, checkpoint_every=1)
        self.assertEqual(glob.glob(self.path("mini-ai-corpus-*.bin")), [])

    def test_cli_stream_matches_full_read(self):
        base = ["gpt", "--text", self.text, "--steps", "3",
                "--seed", "5", "--gen-tokens", "12"]
        full = run_cli(base)
        self.assertEqual(full.returncode, 0, full.stderr)
        streamed = run_cli(base + ["--stream", "--chunk-chars", "7"])
        self.assertEqual(streamed.returncode, 0, streamed.stderr)
        self.assertIn("流式分块读取", streamed.stdout)
        self.assertEqual(generated(streamed.stdout),
                         generated(full.stdout))

    def test_cli_stream_conflicts(self):
        for args in (["gpt", "--stream"],                       # 无 --text
                     ["gpt", "--text", self.text, "--chunk-chars", "7"],
                     ["gpt", "--text", self.text, "--stream",
                      "--chunk-chars", "0"],
                     ["mlp", "--stream", "--text", self.text]):
            r = run_cli(args)
            self.assertNotEqual(r.returncode, 0, args)
            self.assertIn("error", r.stderr)


if __name__ == "__main__":
    unittest.main()
