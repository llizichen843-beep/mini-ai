"""miniai.demos 与 mini_ai 命令行入口测试。"""
import sys
import unittest
from unittest import mock

import numpy as np

import mini_ai
from miniai.demos import gradcheck, selftest


class TestDemos(unittest.TestCase):
    def test_selftest_returns_true(self):
        self.assertTrue(selftest())

    def test_gradcheck_input_without_gradient(self):
        # f 不依赖某个输入时其梯度应视为 0，而不是崩溃
        self.assertTrue(gradcheck("unused", lambda a, b: (a * a).sum(), (2,), (3,)))


class TestCLI(unittest.TestCase):
    def run_main(self, argv, demos):
        with mock.patch.object(sys, "argv", ["mini_ai.py"] + argv), \
                mock.patch.object(mini_ai, "DEMOS", demos):
            mini_ai.main()

    def test_all_plus_selftest_runs_both(self):
        calls = []
        demos = {name: (lambda fast=False, _n=name, **kw: calls.append(_n))
                 for name in ["mlp", "kmeans", "cnn", "rl", "gpt", "selftest"]}
        self.run_main(["all", "selftest"], demos)
        self.assertEqual(calls, ["mlp", "kmeans", "cnn", "rl", "gpt", "selftest"])

    def test_failed_selftest_exits_nonzero(self):
        demos = {"selftest": lambda fast=False: False}
        with self.assertRaises(SystemExit) as ctx:
            self.run_main(["selftest"], demos)
        self.assertNotEqual(ctx.exception.code, 0)

    def test_text_without_gpt_is_an_error(self):
        demos = {"mlp": lambda fast=False: None}
        with self.assertRaises(SystemExit):
            self.run_main(["mlp", "--text", "x.txt"], demos)

    def test_unknown_demo_is_an_error(self):
        with self.assertRaises(SystemExit):
            self.run_main(["nope"], {})


if __name__ == "__main__":
    unittest.main()
