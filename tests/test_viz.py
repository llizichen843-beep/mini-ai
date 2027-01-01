"""miniai.viz 测试：SVG 训练曲线、决策边界、HTML 报告与 viz CLI。"""
import os
import sys
import tempfile
import unittest
import warnings
import xml.etree.ElementTree as ET
from unittest import mock

import numpy as np

import mini_ai
from miniai.viz import decision_boundary_svg, demo_viz, html_page, line_chart_svg

NS = "{http://www.w3.org/2000/svg}"


def parse(svg):
    return ET.fromstring(svg)  # 能解析 = 标签闭合、转义正确


class TestLineChart(unittest.TestCase):
    def test_multi_series_well_formed_with_legend(self):
        svg = line_chart_svg({"loss": [2.0, 1.0, 0.5], "acc": [0.3, 0.6, 0.9]},
                             title="训练曲线", xlabel="epoch", ylabel="value")
        root = parse(svg)
        self.assertEqual(len(root.findall(f"{NS}polyline")), 2)
        for text in ("loss", "acc", "训练曲线", "epoch"):
            self.assertIn(text, svg)

    def test_single_sequence_and_single_point(self):
        self.assertEqual(len(parse(line_chart_svg([1.0, 2.0])).findall(f"{NS}polyline")), 1)
        root = parse(line_chart_svg([3.0]))  # 单点画圆点, 不画折线
        self.assertEqual(len(root.findall(f"{NS}polyline")), 0)
        self.assertGreaterEqual(len(root.findall(f"{NS}circle")), 1)

    def test_constant_and_unequal_lengths(self):
        parse(line_chart_svg({"a": [1.0, 1.0, 1.0], "b": [5.0]}))  # 不除零

    def test_escapes_labels(self):
        svg = line_chart_svg({"<script>": [1.0, 2.0]}, title="<b>x</b>")
        parse(svg)
        self.assertNotIn("<script>", svg)
        self.assertIn("&lt;script&gt;", svg)

    def test_rejects_bad_input(self):
        for bad in ({}, [], {"a": []}, {"a": [1.0, float("nan")]},
                    {"a": [float("inf")]}, {"a": [[1.0, 2.0]]}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                line_chart_svg(bad)
        with self.assertRaises(ValueError):
            line_chart_svg([1.0, 2.0], width=10)


class TestDecisionBoundary(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = np.vstack([rng.normal([-2, -2], 0.5, (20, 2)),
                            rng.normal([2, 2], 0.5, (20, 2))])
        self.y = np.array([0] * 20 + [1] * 20)
        self.predict = lambda P: (P[:, 0] + P[:, 1] > 0).astype(int)

    def test_well_formed_points_and_regions(self):
        svg = decision_boundary_svg(self.predict, self.X, self.y, resolution=20)
        root = parse(svg)
        self.assertEqual(len(root.findall(f"{NS}circle")), 40)  # 每样本一个圆点
        self.assertGreater(len(root.findall(f"{NS}rect")), 2)   # 背景区域+边框+图例
        self.assertIn("class 0", svg)
        self.assertIn("class 1", svg)

    def test_run_length_merge_keeps_svg_small(self):
        # 全同类预测: 每行只应有 1 个背景 rect, 而不是 resolution 个
        svg = decision_boundary_svg(lambda P: np.zeros(len(P), dtype=int),
                                    self.X, self.y, resolution=50)
        bg = [r for r in parse(svg).findall(f"{NS}rect")
              if r.get("fill-opacity") == "0.35"]
        self.assertEqual(len(bg), 50)

    def test_unseen_predicted_class_does_not_crash(self):
        parse(decision_boundary_svg(lambda P: np.full(len(P), 7),
                                    self.X, self.y, resolution=10))

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):  # predict 返回长度不对
            decision_boundary_svg(lambda P: np.zeros(3, dtype=int),
                                  self.X, self.y, resolution=10)
        with self.assertRaises(ValueError):  # X 不是 (N,2)
            decision_boundary_svg(self.predict, np.ones((4, 3)), np.zeros(4, dtype=int))
        with self.assertRaises(ValueError):  # NaN 样本
            decision_boundary_svg(self.predict,
                                  np.array([[np.nan, 0.0]]), np.array([0]))
        with self.assertRaises(ValueError):  # resolution 越界
            decision_boundary_svg(self.predict, self.X, self.y, resolution=1)


class TestExtremeFinite(unittest.TestCase):
    def test_extreme_finite_values_do_not_overflow_to_nan(self):
        # 有限极端值作差溢出为 inf, 曾让坐标/刻度静默变 nan、
        # 决策边界把 NaN 网格喂给 predict
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            svg = line_chart_svg([-1e308, 0.0, 1e308])
            ref = line_chart_svg([-1.0, 0.0, 1.0])
            const = line_chart_svg([1.7e308, 1.7e308])
            seen = []

            def predict(P):
                seen.append(P.copy())
                return (P[:, 0] > 0).astype(int)

            boundary = decision_boundary_svg(
                predict, np.array([[-1e308, -1e308], [1e308, 1e308]]),
                np.array([0, 1]), resolution=4)
        for out in (svg, const, boundary):
            parse(out)
            self.assertNotIn("nan", out)
            self.assertNotIn("inf", out)
        # 极端跨度与单位跨度的折线坐标应一致 (相对位置相同)
        pts = lambda s: parse(s).find(f"{NS}polyline").get("points")
        self.assertEqual(pts(svg), pts(ref))
        # 常量极大值仍居中 (绘图区纵向中心 196), 而非贴边
        self.assertEqual(pts(const), "56,196 624,196")
        self.assertTrue(np.all(np.isfinite(seen[0])))


class TestHtmlAndDemo(unittest.TestCase):
    def test_html_page_escapes_title_and_embeds_svg(self):
        page = html_page("<报告>", [line_chart_svg([1.0, 2.0])])
        self.assertIn("&lt;报告&gt;", page)
        self.assertIn("<svg", page)
        with self.assertRaises(ValueError):
            html_page("x", [])

    def test_demo_viz_writes_three_files(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "sub")  # 目录不存在时应自动创建
            paths = demo_viz(fast=True, out=out)
            self.assertEqual([os.path.basename(p) for p in paths],
                             ["training-curve.svg", "decision-boundary.svg", "index.html"])
            for p in paths:
                self.assertGreater(os.path.getsize(p), 500)
            with open(paths[0], encoding="utf-8") as f:
                parse(f.read())
            with open(paths[1], encoding="utf-8") as f:
                parse(f.read())

    def test_cli_viz_out_routing_and_guard(self):
        calls = []
        demos = {"viz": lambda fast=False, out=None: calls.append((fast, out)),
                 "mlp": lambda fast=False: None}
        with mock.patch.object(sys, "argv", ["mini_ai.py", "viz", "--fast", "--out", "o1"]), \
                mock.patch.object(mini_ai, "DEMOS", demos):
            mini_ai.main()
        self.assertEqual(calls, [(True, "o1")])
        with mock.patch.object(sys, "argv", ["mini_ai.py", "mlp", "--out", "o1"]), \
                mock.patch.object(mini_ai, "DEMOS", demos):
            with self.assertRaises(SystemExit):  # --out 只对 viz 有效
                mini_ai.main()


if __name__ == "__main__":
    unittest.main()
