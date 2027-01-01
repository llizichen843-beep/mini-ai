"""零依赖可视化：把训练曲线与决策边界渲染成 SVG / HTML 字符串。

只用标准库（html.escape）+ NumPy，不引入 matplotlib 等新依赖；
生成的 SVG 可直接用浏览器打开，也可嵌入任意网页。所有公开函数
都返回字符串、只做纯计算，写文件由调用方（或 demo_viz）负责，
方便测试与复用。
"""
import html
import os

import numpy as np

# 类别/曲线配色（色盲友好的定性色板，超出时循环使用）
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756",
           "#72B7B2", "#EECA3B", "#B279A2", "#FF9DA6"]


def _check_size(width, height):
    for name, v in (("width", width), ("height", height)):
        if not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v < 80:
            raise ValueError(f"{name} 必须是 >= 80 的整数, 实际 {v!r}")
    return int(width), int(height)


def _fmt(v):
    """坐标/刻度格式化：去掉无意义的尾随零，避免 SVG 里全是长小数。"""
    return f"{v:.4g}"


_FMAX = float(np.finfo(np.float64).max)


def _axis_range(lo, hi, pad_frac=0.05):
    lo, hi = float(lo), float(hi)
    if lo == hi:  # 常量序列：人为撑开区间，否则除零/贴边
        pad = abs(lo) * 0.1 or 1.0
    else:
        span = hi - lo
        # 有限极端值作差会溢出 (如 1e308-(-1e308)=inf): 分开乘再减,
        # pad 本身仍有限; 常规量级走原式, 结果逐位不变
        pad = span * pad_frac if np.isfinite(span) else hi * pad_frac - lo * pad_frac
    # 端点加 pad 也可能越过 float 上限 (如常量 1.7e308): 钳到上限,
    # 常量时另一端镜像收回, 让该值仍居中而不是贴边/变 inf
    a = lo - pad if pad <= lo + _FMAX else -_FMAX
    b = hi + pad if pad <= _FMAX - hi else _FMAX
    if lo == hi and b == _FMAX and hi + pad > _FMAX:
        a = lo - (_FMAX - lo)
    elif lo == hi and a == -_FMAX and lo - pad < -_FMAX:
        b = lo + (lo + _FMAX)
    return a, b


def _frac(v, rng):
    """v 在区间 rng 中的相对位置; 区间宽溢出为 inf 时先缩放再算。"""
    lo, hi = rng
    span = hi - lo
    if np.isfinite(span):
        return (v - lo) / span
    s = max(abs(lo), abs(hi))
    return (v / s - lo / s) / (hi / s - lo / s)


def _at(rng, f):
    """区间 rng 中相对位置 f 处的刻度值; 宽溢出时用凸组合避免 inf。"""
    lo, hi = rng
    span = hi - lo
    return lo + f * span if np.isfinite(span) else lo * (1 - f) + hi * f


def _linspace(rng, n):
    """np.linspace(rng[0], rng[1], n); 宽溢出时缩放生成再乘回,
    否则步长为 inf、网格全是 NaN/inf 喂给 predict。"""
    lo, hi = rng
    if np.isfinite(hi - lo):
        return np.linspace(lo, hi, n)
    s = max(abs(lo), abs(hi))
    return np.linspace(lo / s, hi / s, n) * s


def _frame(width, height, title, xlabel, ylabel):
    """返回 (svg 头部+标题+坐标轴骨架, 绘图区 (x0, y0, x1, y1))。"""
    x0, y0, x1, y1 = 56, 36, width - 16, height - 44
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
    ]
    if title:
        parts.append(f'<text x="{width / 2}" y="20" text-anchor="middle" '
                     f'font-size="15" font-weight="bold">{html.escape(str(title))}</text>')
    if xlabel:
        parts.append(f'<text x="{(x0 + x1) / 2}" y="{height - 8}" text-anchor="middle">'
                     f'{html.escape(str(xlabel))}</text>')
    if ylabel:
        parts.append(f'<text x="14" y="{(y0 + y1) / 2}" text-anchor="middle" '
                     f'transform="rotate(-90 14 {(y0 + y1) / 2})">'
                     f'{html.escape(str(ylabel))}</text>')
    return parts, (x0, y0, x1, y1)


def _ticks(parts, box, xr, yr, n=5):
    """画网格线与刻度标签。xr/yr 为数据范围 (lo, hi)。"""
    x0, y0, x1, y1 = box
    for i in range(n):
        fx, fy = i / (n - 1), i / (n - 1)
        px, py = x0 + fx * (x1 - x0), y1 - fy * (y1 - y0)
        parts.append(f'<line x1="{_fmt(px)}" y1="{y0}" x2="{_fmt(px)}" y2="{y1}" '
                     f'stroke="#e5e5e5"/>')
        parts.append(f'<line x1="{x0}" y1="{_fmt(py)}" x2="{x1}" y2="{_fmt(py)}" '
                     f'stroke="#e5e5e5"/>')
        parts.append(f'<text x="{_fmt(px)}" y="{y1 + 16}" text-anchor="middle">'
                     f'{_fmt(_at(xr, fx))}</text>')
        parts.append(f'<text x="{x0 - 6}" y="{_fmt(py + 4)}" text-anchor="end">'
                     f'{_fmt(_at(yr, fy))}</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" '
                 f'fill="none" stroke="#999"/>')


def line_chart_svg(series, title="", xlabel="", ylabel="", width=640, height=400):
    """把一条或多条训练曲线画成 SVG 字符串。

    series: dict {名称: 数值序列}，或单个序列（自动命名为 "value"）。
    横轴为下标（epoch/step 从 0 起）；各序列长度可不同。
    单点序列画成圆点，常量序列自动撑开纵轴。空序列/NaN/无穷大报错。
    """
    width, height = _check_size(width, height)
    if not isinstance(series, dict):
        series = {"value": series}
    if not series:
        raise ValueError("series 不能为空")
    data = {}
    for name, vals in series.items():
        arr = np.asarray(list(vals), dtype=np.float64)
        if arr.ndim != 1 or len(arr) == 0:
            raise ValueError(f"序列 {name!r} 必须是非空一维序列")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"序列 {name!r} 不能包含 NaN 或无穷大")
        data[str(name)] = arr
    xmax = max(len(a) for a in data.values()) - 1
    xr = (0.0, float(xmax)) if xmax > 0 else (-0.5, 0.5)
    yr = _axis_range(min(a.min() for a in data.values()),
                     max(a.max() for a in data.values()))
    parts, box = _frame(width, height, title, xlabel, ylabel)
    _ticks(parts, box, xr, yr)
    x0, y0, x1, y1 = box

    def px(i):
        return x0 + (i - xr[0]) / (xr[1] - xr[0]) * (x1 - x0)

    def py(v):
        return y1 - _frac(v, yr) * (y1 - y0)

    for k, (name, arr) in enumerate(data.items()):
        color = PALETTE[k % len(PALETTE)]
        if len(arr) == 1:
            parts.append(f'<circle cx="{_fmt(px(0))}" cy="{_fmt(py(arr[0]))}" r="4" '
                         f'fill="{color}"><title>{html.escape(name)}</title></circle>')
        else:
            pts = " ".join(f"{_fmt(px(i))},{_fmt(py(v))}" for i, v in enumerate(arr))
            parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                         f'stroke-width="2"><title>{html.escape(name)}</title></polyline>')
        ly = y0 + 14 + k * 18  # 图例放绘图区左上角
        parts.append(f'<line x1="{x0 + 8}" y1="{ly - 4}" x2="{x0 + 28}" y2="{ly - 4}" '
                     f'stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{x0 + 34}" y="{ly}">{html.escape(name)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def decision_boundary_svg(predict, X, y, title="", resolution=60,
                          width=560, height=480):
    """把二维分类器的决策区域 + 样本点画成 SVG 字符串。

    predict: 接受 (N,2) 数组、返回 (N,) 类别标签的可调用对象
    （如 MLP.predict）；X/y 为样本与真实标签。背景按预测类别着色
    （同行相邻同类格子合并成一个 rect，控制文件大小），样本点
    按真实标签着色、白边描边。类别多于色板时颜色循环。
    """
    width, height = _check_size(width, height)
    if (not isinstance(resolution, (int, np.integer))
            or isinstance(resolution, bool) or not 2 <= resolution <= 400):
        raise ValueError(f"resolution 必须是 [2, 400] 的整数, 实际 {resolution!r}")
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
    if X.ndim != 2 or X.shape[1] != 2 or len(X) == 0 or len(y) != len(X):
        raise ValueError(f"X 必须是 (N,2) 且与 y 等长非空, 实际 {X.shape} 与 {y.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("X 不能包含 NaN 或无穷大")
    classes = sorted(set(y.tolist()))
    color_of = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(classes)}
    lo, hi = X.min(0), X.max(0)
    xr = _axis_range(lo[0], hi[0], 0.08)
    yr = _axis_range(lo[1], hi[1], 0.08)
    gx = _linspace(xr, resolution)
    gy = _linspace((yr[1], yr[0]), resolution)  # 第一行是 y 最大处
    grid = np.c_[np.tile(gx, resolution), np.repeat(gy, resolution)]
    pred = np.asarray(predict(grid)).ravel()
    if len(pred) != len(grid):
        raise ValueError(f"predict 应返回 {len(grid)} 个标签, 实际 {len(pred)}")
    # predict 可能预测出训练标签里没有的类别：补进配色表而不是崩溃
    for c in sorted(set(pred.tolist()) - set(classes)):
        color_of[c] = PALETTE[len(color_of) % len(PALETTE)]

    parts, box = _frame(width, height, title, "x", "y")
    x0, y0, x1, y1 = box
    cw, ch = (x1 - x0) / resolution, (y1 - y0) / resolution
    pred = pred.reshape(resolution, resolution)
    for r in range(resolution):  # 行内游程合并：相邻同类格子只画一个 rect
        c = 0
        while c < resolution:
            c2 = c
            while c2 + 1 < resolution and pred[r, c2 + 1] == pred[r, c]:
                c2 += 1
            parts.append(
                f'<rect x="{_fmt(x0 + c * cw)}" y="{_fmt(y0 + r * ch)}" '
                f'width="{_fmt((c2 - c + 1) * cw + 0.5)}" height="{_fmt(ch + 0.5)}" '
                f'fill="{color_of[pred[r, c]]}" fill-opacity="0.35"/>')
            c = c2 + 1
    _ticks(parts, box, xr, yr)
    for (px_, py_), c in zip(X, y):
        cx = x0 + _frac(px_, xr) * (x1 - x0)
        cy = y1 - _frac(py_, yr) * (y1 - y0)
        parts.append(f'<circle cx="{_fmt(cx)}" cy="{_fmt(cy)}" r="3" '
                     f'fill="{color_of[c]}" stroke="white" stroke-width="0.8">'
                     f'<title>class {html.escape(str(c))}</title></circle>')
    for k, c in enumerate(classes):
        ly = y0 + 14 + k * 18
        parts.append(f'<rect x="{x0 + 8}" y="{ly - 9}" width="12" height="12" '
                     f'fill="{color_of[c]}"/>')
        parts.append(f'<text x="{x0 + 26}" y="{ly}">class {html.escape(str(c))}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def html_page(title, svgs):
    """把若干 SVG 拼成一个可直接打开的独立 HTML 页面字符串。"""
    svgs = list(svgs)
    if not svgs:
        raise ValueError("svgs 不能为空")
    body = "\n".join(f"<figure>{s}</figure>" for s in svgs)
    return ("<!DOCTYPE html>\n<html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
            f"<title>{html.escape(str(title))}</title>"
            "<style>body{font-family:sans-serif;margin:2em}"
            "figure{margin:0 0 2em}</style></head><body>"
            f"<h1>{html.escape(str(title))}</h1>\n{body}\n</body></html>\n")


def demo_viz(fast=False, out="viz-out"):
    """训练螺旋线 MLP，把 loss/acc 曲线与决策边界写成 SVG + HTML 报告。

    返回写出的文件路径列表。out 目录不存在时自动创建。
    """
    from .autograd import cross_entropy
    from .nn import Adam, MLP
    from .tools import make_spirals

    print("=== 可视化: 训练曲线 + 决策边界 (SVG/HTML, 零依赖) ===")
    X, y = make_spirals()
    model = MLP([2, 64, 64, 3])
    opt = Adam(model.params, lr=0.02)
    losses, accs = [], []
    for _ in range(120 if fast else 300):
        opt.zero_grad()
        loss = cross_entropy(model(X), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.data))
        accs.append(float((model.predict(X) == y).mean()))
    print(f"训练 {len(losses)} epoch: loss {losses[0]:.4f} -> {losses[-1]:.4f}, "
          f"acc {accs[-1]:.1%}")
    curve = line_chart_svg({"loss": losses, "accuracy": accs},
                           title="MLP 螺旋线训练曲线", xlabel="epoch", ylabel="value")
    boundary = decision_boundary_svg(model.predict, X, y,
                                     title="决策边界 (背景=预测区域, 圆点=样本)")
    os.makedirs(out, exist_ok=True)
    files = {"training-curve.svg": curve, "decision-boundary.svg": boundary,
             "index.html": html_page("mini-ai 可视化报告", [curve, boundary])}
    paths = []
    for name, content in files.items():
        path = os.path.join(out, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        paths.append(path)
        print(f"已写出 {path} ({len(content.encode('utf-8'))} 字节)")
    return paths
