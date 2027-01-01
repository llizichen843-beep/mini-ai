"""数据生成、K-Means 聚类与终端可视化工具。"""
import numpy as np


# ====================================================================
# 工具: 数据 / 聚类 / 终端可视化
# ====================================================================
def make_spirals(n=100, k=3, noise=0.2, seed=0):
    if n < 1 or k < 1:
        raise ValueError(f"n 与 k 必须是正整数, 实际 n={n!r} k={k!r}")
    if not np.isfinite(noise) or noise < 0:
        raise ValueError(f"noise 必须是非负有限数, 实际 {noise!r}")
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(k):
        r = np.linspace(0.05, 1, n)
        t = np.linspace(c * 4, (c + 1) * 4, n) + rng.normal(0, noise, n)
        X.append(np.c_[r * np.sin(t), r * np.cos(t)])
        y += [c] * n
    return np.vstack(X), np.array(y)


def _kmeans_once(X, k, iters, seed):
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    for _ in range(k - 1):  # k-means++ 初始化
        d = np.min([((X - c) ** 2).sum(1) for c in C], axis=0)
        # 所有点都与已有中心重合时 d 全为 0: 均匀选点, 避免 p 出现 NaN
        p = d / d.sum() if d.sum() > 0 else None
        C.append(X[rng.choice(len(X), p=p)])
    C = np.array(C)
    for _ in range(iters):
        lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return lab, C


def kmeans(X, k, n_init=10, iters=50, seed=0):
    """多次随机初始化, 取总误差(inertia)最小的结果."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError(f"X 必须是非空二维数组, 实际形状 {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("X 不能包含 NaN 或无穷大")
    if not 1 <= k <= len(X):
        raise ValueError(f"k 必须在 [1, {len(X)}] 内, 实际 {k!r}")
    if n_init < 1 or iters < 1:
        raise ValueError(f"n_init 与 iters 必须是正整数, 实际 {n_init!r}/{iters!r}")
    # 有限极端值直接平方会溢出 (如 1e200 的平方为 inf, k-means++
    # 的概率随之变 NaN 报错) 或下溢为 0 (如 1e-200, 距离全为 0
    # 标签全挤到一类). 聚类结果对整体缩放不变, 先按最大绝对值
    # 缩放到单位量级再算距离/inertia, 中心最后乘回; 常规量级
    # 不缩放, 结果逐位不变.
    scale = float(np.abs(X).max()) if X.size else 0.0
    if scale > 1e140 or 0.0 < scale < 1e-140:
        Xs = X / scale
    else:
        scale, Xs = 1.0, X
    best = None
    for s in range(n_init):
        lab, C = _kmeans_once(Xs, k, iters, seed + s)
        inertia = ((Xs - C[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, lab, C)
    return best[1], best[2] * scale


def ascii_map(predict, X, y, w=60, h=24):
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
    if X.ndim != 2 or X.shape[1] != 2 or len(X) == 0 or len(y) != len(X):
        raise ValueError(f"X 必须是 (N,2) 且与 y 等长非空, 实际 {X.shape} 与 {y.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("X 不能包含 NaN 或无穷大")
    if (
        isinstance(w, bool) or isinstance(h, bool)
        or not isinstance(w, (int, np.integer))
        or not isinstance(h, (int, np.integer))
        or w < 1 or h < 1
    ):
        raise ValueError(f"w 与 h 必须是正整数, 实际 {w!r}/{h!r}")
    sym = "·o+x*#"
    lo, hi = X.min(0) - 0.1, X.max(0) + 0.1
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], w), np.linspace(hi[1], lo[1], h))
    pred = predict(np.c_[gx.ravel(), gy.ravel()]).reshape(h, w)
    canvas = [[sym[v % len(sym)] for v in row] for row in pred]
    for (px, py), c in zip(X, y):
        i = int((hi[1] - py) / (hi[1] - lo[1]) * (h - 1))
        j = int((px - lo[0]) / (hi[0] - lo[0]) * (w - 1))
        # 多位数/浮点标签 (如 10、1.5、2.0) 会撑破画布宽度:
        # 只用单个字符表示样本点, 整数值浮点标签显示其整数位
        try:
            ci = int(c)
            exact = ci == c
        except (TypeError, ValueError, OverflowError):
            ci, exact = 0, False
        canvas[i][j] = str(ci) if exact and 0 <= ci <= 9 else sym[ci % len(sym)]
    return "\n".join("".join(r) for r in canvas)


def sparkline(vals):
    try:
        vals = [float(v) for v in vals]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"sparkline 只能处理有限数, 实际 {vals!r}") from exc
    if not vals:
        return ""
    if not np.all(np.isfinite(vals)):
        raise ValueError("sparkline 不能处理 NaN 或无穷大")
    bars = "▁▂▃▄▅▆▇█"
    # 极端有限值直接作差会溢出: hi-lo 如 1e308-(-1e308) 为 inf,
    # 比例随之变 NaN 报错. 先按最大绝对值缩放, 比例不变.
    scale = max(abs(v) for v in vals)
    if scale > 1e150:
        vals = [v / scale for v in vals]
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return bars[0] * len(vals)
    # 用 round 而非 int 截断, 否则最大值永远差一点到不了最高的 █
    return "".join(bars[round((v - lo) / (hi - lo) * 7)] for v in vals)
