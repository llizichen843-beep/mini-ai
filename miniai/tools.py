"""数据生成、K-Means 聚类与终端可视化工具。"""
import numpy as np


# ====================================================================
# 工具: 数据 / 聚类 / 终端可视化
# ====================================================================
def make_spirals(n=100, k=3, noise=0.2, seed=0):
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
        C.append(X[rng.choice(len(X), p=d / d.sum())])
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
    best = None
    for s in range(n_init):
        lab, C = _kmeans_once(X, k, iters, seed + s)
        inertia = ((X - C[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, lab, C)
    return best[1], best[2]


def ascii_map(predict, X, y, w=60, h=24):
    sym = "·o+x*#"
    lo, hi = X.min(0) - 0.1, X.max(0) + 0.1
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], w), np.linspace(hi[1], lo[1], h))
    pred = predict(np.c_[gx.ravel(), gy.ravel()]).reshape(h, w)
    canvas = [[sym[v % len(sym)] for v in row] for row in pred]
    for (px, py), c in zip(X, y):
        i = int((hi[1] - py) / (hi[1] - lo[1]) * (h - 1))
        j = int((px - lo[0]) / (hi[0] - lo[0]) * (w - 1))
        canvas[i][j] = str(c)
    return "\n".join("".join(r) for r in canvas)


def sparkline(vals):
    bars = "▁▂▃▄▅▆▇█"
    lo, hi = min(vals), max(vals)
    return "".join(bars[int((v - lo) / (hi - lo + 1e-12) * 7)] for v in vals)
