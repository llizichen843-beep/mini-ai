"""CNN：识别带噪声的几何图形。"""
import math

import numpy as np

from .autograd import conv2d, cross_entropy, max_pool2, param
from .nn import Adam, MLP


# ====================================================================
# 4. CNN: 识别带噪声的几何图形
# ====================================================================
SHAPE_NAMES = ["圆环", "方框", "十字", "叉号"]


def make_shapes(n, size=12, noise=0.15, seed=0):
    if n < 1 or size < 1:
        raise ValueError(f"n 与 size 必须是正整数, 实际 n={n!r} size={size!r}")
    if not np.isfinite(noise) or noise < 0:
        raise ValueError(f"noise 必须是非负有限数, 实际 {noise!r}")
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 1, size, size))
    y = rng.integers(0, 4, n)
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(n):
        cy, cx = rng.uniform(size * 0.4, size * 0.6, 2)
        r = rng.uniform(size * 0.25, size * 0.38)
        dy, dx = yy - cy, xx - cx
        if y[i] == 0:
            img = np.abs(np.hypot(dy, dx) - r) < 0.9
        elif y[i] == 1:
            img = np.abs(np.maximum(abs(dy), abs(dx)) - r) < 0.9
        elif y[i] == 2:
            img = ((abs(dy) < 0.7) & (abs(dx) < r)) | ((abs(dx) < 0.7) & (abs(dy) < r))
        else:
            img = ((abs(dy - dx) < 1.0) | (abs(dy + dx) < 1.0)) & (np.maximum(abs(dy), abs(dx)) < r)
        X[i, 0] = img + noise * rng.standard_normal((size, size))
    return X, y


class CNN:
    """Conv(1→8) → ReLU → Pool → Conv(8→16) → ReLU → Pool → MLP(→32→4)

    输入必须是 (N,1,size,size); size 默认 12, 两次池化后边长为 size//4.
    """

    def __init__(self, seed=0, size=12):
        if size < 4:
            raise ValueError(f"CNN size 至少为 4 (两次池化), 实际 {size!r}")
        self.size = size
        rng = np.random.default_rng(seed)
        self.c1 = (param(rng.normal(0, math.sqrt(2 / 9), (8, 1, 3, 3))), param(np.zeros(8)))
        self.c2 = (param(rng.normal(0, math.sqrt(2 / 72), (16, 8, 3, 3))), param(np.zeros(16)))
        side = size // 4
        self.head = MLP([16 * side * side, 32, 4], seed=seed)
        self.params = [*self.c1, *self.c2, *self.head.params]

    def __call__(self, x):
        shape = x.data.shape if hasattr(x, "data") else np.shape(x)
        if len(shape) != 4 or shape[1:] != (1, self.size, self.size):
            raise ValueError(
                f"CNN 期望输入 (N,1,{self.size},{self.size}), 实际 {shape}")
        h = max_pool2(conv2d(x, *self.c1).relu())
        h = max_pool2(conv2d(h, *self.c2).relu())
        return self.head(h.reshape(h.data.shape[0], -1))

    def predict(self, X):
        return self(X).data.argmax(axis=1)


def demo_cnn(fast=False):
    print("=== CNN 卷积神经网络: 识别带噪声的图形 ===")
    Xtr, ytr = make_shapes(800, seed=0)
    Xte, yte = make_shapes(200, seed=1)
    print("训练样本长这样 (噪声已被阈值化显示):")
    rows = []
    for c in range(4):
        img = Xtr[np.where(ytr == c)[0][0], 0]
        rows.append(["".join("█" if v > 0.5 else "·" for v in line) for line in img])
    print("   ".join(f"{n:<12s}" for n in SHAPE_NAMES))
    for r in range(12):
        print("   ".join(rows[c][r] for c in range(4)))

    model, rng = CNN(), np.random.default_rng(0)
    opt = Adam(model.params, lr=3e-3)
    print(f"\n参数量: {sum(p.data.size for p in model.params):,}")
    for epoch in range(1, (6 if fast else 12) + 1):
        perm, tot = rng.permutation(len(Xtr)), 0.0
        for s in range(0, len(Xtr), 64):
            idx = perm[s:s + 64]
            opt.zero_grad()
            loss = cross_entropy(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            tot += float(loss.data) * len(idx)
        acc = (model.predict(Xte) == yte).mean()
        print(f"epoch {epoch:2d}  train loss {tot / len(Xtr):.4f}  test acc {acc:.1%}")
    pred = model.predict(Xte)
    print("各类别测试准确率:",
          "  ".join(f"{n} {(pred[yte == c] == c).mean():.0%}" for c, n in enumerate(SHAPE_NAMES)))
