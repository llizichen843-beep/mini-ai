#!/usr/bin/env python3
"""mini_ai.py - 纯 NumPy 从零实现的 AI 工具箱 (单文件)

包含:
  1. 自动微分引擎: 反向传播, 广播, 批量矩阵乘法, 卷积, softmax, 索引...
  2. MLP 神经网络 + Adam: 学会分类三条螺旋线
  3. K-Means 聚类 (k-means++ 多次初始化)
  4. CNN 卷积神经网络: 识别 圆 / 方 / 十字 / 叉 四种带噪声的图形
  5. mini-GPT: 字符级 Transformer, 训练后自己写文章
  6. 强化学习: 从零写 CartPole 物理仿真, 策略梯度让 AI 学会平衡倒立摆
  7. 梯度检验 (selftest), 证明反向传播是对的

用法:
  python mini_ai.py              # 依次运行全部演示
  python mini_ai.py cnn rl       # 只运行指定演示 (mlp / kmeans / cnn / rl / gpt)
  python mini_ai.py selftest     # 梯度检验
  python mini_ai.py --fast       # 快速模式 (训练量减半)
  python mini_ai.py gpt --text my.txt --prompt "你好"   # 用自己的文本训练 GPT

依赖: pip install numpy   (需要 numpy >= 1.20)
"""
import argparse
import math
import time

import numpy as np


# ====================================================================
# 1. 自动微分引擎
# ====================================================================
def _unbroadcast(g, shape):
    """把广播后的梯度还原成原始形状."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


class Tensor:
    __array_ufunc__ = None  # 让 NumPy 把运算交给 Tensor

    def __init__(self, data, parents=(), backward=None, requires_grad=False):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None
        self.parents = parents
        self._bw = backward
        self.requires_grad = requires_grad

    def _acc(self, g):
        self.grad = g if self.grad is None else self.grad + g

    # ---- 四则运算 ----
    def __add__(self, o):
        o = o if isinstance(o, Tensor) else Tensor(o)

        def bw(g):
            self._acc(_unbroadcast(g, self.data.shape))
            o._acc(_unbroadcast(g, o.data.shape))
        return Tensor(self.data + o.data, (self, o), bw)

    __radd__ = __add__

    def __mul__(self, o):
        o = o if isinstance(o, Tensor) else Tensor(o)

        def bw(g):
            self._acc(_unbroadcast(g * o.data, self.data.shape))
            o._acc(_unbroadcast(g * self.data, o.data.shape))
        return Tensor(self.data * o.data, (self, o), bw)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, o):
        return self + (-o if isinstance(o, Tensor) else -o)

    def __rsub__(self, o):
        return (-self) + o

    def __pow__(self, p):
        return Tensor(self.data ** p, (self,),
                      lambda g: self._acc(g * p * self.data ** (p - 1)))

    def __matmul__(self, o):  # 支持 (B,T,C) @ (C,O) 这类批量形状
        def bw(g):
            self._acc(_unbroadcast(g @ np.swapaxes(o.data, -1, -2), self.data.shape))
            o._acc(_unbroadcast(np.swapaxes(self.data, -1, -2) @ g, o.data.shape))
        return Tensor(self.data @ o.data, (self, o), bw)

    # ---- 非线性 ----
    def relu(self):
        m = self.data > 0
        return Tensor(self.data * m, (self,), lambda g: self._acc(g * m))

    def tanh(self):
        t = np.tanh(self.data)
        return Tensor(t, (self,), lambda g: self._acc(g * (1 - t * t)))

    def softmax(self, axis=-1):
        e = np.exp(self.data - self.data.max(axis=axis, keepdims=True))
        s = e / e.sum(axis=axis, keepdims=True)

        def bw(g):
            self._acc(s * (g - (g * s).sum(axis=axis, keepdims=True)))
        return Tensor(s, (self,), bw)

    # ---- 归约 / 形状 ----
    def sum(self, axis=None, keepdims=False):
        def bw(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._acc(np.broadcast_to(g, self.data.shape))
        return Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), bw)

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis, keepdims) * (1.0 / n)

    def max(self, axis):
        """沿 axis (可为元组) 取最大值, 梯度回传给最大值位置."""
        m = self.data.max(axis=axis, keepdims=True)
        mask = (self.data == m)
        mask = mask / mask.sum(axis=axis, keepdims=True)
        return Tensor(np.squeeze(m, axis=axis), (self,),
                      lambda g: self._acc(np.expand_dims(g, axis) * mask))

    def reshape(self, *shape):
        old = self.data.shape
        return Tensor(self.data.reshape(shape), (self,), lambda g: self._acc(g.reshape(old)))

    def transpose(self, *axes):
        axes = axes or tuple(range(self.data.ndim))[::-1]
        inv = tuple(np.argsort(axes))
        return Tensor(self.data.transpose(axes), (self,), lambda g: self._acc(g.transpose(inv)))

    def __getitem__(self, idx):
        fancy = isinstance(idx, np.ndarray) or (
            isinstance(idx, tuple) and any(isinstance(i, np.ndarray) for i in idx))

        def bw(g):
            full = np.zeros_like(self.data)
            if fancy:
                np.add.at(full, idx, g)   # 重复索引时梯度要累加 (Embedding 需要)
            else:
                full[idx] = g
            self._acc(full)
        return Tensor(self.data[idx], (self,), bw)

    def masked_fill(self, mask, value):
        return Tensor(np.where(mask, value, self.data), (self,),
                      lambda g: self._acc(np.where(mask, 0.0, g)))

    # ---- 反向传播 (迭代式拓扑排序, 不怕计算图太深) ----
    def backward(self):
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            n, done = stack.pop()
            if done:
                order.append(n)
                continue
            if id(n) in seen:
                continue
            seen.add(id(n))
            stack.append((n, True))
            stack.extend((p, False) for p in n.parents if id(p) not in seen)
        self.grad = np.ones_like(self.data)
        for n in reversed(order):
            if n._bw is not None and n.grad is not None:
                n._bw(n.grad)


def param(x):
    return Tensor(x, requires_grad=True)


def gelu(x):
    return x * 0.5 * (((x + (x ** 3) * 0.044715) * 0.7978845608028654).tanh() + 1.0)


def cross_entropy(logits, y, weights=None):
    """融合 softmax + 交叉熵, 数值稳定. logits: (N, C), y: (N,) 整数标签.
    weights: 可选的逐样本权重 (强化学习里就是 advantage)."""
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    n = len(y)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    loss = -(logp[np.arange(n), y] * w).mean()

    def bw(g):
        p = np.exp(logp)
        p[np.arange(n), y] -= 1
        logits._acc(g * p * w[:, None] / n)
    return Tensor(loss, (logits,), bw)


def conv2d(x, w, b, pad=1):
    """二维卷积 (stride=1). x:(N,C,H,W)  w:(F,C,K,K)  b:(F,). 用 im2col 实现."""
    x = x if isinstance(x, Tensor) else Tensor(x)
    N, C, H, W = x.data.shape
    F, _, K, _ = w.data.shape
    xp = np.pad(x.data, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (K, K), axis=(2, 3))  # (N,C,OH,OW,K,K)
    OH, OW = win.shape[2], win.shape[3]
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(N * OH * OW, C * K * K)
    wm = w.data.reshape(F, -1)
    out = (cols @ wm.T).reshape(N, OH, OW, F).transpose(0, 3, 1, 2) + b.data.reshape(1, F, 1, 1)

    def bw(g):
        gm = g.transpose(0, 2, 3, 1).reshape(-1, F)
        w._acc((gm.T @ cols).reshape(w.data.shape))
        b._acc(g.sum(axis=(0, 2, 3)))
        dcols = (gm @ wm).reshape(N, OH, OW, C, K, K)
        dxp = np.zeros_like(xp)
        for i in range(K):
            for j in range(K):
                dxp[:, :, i:i + OH, j:j + OW] += dcols[..., i, j].transpose(0, 3, 1, 2)
        x._acc(dxp[:, :, pad:pad + H, pad:pad + W])
    return Tensor(out, (x, w, b), bw)


def max_pool2(x):
    N, C, H, W = x.data.shape
    return x.reshape(N, C, H // 2, 2, W // 2, 2).max(axis=(3, 5))


# ====================================================================
# 优化器 / 基础层
# ====================================================================
class Adam:
    def __init__(self, params, lr=0.02, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]

    def step(self):
        self.t += 1
        for i, p in enumerate(self.p):
            g = p.grad
            if g is None:
                continue
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p.data -= self.lr * mh / (np.sqrt(vh) + self.eps)

    def zero_grad(self):
        for p in self.p:
            p.grad = None


def clip_grad(params, max_norm):
    gs = [p.grad for p in params if p.grad is not None]
    norm = math.sqrt(sum(float((g * g).sum()) for g in gs))
    if norm > max_norm:
        for p in params:
            if p.grad is not None:
                p.grad = p.grad * (max_norm / norm)
    return norm


class MLP:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.params = []
        for i, o in zip(sizes[:-1], sizes[1:]):
            self.params.append(param(rng.normal(0, np.sqrt(2 / i), (i, o))))
            self.params.append(param(np.zeros((1, o))))

    def __call__(self, x):
        h = x if isinstance(x, Tensor) else Tensor(x)
        n = len(self.params) // 2
        for k in range(n):
            h = h @ self.params[2 * k] + self.params[2 * k + 1]
            if k < n - 1:
                h = h.tanh()
        return h

    def predict(self, X):
        return self(X).data.argmax(axis=1)


class Dense:
    def __init__(self, i, o, rng):
        self.w = param(rng.normal(0, i ** -0.5, (i, o)))
        self.b = param(np.zeros(o))
        self.params = [self.w, self.b]

    def __call__(self, x):
        return x @ self.w + self.b


class LayerNorm:
    def __init__(self, d):
        self.g, self.b = param(np.ones(d)), param(np.zeros(d))
        self.params = [self.g, self.b]

    def __call__(self, x):
        xc = x - x.mean(axis=-1, keepdims=True)
        var = (xc * xc).mean(axis=-1, keepdims=True)
        return xc * ((var + 1e-5) ** -0.5) * self.g + self.b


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


# ====================================================================
# 4. CNN: 识别带噪声的几何图形
# ====================================================================
SHAPE_NAMES = ["圆环", "方框", "十字", "叉号"]


def make_shapes(n, size=12, noise=0.15, seed=0):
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
    """Conv(1→8) → ReLU → Pool → Conv(8→16) → ReLU → Pool → MLP(144→32→4)"""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.c1 = (param(rng.normal(0, math.sqrt(2 / 9), (8, 1, 3, 3))), param(np.zeros(8)))
        self.c2 = (param(rng.normal(0, math.sqrt(2 / 72), (16, 8, 3, 3))), param(np.zeros(16)))
        self.head = MLP([16 * 3 * 3, 32, 4], seed=seed)
        self.params = [*self.c1, *self.c2, *self.head.params]

    def __call__(self, x):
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


# ====================================================================
# 5. mini-GPT: 字符级 Transformer
# ====================================================================
CORPUS = """Artificial intelligence is the science of making machines do things that would require intelligence if done by people. A neural network is a function made of many simple units. Each unit multiplies its inputs by weights, adds a bias, and applies a nonlinear function. By stacking layers of units, a network can approximate very complicated functions.

Learning means adjusting the weights so that the network makes fewer mistakes. We measure the mistakes with a loss function, and we use backpropagation to compute how the loss changes when each weight changes. Gradient descent then moves every weight a small step in the direction that lowers the loss. Repeating this many times is called training.

A convolutional network looks at small patches of an image with the same filter, so it can find edges, corners and shapes anywhere in the picture. Pooling layers shrink the image and keep the strongest signals. Deeper layers combine simple patterns into objects.

A transformer reads a sequence of tokens and lets every token look at the tokens that came before it. This mechanism is called attention. Each token asks a question, every other token offers an answer, and the model mixes the answers according to how well they match. Many attention heads work in parallel, and many blocks are stacked on top of each other.

A language model learns to predict the next token. If it reads enough text, it learns spelling, grammar, facts and even a little reasoning. To write a sentence, the model predicts one token, adds it to the text, and predicts again. A low temperature makes the writing careful and repetitive, while a high temperature makes it creative and sometimes strange.

Reinforcement learning is learning by trial and error. An agent takes actions, receives rewards, and slowly learns which actions lead to the best long term result. Clustering finds groups in data without any labels. Good data, careful testing and honest evaluation matter as much as clever algorithms.
"""


class Block:
    """Pre-LN Transformer 块: 多头因果自注意力 + 前馈网络, 带残差."""

    def __init__(self, d, heads, rng):
        self.h = heads
        self.ln1, self.ln2 = LayerNorm(d), LayerNorm(d)
        self.qkv, self.proj = Dense(d, 3 * d, rng), Dense(d, d, rng)
        self.fc1, self.fc2 = Dense(d, 4 * d, rng), Dense(4 * d, d, rng)
        self.params = sum((m.params for m in (self.ln1, self.ln2, self.qkv, self.proj,
                                              self.fc1, self.fc2)), [])

    def __call__(self, x, mask):
        B, T, C = x.data.shape
        H, D = self.h, C // self.h
        qkv = self.qkv(self.ln1(x))
        q, k, v = [qkv[:, :, i * C:(i + 1) * C].reshape(B, T, H, D).transpose(0, 2, 1, 3)
                   for i in range(3)]                                    # (B,H,T,D)
        att = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / math.sqrt(D))       # (B,H,T,T)
        att = att.masked_fill(mask[:T, :T], -1e9).softmax(-1)            # 只能看过去
        y = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
        x = x + self.proj(y)
        return x + self.fc2(gelu(self.fc1(self.ln2(x))))


class GPT:
    def __init__(self, vocab, block=32, d=48, heads=4, layers=2, seed=0):
        rng = np.random.default_rng(seed)
        self.block, self.vocab = block, vocab
        self.wte = param(rng.normal(0, 0.1, (vocab, d)))     # 词嵌入 (输出层共享权重)
        self.wpe = param(rng.normal(0, 0.1, (block, d)))     # 位置嵌入
        self.blocks = [Block(d, heads, rng) for _ in range(layers)]
        self.lnf = LayerNorm(d)
        self.mask = np.triu(np.ones((block, block), dtype=bool), 1)
        self.params = [self.wte, self.wpe, *self.lnf.params] + sum((b.params for b in self.blocks), [])

    def __call__(self, idx):                                  # idx: (B,T) 整数
        B, T = idx.shape
        x = self.wte[idx] + self.wpe[np.arange(T)]
        for blk in self.blocks:
            x = blk(x, self.mask)
        return self.lnf(x) @ self.wte.transpose()             # (B,T,V)

    def generate(self, ids, n, temperature=0.7, seed=0):
        rng, ids = np.random.default_rng(seed), list(ids)
        for _ in range(n):
            logits = self(np.array([ids[-self.block:]])).data[0, -1] / temperature
            p = np.exp(logits - logits.max())
            ids.append(int(rng.choice(len(p), p=p / p.sum())))
        return ids


def demo_gpt(fast=False, text=None, prompt=None):
    print("=== mini-GPT: 字符级 Transformer ===")
    corpus = open(text, encoding="utf-8").read() if text else CORPUS
    T, B = 32, 16
    if len(corpus) < 4 * T:
        raise SystemExit(f"文本太短 ({len(corpus)} 字符), 至少需要 {4 * T} 字符")
    chars = sorted(set(corpus))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in corpus])
    V = len(chars)
    model = GPT(V, block=T, d=64, heads=4, layers=2)
    opt = Adam(model.params, lr=5e-3)
    steps, rng, base_lr, losses = (500 if fast else 1000), np.random.default_rng(0), 5e-3, []
    print(f"语料 {len(corpus)} 字符, 词表 {V}, 参数量 {sum(p.data.size for p in model.params):,}, 训练 {steps} 步")
    t0 = time.time()
    for step in range(1, steps + 1):
        ix = rng.integers(0, len(data) - T - 1, B)
        xb = np.stack([data[i:i + T] for i in ix])
        yb = np.stack([data[i + 1:i + T + 1] for i in ix])
        opt.lr = base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))  # 余弦衰减
        opt.zero_grad()
        loss = cross_entropy(model(xb).reshape(B * T, V), yb.reshape(-1))
        loss.backward()
        clip_grad(model.params, 1.0)
        opt.step()
        losses.append(float(loss.data))
        if step == 1 or step % 100 == 0:
            print(f"step {step:4d}  loss {losses[-1]:.3f}  ({time.time() - t0:.0f}s)")
    print("loss 曲线:", sparkline(losses[::max(1, steps // 50)]))
    prompt = prompt or ("A neural network " if not text else corpus[:17])
    prompt = "".join(c for c in prompt if c in stoi) or corpus[:17]
    out = model.generate([stoi[c] for c in prompt], 300, temperature=0.8)
    print(f"\n--- 模型生成的文字 (提示词: {prompt!r}) ---")
    print("".join(chars[i] for i in out))
    print("\n注: 默认语料只有约 2KB, 模型会记住大部分原文; 用 --text 换成更长的文本, 效果更像'创作'.")


# ====================================================================
# 6. 强化学习: 从零实现 CartPole 物理仿真 + 策略梯度 (REINFORCE)
# ====================================================================
class CartPole:
    """倒立摆: 小车左右推, 让杆子不倒. 动力学与 OpenAI Gym 的 CartPole-v1 一致."""

    def __init__(self, seed=0, max_steps=200):
        self.rng, self.max_steps = np.random.default_rng(seed), max_steps

    def reset(self):
        self.s, self.t = self.rng.uniform(-0.05, 0.05, 4), 0
        return self.s.copy()

    def step(self, action):
        x, xd, th, thd = self.s
        force = 10.0 if action == 1 else -10.0
        c, sn = math.cos(th), math.sin(th)
        temp = (force + 0.05 * thd * thd * sn) / 1.1
        tha = (9.8 * sn - c * temp) / (0.5 * (4.0 / 3.0 - 0.1 * c * c / 1.1))
        xa = temp - 0.05 * tha * c / 1.1
        self.s = np.array([x + 0.02 * xd, xd + 0.02 * xa, th + 0.02 * thd, thd + 0.02 * tha])
        self.t += 1
        done = abs(self.s[0]) > 2.4 or abs(self.s[2]) > 0.2095 or self.t >= self.max_steps
        return self.s.copy(), 1.0, done      # 每坚持一步奖励 +1


def rollout(env, policy, rng, greedy=False):
    s, S, A, R, done = env.reset(), [], [], [], False
    while not done:
        logits = policy(s[None]).data[0]
        if greedy:
            a = int(logits.argmax())
        else:
            p = np.exp(logits - logits.max())
            a = int(rng.choice(2, p=p / p.sum()))
        S.append(s)
        A.append(a)
        s, r, done = env.step(a)
        R.append(r)
    return np.array(S), np.array(A), R


def render_cartpole(s, width=49):
    pos = int(np.clip((s[0] + 2.4) / 4.8, 0, 1) * (width - 1))
    pole = "|" if abs(s[2]) < 0.02 else ("/" if s[2] > 0 else "\\")
    top, bot = [" "] * width, ["─"] * width
    top[pos], bot[pos] = pole, "█"
    return "".join(top) + "\n" + "".join(bot)


def demo_rl(fast=False):
    print("=== 强化学习: 策略梯度 (REINFORCE) 学会平衡倒立摆 ===")
    env, rng = CartPole(seed=0), np.random.default_rng(0)
    policy = MLP([4, 32, 2], seed=0)
    opt = Adam(policy.params, lr=0.01)
    base = np.mean([len(rollout(env, policy, rng)[2]) for _ in range(20)])
    print(f"训练前 (几乎随机的策略): 平均坚持 {base:.0f} 步 (满分 200)")
    hist, good = [], 0
    for it in range(1, (80 if fast else 200) + 1):
        S, A, W, lens = [], [], [], []
        for _ in range(8):                                  # 每轮采集 8 局游戏
            s, a, r = rollout(env, policy, rng)
            G, g = np.zeros(len(r)), 0.0
            for t in reversed(range(len(r))):               # 折扣回报 G_t = r_t + γ·G_{t+1}
                g = r[t] + 0.99 * g
                G[t] = g
            S.append(s)
            A.append(a)
            W.append(G)
            lens.append(len(r))
        S, A, W = np.concatenate(S), np.concatenate(A), np.concatenate(W)
        W = (W - W.mean()) / (W.std() + 1e-8)              # 回报标准化 = 降低方差的基线
        opt.zero_grad()
        cross_entropy(policy(S), A, weights=W).backward()   # 增大"高回报动作"的概率
        opt.step()
        hist.append(float(np.mean(lens)))
        if it == 1 or it % 10 == 0:
            print(f"第 {it:3d} 轮  平均坚持 {hist[-1]:5.1f} 步")
        good = good + 1 if hist[-1] >= 195 else 0
        if good >= 3:
            print(f"第 {it:3d} 轮  平均坚持 {hist[-1]:5.1f} 步  → 已达满分水平, 提前结束")
            break
    print("学习曲线:", sparkline(hist))
    S, _, R = rollout(env, policy, rng, greedy=True)
    score = np.mean([len(rollout(env, policy, rng, greedy=True)[2]) for _ in range(20)])
    print(f"训练后 (贪心策略) 20 局平均坚持 {score:.0f} 步 (满分 200)")
    print("\n某一局的几个画面 (█ 是小车, | / \\ 是杆子):")
    for t in range(0, len(S), max(1, len(S) // 4))[:4]:
        print(f"-- 第 {t} 步 --")
        print(render_cartpole(S[t]))


# ====================================================================
# 演示: MLP / KMeans / 梯度检验
# ====================================================================
def demo_mlp(fast=False):
    print("=== 神经网络学习三条螺旋线 ===")
    X, y = make_spirals()
    model = MLP([2, 64, 64, 3])
    opt = Adam(model.params, lr=0.02)
    for epoch in range(1, 301):
        opt.zero_grad()
        loss = cross_entropy(model(X), y)
        loss.backward()
        opt.step()
        if epoch % 50 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  loss {float(loss.data):.4f}  acc {(model.predict(X) == y).mean():.1%}")
    print("\n决策区域 (数字 = 真实样本点, 符号 = 模型预测区域):")
    print(ascii_map(model.predict, X, y))


def demo_kmeans(fast=False):
    print("=== K-Means 聚类 ===")
    rng = np.random.default_rng(1)
    centers = np.array([[0, 0], [4, 4], [0, 5]])
    P = np.vstack([c + rng.normal(0, 0.7, (80, 2)) for c in centers])
    lab, C = kmeans(P, 3)
    print("聚类中心:\n", np.round(C, 2))
    print("每簇样本数:", np.bincount(lab))


def gradcheck(name, f, *shapes, seed=0):
    rng = np.random.default_rng(seed)
    xs = [param(rng.normal(size=s)) for s in shapes]
    out = f(*xs)
    proj = rng.normal(size=out.data.shape)
    (out * proj).sum().backward()
    worst = 0.0
    for x in xs:
        num = np.zeros_like(x.data)
        for i in np.ndindex(*x.data.shape):
            old = x.data[i]
            x.data[i] = old + 1e-6
            fp = (f(*xs).data * proj).sum()
            x.data[i] = old - 1e-6
            fm = (f(*xs).data * proj).sum()
            x.data[i] = old
            num[i] = (fp - fm) / 2e-6
        worst = max(worst, float(np.abs(x.grad - num).max()))
    print(f"  {'通过' if worst < 1e-5 else '失败'}  {name:<28s} 最大误差 {worst:.1e}")
    return worst < 1e-5


def selftest(fast=False):
    print("=== 梯度检验: 反向传播 vs 数值微分 ===")
    ln = LayerNorm(4)
    idx = np.array([[0, 2], [2, 4]])
    mask = np.triu(np.ones((3, 3), dtype=bool), 1)
    ok = [
        gradcheck("批量矩阵乘法 (B,T,C)@(C,O)", lambda a, b: a @ b, (2, 3, 4), (4, 5)),
        gradcheck("softmax", lambda a: a.softmax(-1), (3, 5)),
        gradcheck("LayerNorm", lambda a: ln(a), (3, 4)),
        gradcheck("花式索引 (Embedding)", lambda a: a[idx], (5, 3)),
        gradcheck("因果注意力掩码+softmax", lambda a: a.masked_fill(mask, -1e9).softmax(-1), (2, 3, 3)),
        gradcheck("卷积 conv2d", lambda x, w, b: conv2d(x, w, b, 1), (2, 2, 5, 5), (3, 2, 3, 3), (3,)),
        gradcheck("最大池化", lambda a: max_pool2(a), (1, 2, 4, 4)),
        gradcheck("GELU", lambda a: gelu(a), (3, 4)),
        gradcheck("reshape+transpose", lambda a: a.reshape(2, 6, 2).transpose(0, 2, 1), (3, 4, 2)),
        gradcheck("交叉熵", lambda a: cross_entropy(a, np.array([1, 0, 3, 2])), (4, 5)),
        gradcheck("带权重交叉熵 (策略梯度)", lambda a: cross_entropy(a, np.array([1, 0, 3, 2]), weights=np.array([0.5, -1.2, 2.0, 0.3])), (4, 5)),
    ]
    print("全部通过" if all(ok) else "有失败项!")


DEMOS = {"mlp": demo_mlp, "kmeans": demo_kmeans, "cnn": demo_cnn, "rl": demo_rl, "gpt": demo_gpt, "selftest": selftest}


def main():
    ap = argparse.ArgumentParser(description="纯 NumPy 实现的 AI 工具箱")
    ap.add_argument("demos", nargs="*", default=["all"],
                    help="mlp kmeans cnn rl gpt selftest all (默认 all)")
    ap.add_argument("--fast", action="store_true", help="快速模式")
    ap.add_argument("--text", help="gpt 演示: 用自己的 UTF-8 文本文件训练 (中英文都行)")
    ap.add_argument("--prompt", help="gpt 演示: 生成时的开头文字")
    args = ap.parse_args()
    names = ["mlp", "kmeans", "cnn", "rl", "gpt"] if "all" in args.demos else args.demos
    for n in names:
        if n not in DEMOS:
            ap.error(f"未知演示 {n!r}, 可选: {', '.join(DEMOS)}, all")
    for n in names:
        t0 = time.time()
        DEMOS[n](args.fast, **({'text': args.text, 'prompt': args.prompt} if n == 'gpt' else {}))
        print(f"[{n} 用时 {time.time() - t0:.1f}s]\n")


if __name__ == "__main__":
    main()
