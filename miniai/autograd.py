"""自动微分引擎：Tensor、反向传播、卷积与池化。"""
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
