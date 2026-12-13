"""优化器与基础层：Adam、MLP、Dense、LayerNorm。"""
import math

import numpy as np

from .autograd import Tensor, param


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
