"""优化器与基础层：Adam、MLP、Dense、LayerNorm。"""
import math

import numpy as np

from .autograd import Tensor, param


# ====================================================================
# 优化器 / 基础层
# ====================================================================
def _positive_int(value, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} 必须是正整数, 实际 {value!r}")
    return int(value)


class Adam:
    def __init__(self, params, lr=0.02, b1=0.9, b2=0.999, eps=1e-8):
        if not np.isfinite(lr) or lr < 0:
            raise ValueError(f"lr 必须是非负有限数, 实际 {lr!r}")
        if not (0 <= b1 < 1) or not (0 <= b2 < 1):
            raise ValueError(f"b1/b2 必须在 [0, 1) 内, 实际 b1={b1!r} b2={b2!r}")
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError(f"eps 必须是正有限数, 实际 {eps!r}")
        params = list(params)  # 生成器也要能用: 先物化, 否则 step 时已被消费完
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
    if not np.isfinite(max_norm) or max_norm < 0:
        raise ValueError(f"max_norm 必须是非负有限数, 实际 {max_norm!r}")
    params = list(params)
    gs = [p.grad for p in params if p.grad is not None]
    norm = math.sqrt(sum(float((g * g).sum()) for g in gs))
    if norm > max_norm:
        for p in params:
            if p.grad is not None:
                p.grad = p.grad * (max_norm / norm)
    return norm


class MLP:
    def __init__(self, sizes, seed=0):
        sizes = [_positive_int(s, "MLP 每层宽度") for s in sizes]
        if len(sizes) < 2:
            raise ValueError(f"MLP sizes 至少需要输入/输出两层, 实际 {sizes}")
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
        i, o = _positive_int(i, "Dense 输入维度"), _positive_int(o, "Dense 输出维度")
        self.w = param(rng.normal(0, i ** -0.5, (i, o)))
        self.b = param(np.zeros(o))
        self.params = [self.w, self.b]

    def __call__(self, x):
        return x @ self.w + self.b


class LayerNorm:
    def __init__(self, d):
        self.d = _positive_int(d, "LayerNorm 维度")
        self.g, self.b = param(np.ones(self.d)), param(np.zeros(self.d))
        self.params = [self.g, self.b]

    def __call__(self, x):
        if x.data.shape[-1:] != (self.d,):
            raise ValueError(f"LayerNorm 期望最后一维为 {self.d}, 实际形状 {x.data.shape}")
        xc = x - x.mean(axis=-1, keepdims=True)
        var = (xc * xc).mean(axis=-1, keepdims=True)
        return xc * ((var + 1e-5) ** -0.5) * self.g + self.b
