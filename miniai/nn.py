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


def _finite_scalar(value, name):
    """超参须为有限标量数: bool/数组/字符串不静默当数字用."""
    if isinstance(value, bool) \
            or not isinstance(value, (int, float, np.integer, np.floating)) \
            or not math.isfinite(float(value)):
        raise ValueError(f"{name} 必须是有限数, 实际 {value!r}")
    return float(value)


def _validate_params(params, owner):
    """物化参数列表并校验: 须为 Tensor 且同一对象不重复出现.

    重复参数在 Adam 里会被更新两遍、在 clip_grad 里会让范数
    重复计数且缩放两遍, 都是静默算错 (checkpoint 保存时本就
    拒绝重复的优化器参数), 在源头直接拒绝.
    """
    params = list(params)  # 生成器也要能用: 先物化, 否则 step 时已被消费完
    seen = set()
    for p in params:
        if not isinstance(p, Tensor):
            raise TypeError(
                f"{owner} 参数必须是 Tensor, 实际 {type(p).__name__}")
        if id(p) in seen:
            raise ValueError(f"{owner} 参数重复: 同一 Tensor 出现多次")
        seen.add(id(p))
    return params


def _check_grads(params, owner):
    """更新/缩放前一次性校验全部梯度, 任一不合规都不动任何参数.

    梯度形状必须与参数完全一致: (3,) 或标量梯度对 (2,3) 参数
    本会被 NumPy 广播静默更新全部元素; 不可广播的形状则会让
    前面的参数先被更新、报错后重试又重复更新. 非有限梯度
    同理拒绝, 不把 NaN/Inf 静默写进参数.
    """
    for p in params:
        g = p.grad
        if g is None:
            continue
        if not isinstance(g, np.ndarray) or g.shape != p.data.shape \
                or g.dtype.kind not in "fiu":
            raise ValueError(
                f"{owner} 梯度形状应为 {p.data.shape} 的数值数组, "
                f"实际 {getattr(g, 'shape', type(g).__name__)}")
        if not np.all(np.isfinite(g)):
            raise ValueError(f"{owner} 梯度含 NaN/Inf, 拒绝更新参数")


class Adam:
    def __init__(self, params, lr=0.02, b1=0.9, b2=0.999, eps=1e-8):
        lr = _finite_scalar(lr, "lr")
        b1 = _finite_scalar(b1, "b1")
        b2 = _finite_scalar(b2, "b2")
        eps = _finite_scalar(eps, "eps")
        if lr < 0:
            raise ValueError(f"lr 必须是非负有限数, 实际 {lr!r}")
        if not (0 <= b1 < 1) or not (0 <= b2 < 1):
            raise ValueError(f"b1/b2 必须在 [0, 1) 内, 实际 b1={b1!r} b2={b2!r}")
        if eps <= 0:
            raise ValueError(f"eps 必须是正有限数, 实际 {eps!r}")
        params = _validate_params(params, "Adam")
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        # 逐参数的梯度单位缩放: 存下的 m 是真 m / scale、v 是
        # 真 v / scale**2 (见 step). 常规量级恒为 1, 行为逐位不变.
        self.scale = [1.0] * len(params)

    def step(self):
        # 先校验全部梯度与 m/v 状态再动任何参数/t: 任一不合规
        # 时整体保持原样, 不留半更新状态
        _check_grads(self.p, "Adam")
        if len(self.m) != len(self.p) or len(self.v) != len(self.p) \
                or len(self.scale) != len(self.p):
            raise ValueError(
                f"Adam m/v/scale 长度应与参数数 {len(self.p)} 一致, 实际 "
                f"{len(self.m)}/{len(self.v)}/{len(self.scale)}")
        for s in self.scale:
            if isinstance(s, bool) \
                    or not isinstance(s, (int, float, np.integer, np.floating)) \
                    or not math.isfinite(float(s)) or s < 1:
                raise ValueError(
                    f"Adam scale 应为 >= 1 的有限数, 状态已损坏: {s!r}")
        for p, m, v in zip(self.p, self.m, self.v):
            for label, arr in (("m", m), ("v", v)):
                if not isinstance(arr, np.ndarray) \
                        or arr.shape != p.data.shape \
                        or not np.all(np.isfinite(arr)):
                    raise ValueError(
                        f"Adam {label} 状态应为形状 {p.data.shape} 的"
                        "有限数组, 状态已损坏")
        self.t += 1
        for i, p in enumerate(self.p):
            g = p.grad
            if g is None:
                continue
            # 有限大梯度直接平方会溢出: g=1e200 时 v 变 inf,
            # 更新静默变 0, 且 inf 状态让之后每一步都报损坏.
            # Adam 更新对梯度整体缩放不变 (eps 随之除以 scale),
            # 故把该参数的梯度单位放大到存下的梯度不超过
            # 1e140 (平方 1e280, 离上限还有余量), 已存的 m/v
            # 同步换算到新单位; scale 只增不减, 后续常规梯度
            # 在同一单位下继续累积, 结果与未缩放时一致.
            scale = float(self.scale[i])
            gmax = float(np.abs(g).max()) if g.size else 0.0
            if gmax > 1e140 * scale:
                new_scale = gmax / 1e140
                ratio = scale / new_scale
                self.m[i] = self.m[i] * ratio
                self.v[i] = self.v[i] * (ratio * ratio)
                scale = self.scale[i] = new_scale
            gs = g if scale == 1.0 else g / scale
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * gs
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * gs * gs
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p.data -= self.lr * mh / (np.sqrt(vh) + self.eps / scale)

    def zero_grad(self):
        for p in self.p:
            p.grad = None


def clip_grad(params, max_norm):
    max_norm = _finite_scalar(max_norm, "max_norm")
    if max_norm < 0:
        raise ValueError(f"max_norm 必须是非负有限数, 实际 {max_norm!r}")
    params = _validate_params(params, "clip_grad")
    _check_grads(params, "clip_grad")
    gs = [p.grad for p in params if p.grad is not None]
    # 先按最大绝对值缩放再算范数: 直接平方时有限的大梯度
    # (如 3e307) 会溢出成 inf, 误判超限并把梯度整体清零;
    # 极小梯度 (如 1e-320) 平方则下溢为 0, 该裁时不裁.
    scale = max((float(np.abs(g).max()) for g in gs if g.size), default=0.0)
    if scale == 0.0:
        return 0.0
    unit = math.sqrt(sum(float(((g / scale) ** 2).sum()) for g in gs))
    norm = scale * unit  # 真范数超过 float 上限时为 inf, 属实
    if norm > max_norm:
        for p in params:
            if p.grad is not None:
                # 在缩放空间里乘 max_norm/unit, norm 为 inf 时
                # 也不会出现 max_norm/inf=0 把梯度清零
                p.grad = (p.grad / scale) * (max_norm / unit)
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
        # 有限极端值直接算 mean/var 会溢出: 如 [1e200, -1e200, 0]
        # 的 var 为 inf, 归一化结果静默变 0; 常量行 [1.7e308]*3
        # 的 mean 先溢出为 inf, 结果与梯度全变 NaN. LayerNorm
        # 对逐行正缩放不变 (eps 随之按 1/s^2 缩放), 故极端行
        # 先除以行内最大绝对值再算; 非极端行缩放因子取 1,
        # 结果逐位不变. 非有限输入不走此路, 仍按旧行为传播.
        scale = np.abs(x.data).max(axis=-1, keepdims=True) \
            if x.data.size else np.zeros(x.data.shape[:-1] + (1,))
        if np.all(np.isfinite(scale)) and scale.size \
                and float(scale.max()) > 1e140:
            extreme = scale > 1e140
            row_scale = np.where(extreme, scale, 1.0)
            # eps/s^2 在 s 极大时下溢为 0, 常量行 var=0 会让
            # 0 * inf 变 NaN; 给它一个远小于任何非零 var
            # (相异 float64 的相对差至少约 1e-16, var 至少
            # 约 1e-32) 的下限, 前向不受影响, 且 (var+eps)
            # 的 -0.5 次幂反向也不会溢出.
            eps_scaled = np.where(
                extreme,
                np.maximum((1e-5 / row_scale) / row_scale, 1e-200),
                1e-5)
            # 融合缩放而非 x * (1/s): 后者会给常数 1/s 算一份
            # 无用梯度 g * x, 常量极端行下 g 约 1e100、x 约
            # 1e308, 直接溢出刷 RuntimeWarning.
            xs = Tensor(x.data / row_scale, (x,),
                        lambda g: x._acc(g / row_scale))
            xc = xs - xs.mean(axis=-1, keepdims=True)
            var = (xc * xc).mean(axis=-1, keepdims=True)
            norm = xc * ((var + eps_scaled) ** -0.5)
            # 常量极端行: eps 下限使反向的 1/sqrt(eps) 因子
            # 被低估 (真梯度为 (I - 1/d)/sqrt(eps), 与行量级
            # 无关), 用一个前向为 0 的修正节点补回差额.
            const = extreme & (var.data == 0.0)
            if np.any(const):
                coeff = np.where(
                    const,
                    1e-5 ** -0.5
                    - 1.0 / (row_scale * np.sqrt(eps_scaled)),
                    0.0)

                def bw(g, coeff=coeff):
                    x._acc(coeff * (g - g.mean(axis=-1, keepdims=True)))
                norm = norm + Tensor(np.zeros_like(x.data), (x,), bw)
            return norm * self.g + self.b
        xc = x - x.mean(axis=-1, keepdims=True)
        var = (xc * xc).mean(axis=-1, keepdims=True)
        return xc * ((var + 1e-5) ** -0.5) * self.g + self.b
