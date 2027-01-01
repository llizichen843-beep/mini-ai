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
        if isinstance(p, Tensor) or not np.isscalar(p):
            raise TypeError("Tensor 的幂指数必须是标量")
        if p == 0:  # x**0 恒为 1, 梯度恒为 0 (避免 0 * 0**-1 = nan)
            return Tensor(np.ones_like(self.data), (self,),
                          lambda g: self._acc(np.zeros_like(self.data)))
        return Tensor(self.data ** p, (self,),
                      lambda g: self._acc(g * p * self.data ** (p - 1)))

    def __truediv__(self, o):
        o = o if isinstance(o, Tensor) else Tensor(o)
        return self * (o ** -1)

    def __rtruediv__(self, o):
        return Tensor(o) * (self ** -1)

    def __matmul__(self, o):  # 支持 (B,T,C) @ (C,O) 这类批量形状
        o = o if isinstance(o, Tensor) else Tensor(o)
        out = self.data @ o.data  # 形状不合规在此按 NumPy 报错
        # NumPy 对一维操作数做提升: 左边补成 (1,K)、右边补成
        # (K,1), 结果再挤掉补的轴. 反向必须做同样的提升, 否则
        # swapaxes(..., -1, -2) 对一维数组直接抛 AxisError,
        # 向量 @ 权重矩阵这类前向正常写法反向全崩.
        a = self.data[None, :] if self.data.ndim == 1 else self.data
        b = o.data[:, None] if o.data.ndim == 1 else o.data

        def bw(g):
            if self.data.ndim == 1 and o.data.ndim == 1:
                g = g.reshape(1, 1)
            elif self.data.ndim == 1:
                g = g[..., None, :]
            elif o.data.ndim == 1:
                g = g[..., :, None]
            ga = _unbroadcast(g @ np.swapaxes(b, -1, -2), a.shape)
            gb = _unbroadcast(np.swapaxes(a, -1, -2) @ g, b.shape)
            self._acc(ga.reshape(self.data.shape))
            o._acc(gb.reshape(o.data.shape))
        return Tensor(out, (self, o), bw)

    def __rmatmul__(self, o):
        return Tensor(o) @ self

    # ---- 非线性 ----
    def relu(self):
        m = self.data > 0
        # 用 maximum 而非 data * m: -Inf * 0 = NaN 会把本应钳到
        # 0 的 -Inf 变成 NaN 静默毒化下游 (还刷 RuntimeWarning);
        # maximum 对 -Inf 给 0、对 NaN 仍给 NaN, 有限值不变.
        return Tensor(np.maximum(self.data, 0.0), (self,),
                      lambda g: self._acc(g * m))

    def tanh(self):
        t = np.tanh(self.data)
        return Tensor(t, (self,), lambda g: self._acc(g * (1 - t * t)))

    def softmax(self, axis=-1):
        m = self.data.max(axis=axis, keepdims=True)
        # 切片最大值非有限意味着该切片含 NaN、含 +Inf 或全为 -Inf:
        # 旧实现 exp(x - m) 静默给出整行 NaN 及 NaN 梯度, 无从定位
        # (与 cross_entropy 的有限输入契约一致). 单个 -Inf 掩码位
        # 不受影响: 只要切片里还有有限最大值, 它 exp 后恰为 0.
        if not np.all(np.isfinite(m)):
            raise ValueError("softmax 每个切片须含有限最大值, 不能含 NaN/+Inf 或全为 -Inf")
        with np.errstate(over="ignore", invalid="ignore"):
            # 有限极端值相减可溢出为 -inf (如 -1e308 - 1e308), 那是
            # exp 的正确饱和输入, 不是错误, 不必刷 RuntimeWarning.
            e = np.exp(self.data - m)
        s = e / e.sum(axis=axis, keepdims=True)

        def bw(g):
            self._acc(s * (g - (g * s).sum(axis=axis, keepdims=True)))
        return Tensor(s, (self,), bw)

    # ---- 归约 / 形状 ----
    def _norm_axes(self, axis):
        if axis is None:
            return tuple(range(self.data.ndim))
        axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
        return tuple(a + self.data.ndim if a < 0 else a for a in axes)

    def _expand_reduced(self, g, axis, keepdims):
        """把归约后的梯度还原成可广播到原始形状的形状."""
        if keepdims or axis is None:
            return g
        shape = list(g.shape)
        for a in sorted(self._norm_axes(axis)):
            shape.insert(a, 1)
        return g.reshape(shape)

    def sum(self, axis=None, keepdims=False):
        def bw(g):
            g = self._expand_reduced(g, axis, keepdims)
            self._acc(np.broadcast_to(g, self.data.shape).copy())
        return Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), bw)

    def mean(self, axis=None, keepdims=False):
        n = 1
        for a in self._norm_axes(axis):
            n *= self.data.shape[a]
        return self.sum(axis, keepdims) * (1.0 / n)

    def max(self, axis, keepdims=False):
        """沿 axis (可为元组) 取最大值, 梯度均分给并列的最大值位置."""
        m = self.data.max(axis=axis, keepdims=True)
        mask = (self.data == m)
        mask = mask / mask.sum(axis=axis, keepdims=True)
        out = m if keepdims else np.squeeze(m, axis=axis)

        def bw(g):
            self._acc(self._expand_reduced(g, axis, keepdims) * mask)
        return Tensor(out, (self,), bw)

    def reshape(self, *shape):
        old = self.data.shape
        return Tensor(self.data.reshape(shape), (self,), lambda g: self._acc(g.reshape(old)))

    def transpose(self, *axes):
        # 与 NumPy 一致: transpose(1, 0) 与 transpose((1, 0)) 都行,
        # 不给轴时逆序; 负轴先归一化再求逆置换, 否则 argsort([-1, 0])
        # 给出的不是逆置换, 梯度形状和值都会错.
        if not axes:
            axes = tuple(range(self.data.ndim))[::-1]
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list, np.ndarray)):
            axes = tuple(axes[0])
        out = self.data.transpose(axes)   # 重复/越界/轴数不足在此报错
        norm = tuple(a + self.data.ndim if a < 0 else a for a in axes)
        inv = tuple(np.argsort(norm))
        return Tensor(out, (self,), lambda g: self._acc(g.transpose(inv)))

    def __getitem__(self, idx):
        def bw(g):
            full = np.zeros_like(self.data)
            # 一律用 add.at 累加: 花式索引 (ndarray/列表, 含元组内嵌
            # 列表) 重复位置的梯度必须累加而非覆盖 (Embedding 需要);
            # 切片/布尔掩码/newaxis 等基本索引下 add.at 与赋值等价.
            np.add.at(full, idx, g)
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
        # 中间节点的旧梯度必须清掉, 否则重复 backward 会把旧梯度再传播一遍;
        # 叶子节点 (参数) 的梯度保留累加, 支持跨图梯度累积.
        for n in order:
            if n._bw is not None:
                n.grad = None
        self.grad = np.ones_like(self.data)
        for n in reversed(order):
            if n._bw is not None and n.grad is not None:
                n._bw(n.grad)


def param(x):
    return Tensor(x, requires_grad=True)


def gelu(x):
    # tanh 近似在 |x| >= 10 时已在 float64 下精确饱和 (内层
    # 约 +-43.7, tanh 恰为 +-1), 把三次项的自变量裁到
    # [-10, 10] 前向不变、饱和区梯度恰为 1/0; 不裁时有限
    # 大输入 (如 1e200) 的 x**3 溢出为 inf, 前向虽饱和
    # 正确, 反向却 inf * 0 给出 NaN 梯度. 写成融合算子
    # 而非组合四则运算, 也避免标量 0.5 的无用梯度在
    # |x| 接近 float 上限时溢出刷 RuntimeWarning.
    xc = np.clip(x.data, -10.0, 10.0)
    t = np.tanh((xc + xc ** 3 * 0.044715) * 0.7978845608028654)
    with np.errstate(invalid="ignore"):
        # x = -Inf 时 (t + 1) 恰为 0, -Inf * 0 给 NaN, 但
        # gelu 的极限是 -0 (与有限大负输入一致, 如 relu
        # 对 -Inf 钳到 0); 先算再用 where 选回极限值,
        # NaN 输入仍透传 NaN, 有限值逐位不变.
        out = np.where(x.data == -np.inf, -0.0, (x.data * 0.5) * (t + 1.0))

    def bw(g):
        # 饱和区 (|x| > 10) 内层对 x 的导数为 0, 先置零
        # 再乘 x, 有限大输入下不会出现 inf * 0.
        d_inner = 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * xc * xc)
        coeff = np.where(np.abs(x.data) > 10.0, 0.0,
                         0.5 * (1.0 - t * t) * d_inner)
        with np.errstate(invalid="ignore"):
            # x = +-Inf 时 coeff 为 0, x * coeff 是 inf * 0
            # 给 NaN 梯度; 极限梯度应恰为 1 / 0, 即只剩
            # 0.5 * (t + 1) 一项. coeff 为 0 时该项恒为
            # 0 (有限饱和区 x * 0 本就是 0), where 选回不
            # 改变有限值; NaN 输入 coeff 为 NaN 不走此支.
            x_term = np.where(coeff == 0.0, 0.0, x.data * coeff)
        x._acc(g * (0.5 * (t + 1.0) + x_term))
    return Tensor(out, (x,), bw)


def cross_entropy(logits, y, weights=None):
    """融合 softmax + 交叉熵, 数值稳定. logits: (N, C), y: (N,) 整数标签.
    weights: 可选的逐样本权重 (强化学习里就是 advantage)."""
    if logits.data.ndim != 2:
        raise ValueError(f"logits 必须是二维 (N, C), 实际形状 {logits.data.shape}")
    y = np.asarray(y)
    n, classes = logits.data.shape
    if n == 0:
        raise ValueError("cross_entropy 不能处理空批次")
    if y.shape != (n,) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"标签 y 必须是形状 ({n},) 的整数数组, 实际 {y.shape} {y.dtype}")
    if y.min() < 0 or y.max() >= classes:
        raise ValueError(f"标签必须在 [0, {classes}) 内, 实际范围 [{y.min()}, {y.max()}]")
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (n,):
        raise ValueError(f"weights 形状必须是 ({n},), 实际 {w.shape}")
    # NaN/Inf 输入旧实现静默给 NaN loss 与 NaN 梯度, 会把参数污染
    # 成 NaN 且无从定位; 与本仓其它入口一致, 在源头拒绝. 有限的
    # 极端值不受影响 (减最大值后计算, 见下).
    if not np.all(np.isfinite(logits.data)):
        raise ValueError("logits 必须全部为有限数, 不能含 NaN/Inf")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights 必须全部为有限数, 不能含 NaN/Inf")
    with np.errstate(over="ignore"):
        # 有限极端值相减可溢出为 -inf (如 1e308 与 -1e308), 那是
        # logp 的正确饱和值, 不是错误, 不必刷 RuntimeWarning.
        z = logits.data - logits.data.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    # 权重为 0 的样本不贡献 loss: 只算非零权重样本, 避免目标
    # logp 饱和为 -inf 时 0 * -inf = NaN 把整个 loss 毒化.
    contrib = np.zeros(n)
    nz = w != 0
    contrib[nz] = -logp[np.arange(n), y][nz] * w[nz]
    loss = contrib.mean()

    def bw(g):
        p = np.exp(logp)
        p[np.arange(n), y] -= 1
        logits._acc(g * p * w[:, None] / n)
    return Tensor(loss, (logits,), bw)


def conv2d(x, w, b, pad=1):
    """二维卷积 (stride=1). x:(N,C,H,W)  w:(F,C,KH,KW)  b:(F,). 用 im2col 实现."""
    x = x if isinstance(x, Tensor) else Tensor(x)
    w = w if isinstance(w, Tensor) else Tensor(w)
    b = b if isinstance(b, Tensor) else Tensor(b)
    if x.data.ndim != 4 or w.data.ndim != 4:
        raise ValueError(f"x 与 w 必须是四维, 实际 {x.data.shape} 与 {w.data.shape}")
    if isinstance(pad, bool) or not isinstance(pad, (int, np.integer)) or pad < 0:
        raise ValueError(f"pad 必须是非负整数, 实际 {pad!r}")
    N, C, H, W = x.data.shape
    F, WC, KH, KW = w.data.shape
    if WC != C:
        raise ValueError(f"卷积核通道数 {WC} 与输入通道数 {C} 不一致")
    if b.data.shape != (F,):
        raise ValueError(f"bias 形状必须是 ({F},), 实际 {b.data.shape}")
    if KH > H + 2 * pad or KW > W + 2 * pad:
        raise ValueError(f"卷积核 {(KH, KW)} 大于填充后输入 {(H + 2 * pad, W + 2 * pad)}")
    xp = np.pad(x.data, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (KH, KW), axis=(2, 3))  # (N,C,OH,OW,KH,KW)
    OH, OW = win.shape[2], win.shape[3]
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(N * OH * OW, C * KH * KW)
    wm = w.data.reshape(F, -1)
    out = (cols @ wm.T).reshape(N, OH, OW, F).transpose(0, 3, 1, 2) + b.data.reshape(1, F, 1, 1)

    def bw(g):
        gm = g.transpose(0, 2, 3, 1).reshape(-1, F)
        w._acc((gm.T @ cols).reshape(w.data.shape))
        b._acc(g.sum(axis=(0, 2, 3)))
        dcols = (gm @ wm).reshape(N, OH, OW, C, KH, KW)
        dxp = np.zeros_like(xp)
        for i in range(KH):
            for j in range(KW):
                dxp[:, :, i:i + OH, j:j + OW] += dcols[..., i, j].transpose(0, 3, 1, 2)
        x._acc(dxp[:, :, pad:pad + H, pad:pad + W])
    return Tensor(out, (x, w, b), bw)


def max_pool2(x):
    """2x2 最大池化; 奇数边长时裁掉最后一行/列 (与 PyTorch floor 模式一致)."""
    x = x if isinstance(x, Tensor) else Tensor(x)
    if x.data.ndim != 4:
        raise ValueError(f"max_pool2 输入必须是四维 (N,C,H,W), 实际 {x.data.shape}")
    N, C, H, W = x.data.shape
    if H < 2 or W < 2:
        raise ValueError(f"max_pool2 输入高宽至少为 2, 实际 {(H, W)}")
    return x[:, :, :H // 2 * 2, :W // 2 * 2].reshape(N, C, H // 2, 2, W // 2, 2).max(axis=(3, 5))
