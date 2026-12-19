"""演示与梯度检验：MLP、K-Means、selftest。"""
import numpy as np

from .autograd import conv2d, cross_entropy, gelu, max_pool2, param
from .nn import Adam, LayerNorm, MLP
from .tools import ascii_map, kmeans, make_spirals


# ====================================================================
# 演示: MLP / KMeans / 梯度检验
# ====================================================================
def demo_mlp(fast=False):
    print("=== 神经网络学习三条螺旋线 ===")
    X, y = make_spirals()
    model = MLP([2, 64, 64, 3])
    opt = Adam(model.params, lr=0.02)
    for epoch in range(1, (150 if fast else 300) + 1):  # --fast 训练量减半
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
        grad = np.zeros_like(x.data) if x.grad is None else x.grad
        worst = max(worst, float(np.abs(grad - num).max()))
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
    return all(ok)
