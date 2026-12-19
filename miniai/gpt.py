"""mini-GPT：字符级 Transformer。"""
import math
import time

import numpy as np

from .autograd import cross_entropy, gelu, param
from .nn import Adam, Dense, LayerNorm, clip_grad
from .tools import sparkline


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
        if heads < 1 or d < 1 or d % heads != 0:
            raise ValueError(f"d 必须能被 heads 整除, 实际 d={d!r} heads={heads!r}")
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
        if min(vocab, block, d, heads, layers) < 1:
            raise ValueError(
                f"vocab/block/d/heads/layers 必须是正整数, 实际 "
                f"{vocab!r}/{block!r}/{d!r}/{heads!r}/{layers!r}")
        if d % heads != 0:
            raise ValueError(f"d 必须能被 heads 整除, 实际 d={d!r} heads={heads!r}")
        rng = np.random.default_rng(seed)
        self.block, self.vocab = block, vocab
        self.wte = param(rng.normal(0, 0.1, (vocab, d)))     # 词嵌入 (输出层共享权重)
        self.wpe = param(rng.normal(0, 0.1, (block, d)))     # 位置嵌入
        self.blocks = [Block(d, heads, rng) for _ in range(layers)]
        self.lnf = LayerNorm(d)
        self.mask = np.triu(np.ones((block, block), dtype=bool), 1)
        self.params = [self.wte, self.wpe, *self.lnf.params] + sum((b.params for b in self.blocks), [])

    def __call__(self, idx):                                  # idx: (B,T) 整数
        idx = np.asarray(idx)
        if idx.ndim != 2 or not np.issubdtype(idx.dtype, np.integer):
            raise ValueError(f"idx 必须是二维整数数组 (B,T), 实际 {idx.shape} {idx.dtype}")
        B, T = idx.shape
        if T < 1 or T > self.block:
            raise ValueError(f"序列长度 T 必须在 [1, {self.block}] 内, 实际 {T}")
        if idx.min() < 0 or idx.max() >= self.vocab:
            raise ValueError(
                f"token id 必须在 [0, {self.vocab}) 内, 实际 [{idx.min()}, {idx.max()}]")
        x = self.wte[idx] + self.wpe[np.arange(T)]
        for blk in self.blocks:
            x = blk(x, self.mask)
        return self.lnf(x) @ self.wte.transpose()             # (B,T,V)

    def generate(self, ids, n, temperature=0.7, seed=0):
        ids = [int(i) for i in ids]
        if not ids:
            raise ValueError("generate 需要至少一个起始 token")
        if n < 0:
            raise ValueError(f"生成长度 n 不能为负, 实际 {n!r}")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature 必须是正有限数, 实际 {temperature!r}")
        if min(ids) < 0 or max(ids) >= self.vocab:
            raise ValueError(f"起始 token 必须在 [0, {self.vocab}) 内, 实际 {ids}")
        rng = np.random.default_rng(seed)
        for _ in range(n):
            logits = self(np.array([ids[-self.block:]])).data[0, -1] / temperature
            p = np.exp(logits - logits.max())
            ids.append(int(rng.choice(len(p), p=p / p.sum())))
        return ids


def demo_gpt(fast=False, text=None, prompt=None):
    print("=== mini-GPT: 字符级 Transformer ===")
    if text:
        with open(text, encoding="utf-8") as f:
            corpus = f.read()
    else:
        corpus = CORPUS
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
