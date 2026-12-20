"""mini-GPT：字符级 Transformer。"""
import math
import os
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
        # seed 可为整数（新建 Generator）或现成的 Generator（直接
        # 消费其状态，演示的断点续训靠它让生成结果随训练轨迹确定）
        rng = seed if isinstance(seed, np.random.Generator) \
            else np.random.default_rng(seed)
        for _ in range(n):
            logits = self(np.array([ids[-self.block:]])).data[0, -1] / temperature
            p = np.exp(logits - logits.max())
            ids.append(int(rng.choice(len(p), p=p / p.sum())))
        return ids


# 学习率余弦衰减的固定 horizon（绝对步数）：默认 1000 步完整训练与
# 旧行为一致；按绝对步数而非本次步数衰减，断点续训与不间断训练
# 的学习率轨迹才逐元素一致。超过 horizon 后保持下限 0.1 * base_lr。
LR_HORIZON = 1000
BASE_LR = 5e-3


def _lr_at(step):
    """第 step 步（绝对步数，从 1 起）的学习率。"""
    frac = min(step, LR_HORIZON) / LR_HORIZON
    return BASE_LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))


def demo_gpt(fast=False, text=None, prompt=None, steps=None,
             checkpoint=None, resume=None, seed=0, gen_tokens=300,
             checkpoint_every=None):
    """训练 mini-GPT 并生成文本，可存 checkpoint / 断点续训。

    steps：本次运行的训练步数（默认 1000，fast 时 500）。
    checkpoint：训练结束后把权重 + Adam 状态 + 词表映射 + 步数 +
    随机数状态存到该路径（version 2 checkpoint，原子写、路径原样，
    已存在则覆盖——供 resume 与 checkpoint 同一文件推进）。
    checkpoint_every：周期存档间隔（正整数，须同时给 checkpoint）。
    训练中绝对步数每逢其倍数，另存一份完整 checkpoint 到派生文件
    periodic_checkpoint_path(checkpoint, step)（如 ckpt.npz ->
    ckpt.step000004.npz），各步互不覆盖；任一计划中的周期文件已
    存在时在训练开始前抛 CheckpointError 拒绝（不覆盖旧档案，
    换基础路径或移走旧文件再跑），保存时亦不覆盖。周期保存失败
    （如磁盘满）立即中止训练并抛错，更早的周期文件完好、可直接
    resume，不假装训练完成。存档只读随机数状态、不消费随机数，
    不改变训练轨迹。结束步恰逢周期时周期档案与最终 checkpoint
    并存（内容一致）；本次步数内没有倍数则只存最终文件。
    resume：从 checkpoint 恢复上述全部状态后继续训练 steps 步；
    语料词表必须与 checkpoint 中的词表映射完全一致（自定义文本
    续训须传同一 --text），旧 version 1 纯权重文件、文件损坏、
    缺优化器/词表/步数/随机数状态都会抛 CheckpointError，
    不假装续训。模型结构（block/d/heads/layers）以 checkpoint
    的 config 为准。seed 只影响全新训练的初始化与抽 batch
    （续训时权重与随机数状态来自文件）。生成使用训练 rng
    （checkpoint 在生成之前保存），故生成文本也随训练轨迹确定。
    确定性种子下，分段续训与不间断训练的 loss、生成文本与最终
    参数逐元素一致（学习率按绝对步数衰减，见 _lr_at）。

    返回 dict：start_step / end_step / losses（本次每步）/
    generated / checkpoint / resumed_from / checkpoint_every /
    periodic_checkpoints（[{"step": 步数, "path": 路径}, ...]）。
    """
    # checkpoint 模块反过来 import 本模块的 GPT，须延迟导入防循环
    from .checkpoint import (CheckpointError, inspect_checkpoint,
                             load_checkpoint, periodic_checkpoint_path,
                             save_checkpoint)

    if steps is not None and (not isinstance(steps, int)
                              or isinstance(steps, bool) or steps < 1):
        raise ValueError(f"steps 必须是正整数，实际 {steps!r}")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed 必须是非负整数，实际 {seed!r}")
    if not isinstance(gen_tokens, int) or isinstance(gen_tokens, bool) \
            or gen_tokens < 0:
        raise ValueError(f"gen_tokens 必须是非负整数，实际 {gen_tokens!r}")
    if checkpoint_every is not None:
        if not isinstance(checkpoint_every, int) \
                or isinstance(checkpoint_every, bool) \
                or checkpoint_every < 1:
            raise ValueError(
                f"checkpoint_every 必须是正整数，实际 {checkpoint_every!r}")
        if not checkpoint:
            raise ValueError(
                "checkpoint_every 须同时给 checkpoint 作为基础路径"
                "（周期文件由它派生）")
    print("=== mini-GPT: 字符级 Transformer ===")
    if text:
        with open(text, encoding="utf-8") as f:
            corpus = f.read()
    else:
        corpus = CORPUS
    chars = sorted(set(corpus))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in corpus])
    V, B = len(chars), 16
    steps = steps if steps is not None else (500 if fast else 1000)

    start_step = 0
    if resume:
        meta = inspect_checkpoint(resume)  # 损坏文件在此明确报错
        if meta["model_type"] != "GPT":
            raise CheckpointError(
                f"--resume 需要 GPT checkpoint，文件模型类型是 "
                f"{meta['model_type']}")
        missing = [k for k in ("optimizer", "vocab", "step", "rng_state")
                   if meta.get(k) is None]
        if missing:
            raise CheckpointError(
                f"文件 version={meta['version']} 未保存续训状态 "
                f"{missing}，无法断点续训；请用 --checkpoint 重新"
                "保存带完整状态的 checkpoint（version 2）")
        if meta["vocab"] != chars:
            raise CheckpointError(
                "词表映射与当前语料不一致（顺序即 token id），拒绝"
                "续训造成 id 错位；自定义文本训练的 checkpoint "
                "续训时须传同一 --text")
        cfg = meta["config"]
        T = cfg["block"]
        if len(corpus) < 4 * T:
            raise CheckpointError(
                f"语料太短 ({len(corpus)} 字符)，checkpoint 的 "
                f"block={T} 至少需要 {4 * T} 字符")
        try:
            model = GPT(cfg["vocab"], block=cfg["block"], d=cfg["d"],
                        heads=cfg["heads"], layers=cfg["layers"], seed=seed)
        except (KeyError, TypeError, ValueError) as e:
            raise CheckpointError(
                f"checkpoint config 无法重建 GPT: {cfg!r} ({e})") from e
        opt = Adam(model.params, lr=BASE_LR)
        rng = np.random.default_rng(seed)
        info = load_checkpoint(resume, model=model, optimizer=opt,
                               rng=rng, vocab=chars)
        # 词表映射以 checkpoint 恢复出的为准（已与语料核对一致）
        chars, stoi = info["vocab"], info["stoi"]
        start_step = info["step"]
        print(f"从 checkpoint {resume} 恢复: 已训练 {start_step} 步, "
              f"词表 {len(chars)} (映射已核对), Adam t="
              f"{info['optimizer_state']['t']}, 继续训练 {steps} 步")
    else:
        T = 32
        if len(corpus) < 4 * T:
            raise SystemExit(f"文本太短 ({len(corpus)} 字符), 至少需要 {4 * T} 字符")
        model = GPT(V, block=T, d=64, heads=4, layers=2, seed=seed)
        opt = Adam(model.params, lr=BASE_LR)
        rng = np.random.default_rng(seed)

    end_step = start_step + steps
    # 周期存档计划：按绝对步数触发，续训时与不间断训练的存档点
    # 一致。训练开始前预检全部派生文件，任一已存在就拒绝——
    # 不覆盖旧档案，也不在训练一半时才发现。
    periodic_plan = {}
    if checkpoint_every:
        for s in range(start_step + 1, end_step + 1):
            if s % checkpoint_every == 0:
                periodic_plan[s] = periodic_checkpoint_path(checkpoint, s)
        existing = [p for p in periodic_plan.values()
                    if os.path.lexists(p)]
        if existing:
            raise CheckpointError(
                f"周期 checkpoint 文件已存在，拒绝覆盖旧档案: "
                f"{existing}；请换 --checkpoint 基础路径或先移走"
                "这些文件")
    periodic_checkpoints = []
    losses = []
    print(f"语料 {len(corpus)} 字符, 词表 {V}, 参数量 {sum(p.data.size for p in model.params):,}, 训练 {steps} 步 (步数 {start_step + 1}-{end_step})")
    t0 = time.time()
    for step in range(start_step + 1, end_step + 1):
        ix = rng.integers(0, len(data) - T - 1, B)
        xb = np.stack([data[i:i + T] for i in ix])
        yb = np.stack([data[i + 1:i + T + 1] for i in ix])
        opt.lr = _lr_at(step)  # 按绝对步数衰减，续训轨迹与不间断一致
        opt.zero_grad()
        loss = cross_entropy(model(xb).reshape(B * T, V), yb.reshape(-1))
        loss.backward()
        clip_grad(model.params, 1.0)
        opt.step()
        losses.append(float(loss.data))
        if step in periodic_plan:
            path = periodic_plan[step]
            try:
                save_checkpoint(model, path, optimizer=opt, vocab=chars,
                                step=step, rng=rng, overwrite=False)
            except FileExistsError as e:
                raise CheckpointError(
                    f"周期 checkpoint 文件已存在，拒绝覆盖旧档案: "
                    f"{path}") from e
            periodic_checkpoints.append({"step": step, "path": path})
            print(f"周期 checkpoint 已保存到 {path} (步数 {step}; "
                  f"用 --resume {path} 继续训练)")
        if step == start_step + 1 or step % 100 == 0 or step == end_step:
            print(f"step {step:4d}  loss {losses[-1]:.3f}  ({time.time() - t0:.0f}s)")
    print("loss 曲线:", sparkline(losses[::max(1, steps // 50)]))
    if checkpoint:
        save_checkpoint(model, checkpoint, optimizer=opt, vocab=chars,
                        step=end_step, rng=rng)
        print(f"checkpoint 已保存到 {checkpoint} (步数 {end_step}, "
              f"含 Adam 状态/词表映射/随机数状态; "
              f"用 --resume {checkpoint} 继续训练)")
    prompt = prompt or ("A neural network " if not text else corpus[:17])
    prompt = "".join(c for c in prompt if c in stoi) or corpus[:17]
    out = model.generate([stoi[c] for c in prompt], gen_tokens,
                         temperature=0.8, seed=rng)
    generated = "".join(chars[i] for i in out)
    print(f"\n--- 模型生成的文字 (提示词: {prompt!r}) ---")
    print(generated)
    print("\n注: 默认语料只有约 2KB, 模型会记住大部分原文; 用 --text 换成更长的文本, 效果更像'创作'.")
    return {"start_step": start_step, "end_step": end_step,
            "losses": losses, "generated": generated,
            "checkpoint": checkpoint, "resumed_from": resume,
            "checkpoint_every": checkpoint_every,
            "periodic_checkpoints": periodic_checkpoints}
