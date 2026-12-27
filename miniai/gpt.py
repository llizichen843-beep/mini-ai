"""mini-GPT：字符级 Transformer。"""
import contextlib
import math
import os
import tempfile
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


# 流式读取默认分块大小（字符数）：扫描词表与编码两遍都只在内存里
# 保留一块文本，内存占用与语料长度无关（词表本身除外）。
DEFAULT_CHUNK_CHARS = 65536


def _validate_chunk_chars(chunk_chars):
    if not isinstance(chunk_chars, int) or isinstance(chunk_chars, bool) \
            or chunk_chars < 1:
        raise ValueError(
            f"chunk_chars 必须是正整数，实际 {chunk_chars!r}")
    return chunk_chars


def _validate_stream_params(stream, text, chunk_chars):
    """校验流式参数，返回生效的分块大小（非流式时为 None）。

    stream 须同时给 text（内置语料已在内存里，流式无意义）；
    chunk_chars 只在 stream 时有意义，单独给明确报错、不静默忽略。
    """
    if not isinstance(stream, bool):
        raise ValueError(f"stream 必须是 bool，实际 {stream!r}")
    if chunk_chars is not None:
        _validate_chunk_chars(chunk_chars)
        if not stream:
            raise ValueError(
                "chunk_chars 只在 stream=True 时有意义，"
                "请同时给 stream=True（CLI 为 --stream）")
    if stream and not text:
        raise ValueError(
            "stream（流式读取）须同时给 text 指定语料文件"
            "（内置语料已在内存里，无需流式）")
    return (DEFAULT_CHUNK_CHARS if chunk_chars is None else chunk_chars) \
        if stream else None


def iter_text_chunks(path, chunk_chars=DEFAULT_CHUNK_CHARS):
    """逐块读 UTF-8 文本文件，每块至多 chunk_chars 个字符。

    内存里同时只有一块文本，与文件大小无关；多字节字符不会被
    切坏（按字符数读）。参数非法立即抛 ValueError，文件不存在 /
    编码错误在迭代时抛 OSError / UnicodeDecodeError，不静默跳过。
    """
    _validate_chunk_chars(chunk_chars)

    def _chunks():
        with open(path, encoding="utf-8") as f:
            while True:
                chunk = f.read(chunk_chars)
                if not chunk:
                    return
                yield chunk

    return _chunks()


def scan_text_corpus(path, chunk_chars=DEFAULT_CHUNK_CHARS):
    """流式扫描语料：返回 (chars, length, head)。

    chars 为排序后的词表（与 sorted(set(全文)) 一致，顺序即
    token id），length 为总字符数，head 为开头至多 17 个字符
    （默认提示词用）。只保留词表集合与当前块，内存有界；
    空文件返回 ([], 0, "")。
    """
    vocab, length, head = set(), 0, ""
    for chunk in iter_text_chunks(path, chunk_chars):
        vocab.update(chunk)
        length += len(chunk)
        if len(head) < 17:
            head = (head + chunk)[:17]
    return sorted(vocab), length, head


@contextlib.contextmanager
def _encoded_corpus_memmap(path, stoi, length, chunk_chars):
    """第二遍流式编码：逐块把语料编码进临时文件的 np.memmap。

    训练时按随机下标从 memmap 切 batch，RAM 里只有当前块与
    batch，与语料长度无关；代价是临时目录里一份
    length * (1/2/4) 字节的编码快照（按词表大小选
    uint8/uint16/uint32），退出上下文（正常、报错都一样）
    即删除。编码是快照语义：编码完成后原文件再改动不影响
    本次训练；但若文件在扫描与编码两遍之间被改动（长度变化
    或出现词表外字符），明确抛 ValueError，不拿错位数据训练。
    """
    dtype = (np.uint8 if len(stoi) <= 256
             else np.uint16 if len(stoi) <= 65536 else np.uint32)
    fd, tmp = tempfile.mkstemp(prefix="mini-ai-corpus-", suffix=".bin")
    os.close(fd)
    try:
        data = np.memmap(tmp, dtype=dtype, mode="w+", shape=(length,))
        try:
            pos = 0
            for chunk in iter_text_chunks(path, chunk_chars):
                if pos + len(chunk) > length:
                    raise ValueError(
                        f"语料文件 {path} 在扫描与编码之间变长"
                        f"（扫描时 {length} 字符），拒绝用不一致的"
                        "数据训练；请确认文件不再变动后重跑")
                try:
                    ids = np.array([stoi[c] for c in chunk], dtype=dtype)
                except KeyError as e:
                    raise ValueError(
                        f"语料文件 {path} 在扫描与编码之间出现词表外"
                        f"字符 {e.args[0]!r}，拒绝用不一致的数据"
                        "训练；请确认文件不再变动后重跑") from e
                data[pos:pos + len(chunk)] = ids
                pos += len(chunk)
            if pos != length:
                raise ValueError(
                    f"语料文件 {path} 在扫描与编码之间变短"
                    f"（扫描时 {length} 字符，编码时 {pos} 字符），"
                    "拒绝用不一致的数据训练；请确认文件不再变动后重跑")
            data.flush()
            yield data
        finally:
            mmap_obj = getattr(data, "_mmap", None)
            del data
            if mmap_obj is not None:
                mmap_obj.close()
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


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
        # 起始 token 须为整数 id 序列: float 会被 int() 静默截断
        # (1.9 -> 1)、字符串 "12" 会被逐字当成 [1, 2]、bool 会
        # 当成 0/1, 都是静默生成错的开头, 直接拒绝
        if isinstance(ids, (str, bytes)):
            raise ValueError(
                f"generate 起始 token 必须是整数 id 序列, 实际 {ids!r}")
        try:
            raw_ids = list(ids)
        except TypeError:
            raise ValueError(
                f"generate 起始 token 必须是整数 id 序列, 实际 {ids!r}"
            ) from None
        if any(isinstance(i, bool)
               or not isinstance(i, (int, np.integer)) for i in raw_ids):
            raise ValueError(
                f"generate 起始 token 必须是整数 id, 实际 {raw_ids!r}")
        ids = [int(i) for i in raw_ids]
        if not ids:
            raise ValueError("generate 需要至少一个起始 token")
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) \
                or n < 0:
            raise ValueError(f"生成长度 n 必须是非负整数, 实际 {n!r}")
        n = int(n)
        if isinstance(temperature, bool) \
                or not isinstance(temperature,
                                  (int, float, np.integer, np.floating)) \
                or not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature 必须是正有限数, 实际 {temperature!r}")
        if isinstance(seed, bool):
            raise ValueError(f"seed 不能是 bool, 实际 {seed!r}")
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


def _validate_generation_params(seed, gen_tokens, temperature):
    """校验生成参数（seed 可为 None，表示由调用方决定来源）。"""
    if seed is not None and (not isinstance(seed, int)
                             or isinstance(seed, bool) or seed < 0):
        raise ValueError(f"seed 必须是非负整数，实际 {seed!r}")
    if not isinstance(gen_tokens, int) or isinstance(gen_tokens, bool) \
            or gen_tokens < 0:
        raise ValueError(f"gen_tokens 必须是非负整数，实际 {gen_tokens!r}")
    if isinstance(temperature, bool) \
            or not isinstance(temperature, (int, float)) \
            or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            f"temperature 必须是正有限数，实际 {temperature!r}")


def generate_from_checkpoint(resume, text=None, prompt=None, seed=None,
                             gen_tokens=300, temperature=0.8,
                             stream=False, chunk_chars=None):
    """仅生成：加载 GPT checkpoint 生成文本，不训练。

    词表映射与模型结构随 checkpoint 恢复，不带 text 也可生成；
    带 text 时其词表必须与 checkpoint 完全一致（顺序即 token
    id），不一致明确抛 CheckpointError。prompt 的每个字符都须
    在词表内，含词表外字符明确报错、不静默删字；未给 prompt 时
    默认用 "A neural network "（词表含这些字符时）、text 开头
    或词表首字符。seed 给定时用它新建生成随机数发生器；未给
    时恢复 checkpoint 保存的随机数状态（与训练结束时生成消费
    的是同一状态，故同 prompt/长度/温度下结果与训练时一致），
    文件未保存随机数状态则明确报错并提示改给 seed。旧 version
    1 纯权重文件（无词表映射）、非 GPT 文件、文件损坏或不存在
    同样明确报错。不更新参数、不写任何 checkpoint 文件，源
    文件原样不动。

    stream：带 text 核对词表时流式分块扫描（见
    scan_text_corpus），不把全文读进内存，核对结果与全量读取
    一致；须同时给 text，chunk_chars 为分块字符数（默认
    DEFAULT_CHUNK_CHARS，只在 stream 时可给）。

    返回 dict：generated / prompt / model / vocab / step /
    resumed_from / gen_tokens / temperature / seed / stream /
    chunk_chars（生效值，非流式时为 None）。
    """
    from .checkpoint import (CheckpointError, inspect_checkpoint,
                             load_checkpoint)

    _validate_generation_params(seed, gen_tokens, temperature)
    chunk_chars = _validate_stream_params(stream, text, chunk_chars)
    if not resume:
        raise ValueError("仅生成模式须给 resume 指定 checkpoint 路径")
    if prompt is not None and (not isinstance(prompt, str) or not prompt):
        raise ValueError(f"prompt 必须是非空字符串，实际 {prompt!r}")
    print("=== mini-GPT: 仅生成（不训练）===")
    meta = inspect_checkpoint(resume)  # 损坏/缺失文件在此明确报错
    if meta["model_type"] != "GPT":
        raise CheckpointError(
            f"仅生成需要 GPT checkpoint，文件模型类型是 "
            f"{meta['model_type']}")
    if meta.get("vocab") is None:
        raise CheckpointError(
            f"文件 version={meta['version']} 未保存词表映射，"
            "无法仅生成（不知道 token id 对应哪个字符）；请用 "
            "--checkpoint 重新保存带完整状态的 checkpoint"
            "（version 2）")
    chars = meta["vocab"]
    corpus_head = ""
    if text:
        if stream:
            scanned, _, corpus_head = scan_text_corpus(text, chunk_chars)
        else:
            with open(text, encoding="utf-8") as f:
                corpus = f.read()
            scanned, corpus_head = sorted(set(corpus)), corpus[:17]
        if scanned != chars:
            raise CheckpointError(
                "词表映射与当前语料不一致（顺序即 token id），拒绝"
                "生成造成 id 错位；自定义文本训练的 checkpoint "
                "须传同一 --text，或不带 --text 直接用 checkpoint "
                "中的词表")
    if seed is None and meta.get("rng_state") is None:
        raise CheckpointError(
            f"文件 version={meta['version']} 未保存随机数状态，"
            "仅生成时请明确给 seed 指定生成随机种子")
    cfg = meta["config"]
    try:
        model = GPT(cfg["vocab"], block=cfg["block"], d=cfg["d"],
                    heads=cfg["heads"], layers=cfg["layers"], seed=0)
    except (KeyError, TypeError, ValueError) as e:
        raise CheckpointError(
            f"checkpoint config 无法重建 GPT: {cfg!r} ({e})") from e
    rng = np.random.default_rng(seed if seed is not None else 0)
    info = load_checkpoint(resume, model=model,
                           rng=rng if seed is None else None,
                           vocab=chars)
    chars, stoi = info["vocab"], info["stoi"]
    if prompt is None:
        if corpus_head:
            prompt = corpus_head
        elif set("A neural network ") <= set(chars):
            prompt = "A neural network "
        else:
            prompt = chars[0]
    unknown = sorted(set(prompt) - set(stoi))
    if unknown:
        raise ValueError(
            f"prompt 含词表外字符 {unknown}，拒绝静默删字后生成；"
            "请换用 checkpoint 词表内的字符")
    step = info["step"]
    print(f"从 checkpoint {resume} 加载: 已训练 {step} 步, "
          f"词表 {len(chars)} (映射随文件恢复"
          f"{'并已与语料核对' if text else ''}), "
          f"仅生成 {gen_tokens} 个字符, 不训练、不写 checkpoint")
    out = model.generate([stoi[c] for c in prompt], gen_tokens,
                         temperature=temperature, seed=rng)
    generated = "".join(chars[i] for i in out)
    print(f"\n--- 模型生成的文字 (提示词: {prompt!r}) ---")
    print(generated)
    print("\n注: 仅生成模式未训练、未更新参数、未写入 checkpoint; "
          "同种子/同 checkpoint 随机数状态下结果确定。")
    return {"generated": generated, "prompt": prompt, "model": model,
            "vocab": chars, "step": step, "resumed_from": resume,
            "gen_tokens": gen_tokens, "temperature": temperature,
            "seed": seed, "stream": stream, "chunk_chars": chunk_chars}


def demo_gpt(fast=False, text=None, prompt=None, steps=None,
             checkpoint=None, resume=None, seed=None, gen_tokens=300,
             checkpoint_every=None, generate_only=False,
             temperature=0.8, checkpoint_keep=None, stream=False,
             chunk_chars=None):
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
    checkpoint_keep：周期档案保留策略（正整数，须同时给
    checkpoint，默认 None 即不删除任何档案，与旧行为一致）。
    给定后，每次周期存档后、以及训练结束最终 checkpoint 保存后，
    各执行一次 prune_periodic_checkpoints(checkpoint, keep)：
    只保留步数最大的 keep 个规范命名周期档案，超出者删除最旧
    （含本次运行前已存在的同名规则档案；不带 checkpoint_every
    时则在训练结束时清理既有档案）。最终 checkpoint 本身、
    其他文件、同名目录与符号链接永不删除。删除失败立即抛
    CheckpointError 中止（周期存档后失败则训练中止、更早档案
    与刚存的周期档案完好；结束清理失败时最终 checkpoint 已
    保存），不静默忽略。注意 resume 源若恰是同基础路径的周期
    档案且步数不在最近 keep 个内，也会被删（状态已加载进
    内存，且删除只发生在更新的周期档案或最终文件落盘之后，
    始终留有可续训文件）。保留策略不改变训练轨迹。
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

    stream：大语料流式读取（须同时给 text，默认 False 即旧的
    全量读入行为）。开启后两遍分块读文件、全文永不进内存：
    第一遍 scan_text_corpus 只收集词表/长度/开头，第二遍逐块
    编码进临时文件的 np.memmap（见 _encoded_corpus_memmap），
    训练按随机下标从 memmap 切 batch。RAM 占用与语料长度无关
    （词表与单块/batch 除外），代价是临时目录一份每字符
    1/2/4 字节的编码快照，训练结束或报错中止都自动删除；
    编码后原文件改动不影响本次训练，两遍之间文件被改动
    （变长/变短/出现词表外字符）明确报错。抽 batch 的随机数
    消费与下标分布与全量读取完全相同：同文本/同种子/同步数下
    loss、生成文本、checkpoint 与续训轨迹逐元素一致，旧
    checkpoint 可直接流式续训（词表核对结果相同）。
    chunk_chars：分块字符数（正整数，默认 DEFAULT_CHUNK_CHARS，
    只在 stream 时可给，单独给明确报错）。generate_only 时
    stream 同样生效（流式扫描 text 核对词表，仍须给 text）。

    generate_only：仅生成模式，须给 resume 指定 checkpoint，
    加载后只生成、不训练（见 generate_from_checkpoint）；与
    steps / checkpoint / checkpoint_every / checkpoint_keep /
    fast 冲突时明确报错，不静默忽略。此时 seed 未给则恢复
    checkpoint 的随机数状态，给定则用它生成。temperature 为
    生成温度（正有限数，默认 0.8，训练模式同样生效），
    gen_tokens 为生成字符数（非负整数，默认 300）。

    返回 dict：start_step / end_step / losses（本次每步，
    仅生成时为空）/ generated / checkpoint / resumed_from /
    checkpoint_every / periodic_checkpoints
    （[{"step": 步数, "path": 路径}, ...]）/ checkpoint_keep /
    pruned_checkpoints（本次按保留策略删除的同格式清单）/
    generate_only / gen_tokens / temperature / stream /
    chunk_chars（生效值，非流式时为 None）；仅生成时另含
    model / prompt / vocab。seed 未给时训练模式按 0 处理
    （与旧默认一致）。
    """
    # 流式编码的临时 memmap 由 stack 托管：正常返回、报错中止
    # 都保证关闭并删除临时文件，不残留
    with contextlib.ExitStack() as stack:
        return _demo_gpt_impl(
            stack, fast=fast, text=text, prompt=prompt, steps=steps,
            checkpoint=checkpoint, resume=resume, seed=seed,
            gen_tokens=gen_tokens, checkpoint_every=checkpoint_every,
            generate_only=generate_only, temperature=temperature,
            checkpoint_keep=checkpoint_keep, stream=stream,
            chunk_chars=chunk_chars)


def _demo_gpt_impl(stack, fast=False, text=None, prompt=None, steps=None,
                   checkpoint=None, resume=None, seed=None,
                   gen_tokens=300, checkpoint_every=None,
                   generate_only=False, temperature=0.8,
                   checkpoint_keep=None, stream=False, chunk_chars=None):
    # checkpoint 模块反过来 import 本模块的 GPT，须延迟导入防循环
    from .checkpoint import (CheckpointError, inspect_checkpoint,
                             load_checkpoint, periodic_checkpoint_path,
                             prune_periodic_checkpoints, save_checkpoint)

    if steps is not None and (not isinstance(steps, int)
                              or isinstance(steps, bool) or steps < 1):
        raise ValueError(f"steps 必须是正整数，实际 {steps!r}")
    _validate_generation_params(seed, gen_tokens, temperature)
    chunk_chars = _validate_stream_params(stream, text, chunk_chars)
    if prompt is not None and (not isinstance(prompt, str) or not prompt):
        raise ValueError(f"prompt 必须是非空字符串，实际 {prompt!r}")
    if generate_only:
        conflicts = [name for name, given in
                     (("steps", steps is not None),
                      ("checkpoint", bool(checkpoint)),
                      ("checkpoint_every", checkpoint_every is not None),
                      ("checkpoint_keep", checkpoint_keep is not None),
                      ("fast", bool(fast))) if given]
        if conflicts:
            raise ValueError(
                f"generate_only（仅生成）与 {conflicts} 冲突："
                "仅生成不训练、不写 checkpoint，请去掉这些参数")
        if not resume:
            raise ValueError(
                "generate_only（仅生成）须给 resume 指定要加载的 "
                "checkpoint 路径")
        result = generate_from_checkpoint(
            resume, text=text, prompt=prompt, seed=seed,
            gen_tokens=gen_tokens, temperature=temperature,
            stream=stream, chunk_chars=chunk_chars)
        step = result["step"]
        return {"start_step": step, "end_step": step, "losses": [],
                "generated": result["generated"], "checkpoint": None,
                "resumed_from": resume, "checkpoint_every": None,
                "periodic_checkpoints": [], "checkpoint_keep": None,
                "pruned_checkpoints": [], "generate_only": True,
                "gen_tokens": gen_tokens, "temperature": temperature,
                "stream": stream, "chunk_chars": chunk_chars,
                "model": result["model"], "prompt": result["prompt"],
                "vocab": result["vocab"]}
    seed = 0 if seed is None else seed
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
    if checkpoint_keep is not None:
        if not isinstance(checkpoint_keep, int) \
                or isinstance(checkpoint_keep, bool) \
                or checkpoint_keep < 1:
            raise ValueError(
                f"checkpoint_keep 必须是正整数（保留最近 "
                f"checkpoint_keep 个周期档案），实际 {checkpoint_keep!r}")
        if not checkpoint:
            raise ValueError(
                "checkpoint_keep 须同时给 checkpoint 作为基础路径"
                "（周期档案由它派生命名）")
    pruned_checkpoints = []

    def _prune_periodic():
        # 保留策略清理：删除失败抛 CheckpointError 明确中止，
        # 不静默忽略（见 checkpoint_keep 说明）
        if checkpoint_keep is None:
            return
        for item in prune_periodic_checkpoints(checkpoint,
                                               checkpoint_keep):
            pruned_checkpoints.append(item)
            print(f"周期 checkpoint 保留策略: 已删除旧档案 "
                  f"{item['path']} (步数 {item['step']}, "
                  f"保留最近 {checkpoint_keep} 个)")

    print("=== mini-GPT: 字符级 Transformer ===")
    if text and stream:
        # 第一遍流式扫描只拿词表/长度/开头；编码（第二遍）推迟到
        # 词表核对与周期存档预检都通过、真正开训前，见下方
        chars, corpus_len, corpus_head = scan_text_corpus(
            text, chunk_chars)
        stoi = {c: i for i, c in enumerate(chars)}
        data = None
    else:
        if text:
            with open(text, encoding="utf-8") as f:
                corpus = f.read()
        else:
            corpus = CORPUS
        chars = sorted(set(corpus))
        stoi = {c: i for i, c in enumerate(chars)}
        corpus_len, corpus_head = len(corpus), corpus[:17]
        data = np.array([stoi[c] for c in corpus])
    V, B = len(chars), 16
    steps = steps if steps is not None else (500 if fast else 1000)
    # prompt 在训练开始前定版并校验: 含词表外字符明确报错,
    # 与仅生成模式一致, 不静默删字 (旧行为训练完才把 prompt
    # 删改成另一个开头, 全词表外时甚至悄悄换成语料开头)
    if prompt is None:
        prompt = corpus_head if text else "A neural network "
        if not set(prompt) <= set(stoi):
            prompt = corpus_head
    unknown = sorted(set(prompt) - set(stoi))
    if unknown:
        raise ValueError(
            f"prompt 含词表外字符 {unknown}，拒绝静默删字后生成；"
            "请换用语料词表内的字符（或先把这些字符加入语料）")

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
        if corpus_len < 4 * T:
            raise CheckpointError(
                f"语料太短 ({corpus_len} 字符)，checkpoint 的 "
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
        if corpus_len < 4 * T:
            raise SystemExit(f"文本太短 ({corpus_len} 字符), 至少需要 {4 * T} 字符")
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
    if data is None:
        # 第二遍流式编码进临时 memmap（stack 保证退出时删除）；
        # 到这里词表/长度/周期文件预检都已通过，不白编码
        data = stack.enter_context(
            _encoded_corpus_memmap(text, stoi, corpus_len, chunk_chars))
    print(f"语料 {corpus_len} 字符, 词表 {V}, 参数量 {sum(p.data.size for p in model.params):,}, 训练 {steps} 步 (步数 {start_step + 1}-{end_step})"
          f"{'（流式分块读取，编码存临时 memmap，全文不进内存）' if stream else ''}")
    t0 = time.time()
    for step in range(start_step + 1, end_step + 1):
        ix = rng.integers(0, len(data) - T - 1, B)
        # astype 只作用于 batch（流式时 memmap 切片是 uint8/16/32，
        # 转 int64 与全量读取的 data dtype 一致；非流式时无拷贝）
        xb = np.stack([data[i:i + T] for i in ix]).astype(np.int64, copy=False)
        yb = np.stack([data[i + 1:i + T + 1] for i in ix]).astype(np.int64, copy=False)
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
            _prune_periodic()
        if step == start_step + 1 or step % 100 == 0 or step == end_step:
            print(f"step {step:4d}  loss {losses[-1]:.3f}  ({time.time() - t0:.0f}s)")
    print("loss 曲线:", sparkline(losses[::max(1, steps // 50)]))
    if checkpoint:
        save_checkpoint(model, checkpoint, optimizer=opt, vocab=chars,
                        step=end_step, rng=rng)
        print(f"checkpoint 已保存到 {checkpoint} (步数 {end_step}, "
              f"含 Adam 状态/词表映射/随机数状态; "
              f"用 --resume {checkpoint} 继续训练)")
        # 结束清理：覆盖不带 checkpoint_every、或本次未触发周期
        # 存档时既有档案超额的情况（带周期存档时此处通常无事可删）
        _prune_periodic()
    out = model.generate([stoi[c] for c in prompt], gen_tokens,
                         temperature=temperature, seed=rng)
    generated = "".join(chars[i] for i in out)
    print(f"\n--- 模型生成的文字 (提示词: {prompt!r}) ---")
    print(generated)
    print("\n注: 默认语料只有约 2KB, 模型会记住大部分原文; 用 --text 换成更长的文本, 效果更像'创作'.")
    return {"start_step": start_step, "end_step": end_step,
            "losses": losses, "generated": generated,
            "checkpoint": checkpoint, "resumed_from": resume,
            "checkpoint_every": checkpoint_every,
            "periodic_checkpoints": periodic_checkpoints,
            "checkpoint_keep": checkpoint_keep,
            "pruned_checkpoints": pruned_checkpoints,
            "generate_only": False, "gen_tokens": gen_tokens,
            "temperature": temperature, "stream": stream,
            "chunk_chars": chunk_chars}
