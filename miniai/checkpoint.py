"""模型权重与训练 checkpoint 保存/加载：带版本与形状校验的 .npz 格式。

覆盖 MLP / CNN / GPT 以及可单独使用的 Dense / LayerNorm / Block。
CartPole 是物理仿真（无可学习权重）、kmeans 是函数而非模型类，
不在覆盖范围内；RL 的策略网络本身是 MLP，可直接保存。

文件格式：
- version 1（save_weights 写出）：只有权重。``__meta__`` 是 0 维
  Unicode 数组，内容是 JSON 字符串，含 format / version /
  model_type / config，以及每个参数的 name / shape / dtype 清单；
  ``p.<参数名>`` 每参数一个 float64 数组。
- version 2（save_checkpoint 写出）：权重之外再含训练续训状态——
  Adam 的 m / v（``o.m.<参数名>`` / ``o.v.<参数名>`` 数组）与
  t、lr / b1 / b2 / eps（极端大梯度下 m / v 存的是缩放单位的
  值，此时另含逐参数 scales；常规量级无此字段、与旧格式一致），
  GPT 词表映射（token 列表，顺序即 id），
  训练步数 step，以及 NumPy Generator 的随机数状态。任一项可为
  null（保存时未提供），但加载时若调用方要求恢复某项而文件里
  没有，会明确抛 CheckpointError，绝不假装恢复成功。

旧 version 1 文件可被全部加载函数兼容读取（权重部分）；用
load_checkpoint 向 v1 文件要求恢复优化器 / 随机数 / 词表则明确
报错（迁移提示），不静默错位。高于当前支持范围的版本同样拒绝。

加载时先把版本、模型类型、config、参数集合（缺失/多余/重复）、
每个参数的形状与 dtype、优化器状态与词表全部校验通过，才一次性
写入模型 / 优化器 / 随机数发生器；任一不匹配都抛
CheckpointError，目标对象保持原样，不做 dtype 转换。
"""
import json
import math
import os
import stat
import tempfile
import zipfile

import numpy as np

from .cnn import CNN
from .gpt import Block, GPT
from .nn import Adam, Dense, LayerNorm, MLP

FORMAT_NAME = "mini-ai-weights"
FORMAT_VERSION = 1          # save_weights 写出的纯权重格式版本
CHECKPOINT_VERSION = 2      # save_checkpoint 写出的训练 checkpoint 版本
SUPPORTED_VERSIONS = (1, 2)
_META_KEY = "__meta__"
_PARAM_PREFIX = "p."
_OPT_M_PREFIX = "o.m."
_OPT_V_PREFIX = "o.v."
_BASE_META_KEYS = {"format", "version", "model_type", "config", "params"}
_CHECKPOINT_META_KEYS = {"optimizer", "vocab", "step", "rng_state"}
_BIT_GENERATORS = {cls.__name__: cls for cls in (
    np.random.PCG64, np.random.PCG64DXSM, np.random.MT19937,
    np.random.Philox, np.random.SFC64)}


class CheckpointError(ValueError):
    """权重文件与模型不匹配或文件损坏时抛出（ValueError 子类）。"""


# ====================================================================
# 参数命名与 config 提取
# ====================================================================
def _mlp_named(mlp, prefix=""):
    named = {}
    for k in range(len(mlp.params) // 2):
        named[f"{prefix}layers.{k}.weight"] = mlp.params[2 * k]
        named[f"{prefix}layers.{k}.bias"] = mlp.params[2 * k + 1]
    return named


def _dense_named(dense, prefix=""):
    return {f"{prefix}weight": dense.w, f"{prefix}bias": dense.b}


def _ln_named(ln, prefix=""):
    return {f"{prefix}g": ln.g, f"{prefix}b": ln.b}


def _block_named(block, prefix=""):
    named = {}
    named.update(_ln_named(block.ln1, f"{prefix}ln1."))
    named.update(_ln_named(block.ln2, f"{prefix}ln2."))
    named.update(_dense_named(block.qkv, f"{prefix}qkv."))
    named.update(_dense_named(block.proj, f"{prefix}proj."))
    named.update(_dense_named(block.fc1, f"{prefix}fc1."))
    named.update(_dense_named(block.fc2, f"{prefix}fc2."))
    return named


def named_parameters(model):
    """返回 {参数名: Tensor}（顺序稳定）；不支持的模型抛 TypeError。"""
    if isinstance(model, MLP):
        return _mlp_named(model)
    if isinstance(model, CNN):
        named = {"conv1.weight": model.c1[0], "conv1.bias": model.c1[1],
                 "conv2.weight": model.c2[0], "conv2.bias": model.c2[1]}
        named.update(_mlp_named(model.head, "head."))
        return named
    if isinstance(model, GPT):
        named = {"wte": model.wte, "wpe": model.wpe}
        for i, block in enumerate(model.blocks):
            named.update(_block_named(block, f"blocks.{i}."))
        named.update(_ln_named(model.lnf, "lnf."))
        return named
    if isinstance(model, Block):
        return _block_named(model)
    if isinstance(model, Dense):
        return _dense_named(model)
    if isinstance(model, LayerNorm):
        return _ln_named(model)
    raise TypeError(
        f"不支持保存 {type(model).__name__} 的权重；"
        "支持 MLP / CNN / GPT / Block / Dense / LayerNorm")


def _model_type_and_config(model):
    """(model_type, config)：config 含重建模型与校验结构所需的全部信息。

    GPT 的 heads 不影响任何参数形状，却影响前向结果，
    所以 config 必须参与加载校验，不能只比形状。
    """
    if isinstance(model, MLP):
        sizes = [model.params[0].data.shape[0]] + [
            model.params[2 * k + 1].data.shape[1]
            for k in range(len(model.params) // 2)]
        return "MLP", {"sizes": sizes}
    if isinstance(model, CNN):
        return "CNN", {"size": model.size}
    if isinstance(model, GPT):
        return "GPT", {"vocab": model.vocab, "block": model.block,
                       "d": model.wte.data.shape[1],
                       "heads": model.blocks[0].h,
                       "layers": len(model.blocks)}
    if isinstance(model, Block):
        return "Block", {"d": model.ln1.d, "heads": model.h}
    if isinstance(model, Dense):
        return "Dense", {"in_features": model.w.data.shape[0],
                         "out_features": model.w.data.shape[1]}
    if isinstance(model, LayerNorm):
        return "LayerNorm", {"d": model.d}
    raise TypeError(
        f"不支持保存 {type(model).__name__} 的权重；"
        "支持 MLP / CNN / GPT / Block / Dense / LayerNorm")


def _build_model(model_type, config):
    """按 config 新建模型实例（随机初始化，随后被权重覆盖）。"""
    try:
        if model_type == "MLP":
            return MLP(config["sizes"], seed=0)
        if model_type == "CNN":
            return CNN(seed=0, size=config["size"])
        if model_type == "GPT":
            return GPT(config["vocab"], block=config["block"], d=config["d"],
                       heads=config["heads"], layers=config["layers"], seed=0)
        if model_type == "Block":
            return Block(config["d"], config["heads"], np.random.default_rng(0))
        if model_type == "Dense":
            return Dense(config["in_features"], config["out_features"],
                         np.random.default_rng(0))
        if model_type == "LayerNorm":
            return LayerNorm(config["d"])
    except (KeyError, TypeError, ValueError) as e:
        raise CheckpointError(
            f"权重文件 config 无法重建 {model_type}: {config!r} ({e})") from e
    raise CheckpointError(f"权重文件 model_type 不受支持: {model_type!r}")


# ====================================================================
# 保存
# ====================================================================
def _weight_arrays(model):
    """校验权重并组装 (named, model_type, config, arrays, manifest)。"""
    named = named_parameters(model)
    model_type, config = _model_type_and_config(model)
    arrays = {}
    manifest = []
    for name, tensor in named.items():
        data = np.asarray(tensor.data)
        if data.dtype != np.float64:
            raise CheckpointError(
                f"参数 {name} dtype 应为 float64，实际 {data.dtype}")
        if not np.all(np.isfinite(data)):
            raise CheckpointError(f"参数 {name} 含 NaN/Inf，拒绝保存")
        arrays[_PARAM_PREFIX + name] = data
        manifest.append({"name": name, "shape": list(data.shape),
                         "dtype": str(data.dtype)})
    return named, model_type, config, arrays, manifest


def _atomic_write_npz(path, arrays, overwrite=True):
    """先写同目录临时文件再原子落位；父目录不存在时自动创建。

    路径原样使用，不自动加 .npz 后缀。返回实际写入的路径字符串。
    overwrite=False 时用硬链接落位：目标已存在（含预检之后才被
    别的进程创建）抛 FileExistsError 且原文件原样保留，绝不覆盖；
    临时文件与目标同目录，硬链接不跨文件系统。
    """
    path = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".mini-ai-weights-",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:  # 传文件对象，np.savez 不会改后缀
            np.savez(f, **arrays)
        if overwrite:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)  # 已存在则 FileExistsError，不覆盖
            os.unlink(tmp)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def periodic_checkpoint_path(path, step):
    """周期存档的派生文件名：<stem>.step<六位步数><ext>。

    如 ckpt.npz 第 4 步 -> ckpt.step000004.npz；无扩展名则直接
    追加（ckpt -> ckpt.step000004）；步数超过六位不截断。不同
    步数文件名互不相同，周期档案互不覆盖。step 须为正整数。
    """
    if not _is_int(step) or step < 1:
        raise ValueError(f"step 必须是正整数，实际 {step!r}")
    path = os.fspath(path)
    if not isinstance(path, str) or not path:
        raise ValueError(f"checkpoint 路径必须是非空字符串，实际 {path!r}")
    root, ext = os.path.splitext(path)
    return f"{root}.step{step:06d}{ext}"


def _periodic_step_of_name(stem, ext, name):
    """name 是 stem/ext 派生的规范周期文件名时返回其步数，否则 None。

    规范形式与 periodic_checkpoint_path 生成的完全一致：
    <stem>.step<六位零填充步数><ext>（步数超六位不截断、至少 1）。
    ckpt.step2.npz（未零填充）、ckpt.step000000.npz（步数 0）、
    带额外后缀或换了 stem/ext 的名字都不是本工具生成的周期档案。
    """
    prefix = f"{stem}.step"
    if not name.startswith(prefix):
        return None
    rest = name[len(prefix):]
    if ext:
        if not rest.endswith(ext):
            return None
        digits = rest[:-len(ext)]
    else:
        digits = rest
    if len(digits) < 6 or not digits.isascii() or not digits.isdigit():
        return None
    step = int(digits)
    if step < 1 or f"{step:06d}" != digits:
        return None
    return step


def list_periodic_checkpoints(path):
    """列出基础路径 path 的周期档案，按步数升序返回。

    只看 path 所在目录（不递归），只认规范命名
    <stem>.step<六位步数><ext> 且为普通文件的条目：最终
    checkpoint 本身、其他 stem/ext 的文件、未零填充的名字、
    同名目录与符号链接都不算周期档案。返回
    [{"step": 步数, "path": 路径}, ...]，路径与 path 同为
    相对或绝对形式。目录不存在时返回 []（尚无任何档案）；
    目录不可读等其他 OSError 原样抛出，不假装没有档案。
    """
    path = os.fspath(path)
    if not isinstance(path, str) or not path:
        raise ValueError(f"checkpoint 路径必须是非空字符串，实际 {path!r}")
    directory = os.path.dirname(path)
    stem, ext = os.path.splitext(os.path.basename(path))
    if not stem:
        raise ValueError(f"checkpoint 路径缺少文件名，实际 {path!r}")
    try:
        names = os.listdir(directory or ".")
    except FileNotFoundError:
        return []
    found = []
    for name in names:
        step = _periodic_step_of_name(stem, ext, name)
        if step is None:
            continue
        candidate = os.path.join(directory, name) if directory else name
        try:
            mode = os.lstat(candidate).st_mode
        except FileNotFoundError:
            continue  # 列目录后已被别的进程删掉
        if not stat.S_ISREG(mode):
            continue  # 符号链接/目录等不是档案文件，绝不动它
        found.append({"step": step, "path": candidate})
    found.sort(key=lambda item: item["step"])
    return found


def prune_periodic_checkpoints(path, keep):
    """周期档案保留策略：只保留步数最大的 keep 个，删除其余。

    keep 必须是正整数（至少保留 1 个，不提供「删光」语义）。
    删除对象严格限于 list_periodic_checkpoints 认定的规范命名
    普通文件（同目录、不递归、不跟随符号链接），最终 checkpoint
    与其他任何文件都不会被删；删除前逐个复核仍是普通文件。
    按步数而非修改时间判定新旧（复制/触碰文件不改变保留结果）。
    注意这是按命名规则判定、不校验文件内容：不要把其他文件
    存成 <stem>.step<六位步数><ext> 的名字。

    返回已删除的 [{"step": 步数, "path": 路径}, ...]（步数升序）。
    个别文件删除失败时继续尝试其余文件，最后抛 CheckpointError
    列明失败路径与原因及已删除清单，不静默吞掉；文件在删除前
    已被别的进程删掉视为目标达成，不报错。
    """
    if not _is_int(keep) or keep < 1:
        raise ValueError(
            f"keep 必须是正整数（保留最近 keep 个周期档案），实际 {keep!r}")
    archives = list_periodic_checkpoints(path)
    excess = archives[:-keep] if len(archives) > keep else []
    base_abs = os.path.abspath(os.fspath(path))
    deleted, failures = [], []
    for item in excess:
        candidate = item["path"]
        if os.path.abspath(candidate) == base_abs:
            continue  # 绝不删基础路径本身（命名规则下本就不会命中）
        try:
            if not stat.S_ISREG(os.lstat(candidate).st_mode):
                failures.append((candidate, "已不是普通文件，未删除"))
                continue
            os.unlink(candidate)
        except FileNotFoundError:
            continue  # 已被别的进程删掉，目标达成
        except OSError as e:
            failures.append((candidate, str(e)))
        else:
            deleted.append(item)
    if failures:
        detail = "; ".join(f"{p}: {why}" for p, why in failures)
        raise CheckpointError(
            f"周期 checkpoint 保留策略删除失败（保留最近 {keep} 个）: "
            f"{detail}；已删除 {[d['path'] for d in deleted]}；"
            "未删除的文件仍在原处，请处理后重跑或手动清理")
    return deleted


def save_weights(model, path):
    """把模型权重保存到 path（version 1 纯权重格式）。

    中途失败不会留下半个文件；参数含 NaN/Inf 时拒绝保存。
    只存权重，不含优化器 / 词表 / 训练进度；需要断点续训用
    save_checkpoint。返回实际写入的路径字符串。
    """
    _, model_type, config, arrays, manifest = _weight_arrays(model)
    meta = {"format": FORMAT_NAME, "version": FORMAT_VERSION,
            "model_type": model_type, "config": config, "params": manifest}
    arrays[_META_KEY] = np.array(json.dumps(meta, ensure_ascii=False))
    return _atomic_write_npz(path, arrays)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_vocab(vocab, vocab_size):
    """校验词表映射并返回 list；顺序即 token id，绝不重排。"""
    if isinstance(vocab, str) or not isinstance(vocab, (list, tuple)):
        raise TypeError(
            f"vocab 应为 token 字符串的 list/tuple（顺序即 id），"
            f"实际 {type(vocab).__name__}")
    vocab = list(vocab)
    if len(vocab) != vocab_size:
        raise CheckpointError(
            f"vocab 长度应等于模型词表大小 {vocab_size}，实际 {len(vocab)}")
    if any(not isinstance(tok, str) or not tok for tok in vocab):
        raise CheckpointError(f"vocab 每项应为非空字符串，实际 {vocab!r}")
    if len(set(vocab)) != len(vocab):
        raise CheckpointError(f"vocab 含重复 token，映射不唯一: {vocab!r}")
    return vocab


def _optimizer_param_names(optimizer, named):
    """按 Tensor 对象身份把优化器参数映射到参数名。

    优化器参数顺序可以与 named_parameters 不同（GPT 的
    model.params 顺序就不同），但每个参数必须确实属于该模型、
    且不重复；否则保存/恢复都会静默错位，直接拒绝。
    """
    by_id = {id(tensor): name for name, tensor in named.items()}
    names = []
    for tensor in optimizer.p:
        name = by_id.get(id(tensor))
        if name is None:
            raise CheckpointError(
                "优化器含不属于该模型的参数，无法按名保存/恢复状态")
        if name in names:
            raise CheckpointError(f"优化器参数重复: {name}")
        names.append(name)
    return names


def _check_adam_hyperparams(lr, b1, b2, eps):
    """与 Adam.__init__ 相同的约束（保存/加载时状态可能已被改坏）。"""
    for name, value in (("lr", lr), ("b1", b1), ("b2", b2), ("eps", eps)):
        if isinstance(value, bool) \
                or not isinstance(value, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(value)):
            raise CheckpointError(
                f"Adam {name} 应为有限数，实际 {value!r}")
    if lr < 0:
        raise CheckpointError(f"Adam lr 必须是非负有限数，实际 {lr!r}")
    if not (0 <= b1 < 1) or not (0 <= b2 < 1):
        raise CheckpointError(
            f"Adam b1/b2 必须在 [0, 1) 内，实际 b1={b1!r} b2={b2!r}")
    if eps <= 0:
        raise CheckpointError(f"Adam eps 必须是正有限数，实际 {eps!r}")


def _check_adam_arrays(names, m_arrays, v_arrays, shapes, t):
    """校验 m/v 数组集合：形状/dtype/有限性、v>=0、t=0 时必为零。"""
    for label, arrays in (("m", m_arrays), ("v", v_arrays)):
        missing = sorted(set(names) - set(arrays))
        extra = sorted(set(arrays) - set(names))
        if missing:
            raise CheckpointError(f"Adam {label} 缺失参数状态: {missing}")
        if extra:
            raise CheckpointError(f"Adam {label} 含多余参数状态: {extra}")
        for name in names:
            arr = arrays[name]
            if list(arr.shape) != list(shapes[name]):
                raise CheckpointError(
                    f"Adam {label}[{name}] 形状应为 {list(shapes[name])}，"
                    f"实际 {list(arr.shape)}")
            if arr.dtype != np.float64:
                raise CheckpointError(
                    f"Adam {label}[{name}] dtype 应为 float64，"
                    f"实际 {arr.dtype}；不做静默转换")
            if not np.all(np.isfinite(arr)):
                raise CheckpointError(f"Adam {label}[{name}] 含 NaN/Inf")
    for name in names:
        if np.any(v_arrays[name] < 0):
            raise CheckpointError(
                f"Adam v[{name}] 含负数（二阶矩估计不可能为负），状态已损坏")
        if t == 0 and (np.any(m_arrays[name] != 0)
                       or np.any(v_arrays[name] != 0)):
            raise CheckpointError(
                f"Adam t=0 但 m/v[{name}] 非零，状态自相矛盾，拒绝")


def _check_adam_scales(scales, count, t):
    """校验逐参数梯度单位缩放：与 params 等长、有限且 >= 1。

    scale 只在 step 遇到极端大梯度时才放大（见 Adam.step），
    故 t=0 时必须全为 1；旧 checkpoint 没有该字段，按全 1 处理。
    """
    if not isinstance(scales, list) or len(scales) != count:
        raise CheckpointError(
            f"Adam scales 应为与 params 等长（{count}）的列表，"
            f"实际 {scales!r}")
    for s in scales:
        if isinstance(s, bool) \
                or not isinstance(s, (int, float)) \
                or not math.isfinite(s) or s < 1:
            raise CheckpointError(
                f"Adam scale 应为 >= 1 的有限数，实际 {s!r}")
        if t == 0 and s != 1:
            raise CheckpointError(
                "Adam t=0 但 scale 非 1，状态自相矛盾，拒绝")
    return [float(s) for s in scales]


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _validate_rng_state(state):
    """校验随机数状态 dict 可被对应 BitGenerator 完整接受。

    先在临时 Generator 上试装，再把装载后的状态重新序列化与输入
    比对：未知字段被静默忽略、数值被截断等情况都会被发现。
    """
    if not isinstance(state, dict) \
            or not isinstance(state.get("bit_generator"), str):
        raise CheckpointError(f"rng_state 格式错误: {state!r}")
    cls = _BIT_GENERATORS.get(state["bit_generator"])
    if cls is None:
        raise CheckpointError(
            f"rng_state bit_generator 不受支持: {state['bit_generator']!r}，"
            f"支持 {sorted(_BIT_GENERATORS)}")
    scratch = np.random.Generator(cls())
    try:
        scratch.bit_generator.state = json.loads(json.dumps(state))
    except Exception as e:  # numpy 对坏状态抛 ValueError/TypeError/KeyError 等
        raise CheckpointError(f"rng_state 无法恢复: {e}") from e
    if _jsonable(scratch.bit_generator.state) != _jsonable(state):
        raise CheckpointError(
            "rng_state 含无法完整恢复的字段或数值，拒绝静默忽略")
    return state


def save_checkpoint(model, path, optimizer=None, vocab=None, step=None,
                    rng=None, overwrite=True):
    """保存训练 checkpoint（version 2），供断点续训。

    optimizer：绑定该模型参数的 Adam（可只覆盖部分参数，但每个
    参数必须属于该模型且不重复）；保存 m / v / t 与
    lr / b1 / b2 / eps。vocab：仅 GPT，token 字符串列表，顺序即
    id（如 sorted(set(corpus))），长度须等于模型词表大小。
    step：训练步数（非负整数）。rng：训练中抽 batch 用的
    np.random.Generator，保存其完整状态。未提供的项存为 null；
    加载时要求恢复 null 项会明确报错。overwrite=False 时目标已
    存在抛 FileExistsError 且不覆盖（周期存档用）。返回写入的
    路径字符串。保存只读取 rng 状态、不消费随机数。
    """
    named, model_type, config, arrays, manifest = _weight_arrays(model)

    optimizer_meta = None
    if optimizer is not None:
        if not isinstance(optimizer, Adam):
            raise TypeError(
                f"optimizer 应为 Adam，实际 {type(optimizer).__name__}")
        names = _optimizer_param_names(optimizer, named)
        if len(optimizer.m) != len(names) or len(optimizer.v) != len(names):
            raise CheckpointError(
                f"Adam m/v 长度应与参数数 {len(names)} 一致，实际 "
                f"{len(optimizer.m)}/{len(optimizer.v)}")
        if not _is_int(optimizer.t) and not isinstance(
                optimizer.t, np.integer):
            raise CheckpointError(f"Adam t 应为整数，实际 {optimizer.t!r}")
        t = int(optimizer.t)
        if t < 0:
            raise CheckpointError(f"Adam t 不能为负，实际 {t}")
        _check_adam_hyperparams(optimizer.lr, optimizer.b1,
                                optimizer.b2, optimizer.eps)
        m_arrays = {name: np.asarray(arr)
                    for name, arr in zip(names, optimizer.m)}
        v_arrays = {name: np.asarray(arr)
                    for name, arr in zip(names, optimizer.v)}
        _check_adam_arrays(names, m_arrays, v_arrays,
                           {n: named[n].data.shape for n in names}, t)
        raw_scales = getattr(optimizer, "scale", None)
        if not isinstance(raw_scales, (list, tuple)):
            raise CheckpointError(
                f"Adam scale 应为与参数等长的列表，实际 {raw_scales!r}")
        # JSON 往返后校验，确保写出的值一定能原样读回
        scales = _check_adam_scales(
            json.loads(json.dumps(_jsonable(list(raw_scales)))),
            len(names), t)
        for name in names:
            arrays[_OPT_M_PREFIX + name] = m_arrays[name]
            arrays[_OPT_V_PREFIX + name] = v_arrays[name]
        optimizer_meta = {
            "type": "Adam", "lr": float(optimizer.lr),
            "b1": float(optimizer.b1), "b2": float(optimizer.b2),
            "eps": float(optimizer.eps), "t": t, "params": names}
        if any(s != 1.0 for s in scales):
            # m/v 是缩放单位下的值，scale 必须随文件走，否则
            # 恢复后后续梯度会按错误单位累积；全 1 时不写该
            # 字段，常规 checkpoint 与旧格式完全一致
            optimizer_meta["scales"] = scales

    vocab_meta = None
    if vocab is not None:
        if model_type != "GPT":
            raise CheckpointError(
                f"vocab 只适用于 GPT，目标模型是 {model_type}")
        vocab_meta = _validate_vocab(vocab, config["vocab"])

    if step is not None:
        if not _is_int(step) and not isinstance(step, np.integer):
            raise TypeError(f"step 应为非负整数，实际 {step!r}")
        step = int(step)
        if step < 0:
            raise CheckpointError(f"step 不能为负，实际 {step}")

    rng_meta = None
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError(
                f"rng 应为 np.random.Generator，实际 {type(rng).__name__}")
        # 先 JSON 往返再校验，确保写出的状态一定能原样读回恢复
        rng_meta = _validate_rng_state(
            json.loads(json.dumps(_jsonable(rng.bit_generator.state))))

    meta = {"format": FORMAT_NAME, "version": CHECKPOINT_VERSION,
            "model_type": model_type, "config": config, "params": manifest,
            "optimizer": optimizer_meta, "vocab": vocab_meta,
            "step": step, "rng_state": rng_meta}
    arrays[_META_KEY] = np.array(json.dumps(meta, ensure_ascii=False))
    return _atomic_write_npz(path, arrays, overwrite=overwrite)


# ====================================================================
# 读取与校验
# ====================================================================
def _read_checkpoint(path):
    """读文件并校验元数据本身，返回 (meta, 权重数组, Adam m/v 数组)。

    只校验文件内部一致性（版本/清单/形状/dtype/有限性，以及
    version 2 的优化器/词表/step/rng_state）；与目标模型的匹配
    在 load_weights / load_checkpoint 里校验。
    文件不存在时 FileNotFoundError 原样抛出，不伪装成格式错误。
    """
    path = os.fspath(path)
    try:
        with np.load(path, allow_pickle=False) as z:
            raw = {key: z[key] for key in z.files}
    except FileNotFoundError:
        raise
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as e:
        raise CheckpointError(f"权重文件损坏或不是 .npz: {path} ({e})") from e

    if _META_KEY not in raw:
        raise CheckpointError(f"权重文件缺失元数据 {_META_KEY}: {path}")
    meta_arr = raw.pop(_META_KEY)
    if meta_arr.shape != () or meta_arr.dtype.kind not in "US":
        raise CheckpointError("权重文件元数据格式错误：应为 0 维字符串")
    try:
        meta = json.loads(str(meta_arr))
    except (ValueError, TypeError) as e:
        raise CheckpointError(f"权重文件元数据不是合法 JSON: {e}") from e
    if not isinstance(meta, dict):
        raise CheckpointError("权重文件元数据格式错误：应为 JSON 对象")
    if meta.get("format") != FORMAT_NAME:
        raise CheckpointError(
            f"权重文件 format 不匹配：期望 {FORMAT_NAME!r}，"
            f"实际 {meta.get('format')!r}")
    version = meta.get("version")
    if not _is_int(version):
        raise CheckpointError(f"权重文件 version 应为整数，实际 {version!r}")
    if version not in SUPPORTED_VERSIONS:
        raise CheckpointError(
            f"权重文件版本不兼容：文件 version={version}，"
            f"当前支持 version={SUPPORTED_VERSIONS}")
    if not isinstance(meta.get("model_type"), str) \
            or not isinstance(meta.get("config"), dict) \
            or not isinstance(meta.get("params"), list):
        raise CheckpointError("权重文件元数据缺少 model_type/config/params")
    allowed_keys = _BASE_META_KEYS | (
        _CHECKPOINT_META_KEYS if version == CHECKPOINT_VERSION else set())
    unknown_keys = sorted(set(meta) - allowed_keys)
    if unknown_keys:
        raise CheckpointError(
            f"权重文件元数据含 version={version} 不认识的字段: "
            f"{unknown_keys}，拒绝静默忽略")
    if version == CHECKPOINT_VERSION:
        missing_keys = sorted(_CHECKPOINT_META_KEYS - set(meta))
        if missing_keys:
            raise CheckpointError(
                f"checkpoint 元数据缺少字段: {missing_keys}")

    manifest = {}
    for entry in meta["params"]:
        if not isinstance(entry, dict) \
                or not isinstance(entry.get("name"), str) \
                or not isinstance(entry.get("shape"), list) \
                or not all(isinstance(s, int) and not isinstance(s, bool)
                           and s >= 0 for s in entry["shape"]) \
                or not isinstance(entry.get("dtype"), str):
            raise CheckpointError(f"权重文件参数清单条目格式错误: {entry!r}")
        if entry["name"] in manifest:
            raise CheckpointError(
                f"权重文件参数清单有重复参数: {entry['name']}")
        manifest[entry["name"]] = entry

    arrays = {}
    opt_arrays = {"m": {}, "v": {}}
    for key, arr in raw.items():
        if key.startswith(_OPT_M_PREFIX):
            opt_arrays["m"][key[len(_OPT_M_PREFIX):]] = arr
        elif key.startswith(_OPT_V_PREFIX):
            opt_arrays["v"][key[len(_OPT_V_PREFIX):]] = arr
        elif key.startswith(_PARAM_PREFIX):
            arrays[key[len(_PARAM_PREFIX):]] = arr
        else:
            raise CheckpointError(f"权重文件含未知条目: {key}")
    missing = sorted(set(manifest) - set(arrays))
    extra = sorted(set(arrays) - set(manifest))
    if missing:
        raise CheckpointError(f"权重文件缺失参数数组: {missing}")
    if extra:
        raise CheckpointError(f"权重文件含清单外多余参数: {extra}")
    for name, entry in manifest.items():
        arr = arrays[name]
        if list(arr.shape) != entry["shape"]:
            raise CheckpointError(
                f"参数 {name} 形状与清单不一致：清单 {entry['shape']}，"
                f"实际 {list(arr.shape)}")
        if str(arr.dtype) != entry["dtype"]:
            raise CheckpointError(
                f"参数 {name} dtype 与清单不一致：清单 {entry['dtype']}，"
                f"实际 {arr.dtype}")
        if arr.dtype != np.float64:
            raise CheckpointError(
                f"参数 {name} dtype 应为 float64，实际 {arr.dtype}；"
                "不做静默转换")
        if not np.all(np.isfinite(arr)):
            raise CheckpointError(f"参数 {name} 含 NaN/Inf，拒绝加载")

    if version == FORMAT_VERSION:
        if opt_arrays["m"] or opt_arrays["v"]:
            raise CheckpointError(
                "version=1 权重文件不应含优化器状态数组，文件已损坏")
        return meta, arrays, opt_arrays

    _validate_checkpoint_meta(meta, manifest, opt_arrays)
    return meta, arrays, opt_arrays


def _validate_checkpoint_meta(meta, manifest, opt_arrays):
    """校验 version 2 的 optimizer / vocab / step / rng_state。"""
    optimizer = meta["optimizer"]
    if optimizer is None:
        if opt_arrays["m"] or opt_arrays["v"]:
            raise CheckpointError(
                "checkpoint 元数据 optimizer 为 null 却含 m/v 数组，"
                "文件已损坏")
    else:
        if not isinstance(optimizer, dict) or set(optimizer) not in (
                {"type", "lr", "b1", "b2", "eps", "t", "params"},
                {"type", "lr", "b1", "b2", "eps", "t", "params",
                 "scales"}):
            raise CheckpointError(
                f"checkpoint optimizer 元数据格式错误: {optimizer!r}")
        if optimizer["type"] != "Adam":
            raise CheckpointError(
                f"checkpoint 优化器类型不受支持: {optimizer['type']!r}")
        _check_adam_hyperparams(optimizer["lr"], optimizer["b1"],
                                optimizer["b2"], optimizer["eps"])
        if not _is_int(optimizer["t"]) or optimizer["t"] < 0:
            raise CheckpointError(
                f"Adam t 应为非负整数，实际 {optimizer['t']!r}")
        names = optimizer["params"]
        if not isinstance(names, list) \
                or any(not isinstance(n, str) for n in names) \
                or len(set(names)) != len(names):
            raise CheckpointError(
                f"Adam params 应为不重复的参数名列表，实际 {names!r}")
        unknown = sorted(set(names) - set(manifest))
        if unknown:
            raise CheckpointError(
                f"Adam 状态含模型不存在的参数: {unknown}")
        _check_adam_arrays(
            names, opt_arrays["m"], opt_arrays["v"],
            {n: manifest[n]["shape"] for n in names}, optimizer["t"])
        if "scales" in optimizer:
            _check_adam_scales(optimizer["scales"], len(names),
                               optimizer["t"])

    vocab = meta["vocab"]
    if vocab is not None:
        if meta["model_type"] != "GPT":
            raise CheckpointError(
                f"checkpoint 含 vocab 但模型类型是 {meta['model_type']}")
        vocab_size = meta["config"].get("vocab")
        if not _is_int(vocab_size):
            raise CheckpointError(
                f"GPT config vocab 应为整数，实际 {vocab_size!r}")
        if not isinstance(vocab, list):
            raise CheckpointError(
                f"checkpoint vocab 应为 token 列表或 null，实际 {vocab!r}")
        _validate_vocab(vocab, vocab_size)

    step = meta["step"]
    if step is not None and (not _is_int(step) or step < 0):
        raise CheckpointError(f"checkpoint step 应为非负整数或 null，"
                              f"实际 {step!r}")

    if meta["rng_state"] is not None:
        _validate_rng_state(meta["rng_state"])


def inspect_weights(path):
    """只读查看文件元数据（校验通过后返回其副本），不加载到模型。

    version 1 / 2 均可；version 2 的元数据还含 optimizer /
    vocab / step / rng_state。
    """
    meta, _, _ = _read_checkpoint(path)
    return json.loads(json.dumps(meta))


inspect_checkpoint = inspect_weights


def _check_model_match(model, meta, arrays):
    """校验文件与目标模型匹配（类型/config/参数集合/形状），返回 named。"""
    named = named_parameters(model)
    model_type, config = _model_type_and_config(model)
    if meta["model_type"] != model_type:
        raise CheckpointError(
            f"模型类型不匹配：文件是 {meta['model_type']}，"
            f"目标模型是 {model_type}")
    if meta["config"] != config:
        raise CheckpointError(
            f"模型结构 config 不匹配：文件 {meta['config']}，"
            f"目标模型 {config}")
    missing = sorted(set(named) - set(arrays))
    extra = sorted(set(arrays) - set(named))
    if missing:
        raise CheckpointError(f"权重文件缺失模型需要的参数: {missing}")
    if extra:
        raise CheckpointError(f"权重文件含模型不需要的多余参数: {extra}")
    for name, tensor in named.items():
        if arrays[name].shape != tensor.data.shape:
            raise CheckpointError(
                f"参数 {name} 形状不匹配：文件 {list(arrays[name].shape)}，"
                f"模型 {list(tensor.data.shape)}")
    return named


def _apply_weights(named, arrays):
    for name, tensor in named.items():
        tensor.data[...] = arrays[name]
        tensor.grad = None


def load_weights(model, path):
    """把权重加载进已有模型实例，返回该模型。

    version 1 纯权重与 version 2 checkpoint 均可，只取权重部分
    （优化器/词表等续训状态不恢复，需要时用 load_checkpoint）。
    全部校验通过后才写入；失败时模型参数与梯度保持原样。写入
    保留原 Tensor 对象，已绑定这些参数的优化器继续有效；
    梯度清零，避免旧梯度与新权重混用。
    """
    meta, arrays, _ = _read_checkpoint(path)
    named = _check_model_match(model, meta, arrays)
    _apply_weights(named, arrays)
    return model


def load_model(path):
    """按文件 config 新建模型并加载权重，直接返回可用模型。

    只恢复权重；version 2 文件里的优化器/词表/随机数状态需再用
    load_checkpoint 恢复到绑定该模型的 Adam / Generator 上。
    """
    meta, _, _ = _read_checkpoint(path)
    model = _build_model(meta["model_type"], meta["config"])
    return load_weights(model, path)


def load_checkpoint(path, model=None, optimizer=None, rng=None, vocab=None):
    """加载训练 checkpoint，恢复权重与续训状态，返回 info dict。

    model 为 None 时按文件 config 新建（此时 optimizer 必须为
    None，建好模型后再绑定 Adam 并二次调用本函数恢复优化器）。
    传入 optimizer / rng 表示要求恢复对应状态：文件里没有该状态
    （含旧 version 1 纯权重文件）时明确抛 CheckpointError，
    不假装续训成功。vocab 是调用方期望的词表映射：与文件不一致
    （包括同长度不同顺序）或文件未存词表时报错，防止 token id
    静默错位。恢复优化器会覆盖其 m / v / t 与 lr / b1 / b2 / eps
    为文件中的值；想改学习率请在加载后设置。

    全部校验通过后才一次性写入；失败时模型、优化器、rng 均
    保持原样。info 含 model / optimizer / version / model_type /
    config / step / vocab（token 列表或 None）/ stoi（映射或
    None）/ optimizer_restored / rng_restored，以及文件中的
    optimizer_state / rng_state 摘要（未要求恢复时也可自行处理）。
    """
    meta, arrays, opt_arrays = _read_checkpoint(path)
    if model is None:
        if optimizer is not None:
            raise CheckpointError(
                "model 为 None 时无法恢复优化器：优化器参数必须属于"
                "目标模型，请先建模型并绑定 Adam 再加载")
        model = _build_model(meta["model_type"], meta["config"])
    named = _check_model_match(model, meta, arrays)

    file_optimizer = meta.get("optimizer")
    optimizer_names = None
    if optimizer is not None:
        if not isinstance(optimizer, Adam):
            raise TypeError(
                f"optimizer 应为 Adam，实际 {type(optimizer).__name__}")
        if file_optimizer is None:
            raise CheckpointError(
                f"文件 version={meta['version']} 未保存优化器状态，"
                "无法恢复 Adam 续训；只加载权重请用 load_weights，"
                "或用 save_checkpoint 重新保存带优化器状态的 checkpoint")
        optimizer_names = _optimizer_param_names(optimizer, named)
        if set(optimizer_names) != set(file_optimizer["params"]):
            raise CheckpointError(
                f"优化器参数集合与文件不一致：文件 "
                f"{sorted(file_optimizer['params'])}，目标优化器 "
                f"{sorted(optimizer_names)}，拒绝部分恢复造成错位")
        if len(optimizer.m) != len(optimizer_names) \
                or len(optimizer.v) != len(optimizer_names):
            raise CheckpointError(
                "目标 Adam 的 m/v 长度与参数数不一致，状态已损坏")

    file_rng_state = meta.get("rng_state")
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError(
                f"rng 应为 np.random.Generator，实际 {type(rng).__name__}")
        if file_rng_state is None:
            raise CheckpointError(
                f"文件 version={meta['version']} 未保存随机数状态，"
                "无法恢复 rng；或用 save_checkpoint(..., rng=...) "
                "重新保存")
        if type(rng.bit_generator).__name__ != file_rng_state["bit_generator"]:
            raise CheckpointError(
                f"rng BitGenerator 不匹配：文件是 "
                f"{file_rng_state['bit_generator']}，目标是 "
                f"{type(rng.bit_generator).__name__}")

    file_vocab = meta.get("vocab")
    if vocab is not None:
        if meta["model_type"] != "GPT":
            raise CheckpointError(
                f"vocab 只适用于 GPT，文件模型类型是 {meta['model_type']}")
        expected = _validate_vocab(vocab, meta["config"]["vocab"])
        if file_vocab is None:
            raise CheckpointError(
                f"文件 version={meta['version']} 未保存词表映射，"
                "无法核对 vocab；或用 save_checkpoint(..., vocab=...) "
                "重新保存")
        if expected != file_vocab:
            raise CheckpointError(
                "词表映射与文件不一致（顺序即 token id），拒绝加载"
                "造成 id 错位")

    # 全部校验通过，一次性写入
    _apply_weights(named, arrays)
    if optimizer is not None:
        optimizer.m = [opt_arrays["m"][name].copy()
                       for name in optimizer_names]
        optimizer.v = [opt_arrays["v"][name].copy()
                       for name in optimizer_names]
        file_scales = dict(zip(
            file_optimizer["params"],
            file_optimizer.get(
                "scales", [1.0] * len(file_optimizer["params"]))))
        optimizer.scale = [float(file_scales[name])
                           for name in optimizer_names]
        optimizer.t = file_optimizer["t"]
        optimizer.lr = float(file_optimizer["lr"])
        optimizer.b1 = float(file_optimizer["b1"])
        optimizer.b2 = float(file_optimizer["b2"])
        optimizer.eps = float(file_optimizer["eps"])
    if rng is not None:
        rng.bit_generator.state = json.loads(json.dumps(file_rng_state))

    return {
        "model": model,
        "optimizer": optimizer,
        "version": meta["version"],
        "model_type": meta["model_type"],
        "config": json.loads(json.dumps(meta["config"])),
        "step": meta.get("step"),
        "vocab": list(file_vocab) if file_vocab is not None else None,
        "stoi": ({tok: i for i, tok in enumerate(file_vocab)}
                 if file_vocab is not None else None),
        "optimizer_restored": optimizer is not None,
        "rng_restored": rng is not None,
        "optimizer_state": json.loads(json.dumps(file_optimizer)),
        "rng_state": json.loads(json.dumps(file_rng_state)),
    }


# ====================================================================
# 演示
# ====================================================================
def demo_weights(fast=False, out=None):
    """训练一个小 MLP → 保存/加载权重 → 演示 checkpoint 断点续训。

    续训演示：训练一半存 checkpoint（含 Adam 状态与步数），
    一边不间断练完，一边加载到新实例继续练，比较最终参数差。
    """
    from .autograd import cross_entropy
    from .tools import make_spirals

    def train(model, opt, epochs):
        for _ in range(epochs):
            opt.zero_grad()
            cross_entropy(model(X), y).backward()
            opt.step()

    out = out or "mlp-weights.npz"
    X, y = make_spirals(300, seed=0)
    half = 75 if fast else 150
    model = MLP([2, 32, 3], seed=0)
    opt = Adam(model.params, lr=0.05)
    train(model, opt, half)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "mlp-checkpoint.npz")
        save_checkpoint(model, ckpt, optimizer=opt, step=half)
        train(model, opt, half)  # 不间断练完
        resumed = MLP([2, 32, 3], seed=99)
        resumed_opt = Adam(resumed.params, lr=0.001)  # 超参会被文件覆盖
        info = load_checkpoint(ckpt, model=resumed, optimizer=resumed_opt)
        train(resumed, resumed_opt, half)  # 断点续训
    resume_diff = max(
        float(np.abs(a.data - b.data).max())
        for a, b in zip(model.params, resumed.params))
    acc = (model.predict(X) == y).mean()
    save_weights(model, out)
    restored = load_model(out)
    diff = float(np.abs(model(X).data - restored(X).data).max())
    print("=== 模型权重保存/加载 (.npz, 带版本与形状校验) ===")
    print(f"MLP[2,32,3] 训练准确率 {acc:.1%}，权重已保存到 {out}"
          f" ({os.path.getsize(out)} 字节)")
    print(f"加载到新实例后同输入输出最大差 {diff:.3g}（应为 0）")
    meta = inspect_weights(out)
    print(f"文件元数据: format={meta['format']} version={meta['version']} "
          f"model_type={meta['model_type']} config={meta['config']} "
          f"参数 {len(meta['params'])} 个")
    print(f"断点续训: 第 {info['step']} 步存 checkpoint (Adam t="
          f"{info['optimizer_state']['t']})，恢复后继续训练与不间断"
          f"训练的最终参数最大差 {resume_diff:.3g}（应为 0）")
    return out
