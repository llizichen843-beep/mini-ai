"""模型权重保存/加载：带版本与形状校验的 .npz 格式。

覆盖 MLP / CNN / GPT 以及可单独使用的 Dense / LayerNorm / Block。
CartPole 是物理仿真（无可学习权重）、kmeans 是函数而非模型类，
不在覆盖范围内；RL 的策略网络本身是 MLP，可直接保存。

文件格式（version 1）：
- ``__meta__``：0 维 Unicode 数组，内容是 JSON 字符串，含
  format / version / model_type / config，以及每个参数的
  name / shape / dtype 清单；
- ``p.<参数名>``：每个参数一个 float64 数组。

加载时先把版本、模型类型、config、参数集合（缺失/多余/重复）、
每个参数的形状与 dtype 全部校验通过，才一次性写入模型；
任一不匹配都抛 CheckpointError，模型参数保持原样，
绝不静默错位、截断或做 dtype 转换。
"""
import json
import os
import tempfile
import zipfile

import numpy as np

from .cnn import CNN
from .gpt import Block, GPT
from .nn import Dense, LayerNorm, MLP

FORMAT_NAME = "mini-ai-weights"
FORMAT_VERSION = 1
_META_KEY = "__meta__"
_PARAM_PREFIX = "p."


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
def save_weights(model, path):
    """把模型权重保存到 path（.npz 格式，路径原样使用，不自动加后缀）。

    先写同目录临时文件再原子改名，中途失败不会留下半个文件；
    父目录不存在时自动创建。参数含 NaN/Inf 时拒绝保存。
    返回实际写入的路径字符串。
    """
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
    meta = {"format": FORMAT_NAME, "version": FORMAT_VERSION,
            "model_type": model_type, "config": config, "params": manifest}
    arrays[_META_KEY] = np.array(json.dumps(meta, ensure_ascii=False))

    path = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".mini-ai-weights-",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:  # 传文件对象，np.savez 不会改后缀
            np.savez(f, **arrays)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


# ====================================================================
# 读取与校验
# ====================================================================
def _read_checkpoint(path):
    """读文件并校验元数据本身，返回 (meta, {参数名: 数组})。

    只校验文件内部一致性（版本/清单/形状/dtype/有限性）；
    与目标模型的匹配在 load_weights 里校验。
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
    if not isinstance(version, int) or isinstance(version, bool):
        raise CheckpointError(f"权重文件 version 应为整数，实际 {version!r}")
    if version != FORMAT_VERSION:
        raise CheckpointError(
            f"权重文件版本不兼容：文件 version={version}，"
            f"当前仅支持 version={FORMAT_VERSION}")
    if not isinstance(meta.get("model_type"), str) \
            or not isinstance(meta.get("config"), dict) \
            or not isinstance(meta.get("params"), list):
        raise CheckpointError("权重文件元数据缺少 model_type/config/params")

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
    for key, arr in raw.items():
        if not key.startswith(_PARAM_PREFIX):
            raise CheckpointError(f"权重文件含未知条目: {key}")
        arrays[key[len(_PARAM_PREFIX):]] = arr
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
    return meta, arrays


def inspect_weights(path):
    """只读查看权重文件元数据（校验通过后返回其副本），不加载到模型。"""
    meta, _ = _read_checkpoint(path)
    return json.loads(json.dumps(meta))


def load_weights(model, path):
    """把权重加载进已有模型实例，返回该模型。

    全部校验（版本/类型/config/参数集合/形状/dtype）通过后才写入；
    失败时模型参数与梯度保持原样。写入保留原 Tensor 对象，
    已绑定这些参数的优化器（如 Adam）继续有效；梯度清零，
    避免旧梯度与新权重混用。
    """
    named = named_parameters(model)
    model_type, config = _model_type_and_config(model)
    meta, arrays = _read_checkpoint(path)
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
    for name, tensor in named.items():
        tensor.data[...] = arrays[name]
        tensor.grad = None
    return model


def load_model(path):
    """按文件 config 新建模型并加载权重，直接返回可用模型。"""
    meta, _ = _read_checkpoint(path)
    model = _build_model(meta["model_type"], meta["config"])
    return load_weights(model, path)


# ====================================================================
# 演示
# ====================================================================
def demo_weights(fast=False, out=None):
    """训练一个小 MLP → 保存 → 加载到新实例 → 验证输出一致。"""
    from .autograd import cross_entropy
    from .nn import Adam
    from .tools import make_spirals

    out = out or "mlp-weights.npz"
    X, y = make_spirals(300, seed=0)
    model = MLP([2, 32, 3], seed=0)
    opt = Adam(model.params, lr=0.05)
    for _ in range(150 if fast else 300):
        opt.zero_grad()
        cross_entropy(model(X), y).backward()
        opt.step()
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
    return out
