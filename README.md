# mini-ai：纯 NumPy 从零实现的 AI 工具箱

一个 AI 学习项目（原为约 740 行单文件，2026-12-13 起拆分为 `miniai/` 包，`mini_ai.py` 保留为兼容入口）：**不依赖 PyTorch / TensorFlow，只用 NumPy**，从自动微分开始，一路实现神经网络、卷积网络、Transformer 和强化学习。

适合想搞清楚"这些 AI 到底是怎么工作的"的人：每个模块都很短，可以从头读到尾。

## 包含什么

| 模块 | 内容 | 演示结果 |
|---|---|---|
| 自动微分引擎 | 反向传播、广播、批量矩阵乘法、卷积、softmax、索引、掩码 | 11 项梯度检验全部通过 |
| MLP + Adam | 多层感知机，分类三条螺旋线 | 训练准确率 100% |
| K-Means | k-means++ 初始化 + 多次重启 | 正确找出 3 个簇 |
| CNN | 卷积 / 池化从零实现，识别带噪声的图形 | 测试准确率 100%（6,020 个参数） |
| mini-GPT | 字符级 Transformer：多头因果注意力、LayerNorm、GELU、权重共享 | 损失 4.25 → 0.19，能续写文字 |
| 强化学习 | 从零写 CartPole 物理仿真 + 策略梯度（REINFORCE） | 平均坚持 14 步 → 200 步（满分） |

## 快速开始

```bash
pip install numpy          # 需要 Python 3.8+，numpy >= 1.20
python mini_ai.py          # 依次运行全部演示（约 1 分钟）
```

只运行部分演示：

```bash
python mini_ai.py mlp              # 螺旋线分类
python mini_ai.py kmeans           # 聚类
python mini_ai.py cnn              # 卷积网络
python mini_ai.py rl               # 强化学习（约 2 秒）
python mini_ai.py gpt              # 迷你 GPT（约 1 分钟）
python mini_ai.py gpt --steps 400 --checkpoint ckpt.npz   # 训练 400 步并存 checkpoint
python mini_ai.py gpt --steps 600 --resume ckpt.npz --checkpoint ckpt.npz  # 断点续训
python mini_ai.py gpt --steps 1000 --checkpoint ckpt.npz --checkpoint-every 200  # 每 200 步另存周期档案
python mini_ai.py gpt --steps 1000 --checkpoint ckpt.npz --checkpoint-every 200 --checkpoint-keep 3  # 只保留最近 3 个周期档案
python mini_ai.py gpt --generate-only --resume ckpt.npz --prompt "A neural"  # 仅生成，不训练
python mini_ai.py selftest         # 梯度检验
python mini_ai.py viz              # 训练曲线+决策边界 SVG/HTML 报告 (viz-out/)
python mini_ai.py weights --out mlp.npz  # 训练小 MLP 并演示权重保存/加载
python mini_ai.py all --fast       # 快速模式（训练量减半）
```

## 可视化（零依赖 SVG/HTML）

不引入 matplotlib：`miniai/viz.py` 只用标准库 + NumPy 把图渲染成 SVG 字符串，
浏览器可直接打开，也能嵌入网页。

```bash
python mini_ai.py viz --out viz-out   # 训练螺旋线 MLP, 写出三份文件
# viz-out/training-curve.svg    loss/accuracy 双曲线
# viz-out/decision-boundary.svg 决策区域 + 样本点
# viz-out/index.html            两图合一的报告页
```

也可以在自己的代码里用：

```python
from miniai import line_chart_svg, decision_boundary_svg, html_page
svg = line_chart_svg({"loss": losses, "accuracy": accs}, title="训练曲线")
svg = decision_boundary_svg(model.predict, X, y)   # predict 接受 (N,2) 返回标签
open("report.html", "w").write(html_page("报告", [svg]))
```

单点/常量序列、未见过的预测类别都做了处理；空序列、NaN、形状不对会明确报错，
标题与图例文本会做 HTML 转义。

## 模型权重保存/加载（.npz）

`miniai/checkpoint.py` 把模型权重存成带版本与形状校验的 `.npz` 文件，
覆盖 **MLP / CNN / GPT**，以及可单独使用的 Dense / LayerNorm / Block
（RL 的策略网络是 MLP，可直接存；CartPole 是物理仿真、无可学习权重，
kmeans 是函数而非模型类，不在覆盖内）。

```python
from miniai import MLP, save_weights, load_weights, load_model, inspect_weights

save_weights(model, "mlp.npz")        # 路径原样使用，不自动加 .npz 后缀
restored = load_model("mlp.npz")      # 按文件 config 新建实例并加载
load_weights(other_model, "mlp.npz")  # 加载进已有实例（保留 Tensor 对象，
                                      # 已绑定的 Adam 继续有效，梯度清零）
meta = inspect_weights("mlp.npz")     # 只看元数据，不加载
```

文件内含 JSON 元数据（`format` / `version` / `model_type` / `config` /
每个参数的 name、shape、dtype 清单）与每个参数一个 float64 数组。
加载时先全部校验再一次性写入：版本不兼容、模型类型或结构 config
不匹配（包括不影响形状的 GPT `heads`）、参数缺失/多余/重复、形状或
dtype 不符、含 NaN/Inf、文件损坏，都会抛 `CheckpointError`
（`ValueError` 子类）且模型保持原样，不静默错位、不做 dtype 转换。
float64 经 `.npz` 无损存取，往返后同输入输出逐元素完全相等。

需要断点续训时用训练 checkpoint（version 2），在权重之外保存
Adam 的 m/v/t 与 lr/b1/b2/eps、GPT 词表映射（token 列表，顺序即
id）、训练步数和抽 batch 用的随机数状态：

```python
from miniai import save_checkpoint, load_checkpoint

save_checkpoint(model, "ckpt.npz", optimizer=opt, vocab=chars,
                step=step, rng=rng)          # vocab 仅 GPT 需要
info = load_checkpoint("ckpt.npz", model=model, optimizer=opt,
                       rng=rng, vocab=chars)  # 恢复权重+优化器+随机数
step, stoi = info["step"], info["stoi"]       # 词表映射随文件回来
```

确定性种子下，存 checkpoint 后恢复继续训练与不间断训练的最终
参数逐元素完全相等（有测试验证，含 GPT + 词表 + 随机抽 batch）。
旧 version 1 纯权重文件仍可兼容加载权重；但向它要求恢复优化器 /
随机数 / 词表会明确抛 `CheckpointError`（迁移提示），不会假装
续训成功。优化器参数按名字映射（与模型参数顺序无关），参数集合
不一致、词表同长度不同顺序、随机数 BitGenerator 不匹配等都会在
写入前被拦下，模型与优化器保持原样。高于支持范围的版本同样
明确拒绝，不猜测兼容。

## 用自己的文本训练 GPT

```bash
python mini_ai.py gpt --text 我的文章.txt --prompt "你好"
```

支持中英文 UTF-8 文本（至少 128 个字符）。内置语料只有约 2KB，模型会把原文基本背下来；文本越长，生成越像"创作"而不是"复读"。`--prompt` 的每个字符都须在语料词表内，含词表外字符会在训练开始前明确报错、不静默删字（与仅生成模式一致）。

大语料加 `--stream` 流式分块读取，全文不进内存：

```bash
python mini_ai.py gpt --text 大语料.txt --stream
python mini_ai.py gpt --text 大语料.txt --stream --chunk-chars 8192  # 分块字符数, 默认 65536
# 续训 / 仅生成核对词表同样可流式
python mini_ai.py gpt --text 大语料.txt --stream --steps 600 --resume ckpt.npz
python mini_ai.py gpt --generate-only --resume ckpt.npz --text 大语料.txt --stream
```

- 两遍分块读文件：第一遍只扫描词表/总长度/开头（`scan_text_corpus()`），第二遍逐块编码进临时文件的 `np.memmap`，训练按随机下标从 memmap 切 batch。RAM 占用与语料长度无关（词表、单块与 batch 除外）；代价是临时目录一份每字符 1/2/4 字节（按词表大小选 uint8/uint16/uint32）的编码快照，训练结束或报错中止都自动删除。`iter_text_chunks()` 可单独逐块读文本。
- 抽 batch 的随机数消费与全量读取完全相同：同文本/同种子/同步数下 loss、生成文本、checkpoint 与续训轨迹逐元素一致（有端到端测试验证，含极小分块跨块边界）；全量读取训练的旧 checkpoint 可直接流式续训。编码是快照语义，编码完成后原文件改动不影响本次训练；但文件在扫描与编码两遍之间被改动（变长/变短/出现词表外字符）会明确报错，不拿错位数据训练。
- `--stream` 须同时给 `--text`（内置语料已在内存里），`--chunk-chars`（正整数）只在 `--stream` 时可给，冲突明确报错、不静默忽略。Python API 为 `demo_gpt(text=..., stream=True, chunk_chars=N)`，返回值含 `stream` / `chunk_chars`（生效值，非流式时为 `None`）；默认不给 `--stream` 即旧的全量读入行为。

## GPT 断点续训（--checkpoint / --checkpoint-every / --checkpoint-keep / --resume）

```bash
python mini_ai.py gpt --steps 400 --checkpoint ckpt.npz
# 换个进程继续：再训练 600 步，并把 checkpoint 更新到同一文件
python mini_ai.py gpt --steps 600 --resume ckpt.npz --checkpoint ckpt.npz
# 周期存档：每 200 步（绝对步数）另存 ckpt.step000200.npz 等派生文件
python mini_ai.py gpt --steps 1000 --checkpoint ckpt.npz --checkpoint-every 200
# 保留策略：只保留最近 3 个周期档案，超出删除最旧（默认不删除）
python mini_ai.py gpt --steps 1000 --checkpoint ckpt.npz --checkpoint-every 200 --checkpoint-keep 3
# 中途被杀时可从最近的周期档案继续
python mini_ai.py gpt --steps 400 --resume ckpt.step000600.npz --checkpoint ckpt.npz
# 自定义文本同理，续训时须传同一 --text（词表必须一致）
python mini_ai.py gpt --text 我的文章.txt --steps 400 --checkpoint ckpt.npz
python mini_ai.py gpt --text 我的文章.txt --steps 600 --resume ckpt.npz
```

- `--steps` 是**本次运行**的步数（默认 1000，`--fast` 时 500）；
  `--seed`（默认 0）只影响全新训练的初始化与抽 batch。
- `--checkpoint` 在本次训练结束时保存 version 2 checkpoint：权重、
  Adam 的 m/v/t、词表映射、已训练步数、抽 batch 的随机数状态，
  原子写入、路径原样使用（不自动加后缀）。`--resume` 恢复全部
  状态后继续；模型结构以 checkpoint 的 config 为准。
- 确定性种子下，分段续训与不间断训练的 loss、生成文本和最终参数
  逐元素一致（有端到端测试验证）：学习率按**绝对步数**做余弦衰减
  （固定 1000 步 horizon，之后保持下限；默认 1000 步完整训练与
  旧行为一致，`--fast` 的 500 步不再衰减到底），生成使用训练的
  随机数发生器（checkpoint 在生成之前保存）。
- `--checkpoint-every N`（正整数，须同时给 `--checkpoint`）在
  训练中按**绝对步数**周期存档：每逢 N 的倍数，另存一份完整
  version 2 checkpoint 到派生文件 `<stem>.step<六位步数><ext>`
  （`ckpt.npz` → `ckpt.step000200.npz`；无扩展名直接追加，步数
  超六位不截断，`periodic_checkpoint_path()` 可算文件名）。各步
  文件互不覆盖；任一计划中的周期文件已存在时，训练开始前就
  明确报错拒绝（不覆盖旧档案，换基础路径或移走旧文件再跑），
  保存时亦不覆盖。训练结束仍把最终 checkpoint 写到
  `--checkpoint` 原路径（可覆盖）；结束步恰逢周期时两份并存、
  内容一致，本次步数内没有 N 的倍数则只存最终文件。周期存档
  只读随机数状态、不消费随机数，不改变训练轨迹；任一周期文件
  都可直接 `--resume`，续训结果与不间断训练等价（有端到端
  测试验证）。周期保存失败（如磁盘满）立即中止并以非零退出，
  更早的周期文件完好可续训，不假装训练完成。
- `--checkpoint-keep N`（正整数，须同时给 `--checkpoint`，默认
  不给即**不删除任何档案**）是周期档案保留策略：每次周期存档
  后、以及训练结束最终 checkpoint 保存后各清理一次，只保留
  步数最大的 N 个规范命名周期档案（`<stem>.step<六位步数><ext>`），
  超出删除最旧，删除时逐个打印。既有档案同样计入 N；不带
  `--checkpoint-every` 时在训练结束清理既有档案。只删
  `--checkpoint` 同目录下规范命名的普通文件（按步数而非修改
  时间判定新旧，不校验内容，所以别把其他文件存成这个命名
  规则）：最终 checkpoint 本身、其他文件、未零填充的名字、
  同名目录与符号链接永不删除。删除失败明确报错并以非零退出
  （训练中清理失败则中止、刚存的周期档案完好；结束清理失败
  时最终 checkpoint 已保存），不静默忽略。`--resume` 源若恰是
  同基础路径的周期档案且不在最近 N 个内，也会被删（状态已
  加载，且删除只发生在更新的档案落盘之后，始终留有可续训
  文件）。Python API 为 `demo_gpt(checkpoint_keep=N)`，或单独
  调用 `prune_periodic_checkpoints(path, keep)` /
  `list_periodic_checkpoints(path)`。
- 词表与当前语料不一致、文件损坏或不存在、旧 version 1 纯权重
  文件（无优化器/词表/步数/随机数状态）都会明确报错并以非零
  退出码结束，不会假装续训成功。
- 限制：不带 `--checkpoint-every` 时只在本次训练结束时保存，
  中途杀进程会丢本次进度；周期档案默认不自动清理（给
  `--checkpoint-keep N` 才按保留策略删最旧），间隔太小会
  产生很多文件（每个约含全部权重与 Adam 状态）。演示的 base
  学习率固定为 5e-3，续训时按绝对步数重新计算，不沿用文件里
  保存的 lr 值。

## GPT 仅生成（--generate-only）

```bash
# 加载 checkpoint 只生成文本：不训练、不更新参数、不写新 checkpoint
python mini_ai.py gpt --generate-only --resume ckpt.npz --prompt "A neural"
python mini_ai.py gpt --generate-only --resume ckpt.npz --seed 42 --gen-tokens 200 --temperature 0.7
# 自定义文本训练的 checkpoint 同理；不带 --text 时词表随 checkpoint 恢复
python mini_ai.py gpt --generate-only --resume ckpt.npz --text 我的文章.txt --prompt "你好"
```

- `--generate-only` 须同时给 `--resume` 指定要加载的 checkpoint；
  与 `--steps` / `--checkpoint` / `--checkpoint-every` /
  `--checkpoint-keep` / `--fast` 同时出现会明确报错，不静默
  忽略。源 checkpoint 文件原样不动。
- 词表映射与模型结构随 checkpoint 恢复，不带 `--text` 也能生成；
  带 `--text` 时其词表必须与 checkpoint 完全一致。`--prompt`
  的每个字符都须在词表内，含词表外字符明确报错、不静默删字；
  未给 `--prompt` 时默认用 `A neural network `（词表含这些字符
  时）、`--text` 开头或词表首字符。
- `--seed` 给定时用它生成（同种子结果确定）；未给时恢复
  checkpoint 保存的随机数状态——与训练结束时生成消费的是同一
  状态，同 prompt / 长度 / 温度下结果与训练时一致。文件未保存
  随机数状态且未给 `--seed` 时明确报错。`--gen-tokens`（非负
  整数，默认 300）与 `--temperature`（正有限数，默认 0.8）控制
  生成长度与温度，训练模式下同样生效，非法值明确报错。
- 旧 version 1 纯权重文件（无词表映射）、非 GPT 文件、文件损坏
  或不存在、词表不一致都会明确报错并以非零退出码结束，不会
  假装生成成功。Python API 为
  `demo_gpt(generate_only=True, resume=...)` 或
  `generate_from_checkpoint(...)`。

## 演示输出示例

**CNN**：识别四种带噪声的图形（圆环 / 方框 / 十字 / 叉号），12 轮后测试准确率 100%。

```
圆环             方框             十字             叉号
············   ············   ············   ············
···██████···   ··█████████·   ······██····   ····██···██·
·██·····██··   ··██·····██·   ···███████··   ······███···
```

**强化学习**：AI 学会让杆子保持平衡。

```
训练前 (几乎随机的策略): 平均坚持 14 步 (满分 200)
第  30 轮  平均坚持 154.0 步
第  60 轮  平均坚持 199.1 步  → 已达满分水平, 提前结束
训练后 (贪心策略) 20 局平均坚持 200 步 (满分 200)
```

**mini-GPT**：训练 1000 步（约 1 分钟，约 10 万个参数）后，给提示词 `A neural network `，模型接着写出通顺的英文句子。

## 原理速览

- **自动微分**：每个运算记录"怎么求梯度"，`backward()` 按拓扑顺序反向传播。用迭代方式实现，计算图再深也不会爆栈。
- **Transformer**：`Embedding → [LayerNorm → 因果自注意力 → 残差 → LayerNorm → 前馈网络 → 残差] × N → LayerNorm → 输出层`。注意力矩阵上三角被掩码遮住，每个字符只能看到它前面的内容。
- **CNN**：用 im2col 把卷积变成一次矩阵乘法；最大池化用 reshape + 取最大值实现。
- **策略梯度**：让策略网络玩若干局游戏，计算每一步的折扣回报并标准化，增大高回报动作的概率。

## 梯度检验

`python mini_ai.py selftest` 会把反向传播算出的梯度和数值微分逐一对比，覆盖批量矩阵乘法、softmax、LayerNorm、Embedding、注意力掩码、卷积、池化、GELU、交叉熵等，最大误差都小于 1e-7。

## 局限

- 这是**学习项目**：全部用 float64 的 NumPy 在 CPU 上运行，速度远不如 PyTorch，也不适合训练大模型。
- 内置的数据集（螺旋线、几何图形、CartPole）都很简单，目的是能在几秒到一分钟内看到效果。
- GPT 默认语料很小，会出现记忆原文的现象（上面已说明）。

## 项目结构

```
mini_ai.py          兼容入口：原有命令行用法与导入方式不变
miniai/
  autograd.py       自动微分引擎（Tensor、卷积、池化）
  nn.py             Adam、MLP、Dense、LayerNorm
  tools.py          数据生成、K-Means、终端可视化
  cnn.py            CNN 图形识别
  gpt.py            mini-GPT 字符级 Transformer
  rl.py             CartPole + REINFORCE
  demos.py          MLP / K-Means 演示与梯度检验
  viz.py            零依赖 SVG/HTML 可视化（训练曲线、决策边界）
  checkpoint.py     模型权重保存/加载（.npz，带版本与形状校验）
tests/              自动化测试（unittest，零额外依赖）
ci/                 GitHub Actions 工作流（待启用，见 ci/README.md）
```

## 测试

```bash
python -m unittest discover -s tests -v   # 216 个测试：逐模块（autograd/nn/tools/cnn/gpt/rl/demos/viz/checkpoint/CLI）+ 兼容性
python mini_ai.py selftest                # 11 项梯度检验（失败时退出码非零）
```

## 许可证

MIT License，见 [LICENSE](LICENSE)。
