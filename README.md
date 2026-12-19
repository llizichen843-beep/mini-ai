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
python mini_ai.py selftest         # 梯度检验
python mini_ai.py all --fast       # 快速模式（训练量减半）
```

## 用自己的文本训练 GPT

```bash
python mini_ai.py gpt --text 我的文章.txt --prompt "你好"
```

支持中英文 UTF-8 文本（至少 128 个字符）。内置语料只有约 2KB，模型会把原文基本背下来；文本越长，生成越像"创作"而不是"复读"。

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
tests/              自动化测试（unittest，零额外依赖）
ci/                 GitHub Actions 工作流（待启用，见 ci/README.md）
```

## 测试

```bash
python -m unittest discover -s tests -v   # 68 个测试：逐模块（autograd/nn/tools/cnn/gpt/rl/demos/CLI）+ 兼容性
python mini_ai.py selftest                # 11 项梯度检验（失败时退出码非零）
```

## 许可证

MIT License，见 [LICENSE](LICENSE)。
