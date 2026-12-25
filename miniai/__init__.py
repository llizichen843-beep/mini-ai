"""mini-ai：纯 NumPy 从零实现的 AI 工具箱。

模块划分：
- autograd：自动微分引擎
- nn：优化器与基础层
- tools：数据、聚类与可视化
- cnn / gpt / rl：三个完整模型演示
- demos：MLP、K-Means 演示与梯度检验
- viz：零依赖 SVG/HTML 可视化（训练曲线、决策边界）
- checkpoint：模型权重与训练 checkpoint 保存/加载（.npz，带版本与形状校验）
"""
from .autograd import Tensor, conv2d, cross_entropy, gelu, max_pool2, param
from .checkpoint import (CheckpointError, demo_weights, inspect_checkpoint,
                         inspect_weights, list_periodic_checkpoints,
                         load_checkpoint, load_model, load_weights,
                         named_parameters, periodic_checkpoint_path,
                         prune_periodic_checkpoints, save_checkpoint,
                         save_weights)
from .cnn import CNN, demo_cnn, make_shapes
from .demos import demo_kmeans, demo_mlp, gradcheck, selftest
from .gpt import (DEFAULT_CHUNK_CHARS, GPT, Block, demo_gpt,
                  generate_from_checkpoint, iter_text_chunks,
                  scan_text_corpus)
from .nn import Adam, Dense, LayerNorm, MLP, clip_grad
from .rl import CartPole, demo_rl, render_cartpole, rollout
from .tools import ascii_map, kmeans, make_spirals, sparkline
from .viz import decision_boundary_svg, demo_viz, html_page, line_chart_svg

__all__ = [
    "Tensor", "param", "gelu", "cross_entropy", "conv2d", "max_pool2",
    "Adam", "clip_grad", "MLP", "Dense", "LayerNorm",
    "make_spirals", "kmeans", "ascii_map", "sparkline",
    "make_shapes", "CNN", "demo_cnn",
    "Block", "GPT", "demo_gpt", "generate_from_checkpoint",
    "DEFAULT_CHUNK_CHARS", "iter_text_chunks", "scan_text_corpus",
    "CartPole", "rollout", "render_cartpole", "demo_rl",
    "demo_mlp", "demo_kmeans", "gradcheck", "selftest",
    "line_chart_svg", "decision_boundary_svg", "html_page", "demo_viz",
    "CheckpointError", "named_parameters", "save_weights", "load_weights",
    "load_model", "inspect_weights", "demo_weights",
    "save_checkpoint", "load_checkpoint", "inspect_checkpoint",
    "periodic_checkpoint_path", "list_periodic_checkpoints",
    "prune_periodic_checkpoints",
]
