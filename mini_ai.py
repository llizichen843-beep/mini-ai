#!/usr/bin/env python3
"""mini_ai.py - 纯 NumPy 从零实现的 AI 工具箱（兼容入口）

实现已拆分到 miniai/ 包中（autograd / nn / tools / cnn / gpt / rl / demos），
本文件保留原有命令行用法，并重新导出全部公开名称，旧代码
`from mini_ai import Tensor` 等写法继续可用。

用法:
  python mini_ai.py              # 依次运行全部演示
  python mini_ai.py cnn rl       # 只运行指定演示 (mlp / kmeans / cnn / rl / gpt)
  python mini_ai.py selftest     # 梯度检验
  python mini_ai.py viz --out viz-out  # 训练曲线/决策边界 SVG+HTML 报告
  python mini_ai.py weights --out mlp.npz  # 训练小 MLP 并演示权重保存/加载
  python mini_ai.py --fast       # 快速模式 (训练量减半)
  python mini_ai.py gpt --text my.txt --prompt "你好"   # 用自己的文本训练 GPT
  python mini_ai.py gpt --text big.txt --stream   # 大语料流式分块读取, 全文不进内存 (轨迹与全量读取一致)
  python mini_ai.py gpt --steps 400 --checkpoint ckpt.npz  # 训练 400 步并存 checkpoint
  python mini_ai.py gpt --steps 600 --resume ckpt.npz --checkpoint ckpt.npz  # 断点续训
  python mini_ai.py gpt --steps 1000 --checkpoint ckpt.npz --checkpoint-every 200  # 每 200 步另存 ckpt.step000200.npz 等
  python mini_ai.py gpt --steps 1000 --checkpoint ckpt.npz --checkpoint-every 200 --checkpoint-keep 3  # 只保留最近 3 个周期档案
  python mini_ai.py gpt --generate-only --resume ckpt.npz --prompt "A neural"  # 仅生成: 加载 checkpoint 只生成, 不训练

依赖: pip install numpy   (需要 numpy >= 1.20)
"""
import argparse
import math
import sys
import time

from miniai import *  # noqa: F401,F403 - 兼容旧的单文件导入方式
from miniai import __all__ as _exports
from miniai.checkpoint import CheckpointError, demo_weights
from miniai.cnn import demo_cnn
from miniai.demos import demo_kmeans, demo_mlp, selftest
from miniai.gpt import demo_gpt
from miniai.rl import demo_rl
from miniai.viz import demo_viz

__all__ = list(_exports) + ["DEMOS", "main"]

DEMOS = {"mlp": demo_mlp, "kmeans": demo_kmeans, "cnn": demo_cnn,
         "rl": demo_rl, "gpt": demo_gpt, "selftest": selftest, "viz": demo_viz,
         "weights": demo_weights}


def main():
    ap = argparse.ArgumentParser(description="纯 NumPy 实现的 AI 工具箱")
    ap.add_argument("demos", nargs="*", default=["all"],
                    help="mlp kmeans cnn rl gpt selftest viz weights all (默认 all, 不含 viz/selftest/weights)")
    ap.add_argument("--fast", action="store_true", help="快速模式")
    ap.add_argument("--text", help="gpt 演示: 用自己的 UTF-8 文本文件训练 (中英文都行)")
    ap.add_argument("--prompt", help="gpt 演示: 生成时的开头文字")
    ap.add_argument("--out", help="viz 输出目录 (默认 viz-out) / weights 权重文件路径 (默认 mlp-weights.npz)")
    ap.add_argument("--steps", type=int, help="gpt 演示: 本次训练步数 (默认 1000, --fast 时 500)")
    ap.add_argument("--seed", type=int, help="gpt 演示: 随机种子 (训练默认 0, 只影响全新训练的初始化与抽 batch; --generate-only 未给时恢复 checkpoint 的随机数状态, 给定时用它生成)")
    ap.add_argument("--checkpoint", help="gpt 演示: 训练结束后保存 checkpoint 到该路径 (含 Adam 状态/词表/步数/随机数状态)")
    ap.add_argument("--checkpoint-every", type=int,
                    help="gpt 演示: 训练中每 N 步 (绝对步数) 另存周期 checkpoint 到派生文件 <stem>.step<步数><ext>, 不覆盖已有文件; 须同时给 --checkpoint")
    ap.add_argument("--checkpoint-keep", type=int,
                    help="gpt 演示: 周期档案保留策略, 只保留步数最大的 N 个规范命名周期档案, 超出删除最旧 (含既有档案); 默认不删除; 须同时给 --checkpoint")
    ap.add_argument("--resume", help="gpt 演示: 从 checkpoint 恢复并继续训练 --steps 步; --generate-only 时为要加载生成的 checkpoint")
    ap.add_argument("--generate-only", action="store_true",
                    help="gpt 演示: 仅生成模式, 须同时给 --resume 加载 checkpoint, 只生成不训练、不写 checkpoint; 与 --steps/--checkpoint/--checkpoint-every/--checkpoint-keep/--fast 冲突")
    ap.add_argument("--gen-tokens", type=int,
                    help="gpt 演示: 生成字符数 (非负整数, 默认 300)")
    ap.add_argument("--temperature", type=float,
                    help="gpt 演示: 生成温度 (正有限数, 默认 0.8)")
    ap.add_argument("--stream", action="store_true",
                    help="gpt 演示: 大语料流式分块读取 (须同时给 --text), 全文不进内存, 编码存临时 memmap 训练后自动删除; 轨迹与全量读取一致; --generate-only 时流式扫描 --text 核对词表")
    ap.add_argument("--chunk-chars", type=int,
                    help="gpt 演示: 流式读取分块字符数 (正整数, 默认 65536); 须同时给 --stream")
    args = ap.parse_args()
    # "all" 原地展开, 这样 `all selftest` 也会真的跑 selftest (旧实现会吞掉它)
    names = []
    for n in args.demos:
        names.extend(["mlp", "kmeans", "cnn", "rl", "gpt"] if n == "all" else [n])
    for n in names:
        if n not in DEMOS:
            ap.error(f"未知演示 {n!r}, 可选: {', '.join(DEMOS)}, all")
    if (args.text or args.prompt) and "gpt" not in names:
        ap.error("--text/--prompt 只对 gpt 演示有效")
    if (args.steps is not None or args.seed is not None
            or args.checkpoint or args.resume
            or args.checkpoint_every is not None
            or args.checkpoint_keep is not None
            or args.generate_only or args.gen_tokens is not None
            or args.temperature is not None or args.stream
            or args.chunk_chars is not None) and "gpt" not in names:
        ap.error("--steps/--seed/--checkpoint/--checkpoint-every/--checkpoint-keep/--resume/--generate-only/--gen-tokens/--temperature/--stream/--chunk-chars 只对 gpt 演示有效")
    if args.gen_tokens is not None and args.gen_tokens < 0:
        ap.error(f"--gen-tokens 必须是非负整数, 实际 {args.gen_tokens}")
    if args.temperature is not None and (
            not math.isfinite(args.temperature) or args.temperature <= 0):
        ap.error(f"--temperature 必须是正有限数, 实际 {args.temperature}")
    if args.generate_only:
        if not args.resume:
            ap.error("--generate-only 须同时给 --resume 指定要加载的 checkpoint")
        conflicts = [name for name, given in
                     (("--steps", args.steps is not None),
                      ("--checkpoint", bool(args.checkpoint)),
                      ("--checkpoint-every",
                       args.checkpoint_every is not None),
                      ("--checkpoint-keep",
                       args.checkpoint_keep is not None),
                      ("--fast", args.fast)) if given]
        if conflicts:
            ap.error(f"--generate-only（仅生成, 不训练、不写 checkpoint）"
                     f"与 {', '.join(conflicts)} 冲突, 请去掉这些参数")
    if args.steps is not None and args.steps < 1:
        ap.error(f"--steps 必须是正整数, 实际 {args.steps}")
    if args.checkpoint_every is not None and args.checkpoint_every < 1:
        ap.error(f"--checkpoint-every 必须是正整数, 实际 {args.checkpoint_every}")
    if args.checkpoint_every is not None and not args.checkpoint:
        ap.error("--checkpoint-every 须同时给 --checkpoint 作为基础路径 (周期文件由它派生)")
    if args.checkpoint_keep is not None and args.checkpoint_keep < 1:
        ap.error(f"--checkpoint-keep 必须是正整数 (保留最近 N 个周期档案), 实际 {args.checkpoint_keep}")
    if args.checkpoint_keep is not None and not args.checkpoint:
        ap.error("--checkpoint-keep 须同时给 --checkpoint 作为基础路径 (周期档案由它派生命名)")
    if args.chunk_chars is not None and args.chunk_chars < 1:
        ap.error(f"--chunk-chars 必须是正整数, 实际 {args.chunk_chars}")
    if args.chunk_chars is not None and not args.stream:
        ap.error("--chunk-chars 只在 --stream 时有意义, 请同时给 --stream")
    if args.stream and not args.text:
        ap.error("--stream（流式读取）须同时给 --text 指定语料文件 (内置语料已在内存里, 无需流式)")
    if args.seed is not None and args.seed < 0:
        ap.error(f"--seed 必须是非负整数, 实际 {args.seed}")
    if args.out and not ({"viz", "weights"} & set(names)):
        ap.error("--out 只对 viz/weights 演示有效")
    for n in names:
        t0 = time.time()
        kwargs = ({'text': args.text, 'prompt': args.prompt,
                   'steps': args.steps, 'checkpoint': args.checkpoint,
                   'checkpoint_every': args.checkpoint_every,
                   'checkpoint_keep': args.checkpoint_keep,
                   'resume': args.resume, 'seed': args.seed,
                   'generate_only': args.generate_only,
                   'gen_tokens': (300 if args.gen_tokens is None
                                  else args.gen_tokens),
                   'temperature': (0.8 if args.temperature is None
                                   else args.temperature),
                   'stream': args.stream,
                   'chunk_chars': args.chunk_chars}
                  if n == 'gpt'
                  else {'out': args.out} if n in ('viz', 'weights') and args.out else {})
        try:
            result = DEMOS[n](args.fast, **kwargs)
        except (CheckpointError, ValueError, OSError) as e:
            # checkpoint 损坏/词表不一致/旧 v1 缺状态/文件不存在/
            # 周期文件已存在/存档写失败 (磁盘满等 OSError)/
            # 保留策略删除失败 (CheckpointError)/
            # 仅生成 prompt 含词表外字符、流式两遍之间语料文件
            # 被改动等校验错误 (ValueError):
            # 明确报错并以非零退出, 不假装成功, 也不甩 traceback
            print(f"错误: {e}", file=sys.stderr)
            sys.exit(1)
        print(f"[{n} 用时 {time.time() - t0:.1f}s]\n")
        if result is False:  # selftest 失败必须让退出码非零, 不能假装成功
            sys.exit(1)


if __name__ == "__main__":
    main()
