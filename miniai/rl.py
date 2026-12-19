"""强化学习：CartPole 物理仿真 + REINFORCE 策略梯度。"""
import math

import numpy as np

from .autograd import cross_entropy
from .nn import Adam, MLP
from .tools import sparkline


# ====================================================================
# 6. 强化学习: 从零实现 CartPole 物理仿真 + 策略梯度 (REINFORCE)
# ====================================================================
class CartPole:
    """倒立摆: 小车左右推, 让杆子不倒. 动力学与 OpenAI Gym 的 CartPole-v1 一致."""

    def __init__(self, seed=0, max_steps=200):
        if max_steps < 1:
            raise ValueError(f"max_steps 必须是正整数, 实际 {max_steps!r}")
        self.rng, self.max_steps = np.random.default_rng(seed), max_steps
        self.s, self.t = None, 0

    def reset(self):
        self.s, self.t = self.rng.uniform(-0.05, 0.05, 4), 0
        return self.s.copy()

    def step(self, action):
        if self.s is None:
            raise RuntimeError("CartPole.step() 之前必须先调用 reset()")
        if action not in (0, 1):
            raise ValueError(f"action 只能是 0 或 1, 实际 {action!r}")
        x, xd, th, thd = self.s
        force = 10.0 if action == 1 else -10.0
        c, sn = math.cos(th), math.sin(th)
        temp = (force + 0.05 * thd * thd * sn) / 1.1
        tha = (9.8 * sn - c * temp) / (0.5 * (4.0 / 3.0 - 0.1 * c * c / 1.1))
        xa = temp - 0.05 * tha * c / 1.1
        self.s = np.array([x + 0.02 * xd, xd + 0.02 * xa, th + 0.02 * thd, thd + 0.02 * tha])
        self.t += 1
        done = abs(self.s[0]) > 2.4 or abs(self.s[2]) > 0.2095 or self.t >= self.max_steps
        return self.s.copy(), 1.0, done      # 每坚持一步奖励 +1


def rollout(env, policy, rng, greedy=False):
    s, S, A, R, done = env.reset(), [], [], [], False
    while not done:
        logits = policy(s[None]).data[0]
        if greedy:
            a = int(logits.argmax())
        else:
            p = np.exp(logits - logits.max())
            a = int(rng.choice(2, p=p / p.sum()))
        S.append(s)
        A.append(a)
        s, r, done = env.step(a)
        R.append(r)
    return np.array(S), np.array(A), R


def render_cartpole(s, width=49):
    if width < 1:
        raise ValueError(f"width 必须是正整数, 实际 {width!r}")
    pos = int(np.clip((s[0] + 2.4) / 4.8, 0, 1) * (width - 1))
    pole = "|" if abs(s[2]) < 0.02 else ("/" if s[2] > 0 else "\\")
    top, bot = [" "] * width, ["─"] * width
    top[pos], bot[pos] = pole, "█"
    return "".join(top) + "\n" + "".join(bot)


def demo_rl(fast=False):
    print("=== 强化学习: 策略梯度 (REINFORCE) 学会平衡倒立摆 ===")
    env, rng = CartPole(seed=0), np.random.default_rng(0)
    policy = MLP([4, 32, 2], seed=0)
    opt = Adam(policy.params, lr=0.01)
    base = np.mean([len(rollout(env, policy, rng)[2]) for _ in range(20)])
    print(f"训练前 (几乎随机的策略): 平均坚持 {base:.0f} 步 (满分 200)")
    hist, good = [], 0
    for it in range(1, (80 if fast else 200) + 1):
        S, A, W, lens = [], [], [], []
        for _ in range(8):                                  # 每轮采集 8 局游戏
            s, a, r = rollout(env, policy, rng)
            G, g = np.zeros(len(r)), 0.0
            for t in reversed(range(len(r))):               # 折扣回报 G_t = r_t + γ·G_{t+1}
                g = r[t] + 0.99 * g
                G[t] = g
            S.append(s)
            A.append(a)
            W.append(G)
            lens.append(len(r))
        S, A, W = np.concatenate(S), np.concatenate(A), np.concatenate(W)
        W = (W - W.mean()) / (W.std() + 1e-8)              # 回报标准化 = 降低方差的基线
        opt.zero_grad()
        cross_entropy(policy(S), A, weights=W).backward()   # 增大"高回报动作"的概率
        opt.step()
        hist.append(float(np.mean(lens)))
        if it == 1 or it % 10 == 0:
            print(f"第 {it:3d} 轮  平均坚持 {hist[-1]:5.1f} 步")
        good = good + 1 if hist[-1] >= 195 else 0
        if good >= 3:
            print(f"第 {it:3d} 轮  平均坚持 {hist[-1]:5.1f} 步  → 已达满分水平, 提前结束")
            break
    print("学习曲线:", sparkline(hist))
    S, _, R = rollout(env, policy, rng, greedy=True)
    score = np.mean([len(rollout(env, policy, rng, greedy=True)[2]) for _ in range(20)])
    print(f"训练后 (贪心策略) 20 局平均坚持 {score:.0f} 步 (满分 200)")
    print("\n某一局的几个画面 (█ 是小车, | / \\ 是杆子):")
    for t in range(0, len(S), max(1, len(S) // 4))[:4]:
        print(f"-- 第 {t} 步 --")
        print(render_cartpole(S[t]))
