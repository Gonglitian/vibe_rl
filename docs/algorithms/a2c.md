# A2C (Advantage Actor-Critic)

## 算法概述

A2C 是 **A3C（Asynchronous Advantage Actor-Critic, Mnih et al. 2016）的同步版本**。
A3C 让多个 worker 各自异步地把梯度推给全局参数（Hogwild 风格），而 A2C 让
`num_envs` 个 actor **同步并行**采样，把经验汇集成一个 batch，再做**单步**梯度更新。

为什么用同步版本？A3C 的无锁异步更新无法映射到 JIT/XLA 计算图；OpenAI 的实验也表明
在 GPU 上 A2C 的效果不输甚至优于 A3C。因此所有现代 JAX RL 库（PureJaxRL、Stoix）
都采用同步设计，vibe-rl 亦然。

核心更新（无 PPO 的 clip、无多轮 epoch、无 minibatch）：

```
advantages, returns = GAE(γ, λ)
actor_loss  = -(log_prob · stop_gradient(advantage)).mean()
critic_loss =  0.5 · ((value - return)²).mean()
loss        =  actor_loss + vf_coef · critic_loss - ent_coef · entropy
```

可以把 A2C 理解为 **PPO 的特例**：`n_epochs=1, n_minibatches=1`，且用策略梯度
（无重要性比率裁剪）。

**论文**: Mnih et al., *Asynchronous Methods for Deep Reinforcement Learning*, 2016 (arXiv:1602.01783)

---

## PureJaxRL 设计

与 PPO 相同，整个训练循环编译进单个 `jax.lax.scan`：`num_envs` 个 actor 通过
`jax.vmap` 锁步采样，每次更新消耗 `n_steps × num_envs` 个 transition，做一次同步梯度步。

```
┌────────────────────────────────────────────────────┐
│              jax.lax.scan (外层: updates)           │
│  ┌──────────────────────────────────────────────┐  │
│  │  collect_rollout_batch: vmap(num_envs)       │  │
│  │    act_batch → env.step → PPOTransition      │  │
│  └──────────────────────────────────────────────┘  │
│                      ↓                              │
│            compute_gae (reverse scan)               │
│                      ↓                              │
│        update: 单步 grad → optimizer step           │
└────────────────────────────────────────────────────┘
```

A2C 复用 PPO 的 actor-critic 网络与 GAE 实现，只是更新规则更简单。

---

## API

```python
from vibe_rl.algorithms.a2c import A2C, A2CConfig
from vibe_rl.env import make
from vibe_rl.env.wrappers import AutoResetWrapper
from vibe_rl.runner import RunnerConfig, train_a2c

env, params = make("CartPole-v1")
env = AutoResetWrapper(env)  # lax.scan 循环要求自动重置

config = A2CConfig(n_steps=5, num_envs=16, lr=7e-4)
train_state, metrics = train_a2c(
    env, params, a2c_config=config, runner_config=RunnerConfig(total_timesteps=300_000),
)
```

纯函数接口（满足 `Agent` 协议）：

```python
state = A2C.init(rng, obs_shape, n_actions, config)
action, log_prob, value, state = A2C.act(state, obs, config=config)
greedy_action = A2C.act_greedy(state, obs, config=config)  # 评估用
state, metrics = A2C.update(state, trajectories, last_value, config=config)
```

---

## 超参数（A2CConfig）

| 字段 | 默认 | 说明 |
|------|------|------|
| `n_steps` | 5 | 经典 A3C/A2C 的 n-step 视野 |
| `num_envs` | 16 | 并行 actor 数量 |
| `lr` | 7e-4 | 学习率 |
| `optimizer` | `"rmsprop"` | `"rmsprop"`（经典）或 `"adam"` |
| `gamma` | 0.99 | 折扣因子 |
| `gae_lambda` | 1.0 | 1.0 = 纯 n-step 优势（经典 A2C） |
| `vf_coef` | 0.5 | value 损失系数 |
| `ent_coef` | 0.01 | 熵奖励系数 |
| `max_grad_norm` | 0.5 | 全局梯度裁剪 |

调参依据见 [RL 算法与调参参考](/research/rl_algorithms_and_tuning)。

---

## 实测结果（CPU）

| 预设 | 贪心评估回报 | 预算 |
|------|------|------|
| `cartpole_a2c` | **500.0 ± 0.0** | 300k 步，约 2 秒 |
| `gridworld_a2c` | **0.9 ± 0.0**（最优路径） | 200k 步 |
