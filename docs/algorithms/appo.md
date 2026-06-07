# APPO (Asynchronous PPO with V-trace)

## 算法概述

APPO 把**采样**和**学习**解耦到两个进程,实现 CPU + GPU 异构并行训练:

```
┌───────────────────┐   共享内存 ring buffer   ┌─────────────────────────┐
│  CPU Collector    │ ───────────────────────▶ │   GPU Learner           │
│  num_envs 并行环境 │      RolloutRingBuffer    │  V-trace 梯度更新        │
│  (behavior policy)│ ◀─────────────────────── │  (target policy)        │
└───────────────────┘    共享内存 weight sync    └─────────────────────────┘
```

- **Collector**(CPU 进程):用当前(可能略微滞后的)策略并行跑 `num_envs` 个环境,
  每 `n_steps` 步打包一段 rollout 写入共享内存环形缓冲区,并记录 **behavior 策略**
  下的 log-prob。
- **Learner**(GPU 主进程):从环形缓冲区取数据,用**当前策略**重算 target log-prob
  和 value,跑 **V-trace** 修正后做一步梯度更新,再把新权重发布到共享内存。

两者**并行**:Learner 训练第 k 段时,Collector 已经在产出第 k+1 段。GPU 不再因为等待
CPU 采样而空转 —— 这正是 UniLab 报告 3–10× 加速的来源
(见 [UniLab 异步架构调研](/research/unilab_async_architecture))。

策略滞后(behavior ≠ target)带来的 off-policy 偏差由 **V-trace**(IMPALA)修正。

**参考**: Espeholt et al., *IMPALA*, 2016 (arXiv:1802.01561);UniLab (arXiv:2605.30313)

---

## 与 A2C 的关系

A2C 是**同步**的:一个进程里 `vmap` 采样 → 更新 → 采样,GPU 在采样时空转。
APPO 是 A2C 的**异步**版本:采样在独立 CPU 进程,学习在 GPU,靠共享内存衔接,
并用 V-trace 容忍策略滞后。算法核心损失与 A2C/IMPALA 一致(策略梯度 + value 回归 + 熵),
只是 advantage / value target 来自 `compute_vtrace` 而非 `compute_gae`。

---

## API

```python
from vibe_rl.algorithms.appo import APPOConfig
from vibe_rl.runner import train_appo
from vibe_rl.runner.config import RunnerConfig

config = APPOConfig(n_steps=16, num_envs=16, lr=7e-4, num_slots=4)
state, history = train_appo(
    "CartPole-v1",  # 注意:传 env_id 字符串,Collector 内部自建环境
    appo_config=config,
    runner_config=RunnerConfig(total_timesteps=400_000),
)
```

命令行:

```bash
python scripts/train.py cartpole_appo
python scripts/train.py cartpole_appo --algo.num-envs 32 --algo.collector-device cpu
```

---

## 共享内存 IPC 层(`vibe_rl.ipc`)

APPO 复用一个独立的、**与 JAX 无关**的 IPC 层(POSIX 共享内存 + `multiprocessing`):

| 组件 | 作用 |
|------|------|
| `SharedArray` | POSIX 共享内存块上的 NumPy 视图,零拷贝跨进程 |
| `RolloutRingBuffer` | 有界多字段生产者/消费者队列;两个共享 64 位指针,背压、无撕裂读 |
| `WeightSync` | 扁平化权重缓冲 + 版本号;Learner 发布、Collector 轮询拉取 |

这一层用真实 `spawn` 子进程做了单元测试(`tests/test_ipc/`)。

---

## 超参数(APPOConfig)

| 字段 | 默认 | 说明 |
|------|------|------|
| `n_steps` | 16 | 每段 rollout 的步数 |
| `num_envs` | 16 | Collector 内并行环境数 |
| `num_slots` | 4 | 环形缓冲区槽位数(CPU/GPU 重叠深度) |
| `collector_device` | `"cpu"` | Collector 的 JAX device |
| `lr` | 7e-4 | 学习率 |
| `gamma` | 0.99 | 折扣 |
| `vtrace_lambda` | 1.0 | V-trace(λ) |
| `clip_rho_threshold` | 1.0 | ρ̄,value TD 的重要性比率裁剪 |
| `clip_c_threshold` | 1.0 | c̄,trace 系数裁剪(需 ≤ ρ̄) |
| `vf_coef` / `ent_coef` | 0.5 / 0.01 | value / 熵系数 |

---

## 实测结果(CPU,单机两进程)

| 预设 | 贪心评估回报 | 预算 |
|------|------|------|
| `cartpole_appo` | **500.0 ± 0.0** | 400k 步,约 10 秒 |

> CPU 上 Collector 和 Learner 都在 CPU,主要验证**异步流水线的正确性**(确实能学到最优)。
> 真正的异构加速需在 GPU 机器上部署:Learner 用 GPU,Collector 用 CPU(`collector_device="cpu"`,
> 框架已用 `jax.default_device` 把 Collector 的计算固定在 CPU)。
