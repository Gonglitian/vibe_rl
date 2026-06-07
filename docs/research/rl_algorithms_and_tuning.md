# RL Algorithms, Environments & Fast-Convergence Tuning

A working reference for the algorithms implemented in `vibe-rl`, the
environments they target, and the hyperparameters that make them converge
quickly. Every recommendation here is traceable to a primary source
(paper or technical report) or a high-quality reference implementation
(CleanRL, Stable-Baselines3). Use it as the rationale behind
`src/vibe_rl/configs/presets.py`.

## 1. Foundational technical reports

| Topic | Reference |
|-------|-----------|
| DQN (Atari, target network, replay) | Mnih et al. 2015, *Human-level control through deep RL*, Nature |
| A3C / A2C (advantage actor-critic) | Mnih et al. 2016, *Asynchronous Methods for Deep RL*, arXiv:1602.01783 |
| GAE (advantage estimation) | Schulman et al. 2015, arXiv:1506.02438 |
| PPO (clipped surrogate) | Schulman et al. 2017, arXiv:1707.06347 |
| SAC (max-entropy off-policy) | Haarnoja et al. 2018, arXiv:1801.01290 / 1812.05905 |
| IMPALA / V-trace (scalable actor-learner) | Espeholt et al. 2018, arXiv:1802.01561 |
| "What Matters in On-Policy RL" | Andrychowicz et al. 2021, arXiv:2006.05990 |
| "The 37 Implementation Details of PPO" | Huang et al. 2022, ICLR Blog Track |
| CleanRL (single-file, benchmarked) | Huang et al. 2022, JMLR; docs.cleanrl.dev |
| PureJaxRL (end-to-end JIT RL) | Lu et al. 2022 |

## 2. Algorithm cheat-sheet

### PPO (on-policy, discrete here)
- Collect `n_steps × num_envs` transitions, compute **GAE(γ, λ)**, then do
  several epochs of minibatch SGD on a **clipped** surrogate objective.
- The implementation details that matter most (Huang 2022; Andrychowicz 2021):
  1. **Learning-rate annealing** to 0 over training — the single biggest
     stability lever; without it PPO can collapse late in training
     (we observed non-monotonic CartPole returns at 150k/300k steps,
     recovering to 500 at 500k).
  2. **GAE** with λ≈0.95.
  3. **Advantage normalization at the minibatch level** (implemented).
  4. **Value-function loss clipping** (implemented).
  5. **Entropy bonus** (≈0.01 for discrete control).
  6. Adam with `eps=1e-5`, global grad-norm clip 0.5 (implemented).

### A2C (synchronous A3C)
- A3C's lock-free asynchronous workers (Mnih 2016) do not map onto
  JIT/XLA. The synchronous variant **A2C** runs `num_envs` actors in
  lockstep, pools their experience, and takes **one** gradient step.
  OpenAI found A2C matches or beats A3C on GPUs; PureJaxRL and Stoix both
  use the synchronous design. This is what `vibe-rl` implements.
- Classic recipe: **RMSprop**, `lr≈7e-4`, **n_steps=5**, `num_envs=16`,
  γ=0.99, value coef 0.5, entropy coef 0.01, grad-norm clip 0.5. A2C ⊂
  PPO: it is PPO with one epoch, one minibatch, and no ratio clipping.

### DQN (off-policy, discrete)
- Q-learning with a **target network** and a **replay buffer**; ε-greedy
  exploration annealed from 1.0 to ~0.05.
- CleanRL CartPole-tuned values: `lr=2.5e-4`, `batch=128`,
  `target_network_frequency=500`, `buffer=10k`, `learning_starts=10k`,
  ε decays over the first ~50% of training.

### SAC (off-policy, continuous)
- Twin Q-networks (clipped double-Q), a squashed-Gaussian policy with the
  **tanh log-prob correction**, and an **auto-tuned temperature** α
  targeting entropy `-dim(A)`.
- Pendulum defaults (Haarnoja 2018 / CleanRL / SB3-zoo): `lr=3e-4` for
  all three optimizers, `batch=256`, `τ=0.005`, γ=0.99, buffer 100k–1M,
  256×256 MLPs.

## 3. Environments

| Env | Obs | Action | "Solved" signal |
|-----|-----|--------|-----------------|
| `CartPole-v1` | 4 | Discrete(2) | return → 500 (episode cap) |
| `GridWorld-v0` | 2 | Discrete(4) | return → 0.9 (+1 goal, −0.01/step; 10-step optimal path on the default grid) |
| `Pendulum-v1` | 3 | Box(1) | return → ≳ −200 |

## 4. Verified preset results (CPU, this repo)

These were measured by training the presets and evaluating the **greedy**
policy over 20 episodes:

| Preset | Result | Budget |
|--------|--------|--------|
| `cartpole_a2c` | **500.0 ± 0.0** | 300k steps, ~2 s |
| `gridworld_a2c` | **0.9 ± 0.0** (optimal path) | 200k steps |
| `cartpole_ppo` | **500.0 ± 0.0** | 500k steps, ~8 s |

## 5. V-trace (off-policy correction for async actor-learners)

When actors run ahead of the learner (async/APPO), the data is generated
by a *behavior* policy `μ` a few updates stale relative to the *target*
policy `π`. V-trace (Espeholt et al. 2018, IMPALA, Eq. 1) corrects this
with truncated importance sampling. With `δ_t = ρ_t (r_t + γ V(x_{t+1}) −
V(x_t))` and `ρ_t = min(ρ̄, π/μ)`, `c_t = min(c̄, π/μ)`:

```
v_s = V(x_s) + Σ_{t≥s} γ^{t−s} (Π_{i=s}^{t−1} c_i) δ_t
    ⟺  acc_t = δ_t + γ(1−done_t) c_t · acc_{t+1}   (reverse scan)
pg_advantage_s = ρ_s (r_s + γ v_{s+1} − V(x_s))
```

- `ρ̄` (clip_rho) sets the value fixed point; `c̄ ≤ ρ̄` (clip_c) trades
  variance for contraction speed. Defaults `ρ̄ = c̄ = 1`.
- **Reduction to GAE**: with `μ = π` (ratios = 1) and `c̄ = c̄·λ = λ`, the
  recursion is exactly GAE's, so `v_s` equals GAE returns. V-trace is a
  strict generalization of GAE with clipped importance weights — this
  identity is what `tests/test_algorithms/test_vtrace.py` asserts against
  the trusted `compute_gae`.

Implemented in `src/vibe_rl/algorithms/vtrace.py` as `compute_vtrace(...)`.

## 6. Toward large-scale / distributed RL

The synchronous A2C/PPO design already scales across devices via the
`NamedSharding` mesh in `src/vibe_rl/sharding.py` (data-parallel actors +
optional FSDP). The next step for genuinely large-scale off-policy
throughput is an **IMPALA/V-trace**-style decoupling of actors and a
learner (Espeholt 2018), which corrects for the policy-lag introduced by
asynchrony — the V-trace primitive above is the first piece (Phase A of
the UniLab port plan). That regime still needs a distributed-friendly
replay path; the current `ReplayBuffer` is a single-host NumPy ring
buffer and would need the shared-memory treatment described in
`unilab_async_architecture.md` (Phases B–D).
