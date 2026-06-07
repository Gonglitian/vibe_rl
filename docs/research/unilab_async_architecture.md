# UniLab Async Heterogeneous Training — Architecture Notes & JAX Port Plan

UniLab ([repo](https://github.com/unilabsim/UniLab), [paper](https://arxiv.org/abs/2605.30313))
is a heterogeneous RL training framework that decouples CPU-parallel
simulation from a GPU learner via a shared-memory IPC layer, with a
reported 3–10× wall-clock speedup over GPU-coupled pipelines. This doc
distills its design (with file:line refs into our local clone at
`refs/UniLab/`) and maps it onto a JAX equivalent for `vibe-rl`.

## 1. Process topology

UniLab spawns exactly **two processes** with `mp.get_context("spawn")`:

- **Main process** — orchestrator + **learner**. Runs the policy update on
  GPU/MPS/ROCm. Defined in
  `src/unilab/ipc/async_runner.py` lines 17, 94–99.
- **Collector subprocess** — single worker holding **N parallel
  environments** (not one process per env). Spawned at
  `async_runner.py:94–99`.

So scaling parallel envs is in-process (vectorized), and the
asynchrony lives at the worker/learner boundary.

## 2. Shared-memory IPC

The IPC layer (`src/unilab/ipc/`) uses **POSIX
`multiprocessing.shared_memory.SharedMemory`** for the data planes and
**`torch.share_memory_()`** tensors for tiny synchronization counters.

### On-policy: ring buffer (`rollout_ring_buffer.py`)

- One named SHM block **per field** (`obs`, `actions`, `rewards`, …),
  allocated at lines 67–74; viewed as `np.ndarray(buffer=shm.buf)` on
  both sides.
- Shape per slot: `(num_slots, num_envs, num_steps, ...)`. Default
  `num_slots=4` (`appo_runner.py:239`).
- Two shared int64 pointers — `_write_ptr`, `_read_ptr` —
  `torch.zeros(1, dtype=torch.int64).share_memory_()` (lines 77–78).
- **Mostly lock-free**: pointer increments are under
  `get_lock()` (lines 110–112), but actual data writes/reads are
  unsynchronized because the slot a producer is writing is never the
  slot a consumer is reading.

### Off-policy: packed CPU buffer (`replay_buffer.py`)

- A single contiguous tensor of shape `(capacity, total_dim)`
  (line 47), where one row packs `[obs, next_obs, action, reward, done,
  truncated, …]`.
- An atomic ring pointer (line 102, 148) with no explicit locks — the
  producer increments, the sampler reads with modular indexing.

### Producer/consumer protocol

- Worker fills the current slot for `steps_per_env` steps, then calls
  `signal_write_done()` (`appo_worker.py:395` → `rollout_ring_buffer.py:110`).
- Learner polls `available()` via `wait_for_data(timeout=…)`
  (`appo_runner.py:322`), reads `numpy_views()`, copies to device, then
  `advance_read()` (lines 347–349).
- Back-pressure: if the learner falls behind by more than `num_slots`,
  the writer wraps and **overwrites** stale slots; `read_ptr` is clamped
  to `write_ptr − num_slots` to keep reads consistent
  (`rollout_ring_buffer.py:92–99`).

## 3. Off-policy double-buffer pipeline

`replay_pipelines/cpu_pinned_double_buffer.py` is the SAC/TD3
equivalent: a **two-deep** pinned-memory pipeline.

- Two `torch.empty(...).share_memory_()` pinned CPU slots (lines 117–119).
- A background **H2D thread** (`collector_h2d_worker`, lines 111–116)
  pushes shared-slot → GPU-slot using either a native C++ extension on a
  CUDA stream (`native_h2d.py:127–138`) or a `non_blocking=True` copy on
  a side stream.
- Two GPU slots labeled **hot** (current training batch) and **cold**
  (next batch being filled by H2D). On each step they swap
  (lines 449–462). Net effect: training never waits for H2D.
- Prefetching: the learner triggers `start_prepare(iteration + 1)`
  *inside* the current training step
  (`double_buffer_runner.py:417–425`).

## 4. Weight sync (learner → workers)

`ipc/weight_sync.py` keeps **one shared-memory buffer** of flattened
weights plus a **version counter**.

- Learner serializes its `state_dict` into the SHM buffer and bumps the
  version (lines 67–76; called at `appo_runner.py:360, 510`).
- Worker polls the version at the top of every env step loop
  (`appo_worker.py:240`); when it changes, it calls
  `read_weights_into(state_dict)` (lines 102–126) — non-blocking, no
  handshake.

This is **no back-pressure on the learner**: the worker can be using
weights v(t) while the learner is already on v(t+1) — i.e., this is
genuine off-policy w.r.t. the behavior policy.

## 5. APPO (= async PPO with V-trace)

UniLab's APPO (`algos/torch/hora/`) is the canonical user of the IPC
layer:

- Behavior policy on the worker drifts behind the target policy on the
  learner by a few weight versions.
- The learner re-evaluates target log-probs on the stored
  (`obs`, `action`) batches (`appo_learner.py:134–139`).
- **V-trace off-policy correction** (Espeholt 2018 / IMPALA): importance
  ratios `rho = exp(target_logp − behavior_logp)` are clipped at
  `vtrace_clip_rho` (default 1.0, `appo_runner.py:200`), and advantages
  are recomputed via `vtrace_advantages(...)` (`appo_learner.py:150–160`).

So the recipe for **doing async PPO without it diverging** is unchanged
from IMPALA: weight-version drift + V-trace.

## 6. Failure handling

- `ipc/collector_error.py` wraps the worker subprocess; any exception
  (including segfault/OOM) is captured, serialized with a formatted
  traceback, and sent through a pipe to the parent (`async_runner.py:119–122`).
- The main loop polls `_check_collector_alive()` (`appo_runner.py:324`)
  and shuts down all SHM resources cleanly (`async_runner.py:148–152`).

## 7. Sizing / memory budget

`ipc/memory_budget.py` gives static estimators (no autotune):

- APPO total ≈ `num_slots × num_envs × steps_per_env × per-field bytes`
  (lines 44–67).
- Off-policy ≈ replay capacity × packed row width × 4B + 2 ×
  double-buffer slot bytes (lines 13–41).
- `warn_if_over_budget()` compares against `/proc/meminfo` (lines 90–118).

## 8. Where the 3–10× comes from

1. **CPU/GPU parallelism** — while GPU trains on batch B, CPU rolls out
   batch A. Vanilla on-policy PPO leaves the GPU idle during rollout;
   APPO removes that stall.
2. **Async H2D on a side stream** — the compute stream never waits for
   host→device copies.
3. **Lock-free reads** — only pointer increments lock; data reads do
   not.
4. **Packed replay** — contiguous storage cuts cache misses.
5. **Prefetching across iterations** — next batch is staged inside the
   current step.

---

# Port plan to JAX (vibe-rl)

The core ideas are language-agnostic. JAX gives us one extra constraint:
**JAX arrays are XLA-owned**, so the shared-memory side must use
**NumPy** arrays backed by `multiprocessing.shared_memory.SharedMemory`,
with `jnp.asarray(...)` (or `jax.device_put`) at the GPU boundary.

| UniLab piece | JAX equivalent | New file |
|---|---|---|
| `ipc/shared_buffer.py` | NumPy `ndarray` over POSIX SHM | `src/vibe_rl/ipc/shm.py` |
| `ipc/rollout_ring_buffer.py` | Same design, `np.int64` ptrs in SHM, `multiprocessing.Lock` for ptr CAS | `src/vibe_rl/ipc/rollout_ring_buffer.py` |
| `ipc/replay_buffer.py` | Packed NumPy buffer; sample → `jnp.asarray` | `src/vibe_rl/ipc/replay_buffer_shm.py` |
| `replay_pipelines/cpu_pinned_double_buffer.py` | Two NumPy slots + background thread doing `jax.device_put` on a JAX stream | `src/vibe_rl/ipc/double_buffer.py` |
| `ipc/weight_sync.py` | Flatten JAX pytree → `np.asarray` → SHM + version counter | `src/vibe_rl/ipc/weight_sync.py` |
| `ipc/async_runner.py` | `mp.get_context("spawn")` orchestrator | `src/vibe_rl/runner/async_runner.py` |
| `hora/appo_learner.py` | `compute_vtrace` (JAX `lax.scan`) + PPO-style loss | `src/vibe_rl/algorithms/appo/{config,agent}.py` |
| `hora/appo_worker.py` | Per-step `act_batch` + collect on CPU JAX device | `src/vibe_rl/algorithms/appo/worker.py` |

## Phased proposal

1. **Phase A — V-trace as a synchronous JAX function** ✅ **DONE**:
   `src/vibe_rl/algorithms/vtrace.py` adds `compute_vtrace(...)` (returning
   `VTraceReturns(vs, pg_advantages)`) in the same reverse-`lax.scan` style
   as `compute_gae`, following the seed_rl/IMPALA reference. Tested in
   `tests/test_algorithms/test_vtrace.py` (14 cases), anchored by the
   **reduction property**: with matched policies and clips ≥ 1, V-trace
   `vs` is bit-for-bit GAE returns — a strong cross-check against the
   already-trusted GAE path. This unlocks correct off-policy correction
   without touching IPC; its consumer is APPO (Phase C). See the V-trace
   reference box in `rl_algorithms_and_tuning.md`.
2. **Phase B — SHM ring buffer + weight sync** ✅ **DONE**:
   `src/vibe_rl/ipc/` ships `SharedArray` (POSIX shm + NumPy view),
   `RolloutRingBuffer` (bounded multi-field producer/consumer with two
   shared 64-bit pointers; back-pressure, no torn reads), and `WeightSync`
   (flattened-leaves buffer + version counter). The layer is intentionally
   JAX-free. Verified with real `spawn` subprocesses in
   `tests/test_ipc/test_ipc.py` (7 cases): cross-process views,
   producer/consumer ordering under a slow consumer, stop-event wakeups,
   and versioned weight publish/pull.
3. **Phase C — APPO algorithm + async runner** ✅ **DONE**:
   `src/vibe_rl/algorithms/appo/` (config, V-trace learner update, collector
   `act_batch`/`collect_rollout_batch`, and the JAX↔NumPy weight bridge) plus
   `src/vibe_rl/runner/appo_runner.py` (`train_appo`). One spawned collector
   process runs `num_envs` vmapped envs **pinned to the CPU device via
   `jax.default_device(jax.devices("cpu")[0])`** (robust against JAX's eager
   import — see "Key risks" below) and streams rollouts to the learner, which
   takes V-trace gradient steps and republishes weights every update. The
   collector stores *behavior* log-probs; the learner recomputes *target*
   log-probs, so the bounded policy lag is corrected by V-trace. End-to-end
   it learns CartPole to **500.0 ± 0.0** on CPU in seconds
   (`tests/test_runner/test_appo_async.py`). Exposed as the `cartpole_appo`
   preset and `python scripts/train.py cartpole_appo`.
4. **Phase D — Off-policy async double buffer** for SAC/DQN ⏳ **DEFERRED
   (deployment-time optimization)**: the IPC layer from Phase B already
   generalizes — an off-policy collector would fill a shared-memory replay
   buffer that the learner samples concurrently. The remaining UniLab-specific
   piece is the *pinned-memory H2D double buffer*, whose only benefit is
   overlapping host→device copies with compute. JAX exposes no pinned-memory
   API and the effect is unmeasurable on CPU, so shipping it blind would be
   unverifiable; it is best implemented and benchmarked directly on the target
   GPU. The async-decoupling correctness it depends on is already proven by
   Phase C.

This sequencing keeps each phase independently testable and reversible.
Phase A alone is a self-contained correctness improvement; Phases B–C
deliver the full async actor-learner system (the A3C/IMPALA goal). Phase D
is a perf optimization layered on the same foundation.

## Key risks specific to JAX

- **No native pinned memory API in JAX** — we'll get the H2D speedup
  via `jax.device_put` with `donate_argnums` on the receiving side, but
  may not match a pure CUDA-stream copy. Worth measuring.
- **JAX's `multiprocessing` interaction** — *resolved in Phase C.* The
  obvious plan (set `JAX_PLATFORMS=cpu` before `import jax` in the worker)
  does not survive contact with reality: importing `vibe_rl` pulls JAX in
  eagerly, so the env var is too late. Instead the collector pins **by
  device** — `with jax.default_device(jax.devices("cpu")[0]):` — which
  works no matter when JAX initialized. The learner keeps the default
  (GPU) device. Trade-off: the collector still creates a CUDA *context*
  (a few hundred MB) even though its compute stays on CPU; if that matters,
  launch the collector with `CUDA_VISIBLE_DEVICES=""` so JAX sees no GPU at
  all. Processes are started with `mp.get_context("spawn")`, and all
  `multiprocessing` sync primitives are created from that same spawn
  context (a fork-context `Value` cannot be shared into a spawn child).
- **PyTree flattening for weight sync** — `jax.tree_util.tree_flatten`
  gives a `(leaves, treedef)` pair; `treedef` is fixed once at startup,
  so workers can hold a copy and just `treedef.unflatten(np_leaves)` on
  refresh. This is cleaner than torch's named-state-dict approach.

## Verdict

UniLab's design is well-engineered and directly applicable. The
**single most important borrowable idea** — independent of whether we
build the full multi-process system — is the combination of **weight
version drift + V-trace**, which is what makes async PPO numerically
sound. That much should land in `vibe-rl` regardless of which Phase
we stop at.
