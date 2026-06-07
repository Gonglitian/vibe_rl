"""Asynchronous APPO runner — CPU collector(s) + GPU learner.

Two processes (UniLab topology, see
``docs/research/unilab_async_architecture.md``):

- a **collector** subprocess runs ``num_envs`` vmapped envs on CPU and
  streams ``(T, N, ...)`` rollouts into a shared-memory ring buffer under
  the current behavior policy;
- the **learner** (this process) pulls rollouts, takes a V-trace gradient
  step on its accelerator, and publishes new weights back through the
  shared-memory weight-sync channel.

The two run concurrently: while the learner trains on rollout *k*, the
collector is already producing rollout *k+1*. V-trace corrects for the
resulting policy lag.

**Important:** this module is kept import-time JAX-free so the spawned
collector can select its JAX platform (CPU) *before* JAX initializes. All
JAX / APPO imports happen lazily inside the functions.
"""

from __future__ import annotations

import multiprocessing as mp
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from vibe_rl.runner.config import RunnerConfig

if TYPE_CHECKING:  # avoid importing optax/jax at module load
    from vibe_rl.algorithms.appo.config import APPOConfig
    from vibe_rl.algorithms.appo.types import APPOState
    from vibe_rl.run_dir import RunDir


class APPOMetricsHistory(NamedTuple):
    """Per-update learner metrics, each field shape ``(n_updates,)``."""

    total_loss: np.ndarray
    policy_loss: np.ndarray
    value_loss: np.ndarray
    entropy: np.ndarray


# ---------------------------------------------------------------------------
# Collector subprocess
# ---------------------------------------------------------------------------

def _collector_worker(
    env_id: str,
    config_dict: dict,
    obs_shape: tuple[int, ...],
    n_actions: int,
    seed: int,
    ring_handle,
    ws_handle,
    stop_event,
    error_send,
) -> None:
    """Entry point for the collector process.

    All JAX work is explicitly pinned to ``config.collector_device`` (CPU
    by default) via :func:`jax.default_device`. We pin by *device* rather
    than the ``JAX_PLATFORMS`` env var because importing ``vibe_rl`` pulls
    in JAX eagerly, so the env var can no longer be set early enough; the
    device context, by contrast, works regardless of import timing and
    keeps the collector off the learner's accelerator.
    """
    try:
        import jax

        from vibe_rl.algorithms.appo.agent import APPO, load_leaves_into_params
        from vibe_rl.algorithms.appo.config import APPOConfig
        from vibe_rl.env import make
        from vibe_rl.env.wrappers import AutoResetWrapper
        from vibe_rl.ipc import RolloutRingBuffer, WeightSync

        config = APPOConfig(**config_dict)
        device = jax.devices(config.collector_device)[0]
        ring = RolloutRingBuffer.attach(ring_handle)
        wsync = WeightSync.attach(ws_handle)

        with jax.default_device(device):
            env, env_params = make(env_id)
            env = AutoResetWrapper(env)
            state = APPO.init(jax.random.PRNGKey(seed), obs_shape, n_actions, config)

            env_keys = jax.random.split(jax.random.PRNGKey(seed + 1), config.num_envs)
            env_obs, env_states = jax.vmap(env.reset, in_axes=(0, None))(
                env_keys, env_params
            )

            local_version = -1
            while not stop_event.is_set():
                # Pull fresh weights when the learner publishes a new version.
                if wsync.version > local_version:
                    version, leaves = wsync.read_leaves()
                    state = state._replace(
                        params=load_leaves_into_params(state.params, leaves)
                    )
                    local_version = version

                state, traj, final_obs, env_states = APPO.collect_rollout_batch(
                    state, env_obs, env_states, env.step, env_params, config=config
                )
                env_obs = final_obs

                data = {
                    "obs": np.asarray(traj.obs, dtype=np.float32),
                    "action": np.asarray(traj.action, dtype=np.int32),
                    "reward": np.asarray(traj.reward, dtype=np.float32),
                    "done": np.asarray(traj.done, dtype=np.float32),
                    "behavior_log_prob": np.asarray(traj.log_prob, dtype=np.float32),
                    "last_obs": np.asarray(final_obs, dtype=np.float32),
                }
                if not ring.put(data, stop=stop_event):
                    break

        ring.close()
        wsync.close()
    except Exception:  # noqa: BLE001 - report any failure to the learner
        import contextlib
        import traceback

        with contextlib.suppress(Exception):
            error_send.send(traceback.format_exc())


# ---------------------------------------------------------------------------
# Learner (this process)
# ---------------------------------------------------------------------------

def _learner_get(ring, stop, error_recv, proc, poll_timeout: float = 2.0):
    """Block for the next rollout while staying responsive to a dead or
    crashed collector."""
    while True:
        if error_recv.poll():
            raise RuntimeError("APPO collector crashed:\n" + error_recv.recv())
        try:
            return ring.get(stop=stop, timeout=poll_timeout)
        except TimeoutError:
            if not proc.is_alive():
                if error_recv.poll():
                    raise RuntimeError(
                        "APPO collector crashed:\n" + error_recv.recv()
                    ) from None
                raise RuntimeError(
                    "APPO collector died without producing data"
                ) from None
            # collector alive but slow — keep waiting
            continue


def train_appo(
    env_id: str,
    *,
    appo_config: APPOConfig,
    runner_config: RunnerConfig,
    obs_shape: tuple[int, ...] | None = None,
    n_actions: int | None = None,
    run_dir: RunDir | None = None,
) -> tuple[APPOState, APPOMetricsHistory]:
    """Train APPO asynchronously: one CPU collector, one learner.

    Returns ``(final_state, history)`` where history fields have shape
    ``(n_updates,)``. ``n_updates = total_timesteps // (n_steps * num_envs)``.
    """
    import dataclasses

    import jax
    import jax.numpy as jnp

    from vibe_rl.algorithms.appo.agent import APPO, params_to_leaves
    from vibe_rl.env import make
    from vibe_rl.ipc import RolloutRingBuffer, WeightSync
    from vibe_rl.metrics import MetricsLogger

    ctx = mp.get_context("spawn")

    env, env_params = make(env_id)
    if obs_shape is None:
        obs_shape = env.observation_space(env_params).shape
    if n_actions is None:
        n_actions = env.action_space(env_params).n

    # Learner state lives on this process's default device (GPU in prod).
    state = APPO.init(
        jax.random.PRNGKey(runner_config.seed), obs_shape, n_actions, appo_config
    )

    T, N = appo_config.n_steps, appo_config.num_envs
    field_shapes = {
        "obs": (T, N, *obs_shape),
        "action": (T, N),
        "reward": (T, N),
        "done": (T, N),
        "behavior_log_prob": (T, N),
        "last_obs": (N, *obs_shape),
    }
    field_dtypes = {
        "obs": "<f4",
        "action": "<i4",
        "reward": "<f4",
        "done": "<f4",
        "behavior_log_prob": "<f4",
        "last_obs": "<f4",
    }
    ring = RolloutRingBuffer.create(
        appo_config.num_slots, field_shapes, field_dtypes, ctx=ctx
    )

    leaves = params_to_leaves(state.params)
    wsync = WeightSync.from_leaves(leaves, ctx=ctx)
    wsync.write(leaves)  # publish initial weights (version 1)

    stop = ctx.Event()
    error_recv, error_send = ctx.Pipe(False)
    config_dict = dataclasses.asdict(appo_config)
    proc = ctx.Process(
        target=_collector_worker,
        args=(
            env_id, config_dict, tuple(obs_shape), int(n_actions),
            runner_config.seed + 777, ring.handle(), wsync.handle(),
            stop, error_send,
        ),
        daemon=True,
    )
    proc.start()

    steps_per_update = T * N
    n_updates = runner_config.total_timesteps // steps_per_update

    hist_total, hist_policy, hist_value, hist_entropy = [], [], [], []

    try:
        for _ in range(n_updates):
            batch = _learner_get(ring, stop, error_recv, proc)
            if batch is None:
                break

            state, metrics = APPO.update(
                state,
                jnp.asarray(batch["obs"]),
                jnp.asarray(batch["action"]),
                jnp.asarray(batch["reward"]),
                jnp.asarray(batch["done"]),
                jnp.asarray(batch["behavior_log_prob"]),
                jnp.asarray(batch["last_obs"]),
                config=appo_config,
            )
            # Publish updated weights for the collector to pick up.
            wsync.write(params_to_leaves(state.params))

            hist_total.append(float(metrics.total_loss))
            hist_policy.append(float(metrics.policy_loss))
            hist_value.append(float(metrics.value_loss))
            hist_entropy.append(float(metrics.entropy))
    finally:
        stop.set()
        proc.join(timeout=30.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5.0)
        ring.close(unlink=True)
        wsync.close(unlink=True)

    history = APPOMetricsHistory(
        total_loss=np.asarray(hist_total, dtype=np.float32),
        policy_loss=np.asarray(hist_policy, dtype=np.float32),
        value_loss=np.asarray(hist_value, dtype=np.float32),
        entropy=np.asarray(hist_entropy, dtype=np.float32),
    )

    if run_dir is not None:
        with MetricsLogger(run_dir.log_path()) as logger:
            for i in range(len(hist_total)):
                logger.write({
                    "step": (i + 1) * steps_per_update,
                    "total_loss": hist_total[i],
                    "policy_loss": hist_policy[i],
                    "value_loss": hist_value[i],
                    "entropy": hist_entropy[i],
                })

    return state, history
