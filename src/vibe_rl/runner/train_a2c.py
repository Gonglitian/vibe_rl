"""A2C training loop — synchronous advantage actor-critic.

Like PPO, the entire loop (collect rollout, compute advantages, take one
gradient step) compiles into a single ``jax.lax.scan``: one JIT
compilation, then the hardware runs at full speed.

A2C runs ``num_envs`` parallel actors in lockstep via ``jax.vmap``.  Each
update consumes ``n_steps * num_envs`` transitions and performs a single
synchronous gradient step.

Usage::

    from vibe_rl.algorithms.a2c import A2CConfig
    from vibe_rl.env import make
    from vibe_rl.env.wrappers import AutoResetWrapper
    from vibe_rl.runner import RunnerConfig, train_a2c

    env, env_params = make("CartPole-v1")
    env = AutoResetWrapper(env)
    a2c_config = A2CConfig(n_steps=5, num_envs=16)
    runner_config = RunnerConfig(total_timesteps=500_000)
    train_state, metrics = train_a2c(
        env, env_params, a2c_config=a2c_config, runner_config=runner_config,
    )
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import chex
import jax

from vibe_rl.algorithms.a2c.agent import A2C
from vibe_rl.algorithms.a2c.config import A2CConfig
from vibe_rl.algorithms.a2c.types import A2CState
from vibe_rl.env.base import EnvParams, EnvState, Environment
from vibe_rl.metrics import MetricsLogger
from vibe_rl.run_dir import RunDir
from vibe_rl.runner.config import RunnerConfig


class A2CTrainState(NamedTuple):
    """Full training state threaded through the scan loop."""

    agent_state: A2CState
    env_obs: chex.Array
    env_state: EnvState
    rng: chex.PRNGKey


class A2CMetricsHistory(NamedTuple):
    """Per-update metrics, each field shape ``(n_updates,)``."""

    total_loss: chex.Array
    actor_loss: chex.Array
    critic_loss: chex.Array
    entropy: chex.Array


def train_a2c(
    env: Environment,
    env_params: EnvParams,
    *,
    a2c_config: A2CConfig,
    runner_config: RunnerConfig,
    obs_shape: tuple[int, ...] | None = None,
    n_actions: int | None = None,
    run_dir: RunDir | None = None,
) -> tuple[A2CTrainState, A2CMetricsHistory]:
    """Train A2C from scratch using a single-JIT ``lax.scan`` loop.

    The environment **must** be wrapped with ``AutoResetWrapper`` so that
    episodes auto-reset inside the scan.

    Returns:
        ``(final_train_state, metrics_history)`` where history fields have
        shape ``(n_updates,)``.
    """
    if obs_shape is None:
        obs_shape = env.observation_space(env_params).shape
    if n_actions is None:
        n_actions = env.action_space(env_params).n

    num_envs = a2c_config.num_envs
    steps_per_update = a2c_config.n_steps * num_envs
    n_updates = runner_config.total_timesteps // steps_per_update

    train_state, history = _train_a2c(
        env, env_params,
        a2c_config=a2c_config,
        obs_shape=obs_shape,
        n_actions=n_actions,
        n_updates=n_updates,
        seed=runner_config.seed,
    )

    if run_dir is not None:
        _write_metrics(run_dir, history, steps_per_update)

    return train_state, history


def _write_metrics(
    run_dir: RunDir, history: A2CMetricsHistory, steps_per_update: int,
) -> None:
    with MetricsLogger(run_dir.log_path()) as logger:
        for i in range(int(history.total_loss.shape[0])):
            logger.write({
                "step": (i + 1) * steps_per_update,
                "total_loss": float(history.total_loss[i]),
                "actor_loss": float(history.actor_loss[i]),
                "critic_loss": float(history.critic_loss[i]),
                "entropy": float(history.entropy[i]),
            })


def _train_a2c(
    env: Environment,
    env_params: EnvParams,
    *,
    a2c_config: A2CConfig,
    obs_shape: tuple[int, ...],
    n_actions: int,
    n_updates: int,
    seed: int,
) -> tuple[A2CTrainState, A2CMetricsHistory]:

    @partial(jax.jit, static_argnames=("_config", "_n_updates", "_num_envs"))
    def _train(rng, _config: A2CConfig, _n_updates: int, _num_envs: int):
        rng, agent_key, env_key = jax.random.split(rng, 3)
        agent_state = A2C.init(agent_key, obs_shape, n_actions, _config)

        env_keys = jax.random.split(env_key, _num_envs)
        env_obs, env_states = jax.vmap(env.reset, in_axes=(0, None))(env_keys, env_params)

        init_state = A2CTrainState(
            agent_state=agent_state, env_obs=env_obs, env_state=env_states, rng=rng,
        )

        def _scan_body(train_state: A2CTrainState, _):
            rng, _ = jax.random.split(train_state.rng)
            agent_state, trajectories, final_obs, final_env_states, last_values = (
                A2C.collect_rollout_batch(
                    train_state.agent_state,
                    train_state.env_obs,
                    train_state.env_state,
                    env.step,
                    env_params,
                    config=_config,
                )
            )
            agent_state, metrics = A2C.update(
                agent_state, trajectories, last_values, config=_config,
            )
            new_train_state = A2CTrainState(
                agent_state=agent_state,
                env_obs=final_obs,
                env_state=final_env_states,
                rng=rng,
            )
            return new_train_state, metrics

        final_state, metrics_history = jax.lax.scan(
            _scan_body, init_state, None, length=_n_updates,
        )
        history = A2CMetricsHistory(
            total_loss=metrics_history.total_loss,
            actor_loss=metrics_history.actor_loss,
            critic_loss=metrics_history.critic_loss,
            entropy=metrics_history.entropy,
        )
        return final_state, history

    rng = jax.random.PRNGKey(seed)
    return _train(rng, a2c_config, n_updates, a2c_config.num_envs)
