"""JIT-compiled evaluation with vmap-parallel episodes.

Rolls out a greedy policy across multiple episodes simultaneously using
``jax.vmap`` and ``jax.lax.while_loop``, avoiding Python-level loops.

Usage::

    eval_metrics = evaluate(
        act_fn, agent_state,
        env, env_params,
        n_episodes=10, max_steps=500,
        rng=jax.random.PRNGKey(99),
    )
    # eval_metrics.mean_return, eval_metrics.std_return, eval_metrics.mean_length
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import chex
import jax
import jax.numpy as jnp

from vibe_rl.env.base import EnvParams, EnvState, Environment


class EvalMetrics(NamedTuple):
    """Aggregated evaluation results."""

    mean_return: chex.Array
    std_return: chex.Array
    mean_length: chex.Array
    min_return: chex.Array
    max_return: chex.Array


class Rollout(NamedTuple):
    """A single recorded trajectory (one episode).

    All array fields have a leading ``max_steps`` axis.  Steps after the
    episode terminated are *invalid* — use ``valid`` (a boolean mask) to
    select real transitions.  This makes the rollout fixed-shape and thus
    JIT/vmap-friendly while still representing variable-length episodes.

    Fields:
        obs:     ``(max_steps, *obs_shape)`` observation at each step.
        action:  ``(max_steps, ...)`` action taken.
        reward:  ``(max_steps,)`` reward received.
        done:    ``(max_steps,)`` terminal flag for the step.
        valid:   ``(max_steps,)`` True for steps that are part of the episode.
        total_return: scalar undiscounted episode return.
        length:  scalar number of valid steps.
    """

    obs: chex.Array
    action: chex.Array
    reward: chex.Array
    done: chex.Array
    valid: chex.Array
    total_return: chex.Array
    length: chex.Array


class _EpisodeCarry(NamedTuple):
    """Per-episode loop state."""

    obs: chex.Array
    env_state: EnvState
    rng: chex.PRNGKey
    total_reward: chex.Array
    length: chex.Array
    done: chex.Array


def evaluate(
    act_fn: callable,
    agent_state: chex.ArrayTree,
    env: Environment,
    env_params: EnvParams,
    *,
    n_episodes: int,
    max_steps: int,
    rng: chex.PRNGKey,
) -> EvalMetrics:
    """Evaluate a greedy policy over multiple episodes in parallel.

    The evaluation is fully JIT-compiled. Each episode runs inside a
    ``lax.while_loop`` (bounded by *max_steps*), and the *n_episodes*
    episodes are vmapped in parallel.

    Args:
        act_fn: ``(agent_state, obs) -> action``  — greedy action selector.
            Must be JIT-compatible and **not** update agent state (pure
            inference). This function should already handle ``explore=False``.
        agent_state: Agent state pytree (broadcast across episodes).
        env: Pure-JAX environment.
        env_params: Environment parameters.
        n_episodes: Number of parallel evaluation episodes.
        max_steps: Maximum steps per episode (must be static for XLA).
        rng: PRNG key; split across episodes.

    Returns:
        ``EvalMetrics`` with mean/std return and mean episode length.
    """

    def _run_episode(key: chex.PRNGKey) -> tuple[chex.Array, chex.Array]:
        """Run one episode, returning (total_reward, length)."""
        key_reset, key_steps = jax.random.split(key)
        obs, env_state = env.reset(key_reset, env_params)

        carry = _EpisodeCarry(
            obs=obs,
            env_state=env_state,
            rng=key_steps,
            total_reward=jnp.float32(0.0),
            length=jnp.int32(0),
            done=jnp.bool_(False),
        )

        def _cond(carry: _EpisodeCarry) -> chex.Array:
            return ~carry.done & (carry.length < max_steps)

        def _body(carry: _EpisodeCarry) -> _EpisodeCarry:
            action = act_fn(agent_state, carry.obs)
            rng, step_key = jax.random.split(carry.rng)
            obs, env_state, reward, done, _info = env.step(
                step_key, carry.env_state, action, env_params,
            )
            return _EpisodeCarry(
                obs=obs,
                env_state=env_state,
                rng=rng,
                total_reward=carry.total_reward + reward,
                length=carry.length + 1,
                done=done,
            )

        final = jax.lax.while_loop(_cond, _body, carry)
        return final.total_reward, final.length

    keys = jax.random.split(rng, n_episodes)
    returns, lengths = jax.vmap(_run_episode)(keys)

    return EvalMetrics(
        mean_return=jnp.mean(returns),
        std_return=jnp.std(returns),
        mean_length=jnp.mean(lengths.astype(jnp.float32)),
        min_return=jnp.min(returns),
        max_return=jnp.max(returns),
    )


# Pre-jitted version for convenience (caller can also jit externally).
jit_evaluate = jax.jit(evaluate, static_argnames=("act_fn", "env", "n_episodes", "max_steps"))


def rollout(
    act_fn: callable,
    agent_state: chex.ArrayTree,
    env: Environment,
    env_params: EnvParams,
    *,
    max_steps: int,
    rng: chex.PRNGKey,
) -> Rollout:
    """Roll out a policy for one episode, recording the full trajectory.

    This is the "data policy rollout" used for dataset collection, video
    rendering, and detailed inspection.  The loop is a fixed-length
    ``lax.scan`` over *max_steps*; once the episode terminates, subsequent
    steps are frozen and marked invalid via the ``valid`` mask, so the
    output is fixed-shape (JIT/vmap-friendly) yet faithfully represents a
    variable-length episode.

    Args:
        act_fn: ``(agent_state, obs) -> action`` action selector. For an
            on-policy data rollout pass the *stochastic* policy; for a
            deterministic rollout pass a greedy selector.
        agent_state: Agent state pytree.
        env: Pure-JAX environment.
        env_params: Environment parameters.
        max_steps: Fixed trajectory length (static for XLA).
        rng: PRNG key.

    Returns:
        A :class:`Rollout` with leading ``max_steps`` axis and a ``valid``
        mask delimiting the real episode.
    """
    key_reset, key_steps = jax.random.split(rng)
    obs0, env_state0 = env.reset(key_reset, env_params)

    class _Carry(NamedTuple):
        obs: chex.Array
        env_state: EnvState
        rng: chex.PRNGKey
        done: chex.Array  # episode already terminated on a previous step

    def _step(carry: _Carry, _):
        action = act_fn(agent_state, carry.obs)
        rng, step_key = jax.random.split(carry.rng)
        next_obs, next_state, reward, done, _info = env.step(
            step_key, carry.env_state, action, env_params,
        )
        # Once the episode has ended, freeze: mask out this and later steps.
        valid = ~carry.done
        masked_reward = jnp.where(valid, reward, 0.0)
        record = (carry.obs, action, masked_reward, done & valid, valid)
        new_carry = _Carry(
            obs=next_obs,
            env_state=next_state,
            rng=rng,
            done=carry.done | done,
        )
        return new_carry, record

    init = _Carry(obs=obs0, env_state=env_state0, rng=key_steps, done=jnp.bool_(False))
    _, (obs, action, reward, done, valid) = jax.lax.scan(
        _step, init, None, length=max_steps,
    )

    return Rollout(
        obs=obs,
        action=action,
        reward=reward,
        done=done,
        valid=valid,
        total_return=jnp.sum(reward),
        length=jnp.sum(valid.astype(jnp.int32)),
    )
