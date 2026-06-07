"""Pure-functional A2C agent (synchronous Advantage Actor-Critic).

A2C is the synchronous form of A3C (Mnih et al., 2016).  ``num_envs``
parallel actors step in lockstep; an ``n_steps`` rollout is collected
from all of them, and a **single** gradient step is taken on the pooled
batch — no PPO-style clipping, no multiple epochs, no minibatching.

This reuses PPO's actor-critic networks and GAE implementation; the only
difference is the (much simpler) update rule:

    actor_loss  = -(log_prob * stop_gradient(advantage)).mean()
    critic_loss =  0.5 * ((value - return)**2).mean()
    loss        =  actor_loss + vf_coef * critic_loss - ent_coef * entropy

All methods are static pure functions; state is threaded explicitly via
``A2CState``.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import chex
import equinox as eqx
import jax
import jax.numpy as jnp

from vibe_rl.algorithms.a2c.config import A2CConfig
from vibe_rl.algorithms.a2c.types import A2CState
from vibe_rl.algorithms.ppo.agent import compute_gae
from vibe_rl.algorithms.ppo.network import ActorCategorical, ActorCriticShared, Critic
from vibe_rl.algorithms.ppo.types import ActorCriticParams
from vibe_rl.dataprotocol.transition import PPOTransition


class A2CMetrics(NamedTuple):
    total_loss: chex.Array
    actor_loss: chex.Array
    critic_loss: chex.Array
    entropy: chex.Array


class A2C:
    """Namespace for A2C pure functions. Not instantiated."""

    # -- lifecycle ----------------------------------------------------------

    @staticmethod
    def init(
        rng: chex.PRNGKey,
        obs_shape: tuple[int, ...],
        n_actions: int,
        config: A2CConfig,
    ) -> A2CState:
        """Create initial A2C state."""
        import math

        obs_dim = math.prod(obs_shape)
        k1, k2, k3 = jax.random.split(rng, 3)

        if config.shared_backbone:
            params = ActorCriticShared(obs_dim, n_actions, config.hidden_sizes, key=k1)
        else:
            actor = ActorCategorical(obs_dim, n_actions, config.hidden_sizes, key=k1)
            critic = Critic(obs_dim, config.hidden_sizes, key=k2)
            params = ActorCriticParams(actor=actor, critic=critic)

        optimizer = config.make_optimizer()
        opt_state = optimizer.init(eqx.filter(params, eqx.is_array))

        return A2CState(
            params=params,
            opt_state=opt_state,
            step=jnp.zeros((), dtype=jnp.int32),
            rng=k3,
        )

    # -- inference ----------------------------------------------------------

    @staticmethod
    def _forward(params, obs, *, shared_backbone):
        if shared_backbone:
            return params(obs)
        return params.actor(obs), params.critic(obs)

    @staticmethod
    @partial(jax.jit, static_argnames=("config",))
    def act(
        state: A2CState,
        obs: chex.Array,
        *,
        config: A2CConfig,
    ) -> tuple[chex.Array, chex.Array, chex.Array, A2CState]:
        """Sample an action: returns ``(action, log_prob, value, new_state)``."""
        rng, key = jax.random.split(state.rng)
        logits, value = A2C._forward(
            state.params, obs, shared_backbone=config.shared_backbone,
        )
        action = jax.random.categorical(key, logits)
        log_prob = jax.nn.log_softmax(logits)[action]
        return action, log_prob, value, state._replace(rng=rng)

    @staticmethod
    @partial(jax.jit, static_argnames=("config",))
    def act_batch(
        state: A2CState,
        obs: chex.Array,
        *,
        config: A2CConfig,
    ) -> tuple[chex.Array, chex.Array, chex.Array, A2CState]:
        """Vectorized action selection for ``(N, *obs_shape)`` observations."""
        rng, key = jax.random.split(state.rng)
        n_envs = obs.shape[0]
        keys = jax.random.split(key, n_envs)

        if config.shared_backbone:
            logits, values = jax.vmap(state.params)(obs)
        else:
            logits = jax.vmap(state.params.actor)(obs)
            values = jax.vmap(state.params.critic)(obs)

        actions = jax.vmap(jax.random.categorical)(keys, logits)
        log_probs = jax.nn.log_softmax(logits)[jnp.arange(n_envs), actions]
        return actions, log_probs, values, state._replace(rng=rng)

    @staticmethod
    @partial(jax.jit, static_argnames=("config", "explore"))
    def act_greedy(
        state: A2CState,
        obs: chex.Array,
        *,
        config: A2CConfig,
        explore: bool = False,
    ) -> chex.Array:
        """Deterministic (argmax) action for a single obs — for evaluation.

        ``explore`` is accepted for a uniform eval interface but ignored;
        evaluation always uses the greedy action.
        """
        logits, _ = A2C._forward(
            state.params, obs, shared_backbone=config.shared_backbone,
        )
        return jnp.argmax(logits)

    @staticmethod
    @partial(jax.jit, static_argnames=("config",))
    def get_value(state: A2CState, obs: chex.Array, *, config: A2CConfig) -> chex.Array:
        _, value = A2C._forward(
            state.params, obs, shared_backbone=config.shared_backbone,
        )
        return value

    @staticmethod
    @partial(jax.jit, static_argnames=("config",))
    def get_value_batch(
        state: A2CState, obs: chex.Array, *, config: A2CConfig,
    ) -> chex.Array:
        if config.shared_backbone:
            _, values = jax.vmap(state.params)(obs)
        else:
            values = jax.vmap(state.params.critic)(obs)
        return values

    @staticmethod
    @partial(jax.jit, static_argnames=("config",))
    def evaluate_actions(
        params: chex.ArrayTree,
        obs: chex.Array,
        actions: chex.Array,
        *,
        config: A2CConfig,
    ) -> tuple[chex.Array, chex.Array, chex.Array]:
        """Re-evaluate ``(log_prob, value, entropy)`` for ``(obs, action)`` pairs."""
        if config.shared_backbone:
            logits, values = jax.vmap(params)(obs)
        else:
            logits = jax.vmap(params.actor)(obs)
            values = jax.vmap(params.critic)(obs)

        log_softmax = jax.nn.log_softmax(logits)
        log_probs = log_softmax[jnp.arange(obs.shape[0]), actions.astype(jnp.int32)]
        probs = jax.nn.softmax(logits)
        entropy = -jnp.sum(probs * log_softmax, axis=-1)
        return log_probs, values, entropy

    # -- rollout ------------------------------------------------------------

    @staticmethod
    @partial(jax.jit, static_argnames=("env_step_fn", "config"))
    def collect_rollout(
        state: A2CState,
        env_obs: chex.Array,
        env_state: chex.ArrayTree,
        env_step_fn: callable,
        env_params: chex.ArrayTree,
        *,
        config: A2CConfig,
    ):
        """Collect an ``n_steps`` rollout from a single env via ``lax.scan``."""

        def _step(carry, _):
            agent_state, obs, e_state = carry
            action, log_prob, value, agent_state = A2C.act(
                agent_state, obs, config=config,
            )
            rng, step_key = jax.random.split(agent_state.rng)
            agent_state = agent_state._replace(rng=rng)
            next_obs, new_e_state, reward, done, _info = env_step_fn(
                step_key, e_state, action, env_params,
            )
            transition = PPOTransition(
                obs=obs, action=action, reward=reward, next_obs=next_obs,
                done=done, log_prob=log_prob, value=value,
            )
            return (agent_state, next_obs, new_e_state), transition

        (state, final_obs, final_env_state), trajectories = jax.lax.scan(
            _step, (state, env_obs, env_state), None, config.n_steps,
        )
        last_value = A2C.get_value(state, final_obs, config=config)
        return state, trajectories, final_obs, final_env_state, last_value

    @staticmethod
    @partial(jax.jit, static_argnames=("env_step_fn", "config"))
    def collect_rollout_batch(
        state: A2CState,
        env_obs: chex.Array,
        env_states: chex.ArrayTree,
        env_step_fn: callable,
        env_params: chex.ArrayTree,
        *,
        config: A2CConfig,
    ):
        """Collect rollouts from N parallel actors via vmap; fields ``(T, N, ...)``."""
        batch_step = jax.vmap(env_step_fn, in_axes=(0, 0, 0, None))

        def _step(carry, _):
            agent_state, obs, e_states = carry
            actions, log_probs, values, agent_state = A2C.act_batch(
                agent_state, obs, config=config,
            )
            rng, step_key = jax.random.split(agent_state.rng)
            agent_state = agent_state._replace(rng=rng)
            n_envs = obs.shape[0]
            step_keys = jax.random.split(step_key, n_envs)
            next_obs, new_e_states, rewards, dones, _infos = batch_step(
                step_keys, e_states, actions, env_params,
            )
            transition = PPOTransition(
                obs=obs, action=actions, reward=rewards, next_obs=next_obs,
                done=dones, log_prob=log_probs, value=values,
            )
            return (agent_state, next_obs, new_e_states), transition

        (state, final_obs, final_env_states), trajectories = jax.lax.scan(
            _step, (state, env_obs, env_states), None, config.n_steps,
        )
        last_values = A2C.get_value_batch(state, final_obs, config=config)
        return state, trajectories, final_obs, final_env_states, last_values

    # -- update -------------------------------------------------------------

    @staticmethod
    @partial(jax.jit, static_argnames=("config",))
    def update(
        state: A2CState,
        trajectories: PPOTransition,
        last_value: chex.Array,
        *,
        config: A2CConfig,
    ) -> tuple[A2CState, A2CMetrics]:
        """Single synchronous gradient step on the pooled rollout."""
        advantages, returns = compute_gae(
            rewards=trajectories.reward,
            values=trajectories.value,
            dones=trajectories.done,
            last_value=last_value,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )

        batch_size = advantages.size
        flat_obs = trajectories.obs.reshape(batch_size, *trajectories.obs.shape[len(advantages.shape):])
        flat_actions = trajectories.action.reshape(batch_size, *trajectories.action.shape[len(advantages.shape):])
        flat_advantages = advantages.reshape(batch_size)
        flat_returns = returns.reshape(batch_size)

        if config.normalize_advantage:
            flat_advantages = (flat_advantages - flat_advantages.mean()) / (
                flat_advantages.std() + 1e-8
            )

        optimizer = config.make_optimizer()

        def loss_fn(params):
            log_probs, values, entropy = A2C.evaluate_actions(
                params, flat_obs, flat_actions, config=config,
            )
            actor_loss = -(log_probs * jax.lax.stop_gradient(flat_advantages)).mean()
            critic_loss = 0.5 * ((values - flat_returns) ** 2).mean()
            entropy_mean = entropy.mean()
            total = actor_loss + config.vf_coef * critic_loss - config.ent_coef * entropy_mean
            return total, (actor_loss, critic_loss, entropy_mean)

        (total_loss, (actor_loss, critic_loss, entropy_mean)), grads = (
            eqx.filter_value_and_grad(loss_fn, has_aux=True)(state.params)
        )
        updates, new_opt_state = optimizer.update(
            grads, state.opt_state, eqx.filter(state.params, eqx.is_array),
        )
        new_params = eqx.apply_updates(state.params, updates)

        new_state = A2CState(
            params=new_params,
            opt_state=new_opt_state,
            step=state.step + 1,
            rng=state.rng,
        )
        metrics = A2CMetrics(
            total_loss=total_loss,
            actor_loss=actor_loss,
            critic_loss=critic_loss,
            entropy=entropy_mean,
        )
        return new_state, metrics
