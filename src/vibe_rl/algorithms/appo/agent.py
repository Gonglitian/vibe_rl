"""Pure-functional APPO agent (asynchronous PPO with V-trace).

APPO reuses PPO's actor-critic networks and the V-trace primitive
(:mod:`vibe_rl.algorithms.vtrace`). The split of responsibilities mirrors
the async runtime:

- **Collector side** (CPU): :meth:`APPO.act_batch` /
  :meth:`APPO.collect_rollout_batch` roll out ``num_envs`` envs under the
  current (behavior) policy, storing each action's behavior log-prob.
- **Learner side** (GPU): :meth:`APPO.update` recomputes target log-probs
  and values with the *current* params, runs V-trace to get corrected
  value targets and policy-gradient advantages, and takes one gradient
  step (IMPALA-style policy gradient + value regression + entropy bonus).

The module also provides :func:`params_to_leaves` /
:func:`load_leaves_into_params` — the bridge between a JAX/Equinox
parameter pytree and the flat NumPy leaves used by the shared-memory
weight-sync channel.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from vibe_rl.algorithms.appo.config import APPOConfig
from vibe_rl.algorithms.appo.types import APPORollout, APPOState
from vibe_rl.algorithms.ppo.network import ActorCategorical, ActorCriticShared, Critic
from vibe_rl.algorithms.ppo.types import ActorCriticParams
from vibe_rl.algorithms.vtrace import compute_vtrace


class APPOMetrics(NamedTuple):
    total_loss: chex.Array
    policy_loss: chex.Array
    value_loss: chex.Array
    entropy: chex.Array


class APPO:
    """Namespace for APPO pure functions. Not instantiated."""

    # -- lifecycle ----------------------------------------------------------

    @staticmethod
    def init(
        rng: chex.PRNGKey,
        obs_shape: tuple[int, ...],
        n_actions: int,
        config: APPOConfig,
    ) -> APPOState:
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
        return APPOState(
            params=params,
            opt_state=opt_state,
            step=jnp.zeros((), dtype=jnp.int32),
            rng=k3,
        )

    # -- forward helpers (operate on params, for the learner loss) ----------

    @staticmethod
    def _actor_logits(params, obs, *, shared_backbone):
        if shared_backbone:
            logits, _ = jax.vmap(params)(obs)
            return logits
        return jax.vmap(params.actor)(obs)

    @staticmethod
    @partial(jax.jit, static_argnames=("config",))
    def evaluate_actions(
        params: chex.ArrayTree,
        obs: chex.Array,
        actions: chex.Array,
        *,
        config: APPOConfig,
    ) -> tuple[chex.Array, chex.Array, chex.Array]:
        """Return ``(log_probs, values, entropy)`` for ``(obs, action)`` pairs."""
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

    @staticmethod
    @partial(jax.jit, static_argnames=("config",))
    def get_value_batch(
        params: chex.ArrayTree, obs: chex.Array, *, config: APPOConfig
    ) -> chex.Array:
        if config.shared_backbone:
            _, values = jax.vmap(params)(obs)
        else:
            values = jax.vmap(params.critic)(obs)
        return values

    # -- collector side -----------------------------------------------------

    @staticmethod
    @partial(jax.jit, static_argnames=("config",))
    def act_batch(
        state: APPOState,
        obs: chex.Array,
        *,
        config: APPOConfig,
    ) -> tuple[chex.Array, chex.Array, APPOState]:
        """Sample actions for ``(N, *obs_shape)`` obs; return behavior log-probs.

        The critic is intentionally *not* evaluated here — the learner
        recomputes values with its own params, so the collector should not
        waste compute on them.
        """
        rng, key = jax.random.split(state.rng)
        n_envs = obs.shape[0]
        keys = jax.random.split(key, n_envs)
        logits = APPO._actor_logits(
            state.params, obs, shared_backbone=config.shared_backbone
        )
        actions = jax.vmap(jax.random.categorical)(keys, logits)
        log_probs = jax.nn.log_softmax(logits)[jnp.arange(n_envs), actions]
        return actions, log_probs, state._replace(rng=rng)

    @staticmethod
    @partial(jax.jit, static_argnames=("config", "explore"))
    def act_greedy(
        state: APPOState,
        obs: chex.Array,
        *,
        config: APPOConfig,
        explore: bool = False,
    ) -> chex.Array:
        """Deterministic argmax action for a single obs — for evaluation."""
        if config.shared_backbone:
            logits, _ = state.params(obs)
        else:
            logits = state.params.actor(obs)
        return jnp.argmax(logits)

    @staticmethod
    @partial(jax.jit, static_argnames=("env_step_fn", "config"))
    def collect_rollout_batch(
        state: APPOState,
        env_obs: chex.Array,
        env_states: chex.ArrayTree,
        env_step_fn: callable,
        env_params: chex.ArrayTree,
        *,
        config: APPOConfig,
    ) -> tuple[APPOState, APPORollout, chex.Array, chex.ArrayTree]:
        """Collect an ``n_steps`` rollout from ``num_envs`` actors via vmap."""
        batch_step = jax.vmap(env_step_fn, in_axes=(0, 0, 0, None))

        def _step(carry, _):
            agent_state, obs, e_states = carry
            actions, log_probs, agent_state = APPO.act_batch(
                agent_state, obs, config=config
            )
            rng, step_key = jax.random.split(agent_state.rng)
            agent_state = agent_state._replace(rng=rng)
            step_keys = jax.random.split(step_key, obs.shape[0])
            next_obs, new_e_states, rewards, dones, _ = batch_step(
                step_keys, e_states, actions, env_params
            )
            transition = APPORollout(
                obs=obs, action=actions, reward=rewards, done=dones, log_prob=log_probs
            )
            return (agent_state, next_obs, new_e_states), transition

        (state, final_obs, final_env_states), traj = jax.lax.scan(
            _step, (state, env_obs, env_states), None, config.n_steps
        )
        return state, traj, final_obs, final_env_states

    # -- learner side -------------------------------------------------------

    @staticmethod
    @partial(jax.jit, static_argnames=("config",))
    def update(
        state: APPOState,
        obs: chex.Array,
        action: chex.Array,
        reward: chex.Array,
        done: chex.Array,
        behavior_log_prob: chex.Array,
        last_obs: chex.Array,
        *,
        config: APPOConfig,
    ) -> tuple[APPOState, APPOMetrics]:
        """One V-trace gradient step on a streamed ``(T, N, ...)`` batch.

        Args:
            obs: ``(T, N, *obs_shape)`` observations.
            action: ``(T, N)`` actions taken by the behavior policy.
            reward: ``(T, N)`` rewards.
            done: ``(T, N)`` terminal flags.
            behavior_log_prob: ``(T, N)`` log μ(a|s) from the collector.
            last_obs: ``(N, *obs_shape)`` bootstrap observation ``x_T``.
        """
        T, N = reward.shape
        obs_flat = obs.reshape(T * N, *obs.shape[2:])
        action_flat = action.reshape(T * N)
        optimizer = config.make_optimizer()

        def loss_fn(params):
            target_lp_flat, values_flat, entropy_flat = APPO.evaluate_actions(
                params, obs_flat, action_flat, config=config
            )
            target_log_probs = target_lp_flat.reshape(T, N)
            values = values_flat.reshape(T, N)
            last_value = APPO.get_value_batch(params, last_obs, config=config)

            # V-trace inputs are detached: the targets/advantages are fixed
            # w.r.t. params; gradients flow only through the explicit policy
            # and value terms below (IMPALA Eq. 2).
            vt = compute_vtrace(
                rewards=reward,
                values=jax.lax.stop_gradient(values),
                dones=done,
                last_value=jax.lax.stop_gradient(last_value),
                behavior_log_probs=behavior_log_prob,
                target_log_probs=jax.lax.stop_gradient(target_log_probs),
                gamma=config.gamma,
                clip_rho_threshold=config.clip_rho_threshold,
                clip_c_threshold=config.clip_c_threshold,
                clip_pg_rho_threshold=config.clip_pg_rho_threshold,
                vtrace_lambda=config.vtrace_lambda,
            )
            pg_adv = vt.pg_advantages
            if config.normalize_advantage:
                pg_adv = (pg_adv - pg_adv.mean()) / (pg_adv.std() + 1e-8)

            policy_loss = -(jax.lax.stop_gradient(pg_adv) * target_log_probs).mean()
            value_loss = 0.5 * ((values - jax.lax.stop_gradient(vt.vs)) ** 2).mean()
            entropy = entropy_flat.mean()
            total = (
                policy_loss
                + config.vf_coef * value_loss
                - config.ent_coef * entropy
            )
            return total, (policy_loss, value_loss, entropy)

        (total, (policy_loss, value_loss, entropy)), grads = (
            eqx.filter_value_and_grad(loss_fn, has_aux=True)(state.params)
        )
        updates, new_opt_state = optimizer.update(
            grads, state.opt_state, eqx.filter(state.params, eqx.is_array)
        )
        new_params = eqx.apply_updates(state.params, updates)
        new_state = APPOState(
            params=new_params,
            opt_state=new_opt_state,
            step=state.step + 1,
            rng=state.rng,
        )
        return new_state, APPOMetrics(total, policy_loss, value_loss, entropy)


# ---------------------------------------------------------------------------
# JAX pytree <-> flat NumPy leaves (for shared-memory weight sync)
# ---------------------------------------------------------------------------

def params_to_leaves(params: chex.ArrayTree) -> list[np.ndarray]:
    """Flatten the array leaves of a parameter pytree to a list of NumPy arrays.

    Static (non-array) leaves are dropped; the structure is recovered on
    the other side from a template via :func:`load_leaves_into_params`.
    """
    arrays = eqx.filter(params, eqx.is_array)
    leaves = jax.tree_util.tree_leaves(arrays)
    return [np.asarray(leaf, dtype=np.float32) for leaf in leaves]


def load_leaves_into_params(
    template_params: chex.ArrayTree, leaves: list[np.ndarray]
) -> chex.ArrayTree:
    """Rebuild a parameter pytree from flat NumPy *leaves* using a template.

    *template_params* supplies both the tree structure and the static
    (non-array) leaves; the array leaves are replaced by *leaves*.
    """
    arrays = eqx.filter(template_params, eqx.is_array)
    treedef = jax.tree_util.tree_structure(arrays)
    new_arrays = jax.tree_util.tree_unflatten(
        treedef, [jnp.asarray(leaf) for leaf in leaves]
    )
    return eqx.combine(new_arrays, template_params)
