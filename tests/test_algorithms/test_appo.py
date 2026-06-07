"""Single-process tests for the APPO agent (async pieces tested separately).

Covers the learner V-trace update, the JAX<->NumPy weight bridge, rollout
collection, and greedy evaluation. The full async runner is exercised in
``tests/test_runner/test_appo_async.py``.
"""

import jax
import jax.numpy as jnp
import numpy as np

from vibe_rl.algorithms.appo import (
    APPO,
    APPOConfig,
    APPOState,
    load_leaves_into_params,
    params_to_leaves,
)
from vibe_rl.algorithms.ppo.types import ActorCriticParams
from vibe_rl.env import make
from vibe_rl.env.wrappers import AutoResetWrapper


def _dummy_batch(T, N, obs_dim=4, n_actions=2, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "obs": jnp.asarray(rng.standard_normal((T, N, obs_dim)), jnp.float32),
        "action": jnp.asarray(rng.integers(0, n_actions, (T, N)), jnp.int32),
        "reward": jnp.asarray(rng.standard_normal((T, N)), jnp.float32),
        "done": jnp.asarray((rng.uniform(size=(T, N)) < 0.1), jnp.float32),
        "behavior_log_prob": jnp.asarray(
            rng.standard_normal((T, N)) * 0.1 - 0.7, jnp.float32
        ),
        "last_obs": jnp.asarray(rng.standard_normal((N, obs_dim)), jnp.float32),
    }


class TestAPPOInit:
    def test_separate_networks(self):
        cfg = APPOConfig()
        state = APPO.init(jax.random.PRNGKey(0), (4,), 2, cfg)
        assert isinstance(state, APPOState)
        assert isinstance(state.params, ActorCriticParams)
        assert int(state.step) == 0

    def test_optimizer_variants(self):
        for opt in ("adam", "rmsprop"):
            APPOConfig(optimizer=opt).make_optimizer()
        import pytest

        with pytest.raises(ValueError):
            APPOConfig(optimizer="sgd").make_optimizer()


class TestAPPOUpdate:
    def test_update_changes_params_and_is_finite(self):
        cfg = APPOConfig(n_steps=8, num_envs=4)
        state = APPO.init(jax.random.PRNGKey(0), (4,), 2, cfg)
        b = _dummy_batch(8, 4)
        new_state, metrics = APPO.update(
            state, b["obs"], b["action"], b["reward"], b["done"],
            b["behavior_log_prob"], b["last_obs"], config=cfg,
        )
        assert int(new_state.step) == 1
        old = jax.tree_util.tree_leaves(state.params)
        new = jax.tree_util.tree_leaves(new_state.params)
        assert any(not jnp.allclose(o, n) for o, n in zip(old, new, strict=True))
        for m in (
            metrics.total_loss,
            metrics.policy_loss,
            metrics.value_loss,
            metrics.entropy,
        ):
            assert jnp.isfinite(m)

    def test_update_handles_dones(self):
        cfg = APPOConfig(n_steps=6, num_envs=3)
        state = APPO.init(jax.random.PRNGKey(2), (4,), 2, cfg)
        b = _dummy_batch(6, 3, seed=5)
        # force a column of terminals
        done = b["done"].at[:, 0].set(1.0)
        _, metrics = APPO.update(
            state, b["obs"], b["action"], b["reward"], done,
            b["behavior_log_prob"], b["last_obs"], config=cfg,
        )
        assert jnp.isfinite(metrics.total_loss)


class TestWeightBridge:
    def test_roundtrip_exact(self):
        cfg = APPOConfig()
        state = APPO.init(jax.random.PRNGKey(1), (4,), 2, cfg)
        leaves = params_to_leaves(state.params)
        assert all(leaf.dtype == np.float32 for leaf in leaves)

        restored = load_leaves_into_params(state.params, leaves)
        back = params_to_leaves(restored)
        assert len(back) == len(leaves)
        for a, b in zip(leaves, back, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_load_overwrites_values(self):
        cfg = APPOConfig()
        s1 = APPO.init(jax.random.PRNGKey(1), (4,), 2, cfg)
        s2 = APPO.init(jax.random.PRNGKey(2), (4,), 2, cfg)
        # Load s2's leaves into s1's structure -> s1 params become s2's.
        merged = load_leaves_into_params(s1.params, params_to_leaves(s2.params))
        for a, b in zip(
            params_to_leaves(merged), params_to_leaves(s2.params), strict=True
        ):
            np.testing.assert_array_equal(a, b)


class TestCollectAndAct:
    def test_collect_rollout_batch_shapes(self):
        cfg = APPOConfig(n_steps=10, num_envs=4)
        state = APPO.init(jax.random.PRNGKey(0), (4,), 2, cfg)
        env, ep = make("CartPole-v1")
        env = AutoResetWrapper(env)
        keys = jax.random.split(jax.random.PRNGKey(1), 4)
        obs, states = jax.vmap(env.reset, in_axes=(0, None))(keys, ep)
        _, traj, final_obs, _ = APPO.collect_rollout_batch(
            state, obs, states, env.step, ep, config=cfg
        )
        assert traj.obs.shape == (10, 4, 4)
        assert traj.action.shape == (10, 4)
        assert traj.log_prob.shape == (10, 4)
        assert final_obs.shape == (4, 4)

    def test_act_greedy_deterministic(self):
        cfg = APPOConfig()
        state = APPO.init(jax.random.PRNGKey(0), (4,), 2, cfg)
        a1 = APPO.act_greedy(state, jnp.ones(4), config=cfg)
        a2 = APPO.act_greedy(state, jnp.ones(4), config=cfg)
        assert int(a1) == int(a2)
