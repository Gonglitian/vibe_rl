"""Tests for the V-trace off-policy correction primitive.

The headline correctness guarantee is the *reduction property*: with
matched policies (importance ratios = 1) and clip thresholds >= 1,
V-trace value targets equal GAE returns. Several tests pin that, plus a
hand-computed case, importance-weight clipping, terminal handling, JIT
compatibility, numerical robustness, and an end-to-end check using the
real ``ActorCategorical`` network.
"""

import jax
import jax.numpy as jnp
import pytest

from vibe_rl.algorithms.ppo.agent import compute_gae
from vibe_rl.algorithms.ppo.network import ActorCategorical
from vibe_rl.algorithms.vtrace import VTraceReturns, compute_vtrace


def _matched_log_probs(shape):
    """Behavior == target log-probs => importance ratios are exactly 1."""
    lp = jax.random.normal(jax.random.PRNGKey(7), shape)
    return lp, lp


class TestVTraceShapes:
    def test_single_env_shapes(self):
        T = 6
        behavior, target = _matched_log_probs((T,))
        out = compute_vtrace(
            rewards=jnp.ones(T),
            values=jnp.zeros(T),
            dones=jnp.zeros(T),
            last_value=jnp.float32(0.0),
            behavior_log_probs=behavior,
            target_log_probs=target,
            gamma=0.99,
        )
        assert isinstance(out, VTraceReturns)
        assert out.vs.shape == (T,)
        assert out.pg_advantages.shape == (T,)

    def test_vectorized_shapes(self):
        T, N = 5, 4
        behavior, target = _matched_log_probs((T, N))
        out = compute_vtrace(
            rewards=jnp.ones((T, N)),
            values=jnp.zeros((T, N)),
            dones=jnp.zeros((T, N)),
            last_value=jnp.zeros(N),
            behavior_log_probs=behavior,
            target_log_probs=target,
            gamma=0.99,
        )
        assert out.vs.shape == (T, N)
        assert out.pg_advantages.shape == (T, N)


class TestVTraceReducesToGAE:
    """vs == GAE returns when ratios are 1 and clips don't bite."""

    @pytest.mark.parametrize("vtrace_lambda", [1.0, 0.95, 0.5])
    def test_matches_gae_returns_1d(self, vtrace_lambda):
        key = jax.random.PRNGKey(0)
        T = 20
        k1, k2, k3 = jax.random.split(key, 3)
        rewards = jax.random.normal(k1, (T,))
        values = jax.random.normal(k2, (T,))
        dones = (jax.random.uniform(k3, (T,)) < 0.1).astype(jnp.float32)
        last_value = jnp.float32(0.3)
        behavior = jnp.zeros(T)
        target = jnp.zeros(T)  # ratios = 1

        _, gae_returns = compute_gae(
            rewards, values, dones, last_value,
            gamma=0.99, gae_lambda=vtrace_lambda,
        )
        out = compute_vtrace(
            rewards, values, dones, last_value, behavior, target,
            gamma=0.99, vtrace_lambda=vtrace_lambda,
        )
        assert jnp.allclose(out.vs, gae_returns, atol=1e-5)

    def test_matches_gae_returns_2d_with_dones(self):
        key = jax.random.PRNGKey(1)
        T, N = 16, 3
        k1, k2, k3 = jax.random.split(key, 3)
        rewards = jax.random.normal(k1, (T, N))
        values = jax.random.normal(k2, (T, N))
        dones = (jax.random.uniform(k3, (T, N)) < 0.15).astype(jnp.float32)
        last_value = jnp.full((N,), 0.2)
        behavior = jnp.zeros((T, N))
        target = jnp.zeros((T, N))

        _, gae_returns = compute_gae(
            rewards, values, dones, last_value,
            gamma=0.97, gae_lambda=0.9,
        )
        out = compute_vtrace(
            rewards, values, dones, last_value, behavior, target,
            gamma=0.97, vtrace_lambda=0.9,
        )
        assert jnp.allclose(out.vs, gae_returns, atol=1e-5)


class TestVTraceHandComputed:
    """A tiny case computed by hand to lock exact numerics."""

    def test_two_step(self):
        rewards = jnp.array([1.0, 2.0])
        values = jnp.array([0.5, 0.7])
        dones = jnp.array([0.0, 0.0])
        last_value = jnp.float32(0.9)
        behavior = jnp.zeros(2)
        target = jnp.zeros(2)  # ratios = 1

        out = compute_vtrace(
            rewards, values, dones, last_value, behavior, target,
            gamma=0.99, vtrace_lambda=1.0,
        )
        # deltas = [1 + .99*.7 - .5, 2 + .99*.9 - .7] = [1.193, 2.191]
        # acc_1 = 2.191 ; acc_0 = 1.193 + .99*2.191 = 3.36209
        # vs = [3.36209+.5, 2.191+.7] = [3.86209, 2.891]
        assert jnp.allclose(out.vs, jnp.array([3.86209, 2.891]), atol=1e-4)
        # pg_adv_0 = 1 + .99*2.891 - .5 = 3.36209 ; pg_adv_1 = 2 + .99*.9 - .7 = 2.191
        assert jnp.allclose(
            out.pg_advantages, jnp.array([3.36209, 2.191]), atol=1e-4
        )


class TestVTraceImportanceWeighting:
    def test_rho_clipping_caps_value_td(self):
        """Huge positive log-ratios are clipped to clip_rho_threshold."""
        T = 4
        rewards = jnp.ones(T)
        values = jnp.zeros(T)
        dones = jnp.zeros(T)
        last_value = jnp.float32(0.0)
        behavior = jnp.zeros(T)
        target = jnp.full((T,), 50.0)  # rho = exp(50) -> clipped

        capped = compute_vtrace(
            rewards, values, dones, last_value, behavior, target,
            gamma=0.99, clip_rho_threshold=1.0, clip_c_threshold=1.0,
            clip_pg_rho_threshold=1.0,
        )
        # Same scenario but clip at 2.0 should give strictly larger deltas.
        capped2 = compute_vtrace(
            rewards, values, dones, last_value, behavior, target,
            gamma=0.99, clip_rho_threshold=2.0, clip_c_threshold=2.0,
            clip_pg_rho_threshold=2.0,
        )
        assert jnp.all(jnp.isfinite(capped.vs))
        # With larger clip, the (positive) value targets grow.
        assert float(capped2.vs[0]) > float(capped.vs[0])

    def test_lower_target_prob_shrinks_update(self):
        """rho < 1 (target less likely than behavior) down-weights the TD."""
        T = 4
        rewards = jnp.ones(T)
        values = jnp.zeros(T)
        dones = jnp.zeros(T)
        last_value = jnp.float32(0.0)
        behavior = jnp.zeros(T)
        target_low = jnp.full((T,), -2.0)   # rho = exp(-2) ~= 0.135
        target_eq = jnp.zeros(T)            # rho = 1

        low = compute_vtrace(
            rewards, values, dones, last_value, behavior, target_low,
            gamma=0.99,
        )
        eq = compute_vtrace(
            rewards, values, dones, last_value, behavior, target_eq,
            gamma=0.99,
        )
        assert float(low.vs[0]) < float(eq.vs[0])


class TestVTraceDones:
    def test_terminal_cuts_trace(self):
        """A done at step t must stop the bootstrap/trace from leaking."""
        T = 5
        rewards = jnp.array([0.0, 0.0, 1.0, 0.0, 0.0])
        values = jnp.zeros(T)
        # Terminal on step 2: future rewards must not back up past it.
        dones = jnp.array([0.0, 0.0, 1.0, 0.0, 0.0])
        last_value = jnp.float32(10.0)  # large bootstrap, should not reach t<=2
        behavior = jnp.zeros(T)
        target = jnp.zeros(T)
        out = compute_vtrace(
            rewards, values, dones, last_value, behavior, target,
            gamma=0.99, vtrace_lambda=1.0,
        )
        # Step 2 is terminal: vs[2] = reward only (no bootstrap of 10).
        assert jnp.allclose(out.vs[2], 1.0, atol=1e-5)
        # Steps 0,1 only see the reward at step 2, never the bootstrap.
        assert float(out.vs[0]) < 1.0 + 1e-3
        assert float(out.vs[1]) < 1.0 + 1e-3


class TestVTraceNumerics:
    def test_jittable(self):
        f = jax.jit(compute_vtrace, static_argnums=())
        T = 8
        behavior, target = _matched_log_probs((T,))
        out = f(
            jnp.ones(T), jnp.zeros(T), jnp.zeros(T), jnp.float32(0.0),
            behavior, target, 0.99,
        )
        assert out.vs.shape == (T,)

    def test_no_nan_on_extreme_ratios(self):
        T = 6
        rewards = jnp.ones(T)
        values = jnp.zeros(T)
        dones = jnp.zeros(T)
        last_value = jnp.float32(0.0)
        behavior = jnp.zeros(T)
        target = jnp.full((T,), 1e3)  # exp -> inf, must clip cleanly
        out = compute_vtrace(
            rewards, values, dones, last_value, behavior, target, gamma=0.99,
        )
        assert jnp.all(jnp.isfinite(out.vs))
        assert jnp.all(jnp.isfinite(out.pg_advantages))


class TestVTraceWithRealNetwork:
    """End-to-end with the actual ActorCategorical network."""

    def test_matched_network_reduces_to_gae(self):
        key = jax.random.PRNGKey(3)
        k_net, k_obs, k_act = jax.random.split(key, 3)
        net = ActorCategorical(obs_dim=4, n_actions=2, hidden_sizes=(16, 16), key=k_net)

        T = 12
        obs = jax.random.normal(k_obs, (T, 4))
        logits = jax.vmap(net)(obs)
        log_softmax = jax.nn.log_softmax(logits)
        actions = jax.vmap(jax.random.categorical)(
            jax.random.split(k_act, T), logits
        )
        behavior_lp = log_softmax[jnp.arange(T), actions]
        # Target == behavior (same net, same obs/actions) => ratios = 1.
        target_lp = behavior_lp

        rewards = jax.random.normal(jax.random.PRNGKey(11), (T,))
        values = jax.random.normal(jax.random.PRNGKey(12), (T,))
        dones = jnp.zeros(T)
        last_value = jnp.float32(0.0)

        _, gae_returns = compute_gae(
            rewards, values, dones, last_value, gamma=0.99, gae_lambda=1.0,
        )
        out = compute_vtrace(
            rewards, values, dones, last_value, behavior_lp, target_lp,
            gamma=0.99, vtrace_lambda=1.0,
        )
        assert jnp.allclose(out.vs, gae_returns, atol=1e-5)

    def test_perturbed_network_is_finite_and_differs(self):
        key = jax.random.PRNGKey(4)
        k_net, k_obs, k_act, k_pert = jax.random.split(key, 4)
        net = ActorCategorical(4, 2, hidden_sizes=(16, 16), key=k_net)
        net2 = ActorCategorical(4, 2, hidden_sizes=(16, 16), key=k_pert)

        T = 12
        obs = jax.random.normal(k_obs, (T, 4))
        logits_b = jax.vmap(net)(obs)
        actions = jax.vmap(jax.random.categorical)(
            jax.random.split(k_act, T), logits_b
        )
        behavior_lp = jax.nn.log_softmax(logits_b)[jnp.arange(T), actions]
        target_lp = jax.nn.log_softmax(jax.vmap(net2)(obs))[jnp.arange(T), actions]

        rewards = jnp.ones(T)
        values = jnp.zeros(T)
        dones = jnp.zeros(T)
        last_value = jnp.float32(0.0)

        out = compute_vtrace(
            rewards, values, dones, last_value, behavior_lp, target_lp,
            gamma=0.99,
        )
        assert jnp.all(jnp.isfinite(out.vs))
        assert jnp.all(jnp.isfinite(out.pg_advantages))
        # A genuinely different policy should move the targets off the
        # matched (ratio=1) solution.
        matched = compute_vtrace(
            rewards, values, dones, last_value, behavior_lp, behavior_lp,
            gamma=0.99,
        )
        assert not jnp.allclose(out.vs, matched.vs)
