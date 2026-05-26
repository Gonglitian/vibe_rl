"""Tests for the A2C algorithm (synchronous advantage actor-critic)."""

import jax
import jax.numpy as jnp

from vibe_rl.algorithms.a2c import A2C, A2CConfig, A2CState
from vibe_rl.algorithms.ppo.types import ActorCriticParams
from vibe_rl.dataprotocol.transition import PPOTransition
from vibe_rl.env import make
from vibe_rl.env.wrappers import AutoResetWrapper
from vibe_rl.runner import train_a2c
from vibe_rl.runner.config import RunnerConfig


def _make_traj(n_steps, num_envs, obs_dim=4):
    """A dummy (T, N, ...) PPOTransition for update tests."""
    shape = (n_steps, num_envs)
    return PPOTransition(
        obs=jnp.ones((*shape, obs_dim)),
        action=jnp.zeros(shape, dtype=jnp.int32),
        reward=jnp.ones(shape),
        next_obs=jnp.ones((*shape, obs_dim)),
        done=jnp.zeros(shape, dtype=jnp.bool_),
        log_prob=jnp.zeros(shape),
        value=jnp.zeros(shape),
    )


class TestA2CConfig:
    def test_rmsprop_optimizer(self):
        opt = A2CConfig(optimizer="rmsprop").make_optimizer()
        assert opt is not None

    def test_adam_optimizer(self):
        opt = A2CConfig(optimizer="adam").make_optimizer()
        assert opt is not None

    def test_unknown_optimizer_raises(self):
        import pytest

        with pytest.raises(ValueError):
            A2CConfig(optimizer="sgd").make_optimizer()


class TestA2CInit:
    def test_separate_networks(self):
        cfg = A2CConfig(shared_backbone=False)
        state = A2C.init(jax.random.PRNGKey(0), (4,), 2, cfg)
        assert isinstance(state, A2CState)
        assert isinstance(state.params, ActorCriticParams)
        assert int(state.step) == 0

    def test_shared_backbone(self):
        cfg = A2CConfig(shared_backbone=True)
        state = A2C.init(jax.random.PRNGKey(0), (4,), 2, cfg)
        logits, value = state.params(jnp.ones(4))
        assert logits.shape == (2,)
        assert value.shape == ()


class TestA2CAct:
    def test_act_single(self):
        cfg = A2CConfig()
        state = A2C.init(jax.random.PRNGKey(0), (4,), 2, cfg)
        action, log_prob, value, new_state = A2C.act(state, jnp.ones(4), config=cfg)
        assert action.shape == ()
        assert log_prob.shape == ()
        assert value.shape == ()
        # rng advanced
        assert not jnp.array_equal(state.rng, new_state.rng)

    def test_act_batch(self):
        cfg = A2CConfig()
        state = A2C.init(jax.random.PRNGKey(0), (4,), 3, cfg)
        obs = jnp.ones((8, 4))
        actions, log_probs, values, _ = A2C.act_batch(state, obs, config=cfg)
        assert actions.shape == (8,)
        assert log_probs.shape == (8,)
        assert values.shape == (8,)

    def test_act_greedy_deterministic(self):
        cfg = A2CConfig()
        state = A2C.init(jax.random.PRNGKey(0), (4,), 2, cfg)
        a1 = A2C.act_greedy(state, jnp.ones(4), config=cfg)
        a2 = A2C.act_greedy(state, jnp.ones(4), config=cfg)
        assert int(a1) == int(a2)


class TestA2CUpdate:
    def test_update_changes_params(self):
        cfg = A2CConfig(n_steps=5, num_envs=4)
        state = A2C.init(jax.random.PRNGKey(0), (4,), 2, cfg)
        traj = _make_traj(cfg.n_steps, cfg.num_envs)
        last_value = jnp.zeros(cfg.num_envs)
        new_state, metrics = A2C.update(state, traj, last_value, config=cfg)

        assert int(new_state.step) == 1
        # Parameters actually moved
        old = jax.tree.leaves(jax.tree.map(lambda x: x, state.params))
        new = jax.tree.leaves(new_state.params)
        moved = any(
            not jnp.allclose(o, n)
            for o, n in zip(old, new)
            if hasattr(o, "shape")
        )
        assert moved
        assert jnp.isfinite(metrics.total_loss)

    def test_metrics_finite(self):
        cfg = A2CConfig(n_steps=8, num_envs=2)
        state = A2C.init(jax.random.PRNGKey(1), (4,), 2, cfg)
        traj = _make_traj(cfg.n_steps, cfg.num_envs)
        _, metrics = A2C.update(state, traj, jnp.zeros(cfg.num_envs), config=cfg)
        for field in (metrics.total_loss, metrics.actor_loss, metrics.critic_loss, metrics.entropy):
            assert jnp.isfinite(field)


class TestA2CTraining:
    def test_trains_and_improves_on_cartpole(self):
        """End-to-end: A2C should learn a clearly-better-than-random policy."""
        env, params = make("CartPole-v1")
        wenv = AutoResetWrapper(env)
        cfg = A2CConfig(n_steps=5, num_envs=16, lr=7e-4)
        rcfg = RunnerConfig(total_timesteps=200_000, seed=0)

        ts, hist = train_a2c(wenv, params, a2c_config=cfg, runner_config=rcfg)
        assert hist.total_loss.shape[0] > 0
        assert jnp.all(jnp.isfinite(hist.total_loss))

        from vibe_rl.runner import evaluate

        def greedy(state, obs):
            return jnp.argmax(state.params.actor(obs))

        em = evaluate(
            greedy, ts.agent_state, env, params,
            n_episodes=10, max_steps=500, rng=jax.random.PRNGKey(123),
        )
        # Random CartPole policy scores ~20; a trained one should clear 150.
        assert float(em.mean_return) > 150.0
