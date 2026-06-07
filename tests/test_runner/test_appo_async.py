"""End-to-end test for the asynchronous APPO runner.

Spawns a real CPU collector subprocess + learner and verifies the whole
shared-memory pipeline (ring buffer + V-trace update + weight sync)
actually learns CartPole. Kept to a modest budget so it runs in well
under a minute on CPU; the internal timeouts guarantee it fails rather
than hangs if the IPC ever deadlocks.
"""

import jax
import jax.numpy as jnp

from vibe_rl.algorithms.appo import APPOConfig
from vibe_rl.env import make
from vibe_rl.runner import evaluate
from vibe_rl.runner.appo_runner import APPOMetricsHistory, train_appo
from vibe_rl.runner.config import RunnerConfig


def test_async_appo_learns_cartpole():
    cfg = APPOConfig(n_steps=16, num_envs=16, lr=7e-4, ent_coef=0.01)
    rcfg = RunnerConfig(total_timesteps=200_000, seed=0)

    state, history = train_appo("CartPole-v1", appo_config=cfg, runner_config=rcfg)

    assert isinstance(history, APPOMetricsHistory)
    assert history.total_loss.shape[0] > 0
    assert bool(jnp.all(jnp.isfinite(jnp.asarray(history.total_loss))))

    env, ep = make("CartPole-v1")

    def greedy(s, o):
        return jnp.argmax(s.params.actor(o))

    em = evaluate(
        greedy, state, env, ep,
        n_episodes=10, max_steps=500, rng=jax.random.PRNGKey(123),
    )
    # Random CartPole ~ 20; the async learner should clear this comfortably.
    assert float(em.mean_return) > 120.0


def test_async_appo_history_length():
    cfg = APPOConfig(n_steps=8, num_envs=8)
    rcfg = RunnerConfig(total_timesteps=8 * 8 * 20, seed=0)  # exactly 20 updates
    _, history = train_appo("CartPole-v1", appo_config=cfg, runner_config=rcfg)
    assert history.total_loss.shape[0] == 20
