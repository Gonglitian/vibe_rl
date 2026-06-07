#!/usr/bin/env python3
"""Unified training script with preset selection.

Select a preset configuration and optionally override any field::

    python scripts/train.py cartpole_ppo
    python scripts/train.py cartpole_ppo --algo.lr 1e-3
    python scripts/train.py pendulum_sac --runner.total_timesteps 500000
    python scripts/train.py cartpole_ppo --help
"""

from __future__ import annotations

import jax

from vibe_rl.algorithms.a2c.config import A2CConfig
from vibe_rl.algorithms.appo.config import APPOConfig
from vibe_rl.algorithms.dqn.config import DQNConfig
from vibe_rl.algorithms.ppo.config import PPOConfig
from vibe_rl.algorithms.sac.config import SACConfig
from vibe_rl.configs import TrainConfig, cli
from vibe_rl.env import make
from vibe_rl.env.wrappers import AutoResetWrapper
from vibe_rl.run_dir import RunDir
from vibe_rl.runner import evaluate, train_a2c, train_dqn, train_ppo, train_sac
from vibe_rl.runner.appo_runner import train_appo


def _algo_name(algo: object) -> str:
    """Return a short name for the algorithm config."""
    if isinstance(algo, PPOConfig):
        return "ppo"
    if isinstance(algo, A2CConfig):
        return "a2c"
    if isinstance(algo, APPOConfig):
        return "appo"
    if isinstance(algo, DQNConfig):
        return "dqn"
    if isinstance(algo, SACConfig):
        return "sac"
    return type(algo).__name__.lower()


def _eval_actor_critic(env_id, agent_state, config, runner_config):
    """Greedy evaluation for on-policy actor-critic agents (PPO/A2C)."""
    import jax.numpy as jnp

    eval_env, eval_params = make(env_id)

    def greedy_act_fn(state, obs):
        if config.shared_backbone:
            logits, _ = state.params(obs)
        else:
            logits = state.params.actor(obs)
        return jnp.argmax(logits)

    return evaluate(
        greedy_act_fn,
        agent_state,
        eval_env,
        eval_params,
        n_episodes=runner_config.eval_episodes,
        max_steps=1000,
        rng=jax.random.PRNGKey(runner_config.seed + 12345),
    )


def main(config: TrainConfig) -> None:
    env, env_params = make(config.env_id)
    env = AutoResetWrapper(env)
    env_params = env.default_params()

    algo = config.algo

    # Create a RunDir for this experiment
    experiment_name = f"{config.env_id}_{_algo_name(algo)}"
    run_dir = RunDir(experiment_name)
    run_dir.save_config(config)
    print(f"Run directory: {run_dir.root}")

    if isinstance(algo, PPOConfig):
        train_state, metrics = train_ppo(
            env,
            env_params,
            ppo_config=algo,
            runner_config=config.runner,
            run_dir=run_dir,
        )
        final_loss = float(metrics.total_loss[-1])
        final_entropy = float(metrics.entropy[-1])
        eval_metrics = _eval_actor_critic(
            config.env_id, train_state.agent_state, algo, config.runner,
        )
        print(
            f"Training complete | "
            f"final_loss={final_loss:.4f} | "
            f"final_entropy={final_entropy:.4f} | "
            f"eval_return={float(eval_metrics.mean_return):.1f}"
            f"+/-{float(eval_metrics.std_return):.1f}"
        )

    elif isinstance(algo, A2CConfig):
        train_state, metrics = train_a2c(
            env,
            env_params,
            a2c_config=algo,
            runner_config=config.runner,
            run_dir=run_dir,
        )
        eval_metrics = _eval_actor_critic(
            config.env_id, train_state.agent_state, algo, config.runner,
        )
        print(
            f"Training complete | "
            f"final_loss={float(metrics.total_loss[-1]):.4f} | "
            f"final_entropy={float(metrics.entropy[-1]):.4f} | "
            f"eval_return={float(eval_metrics.mean_return):.1f}"
            f"+/-{float(eval_metrics.std_return):.1f}"
        )

    elif isinstance(algo, APPOConfig):
        # APPO is asynchronous: it spawns its own CPU collector process and
        # manages the env internally, so it takes env_id (not the wrapped env).
        train_state, metrics = train_appo(
            config.env_id,
            appo_config=algo,
            runner_config=config.runner,
            run_dir=run_dir,
        )
        eval_metrics = _eval_actor_critic(
            config.env_id, train_state, algo, config.runner,
        )
        print(
            f"Training complete | "
            f"updates={metrics.total_loss.shape[0]} | "
            f"final_value_loss={float(metrics.value_loss[-1]):.4f} | "
            f"eval_return={float(eval_metrics.mean_return):.1f}"
            f"+/-{float(eval_metrics.std_return):.1f}"
        )

    elif isinstance(algo, DQNConfig):
        result = train_dqn(
            env,
            env_params,
            dqn_config=algo,
            runner_config=config.runner,
            run_dir=run_dir,
        )
        n_episodes = len(result.episode_returns)
        last_returns = (
            result.episode_returns[-10:]
            if n_episodes >= 10
            else result.episode_returns
        )
        mean_return = sum(last_returns) / len(last_returns) if last_returns else 0.0
        print(
            f"Training complete | "
            f"episodes={n_episodes} | "
            f"mean_return(last 10)={mean_return:.1f}"
        )

    elif isinstance(algo, SACConfig):
        result = train_sac(
            env,
            env_params,
            sac_config=algo,
            runner_config=config.runner,
            run_dir=run_dir,
        )
        n_episodes = len(result.episode_returns)
        last_returns = (
            result.episode_returns[-10:]
            if n_episodes >= 10
            else result.episode_returns
        )
        mean_return = sum(last_returns) / len(last_returns) if last_returns else 0.0
        print(
            f"Training complete | "
            f"episodes={n_episodes} | "
            f"mean_return(last 10)={mean_return:.1f}"
        )

    else:
        raise TypeError(f"Unknown algorithm config type: {type(algo)}")

    print(f"Metrics: {run_dir.log_path()}")

    # Auto-plot reward curve
    if config.runner.plot:
        try:
            import matplotlib.pyplot as plt

            from vibe_rl.plotting import plot_reward_curve

            save_path = run_dir.artifact_path("reward_curve.png")
            fig = plot_reward_curve(run_dir.root, save_path=save_path)
            plt.close(fig)
            print(f"Reward curve: {save_path}")
        except ImportError:
            print(
                "Skipping auto-plot (matplotlib not installed). "
                "Install with: pip install 'vibe-rl[plotting]'"
            )


if __name__ == "__main__":
    main(cli())
