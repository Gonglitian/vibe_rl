"""Preset experiment configurations.

Each preset bundles an environment, algorithm config, and runner settings
tuned for a specific experiment.  Use :func:`cli` in a training script to
get a :class:`TrainConfig` with ``overridable_config_cli`` — the user picks
a preset and optionally overrides individual fields::

    python scripts/train.py cartpole_ppo --ppo.lr 1e-3
    python scripts/train.py pendulum_sac --runner.total-timesteps 200000
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Union

import tyro

from vibe_rl.algorithms.a2c.config import A2CConfig
from vibe_rl.algorithms.appo.config import APPOConfig
from vibe_rl.algorithms.dqn.config import DQNConfig
from vibe_rl.algorithms.ppo.config import PPOConfig
from vibe_rl.algorithms.sac.config import SACConfig
from vibe_rl.runner.config import RunnerConfig

# ---------------------------------------------------------------------------
# Unified training config
# ---------------------------------------------------------------------------

AlgoConfig = Annotated[
    Union[
        Annotated[PPOConfig, tyro.conf.subcommand("ppo", prefix_name=False)],
        Annotated[A2CConfig, tyro.conf.subcommand("a2c", prefix_name=False)],
        Annotated[APPOConfig, tyro.conf.subcommand("appo", prefix_name=False)],
        Annotated[DQNConfig, tyro.conf.subcommand("dqn", prefix_name=False)],
        Annotated[SACConfig, tyro.conf.subcommand("sac", prefix_name=False)],
    ],
    tyro.conf.AvoidSubcommands,
]


@dataclass(frozen=True)
class TrainConfig:
    """Full training configuration — algorithm + environment + runner."""

    # Environment
    env_id: str = "CartPole-v1"

    # Algorithm (one of PPOConfig / DQNConfig / SACConfig)
    algo: AlgoConfig = field(default_factory=PPOConfig)

    # Runner / outer-loop settings
    runner: RunnerConfig = field(default_factory=RunnerConfig)


# ---------------------------------------------------------------------------
# Preset registry
# ---------------------------------------------------------------------------

# Hyperparameters below are grounded in published reference implementations
# and tuning studies — see docs/research/rl_algorithms_and_tuning.md:
#   - PPO:  CleanRL classic-control config + "The 37 Implementation Details
#           of PPO" (Huang et al., ICLR 2022 blog).
#   - A2C:  Mnih et al. 2016 (A3C) + OpenAI A2C; RMSprop, n_steps=5.
#   - DQN:  CleanRL DQN CartPole (lr 2.5e-4, target_freq 500, buffer 10k).
#   - SAC:  Haarnoja et al. 2018 + CleanRL/SB3-zoo Pendulum defaults.
PRESETS: dict[str, tuple[str, TrainConfig]] = {
    "cartpole_ppo": (
        "PPO on CartPole-v1 (solves ~500 return well within budget)",
        TrainConfig(
            env_id="CartPole-v1",
            algo=PPOConfig(
                hidden_sizes=(64, 64),
                lr=2.5e-4,
                n_steps=128,
                n_minibatches=4,
                n_epochs=4,
                num_envs=8,
                gae_lambda=0.95,
                ent_coef=0.01,
                clip_eps=0.2,
            ),
            runner=RunnerConfig(
                total_timesteps=500_000,
                eval_every=10_000,
            ),
        ),
    ),
    "cartpole_a2c": (
        "A2C on CartPole-v1 (synchronous A3C, 16 parallel actors)",
        TrainConfig(
            env_id="CartPole-v1",
            algo=A2CConfig(
                hidden_sizes=(64, 64),
                lr=7e-4,
                optimizer="rmsprop",
                n_steps=5,
                num_envs=16,
                gamma=0.99,
                gae_lambda=1.0,
                ent_coef=0.01,
                vf_coef=0.5,
            ),
            runner=RunnerConfig(
                total_timesteps=300_000,
                eval_every=10_000,
            ),
        ),
    ),
    "cartpole_appo": (
        "APPO on CartPole-v1 (async PPO+V-trace, CPU collector / GPU learner)",
        TrainConfig(
            env_id="CartPole-v1",
            algo=APPOConfig(
                hidden_sizes=(64, 64),
                lr=7e-4,
                optimizer="adam",
                n_steps=16,
                num_envs=16,
                num_slots=4,
                gamma=0.99,
                vtrace_lambda=1.0,
                ent_coef=0.01,
                vf_coef=0.5,
            ),
            runner=RunnerConfig(
                total_timesteps=400_000,
                eval_every=20_000,
            ),
        ),
    ),
    "cartpole_dqn": (
        "DQN on CartPole-v1 (CleanRL-tuned)",
        TrainConfig(
            env_id="CartPole-v1",
            algo=DQNConfig(
                hidden_sizes=(120, 84),
                lr=2.5e-4,
                batch_size=128,
                target_update_freq=500,
                epsilon_start=1.0,
                epsilon_end=0.05,
                epsilon_decay_steps=25_000,
            ),
            runner=RunnerConfig(
                total_timesteps=100_000,
                eval_every=5_000,
                buffer_size=10_000,
                warmup_steps=10_000,
            ),
        ),
    ),
    "pendulum_ppo": (
        "PPO on Pendulum-v1 (continuous control)",
        TrainConfig(
            env_id="Pendulum-v1",
            algo=PPOConfig(
                hidden_sizes=(64, 64),
                lr=3e-4,
                n_steps=2048,
                n_minibatches=32,
                n_epochs=10,
                num_envs=1,
                ent_coef=0.0,
            ),
            runner=RunnerConfig(
                total_timesteps=200_000,
                eval_every=10_000,
            ),
        ),
    ),
    "pendulum_sac": (
        "SAC on Pendulum-v1 (continuous control)",
        TrainConfig(
            env_id="Pendulum-v1",
            algo=SACConfig(
                hidden_sizes=(256, 256),
                actor_lr=3e-4,
                critic_lr=3e-4,
                alpha_lr=3e-4,
                batch_size=256,
                gamma=0.99,
                tau=0.005,
            ),
            runner=RunnerConfig(
                total_timesteps=200_000,
                eval_every=5_000,
                buffer_size=100_000,
                warmup_steps=1_000,
            ),
        ),
    ),
    "gridworld_dqn": (
        "DQN on GridWorld-v0 (tabular-scale discrete)",
        TrainConfig(
            env_id="GridWorld-v0",
            algo=DQNConfig(
                hidden_sizes=(64, 64),
                lr=5e-4,
                batch_size=32,
                target_update_freq=500,
                epsilon_decay_steps=20_000,
            ),
            runner=RunnerConfig(
                total_timesteps=50_000,
                eval_every=5_000,
                buffer_size=50_000,
                warmup_steps=500,
            ),
        ),
    ),
    "gridworld_a2c": (
        "A2C on GridWorld-v0 (synchronous A3C)",
        TrainConfig(
            env_id="GridWorld-v0",
            algo=A2CConfig(
                hidden_sizes=(64, 64),
                lr=7e-4,
                optimizer="rmsprop",
                n_steps=5,
                num_envs=16,
                gae_lambda=1.0,
            ),
            runner=RunnerConfig(
                total_timesteps=200_000,
                eval_every=10_000,
            ),
        ),
    ),
}


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def cli(
    args: list[str] | None = None,
    **kwargs: object,
) -> TrainConfig:
    """Parse a preset + overrides from the command line.

    Usage::

        config = cli()                          # parse sys.argv
        config = cli(["cartpole_ppo", "--ppo.lr", "1e-3"])  # explicit args
    """
    return tyro.extras.overridable_config_cli(
        PRESETS,
        args=args,
        use_underscores=True,
        **kwargs,  # type: ignore[arg-type]
    )
