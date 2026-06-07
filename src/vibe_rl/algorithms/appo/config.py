"""APPO hyperparameters (asynchronous PPO with V-trace).

APPO decouples acting from learning: CPU collector processes roll out the
environment under a slightly-stale policy and stream transitions to a GPU
learner over shared memory (see ``vibe_rl.runner.train_appo``). The policy
lag is corrected with V-trace (IMPALA), so the learner's gradient stays
sound despite off-policy data.
"""

from __future__ import annotations

from dataclasses import dataclass

import optax


@dataclass(frozen=True)
class APPOConfig:
    """All APPO hyperparameters in one place (frozen → JIT-static safe)."""

    # Network
    hidden_sizes: tuple[int, ...] = (64, 64)
    shared_backbone: bool = False

    # Optimization
    lr: float = 5e-4
    optimizer: str = "adam"  # "adam" or "rmsprop"
    max_grad_norm: float = 0.5

    # Returns / V-trace off-policy correction
    gamma: float = 0.99
    vtrace_lambda: float = 1.0
    clip_rho_threshold: float = 1.0
    clip_c_threshold: float = 1.0
    clip_pg_rho_threshold: float = 1.0
    normalize_advantage: bool = True

    # Loss coefficients
    vf_coef: float = 0.5
    ent_coef: float = 0.01

    # Rollout / parallel actors (per collector)
    n_steps: int = 16
    num_envs: int = 8

    # Async transport
    num_slots: int = 4  # ring-buffer depth (CPU/GPU overlap)
    collector_device: str = "cpu"  # JAX platform for the collector process

    def make_optimizer(self) -> optax.GradientTransformation:
        """Build the optax optimizer chain (constructed once, reused)."""
        if self.optimizer == "adam":
            inner = optax.adam(self.lr, eps=1e-5)
        elif self.optimizer == "rmsprop":
            inner = optax.rmsprop(self.lr, decay=0.99, eps=1e-5)
        else:
            raise ValueError(
                f"Unknown optimizer {self.optimizer!r}; use 'adam' or 'rmsprop'."
            )
        return optax.chain(optax.clip_by_global_norm(self.max_grad_norm), inner)
