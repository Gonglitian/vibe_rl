"""A2C hyperparameters.

A2C (Advantage Actor-Critic) is the synchronous variant of A3C
(Mnih et al., 2016, arXiv:1602.01783).  Instead of Hogwild-style
asynchronous workers — which do not map onto JIT/XLA — A2C runs
``num_envs`` actors in lockstep, collects an ``n_steps`` rollout from
each, and performs a *single* synchronous gradient update on the pooled
batch.  This is the design used by every modern JAX RL library
(PureJaxRL, Stoix) and matches or exceeds A3C wall-clock performance on
accelerators (OpenAI, 2017).
"""

from __future__ import annotations

from dataclasses import dataclass

import optax


@dataclass(frozen=True)
class A2CConfig:
    """All A2C hyperparameters in one place.

    Frozen dataclass — safe to pass into jitted functions as a static
    argument.
    """

    # Network
    hidden_sizes: tuple[int, ...] = (64, 64)
    shared_backbone: bool = False

    # Optimization (classic A3C/A2C uses RMSprop)
    lr: float = 7e-4
    optimizer: str = "rmsprop"  # "rmsprop" or "adam"
    rmsprop_decay: float = 0.99
    rmsprop_eps: float = 1e-5
    max_grad_norm: float = 0.5

    # Returns / advantages
    gamma: float = 0.99
    gae_lambda: float = 1.0  # 1.0 = plain n-step advantage (classic A2C)
    normalize_advantage: bool = True

    # Loss coefficients
    vf_coef: float = 0.5
    ent_coef: float = 0.01

    # Rollout
    n_steps: int = 5  # classic A3C/A2C n-step horizon

    # Vectorized environments (the "parallel actors")
    num_envs: int = 16

    def make_optimizer(self) -> optax.GradientTransformation:
        """Build the optax optimizer chain for this config.

        Constructed **once** and reused for every ``update()`` call so
        that stateful transforms work correctly.
        """
        if self.optimizer == "adam":
            inner = optax.adam(self.lr, eps=1e-5)
        elif self.optimizer == "rmsprop":
            inner = optax.rmsprop(
                self.lr, decay=self.rmsprop_decay, eps=self.rmsprop_eps,
            )
        else:
            raise ValueError(
                f"Unknown optimizer {self.optimizer!r}; use 'rmsprop' or 'adam'."
            )
        return optax.chain(
            optax.clip_by_global_norm(self.max_grad_norm),
            inner,
        )
