"""APPO state and rollout containers."""

from __future__ import annotations

from typing import NamedTuple

import chex

from vibe_rl.types import OptState, Params


class APPOState(NamedTuple):
    """APPO agent state (actor-critic params + optimizer + rng)."""

    params: Params
    opt_state: OptState
    step: chex.Array
    rng: chex.PRNGKey


class APPORollout(NamedTuple):
    """A collected rollout from the actors, fields shaped ``(T, N, ...)``.

    ``log_prob`` is the *behavior* log-probability — the log-prob under the
    (possibly stale) policy that actually selected the action. The learner
    recomputes target log-probs with its current params for the V-trace
    importance ratios.
    """

    obs: chex.Array
    action: chex.Array
    reward: chex.Array
    done: chex.Array
    log_prob: chex.Array
