"""Shared-memory IPC layer for asynchronous actor-learner training.

Pure NumPy + ``multiprocessing`` primitives that let a CPU collector
process stream rollouts to a GPU learner process and receive weight
updates back — the foundation for APPO (async PPO with V-trace).

See ``docs/research/unilab_async_architecture.md`` for the design and its
provenance in UniLab.
"""

from vibe_rl.ipc.rollout_buffer import RingBufferHandle, RolloutRingBuffer
from vibe_rl.ipc.shared_array import SharedArray, SharedArraySpec
from vibe_rl.ipc.weight_sync import WeightSync, WeightSyncHandle

__all__ = [
    "SharedArray",
    "SharedArraySpec",
    "RolloutRingBuffer",
    "RingBufferHandle",
    "WeightSync",
    "WeightSyncHandle",
]
