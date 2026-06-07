"""Shared-memory weight synchronization, learner → collectors.

The learner publishes its latest policy parameters into a single
shared-memory buffer plus a monotonic *version* counter; collectors poll
the version and pull the new weights when it advances. There is no
handshake and no back-pressure on the learner — a collector may keep
acting under version ``v`` while the learner has already produced
``v+1``. That bounded staleness is exactly what V-trace corrects for
(see ``docs/research/unilab_async_architecture.md`` §4).

This module is JAX-free: it operates on flat lists of NumPy arrays
("leaves"). The APPO algorithm is responsible for converting a JAX/Equinox
parameter pytree to and from this leaf representation.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass

import numpy as np

from vibe_rl.ipc.shared_array import SharedArray, SharedArraySpec


@dataclass
class WeightSyncHandle:
    """Picklable descriptor for attaching to a weight-sync channel."""

    spec: SharedArraySpec
    leaf_sizes: tuple[int, ...]
    leaf_shapes: tuple[tuple[int, ...], ...]
    version: object  # multiprocessing.Value("q")


class WeightSync:
    """A versioned, flattened parameter buffer in shared memory."""

    def __init__(
        self,
        buffer: SharedArray,
        leaf_sizes: tuple[int, ...],
        leaf_shapes: tuple[tuple[int, ...], ...],
        version: object,
    ) -> None:
        self._buffer = buffer
        self._leaf_sizes = leaf_sizes
        self._leaf_shapes = leaf_shapes
        self._version = version

    # -- construction -------------------------------------------------------

    @classmethod
    def from_leaves(
        cls,
        leaves: list[np.ndarray],
        ctx: mp.context.BaseContext | None = None,
    ) -> WeightSync:
        """Allocate a channel sized to hold this list of array leaves.

        The version counter is created from *ctx* (default: spawn) so it
        can be shared with spawn-started worker processes.
        """
        ctx = ctx or mp.get_context("spawn")
        sizes = tuple(int(leaf.size) for leaf in leaves)
        shapes = tuple(tuple(leaf.shape) for leaf in leaves)
        total = max(sum(sizes), 1)
        buf = SharedArray.create((total,), "float32")
        return cls(buf, sizes, shapes, ctx.Value("q", 0))

    def handle(self) -> WeightSyncHandle:
        return WeightSyncHandle(
            self._buffer.spec, self._leaf_sizes, self._leaf_shapes, self._version
        )

    @classmethod
    def attach(cls, handle: WeightSyncHandle) -> WeightSync:
        buf = SharedArray.attach(handle.spec)
        return cls(buf, handle.leaf_sizes, handle.leaf_shapes, handle.version)

    # -- publish / pull -----------------------------------------------------

    @property
    def version(self) -> int:
        return int(self._version.value)

    def write(self, leaves: list[np.ndarray]) -> int:
        """Publish new weights and bump the version. Returns the new version."""
        flat = self._buffer.array
        with self._version.get_lock():
            offset = 0
            for leaf, size in zip(leaves, self._leaf_sizes, strict=True):
                flat[offset : offset + size] = np.asarray(
                    leaf, dtype=np.float32
                ).ravel()
                offset += size
            self._version.value += 1
            return int(self._version.value)

    def read_leaves(self) -> tuple[int, list[np.ndarray]]:
        """Pull the current weights as a (version, leaves) pair.

        The buffer + version are snapshotted under the lock so the reader
        never observes a half-written update.
        """
        with self._version.get_lock():
            version = int(self._version.value)
            flat = np.array(self._buffer.array)  # copy under lock
        leaves: list[np.ndarray] = []
        offset = 0
        for size, shape in zip(self._leaf_sizes, self._leaf_shapes, strict=True):
            leaves.append(flat[offset : offset + size].reshape(shape))
            offset += size
        return version, leaves

    # -- teardown -----------------------------------------------------------

    def close(self, unlink: bool = False) -> None:
        self._buffer.close()
        if unlink:
            self._buffer.unlink()
