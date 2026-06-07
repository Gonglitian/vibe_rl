"""Shared-memory ring buffer for streaming rollouts actor → learner.

A bounded, multi-slot producer/consumer queue living entirely in POSIX
shared memory. Each *slot* holds one full rollout as a set of named
fields (obs, action, reward, …). One process (the collector) ``put``s
slots; another (the learner) ``get``s them.

Synchronization follows UniLab's design (see
``docs/research/unilab_async_architecture.md`` §2): two shared 64-bit
counters — a write pointer and a read pointer — gate access. The data
planes themselves are never locked; correctness comes from the bounded
protocol:

- a slot is only made visible to the consumer *after* it is fully
  written (the write pointer is bumped last), and
- the producer blocks rather than overwrite a slot the consumer has not
  yet read (``available >= num_slots``).

This gives genuine CPU/GPU overlap (the producer fills slot N+1 while the
consumer drains slot N) without torn reads.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass
from multiprocessing.synchronize import Event as EventT

import numpy as np

from vibe_rl.ipc.shared_array import SharedArray, SharedArraySpec


@dataclass
class RingBufferHandle:
    """Everything a second process needs to attach to a ring buffer.

    Holds the per-field shared-array specs plus the two shared pointers.
    Passed as a ``Process`` argument; ``multiprocessing``'s pickler knows
    how to ship the ``Value`` synchronization objects.
    """

    num_slots: int
    field_specs: dict[str, SharedArraySpec]
    write_ptr: object  # multiprocessing.Value("q")
    read_ptr: object  # multiprocessing.Value("q")


class RolloutRingBuffer:
    """Bounded shared-memory queue of fixed-shape, multi-field slots."""

    def __init__(
        self,
        num_slots: int,
        fields: dict[str, SharedArray],
        write_ptr: object,
        read_ptr: object,
    ) -> None:
        self.num_slots = num_slots
        self._fields = fields
        self._write_ptr = write_ptr
        self._read_ptr = read_ptr

    # -- construction -------------------------------------------------------

    @classmethod
    def create(
        cls,
        num_slots: int,
        field_shapes: dict[str, tuple[int, ...]],
        field_dtypes: dict[str, str],
        ctx: mp.context.BaseContext | None = None,
    ) -> RolloutRingBuffer:
        """Allocate the buffer (called once, in the owner/learner process).

        ``field_shapes`` give the *per-slot* shape of each field; the
        leading ``num_slots`` axis is added internally. The shared
        pointers are created from *ctx* (default: spawn) so they can be
        shared with spawn-started worker processes.
        """
        ctx = ctx or mp.get_context("spawn")
        fields: dict[str, SharedArray] = {}
        for name, shape in field_shapes.items():
            full_shape = (num_slots, *shape)
            fields[name] = SharedArray.create(full_shape, field_dtypes[name])
        return cls(num_slots, fields, ctx.Value("q", 0), ctx.Value("q", 0))

    def handle(self) -> RingBufferHandle:
        return RingBufferHandle(
            self.num_slots,
            {name: f.spec for name, f in self._fields.items()},
            self._write_ptr,
            self._read_ptr,
        )

    @classmethod
    def attach(cls, handle: RingBufferHandle) -> RolloutRingBuffer:
        fields = {
            name: SharedArray.attach(spec)
            for name, spec in handle.field_specs.items()
        }
        return cls(handle.num_slots, fields, handle.write_ptr, handle.read_ptr)

    # -- producer / consumer ------------------------------------------------
    #
    # Single-producer / single-consumer. The producer owns ``write_ptr`` and
    # the consumer owns ``read_ptr`` (each is written by exactly one process),
    # so a process reading its *own* pointer needs no lock. The subtle part is
    # cross-process visibility of the *slot data*: the producer writes the slot
    # and only then bumps ``write_ptr`` (under its lock). The consumer must
    # observe that bump through a paired acquire barrier, otherwise on a
    # weak-memory platform (e.g. Apple Silicon) it could see the new pointer
    # but stale slot bytes. So the consumer reads ``write_ptr`` *under the same
    # lock* (`_committed_writes`). The producer reading ``read_ptr`` needs no
    # barrier: it consumes only an integer, never consumer-written data, and a
    # stale (smaller) value is merely conservative.

    def available(self) -> int:
        """Number of written-but-unread slots (diagnostic, unsynchronized)."""
        return int(self._write_ptr.value) - int(self._read_ptr.value)

    def _committed_writes(self) -> int:
        """Read ``write_ptr`` under its lock — an acquire barrier that pairs
        with the producer's release, guaranteeing the slot data the producer
        wrote before bumping the pointer is visible to this (consumer) process."""
        with self._write_ptr.get_lock():
            return int(self._write_ptr.value)

    def put(
        self,
        data: dict[str, np.ndarray],
        stop: EventT | None = None,
        timeout: float = 60.0,
        poll: float = 1e-4,
    ) -> bool:
        """Write one slot. Blocks if the buffer is full. Returns False if
        *stop* was set while waiting."""
        t0 = time.monotonic()
        while int(self._write_ptr.value) - int(self._read_ptr.value) >= self.num_slots:
            if stop is not None and stop.is_set():
                return False
            if time.monotonic() - t0 > timeout:
                raise TimeoutError("RolloutRingBuffer.put timed out (consumer stalled)")
            time.sleep(poll)

        slot = int(self._write_ptr.value) % self.num_slots
        for name, arr in data.items():
            self._fields[name].array[slot] = arr
        with self._write_ptr.get_lock():
            self._write_ptr.value += 1
        return True

    def get(
        self,
        stop: EventT | None = None,
        timeout: float = 60.0,
        poll: float = 1e-4,
    ) -> dict[str, np.ndarray] | None:
        """Read one slot (copied out). Blocks until data is available.
        Returns None if *stop* was set while waiting."""
        t0 = time.monotonic()
        while self._committed_writes() - int(self._read_ptr.value) <= 0:
            if stop is not None and stop.is_set():
                return None
            if time.monotonic() - t0 > timeout:
                raise TimeoutError("RolloutRingBuffer.get timed out (producer stalled)")
            time.sleep(poll)

        slot = int(self._read_ptr.value) % self.num_slots
        # Copy out of shared memory *before* releasing the slot.
        out = {name: np.array(f.array[slot]) for name, f in self._fields.items()}
        with self._read_ptr.get_lock():
            self._read_ptr.value += 1
        return out

    def total_written(self) -> int:
        return int(self._write_ptr.value)

    def total_read(self) -> int:
        return int(self._read_ptr.value)

    # -- teardown -----------------------------------------------------------

    def close(self, unlink: bool = False) -> None:
        for f in self._fields.values():
            f.close()
            if unlink:
                f.unlink()
