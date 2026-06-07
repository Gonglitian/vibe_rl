"""POSIX shared-memory NumPy arrays for cross-process IPC.

A :class:`SharedArray` is a NumPy ``ndarray`` whose storage lives in a
named POSIX shared-memory block (``multiprocessing.shared_memory``). The
creating process allocates it; any other process *attaches* to the same
block by name and gets a NumPy view over the identical bytes — zero-copy
between processes on the same host.

This is the building block UniLab uses to stream simulator transitions to
the learner without serialization (see
``docs/research/unilab_async_architecture.md`` §2). It is deliberately
JAX-free: the async boundary is NumPy/SHM, and JAX arrays are produced
only at the device edge via ``jnp.asarray``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from multiprocessing import shared_memory

import numpy as np


@dataclass(frozen=True)
class SharedArraySpec:
    """Picklable descriptor for attaching to a shared array from another process."""

    name: str
    shape: tuple[int, ...]
    dtype: str  # numpy dtype string, e.g. "<f4"


class SharedArray:
    """A NumPy array backed by a named POSIX shared-memory block.

    Create one in the owning process with :meth:`create`, pass its
    :attr:`spec` (a small picklable descriptor) to another process, and
    call :meth:`attach` there to get a view over the same memory.
    """

    def __init__(
        self,
        spec: SharedArraySpec,
        shm: shared_memory.SharedMemory,
        array: np.ndarray,
    ) -> None:
        self.spec = spec
        self._shm = shm
        self.array = array

    @classmethod
    def create(
        cls,
        shape: tuple[int, ...],
        dtype: str | np.dtype = "float32",
        name: str | None = None,
    ) -> SharedArray:
        """Allocate a new zero-filled shared array."""
        dt = np.dtype(dtype)
        nbytes = max(int(np.prod(shape)) * dt.itemsize, 1)
        name = name or f"vibe_{uuid.uuid4().hex[:18]}"
        shm = shared_memory.SharedMemory(create=True, size=nbytes, name=name)
        array = np.ndarray(shape, dtype=dt, buffer=shm.buf)
        array.fill(0)
        return cls(SharedArraySpec(name, tuple(shape), dt.str), shm, array)

    @classmethod
    def attach(cls, spec: SharedArraySpec) -> SharedArray:
        """Attach to an existing shared array described by *spec*.

        The collector is always spawned *from* the owner, so both share a
        single ``resource_tracker``. The tracker dedups the create/attach
        registrations into one entry that the owner clears on
        :meth:`unlink`; attaching processes therefore must NOT unregister
        (doing so makes the owner's unlink raise) and must NOT unlink.
        """
        dt = np.dtype(spec.dtype)
        shm = shared_memory.SharedMemory(name=spec.name)
        array = np.ndarray(spec.shape, dtype=dt, buffer=shm.buf)
        return cls(spec, shm, array)

    def close(self) -> None:
        """Detach this process's view (does not free the block)."""
        # Drop the ndarray's reference to the buffer before closing the
        # mmap, otherwise CPython raises "cannot close exported pointers".
        self.array = None  # type: ignore[assignment]
        self._shm.close()

    def unlink(self) -> None:
        """Free the underlying block (call once, from the owner)."""
        import contextlib

        with contextlib.suppress(FileNotFoundError):
            self._shm.unlink()
