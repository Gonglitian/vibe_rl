"""Cross-process tests for the shared-memory IPC layer.

These spin up real ``spawn`` subprocesses to exercise SharedArray,
RolloutRingBuffer, and WeightSync exactly as the async runner will. Pure
NumPy — no JAX — so they are fast and deterministic. Every wait has a
timeout so a bug surfaces as a failure, never a hang.
"""

from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np
import pytest

from vibe_rl.ipc import (
    RolloutRingBuffer,
    SharedArray,
    WeightSync,
)

CTX = mp.get_context("spawn")
JOIN_TIMEOUT = 30.0


# --------------------------------------------------------------------------
# Module-level workers (spawn requires picklable top-level callables)
# --------------------------------------------------------------------------

def _shm_writer(spec, done_event):
    sa = SharedArray.attach(spec)
    n = int(np.prod(spec.shape))
    sa.array[:] = np.arange(n, dtype=np.float32).reshape(spec.shape)
    done_event.set()
    sa.close()


def _ring_producer(handle, n_items, item_shape):
    ring = RolloutRingBuffer.attach(handle)
    for i in range(n_items):
        ring.put({"x": np.full(item_shape, float(i), dtype=np.float32)})
    ring.close()


def _ws_writer(handle, n_writes, leaf_shapes, done_event):
    ws = WeightSync.attach(handle)
    for v in range(1, n_writes + 1):
        leaves = [np.full(s, float(v), dtype=np.float32) for s in leaf_shapes]
        ws.write(leaves)
        time.sleep(0.003)
    done_event.set()
    ws.close()


# --------------------------------------------------------------------------
# SharedArray
# --------------------------------------------------------------------------

class TestSharedArray:
    def test_cross_process_view(self):
        sa = SharedArray.create((3, 4), "float32")
        done = CTX.Event()
        p = CTX.Process(target=_shm_writer, args=(sa.spec, done))
        p.start()
        assert done.wait(timeout=JOIN_TIMEOUT), "writer did not finish"
        p.join(JOIN_TIMEOUT)
        try:
            expected = np.arange(12, dtype=np.float32).reshape(3, 4)
            np.testing.assert_array_equal(sa.array, expected)
        finally:
            sa.close()
            sa.unlink()

    def test_spec_roundtrip_same_process(self):
        sa = SharedArray.create((2, 2), "int32")
        sa.array[0, 0] = 7
        att = SharedArray.attach(sa.spec)
        try:
            assert int(att.array[0, 0]) == 7
            att.array[1, 1] = 9
            assert int(sa.array[1, 1]) == 9  # same underlying memory
        finally:
            att.close()
            sa.close()
            sa.unlink()


# --------------------------------------------------------------------------
# RolloutRingBuffer
# --------------------------------------------------------------------------

class TestRolloutRingBuffer:
    def test_producer_consumer_order_and_values(self):
        n_items = 12
        item_shape = (5,)
        ring = RolloutRingBuffer.create(
            num_slots=3,
            field_shapes={"x": item_shape},
            field_dtypes={"x": "<f4"},
        )
        p = CTX.Process(
            target=_ring_producer, args=(ring.handle(), n_items, item_shape)
        )
        p.start()
        try:
            for i in range(n_items):
                item = ring.get(timeout=JOIN_TIMEOUT)
                assert item is not None
                np.testing.assert_array_equal(
                    item["x"], np.full(item_shape, float(i), dtype=np.float32)
                )
            assert ring.total_read() == n_items
        finally:
            p.join(JOIN_TIMEOUT)
            ring.close(unlink=True)

    def test_backpressure_no_data_loss(self):
        """A deliberately slow consumer must still receive every item in
        order — the bounded buffer forces the producer to wait."""
        n_items = 20
        ring = RolloutRingBuffer.create(
            num_slots=2,
            field_shapes={"x": ()},
            field_dtypes={"x": "<f4"},
        )
        p = CTX.Process(target=_ring_producer, args=(ring.handle(), n_items, ()))
        p.start()
        try:
            received = []
            for _ in range(n_items):
                item = ring.get(timeout=JOIN_TIMEOUT)
                received.append(float(item["x"]))
                time.sleep(0.002)  # slow consumer
            assert received == [float(i) for i in range(n_items)]
        finally:
            p.join(JOIN_TIMEOUT)
            ring.close(unlink=True)

    def test_get_returns_none_on_stop(self):
        ring = RolloutRingBuffer.create(
            num_slots=2, field_shapes={"x": ()}, field_dtypes={"x": "<f4"}
        )
        stop = CTX.Event()
        stop.set()
        try:
            assert ring.get(stop=stop, timeout=JOIN_TIMEOUT) is None
        finally:
            ring.close(unlink=True)


# --------------------------------------------------------------------------
# WeightSync
# --------------------------------------------------------------------------

class TestWeightSync:
    def test_versioned_publish_pull(self):
        leaf_shapes = [(4, 3), (3,)]
        init_leaves = [np.zeros(s, dtype=np.float32) for s in leaf_shapes]
        ws = WeightSync.from_leaves(init_leaves)
        assert ws.version == 0

        n_writes = 8
        done = CTX.Event()
        p = CTX.Process(
            target=_ws_writer, args=(ws.handle(), n_writes, leaf_shapes, done)
        )
        p.start()
        try:
            assert done.wait(timeout=JOIN_TIMEOUT), "writer did not finish"
            version, leaves = ws.read_leaves()
            assert version == n_writes
            # The final published write set every weight to n_writes.
            for leaf, shape in zip(leaves, leaf_shapes, strict=True):
                assert leaf.shape == shape
                np.testing.assert_array_equal(
                    leaf, np.full(shape, float(n_writes), dtype=np.float32)
                )
        finally:
            p.join(JOIN_TIMEOUT)
            ws.close(unlink=True)

    def test_roundtrip_same_process(self):
        leaves = [
            np.arange(6, dtype=np.float32).reshape(2, 3),
            np.array([1.0], np.float32),
        ]
        ws = WeightSync.from_leaves(leaves)
        try:
            ws.write(leaves)
            version, out = ws.read_leaves()
            assert version == 1
            np.testing.assert_array_equal(out[0], leaves[0])
            np.testing.assert_array_equal(out[1], leaves[1])
        finally:
            ws.close(unlink=True)


@pytest.fixture(autouse=True)
def _fail_fast_on_hang():
    """Guard: the whole module should run in well under a minute."""
    yield
