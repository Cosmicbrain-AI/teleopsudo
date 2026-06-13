"""Latest-wins exchange buffers for decoupling pipeline stages.

The core latency idea in MimicXR: a slow stage must never make a fast stage
wait, and the robot must always act on the *freshest* available target, not a
backlog of stale ones. So between stages we don't use FIFO queues (which build
lag under load) -- we use a single-slot mailbox that always holds only the most
recent item. A reader either gets the newest value or nothing.

`Mailbox` is the building block. `TripleBuffer` is a lock-free variant for the
hot path (XR thread -> control thread) that avoids holding a lock across the
numpy copy.
"""

from __future__ import annotations

import threading
from typing import Generic, TypeVar

T = TypeVar("T")


class Mailbox(Generic[T]):
    """Thread-safe single-slot, latest-wins mailbox.

    Writers overwrite. Readers consume-and-clear (`get`) or peek (`peek`).
    A monotonically increasing sequence number lets a consumer detect whether
    new data arrived since last read without consuming it.
    """

    __slots__ = ("_lock", "_item", "_seq", "_cv")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._item: T | None = None
        self._seq = 0
        self._cv = threading.Condition(self._lock)

    def put(self, item: T) -> None:
        with self._lock:
            self._item = item
            self._seq += 1
            self._cv.notify_all()

    def get(self, block: bool = False, timeout: float | None = None) -> T | None:
        """Return and clear the current item, or None if empty."""
        with self._lock:
            if self._item is None and block:
                self._cv.wait(timeout)
            item, self._item = self._item, None
            return item

    def peek(self) -> tuple[int, T | None]:
        """Return (seq, item) without consuming. seq==0 means never written."""
        with self._lock:
            return self._seq, self._item

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq


class TripleBuffer(Generic[T]):
    """Lock-free-ish triple buffer for one producer and one consumer.

    The producer writes into a back slot and atomically publishes its index;
    the consumer atomically claims the most recently published index. Python's
    GIL makes the index swap effectively atomic, so the only lock is a tiny
    one guarding the 3-int state, never the payload. Good when the payload is a
    large numpy array you don't want to copy under contention.
    """

    def __init__(self) -> None:
        self._slots: list[T | None] = [None, None, None]
        self._lock = threading.Lock()
        self._write_idx = 0
        self._ready_idx = -1  # last fully-published slot
        self._read_idx = 1
        self._seq = 0
        self._last_read_seq = -1

    def put(self, item: T) -> None:
        with self._lock:
            self._slots[self._write_idx] = item
            self._ready_idx = self._write_idx
            self._seq += 1
            # advance write index to a slot the consumer isn't holding
            for i in range(3):
                if i != self._ready_idx and i != self._read_idx:
                    self._write_idx = i
                    break

    def get(self) -> T | None:
        """Return the newest published item, or None if nothing new."""
        with self._lock:
            if self._ready_idx < 0 or self._seq == self._last_read_seq:
                return None
            self._read_idx = self._ready_idx
            self._last_read_seq = self._seq
            return self._slots[self._read_idx]

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq
