"""Timing primitives.

A teleop loop lives and dies by its timing discipline. We use a single
monotonic clock everywhere (never wall-clock, which can jump) and a busy/
sleep hybrid `RateLimiter` that holds a target frequency with low jitter.
"""

from __future__ import annotations

import time


def now() -> float:
    """Monotonic seconds. The only time source the pipeline should use."""
    return time.perf_counter()


class RateLimiter:
    """Hold a fixed loop rate with low jitter.

    `time.sleep` alone overshoots on most OSes (granularity ~1-15 ms). We sleep
    for most of the remaining budget, then spin for the last sub-millisecond.
    Set `spin_margin_s=0` to disable spinning if you care more about CPU than
    jitter.
    """

    def __init__(self, hz: float, spin_margin_s: float = 0.0008):
        if hz <= 0:
            raise ValueError("hz must be > 0")
        self.period = 1.0 / hz
        self.spin_margin = spin_margin_s
        self._next = now() + self.period
        self.last_overrun = 0.0

    def reset(self) -> None:
        self._next = now() + self.period

    def sleep(self) -> float:
        """Block until the next tick. Returns the overrun (s), 0 if on time."""
        target = self._next
        t = now()
        overrun = 0.0
        if t < target:
            coarse = target - t - self.spin_margin
            if coarse > 0:
                time.sleep(coarse)
            while now() < target:
                pass  # short spin for the tail; keeps jitter < ~0.1 ms
        else:
            overrun = t - target
        # Schedule next tick from the ideal grid, but resync if we fell behind
        # by more than one period so we don't spiral.
        self._next += self.period
        if self._next < now():
            self._next = now() + self.period
        self.last_overrun = overrun
        return overrun


class EwmaRate:
    """Exponentially-weighted estimate of an observed loop rate (Hz)."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self._last: float | None = None
        self.hz = 0.0

    def tick(self) -> float:
        t = now()
        if self._last is not None:
            dt = t - self._last
            if dt > 0:
                inst = 1.0 / dt
                self.hz = inst if self.hz == 0 else (1 - self.alpha) * self.hz + self.alpha * inst
        self._last = t
        return self.hz
