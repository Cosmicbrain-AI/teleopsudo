"""Watchdog: detect tracking loss / stalls and fail safe.

If XR frames stop arriving (headset removed, network drop, app crash) the robot
must NOT freeze holding a possibly-mid-motion command, nor keep extrapolating.
The watchdog tracks the age of the freshest XR frame and the loop heartbeat,
and exposes a `status()` the session uses to decide whether to ramp to a safe
hold, damp, or e-stop.
"""

from __future__ import annotations

from enum import Enum, auto

from ..core.clock import now


class WatchdogStatus(Enum):
    OK = auto()
    STALE = auto()       # frames late: freeze on last good target, ramp gains
    LOST = auto()        # frames gone: ramp to damping / safe hold
    ESTOP = auto()       # hard stop requested


class Watchdog:
    def __init__(self, stale_after_s: float = 0.15, lost_after_s: float = 0.5):
        self.stale_after = stale_after_s
        self.lost_after = lost_after_s
        self._last_frame_t = now()
        self._estop = False

    def feed(self) -> None:
        """Call whenever a fresh XR frame is consumed."""
        self._last_frame_t = now()

    def trigger_estop(self) -> None:
        self._estop = True

    def clear_estop(self) -> None:
        self._estop = False
        self._last_frame_t = now()

    def status(self) -> WatchdogStatus:
        if self._estop:
            return WatchdogStatus.ESTOP
        age = now() - self._last_frame_t
        if age > self.lost_after:
            return WatchdogStatus.LOST
        if age > self.stale_after:
            return WatchdogStatus.STALE
        return WatchdogStatus.OK

    @property
    def frame_age(self) -> float:
        return now() - self._last_frame_t
