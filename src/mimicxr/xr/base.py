"""XR input sources.

An XR source produces `XRFrame`s on its own thread and pushes them into a
`Mailbox` (latest-wins). The session reads the freshest frame each control
tick. Two implementations live alongside this base:

  * `webxr_server.WebXRSource` -- real headsets (Quest 3, PICO, Vision Pro) via
    WebXR + WebRTC, the same transport as TeleVision/Vuer.
  * `SyntheticXRSource` (here) -- generates smooth scripted motion so the whole
    pipeline runs, tests pass, and latency can be benchmarked with no hardware.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod

import numpy as np

from ..core.clock import RateLimiter, now
from ..core.quat import axis_angle_to_quat
from ..core.ringbuffer import Mailbox
from ..core.types import Handedness, HandSkeleton, Pose, XRFrame


class XRSource(ABC):
    def __init__(self) -> None:
        self.mailbox: Mailbox[XRFrame] = Mailbox()
        self._thread: threading.Thread | None = None
        self._running = False

    @abstractmethod
    def _produce_loop(self) -> None: ...

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._produce_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)

    def latest(self) -> XRFrame | None:
        """Most recent frame without consuming it (latest-wins peek).

        The control loop usually runs faster than the XR source, so a consuming
        read would see None on most ticks. Peeking returns the freshest frame
        and lets the watchdog decide staleness from the frame sequence/age.
        """
        _, item = self.mailbox.peek()
        return item

    def poll(self) -> tuple[int, XRFrame | None]:
        """Return (sequence, frame). seq increments only on a new frame."""
        return self.mailbox.peek()


def _synthetic_hand(side: Handedness, wrist: Pose, curl: float) -> HandSkeleton:
    """Build a plausible 26-joint hand skeleton with a given uniform curl."""
    joints = np.zeros((26, 3))
    joints[1] = wrist.pos  # wrist
    # lay fingers out along +x, bending with curl
    fingers = [(2, 5, 0.02), (6, 10, 0.0), (11, 15, -0.01), (16, 20, -0.02), (21, 25, -0.03)]
    for base, tip, yoff in fingers:
        n = tip - base + 1
        for k in range(n):
            frac = k / max(1, n - 1)
            bend = curl * frac * 1.2
            x = 0.03 + 0.025 * k * np.cos(bend)
            z = -0.025 * k * np.sin(bend)
            joints[base + k] = wrist.pos + np.array([x, yoff, z])
    return HandSkeleton(side=side, wrist=wrist, joints=joints, valid=True)


class SyntheticXRSource(XRSource):
    """Scripted operator motion for hardware-free runs and benchmarks."""

    def __init__(self, hz: float = 90.0, motion: str = "reach_and_grasp"):
        super().__init__()
        self.hz = hz
        self.motion = motion
        self._t0 = now()

    def _produce_loop(self) -> None:
        rl = RateLimiter(self.hz)
        while self._running:
            t = now()
            self.mailbox.put(self._frame(t))
            rl.sleep()

    def _frame(self, t: float) -> XRFrame:
        phase = (t - self._t0)
        s = np.sin(phase * 1.2)
        c = np.cos(phase * 1.2)
        curl = 0.5 * (1 - np.cos(phase * 0.8))  # 0..1 grasp cycle

        head = Pose(np.array([0.0, 0.0, 1.65 + 0.05 * np.sin(phase * 0.5)]),
                    axis_angle_to_quat(np.array([0, 0, 1.0]), 0.1 * s))
        lw = Pose(np.array([0.35 + 0.1 * c, 0.20, 1.30 + 0.15 * s]),
                  axis_angle_to_quat(np.array([0, 1.0, 0]), 0.3 * s))
        rw = Pose(np.array([0.35 + 0.1 * c, -0.20, 1.30 - 0.15 * s]),
                  axis_angle_to_quat(np.array([0, 1.0, 0]), -0.3 * s))
        return XRFrame(
            t_capture=t,
            head=head,
            left_hand=_synthetic_hand(Handedness.LEFT, lw, curl),
            right_hand=_synthetic_hand(Handedness.RIGHT, rw, curl),
        )
