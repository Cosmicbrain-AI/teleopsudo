"""Safety clamps applied to every command before it reaches the robot.

Teleop is open-loop on the human side: if the operator's tracking glitches, a
huge target can appear in one frame. These clamps are the last line of defence.
They run on the hot path so they're vectorised and allocation-free.

Layers:
    * position clamp to joint limits (with a configurable margin),
    * per-tick delta clamp (max joint step) -> bounds velocity,
    * second-difference clamp (max joint accel) -> bounds jerk/torque spikes,
    * NaN/inf rejection: a bad frame holds the previous command instead of
      passing garbage through.
"""

from __future__ import annotations

import numpy as np

from ..core.types import JointCommand


class JointSafety:
    def __init__(
        self,
        q_lower: np.ndarray,
        q_upper: np.ndarray,
        max_vel: np.ndarray | float,   # rad/s
        max_acc: np.ndarray | float,   # rad/s^2
        margin: float = 0.02,          # rad away from hard limit
    ):
        self.q_lower = np.asarray(q_lower, float) + margin
        self.q_upper = np.asarray(q_upper, float) - margin
        n = len(self.q_lower)
        self.max_vel = np.full(n, max_vel) if np.isscalar(max_vel) else np.asarray(max_vel)
        self.max_acc = np.full(n, max_acc) if np.isscalar(max_acc) else np.asarray(max_acc)
        self._q_prev: np.ndarray | None = None
        self._dq_prev: np.ndarray | None = None
        self.tripped = False

    def reset(self) -> None:
        self._q_prev = None
        self._dq_prev = None
        self.tripped = False

    def __call__(self, cmd: JointCommand, dt: float) -> JointCommand:
        q = np.asarray(cmd.q, dtype=np.float64).copy()

        # 1. reject non-finite frames: hold last safe command
        if not np.all(np.isfinite(q)):
            self.tripped = True
            if self._q_prev is not None:
                q = self._q_prev.copy()
            else:
                q = np.clip(np.nan_to_num(q), self.q_lower, self.q_upper)

        # 2. position limits
        np.clip(q, self.q_lower, self.q_upper, out=q)

        if self._q_prev is not None and dt > 0:
            # 3. velocity clamp via max delta
            max_step = self.max_vel * dt
            delta = np.clip(q - self._q_prev, -max_step, max_step)
            # 4. acceleration clamp
            if self._dq_prev is not None:
                dq = delta / dt
                max_dv = self.max_acc * dt
                dq = np.clip(dq, self._dq_prev - max_dv, self._dq_prev + max_dv)
                delta = dq * dt
            q = self._q_prev + delta
            self._dq_prev = delta / dt
        self._q_prev = q.copy()

        cmd.q = q
        return cmd
