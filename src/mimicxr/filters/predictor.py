"""Predictive latency compensation.

Even with a perfect filter, there is irreducible delay between the operator
moving and the robot acting: headset capture + network + retarget + IK + DDS +
actuator. Typical end-to-end is 60-120 ms. Humans perceive >~75 ms of
hand-follow lag as "swimmy".

The trick: measure the end-to-end latency online, then *extrapolate* the
target forward by that amount using a velocity estimate. If we predict well,
the robot reaches where the hand *will be* exactly when the command lands, so
perceived lag drops toward zero. We cap extrapolation and blend it out at high
acceleration to avoid overshoot when the operator suddenly reverses.

This is the same principle as motion-prediction in VR reprojection, applied to
the teleop target stream.
"""

from __future__ import annotations

import numpy as np

from ..core.quat import quat_inv, quat_mul, quat_normalize, quat_to_rotvec, rotvec_to_quat


class SE3Predictor:
    """Constant-velocity predictor for a pose stream with safety clamps.

    Call `update(pos, quat, t)` every time a new sample arrives; call
    `predict(horizon_s)` to get the extrapolated pose `horizon_s` into the
    future. Velocity is estimated with a light EWMA to suppress noise.
    """

    def __init__(
        self,
        vel_alpha: float = 0.4,
        max_lin_vel: float = 3.0,       # m/s, clamp implausible jumps
        max_ang_vel: float = 12.0,      # rad/s
        max_horizon: float = 0.15,      # never extrapolate beyond 150 ms
        accel_blend: float = 8.0,       # m/s^2 above which we shrink horizon
    ):
        self.vel_alpha = vel_alpha
        self.max_lin_vel = max_lin_vel
        self.max_ang_vel = max_ang_vel
        self.max_horizon = max_horizon
        self.accel_blend = accel_blend

        self._t: float | None = None
        self._pos: np.ndarray | None = None
        self._quat: np.ndarray | None = None
        self._v = np.zeros(3)
        self._w = np.zeros(3)          # body angular velocity (rotvec/s)
        self._a = np.zeros(3)          # linear accel estimate

    def reset(self) -> None:
        self._t = None
        self._pos = None
        self._quat = None
        self._v[:] = 0
        self._w[:] = 0
        self._a[:] = 0

    def update(self, pos: np.ndarray, quat: np.ndarray, t: float) -> None:
        pos = np.asarray(pos, dtype=np.float64)
        quat = quat_normalize(np.asarray(quat, dtype=np.float64))
        if self._t is None:
            self._t, self._pos, self._quat = t, pos.copy(), quat.copy()
            return
        dt = t - self._t
        if dt <= 1e-6:
            self._pos, self._quat = pos.copy(), quat.copy()
            return

        v = (pos - self._pos) / dt
        v = _clamp_norm(v, self.max_lin_vel)
        a = (v - self._v) / dt
        self._a = (1 - self.vel_alpha) * self._a + self.vel_alpha * a
        self._v = (1 - self.vel_alpha) * self._v + self.vel_alpha * v

        # angular velocity from quaternion delta
        if np.dot(quat, self._quat) < 0:
            quat = -quat
        dtheta = quat_to_rotvec(quat_mul(quat_inv(self._quat), quat))
        w = dtheta / dt
        w = _clamp_norm(w, self.max_ang_vel)
        self._w = (1 - self.vel_alpha) * self._w + self.vel_alpha * w

        self._t, self._pos, self._quat = t, pos.copy(), quat.copy()

    def predict(self, horizon_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Pose extrapolated `horizon_s` into the future."""
        if self._pos is None:
            raise RuntimeError("predict() before any update()")
        h = float(np.clip(horizon_s, 0.0, self.max_horizon))
        # Shrink horizon when accelerating hard (likely direction reversal):
        accel = float(np.linalg.norm(self._a))
        if accel > self.accel_blend:
            h *= self.accel_blend / accel
        pos = self._pos + self._v * h
        quat = quat_mul(self._quat, rotvec_to_quat(self._w * h))
        return pos, quat_normalize(quat)

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self._v))


def _clamp_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    n = np.linalg.norm(v)
    if n > max_norm and n > 0:
        return v * (max_norm / n)
    return v


class LatencyEstimator:
    """Online estimate of motion-to-wire latency, used as the predict horizon.

    Feed it `t_capture` of each frame and the monotonic time the command was
    actually placed on the wire. It keeps a robust (median-ish via EWMA)
    estimate the predictor reads each tick.
    """

    def __init__(self, alpha: float = 0.05, init_ms: float = 80.0):
        self.alpha = alpha
        self.latency_s = init_ms * 1e-3

    def observe(self, t_capture: float, t_wire: float) -> None:
        sample = max(0.0, t_wire - t_capture)
        self.latency_s = (1 - self.alpha) * self.latency_s + self.alpha * sample

    @property
    def horizon_s(self) -> float:
        return self.latency_s
