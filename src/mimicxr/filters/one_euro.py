"""One-Euro filter (Casiez, Roussel & Vogel, CHI 2012).

Why this instead of the moving-average filter used by most teleop stacks:
a fixed-window moving average (e.g. `weighted_moving_filter.py` in
xr_teleoperate) trades jitter for *constant* lag -- the more you smooth, the
laggier it feels, always. The One-Euro filter is a first-order low-pass whose
cutoff frequency rises with the signal's speed. So when the operator holds
still it smooths hard (kills jitter), and when they move fast it barely filters
(kills lag). For teleop this is the single biggest perceived-latency win for
the least engineering, and it has no window buffer to fill.

Tuning:
    min_cutoff  - lower = smoother when still (more jitter rejection)
    beta        - higher = less lag when moving fast
    d_cutoff    - cutoff for the derivative estimate (1.0 Hz is usually fine)

We provide scalar, vector, and SO(3)/quaternion variants. The quaternion
variant filters in the tangent space (so^3 log) around the previous estimate,
which is the correct way to low-pass rotations without gimbal artefacts.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.quat import quat_exp_map, quat_log_map, quat_normalize


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuro:
    """Scalar/vector One-Euro filter. Operates elementwise on numpy arrays."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None

    def __call__(self, x: np.ndarray, dt: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x_prev is None or dt <= 0:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            return x.copy()

        # 1. low-pass the derivative
        dx = (x - self._x_prev) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self._dx_prev

        # 2. speed-dependent cutoff
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = _alpha_vec(cutoff, dt)

        x_hat = a * x + (1 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


def _alpha_vec(cutoff: np.ndarray, dt: float) -> np.ndarray:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroQuat:
    """One-Euro filter for unit quaternions (wxyz), in the tangent space.

    We track the previous filtered quaternion `q_prev` and express each new
    sample as a rotation vector relative to it via the log map. The 3-vector
    error is One-Euro filtered, then re-applied with the exp map. This keeps
    the output on the unit sphere and behaves correctly through the antipodal
    ambiguity (we hemisphere-align first).
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0):
        self._lp = OneEuro(min_cutoff, beta, d_cutoff)
        self._q_prev: np.ndarray | None = None

    def reset(self) -> None:
        self._lp.reset()
        self._q_prev = None

    def __call__(self, q: np.ndarray, dt: float) -> np.ndarray:
        q = quat_normalize(np.asarray(q, dtype=np.float64))
        if self._q_prev is None or dt <= 0:
            self._q_prev = q.copy()
            self._lp.reset()
            return q.copy()

        # hemisphere alignment (q and -q are the same rotation)
        if np.dot(q, self._q_prev) < 0:
            q = -q

        # rotation vector from previous estimate to new sample
        rotvec = quat_log_map(self._q_prev, q)  # in so(3), 3-vector
        rotvec_hat = self._lp(rotvec, dt)
        q_hat = quat_exp_map(self._q_prev, rotvec_hat)
        self._q_prev = q_hat
        return q_hat


class PoseOneEuro:
    """Convenience: filter a full Pose (position + quaternion)."""

    def __init__(self, pos_cfg: dict | None = None, rot_cfg: dict | None = None):
        pos_cfg = pos_cfg or dict(min_cutoff=1.0, beta=0.4, d_cutoff=1.0)
        rot_cfg = rot_cfg or dict(min_cutoff=1.5, beta=0.3, d_cutoff=1.0)
        self.pos = OneEuro(**pos_cfg)
        self.rot = OneEuroQuat(**rot_cfg)

    def reset(self) -> None:
        self.pos.reset()
        self.rot.reset()

    def __call__(self, pos: np.ndarray, quat: np.ndarray, dt: float):
        return self.pos(pos, dt), self.rot(quat, dt)
