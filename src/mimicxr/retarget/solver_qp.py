"""Differential inverse kinematics solver (warm-started, real-time).

Design rationale vs. the baseline stacks
-----------------------------------------
xr_teleoperate / TeleVision solve a *full nonlinear* IK problem with CasADi +
IPOPT on every frame. That is accurate but slow and non-deterministic in
timing (variable iteration count), which is exactly what hurts a 60-120 Hz
control loop.

MimicXR instead frames each tick as a single **convex QP** that takes one
Gauss-Newton step toward the Cartesian target, warm-started from the previous
solution. Because the operator moves continuously, the previous joint config is
an excellent initial guess, so one step per tick converges to sub-millimetre
tracking while costing a fixed, tiny amount of compute. We add:

  * box constraints on the joint velocity (smoothness + hard joint limits via
    the "velocity that would hit the limit this dt" trick),
  * a nullspace posture task (keeps elbows natural, away from limits),
  * per-task weighting (position vs orientation, left vs right arm),
  * Levenberg-Marquardt damping for singularity robustness.

The QP is solved with `qpsolvers` (ProxQP/OSQP) when available; otherwise we
fall back to a damped-least-squares closed form with clamping, so the module
runs anywhere. Both paths share the same task assembly.

QP form (decision variable = joint velocity dq):
    minimize    1/2 dq^T H dq + g^T dq
    subject to  lb <= dq <= ub
where H = sum_k w_k J_k^T J_k + (lambda + posture_w) I
      g = -sum_k w_k J_k^T (w_k_err)  - posture_w (q_rest - q)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import qpsolvers  # type: ignore

    _HAVE_QP = True
except Exception:  # pragma: no cover
    _HAVE_QP = False


@dataclass
class Task:
    """One Cartesian task: drive frame `name` to a 6D error.

    `error` is the spatial twist (3 linear, 3 angular) that would move the
    current frame toward the target in unit time. `jacobian` is the (6, nq)
    geometric Jacobian of the frame. `weight` scales the task (can be a scalar
    or a length-6 vector for per-axis weighting).
    """

    name: str
    error: np.ndarray         # (6,)
    jacobian: np.ndarray      # (6, nq)
    weight: np.ndarray | float = 1.0


@dataclass
class DiffIKConfig:
    damping: float = 1e-2            # Levenberg-Marquardt lambda
    posture_weight: float = 5e-3     # pull toward q_rest in the nullspace
    max_joint_vel: float = 8.0       # rad/s box on dq (before dt scaling)
    gain: float = 1.0                # task error gain (0<g<=1 damps response)
    converge_tol: float = 1e-5


class DiffIKSolver:
    """Stateful, warm-started differential IK over a fixed joint set."""

    def __init__(self, nq: int, q_rest: np.ndarray, cfg: DiffIKConfig | None = None):
        self.nq = nq
        self.q_rest = np.asarray(q_rest, dtype=np.float64).copy()
        self.cfg = cfg or DiffIKConfig()
        self.q = self.q_rest.copy()           # warm-start state
        self._last_solve_ms = 0.0

    def reset(self, q0: np.ndarray | None = None) -> None:
        self.q = (self.q_rest if q0 is None else np.asarray(q0)).copy()

    def step(
        self,
        tasks: list[Task],
        q_lower: np.ndarray,
        q_upper: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Advance the joint configuration one control tick. Returns new q.

        `tasks` carry the Jacobians evaluated at the *current* self.q (the
        caller queries the kinematic model). We assemble and solve the QP for
        dq, integrate q += dq*dt, clamp to limits, and store as the warm start.
        """
        cfg = self.cfg
        H = np.zeros((self.nq, self.nq))
        g = np.zeros(self.nq)

        for task in tasks:
            w = np.atleast_1d(np.asarray(task.weight, dtype=np.float64))
            if w.size == 1:
                w = np.full(6, w.item())
            W = np.diag(w)
            J = task.jacobian
            # Resolve at the velocity level: dq integrated as q += dq*dt. We want
            # unit gain to take a full Gauss-Newton position step per tick, so we
            # scale the (position) error by 1/dt here. The velocity box below
            # still caps dq, which bounds the per-tick motion and enforces joint
            # limits; near convergence the cap is inactive and tracking is
            # sub-millimetre. gain in (0, 1] damps the closed-loop response.
            e = cfg.gain * task.error / max(dt, 1e-4)
            H += J.T @ W @ J
            g += -J.T @ W @ e

        # Levenberg-Marquardt + posture nullspace task
        H += (cfg.damping + cfg.posture_weight) * np.eye(self.nq)
        g += -cfg.posture_weight * (self.q_rest - self.q)

        # Velocity box: respect joint limits by not allowing dq that overshoots
        # the limit within this dt, intersected with the global vel cap.
        v_cap = cfg.max_joint_vel
        ub = np.minimum(v_cap, (q_upper - self.q) / max(dt, 1e-4))
        lb = np.maximum(-v_cap, (q_lower - self.q) / max(dt, 1e-4))

        dq = self._solve_qp(H, g, lb, ub)

        self.q = self.q + dq * dt
        np.clip(self.q, q_lower, q_upper, out=self.q)
        return self.q

    def _solve_qp(self, H, g, lb, ub) -> np.ndarray:
        if _HAVE_QP:
            # Symmetrise for the solver's sake.
            P = 0.5 * (H + H.T)
            try:
                dq = qpsolvers.solve_qp(P, g, lb=lb, ub=ub, solver="osqp")
                if dq is not None:
                    return dq
            except Exception:
                pass
        # Fallback: damped least squares closed form + box clamp.
        # dq = -H^-1 g, then project into the box. H is SPD by construction.
        try:
            dq = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            dq = -np.linalg.pinv(H) @ g
        return np.clip(dq, lb, ub)
