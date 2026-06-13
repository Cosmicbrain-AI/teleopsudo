"""Dual-arm Cartesian retargeting.

Turns left/right wrist target poses (in the robot's frame) into arm joint
angles, every control tick, using the warm-started `DiffIKSolver`. The Cartesian
error is computed as a spatial twist (position error + rotation log map), which
is the correct linearisation for the Gauss-Newton step.

This object is intentionally thin: all the cleverness is in `DiffIKSolver` and
the `KinematicModel`. It just builds the per-frame tasks and bookkeeps timing.
"""

from __future__ import annotations

import numpy as np

from ..core.clock import now
from ..core.quat import quat_inv, quat_mul, quat_to_rotvec
from ..core.types import Pose
from .kinematics import KinematicModel
from .solver_qp import DiffIKConfig, DiffIKSolver, Task


def pose_error_twist(
    cur_pos: np.ndarray,
    cur_quat: np.ndarray,
    tgt_pos: np.ndarray,
    tgt_quat: np.ndarray,
) -> np.ndarray:
    """6D error twist (linear, angular) taking current frame -> target."""
    lin = tgt_pos - cur_pos
    # rotation error in the world frame: log(q_tgt * q_cur^-1)
    dq = quat_mul(tgt_quat, quat_inv(cur_quat))
    ang = quat_to_rotvec(dq)
    return np.concatenate([lin, ang])


class ArmRetargeter:
    def __init__(
        self,
        model: KinematicModel,
        left_frame: str,
        right_frame: str,
        cfg: DiffIKConfig | None = None,
        pos_weight: float = 1.0,
        rot_weight: float = 0.4,
    ):
        self.model = model
        self.left_frame = left_frame
        self.right_frame = right_frame
        self.solver = DiffIKSolver(model.nq, model.q_rest, cfg)
        self.task_weight = np.array([pos_weight] * 3 + [rot_weight] * 3)
        self.last_ms = 0.0
        self.last_err = np.zeros(2)  # [left_pos_err, right_pos_err] norms (m)

    def reset(self, q0: np.ndarray | None = None) -> None:
        self.solver.reset(q0)

    @property
    def q(self) -> np.ndarray:
        return self.solver.q

    def joint_names(self) -> list[str]:
        return self.model.actuated_joints

    def step(self, left_wrist: Pose, right_wrist: Pose, dt: float) -> np.ndarray:
        t0 = now()
        q = self.solver.q

        poses = self.model.fk(q)
        lp, lq = poses[self.left_frame]
        rp, rq = poses[self.right_frame]

        e_l = pose_error_twist(lp, lq, left_wrist.pos, left_wrist.quat)
        e_r = pose_error_twist(rp, rq, right_wrist.pos, right_wrist.quat)
        self.last_err = np.array([np.linalg.norm(e_l[:3]), np.linalg.norm(e_r[:3])])

        J_l = self.model.jacobian(q, self.left_frame)
        J_r = self.model.jacobian(q, self.right_frame)

        tasks = [
            Task(self.left_frame, e_l, J_l, self.task_weight),
            Task(self.right_frame, e_r, J_r, self.task_weight),
        ]
        q_new = self.solver.step(tasks, self.model.q_lower, self.model.q_upper, dt)
        self.last_ms = (now() - t0) * 1e3
        return q_new
