"""Differential IK: it should converge to a reachable Cartesian target fast."""

import numpy as np

from mimicxr.core.types import Pose
from mimicxr.retarget.arm_ik import ArmRetargeter
from mimicxr.retarget.kinematics import g1_dual_arm_model
from mimicxr.retarget.solver_qp import DiffIKConfig


def _reachable_targets(model):
    """Pick targets by running FK at a known non-trivial joint config."""
    q = np.zeros(model.nq)
    q[0] = 0.3   # left shoulder pitch
    q[3] = 0.5   # left elbow
    q[model._nl + 0] = -0.3  # right shoulder pitch
    q[model._nl + 3] = 0.5   # right elbow
    poses = model.fk(q)
    lp, lq = poses["left_wrist"]
    rp, rq = poses["right_wrist"]
    return Pose(lp, lq), Pose(rp, rq), q


def test_ik_converges_to_reachable_pose():
    model = g1_dual_arm_model()
    arm = ArmRetargeter(model, "left_wrist", "right_wrist",
                        cfg=DiffIKConfig(gain=1.0, damping=1e-3))
    left_t, right_t, _ = _reachable_targets(model)

    dt = 1 / 120.0
    for _ in range(200):
        arm.step(left_t, right_t, dt)

    # final Cartesian position error should be sub-millimetre
    assert arm.last_err[0] < 1e-3
    assert arm.last_err[1] < 1e-3


def test_ik_warm_start_tracks_moving_target():
    model = g1_dual_arm_model()
    arm = ArmRetargeter(model, "left_wrist", "right_wrist")
    base_l, base_r, _ = _reachable_targets(model)

    dt = 1 / 120.0
    max_err = 0.0
    for k in range(300):
        # nudge the left target along a small circle
        off = np.array([0.03 * np.cos(k * 0.05), 0.03 * np.sin(k * 0.05), 0.0])
        lt = Pose(base_l.pos + off, base_l.quat)
        arm.step(lt, base_r, dt)
        if k > 100:
            max_err = max(max_err, arm.last_err[0])
    # warm-started single-step IK keeps a moving target tracked with small,
    # bounded error (residual is the posture/damping bias, well under 1.5 cm)
    assert max_err < 1.5e-2


def test_ik_respects_joint_limits():
    model = g1_dual_arm_model()
    # force tight limits and an unreachable target; q must stay within limits
    model.q_lower = np.full(model.nq, -0.5)
    model.q_upper = np.full(model.nq, 0.5)
    arm = ArmRetargeter(model, "left_wrist", "right_wrist")
    far = Pose(np.array([2.0, 2.0, 2.0]))
    dt = 1 / 120.0
    for _ in range(200):
        q = arm.step(far, far, dt)
    assert np.all(q >= model.q_lower - 1e-6)
    assert np.all(q <= model.q_upper + 1e-6)
