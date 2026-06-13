"""Kinematic model abstraction used by the differential IK.

The IK solver only needs two operations from a robot model:
    fk(q)               -> {frame_name: (pos, quat)}
    jacobian(q, frame)  -> (6, nq) geometric Jacobian in the world frame

We provide a `PinocchioModel` that loads a URDF and implements both exactly.
Pinocchio is the de-facto standard (used by xr_teleoperate too) and is fast
(C++ core). If Pinocchio is unavailable we raise a clear error pointing at the
install, rather than silently degrading -- IK accuracy is not something to fake.

A model is restricted to an *actuated subset* of joints (e.g. the 7 DoF of one
arm, or 14 for both arms, or the upper-body chain) via `actuated_joints`. The
Jacobian is sliced to those columns so the QP variable stays small and fast.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..core.quat import matrix_to_quat


class KinematicModel:
    """Interface the IK solver depends on. Implement for new model backends."""

    actuated_joints: list[str]
    q_lower: np.ndarray
    q_upper: np.ndarray
    q_rest: np.ndarray

    @property
    def nq(self) -> int:
        return len(self.actuated_joints)

    def fk(self, q: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        raise NotImplementedError

    def jacobian(self, q: np.ndarray, frame: str) -> np.ndarray:
        raise NotImplementedError

    def frame_pose(self, q: np.ndarray, frame: str) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class PinocchioModel(KinematicModel):
    """URDF-backed kinematic model via Pinocchio."""

    def __init__(
        self,
        urdf_path: str,
        actuated_joints: Sequence[str],
        frames: Sequence[str],
        q_rest: np.ndarray | None = None,
        root_joint_free: bool = False,
    ):
        try:
            import pinocchio as pin  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "PinocchioModel requires pinocchio. Install with "
                "`conda install pinocchio -c conda-forge` or `pip install pin`."
            ) from e
        self._pin = pin
        if root_joint_free:
            self.model = pin.buildModelFromUrdf(urdf_path, pin.JointModelFreeFlyer())
        else:
            self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()

        self.actuated_joints = list(actuated_joints)
        self._frames = list(frames)

        # Map actuated joint names -> their column index in the full v vector.
        self._v_cols = []
        for jn in self.actuated_joints:
            jid = self.model.getJointId(jn)
            self._v_cols.append(self.model.idx_vs[jid])
        self._v_cols = np.array(self._v_cols, dtype=int)

        self._frame_ids = {f: self.model.getFrameId(f) for f in self._frames}

        # Joint limits sliced to the actuated set (position space).
        # Map actuated joints -> their q index for limits.
        q_idx = []
        for jn in self.actuated_joints:
            jid = self.model.getJointId(jn)
            q_idx.append(self.model.idx_qs[jid])
        self._q_idx = np.array(q_idx, dtype=int)
        self.q_lower = self.model.lowerPositionLimit[self._q_idx].copy()
        self.q_upper = self.model.upperPositionLimit[self._q_idx].copy()
        self.q_rest = (
            np.zeros(self.nq) if q_rest is None else np.asarray(q_rest, dtype=np.float64)
        )
        self._q_full = self._pin.neutral(self.model)

    def _embed(self, q: np.ndarray) -> np.ndarray:
        qf = self._q_full.copy()
        qf[self._q_idx] = q
        return qf

    def fk(self, q: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        pin = self._pin
        qf = self._embed(q)
        pin.forwardKinematics(self.model, self.data, qf)
        pin.updateFramePlacements(self.model, self.data)
        out = {}
        for f, fid in self._frame_ids.items():
            T = self.data.oMf[fid]
            out[f] = (np.array(T.translation), matrix_to_quat(np.array(T.rotation)))
        return out

    def frame_pose(self, q: np.ndarray, frame: str):
        return self.fk(q)[frame]

    def jacobian(self, q: np.ndarray, frame: str) -> np.ndarray:
        pin = self._pin
        qf = self._embed(q)
        fid = self._frame_ids[frame]
        pin.computeJointJacobians(self.model, self.data, qf)
        pin.updateFramePlacements(self.model, self.data)
        J_full = pin.getFrameJacobian(
            self.model, self.data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )  # (6, nv)
        return J_full[:, self._v_cols]


# --------------------------------------------------------------------------- #
# Pure-numpy serial-chain model (no Pinocchio, no URDF)
# --------------------------------------------------------------------------- #

from ..core.quat import (  # noqa: E402
    axis_angle_to_quat,
    quat_inv,
    quat_mul,
    quat_rotate,
    quat_to_rotvec,
)


class _Chain:
    """A single serial kinematic chain: a list of revolute joints.

    Each joint i has a local axis `axis[i]` and an offset `offset[i]` giving the
    translation from joint i-1's frame to joint i's frame (at zero angle). The
    end-effector sits at `ee_offset` from the last joint. All in metres / unit
    axes, expressed in the parent (chain-base) convention chained outward.
    """

    def __init__(self, axes, offsets, ee_offset, base_pos, base_quat):
        self.axes = [np.asarray(a, dtype=np.float64) for a in axes]
        self.offsets = [np.asarray(o, dtype=np.float64) for o in offsets]
        self.ee_offset = np.asarray(ee_offset, dtype=np.float64)
        self.base_pos = np.asarray(base_pos, dtype=np.float64)
        self.base_quat = np.asarray(base_quat, dtype=np.float64)
        self.n = len(self.axes)

    def fk(self, q):
        """Return (pos, quat) of the end-effector for joint vector q."""
        pos = self.base_pos.copy()
        quat = self.base_quat.copy()
        for i in range(self.n):
            pos = pos + quat_rotate(quat, self.offsets[i])
            jq = axis_angle_to_quat(self.axes[i], float(q[i]))
            quat = quat_mul(quat, jq)
        pos = pos + quat_rotate(quat, self.ee_offset)
        return pos, quat


class SerialArmsModel(KinematicModel):
    """Two serial arms sharing one actuated-joint vector (left then right).

    This is a dependency-free stand-in for a URDF model. FK chains unit-axis
    revolute joints; the Jacobian is computed by finite differences (cheap at
    7-14 DoF and exact enough for differential IK). It exists so the entire
    pipeline runs, tests pass, and latency benchmarks are meaningful without
    Pinocchio or robot hardware. For production accuracy, swap in
    `PinocchioModel` with the real URDF; nothing else in the stack changes.
    """

    def __init__(self, left: _Chain, right: _Chain,
                 left_joints, right_joints, left_frame="left_wrist",
                 right_frame="right_wrist", q_rest=None, eps=1e-5):
        self._chains = {left_frame: left, right_frame: right}
        self._left_frame = left_frame
        self._right_frame = right_frame
        self._left = left
        self._right = right
        self.actuated_joints = list(left_joints) + list(right_joints)
        self._nl = left.n
        self._nr = right.n
        self.eps = eps
        n = self.nq
        self.q_lower = np.full(n, -np.pi)
        self.q_upper = np.full(n, np.pi)
        self.q_rest = np.zeros(n) if q_rest is None else np.asarray(q_rest, float)

    def _split(self, q):
        return q[: self._nl], q[self._nl:]

    def fk(self, q):
        ql, qr = self._split(q)
        lp, lq = self._left.fk(ql)
        rp, rq = self._right.fk(qr)
        return {self._left_frame: (lp, lq), self._right_frame: (rp, rq)}

    def frame_pose(self, q, frame):
        return self.fk(q)[frame]

    def jacobian(self, q, frame):
        """Finite-difference geometric Jacobian (6, nq) in the world frame."""
        n = self.nq
        J = np.zeros((6, n))
        p0, q0 = self.frame_pose(q, frame)
        # only the columns belonging to this frame's chain are non-zero
        if frame == self._left_frame:
            cols = range(0, self._nl)
        else:
            cols = range(self._nl, n)
        for i in cols:
            dq = q.copy()
            dq[i] += self.eps
            p1, q1 = self.frame_pose(dq, frame)
            J[0:3, i] = (p1 - p0) / self.eps
            # angular part from the relative rotation, as a rotvec
            dquat = quat_mul(q1, quat_inv(q0))
            J[3:6, i] = quat_to_rotvec(dquat) / self.eps
        return J


def g1_dual_arm_model() -> SerialArmsModel:
    """Approximate Unitree G1 dual-arm model (7 DoF/arm) in pure numpy.

    Geometry is nominal (shoulder offsets, upper-arm and forearm lengths chosen
    to match the G1's ~0.55 m shoulder-to-wrist reach). Good enough to drive a
    realistic demo and to validate the retarget/IK/safety pipeline end to end.
    Replace with the real URDF via PinocchioModel before driving hardware.
    """
    upper, fore = 0.28, 0.27
    L = [
        np.array([0, 1.0, 0]),   # shoulder pitch
        np.array([1.0, 0, 0]),   # shoulder roll
        np.array([0, 0, 1.0]),   # shoulder yaw
        np.array([0, 1.0, 0]),   # elbow
        np.array([0, 0, 1.0]),   # wrist roll
        np.array([0, 1.0, 0]),   # wrist pitch
        np.array([1.0, 0, 0]),   # wrist yaw
    ]
    offs = [
        np.zeros(3), np.zeros(3), np.zeros(3),
        np.array([0, 0, -upper]),               # upper arm down to elbow
        np.zeros(3), np.zeros(3), np.zeros(3),
    ]
    ee = np.array([0, 0, -fore])                # forearm down to wrist
    left_joints = [
        "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
        "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    ]
    right_joints = [j.replace("left_", "right_") for j in left_joints]
    ident = np.array([1.0, 0, 0, 0])
    left = _Chain(L, offs, ee, base_pos=np.array([0.0, 0.15, 1.05]), base_quat=ident)
    right = _Chain(L, offs, ee, base_pos=np.array([0.0, -0.15, 1.05]), base_quat=ident)
    return SerialArmsModel(left, right, left_joints, right_joints)
