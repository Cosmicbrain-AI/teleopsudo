"""Core data types shared across the whole MimicXR pipeline.

Everything that flows between stages (XR ingest -> filter -> retarget ->
safety -> robot) is one of the frozen dataclasses defined here. Keeping them
small, flat and timestamped is what lets the pipeline reason about latency and
drop stale data deterministically.

Conventions
-----------
* All transforms are right-handed, metres, radians.
* A pose is stored as (position xyz, quaternion wxyz). We use wxyz (scalar
  first) everywhere to match Pinocchio / scipy `Rotation.as_quat(scalar_first)`.
* `t_capture` is the monotonic timestamp (seconds) at which the *source* sample
  was produced, NOT when we received it. Latency accounting depends on this.
* Frames are expressed in the robot's world frame unless the field name says
  otherwise (e.g. `*_in_head`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np

# --------------------------------------------------------------------------- #
# Small math containers
# --------------------------------------------------------------------------- #

Vec3 = np.ndarray  # shape (3,)
Quat = np.ndarray  # shape (4,) wxyz
JointVec = np.ndarray  # shape (n_joints,)


def identity_quat() -> Quat:
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


@dataclass
class Pose:
    """A rigid transform: position + orientation (quaternion, wxyz)."""

    pos: Vec3 = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    quat: Quat = field(default_factory=identity_quat)

    def copy(self) -> Pose:
        return Pose(self.pos.copy(), self.quat.copy())


# --------------------------------------------------------------------------- #
# XR / human side
# --------------------------------------------------------------------------- #

class Handedness(Enum):
    LEFT = auto()
    RIGHT = auto()


@dataclass
class HandSkeleton:
    """Per-hand articulated tracking from the headset.

    `joints` is (N, 3) joint *positions* in the wrist frame. The joint order
    follows the OpenXR / WebXR hand-tracking convention (26 joints). `valid`
    flags whether the headset is actually tracking the hand this frame.
    """

    side: Handedness
    wrist: Pose
    joints: np.ndarray  # (N, 3) in wrist frame, N typically 25 (sans palm)
    valid: bool = True


@dataclass
class XRFrame:
    """One synchronized snapshot of the operator from the headset.

    This is the single source of truth coming out of the XR layer. Lower body
    is optional: with a 3-point rig (head + 2 hands) it is None and the body
    retargeter estimates it; with extra trackers (waist/feet) it is populated.
    """

    t_capture: float
    head: Pose
    left_hand: HandSkeleton
    right_hand: HandSkeleton
    # Optional extra trackers for true lower-body capture.
    waist: Pose | None = None
    left_foot: Pose | None = None
    right_foot: Pose | None = None
    # Controller mode falls back to button/axis state instead of finger joints.
    left_buttons: dict | None = None
    right_buttons: dict | None = None

    def has_lower_body(self) -> bool:
        return self.waist is not None and self.left_foot is not None


# --------------------------------------------------------------------------- #
# Retarget output / robot side
# --------------------------------------------------------------------------- #

@dataclass
class BodyTarget:
    """Cartesian targets the retargeter wants the robot body to achieve.

    These are *task-space* goals. The arm IK turns wrist targets into arm
    joint angles; the whole-body policy (if enabled) consumes the root and
    torso targets to produce balanced lower-body motion.
    """

    t_capture: float
    head: Pose
    left_wrist: Pose
    right_wrist: Pose
    # Root (pelvis) target in world. Drives locomotion + squat + lean.
    root: Pose
    # Desired torso pitch/roll/yaw (rad) relative to root, for bend-over.
    torso_rpy: Vec3 = field(default_factory=lambda: np.zeros(3))
    # Normalised forward/lateral/yaw velocity command for locomotion backends
    # that take a velocity interface instead of a root pose. Range ~[-1, 1].
    locomotion_cmd: Vec3 = field(default_factory=lambda: np.zeros(3))


@dataclass
class HandTarget:
    """Per-hand finger targets, normalised [0, 1] per actuated DoF.

    0 = fully open, 1 = fully closed/flexed. The hand driver maps these onto
    its own actuator ranges. This is the brand-agnostic interchange format.
    """

    t_capture: float
    side: Handedness
    dof: np.ndarray  # (n_dof,) normalised [0, 1]
    # Optional per-DoF speed scaling [0, 1]; defaults to max speed.
    speed: np.ndarray | None = None


@dataclass
class JointCommand:
    """Final low-level command for the robot's body actuators.

    Position + (optional) velocity feed-forward + PD gains, per joint. This is
    what the robot interface serialises onto DDS. Names index into the robot's
    own joint table; the robot interface owns the name->index mapping.
    """

    t_capture: float
    names: list[str]
    q: JointVec
    dq: JointVec | None = None
    kp: JointVec | None = None
    kd: JointVec | None = None
    tau_ff: JointVec | None = None


# --------------------------------------------------------------------------- #
# Telemetry
# --------------------------------------------------------------------------- #

@dataclass
class StageLatency:
    """Per-stage timing, accumulated as a frame flows through the pipeline."""

    xr_ingest_ms: float = 0.0
    filter_ms: float = 0.0
    retarget_ms: float = 0.0
    ik_ms: float = 0.0
    hand_ms: float = 0.0
    safety_ms: float = 0.0
    send_ms: float = 0.0
    # End-to-end: t_capture -> command on the wire.
    motion_to_wire_ms: float = 0.0

    def total_compute_ms(self) -> float:
        return (
            self.xr_ingest_ms
            + self.filter_ms
            + self.retarget_ms
            + self.ik_ms
            + self.hand_ms
            + self.safety_ms
            + self.send_ms
        )
