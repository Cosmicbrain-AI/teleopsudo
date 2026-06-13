"""Whole-body retargeting: operator pose -> robot body targets.

This is the layer that turns MimicXR into a *full-body* system rather than an
arms-only one. From the headset we get the head pose and two wrists for sure,
and optionally a waist tracker and foot trackers. From those we synthesise:

    * left/right wrist targets in the robot's frame (rescaled for arm length),
    * a root (pelvis) pose: horizontal translation drives locomotion, vertical
      drop drives squatting,
    * torso roll/pitch/yaw for bend-over and twist,
    * a normalised locomotion velocity command for backends that walk via a
      velocity interface (most RL locomotion policies do).

Calibration. On entering CALIB the operator stands in a known pose (arms in the
robot's neutral wrist pose). We snapshot the human reference: head height,
shoulder-to-wrist span (for scale), and the world yaw. Everything afterwards is
expressed *relative* to that snapshot, so operators of different heights map
onto the same robot consistently.

Scaling. The human reaches further than the robot (or vice-versa). We compute a
per-axis scale = robot_arm_length / human_arm_length at calibration and apply it
to wrist offsets from the shoulder, so the robot's reachable workspace matches
the operator's intent without clipping at the edges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.quat import (
    axis_angle_to_quat,
    quat_inv,
    quat_mul,
    quat_normalize,
    quat_rotate,
    quat_to_euler_rpy,
)
from ..core.types import BodyTarget, Pose, XRFrame


@dataclass
class BodyRetargetConfig:
    # Robot geometry (metres), used for scaling + workspace mapping.
    robot_arm_length: float = 0.55       # shoulder->wrist, G1 ~0.55 m
    robot_shoulder_width: float = 0.30
    robot_stand_height: float = 0.70     # pelvis height standing (G1 ~0.70 m)
    # Locomotion mapping.
    locomotion_mode: str = "velocity"    # "velocity" | "root_pose" | "static"
    walk_deadzone_m: float = 0.08        # operator must step out of this to walk
    max_walk_speed: float = 0.6          # m/s mapped to cmd=+/-1
    max_yaw_speed: float = 1.0           # rad/s mapped to cmd=+/-1
    # Squat mapping.
    enable_squat: bool = True
    squat_gain: float = 1.0
    min_root_height: float = 0.45
    # Torso mapping.
    enable_torso_lean: bool = True
    max_torso_pitch: float = 0.7         # rad
    max_torso_roll: float = 0.35


@dataclass
class _Calib:
    head: Pose
    left_wrist: Pose
    right_wrist: Pose
    head_yaw: float
    human_arm_len: float
    scale: float
    waist: Pose | None = None


class BodyRetargeter:
    def __init__(self, cfg: BodyRetargetConfig | None = None):
        self.cfg = cfg or BodyRetargetConfig()
        self.calib: _Calib | None = None

    # --- calibration ----------------------------------------------------- #
    def calibrate(self, frame: XRFrame) -> None:
        """Snapshot the operator's reference pose (call in a T/neutral pose)."""
        head = frame.head
        lw, rw = frame.left_hand.wrist, frame.right_hand.wrist
        # human arm span proxy: head->wrist horizontal distance, averaged
        hl = np.linalg.norm((lw.pos - head.pos)[:2])
        hr = np.linalg.norm((rw.pos - head.pos)[:2])
        human_arm_len = max(0.2, 0.5 * (hl + hr))
        scale = self.cfg.robot_arm_length / human_arm_len
        yaw = quat_to_euler_rpy(head.quat)[2]
        self.calib = _Calib(
            head=head.copy(),
            left_wrist=lw.copy(),
            right_wrist=rw.copy(),
            head_yaw=float(yaw),
            human_arm_len=human_arm_len,
            scale=float(np.clip(scale, 0.6, 1.6)),
            waist=frame.waist.copy() if frame.waist else None,
        )

    def is_calibrated(self) -> bool:
        return self.calib is not None

    # --- main map -------------------------------------------------------- #
    def retarget(self, frame: XRFrame) -> BodyTarget:
        if self.calib is None:
            raise RuntimeError("BodyRetargeter.retarget() before calibrate()")
        c = self.calib

        # Yaw-align everything to the calibration heading so "forward" is robot
        # forward regardless of which way the operator faced at calibration.
        yaw_align = axis_angle_to_quat(np.array([0, 0, 1.0]), -c.head_yaw)

        def to_robot(p: np.ndarray) -> np.ndarray:
            return quat_rotate(yaw_align, p - c.head.pos)

        head_r = to_robot(frame.head.pos)

        # --- wrists: offset from head, scaled, placed in robot torso frame --
        lw = self._wrist_target(frame.left_hand.wrist, c.left_wrist, yaw_align, +1)
        rw = self._wrist_target(frame.right_hand.wrist, c.right_wrist, yaw_align, -1)

        # --- root / locomotion ---------------------------------------------
        root, loco = self._root_and_locomotion(frame, head_r, yaw_align)

        # --- torso lean -----------------------------------------------------
        torso_rpy = self._torso(frame, yaw_align)

        head_quat_r = quat_normalize(quat_mul(yaw_align, frame.head.quat))
        return BodyTarget(
            t_capture=frame.t_capture,
            head=Pose(head_r, head_quat_r),
            left_wrist=lw,
            right_wrist=rw,
            root=root,
            torso_rpy=torso_rpy,
            locomotion_cmd=loco,
        )

    # --- helpers --------------------------------------------------------- #
    def _wrist_target(self, wrist: Pose, calib_wrist: Pose, yaw_align, side: int) -> Pose:
        c = self.calib
        # displacement of the wrist from its calibration position, in the
        # yaw-aligned frame, scaled to the robot's arm length.
        disp = quat_rotate(yaw_align, wrist.pos - calib_wrist.pos) * c.scale
        # nominal robot wrist anchor (rough, refined by arm IK afterwards)
        anchor = np.array([
            0.25,
            side * self.cfg.robot_shoulder_width * 0.5,
            self.cfg.robot_stand_height + 0.15,
        ])
        pos = anchor + disp
        quat = quat_normalize(quat_mul(yaw_align, wrist.quat))
        return Pose(pos, quat)

    def _root_and_locomotion(self, frame: XRFrame, head_r: np.ndarray, yaw_align):
        cfg = self.cfg
        c = self.calib

        # vertical: head drop -> squat
        root_z = cfg.robot_stand_height
        if cfg.enable_squat:
            head_drop = (frame.head.pos[2] - c.head.pos[2])  # negative when squatting
            root_z = cfg.robot_stand_height + cfg.squat_gain * head_drop
            root_z = max(cfg.min_root_height, min(cfg.robot_stand_height, root_z))

        # horizontal intent: prefer waist tracker, else head ground projection
        if frame.waist is not None and c.waist is not None:
            ref = quat_rotate(yaw_align, frame.waist.pos - c.waist.pos)
        else:
            ref = np.array([head_r[0], head_r[1], 0.0])

        # yaw intent from current head heading minus calibration heading
        cur_yaw = quat_to_euler_rpy(frame.head.quat)[2]
        dyaw = _wrap(cur_yaw - c.head_yaw)

        loco = np.zeros(3)
        if cfg.locomotion_mode == "velocity":
            planar = ref[:2]
            dist = np.linalg.norm(planar)
            if dist > cfg.walk_deadzone_m:
                dirn = planar / dist
                speed = min(1.0, (dist - cfg.walk_deadzone_m) / 0.25)
                loco[0] = dirn[0] * speed   # forward
                loco[1] = dirn[1] * speed   # lateral
            loco[2] = float(np.clip(dyaw / 0.6, -1.0, 1.0))  # yaw rate
            root = Pose(np.array([0.0, 0.0, root_z]),
                        axis_angle_to_quat(np.array([0, 0, 1.0]), 0.0))
        elif cfg.locomotion_mode == "root_pose":
            root = Pose(np.array([ref[0], ref[1], root_z]),
                        axis_angle_to_quat(np.array([0, 0, 1.0]), dyaw))
        else:  # static
            root = Pose(np.array([0.0, 0.0, root_z]), np.array([1.0, 0, 0, 0]))
        return root, loco

    def _torso(self, frame: XRFrame, yaw_align) -> np.ndarray:
        cfg = self.cfg
        if not cfg.enable_torso_lean:
            return np.zeros(3)
        # Use waist orientation if available; otherwise infer lean from the
        # head pitch relative to calibration.
        if frame.waist is not None and self.calib.waist is not None:
            rel = quat_mul(quat_inv(self.calib.waist.quat), frame.waist.quat)
            rpy = quat_to_euler_rpy(rel)
        else:
            rpy = quat_to_euler_rpy(frame.head.quat) - quat_to_euler_rpy(self.calib.head.quat)
        roll = float(np.clip(rpy[0], -cfg.max_torso_roll, cfg.max_torso_roll))
        pitch = float(np.clip(rpy[1], -cfg.max_torso_pitch, cfg.max_torso_pitch))
        return np.array([roll, pitch, 0.0])


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi
