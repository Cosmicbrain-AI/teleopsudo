"""Unitree G1 backend (29-DoF) over CycloneDDS via unitree_sdk2_python.

This talks the LowCmd/LowState protocol used by Unitree's G1/H1. It is the only
file in the stack that imports the Unitree SDK, so everything else stays
vendor-neutral. Imports are deferred to `connect()` so the module loads on a dev
machine without the SDK installed.

Low-level command path (matches Unitree's API):
    * publish on topic "rt/lowcmd" with a LowCmd_ message,
    * each motor gets q (target pos), dq (target vel), kp, kd, tau,
    * a CRC is computed over the message before publish.

We expose the 29 body joints. Hands are handled separately by the hand
backends (BrainCo/Inspire/Dex3 each have their own DDS service).

NOTE: joint ordering below follows Unitree's G1 LowCmd motor index map. Verify
against your firmware's `unitree_hg/msg/LowCmd_` before driving hardware.
"""

from __future__ import annotations

import numpy as np

from ..core.clock import now
from ..core.types import JointCommand
from .base import RobotInterface, RobotState

# G1 29-DoF joint order (motor index = list position). Source: Unitree G1 SDK.
G1_29_JOINTS = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
    "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
    "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
    "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
    "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
]


class UnitreeG1(RobotInterface):
    name = "unitree_g1_29dof"

    def __init__(
        self,
        network_interface: str | None = None,
        joint_names: list[str] | None = None,
        q_lower: np.ndarray | None = None,
        q_upper: np.ndarray | None = None,
        kp: float = 60.0,
        kd: float = 1.5,
        weak_motor_indices: tuple[int, ...] = (),
    ):
        self.network_interface = network_interface
        self.joint_names = joint_names or list(G1_29_JOINTS)
        n = len(self.joint_names)
        self.q_lower = q_lower if q_lower is not None else np.full(n, -3.0)
        self.q_upper = q_upper if q_upper is not None else np.full(n, 3.0)
        self.default_kp = np.full(n, kp)
        self.default_kd = np.full(n, kd)
        self.weak_motor_indices = weak_motor_indices

        self._pub = None
        self._sub = None
        self._crc = None
        self._LowCmd = None
        self._state = RobotState(now(), np.zeros(n), np.zeros(n), self.joint_names)
        self._connected = False

    def connect(self) -> None:
        try:
            from unitree_sdk2py.core.channel import (  # type: ignore
                ChannelFactoryInitialize,
                ChannelPublisher,
                ChannelSubscriber,
            )
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_  # type: ignore
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_  # type: ignore
            from unitree_sdk2py.utils.crc import CRC  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "UnitreeG1 needs unitree_sdk2_python. Install from "
                "https://github.com/unitreerobotics/unitree_sdk2_python"
            ) from e

        if self.network_interface:
            ChannelFactoryInitialize(0, self.network_interface)
        else:
            ChannelFactoryInitialize(0)

        self._LowCmd = unitree_hg_msg_dds__LowCmd_
        self._crc = CRC()
        self._pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self._pub.Init()
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_state, 10)
        self._connected = True

    def _on_state(self, msg) -> None:  # pragma: no cover (hardware callback)
        n = len(self.joint_names)
        q = np.array([msg.motor_state[i].q for i in range(n)])
        dq = np.array([msg.motor_state[i].dq for i in range(n)])
        root_quat = None
        root_ang_vel = None
        try:
            imu = msg.imu_state
            root_quat = np.array(imu.quaternion)  # wxyz
            root_ang_vel = np.array(imu.gyroscope)
        except Exception:
            pass
        self._state = RobotState(now(), q, dq, self.joint_names,
                                 root_quat=root_quat, root_ang_vel=root_ang_vel)

    def read(self) -> RobotState:
        return self._state

    def send(self, cmd: JointCommand) -> None:
        if not self._connected:
            raise RuntimeError("UnitreeG1.send() before connect()")
        msg = self._LowCmd()  # pragma: no cover (hardware path)
        idx = {n: i for i, n in enumerate(self.joint_names)}
        for jname, mi in idx.items():
            ci = cmd.names.index(jname) if jname in cmd.names else None
            m = msg.motor_cmd[mi]
            if ci is None:
                m.mode = 1
                continue
            m.mode = 1
            m.q = float(cmd.q[ci])
            m.dq = float(cmd.dq[ci]) if cmd.dq is not None else 0.0
            m.kp = float(cmd.kp[ci]) if cmd.kp is not None else float(self.default_kp[mi])
            m.kd = float(cmd.kd[ci]) if cmd.kd is not None else float(self.default_kd[mi])
            m.tau = float(cmd.tau_ff[ci]) if cmd.tau_ff is not None else 0.0
        msg.crc = self._crc.Crc(msg)
        self._pub.Write(msg)

    def disconnect(self) -> None:
        self._connected = False
