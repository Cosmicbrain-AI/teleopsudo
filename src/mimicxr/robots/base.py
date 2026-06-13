"""Robot backend interface.

A robot backend is responsible for exactly three things:
    1. exposing the actuated joint table (names + limits),
    2. publishing low-level commands (`send`) at the control rate,
    3. reporting current joint state (`read`) for closed-loop retargeting and
       for the whole-body policy observation.

Everything above this line (retargeting, IK, filtering) is robot-agnostic and
talks only in `JointCommand` / joint names. To add a robot you implement this
interface and drop a config in `configs/robots/`. See docs/ADDING_A_ROBOT.md.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..core.types import JointCommand


@dataclass
class RobotState:
    t: float
    q: np.ndarray
    dq: np.ndarray
    names: list[str]
    # Floating-base estimate (if the robot reports it): pos + quat + lin/ang vel
    root_pos: np.ndarray | None = None
    root_quat: np.ndarray | None = None
    root_lin_vel: np.ndarray | None = None
    root_ang_vel: np.ndarray | None = None


class RobotInterface(ABC):
    name: str
    joint_names: list[str]
    q_lower: np.ndarray
    q_upper: np.ndarray
    default_kp: np.ndarray
    default_kd: np.ndarray

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def read(self) -> RobotState: ...

    @abstractmethod
    def send(self, cmd: JointCommand) -> None: ...

    def home_command(self, t_capture: float, q_home: np.ndarray) -> JointCommand:
        """Build a command that drives the robot to a home posture."""
        return JointCommand(
            t_capture=t_capture,
            names=list(self.joint_names),
            q=np.asarray(q_home, dtype=np.float64),
            kp=self.default_kp.copy(),
            kd=self.default_kd.copy(),
        )

    def index_of(self, name: str) -> int:
        return self.joint_names.index(name)
