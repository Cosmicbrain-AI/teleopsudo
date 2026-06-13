"""MuJoCo simulation backend.

Lets the entire pipeline run end-to-end with no hardware: same RobotInterface,
but `send` applies PD targets inside a MuJoCo step and `read` returns the sim
state. Use this for development, latency benchmarking, and CI. If MuJoCo is not
installed, a pure-kinematic `NullSimRobot` is provided that just integrates the
commanded targets (good enough for pipeline/latency tests).
"""

from __future__ import annotations

import numpy as np

from ..core.clock import now
from ..core.types import JointCommand
from .base import RobotInterface, RobotState


class NullSimRobot(RobotInterface):
    """Zero-dependency 'robot': first-order tracking of commanded targets.

    q advances toward the commanded q with a time constant, so the pipeline,
    filters and IK can be exercised and benchmarked without MuJoCo or hardware.
    """

    name = "null_sim"

    def __init__(self, joint_names: list[str], tau: float = 0.03):
        self.joint_names = list(joint_names)
        n = len(self.joint_names)
        self.q_lower = np.full(n, -3.14)
        self.q_upper = np.full(n, 3.14)
        self.default_kp = np.full(n, 60.0)
        self.default_kd = np.full(n, 1.5)
        self._q = np.zeros(n)
        self._dq = np.zeros(n)
        self._target = np.zeros(n)
        self._tau = tau
        self._t = now()

    def connect(self) -> None:
        self._t = now()

    def disconnect(self) -> None:
        pass

    def read(self) -> RobotState:
        t = now()
        dt = max(1e-4, t - self._t)
        self._t = t
        alpha = 1 - np.exp(-dt / self._tau)
        new_q = self._q + alpha * (self._target - self._q)
        self._dq = (new_q - self._q) / dt
        self._q = new_q
        return RobotState(t, self._q.copy(), self._dq.copy(), self.joint_names)

    def send(self, cmd: JointCommand) -> None:
        idx = {n: i for i, n in enumerate(self.joint_names)}
        for ci, jn in enumerate(cmd.names):
            if jn in idx:
                self._target[idx[jn]] = cmd.q[ci]


class MujocoRobot(RobotInterface):
    name = "mujoco_sim"

    def __init__(self, xml_path: str, joint_names: list[str], substeps: int = 4):
        self.xml_path = xml_path
        self.joint_names = list(joint_names)
        self.substeps = substeps
        self._m = None
        self._d = None
        n = len(joint_names)
        self.q_lower = np.full(n, -3.14)
        self.q_upper = np.full(n, 3.14)
        self.default_kp = np.full(n, 60.0)
        self.default_kd = np.full(n, 1.5)
        self._jadr: list[int] = []

    def connect(self) -> None:
        import mujoco  # type: ignore

        self._mj = mujoco
        self._m = mujoco.MjModel.from_xml_path(self.xml_path)
        self._d = mujoco.MjData(self._m)
        self._jadr = [self._m.joint(name).qposadr[0] for name in self.joint_names]
        lo, hi = [], []
        for name in self.joint_names:
            rng = self._m.joint(name).range
            lo.append(rng[0])
            hi.append(rng[1])
        self.q_lower = np.array(lo)
        self.q_upper = np.array(hi)

    def disconnect(self) -> None:
        pass

    def read(self) -> RobotState:
        q = np.array([self._d.qpos[a] for a in self._jadr])
        dvadr = [self._m.joint(n).dofadr[0] for n in self.joint_names]
        dq = np.array([self._d.qvel[a] for a in dvadr])
        return RobotState(now(), q, dq, self.joint_names)

    def send(self, cmd: JointCommand) -> None:
        idx = {n: i for i, n in enumerate(self.joint_names)}
        for ci, jn in enumerate(cmd.names):
            if jn in idx:
                ai = idx[jn]
                kp = cmd.kp[ci] if cmd.kp is not None else self.default_kp[ai]
                kd = cmd.kd[ci] if cmd.kd is not None else self.default_kd[ai]
                q = self._d.qpos[self._jadr[ai]]
                dvadr = self._m.joint(jn).dofadr[0]
                dq = self._d.qvel[dvadr]
                tau = kp * (cmd.q[ci] - q) - kd * dq
                self._d.ctrl[self._m.actuator(jn).id] = tau
        for _ in range(self.substeps):
            self._mj.mj_step(self._m, self._d)
