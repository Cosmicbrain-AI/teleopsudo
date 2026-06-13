"""BrainCo Revo2 dexterous hand backend (6 DoF) over DDS.

Talks to the `brainco_hand_service` (the serial2dds bridge that runs on PC2).
That service exposes per-hand topics:

    rt/brainco/<left|right>/cmd     (MotorCmds_)   -- we publish here
    rt/brainco/<left|right>/state   (MotorStates_) -- we read here

Position and speed are normalised [0, 1]. Finger index order is:
    [Thumb, Thumb_aux, Index, Middle, Ring, Pinky]
which matches the `HandTarget.dof` order produced by
`retarget.hand_retarget.brainco_revo2_maps()`. Speed defaults to 1.0 (the
service recommends running all fingers at max speed).

Imports of the Unitree SDK are deferred to connect() so this loads on a dev box
without DDS.
"""

from __future__ import annotations

import numpy as np

from ..core.types import Handedness, HandTarget
from .base import HandInterface

BRAINCO_DOF_NAMES = ["thumb", "thumb_aux", "index", "middle", "ring", "pinky"]


class BrainCoHand(HandInterface):
    name = "brainco_revo2"
    n_dof = 6
    dof_names = list(BRAINCO_DOF_NAMES)

    def __init__(self, side: Handedness, network_interface: str | None = None,
                 default_speed: float = 1.0):
        self.side = side
        self.network_interface = network_interface
        self.default_speed = default_speed
        self._side_str = "left" if side == Handedness.LEFT else "right"
        self._pub = None
        self._MotorCmds = None
        self._default_factory = None
        self._connected = False
        self._last = np.zeros(self.n_dof)

    def connect(self) -> None:
        try:
            from unitree_sdk2py.core.channel import (  # type: ignore
                ChannelFactoryInitialize,
                ChannelPublisher,
            )
            from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmds_  # type: ignore
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "BrainCoHand needs unitree_sdk2_python and a running "
                "brainco_hand_service on PC2."
            ) from e

        if self.network_interface:
            ChannelFactoryInitialize(0, self.network_interface)
        self._MotorCmds = unitree_go_msg_dds__MotorCmds_
        topic = f"rt/brainco/{self._side_str}/cmd"
        self._pub = ChannelPublisher(topic, MotorCmds_)
        self._pub.Init()
        self._connected = True

    def send(self, target: HandTarget) -> None:
        if not self._connected:
            raise RuntimeError("BrainCoHand.send() before connect()")
        dof = np.clip(np.asarray(target.dof, dtype=np.float64), 0.0, 1.0)
        speed = (
            target.speed if target.speed is not None
            else np.full(self.n_dof, self.default_speed)
        )
        msg = self._MotorCmds()  # pragma: no cover (hardware path)
        for i in range(self.n_dof):
            msg.cmds[i].q = float(dof[i])      # normalised position
            msg.cmds[i].dq = float(speed[i])   # normalised speed
        self._pub.Write(msg)
        self._last = dof

    def read(self):
        return self._last.copy()

    def disconnect(self) -> None:
        self._connected = False


class NullHand(HandInterface):
    """No-op hand for dev/sim: records the last target, drives nothing."""

    name = "null_hand"

    def __init__(self, side: Handedness, n_dof: int = 6):
        self.side = side
        self.n_dof = n_dof
        self.dof_names = [f"dof{i}" for i in range(n_dof)]
        self._last = np.zeros(n_dof)

    def connect(self) -> None: ...
    def disconnect(self) -> None: ...

    def send(self, target: HandTarget) -> None:
        self._last = np.clip(np.asarray(target.dof), 0, 1)

    def read(self):
        return self._last.copy()
