"""Teleop session state machine.

States and the only legal transitions between them. The session enforces these
so we never, say, stream commands before calibration or skip the ramp-in that
prevents a lurch when teleop engages.

    IDLE --------(start)------> HOMING
    HOMING ------(homed)------> READY
    READY -------(calibrate)--> CALIBRATING
    CALIBRATING -(done)-------> ENGAGING
    ENGAGING ----(ramped)-----> ACTIVE
    ACTIVE ------(pause)------> PAUSED  -> (resume) ENGAGING
    any ---------(estop)------> ESTOP   -> (clear)  HOMING
    any ---------(quit)-------> SHUTDOWN
"""

from __future__ import annotations

from enum import Enum, auto


class State(Enum):
    IDLE = auto()
    HOMING = auto()        # driving to home posture
    READY = auto()         # at home, waiting for calibration
    CALIBRATING = auto()   # snapshotting operator reference pose
    ENGAGING = auto()      # ramping blend 0->1 from home to teleop target
    ACTIVE = auto()        # full teleop
    PAUSED = auto()        # holding, ignoring operator
    ESTOP = auto()         # damping, requires explicit clear
    SHUTDOWN = auto()


_TRANSITIONS = {
    State.IDLE: {State.HOMING, State.SHUTDOWN},
    State.HOMING: {State.READY, State.ESTOP, State.SHUTDOWN},
    State.READY: {State.CALIBRATING, State.ESTOP, State.SHUTDOWN},
    State.CALIBRATING: {State.ENGAGING, State.READY, State.ESTOP, State.SHUTDOWN},
    State.ENGAGING: {State.ACTIVE, State.ESTOP, State.SHUTDOWN},
    State.ACTIVE: {State.PAUSED, State.ESTOP, State.SHUTDOWN},
    State.PAUSED: {State.ENGAGING, State.ESTOP, State.SHUTDOWN},
    State.ESTOP: {State.HOMING, State.SHUTDOWN},
    State.SHUTDOWN: set(),
}


class StateMachine:
    def __init__(self) -> None:
        self.state = State.IDLE

    def can(self, target: State) -> bool:
        return target in _TRANSITIONS[self.state]

    def to(self, target: State) -> bool:
        if self.can(target):
            self.state = target
            return True
        return False
