"""ZeroMQ bridge for splitting the pipeline across processes or machines.

Use case: run the XR ingest + retarget on a workstation (PC1) and the robot
low-level driver on the robot's onboard computer (PC2, e.g. Jetson Orin NX),
exactly like the reference stacks split capture from control. We ship a
`JointCommand` over a PUB/SUB socket as a compact msgpack frame.

This keeps the transport optional: the default single-process session never
imports pyzmq. Only `run_teleop --split` paths touch this module.

Wire format (msgpack map):
    t   : float    capture timestamp
    n   : [str]    joint names
    q   : [float]  target positions
    dq  : [float]  optional target velocities
    kp  : [float]  optional stiffness
    kd  : [float]  optional damping
"""

from __future__ import annotations

import numpy as np

from ..core.types import JointCommand


def _require(mod: str):
    try:
        return __import__(mod)
    except Exception as e:  # pragma: no cover
        raise ImportError(
            f"comms.zmq_bridge needs {mod}. Install with `pip install pyzmq msgpack`."
        ) from e


def _encode(cmd: JointCommand) -> dict:
    def opt(a):
        return None if a is None else np.asarray(a, dtype=np.float64).tolist()

    return {
        "t": float(cmd.t_capture),
        "n": list(cmd.names),
        "q": np.asarray(cmd.q, dtype=np.float64).tolist(),
        "dq": opt(cmd.dq),
        "kp": opt(cmd.kp),
        "kd": opt(cmd.kd),
    }


def _decode(d: dict) -> JointCommand:
    def opt(key):
        v = d.get(key)
        return None if v is None else np.asarray(v, dtype=np.float64)

    return JointCommand(
        t_capture=float(d["t"]),
        names=list(d["n"]),
        q=np.asarray(d["q"], dtype=np.float64),
        dq=opt("dq"),
        kp=opt("kp"),
        kd=opt("kd"),
    )


class CommandPublisher:
    """PUB side: send JointCommands (runs on the retarget host)."""

    def __init__(self, endpoint: str = "tcp://*:5599"):
        zmq = _require("zmq")
        self._msgpack = _require("msgpack")
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.PUB)
        self._sock.bind(endpoint)

    def send(self, cmd: JointCommand) -> None:
        self._sock.send(self._msgpack.packb(_encode(cmd), use_bin_type=True))

    def close(self) -> None:
        self._sock.close(0)


class CommandSubscriber:
    """SUB side: receive JointCommands (runs on the robot host)."""

    def __init__(self, endpoint: str = "tcp://127.0.0.1:5599", timeout_ms: int = 50):
        zmq = _require("zmq")
        self._zmq = zmq
        self._msgpack = _require("msgpack")
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.SUB)
        self._sock.connect(endpoint)
        self._sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self._sock.setsockopt(zmq.CONFLATE, 1)  # keep only the freshest command

    def recv(self) -> JointCommand | None:
        try:
            raw = self._sock.recv()
        except self._zmq.Again:
            return None
        return _decode(self._msgpack.unpackb(raw, raw=False))

    def close(self) -> None:
        self._sock.close(0)
