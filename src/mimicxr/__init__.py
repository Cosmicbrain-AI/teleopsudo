"""MimicXR: low-latency full-body VR teleoperation for humanoid robots.

MimicXR turns a VR headset (Quest 3 and friends) into a full-body controller
for a humanoid. The operator's head, hands, fingers and body motion are
captured over WebXR, retargeted to the robot in real time, and streamed to the
actuators with predictive latency compensation.

The public surface is small on purpose. Most users only need:

    from mimicxr import TeleopSession, build_default_session

    session = build_default_session(robot="sim")  # or "unitree_g1"
    session.run()

Everything else (filters, IK, retargeters, robot/hand backends) is composable
and documented under its own subpackage. See docs/ARCHITECTURE.md.
"""

from __future__ import annotations

# Core types are safe to import eagerly (numpy only).
from .core.types import (
    BodyTarget,
    Handedness,
    HandSkeleton,
    HandTarget,
    JointCommand,
    Pose,
    StageLatency,
    XRFrame,
)
from .teleop.session import SessionConfig, TeleopSession
from .teleop.states import State
from .version import __version__

__all__ = [
    "__version__",
    "Pose",
    "XRFrame",
    "HandSkeleton",
    "Handedness",
    "BodyTarget",
    "HandTarget",
    "JointCommand",
    "StageLatency",
    "TeleopSession",
    "SessionConfig",
    "State",
    "build_default_session",
]


def build_default_session(robot: str = "sim", **kwargs):
    """Convenience factory. Imported lazily to keep `import mimicxr` cheap.

    See `mimicxr.app.factory.build_default_session` for the full signature.
    """
    from .app.factory import build_default_session as _build

    return _build(robot=robot, **kwargs)
