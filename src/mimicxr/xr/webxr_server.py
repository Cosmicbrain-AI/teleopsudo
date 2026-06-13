"""Real headset source over WebXR + WebRTC (Quest 3 / PICO / Vision Pro).

This uses Vuer (the same library TeleVision and xr_teleoperate build on) to host
a WebXR session the headset connects to over HTTPS/WSS. Vuer streams head,
controller and 26-joint hand-tracking poses; we convert them into `XRFrame`s and
push onto the mailbox. Stereo video back to the headset is handled by the image
service (see comms/ + teleimager); this module is input-only.

The Vuer dependency and SSL cert handling are deferred to `start()` so the rest
of the stack imports without them. Generate certs with `scripts/make_certs.sh`.

Coordinate frames: WebXR is y-up, right-handed, metres, with the origin at the
session's reference space. We convert to the robot convention (z-up) with a
fixed basis change in `_webxr_to_robot`.
"""

from __future__ import annotations

import os

import numpy as np

from ..core.clock import now
from ..core.quat import matrix_to_quat
from ..core.types import Handedness, HandSkeleton, Pose, XRFrame
from .base import XRSource

# WebXR (y-up) -> robot (z-up) basis change.
_YUP_TO_ZUP = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0],
])


def _webxr_to_robot_pos(p: np.ndarray) -> np.ndarray:
    return _YUP_TO_ZUP @ np.asarray(p, dtype=np.float64)


def _mat4_to_pose(m: np.ndarray) -> Pose:
    """Convert a 4x4 WebXR transform (row-major) to a robot-frame Pose."""
    m = np.asarray(m, dtype=np.float64).reshape(4, 4)
    R = m[:3, :3]
    t = m[:3, 3]
    R_r = _YUP_TO_ZUP @ R
    t_r = _YUP_TO_ZUP @ t
    return Pose(t_r, matrix_to_quat(R_r))


class WebXRSource(XRSource):
    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8012,
        cert: str | None = None,
        key: str | None = None,
        input_mode: str = "hand",          # "hand" | "controller"
    ):
        super().__init__()
        self.host = host
        self.port = port
        self.cert = cert or os.environ.get("XR_TELEOP_CERT")
        self.key = key or os.environ.get("XR_TELEOP_KEY")
        self.input_mode = input_mode
        self._vuer = None

    def start(self) -> None:
        try:
            from vuer import Vuer  # type: ignore
            from vuer.schemas import Hands  # type: ignore  # noqa: F401
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "WebXRSource needs vuer. `pip install vuer` and generate certs "
                "with scripts/make_certs.sh."
            ) from e

        self._vuer = Vuer(host=self.host, port=self.port, cert=self.cert, key=self.key)
        self._register_handlers()
        super().start()

    def _register_handlers(self):  # pragma: no cover (needs headset)
        vuer = self._vuer

        @vuer.add_handler("HAND_MOVE")
        async def on_hand(event, session):
            self._ingest(event.value)

        @vuer.add_handler("CAMERA_MOVE")
        async def on_head(event, session):
            self._head_mat = event.value.get("camera", {}).get("matrix")

    def _produce_loop(self) -> None:  # pragma: no cover
        # Vuer drives via async handlers; run its loop here.
        self._vuer.run()

    def _ingest(self, value: dict) -> None:  # pragma: no cover
        """Convert one Vuer hand-tracking payload into an XRFrame."""
        head = _mat4_to_pose(getattr(self, "_head_mat", np.eye(4)))

        def hand(side_key: str, side: Handedness) -> HandSkeleton:
            data = value.get(side_key, {})
            mats = data.get("joints")  # list of 4x4, 26 joints
            if not mats:
                return HandSkeleton(side, head, np.zeros((26, 3)), valid=False)
            joints = np.array([_mat4_to_pose(m).pos for m in mats])
            wrist = _mat4_to_pose(mats[1]) if len(mats) > 1 else head
            return HandSkeleton(side, wrist, joints, valid=True)

        frame = XRFrame(
            t_capture=now(),
            head=head,
            left_hand=hand("leftHand", Handedness.LEFT),
            right_hand=hand("rightHand", Handedness.RIGHT),
        )
        self.mailbox.put(frame)
