"""Session factory: wire the whole pipeline from a few high-level choices.

This is the one place that knows how all the pieces fit together for the
shipped configurations (sim and Unitree G1 + BrainCo hands). Everything it
builds is a plain object you could also assemble by hand; the factory just
saves you the boilerplate and applies sane defaults.

    from mimicxr.app.factory import build_default_session
    session = build_default_session(robot="sim")
    session.run()

`robot="sim"` uses the dependency-free NullSimRobot + SyntheticXRSource, so it
runs on any laptop with numpy. `robot="unitree_g1"` uses the real DDS backends
and the WebXR headset source (requires the Unitree SDK and a headset).
"""

from __future__ import annotations

import numpy as np

from ..core.registry import make_robot, register_hand, register_robot
from ..core.types import Handedness
from ..hands.base import HandInterface  # noqa: F401  (re-exported for typing)
from ..hands.brainco import BrainCoHand, NullHand
from ..retarget.arm_ik import ArmRetargeter
from ..retarget.body_retarget import BodyRetargetConfig, BodyRetargeter
from ..retarget.hand_retarget import AnalyticHandRetargeter, brainco_revo2_maps
from ..retarget.kinematics import g1_dual_arm_model
from ..retarget.solver_qp import DiffIKConfig
from ..robots.sim_mujoco import NullSimRobot
from ..robots.unitree_g1 import G1_29_JOINTS, UnitreeG1
from ..safety.limits import JointSafety
from ..teleop.session import SessionConfig, TeleopSession
from ..xr.base import SyntheticXRSource

# Register the shipped backends so they are selectable by string key.
register_robot("unitree_g1")(UnitreeG1)
register_robot("sim")(NullSimRobot)
register_hand("brainco_revo2")(BrainCoHand)
register_hand("null")(NullHand)


def _build_hands(kind: str, network_interface: str | None):
    """Return {Handedness: (HandInterface, AnalyticHandRetargeter)}."""
    hands = {}
    for side in (Handedness.LEFT, Handedness.RIGHT):
        if kind == "brainco_revo2":
            dev = BrainCoHand(side=side, network_interface=network_interface)
        else:
            dev = NullHand(side=side, n_dof=6)
        retarget = AnalyticHandRetargeter(brainco_revo2_maps(), smoothing=0.2)
        hands[side] = (dev, retarget)
    return hands


def build_default_session(
    robot: str = "sim",
    hands: str = "null",
    network_interface: str | None = None,
    xr: str = "synthetic",
    control_hz: float = 120.0,
    enable_prediction: bool = True,
    upper_body_only: bool = True,
    cert_file: str = "cert.pem",
    key_file: str = "key.pem",
) -> TeleopSession:
    """Assemble a ready-to-run TeleopSession.

    Parameters
    ----------
    robot : "sim" | "unitree_g1"
    hands : "null" | "brainco_revo2"
    xr    : "synthetic" | "webxr"
    upper_body_only : keep legs locked (no trained policy required). The full
        body (arms, torso lean, squat targets, fingers) is still driven; only
        balancing locomotion is gated behind a whole-body policy.
    """
    joint_names = list(G1_29_JOINTS)
    n = len(joint_names)

    # --- robot backend ---------------------------------------------------- #
    if robot == "unitree_g1":
        rb = make_robot("unitree_g1", network_interface=network_interface,
                        joint_names=joint_names)
    else:
        rb = make_robot("sim", joint_names=joint_names)

    # --- XR source -------------------------------------------------------- #
    if xr == "webxr":
        from ..xr.webxr_server import WebXRSource
        src = WebXRSource(cert=cert_file, key=key_file)
    else:
        src = SyntheticXRSource(hz=90.0)

    # --- retargeters ------------------------------------------------------ #
    model = g1_dual_arm_model()
    arm = ArmRetargeter(
        model, left_frame="left_wrist", right_frame="right_wrist",
        cfg=DiffIKConfig(gain=1.0, posture_weight=5e-3, damping=1e-2),
    )
    body = BodyRetargeter(BodyRetargetConfig())
    hand_map = _build_hands(hands, network_interface)

    # --- safety ----------------------------------------------------------- #
    safety = JointSafety(
        q_lower=rb.q_lower, q_upper=rb.q_upper,
        max_vel=12.0, max_acc=200.0, margin=0.02,
    )

    cfg = SessionConfig(
        control_hz=control_hz,
        enable_prediction=enable_prediction,
        upper_body_only=upper_body_only,
        locked_leg_q=np.zeros(12) if upper_body_only else None,
    )

    return TeleopSession(
        xr=src, robot=rb, arm=arm, body=body, hands=hand_map,
        safety=safety, cfg=cfg, policy=None, q_home=np.zeros(n),
    )
