"""End-to-end pipeline: synthetic XR + sim robot, no hardware, no headset.

Proves the whole chain runs, engages, and emits finite commands inside the
robot's joint limits at a real control rate.
"""

import numpy as np

from mimicxr.app.factory import build_default_session
from mimicxr.core.clock import RateLimiter, now
from mimicxr.teleop.states import State


def _spin_until_active(session, max_s=8.0):
    session.robot.connect()
    for hand, _ in session.hands.values():
        hand.connect()
    session.xr.start()
    session.sm.to(State.HOMING)
    session._home_t0 = now()
    session.cfg.home_timeout_s = 0.2
    session.cfg.auto_calibrate = True
    rl = RateLimiter(session.cfg.control_hz)
    t_end = now() + max_s
    while now() < t_end:
        session._tick()
        rl.sleep()
        if session.sm.state == State.ACTIVE:
            return True
    return False


def test_pipeline_reaches_active():
    s = build_default_session(robot="sim", hands="null", xr="synthetic",
                              control_hz=120.0)
    try:
        assert _spin_until_active(s), "session never reached ACTIVE"
    finally:
        s.shutdown()


def test_commands_are_finite_and_within_limits():
    s = build_default_session(robot="sim", hands="null", xr="synthetic",
                              control_hz=120.0)
    try:
        assert _spin_until_active(s)
        rl = RateLimiter(s.cfg.control_hz)
        for _ in range(200):
            s._tick()
            rl.sleep()
            q = s._cmd_q
            assert np.all(np.isfinite(q))
            # safety clamps to within [lower+margin, upper-margin]
            assert np.all(q >= s.robot.q_lower - 1e-6)
            assert np.all(q <= s.robot.q_upper + 1e-6)
    finally:
        s.shutdown()


def test_legs_locked_in_upper_body_mode():
    s = build_default_session(robot="sim", hands="null", xr="synthetic",
                              control_hz=120.0, upper_body_only=True)
    try:
        assert _spin_until_active(s)
        for _ in range(60):
            s._tick()
        # first 12 joints are the legs; locked to zero in upper-body mode
        assert np.allclose(s._cmd_q[:12], 0.0, atol=1e-6)
    finally:
        s.shutdown()


def test_hands_receive_targets():
    s = build_default_session(robot="sim", hands="null", xr="synthetic",
                              control_hz=120.0)
    try:
        assert _spin_until_active(s)
        for _ in range(60):
            s._tick()
        from mimicxr.core.types import Handedness
        left_hand, _ = s.hands[Handedness.LEFT]
        dof = left_hand.read()
        assert dof is not None and dof.shape[0] == 6
        assert np.all((dof >= 0) & (dof <= 1))
    finally:
        s.shutdown()
