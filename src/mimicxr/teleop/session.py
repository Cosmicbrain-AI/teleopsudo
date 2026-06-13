"""The teleop session: the control loop that ties every stage together.

Data flow per control tick (default 120 Hz):

    XR mailbox (90 Hz producer, latest-wins)
        -> One-Euro filter (head + both wrists)        [filters/one_euro]
        -> SE3 predictor: extrapolate by measured latency [filters/predictor]
        -> body retarget: root + torso + locomotion + wrist targets
        -> arm IK (warm-started QP) -> arm joint targets
        |  hand retarget (analytic) -> normalised finger DoF   (parallel)
        -> [optional] whole-body policy: legs/torso balance from reference
        -> assemble JointCommand
        -> safety clamps (pos/vel/acc, NaN reject)
        -> robot.send()  +  hands.send()
        -> record per-stage + motion-to-wire latency

Threading: the XR source runs on its own thread and publishes to a latest-wins
mailbox, so a slow render or network hiccup never stalls control. The control
loop is the single writer to the robot. The hand retarget+send runs inline (it's
microseconds) but is structured so it can be moved to its own thread if a hand
backend blocks.

Before you have a trained whole-body policy, leave `policy=None`: the session
runs UPPER-BODY mode (arm IK + locked/:held legs), exactly matching the
behaviour of the baseline stacks, and upgrades to full-body the instant a policy
is provided.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.clock import EwmaRate, RateLimiter, now
from ..core.types import (
    BodyTarget,
    Handedness,
    HandTarget,
    JointCommand,
    Pose,
    StageLatency,
    XRFrame,
)
from ..filters.one_euro import PoseOneEuro
from ..filters.predictor import LatencyEstimator, SE3Predictor
from ..hands.base import HandInterface
from ..policy.wbc_policy import WholeBodyPolicy
from ..retarget.arm_ik import ArmRetargeter
from ..retarget.body_retarget import BodyRetargeter
from ..retarget.hand_retarget import AnalyticHandRetargeter
from ..robots.base import RobotInterface
from ..safety.limits import JointSafety
from ..safety.watchdog import Watchdog, WatchdogStatus
from ..xr.base import XRSource
from .states import State, StateMachine


@dataclass
class SessionConfig:
    control_hz: float = 120.0
    enable_prediction: bool = True
    engage_ramp_s: float = 1.5          # blend home->teleop over this time
    home_timeout_s: float = 4.0
    upper_body_only: bool = False       # force IK-only even if a policy exists
    locked_leg_q: np.ndarray | None = None
    auto_calibrate: bool = False        # auto-snapshot reference once READY


class TeleopSession:
    def __init__(
        self,
        xr: XRSource,
        robot: RobotInterface,
        arm: ArmRetargeter,
        body: BodyRetargeter,
        hands: dict[Handedness, tuple[HandInterface, AnalyticHandRetargeter]],
        safety: JointSafety,
        cfg: SessionConfig | None = None,
        policy: WholeBodyPolicy | None = None,
        q_home: np.ndarray | None = None,
    ):
        self.xr = xr
        self.robot = robot
        self.arm = arm
        self.body = body
        self.hands = hands
        self.safety = safety
        self.cfg = cfg or SessionConfig()
        self.policy = policy

        self.sm = StateMachine()
        self.watchdog = Watchdog()
        self.rate = EwmaRate()
        self.latency = StageLatency()
        self.lat_est = LatencyEstimator()

        # filters / predictors (one per tracked frame)
        self.f_head = PoseOneEuro()
        self.f_lw = PoseOneEuro()
        self.f_rw = PoseOneEuro()
        self.p_head = SE3Predictor()
        self.p_lw = SE3Predictor()
        self.p_rw = SE3Predictor()

        n = len(robot.joint_names)
        self.q_home = q_home if q_home is not None else np.zeros(n)
        self._engage_t0 = 0.0
        self._last_tick = now()
        self._last_seq = -1
        self._running = False
        self._cmd_q = self.q_home.copy()

    # ----------------------------------------------------------------- API
    def request_calibrate(self) -> None:
        if self.sm.state == State.READY:
            self.sm.to(State.CALIBRATING)

    def request_pause(self) -> None:
        self.sm.to(State.PAUSED)

    def request_resume(self) -> None:
        if self.sm.state == State.PAUSED:
            self._begin_engage()

    def request_estop(self) -> None:
        self.watchdog.trigger_estop()
        self.sm.to(State.ESTOP)

    def clear_estop(self) -> None:
        self.watchdog.clear_estop()
        self.sm.to(State.HOMING)
        self._home_t0 = now()

    # ---------------------------------------------------------------- loop
    def run(self) -> None:
        self.robot.connect()
        for hand, _ in self.hands.values():
            hand.connect()
        self.xr.start()
        self.sm.to(State.HOMING)
        self._home_t0 = now()
        self._running = True

        rl = RateLimiter(self.cfg.control_hz)
        try:
            while self._running and self.sm.state != State.SHUTDOWN:
                self._tick()
                rl.sleep()
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self._running = False
        self.xr.stop()
        for hand, _ in self.hands.values():
            hand.disconnect()
        self.robot.disconnect()

    # --------------------------------------------------------------- a tick
    def _tick(self) -> None:
        t = now()
        dt = max(1e-4, t - self._last_tick)
        self._last_tick = t
        self.rate.tick()

        state = self.sm.state
        if state == State.HOMING:
            self._do_homing(t)
            return
        if state == State.READY:
            if self.cfg.auto_calibrate and self.xr.latest() is not None:
                self.sm.to(State.CALIBRATING)
                # fall through: the CALIBRATING branch below runs this tick
            else:
                self._hold(t)
                return
        elif state == State.PAUSED:
            self._hold(t)
            return
        if self.sm.state == State.ESTOP:
            self._damp(t)
            return

        seq, frame = self.xr.poll()
        if frame is not None and seq != self._last_seq:
            self.watchdog.feed()
            self._last_seq = seq

        wd = self.watchdog.status()
        if wd == WatchdogStatus.LOST:
            self._damp(t)
            return
        if wd == WatchdogStatus.STALE or frame is None:
            self._hold(t)   # freeze on last command until fresh data
            return

        if self.sm.state == State.CALIBRATING:
            self.body.calibrate(frame)
            self.f_head.reset(); self.f_lw.reset(); self.f_rw.reset()
            self.p_head.reset(); self.p_lw.reset(); self.p_rw.reset()
            self.safety.reset()
            self.arm.reset(self.robot.read().q[self._arm_idx()] if self._has_arm_idx() else None)
            self._begin_engage()
            return

        # ENGAGING or ACTIVE: full retarget
        cmd = self._retarget_to_command(frame, t, dt)
        blend = self._engage_blend(t)
        if blend < 1.0:
            cmd.q = (1 - blend) * self._cmd_q + blend * cmd.q
        if blend >= 0.999 and self.sm.state == State.ENGAGING:
            self.sm.to(State.ACTIVE)

        t_saf = now()
        cmd = self.safety(cmd, dt)
        self.latency.safety_ms = (now() - t_saf) * 1e3
        self._cmd_q = cmd.q.copy()

        t_send = now()
        self.robot.send(cmd)
        self.latency.send_ms = (now() - t_send) * 1e3
        self.latency.motion_to_wire_ms = (now() - frame.t_capture) * 1e3
        self.lat_est.observe(frame.t_capture, now())

    # -------------------------------------------------------- retarget core
    def _retarget_to_command(self, frame: XRFrame, t: float, dt: float) -> JointCommand:
        # 1. filter the three tracked poses
        t0 = now()
        head = self._filter_predict(frame.head, self.f_head, self.p_head, dt)
        lw = self._filter_predict(frame.left_hand.wrist, self.f_lw, self.p_lw, dt)
        rw = self._filter_predict(frame.right_hand.wrist, self.f_rw, self.p_rw, dt)
        ff = XRFrame(frame.t_capture, head, frame.left_hand, frame.right_hand,
                     waist=frame.waist, left_foot=frame.left_foot, right_foot=frame.right_foot)
        ff.left_hand.wrist = lw
        ff.right_hand.wrist = rw
        self.latency.filter_ms = (now() - t0) * 1e3

        # 2. body retarget
        t0 = now()
        target: BodyTarget = self.body.retarget(ff)
        self.latency.retarget_ms = (now() - t0) * 1e3

        # 3. arm IK
        t0 = now()
        q_arm = self.arm.step(target.left_wrist, target.right_wrist, dt)
        self.latency.ik_ms = (now() - t0) * 1e3

        # 4. assemble full-body q
        n = len(self.robot.joint_names)
        q_full = self._cmd_q.copy() if self._cmd_q.shape[0] == n else np.zeros(n)
        # place arm joints
        for ai, jname in enumerate(self.arm.joint_names()):
            if jname in self.robot.joint_names:
                q_full[self.robot.index_of(jname)] = q_arm[ai]

        # 5. legs / torso: policy (full-body) or locked (upper-body)
        if self.policy is not None and not self.cfg.upper_body_only:
            state = self.robot.read()
            q_wb = self.policy.act(target, state)
            # policy owns the full action vector; arm joints already match via
            # the reference, but we let the policy's leg/waist outputs through.
            q_full = q_wb.copy()
            for ai, jname in enumerate(self.arm.joint_names()):
                if jname in self.robot.joint_names:
                    q_full[self.robot.index_of(jname)] = q_arm[ai]
        elif self.cfg.locked_leg_q is not None:
            for i, qv in enumerate(self.cfg.locked_leg_q):
                q_full[i] = qv

        # 6. hands (fast, inline)
        t0 = now()
        self._drive_hands(frame, target.t_capture)
        self.latency.hand_ms = (now() - t0) * 1e3

        return JointCommand(
            t_capture=frame.t_capture,
            names=list(self.robot.joint_names),
            q=q_full,
            kp=self.robot.default_kp.copy(),
            kd=self.robot.default_kd.copy(),
        )

    def _filter_predict(self, pose: Pose, filt: PoseOneEuro, pred: SE3Predictor, dt: float) -> Pose:
        pos, quat = filt(pose.pos, pose.quat, dt)
        if self.cfg.enable_prediction:
            pred.update(pos, quat, now())
            pos, quat = pred.predict(self.lat_est.horizon_s)
        return Pose(pos, quat)

    def _drive_hands(self, frame: XRFrame, t_capture: float) -> None:
        for side, (hand, retarget) in self.hands.items():
            sk = frame.left_hand if side == Handedness.LEFT else frame.right_hand
            if not sk.valid:
                continue
            target: HandTarget = retarget(sk, t_capture)
            hand.send(target)

    # ------------------------------------------------------------- helpers
    def _begin_engage(self) -> None:
        self.sm.state = State.ENGAGING
        self._engage_t0 = now()

    def _engage_blend(self, t: float) -> float:
        if self.sm.state == State.ACTIVE:
            return 1.0
        return float(np.clip((t - self._engage_t0) / self.cfg.engage_ramp_s, 0.0, 1.0))

    def _do_homing(self, t: float) -> None:
        cmd = self.robot.home_command(t, self.q_home)
        self.robot.send(cmd)
        self._cmd_q = self.q_home.copy()
        if t - self._home_t0 > self.cfg.home_timeout_s:
            self.sm.to(State.READY)

    def _hold(self, t: float) -> None:
        cmd = JointCommand(t, list(self.robot.joint_names), self._cmd_q.copy(),
                           kp=self.robot.default_kp.copy(), kd=self.robot.default_kd.copy())
        self.robot.send(cmd)

    def _damp(self, t: float) -> None:
        # zero stiffness, only damping -> robot goes limp-but-controlled
        n = len(self.robot.joint_names)
        cmd = JointCommand(t, list(self.robot.joint_names), self._cmd_q.copy(),
                           kp=np.zeros(n), kd=np.full(n, 2.0))
        self.robot.send(cmd)

    def _arm_idx(self) -> np.ndarray:
        return np.array([self.robot.index_of(j) for j in self.arm.joint_names()
                         if j in self.robot.joint_names])

    def _has_arm_idx(self) -> bool:
        return all(j in self.robot.joint_names for j in self.arm.joint_names())
