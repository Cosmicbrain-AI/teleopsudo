"""Whole-body control (WBC) policy runner.

Arm IK alone cannot keep a legged humanoid balanced while it bends, squats, or
walks -- that needs a controller that reasons about the full body and contact.
The modern approach (H2O / OmniH2O / ExBody2 / TWIST, all 2024-2025) is an RL
motion-tracking policy trained in simulation: it takes a *reference* (the
retargeted human motion: root command + target joint pose + a few proprio
signals) and outputs balanced joint targets for the whole body, including legs.

MimicXR keeps that policy as a pluggable backend. At runtime we just run
inference (ONNX Runtime, or TensorRT for lowest latency) on the observation we
assemble from the BodyTarget + robot state. If no policy file is configured the
session falls back to UPPER-BODY mode (arm IK + fixed/locked legs), which is the
xr_teleoperate-equivalent behaviour -- so the stack is useful before you have a
trained policy, and gets full-body locomotion the moment you drop one in.

Training the policy is out of scope for this runtime repo; `docs/WHOLE_BODY.md`
describes the observation/action contract so a policy trained in IsaacLab/MuJoCo
can be exported and dropped here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.types import BodyTarget
from ..robots.base import RobotState


@dataclass
class PolicyConfig:
    onnx_path: str
    obs_dim: int
    act_dim: int
    action_scale: float = 0.25
    default_q: np.ndarray | None = None    # action is residual around this
    history_len: int = 1
    use_tensorrt: bool = False


class WholeBodyPolicy:
    """ONNX/TensorRT policy that maps (reference, proprio) -> joint targets."""

    def __init__(self, cfg: PolicyConfig, joint_names: list[str]):
        self.cfg = cfg
        self.joint_names = joint_names
        self._sess = None
        self._in_name = None
        self._out_name = None
        self._hist: list[np.ndarray] = []
        self.default_q = (
            cfg.default_q if cfg.default_q is not None else np.zeros(len(joint_names))
        )
        self.last_infer_ms = 0.0

    def load(self) -> None:
        if self.cfg.use_tensorrt:  # pragma: no cover
            self._load_tensorrt()
            return
        import onnxruntime as ort  # type: ignore

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._sess = ort.InferenceSession(self.cfg.onnx_path, providers=providers)
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name

    def _load_tensorrt(self):  # pragma: no cover
        raise NotImplementedError("TensorRT loader stub: see docs/WHOLE_BODY.md")

    def build_obs(self, target: BodyTarget, state: RobotState) -> np.ndarray:
        """Assemble the policy observation. Must match training exactly.

        Default layout (document & freeze when you train):
            [ root_lin_cmd(3), root_ang_cmd(1), torso_rpy(3),
              q(nq), dq(nq), last_action(nq),
              projected_gravity(3) ]
        """
        nq = len(self.joint_names)
        proj_grav = _projected_gravity(state.root_quat)
        last_action = self._hist[-1] if self._hist else np.zeros(nq)
        obs = np.concatenate([
            target.locomotion_cmd[:2],            # forward, lateral
            [target.locomotion_cmd[2]],           # yaw rate
            target.torso_rpy,
            state.q,
            state.dq,
            last_action,
            proj_grav,
        ]).astype(np.float32)
        return obs

    def act(self, target: BodyTarget, state: RobotState) -> np.ndarray:
        from ..core.clock import now

        if self._sess is None:
            raise RuntimeError("WholeBodyPolicy.load() not called")
        obs = self.build_obs(target, state)[None, :]
        t0 = now()
        action = self._sess.run([self._out_name], {self._in_name: obs})[0][0]
        self.last_infer_ms = (now() - t0) * 1e3
        self._hist.append(action)
        if len(self._hist) > max(1, self.cfg.history_len):
            self._hist.pop(0)
        return self.default_q + self.cfg.action_scale * action


def _projected_gravity(root_quat: np.ndarray | None) -> np.ndarray:
    if root_quat is None:
        return np.array([0.0, 0.0, -1.0], dtype=np.float32)
    from ..core.quat import quat_inv, quat_rotate

    g = np.array([0.0, 0.0, -1.0])
    return quat_rotate(quat_inv(root_quat), g)
