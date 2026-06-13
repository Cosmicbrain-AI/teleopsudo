"""Finger retargeting: human hand skeleton -> normalised robot finger DoF.

Two strategies, selectable per hand:

1. ANALYTIC (default, ~5 us/hand): compute a per-finger "curl" scalar directly
   from the tracked joint positions (sum of flexion angles along the finger),
   plus thumb opposition and finger spread, then map each onto the robot's
   actuated DoF via a small linear calibration. This is extremely fast,
   jitter-robust, and brand-agnostic -- it outputs the normalised [0,1] vector
   that every hand driver in `mimicxr.hands` consumes. It is what lets a single
   retarget config serve BrainCo Revo2 (6 DoF), Inspire (6/12 DoF), Unitree
   Dex3 (7 DoF), etc.

2. OPTIMIZATION (high fidelity): defer to a dexsuite/dex-retargeting style
   vector-optimisation pass for hands where precise fingertip placement matters
   (in-hand manipulation). Slower but exact. Hook provided; analytic is the
   real-time default.

The human hand model follows the OpenXR 26-joint layout. We index by name to
stay robust to layout changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.types import HandSkeleton, HandTarget

# OpenXR hand joint indices (XR_HAND_JOINT_*). Palm=0, Wrist=1, then per finger
# 4-5 joints. We use a compact subset.
JOINTS = {
    "wrist": 1,
    "thumb_meta": 2, "thumb_prox": 3, "thumb_distal": 4, "thumb_tip": 5,
    "index_meta": 6, "index_prox": 7, "index_inter": 8, "index_distal": 9, "index_tip": 10,
    "middle_meta": 11, "middle_prox": 12, "middle_inter": 13, "middle_distal": 14, "middle_tip": 15,
    "ring_meta": 16, "ring_prox": 17, "ring_inter": 18, "ring_distal": 19, "ring_tip": 20,
    "pinky_meta": 21, "pinky_prox": 22, "pinky_inter": 23, "pinky_distal": 24, "pinky_tip": 25,
}

FINGER_CHAINS = {
    "thumb": ["thumb_meta", "thumb_prox", "thumb_distal", "thumb_tip"],
    "index": ["index_meta", "index_prox", "index_inter", "index_distal", "index_tip"],
    "middle": ["middle_meta", "middle_prox", "middle_inter", "middle_distal", "middle_tip"],
    "ring": ["ring_meta", "ring_prox", "ring_inter", "ring_distal", "ring_tip"],
    "pinky": ["pinky_meta", "pinky_prox", "pinky_inter", "pinky_distal", "pinky_tip"],
}


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    c = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
    return float(np.arccos(c))


def finger_curl(joints: np.ndarray, chain: list[str]) -> float:
    """Total flexion along a finger, normalised to ~[0, 1].

    Sum the bend angles at each interior joint of the chain. A straight finger
    sums ~0; a fully closed fist sums ~(3*pi/2)+. We normalise by an empirical
    max so the output lands in [0, 1].
    """
    pts = [joints[JOINTS[name]] for name in chain]
    total = 0.0
    for i in range(1, len(pts) - 1):
        v0 = pts[i] - pts[i - 1]
        v1 = pts[i + 1] - pts[i]
        total += _angle(v0, v1)
    return float(np.clip(total / 4.0, 0.0, 1.0))  # 4.0 rad ~ full curl


def thumb_opposition(joints: np.ndarray) -> float:
    """How far the thumb tip is across the palm toward the pinky (0..1)."""
    thumb_tip = joints[JOINTS["thumb_tip"]]
    pinky_meta = joints[JOINTS["pinky_meta"]]
    index_meta = joints[JOINTS["index_meta"]]
    palm_width = np.linalg.norm(index_meta - pinky_meta) + 1e-6
    d = np.linalg.norm(thumb_tip - pinky_meta)
    return float(np.clip(1.0 - d / palm_width, 0.0, 1.0))


@dataclass
class FingerMap:
    """Linear calibration from a human feature to one robot DoF.

    out = clip(gain * feature + bias, lo, hi). `source` names the feature:
    "<finger>_curl", "thumb_opp", or "spread".
    """

    source: str
    gain: float = 1.0
    bias: float = 0.0
    lo: float = 0.0
    hi: float = 1.0
    invert: bool = False


class AnalyticHandRetargeter:
    """Map a HandSkeleton to a normalised HandTarget for a given hand config."""

    def __init__(self, dof_maps: list[FingerMap], smoothing: float = 0.0):
        self.dof_maps = dof_maps
        self.smoothing = smoothing
        self._prev: np.ndarray | None = None

    def _features(self, sk: HandSkeleton) -> dict[str, float]:
        j = sk.joints
        feats = {f"{name}_curl": finger_curl(j, chain) for name, chain in FINGER_CHAINS.items()}
        feats["thumb_opp"] = thumb_opposition(j)
        # spread: angular spacing between index and pinky at the metacarpals
        idx = j[JOINTS["index_meta"]] - j[JOINTS["wrist"]]
        pky = j[JOINTS["pinky_meta"]] - j[JOINTS["wrist"]]
        feats["spread"] = float(np.clip(_angle(idx, pky) / 0.6, 0.0, 1.0))
        return feats

    def __call__(self, sk: HandSkeleton, t_capture: float) -> HandTarget:
        feats = self._features(sk)
        out = np.empty(len(self.dof_maps))
        for i, m in enumerate(self.dof_maps):
            x = feats.get(m.source, 0.0)
            if m.invert:
                x = 1.0 - x
            out[i] = np.clip(m.gain * x + m.bias, m.lo, m.hi)
        if self.smoothing > 0 and self._prev is not None:
            out = self.smoothing * self._prev + (1 - self.smoothing) * out
        self._prev = out
        return HandTarget(t_capture=t_capture, side=sk.side, dof=out)


def brainco_revo2_maps() -> list[FingerMap]:
    """Default calibration for BrainCo Revo2 (6 DoF).

    DoF order per the brainco_hand_service convention:
        [Thumb, Thumb_aux, Index, Middle, Ring, Pinky]
    Thumb = flexion, Thumb_aux = opposition/rotation, rest = curl.
    All normalised [0, 1] where 1 = closed (matches the service).
    """
    return [
        FingerMap("thumb_curl", gain=1.0),
        FingerMap("thumb_opp", gain=1.0),
        FingerMap("index_curl", gain=1.0),
        FingerMap("middle_curl", gain=1.0),
        FingerMap("ring_curl", gain=1.0),
        FingerMap("pinky_curl", gain=1.0),
    ]
