"""Minimal, dependency-light quaternion / SO(3) helpers (wxyz convention).

We deliberately keep these in pure numpy so the core pipeline, filters and
tests run without scipy/Pinocchio installed. If scipy is present, the rotation
matrix conversions defer to it for numerical robustness.

Convention: quaternions are (w, x, y, z), scalar-first, unit norm.
"""

from __future__ import annotations

import numpy as np

try:  # optional, only for to/from matrix robustness
    from scipy.spatial.transform import Rotation as _R  # type: ignore

    _HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY = False


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_inv(q: np.ndarray) -> np.ndarray:
    return quat_conj(quat_normalize(q))


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector v by quaternion q."""
    qv = np.array([0.0, v[0], v[1], v[2]])
    return quat_mul(quat_mul(q, qv), quat_conj(q))[1:]


def axis_angle_to_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    h = 0.5 * angle
    return np.array([np.cos(h), *(np.sin(h) * axis)])


def rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) (quaternion)."""
    theta = np.linalg.norm(rotvec)
    if theta < 1e-9:
        return np.array([1.0, 0.5 * rotvec[0], 0.5 * rotvec[1], 0.5 * rotvec[2]])
    axis = rotvec / theta
    return axis_angle_to_quat(axis, theta)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3) (rotation vector)."""
    q = quat_normalize(q)
    w = np.clip(q[0], -1.0, 1.0)
    v = q[1:]
    vn = np.linalg.norm(v)
    if vn < 1e-9:
        return 2.0 * v  # small-angle
    theta = 2.0 * np.arctan2(vn, w)
    return (theta / vn) * v


def quat_log_map(q_ref: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Rotation vector taking q_ref to q, expressed in q_ref's local frame.

    delta = log(q_ref^-1 * q). Used by the quaternion One-Euro filter.
    """
    dq = quat_mul(quat_inv(q_ref), q)
    return quat_to_rotvec(dq)


def quat_exp_map(q_ref: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    """Inverse of quat_log_map: apply a local rotation vector to q_ref."""
    return quat_normalize(quat_mul(q_ref, rotvec_to_quat(rotvec)))


def quat_slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    a = quat_normalize(a)
    b = quat_normalize(b)
    d = np.dot(a, b)
    if d < 0:
        b = -b
        d = -d
    if d > 0.9995:
        return quat_normalize(a + t * (b - a))
    theta0 = np.arccos(np.clip(d, -1, 1))
    theta = theta0 * t
    b2 = quat_normalize(b - a * d)
    return a * np.cos(theta) + b2 * np.sin(theta)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    if _HAVE_SCIPY:
        return _R.from_quat(q, scalar_first=True).as_matrix()
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    if _HAVE_SCIPY:
        return quat_normalize(_R.from_matrix(R).as_quat(scalar_first=True))
    tr = np.trace(R)
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    else:
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        if i == 0:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
    return quat_normalize(np.array([w, x, y, z]))


def quat_to_euler_rpy(q: np.ndarray) -> np.ndarray:
    """Return roll, pitch, yaw (XYZ intrinsic) in radians."""
    w, x, y, z = quat_normalize(q)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sinp = 2 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([roll, pitch, yaw])
