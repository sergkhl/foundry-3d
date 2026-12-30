"""Shared vectorized quaternion math in glTF (x, y, z, w) convention.

Pure NumPy with float64 internal precision to avoid angle loss near identity
and to keep shortest-arc slerp smooth across small sub-degree steps.
"""

from __future__ import annotations

import numpy as np


def normalize_quat(q: np.ndarray) -> np.ndarray:
    """Normalize (..., 4) quaternions in float64, mapping zero vectors to identity."""
    arr = np.asarray(q, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 4 or not np.isfinite(arr).all():
        raise ValueError("Expected finite (..., 4) quaternions")
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    identity = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return np.where(norm > 1e-12, arr / np.maximum(norm, 1e-12), identity)


def ensure_sign_continuity(q: np.ndarray, *, axis: int = 0) -> np.ndarray:
    """Normalize quaternions and flip signs along axis so adjacent dot products stay >= 0."""
    arr = np.asarray(q, dtype=np.float32).copy()
    if arr.ndim < 1 or arr.shape[-1] != 4 or not np.isfinite(arr).all():
        raise ValueError("Expected finite (..., 4) quaternions")
    arr /= np.linalg.norm(arr, axis=-1, keepdims=True)
    if arr.shape[axis] <= 1:
        return arr
    high = np.moveaxis(arr.astype(np.float64), axis, 0)
    flips = np.sum(high[1:] * high[:-1], axis=-1, keepdims=True) < 0.0
    signs = np.cumprod(np.where(flips, -1.0, 1.0), axis=0).astype(np.float32)
    moved = np.moveaxis(arr, axis, 0)
    moved[1:] *= signs
    return arr


def quat_conjugate_xyzw(q: np.ndarray) -> np.ndarray:
    """Return the conjugate (-x, -y, -z, w) of (..., 4) XYZW quaternions."""
    arr = np.asarray(q)
    return arr * np.array([-1.0, -1.0, -1.0, 1.0], dtype=arr.dtype)


def quat_multiply_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product for broadcastable (..., 4) XYZW quaternions."""
    qa = np.asarray(a, dtype=np.float64)
    qb = np.asarray(b, dtype=np.float64)
    va, vb = qa[..., :3], qb[..., :3]
    wa, wb = qa[..., 3:4], qb[..., 3:4]
    vec = wa * vb + va * wb + np.cross(va, vb)
    w = wa * wb - np.sum(va * vb, axis=-1, keepdims=True)
    return np.concatenate((vec, w), axis=-1)


def quat_chord_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest SO(3) geodesic angle in degrees between unit quaternions a and b.

    Uses the quaternion chord ratio 4 * atan2(min(||a-b||, ||a+b||), max(||a-b||, ||a+b||))
    so sub-degree differences near dot == 1 retain full float64 precision.
    """
    qa = normalize_quat(a)
    qb = normalize_quat(b)
    near = np.linalg.norm(qa - qb, axis=-1)
    far = np.linalg.norm(qa + qb, axis=-1)
    return np.degrees(4.0 * np.arctan2(np.minimum(near, far), np.maximum(near, far)))


def quat_magnitude_deg(q: np.ndarray) -> np.ndarray:
    """Rotation magnitude in degrees from identity for (..., 4) XYZW quaternions."""
    qa = np.asarray(q, dtype=np.float64)
    return np.degrees(2.0 * np.arctan2(np.linalg.norm(qa[..., :3], axis=-1), np.abs(qa[..., 3])))


def quat_dot_angle_deg(dot: np.ndarray | float) -> np.ndarray | float:
    """Shortest SO(3) angle in degrees from a unit quaternion dot product."""
    return np.degrees(2.0 * np.arccos(np.minimum(1.0, np.abs(dot))))


def quat_slerp_xyzw(q0: np.ndarray, q1: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation for (..., 4) XYZW quaternions.

    Parameter t broadcasts against q0.shape[:-1]. Uses numpy.sinc for smooth
    small-angle evaluation without branching discontinuities.
    """
    r0 = normalize_quat(q0)
    r1 = normalize_quat(q1)
    u = np.asarray(t, dtype=np.float64)
    while u.ndim < r0.ndim - 1:
        u = u[..., None]
    dot = np.sum(r0 * r1, axis=-1)
    theta = np.arccos(np.clip(np.abs(dot), 0.0, 1.0))
    den = np.sinc(theta / np.pi)
    a = (1.0 - u) * np.sinc((1.0 - u) * theta / np.pi) / den
    b = u * np.sinc(u * theta / np.pi) / den * np.where(dot < 0.0, -1.0, 1.0)
    out = a[..., None] * r0 + b[..., None] * r1
    return normalize_quat(out)


def quat_xyzw_to_matrix(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert unit (x, y, z, w) quaternions of shape (..., 4) to (..., 3, 3) matrices."""
    safe = normalize_quat(quat_xyzw)
    x, y, z, w = safe[..., 0], safe[..., 1], safe[..., 2], safe[..., 3]
    out = np.empty((*safe.shape[:-1], 3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    out[..., 0, 1] = 2.0 * (x * y - w * z)
    out[..., 0, 2] = 2.0 * (x * z + w * y)
    out[..., 1, 0] = 2.0 * (x * y + w * z)
    out[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    out[..., 1, 2] = 2.0 * (y * z - w * x)
    out[..., 2, 0] = 2.0 * (x * z - w * y)
    out[..., 2, 1] = 2.0 * (y * z + w * x)
    out[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return out
