"""
Homogeneous transformations, 3D rotation matrices, Denavit-Hartenberg (DH) utilities,
Euler angles (ZYX and ZYZ conventions), and unit quaternions implemented from scratch.
"""

from typing import Dict, Tuple
import numpy as np


def rot_x(angle: float) -> np.ndarray:
    """3x3 basic rotation matrix about local X-axis by `angle` (radians)."""
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0,   c,  -s],
        [0.0,   s,   c],
    ], dtype=float)


def rot_y(angle: float) -> np.ndarray:
    """3x3 basic rotation matrix about local Y-axis by `angle` (radians)."""
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array([
        [  c, 0.0,   s],
        [0.0, 1.0, 0.0],
        [ -s, 0.0,   c],
    ], dtype=float)


def rot_z(angle: float) -> np.ndarray:
    """3x3 basic rotation matrix about local Z-axis by `angle` (radians)."""
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    return np.array([
        [  c,  -s, 0.0],
        [  s,   c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)


def make_transform(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Construct a 4x4 homogeneous transformation matrix from 3x3 R and 3-vector p."""
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.asarray(R, dtype=float).reshape(3, 3)
    T[:3, 3] = np.asarray(p, dtype=float).reshape(3)
    return T


def dh_standard(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """
    Standard Denavit-Hartenberg (Craig / Spong convention) 4x4 homogeneous transformation:
        T = Rot_z(theta) * Trans_z(d) * Trans_x(a) * Rot_x(alpha)
    """
    ct = float(np.cos(theta))
    st = float(np.sin(theta))
    ca = float(np.cos(alpha))
    sa = float(np.sin(alpha))

    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ], dtype=float)


def dh_modified(alpha_prev: float, a_prev: float, d: float, theta: float) -> np.ndarray:
    """
    Modified Denavit-Hartenberg (Craig proximal convention) 4x4 homogeneous transformation:
        T = Rot_x(alpha_{i-1}) * Trans_x(a_{i-1}) * Rot_z(theta_i) * Trans_z(d_i)
    """
    ct = float(np.cos(theta))
    st = float(np.sin(theta))
    ca = float(np.cos(alpha_prev))
    sa = float(np.sin(alpha_prev))

    return np.array([
        [       ct,       -st,  0.0,      a_prev],
        [ st * ca,   ct * ca,  -sa, -sa * d],
        [ st * sa,   ct * sa,   ca,  ca * d],
        [      0.0,       0.0,  0.0,     1.0],
    ], dtype=float)


def is_valid_rotation_matrix(R: np.ndarray, tol: float = 1e-10) -> Tuple[bool, Dict[str, float]]:
    """
    Verify that R is a valid SO(3) rotation matrix:
    1. R.shape == (3, 3)
    2. ||R^T R - I_3||_F < tol (orthonormality)
    3. |det(R) - 1.0| < tol (right-handed proper rotation)
    """
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        return False, {"orthogonality_error": float("inf"), "det_error": float("inf"), "det": float("nan")}
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    det_val = float(np.linalg.det(R))
    det_err = abs(det_val - 1.0)
    ok = (ortho_err <= tol) and (det_err <= tol)
    return ok, {
        "orthogonality_error": ortho_err,
        "det": det_val,
        "det_error": det_err,
    }


def is_valid_homogeneous_transform(T: np.ndarray, tol: float = 1e-10) -> Tuple[bool, Dict[str, float]]:
    """
    Verify that T is a valid SE(3) homogeneous transformation matrix:
    1. T.shape == (4, 4)
    2. T[:3, :3] in SO(3)
    3. Bottom row is [0, 0, 0, 1]
    """
    T = np.asarray(T, dtype=float)
    if T.shape != (4, 4):
        return False, {"bottom_row_error": float("inf")}
    rot_ok, info = is_valid_rotation_matrix(T[:3, :3], tol=tol)
    bottom_err = float(np.linalg.norm(T[3, :] - np.array([0.0, 0.0, 0.0, 1.0])))
    info["bottom_row_error"] = bottom_err
    return (rot_ok and bottom_err <= tol), info


def rotation_matrix_to_euler_zyx(R: np.ndarray, eps: float = 1e-9) -> Dict[str, object]:
    """
    Convert 3x3 rotation matrix R to intrinsic Z-Y-X Euler angles (Yaw-Pitch-Roll: alpha, beta, gamma)
    where R = Rot_z(yaw) * Rot_y(pitch) * Rot_x(roll).

    Representation Singularity (Gimbal Lock):
    Occurs when cos(pitch) == 0, i.e., pitch = +/- pi/2 (+/- 90 deg), where R[2, 0] = -sin(pitch) = -/+ 1.
    At this point, yaw and roll axes become collinear; only (yaw -/+ roll) is uniquely determined.
    By convention, roll is set to 0.0 in the gimbal-lock case.
    """
    R = np.asarray(R, dtype=float)
    sin_pitch = float(np.clip(-R[2, 0], -1.0, 1.0))
    cos_pitch = float(np.hypot(R[0, 0], R[1, 0]))
    gimbal_lock = bool(cos_pitch < eps)

    if not gimbal_lock:
        pitch = float(np.arctan2(sin_pitch, cos_pitch))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
    else:
        pitch = float(np.pi / 2.0 if sin_pitch >= 0.0 else -np.pi / 2.0)
        roll = 0.0
        if sin_pitch >= 0.0:
            # pitch = +pi/2: R[0,1] = sin(roll - yaw), R[1,1] = cos(roll - yaw) -> with roll=0, yaw = atan2(-R[0,1], R[1,1])
            yaw = float(np.arctan2(-R[0, 1], R[1, 1]))
        else:
            # pitch = -pi/2: R[0,1] = -sin(roll + yaw), R[1,1] = cos(roll + yaw) -> with roll=0, yaw = atan2(-R[0,1], R[1,1])
            yaw = float(np.arctan2(-R[0, 1], R[1, 1]))

    return {
        "yaw_z_rad": yaw,
        "pitch_y_rad": pitch,
        "roll_x_rad": roll,
        "angles_rad": np.array([yaw, pitch, roll], dtype=float),
        "angles_deg": np.degrees(np.array([yaw, pitch, roll], dtype=float)),
        "gimbal_lock": gimbal_lock,
        "cos_pitch": cos_pitch,
    }


def euler_zyx_to_rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Reconstruct 3x3 rotation matrix from intrinsic Z-Y-X Euler angles: R = Rot_z(yaw)*Rot_y(pitch)*Rot_x(roll)."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """
    Convert 3x3 rotation matrix R to unit quaternion q = [w, x, y, z]^T (scalar-first convention, w >= 0)
    using Shepperd's numerically stable method (singularity-free across all SO(3)).
    """
    R = np.asarray(R, dtype=float)
    tr = float(np.trace(R))

    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0  # S = 4*w
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0  # S = 4*x
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0  # S = 4*y
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0  # S = 4*z
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S

    quat = np.array([w, x, y, z], dtype=float)
    quat /= np.linalg.norm(quat)
    if quat[0] < 0.0:
        quat = -quat  # canonical hemisphere w >= 0
    return quat


def quaternion_to_rotation_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert unit quaternion q = [w, x, y, z]^T to 3x3 rotation matrix R."""
    quat = np.asarray(quat, dtype=float).reshape(4)
    quat = quat / np.linalg.norm(quat)
    w, x, y, z = quat

    return np.array([
        [1.0 - 2.0 * (y * y + z * z),       2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [      2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z),       2.0 * (y * z - x * w)],
        [      2.0 * (x * z - y * w),       2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def geodesic_rotation_error(R1: np.ndarray, R2: np.ndarray) -> float:
    """
    Compute the exact geodesic angular distance (in radians) on SO(3) between R1 and R2
    using the numerically well-conditioned atan2(sin_theta, cos_theta) formulation
    (avoids the ~1e-8 square-root loss of precision of arccos near theta = 0).
    """
    R_rel = np.asarray(R1, dtype=float).T @ np.asarray(R2, dtype=float)
    vee = np.array([
        R_rel[2, 1] - R_rel[1, 2],
        R_rel[0, 2] - R_rel[2, 0],
        R_rel[1, 0] - R_rel[0, 1],
    ], dtype=float)
    sin_angle = 0.5 * float(np.linalg.norm(vee))
    cos_angle = 0.5 * float(np.trace(R_rel) - 1.0)
    return float(np.arctan2(sin_angle, np.clip(cos_angle, -1.0, 1.0)))
