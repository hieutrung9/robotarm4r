"""
Geometric and Analytical Task Jacobians, Finite-Difference Verification, and SVD Singularity Analysis
for Topic 8 — Anthropomorphic 4R Camera Positioning Arm (Rz - Ry - Ry - Rx).

Implements Section VI (WP2 - Tasks 2.1 & 2.5):
1. `geometric_jacobian(q)`:
   6x4 geometric Jacobian J_geom(q) = [J_v(q)^T, J_w(q)^T]^T expressed in Base Frame {0}
   from cross-products z_{i-1} x (p_cam - o_{i-1}).
2. `analytical_linear_jacobian(q)` & `analytical_angular_jacobian(q)`:
   Closed-form trigonometric expressions derived from partial derivatives of p(q) and nominal axes.
3. `optical_axis_jacobian(q)`:
   3x4 Jacobian of the unit camera viewing direction u_view(q):
   du_view/dq = -[u_view(q)]_x J_w(q).
4. `task_vector_4d(q)` & `task_jacobian_4d(q)`:
   Feasible 4x4 task-space parameterization y_4d(q) = [x(q), y(q), z(q), q4]^T and its 4x4 Jacobian J_4d(q).
5. `verify_jacobian_finite_difference(q, eps=1e-7)`:
   Central finite-difference verification of J_v, J_w, J_view, and J_4d.
6. `analyze_singularity_metrics(q, rank_tol=1e-3)`:
   SVD singular values (sigma_1..sigma_4), sigma_min, numerical rank, condition number kappa(J),
   Yoshikawa manipulability index w(q), and physical singularity classification.
"""

from typing import Dict, List
import numpy as np

from config.robot_params import GEOMETRY, LinkGeometry
from src.kinematics import forward_kinematics


def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """Return the 3x3 skew-symmetric cross-product matrix [v]_x for a 3-vector v."""
    vx, vy, vz = np.asarray(v, dtype=float).reshape(3)
    return np.array([
        [ 0.0, -vz,  vy],
        [  vz, 0.0, -vx],
        [ -vy,  vx, 0.0],
    ], dtype=float)


def geometric_jacobian(q: np.ndarray, geom: LinkGeometry = GEOMETRY) -> Dict[str, np.ndarray]:
    """
    Task 2.1: Compute the 6x4 Geometric Jacobian J_geom(q) in the Base Coordinate Frame {0}.

    Derivation of Column i (for Revolute Joint i in {1, 2, 3, 4}):
    --------------------------------------------------------------
    - Active joint i rotates about unit axis z_{i-1}(q) passing through joint origin o_{i-1}(q):
        * Joint 1 (q1, Rz): axis z_0 = [0, 0, 1]^T at origin O_0 = [0, 0, 0]^T
        * Joint 2 (q2, -Ry): axis z_1 = [sin(q1), -cos(q1), 0]^T at origin O_1 = [0, 0, d1]^T
        * Joint 3 (q3, -Ry): axis z_2 = [sin(q1), -cos(q1), 0]^T at origin O_2(q1, q2)
        * Joint 4 (q4, Rx): axis z_3 = u_view(q1, q2, q3) at wrist/forearm line through O_3(q1, q2, q3)
    - Linear velocity contribution of joint i at camera center p_cam = O_4:
        J_{v, i}(q) = z_{i-1}(q) x (p_cam(q) - o_{i-1}(q))
      Notice that for Joint 4, (p_cam - O_3) = a4 * z_3 is parallel to z_3, so
      J_{v, 4}(q) = z_3 x (a4 * z_3) = [0, 0, 0]^T!
    - Angular velocity contribution of joint i in {0}:
        J_{w, i}(q) = z_{i-1}(q)

    Returns
    -------
    dict with:
        - `J_geom`: (6, 4) full geometric Jacobian [J_v; J_w] in {0}
        - `J_v`: (3, 4) linear velocity Jacobian in {0} (m/rad)
        - `J_w`: (3, 4) angular velocity Jacobian in {0} (rad/rad)
        - `J_pos_3x3`: (3, 3) active positioning sub-Jacobian J_v[:, :3] for (q1, q2, q3)
        - `fk`: forward kinematics dictionary at `q`
    """
    fk = forward_kinematics(q, geom=geom)
    p_cam = fk["p"]
    pts = fk["joint_positions"]
    origins = [
        pts["O0_base"],
        pts["O1_shoulder"],
        pts["O2_elbow"],
        pts["O3_wrist"],
    ]
    axes = fk["joint_axes_base"]  # shape (4, 3): z0, z1, z2, z3

    J_v = np.zeros((3, 4), dtype=float)
    J_w = np.zeros((3, 4), dtype=float)

    for i in range(4):
        z_i = axes[i]
        r_i = p_cam - origins[i]
        J_v[:, i] = np.cross(z_i, r_i)
        J_w[:, i] = z_i

    J_geom = np.vstack([J_v, J_w])
    return {
        "J_geom": J_geom,
        "J_v": J_v,
        "J_w": J_w,
        "J_pos_3x3": J_v[:, :3].copy(),
        "fk": fk,
    }


def analytical_jacobian_closed_form(q: np.ndarray, geom: LinkGeometry = GEOMETRY) -> Dict[str, np.ndarray]:
    """
    Closed-form trigonometric expressions for J_v(q) and J_w(q) in {0}, derived by direct
    symbolic differentiation of p(q) and the rotation chain Rz(q1)*Ry(-q2)*Ry(-q3)*Rx(q4).
    Used as an independent cross-check of the cross-product geometric Jacobian.
    """
    q1, q2, q3, _q4 = np.asarray(q, dtype=float).reshape(4)
    q23 = q2 + q3
    L34 = geom.a3 + geom.a4

    c1, s1 = np.cos(q1), np.sin(q1)
    c2, s2 = np.cos(q2), np.sin(q2)
    c23, s23 = np.cos(q23), np.sin(q23)

    r = geom.a2 * c2 + L34 * c23
    dr_dq2 = -geom.a2 * s2 - L34 * s23
    dr_dq3 = -L34 * s23

    J_v = np.array([
        [-s1 * r, c1 * dr_dq2, c1 * dr_dq3, 0.0],
        [ c1 * r, s1 * dr_dq2, s1 * dr_dq3, 0.0],
        [    0.0,           r,   L34 * c23, 0.0],
    ], dtype=float)

    J_w = np.array([
        [0.0,  s1,  s1,  c1 * c23],
        [0.0, -c1, -c1,  s1 * c23],
        [1.0, 0.0, 0.0,       s23],
    ], dtype=float)

    det_pos_3x3 = float(-geom.a2 * L34 * r * np.sin(q3))

    return {
        "J_geom": np.vstack([J_v, J_w]),
        "J_v": J_v,
        "J_w": J_w,
        "J_pos_3x3": J_v[:, :3].copy(),
        "det_pos_3x3": det_pos_3x3,
        "radial_reach_r": float(r),
    }


def optical_axis_jacobian(q: np.ndarray, geom: LinkGeometry = GEOMETRY) -> np.ndarray:
    """
    Compute the 3x4 Jacobian of the unit camera viewing direction u_view(q) = R(q) e_1:
        du_view / dt = omega x u_view = -[u_view]_x omega = (-[u_view]_x J_w(q)) dq/dt
    Hence:
        J_view(q) = d(u_view)/dq = -[u_view(q)]_x J_w(q)   (shape 3x4)
    Notice column 4 of J_view is zero because J_{w,4} = u_view and u_view x u_view = 0.
    """
    g = geometric_jacobian(q, geom=geom)
    u_view = g["fk"]["camera_view_dir"]
    J_w = g["J_w"]
    return -skew_symmetric(u_view) @ J_w


def task_vector_4d(q: np.ndarray, geom: LinkGeometry = GEOMETRY) -> np.ndarray:
    """
    Feasible 4-DOF Task Vector for the 4R Camera Positioning Robot:
        y_4d(q) = [x(q), y(q), z(q), q4]^T  in R^4
    where [x, y, z]^T is the 3D camera optical center position in {0} and q4 is the camera roll angle.
    """
    q_arr = np.asarray(q, dtype=float).reshape(4)
    fk = forward_kinematics(q_arr, geom=geom)
    return np.array([fk["p"][0], fk["p"][1], fk["p"][2], q_arr[3]], dtype=float)


def task_jacobian_4d(q: np.ndarray, geom: LinkGeometry = GEOMETRY) -> np.ndarray:
    """
    Compute the 4x4 Task Jacobian J_4d(q) = dy_4d(q)/dq for y_4d(q) = [x(q), y(q), z(q), q4]^T.
    Structure is block upper-triangular:
        J_4d(q) = [ J_pos_3x3(q1,q2,q3)   0_{3x1} ]
                  [      0_{1x3}            1     ]
    Therefore det(J_4d(q)) = det(J_pos_3x3(q)) = -a2 * (a3 + a4) * r(q2, q3) * sin(q3).
    """
    g = geometric_jacobian(q, geom=geom)
    J_4d = np.zeros((4, 4), dtype=float)
    J_4d[:3, :] = g["J_v"]
    J_4d[3, 3] = 1.0
    return J_4d


def verify_jacobian_finite_difference(
    q: np.ndarray,
    eps: float = 1e-7,
    geom: LinkGeometry = GEOMETRY,
) -> Dict[str, object]:
    """
    Task 2.1: Verify the analytical/geometric Jacobians (J_v, J_w, J_view, J_4d) against
    second-order central finite differences (step size `eps = 1e-7` rad).
    """
    q_arr = np.asarray(q, dtype=float).reshape(4)
    geom_res = geometric_jacobian(q_arr, geom=geom)
    closed_res = analytical_jacobian_closed_form(q_arr, geom=geom)
    J_v_ana = geom_res["J_v"]
    J_w_ana = geom_res["J_w"]
    J_view_ana = optical_axis_jacobian(q_arr, geom=geom)
    J_4d_ana = task_jacobian_4d(q_arr, geom=geom)

    J_v_fd = np.zeros((3, 4), dtype=float)
    J_w_fd = np.zeros((3, 4), dtype=float)
    J_view_fd = np.zeros((3, 4), dtype=float)
    J_4d_fd = np.zeros((4, 4), dtype=float)

    for i in range(4):
        dq = np.zeros(4, dtype=float)
        dq[i] = eps
        q_plus = q_arr + dq
        q_minus = q_arr - dq

        fk_p = forward_kinematics(q_plus, geom=geom)
        fk_m = forward_kinematics(q_minus, geom=geom)

        # 1. Linear velocity FD: dp/dq_i
        J_v_fd[:, i] = (fk_p["p"] - fk_m["p"]) / (2.0 * eps)

        # 2. Angular velocity FD via exact SO(3) relative rotation logarithm:
        # R(q + eps e_i) @ R(q - eps e_i)^T = exp(2 * eps * [omega_i]_x)
        R_rel = fk_p["R"] @ fk_m["R"].T
        vee = np.array([
            R_rel[2, 1] - R_rel[1, 2],
            R_rel[0, 2] - R_rel[2, 0],
            R_rel[1, 0] - R_rel[0, 1],
        ], dtype=float)
        sin_th = 0.5 * float(np.linalg.norm(vee))
        cos_th = 0.5 * float(np.trace(R_rel) - 1.0)
        th = float(np.arctan2(sin_th, np.clip(cos_th, -1.0, 1.0)))
        axis = vee / (2.0 * sin_th) if sin_th > 1e-15 else np.zeros(3)
        J_w_fd[:, i] = (th / (2.0 * eps)) * axis

        # 3. Optical axis FD: du_view/dq_i
        J_view_fd[:, i] = (fk_p["camera_view_dir"] - fk_m["camera_view_dir"]) / (2.0 * eps)

        # 4. 4D task vector FD: dy_4d/dq_i
        J_4d_fd[:, i] = (task_vector_4d(q_plus, geom=geom) - task_vector_4d(q_minus, geom=geom)) / (2.0 * eps)

    J_geom_ana = geom_res["J_geom"]
    J_geom_fd = np.vstack([J_v_fd, J_w_fd])

    err_Jv_max = float(np.max(np.abs(J_v_ana - J_v_fd)))
    err_Jw_max = float(np.max(np.abs(J_w_ana - J_w_fd)))
    err_Jgeom_frob = float(np.linalg.norm(J_geom_ana - J_geom_fd, ord="fro"))
    err_Jgeom_max = float(np.max(np.abs(J_geom_ana - J_geom_fd)))
    err_Jview_max = float(np.max(np.abs(J_view_ana - J_view_fd)))
    err_J4d_max = float(np.max(np.abs(J_4d_ana - J_4d_fd)))
    err_geom_vs_closed = float(np.max(np.abs(J_geom_ana - closed_res["J_geom"])))

    return {
        "q": q_arr,
        "J_geom_ana": J_geom_ana,
        "J_geom_fd": J_geom_fd,
        "J_4d_ana": J_4d_ana,
        "J_4d_fd": J_4d_fd,
        "err_Jv_max": err_Jv_max,
        "err_Jw_max": err_Jw_max,
        "err_Jgeom_frob": err_Jgeom_frob,
        "err_Jgeom_max": err_Jgeom_max,
        "err_Jview_max": err_Jview_max,
        "err_J4d_max": err_J4d_max,
        "err_geom_vs_closed": err_geom_vs_closed,
        "passed": bool(
            (err_Jgeom_max < 1e-7)
            and (err_Jview_max < 1e-7)
            and (err_J4d_max < 1e-7)
            and (err_geom_vs_closed < 1e-14)
        ),
    }


def analyze_singularity_metrics(
    q: np.ndarray,
    rank_tol: float = 1e-3,
    geom: LinkGeometry = GEOMETRY,
) -> Dict[str, object]:
    """
    Task 2.5: Quantitative Singularity & Manipulability Analysis at configuration `q`.

    Computes SVD, singular values, smallest singular value sigma_min, numerical rank
    (with published threshold `rank_tol = 1e-3`), condition number kappa = sigma_max / sigma_min,
    and Yoshikawa manipulability index for:
      1. The 4x4 Task Jacobian J_4d(q) = d[x, y, z, q4]/dq
      2. The 3x3 Positioning Sub-Jacobian J_pos(q) = d[x, y, z]/d[q1, q2, q3]
      3. The 6x4 Rectangular Geometric Jacobian J_geom(q) = [J_v; J_w]
    Note: Because J_geom is a 6x4 rectangular matrix, det(J_geom) is not defined; we use SVD
    singular values (sigma_1..sigma_4), rank, and generalized manipulability sqrt(det(J_geom^T J_geom)).
    """
    q_arr = np.asarray(q, dtype=float).reshape(4)
    closed = analytical_jacobian_closed_form(q_arr, geom=geom)
    J_geom = closed["J_geom"]          # 6x4 rectangular
    J_pos = closed["J_pos_3x3"]        # 3x3 square positioning sub-Jacobian
    J_4d = task_jacobian_4d(q_arr, geom=geom)  # 4x4 square task Jacobian

    # 1. SVD of 4x4 Task Jacobian J_4d
    s_4d = np.linalg.svd(J_4d, compute_uv=False)
    sigma_max_4d = float(s_4d[0])
    sigma_min_4d = float(s_4d[-1])
    rank_4d = int(np.sum(s_4d > rank_tol))
    cond_4d = float(sigma_max_4d / sigma_min_4d) if sigma_min_4d > 1e-15 else float("inf")
    manip_4d = float(np.prod(s_4d))  # equals |det(J_4d)| = sqrt(det(J_4d J_4d^T))

    # 2. SVD of 3x3 Positioning Sub-Jacobian J_pos
    s_pos = np.linalg.svd(J_pos, compute_uv=False)
    sigma_max_pos = float(s_pos[0])
    sigma_min_pos = float(s_pos[-1])
    rank_pos = int(np.sum(s_pos > rank_tol))
    cond_pos = float(sigma_max_pos / sigma_min_pos) if sigma_min_pos > 1e-15 else float("inf")
    det_pos = float(closed["det_pos_3x3"])
    manip_pos = float(abs(det_pos))

    # 3. SVD of 6x4 Rectangular Geometric Jacobian J_geom
    s_geom = np.linalg.svd(J_geom, compute_uv=False)
    sigma_max_geom = float(s_geom[0])
    sigma_min_geom = float(s_geom[-1])
    rank_geom = int(np.sum(s_geom > rank_tol))
    cond_geom = float(sigma_max_geom / sigma_min_geom) if sigma_min_geom > 1e-15 else float("inf")
    manip_geom = float(np.prod(s_geom))  # sqrt(det(J_geom^T J_geom))

    # Physical interpretation of singularity factors:
    # Factor 1: Elbow extension/fold factor |sin(q3)|
    # Factor 2: Shoulder radial distance from Z0 axis |r(q2, q3)|
    sin_q3 = float(np.sin(q_arr[2]))
    r_horiz = float(closed["radial_reach_r"])

    reasons: List[str] = []
    if abs(sin_q3) < 1e-2:
        reasons.append(f"Kỳ dị duỗi thẳng khuỷu tay (|sin(q3)| = {abs(sin_q3):.4f} ~ 0, q3 = {np.degrees(q_arr[2]):.2f}°)")
    elif abs(sin_q3) < 0.12:
        reasons.append(f"Gần kỳ dị duỗi thẳng khuỷu tay (|sin(q3)| = {abs(sin_q3):.4f}, q3 = {np.degrees(q_arr[2]):.2f}°)")

    if abs(r_horiz) < 1e-2:
        reasons.append(f"Kỳ dị trục đế/vai (r_horiz = {r_horiz:.4f} m ~ 0: tâm camera nằm trên trục Z0)")
    elif abs(r_horiz) < 0.08:
        reasons.append(f"Gần kỳ dị trục đế/vai (r_horiz = {r_horiz:.4f} m gần trục Z0)")

    if not reasons:
        status = "Bình thường (Well-Conditioned)"
    elif rank_4d < 4 or sigma_min_4d < rank_tol:
        status = "Kỳ dị động học (Rank-Deficient): " + "; ".join(reasons)
    else:
        status = "Gần điểm kỳ dị (Ill-Conditioned): " + "; ".join(reasons)

    return {
        "q_rad": q_arr,
        "q_deg": np.degrees(q_arr),
        "rank_tol": rank_tol,
        # 4x4 Task Jacobian metrics
        "sv_4d": s_4d,
        "sigma_max_4d": sigma_max_4d,
        "sigma_min_4d": sigma_min_4d,
        "rank_4d": rank_4d,
        "cond_4d": cond_4d,
        "manipulability_4d": manip_4d,
        # 3x3 Positioning Jacobian metrics
        "sv_pos": s_pos,
        "sigma_max_pos": sigma_max_pos,
        "sigma_min_pos": sigma_min_pos,
        "rank_pos": rank_pos,
        "cond_pos": cond_pos,
        "det_pos_3x3": det_pos,
        "manipulability_pos": manip_pos,
        # 6x4 Full Geometric Jacobian metrics
        "sv_geom": s_geom,
        "sigma_max_geom": sigma_max_geom,
        "sigma_min_geom": sigma_min_geom,
        "rank_geom": rank_geom,
        "cond_geom": cond_geom,
        "manipulability_geom": manip_geom,
        # Geometric factors
        "sin_q3": sin_q3,
        "radial_reach_r_m": r_horiz,
        "status": status,
    }
