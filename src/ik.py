"""
Numerical and Analytical Inverse Kinematics (IK) Solvers and Camera-Viewpoint Task Formulation
for Topic 8 — Anthropomorphic 4R Camera Positioning Arm (Rz - Ry - Ry - Rx).

Implements Section VI (WP2 - Tasks 2.2, 2.3, 2.4, 2.5, 2.6):
1. Task 2.2 (`CameraViewTarget`, `compute_camera_task_error_and_jacobian`, `construct_exact_camera_pose_from_object_target`):
   - Explicit 4-DOF task parameterization for a 4R camera positioning robot:
     * Because the robot has only 4 active joints (q1, q2, q3, q4) and its optical axis u_view(q)
       is collinear with the forearm-wrist link L3 + L4 (length L34 = a3 + a4 = 0.40 m), any 3D
       camera position p_cam = [x, y, z]^T already determines the shoulder-elbow triangle (q1, q2, q3)
       up to the 2 discrete elbow branches (elbow-down sin(q3)>=0 vs elbow-up sin(q3)<=0), while q4
       independently controls the camera roll about u_view!
     * Conversely, when the task is specified by a 3D target point on the object P_target = [X_t, Y_t, Z_t]^T,
       a standoff distance D_view > 0 along the viewing ray, an elbow posture branch (+1 or -1), and
       a desired sensor roll q4_des, the feasible camera position p_des and optical axis u_des are
       uniquely and consistently coupled so that the optical ray from p_des along u_view passes
       EXACTLY through P_target with zero residual error!
     * Also supports a weighted 7x4 / 6x4 overconstrained task vector (3D position p_des + 3D viewing
       unit vector u_des + roll q4_des with explicit weights w_pos, w_view, w_roll) to transparently
       demonstrate what happens when an incompatible 5D/6D target is commanded to a 4-DOF arm.
2. Task 2.3 (`solve_ik_numerical`):
   - Self-implemented iterative numerical IK solver supporting:
     * `"dls"` (Damped Least Squares / Levenberg-Marquardt with constant or SVD-adaptive damping)
     * `"pinv"` (Moore-Penrose Jacobian Pseudoinverse via SVD)
   - Full tracking of initial guess q0, per-iteration task error norm, position error, viewing-direction
     angular error, roll error, smallest singular value sigma_min(J), step size ||dq||, joint-limit
     clamping/projection, stagnation detection, max-step protection, and convergence status/reason.
3. Task 2.4 (`solve_ik_analytical_3dof_pos_and_roll`):
   - Closed-form analytical IK for the 3-DOF positioning subproblem (q1, q2, q3) + camera roll q4,
     returning all valid branches (elbow-down/up, front/back reach) inside joint limits for independent
     cross-verification of the numerical IK solver.
"""

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from config.robot_params import (
    GEOMETRY,
    JOINT_LIMITS_LOWER,
    JOINT_LIMITS_UPPER,
    LinkGeometry,
)
from src.jacobian import (
    analyze_singularity_metrics,
    geometric_jacobian,
    optical_axis_jacobian,
    task_jacobian_4d,
)
from src.kinematics import forward_kinematics


def wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    """Wrap angle(s) in radians to [-pi, +pi]."""
    return (np.asarray(angles, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class CameraTaskTarget:
    """
    Task 2.2: Complete specification of a 3D Camera Inspection Target for the 4R Arm.
    """
    target_id: str
    name: str
    category: str                         # "Viewpoint", "Normal", "Near-Singular", "Unreachable"
    p_des: Tuple[float, float, float]     # Desired 3D camera optical center [x, y, z] in {0} (m)
    look_at_point: Tuple[float, float, float]  # 3D point on/near object that camera looks at (m)
    u_view_des: Tuple[float, float, float]     # Desired unit optical axis vector in {0}
    q4_roll_des: float                    # Desired camera roll angle q4 (rad)
    standoff_distance: float              # Distance from p_des to look_at_point (m)
    q_ref: Optional[Tuple[float, float, float, float]] = None  # Reference joint solution if reachable
    pos_tol_m: float = 1e-5               # Position acceptance tolerance (m)
    view_tol_rad: float = 1e-4            # Viewing direction acceptance tolerance (rad)
    roll_tol_rad: float = 1e-4            # Roll angle acceptance tolerance (rad)
    notes: str = ""


def solve_ik_analytical_3dof_pos_and_roll(
    p_des: np.ndarray,
    q4_des: float = 0.0,
    geom: LinkGeometry = GEOMETRY,
    q_lower: np.ndarray = JOINT_LIMITS_LOWER,
    q_upper: np.ndarray = JOINT_LIMITS_UPPER,
    tol: float = 1e-7,
) -> Dict[str, object]:
    """
    Task 2.4: Closed-Form Analytical Inverse Kinematics for the 3-DOF Camera Positioning
    Subproblem (q1, q2, q3) + Camera Roll (q4).

    Mathematical Derivation:
    ------------------------
    Given desired camera optical center p_des = [x_d, y_d, z_d]^T in Base Frame {0}:
      1. From x_d = r * cos(q1), y_d = r * sin(q1), where r = a2*cos(q2) + L34*cos(q2 + q3)
         and L34 = a3 + a4 = 0.40 m:
         There are two candidate base yaw angles:
           - Front reach (r >= 0): q1_front = atan2(y_d, x_d), r_signed = +sqrt(x_d^2 + y_d^2)
           - Back/overhead reach (r < 0): q1_back = wrap_to_pi(q1_front + pi), r_signed = -sqrt(x_d^2 + y_d^2)
      2. In the vertical plane defined by q1, let:
           w = z_d - d1 = a2 * sin(q2) + L34 * sin(q2 + q3)
         Squaring and adding r_signed^2 + w^2 yields the law of cosines at the elbow joint q3:
           D^2 = r_signed^2 + w^2 = a2^2 + L34^2 + 2 * a2 * L34 * cos(q3)
         Hence:
           cos(q3) = (r_signed^2 + w^2 - a2^2 - L34^2) / (2 * a2 * L34)
         Reachability condition:
           |cos(q3)| <= 1  <==>  |a2 - L34| <= sqrt(r_signed^2 + w^2) <= a2 + L34 (i.e., 0.10 m <= D <= 0.70 m).
      3. For each valid cos(q3) in [-1, 1], there are two elbow branches:
           sin(q3) = +/- sqrt(1 - cos^2(q3))  -->  q3 = atan2(sin(q3), cos(q3))
           q2 = atan2(w, r_signed) - atan2(L34 * sin(q3), a2 + L34 * cos(q3))
      4. Finally, Joint 4 roll is decoupled from p_des: q4 = wrap_to_pi(q4_des).
    """
    x_d, y_d, z_d = np.asarray(p_des, dtype=float).reshape(3)
    L34 = geom.a3 + geom.a4
    w = z_d - geom.d1
    r_mag = float(np.hypot(x_d, y_d))
    dist_from_shoulder = float(np.hypot(r_mag, w))

    min_reach = abs(geom.a2 - L34)
    max_reach = geom.a2 + L34

    raw_cos_q3 = (r_mag * r_mag + w * w - geom.a2 * geom.a2 - L34 * L34) / (2.0 * geom.a2 * L34)
    geometrically_reachable = bool((raw_cos_q3 >= -1.0 - 1e-9) and (raw_cos_q3 <= 1.0 + 1e-9))

    if not geometrically_reachable:
        return {
            "geometrically_reachable": False,
            "reachable_within_limits": False,
            "dist_from_shoulder_m": dist_from_shoulder,
            "min_reach_m": min_reach,
            "max_reach_m": max_reach,
            "cos_q3_raw": float(raw_cos_q3),
            "all_branches": [],
            "valid_branches": [],
            "reason": (
                f"Mục tiêu nằm ngoài không gian làm việc hình học: khoảng cách từ vai D = {dist_from_shoulder:.4f} m "
                f"không thuộc [{min_reach:.2f}, {max_reach:.2f}] m (cos(q3) = {raw_cos_q3:.4f})."
            ),
        }

    cos_q3 = float(np.clip(raw_cos_q3, -1.0, 1.0))
    sin_q3_abs = float(np.sqrt(max(0.0, 1.0 - cos_q3 * cos_q3)))
    q1_base = float(np.arctan2(y_d, x_d)) if r_mag > 1e-12 else 0.0
    q4_wrapped = float(wrap_to_pi(q4_des))

    all_branches: List[Dict[str, object]] = []
    valid_branches: List[Dict[str, object]] = []

    for reach_sign, reach_label in [(+1.0, "Front"), (-1.0, "Back")]:
        q1 = q1_base if reach_sign > 0 else float(wrap_to_pi(q1_base + np.pi))
        r_signed = reach_sign * r_mag

        for elbow_sign, elbow_label in [(+1.0, "Elbow-Down (q3>=0)"), (-1.0, "Elbow-Up (q3<=0)")]:
            sin_q3 = elbow_sign * sin_q3_abs
            q3 = float(np.arctan2(sin_q3, cos_q3))
            q2 = float(np.arctan2(w, r_signed) - np.arctan2(L34 * sin_q3, geom.a2 + L34 * cos_q3))
            q2 = float(wrap_to_pi(q2))

            q_cand = np.array([q1, q2, q3, q4_wrapped], dtype=float)
            fk = forward_kinematics(q_cand, geom=geom)
            pos_err = float(np.linalg.norm(fk["p"] - np.asarray(p_des, dtype=float)))
            in_limits = bool(
                np.all(q_cand >= q_lower - tol) and np.all(q_cand <= q_upper + tol)
            )

            branch_info = {
                "branch_name": f"{reach_label} / {elbow_label}",
                "q": q_cand,
                "pos_err_m": pos_err,
                "camera_view_dir": fk["camera_view_dir"],
                "within_joint_limits": in_limits,
            }
            # Avoid duplicate when sin_q3_abs == 0
            if not any(np.linalg.norm(q_cand - b["q"]) < 1e-7 for b in all_branches):
                all_branches.append(branch_info)
                if in_limits and pos_err < 1e-6:
                    valid_branches.append(branch_info)

    return {
        "geometrically_reachable": True,
        "reachable_within_limits": len(valid_branches) > 0,
        "dist_from_shoulder_m": dist_from_shoulder,
        "min_reach_m": min_reach,
        "max_reach_m": max_reach,
        "cos_q3_raw": float(raw_cos_q3),
        "all_branches": all_branches,
        "valid_branches": valid_branches,
        "reason": (
            "Tìm thấy nghiệm giải tích hợp lệ trong giới hạn khớp."
            if len(valid_branches) > 0
            else "Điểm mục tiêu nằm trong mặt cầu tầm với nhưng mọi nhánh nghiệm đều vượt giới hạn góc khớp."
        ),
    }


def construct_exact_camera_target_from_object_point(
    target_id: str,
    name: str,
    category: str,
    look_at_point: np.ndarray,
    standoff_distance: float,
    elbow_branch: int = +1,
    q4_roll_des: float = 0.0,
    geom: LinkGeometry = GEOMETRY,
    notes: str = "",
) -> CameraTaskTarget:
    """
    Task 2.2: Construct a physically consistent 4-DOF Camera Inspection Target where the camera
    stands at distance `standoff_distance` from `look_at_point` and its optical axis u_view
    points EXACTLY at `look_at_point`.

    How? Because the optical axis u_view is along Link 3 + Link 4 (length L34 = a3 + a4 = 0.40 m),
    the ray from O_cam along u_view passes through `look_at_point` at distance `D_view` if and only if
    `look_at_point` is at distance `L_eff = a3 + a4 + D_view` from Elbow O2 along the forearm line!
    """
    pt = np.asarray(look_at_point, dtype=float).reshape(3)
    dx, dy, dz = pt[0], pt[1], pt[2] - geom.d1
    q1 = float(np.arctan2(dy, dx))
    r_horiz = float(np.hypot(dx, dy))
    w = dz
    L34 = geom.a3 + geom.a4
    L_eff = L34 + float(standoff_distance)

    dist_sq = r_horiz * r_horiz + w * w
    cos_q3 = float(np.clip((dist_sq - geom.a2 * geom.a2 - L_eff * L_eff) / (2.0 * geom.a2 * L_eff), -1.0, 1.0))
    sin_q3 = float(elbow_branch) * float(np.sqrt(max(0.0, 1.0 - cos_q3 * cos_q3)))
    q3 = float(np.arctan2(sin_q3, cos_q3))
    q2 = float(np.arctan2(w, r_horiz) - np.arctan2(L_eff * sin_q3, geom.a2 + L_eff * cos_q3))
    q_ref = np.array([q1, q2, q3, float(q4_roll_des)], dtype=float)

    fk = forward_kinematics(q_ref, geom=geom)
    p_des = fk["p"]
    u_des = fk["camera_view_dir"]

    return CameraTaskTarget(
        target_id=target_id,
        name=name,
        category=category,
        p_des=(float(p_des[0]), float(p_des[1]), float(p_des[2])),
        look_at_point=(float(pt[0]), float(pt[1]), float(pt[2])),
        u_view_des=(float(u_des[0]), float(u_des[1]), float(u_des[2])),
        q4_roll_des=float(q4_roll_des),
        standoff_distance=float(standoff_distance),
        q_ref=(float(q_ref[0]), float(q_ref[1]), float(q_ref[2]), float(q_ref[3])),
        notes=notes,
    )


def compute_camera_task_error_and_jacobian(
    q: np.ndarray,
    target: CameraTaskTarget,
    mode: str = "4d_pos_roll",
    weights: Tuple[float, float, float] = (1.0, 0.35, 0.25),
    geom: LinkGeometry = GEOMETRY,
) -> Dict[str, object]:
    """
    Task 2.2: Compute task error vector e(q) and consistent task Jacobian J_task(q) for IK.

    Modes supported:
    1. `"4d_pos_roll"` (Primary exact 4-DOF task parameterization for 4R robot):
       e(q) = [p_des - p(q); wrap_to_pi(q4_des - q4)] in R^4
       J_task(q) = J_4d(q) in R^{4x4}.
       Since the target `p_des` is constructed on the viewing line to `look_at_point`,
       driving e(q) -> 0 simultaneously achieves both `p(q) -> p_des` AND `u_view(q) -> u_view_des`!
    2. `"weighted_pos_view_roll"` (Combined 7x4 weighted task with position + viewing unit vector + roll):
       e(q) = [w_p * (p_des - p(q)); w_v * (u_view_des - u_view(q)); w_r * wrap_to_pi(q4_des - q4)] in R^7
       J_task(q) = [w_p * J_v(q); w_v * J_view(q); 0, 0, 0, w_r] in R^{7x4}.
       Demonstrates priority weighting when position and viewing direction are combined directly.
    """
    q_arr = np.asarray(q, dtype=float).reshape(4)
    fk = forward_kinematics(q_arr, geom=geom)
    p_cur = fk["p"]
    u_cur = fk["camera_view_dir"]

    p_des = np.asarray(target.p_des, dtype=float)
    u_des = np.asarray(target.u_view_des, dtype=float)
    u_des = u_des / np.linalg.norm(u_des)

    e_pos = p_des - p_cur
    e_view_vec = u_des - u_cur
    e_roll = float(wrap_to_pi(target.q4_roll_des - q_arr[3]))

    pos_err_norm = float(np.linalg.norm(e_pos))
    cos_view = float(np.clip(np.dot(u_cur, u_des), -1.0, 1.0))
    view_angle_err_rad = float(np.arccos(cos_view))
    roll_err_abs = abs(e_roll)

    if mode == "4d_pos_roll":
        e_vec = np.array([e_pos[0], e_pos[1], e_pos[2], e_roll], dtype=float)
        J_task = task_jacobian_4d(q_arr, geom=geom)
    elif mode == "weighted_pos_view_roll":
        w_p, w_v, w_r = weights
        g = geometric_jacobian(q_arr, geom=geom)
        J_v = g["J_v"]
        J_view = optical_axis_jacobian(q_arr, geom=geom)
        row_roll = np.array([[0.0, 0.0, 0.0, w_r]], dtype=float)
        e_vec = np.concatenate([w_p * e_pos, w_v * e_view_vec, [w_r * e_roll]])
        J_task = np.vstack([w_p * J_v, w_v * J_view, row_roll])
    else:
        raise ValueError(f"Unknown task mode: {mode}")

    return {
        "e_vec": e_vec,
        "J_task": J_task,
        "pos_err_m": pos_err_norm,
        "view_angle_err_rad": view_angle_err_rad,
        "view_angle_err_deg": float(np.degrees(view_angle_err_rad)),
        "roll_err_rad": roll_err_abs,
        "task_err_norm": float(np.linalg.norm(e_vec)),
        "fk": fk,
    }


def solve_ik_numerical(
    target: CameraTaskTarget,
    q_init: np.ndarray,
    method: str = "dls",
    task_mode: str = "4d_pos_roll",
    damping_lambda: float = 0.035,
    adaptive_damping: bool = True,
    sigma_threshold: float = 0.06,
    max_iterations: int = 150,
    pos_tol_m: Optional[float] = None,
    roll_tol_rad: Optional[float] = None,
    max_step_rad: float = 0.35,
    stagnation_tol: float = 1e-10,
    stagnation_patience: int = 12,
    enforce_joint_limits: bool = True,
    q_lower: np.ndarray = JOINT_LIMITS_LOWER,
    q_upper: np.ndarray = JOINT_LIMITS_UPPER,
    geom: LinkGeometry = GEOMETRY,
) -> Dict[str, object]:
    """
    Task 2.3: Self-Implemented Iterative Numerical Inverse Kinematics Solver.

    Supports two algorithms:
    1. `method = "dls"` (Damped Least Squares / Levenberg-Marquardt):
       Update rule:
         dq = J^T (J J^T + lambda_eff^2 I)^{-1} e
            = V * diag( sigma_i / (sigma_i^2 + lambda_eff^2) ) * U^T * e
       When `adaptive_damping=True`, damping is smoothly activated only near singularities
       (when sigma_min < sigma_threshold):
         lambda_eff^2 = lambda_0^2 * (1 - (sigma_min / sigma_threshold)^2)  if sigma_min < sigma_threshold
                        else 1e-6 * lambda_0^2
       This preserves fast quadratic Newton-Raphson convergence in normal regions while
       preventing step explosion near singularities!
    2. `method = "pinv"` (Standard Moore-Penrose Jacobian Pseudoinverse via SVD):
       Update rule:
         dq = J^+ e = V * diag( 1 / sigma_i ) * U^T * e  (for sigma_i > 1e-12)
       Near a kinematic singularity (sigma_min -> 0), 1 / sigma_min explodes, producing large
       erratic joint updates that hit joint limits or oscillate.
    """
    t_start = time.perf_counter()
    q_curr = np.asarray(q_init, dtype=float).reshape(4).copy()
    if enforce_joint_limits:
        q_curr = np.clip(q_curr, q_lower, q_upper)

    tol_p = target.pos_tol_m if pos_tol_m is None else float(pos_tol_m)
    tol_r = target.roll_tol_rad if roll_tol_rad is None else float(roll_tol_rad)

    history: List[Dict[str, float]] = []
    stagnation_count = 0
    prev_err_norm = float("inf")
    converged = False
    termination_status = "MAX_ITERATIONS_EXCEEDED"
    failure_reason = ""
    num_limit_clamps = 0
    num_step_clips = 0

    for it in range(max_iterations + 1):
        step_eval = compute_camera_task_error_and_jacobian(
            q_curr, target=target, mode=task_mode, geom=geom
        )
        e_vec = step_eval["e_vec"]
        J = step_eval["J_task"]
        pos_err = step_eval["pos_err_m"]
        view_err_rad = step_eval["view_angle_err_rad"]
        roll_err = step_eval["roll_err_rad"]
        err_norm = step_eval["task_err_norm"]

        # SVD of current task Jacobian
        U, s_vals, Vt = np.linalg.svd(J, full_matrices=False)
        sigma_max = float(s_vals[0])
        sigma_min = float(s_vals[-1])
        cond_num = float(sigma_max / sigma_min) if sigma_min > 1e-15 else float("inf")

        history.append({
            "iteration": int(it),
            "task_err_norm": err_norm,
            "pos_err_m": pos_err,
            "view_err_rad": view_err_rad,
            "view_err_deg": float(np.degrees(view_err_rad)),
            "roll_err_rad": roll_err,
            "sigma_min": sigma_min,
            "cond_num": cond_num,
        })

        # Check convergence criterion
        if (pos_err <= tol_p) and (roll_err <= tol_r):
            converged = True
            termination_status = "CONVERGED"
            failure_reason = ""
            break

        if it == max_iterations:
            ana = solve_ik_analytical_3dof_pos_and_roll(target.p_des, target.q4_roll_des, geom=geom)
            if not ana["geometrically_reachable"]:
                termination_status = "UNREACHABLE_TARGET_DETECTED"
                failure_reason = ana["reason"]
            elif not ana["reachable_within_limits"]:
                termination_status = "JOINT_LIMIT_BLOCKED_TARGET"
                failure_reason = ana["reason"]
            else:
                termination_status = "MAX_ITERATIONS_EXCEEDED"
                failure_reason = (
                    f"Không hội tụ sau {max_iterations} vòng lặp (pos_err = {pos_err:.3e} m > {tol_p:.1e} m)."
                )
            break

        # Compute raw joint update dq using SVD
        if method.lower() == "dls":
            if adaptive_damping:
                if sigma_min < sigma_threshold:
                    ratio = sigma_min / sigma_threshold
                    lam_sq = (damping_lambda ** 2) * (1.0 - ratio * ratio) + 1e-8
                else:
                    lam_sq = 1e-8
            else:
                lam_sq = damping_lambda ** 2

            filter_factors = s_vals / (s_vals * s_vals + lam_sq)
            dq_raw = Vt.T @ (filter_factors * (U.T @ e_vec))
        elif method.lower() == "pinv":
            inv_s = np.where(s_vals > 1e-10, 1.0 / s_vals, 0.0)
            dq_raw = Vt.T @ (inv_s * (U.T @ e_vec))
        else:
            raise ValueError(f"Unsupported IK method: {method}. Choose 'dls' or 'pinv'.")

        raw_step_norm = float(np.linalg.norm(dq_raw))
        history[-1]["raw_step_norm_rad"] = raw_step_norm

        # Step size limiting (protect against excessive step near singularity)
        max_abs_dq = float(np.max(np.abs(dq_raw)))
        if max_abs_dq > max_step_rad:
            dq = dq_raw * (max_step_rad / max_abs_dq)
            num_step_clips += 1
        else:
            dq = dq_raw

        q_next = q_curr + dq
        # Wrap rotational joints before clamping
        q_next[0] = float(wrap_to_pi(q_next[0]))
        q_next[3] = float(wrap_to_pi(q_next[3]))

        if enforce_joint_limits:
            q_clamped = np.clip(q_next, q_lower, q_upper)
            if not np.allclose(q_clamped, q_next, atol=1e-12):
                num_limit_clamps += 1
            q_next = q_clamped

        actual_step_norm = float(np.linalg.norm(q_next - q_curr))
        history[-1]["applied_step_norm_rad"] = actual_step_norm

        # Check stagnation (no progress in error or joint state)
        if abs(prev_err_norm - err_norm) < stagnation_tol and actual_step_norm < 1e-8:
            stagnation_count += 1
        else:
            stagnation_count = 0
        prev_err_norm = err_norm

        q_curr = q_next

        if stagnation_count >= stagnation_patience:
            termination_status = "STAGNATED_UNREACHABLE_OR_LIMIT"
            # Check if target is geometrically unreachable
            ana = solve_ik_analytical_3dof_pos_and_roll(target.p_des, target.q4_roll_des, geom=geom)
            if not ana["geometrically_reachable"]:
                failure_reason = ana["reason"]
            elif not ana["reachable_within_limits"]:
                failure_reason = ana["reason"]
            else:
                failure_reason = (
                    f"Thuật toán dừng do nghiệm không tiến triển thêm (chạm biên giới hạn khớp hoặc cực trị địa phương, "
                    f"pos_err = {pos_err:.4e} m)."
                )
            break

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    final_sing = analyze_singularity_metrics(q_curr, geom=geom)
    final_eval = compute_camera_task_error_and_jacobian(q_curr, target=target, mode=task_mode, geom=geom)

    if not converged and not failure_reason:
        ana = solve_ik_analytical_3dof_pos_and_roll(target.p_des, target.q4_roll_des, geom=geom)
        if not ana["geometrically_reachable"] or not ana["reachable_within_limits"]:
            failure_reason = ana["reason"]
        else:
            failure_reason = f"Vượt số vòng lặp tối đa ({max_iterations}), sai số vị trí cuối = {final_eval['pos_err_m']:.3e} m."

    return {
        "target_id": target.target_id,
        "target_name": target.name,
        "category": target.category,
        "method": method.upper(),
        "task_mode": task_mode,
        "q_init": np.asarray(q_init, dtype=float).reshape(4),
        "q_sol": q_curr,
        "converged": converged,
        "termination_status": termination_status,
        "failure_reason": failure_reason,
        "iterations": int(len(history) - 1),
        "solve_time_ms": float(elapsed_ms),
        "pos_err_m": float(final_eval["pos_err_m"]),
        "view_err_rad": float(final_eval["view_angle_err_rad"]),
        "view_err_deg": float(final_eval["view_angle_err_deg"]),
        "roll_err_rad": float(final_eval["roll_err_rad"]),
        "task_err_norm": float(final_eval["task_err_norm"]),
        "sigma_min_final": float(final_sing["sigma_min_4d"]),
        "cond_final": float(final_sing["cond_4d"]),
        "manipulability_final": float(final_sing["manipulability_4d"]),
        "max_raw_step_rad": float(max((h.get("raw_step_norm_rad", 0.0) for h in history), default=0.0)),
        "num_limit_clamps": int(num_limit_clamps),
        "num_step_clips": int(num_step_clips),
        "history": history,
    }


def generate_wp2_ik_target_suite(geom: LinkGeometry = GEOMETRY) -> List[CameraTaskTarget]:
    """
    Task 2.2 & 2.6 (T2): Generate the complete benchmark suite of 26 Camera Inspection Targets:
    - T01 .. T06: The 6 Planned Multi-View Camera Viewpoints around the 3D object (V1..V6, where T06=V6 is near-extended).
    - T07 .. T18: 12 Reachable Normal-Workspace Targets distributed across the upper/lower/left/right hemisphere.
    - T19 .. T24: 6 Reachable Near-Singular Targets:
        * T19: Near-Extended Elbow (q3 = -4.0 deg)
        * T20: Near-Extended Elbow (q3 = -2.0 deg)
        * T21: Near-Extended Elbow (q3 = -1.0 deg)
        * T22: Near-Extended Positive Elbow (q3 = +2.5 deg)
        * T23: Very Near-Extended Elbow (q3 = -0.4 deg)
        * T24: Near Shoulder-Axis / Overhead Singularity (r_horiz = 0.036 m near Z0 axis)
    - U01 .. U02: 2 Unreachable Targets outside the workspace (to verify active non-convergence detection):
        * U01: Exterior target at [0.85, 0.00, 0.40] m (distance from shoulder = 0.85 m > R_max = 0.70 m)
        * U02: Interior cavity target at [0.03, 0.00, 0.40] m (distance from shoulder = 0.03 m < R_min = 0.10 m)
    """
    from config.robot_params import PLANNED_VIEWPOINTS

    targets: List[CameraTaskTarget] = []

    # 1. T01..T06 from PLANNED_VIEWPOINTS (V1..V6)
    for idx, vp in enumerate(PLANNED_VIEWPOINTS, start=1):
        q_ref = np.array(vp.q_ref, dtype=float)
        fk = forward_kinematics(q_ref, geom=geom)
        cat = "Near-Singular" if vp.is_near_singular else "Normal"
        targets.append(
            CameraTaskTarget(
                target_id=f"T{idx:02d}_{vp.view_id}",
                name=vp.name,
                category=cat,
                p_des=tuple(float(x) for x in fk["p"]),
                look_at_point=vp.look_at_target,
                u_view_des=tuple(float(x) for x in fk["camera_view_dir"]),
                q4_roll_des=float(q_ref[3]),
                standoff_distance=float(vp.standoff_distance),
                q_ref=tuple(float(x) for x in q_ref),
                notes=vp.description,
            )
        )

    # 2. T07..T18: 12 Reachable Normal-Workspace Targets around the object & workspace
    normal_specs = [
        ("T07_Normal_FrontHigh",  "Góc nhìn cao phía trước (q3 = -95°)",            ( 0.00,  1.10, -1.6581,  0.10), 0.14),
        ("T08_Normal_LeftHigh",   "Góc nhìn cao bên trái (q1 = +25°, q3 = -100°)",  ( 0.4363,  1.15, -1.7453, 0.30), 0.14),
        ("T09_Normal_RightHigh",  "Góc nhìn cao bên phải (q1 = -25°, q3 = -100°)", (-0.4363,  1.15, -1.7453, -0.30), 0.14),
        ("T10_Normal_LeftMid",    "Góc nhìn ngang bên trái (q1 = +40°, q3 = -85°)", ( 0.6981,  0.75, -1.4835, 0.50), 0.15),
        ("T11_Normal_RightMid",   "Góc nhìn ngang bên phải (q1 = -40°, q3 = -85°)", (-0.6981,  0.75, -1.4835, -0.50), 0.15),
        ("T12_Normal_ElbowUp_C",  "Góc nhìn thấp chính diện (Elbow-Down, q3 = +95°)", ( 0.00, -1.25,  1.6581,  0.00), 0.14),
        ("T13_Normal_ElbowUp_L",  "Góc nhìn thấp bên trái (Elbow-Down, q3 = +100°)",  ( 0.35, -1.30,  1.7453, -0.40), 0.14),
        ("T14_Normal_ElbowUp_R",  "Góc nhìn thấp bên phải (Elbow-Down, q3 = +100°)",  (-0.35, -1.30,  1.7453,  0.40), 0.14),
        ("T15_Normal_WideYaw_L",  "Góc nhìn phương vị rộng +65° (q3 = -75°)",       ( 1.1345,  0.60, -1.3090,  0.80), 0.16),
        ("T16_Normal_WideYaw_R",  "Góc nhìn phương vị rộng -65° (q3 = -75°)",       (-1.1345,  0.60, -1.3090, -0.80), 0.16),
        ("T17_Normal_CompactFold","Tư thế gập sâu quan sát gần (q3 = -128°)",       ( 0.20,  1.55, -2.2340,  0.60), 0.12),
        ("T18_Normal_MidOblique", "Tư thế trung gian chuẩn (q3 = -60°)",            (-0.25,  0.50, -1.0472, -0.20), 0.15),
    ]
    for tid, tname, q_tuple, d_standoff in normal_specs:
        q_ref = np.array(q_tuple, dtype=float)
        fk = forward_kinematics(q_ref, geom=geom)
        look_pt = fk["p"] + d_standoff * fk["camera_view_dir"]
        targets.append(
            CameraTaskTarget(
                target_id=tid,
                name=tname,
                category="Normal",
                p_des=tuple(float(x) for x in fk["p"]),
                look_at_point=tuple(float(x) for x in look_pt),
                u_view_des=tuple(float(x) for x in fk["camera_view_dir"]),
                q4_roll_des=float(q_ref[3]),
                standoff_distance=float(d_standoff),
                q_ref=tuple(float(x) for x in q_ref),
                notes="Mục tiêu trong vùng làm việc bình thường (Well-Conditioned)",
            )
        )

    # 3. T19..T24: 6 Near-Singular Targets (5 Near-Extended Elbow + 1 Near-Overhead Axis)
    near_singular_specs = [
        ("T19_NearSing_Ext_4deg",   "Cánh tay gần duỗi thẳng (q3 = -4.0°)",        ( 0.18,  0.15, -np.radians(4.0),  0.20), 0.08),
        ("T20_NearSing_Ext_2deg",   "Cánh tay gần duỗi thẳng (q3 = -2.0°)",        (-0.22, -0.10, -np.radians(2.0), -0.30), 0.08),
        ("T21_NearSing_Ext_1deg",   "Cánh tay rất gần duỗi thẳng (q3 = -1.0°)",    ( 0.10,  0.08, -np.radians(1.0),  0.15), 0.08),
        ("T22_NearSing_Ext_Neg2.5", "Cánh tay gần duỗi thẳng dương (q3 = +2.5°)",  (-0.15,  0.12,  np.radians(2.5),  0.40), 0.08),
        ("T23_NearSing_Ext_0.4deg", "Cánh tay sát biên kỳ dị duỗi (q3 = -0.4°)",   ( 0.05, -0.04, -np.radians(0.4),  0.00), 0.06),
        ("T24_NearSing_Overhead",   "Cánh tay gần trục kỳ dị vai Z0 (r = 0.036 m)", ( 0.30,  1.52,  0.0000,           0.25), 0.10),
    ]
    for tid, tname, q_tuple, d_standoff in near_singular_specs:
        q_ref = np.array(q_tuple, dtype=float)
        fk = forward_kinematics(q_ref, geom=geom)
        look_pt = fk["p"] + d_standoff * fk["camera_view_dir"]
        targets.append(
            CameraTaskTarget(
                target_id=tid,
                name=tname,
                category="Near-Singular",
                p_des=tuple(float(x) for x in fk["p"]),
                look_at_point=tuple(float(x) for x in look_pt),
                u_view_des=tuple(float(x) for x in fk["camera_view_dir"]),
                q4_roll_des=float(q_ref[3]),
                standoff_distance=float(d_standoff),
                q_ref=tuple(float(x) for x in q_ref),
                notes="Cấu hình gần điểm kỳ dị động học (sigma_min nhỏ, số điều kiện kappa lớn)",
            )
        )

    # 4. U01..U02: 2 Unreachable Targets (outside reachable workspace)
    targets.append(
        CameraTaskTarget(
            target_id="U01_Unreachable_Exterior",
            name="Mục tiêu ngoài tầm với tối đa (D = 0.85 m > R_max = 0.70 m)",
            category="Unreachable",
            p_des=(0.85, 0.00, 0.40),
            look_at_point=(0.95, 0.00, 0.40),
            u_view_des=(1.00, 0.00, 0.00),
            q4_roll_des=0.0,
            standoff_distance=0.10,
            q_ref=None,
            notes="Vượt quá bán kính vươn tối đa 0.70 m tính từ khớp vai O1",
        )
    )
    targets.append(
        CameraTaskTarget(
            target_id="U02_Unreachable_Interior",
            name="Mục tiêu trong vùng chết lõi vai (D = 0.03 m < R_min = 0.10 m)",
            category="Unreachable",
            p_des=(0.03, 0.00, 0.40),
            look_at_point=(0.15, 0.00, 0.40),
            u_view_des=(1.00, 0.00, 0.00),
            q4_roll_des=0.0,
            standoff_distance=0.12,
            q_ref=None,
            notes="Nhỏ hơn bán kính gập tối thiểu |a2 - (a3 + a4)| = 0.10 m quanh khớp vai O1",
        )
    )

    return targets
