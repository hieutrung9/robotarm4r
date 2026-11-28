"""
Quantitative validation metrics for Forward Kinematics (WP1), Inverse Kinematics (WP2),
Trajectory Generation (WP3), and Dynamics/Control (WP4-WP5).
"""

from typing import Dict, List
import numpy as np
import pandas as pd

from config.robot_params import (
    GEOMETRY,
    JOINT_LIMITS_LOWER,
    JOINT_LIMITS_UPPER,
    MANUAL_TEST_CONFIGS,
    PLANNED_VIEWPOINTS,
    RANDOM_SEED,
    TARGET_OBJECT,
)
from src.kinematics import (
    analyze_camera_orientation,
    forward_kinematics,
    forward_kinematics_geometric,
)
from src.transforms import (
    geodesic_rotation_error,
    is_valid_homogeneous_transform,
    is_valid_rotation_matrix,
)


def evaluate_single_fk_configuration(
    config_id: str,
    name: str,
    q: np.ndarray,
    category: str = "Random",
    expected_p: np.ndarray = None,
    expected_view: np.ndarray = None,
) -> Dict[str, object]:
    """
    Evaluate DH Forward Kinematics against Independent Geometric FK and matrix validity checks.
    """
    q_arr = np.asarray(q, dtype=float).reshape(4)
    fk_dh = forward_kinematics(q_arr, geom=GEOMETRY)
    fk_geo = forward_kinematics_geometric(q_arr, geom=GEOMETRY)

    p_dh = fk_dh["p"]
    p_geo = fk_geo["p"]
    R_dh = fk_dh["R"]
    R_geo = fk_geo["R"]

    pos_err_vs_geo = float(np.linalg.norm(p_dh - p_geo))
    rot_frob_err_vs_geo = float(np.linalg.norm(R_dh - R_geo, ord="fro"))
    rot_geodesic_err_rad = geodesic_rotation_error(R_dh, R_geo)

    # Check intermediate joint coordinates consistency
    chain_err = float(np.max(np.linalg.norm(
        fk_dh["joint_positions"]["chain_xyz"] - fk_geo["chain_xyz"], axis=1
    )))

    rot_ok, rot_info = is_valid_rotation_matrix(R_dh, tol=1e-10)
    se3_ok, se3_info = is_valid_homogeneous_transform(fk_dh["T_base_tool"], tol=1e-10)

    expected_pos_err = float(np.linalg.norm(p_dh - np.asarray(expected_p))) if expected_p is not None else np.nan
    expected_view_err = (
        float(np.linalg.norm(fk_dh["camera_view_dir"] - np.asarray(expected_view)))
        if expected_view is not None
        else np.nan
    )

    within_limits = bool(np.all(q_arr >= JOINT_LIMITS_LOWER - 1e-12) and np.all(q_arr <= JOINT_LIMITS_UPPER + 1e-12))
    passed = bool(
        rot_ok
        and se3_ok
        and (pos_err_vs_geo < 1e-12)
        and (rot_geodesic_err_rad < 1e-12)
        and (chain_err < 1e-12)
        and (np.isnan(expected_pos_err) or expected_pos_err < 1e-12)
        and (np.isnan(expected_view_err) or expected_view_err < 1e-12)
    )

    return {
        "config_id": config_id,
        "category": category,
        "name": name,
        "q1_rad": float(q_arr[0]),
        "q2_rad": float(q_arr[1]),
        "q3_rad": float(q_arr[2]),
        "q4_rad": float(q_arr[3]),
        "q1_deg": float(np.degrees(q_arr[0])),
        "q2_deg": float(np.degrees(q_arr[1])),
        "q3_deg": float(np.degrees(q_arr[2])),
        "q4_deg": float(np.degrees(q_arr[3])),
        "within_joint_limits": within_limits,
        "x_dh_m": float(p_dh[0]),
        "y_dh_m": float(p_dh[1]),
        "z_dh_m": float(p_dh[2]),
        "x_geo_m": float(p_geo[0]),
        "y_geo_m": float(p_geo[1]),
        "z_geo_m": float(p_geo[2]),
        "view_x": float(fk_dh["camera_view_dir"][0]),
        "view_y": float(fk_dh["camera_view_dir"][1]),
        "view_z": float(fk_dh["camera_view_dir"][2]),
        "pos_err_vs_geo_m": pos_err_vs_geo,
        "rot_frob_err_vs_geo": rot_frob_err_vs_geo,
        "rot_geodesic_err_rad": rot_geodesic_err_rad,
        "chain_max_err_m": chain_err,
        "expected_pos_err_m": expected_pos_err,
        "expected_view_err": expected_view_err,
        "det_R": float(rot_info["det"]),
        "ortho_err": float(rot_info["orthogonality_error"]),
        "se3_bottom_err": float(se3_info["bottom_row_error"]),
        "passed": passed,
    }


def run_wp1_fk_validation_suite(num_random: int = 20, seed: int = RANDOM_SEED) -> Dict[str, object]:
    """
    Execute Task 1.6 (T1):
    - 5 manually interpretable configurations
    - `num_random` (default 20) random configurations uniformly sampled within valid joint limits
    - Detailed orientation analysis for at least 3 representative poses (including Gimbal Lock)
    - Evaluation of the 6 planned camera viewpoints around the 3D object
    """
    rows: List[Dict[str, object]] = []

    # 1. 5 Manual configurations
    for cfg in MANUAL_TEST_CONFIGS:
        row = evaluate_single_fk_configuration(
            config_id=cfg["id"],
            name=cfg["name"],
            q=np.array(cfg["q"], dtype=float),
            category="Manual",
            expected_p=np.array(cfg["expected_p"], dtype=float),
            expected_view=np.array(cfg["expected_view"], dtype=float),
        )
        rows.append(row)

    # 2. 20 Random configurations inside joint limits
    rng = np.random.default_rng(seed)
    for idx in range(1, num_random + 1):
        q_rand = rng.uniform(JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER)
        row = evaluate_single_fk_configuration(
            config_id=f"R{idx:02d}",
            name=f"Cấu hình ngẫu nhiên hợp lệ #{idx:02d} (Seed={seed})",
            q=q_rand,
            category="Random",
        )
        rows.append(row)

    df = pd.DataFrame(rows)

    # 3. Orientation representation analysis (Task 1.4) on 3 distinct poses:
    # Pose A: Oblique multi-axis camera view (Viewpoint V2)
    # Pose B: Rolled sensor view (Viewpoint V5)
    # Pose C: Vertical upward pose (M3_Vertical_Up) -> Exhibits ZYX Euler Gimbal Lock!
    orientation_cases = [
        ("Pose_A_Oblique_View_V2", PLANNED_VIEWPOINTS[1].q_ref, "Tư thế nhìn chéo thông thường (không kỳ dị biểu diễn)"),
        ("Pose_B_Rolled_View_V5", PLANNED_VIEWPOINTS[4].q_ref, "Tư thế nhìn góc rộng có xoay cảm biến q4 = 45 độ"),
        ("Pose_C_Gimbal_Lock_M3", MANUAL_TEST_CONFIGS[2]["q"], "Tư thế vươn thẳng đứng (Pitch = -90 độ -> Kỳ dị biểu diễn Gimbal Lock của góc Euler ZYX)"),
    ]
    orientation_results = []
    for cid, q_val, desc in orientation_cases:
        info = analyze_camera_orientation(np.array(q_val, dtype=float), geom=GEOMETRY)
        info["case_id"] = cid
        info["description"] = desc
        orientation_results.append(info)

    # 4. Evaluate 6 planned camera viewpoints around the target object
    viewpoint_rows = []
    obj_center = np.array(TARGET_OBJECT.center_base, dtype=float)
    for vp in PLANNED_VIEWPOINTS:
        fk = forward_kinematics(np.array(vp.q_ref, dtype=float), geom=GEOMETRY)
        p_cam = fk["p"]
        u_view = fk["camera_view_dir"]
        target_pt = np.array(vp.look_at_target, dtype=float)
        ray_point = p_cam + vp.standoff_distance * u_view
        ray_target_err = float(np.linalg.norm(ray_point - target_pt))
        dist_to_obj_center = float(np.linalg.norm(p_cam - obj_center))
        # Angle between optical axis u_view and vector (target_pt - p_cam)
        vec_to_target = target_pt - p_cam
        unit_to_target = vec_to_target / np.linalg.norm(vec_to_target)
        pointing_angle_err_deg = float(np.degrees(np.arccos(np.clip(np.dot(u_view, unit_to_target), -1.0, 1.0))))
        # Distance from shoulder O1=(0,0,d1) to O_cam
        shoulder_dist = float(np.linalg.norm(p_cam - np.array([0.0, 0.0, GEOMETRY.d1])))

        viewpoint_rows.append({
            "view_id": vp.view_id,
            "name": vp.name,
            "q1_rad": vp.q_ref[0],
            "q2_rad": vp.q_ref[1],
            "q3_rad": vp.q_ref[2],
            "q4_rad": vp.q_ref[3],
            "q3_deg": float(np.degrees(vp.q_ref[2])),
            "cam_x_m": float(p_cam[0]),
            "cam_y_m": float(p_cam[1]),
            "cam_z_m": float(p_cam[2]),
            "view_dir_x": float(u_view[0]),
            "view_dir_y": float(u_view[1]),
            "view_dir_z": float(u_view[2]),
            "target_x_m": float(target_pt[0]),
            "target_y_m": float(target_pt[1]),
            "target_z_m": float(target_pt[2]),
            "standoff_m": float(vp.standoff_distance),
            "dist_to_obj_center_m": dist_to_obj_center,
            "shoulder_reach_m": shoulder_dist,
            "reach_ratio_pct": float(100.0 * shoulder_dist / GEOMETRY.max_reach_from_shoulder),
            "ray_target_err_m": ray_target_err,
            "pointing_angle_err_deg": pointing_angle_err_deg,
            "is_near_singular": vp.is_near_singular,
        })
    df_viewpoints = pd.DataFrame(viewpoint_rows)

    summary = {
        "total_configs": int(len(df)),
        "num_manual": int((df["category"] == "Manual").sum()),
        "num_random": int((df["category"] == "Random").sum()),
        "all_passed": bool(df["passed"].all()),
        "max_pos_err_vs_geo_m": float(df["pos_err_vs_geo_m"].max()),
        "mean_pos_err_vs_geo_m": float(df["pos_err_vs_geo_m"].mean()),
        "max_rot_geodesic_err_rad": float(df["rot_geodesic_err_rad"].max()),
        "max_rot_frob_err_vs_geo": float(df["rot_frob_err_vs_geo"].max()),
        "max_ortho_err": float(df["ortho_err"].max()),
        "max_det_err": float(np.max(np.abs(df["det_R"] - 1.0))),
    }

    return {
        "df_fk_tests": df,
        "df_viewpoints": df_viewpoints,
        "orientation_results": orientation_results,
        "summary": summary,
    }


# ===========================================================================
# WP2 (SECTION VI) — JACOBIAN, SINGULARITY & NUMERICAL IK EVALUATION SUITE
# ===========================================================================

def run_wp2_jacobian_and_ik_validation_suite() -> Dict[str, object]:
    """
    Execute the complete WP2 (Section VI) verification and experimental suite (Tasks 2.1 to 2.6, T2 & T3):
    1. Task 2.1: Central Finite-Difference verification of J_geom, J_v, J_w, J_view, J_4d across
       all 25 configurations from T1 (5 Manual + 20 Random) + the 6 Planned Viewpoints (V1..V6).
    2. Task 2.4: Analytical 3-DOF + Roll IK cross-check on all 24 reachable targets.
    3. Task 2.5 (T3): Singularity & Manipulability analysis (SVD singular values sigma_1..sigma_4,
       sigma_min, numerical rank, condition number kappa, Yoshikawa manipulability) across:
         - Normal operating poses (V1..V5, M4)
         - Near-extended elbow poses (V6: q3=3.44 deg, T19..T23: q3=4 deg down to 0.4 deg)
         - Near-overhead shoulder pose (T24: r_horiz = 0.036 m)
         - Exact elbow singularity (M1: q3 = 0 deg -> rank = 3, sigma_min = 0)
         - Exact double singularity (M3: q3 = 0 deg & r_horiz = 0 m -> rank = 2, sigma_min = 0)
    4. Task 2.6 (T2): Numerical IK evaluation across 26 targets (24 Reachable + 2 Unreachable)
       comparing Damped Least Squares (DLS) vs Jacobian Pseudoinverse (PINV), plus:
         - Multi-initial-guess sensitivity analysis (5 initial guesses x 8 representative targets = 40 runs)
         - Singularity proximity sweep (12 elbow angles from q3 = 90 deg down to q3 = 0.05 deg)
           to quantitatively answer the Topic 8 Engineering Question.
    """
    from src.jacobian import analyze_singularity_metrics, verify_jacobian_finite_difference
    from src.ik import (
        CameraTaskTarget,
        generate_wp2_ik_target_suite,
        solve_ik_analytical_3dof_pos_and_roll,
        solve_ik_numerical,
        wrap_to_pi,
    )

    # -----------------------------------------------------------------------
    # 1. Task 2.1: Finite-Difference Jacobian Verification (31 configurations)
    # -----------------------------------------------------------------------
    fd_rows = []
    # 5 manual
    for cfg in MANUAL_TEST_CONFIGS:
        res = verify_jacobian_finite_difference(np.array(cfg["q"], dtype=float))
        fd_rows.append({
            "config_id": cfg["id"],
            "category": "Manual",
            "q_deg": f"({np.degrees(cfg['q'][0]):.1f}°, {np.degrees(cfg['q'][1]):.1f}°, {np.degrees(cfg['q'][2]):.1f}°, {np.degrees(cfg['q'][3]):.1f}°)",
            "err_Jv_max": res["err_Jv_max"],
            "err_Jw_max": res["err_Jw_max"],
            "err_Jgeom_frob": res["err_Jgeom_frob"],
            "err_Jgeom_max": res["err_Jgeom_max"],
            "err_Jview_max": res["err_Jview_max"],
            "err_J4d_max": res["err_J4d_max"],
            "err_geom_vs_closed": res["err_geom_vs_closed"],
            "passed": res["passed"],
        })

    # 6 viewpoints
    for vp in PLANNED_VIEWPOINTS:
        res = verify_jacobian_finite_difference(np.array(vp.q_ref, dtype=float))
        fd_rows.append({
            "config_id": vp.view_id,
            "category": "Viewpoint",
            "q_deg": f"({np.degrees(vp.q_ref[0]):.1f}°, {np.degrees(vp.q_ref[1]):.1f}°, {np.degrees(vp.q_ref[2]):.1f}°, {np.degrees(vp.q_ref[3]):.1f}°)",
            "err_Jv_max": res["err_Jv_max"],
            "err_Jw_max": res["err_Jw_max"],
            "err_Jgeom_frob": res["err_Jgeom_frob"],
            "err_Jgeom_max": res["err_Jgeom_max"],
            "err_Jview_max": res["err_Jview_max"],
            "err_J4d_max": res["err_J4d_max"],
            "err_geom_vs_closed": res["err_geom_vs_closed"],
            "passed": res["passed"],
        })

    # 20 random
    rng = np.random.default_rng(RANDOM_SEED)
    for idx in range(1, 21):
        q_rand = rng.uniform(JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER)
        res = verify_jacobian_finite_difference(q_rand)
        fd_rows.append({
            "config_id": f"R{idx:02d}",
            "category": "Random",
            "q_deg": f"({np.degrees(q_rand[0]):.1f}°, {np.degrees(q_rand[1]):.1f}°, {np.degrees(q_rand[2]):.1f}°, {np.degrees(q_rand[3]):.1f}°)",
            "err_Jv_max": res["err_Jv_max"],
            "err_Jw_max": res["err_Jw_max"],
            "err_Jgeom_frob": res["err_Jgeom_frob"],
            "err_Jgeom_max": res["err_Jgeom_max"],
            "err_Jview_max": res["err_Jview_max"],
            "err_J4d_max": res["err_J4d_max"],
            "err_geom_vs_closed": res["err_geom_vs_closed"],
            "passed": res["passed"],
        })
    df_fd = pd.DataFrame(fd_rows)

    # -----------------------------------------------------------------------
    # 2. Task 2.5 (T3): Singularity & Manipulability Benchmark Table
    # -----------------------------------------------------------------------
    singularity_cases = [
        ("S01_Normal_V1_TopDown",     "Hoạt động bình thường (Góc nhìn V1, q3=-117.8°)",     PLANNED_VIEWPOINTS[0].q_ref),
        ("S02_Normal_V2_ObliqueL",    "Hoạt động bình thường (Góc nhìn V2, q3=-113.1°)",     PLANNED_VIEWPOINTS[1].q_ref),
        ("S03_Normal_V4_ElbowUp",     "Hoạt động bình thường (Góc nhìn V4, q3=+114.6°)",     PLANNED_VIEWPOINTS[3].q_ref),
        ("S04_Normal_M4_LShape90",    "Cấu hình vuông góc chữ L tối ưu (q3=+90.0°)",        MANUAL_TEST_CONFIGS[3]["q"]),
        ("S05_NearExt_4.0deg",        "Gần duỗi thẳng nhẹ (q3 = -4.0°)",                    (0.18,  0.15, -np.radians(4.0), 0.20)),
        ("S06_NearExt_V6_3.44deg",    "Góc nhìn V6: Cánh tay gần duỗi thẳng (q3 = -3.44°)", PLANNED_VIEWPOINTS[5].q_ref),
        ("S07_NearExt_1.0deg",        "Rất gần điểm kỳ dị duỗi thẳng (q3 = -1.0°)",         (0.10,  0.08, -np.radians(1.0), 0.15)),
        ("S08_NearExt_0.4deg",        "Sát điểm kỳ dị duỗi thẳng (q3 = -0.4°)",             (0.05, -0.04, -np.radians(0.4), 0.00)),
        ("S09_NearOverhead_AxisZ0",   "Gần kỳ dị trục vai Z0 (r_horiz = 0.036 m)",          (0.30,  1.52,  0.0000, 0.25)),
        ("S10_ExactSing_Elbow0_M1",   "Kỳ dị duỗi thẳng hoàn toàn (q3 = 0.0°, M1 Home)",    MANUAL_TEST_CONFIGS[0]["q"]),
        ("S11_ExactSing_Fold180",     "Kỳ dị gập sát khuỷu lý thuyết (q3 = 180.0°)",        (0.00,  0.00, np.pi, 0.00)),
        ("S12_ExactDoubleSing_M3",    "Kỳ dị kép: Duỗi thẳng + Trục Z0 (q3=0°, r=0, M3)",   MANUAL_TEST_CONFIGS[2]["q"]),
    ]
    sing_rows = []
    for sid, sdesc, q_val in singularity_cases:
        m = analyze_singularity_metrics(np.array(q_val, dtype=float), rank_tol=1e-3)
        sv4 = m["sv_4d"]
        sv6 = m["sv_geom"]
        sing_rows.append({
            "case_id": sid,
            "description": sdesc,
            "q1_deg": float(m["q_deg"][0]),
            "q2_deg": float(m["q_deg"][1]),
            "q3_deg": float(m["q_deg"][2]),
            "q4_deg": float(m["q_deg"][3]),
            "sin_q3": float(m["sin_q3"]),
            "r_horiz_m": float(m["radial_reach_r_m"]),
            "sv1_4d": float(sv4[0]),
            "sv2_4d": float(sv4[1]),
            "sv3_4d": float(sv4[2]),
            "sigma_min_4d": float(m["sigma_min_4d"]),
            "rank_4d": int(m["rank_4d"]),
            "cond_4d": float(m["cond_4d"]),
            "manip_4d": float(m["manipulability_4d"]),
            "det_pos_3x3": float(m["det_pos_3x3"]),
            "sigma_min_geom_6x4": float(m["sigma_min_geom"]),
            "rank_geom_6x4": int(m["rank_geom"]),
            "cond_geom_6x4": float(m["cond_geom"]),
            "manip_geom_6x4": float(m["manipulability_geom"]),
            "status": m["status"],
        })
    df_sing = pd.DataFrame(sing_rows)

    # -----------------------------------------------------------------------
    # 3. Task 2.6 (T2): Evaluate Numerical IK (DLS & PINV) + Analytical Cross-Check on 26 Targets
    # -----------------------------------------------------------------------
    targets = generate_wp2_ik_target_suite(geom=GEOMETRY)
    ik_rows = []
    convergence_histories = {}

    rng_ik = np.random.default_rng(RANDOM_SEED + 100)
    for t in targets:
        # Construct deterministic initial guess q0:
        # For reachable targets, perturb reference configuration by ~[+0.32, -0.28, +0.26, -0.35] rad (~15-20 deg)
        # while keeping the same elbow sign so we test local basin convergence cleanly, and also test global guesses in sensitivity study!
        if t.q_ref is not None:
            q_true = np.array(t.q_ref, dtype=float)
            delta = np.array([0.32, -0.26, 0.25 if q_true[2] >= 0 else -0.25, -0.35], dtype=float)
            q0 = np.clip(q_true + delta, JOINT_LIMITS_LOWER + 0.05, JOINT_LIMITS_UPPER - 0.05)
        else:
            q0 = np.array([0.10, -0.35, 0.45, 0.00], dtype=float)

        # Solve using our primary self-implemented Damped Least Squares (DLS) with combined task mode
        res_dls = solve_ik_numerical(
            t, q0, method="dls", task_mode="weighted_pos_view_roll",
            damping_lambda=0.025, adaptive_damping=True, sigma_threshold=0.05,
            max_iterations=150, pos_tol_m=1e-6, roll_tol_rad=1e-5
        )
        # Also solve using 4D position+roll mode with DLS and PINV for comparison
        res_dls_4d = solve_ik_numerical(
            t, q0, method="dls", task_mode="4d_pos_roll",
            damping_lambda=0.020, adaptive_damping=True, sigma_threshold=0.04,
            max_iterations=150, pos_tol_m=1e-6, roll_tol_rad=1e-5
        )
        res_pinv_4d = solve_ik_numerical(
            t, q0, method="pinv", task_mode="4d_pos_roll",
            max_iterations=150, pos_tol_m=1e-6, roll_tol_rad=1e-5, max_step_rad=10.0
        )

        # Analytical 3-DOF + Roll IK cross-check (Task 2.4)
        ana = solve_ik_analytical_3dof_pos_and_roll(np.array(t.p_des), t.q4_roll_des, geom=GEOMETRY)
        if ana["reachable_within_limits"] and len(ana["valid_branches"]) > 0:
            ana_q_diff = float(min(
                np.linalg.norm(wrap_to_pi(res_dls["q_sol"] - b["q"]))
                for b in ana["valid_branches"]
            ))
        else:
            ana_q_diff = float("nan")

        if t.target_id in ("T01_V1", "T02_V2", "T04_V4", "T06_V6", "T21_NearSing_Ext_1deg", "T23_NearSing_Ext_0.4deg", "U01_Unreachable_Exterior"):
            convergence_histories[t.target_id] = {
                "dls_weighted": res_dls["history"],
                "dls_4d": res_dls_4d["history"],
                "pinv_4d": res_pinv_4d["history"],
            }

        ik_rows.append({
            "target_id": t.target_id,
            "category": t.category,
            "name": t.name,
            "p_des_m": f"[{t.p_des[0]:.3f}, {t.p_des[1]:.3f}, {t.p_des[2]:.3f}]",
            "u_view_des": f"[{t.u_view_des[0]:.3f}, {t.u_view_des[1]:.3f}, {t.u_view_des[2]:.3f}]",
            "q4_des_rad": float(t.q4_roll_des),
            "q_init_rad": f"[{q0[0]:.3f}, {q0[1]:.3f}, {q0[2]:.3f}, {q0[3]:.3f}]",
            "q_sol_rad": f"[{res_dls['q_sol'][0]:.4f}, {res_dls['q_sol'][1]:.4f}, {res_dls['q_sol'][2]:.4f}, {res_dls['q_sol'][3]:.4f}]",
            "q3_sol_deg": float(np.degrees(res_dls["q_sol"][2])),
            "dls_converged": bool(res_dls["converged"]),
            "dls_iterations": int(res_dls["iterations"]),
            "dls_time_ms": float(res_dls["solve_time_ms"]),
            "dls_pos_err_m": float(res_dls["pos_err_m"]),
            "dls_view_err_deg": float(res_dls["view_err_deg"]),
            "dls_roll_err_rad": float(res_dls["roll_err_rad"]),
            "sigma_min_final": float(res_dls["sigma_min_final"]),
            "cond_final": float(res_dls["cond_final"]),
            "dls_4d_iterations": int(res_dls_4d["iterations"]),
            "dls_4d_pos_err_m": float(res_dls_4d["pos_err_m"]),
            "dls_4d_view_err_deg": float(res_dls_4d["view_err_deg"]),
            "pinv_4d_converged": bool(res_pinv_4d["converged"]),
            "pinv_4d_iterations": int(res_pinv_4d["iterations"]),
            "pinv_4d_max_raw_step_rad": float(res_pinv_4d["max_raw_step_rad"]),
            "ana_cross_check_q_diff_rad": ana_q_diff,
            "status": res_dls["termination_status"],
            "failure_reason": res_dls["failure_reason"],
        })
    df_ik = pd.DataFrame(ik_rows)

    # -----------------------------------------------------------------------
    # 4. Task 2.6: Initial Guess Sensitivity Analysis (5 Initial Guesses x 8 Targets = 40 Runs)
    # -----------------------------------------------------------------------
    subset_ids = [
        "T01_V1", "T02_V2", "T04_V4", "T06_V6",
        "T10_Normal_LeftMid", "T19_NearSing_Ext_4deg",
        "T21_NearSing_Ext_1deg", "T23_NearSing_Ext_0.4deg",
    ]
    subset_targets = [t for t in targets if t.target_id in subset_ids]

    guess_Configs = [
        ("G1_Near_True_Branch",    "Dự đoán gần nghiệm đúng (+0.20 rad)"),
        ("G2_Moderate_Offset",     "Dự đoán lệch trung bình (+0.55 rad)"),
        ("G3_Home_Near_Singular",  "Khởi tạo gần duỗi thẳng q0 = [0, +0.1, -0.05, 0]"),
        ("G4_Opposite_Elbow_Sign", "Khởi tạo ngược nhánh khuỷu tay (q3_0 trái dấu)"),
        ("G5_Large_Far_Guess",     "Khởi tạo xa biên [-1.2, -0.9, -1.8, -1.0] rad"),
    ]

    sens_rows = []
    for t in subset_targets:
        q_ref = np.array(t.q_ref, dtype=float)
        guesses = [
            np.clip(q_ref + np.array([0.20, -0.18, 0.20 if q_ref[2] >= 0 else -0.20, -0.20]), JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER),
            np.clip(q_ref + np.array([0.55, -0.45, 0.50 if q_ref[2] >= 0 else -0.50, 0.60]), JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER),
            np.array([0.0, 0.10, -0.05, 0.0], dtype=float),
            np.array([q_ref[0], -q_ref[1] * 0.5, -np.sign(q_ref[2] if abs(q_ref[2]) > 1e-3 else 1.0) * 1.1, 0.0], dtype=float),
            np.array([-1.20, -0.90, -1.80, -1.00], dtype=float),
        ]
        for (gid, gdesc), q0_val in zip(guess_Configs, guesses):
            res_w = solve_ik_numerical(
                t, q0_val, method="dls", task_mode="weighted_pos_view_roll",
                damping_lambda=0.025, adaptive_damping=True, sigma_threshold=0.05,
                max_iterations=150, pos_tol_m=1e-6, roll_tol_rad=1e-5
            )
            res_4d = solve_ik_numerical(
                t, q0_val, method="dls", task_mode="4d_pos_roll",
                damping_lambda=0.020, adaptive_damping=True, sigma_threshold=0.04,
                max_iterations=150, pos_tol_m=1e-6, roll_tol_rad=1e-5
            )
            # Check which elbow branch was reached in 4D mode vs true reference
            branch_switched_4d = bool(np.sign(res_4d["q_sol"][2]) != np.sign(q_ref[2]) and abs(q_ref[2]) > 0.05)
            sens_rows.append({
                "target_id": t.target_id,
                "category": t.category,
                "guess_id": gid,
                "guess_desc": gdesc,
                "init_dist_rad": float(np.linalg.norm(q0_val - q_ref)),
                "dls_weighted_conv": bool(res_w["converged"]),
                "dls_weighted_iter": int(res_w["iterations"]),
                "dls_weighted_pos_err_m": float(res_w["pos_err_m"]),
                "dls_weighted_view_err_deg": float(res_w["view_err_deg"]),
                "dls_4d_conv": bool(res_4d["converged"]),
                "dls_4d_iter": int(res_4d["iterations"]),
                "dls_4d_pos_err_m": float(res_4d["pos_err_m"]),
                "dls_4d_view_err_deg": float(res_4d["view_err_deg"]),
                "branch_switched_in_4d": branch_switched_4d,
            })
    df_sens = pd.DataFrame(sens_rows)

    # -----------------------------------------------------------------------
    # 5. Singularity Proximity Sweep (Quantitative Answer to Topic 8 Question)
    # -----------------------------------------------------------------------
    sweep_angles_deg = [90.0, 60.0, 45.0, 30.0, 15.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.2, 0.05]
    sweep_rows = []
    for q3_deg in sweep_angles_deg:
        q_true = np.array([0.15, -0.20, np.radians(q3_deg), 0.15], dtype=float)
        fk = forward_kinematics(q_true, geom=GEOMETRY)
        sing = analyze_singularity_metrics(q_true, geom=GEOMETRY)
        t_sw = CameraTaskTarget(
            target_id=f"Sweep_{q3_deg:.2f}deg",
            name=f"Góc khuỷu q3 = {q3_deg:.2f}°",
            category="Near-Singular" if q3_deg <= 5.0 else "Normal",
            p_des=tuple(float(x) for x in fk["p"]),
            look_at_point=tuple(float(x) for x in (fk["p"] + 0.15 * fk["camera_view_dir"])),
            u_view_des=tuple(float(x) for x in fk["camera_view_dir"]),
            q4_roll_des=0.15,
            standoff_distance=0.15,
            q_ref=tuple(float(x) for x in q_true),
        )
        # Perturb initial guess by fixed task-space / joint-space offset
        q0_sw = q_true + np.array([0.22, -0.18, 0.22, -0.25], dtype=float)
        r_dls_4d = solve_ik_numerical(
            t_sw, q0_sw, method="dls", task_mode="4d_pos_roll",
            damping_lambda=0.020, adaptive_damping=True, sigma_threshold=0.04,
            max_iterations=150, pos_tol_m=1e-6, roll_tol_rad=1e-5
        )
        r_dls_wt = solve_ik_numerical(
            t_sw, q0_sw, method="dls", task_mode="weighted_pos_view_roll",
            damping_lambda=0.025, adaptive_damping=True, sigma_threshold=0.05,
            max_iterations=150, pos_tol_m=1e-6, roll_tol_rad=1e-5
        )
        r_pinv = solve_ik_numerical(
            t_sw, np.array([0.0, 0.0, 0.002, 0.0]), method="pinv", task_mode="4d_pos_roll",
            max_iterations=150, pos_tol_m=1e-6, roll_tol_rad=1e-5, max_step_rad=100.0
        )

        # Also measure camera position & viewing error caused by a small joint sensor/control noise ||delta_q|| = 0.005 rad
        # vs how much joint error is induced by a 1 mm Cartesian perturbation ||delta_p|| = 1e-3 m along radial direction!
        J_pos = sing["sv_pos"]
        radial_unit = fk["p"].copy()
        radial_unit[2] -= GEOMETRY.d1
        radial_unit /= np.linalg.norm(radial_unit)
        # Joint perturbation required for 1 mm radial motion: dq = J_pos^+ (0.001 * radial_unit)
        from src.jacobian import geometric_jacobian
        Jp_mat = geometric_jacobian(q_true, geom=GEOMETRY)["J_pos_3x3"]
        U_p, s_p, Vt_p = np.linalg.svd(Jp_mat)
        dq_for_1mm_radial = Vt_p.T @ ((U_p.T @ (1e-3 * radial_unit)) / np.maximum(s_p, 1e-12))
        dq_norm_for_1mm_rad = float(np.linalg.norm(dq_for_1mm_radial))
        # Resulting pointing angular deviation (deg) from that joint perturbation:
        fk_pert = forward_kinematics(
            np.array([q_true[0] + dq_for_1mm_radial[0], q_true[1] + dq_for_1mm_radial[1], q_true[2] + dq_for_1mm_radial[2], q_true[3]]),
            geom=GEOMETRY
        )
        induced_view_err_deg = float(np.degrees(np.arccos(np.clip(
            np.dot(fk["camera_view_dir"], fk_pert["camera_view_dir"]), -1.0, 1.0
        ))))

        sweep_rows.append({
            "q3_deg": float(q3_deg),
            "sin_q3": float(sing["sin_q3"]),
            "sigma_min_4d": float(sing["sigma_min_4d"]),
            "cond_4d": float(sing["cond_4d"]),
            "manip_4d": float(sing["manipulability_4d"]),
            "dq_for_1mm_radial_rad": dq_norm_for_1mm_rad,
            "dq_for_1mm_radial_deg": float(np.degrees(dq_norm_for_1mm_rad)),
            "induced_view_err_per_1mm_deg": induced_view_err_deg,
            "dls_4d_iter": int(r_dls_4d["iterations"]),
            "dls_4d_pos_err_m": float(r_dls_4d["pos_err_m"]),
            "dls_4d_view_err_deg": float(r_dls_4d["view_err_deg"]),
            "dls_wt_iter": int(r_dls_wt["iterations"]),
            "dls_wt_pos_err_m": float(r_dls_wt["pos_err_m"]),
            "dls_wt_view_err_deg": float(r_dls_wt["view_err_deg"]),
            "pinv_raw_iter": int(r_pinv["iterations"]),
            "pinv_raw_max_step_rad": float(r_pinv["max_raw_step_rad"]),
        })
    df_sweep = pd.DataFrame(sweep_rows)

    # Normal vs Near-Singular aggregate comparison table (Task 2.6 requirement)
    df_reach = df_ik[df_ik["category"].isin(["Normal", "Near-Singular"])]
    df_norm = df_reach[df_reach["category"] == "Normal"]
    df_nsing = df_reach[df_reach["category"] == "Near-Singular"]

    comparison_summary = {
        "fd_total_cases": int(len(df_fd)),
        "fd_all_passed": bool(df_fd["passed"].all()),
        "fd_max_Jgeom_err": float(df_fd["err_Jgeom_max"].max()),
        "fd_max_Jview_err": float(df_fd["err_Jview_max"].max()),
        "fd_max_J4d_err": float(df_fd["err_J4d_max"].max()),
        "ik_total_targets": int(len(df_ik)),
        "ik_reachable_targets": int(len(df_reach)),
        "ik_unreachable_targets": int((df_ik["category"] == "Unreachable").sum()),
        "ik_reachable_converged_count": int(df_reach["dls_converged"].sum()),
        "ik_unreachable_correctly_rejected": int((~df_ik[df_ik["category"] == "Unreachable"]["dls_converged"]).sum()),
        "normal_mean_sigma_min": float(df_norm["sigma_min_final"].mean()),
        "near_sing_mean_sigma_min": float(df_nsing["sigma_min_final"].mean()),
        "normal_mean_cond": float(df_norm["cond_final"].mean()),
        "near_sing_mean_cond": float(df_nsing["cond_final"].mean()),
        "normal_mean_dls_4d_iter": float(df_norm["dls_4d_iterations"].mean()),
        "near_sing_mean_dls_4d_iter": float(df_nsing["dls_4d_iterations"].mean()),
        "normal_mean_dls_wt_iter": float(df_norm["dls_iterations"].mean()),
        "near_sing_mean_dls_wt_iter": float(df_nsing["dls_iterations"].mean()),
        "normal_max_pos_err_m": float(df_norm["dls_pos_err_m"].max()),
        "near_sing_max_pos_err_m": float(df_nsing["dls_pos_err_m"].max()),
        "max_analytical_cross_check_diff_rad": float(df_reach["ana_cross_check_q_diff_rad"].max()),
    }

    return {
        "df_fd": df_fd,
        "df_sing": df_sing,
        "df_ik": df_ik,
        "df_sens": df_sens,
        "df_sweep": df_sweep,
        "convergence_histories": convergence_histories,
        "summary": comparison_summary,
    }
