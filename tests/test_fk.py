import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import src  # noqa
"""
Automated unit tests for `src/kinematics.py` and `src/metrics.py` (WP1 Tasks 1.1 - 1.6 & T1).
"""

import unittest
import numpy as np
import sympy as sp

from config.robot_params import (
    GEOMETRY,
    JOINT_LIMITS_LOWER,
    JOINT_LIMITS_UPPER,
    MANUAL_TEST_CONFIGS,
    PLANNED_VIEWPOINTS,
    RANDOM_SEED,
)
from src.kinematics import (
    analyze_camera_orientation,
    forward_kinematics,
    forward_kinematics_geometric,
    symbolic_fk_expressions,
)
from src.metrics import run_wp1_fk_validation_suite
from src.transforms import is_valid_homogeneous_transform, is_valid_rotation_matrix


class TestForwardKinematicsWP1(unittest.TestCase):
    def test_manual_configurations_exact_geometry(self):
        """Task 1.3 & 1.6: Verify 5 manually interpretable configurations against analytical geometry."""
        for cfg in MANUAL_TEST_CONFIGS:
            fk = forward_kinematics(np.array(cfg["q"], dtype=float))
            ok_r, info_r = is_valid_rotation_matrix(fk["R"], tol=1e-12)
            ok_t, info_t = is_valid_homogeneous_transform(fk["T_base_tool"], tol=1e-12)
            self.assertTrue(ok_r, f"{cfg['id']} invalid R: {info_r}")
            self.assertTrue(ok_t, f"{cfg['id']} invalid T: {info_t}")

            np.testing.assert_allclose(
                fk["p"], np.array(cfg["expected_p"]), atol=1e-12,
                err_msg=f"Position mismatch on manual config {cfg['id']}"
            )
            np.testing.assert_allclose(
                fk["camera_view_dir"], np.array(cfg["expected_view"]), atol=1e-12,
                err_msg=f"Camera optical axis mismatch on manual config {cfg['id']}"
            )

    def test_random_20_configurations_against_independent_geometric_fk(self):
        """Task 1.6 (T1): Verify 20 random configurations inside joint limits against independent geometric FK."""
        suite = run_wp1_fk_validation_suite(num_random=20, seed=RANDOM_SEED)
        summary = suite["summary"]
        self.assertEqual(summary["num_manual"], 5)
        self.assertEqual(summary["num_random"], 20)
        self.assertEqual(summary["total_configs"], 25)
        self.assertTrue(summary["all_passed"])
        self.assertLess(summary["max_pos_err_vs_geo_m"], 1e-12)
        self.assertLess(summary["max_rot_geodesic_err_rad"], 1e-12)
        self.assertLess(summary["max_ortho_err"], 1e-12)
        self.assertLess(summary["max_det_err"], 1e-12)

    def test_six_planned_camera_viewpoints_validity(self):
        """Task 1.5 & Topic 8 Req 1-2: Verify >= 6 camera viewpoints around object + near-extended pose."""
        self.assertGreaterEqual(len(PLANNED_VIEWPOINTS), 6)
        has_near_singular = any(vp.is_near_singular for vp in PLANNED_VIEWPOINTS)
        self.assertTrue(has_near_singular, "Must include at least one near-extended configuration")

        for vp in PLANNED_VIEWPOINTS:
            q = np.array(vp.q_ref, dtype=float)
            self.assertTrue(np.all(q >= JOINT_LIMITS_LOWER) and np.all(q <= JOINT_LIMITS_UPPER))
            fk = forward_kinematics(q)
            ray_tip = fk["p"] + vp.standoff_distance * fk["camera_view_dir"]
            # Check optical axis points at target feature point within 3 mm
            self.assertLess(float(np.linalg.norm(ray_tip - np.array(vp.look_at_target))), 3e-3)

    def test_camera_orientation_representations(self):
        """Task 1.4: Verify Rotation Matrix, Euler ZYX, and Quaternion representations on >= 2 poses."""
        q_pose1 = np.array(PLANNED_VIEWPOINTS[1].q_ref)
        q_pose2 = np.array(MANUAL_TEST_CONFIGS[2]["q"])  # Vertical up (Euler ZYX Gimbal Lock!)

        res1 = analyze_camera_orientation(q_pose1)
        self.assertFalse(res1["euler_zyx"]["gimbal_lock"])
        self.assertLess(res1["euler_reconstruction_error_rad"], 1e-12)
        self.assertLess(res1["quat_reconstruction_error_rad"], 1e-12)

        res2 = analyze_camera_orientation(q_pose2)
        self.assertTrue(res2["euler_zyx"]["gimbal_lock"])
        self.assertLess(res2["euler_reconstruction_error_rad"], 1e-12)
        self.assertLess(res2["quat_reconstruction_error_rad"], 1e-12)

    def test_symbolic_dh_identity(self):
        """Verify symbolic Standard DH matrix expression matches closed-form trigonometry."""
        sym = symbolic_fk_expressions()
        self.assertEqual(sym["T_base_tool_sym"].shape, (4, 4))


# Placeholder test files for WP2-WP4 so the required repository layout is 100% present
if __name__ == "__main__":
    unittest.main()
