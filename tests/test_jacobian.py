"""
Automated unit tests for `src/jacobian.py` (Section VI / WP2 - Tasks 2.1 & 2.5):
- Geometric vs Closed-Form Analytical Jacobian identity
- Central Finite-Difference verification of J_v, J_w, J_view, and J_4d across 31 poses
- SVD singularity metrics, rank deficiency at q3=0 and r=0, and manipulability properties.
"""

import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import src  # noqa: F401

import unittest
import numpy as np

from config.robot_params import (
    JOINT_LIMITS_LOWER,
    JOINT_LIMITS_UPPER,
    MANUAL_TEST_CONFIGS,
    PLANNED_VIEWPOINTS,
    RANDOM_SEED,
)
from src.jacobian import (
    analytical_jacobian_closed_form,
    analyze_singularity_metrics,
    geometric_jacobian,
    optical_axis_jacobian,
    task_jacobian_4d,
    verify_jacobian_finite_difference,
)


class TestJacobianAndSingularityWP2(unittest.TestCase):
    def test_geometric_matches_closed_form_analytical(self):
        """Task 2.1: Cross-product geometric Jacobian must match closed-form trigonometry to ~1e-15."""
        rng = np.random.default_rng(RANDOM_SEED)
        for _ in range(25):
            q = rng.uniform(JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER)
            g = geometric_jacobian(q)
            c = analytical_jacobian_closed_form(q)
            np.testing.assert_allclose(g["J_geom"], c["J_geom"], atol=1e-14)
            # Column 4 of linear velocity Jacobian J_v must be identically zero (pure camera roll)
            np.testing.assert_allclose(g["J_v"][:, 3], np.zeros(3), atol=1e-15)

    def test_finite_difference_verification_31_configs(self):
        """Task 2.1: Central finite-difference error must be < 1e-7 across manual, viewpoint, and random poses."""
        for cfg in MANUAL_TEST_CONFIGS:
            res = verify_jacobian_finite_difference(np.array(cfg["q"], dtype=float))
            self.assertTrue(res["passed"], f"FD check failed on {cfg['id']}: {res['err_Jgeom_max']}")
            self.assertLess(res["err_Jgeom_max"], 1e-7)
            self.assertLess(res["err_Jview_max"], 1e-7)
            self.assertLess(res["err_J4d_max"], 1e-7)

        for vp in PLANNED_VIEWPOINTS:
            res = verify_jacobian_finite_difference(np.array(vp.q_ref, dtype=float))
            self.assertTrue(res["passed"], f"FD check failed on {vp.view_id}: {res['err_Jgeom_max']}")

        rng = np.random.default_rng(RANDOM_SEED)
        for _ in range(20):
            q = rng.uniform(JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER)
            res = verify_jacobian_finite_difference(q)
            self.assertTrue(res["passed"])

    def test_optical_axis_jacobian_orthogonality(self):
        """Since u_view(q) is a unit vector, du_view/dq must be orthogonal to u_view: u_view^T J_view = 0."""
        rng = np.random.default_rng(99)
        for _ in range(20):
            q = rng.uniform(JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER)
            g = geometric_jacobian(q)
            u_view = g["fk"]["camera_view_dir"]
            J_view = optical_axis_jacobian(q)
            np.testing.assert_allclose(u_view @ J_view, np.zeros(4), atol=1e-14)
            # Roll joint q4 does not change the optical axis u_view
            np.testing.assert_allclose(J_view[:, 3], np.zeros(3), atol=1e-14)

    def test_singularity_detection_and_svd_rank(self):
        """Task 2.5 (T3): Verify normal, near-singular (V6), elbow singularity (M1), and double singularity (M3)."""
        # Normal pose V1: full rank 4, well-conditioned
        s_v1 = analyze_singularity_metrics(np.array(PLANNED_VIEWPOINTS[0].q_ref))
        self.assertEqual(s_v1["rank_4d"], 4)
        self.assertGreater(s_v1["sigma_min_4d"], 0.15)

        # Near-extended pose V6 (q3 = 0.06 rad ~ 3.44 deg): full rank 4, but small sigma_min (~0.0089)
        s_v6 = analyze_singularity_metrics(np.array(PLANNED_VIEWPOINTS[5].q_ref))
        self.assertEqual(s_v6["rank_4d"], 4)
        self.assertLess(s_v6["sigma_min_4d"], 0.015)
        self.assertGreater(s_v6["cond_4d"], 80.0)

        # Exact elbow extension singularity M1 (q3 = 0): rank drops to 3, det_pos_3x3 == 0
        s_m1 = analyze_singularity_metrics(np.array(MANUAL_TEST_CONFIGS[0]["q"]))
        self.assertEqual(s_m1["rank_4d"], 3)
        self.assertLess(s_m1["sigma_min_4d"], 1e-14)
        self.assertAlmostEqual(s_m1["det_pos_3x3"], 0.0, places=14)

        # Exact double singularity M3 (q2 = -pi/2, q3 = 0 -> arm vertical along Z0, r_horiz = 0 AND sin(q3) = 0):
        # Rank of J_4d drops to 2!
        s_m3 = analyze_singularity_metrics(np.array(MANUAL_TEST_CONFIGS[2]["q"]))
        self.assertEqual(s_m3["rank_4d"], 2)
        self.assertLess(s_m3["sigma_min_4d"], 1e-14)


if __name__ == "__main__":
    unittest.main()
