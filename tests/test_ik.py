"""
Automated unit tests for `src/ik.py` and WP2 evaluation suite (Section VI / WP2 - Tasks 2.2, 2.3, 2.4, 2.6 & T2):
- Analytical 3-DOF + Roll IK solver verification across all branches
- Numerical IK (Damped Least Squares & Pseudoinverse) convergence on 24 reachable targets
- Active detection of 2 unreachable targets (outside workspace limits) without false failure
- Cross-verification between Numerical IK and Analytical IK.
"""

import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import src  # noqa: F401

import unittest
import numpy as np

from config.robot_params import JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER, PLANNED_VIEWPOINTS
from src.ik import (
    generate_wp2_ik_target_suite,
    solve_ik_analytical_3dof_pos_and_roll,
    solve_ik_numerical,
    wrap_to_pi,
)
from src.kinematics import forward_kinematics


class TestInverseKinematicsWP2(unittest.TestCase):
    def test_analytical_ik_subproblem_exact_reconstruction(self):
        """Task 2.4: Analytical 3-DOF + Roll IK must reconstruct exact camera position p_des and roll q4_des."""
        for vp in PLANNED_VIEWPOINTS:
            q_ref = np.array(vp.q_ref, dtype=float)
            fk = forward_kinematics(q_ref)
            ana = solve_ik_analytical_3dof_pos_and_roll(fk["p"], q_ref[3])
            self.assertTrue(ana["geometrically_reachable"])
            self.assertTrue(ana["reachable_within_limits"])
            self.assertGreaterEqual(len(ana["valid_branches"]), 1)

            for b in ana["valid_branches"]:
                self.assertLess(b["pos_err_m"], 1e-12)
                self.assertTrue(b["within_joint_limits"])

    def test_numerical_ik_24_reachable_targets_converge(self):
        """Task 2.3 & 2.6 (T2): Self-implemented DLS IK must converge on all 24 reachable targets."""
        targets = generate_wp2_ik_target_suite()
        reachable = [t for t in targets if t.category in ("Normal", "Near-Singular")]
        self.assertGreaterEqual(len(reachable), 20)
        self.assertEqual(len(reachable), 24)

        for t in reachable:
            q_true = np.array(t.q_ref, dtype=float)
            delta = np.array([0.32, -0.26, 0.25 if q_true[2] >= 0 else -0.25, -0.35], dtype=float)
            q0 = np.clip(q_true + delta, JOINT_LIMITS_LOWER + 0.05, JOINT_LIMITS_UPPER - 0.05)

            res = solve_ik_numerical(
                t, q0, method="dls", task_mode="weighted_pos_view_roll",
                damping_lambda=0.025, adaptive_damping=True, sigma_threshold=0.05,
                max_iterations=150, pos_tol_m=1e-6, roll_tol_rad=1e-5
            )
            self.assertTrue(res["converged"], f"IK failed to converge on reachable target {t.target_id}: {res['failure_reason']}")
            self.assertLess(res["pos_err_m"], 1e-5)
            self.assertLess(res["roll_err_rad"], 1e-4)
            # Check joint limits
            self.assertTrue(np.all(res["q_sol"] >= JOINT_LIMITS_LOWER - 1e-9))
            self.assertTrue(np.all(res["q_sol"] <= JOINT_LIMITS_UPPER + 1e-9))

            # Cross-check against analytical IK branches
            ana = solve_ik_analytical_3dof_pos_and_roll(np.array(t.p_des), t.q4_roll_des)
            min_branch_diff = min(np.linalg.norm(wrap_to_pi(res["q_sol"] - b["q"])) for b in ana["valid_branches"])
            self.assertLess(min_branch_diff, 1e-4, f"Numerical vs Analytical IK mismatch on {t.target_id}")

    def test_unreachable_targets_detected_gracefully(self):
        """Task 2.3 & Section J: Unreachable targets must be actively reported as non-convergent with clear reason."""
        targets = generate_wp2_ik_target_suite()
        unreachable = [t for t in targets if t.category == "Unreachable"]
        self.assertEqual(len(unreachable), 2)

        for t in unreachable:
            q0 = np.array([0.10, -0.35, 0.45, 0.00], dtype=float)
            res = solve_ik_numerical(t, q0, method="dls", task_mode="4d_pos_roll", max_iterations=100)
            self.assertFalse(res["converged"])
            self.assertGreater(res["pos_err_m"], 0.05)
            self.assertIn("ngoài không gian làm việc", res["failure_reason"])


if __name__ == "__main__":
    unittest.main()
