"""
Automated unit tests for `src/transforms.py` (SO(3), SE(3), DH, Euler ZYX, Quaternions, Gimbal Lock).
Compatible with both `unittest` and `pytest`.
"""

import unittest
import numpy as np

from src.transforms import (
    dh_modified,
    dh_standard,
    euler_zyx_to_rotation_matrix,
    geodesic_rotation_error,
    is_valid_homogeneous_transform,
    is_valid_rotation_matrix,
    make_transform,
    quaternion_to_rotation_matrix,
    rot_x,
    rot_y,
    rot_z,
    rotation_matrix_to_euler_zyx,
    rotation_matrix_to_quaternion,
)


class TestTransforms(unittest.TestCase):
    def test_elementary_rotations_so3(self):
        for angle in [-np.pi, -0.75, 0.0, 0.42, np.pi / 2.0, np.pi]:
            for fn in (rot_x, rot_y, rot_z):
                R = fn(angle)
                ok, info = is_valid_rotation_matrix(R, tol=1e-12)
                self.assertTrue(ok, f"Failed SO(3) check for {fn.__name__}({angle}): {info}")

    def test_dh_standard_and_modified_se3(self):
        T_std = dh_standard(theta=0.5, d=0.4, a=0.3, alpha=-np.pi / 2.0)
        ok_std, info_std = is_valid_homogeneous_transform(T_std, tol=1e-12)
        self.assertTrue(ok_std, f"Standard DH failed SE(3) check: {info_std}")

        T_mod = dh_modified(alpha_prev=-np.pi / 2.0, a_prev=0.3, d=0.4, theta=0.5)
        ok_mod, info_mod = is_valid_homogeneous_transform(T_mod, tol=1e-12)
        self.assertTrue(ok_mod, f"Modified DH failed SE(3) check: {info_mod}")

    def test_euler_zyx_roundtrip_non_singular(self):
        rng = np.random.default_rng(123)
        for _ in range(25):
            yaw = rng.uniform(-np.pi, np.pi)
            pitch = rng.uniform(-1.3, 1.3)  # away from +/- pi/2 gimbal lock
            roll = rng.uniform(-np.pi, np.pi)
            R = euler_zyx_to_rotation_matrix(yaw, pitch, roll)
            res = rotation_matrix_to_euler_zyx(R)
            self.assertFalse(res["gimbal_lock"])
            R_rec = euler_zyx_to_rotation_matrix(
                res["yaw_z_rad"], res["pitch_y_rad"], res["roll_x_rad"]
            )
            self.assertLess(geodesic_rotation_error(R, R_rec), 1e-12)

    def test_euler_zyx_gimbal_lock_detection(self):
        # At pitch = -pi/2 or +pi/2, cos(pitch) = 0 -> Gimbal lock
        for pitch_sing in [np.pi / 2.0, -np.pi / 2.0]:
            R_sing = euler_zyx_to_rotation_matrix(0.4, pitch_sing, -0.25)
            res = rotation_matrix_to_euler_zyx(R_sing)
            self.assertTrue(res["gimbal_lock"])
            R_rec = euler_zyx_to_rotation_matrix(
                res["yaw_z_rad"], res["pitch_y_rad"], res["roll_x_rad"]
            )
            self.assertLess(geodesic_rotation_error(R_sing, R_rec), 1e-12)

    def test_quaternion_roundtrip_all_orientations(self):
        rng = np.random.default_rng(456)
        for _ in range(30):
            angles = rng.uniform(-np.pi, np.pi, size=3)
            R = rot_z(angles[0]) @ rot_y(angles[1]) @ rot_x(angles[2])
            quat = rotation_matrix_to_quaternion(R)
            self.assertAlmostEqual(float(np.linalg.norm(quat)), 1.0, places=12)
            R_rec = quaternion_to_rotation_matrix(quat)
            self.assertLess(geodesic_rotation_error(R, R_rec), 1e-12)


if __name__ == "__main__":
    unittest.main()
