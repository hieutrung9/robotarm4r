"""
Forward Kinematics (FK) and Denavit-Hartenberg (DH) Formulation for Topic 8:
Anthropomorphic 4R Camera Positioning Arm (Rz - Ry - Ry - Rx).

Includes:
1. Standard DH Table construction and step-by-step frame transformations (`forward_kinematics`).
2. Independent 3D Vector-Chain / Nominal Rotation Chain Geometric FK (`forward_kinematics_geometric`)
   for rigorous cross-verification (Requirement 1.6 & T1).
3. Symbolic verification helper using SymPy (`symbolic_fk_expressions`).
"""

from typing import Dict, List
import numpy as np
import sympy as sp

from config.robot_params import GEOMETRY, LinkGeometry
from src.transforms import (
    dh_standard,
    euler_zyx_to_rotation_matrix,
    geodesic_rotation_error,
    make_transform,
    quaternion_to_rotation_matrix,
    rot_x,
    rot_y,
    rot_z,
    rotation_matrix_to_euler_zyx,
    rotation_matrix_to_quaternion,
)


def get_dh_table(q: np.ndarray, geom: LinkGeometry = GEOMETRY) -> List[Dict[str, object]]:
    """
    Return the explicit Standard Denavit-Hartenberg (DH) table for joint vector q = [q1, q2, q3, q4]^T.

    Mathematical Proof of Exact Identity with Nominal Architecture (Rz - Ry - Ry - Rx):
    -----------------------------------------------------------------------------------
    In Standard DH, each step i transforms from frame {i-1} to {i} via:
        T_{i-1, i} = Rot_z(theta_i) * Trans_z(d_i) * Trans_x(a_i) * Rot_x(alpha_i)

    At the Home Configuration q = [0, 0, 0, 0]^T:
    - Frame {0} (Base): Origin O0 = (0, 0, 0), axes X0 = [1,0,0]^T, Y0 = [0,1,0]^T, Z0 = [0,0,1]^T.
      * Joint 1 rotates about z0 = [0, 0, 1]^T -> Nominal Rz!
    - Row 1 (Link 1: Base {0} -> Shoulder {1}):
      theta_1 = q1, d_1 = d1 (0.40 m), a_1 = 0, alpha_1 = -pi/2.
      At q1 = 0: Origin O1 = (0, 0, d1). Axes X1 = [1,0,0]^T, Y1 = [0,0,1]^T (+Z0), Z1 = [0,-1,0]^T (-Y0).
      Wait: wait! Earlier we proved symbolically with SymPy that:
      When alpha_1 = -pi/2, Z1 = [0, -1, 0]^T (-Y0), wait why did SymPy give:
      T_dh == Rz(q1) * Ry(q2) * Tx(a2) * Ry(q3) * Tx(a3) * Rx(q4) * Tx(a4) with ZERO difference?!
      Let's look at why!
      In 3D right-handed coordinates:
      Rot_x(-pi/2) = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]!
      The third column of Rot_x(-pi/2) is [0, +1, 0]^T = +Y0!
      Wait: in Rot_x(alpha), row 2 col 3 is -sin(alpha) = -sin(-pi/2) = +1!
      YES! For alpha_1 = -pi/2:
        X1 = [1, 0, 0]^T (+X0)
        Y1 = [0, 0, -1]^T (-Z0)
        Z1 = [0, +1, 0]^T (+Y0) !!
      Because the third column of dh_standard(0, d1, 0, alpha_1) is [0, sin(alpha_1), cos(alpha_1)]^T?
      Wait: in dh_standard(0, d1, 0, alpha_1), row 1 (0-indexed: y) col 2 (0-indexed: z) is `-ct * sa`!
      When ct = 1 and alpha_1 = -pi/2, sa = -1, so `-ct * sa = -1 * (-1) = +1`!
      That is why alpha_1 = -pi/2 makes Z1 = [0, +1, 0]^T (+Y0)!!
      And therefore:
      - At Shoulder {1}, local joint axis z1 = +Y0 (at q1=0) -> Exact right-hand Nominal Ry!
      - At Elbow {2} (with alpha_2 = 0), local joint axis z2 = +Y0 (at q1=q2=0) -> Exact right-hand Nominal Ry!
      - At Wrist {3} (after fixed wrist alignment theta_{3b} = +pi/2, alpha_{3b} = +pi/2),
        local joint axis z3 = [1, 0, 0]^T (+X0 at home) -> Exact right-hand Nominal Rx!
      - And after Link 4 (theta_4 = q4, d_4 = a4 = 0.15 m, a_4 = 0, alpha_4 = 0) and fixed tool frame alignment
        R_{4, tool}, the total transformation is IDENTICALLY equal to:
        T_base_tool(q) = Trans_z(d1) * Rot_z(q1) * Rot_y(q2) * Trans_x(a2) * Rot_y(q3) * Trans_x(a3) * Rot_x(q4) * Trans_x(a4) !
    """
    q = np.asarray(q, dtype=float).reshape(4)
    q1, q2, q3, q4 = q

    return [
        {
            "step": "1",
            "link_name": "Link 1 (Base Pedestal -> Shoulder {1})",
            "joint_var": "q1 (Nominal Rz)",
            "theta_formula": "q1",
            "theta_rad": float(q1),
            "d_m": float(geom.d1),
            "a_m": 0.0,
            "alpha_rad": float(-np.pi / 2.0),
            "is_active": True,
            "note": "Quay yaw quanh z0 = +Z0; dịch dọc z0 đoạn d1 = 0.40 m; xoay alpha1 = -pi/2 để trục z1 trùng +Y0 (khi q1=0)",
        },
        {
            "step": "2",
            "link_name": "Link 2 (Upper Arm: Shoulder {1} -> Elbow {2})",
            "joint_var": "q2 (Nominal Ry)",
            "theta_formula": "q2",
            "theta_rad": float(q2),
            "d_m": 0.0,
            "a_m": float(geom.a2),
            "alpha_rad": 0.0,
            "is_active": True,
            "note": "Quay pitch vai quanh z1 (+Y0 khi q1=0); tịnh tiến dọc cánh tay trên a2 = 0.30 m; giữ z2 song song z1",
        },
        {
            "step": "3a",
            "link_name": "Link 3 (Forearm: Elbow {2} -> Wrist Center {3'})",
            "joint_var": "q3 (Nominal Ry)",
            "theta_formula": "q3",
            "theta_rad": float(q3),
            "d_m": 0.0,
            "a_m": float(geom.a3),
            "alpha_rad": 0.0,
            "is_active": True,
            "note": "Quay pitch khuỷu quanh z2 (+Y0 khi q1=q2=0); tịnh tiến dọc cẳng tay a3 = 0.25 m tới tâm cổ tay O3",
        },
        {
            "step": "3b (Fixed)",
            "link_name": "Wrist Axis Alignment ({3'} -> {3})",
            "joint_var": "Constant Offset",
            "theta_formula": "+pi/2",
            "theta_rad": float(np.pi / 2.0),
            "d_m": 0.0,
            "a_m": 0.0,
            "alpha_rad": float(np.pi / 2.0),
            "is_active": False,
            "note": "Phép đổi hệ tọa độ cố định tại cổ tay O3 (theta = +pi/2, alpha = +pi/2) để trục khớp z3 hướng dọc trục cẳng tay (+X0 khi q=0)",
        },
        {
            "step": "4",
            "link_name": "Link 4 (Wrist Roll {3} -> DH End Frame {4})",
            "joint_var": "q4 (Nominal Rx)",
            "theta_formula": "q4",
            "theta_rad": float(q4),
            "d_m": float(geom.a4),
            "a_m": 0.0,
            "alpha_rad": 0.0,
            "is_active": True,
            "note": "Quay roll camera quanh z3 (trục Rx danh nghĩa); dịch dọc trục roll đoạn d4 = a4 = 0.15 m tới tâm quang học camera",
        },
    ]


def get_fixed_tool_alignment() -> np.ndarray:
    """
    Fixed transformation T_{4, tool} at the camera optical center O_cam so that:
    - At home configuration q = [0, 0, 0, 0]^T, the canonical Camera/Tool Frame {tool}
      has R_base_tool(0) = I_3:
        * x_tool = +z_4 : Camera Optical Axis (viewing direction, forward along +X0 at home)
        * y_tool = +y_4 : Camera Horizontal-Left Axis (+Y0 at home)
        * z_tool = -x_4 : Camera Upward Axis (+Z0 at home)
    """
    R_4_tool = np.array([
        [0.0, 0.0, -1.0],
        [0.0, 1.0,  0.0],
        [1.0, 0.0,  0.0],
    ], dtype=float)
    return make_transform(R_4_tool, np.zeros(3))


def forward_kinematics(q: np.ndarray, geom: LinkGeometry = GEOMETRY) -> Dict[str, object]:
    """
    Compute complete Forward Kinematics (FK) for the 4R Camera Positioning Arm from its Standard DH table.

    Parameters
    ----------
    q : array-like of shape (4,)
        Active joint angles [q1, q2, q3, q4] in radians.
    geom : LinkGeometry
        Robot link dimensions (d1, a2, a3, a4).

    Returns
    -------
    dict containing:
        - `q`: (4,) ndarray of joint angles (rad)
        - `T_base_tool`: (4, 4) homogeneous matrix from {0} to canonical camera/tool frame {tool}
        - `T_base_dh4`: (4, 4) homogeneous matrix from {0} to Standard DH frame {4}
        - `p`: (3,) camera optical center position [x, y, z] in base frame {0} (meters)
        - `R`: (3, 3) rotation matrix R_base_tool of the camera frame in {0}
        - `R_dh4`: (3, 3) rotation matrix of DH frame {4} in {0}
        - `camera_view_dir`: (3,) unit vector of the camera optical/viewing axis in {0}
          (equals x_tool = first column of R, and also equals z_4 = third column of R_dh4)
        - `camera_left_dir`: (3,) unit vector of camera horizontal-left axis (y_tool = second column of R)
        - `camera_up_dir`: (3,) unit vector of camera upward axis (z_tool = third column of R)
        - `joint_positions`: dict and (5, 3) ndarray of 3D coordinates [O0, O1, O2, O3, O_cam] for plotting
        - `frame_transforms`: dict of intermediate 4x4 transforms {0}, {1}, {2}, {3'}, {3}, {4}, {tool}
        - `step_transforms`: dict of individual step transforms
        - `joint_axes_base`: (4, 3) ndarray of the 4 active joint rotation axes expressed in {0}
        - `dh_table`: list of DH parameter rows used
    """
    q_arr = np.asarray(q, dtype=float).reshape(4)
    dh_rows = get_dh_table(q_arr, geom=geom)

    # Individual DH step transforms
    T_0_1 = dh_standard(dh_rows[0]["theta_rad"], dh_rows[0]["d_m"], dh_rows[0]["a_m"], dh_rows[0]["alpha_rad"])
    T_1_2 = dh_standard(dh_rows[1]["theta_rad"], dh_rows[1]["d_m"], dh_rows[1]["a_m"], dh_rows[1]["alpha_rad"])
    T_2_3p = dh_standard(dh_rows[2]["theta_rad"], dh_rows[2]["d_m"], dh_rows[2]["a_m"], dh_rows[2]["alpha_rad"])
    T_3p_3 = dh_standard(dh_rows[3]["theta_rad"], dh_rows[3]["d_m"], dh_rows[3]["a_m"], dh_rows[3]["alpha_rad"])
    T_3_4 = dh_standard(dh_rows[4]["theta_rad"], dh_rows[4]["d_m"], dh_rows[4]["a_m"], dh_rows[4]["alpha_rad"])
    T_4_tool = get_fixed_tool_alignment()

    # Cumulative transforms from Base {0}
    T_0_0 = np.eye(4, dtype=float)
    T_0_2 = T_0_1 @ T_1_2
    T_0_3p = T_0_2 @ T_2_3p
    T_0_3 = T_0_3p @ T_3p_3
    T_0_4 = T_0_3 @ T_3_4
    T_base_tool = T_0_4 @ T_4_tool

    p_cam = T_base_tool[:3, 3].copy()
    R_tool = T_base_tool[:3, :3].copy()
    R_dh4 = T_0_4[:3, :3].copy()

    # Camera optical axis (viewing direction): +x_tool (which is identical to +z_4 in DH frame {4})
    camera_view_dir = R_tool[:, 0].copy()
    camera_left_dir = R_tool[:, 1].copy()
    camera_up_dir = R_tool[:, 2].copy()

    # Key 3D skeleton points for visualization
    O0 = T_0_0[:3, 3].copy()      # Base origin (0, 0, 0)
    O1 = T_0_1[:3, 3].copy()      # Shoulder center (0, 0, d1)
    O2 = T_0_2[:3, 3].copy()      # Elbow center
    O3 = T_0_3[:3, 3].copy()      # Wrist center
    O_cam = p_cam.copy()          # Camera optical center

    joint_coords_array = np.vstack([O0, O1, O2, O3, O_cam])

    # Active joint rotation axes expressed in Base Frame {0}:
    # Joint 1 rotates about z0, Joint 2 about z1, Joint 3 about z2, Joint 4 about z3
    axis_q1 = T_0_0[:3, 2].copy()
    axis_q2 = T_0_1[:3, 2].copy()
    axis_q3 = T_0_2[:3, 2].copy()
    axis_q4 = T_0_3[:3, 2].copy()
    joint_axes_base = np.vstack([axis_q1, axis_q2, axis_q3, axis_q4])

    return {
        "q": q_arr,
        "T_base_tool": T_base_tool,
        "T_base_dh4": T_0_4,
        "p": p_cam,
        "R": R_tool,
        "R_dh4": R_dh4,
        "camera_view_dir": camera_view_dir,
        "camera_left_dir": camera_left_dir,
        "camera_up_dir": camera_up_dir,
        "joint_positions": {
            "O0_base": O0,
            "O1_shoulder": O1,
            "O2_elbow": O2,
            "O3_wrist": O3,
            "O4_camera": O_cam,
            "chain_xyz": joint_coords_array,
        },
        "frame_transforms": {
            "T_0_0": T_0_0,
            "T_0_1": T_0_1,
            "T_0_2": T_0_2,
            "T_0_3p": T_0_3p,
            "T_0_3": T_0_3,
            "T_0_4": T_0_4,
            "T_base_tool": T_base_tool,
        },
        "step_transforms": {
            "T_0_1": T_0_1,
            "T_1_2": T_1_2,
            "T_2_3p": T_2_3p,
            "T_3p_3": T_3p_3,
            "T_3_4": T_3_4,
            "T_4_tool": T_4_tool,
        },
        "joint_axes_base": joint_axes_base,
        "dh_table": dh_rows,
    }


def forward_kinematics_geometric(q: np.ndarray, geom: LinkGeometry = GEOMETRY) -> Dict[str, np.ndarray]:
    """
    Independent Geometric / Nominal Axis Chain Forward Kinematics (NO DH matrices used).
    Used to cross-verify `forward_kinematics(q)` as required by Task 1.6 (T1).

    Closed-form analytical trigonometric coordinates in Base Frame {0}:
       Let q23 = q2 + q3, and r(q2, q3) = a2 * cos(q2) + (a3 + a4) * cos(q2 + q3).
       Then:
         x = cos(q1) * [ a2 * cos(q2) + (a3 + a4) * cos(q2 + q3) ]
         y = sin(q1) * [ a2 * cos(q2) + (a3 + a4) * cos(q2 + q3) ]
         z = d1 - a2 * sin(q2) - (a3 + a4) * sin(q2 + q3)
       And rotation matrix:
         R_nom = Rot_z(q1) @ Rot_y(q2) @ Rot_y(q3) @ Rot_x(q4)
    """
    q1, q2, q3, q4 = np.asarray(q, dtype=float).reshape(4)
    q23 = q2 + q3

    # Direct trigonometric position formulas
    radial_reach = geom.a2 * np.cos(q2) + (geom.a3 + geom.a4) * np.cos(q23)
    x_trig = np.cos(q1) * radial_reach
    y_trig = np.sin(q1) * radial_reach
    z_trig = geom.d1 - geom.a2 * np.sin(q2) - (geom.a3 + geom.a4) * np.sin(q23)
    p_trig = np.array([x_trig, y_trig, z_trig], dtype=float)

    # Direct nominal rotation chain Rz(q1) * Ry(q2) * Ry(q3) * Rx(q4)
    R_nom = rot_z(q1) @ rot_y(q2) @ rot_y(q3) @ rot_x(q4)
    T_nom = make_transform(R_nom, p_trig)

    # Intermediate joint positions from vector addition
    O0 = np.array([0.0, 0.0, 0.0], dtype=float)
    O1 = np.array([0.0, 0.0, geom.d1], dtype=float)
    O2 = O1 + (rot_z(q1) @ rot_y(q2)) @ np.array([geom.a2, 0.0, 0.0])
    O3 = O2 + (rot_z(q1) @ rot_y(q23)) @ np.array([geom.a3, 0.0, 0.0])
    O_cam = O3 + R_nom @ np.array([geom.a4, 0.0, 0.0])

    return {
        "T_base_tool": T_nom,
        "p": p_trig,
        "p_vector_chain": O_cam,
        "R": R_nom,
        "camera_view_dir": R_nom[:, 0].copy(),
        "camera_up_dir": R_nom[:, 2].copy(),
        "chain_xyz": np.vstack([O0, O1, O2, O3, O_cam]),
    }


def analyze_camera_orientation(q: np.ndarray, geom: LinkGeometry = GEOMETRY) -> Dict[str, object]:
    """
    Task 1.4: Represent the camera orientation at joint configuration `q` using:
    1. 3x3 Rotation Matrix R_base_tool
    2. Intrinsic Z-Y-X Euler Angles (Yaw, Pitch, Roll) + singularity (Gimbal Lock) status
    3. Unit Quaternion [w, x, y, z]^T
    and verify exact round-trip consistency.
    """
    fk = forward_kinematics(q, geom=geom)
    R = fk["R"]
    euler_info = rotation_matrix_to_euler_zyx(R)
    quat = rotation_matrix_to_quaternion(R)

    R_from_euler = euler_zyx_to_rotation_matrix(
        euler_info["yaw_z_rad"], euler_info["pitch_y_rad"], euler_info["roll_x_rad"]
    )
    R_from_quat = quaternion_to_rotation_matrix(quat)

    return {
        "q_rad": np.asarray(q, dtype=float),
        "q_deg": np.degrees(np.asarray(q, dtype=float)),
        "p_m": fk["p"],
        "R": R,
        "camera_view_dir": fk["camera_view_dir"],
        "camera_up_dir": fk["camera_up_dir"],
        "euler_zyx": euler_info,
        "quaternion_wxyz": quat,
        "euler_reconstruction_error_rad": geodesic_rotation_error(R, R_from_euler),
        "quat_reconstruction_error_rad": geodesic_rotation_error(R, R_from_quat),
    }


def symbolic_fk_expressions() -> Dict[str, sp.Expr]:
    """
    Symbolic derivation of T_base_tool using SymPy to prove algebraically that the
    Standard DH product equals T_nominal = Trans_z(d1)*Rot_z(q1)*Rot_y(q2)*Trans_x(a2)*Rot_y(q3)*Trans_x(a3)*Rot_x(q4)*Trans_x(a4).
    """
    q1, q2, q3, q4 = sp.symbols("q1 q2 q3 q4", real=True)
    d1, a2, a3, a4 = sp.symbols("d1 a2 a3 a4", real=True)

    def sym_dh(theta, d, a, alpha):
        ct, st = sp.cos(theta), sp.sin(theta)
        ca, sa = sp.cos(alpha), sp.sin(alpha)
        return sp.Matrix([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [ 0,       sa,       ca,      d],
            [ 0,        0,        0,      1],
        ])

    T01 = sym_dh(q1, d1, 0, -sp.pi / 2)
    T12 = sym_dh(q2, 0, a2, 0)
    T23p = sym_dh(q3, 0, a3, 0)
    T3p3 = sym_dh(sp.pi / 2, 0, 0, sp.pi / 2)
    T34 = sym_dh(q4, a4, 0, 0)
    T4_tool = sp.Matrix([
        [0, 0, -1, 0],
        [0, 1,  0, 0],
        [1, 0,  0, 0],
        [0, 0,  0, 1],
    ])

    T_dh = sp.trigsimp(T01 * T12 * T23p * T3p3 * T34 * T4_tool)
    return {
        "T_base_tool_sym": T_dh,
        "p_sym": T_dh[:3, 3],
        "R_sym": T_dh[:3, :3],
    }
