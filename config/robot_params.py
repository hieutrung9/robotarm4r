"""
Centralized configuration and geometric/kinematic/dynamic parameters for:
Topic 8 — Anthropomorphic 4R Camera Positioning Arm (Cánh tay định vị camera nhân hóa 4R)
Nominal Joint Sequence: Rz - Ry - Ry - Rx

All geometric dimensions follow the official Topic 8 specification table:
- L1: d1 = 0.40 m (Base height along Z0)
- L2: a2 = 0.30 m (Upper arm length)
- L3: a3 = 0.25 m (Forearm length)
- L4: a4 = 0.15 m (Camera/wrist offset along forearm-roll axis)
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class LinkGeometry:
    """Geometric dimensions of the 4R camera positioning robot (units: meters)."""
    d1: float = 0.40  # Base link vertical height (O0 to shoulder O1 along +z0)
    a2: float = 0.30  # Upper arm link length (shoulder O1 to elbow O2)
    a3: float = 0.25  # Forearm link length (elbow O2 to wrist O3)
    a4: float = 0.15  # Wrist-to-camera offset along roll axis (O3 to camera optical center O_cam)

    @property
    def max_reach_from_shoulder(self) -> float:
        """Maximum radial reach measured from the shoulder center O1 = (0, 0, d1)."""
        return self.a2 + self.a3 + self.a4  # 0.30 + 0.25 + 0.15 = 0.70 m


@dataclass(frozen=True)
class JointSpec:
    """Specification of each active revolute joint (units: radians, rad/s, rad/s^2, N*m)."""
    index: int
    name: str
    symbol: str
    nominal_axis: str
    role: str
    q_min: float
    q_max: float
    dq_max: float
    ddq_max: float
    tau_max: float


@dataclass(frozen=True)
class ObjectTargetSpec:
    """Specification of the 3D target object being inspected by the camera."""
    name: str = "Inspection Object (3D Target Artifact)"
    center_base: Tuple[float, float, float] = (0.50, 0.00, 0.35)  # [x, y, z] in {0} (meters)
    bounding_radius: float = 0.08  # Characteristic radius of object (m)
    bounding_box_dims: Tuple[float, float, float] = (0.12, 0.12, 0.12)  # (lx, ly, lz) in meters


@dataclass(frozen=True)
class CameraViewpoint:
    """Planned camera viewpoint around the target object."""
    view_id: str
    name: str
    description: str
    q_ref: Tuple[float, float, float, float]      # Reference joint configuration (rad)
    look_at_target: Tuple[float, float, float]  # 3D point on/in the object that optical ray intersects (m)
    standoff_distance: float                    # Distance along optical axis from camera to look_at_target (m)
    is_near_singular: bool = False


# Official Topic 8 Link Geometry
GEOMETRY = LinkGeometry()

# Joint Limits and Actuator Specifications (Model Parameters with explicit rationale)
JOINT_SPECS: Tuple[JointSpec, ...] = (
    JointSpec(
        index=1,
        name="Joint 1 (Base Yaw)",
        symbol="q1",
        nominal_axis="Rz",
        role="Quay đế phương vị (yaw) quanh trục thẳng đứng z0 (+Z0)",
        q_min=-np.pi,          # -180 deg
        q_max=np.pi,           # +180 deg
        dq_max=2.5,            # rad/s
        ddq_max=8.0,           # rad/s^2
        tau_max=25.0,          # N*m
    ),
    JointSpec(
        index=2,
        name="Joint 2 (Shoulder Pitch)",
        symbol="q2",
        nominal_axis="Ry",
        role="Nâng/hạ vai (pitch) quanh trục ngang z1 (-Y0 tại q1=0, chiều dương nâng lên)",
        q_min=-2.09439510239,  # -120 deg (-2*pi/3)
        q_max=2.09439510239,   # +120 deg (+2*pi/3)
        dq_max=2.5,
        ddq_max=8.0,
        tau_max=30.0,
    ),
    JointSpec(
        index=3,
        name="Joint 3 (Elbow Pitch)",
        symbol="q3",
        nominal_axis="Ry",
        role="Gập/duỗi khuỷu tay (pitch) quanh trục z2 (-Y0 tại q1=0, chiều dương nâng lên)",
        q_min=-2.61799387799,  # -150 deg (-5*pi/6)
        q_max=2.61799387799,   # +150 deg (+5*pi/6)
        dq_max=3.0,
        ddq_max=10.0,
        tau_max=18.0,
    ),
    JointSpec(
        index=4,
        name="Joint 4 (Camera/Wrist Roll)",
        symbol="q4",
        nominal_axis="Rx",
        role="Xoay lăn camera (roll) quanh trục dọc khâu cuối (trục quang học +X0 tại q=0)",
        q_min=-np.pi,          # -180 deg
        q_max=np.pi,           # +180 deg
        dq_max=4.0,
        ddq_max=15.0,
        tau_max=8.0,
    ),
)

JOINT_LIMITS_LOWER = np.array([j.q_min for j in JOINT_SPECS], dtype=float)
JOINT_LIMITS_UPPER = np.array([j.q_max for j in JOINT_SPECS], dtype=float)
JOINT_VEL_LIMITS = np.array([j.dq_max for j in JOINT_SPECS], dtype=float)
JOINT_ACC_LIMITS = np.array([j.ddq_max for j in JOINT_SPECS], dtype=float)
JOINT_TORQUE_LIMITS = np.array([j.tau_max for j in JOINT_SPECS], dtype=float)

# Target Object to Observe
TARGET_OBJECT = ObjectTargetSpec()

# Standard Seed for Reproducibility (Requirement 5.3)
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Five Manually Interpretable Test Configurations for FK Verification (Task 1.6)
# ---------------------------------------------------------------------------
MANUAL_TEST_CONFIGS: List[Dict] = [
    {
        "id": "M1_Home_Horizontal",
        "name": "Cấu hình chuẩn (Home / Fully Extended Horizontal)",
        "q": (0.0, 0.0, 0.0, 0.0),
        "expected_p": (0.70, 0.00, 0.40),
        "expected_view": (1.00, 0.00, 0.00),
        "description": (
            "Tất cả góc khớp bằng 0 rad. Cánh tay duỗi thẳng hoàn toàn dọc theo trục +X0 "
            "tại độ cao z = d1 = 0.40 m. Tâm camera nằm tại x = a2 + a3 + a4 = 0.70 m, y = 0, z = 0.40 m. "
            "Trục quang học (hướng nhìn camera) hướng dọc theo +X0 = [1, 0, 0]^T, ma trận quay R = I_3."
        ),
    },
    {
        "id": "M2_Yaw_90_Deg",
        "name": "Quay đế +90 độ (Base Yaw +pi/2)",
        "q": (np.pi / 2.0, 0.0, 0.0, 0.0),
        "expected_p": (0.00, 0.70, 0.40),
        "expected_view": (0.00, 1.00, 0.00),
        "description": (
            "Khớp 1 quay +90 độ quanh +Z0, các khớp còn lại bằng 0. "
            "Cánh tay duỗi thẳng hoàn toàn dọc theo trục +Y0: x = 0, y = 0.70 m, z = 0.40 m. "
            "Hướng nhìn camera dọc theo +Y0 = [0, 1, 0]^T."
        ),
    },
    {
        "id": "M3_Vertical_Up",
        "name": "Cánh tay vươn thẳng đứng lên trên (Shoulder Pitch q2 = +90 độ)",
        "q": (0.0, np.pi / 2.0, 0.0, 0.0),
        "expected_p": (0.00, 0.00, 1.10),
        "expected_view": (0.00, 0.00, 1.00),
        "description": (
            "Theo quy ước bàn tay phải quanh trục z1 = -Y0 (alpha1 = +90°), góc quay q2 = +pi/2 đưa khâu 2 từ trục +X0 "
            "lên thẳng đứng dọc trục +Z0. Khi q3 = 0, toàn bộ tay vươn thẳng đứng lên trời: "
            "x = 0, y = 0, z = d1 + a2 + a3 + a4 = 0.40 + 0.70 = 1.10 m. "
            "Hướng nhìn camera dọc theo +Z0 = [0, 0, 1]^T (đây cũng là tư thế Gimbal Lock của góc Euler ZYX!)."
        ),
    },
    {
        "id": "M4_L_Shape_Elbow_Up",
        "name": "Tư thế gấp vuông góc chữ L hướng lên (q2 = 0, q3 = +90 độ)",
        "q": (0.0, 0.0, np.pi / 2.0, 0.0),
        "expected_p": (0.30, 0.00, 0.80),
        "expected_view": (0.00, 0.00, 1.00),
        "description": (
            "Khâu 2 nằm ngang dọc +X0 (dài a2 = 0.30 m). Khớp khuỷu q3 = +pi/2 gập khâu 3 và camera "
            "hướng thẳng đứng lên dọc +Z0 (dài a3 + a4 = 0.40 m). "
            "Tâm camera tại x = a2 = 0.30 m, y = 0, z = d1 + a3 + a4 = 0.80 m. "
            "Hướng nhìn camera dọc theo +Z0 = [0, 0, 1]^T."
        ),
    },
    {
        "id": "M5_Camera_Pure_Roll",
        "name": "Kiểm tra xoay thuần túy khớp Roll của Camera (q4 = +90 độ)",
        "q": (0.0, 0.0, 0.0, np.pi / 2.0),
        "expected_p": (0.70, 0.00, 0.40),
        "expected_view": (1.00, 0.00, 0.00),
        "description": (
            "Từ cấu hình chuẩn, xoay khớp 4 một góc +90 độ quanh trục dọc của camera (+X0). "
            "Vị trí tâm camera hoàn toàn không đổi (x = 0.70 m, y = 0, z = 0.40 m) và trục quang học "
            "vẫn là [1, 0, 0]^T, nhưng khung ảnh camera (trục ngang/dọc cảm biến) xoay 90 độ quanh +X0."
        ),
    },
]

# ---------------------------------------------------------------------------
# Six Planned Camera Viewpoints Around the 3D Target Object (Task 1.5 & Topic 8 Req 1-2)
# Target Object Center: P_obj = (0.50, 0.00, 0.35) m
# All 6 configurations place the camera around the object with the optical axis pointing
# directly into the object region, including V6 which is a near-extended (near-singular) configuration.
# ---------------------------------------------------------------------------
PLANNED_VIEWPOINTS: Tuple[CameraViewpoint, ...] = (
    CameraViewpoint(
        view_id="V1",
        name="Góc nhìn 1: Nhìn từ trên cao chính diện (Top-Down Central View)",
        description="Camera đặt phía trên vật thể trong mặt phẳng XZ (q1 = 0), nhìn nghiêng xuống đỉnh vật thể.",
        q_ref=(0.0, 1.4495, -2.0560, 0.0),
        look_at_target=(0.48, 0.00, 0.39),
        standoff_distance=0.14,
        is_near_singular=False,
    ),
    CameraViewpoint(
        view_id="V2",
        name="Góc nhìn 2: Nhìn chéo bên trái phía trên (Left-Side Oblique View)",
        description="Đế quay sang trái (q1 = +0.1194 rad ~ +6.84 độ), quan sát sườn trái (+Y) của vật thể kèm roll +0.25 rad.",
        q_ref=(0.1194, 1.3356, -1.9739, 0.25),
        look_at_target=(0.50, 0.06, 0.37),
        standoff_distance=0.14,
        is_near_singular=False,
    ),
    CameraViewpoint(
        view_id="V3",
        name="Góc nhìn 3: Nhìn chéo bên phải phía trên (Right-Side Oblique View)",
        description="Đế quay sang phải (q1 = -0.1194 rad ~ -6.84 độ), quan sát sườn phải (-Y) của vật thể kèm roll -0.25 rad.",
        q_ref=(-0.1194, 1.3356, -1.9739, -0.25),
        look_at_target=(0.50, -0.06, 0.37),
        standoff_distance=0.14,
        is_near_singular=False,
    ),
    CameraViewpoint(
        view_id="V4",
        name="Góc nhìn 4: Nhìn góc thấp hướng lên (Low-Angle Upward View - Elbow Down)",
        description="Vai hạ thấp, khuỷu gập ngược lên (q3 = +2.0009 rad) để nhìn mặt dưới/trước vật thể từ góc thấp hướng lên.",
        q_ref=(0.0, -1.5813, 2.0009, 0.0),
        look_at_target=(0.49, 0.00, 0.32),
        standoff_distance=0.14,
        is_near_singular=False,
    ),
    CameraViewpoint(
        view_id="V5",
        name="Góc nhìn 5: Nhìn góc rộng bên trái kèm xoay Roll 45 độ (Wide Left + Rolled Sensor)",
        description="Góc phương vị rộng hơn (q1 = +0.1853 rad ~ +10.62 độ) kết hợp xoay cảm biến q4 = pi/4 (45 độ).",
        q_ref=(0.1853, 1.3951, -2.0508, np.pi / 4.0),
        look_at_target=(0.48, 0.09, 0.36),
        standoff_distance=0.15,
        is_near_singular=False,
    ),
    CameraViewpoint(
        view_id="V6",
        name="Góc nhìn 6: Tư thế cánh tay gần duỗi thẳng (Near-Extended / Near-Singular View)",
        description="Khớp khuỷu gần bằng 0 (q3 = -0.06 rad ~ -3.44 độ), cánh tay vươn gần tối đa tới biên không gian làm việc.",
        q_ref=(0.0, -0.0600, -0.0600, 0.0),
        look_at_target=(0.75, 0.00, 0.327),
        standoff_distance=0.055,
        is_near_singular=True,
    ),
)
