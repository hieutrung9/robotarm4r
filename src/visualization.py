"""
3D Visualization and Figure Generation for Topic 8 — Anthropomorphic 4R Camera Positioning Arm (WP1).

Generates publication-grade, high-resolution (300 DPI) technical figures:
1. `wp1_fig1_robot_3d_model_frames.png`:
   3D Robot Geometric Model with labeled base pedestal, links L1..L4, 4 revolute joint axes
   (Rz, Ry, Ry, Rx), local coordinate frames {0}..{4} & {tool}, camera frustum, optical axis,
   and 3D target object.
2. `wp1_fig2_six_camera_viewpoints_3d.png`:
   3D visualization of all 6 planned camera viewpoints (V1..V6, including near-extended V6)
   surrounding the target object, showing camera positions, optical viewing rays, and multi-view
   arm postures.
3. `wp1_fig3_fk_verification_summary.png`:
   5 manually interpretable poses (M1..M5) in 3D + quantitative error distribution across the
   25 FK verification configurations (5 manual + 20 random).
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from config.robot_params import (
    GEOMETRY,
    MANUAL_TEST_CONFIGS,
    PLANNED_VIEWPOINTS,
    TARGET_OBJECT,
)
from src.kinematics import forward_kinematics


PALETTE = {
    "base": "#2D3748",
    "link1": "#4A5568",
    "link2": "#1D4ED8",
    "link3": "#0D9488",
    "link4": "#D97706",
    "joint": "#1E293B",
    "camera": "#DC2626",
    "ray": "#E11D48",
    "object": "#7C3AED",
    "axis_x": "#DC2626",
    "axis_y": "#16A34A",
    "axis_z": "#2563EB",
}


def _draw_coordinate_frame(
    ax,
    T: np.ndarray,
    label: str,
    axis_length: float = 0.065,
    linewidth: float = 1.8,
    text_offset: np.ndarray = None,
    show_axis_letters: bool = True,
):
    """Draw a 3D right-handed triad (X: red, Y: green, Z: blue) for homogeneous matrix T."""
    origin = T[:3, 3]
    R = T[:3, :3]
    colors = [PALETTE["axis_x"], PALETTE["axis_y"], PALETTE["axis_z"]]
    axis_names = ["x", "y", "z"]

    for idx in range(3):
        vec = R[:, idx] * axis_length
        ax.quiver(
            origin[0], origin[1], origin[2],
            vec[0], vec[1], vec[2],
            color=colors[idx],
            linewidth=linewidth,
            arrow_length_ratio=0.25,
        )
        if show_axis_letters:
            tip = origin + vec * 1.15
            ax.text(
                tip[0], tip[1], tip[2],
                f"{axis_names[idx]}_{label}",
                color=colors[idx],
                fontsize=7.0,
                fontweight="bold",
            )

    if text_offset is None:
        text_offset = np.array([0.0, 0.0, 0.03])
    lbl_pos = origin + text_offset
    ax.text(
        lbl_pos[0], lbl_pos[1], lbl_pos[2],
        f"{{{label}}}",
        color="#0F172A",
        fontsize=8.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#94A3B8", alpha=0.92),
    )


def _draw_camera_frustum(ax, p_cam: np.ndarray, R_tool: np.ndarray, scale: float = 0.055, color: str = "#DC2626"):
    """Draw a 3D pyramid frustum representing the camera sensor and field of view along +x_tool."""
    x_opt = R_tool[:, 0]
    y_left = R_tool[:, 1]
    z_up = R_tool[:, 2]

    w = scale * 0.55
    h = scale * 0.40
    center_front = p_cam + x_opt * scale

    c1 = center_front + y_left * w + z_up * h
    c2 = center_front - y_left * w + z_up * h
    c3 = center_front - y_left * w - z_up * h
    c4 = center_front + y_left * w - z_up * h

    faces = [
        [p_cam, c1, c2],
        [p_cam, c2, c3],
        [p_cam, c3, c4],
        [p_cam, c4, c1],
        [c1, c2, c3, c4],
    ]
    poly = Poly3DCollection(faces, facecolors=color, edgecolors="#7F1D1D", linewidths=0.9, alpha=0.35)
    ax.add_collection3d(poly)


def _draw_target_object(ax, center: np.ndarray, dims: tuple = (0.12, 0.12, 0.12)):
    """Draw the 3D target object box and a central marker."""
    lx, ly, lz = dims
    cx, cy, cz = center
    x0, x1 = cx - lx / 2, cx + lx / 2
    y0, y1 = cy - ly / 2, cy + ly / 2
    z0, z1 = cz - lz / 2, cz + lz / 2

    v = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ])
    faces = [
        [v[0], v[1], v[2], v[3]],
        [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]],
        [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]],
        [v[4], v[7], v[3], v[0]],
    ]
    cube = Poly3DCollection(faces, facecolors="#8B5CF6", edgecolors="#4C1D95", linewidths=1.0, alpha=0.32)
    ax.add_collection3d(cube)
    ax.scatter([cx], [cy], [cz], color="#5B21B6", s=55, marker="D", label="Tâm vật thể quan sát (0.50, 0, 0.35) m")


def _draw_robot_chain(
    ax,
    fk_res: dict,
    alpha: float = 1.0,
    linewidth_scale: float = 1.0,
    show_labels: bool = True,
    custom_color: str = None,
):
    """Draw links L1..L4, joints O0..O3, and camera optical center O4."""
    pts = fk_res["joint_positions"]["chain_xyz"]
    O0, O1, O2, O3, O4 = pts

    theta = np.linspace(0, 2 * np.pi, 36)
    r_base = 0.08
    ax.plot(r_base * np.cos(theta), r_base * np.sin(theta), np.zeros_like(theta), color=PALETTE["base"], lw=2.0, alpha=alpha)

    colors = [PALETTE["link1"], PALETTE["link2"], PALETTE["link3"], PALETTE["link4"]]
    widths = [6.0, 5.2, 4.4, 3.6]
    names = ["L1: Đế d1 = 0.40 m", "L2: Cánh tay a2 = 0.30 m", "L3: Cẳng tay a3 = 0.25 m", "L4: Cụm Camera a4 = 0.15 m"]

    for i in range(4):
        c = custom_color if custom_color is not None else colors[i]
        ax.plot(
            [pts[i, 0], pts[i + 1, 0]],
            [pts[i, 1], pts[i + 1, 1]],
            [pts[i, 2], pts[i + 1, 2]],
            color=c,
            linewidth=widths[i] * linewidth_scale,
            alpha=alpha,
            solid_capstyle="round",
            label=names[i] if show_labels else None,
        )

    ax.scatter(
        pts[:4, 0], pts[:4, 1], pts[:4, 2],
        color=PALETTE["joint"], s=55 * linewidth_scale, alpha=alpha, zorder=5,
        label="Bốn khớp quay chủ động (q1..q4)" if show_labels else None,
    )
    ax.scatter(
        [O4[0]], [O4[1]], [O4[2]],
        color=PALETTE["camera"], s=65 * linewidth_scale, marker="o", alpha=alpha, zorder=6,
        label="Tâm quang học Camera (O_cam)" if show_labels else None,
    )


def plot_wp1_robot_model_and_frames(output_path: Path) -> Path:
    """
    Generate Figure 1: Detailed 3D Robot Model & Coordinate Frames ({0}, {1}, {2}, {3}, {tool})
    comparing Home Configuration and Active Inspection Configuration V2.
    """
    fig = plt.figure(figsize=(15.5, 7.4), dpi=300)
    fig.suptitle(
        "MÔ HÌNH HÌNH HỌC 3D & HỆ TỌA ĐỘ DH CỦA ROBOT ĐỊNH VỊ CAMERA 4R (KIẾN TRÚC Rz – Ry – Ry – Rx)",
        fontsize=12.5, fontweight="bold", y=0.97, color="#0F172A"
    )

    ax1 = fig.add_subplot(121, projection="3d")
    q_home = np.array([0.0, 0.0, 0.0, 0.0])
    fk_home = forward_kinematics(q_home)
    _draw_robot_chain(ax1, fk_home, show_labels=True)
    _draw_camera_frustum(ax1, fk_home["p"], fk_home["R"], scale=0.07)

    ft = fk_home["frame_transforms"]
    _draw_coordinate_frame(ax1, ft["T_0_0"], "0", axis_length=0.075, text_offset=np.array([-0.08, -0.06, 0.02]))
    _draw_coordinate_frame(ax1, ft["T_0_1"], "1", axis_length=0.075, text_offset=np.array([-0.07, -0.04, 0.055]))
    _draw_coordinate_frame(ax1, ft["T_0_2"], "2", axis_length=0.075, text_offset=np.array([-0.05, -0.06, 0.055]))
    _draw_coordinate_frame(ax1, ft["T_0_3"], "3", axis_length=0.075, text_offset=np.array([0.04, 0.05, -0.065]))
    _draw_coordinate_frame(ax1, ft["T_base_tool"], "tool", axis_length=0.08, text_offset=np.array([0.01, 0.05, 0.065]))

    p_home = fk_home["p"]
    v_home = fk_home["camera_view_dir"]
    ax1.quiver(
        p_home[0], p_home[1], p_home[2],
        v_home[0] * 0.14, v_home[1] * 0.14, v_home[2] * 0.14,
        color=PALETTE["ray"], linewidth=2.0, linestyle="--", arrow_length_ratio=0.2,
        label="Trục quang học camera (+x_tool)"
    )

    ax1.set_title(
        "(a) Cấu hình chuẩn (Home: q = [0, 0, 0, 0] rad) — Hệ tọa độ DH {0}..{3} & {tool}",
        fontsize=10.2, fontweight="bold", pad=10
    )
    ax1.set_xlim(-0.15, 0.88)
    ax1.set_ylim(-0.35, 0.35)
    ax1.set_zlim(0.0, 0.65)
    ax1.set_xlabel("X0 (m)", fontweight="bold")
    ax1.set_ylabel("Y0 (m)", fontweight="bold")
    ax1.set_zlabel("Z0 (m)", fontweight="bold")
    ax1.view_init(elev=22, azim=-52)
    ax1.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    ax2 = fig.add_subplot(122, projection="3d")
    vp2 = PLANNED_VIEWPOINTS[1]
    fk_v2 = forward_kinematics(np.array(vp2.q_ref))
    _draw_robot_chain(ax2, fk_v2, show_labels=False)
    _draw_camera_frustum(ax2, fk_v2["p"], fk_v2["R"], scale=0.065)
    _draw_target_object(ax2, np.array(TARGET_OBJECT.center_base), TARGET_OBJECT.bounding_box_dims)

    ft2 = fk_v2["frame_transforms"]
    _draw_coordinate_frame(ax2, ft2["T_0_0"], "0: Đế", axis_length=0.07, text_offset=np.array([-0.09, -0.09, 0.02]), show_axis_letters=False)
    _draw_coordinate_frame(ax2, ft2["T_0_1"], "1: Vai (Rz,Ry)", axis_length=0.065, text_offset=np.array([-0.14, -0.10, 0.01]), show_axis_letters=False)
    _draw_coordinate_frame(ax2, ft2["T_0_2"], "2: Khuỷu (Ry)", axis_length=0.065, text_offset=np.array([-0.02, 0.05, 0.055]), show_axis_letters=False)
    _draw_coordinate_frame(ax2, ft2["T_0_3"], "3: Cổ tay (Rx)", axis_length=0.065, text_offset=np.array([-0.09, -0.08, -0.045]), show_axis_letters=False)
    _draw_coordinate_frame(ax2, ft2["T_base_tool"], "cam", axis_length=0.075, text_offset=np.array([0.02, 0.06, 0.045]), show_axis_letters=True)

    p_c = fk_v2["p"]
    u_c = fk_v2["camera_view_dir"]
    ray_vec = u_c * vp2.standoff_distance
    ax2.quiver(
        p_c[0], p_c[1], p_c[2],
        ray_vec[0], ray_vec[1], ray_vec[2],
        color=PALETTE["ray"], linewidth=2.2, arrow_length_ratio=0.18,
        label="Tia ngắm quang học tới vật thể"
    )

    ax2.set_title(
        "(b) Tư thế quan sát vật thể 3D (Góc nhìn V2: q = [0.12, 1.34, -1.97, 0.25] rad)",
        fontsize=10.2, fontweight="bold", pad=10
    )
    ax2.set_xlim(-0.12, 0.70)
    ax2.set_ylim(-0.30, 0.30)
    ax2.set_zlim(0.0, 0.72)
    ax2.set_xlabel("X0 (m)", fontweight="bold")
    ax2.set_ylabel("Y0 (m)", fontweight="bold")
    ax2.set_zlabel("Z0 (m)", fontweight="bold")
    ax2.view_init(elev=25, azim=-48)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_wp1_six_viewpoints(output_path: Path) -> Path:
    """
    Generate Figure 2: 3D Multi-View Camera Inspection Setup showing all 6 planned camera viewpoints
    (V1..V6, including near-extended V6) around the target object, plus a close-up of the object & viewing rays.
    """
    fig = plt.figure(figsize=(15.5, 7.4), dpi=300)
    fig.suptitle(
        "BỐ TRÍ 6 GÓC NHÌN CAMERA DỰ KIẾN XUNG QUANH VẬT THỂ 3D & TƯ THẾ GẦN DUỖI THẲNG (CHỦ ĐỀ 8)",
        fontsize=12.5, fontweight="bold", y=0.97, color="#0F172A"
    )

    view_colors = ["#2563EB", "#0D9488", "#16A34A", "#D97706", "#9333EA", "#DC2626"]
    short_labels = [
        "V1: Nhìn từ trên cao chính diện (Top-Down)",
        "V2: Nhìn chéo sườn trái (Left Oblique)",
        "V3: Nhìn chéo sườn phải (Right Oblique)",
        "V4: Nhìn góc thấp hướng lên (Low-Angle)",
        "V5: Nhìn góc rộng trái + Roll 45°",
        "V6: Cánh tay gần duỗi thẳng (q3 = -3.4°)",
    ]

    ax1 = fig.add_subplot(121, projection="3d")
    _draw_target_object(ax1, np.array(TARGET_OBJECT.center_base), TARGET_OBJECT.bounding_box_dims)

    for idx, vp in enumerate(PLANNED_VIEWPOINTS):
        fk = forward_kinematics(np.array(vp.q_ref))
        col = view_colors[idx]
        is_sing = vp.is_near_singular
        lw_scale = 0.95 if is_sing else 0.65
        alpha_val = 0.92 if is_sing else 0.58

        pts = fk["joint_positions"]["chain_xyz"]
        ax1.plot(
            pts[:, 0], pts[:, 1], pts[:, 2],
            color=col, linewidth=3.5 * lw_scale, alpha=alpha_val,
            linestyle="-" if not is_sing else "-.",
            label=short_labels[idx]
        )
        ax1.scatter(pts[:4, 0], pts[:4, 1], pts[:4, 2], color=col, s=28, alpha=alpha_val)

        p_c = fk["p"]
        u_c = fk["camera_view_dir"]
        _draw_camera_frustum(ax1, p_c, fk["R"], scale=0.048, color=col)
        ax1.quiver(
            p_c[0], p_c[1], p_c[2],
            u_c[0] * vp.standoff_distance, u_c[1] * vp.standoff_distance, u_c[2] * vp.standoff_distance,
            color=col, linewidth=1.8, arrow_length_ratio=0.22
        )
        ax1.text(p_c[0], p_c[1], p_c[2] + 0.025, vp.view_id, color=col, fontsize=8.5, fontweight="bold")

    ax1.set_title(
        "(a) Toàn cảnh 6 cấu hình cánh tay 4R (V1–V5 quanh vật thể, V6 gần duỗi thẳng)",
        fontsize=10.2, fontweight="bold", pad=10
    )
    ax1.set_xlim(-0.05, 0.80)
    ax1.set_ylim(-0.32, 0.32)
    ax1.set_zlim(0.0, 0.72)
    ax1.set_xlabel("X0 (m)", fontweight="bold")
    ax1.set_ylabel("Y0 (m)", fontweight="bold")
    ax1.set_zlabel("Z0 (m)", fontweight="bold")
    ax1.view_init(elev=24, azim=-55)
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    ax2 = fig.add_subplot(122, projection="3d")
    _draw_target_object(ax2, np.array(TARGET_OBJECT.center_base), TARGET_OBJECT.bounding_box_dims)

    offsets_v = [
        np.array([-0.03, 0.00, 0.035]),
        np.array([-0.02, 0.03, 0.03]),
        np.array([-0.02, -0.04, 0.03]),
        np.array([-0.03, 0.00, -0.035]),
        np.array([-0.02, 0.04, 0.03]),
        np.array([0.00, 0.00, 0.035]),
    ]
    for idx, vp in enumerate(PLANNED_VIEWPOINTS):
        fk = forward_kinematics(np.array(vp.q_ref))
        col = view_colors[idx]
        p_c = fk["p"]
        u_c = fk["camera_view_dir"]
        _draw_camera_frustum(ax2, p_c, fk["R"], scale=0.042, color=col)
        _draw_coordinate_frame(
            ax2, fk["T_base_tool"], vp.view_id, axis_length=0.042,
            text_offset=offsets_v[idx], show_axis_letters=False
        )
        ax2.quiver(
            p_c[0], p_c[1], p_c[2],
            u_c[0] * vp.standoff_distance, u_c[1] * vp.standoff_distance, u_c[2] * vp.standoff_distance,
            color=col, linewidth=2.2, arrow_length_ratio=0.20,
            label=f"{vp.view_id} (q3 = {np.degrees(vp.q_ref[2]):.1f}°)"
        )
        t_pt = np.array(vp.look_at_target)
        ax2.scatter([t_pt[0]], [t_pt[1]], [t_pt[2]], color=col, s=42, marker="x")

    ax2.set_title(
        "(b) Phóng đại vùng quan sát quanh vật thể & hệ tọa độ Camera {V1..V6}",
        fontsize=10.2, fontweight="bold", pad=10
    )
    ax2.set_xlim(0.28, 0.78)
    ax2.set_ylim(-0.20, 0.20)
    ax2.set_zlim(0.20, 0.56)
    ax2.set_xlabel("X0 (m)", fontweight="bold")
    ax2.set_ylabel("Y0 (m)", fontweight="bold")
    ax2.set_zlabel("Z0 (m)", fontweight="bold")
    ax2.view_init(elev=22, azim=-42)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_wp1_fk_verification_summary(df_fk, output_path: Path) -> Path:
    """
    Generate Figure 3: Visual and Quantitative Summary of Task 1.6 (T1 FK Verification).
    """
    fig = plt.figure(figsize=(15.2, 6.8), dpi=300)
    fig.suptitle(
        "KẾT QUẢ XÁC MINH ĐỘNG HỌC THUẬN (T1): 5 CẤU HÌNH THỦ CÔNG & 20 CẤU HÌNH NGẪU NHIÊN HỢP LỆ",
        fontsize=12.5, fontweight="bold", y=0.97, color="#0F172A"
    )

    ax1 = fig.add_subplot(121, projection="3d")
    m_colors = ["#1D4ED8", "#0D9488", "#D97706", "#7C3AED", "#DC2626"]
    label_offsets = [
        np.array([0.02, -0.06, 0.03]),
        np.array([0.02, 0.02, 0.03]),
        np.array([0.02, 0.02, 0.02]),
        np.array([0.02, 0.02, 0.02]),
        np.array([0.02, 0.05, -0.05]),
    ]

    for idx, cfg in enumerate(MANUAL_TEST_CONFIGS):
        fk = forward_kinematics(np.array(cfg["q"]))
        pts = fk["joint_positions"]["chain_xyz"]
        col = m_colors[idx]
        offset_jitter = (idx - 2) * 0.003
        ax1.plot(
            pts[:, 0], pts[:, 1] + offset_jitter, pts[:, 2],
            color=col, linewidth=3.2, alpha=0.85,
            label=f"{cfg['id']}: p=({fk['p'][0]:.2f}, {fk['p'][1]:.2f}, {fk['p'][2]:.2f})m"
        )
        ax1.scatter(pts[:, 0], pts[:, 1] + offset_jitter, pts[:, 2], color=col, s=35)
        p_c = fk["p"]
        u_c = fk["camera_view_dir"]
        ax1.quiver(
            p_c[0], p_c[1], p_c[2],
            u_c[0] * 0.12, u_c[1] * 0.12, u_c[2] * 0.12,
            color=col, linewidth=2.0, arrow_length_ratio=0.25
        )
        off = label_offsets[idx]
        short_m = cfg["id"].split("_")[0] + (" (Roll 90°)" if idx == 4 else "")
        ax1.text(p_c[0] + off[0], p_c[1] + off[1], p_c[2] + off[2], short_m, color=col, fontsize=8.2, fontweight="bold")

    ax1.set_title(
        "(a) Kiểm tra hình học 5 cấu hình giải thích thủ công (M1–M5)",
        fontsize=10.2, fontweight="bold", pad=10
    )
    ax1.set_xlim(-0.15, 0.85)
    ax1.set_ylim(-0.15, 0.85)
    ax1.set_zlim(0.0, 1.20)
    ax1.set_xlabel("X0 (m)", fontweight="bold")
    ax1.set_ylabel("Y0 (m)", fontweight="bold")
    ax1.set_zlabel("Z0 (m)", fontweight="bold")
    ax1.view_init(elev=22, azim=-45)
    ax1.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    ax2 = fig.add_subplot(122)
    x_idx = np.arange(len(df_fk))
    pos_errs = np.maximum(df_fk["pos_err_vs_geo_m"].to_numpy(), 1e-17)
    rot_errs = np.maximum(df_fk["rot_frob_err_vs_geo"].to_numpy(), 1e-17)
    ortho_errs = np.maximum(df_fk["ortho_err"].to_numpy(), 1e-17)

    ax2.semilogy(x_idx, pos_errs, "o-", color="#1D4ED8", linewidth=1.8, markersize=5.5, label="Sai số vị trí ||p_DH - p_Geo||_2 (m)")
    ax2.semilogy(x_idx, rot_errs, "s--", color="#0D9488", linewidth=1.6, markersize=5.0, label="Sai số ma trận quay ||R_DH - R_Geo||_F")
    ax2.semilogy(x_idx, ortho_errs, "^:", color="#D97706", linewidth=1.5, markersize=5.0, label="Sai số trực chuẩn ||R^T R - I_3||_F")
    ax2.axhline(1e-12, color="#DC2626", linestyle="-.", linewidth=1.5, label="Ngưỡng chấp nhận kiểm thử (1e-12)")

    ax2.axvspan(-0.5, 4.5, color="#DBEAFE", alpha=0.38, label="5 cấu hình thủ công (M1–M5)")
    short_x_labels = [c.split("_")[0] for c in df_fk["config_id"].tolist()]
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(short_x_labels, rotation=0, fontsize=8.2, fontweight="bold")
    ax2.set_ylim(1e-18, 1e-10)
    ax2.set_ylabel("Sai số số học (thang Log10)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Mã cấu hình kiểm thử (M1–M5: Thủ công, R01–R20: Ngẫu nhiên)", fontsize=10, fontweight="bold")
    ax2.set_title(
        "(b) Đối chiếu sai số giữa hàm FK (Bảng DH) và Phương pháp Hình học Độc lập",
        fontsize=10.2, fontweight="bold", pad=10
    )
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path



# ===========================================================================
# WP2 (SECTION VI) — JACOBIAN, SINGULARITY & NUMERICAL IK FIGURES (300 DPI)
# ===========================================================================

def plot_wp2_jacobian_fd_verification(df_fd, output_path: Path) -> Path:
    """
    Generate WP2 Figure 1: Analytical vs Central Finite-Difference Jacobian Verification
    across all 31 test configurations (5 Manual + 6 Viewpoints + 20 Random).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.2), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.suptitle(
        "KIỂM THỬ MA TRẬN JACOBIAN BẰNG SAI PHÂN HỮU HẠN TRUNG TÂM (NHIỆM VỤ 2.1 — 31 CẤU HÌNH)",
        fontsize=12.5, fontweight="bold", y=0.97, color="#0F172A"
    )

    x_idx = np.arange(len(df_fd))
    labels = [c.split("_")[0] for c in df_fd["config_id"].tolist()]

    ax1.semilogy(x_idx, df_fd["err_Jv_max"], "o-", color="#1D4ED8", lw=1.7, ms=5.0, label="Sai số vận tốc dài max|J_v - J_v,FD| (m/rad)")
    ax1.semilogy(x_idx, df_fd["err_Jw_max"], "s--", color="#0D9488", lw=1.6, ms=4.8, label="Sai số vận tốc góc max|J_w - J_w,FD| (rad/rad)")
    ax1.semilogy(x_idx, df_fd["err_Jview_max"], "^:", color="#D97706", lw=1.6, ms=5.0, label="Sai số Jacobian hướng nhìn max|J_view - J_view,FD|")
    ax1.semilogy(x_idx, np.maximum(df_fd["err_geom_vs_closed"], 1e-17), "d-.", color="#7C3AED", lw=1.4, ms=4.5, label="Sai số giữa J_geom (Cross-Product) & Giải tích đóng")
    ax1.axhline(1e-7, color="#DC2626", linestyle="-.", lw=1.5, label="Ngưỡng chấp nhận sai phân hữu hạn (1e-7)")

    ax1.axvspan(-0.5, 4.5, color="#DBEAFE", alpha=0.35, label="5 cấu hình thủ công (M1–M5)")
    ax1.axvspan(4.5, 10.5, color="#CCFBF1", alpha=0.35, label="6 góc nhìn (V1–V6)")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(labels, rotation=60, fontsize=7.8, fontweight="bold")
    ax1.set_ylim(1e-18, 1e-5)
    ax1.set_ylabel("Sai số tuyệt đối cực đại (thang Log10)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Mã cấu hình kiểm thử (M1–M5, V1–V6, R01–R20)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Sai số đạo hàm giải tích so với Sai phân hữu hạn trung tâm (delta = 1e-7 rad)", fontsize=10.2, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # Right subplot: Heatmap of 6x4 J_geom(q) and |J_geom - J_FD| at Viewpoint V2
    from config.robot_params import PLANNED_VIEWPOINTS
    from src.jacobian import verify_jacobian_finite_difference
    res_v2 = verify_jacobian_finite_difference(np.array(PLANNED_VIEWPOINTS[1].q_ref))
    J_mat = res_v2["J_geom_ana"]
    im = ax2.imshow(J_mat, cmap="RdBu_r", aspect="auto", vmin=-0.6, vmax=0.6)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Giá trị phần tử Jacobian", fontsize=9, fontweight="bold")

    row_labels = ["v_x (m/s)", "v_y (m/s)", "v_z (m/s)", "omega_x (rad/s)", "omega_y (rad/s)", "omega_z (rad/s)"]
    col_labels = ["q1 (Rz)", "q2 (Ry)", "q3 (Ry)", "q4 (Rx)"]
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(col_labels, fontsize=9.5, fontweight="bold")
    ax2.set_yticks(np.arange(6))
    ax2.set_yticklabels(row_labels, fontsize=9.5, fontweight="bold")

    for r in range(6):
        for c in range(4):
            val = J_mat[r, c]
            txt_col = "white" if abs(val) > 0.32 else "#0F172A"
            ax2.text(c, r, f"{val:+.3f}", ha="center", va="center", color=txt_col, fontsize=9.0, fontweight="bold")

    ax2.set_title(
        f"(b) Ma trận J_geom (6x4) tại Góc nhìn V2\n(Sai số FD cực đại = {res_v2['err_Jgeom_max']:.2e}, J_v[:,3] = 0 chính xác)",
        fontsize=10.2, fontweight="bold"
    )

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_wp2_singularity_and_manipulability(df_sing, df_sweep, output_path: Path) -> Path:
    """
    Generate WP2 Figure 2: SVD Singularity Analysis & Quantitative Effect of Elbow Extension (q3 -> 0)
    on sigma_min(J), Condition Number kappa(J), Joint Sensitivity, and Pointing Accuracy.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.4), dpi=300)
    fig.suptitle(
        "PHÂN TÍCH ĐIỂM KỲ DỊ SVD & ẢNH HƯỞNG ĐỊNH LƯỢNG CỦA TƯ THẾ GẦN DUỖI THẲNG (NHIỆM VỤ 2.5 & CÂU HỎI KỸ THUẬT)",
        fontsize=12.2, fontweight="bold", y=0.97, color="#0F172A"
    )

    # Left subplot: Singular values sigma_min, manipulability w(q), and condition number across q3 sweep
    q3_vals = df_sweep["q3_deg"].to_numpy()
    sigma_mins = df_sweep["sigma_min_4d"].to_numpy()
    manip_vals = df_sweep["manip_4d"].to_numpy()
    cond_vals = df_sweep["cond_4d"].to_numpy()

    ax1.loglog(q3_vals, sigma_mins, "o-", color="#1D4ED8", lw=2.2, ms=6.0, label="Giá trị kỳ dị nhỏ nhất sigma_min(J_4D)")
    ax1.loglog(q3_vals, manip_vals, "s--", color="#0D9488", lw=2.0, ms=5.5, label="Chỉ số khả năng điều khiển w(q) = |det(J_4D)|")
    ax1.loglog(q3_vals, 1.0 / cond_vals, "^:", color="#7C3AED", lw=1.8, ms=5.5, label="Nghịch đảo số điều kiện 1 / kappa(J_4D)")
    ax1.axvline(3.44, color="#DC2626", linestyle="-.", lw=1.6, label="Góc nhìn V6 gần duỗi thẳng (q3 = 3.44°)")
    ax1.axvspan(0.04, 5.0, color="#FEE2E2", alpha=0.40, label="Vùng gần kỳ dị duỗi thẳng (q3 <= 5°)")

    ax1.invert_xaxis()
    ax1.set_xlabel("Góc khớp khuỷu q3 (độ) — [Giảm dần về 0° khi cánh tay duỗi thẳng]", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Chỉ số SVD & Khả năng điều khiển (thang Log)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) Suy giảm sigma_min(J) và khả năng điều khiển khi q3 -> 0°", fontsize=10.2, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    # Right subplot: Joint jump required for 1 mm radial camera shift & resulting IK iteration count
    ax2_twin = ax2.twinx()
    l1 = ax2.semilogx(q3_vals, df_sweep["dq_for_1mm_radial_deg"], "o-", color="#DC2626", lw=2.2, ms=6.0, label="Biến thiên góc khớp ||dq|| cho 1 mm dịch hướng tâm (°)")
    l2 = ax2.semilogx(q3_vals, df_sweep["induced_view_err_per_1mm_deg"] * 10.0, "d--", color="#D97706", lw=1.8, ms=5.5, label="Độ lệch góc hướng nhìn x10 cho 1 mm dịch tâm (°)")
    l3 = ax2_twin.semilogx(q3_vals, df_sweep["dls_4d_iter"], "s-", color="#1D4ED8", lw=2.0, ms=5.8, label="Số vòng lặp IK (DLS 4D Position+Roll)")
    l4 = ax2_twin.semilogx(q3_vals, df_sweep["dls_wt_iter"], "^-", color="#16A34A", lw=2.0, ms=5.8, label="Số vòng lặp IK (DLS kết hợp Hướng nhìn u_view)")

    ax2.invert_xaxis()
    ax2.axvspan(0.04, 5.0, color="#FEE2E2", alpha=0.35)
    ax2.set_xlabel("Góc khớp khuỷu q3 (độ) — [Giảm dần về 0° khi cánh tay duỗi thẳng]", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Độ nhạy góc khớp & Sai số hướng nhìn (độ)", color="#B91C1C", fontsize=9.8, fontweight="bold")
    ax2_twin.set_ylabel("Số vòng lặp hội tụ IK (Iterations)", color="#1D4ED8", fontsize=9.8, fontweight="bold")
    ax2.set_title("(b) Tăng vọt độ nhạy khớp & Số vòng lặp IK khi tiến vào vùng kỳ dị", fontsize=10.2, fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)

    lines = l1 + l2 + l3 + l4
    lbls = [l.get_label() for l in lines]
    ax2.legend(lines, lbls, loc="upper left", fontsize=7.8, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_wp2_ik_convergence_histories(convergence_histories: dict, output_path: Path) -> Path:
    """
    Generate WP2 Figure 3: Per-Iteration Error History comparing Normal Viewpoints (V1, V2, V4),
    Near-Singular Poses (V6, T21, T23), and Unreachable Target Detection (U01).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.2), dpi=300)
    fig.suptitle(
        "LỊCH SỬ HỘI TỤ SAI SỐ THEO VÒNG LẶP CỦA THUẬT TOÁN IK SỐ TỰ PHÁT TRIỂN (NHIỆM VỤ 2.3 & 2.6)",
        fontsize=12.5, fontweight="bold", y=0.97, color="#0F172A"
    )

    # Left subplot: DLS 4D Position+Roll convergence on Normal vs Near-Singular vs Unreachable
    style_map = [
        ("T01_V1",                  "V1: Nhìn từ trên cao (Bình thường, q3=-117.8°)",    "#1D4ED8", "o-",  2.0),
        ("T02_V2",                  "V2: Nhìn chéo trái (Bình thường, q3=-113.1°)",      "#0D9488", "s--", 1.8),
        ("T04_V4",                  "V4: Nhìn góc thấp (Elbow-Down, q3=+114.6°)",        "#16A34A", "^-.", 1.8),
        ("T06_V6",                  "V6: Gần duỗi thẳng (Gần kỳ dị, q3=-3.44°)",         "#D97706", "d-",  2.0),
        ("T21_NearSing_Ext_1deg",   "T21: Rất gần duỗi thẳng (Gần kỳ dị, q3=-1.0°)",     "#9333EA", "v-",  2.0),
        ("U01_Unreachable_Exterior","U01: Ngoài tầm với (D=0.85m > 0.70m -> Tự dừng)",   "#DC2626", "x:",  2.2),
    ]
    for tid, label, col, ls, lw in style_map:
        if tid in convergence_histories:
            hist = convergence_histories[tid]["dls_4d"]
            its = [h["iteration"] for h in hist]
            errs = [max(h["pos_err_m"], 1e-12) for h in hist]
            ax1.semilogy(its, errs, ls, color=col, lw=lw, ms=4.8, markevery=max(1, len(its)//10), label=f"{label} ({len(its)-1} it)")

    ax1.axhline(1e-6, color="#0F172A", linestyle="--", lw=1.3, label="Dung sai dừng vị trí (1e-6 m)")
    ax1.set_xlabel("Số vòng lặp (Iteration)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Sai số vị trí Camera ||p_des - p(q)||_2 (m)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Lịch sử hội tụ IK (Chế độ 4D Position+Roll: So sánh Bình thường vs Gần kỳ dị)", fontsize=10.0, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # Right subplot: Direct comparison on Near-Singular Target V6 (q3=3.44°) and T21 (q3=1.0°)
    # between: (1) DLS Weighted Pos+View+Roll, (2) DLS 4D Pos+Roll, and (3) Standard Pseudoinverse (PINV)
    for tid, title_tag, col_w, col_4d, col_p in [
        ("T06_V6", "V6 (q3=-3.44°)", "#16A34A", "#1D4ED8", "#DC2626"),
        ("T21_NearSing_Ext_1deg", "T21 (q3=-1.0°)", "#0D9488", "#7C3AED", "#D97706"),
    ]:
        if tid in convergence_histories:
            hw = convergence_histories[tid]["dls_weighted"]
            h4 = convergence_histories[tid]["dls_4d"]
            hp = convergence_histories[tid]["pinv_4d"]
            ax2.semilogy(
                [h["iteration"] for h in hw], [max(h["pos_err_m"], 1e-12) for h in hw],
                "o-", color=col_w, lw=2.2, ms=5.5,
                label=f"{title_tag} — DLS Kết hợp Hướng nhìn u_view ({len(hw)-1} vòng)"
            )
            ax2.semilogy(
                [h["iteration"] for h in h4], [max(h["pos_err_m"], 1e-12) for h in h4],
                "s--", color=col_4d, lw=1.8, ms=4.5, markevery=max(1, len(h4)//8),
                label=f"{title_tag} — DLS 4D Thuần vị trí ({len(h4)-1} vòng)"
            )
            ax2.semilogy(
                [h["iteration"] for h in hp], [max(h["pos_err_m"], 1e-12) for h in hp],
                "^:", color=col_p, lw=1.7, ms=4.5, markevery=max(1, len(hp)//8),
                label=f"{title_tag} — Pseudoinverse (PINV, {len(hp)-1} vòng)"
            )

    ax2.axhline(1e-6, color="#0F172A", linestyle="--", lw=1.3, label="Dung sai dừng (1e-6 m)")
    ax2.set_xlabel("Số vòng lặp (Iteration)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Sai số vị trí Camera ||p_des - p(q)||_2 (m)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Tăng tốc hội tụ tại vùng gần kỳ dị nhờ bổ sung Jacobian hướng nhìn J_view", fontsize=10.0, fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def plot_wp2_26targets_and_sensitivity(df_ik, df_sens, output_path: Path) -> Path:
    """
    Generate WP2 Figure 4: Benchmark Summary across all 26 IK Targets (24 Reachable + 2 Unreachable)
    and Multi-Initial-Guess Sensitivity Analysis (5 Initial Guesses x 8 Targets).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        "ĐÁNH GIÁ IK TRÊN 26 MỤC TIÊU (T01–T24, U01–U02) & PHÂN TÍCH ĐỘ NHẠY NGHIỆM KHỞI TẠO (NHIỆM VỤ 2.6)",
        fontsize=12.5, fontweight="bold", y=0.97, color="#0F172A"
    )

    # Left subplot: Position error, Viewing angle error, and Analytical Cross-Check across 24 Reachable Targets
    df_r = df_ik[df_ik["category"].isin(["Normal", "Near-Singular"])].reset_index(drop=True)
    x_r = np.arange(len(df_r))
    t_labels = [t.split("_")[0] for t in df_r["target_id"].tolist()]

    ax1.semilogy(x_r, np.maximum(df_r["dls_pos_err_m"], 1e-12), "o-", color="#1D4ED8", lw=1.8, ms=5.2, label="Sai số vị trí cuối ||p_des - p_sol||_2 (m)")
    ax1.semilogy(x_r, np.maximum(df_r["dls_view_err_deg"], 1e-10), "s--", color="#0D9488", lw=1.7, ms=5.0, label="Sai số góc hướng nhìn Camera (độ)")
    ax1.semilogy(x_r, np.maximum(df_r["ana_cross_check_q_diff_rad"], 1e-12), "^:", color="#7C3AED", lw=1.6, ms=5.0, label="Sai lệch khớp so với IK Giải tích ||q_num - q_ana||_2 (rad)")
    ax1.axhline(1e-5, color="#DC2626", linestyle="-.", lw=1.4, label="Ngưỡng chấp nhận vị trí (1e-5 m)")

    # Highlight Near-Singular targets (T06 and T19..T24)
    ax1.axvspan(4.5, 5.5, color="#FEF3C7", alpha=0.55)
    ax1.axvspan(17.5, 23.5, color="#FEF3C7", alpha=0.55, label="Nhóm mục tiêu gần kỳ dị (T06, T19–T24)")

    ax1.set_xticks(x_r)
    ax1.set_xticklabels(t_labels, rotation=55, fontsize=8.0, fontweight="bold")
    ax1.set_ylim(1e-12, 1e-2)
    ax1.set_xlabel("24 Mục tiêu có thể tiếp cận (T01–T06: 6 Góc nhìn chính, T07–T18: Thường, T19–T24: Gần kỳ dị)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Sai số nghiệm IK cuối (thang Log10)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) Độ chính xác nghiệm IK số & Kiểm tra chéo với IK Giải tích (24/24 Hội tụ 100%)", fontsize=10.0, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # Right subplot: Initial Guess Sensitivity grouped bar chart (Iterations for 5 guesses across 8 targets)
    pivot_iter = df_sens.pivot(index="target_id", columns="guess_id", values="dls_4d_iter")
    ordered_targets = [
        "T01_V1", "T02_V2", "T04_V4", "T10_Normal_LeftMid",
        "T06_V6", "T19_NearSing_Ext_4deg", "T21_NearSing_Ext_1deg", "T23_NearSing_Ext_0.4deg",
    ]
    pivot_iter = pivot_iter.reindex(ordered_targets)
    guess_cols = ["G1_Near_True_Branch", "G2_Moderate_Offset", "G3_Home_Near_Singular", "G4_Opposite_Elbow_Sign", "G5_Large_Far_Guess"]
    guess_Short = ["G1: Gần (+0.2r)", "G2: Vừa (+0.55r)", "G3: Gần duỗi (q3=0.05)", "G4: Ngược nhánh khuỷu", "G5: Khởi tạo xa"]
    bar_colors = ["#1D4ED8", "#0D9488", "#D97706", "#9333EA", "#DC2626"]

    y_pos = np.arange(len(ordered_targets))
    bar_w = 0.15
    for idx_g, (gcol, glbl, bcol) in enumerate(zip(guess_cols, guess_Short, bar_colors)):
        vals = pivot_iter[gcol].to_numpy()
        ax2.barh(y_pos + (idx_g - 2) * bar_w, vals, height=bar_w, color=bcol, alpha=0.88, label=glbl)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([t.split("_")[0] + ("*" if "V6" in t or "NearSing" in t else "") for t in ordered_targets], fontsize=8.8, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Số vòng lặp IK (Chế độ 4D Position+Roll) — [* là mục tiêu gần kỳ dị]", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Độ nhạy số vòng lặp IK theo 5 dự đoán khởi tạo (G1–G5)", fontsize=10.0, fontweight="bold")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path
