"""
MuJoCo Simulation & Interactive Control for Topic 8:
Anthropomorphic 4R Camera Positioning Arm (Rz – Ry – Ry – Rx)

Features:
  1. Torque control mode (PD controller)
  2. Position control mode (MuJoCo built-in position actuators)
  3. Interactive GUI viewer with joint sliders
  4. Preset keyframe poses (Home, Yaw90, VerticalUp, L-Shape, Camera Viewpoints)
  5. Joint-space trajectory tracking (sinusoidal demo / custom waypoints)
  6. Real-time end-effector position & orientation logging
  7. Cross-validation with project's analytical FK (src.kinematics)

Usage:
  python scripts/run_mujoco_sim.py                       # Interactive viewer (position control)
  python scripts/run_mujoco_sim.py --mode torque          # PD torque control demo
  python scripts/run_mujoco_sim.py --mode trajectory      # Waypoint trajectory demo
  python scripts/run_mujoco_sim.py --mode keyframes       # Cycle through preset keyframes
  python scripts/run_mujoco_sim.py --headless             # Run without viewer (data logging only)
  python scripts/run_mujoco_sim.py --validate             # Cross-validate MuJoCo vs analytical FK
"""

import sys
import time
import argparse
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np

# ── Ensure project root is on sys.path ──────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── MuJoCo import ───────────────────────────────────────────────────────────
try:
    import mujoco
    import mujoco.viewer
except ImportError:
    print("=" * 70)
    print("ERROR: MuJoCo Python bindings not found.")
    print("Install with:  pip install mujoco")
    print("=" * 70)
    sys.exit(1)

# ── Project imports ─────────────────────────────────────────────────────────
from config.robot_params import (
    GEOMETRY,
    JOINT_SPECS,
    JOINT_LIMITS_LOWER,
    JOINT_LIMITS_UPPER,
    MANUAL_TEST_CONFIGS,
    PLANNED_VIEWPOINTS,
)
from src.kinematics import forward_kinematics

# ═══════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════
MODEL_PATH = ROOT / "models" / "robot_mujoco.xml"

# MuJoCo joint names (must match the XML)
JOINT_NAMES = [
    "joint_1_yaw",
    "joint_2_shoulder_pitch",
    "joint_3_elbow_pitch",
    "joint_4_camera_roll",
]

# Torque actuator names (indices 0–3)
TORQUE_ACTUATOR_NAMES = ["torque_j1", "torque_j2", "torque_j3", "torque_j4"]

# Position actuator names (indices 4–7)
POSITION_ACTUATOR_NAMES = ["pos_j1", "pos_j2", "pos_j3", "pos_j4"]

# Sensor names
JOINT_POS_SENSOR_NAMES = ["sensor_q1", "sensor_q2", "sensor_q3", "sensor_q4"]
JOINT_VEL_SENSOR_NAMES = ["sensor_dq1", "sensor_dq2", "sensor_dq3", "sensor_dq4"]

# PD controller gains (for torque mode)
KP_DEFAULT = np.array([200.0, 250.0, 150.0, 80.0])
KD_DEFAULT = np.array([20.0, 25.0, 15.0, 8.0])


# ═══════════════════════════════════════════════════════════════════════════
# Helper: Load MuJoCo Model
# ═══════════════════════════════════════════════════════════════════════════
def load_model(model_path: Path = MODEL_PATH) -> Tuple[mujoco.MjModel, mujoco.MjData]:
    """Load the MuJoCo model and create data instance."""
    if not model_path.exists():
        raise FileNotFoundError(f"MuJoCo model not found: {model_path}")
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    print(f"[MuJoCo] Loaded model: {model_path.name}")
    print(f"         Joints: {model.njnt}  |  Actuators: {model.nu}  |  "
          f"Bodies: {model.nbody}  |  dt: {model.opt.timestep} s")
    return model, data


# ═══════════════════════════════════════════════════════════════════════════
# Helper: Read Joint State from Sensors
# ═══════════════════════════════════════════════════════════════════════════
def get_joint_positions(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Read current joint positions [q1, q2, q3, q4] in radians."""
    q = np.zeros(4)
    for i, name in enumerate(JOINT_NAMES):
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        q[i] = data.qpos[model.jnt_qposadr[jnt_id]]
    return q


def get_joint_velocities(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Read current joint velocities [dq1, dq2, dq3, dq4] in rad/s."""
    dq = np.zeros(4)
    for i, name in enumerate(JOINT_NAMES):
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        dq[i] = data.qvel[model.jnt_dofadr[jnt_id]]
    return dq


def get_ee_position(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Read end-effector (camera optical frame) position from sensor."""
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "ee_pos")
    adr = model.sensor_adr[sensor_id]
    dim = model.sensor_dim[sensor_id]
    return data.sensordata[adr: adr + dim].copy()


def get_ee_quaternion(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Read end-effector quaternion [w, x, y, z] from sensor."""
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "ee_quat")
    adr = model.sensor_adr[sensor_id]
    dim = model.sensor_dim[sensor_id]
    return data.sensordata[adr: adr + dim].copy()


# ═══════════════════════════════════════════════════════════════════════════
# Helper: Set Joint Command
# ═══════════════════════════════════════════════════════════════════════════
def set_position_control(model: mujoco.MjModel, data: mujoco.MjData,
                         q_target: np.ndarray) -> None:
    """Set target joint positions using position actuators (indices 4–7)."""
    q_target = np.clip(q_target, JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER)
    for i, name in enumerate(POSITION_ACTUATOR_NAMES):
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        data.ctrl[act_id] = q_target[i]


def set_torque_control(model: mujoco.MjModel, data: mujoco.MjData,
                       torques: np.ndarray) -> None:
    """Set torques directly via torque actuators (indices 0–3)."""
    for i, name in enumerate(TORQUE_ACTUATOR_NAMES):
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        data.ctrl[act_id] = np.clip(torques[i],
                                     -JOINT_SPECS[i].tau_max,
                                     JOINT_SPECS[i].tau_max)


def clear_torque_actuators(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Zero out torque actuators (when using position control only)."""
    for name in TORQUE_ACTUATOR_NAMES:
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        data.ctrl[act_id] = 0.0


def clear_position_actuators(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Zero out position actuators (when using torque control only)."""
    for name in POSITION_ACTUATOR_NAMES:
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        data.ctrl[act_id] = 0.0


# ═══════════════════════════════════════════════════════════════════════════
# PD Torque Controller
# ═══════════════════════════════════════════════════════════════════════════
def pd_torque_control(model: mujoco.MjModel, data: mujoco.MjData,
                      q_desired: np.ndarray, dq_desired: np.ndarray = None,
                      kp: np.ndarray = None, kd: np.ndarray = None) -> np.ndarray:
    """
    Compute PD joint-space torque: tau = Kp * (q_des - q) + Kd * (dq_des - dq)
    and apply gravity compensation from MuJoCo.
    """
    if kp is None:
        kp = KP_DEFAULT
    if kd is None:
        kd = KD_DEFAULT
    if dq_desired is None:
        dq_desired = np.zeros(4)

    q_current = get_joint_positions(model, data)
    dq_current = get_joint_velocities(model, data)

    error_q = q_desired - q_current
    error_dq = dq_desired - dq_current

    tau = kp * error_q + kd * error_dq

    # Add gravity compensation (MuJoCo provides qfrc_bias = C(q,dq)*dq + g(q))
    for i, name in enumerate(JOINT_NAMES):
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        dof_id = model.jnt_dofadr[jnt_id]
        tau[i] += data.qfrc_bias[dof_id]

    return tau


# ═══════════════════════════════════════════════════════════════════════════
# Trajectory Generation
# ═══════════════════════════════════════════════════════════════════════════
def generate_sinusoidal_trajectory(t: float) -> np.ndarray:
    """Generate smooth sinusoidal joint trajectory for demo purposes."""
    return np.array([
        0.8 * np.sin(0.5 * t),                # q1: slow base yaw
        -0.6 * np.sin(0.3 * t) - 0.3,         # q2: shoulder pitch oscillation
        0.8 * np.sin(0.4 * t + np.pi / 4),     # q3: elbow pitch
        0.5 * np.sin(1.0 * t),                 # q4: fast camera roll
    ])


def interpolate_waypoints(waypoints: List[np.ndarray], durations: List[float],
                          t: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Linear interpolation between waypoints with specified segment durations.
    Returns (q_target, dq_target) at time t.
    """
    assert len(durations) == len(waypoints) - 1

    cumulative = np.cumsum([0.0] + durations)
    total_time = cumulative[-1]
    t_wrapped = t % total_time  # Loop trajectory

    # Find current segment
    seg = 0
    for i in range(len(durations)):
        if t_wrapped < cumulative[i + 1]:
            seg = i
            break
    else:
        seg = len(durations) - 1

    # Interpolation parameter within segment
    seg_start = cumulative[seg]
    seg_dur = durations[seg]
    alpha = (t_wrapped - seg_start) / seg_dur if seg_dur > 0 else 1.0
    alpha = np.clip(alpha, 0.0, 1.0)

    # Smooth interpolation (cubic ease in-out)
    alpha_smooth = 3 * alpha**2 - 2 * alpha**3

    q0 = waypoints[seg]
    q1 = waypoints[seg + 1]
    q_target = q0 + alpha_smooth * (q1 - q0)

    # Approximate velocity
    dalpha = (6 * alpha - 6 * alpha**2) / seg_dur if seg_dur > 0 else 0.0
    dq_target = dalpha * (q1 - q0)

    return q_target, dq_target


# ═══════════════════════════════════════════════════════════════════════════
# Cross-Validation: MuJoCo vs Analytical FK
# ═══════════════════════════════════════════════════════════════════════════
def validate_fk(model: mujoco.MjModel, data: mujoco.MjData,
                configs: Optional[List[Dict]] = None) -> None:
    """
    Cross-validate MuJoCo simulation FK against the project's analytical
    forward_kinematics() function for several test configurations.
    """
    if configs is None:
        configs = MANUAL_TEST_CONFIGS

    print("\n" + "=" * 80)
    print(" FK CROSS-VALIDATION: MuJoCo Simulation vs Analytical (src.kinematics)")
    print("=" * 80)

    for cfg in configs:
        q = np.array(cfg["q"], dtype=float)
        name = cfg["name"]

        # Set MuJoCo to this configuration (no dynamics, just kinematics)
        for i, jname in enumerate(JOINT_NAMES):
            jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            data.qpos[model.jnt_qposadr[jnt_id]] = q[i]
            dof_id = model.jnt_dofadr[jnt_id]
            data.qvel[dof_id] = 0.0
        mujoco.mj_forward(model, data)

        # MuJoCo end-effector position
        p_mujoco = get_ee_position(model, data)

        # Analytical FK
        fk_result = forward_kinematics(q)
        p_analytical = fk_result["p"]

        # Compute error
        error = np.linalg.norm(p_mujoco - p_analytical)

        print(f"\n  Config: {name}")
        print(f"    q (deg) = [{', '.join(f'{np.degrees(qi):8.2f}' for qi in q)}]")
        print(f"    MuJoCo  p = [{', '.join(f'{pi:8.5f}' for pi in p_mujoco)}] m")
        print(f"    Analytic p= [{', '.join(f'{pi:8.5f}' for pi in p_analytical)}] m")
        if "expected_p" in cfg:
            p_exp = np.array(cfg["expected_p"])
            print(f"    Expected p= [{', '.join(f'{pi:8.5f}' for pi in p_exp)}] m")
        print(f"    ||error|| = {error:.6e} m  {'✓ PASS' if error < 1e-3 else '✗ FAIL'}")

    print("\n" + "=" * 80)


# ═══════════════════════════════════════════════════════════════════════════
# Mode 1: Interactive Viewer (Position Control)
# ═══════════════════════════════════════════════════════════════════════════
def run_interactive(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """
    Launch the MuJoCo interactive viewer.
    The user can drag joint sliders or use keyframes in the viewer GUI.
    Position actuators are used for stable joint holding.
    """
    print("\n[Interactive Mode] Launching MuJoCo viewer...")
    print("  • Drag the robot links or use the GUI joint sliders")
    print("  • Press 'Backspace' to reset to home configuration")
    print("  • Press 'Tab' to cycle through cameras")
    print("  • Right-click → Keyframe to load preset poses")
    print("  • Press 'Esc' or close window to exit\n")

    # Start at home position
    clear_torque_actuators(model, data)
    set_position_control(model, data, np.zeros(4))
    mujoco.mj_forward(model, data)

    step_count = 0
    log_interval = 500  # Print status every N steps

    def controller_callback(model, data):
        nonlocal step_count
        step_count += 1

        # Keep torque actuators zeroed (position actuators handle control)
        clear_torque_actuators(model, data)

        # Periodic logging
        if step_count % log_interval == 0:
            q = get_joint_positions(model, data)
            p_ee = get_ee_position(model, data)
            t = data.time
            print(f"  t={t:7.2f}s | q(deg)=[{', '.join(f'{np.degrees(qi):7.2f}' for qi in q)}] "
                  f"| EE=[{p_ee[0]:.4f}, {p_ee[1]:.4f}, {p_ee[2]:.4f}] m")

    # Launch passive viewer (user interacts via GUI)
    mujoco.viewer.launch(model, data)


# ═══════════════════════════════════════════════════════════════════════════
# Mode 2: PD Torque Control Demo
# ═══════════════════════════════════════════════════════════════════════════
def run_torque_demo(model: mujoco.MjModel, data: mujoco.MjData,
                    duration: float = 15.0) -> None:
    """
    Demo of PD torque control tracking a sinusoidal trajectory.
    """
    print(f"\n[Torque Control Mode] Running PD control demo for {duration:.1f} s...")
    print(f"  Gains: Kp = {KP_DEFAULT.tolist()}, Kd = {KD_DEFAULT.tolist()}")

    # Clear position actuators (we use torque only)
    clear_position_actuators(model, data)
    mujoco.mj_forward(model, data)

    log_data = {"time": [], "q_des": [], "q_act": [], "tau": [], "ee_pos": []}
    log_interval = 100

    def controller_callback(model, data):
        t = data.time
        if t > duration:
            return

        q_des = generate_sinusoidal_trajectory(t)
        tau = pd_torque_control(model, data, q_des)
        set_torque_control(model, data, tau)
        clear_position_actuators(model, data)

        step = int(t / model.opt.timestep)
        if step % log_interval == 0:
            q_act = get_joint_positions(model, data)
            p_ee = get_ee_position(model, data)
            error = np.linalg.norm(q_des - q_act)
            print(f"  t={t:7.2f}s | q_err_norm={error:.4f} rad | "
                  f"EE=[{p_ee[0]:.4f}, {p_ee[1]:.4f}, {p_ee[2]:.4f}] m")

    mujoco.viewer.launch(model, data)


# ═══════════════════════════════════════════════════════════════════════════
# Mode 3: Waypoint Trajectory Demo
# ═══════════════════════════════════════════════════════════════════════════
def run_trajectory_demo(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """
    Demo: cycle through keyframe waypoints from MANUAL_TEST_CONFIGS
    and PLANNED_VIEWPOINTS using smooth interpolation + position control.
    """
    # Build waypoint list
    waypoints: List[np.ndarray] = []
    waypoint_names: List[str] = []

    # Add manual test configs
    for cfg in MANUAL_TEST_CONFIGS:
        waypoints.append(np.array(cfg["q"], dtype=float))
        waypoint_names.append(cfg["id"])

    # Add planned camera viewpoints
    for vp in PLANNED_VIEWPOINTS:
        waypoints.append(np.array(vp.q_ref, dtype=float))
        waypoint_names.append(vp.view_id)

    # Close the loop
    waypoints.append(waypoints[0].copy())
    waypoint_names.append(waypoint_names[0] + " (loop)")

    # Duration for each segment (seconds)
    durations = [3.0] * (len(waypoints) - 1)
    total_time = sum(durations)

    print(f"\n[Trajectory Mode] Cycling through {len(waypoints) - 1} waypoints "
          f"(total loop = {total_time:.1f} s)")
    for i, (name, wp) in enumerate(zip(waypoint_names, waypoints)):
        q_deg = np.degrees(wp)
        print(f"  WP {i:2d}: {name:30s} q(deg)=[{', '.join(f'{d:7.2f}' for d in q_deg)}]")

    # Start at first waypoint
    clear_torque_actuators(model, data)
    set_position_control(model, data, waypoints[0])
    for i, jname in enumerate(JOINT_NAMES):
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        data.qpos[model.jnt_qposadr[jnt_id]] = waypoints[0][i]
    mujoco.mj_forward(model, data)

    prev_seg = -1

    def controller_callback(model, data):
        nonlocal prev_seg
        t = data.time

        q_target, _ = interpolate_waypoints(waypoints, durations, t)
        set_position_control(model, data, q_target)
        clear_torque_actuators(model, data)

        # Log when reaching a new segment
        cumulative = np.cumsum([0.0] + durations)
        t_wrapped = t % total_time
        seg = 0
        for i in range(len(durations)):
            if t_wrapped < cumulative[i + 1]:
                seg = i
                break

        if seg != prev_seg:
            prev_seg = seg
            p_ee = get_ee_position(model, data)
            print(f"  t={t:7.2f}s → Moving to: {waypoint_names[seg + 1]:30s} | "
                  f"EE=[{p_ee[0]:.4f}, {p_ee[1]:.4f}, {p_ee[2]:.4f}] m")

    mujoco.viewer.launch(model, data)


# ═══════════════════════════════════════════════════════════════════════════
# Mode 4: Keyframe Cycling
# ═══════════════════════════════════════════════════════════════════════════
def run_keyframe_cycle(model: mujoco.MjModel, data: mujoco.MjData,
                       hold_time: float = 3.0) -> None:
    """Cycle through predefined keyframes, holding each for `hold_time` seconds."""
    n_keys = model.nkey
    print(f"\n[Keyframe Mode] Cycling through {n_keys} keyframes, "
          f"holding each for {hold_time:.1f} s")

    for k in range(n_keys):
        key_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, k) or f"key_{k}"
        print(f"\n  → Keyframe {k}: '{key_name}'")

        # Apply keyframe
        mujoco.mj_resetDataKeyframe(model, data, k)
        mujoco.mj_forward(model, data)

        q = get_joint_positions(model, data)
        p_ee = get_ee_position(model, data)
        print(f"    q(deg) = [{', '.join(f'{np.degrees(qi):8.2f}' for qi in q)}]")
        print(f"    EE pos = [{', '.join(f'{pi:.5f}' for pi in p_ee)}] m")

        time.sleep(hold_time)

    print("\n  Done cycling keyframes.")


# ═══════════════════════════════════════════════════════════════════════════
# Mode 5: Headless Data Logging
# ═══════════════════════════════════════════════════════════════════════════
def run_headless(model: mujoco.MjModel, data: mujoco.MjData,
                 duration: float = 10.0) -> Dict:
    """Run simulation without viewer, log joint states and EE position."""
    print(f"\n[Headless Mode] Simulating for {duration:.1f} s (no viewer)...")

    clear_torque_actuators(model, data)
    set_position_control(model, data, np.zeros(4))
    mujoco.mj_forward(model, data)

    n_steps = int(duration / model.opt.timestep)
    log = {
        "time": np.zeros(n_steps),
        "q": np.zeros((n_steps, 4)),
        "dq": np.zeros((n_steps, 4)),
        "ee_pos": np.zeros((n_steps, 3)),
    }

    for step in range(n_steps):
        t = data.time

        # Track sinusoidal trajectory with position control
        q_des = generate_sinusoidal_trajectory(t)
        set_position_control(model, data, q_des)
        clear_torque_actuators(model, data)

        # Step physics
        mujoco.mj_step(model, data)

        # Log
        log["time"][step] = t
        log["q"][step] = get_joint_positions(model, data)
        log["dq"][step] = get_joint_velocities(model, data)
        log["ee_pos"][step] = get_ee_position(model, data)

        if step % 1000 == 0:
            print(f"  Step {step:6d}/{n_steps} | t={t:7.2f}s | "
                  f"EE=[{log['ee_pos'][step, 0]:.4f}, {log['ee_pos'][step, 1]:.4f}, "
                  f"{log['ee_pos'][step, 2]:.4f}] m")

    print(f"\n  Simulation complete. Logged {n_steps} steps.")

    # Save to CSV
    results_dir = ROOT / "results" / "mujoco"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "mujoco_sim_log.csv"

    import csv
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "q1_rad", "q2_rad", "q3_rad", "q4_rad",
                          "dq1_rads", "dq2_rads", "dq3_rads", "dq4_rads",
                          "ee_x_m", "ee_y_m", "ee_z_m"])
        for i in range(n_steps):
            writer.writerow([
                f"{log['time'][i]:.6f}",
                *[f"{log['q'][i, j]:.6f}" for j in range(4)],
                *[f"{log['dq'][i, j]:.6f}" for j in range(4)],
                *[f"{log['ee_pos'][i, j]:.6f}" for j in range(3)],
            ])
    print(f"  Data saved to: {csv_path}")

    return log


# ═══════════════════════════════════════════════════════════════════════════
# Main Entry Point
# ═══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="MuJoCo Simulation for 4R Camera Positioning Arm (Topic 8)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  interactive  (default) Launch GUI viewer with position control sliders
  torque       PD torque control tracking a sinusoidal trajectory
  trajectory   Smooth waypoint trajectory cycling (Manual + Camera Viewpoints)
  keyframes    Step through preset keyframe poses
  headless     Run without viewer; log data to CSV

Examples:
  python scripts/run_mujoco_sim.py
  python scripts/run_mujoco_sim.py --mode torque
  python scripts/run_mujoco_sim.py --mode trajectory
  python scripts/run_mujoco_sim.py --headless --duration 20
  python scripts/run_mujoco_sim.py --validate
        """,
    )
    parser.add_argument("--mode", type=str, default="interactive",
                        choices=["interactive", "torque", "trajectory", "keyframes", "headless"],
                        help="Simulation mode (default: interactive)")
    parser.add_argument("--duration", type=float, default=15.0,
                        help="Simulation duration in seconds (for torque/headless modes)")
    parser.add_argument("--headless", action="store_true",
                        help="Shortcut for --mode headless")
    parser.add_argument("--validate", action="store_true",
                        help="Cross-validate MuJoCo FK vs analytical FK and exit")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to MuJoCo XML model file (default: models/robot_mujoco.xml)")

    args = parser.parse_args()

    # Override mode if --headless flag is used
    if args.headless:
        args.mode = "headless"

    # Load model
    model_path = Path(args.model) if args.model else MODEL_PATH
    model, data = load_model(model_path)

    print(f"\n{'=' * 70}")
    print(f"  TOPIC 8: ANTHROPOMORPHIC 4R CAMERA ARM — MuJoCo Simulation")
    print(f"  Joint Sequence: Rz (Yaw) → Ry (Shoulder) → Ry (Elbow) → Rx (Roll)")
    print(f"  Dimensions: d1={GEOMETRY.d1}m, a2={GEOMETRY.a2}m, "
          f"a3={GEOMETRY.a3}m, a4={GEOMETRY.a4}m")
    print(f"  Max Reach: {GEOMETRY.max_reach_from_shoulder:.2f} m from shoulder")
    print(f"{'=' * 70}")

    # Cross-validation mode
    if args.validate:
        validate_fk(model, data)
        # Also validate with planned viewpoints
        vp_configs = [
            {"q": vp.q_ref, "name": f"{vp.view_id}: {vp.name}"}
            for vp in PLANNED_VIEWPOINTS
        ]
        validate_fk(model, data, configs=vp_configs)
        return

    # Run selected mode
    if args.mode == "interactive":
        run_interactive(model, data)
    elif args.mode == "torque":
        run_torque_demo(model, data, duration=args.duration)
    elif args.mode == "trajectory":
        run_trajectory_demo(model, data)
    elif args.mode == "keyframes":
        run_keyframe_cycle(model, data)
    elif args.mode == "headless":
        run_headless(model, data, duration=args.duration)

    print("\n[MuJoCo] Simulation ended.")


if __name__ == "__main__":
    main()
