# Anthropomorphic 4R Camera Positioning Arm (`camera-arm-4r`)

**Dự án Robotics Mini Project — Chủ đề 8: Cánh tay định vị camera nhân hóa 4R (`Rz – Ry – Ry – Rx`)**

Repository này chứa mã nguồn Python, mô hình URDF & MuJoCo 3D, kịch bản kiểm thử tự động, dữ liệu kết quả, biểu đồ 3D và tài liệu kỹ thuật của dự án **Chủ đề 8: Cánh tay định vị camera nhân hóa 4 bậc tự do (4-DOF)**. Hiện tại dự án đã hoàn thành toàn bộ từ **Mục I đến hết Mục VI (WP1 — FK, Hướng Camera, Mô hình 3D & WP2 — Jacobian, IK, Phân tích Điểm Kỳ Dị)** theo đúng quy trình phát triển với VS Code, Python, Git và GitHub Actions.

---

## 1. Mục Tiêu Dự Án & Kiến Trúc Robot 4R

- **Kiến trúc chuỗi khớp bắt buộc:** `Rz – Ry – Ry – Rx` với vector 4 biến khớp chủ động $q = [q_1, q_2, q_3, q_4]^T$:
  - $q_1$ (`Rz`): Khớp quay phương vị tại đế (*Base Yaw*) quanh trục thẳng đứng $+Z_0$.
  - $q_2$ (`Ry`): Khớp nâng/hạ vai (*Shoulder Pitch*) quanh trục ngang $+Y_0$ (tại $q_1 = 0$).
  - $q_3$ (`Ry`): Khớp gập/duỗi khuỷu tay (*Elbow Pitch*) song song với khớp vai.
  - $q_4$ (`Rx`): Khớp xoay lăn cụm camera (*Wrist/Camera Roll*) quanh trục dọc khâu cuối (trùng với trục quang học của camera).
- **Thông số kích thước chuẩn (Chủ đề 8):**
  - Chiều cao đế $L_1$: $d_1 = 0.40\text{ m}$
  - Chiều dài cánh tay trên $L_2$: $a_2 = 0.30\text{ m}$
  - Chiều dài cẳng tay $L_3$: $a_3 = 0.25\text{ m}$
  - Độ lệch cổ tay tới tâm quang học camera $L_4$: $a_4 = 0.15\text{ m}$
  - Tổng tầm vươn từ khớp vai $O_1$: $R_{\max} = a_2 + a_3 + a_4 = 0.70\text{ m}$.

---

## 2. Cấu Trúc Thư Mục Dự Án

```text
camera-arm-4r/
├── .github/
│   └── workflows/
│       └── tests.yml                     # Cấu hình GitHub Actions CI chạy kiểm thử tự động
├── .vscode/
│   ├── launch.json                       # Cấu hình Debug & Run trực tiếp trong VS Code
│   └── settings.json                     # Cấu hình Python interpreter và trình chạy test
├── config/
│   ├── __init__.py
│   └── robot_params.py                   # Quản lý tập trung toàn bộ thông số hình học, giới hạn khớp, 6 góc nhìn
├── src/
│   ├── __init__.py
│   ├── transforms.py                     # Tự cài đặt SO(3), SE(3), Standard/Modified DH, Euler ZYX, Quaternion
│   ├── kinematics.py                     # Bảng DH, hàm forward_kinematics(q), hàm FK hình học độc lập, SymPy check
│   ├── jacobian.py                       # Jacobian hình học/giải tích, Jacobian hướng nhìn, SVD & chỉ số kỳ dị (WP2)
│   ├── ik.py                             # IK giải tích (3-DOF + Roll) & IK số tự cài đặt DLS / Pseudoinverse (WP2)
│   ├── metrics.py                        # Bộ kiểm thử định lượng và đánh giá cho WP1 (T1) & WP2 (T2, T3)
│   ├── visualization.py                  # Trực quan hóa 3D mô hình robot, hệ trục DH, 6 góc nhìn và đồ thị WP1 & WP2
│   ├── trajectory.py                     # Khung module Quỹ đạo (Mục VII / WP3)
│   ├── dynamics.py                       # Khung module Động lực học (Mục VIII / WP4)
│   └── controller.py                     # Khung module Điều khiển PID & Computed-Torque (Mục VIII / WP4)
├── models/
│   ├── robot.urdf                        # Mô hình URDF 3D nhất quán 100% với kích thước và trục khớp toán học
│   └── robot_mujoco.xml                  # Mô hình vật lý MuJoCo 3D (torque/position actuators & sensors)
├── tests/
│   ├── test_transforms.py                # Kiểm thử đơn vị cho ma trận quay, biến đổi đồng nhất, Euler, Quaternion
│   ├── test_fk.py                        # Kiểm thử đơn vị cho WP1 (5 cấu hình thủ công, 20 ngẫu nhiên, 6 góc nhìn)
│   ├── test_jacobian.py                  # Kiểm thử đơn vị cho WP2 (Jacobian FD 31 cấu hình & phân tích kỳ dị SVD)
│   ├── test_ik.py                        # Kiểm thử đơn vị cho WP2 (IK giải tích & 26 mục tiêu IK số)
│   ├── test_trajectory.py                # Khung kiểm thử WP3
│   ├── test_dynamics.py                  # Khung kiểm thử WP4
│   └── test_controller.py                # Khung kiểm thử WP4
├── scripts/
│   ├── run_validation.py                 # Chạy bộ xác minh WP1 & WP2 (T1, T2, T3) và xuất bảng CSV/Markdown/Log
│   ├── generate_figures.py               # Sinh bộ biểu đồ 300 DPI cho WP1 (3 hình) & WP2 (4 hình)
│   └── run_mujoco_sim.py                 # Mô phỏng MuJoCo tương tác (GUI, PD torque, trajectory, cross-check FK)
├── results/
│   ├── wp1/                              # Toàn bộ kết quả WP1 (data/, figures/, tables/, logs/)
│   └── wp2/                              # Toàn bộ kết quả WP2 (data/, figures/, tables/, logs/)
├── docs/
│   ├── technical_report.md               # Báo cáo kỹ thuật chi tiết từ Mục I đến hết Mục VI (WP1 & WP2)
│   ├── requirements_traceability.md      # Bảng truy vết yêu cầu dự án
│   └── assumptions.md                    # Giải thích các giả định kỹ thuật và thông số mô hình
├── main.py                               # Điểm vào chính (Entry Point) tái tạo toàn bộ kết quả WP1 & WP2
├── requirements.txt                      # Danh sách thư viện Python phụ thuộc
├── pyproject.toml                        # Cấu hình gói dự án Python
└── README.md                             # Hướng dẫn cài đặt, chạy mô phỏng, kiểm thử và tái tạo kết quả
```

---

## 3. Hướng Dẫn Thiết Lập Môi Trường & Chạy Trong VS Code

### 3.1. Mở dự án trong Visual Studio Code
```powershell
git clone <URL_REPOSITORY_CỦA_BẠN>
cd camera-arm-4r
code .
```

### 3.2. Tạo và kích hoạt môi trường ảo Python (`.venv`)

- **Trên Windows (PowerShell):**
  ```powershell
  py -m venv .venv
  .\.venv\Scripts\Activate.ps1
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  ```
  *(Lưu ý: Nếu PowerShell chặn quyền thực thi script `Activate.ps1`, bạn không cần thay đổi chính sách bảo mật hệ thống mà có thể gọi trực tiếp trình thông dịch trong môi trường ảo bằng lệnh `.\.venv\Scripts\python.exe main.py`).*

- **Trên Linux / macOS:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  ```

---

## 4. Các Lệnh Chạy Chương Trình, Kiểm Thử & Tái Tạo Kết Quả

Từ thư mục gốc `camera-arm-4r/`, chạy các lệnh sau:

1. **Chạy chương trình chính (tái tạo toàn bộ dữ liệu kiểm thử, bảng biểu và hình ảnh 3D):**
   ```bash
   python main.py
   ```
2. **Chạy toàn bộ bộ kiểm thử tự động (`unittest` hoặc `pytest`):**
   ```bash
   python -m unittest discover -s tests -p "test_*.py" -v
   ```
   *(Hoặc nếu máy đã cài `pytest`: `python -m pytest -q`)*
3. **Chạy riêng kịch bản xác minh số học WP1 & WP2 (T1, T2, T3):**
   ```bash
   python scripts/run_validation.py
   ```
4. **Chạy riêng kịch bản xuất biểu đồ (300 DPI):**
   ```bash
   python scripts/generate_figures.py
   ```
5. **Chạy mô phỏng MuJoCo 3D:**
   ```bash
   python scripts/run_mujoco_sim.py
   ```

---

## 5. Khai Báo Thư Viện Sử Dụng & Trạng Thái Lộ Trình

- **Phần do dự án tự phát triển 100% (`src/transforms.py`, `src/kinematics.py`, `src/jacobian.py`, `src/ik.py`, `src/metrics.py`, `src/visualization.py`):**
  - Các phép quay cơ bản `rot_x`, `rot_y`, `rot_z`, ma trận biến đổi đồng nhất `dh_standard`, `dh_modified`.
  - Bảng tham số Standard DH và hàm động học thuận `forward_kinematics(q)` cùng hàm hình học độc lập `forward_kinematics_geometric(q)`.
  - Chuyển đổi hai chiều Ma trận quay $\leftrightarrow$ Góc Euler Z–Y–X (kèm phát hiện Gimbal Lock) và Quaternion đơn vị.
  - Ma trận Jacobian hình học/giải tích, Jacobian hướng nhìn, phân tích SVD/điểm kỳ dị, IK giải tích bài toán con và IK số Damped Least Squares / Pseudoinverse.
- **Thư viện bên ngoài hỗ trợ tính toán mảng, mô phỏng và vẽ đồ thị:**
  - `NumPy` & `SciPy`: Đại số tuyến tính và tính toán số.
  - `SymPy`: Kiểm tra đại số ký hiệu chứng minh sự tương đương giữa tích ma trận DH và chuỗi quay danh nghĩa.
  - `Matplotlib`: Dựng đồ thị 3D mô hình robot và biểu đồ đánh giá WP1 & WP2.
  - `Pandas` & `Tabulate`: Xuất bảng kết quả định dạng CSV và Markdown.
  - `MuJoCo`: Mô phỏng vật lý 3D tương tác trong `scripts/run_mujoco_sim.py`.
- **Trạng thái lộ trình:** Đã hoàn thành và kiểm chứng 100% đến hết **Mục VI (WP1 & WP2)**. Các gói công việc **Mục VII (WP3 - Quỹ đạo)**, **Mục VIII (WP4 - Động lực học & Điều khiển)** và **Mục IX–XII (WP5, Báo cáo tổng kết, Slide, Demo)** sẽ được triển khai ở các bước tiếp theo.
