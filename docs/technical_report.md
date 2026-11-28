# BÁO CÁO KỸ THUẬT DỰ ÁN ROBOTICS 4R (MỤC I – MỤC VI / WP1 & WP2): MÔ HÌNH HÓA, ĐỘNG HỌC THUẬN, JACOBIAN, ĐỘNG HỌC NGHỊCH ĐẢO & PHÂN TÍCH ĐIỂM KỲ DỊ

**Tên dự án:** Chủ đề 8 — Cánh tay định vị camera nhân hóa 4R (*Anthropomorphic 4R Camera Positioning Arm*)  
**Kiến trúc động học bắt buộc:** `Rz – Ry – Ry – Rx` (4 bậc tự do nối tiếp không gian)  
**Phạm vi hoàn thành:** Từ đầu dự án (Mục I – IV) qua toàn bộ **Mục V (WP1 — 15%)** và hoàn thành trọn vẹn **Mục VI (WP2 — Jacobian, IK và Phân tích Điểm Kỳ Dị, 30%)** cùng các bài kiểm thử chuẩn **T1 (FK), T2 (IK Benchmark) và T3 (Singularity Analysis)**.

---

## 1. Định Nghĩa Bài Toán & Kiến Trúc Cố Định Của Chủ Đề 8 (Mục I – IV)

### 1.1. Bài toán ứng dụng và câu hỏi kỹ thuật cốt lõi
Dự án xây dựng mô hình toán học, mô phỏng 3D và bộ giải điều khiển cho **cánh tay robot 4 bậc tự do định vị camera nhân hóa (4R Camera Positioning Robot)** nhằm đặt camera quan sát một vật thể 3D từ ít nhất 6 góc nhìn phân bố xung quanh vật thể, đồng thời điều khiển hướng nhìn của camera thông qua hình học cánh tay.

- **Kiến trúc khớp chủ động bắt buộc:** $q = [q_1, q_2, q_3, q_4]^T \in \mathbb{R}^4$ theo đúng thứ tự danh nghĩa **`Rz – Ry – Ry – Rx`**:
  - **Khớp 1 ($q_1$, `Rz`):** Quay phương vị (*base yaw*) tại đế quanh trục thẳng đứng $z_0$.
  - **Khớp 2 ($q_2$, `Ry`):** Quay nâng/hạ (*shoulder pitch*) tại khớp vai quanh trục ngang.
  - **Khớp 3 ($q_3$, `Ry`):** Quay gập/duỗi (*elbow pitch*) tại khớp khuỷu song song với khớp vai.
  - **Khớp 4 ($q_4$, `Rx`):** Quay lăn (*wrist/camera roll*) quanh trục dọc của khâu cuối (trùng với trục quang học của camera).
- **Câu hỏi kỹ thuật xuyên suốt dự án:** *"Tư thế tay gần điểm kỳ dị ảnh hưởng như thế nào đến độ chính xác định vị camera và khả năng hội tụ số học của thuật toán IK?"*

---

## 2. Nhiệm Vụ 1.1 — Xây Dựng Mô Hình Hình Học Đầy Đủ

### 2.1. Hệ tọa độ gốc, hệ tọa độ công cụ (camera) và vật thể quan sát
1. **Hệ tọa độ gốc $\{0\}$ (`base_link`):**
   - Đặt cố định tại tâm mặt đáy đế robot $O_0 = [0, 0, 0]^T\text{ m}$.
   - Hệ trục trực chuẩn phải: $+X_0$ hướng ra phía trước (hướng đặt vật thể), $+Y_0$ hướng sang bên trái, $+Z_0$ hướng thẳng đứng lên trên (ngược chiều gia tốc trọng trường $\mathbf{g} = [0, 0, -9.81]^T\text{ m/s}^2$).
2. **Cấu hình chuẩn (*Home Configuration* $q = [0, 0, 0, 0]^T\text{ rad}$):**
   - Tại $q = \mathbf{0}$, trụ đế đứng thẳng dọc $+Z_0$ tới độ cao $d_1 = 0.40\text{ m}$, còn các khâu $L_2, L_3, L_4$ duỗi thẳng nằm ngang dọc theo chiều dương trục $+X_0$.
   - Vị trí các khớp tại cấu hình chuẩn:
     - Đế $O_0 = [0.00, 0.00, 0.00]^T\text{ m}$.
     - Tâm khớp vai $O_1 = [0.00, 0.00, d_1]^T = [0.00, 0.00, 0.40]^T\text{ m}$.
     - Tâm khớp khuỷu $O_2 = [a_2, 0.00, d_1]^T = [0.30, 0.00, 0.40]^T\text{ m}$.
     - Tâm khớp cổ tay $O_3 = [a_2 + a_3, 0.00, d_1]^T = [0.55, 0.00, 0.40]^T\text{ m}$.
     - Điểm đặt camera (tâm quang học $O_{\text{cam}}$) $O_4 = [a_2 + a_3 + a_4, 0.00, d_1]^T = [0.70, 0.00, 0.40]^T\text{ m}$.
3. **Hệ tọa độ Camera / Tool $\{tool\}$ và hướng nhìn của camera:**
   - Gốc tọa độ đặt tại tâm quang học camera $O_{\text{cam}} = p(q) \in \mathbb{R}^3$.
   - Ba trục đơn vị trực chuẩn của khung $\{tool\}$ biểu diễn trong hệ gốc $\{0\}$ là các cột của ma trận quay $R_{\text{base,tool}}(q) = [\mathbf{x}_{\text{tool}}, \mathbf{y}_{\text{tool}}, \mathbf{z}_{\text{tool}}]$:
     - **Hướng nhìn camera (Trục quang học / *Optical Axis*):** $\mathbf{u}_{\text{view}}(q) \equiv +\mathbf{x}_{\text{tool}}(q)$ (cột thứ nhất của $R_{\text{base,tool}}$, hướng dọc theo thân camera ra ngoài thấu kính; tại $q = \mathbf{0}$, $\mathbf{u}_{\text{view}} = [1, 0, 0]^T$).
     - **Trục ngang cảm biến (*Image Horizontal-Left Axis*):** $+\mathbf{y}_{\text{tool}}(q)$ (cột thứ hai của $R_{\text{base,tool}}$; tại $q = \mathbf{0}$, $\mathbf{y}_{\text{tool}} = [0, 1, 0]^T$).
     - **Trục đứng cảm biến (*Camera Up Vector*):** $+\mathbf{z}_{\text{tool}}(q)$ (cột thứ ba của $R_{\text{base,tool}}$; tại $q = \mathbf{0}$, $\mathbf{z}_{\text{tool}} = [0, 0, 1]^T$).
4. **Hệ tọa độ vật thể cần quan sát (`Target Object`):**
   - Tâm vật thể đặt tại $P_{\text{obj}} = [0.50, 0.00, 0.35]^T\text{ m}$ trong hệ gốc $\{0\}$, kích thước khối bao $0.12 \times 0.12 \times 0.12\text{ m}$ (khoảng cách từ khớp vai $O_1$ tới tâm vật thể là $0.5025\text{ m}$, nằm gọn trong bán kính vươn tối đa $R_{\max} = a_2 + a_3 + a_4 = 0.70\text{ m}$).

### 2.2. Bảng thông số hình học và giới hạn khớp (Trích xuất từ `results/wp1/tables/wp1_robot_specs.csv`)

| Khớp / Khâu | Biến khớp | Trục danh nghĩa | Kích thước liên kết (m) | Giới hạn góc (rad) | Giới hạn góc (độ) | Vận tốc tối đa (rad/s) | Gia tốc tối đa (rad/s²) | Mô-men tối đa (N·m) | Vai trò hình học |
| :--- | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| **Joint 1 (Base Yaw) / L1 ($d_1$)** | `q1` | `Rz` | 0.40 | `[-3.1416, +3.1416]` | `[-180.0°, +180.0°]` | 2.50 | 8.00 | 25.0 | Quay đế phương vị (yaw) quanh trục thẳng đứng $z_0$ ($+Z_0$) |
| **Joint 2 (Shoulder Pitch) / L2 ($a_2$)** | `q2` | `Ry` | 0.30 | `[-2.0944, +2.0944]` | `[-120.0°, +120.0°]` | 2.50 | 8.00 | 30.0 | Nâng/hạ vai (pitch) quanh trục ngang ($+Y_0$ tại $q_1=0$) |
| **Joint 3 (Elbow Pitch) / L3 ($a_3$)** | `q3` | `Ry` | 0.25 | `[-2.6180, +2.6180]` | `[-150.0°, +150.0°]` | 3.00 | 10.00 | 18.0 | Gập/duỗi khuỷu tay (pitch) song song với khớp vai ($+Y_0$ tại $q_1=0$) |
| **Joint 4 (Camera/Wrist Roll) / L4 ($a_4$)** | `q4` | `Rx` | 0.15 | `[-3.1416, +3.1416]` | `[-180.0°, +180.0°]` | 4.00 | 15.00 | 8.0 | Xoay lăn camera (roll) quanh trục dọc khâu cuối (trục quang học $+X_0$ tại $q=0$) |

---

## 3. Nhiệm Vụ 1.2 — Thiết Lập Quy Ước Denavit–Hartenberg (Standard DH)

### 3.1. Phân biệt trục danh nghĩa (`Rz – Ry – Ry – Rx`) và trục cục bộ trong Standard DH
Dự án sử dụng **quy ước Denavit–Hartenberg tiêu chuẩn (Standard DH - Craig/Spong)**, trong đó mỗi phép biến đổi đồng nhất từ hệ tọa độ $\{i-1\}$ sang $\{i\}$ được định nghĩa bởi 4 tham số $(\theta_i, d_i, a_i, \alpha_i)$:

$$T_{i-1, i}(\theta_i, d_i, a_i, \alpha_i) = \text{Rot}_z(\theta_i)\,\text{Trans}_z(d_i)\,\text{Trans}_x(a_i)\,\text{Rot}_x(\alpha_i) = \begin{bmatrix} \cos\theta_i & -\sin\theta_i\cos\alpha_i & \sin\theta_i\sin\alpha_i & a_i\cos\theta_i \\ \sin\theta_i & \cos\theta_i\cos\alpha_i & -\cos\theta_i\sin\alpha_i & a_i\sin\theta_i \\ 0 & \sin\alpha_i & \cos\alpha_i & d_i \\ 0 & 0 & 0 & 1 \end{bmatrix}$$

Trong quy ước Standard DH, **mọi khớp quay chủ động thứ $i$ đều quay quanh trục cục bộ $z_{i-1}$**. Do đó, để biểu diễn chính xác kiến trúc danh nghĩa `Rz – Ry – Ry – Rx` mà không ép sai bảng DH:
1. **Tại đế $\{0\}$:** Trục $z_0 = [0, 0, 1]^T \equiv +Z_0$. Khớp 1 quay góc $\theta_1 = q_1$ quanh $z_0$ (**tương ứng `Rz` danh nghĩa**), dịch chuyển dọc $z_0$ đoạn $d_1 = 0.40\text{ m}$ lên vai $O_1$, sau đó xoay $\alpha_1 = -\pi/2$ quanh $x_1$. Nhờ $\sin(-\pi/2) = -1$, cột thứ ba của $R_{0,1}(0)$ trở thành $z_1 = [0, -\cos(0)\sin(-\pi/2), \cos(-\pi/2)]^T = [0, +1, 0]^T \equiv +Y_0$.
2. **Tại khớp vai $\{1\}$:** Vì trục cục bộ $z_1$ trùng khít với $+Y_0$ (khi $q_1=0$), phép quay $\theta_2 = q_2$ quanh $z_1$ chính là phép quay bàn tay phải quanh trục $+Y_0$ (**tương ứng `Ry` danh nghĩa**). Tịnh tiến dọc cánh tay trên $a_2 = 0.30\text{ m}$ với $\alpha_2 = 0$ giữ nguyên $z_2 \parallel z_1$.
3. **Tại khớp khuỷu $\{2\}$ và phép đổi hệ quy chiếu cố định tại cổ tay (`Bước 3a` & `Bước 3b`):**
   - Khớp 3 quay góc $\theta_3 = q_3$ quanh $z_2$ (**tương ứng `Ry` danh nghĩa**) và tịnh tiến dọc cẳng tay đoạn $a_3 = 0.25\text{ m}$ tới tâm cổ tay $O_3$ (hệ tọa độ trung gian $\{3'\}$ có trục $x_{3'}$ hướng dọc cẳng tay và $z_{3'} \parallel z_2$).
   - Tại tâm cổ tay $O_3$, khớp 4 là khớp **Roll (`Rx` danh nghĩa)** quay quanh chính trục dọc của cẳng tay ($x_{3'}$). Trong Standard DH, phép xoay $\alpha$ quanh trục $x$ chỉ có thể xoay trục $z$ trong mặt phẳng vuông góc với $x$, không thể đưa $z$ về trùng với $x$ nếu không đổi hướng trục $x$ trước. Do đó, đúng theo hướng dẫn của Mục 1.2 (*"Nếu quy ước DH tiêu chuẩn không biểu diễn trực tiếp thứ tự trục danh nghĩa theo cách mong muốn, hãy giải thích rõ mối quan hệ giữa trục khớp cục bộ và trục danh nghĩa; không được ép bảng DH sai để khớp tên gọi"*), ta đặt một bước chuyển hệ trục cố định độ dài bằng 0 tại cổ tay (`Bước 3b`: $\theta_{3b} = +\pi/2, d_{3b} = 0, a_{3b} = 0, \alpha_{3b} = +\pi/2$) để đưa trục cục bộ $z_3$ trùng khít với trục dọc cẳng tay ($+X_0$ khi $q = \mathbf{0}$).
4. **Tại khớp cổ tay $\{3\}$ đến tâm quang học Camera $\{4\}$ (`Bước 4`):**
   - Khớp 4 quay góc $\theta_4 = q_4$ quanh trục cục bộ $z_3$ (**tương ứng `Rx` danh nghĩa**) và dịch dọc theo trục $z_3$ đoạn $d_4 = a_4 = 0.15\text{ m}$ tới tâm quang học camera $O_4$.
5. **Ma trận đồng bộ khung công cụ chuẩn hóa $T_{4,\text{tool}}$:**
   - Tại khung cuối DH $\{4\}$, trục quang học là $+z_4$. Nhân thêm ma trận xoay hằng số $R_{4,\text{tool}} = \begin{bmatrix} 0 & 0 & -1 \\ 0 & 1 & 0 \\ 1 & 0 & 0 \end{bmatrix}$ ($\det R_{4,\text{tool}} = +1$) đưa khung $\{tool\}$ về trùng khít hướng với hệ gốc $\{0\}$ tại cấu hình chuẩn ($R_{\text{base,tool}}(\mathbf{0}) = I_3$).

### 3.2. Bảng tham số Standard DH (Trích xuất từ `results/wp1/tables/wp1_dh_table.csv`)

| Bước DH | Khâu / Phép biến đổi | Biến khớp | $\theta_i$ (rad) | $d_i$ (m) | $a_i$ (m) | $\alpha_i$ (rad) | $\alpha_i$ (độ) | Khớp chủ động | Giải thích hình học |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| **1** | Link 1 (Base Pedestal $\to$ Shoulder $\{1\}$) | `q1` (Nominal `Rz`) | `q1` | 0.40 | 0.00 | `-pi/2` | `-90.0°` | Có | Quay yaw quanh $z_0 = +Z_0$; dịch dọc $z_0$ đoạn $d_1 = 0.40\text{ m}$; xoay $\alpha_1 = -\pi/2$ để trục $z_1$ trùng $+Y_0$ (khi $q_1=0$) |
| **2** | Link 2 (Upper Arm: Shoulder $\{1\} \to$ Elbow $\{2\}$) | `q2` (Nominal `Ry`) | `q2` | 0.00 | 0.30 | `0` | `0.0°` | Có | Quay pitch vai quanh $z_1$ ($+Y_0$ khi $q_1=0$); tịnh tiến dọc cánh tay trên $a_2 = 0.30\text{ m}$; giữ $z_2 \parallel z_1$ |
| **3a** | Link 3 (Forearm: Elbow $\{2\} \to$ Wrist Center $\{3'\}$) | `q3` (Nominal `Ry`) | `q3` | 0.00 | 0.25 | `0` | `0.0°` | Có | Quay pitch khuỷu quanh $z_2$ ($+Y_0$ khi $q_1=q_2=0$); tịnh tiến dọc cẳng tay $a_3 = 0.25\text{ m}$ tới tâm cổ tay $O_3$ |
| **3b (Fixed)** | Wrist Axis Alignment ($\{3'\} \to \{3\}$) | Constant Offset | `+pi/2` | 0.00 | 0.00 | `+pi/2` | `+90.0°` | Cố định (Đổi trục cổ tay) | Phép đổi hệ tọa độ cố định tại cổ tay $O_3$ ($\theta = +\pi/2, \alpha = +\pi/2$) để trục khớp $z_3$ hướng dọc trục cẳng tay ($+X_0$ khi $q=0$) |
| **4** | Link 4 (Wrist Roll $\{3\} \to$ DH End Frame $\{4\}$) | `q4` (Nominal `Rx`) | `q4` | 0.15 | 0.00 | `0` | `0.0°` | Có | Quay roll camera quanh $z_3$ (trục `Rx` danh nghĩa); dịch dọc trục roll đoạn $d_4 = a_4 = 0.15\text{ m}$ tới tâm quang học camera |

---

## 4. Nhiệm Vụ 1.3 — Phương Trình Động Học Thuận (FK) Dạng Đóng

Đặt $c_1 = \cos q_1, s_1 = \sin q_1$, $c_2 = \cos q_2, s_2 = \sin q_2$, $c_{23} = \cos(q_2 + q_3), s_{23} = \sin(q_2 + q_3)$, và $c_4 = \cos q_4, s_4 = \sin q_4$. Nhân chuỗi ma trận biến đổi đồng nhất từ bảng DH (đã được kiểm chứng ký hiệu bằng `SymPy` trong `src/kinematics.py`):

$$T_{\text{base,tool}}(q) = T_{0,1}(q_1)\,T_{1,2}(q_2)\,T_{2,3'}(q_3)\,T_{3',3}\,T_{3,4}(q_4)\,T_{4,\text{tool}} = \begin{bmatrix} R_{\text{base,tool}}(q) & \mathbf{p}(q) \\ \mathbf{0}_{1\times 3} & 1 \end{bmatrix}$$

Trong đó:
1. **Tọa độ vị trí tâm quang học camera $\mathbf{p}(q) = [x, y, z]^T$ trong hệ gốc $\{0\}$:**
   $$\begin{aligned} x(q) &= \cos q_1 \left[ a_2 \cos q_2 + (a_3 + a_4)\cos(q_2 + q_3) \right] \\ y(q) &= \sin q_1 \left[ a_2 \cos q_2 + (a_3 + a_4)\cos(q_2 + q_3) \right] \\ z(q) &= d_1 - a_2 \sin q_2 - (a_3 + a_4)\sin(q_2 + q_3) \end{aligned}$$
   *(Nhận xét vật lý quan trọng: Vị trí tâm camera $\mathbf{p}(q)$ chỉ phụ thuộc vào 3 khớp đầu $(q_1, q_2, q_3)$ và hoàn toàn độc lập với góc xoay lăn $q_4$ của camera).*
2. **Ma trận quay của khung camera $R_{\text{base,tool}}(q) = \text{Rot}_z(q_1)\,\text{Rot}_y(q_2 + q_3)\,\text{Rot}_x(q_4)$:**
   $$R_{\text{base,tool}}(q) = \begin{bmatrix} c_1 c_{23} & -s_1 c_4 + c_1 s_{23} s_4 & s_1 s_4 + c_1 s_{23} c_4 \\ s_1 c_{23} & c_1 c_4 + s_1 s_{23} s_4 & -c_1 s_4 + s_1 s_{23} c_4 \\ -s_{23} & c_{23} s_4 & c_{23} c_4 \end{bmatrix}$$
3. **Vector đơn vị hướng nhìn camera (trục quang học $\mathbf{u}_{\text{view}} = +\mathbf{x}_{\text{tool}}$ — cột 1 của $R_{\text{base,tool}}$):**
   $$\mathbf{u}_{\text{view}}(q) = \begin{bmatrix} \cos q_1 \cos(q_2 + q_3) \\ \sin q_1 \cos(q_2 + q_3) \\ -\sin(q_2 + q_3) \end{bmatrix}$$

---

## 5. Nhiệm Vụ 1.4 — Biểu Diễn Hướng Camera & Phân Biệt Điểm Kỳ Dị Biểu Diễn Với Điểm Kỳ Dị Động Học

Trong `src/transforms.py` và `src/kinematics.py`, hướng của camera được biểu diễn đồng thời bằng 3 phương pháp:
1. **Ma trận quay trực chuẩn $R \in SO(3)$** (9 phần tử, 6 ràng buộc trực chuẩn).
2. **Góc Euler nội tại theo thứ tự Z–Y–X (`Yaw – Pitch – Roll`, $(\psi, \theta, \phi)$):** $R = \text{Rot}_z(\psi)\,\text{Rot}_y(\theta)\,\text{Rot}_x(\phi)$.
   - Với cánh tay 4R có $R = \text{Rot}_z(q_1)\,\text{Rot}_y(q_2 + q_3)\,\text{Rot}_x(q_4)$, khi $\cos(q_2 + q_3) > 0$, ba góc Euler Z–Y–X phản ánh trực tiếp tổng góc vật lý của cánh tay: $\psi = q_1$ (Yaw đế), $\theta = q_2 + q_3$ (tổng Pitch vai + khuỷu), và $\phi = q_4$ (Roll camera)!
3. **Quaternion đơn vị $\mathbf{q}_{\text{quat}} = [w, x, y, z]^T \in S^3$** ($w^2 + x^2 + y^2 + z^2 = 1, w \ge 0$).

### 5.1. Bảng kết quả khảo sát 3 tư thế đại diện (Trích xuất từ `results/wp1/tables/wp1_orientation_analysis.md`)

| Tư thế khảo sát | Góc khớp $q$ (rad) | Vị trí Camera $p$ (m) | Góc Euler Z–Y–X `[Yaw, Pitch, Roll]` (độ) | Quaternion đơn vị `[w, x, y, z]` | Trạng thái Gimbal Lock (Euler ZYX) | Sai số khôi phục $R$ (rad) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Pose A (`V2`)**<br>Tư thế nhìn chéo thông thường | `[0.1194, -1.3356, 1.9739, 0.2500]` | `[0.388, 0.047, 0.453]` | `[6.84°, 36.57°, 14.32°]` | `[0.94275, 0.09959, 0.31782, 0.01716]` | **Không** ($\cos\theta = 0.803 > 0$) | Euler: `1.39e-17`<br>Quat: `1.07e-16` |
| **Pose B (`V5`)**<br>Tư thế nhìn góc rộng + Roll $45^\circ$ | `[0.1853, -1.3951, 2.0508, 0.7854]` | `[0.363, 0.068, 0.451]` | `[10.62°, 37.57°, 45.00°]` | `[0.88232, 0.33322, 0.32974, -0.04178]` | **Không** ($\cos\theta = 0.793 > 0$) | Euler: `1.07e-16`<br>Quat: `7.44e-17` |
| **Pose C (`M3`)**<br>Tư thế vươn thẳng đứng lên trời | `[0.0000, -1.5708, 0.0000, 0.0000]` | `[0.000, 0.000, 1.100]` | `[0.00°, -90.00°, 0.00°]` | `[0.70711, 0.00000, -0.70711, 0.00000]` | **CÓ (Gimbal Lock tại $\theta = -90^\circ$)** | Euler: `6.12e-17`<br>Quat: `2.22e-16` |

### 5.2. Phân biệt rõ hai loại điểm kỳ dị
- **Điểm kỳ dị của biểu diễn hướng (*Representation Singularity / Gimbal Lock*):** Là sự suy biến thuần túy toán học của phép tham số hóa 3 thông số (như góc Euler Z–Y–X khi góc Pitch $\theta = \pm 90^\circ \iff \cos\theta = 0$, xảy ra tại `Pose C / M3` khi camera nhìn thẳng đứng lên $+Z_0$ hoặc xuống $-Z_0$). Khi đó, trục quay đầu tiên ($Z_0$) và trục quay thứ ba (trục Roll $X_{\text{tool}}$) trùng phương với nhau, nên từ ma trận $R$ chỉ xác định được tổng/hiệu $(q_1 \mp q_4)$ chứ không tách riêng được Yaw và Roll bằng hàm $\text{atan2}$ thông thường. Nếu chuyển sang dùng Ma trận quay $R$ hoặc Quaternion $[w, x, y, z]^T = [0.70711, 0, -0.70711, 0]^T$, kỳ dị biểu diễn này hoàn toàn biến mất.
- **Điểm kỳ dị động học của robot (*Kinematic Singularity*):** Là thuộc tính cơ học – hình học thực sự của cấu trúc cánh tay, xảy ra khi ma trận Jacobian hình học/nhiệm vụ $J(q)$ bị suy giảm hạng ($\text{rank}(J(q)) < m$ hoặc giá trị kỳ dị nhỏ nhất $\sigma_{\min}(J) \to 0$), làm robot mất khả năng tạo vận tốc tức thời theo một số hướng trong không gian tác vụ bất kể dùng cách biểu diễn hướng nào. Đối với cánh tay 4R `Rz–Ry–Ry–Rx`:
  1. **Kỳ dị duỗi thẳng / gập sát khuỷu (*Elbow Extension/Fold Singularity*):** Khi $\sin q_3 = 0$ ($q_3 = 0$ hoặc $q_3 = \pm\pi$), khâu $L_2$ và khâu $L_3 + L_4$ thẳng hàng, làm mất khả năng thay đổi bán kính vươn từ vai (xét ở góc nhìn `V6` với $q_3 = 0.06\text{ rad} \approx 3.44^\circ$).
  2. **Kỳ dị trục vai / đỉnh đầu (*Shoulder Overhead Singularity*):** Khi tâm camera hoặc tâm cổ tay nằm trên trục quay đế $Z_0$ ($r = a_2\cos q_2 + (a_3+a_4)\cos(q_2+q_3) = 0$), khớp $q_1$ không tạo ra được vận tốc tuyến tính ngang.

---

## 6. Nhiệm Vụ 1.5 — Mô Hình 3D & Bố Trí 6 Góc Nhìn Camera Quanh Vật Thể

Mô hình 3D đã được xây dựng đồng thời dưới dạng tệp chuẩn **`models/robot.urdf`** và mô hình lập trình 3D trong **`src/visualization.py`**. Sáu góc nhìn (`V1` – `V6`) được thiết kế bao quanh vật thể 3D tại $P_{\text{obj}} = [0.50, 0.00, 0.35]^T\text{ m}$, trong đó **`V6` là cấu hình cánh tay gần duỗi thẳng ($q_3 = 3.44^\circ$, độ vươn đạt $99.97\%$ tầm với tối đa)**:

| Mã góc nhìn | Mô tả góc nhìn | $q = [q_1, q_2, q_3, q_4]$ (rad) | Góc khuỷu $q_3$ (độ) | Vị trí Camera $p_{\text{cam}}$ (m) | Hướng nhìn $\mathbf{u}_{\text{view}}$ | Điểm ngắm trên vật thể (m) | Độ vươn từ vai (%) | Sai số hướng tia ngắm (°) | Gần kỳ dị |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- | ---: | ---: | :--- |
| **V1** | Nhìn từ trên cao chính diện (*Top-Down Central*) | `[0.0000, -1.4495, 2.0560, 0.0000]` | `117.80°` | `[0.365, 0.000, 0.470]` | `[0.822, 0.000, -0.570]` | `[0.480, 0.000, 0.390]` | `53.1%` | `2.95e-03°` | Không (Bình thường) |
| **V2** | Nhìn chéo bên trái phía trên (*Left-Side Oblique*) | `[0.1194, -1.3356, 1.9739, 0.2500]` | `113.10°` | `[0.388, 0.047, 0.453]` | `[0.797, 0.096, -0.596]` | `[0.500, 0.060, 0.370]` | `56.4%` | `6.32e-03°` | Không (Bình thường) |
| **V3** | Nhìn chéo bên phải phía trên (*Right-Side Oblique*) | `[-0.1194, -1.3356, 1.9739, -0.2500]` | `113.10°` | `[0.388, -0.047, 0.453]` | `[0.797, -0.096, -0.596]` | `[0.500, -0.060, 0.370]` | `56.4%` | `6.32e-03°` | Không (Bình thường) |
| **V4** | Nhìn góc thấp hướng lên (*Low-Angle Upward*) | `[0.0000, 1.5813, -2.0009, 0.0000]` | `-114.64°` | `[0.362, 0.000, 0.263]` | `[0.913, 0.000, 0.407]` | `[0.490, 0.000, 0.320]` | `55.3%` | `2.88e-03°` | Không (Bình thường) |
| **V5** | Nhìn góc rộng bên trái + Roll $45^\circ$ (*Wide Left + Rolled*) | `[0.1853, -1.3951, 2.0508, 0.7854]` | `117.50°` | `[0.363, 0.068, 0.451]` | `[0.779, 0.146, -0.610]` | `[0.480, 0.090, 0.360]` | `53.3%` | `1.77e-02°` | Không (Bình thường) |
| **V6** | Tư thế cánh tay gần duỗi thẳng (*Near-Extended View*) | `[0.0000, 0.0600, 0.0600, 0.0000]` | `3.44°` | `[0.697, 0.000, 0.334]` | `[0.993, 0.000, -0.120]` | `[0.750, 0.000, 0.327]` | `100.0%` | `7.23e-01°` | **CÓ (Gần duỗi thẳng)** |

---

## 7. Nhiệm Vụ 1.6 — Xác Minh Động Học Thuận (Kiểm Thử Chuẩn T1)

Để tuân thủ nghiêm ngặt quy tắc *"Không được chỉ kiểm tra hàm FK bằng chính hàm FK đó"*, hàm `forward_kinematics(q)` (xây dựng từ tích 5 ma trận Standard DH) được kiểm tra chéo với hàm độc lập `forward_kinematics_geometric(q)` (xây dựng trực tiếp từ chuỗi cộng vector hình học 3D và công thức lượng giác giải tích không dùng bảng DH) trên **25 cấu hình** (5 cấu hình giải thích thủ công `M1`–`M5` + 20 cấu hình ngẫu nhiên hợp lệ `R01`–`R20` với `seed = 42`).

### 7.1. Tổng hợp thống kê kiểm thử T1 (25/25 Cấu hình ĐẠT 100%)
- **Số cấu hình kiểm thử:** 25 cấu hình (5 cấu hình thủ công + 20 cấu hình ngẫu nhiên trong giới hạn khớp).
- **Sai số vị trí lớn nhất $\max \|p_{\text{DH}} - p_{\text{Geo}}\|_2$:** `2.248e-16 m` (trung bình `8.614e-17 m`).
- **Sai số góc quay trắc địa lớn nhất trên $SO(3)$:** `1.516e-16 rad`.
- **Sai số trực chuẩn lớn nhất $\max \|R^T R - I_3\|_F$:** `7.723e-16`.
- **Độ lệch định thức lớn nhất $\max |\det(R) - 1|$:** `4.441e-16`.
- **Toàn bộ dữ liệu chi tiết 25 cấu hình:** Xem trong `results/wp1/data/wp1_fk_verification_25cases.csv` và `results/wp1/tables/wp1_fk_verification_table.md`.


---

## 8. Mục VI (WP2 — 30%): Xây Dựng Ma Trận Jacobian & Kiểm Thử Sai Phân Hữu Hạn (Nhiệm Vụ 2.1)

### 8.1. Suy dẫn từng cột của Jacobian hình học $J_{\text{geom}}(q) \in \mathbb{R}^{6\times 4}$ trong hệ tọa độ gốc $\{0\}$
Xét cánh tay nối tiếp 4 khớp quay chủ động $q = [q_1, q_2, q_3, q_4]^T$. Ký hiệu $\mathbf{o}_{i-1}(q) \in \mathbb{R}^3$ là tọa độ gốc và $\mathbf{z}_{i-1}(q) \in \mathbb{R}^3$ là vector đơn vị dọc trục quay của khớp thứ $i \in \{1, 2, 3, 4\}$ biểu diễn trong hệ tọa độ gốc $\{0\}$, còn $\mathbf{p}_{\text{cam}}(q) = O_4(q)$ là tọa độ tâm quang học camera. Ma trận Jacobian hình học $6\times 4$ ánh xạ vận tốc khớp $\dot{q} \in \mathbb{R}^4$ sang vector vận tốc dài $\mathbf{v}_{\text{cam}} = \dot{\mathbf{p}}_{\text{cam}} \in \mathbb{R}^3$ và vận tốc góc $\boldsymbol{\omega}_{\text{cam}} \in \mathbb{R}^3$ của khung camera trong hệ gốc $\{0\}$:

$$\begin{bmatrix} \mathbf{v}_{\text{cam}} \\ \boldsymbol{\omega}_{\text{cam}} \end{bmatrix} = J_{\text{geom}}(q)\,\dot{q} = \begin{bmatrix} J_v(q) \\ J_\omega(q) \end{bmatrix} \dot{q}, \qquad J_{v,i}(q) = \mathbf{z}_{i-1}(q) \times \left(\mathbf{p}_{\text{cam}}(q) - \mathbf{o}_{i-1}(q)\right), \quad J_{\omega,i}(q) = \mathbf{z}_{i-1}(q)$$

Giải thích vật lý và biểu thức giải tích của từng cột $i = 1..4$ (đặt $L_{34} = a_3 + a_4 = 0.40\text{ m}$, $q_{23} = q_2 + q_3$, và bán kính hình chiếu ngang $r(q_2, q_3) = a_2\cos q_2 + L_{34}\cos q_{23}$):
1. **Cột 1 — Khớp đế $q_1$ (`Nominal Rz`):**
   - Trục quay $\mathbf{z}_0 = [0, 0, 1]^T$ đi qua $\mathbf{o}_0 = [0, 0, 0]^T$.
   - Thành phần vận tốc dài: $J_{v,1}(q) = \mathbf{z}_0 \times \mathbf{p}_{\text{cam}} = [-r\sin q_1,\; r\cos q_1,\; 0]^T$ (vuông góc với mặt phẳng chứa cánh tay, tạo chuyển động phương vị ngang).
   - Thành phần vận tốc góc: $J_{\omega,1}(q) = [0, 0, 1]^T$.
2. **Cột 2 — Khớp vai $q_2$ (`Nominal Ry`):**
   - Trục quay $\mathbf{z}_1 = [-\sin q_1, \cos q_1, 0]^T$ đi qua tâm vai $\mathbf{o}_1 = [0, 0, d_1]^T$.
   - Thành phần vận tốc dài: $J_{v,2}(q) = \mathbf{z}_1 \times (\mathbf{p}_{\text{cam}} - \mathbf{o}_1) = \left[-\cos q_1(a_2 s_2 + L_{34}s_{23}),\; -\sin q_1(a_2 s_2 + L_{34}s_{23}),\; -r\right]^T$.
   - Thành phần vận tốc góc: $J_{\omega,2}(q) = [-\sin q_1,\; \cos q_1,\; 0]^T$.
3. **Cột 3 — Khớp khuỷu $q_3$ (`Nominal Ry`):**
   - Trục quay $\mathbf{z}_2 = \mathbf{z}_1 = [-\sin q_1, \cos q_1, 0]^T$ đi qua tâm khuỷu $\mathbf{o}_2(q_1, q_2)$.
   - Thành phần vận tốc dài: $J_{v,3}(q) = \mathbf{z}_2 \times (\mathbf{p}_{\text{cam}} - \mathbf{o}_2) = \left[-L_{34}\cos q_1 \sin q_{23},\; -L_{34}\sin q_1 \sin q_{23},\; -L_{34}\cos q_{23}\right]^T$.
   - Thành phần vận tốc góc: $J_{\omega,3}(q) = [-\sin q_1,\; \cos q_1,\; 0]^T$.
4. **Cột 4 — Khớp cổ tay / Camera Roll $q_4$ (`Nominal Rx`):**
   - Trục quay $\mathbf{z}_3 = \mathbf{u}_{\text{view}}(q) = [\cos q_1\cos q_{23},\; \sin q_1\cos q_{23},\; -\sin q_{23}]^T$ đi qua tâm cổ tay $\mathbf{o}_3(q_1, q_2, q_3)$.
   - Vì vector từ cổ tay tới tâm camera $\mathbf{p}_{\text{cam}} - \mathbf{o}_3 = a_4\,\mathbf{z}_3$ **song song cùng phương với trục quay $\mathbf{z}_3$**, tích có hướng triệt tiêu hoàn toàn:
     $$J_{v,4}(q) = \mathbf{z}_3 \times (a_4\,\mathbf{z}_3) = \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix}, \qquad J_{\omega,4}(q) = \mathbf{z}_3 = \begin{bmatrix} \cos q_1\cos q_{23} \\ \sin q_1\cos q_{23} \\ -\sin q_{23} \end{bmatrix}$$
   - **Ý nghĩa cơ học:** Xoay khớp $q_4$ chỉ tạo vận tốc góc dọc theo trục quang học $\mathbf{u}_{\text{view}}$ (xoay cảm biến ảnh) mà hoàn toàn không làm dịch chuyển tâm quang học camera $\mathbf{p}_{\text{cam}}$.

Ngoài ra, dự án xây dựng thêm **Jacobian của vector đơn vị hướng nhìn camera** $\mathbf{u}_{\text{view}}(q)$:
$$\dot{\mathbf{u}}_{\text{view}} = \boldsymbol{\omega}_{\text{cam}} \times \mathbf{u}_{\text{view}} = -[\mathbf{u}_{\text{view}}(q)]_\times J_\omega(q)\,\dot{q} \implies J_{\text{view}}(q) = \frac{\partial \mathbf{u}_{\text{view}}(q)}{\partial q} = -[\mathbf{u}_{\text{view}}(q)]_\times J_\omega(q) \in \mathbb{R}^{3\times 4}$$
và **Jacobian nhiệm vụ khả thi $4\times 4$** cho vector nhiệm vụ $\mathbf{y}_{4\text{D}}(q) = [x(q), y(q), z(q), q_4]^T \in \mathbb{R}^4$:
$$J_{4\text{D}}(q) = \frac{\partial \mathbf{y}_{4\text{D}}(q)}{\partial q} = \begin{bmatrix} J_{\text{pos},3\times 3}(q_1, q_2, q_3) & \mathbf{0}_{3\times 1} \\ \mathbf{0}_{1\times 3} & 1 \end{bmatrix} \in \mathbb{R}^{4\times 4}$$

### 8.2. Kết quả kiểm thử Jacobian bằng Sai phân hữu hạn trung tâm (`verify_jacobian_finite_difference`)
Đối chiếu đạo hàm giải tích (`J_v`, `J_w`, `J_view`, `J_4d`) với xấp xỉ sai phân hữu hạn trung tâm bậc hai $\frac{f(q+\delta\mathbf{e}_i) - f(q-\delta\mathbf{e}_i)}{2\delta}$ ($\delta = 10^{-7}\text{ rad}$) trên **31 cấu hình** (5 cấu hình thủ công `M1`–`M5` + 6 góc nhìn `V1`–`V6` + 20 cấu hình ngẫu nhiên `R01`–`R20`, lưu tại `results/wp2/data/wp2_jacobian_fd_31cases.csv`):
- **Trạng thái kiểm thử:** **31/31 cấu hình ĐẠT (100% PASS)**.
- **Sai số tuyệt đối lớn nhất giữa $J_{\text{geom}}$ (tích có hướng) và công thức lượng giác dạng đóng:** `2.22e-16` (trùng khít tới giới hạn máy).
- **Sai số lớn nhất so với sai phân hữu hạn trên toàn bộ 31 cấu hình:**
  - $\max \|J_v - J_{v,\text{FD}}\|_\infty = 1.03 \times 10^{-9}\text{ m/rad}$.
  - $\max \|J_\omega - J_{\omega,\text{FD}}\|_\infty = 2.07 \times 10^{-9}\text{ rad/rad}$.
  - $\max \|J_{\text{view}} - J_{\text{view,FD}}\|_\infty = 2.08 \times 10^{-9}\text{ rad}^{-1}$.
  - $\max \|J_{4\text{D}} - J_{4\text{D,FD}}\|_\infty = 1.64 \times 10^{-9}$.

---

## 9. Nhiệm Vụ 2.2, 2.3 & 2.4 — Tham Số Hóa Nhiệm Vụ Camera 4-DOF, Tự Lập Trình IK Số (DLS / Pseudoinverse) & Kiểm Tra Chéo Giải Tích

### 9.1. Bản chất hình học 4-DOF và cách tham số hóa bài toán Camera nhìn vật thể (Nhiệm vụ 2.2)
Vì robot chỉ có **4 bậc tự do chủ động**, nó không thể điều khiển độc lập cả 6 thành phần vị trí $\mathbf{p} \in \mathbb{R}^3$ và hướng $R \in SO(3)$ bất kỳ:
- Phương trình hướng nhìn $\mathbf{u}_{\text{view}}(q) = [\cos q_1\cos(q_2+q_3),\; \sin q_1\cos(q_2+q_3),\; -\sin(q_2+q_3)]^T$ cho thấy góc phương vị của trục quang học luôn bằng góc đế $q_1$ (hoặc $q_1 + \pi$), tức **mặt phẳng ngắm của camera luôn đi qua trục thẳng đứng $Z_0$ của đế**, và trục quang học luôn nằm dọc theo khâu cuối $L_3 + L_4$ (độ dài $L_{34} = a_3 + a_4 = 0.40\text{ m}$ nối từ khớp khuỷu $O_2$ qua tâm camera $O_{\text{cam}}$).
- Do đó, khi yêu cầu camera ngắm chính tâm vào một điểm mục tiêu 3D trên vật thể $\mathbf{P}_{\text{target}} = [X_t, Y_t, Z_t]^T$ ở khoảng cách ngắm $D_{\text{view}} > 0$ với góc xoay cảm biến $q_{4,\text{des}}$, điểm mục tiêu $\mathbf{P}_{\text{target}}$ nằm thẳng hàng trên tia nối từ khớp khuỷu $O_2$ qua $O_{\text{cam}}$ với chiều dài hiệu dụng $L_{\text{eff}} = a_3 + a_4 + D_{\text{view}}$. Điều này định nghĩa một **bài toán nhiệm vụ 4-DOF hoàn toàn khả thi và nhất quán**, trong đó vị trí mong muốn $\mathbf{p}_{\text{des}}$ và vector hướng nhìn đơn vị $\mathbf{u}_{\text{des}} = \frac{\mathbf{P}_{\text{target}} - \mathbf{p}_{\text{des}}}{\|\mathbf{P}_{\text{target}} - \mathbf{p}_{\text{des}}\|_2}$ đạt sai số bằng 0 đồng thời!
- Trong `src/ik.py`, chúng tôi triển khai minh bạch cả 2 chế độ vector nhiệm vụ:
  1. **Chế độ 4D Thuần Vị trí + Roll (`task_mode = "4d_pos_roll"`):** Vector sai số $\mathbf{e}_{4\text{D}}(q) = [\mathbf{p}_{\text{des}} - \mathbf{p}(q);\; \text{wrap\_to\_pi}(q_{4,\text{des}} - q_4)] \in \mathbb{R}^4$ đi kèm Jacobian vuông $J_{4\text{D}}(q) \in \mathbb{R}^{4\times 4}$.
  2. **Chế độ Kết hợp Vị trí + Hướng nhìn + Roll có trọng số (`task_mode = "weighted_pos_view_roll"`):** Vector sai số $\mathbf{e}_{7\text{D}}(q) = [w_p(\mathbf{p}_{\text{des}} - \mathbf{p}(q));\; w_v(\mathbf{u}_{\text{des}} - \mathbf{u}_{\text{view}}(q));\; w_r\text{wrap\_to\_pi}(q_{4,\text{des}} - q_4)] \in \mathbb{R}^7$ với trọng số ưu tiên $(w_p, w_v, w_r) = (1.0, 0.35, 0.25)$ và Jacobian chữ nhật $J_{\text{task}}(q) = [w_p J_v;\; w_v J_{\text{view}};\; 0,0,0,w_r] \in \mathbb{R}^{7\times 4}$. Sự bổ sung thành phần đạo hàm hướng nhìn $w_v J_{\text{view}}(q)$ không chỉ định hướng trực tiếp trục quang học mà còn đóng vai trò chất điều hòa hình học (*geometric regularizer*) giúp thuật toán chọn đúng nhánh khuỷu tay và hội tụ cực nhanh ngay cả khi $\sin q_3 \to 0$!

### 9.2. Tự lập trình bộ giải IK số Damped Least Squares (DLS) và Pseudoinverse (Nhiệm vụ 2.3)
Trong `src/ik.py` (`solve_ik_numerical`), thuật toán lặp số học được tự phát triển 100% thông qua phân rã giá trị kỳ dị $J_{\text{task}}(q_k) = U \Sigma V^T = \sum_{i=1}^4 \sigma_i \mathbf{u}_i \mathbf{v}_i^T$:
- **Quy tắc cập nhật Damped Least Squares (DLS) thích nghi theo $\sigma_{\min}$:**
  $$\Delta q_{\text{DLS}} = J_{\text{task}}^T \left(J_{\text{task}} J_{\text{task}}^T + \lambda_{\text{eff}}^2 I\right)^{-1} \mathbf{e}(q_k) = \sum_{i=1}^4 \frac{\sigma_i}{\sigma_i^2 + \lambda_{\text{eff}}^2} \left(\mathbf{u}_i^T \mathbf{e}(q_k)\right) \mathbf{v}_i$$
  với hệ số giảm chấn thích nghi:
  $$\lambda_{\text{eff}}^2(\sigma_{\min}) = \begin{cases} \lambda_0^2 \left[1 - \left(\dfrac{\sigma_{\min}}{\sigma_{\text{thresh}}}\right)^2\right] + 10^{-8}, & \text{nếu } \sigma_{\min} < \sigma_{\text{thresh}} \\ 10^{-8}, & \text{nếu } \sigma_{\min} \ge \sigma_{\text{thresh}} \end{cases}$$
- **So sánh với Jacobian Pseudoinverse tiêu chuẩn (`PINV`):** $\Delta q_{\text{PINV}} = \sum_{\sigma_i > 10^{-10}} \frac{1}{\sigma_i} (\mathbf{u}_i^T \mathbf{e}) \mathbf{v}_i$. Khi $\sigma_{\min} \to 0$, hệ số $\frac{1}{\sigma_{\min}} \to \infty$ ở `PINV` làm bước nhảy khớp $\|\Delta q_{\text{PINV}}\|$ nổ tung (lên tới $73\text{ rad}$ tại $q_3 = 0.05^\circ$), trong khi hệ số lọc của `DLS` là $\frac{\sigma_{\min}}{\sigma_{\min}^2 + \lambda_{\text{eff}}^2} \to 0$ một cách trơn tru, giữ cho bước cập nhật khớp luôn bị chặn và ổn định.
- **Cơ chế an toàn tích hợp trong vòng lặp:** Giới hạn bước nhảy tối đa mỗi vòng $\|\Delta q\|_\infty \le 0.35\text{ rad}$, chiếu/kẹp biên giới hạn khớp $q_{\min} \le q_{k+1} \le q_{\max}$, dừng sớm khi đạt dung sai ($\|e_p\|_2 \le 10^{-6}\text{ m}$, $|e_{\text{roll}}| \le 10^{-5}\text{ rad}$) và tự động phát hiện mục tiêu không thể tiếp cận khi nghiệm đình trệ (`stagnation detection`).

### 9.3. Suy dẫn IK Giải tích Bài toán con 3-DOF + Roll để kiểm tra chéo (Nhiệm vụ 2.4)
Cho vị trí mục tiêu $\mathbf{p}_{\text{des}} = [x_d, y_d, z_d]^T$ và góc roll $q_{4,\text{des}}$ (`solve_ik_analytical_3dof_pos_and_roll` trong `src/ik.py`):
1. Góc đế $q_1$: $q_1 = \text{atan2}(y_d, x_d)$ (nhánh vươn phía trước $r = +\sqrt{x_d^2 + y_d^2}$) hoặc $q_1 = \text{atan2}(y_d, x_d) \pm \pi$ (nhánh vươn ngược qua đỉnh đầu $r = -\sqrt{x_d^2 + y_d^2}$).
2. Đặt $w = d_1 - z_d$. Định lý hàm số cosin cho tam giác vai – khuỷu – camera với 2 cạnh $a_2 = 0.30\text{ m}$ và $L_{34} = a_3 + a_4 = 0.40\text{ m}$:
   $$\cos q_3 = \frac{r^2 + w^2 - a_2^2 - L_{34}^2}{2\,a_2\,L_{34}}$$
   - **Điều kiện tồn tại nghiệm hình học:** $|\cos q_3| \le 1 \iff |a_2 - L_{34}| \le \sqrt{r^2 + w^2} \le a_2 + L_{34} \iff 0.10\text{ m} \le \|\mathbf{p}_{\text{des}} - O_1\|_2 \le 0.70\text{ m}$.
   - Với mỗi $|\cos q_3| \le 1$, tồn tại 2 nhánh khuỷu đối xứng: $\sin q_3 = \pm\sqrt{1 - \cos^2 q_3} \implies q_3 = \text{atan2}(\sin q_3, \cos q_3)$ và $q_2 = \text{atan2}(w, r) - \text{atan2}(L_{34}\sin q_3, a_2 + L_{34}\cos q_3)$, còn $q_4 = q_{4,\text{des}}$.
3. **Kết quả kiểm tra chéo trên toàn bộ 24 mục tiêu khả thi (`T01`–`T24`):** Nghiệm của bộ giải IK số tự phát triển trùng khít với nhánh nghiệm giải tích tương ứng với độ lệch chuẩn Euclid tối đa $\max \|q_{\text{num}} - q_{\text{ana}}\|_2 = 2.61 \times 10^{-5}\text{ rad}$ (và đạt tới $4.0 \times 10^{-10}\text{ rad}$ ở các cấu hình thường).

---

## 10. Nhiệm Vụ 2.5 (Kiểm Thử T3) — Phân Tích Điểm Kỳ Dị Bằng SVD, Hạng, Số Điều Kiện & Khả Năng Điều Khiển

### 10.1. Điều kiện toán học của các điểm kỳ dị động học trên robot 4R `Rz–Ry–Ry–Rx`
Từ cấu trúc tam giác khối trên của $J_{4\text{D}}(q)$, định thức của ma trận Jacobian nhiệm vụ $4\times 4$ và ma trận con định vị $3\times 3$ đã được chứng minh bằng `SymPy`:

$$\det\left(J_{4\text{D}}(q)\right) = \det\left(J_{\text{pos},3\times 3}(q)\right) = a_2\,(a_3 + a_4)\,\underbrace{\left[a_2\cos q_2 + (a_3 + a_4)\cos(q_2 + q_3)\right]}_{r(q_2, q_3)}\,\sin q_3$$

Do đó, ma trận Jacobian suy giảm hạng ($\sigma_{\min}(J_{4\text{D}}) = 0$) khi và chỉ khi xảy ra ít nhất một trong hai điều kiện hình học:
1. **Điểm kỳ dị duỗi thẳng hoặc gập sát khuỷu tay (*Elbow Extension / Fold Singularity*):** $\sin q_3 = 0 \iff q_3 = 0^\circ$ (cánh tay duỗi thẳng hoàn toàn như ở `M1`, đạt biên ngoài mặt cầu làm việc $D = 0.70\text{ m}$) hoặc $q_3 = \pm 180^\circ$ (gập sát vào trong $D = 0.10\text{ m}$, nằm ngoài giới hạn cơ khí $\pm 150^\circ$). Khi $q_3 \to 0$, hai cột $J_{v,2}$ và $J_{v,3}$ trở nên phụ thuộc tuyến tính ($J_{v,2} = \frac{a_2 + L_{34}}{L_{34}} J_{v,3}$), khiến robot **mất hoàn toàn khả năng tạo vận tốc dài dọc theo hướng bán kính vươn từ vai tới camera**.
2. **Điểm kỳ dị trục đế / vai (*Shoulder / Overhead Axis Singularity*):** $r(q_2, q_3) = a_2\cos q_2 + (a_3 + a_4)\cos(q_2 + q_3) = 0$ (tâm quang học camera nằm thẳng trên trục quay $Z_0$ của đế như ở `M3` hoặc gần trục đế ở `T24`/`S09`). Khi đó cột 1 của $J_v$ triệt tiêu ($J_{v,1} = [-r\sin q_1, r\cos q_1, 0]^T = \mathbf{0}$), khiến khớp quay đế $q_1$ không tạo ra được bất kỳ vận tốc dài nào cho tâm camera! Đặc biệt, tại tư thế vươn thẳng đứng `M3` ($q_2 = -90^\circ, q_3 = 0^\circ$), cả hai điều kiện $\sin q_3 = 0$ và $r = 0$ xảy ra đồng thời (**Kỳ dị kép**), làm hạng của $J_{4\text{D}}$ tụt xuống $\text{rank}(J_{4\text{D}}) = 2$!

### 10.2. Bảng phân tích định lượng SVD tại 12 cấu hình tiêu biểu (Trích xuất từ `results/wp2/tables/wp2_singularity_table.md`)

| Mã trường hợp | Mô tả tư thế | $q_3$ (độ) | $|\sin q_3|$ | Bán kính $r$ (m) | Các giá trị kỳ dị $J_{4\text{D}}$ $[\sigma_1, \sigma_2, \sigma_3, \sigma_4]$ | $\sigma_{\min}(J_{4\text{D}})$ | Hạng $\text{rank}(J_{4\text{D}})$ | Số điều kiện $\kappa(J_{4\text{D}})$ | Khả năng điều khiển $w(q)$ | Phân loại động học |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| **S01 (`V1`)** | Hoạt động bình thường (`V1`, Top-Down) | `117.80°` | 0.8846 | 0.3650 | `[1.000, 0.504, 0.365, 0.2108]` | `2.108e-01` | 4 | `4.7` | `3.874e-02` | **Bình thường (Well-Conditioned)** |
| **S02 (`V2`)** | Hoạt động bình thường (`V2`, Oblique Left) | `113.10°` | 0.9198 | 0.3912 | `[1.000, 0.520, 0.391, 0.2121]` | `2.121e-01` | 4 | `4.7` | `4.318e-02` | **Bình thường (Well-Conditioned)** |
| **S03 (`V4`)** | Hoạt động bình thường (`V4`, Elbow-Up) | `-114.64°` | 0.9089 | 0.3621 | `[1.000, 0.515, 0.362, 0.2119]` | `2.119e-01` | 4 | `4.7` | `3.950e-02` | **Bình thường (Well-Conditioned)** |
| **S04 (`M4`)** | Cấu hình chữ L vuông góc tối ưu | `-90.00°` | 1.0000 | 0.3000 | `[1.000, 0.609, 0.300, 0.1970]` | `1.970e-01` | 4 | `5.1` | `3.600e-02` | **Bình thường (Well-Conditioned)** |
| **S05 (`T19`)** | Gần duỗi thẳng nhẹ ($q_3 = +4.0^\circ$) | `4.00°` | 0.0698 | 0.6953 | `[1.000, 0.806, 0.695, 0.0104]` | `1.039e-02` | 4 | `96.3` | `5.821e-03` | **Gần điểm kỳ dị (Ill-Conditioned)** |
| **S06 (`V6`)** | Góc nhìn `V6` gần duỗi thẳng ($q_3 = +3.44^\circ$) | `3.44°` | 0.0600 | 0.6966 | `[1.000, 0.806, 0.697, 0.0089]` | `8.929e-03` | 4 | `112.0` | `5.012e-03` | **Gần điểm kỳ dị (Ill-Conditioned)** |
| **S07 (`T21`)** | Rất gần điểm kỳ dị duỗi thẳng ($q_3 = +1.0^\circ$) | `1.00°` | 0.0175 | 0.6983 | `[1.000, 0.806, 0.698, 0.0026]` | `2.598e-03` | 4 | `385.0` | `1.462e-03` | **Gần điểm kỳ dị (Ill-Conditioned)** |
| **S08 (`T23`)** | Sát biên kỳ dị duỗi thẳng ($q_3 = +0.4^\circ$) | `0.40°` | 0.0070 | 0.6993 | `[1.000, 0.806, 0.699, 0.0010]` | `1.039e-03` | 4 | `962.4` | `5.859e-04` | **Gần điểm kỳ dị (Ill-Conditioned)** |
| **S09 (`T24`)** | Gần trục kỳ dị vai $Z_0$ ($r = 0.0355\text{ m}, q_3=0$) | `0.00°` | 0.0000 | 0.0355 | `[1.000, 0.806, 0.036, 0.0000]` | `8.007e-18` | **3** | `inf` | `2.295e-19` | **Kỳ dị động học (Rank-Deficient)** |
| **S10 (`M1`)** | Kỳ dị duỗi thẳng hoàn toàn ($q_3 = 0^\circ$, Home) | `0.00°` | 0.0000 | 0.7000 | `[1.000, 0.806, 0.700, 0.0000]` | `2.288e-17` | **3** | `inf` | `1.292e-17` | **Kỳ dị động học (Rank-Deficient)** |
| **S11** | Kỳ dị gập sát khuỷu lý thuyết ($q_3 = 180^\circ$) | `180.00°` | 0.0000 | -0.1000 | `[1.000, 0.412, 0.100, 0.0000]` | `4.616e-17` | **3** | `inf` | `1.903e-18` | **Kỳ dị động học (Rank-Deficient)** |
| **S12 (`M3`)** | Kỳ dị kép: Duỗi thẳng + Trục $Z_0$ ($q_3=0^\circ, r=0$) | `0.00°` | 0.0000 | 0.0000 | `[1.000, 0.806, 0.000, 0.0000]` | `2.223e-18` | **2** | `inf` | `9.280e-35` | **Kỳ dị kép (Rank = 2)** |

---

## 11. Nhiệm Vụ 2.6 (Kiểm Thử T2) — Đánh Giá IK Trên 26 Mục Tiêu, Độ Nhạy Nghiệm Khởi Tạo & Trả Lời Định Lượng Câu Hỏi Kỹ Thuật Chủ Đề 8

### 11.1. Bảng so sánh tổng hợp giữa Vùng Hoạt Động Bình Thường và Vùng Gần Kỳ Dị (Trích xuất từ `results/wp2/tables/wp2_normal_vs_nearsingular_comparison.md`)

| Chỉ số đánh giá định lượng | Nhóm Bình thường (`Normal Workspace`) | Nhóm Gần kỳ dị (`Near-Singular Poses`) | Tỷ lệ thay đổi / Ý nghĩa kỹ thuật |
| :--- | :--- | :--- | :--- |
| **Số lượng mục tiêu kiểm thử** | **17 mục tiêu** (`T01`–`T05`, `T07`–`T18`) | **7 mục tiêu** (`T06=V6`, `T19`–`T24`) | Tổng cộng **24 mục tiêu có thể tiếp cận** (hội tụ **24/24 = 100%**) + **2 mục tiêu ngoài tầm với** (`U01`, `U02` được phát hiện chủ động 100%). |
| **Giá trị kỳ dị nhỏ nhất trung bình $\sigma_{\min}(J_{4\text{D}})$** | `0.1981` (nhỏ nhất: `0.1457`) | `0.0049` (nhỏ nhất: `1.40e-11` tại `T24`) | **Suy giảm $\approx 40.0\text{ lần}$** khi cánh tay tiến gần tư thế duỗi thẳng hoặc trục đế $Z_0$. |
| **Số điều kiện trung bình $\kappa(J_{4\text{D}}) = \sigma_{\max}/\sigma_{\min}$** | `5.10` | `317.0` (tăng tới `1924.7` ở $q_3=0.2^\circ$ và `>10^{10}` ở `T24`) | Ma trận Jacobian trở nên **kém điều kiện nghiêm trọng** (*ill-conditioned*) gần biên duỗi thẳng. |
| **Số vòng lặp trung bình — DLS 4D (Thuần Vị trí + Roll)** | `4.00 vòng` (`3–5 vòng`) | `91.0 vòng` (`27–150 vòng`) | **Tăng gấp $\approx 22.8\text{ lần}$** số vòng lặp do thành phần vận tốc hướng tâm bị suy biến $\propto \sin q_3$. |
| **Số vòng lặp trung bình — DLS Kết hợp Hướng nhìn ($J_v + J_{\text{view}}$)** | `3.53 vòng` (`3–4 vòng`) | `3.57 vòng` (`3–7 vòng`) | Bổ sung đạo hàm hướng nhìn $J_{\text{view}}$ giữ hạng đầy đủ cho góc tổng $(q_2+q_3)$, giúp **hội tụ chỉ sau 3–7 vòng ngay cả ở $q_3 = 0.4^\circ$**! |
| **Sai số vị trí cuối trung bình $\|\mathbf{p}_{\text{des}} - \mathbf{p}(q_{\text{sol}})\|_2$** | `2.92e-07 m` (max: `9.51e-07 m`) | `1.35e-07 m` (max: `7.74e-07 m`) | Đạt độ chính xác sub-micrometer (`< 1e-6 m`) với DLS kết hợp, nhưng tăng lên `1.04e-5 m` ở $q_3 = 0.05^\circ$ nếu chỉ dùng 4D thuần vị trí. |
| **Độ nhạy góc khớp $\|\Delta q\|$ cho mỗi `1 mm` dịch chuyển hướng tâm** | `0.28° – 0.51° / mm` (ở $q_3 = 45^\circ..90^\circ$) | `5.52° / mm` ($q_3=4^\circ$) $\to$ `22.06° / mm` ($q_3=1^\circ$) $\to$ `441.1° / mm` ($q_3=0.05^\circ$) | **Tăng gấp 20 đến 1500 lần!** Gần điểm kỳ dị duỗi thẳng, một dịch chuyển `1 mm` dọc hướng tâm làm khớp vai/khuỷu nhảy vọt và làm lệch góc ngắm camera từ `2.05°` tới `164.1°`! |

### 11.2. Bảng khảo sát định lượng khi quét góc khuỷu $q_3$ từ $90^\circ$ về sát điểm kỳ dị $0.05^\circ$ (`results/wp2/tables/wp2_singularity_sweep_table.md`)

| Góc khuỷu $q_3$ (°) | $\sin q_3$ | $\sigma_{\min}(J_{4\text{D}})$ | Số điều kiện $\kappa(J_{4\text{D}})$ | Khả năng điều khiển $w(q)$ | Biến thiên khớp $\|\Delta q\|$ cho `1 mm` hướng tâm (°) | Lệch hướng nhìn do `1 mm` hướng tâm (°) | Vòng lặp IK (DLS 4D Pos+Roll) | Sai số vị trí DLS 4D (m) | Vòng lặp IK (DLS Kết hợp Hướng nhìn) | Bước nhảy khớp thô cực đại PINV (rad) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **90.00°** | 1.00000 | `1.970e-01` | `5.1` | `4.482e-02` | `0.28°` | `0.086°` | 3 | `1.91e-07` | 3 | `1109.4` (từ $q_{3,0}=0.002$) |
| **60.00°** | 0.86603 | `1.457e-01` | `6.9` | `5.808e-02` | `0.39°` | `0.136°` | 3 | `7.58e-07` | 3 | `494.1` |
| **45.00°** | 0.70711 | `1.127e-01` | `8.9` | `5.324e-02` | `0.51°` | `0.182°` | 4 | `8.64e-11` | 3 | `266.8` |
| **30.00°** | 0.50000 | `7.670e-02` | `13.0` | `4.040e-02` | `0.75°` | `0.274°` | 4 | `1.09e-08` | 3 | `114.9` |
| **15.00°** | 0.25882 | `3.881e-02` | `25.8` | `2.153e-02` | `1.48°` | `0.547°` | 5 | `6.69e-08` | 3 | `49.0` |
| **8.00°** | 0.13917 | `2.076e-02` | `48.2` | `1.158e-02` | `2.76°` | `1.026°` | 10 | `9.64e-07` | 3 | `49.1` |
| **4.00°** | 0.06976 | `1.039e-02` | `96.3` | `5.781e-03` | `5.52°` | `2.052°` | 26 | `9.21e-07` | 3 | `58.0` |
| **2.00°** | 0.03490 | `5.195e-03` | `192.5` | `2.884e-03` | `11.03°` | `4.104°` | 73 | `9.46e-07` | 3 | `64.9` |
| **1.00°** | 0.01745 | `2.598e-03` | `385.0` | `1.440e-03` | `22.06°` | `8.207°` | 150 | `2.37e-06` | 3 | `68.9` |
| **0.50°** | 0.00873 | `1.299e-03` | `769.9` | `7.191e-04` | `44.11°` | `16.414°` | 150 | `7.54e-06` | 3 | `71.1` |
| **0.20°** | 0.00349 | `5.196e-04` | `1924.7` | `2.875e-04` | `110.28°` | `41.035°` | 150 | `9.95e-06` | 3 | `72.5` |
| **0.05°** | 0.00087 | `1.299e-04` | `7698.9` | `7.185e-05` | `441.11°` | `164.140°` | 150 | `1.04e-05` | 3 | `73.2` |

### 11.3. Câu trả lời trực tiếp dựa trên bằng chứng số học cho Câu hỏi Kỹ thuật của Chủ đề 8
> **Câu hỏi kỹ thuật:** *"Tư thế tay gần điểm kỳ dị ảnh hưởng như thế nào đến độ chính xác định vị camera và khả năng hội tụ số học của thuật toán IK?"*

Từ các phương trình giải tích và dữ liệu thực nghiệm trong bảng trên, ảnh hưởng của tư thế gần điểm kỳ dị duỗi thẳng ($q_3 \to 0^\circ$) được chứng minh định lượng qua 4 cơ chế cốt lõi:
1. **Suy giảm tuyến tính giá trị kỳ dị nhỏ nhất $\sigma_{\min}$ và bùng nổ số điều kiện $\kappa(J)$:**
   Khi góc khuỷu $q_3$ giảm từ $90^\circ$ xuống $4^\circ$, $1^\circ$ và $0.05^\circ$, giá trị kỳ dị nhỏ nhất $\sigma_{\min}(J_{4\text{D}})$ giảm tỷ lệ thuận với $|\sin q_3|$ từ `0.1970` xuống `0.0104`, `0.0026` và `0.00013` (giảm hơn **1500 lần**), kéo theo số điều kiện $\kappa(J_{4\text{D}})$ tăng vọt từ `5.1` lên `96.3`, `385.0` và `7698.9`.
2. **Phóng đại độ nhạy góc khớp và làm suy giảm nghiêm trọng độ chính xác hướng ngắm camera khi có sai số vị trí hướng tâm:**
   Gần điểm kỳ dị duỗi thẳng ($q_3 \approx 0$), biến thiên khoảng cách hướng tâm từ vai tới camera là $\Delta D \approx - \frac{a_2 L_{34}}{a_2 + L_{34}} q_3\,\Delta q_3 = -0.1714\,q_3\,\Delta q_3$. Do hệ số tỷ lệ chứa $q_3 \approx 0$, để dịch chuyển tâm camera thêm đúng `1 mm` theo phương hướng tâm:
   - Ở vùng làm việc bình thường ($q_3 = 90^\circ$), các khớp chỉ cần quay `0.28°`, làm hướng nhìn camera thay đổi đúng `0.086°`.
   - Ở góc nhìn gần duỗi thẳng `V6` ($q_3 = 3.44^\circ$) và `T19` ($q_3 = 4.0^\circ$), dịch chuyển `1 mm` hướng tâm đòi hỏi góc khớp phải quay tới **`5.52°`**, làm tia ngắm camera bị lệch **`2.05°`** (lệch tâm ngắm trên vật thể ở khoảng cách $15\text{ cm}$ tới `5.4 mm`).
   - Khi sát điểm kỳ dị ($q_3 = 1.0^\circ \to 0.2^\circ$), dịch chuyển `1 mm` hướng tâm đòi hỏi bước nhảy khớp **`22.06°` đến `110.28°`**, gây lệch góc ngắm camera từ **`8.21°` đến `41.04°`**, khiến camera mất khả năng giữ cố định hướng nhìn nếu chỉ điều khiển vị trí!
3. **Làm chậm tốc độ hội tụ bậc nhất và gây nhạy cảm với nghiệm khởi tạo (hiện tượng nhảy nhánh khuỷu tay):**
   - Trong bộ giải IK 4D thuần vị trí (`DLS 4D`), khi $\sigma_{\min} < \sigma_{\text{thresh}}$, hệ số giảm chấn $\lambda_{\text{eff}}$ phải kích hoạt để triệt tiêu bước nhảy vô cùng $1/\sigma_{\min}$. Hệ quả là tốc độ hội tụ chuyển từ bậc hai (Newton-Raphson, **3–4 vòng lặp** ở vùng thường) sang suy giảm tuyến tính rất chậm (**26 vòng** ở $q_3 = 4^\circ$, **73 vòng** ở $q_3 = 2^\circ$, và chạm ngưỡng **150 vòng** ở $q_3 \le 1^\circ$ với sai số vị trí dư `2.37e-6 m` – `1.04e-5 m`).
   - Phân tích độ nhạy nghiệm khởi tạo (`df_sens`, 40 lượt chạy trên 5 dự đoán `G1`–`G5`) cho thấy: nếu khởi tạo ở phía bên kia mặt phẳng kỳ dị $q_3 = 0$ (`G4: Ngược nhánh khuỷu`), bộ giải thuần vị trí dễ bị hút vào nhánh đối xứng $\pm q_3$ (đúng vị trí tâm camera $\mathbf{p}_{\text{des}}$ nhưng **lệch hướng nhìn quang học $\mathbf{u}_{\text{view}}$**!).
4. **Giải pháp khắc phục hiệu quả đã kiểm chứng trong dự án:**
   Bằng cách đưa trực tiếp thành phần sai số hướng nhìn $\mathbf{e}_{\text{view}} = \mathbf{u}_{\text{des}} - \mathbf{u}_{\text{view}}(q)$ cùng ma trận Jacobian trục quang học $J_{\text{view}}(q) = -[\mathbf{u}_{\text{view}}]_\times J_\omega(q)$ vào bộ giải **DLS kết hợp có trọng số (`weighted_pos_view_roll`)**, tổng góc pitch $(q_2 + q_3)$ được quan sát trực tiếp với giá trị kỳ dị không suy biến ($\sigma \approx 1$), giúp thuật toán hội tụ chính xác về đúng nhánh nghiệm chỉ sau **3–7 vòng lặp** trên toàn bộ 24/24 mục tiêu (kể cả ở $q_3 = 0.4^\circ$)!
