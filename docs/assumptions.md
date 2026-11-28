# Các Giả Định Kỹ Thuật và Cơ Sở Lựa Chọn Tham Số Mô Hình (`assumptions.md`)

Tài liệu này ghi rõ toàn bộ thông số cố định từ đề bài **Chủ đề 8 – Cánh tay định vị camera nhân hóa 4R** (*Anthropomorphic 4R Camera Positioning Arm*) và các tham số mô hình hợp lý được thiết lập theo đúng **Quy tắc 3.3 (Chủ động xử lý thiếu thông tin)** trong tài liệu hướng dẫn.

---

## 1. Thông Số Cố Định Từ Đề Bài (Nguồn ưu tiên cao nhất)

Theo Bảng cấu hình số 8 (*4R Camera Positioning Robot*) trong tài liệu hướng dẫn sinh viên (`Robotics_Mini_Project_Student.docx` và hình ảnh cấu hình 8):

1. **Chuỗi khớp danh nghĩa (Nominal Joint Sequence):** `Rz – Ry – Ry – Rx` (4 khớp quay chủ động: `q = [q1, q2, q3, q4]^T`).
   - `q1 (Rz)`: Khớp quay đế phương vị (*Base Yaw*) quanh trục thẳng đứng `Z0`.
   - `q2 (Ry)`: Khớp quay nâng/hạ vai (*Shoulder Pitch*) quanh trục ngang.
   - `q3 (Ry)`: Khớp quay gập/duỗi khuỷu tay (*Elbow Pitch*) song song với trục khớp vai.
   - `q4 (Rx)`: Khớp quay lăn cổ tay/camera (*Wrist/Camera Roll*) quanh trục dọc của khâu cuối (trục quang học của camera).
2. **Kích thước hình học các khâu (Link Parameters):**
   - Khâu 1 (`L1`): $d_1 = 0.40\text{ m}$ (Chiều cao từ tâm đế $O_0$ đến tâm khớp vai $O_1$ dọc trục $+Z_0$).
   - Khâu 2 (`L2`): $a_2 = 0.30\text{ m}$ (Chiều dài cánh tay trên từ vai $O_1$ đến khuỷu $O_2$).
   - Khâu 3 (`L3`): $a_3 = 0.25\text{ m}$ (Chiều dài cẳng tay từ khuỷu $O_2$ đến khớp cổ tay $O_3$).
   - Khâu 4 (`L4`): $a_4 = 0.15\text{ m}$ (Chiều dài cụm cổ tay – thân camera từ $O_3$ đến tâm quang học camera $O_{\text{cam}}$ dọc theo trục roll).
   - **Tầm với tối đa tính từ khớp vai $O_1$:** $R_{\max} = a_2 + a_3 + a_4 = 0.30 + 0.25 + 0.15 = 0.70\text{ m}$.

---

## 2. Các Giả Định Kỹ Thuật Được Đề Xuất và Ghi Chú Rõ Ràng

Vì đề bài chỉ quy định cấu trúc động học và chiều dài 4 khâu (`d1, a2, a3, a4`), các thông số dưới đây được thiết lập làm **tham số mô hình chuẩn hóa** và lưu tập trung duy nhất tại `config/robot_params.py`:

### 2.1. Quy ước tư thế chuẩn (Home Configuration `q = [0, 0, 0, 0]^T`)
- **Giả định:** Tại cấu hình chuẩn $q = [0, 0, 0, 0]^T$, cánh tay duỗi thẳng nằm ngang dọc theo chiều dương trục $+X_0$ của hệ tọa độ gốc $\{0\}$ ở độ cao $z = d_1 = 0.40\text{ m}$.
- **Cơ sở kỹ thuật:** Giúp đối chiếu trực tiếp các trục quay danh nghĩa `Rz – Ry – Ry – Rx` với các trục tọa độ của hệ gốc $\{0\}$ ($X_0$ hướng ra phía trước, $Y_0$ hướng sang trái, $Z_0$ hướng thẳng đứng lên trên theo quy tắc bàn tay phải). Khi đó tại $q = 0$:
  - Khớp 1 quay quanh $z_0 = +Z_0$ (`Rz`).
  - Khớp 2 và Khớp 3 quay quanh $z_1 = z_2 = -Y_0$ (ứng với $\alpha_1 = +90^\circ$ trong bảng Standard DH, chiều dương $q_2, q_3$ nâng cánh tay lên theo $+Z_0$).
  - Khớp 4 quay quanh $z_3 = +X_0$ (`Rx`).
  - Tâm quang học camera nằm tại $p(0) = [0.70, 0.00, 0.40]^T\text{ m}$, hướng nhìn camera (trục quang học $+x_{\text{tool}}$) trùng với $+X_0 = [1, 0, 0]^T$, và ma trận quay $R_{\text{base,tool}}(0) = I_3$.

### 2.2. Giới hạn góc khớp, vận tốc, gia tốc và mô-men truyền động
- **Giả định:**
  - Khớp 1 (`q1 - Base Yaw`): $[-180^\circ, +180^\circ]$ ($[-\pi, +\pi]\text{ rad}$), $\dot{q}_{1,\max} = 2.5\text{ rad/s}$, $\ddot{q}_{1,\max} = 8.0\text{ rad/s}^2$, $\tau_{1,\max} = 25.0\text{ N}\cdot\text{m}$.
  - Khớp 2 (`q2 - Shoulder Pitch`): $[-120^\circ, +120^\circ]$ ($[-2\pi/3, +2\pi/3]\text{ rad}$), $\dot{q}_{2,\max} = 2.5\text{ rad/s}$, $\ddot{q}_{2,\max} = 8.0\text{ rad/s}^2$, $\tau_{2,\max} = 30.0\text{ N}\cdot\text{m}$ (chịu tải trọng tĩnh lớn nhất do trọng lực của toàn bộ cánh tay).
  - Khớp 3 (`q3 - Elbow Pitch`): $[-150^\circ, +150^\circ]$ ($[-5\pi/6, +5\pi/6]\text{ rad}$), $\dot{q}_{3,\max} = 3.0\text{ rad/s}$, $\ddot{q}_{3,\max} = 10.0\text{ rad/s}^2$, $\tau_{3,\max} = 18.0\text{ N}\cdot\text{m}$ (tránh tự va chạm cơ khí khi gập khuỷu hoàn toàn ở $\pm 180^\circ$).
  - Khớp 4 (`q4 - Camera Roll`): $[-180^\circ, +180^\circ]$ ($[-\pi, +\pi]\text{ rad}$), $\dot{q}_{4,\max} = 4.0\text{ rad/s}$, $\ddot{q}_{4,\max} = 15.0\text{ rad/s}^2$, $\tau_{4,\max} = 8.0\text{ N}\cdot\text{m}$.
- **Cơ sở kỹ thuật:** Phù hợp với các cánh tay robot bàn thí nghiệm cỡ nhỏ tầm với $0.7\text{ m}$ mang cụm camera công nghiệp nhẹ ($\approx 0.5\text{ kg}$), vừa cho phép bao phủ bán cầu quan sát quanh vật thể vừa ngăn ngừa tự va chạm cơ học giữa khâu 2 và khâu 3.

### 2.3. Vị trí và kích thước vật thể quan sát 3D (Target Object)
- **Giả định:** Vật thể cần quan sát có tâm đặt tại $P_{\text{obj}} = [0.50, 0.00, 0.35]^T\text{ m}$ trong hệ tọa độ gốc $\{0\}$, kích thước khối bao $0.12 \times 0.12 \times 0.12\text{ m}$ (bán kính đặc trưng $r_{\text{obj}} = 0.08\text{ m}$).
- **Cơ sở kỹ thuật:** Khoảng cách từ khớp vai $O_1 = (0, 0, 0.40)\text{ m}$ đến tâm vật thể là $\sqrt{0.50^2 + 0.00^2 + (-0.05)^2} \approx 0.5025\text{ m} < R_{\max} = 0.70\text{ m}$. Vị trí này nằm hoàn toàn bên trong vùng làm việc thuận lợi của robot, cho phép cánh tay tiếp cận vật thể từ nhiều góc độ (trên cao xuống, chéo trái, chéo phải, từ dưới nhìn lên với cấu hình khuỷu thấp, góc rộng kèm xoay cảm biến, và một góc nhìn biên gần duỗi thẳng tại $x \approx 0.70\text{ m}$).

### 2.4. Khung tọa độ Camera / Tool (`{tool}` và `{4}`)
- **Giả định:**
  - Trong bảng **Standard DH** 4 hàng, trục khớp thứ 4 là $z_3$ hướng dọc theo trục dọc của cẳng tay và thân camera (với $O_2 \equiv O_3$ và $d_4 = a_3 + a_4 = 0.40\text{ m}$). Do đó ở khung cuối DH $\{4\}$, trục $z_4$ trùng với trục quang học (hướng nhìn) của camera.
  - Để thuận tiện trực quan hóa và đồng nhất khung tọa độ công cụ chuẩn hóa $\{tool\}$ tại cùng tâm quang học $O_{\text{cam}}$, dự án định nghĩa phép đổi hệ trục cố định $R_{4,\text{tool}}$, sao cho tại cấu hình chuẩn $q = 0$:
    - $+x_{\text{tool}} = +z_4$: Trục quang học (hướng nhìn thẳng của camera, dọc theo $+X_0$ khi $q=0$).
    - $+y_{\text{tool}} = -y_4$: Trục ngang sang trái của cảm biến ảnh (dọc theo $+Y_0$ khi $q=0$).
    - $+z_{\text{tool}} = +x_4$: Trục hướng lên trên của cảm biến ảnh (*camera up vector*, dọc theo $+Z_0$ khi $q=0$).
- **Cơ sở kỹ thuật:** Cách định nghĩa này bảo đảm cả hai tính chất: (1) Bảng DH chỉ gồm đúng 4 hàng tuân thủ nghiêm ngặt công thức Standard DH ($\theta_1=q_1, \alpha_1=+90^\circ$; $\theta_2=q_2, a_2=0.30$; $\theta_3=q_3+90^\circ, \alpha_3=+90^\circ$; $\theta_4=q_4, d_4=0.40$), và (2) Phép biến đổi tổng cộng $T_{\text{base,tool}}(q)$ đồng nhất tuyệt đối với tích chuỗi quay $T_{\text{nominal}}(q) = \text{Trans}_z(d_1)\text{Rot}_z(q_1)\text{Rot}_y(-q_2)\text{Trans}_x(a_2)\text{Rot}_y(-q_3)\text{Trans}_x(a_3+a_4)\text{Rot}_x(q_4)$.
