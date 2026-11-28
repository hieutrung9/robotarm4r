# Phân tích Biểu diễn Hướng Camera (Nhiệm vụ 1.4)

| Tư thế khảo sát | Góc khớp q (rad) | Vị trí Camera p (m) | Góc Euler Z-Y-X [Yaw, Pitch, Roll] (độ) | Quaternion đơn vị [w, x, y, z] | Trạng thái Gimbal Lock (Euler ZYX) | Sai số khôi phục R (rad) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Pose_A_Oblique_View_V2**<br>Tư thế nhìn chéo thông thường (không kỳ dị biểu diễn) | `[0.1194, -1.3356, 1.9739, 0.2500]` | `[0.388, 0.047, 0.453]` | `[6.84°, 36.57°, 14.32°]` | `[0.94275, 0.09959, 0.31782, 0.01716]` | **Không (cos(Pitch) > 0)** | `Euler: 1.39e-17, Quat: 1.07e-16` |
| **Pose_B_Rolled_View_V5**<br>Tư thế nhìn góc rộng có xoay cảm biến q4 = 45 độ | `[0.1853, -1.3951, 2.0508, 0.7854]` | `[0.363, 0.068, 0.451]` | `[10.62°, 37.57°, 45.00°]` | `[0.88232, 0.33322, 0.32974, -0.04178]` | **Không (cos(Pitch) > 0)** | `Euler: 1.07e-16, Quat: 7.44e-17` |
| **Pose_C_Gimbal_Lock_M3**<br>Tư thế vươn thẳng đứng (Pitch = -90 độ -> Kỳ dị biểu diễn Gimbal Lock của góc Euler ZYX) | `[0.0000, -1.5708, 0.0000, 0.0000]` | `[0.000, -0.000, 1.100]` | `[-0.00°, -90.00°, 0.00°]` | `[0.70711, 0.00000, -0.70711, 0.00000]` | **CÓ (Pitch = +90°, cos(Pitch)=0)** | `Euler: 6.12e-17, Quat: 2.22e-16` |
