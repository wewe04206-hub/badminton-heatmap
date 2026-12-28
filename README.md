# Heatmap vùng hoạt động VĐV cầu lông

Bài tập cuối kỳ môn **Nhập môn Trí Tuệ Nhân Tạo** — Trường Đại học Công nghệ Kỹ thuật TP.HCM.

Hệ thống tạo bản đồ nhiệt vùng hoạt động của **1 vận động viên ở sân gần** (`Y: 6.70–13.40 m`) trong 10 phút thi đấu bằng mạng CNN tự xây từ đầu với PyTorch (`NearFootSEResNet`, `505,017` tham số, `random init`), phép chiếu **Homography chuẩn BWF**, bộ lọc **Kalman 2D**, phát hiện **bật nhảy**, và thống kê theo **timestamp thực tế** (không tính thời gian mất dấu vào vùng hoạt động). Không dùng MediaPipe, OpenPose, YOLO hay trọng số pretrained.

- **Giảng viên hướng dẫn:** Thầy Bùi Hà Đức
- **Thành viên nhóm:** Huỳnh Hoàng Tuyên (`25134115`), Nguyễn Phước Vinh (`25134120`), Nguyễn Thanh Trường (`25134114`), Phạm Minh Trí (`25134112`)

![Minh họa từ khung hình video sang bản đồ nhiệt sân BWF](outputs/near_heatmap_overview.png)

*Kết quả thống kê 10 phút sân gần — trận Kunlavut Vitidsarn vs Shi Yu Qi (Paris).*

## Tài liệu nộp bài

- **Báo cáo PDF (≤ 10 trang):** [docs/Bao_Cao_Heatmap_Cau_Long.pdf](docs/Bao_Cao_Heatmap_Cau_Long.pdf) ([bản Word](docs/Bao_Cao_Heatmap_Cau_Long.docx))
- **Video demo (67 giây):** [outputs/demo_near_court.mp4](outputs/demo_near_court.mp4)
- **Model đã train:** [models/near_foot_cnn.pt](models/near_foot_cnn.pt) (~2 MB, PyTorch thuần)
- **Biểu đồ phân tích:** [Heatmap & lưới 3×3](outputs/near_heatmap_panel.png) | [Theo khoảng 2 phút](outputs/near_heatmap_2min_intervals.png) | [Bản đồ quỹ đạo](outputs/near_trajectory_map.png) | [Đường cong train (GN vs BN)](outputs/training_curves.png)

## Cách cài đặt & sử dụng

```bash
pip install -r requirements.txt

# Mở giao diện Desktop (chọn video, hiệu chuẩn sân, chạy phân tích, xem heatmap & xuất báo cáo)
python src/app_gui.py

# Hoặc chạy trực tiếp bằng dòng lệnh
python src/extract_frames.py --video videos/match.mp4 --out data/raw_frames/match --interval 2.2 --max-frames 95
python src/court_homography.py --video videos/match.mp4 --out-json configs/court_match.json
python src/run_near_heatmap.py --video videos/match.mp4 --duration-sec 600 --sample-fps 5

# Chạy bộ kiểm thử 9 tình huống
python tests/run_scenario_tests.py
```

- Tự động dùng `CUDA` nếu máy có GPU, ngược lại chạy `CPU`; không ghi cứng đường dẫn máy cá nhân (tùy chọn đặt biến môi trường `BADMINTON_WORK_DIR` nếu muốn lưu dữ liệu thô ở ổ khác).
- Huấn luyện lại trên Google Colab GPU T4: [notebooks/train_near_foot_cnn_colab.ipynb](notebooks/train_near_foot_cnn_colab.ipynb).
