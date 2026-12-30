# Bản đồ nhiệt vùng hoạt động vận động viên cầu lông (sân gần)

Bài tập cuối kỳ môn **Nhập môn Trí Tuệ Nhân Tạo** — Trường Đại học Công nghệ Kỹ thuật TP.HCM.

- **Giảng viên hướng dẫn:** Bùi Hà Đức
- **Nhóm thực hiện:** Huỳnh Hoàng Tuyên (`25134115`), Nguyễn Phước Vinh (`25134120`), Nguyễn Thanh Trường (`25134114`), Phạm Minh Trí (`25134112`)

![Minh họa chuyển đổi từ khung hình video sang bản đồ nhiệt sân BWF](outputs/near_heatmap_overview.png)

*Kết quả thống kê 10 phút sân gần trên trận Kunlavut Vitidsarn vs Shi Yu Qi (Paris), tổng thời lượng `active + lost = 600.0 s`.*

## Phạm vi và phương pháp

Hệ thống theo dõi một vận động viên đánh đơn ở nửa sân gần camera (`X: 0.00–6.10 m`, `Y: 6.70–13.40 m` theo kích thước sân đôi BWF `6.10 × 13.40 m`) và thống kê phân bố vị trí trong 10 phút thi đấu. Chương trình không sử dụng MediaPipe, OpenPose, MoveNet, YOLO hay trọng số pretrained.

Quy trình gồm hai giai đoạn chính kết hợp hiệu chuẩn phối cảnh:

1. **Hiệu chuẩn sân BWF (`src/court_homography.py`):** Dò 4 góc ngoài sân đôi và tinh chỉnh ma trận Homography trên các đường kẻ chuẩn BWF (5/5 sân đạt `PASS`, sai số trung bình nửa sân gần `1.93–3.41 cm`).
2. **Giai đoạn 1 — Phân vùng toàn thân cổ điển (`src/build_near_dataset.py`):** Trừ nền trung vị theo không gian màu Lab, khử bóng đổ, dùng đa giác nửa sân gần làm vùng neo bàn chân và mở rộng thành phần liên thông hướng lên trên theo giới hạn chiều cao phối cảnh để lấy hộp giới hạn toàn thân. Đây là bộ phân vùng xử lý ảnh cổ điển, không phải mạng học sâu AI Full-body Detector.
3. **Giai đoạn 2 — Định vị bàn chân (`src/foot_model.py`, `src/train_foot_model.py`):** Cắt ảnh vuông `128×128` quanh vùng từ Giai đoạn 1 (`CROP_MARGIN_SCALE = 1.24`) và đưa qua mạng CNN tự xây dựng bằng PyTorch (`NearFootSEResNet`, `505,017` tham số, khởi tạo ngẫu nhiên) để dự đoán trung điểm hai bàn chân.
4. **Theo dõi và thống kê (`src/run_near_heatmap.py`, `src/tracker_analytics.py`):** Chiếu tọa độ qua Homography, lọc Kalman 2D có kiểm tra gia tốc, tách trạng thái bật nhảy (`airborne`) và không chắc chắn (`uncertain`), nội suy các khoảng mất dấu ngắn và xuất bản đồ nhiệt KDE cùng bảng lưới 3×3 trên đúng `[0, 600.0 s)`.

## Tóm tắt kết quả thực nghiệm

- **Giai đoạn 1 (tỷ lệ thu nhận vùng ứng viên — Region Acceptance Rate):** `2,888/3,000` mẫu (`96.27%`) trên video 10 phút Paris (`no_player = 110`, `multi_blob = 2`); `402/450` mẫu (`89.3%`) trên tập khung hình rời 5 giải đấu (`train = 253`, `val = 85`, `test = 64`). Chỉ số này không thay thế cho độ chính xác phát hiện (`IoU / Precision / Recall / F1`) trên Ground Truth BBox thủ công.
- **Giai đoạn 2 (định vị bàn chân trên tập Test độc lập Paris):** Trên `64` mẫu nhãn tự động trung điểm hai chân (`auto_twofeet_midpoint`), `NearFootSEResNet (GroupNorm + TTA)` đạt `3.33 px` (`5.06 cm`, `PCK@10cm = 90.6%`, `PCK@20cm = 95.3%`), so với baseline đáy bbox `14.42 px` (`26.64 cm`). Trên `58` mẫu duyệt lại theo gợi ý sẵn (`auto_prefill_confirmed`) đạt `3.67 px` (`6.32 cm`, `PCK@10cm = 79.3%`, `PCK@20cm = 94.8%`).
- **End-to-End 10 phút Paris:** `2,863/3,000` điểm hoạt động (`95.43%`), trong đó `2,596` điểm tiếp xúc mặt sân (`86.53%`) đưa vào bản đồ nhiệt và lưới 3×3; `active (572.6 s) + lost (27.4 s) = 600.0 s`. Trên CPU (Intel x86, PyTorch `2.16.0+cpu`), tốc độ xử lý đạt `200.23 ms/frame` (`4.99 FPS`, RAM đỉnh `411.8 MB`; bản đo tiến trình độc lập 60s cho hai cấu hình pipeline xem trong [outputs/two_stage_verification.json](outputs/two_stage_verification.json)).

## Giới hạn hiện tại

- Chưa theo dõi vận động viên sân xa và chưa xử lý đổi sân giữa các ván.
- Giai đoạn 1 dựa trên trừ nền trung vị nên cần góc quay cố định.
- Đánh giá Giai đoạn 1 bằng `IoU / Precision / Recall / F1` trên 48 khung hình phân tầng (`prepare_eval_frames.py`) yêu cầu hoàn tất gán nhãn blind thủ công qua `src/annotate_bbox_gui.py`.

## Tài liệu và kết quả trong kho mã nguồn

- **Báo cáo PDF (đen trắng, <= 10 trang):** [docs/Bao_Cao_Heatmap_Cau_Long.pdf](docs/Bao_Cao_Heatmap_Cau_Long.pdf) ([bản Word](docs/Bao_Cao_Heatmap_Cau_Long.docx))
- **Video demo (67 giây):** [outputs/demo_near_court.mp4](outputs/demo_near_court.mp4)
- **Trọng số mô hình:** [models/near_foot_cnn.pt](models/near_foot_cnn.pt) (~2 MB)
- **Kết quả kiểm thử:** [outputs/scenario_tests/test_report.json](outputs/scenario_tests/test_report.json)
- **Biểu đồ phân tích:** [Heatmap và lưới 3×3](outputs/near_heatmap_panel.png) | [5 khoảng 2 phút](outputs/near_heatmap_2min_intervals.png) | [Bản đồ quỹ đạo](outputs/near_trajectory_map.png) | [Đường cong huấn luyện](outputs/training_curves.png) | [Thí nghiệm CROP_MARGIN_SCALE](outputs/crop_margin_ablation.png) | [So sánh pipeline cũ và mới](outputs/pipeline_old_vs_new_comparison.png)

## Cài đặt và sử dụng

```bash
pip install -r requirements.txt

# Giao diện Desktop (chọn video, hiệu chuẩn sân, chạy phân tích, xem khung hình và xuất kết quả)
python src/app_gui.py

# Chạy bằng dòng lệnh
python src/court_homography.py --video videos/match.mp4 --out-json configs/court_match.json
python src/run_near_heatmap.py --video videos/match.mp4 --duration-sec 600 --sample-fps 5

# Chạy bộ kiểm thử (8 Unit + 4 Artifact Validation + 5 End-to-End; thêm --require-e2e nếu bắt buộc đủ video)
python tests/run_all_tests.py

# Trích xuất khung đánh giá, gán nhãn blind (BBox toàn thân + 2 bàn chân) và chạy đối chiếu Two-Stage
python src/prepare_eval_frames.py --video videos/match.mp4
python src/annotate_bbox_gui.py
python src/evaluate_two_stage.py --video videos/match.mp4
```

Các đường dẫn dữ liệu trung gian và video hỗ trợ biến môi trường `BADMINTON_WORK_DIR` và `BADMINTON_VIDEO_DIR`. Chương trình tự động sử dụng CUDA nếu có GPU, ngược lại chạy trên CPU. Notebook huấn luyện lại trên Google Colab GPU T4 đặt tại [notebooks/train_near_foot_cnn_colab.ipynb](notebooks/train_near_foot_cnn_colab.ipynb).
