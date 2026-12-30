# Heatmap vùng hoạt động VĐV cầu lông

Bài tập cuối kỳ môn **Nhập môn Trí Tuệ Nhân Tạo** — Trường Đại học Công nghệ Kỹ thuật TP.HCM.

Hệ thống sử dụng kiến trúc nhận diện hai giai đoạn (**Two-Stage Detection**) để tạo bản đồ nhiệt vùng hoạt động của **1 vận động viên ở sân gần** (`Y: 6.70–13.40 m`) trong 10 phút thi đấu. Không sử dụng MediaPipe, OpenPose, YOLO hay trọng số pretrained.

- **Giai đoạn 1 (Phân vùng toàn thân — Full-body Region Detection):** Trừ nền trung vị theo thời gian trong không gian màu Lab ROI kết hợp khử bóng đổ, dùng đa giác nửa sân gần làm điểm neo bàn chân và mở rộng thành phần liên thông hướng lên trên (có trần chiều cao theo phối cảnh) để xác định vùng bounding box toàn thân VĐV (phương pháp xử lý ảnh cổ điển, không phải mạng học sâu AI Full-body Detector).
- **Giai đoạn 2 (Định vị điểm đặt chân):** Cắt ảnh vuông `128×128` (`CROP_MARGIN_SCALE = 1.24`, xác định qua đối chứng định lượng `1.05–1.48`) quanh vùng từ Giai đoạn 1 và đưa qua mạng CNN tự xây từ đầu với PyTorch (`NearFootSEResNet`, `505,017` tham số, `random init`) để dự đoán trung điểm hai bàn chân, sau đó chiếu **Homography đa đường BWF** (5/5 sân đạt `PASS`), lọc **Kalman 2D** có kiểm tra gia tốc và phân hoạch thời gian chính xác trên `[0, 600.0 s)` (`5` khoảng 2 phút).

**Đánh giá tách bạch theo từng tầng:**
- *Giai đoạn 1 (tỷ lệ thu nhận vùng ứng viên — Region Acceptance Rate, không thay thế cho IoU/F1 trên Ground Truth):* `2,888/3,000` mẫu (`96.27%`) trên video 10 phút Paris (`no_player=110`, `multi_blob=2`); `402/450` mẫu (`89.3%`) trên tập frame rời 5 giải đấu (`train=253`, `val=85`, `test=64`). Công cụ gán nhãn blind BBox toàn thân & đánh giá `IoU / Precision / Recall / F1 / Miss Rate`: `src/annotate_bbox_gui.py` và `src/evaluate_two_stage.py`.
- *Giai đoạn 2 (định vị bàn chân trên crop VĐV):* trên tập Test độc lập Paris (`n=64`, `auto_twofeet_midpoint`), `NearFootSEResNet` (`GroupNorm + TTA`) đạt `3.33 px` (`5.06 cm`, `PCK@10cm = 90.6%`, `PCK@20cm = 95.3%`) so với baseline đáy bbox `14.42 px` (`26.64 cm`); trên `58` mẫu duyệt qua điểm gợi ý trước mở rộng (`auto_prefill_confirmed`) đạt `3.67 px` (`6.32 cm`, `PCK@10cm = 79.3%`, `PCK@20cm = 94.8%`).
- *End-to-End (10 phút Paris):* `2,863/3,000` điểm hoạt động (`95.43%`, gồm `2,596` điểm tiếp xúc sàn đưa vào heatmap), `active + lost = 600.0 s`; tốc độ xử lý CPU `200.23 ms/frame` (`4.99 FPS`, RAM đỉnh `411.8 MB`).

- **Giảng viên hướng dẫn:** Thầy Bùi Hà Đức
- **Thành viên nhóm:** Huỳnh Hoàng Tuyên (`25134115`), Nguyễn Phước Vinh (`25134120`), Nguyễn Thanh Trường (`25134114`), Phạm Minh Trí (`25134112`)

![Minh họa từ khung hình video sang bản đồ nhiệt sân BWF](outputs/near_heatmap_overview.png)

*Kết quả thống kê 10 phút sân gần — trận Kunlavut Vitidsarn vs Shi Yu Qi (Paris), `active + lost = 600.0 s`.*

## Tài liệu nộp bài

- **Báo cáo PDF (≤ 10 trang):** [docs/Bao_Cao_Heatmap_Cau_Long.pdf](docs/Bao_Cao_Heatmap_Cau_Long.pdf) ([bản Word](docs/Bao_Cao_Heatmap_Cau_Long.docx))
- **Video demo (67 giây):** [outputs/demo_near_court.mp4](outputs/demo_near_court.mp4)
- **Model đã train:** [models/near_foot_cnn.pt](models/near_foot_cnn.pt) (~2 MB, PyTorch thuần)
- **Kết quả kiểm thử:** [outputs/scenario_tests/test_report.json](outputs/scenario_tests/test_report.json)
- **Biểu đồ phân tích:** [Heatmap & lưới 3×3](outputs/near_heatmap_panel.png) | [5 khoảng 2 phút](outputs/near_heatmap_2min_intervals.png) | [Bản đồ quỹ đạo](outputs/near_trajectory_map.png) | [Đường cong train (GN vs BN)](outputs/training_curves.png)

## Cách cài đặt & sử dụng

```bash
pip install -r requirements.txt

# Mở giao diện Desktop (chọn video, hiệu chuẩn sân, chạy phân tích, xem frame bật nhảy/mất dấu, xuất CSV/PNG/PDF/MP4)
python src/app_gui.py

# Hoặc chạy trực tiếp bằng dòng lệnh
python src/court_homography.py --video videos/match.mp4 --out-json configs/court_match.json
python src/run_near_heatmap.py --video videos/match.mp4 --duration-sec 600 --sample-fps 5

# Chạy bộ kiểm thử (8 Unit + 4 Artifact Validation + 5 End-to-End; hỗ trợ --require-e2e)
python tests/run_all_tests.py

# Gán nhãn Ground Truth blind (Full-body BBox + 2 bàn chân) và chạy kiểm chứng Two-Stage
python src/prepare_eval_frames.py --video videos/match.mp4
python src/annotate_bbox_gui.py
python src/evaluate_two_stage.py --video videos/match.mp4
```

- Không ghi cứng đường dẫn máy cá nhân; hỗ trợ biến môi trường `BADMINTON_WORK_DIR` (dữ liệu thô) và `BADMINTON_VIDEO_DIR` (thư mục video khi chạy E2E trên máy khác).
- Tự động dùng `CUDA` nếu có GPU, ngược lại chạy `CPU` (thực nghiệm trên Intel x86 CPU / PyTorch `2.16.0+cpu`, 10 phút video mất ~11,9 phút).
- Huấn luyện lại trên Google Colab GPU T4: [notebooks/train_near_foot_cnn_colab.ipynb](notebooks/train_near_foot_cnn_colab.ipynb).
