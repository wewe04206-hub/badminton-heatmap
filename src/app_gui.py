"""Giao dien Desktop toi gian (Tkinter) cho du an Badminton Heatmap (NearFootSEResNet).

Tinh nang (tat ca nut deu ket noi truc tiep voi ma nguon thuc):
    - Chon video & kiem tra thong so video
    - Hieu chuan san tu dong hoac thu cong (luu cau hinh rieng theo ten video)
    - Chon/kiem tra model (.pt) tren CPU/GPU
    - Chay phan tich trong luong nen (khong treo giao dien), co thanh tien trinh & nut Dung
    - Xem vi tri VDV truc tiep tren tung khung hinh video (keo thanh truot)
    - Xem cac loai ban do nhiet (Tong quan, Tong hop 10 phut, Luoi 3x3, Khoang 2 phut, Quy dao)
    - Xem bang thong ke 3x3, thoi gian hoat dong/mat dau, do bao phu, bat nhay, sai so Homography
    - Xuat tron goi CSV, hinh anh va bao cao PDF/Word ra thu muc nguoi dung chon
"""

from __future__ import annotations

import csv
import json
import shutil
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from config_utils import check_model_file, check_video_file, get_default_paths, get_video_config_path
from court_homography import (
    compute_homography,
    compute_median_background,
    detect_court_corners,
    draw_court_overlay,
    evaluate_bwf_checkpoints,
    load_court_config,
    refine_homography_with_checkpoints,
    save_court_config,
    select_corners_interactive,
    validate_homography,
)
from run_near_heatmap import export_analysis_pdf, run_analysis


class BadmintonHeatmapApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Badminton Heatmap — Phân tích VĐV sân gần")
        self.root.geometry("1220x740")
        self.root.minsize(1000, 620)
        self.root.configure(bg="#f1f5f9")

        self.defaults = get_default_paths()
        self.video_path: Path | None = None
        self.model_path: Path = self.defaults["default_model"]
        self.court_config_path: Path | None = None
        self.out_dir: Path = self.defaults["outputs"]
        self.timeline_rows: list[dict] = []
        self.summary_data: dict | None = None
        self.court_cfg: dict | None = None
        self.cap_preview: cv2.VideoCapture | None = None
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self._tk_video_img = None
        self._tk_hm_img = None

        self._setup_style()
        self._build_layout()
        self._refresh_model_status()
        self.load_existing_outputs()

    def _setup_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#f1f5f9")
        style.configure("Card.TFrame", background="#ffffff", relief="solid", borderwidth=1)
        style.configure("TLabel", background="#ffffff", foreground="#1e293b", font=("Segoe UI", 9))
        style.configure("Header.TLabel", background="#0f172a", foreground="#f8fafc", font=("Segoe UI", 12, "bold"))
        style.configure("Title.TLabel", background="#ffffff", foreground="#0f3a5b", font=("Segoe UI", 9, "bold"))
        style.configure("Muted.TLabel", background="#ffffff", foreground="#475569", font=("Segoe UI", 8))
        style.configure("TButton", font=("Segoe UI", 9), padding=5)
        style.configure("Primary.TButton", background="#0f3a5b", foreground="#ffffff", font=("Segoe UI", 9, "bold"), padding=6)
        style.map("Primary.TButton", background=[("active", "#1d4ed8"), ("disabled", "#94a3b8")])
        style.configure("TNotebook", background="#f1f5f9")
        style.configure("TNotebook.Tab", font=("Segoe UI", 9, "bold"), padding=(12, 6))

    def _build_layout(self) -> None:
        # Thanh tieu de tren cung (toi gian, sach se)
        bar = tk.Frame(self.root, bg="#0f172a", height=44)
        bar.pack(fill=tk.X, side=tk.TOP)
        bar.pack_propagate(False)
        ttk.Label(bar, text="  Badminton Heatmap  |  NearFootSEResNet (PyTorch, 0% Pretrained)", style="Header.TLabel").pack(side=tk.LEFT, padx=8)

        main = ttk.Frame(self.root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        # Cot trai: Bang dieu khien
        left = ttk.Frame(main, style="Card.TFrame", padding=10, width=320)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left.pack_propagate(False)

        ttk.Label(left, text="1. VIDEO ĐẦU VÀO", style="Title.TLabel").pack(anchor="w")
        self.lbl_video = ttk.Label(left, text="Chưa chọn video", style="Muted.TLabel", wraplength=290)
        self.lbl_video.pack(anchor="w", pady=(2, 4))
        row_v = ttk.Frame(left, style="Card.TFrame")
        row_v.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(row_v, text="Chọn video...", command=self.on_select_video).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        ttk.Button(row_v, text="Kiểm tra", command=self.on_check_video).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(3, 0))

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)
        ttk.Label(left, text="2. HIỆU CHUẨN SÂN BWF", style="Title.TLabel").pack(anchor="w")
        self.lbl_calib = ttk.Label(left, text="Chưa có cấu hình sân", style="Muted.TLabel", wraplength=290)
        self.lbl_calib.pack(anchor="w", pady=(2, 4))
        row_c = ttk.Frame(left, style="Card.TFrame")
        row_c.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(row_c, text="Tự động", command=lambda: self.on_calibrate(interactive=False)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        ttk.Button(row_c, text="Chấm tay", command=lambda: self.on_calibrate(interactive=True)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(3, 0))

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)
        ttk.Label(left, text="3. MÔ HÌNH & THAM SỐ", style="Title.TLabel").pack(anchor="w")
        self.lbl_model = ttk.Label(left, text="", style="Muted.TLabel", wraplength=290)
        self.lbl_model.pack(anchor="w", pady=(2, 4))
        ttk.Button(left, text="Chọn model (.pt)...", command=self.on_select_model).pack(fill=tk.X, pady=(0, 6))

        pf = ttk.Frame(left, style="Card.TFrame")
        pf.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(pf, text="Thời lượng (giây):").grid(row=0, column=0, sticky="w", pady=2)
        self.var_dur = tk.StringVar(value="600")
        ttk.Entry(pf, textvariable=self.var_dur, width=8).grid(row=0, column=1, sticky="e", pady=2)
        ttk.Label(pf, text="FPS lấy mẫu:").grid(row=1, column=0, sticky="w", pady=2)
        self.var_fps = tk.StringVar(value="5")
        ttk.Entry(pf, textvariable=self.var_fps, width=8).grid(row=1, column=1, sticky="e", pady=2)
        pf.columnconfigure(0, weight=1)

        self.var_demo = tk.BooleanVar(value=True)
        ttk.Checkbutton(left, text="Xuất video demo (< 2 phút)", variable=self.var_demo).pack(anchor="w", pady=(2, 6))

        row_r = ttk.Frame(left, style="Card.TFrame")
        row_r.pack(fill=tk.X, pady=(4, 6))
        self.btn_run = ttk.Button(row_r, text="Chạy phân tích", style="Primary.TButton", command=self.on_run_analysis)
        self.btn_run.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        self.btn_stop = ttk.Button(row_r, text="Dừng", command=self.on_stop_analysis, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(3, 0))

        self.progress = ttk.Progressbar(left, mode="determinate", maximum=100)
        self.progress.pack(fill=tk.X, pady=(2, 4))
        self.lbl_status = ttk.Label(left, text="Sẵn sàng.", style="Muted.TLabel", wraplength=290)
        self.lbl_status.pack(anchor="w", pady=(0, 6))

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)
        ttk.Label(left, text="4. XUẤT KẾT QUẢ", style="Title.TLabel").pack(anchor="w", pady=(0, 4))
        ttk.Button(left, text="Xuất CSV, ảnh & báo cáo...", command=self.on_export_bundle).pack(fill=tk.X, pady=(0, 4))
        ttk.Button(left, text="Tải lại kết quả hiện có", command=self.load_existing_outputs).pack(fill=tk.X)

        # Nhat ky gon o duoi cung cot trai
        ttk.Label(left, text="Nhật ký:", style="Muted.TLabel").pack(anchor="w", pady=(8, 2))
        self.txt_log = tk.Text(left, height=7, font=("Consolas", 8), bg="#f8fafc", fg="#1e293b", relief="solid", borderwidth=1)
        self.txt_log.pack(fill=tk.BOTH, expand=True)

        # Cot phai: 3 tab xem ket qua
        right = ttk.Notebook(main)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.notebook = right

        # Tab 1: Xem video & vi tri VDV
        self.tab_video = ttk.Frame(right, style="Card.TFrame", padding=8)
        right.add(self.tab_video, text="  Xem vị trí VĐV  ")
        self.lbl_video_canvas = tk.Label(self.tab_video, text="Chọn video để xem từng khung hình và tọa độ VĐV.", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 10))
        self.lbl_video_canvas.pack(fill=tk.BOTH, expand=True)
        ctrl = ttk.Frame(self.tab_video, style="Card.TFrame")
        ctrl.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(ctrl, text="◀ Trước", command=lambda: self._step_frame(-1)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(ctrl, text="Sau ▶", command=lambda: self._step_frame(1)).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(ctrl, text="Bật nhảy ▶", command=lambda: self._jump_next_state("airborne")).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(ctrl, text="Mất dấu ▶", command=lambda: self._jump_next_state("lost")).pack(side=tk.LEFT, padx=(0, 8))
        self.var_frame_idx = tk.IntVar(value=0)
        self.slider_frame = ttk.Scale(ctrl, from_=0, to=0, orient=tk.HORIZONTAL, command=self._on_slider_move)
        self.slider_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.lbl_frame_info = ttk.Label(ctrl, text="0 / 0", style="Muted.TLabel")
        self.lbl_frame_info.pack(side=tk.RIGHT)

        # Tab 2: Heatmap
        self.tab_hm = ttk.Frame(right, style="Card.TFrame", padding=8)
        right.add(self.tab_hm, text="  Bản đồ nhiệt  ")
        hm_top = ttk.Frame(self.tab_hm, style="Card.TFrame")
        hm_top.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(hm_top, text="Chọn biểu đồ:", style="Title.TLabel").pack(side=tk.LEFT, padx=(0, 8))
        self.hm_choices = {
            "Tổng quan (Khung → Heatmap)": "near_heatmap_overview.png",
            "Bản đồ nhiệt & Lưới 3×3": "near_heatmap_panel.png",
            "Heatmap sân xanh BWF thuần": "near_heatmap_bwf.png",
            "Theo từng khoảng 2 phút": "near_heatmap_2min_intervals.png",
            "Bản đồ quỹ đạo di chuyển": "near_trajectory_map.png",
            "Kiểm tra nhanh 8 mẫu (QA)": "qa_samples.jpg",
            "Đường cong huấn luyện (GN vs BN)": "training_curves.png",
            "Kiểm chứng hiệu chuẩn sân Paris": "court_calibration_paris.jpg",
        }
        self.var_hm = tk.StringVar(value=next(iter(self.hm_choices)))
        self.cb_hm = ttk.Combobox(hm_top, textvariable=self.var_hm, values=list(self.hm_choices.keys()), state="readonly", width=36)
        self.cb_hm.pack(side=tk.LEFT)
        self.cb_hm.bind("<<ComboboxSelected>>", lambda _e: self._render_selected_heatmap())
        self.lbl_hm_canvas = tk.Label(self.tab_hm, text="Chưa có ảnh biểu đồ.", bg="#f8fafc", fg="#475569", font=("Segoe UI", 10))
        self.lbl_hm_canvas.pack(fill=tk.BOTH, expand=True)

        # Tab 3: Thong ke
        self.tab_stats = ttk.Frame(right, style="Card.TFrame", padding=10)
        right.add(self.tab_stats, text="  Thống kê & Kiểm định  ")
        self.lbl_kpi = ttk.Label(self.tab_stats, text="Chưa có dữ liệu thống kê.", font=("Segoe UI", 10), justify=tk.LEFT)
        self.lbl_kpi.pack(anchor="w", pady=(0, 10))
        cols = ("zone", "count", "pct", "seconds")
        self.tree_zones = ttk.Treeview(self.tab_stats, columns=cols, show="headings", height=10)
        for c, h, w in (("zone", "Vùng sân gần (lưới 3×3)", 260), ("count", "Số mẫu", 90), ("pct", "Tỷ lệ (%)", 100), ("seconds", "Thời gian (s)", 120)):
            self.tree_zones.heading(c, text=h)
            self.tree_zones.column(c, width=w, anchor="w" if c == "zone" else "center")
        self.tree_zones.pack(fill=tk.X, pady=(0, 10))

        self.tree_int = ttk.Treeview(self.tab_stats, columns=("label", "pts", "act", "lost", "cov"), show="headings", height=6)
        for c, h, w in (("label", "Khoảng thời gian", 160), ("pts", "Mẫu hợp lệ", 100), ("act", "Hoạt động (s)", 110), ("lost", "Mất dấu (s)", 100), ("cov", "Bao phủ (%)", 100)):
            self.tree_int.heading(c, text=h)
            self.tree_int.column(c, width=w, anchor="center")
        self.tree_int.pack(fill=tk.X)

    def _log(self, msg: str) -> None:
        self.txt_log.insert(tk.END, msg + "\n")
        self.txt_log.see(tk.END)

    def _refresh_model_status(self) -> None:
        info = check_model_file(self.model_path)
        if info["ok"]:
            self.lbl_model.configure(
                text=f"{info['name']} | {info['norm_type'].upper()} | {info['size_mb']} MB | Thiết bị: {info['device'].upper()}",
                foreground="#0f766e",
            )
        else:
            self.lbl_model.configure(text=info["error"], foreground="#b91c1c")

    def on_select_video(self) -> None:
        p = filedialog.askopenfilename(title="Chọn video cầu lông", filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")])
        if not p:
            return
        self.video_path = Path(p)
        self.lbl_video.configure(text=self.video_path.name, foreground="#1e293b")
        cfg_p = get_video_config_path(self.defaults["configs"], self.video_path)
        if cfg_p.exists():
            self.court_config_path = cfg_p
            self.court_cfg = load_court_config(cfg_p)
            ev = self.court_cfg.get("bwf_checkpoint_eval", {})
            val = self.court_cfg.get("validation", {})
            self.lbl_calib.configure(text=f"Đã nạp: {cfg_p.name} | {val.get('status', 'OK')} | TB {ev.get('mean_error_px')} px", foreground="#0f766e")
        else:
            self.court_config_path = None
            self.court_cfg = None
            self.lbl_calib.configure(text="Chưa có hiệu chuẩn riêng cho video này.", foreground="#b45309")
        self._open_preview_video()
        self._log(f"Da chon video: {self.video_path.name}")

    def _open_preview_video(self) -> None:
        if self.cap_preview is not None:
            self.cap_preview.release()
            self.cap_preview = None
        if self.video_path and self.video_path.exists():
            self.cap_preview = cv2.VideoCapture(str(self.video_path))
            if self.timeline_rows:
                self.slider_frame.configure(to=max(0, len(self.timeline_rows) - 1))
                self._show_timeline_frame(0)
            else:
                total = int(self.cap_preview.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
                self.slider_frame.configure(to=max(0, total - 1))
                self._show_raw_frame(0)

    def on_check_video(self) -> None:
        if not self.video_path:
            messagebox.showwarning("Thiếu video", "Hãy chọn một file video trước.")
            return
        info = check_video_file(self.video_path)
        if not info["ok"]:
            messagebox.showerror("Lỗi video", info["error"])
            self._log(f"[LOI] {info['error']}")
            return
        msg = (
            f"Tên file: {info['name']}\n"
            f"Độ phân giải: {info['width']}×{info['height']}\n"
            f"FPS: {info['fps']} | Số frame: {info['frame_count']}\n"
            f"Thời lượng: {info['duration_sec']} giây\n"
            f"Codec: {info['codec']}"
        )
        if info["warnings"]:
            msg += "\n\nCảnh báo:\n- " + "\n- ".join(info["warnings"])
        messagebox.showinfo("Thông tin video", msg)
        self._log(f"[OK] Video {info['width']}x{info['height']} @ {info['fps']}fps, {info['duration_sec']}s")

    def on_select_model(self) -> None:
        p = filedialog.askopenfilename(title="Chọn file trọng số PyTorch", filetypes=[("PyTorch checkpoint", "*.pt *.pth"), ("All files", "*.*")])
        if not p:
            return
        self.model_path = Path(p)
        self._refresh_model_status()
        self._log(f"Da chon model: {self.model_path.name}")

    def on_calibrate(self, interactive: bool = False) -> None:
        if not self.video_path:
            messagebox.showwarning("Thiếu video", "Hãy chọn video trước khi hiệu chuẩn sân.")
            return
        try:
            self.lbl_status.configure(text="Đang tính ảnh nền trung vị...")
            self.root.update_idletasks()
            bg = compute_median_background(self.video_path, n_samples=25, max_duration_sec=120.0)
            if interactive:
                init_c = self.court_cfg["corners_px"] if self.court_cfg is not None else None
                corners = select_corners_interactive(bg, initial_corners=init_c)
                method, score = "interactive_gui", None
                court_type = self.court_cfg.get("court_type", "green") if self.court_cfg is not None else "auto"
            else:
                corners, score, court_type = detect_court_corners(bg)
                method = "auto_hough_bwf"
            corners, h_mat, h_inv, metrics, num_inliers = refine_homography_with_checkpoints(bg, corners)
            if num_inliers > 4:
                method = f"{method}+multipoint"
            val = validate_homography(h_mat, h_inv, corners, metrics)
            out_json = get_video_config_path(self.defaults["configs"], self.video_path)
            save_court_config(out_json, self.video_path, corners, h_mat, h_inv, metrics, court_type, score, method, validation=val, num_inliers=num_inliers)
            self.court_config_path = out_json
            self.court_cfg = load_court_config(out_json)
            self.lbl_calib.configure(
                text=f"{out_json.name} | {val['status']} | TB {metrics['mean_error_px']} px ({metrics['mean_error_cm']} cm)",
                foreground="#0f766e" if val["status"] == "PASS" else "#b45309",
            )
            self.lbl_status.configure(text="Hiệu chuẩn hoàn tất.")
            self._log(f"[OK] Hieu chuan {val['status']} ({metrics['mean_error_cm']} cm) -> {out_json.name}")
            if val["warnings"]:
                messagebox.showwarning("Cảnh báo hiệu chuẩn", "\n".join(val["warnings"]))
        except KeyboardInterrupt:
            self.lbl_status.configure(text="Đã hủy hiệu chuẩn.")
        except Exception as exc:
            messagebox.showerror("Lỗi hiệu chuẩn", str(exc))
            self._log(f"[LOI] Hieu chuan: {exc}")

    def on_run_analysis(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            return
        if not self.video_path:
            messagebox.showwarning("Thiếu video", "Hãy chọn video trước khi chạy phân tích.")
            return
        if not self.court_config_path or not self.court_config_path.exists():
            messagebox.showwarning("Chưa hiệu chuẩn sân", "Hãy bấm 'Tự động' hoặc 'Chấm tay' để hiệu chuẩn sân trước.")
            return
        try:
            dur = float(self.var_dur.get())
            fps = float(self.var_fps.get())
        except ValueError:
            messagebox.showerror("Tham số lỗi", "Thời lượng và FPS lấy mẫu phải là số hợp lệ.")
            return

        self.stop_event.clear()
        self.btn_run.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self.progress["value"] = 0
        self._log("Bat dau chay phan tich...")

        def _prog(frac: float, msg: str) -> None:
            self.root.after(0, lambda: (self.progress.configure(value=int(frac * 100)), self.lbl_status.configure(text=msg)))

        def _work() -> None:
            try:
                summary = run_analysis(
                    video_path=self.video_path,  # type: ignore[arg-type]
                    court_config_path=self.court_config_path,  # type: ignore[arg-type]
                    model_path=self.model_path,
                    out_dir=self.out_dir,
                    duration_sec=dur,
                    sample_fps=fps,
                    skip_demo=not self.var_demo.get(),
                    progress_cb=_prog,
                    stop_event=self.stop_event,
                )
                self.root.after(0, lambda: self._on_analysis_done(summary))
            except KeyboardInterrupt:
                self.root.after(0, lambda: self._on_analysis_stopped())
            except Exception as exc:
                self.root.after(0, lambda: self._on_analysis_error(str(exc)))

        self.worker_thread = threading.Thread(target=_work, daemon=True)
        self.worker_thread.start()

    def on_stop_analysis(self) -> None:
        self.stop_event.set()
        self.lbl_status.configure(text="Đang dừng tiến trình...")

    def _on_analysis_done(self, summary: dict) -> None:
        self.btn_run.configure(state=tk.NORMAL)
        self.btn_stop.configure(state=tk.DISABLED)
        self.progress["value"] = 100
        self._log(f"[OK] Xong! Hop le: {summary['valid_points']:,} | bao phu: {summary['coverage_pct']:.1f}% | {summary['runtime_sec']}s")
        self.load_existing_outputs()
        self.notebook.select(self.tab_hm)

    def _on_analysis_stopped(self) -> None:
        self.btn_run.configure(state=tk.NORMAL)
        self.btn_stop.configure(state=tk.DISABLED)
        self.lbl_status.configure(text="Tiến trình phân tích đã dừng.")
        self._log("[DUNG] Nguoi dung da huy.")

    def _on_analysis_error(self, err: str) -> None:
        self.btn_run.configure(state=tk.NORMAL)
        self.btn_stop.configure(state=tk.DISABLED)
        self.lbl_status.configure(text="Lỗi khi chạy phân tích.")
        self._log(f"[LOI] {err}")
        messagebox.showerror("Lỗi phân tích", err)

    def load_existing_outputs(self) -> None:
        csv_p = self.out_dir / "near_positions_10min.csv"
        sum_p = self.out_dir / "summary.json"
        if csv_p.exists():
            with csv_p.open("r", encoding="utf-8") as f:
                self.timeline_rows = list(csv.DictReader(f))
            if self.cap_preview is not None:
                self.slider_frame.configure(to=max(0, len(self.timeline_rows) - 1))
                self._show_timeline_frame(0)
        if sum_p.exists():
            self.summary_data = json.loads(sum_p.read_text(encoding="utf-8"))
            self._populate_stats_tab()
        self._render_selected_heatmap()

    def _populate_stats_tab(self) -> None:
        s = self.summary_data
        if not s:
            return
        hv = s.get("homography_validation", {})
        txt = (
            f"Video: {s.get('video_name')}   |   Xử lý: {s.get('runtime_sec', 0)}s   |   Homography: {hv.get('status', 'N/A')} (nửa sân gần: {hv.get('near_mean_error_cm', 'N/A')} cm)\n"
            f"Thời lượng: {s.get('analyzed_span_sec', 0):.1f}s = Hoạt động {s.get('active_time_sec', 0):.1f}s + Mất dấu {s.get('lost_time_sec', 0):.1f}s (bao phủ {s.get('coverage_pct', 0):.1f}%)\n"
            f"Tiếp đất: {s.get('ground_contact_time_sec', 0):.1f}s ({s.get('ground_contact_count', s.get('predicted_count', 0)):,})  ·  "
            f"Nội suy: {s.get('interpolated_time_sec', 0):.1f}s ({s.get('interpolated_count', 0)})  ·  "
            f"Bật nhảy: {s.get('airborne_time_sec', 0):.1f}s ({s.get('airborne_count', 0)} mẫu / {s.get('airborne_events_count', 0)} lần)  ·  "
            f"Không chắc: {s.get('uncertain_time_sec', 0):.1f}s ({s.get('uncertain_count', 0)})\n"
            f"Quãng đường: {s.get('total_distance_m', 0):.1f} m   |   Tốc độ TB: {s.get('mean_speed_mps', 0):.2f} m/s   |   Max lọc: {s.get('max_speed_mps_filtered', 'N/A')} m/s   |   TB: {s.get('mean_position_m', [0, 0])}"
        )
        self.lbl_kpi.configure(text=txt)

        for item in self.tree_zones.get_children():
            self.tree_zones.delete(item)
        for z in s.get("zone_3x3", []):
            self.tree_zones.insert("", tk.END, values=(z["zone"], z["count"], f"{z['pct']:.2f}%", f"{z['seconds']:.1f}"))

        for item in self.tree_int.get_children():
            self.tree_int.delete(item)
        for it in s.get("intervals_2min", []):
            self.tree_int.insert("", tk.END, values=(it["label"], it["valid_points"], f"{it['active_time_sec']:.1f}", f"{it['lost_time_sec']:.1f}", f"{it['coverage_pct']:.1f}%"))

    def _render_selected_heatmap(self) -> None:
        fname = self.hm_choices.get(self.var_hm.get(), "")
        img_p = self.out_dir / fname
        if not img_p.exists():
            self.lbl_hm_canvas.configure(image="", text=f"Chưa có file: {fname}")
            return
        im = Image.open(img_p).convert("RGB")
        im.thumbnail((840, 620), Image.Resampling.LANCZOS)
        self._tk_hm_img = ImageTk.PhotoImage(im)
        self.lbl_hm_canvas.configure(image=self._tk_hm_img, text="")

    def _jump_next_state(self, target_state: str) -> None:
        if not self.timeline_rows:
            return
        cur = int(round(self.slider_frame.get()))
        n = len(self.timeline_rows)
        for offset in range(1, n + 1):
            idx = (cur + offset) % n
            row = self.timeline_rows[idx]
            cs = row.get("contact_state", "")
            st = row.get("status", "")
            match = (cs == target_state) or (target_state == "airborne" and st == "predicted_airborne") or (target_state == "lost" and st.startswith("lost_"))
            if match:
                self.slider_frame.set(idx)
                self._show_timeline_frame(idx)
                return
        messagebox.showinfo("Không tìm thấy", f"Không có khung hình nào ở trạng thái '{target_state}'.")

    def _step_frame(self, delta: int) -> None:
        cur = int(round(self.slider_frame.get()))
        hi = int(round(float(self.slider_frame.cget("to"))))
        nxt = max(0, min(hi, cur + delta))
        self.slider_frame.set(nxt)
        self._on_slider_move(str(nxt))

    def _on_slider_move(self, val: str) -> None:
        idx = int(round(float(val)))
        if self.timeline_rows:
            self._show_timeline_frame(idx)
        else:
            self._show_raw_frame(idx)

    def _show_raw_frame(self, frame_idx: int) -> None:
        if self.cap_preview is None:
            return
        self.cap_preview.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self.cap_preview.read()
        if not ok:
            return
        if self.court_cfg is not None:
            frame = draw_court_overlay(frame, self.court_cfg["corners_px"], self.court_cfg["H_inv"])
        self._display_cv_frame(frame)
        self.lbl_frame_info.configure(text=f"Frame {frame_idx}")

    def _show_timeline_frame(self, row_idx: int) -> None:
        if self.cap_preview is None or not (0 <= row_idx < len(self.timeline_rows)):
            return
        row = self.timeline_rows[row_idx]
        f_idx = int(row["frame_idx"])
        self.cap_preview.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = self.cap_preview.read()
        if not ok:
            return
        if self.court_cfg is not None:
            frame = draw_court_overlay(frame, self.court_cfg["corners_px"], self.court_cfg["H_inv"])
        st = row.get("status", "")
        cs = row.get("contact_state", "")
        conf = row.get("confidence", "")
        if row.get("bbox_w", "") != "":
            bx, by, bw, bh = int(row["bbox_x"]), int(row["bbox_y"]), int(row["bbox_w"]), int(row["bbox_h"])
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (38, 38, 235), 2)
        if row.get("foot_u", "") != "":
            fx, fy = int(round(float(row["foot_u"]))), int(round(float(row["foot_v"])))
            if cs == "airborne" or st == "predicted_airborne":
                col = (0, 215, 255)
            elif cs == "uncertain" or st == "predicted_uncertain":
                col = (0, 140, 255)
            elif cs == "interpolated" or st == "interpolated":
                col = (255, 190, 50)
            else:
                col = (45, 220, 90)
            cv2.circle(frame, (fx, fy), 8, col, -1, cv2.LINE_AA)
            cv2.circle(frame, (fx, fy), 9, (255, 255, 255), 2, cv2.LINE_AA)
        badge = f"{cs or st} | conf={conf}" if conf != "" else f"{cs or st}"
        cv2.rectangle(frame, (8, 8), (min(frame.shape[1] - 8, 22 + len(badge) * 9), 36), (15, 23, 42), -1)
        cv2.putText(frame, badge, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (248, 250, 252), 1, cv2.LINE_AA)
        self._display_cv_frame(frame)
        self.lbl_frame_info.configure(text=f"{row_idx + 1}/{len(self.timeline_rows)} | t={row['time_sec']}s | {cs or st} | ({row.get('x_m','')}, {row.get('y_m','')})")

    def _display_cv_frame(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        im.thumbnail((840, 600), Image.Resampling.LANCZOS)
        self._tk_video_img = ImageTk.PhotoImage(im)
        self.lbl_video_canvas.configure(image=self._tk_video_img, text="")

    def on_export_bundle(self, target_dir: Path | None = None) -> int:
        if target_dir is None:
            chosen = filedialog.askdirectory(title="Chọn thư mục xuất CSV, hình ảnh & báo cáo")
            if not chosen:
                return 0
            target_dir = Path(chosen)
        target_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for p in list(self.out_dir.glob("*")) + list(self.defaults["docs"].glob("Bao_Cao_Heatmap_Cau_Long.*")):
            if p.is_file():
                shutil.copy2(p, target_dir / p.name)
                copied += 1
        if self.summary_data is not None:
            pdf_out = target_dir / "analysis_report.pdf"
            export_analysis_pdf(self.summary_data, self.out_dir, pdf_out)
            copied += 1
        self._log(f"[XUAT] Da sao chep/xuat {copied} file -> {target_dir}")
        if __name__ == "__main__":
            messagebox.showinfo("Xuất thành công", f"Đã xuất {copied} file kết quả (CSV, ảnh, video & báo cáo) tới:\n{target_dir}")
        return copied

    def destroy(self) -> None:
        if self.cap_preview is not None:
            self.cap_preview.release()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    app = BadmintonHeatmapApp(root)
    root.protocol("WM_DELETE_WINDOW", app.destroy)
    root.mainloop()


if __name__ == "__main__":
    main()
