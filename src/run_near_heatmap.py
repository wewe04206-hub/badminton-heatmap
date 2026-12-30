"""Suy luan nua san gan bang NearFootSEResNet (Flip-TTA) + Kalman 2D + Phat hien bat nhay
+ Noi suy che khuat ngan + Thong ke timestamp thuc te (khong cong thoi gian mat dau vao vung 3x3).

Xuat day du:
    - near_positions_10min.csv
    - near_heatmap_bwf.png
    - near_heatmap_overview.png
    - near_heatmap_panel.png
    - near_heatmap_2min_intervals.png
    - near_trajectory_map.png
    - qa_samples.jpg
    - summary.json
    - demo_near_court.mp4 (< 2 phut, tuy chon)
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
import torch

from build_near_dataset import (
    CROP_MARGIN_SCALE,
    CROP_SIZE,
    crop_square_with_pad,
    expand_full_body_player,
    extract_foreground_mask,
    find_near_player_blob,
    is_camera_cut,
)
from config_utils import check_model_file, check_video_file, find_ffmpeg, find_font, get_default_paths, get_video_config_path
from court_homography import (
    COURT_L,
    COURT_W,
    DOUBLE_BACK_INSET,
    HALF_L,
    SHORT_SERVICE_OFFSET,
    SINGLES_INSET,
    compute_median_background,
    detect_camera_shift,
    get_near_court_polygon_px,
    load_court_config,
    project_points,
    read_image,
    save_image,
)
from foot_model import NearFootSEResNet, build_5ch_input, predict_with_flip_tta_with_conf
from tracker_analytics import (
    NearCourtKalman2D,
    classify_uncertain_frames,
    compute_timestamp_analytics,
    detect_airborne_frames,
    interpolate_short_gaps,
)


def _load_font(bold: bool, size: int) -> ImageFont.FreeTypeFont:
    path = find_font(bold=bold)
    if path:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _fit_font(draw: ImageDraw.ImageDraw, text: str, bold: bool, max_size: int, max_width: int) -> ImageFont.FreeTypeFont:
    for sz in range(max_size, 11, -1):
        font = _load_font(bold, sz)
        bbox = draw.textbbox((0, 0), text, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            return font
    return _load_font(bold, 12)


def _draw_near_bwf_lines(ax, line_color: str = "#f8fafc", lw: float = 2.0, alpha: float = 0.96, net_color: str = "#fbbf24") -> None:
    """Ve vach ke nua san gan BWF (X: 0..6.10 m, Y: 6.70..13.40 m)."""
    y_net = HALF_L
    y_short = HALF_L + SHORT_SERVICE_OFFSET
    y_dback = COURT_L - DOUBLE_BACK_INSET
    y_end = COURT_L
    cx = COURT_W / 2.0

    for x in (0.0, SINGLES_INSET, COURT_W - SINGLES_INSET, COURT_W):
        ax.plot([x, x], [y_net, y_end], color=line_color, lw=lw, alpha=alpha, zorder=5)
    ax.plot([0, COURT_W], [y_net, y_net], color=net_color, lw=lw + 0.6, alpha=0.96, zorder=5)
    for y in (y_short, y_dback, y_end):
        ax.plot([0, COURT_W], [y, y], color=line_color, lw=lw, alpha=alpha, zorder=5)
    ax.plot([cx, cx], [y_short, y_end], color=line_color, lw=lw, alpha=alpha, zorder=5)


def _build_reference_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "badminton_ref_heat",
        [
            (0.00, "#1e66a0"),
            (0.22, "#249ea8"),
            (0.45, "#78be52"),
            (0.66, "#c4bd2e"),
            (0.84, "#d9821e"),
            (1.00, "#b83c18"),
        ],
    )


def _compute_fine_kde(
    xs_m: np.ndarray,
    ys_m: np.ndarray,
    weights: np.ndarray | None = None,
    res: int = 200,
    sigma_m: float = 0.11,
    gamma: float = 0.42,
) -> np.ndarray:
    gw = int(round(COURT_W * res))
    gh = int(round(HALF_L * res))
    hist = np.zeros((gh, gw), dtype=np.float64)
    if len(xs_m) == 0:
        return hist
    gx = np.clip((xs_m * res).astype(int), 0, gw - 1)
    gy = np.clip(((ys_m - HALF_L) * res).astype(int), 0, gh - 1)
    w_arr = np.ones(len(xs_m), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    np.add.at(hist, (gy, gx), w_arr)
    density = gaussian_filter(hist, sigma=sigma_m * res)
    dmax = float(density.max()) if density.max() > 0 else 1.0
    return np.power(np.clip(density / dmax, 0.0, 1.0), gamma)


def render_pure_bwf_heatmap(
    xs_m: np.ndarray,
    ys_m: np.ndarray,
    out_path: Path,
    weights: np.ndarray | None = None,
    sigma_m: float = 0.11,
    gamma: float = 0.42,
    cutoff: float = 0.11,
) -> None:
    cmap = _build_reference_cmap()
    norm_d = _compute_fine_kde(xs_m, ys_m, weights=weights, res=200, sigma_m=sigma_m, gamma=gamma)
    masked_d = np.ma.masked_where(norm_d < cutoff, norm_d)

    fig, ax = plt.subplots(figsize=(5.6, 6.0), dpi=180)
    fig.patch.set_facecolor("#427952")
    ax.set_facecolor("#427952")
    ax.imshow(
        masked_d,
        extent=[0.0, COURT_W, COURT_L, HALF_L],
        origin="upper",
        cmap=cmap,
        vmin=cutoff,
        vmax=1.0,
        alpha=0.92,
        interpolation="bilinear",
        zorder=2,
    )
    _draw_near_bwf_lines(ax, line_color="#f8fafc", lw=2.2, net_color="#f8fafc")
    ax.set_xlim(-0.08, COURT_W + 0.08)
    ax.set_ylim(COURT_L + 0.08, HALF_L - 0.08)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="#427952", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def render_overview_diagram(
    video_path: Path,
    timeline: list[dict],
    heatmap_bwf_path: Path,
    out_path: Path,
    target_sec: float = 24.0,
) -> None:
    valid_rows = [r for r in timeline if r["status"].startswith("predicted") and r["bbox_w"] != ""]
    if not valid_rows:
        return
    chosen = None
    for r in valid_rows:
        t = float(r["time_sec"])
        if target_sec <= t <= target_sec + 18.0 and 1.2 <= float(r["x_m"]) <= 4.9 and 8.5 <= float(r["y_m"]) <= 12.2:
            chosen = r
            break
    if chosen is None:
        chosen = valid_rows[min(len(valid_rows) - 1, len(valid_rows) // 6)]

    cap = cv2.VideoCapture(str(video_path))
    want_f = int(chosen["frame_idx"])
    frame = None
    idx = 0
    try:
        while idx <= want_f:
            if not cap.grab():
                break
            if idx == want_f:
                ok, frame = cap.retrieve()
                if not ok:
                    frame = None
                break
            idx += 1
    finally:
        cap.release()
    if frame is None:
        return

    bx, by, bw, bh = int(chosen["bbox_x"]), int(chosen["bbox_y"]), int(chosen["bbox_w"]), int(chosen["bbox_h"])
    fx, fy = int(round(float(chosen["foot_u"]))), int(round(float(chosen["foot_v"])))
    pad_top = int(bh * 0.03)
    pad_side = int(bw * 0.05)
    cv2.rectangle(
        frame,
        (max(0, bx - pad_side), max(0, by - pad_top)),
        (min(frame.shape[1] - 1, bx + bw + pad_side), min(frame.shape[0] - 1, by + bh + 4)),
        (38, 38, 235),
        3,
    )
    cv2.circle(frame, (fx, fy), 8, (45, 220, 90), -1, cv2.LINE_AA)
    cv2.circle(frame, (fx, fy), 9, (255, 255, 255), 2, cv2.LINE_AA)

    h_f, w_f = frame.shape[:2]
    crop_frame = frame[int(h_f * 0.14):int(h_f * 0.99), int(w_f * 0.11):int(w_f * 0.89)]
    left_img = Image.fromarray(cv2.cvtColor(crop_frame, cv2.COLOR_BGR2RGB))
    right_img = Image.open(heatmap_bwf_path).convert("RGB")

    target_h = 520
    left_w = int(round(left_img.width * (target_h / left_img.height)))
    right_w = int(round(right_img.width * (target_h / right_img.height)))
    left_img = left_img.resize((left_w, target_h), Image.Resampling.LANCZOS)
    right_img = right_img.resize((right_w, target_h), Image.Resampling.LANCZOS)

    pad_x, pad_y, arrow_gap = 36, 32, 148
    canvas_w = pad_x * 2 + left_w + arrow_gap + right_w
    canvas_h = pad_y * 2 + target_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    canvas.paste(left_img, (pad_x, pad_y))
    canvas.paste(right_img, (pad_x + left_w + arrow_gap, pad_y))

    ax0 = pad_x + left_w + 26
    ax1 = pad_x + left_w + arrow_gap - 26
    ay = pad_y + target_h // 2
    head_len, shaft_h, head_h = 28, 10, 24
    poly = [
        (ax0, ay - shaft_h),
        (ax1 - head_len, ay - shaft_h),
        (ax1 - head_len, ay - head_h),
        (ax1, ay),
        (ax1 - head_len, ay + head_h),
        (ax1 - head_len, ay + shaft_h),
        (ax0, ay + shaft_h),
    ]
    draw.polygon(poly, fill=(68, 114, 196), outline=(47, 85, 151))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=95)


def render_heatmap_panel(
    xs_m: np.ndarray,
    ys_m: np.ndarray,
    zone_table: list[dict],
    stats: dict,
    out_path: Path,
    weights: np.ndarray | None = None,
    title: str = "Bản đồ nhiệt & Thống kê 3×3 VĐV sân gần (tiếp xúc mặt sân)",
) -> None:
    plt.rcParams["font.family"] = "Segoe UI"
    cmap = _build_reference_cmap()
    norm_d = _compute_fine_kde(xs_m, ys_m, weights=weights, res=200, sigma_m=0.11, gamma=0.42)
    masked_d = np.ma.masked_where(norm_d < 0.11, norm_d)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 6.2), dpi=160, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("#0f172a")

    ax1.set_facecolor("#427952")
    im = ax1.imshow(
        masked_d,
        extent=[0.0, COURT_W, COURT_L, HALF_L],
        origin="upper",
        cmap=cmap,
        vmin=0.11,
        vmax=1.0,
        alpha=0.92,
        interpolation="bilinear",
        zorder=2,
    )
    _draw_near_bwf_lines(ax1)
    if len(xs_m) > 0:
        mean_x, mean_y = float(np.mean(xs_m)), float(np.mean(ys_m))
        ax1.scatter([mean_x], [mean_y], marker="x", s=120, linewidths=2.5, color="#ffffff", zorder=6)
        ax1.text(
            mean_x,
            mean_y - 0.25,
            f"TB ({mean_x:.2f}m, {mean_y:.2f}m)",
            color="white",
            fontsize=8.2,
            fontweight="bold",
            ha="center",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#0f172a", "alpha": 0.78, "edgecolor": "none"},
            zorder=7,
        )
    ax1.set_xlim(-0.15, COURT_W + 0.15)
    ax1.set_ylim(COURT_L + 0.18, HALF_L - 0.18)
    ax1.set_aspect("equal")
    ax1.set_title("Bản đồ nhiệt mật độ hoạt động (KDE, σ=0.11m, γ=0.42)", color="white", fontsize=11.0, fontweight="bold", pad=10)
    ax1.set_xlabel("Chiều rộng sân (m)", color="#cbd5e1", fontsize=9.5)
    ax1.set_ylabel("Chiều dài sân chuẩn BWF (m)", color="#cbd5e1", fontsize=9.5)
    ax1.tick_params(colors="#cbd5e1", labelsize=8.5)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("Mật độ chuẩn hóa (lũy thừa 0.42)", color="#cbd5e1", fontsize=8.5)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8)

    ax2.set_facecolor("#111827")
    pct_grid = np.zeros((3, 3), dtype=np.float64)
    sec_grid = np.zeros((3, 3), dtype=np.float64)
    cnt_grid = np.zeros((3, 3), dtype=np.int64)
    for z in zone_table:
        pct_grid[z["row"], z["col"]] = z["pct"]
        sec_grid[z["row"], z["col"]] = z["seconds"]
        cnt_grid[z["row"], z["col"]] = z["count"]

    max_pct = max(1.0, float(pct_grid.max()))
    row_labels = ["Trên\n(Gần lưới)", "Giữa\nsân", "Cuối\nsân"]
    col_labels = ["Trái", "Giữa", "Phải"]

    for r in range(3):
        for c in range(3):
            p = float(pct_grid[r, c])
            sec = float(sec_grid[r, c])
            intensity = np.clip(p / max_pct, 0.0, 1.0)
            color = cmap(0.15 + 0.85 * (intensity ** 0.75))
            rect = Rectangle((c, r), 1.0, 1.0, facecolor=color, edgecolor="#0f172a", linewidth=3.0, alpha=0.92)
            ax2.add_patch(rect)
            txt_color = "#0f172a" if intensity > 0.65 else "#f8fafc"
            ax2.text(c + 0.5, r + 0.40, f"{p:.1f}%", ha="center", va="center", fontsize=17, fontweight="bold", color=txt_color)
            ax2.text(c + 0.5, r + 0.67, f"{sec:.1f}s  ({int(cnt_grid[r, c])} mẫu)", ha="center", va="center", fontsize=9.0, color=txt_color)

    ax2.set_xlim(0, 3)
    ax2.set_ylim(3, 0)
    ax2.set_xticks([0.5, 1.5, 2.5])
    ax2.set_xticklabels(col_labels, color="#e2e8f0", fontsize=10, fontweight="bold")
    ax2.set_yticks([0.5, 1.5, 2.5])
    ax2.set_yticklabels(row_labels, color="#e2e8f0", fontsize=9.5, fontweight="bold")
    ax2.tick_params(length=0)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.set_title("Tỷ lệ thời gian hoạt động theo lưới 3×3 (chỉ tính thời gian hiệu dụng)", color="white", fontsize=10.2, fontweight="bold", pad=10)

    fig.suptitle(title, color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.97)
    fig.text(
        0.5,
        0.02,
        f"Tiếp đất: {stats.get('ground_contact_count', stats['predicted_count']):,} · Nội suy: {stats['interpolated_count']:,} · "
        f"Bật nhảy (loại khỏi sàn): {stats['airborne_count']:,} ({stats.get('airborne_events_count', 0)} lần) | "
        f"Hoạt động: {stats['active_time_sec']:.1f}s + Mất dấu: {stats['lost_time_sec']:.1f}s = {stats['analyzed_span_sec']:.1f}s",
        ha="center",
        color="#94a3b8",
        fontsize=8.3,
    )
    fig.tight_layout(rect=[0.0, 0.045, 1.0, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _is_floor_row(row: dict) -> bool:
    cs = row.get("contact_state", "")
    if cs:
        return cs in ("ground_contact", "interpolated")
    return row.get("status", "") in ("predicted", "interpolated")


def render_2min_interval_heatmaps(
    timeline: list[dict],
    out_path: Path,
    intervals_2min: list[dict] | None = None,
    target_duration_sec: float | None = None,
) -> None:
    """Ve dung so o heatmap theo tung khoang 2 phut (600s -> chinh xac 5 o: 0-2..8-10 phut)."""
    plt.rcParams["font.family"] = "Segoe UI"
    cmap = _build_reference_cmap()
    if intervals_2min:
        num_bins = len(intervals_2min)
    else:
        span = float(target_duration_sec) if target_duration_sec is not None else max((float(r["time_sec"]) for r in timeline), default=600.0)
        num_bins = max(1, int(np.ceil(span / 120.0 - 1e-9)))

    fig, axes = plt.subplots(1, num_bins, figsize=(3.2 * num_bins, 4.05), dpi=160)
    if num_bins == 1:
        axes = [axes]
    fig.patch.set_facecolor("#0f172a")

    for bi, ax in enumerate(axes):
        if intervals_2min:
            meta = intervals_2min[bi]
            t0, t1 = float(meta["t_start_sec"]), float(meta["t_end_sec"])
            act_s = float(meta["active_time_sec"])
            lost_s = float(meta["lost_time_sec"])
            lbl = meta["label"]
        else:
            t0, t1 = bi * 120.0, (bi + 1) * 120.0
            act_s = sum(float(r.get("dt_sec", 0.0)) for r in timeline if t0 <= float(r["time_sec"]) < t1 and r.get("contact_state", "") in ("ground_contact", "interpolated", "airborne"))
            lost_s = sum(float(r.get("dt_sec", 0.0)) for r in timeline if t0 <= float(r["time_sec"]) < t1 and r.get("contact_state", "") in ("lost", "uncertain"))
            lbl = f"{bi * 2}–{(bi + 1) * 2} phút"

        sub = [r for r in timeline if t0 <= float(r["time_sec"]) < t1 and _is_floor_row(r)]

        ax.set_facecolor("#427952")
        if sub:
            xs = np.array([float(r["x_m"]) for r in sub], dtype=np.float64)
            ys = np.array([float(r["y_m"]) for r in sub], dtype=np.float64)
            ws = np.array([float(r.get("dt_sec", 0.2)) for r in sub], dtype=np.float64)
            nd = _compute_fine_kde(xs, ys, weights=ws, res=120, sigma_m=0.14, gamma=0.45)
            masked = np.ma.masked_where(nd < 0.11, nd)
            ax.imshow(
                masked,
                extent=[0.0, COURT_W, COURT_L, HALF_L],
                origin="upper",
                cmap=cmap,
                vmin=0.11,
                vmax=1.0,
                alpha=0.92,
                interpolation="bilinear",
                zorder=2,
            )
            mx, my = float(xs.mean()), float(ys.mean())
            ax.scatter([mx], [my], marker="x", s=55, lw=1.8, color="#ffffff", zorder=6)

        _draw_near_bwf_lines(ax, lw=1.3)
        ax.set_xlim(-0.08, COURT_W + 0.08)
        ax.set_ylim(COURT_L + 0.08, HALF_L - 0.08)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.set_title(
            f"{lbl}\n({len(sub)} tiếp đất · {act_s:.1f}s / mất {lost_s:.1f}s)",
            color="#f8fafc",
            fontsize=9.2,
            fontweight="bold",
            pad=6,
        )

    fig.suptitle(f"Bản đồ nhiệt vùng hoạt động theo từng khoảng 2 phút ({num_bins} khoảng, tiếp xúc mặt sân)", color="#f8fafc", fontsize=12.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_trajectory_map(timeline: list[dict], out_path: Path) -> None:
    """Ve ban do quy dao di chuyen tren mat san BWF (to mau theo thoi gian, phan biet noi suy/bat nhay/khong chac)."""
    plt.rcParams["font.family"] = "Segoe UI"
    fig, ax = plt.subplots(figsize=(6.8, 6.8), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#427952")

    seg_x, seg_y = [], []
    prev_i = -10
    for i, r in enumerate(timeline):
        cs = r.get("contact_state", "")
        if cs in ("ground_contact", "interpolated", "airborne") and r.get("x_m", "") != "":
            if prev_i == i - 1:
                seg_x.append(float(r["x_m"]))
                seg_y.append(float(r["y_m"]))
            else:
                if len(seg_x) >= 2:
                    ax.plot(seg_x, seg_y, color="#e2e8f0", lw=0.85, alpha=0.45, zorder=3)
                seg_x, seg_y = [float(r["x_m"])], [float(r["y_m"])]
            prev_i = i
        else:
            if len(seg_x) >= 2:
                ax.plot(seg_x, seg_y, color="#e2e8f0", lw=0.85, alpha=0.45, zorder=3)
            seg_x, seg_y = [], []
    if len(seg_x) >= 2:
        ax.plot(seg_x, seg_y, color="#e2e8f0", lw=0.85, alpha=0.45, zorder=3)

    pred_rows = [r for r in timeline if r.get("contact_state", "") == "ground_contact" and r.get("x_m", "") != ""]
    interp_rows = [r for r in timeline if r.get("contact_state", "") == "interpolated" and r.get("x_m", "") != ""]
    air_rows = [r for r in timeline if r.get("contact_state", "") == "airborne" and r.get("x_m", "") != ""]
    unc_rows = [r for r in timeline if r.get("contact_state", "") == "uncertain" and r.get("x_m", "") != ""]

    sc = None
    if pred_rows:
        px = np.array([float(r["x_m"]) for r in pred_rows])
        py = np.array([float(r["y_m"]) for r in pred_rows])
        pt = np.array([float(r["time_sec"]) for r in pred_rows]) / 60.0
        sc = ax.scatter(px, py, c=pt, cmap="turbo", s=10, alpha=0.68, zorder=4, label=f"Tiếp đất ({len(pred_rows):,})")
    if interp_rows:
        ax.scatter([float(r["x_m"]) for r in interp_rows], [float(r["y_m"]) for r in interp_rows], color="#38bdf8", marker="s", s=18, edgecolors="#0f172a", linewidths=0.4, zorder=6, label=f"Nội suy ({len(interp_rows)})")
    if air_rows:
        ax.scatter([float(r["x_m"]) for r in air_rows], [float(r["y_m"]) for r in air_rows], color="#facc15", marker="^", s=34, edgecolors="#0f172a", linewidths=0.6, zorder=7, label=f"Bật nhảy ({len(air_rows)})")
    if unc_rows:
        ax.scatter([float(r["x_m"]) for r in unc_rows], [float(r["y_m"]) for r in unc_rows], color="#f97316", marker="x", s=28, linewidths=1.2, zorder=7, label=f"Không chắc ({len(unc_rows)})")

    _draw_near_bwf_lines(ax)
    ax.set_xlim(-0.15, COURT_W + 0.15)
    ax.set_ylim(COURT_L + 0.18, HALF_L - 0.18)
    ax.set_aspect("equal")
    ax.set_title("Bản đồ quỹ đạo di chuyển nửa sân gần (màu theo phút)", color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Chiều rộng sân (m)", color="#cbd5e1", fontsize=9.5)
    ax.set_ylabel("Chiều dài sân chuẩn BWF (m)", color="#cbd5e1", fontsize=9.5)
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    if sc is not None:
        cb = fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.03)
        cb.set_label("Thời gian (phút)", color="#cbd5e1", fontsize=8.5)
        cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def export_analysis_pdf(summary: dict, out_dir: Path, pdf_path: Path) -> None:
    """Xuat bao cao tom tat PDF don sac nen trang cho video vua phan tich."""
    plt.rcParams["font.family"] = "Times New Roman"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(str(pdf_path)) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("#ffffff")
        ax = fig.add_axes([0.07, 0.06, 0.86, 0.88])
        ax.axis("off")

        hv = summary.get("homography_validation", {})
        env = summary.get("environment", {})
        lines = [
            f"Video: {summary.get('video_name', 'N/A')}   |   Cấu hình sân: {summary.get('court_config', 'N/A')}",
            f"Homography: {hv.get('status', 'N/A')} | Sai số nửa sân gần: {hv.get('near_mean_error_cm', 'N/A')} cm",
            f"Thời lượng phân tích: {summary.get('analyzed_span_sec', 0):.2f} s  (FPS mẫu: {summary.get('sample_fps', 5.0)})",
            f"Hoạt động: {summary.get('active_time_sec', 0):.2f} s  +  Mất dấu: {summary.get('lost_time_sec', 0):.2f} s  =  {summary.get('analyzed_span_sec', 0):.2f} s",
            f"  - Tiếp đất (ground_contact): {summary.get('ground_contact_time_sec', 0):.2f} s ({summary.get('ground_contact_count', 0)} mẫu)",
            f"  - Nội suy ngắn (interpolated): {summary.get('interpolated_time_sec', 0):.2f} s ({summary.get('interpolated_count', 0)} mẫu)",
            f"  - Bật nhảy (airborne, tách khỏi sàn): {summary.get('airborne_time_sec', 0):.2f} s ({summary.get('airborne_count', 0)} mẫu / {summary.get('airborne_events_count', 0)} lần)",
            f"  - Không chắc chắn (uncertain): {summary.get('uncertain_time_sec', 0):.2f} s ({summary.get('uncertain_count', 0)} mẫu)",
            f"Độ bao phủ hoạt động: {summary.get('coverage_pct', 0):.2f}%  |  Bao phủ mặt sân: {summary.get('floor_coverage_pct', 0):.2f}%",
            f"Quãng đường: {summary.get('total_distance_m', 0):.2f} m  |  Tốc độ TB: {summary.get('mean_speed_mps', 0):.2f} m/s  |  Max lọc: {summary.get('max_speed_mps_filtered', 0):.2f} m/s",
            f"Vị trí trung bình: {summary.get('mean_position_m', [0, 0])}  |  Ô chính: {summary.get('top_zone', {}).get('zone', 'N/A')} ({summary.get('top_zone', {}).get('pct', 0):.2f}%)",
            f"Môi trường: {env.get('device', 'cpu').upper()} | PyTorch {env.get('torch', '')} | Thời gian chạy: {summary.get('runtime_sec', 0):.2f} s",
        ]
        ax.text(0.0, 0.96, "BÁO CÁO PHÂN TÍCH BẢN ĐỒ NHIỆT CẦU LÔNG", fontsize=15, fontweight="bold", color="#000000", va="top")
        y = 0.90
        for ln in lines:
            ax.text(0.0, y, ln, fontsize=10.2, color="#000000", va="top")
            y -= 0.032

        ov_p = out_dir / "near_heatmap_panel.png"
        if ov_p.exists():
            im_ov = np.array(Image.open(ov_p).convert("L"))
            ax_im = fig.add_axes([0.06, 0.08, 0.88, 0.42])
            ax_im.imshow(im_ov, cmap="gray", vmin=0, vmax=255)
            ax_im.axis("off")
        pdf.savefig(fig, facecolor="#ffffff")
        plt.close(fig)

        for fname, title in (
            ("near_heatmap_2min_intervals.png", "Biểu đồ theo từng khoảng 2 phút"),
            ("near_trajectory_map.png", "Bản đồ quỹ đạo di chuyển"),
        ):
            fp = out_dir / fname
            if fp.exists():
                fig2 = plt.figure(figsize=(11.0, 6.2))
                fig2.patch.set_facecolor("#ffffff")
                ax2 = fig2.add_axes([0.04, 0.04, 0.92, 0.88])
                ax2.imshow(np.array(Image.open(fp).convert("L")), cmap="gray", vmin=0, vmax=255)
                ax2.axis("off")
                ax2.set_title(title, fontsize=12.5, fontweight="bold", color="#000000")
                pdf.savefig(fig2, facecolor="#ffffff")
                plt.close(fig2)


def build_qa_samples_grid(qa_items: list[dict], out_path: Path) -> None:
    if not qa_items:
        return
    cols, rows = 4, 2
    tile_w, tile_h = 280, 260
    canvas = np.full((rows * tile_h + 46, cols * tile_w, 3), 18, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text((16, 12), "Kiểm tra nhanh 8 mẫu (QA): CNN dự đoán (sao vàng) vs Đáy bbox (tam giác đỏ)", font=_load_font(True, 18), fill=(248, 250, 252))
    canvas = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    chosen = qa_items[: cols * rows]
    for i, it in enumerate(chosen):
        r, c = divmod(i, cols)
        patch = cv2.resize(it["crop"], (tile_w - 8, tile_h - 32), interpolation=cv2.INTER_CUBIC)
        sx = (tile_w - 8) / float(CROP_SIZE)
        sy = (tile_h - 32) / float(CROP_SIZE)
        cv2.drawMarker(patch, (int(round(it["base_cx"] * sx)), int(round(it["base_cy"] * sy))), (60, 60, 255), cv2.MARKER_TRIANGLE_UP, 13, 2)
        cv2.drawMarker(patch, (int(round(it["cnn_cx"] * sx)), int(round(it["cnn_cy"] * sy))), (0, 235, 255), cv2.MARKER_STAR, 15, 2)
        y0 = 46 + r * tile_h + 4
        x0 = c * tile_w + 4
        canvas[y0:y0 + patch.shape[0], x0:x0 + patch.shape[1]] = patch
        label = f"{it['time_s']:05.1f}s | ({it['xm']:.2f}m, {it['ym']:.2f}m)"
        cv2.putText(canvas, label, (x0 + 6, y0 + patch.shape[0] + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 232, 240), 1, cv2.LINE_AA)

    save_image(out_path, canvas)


def _draw_minimap_array(xs_so_far: list[float], ys_so_far: list[float], w: int = 230, h: int = 252) -> np.ndarray:
    pad = 14
    canvas = np.full((h, w, 3), (82, 121, 66), dtype=np.uint8)
    scale_x = (w - 2 * pad) / COURT_W
    scale_y = (h - 2 * pad) / HALF_L

    def to_pt(xm: float, ym: float) -> tuple[int, int]:
        return int(pad + xm * scale_x), int(pad + (ym - HALF_L) * scale_y)

    if xs_so_far:
        grid = np.zeros((67, 61), dtype=np.float32)
        xa = np.clip((np.array(xs_so_far) * 10.0).astype(int), 0, 60)
        ya = np.clip(((np.array(ys_so_far) - HALF_L) * 10.0).astype(int), 0, 66)
        np.add.at(grid, (ya, xa), 1.0)
        blur = gaussian_filter(grid, sigma=1.4)
        if blur.max() > 0:
            norm = np.power(np.clip(blur / blur.max(), 0.0, 1.0), 0.45)
            hm_u8 = (norm * 255).astype(np.uint8)
            hm_col = cv2.applyColorMap(hm_u8, cv2.COLORMAP_TURBO)
            hm_big = cv2.resize(hm_col, (w - 2 * pad, h - 2 * pad), interpolation=cv2.INTER_LINEAR)
            alpha = cv2.resize(norm, (w - 2 * pad, h - 2 * pad), interpolation=cv2.INTER_LINEAR)[:, :, None] * 0.85
            alpha[cv2.resize(norm, (w - 2 * pad, h - 2 * pad)) < 0.12] = 0.0
            roi = canvas[pad:h - pad, pad:w - pad].astype(np.float32)
            canvas[pad:h - pad, pad:w - pad] = np.clip(roi * (1.0 - alpha) + hm_big.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    for x in (0.0, SINGLES_INSET, COURT_W - SINGLES_INSET, COURT_W):
        cv2.line(canvas, to_pt(x, HALF_L), to_pt(x, COURT_L), (245, 245, 245), 1, cv2.LINE_AA)
    for y in (HALF_L + SHORT_SERVICE_OFFSET, COURT_L - DOUBLE_BACK_INSET, COURT_L):
        cv2.line(canvas, to_pt(0.0, y), to_pt(COURT_W, y), (245, 245, 245), 1, cv2.LINE_AA)
    cv2.line(canvas, to_pt(0.0, HALF_L), to_pt(COURT_W, HALF_L), (0, 200, 255), 2, cv2.LINE_AA)
    cv2.line(canvas, to_pt(COURT_W / 2.0, HALF_L + SHORT_SERVICE_OFFSET), to_pt(COURT_W / 2.0, COURT_L), (245, 245, 245), 1, cv2.LINE_AA)

    if xs_so_far:
        cur = to_pt(xs_so_far[-1], ys_so_far[-1])
        cv2.circle(canvas, cur, 5, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, cur, 6, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (200, 210, 220), 2)
    return canvas


def _make_slide(size: tuple[int, int], title: str, lines: list[str], image_path: Path | None = None) -> np.ndarray:
    w, h = size
    pil = Image.new("RGB", (w, h), (15, 23, 42))
    draw = ImageDraw.Draw(pil)

    if image_path and image_path.exists():
        draw.text((48, 66), title, font=_fit_font(draw, title, True, 34, 460), fill=(56, 189, 248))
        draw.line([(48, 122), (460, 122)], fill=(56, 189, 248), width=3)
        f_b = _load_font(False, 21)
        yy = 152
        for ln in lines:
            draw.text((48, yy), ln, font=f_b, fill=(226, 232, 240))
            yy += 40
        img = Image.open(image_path).convert("RGB")
        img.thumbnail((720, 560), Image.Resampling.LANCZOS)
        pil.paste(img, (520 + (720 - img.width) // 2, (h - img.height) // 2))
    else:
        draw.text((w // 2, 195), title, font=_fit_font(draw, title, True, 44, w - 120), fill=(56, 189, 248), anchor="mm")
        draw.line([(w // 2 - 220, 238), (w // 2 + 220, 238)], fill=(250, 204, 21), width=3)
        yy = 290
        for ln in lines:
            draw.text((w // 2, yy), ln, font=_fit_font(draw, ln, False, 26, w - 160), fill=(226, 232, 240), anchor="mm")
            yy += 52
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def render_demo_video(
    video_path: Path,
    timeline: list[dict],
    heatmap_path: Path,
    summary: dict,
    out_mp4: Path,
    demo_start_sec: float = 12.0,
    demo_clip_sec: float = 55.0,
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = out_mp4.with_suffix(".tmp_raw.mp4")
    w, h, out_fps = 1280, 720, 15.0
    writer = cv2.VideoWriter(str(tmp_raw), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))

    valid_rows = [r for r in timeline if _is_floor_row(r)]
    all_track_rows = [r for r in timeline if r.get("contact_state", "") in ("ground_contact", "interpolated", "airborne")]
    by_key = {round(float(r["time_sec"]) * 5.0): r for r in timeline}
    all_xs = [float(r["x_m"]) for r in valid_rows]
    all_ys = [float(r["y_m"]) for r in valid_rows]
    all_ts = [float(r["time_sec"]) for r in valid_rows]

    intro = _make_slide(
        (w, h),
        "HEATMAP VĐV CẦU LÔNG — SÂN GẦN (CNN TỰ XÂY)",
        [
            "Môn học: Nhập môn Trí Tuệ Nhân Tạo — ĐH Công nghệ Kỹ thuật TP.HCM",
            "Phạm vi: 1 VĐV sân gần (Y: 6.70–13.40 m) | Không dùng MediaPipe / YOLO / Pretrained",
            f"Mô hình: NearFootSEResNet ({summary['model_params']:,} tham số, Kalman 2D + tách bật nhảy)",
            f"Trận kiểm thử: {summary['video_name']} ({summary['active_time_sec']:.1f}s hoạt động / {summary['analyzed_span_sec']:.1f}s)",
        ],
    )
    for _ in range(int(out_fps * 5)):
        writer.write(intro)

    cap = cv2.VideoCapture(str(video_path))
    in_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start_f = int(demo_start_sec * in_fps)
    end_f = int((demo_start_sec + demo_clip_sec) * in_fps)
    step = max(1, int(round(in_fps / out_fps)))
    f_hud = _load_font(True, 18)
    f_sub = _load_font(False, 15)
    f_idx = 0
    try:
        while f_idx < end_f:
            if not cap.grab():
                break
            if f_idx >= start_f and (f_idx - start_f) % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if frame.shape[1] != w or frame.shape[0] != h:
                    frame = cv2.resize(frame, (w, h))
                t_sec = f_idx / in_fps
                rec = by_key.get(round(t_sec * 5.0))
                status_txt = "mat dau"
                if rec and rec["foot_u"] != "":
                    fx, fy = int(round(float(rec["foot_u"]))), int(round(float(rec["foot_v"])))
                    st = rec["status"]
                    if st == "predicted_airborne":
                        col, status_txt = (0, 215, 255), "bat nhay"
                    elif st == "predicted_uncertain":
                        col, status_txt = (0, 140, 255), "khong chac"
                    elif st == "interpolated":
                        col, status_txt = (255, 190, 50), "noi suy"
                    elif st == "predicted":
                        col, status_txt = (45, 220, 90), "tiep dat"
                    else:
                        col, status_txt = (80, 80, 240), "mat dau"
                    cv2.circle(frame, (fx, fy), 8, col, 2, cv2.LINE_AA)
                    cv2.circle(frame, (fx, fy), 3, (0, 0, 255), -1, cv2.LINE_AA)

                k_end = int(np.searchsorted(all_ts, t_sec, side="right"))
                mm = _draw_minimap_array(all_xs[:k_end], all_ys[:k_end])
                frame[58:58 + mm.shape[0], w - mm.shape[1] - 18:w - 18] = mm

                cv2.rectangle(frame, (0, 0), (w, 46), (15, 23, 42), -1)
                pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(pil)
                draw.text(
                    (20, 11),
                    f"Sân gần (NearFootSEResNet) | t = {t_sec:05.1f}s | {status_txt} | Điểm: {k_end:,}",
                    font=f_hud,
                    fill=(248, 250, 252),
                )
                draw.text(
                    (w - mm.shape[1] - 18, 58 + mm.shape[0] + 6),
                    "Minimap nửa sân gần (6.10×6.70 m)",
                    font=f_sub,
                    fill=(226, 232, 240),
                )
                frame = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
                writer.write(frame)
            f_idx += 1
    finally:
        cap.release()

    outro = _make_slide(
        (w, h),
        "Tổng kết 10 phút",
        [
            f"• Hoạt động: {summary['active_time_sec']:.1f}s + Mất dấu: {summary['lost_time_sec']:.1f}s = {summary['analyzed_span_sec']:.1f}s",
            f"• Tiếp đất: {summary.get('ground_contact_time_sec', 0):.1f}s | Nội suy: {summary.get('interpolated_time_sec', 0):.1f}s",
            f"• Bật nhảy (tách riêng): {summary['airborne_count']} mẫu ({summary.get('airborne_events_count', 0)} lần)",
            f"• Quãng đường (Kalman): {summary['total_distance_m']:.1f} m",
            f"• Tốc độ TB / Max lọc: {summary['mean_speed_mps']:.2f} / {summary['max_speed_mps_filtered']:.2f} m/s",
            f"• Ô chính: {summary['top_zone']['zone']} ({summary['top_zone']['pct']:.1f}%)",
            "• GVHD: Bùi Hà Đức",
        ],
        image_path=heatmap_path,
    )
    for _ in range(int(out_fps * 7)):
        writer.write(outro)
    writer.release()

    ffmpeg = find_ffmpeg()
    if ffmpeg is not None:
        cmd = [
            str(ffmpeg), "-y", "-i", str(tmp_raw),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "23",
            "-movflags", "+faststart", str(out_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        tmp_raw.unlink(missing_ok=True)
    else:
        tmp_raw.replace(out_mp4)


def _build_two_stage_breakdown(stats: dict, reject_counts: dict) -> dict:
    """Tong hop so lieu tach bach theo kien truc hai giai doan (Stage 1 -> Stage 2 -> End-to-End)."""
    total_f = int(stats["total_sampled_frames"])
    r_cut = int(reject_counts.get("camera_cut", 0))
    r_shift = int(reject_counts.get("camera_shift", 0))
    r_no_p = int(reject_counts.get("no_player", 0))
    r_multi = int(reject_counts.get("multi_blob", 0))
    r_out = int(reject_counts.get("out_of_near_court", 0))
    r_outlier = int(reject_counts.get("outlier", 0))

    s1_detected = max(0, total_f - (r_cut + r_shift + r_no_p + r_multi))
    s2_in_court = max(0, s1_detected - r_out)
    return {
        "stage1_player_detection": {
            "total_frames": total_f,
            "detected_frames": s1_detected,
            "detection_rate_pct": round(s1_detected / max(1, total_f) * 100.0, 2),
            "rejected_no_player": r_no_p,
            "rejected_multi_blob": r_multi,
            "rejected_camera_cut": r_cut,
            "rejected_camera_shift": r_shift,
        },
        "stage2_foot_localization": {
            "input_player_crops": s1_detected,
            "in_court_raw_points": s2_in_court,
            "in_court_rate_pct": round(s2_in_court / max(1, s1_detected) * 100.0, 2),
            "rejected_out_of_near_court": r_out,
        },
        "end_to_end_tracking": {
            "kalman_outliers_filtered": r_outlier,
            "valid_points": int(stats["valid_points"]),
            "floor_contact_points": int(stats["floor_contact_points"]),
            "coverage_pct": float(stats["coverage_pct"]),
            "floor_coverage_pct": float(stats["floor_coverage_pct"]),
        },
    }


def run_analysis(
    video_path: Path,
    court_config_path: Path,
    model_path: Path,
    out_dir: Path,
    bg_image_path: Path | None = None,
    duration_sec: float = 600.0,
    sample_fps: float = 5.0,
    skip_demo: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict:
    """Chay toan bo pipeline suy luan + Kalman + airborne + heatmap + video demo.

    Co the goi tu CLI hoac tu GUI (`app_gui.py`).
    """
    t0_wall = time.perf_counter()
    v_info = check_video_file(video_path)
    if not v_info["ok"]:
        raise RuntimeError(v_info["error"])
    m_info = check_model_file(model_path)
    if not m_info["ok"]:
        raise RuntimeError(m_info["error"])
    if not court_config_path.exists():
        raise FileNotFoundError(f"Khong tim thay cau hinh hieu chuan san: {court_config_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if progress_cb:
        progress_cb(0.02, f"Dang nap model ({device}) va cau hinh san...")

    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model = NearFootSEResNet(
        in_channels=int(ckpt.get("in_channels", 5)),
        base_ch=int(ckpt.get("base_ch", 32)),
        heatmap_size=int(ckpt.get("heatmap_size", 16)),
        norm_type=str(ckpt.get("norm_type", "gn")),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    model_params = sum(p.numel() for p in model.parameters())

    cfg = load_court_config(court_config_path)
    if bg_image_path and bg_image_path.exists():
        bg = read_image(bg_image_path)
    else:
        if progress_cb:
            progress_cb(0.05, "Khong co anh nen san, dang tinh anh nen trung vi tu video...")
        bg = compute_median_background(video_path, n_samples=35, max_duration_sec=min(180.0, duration_sec))
        save_image(out_dir / f"bg_{video_path.stem}.jpg", bg)

    near_poly_px = get_near_court_polygon_px(cfg["H_inv"])
    h_mat = cfg["H"]

    cap = cv2.VideoCapture(str(video_path))
    in_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    step = max(1, int(round(in_fps / max(0.5, sample_fps))))
    sample_dt = step / in_fps
    max_frame = int(duration_sec * in_fps)
    total_est_frames = max(1, min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frame), max_frame))

    kalman = NearCourtKalman2D(process_noise=2.8, meas_noise=0.08)
    reject_counts = {"camera_cut": 0, "camera_shift": 0, "no_player": 0, "multi_blob": 0, "out_of_near_court": 0, "outlier": 0}
    timeline: list[dict] = []
    qa_pool: list[dict] = []
    prev_pos_m: tuple[float, float] | None = None
    f_idx = 0

    try:
        while f_idx < max_frame:
            if stop_event and stop_event.is_set():
                raise KeyboardInterrupt("Nguoi dung da dung tien trinh phan tich.")
            if not cap.grab():
                break
            if f_idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t_sec = f_idx / in_fps
                if progress_cb and (len(timeline) % 25 == 0):
                    progress_cb(min(0.78, 0.08 + 0.70 * (f_idx / total_est_frames)), f"Dang xu ly t = {t_sec:05.1f}s ({len(timeline)} mau)...")

                base_row = {
                    "frame_idx": f_idx,
                    "time_sec": round(t_sec, 3),
                    "dt_sec": round(sample_dt, 4),
                    "status": "",
                    "contact_state": "lost",
                    "confidence": "",
                    "is_airborne": False,
                    "foot_u": "",
                    "foot_v": "",
                    "x_m_raw": "",
                    "y_m_raw": "",
                    "x_m": "",
                    "y_m": "",
                    "speed_mps": "",
                    "accel_mps2": "",
                    "bbox_x": "",
                    "bbox_y": "",
                    "bbox_w": "",
                    "bbox_h": "",
                }

                if is_camera_cut(frame, bg, near_poly_px):
                    reject_counts["camera_cut"] += 1
                    base_row["status"] = "lost_camera_cut"
                    timeline.append(base_row)
                    kalman.clear()
                    prev_pos_m = None
                    f_idx += 1
                    continue

                if len(timeline) % 5 == 0:
                    shifted, _shift_sc = detect_camera_shift(frame, bg, cfg)
                    if shifted:
                        reject_counts["camera_shift"] += 1
                        base_row["status"] = "lost_camera_shift"
                        timeline.append(base_row)
                        kalman.clear()
                        prev_pos_m = None
                        f_idx += 1
                        continue

                mask = extract_foreground_mask(frame, bg, near_poly_px)
                seed_bbox, reason = find_near_player_blob(mask, h_mat, prev_pos_m=prev_pos_m)
                if seed_bbox is None:
                    reject_counts[reason] = reject_counts.get(reason, 0) + 1
                    base_row["status"] = f"lost_{reason}"
                    timeline.append(base_row)
                    f_idx += 1
                    continue

                bbox, full_mask = expand_full_body_player(frame, bg, mask, seed_bbox, cfg["H_inv"])
                x, y, bw, bh = bbox
                side = float(max(bw, bh) * CROP_MARGIN_SCALE)
                cx, cy = float(x + bw * 0.5), float(y + bh * 0.52)
                rgb_crop, (x0, y0, scale) = crop_square_with_pad(frame, cx, cy, side, CROP_SIZE)
                bg_crop, _ = crop_square_with_pad(bg, cx, cy, side, CROP_SIZE)
                mask_crop, _ = crop_square_with_pad(full_mask, cx, cy, side, CROP_SIZE)

                x5 = build_5ch_input(rgb_crop, bg_crop, mask_crop)
                ten = torch.from_numpy(x5).unsqueeze(0).to(device)
                pred_t, conf_t = predict_with_flip_tta_with_conf(model, ten)
                pred_norm = pred_t[0].cpu().numpy()
                conf_val = float(conf_t[0].cpu().item())

                cnn_cx = float(pred_norm[0] * (CROP_SIZE - 1.0))
                cnn_cy = float(pred_norm[1] * (CROP_SIZE - 1.0))
                foot_u = x0 + cnn_cx / scale
                foot_v = y0 + cnn_cy / scale

                pt_m = project_points(h_mat, np.array([[foot_u, foot_v]], dtype=np.float32))[0]
                xm_raw, ym_raw = float(pt_m[0]), float(pt_m[1])
                if not (0.0 <= xm_raw <= COURT_W and HALF_L <= ym_raw <= COURT_L):
                    reject_counts["out_of_near_court"] += 1
                    base_row["status"] = "lost_out_of_court"
                    timeline.append(base_row)
                    f_idx += 1
                    continue

                accepted, sx, sy, _innov, accel = kalman.gate_and_update(t_sec, xm_raw, ym_raw)
                if not accepted:
                    reject_counts["outlier"] += 1
                    base_row["status"] = "lost_outlier"
                    base_row["confidence"] = round(conf_val, 3)
                    base_row["accel_mps2"] = accel
                    base_row["x_m_raw"] = round(xm_raw, 3)
                    base_row["y_m_raw"] = round(ym_raw, 3)
                    timeline.append(base_row)
                    f_idx += 1
                    continue

                base_row.update({
                    "status": "predicted",
                    "contact_state": "ground_contact",
                    "confidence": round(conf_val, 3),
                    "foot_u": round(foot_u, 2),
                    "foot_v": round(foot_v, 2),
                    "x_m_raw": round(xm_raw, 3),
                    "y_m_raw": round(ym_raw, 3),
                    "x_m": round(sx, 3),
                    "y_m": round(sy, 3),
                    "accel_mps2": accel,
                    "bbox_x": x,
                    "bbox_y": y,
                    "bbox_w": bw,
                    "bbox_h": bh,
                })
                timeline.append(base_row)
                prev_pos_m = (sx, sy)

                if len(qa_pool) < 8 or (len(timeline) % 210 == 0 and len(qa_pool) < 40):
                    base_x, base_y = float(x + bw * 0.5), float(y + bh - 1.0)
                    qa_pool.append({
                        "crop": rgb_crop,
                        "time_s": t_sec,
                        "xm": sx,
                        "ym": sy,
                        "cnn_cx": cnn_cx,
                        "cnn_cy": cnn_cy,
                        "base_cx": (base_x - x0) * scale,
                        "base_cy": (base_y - y0) * scale,
                    })
            f_idx += 1
    finally:
        cap.release()

    if progress_cb:
        progress_cb(0.82, "Dang phan loai uncertain, bat nhay, noi suy va tinh thong ke...")

    uncertain_flagged = classify_uncertain_frames(timeline, min_confidence=0.35)
    airborne_frames, airborne_events = detect_airborne_frames(timeline)
    interpolated_added, skipped_sharp_turn = interpolate_short_gaps(timeline, max_gap_sec=0.65, max_gap_dist_m=3.0)
    stats = compute_timestamp_analytics(timeline, target_duration_sec=duration_sec, default_dt_sec=sample_dt)

    csv_path = out_dir / "near_positions_10min.csv"
    if timeline:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(timeline[0].keys()))
            writer.writeheader()
            writer.writerows(timeline)

    floor_rows = [r for r in timeline if _is_floor_row(r)]
    xs_m = np.array([float(r["x_m"]) for r in floor_rows], dtype=np.float64)
    ys_m = np.array([float(r["y_m"]) for r in floor_rows], dtype=np.float64)
    ws_dt = np.array([float(r["dt_sec"]) for r in floor_rows], dtype=np.float64)

    if progress_cb:
        progress_cb(0.88, "Dang xuat cac bieu do heatmap, quy dao va QA...")

    bwf_path = out_dir / "near_heatmap_bwf.png"
    panel_path = out_dir / "near_heatmap_panel.png"
    overview_path = out_dir / "near_heatmap_overview.png"
    intervals_path = out_dir / "near_heatmap_2min_intervals.png"
    traj_path = out_dir / "near_trajectory_map.png"
    qa_path = out_dir / "qa_samples.jpg"

    render_pure_bwf_heatmap(xs_m, ys_m, bwf_path, weights=ws_dt)
    render_heatmap_panel(xs_m, ys_m, stats["zone_3x3"], stats, panel_path, weights=ws_dt)
    render_overview_diagram(video_path, timeline, bwf_path, overview_path)
    render_2min_interval_heatmaps(timeline, intervals_path, intervals_2min=stats["intervals_2min"], target_duration_sec=duration_sec)
    render_trajectory_map(timeline, traj_path)

    qa_selected = [qa_pool[i] for i in np.linspace(0, len(qa_pool) - 1, 8, dtype=int)] if len(qa_pool) > 8 else qa_pool
    build_qa_samples_grid(qa_selected, qa_path)

    summary = {
        "video_name": video_path.name,
        "court_config": court_config_path.name,
        "homography_validation": cfg.get("validation", {}),
        "duration_analyzed_sec": round(duration_sec, 2),
        "sample_fps": round(1.0 / sample_dt, 2),
        "total_sampled_frames": stats["total_sampled_frames"],
        "valid_points": stats["valid_points"],
        "floor_contact_points": stats["floor_contact_points"],
        "predicted_count": stats["predicted_count"],
        "ground_contact_count": stats["ground_contact_count"],
        "airborne_count": stats["airborne_count"],
        "airborne_events_count": stats["airborne_events_count"],
        "uncertain_count": stats["uncertain_count"],
        "interpolated_count": stats["interpolated_count"],
        "lost_count": stats["lost_count"],
        "valid_rate_pct": stats["valid_rate_pct"],
        "coverage_pct": stats["coverage_pct"],
        "floor_coverage_pct": stats["floor_coverage_pct"],
        "analyzed_span_sec": stats["analyzed_span_sec"],
        "active_time_sec": stats["active_time_sec"],
        "floor_heatmap_time_sec": stats["floor_heatmap_time_sec"],
        "ground_contact_time_sec": stats["ground_contact_time_sec"],
        "interpolated_time_sec": stats["interpolated_time_sec"],
        "airborne_time_sec": stats["airborne_time_sec"],
        "uncertain_time_sec": stats["uncertain_time_sec"],
        "raw_lost_time_sec": stats["raw_lost_time_sec"],
        "lost_time_sec": stats["lost_time_sec"],
        "reject_counts": reject_counts,
        "two_stage_breakdown": _build_two_stage_breakdown(stats, reject_counts),
        "postprocess": {
            "kalman_2d": True,
            "accel_gating": True,
            "uncertain_frames_flagged": uncertain_flagged,
            "airborne_frames_flagged": airborne_frames,
            "airborne_events_flagged": airborne_events,
            "short_gaps_interpolated": interpolated_added,
            "sharp_turn_gaps_skipped": skipped_sharp_turn,
        },
        "model_params": model_params,
        "total_distance_m": stats["total_distance_m"],
        "mean_speed_mps": stats["mean_speed_mps"],
        "p95_speed_mps": stats["p95_speed_mps"],
        "max_speed_mps_filtered": stats["max_speed_mps_filtered"],
        "mean_position_m": stats["mean_position_m"],
        "top_zone": stats["top_zone"],
        "zone_3x3": stats["zone_3x3"],
        "intervals_2min": stats["intervals_2min"],
        "formulas": stats["formulas"],
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
        },
        "runtime_sec": 0.0,
    }

    if not skip_demo and floor_rows:
        if progress_cb:
            progress_cb(0.93, "Dang xuat video demo (H.264 720p)...")
        demo_path = out_dir / "demo_near_court.mp4"
        render_demo_video(video_path, timeline, panel_path, summary, demo_path)

    summary["runtime_sec"] = round(time.perf_counter() - t0_wall, 2)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if progress_cb:
        progress_cb(1.0, f"Hoan tat trong {summary['runtime_sec']:.1f}s!")
    return summary


def main() -> None:
    defaults = get_default_paths()
    parser = argparse.ArgumentParser(description="Chay suy luan 10 phut va xuat heatmap nua san gan.")
    parser.add_argument("--video", type=Path, required=True, help="Duong dan video (.mp4).")
    parser.add_argument("--court-config", type=Path, default=None, help="File JSON hieu chuan san (mac dinh: configs/court_<ten_video>.json).")
    parser.add_argument("--bg-image", type=Path, default=None, help="Anh nen trung vi (bo trong se tu tinh tu video).")
    parser.add_argument("--model", type=Path, default=defaults["default_model"])
    parser.add_argument("--out-dir", type=Path, default=defaults["outputs"])
    parser.add_argument("--duration-sec", type=float, default=600.0)
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--skip-demo", action="store_true")
    args = parser.parse_args()

    court_cfg = args.court_config or get_video_config_path(defaults["configs"], args.video)
    summary = run_analysis(
        video_path=args.video,
        court_config_path=court_cfg,
        model_path=args.model,
        out_dir=args.out_dir,
        bg_image_path=args.bg_image,
        duration_sec=args.duration_sec,
        sample_fps=args.sample_fps,
        skip_demo=args.skip_demo,
    )
    print(
        f"[OK] {summary['valid_points']:,}/{summary['total_sampled_frames']:,} mau hop le "
        f"(bao phu {summary['coverage_pct']}%, noi suy={summary['interpolated_count']}, bat nhay={summary['airborne_count']}, mat={summary['lost_time_sec']}s) | "
        f"quang duong={summary['total_distance_m']:.1f} m | TB={summary['mean_speed_mps']} m/s | max={summary['max_speed_mps_filtered']} m/s | "
        f"loai={summary['reject_counts']} | runtime={summary['runtime_sec']}s"
    )


if __name__ == "__main__":
    main()
