"""Do hieu nang tung tang xu ly tren video thuc te va chay ablation hau xu ly
tren cung du lieu toa do CNN tho (10 phut).

Cach dung:
    python src/benchmark_pipeline.py --video <video.mp4> --bench-duration-sec 60 --sample-fps 5
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import cv2
import numpy as np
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
from config_utils import check_model_file, check_video_file, get_default_paths, get_video_config_path
from court_homography import (
    COURT_L,
    COURT_W,
    HALF_L,
    compute_median_background,
    get_near_court_polygon_px,
    load_court_config,
    project_points,
    read_image,
)
from foot_model import NearFootSEResNet, build_5ch_input, predict_with_flip_tta_with_conf
from tracker_analytics import (
    NearCourtKalman2D,
    classify_uncertain_frames,
    compute_timestamp_analytics,
    detect_airborne_frames,
    interpolate_short_gaps,
)


def _get_process_rss_mb() -> float:
    """Lay bo nho RSS cua tien trinh hien tai (stdlib, khong can psutil)."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
        return 0.0
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round((rss / (1024.0 * 1024.0)) if sys.platform == "darwin" else (rss / 1024.0), 2)
    except Exception:
        return 0.0


def _stats_ms(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def benchmark_stages(
    video_path: Path,
    court_config_path: Path,
    model_path: Path,
    bg_image_path: Path | None = None,
    bench_duration_sec: float = 60.0,
    sample_fps: float = 5.0,
) -> dict:
    """Do thoi gian xu ly trung binh (ms/frame), FPS va bo nho tren doan video thuc te."""
    v_info = check_video_file(video_path)
    if not v_info["ok"]:
        raise RuntimeError(v_info["error"])
    m_info = check_model_file(model_path)
    if not m_info["ok"]:
        raise RuntimeError(m_info["error"])
    if not court_config_path.exists():
        raise FileNotFoundError(f"Khong tim thay file cau hinh san: {court_config_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model = NearFootSEResNet(
        in_channels=int(ckpt.get("in_channels", 5)),
        base_ch=int(ckpt.get("base_ch", 32)),
        heatmap_size=int(ckpt.get("heatmap_size", 16)),
        norm_type=str(ckpt.get("norm_type", "gn")),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    cfg = load_court_config(court_config_path)
    if bg_image_path and bg_image_path.exists():
        bg = read_image(bg_image_path)
    else:
        bg = compute_median_background(video_path, n_samples=25, max_duration_sec=min(120.0, bench_duration_sec))
    near_poly_px = get_near_court_polygon_px(cfg["H_inv"])
    h_mat = cfg["H"]

    cap = cv2.VideoCapture(str(video_path))
    in_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    step = max(1, int(round(in_fps / max(0.5, sample_fps))))
    max_frame = int(bench_duration_sec * in_fps)
    kalman = NearCourtKalman2D(process_noise=2.8, meas_noise=0.08, max_consecutive_rejects=3)

    t_read_ms: list[float] = []
    t_fg_ms: list[float] = []
    t_cnn_ms: list[float] = []
    t_hk_ms: list[float] = []
    t_total_sample_ms: list[float] = []

    prev_pos_m: tuple[float, float] | None = None
    sampled = 0
    detected = 0

    tracemalloc.start()
    t_wall0 = time.perf_counter()
    t_grab_acc = 0.0
    f_idx = 0
    try:
        while f_idx < max_frame:
            tg0 = time.perf_counter()
            ok_grab = cap.grab()
            t_grab_acc += (time.perf_counter() - tg0) * 1000.0
            if not ok_grab:
                break
            if f_idx % step == 0:
                tr0 = time.perf_counter()
                ok, frame = cap.retrieve()
                read_ms = t_grab_acc + (time.perf_counter() - tr0) * 1000.0
                t_grab_acc = 0.0
                if not ok:
                    break
                t_sec = f_idx / in_fps
                sampled += 1
                t_read_ms.append(read_ms)

                tf0 = time.perf_counter()
                if is_camera_cut(frame, bg, near_poly_px):
                    fg_ms = (time.perf_counter() - tf0) * 1000.0
                    t_fg_ms.append(fg_ms)
                    t_total_sample_ms.append(read_ms + fg_ms)
                    kalman.clear()
                    prev_pos_m = None
                    f_idx += 1
                    continue

                mask = extract_foreground_mask(frame, bg, near_poly_px)
                seed_bbox, _reason = find_near_player_blob(mask, h_mat, prev_pos_m=prev_pos_m)
                if seed_bbox is None:
                    fg_ms = (time.perf_counter() - tf0) * 1000.0
                    t_fg_ms.append(fg_ms)
                    t_total_sample_ms.append(read_ms + fg_ms)
                    f_idx += 1
                    continue

                bbox, full_mask = expand_full_body_player(frame, bg, mask, seed_bbox, cfg["H_inv"])
                x, y, bw, bh = bbox
                side = float(max(bw, bh) * CROP_MARGIN_SCALE)
                cx, cy = float(x + bw * 0.5), float(y + bh * 0.52)
                rgb_crop, (x0, y0, scale) = crop_square_with_pad(frame, cx, cy, side, CROP_SIZE)
                bg_crop, _ = crop_square_with_pad(bg, cx, cy, side, CROP_SIZE)
                mask_crop, _ = crop_square_with_pad(full_mask, cx, cy, side, CROP_SIZE)
                fg_ms = (time.perf_counter() - tf0) * 1000.0
                t_fg_ms.append(fg_ms)

                tc0 = time.perf_counter()
                x5 = build_5ch_input(rgb_crop, bg_crop, mask_crop)
                ten = torch.from_numpy(x5).unsqueeze(0).to(device)
                pred_t, _conf_t = predict_with_flip_tta_with_conf(model, ten)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                pred_norm = pred_t[0].cpu().numpy()
                cnn_ms = (time.perf_counter() - tc0) * 1000.0
                t_cnn_ms.append(cnn_ms)

                th0 = time.perf_counter()
                foot_u = x0 + float(pred_norm[0] * (CROP_SIZE - 1.0)) / scale
                foot_v = y0 + float(pred_norm[1] * (CROP_SIZE - 1.0)) / scale
                pt_m = project_points(h_mat, np.array([[foot_u, foot_v]], dtype=np.float32))[0]
                xm_raw, ym_raw = float(pt_m[0]), float(pt_m[1])
                if 0.0 <= xm_raw <= COURT_W and HALF_L <= ym_raw <= COURT_L:
                    accepted, sx, sy, _innov, _acc = kalman.gate_and_update(t_sec, xm_raw, ym_raw, max_accel_mps2=42.0)
                    if accepted:
                        prev_pos_m = (sx, sy)
                hk_ms = (time.perf_counter() - th0) * 1000.0
                t_hk_ms.append(hk_ms)
                t_total_sample_ms.append(read_ms + fg_ms + cnn_ms + hk_ms)
                detected += 1
            f_idx += 1
    finally:
        cap.release()

    wall_sec = time.perf_counter() - t_wall0
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    s_read = _stats_ms(t_read_ms)
    s_fg = _stats_ms(t_fg_ms)
    s_cnn = _stats_ms(t_cnn_ms)
    s_hk = _stats_ms(t_hk_ms)
    s_tot = _stats_ms(t_total_sample_ms)
    compute_fps = round(1000.0 / s_tot["mean_ms"], 2) if s_tot["mean_ms"] > 0 else 0.0
    effective_fps = round(sampled / max(1e-6, wall_sec), 2)

    return {
        "video_name": video_path.name,
        "court_config": court_config_path.name,
        "bench_duration_sec": round(float(bench_duration_sec), 2),
        "sample_fps": round(1.0 / (step / in_fps), 2),
        "sampled_frames": sampled,
        "cnn_detected_frames": detected,
        "wall_time_sec": round(wall_sec, 2),
        "stages_ms": {
            "video_read": s_read,
            "fg_lab_roi": s_fg,
            "cnn_flip_tta": s_cnn,
            "homography_kalman": s_hk,
            "total_per_sample": s_tot,
        },
        "compute_fps": compute_fps,
        "effective_wall_fps": effective_fps,
        "peak_python_heap_mb": round(peak_py_bytes / (1024.0 * 1024.0), 2),
        "peak_process_rss_mb": _get_process_rss_mb(),
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
            "device": str(device),
            "cpu_count": os.cpu_count(),
        },
    }


def _clone_base_rows(raw_rows: list[dict]) -> list[dict]:
    out = []
    for r in raw_rows:
        out.append({
            "frame_idx": int(r["frame_idx"]),
            "time_sec": float(r["time_sec"]),
            "dt_sec": float(r.get("dt_sec") or 0.2),
            "status": r["status"],
            "contact_state": "lost",
            "confidence": r.get("confidence", ""),
            "is_airborne": False,
            "foot_u": r.get("foot_u", ""),
            "foot_v": r.get("foot_v", ""),
            "x_m_raw": r.get("x_m_raw", ""),
            "y_m_raw": r.get("y_m_raw", ""),
            "x_m": "",
            "y_m": "",
            "speed_mps": "",
            "accel_mps2": "",
            "bbox_x": r.get("bbox_x", ""),
            "bbox_y": r.get("bbox_y", ""),
            "bbox_w": r.get("bbox_w", ""),
            "bbox_h": r.get("bbox_h", ""),
        })
    return out


def _pack_ablation_entry(stats: dict, outliers_filtered: int, sharp_turn_skipped: int = 0) -> dict:
    return {
        "total_sampled_frames": stats["total_sampled_frames"],
        "valid_points": stats["valid_points"],
        "floor_contact_points": stats["floor_contact_points"],
        "outliers_filtered": int(outliers_filtered),
        "airborne_count": stats["airborne_count"],
        "airborne_events_count": stats["airborne_events_count"],
        "uncertain_count": stats["uncertain_count"],
        "interpolated_count": stats["interpolated_count"],
        "sharp_turn_gaps_skipped": int(sharp_turn_skipped),
        "total_distance_m": stats["total_distance_m"],
        "mean_speed_mps": stats["mean_speed_mps"],
        "p95_speed_mps": stats["p95_speed_mps"],
        "max_speed_mps_filtered": stats["max_speed_mps_filtered"],
        "active_time_sec": stats["active_time_sec"],
        "lost_time_sec": stats["lost_time_sec"],
        "floor_heatmap_time_sec": stats["floor_heatmap_time_sec"],
        "analyzed_span_sec": stats["analyzed_span_sec"],
        "coverage_pct": stats["coverage_pct"],
        "floor_coverage_pct": stats["floor_coverage_pct"],
    }


def run_postprocess_ablation(csv_path: Path, target_duration_sec: float = 600.0) -> dict:
    """So sanh 3 cau hinh hau xu ly tu cung du lieu toa do CNN tho (x_m_raw, y_m_raw)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Khong tim thay file CSV 10 phut: {csv_path}")
    with csv_path.open("r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    # 1. CNN tho (chi Homography, khong Kalman, khong tach bat nhay/uncertain, khong noi suy)
    rows_raw = _clone_base_rows(raw_rows)
    for r in rows_raw:
        if r["x_m_raw"] != "" and r["y_m_raw"] != "":
            xm, ym = float(r["x_m_raw"]), float(r["y_m_raw"])
            if 0.0 <= xm <= COURT_W and HALF_L <= ym <= COURT_L:
                r["status"] = "predicted"
                r["contact_state"] = "ground_contact"
                r["x_m"] = round(xm, 3)
                r["y_m"] = round(ym, 3)
                continue
        r["contact_state"] = "lost"
        r["status"] = r["status"] if r["status"].startswith("lost_") else "lost_no_player"
    st_raw = compute_timestamp_analytics(rows_raw, target_duration_sec=target_duration_sec, default_dt_sec=0.2)
    assert abs((st_raw["active_time_sec"] + st_raw["lost_time_sec"]) - target_duration_sec) <= 0.05

    # 2. CNN + Kalman 2D (loc van toc & gia toc, chua tach bat nhay/uncertain/noi suy)
    def _apply_kalman(rows_in: list[dict]) -> int:
        kf = NearCourtKalman2D(process_noise=2.8, meas_noise=0.08, max_consecutive_rejects=3)
        outliers = 0
        for r in rows_in:
            if r["status"] in ("lost_camera_cut", "lost_camera_shift", "lost_no_player", "lost_multi_blob", "lost_out_of_court"):
                r["contact_state"] = "lost"
                if r["status"] in ("lost_camera_cut", "lost_camera_shift"):
                    kf.clear()
                continue
            if r["x_m_raw"] == "" or r["y_m_raw"] == "":
                r["status"] = "lost_no_player"
                r["contact_state"] = "lost"
                continue
            xm, ym = float(r["x_m_raw"]), float(r["y_m_raw"])
            accepted, sx, sy, _innov, accel = kf.gate_and_update(float(r["time_sec"]), xm, ym, max_accel_mps2=42.0)
            r["accel_mps2"] = accel
            if not accepted:
                outliers += 1
                r["status"] = "lost_outlier"
                r["contact_state"] = "lost"
            else:
                r["status"] = "predicted"
                r["contact_state"] = "ground_contact"
                r["x_m"] = round(sx, 3)
                r["y_m"] = round(sy, 3)
        return outliers

    rows_kf = _clone_base_rows(raw_rows)
    outliers_kf = _apply_kalman(rows_kf)
    st_kf = compute_timestamp_analytics(rows_kf, target_duration_sec=target_duration_sec, default_dt_sec=0.2)
    assert abs((st_kf["active_time_sec"] + st_kf["lost_time_sec"]) - target_duration_sec) <= 0.05

    # 3. Pipeline day du (CNN + Kalman 2D + tach uncertain/airborne + noi suy ngan chong ngoat gap)
    rows_full = _clone_base_rows(raw_rows)
    outliers_full = _apply_kalman(rows_full)
    classify_uncertain_frames(rows_full, min_confidence=0.35)
    detect_airborne_frames(rows_full)
    _interp_n, skip_turn = interpolate_short_gaps(rows_full, max_gap_sec=0.65, max_gap_dist_m=3.0)
    st_full = compute_timestamp_analytics(rows_full, target_duration_sec=target_duration_sec, default_dt_sec=0.2)
    assert abs((st_full["active_time_sec"] + st_full["lost_time_sec"]) - target_duration_sec) <= 0.05

    return {
        "source_csv": csv_path.name,
        "target_duration_sec": float(target_duration_sec),
        "raw_cnn_homography": _pack_ablation_entry(st_raw, outliers_filtered=0),
        "cnn_kalman_2d": _pack_ablation_entry(st_kf, outliers_filtered=outliers_kf),
        "full_pipeline": _pack_ablation_entry(st_full, outliers_filtered=outliers_full, sharp_turn_skipped=skip_turn),
    }


def main() -> None:
    defaults = get_default_paths()
    parser = argparse.ArgumentParser(description="Do hieu nang tung tang va ablation hau xu ly.")
    parser.add_argument("--video", type=Path, required=True, help="Duong dan video test (.mp4).")
    parser.add_argument("--court-config", type=Path, default=None, help="File cau hinh Homography JSON.")
    parser.add_argument("--bg-image", type=Path, default=None, help="Anh nen trung vi (bo trong se tu tinh).")
    parser.add_argument("--model", type=Path, default=defaults["default_model"])
    parser.add_argument("--csv-10min", type=Path, default=defaults["outputs"] / "near_positions_10min.csv")
    parser.add_argument("--out-json", type=Path, default=defaults["outputs"] / "benchmark_ablation.json")
    parser.add_argument("--bench-duration-sec", type=float, default=60.0)
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--target-duration-sec", type=float, default=600.0)
    args = parser.parse_args()

    court_cfg = args.court_config or get_video_config_path(defaults["configs"], args.video)
    bench = benchmark_stages(
        video_path=args.video,
        court_config_path=court_cfg,
        model_path=args.model,
        bg_image_path=args.bg_image,
        bench_duration_sec=args.bench_duration_sec,
        sample_fps=args.sample_fps,
    )
    ablation = run_postprocess_ablation(args.csv_10min, target_duration_sec=args.target_duration_sec)

    payload = {
        "latency_benchmark": bench,
        "postprocess_ablation_10min": ablation,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    sm = bench["stages_ms"]
    print(
        f"[BENCH] {bench['sampled_frames']} mau ({bench['bench_duration_sec']}s) | "
        f"read={sm['video_read']['mean_ms']}ms | fg={sm['fg_lab_roi']['mean_ms']}ms | "
        f"cnn={sm['cnn_flip_tta']['mean_ms']}ms | hk={sm['homography_kalman']['mean_ms']}ms | "
        f"total={sm['total_per_sample']['mean_ms']}ms | fps={bench['compute_fps']} (wall={bench['effective_wall_fps']}) | "
        f"rss={bench['peak_process_rss_mb']} MB"
    )
    for key in ("raw_cnn_homography", "cnn_kalman_2d", "full_pipeline"):
        e = ablation[key]
        print(
            f"[ABLATION] {key:<20} valid={e['valid_points']} floor={e['floor_contact_points']} "
            f"out={e['outliers_filtered']} dist={e['total_distance_m']}m "
            f"sp={e['mean_speed_mps']}/{e['max_speed_mps_filtered']}m/s "
            f"act+lost={e['active_time_sec']}+{e['lost_time_sec']}={e['analyzed_span_sec']}s"
        )
    print(f"[LUU] {args.out_json}")


if __name__ == "__main__":
    main()
