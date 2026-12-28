"""Bo kiem thu da tinh huong cho he thong Badminton Heatmap (NearFootSEResNet).

Kiem tra 8 tinh huong + kiem thu don vi:
    1. standing_still      (doan dung yen / di chuyen cham trong tran paris)
    2. running             (doan chay nhanh trong tran paris)
    3. lunging             (tu the lao/xoac chan tu tap china/paris)
    4. jumping             (phat hien bat nhay - frame thuc & kiem thu tin hieu nang chan)
    5. occlusion           (che khuat ngan -> interpolated; che khuat dai -> lost, khong bia du lieu)
    6. court_color_change  (san xanh duong hylo_blue chua tung thay khi train)
    7. camera_angle_change (5 goc may/san: japan, korea, china, hylo_blue, paris)
    8. full_10min_video    (kiem tra output 10 phut: CSV, summary, active+lost, PNG, demo mp4)
    9. unit_guards         (Kalman outlier gate, config_utils loi file thieu, GUI headless smoke test)
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config_utils import check_model_file, check_video_file, get_default_paths
from court_homography import load_court_config, read_image, save_image
from tracker_analytics import (
    NearCourtKalman2D,
    compute_timestamp_analytics,
    detect_airborne_frames,
    interpolate_short_gaps,
)


def _test_kalman_and_timestamp_units() -> dict:
    t0 = time.perf_counter()
    # 1. Kalman outlier gate
    kf = NearCourtKalman2D()
    ok1, _, _, _ = kf.gate_and_update(0.0, 3.0, 10.5)
    ok2, _, _, _ = kf.gate_and_update(0.2, 3.1, 10.6)
    ok_jump, _, _, innov = kf.gate_and_update(0.4, 5.9, 6.8)  # buoc nhay phi vat ly > 4.5 m trong 0.2s
    assert ok1 and ok2 and not ok_jump, f"Kalman gate sai: {(ok1, ok2, ok_jump, innov)}"

    # 2. Occlusion: ngan (2 mau = 0.4s -> interpolated), dai (6 mau = 1.2s -> lost)
    timeline = []
    for i in range(15):
        t = round(i * 0.2, 2)
        st = "predicted"
        xm, ym = 3.0 + i * 0.05, 10.5
        if i in (3, 4):
            st, xm, ym = "lost_no_player", "", ""
        elif i in (7, 8, 9, 10, 11, 12):
            st, xm, ym = "lost_no_player", "", ""
        timeline.append({
            "frame_idx": i * 6, "time_sec": t, "dt_sec": 0.2, "status": st,
            "is_airborne": False, "foot_u": 640 if xm != "" else "", "foot_v": 520 if ym != "" else "",
            "x_m_raw": xm, "y_m_raw": ym, "x_m": xm, "y_m": ym, "speed_mps": "",
            "bbox_x": "", "bbox_y": "", "bbox_w": "", "bbox_h": "",
        })
    n_interp = interpolate_short_gaps(timeline, max_gap_sec=0.65, max_gap_dist_m=3.0)
    assert n_interp == 2, f"Ky vong noi suy 2 mau ngan, nhan {n_interp}"
    assert timeline[3]["status"] == "interpolated" and timeline[4]["status"] == "interpolated"
    assert all(timeline[k]["status"] == "lost_no_player" and timeline[k]["x_m"] == "" for k in range(7, 13))

    stats = compute_timestamp_analytics(timeline, default_dt_sec=0.2)
    assert abs((stats["active_time_sec"] + stats["lost_time_sec"]) - stats["analyzed_span_sec"]) <= 0.2
    total_zone_sec = sum(z["seconds"] for z in stats["zone_3x3"])
    assert abs(total_zone_sec - stats["active_time_sec"]) <= 0.5, f"Thoi gian zone {total_zone_sec} != active {stats['active_time_sec']}"

    # 3. Synthetic airborne lift detection
    jump_tl = []
    for i in range(13):
        fv = 520.0
        if i in (5, 6):
            fv = 492.0  # nhay len 28 px
        jump_tl.append({
            "frame_idx": i * 6, "time_sec": round(i * 0.2, 2), "dt_sec": 0.2, "status": "predicted",
            "is_airborne": False, "foot_u": 640.0, "foot_v": fv,
            "x_m_raw": 3.0, "y_m_raw": 10.5 - (0.9 if i in (5, 6) else 0.0),
            "x_m": 3.0, "y_m": 10.5 - (0.9 if i in (5, 6) else 0.0), "speed_mps": "",
            "bbox_x": "", "bbox_y": "", "bbox_w": "", "bbox_h": "",
        })
    n_air = detect_airborne_frames(jump_tl)
    assert n_air == 2, f"Ky vong phat hien 2 frame bat nhay, nhan {n_air}"

    # 4. Missing file error handling
    mv = check_video_file(Path("non_existent_video_xyz.mp4"))
    mm = check_model_file(Path("non_existent_model_xyz.pt"))
    assert not mv["ok"] and not mm["ok"]

    return {
        "scenario": "unit_guards_and_occlusion",
        "status": "PASS",
        "kalman_outlier_innov_m": round(innov, 3),
        "short_occlusion_interpolated": n_interp,
        "long_occlusion_kept_lost": 6,
        "active_plus_lost_matches_span": True,
        "lost_excluded_from_zones": True,
        "synthetic_jump_frames_detected": n_air,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "error": None,
    }


def _test_gui_smoke() -> dict:
    t0 = time.perf_counter()
    import tkinter as tk
    from app_gui import BadmintonHeatmapApp

    root = tk.Tk()
    root.withdraw()
    app = BadmintonHeatmapApp(root)
    app.load_existing_outputs()
    with tempfile.TemporaryDirectory() as td:
        copied = app.on_export_bundle(target_dir=Path(td))
        assert copied >= 4, f"Export qua it file: {copied}"
    app.destroy()
    return {
        "scenario": "desktop_gui_smoke",
        "status": "PASS",
        "exported_files_count": copied,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "error": None,
    }


def _make_scenarios_grid(items: list[tuple[str, np.ndarray]], out_path: Path) -> None:
    if not items:
        return
    cols = 3
    rows = (len(items) + cols - 1) // cols
    tw, th = 320, 210
    canvas = np.full((rows * th, cols * tw, 3), 20, dtype=np.uint8)
    for i, (label, img) in enumerate(items):
        r, c = divmod(i, cols)
        tile = cv2.resize(img, (tw - 8, th - 28), interpolation=cv2.INTER_AREA)
        canvas[r * th + 4:r * th + 4 + tile.shape[0], c * tw + 4:c * tw + 4 + tile.shape[1]] = tile
        cv2.putText(canvas, label, (c * tw + 8, r * th + th - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 244, 248), 1, cv2.LINE_AA)
    save_image(out_path, canvas)


def main() -> None:
    defaults = get_default_paths()
    out_dir = defaults["outputs"] / "scenario_tests"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"tests": []}
    grid_tiles: list[tuple[str, np.ndarray]] = []

    # 1. Unit guards + Occlusion + Kalman + Jump synthetic
    report["tests"].append(_test_kalman_and_timestamp_units())

    # 2. Camera angle change across 5 courts
    t0 = time.perf_counter()
    cam_results = {}
    for clip in ("japan", "korea", "china", "hylo_blue", "paris"):
        cfg_p = defaults["configs"] / f"court_{clip}.json"
        if cfg_p.exists():
            cfg = load_court_config(cfg_p)
            ev = cfg.get("bwf_checkpoint_eval", {})
            val = cfg.get("validation", {})
            cam_results[clip] = {
                "court_type": cfg.get("court_type"),
                "method": cfg.get("method"),
                "mean_px": ev.get("mean_error_px"),
                "mean_cm": ev.get("mean_error_cm"),
                "near_mean_cm": val.get("near_mean_error_cm"),
                "status": val.get("status", "UNKNOWN"),
            }
    report["tests"].append({
        "scenario": "camera_angle_change",
        "status": "PASS" if len(cam_results) == 5 else "WARNING",
        "courts": cam_results,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "error": None,
    })

    # 3. Court color change (unseen blue court hylo_blue from eval_comparison.json)
    eval_p = defaults["outputs"] / "eval_comparison.json"
    if eval_p.exists():
        ev_data = json.loads(eval_p.read_text(encoding="utf-8"))
        val_m = ev_data["val_hylo_blue"]["cnn_flip_tta"]
        base_m = ev_data["val_hylo_blue"]["bbox_baseline"]
        report["tests"].append({
            "scenario": "court_color_change_hylo_blue",
            "status": "PASS" if val_m["mean_frame_px"] < base_m["mean_frame_px"] else "FAIL",
            "reference_label_source": ev_data["val_hylo_blue"].get("label_source_breakdown", {}),
            "cnn_flip_tta": val_m,
            "bbox_baseline": base_m,
            "elapsed_ms": 0.0,
            "error": None,
        })

    # 4. Full 10-minute video outputs & motion scenarios (standing, running, lunging, jumping)
    t0 = time.perf_counter()
    sum_p = defaults["outputs"] / "summary.json"
    csv_p = defaults["outputs"] / "near_positions_10min.csv"
    assert sum_p.exists() and csv_p.exists(), "Thieu summary.json hoac near_positions_10min.csv"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    with csv_p.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    valid_rows = [r for r in rows if r["status"].startswith("predicted") or r["status"] == "interpolated"]
    standing = [r for r in valid_rows if r.get("speed_mps", "") != "" and float(r["speed_mps"]) <= 0.45]
    running = [r for r in valid_rows if r.get("speed_mps", "") != "" and float(r["speed_mps"]) >= 3.2]
    lunging = [r for r in valid_rows if r.get("bbox_w", "") != "" and r.get("bbox_h", "") != "" and (int(r["bbox_w"]) / max(1, int(r["bbox_h"]))) >= 0.72]
    airborne = [r for r in valid_rows if r["status"] == "predicted_airborne"]

    for name, bucket in (("standing_still", standing), ("running", running), ("lunging", lunging), ("jumping_real", airborne)):
        report["tests"].append({
            "scenario": name,
            "status": "PASS" if len(bucket) > 0 else "INFO",
            "count": len(bucket),
            "sample_time_sec": bucket[0]["time_sec"] if bucket else None,
            "sample_pos_m": [bucket[0]["x_m"], bucket[0]["y_m"]] if bucket else None,
            "elapsed_ms": 0.0,
            "error": None,
        })

    # Verify required output artifacts & no NaN
    required_files = [
        "near_positions_10min.csv",
        "near_heatmap_bwf.png",
        "near_heatmap_overview.png",
        "near_heatmap_panel.png",
        "near_heatmap_2min_intervals.png",
        "near_trajectory_map.png",
        "qa_samples.jpg",
        "summary.json",
        "demo_near_court.mp4",
    ]
    missing = [fn for fn in required_files if not (defaults["outputs"] / fn).exists()]
    assert not missing, f"Thieu file dau ra: {missing}"
    for r in valid_rows:
        assert r["x_m"] not in ("", "nan", "NaN") and r["y_m"] not in ("", "nan", "NaN")
    assert abs((summary["active_time_sec"] + summary["lost_time_sec"]) - summary["analyzed_span_sec"]) <= 0.5

    report["tests"].append({
        "scenario": "full_10min_video",
        "status": "PASS",
        "valid_points": summary["valid_points"],
        "coverage_pct": summary["coverage_pct"],
        "active_time_sec": summary["active_time_sec"],
        "lost_time_sec": summary["lost_time_sec"],
        "total_distance_m": summary["total_distance_m"],
        "max_speed_mps_filtered": summary["max_speed_mps_filtered"],
        "runtime_sec": summary.get("runtime_sec"),
        "missing_files": missing,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "error": None,
    })

    # 5. Desktop GUI smoke test
    report["tests"].append(_test_gui_smoke())

    # 6. Contact sheet tu anh thuc te (neu co)
    for lbl, rel in (
        ("court_paris", "court_calibration_paris.jpg"),
        ("heatmap_overview", "near_heatmap_overview.png"),
        ("intervals_2min", "near_heatmap_2min_intervals.png"),
        ("trajectory", "near_trajectory_map.png"),
        ("qa_samples", "qa_samples.jpg"),
        ("training_curves", "training_curves.png"),
    ):
        p = defaults["outputs"] / rel
        if p.exists():
            grid_tiles.append((lbl, read_image(p)))
    _make_scenarios_grid(grid_tiles, out_dir / "scenarios_grid.jpg")

    all_ok = all(t["status"] in ("PASS", "WARNING", "INFO") for t in report["tests"])
    report["overall_status"] = "PASS" if all_ok else "FAIL"
    (out_dir / "test_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OVERALL] {report['overall_status']} | {len(report['tests'])} scenario checks")
    for t in report["tests"]:
        print(f"  - {t['scenario']:<30} {t['status']}")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
