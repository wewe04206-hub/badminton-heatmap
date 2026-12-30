"""Unit tests: thong ke thoi gian chinh xac (60/120/300/600s), Kalman van toc + gia toc,
noi suy bao ve pha doi huong, tach airborne/uncertain, camera shift va kiem tra deploy.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from build_near_dataset import extract_foreground_mask
from config_utils import check_model_file, check_video_file, get_default_paths
from court_homography import check_homography_stability, detect_camera_shift, load_court_config, project_points, read_image
from tracker_analytics import (
    NearCourtKalman2D,
    classify_uncertain_frames,
    compute_timestamp_analytics,
    detect_airborne_frames,
    interpolate_short_gaps,
)


def _make_row(i: int, t: float, status: str = "predicted", cs: str = "ground_contact", xm=3.0, ym=10.5, foot_v=520.0, conf=0.85) -> dict:
    return {
        "frame_idx": i * 6,
        "time_sec": round(t, 4),
        "dt_sec": 0.2,
        "status": status,
        "contact_state": cs,
        "confidence": conf if xm != "" else "",
        "is_airborne": cs == "airborne",
        "foot_u": 640.0 if xm != "" else "",
        "foot_v": foot_v if xm != "" else "",
        "x_m_raw": xm,
        "y_m_raw": ym,
        "x_m": xm,
        "y_m": ym,
        "speed_mps": "",
        "accel_mps2": "",
        "bbox_x": "",
        "bbox_y": "",
        "bbox_w": "",
        "bbox_h": "",
    }


def _run_one(name: str, fn) -> dict:
    t0 = time.perf_counter()
    try:
        details = fn()
        return {
            "group": "unit",
            "name": name,
            "status": "PASS",
            "details": details,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": None,
        }
    except Exception as exc:
        return {
            "group": "unit",
            "name": name,
            "status": "FAIL",
            "details": {},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": str(exc),
        }


def test_exact_durations() -> dict:
    results = {}
    for dur in (60, 120, 300, 600):
        # Co tinh chen them 1 mau tai t = dur de kiem chung KHONG tao khoang thua (vi du 10-12 phut)
        n = int(dur * 5) + 1
        tl = []
        for i in range(n):
            t = i * 0.2
            if 10 <= i <= 14:
                tl.append(_make_row(i, t, status="lost_no_player", cs="lost", xm="", ym=""))
            else:
                tl.append(_make_row(i, t, xm=3.0, ym=10.5))
        st = compute_timestamp_analytics(tl, target_duration_sec=float(dur), default_dt_sec=0.2)
        exp_bins = max(1, int(np.ceil(dur / 120.0 - 1e-9)))
        assert st["analyzed_span_sec"] == float(dur), f"dur={dur}: span={st['analyzed_span_sec']}"
        assert abs((st["active_time_sec"] + st["lost_time_sec"]) - float(dur)) <= 0.02, f"dur={dur}: act+lost={st['active_time_sec']+st['lost_time_sec']}"
        assert len(st["intervals_2min"]) == exp_bins, f"dur={dur}: bins={len(st['intervals_2min'])} != {exp_bins}"
        if dur == 600:
            assert all("10–12" not in b["label"] for b in st["intervals_2min"]), "Phat sinh khoang 10-12 phut!"
        zone_sum = sum(z["seconds"] for z in st["zone_3x3"])
        assert abs(zone_sum - st["floor_heatmap_time_sec"]) <= 0.05, f"dur={dur}: zone_sum={zone_sum} != floor={st['floor_heatmap_time_sec']}"
        results[f"{dur}s"] = {
            "span": st["analyzed_span_sec"],
            "active": st["active_time_sec"],
            "lost": st["lost_time_sec"],
            "bins": len(st["intervals_2min"]),
        }
    return results


def test_missing_frames_and_jitter() -> dict:
    # Co tinh thieu frame tu t=2.0 -> t=5.0 (3.0s) va timestamp khong deu
    ts = [0.0, 0.18, 0.41, 0.62, 0.85, 1.05, 5.05, 5.26, 5.49, 5.71, 5.90]
    tl = [_make_row(i, t, xm=3.0, ym=10.5) for i, t in enumerate(ts)]
    st = compute_timestamp_analytics(tl, target_duration_sec=10.0, default_dt_sec=0.2, max_valid_dt_sec=0.6)
    assert abs((st["active_time_sec"] + st["lost_time_sec"]) - 10.0) <= 0.02
    assert st["lost_time_sec"] >= 7.0, f"Ky vong thoi gian thieu frame & duoi video tinh vao lost, nhan {st['lost_time_sec']}"
    return {"active_sec": st["active_time_sec"], "lost_sec": st["lost_time_sec"], "span_sec": st["analyzed_span_sec"]}


def test_kalman_velocity_accel_recovery() -> dict:
    kf = NearCourtKalman2D(max_consecutive_rejects=3)
    ok1, _, _, _, _ = kf.gate_and_update(0.0, 3.0, 10.5)
    ok2, _, _, _, _ = kf.gate_and_update(0.2, 3.05, 10.5)
    # 1. Outlier buoc nhay lon
    ok_jump, _, _, innov, _ = kf.gate_and_update(0.4, 5.8, 7.0)
    # 2. Hoi phuc sau 1 outlier don le (khong khoa chet)
    ok_rec, _, _, _, _ = kf.gate_and_update(0.4, 3.10, 10.5)
    # 3. Gia toc qua lon trong dt=0.2s (vx nhay tu ~0.25 -> 10 m/s => a ~ 48 m/s^2 > 28)
    ok_acc, _, _, _, acc = kf.gate_and_update(0.6, 5.10, 10.5)
    # 4. Tu dong reset sau 3 lan reject lien tiep (dung diem xa ngoai cong van toc o ca 3 khung)
    kf2 = NearCourtKalman2D(max_consecutive_rejects=3)
    kf2.gate_and_update(0.0, 0.2, 7.0)
    kf2.gate_and_update(0.2, 0.2, 7.05)
    r1 = kf2.gate_and_update(0.4, 5.9, 13.2)[0]
    r2 = kf2.gate_and_update(0.6, 5.9, 13.2)[0]
    r3 = kf2.gate_and_update(0.8, 5.9, 13.2)[0]
    r4 = kf2.gate_and_update(1.0, 5.9, 13.2)[0]
    assert ok1 and ok2 and not ok_jump and ok_rec and not ok_acc
    assert (not r1) and (not r2) and (not r3) and r4, f"Anti-lockout reset sai: {(r1, r2, r3, r4)}"
    return {"outlier_innov_m": round(innov, 3), "accel_rejected_mps2": acc, "recovered_after_3_rejects": r4}


def test_interpolation_guards() -> dict:
    # A. Khoang ngan thang (2 mau = 0.4s) -> noi suy
    tl = [_make_row(i, i * 0.2, xm=2.0 + i * 0.08, ym=10.5) for i in range(16)]
    for i in (3, 4):
        tl[i]["status"], tl[i]["contact_state"], tl[i]["x_m"], tl[i]["y_m"] = "lost_no_player", "lost", "", ""
    # B. Khoang dai (5 mau = 1.0s) -> giu lost
    for i in range(7, 12):
        tl[i]["status"], tl[i]["contact_state"], tl[i]["x_m"], tl[i]["y_m"] = "lost_no_player", "lost", "", ""
    n_int, n_skip = interpolate_short_gaps(tl)
    assert n_int == 2 and tl[3]["contact_state"] == "interpolated" and tl[4]["contact_state"] == "interpolated"
    assert all(tl[k]["contact_state"] == "lost" and tl[k]["x_m"] == "" for k in range(7, 12))

    # C. Doi huong dot ngot (> 110 do) -> KHONG noi suy
    tl_turn = [
        _make_row(0, 0.0, xm=2.0, ym=10.5),
        _make_row(1, 0.2, xm=2.8, ym=10.5),  # +4 m/s
        _make_row(2, 0.4, status="lost_no_player", cs="lost", xm="", ym=""),
        _make_row(3, 0.6, xm=2.8, ym=10.5),
        _make_row(4, 0.8, xm=2.0, ym=10.5),  # -4 m/s (180 deg reversal)
    ]
    ni_t, ns_t = interpolate_short_gaps(tl_turn)
    assert ni_t == 0 and ns_t == 1 and tl_turn[2]["contact_state"] == "lost"

    # D. Camera shift -> KHONG noi suy
    tl_cam = [
        _make_row(0, 0.0, xm=3.0, ym=10.5),
        _make_row(1, 0.2, status="lost_camera_shift", cs="lost", xm="", ym=""),
        _make_row(2, 0.4, xm=3.1, ym=10.5),
    ]
    ni_c, _ = interpolate_short_gaps(tl_cam)
    assert ni_c == 0 and tl_cam[1]["contact_state"] == "lost"
    return {"short_interpolated": n_int, "long_kept_lost": 5, "sharp_turn_skipped": ns_t, "cam_shift_skipped": True}


def test_airborne_and_uncertain_exclusion() -> dict:
    tl = []
    for i in range(15):
        fv = 490.0 if i in (5, 6) else 520.0
        conf = 0.20 if i == 11 else 0.85
        ym = 9.5 if i in (5, 6) else 10.5
        tl.append(_make_row(i, i * 0.2, xm=3.0, ym=ym, foot_v=fv, conf=conf))
    n_unc = classify_uncertain_frames(tl, min_confidence=0.35)
    n_air_f, n_air_ev = detect_airborne_frames(tl)
    st = compute_timestamp_analytics(tl, target_duration_sec=3.0, default_dt_sec=0.2)
    assert n_unc == 1 and n_air_f == 2 and n_air_ev == 1
    assert st["airborne_time_sec"] > 0 and st["uncertain_time_sec"] > 0
    zone_sum = sum(z["seconds"] for z in st["zone_3x3"])
    assert abs(zone_sum - st["floor_heatmap_time_sec"]) <= 0.02
    assert st["floor_heatmap_time_sec"] < st["active_time_sec"], "Airborne phai tach khoi floor_heatmap_time_sec!"
    assert abs((st["active_time_sec"] + st["lost_time_sec"]) - 3.0) <= 0.02
    return {
        "uncertain_frames": n_unc,
        "airborne_frames": n_air_f,
        "airborne_events": n_air_ev,
        "floor_time_sec": st["floor_heatmap_time_sec"],
        "active_time_sec": st["active_time_sec"],
        "lost_time_sec": st["lost_time_sec"],
    }


def test_camera_shift_and_stability() -> dict:
    defaults = get_default_paths()
    cfg_p = defaults["configs"] / "court_paris.json"
    cfg = load_court_config(cfg_p)
    stab = check_homography_stability(cfg["corners_px"], cfg["H"])
    assert stab["max_near_drift_cm_per_px"] is not None and stab["max_near_drift_cm_per_px"] < 10.0

    # Test phat hien dich goc may tren anh nen that (neu co)
    bg_p = defaults["calib_verify"] / "bg_paris.jpg"
    shift_detected = None
    if bg_p.exists():
        bg = read_image(bg_p)
        same_sh, same_sc = detect_camera_shift(bg, bg, cfg)
        mat = cv2.getRotationMatrix2D((bg.shape[1] * 0.5, bg.shape[0] * 0.5), 4.5, 1.12)
        warped = cv2.warpAffine(bg, mat, (bg.shape[1], bg.shape[0]))
        diff_sh, diff_sc = detect_camera_shift(warped, bg, cfg)
        assert (not same_sh) and diff_sh, f"Camera shift sai: same={(same_sh, same_sc)}, diff={(diff_sh, diff_sc)}"
        shift_detected = {"same_score": same_sc, "warped_score": diff_sc, "detected": diff_sh}
    return {"stability": stab, "camera_shift": shift_detected}


def test_roi_mask_speed_and_portability() -> dict:
    defaults = get_default_paths()
    cfg = load_court_config(defaults["configs"] / "court_paris.json")
    poly = project_points(cfg["H_inv"], np.array([[-0.45, 6.55], [6.55, 6.55], [6.55, 13.95], [-0.45, 13.95]], dtype=np.float32))
    frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
    bg = np.full((720, 1280, 3), 90, dtype=np.uint8)
    cv2.rectangle(frame, (600, 460), (660, 580), (240, 240, 240), -1)
    mask = extract_foreground_mask(frame, bg, poly)
    assert mask.shape == (720, 1280) and int(np.count_nonzero(mask)) > 3000

    # Kiem tra file thieu / loi
    mv = check_video_file(Path("missing_xyz.mp4"))
    mm = check_model_file(Path("missing_xyz.pt"))
    assert (not mv["ok"]) and (not mm["ok"])
    with tempfile.TemporaryDirectory() as td:
        bad_v = Path(td) / "corrupt.mp4"
        bad_m = Path(td) / "corrupt.pt"
        bad_v.write_bytes(b"not a video")
        bad_m.write_bytes(b"not a model")
        assert (not check_video_file(bad_v)["ok"]) and (not check_model_file(bad_m)["ok"])

    # Khong co duong dan may ca nhan trong src/ va tests/
    bad_hits = []
    for folder in (PROJECT_ROOT / "src", PROJECT_ROOT / "tests"):
        for pyf in folder.glob("*.py"):
            if pyf.name == "test_time_and_tracking.py":
                continue
            txt = pyf.read_text(encoding="utf-8")
            for pat in ("D:\\Temp", "D:/Temp", "C:\\Users\\Admin", "C:/Users/Admin"):
                if pat in txt:
                    bad_hits.append(f"{pyf.name}:{pat}")
    assert not bad_hits, f"Phat hien duong dan cung: {bad_hits}"
    return {"mask_fg_pixels": int(np.count_nonzero(mask)), "hardcoded_paths": 0}


def test_runner_skip_and_require_e2e_semantics() -> dict:
    sys.path.insert(0, str(PROJECT_ROOT / "tests"))
    from test_e2e_pipeline import _e2e_video_segment, _run_one, test_gui_full_export

    missing_dir = PROJECT_ROOT / "nonexistent_videos_dir_check"
    # 1. Thieu video khi khong bat require_e2e -> phai la SKIP, khong duoc tinh la PASS
    res_skip = _run_one(
        "mock_missing_video_skip",
        lambda: _e2e_video_segment(
            "no_such_match.mp4",
            "court_paris.json",
            "bg_paris.jpg",
            5.0,
            require_e2e=False,
            video_dir_override=missing_dir,
        ),
    )
    assert res_skip["status"] == "SKIP", f"Ky vong SKIP nhung nhan {res_skip['status']}"

    # 2. Thieu video khi require_e2e=True -> phai la FAIL
    res_fail = _run_one(
        "mock_missing_video_require_e2e",
        lambda: _e2e_video_segment(
            "no_such_match.mp4",
            "court_paris.json",
            "bg_paris.jpg",
            5.0,
            require_e2e=True,
            video_dir_override=missing_dir,
        ),
    )
    assert res_fail["status"] == "FAIL", f"Ky vong FAIL khi require_e2e=True nhung nhan {res_fail['status']}"

    # 3. Moi truong headless GUI -> phai la SKIP sach se (khong crash va khong gia mao PASS)
    res_gui_hl = _run_one("mock_headless_gui", lambda: test_gui_full_export(force_headless=True))
    assert res_gui_hl["status"] == "SKIP", f"Ky vong SKIP o che do headless nhung nhan {res_gui_hl['status']}"
    return {
        "missing_video_default": res_skip["status"],
        "missing_video_require_e2e": res_fail["status"],
        "headless_gui_fallback": res_gui_hl["status"],
    }


def run_all_unit_tests() -> list[dict]:
    return [
        _run_one("exact_time_durations_60_120_300_600", test_exact_durations),
        _run_one("missing_frames_and_irregular_timestamps", test_missing_frames_and_jitter),
        _run_one("kalman_velocity_accel_and_recovery", test_kalman_velocity_accel_recovery),
        _run_one("interpolation_guards_and_sharp_turns", test_interpolation_guards),
        _run_one("airborne_and_uncertain_exclusion", test_airborne_and_uncertain_exclusion),
        _run_one("homography_stability_and_camera_shift", test_camera_shift_and_stability),
        _run_one("roi_mask_and_deployment_guards", test_roi_mask_speed_and_portability),
        _run_one("test_runner_skip_and_require_e2e_semantics", test_runner_skip_and_require_e2e_semantics),
    ]


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    res = run_all_unit_tests()
    for r in res:
        print(f"  [{r['status']}] {r['name']} ({r['elapsed_ms']} ms)" + (f" -> {r['error']}" if r["error"] else ""))
    if any(r["status"] == "FAIL" for r in res):
        raise SystemExit(1)
