"""Nhom B — True End-to-End Pipeline Testing:
Chay lai TRUC TIEP pipeline tu video goc vao thu muc tam rieng biet (TUYET DOI khong dung lai CSV cu).

Ho tro bien moi truong `BADMINTON_VIDEO_DIR` de chi toi thu muc chua video khi chay tren may khac.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config_utils import get_default_paths
from run_near_heatmap import export_analysis_pdf, run_analysis


def _find_video_dir() -> Path | None:
    env = os.environ.get("BADMINTON_VIDEO_DIR", "").strip()
    if env and Path(env).exists():
        return Path(env)
    cand = PROJECT_ROOT / "videos"
    if cand.exists():
        return cand
    return None


def _run_one(name: str, fn) -> dict:
    t0 = time.perf_counter()
    try:
        details = fn()
        return {
            "group": "end_to_end",
            "name": name,
            "status": "PASS",
            "details": details,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": None,
        }
    except Exception as exc:
        return {
            "group": "end_to_end",
            "name": name,
            "status": "FAIL",
            "details": {},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": str(exc),
        }


def _e2e_video_segment(video_name: str, court_cfg_name: str, bg_name: str, duration_sec: float) -> dict:
    defaults = get_default_paths()
    vdir = _find_video_dir()
    if vdir is None:
        return {"skipped": True, "reason": "Khong tim thay BADMINTON_VIDEO_DIR / videos/"}
    video_p = vdir / video_name
    if not video_p.exists():
        return {"skipped": True, "reason": f"Khong co video {video_name}"}
    cfg_p = defaults["configs"] / court_cfg_name
    bg_p = defaults["calib_verify"] / bg_name
    if not bg_p.exists():
        bg_p = None

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        summary = run_analysis(
            video_path=video_p,
            court_config_path=cfg_p,
            model_path=defaults["default_model"],
            out_dir=out_dir,
            bg_image_path=bg_p,
            duration_sec=duration_sec,
            sample_fps=5.0,
            skip_demo=True,
        )
        assert (out_dir / "near_positions_10min.csv").exists()
        assert (out_dir / "near_heatmap_bwf.png").exists()
        assert (out_dir / "near_heatmap_panel.png").exists()
        assert (out_dir / "near_heatmap_2min_intervals.png").exists()
        assert (out_dir / "summary.json").exists()
        assert abs((summary["active_time_sec"] + summary["lost_time_sec"]) - duration_sec) <= 0.05
        return {
            "video": video_name,
            "duration_sec": duration_sec,
            "active_time_sec": summary["active_time_sec"],
            "lost_time_sec": summary["lost_time_sec"],
            "coverage_pct": summary["coverage_pct"],
            "valid_points": summary["valid_points"],
            "runtime_sec": summary["runtime_sec"],
        }


def test_error_recovery() -> dict:
    defaults = get_default_paths()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        bad_v = td_p / "bad.mp4"
        bad_v.write_bytes(b"corrupt")
        caught = 0
        try:
            run_analysis(bad_v, defaults["configs"] / "court_paris.json", defaults["default_model"], td_p / "out1", duration_sec=5.0, skip_demo=True)
        except Exception:
            caught += 1
        try:
            run_analysis(td_p / "no_video.mp4", defaults["configs"] / "court_paris.json", td_p / "no_model.pt", td_p / "out2", duration_sec=5.0, skip_demo=True)
        except Exception:
            caught += 1
        assert caught == 2
        return {"errors_handled_cleanly": caught}


def test_gui_full_export() -> dict:
    import tkinter as tk
    from app_gui import BadmintonHeatmapApp

    root = tk.Tk()
    root.withdraw()
    app = BadmintonHeatmapApp(root)
    app.load_existing_outputs()
    with tempfile.TemporaryDirectory() as td:
        target = Path(td)
        copied = app.on_export_bundle(target_dir=target)
        assert copied >= 5, f"Export qua it file: {copied}"
        assert (target / "near_positions_10min.csv").exists()
        assert (target / "near_heatmap_panel.png").exists()
        assert (target / "analysis_report.pdf").exists()
        assert (target / "demo_near_court.mp4").exists()
    app.destroy()
    return {"exported_files_count": copied, "pdf_generated": True}


def run_all_e2e_tests() -> list[dict]:
    return [
        _run_one("e2e_paris_live_20s", lambda: _e2e_video_segment("test_kunlavut_shiyuqi_10min.mp4", "court_paris.json", "bg_paris.jpg", 20.0)),
        _run_one("e2e_hylo_blue_live_15s", lambda: _e2e_video_segment("train_hylo_blue.mp4", "court_hylo_blue.json", "bg_hylo_blue.jpg", 15.0)),
        _run_one("e2e_china_live_15s", lambda: _e2e_video_segment("train_china.mp4", "court_china.json", "bg_china.jpg", 15.0)),
        _run_one("e2e_error_recovery_missing_corrupt", test_error_recovery),
        _run_one("e2e_gui_smoke_and_pdf_export", test_gui_full_export),
    ]


if __name__ == "__main__":
    res = run_all_e2e_tests()
    for r in res:
        print(f"  [{r['status']}] {r['name']} ({r['elapsed_ms']} ms)" + (f" -> {r['error']}" if r["error"] else ""))
    if any(r["status"] == "FAIL" for r in res):
        raise SystemExit(1)
