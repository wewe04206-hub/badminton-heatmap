"""Nhom A — Artifact Validation: kiem tra doc lap CSV, JSON, model, anh heatmap va video demo.

LUU Y: Script nay CHI xac thuc tinh toan ven cua file dau ra hien co, KHONG duoc dung
de tuyen bo pipeline vua chay lai (phai ket hop voi test_e2e_pipeline.py).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from config_utils import get_default_paths
from foot_model import NearFootSEResNet, count_parameters


def _run_one(name: str, fn) -> dict:
    t0 = time.perf_counter()
    try:
        details = fn()
        return {
            "group": "artifact_validation",
            "name": name,
            "status": "PASS",
            "details": details,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": None,
        }
    except Exception as exc:
        return {
            "group": "artifact_validation",
            "name": name,
            "status": "FAIL",
            "details": {},
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "error": str(exc),
        }


def validate_csv_and_summary() -> dict:
    defaults = get_default_paths()
    csv_p = defaults["outputs"] / "near_positions_10min.csv"
    sum_p = defaults["outputs"] / "summary.json"
    assert csv_p.exists() and sum_p.exists(), "Thieu CSV hoac summary.json"

    with csv_p.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    summary = json.loads(sum_p.read_text(encoding="utf-8"))

    req_cols = {"frame_idx", "time_sec", "dt_sec", "status", "contact_state", "confidence", "is_airborne", "x_m", "y_m"}
    assert req_cols.issubset(set(rows[0].keys())), f"Thieu cot CSV: {req_cols - set(rows[0].keys())}"

    span = float(summary["analyzed_span_sec"])
    assert abs((float(summary["active_time_sec"]) + float(summary["lost_time_sec"])) - span) <= 0.05
    assert len(summary["intervals_2min"]) == 5, f"600s phai co dung 5 khoang 2 phut, nhan {len(summary['intervals_2min'])}"
    assert all("10–12" not in b["label"] for b in summary["intervals_2min"])

    zone_sum = sum(float(z["seconds"]) for z in summary["zone_3x3"])
    assert abs(zone_sum - float(summary["floor_heatmap_time_sec"])) <= 0.1

    for r in rows:
        if r["contact_state"] in ("ground_contact", "interpolated"):
            xm, ym = float(r["x_m"]), float(r["y_m"])
            assert np.isfinite(xm) and np.isfinite(ym), f"NaN tai frame {r['frame_idx']}"
            assert 0.0 <= xm <= 6.10 and 6.70 <= ym <= 13.40, f"Ngoai san tai frame {r['frame_idx']}: {(xm, ym)}"

    return {
        "csv_rows": len(rows),
        "analyzed_span_sec": span,
        "active_time_sec": summary["active_time_sec"],
        "lost_time_sec": summary["lost_time_sec"],
        "floor_heatmap_time_sec": summary["floor_heatmap_time_sec"],
        "intervals_count": len(summary["intervals_2min"]),
    }


def validate_eval_json() -> dict:
    defaults = get_default_paths()
    ev_p = defaults["outputs"] / "eval_comparison.json"
    assert ev_p.exists(), "Thieu eval_comparison.json"
    ev = json.loads(ev_p.read_text(encoding="utf-8"))
    assert ev.get("pretrained") is False
    assert ev.get("leakage_check_passed") is True
    assert ev.get("checkpoint_selection_split") == "val"
    assert "test_paris_manual_verified" in ev and "test_paris_auto" in ev
    assert ev["val_hylo_blue"]["cnn_flip_tta"]["pck_10cm"] is not None
    return {
        "val_gn_mae_cm": ev["val_hylo_blue"]["cnn_flip_tta"]["mean_cm"],
        "test_auto_mae_cm": ev["test_paris_auto"]["cnn_flip_tta"]["mean_cm"],
        "test_manual_n": ev["test_paris_manual_verified"]["cnn_flip_tta"]["n"],
        "test_manual_mae_cm": ev["test_paris_manual_verified"]["cnn_flip_tta"]["mean_cm"],
    }


def validate_model_checkpoint() -> dict:
    defaults = get_default_paths()
    mp = defaults["default_model"]
    assert mp.exists(), "Thieu near_foot_cnn.pt"
    ckpt = torch.load(mp, map_location="cpu", weights_only=True)
    model = NearFootSEResNet(
        in_channels=int(ckpt.get("in_channels", 5)),
        base_ch=int(ckpt.get("base_ch", 32)),
        heatmap_size=int(ckpt.get("heatmap_size", 16)),
        norm_type=str(ckpt.get("norm_type", "gn")),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        xy, lp = model(torch.randn(1, 5, 128, 128))
    assert xy.shape == (1, 2) and lp.shape == (1, 1, 16, 16)
    return {"params": count_parameters(model), "norm_type": ckpt.get("norm_type"), "epoch": ckpt.get("epoch")}


def validate_images_and_demo_video() -> dict:
    defaults = get_default_paths()
    out = defaults["outputs"]
    imgs = [
        "near_heatmap_bwf.png",
        "near_heatmap_overview.png",
        "near_heatmap_panel.png",
        "near_heatmap_2min_intervals.png",
        "near_trajectory_map.png",
        "qa_samples.jpg",
        "training_curves.png",
        "court_calibration_paris.jpg",
    ]
    sizes = {}
    for fn in imgs:
        p = out / fn
        assert p.exists(), f"Thieu anh: {fn}"
        im = Image.open(p)
        im.verify()
        sizes[fn] = list(Image.open(p).size)

    demo_p = out / "demo_near_court.mp4"
    assert demo_p.exists(), "Thieu demo_near_court.mp4"
    cap = cv2.VideoCapture(str(demo_p))
    assert cap.isOpened(), "Khong mo duoc demo_near_court.mp4"
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, _ = cap.read()
    cap.release()
    dur = n_f / fps if fps > 0 else 0.0
    assert ok and 10.0 <= dur < 120.0, f"Thoi luong demo khong hop le: {dur:.2f}s"
    return {"images_checked": len(sizes), "demo_duration_sec": round(dur, 2), "demo_fps": round(fps, 2)}


def run_all_artifact_checks() -> list[dict]:
    return [
        _run_one("artifact_csv_and_summary", validate_csv_and_summary),
        _run_one("artifact_eval_comparison_json", validate_eval_json),
        _run_one("artifact_model_checkpoint", validate_model_checkpoint),
        _run_one("artifact_images_and_demo_video", validate_images_and_demo_video),
    ]


if __name__ == "__main__":
    res = run_all_artifact_checks()
    for r in res:
        print(f"  [{r['status']}] {r['name']} ({r['elapsed_ms']} ms)" + (f" -> {r['error']}" if r["error"] else ""))
    if any(r["status"] == "FAIL" for r in res):
        raise SystemExit(1)
