"""Trich xuat tap khung hinh danh gia doc lap (phan tang theo thoi gian va tu the)
tu video kiem thu de phuc vu gan nhan Ground Truth thu cong cho Giai doan 1 va Giai doan 2.

Luu y: Script nay CHI chon va xuat anh khung hinh goc 1280x720 kem manifest chua gan nhan
(gt_status='unlabeled'), TUYET DOI khong tu sinh nhan Ground Truth gia lap.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from config_utils import get_default_paths
from court_homography import save_image

EVAL_FIELDNAMES = [
    "eval_id",
    "clip",
    "frame_idx",
    "time_sec",
    "src_frame",
    "sample_bucket",
    "gt_status",
    "has_near_player",
    "gt_x",
    "gt_y",
    "gt_w",
    "gt_h",
    "other_x",
    "other_y",
    "other_w",
    "other_h",
    "foot1_px_x",
    "foot1_px_y",
    "foot2_px_x",
    "foot2_px_y",
    "foot_px_x",
    "foot_px_y",
    "pose_tag",
    "foot_state",
    "label_source",
]


def _pick_spaced(candidates: list[dict], k: int, chosen_frames: set[int], min_gap_frames: int = 120) -> list[dict]:
    """Chon toi da k khung hinh rai deu theo thoi gian, cach nhau it nhat min_gap_frames."""
    if not candidates or k <= 0:
        return []
    picked: list[dict] = []
    # Chia thanh k phan theo thu tu danh sach ung vien da sap xep hoac thoi gian
    for row in candidates:
        f_idx = int(row["frame_idx"])
        if any(abs(f_idx - prev) < min_gap_frames for prev in chosen_frames):
            continue
        picked.append(row)
        chosen_frames.add(f_idx)
        if len(picked) >= k:
            break
    return picked


def select_stratified_candidates(timeline_csv: Path, min_gap_sec: float = 4.0, in_fps: float = 30.0) -> list[tuple[dict, str]]:
    """Phan tang ung vien theo 7 nhom tinh huong tu timeline 10 phut (khong dung lam nhan GT)."""
    with timeline_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    min_gap_frames = max(15, int(round(min_gap_sec * in_fps)))
    chosen_frames: set[int] = set()
    selected: list[tuple[dict, str]] = []

    # Tinh goc doi huong giua cac mau lien tiep hop le
    turn_scores: dict[int, float] = {}
    valid_seq = [r for r in rows if r.get("x_m") not in ("", None) and r.get("y_m") not in ("", None)]
    for i in range(1, len(valid_seq) - 1):
        r_prev, r_cur, r_next = valid_seq[i - 1], valid_seq[i], valid_seq[i + 1]
        if float(r_next["time_sec"]) - float(r_prev["time_sec"]) > 0.65:
            continue
        vec_a = np.array([float(r_cur["x_m"]) - float(r_prev["x_m"]), float(r_cur["y_m"]) - float(r_prev["y_m"])])
        vec_b = np.array([float(r_next["x_m"]) - float(r_cur["x_m"]), float(r_next["y_m"]) - float(r_cur["y_m"])])
        n1, n2 = float(np.linalg.norm(vec_a)), float(np.linalg.norm(vec_b))
        if n1 > 0.22 and n2 > 0.22:
            cos_a = float(np.clip(np.dot(vec_a, vec_b) / (n1 * n2), -1.0, 1.0))
            ang_deg = float(np.degrees(np.arccos(cos_a)))
            if ang_deg >= 105.0:
                turn_scores[int(r_cur["frame_idx"])] = ang_deg * (n1 + n2)

    pred_rows = [r for r in rows if r["status"].startswith("predicted") and r.get("bbox_w") not in ("", None)]

    # 1. Bat nhay (airborne)
    air_cands = [r for r in pred_rows if r.get("contact_state") == "airborne" or str(r.get("is_airborne", "")).lower() == "true"]
    # Trai deu theo thoi gian bang cach sap xep xen ke giua cac khoang 2 phut
    air_cands.sort(key=lambda r: (int(float(r["time_sec"]) // 75.0), -float(r.get("bbox_h") or 0)))
    for r in _pick_spaced(air_cands, 8, chosen_frames, min_gap_frames):
        selected.append((r, "airborne"))

    # 2. Sai chan rong (wide_lunge): ty le bw / bh cao va bw lon
    lunge_cands = sorted(
        [r for r in pred_rows if r.get("contact_state") == "ground_contact"],
        key=lambda r: float(r["bbox_w"]) / max(1.0, float(r["bbox_h"])),
        reverse=True,
    )
    for r in _pick_spaced(lunge_cands, 8, chosen_frames, min_gap_frames):
        selected.append((r, "wide_lunge"))

    # 3. Doi huong gap (direction_change)
    turn_cands = sorted(
        [r for r in pred_rows if int(r["frame_idx"]) in turn_scores],
        key=lambda r: turn_scores[int(r["frame_idx"])],
        reverse=True,
    )
    for r in _pick_spaced(turn_cands, 7, chosen_frames, min_gap_frames):
        selected.append((r, "direction_change"))

    # 4. Chuyen dong nhanh (fast_motion)
    fast_cands = sorted(
        [r for r in pred_rows if r.get("speed_mps") not in ("", None) and float(r["speed_mps"]) <= 8.2],
        key=lambda r: float(r["speed_mps"]),
        reverse=True,
    )
    for r in _pick_spaced(fast_cands, 7, chosen_frames, min_gap_frames):
        selected.append((r, "fast_motion"))

    # 5. Gan luoi / hai chan chong lap / de che khuat (occluded)
    occ_cands = sorted(
        [
            r for r in pred_rows
            if r.get("y_m") not in ("", None)
            and (float(r["y_m"]) <= 8.85 or float(r["bbox_w"]) <= 68.0)
        ],
        key=lambda r: (float(r["y_m"]), float(r["bbox_w"])),
    )
    for r in _pick_spaced(occ_cands, 5, chosen_frames, min_gap_frames):
        selected.append((r, "occluded"))

    # 6. Khung am / khong co VDV san gan / multi_blob (negative)
    neg_cands = [
        r for r in rows
        if r["status"] in ("lost_no_player", "lost_camera_cut", "lost_multi_blob", "lost_out_of_court")
    ]
    # Lay rai deu doc theo 600s
    if len(neg_cands) > 5:
        idxs = np.linspace(0, len(neg_cands) - 1, 15, dtype=int)
        neg_cands = [neg_cands[i] for i in idxs]
    for r in _pick_spaced(neg_cands, 5, chosen_frames, min_gap_frames):
        selected.append((r, "negative"))

    # 7. Tu the dung chuan bi / hoi tam binh thuong rai deu 0-600s (standing)
    stand_pool = [
        r for r in pred_rows
        if r.get("contact_state") == "ground_contact"
        and r.get("speed_mps") not in ("", None)
        and float(r["speed_mps"]) <= 1.2
        and 72.0 <= float(r["bbox_w"]) <= 115.0
    ]
    if len(stand_pool) > 8:
        idxs = np.linspace(0, len(stand_pool) - 1, 24, dtype=int)
        stand_pool = [stand_pool[i] for i in idxs]
    for r in _pick_spaced(stand_pool, 8, chosen_frames, min_gap_frames):
        selected.append((r, "standing"))

    selected.sort(key=lambda item: int(item[0]["frame_idx"]))
    return selected


def main() -> None:
    defaults = get_default_paths()
    parser = argparse.ArgumentParser(description="Trich xuat khung hinh danh gia phan tang cho gan nhan GT thu cong.")
    parser.add_argument("--video", type=Path, required=True, help="Video kiem thu doc lap (.mp4).")
    parser.add_argument("--timeline-csv", type=Path, default=defaults["outputs"] / "near_positions_10min.csv")
    parser.add_argument("--clip-name", type=str, default="paris")
    parser.add_argument("--out-dir", type=Path, default=defaults["work"] / "eval_gt")
    parser.add_argument("--min-gap-sec", type=float, default=4.0)
    args = parser.parse_args()

    if not args.video.exists():
        raise FileNotFoundError(f"Khong tim thay video: {args.video}")
    if not args.timeline_csv.exists():
        raise FileNotFoundError(f"Khong tim thay timeline CSV: {args.timeline_csv}")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Khong mo duoc video: {args.video}")
    in_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    selected = select_stratified_candidates(args.timeline_csv, min_gap_sec=args.min_gap_sec, in_fps=in_fps)
    frames_dir = args.out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    gt_csv = args.out_dir / "stage1_2_gt.csv"

    # Bao toan nhan human_gt da co neu chay lai script
    existing_by_fidx: dict[int, dict] = {}
    if gt_csv.exists():
        with gt_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("gt_status") == "human_gt":
                    existing_by_fidx[int(r["frame_idx"])] = r

    wanted = {int(r["frame_idx"]): (i, r, bucket) for i, (r, bucket) in enumerate(selected, start=1)}
    max_want = max(wanted.keys()) if wanted else -1

    manifest_rows: list[dict] = []
    bucket_counts: dict[str, int] = {}
    try:
        for f_idx in sorted(wanted.keys()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if not ok:
                continue
            seq_id, r_tl, bucket = wanted[f_idx]
            t_sec = round(float(r_tl["time_sec"]), 2)
            eval_id = f"{args.clip_name}_eval_{seq_id:03d}"
            img_path = frames_dir / f"{eval_id}_f{f_idx:05d}_{t_sec:06.2f}s.jpg"
            save_image(img_path, frame)
            bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

            if f_idx in existing_by_fidx:
                prev = dict(existing_by_fidx[f_idx])
                prev["eval_id"] = eval_id
                prev["src_frame"] = str(img_path)
                manifest_rows.append(prev)
            else:
                manifest_rows.append({
                    "eval_id": eval_id,
                    "clip": args.clip_name,
                    "frame_idx": f_idx,
                    "time_sec": t_sec,
                    "src_frame": str(img_path),
                    "sample_bucket": bucket,
                    "gt_status": "unlabeled",
                    "has_near_player": "",
                    "gt_x": "",
                    "gt_y": "",
                    "gt_w": "",
                    "gt_h": "",
                    "other_x": "",
                    "other_y": "",
                    "other_w": "",
                    "other_h": "",
                    "foot1_px_x": "",
                    "foot1_px_y": "",
                    "foot2_px_x": "",
                    "foot2_px_y": "",
                    "foot_px_x": "",
                    "foot_px_y": "",
                    "pose_tag": "",
                    "foot_state": "",
                    "label_source": "",
                })
    finally:
        cap.release()

    with gt_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EVAL_FIELDNAMES)
        writer.writeheader()
        writer.writerows(manifest_rows)

    meta_info = {
        "video": args.video.name,
        "clip": args.clip_name,
        "total_frames": len(manifest_rows),
        "human_labeled_count": sum(1 for r in manifest_rows if r["gt_status"] == "human_gt"),
        "bucket_distribution": bucket_counts,
        "gt_csv": str(gt_csv),
        "note": "Chi chua khung hinh goc va manifest; nhan Ground Truth phai do con nguoi gan qua src/annotate_bbox_gui.py.",
    }
    (args.out_dir / "eval_manifest_summary.json").write_text(
        json.dumps(meta_info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[OK] Da xuat {len(manifest_rows)} khung hinh phan tang ({bucket_counts}) -> {gt_csv}")


if __name__ == "__main__":
    main()
