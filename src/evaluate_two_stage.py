"""Kiem chung doc lap kien truc Two-Stage Detection:
1. Danh gia Giai doan 1 (Full-body Region Detection) tren Ground Truth BBox do con nguoi gan:
   IoU, Precision, Recall, F1, Miss Rate (tong the va theo nhom tu the) + anh doi chieu GT vs Pred.
2. Kiem chung chat luong crop va thi nghiem dinh luong CROP_MARGIN_SCALE:
   ty le cat dau, cat chan, lan VDV khac, ty le nen va sai so dinh vi ban chan qua cac muc margin.
3. Kiem chung Giai doan 2 (NearFootSEResNet vs Baseline):
   kiem toan 58 nhan hien co, tach bach nhan tu dong / prefill / thu cong blind, va phan nhom
   separated / overlapping / occluded / airborne.
4. So sanh toan pipeline Truoc mo rong toan than (Half-body) vs Hien tai (Full-body Two-Stage)
   tren cung video, cung sampling rate (5 FPS), cung Homography va cung Ground Truth.

Nguyen tac: TUYET DOI khong tu sinh nhan Ground Truth gia lap. Cac chi so phu thuoc GT con nguoi
se bao trang thai PENDING_HUMAN_GT neu chua co ban ghi gt_status='human_gt'.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from benchmark_pipeline import _get_process_rss_mb, _stats_ms
from build_near_dataset import (
    CROP_MARGIN_SCALE,
    CROP_SIZE,
    crop_square_with_pad,
    estimate_contact_point,
    expand_full_body_player,
    extract_foreground_mask,
    find_near_player_blob,
    is_camera_cut,
)
from config_utils import get_default_paths
from court_homography import (
    COURT_L,
    COURT_W,
    HALF_L,
    get_near_court_polygon_px,
    load_court_config,
    project_points,
    read_image,
    save_image,
)
from foot_model import NearFootSEResNet, build_5ch_input, predict_with_flip_tta_with_conf
from run_near_heatmap import _compute_fine_kde, _draw_near_bwf_lines, _build_reference_cmap
from tracker_analytics import (
    NearCourtKalman2D,
    classify_uncertain_frames,
    compute_timestamp_analytics,
    detect_airborne_frames,
    interpolate_short_gaps,
)

OLD_HALFBODY_MARGIN = 1.48
NEW_FULLBODY_MARGIN = CROP_MARGIN_SCALE  # 1.24
MARGIN_CANDIDATES = [1.05, 1.15, 1.24, 1.36, 1.48]


def _portable_rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return path.name


def _load_cnn(ckpt_path: Path, device: torch.device) -> NearFootSEResNet:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = NearFootSEResNet(
        in_channels=int(ckpt.get("in_channels", 5)),
        base_ch=int(ckpt.get("base_ch", 32)),
        heatmap_size=int(ckpt.get("heatmap_size", 16)),
        norm_type=str(ckpt.get("norm_type", "gn")),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


def compute_box_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Tinh IoU giua 2 hop (x, y, w, h)."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + max(0.0, aw), ay1 + max(0.0, ah)
    bx2, by2 = bx1 + max(0.0, bw), by1 + max(0.0, bh)

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(0.0, aw * ah) + max(0.0, bw * bh) - inter
    return float(inter / union) if union > 1e-6 else 0.0


def compute_box_inter_area(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    return float(max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1))


def _point_error_stats(pred_pts_px: list[tuple[float, float]], gt_pts_px: list[tuple[float, float]], h_mat: np.ndarray) -> dict:
    if not pred_pts_px:
        return {"n": 0, "mae_px": None, "median_px": None, "p90_px": None, "mae_cm": None, "median_cm": None, "p90_cm": None, "pck_10cm": None, "pck_20cm": None}
    err_px = []
    err_cm = []
    for (px, py), (gx, gy) in zip(pred_pts_px, gt_pts_px):
        err_px.append(float(np.hypot(px - gx, py - gy)))
        pm = project_points(h_mat, np.array([[px, py]], dtype=np.float32))[0]
        gm = project_points(h_mat, np.array([[gx, gy]], dtype=np.float32))[0]
        err_cm.append(float(np.hypot(pm[0] - gm[0], pm[1] - gm[1]) * 100.0))
    ap = np.asarray(err_px, dtype=np.float64)
    ac = np.asarray(err_cm, dtype=np.float64)
    return {
        "n": int(ap.size),
        "mae_px": round(float(np.mean(ap)), 2),
        "median_px": round(float(np.median(ap)), 2),
        "p90_px": round(float(np.percentile(ap, 90)), 2),
        "mae_cm": round(float(np.mean(ac)), 2),
        "median_cm": round(float(np.median(ac)), 2),
        "p90_cm": round(float(np.percentile(ac, 90)), 2),
        "pck_10cm": round(float(np.mean(ac <= 10.0) * 100.0), 1),
        "pck_20cm": round(float(np.mean(ac <= 20.0) * 100.0), 1),
    }


@torch.no_grad()
def _infer_foot_on_bbox(
    frame: np.ndarray,
    bg: np.ndarray,
    mask_for_crop: np.ndarray,
    bbox: tuple[int, int, int, int],
    margin_scale: float,
    cy_ratio: float,
    model: NearFootSEResNet,
    device: torch.device,
) -> tuple[float, float, float, tuple[float, float, float, float]]:
    """Cat crop vuong voi margin_scale, chay CNN Flip-TTA va tra ve (foot_u, foot_v, conf, crop_box)."""
    x, y, bw, bh = bbox
    side = float(max(bw, bh) * margin_scale)
    cx = float(x + bw * 0.5)
    cy = float(y + bh * cy_ratio)
    rgb_crop, (x0, y0, scale) = crop_square_with_pad(frame, cx, cy, side, CROP_SIZE)
    bg_crop, _ = crop_square_with_pad(bg, cx, cy, side, CROP_SIZE)
    mask_crop, _ = crop_square_with_pad(mask_for_crop, cx, cy, side, CROP_SIZE)

    x5 = build_5ch_input(rgb_crop, bg_crop, mask_crop)
    ten = torch.from_numpy(x5).unsqueeze(0).to(device)
    pred_t, conf_t = predict_with_flip_tta_with_conf(model, ten)
    pred_norm = pred_t[0].cpu().numpy()
    foot_u = float(x0 + float(pred_norm[0] * (CROP_SIZE - 1.0)) / scale)
    foot_v = float(y0 + float(pred_norm[1] * (CROP_SIZE - 1.0)) / scale)
    crop_rect = (float(x0), float(y0), float(round(side)), float(round(side)))
    return foot_u, foot_v, float(conf_t[0].item()), crop_rect


def audit_existing_manual_foot_labels(work_dir: Path) -> dict:
    """Kiem toan trung thuc 58 mau verified_labels_twofeet.csv va 42 mau verified_labels.csv."""
    ds_dir = work_dir / "near_dataset"
    p_orig58 = ds_dir / "verified_labels_twofeet_orig_backup.csv"
    p_cur58 = ds_dir / "verified_labels_twofeet.csv"
    p_half_meta = ds_dir / "metadata_halfbody_backup.csv"
    p_ver42 = ds_dir / "verified_labels.csv"

    result: dict = {}
    if p_orig58.exists() and p_half_meta.exists():
        meta_hb = {r["src_frame"]: r for r in csv.DictReader(p_half_meta.open("r", encoding="utf-8")) if r["clip"] == "paris"}
        rows58 = list(csv.DictReader(p_orig58.open("r", encoding="utf-8")))
        diffs = []
        for r in rows58:
            m = meta_hb.get(r["src_frame"])
            if m is None:
                continue
            ux = float(r["crop_x0"]) + float(r["foot_cx"]) / float(r["crop_scale"])
            uy = float(r["crop_y0"]) + float(r["foot_cy"]) / float(r["crop_scale"])
            ax = float(m["crop_x0"]) + float(m["foot_cx"]) / float(m["crop_scale"])
            ay = float(m["crop_y0"]) + float(m["foot_cy"]) / float(m["crop_scale"])
            diffs.append(float(np.hypot(ux - ax, uy - ay)))
        arr = np.asarray(diffs, dtype=np.float64) if diffs else np.zeros(1)
        modified_n = int(np.sum(arr > 0.2))
        result["verified_labels_twofeet_58"] = {
            "count": len(rows58),
            "modified_from_auto_prefill_count": modified_n,
            "identical_to_auto_prefill_count": int(len(rows58) - modified_n),
            "mean_diff_from_auto_px": round(float(np.mean(arr)), 3),
            "max_diff_from_auto_px": round(float(np.max(arr)), 3),
            "audit_classification": "auto_prefill_confirmed" if modified_n == 0 else "partially_modified_prefill",
            "finding": (
                "58/58 ban ghi trong verified_labels_twofeet.csv trung khop tuyet doi (sai lech 0.00 px) "
                "voi toa do auto_twofeet_midpoint cua bo crop nua than do GUI cu hien san diem goi y "
                "va cho phep luu khi chua click du 2 chan. Khong duoc coi la Ground Truth blind doc lap."
                if modified_n == 0
                else f"Co {modified_n}/{len(rows58)} mau duoc chinh tay khac voi diem goi y tu dong."
            ),
        }
    elif p_cur58.exists():
        rows58 = list(csv.DictReader(p_cur58.open("r", encoding="utf-8")))
        result["verified_labels_twofeet_58"] = {"count": len(rows58), "audit_classification": "remapped_prefill"}

    if p_ver42.exists() and p_half_meta.exists():
        meta_hb = {r["src_frame"]: r for r in csv.DictReader(p_half_meta.open("r", encoding="utf-8")) if r["clip"] == "paris"}
        rows42 = list(csv.DictReader(p_ver42.open("r", encoding="utf-8")))
        diffs42 = []
        stale_px_col = 0
        for r in rows42:
            m = meta_hb.get(r["src_frame"])
            if m is None:
                continue
            ux = float(r["crop_x0"]) + float(r["foot_cx"]) / float(r["crop_scale"])
            uy = float(r["crop_y0"]) + float(r["foot_cy"]) / float(r["crop_scale"])
            if abs(ux - float(r["foot_px_x"])) > 1.0 or abs(uy - float(r["foot_px_y"])) > 1.0:
                stale_px_col += 1
            ax = float(m["crop_x0"]) + float(m["foot_cx"]) / float(m["crop_scale"])
            ay = float(m["crop_y0"]) + float(m["foot_cy"]) / float(m["crop_scale"])
            diffs42.append(float(np.hypot(ux - ax, uy - ay)))
        a42 = np.asarray(diffs42, dtype=np.float64)
        result["verified_labels_singlefoot_42"] = {
            "count": len(rows42),
            "modified_from_auto_count": int(np.sum(a42 > 0.2)),
            "mean_diff_from_twofeet_auto_px": round(float(np.mean(a42)), 2),
            "max_diff_from_twofeet_auto_px": round(float(np.max(a42)), 2),
            "stale_foot_px_column_rows": stale_px_col,
            "audit_classification": "manual_single_pivot_foot",
            "finding": (
                "42/42 mau duoc click tay that tren crop, nhung theo quy uoc 1 ban chan tru "
                "(lech trung binh ~20.6 px so voi trung diem 2 ban chan) va cot foot_px_x/y chua duoc cap nhat khi luu."
            ),
        }
    return result


def evaluate_margin_experiment_on_dataset(
    work_dir: Path,
    config_dir: Path,
    model_new: NearFootSEResNet,
    device: torch.device,
    out_plot_path: Path,
) -> dict:
    """Thi nghiem dinh luong CROP_MARGIN_SCALE tren khung hinh 1280x720 thuc cua Val (hylo_blue) va Test (paris)."""
    meta_p = work_dir / "near_dataset" / "metadata.csv"
    if not meta_p.exists():
        return {"status": "SKIPPED", "reason": "Khong tim thay metadata.csv"}

    with meta_p.open("r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    splits = {
        "val_hylo_blue": [r for r in all_rows if r["split"] == "val"],
        "test_paris": [r for r in all_rows if r["split"] == "test"],
    }
    cfgs = {}
    bgs = {}
    near_polys = {}
    for clip in ("hylo_blue", "paris"):
        cfgs[clip] = load_court_config(config_dir / f"court_{clip}.json")
        bgs[clip] = read_image(work_dir / "calib_verify" / f"bg_{clip}.jpg")
        near_polys[clip] = get_near_court_polygon_px(cfgs[clip]["H_inv"])

    # Cache frame + full_mask + far_mask cho tung mau de so sanh cong bang giua cac muc margin
    cached: dict[str, list[dict]] = {}
    for sp_name, rows in splits.items():
        items = []
        for r in rows:
            src_p = Path(r["src_frame"])
            if not src_p.exists():
                continue
            clip = r["clip"]
            frame = read_image(src_p)
            bg = bgs[clip]
            cfg = cfgs[clip]
            near_mask = extract_foreground_mask(frame, bg, near_polys[clip])
            seed_bbox, _ = find_near_player_blob(near_mask, cfg["H"])
            if seed_bbox is None:
                continue
            bbox, full_mask = expand_full_body_player(frame, bg, near_mask, seed_bbox, cfg["H_inv"])
            # Uoc luong mask tien canh VDV/nguoi khac (khu bong do + loai vung lan can VDV san gan + loc cum >= 450 px)
            f_lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
            b_lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
            dl = f_lab[:, :, 0] - b_lab[:, :, 0]
            da = f_lab[:, :, 1] - b_lab[:, :, 1]
            db = f_lab[:, :, 2] - b_lab[:, :, 2]
            chroma_d = np.hypot(da, db)
            color_d = np.sqrt((dl * 0.85) ** 2 + da ** 2 + db ** 2)
            fg_all = (color_d > 24.0) | (np.abs(dl) > 36.0)
            sh_all = (dl < -4.0) & (dl > -58.0) & (chroma_d < 11.5)
            clean_fg = (fg_all & (~sh_all)).astype(np.uint8) * 255
            near_dil = cv2.dilate(full_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
            cand_other = cv2.bitwise_and(clean_fg, cv2.bitwise_not(near_dil))
            roi_gate = np.zeros_like(cand_other)
            roi_gate[150:685, 190:1090] = 255
            cand_other = cv2.bitwise_and(cand_other, roi_gate)
            cand_other = cv2.morphologyEx(cand_other, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            cand_other = cv2.morphologyEx(cand_other, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 7)))
            n_lbl_o, lbl_o, st_o, _ = cv2.connectedComponentsWithStats(cand_other, connectivity=8)
            other_fg = np.zeros_like(cand_other)
            for idx_o in range(1, n_lbl_o):
                if int(st_o[idx_o, cv2.CC_STAT_AREA]) >= 450 and int(st_o[idx_o, cv2.CC_STAT_HEIGHT]) >= 32:
                    other_fg[lbl_o == idx_o] = 255

            gt_auto_x = float(r["crop_x0"]) + float(r["foot_cx"]) / float(r["crop_scale"])
            gt_auto_y = float(r["crop_y0"]) + float(r["foot_cy"]) / float(r["crop_scale"])
            items.append({
                "clip": clip,
                "frame": frame,
                "bg": bg,
                "full_mask": full_mask,
                "other_fg": other_fg,
                "bbox": bbox,
                "auto_foot_px": (gt_auto_x, gt_auto_y),
            })
        cached[sp_name] = items

    by_margin: dict[str, dict] = {}
    for m_scale in MARGIN_CANDIDATES:
        key = f"{m_scale:.2f}"
        entry: dict = {"margin_scale": m_scale}
        for sp_name, items in cached.items():
            if not items:
                continue
            clip = items[0]["clip"]
            h_mat = cfgs[clip]["H"]
            preds_px = []
            gts_px = []
            top_tight_cnt = 0
            foot_clip_cnt = 0
            other_fg_intrude_cnt = 0
            bg_ratios = []
            excess_bg_cnt = 0

            h_img, w_img = items[0]["frame"].shape[:2]
            for it in items:
                bx, by, bw, bh = it["bbox"]
                fu, fv, _conf, (cx0, cy0, cw, ch) = _infer_foot_on_bbox(
                    it["frame"], it["bg"], it["full_mask"], it["bbox"], m_scale, 0.52, model_new, device
                )
                preds_px.append((fu, fv))
                gts_px.append(it["auto_foot_px"])

                # Chan doan hinh hoc silhouette (khong thay the GT con nguoi)
                if cy0 > by - 3.0:
                    top_tight_cnt += 1
                if (cy0 + ch) < (by + bh + 3.0) or (cy0 + ch) < (it["auto_foot_px"][1] + 4.0):
                    foot_clip_cnt += 1
                sx0, sy0 = max(0, int(round(cx0))), max(0, int(round(cy0)))
                sx1, sy1 = min(w_img, int(round(cx0 + cw))), min(h_img, int(round(cy0 + ch)))
                other_pixels = int(np.count_nonzero(it["other_fg"][sy0:sy1, sx0:sx1]))
                if other_pixels >= 320:
                    other_fg_intrude_cnt += 1

                fg_box_area = float(bw * bh)
                crop_area = max(1.0, float(cw * ch))
                bg_ratio = float(np.clip(1.0 - fg_box_area / crop_area, 0.0, 1.0))
                bg_ratios.append(bg_ratio)
                if bg_ratio > 0.80:
                    excess_bg_cnt += 1

            n_it = len(items)
            loc_stats = _point_error_stats(preds_px, gts_px, h_mat)
            entry[sp_name] = {
                "localization_vs_auto_twofeet": loc_stats,
                "silhouette_crop_diagnostics": {
                    "diagnostic_note": "Chi so chan doan tren mat na silhouette toan than (khong phai BBox GT con nguoi).",
                    "head_margin_lt_3px_rate_pct": round(top_tight_cnt / n_it * 100.0, 1),
                    "foot_margin_lt_3px_rate_pct": round(foot_clip_cnt / n_it * 100.0, 1),
                    "other_fg_intrusion_rate_pct": round(other_fg_intrude_cnt / n_it * 100.0, 1),
                    "mean_bg_box_ratio_pct": round(float(np.mean(bg_ratios)) * 100.0, 1),
                    "excessive_bg_gt80_rate_pct": round(excess_bg_cnt / n_it * 100.0, 1),
                },
            }
        by_margin[key] = entry

    # Ve bieu do so sanh anh huong cua CROP_MARGIN_SCALE
    if all(f"{m:.2f}" in by_margin and "val_hylo_blue" in by_margin[f"{m:.2f}"] for m in MARGIN_CANDIDATES):
        plt.rcParams["font.family"] = "Segoe UI"
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=160)
        xs = MARGIN_CANDIDATES
        val_cm = [by_margin[f"{m:.2f}"]["val_hylo_blue"]["localization_vs_auto_twofeet"]["mae_cm"] for m in xs]
        tst_cm = [by_margin[f"{m:.2f}"]["test_paris"]["localization_vs_auto_twofeet"]["mae_cm"] for m in xs]
        axes[0].plot(xs, val_cm, "o-", lw=2.0, color="#1d4ed8", label="Val (hylo_blue, n=85) MAE (cm)")
        axes[0].plot(xs, tst_cm, "s-", lw=2.0, color="#059669", label="Test (paris, n=64) MAE (cm)")
        axes[0].axvline(NEW_FULLBODY_MARGIN, ls="--", color="#dc2626", lw=1.4, label=f"Mức chọn hiện tại ({NEW_FULLBODY_MARGIN})")
        axes[0].set_title("Ảnh hưởng CROP_MARGIN_SCALE tới sai số định vị chân", fontsize=10.5, fontweight="bold")
        axes[0].set_xlabel("CROP_MARGIN_SCALE")
        axes[0].set_ylabel("MAE trên sân BWF (cm)")
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=8.5)

        intr_p = [by_margin[f"{m:.2f}"]["test_paris"]["silhouette_crop_diagnostics"]["other_fg_intrusion_rate_pct"] for m in xs]
        head_p = [by_margin[f"{m:.2f}"]["test_paris"]["silhouette_crop_diagnostics"]["head_margin_lt_3px_rate_pct"] for m in xs]
        bg_p = [by_margin[f"{m:.2f}"]["test_paris"]["silhouette_crop_diagnostics"]["mean_bg_box_ratio_pct"] for m in xs]
        axes[1].plot(xs, head_p, "^-", lw=2.0, color="#d97706", label="Sát đỉnh đầu <3px (%)")
        axes[1].plot(xs, intr_p, "o-", lw=2.0, color="#dc2626", label="Lẫn tiền cảnh người/vật khác (%)")
        axes[1].plot(xs, bg_p, "s--", lw=1.8, color="#475569", label="Tỷ lệ nền ngoài bbox (%)")
        axes[1].axvline(NEW_FULLBODY_MARGIN, ls="--", color="#dc2626", lw=1.4)
        axes[1].set_title("Đánh đổi biên an toàn đầu/chân vs lẫn nền & VĐV khác (Paris)", fontsize=10.2, fontweight="bold")
        axes[1].set_xlabel("CROP_MARGIN_SCALE")
        axes[1].set_ylabel("Tỷ lệ (%)")
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8.5)

        fig.tight_layout()
        out_plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_plot_path, bbox_inches="tight")
        plt.close(fig)

    return {
        "selected_margin_scale": NEW_FULLBODY_MARGIN,
        "candidates_tested": MARGIN_CANDIDATES,
        "by_margin": by_margin,
    }


def _save_stage1_overlay_grid(records: list[dict], out_path: Path, max_tiles: int = 16) -> None:
    """Luu anh luoi doi chieu Ground Truth BBox (xanh la) vs Half-body cu (cam) vs Full-body moi (do)."""
    if not records:
        return
    chosen = records[:max_tiles]
    cols = 4
    rows = (len(chosen) + cols - 1) // cols
    tw, th = 320, 180
    canvas = np.full((rows * th, cols * tw, 3), 18, dtype=np.uint8)

    for idx, rec in enumerate(chosen):
        r, c = divmod(idx, cols)
        img = read_image(Path(rec["src_frame"]))
        sc_x = tw / float(img.shape[1])
        sc_y = th / float(img.shape[0])
        tile = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)

        if rec["gt_box"] is not None:
            gx, gy, gw, gh = rec["gt_box"]
            cv2.rectangle(tile, (int(gx * sc_x), int(gy * sc_y)), (int((gx + gw) * sc_x), int((gy + gh) * sc_y)), (40, 235, 95), 2)
        if rec["old_box"] is not None:
            ox, oy, ow, oh = rec["old_box"]
            cv2.rectangle(tile, (int(ox * sc_x), int(oy * sc_y)), (int((ox + ow) * sc_x), int((oy + oh) * sc_y)), (0, 165, 255), 1)
        if rec["new_box"] is not None:
            nx, ny, nw, nh = rec["new_box"]
            cv2.rectangle(tile, (int(nx * sc_x), int(ny * sc_y)), (int((nx + nw) * sc_x), int((ny + nh) * sc_y)), (45, 45, 245), 2)

        tag = f"{rec['eval_id']} [{rec['pose_tag']}] IoU:{rec['new_iou_str']}"
        cv2.rectangle(tile, (0, 0), (tw, 20), (15, 23, 42), -1)
        cv2.putText(tile, tag[:38], (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (248, 250, 252), 1, cv2.LINE_AA)
        canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile

    save_image(out_path, canvas)


def evaluate_on_human_blind_gt(
    gt_csv_path: Path,
    bg_paris: np.ndarray,
    cfg_paris: dict,
    model_old: NearFootSEResNet,
    model_new: NearFootSEResNet,
    device: torch.device,
    overlay_out_path: Path,
) -> dict:
    """Danh gia Stage 1 (IoU, P, R, F1, Miss Rate), Crop Quality va Stage 2 tren Ground Truth con nguoi."""
    if not gt_csv_path.exists():
        return {
            "status": "PENDING_HUMAN_GT",
            "human_labeled_frames": 0,
            "total_manifest_frames": 0,
            "note": "Chua co file stage1_2_gt.csv. Chay src/prepare_eval_frames.py va src/annotate_bbox_gui.py.",
        }

    with gt_csv_path.open("r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    human_rows = [r for r in all_rows if r.get("gt_status") == "human_gt"]
    if not human_rows:
        return {
            "status": "PENDING_HUMAN_GT",
            "human_labeled_frames": 0,
            "total_manifest_frames": len(all_rows),
            "note": "Manifest da san sang nhung chua co ban ghi human_gt. Khong tu tao nhan Ground Truth gia.",
        }

    near_poly = get_near_court_polygon_px(cfg_paris["H_inv"])
    h_mat = cfg_paris["H"]

    eval_records = []
    old_cnn_pts, new_cnn_pts, base_new_pts, gt_foot_pts, foot_states = [], [], [], [], []
    margin_gt_records: dict[str, dict] = {
        f"{m:.2f}": {"head_clip": 0, "foot_clip": 0, "other_intrude": 0, "other_denom": 0, "excess_bg": 0, "bg_ratios": [], "preds_px": [], "gts_px": [], "n_det_pos": 0}
        for m in MARGIN_CANDIDATES
    }
    bbox_head_clip_old = bbox_foot_clip_old = 0
    bbox_head_clip_new = bbox_foot_clip_new = 0
    n_det_both_old = n_det_both_new = 0

    for row in human_rows:
        src_p = Path(row["src_frame"])
        if not src_p.exists():
            continue
        frame = read_image(src_p)
        has_gt = row.get("has_near_player") == "1"
        gt_box = (
            (float(row["gt_x"]), float(row["gt_y"]), float(row["gt_w"]), float(row["gt_h"]))
            if has_gt and row.get("gt_w") not in ("", None)
            else None
        )
        other_box = (
            (float(row["other_x"]), float(row["other_y"]), float(row["other_w"]), float(row["other_h"]))
            if row.get("other_w") not in ("", None) and float(row.get("other_w") or 0) > 0
            else None
        )

        old_box = None
        new_box = None
        near_mask = None
        full_mask = None
        if not is_camera_cut(frame, bg_paris, near_poly):
            near_mask = extract_foreground_mask(frame, bg_paris, near_poly)
            seed_bbox, _ = find_near_player_blob(near_mask, h_mat)
            if seed_bbox is not None:
                old_box = seed_bbox
                new_box, full_mask = expand_full_body_player(frame, bg_paris, near_mask, seed_bbox, cfg_paris["H_inv"])

        old_iou = compute_box_iou(old_box, gt_box) if (old_box is not None and gt_box is not None) else 0.0
        new_iou = compute_box_iou(new_box, gt_box) if (new_box is not None and gt_box is not None) else 0.0

        if has_gt and gt_box is not None:
            gx, gy, gw, gh = gt_box
            if old_box is not None:
                n_det_both_old += 1
                if old_box[1] > gy + 0.05 * gh:
                    bbox_head_clip_old += 1
                if (old_box[1] + old_box[3]) < (gy + 0.95 * gh):
                    bbox_foot_clip_old += 1
            if new_box is not None and full_mask is not None:
                n_det_both_new += 1
                if new_box[1] > gy + 0.05 * gh:
                    bbox_head_clip_new += 1
                if (new_box[1] + new_box[3]) < (gy + 0.95 * gh):
                    bbox_foot_clip_new += 1

                has_foot_gt = row.get("foot_px_x") not in ("", None) and row.get("foot_px_y") not in ("", None)
                gt_fpt = (float(row["foot_px_x"]), float(row["foot_px_y"])) if has_foot_gt else None

                for m_sc in MARGIN_CANDIDATES:
                    mk = f"{m_sc:.2f}"
                    mr = margin_gt_records[mk]
                    mr["n_det_pos"] += 1
                    fu_m, fv_m, _cf, crop_r = _infer_foot_on_bbox(frame, bg_paris, full_mask, new_box, m_sc, 0.52, model_new, device)
                    cx0, cy0, cw, ch = crop_r
                    if cy0 > gy + 2.0:
                        mr["head_clip"] += 1
                    if (cy0 + ch) < (gy + gh - 2.0):
                        mr["foot_clip"] += 1
                    if other_box is not None:
                        mr["other_denom"] += 1
                        inter_o = compute_box_inter_area(crop_r, other_box)
                        if inter_o / max(1.0, other_box[2] * other_box[3]) > 0.05 or inter_o > 250.0:
                            mr["other_intrude"] += 1
                    inter_gt = compute_box_inter_area(crop_r, gt_box)
                    bg_rat = 1.0 - inter_gt / max(1.0, cw * ch)
                    mr["bg_ratios"].append(bg_rat)
                    if bg_rat > 0.80:
                        mr["excess_bg"] += 1
                    if gt_fpt is not None:
                        mr["preds_px"].append((fu_m, fv_m))
                        mr["gts_px"].append(gt_fpt)

                if gt_fpt is not None and old_box is not None and near_mask is not None:
                    ou, ov, _, _ = _infer_foot_on_bbox(frame, bg_paris, near_mask, old_box, OLD_HALFBODY_MARGIN, 0.54, model_old, device)
                    nu, nv, _, _ = _infer_foot_on_bbox(frame, bg_paris, full_mask, new_box, NEW_FULLBODY_MARGIN, 0.52, model_new, device)
                    old_cnn_pts.append((ou, ov))
                    new_cnn_pts.append((nu, nv))
                    base_new_pts.append((float(new_box[0] + new_box[2] * 0.5), float(new_box[1] + new_box[3] - 1.0)))
                    gt_foot_pts.append(gt_fpt)
                    foot_states.append(row.get("foot_state", "separated") or "separated")

        eval_records.append({
            "eval_id": row["eval_id"],
            "src_frame": row["src_frame"],
            "has_gt": has_gt,
            "pose_tag": row.get("pose_tag") or ("none" if not has_gt else "standing"),
            "gt_box": gt_box,
            "old_box": old_box,
            "new_box": new_box,
            "old_iou": old_iou,
            "new_iou": new_iou,
            "new_iou_str": f"{new_iou:.2f}" if has_gt else ("TN" if new_box is None else "FP"),
        })

    _save_stage1_overlay_grid(eval_records, overlay_out_path, max_tiles=16)

    # Phan ranh Stage 1 theo pose_tag
    by_pose = {}
    pose_set = sorted({r["pose_tag"] for r in eval_records if r["has_gt"]})
    for pt in pose_set:
        sub = [r for r in eval_records if r["pose_tag"] == pt]
        by_pose[pt] = {
            "count": len(sub),
            "old_halfbody_iou50": _summarize_det(sub, "old_box", "old_iou", 0.50),
            "new_fullbody_iou50": _summarize_det(sub, "new_box", "new_iou", 0.50),
        }

    # Phan ranh Stage 2 theo foot_state
    by_foot_state = {}
    for fs in sorted(set(foot_states)):
        idxs = [i for i, s in enumerate(foot_states) if s == fs]
        by_foot_state[fs] = {
            "n": len(idxs),
            "new_cnn_flip_tta": _point_error_stats([new_cnn_pts[i] for i in idxs], [gt_foot_pts[i] for i in idxs], h_mat),
            "old_halfbody_cnn": _point_error_stats([old_cnn_pts[i] for i in idxs], [gt_foot_pts[i] for i in idxs], h_mat),
            "new_bbox_bottom_baseline": _point_error_stats([base_new_pts[i] for i in idxs], [gt_foot_pts[i] for i in idxs], h_mat),
        }

    margin_gt_summary = {}
    for m_sc in MARGIN_CANDIDATES:
        mk = f"{m_sc:.2f}"
        mr = margin_gt_records[mk]
        nd = max(1, mr["n_det_pos"])
        od = max(1, mr["other_denom"])
        margin_gt_summary[mk] = {
            "n_detected_positives": mr["n_det_pos"],
            "crop_head_clip_rate_pct": round(mr["head_clip"] / nd * 100.0, 2),
            "crop_foot_clip_rate_pct": round(mr["foot_clip"] / nd * 100.0, 2),
            "other_player_intrusion_rate_on_frames_with_other_pct": round(mr["other_intrude"] / od * 100.0, 2) if mr["other_denom"] > 0 else 0.0,
            "other_player_intrusion_rate_overall_pct": round(mr["other_intrude"] / nd * 100.0, 2),
            "mean_bg_ratio_pct": round(float(np.mean(mr["bg_ratios"])) * 100.0, 2) if mr["bg_ratios"] else None,
            "excessive_bg_gt80_rate_pct": round(mr["excess_bg"] / nd * 100.0, 2),
            "stage2_localization_on_human_gt": _point_error_stats(mr["preds_px"], mr["gts_px"], h_mat),
        }

    return {
        "status": "COMPLETED_ON_HUMAN_GT",
        "human_labeled_frames": len(eval_records),
        "positive_frames": sum(1 for r in eval_records if r["has_gt"]),
        "negative_frames": sum(1 for r in eval_records if not r["has_gt"]),
        "overlay_image": _portable_rel(overlay_out_path, get_default_paths()["root"]),
        "stage1_detection": {
            "old_halfbody_iou50": _summarize_det(eval_records, "old_box", "old_iou", 0.50),
            "new_fullbody_iou50": _summarize_det(eval_records, "new_box", "new_iou", 0.50),
            "new_fullbody_iou75": _summarize_det(eval_records, "new_box", "new_iou", 0.75),
            "raw_bbox_body_truncation": {
                "old_halfbody_head_clip_rate_pct": round(bbox_head_clip_old / max(1, n_det_both_old) * 100.0, 2),
                "old_halfbody_foot_clip_rate_pct": round(bbox_foot_clip_old / max(1, n_det_both_old) * 100.0, 2),
                "new_fullbody_head_clip_rate_pct": round(bbox_head_clip_new / max(1, n_det_both_new) * 100.0, 2),
                "new_fullbody_foot_clip_rate_pct": round(bbox_foot_clip_new / max(1, n_det_both_new) * 100.0, 2),
            },
            "by_pose": by_pose,
        },
        "crop_quality_and_margin_on_human_gt": margin_gt_summary,
        "stage2_on_human_blind_gt": {
            "overall_new_cnn_flip_tta": _point_error_stats(new_cnn_pts, gt_foot_pts, h_mat),
            "overall_old_halfbody_cnn": _point_error_stats(old_cnn_pts, gt_foot_pts, h_mat),
            "overall_new_bbox_baseline": _point_error_stats(base_new_pts, gt_foot_pts, h_mat),
            "by_foot_state": by_foot_state,
        },
    }


def _summarize_det(records: list[dict], box_key: str, iou_key: str, iou_thresh: float) -> dict:
    tp = fp = fn = tn = 0
    pos_ious = []
    for rec in records:
        has_gt = rec["has_gt"]
        pred_b = rec[box_key]
        iou_v = rec[iou_key]
        if has_gt:
            pos_ious.append(iou_v)
            if pred_b is not None and iou_v >= iou_thresh:
                tp += 1
            else:
                fn += 1
                if pred_b is not None:
                    fp += 1
        else:
            if pred_b is None:
                tn += 1
            else:
                fp += 1
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec_rate / (prec + rec_rate)) if (prec + rec_rate) > 0 else 0.0
    miss = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    arr_iou = np.asarray(pos_ious, dtype=np.float64) if pos_ious else np.zeros(1)
    return {
        "iou_threshold": iou_thresh,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec * 100.0, 2),
        "recall": round(rec_rate * 100.0, 2),
        "f1": round(f1 * 100.0, 2),
        "miss_rate_pct": round(miss * 100.0, 2),
        "mean_iou_on_positives": round(float(np.mean(arr_iou)), 4),
        "median_iou_on_positives": round(float(np.median(arr_iou)), 4),
    }


def _run_pipeline_variant_on_video(
    video_path: Path,
    cfg: dict,
    bg: np.ndarray,
    model: NearFootSEResNet,
    device: torch.device,
    full_body: bool,
    margin_scale: float,
    cy_ratio: float,
    min_rel_lift: float,
    duration_sec: float = 600.0,
    sample_fps: float = 5.0,
    bench_first_sec: float = 60.0,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Chay mot bien the pipeline (Old Half-body hoac New Full-body) tren cung video va do hieu nang."""
    near_poly = get_near_court_polygon_px(cfg["H_inv"])
    h_mat = cfg["H"]

    cap = cv2.VideoCapture(str(video_path))
    in_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    step = max(1, int(round(in_fps / sample_fps)))
    max_frame = int(round(duration_sec * in_fps))
    bench_max_frame = int(round(bench_first_sec * in_fps))

    kalman = NearCourtKalman2D(process_noise=2.8, meas_noise=0.08, max_consecutive_rejects=3)
    timeline: list[dict] = []
    rejects = {"camera_cut": 0, "no_player": 0, "multi_blob": 0, "out_of_near_court": 0, "outlier": 0}
    prev_pos_m = None

    t_read_ms, t_fg_ms, t_cnn_ms, t_hk_ms, t_tot_ms = [], [], [], [], []
    tracemalloc.start()
    t0_all = time.perf_counter()
    t_grab_acc = 0.0
    f_idx = 0
    try:
        while f_idx < max_frame:
            tg0 = time.perf_counter()
            ok_g = cap.grab()
            t_grab_acc += (time.perf_counter() - tg0) * 1000.0
            if not ok_g:
                break
            if f_idx % step == 0:
                tr0 = time.perf_counter()
                ok, frame = cap.retrieve()
                read_ms = t_grab_acc + (time.perf_counter() - tr0) * 1000.0
                t_grab_acc = 0.0
                if not ok:
                    break
                in_bench = f_idx < bench_max_frame
                if in_bench:
                    t_read_ms.append(read_ms)
                t_sec = round(f_idx / in_fps, 4)

                row = {
                    "frame_idx": f_idx,
                    "time_sec": t_sec,
                    "dt_sec": round(step / in_fps, 4),
                    "status": "lost_no_player",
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

                tf0 = time.perf_counter()
                if is_camera_cut(frame, bg, near_poly):
                    fg_ms = (time.perf_counter() - tf0) * 1000.0
                    if in_bench:
                        t_fg_ms.append(fg_ms)
                        t_tot_ms.append(read_ms + fg_ms)
                    rejects["camera_cut"] += 1
                    row["status"] = "lost_camera_cut"
                    kalman.clear()
                    prev_pos_m = None
                    timeline.append(row)
                    f_idx += 1
                    continue

                near_mask = extract_foreground_mask(frame, bg, near_poly)
                seed_bbox, reason = find_near_player_blob(near_mask, h_mat, prev_pos_m=prev_pos_m)
                if seed_bbox is None:
                    fg_ms = (time.perf_counter() - tf0) * 1000.0
                    if in_bench:
                        t_fg_ms.append(fg_ms)
                        t_tot_ms.append(read_ms + fg_ms)
                    rejects[reason] = rejects.get(reason, 0) + 1
                    row["status"] = f"lost_{reason}"
                    timeline.append(row)
                    f_idx += 1
                    continue

                if full_body:
                    bbox, use_mask = expand_full_body_player(frame, bg, near_mask, seed_bbox, cfg["H_inv"])
                else:
                    bbox, use_mask = seed_bbox, near_mask

                x, y, bw, bh = bbox
                side = float(max(bw, bh) * margin_scale)
                cx, cy = float(x + bw * 0.5), float(y + bh * cy_ratio)
                rgb_crop, (x0, y0, scale) = crop_square_with_pad(frame, cx, cy, side, CROP_SIZE)
                bg_crop, _ = crop_square_with_pad(bg, cx, cy, side, CROP_SIZE)
                mask_crop, _ = crop_square_with_pad(use_mask, cx, cy, side, CROP_SIZE)
                fg_ms = (time.perf_counter() - tf0) * 1000.0
                if in_bench:
                    t_fg_ms.append(fg_ms)

                tc0 = time.perf_counter()
                x5 = build_5ch_input(rgb_crop, bg_crop, mask_crop)
                ten = torch.from_numpy(x5).unsqueeze(0).to(device)
                pred_t, conf_t = predict_with_flip_tta_with_conf(model, ten)
                pred_norm = pred_t[0].cpu().numpy()
                conf_val = float(conf_t[0].item())
                cnn_ms = (time.perf_counter() - tc0) * 1000.0
                if in_bench:
                    t_cnn_ms.append(cnn_ms)

                th0 = time.perf_counter()
                foot_u = float(x0 + float(pred_norm[0] * (CROP_SIZE - 1.0)) / scale)
                foot_v = float(y0 + float(pred_norm[1] * (CROP_SIZE - 1.0)) / scale)
                pt_m = project_points(h_mat, np.array([[foot_u, foot_v]], dtype=np.float32))[0]
                xm_raw, ym_raw = float(pt_m[0]), float(pt_m[1])

                row.update({
                    "confidence": round(conf_val, 4),
                    "foot_u": round(foot_u, 2),
                    "foot_v": round(foot_v, 2),
                    "x_m_raw": round(xm_raw, 4),
                    "y_m_raw": round(ym_raw, 4),
                    "bbox_x": x,
                    "bbox_y": y,
                    "bbox_w": bw,
                    "bbox_h": bh,
                })

                if not (0.0 <= xm_raw <= COURT_W and HALF_L <= ym_raw <= COURT_L):
                    rejects["out_of_near_court"] += 1
                    row["status"] = "lost_out_of_court"
                else:
                    accepted, sx, sy, _inn, acc = kalman.gate_and_update(t_sec, xm_raw, ym_raw, max_accel_mps2=42.0)
                    row["accel_mps2"] = acc
                    if not accepted:
                        rejects["outlier"] += 1
                        row["status"] = "lost_outlier"
                    else:
                        row["status"] = "predicted"
                        row["contact_state"] = "ground_contact"
                        row["x_m"] = round(sx, 3)
                        row["y_m"] = round(sy, 3)
                        prev_pos_m = (sx, sy)

                hk_ms = (time.perf_counter() - th0) * 1000.0
                if in_bench:
                    t_hk_ms.append(hk_ms)
                    t_tot_ms.append(read_ms + fg_ms + cnn_ms + hk_ms)
                timeline.append(row)
            f_idx += 1
    finally:
        cap.release()

    total_runtime = time.perf_counter() - t0_all
    _, peak_heap = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    classify_uncertain_frames(timeline, min_confidence=0.35)
    detect_airborne_frames(timeline, min_rel_lift=min_rel_lift)
    interpolate_short_gaps(timeline, max_gap_sec=0.65, max_gap_dist_m=3.0)
    stats = compute_timestamp_analytics(timeline, target_duration_sec=duration_sec, default_dt_sec=step / in_fps)

    floor_rows = [r for r in timeline if r["contact_state"] in ("ground_contact", "interpolated") and r["x_m"] != ""]
    xs_m = np.array([float(r["x_m"]) for r in floor_rows], dtype=np.float64)
    ys_m = np.array([float(r["y_m"]) for r in floor_rows], dtype=np.float64)
    wts = np.array([float(r["dt_sec"]) for r in floor_rows], dtype=np.float64)

    s_tot = _stats_ms(t_tot_ms)
    total_sampled = stats["total_sampled_frames"]
    stage1_accepted = total_sampled - rejects["camera_cut"] - rejects["no_player"] - rejects["multi_blob"]

    info = {
        "pipeline_variant": "full_body_two_stage" if full_body else "pre_fullbody_half_crop",
        "crop_margin_scale": margin_scale,
        "airborne_min_rel_lift": min_rel_lift,
        "total_sampled_frames": total_sampled,
        "stage1_region_accepted_frames": stage1_accepted,
        "stage1_region_acceptance_rate_pct": round(stage1_accepted / max(1, total_sampled) * 100.0, 2),
        "valid_active_points": stats["valid_points"],
        "end_to_end_coverage_pct": stats["coverage_pct"],
        "floor_contact_points": stats["floor_contact_points"],
        "floor_coverage_pct": stats["floor_coverage_pct"],
        "airborne_points_excluded_from_floor": stats["airborne_count"],
        "airborne_events_count": stats["airborne_events_count"],
        "interpolated_points": stats["interpolated_count"],
        "uncertain_points": stats["uncertain_count"],
        "error_and_reject_counts": {
            **rejects,
            "total_anomalous_or_out_points": rejects["out_of_near_court"] + rejects["outlier"] + stats["uncertain_count"],
        },
        "active_time_sec": stats["active_time_sec"],
        "lost_time_sec": stats["lost_time_sec"],
        "analyzed_span_sec": stats["analyzed_span_sec"],
        "total_distance_m": stats["total_distance_m"],
        "mean_speed_mps": stats["mean_speed_mps"],
        "max_speed_mps_filtered": stats["max_speed_mps_filtered"],
        "mean_position_m": stats["mean_position_m"],
        "zone_3x3": stats["zone_3x3"],
        "performance_60s_benchmark": {
            "sampled_frames": len(t_tot_ms),
            "video_read_mean_ms": _stats_ms(t_read_ms)["mean_ms"],
            "stage1_fg_and_crop_mean_ms": _stats_ms(t_fg_ms)["mean_ms"],
            "stage2_cnn_tta_mean_ms": _stats_ms(t_cnn_ms)["mean_ms"],
            "homography_kalman_mean_ms": _stats_ms(t_hk_ms)["mean_ms"],
            "total_mean_ms_per_frame": s_tot["mean_ms"],
            "compute_fps": round(1000.0 / s_tot["mean_ms"], 2) if s_tot["mean_ms"] > 0 else 0.0,
            "peak_python_heap_mb": round(peak_heap / (1024.0 * 1024.0), 2),
            "peak_process_rss_mb": _get_process_rss_mb(),
        },
        "full_10min_wall_runtime_sec": round(total_runtime, 2),
    }
    return info, xs_m, ys_m, wts


def compare_old_vs_new_on_same_paris_frames(
    work_dir: Path,
    cfg_paris: dict,
    bg_paris: np.ndarray,
    model_old: NearFootSEResNet,
    model_new: NearFootSEResNet,
    device: torch.device,
) -> dict:
    """So sanh sai so dinh vi ban chan giua pipeline cu va moi tren cung cac frame Paris (khong phu thuoc kich thuoc crop)."""
    meta_p = work_dir / "near_dataset" / "metadata.csv"
    ver42_p = work_dir / "near_dataset" / "verified_labels.csv"
    meta_hb_p = work_dir / "near_dataset" / "metadata_halfbody_backup.csv"
    if not meta_p.exists():
        return {}

    paris_rows = [r for r in csv.DictReader(meta_p.open("r", encoding="utf-8")) if r["clip"] == "paris"]
    near_poly = get_near_court_polygon_px(cfg_paris["H_inv"])
    h_mat = cfg_paris["H"]

    old_preds, new_preds, old_bases, new_bases, auto_gts = [], [], [], [], []
    ver42_map: dict[str, tuple[float, float]] = {}
    if ver42_p.exists():
        for r in csv.DictReader(ver42_p.open("r", encoding="utf-8")):
            ux = float(r["crop_x0"]) + float(r["foot_cx"]) / float(r["crop_scale"])
            uy = float(r["crop_y0"]) + float(r["foot_cy"]) / float(r["crop_scale"])
            ver42_map[r["src_frame"]] = (ux, uy)

    old_p42, new_p42, g42 = [], [], []
    for r in paris_rows:
        src_p = Path(r["src_frame"])
        if not src_p.exists():
            continue
        frame = read_image(src_p)
        near_mask = extract_foreground_mask(frame, bg_paris, near_poly)
        seed_bbox, _ = find_near_player_blob(near_mask, h_mat)
        if seed_bbox is None:
            continue
        full_bbox, full_mask = expand_full_body_player(frame, bg_paris, near_mask, seed_bbox, cfg_paris["H_inv"])

        ou, ov, _, _ = _infer_foot_on_bbox(frame, bg_paris, near_mask, seed_bbox, OLD_HALFBODY_MARGIN, 0.54, model_old, device)
        nu, nv, _, _ = _infer_foot_on_bbox(frame, bg_paris, full_mask, full_bbox, NEW_FULLBODY_MARGIN, 0.52, model_new, device)

        # Quy uoc auto_twofeet_midpoint toan than tren cung khung 1280x720
        gx, gy = estimate_contact_point(full_mask, full_bbox)
        old_preds.append((ou, ov))
        new_preds.append((nu, nv))
        old_bases.append((float(seed_bbox[0] + seed_bbox[2] * 0.5), float(seed_bbox[1] + seed_bbox[3] - 1.0)))
        new_bases.append((float(full_bbox[0] + full_bbox[2] * 0.5), float(full_bbox[1] + full_bbox[3] - 1.0)))
        auto_gts.append((gx, gy))

        if r["src_frame"] in ver42_map:
            old_p42.append((ou, ov))
            new_p42.append((nu, nv))
            g42.append(ver42_map[r["src_frame"]])

    out = {
        "same_64_paris_frames_vs_auto_twofeet_midpoint": {
            "old_halfbody_cnn": _point_error_stats(old_preds, auto_gts, h_mat),
            "new_fullbody_cnn": _point_error_stats(new_preds, auto_gts, h_mat),
            "old_bbox_bottom_baseline": _point_error_stats(old_bases, auto_gts, h_mat),
            "new_bbox_bottom_baseline": _point_error_stats(new_bases, auto_gts, h_mat),
        },
    }
    if g42:
        out["same_paris_frames_vs_42_manual_single_pivot_foot"] = {
            "convention_note": "42 mau verified_labels.csv duoc click theo 1 chan tru (khac quy uoc trung diem 2 chan).",
            "old_halfbody_cnn": _point_error_stats(old_p42, g42, h_mat),
            "new_fullbody_cnn": _point_error_stats(new_p42, g42, h_mat),
        }
    return out


def render_old_vs_new_heatmap_figure(
    xs_old: np.ndarray,
    ys_old: np.ndarray,
    w_old: np.ndarray,
    xs_new: np.ndarray,
    ys_new: np.ndarray,
    w_new: np.ndarray,
    out_path: Path,
) -> dict:
    """So sanh dinh luong va truc quan ban do nhiet KDE 10 phut giua pipeline cu va moi."""
    d_old = _compute_fine_kde(xs_old, ys_old, weights=w_old, res=200, sigma_m=0.11, gamma=0.42)
    d_new = _compute_fine_kde(xs_new, ys_new, weights=w_new, res=200, sigma_m=0.11, gamma=0.42)

    flat_o = d_old.ravel()
    flat_n = d_new.ravel()
    corr = float(np.corrcoef(flat_o, flat_n)[0, 1]) if (np.std(flat_o) > 0 and np.std(flat_n) > 0) else 1.0
    mean_abs_diff = float(np.mean(np.abs(flat_o - flat_n)))
    p95_abs_diff = float(np.percentile(np.abs(flat_o - flat_n), 95))

    cmap = _build_reference_cmap()
    cutoff = 0.11
    plt.rcParams["font.family"] = "Segoe UI"
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.9), dpi=160)
    fig.patch.set_facecolor("#0f172a")

    titles = [
        f"Trước mở rộng toàn thân ({len(xs_old):,} điểm sàn)",
        f"Two-Stage Toàn thân hiện tại ({len(xs_new):,} điểm sàn)",
        f"Độ lệch mật độ |ΔKDE| (r = {corr:.4f})",
    ]
    for idx_ax, (ax, mat, ttl) in enumerate(zip(axes, (d_old, d_new, np.abs(d_new - d_old)), titles)):
        ax.set_facecolor("#427952" if idx_ax < 2 else "#1e293b")
        if idx_ax < 2:
            m_mat = np.ma.masked_where(mat < cutoff, mat)
            ax.imshow(m_mat, extent=[0.0, COURT_W, COURT_L, HALF_L], origin="upper", cmap=cmap, vmin=cutoff, vmax=1.0, alpha=0.92)
            _draw_near_bwf_lines(ax, line_color="#f8fafc", lw=1.6, net_color="#fbbf24")
        else:
            im_d = ax.imshow(mat, extent=[0.0, COURT_W, COURT_L, HALF_L], origin="upper", cmap="magma", vmin=0.0, vmax=max(0.15, float(mat.max())))
            _draw_near_bwf_lines(ax, line_color="#94a3b8", lw=1.2, net_color="#fbbf24")
            plt.colorbar(im_d, ax=ax, fraction=0.046, pad=0.03)
        ax.set_xlim(-0.08, COURT_W + 0.08)
        ax.set_ylim(COURT_L + 0.08, HALF_L - 0.08)
        ax.set_aspect("equal")
        ax.set_title(ttl, color="#f8fafc", fontsize=10, fontweight="bold")
        ax.tick_params(colors="#cbd5e1", labelsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="#0f172a", bbox_inches="tight")
    plt.close(fig)

    return {
        "kde_pearson_correlation": round(corr, 5),
        "kde_mean_abs_diff": round(mean_abs_diff, 5),
        "kde_p95_abs_diff": round(p95_abs_diff, 5),
        "comparison_figure": _portable_rel(out_path, get_default_paths()["root"]),
    }


def _isolated_60s_bench_subprocess(
    video_path: Path,
    model_path: Path,
    full_body: bool,
    margin_scale: float,
    cy_ratio: float,
    min_rel_lift: float,
    sample_fps: float,
) -> dict:
    """Chay benchmark 60s trong tien trinh con doc lap de do Peak Process RSS chinh xac."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--video",
        str(video_path),
        "--single-bench60-json",
        "--bench-model",
        str(model_path),
        "--bench-margin",
        str(margin_scale),
        "--bench-cy",
        str(cy_ratio),
        "--bench-lift",
        str(min_rel_lift),
        "--sample-fps",
        str(sample_fps),
    ]
    if full_body:
        cmd.append("--bench-fullbody")
    raw = subprocess.check_output(cmd, text=True, encoding="utf-8")
    for line in reversed(raw.strip().splitlines()):
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"Khong doc duoc JSON benchmark 60s: {raw[-300:]}")


def _save_visual_audit_grid(records: list[dict], out_path: Path) -> None:
    """Tao anh luoi 12 mau dai dien tu 48 khung hinh kiem duyet truc quan (bao gom ca mau miss)."""
    if not records:
        return
    # Chon toi da 12 mau can doi qua ca 7 nhom tu the, uu tien dua mau loi/bo sot vao de minh bach
    chosen: list[dict] = []
    used_ids: set[str] = set()

    def _pick(pool: list[dict], limit: int) -> None:
        n_add = 0
        for rec in pool:
            eid = rec["eval_id"]
            if eid in used_ids:
                continue
            p_img = Path(rec.get("preview_img", ""))
            if not p_img.exists():
                p_img = Path(rec.get("src_frame", ""))
            if not p_img.exists():
                continue
            chosen.append(rec)
            used_ids.add(eid)
            n_add += 1
            if n_add >= limit:
                break

    # 1) Dua toan bo mau co loi (neu co, toi da 2)
    flagged = [r for r in records if r.get("verdict") and r.get("verdict") != "pass"]
    _pick(flagged, 2)
    # 2) Chon dai dien deu cac nhom
    bucket_quotas = [
        ("standing", 2),
        ("wide_lunge", 2),
        ("airborne", 2),
        ("fast_motion", 2),
        ("direction_change", 1),
        ("occluded", 1),
        ("negative", 2),
    ]
    for bname, quota in bucket_quotas:
        sub = [r for r in records if r.get("sample_bucket") == bname]
        # Uu tien mau chua duoc chon trong nhom
        already = sum(1 for c in chosen if c.get("sample_bucket") == bname)
        need = max(0, quota - already)
        if need > 0:
            _pick(sub, need)
    if len(chosen) < 12:
        _pick(records, 12 - len(chosen))
    chosen = sorted(chosen[:12], key=lambda x: x["eval_id"])

    cols = 4
    rows = (len(chosen) + cols - 1) // cols
    tw, th = 320, 180
    canvas = np.full((rows * th, cols * tw, 3), 24, dtype=np.uint8)
    for idx, rec in enumerate(chosen):
        r, c = divmod(idx, cols)
        p_img = Path(rec.get("preview_img", ""))
        if not p_img.exists():
            p_img = Path(rec.get("src_frame", ""))
        img = read_image(p_img)
        tile = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        v_str = rec.get("verdict", "")
        is_ok = v_str == "pass"
        det = rec.get("pred_detected") == "1"
        if is_ok and det:
            badge = "TP/PASS"
            bg_col = (24, 92, 46)
        elif is_ok and not det:
            badge = "TN/PASS"
            bg_col = (35, 75, 115)
        elif (not is_ok) and (not det):
            badge = "FN/MISS"
            bg_col = (32, 32, 175)
        else:
            badge = v_str.upper()[:10]
            bg_col = (25, 95, 185)
        cv2.rectangle(tile, (0, 0), (tw, 22), (18, 22, 28), -1)
        cv2.rectangle(tile, (tw - 72, 0), (tw, 22), bg_col, -1)
        lbl = f"{rec['eval_id'][-3:]} [{rec['sample_bucket']}] t={rec['time_sec']}s"
        cv2.putText(tile, lbl[:30], (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(tile, badge, (tw - 67, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile

    save_image(out_path, canvas)


def summarize_human_visual_audit(audit_json_path: Path, grid_out_path: Path) -> dict:
    """Tong hop ket qua kiem duyet truc quan thu cong 48 khung hinh (khong tinh IoU pixel)."""
    if not audit_json_path.exists():
        return {
            "status": "PENDING_VISUAL_AUDIT",
            "reviewed_frames": 0,
            "total_frames": 0,
            "note": "Chua co tep human_visual_audit_48.json. Chay src/audit_visual_gui.py de duyet truc quan.",
        }

    raw = json.loads(audit_json_path.read_text(encoding="utf-8"))
    records = raw.get("records", [])
    reviewed = [r for r in records if r.get("verdict")]
    if not reviewed:
        return {
            "status": "PENDING_VISUAL_AUDIT",
            "reviewed_frames": 0,
            "total_frames": len(records),
            "note": "Chua co khung hinh nao duoc duyet trong human_visual_audit_48.json.",
        }

    verdict_keys = (
        "pass",
        "head_clipped",
        "foot_clipped",
        "other_player_or_excess_bg",
        "miss_or_false_positive",
        "foot_point_off",
    )
    v_counts = {k: 0 for k in verdict_keys}
    tp = fp = fn = tn = 0
    det_total = 0
    det_pass = 0
    by_bucket: dict[str, dict] = {}
    flagged: list[dict] = []

    for r in reviewed:
        v = str(r.get("verdict", ""))
        v_counts[v] = v_counts.get(v, 0) + 1
        det = str(r.get("pred_detected", "0")) == "1"
        b = str(r.get("sample_bucket", "unknown"))
        if b not in by_bucket:
            by_bucket[b] = {"total": 0, "pass": 0, "miss_or_false_positive": 0, "other_issues": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
        by_bucket[b]["total"] += 1
        if v == "pass":
            by_bucket[b]["pass"] += 1
        elif v == "miss_or_false_positive":
            by_bucket[b]["miss_or_false_positive"] += 1
        else:
            by_bucket[b]["other_issues"] += 1

        if det:
            det_total += 1
            if v == "miss_or_false_positive":
                fp += 1
                by_bucket[b]["fp"] += 1
            else:
                tp += 1
                by_bucket[b]["tp"] += 1
                if v == "pass":
                    det_pass += 1
        else:
            if v == "miss_or_false_positive":
                fn += 1
                by_bucket[b]["fn"] += 1
            else:
                tn += 1
                by_bucket[b]["tn"] += 1

        if v != "pass":
            flagged.append({
                "eval_id": r["eval_id"],
                "time_sec": float(r["time_sec"]),
                "sample_bucket": b,
                "pred_detected": det,
                "pred_reason": r.get("pred_reason", ""),
                "verdict": v,
            })

    for b, st in by_bucket.items():
        st["pass_rate_pct"] = round(st["pass"] / max(1, st["total"]) * 100.0, 2)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    miss_rate = fn / (tp + fn) if (tp + fn) > 0 else 0.0

    _save_visual_audit_grid(reviewed, grid_out_path)

    n_rev = len(reviewed)
    d_den = max(1, det_total)
    return {
        "status": "COMPLETED_VISUAL_AUDIT",
        "methodology_note": (
            "Kiem duyet truc quan cap khung hinh (frame-level human visual audit) tren 48 khung phan tang "
            "bang cong cu src/audit_visual_gui.py; phan biet ro voi gan nhan BBox blind tinh IoU theo pixel."
        ),
        "total_frames": len(records),
        "reviewed_frames": n_rev,
        "overall_pass_count": v_counts["pass"],
        "overall_pass_rate_pct": round(v_counts["pass"] / n_rev * 100.0, 2),
        "verdict_counts": v_counts,
        "frame_level_detection_metrics": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision_pct": round(prec * 100.0, 2),
            "recall_pct": round(rec * 100.0, 2),
            "f1_pct": round(f1 * 100.0, 2),
            "miss_rate_pct": round(miss_rate * 100.0, 2),
        },
        "visual_quality_on_detected_frames": {
            "detected_frames": det_total,
            "full_pass_count": det_pass,
            "full_pass_rate_pct": round(det_pass / d_den * 100.0, 2),
            "head_clipped_count": v_counts["head_clipped"],
            "head_clipped_rate_pct": round(v_counts["head_clipped"] / d_den * 100.0, 2),
            "foot_clipped_count": v_counts["foot_clipped"],
            "foot_clipped_rate_pct": round(v_counts["foot_clipped"] / d_den * 100.0, 2),
            "other_player_or_excess_bg_count": v_counts["other_player_or_excess_bg"],
            "other_player_or_excess_bg_rate_pct": round(v_counts["other_player_or_excess_bg"] / d_den * 100.0, 2),
            "foot_point_off_count": v_counts["foot_point_off"],
            "foot_point_off_rate_pct": round(v_counts["foot_point_off"] / d_den * 100.0, 2),
        },
        "by_sample_bucket": by_bucket,
        "flagged_frames": flagged,
        "contact_sheet": _portable_rel(grid_out_path, get_default_paths()["root"]),
    }


def main() -> None:
    defaults = get_default_paths()
    parser = argparse.ArgumentParser(description="Kiem chung toan dien kien truc Two-Stage Detection.")
    parser.add_argument("--video", type=Path, required=True, help="Video kiem thu 10 phut (.mp4).")
    parser.add_argument("--old-model", type=Path, default=defaults["work"] / "models_archive" / "near_foot_cnn_halfbody.pt")
    parser.add_argument("--new-model", type=Path, default=defaults["default_model"])
    parser.add_argument("--gt-csv", type=Path, default=defaults["work"] / "eval_gt" / "stage1_2_gt.csv")
    parser.add_argument("--visual-audit-json", type=Path, default=defaults["work"] / "eval_gt" / "human_visual_audit_48.json")
    parser.add_argument("--duration-sec", type=float, default=600.0)
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--skip-10min-video", action="store_true", help="Chi chay danh gia tren GT + margin + frame roi (nhanh).")
    parser.add_argument("--refresh-60s-bench", action="store_true", help="Chay lai do hieu nang & Peak RSS doc lap 60s.")
    parser.add_argument("--single-bench60-json", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--bench-model", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--bench-fullbody", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--bench-margin", type=float, default=1.24, help=argparse.SUPPRESS)
    parser.add_argument("--bench-cy", type=float, default=0.52, help=argparse.SUPPRESS)
    parser.add_argument("--bench-lift", type=float, default=0.14, help=argparse.SUPPRESS)
    parser.add_argument("--out-json", type=Path, default=defaults["outputs"] / "two_stage_verification.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_paris = load_court_config(defaults["configs"] / "court_paris.json")
    bg_paris = read_image(defaults["calib_verify"] / "bg_paris.jpg")

    if args.single_bench60_json:
        m_bench = _load_cnn(args.bench_model or args.new_model, device)
        info_b, _, _, _ = _run_pipeline_variant_on_video(
            args.video,
            cfg_paris,
            bg_paris,
            m_bench,
            device,
            full_body=bool(args.bench_fullbody),
            margin_scale=float(args.bench_margin),
            cy_ratio=float(args.bench_cy),
            min_rel_lift=float(args.bench_lift),
            duration_sec=60.0,
            sample_fps=args.sample_fps,
            bench_first_sec=60.0,
        )
        print(json.dumps(info_b["performance_60s_benchmark"], ensure_ascii=False))
        return

    model_new = _load_cnn(args.new_model, device)
    model_old = _load_cnn(args.old_model, device) if args.old_model.exists() else model_new

    print("[1/4] Kiem toan bo nhan thu cong hien co...")
    label_audit = audit_existing_manual_foot_labels(defaults["work"])

    print("[2/4] Chay thi nghiem dinh luong CROP_MARGIN_SCALE...")
    margin_exp = evaluate_margin_experiment_on_dataset(
        defaults["work"],
        defaults["configs"],
        model_new,
        device,
        defaults["outputs"] / "crop_margin_ablation.png",
    )

    print("[3/4] Danh gia tren Ground Truth doc lap va kiem duyet truc quan 48 khung hinh...")
    human_gt_eval = evaluate_on_human_blind_gt(
        args.gt_csv,
        bg_paris,
        cfg_paris,
        model_old,
        model_new,
        device,
        defaults["outputs"] / "stage1_gt_vs_pred.jpg",
    )
    visual_audit_eval = summarize_human_visual_audit(
        args.visual_audit_json,
        defaults["outputs"] / "stage1_visual_audit_grid.jpg",
    )
    frame_loc_cmp = compare_old_vs_new_on_same_paris_frames(
        defaults["work"], cfg_paris, bg_paris, model_old, model_new, device
    )

    pipeline_cmp = {}
    if not args.skip_10min_video:
        print("[4/4] Do hieu nang doc lap 60s (300 mau) trong tien trinh rieng va chay so sanh 10 phut...")
        old_b60 = _isolated_60s_bench_subprocess(
            args.video, args.old_model if args.old_model.exists() else args.new_model, False, OLD_HALFBODY_MARGIN, 0.54, 0.22, args.sample_fps
        )
        new_b60 = _isolated_60s_bench_subprocess(
            args.video, args.new_model, True, NEW_FULLBODY_MARGIN, 0.52, 0.14, args.sample_fps
        )
        old_info, xo, yo, wo = _run_pipeline_variant_on_video(
            args.video,
            cfg_paris,
            bg_paris,
            model_old,
            device,
            full_body=False,
            margin_scale=OLD_HALFBODY_MARGIN,
            cy_ratio=0.54,
            min_rel_lift=0.22,
            duration_sec=args.duration_sec,
            sample_fps=args.sample_fps,
            bench_first_sec=0.0,
        )
        old_info["performance_60s_benchmark"] = old_b60

        # Neu da co ket qua 10 phut hien hanh khop cung duration_sec & sample_fps thi doc truc tiep hoac chay moi
        cur_csv_p = defaults["outputs"] / "near_positions_10min.csv"
        cur_sum_p = defaults["outputs"] / "summary.json"
        if (
            abs(args.duration_sec - 600.0) < 1e-3
            and abs(args.sample_fps - 5.0) < 1e-3
            and cur_csv_p.exists()
            and cur_sum_p.exists()
        ):
            cur_sum = json.loads(cur_sum_p.read_text(encoding="utf-8"))
            cur_rows = list(csv.DictReader(cur_csv_p.open("r", encoding="utf-8")))
            fl_rows = [r for r in cur_rows if r["contact_state"] in ("ground_contact", "interpolated") and r["x_m"] != ""]
            xn = np.array([float(r["x_m"]) for r in fl_rows], dtype=np.float64)
            yn = np.array([float(r["y_m"]) for r in fl_rows], dtype=np.float64)
            wn = np.array([float(r["dt_sec"]) for r in fl_rows], dtype=np.float64)
            rc = cur_sum["reject_counts"]
            tot_s = cur_sum["total_sampled_frames"]
            s1_acc = tot_s - rc["camera_cut"] - rc.get("camera_shift", 0) - rc["no_player"] - rc["multi_blob"]
            new_info = {
                "pipeline_variant": "full_body_two_stage",
                "crop_margin_scale": NEW_FULLBODY_MARGIN,
                "airborne_min_rel_lift": 0.14,
                "total_sampled_frames": tot_s,
                "stage1_region_accepted_frames": s1_acc,
                "stage1_region_acceptance_rate_pct": round(s1_acc / max(1, tot_s) * 100.0, 2),
                "valid_active_points": cur_sum["valid_points"],
                "end_to_end_coverage_pct": cur_sum["coverage_pct"],
                "floor_contact_points": cur_sum["floor_contact_points"],
                "floor_coverage_pct": cur_sum["floor_coverage_pct"],
                "airborne_points_excluded_from_floor": cur_sum["airborne_count"],
                "airborne_events_count": cur_sum["airborne_events_count"],
                "interpolated_points": cur_sum["interpolated_count"],
                "uncertain_points": cur_sum["uncertain_count"],
                "error_and_reject_counts": {
                    "camera_cut": rc["camera_cut"],
                    "no_player": rc["no_player"],
                    "multi_blob": rc["multi_blob"],
                    "out_of_near_court": rc["out_of_near_court"],
                    "outlier": rc["outlier"],
                    "total_anomalous_or_out_points": rc["out_of_near_court"] + rc["outlier"] + cur_sum["uncertain_count"],
                },
                "active_time_sec": cur_sum["active_time_sec"],
                "lost_time_sec": cur_sum["lost_time_sec"],
                "analyzed_span_sec": cur_sum["analyzed_span_sec"],
                "total_distance_m": cur_sum["total_distance_m"],
                "mean_speed_mps": cur_sum["mean_speed_mps"],
                "max_speed_mps_filtered": cur_sum["max_speed_mps_filtered"],
                "mean_position_m": cur_sum["mean_position_m"],
                "zone_3x3": cur_sum["zone_3x3"],
                "performance_60s_benchmark": new_b60,
                "full_10min_wall_runtime_sec": cur_sum["runtime_sec"],
            }
        else:
            new_info, xn, yn, wn = _run_pipeline_variant_on_video(
                args.video,
                cfg_paris,
                bg_paris,
                model_new,
                device,
                full_body=True,
                margin_scale=NEW_FULLBODY_MARGIN,
                cy_ratio=0.52,
                min_rel_lift=0.14,
                duration_sec=args.duration_sec,
                sample_fps=args.sample_fps,
                bench_first_sec=0.0,
            )
            new_info["performance_60s_benchmark"] = new_b60
        hm_cmp = render_old_vs_new_heatmap_figure(
            xo, yo, wo, xn, yn, wn, defaults["outputs"] / "pipeline_old_vs_new_comparison.png"
        )
        pipeline_cmp = {
            "video": args.video.name,
            "duration_sec": args.duration_sec,
            "sample_fps": args.sample_fps,
            "court_config": "court_paris.json",
            "pre_fullbody_pipeline": old_info,
            "current_two_stage_fullbody_pipeline": new_info,
            "heatmap_quality_comparison": hm_cmp,
        }
    elif args.out_json.exists():
        prev = json.loads(args.out_json.read_text(encoding="utf-8"))
        pipeline_cmp = prev.get("full_pipeline_old_vs_new_comparison", {})
        if pipeline_cmp.get("heatmap_quality_comparison"):
            pipeline_cmp["heatmap_quality_comparison"]["comparison_figure"] = "outputs/pipeline_old_vs_new_comparison.png"
        if args.refresh_60s_bench and pipeline_cmp.get("pre_fullbody_pipeline") and pipeline_cmp.get("current_two_stage_fullbody_pipeline"):
            print("[4/4] Do lai hieu nang & Peak RSS 60s trong tien trinh con doc lap...")
            pipeline_cmp["pre_fullbody_pipeline"]["performance_60s_benchmark"] = _isolated_60s_bench_subprocess(
                args.video, args.old_model if args.old_model.exists() else args.new_model, False, OLD_HALFBODY_MARGIN, 0.54, 0.22, args.sample_fps
            )
            pipeline_cmp["current_two_stage_fullbody_pipeline"]["performance_60s_benchmark"] = _isolated_60s_bench_subprocess(
                args.video, args.new_model, True, NEW_FULLBODY_MARGIN, 0.52, 0.14, args.sample_fps
            )

    payload = {
        "architecture_terminology": {
            "stage1_method": "Classical Full-body Region Detection (Lab temporal-median foreground + shadow suppression + near-court foot anchor + perspective-bounded connected-component expansion)",
            "is_ai_fullbody_detector": False,
            "stage2_method": "NearFootSEResNet (PyTorch, 5-channel Lab-diff + mask + coord_y, GroupNorm + SE + SpatialSoftArgmax2d)",
        },
        "human_ground_truth_evaluation": human_gt_eval,
        "human_visual_audit_48": visual_audit_eval,
        "crop_margin_scale_experiment": margin_exp,
        "stage2_existing_label_audit": label_audit,
        "same_frames_old_vs_new_localization": frame_loc_cmp,
        "full_pipeline_old_vs_new_comparison": pipeline_cmp,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[HOAN TAT] Da luu bao cao kiem chung -> {args.out_json}")


if __name__ == "__main__":
    main()
