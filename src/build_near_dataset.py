"""Tao tap du lieu crop VDV san gan (128x128) bang tru nen trung vi + khu bong do Lab.

Phan chia Leave-One-Court-Out theo tung tran dau:
    - train: japan, korea, china
    - val:   hylo_blue (san xanh duong chua tung thay khi train)
    - test:  paris (tran doc lap 10 phut)

Moi mau luu 3 anh 128x128: rgb.png, bg.png, mask.png va metadata trong metadata.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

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

CROP_SIZE = 128
CROP_MARGIN_SCALE = 1.24


def is_camera_cut(frame_bgr: np.ndarray, bg_bgr: np.ndarray, near_poly_px: np.ndarray, diff_thresh: float = 42.0) -> bool:
    """Phat hien canh chuyen camera / replay / zoom can mat bang do chenh lech trong vung san gan."""
    h, w = frame_bgr.shape[:2]
    poly_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [near_poly_px.astype(np.int32)], 255)
    diff = cv2.absdiff(frame_bgr, bg_bgr)
    mean_diff = float(cv2.mean(diff, mask=poly_mask)[:3][0] + cv2.mean(diff, mask=poly_mask)[:3][1] + cv2.mean(diff, mask=poly_mask)[:3][2]) / 3.0
    return mean_diff > diff_thresh


def extract_foreground_mask(
    frame_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    near_poly_px: np.ndarray,
) -> np.ndarray:
    """Tru nen trung vi theo khong gian mau Lab ket hop khu bong do va loc da giac san gan.

    Chi chuyen doi BGR->Lab ben trong hop gioi han cua da giac san gan (+8 px dem hinh thai hoc)
    de tang toc ~2x tren CPU ma van giu ket qua tuong duong ben trong nua san gan.
    """
    h, w = frame_bgr.shape[:2]
    poly_i32 = near_poly_px.astype(np.int32)
    px, py, pw, ph = cv2.boundingRect(poly_i32)
    pad = 8
    x0 = max(0, px - pad)
    y0 = max(0, py - pad)
    x1 = min(w, px + pw + pad)
    y1 = min(h, py + ph + pad)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    if x1 <= x0 or y1 <= y0:
        return full_mask

    poly_local = poly_i32 - np.array([x0, y0], dtype=np.int32)
    poly_roi = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(poly_roi, [poly_local], 255)

    f_lab = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    b_lab = cv2.cvtColor(bg_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)

    dl = f_lab[:, :, 0] - b_lab[:, :, 0]
    da = f_lab[:, :, 1] - b_lab[:, :, 1]
    db = f_lab[:, :, 2] - b_lab[:, :, 2]
    chroma_diff = np.hypot(da, db)
    color_dist = np.sqrt((dl * 0.85) ** 2 + da ** 2 + db ** 2)

    # Nguong chinh + khu bong do (vung chi toi di nhe, sac do khong doi)
    fg = (color_dist > 22.0) | (np.abs(dl) > 34.0)
    shadow = (dl < -4.0) & (dl > -58.0) & (chroma_diff < 11.5)
    mask_roi = (fg & (~shadow)).astype(np.uint8) * 255
    mask_roi = cv2.bitwise_and(mask_roi, poly_roi)

    mask_roi = cv2.morphologyEx(mask_roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask_roi = cv2.morphologyEx(mask_roi, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    full_mask[y0:y1, x0:x1] = mask_roi
    return full_mask


def find_near_player_blob(
    mask: np.ndarray,
    h_mat: np.ndarray,
    min_area: int = 900,
    max_area: int = 42000,
    min_h: int = 55,
    max_h: int = 340,
    prev_pos_m: tuple[float, float] | None = None,
) -> tuple[tuple[int, int, int, int] | None, str]:
    """Tim duy nhat 1 cum pixel hop le cua VDV san gan.

    Ho tro `prev_pos_m` (toa do met gan nhat) de giam nhan nham vot / bong / nguoi ngoai san
    khi co nhieu cum pixel. Tra ve (bbox=(x, y, w, h) | None, reason).
    """
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates: list[tuple[int, int, int, int, int, float]] = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        if bh < min_h or bh > max_h or bw < 16 or bw > 220:
            continue
        aspect = bh / max(1.0, float(bw))
        if aspect < 0.75 or aspect > 4.6:
            continue

        pt_m = project_points(h_mat, np.array([[x + bw * 0.5, y + bh]], dtype=np.float32))[0]
        if not (-0.6 <= pt_m[0] <= COURT_W + 0.6 and HALF_L - 0.35 <= pt_m[1] <= COURT_L + 0.7):
            continue
        dist_prev = float(np.hypot(pt_m[0] - prev_pos_m[0], pt_m[1] - prev_pos_m[1])) if prev_pos_m is not None else 0.0
        candidates.append((x, y, bw, bh, area, dist_prev))

    if not candidates:
        return None, "no_player"
    if len(candidates) >= 2:
        # Neu co nhieu cum lon ngang nhau -> uu tien cum gan vi tri hop le truoc do (neu cach biet ro)
        candidates.sort(key=lambda c: c[4], reverse=True)
        if candidates[1][4] > candidates[0][4] * 0.45:
            if prev_pos_m is not None:
                by_dist = sorted(candidates[:3], key=lambda c: c[5])
                if by_dist[0][5] <= 1.2 and by_dist[1][5] >= by_dist[0][5] + 1.1:
                    x, y, bw, bh, _, _ = by_dist[0]
                    return (x, y, bw, bh), "ok"
            return None, "multi_blob"
    x, y, bw, bh, _, _ = candidates[0]
    return (x, y, bw, bh), "ok"


def expand_full_body_player(
    frame_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    near_mask: np.ndarray,
    seed_bbox: tuple[int, int, int, int],
    h_inv: np.ndarray,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Mo rong vung tien canh VDV san gan tu hat giong nua duoi len toan than (dau den chan).

    Van dung da giac nua san gan lam diem neo ban chan de tranh bat nham VDV san xa,
    sau do noi lien cum tien canh len phia tren duong luoi trong hanh lang chieu cao phoi canh.
    """
    h_img, w_img = frame_bgr.shape[:2]
    sx, sy, sw, sh = seed_bbox
    y_bot = sy + sh

    y_net = float(project_points(h_inv, np.array([[COURT_W * 0.5, HALF_L]], dtype=np.float32))[0][1])
    y_back = float(project_points(h_inv, np.array([[COURT_W * 0.5, COURT_L]], dtype=np.float32))[0][1])
    depth_frac = float(np.clip((y_bot - y_net) / max(1.0, y_back - y_net), 0.0, 1.2))
    max_body_h = int(round((165.0 + 115.0 * depth_frac) * (h_img / 720.0)))

    pad_x = max(28, int(sw * 0.45))
    x0 = max(0, sx - pad_x)
    x1 = min(w_img, sx + sw + pad_x)
    y0 = max(0, y_bot - max_body_h)
    y1 = min(h_img, y_bot + 6)

    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return seed_bbox, near_mask

    f_lab = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    b_lab = cv2.cvtColor(bg_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    dl = f_lab[:, :, 0] - b_lab[:, :, 0]
    da = f_lab[:, :, 1] - b_lab[:, :, 1]
    db = f_lab[:, :, 2] - b_lab[:, :, 2]
    chroma_diff = np.hypot(da, db)
    color_dist = np.sqrt((dl * 0.85) ** 2 + da ** 2 + db ** 2)

    fg = (color_dist > 22.0) | (np.abs(dl) > 34.0)
    shadow = (dl < -4.0) & (dl > -58.0) & (chroma_diff < 11.5)
    roi_mask = (fg & (~shadow)).astype(np.uint8) * 255
    # Giup noi lien vung chan/than bi cat boi mep da giac san gan
    roi_mask = cv2.bitwise_or(roi_mask, near_mask[y0:y1, x0:x1])
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 9)))

    seed_roi = np.zeros_like(roi_mask)
    sy_l, sx_l = max(0, sy - y0), max(0, sx - x0)
    ey_l, ex_l = min(roi_mask.shape[0], sy + sh - y0), min(roi_mask.shape[1], sx + sw - x0)
    seed_roi[sy_l:ey_l, sx_l:ex_l] = near_mask[y0 + sy_l:y0 + ey_l, x0 + sx_l:x0 + ex_l]

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(roi_mask, connectivity=8)
    if num_labels <= 1:
        return seed_bbox, near_mask

    best_lbl = 0
    best_overlap = 0
    for lbl in range(1, num_labels):
        ov = int(np.count_nonzero((labels == lbl) & (seed_roi > 0)))
        if ov > best_overlap:
            best_overlap = ov
            best_lbl = lbl

    if best_lbl == 0:
        return seed_bbox, near_mask

    keep = (labels == best_lbl).astype(np.uint8)
    # Gop phan dau/mu bi tach nhe phia tren than nguoi (khoang ho <= 16 px, trung tam ngang hop ly)
    body_top = int(stats[best_lbl, cv2.CC_STAT_TOP])
    for lbl in range(1, num_labels):
        if lbl == best_lbl:
            continue
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 45 or area > 4500:
            continue
        l_top = int(stats[lbl, cv2.CC_STAT_TOP])
        l_bot = l_top + int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx_g = x0 + float(centroids[lbl][0])
        if (body_top - 16) <= l_bot <= (body_top + 10) and (sx - 12) <= cx_g <= (sx + sw + 12):
            keep[labels == lbl] = 1
            body_top = min(body_top, l_top)

    # Chong lan ngang sang doi thu / trong tai o phia tren hat giong
    ys_k, xs_k = np.nonzero(keep)
    if ys_k.size == 0:
        return seed_bbox, near_mask
    upper_mask = ys_k < max(0, sy - y0)
    if np.any(upper_mask):
        u_w = int(xs_k[upper_mask].max() - xs_k[upper_mask].min() + 1)
        if u_w > max(int(sw * 1.85), 195):
            lim_l = max(0, sx - 28 - x0)
            lim_r = min(keep.shape[1], sx + sw + 28 - x0)
            cut_y = max(0, sy - y0)
            keep[:cut_y, :lim_l] = 0
            keep[:cut_y, lim_r:] = 0

    ys_f, xs_f = np.nonzero(keep)
    if ys_f.size == 0:
        return seed_bbox, near_mask

    fx = max(0, min(sx, x0 + int(xs_f.min())))
    fy = max(0, min(sy, y0 + int(ys_f.min())))
    fx2 = min(w_img, max(sx + sw, x0 + int(xs_f.max()) + 1))
    fy2 = min(h_img, max(sy + sh, y0 + int(ys_f.max()) + 1))
    if fy2 - fy > max_body_h:
        fy = max(0, fy2 - max_body_h)
        keep[:max(0, fy - y0), :] = 0

    full_mask = np.zeros((h_img, w_img), dtype=np.uint8)
    full_mask[y0:y1, x0:x1] = keep * 255
    return (int(fx), int(fy), int(fx2 - fx), int(fy2 - fy)), full_mask


def _foot_bottom(xf: np.ndarray, yf: np.ndarray) -> tuple[float, float]:
    """Lay tam cua 15% pixel thap nhat cua mot cum ban chan."""
    y_cut = np.percentile(yf, 85)
    pick = yf >= y_cut
    return float(np.median(xf[pick])), float(np.median(yf[pick]))


def estimate_contact_point(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    """Uoc luong trung diem giua hai ban chan tu 28% phan duoi bbox toan than VDV.

    Tach nua trai / nua phai theo chieu ngang quanh trung tam vung chan, lay 15% day
    cua tung ben roi ghep:
        - X: trung diem giua 2 ban chan (0.5 * (lx + rx))
        - Y: thien 68% ve chan thap hon (dang tru san / gan camera hon)
    """
    x, y, bw, bh = bbox
    y_start = max(0, int(bh * 0.72))
    foot_band = mask[y + y_start:y + bh, x:x + bw]
    ys, xs = np.nonzero(foot_band)
    if len(xs) < 10:
        y_start = max(0, int(bh * 0.58))
        foot_band = mask[y + y_start:y + bh, x:x + bw]
        ys, xs = np.nonzero(foot_band)
    if len(xs) < 10:
        return float(x + bw * 0.5), float(y + bh - 1.0)

    mid_x = 0.5 * (float(xs.min()) + float(xs.max()))
    lm = xs <= mid_x
    rm = xs > mid_x
    if int(np.count_nonzero(lm)) >= 6 and int(np.count_nonzero(rm)) >= 6:
        lx, ly = _foot_bottom(xs[lm], ys[lm])
        rx, ry = _foot_bottom(xs[rm], ys[rm])
        fx = float(x + 0.5 * (lx + rx))
        fy = float(y + y_start + (0.68 * max(ly, ry) + 0.32 * min(ly, ry)))
    else:
        cx_f, cy_f = _foot_bottom(xs, ys)
        fx = float(x + cx_f)
        fy = float(y + y_start + cy_f)
    return fx, fy


def crop_square_with_pad(image: np.ndarray, cx: float, cy: float, side: float, out_size: int = CROP_SIZE) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Cat hinh vuong co dem vien (replicate/zero) va scale ve out_size x out_size.

    Tra ve (crop, (x0, y0, scale)).
    """
    h, w = image.shape[:2]
    half = side * 0.5
    x0 = int(round(cx - half))
    y0 = int(round(cy - half))
    x1 = x0 + int(round(side))
    y1 = y0 + int(round(side))

    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)

    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    patch = image[sy0:sy1, sx0:sx1]

    if pad_l or pad_t or pad_r or pad_b:
        border_val = 0 if image.ndim == 2 else (0, 0, 0)
        border_type = cv2.BORDER_CONSTANT if image.ndim == 2 else cv2.BORDER_REPLICATE
        patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, border_type, value=border_val)

    scale = out_size / float(patch.shape[0])
    interp = cv2.INTER_NEAREST if image.ndim == 2 else cv2.INTER_AREA
    crop = cv2.resize(patch, (out_size, out_size), interpolation=interp)
    return crop, (float(x0), float(y0), float(scale))


def build_contact_sheet(samples: list[dict], out_path: Path, max_items: int = 12) -> None:
    """Tao anh luoi 12 mau crop de kiem tra truc quan nhan chan (sao xanh la) va day bbox (tam giac cam)."""
    chosen = samples[:max_items]
    if not chosen:
        return
    cols = 4
    rows = (len(chosen) + cols - 1) // cols
    tile = 160
    canvas = np.full((rows * tile, cols * tile, 3), 24, dtype=np.uint8)

    for idx, row in enumerate(chosen):
        r, c = divmod(idx, cols)
        rgb = read_image(Path(row["rgb_path"]))
        vis = cv2.resize(rgb, (tile, tile), interpolation=cv2.INTER_CUBIC)
        scale = tile / float(CROP_SIZE)
        # Baseline day bbox
        bx, by = int(row["base_cx"] * scale), int(row["base_cy"] * scale)
        cv2.drawMarker(vis, (bx, by), (0, 165, 255), cv2.MARKER_TRIANGLE_UP, 10, 2)
        # Nhan tiep dat
        fx, fy = int(row["foot_cx"] * scale), int(row["foot_cy"] * scale)
        cv2.circle(vis, (fx, fy), 4, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(vis, f"{row['clip']}:{row['split']}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        canvas[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = vis

    save_image(out_path, canvas)


def main() -> None:
    defaults = get_default_paths()
    parser = argparse.ArgumentParser(description="Xay dung tap du lieu crop VDV san gan 128x128.")
    parser.add_argument("--raw-root", type=Path, default=defaults["raw_frames"])
    parser.add_argument("--bg-root", type=Path, default=defaults["calib_verify"])
    parser.add_argument("--config-dir", type=Path, default=defaults["configs"])
    parser.add_argument("--out-dir", type=Path, default=defaults["near_dataset"])
    parser.add_argument("--contact-sheet", type=Path, default=defaults["outputs"] / "dataset_samples.jpg")
    args = parser.parse_args()

    splits_map = {
        "japan": "train",
        "korea": "train",
        "china": "train",
        "hylo_blue": "val",
        "paris": "test",
    }

    rows: list[dict] = []
    stats_by_clip: dict[str, dict] = {}
    sample_id = 0

    for clip, split in splits_map.items():
        frame_dir = args.raw_root / clip
        cfg_path = args.config_dir / f"court_{clip}.json"
        bg_path = args.bg_root / f"bg_{clip}.jpg"
        if not frame_dir.exists() or not cfg_path.exists() or not bg_path.exists():
            print(f"[BO QUA] Thieu du lieu cho {clip}")
            continue

        cfg = load_court_config(cfg_path)
        bg = read_image(bg_path)
        near_poly_px = get_near_court_polygon_px(cfg["H_inv"])
        out_split_dir = args.out_dir / split / clip
        out_split_dir.mkdir(parents=True, exist_ok=True)

        rejects = {"camera_cut": 0, "no_player": 0, "multi_blob": 0}
        kept = 0
        for img_path in sorted(frame_dir.glob("*.jpg")):
            frame = read_image(img_path)
            if is_camera_cut(frame, bg, near_poly_px):
                rejects["camera_cut"] += 1
                continue
            mask = extract_foreground_mask(frame, bg, near_poly_px)
            seed_bbox, reason = find_near_player_blob(mask, cfg["H"])
            if seed_bbox is None:
                rejects[reason] = rejects.get(reason, 0) + 1
                continue

            bbox, full_mask = expand_full_body_player(frame, bg, mask, seed_bbox, cfg["H_inv"])
            x, y, bw, bh = bbox
            foot_x, foot_y = estimate_contact_point(full_mask, bbox)
            base_x, base_y = float(x + bw * 0.5), float(y + bh - 1.0)

            side = float(max(bw, bh) * CROP_MARGIN_SCALE)
            cx = float(x + bw * 0.5)
            cy = float(y + bh * 0.52)

            rgb_crop, (x0, y0, scale) = crop_square_with_pad(frame, cx, cy, side, CROP_SIZE)
            bg_crop, _ = crop_square_with_pad(bg, cx, cy, side, CROP_SIZE)
            mask_crop, _ = crop_square_with_pad(full_mask, cx, cy, side, CROP_SIZE)

            stem = f"{clip}_{sample_id:05d}"
            rgb_path = out_split_dir / f"{stem}_rgb.jpg"
            bg_crop_path = out_split_dir / f"{stem}_bg.jpg"
            mask_crop_path = out_split_dir / f"{stem}_mask.png"

            save_image(rgb_path, rgb_crop)
            save_image(bg_crop_path, bg_crop)
            save_image(mask_crop_path, mask_crop)

            foot_cx = float(np.clip((foot_x - x0) * scale, 0.0, CROP_SIZE - 1.0))
            foot_cy = float(np.clip((foot_y - y0) * scale, 0.0, CROP_SIZE - 1.0))
            base_cx = float(np.clip((base_x - x0) * scale, 0.0, CROP_SIZE - 1.0))
            base_cy = float(np.clip((base_y - y0) * scale, 0.0, CROP_SIZE - 1.0))

            rows.append(
                {
                    "sample_id": stem,
                    "split": split,
                    "clip": clip,
                    "src_frame": str(img_path),
                    "rgb_path": str(rgb_path),
                    "bg_path": str(bg_crop_path),
                    "mask_path": str(mask_crop_path),
                    "crop_x0": round(x0, 2),
                    "crop_y0": round(y0, 2),
                    "crop_side": round(side, 2),
                    "crop_scale": round(scale, 6),
                    "bbox_x": x,
                    "bbox_y": y,
                    "bbox_w": bw,
                    "bbox_h": bh,
                    "foot_cx": round(foot_cx, 2),
                    "foot_cy": round(foot_cy, 2),
                    "base_cx": round(base_cx, 2),
                    "base_cy": round(base_cy, 2),
                    "foot_px_x": round(foot_x, 2),
                    "foot_px_y": round(foot_y, 2),
                    "label_source": "auto_twofeet_midpoint",
                }
            )
            sample_id += 1
            kept += 1

        stats_by_clip[clip] = {"split": split, "kept": kept, "rejects": rejects}
        print(f"[OK] {clip} ({split}): giu {kept} mau | loai={rejects}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "metadata.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "total_samples": len(rows),
        "splits": {sp: sum(1 for r in rows if r["split"] == sp) for sp in ("train", "val", "test")},
        "by_clip": stats_by_clip,
    }
    (args.out_dir / "dataset_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Chon deu cac mau tu ca 5 clip de ve contact sheet
    preview = []
    for clip in splits_map:
        clip_rows = [r for r in rows if r["clip"] == clip]
        preview.extend(clip_rows[:3])
    build_contact_sheet(preview[:12], args.contact_sheet, max_items=12)
    print(f"[HOAN TAT] Tong {len(rows)} mau | {summary['splits']} -> {csv_path}")


if __name__ == "__main__":
    main()
