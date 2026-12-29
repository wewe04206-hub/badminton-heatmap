"""Hieu chuan 4 goc san cau long va tinh ma tran Homography chuan BWF.

San doi BWF: rong W = 6.10 m, dai L = 13.40 m (nua san gan: Y tu 6.70 m den 13.40 m).
He toa do san chuan:
    TL = (0.00, 0.00)  -> goc tren trai (san xa)
    TR = (6.10, 0.00)  -> goc tren phai (san xa)
    BR = (6.10, 13.40) -> goc duoi phai (san gan)
    BL = (0.00, 13.40) -> goc duoi trai (san gan)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

# Kich thuoc chuan san cau long BWF (met)
COURT_W = 6.10
COURT_L = 13.40
HALF_L = 6.70
SINGLES_INSET = 0.46
DOUBLE_BACK_INSET = 0.76
SHORT_SERVICE_OFFSET = 1.98

COURT_CORNERS_M = np.array(
    [
        [0.0, 0.0],
        [COURT_W, 0.0],
        [COURT_W, COURT_L],
        [0.0, COURT_L],
    ],
    dtype=np.float32,
)

# 12 duong ke chuan BWF de cham diem va ve overlay: ((x1, y1), (x2, y2))
BWF_LINES_M = [
    ((0.0, 0.0), (COURT_W, 0.0)),                                  # bien cuoi san xa
    ((0.0, COURT_L), (COURT_W, COURT_L)),                          # bien cuoi san gan
    ((0.0, DOUBLE_BACK_INSET), (COURT_W, DOUBLE_BACK_INSET)),      # vach giao cau doi xa
    ((0.0, COURT_L - DOUBLE_BACK_INSET), (COURT_W, COURT_L - DOUBLE_BACK_INSET)),  # vach giao cau doi gan
    ((0.0, HALF_L - SHORT_SERVICE_OFFSET), (COURT_W, HALF_L - SHORT_SERVICE_OFFSET)),  # vach ngan xa
    ((0.0, HALF_L + SHORT_SERVICE_OFFSET), (COURT_W, HALF_L + SHORT_SERVICE_OFFSET)),  # vach ngan gan
    ((0.0, 0.0), (0.0, COURT_L)),                                  # bien doc ngoai trai
    ((COURT_W, 0.0), (COURT_W, COURT_L)),                          # bien doc ngoai phai
    ((SINGLES_INSET, 0.0), (SINGLES_INSET, COURT_L)),              # bien doc don trai
    ((COURT_W - SINGLES_INSET, 0.0), (COURT_W - SINGLES_INSET, COURT_L)),  # bien doc don phai
    ((COURT_W / 2.0, 0.0), (COURT_W / 2.0, HALF_L - SHORT_SERVICE_OFFSET)),  # vach giua xa
    ((COURT_W / 2.0, HALF_L + SHORT_SERVICE_OFFSET), (COURT_W / 2.0, COURT_L)),  # vach giua gan
]

# 10 giao diem chuan BWF de kiem tra sai so tai chieu (px va cm)
CHECKPOINTS_BWF_M = {
    "far_doubles_left": (SINGLES_INSET, DOUBLE_BACK_INSET),
    "far_doubles_right": (COURT_W - SINGLES_INSET, DOUBLE_BACK_INSET),
    "far_short_left": (SINGLES_INSET, HALF_L - SHORT_SERVICE_OFFSET),
    "far_short_center": (COURT_W / 2.0, HALF_L - SHORT_SERVICE_OFFSET),
    "far_short_right": (COURT_W - SINGLES_INSET, HALF_L - SHORT_SERVICE_OFFSET),
    "near_short_left": (SINGLES_INSET, HALF_L + SHORT_SERVICE_OFFSET),
    "near_short_center": (COURT_W / 2.0, HALF_L + SHORT_SERVICE_OFFSET),
    "near_short_right": (COURT_W - SINGLES_INSET, HALF_L + SHORT_SERVICE_OFFSET),
    "near_doubles_left": (SINGLES_INSET, COURT_L - DOUBLE_BACK_INSET),
    "near_doubles_right": (COURT_W - SINGLES_INSET, COURT_L - DOUBLE_BACK_INSET),
}


def save_image(path: Path, image: np.ndarray) -> None:
    """Luu anh an toan tren Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), 95] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError(f"Khong ma hoa duoc anh: {path}")
    path.write_bytes(buf.tobytes())


def read_image(path: Path) -> np.ndarray:
    """Doc anh an toan tren Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {path}")
    return img


def compute_median_background(video_path: Path, n_samples: int = 35, max_duration_sec: float | None = None) -> np.ndarray:
    """Lay anh nen trung vi theo thoi gian bang cach doc tuan tu de tranh cham voi AV1."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_duration_sec is not None and max_duration_sec > 0:
        limit_frames = min(total_frames, int(fps * max_duration_sec)) if total_frames > 0 else int(fps * max_duration_sec)
    else:
        limit_frames = total_frames if total_frames > 0 else int(fps * 180)

    step = max(1, limit_frames // max(1, n_samples))
    samples: list[np.ndarray] = []
    idx = 0
    try:
        while idx < limit_frames and len(samples) < n_samples:
            if not cap.grab():
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    samples.append(frame)
            idx += 1
    finally:
        cap.release()

    if not samples:
        raise RuntimeError(f"Khong trich duoc mau nen tu {video_path}")
    median_bg = np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8)
    return median_bg


def _segment_court_surface(image_bgr: np.ndarray) -> tuple[np.ndarray, str]:
    """Tach mat san bang HSV; do mau chu dao trong vung trung tam san de tranh bi vien xanh duong danh lua."""
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # Vung trung tam san (y: 42%..84%, x: 30%..70%)
    roi = hsv[int(h * 0.42):int(h * 0.84), int(w * 0.30):int(w * 0.70)]
    green_roi = cv2.inRange(roi, np.array([35, 35, 45]), np.array([92, 255, 255]))
    blue_roi = cv2.inRange(roi, np.array([88, 40, 45]), np.array([132, 255, 255]))

    if int(np.count_nonzero(green_roi)) >= int(np.count_nonzero(blue_roi)) * 0.75:
        court_type = "green"
        mask = cv2.inRange(hsv, np.array([34, 30, 40]), np.array([92, 255, 255]))
    else:
        court_type = "blue"
        mask = cv2.inRange(hsv, np.array([88, 35, 40]), np.array([132, 255, 255]))

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask, court_type

    # Chon vung lon nhat gan trung tam khung hinh
    best_lbl = 1
    best_score = -1.0
    cx0, cy0 = w * 0.5, h * 0.62
    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < w * h * 0.05:
            continue
        x = stats[lbl, cv2.CC_STAT_LEFT]
        y = stats[lbl, cv2.CC_STAT_TOP]
        bw = stats[lbl, cv2.CC_STAT_WIDTH]
        bh = stats[lbl, cv2.CC_STAT_HEIGHT]
        dist = np.hypot((x + bw * 0.5) - cx0, (y + bh * 0.5) - cy0)
        score = area - dist * 120.0
        if score > best_score:
            best_score = score
            best_lbl = lbl

    clean = (labels == best_lbl).astype(np.uint8) * 255
    return clean, court_type


def _extract_white_line_map(image_bgr: np.ndarray, surface_mask: np.ndarray) -> np.ndarray:
    """Tao ban do vach trang chi nam ben trong va sat bien mat san."""
    dilated = cv2.dilate(surface_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    # Vach ke sang, do bao hoa thap/trung binh
    white = cv2.inRange(hsv, np.array([0, 0, 155]), np.array([180, 95, 255]))
    # Loc them bang do chenh lech do sang cuc bo (top-hat)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    _, bright_thin = cv2.threshold(tophat, 22, 255, cv2.THRESH_BINARY)

    combined = cv2.bitwise_and(cv2.bitwise_or(white, bright_thin), dilated)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return combined


def _line_abc(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float]:
    """Chuyen doan thang sang dang chuan hoa a*x + b*y + c = 0 voi sqrt(a^2+b^2)=1."""
    a = y1 - y2
    b = x2 - x1
    c = x1 * y2 - x2 * y1
    norm = float(np.hypot(a, b))
    if norm < 1e-6:
        return 0.0, 0.0, 0.0
    return a / norm, b / norm, c / norm


def _intersect_lines(l1: tuple[float, float, float], l2: tuple[float, float, float]) -> np.ndarray | None:
    """Giao diem cua 2 duong thang a*x + b*y + c = 0."""
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-5:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return np.array([x, y], dtype=np.float32)


def _cluster_lines(
    segments: list[tuple[float, float, float, float, float]],
    is_horizontal: bool,
    ref_coord: float,
    merge_dist: float,
) -> list[tuple[float, float, float, float]]:
    """Gom cum cac doan thang cung thuoc 1 vach ke san.

    Tra ve danh sach (a, b, c, total_length) da sap xep theo vi tri cat.
    """
    enriched = []
    for x1, y1, x2, y2, length in segments:
        a, b, c = _line_abc(x1, y1, x2, y2)
        if is_horizontal:
            if abs(b) < 1e-4:
                continue
            pos = -(a * ref_coord + c) / b  # giao diem voi duong doc x = ref_coord
        else:
            if abs(a) < 1e-4:
                continue
            pos = -(b * ref_coord + c) / a  # giao diem voi duong ngang y = ref_coord
        # Chuan hoa chieu vector phap tuyen
        if is_horizontal and b < 0:
            a, b, c = -a, -b, -c
        if not is_horizontal and a < 0:
            a, b, c = -a, -b, -c
        enriched.append((pos, a, b, c, length))

    enriched.sort(key=lambda t: t[0])
    clusters: list[list[tuple[float, float, float, float, float]]] = []
    for item in enriched:
        if not clusters or abs(item[0] - clusters[-1][-1][0]) > merge_dist:
            clusters.append([item])
        else:
            clusters[-1].append(item)

    result = []
    for cl in clusters:
        weights = np.array([it[4] for it in cl], dtype=np.float64)
        total_w = float(weights.sum())
        a_m = float(np.average([it[1] for it in cl], weights=weights))
        b_m = float(np.average([it[2] for it in cl], weights=weights))
        c_m = float(np.average([it[3] for it in cl], weights=weights))
        norm = float(np.hypot(a_m, b_m))
        if norm > 1e-6:
            result.append((a_m / norm, b_m / norm, c_m / norm, total_w))
    return result


def compute_homography(corners_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tinh H (px -> met) va H_inv (met -> px)."""
    src = np.asarray(corners_px, dtype=np.float32).reshape(4, 2)
    h_mat, _ = cv2.findHomography(src, COURT_CORNERS_M, method=0)
    h_inv = np.linalg.inv(h_mat)
    return h_mat, h_inv


def project_points(h_mat: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """Chieu mang diem (N, 2) qua ma tran Homography."""
    pts = np.asarray(pts_xy, dtype=np.float32).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, h_mat)
    return out.reshape(-1, 2)


def _score_candidate_quad(
    quad_px: np.ndarray,
    white_blur: np.ndarray,
    h_img: int,
    w_img: int,
    surface_mask: np.ndarray | None = None,
) -> float:
    """Cham diem 1 tu giac ung vien dua tren do trung khop voi 12 vach ke BWF."""
    tl, tr, br, bl = quad_px
    # Kiem tra hinh hoc phoi canh hop ly (bat buoc bao phu du chieu dai ca san)
    if not (tl[0] < tr[0] - 80 and bl[0] < br[0] - 120):
        return -1.0
    if not (tl[1] < bl[1] - h_img * 0.36 and tr[1] < br[1] - h_img * 0.36):
        return -1.0
    if tl[1] > h_img * 0.56 or tr[1] > h_img * 0.56:
        return -1.0
    if bl[1] < h_img * 0.72 or br[1] < h_img * 0.72:
        return -1.0
    top_w = float(np.hypot(*(tr - tl)))
    bot_w = float(np.hypot(*(br - bl)))
    if bot_w <= top_w * 1.12:
        return -1.0
    if quad_px[:, 0].min() < -0.15 * w_img or quad_px[:, 0].max() > 1.15 * w_img:
        return -1.0
    if quad_px[:, 1].min() < 0.05 * h_img or quad_px[:, 1].max() > 1.08 * h_img:
        return -1.0

    # Hai bien doc phai hoi tu len tren (trai: dx/dy < 0, phai: dx/dy > 0)
    slope_left = (bl[0] - tl[0]) / max(1.0, (bl[1] - tl[1]))
    slope_right = (br[0] - tr[0]) / max(1.0, (br[1] - tr[1]))
    if not (slope_left < -0.05 and slope_right > 0.05):
        return -1.0

    _, h_inv = compute_homography(quad_px)
    scores = []
    for p1_m, p2_m in BWF_LINES_M:
        ts = np.linspace(0.05, 0.95, 25)
        pts_m = np.stack(
            [p1_m[0] + (p2_m[0] - p1_m[0]) * ts, p1_m[1] + (p2_m[1] - p1_m[1]) * ts],
            axis=1,
        )
        pts_px = project_points(h_inv, pts_m)
        xs = np.round(pts_px[:, 0]).astype(int)
        ys = np.round(pts_px[:, 1]).astype(int)
        valid = (xs >= 0) & (xs < w_img) & (ys >= 0) & (ys < h_img)
        if np.count_nonzero(valid) < 10:
            scores.append(0.0)
            continue
        vals = white_blur[ys[valid], xs[valid]]
        scores.append(float(np.mean(vals)))
    # Uu tien bo cuc khop deu tat ca 12 vach (nhat la 4 bien ngoai) + bao phu mat san
    outer = float(np.mean([scores[0], scores[1], scores[6], scores[7]]))
    height_bonus = float(np.clip(((bl[1] - tl[1]) / h_img) * 0.12, 0.0, 0.12))
    if surface_mask is not None:
        # Khong de lot phan lon vach trang cua mat san o phia ngoai tu giac
        q_mask = np.zeros((h_img, w_img), dtype=np.uint8)
        cv2.fillPoly(q_mask, [quad_px.astype(np.int32)], 255)
        inside_surf = float(np.count_nonzero(cv2.bitwise_and(q_mask, surface_mask)))
        total_surf = max(1.0, float(np.count_nonzero(surface_mask)))
        cover = np.clip(inside_surf / total_surf, 0.0, 1.0)
    else:
        cover = 1.0
    return float((0.55 * np.mean(scores) + 0.35 * outer + height_bonus) * (0.7 + 0.3 * cover))


def detect_court_corners(image_bgr: np.ndarray) -> tuple[np.ndarray, float, str]:
    """Tu dong tim 4 goc ngoai san doi [TL, TR, BR, BL] tu anh nen trung vi."""
    h, w = image_bgr.shape[:2]
    surface_mask, court_type = _segment_court_surface(image_bgr)
    white_map = _extract_white_line_map(image_bgr, surface_mask)

    raw = cv2.HoughLinesP(white_map, 1, np.pi / 180.0, threshold=55, minLineLength=60, maxLineGap=25)
    if raw is None:
        raise RuntimeError("Khong tim duoc duong thang nao bang HoughLinesP.")
    lines = raw.reshape(-1, 4)

    horiz_segs: list[tuple[float, float, float, float, float]] = []
    left_segs: list[tuple[float, float, float, float, float]] = []
    right_segs: list[tuple[float, float, float, float, float]] = []

    for x1, y1, x2, y2 in lines:
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 55:
            continue
        angle = abs(np.degrees(np.arctan2(dy, dx)))
        if angle < 8.0 or angle > 172.0:
            horiz_segs.append((float(x1), float(y1), float(x2), float(y2), length))
        elif 42.0 < angle < 88.0:
            # Giu quy uoc huong tu tren xuong duoi
            if y2 < y1:
                x1, y1, x2, y2 = x2, y2, x1, y1
            dx_d = float(x2 - x1)
            mid_x = 0.5 * (x1 + x2)
            if dx_d < -10 and mid_x < w * 0.52:
                left_segs.append((float(x1), float(y1), float(x2), float(y2), length))
            elif dx_d > 10 and mid_x > w * 0.48:
                right_segs.append((float(x1), float(y1), float(x2), float(y2), length))

    h_clusters = _cluster_lines(horiz_segs, is_horizontal=True, ref_coord=w * 0.5, merge_dist=7.0)
    l_clusters = _cluster_lines(left_segs, is_horizontal=False, ref_coord=h * 0.65, merge_dist=10.0)
    r_clusters = _cluster_lines(right_segs, is_horizontal=False, ref_coord=h * 0.65, merge_dist=10.0)

    def _y_at_mid(c):
        return -(c[0] * w * 0.5 + c[2]) / c[1]

    def _x_at_ref(c):
        return -(c[1] * h * 0.65 + c[2]) / c[0]

    # Lay cac duong ngang o nua tren (bien xa) va nua duoi (bien gan) theo vi tri + chieu dai
    cand_top = sorted([c for c in h_clusters if h * 0.14 <= _y_at_mid(c) <= h * 0.56], key=_y_at_mid)[:10]
    cand_bot = sorted([c for c in h_clusters if h * 0.72 <= _y_at_mid(c) <= h * 0.99], key=_y_at_mid, reverse=True)[:6]

    l_by_x = sorted(l_clusters, key=_x_at_ref)
    r_by_x = sorted(r_clusters, key=_x_at_ref, reverse=True)
    cand_left = l_by_x[:6]
    cand_right = r_by_x[:6]

    white_blur = cv2.GaussianBlur(white_map.astype(np.float32) / 255.0, (9, 9), 2.2)

    best_score = -1.0
    best_quad: np.ndarray | None = None
    for lt in cand_top:
        for lb in cand_bot:
            for ll in cand_left:
                for lr in cand_right:
                    tl = _intersect_lines(lt[:3], ll[:3])
                    tr = _intersect_lines(lt[:3], lr[:3])
                    br = _intersect_lines(lb[:3], lr[:3])
                    bl = _intersect_lines(lb[:3], ll[:3])
                    if tl is None or tr is None or br is None or bl is None:
                        continue
                    quad = np.stack([tl, tr, br, bl], axis=0)
                    sc = _score_candidate_quad(quad, white_blur, h, w, surface_mask=surface_mask)
                    if sc > best_score:
                        best_score = sc
                        best_quad = quad

    if best_quad is None or best_score <= 0.0:
        raise RuntimeError("Khong tim duoc tu giac 4 goc san hop le.")
    # Kiem tra xem TL-TR co vo tinh bat nham vach giao cau doi xa thay vi bien cuoi san xa khong
    for lt in cand_top:
        tl_alt = _intersect_lines(lt[:3], (best_quad[3, 1] - best_quad[0, 1], best_quad[0, 0] - best_quad[3, 0], best_quad[3, 0] * best_quad[0, 1] - best_quad[0, 0] * best_quad[3, 1]))
        tr_alt = _intersect_lines(lt[:3], (best_quad[2, 1] - best_quad[1, 1], best_quad[1, 0] - best_quad[2, 0], best_quad[2, 0] * best_quad[1, 1] - best_quad[1, 0] * best_quad[2, 1]))
        if tl_alt is None or tr_alt is None:
            continue
        dy_top = float(0.5 * ((best_quad[0, 1] - tl_alt[1]) + (best_quad[1, 1] - tr_alt[1])))
        if 6.0 <= dy_top <= 20.0:
            alt_quad = np.stack([tl_alt, tr_alt, best_quad[2], best_quad[3]], axis=0).astype(np.float32)
            alt_sc = _score_candidate_quad(alt_quad, white_blur, h, w, surface_mask=surface_mask)
            if alt_sc > best_score:
                best_score = alt_sc
                best_quad = alt_quad
    return best_quad, best_score, court_type


def _find_line_centroid_1d(profile: np.ndarray, offset: int, thresh_min: float = 35.0, frac: float = 0.72) -> float | None:
    pmax = float(profile.max()) if profile.size else 0.0
    if pmax <= thresh_min:
        return None
    mask = profile >= pmax * frac
    coords = np.arange(offset, offset + len(profile))[mask]
    return float(np.average(coords, weights=profile[mask]))


def evaluate_bwf_checkpoints(image_bgr: np.ndarray, h_inv: np.ndarray, h_mat: np.ndarray) -> dict:
    """Do sai so tai chieu tren 10 giao diem chuan BWF voi cua so thich ung phoi canh
    va xu ly rieng giao diem chu T (far_short_center, near_short_center).
    """
    h, w = image_bgr.shape[:2]
    surface_mask, _ = _segment_court_surface(image_bgr)
    white_map = _extract_white_line_map(image_bgr, surface_mask)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    per_point = {}
    err_px_list: list[float] = []
    err_cm_list: list[float] = []

    for name, (mx, my) in CHECKPOINTS_BWF_M.items():
        pred = project_points(h_inv, np.array([[mx, my]], dtype=np.float32))[0]
        px, py = int(round(pred[0])), int(round(pred[1]))

        # Ban kinh tim kiem thich ung phoi canh de khong nham sang vach bien ke ben
        if "far_doubles" in name:
            ref_y = project_points(h_inv, np.array([[mx, 0.0]], dtype=np.float32))[0][1]
            sr_y = max(4, min(9, int(round(0.42 * abs(pred[1] - ref_y)))))
        elif "near_doubles" in name:
            ref_y = project_points(h_inv, np.array([[mx, COURT_L]], dtype=np.float32))[0][1]
            sr_y = max(5, min(11, int(round(0.42 * abs(pred[1] - ref_y)))))
        else:
            sr_y = 11

        ref_x_m = 0.0 if mx < COURT_W * 0.5 else COURT_W
        ref_x = project_points(h_inv, np.array([[ref_x_m, my]], dtype=np.float32))[0][0]
        sr_x = max(5, min(11, int(round(0.42 * abs(pred[0] - ref_x))))) if "center" not in name else 10

        x0, x1 = max(0, px - sr_x), min(w, px + sr_x + 1)
        y0, y1 = max(0, py - sr_y), min(h, py + sr_y + 1)
        if x1 <= x0 + 4 or y1 <= y0 + 4:
            continue

        patch_w = white_map[y0:y1, x0:x1].astype(np.float32)
        patch_g = gray[y0:y1, x0:x1].astype(np.float32)

        # Giao diem chu T: vach giua chi ton tai o 1 phia cua vach giao cau ngan
        row_profile = np.mean(patch_w, axis=1)
        obs_y = _find_line_centroid_1d(row_profile, y0, thresh_min=38.0, frac=0.72)

        if name == "far_short_center":
            y_cut = min(y1, max(y0 + 3, py + 2))
            col_profile = np.mean(white_map[y0:y_cut, x0:x1].astype(np.float32), axis=0)
        elif name == "near_short_center":
            y_start = max(y0, min(y1 - 3, py - 2))
            col_profile = np.mean(white_map[y_start:y1, x0:x1].astype(np.float32), axis=0)
        else:
            col_profile = np.mean(patch_w, axis=0)
        obs_x = _find_line_centroid_1d(col_profile, x0, thresh_min=38.0, frac=0.72)

        if obs_x is None or obs_y is None:
            _, _, _, max_loc = cv2.minMaxLoc(patch_g)
            obs_x = float(x0 + max_loc[0]) if obs_x is None else obs_x
            obs_y = float(y0 + max_loc[1]) if obs_y is None else obs_y

        err_px = float(np.hypot(obs_x - pred[0], obs_y - pred[1]))
        obs_m = project_points(h_mat, np.array([[obs_x, obs_y]], dtype=np.float32))[0]
        err_cm = float(np.hypot(obs_m[0] - mx, obs_m[1] - my) * 100.0)

        err_px_list.append(err_px)
        err_cm_list.append(err_cm)
        per_point[name] = {
            "expected_m": [round(mx, 3), round(my, 3)],
            "projected_px": [round(float(pred[0]), 2), round(float(pred[1]), 2)],
            "detected_px": [round(obs_x, 2), round(obs_y, 2)],
            "error_px": round(err_px, 2),
            "error_cm": round(err_cm, 2),
        }

    return {
        "num_points": len(err_px_list),
        "mean_error_px": round(float(np.mean(err_px_list)), 2) if err_px_list else None,
        "max_error_px": round(float(np.max(err_px_list)), 2) if err_px_list else None,
        "mean_error_cm": round(float(np.mean(err_cm_list)), 2) if err_cm_list else None,
        "max_error_cm": round(float(np.max(err_cm_list)), 2) if err_cm_list else None,
        "points": per_point,
    }


def select_corners_interactive(image_bgr: np.ndarray, initial_corners: np.ndarray | None = None) -> np.ndarray:
    """Che do click tay 4 goc [TL, TR, BR, BL] kem kinh lup phong dai 4x.

    Neu co `initial_corners`, click gan 1 goc (<= 45 px) se dich goc do; nhan `r` de chon lai tu dau.
    """
    names = ["TL (xa-trai)", "TR (xa-phai)", "BR (gan-phai)", "BL (gan-trai)"]
    clicked: list[list[float]] = (
        [[float(x), float(y)] for x, y in np.asarray(initial_corners, dtype=np.float32).reshape(4, 2)]
        if initial_corners is not None
        else []
    )
    mouse_pos = [image_bgr.shape[1] // 2, image_bgr.shape[0] // 2]
    win = "Chon 4 goc san [TL, TR, BR, BL] | r: xoa | q/ESC: thoat | ENTER: luu"

    def on_mouse(event, x, y, _flags, _param):
        mouse_pos[0], mouse_pos[1] = x, y
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(clicked) < 4:
                clicked.append([float(x), float(y)])
            else:
                dists = [float(np.hypot(cx - x, cy - y)) for cx, cy in clicked]
                best_i = int(np.argmin(dists))
                if dists[best_i] <= 60.0:
                    clicked[best_i] = [float(x), float(y)]

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = image_bgr.copy()
        for i, (cx, cy) in enumerate(clicked):
            cv2.circle(vis, (int(cx), int(cy)), 6, (0, 255, 255), -1)
            cv2.putText(vis, names[i].split()[0], (int(cx) + 8, int(cy) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        if len(clicked) >= 2:
            pts = np.array(clicked, dtype=np.int32)
            cv2.polylines(vis, [pts], len(clicked) == 4, (0, 255, 0), 2, cv2.LINE_AA)

        prompt = f"Click: {names[len(clicked)]}" if len(clicked) < 4 else "Du 4 goc! Nhan ENTER de xac nhan."
        cv2.rectangle(vis, (10, 10), (540, 46), (20, 20, 20), -1)
        cv2.putText(vis, prompt, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # Kinh lup 4x o goc tren phai
        mx, my = mouse_pos
        r = 25
        h, w = vis.shape[:2]
        x0, x1 = max(0, mx - r), min(w, mx + r)
        y0, y1 = max(0, my - r), min(h, my + r)
        crop = image_bgr[y0:y1, x0:x1]
        if crop.size > 0:
            loupe = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_NEAREST)
            cv2.drawMarker(loupe, (100, 100), (0, 0, 255), cv2.MARKER_CROSS, 24, 1)
            vis[10:210, w - 210:w - 10] = loupe
            cv2.rectangle(vis, (w - 210, 10), (w - 10, 210), (255, 255, 255), 2)

        cv2.imshow(win, vis)
        key = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            cv2.destroyAllWindows()
            raise KeyboardInterrupt("Nguoi dung dong cua so chon 4 goc.")
        if key in (13, 10) and len(clicked) == 4:
            break
        if key == ord("r"):
            clicked.clear()
        if key in (ord("q"), 27):
            cv2.destroyAllWindows()
            raise KeyboardInterrupt("Nguoi dung huy chon 4 goc.")

    cv2.destroyAllWindows()
    return np.array(clicked, dtype=np.float32)


def draw_court_overlay(
    image_bgr: np.ndarray,
    corners_px: np.ndarray,
    h_inv: np.ndarray,
    metrics: dict | None = None,
    title: str = "",
) -> np.ndarray:
    """Ve luoi san BWF, to mau nua san gan va dat nhan TL/TR/BR/BL gon gang ben ngoai vien."""
    vis = image_bgr.copy()

    # To mo nua san gan (Y: 6.70 -> 13.40) de thay ro vung theo doi
    near_poly_m = np.array([[0.0, HALF_L], [COURT_W, HALF_L], [COURT_W, COURT_L], [0.0, COURT_L]], dtype=np.float32)
    near_poly_px = project_points(h_inv, near_poly_m).astype(np.int32)
    overlay = vis.copy()
    cv2.fillPoly(overlay, [near_poly_px], (0, 210, 255))
    cv2.addWeighted(overlay, 0.14, vis, 0.86, 0.0, vis)

    # Ve 12 vach ke BWF
    for p1_m, p2_m in BWF_LINES_M:
        pts_px = project_points(h_inv, np.array([p1_m, p2_m], dtype=np.float32)).astype(np.int32)
        cv2.line(vis, tuple(pts_px[0]), tuple(pts_px[1]), (0, 255, 255), 2, cv2.LINE_AA)

    # Ve duong luoi giua san (Y = 6.70)
    net_px = project_points(h_inv, np.array([[0.0, HALF_L], [COURT_W, HALF_L]], dtype=np.float32)).astype(np.int32)
    cv2.line(vis, tuple(net_px[0]), tuple(net_px[1]), (255, 160, 0), 3, cv2.LINE_AA)

    # Nhan 4 goc dat o phia ngoai de khong che vach ke
    labels = ["TL (0, 0)", "TR (6.1, 0)", "BR (6.1, 13.4)", "BL (0, 13.4)"]
    offsets = [(-112, -16), (14, -16), (14, 14), (-128, 14)]
    h, w = vis.shape[:2]
    for pt, text, (ox, oy) in zip(corners_px, labels, offsets):
        cx, cy = int(round(pt[0])), int(round(pt[1]))
        cv2.circle(vis, (cx, cy), 6, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 7, (255, 255, 255), 1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        tx = int(np.clip(cx + ox, 8, w - tw - 14))
        ty = int(np.clip(cy + oy, th + 10, h - 12))
        cv2.rectangle(vis, (tx - 5, ty - th - 5), (tx + tw + 5, ty + 5), (20, 25, 35), -1)
        cv2.rectangle(vis, (tx - 5, ty - th - 5), (tx + tw + 5, ty + 5), (0, 255, 255), 1)
        cv2.putText(vis, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    # Ve 10 giao diem kiem tra
    if metrics and metrics.get("points"):
        for info in metrics["points"].values():
            px, py = info["projected_px"]
            dx, dy = info["detected_px"]
            cv2.circle(vis, (int(round(px)), int(round(py))), 4, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.circle(vis, (int(round(dx)), int(round(dy))), 4, (255, 0, 255), 1, cv2.LINE_AA)

    if title or metrics:
        bar_text = title
        if metrics and metrics.get("mean_error_px") is not None:
            bar_text += f" | Sai so TB (10 diem BWF): {metrics['mean_error_px']:.2f} px ({metrics['mean_error_cm']:.2f} cm)"
        cv2.rectangle(vis, (12, 12), (min(w - 12, 24 + len(bar_text) * 10), 48), (15, 20, 30), -1)
        cv2.putText(vis, bar_text, (22, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    return vis


def check_homography_stability(corners_px: np.ndarray, h_mat: np.ndarray) -> dict:
    """Danh gia do nhay cua ma tran Homography khi 4 goc lech +-1 px tren luoi 5x5 nua san gan."""
    base_corners = np.asarray(corners_px, dtype=np.float32).reshape(4, 2)
    xs = np.linspace(SINGLES_INSET, COURT_W - SINGLES_INSET, 5)
    ys = np.linspace(HALF_L, COURT_L, 5)
    gx, gy = np.meshgrid(xs, ys)
    grid_m = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)

    try:
        h_inv_base = np.linalg.inv(h_mat)
    except np.linalg.LinAlgError:
        return {"mean_near_drift_cm_per_px": None, "max_near_drift_cm_per_px": None}

    grid_px = project_points(h_inv_base, grid_m)
    drifts = []
    for ci in range(4):
        for axis in (0, 1):
            for delta in (-1.0, 1.0):
                pert = base_corners.copy()
                pert[ci, axis] += delta
                h_p, _ = cv2.findHomography(pert, COURT_CORNERS_M, method=0)
                if h_p is None:
                    continue
                proj_m = project_points(h_p, grid_px)
                d_cm = np.hypot(proj_m[:, 0] - grid_m[:, 0], proj_m[:, 1] - grid_m[:, 1]) * 100.0
                drifts.append(d_cm)
    if not drifts:
        return {"mean_near_drift_cm_per_px": None, "max_near_drift_cm_per_px": None}
    arr = np.concatenate(drifts)
    return {
        "mean_near_drift_cm_per_px": round(float(np.mean(arr)), 2),
        "max_near_drift_cm_per_px": round(float(np.max(arr)), 2),
    }


def validate_homography(
    h_mat: np.ndarray,
    h_inv: np.ndarray,
    corners_px: np.ndarray,
    metrics: dict,
) -> dict:
    """Kiem tra do tin cay, do on dinh ma tran Homography va canh bao neu sai so vuot nguong."""
    warnings: list[str] = []
    det_val = float(np.linalg.det(h_mat[:2, :2]))
    cond_val = float(np.linalg.cond(h_mat))
    stability = check_homography_stability(corners_px, h_mat)

    pts = np.asarray(corners_px, dtype=np.float32).reshape(4, 2)
    is_convex = bool(cv2.isContourConvex(pts.astype(np.int32)))
    if not is_convex:
        warnings.append("Tu giac 4 goc san khong loi (co the chon sai thu tu TL/TR/BR/BL).")
    if abs(det_val) < 1e-8 or not np.isfinite(det_val):
        warnings.append(f"Ma tran Homography suy bien (det={det_val:.2e}).")
    if cond_val > 1e5 or not np.isfinite(cond_val):
        warnings.append(f"Chi so dieu kien cao (cond={cond_val:.2e} > 1e5), phep chieu co the nhay cam.")

    max_drift = stability.get("max_near_drift_cm_per_px")
    if max_drift is not None and max_drift > 6.0:
        warnings.append(f"Do nhay goc san cao ({max_drift:.2f} cm/px > 6 cm/px).")

    near_names = ("near_short_left", "near_short_center", "near_short_right", "near_doubles_left", "near_doubles_right")
    near_cm = [
        metrics["points"][n]["error_cm"]
        for n in near_names
        if metrics.get("points") and n in metrics["points"]
    ]
    near_mean_cm = round(float(np.mean(near_cm)), 2) if near_cm else None

    mean_cm = metrics.get("mean_error_cm")
    max_cm = metrics.get("max_error_cm")
    if mean_cm is not None and mean_cm > 12.0:
        warnings.append(f"Sai so TB toan san vuot nguong ({mean_cm:.2f} cm > 12 cm). Nen kiem tra/hieu chuan thu cong.")
    if near_mean_cm is not None and near_mean_cm > 10.0:
        warnings.append(f"Sai so TB nua san gan vuot nguong ({near_mean_cm:.2f} cm > 10 cm).")
    if max_cm is not None and max_cm > 25.0:
        warnings.append(f"Co diem BWF lech lon (max={max_cm:.2f} cm > 25 cm).")

    if not is_convex or abs(det_val) < 1e-8 or not np.isfinite(det_val):
        status = "FAIL"
    elif warnings:
        status = "WARNING"
    else:
        status = "PASS"

    return {
        "status": status,
        "is_convex": is_convex,
        "det_2x2": round(det_val, 8),
        "cond_number": round(cond_val, 2),
        "stability_drift_cm_per_px": stability,
        "near_mean_error_cm": near_mean_cm,
        "warnings": warnings,
    }


def _fit_bwf_line_ridge(
    white_map: np.ndarray,
    p1_px: np.ndarray,
    p2_px: np.ndarray,
    half_width: float = 9.0,
    n_samples: int = 80,
) -> tuple[float, float, float] | None:
    """Lay dinh vach trang theo phap tuyen quanh duong BWF du kien va fit Huber (a*x+b*y+c=0)."""
    h, w = white_map.shape[:2]
    vec = p2_px - p1_px
    length = float(np.hypot(vec[0], vec[1]))
    if length < 30.0:
        return None
    u = vec / length
    n_vec = np.array([-u[1], u[0]], dtype=np.float32)  # phap tuyen don vi

    hw = max(3, int(round(half_width)))
    offsets = np.arange(-hw, hw + 1, dtype=np.float32)
    pts_inlier: list[list[float]] = []

    for t in np.linspace(0.06, 0.94, n_samples):
        base = p1_px + u * (t * length)
        sample_xy = base[None, :] + offsets[:, None] * n_vec[None, :]
        xs = np.round(sample_xy[:, 0]).astype(int)
        ys = np.round(sample_xy[:, 1]).astype(int)
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if np.count_nonzero(valid) < 5:
            continue
        vals = white_map[ys[valid], xs[valid]].astype(np.float32)
        vmax = float(vals.max())
        if vmax < 90.0:
            continue
        keep = vals >= vmax * 0.72
        off_v = offsets[valid][keep]
        if off_v.size == 0 or off_v.size > max(6, int(hw * 0.9)):
            continue
        best_off = float(np.average(off_v, weights=vals[keep]))
        pt = base + n_vec * best_off
        pts_inlier.append([float(pt[0]), float(pt[1])])

    if len(pts_inlier) < max(12, int(n_samples * 0.35)):
        return None

    arr = np.array(pts_inlier, dtype=np.float32)
    vx, vy, x0, y0 = cv2.fitLine(arr, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    norm = float(np.hypot(vx, vy))
    if norm < 1e-6:
        return None
    vx, vy = float(vx / norm), float(vy / norm)
    # Phuong trinh duong thang a*x + b*y + c = 0 voi phap tuyen (-vy, vx)
    a, b = -vy, vx
    c = -(a * float(x0) + b * float(y0))
    return (a, b, c)


def refine_homography_with_checkpoints(
    image_bgr: np.ndarray,
    initial_corners_px: np.ndarray,
    max_iters: int = 3,
    search_r: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, int]:
    """Tinh chinh Homography 2 giai doan:
    1) Fit robust (Huber) cac duong ke BWF ngang/doc tu vach trang trong hanh lang thich ung.
    2) Tinh giao diem (len den 24+ giao diem BWF) -> RANSAC -> toi uu 4 goc (8 DOF) bang least_squares.

    Chi chap nhan ket qua neu giam sai so tai chieu px, ma tran on dinh va khop tot voi 12 vach BWF.
    """
    best_corners = np.asarray(initial_corners_px, dtype=np.float32).reshape(4, 2)
    best_h, best_h_inv = compute_homography(best_corners)
    best_metrics = evaluate_bwf_checkpoints(image_bgr, best_h_inv, best_h)
    best_err = best_metrics["mean_error_px"] if best_metrics["mean_error_px"] is not None else 1e9
    used_inliers = 4

    h_img, w_img = image_bgr.shape[:2]
    surface_mask, _ = _segment_court_surface(image_bgr)
    white_map = _extract_white_line_map(image_bgr, surface_mask)
    white_blur = cv2.GaussianBlur(white_map.astype(np.float32) / 255.0, (9, 9), 2.2)
    base_line_score = _score_candidate_quad(best_corners, white_blur, h_img, w_img, surface_mask=surface_mask)

    horiz_ys = [0.0, DOUBLE_BACK_INSET, HALF_L - SHORT_SERVICE_OFFSET, HALF_L + SHORT_SERVICE_OFFSET, COURT_L - DOUBLE_BACK_INSET, COURT_L]
    vert_xs = [0.0, SINGLES_INSET, COURT_W / 2.0, COURT_W - SINGLES_INSET, COURT_W]

    cur_h, cur_h_inv = best_h, best_h_inv
    for it in range(max_iters):
        h_lines: dict[float, tuple[float, float, float]] = {}
        v_lines: dict[float, tuple[float, float, float]] = {}

        # Hanh lang rong hon o vong dau neu sai so ban dau lon (vi du paris / hylo_blue)
        wide = 1.0 if (it == 0 and best_err > 4.2) else 0.72
        for y_m in horiz_ys:
            if y_m == 0.0:
                hw = 5.5 if it > 0 else (12.0 if best_err > 4.5 else 6.0)
            elif y_m == DOUBLE_BACK_INSET:
                hw = 4.5
            else:
                hw = 11.0 * wide
            p1 = project_points(cur_h_inv, np.array([[0.0, y_m]], dtype=np.float32))[0]
            p2 = project_points(cur_h_inv, np.array([[COURT_W, y_m]], dtype=np.float32))[0]
            fit = _fit_bwf_line_ridge(white_map, p1, p2, half_width=hw, n_samples=80)
            if fit is not None:
                h_lines[y_m] = fit

        for x_m in vert_xs:
            hw = 10.0 * wide
            if abs(x_m - COURT_W / 2.0) < 0.01:
                # Vach giua co 2 doan rieng (xa va gan) tranh vung luoi
                fit_f = _fit_bwf_line_ridge(
                    white_map,
                    project_points(cur_h_inv, np.array([[x_m, 0.0]], dtype=np.float32))[0],
                    project_points(cur_h_inv, np.array([[x_m, HALF_L - SHORT_SERVICE_OFFSET]], dtype=np.float32))[0],
                    half_width=hw, n_samples=45,
                )
                fit_n = _fit_bwf_line_ridge(
                    white_map,
                    project_points(cur_h_inv, np.array([[x_m, HALF_L + SHORT_SERVICE_OFFSET]], dtype=np.float32))[0],
                    project_points(cur_h_inv, np.array([[x_m, COURT_L]], dtype=np.float32))[0],
                    half_width=hw, n_samples=55,
                )
                fit = fit_n or fit_f
            else:
                p1 = project_points(cur_h_inv, np.array([[x_m, 0.0]], dtype=np.float32))[0]
                p2 = project_points(cur_h_inv, np.array([[x_m, COURT_L]], dtype=np.float32))[0]
                fit = _fit_bwf_line_ridge(white_map, p1, p2, half_width=hw, n_samples=90)
            if fit is not None:
                v_lines[x_m] = fit

        pts_px: list[list[float]] = []
        pts_m: list[list[float]] = []
        for y_m, hl in h_lines.items():
            for x_m, vl in v_lines.items():
                # Bo qua giao diem khong ton tai tren san BWF
                if abs(x_m - COURT_W / 2.0) < 0.01 and y_m in (0.0, DOUBLE_BACK_INSET, COURT_L - DOUBLE_BACK_INSET):
                    continue
                inter = _intersect_lines(hl, vl)
                if inter is None:
                    continue
                pred = project_points(cur_h_inv, np.array([[x_m, y_m]], dtype=np.float32))[0]
                max_shift = 15.0 if (it == 0 and best_err > 4.5) else 9.0
                if float(np.hypot(inter[0] - pred[0], inter[1] - pred[1])) <= max_shift:
                    pts_px.append([float(inter[0]), float(inter[1])])
                    pts_m.append([float(x_m), float(y_m)])

        if len(pts_px) < 8:
            break

        src = np.array(pts_px, dtype=np.float32)
        dst = np.array(pts_m, dtype=np.float32)
        cand_h, inlier_mask = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=0.10)
        if cand_h is None or inlier_mask is None:
            break
        inliers = inlier_mask.ravel().astype(bool)
        n_inliers = int(inliers.sum())
        if n_inliers < 8:
            break

        try:
            cand_h_inv = np.linalg.inv(cand_h)
        except np.linalg.LinAlgError:
            break

        # Toi uu phi tuyen 4 goc (8 DOF) de giam sai so pixel tren toan bo inlier intersections
        src_in = src[inliers]
        dst_in = dst[inliers]
        c0 = project_points(cand_h_inv, COURT_CORNERS_M).ravel().astype(np.float64)

        def _resid(c_vec: np.ndarray) -> np.ndarray:
            c_mat = c_vec.reshape(4, 2).astype(np.float32)
            hh, _ = cv2.findHomography(COURT_CORNERS_M, c_mat, method=0)
            if hh is None:
                return np.full(len(dst_in) * 2, 1e3)
            pr = project_points(hh, dst_in)
            return (pr - src_in).ravel()

        opt = least_squares(_resid, c0, loss="soft_l1", f_scale=1.5, max_nfev=80)
        cand_corners = opt.x.reshape(4, 2).astype(np.float32)
        cand_h, cand_h_inv = compute_homography(cand_corners)

        if not bool(cv2.isContourConvex(cand_corners.astype(np.int32))):
            break
        cond_val = float(np.linalg.cond(cand_h))
        if not np.isfinite(cond_val) or cond_val > 1e5:
            break
        cand_line_score = _score_candidate_quad(cand_corners, white_blur, h_img, w_img, surface_mask=surface_mask)
        if cand_line_score < base_line_score - 0.02:
            break

        cand_metrics = evaluate_bwf_checkpoints(image_bgr, cand_h_inv, cand_h)
        cand_err = cand_metrics["mean_error_px"]
        if cand_err is not None and cand_err < best_err - 0.02:
            best_h = cand_h
            best_h_inv = cand_h_inv
            best_corners = cand_corners
            best_metrics = cand_metrics
            best_err = cand_err
            base_line_score = max(base_line_score, cand_line_score)
            used_inliers = n_inliers
            cur_h, cur_h_inv = cand_h, cand_h_inv
        else:
            break

    return best_corners, best_h, best_h_inv, best_metrics, used_inliers


def detect_camera_shift(
    frame_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    cfg: dict,
    line_ratio_thresh: float = 0.42,
    border_corr_thresh: float = 0.50,
) -> tuple[bool, float]:
    """Phat hien camera thay doi goc quay / zoom / lia may bang do khop vach ke BWF va dai nen tinh.

    Tra ve: (is_shifted, alignment_score in [0, 1])
    """
    h, w = frame_bgr.shape[:2]
    h_inv = np.asarray(cfg["H_inv"], dtype=np.float64)
    surface_mask, _ = _segment_court_surface(bg_bgr)
    white_cur = _extract_white_line_map(frame_bgr, surface_mask)
    white_ref = _extract_white_line_map(bg_bgr, surface_mask)
    wb_cur = cv2.GaussianBlur(white_cur.astype(np.float32) / 255.0, (5, 5), 1.2)
    wb_ref = cv2.GaussianBlur(white_ref.astype(np.float32) / 255.0, (5, 5), 1.2)

    cur_scores = []
    ref_scores = []
    for p1_m, p2_m in BWF_LINES_M:
        ts = np.linspace(0.08, 0.92, 18)
        pts_m = np.stack([p1_m[0] + (p2_m[0] - p1_m[0]) * ts, p1_m[1] + (p2_m[1] - p1_m[1]) * ts], axis=1)
        pts_px = project_points(h_inv, pts_m)
        xs = np.round(pts_px[:, 0]).astype(int)
        ys = np.round(pts_px[:, 1]).astype(int)
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if np.count_nonzero(valid) >= 6:
            cur_scores.append(float(np.mean(wb_cur[ys[valid], xs[valid]])))
            ref_scores.append(float(np.mean(wb_ref[ys[valid], xs[valid]])))

    line_ratio = (float(np.mean(cur_scores)) / max(1e-4, float(np.mean(ref_scores)))) if ref_scores else 1.0

    # Kiem tra tuong quan vung bien ngoai san (it bi VDV che)
    strip_h = max(20, int(h * 0.16))
    fg = cv2.cvtColor(frame_bgr[strip_h:strip_h * 2, :], cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    bg = cv2.cvtColor(bg_bgr[strip_h:strip_h * 2, :], cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    if float(np.std(fg)) > 1e-3 and float(np.std(bg)) > 1e-3:
        corr = float(np.corrcoef(fg, bg)[0, 1])
    else:
        corr = 1.0

    score = float(np.clip(0.6 * min(1.0, line_ratio) + 0.4 * max(0.0, corr), 0.0, 1.0))
    shifted = (line_ratio < line_ratio_thresh) or (corr < border_corr_thresh and line_ratio < 0.72)
    return bool(shifted), round(score, 3)


def save_court_config(
    out_path: Path,
    video_path: Path,
    corners_px: np.ndarray,
    h_mat: np.ndarray,
    h_inv: np.ndarray,
    metrics: dict,
    court_type: str,
    score: float | None,
    method: str,
    validation: dict | None = None,
    num_inliers: int = 4,
) -> None:
    """Luu cau hinh hieu chuan san ra JSON (dung ten file portable, khong ghi cung o dia ca nhan)."""
    payload = {
        "video_name": Path(video_path).name,
        "court_type": court_type,
        "method": method,
        "num_homography_points": int(num_inliers),
        "line_match_score": round(float(score), 4) if score is not None else None,
        "court_dims_m": {"width": COURT_W, "length": COURT_L, "near_y_min": HALF_L, "near_y_max": COURT_L},
        "corners_px": [[round(float(x), 2), round(float(y), 2)] for x, y in corners_px],
        "H": [[float(v) for v in row] for row in h_mat],
        "H_inv": [[float(v) for v in row] for row in h_inv],
        "bwf_checkpoint_eval": metrics,
        "validation": validation or {},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_court_config(cfg_path: Path) -> dict:
    """Doc cau hinh JSON hieu chuan san."""
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    data["corners_px"] = np.array(data["corners_px"], dtype=np.float32)
    data["H"] = np.array(data["H"], dtype=np.float64)
    data["H_inv"] = np.array(data["H_inv"], dtype=np.float64)
    return data


def get_near_court_polygon_px(h_inv: np.ndarray, margin_x: float = 0.45, margin_y: float = 0.55) -> np.ndarray:
    """Tra ve da giac nua san gan (px) co noi bien nhe de khong cat mat ban chan."""
    poly_m = np.array(
        [
            [-margin_x, HALF_L - 0.15],
            [COURT_W + margin_x, HALF_L - 0.15],
            [COURT_W + margin_x, COURT_L + margin_y],
            [-margin_x, COURT_L + margin_y],
        ],
        dtype=np.float32,
    )
    return project_points(h_inv, poly_m)


def _parse_corners_arg(text: str) -> np.ndarray:
    vals = [float(v.strip()) for v in text.split(",")]
    if len(vals) != 8:
        raise ValueError("--corners can dung 8 so: tlx,tly,trx,try,brx,bry,blx,bly")
    return np.array(vals, dtype=np.float32).reshape(4, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hieu chuan 4 goc san cau long va Homography BWF.")
    parser.add_argument("--video", type=Path, required=True, help="Duong dan video (.mp4).")
    parser.add_argument("--out-json", type=Path, required=True, help="File JSON luu cau hinh.")
    parser.add_argument("--out-overlay", type=Path, default=None, help="Anh kiem tra overlay.")
    parser.add_argument("--out-bg", type=Path, default=None, help="Anh nen trung vi (tuy chon).")
    parser.add_argument("--bg-image", type=Path, default=None, help="Dung anh nen co san thay vi tinh lai.")
    parser.add_argument("--n-samples", type=int, default=35, help="So frame mau de tinh nen trung vi.")
    parser.add_argument("--max-sec", type=float, default=180.0, help="Thoi luong toi da lay mau nen (giay).")
    parser.add_argument("--interactive", action="store_true", help="Click tay 4 goc san.")
    parser.add_argument("--corners", type=str, default=None, help="Toa do 4 goc thu cong: tlx,tly,trx,try,brx,bry,blx,bly")
    parser.add_argument("--no-refine", action="store_true", help="Tat buoc tinh chinh da diem bang 10 giao diem BWF.")
    parser.add_argument("--title", type=str, default="", help="Tieu de hien tren anh overlay.")
    args = parser.parse_args()

    if args.bg_image and args.bg_image.exists():
        bg = read_image(args.bg_image)
    else:
        bg = compute_median_background(args.video, n_samples=args.n_samples, max_duration_sec=args.max_sec)
        if args.out_bg:
            save_image(args.out_bg, bg)

    _, court_type = _segment_court_surface(bg)
    score: float | None = None
    if args.corners:
        corners = _parse_corners_arg(args.corners)
        method = "manual_args"
    elif args.interactive:
        corners = select_corners_interactive(bg)
        method = "interactive_gui"
    else:
        corners, score, court_type = detect_court_corners(bg)
        method = "auto_hough_bwf"

    if not args.no_refine:
        corners, h_mat, h_inv, metrics, num_inliers = refine_homography_with_checkpoints(bg, corners)
        if num_inliers > 4:
            method = f"{method}+multipoint"
    else:
        h_mat, h_inv = compute_homography(corners)
        metrics = evaluate_bwf_checkpoints(bg, h_inv, h_mat)
        num_inliers = 4

    validation = validate_homography(h_mat, h_inv, corners, metrics)
    save_court_config(
        args.out_json, args.video, corners, h_mat, h_inv, metrics, court_type, score, method,
        validation=validation, num_inliers=num_inliers,
    )

    if args.out_overlay:
        title = args.title or args.video.stem
        vis = draw_court_overlay(bg, corners, h_inv, metrics=metrics, title=title)
        save_image(args.out_overlay, vis)

    print(
        f"[OK] {args.video.name} | loai={court_type} | pp={method} (pts={num_inliers}) | "
        f"status={validation['status']} | sai so TB={metrics['mean_error_px']} px ({metrics['mean_error_cm']} cm) | "
        f"near={validation['near_mean_error_cm']} cm | max={metrics['max_error_cm']} cm -> {args.out_json}"
    )
    for w_msg in validation["warnings"]:
        print(f"  [CANH BAO] {w_msg}")


if __name__ == "__main__":
    main()
