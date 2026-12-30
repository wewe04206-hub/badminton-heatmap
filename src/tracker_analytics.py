"""Theo doi quy dao VDV san gan:
- Kalman Filter 2D co kiem tra van toc + gia toc + chong khoa chet (anti-lockout).
- Phan loai ro rang tung frame: ground_contact | interpolated | airborne | uncertain | lost.
- Noi suy che khuat ngan CO BAO VE: khong noi suy qua khoang dai, camera cut/shift hoac pha doi huong manh (>110 do).
- Phan hoach thoi gian CHINH XAC tren [0, target_duration_sec):
    * Video 600s -> dung 5 khoang 2 phut (0-2, 2-4, 4-6, 6-8, 8-10 phut), KHONG co khoang 10-12 phut.
    * active_time_sec + lost_time_sec == analyzed_span_sec (600.0s).
    * Chi cong ground_contact & interpolated vao heatmap mat san va bang 3x3;
      KHONG cong airborne, uncertain hay lost vao bat ky vung 3x3 nao.
"""

from __future__ import annotations

import numpy as np

from court_homography import COURT_L, COURT_W, HALF_L, SINGLES_INSET


class NearCourtKalman2D:
    """Kalman Filter 2D van toc khong doi: state = [x, y, vx, vy] tren mat san (met).

    An toan voi highlight/jump-cut:
        - Kiem tra ca buoc nhay innovation (van toc) va gia toc dot ngot.
        - KHONG cap nhat self.x/self.P/self.last_t khi tu choi 1 outlier don le.
        - Neu >= max_consecutive_rejects khung lien tiep bi tu choi (hoac dt > 1.2s),
          tu dong reset tai vi tri moi thay vi khoa chet quy dao.
    """

    def __init__(self, process_noise: float = 2.8, meas_noise: float = 0.08, max_consecutive_rejects: int = 3) -> None:
        self.q = float(process_noise)
        self.r = float(meas_noise)
        self.max_consecutive_rejects = int(max_consecutive_rejects)
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.last_t: float | None = None
        self.consecutive_rejects: int = 0
        self.updates_count: int = 0

    def reset(self, t: float, xm: float, ym: float) -> None:
        self.x = np.array([xm, ym, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.15, 0.15, 2.5, 2.5])
        self.last_t = float(t)
        self.consecutive_rejects = 0
        self.updates_count = 1

    def clear(self) -> None:
        self.x = None
        self.P = None
        self.last_t = None
        self.consecutive_rejects = 0
        self.updates_count = 0

    def _compute_predict(self, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        assert self.x is not None and self.P is not None and self.last_t is not None
        dt = float(max(0.01, t - self.last_t))
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dt2 = 0.5 * dt * dt
        G = np.array([[dt2, 0.0], [0.0, dt2], [dt, 0.0], [0.0, dt]], dtype=np.float64)
        Q = (G @ G.T) * (self.q ** 2)
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q
        return x_pred, P_pred, dt

    def gate_and_update(
        self,
        t: float,
        xm: float,
        ym: float,
        max_speed_mps: float = 8.5,
        base_gate_m: float = 1.6,
        max_accel_mps2: float = 42.0,
    ) -> tuple[bool, float, float, float, float]:
        """Kiem tra ngoai lai (van toc + gia toc) va cap nhat bo loc Kalman.

        Tra ve: (accepted, smooth_x, smooth_y, innovation_dist_m, implied_accel_mps2)
        """
        if self.x is None or self.P is None or self.last_t is None:
            self.reset(t, xm, ym)
            return True, float(xm), float(ym), 0.0, 0.0

        dt = float(max(0.01, t - self.last_t))
        if dt > 1.2 or self.consecutive_rejects >= self.max_consecutive_rejects:
            self.reset(t, xm, ym)
            return True, float(xm), float(ym), 0.0, 0.0

        x_pred, P_pred, _ = self._compute_predict(t)
        pred_x, pred_y = float(x_pred[0]), float(x_pred[1])
        innov = float(np.hypot(xm - pred_x, ym - pred_y))
        gate = max(base_gate_m, max_speed_mps * dt + 0.55)

        implied_vx = (xm - float(self.x[0])) / dt
        implied_vy = (ym - float(self.x[1])) / dt
        implied_accel = float(np.hypot(implied_vx - float(self.x[2]), implied_vy - float(self.x[3])) / dt)

        accel_reject = (self.updates_count >= 2) and (0.05 <= dt <= 0.55) and (implied_accel > max_accel_mps2)
        if innov > gate or accel_reject:
            # KHONG ghi de self.x / self.P / self.last_t khi tu choi outlier don le
            self.consecutive_rejects += 1
            return False, pred_x, pred_y, innov, round(implied_accel, 2)

        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.eye(2, dtype=np.float64) * (self.r ** 2)
        z = np.array([xm, ym], dtype=np.float64)
        y = z - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ y
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ H) @ P_pred
        self.last_t = float(t)
        self.consecutive_rejects = 0
        self.updates_count += 1
        sx = float(np.clip(self.x[0], 0.0, COURT_W))
        sy = float(np.clip(self.x[1], HALF_L, COURT_L))
        return True, sx, sy, innov, round(implied_accel, 2)


def classify_uncertain_frames(timeline: list[dict], min_confidence: float = 0.35) -> int:
    """Chuyen cac frame du doan co do tin cay Soft-Argmax qua thap sang trang thai 'uncertain'."""
    count = 0
    for row in timeline:
        if row.get("status") != "predicted":
            continue
        conf_val = row.get("confidence", "")
        if conf_val == "":
            continue
        try:
            c = float(conf_val)
        except ValueError:
            continue
        if c < min_confidence:
            row["status"] = "predicted_uncertain"
            row["contact_state"] = "uncertain"
            count += 1
    return count


def detect_airborne_frames(
    timeline: list[dict],
    baseline_window: int = 9,
    foot_lift_px: float = 28.0,
    min_rel_lift: float = 0.14,
) -> tuple[int, int]:
    """Phat hien cum frame bat nhay (airborne) dua tren do nang dot ngot cua diem ban chan (foot_v)
    so voi nen cuc bo, KET HOP chuan hoa theo chieu cao VDV (`bbox_h`) de tranh nhan nham
    buoc chay thuong gan camera la bat nhay.

    Chi giu hinh vom ngan (<= 0.85 s) co tiep dat o ca 2 dau.
    Tra ve: (airborne_frames_count, airborne_events_count).
    Luu y: KHONG coi toa do airborne la toa do tiep xuc mat san (contact_state = 'airborne').
    """
    valid_idxs = [
        i for i, r in enumerate(timeline)
        if r.get("status") == "predicted" and r.get("foot_v", "") != ""
    ]
    if len(valid_idxs) < baseline_window:
        return 0, 0

    fvs = np.array([float(timeline[i]["foot_v"]) for i in valid_idxs], dtype=np.float64)
    bhs = np.array([float(timeline[i]["bbox_h"]) if timeline[i].get("bbox_h", "") != "" else 0.0 for i in valid_idxs], dtype=np.float64)
    ts = np.array([float(timeline[i]["time_sec"]) for i in valid_idxs], dtype=np.float64)
    half = baseline_window // 2
    lifted = np.zeros(len(valid_idxs), dtype=bool)
    for k in range(len(valid_idxs)):
        lo = max(0, k - half)
        hi = min(len(valid_idxs), k + half + 1)
        win = np.sort(fvs[lo:hi])
        base_v = float(np.median(win[len(win) // 3:]))
        bh_k = float(np.median(bhs[lo:hi])) if np.any(bhs[lo:hi] > 0) else 0.0
        req_lift = max(foot_lift_px, bh_k * min_rel_lift) if bh_k > 0 else foot_lift_px
        if base_v - fvs[k] >= req_lift:
            lifted[k] = True

    frames_count = 0
    events_count = 0
    k = 0
    while k < len(lifted):
        if not lifted[k]:
            k += 1
            continue
        j = k
        while j < len(lifted) and lifted[j]:
            j += 1
        dur = float(ts[j - 1] - ts[k]) if j > k else 0.0
        if 1 <= (j - k) <= 4 and dur <= 0.85 and k > 0 and j < len(lifted):
            i_prev = valid_idxs[k - 1]
            i_next = valid_idxs[j]
            t0 = float(timeline[i_prev]["time_sec"])
            t1 = float(timeline[i_next]["time_sec"])
            if 0.05 < (t1 - t0) <= 1.8:
                x0, y0 = float(timeline[i_prev]["x_m"]), float(timeline[i_prev]["y_m"])
                x1, y1 = float(timeline[i_next]["x_m"]), float(timeline[i_next]["y_m"])
                events_count += 1
                for m in range(k, j):
                    ri = timeline[valid_idxs[m]]
                    alpha = (float(ri["time_sec"]) - t0) / (t1 - t0)
                    ri["is_airborne"] = True
                    ri["status"] = "predicted_airborne"
                    ri["contact_state"] = "airborne"
                    # Luu vi tri chieu tren quy dao de ve duong di; BI LOAI khoi heatmap mat san
                    ri["x_m"] = round(x0 + alpha * (x1 - x0), 3)
                    ri["y_m"] = round(y0 + alpha * (y1 - y0), 3)
                    frames_count += 1
        k = j
    return frames_count, events_count


def _is_ground_contact(row: dict) -> bool:
    cs = row.get("contact_state", "")
    if cs:
        return cs == "ground_contact"
    return row.get("status") == "predicted"


def _row_contact_state(row: dict) -> str:
    cs = row.get("contact_state", "")
    if cs:
        return cs
    st = row.get("status", "")
    if st == "predicted":
        return "ground_contact"
    if st == "predicted_airborne":
        return "airborne"
    if st == "predicted_uncertain":
        return "uncertain"
    if st == "interpolated":
        return "interpolated"
    return "lost"


def interpolate_short_gaps(
    timeline: list[dict],
    max_gap_sec: float = 0.65,
    max_gap_dist_m: float = 3.0,
    min_turn_speed_mps: float = 1.2,
    max_turn_angle_deg: float = 110.0,
) -> tuple[int, int]:
    """Noi suy tuyen tinh chi cho khoang che khuat ngan (<= max_gap_sec) giua 2 diem ground_contact.

    TUYET DOI KHONG noi suy qua:
        - khoang mat dau dai (> max_gap_sec hoac > max_gap_dist_m)
        - lost_camera_cut / lost_camera_shift
        - pha doi huong dot ngot (goc giua vector van toc vao & ra > max_turn_angle_deg)

    Tra ve: (interpolated_count, skipped_sharp_turn_count)
    """
    n = len(timeline)
    interp_count = 0
    skipped_sharp_turn = 0
    cos_thresh = float(np.cos(np.radians(max_turn_angle_deg)))

    i = 0
    while i < n:
        if _is_ground_contact(timeline[i]) or timeline[i].get("status") in ("predicted_airborne", "predicted_uncertain"):
            i += 1
            continue
        j = i
        has_cam_break = False
        while j < n and not (_is_ground_contact(timeline[j]) or timeline[j].get("status") in ("predicted_airborne", "predicted_uncertain")):
            if timeline[j].get("status") in ("lost_camera_cut", "lost_camera_shift"):
                has_cam_break = True
            j += 1

        if (not has_cam_break) and i > 0 and j < n:
            left = timeline[i - 1]
            right = timeline[j]
            if _is_ground_contact(left) and _is_ground_contact(right):
                t0, t1 = float(left["time_sec"]), float(right["time_sec"])
                gap_sec = t1 - t0
                x0, y0 = float(left["x_m"]), float(left["y_m"])
                x1, y1 = float(right["x_m"]), float(right["y_m"])
                dist_m = float(np.hypot(x1 - x0, y1 - y0))

                if 0.0 < gap_sec <= max_gap_sec and dist_m <= max_gap_dist_m:
                    sharp_turn = False
                    if i >= 2 and j + 1 < n and _is_ground_contact(timeline[i - 2]) and _is_ground_contact(timeline[j + 1]):
                        l_prev = timeline[i - 2]
                        r_next = timeline[j + 1]
                        dt_in = max(0.01, t0 - float(l_prev["time_sec"]))
                        dt_out = max(0.01, float(r_next["time_sec"]) - t1)
                        v_in = np.array([(x0 - float(l_prev["x_m"])) / dt_in, (y0 - float(l_prev["y_m"])) / dt_in])
                        v_out = np.array([(float(r_next["x_m"]) - x1) / dt_out, (float(r_next["y_m"]) - y1) / dt_out])
                        sp_in = float(np.hypot(v_in[0], v_in[1]))
                        sp_out = float(np.hypot(v_out[0], v_out[1]))
                        if sp_in >= min_turn_speed_mps and sp_out >= min_turn_speed_mps:
                            cos_ang = float(np.dot(v_in, v_out) / (sp_in * sp_out))
                            if cos_ang < cos_thresh:
                                sharp_turn = True

                    if sharp_turn:
                        skipped_sharp_turn += 1
                    else:
                        for k in range(i, j):
                            row = timeline[k]
                            alpha = (float(row["time_sec"]) - t0) / gap_sec
                            row["status"] = "interpolated"
                            row["contact_state"] = "interpolated"
                            row["x_m"] = round(x0 + alpha * (x1 - x0), 3)
                            row["y_m"] = round(y0 + alpha * (y1 - y0), 3)
                            if left.get("foot_u", "") != "" and right.get("foot_u", "") != "":
                                row["foot_u"] = round(float(left["foot_u"]) + alpha * (float(right["foot_u"]) - float(left["foot_u"])), 2)
                                row["foot_v"] = round(float(left["foot_v"]) + alpha * (float(right["foot_v"]) - float(left["foot_v"])), 2)
                            interp_count += 1
        i = j
    return interp_count, skipped_sharp_turn


def _assign_zone_3x3(xm: float, ym: float) -> tuple[int, int]:
    """Chia 3x3 theo dung bien don BWF [0.46, 2.187, 3.913, 5.64] x [6.70, 8.933, 11.167, 13.40]."""
    s_w = COURT_W - 2.0 * SINGLES_INSET
    x_edges = (SINGLES_INSET, SINGLES_INSET + s_w / 3.0, COURT_W - SINGLES_INSET - s_w / 3.0, COURT_W - SINGLES_INSET)
    y_edges = (HALF_L, HALF_L + HALF_L / 3.0, HALF_L + 2.0 * HALF_L / 3.0, COURT_L)
    col = 0 if xm < x_edges[1] else (1 if xm < x_edges[2] else 2)
    row = 0 if ym < y_edges[1] else (1 if ym < y_edges[2] else 2)
    return row, col


def _accumulate_into_bins(
    t_start: float,
    t_end: float,
    bucket: str,
    bin_stats: list[dict],
    span_end: float,
    bin_size_sec: float = 120.0,
) -> None:
    """Phan bo chinh xac doan [t_start, t_end) vao cac khoang 2 phut (khong tran qua span_end)."""
    s = max(0.0, t_start)
    e = min(span_end, t_end)
    num_bins = len(bin_stats)
    while s < e - 1e-12:
        bi = min(num_bins - 1, int(s // bin_size_sec))
        bin_end = min(span_end, (bi + 1) * bin_size_sec)
        cut = min(e, bin_end)
        seg = max(0.0, cut - s)
        bin_stats[bi][bucket] += seg
        s = cut


def compute_timestamp_analytics(
    timeline: list[dict],
    target_duration_sec: float | None = None,
    default_dt_sec: float = 0.2,
    max_phys_speed_mps: float = 8.5,
    max_valid_dt_sec: float = 0.6,
) -> dict:
    """Tinh toan thong ke voi phan hoach thoi gian chinh xac tren [0, target_duration_sec).

    Dam bao toan hoc:
        1. active_time_sec + lost_time_sec == analyzed_span_sec
           trong do:
             active_time_sec = ground_contact_time_sec + interpolated_time_sec + airborne_time_sec
             lost_time_sec   = raw_lost_time_sec + uncertain_time_sec
        2. floor_heatmap_time_sec = ground_contact_time_sec + interpolated_time_sec
           va sum(zone_3x3[*].seconds) == floor_heatmap_time_sec
           (airborne, uncertain va lost TUYET DOI khong cong vao bat ky o 3x3 nao).
        3. Video 600s -> dung 5 khoang 2 phut (0-2, 2-4, 4-6, 6-8, 8-10 phut), khong co 10-12 phut.
    """
    formulas = {
        "analyzed_span_sec": "target_duration_sec (neu co) hoac max(t_last + default_dt_sec, 0)",
        "floor_heatmap_time_sec": "ground_contact_time_sec + interpolated_time_sec",
        "active_time_sec": "ground_contact_time_sec + interpolated_time_sec + airborne_time_sec",
        "lost_time_sec": "raw_lost_time_sec + uncertain_time_sec",
        "identity": "active_time_sec + lost_time_sec == analyzed_span_sec",
        "coverage_pct": "(active_time_sec / analyzed_span_sec) * 100",
        "floor_coverage_pct": "(floor_heatmap_time_sec / analyzed_span_sec) * 100",
        "zone_3x3_pct": "(zone_seconds / floor_heatmap_time_sec) * 100 (chi tinh ground_contact + interpolated)",
        "speed_filtered": "trung vi/trung binh truot 3 mau sau khi loai dinh > 8.5 m/s",
    }

    if not timeline:
        span_end = float(target_duration_sec) if target_duration_sec is not None else 0.0
        num_bins = max(1, int(np.ceil(span_end / 120.0 - 1e-9))) if span_end > 0 else 1
        return {
            "total_sampled_frames": 0,
            "valid_points": 0,
            "floor_contact_points": 0,
            "predicted_count": 0,
            "ground_contact_count": 0,
            "airborne_count": 0,
            "airborne_events_count": 0,
            "uncertain_count": 0,
            "interpolated_count": 0,
            "lost_count": 0,
            "valid_rate_pct": 0.0,
            "coverage_pct": 0.0,
            "floor_coverage_pct": 0.0,
            "analyzed_span_sec": round(span_end, 2),
            "active_time_sec": 0.0,
            "floor_heatmap_time_sec": 0.0,
            "ground_contact_time_sec": 0.0,
            "interpolated_time_sec": 0.0,
            "airborne_time_sec": 0.0,
            "uncertain_time_sec": 0.0,
            "raw_lost_time_sec": round(span_end, 2),
            "lost_time_sec": round(span_end, 2),
            "total_distance_m": 0.0,
            "mean_speed_mps": 0.0,
            "p95_speed_mps": 0.0,
            "max_speed_mps_filtered": 0.0,
            "mean_position_m": [0.0, 0.0],
            "zone_3x3": [],
            "top_zone": {"zone": "N/A", "count": 0, "pct": 0.0, "seconds": 0.0},
            "intervals_2min": [],
            "zone_counts_matrix": np.zeros((3, 3), dtype=int).tolist(),
            "zone_seconds_matrix": np.zeros((3, 3), dtype=float).tolist(),
            "formulas": formulas,
        }

    # Sap xep theo thoi gian thuc (khong mutate thu tu dau vao neu da sorted)
    rows_sorted = sorted(timeline, key=lambda r: float(r["time_sec"]))
    if target_duration_sec is not None:
        span_end = max(0.0, float(target_duration_sec))
    else:
        span_end = max(default_dt_sec, float(rows_sorted[-1]["time_sec"]) + default_dt_sec)

    num_bins = max(1, int(np.ceil(span_end / 120.0 - 1e-9)))
    bin_stats = [
        {
            "ground": 0.0,
            "interp": 0.0,
            "airborne": 0.0,
            "uncertain": 0.0,
            "lost": 0.0,
            "floor_pts": 0,
            "valid_pts": 0,
            "xs": [],
            "ys": [],
        }
        for _ in range(num_bins)
    ]

    # Gan khoang thoi gian [0, t_0) neu frame dau tien > 0
    first_t = float(rows_sorted[0]["time_sec"])
    if first_t > 0.0:
        _accumulate_into_bins(0.0, min(first_t, span_end), "lost", bin_stats, span_end)

    zone_counts = np.zeros((3, 3), dtype=np.int64)
    zone_seconds = np.zeros((3, 3), dtype=np.float64)

    ground_count = 0
    airborne_count = 0
    airborne_events = 0
    prev_was_airborne = False
    uncertain_count = 0
    interpolated_count = 0
    lost_count = 0

    ground_time = 0.0
    interp_time = 0.0
    airborne_time = 0.0
    uncertain_time = 0.0
    raw_lost_time = min(first_t, span_end) if first_t > 0.0 else 0.0

    xs_floor: list[float] = []
    ys_floor: list[float] = []
    total_dist = 0.0
    speeds: list[float] = []
    prev_valid: tuple[float, float, float] | None = None
    in_span_count = 0

    n = len(rows_sorted)
    for i, row in enumerate(rows_sorted):
        t = float(row["time_sec"])
        row["speed_mps"] = ""
        cs = _row_contact_state(row)
        row["contact_state"] = cs

        # Loai bo frame vuot ngoai [0, span_end) khoi thong ke thoi luong & khoang 2 phut
        if t >= span_end - 1e-9 or t < 0.0:
            row["dt_sec"] = 0.0
            continue

        in_span_count += 1
        t_next = min(span_end, float(rows_sorted[i + 1]["time_sec"])) if (i + 1 < n) else span_end
        seg_len = max(0.0, t_next - t)

        # Xu ly thieu frame (gap > max_valid_dt_sec): chi ghi nhan default_dt_sec cho mau, phan du la lost
        if cs in ("ground_contact", "interpolated", "airborne") and seg_len > max_valid_dt_sec:
            state_dt = min(default_dt_sec, seg_len)
            tail_lost = seg_len - state_dt
        else:
            state_dt = seg_len
            tail_lost = 0.0

        row["dt_sec"] = round(float(state_dt), 4)
        bi_start = min(num_bins - 1, int(t // 120.0))

        if cs == "ground_contact":
            ground_count += 1
            ground_time += state_dt
            raw_lost_time += tail_lost
            _accumulate_into_bins(t, t + state_dt, "ground", bin_stats, span_end)
            if tail_lost > 0:
                _accumulate_into_bins(t + state_dt, t_next, "lost", bin_stats, span_end)
            bin_stats[bi_start]["valid_pts"] += 1
            bin_stats[bi_start]["floor_pts"] += 1
            xm, ym = float(row["x_m"]), float(row["y_m"])
            bin_stats[bi_start]["xs"].append(xm)
            bin_stats[bi_start]["ys"].append(ym)
            xs_floor.append(xm)
            ys_floor.append(ym)
            rr, cc = _assign_zone_3x3(xm, ym)
            zone_counts[rr, cc] += 1
            zone_seconds[rr, cc] += state_dt
            prev_was_airborne = False

        elif cs == "interpolated":
            interpolated_count += 1
            interp_time += state_dt
            raw_lost_time += tail_lost
            _accumulate_into_bins(t, t + state_dt, "interp", bin_stats, span_end)
            if tail_lost > 0:
                _accumulate_into_bins(t + state_dt, t_next, "lost", bin_stats, span_end)
            bin_stats[bi_start]["valid_pts"] += 1
            bin_stats[bi_start]["floor_pts"] += 1
            xm, ym = float(row["x_m"]), float(row["y_m"])
            bin_stats[bi_start]["xs"].append(xm)
            bin_stats[bi_start]["ys"].append(ym)
            xs_floor.append(xm)
            ys_floor.append(ym)
            rr, cc = _assign_zone_3x3(xm, ym)
            zone_counts[rr, cc] += 1
            zone_seconds[rr, cc] += state_dt
            prev_was_airborne = False

        elif cs == "airborne":
            airborne_count += 1
            if not prev_was_airborne:
                airborne_events += 1
            prev_was_airborne = True
            airborne_time += state_dt
            raw_lost_time += tail_lost
            _accumulate_into_bins(t, t + state_dt, "airborne", bin_stats, span_end)
            if tail_lost > 0:
                _accumulate_into_bins(t + state_dt, t_next, "lost", bin_stats, span_end)
            bin_stats[bi_start]["valid_pts"] += 1
            # KHONG cong airborne vao zone_3x3 hay xs_floor/ys_floor (khong phai tiep xuc san)
            xm, ym = float(row["x_m"]), float(row["y_m"])

        elif cs == "uncertain":
            uncertain_count += 1
            uncertain_time += state_dt
            raw_lost_time += tail_lost
            _accumulate_into_bins(t, t + state_dt, "uncertain", bin_stats, span_end)
            if tail_lost > 0:
                _accumulate_into_bins(t + state_dt, t_next, "lost", bin_stats, span_end)
            prev_was_airborne = False
            prev_valid = None
            continue

        else:
            lost_count += 1
            raw_lost_time += seg_len
            _accumulate_into_bins(t, t_next, "lost", bin_stats, span_end)
            prev_was_airborne = False
            prev_valid = None
            continue

        # Tinh quang duong & toc do giua cac diem hop le lien tiep
        if prev_valid is not None:
            pt, px, py = prev_valid
            seg_dt = t - pt
            if 0.05 <= seg_dt <= 1.2:
                d = float(np.hypot(xm - px, ym - py))
                sp = d / seg_dt
                if sp <= max_phys_speed_mps:
                    total_dist += d
                    speeds.append(sp)
                    row["speed_mps"] = round(sp, 2)
        prev_valid = (t, xm, ym)

    floor_time = ground_time + interp_time
    active_time = floor_time + airborne_time
    lost_time = raw_lost_time + uncertain_time

    row_names = ["Trên (gần lưới)", "Giữa sân", "Cuối sân"]
    col_names = ["Trái", "Giữa", "Phải"]
    denom_floor = max(1e-9, floor_time)
    zone_table = []
    for r in range(3):
        for c in range(3):
            zone_table.append(
                {
                    "row": r,
                    "col": c,
                    "zone": f"{row_names[r]} - {col_names[c]}",
                    "count": int(zone_counts[r, c]),
                    "pct": round(float(zone_seconds[r, c] / denom_floor * 100.0), 2) if floor_time > 0 else 0.0,
                    "seconds": round(float(zone_seconds[r, c]), 2),
                }
            )
    top_zone = max(zone_table, key=lambda z: z["seconds"]) if zone_table else {"zone": "N/A", "count": 0, "pct": 0.0, "seconds": 0.0}

    if len(speeds) >= 3:
        sp_arr = np.array(speeds, dtype=np.float64)
        smooth_sp = np.convolve(sp_arr, np.ones(3) / 3.0, mode="valid")
        max_sp_filt = float(np.max(smooth_sp))
        p95_sp = float(np.percentile(sp_arr, 95))
        mean_sp = float(np.mean(sp_arr))
    elif speeds:
        sp_arr = np.array(speeds, dtype=np.float64)
        max_sp_filt = float(np.max(sp_arr))
        p95_sp = float(np.percentile(sp_arr, 95))
        mean_sp = float(np.mean(sp_arr))
    else:
        max_sp_filt = p95_sp = mean_sp = 0.0

    intervals_2min = []
    for bi, bs in enumerate(bin_stats):
        t0_s = bi * 120.0
        t1_s = min(span_end, (bi + 1) * 120.0)
        b_act = bs["ground"] + bs["interp"] + bs["airborne"]
        b_lost = bs["lost"] + bs["uncertain"]
        b_span = max(1e-9, b_act + b_lost)
        lbl = f"{int(t0_s // 60)}–{int(np.ceil(t1_s / 60.0))} phút"
        intervals_2min.append(
            {
                "label": lbl,
                "t_start_sec": round(t0_s, 1),
                "t_end_sec": round(t1_s, 1),
                "valid_points": bs["valid_pts"],
                "floor_contact_points": bs["floor_pts"],
                "ground_contact_time_sec": round(bs["ground"], 2),
                "interpolated_time_sec": round(bs["interp"], 2),
                "airborne_time_sec": round(bs["airborne"], 2),
                "uncertain_time_sec": round(bs["uncertain"], 2),
                "active_time_sec": round(b_act, 2),
                "lost_time_sec": round(b_lost, 2),
                "coverage_pct": round(b_act / b_span * 100.0, 1),
                "mean_pos_m": [round(float(np.mean(bs["xs"])), 2), round(float(np.mean(bs["ys"])), 2)] if bs["xs"] else [0.0, 0.0],
            }
        )

    valid_points = ground_count + interpolated_count + airborne_count
    floor_points = ground_count + interpolated_count

    return {
        "total_sampled_frames": in_span_count,
        "valid_points": valid_points,
        "floor_contact_points": floor_points,
        "predicted_count": ground_count + airborne_count,
        "ground_contact_count": ground_count,
        "airborne_count": airborne_count,
        "airborne_events_count": airborne_events,
        "uncertain_count": uncertain_count,
        "interpolated_count": interpolated_count,
        "lost_count": lost_count,
        "valid_rate_pct": round(valid_points / max(1, in_span_count) * 100.0, 2),
        "coverage_pct": round(active_time / max(1e-9, span_end) * 100.0, 2),
        "floor_coverage_pct": round(floor_time / max(1e-9, span_end) * 100.0, 2),
        "analyzed_span_sec": round(span_end, 2),
        "active_time_sec": round(active_time, 2),
        "floor_heatmap_time_sec": round(floor_time, 2),
        "ground_contact_time_sec": round(ground_time, 2),
        "interpolated_time_sec": round(interp_time, 2),
        "airborne_time_sec": round(airborne_time, 2),
        "uncertain_time_sec": round(uncertain_time, 2),
        "raw_lost_time_sec": round(raw_lost_time, 2),
        "lost_time_sec": round(lost_time, 2),
        "total_distance_m": round(total_dist, 2),
        "mean_speed_mps": round(mean_sp, 2),
        "p95_speed_mps": round(p95_sp, 2),
        "max_speed_mps_filtered": round(max_sp_filt, 2),
        "mean_position_m": [round(float(np.mean(xs_floor)), 3), round(float(np.mean(ys_floor)), 3)] if xs_floor else [0.0, 0.0],
        "zone_3x3": zone_table,
        "top_zone": top_zone,
        "intervals_2min": intervals_2min,
        "zone_counts_matrix": zone_counts.tolist(),
        "zone_seconds_matrix": np.round(zone_seconds, 2).tolist(),
        "formulas": formulas,
    }
