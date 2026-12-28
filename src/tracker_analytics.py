"""Theo doi quy dao VDV san gan bang bo loc Kalman 2D, loc toa do nhay bat thuong,
phat hien pha bat nhay (airborne), noi suy che khuat ngan va thong ke theo timestamp thuc te.

Phan loai trang thai tung mau (khong ep tao toa do khi mat dau lau):
    - predicted:          du doan truc tiep tu NearFootSEResNet
    - predicted_airborne: du doan hop le nhung phat hien VDV dang bat nhay (Z > 0)
    - interpolated:       noi suy tuyen tinh che khuat ngan (<= 0.6 s, khoang cach <= 3.0 m)
    - lost_camera_cut:    mat dau do chuyen camera / replay
    - lost_no_player:     khong tim thay VDV trong vung san gan
    - lost_multi_blob:    nhieu cum pixel lon trung lap
    - lost_out_of_court:  chieu ra ngoai nua san gan BWF
    - lost_outlier:       bi bo loc Kalman tu choi do buoc nhay phi vat ly
"""

from __future__ import annotations

import numpy as np

from court_homography import COURT_L, COURT_W, HALF_L, SINGLES_INSET


class NearCourtKalman2D:
    """Kalman Filter 2D van toc khong doi: state = [x, y, vx, vy] tren mat san (met).

    An toan voi highlight/jump-cut:
        - KHONG cap nhat self.x/self.last_t khi tu choi 1 outlier don le.
        - Neu >= 3 khung lien tiep bi tu choi (hoac qua 1.0 s khong co mau hop le),
          tu dong khoi tao lai (reset) tai vi tri moi thay vi khoa chet quy dao.
    """

    def __init__(self, process_noise: float = 2.8, meas_noise: float = 0.08, max_consecutive_rejects: int = 3) -> None:
        self.q = float(process_noise)
        self.r = float(meas_noise)
        self.max_consecutive_rejects = int(max_consecutive_rejects)
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.last_t: float | None = None
        self.consecutive_rejects: int = 0

    def reset(self, t: float, xm: float, ym: float) -> None:
        self.x = np.array([xm, ym, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.15, 0.15, 2.5, 2.5])
        self.last_t = float(t)
        self.consecutive_rejects = 0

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
    ) -> tuple[bool, float, float, float]:
        """Kiem tra ngoai lai va cap nhat bo loc Kalman.

        Tra ve: (accepted, smooth_x, smooth_y, innovation_dist_m)
        """
        if self.x is None or self.P is None or self.last_t is None:
            self.reset(t, xm, ym)
            return True, float(xm), float(ym), 0.0

        dt = float(max(0.01, t - self.last_t))
        if dt > 1.2 or self.consecutive_rejects >= self.max_consecutive_rejects:
            self.reset(t, xm, ym)
            return True, float(xm), float(ym), 0.0

        x_pred, P_pred, _ = self._compute_predict(t)
        pred_x, pred_y = float(x_pred[0]), float(x_pred[1])
        innov = float(np.hypot(xm - pred_x, ym - pred_y))
        gate = max(base_gate_m, max_speed_mps * dt + 0.55)
        if innov > gate:
            # KHONG ghi de self.x / self.P / self.last_t khi tu choi 1 outlier don le
            self.consecutive_rejects += 1
            return False, pred_x, pred_y, innov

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
        sx = float(np.clip(self.x[0], 0.0, COURT_W))
        sy = float(np.clip(self.x[1], HALF_L, COURT_L))
        return True, sx, sy, innov


def detect_airborne_frames(timeline: list[dict], baseline_window: int = 9, foot_lift_px: float = 18.0) -> int:
    """Phat hien ung vien frame bat nhay (airborne) dua tren do nang dot ngot cua diem ban chan (foot_v)
    so voi nen cuc bo, va chi danh dau khi co ca pha roi xuong lai (hinh vom ngan <= 0.8 s).
    """
    valid_idxs = [i for i, r in enumerate(timeline) if r["status"] == "predicted" and r["foot_v"] != ""]
    if len(valid_idxs) < baseline_window:
        return 0

    fvs = np.array([float(timeline[i]["foot_v"]) for i in valid_idxs], dtype=np.float64)
    ts = np.array([float(timeline[i]["time_sec"]) for i in valid_idxs], dtype=np.float64)
    half = baseline_window // 2
    lifted = np.zeros(len(valid_idxs), dtype=bool)
    for k in range(len(valid_idxs)):
        lo = max(0, k - half)
        hi = min(len(valid_idxs), k + half + 1)
        # Loai 20% thap nhat (tuc gia tri v nho nhat) de nen khong bi keo theo luc nhay
        win = np.sort(fvs[lo:hi])
        base_v = float(np.median(win[len(win) // 3:]))
        if base_v - fvs[k] >= foot_lift_px:
            lifted[k] = True

    # Chi giu cum lien tiep ngan (1..4 mau ~ 0.2..0.8 s) co diem tiep dat truoc va sau
    count = 0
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
            # Noi suy tuyen tinh toa do san giua diem giam nhay va dap dat cho x_m_corr, y_m_corr
            i_prev = valid_idxs[k - 1]
            i_next = valid_idxs[j]
            t0 = float(timeline[i_prev]["time_sec"])
            t1 = float(timeline[i_next]["time_sec"])
            if 0.05 < (t1 - t0) <= 1.8:
                x0, y0 = float(timeline[i_prev]["x_m"]), float(timeline[i_prev]["y_m"])
                x1, y1 = float(timeline[i_next]["x_m"]), float(timeline[i_next]["y_m"])
                for m in range(k, j):
                    ri = timeline[valid_idxs[m]]
                    alpha = (float(ri["time_sec"]) - t0) / (t1 - t0)
                    ri["is_airborne"] = True
                    ri["status"] = "predicted_airborne"
                    ri["x_m"] = round(x0 + alpha * (x1 - x0), 3)
                    ri["y_m"] = round(y0 + alpha * (y1 - y0), 3)
                    count += 1
        k = j
    return count


def interpolate_short_gaps(
    timeline: list[dict],
    max_gap_sec: float = 0.65,
    max_gap_dist_m: float = 3.0,
) -> int:
    """Noi suy tuyen tinh chi cho cac khoang che khuat ngan (<= 0.65 s).

    Khoang mat dau dai (> 0.65 s) TUYET DOI giu nguyen status 'lost_*' va khong bia toa do.
    """
    n = len(timeline)
    interp_count = 0
    i = 0
    while i < n:
        if timeline[i]["status"].startswith("predicted"):
            i += 1
            continue
        j = i
        while j < n and not timeline[j]["status"].startswith("predicted"):
            j += 1
        # Co diem hop le o ca 2 dau?
        if i > 0 and j < n:
            left = timeline[i - 1]
            right = timeline[j]
            t0, t1 = float(left["time_sec"]), float(right["time_sec"])
            gap_sec = t1 - t0
            x0, y0 = float(left["x_m"]), float(left["y_m"])
            x1, y1 = float(right["x_m"]), float(right["y_m"])
            dist_m = float(np.hypot(x1 - x0, y1 - y0))
            if 0.0 < gap_sec <= max_gap_sec and dist_m <= max_gap_dist_m:
                for k in range(i, j):
                    row = timeline[k]
                    alpha = (float(row["time_sec"]) - t0) / gap_sec
                    row["status"] = "interpolated"
                    row["x_m"] = round(x0 + alpha * (x1 - x0), 3)
                    row["y_m"] = round(y0 + alpha * (y1 - y0), 3)
                    if left["foot_u"] != "" and right["foot_u"] != "":
                        row["foot_u"] = round(float(left["foot_u"]) + alpha * (float(right["foot_u"]) - float(left["foot_u"])), 2)
                        row["foot_v"] = round(float(left["foot_v"]) + alpha * (float(right["foot_v"]) - float(left["foot_v"])), 2)
                    interp_count += 1
        i = j
    return interp_count


def _assign_zone_3x3(xm: float, ym: float) -> tuple[int, int]:
    """Chia 3x3 theo dung bien don BWF [0.46, 2.187, 3.913, 5.64] x [6.70, 8.933, 11.167, 13.40]."""
    x_edges = (SINGLES_INSET, SINGLES_INSET + (COURT_W - 2 * SINGLES_INSET) / 3.0, COURT_W - SINGLES_INSET - (COURT_W - 2 * SINGLES_INSET) / 3.0, COURT_W - SINGLES_INSET)
    y_edges = (HALF_L, HALF_L + 6.70 / 3.0, HALF_L + 2.0 * 6.70 / 3.0, COURT_L)
    if xm < x_edges[1]:
        col = 0
    elif xm < x_edges[2]:
        col = 1
    else:
        col = 2
    if ym < y_edges[1]:
        row = 0
    elif ym < y_edges[2]:
        row = 1
    else:
        row = 2
    return row, col


def compute_timestamp_analytics(
    timeline: list[dict],
    default_dt_sec: float = 0.2,
    max_phys_speed_mps: float = 8.5,
) -> dict:
    """Tinh toan thong ke chinh xac theo timestamp thuc te (dt).

    Dam bao:
        - Thoi gian mat dau (`lost_*`) TUYET DOI khong cong vao bat ky vung 3x3 nao.
        - `active_time_sec + lost_time_sec == analyzed_span_sec`.
        - Tinh toc do trung binh, P95 va toc do cuc dai da loc nhieu.
    """
    n = len(timeline)
    if n == 0:
        return {
            "total_sampled_frames": 0,
            "valid_points": 0,
            "predicted_count": 0,
            "airborne_count": 0,
            "interpolated_count": 0,
            "lost_count": 0,
            "valid_rate_pct": 0.0,
            "coverage_pct": 0.0,
            "analyzed_span_sec": 0.0,
            "active_time_sec": 0.0,
            "lost_time_sec": 0.0,
            "total_distance_m": 0.0,
            "mean_speed_mps": 0.0,
            "p95_speed_mps": 0.0,
            "max_speed_mps_filtered": 0.0,
            "mean_position_m": [0.0, 0.0],
            "zone_3x3": [],
            "top_zone": {"zone": "N/A", "count": 0, "pct": 0.0, "seconds": 0.0},
            "intervals_2min": [],
        }

    # Tinh dt thuc te giua cac mau lien tiep
    dts = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if i == 0:
            dts[i] = float(timeline[1]["time_sec"]) - float(timeline[0]["time_sec"]) if n > 1 else default_dt_sec
        else:
            dts[i] = float(timeline[i]["time_sec"]) - float(timeline[i - 1]["time_sec"])
        if dts[i] <= 0.0 or dts[i] > 2.0:
            dts[i] = default_dt_sec
        timeline[i]["dt_sec"] = round(float(dts[i]), 3)

    zone_counts = np.zeros((3, 3), dtype=np.int64)
    zone_seconds = np.zeros((3, 3), dtype=np.float64)
    active_time = 0.0
    lost_time = 0.0
    predicted_count = 0
    airborne_count = 0
    interpolated_count = 0
    lost_count = 0

    xs_valid: list[float] = []
    ys_valid: list[float] = []
    total_dist = 0.0
    speeds: list[float] = []
    prev_valid: tuple[float, float, float] | None = None

    # Phan khoang 2 phut (0-120, 120-240, 240-360, 360-480, 480-600)
    t_end_all = float(timeline[-1]["time_sec"])
    num_bins = max(1, int(np.ceil((t_end_all + 1e-6) / 120.0)))
    bin_xs: list[list[float]] = [[] for _ in range(num_bins)]
    bin_ys: list[list[float]] = [[] for _ in range(num_bins)]
    bin_active: list[float] = [0.0 for _ in range(num_bins)]
    bin_lost: list[float] = [0.0 for _ in range(num_bins)]

    for i, row in enumerate(timeline):
        dt = float(dts[i])
        t = float(row["time_sec"])
        bi = min(num_bins - 1, max(0, int(t // 120.0)))
        st = row["status"]
        row["speed_mps"] = ""

        if st.startswith("predicted") or st == "interpolated":
            xm = float(row["x_m"])
            ym = float(row["y_m"])
            active_time += dt
            bin_active[bi] += dt
            bin_xs[bi].append(xm)
            bin_ys[bi].append(ym)
            xs_valid.append(xm)
            ys_valid.append(ym)

            if st == "predicted":
                predicted_count += 1
            elif st == "predicted_airborne":
                predicted_count += 1
                airborne_count += 1
            else:
                interpolated_count += 1

            rr, cc = _assign_zone_3x3(xm, ym)
            zone_counts[rr, cc] += 1
            zone_seconds[rr, cc] += dt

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
        else:
            lost_count += 1
            lost_time += dt
            bin_lost[bi] += dt
            prev_valid = None

    row_names = ["Trên (gần lưới)", "Giữa sân", "Cuối sân"]
    col_names = ["Trái", "Giữa", "Phải"]
    total_active = max(1e-9, active_time)
    zone_table = []
    for r in range(3):
        for c in range(3):
            zone_table.append(
                {
                    "row": r,
                    "col": c,
                    "zone": f"{row_names[r]} - {col_names[c]}",
                    "count": int(zone_counts[r, c]),
                    "pct": round(float(zone_seconds[r, c] / total_active * 100.0), 2),
                    "seconds": round(float(zone_seconds[r, c]), 1),
                }
            )

    top_zone = max(zone_table, key=lambda z: z["seconds"])
    valid_points = predicted_count + interpolated_count
    span_sec = active_time + lost_time

    # Tinh max speed da loc bang trung vi truot 3 buoc de tranh dinh nhieu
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
        max_sp_filt = 0.0
        p95_sp = 0.0
        mean_sp = 0.0

    intervals_2min = []
    for bi in range(num_bins):
        t0_min = bi * 2
        t1_min = t0_min + 2
        intervals_2min.append(
            {
                "label": f"{t0_min}–{t1_min} phút",
                "t_start_sec": t0_min * 60,
                "t_end_sec": t1_min * 60,
                "valid_points": len(bin_xs[bi]),
                "active_time_sec": round(bin_active[bi], 1),
                "lost_time_sec": round(bin_lost[bi], 1),
                "coverage_pct": round(bin_active[bi] / max(1e-9, bin_active[bi] + bin_lost[bi]) * 100.0, 1),
                "mean_pos_m": [round(float(np.mean(bin_xs[bi])), 2), round(float(np.mean(bin_ys[bi])), 2)] if bin_xs[bi] else [0.0, 0.0],
            }
        )

    return {
        "total_sampled_frames": n,
        "valid_points": valid_points,
        "predicted_count": predicted_count,
        "airborne_count": airborne_count,
        "interpolated_count": interpolated_count,
        "lost_count": lost_count,
        "valid_rate_pct": round(valid_points / max(1, n) * 100.0, 2),
        "coverage_pct": round(active_time / max(1e-9, span_sec) * 100.0, 2),
        "analyzed_span_sec": round(span_sec, 1),
        "active_time_sec": round(active_time, 1),
        "lost_time_sec": round(lost_time, 1),
        "total_distance_m": round(total_dist, 2),
        "mean_speed_mps": round(mean_sp, 2),
        "p95_speed_mps": round(p95_sp, 2),
        "max_speed_mps_filtered": round(max_sp_filt, 2),
        "mean_position_m": [round(float(np.mean(xs_valid)), 3), round(float(np.mean(ys_valid)), 3)] if xs_valid else [0.0, 0.0],
        "zone_3x3": zone_table,
        "top_zone": top_zone,
        "intervals_2min": intervals_2min,
        "zone_counts_matrix": zone_counts.tolist(),
        "zone_seconds_matrix": np.round(zone_seconds, 2).tolist(),
    }
