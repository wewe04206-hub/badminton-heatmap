"""Cong cu GUI Tkinter gan nhan Ground Truth doc lap (100% blind, khong hien du doan mo hinh)
cho Giai doan 1 (Bounding Box toan than + VDV khac) va Giai doan 2 (2 ban chan + trang thai tu the).

Thao tac:
    - Keo chuot trai: ve khung sat toan than VDV san gan (tu dinh dau den het de giay, xanh la)
    - Keo chuot phai: ve khung VDV san xa / nguoi khac o gan luoi neu co (cam, de do lan crop)
    - Shift + Click trai (hoac bat che do 'Cham chan'): click lan luot de giay chan 1 va chan 2
      (co kinh lup phong dai 3.5x theo con tro chuot de dat diem chinh xac)
    - Phim 1..6: chon tu the (standing, wide_lunge, airborne, direction_change, fast_motion, occluded)
    - Phim a/s/d/f: chon trang thai chan (separated, overlapping, occluded, airborne)
    - Phim n: danh dau khung am (khong co VDV san gan tren san) va sang anh tiep
    - SPACE / ENTER: kiem tra hop le, luu nhan human_blind_gt va sang anh tiep
    - c: xoa nhan khung hien tai | b: quay lai | k: bo qua | q / ESC: luu va thoat
"""

from __future__ import annotations

import argparse
import csv
import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from config_utils import get_default_paths
from court_homography import read_image
from prepare_eval_frames import EVAL_FIELDNAMES

POSE_CHOICES = ["standing", "wide_lunge", "airborne", "direction_change", "fast_motion", "occluded"]
FOOT_STATE_CHOICES = ["separated", "overlapping", "occluded", "airborne"]


def _parse_int_box(row: dict, prefix: str) -> list[int] | None:
    vals = [row.get(f"{prefix}_{k}", "") for k in ("x", "y", "w", "h")]
    if any(v in ("", None) for v in vals):
        return None
    bx, by, bw, bh = (int(round(float(v))) for v in vals)
    return [bx, by, bw, bh] if (bw > 0 and bh > 0) else None


def export_gt_json(csv_path: Path, rows: list[dict]) -> None:
    """Luu dong thoi ban JSON thong nhat cung voi CSV."""
    labeled = [r for r in rows if r.get("gt_status") == "human_gt"]
    payload = {
        "schema_version": "stage1_2_blind_gt_v1",
        "total_manifest_frames": len(rows),
        "human_labeled_frames": len(labeled),
        "records": rows,
    }
    csv_path.with_suffix(".json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    defaults = get_default_paths()
    parser = argparse.ArgumentParser(description="GUI gan nhan Ground Truth BBox toan than va 2 ban chan (blind).")
    parser.add_argument("--gt-csv", type=Path, default=defaults["work"] / "eval_gt" / "stage1_2_gt.csv")
    parser.add_argument("--display-width", type=int, default=960, help="Chieu rong khung hien thi anh 16:9.")
    parser.add_argument("--only-unlabeled", action="store_true", help="Nhay thang toi anh chua gan nhan dau tien.")
    args = parser.parse_args()

    if not args.gt_csv.exists():
        raise FileNotFoundError(
            f"Chua co manifest {args.gt_csv}. Hay chay src/prepare_eval_frames.py truoc."
        )

    with args.gt_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("Manifest rong, khong co anh de gan nhan.")
        return

    disp_w = max(640, int(args.display_width))
    disp_h = int(round(disp_w * 9.0 / 16.0))
    loupe_sz = 210
    loupe_zoom = 3.5

    root = tk.Tk()
    root.title("Gán nhãn Ground Truth độc lập — Full-body BBox & 2 Bàn Chân (Blind)")
    root.configure(bg="#0f172a")

    start_idx = 0
    if args.only_unlabeled:
        for i, r in enumerate(rows):
            if r.get("gt_status") != "human_gt":
                start_idx = i
                break

    state = {
        "idx": start_idx,
        "img_bgr": None,
        "img_w": 1280,
        "img_h": 720,
        "scale": disp_w / 1280.0,
        "gt_box": None,       # [x, y, w, h] tren khung goc
        "other_box": None,    # [x, y, w, h] tren khung goc
        "feet_pts": [],       # [[x, y], ...] tren khung goc
        "combined_foot": None,
        "drag_kind": None,
        "drag_start": None,
        "cursor_px": [640.0, 360.0],
        "tk_main": None,
        "tk_loupe": None,
    }

    var_pose = tk.StringVar(value="standing")
    var_fstate = tk.StringVar(value="separated")
    var_foot_click_mode = tk.BooleanVar(value=False)

    lbl_top = tk.Label(
        root,
        text="",
        bg="#0f172a",
        fg="#f8fafc",
        font=("Segoe UI", 10, "bold"),
        anchor="w",
        padx=12,
        pady=6,
    )
    lbl_top.pack(fill=tk.X)

    lbl_guide = tk.Label(
        root,
        text="Kéo TRÁI: BBox sát toàn thân VĐV sân gần (đỉnh đầu → hết đế giày)  |  Kéo PHẢI: VĐV sân xa (nếu gần lưới)  |  Shift+Click TRÁI (hoặc bật 'Chấm chân'): click 2 đế giày  |  SPACE: Lưu & Tiếp  |  n: Không có VĐV sân gần",
        bg="#1e293b",
        fg="#cbd5e1",
        font=("Segoe UI", 8),
        anchor="w",
        padx=12,
        pady=4,
    )
    lbl_guide.pack(fill=tk.X)

    body = tk.Frame(root, bg="#0f172a")
    body.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

    canvas = tk.Canvas(body, width=disp_w, height=disp_h, bg="#111827", highlightthickness=1, highlightbackground="#334155", cursor="crosshair")
    canvas.pack(side=tk.LEFT)

    side = tk.Frame(body, bg="#0f172a", width=235)
    side.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))

    tk.Label(side, text="Kính lúp 3.5× (chấm chân chính xác)", bg="#0f172a", fg="#94a3b8", font=("Segoe UI", 8, "bold")).pack(anchor="w")
    loupe_canvas = tk.Canvas(side, width=loupe_sz, height=loupe_sz, bg="#020617", highlightthickness=1, highlightbackground="#475569")
    loupe_canvas.pack(pady=(2, 8))

    tk.Checkbutton(
        side,
        text="Chế độ Click chấm chân (t)",
        variable=var_foot_click_mode,
        bg="#0f172a",
        fg="#38bdf8",
        selectcolor="#1e293b",
        activebackground="#0f172a",
        activeforeground="#38bdf8",
        font=("Segoe UI", 9, "bold"),
    ).pack(anchor="w", pady=(0, 6))

    tk.Label(side, text="Tư thế / Chuyển động (phím 1..6):", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 8, "bold")).pack(anchor="w")
    for idx_p, p_name in enumerate(POSE_CHOICES, start=1):
        tk.Radiobutton(
            side,
            text=f"{idx_p}. {p_name}",
            variable=var_pose,
            value=p_name,
            bg="#0f172a",
            fg="#cbd5e1",
            selectcolor="#1e293b",
            activebackground="#0f172a",
            font=("Segoe UI", 8),
        ).pack(anchor="w")

    tk.Label(side, text="Trạng thái 2 chân (phím a/s/d/f):", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(6, 0))
    for hk, fs_name in zip(("a", "s", "d", "f"), FOOT_STATE_CHOICES):
        tk.Radiobutton(
            side,
            text=f"({hk}) {fs_name}",
            variable=var_fstate,
            value=fs_name,
            bg="#0f172a",
            fg="#cbd5e1",
            selectcolor="#1e293b",
            activebackground="#0f172a",
            font=("Segoe UI", 8),
        ).pack(anchor="w")

    ctrl = tk.Frame(root, bg="#0f172a")
    ctrl.pack(fill=tk.X, padx=10, pady=(0, 10))

    def save_all() -> None:
        args.gt_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.gt_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=EVAL_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        export_gt_json(args.gt_csv, rows)

    def _recompute_combined_foot() -> None:
        pts = state["feet_pts"]
        if len(pts) == 2:
            f0, f1 = pts[0], pts[1]
            state["combined_foot"] = [
                0.5 * (f0[0] + f1[0]),
                0.68 * max(f0[1], f1[1]) + 0.32 * min(f0[1], f1[1]),
            ]
        elif len(pts) == 1:
            state["combined_foot"] = [pts[0][0], pts[0][1]]
        else:
            state["combined_foot"] = None

    def render_loupe() -> None:
        img = state["img_bgr"]
        if img is None:
            return
        cx, cy = state["cursor_px"]
        half = (loupe_sz / loupe_zoom) * 0.5
        x0 = int(round(cx - half))
        y0 = int(round(cy - half))
        x1 = x0 + int(round(2 * half))
        y1 = y0 + int(round(2 * half))

        h, w = img.shape[:2]
        pad_l, pad_t = max(0, -x0), max(0, -y0)
        pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)
        patch = img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        if pad_l or pad_t or pad_r or pad_b:
            patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(15, 23, 42))
        vis = cv2.resize(patch, (loupe_sz, loupe_sz), interpolation=cv2.INTER_NEAREST)
        sc_l = loupe_sz / max(1.0, float(patch.shape[1]))

        for fp in state["feet_pts"]:
            lx = int(round((fp[0] - x0) * sc_l))
            ly = int(round((fp[1] - y0) * sc_l))
            if 0 <= lx < loupe_sz and 0 <= ly < loupe_sz:
                cv2.circle(vis, (lx, ly), 4, (0, 220, 255), -1, cv2.LINE_AA)
        if state["combined_foot"] is not None:
            mx = int(round((state["combined_foot"][0] - x0) * sc_l))
            my = int(round((state["combined_foot"][1] - y0) * sc_l))
            if 0 <= mx < loupe_sz and 0 <= my < loupe_sz:
                cv2.drawMarker(vis, (mx, my), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)

        mid = loupe_sz // 2
        cv2.line(vis, (mid - 10, mid), (mid + 10, mid), (255, 255, 255), 1)
        cv2.line(vis, (mid, mid - 10), (mid, mid + 10), (255, 255, 255), 1)
        im = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        state["tk_loupe"] = ImageTk.PhotoImage(im)
        loupe_canvas.delete("all")
        loupe_canvas.create_image(0, 0, anchor=tk.NW, image=state["tk_loupe"])

    def render() -> None:
        img = state["img_bgr"]
        if img is None:
            return
        row = rows[state["idx"]]
        sc = state["scale"]
        vis = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

        if state["other_box"] is not None:
            ox, oy, ow, oh = state["other_box"]
            cv2.rectangle(
                vis,
                (int(round(ox * sc)), int(round(oy * sc))),
                (int(round((ox + ow) * sc)), int(round((oy + oh) * sc))),
                (0, 145, 255),
                2,
            )
            cv2.putText(vis, "Other player", (int(round(ox * sc)), max(14, int(round(oy * sc)) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 165, 255), 1, cv2.LINE_AA)

        if state["gt_box"] is not None:
            gx, gy, gw, gh = state["gt_box"]
            cv2.rectangle(
                vis,
                (int(round(gx * sc)), int(round(gy * sc))),
                (int(round((gx + gw) * sc)), int(round((gy + gh) * sc))),
                (40, 230, 95),
                2,
            )
            cv2.putText(vis, f"Near GT ({gw}x{gh})", (int(round(gx * sc)), max(16, int(round(gy * sc)) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 230, 95), 2, cv2.LINE_AA)

        for i_f, fp in enumerate(state["feet_pts"], start=1):
            px, py = int(round(fp[0] * sc)), int(round(fp[1] * sc))
            cv2.circle(vis, (px, py), 4, (0, 220, 255), -1, cv2.LINE_AA)
            cv2.putText(vis, f"F{i_f}", (px + 5, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1, cv2.LINE_AA)

        if state["combined_foot"] is not None:
            cx, cy = int(round(state["combined_foot"][0] * sc)), int(round(state["combined_foot"][1] * sc))
            cv2.circle(vis, (cx, cy), 5, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.circle(vis, (cx, cy), 8, (255, 255, 255), 1, cv2.LINE_AA)

        im = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        state["tk_main"] = ImageTk.PhotoImage(im)
        canvas.delete("all")
        canvas.create_image(0, 0, anchor=tk.NW, image=state["tk_main"])

        done_n = sum(1 for r in rows if r.get("gt_status") == "human_gt")
        st_tag = row.get("gt_status", "unlabeled")
        b_tag = f"BBox={state['gt_box']}" if state["gt_box"] else "BBox=chưa vẽ"
        f_tag = f"Chân={len(state['feet_pts'])}/2"
        lbl_top.configure(
            text=f"[{state['idx'] + 1}/{len(rows)}] {row['eval_id']} (t={row['time_sec']}s, gợi ý nhóm={row['sample_bucket']}) | {st_tag} | {b_tag} | {f_tag} | Đã gán: {done_n}/{len(rows)}"
        )
        render_loupe()

    def load_current() -> None:
        if state["idx"] >= len(rows):
            finish()
            return
        row = rows[state["idx"]]
        img = read_image(Path(row["src_frame"]))
        state["img_bgr"] = img
        state["img_h"], state["img_w"] = img.shape[:2]
        state["scale"] = disp_w / float(state["img_w"])

        state["gt_box"] = _parse_int_box(row, "gt")
        state["other_box"] = _parse_int_box(row, "other")
        pts = []
        if row.get("foot1_px_x") not in ("", None) and row.get("foot1_px_y") not in ("", None):
            pts.append([float(row["foot1_px_x"]), float(row["foot1_px_y"])])
        if row.get("foot2_px_x") not in ("", None) and row.get("foot2_px_y") not in ("", None):
            pts.append([float(row["foot2_px_x"]), float(row["foot2_px_y"])])
        state["feet_pts"] = pts
        _recompute_combined_foot()
        if state["combined_foot"] is None and row.get("foot_px_x") not in ("", None) and row.get("foot_px_y") not in ("", None):
            state["combined_foot"] = [float(row["foot_px_x"]), float(row["foot_px_y"])]

        bucket = row.get("sample_bucket", "standing")
        if row.get("pose_tag") in POSE_CHOICES:
            var_pose.set(row["pose_tag"])
        elif bucket in POSE_CHOICES:
            var_pose.set(bucket)
        else:
            var_pose.set("standing")

        if row.get("foot_state") in FOOT_STATE_CHOICES:
            var_fstate.set(row["foot_state"])
        elif var_pose.get() == "airborne":
            var_fstate.set("airborne")
        elif var_pose.get() == "occluded":
            var_fstate.set("occluded")
        else:
            var_fstate.set("separated")

        render()

    def _to_img_xy(ex: int, ey: int) -> tuple[float, float]:
        sc = state["scale"]
        ix = float(np.clip(ex / sc, 0.0, state["img_w"] - 1.0))
        iy = float(np.clip(ey / sc, 0.0, state["img_h"] - 1.0))
        return ix, iy

    def on_motion(event) -> None:
        ix, iy = _to_img_xy(event.x, event.y)
        state["cursor_px"] = [ix, iy]
        if state["drag_kind"] in ("gt", "other") and state["drag_start"] is not None:
            x0, y0 = state["drag_start"]
            bx = int(round(min(x0, ix)))
            by = int(round(min(y0, iy)))
            bw = int(round(abs(ix - x0)))
            bh = int(round(abs(iy - y0)))
            if state["drag_kind"] == "gt":
                state["gt_box"] = [bx, by, bw, bh]
            else:
                state["other_box"] = [bx, by, bw, bh]
            render()
        else:
            render_loupe()

    def on_left_down(event) -> None:
        ix, iy = _to_img_xy(event.x, event.y)
        state["cursor_px"] = [ix, iy]
        shift_held = bool(event.state & 0x0001)
        if shift_held or var_foot_click_mode.get():
            state["feet_pts"].append([round(ix, 2), round(iy, 2)])
            if len(state["feet_pts"]) > 2:
                state["feet_pts"] = [[round(ix, 2), round(iy, 2)]]
            _recompute_combined_foot()
            render()
            return
        state["drag_kind"] = "gt"
        state["drag_start"] = (ix, iy)

    def on_left_up(event) -> None:
        if state["drag_kind"] == "gt":
            on_motion(event)
            state["drag_kind"] = None
            state["drag_start"] = None

    def on_right_down(event) -> None:
        ix, iy = _to_img_xy(event.x, event.y)
        state["drag_kind"] = "other"
        state["drag_start"] = (ix, iy)

    def on_right_up(event) -> None:
        if state["drag_kind"] == "other":
            on_motion(event)
            state["drag_kind"] = None
            state["drag_start"] = None

    def clear_current() -> None:
        state["gt_box"] = None
        state["other_box"] = None
        state["feet_pts"] = []
        state["combined_foot"] = None
        render()

    def save_negative_and_next() -> None:
        row = rows[state["idx"]]
        row["gt_status"] = "human_gt"
        row["has_near_player"] = "0"
        for col in ("gt_x", "gt_y", "gt_w", "gt_h", "other_x", "other_y", "other_w", "other_h", "foot1_px_x", "foot1_px_y", "foot2_px_x", "foot2_px_y", "foot_px_x", "foot_px_y"):
            row[col] = ""
        row["pose_tag"] = "none"
        row["foot_state"] = "none"
        row["label_source"] = "human_blind_gt"
        save_all()
        state["idx"] += 1
        load_current()

    def save_positive_and_next() -> None:
        gb = state["gt_box"]
        if gb is None or gb[2] < 14 or gb[3] < 35:
            messagebox.showwarning("Thiếu BBox VĐV sân gần", "Hãy kéo chuột trái vẽ BBox toàn thân VĐV sân gần (hoặc bấm phím 'n' nếu khung hình không có VĐV sân gần).")
            return
        pts = state["feet_pts"]
        fstate = var_fstate.get()
        if len(pts) < 2 and not (len(pts) == 1 and fstate == "occluded"):
            messagebox.showwarning(
                "Thiếu điểm 2 bàn chân",
                "Hãy giữ Shift + Click chuột trái (hoặc bật 'Chấm chân') để chấm đủ 2 đế giày (chỉ cho phép 1 chân khi chọn trạng thái 'occluded').",
            )
            return

        _recompute_combined_foot()
        row = rows[state["idx"]]
        row["gt_status"] = "human_gt"
        row["has_near_player"] = "1"
        row["gt_x"], row["gt_y"], row["gt_w"], row["gt_h"] = (str(int(v)) for v in gb)
        ob = state["other_box"]
        if ob is not None and ob[2] >= 10 and ob[3] >= 20:
            row["other_x"], row["other_y"], row["other_w"], row["other_h"] = (str(int(v)) for v in ob)
        else:
            row["other_x"] = row["other_y"] = row["other_w"] = row["other_h"] = ""

        row["foot1_px_x"] = f"{pts[0][0]:.2f}"
        row["foot1_px_y"] = f"{pts[0][1]:.2f}"
        if len(pts) >= 2:
            row["foot2_px_x"] = f"{pts[1][0]:.2f}"
            row["foot2_px_y"] = f"{pts[1][1]:.2f}"
        else:
            row["foot2_px_x"] = row["foot2_px_y"] = ""

        cf = state["combined_foot"]
        row["foot_px_x"] = f"{cf[0]:.2f}"
        row["foot_px_y"] = f"{cf[1]:.2f}"
        row["pose_tag"] = var_pose.get()
        row["foot_state"] = fstate
        row["label_source"] = "human_blind_gt"

        save_all()
        state["idx"] += 1
        load_current()

    def go_prev() -> None:
        state["idx"] = max(0, state["idx"] - 1)
        load_current()

    def skip_one() -> None:
        state["idx"] += 1
        load_current()

    def finish() -> None:
        save_all()
        done_n = sum(1 for r in rows if r.get("gt_status") == "human_gt")
        print(f"[OK] Da luu {done_n}/{len(rows)} nhan Ground Truth -> {args.gt_csv}")
        root.destroy()

    ttk.Button(ctrl, text="◀ Lùi (b)", command=go_prev).pack(side=tk.LEFT, padx=3)
    ttk.Button(ctrl, text="Bỏ qua (k)", command=skip_one).pack(side=tk.LEFT, padx=3)
    ttk.Button(ctrl, text="Xóa khung này (c)", command=clear_current).pack(side=tk.LEFT, padx=3)
    ttk.Button(ctrl, text="Không có VĐV sân gần (n)", command=save_negative_and_next).pack(side=tk.LEFT, padx=8)
    ttk.Button(ctrl, text="Lưu GT & Tiếp (SPACE)", command=save_positive_and_next).pack(side=tk.LEFT, padx=4)
    ttk.Button(ctrl, text="Lưu & Thoát (q)", command=finish).pack(side=tk.RIGHT, padx=3)

    canvas.bind("<Motion>", on_motion)
    canvas.bind("<ButtonPress-1>", on_left_down)
    canvas.bind("<B1-Motion>", on_motion)
    canvas.bind("<ButtonRelease-1>", on_left_up)
    canvas.bind("<ButtonPress-3>", on_right_down)
    canvas.bind("<B3-Motion>", on_motion)
    canvas.bind("<ButtonRelease-3>", on_right_up)

    root.bind("<space>", lambda _e: save_positive_and_next())
    root.bind("<Return>", lambda _e: save_positive_and_next())
    root.bind("n", lambda _e: save_negative_and_next())
    root.bind("c", lambda _e: clear_current())
    root.bind("b", lambda _e: go_prev())
    root.bind("k", lambda _e: skip_one())
    root.bind("t", lambda _e: var_foot_click_mode.set(not var_foot_click_mode.get()))
    root.bind("q", lambda _e: finish())
    root.bind("<Escape>", lambda _e: finish())
    for idx_p, p_name in enumerate(POSE_CHOICES, start=1):
        root.bind(str(idx_p), lambda _e, pn=p_name: var_pose.set(pn))
    for hk, fs_name in zip(("a", "s", "d", "f"), FOOT_STATE_CHOICES):
        root.bind(hk, lambda _e, fn=fs_name: var_fstate.set(fn))
    root.protocol("WM_DELETE_WINDOW", finish)

    load_current()
    root.lift()
    root.attributes("-topmost", True)
    root.after(250, lambda: root.attributes("-topmost", False))
    root.mainloop()


if __name__ == "__main__":
    main()
