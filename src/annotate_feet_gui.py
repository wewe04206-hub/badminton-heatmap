"""Cong cu GUI Tkinter de cham tay kiem chung diem tiep dat giua hai ban chan tren crop 128x128.

Mac dinh chay o che do BLIND (khong hien truoc diem tu dong de tranh thien lech neo).
Bat buoc click du 2 ban chan o che do 2-chan (tru khi chon trang thai 'occluded'),
cap nhat dong bo toa do khung goc (foot_px_x, foot_px_y) va luu trang thai ban chan.
"""

from __future__ import annotations

import argparse
import csv
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from config_utils import get_default_paths
from court_homography import read_image

FOOT_STATES = ["separated", "overlapping", "occluded", "airborne"]


def main() -> None:
    defaults = get_default_paths()
    parser = argparse.ArgumentParser(description="GUI cham tay kiem chung toa do ban chan tren crop 128x128 (blind).")
    parser.add_argument("--metadata", type=Path, default=defaults["metadata"])
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--out-csv", type=Path, default=defaults["verified_csv"])
    parser.add_argument("--zoom", type=int, default=4, help="He so phong dai crop 128x128.")
    parser.add_argument("--two-foot", action="store_true", default=True, help="Che do click 2 ban chan (mac dinh bat).")
    parser.add_argument("--single-point", action="store_true", help="Chuyen sang che do click 1 diem.")
    parser.add_argument("--prefill-auto", action="store_true", help="Hien goi y nhan tu dong (neu khong click moi se luu la auto_prefill_confirmed).")
    args = parser.parse_args()

    with args.metadata.open("r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if args.split == "all" or r["split"] == args.split]
    if not rows:
        print(f"Khong co mau nao thuoc split={args.split}")
        return

    verified: dict[str, dict] = {}
    if args.out_csv.exists():
        with args.out_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                verified[r["sample_id"]] = r

    zoom = max(2, int(args.zoom))
    canvas_sz = 128 * zoom

    root = tk.Tk()
    root.title("Chấm tay kiểm chứng điểm đặt chân (128×128 — Blind Mode)")
    root.configure(bg="#0f172a")
    root.resizable(False, False)

    state = {
        "idx": 0,
        "clicked": None,
        "user_modified": False,
        "two_foot": not bool(args.single_point),
        "foot_clicks": [],
        "rgb": None,
        "tk_img": None,
    }

    var_two = tk.BooleanVar(value=state["two_foot"])
    var_fstate = tk.StringVar(value="separated")

    lbl_info = tk.Label(root, text="", bg="#0f172a", fg="#f8fafc", font=("Segoe UI", 9, "bold"), pady=6)
    lbl_info.pack(fill=tk.X, padx=10)

    canvas = tk.Canvas(root, width=canvas_sz, height=canvas_sz, bg="#1e293b", highlightthickness=1, highlightbackground="#334155", cursor="crosshair")
    canvas.pack(padx=10, pady=(0, 6))

    state_bar = tk.Frame(root, bg="#0f172a")
    state_bar.pack(fill=tk.X, padx=10, pady=(0, 4))
    tk.Label(state_bar, text="Trạng thái chân (1..4):", bg="#0f172a", fg="#cbd5e1", font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=(0, 6))
    for idx_s, fs in enumerate(FOOT_STATES, start=1):
        tk.Radiobutton(
            state_bar,
            text=f"{idx_s}.{fs}",
            variable=var_fstate,
            value=fs,
            bg="#0f172a",
            fg="#cbd5e1",
            selectcolor="#1e293b",
            activebackground="#0f172a",
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT, padx=3)

    ctrl = tk.Frame(root, bg="#0f172a")
    ctrl.pack(fill=tk.X, padx=10, pady=(0, 10))

    def save_csv() -> None:
        if not verified:
            return
        sample_keys = list(rows[0].keys())
        extra_cols = ["foot1_cx", "foot1_cy", "foot2_cx", "foot2_cy", "foot_state"]
        fieldnames = sample_keys + [c for c in extra_cols if c not in sample_keys]
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(verified.values())

    def render() -> None:
        row = rows[state["idx"]]
        rgb_bgr = state["rgb"]
        vis = cv2.resize(rgb_bgr, (canvas_sz, canvas_sz), interpolation=cv2.INTER_NEAREST)

        for fc in state["foot_clicks"]:
            cv2.circle(vis, (int(round(fc[0] * zoom)), int(round(fc[1] * zoom))), 6, (255, 200, 0), -1, cv2.LINE_AA)
            cv2.circle(vis, (int(round(fc[0] * zoom)), int(round(fc[1] * zoom))), 7, (0, 0, 0), 1, cv2.LINE_AA)

        if state["clicked"] is not None:
            px = int(round(state["clicked"][0] * zoom))
            py = int(round(state["clicked"][1] * zoom))
            col = (0, 255, 0) if state["user_modified"] else (0, 180, 255)
            cv2.circle(vis, (px, py), 6, col, -1, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 9, (255, 255, 255), 1, cv2.LINE_AA)

        im = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        state["tk_img"] = ImageTk.PhotoImage(im)
        canvas.delete("all")
        canvas.create_image(0, 0, anchor=tk.NW, image=state["tk_img"])

        mode_tag = "2-chân" if state["two_foot"] else "1-điểm"
        pt_txt = f"({state['clicked'][0]:.1f}, {state['clicked'][1]:.1f})" if state["clicked"] is not None else "(chưa chấm)"
        lbl_info.configure(
            text=f"[{state['idx'] + 1}/{len(rows)}] {row['sample_id']} ({mode_tag}, clicks={len(state['foot_clicks'])}) | {pt_txt} | đã lưu: {len(verified)}"
        )

    def load_current() -> None:
        if state["idx"] >= len(rows):
            finish()
            return
        row = rows[state["idx"]]
        sid = row["sample_id"]
        state["rgb"] = read_image(Path(row["rgb_path"]))
        state["foot_clicks"] = []
        state["user_modified"] = False
        if sid in verified and verified[sid].get("label_source", "").startswith("manual_"):
            vr = verified[sid]
            state["clicked"] = [float(vr["foot_cx"]), float(vr["foot_cy"])]
            state["user_modified"] = True
            if vr.get("foot1_cx") not in ("", None) and vr.get("foot1_cy") not in ("", None):
                state["foot_clicks"].append([float(vr["foot1_cx"]), float(vr["foot1_cy"])])
            if vr.get("foot2_cx") not in ("", None) and vr.get("foot2_cy") not in ("", None):
                state["foot_clicks"].append([float(vr["foot2_cx"]), float(vr["foot2_cy"])])
            if vr.get("foot_state") in FOOT_STATES:
                var_fstate.set(vr["foot_state"])
        elif args.prefill_auto:
            state["clicked"] = [float(row["foot_cx"]), float(row["foot_cy"])]
        else:
            state["clicked"] = None
        render()

    def on_click(event) -> None:
        px = float(np.clip(event.x / zoom, 0.0, 127.0))
        py = float(np.clip(event.y / zoom, 0.0, 127.0))
        if state["two_foot"]:
            state["foot_clicks"].append([px, py])
            if len(state["foot_clicks"]) > 2:
                state["foot_clicks"] = [[px, py]]
            if len(state["foot_clicks"]) == 2:
                f0, f1 = state["foot_clicks"]
                state["clicked"] = [
                    0.5 * (f0[0] + f1[0]),
                    0.68 * max(f0[1], f1[1]) + 0.32 * min(f0[1], f1[1]),
                ]
                state["user_modified"] = True
            elif len(state["foot_clicks"]) == 1 and var_fstate.get() == "occluded":
                state["clicked"] = [px, py]
                state["user_modified"] = True
            else:
                state["clicked"] = None
                state["user_modified"] = False
        else:
            state["foot_clicks"] = [[px, py]]
            state["clicked"] = [px, py]
            state["user_modified"] = True
        render()

    def toggle_mode() -> None:
        state["two_foot"] = bool(var_two.get())
        state["foot_clicks"] = []
        state["clicked"] = None
        state["user_modified"] = False
        render()

    def save_and_next() -> None:
        fstate = var_fstate.get()
        if state["two_foot"] and not state["user_modified"] and not args.prefill_auto:
            messagebox.showwarning("Chưa chấm đủ 2 bàn chân", "Hãy click lần lượt vào 2 bàn chân (hoặc chọn trạng thái '3.occluded' nếu 1 chân bị che khuất hoàn toàn).")
            return
        if state["clicked"] is None:
            messagebox.showwarning("Chưa có tọa độ", "Hãy click chấm vị trí bàn chân trước khi lưu.")
            return

        row = rows[state["idx"]]
        updated = dict(row)
        fcx, fcy = float(state["clicked"][0]), float(state["clicked"][1])
        x0 = float(row["crop_x0"])
        y0 = float(row["crop_y0"])
        sc = float(row["crop_scale"])
        fpx = x0 + fcx / sc
        fpy = y0 + fcy / sc

        updated["foot_cx"] = f"{fcx:.2f}"
        updated["foot_cy"] = f"{fcy:.2f}"
        updated["foot_px_x"] = f"{fpx:.2f}"
        updated["foot_px_y"] = f"{fpy:.2f}"
        updated["foot_state"] = fstate

        fcs = state["foot_clicks"]
        updated["foot1_cx"] = f"{fcs[0][0]:.2f}" if len(fcs) >= 1 else ""
        updated["foot1_cy"] = f"{fcs[0][1]:.2f}" if len(fcs) >= 1 else ""
        updated["foot2_cx"] = f"{fcs[1][0]:.2f}" if len(fcs) >= 2 else ""
        updated["foot2_cy"] = f"{fcs[1][1]:.2f}" if len(fcs) >= 2 else ""

        if not state["user_modified"]:
            updated["label_source"] = "auto_prefill_confirmed"
        elif state["two_foot"] and len(fcs) == 2:
            updated["label_source"] = "manual_blind_twofeet"
        elif fstate == "occluded" and len(fcs) == 1:
            updated["label_source"] = "manual_blind_onefoot_occluded"
        else:
            updated["label_source"] = "manual_blind_singlepoint"

        verified[row["sample_id"]] = updated
        save_csv()
        state["idx"] += 1
        load_current()

    def go_prev() -> None:
        state["idx"] = max(0, state["idx"] - 1)
        load_current()

    def skip_one() -> None:
        state["idx"] += 1
        load_current()

    def finish() -> None:
        save_csv()
        if verified:
            print(f"[OK] Da luu {len(verified)} nhan kiem chung -> {args.out_csv}")
        root.destroy()

    ttk.Checkbutton(ctrl, text="2 chân (m)", variable=var_two, command=toggle_mode).pack(side=tk.LEFT, padx=(0, 8))
    ttk.Button(ctrl, text="◀ Lùi (b)", command=go_prev).pack(side=tk.LEFT, padx=2)
    ttk.Button(ctrl, text="Bỏ qua (s)", command=skip_one).pack(side=tk.LEFT, padx=2)
    ttk.Button(ctrl, text="Lưu & Tiếp (SPACE)", command=save_and_next).pack(side=tk.LEFT, padx=4)
    ttk.Button(ctrl, text="Lưu & Thoát (q)", command=finish).pack(side=tk.RIGHT)

    canvas.bind("<Button-1>", on_click)
    root.bind("<space>", lambda _e: save_and_next())
    root.bind("<Return>", lambda _e: save_and_next())
    root.bind("b", lambda _e: go_prev())
    root.bind("s", lambda _e: skip_one())
    root.bind("q", lambda _e: finish())
    root.bind("<Escape>", lambda _e: finish())
    root.bind("m", lambda _e: (var_two.set(not var_two.get()), toggle_mode()))
    for idx_s, fs in enumerate(FOOT_STATES, start=1):
        root.bind(str(idx_s), lambda _e, f_val=fs: var_fstate.set(f_val))
    root.protocol("WM_DELETE_WINDOW", finish)

    load_current()
    root.lift()
    root.attributes("-topmost", True)
    root.after(250, lambda: root.attributes("-topmost", False))
    root.mainloop()


if __name__ == "__main__":
    main()
