"""Cong cu GUI Tkinter de cham tay kiem chung diem tiep dat giua hai ban chan.

Hoat dong tren ca moi truong opencv-python va opencv-python-headless.

Phim tat:
    - Click trai: dat diem tiep dat (che do 1-diem) hoac chon lan luot 2 ban chan (che do 2-chan)
    - m: bat/tat che do 2 ban chan
    - SPACE / ENTER: luu va chuyen sang anh tiep theo
    - b: quay lai anh truoc
    - s: bo qua anh hien tai
    - q / ESC: luu tam va thoat
"""

from __future__ import annotations

import argparse
import csv
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from config_utils import get_default_paths
from court_homography import read_image


def main() -> None:
    defaults = get_default_paths()
    parser = argparse.ArgumentParser(description="GUI cham tay kiem chung toa do ban chan tren crop 128x128.")
    parser.add_argument("--metadata", type=Path, default=defaults["metadata"])
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--out-csv", type=Path, default=defaults["verified_csv"])
    parser.add_argument("--zoom", type=int, default=4, help="He so phong dai crop 128x128.")
    parser.add_argument("--two-foot", action="store_true", help="Bat san che do click 2 ban chan.")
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
    root.title("Chấm tay kiểm chứng điểm đặt chân (128×128)")
    root.configure(bg="#0f172a")
    root.resizable(False, False)

    state = {
        "idx": 0,
        "clicked": [0.0, 0.0],
        "two_foot": bool(args.two_foot),
        "foot_clicks": [],
        "rgb": None,
        "tk_img": None,
    }

    lbl_info = tk.Label(root, text="", bg="#0f172a", fg="#f8fafc", font=("Segoe UI", 10, "bold"), pady=6)
    lbl_info.pack(fill=tk.X, padx=10)

    canvas = tk.Canvas(root, width=canvas_sz, height=canvas_sz, bg="#1e293b", highlightthickness=1, highlightbackground="#334155", cursor="crosshair")
    canvas.pack(padx=10, pady=(0, 8))

    ctrl = tk.Frame(root, bg="#0f172a")
    ctrl.pack(fill=tk.X, padx=10, pady=(0, 10))

    var_two = tk.BooleanVar(value=state["two_foot"])

    def save_csv() -> None:
        if not verified:
            return
        fieldnames = list(next(iter(verified.values())).keys())
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(verified.values())

    def render() -> None:
        row = rows[state["idx"]]
        rgb_bgr = state["rgb"]
        vis = cv2.resize(rgb_bgr, (canvas_sz, canvas_sz), interpolation=cv2.INTER_NEAREST)

        bx = int(round(float(row["base_cx"]) * zoom))
        by = int(round(float(row["base_cy"]) * zoom))
        cv2.drawMarker(vis, (bx, by), (0, 165, 255), cv2.MARKER_TRIANGLE_UP, 16, 2)

        for fc in state["foot_clicks"]:
            cv2.circle(vis, (int(round(fc[0] * zoom)), int(round(fc[1] * zoom))), 6, (255, 200, 0), -1, cv2.LINE_AA)
            cv2.circle(vis, (int(round(fc[0] * zoom)), int(round(fc[1] * zoom))), 7, (0, 0, 0), 1, cv2.LINE_AA)

        px = int(round(state["clicked"][0] * zoom))
        py = int(round(state["clicked"][1] * zoom))
        cv2.circle(vis, (px, py), 6, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, (px, py), 9, (255, 255, 255), 1, cv2.LINE_AA)

        im = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        state["tk_img"] = ImageTk.PhotoImage(im)
        canvas.delete("all")
        canvas.create_image(0, 0, anchor=tk.NW, image=state["tk_img"])

        mode_tag = "2-chan" if state["two_foot"] else "1-diem"
        done_tag = f" | đã lưu: {len(verified)}"
        lbl_info.configure(text=f"[{state['idx'] + 1}/{len(rows)}] {row['sample_id']} ({mode_tag}) | ({state['clicked'][0]:.1f}, {state['clicked'][1]:.1f}){done_tag}")

    def load_current() -> None:
        if state["idx"] >= len(rows):
            finish()
            return
        row = rows[state["idx"]]
        sid = row["sample_id"]
        state["rgb"] = read_image(Path(row["rgb_path"]))
        state["foot_clicks"] = []
        if sid in verified:
            state["clicked"] = [float(verified[sid]["foot_cx"]), float(verified[sid]["foot_cy"])]
        else:
            state["clicked"] = [float(row["foot_cx"]), float(row["foot_cy"])]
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
        else:
            state["clicked"] = [px, py]
        render()

    def toggle_mode() -> None:
        state["two_foot"] = bool(var_two.get())
        state["foot_clicks"] = []
        render()

    def save_and_next() -> None:
        row = rows[state["idx"]]
        updated = dict(row)
        updated["foot_cx"] = f"{state['clicked'][0]:.2f}"
        updated["foot_cy"] = f"{state['clicked'][1]:.2f}"
        updated["label_source"] = "manual_twofeet_verified" if state["two_foot"] else "manual_verified"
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
    root.protocol("WM_DELETE_WINDOW", finish)

    load_current()
    root.lift()
    root.attributes("-topmost", True)
    root.after(250, lambda: root.attributes("-topmost", False))
    root.mainloop()


if __name__ == "__main__":
    main()
