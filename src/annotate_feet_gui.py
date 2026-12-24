"""Cong cu GUI OpenCV de nhom tu cham tay kiem chung diem tiep dat giua 2 ban chan.

Phim tat:
    - Click trai: dat diem tiep dat moi (hoac sua nhan tu dong)
    - SPACE / ENTER: luu va qua anh tiep theo
    - b: quay lai anh truoc
    - s: bo qua anh nay
    - q / ESC: luu tam va thoat
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from config_utils import get_default_paths
from court_homography import read_image


def main() -> None:
    defaults = get_default_paths()
    parser = argparse.ArgumentParser(description="GUI cham tay kiem chung toa do ban chan tren crop 128x128.")
    parser.add_argument("--metadata", type=Path, default=defaults["metadata"])
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--out-csv", type=Path, default=defaults["verified_csv"])
    parser.add_argument("--zoom", type=int, default=4, help="He so phong dai crop 128x128.")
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

    zoom = max(2, args.zoom)
    win = "Cham tay diem giua 2 ban chan | SPACE: luu | b: lui | s: bo qua | q: thoat"
    clicked = [0.0, 0.0]

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked[0] = float(np.clip(x / zoom, 0.0, 127.0))
            clicked[1] = float(np.clip(y / zoom, 0.0, 127.0))

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    idx = 0
    while 0 <= idx < len(rows):
        row = rows[idx]
        sid = row["sample_id"]
        rgb = read_image(Path(row["rgb_path"]))
        if sid in verified:
            clicked[0] = float(verified[sid]["foot_cx"])
            clicked[1] = float(verified[sid]["foot_cy"])
        else:
            clicked[0] = float(row["foot_cx"])
            clicked[1] = float(row["foot_cy"])

        while True:
            vis = cv2.resize(rgb, (128 * zoom, 128 * zoom), interpolation=cv2.INTER_NEAREST)
            px, py = int(round(clicked[0] * zoom)), int(round(clicked[1] * zoom))
            bx, by = int(round(float(row["base_cx"]) * zoom)), int(round(float(row["base_cy"]) * zoom))

            cv2.drawMarker(vis, (bx, by), (0, 165, 255), cv2.MARKER_TRIANGLE_UP, 14, 2)
            cv2.circle(vis, (px, py), 6, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 9, (255, 255, 255), 1, cv2.LINE_AA)
            info = f"[{idx + 1}/{len(rows)}] {sid} ({row['clip']}) | ({clicked[0]:.1f}, {clicked[1]:.1f})"
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (15, 20, 28), -1)
            cv2.putText(vis, info, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(win, vis)

            key = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                idx = len(rows)
                break
            if key in (32, 13, 10):
                updated = dict(row)
                updated["foot_cx"] = f"{clicked[0]:.2f}"
                updated["foot_cy"] = f"{clicked[1]:.2f}"
                updated["label_source"] = "manual_verified"
                verified[sid] = updated
                idx += 1
                break
            if key == ord("s"):
                idx += 1
                break
            if key == ord("b"):
                idx = max(0, idx - 1)
                break
            if key in (ord("q"), 27):
                idx = len(rows)
                break

    cv2.destroyAllWindows()
    if verified:
        fieldnames = list(next(iter(verified.values())).keys())
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(verified.values())
        print(f"[OK] Da luu {len(verified)} nhan kiem chung -> {args.out_csv}")


if __name__ == "__main__":
    main()
