"""Cong cu duyet truc quan nhanh (1 phim bam) de xac minh doc lap ket qua Giai doan 1 va Giai doan 2
tren 48 khung hinh phan tang.

He thong chay thuc te Giai doan 1 (tach vung toan than Lab + mo rong lien thong) va Giai doan 2
(NearFootSEResNet Flip-TTA), ve khung du doan (do), vung crop (vang) va diem dat chan (xanh la)
kem o phong dai ben phai. Nguoi kiem duyet chi can bam 1 phim (1..6) cho tung anh:
    1: Dat (khung toan than + diem chan dung, hoac dung la khung khong co VDV san gan)
    2: Cat mat dau
    3: Cat mat chan
    4: Dinh nguoi choi khac / thua nen qua nhieu
    5: Bo sot VDV san gan (FN) hoac bat nham khung trong / vat the khac (FP)
    6: Khung on nhung diem dat chan lech ro
    b: Lui lai anh truoc | q / ESC: Luu va thoat
"""

from __future__ import annotations

import argparse
import csv
import json
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk

from build_near_dataset import (
    CROP_MARGIN_SCALE,
    CROP_SIZE,
    crop_square_with_pad,
    expand_full_body_player,
    extract_foreground_mask,
    find_near_player_blob,
    is_camera_cut,
)
from config_utils import get_default_paths
from court_homography import get_near_court_polygon_px, load_court_config, read_image, save_image
from foot_model import NearFootSEResNet, build_5ch_input, predict_with_flip_tta_with_conf

VERDICT_CHOICES = [
    ("1", "pass", "1. Đúng / Đạt chuẩn"),
    ("2", "head_clipped", "2. Cắt mất đầu"),
    ("3", "foot_clipped", "3. Cắt mất chân"),
    ("4", "other_player_or_excess_bg", "4. Dính người khác / thừa nền"),
    ("5", "miss_or_false_positive", "5. Bỏ sót VĐV (FN) hoặc Bắt nhầm (FP)"),
    ("6", "foot_point_off", "6. Khung ổn nhưng điểm chân lệch"),
]

AUDIT_FIELDS = [
    "eval_id",
    "frame_idx",
    "time_sec",
    "sample_bucket",
    "src_frame",
    "preview_img",
    "pred_detected",
    "pred_reason",
    "pred_bbox_x",
    "pred_bbox_y",
    "pred_bbox_w",
    "pred_bbox_h",
    "pred_foot_u",
    "pred_foot_v",
    "pred_conf",
    "verdict",
]


def _load_model(model_path: Path, device: torch.device) -> NearFootSEResNet:
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model = NearFootSEResNet(
        in_channels=int(ckpt.get("in_channels", 5)),
        base_ch=int(ckpt.get("base_ch", 32)),
        heatmap_size=int(ckpt.get("heatmap_size", 16)),
        norm_type=str(ckpt.get("norm_type", "gn")),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def prepare_audit_previews(
    manifest_csv: Path,
    court_cfg_path: Path,
    bg_path: Path,
    model_path: Path,
    out_csv: Path,
) -> list[dict]:
    """Chay thuc te Giai doan 1 + 2 tren 48 khung hinh va luu anh preview co ve khung + o phong dai."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(model_path, device)
    cfg = load_court_config(court_cfg_path)
    bg = read_image(bg_path)
    near_poly = get_near_court_polygon_px(cfg["H_inv"])
    h_mat = cfg["H"]

    existing: dict[str, str] = {}
    if out_csv.exists():
        with out_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("verdict"):
                    existing[r["eval_id"]] = r["verdict"]

    with manifest_csv.open("r", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))

    prev_dir = out_csv.parent / "audit_previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for r in manifest_rows:
        src_p = Path(r["src_frame"])
        frame = read_image(src_p)
        vis = frame.copy()
        crop_inset = np.full((220, 220, 3), 235, dtype=np.uint8)

        detected = False
        reason = "ok"
        bbox = None
        foot_u = foot_v = conf = None

        if is_camera_cut(frame, bg, near_poly):
            reason = "camera_cut"
        else:
            near_mask = extract_foreground_mask(frame, bg, near_poly)
            seed_bbox, reason = find_near_player_blob(near_mask, h_mat)
            if seed_bbox is not None:
                detected = True
                bbox, full_mask = expand_full_body_player(frame, bg, near_mask, seed_bbox, cfg["H_inv"])
                bx, by, bw, bh = bbox
                side = float(max(bw, bh) * CROP_MARGIN_SCALE)
                cx, cy = float(bx + bw * 0.5), float(by + bh * 0.52)
                rgb_crop, (x0, y0, scale) = crop_square_with_pad(frame, cx, cy, side, CROP_SIZE)
                bg_crop, _ = crop_square_with_pad(bg, cx, cy, side, CROP_SIZE)
                mask_crop, _ = crop_square_with_pad(full_mask, cx, cy, side, CROP_SIZE)

                x5 = build_5ch_input(rgb_crop, bg_crop, mask_crop)
                ten = torch.from_numpy(x5).unsqueeze(0).to(device)
                pred_t, conf_t = predict_with_flip_tta_with_conf(model, ten)
                p_norm = pred_t[0].cpu().numpy()
                conf = float(conf_t[0].item())
                fcx = float(p_norm[0] * (CROP_SIZE - 1.0))
                fcy = float(p_norm[1] * (CROP_SIZE - 1.0))
                foot_u = float(x0 + fcx / scale)
                foot_v = float(y0 + fcy / scale)

                # Ve vung crop (vang), khung toan than (do), diem chan (xanh la)
                cx0, cy0 = max(0, int(round(x0))), max(0, int(round(y0)))
                cx1, cy1 = min(vis.shape[1] - 1, int(round(x0 + side))), min(vis.shape[0] - 1, int(round(y0 + side)))
                cv2.rectangle(vis, (cx0, cy0), (cx1, cy1), (0, 215, 255), 2)
                cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (35, 35, 240), 3)
                cv2.circle(vis, (int(round(foot_u)), int(round(foot_v))), 7, (40, 230, 80), -1, cv2.LINE_AA)
                cv2.circle(vis, (int(round(foot_u)), int(round(foot_v))), 9, (255, 255, 255), 2, cv2.LINE_AA)

                # Tao o phong dai crop 220x220 co ve lai khung do & cham chan xanh
                crop_inset = cv2.resize(rgb_crop, (220, 220), interpolation=cv2.INTER_CUBIC)
                sc_in = 220.0 / float(CROP_SIZE)
                ibx0 = int(round((bx - x0) * scale * sc_in))
                iby0 = int(round((by - y0) * scale * sc_in))
                ibx1 = int(round((bx + bw - x0) * scale * sc_in))
                iby1 = int(round((by + bh - y0) * scale * sc_in))
                cv2.rectangle(crop_inset, (ibx0, iby0), (ibx1, iby1), (35, 35, 240), 2)
                cv2.circle(crop_inset, (int(round(fcx * sc_in)), int(round(fcy * sc_in))), 6, (40, 230, 80), -1, cv2.LINE_AA)
                cv2.circle(crop_inset, (int(round(fcx * sc_in)), int(round(fcy * sc_in))), 7, (255, 255, 255), 1, cv2.LINE_AA)

        if not detected:
            cv2.rectangle(vis, (24, 24), (620, 74), (20, 20, 20), -1)
            cv2.putText(vis, f"HE THONG BAO: KHONG CO VDV SAN GAN ({reason})", (38, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(crop_inset, "Khong co", (60, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 2, cv2.LINE_AA)
            cv2.putText(crop_inset, "VDV san gan", (45, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 2, cv2.LINE_AA)

        prev_path = prev_dir / f"{r['eval_id']}_preview.jpg"
        crop_path = prev_dir / f"{r['eval_id']}_inset.jpg"
        save_image(prev_path, vis)
        save_image(crop_path, crop_inset)

        records.append({
            "eval_id": r["eval_id"],
            "frame_idx": r["frame_idx"],
            "time_sec": r["time_sec"],
            "sample_bucket": r["sample_bucket"],
            "src_frame": r["src_frame"],
            "preview_img": str(prev_path),
            "pred_detected": "1" if detected else "0",
            "pred_reason": reason,
            "pred_bbox_x": str(bbox[0]) if bbox else "",
            "pred_bbox_y": str(bbox[1]) if bbox else "",
            "pred_bbox_w": str(bbox[2]) if bbox else "",
            "pred_bbox_h": str(bbox[3]) if bbox else "",
            "pred_foot_u": f"{foot_u:.2f}" if foot_u is not None else "",
            "pred_foot_v": f"{foot_v:.2f}" if foot_v is not None else "",
            "pred_conf": f"{conf:.3f}" if conf is not None else "",
            "verdict": existing.get(r["eval_id"], ""),
        })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=AUDIT_FIELDS)
        w.writeheader()
        w.writerows(records)
    return records


def save_audit_files(out_csv: Path, records: list[dict]) -> None:
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=AUDIT_FIELDS)
        w.writeheader()
        w.writerows(records)
    counts: dict[str, int] = {}
    for r in records:
        v = r.get("verdict") or "unreviewed"
        counts[v] = counts.get(v, 0) + 1
    payload = {
        "schema_version": "human_visual_audit_v1",
        "total_frames": len(records),
        "reviewed_frames": sum(1 for r in records if r.get("verdict")),
        "verdict_counts": counts,
        "records": records,
    }
    out_csv.with_suffix(".json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    defaults = get_default_paths()
    parser = argparse.ArgumentParser(description="GUI duyet nhanh 1 phim bam cho 48 anh kiem chung Giai doan 1 & 2.")
    parser.add_argument("--manifest", type=Path, default=defaults["work"] / "eval_gt" / "stage1_2_gt.csv")
    parser.add_argument("--court-config", type=Path, default=defaults["configs"] / "court_paris.json")
    parser.add_argument("--bg-image", type=Path, default=defaults["calib_verify"] / "bg_paris.jpg")
    parser.add_argument("--model", type=Path, default=defaults["default_model"])
    parser.add_argument("--out-csv", type=Path, default=defaults["work"] / "eval_gt" / "human_visual_audit_48.csv")
    parser.add_argument("--display-width", type=int, default=740)
    args = parser.parse_args()

    print("[CHUAN BI] Dang ve khung du doan va diem chan cho 48 anh kiem duyet...")
    records = prepare_audit_previews(args.manifest, args.court_config, args.bg_image, args.model, args.out_csv)
    save_audit_files(args.out_csv, records)
    print(f"[SAN SANG] Da chuan bi {len(records)} anh -> mo cua so duyet 1 phim bam.")

    disp_w = max(600, int(args.display_width))
    disp_h = int(round(disp_w * 9.0 / 16.0))

    start_idx = 0
    for i, r in enumerate(records):
        if not r.get("verdict"):
            start_idx = i
            break

    root = tk.Tk()
    root.title("Xác minh nhanh 48 khung hình (Bấm phím 1–6 hoặc click nút)")
    root.configure(bg="#f0f0f0")

    state = {"idx": start_idx, "tk_main": None, "tk_inset": None}

    lbl_top = tk.Label(root, text="", bg="#ffffff", fg="#111111", font=("Segoe UI", 10, "bold"), anchor="w", padx=12, pady=6)
    lbl_top.pack(fill=tk.X)

    lbl_sub = tk.Label(
        root,
        text="Khung ĐỎ = Giai đoạn 1 toàn thân | Khung VÀNG = vùng crop 128×128 | Chấm XANH LÁ = Giai đoạn 2 điểm chân | Bấm phím 1..6 để xác nhận và tự sang ảnh tiếp",
        bg="#f0f0f0",
        fg="#333333",
        font=("Segoe UI", 8),
        anchor="w",
        padx=12,
        pady=3,
    )
    lbl_sub.pack(fill=tk.X)

    body = tk.Frame(root, bg="#f0f0f0")
    body.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

    lbl_main = tk.Label(body, bg="#222222", width=disp_w, height=disp_h)
    lbl_main.pack(side=tk.LEFT)

    side = tk.Frame(body, bg="#f0f0f0", width=240)
    side.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))

    tk.Label(side, text="Phóng đại vùng crop & bàn chân:", bg="#f0f0f0", fg="#111111", font=("Segoe UI", 8, "bold")).pack(anchor="w")
    lbl_inset = tk.Label(side, bg="#222222", width=220, height=220)
    lbl_inset.pack(pady=(2, 8))

    lbl_cur_verdict = tk.Label(side, text="", bg="#ffffff", fg="#111111", font=("Segoe UI", 9, "bold"), relief="solid", borderwidth=1, padx=6, pady=4, wraplength=215, justify=tk.LEFT)
    lbl_cur_verdict.pack(fill=tk.X, pady=(0, 8))

    btn_frame = tk.Frame(side, bg="#f0f0f0")
    btn_frame.pack(fill=tk.X)

    def render() -> None:
        if state["idx"] >= len(records):
            finish()
            return
        r = records[state["idx"]]
        prev_p = Path(r["preview_img"])
        inset_p = prev_p.with_name(f"{r['eval_id']}_inset.jpg")

        im_m = Image.open(prev_p).convert("RGB").resize((disp_w, disp_h), Image.Resampling.LANCZOS)
        state["tk_main"] = ImageTk.PhotoImage(im_m)
        lbl_main.configure(image=state["tk_main"])

        if inset_p.exists():
            im_i = Image.open(inset_p).convert("RGB").resize((220, 220), Image.Resampling.NEAREST)
            state["tk_inset"] = ImageTk.PhotoImage(im_i)
            lbl_inset.configure(image=state["tk_inset"])

        done_n = sum(1 for x in records if x.get("verdict"))
        det_txt = "PHÁT HIỆN VĐV" if r["pred_detected"] == "1" else f"KHÔNG CÓ VĐV ({r['pred_reason']})"
        lbl_top.configure(
            text=f"[{state['idx'] + 1}/{len(records)}] {r['eval_id']} (t={r['time_sec']}s, nhóm={r['sample_bucket']}) | {det_txt} | Đã duyệt: {done_n}/{len(records)}"
        )
        v_cur = r.get("verdict") or "Chưa duyệt"
        lbl_cur_verdict.configure(text=f"Trạng thái ảnh này:\n{v_cur}")

    def set_verdict(code: str) -> None:
        if state["idx"] >= len(records):
            return
        records[state["idx"]]["verdict"] = code
        save_audit_files(args.out_csv, records)
        state["idx"] += 1
        render()

    def go_prev() -> None:
        state["idx"] = max(0, state["idx"] - 1)
        render()

    def finish() -> None:
        save_audit_files(args.out_csv, records)
        done_n = sum(1 for x in records if x.get("verdict"))
        print(f"[OK] Da luu {done_n}/{len(records)} anh kiem duyet -> {args.out_csv}")
        root.destroy()

    for key_ch, v_code, label_txt in VERDICT_CHOICES:
        ttk.Button(btn_frame, text=label_txt, command=lambda c=v_code: set_verdict(c)).pack(fill=tk.X, pady=2)
        root.bind(key_ch, lambda _e, c=v_code: set_verdict(c))

    nav = tk.Frame(root, bg="#f0f0f0")
    nav.pack(fill=tk.X, padx=10, pady=(0, 8))
    ttk.Button(nav, text="Lùi lại (b)", command=go_prev).pack(side=tk.LEFT, padx=3)
    ttk.Button(nav, text="Lưu & Thoát (q)", command=finish).pack(side=tk.RIGHT, padx=3)

    root.bind("b", lambda _e: go_prev())
    root.bind("q", lambda _e: finish())
    root.bind("<Escape>", lambda _e: finish())
    root.protocol("WM_DELETE_WINDOW", finish)

    render()
    root.lift()
    root.attributes("-topmost", True)
    root.after(250, lambda: root.attributes("-topmost", False))
    root.mainloop()


if __name__ == "__main__":
    main()
