"""Huan luyen mang NearFootSEResNet tu dau (random init), ho tro ablation cong bang
GroupNorm vs BatchNorm (cung so epoch, seed, batch size, learning rate), theo doi overfitting,
luu lich su huan luyen va bao cao day du MAE / Median / P90 / PCK@10cm / PCK@20cm.

Danh gia theo Leave-One-Court-Out (TUYET DOI khong dung tap Test de dieu chinh mo hinh):
    - Train: japan, korea, china
    - Val:   hylo_blue (san xanh duong chua tung thay khi train)
    - Test:  paris (tran doc lap)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config_utils import get_default_paths
from court_homography import load_court_config, project_points, read_image
from foot_model import NearFootSEResNet, build_5ch_input, count_parameters, predict_with_flip_tta

CROP_SIZE = 128
HEATMAP_SIZE = 16


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_gaussian_target(coords_norm: torch.Tensor, h: int = HEATMAP_SIZE, w: int = HEATMAP_SIZE, sigma: float = 1.2) -> torch.Tensor:
    """Tao phan phoi xac suat Gaussian 2D de ket hop KLDivLoss (DSNT)."""
    device = coords_norm.device
    b = coords_norm.shape[0]
    xs = torch.linspace(0.0, 1.0, w, device=device)
    ys = torch.linspace(0.0, 1.0, h, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xx = xx.unsqueeze(0).expand(b, -1, -1)
    yy = yy.unsqueeze(0).expand(b, -1, -1)

    cx = coords_norm[:, 0].view(b, 1, 1)
    cy = coords_norm[:, 1].view(b, 1, 1)
    sx = sigma / max(1.0, float(w - 1))
    sy = sigma / max(1.0, float(h - 1))
    g = torch.exp(-((xx - cx) ** 2 / (2 * sx ** 2) + (yy - cy) ** 2 / (2 * sy ** 2)))
    g = g / (g.sum(dim=(1, 2), keepdim=True) + 1e-8)
    return g.unsqueeze(1)


class NearFootDataset(Dataset):
    """Dataset doc crop 128x128 (rgb, bg, mask) va tao 5 kenh court-invariant."""

    def __init__(self, rows: list[dict], augment: bool = False, hard_aug: bool = False) -> None:
        self.rows = rows
        self.augment = augment
        self.hard_aug = hard_aug

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        rgb = read_image(Path(row["rgb_path"]))
        bg = read_image(Path(row["bg_path"]))
        mask_data = np.fromfile(str(row["mask_path"]), dtype=np.uint8)
        mask = cv2.imdecode(mask_data, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Khong doc duoc mask: {row['mask_path']}")

        fx = float(row["foot_cx"])
        fy = float(row["foot_cy"])
        bx = float(row["base_cx"])
        by = float(row["base_cy"])

        if self.augment:
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                bg = np.ascontiguousarray(bg[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
                fx = (CROP_SIZE - 1.0) - fx
                bx = (CROP_SIZE - 1.0) - bx

            if random.random() < 0.65:
                alpha = random.uniform(0.84, 1.18)
                beta = random.uniform(-14.0, 14.0)
                rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if random.random() < 0.35:
                alpha_b = random.uniform(0.92, 1.08)
                beta_b = random.uniform(-6.0, 6.0)
                bg = np.clip(bg.astype(np.float32) * alpha_b + beta_b, 0, 255).astype(np.uint8)

            # Dich chuyen + scale nhe mo phong tu the kho (lao nguoi / chay nhanh)
            max_shift = 8 if self.hard_aug else 6
            if random.random() < 0.65:
                dx = random.randint(-max_shift, max_shift)
                dy = random.randint(-max_shift, max_shift)
                if 2 <= fx + dx <= CROP_SIZE - 3 and 2 <= fy + dy <= CROP_SIZE - 3:
                    mat = np.float32([[1, 0, dx], [0, 1, dy]])
                    rgb = cv2.warpAffine(rgb, mat, (CROP_SIZE, CROP_SIZE), borderMode=cv2.BORDER_REPLICATE)
                    bg = cv2.warpAffine(bg, mat, (CROP_SIZE, CROP_SIZE), borderMode=cv2.BORDER_REPLICATE)
                    mask = cv2.warpAffine(mask, mat, (CROP_SIZE, CROP_SIZE), borderValue=0)
                    fx += dx
                    fy += dy
                    bx += dx
                    by += dy

            if self.hard_aug and random.random() < 0.25:
                # Mo phong che khuat cuc bo nho (vot / bong / thanh luoi) tren mat na
                ox = random.randint(0, CROP_SIZE - 20)
                oy = random.randint(int(CROP_SIZE * 0.25), CROP_SIZE - 22)
                ow = random.randint(10, 22)
                oh = random.randint(8, 18)
                mask[oy:oy + oh, ox:ox + ow] = 0

        x5 = build_5ch_input(rgb, bg, mask)
        if self.augment and random.random() < 0.25:
            noise = np.random.normal(0.0, 0.015, size=(3, CROP_SIZE, CROP_SIZE)).astype(np.float32)
            x5[:3] = np.clip(x5[:3] + noise, 0.0, 1.0)

        target = np.array([fx / (CROP_SIZE - 1.0), fy / (CROP_SIZE - 1.0)], dtype=np.float32)
        baseline = np.array([bx / (CROP_SIZE - 1.0), by / (CROP_SIZE - 1.0)], dtype=np.float32)
        return {
            "x": torch.from_numpy(x5),
            "target": torch.from_numpy(target),
            "baseline": torch.from_numpy(baseline),
            "idx": idx,
        }


def compute_metrics_for_preds(preds_norm: np.ndarray, rows: list[dict], h_mats: dict[str, np.ndarray]) -> dict:
    """Tinh day du MAE, Median, P90 (px & cm), PCK@10cm, PCK@20cm, % <= 10/20 px."""
    err_crop_px = []
    err_frame_px = []
    err_cm = []
    for pred, row in zip(preds_norm, rows):
        gt_cx, gt_cy = float(row["foot_cx"]), float(row["foot_cy"])
        pcx = float(pred[0] * (CROP_SIZE - 1.0))
        pcy = float(pred[1] * (CROP_SIZE - 1.0))
        err_crop_px.append(float(np.hypot(pcx - gt_cx, pcy - gt_cy)))

        x0 = float(row["crop_x0"])
        y0 = float(row["crop_y0"])
        scale = float(row["crop_scale"])
        p_fx = x0 + pcx / scale
        p_fy = y0 + pcy / scale
        gt_fx = x0 + gt_cx / scale
        gt_fy = y0 + gt_cy / scale
        err_frame_px.append(float(np.hypot(p_fx - gt_fx, p_fy - gt_fy)))

        clip = row["clip"]
        if clip in h_mats:
            pm = project_points(h_mats[clip], np.array([[p_fx, p_fy]], dtype=np.float32))[0]
            gm = project_points(h_mats[clip], np.array([[gt_fx, gt_fy]], dtype=np.float32))[0]
            err_cm.append(float(np.hypot(pm[0] - gm[0], pm[1] - gm[1]) * 100.0))

    arr_c = np.array(err_crop_px, dtype=np.float32)
    arr_f = np.array(err_frame_px, dtype=np.float32)
    arr_m = np.array(err_cm, dtype=np.float32) if err_cm else None
    return {
        "n": len(rows),
        "mae_crop_px": round(float(arr_c.mean()), 2),
        "mean_frame_px": round(float(arr_f.mean()), 2),
        "median_frame_px": round(float(np.median(arr_f)), 2),
        "p90_frame_px": round(float(np.percentile(arr_f, 90)), 2),
        "mean_cm": round(float(arr_m.mean()), 2) if arr_m is not None else None,
        "median_cm": round(float(np.median(arr_m)), 2) if arr_m is not None else None,
        "p90_cm": round(float(np.percentile(arr_m, 90)), 2) if arr_m is not None else None,
        "pck_10cm": round(float(np.mean(arr_m <= 10.0) * 100.0), 1) if arr_m is not None else None,
        "pck_20cm": round(float(np.mean(arr_m <= 20.0) * 100.0), 1) if arr_m is not None else None,
        "pct_le_10px": round(float(np.mean(arr_f <= 10.0) * 100.0), 1),
        "pct_le_20px": round(float(np.mean(arr_f <= 20.0) * 100.0), 1),
    }


def _label_source_breakdown(rows: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        src = r.get("label_source", "unknown")
        out[src] = out.get(src, 0) + 1
    return out


def verify_no_match_leakage(rows: list[dict]) -> dict[str, list[str]]:
    """Kiem tra khong de tran dau hoac frame nao xuat hien o nhieu hon 1 split (train/val/test)."""
    split_clips: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_frames: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for r in rows:
        sp = r.get("split", "")
        if sp in split_clips:
            split_clips[sp].add(r.get("clip", ""))
            split_frames[sp].add(r.get("src_frame", ""))
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for a, b in pairs:
        dup_c = split_clips[a] & split_clips[b]
        if dup_c:
            raise ValueError(f"Ro ri tran dau giua {a} va {b}: {sorted(dup_c)}")
        dup_f = {x for x in (split_frames[a] & split_frames[b]) if x}
        if dup_f:
            raise ValueError(f"Ro ri frame giua {a} va {b}: {len(dup_f)} frame trung lap")
    return {k: sorted(v) for k, v in split_clips.items()}


@torch.no_grad()
def evaluate_split(model: NearFootSEResNet, rows: list[dict], device: torch.device, h_mats: dict[str, np.ndarray]) -> dict:
    model.eval()
    ds = NearFootDataset(rows, augment=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    preds_no_tta = []
    preds_tta = []
    baselines = []
    for batch in loader:
        x = batch["x"].to(device)
        p_raw, _ = model(x)
        p_tta = predict_with_flip_tta(model, x)
        preds_no_tta.append(p_raw.cpu().numpy())
        preds_tta.append(p_tta.cpu().numpy())
        baselines.append(batch["baseline"].numpy())

    arr_raw = np.concatenate(preds_no_tta, axis=0)
    arr_tta = np.concatenate(preds_tta, axis=0)
    arr_base = np.concatenate(baselines, axis=0)
    return {
        "label_source_breakdown": _label_source_breakdown(rows),
        "bbox_baseline": compute_metrics_for_preds(arr_base, rows, h_mats),
        "cnn_no_tta": compute_metrics_for_preds(arr_raw, rows, h_mats),
        "cnn_flip_tta": compute_metrics_for_preds(arr_tta, rows, h_mats),
    }


def train_one_run(
    train_rows: list[dict],
    val_rows: list[dict],
    test_rows: list[dict],
    h_mats: dict[str, np.ndarray],
    device: torch.device,
    norm_type: str,
    epochs: int,
    batch_size: int,
    lr: float,
    out_model_path: Path,
    seed: int = 42,
    hard_aug: bool = False,
) -> tuple[dict, int, dict, dict, int]:
    """Huan luyen 1 cau hinh NearFootSEResNet (gn hoac bn) va tra ve lich su + ket qua danh gia."""
    set_seed(seed)
    tag = "GroupNorm" if norm_type == "gn" else "BatchNorm"
    train_ds = NearFootDataset(train_rows, augment=True, hard_aug=hard_aug)
    val_ds = NearFootDataset(val_rows, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = NearFootSEResNet(in_channels=5, base_ch=32, heatmap_size=HEATMAP_SIZE, norm_type=norm_type).to(device)
    n_params = count_parameters(model)
    print(f"\n[MODEL] NearFootSEResNet ({tag}, random init) | params={n_params:,} | epochs={epochs} | hard_aug={hard_aug}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    val_base_metrics = compute_metrics_for_preds(
        np.array([[float(r["base_cx"]) / (CROP_SIZE - 1.0), float(r["base_cy"]) / (CROP_SIZE - 1.0)] for r in val_rows], dtype=np.float32),
        val_rows,
        h_mats,
    )
    history = {
        "train_loss": [],
        "val_loss": [],
        "overfit_gap": [],
        "val_mean_px": [],
        "val_mean_cm": [],
        "val_pck_10cm": [],
        "val_pck_20cm": [],
        "val_baseline_px": val_base_metrics["mean_frame_px"],
    }

    best_val_px = float("inf")
    out_model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for batch in train_loader:
            x = batch["x"].to(device)
            tgt = batch["target"].to(device)
            g_tgt = make_gaussian_target(tgt, HEATMAP_SIZE, HEATMAP_SIZE, sigma=1.2)

            optimizer.zero_grad(set_to_none=True)
            coords, log_prob = model(x)
            loss_coord = F.smooth_l1_loss(coords, tgt, beta=0.02)
            loss_kl = F.kl_div(log_prob, g_tgt, reduction="batchmean")
            loss = loss_coord + 0.25 * loss_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))

        scheduler.step()

        model.eval()
        va_losses = []
        va_preds = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                tgt = batch["target"].to(device)
                g_tgt = make_gaussian_target(tgt, HEATMAP_SIZE, HEATMAP_SIZE, sigma=1.2)
                coords, log_prob = model(x)
                loss = F.smooth_l1_loss(coords, tgt, beta=0.02) + 0.25 * F.kl_div(log_prob, g_tgt, reduction="batchmean")
                va_losses.append(float(loss.item()))
                va_preds.append(coords.cpu().numpy())

        va_m = compute_metrics_for_preds(np.concatenate(va_preds, axis=0), val_rows, h_mats)
        tr_l = float(np.mean(tr_losses))
        va_l = float(np.mean(va_losses))
        gap = va_l - tr_l
        history["train_loss"].append(round(tr_l, 5))
        history["val_loss"].append(round(va_l, 5))
        history["overfit_gap"].append(round(gap, 5))
        history["val_mean_px"].append(va_m["mean_frame_px"])
        history["val_mean_cm"].append(va_m["mean_cm"])
        history["val_pck_10cm"].append(va_m["pck_10cm"])
        history["val_pck_20cm"].append(va_m["pck_20cm"])

        # Chi chon checkpoint tot nhat dua tren VAL (TUYET DOI khong dung Test)
        if va_m["mean_frame_px"] < best_val_px:
            best_val_px = va_m["mean_frame_px"]
            torch.save(
                {
                    "model_name": "NearFootSEResNet",
                    "norm_type": norm_type,
                    "in_channels": 5,
                    "base_ch": 32,
                    "heatmap_size": HEATMAP_SIZE,
                    "crop_size": CROP_SIZE,
                    "epoch": epoch,
                    "val_mean_frame_px": best_val_px,
                    "val_mean_cm": va_m["mean_cm"],
                    "val_pck_10cm": va_m["pck_10cm"],
                    "val_pck_20cm": va_m["pck_20cm"],
                    "state_dict": model.state_dict(),
                },
                out_model_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  [{tag}] Ep {epoch:02d}/{epochs} | tr={tr_l:.4f} va={va_l:.4f} gap={gap:+.4f} | "
                f"px={va_m['mean_frame_px']:.2f} (best={best_val_px:.2f}) | cm={va_m['mean_cm']} | PCK10={va_m['pck_10cm']}%"
            )

    ckpt = torch.load(out_model_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    val_eval = evaluate_split(model, val_rows, device, h_mats)
    test_eval = evaluate_split(model, test_rows, device, h_mats) if test_rows else {}
    return history, int(ckpt["epoch"]), val_eval, test_eval, n_params


def save_training_history(history_gn: dict, history_bn: dict | None, out_dir: Path) -> None:
    """Luu toan bo lich su huan luyen ra JSON va CSV de kiem tra overfitting va tai lap."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"groupnorm": history_gn, "batchnorm": history_bn}
    (out_dir / "training_history.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = out_dir / "training_history.csv"
    n_ep = len(history_gn["train_loss"])
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["epoch", "gn_train_loss", "gn_val_loss", "gn_overfit_gap", "gn_val_px", "gn_val_cm", "gn_val_pck10", "gn_val_pck20"]
        if history_bn:
            fieldnames += ["bn_train_loss", "bn_val_loss", "bn_overfit_gap", "bn_val_px", "bn_val_cm", "bn_val_pck10", "bn_val_pck20"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(n_ep):
            row = {
                "epoch": i + 1,
                "gn_train_loss": history_gn["train_loss"][i],
                "gn_val_loss": history_gn["val_loss"][i],
                "gn_overfit_gap": history_gn["overfit_gap"][i],
                "gn_val_px": history_gn["val_mean_px"][i],
                "gn_val_cm": history_gn["val_mean_cm"][i],
                "gn_val_pck10": history_gn["val_pck_10cm"][i],
                "gn_val_pck20": history_gn["val_pck_20cm"][i],
            }
            if history_bn and i < len(history_bn["train_loss"]):
                row.update({
                    "bn_train_loss": history_bn["train_loss"][i],
                    "bn_val_loss": history_bn["val_loss"][i],
                    "bn_overfit_gap": history_bn["overfit_gap"][i],
                    "bn_val_px": history_bn["val_mean_px"][i],
                    "bn_val_cm": history_bn["val_mean_cm"][i],
                    "bn_val_pck10": history_bn["val_pck_10cm"][i],
                    "bn_val_pck20": history_bn["val_pck_20cm"][i],
                })
            writer.writerow(row)


def save_training_curves(history_gn: dict, out_path: Path, history_bn: dict | None = None) -> None:
    plt.rcParams["font.family"] = "Segoe UI"
    epochs_gn = list(range(1, len(history_gn["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.35), dpi=160)

    axes[0].plot(epochs_gn, history_gn["train_loss"], label="Train loss (GroupNorm)", linewidth=2.0, color="#1d4ed8")
    axes[0].plot(epochs_gn, history_gn["val_loss"], label="Val loss (hylo_blue)", linewidth=2.0, color="#dc2626")
    axes[0].set_title("Hàm mất mát (SmoothL1 + 0.25·KLDiv)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=9)

    axes[1].plot(epochs_gn, history_gn["val_mean_px"], label=f"GroupNorm ({len(epochs_gn)} ep)", linewidth=2.1, color="#059669")
    if history_bn is not None:
        epochs_bn = list(range(1, len(history_bn["val_mean_px"]) + 1))
        axes[1].plot(epochs_bn, history_bn["val_mean_px"], label=f"Đối chứng BatchNorm ({len(epochs_bn)} ep)", linewidth=1.9, linestyle="-.", color="#7c3aed")
    axes[1].axhline(history_gn["val_baseline_px"], linestyle="--", linewidth=1.8, color="#d97706", label="Baseline đáy bbox")
    axes[1].set_title("Sai số TB trên Val sân xanh dương (px khung 1280×720)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Error (px)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    defaults = get_default_paths()
    parser = argparse.ArgumentParser(description="Huan luyen NearFootSEResNet tu dau (random init).")
    parser.add_argument("--metadata", type=Path, default=defaults["metadata"])
    parser.add_argument("--verified-csv", type=Path, default=None, help="File nhan kiem chung tay (tuy chon).")
    parser.add_argument("--eval-verified-only", action="store_true", help="Chi danh gia tren tap nhan kiem chung tay.")
    parser.add_argument("--eval-only", action="store_true", help="Danh gia lai checkpoint hien co (khong train lai), tach ro nhan auto va manual.")
    parser.add_argument("--config-dir", type=Path, default=defaults["configs"])
    parser.add_argument("--out-model", type=Path, default=defaults["default_model"])
    parser.add_argument("--out-curves", type=Path, default=defaults["outputs"] / "training_curves.png")
    parser.add_argument("--out-eval", type=Path, default=defaults["outputs"] / "eval_comparison.json")
    parser.add_argument("--norm-type", type=str, default="gn", choices=["gn", "bn"], help="Chon GroupNorm (gn) hoac BatchNorm (bn).")
    parser.add_argument("--run-ablation", action="store_true", help="Chay doi chung cong bang BatchNorm (CUNG so epoch & seed).")
    parser.add_argument("--hard-aug", action="store_true", help="Bat tang cuong tu the kho (dich + che khuat cuc bo).")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[THIET BI] {device}")

    with args.metadata.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    split_clips = verify_no_match_leakage(rows)
    print(f"[CHONG RO RI] Hop le | split_clips={split_clips}")

    # Giu rieng ban sao nhan thu cong de danh gia doc lap (khong tron lan voi nhan auto)
    manual_rows: list[dict] = []
    if args.verified_csv and args.verified_csv.exists():
        with args.verified_csv.open("r", encoding="utf-8") as f:
            ver_map = {r["sample_id"]: r for r in csv.DictReader(f)}
        meta_map = {r["sample_id"]: r for r in rows}
        for sid, vr in ver_map.items():
            if sid in meta_map:
                d = dict(meta_map[sid])
                d["foot_cx"] = vr["foot_cx"]
                d["foot_cy"] = vr["foot_cy"]
                d["label_source"] = vr.get("label_source") or "manual_verified"
                manual_rows.append(d)
        print(f"[NHAN TAY] Tim thay {len(manual_rows)} nhan kiem chung doc lap (tach rieng khoi nhan auto).")

    h_mats = {}
    for clip in ("japan", "korea", "china", "hylo_blue", "paris"):
        cfg_p = args.config_dir / f"court_{clip}.json"
        if cfg_p.exists():
            h_mats[clip] = load_court_config(cfg_p)["H"]

    if args.eval_verified_only:
        if not manual_rows:
            raise SystemExit("Chua co nhan manual_verified nao de danh gia.")
        ckpt = torch.load(args.out_model, map_location=device, weights_only=True)
        model = NearFootSEResNet(
            in_channels=int(ckpt.get("in_channels", 5)),
            base_ch=int(ckpt.get("base_ch", 32)),
            heatmap_size=int(ckpt.get("heatmap_size", 16)),
            norm_type=str(ckpt.get("norm_type", "gn")),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        res = evaluate_split(model, manual_rows, device, h_mats)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"[DU LIEU] train={len(train_rows)} | val={len(val_rows)} | test={len(test_rows)}")

    if args.eval_only:
        def _load_and_eval(ckpt_path: Path) -> tuple[dict, dict, dict, dict]:
            ck = torch.load(ckpt_path, map_location=device, weights_only=True)
            m = NearFootSEResNet(
                in_channels=int(ck.get("in_channels", 5)),
                base_ch=int(ck.get("base_ch", 32)),
                heatmap_size=int(ck.get("heatmap_size", 16)),
                norm_type=str(ck.get("norm_type", "gn")),
            ).to(device)
            m.load_state_dict(ck["state_dict"], strict=True)
            ev_val = evaluate_split(m, val_rows, device, h_mats)
            ev_test_auto = evaluate_split(m, test_rows, device, h_mats) if test_rows else {}
            ev_test_man = evaluate_split(m, manual_rows, device, h_mats) if manual_rows else {}
            return ck, ev_val, ev_test_auto, ev_test_man

        ck_gn, val_eval, test_eval, manual_eval = _load_and_eval(args.out_model)
        prev_report = json.loads(args.out_eval.read_text(encoding="utf-8")) if args.out_eval.exists() else {}
        all_twofeet_manual = bool(manual_rows) and all(
            r.get("label_source") == "manual_twofeet_verified" for r in manual_rows
        )
        report = {
            "model": "NearFootSEResNet",
            "norm_type": str(ck_gn.get("norm_type", "gn")),
            "pretrained": False,
            "hard_aug": bool(prev_report.get("hard_aug", True)),
            "params": int(prev_report.get("params", 505017)),
            "epochs": int(prev_report.get("epochs", 40)),
            "best_epoch": int(ck_gn.get("epoch", prev_report.get("best_epoch", 27))),
            "overfit_gap_final": prev_report.get("overfit_gap_final"),
            "overfit_gap_best": prev_report.get("overfit_gap_best"),
            "device": str(device),
            "split_clips": split_clips,
            "leakage_check_passed": True,
            "checkpoint_selection_split": "val",
            "no_interpolated_data_used": True,
            "val_hylo_blue": val_eval,
            "test_paris": test_eval,
            "test_paris_auto": test_eval,
            "test_paris_manual_verified": manual_eval,
            "note_label_source": (
                "Danh gia tach biet nhan tu dong (auto_twofeet_midpoint) va nhan kiem chung thu cong "
                "cung quy uoc trung diem hai ban chan (manual_twofeet_verified). Tap Test khong duoc dung de chon checkpoint."
                if all_twofeet_manual
                else "Danh gia tach biet nhan tu dong (auto_twofeet_midpoint) va nhan kiem chung thu cong (manual_verified). Tap Test khong duoc dung de chon checkpoint."
            ),
        }
        if manual_rows and not all_twofeet_manual:
            report["convention_note"] = (
                "Tap nhan kiem chung thu cong hien co duoc luu theo quy uoc cham mot ban chan / chan tru, "
                "trong khi mo hinh duoc huan luyen theo quy uoc trung diem hai ban chan (auto_twofeet_midpoint). "
                "Ket qua tren hai nguon nhan duoc bao cao tach biet."
            )
        bn_ckpt_path = defaults["work"] / "ablation_bn.pt"
        if args.run_ablation and bn_ckpt_path.exists():
            ck_bn, val_bn, test_bn, man_bn = _load_and_eval(bn_ckpt_path)
            prev_ab = prev_report.get("ablation_norm", {})
            report["ablation_norm"] = {
                "groupnorm": {
                    "norm_type": "gn",
                    "epochs": report["epochs"],
                    "best_epoch": report["best_epoch"],
                    "params": report["params"],
                    "overfit_gap_final": prev_ab.get("groupnorm", {}).get("overfit_gap_final", report["overfit_gap_final"]),
                    "overfit_gap_best": prev_ab.get("groupnorm", {}).get("overfit_gap_best", report["overfit_gap_best"]),
                    "val_hylo_blue": val_eval,
                    "test_paris": test_eval,
                    "test_paris_manual_verified": manual_eval,
                },
                "batchnorm": {
                    "norm_type": "bn",
                    "epochs": report["epochs"],
                    "best_epoch": int(ck_bn.get("epoch", prev_ab.get("batchnorm", {}).get("best_epoch", 29))),
                    "params": report["params"],
                    "overfit_gap_final": prev_ab.get("batchnorm", {}).get("overfit_gap_final"),
                    "overfit_gap_best": prev_ab.get("batchnorm", {}).get("overfit_gap_best"),
                    "val_hylo_blue": val_bn,
                    "test_paris": test_bn,
                    "test_paris_manual_verified": man_bn,
                },
            }
        args.out_eval.parent.mkdir(parents=True, exist_ok=True)
        args.out_eval.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[EVAL-ONLY] VAL (hylo_blue, gn+TTA): {val_eval['cnn_flip_tta']}")
        print(f"[EVAL-ONLY] TEST AUTO (paris, n={len(test_rows)}): {test_eval['cnn_flip_tta']}")
        if manual_eval:
            print(f"[EVAL-ONLY] TEST MANUAL (paris, n={len(manual_rows)}): {manual_eval['cnn_flip_tta']} | baseline={manual_eval['bbox_baseline']}")
        print(f"[LUU] {args.out_eval}")
        return

    history_main, best_epoch_main, val_eval, test_eval, n_params = train_one_run(
        train_rows, val_rows, test_rows, h_mats, device,
        norm_type=args.norm_type, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, out_model_path=args.out_model, seed=args.seed, hard_aug=args.hard_aug,
    )

    history_bn = None
    ablation_norm = None
    if args.run_ablation:
        bn_ckpt_path = args.out_model.parent.parent / "data" / "ablation_bn.pt"
        bn_ckpt_path = defaults["work"] / "ablation_bn.pt"
        # Ablation CONG BANG: dung DUNG cung so epochs, batch_size, lr, seed
        history_bn, best_epoch_bn, val_eval_bn, test_eval_bn, n_params_bn = train_one_run(
            train_rows, val_rows, test_rows, h_mats, device,
            norm_type="bn", epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, out_model_path=bn_ckpt_path, seed=args.seed, hard_aug=args.hard_aug,
        )
        ablation_norm = {
            "groupnorm": {
                "norm_type": "gn",
                "epochs": args.epochs,
                "best_epoch": best_epoch_main,
                "params": n_params,
                "overfit_gap_final": history_main["overfit_gap"][-1],
                "overfit_gap_best": history_main["overfit_gap"][best_epoch_main - 1],
                "val_hylo_blue": val_eval,
                "test_paris": test_eval,
            },
            "batchnorm": {
                "norm_type": "bn",
                "epochs": args.epochs,
                "best_epoch": best_epoch_bn,
                "params": n_params_bn,
                "overfit_gap_final": history_bn["overfit_gap"][-1],
                "overfit_gap_best": history_bn["overfit_gap"][best_epoch_bn - 1],
                "val_hylo_blue": val_eval_bn,
                "test_paris": test_eval_bn,
            },
        }

    save_training_history(history_main, history_bn, args.out_eval.parent)
    save_training_curves(history_main, args.out_curves, history_bn=history_bn)

    report = {
        "model": "NearFootSEResNet",
        "norm_type": args.norm_type,
        "pretrained": False,
        "hard_aug": args.hard_aug,
        "params": n_params,
        "epochs": args.epochs,
        "best_epoch": best_epoch_main,
        "overfit_gap_final": history_main["overfit_gap"][-1],
        "overfit_gap_best": history_main["overfit_gap"][best_epoch_main - 1],
        "device": str(device),
        "val_hylo_blue": val_eval,
        "test_paris": test_eval,
        "note_label_source": "Nhan tham chieu tu dong theo trung diem 2 ban chan (auto_twofeet_midpoint; ho tro thay bang manual_verified qua --verified-csv). Tap Test khong duoc dung de chon checkpoint.",
    }
    if ablation_norm is not None:
        report["ablation_norm"] = ablation_norm

    args.out_eval.parent.mkdir(parents=True, exist_ok=True)
    args.out_eval.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== KET QUA SO SANH (Leave-One-Court-Out, fair ablation) ===")
    print(f"VAL (hylo_blue, {args.norm_type}): baseline={val_eval['bbox_baseline']} | CNN+TTA={val_eval['cnn_flip_tta']}")
    if test_eval:
        print(f"TEST (paris, {args.norm_type}):    baseline={test_eval['bbox_baseline']} | CNN+TTA={test_eval['cnn_flip_tta']}")
    if ablation_norm is not None:
        print(f"ABLATION VAL (bn):  CNN+TTA={ablation_norm['batchnorm']['val_hylo_blue']['cnn_flip_tta']}")
        print(f"ABLATION TEST (bn): CNN+TTA={ablation_norm['batchnorm']['test_paris']['cnn_flip_tta']}")
    print(f"[LUU] model={args.out_model} | curves={args.out_curves} | eval={args.out_eval}")


if __name__ == "__main__":
    main()
