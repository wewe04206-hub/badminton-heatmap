"""Tien ich cau hinh da nen tang (khong ghi cung duong dan may ca nhan).

Ho tro bien moi truong `BADMINTON_WORK_DIR` neu nguoi dung muon luu du lieu tho / dataset
o o dia khac; neu khong dat se mac dinh dung thu muc `<project>/data/`.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import cv2
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_work_dir() -> Path:
    """Tra ve thu muc lam viec chua du lieu trung gian (portable)."""
    env = os.environ.get("BADMINTON_WORK_DIR", "").strip()
    if env:
        return Path(env)
    return PROJECT_ROOT / "data"


def get_default_paths() -> dict[str, Path]:
    """Tap hop cac duong dan mac dinh tuong doi theo PROJECT_ROOT hoac BADMINTON_WORK_DIR."""
    work = get_work_dir()
    return {
        "root": PROJECT_ROOT,
        "work": work,
        "raw_frames": work / "raw_frames",
        "calib_verify": work / "calib_verify",
        "near_dataset": work / "near_dataset",
        "metadata": work / "near_dataset" / "metadata.csv",
        "verified_csv": work / "near_dataset" / "verified_labels.csv",
        "configs": PROJECT_ROOT / "configs",
        "models": PROJECT_ROOT / "models",
        "default_model": PROJECT_ROOT / "models" / "near_foot_cnn.pt",
        "outputs": PROJECT_ROOT / "outputs",
        "docs": PROJECT_ROOT / "docs",
    }


def get_video_config_path(config_dir: Path, video_path: Path) -> Path:
    """Duong dan file JSON hieu chuan rieng cho tung video."""
    stem = video_path.stem.strip().replace(" ", "_")
    return config_dir / f"court_{stem}.json"


def find_ffmpeg() -> Path | None:
    """Tim ffmpeg qua PATH he thong truoc, sau do moi do cac thu muc cai dat pho bien."""
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)

    candidates = []
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            winget_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
            if winget_root.exists():
                candidates.extend(winget_root.glob("Gyan.FFmpeg*/ffmpeg-*/bin/ffmpeg.exe"))
        candidates.extend([
            Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
            Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
        ])
    else:
        candidates.extend([Path("/usr/bin/ffmpeg"), Path("/usr/local/bin/ffmpeg"), Path("/opt/homebrew/bin/ffmpeg")])

    for c in candidates:
        if c.exists():
            return c
    return None


def find_font(bold: bool = False) -> str | None:
    """Tim font ho tro tieng Viet tot tren Windows, Linux va macOS."""
    if bold:
        candidates = [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
        ]
    else:
        candidates = [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/Library/Fonts/Arial.ttf",
        ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def check_video_file(video_path: Path) -> dict:
    """Kiem tra file video dau vao (ton tai, mo duoc, fps, do phan giai, thoi luong, codec)."""
    if not video_path or not Path(video_path).exists():
        return {"ok": False, "error": f"Khong tim thay file video: {video_path}"}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"ok": False, "error": f"Khong mo duoc video (codec khong ho tro hoac file loi): {video_path}"}

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        codec = "".join(chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ") or "unknown"
        duration_sec = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
        ok_read, _ = cap.read()
        if not ok_read:
            return {"ok": False, "error": "Mo duoc container nhung khong doc duoc frame dau tien."}
    finally:
        cap.release()

    warnings = []
    if fps <= 0:
        warnings.append("Khong xac dinh duoc FPS chinh xac (se tam dung 30.0 FPS).")
    if width < 640 or height < 360:
        warnings.append(f"Do phan giai thap ({width}x{height}), co the anh huong do chinh xac ban chan.")
    return {
        "ok": True,
        "path": str(video_path),
        "name": Path(video_path).name,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "duration_sec": round(duration_sec, 2),
        "codec": codec,
        "warnings": warnings,
        "error": None,
    }


def check_model_file(model_path: Path) -> dict:
    """Kiem tra checkpoint PyTorch NearFootSEResNet va thong tin thiet bi CPU/GPU."""
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if not model_path or not Path(model_path).exists():
        return {"ok": False, "device": device_name, "error": f"Khong tim thay file model: {model_path}"}
    try:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        return {"ok": False, "device": device_name, "error": f"Loi nap file model: {exc}"}

    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        return {"ok": False, "device": device_name, "error": "File checkpoint thieu khoa 'state_dict'."}

    n_tensors = len(ckpt["state_dict"])
    size_mb = round(Path(model_path).stat().st_size / (1024 * 1024), 2)
    return {
        "ok": True,
        "path": str(model_path),
        "name": Path(model_path).name,
        "model_name": str(ckpt.get("model_name", "NearFootSEResNet")),
        "norm_type": str(ckpt.get("norm_type", "gn")),
        "in_channels": int(ckpt.get("in_channels", 5)),
        "base_ch": int(ckpt.get("base_ch", 32)),
        "heatmap_size": int(ckpt.get("heatmap_size", 16)),
        "epoch": ckpt.get("epoch"),
        "size_mb": size_mb,
        "num_tensors": n_tensors,
        "device": device_name,
        "error": None,
    }
