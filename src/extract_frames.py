"""Cat anh dinh ky tu video cau long bang OpenCV.

Cach dung vi du:
    python src/extract_frames.py --video videos/train_japan.mp4 --out data/raw_frames/japan --interval 2.2 --max-frames 95
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def save_image(path: Path, image) -> None:
    """Luu anh an toan tren Windows (ho tro duong dan co dau)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError(f"Khong ma hoa duoc anh: {path}")
    path.write_bytes(buf.tobytes())


def extract_frames(
    video_path: Path,
    out_dir: Path,
    interval_sec: float = 2.5,
    max_frames: int = 100,
    start_sec: float = 0.0,
    prefix: str = "frame",
) -> int:
    """Doc tuan tu video va luu 1 frame sau moi `interval_sec` giay."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * interval_sec)))
    start_frame = max(0, int(round(fps * start_sec)))

    out_dir.mkdir(parents=True, exist_ok=True)
    frame_idx = 0
    saved = 0

    try:
        while saved < max_frames:
            if not cap.grab():
                break
            if frame_idx >= start_frame and (frame_idx - start_frame) % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                sec = frame_idx / fps
                out_path = out_dir / f"{prefix}_{saved:04d}_{sec:06.1f}s.jpg"
                save_image(out_path, frame)
                saved += 1
            frame_idx += 1
    finally:
        cap.release()

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Trich xuat anh dinh ky tu video cau long bang OpenCV.")
    parser.add_argument("--video", type=Path, required=True, help="Duong dan file video (.mp4).")
    parser.add_argument("--out", type=Path, required=True, help="Thu muc luu anh.")
    parser.add_argument("--interval", type=float, default=2.5, help="Khoang cach giua 2 anh (giay).")
    parser.add_argument("--max-frames", type=int, default=100, help="So anh toi da muon luu.")
    parser.add_argument("--start", type=float, default=0.0, help="Thoi diem bat dau (giay).")
    parser.add_argument("--prefix", type=str, default=None, help="Tien to ten file anh.")
    args = parser.parse_args()

    prefix = args.prefix or args.video.stem
    count = extract_frames(
        video_path=args.video,
        out_dir=args.out,
        interval_sec=args.interval,
        max_frames=args.max_frames,
        start_sec=args.start,
        prefix=prefix,
    )
    print(f"[OK] Da luu {count} anh tu {args.video.name} -> {args.out}")


if __name__ == "__main__":
    main()
