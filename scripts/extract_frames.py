"""Extract every N-th frame from a phone video.

Usage: python scripts/extract_frames.py VIDEO OUT_DIR [--every 5] [--max-side 1600]
"""
import argparse
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out_dir")
    ap.add_argument("--every", type=int, default=5, help="keep one frame out of every N")
    ap.add_argument("--max-side", type=int, default=1600, help="resize so the longest side is at most this")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.video}")

    i = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.every == 0:
            h, w = frame.shape[:2]
            scale = args.max_side / max(h, w)
            if scale < 1:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / f"frame_{saved:04d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
        i += 1
    cap.release()
    print(f"Read {i} frames, saved {saved} to {out}")


if __name__ == "__main__":
    main()
