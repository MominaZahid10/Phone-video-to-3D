"""Clean a folder of frames: drop blurry ones (Sobel), denoise, equalize brightness.
Also writes sharpness_scores.csv for plotting.

Usage: python scripts/clean_frames.py IN_DIR OUT_DIR [--drop 0.15] [--no-denoise] [--no-equalize]
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess import clean_frame, select_sharp, sobel_sharpness  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--drop", type=float, default=0.15, help="fraction of blurriest frames to drop")
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--no-equalize", action="store_true")
    args = ap.parse_args()

    paths = sorted(p for p in Path(args.in_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise SystemExit(f"No images in {args.in_dir}")

    scores = [sobel_sharpness(cv2.imread(str(p))) for p in paths]
    keep = set(select_sharp(scores, args.drop))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sharpness_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "sobel_sharpness", "kept"])
        for i, (p, s) in enumerate(zip(paths, scores)):
            w.writerow([p.name, f"{s:.3f}", i in keep])

    for i, p in enumerate(paths):
        if i in keep:
            img = clean_frame(cv2.imread(str(p)), not args.no_denoise, not args.no_equalize)
            cv2.imwrite(str(out / p.name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"Kept {len(keep)} of {len(paths)} frames -> {out}")


if __name__ == "__main__":
    main()
