"""Compare our Harris detector with SIFT on two frames.

Usage: python scripts/compare_features.py FRAME1 FRAME2
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import compare  # noqa: E402


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a, b = cv2.imread(sys.argv[1]), cv2.imread(sys.argv[2])
    if a is None or b is None:
        raise SystemExit("Could not read one of the images")
    print(f"{'method':8} {'keypoints':>14} {'matches':>8} {'inliers':>8} {'ratio':>6}")
    for method in ("harris", "sift"):
        r = compare(a, b, method)
        kp = f"{r['keypoints'][0]}/{r['keypoints'][1]}"
        print(f"{r['method']:8} {kp:>14} {r['matches']:>8} {r['inliers']:>8} {r['inlier_ratio']:>6.2f}")


if __name__ == "__main__":
    main()
