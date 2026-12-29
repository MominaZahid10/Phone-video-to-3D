"""Harris vs SIFT over many frame pairs of one scene (Phase 5).

Pairs frames that are `gap` apart (small gap = easy, large gap = harder), writes a
CSV with one row per pair and method, prints averages, and saves an example image
of the inlier matches for each method.

Usage: python scripts/batch_compare_features.py data/frames/room --gaps 1 5 10 --max-pairs 20
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import compare, draw_inliers  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--max-pairs", type=int, default=20, help="pairs per gap")
    ap.add_argument("--out", default=str(ROOT / "results"), help="results folder")
    args = ap.parse_args()

    frames = sorted(p for p in Path(args.frames_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    scene = Path(args.frames_dir).name
    metrics_dir, fig_dir = Path(args.out) / "metrics", Path(args.out) / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for gap in args.gaps:
        starts = list(range(0, len(frames) - gap))
        if len(starts) > args.max_pairs:
            starts = np.linspace(0, len(starts) - 1, args.max_pairs).astype(int).tolist()
        for i in starts:
            a, b = cv2.imread(str(frames[i])), cv2.imread(str(frames[i + gap]))
            for method in ("harris", "sift"):
                want_vis = gap == args.gaps[0] and i == starts[0]
                r = compare(a, b, method, return_matches=want_vis)
                if want_vis:
                    cv2.imwrite(str(fig_dir / f"matches_{scene}_{method}.jpg"), draw_inliers(a, b, r["vis"]))
                rows.append([scene, gap, frames[i].name, frames[i + gap].name, method,
                             r["keypoints"][0], r["matches"], r["inliers"], round(r["inlier_ratio"], 4)])

    out = metrics_dir / f"features_{scene}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "gap", "frame_a", "frame_b", "method", "keypoints_a", "matches", "inliers", "inlier_ratio"])
        w.writerows(rows)

    print(f"{'gap':>4} {'method':8} {'pairs':>5} {'avg matches':>12} {'avg inliers':>12} {'avg ratio':>10}")
    for gap in args.gaps:
        for method in ("harris", "sift"):
            sel = [r for r in rows if r[1] == gap and r[4] == method]
            if sel:
                print(f"{gap:>4} {method:8} {len(sel):>5} {np.mean([r[6] for r in sel]):>12.1f} "
                      f"{np.mean([r[7] for r in sel]):>12.1f} {np.mean([r[8] for r in sel]):>10.2f}")
    print(f"Saved {out} and example match images in {fig_dir}")


if __name__ == "__main__":
    main()
