"""Plot the Sobel sharpness of every frame (Phase 4), from the CSV that
clean_frames.py writes. Dropped frames are shown in red.

Usage: python scripts/plot_sharpness.py data/clean_frames/room/sharpness_scores.csv
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = Path(sys.argv[1])
    rows = list(csv.DictReader(open(path)))
    scores = [float(r["sobel_sharpness"]) for r in rows]
    kept = [r["kept"] == "True" for r in rows]
    scene = path.parent.name

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.5))
    xs = range(len(scores))
    ax1.plot(xs, scores, color="0.6", lw=1)
    ax1.scatter([x for x, k in zip(xs, kept) if k], [s for s, k in zip(scores, kept) if k], s=10, label="kept")
    ax1.scatter([x for x, k in zip(xs, kept) if not k], [s for s, k in zip(scores, kept) if not k], s=14, c="red", label="dropped (blurry)")
    ax1.set_xlabel("frame")
    ax1.set_ylabel("Sobel sharpness")
    ax1.set_title(f"{scene}: sharpness per frame")
    ax1.legend()
    ax2.hist(scores, bins=30, color="0.5")
    ax2.set_xlabel("Sobel sharpness")
    ax2.set_ylabel("frames")
    ax2.set_title("distribution")
    fig.tight_layout()

    out = ROOT / "results/figures" / f"sharpness_{scene}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Kept {sum(kept)} of {len(kept)} frames. Saved {out}")


if __name__ == "__main__":
    main()
