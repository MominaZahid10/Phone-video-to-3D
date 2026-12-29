"""Aliasing analysis of renders at different zoom levels (Phase 6).

Each run folder looks like the one the Colab notebook makes:
    <run>/gt/view_0.png              real photo at 1x
    <run>/scale_0.25/view_0.png      render at 0.25x resolution
    <run>/scale_1.0/view_0.png ...

For every render we measure:
  - high-frequency energy of its FFT (aliasing raises it)
  - PSNR / SSIM against the real photo resized to the same size (INTER_AREA, a proper
    low-passed reference)
  - the same after our own Gaussian low-pass filter in the frequency domain
and save a CSV, a bar chart and a grid of FFT spectra.

Usage: python scripts/fft_zoom_analysis.py RUN_DIR [RUN_DIR ...] --out results/fft
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fft_analysis import gaussian_lowpass, high_freq_energy, magnitude_spectrum, to_gray  # noqa: E402
from src.metrics import psnr, ssim  # noqa: E402


def scale_dirs(run):
    dirs = [d for d in Path(run).iterdir() if d.is_dir() and d.name.startswith("scale_")]
    return sorted(dirs, key=lambda d: float(d.name.split("_", 1)[1]))


def lowpass_color(img, sigma):
    return np.dstack([gaussian_lowpass(img[..., c], sigma) for c in range(3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/fft")
    ap.add_argument("--sigma", type=float, default=0.5, help="low-pass width, fraction of Nyquist")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for run in args.runs:
        run = Path(run)
        for sd in scale_dirs(run):
            scale = float(sd.name.split("_", 1)[1])
            for p in sorted(sd.glob("*.png")):
                render = cv2.imread(str(p))
                gt_full = cv2.imread(str(run / "gt" / p.name))
                h, w = render.shape[:2]
                interp = cv2.INTER_AREA if scale <= 1 else cv2.INTER_CUBIC
                gt = cv2.resize(gt_full, (w, h), interpolation=interp)
                filtered = lowpass_color(render, args.sigma)
                rows.append({
                    "run": run.name, "scale": scale, "view": p.stem,
                    "hf_energy": high_freq_energy(to_gray(render)),
                    "hf_energy_gt": high_freq_energy(to_gray(gt)),
                    "psnr": psnr(render, gt), "ssim": ssim(render, gt),
                    "psnr_lowpass": psnr(filtered, gt), "ssim_lowpass": ssim(filtered, gt),
                })

    if not rows:
        raise SystemExit("No renders found. Expected <run>/scale_*/view_*.png and <run>/gt/view_*.png")

    with open(out / "zoom_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    runs = list(dict.fromkeys(r["run"] for r in rows))
    scales = sorted({r["scale"] for r in rows})
    print(f"{'run':22} {'scale':>5} {'HF':>7} {'HF gt':>7} {'PSNR':>6} {'SSIM':>6} {'PSNR lp':>8} {'SSIM lp':>8}")
    summary = {}
    for run in runs:
        for s in scales:
            sel = [r for r in rows if r["run"] == run and r["scale"] == s]
            if not sel:
                continue
            m = {k: float(np.mean([r[k] for r in sel])) for k in ("hf_energy", "hf_energy_gt", "psnr", "ssim", "psnr_lowpass", "ssim_lowpass")}
            summary[(run, s)] = m
            print(f"{run:22} {s:>5} {m['hf_energy']:>7.4f} {m['hf_energy_gt']:>7.4f} {m['psnr']:>6.2f} {m['ssim']:>6.3f} {m['psnr_lowpass']:>8.2f} {m['ssim_lowpass']:>8.3f}")

    # Bar chart: high-frequency energy per scale and run, with the real photo as reference
    fig, ax = plt.subplots(figsize=(7, 3.5))
    width = 0.8 / (len(runs) + 1)
    x = np.arange(len(scales))
    for i, run in enumerate(runs):
        ax.bar(x + i * width, [summary.get((run, s), {}).get("hf_energy", 0) for s in scales], width, label=run)
    ax.bar(x + len(runs) * width, [summary.get((runs[0], s), {}).get("hf_energy_gt", 0) for s in scales], width, label="real photo", color="0.6")
    ax.set_xticks(x + width * len(runs) / 2)
    ax.set_xticklabels([f"{s}x" for s in scales])
    ax.set_xlabel("render resolution (zoom)")
    ax.set_ylabel("high-frequency energy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "hf_energy.png", dpi=150)

    # Grid of FFT spectra for the first view
    view = sorted({r["view"] for r in rows})[0]
    fig, axes = plt.subplots(len(runs), len(scales), figsize=(3 * len(scales), 3 * len(runs)), squeeze=False)
    for i, run in enumerate(runs):
        for j, s in enumerate(scales):
            ax = axes[i][j]
            p = Path(next(r for r in args.runs if Path(r).name == run)) / f"scale_{s}" / f"{view}.png"
            if p.exists():
                ax.imshow(magnitude_spectrum(to_gray(cv2.imread(str(p)))), cmap="gray")
            ax.set_title(f"{run} {s}x", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "spectra.png", dpi=150)
    print(f"Saved {out / 'zoom_metrics.csv'}, {out / 'hf_energy.png'}, {out / 'spectra.png'}")


if __name__ == "__main__":
    main()
