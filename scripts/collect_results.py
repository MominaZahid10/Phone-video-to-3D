"""Collect gsplat evaluation metrics from all runs into one table (Phases 2, 4, 7).

Reads every <results>/<run>/stats/*.json that gsplat wrote (skipping training stats),
keeps the last evaluation of each run, and writes results/metrics/all_runs.csv.

Usage: python scripts/collect_results.py [results_dir]
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def step_of(path):
    m = re.search(r"step(\d+)", path.name)
    return int(m.group(1)) if m else -1


def main():
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    rows = []
    for run in sorted(d for d in res.iterdir() if (d / "stats").is_dir()):
        evals = [p for p in (run / "stats").glob("*.json") if not p.name.startswith("train")]
        if not evals:
            continue
        last = max(evals, key=step_of)
        d = json.load(open(last))
        rows.append({"run": run.name, "step": step_of(last),
                     "psnr": d.get("psnr"), "ssim": d.get("ssim"), "lpips": d.get("lpips"),
                     "num_gaussians": d.get("num_GS")})
    if not rows:
        raise SystemExit(f"No gsplat stats found under {res}")

    out = ROOT / "results/metrics/all_runs.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fmt = lambda v, n: "-" if v is None else f"{v:.{n}f}"  # noqa: E731
    print(f"{'run':24} {'step':>6} {'PSNR':>7} {'SSIM':>6} {'LPIPS':>6} {'#Gaussians':>11}")
    for r in rows:
        print(f"{r['run']:24} {r['step']:>6} {fmt(r['psnr'], 2):>7} {fmt(r['ssim'], 3):>6} {fmt(r['lpips'], 3):>6} {str(r['num_gaussians'] or '-'):>11}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
