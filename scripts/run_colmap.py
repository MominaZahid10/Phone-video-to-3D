"""Run COLMAP (camera poses + sparse point cloud) on a folder of frames, on the laptop.

Writes the layout gsplat expects, into data/colmap/<name>/:
    images/      copy of the frames
    sparse/0/    cameras.bin, images.bin, points3D.bin
The Colab notebook restores these from Drive instead of running COLMAP itself.

Usage: python scripts/run_colmap.py data/frames/building building_raw [--step 4] [--sequential]
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import pycolmap

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("name")
    ap.add_argument("--step", type=int, default=4, help="use every Nth frame")
    ap.add_argument("--sequential", action="store_true", help="match each frame with its neighbours only (faster for many frames)")
    args = ap.parse_args()
    src, name = Path(args.src), args.name
    out = ROOT / "data/colmap" / name
    if (out / "sparse/0/images.bin").exists():
        print(f"{name}: already done")
        return
    shutil.rmtree(out, ignore_errors=True)
    images = out / "images"
    images.mkdir(parents=True)
    # every Nth frame: wider gaps between frames give COLMAP more depth to work with
    for p in sorted(src.glob("*.jpg"))[::args.step]:
        shutil.copy(p, images / p.name)
    total = len(list(images.glob("*.jpg")))

    work = out / "work"
    work.mkdir()
    db = work / "database.db"
    t0 = time.time()
    # fix the focal length (~900 px at 1280x720 for the iPhone main camera); the videos have
    # little sideways motion, so COLMAP cannot estimate it on its own
    ro = pycolmap.ImageReaderOptions()
    ro.camera_params = "900,640,360,0"
    pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.SINGLE,
                              camera_model="SIMPLE_RADIAL", reader_options=ro)
    print(f"{name}: features extracted ({time.time() - t0:.0f}s)")
    if args.sequential:
        pycolmap.match_sequential(db, pairing_options=pycolmap.SequentialPairingOptions(overlap=25))
    else:
        pycolmap.match_exhaustive(db)
    print(f"{name}: matching done ({time.time() - t0:.0f}s)")
    opts = pycolmap.IncrementalPipelineOptions()
    opts.mapper.init_min_tri_angle = 2      # phone videos have small baselines between frames
    opts.mapper.init_min_num_inliers = 50
    opts.ba_refine_focal_length = False
    opts.mapper.abs_pose_refine_focal_length = False
    opts.max_runtime_seconds = 1800
    models = pycolmap.incremental_mapping(db, images, work / "models", options=opts)
    if not models:
        raise SystemExit(f"{name}: COLMAP found no reconstruction")
    best = max(models.values(), key=lambda r: r.num_reg_images())
    (out / "sparse/0").mkdir(parents=True)
    best.write(out / "sparse/0")
    shutil.rmtree(work)
    print(f"{name}: {len(models)} model(s); best registered {best.num_reg_images()} of {total} frames, "
          f"{best.num_points3D()} 3D points, reprojection error {best.compute_mean_reprojection_error():.3f} px "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
