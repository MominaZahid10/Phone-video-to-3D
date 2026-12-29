# 📱 ➜ 🏛️ From Phone Video to 3D

**Turning ordinary footage into 3D scenes you can fly through, and using classic image processing to make them better.**

## The idea

3D Gaussian Splatting builds a scene out of millions of tiny, soft, coloured blobs. It looks amazing with sharp, carefully taken photos. Phone videos are shaky, noisy and blurry.

So this project asks: **can simple, classic image processing close some of that gap?**

## What we found

| Experiment | Result |
| --- | --- |
| 🧹 **Clean the video frames first** | Image quality score up by **1.5 dB**, with a **23% smaller** model |
| 🔍 **Smooth out jagged edges when zoomed out** | Up by **4 dB** at quarter size |
| 🎯 **Harris vs SIFT feature matching** | Harris found more matches on a building with sharp corners; SIFT was more reliable overall |

![Garden zoomed out: jagged edges compared with anti-aliased](images/zoom_compare.jpg)

## How it works

**Video → pick the sharpest frames → clean them up → work out where the camera was → train the 3D model → explore it**

## Try it

The quickest look is [the notebook](phone_video_to_3d.ipynb), which has the full pipeline and results.

To run it, copy this repo to a Google Drive folder named `phone-video-to-3d`, open the notebook in Google Colab with a T4 GPU, and start with the garden baseline (it downloads its own data). Our phone videos and trained models aren't included, so the building sections need your own footage and scene names.

## Next steps

- Film in a full arc around the building for stronger 3D shape.
- Score the cleaned and raw models on the same test frames, to confirm how much of the gain comes from cleaning.

## Built with

Python · PyTorch · gsplat · COLMAP · OpenCV · NumPy · Google Colab

Based on [3D Gaussian Splatting (Kerbl et al., 2023)](https://arxiv.org/abs/2308.04079), using the [gsplat](https://github.com/nerfstudio-project/gsplat) library. The garden scene is from the [Mip-NeRF 360 dataset](https://jonbarron.info/mipnerf360/).
