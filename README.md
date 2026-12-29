# 📱 ➜ 🏛️ From Phone Video to 3D

**Turning ordinary footage into 3D scenes you can fly through, and using classic image processing to make them better.**

![Fly-through of a 3D garden scene](images/garden.gif)

*This isn't a video of a garden. It's a 3D model, trained from photos and rendered from a moving virtual camera.*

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

## What we learned

- **How you film matters more than how long you train.** Our phone barely moved for much of the building video, so that model looks good from the filmed angles but its 3D shape is weak. The next step is to walk an arc around the building.
- **Good scores can hide problems.** The cleaned and raw models were scored on their own frames, so part of the cleaning gain may come from smoother test images.
- **No free lunch.** Smoothing helped when zoomed out, but hurt at full size.

## Try it

The quickest look is [the notebook](phone_video_to_3d.ipynb), which has the full pipeline and results.

To run it, copy this repo to a Google Drive folder named `phone-video-to-3d`, open the notebook in Google Colab with a T4 GPU, and start with the garden baseline (it downloads its own data). Our phone videos and trained models aren't included, so the building sections need your own footage and scene names.

## Built with

Python · PyTorch · gsplat · COLMAP · OpenCV · NumPy · Google Colab

Based on [3D Gaussian Splatting (Kerbl et al., 2023)](https://arxiv.org/abs/2308.04079), using the [gsplat](https://github.com/nerfstudio-project/gsplat) library. The garden scene is from the [Mip-NeRF 360 dataset](https://jonbarron.info/mipnerf360/).
