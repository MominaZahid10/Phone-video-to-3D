"""Image quality metrics for comparing renders with real photos.
LPIPS needs PyTorch and a pretrained network, so we compute it on Colab."""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(rendered, real):
    return float(peak_signal_noise_ratio(real, rendered, data_range=255))


def ssim(rendered, real):
    return float(structural_similarity(real, rendered, channel_axis=-1 if real.ndim == 3 else None, data_range=255))
