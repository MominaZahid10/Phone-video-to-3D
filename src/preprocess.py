"""Frame cleaning before Gaussian Splatting training.

Techniques used: Sobel edge detector, box / Gaussian / median filters,
histogram equalization (image enhancement).
"""
import cv2
import numpy as np


def sobel_sharpness(img):
    """Mean Sobel gradient magnitude. Blurry frames have weak edges, so a low score."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = gray.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.sqrt(gx ** 2 + gy ** 2)))


def denoise(img, median_ksize=3, gaussian_ksize=3, gaussian_sigma=0.8):
    """Median filter removes salt-and-pepper noise, then a light Gaussian blur
    smooths sensor noise. Kept small so we don't blur real detail."""
    out = cv2.medianBlur(img, median_ksize)
    if gaussian_ksize > 1:
        out = cv2.GaussianBlur(out, (gaussian_ksize, gaussian_ksize), gaussian_sigma)
    return out


def equalize_brightness(img, clip_limit=2.0, tile=8):
    """Histogram equalization on the lightness channel only (CLAHE), so
    colours don't shift. Makes exposure more consistent between frames."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def select_sharp(scores, drop_fraction=0.15):
    """Indices of frames to keep: drops the blurriest `drop_fraction`."""
    scores = np.asarray(scores)
    if len(scores) == 0 or drop_fraction <= 0:
        return list(range(len(scores)))
    threshold = np.quantile(scores, drop_fraction)
    return [i for i, s in enumerate(scores) if s >= threshold]


def clean_frame(img, denoise_on=True, equalize_on=True):
    out = img
    if denoise_on:
        out = denoise(out)
    if equalize_on:
        out = equalize_brightness(out)
    return out
