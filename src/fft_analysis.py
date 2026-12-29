"""Frequency-domain analysis of rendered images.

Techniques used: filtering in the frequency domain (FFT), Gaussian low-pass filter.
Aliasing shows up as extra energy at high frequencies, so we measure that and
compare it before and after low-pass filtering.
"""
import cv2
import numpy as np


def magnitude_spectrum(gray):
    """Log magnitude of the centred 2D FFT, for plotting."""
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    return np.log1p(np.abs(f))


def high_freq_energy(gray, cutoff=0.25):
    """Fraction of spectral energy above `cutoff` (as a fraction of the Nyquist
    radius). Higher = more fine detail or aliasing."""
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    power = np.abs(f) ** 2
    h, w = gray.shape
    yy, xx = np.mgrid[-(h // 2):h - h // 2, -(w // 2):w - w // 2]
    radius = np.sqrt((yy / (h / 2)) ** 2 + (xx / (w / 2)) ** 2)
    return float(power[radius > cutoff].sum() / power.sum())


def gaussian_lowpass(gray, sigma_freq=0.3):
    """Gaussian low-pass filter applied in the frequency domain.
    `sigma_freq` is the filter width as a fraction of the Nyquist radius."""
    h, w = gray.shape
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    yy, xx = np.mgrid[-(h // 2):h - h // 2, -(w // 2):w - w // 2]
    r2 = (yy / (h / 2)) ** 2 + (xx / (w / 2)) ** 2
    filt = np.exp(-r2 / (2 * sigma_freq ** 2))
    out = np.real(np.fft.ifft2(np.fft.ifftshift(f * filt)))
    return np.clip(out, 0, 255).astype(np.uint8)


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
