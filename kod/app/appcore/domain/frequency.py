"""domain.frequency — frekans domeni yardımcıları (FFT süzgeçleri, spektrum, blok DCT, U-Net D2 kanalları)."""
from __future__ import annotations

import cv2
import numpy as np

from .imaging import to_u8


def _dist_grid(H, W):
    fy = np.fft.fftfreq(H)[:, None] * H
    fx = np.fft.fftfreq(W)[None, :] * W
    return np.sqrt(fy ** 2 + fx ** 2)  # fftshift'siz (merkez (0,0) köşede)


def freq_filter(gray_u8: np.ndarray, kind: str, d0: float, order: float = 2.0, highpass: bool = False):
    g = gray_u8.astype(np.float32)
    H, W = g.shape
    D = _dist_grid(H, W)
    if kind == "ideal":
        Hf = (D <= d0).astype(np.float32)
    elif kind == "gauss":
        Hf = np.exp(-(D ** 2) / (2.0 * d0 ** 2))
    else:  # butterworth
        Hf = 1.0 / (1.0 + (D / max(d0, 1e-6)) ** (2 * order))
    if highpass:
        Hf = 1.0 - Hf
    Fg = np.fft.fft2(g)
    out = np.real(np.fft.ifft2(Fg * Hf))
    return out


def project_freq_channels(rgb_u8: np.ndarray, d0: float = 20.0):
    """Projenin U-Net D2 varyantındaki 2 ek kanal: FFT Gaussian yüksek-geçiren (D0=20) + 3×3 Laplacian artığı,
    her biri örnek başına standartlaştırılır (common/data.py: freq_channels ile aynı tanım)."""
    g = (0.299 * rgb_u8[..., 0] + 0.587 * rgb_u8[..., 1] + 0.114 * rgb_u8[..., 2]).astype(np.float32) / 255.0
    hp = freq_filter((g * 255).astype(np.uint8), "gauss", d0, highpass=True) / 255.0
    lap = cv2.Laplacian(cv2.copyMakeBorder(g, 1, 1, 1, 1, cv2.BORDER_REPLICATE), cv2.CV_32F, ksize=1)[1:-1, 1:-1]
    out = []
    for c in (hp, lap):
        out.append((c - c.mean()) / (c.std() + 1e-6))
    return np.stack(out, axis=0).astype(np.float32)  # (2,H,W)


def fft_spectrum_image(gray_u8: np.ndarray):
    F_ = np.fft.fftshift(np.fft.fft2(gray_u8.astype(np.float32)))
    return to_u8(np.log1p(np.abs(F_)))


def block_dct_image(gray_u8: np.ndarray):
    g = gray_u8.astype(np.float32) - 128.0
    H, W = g.shape
    H8, W8 = H // 8 * 8, W // 8 * 8
    g = g[:H8, :W8]
    Dm = cv2.dct(np.eye(8, dtype=np.float32))
    blocks = g.reshape(H8 // 8, 8, W8 // 8, 8).transpose(0, 2, 1, 3)
    coef = Dm @ blocks @ Dm.T
    out = coef.transpose(0, 2, 1, 3).reshape(H8, W8)
    return to_u8(np.log1p(np.abs(out)))
