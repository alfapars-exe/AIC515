"""domain.preprocessing.frequency — frekans domeni (Hafta 4)."""
from __future__ import annotations

from ..frequency import block_dct_image, fft_spectrum_image, freq_filter, project_freq_channels
from ..imaging import clip_u8, to_gray, to_rgb, to_u8
from .registry import op

CATEGORY = "11 · Frekans domeni"


@op(CATEGORY, "FFT genlik spektrumu (log)")
def _fft(img, p1, p2, p3, mode):
    return fft_spectrum_image(to_gray(img)), "log|F(u,v)| (merkezlenmiş)"


for _kind, _label in (("ideal", "İdeal"), ("gauss", "Gaussian"), ("butterworth", "Butterworth")):
    def _mkf(kind):
        def _f(img, p1, p2, p3, mode):
            hp = mode == "yüksek-geçiren"
            out = freq_filter(to_gray(img), kind, float(p1), float(p2), highpass=hp)
            return (to_u8(out) if hp else clip_u8(out)), f"{kind} {mode} D0={p1:.0f}" + (f", n={int(p2)}" if kind == "butterworth" else "")
        return _f
    op(CATEGORY, f"{_label} filtre", [("D0", "D0 (kesim frekansı)", 1, 300, 1, 20), ("n", "n (Butterworth derecesi)", 1, 10, 1, 2)],
       modes=["alçak-geçiren", "yüksek-geçiren"])(_mkf(_kind))


@op(CATEGORY, "Projenin frekans kanalları (U-Net D2)", modes=["FFT yüksek-geçiren D0=20", "Laplacian artığı"],
    doc="common/data.py freq_channels: örnek başına standartlaştırılmış")
def _projfreq(img, p1, p2, p3, mode):
    ch = project_freq_channels(to_rgb(img))
    i = 0 if mode.startswith("FFT") else 1
    return clip_u8(ch[i] * 40 + 128), f"{mode} (z·40+128)"


@op(CATEGORY, "8×8 blok DCT görselleştirme")
def _dct(img, p1, p2, p3, mode):
    return block_dct_image(to_gray(img)), "log|DCT| 8×8 blok (JPEG/DTD ipucu; veri PNG olduğundan iz yok)"
