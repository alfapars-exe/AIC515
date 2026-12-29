"""domain.preprocessing.presets — hazır işlem hatları: ad → [(kategori, işlem, parametreler)]."""
from __future__ import annotations

from . import color, edge, frequency, histogram, morphology, noise, robustness, sharpen, threshold

PRESETS = {
    "— seçiniz —": [],
    "Belge ikilileştirme (gri → Gauss → Sauvola → açma)": [
        (color.CATEGORY, "Gri tonlama (luminance)", {}),
        (noise.CATEGORY, "Gauss filtre", {"p1": 3, "p2": 0.8}),
        (threshold.CATEGORY, "Sauvola (belge ikilileştirme)", {"p1": 25, "p2": 0.2}),
        (morphology.CATEGORY, "Açma", {"p1": 3, "p2": 1, "mode": "kare"}),
    ],
    "Frekans analizi (gri → FFT yüksek-geçiren D0=20)": [
        (color.CATEGORY, "Gri tonlama (luminance)", {}),
        (frequency.CATEGORY, "Gaussian filtre", {"p1": 20, "p2": 2, "mode": "yüksek-geçiren"}),
    ],
    "Kenar haritası (gri → Gauss → Canny → genişleme)": [
        (color.CATEGORY, "Gri tonlama (luminance)", {}),
        (noise.CATEGORY, "Gauss filtre", {"p1": 5, "p2": 1.0}),
        (edge.CATEGORY, "Canny", {"p1": 50, "p2": 150}),
        (morphology.CATEGORY, "Genişleme", {"p1": 3, "p2": 1, "mode": "kare"}),
    ],
    "Dayanıklılık probu: JPEG Q75": [(robustness.CATEGORY, "JPEG yeniden kodlama", {"p1": 75})],
    "Dayanıklılık probu: 0.75× yeniden ölçekleme": [(robustness.CATEGORY, "Yeniden ölçekleme (küçült→büyüt)", {"p1": 0.75})],
    "Dayanıklılık probu: Gauss blur σ=1": [(robustness.CATEGORY, "Gauss bulanıklık σ", {"p1": 1.0})],
    "Kontrast iyileştirme (CLAHE → unsharp)": [
        (histogram.CATEGORY, "CLAHE", {"p1": 2.0, "p2": 8}),
        (sharpen.CATEGORY, "Unsharp mask / high-boost", {"p1": 2.0, "p2": 1.0}),
    ],
}
