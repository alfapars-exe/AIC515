"""domain.entities — katmanlar arasında taşınan değer nesneleri."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Sample:
    """Veri seti örneği. meta sözlüğü rapor dosyalarına olduğu gibi yazılır."""
    key: str
    image: np.ndarray
    mask: Optional[np.ndarray]         # resmî GT (0/255) ya da None
    authentic: Optional[np.ndarray]    # yalnız aynı boyuttaysa
    meta: dict = field(default_factory=dict)


@dataclass
class LocalizationPrediction:
    """Piksel haritası üreten model çıktısı (U-Net, DeepLabV3+, YOLO)."""
    probability: np.ndarray            # (H, W) float32 [0, 1]; GPU sürecinden 8 bit gelir (bkz. infrastructure.gpu)
    n_windows: int
    seconds: float
    resized: bool = False
    n_boxes: Optional[int] = None      # yalnız kutu dedektörleri
    boxes: Optional[list] = None       # [(güven, [x0, y0, x1, y1])], en yüksek 10


@dataclass
class PatchPrediction:
    """Patch sınıflandırıcı çıktısı (ResNet-18)."""
    heatmap: np.ndarray
    scores: list                       # [(skor, y, x)]
    seconds: float


@dataclass
class DocumentInput:
    """Laboratuvar sekmelerinde yüklü belge: görüntü + isteğe bağlı GT maskesi ve authentic eş."""
    image: np.ndarray
    mask: Optional[np.ndarray] = None
    authentic: Optional[np.ndarray] = None


@dataclass(frozen=True)
class ComputeInfo:
    device: str
    zero_gpu: bool

    @property
    def label(self) -> str:
        return "ZeroGPU" if self.zero_gpu else self.device
