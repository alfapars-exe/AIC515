"""infrastructure.features — klasik öznitelikler (kod/baselines/features_classical.py)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ..domain.ground_truth import bbox_of
from ..domain.imaging import to_rgb


class ClassicalFeatures:
    WINDOW = 256

    def __init__(self, code_dir):
        path = str(code_dir / "baselines")
        if path not in sys.path:
            sys.path.insert(0, path)
        try:
            import features_classical
            self._impl = features_classical
        except Exception:  # noqa: BLE001 — isteğe bağlı bileşen
            self._impl = None

    @property
    def available(self) -> bool:
        return self._impl is not None

    def table(self, image, mask) -> pd.DataFrame:
        """GT kutusunun (yoksa görüntünün) merkezindeki 256×256 pencerenin öznitelikleri."""
        if not self.available:
            return pd.DataFrame({"hata": ["baselines/features_classical.py bulunamadı"]})
        rgb = to_rgb(image)
        h, w = rgb.shape[:2]
        S = min(self.WINDOW, h, w)
        bb = bbox_of(mask) if (mask is not None and mask.shape == rgb.shape[:2]) else None
        cx, cy = ((bb[0] + bb[2]) // 2, (bb[1] + bb[3]) // 2) if bb else (w // 2, h // 2)
        x0, y0 = int(np.clip(cx - S // 2, 0, w - S)), int(np.clip(cy - S // 2, 0, h - S))
        f = self._impl.extract_features(rgb[y0:y0 + S, x0:x0 + S])
        df = pd.DataFrame({"öznitelik": self._impl.feature_names(), "değer": np.round(f, 5)})
        df.insert(0, "grup", df["öznitelik"].str.split("_").str[0])
        return df
