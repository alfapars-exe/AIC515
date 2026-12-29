"""infrastructure.gpu — GPU'da çalışan görevler.

ZeroGPU görevi ayrı bir süreçte koşar: bu yüzden işlevler modül düzeyindedir, yalnız numpy/ilkel argüman alır ve modellere
`bind()` ile bağlanan süreç geneli çalışma zamanı üzerinden erişir. Süreçteki tek paylaşılan durum budur.
"""
from __future__ import annotations

import numpy as np

from ..domain.entities import ComputeInfo, LocalizationPrediction
from ..domain.imaging import q_u8
from ..runtime import DEVICE, ZERO_GPU, gpu

_STORE = None


def bind(store):
    global _STORE
    _STORE = store


def store():
    if _STORE is None:
        raise RuntimeError("infrastructure.gpu.bind(store) çağrılmadı")
    return _STORE


def megapixels(img) -> float:
    return min(img.shape[0] * img.shape[1], 4096 * 4096) / 1e6


def _infer_seconds(localizers, classifiers, images, stride=112):
    mp = sum(megapixels(i) for i in images)
    return int(min(240, max(20, 8 + mp * sum(store().catalog.family_of(n).seconds_per_mp for n in [*localizers, *classifiers]))))


@gpu(duration=_infer_seconds)
def infer(localizers, classifiers, images, stride=112):
    """Tek GPU çağrısında birden çok görüntü × model. Haritalar 8 bit döner (ölçütler zaten 8 bit nicemlemeyle
    hesaplanır; ZeroGPU süreçler arası aktarımı 4× küçülür)."""
    out = []
    for img in images:
        res = {}
        for n in localizers:
            r = store().predict_map(n, img)
            r.probability = q_u8(r.probability); res[n] = r
        for n in classifiers:
            r = store().predict_patches(n, img, int(stride))
            r.heatmap = q_u8(r.heatmap); res[n] = r
        out.append(res)
    return out


class GpuInferenceEngine:
    """ports.InferenceEngine: GPU görevini çağırır, haritaları [0, 1] float'a çevirir."""

    compute = ComputeInfo(str(DEVICE), ZERO_GPU)

    def predict(self, localizers, classifiers, images, stride=112):
        raw = infer(list(localizers), list(classifiers), [np.ascontiguousarray(i) for i in images], int(stride))
        for res in raw:
            for r in res.values():
                field = "probability" if isinstance(r, LocalizationPrediction) else "heatmap"
                setattr(r, field, getattr(r, field).astype(np.float32) / 255.0)
        return raw
