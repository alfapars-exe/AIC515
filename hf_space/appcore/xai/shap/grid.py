"""xai.shap.grid — orijinal görüntünün TAMAMINI tek hedef ve tek referansla açıklayan ızgara maskeli PartitionExplainer.

Neden ızgara? shap'ın piksel düzeyi `maskers.Image`'ı tam çözünürlükte çok yavaştır (ölçüm: 1296×750'de modelsiz 27 s, 3 MP'de 99 s
yalnız maske/ağaç maliyeti). Burada shap'a (gh, gw, 1) boyutlu bir gösterge görüntüsü verilir; her değerlendirmede gösterge en yakın
komşu ile tam çözünürlüğe taşınır ve görüntü = gösterge ? x : referans olarak kurulur. Toplamsallık kesindir:
E[f] + ΣSHAP = f(x), E[f] = f(referans görüntüsü).
"""
from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import NamedTuple

import cv2
import numpy as np

GRID_LONG = 192          # gösterge ızgarasının uzun kenarı (hücre boyutu = ceil(uzun kenar / 192) px)


class LRU:
    def __init__(self, n):
        self.n, self.d = n, OrderedDict()

    def get(self, k):
        v = self.d.get(k)
        if v is not None:
            self.d.move_to_end(k)
        return v

    def put(self, k, v):
        self.d[k] = v
        self.d.move_to_end(k)
        while len(self.d) > self.n:
            self.d.popitem(last=False)


def digest(a) -> bytes:
    """İçerik özeti: maskelenmemiş ya da tamamen referansa dönmüş pencereler yeniden hesaplanmaz."""
    return hashlib.blake2b(np.ascontiguousarray(a).data, digest_size=16).digest()


class Evaluator(ABC):
    """Görüntüler → hedef skoru; modelin gerçek çıktısıyla. forwards: önbellek sonrası gerçek ileri geçiş sayısı."""
    forwards = 0

    @abstractmethod
    def values(self, ims, target) -> list[float]: ...

    def value(self, im, target) -> float:
        return self.values([im], target)[0]


class GridExplanation(NamedTuple):
    values: np.ndarray       # (h, w) piksel başına SHAP
    fx: float
    base: float
    n_evals: int
    cell: int
    grid: tuple


def grid_explain(evaluator: Evaluator, target, x, ref, max_evals, batch_size=32, grid_long=GRID_LONG, cell=None) -> GridExplanation:
    """x, ref: (h, w, 3) uint8 — aynı koordinatlar. Hücre değerleri hücredeki piksel sayısına bölünerek dağıtılır → ΣSHAP korunur."""
    import shap
    h, w = x.shape[:2]
    cell = int(cell or max(2, math.ceil(max(h, w) / grid_long)))
    gh, gw = math.ceil(h / cell), math.ceil(w / cell)
    counter = {"n": 0}
    x = np.ascontiguousarray(x); ref = np.ascontiguousarray(ref)

    def upsample(g):
        return np.repeat(np.repeat(g, cell, 0), cell, 1)[:h, :w]

    def compose(ind):
        return np.where(upsample(ind.reshape(gh, gw) > 0.5)[..., None], x, ref)

    def f(indicators):
        indicators = np.asarray(indicators)
        counter["n"] += len(indicators)
        return np.asarray(evaluator.values([compose(ind) for ind in indicators], target), np.float64)[:, None]

    masker = shap.maskers.Image(np.zeros((gh, gw, 1), np.float32), (gh, gw, 1))
    ev = shap.PartitionExplainer(f, masker)(np.ones((1, gh, gw, 1), np.float32), max_evals=int(max_evals), batch_size=int(batch_size), silent=True)
    v = np.asarray(ev.values, dtype=np.float64).reshape(gh, gw)
    base = float(np.asarray(ev.base_values, dtype=np.float64).ravel()[0])
    ch = np.minimum(cell, h - np.arange(gh) * cell); cw = np.minimum(cell, w - np.arange(gw) * cell)
    return GridExplanation(upsample(v / np.outer(ch, cw)), float(evaluator.value(x, target)), base, counter["n"], cell, (gh, gw))


def to_original(m, H0, W0):
    """Hazırlanmış (ölçeklenmiş) koordinattaki piksel başına SHAP → orijinal; toplam korunur."""
    if m.shape == (H0, W0):
        return m
    tot = float(m.sum())
    r = cv2.resize(m.astype(np.float32), (W0, H0), interpolation=cv2.INTER_LINEAR).astype(np.float64)
    s = float(r.sum())
    return r * (tot / s) if abs(s) > 1e-12 else r * (m.size / r.size)


def cosine_weight(h, w, ramp=64):
    """Döşemeleri birleştirme ağırlığı (kenarlarda sönümlenir)."""
    def ramp1(n):
        a = np.ones(n, np.float64)
        k = min(ramp, n // 2)
        if k > 0:
            t = 0.5 - 0.5 * np.cos(np.pi * (np.arange(k) + 0.5) / k)
            a[:k] = t; a[n - k:] = t[::-1]
        return a
    return np.outer(ramp1(h), ramp1(w)) + 1e-6
