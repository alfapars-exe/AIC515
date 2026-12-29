"""domain.degradations — model girdisine uygulanan bozulmalar. Yeni bozulma: DEGRADATIONS'a bir Degradation eklemek yeterlidir."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from ..errors import InputError
from .imaging import clip_u8


@dataclass(frozen=True)
class Degradation:
    label: str
    fn: Callable
    identity: bool = False

    def apply(self, img):
        return self.fn(img)


def _jpeg(quality):
    def f(img):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return f


def _rescale(f_):
    def f(img):
        h, w = img.shape[:2]
        s = cv2.resize(img, (max(1, int(round(w * f_))), max(1, int(round(h * f_)))), interpolation=cv2.INTER_AREA)
        return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)
    return f


def _blur(img):
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def _noise(img):
    return clip_u8(img.astype(np.float32) + np.random.default_rng(0).normal(0, 5, img.shape))


def _clahe_lab(img):
    """Faz 3 tanımı: Lab L kanalı ('CLAHE' ön işleme adımı ise YCrCb Y kanalını kullanır)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _gray(img):
    return np.repeat(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)


DEGRADATIONS = (
    Degradation("Yok (ham PNG)", lambda img: img, identity=True),
    Degradation("JPEG Q75", _jpeg(75)),
    Degradation("JPEG Q50", _jpeg(50)),
    Degradation("0.75× yeniden ölçekleme", _rescale(0.75)),
    Degradation("0.5× yeniden ölçekleme", _rescale(0.5)),
    Degradation("Gauss bulanıklık σ=1", _blur),
    Degradation("Gauss gürültüsü σ=5", _noise),
    Degradation("CLAHE (L kanalı, Faz 3)", _clahe_lab),
    Degradation("Gri seviye (Faz 3)", _gray),
)
DEGRADATION_LABELS = [d.label for d in DEGRADATIONS]
_BY_LABEL = {d.label: d for d in DEGRADATIONS}


def get_degradation(label) -> Degradation:
    if not label:
        return DEGRADATIONS[0]
    if label not in _BY_LABEL:
        raise InputError(f"Bilinmeyen bozulma: {label!r}.")
    return _BY_LABEL[label]
