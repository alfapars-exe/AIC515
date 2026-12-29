"""xai.shap.session — açıklanacak görüntünün kaynağı ve tahmin aşamasının sonucu."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ...domain.imaging import to_gray, to_rgb
from ...errors import InputError

SOURCE_INPUT, SOURCE_PIPELINE = "Girdi sekmesi (orijinal)", "Ön işleme pipeline çıktısı"
SOURCE_SIMULATION, SOURCE_UPLOAD = "Son simülasyon girdisi", "Yeni yükleme"
SOURCES = [SOURCE_INPUT, SOURCE_PIPELINE, SOURCE_SIMULATION, SOURCE_UPLOAD]


@dataclass
class SourceImages:
    """Sekmelerdeki görüntüler (hangisi yüklüyse)."""
    original: Optional[np.ndarray] = None
    current: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    authentic: Optional[np.ndarray] = None
    simulation: Optional[dict] = None
    upload: Optional[np.ndarray] = None
    upload_authentic: Optional[np.ndarray] = None
    upload_gt: Optional[np.ndarray] = None


@dataclass
class ExplanationSession:
    rgb: np.ndarray
    auth: Optional[np.ndarray]
    gt: Optional[np.ndarray]
    desc: str
    models: list = field(default_factory=list)
    preds: dict = field(default_factory=dict)       # {model: LocalizationPrediction | PatchPrediction}


def open_session(source, im: SourceImages) -> ExplanationSession:
    note = []
    if source == SOURCE_INPUT:
        rgb, a, g, desc = im.original, im.authentic, im.mask, SOURCE_INPUT
    elif source == SOURCE_PIPELINE:
        rgb, a, g, desc = im.current, im.authentic, im.mask, SOURCE_PIPELINE
        if rgb is not None and im.original is not None and rgb is not im.original:
            note.append("referans authentic eş işlenmemiş haliyle kullanılır")
    elif source == SOURCE_SIMULATION:
        sim = im.simulation
        if not sim:
            raise InputError("Henüz simülasyon çalıştırılmadı (sekme 0).")
        rgb, a, g, desc = sim.get("inp"), sim.get("auth"), sim.get("mask"), f"{SOURCE_SIMULATION} ({sim.get('key')})"
    else:
        rgb, a, g, desc = im.upload, im.upload_authentic, im.upload_gt, SOURCE_UPLOAD
    if rgb is None:
        raise InputError("Görüntü yok: Girdi sekmesinden yükleyin, Simülasyon'dan aktarın ya da 'Yeni yükleme' ile ekleyin.")
    rgb = np.ascontiguousarray(to_rgb(rgb).astype(np.uint8))
    if a is not None:
        a = np.ascontiguousarray(to_rgb(a).astype(np.uint8))
        if a.shape != rgb.shape:
            note.append("authentic eş farklı boyutta → kullanılmadı"); a = None
        elif np.array_equal(a, rgb):
            note.append("girdi authentic eşin kendisi → referans olarak kullanılmadı"); a = None
    if g is not None:
        g = to_gray(g) if g.ndim == 3 else g
        if g.shape != rgb.shape[:2]:
            note.append("GT maskesi farklı boyutta → kullanılmadı"); g = None
    return ExplanationSession(rgb, a, g, desc + (" · " + "; ".join(note) if note else ""))
