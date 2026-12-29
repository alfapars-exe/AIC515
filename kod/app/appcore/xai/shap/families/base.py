"""families.base — aile sözleşmesi: açıklanacak hedefler, değerlendiriciler, süre kestirimi ve tahmin tablosu hücreleri."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from ..config import XAIUnsupported
from ..grid import Evaluator
from ..specs import ModelSpec
from ..targets import INPUT_SPACES, TargetSpec, full_window, tile_grid, WINDOW
from ..window import WindowAdapter


class FamilyExplainer(ABC):
    kind: str                       # modeling ailesinin `kind` değeri
    title: str                      # tahmin tablosundaki aile adı
    prep: str                       # girdi uzayı (targets.INPUT_SPACES)
    explains_windows = True         # pencere / döşeme hedefleri tanımlı mı?
    center_priority = 0             # ortak pencere merkezini belirlemede öncelik (küçük olan önce)

    def __init__(self, store, thresholds):
        self._store = store
        self._thresholds = thresholds

    # ---------------------------------------------------------------- kayıt ve tahmin tablosu
    @abstractmethod
    def spec(self, name, label, in_ch, status, reason) -> ModelSpec: ...

    def availability(self) -> tuple[str, str]:
        """(durum, gerekçe): ailenin çalışması için gereken ek paketler."""
        return "OK", ""

    @abstractmethod
    def score(self, pred) -> float:
        """Uygulamanın tahmin tablosundaki görüntü skoru."""

    @abstractmethod
    def table_cells(self, spec, pred, calibrated) -> dict: ...

    # ---------------------------------------------------------------- tam görüntü hedefleri
    @abstractmethod
    def full_decision(self, spec, pred, H0, W0) -> Optional[TargetSpec]: ...

    @abstractmethod
    def full_detections(self, spec, pred, H0, W0, k) -> list[TargetSpec]: ...

    @abstractmethod
    def full_gt(self, spec, box, H0, W0) -> TargetSpec: ...

    @abstractmethod
    def full_evaluator(self, spec) -> Evaluator: ...

    # ---------------------------------------------------------------- pencere hedefleri (explains_windows)
    def decision(self, spec, pred, H0, W0) -> TargetSpec:
        raise self._no_windows(spec)

    def detections(self, spec, pred, H0, W0, k) -> list[TargetSpec]:
        raise self._no_windows(spec)

    def gt(self, spec, box, H0, W0) -> TargetSpec:
        raise self._no_windows(spec)

    def common(self, spec, center, why, H0, W0) -> TargetSpec:
        raise self._no_windows(spec)

    def center(self, spec, pred) -> tuple[float, float, str]:
        """Ortak pencere için (cy, cx, açıklama)."""
        raise self._no_windows(spec)

    def window_adapter(self, spec) -> WindowAdapter:
        raise self._no_windows(spec)

    def tile(self, spec, H0, W0, overlap=128) -> TargetSpec:
        """Döşemeli yerel SHAP: model başına TEK iş; döşemeler yürütmede üretilir."""
        s, (h, w), _ = INPUT_SPACES[self.prep].geometry(H0, W0)
        n = len(tile_grid(max(h, WINDOW), max(w, WINDOW), WINDOW, overlap))
        t = full_window(spec.name, "tile_mosaic", self.prep, h, w, s,
                        f"döşemeli yerel SHAP · {n} pencere (512 px, {overlap} px örtüşme) · her pencere kendi skorunu açıklar", "döşeme")
        t.notes.append("YEREL açıklama mozaiği: pencere tabanları (E[f]) farklıdır → tam görüntü SHAP DEĞİLDİR")
        return t

    def tile_jobs(self, spec, padded, overlap):
        """Dolgulu görüntünün her döşemesi için (hedef, değerlendirici) üretir."""
        raise self._no_windows(spec)

    @staticmethod
    def _no_windows(spec):
        return XAIUnsupported(f"{spec.label}: pencere hedefleri piksel/patch modelleri içindir; YOLO için 'Tam görüntü' hedeflerini kullanın")

    # ---------------------------------------------------------------- süre kestirimi (ölçüm: RTX 5080)
    @abstractmethod
    def full_seconds(self, spec, t) -> float:
        """Tam görüntü hedefinde değerlendirme başına saniye."""

    def tile_seconds(self, spec) -> float:
        """Döşeme ve değerlendirme başına saniye."""
        return 0.004

    def window_seconds(self, spec, t) -> float:
        return 0.012

    def gradient_seconds(self, t) -> float:
        return 0.03
