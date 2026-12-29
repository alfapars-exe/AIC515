"""xai.shap.modes — hedef türleri (arayüz seçenekleri) → açıklama işleri. Yeni tür: MODES'a bir TargetMode.

Tam görüntü hedefleri orijinal görüntünün TAMAMINI tek hedef + tek referansla kapsar. Döşemeli mozaik yerel pencere açıklamalarının
birleşimidir (tabanlar farklı) → tam görüntü SHAP olarak sunulmaz.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ...errors import InputError
from .registry import ExplainerRegistry
from .session import ExplanationSession


@dataclass(frozen=True)
class TargetMode:
    label: str
    build: Callable[[ExplainerRegistry, ExplanationSession, int], list]
    windowed: bool = False      # yalnız pencere hedefi tanımlı modeller
    needs_gt: bool = False


FULL_DECISION = "Tam görüntü · karar hedefi (önerilen)"
COMMON_WINDOW = "Ortak pencere (karşılaştırma)"
_ALL = [
    TargetMode(FULL_DECISION, lambda r, s, k: r.full_decision_targets(s.preds, s.rgb.shape)),
    TargetMode("Tam görüntü · tespitler (ilk k bölge / patch / kutu)", lambda r, s, k: r.full_detection_targets(s.preds, s.rgb.shape, k)),
    TargetMode("Tam görüntü · GT kutusu", lambda r, s, k: r.full_gt_targets(s.models, s.rgb.shape, s.gt), needs_gt=True),
    TargetMode("Döşemeli yerel mozaik (512 px pencereler · tam görüntü SHAP DEĞİLDİR)", lambda r, s, k: r.tile_targets(s.models, s.rgb.shape)),
    TargetMode("Pencere · karar hedefi (512 px pencere / 224 patch)", lambda r, s, k: r.decision_targets(_windowed(r, s), s.rgb.shape), windowed=True),
    TargetMode("Pencere · tespitler (ilk k bölge / patch)", lambda r, s, k: r.detection_targets(_windowed(r, s), s.rgb.shape, k), windowed=True),
    TargetMode("Pencere · GT kutusu", lambda r, s, k: r.gt_targets(r.windowed(s.models), s.rgb.shape, s.gt), windowed=True, needs_gt=True),
    TargetMode(COMMON_WINDOW, lambda r, s, k: r.common_window_targets(r.windowed(s.models), _windowed(r, s), s.rgb.shape, s.gt), windowed=True),
]
MODES = {m.label: m for m in _ALL}


def _windowed(registry, session):
    return {n: session.preds[n] for n in registry.windowed(session.preds)}


class JobPlanner:
    """Hedef türü → iş listesi; çağrı süresi sınırlıysa tam görüntü bütçesini düşürür."""
    MIN_BUDGET = 60

    def __init__(self, registry: ExplainerRegistry, call_limit_s=None):
        self._registry = registry
        self._limit = call_limit_s

    def plan(self, session, label, k, cfg):
        """(işler, uyarılar)"""
        mode, reg = MODES.get(label) or MODES[FULL_DECISION], self._registry
        if mode.windowed and not reg.windowed(session.models):
            raise InputError("Pencere hedefleri piksel/patch modelleri içindir; YOLO11 için 'Tam görüntü' hedeflerini seçin.")
        if mode.needs_gt and session.gt is None:
            raise InputError("Bu görüntüde GT maskesi yok; başka bir hedef seçin.")
        jobs, warnings = mode.build(reg, session, int(k)), []
        if self._limit and not mode.windowed:
            jobs, warnings = self._fit(jobs, cfg)
        if not jobs:
            raise InputError(" ".join([*warnings, "Açıklanacak hedef bulunamadı (ör. eşik üstü tespit bölgesi yok). Başka bir hedef türü deneyin."]))
        return jobs, warnings

    def _fit(self, jobs, cfg):
        keep, warnings = [], []
        for t in jobs:
            c = self._registry.seconds(t, cfg)
            if c > self._limit:
                b = int(cfg.max_evals * (self._limit - 5) / c)
                if b < self.MIN_BUDGET:   # anlamlı bir açıklama süre sınırına sığmıyor → sahte/kaba sonuç üretme
                    warnings.append(f"{self._registry.spec(t.model).label}: tam görüntü SHAP bu çözünürlükte ZeroGPU 120 s sınırına sığmıyor "
                                    f"(tahmini {c:.0f} s) — 'Döşemeli yerel mozaik' ya da 'Pencere' hedeflerini kullanın.")
                    continue
                t.budget = b
            keep.append(t)
        return keep, warnings
