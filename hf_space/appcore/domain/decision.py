"""domain.decision — skor + eşik → görüntü düzeyi karar."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FORGED, GENUINE = "SAHTE", "GERÇEK"


def label_text(forged) -> str:
    return FORGED if forged else GENUINE


@dataclass(frozen=True)
class Decision:
    score: float
    threshold: float
    calibrated: bool

    @property
    def forged(self) -> bool:
        return bool(self.score >= self.threshold)

    @property
    def text(self) -> str:
        return label_text(self.forged)

    @property
    def threshold_text(self) -> str:
        return f"{self.threshold:.3f}" + ("" if self.calibrated else " (kalibre değil)")

    def correct_mark(self, label: int) -> str:
        return "✓" if int(self.forged) == label else "✗"


def top_k_mean(scores, k: int) -> float:
    """En yüksek k patch skorunun ortalaması (k = 1 → en yüksek patch). scores: [(skor, y, x)]."""
    return float(np.mean(sorted((float(s) for s, _, _ in scores), reverse=True)[:max(1, k)]))


class DecisionPolicy:
    """Eşik sağlayıcısını (ports.ThresholdProvider) kullanarak iki model türü için karar üretir."""

    def __init__(self, thresholds):
        self._t = thresholds

    def for_map(self, model: str, score: float) -> Decision:
        return Decision(score, *self._t.image_threshold(model))

    def for_patches(self, model: str, scores) -> Decision:
        """Faz 4 kuralı: skor = top-k ortalaması; eşik val 487 sahte + 487 authentic üzerinde Youden-J."""
        k, thr, calibrated = self._t.patch_rule(model)
        return Decision(top_k_mean(scores, k), thr, calibrated)


@dataclass(frozen=True)
class Verdict:
    """Topluluk kararı."""
    text: str           # SAHTE | GERÇEK | BELİRSİZ
    confidence: str     # yüksek | orta | düşük
    flagged: int
    total: int


def majority_vote(flagged: int, total: int) -> Verdict:
    """Çoğunluk oyu; oybirliği yüksek güven (tek modelde orta), beraberlik BELİRSİZ. Uydurma olasılık üretilmez."""
    if flagged in (0, total):
        return Verdict(label_text(flagged == total), "yüksek" if total > 1 else "orta", flagged, total)
    if 2 * flagged == total:
        return Verdict("BELİRSİZ", "düşük", flagged, total)
    return Verdict(label_text(2 * flagged > total), "orta", flagged, total)
