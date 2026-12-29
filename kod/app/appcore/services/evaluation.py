"""services.evaluation — model çıktısı → karar ve ölçütler (simülasyon ve toplu test aynı değerlendirmeyi kullanır)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ..domain.decision import Decision
from ..domain.metrics import hist_metrics, image_score, postprocess, rectangularity

GT_BBOX, GT_PIXEL = "bbox", "pixel_eps8_morph"


@dataclass
class LocalizationEvaluation:
    decision: Decision
    tau: float
    binary: np.ndarray
    rectangularity: float
    box: Optional[tuple]
    bbox: Optional[dict] = None         # kutu GT ölçütleri (yalnız sahte girdide)
    bbox_at_half: Optional[dict] = None  # aynı, eşik 0.5
    pixel: Optional[dict] = None        # piksel-değişim GT ölçütleri
    box_coverage: Optional[float] = None
    reference: Any = None               # boru hattının kayıtlı satırı


class Evaluator:
    def __init__(self, policy, thresholds, references):
        self.policy = policy
        self._thresholds = thresholds
        self._references = references

    def localization(self, model, prob, label, gt_box, gt_pixel, meta, comparable: bool) -> LocalizationEvaluation:
        """gt_box: 0/255 maske; gt_pixel: bool maske; comparable: girdi veri setindeki sahte görüntünün aynısı mı
        (yalnız o zaman kayıtlı referansla karşılaştırılabilir)."""
        tau = self._thresholds.pixel_threshold(model, GT_BBOX)
        binm, _ = postprocess(prob, tau, 0, False)
        rect, box = rectangularity(binm)
        ev = LocalizationEvaluation(self.policy.for_map(model, image_score(prob)), tau, binm, rect, box)
        if gt_box is not None:
            gb = gt_box > 127
            ev.box_coverage = float((binm & gb).sum() / max(gb.sum(), 1))
            if label == 1:
                ev.bbox, ev.bbox_at_half = hist_metrics(prob, gb, tau), hist_metrics(prob, gb, 0.5)
                if comparable:
                    ev.reference = self._references.lookup(meta["split"], meta["new_id"], model.split("/", 1)[-1], GT_BBOX)
        if gt_pixel is not None and label == 1:
            ev.pixel = hist_metrics(prob, gt_pixel, self._thresholds.pixel_threshold(model, GT_PIXEL))
        return ev

    def patches(self, model, scores) -> Decision:
        return self.policy.for_patches(model, scores)
