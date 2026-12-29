"""infrastructure.thresholds — kalibre edilmiş eşikler (tau.json, image_tau.json, resnet_image_tau.json)."""
from __future__ import annotations

import json


def _load_json(p) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — dosya yoksa kalibre edilmemiş varsayılanlar geçerlidir
        return {}


def _stem(model: str) -> str:
    return model.split("/", 1)[-1]


class FileThresholds:
    """ports.ThresholdProvider."""

    def __init__(self, settings):
        self.pixel = _load_json(settings.tau_json)
        self.image = _load_json(settings.meta / "image_tau.json")
        self.patch = _load_json(settings.meta / "resnet_image_tau.json")

    def pixel_threshold(self, model, gt_kind) -> float:
        try:
            return float(self.pixel[_stem(model)][gt_kind])
        except (KeyError, TypeError, ValueError):
            return 0.5

    def image_threshold(self, model):
        """(eşik, kalibre mi)"""
        e = self.image.get(_stem(model))
        return (float(e["thr"]), True) if isinstance(e, dict) else (0.5, False)

    def patch_rule(self, model):
        """(k, eşik, kalibre mi): skor = en yüksek k patch skorunun ortalaması (kod/phase4_resnet/calibrate_p4.py)."""
        e = self.patch.get(_stem(model))
        return (int(e.get("k", 1)), float(e["thr"]), True) if isinstance(e, dict) else (1, 0.5, False)

    def calibration(self, model):
        """Val kümesindeki (487 sahte + 487 authentic) TPR, FPR, AUROC; yoksa None."""
        e = self.patch.get(_stem(model), self.image.get(_stem(model)))
        return {k: e[k] for k in ("tpr", "fpr", "auroc") if k in e} if isinstance(e, dict) else None
