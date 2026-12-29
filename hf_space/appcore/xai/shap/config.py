"""xai.shap.config — açıklama ayarları ve referans (taban) seçimi."""
from __future__ import annotations

from dataclasses import dataclass

REF_LABEL = {"authentic": "authentic eş", "blur": "blur(32,32)", "inpaint": "inpaint_telea"}


class XAIUnsupported(RuntimeError):
    """Bu model için SHAP üretilemez (sahte çıktı yerine açık hata)."""


@dataclass
class ExplainConfig:
    method: str = "partition"       # partition | gradient
    reference: str = "auto"         # auto | authentic | blur | inpaint
    max_evals: int = 1000           # Partition değerlendirme bütçesi
    batch_size: int = 16
    grad_nsamples: int = 64         # Gradient: örnek sayısı
    seed: int = 0

    def key(self):
        return f"{self.method}|{self.reference}|{self.max_evals}|{self.grad_nsamples}|{self.seed}"


def resolve_reference(requested, has_authentic):
    """(referans türü, not)"""
    if requested in ("auto", "authentic"):
        if has_authentic:
            return "authentic", ""
        return "blur", ("authentic eş yok → blur(32,32)" if requested == "authentic" else "")
    return requested, ""
