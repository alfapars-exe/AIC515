"""xai.shap.specs — checkpoint başına mimari / ön işleme / çıktı / SHAP yöntemi bilgisi."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ModelSpec:
    name: str                 # uygulamadaki ad (PHASE1/… ya da PHASE2/…)
    label: str                # arayüz adı
    family: str               # resnet | unet | yolo | classical | none
    task: str                 # patch-classification | segmentation | …
    in_ch: Optional[int]
    native_size: Optional[int]
    preprocess: str
    output: str
    decision: str
    method: str               # birincil SHAP yöntemi
    fallback: str             # ikincil yöntem
    status: str = "OK"        # OK | UNSUPPORTED | N/A | LOAD_ERROR
    reason: str = ""
    train_gt: str = ""        # bbox | pixel_eps8_morph | glyph_v2 | ""

    @property
    def ok(self) -> bool:
        return self.status == "OK"

    def to_row(self):
        return {"Model": self.label, "Ad": self.name, "Aile": self.family, "Görev": self.task, "Kanal": self.in_ch,
                "Ön işleme": self.preprocess, "Çıktı / karar": f"{self.output} · {self.decision}",
                "SHAP yöntemi": f"{self.method} (+{self.fallback})" if self.fallback else self.method,
                "Durum": self.status, "Gerekçe": self.reason}


# Projede adı geçen ama dosyası olmayan / uygulanamayan modeller: SHAP ÜRETİLMEZ, gerekçesiyle raporlanır.
UNSUPPORTED_MODELS = [
    ModelSpec("CLASSICAL/svm_rbf", "Klasik · SVM-RBF (56 öznitelik)", "classical", "binary-classification", None, None,
              "features_classical.py (56 öznitelik)", "skor", "—", "—", "", "UNSUPPORTED",
              "Model dosyası yok (yalnız results_tables.md'de sonuçları var). Dosya eklenirse KernelExplainer (56 öznitelik)."),
    ModelSpec("CLASSICAL/random_forest", "Klasik · RandomForest (56 öznitelik)", "classical", "binary-classification", None,
              None, "features_classical.py (56 öznitelik)", "olasılık", "—", "—", "", "UNSUPPORTED",
              "Model dosyası yok (bucket'ta .pkl/.joblib yok). Dosya eklenirse TreeExplainer (56 öznitelik)."),
    ModelSpec("N/A/vit", "ViT / EfficientNet", "none", "classification", None, None, "—", "—", "—", "—", "", "N/A",
              "Projede bu mimariler yok."),
]
