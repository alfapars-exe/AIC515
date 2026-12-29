"""modeling.store — yüklü modeller: tembel yükleme, ön yükleme, yükleme hataları."""
from __future__ import annotations

import time

from .. import runtime
from ..errors import ModelUnavailableError
from .base import LoadedModel, split_name
from .catalog import ModelCatalog


class ModelStore:
    def __init__(self, catalog: ModelCatalog, device):
        self.catalog = catalog
        self.device = device
        self.loaded: dict[str, LoadedModel] = {}
        self.errors: dict[str, str] = {}

    def get(self, name: str) -> LoadedModel:
        if name not in self.loaded:
            if not runtime.TORCH_OK:
                raise ModelUnavailableError(f"torch yüklü değil: {runtime.TORCH_ERROR}")
            family = self.catalog.family_of(name)
            self.loaded[name] = family.load(split_name(name)[1], self.catalog.path(name), self.device)
        return self.loaded[name]

    def preload(self):
        """ZeroGPU kuralı: modeller modül düzeyinde cuda'ya yerleştirilir (emülasyon); çıkarım @spaces.GPU içinde yapılır."""
        if not runtime.TORCH_OK:
            return
        t0 = time.time()
        for n in self.catalog.localizers() + self.catalog.classifiers():
            try:
                self.get(n)
            except Exception as e:  # noqa: BLE001 — bozuk/eksik ağırlık uygulamayı durdurmasın
                self.errors[n] = str(e)
        print(f"[ai515] {len(self.loaded)} model yüklendi ({self.device}, ZeroGPU={runtime.ZERO_GPU}) {time.time() - t0:.1f}s; "
              f"hata: {list(self.errors)}", flush=True)

    def available(self, names) -> list[str]:
        """Ön yükleme yapıldıysa yalnız yüklenebilenler."""
        return [n for n in names if n in self.loaded or not self.loaded]

    def predict_map(self, name: str, rgb_u8):
        return self.catalog.family_of(name).predict(self.get(name), split_name(name)[1], rgb_u8, self.device)

    def predict_patches(self, name: str, rgb_u8, stride: int = 112):
        return self.catalog.family_of(name).predict(self.get(name), split_name(name)[1], rgb_u8, self.device, stride)
