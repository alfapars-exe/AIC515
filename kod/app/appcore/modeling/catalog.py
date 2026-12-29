"""modeling.catalog — hangi checkpoint'ler var, hangi aileye ait, adı ne."""
from __future__ import annotations

from pathlib import Path

from ..errors import ModelUnavailableError
from .base import Localizer, ModelFamily, PatchClassifier, split_name


class ModelCatalog:
    def __init__(self, models_dir: Path, families):
        self.models_dir = Path(models_dir)
        self._families = list(families)

    def _names(self, role, kind=None) -> list[str]:
        src = sorted(((s.rank, s) for f in self._families if isinstance(f, role) and (kind is None or f.kind == kind) for s in f.sources),
                     key=lambda t: t[0])
        return [f"{s.phase}/{stem}" for _, s in src for stem in s.stems(self.models_dir)]

    def localizers(self) -> list[str]:
        return self._names(Localizer)

    def segmenters(self) -> list[str]:
        """Piksel segmentasyon modelleri (kutu dedektörleri hariç)."""
        return self._names(Localizer, "unet")

    def classifiers(self) -> list[str]:
        return self._names(PatchClassifier)

    def family_of(self, name: str) -> ModelFamily:
        for f in self._families:
            if f.owns(name):
                return f
        raise ModelUnavailableError(f"Bilinmeyen model: {name!r}.")

    def path(self, name: str) -> Path:
        return self.family_of(name).path(self.models_dir, name)

    def is_available(self, name: str) -> bool:
        return self.path(name).exists()

    def is_classifier(self, name: str) -> bool:
        return isinstance(self.family_of(name), PatchClassifier)

    def task(self, name: str) -> str:
        return self.family_of(name).task

    def label(self, name: str) -> str:
        stem = split_name(name)[1]
        f = next((f for f in self._families if f.owns(name)), None)
        return f.label(stem) if f else stem
