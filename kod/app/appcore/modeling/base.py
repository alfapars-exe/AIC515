"""modeling.base — model ailesi sözleşmesi."""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, NamedTuple, Optional

from ..domain.entities import LocalizationPrediction, PatchPrediction

SEED_REPEATS = r"_s4[34]$"      # ek tohumlar arayüzde gösterilmez (yalnız s42)


@dataclass(frozen=True)
class CheckpointSource:
    """Bir ailenin checkpoint'lerinin durduğu yer. rank: listelerdeki sıra."""
    phase: str                   # model adının ön eki, ör. "PHASE2"
    folder: str                  # models/ altındaki klasör ("" = kök)
    pattern: str
    rank: int
    hidden: Optional[str] = None  # arayüzde gizlenecek adlar (regex)

    def stems(self, models_dir: Path) -> list[str]:
        found = sorted(p.stem for p in (models_dir / self.folder).glob(self.pattern))
        return [s for s in found if not (self.hidden and re.search(self.hidden, s))]

    def owns(self, phase, stem) -> bool:
        return phase == self.phase and fnmatchcase(stem + ".pt", self.pattern)


class LoadedModel(NamedTuple):
    module: Any
    in_channels: int
    kind: str


def split_name(name: str) -> tuple[str, str]:
    """"PHASE2/unet_bbox_s42" → ("PHASE2", "unet_bbox_s42")."""
    phase, _, stem = name.partition("/")
    return (phase, stem) if stem else ("", phase)


def seed_of(stem: str) -> str:
    return stem.rsplit("_s", 1)[-1] if "_s4" in stem else ""


class ModelFamily(ABC):
    kind: str                            # "unet" | "yolo" | "resnet": xai ve raporlarda kullanılan tür adı
    sources: tuple[CheckpointSource, ...] = ()
    task: str = ""                       # raporlarda gösterilen görev adı
    seconds_per_mp: float = 1.0          # ZeroGPU süre kestirimi

    def owns(self, name: str) -> bool:
        phase, stem = split_name(name)
        return any(s.owns(phase, stem) for s in self.sources)

    def path(self, models_dir: Path, name: str) -> Path:
        phase, stem = split_name(name)
        src = next(s for s in self.sources if s.owns(phase, stem))
        return models_dir / src.folder / f"{stem}.pt"

    @abstractmethod
    def label(self, stem: str) -> str:
        """Arayüzde gösterilen ad."""

    @abstractmethod
    def load(self, stem: str, path: Path, device) -> LoadedModel: ...


class Localizer(ModelFamily):
    """Görüntü → piksel olasılık haritası."""
    seconds_per_mp = 1.2

    @abstractmethod
    def predict(self, model: LoadedModel, stem: str, rgb_u8, device) -> LocalizationPrediction: ...


class PatchClassifier(ModelFamily):
    """Görüntü → patch skorları."""
    seconds_per_mp = 0.8

    @abstractmethod
    def predict(self, model: LoadedModel, stem: str, rgb_u8, device, stride: int = 112) -> PatchPrediction: ...
