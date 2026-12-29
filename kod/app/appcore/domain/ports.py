"""domain.ports — servislerin dış dünyadan beklediği dar arayüzler. Somut karşılıkları infrastructure/ ve modeling/ altındadır."""
from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, Union, runtime_checkable

import numpy as np

from .entities import ComputeInfo, LocalizationPrediction, PatchPrediction, Sample

Prediction = Union[LocalizationPrediction, PatchPrediction]


@runtime_checkable
class ThresholdProvider(Protocol):
    def pixel_threshold(self, model: str, gt_kind: str) -> float: ...
    def image_threshold(self, model: str) -> tuple[float, bool]: ...
    def patch_rule(self, model: str) -> tuple[int, float, bool]: ...


@runtime_checkable
class ReferenceResults(Protocol):
    """Boru hattının kayıtlı görüntü başına sonuçları."""
    def lookup(self, split: str, sample_id: str, stem: str, gt: str) -> Any: ...


@runtime_checkable
class SampleRepository(Protocol):
    def index(self): ...
    def exists(self, key: str) -> bool: ...
    def load(self, key: str) -> Sample: ...


@runtime_checkable
class ModelNames(Protocol):
    def label(self, name: str) -> str: ...


@runtime_checkable
class ModelDirectory(ModelNames, Protocol):
    """Model adından aile bilgisine erişim (belge analizi)."""
    def is_available(self, name: str) -> bool: ...
    def is_classifier(self, name: str) -> bool: ...
    def task(self, name: str) -> str: ...


@runtime_checkable
class InferenceEngine(Protocol):
    def predict(self, localizers: Sequence[str], classifiers: Sequence[str], images: Sequence[np.ndarray],
                stride: int = 112) -> list[Mapping[str, Prediction]]: ...
    @property
    def compute(self) -> ComputeInfo: ...
