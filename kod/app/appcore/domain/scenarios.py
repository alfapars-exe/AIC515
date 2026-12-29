"""domain.scenarios — model girdisinin nasıl kurulduğu (PHASE 2 Ek-C ve Faz 3 sondalarıyla aynı tanımlar).

Yeni senaryo: InputScenario'dan türeyen bir sınıf yazıp SCENARIOS'a eklemek yeterlidir.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np

from ..errors import InputError, MissingPairError
from .ground_truth import derive_pixel_gt
from .imaging import KX
from .marker import copy_where, transfer_mask


@dataclass(frozen=True)
class ScenarioInput:
    image: np.ndarray
    label: int      # gerçek etiket: 1 = sahte, 0 = gerçek
    note: str


class InputScenario(ABC):
    label: str
    needs_authentic = True
    is_plain_forged = False       # veri setindeki sahte görüntü olduğu gibi (referans sonuçlarla karşılaştırılabilir)
    is_negative_control = False
    is_shortcut_test = False

    def build(self, forged, authentic) -> ScenarioInput:
        if self.needs_authentic and authentic is None:
            raise MissingPairError("Bu senaryo aynı boyutta bir authentic eş gerektirir; 'eşli' örnek seçin (filtre: 'yalnız authentic eşi olanlar').")
        return self._build(forged, authentic)

    @abstractmethod
    def _build(self, forged, authentic) -> ScenarioInput: ...


class ForgedDocument(InputScenario):
    label = "Sahte belge (forged)"
    needs_authentic = False
    is_plain_forged = True

    def _build(self, forged, authentic):
        return ScenarioInput(forged, 1, "sahte belge olduğu gibi")


class AuthenticPair(InputScenario):
    label = "Authentic eş (negatif kontrol)"
    is_negative_control = True

    def _build(self, forged, authentic):
        return ScenarioInput(authentic, 0, "orijinal (değiştirilmemiş) belge")


class MarkerRepaired(InputScenario):
    label = "Sahte, yeşil işaretçi onarılmış"

    def _build(self, forged, authentic):
        gm = transfer_mask(forged, authentic)
        return ScenarioInput(copy_where(forged, authentic, gm), 1,
                             f"sahte belge, {int(gm.sum())} px işaretçi authentic'ten geri kopyalandı (içerik sahte kalır)")


class MarkerOnly(InputScenario):
    label = "Authentic + yalnız yeşil işaretçi (kısayol testi)"
    is_shortcut_test = True

    def _build(self, forged, authentic):
        gm = transfer_mask(forged, authentic)
        return ScenarioInput(copy_where(authentic, forged, gm), 0,
                             f"orijinal belge + yalnız {int(gm.sum())} px yeşil işaretçi (hiçbir karakter değişmedi)")


def _changed_pixels(forged, authentic):
    r = derive_pixel_gt(forged, authentic)
    if r is None:
        raise MissingPairError("Bu senaryo aynı boyutta bir authentic eş gerektirir.")
    return r[0]


def _grow(sel):
    """KX: 4-komşu haç = scipy.ndimage.binary_dilation varsayılanı (probes_p3.py)."""
    return cv2.dilate(sel.astype(np.uint8), KX, iterations=2) > 0


class RerenderOnly(InputScenario):
    """Faz 3 bölge-görünümü sondası; tek fark: işaretçi kalıntısı bbox halkasıyla sınırlanmaz."""
    label = "Yalnız yeniden-render (karakterler geri alınmış · Faz 3 sondası)"

    def _build(self, forged, authentic):
        gm = transfer_mask(forged, authentic)
        sel = _grow(_changed_pixels(forged, authentic) | gm)
        return ScenarioInput(copy_where(forged, authentic, sel), 0,
                             f"sahte belge; değişen karakterler ve işaretçi ({int(sel.sum())} px) authentic'e döndürüldü — "
                             "yalnız üreticinin alanı yeniden çizme izi kalır, içerik değişmedi")


class ContentOnly(InputScenario):
    label = "Yalnız içerik (render ve işaretçi yok · Faz 3 sondası)"

    def _build(self, forged, authentic):
        gm = transfer_mask(forged, authentic)
        sel = _grow(_changed_pixels(forged, authentic) & ~gm) & ~gm
        return ScenarioInput(copy_where(authentic, forged, sel), 1,
                             f"orijinal belgeye yalnız değişen karakterler ({int(sel.sum())} px) yapıştırıldı — "
                             "yeniden-render izi ve işaretçi yok, içerik sahte")


SCENARIOS = (ForgedDocument(), AuthenticPair(), MarkerRepaired(), MarkerOnly(), RerenderOnly(), ContentOnly())
SCENARIO_LABELS = [s.label for s in SCENARIOS]
_BY_LABEL = {s.label: s for s in SCENARIOS}


def get_scenario(label) -> InputScenario:
    if label not in _BY_LABEL:
        raise InputError(f"Bilinmeyen girdi senaryosu: {label!r}.")
    return _BY_LABEL[label]
