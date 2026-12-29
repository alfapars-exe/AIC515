"""services.documents — laboratuvar sekmelerine belge yükleme: dosyadan, veri setinden ya da taslaktan."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..domain.entities import DocumentInput, Sample
from ..domain.imaging import to_gray, to_rgb
from ..errors import InputError


@dataclass
class LoadedDraft:
    document: DocumentInput
    current: np.ndarray
    steps: list
    meta: dict
    warnings: list = field(default_factory=list)


class DocumentService:
    def __init__(self, samples, drafts, pipeline):
        self._samples = samples
        self._drafts = drafts
        self._pipeline = pipeline

    @staticmethod
    def from_upload(image, mask, authentic):
        """(belge, uyarılar). Maske görüntüye ölçeklenir; boyutu farklı authentic eş kullanılmaz."""
        if image is None:
            raise InputError("Önce bir görüntü yükleyin.")
        image, warnings = to_rgb(image), []
        if mask is not None:
            mask = to_gray(mask)
            if mask.shape != image.shape[:2]:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        if authentic is not None:
            authentic = to_rgb(authentic)
            if authentic.shape != image.shape:
                warnings.append("Authentic eş farklı boyutta; piksel-değişim GT'si ve işaretçi işlemleri devre dışı.")
                authentic = None
        return DocumentInput(image, mask, authentic), warnings

    def from_sample(self, key) -> Sample:
        key = (key or "").strip()
        if not key or key not in self._samples:
            raise InputError("Geçerli bir örnek seçin (ör. testing:000000045).")
        return self._samples.load(key)

    def draft_choices(self):
        return self._drafts.list()

    def save_draft(self, name, document, steps, sample_key, source):
        return self._drafts.save(name, document, steps, sample_key, source)

    def load_draft(self, draft_id) -> LoadedDraft:
        doc, meta = self._drafts.load(draft_id)
        out = LoadedDraft(doc, doc.image, list(meta.get("steps") or []), meta)
        if out.steps:
            try:
                out.current = self._pipeline.replay(doc.image, out.steps, doc.authentic)
            except Exception as e:  # noqa: BLE001 — eski bir taslakta artık olmayan adım yüklemeyi engellemesin
                out.steps = []
                out.warnings.append(f"Pipeline adımları yeniden uygulanamadı ({e}); orijinal görüntü yüklendi.")
        return out

    def delete_draft(self, draft_id):
        self._drafts.delete(draft_id)
