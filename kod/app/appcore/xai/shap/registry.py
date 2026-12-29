"""xai.shap.registry — checkpoint → (ModelSpec, FamilyExplainer) eşlemesi ve hedef üretimi."""
from __future__ import annotations

from .config import XAIUnsupported
from .specs import UNSUPPORTED_MODELS
from .targets import WINDOW, as_bool, mask_bbox, tile_grid


class ExplainerRegistry:
    def __init__(self, specs, explainers):
        self.specs = specs                     # {ad: ModelSpec}
        self._explainers = explainers          # {tür: FamilyExplainer}

    @classmethod
    def build(cls, catalog, store, thresholds, explainer_types):
        explainers = {t.kind: t(store, thresholds) for t in explainer_types}
        names = catalog.classifiers() + catalog.localizers()
        specs = {}
        for kind, ex in explainers.items():
            for n in (n for n in names if catalog.family_of(n).kind == kind):
                status, reason = ex.availability()
                if status == "OK" and store.loaded and n not in store.loaded:
                    status, reason = "LOAD_ERROR", "checkpoint yüklenemedi"
                in_ch = store.loaded[n].in_channels if n in store.loaded else None
                specs[n] = ex.spec(n, catalog.label(n), in_ch, status, reason)
        return cls(specs, explainers)

    # ---------------------------------------------------------------- erişim
    def spec(self, name):
        return self.specs.get(name)

    def explainer(self, name):
        """Modelin aile açıklayıcısı; desteklenmiyorsa XAIUnsupported."""
        spec = self.specs.get(name)
        if spec is None:
            raise XAIUnsupported(f"{name}: kayıtta yok")
        if not spec.ok or spec.family not in self._explainers:
            raise XAIUnsupported(f"{spec.label}: {spec.reason or 'desteklenmiyor'}")
        return self._explainers[spec.family]

    def family(self, name):
        """Modelin aile açıklayıcısı (açıklanabilir olmasa da); kayıtta yoksa None."""
        spec = self.specs.get(name)
        return self._explainers.get(spec.family) if spec else None

    def with_spec(self, spec) -> "ExplainerRegistry":
        return ExplainerRegistry({**self.specs, spec.name: spec}, self._explainers)

    def usable(self, names):
        """(ad, ModelSpec, açıklayıcı): yalnız açıklanabilenler."""
        return [(n, self.specs[n], self._explainers[self.specs[n].family]) for n in names if n in self.specs and self.specs[n].ok]

    def windowed(self, names) -> list[str]:
        """Pencere hedefi tanımlı modeller."""
        return [n for n in names if n not in self.specs or self._explainers[self.specs[n].family].explains_windows]

    def inventory_rows(self):
        return [s.to_row() for s in [*self.specs.values(), *UNSUPPORTED_MODELS]]

    # ---------------------------------------------------------------- hedefler
    def full_decision_targets(self, preds, shape):
        """Model başına görüntü kararını belirleyen tam görüntü hedefi."""
        out = [ex.full_decision(sp, preds[n], *shape[:2]) for n, sp, ex in self.usable(preds)]
        return [t for t in out if t is not None]

    def full_detection_targets(self, preds, shape, k=3):
        return [t for n, sp, ex in self.usable(preds) for t in ex.full_detections(sp, preds[n], *shape[:2], k)]

    def full_gt_targets(self, models, shape, gt_mask):
        box = self._gt_box(gt_mask)
        return [ex.full_gt(sp, box, *shape[:2]) for _, sp, ex in self.usable(models)] if box else []

    def tile_targets(self, models, shape, overlap=128):
        return [ex.tile(sp, *shape[:2], overlap) for _, sp, ex in self.usable(models) if ex.explains_windows]

    def decision_targets(self, preds, shape):
        """ResNet → maks patch; U-Net → top-%1 ağırlık merkezli pencerenin skoru."""
        return [ex.decision(sp, preds[n], *shape[:2]) for n, sp, ex in self.usable(preds)]

    def detection_targets(self, preds, shape, k=3):
        """U-Net bağlı bileşenleri (güven = ortalama olasılık) ve ResNet top-k patch'leri."""
        return [t for n, sp, ex in self.usable(preds) for t in ex.detections(sp, preds[n], *shape[:2], k)]

    def gt_targets(self, models, shape, gt_mask):
        box = self._gt_box(gt_mask)
        return [ex.gt(sp, box, *shape[:2]) for _, sp, ex in self.usable(models)] if box else []

    def common_window_targets(self, models, preds, shape, gt_mask):
        """Karşılaştırma modu: tüm modeller AYNI fiziksel pencereyi açıklar."""
        cy, cx, why = self._common_center(preds, shape, gt_mask)
        return [ex.common(sp, (cy, cx), why, *shape[:2]) for _, sp, ex in self.usable(models)]

    def _common_center(self, preds, shape, gt_mask):
        box = self._gt_box(gt_mask)
        if box:
            return (box[1] + box[3]) / 2, (box[0] + box[2]) / 2, "GT kutusu merkezi"
        for n, sp, ex in sorted(self.usable(preds), key=lambda t: t[2].center_priority):
            return ex.center(sp, preds[n])
        return shape[0] / 2, shape[1] / 2, "görüntü merkezi"

    @staticmethod
    def _gt_box(gt_mask):
        return None if gt_mask is None else mask_bbox(as_bool(gt_mask))

    # ---------------------------------------------------------------- süre kestirimi
    def seconds(self, t, cfg) -> float:
        spec = self.specs.get(t.model)
        if spec is None:
            return 1.0
        ex = self._explainers[spec.family]
        if t.is_full:
            return 5 + int(t.budget or cfg.max_evals) * ex.full_seconds(spec, t)
        if t.is_tile:
            return 5 + int(t.budget or cfg.max_evals) * len(tile_grid(max(t.h, WINDOW), max(t.w, WINDOW))) * ex.tile_seconds(spec)
        if cfg.method == "gradient":
            return 2 + cfg.grad_nsamples * ex.gradient_seconds(t)
        return 2 + cfg.max_evals * (ex.window_seconds(spec, t) + 0.002)
