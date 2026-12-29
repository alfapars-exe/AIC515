"""xai.filters.service — katman filtreleri sekmesinin iş mantığı: model listesi, analiz, son sonuçların önbelleği."""
from __future__ import annotations

from collections import OrderedDict

from ...runtime import gpu
from . import report
from .analysis import Analysis, FilterAnalyzer, probe_layers
from .discovery import discover_models
from .loading import NoConvError

_ANALYZER: FilterAnalyzer | None = None


@gpu(duration=60)
def _analyze(spec, img, mask, region_mode, size, device_choice, max_layers):
    """ZeroGPU görevi (bkz. infrastructure/gpu.py): modül düzeyinde, bağlı çözümleyiciyle."""
    return _ANALYZER.run(spec, img, mask, region_mode, size, device_choice, max_layers)


class FilterService:
    def __init__(self, models_dir, yolo_runs_dir, analyzer: FilterAnalyzer, cache_size=2):
        global _ANALYZER
        _ANALYZER = analyzer
        self.analyzer = analyzer
        self.models = OrderedDict((s.key, s) for s in discover_models(models_dir, yolo_runs_dir))
        self._results: "OrderedDict[str, Analysis]" = OrderedDict()
        self._size = cache_size

    def describe_model(self, key) -> str:
        if not key:
            return "Model seçin."
        try:
            lm = self.analyzer.loader.load(self.models[key])
            return report.arch_md(lm, probe_layers(lm))
        except NoConvError as e:
            return f"⚠️ {e}"
        except Exception as e:  # noqa: BLE001 — bozuk checkpoint sekmeyi düşürmesin
            return f"⚠️ Model yüklenemedi: `{e}`"

    def run(self, key, img, mask, region_mode, size, device_choice, max_layers) -> Analysis:
        an = _analyze(self.models[key], img, mask, region_mode, int(size), device_choice, int(max_layers))
        self._results[an.token] = an
        while len(self._results) > self._size:
            self._results.popitem(last=False)
        return an

    def get(self, token) -> Analysis | None:
        return self._results.get(token) if token else None
