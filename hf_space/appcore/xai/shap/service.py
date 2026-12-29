"""xai.shap.service — SHAP iş akışı: ① tahmin → ② açıklama → ③ model karşılaştırma."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ... import runtime
from ...errors import InputError, ModelUnavailableError
from . import compare as comparison
from . import task
from .config import ExplainConfig
from .families import EXPLAINERS
from .manager import ExplanationCache
from .modes import COMMON_WINDOW, JobPlanner
from .registry import ExplainerRegistry
from .render import ExplanationRenderer, Rendering
from .results import result_table_rows
from .runner import ExplanationRunner
from .session import ExplanationSession, SourceImages, open_session
from .specs import UNSUPPORTED_MODELS

try:
    import shap as _shap  # noqa: F401
    SHAP_OK, SHAP_ERROR = True, ""
except Exception as _e:  # noqa: BLE001 — shap isteğe bağlı
    SHAP_OK, SHAP_ERROR = False, str(_e)

METHODS = ["Partition (önerilen)", "Gradient (ince doku)"]
REFERENCES = {"Otomatik (authentic eş varsa o, yoksa blur)": "auto", "authentic eş": "authentic", "blur(32,32)": "blur",
              "inpaint_telea": "inpaint"}


@dataclass
class ExplanationReport:
    status: str
    table: pd.DataFrame
    rendering: Rendering
    files: list
    warnings: list = field(default_factory=list)


@dataclass
class ComparisonReport:
    text: str
    figure: np.ndarray
    table: pd.DataFrame
    files: list


def make_config(method, reference, evals) -> ExplainConfig:
    return ExplainConfig("gradient" if str(method).startswith("Gradient") else "partition", REFERENCES.get(reference, "auto"),
                         max_evals=int(evals), batch_size=16, grad_nsamples=64)


class ShapService:
    def __init__(self, catalog, store, thresholds, policy, engine):
        self.registry = ExplainerRegistry.build(catalog, store, thresholds, EXPLAINERS)
        task.bind(ExplanationRunner(self.registry, store.device))
        self.cache = ExplanationCache(task.explain)
        self._engine, self._policy, self._names = engine, policy, catalog
        self._planner = JobPlanner(self.registry, task.MAX_CALL_S if engine.compute.zero_gpu else None)
        self._renderer = ExplanationRenderer(self.registry, engine.compute)

    def window_models(self, names) -> list[str]:
        """Pencere hedefleri de açıklanabilen modeller (kutu dedektörleri hariç)."""
        return [n for n in names if self.registry.family(n).explains_windows]

    def unsupported_text(self) -> str:
        specs = UNSUPPORTED_MODELS + [s for s in self.registry.specs.values() if not s.ok]
        lines = ["**SHAP üretilmeyen modeller:**"] + [f"- {s.label} — *{s.status}*: {s.reason}" for s in specs]
        if not SHAP_OK:
            lines.append(f"- ⚠️ `shap` paketi yok: {SHAP_ERROR}")
        return "\n".join(lines)

    # ---------------------------------------------------------------- ① tahmin
    def predict(self, source, images: SourceImages, localizers, classifiers):
        """(tablo, özet, oturum): uygulamanın kendi çıkarımı; skor, eşik, karar ve tespit listesi."""
        if not runtime.TORCH_OK:
            raise ModelUnavailableError(f"XAI kullanılamıyor: {runtime.TORCH_ERROR}")
        localizers, classifiers = list(localizers or []), list(classifiers or [])
        if not localizers and not classifiers:
            raise InputError("En az bir model seçin.")
        s = open_session(source, images)
        t0 = time.time()
        s.models = classifiers + localizers
        pred = self._engine.predict(localizers, classifiers, [s.rgb])[0]
        s.preds = {n: pred[n] for n in s.models}
        rows = [self._prediction_row(n, s.preds[n]) for n in s.models]
        text = (f"**Kaynak:** {s.desc} · {s.rgb.shape[1]}×{s.rgb.shape[0]} px · GT {'var' if s.gt is not None else 'yok'} · "
                f"authentic eş {'var' if s.auth is not None else 'yok'} · tahmin {time.time() - t0:.1f} s. "
                "Şimdi **② SHAP analizini başlat** ile açıklayın (tahminler tekrar hesaplanmaz).")
        return pd.DataFrame(rows), text, s

    def _prediction_row(self, name, pred):
        family, spec = self.registry.family(name), self.registry.spec(name)
        score = family.score(pred)
        d = self._policy.for_patches(name, pred.scores) if self._names.is_classifier(name) else self._policy.for_map(name, score)
        return {"Model": self._names.label(name), "Aile": family.title, "Görüntü skoru": score, "Eşik": d.threshold,
                "Karar": "SAHTE" if score >= d.threshold else "GERÇEK", **family.table_cells(spec, pred, d.calibrated)}

    # ---------------------------------------------------------------- ② açıklama
    @staticmethod
    def _require(session):
        if not session:
            raise InputError("Önce ① Tahmin yap.")
        if not SHAP_OK:
            raise ModelUnavailableError(f"shap paketi yüklü değil: {SHAP_ERROR}")

    def _explain(self, session: ExplanationSession, mode, k, cfg):
        jobs, warnings = self._planner.plan(session, mode, k, cfg)
        return jobs, self.cache.explain(session.rgb, session.auth, jobs, cfg), warnings

    def explain(self, session, mode, k, method, reference, evals) -> ExplanationReport:
        """Tahminden bağımsız; önbellekte olan (model, hedef, yöntem, referans, bütçe) yeniden hesaplanmaz."""
        self._require(session)
        cfg = make_config(method, reference, evals)
        t0 = time.time()
        jobs, results, warnings = self._explain(session, mode, k, cfg)
        view = self._renderer.render(session, results, jobs)
        files = self._renderer.export(session, results, view, cfg)
        if files:
            files += self._renderer.export_hires(session, results, jobs, Path(files[0]).parent)
        table = pd.DataFrame(result_table_rows(results))
        if len(table):
            table.insert(5, "Uygulama skoru", [self._renderer.app_score(session, r.model) for r in results])
        status = (f"**SHAP tamam:** {sum(r.ok for r in results)}/{len(results)} açıklama · {time.time() - t0:.1f} s · önbellek isabeti "
                  f"{sum(r.cached for r in results)} · hedef: {mode} · yöntem: {cfg.method} · bütçe: "
                  f"{cfg.max_evals if cfg.method == 'partition' else cfg.grad_nsamples}")
        return ExplanationReport(status, table, view, files, warnings)

    # ---------------------------------------------------------------- ③ karşılaştırma
    def compare(self, session, method, reference, evals) -> ComparisonReport:
        """Tüm modeller AYNI pencereyi açıklar (önbellek kullanılır); IoU/Dice, Spearman, ortak/özgü bölge."""
        self._require(session)
        cfg = make_config(method, reference, evals)
        jobs, results, _ = self._explain(session, COMMON_WINDOW, 1, cfg)
        cmp = comparison.compare_results(results, session.rgb)
        fig = comparison.comparison_figure(cmp)
        rows = [{"#": i, "Model": r.label, "Hedef türü": r.target.get("kind"), "f(x)": r.fx, "E[f]": r.base, "ΣSHAP": r.sum_shap,
                 "max|SHAP| (normalizasyon)": float(np.abs(r.shap_map()).max()) if r.ok else None,
                 "Durum": r.status + (" (önbellek)" if r.cached else "")} for i, r in enumerate(results, 1)]
        files = self._renderer.export(session, results, self._renderer.render(session, results, jobs), cfg, cmp, fig, tag="shap_cmp")
        return ComparisonReport(self._comparison_text(cmp), fig, pd.DataFrame(rows), files)

    @staticmethod
    def _comparison_text(cmp):
        md = "**Ölçek / hedef uyumu:** " + cmp["note"]
        n = len(cmp["names"]) if "iou" in cmp else 0
        off = [(i, j) for i in range(n) for j in range(i + 1, n)]
        if off:
            md += (f"  \nOrtalama top-%5 IoU {np.nanmean([cmp['iou'][i, j] for i, j in off]):.3f} · ortalama Spearman ρ "
                   f"{np.nanmean([cmp['spearman'][i, j] for i, j in off]):.3f} · tüm modellerde ortak bölge payı "
                   f"%{100 * cmp['common_frac']:.1f}")
        return md
