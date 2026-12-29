"""xai.shap.render — açıklama sonuçları → paneller, özet metinleri, bölge kütleleri ve dışa aktarım dosyaları."""
from __future__ import annotations

import copy
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ...domain.marker import scan_marker
from .. import viewer
from . import viz
from .export import export_results
from .registry import ExplainerRegistry
from .targets import INPUT_SPACES, as_bool, target_area, window_mask

SUMMARY, DISTRIBUTION = "Özet şekil", "Katkı dağılımı"
PANEL_NAMES = ["Orijinal (açıklanan pencere)", "SHAP ısı haritası (kırmızı: SAHTE yönü · mavi: GERÇEK yönü)", "Bindirme",
               "Pozitif katkı (SAHTE'yi artıran)", "Negatif katkı (GERÇEK'e iten)", "Sınıf panelleri: SAHTE | GERÇEK (= −SAHTE)"]
ADDITIVITY_TOL = 1e-3


@dataclass
class Rendering:
    panels: dict = field(default_factory=dict)      # {sonuç etiketi: {panel adı: RGB}}
    summaries: dict = field(default_factory=dict)   # {sonuç etiketi: markdown}
    gallery: list = field(default_factory=list)     # [(RGB, başlık)]
    masses: dict = field(default_factory=dict)
    mass_chart: np.ndarray = None
    location: np.ndarray = None


class ExplanationRenderer:
    def __init__(self, registry: ExplainerRegistry, compute):
        self._registry = registry
        self._compute = compute

    # ---------------------------------------------------------------- görünümler
    @staticmethod
    def _marker(session):
        return scan_marker(session.rgb, None, session.auth).mask

    @staticmethod
    def _gt(session):
        return None if session.gt is None else as_bool(np.asarray(session.gt))

    def _full_panels(self, session, r, t):
        """Ekran çözünürlüğünde (en-boy korunur) paneller; kütle ve dağılım orijinal çözünürlükte hesaplanır."""
        m, img = r.shap_map(), viewer.display(session.rgb)
        gt, marker, area = self._gt(session), self._marker(session), target_area(t, *session.rgb.shape[:2])
        gt_d, marker_d, area_d = (viewer.display_mask(x, img.shape[:2]) for x in (gt, marker, area))
        shown = copy.copy(r); shown.values = viewer.display_map(m)[..., None]
        panels = viz.panels(shown, img, gt_d, marker_d, area_d)
        panels[SUMMARY] = viz.summary_figure(shown, img, gt_d, marker_d)
        title = f"{r.label} · açıklanan hedef: SAHTE yönü (+) · {r.target.get('label', '')}"
        panels[DISTRIBUTION] = viewer.distribution_figure(m, gt, r.fx, r.base, title[:160])
        return panels, viz.region_masses(m, gt, marker), self._badge(session, r, t)

    def _window_panels(self, session, r, t):
        img = t.crop(INPUT_SPACES[t.prep].prepare(session.rgb)[0])
        gt, marker = window_mask(session.gt, t), window_mask(self._marker(session), t)
        panels = viz.panels(r, img, gt, marker, t.region if t.kind in ("region_mean", "gt_bbox_mean") else None)
        panels[SUMMARY] = viz.summary_figure(r, img, gt, marker)
        title = f"{r.label} · pencere açıklaması · {r.target.get('label', '')}"
        panels[DISTRIBUTION] = viewer.distribution_figure(r.shap_map(), gt, r.fx, r.base, title[:160])
        return panels, viz.region_masses(r.shap_map(), gt, marker), ""

    # ---------------------------------------------------------------- metin
    @staticmethod
    def _badge(session, r, t):
        """Tam görüntü iddiası yalnız doğrulanırsa: harita boyutu = orijinal, tek hedef/tek referans, E[f]+ΣSHAP=f(x)."""
        H0, W0 = session.rgb.shape[:2]
        m, tg = r.shap_map(), r.target
        if t.is_tile:
            return (f"**DÖŞEMELİ YEREL MOZAİK — tam görüntü SHAP DEĞİLDİR.** {len(tg.get('tiles', []))} pencere · kapsama "
                    f"{'tam' if tg.get('covered') else 'EKSİK'} · pencere tabanları farklı (fark {tg.get('base_spread', 0):.3f}); "
                    "her pencere yalnız kendi skorunu açıklar.  \n")
        if tg.get("full") and m.shape == (H0, W0) and np.isfinite(r.add_err) and r.add_err < ADDITIVITY_TOL:
            grid = tg.get("grid", ["?", "?"])
            return (f"**TAM GÖRÜNTÜ SHAP (doğrulandı):** harita {W0}×{H0} px = orijinal görüntü, kırpma yok · tek hedef, tek referans · "
                    f"E[f] + ΣSHAP = f(x) (hata {r.add_err:.1e}) · ızgara {grid[1]}×{grid[0]} hücre ({tg.get('cell_px', '?')} px).  \n")
        return (f"⚠️ **Tam görüntü doğrulanamadı** (harita {m.shape[1]}×{m.shape[0]}, toplamsallık hatası {r.add_err:.1e}) — "
                "sonuç tam görüntü SHAP açıklaması olarak SUNULMUYOR.  \n")

    def app_score(self, session, model):
        """Uygulamanın tahmin tablosundaki görüntü skoru."""
        pred, family = session.preds.get(model), self._registry.family(model)
        return None if pred is None or family is None else family.score(pred)

    def _summary(self, session, r, t, badge):
        app = self.app_score(session, r.model)
        compare = ""
        if app is not None and t.kind == "window_image_score":
            compare = (f"  \nUygulamanın tam görüntü skoru (448 px adımlı pencerelerin örtüşme ortalaması): {app:.4f}"
                       + (" — açıklanan pencere tek başına çok daha yüksek skor veriyor; örtüşme ortalaması sinyali seyreltiyor."
                          if r.fx - app > 0.25 else ""))
        return (badge + f"**{r.label}** · hedef: {r.target.get('label', '')}  \n"
                f"f(x) = **{r.fx:.4f}** · E[f] (referans: {r.reference}) = {r.base:.4f} · ΣSHAP = {r.sum_shap:+.4f} · "
                f"toplamsallık hatası {r.add_err:.2e} · {r.n_evals} değerlendirme · {r.seconds:.1f} s"
                + (f" · tepe {r.peak_mem_mb:.0f} MB" if r.peak_mem_mb else "")
                + "".join(f" · {k} {v:+.4f}" for k, v in (r.groups or {}).items()) + compare
                + ("  \n_" + "; ".join(r.notes) + "_" if r.notes else "") + ("  \n(önbellekten)" if r.cached else ""))

    # ---------------------------------------------------------------- tümü
    def render(self, session, results, jobs) -> Rendering:
        out = Rendering()
        for i, (r, t) in enumerate(zip(results, jobs), 1):
            key = f"{i} · {r.label} · {r.target.get('label', '')}"[:150]
            if not r.ok:
                out.summaries[key] = f"**{r.label}** — {r.status}: {r.message}"
                continue
            panels, mass, badge = (self._full_panels if t.covers_image else self._window_panels)(session, r, t)
            out.panels[key], out.masses[f"{i} · {r.label}"] = panels, mass
            out.gallery += [(im, f"{i} · {r.label} — {name}") for name, im in panels.items() if name != SUMMARY]
            out.summaries[key] = self._summary(session, r, t, badge)
        out.mass_chart = viz.mass_chart(out.masses)
        out.location = viz.location_image(session.rgb, list(results))
        return out

    # ---------------------------------------------------------------- dosyalar
    def export(self, session, results, rendering: Rendering, cfg, cmp=None, cmp_img=None, tag="shap") -> list:
        rgb = session.rgb
        meta = dict(title=session.desc, image=f"{rgb.shape[1]}×{rgb.shape[0]}", source=session.desc,
                    config=dict(method=cfg.method, reference=cfg.reference, max_evals=cfg.max_evals, grad_nsamples=cfg.grad_nsamples),
                    device=self._compute.device, zero_gpu=self._compute.zero_gpu)
        extra = {"konum.png": rendering.location, "bolge_kutlesi.png": rendering.mass_chart}
        if cmp_img is not None:
            extra["karsilastirma.png"] = cmp_img
        return export_results(results, Path(tempfile.mkdtemp(prefix=f"ai515_{tag}_")), meta, rendering.panels, cmp, extra)

    def export_hires(self, session, results, jobs, outdir) -> list:
        """Tam görüntü sonuçları: natif çözünürlükte ısı haritası + bindirme PNG, float32 SHAP NPY, 300 dpi PNG + PDF yayın şekli."""
        files, rgb = [], session.rgb
        H0, W0 = rgb.shape[:2]
        for i, (r, t) in enumerate(zip(results, jobs), 1):
            if not r.ok or not t.covers_image:
                continue
            try:
                m = r.shap_map()
                v = viz.sym_vmax(m)
                heat = viz.diverging(m, v)
                ov = viz.blend(rgb, heat, 0.75, np.clip(np.abs(m) / v, 0, 1))
                stem = f"r{i:02d}_" + re.sub(r"[^A-Za-z0-9]+", "_", r.model).strip("_")
                files += viewer.export_native(outdir, stem, {"shap_isi_natif": heat, "bindirme_natif": ov}, {"shap_float32": m})
                kind = "döşemeli yerel mozaik (tam görüntü SHAP değil)" if t.is_tile else "tam görüntü SHAP"
                title = f"{r.label} · {kind} · {W0}×{H0} px · f(x)={r.fx:.3f} · E[f]={r.base:.3f} · ΣSHAP={r.sum_shap:+.3f}"
                files += viewer.publication_figure(rgb, m, title, outdir, stem, gt=self._gt(session), region=target_area(t, H0, W0))
            except Exception as e:  # noqa: BLE001 — ek dosyalar sonucu düşürmesin
                print("[XAI] yüksek çözünürlüklü dışa aktarım:", r.model, e)
        return files
