"""xai.shap.runner — açıklama işlerini yürütür (GPU görevinin içinde çağrılır). Dönüş yalnız numpy + meta veridir; bir modelin hatası
diğerlerini durdurmaz.

Döşemeli yerel SHAP (tile_mosaic): görüntü örtüşen pencerelere bölünür, HER pencere kendi pencere skorunu aynı referans türüyle açıklar
ve haritalar kosinüs ağırlıklarıyla birleştirilir. Taban değerleri pencereden pencereye farklıdır; bu harita YEREL bir açıklama
mozaiğidir ve tam görüntü SHAP olarak SUNULMAZ.
"""
from __future__ import annotations

import cv2
import numpy as np

from ...modeling.windows import pad_to
from ...runtime import torch
from .config import REF_LABEL, ExplainConfig, XAIUnsupported, resolve_reference
from .grid import cosine_weight, grid_explain, to_original
from .registry import ExplainerRegistry
from .results import ExplanationResult
from .targets import INPUT_SPACES, WINDOW, unpadded, valid_mask
from .window import measured

TILE_OVERLAP, TILE_CELL = 128, 4


class ExplanationRunner:
    def __init__(self, registry: ExplainerRegistry, device):
        self.registry = registry
        self.device = device

    def run(self, jobs, rgb, auth, cfg: ExplainConfig) -> list[ExplanationResult]:
        auth = auth if auth is not None and auth.shape == rgb.shape else None
        prepared, out = {}, []
        for t in jobs:
            out.append(self._guarded(t, rgb, auth, cfg, prepared))
            if self.device is not None and self.device.type == "cuda":
                torch.cuda.empty_cache()
        return out

    def _guarded(self, t, rgb, auth, cfg, prepared):
        try:
            spec, ex = self.registry.spec(t.model), self.registry.explainer(t.model)
            ref_kind, ref_note = resolve_reference(cfg.reference, auth is not None)
            if t.is_tile:
                r = self._tiles(t, spec, ex, rgb, auth, cfg, ref_kind)
            elif t.is_full:
                r = self._full(t, spec, ex, rgb, auth, cfg, ref_kind)
            else:
                r = self._window(t, spec, ex, rgb, auth, cfg, ref_kind, ref_note, prepared)
                ref_note = ""
            if ref_note:
                r.notes.append(ref_note)
            return r
        except XAIUnsupported as e:
            return self._failed(t, cfg, "UNSUPPORTED", str(e))
        except Exception as e:  # noqa: BLE001
            return self._failed(t, cfg, "FAIL", f"{type(e).__name__}: {e}")

    def _failed(self, t, cfg, status, message):
        spec = self.registry.spec(t.model)
        return ExplanationResult(t.model, spec.label if spec else t.model, spec.family if spec else "?", cfg.method, t.to_dict(), "—",
                                 status=status, message=message)

    # ---------------------------------------------------------------- pencere / patch
    @staticmethod
    def _window(t, spec, ex, rgb, auth, cfg, ref_kind, ref_note, prepared):
        adapter = ex.window_adapter(spec)
        if t.prep not in prepared:
            prepare = INPUT_SPACES[t.prep].prepare
            prepared[t.prep] = (prepare(rgb)[0], prepare(auth)[0] if auth is not None else None)
        img, auth_img = prepared[t.prep]
        win = np.ascontiguousarray(t.crop(img))
        ref = np.ascontiguousarray(t.crop(auth_img)) if ref_kind == "authentic" else None
        r = adapter.explain(win, ref, ref_kind, t, cfg, img)
        r.notes += ([ref_note] if ref_note else []) + adapter.notes(t, img)
        return r

    # ---------------------------------------------------------------- tam görüntü
    @staticmethod
    def _new_result(t, spec, ref_kind):
        return ExplanationResult(spec.name, spec.label, spec.family, "partition", t.to_dict(), REF_LABEL.get(ref_kind, ref_kind), notes=list(t.notes))

    @staticmethod
    def _inputs(t, rgb, auth, ref_kind, res):
        """(görüntü, referans): açıklama uzayında, dolgusuz."""
        x = unpadded(t.prep, rgb)
        if ref_kind == "authentic" and auth is not None:
            return x, unpadded(t.prep, auth)
        if ref_kind == "inpaint":
            res.notes.append("tam görüntüde inpaint referansı maskeye bağlı yeniden hesaplanamaz → blur(32,32)")
            res.reference = REF_LABEL["blur"]
        return x, cv2.blur(x, (32, 32))

    @staticmethod
    def _store(res, values, fx, base, add_err, n_evals):
        res.values = values[..., None].astype(np.float32)
        res.fx, res.base, res.add_err, res.n_evals = fx, base, add_err, n_evals
        res.sum_shap = float(values.sum())

    def _full(self, t, spec, ex, rgb, auth, cfg, ref_kind):
        H0, W0 = rgb.shape[:2]
        res = self._new_result(t, spec, ref_kind)
        if cfg.method == "gradient":
            res.notes.append("tam görüntüde Gradient desteklenmez (ızgara maskeli Partition kullanıldı)")
        with measured(res, self.device):
            x, ref = self._inputs(t, rgb, auth, ref_kind, res)
            ev = ex.full_evaluator(spec)
            budget = int(t.budget or cfg.max_evals)
            if budget < int(cfg.max_evals):
                res.notes.append(f"değerlendirme bütçesi süre sınırı nedeniyle {cfg.max_evals} → {budget}")
            g = grid_explain(ev, t, x, ref, budget, cfg.batch_size)
            fref = float(ev.value(ref, t))
            m = to_original(g.values, H0, W0)
            self._store(res, m, g.fx, g.base, abs(g.base + float(m.sum()) - g.fx), g.n_evals)
        gh, gw = g.grid
        res.target = {**res.target, "window": [0, 0, H0, W0], "scale": 1.0, "full": True, "grid": [gh, gw], "cell_px": g.cell,
                      "model_forwards": ev.forwards, "f_reference": fref}
        res.notes.append(f"tam görüntü: {W0}×{H0} px · ızgara {gw}×{gh} hücre ({g.cell} px) · {ev.forwards} model ileri geçişi "
                         f"(önbellekle) · E[f] = f(referans) = {fref:.4f} (açıklayıcı tabanı {g.base:.4f})")
        return res

    # ---------------------------------------------------------------- döşemeli yerel mozaik
    def _tiles(self, t, spec, ex, rgb, auth, cfg, ref_kind):
        H0, W0 = rgb.shape[:2]
        res = self._new_result(t, spec, ref_kind)
        with measured(res, self.device):
            x, ref = self._inputs(t, rgb, auth, ref_kind, res)
            h, w = x.shape[:2]
            xp, rp = pad_to(x, WINDOW), pad_to(ref, WINDOW)
            acc = np.zeros(xp.shape[:2], np.float64); wsum = np.zeros_like(acc)
            weight = cosine_weight(WINDOW, WINDOW, TILE_OVERLAP // 2)
            tiles = []
            for tt, ev in ex.tile_jobs(spec, xp, TILE_OVERLAP):
                tt.valid = valid_mask(tt.y, tt.x, tt.h, tt.w, h, w)
                g = grid_explain(ev, tt, tt.crop(xp), tt.crop(rp), int(t.budget or cfg.max_evals), cfg.batch_size, cell=TILE_CELL)
                tt.crop(acc)[...] += g.values * weight; tt.crop(wsum)[...] += weight
                total = float(g.values.sum())
                tiles.append(dict(y=int(tt.y), x=int(tt.x), fx=g.fx, base=g.base, sum=total, add_err=abs(g.base + total - g.fx), evals=g.n_evals))
            mosaic = to_original((acc / np.maximum(wsum, 1e-12))[:h, :w], H0, W0)
            covered = bool((wsum[:h, :w] > 0).all())
            self._store(res, mosaic, float(np.mean([d["fx"] for d in tiles])), float(np.mean([d["base"] for d in tiles])),
                        float(max(d["add_err"] for d in tiles)), int(sum(d["evals"] for d in tiles)))
        bases = [d["base"] for d in tiles]
        res.target = {**res.target, "window": [0, 0, H0, W0], "scale": 1.0, "full": False, "mosaic": True, "tiles": tiles, "covered": covered,
                      "base_spread": float(np.ptp(bases))}
        res.notes.append(f"{len(tiles)} pencere · kapsama {'tam' if covered else 'EKSİK'} · pencere tabanları E[f] "
                         f"{min(bases):.3f}–{max(bases):.3f} (fark {np.ptp(bases):.3f}) · pencere başına toplamsallık hatası ≤ {res.add_err:.1e}"
                         " · f(x)/E[f] sütunları pencere ORTALAMASIDIR; harita yerel açıklamaların mozaiğidir, tam görüntü SHAP değildir")
        return res
