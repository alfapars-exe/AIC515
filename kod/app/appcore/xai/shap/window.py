"""xai.shap.window — pencere / patch açıklayıcıları.

* PartitionExplainer (birincil): modelden bağımsız, hiyerarşik Owen değerleri; maskers.Image ile referans
  (authentic eş dizisi / blur / inpaint). Toplamsallık: ΣSHAP = f(x) − f(referans) (kesin).
* GradientExplainer (ikincil): beklenen gradyanlar, fp32, model-girdi uzayında; 5 kanallı U-Net'te kanal grubu
  katkıları (RGB / FFT-HP / Laplacian) ayrı raporlanır. Model parametrelerinin gradyanı tutulmaz.
* DeepExplainer kullanılmaz: torchvision BasicBlock aynı ReLU(inplace) modülünü iki kez çağırır + artık toplama;
  shap'ın DeepLIFT kancaları bunu doğru işlemez.
"""
from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager

import cv2
import numpy as np

from ...runtime import torch
from .config import REF_LABEL, ExplainConfig
from .results import ExplanationResult
from .targets import TargetSpec


def to_u8_batch(X):
    X = np.asarray(X)
    return X if X.dtype == np.uint8 else np.clip(np.rint(X), 0, 255).astype(np.uint8)


def model_fingerprint(model):
    """state_dict sha256 — SHAP öncesi/sonrası ağırlıkların değişmediğini doğrulamak için."""
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def frozen_params(model):
    """Gradyan açıklaması sırasında parametre gradyanı birikmesin (param.grad None kalır); bayraklar geri yüklenir."""
    flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, f in zip(model.parameters(), flags):
            p.requires_grad_(f)


@contextmanager
def measured(result: ExplanationResult, device):
    """Süreyi ve GPU tepe belleğini sonuca yazar."""
    cuda = device is not None and device.type == "cuda"
    t0 = time.time()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    yield
    result.seconds = time.time() - t0
    result.peak_mem_mb = float(torch.cuda.max_memory_allocated() / 2 ** 20) if cuda else None


class WindowAdapter(ABC):
    """Görüntü penceresi → skaler hedef. Alt sınıf yalnız modelin ileri geçişini ve hedef indirgemesini bilir."""

    def __init__(self, spec, model, in_ch, device):
        self.spec, self.model, self.in_ch, self.device = spec, model, in_ch, device

    @abstractmethod
    def predict_batch(self, X, target: TargetSpec, prepared) -> np.ndarray:
        """NHWC 0–255 pencereler → (N, 1) olasılık; çıkarımla özdeş yol (Partition ve f(x) için).
        prepared: pencerenin kesildiği hazırlanmış görüntü."""

    @abstractmethod
    def torch_input(self, win_u8, target, prepared):
        """Model-girdi uzayında (1, C, h, w) fp32 tensör (Gradient için)."""

    @abstractmethod
    def torch_target(self, x, target):
        """Türevlenebilir hedef: (N, C, h, w) → (N, 1)."""

    def notes(self, target, prepared) -> list[str]:
        return []

    def explain(self, win_u8, ref_u8, ref_kind, target: TargetSpec, cfg: ExplainConfig, prepared) -> ExplanationResult:
        res = ExplanationResult(self.spec.name, self.spec.label, self.spec.family, cfg.method, target.to_dict(),
                                REF_LABEL.get(ref_kind, ref_kind), notes=list(target.notes))
        run = self._explain_gradient if cfg.method == "gradient" else self._explain_partition
        with measured(res, self.device):
            run(res, win_u8, ref_u8, ref_kind, target, cfg, prepared)
        return res

    def _explain_partition(self, res, win_u8, ref_u8, ref_kind, target, cfg, prepared):
        import shap
        counter = {"n": 0}

        def f(X):
            counter["n"] += len(X)
            return self.predict_batch(X, target, prepared)

        x = win_u8.astype(np.float32)
        mask_value = ref_u8.astype(np.float32) if ref_kind == "authentic" else ("inpaint_telea" if ref_kind == "inpaint" else "blur(32,32)")
        explainer = shap.PartitionExplainer(f, shap.maskers.Image(mask_value, x.shape))
        ev = explainer(x[None], max_evals=int(cfg.max_evals), batch_size=int(cfg.batch_size), silent=True)
        vals = np.asarray(ev.values, dtype=np.float32)[0]
        if vals.ndim == 4:
            vals = vals[..., 0]
        self._store(res, vals, float(self.predict_batch(x[None], target, prepared)[0, 0]),
                    float(np.asarray(ev.base_values, dtype=np.float64).ravel()[0]), counter["n"])

    def _explain_gradient(self, res, win_u8, ref_u8, ref_kind, target, cfg, prepared):
        import shap
        if ref_kind == "inpaint":
            res.notes.append("Gradient için inpaint referansı tanımsız → blur(32,32) kullanıldı")
            ref_kind = "blur"; res.reference = REF_LABEL["blur"]
        if ref_kind != "authentic":
            ref_u8 = cv2.blur(win_u8, (32, 32))
        adapter = self

        class _Wrap(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.m = adapter.model

            def forward(self, x):
                return adapter.torch_target(x, target)

        wrap = _Wrap().eval()
        x = self.torch_input(win_u8, target, prepared)
        bg = self.torch_input(ref_u8, target, prepared)
        with frozen_params(self.model), torch.enable_grad():
            ge = shap.GradientExplainer(wrap, bg, batch_size=max(1, int(cfg.batch_size)))
            sv = ge.shap_values(x, nsamples=int(cfg.grad_nsamples), rseed=int(cfg.seed))
            with torch.no_grad():
                fx = float(wrap(x).float().reshape(-1)[0]); base = float(wrap(bg).float().reshape(-1)[0])
        sv = np.asarray(sv[0] if isinstance(sv, list) else sv, dtype=np.float32)
        if sv.ndim == 5:
            sv = sv[..., 0]
        vals = np.transpose(sv[0], (1, 2, 0))           # (h, w, C)
        self._store(res, vals, fx, base, int(cfg.grad_nsamples))
        res.notes.append("Gradient: beklenen gradyanlar (fp32, model-girdi uzayı); toplamsallık yaklaşık")
        if vals.shape[-1] == 5:
            res.groups = {"RGB": float(vals[..., :3].sum()), "FFT-HP": float(vals[..., 3].sum()), "Laplacian": float(vals[..., 4].sum())}
        else:
            res.groups = {"RGB": float(vals.sum())}

    @staticmethod
    def _store(res, vals, fx, base, n_evals):
        res.values = vals.astype(np.float16)
        res.fx, res.base = fx, base
        res.sum_shap = float(vals.astype(np.float64).sum())
        res.add_err = abs(base + res.sum_shap - fx)
        res.n_evals = n_evals
