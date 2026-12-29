"""families.segmentation — U-Net / DeepLabV3+: pencere skoru, tespit bölgesi ve GT kutusu hedefleri.

Tam görüntü: full_image_score (tam haritanın top-%1 ortalaması = görüntü kararı skoru) · full_region_mean (τ* üstü bağlı bileşenin
ortalaması) · full_gt_bbox_mean (GT kutusu içi ortalama). Çıkarım protokolü modeling.segmentation ile aynıdır.
"""
from __future__ import annotations

import numpy as np

from ....domain.frequency import project_freq_channels
from ....domain.metrics import image_score
from ....modeling.segmentation import window_forward
from ....modeling.windows import norm_chw, pad_to, window_grid
from ....runtime import torch
from ..config import XAIUnsupported
from ..grid import LRU, Evaluator, digest
from ..specs import ModelSpec
from ..targets import (INPUT_SPACES, MAX_SIDE, WINDOW, WINDOW_STRIDE, TargetSpec, box_mask, full_window, map_regions, tile_grid, to_input_mask,
                       top1_centroid, valid_mask, window_at)
from ..window import WindowAdapter, to_u8_batch
from .base import FamilyExplainer


def train_gt_of(name: str) -> str:
    """Modelin eğitildiği GT türü (piksel eşiği seçimi)."""
    stem = name.split("/", 1)[-1]
    for prefix, gt in (("unet_bbox", "bbox"), ("unet_pixel", "pixel_eps8_morph"), ("unet_glyph", "glyph_v2")):
        if stem.startswith(prefix):
            return gt
    return ""


def region_mean(prob, region) -> float:
    return float(prob[region].mean()) if region is not None and region.any() else float("nan")


def frequency_in_context(im, context, y, x):
    """Pencere içeriği değişmiş bağlam görüntüsünde frekans kanalları, pencereye kırpılmış."""
    h, w = im.shape[:2]
    c = context.copy()
    c[y:y + h, x:x + w] = im
    return project_freq_channels(c)[:, y:y + h, x:x + w]


class SegmentationAdapter(WindowAdapter):
    """512×512 natif pencere. 5 kanallı modelde frekans kanalları her değerlendirmede maskelenmiş RGB'den yeniden
    hesaplanır (tüm görüntü üzerinde; büyük görüntüde pencere ± bağlam)."""
    FULL_CONTEXT_MAX_PX = 2_500_000
    CONTEXT_MARGIN = 256

    def _context(self, target, prepared):
        """(bağlam görüntüsü, pencerenin bağlam içindeki konumu, not)"""
        H, W = prepared.shape[:2]
        if H * W <= self.FULL_CONTEXT_MAX_PX:
            return prepared, (target.y, target.x), "tam görüntü"
        m = self.CONTEXT_MARGIN
        y0, x0 = max(0, target.y - m), max(0, target.x - m)
        y1, x1 = min(H, target.y + target.h + m), min(W, target.x + target.w + m)
        return prepared[y0:y1, x0:x1], (target.y - y0, target.x - x0), f"pencere ± {m} px bağlam"

    def notes(self, target, prepared):
        return ["frekans kanalları: " + self._context(target, prepared)[2]] if self.in_ch == 5 else []

    def _inputs(self, X, target, prepared):
        """NHWC uint8 pencereler → model girdisi (N, C, h, w) (pencere standartlaştırması ileri geçişte)."""
        xs = []
        for im in X:
            x = norm_chw(im)
            if self.in_ch == 5:
                context, pos, _ = self._context(target, prepared)
                x = np.concatenate([x, frequency_in_context(im, context, *pos)], 0)
            xs.append(x)
        return torch.from_numpy(np.stack(xs)).to(self.device)

    @staticmethod
    def _reduce(prob, target):
        if target.kind == "window_image_score":
            return image_score(prob[target.valid] if target.valid is not None else prob)
        if target.kind in ("region_mean", "gt_bbox_mean"):
            return region_mean(prob, target.region)
        raise XAIUnsupported(f"U-Net için hedef türü desteklenmiyor: {target.kind}")

    def predict_batch(self, X, target, prepared):
        X = to_u8_batch(X)
        out, bs = [], 8
        for i in range(0, len(X), bs):
            xb = self._inputs(X[i:i + bs], target, prepared)
            with torch.no_grad():
                pb = window_forward(self.model, self.in_ch, xb).float().cpu().numpy()
            out += [self._reduce(p, target) for p in pb]
        return np.asarray(out, np.float64)[:, None]

    def torch_input(self, win_u8, target, prepared):
        return self._inputs(win_u8[None], target, prepared).float()

    def torch_target(self, x, target):
        prob = window_forward(self.model, self.in_ch, x, amp=False)   # (N, h, w), fp32
        if target.kind == "window_image_score":
            v = prob[:, torch.from_numpy(target.valid).to(prob.device)] if target.valid is not None else prob.flatten(1)
            k = max(1, int(0.01 * v.shape[1]))
            return v.topk(k, dim=1).values.mean(dim=1, keepdim=True)
        return prob[:, torch.from_numpy(target.region).to(prob.device)].mean(dim=1, keepdim=True)


class _ForwardEvaluator(Evaluator):
    """Pencere tensörlerini toplu ileri geçirir, geçiş sayısını tutar."""

    def __init__(self, model, in_ch, device, batch=16):
        self.model, self.in_ch, self.device, self.batch = model, in_ch, device, batch

    def _forward(self, inputs):
        out = []
        for i in range(0, len(inputs), self.batch):
            xb = torch.from_numpy(np.stack([x() for x in inputs[i:i + self.batch]])).to(self.device)
            with torch.no_grad():
                pb = window_forward(self.model, self.in_ch, xb).float().cpu().numpy()
            self.forwards += len(pb)
            out += list(pb)
        return out


class FullMapEvaluator(_ForwardEvaluator):
    """Çıkarım protokolüyle tam olasılık haritası. Bir grup maskeli görüntünün TÜM pencereleri tek kuyrukta toplanır, aynı içerikli
    pencereler bir kez hesaplanır (önbellek + toplu içi tekilleştirme; 5 kanalda frekans kanalları küresel olduğundan kapalı)."""

    def __init__(self, model, in_ch, device, cache_windows=96, batch=16):
        super().__init__(model, in_ch, device, batch)
        self.cache = LRU(cache_windows) if in_ch == 3 else None

    @staticmethod
    def _input(tile, freq=None):
        return lambda: norm_chw(tile) if freq is None else np.concatenate([norm_chw(tile), freq], 0)

    def probabilities(self, ims):
        win = WINDOW
        plans, todo, pending = [], [], {}
        for im in ims:
            img = pad_to(im, win)
            H, W = img.shape[:2]
            fc = project_freq_channels(img) if self.in_ch == 5 else None
            got = []       # (y, x, kuyruk sırası, önbellekteki harita)
            for y, x in window_grid(H, W, win, WINDOW_STRIDE):
                tile = img[y:y + win, x:x + win]
                if self.cache is None:
                    todo.append(self._input(tile, fc[:, y:y + win, x:x + win]))
                    got.append((y, x, len(todo) - 1, None))
                    continue
                key = digest(tile)
                p = self.cache.get(key)
                if p is None and key not in pending:
                    pending[key] = len(todo); todo.append(self._input(tile))
                got.append((y, x, pending.get(key), p))
            plans.append((im.shape[:2], (H, W), got))
        outs = self._forward(todo)
        for key, idx in pending.items():
            self.cache.put(key, outs[idx])
        res = []
        for (h, w), (H, W), got in plans:
            acc = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
            for y, x, idx, cached in got:
                acc[y:y + win, x:x + win] += outs[idx] if cached is None else cached
                cnt[y:y + win, x:x + win] += 1
            res.append((acc / cnt)[:h, :w])
        return res

    def values(self, ims, target):
        reduce = image_score if target.kind == "full_image_score" else (lambda p: region_mean(p, target.region))
        return [float(reduce(p)) for p in self.probabilities(ims)]


class TileEvaluator(_ForwardEvaluator):
    """Döşeme hedefi: tek 512 pencerenin geçerli piksellerindeki top-%1 skoru (window_image_score ile aynı)."""

    def __init__(self, model, in_ch, device, context, origin):
        super().__init__(model, in_ch, device)
        self.context, self.origin = context, origin       # 5 kanal: frekans kanalları bağlam üzerinde

    def _input(self, im):
        def build():
            x = norm_chw(im)
            return np.concatenate([x, frequency_in_context(im, self.context, *self.origin)], 0) if self.in_ch == 5 else x
        return build

    def values(self, ims, target):
        return [float(image_score(p[target.valid] if target.valid is not None else p)) for p in self._forward([self._input(im) for im in ims])]


class SegmentationExplainer(FamilyExplainer):
    kind, title, prep = "unet", "U-Net", "unet"

    def spec(self, name, label, in_ch, status, reason):
        pre = f"{WINDOW} px pencere / {WINDOW_STRIDE} adım, örtüşme ort., uzun kenar > {MAX_SIDE} küçült · ImageNet norm"
        five = in_ch == 5
        return ModelSpec(name, label, self.kind, "segmentation", in_ch, WINDOW,
                         pre + (" · + FFT-HP & Laplacian (pencere başına standartlaştırma)" if five else ""), "sigmoid piksel olasılığı",
                         "görüntü skoru top-%1 ort. ≥ IMG_TAU (Youden-J); bölge = olasılık ≥ τ*",
                         "PartitionExplainer + maskers.Image" + (" (frekans kanalları maskelenmiş RGB'den yeniden hesaplanır)" if five else ""),
                         "GradientExplainer (fp32" + (", RGB / FFT-HP / Laplacian grup katkısı)" if five else ")"), status, reason, train_gt_of(name))

    def score(self, pred):
        return image_score(pred.probability)

    def _regions(self, spec, pred):
        tau = self._thresholds.pixel_threshold(spec.name, spec.train_gt or "bbox")
        return tau, map_regions(pred.probability, tau)

    def table_cells(self, spec, pred, calibrated):
        tau, regions = self._regions(spec, pred)
        return {"Patch sayısı": None, "Tespit bölgesi (τ*)": f"{len(regions)} (τ={tau:.2f})" + ("" if calibrated else " · eşik kalibre değil")}

    @staticmethod
    def _detection_text(j, r, tau):
        x0, y0, x1, y1 = r["bbox"]
        return f"tespit {j} · bölge güveni {r['conf']:.3f} · kutu ({x0},{y0},{x1},{y1}) · τ={tau:.2f}"

    # tam görüntü
    def _full(self, spec, kind, H0, W0, label, source, conf=None, region=None):
        s, (h, w), padded = INPUT_SPACES[self.prep].geometry(H0, W0)
        t = full_window(spec.name, kind, self.prep, h, w, s, label, source, conf)
        if region is not None:
            t.region = to_input_mask(region, s, (h, w), padded)[:h, :w]
        self._note_scale(t)
        return t

    @staticmethod
    def _note_scale(t):
        if t.scale != 1.0:
            t.notes.append(f"görüntü U-Net için {t.scale:.3f}× küçültüldü (uzun kenar > {MAX_SIDE}); SHAP orijinal "
                           "çözünürlüğe alan korunarak taşındı")

    def full_decision(self, spec, pred, H0, W0):
        sc = self.score(pred)
        return self._full(spec, "full_image_score", H0, W0, f"tam görüntü · görüntü skoru (top-%1) {sc:.3f}", "karar", sc)

    def full_detections(self, spec, pred, H0, W0, k):
        tau, regions = self._regions(spec, pred)
        return [self._full(spec, "full_region_mean", H0, W0, "tam görüntü · " + self._detection_text(j, r, tau), "tespit", r["conf"], r["mask"])
                for j, r in enumerate(regions[:k], 1)]

    def full_gt(self, spec, box, H0, W0):
        return self._full(spec, "full_gt_bbox_mean", H0, W0, f"tam görüntü · GT kutusu içi ortalama · {box}", "gt", region=box_mask(box, H0, W0))

    def full_evaluator(self, spec):
        m = self._store.get(spec.name)
        return FullMapEvaluator(m.module, m.in_channels, self._store.device)

    # pencere
    def _window(self, spec, cy, cx, H0, W0, kind, source, label, conf=None, region=None):
        s, (h, w), padded = INPUT_SPACES[self.prep].geometry(H0, W0)
        y, x, wh, ww = window_at(cy * s, cx * s, *padded)
        t = TargetSpec(spec.name, kind, self.prep, y, x, wh, ww, label=label, source=source, confidence=conf, scale=s, valid=valid_mask(y, x, wh, ww, h, w))
        if region is not None:
            full = to_input_mask(region, s, (h, w), padded)
            t.region = t.crop(full).copy()
            if full.sum() > t.region.sum():
                t.notes.append(f"bölgenin %{100 * (1 - t.region.sum() / max(1, full.sum())):.0f}'i pencere dışında kaldı")
            if not t.region.any():
                t.notes.append("bölge pencerede boş")
        if s != 1.0:
            t.notes.append(f"görüntü U-Net için {s:.3f}× küçültüldü (uzun kenar > {MAX_SIDE})")
        return t

    def decision(self, spec, pred, H0, W0):
        sc = self.score(pred)
        return self._window(spec, *top1_centroid(pred.probability), H0, W0, "window_image_score", "karar",
                            f"görüntü skoru {sc:.3f} · top-%1 merkezli pencere", sc)

    def detections(self, spec, pred, H0, W0, k):
        tau, regions = self._regions(spec, pred)
        out = []
        for j, r in enumerate(regions[:k], 1):
            x0, y0, x1, y1 = r["bbox"]
            out.append(self._window(spec, (y0 + y1) / 2, (x0 + x1) / 2, H0, W0, "region_mean", "tespit", self._detection_text(j, r, tau), r["conf"], r["mask"]))
        return out

    def gt(self, spec, box, H0, W0):
        return self._window(spec, (box[1] + box[3]) / 2, (box[0] + box[2]) / 2, H0, W0, "gt_bbox_mean", "gt", f"GT kutusu içi ortalama · {box}",
                            region=box_mask(box, H0, W0))

    def common(self, spec, center, why, H0, W0):
        return self._window(spec, *center, H0, W0, "window_image_score", "ortak", f"ortak pencere ({why}) · pencere görüntü skoru")

    def center(self, spec, pred):
        return (*top1_centroid(pred.probability), f"{spec.label} top-%1 merkezi")

    def window_adapter(self, spec):
        m = self._store.get(spec.name)
        return SegmentationAdapter(spec, m.module, m.in_channels, self._store.device)

    def tile(self, spec, H0, W0, overlap=128):
        t = super().tile(spec, H0, W0, overlap)
        self._note_scale(t)
        return t

    def tile_jobs(self, spec, padded, overlap):
        m = self._store.get(spec.name)
        for y, x in tile_grid(*padded.shape[:2], overlap=overlap):
            yield (TargetSpec(spec.name, "window_image_score", self.prep, y, x, WINDOW, WINDOW),
                   TileEvaluator(m.module, m.in_channels, self._store.device, padded if m.in_channels == 5 else None, (y, x)))

    # süre: 3 kanal ≈ 6 ms/pencere; 5 kanal + 0.25 s/MP (frekans kanalları her değerlendirmede tüm görüntüde CPU'da)
    def full_seconds(self, spec, t):
        n = len(window_grid(max(t.h, WINDOW), max(t.w, WINDOW), WINDOW, WINDOW_STRIDE))
        return n * 0.006 + (0.25 * t.h * t.w / 1e6 if spec.in_ch == 5 else 0.0)

    def tile_seconds(self, spec):
        return 0.016 if spec.in_ch == 5 else 0.004

    def window_seconds(self, spec, t):
        return 0.012 + (0.05 if spec.in_ch == 5 else 0.0)
