"""families.resnet — ResNet-18 patch sınıflandırıcısı: patch ve maks patch hedefleri.

Tam görüntü: full_max_patch (= uygulamanın görüntü kararı skoru) · full_patch (tek tespit patch'i; patch dışı pikseller etkisizdir →
SHAP 0) · full_gt_max_patch (GT kutusuyla kesişen patch'lerin maks skoru).
"""
from __future__ import annotations

import numpy as np

from ....modeling.windows import norm_chw, pad_to
from ....runtime import autocast, torch
from ..config import XAIUnsupported
from ..grid import LRU, Evaluator, digest
from ..specs import ModelSpec
from ..targets import (INPUT_SPACES, PATCH, PATCH_STRIDE, TargetSpec, box_iou, full_window, patch_grid, patches_in, tile_grid, valid_mask,
                       window_at)
from ..window import WindowAdapter, to_u8_batch
from .base import FamilyExplainer

NMS_IOU = 0.25


class PatchAdapter(WindowAdapter):
    def _forward(self, xb):
        with torch.no_grad(), autocast(self.device):
            return torch.sigmoid(self.model(xb).float()).squeeze(1)

    def _scores(self, xb):
        return np.concatenate([self._forward(xb[i:i + 64]).cpu().numpy() for i in range(0, len(xb), 64)])

    def predict_batch(self, X, target, prepared):
        X = to_u8_batch(X)
        if target.kind == "patch":
            xb = torch.from_numpy(np.stack([norm_chw(im) for im in X])).to(self.device)
            return self._scores(xb)[:, None].astype(np.float64)
        if target.kind == "window_max_patch":
            res = []
            for im in X:
                x = torch.from_numpy(norm_chw(im)).to(self.device)
                res.append(self._scores(torch.stack([x[:, dy:dy + PATCH, dx:dx + PATCH] for (dy, dx) in target.patches])).max())
            return np.asarray(res, np.float64)[:, None]
        raise XAIUnsupported(f"ResNet için hedef türü desteklenmiyor: {target.kind}")

    def torch_input(self, win_u8, target, prepared):
        return torch.from_numpy(norm_chw(win_u8))[None].to(self.device).float()

    def torch_target(self, x, target):
        if target.kind == "patch":
            return torch.sigmoid(self.model(x).float())
        outs = [torch.sigmoid(self.model(x[:, :, dy:dy + PATCH, dx:dx + PATCH]).float()) for (dy, dx) in target.patches]
        return torch.cat(outs, 1).max(dim=1, keepdim=True).values


class PatchEvaluator(Evaluator):
    """224 patch skorları (çıkarımla aynı ızgara); patch içeriğiyle önbellekli, görüntüler arası toplu."""

    def __init__(self, model, device, cache=400_000, batch=128):
        self.model, self.device, self.batch = model, device, batch
        self.cache = LRU(cache)

    def scores(self, ims, patches) -> list[np.ndarray]:
        res = [np.zeros(len(patches), np.float64) for _ in ims]
        todo, where = [], {}
        for ii, im in enumerate(ims):
            img = pad_to(im, PATCH)
            for pi, (y, x) in enumerate(patches):
                pt = img[y:y + PATCH, x:x + PATCH]
                k = digest(pt)
                v = self.cache.get(k)
                if v is not None:
                    res[ii][pi] = v
                elif k in where:
                    where[k][1].append((ii, pi))
                else:
                    where[k] = (len(todo), [(ii, pi)]); todo.append(pt)
        vals = np.zeros(len(todo), np.float64)
        for j in range(0, len(todo), self.batch):
            xb = torch.from_numpy(np.stack([norm_chw(pt) for pt in todo[j:j + self.batch]])).to(self.device)
            with torch.no_grad(), autocast(self.device):
                s = torch.sigmoid(self.model(xb).float()).squeeze(1).cpu().numpy()
            vals[j:j + len(s)] = s
            self.forwards += len(s)
        for k, (idx, locs) in where.items():
            self.cache.put(k, float(vals[idx]))
            for ii, pi in locs:
                res[ii][pi] = vals[idx]
        return res

    def values(self, ims, target):
        return [float(s.max()) if len(s) else float("nan") for s in self.scores(ims, target.patches)]


class ResNetExplainer(FamilyExplainer):
    kind, title, prep, center_priority = "resnet", "ResNet-18", "resnet", 1

    def spec(self, name, label, in_ch, status, reason):
        return ModelSpec(name, label, self.kind, "patch-classification", 3, PATCH,
                         f"{PATCH} px natif patch · ImageNet norm · kayan pencere adım {PATCH_STRIDE}", "sigmoid p(sahte) / patch",
                         "görüntü kararı: maks patch ≥ kalibre eşik (resnet_image_tau.json; yoksa 0.5)",
                         "PartitionExplainer + maskers.Image", "GradientExplainer (fp32)", status, reason)

    def score(self, pred):
        return max(s for s, _, _ in pred.scores)

    def table_cells(self, spec, pred, calibrated):
        return {"Patch sayısı": len(pred.scores)}

    @staticmethod
    def _picks(pred, k):
        """Az örtüşen en yüksek k patch: (sıra, skor, y, x)."""
        picked = []
        for s, y, x in sorted(pred.scores, key=lambda t: -t[0]):
            b = (x, y, x + PATCH, y + PATCH)
            if all(box_iou(b, q) < NMS_IOU for q in picked):
                picked.append(b)
                yield len(picked), float(s), int(y), int(x)
            if len(picked) >= k:
                return

    # tam görüntü
    def full_decision(self, spec, pred, H0, W0):
        smax = self.score(pred)
        t = full_window(spec.name, "full_max_patch", self.prep, H0, W0, 1.0, f"tam görüntü · görüntü skoru (maks patch) {smax:.3f}", "karar", smax)
        t.patches = patch_grid(H0, W0)
        return t

    def full_detections(self, spec, pred, H0, W0, k):
        out = []
        for j, s, y, x in self._picks(pred, k):
            t = full_window(spec.name, "full_patch", self.prep, H0, W0, 1.0, f"tam görüntü · tespit {j} · patch p={s:.3f} @ ({x},{y})", "tespit", s)
            t.patches = [(y, x)]
            out.append(t)
        return out

    def full_gt(self, spec, box, H0, W0):
        hit = [(y, x) for (y, x) in patch_grid(H0, W0) if not (x + PATCH <= box[0] or x >= box[2] or y + PATCH <= box[1] or y >= box[3])]
        t = full_window(spec.name, "full_gt_max_patch", self.prep, H0, W0, 1.0,
                        f"tam görüntü · GT kutusuyla kesişen {len(hit)} patch'in maks skoru · {box}", "gt")
        t.patches = hit
        return t

    def full_evaluator(self, spec):
        return PatchEvaluator(self._store.get(spec.name).module, self._store.device)

    # pencere
    def _patch(self, spec, s, y, x, H0, W0, source, label):
        return TargetSpec(spec.name, "patch", self.prep, y, x, PATCH, PATCH, source=source, confidence=s, label=label,
                          valid=valid_mask(y, x, PATCH, PATCH, H0, W0))

    def _window(self, spec, cy, cx, H0, W0, source, label):
        _, _, padded = INPUT_SPACES[self.prep].geometry(H0, W0)
        y, x, h, w = window_at(cy, cx, *padded)
        return TargetSpec(spec.name, "window_max_patch", self.prep, y, x, h, w, label=label, source=source, valid=valid_mask(y, x, h, w, H0, W0),
                          patches=patches_in(patch_grid(H0, W0), y, x, h, w))

    def decision(self, spec, pred, H0, W0):
        s, y, x = max(pred.scores, key=lambda t: t[0])
        return self._patch(spec, float(s), int(y), int(x), H0, W0, "karar", f"maks patch p={s:.3f} @ ({x},{y})")

    def detections(self, spec, pred, H0, W0, k):
        return [self._patch(spec, s, y, x, H0, W0, "tespit", f"tespit {j} · patch p={s:.3f} @ ({x},{y})") for j, s, y, x in self._picks(pred, k)]

    def gt(self, spec, box, H0, W0):
        return self._window(spec, (box[1] + box[3]) / 2, (box[0] + box[2]) / 2, H0, W0, "gt", "GT kutusu merkezli pencere · maks patch")

    def common(self, spec, center, why, H0, W0):
        return self._window(spec, *center, H0, W0, "ortak", f"ortak pencere ({why}) · maks patch")

    def center(self, spec, pred):
        _, y, x = max(pred.scores, key=lambda t: t[0])
        return y + PATCH / 2, x + PATCH / 2, "ResNet maks patch merkezi"

    def window_adapter(self, spec):
        m = self._store.get(spec.name)
        return PatchAdapter(spec, m.module, m.in_channels, self._store.device)

    def tile_jobs(self, spec, padded, overlap):
        ev = self.full_evaluator(spec)      # patch önbelleği döşemeler arasında paylaşılır
        H, W = padded.shape[:2]
        grid = patch_grid(H, W)
        for y, x in tile_grid(H, W, overlap=overlap):
            t = TargetSpec(spec.name, "window_max_patch", self.prep, y, x, 512, 512)
            t.patches = patches_in(grid, y, x, t.h, t.w)
            yield t, ev

    # süre
    def full_seconds(self, spec, t):
        return 0.0004 * max(1, len(t.patches or []))

    def tile_seconds(self, spec):
        return 0.003

    def window_seconds(self, spec, t):
        return 0.004 * (len(t.patches) if t.kind == "window_max_patch" else 1)

    def gradient_seconds(self, t):
        return 0.01 * max(1, len(t.patches or [1]))
