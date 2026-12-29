"""modeling.yolo — YOLO11 kutu dedektörü (phase3_yolo/infer_to_maps.py protokolü).

Natif çözünürlükte 1024 kare / 768 adım ('-full-' modelde tam görüntü 1280), kareler arası NMS; her kutu güveniyle haritaya
boyanır (örtüşmede maksimum) → segmentasyon modelleriyle aynı ölçütler kullanılabilir.
"""
from __future__ import annotations

import os
import re
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from ..domain.entities import LocalizationPrediction
from ..runtime import torch
from .base import CheckpointSource, LoadedModel, Localizer
from .registry import register_family
from .windows import pad_to, window_grid

_NAME = re.compile(r"aiforge-(?P<d>[a-z_]+)-yolo11(?P<a>[nsm])-img(?P<i>\d+)-(?P<g>[a-z]+)-s(?P<s>\d+)")


def paint_boxes(shape, boxes, conf) -> np.ndarray:
    """Kutuları güvenleriyle boyar (düşükten yükseğe; örtüşmede maksimum)."""
    p = np.zeros(shape, np.float32)
    for (x0, y0, x1, y1), s in sorted(zip(boxes.tolist(), conf.tolist()), key=lambda t: t[1]):
        ys, xs = slice(int(y0), int(np.ceil(y1))), slice(int(x0), int(np.ceil(x1)))
        p[ys, xs] = np.maximum(p[ys, xs], s)
    return p


@register_family
class Yolo11(Localizer):
    kind, task = "yolo", "kutu tespiti"
    tile, stride, conf, iou, batch, full_size = 1024, 768, 0.001, 0.6, 8, 1280
    sources = (CheckpointSource("YOLO", "phase3_yolo", "aiforge-*.pt", 30, r"(_stem$|-s4[34]$)"),)  # tohum tekrarları ve katman dökümleri gizli

    def label(self, stem):
        m = _NAME.match(stem)
        if not m:
            return f"YOLO11 · {stem}"
        d = m.group("d")
        how = ("tam görüntü 1280" if d == "full" else "kare 1024") + (" · yalnız Gemini" if "geminionly" in d else "") + \
              (" · +authentic kare" if "authneg" in d else "") + (" · varsayılan aug" if m.group("g") == "default" else "")
        return f"YOLO11{m.group('a')} · kutu tespiti, {how} (Faz 3, s{m.group('s')})"

    def load(self, stem, path, device):
        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "Ultralytics"))
        from ultralytics import YOLO  # yalnız YOLO seçildiğinde gerekir
        m = YOLO(str(path))
        if device is not None:
            m.to(device)
        return LoadedModel(m, 3, self.kind)

    def predict(self, model, stem, rgb_u8, device):
        H0, W0 = rgb_u8.shape[:2]
        t0 = time.time()
        dev = 0 if (device is not None and device.type == "cuda") else "cpu"
        kw = dict(conf=self.conf, iou=self.iou, verbose=False, device=dev, half=(dev != "cpu"))
        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        detect = self._detect_full if "-full-" in stem else self._detect_tiled
        b, c, n_windows = detect(model.module, bgr, kw)
        if len(b):
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, W0); b[:, [1, 3]] = b[:, [1, 3]].clip(0, H0)
        top = sorted(zip(c.tolist(), b.tolist()), reverse=True)[:10]
        return LocalizationPrediction(paint_boxes((H0, W0), b, c), n_windows=n_windows, seconds=time.time() - t0, n_boxes=int(len(b)),
                                      boxes=[(round(s, 3), [int(v) for v in bx]) for s, bx in top])

    def _detect_full(self, yolo, bgr, kw):
        r = yolo.predict(bgr, imgsz=self.full_size, **kw)[0]
        return r.boxes.xyxy.float().cpu().numpy(), r.boxes.conf.float().cpu().numpy(), 1

    def _detect_tiled(self, yolo, bgr, kw):
        from torchvision.ops import nms
        tile = self.tile
        img = pad_to(bgr, tile)
        wins = window_grid(*img.shape[:2], tile, self.stride)
        bl, cl = [], []
        for i in range(0, len(wins), self.batch):
            chunk = wins[i:i + self.batch]
            outs = yolo.predict([np.ascontiguousarray(img[y:y + tile, x:x + tile]) for (y, x) in chunk], imgsz=tile, **kw)
            for (y, x), r in zip(chunk, outs):
                bb = r.boxes.xyxy.float().cpu().numpy()
                if len(bb):
                    bl.append(bb + np.array([x, y, x, y], np.float32)); cl.append(r.boxes.conf.float().cpu().numpy())
        if not bl:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), len(wins)
        b, c = np.concatenate(bl), np.concatenate(cl)
        keep = nms(torch.from_numpy(b), torch.from_numpy(c), self.iou).numpy()
        return b[keep], c[keep], len(wins)
