"""families.yolo — YOLO11 kutu dedektörü: yalnız tam görüntü kutu-güveni hedefi.

yolo_box_conf: seçilen kutuyla IoU ≥ 0.5 olan tahminlerin en yüksek güveni (tek sınıf: sahte bölge). Protokol modeling.yolo ile
aynıdır; kareler görüntüler arası toplu ve içerik özetiyle önbelleklidir.
"""
from __future__ import annotations

import importlib.util
import logging
from contextlib import contextmanager

import cv2
import numpy as np

from ....domain.metrics import image_score
from ....modeling.windows import pad_to, window_grid
from ....modeling.yolo import Yolo11
from ....runtime import torch
from ..grid import LRU, Evaluator, digest
from ..specs import ModelSpec
from ..targets import box_iou, full_window
from .base import FamilyExplainer

TILE, STRIDE, CONF, NMS_IOU = Yolo11.tile, Yolo11.stride, Yolo11.conf, Yolo11.iou


@contextmanager
def quiet_ultralytics():
    try:
        from ultralytics.utils import LOGGER
    except Exception:  # noqa: BLE001
        yield
        return
    level = LOGGER.level
    LOGGER.setLevel(logging.ERROR)
    try:
        yield
    finally:
        LOGGER.setLevel(level)


def predicted_boxes(pred):
    """(kutular [N, 4], güvenler [N])"""
    bl = pred.boxes or []
    return np.array([b for _, b in bl], np.float32).reshape(-1, 4), np.array([c for c, _ in bl], np.float32)


class BoxEvaluator(Evaluator):
    """full_size > 0: tam görüntü tek geçiş ('-full-' modeller)."""

    def __init__(self, model, device, full_size=0, cache=512, batch=16):
        self.model, self.device, self.full_size, self.batch = model, device, full_size, batch
        self.cache = LRU(cache)

    def _predict(self, tiles):
        cuda = self.device is not None and self.device.type == "cuda"
        kw = dict(conf=CONF, iou=NMS_IOU, verbose=False, device=0 if cuda else "cpu", half=cuda, imgsz=self.full_size or TILE)
        out = []
        with quiet_ultralytics():
            for j in range(0, len(tiles), self.batch):
                rs = self.model.predict(tiles[j:j + self.batch], **kw)
                out += [(r.boxes.xyxy.float().cpu().numpy(), r.boxes.conf.float().cpu().numpy()) for r in rs]
                self.forwards += len(rs)
        return out

    def detect(self, ims):
        """Görüntü başına (kutular, güvenler), orijinal koordinatlarda."""
        plans, todo, where = [], [], {}
        for im in ims:
            bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
            if self.full_size:
                tiles = [(0, 0, bgr)]
            else:
                img = pad_to(bgr, TILE)
                tiles = [(y, x, img[y:y + TILE, x:x + TILE]) for y, x in window_grid(*img.shape[:2], TILE, STRIDE)]
            got = []       # (y, x, kuyruk sırası, önbellekteki tespit)
            for y, x, tile in tiles:
                tile = np.ascontiguousarray(tile)
                k = digest(tile)
                v = self.cache.get(k)
                if v is None and k not in where:
                    where[k] = len(todo); todo.append(tile)
                got.append((y, x, where.get(k), v))
            plans.append((im.shape[:2], got))
        outs = self._predict(todo) if todo else []
        for k, idx in where.items():
            self.cache.put(k, outs[idx])
        return [self._merge(hw, [(y, x, *(outs[idx] if v is None else v)) for y, x, idx, v in got]) for hw, got in plans]

    @staticmethod
    def _merge(hw, tiles):
        from torchvision.ops import nms
        H0, W0 = hw
        found = [(b + np.array([x, y, x, y], np.float32), c) for y, x, b, c in tiles if len(b)]
        if not found:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
        b = np.concatenate([f[0] for f in found]); c = np.concatenate([f[1] for f in found])
        if len(tiles) > 1:
            keep = nms(torch.from_numpy(b), torch.from_numpy(c), NMS_IOU).numpy(); b, c = b[keep], c[keep]
        b = b.copy(); b[:, [0, 2]] = b[:, [0, 2]].clip(0, W0); b[:, [1, 3]] = b[:, [1, 3]].clip(0, H0)
        return b, c

    def values(self, ims, target):
        ref = target.patches[0]
        return [max((float(s) for bb, s in zip(b.tolist(), c) if box_iou(bb, ref) >= 0.5), default=0.0) for b, c in self.detect(ims)]


class YoloExplainer(FamilyExplainer):
    kind, title, prep, explains_windows = "yolo", "YOLO11", "yolo", False

    def availability(self):
        if importlib.util.find_spec("ultralytics") is not None:
            return "OK", ""
        return "UNSUPPORTED", "ultralytics paketi bu ortamda yok (tam YOLO çıkarımı yapılamaz)"

    def spec(self, name, label, in_ch, status, reason):
        return ModelSpec(name, label, self.kind, "object-detection", 3, TILE,
                         f"natif {TILE} kare / {STRIDE} adım · RGB/255 · conf {CONF} · kareler arası NMS iou {NMS_IOU}",
                         "kutu + güven (tek sınıf: sahte bölge)", "görüntü skoru = en yüksek kutu güveni",
                         "PartitionExplainer · ızgara maskesi · tam görüntü (kutu güveni hedefi)", "", status, reason)

    def score(self, pred):
        return image_score(pred.probability)

    def table_cells(self, spec, pred, calibrated):
        boxes = pred.boxes or []
        found = f"{pred.n_boxes} kutu · en yüksek güven {boxes[0][0]:.3f}" if boxes else "kutu yok"
        return {"Patch sayısı": None, "Tespit bölgesi (τ*)": found + ("" if calibrated else " · eşik kalibre değil")}

    def _box_target(self, spec, box, H0, W0, label, source, conf=None):
        t = full_window(spec.name, "yolo_box_conf", self.prep, H0, W0, 1.0, label, source, conf)
        t.patches = [[float(v) for v in box]]
        return t

    def full_decision(self, spec, pred, H0, W0):
        boxes, conf = predicted_boxes(pred)
        if not len(conf):
            return None
        i = int(np.argmax(conf))
        return self._box_target(spec, boxes[i], H0, W0, f"tam görüntü · en güvenli kutu conf {conf[i]:.3f} @ {[int(v) for v in boxes[i]]}", "karar",
                                float(conf[i]))

    def full_detections(self, spec, pred, H0, W0, k):
        boxes, conf = predicted_boxes(pred)
        picked, out = [], []
        for i in np.argsort(-conf):
            b = [float(v) for v in boxes[i]]
            if all(box_iou(b, q) < 0.5 for q in picked):
                picked.append(b)
                out.append(self._box_target(spec, b, H0, W0, f"tam görüntü · kutu {len(picked)} conf {conf[i]:.3f} @ {[int(v) for v in b]}", "tespit",
                                            float(conf[i])))
            if len(picked) >= k:
                break
        return out

    def full_gt(self, spec, box, H0, W0):
        return self._box_target(spec, box, H0, W0, f"tam görüntü · GT kutusuyla IoU ≥ 0.5 kutuların maks güveni · {box}", "gt")

    def full_evaluator(self, spec):
        return BoxEvaluator(self._store.get(spec.name).module, self._store.device, Yolo11.full_size if "-full-" in spec.name else 0)

    def full_seconds(self, spec, t):   # ≈ 25 ms/kare
        return 0.025 * (1 if "-full-" in t.model else len(window_grid(max(t.h, TILE), max(t.w, TILE), TILE, STRIDE)))
