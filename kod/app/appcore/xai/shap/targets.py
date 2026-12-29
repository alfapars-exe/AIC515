"""xai.shap.targets — açıklama hedefleri: modelin gerçek tahmin çıktısından türetilen SKALER hedefler ve konumları.

Girdi uzayları (prep)
  "unet"   : U-Net'in gördüğü görüntü — uzun kenar > 4096 ise ölçeklenmiş, kısa kenarı < 512 ise sağ/alttan replicate dolgulu
  "resnet" : ResNet'in gördüğü görüntü — yalnız < 224 ise doldurulmuş, ölçekleme yok
  "yolo"   : orijinal görüntü (kareleme değerlendiricinin içinde)
Pencere (y, x, h, w) bu koordinatlardadır. `valid`: penceredeki gerçek (doldurulmamış) pikseller.

Pencere hedefleri (window.py)
  patch              : tek 224 patch'in p(sahte)'si                            (ResNet)
  window_max_patch   : penceredeki uygulama ızgarası patch'lerinin maks skoru  (ResNet, karşılaştırma modu)
  window_image_score : penceredeki geçerli piksellerin top-%1 ortalaması       (U-Net; domain.metrics.image_score tanımı)
  region_mean        : tespit bölgesi (bağlı bileşen) ortalama olasılığı       (U-Net)
  gt_bbox_mean       : GT kutusu içi ortalama olasılık                         (U-Net)
Tam görüntü hedefleri (FULL_KINDS) ve döşemeli yerel mozaik (TILE_KIND): bkz. grid.py ve runner.py.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ...domain.metrics import postprocess
from ...modeling.resnet import ResNet18
from ...modeling.segmentation import SegmentationFamily
from ...modeling.windows import pad_to, prepare_fullimage, window_grid

WINDOW, WINDOW_STRIDE, MAX_SIDE = SegmentationFamily.window, SegmentationFamily.stride, SegmentationFamily.max_side
PATCH, PATCH_STRIDE = ResNet18.patch, 112
FULL_KINDS = ("full_image_score", "full_region_mean", "full_gt_bbox_mean", "full_max_patch", "full_patch",
              "full_gt_max_patch", "yolo_box_conf")
TILE_KIND = "tile_mosaic"


@dataclass
class TargetSpec:
    model: str
    kind: str
    prep: str                         # unet | resnet | yolo
    y: int
    x: int
    h: int
    w: int
    label: str = ""
    source: str = "karar"             # karar | tespit | gt | ortak | döşeme
    confidence: Optional[float] = None
    region: Optional[np.ndarray] = None   # (h, w) bool — bölge ortalaması hedefleri
    valid: Optional[np.ndarray] = None    # (h, w) bool — doldurulmamış pikseller
    patches: Optional[list] = None        # patch konumları (dy, dx) ya da YOLO kutusu
    scale: float = 1.0                    # orijinal → hazırlanmış ölçek
    notes: list = field(default_factory=list)
    budget: Optional[int] = None          # süre sınırı nedeniyle düşürülmüş değerlendirme bütçesi

    @property
    def is_full(self) -> bool:
        return self.kind in FULL_KINDS

    @property
    def is_tile(self) -> bool:
        return self.kind == TILE_KIND

    @property
    def covers_image(self) -> bool:
        """Sonuç haritası orijinal görüntü boyutunda mı (tam görüntü ya da mozaik)?"""
        return self.is_full or self.is_tile

    def crop(self, img):
        return img[self.y:self.y + self.h, self.x:self.x + self.w]

    def key(self):
        rh = "" if self.region is None else hashlib.sha1(np.packbits(self.region).tobytes()).hexdigest()[:12]
        k = f"{self.model}|{self.kind}|{self.prep}|{self.y},{self.x},{self.h},{self.w}|{rh}"
        if self.patches:  # tam görüntü hedeflerinde pencere aynı, ayırt edici olan patch / kutu listesidir
            k += "|" + hashlib.sha1(repr([tuple(round(float(v), 1) for v in p) for p in self.patches]).encode()).hexdigest()[:12]
        if self.budget:
            k += f"|b{self.budget}"
        return k

    def to_dict(self):
        return dict(model=self.model, kind=self.kind, prep=self.prep, window=[self.y, self.x, self.h, self.w], label=self.label,
                    source=self.source, confidence=self.confidence, scale=self.scale,
                    region_px=None if self.region is None else int(self.region.sum()), notes=list(self.notes))


# ------------------------------------------------------------------ girdi uzayları
class ScaledInput:
    """modeling.windows.prepare_fullimage ile aynı formül."""

    def geometry(self, H0, W0):
        """(ölçek, (h, w) ölçeklenmiş, (Hp, Wp) doldurulmuş)"""
        s, h, w = 1.0, H0, W0
        if max(H0, W0) > MAX_SIDE:
            s = MAX_SIDE / max(H0, W0)
            h, w = max(1, int(round(H0 * s))), max(1, int(round(W0 * s)))
        return s, (h, w), (max(h, WINDOW), max(w, WINDOW))

    def prepare(self, rgb):
        """(görüntü, (h, w) dolgusuz boyut, ölçek)"""
        return prepare_fullimage(rgb, WINDOW, MAX_SIDE)


class PaddedInput:
    def __init__(self, side):
        self.side = side

    def geometry(self, H0, W0):
        return 1.0, (H0, W0), (max(H0, self.side), max(W0, self.side))

    def prepare(self, rgb):
        return pad_to(rgb, self.side), rgb.shape[:2], 1.0


INPUT_SPACES = {"unet": ScaledInput(), "resnet": PaddedInput(PATCH), "yolo": PaddedInput(1)}


def unpadded(prep, rgb):
    """Hazırlanmış görüntünün dolgusuz bölümü (tam görüntü açıklamalarının uzayı)."""
    img, (h, w), _ = INPUT_SPACES[prep].prepare(rgb)
    return np.ascontiguousarray(img[:h, :w])


# ------------------------------------------------------------------ geometri yardımcıları
def window_at(cy, cx, Hp, Wp, wh=WINDOW, ww=WINDOW):
    wh, ww = min(wh, Hp), min(ww, Wp)
    y = int(np.clip(int(round(cy - wh / 2)), 0, Hp - wh))
    x = int(np.clip(int(round(cx - ww / 2)), 0, Wp - ww))
    return y, x, wh, ww


def valid_mask(y, x, h, w, hv, wv):
    v = np.zeros((h, w), bool)
    v[:max(0, min(h, hv - y)), :max(0, min(w, wv - x))] = True
    return v


def as_bool(mask):
    return mask > 127 if mask.dtype == np.uint8 else mask.astype(bool)


def to_input_mask(mask, scale, hw, padded):
    """Orijinal koordinattaki ikili maske → hazırlanmış koordinat (en yakın komşu ölçek + sıfır dolgu)."""
    h, w = hw
    m = mask.astype(np.uint8)
    if scale != 1.0:
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    out = np.zeros(padded, bool)
    out[:h, :w] = m > 0
    return out


def mask_bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def box_mask(box, H0, W0):
    m = np.zeros((H0, W0), bool)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    m[max(0, y0):min(H0, y1), max(0, x0):min(W0, x1)] = True
    return m


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def patch_grid(H0, W0):
    """Uygulamanın ResNet kayan pencere ızgarası (hazırlanmış koordinatlar)."""
    _, _, (H, W) = INPUT_SPACES["resnet"].geometry(H0, W0)
    return window_grid(H, W, PATCH, PATCH_STRIDE)


def patches_in(grid, y, x, h, w):
    """Izgaranın pencereye tümüyle giren patch'leri, pencere koordinatında."""
    return [(gy - y, gx - x) for (gy, gx) in grid if gy >= y and gx >= x and gy + PATCH <= y + h and gx + PATCH <= x + w]


def tile_grid(h, w, win=WINDOW, overlap=128):
    """Örtüşen döşeme ızgarası (hazırlanmış koordinatlar). Kenarda son döşeme sona hizalanır → tüm görüntü kapsanır."""
    return window_grid(h, w, win, win - overlap)


def top1_centroid(prob):
    u = prob.ravel()
    k = max(1, int(0.01 * u.size))
    thr = np.partition(u, -k)[-k]
    ys, xs = np.where(prob >= thr)
    wts = prob[ys, xs] + 1e-6
    return float((ys * wts).sum() / wts.sum()), float((xs * wts).sum() / wts.sum())


def map_regions(prob, tau, min_px=9):
    """Eşik üstü bağlı bileşenler, güvene (ortalama olasılık) göre sıralı."""
    binm, _ = postprocess(prob, tau, 0, False)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binm.astype(np.uint8), connectivity=8)
    regs = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_px:
            continue
        msk = lab == i
        x0, y0, bw, bh = stats[i, :4]
        regs.append(dict(mask=msk, conf=float(prob[msk].mean()), area=int(msk.sum()), bbox=(int(x0), int(y0), int(x0 + bw), int(y0 + bh))))
    regs.sort(key=lambda r: (-r["conf"], -r["area"]))
    return regs


def full_window(name, kind, prep, h, w, scale, label, source, conf=None) -> TargetSpec:
    return TargetSpec(name, kind, prep, 0, 0, h, w, label=label, source=source, confidence=conf, scale=scale)


def window_mask(mask, t: TargetSpec):
    """Orijinal koordinattaki ikili maskeyi (GT / işaretçi) hedefin hazırlanmış penceresine taşı."""
    if mask is None:
        return None
    m = as_bool(mask)
    return t.crop(to_input_mask(m, *INPUT_SPACES[t.prep].geometry(*m.shape[:2])))


def target_area(t: TargetSpec, H0, W0):
    """Görselleştirme için hedefin orijinal koordinattaki alanı (bölge / patch / kutu)."""
    if t.kind in ("full_region_mean", "full_gt_bbox_mean"):
        if t.region is None:
            return None
        r = t.region.astype(np.uint8)
        return (r if r.shape == (H0, W0) else cv2.resize(r, (W0, H0), interpolation=cv2.INTER_NEAREST)) > 0
    if t.kind == "yolo_box_conf" and t.patches:
        return box_mask(t.patches[0], H0, W0)
    if t.kind == "full_patch" and t.patches:
        y, x = t.patches[0]
        return box_mask((x, y, x + PATCH, y + PATCH), H0, W0)
    return None
