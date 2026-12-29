"""xai.filters.analysis — ilk konvolüsyon katmanlarının çıktılarını modelin KENDİ ileri geçişinden toplar ve doğrular.

* "İlk katmanlar" sabit sayı değildir: yürütme sırasındaki Conv2d katmanları, çıkış çözünürlüğü girdinin en az 1/4'ü (birikimli
  adım ≤ 4) olduğu sürece alınır (ilk conv her zaman dahil; en fazla max_layers). Sınır aşılınca ileri geçiş durdurulur.
* Aynı katmanın gerçek girdisine checkpoint kernel'i F.conv2d ile bağımsız olarak da uygulanır, modelin çıktısıyla karşılaştırılır.
* Conv sonrası işlemler (BatchNorm → ReLU/SiLU) yalnızca gerçekten zincirleniyorsa (girdi = önceki aşamanın çıktısı, birebir) ayrı
  aşama olarak kaydedilir; artık (residual) toplama gibi araya giren işlemler zinciri kapatır.
* Ağırlıklar ve mimari değiştirilmez (eval + no_grad; analiz öncesi/sonrası SHA-256 karşılaştırılır).
"""
from __future__ import annotations

import math
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

import cv2
import numpy as np

from ...domain.imaging import to_rgb
from ...runtime import torch
from .loading import LoadedModel, ModelLoader, NoConvError, state_sha
from .regions import preprocess, select_region
from .stages import MODE_FULL

nn, F = torch.nn, torch.nn.functional

NORM_TYPES = (nn.BatchNorm2d, nn.GroupNorm, nn.InstanceNorm2d)
ACT_TYPES = (nn.ReLU, nn.ReLU6, nn.SiLU, nn.GELU, nn.LeakyReLU, nn.ELU, nn.Mish, nn.Hardswish, nn.PReLU,
             nn.Sigmoid, nn.Tanh, nn.Hardsigmoid)
MAX_STRIDE = 4.0
FULL_TILE, FULL_MARGIN = 1024, 64   # döşeme çekirdeği / kenar payı (32'nin katı; ilk katmanların alıcı alanından büyük)


class _Stop(Exception):
    """İlk katmanlar toplandı; ileri geçişi derin katmanlara ilerlemeden durdur."""


@dataclass
class LayerRecord:
    idx: int
    name: str
    conv: dict
    weight: np.ndarray                 # (out, in/groups, kh, kw) — checkpoint'ten
    bias: Optional[np.ndarray]
    out_stride: float
    out_shape: tuple
    stages: "OrderedDict[str, np.ndarray]" = field(default_factory=OrderedDict)
    stage_ops: dict = field(default_factory=dict)
    norm_params: Optional[dict] = None
    verify: dict = field(default_factory=dict)
    _stats: dict = field(default_factory=dict)

    @property
    def n_filters(self):
        return int(self.weight.shape[0])

    def stage_stats(self, st):
        """(min, maks, maks|·|)"""
        if st not in self._stats:
            a = self.stages[st]
            self._stats[st] = (float(a.min()), float(a.max()), float(np.abs(a).max()))
        return self._stats[st]


@dataclass
class Analysis:
    token: str
    model_key: str
    model_label: str
    arch: str
    family: str
    preprocess: str
    prep_desc: str
    region: np.ndarray
    mask: Optional[np.ndarray]
    region_desc: str
    x: Optional[np.ndarray]           # modele verilen (dolgulu) girdi tensörü (C, Hp, Wp); çok büyükse saklanmaz
    layers: list
    input_equal: bool
    device: str
    sec: float
    peak_gpu_mb: float
    store_dtype: str
    sha_before: str
    sha_after: str
    channel_names: list
    note: str = ""
    full: bool = False                # tam görüntü (natif, döşemeli)
    store_factor: int = 1             # saklama ölçeği (1 = natif çıktı çözünürlüğü; >1 alan ortalaması)
    n_tiles: int = 0

    @property
    def stored_mb(self) -> float:
        return sum(a.nbytes for L in self.layers for a in L.stages.values()) / 2 ** 20


class Trace(NamedTuple):
    layers: list
    input_equal: bool
    seconds: float
    peak_mb: float


class FullTrace(NamedTuple):
    layers: list
    input_equal: bool
    seconds: float
    peak_mb: float
    factor: int
    n_tiles: int
    prep_desc: str


def pick_device(choice: str = "otomatik", min_free_gb: float = 1.5) -> str:
    if choice == "CPU" or not torch.cuda.is_available():
        return "cpu"
    if str(choice).startswith("GPU"):
        return "cuda"
    try:
        free, _ = torch.cuda.mem_get_info()
        return "cuda" if free / 1e9 >= min_free_gb else "cpu"
    except Exception:  # noqa: BLE001
        return "cuda"


class _LayerRecorder:
    """İleri kancalar: conv → (norm) → (aktivasyon) zincirini kaydeder."""

    def __init__(self, lm: LoadedModel, x, valid_hw, max_layers, max_stride, store_dtype):
        self.lm, self.x = lm, x
        self.h, self.w = valid_hw
        self.max_layers, self.max_stride, self.dtype = max_layers, max_stride, store_dtype
        self.layers: list[LayerRecord] = []
        self.input_equal = None
        self._open: Optional[LayerRecord] = None      # zinciri süren katman
        self._prev = None                             # zincirdeki son çıktı
        self._pending = None                          # (modül adı, girdisi zincirin devamı mı)
        self._handles = []

    def __enter__(self):
        for name, m in self.lm.module.named_modules():
            if len(list(m.children())) > 0:
                continue
            if isinstance(m, nn.Conv2d):
                self._handles.append(m.register_forward_hook(self._conv_hook(name)))
            elif isinstance(m, NORM_TYPES) or isinstance(m, ACT_TYPES):
                self._handles.append(m.register_forward_pre_hook(self._pre_hook(name)))
                self._handles.append(m.register_forward_hook(self._post_hook(name, "norm" if isinstance(m, NORM_TYPES) else "act")))
            else:
                self._handles.append(m.register_forward_hook(lambda *_: self._close()))
        return self

    def __exit__(self, *_):
        for hd in self._handles:
            hd.remove()

    def _close(self):
        self._open = self._prev = None

    def _keep(self, t, ratio):
        hh, ww = int(math.ceil(self.h / ratio)), int(math.ceil(self.w / ratio))
        # copy=True ŞART: CPU'da .cpu()/.numpy() belleği paylaşır; sonraki yerinde (inplace) ReLU BN çıktısını ezerdi.
        return t[0, :, :hh, :ww].detach().float().cpu().numpy().astype(self.dtype, copy=True)

    def _ratio(self, out):
        return self.x.shape[-2] / out.shape[-2]

    @staticmethod
    def _independent_conv(m, xin, weight, bias):
        xi, pad = xin.float(), m.padding
        if m.padding_mode != "zeros":
            xi = F.pad(xi, m._reversed_padding_repeated_twice, mode=m.padding_mode)
            pad = 0
        return F.conv2d(xi, weight, bias, m.stride, pad, m.dilation, m.groups)

    def _conv_hook(self, name):
        def fn(m, inp, out):
            if not (torch.is_tensor(out) and out.dim() == 4):
                return
            ratio, n = self._ratio(out), len(self.layers)
            if n >= self.max_layers or (n > 0 and ratio > self.max_stride + 1e-6):
                raise _Stop()
            xin = inp[0]
            w, b = self.lm.ckpt_conv[name]
            w = w.to(xin.device)
            b = None if b is None else b.to(xin.device)
            o = out.float()
            diff = float((self._independent_conv(m, xin, w, b) - o).abs().max())
            scale = float(o.abs().max()) + 1e-12
            if n == 0:
                self.input_equal = bool(xin.shape == self.x.shape and torch.equal(xin.float(), self.x))
            rec = LayerRecord(
                idx=n, name=name,
                conv=dict(type=type(m).__name__, in_ch=m.in_channels, out_ch=m.out_channels, kernel=tuple(m.kernel_size),
                          stride=tuple(m.stride), padding=m.padding if isinstance(m.padding, str) else tuple(m.padding),
                          dilation=tuple(m.dilation), groups=m.groups, bias=m.bias is not None, padding_mode=m.padding_mode),
                weight=w.detach().cpu().numpy().copy(), bias=None if b is None else b.cpu().numpy().copy(),
                out_stride=float(ratio), out_shape=(int(out.shape[1]), int(math.ceil(self.h / ratio)), int(math.ceil(self.w / ratio))))
            rec.verify = dict(max_abs=diff, rel=diff / scale, out_absmax=scale,
                              weight_is_checkpoint=bool(torch.equal(m.weight.detach().float(), w)),
                              input_shape=tuple(xin.shape), output_shape=tuple(out.shape))
            rec.stages["conv"] = self._keep(out, ratio)
            self.layers.append(rec)
            self._open, self._prev = rec, o.clone()
        return fn

    def _pre_hook(self, name):
        def fn(m, inp):
            p = self._prev
            ok = p is not None and torch.is_tensor(inp[0]) and inp[0].shape == p.shape and torch.equal(inp[0].float(), p)
            self._pending = (name, ok)
        return fn

    def _post_hook(self, name, kind):
        def fn(m, inp, out):
            pend, self._pending = self._pending, None
            rec = self._open
            if rec is None or pend is None or pend[0] != name or not pend[1] or kind in rec.stages or \
                    (kind == "norm" and "act" in rec.stages) or not (torch.is_tensor(out) and out.dim() == 4):
                self._close()
                return
            rec.stages[kind] = self._keep(out, self._ratio(out))
            parent = rec.name.rsplit(".", 1)[0] + "." if "." in rec.name else ""
            shared = "" if name.startswith(parent) else ", paylaşımlı modül"
            rec.stage_ops[kind] = f"{name} ({type(m).__name__}{shared})"
            if kind == "norm" and isinstance(m, nn.BatchNorm2d):
                g, b, mu, var = (t.detach().float().cpu().numpy().copy() for t in (m.weight, m.bias, m.running_mean, m.running_var))
                rec.norm_params = dict(op=name, eps=float(m.eps), gamma=g, beta=b, mean=mu, var=var)
            if kind == "act":
                self._close()
            else:
                self._prev = out.detach().float().clone()
        return fn


@torch.no_grad()
def analyze(lm: LoadedModel, x, valid_hw, device="cpu", max_layers=6, max_stride=MAX_STRIDE, store_dtype=np.float32) -> Trace:
    """Tek ileri geçiş; x (1, C, Hp, Wp) ön işlenmiş girdi, valid_hw dolgusuz boyut."""
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    x_dev = x.to(dev, torch.float32)
    t0, peak = time.time(), 0.0
    with _LayerRecorder(lm, x_dev, valid_hw, max_layers, max_stride, store_dtype) as rec:
        try:
            lm.module.to(dev)
            if cuda:
                torch.cuda.reset_peak_memory_stats(dev)
            try:
                lm.module(x_dev)
            except _Stop:
                pass
            if cuda:
                torch.cuda.synchronize(dev)
                peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20
        finally:
            lm.module.to("cpu")
    layers, equal = rec.layers, bool(rec.input_equal)
    del x_dev, rec
    if cuda:
        torch.cuda.empty_cache()
    if not layers:
        raise NoConvError(f"{lm.spec.label}: forward sırasında hiçbir Conv2d çalışmadı — filtre üretilmez.")
    return Trace(layers, equal, time.time() - t0, peak)


def block_mean(a, f):
    """(C, h, w) ya da (h, w) → f×f blok ortalaması (kenar bloklar kısmi; tavan boyut)."""
    if f <= 1:
        return a
    two = a.ndim == 2
    if two:
        a = a[None]
    C, h, w = a.shape
    H, W = -(-h // f) * f, -(-w // f) * f
    s = np.zeros((C, H, W), np.float32); n = np.zeros((1, H, W), np.float32)
    s[:, :h, :w] = a; n[:, :h, :w] = 1
    s = s.reshape(C, H // f, f, W // f, f).sum((2, 4)); n = n.reshape(1, H // f, f, W // f, f).sum((2, 4))
    out = s / np.maximum(n, 1)
    return out[0] if two else out


class _FullMaps:
    """Döşeme çekirdeklerinden orijinal koordinatlardaki tam haritaları kurar; bellek bütçesi aşılırsa f×f alan ortalaması saklar."""

    def __init__(self, layers, hw, store_dtype, budget_mb):
        self.H0, self.W0 = hw
        self.layers, self.dtype, self.factor = layers, store_dtype, 1
        per_px = sum(L.n_filters * len(L.stages) / (L.out_stride ** 2) for L in layers)
        est = per_px * self.H0 * self.W0 * np.dtype(store_dtype).itemsize / 2 ** 20
        while est / self.factor ** 2 > budget_mb and self.factor < 64:
            self.factor *= 2
        self.maps = []
        for L in layers:
            s = int(round(L.out_stride))
            hh, ww = -(-(-(-self.H0 // s)) // self.factor), -(-(-(-self.W0 // s)) // self.factor)
            self.maps.append({k: np.zeros((L.n_filters, hh, ww), store_dtype) for k in L.stages})
        self.verify = [dict(max_abs=0.0, rel=0.0, weight_is_checkpoint=True) for _ in layers]

    def add(self, layers, core, origin):
        """core: çekirdek (y0, x0, y1, x1); origin: döşemenin sol üst köşesi."""
        (y0, x0, y1, x1), (ys, xs), f = core, origin, self.factor
        for L, maps, v in zip(layers, self.maps, self.verify):
            s = int(round(L.out_stride))
            oy, ox = (y0 - ys) // s, (x0 - xs) // s
            # yalnız GEÇERLİ (dolgusuz) alan: kısmi kenar blokları dolgu değeriyle ortalanmasın
            ch, cw = -(-(min(y1, self.H0) - y0) // s), -(-(min(x1, self.W0) - x0) // s)
            gy, gx = y0 // s // f, x0 // s // f
            for k, a in L.stages.items():
                part = block_mean(a[:, oy:oy + ch, ox:ox + cw].astype(np.float32), f)
                dst = maps[k]
                hh = min(part.shape[1], dst.shape[1] - gy); ww = min(part.shape[2], dst.shape[2] - gx)
                if hh > 0 and ww > 0:
                    dst[:, gy:gy + hh, gx:gx + ww] = part[:, :hh, :ww].astype(self.dtype)
            v["max_abs"] = max(v["max_abs"], L.verify["max_abs"]); v["rel"] = max(v["rel"], L.verify["rel"])
            v["weight_is_checkpoint"] &= L.verify["weight_is_checkpoint"]

    def finish(self, n_tiles):
        for L, maps, v in zip(self.layers, self.maps, self.verify):
            L.stages = OrderedDict((k, maps[k]) for k in L.stages)
            L._stats = {}
            L.out_shape = (L.n_filters,) + maps[next(iter(L.stages))].shape[1:]
            L.verify.update(v); L.verify["tiles"] = n_tiles
        return self.layers


def analyze_full(lm: LoadedModel, img, device="cpu", max_layers=6, store_dtype=np.float32, budget_mb=768,
                 tile=FULL_TILE, margin=FULL_MARGIN) -> FullTrace:
    """TAM GÖRÜNTÜ, natif çözünürlük: 1024 px çekirdek + 64 px kenar paylı döşemeler; yalnız çekirdek çıktıları birleştirilir.
    Kenar payı ilk katmanların alıcı alanından büyük olduğundan sonuç tek geçişle birebir aynıdır."""
    x, pdesc = preprocess(img, lm.preprocess)
    Hp, Wp = x.shape[-2:]
    cores = [(y, xx) for y in range(0, Hp, tile) for xx in range(0, Wp, tile)]
    maps, equal, sec, peak = None, True, 0.0, 0.0
    for y0, x0 in cores:
        y1, x1 = min(Hp, y0 + tile), min(Wp, x0 + tile)
        ys, xs = max(0, y0 - margin), max(0, x0 - margin)
        ye, xe = min(Hp, y1 + margin), min(Wp, x1 + margin)
        t = analyze(lm, x[:, :, ys:ye, xs:xe], (ye - ys, xe - xs), device, max_layers)
        equal &= t.input_equal; sec += t.seconds; peak = max(peak, t.peak_mb)
        maps = maps or _FullMaps(t.layers, img.shape[:2], store_dtype, budget_mb)
        maps.add(t.layers, (y0, x0, y1, x1), (ys, xs))
    return FullTrace(maps.finish(len(cores)), equal, sec, peak, maps.factor, len(cores), pdesc)


def probe_layers(lm: LoadedModel, max_layers=6, size=128):
    """Görüntü olmadan mimari analizi: sıfır girdiyle kısa ileri geçiş → tespit edilen ilk conv katmanları."""
    return analyze(lm, torch.zeros(1, lm.in_ch, size, size), (size, size), "cpu", max_layers, store_dtype=np.float16).layers


class FilterAnalyzer:
    """Model + görüntü → Analysis. compact: haritalar fp16 ve küçük bellek bütçesiyle saklanır (Space)."""

    def __init__(self, loader: ModelLoader, compact: bool = False):
        self.loader = loader
        self.compact = compact

    def run(self, spec, img, mask=None, region_mode=MODE_FULL, size=512, device_choice="otomatik", max_layers=6) -> Analysis:
        lm = self.loader.load(spec)
        run = self._full if region_mode == MODE_FULL else self._region
        dev = pick_device(device_choice)
        fields = run(lm, img, mask, region_mode, size, dev, int(max_layers))
        return Analysis(token=uuid.uuid4().hex[:12], model_key=spec.key, model_label=spec.label, arch=lm.arch, family=lm.family,
                        preprocess=lm.preprocess, device=dev, sha_before=lm.sha, sha_after=state_sha(lm.module),
                        channel_names=lm.channel_names, note=lm.note, **fields)

    def _region(self, lm, img, mask, region_mode, size, dev, max_layers) -> dict:
        region, mreg, rdesc = select_region(img, mask, region_mode, size)[:3]
        x, pdesc = preprocess(region, lm.preprocess)
        if x.shape[1] != lm.in_ch:
            raise RuntimeError(f"Ön işleme {x.shape[1]} kanal üretti, model {lm.in_ch} kanal bekliyor.")
        dt = np.float16 if self.compact or region.shape[0] * region.shape[1] > 768 * 768 else np.float32
        t = analyze(lm, x, region.shape[:2], dev, max_layers, store_dtype=dt)
        return dict(prep_desc=pdesc, region=region, mask=mreg, region_desc=rdesc, x=x[0].numpy(), layers=t.layers, input_equal=t.input_equal,
                    sec=t.seconds, peak_gpu_mb=t.peak_mb, store_dtype=np.dtype(dt).name)

    def _full(self, lm, img, mask, region_mode, size, dev, max_layers) -> dict:
        img = to_rgb(img)
        H0, W0 = img.shape[:2]
        m = None if mask is None else (mask if mask.ndim == 2 else mask[..., 0])
        if m is not None and m.shape != (H0, W0):
            m = cv2.resize(m, (W0, H0), interpolation=cv2.INTER_NEAREST)
        dt = np.float16 if self.compact or H0 * W0 > 1536 * 1536 else np.float32
        budget = 256 if self.compact else 768
        t = analyze_full(lm, img, dev, max_layers, dt, budget)
        rdesc = (f"TAM GÖRÜNTÜ {W0}×{H0} px · natif çözünürlük · {t.n_tiles} döşeme ({FULL_TILE} px çekirdek + {FULL_MARGIN} px kenar payı; "
                 f"yalnız çekirdek çıktıları birleştirildi)"
                 + (f" · haritalar {t.factor}×{t.factor} alan ortalamasıyla saklandı (bellek bütçesi {budget} MiB)" if t.factor > 1
                    else " · haritalar natif çıktı çözünürlüğünde"))
        keep_x = H0 * W0 * lm.in_ch <= 20_000_000
        return dict(prep_desc=t.prep_desc, region=img, mask=m, region_desc=rdesc, x=preprocess(img, lm.preprocess)[0][0].numpy() if keep_x else None,
                    layers=t.layers, input_equal=t.input_equal, sec=t.seconds, peak_gpu_mb=t.peak_mb, store_dtype=np.dtype(dt).name,
                    full=True, store_factor=t.factor, n_tiles=t.n_tiles)
