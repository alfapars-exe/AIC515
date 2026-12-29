"""xai.filters.loading — checkpoint → mimari (içerikten tespit) + konvolüsyon ağırlıklarının bağımsız kopyası."""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from ...errors import AppError
from ...runtime import smp, torch, torchvision
from .discovery import FilterModel

nn = torch.nn



class NoConvError(AppError):
    """Modelde Conv2d katmanı yok → filtre görselleştirmesi üretilmez (sahte filtre üretilmez)."""


@dataclass
class LoadedModel:
    spec: FilterModel
    module: nn.Module
    arch: str
    family: str
    in_ch: int
    preprocess: str              # imagenet | imagenet+freq | yolo
    ckpt_conv: dict              # conv modül adı → (weight fp32, bias|None) — checkpoint'ten bağımsız kopya
    sha: str
    n_params: int
    note: str = ""
    channel_names: list = field(default_factory=list)


def state_sha(module: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _n_blocks(sd, prefix):
    idx = set()
    for k in sd:
        if k.startswith(prefix):
            idx.add(k[len(prefix):].split(".")[0])
    return len(idx)


def _resnet_name(sd, pre):
    n = (_n_blocks(sd, pre + "layer1."), _n_blocks(sd, pre + "layer2."), _n_blocks(sd, pre + "layer3."), _n_blocks(sd, pre + "layer4."))
    bottleneck = any(k.startswith(pre + "layer1.0.conv3") for k in sd)
    table = {(2, 2, 2, 2): "resnet18", (3, 4, 6, 3): "resnet50" if bottleneck else "resnet34"}
    if n not in table:
        raise RuntimeError(f"ResNet blok sayıları tanınmadı: {n}")
    return table[n]


class _YoloConv(nn.Module):
    """Ultralytics Conv bloğunun birebir karşılığı (conv → bn → act); yalnız export_yolo_stem dosyaları için."""

    def __init__(self, c1, c2, k, s, p, d, g, eps, act):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p, dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=eps)
        self.act = {"SiLU": nn.SiLU(), "ReLU": nn.ReLU(), "Identity": nn.Identity()}[act]

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class _YoloStem(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.model = nn.Sequential(*[_YoloConv(**L["cfg"]) for L in layers])

    def forward(self, x):
        return self.model(x)


def _load_state_dict_model(spec: FilterModel):
    sd = torch.load(spec.path, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict):
        raise RuntimeError(f"Beklenmeyen checkpoint biçimi: {type(sd).__name__}")
    note = ""
    if any(k.startswith("net.") for k in sd):  # PHASE1 UNetWrapper
        sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
        note = "PHASE1 sarmalayıcı (net.) öneki kaldırıldı. "
    if not any(torch.is_tensor(v) and v.ndim == 4 for v in sd.values()):
        raise NoConvError(f"{spec.label}: checkpoint'te 4-boyutlu (Conv2d) ağırlık yok — filtre görselleştirmesi üretilmez.")
    if "encoder.conv1.weight" in sd:
        enc = _resnet_name(sd, "encoder.")
        in_ch = int(sd["encoder.conv1.weight"].shape[1])
        classes = int(sd["segmentation_head.0.weight"].shape[0])
        if any(k.startswith("decoder.aspp") for k in sd):
            m = smp.DeepLabV3Plus(encoder_name=enc, encoder_weights=None, in_channels=in_ch, classes=classes)
            fam, arch = "dlv3p", f"smp.DeepLabV3Plus(encoder={enc}, in_channels={in_ch}, classes={classes})"
        elif any(k.startswith("decoder.blocks") for k in sd):
            m = smp.Unet(encoder_name=enc, encoder_weights=None, in_channels=in_ch, classes=classes)
            fam, arch = "unet", f"smp.Unet(encoder={enc}, in_channels={in_ch}, classes={classes})"
        else:
            raise RuntimeError("smp kod çözücüsü tanınmadı (Unet / DeepLabV3Plus değil).")
        prep = {3: "imagenet", 5: "imagenet+freq"}.get(in_ch)
        if prep is None:
            raise RuntimeError(f"{in_ch} giriş kanallı ön işleme tanımlı değil.")
    elif "conv1.weight" in sd and "fc.weight" in sd:
        name = _resnet_name(sd, "")
        m = getattr(torchvision.models, name)(weights=None)
        m.fc = nn.Linear(int(sd["fc.weight"].shape[1]), int(sd["fc.weight"].shape[0]))
        in_ch = int(sd["conv1.weight"].shape[1])
        fam, arch, prep = "resnet", f"torchvision.{name} (fc → {int(sd['fc.weight'].shape[0])})", "imagenet"
    else:
        raise RuntimeError("Mimari checkpoint anahtarlarından tanınmadı; forward kurulamadığı için katman çıktısı alınamaz.")
    m.load_state_dict(sd, strict=True)
    ckpt_conv = {}
    for n, mod in m.named_modules():
        if isinstance(mod, nn.Conv2d):
            b = sd.get(n + ".bias")
            ckpt_conv[n] = (sd[n + ".weight"].detach().float().clone(), None if b is None else b.detach().float().clone())
    names = ["R", "G", "B", "FFT-HP (D0=20)", "Laplacian"][:in_ch]
    return m, fam, arch, in_ch, prep, ckpt_conv, note, names


def _load_yolo(spec: FilterModel):
    try:
        import ultralytics  # noqa: F401  (checkpoint pickle'ı ultralytics sınıflarını içerir)
    except Exception as e:
        raise RuntimeError(f"Tam YOLO checkpoint'i için ultralytics gerekli ({e}). export_yolo_stem ile ilk katmanları "
                           f"çıkarılmış dosyayı kullanın.")
    ck = torch.load(spec.path, map_location="cpu", weights_only=False)
    m = ck.get("ema") or ck.get("model")
    if m is None:
        raise RuntimeError("YOLO checkpoint'inde model nesnesi yok.")
    dtype = str(next(m.parameters()).dtype).replace("torch.", "")
    ckpt_conv = {n: (mod.weight.detach().float().clone(), None if mod.bias is None else mod.bias.detach().float().clone())
                 for n, mod in m.named_modules() if isinstance(mod, nn.Conv2d)}
    m = m.float()  # fp16 → fp32 tür dönüşümü (değerler birebir korunur; conv+BN birleştirme YAPILMAZ)
    ver = ck.get("version", "?")
    arch = f"Ultralytics {type(m).__name__} ({getattr(m, 'yaml', {}).get('yaml_file', 'yolo11')}, ultralytics {ver}, kayıt {dtype})"
    return m, "yolo", arch, 3, "yolo", ckpt_conv, "Conv+BN birleştirilmedi (fuse yok); ham Conv/BN/SiLU katmanları. ", ["R", "G", "B"]


def _load_yolo_stem(spec: FilterModel):
    d = torch.load(spec.path, map_location="cpu", weights_only=True)
    if d.get("format") != "ai515-yolo-stem-v1":
        raise RuntimeError("Tanınmayan YOLO ilk-katman dosyası.")
    m = _YoloStem(d["layers"])
    sd = {}
    for i, L in enumerate(d["layers"]):
        for k, v in L["state"].items():
            sd[f"model.{i}.{k}"] = v
    m.load_state_dict(sd, strict=True)
    ckpt_conv = {f"model.{i}.conv": (L["state"]["conv.weight"].float().clone(), None) for i, L in enumerate(d["layers"])}
    arch = f"Ultralytics YOLO ilk {len(d['layers'])} Conv bloğu (kaynak: {d.get('source_name', '?')}, sha256 {d.get('source_sha256', '')[:12]}…)"
    note = "best.pt'den export_yolo_stem ile çıkarılmış gerçek ağırlıklar (ultralytics gerektirmez). "
    return m, "yolo", arch, 3, "yolo", ckpt_conv, note, ["R", "G", "B"]


LOADERS = {"state_dict": _load_state_dict_model, "yolo": _load_yolo, "yolo_stem": _load_yolo_stem}


class ModelLoader:
    """Checkpoint yükleyici; son kullanılan `cache_size` model bellekte tutulur."""

    def __init__(self, cache_size: int = 3):
        self._size = cache_size
        self._cache: "OrderedDict[str, LoadedModel]" = OrderedDict()
        self._lock = threading.Lock()

    def load(self, spec: FilterModel) -> LoadedModel:
        with self._lock:
            if spec.key in self._cache:
                self._cache.move_to_end(spec.key)
                return self._cache[spec.key]
            m, fam, arch, in_ch, prep, ckpt_conv, note, names = LOADERS[spec.kind](spec)
            m = m.float().eval()
            for p in m.parameters():
                p.requires_grad_(False)
            if not ckpt_conv:
                raise NoConvError(f"{spec.label}: modelde Conv2d katmanı yok — filtre görselleştirmesi üretilmez.")
            lm = LoadedModel(spec, m, arch, fam, in_ch, prep, ckpt_conv, state_sha(m), sum(p.numel() for p in m.parameters()), note, names)
            self._cache[spec.key] = lm
            while len(self._cache) > self._size:
                self._cache.popitem(last=False)
            return lm

    def clear(self):
        with self._lock:
            self._cache.clear()

def export_yolo_stem(best_pt, out_path, n_layers: int = 2):
    """Ultralytics best.pt'den ilk n düz Conv bloğunun (conv+bn+act) GERÇEK ağırlıklarını taşınabilir dosyaya yazar
    (Space'te ultralytics olmadan kullanmak için). Ağırlıklar değiştirilmez; yalnız fp16 → fp32 tür dönüşümü."""
    import ultralytics  # noqa: F401
    ck = torch.load(best_pt, map_location="cpu", weights_only=False)
    m = (ck.get("ema") or ck.get("model")).float()
    layers = []
    for i in range(n_layers):
        blk = m.model[i]
        if type(blk).__name__ != "Conv":
            break
        c = blk.conv
        layers.append(dict(cfg=dict(c1=c.in_channels, c2=c.out_channels, k=c.kernel_size, s=c.stride, p=c.padding, d=c.dilation,
                                    g=c.groups, eps=float(blk.bn.eps), act=type(blk.act).__name__),
                           state={k: v.detach().clone() for k, v in blk.state_dict().items()}))
    sha = hashlib.sha256(Path(best_pt).read_bytes()).hexdigest()
    run = Path(best_pt).parent.parent.name
    torch.save(dict(format="ai515-yolo-stem-v1", source_name=f"{run}/weights/best.pt", source_sha256=sha, layers=layers), out_path)
    return out_path
