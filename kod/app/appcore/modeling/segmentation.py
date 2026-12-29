"""modeling.segmentation — piksel segmentasyon aileleri: U-Net, DeepLabV3+, kutu yardımcı kayıplı U-Net (ResNet-18 kodlayıcı).

Çıkarım infer_fullimage.py protokolüdür: 512 pencere, 448 adım, örtüşme ortalaması; uzun kenar > 4096 ise küçült → haritayı geri büyüt.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from ..domain.entities import LocalizationPrediction
from ..domain.frequency import project_freq_channels
from ..runtime import autocast, smp, torch
from .base import CheckpointSource, LoadedModel, Localizer, seed_of
from .registry import register_family
from .windows import norm_chw, prepare_fullimage, window_grid

HIDDEN = (r"(_e20$|geminionly_s4[34]$|_mr_s4[34]$|^unetjoint_.*_s4[34]$|^dlv3p_.*_s4[34]$|geminionly_mr_s\d+$)")  # 20 epoch ve ek tohumlar


def window_forward(model, in_ch, xb, amp=True):
    """Pencere toplu ileri geçişi → (N, h, w) olasılık. 5 kanallı modelde frekans kanalları pencere başına
    standartlaştırılır (projedeki tanım). amp=False: fp32 (XAI gradyan açıklaması). Tek doğruluk kaynağı."""
    if in_ch == 5:
        fc = xb[:, 3:]
        mu = fc.mean(dim=(2, 3), keepdim=True); sd = fc.std(dim=(2, 3), keepdim=True) + 1e-6
        xb = torch.cat([xb[:, :3], (fc - mu) / sd], 1)
    if amp:
        with autocast(xb.device):
            return torch.sigmoid(model(xb).float())[:, 0]
    return torch.sigmoid(model(xb.float()).float())[:, 0]


def input_tensor(img, in_ch):
    """Normalize RGB (+ 5 kanallı modelde FFT yüksek-geçiren ve Laplacian kanalları)."""
    x = torch.from_numpy(norm_chw(img))
    return torch.cat([x, torch.from_numpy(project_freq_channels(img))], 0) if in_ch == 5 else x


def gt_text(stem: str) -> str:
    return "bbox-GT" if "bbox" in stem else ("piksel-GT" if "pixel" in stem else "glif-GT")


class SegmentationFamily(Localizer):
    kind, task = "unet", "piksel segmentasyonu"
    window, stride, max_side, batch = 512, 448, 4096, 8

    def build(self, in_ch):
        """Boş (ağırlıksız) mimari."""
        return smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=in_ch, classes=1)

    def finalize(self, module):
        """Ağırlıklar yüklendikten sonraki dönüşüm."""
        return module

    def load(self, stem, path, device):
        sd = torch.load(path, map_location="cpu")
        if any(k.startswith("net.") for k in sd):  # PHASE1 UNetWrapper
            sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
        in_ch = int(sd["encoder.conv1.weight"].shape[1])
        m = self.build(in_ch)
        m.load_state_dict(sd)
        return LoadedModel(self.finalize(m).to(device).eval(), in_ch, self.kind)

    def predict(self, model, stem, rgb_u8, device):
        win = self.window
        H0, W0 = rgb_u8.shape[:2]
        img, (h, w), scale = prepare_fullimage(rgb_u8, win, self.max_side)
        resized = scale != 1.0
        H, W = img.shape[:2]
        x = input_tensor(img, model.in_channels).to(device)
        wins = window_grid(H, W, win, self.stride)
        acc = torch.zeros((H, W), dtype=torch.float32, device=device); cnt = torch.zeros_like(acc)
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(wins), self.batch):
                chunk = wins[i:i + self.batch]
                xb = torch.stack([x[:, y:y + win, xx:xx + win] for (y, xx) in chunk])
                out = window_forward(model.module, model.in_channels, xb)
                for j, (y, xx) in enumerate(chunk):
                    acc[y:y + win, xx:xx + win] += out[j]; cnt[y:y + win, xx:xx + win] += 1
        p = (acc / cnt).cpu().numpy()[:h, :w]
        if resized:
            p = cv2.resize(p, (W0, H0), interpolation=cv2.INTER_LINEAR)
        return LocalizationPrediction(p.astype(np.float32), n_windows=len(wins), seconds=time.time() - t0, resized=resized)


@register_family
class UNet(SegmentationFamily):
    sources = (CheckpointSource("PHASE2", "phase2", "unet_*.pt", 10, HIDDEN), CheckpointSource("PHASE1", "", "unet_*.pt", 20))

    def label(self, stem):
        seed, gem = seed_of(stem), " · yalnız Gemini" if "geminionly" in stem else ""
        if "_mr_" in stem:
            return f"U-Net · {gt_text(stem)} · işaretçisiz eğitim (Faz 3, s{seed})"
        for prefix, g in (("unet_bbox", "bbox-GT"), ("unet_pixel", "piksel-GT"), ("unet_glyph", "glif-GT")):
            if stem.startswith(prefix):
                return f"U-Net · {g}{gem} (s{seed})"
        return {"unet_rgb_best": "U-Net · RGB (PHASE1, 400 örnek)",
                "unet_rgbfreq_best": "U-Net · RGB+FFT+Laplacian (PHASE1)"}.get(stem, stem)


@register_family
class DeepLabV3Plus(SegmentationFamily):
    """Faz 3: ikinci mimari."""
    sources = (CheckpointSource("PHASE2", "phase2", "dlv3p_*.pt", 11, HIDDEN),)

    def build(self, in_ch):
        return smp.DeepLabV3Plus(encoder_name="resnet18", encoder_weights=None, in_channels=in_ch, classes=1)

    def label(self, stem):
        return f"DeepLabV3+ · {gt_text(stem)} (Faz 3, s{seed_of(stem)})"


@register_family
class JointLossUNet(SegmentationFamily):
    """Faz 3: kanal 0 = piksel/glif maske, kanal 1 = kutu yardımcı kaybı."""
    sources = (CheckpointSource("PHASE2", "phase2", "unetjoint_*.pt", 12, HIDDEN),)

    def build(self, in_ch):
        return smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=in_ch, classes=2)

    def finalize(self, module):
        """Kutu yardımcı başını at: yalnız kanal 0 (birebir aynı çıktı, tek kanal → XAI/çıkarım uyumlu)."""
        c = module.segmentation_head[0]
        h = torch.nn.Conv2d(c.in_channels, 1, c.kernel_size, padding=c.padding)
        with torch.no_grad():
            h.weight.copy_(c.weight[:1]); h.bias.copy_(c.bias[:1])
        module.segmentation_head[0] = h
        return module

    def label(self, stem):
        return f"U-Net · {'piksel-GT' if 'pixel' in stem else 'glif-GT'} + kutu yardımcı kaybı (Faz 3, s{seed_of(stem)})"
