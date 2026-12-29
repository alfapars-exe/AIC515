"""modeling.resnet — ResNet-18 patch sınıflandırıcısı: 224 natif patch, kayan pencere."""
from __future__ import annotations

import time

import numpy as np

from ..domain.entities import PatchPrediction
from ..runtime import autocast, torch, torchvision
from .base import CheckpointSource, LoadedModel, PatchClassifier, seed_of
from .registry import register_family
from .windows import norm_chw, pad_to, window_grid


@register_family
class ResNet18(PatchClassifier):
    kind, task = "resnet", "parça sınıflandırma"
    patch, batch = 224, 32
    sources = (CheckpointSource("PHASE1", "", "resnet18_*.pt", 10), CheckpointSource("PHASE2", "phase2", "h4_resnet18*.pt", 20),
               CheckpointSource("PHASE4", "phase4", "resnet18_*.pt", 30, r"(_s4[34]$|dryrun)"))  # [FAZ4] tam veri; tohum tekrarları gizli

    def label(self, stem):
        if stem.startswith("resnet18_ft_full"):
            return f"ResNet-18 · tam veri{' · işaretçisiz eğitim' if '_mr_' in stem else ''} (Faz 4, s{seed_of(stem)})"
        if stem.startswith("h4_resnet18"):
            return "ResNet-18 · H4 global-iz sondası" + (" (poz. kontrol)" if "poscontrol" in stem else "")
        return {"resnet18_ft_best": "ResNet-18 · tam ince ayar (Faz 1, 400 örnek)", "resnet18_probe_best": "ResNet-18 · linear probe",
                "resnet18_scratch_best": "ResNet-18 · sıfırdan"}.get(stem, stem)

    def load(self, stem, path, device):
        m = torchvision.models.resnet18(weights=None)
        m.fc = torch.nn.Linear(512, 1)
        m.load_state_dict(torch.load(path, map_location="cpu"))
        return LoadedModel(m.to(device).eval(), 3, self.kind)

    def predict(self, model, stem, rgb_u8, device, stride=112):
        patch = self.patch
        h, w = rgb_u8.shape[:2]
        img = pad_to(rgb_u8, patch)
        H, W = img.shape[:2]
        x = torch.from_numpy(norm_chw(img)).to(device)
        wins = window_grid(H, W, patch, stride)
        acc = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32); scores = []
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(wins), self.batch):
                chunk = wins[i:i + self.batch]
                xb = torch.stack([x[:, y:y + patch, xx:xx + patch] for (y, xx) in chunk])
                with autocast(device):
                    s = torch.sigmoid(model.module(xb).float()).squeeze(1).cpu().numpy()
                for j, (y, xx) in enumerate(chunk):
                    acc[y:y + patch, xx:xx + patch] += s[j]; cnt[y:y + patch, xx:xx + patch] += 1
                    scores.append((float(s[j]), int(y), int(xx)))
        return PatchPrediction((acc / np.maximum(cnt, 1))[:h, :w], scores, time.time() - t0)
