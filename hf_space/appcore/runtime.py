"""appcore.runtime — torch ve ZeroGPU'nun varlığı, hesap aygıtı. torch isteğe bağlıdır: yoksa yalnız klasik işlemler çalışır."""
from __future__ import annotations

import os

from . import spaces  # `spaces` torch'tan ÖNCE yüklenmelidir (bkz. appcore/__init__.py)

try:
    import segmentation_models_pytorch as smp
    import torch
    import torchvision
    TORCH_OK, TORCH_ERROR = True, ""
except Exception as e:  # noqa: BLE001 — eksik/bozuk kurulum uygulamayı durdurmasın
    smp = torch = torchvision = None
    TORCH_OK, TORCH_ERROR = False, str(e)

HAS_SPACES = spaces is not None


def _zero_gpu() -> bool:
    if not (HAS_SPACES and os.environ.get("SPACE_ID")):
        return False
    try:
        from spaces.config import Config  # type: ignore
        return bool(Config.zero_gpu)
    except Exception:  # noqa: BLE001
        return bool(os.environ.get("SPACES_ZERO_GPU"))


ZERO_GPU = _zero_gpu()
DEVICE = torch.device("cuda" if (ZERO_GPU or torch.cuda.is_available()) else "cpu") if TORCH_OK else None


def gpu(duration=60):
    """@spaces.GPU sarmalayıcısı: ZeroGPU'da GPU ister, diğer ortamlarda etkisizdir. duration sayı ya da çağrılabilir."""
    def deco(fn):
        if HAS_SPACES:
            try:
                return spaces.GPU(duration=duration)(fn)
            except Exception:  # noqa: BLE001
                return fn
        return fn
    return deco


def autocast(device):
    """CUDA'da bf16; CPU'da kapalı."""
    if device is not None and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)
