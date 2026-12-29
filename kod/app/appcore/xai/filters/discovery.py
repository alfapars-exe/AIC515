"""xai.filters.discovery — kayıtlı ağırlık dosyalarını bulur ve adlandırır."""
from __future__ import annotations

import glob
import importlib.util
import re
from dataclasses import dataclass
from pathlib import Path

_GT_NAMES = {"bbox": "bbox-GT", "pixel_eps8_morph": "piksel-GT", "glyph_v2": "glif-GT"}
_TAGS = {"geminionly": "yalnız Gemini", "mr": "işaretçi-onarımlı", "nm": "işaretçisiz"}
_FIXED = {"resnet18_ft_best": "ResNet-18 · tam ince ayar (PHASE1)", "resnet18_probe_best": "ResNet-18 · linear probe (PHASE1)",
          "resnet18_scratch_best": "ResNet-18 · sıfırdan (PHASE1)", "h4_resnet18": "ResNet-18 · H4 global-iz sondası",
          "h4_resnet18_poscontrol": "ResNet-18 · H4 global-iz sondası (poz. kontrol)",
          "unet_rgb_best": "U-Net · RGB (PHASE1)", "unet_rgbfreq_best": "U-Net · RGB+FFT+Laplacian, 5 kanal (PHASE1)"}


@dataclass
class FilterModel:
    key: str
    label: str
    path: str
    kind: str      # state_dict | yolo | yolo_stem
    group: str


def friendly_label(stem: str) -> str:
    if stem in _FIXED:
        return _FIXED[stem]
    for pre, fam in (("unetjoint_", "U-Net + kutu yardımcı başı"), ("unet_", "U-Net"), ("dlv3p_", "DeepLabV3+")):
        if stem.startswith(pre):
            rest = stem[len(pre):]
            m = re.match(r"(?P<gt>bbox|pixel_eps8_morph|glyph_v2)(?P<tags>(?:_[a-z]+)*)_s(?P<seed>\d+)(?P<ep>_e\d+)?$", rest)
            if not m:
                return f"{fam} · {rest}"
            tags = [_TAGS.get(t, t) for t in m.group("tags").split("_") if t]
            extra = (" · " + ", ".join(tags)) if tags else ""
            ep = f", {m.group('ep')[2:]} epoch" if m.group("ep") else ""
            return f"{fam} · {_GT_NAMES[m.group('gt')]}{extra} (s{m.group('seed')}{ep})"
    return stem


def discover_models(models_dir, yolo_runs_dir=None) -> list:
    """Kayıtlı ağırlık dosyalarını bulur. Etiket dosya adından, MİMARİ ise yüklemede checkpoint içeriğinden belirlenir."""
    models_dir = Path(models_dir)
    out = []
    for p in sorted(glob.glob(str(models_dir / "phase2" / "*.pt"))) + sorted(glob.glob(str(models_dir / "*.pt"))):
        stem = Path(p).stem
        grp = "PHASE2" if Path(p).parent.name == "phase2" else "PHASE1"
        out.append(FilterModel(f"{grp}/{stem}", f"{friendly_label(stem)} [{grp}]", p, "state_dict", grp))
    stems = {}
    for p in sorted(glob.glob(str(models_dir / "phase3_yolo" / "*_stem.pt"))):
        run = Path(p).stem[:-5]
        stems[run] = p
    seen = set()
    has_ultra = importlib.util.find_spec("ultralytics") is not None
    if has_ultra and yolo_runs_dir and Path(yolo_runs_dir).exists():
        for p in sorted(glob.glob(str(Path(yolo_runs_dir) / "*" / "weights" / "best.pt"))):
            run = Path(p).parent.parent.name
            done = (Path(p).parent.parent / "summary.json").exists()
            tag = "" if done else " · eğitim sürüyor (son best.pt)"
            out.append(FilterModel(f"YOLO/{run}", f"YOLO11 · {run}{tag} [PHASE3]", p, "yolo", "PHASE3"))
            seen.add(run)
    for run, p in stems.items():
        if run in seen:  # tam checkpoint (6 ilk katman) varken çıkarılmış kopyayı yineleme
            continue
        out.append(FilterModel(f"YOLOSTEM/{run}", f"YOLO11 · {run} · ilk katmanlar (best.pt'den çıkarılmış) [PHASE3]", p,
                             "yolo_stem", "PHASE3"))
    return out
