"""domain.preprocessing.pipeline — işlemlerin sırayla uygulanması ve adım kaydı."""
from __future__ import annotations

from ...errors import InputError

NO_IMAGE = "Önce bir görüntü yükleyin ya da Simülasyon sekmesinden bir örneği aktarın."


class PreprocessingPipeline:
    """Adım sözlüğü {cat, name, info, p, mode} kalıcı biçimdir (taslak dosyaları bunu saklar)."""

    def __init__(self, registry, presets):
        self.registry = registry
        self.presets = presets

    def run(self, img, cat, name, p1, p2, p3, mode, reference=None):
        if img is None:
            raise InputError(NO_IMAGE)
        return self.registry.get(cat, name).apply(img, p1, p2, p3, mode, reference)

    def replay(self, start, steps, reference=None):
        cur = start
        for s in steps:
            cur, _ = self.run(cur, s["cat"], s["name"], *s["p"], s["mode"], reference)
        return cur

    def append(self, img, steps, cat, name, p1, p2, p3, mode, reference=None):
        """İşlemi uygular; (çıktı, yeni adım listesi, bilgi)."""
        out, info = self.run(img, cat, name, p1, p2, p3, mode, reference)
        return out, list(steps) + [dict(cat=cat, name=name, info=info, p=[p1, p2, p3], mode=mode)], info

    def run_preset(self, img, preset, reference=None):
        """Hazır hattı baştan uygular; (çıktı, adımlar)."""
        cur, steps = img, []
        for cat, name, kw in self.presets.get(preset, []):
            spec = self.registry.get(cat, name)
            p = spec.defaults()
            for i, key in enumerate(("p1", "p2", "p3")):
                if key in kw:
                    p[i] = kw[key]
            cur, steps, _ = self.append(cur, steps, cat, name, *p, kw.get("mode", spec.default_mode), reference)
        return cur, steps
