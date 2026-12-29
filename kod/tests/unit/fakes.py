"""Servis testleri için sahte bağımlılıklar: model, GPU ve veri seti yerine sabit çıktılar."""
import numpy as np
import pandas as pd

from appcore.domain.entities import ComputeInfo, LocalizationPrediction, PatchPrediction, Sample


class FakeEngine:
    """Lokalizasyon modeli `scores[ad]` olasılığını `box` içinde, sınıflandırıcı tek patch skoru olarak döndürür."""
    compute = ComputeInfo("cpu", False)

    def __init__(self, scores, box=(20, 20, 60, 100)):
        self.scores, self.box, self.calls = scores, box, []

    def predict(self, localizers, classifiers, images, stride=112):
        self.calls.append((list(localizers), list(classifiers), len(images), stride))
        return [self._one(localizers, classifiers, img) for img in images]

    def _one(self, localizers, classifiers, img):
        out = {}
        for n in localizers:
            p = np.zeros(img.shape[:2], np.float32)
            y0, x0, y1, x1 = self.box
            p[y0:y1, x0:x1] = self.scores[n]
            out[n] = LocalizationPrediction(p, 1, 0.1)
        for n in classifiers:
            out[n] = PatchPrediction(np.full(img.shape[:2], self.scores[n], np.float32), [(self.scores[n], 0, 0)], 0.1)
        return out


class FakeThresholds:
    def pixel_threshold(self, model, gt_kind):
        return 0.5

    def image_threshold(self, model):
        return 0.5, "kalibresiz" not in model

    def patch_rule(self, model):
        return 1, 0.5, True

    def calibration(self, model):
        return None


class FakeModels:
    """Adı 'cls' ile başlayanlar sınıflandırıcıdır; 'yok' ile başlayanların ağırlığı yoktur."""

    def label(self, name):
        return name.upper()

    def is_available(self, name):
        return not name.startswith("yok")

    def is_classifier(self, name):
        return name.startswith("cls")

    def task(self, name):
        return "sınıflandırma" if self.is_classifier(name) else "lokalizasyon"


class FakeReferences:
    def lookup(self, split, sample_id, stem, gt):
        return None


class FakeSamples:
    def __init__(self, samples, broken=()):
        self._s, self._broken = {s.key: s for s in samples}, set(broken)

    def __contains__(self, key):
        return key in self._s or key in self._broken

    def exists(self, key):
        return key in self

    def index(self):
        return pd.DataFrame({"key": sorted(self._s)})

    def load(self, key):
        if key in self._broken:
            raise OSError("dosya bozuk")
        return self._s[key]

    def filter(self, *args):
        self.filter_args = args
        return sorted(set(self._s) | self._broken)

    def draw(self, keys, n, seed):
        return list(keys)[:n]


class FakeReports:
    def __init__(self):
        self.calls = []

    def simulation(self, *args):
        self.calls.append(("simulation", args))
        return ["rapor.md"]

    def batch(self, *args):
        self.calls.append(("batch", args))
        return ["ozet.csv"]


def make_sample(key="testing:000000001"):
    rng = np.random.default_rng(0)
    authentic = rng.integers(180, 230, (160, 200, 3), dtype=np.uint8)
    image, mask = authentic.copy(), np.zeros((160, 200), np.uint8)
    image[20:60, 20:100] = 30
    mask[20:60, 20:100] = 255
    split, sample_id = key.split(":")
    return Sample(key, image, mask, authentic, dict(split=split, new_id=sample_id, source="s", tool="gemini", area_bin="orta", has_marker_index=False))
