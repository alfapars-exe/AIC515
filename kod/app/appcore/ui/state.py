"""ui.state — sekmelerin paylaştığı oturum durumu ve ortak seçim listeleri."""
from __future__ import annotations

from dataclasses import dataclass

import gradio as gr

ALL = "hepsi"
AREA_BINS = ("<1%", "1-5%", "5-20%", ">20%")
PREFERRED_LOCALIZERS = ("PHASE2/unet_bbox_s42", "PHASE2/unet_pixel_eps8_morph_s42", "PHASE2/unet_glyph_v2_s42",
                        "YOLO/aiforge-tiles-yolo11s-img1024-conserv-s42")
PREFERRED_CLASSIFIERS = ("PHASE4/resnet18_ft_full_s42", "PHASE1/resnet18_ft_best")  # tam veri modeli varsayılan
DEFAULT_SPLIT, DEFAULT_MAX_MP = "test (testing)", 12


class LabState:
    """Tarayıcı oturumuna ait değerler; bir Blocks bağlamında kurulur."""

    def __init__(self):
        self.original = gr.State(None)
        self.current = gr.State(None)      # pipeline çıktısı
        self.mask = gr.State(None)
        self.authentic = gr.State(None)
        self.steps = gr.State([])
        self.simulation = gr.State(None)   # son simülasyonun görüntüleri

    @property
    def document(self) -> list:
        """Bir belge yüklendiğinde birlikte güncellenen durumlar."""
        return [self.original, self.current, self.mask, self.authentic, self.steps]


@dataclass(frozen=True)
class ModelChoices:
    localizers: list
    classifiers: list
    default_localizers: list
    default_classifiers: list
    names: object          # .label(model)

    @classmethod
    def build(cls, catalog, store) -> "ModelChoices":
        loc, clf = store.available(catalog.localizers()), store.available(catalog.classifiers())
        return cls(loc, clf, [n for n in PREFERRED_LOCALIZERS if n in loc] or loc[:1], [n for n in PREFERRED_CLASSIFIERS if n in clf][:1], catalog)

    def _options(self, names):
        return [(self.names.label(n), n) for n in names]

    @property
    def localizer_options(self):
        return self._options(self.localizers)

    @property
    def classifier_options(self):
        return self._options(self.classifiers)


@dataclass(frozen=True)
class SampleChoices:
    """Veri seti filtrelerinin seçenekleri ve varsayılan örnek listesi."""
    splits: list
    sources: list
    tools: list
    areas: list
    markers: list
    default_samples: list
    all_samples: list

    @classmethod
    def build(cls, samples) -> "SampleChoices":
        idx = samples.index()
        distinct = lambda col: [ALL] + sorted(x for x in idx[col].unique() if x)
        present = set(idx["area_bin"])
        return cls([ALL, "eğitim (training)", "test (testing)"], distinct("source_dataset"), distinct("tool"),
                   [ALL] + [a for a in AREA_BINS if a in present], [ALL, "var", "yok"],
                   samples.choices(samples.filter(DEFAULT_SPLIT, max_mp=DEFAULT_MAX_MP)), samples.choices())


@dataclass
class DocumentViews:
    """Belge yüklenince güncellenen bileşenler (Girdi + Ön işleme sekmeleri)."""
    info: object
    original: object
    before: object
    mask: object
    authentic: object
    steps: object
    after: object

    @property
    def document(self) -> list:
        return [self.info, self.original, self.before, self.mask, self.authentic]


def document_update(doc, info, current=None, steps=()):
    """LabState.document + DocumentViews.document sırasıyla çıktı değerleri."""
    cur = doc.image if current is None else current
    return doc.image, cur, doc.mask, doc.authentic, list(steps), info, doc.image, cur, doc.mask, doc.authentic
