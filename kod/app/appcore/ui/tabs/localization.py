"""ui.tabs.localization — 4 · Lokalizasyon modelleri (U-Net · DeepLabV3+ · YOLO11)."""
from __future__ import annotations

import gradio as gr
import numpy as np
import pandas as pd

from ...domain.entities import DocumentInput
from ...domain.imaging import to_rgb
from ...domain.rendering import disp, heatmap_rgb
from ...errors import InputError
from ...services.inspection import SOURCE_ORIGINAL, SOURCE_PIPELINE, MapOptions
from ..errors import shows_errors
from ..presenters import steps_md
from ..theme import H_MD, LEGEND_MD
from .base import LabTab

GT_BOX, GT_PIXEL = "resmî bbox maskesi", "piksel-değişim (authentic'ten türet, eps8_morph)"
COLOR_NOTE = "Kırmızı: tahmin · Mavi: GT · Yeşil kutu: tahmin bbox. "


def rows_frame(rows):
    return pd.DataFrame(rows, columns=["ölçüt", "değer"])


class LocalizationTab(LabTab):
    title = "4 · U-Net lokalizasyonu"

    def __init__(self, inspector, thresholds, models):
        self._inspector = inspector
        self._thresholds = thresholds
        self._models = models

    def build(self, state):
        m = self._models
        default = m.default_localizers[0] if m.default_localizers else None
        with gr.Row():
            with gr.Column(scale=1):
                self.model = gr.Dropdown(choices=m.localizer_options, value=default, label="Model (U-Net · DeepLabV3+ · YOLO11)", elem_id="tip-dd_unet")
                self.source = gr.Radio([SOURCE_ORIGINAL, SOURCE_PIPELINE], value=SOURCE_ORIGINAL, label="Model girdisi", elem_id="tip-rd_src")
                self.gt_kind = gr.Radio([GT_BOX, GT_PIXEL], value=GT_BOX, label="Değerlendirme GT'si", elem_id="tip-rd_gt")
                self.threshold = gr.Slider(0.05, 0.95, value=self._default_threshold(default, GT_BOX), step=0.05, label="eşik τ", elem_id="tip-sl_thr")
                self.otsu = gr.Checkbox(False, label="Eşik yerine Otsu (olasılık haritası üzerinde)", elem_id="tip-ck_otsu")
                self.morph = gr.Slider(0, 15, value=0, step=1, label="Son-işleme morfoloji (açma+kapama) çekirdeği; 0 = kapalı", elem_id="tip-sl_morph")
                self.run_button = gr.Button("U-Net çalıştır", variant="primary", elem_id="tip-btn_unet")
                self.compare_button = gr.Button("Karşılaştır: orijinal vs pipeline çıktısı", elem_id="tip-btn_cmp")
                gr.Markdown(LEGEND_MD, elem_classes="legend-md")
            with gr.Column(scale=2):
                with gr.Row():
                    heat = gr.Image(label="Olasılık haritası", type="numpy", height=H_MD, interactive=False)
                    view = gr.Image(label="Bindirme (kırmızı tahmin · mavi GT · yeşil tahmin kutusu)", type="numpy", height=H_MD, interactive=False)
                with gr.Row():
                    binary = gr.Image(label="İkili maske (eşik sonrası)", type="numpy", height=H_MD, interactive=False)
                    with gr.Column():
                        table = gr.Dataframe(label="Ölçütler", wrap=True)
                        note = gr.Markdown(" ")
                with gr.Accordion("Karşılaştırma sonucu (orijinal vs pipeline)", open=False):
                    with gr.Row():
                        first = gr.Image(label="Orijinal girdi → tahmin", type="numpy", height=H_MD, interactive=False)
                        second = gr.Image(label="Pipeline çıktısı → tahmin", type="numpy", height=H_MD, interactive=False)
                    diff = gr.Dataframe(label="Ölçüt karşılaştırması", wrap=True)
                    diff_note = gr.Markdown(" ")
        unused = gr.State(None)  # run_unet uç noktasının altıncı çıktısı (API sözleşmesi)
        self.run_outputs = [heat, view, binary, table, note, unused]
        self.compare_outputs = [first, second, diff, diff_note]

    def _default_threshold(self, model, gt_kind):
        return self._thresholds.pixel_threshold(model, "bbox" if gt_kind == GT_BOX else "pixel_eps8_morph") if model else 0.5

    def wire(self, state, views):
        document = [state.original, state.current, state.mask, state.authentic]
        self.run_button.click(shows_errors(self.run_unet), [*document, self.model, self.source, self.threshold, self.otsu, self.morph, self.gt_kind],
                              self.run_outputs, api_name="run_unet")
        self.compare_button.click(shows_errors(self.compare_unet),
                                  [*document, self.model, self.threshold, self.otsu, self.morph, self.gt_kind, state.steps],
                                  self.compare_outputs, api_name="compare_unet")
        for control, name in ((self.model, "lambda_11"), (self.gt_kind, "lambda_12")):
            control.change(lambda m, g: self._default_threshold(m, g), [self.model, self.gt_kind], [self.threshold], api_name=name)

    def _localize(self, doc, cur, model, source, options):
        if doc.image is None:
            raise InputError("Görüntü yok. Girdi sekmesinden yükleyin ya da Simülasyon'dan aktarın.")
        if not model:
            raise InputError("Model seçin (models/ klasöründe unet_*.pt bulunamadı).")
        return self._inspector.localize(model, to_rgb(doc.image if source == SOURCE_ORIGINAL else cur), source, doc, options)

    def run_unet(self, orig, cur, mask, auth, model_name, source, thr, use_otsu, morph_k, gt_kind):
        r = self._localize(DocumentInput(orig, mask, auth), cur, model_name, source, MapOptions(thr, use_otsu, int(morph_k), gt_kind))
        return (disp(heatmap_rgb(r.probability)), disp(r.overlay), disp((r.binary * 255).astype(np.uint8)), rows_frame(r.rows),
                COLOR_NOTE + r.gt_note, None)

    def compare_unet(self, orig, cur, mask, auth, model_name, thr, use_otsu, morph_k, gt_kind, steps):
        if not steps:
            raise InputError("Pipeline boş; karşılaştırma için önce ön işleme adımı ekleyin.")
        if to_rgb(cur).shape[:2] != to_rgb(orig).shape[:2]:
            raise InputError("Pipeline çıktısı farklı boyutta; geometrik adımlarla karşılaştırma desteklenmiyor.")
        doc, options = DocumentInput(orig, mask, auth), MapOptions(thr, use_otsu, int(morph_k), gt_kind)
        a, b = (self._localize(doc, cur, model_name, s, options) for s in (SOURCE_ORIGINAL, SOURCE_PIPELINE))
        second = dict(b.rows)
        df = pd.DataFrame([(k, v, second.get(k)) for k, v in a.rows], columns=["ölçüt", "orijinal", "pipeline"])
        return disp(a.overlay), disp(b.overlay), df, f"Pipeline: {steps_md(steps)}"
