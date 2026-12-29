"""ui.tabs.resnet — 5 · ResNet-18 patch sınıflandırma."""
from __future__ import annotations

import gradio as gr

from ...domain.imaging import to_rgb
from ...domain.rendering import disp
from ...errors import InputError
from ...services.inspection import SOURCE_ORIGINAL, SOURCE_PIPELINE
from ..errors import shows_errors
from ..theme import H_LG, LEGEND_MD
from .base import LabTab
from .localization import rows_frame


class ResNetTab(LabTab):
    title = "5 · ResNet-18 patch sınıflandırma"

    def __init__(self, inspector, models):
        self._inspector = inspector
        self._models = models

    def build(self, state):
        m = self._models
        with gr.Row():
            with gr.Column(scale=1):
                self.model = gr.Dropdown(choices=m.classifier_options, value=next(iter(m.default_classifiers or m.classifiers), None),
                                         label="ResNet-18 checkpoint", elem_id="tip-dd_rn")
                self.source = gr.Radio([SOURCE_ORIGINAL, SOURCE_PIPELINE], value=SOURCE_ORIGINAL, label="Model girdisi", elem_id="tip-rd_src2")
                self.stride = gr.Slider(32, 224, value=112, step=16, label="kayan pencere adımı (patch 224, natif çözünürlük)", elem_id="tip-sl_stride")
                self.run_button = gr.Button("ResNet-18 çalıştır", variant="primary", elem_id="tip-btn_rn")
                gr.Markdown(LEGEND_MD, elem_classes="legend-md")
            with gr.Column(scale=2):
                self.view = gr.Image(label="Patch skor ısı haritası (mavi: GT alan kutusu)", type="numpy", height=H_LG, interactive=False)
                self.table = gr.Dataframe(label="Ölçütler", wrap=True)

    def wire(self, state, views):
        self.run_button.click(shows_errors(self.run_resnet), [state.original, state.current, state.mask, self.model, self.source, self.stride],
                              [self.view, self.table], api_name="run_resnet")

    def run_resnet(self, orig, cur, mask, model_name, source, stride):
        if orig is None:
            raise InputError("Görüntü yok.")
        if not model_name:
            raise InputError("ResNet checkpoint'i bulunamadı.")
        r = self._inspector.classify(model_name, to_rgb(orig if source == SOURCE_ORIGINAL else cur), source, mask, int(stride))
        return disp(r.overlay), rows_frame(r.rows)
