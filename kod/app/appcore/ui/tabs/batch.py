"""ui.tabs.batch — 1 · Toplu test."""
from __future__ import annotations

import gradio as gr

from ...domain.degradations import DEGRADATION_LABELS
from ...formatting import show_df
from ...services.batch import MODES, BatchRequest, SampleFilter
from ..errors import shows_errors
from ..state import ALL, DEFAULT_SPLIT
from .base import LabTab


class BatchTab(LabTab):
    title = "1 · Toplu test"

    def __init__(self, service, models, choices):
        self._service = service
        self._models = models
        self._choices = choices

    def build(self, state):
        c, m = self._choices, self._models
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                with gr.Row():
                    split = gr.Dropdown(c.splits, value=DEFAULT_SPLIT, label="Bölüm", elem_id="tip-t_split")
                    source = gr.Dropdown(c.sources, value=ALL, label="Kaynak", elem_id="tip-t_source")
                with gr.Row():
                    tool = gr.Dropdown(c.tools, value=ALL, label="Üretici", elem_id="tip-t_tool")
                    area = gr.Dropdown(c.areas, value=ALL, label="Alan", elem_id="tip-t_area")
                with gr.Row():
                    marker = gr.Dropdown(c.markers, value=ALL, label="İşaretçi", elem_id="tip-t_marker")
                    max_mp = gr.Slider(0.1, 40, value=6, step=0.1, label="En fazla MP", elem_id="tip-t_mp")
                with gr.Row():
                    n = gr.Slider(1, 100, value=16, step=1, label="Örnek sayısı N", elem_id="tip-t_n")
                    seed = gr.Number(42, label="Tohum", precision=0, elem_id="tip-t_seed")
                mode = gr.Radio(MODES, value=MODES[1], label="Mod", elem_id="tip-t_mode")
                degradation = gr.Dropdown(DEGRADATION_LABELS, value=DEGRADATION_LABELS[0], label="Bozulma", elem_id="tip-t_deg")
                localizers = gr.Dropdown(choices=m.localizer_options, value=m.default_localizers[:2], multiselect=True, filterable=True,
                                         label="Lokalizasyon (U-Net · DeepLabV3+ · YOLO11)", elem_id="tip-t_unet")
                classifiers = gr.Dropdown(choices=m.classifier_options, value=[], multiselect=True, label="ResNet-18", elem_id="tip-t_res")
                self.run_button = gr.Button("▶ Toplu testi başlat", variant="primary", size="lg", elem_id="tip-b_batch")
            with gr.Column(scale=2):
                progress = gr.Markdown(" ")
                summary = gr.Dataframe(label="Model bazında özet", wrap=True, interactive=False)
                figure = gr.Plot(label="Özet grafik")
                per_sample = gr.Dataframe(label="Örnek bazında sonuçlar", wrap=True, interactive=False)
                files = gr.File(label="Toplu test çıktıları", file_count="multiple")
        self.inputs = [split, source, tool, area, marker, n, seed, mode, degradation, localizers, classifiers, max_mp]
        self.outputs = [progress, per_sample, summary, figure, files]

    def wire(self, state, views):
        self.run_button.click(shows_errors(self.batch_test), self.inputs, self.outputs, api_name="batch_test")

    def batch_test(self, split, source, tool, area, marker, n, seed, mode, degradation, unet_sel, resnet_sel, max_mp):
        request = BatchRequest(SampleFilter(split, source, tool, area, marker, max_mp), int(n), int(seed), mode, degradation,
                               list(unet_sel or []), list(resnet_sel or []))
        for u in self._service.run(request):
            yield u.progress, show_df(u.per_sample), show_df(u.summary), u.figure, u.files
