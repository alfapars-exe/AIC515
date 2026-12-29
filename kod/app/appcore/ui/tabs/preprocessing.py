"""ui.tabs.preprocessing — 3 · Ön işleme: aşamalı işlem hattı ve klasik öznitelikler."""
from __future__ import annotations

import gradio as gr

from ...errors import InputError
from ...figures import hist_figure
from ..errors import shows_errors
from ..presenters import steps_md
from ..theme import H_LG
from .base import LabTab

N_SLIDERS = 3


class PreprocessingTab(LabTab):
    title = "3 · Ön işleme (aşamalı pipeline)"

    def __init__(self, pipeline, features):
        self._pipeline = pipeline
        self._ops = pipeline.registry
        self._features = features

    def build(self, state):
        categories = self._ops.categories
        operations = self._ops.names(categories[0])
        with gr.Row():
            with gr.Column(scale=1):
                self.category = gr.Dropdown(choices=categories, value=categories[0], label="Kategori (ders haftası)", elem_id="tip-dd_cat")
                self.operation = gr.Dropdown(choices=operations, value=operations[0], label="İşlem", elem_id="tip-dd_op")
                self.sliders = [gr.Slider(visible=False, elem_id=f"tip-sl{i}") for i in range(1, N_SLIDERS + 1)]
                self.mode = gr.Dropdown(choices=[], visible=False, label="mod", elem_id="tip-dd_mode")
                self.doc = gr.Markdown(" ", elem_classes="small-md")
                with gr.Row():
                    self.preview_button = gr.Button("Önizle", elem_id="tip-btn_prev")
                    self.apply_button = gr.Button("Pipeline'a ekle (uygula)", variant="primary", elem_id="tip-btn_apply")
                with gr.Row():
                    self.undo_button = gr.Button("Geri al", elem_id="tip-btn_undo")
                    self.reset_button = gr.Button("Sıfırla", elem_id="tip-btn_reset")
                presets = list(self._pipeline.presets)
                self.preset = gr.Dropdown(choices=presets, value=presets[0], label="Hazır pipeline (preset)", elem_id="tip-dd_preset")
                self.preset_button = gr.Button("Preseti uygula", elem_id="tip-btn_preset")
                self.steps_box = gr.Markdown(steps_md([]))
            with gr.Column(scale=2):
                with gr.Row():
                    self.before = gr.Image(label="Önce (mevcut pipeline çıktısı)", type="numpy", height=H_LG, interactive=False)
                    self.after = gr.Image(label="Sonra", type="numpy", height=H_LG, interactive=False)
                self.histogram = gr.Plot(label="Histogram")
                self.status = gr.Markdown(" ")
                with gr.Accordion("Klasik öznitelikler (56; LBP · GLCM · DCT · Laplacian · FFT) — 256 px, alan kutusu merkezli", open=False):
                    self.features_button = gr.Button("Öznitelikleri hesapla")
                    self.features_table = gr.Dataframe(label="öznitelik vektörü", wrap=True)

    # ---------------------------------------------------------------- olaylar
    def wire(self, state, views):
        controls = [*self.sliders, self.mode, self.doc]
        choice = [self.category, self.operation]
        call = [*choice, *self.sliders, self.mode, state.authentic]
        pipeline_out = [state.current, self.after, state.steps, self.steps_box, self.histogram, self.status]
        rewind_out = [state.current, self.before, state.steps, self.steps_box, self.status]
        copy = dict(fn=lambda c: c, inputs=[state.current])

        self.category.change(self.op_choices, [self.category], [self.operation, *controls], api_name="op_choices")
        self.operation.change(self.param_updates, choice, controls, api_name="param_updates")
        gr.context.Context.root_block.load(self.param_updates, choice, controls, api_name="param_updates_1")

        self.preview_button.click(shows_errors(self.preview), [state.current, *call], [self.after, self.histogram, self.status], api_name="preview")
        self.apply_button.click(shows_errors(self.apply_step), [state.current, state.original, state.steps, *call], pipeline_out,
                                api_name="apply_step").then(**copy, outputs=[self.before], api_name="lambda_7")
        self.undo_button.click(shows_errors(self.undo), [state.original, state.steps, state.authentic], rewind_out, api_name="undo").then(
            **copy, outputs=[self.after], api_name="lambda_8")
        self.reset_button.click(self.reset, [state.original], rewind_out, api_name="reset").then(**copy, outputs=[self.after], api_name="lambda_9")
        self.preset_button.click(shows_errors(self.apply_preset), [state.original, self.preset, state.authentic], pipeline_out,
                                 api_name="apply_preset").then(**copy, outputs=[self.before], api_name="lambda_10")
        self.features_button.click(shows_errors(self.classical_features), [state.current, state.mask], [self.features_table],
                                   api_name="classical_features")

    def op_choices(self, cat):
        names = self._ops.names(cat)
        return gr.Dropdown(choices=names, value=names[0]), *self.param_updates(cat, names[0])

    def param_updates(self, cat, name):
        op = self._ops.get(cat, name)
        sliders = [gr.Slider(label=p.label, minimum=p.minimum, maximum=p.maximum, step=p.step, value=p.default, visible=True) for p in op.params]
        sliders += [gr.Slider(visible=False)] * (N_SLIDERS - len(sliders))
        mode = (gr.Dropdown(choices=list(op.modes), value=op.modes[0], visible=True, label="mod") if op.modes
                else gr.Dropdown(choices=[], value=None, visible=False))
        return (*sliders, mode, op.doc or " ")

    def preview(self, cur, cat, name, p1, p2, p3, mode, auth):
        out, info = self._pipeline.run(cur, cat, name, p1, p2, p3, mode, auth)
        return out, hist_figure(cur, out), f"Önizleme: {name} — {info}"

    def apply_step(self, cur, orig, steps, cat, name, p1, p2, p3, mode, auth):
        out, steps, info = self._pipeline.append(cur, steps, cat, name, p1, p2, p3, mode, auth)
        return out, out, steps, steps_md(steps), hist_figure(cur, out), f"Uygulandı: {name} — {info}"

    def undo(self, orig, steps, auth):
        steps = list(steps)[:-1]
        cur = self._pipeline.replay(orig, steps, auth) if orig is not None else None
        return cur, cur, steps, steps_md(steps), "Son adım geri alındı."

    def reset(self, orig):
        return orig, orig, [], steps_md([]), "Pipeline sıfırlandı."

    def apply_preset(self, orig, preset, auth):
        if orig is None:
            raise InputError("Önce bir görüntü yükleyin.")
        cur, steps = self._pipeline.run_preset(orig, preset, auth)
        if not steps:
            return orig, orig, [], steps_md([]), None, "Preset seçilmedi."
        return cur, cur, steps, steps_md(steps), hist_figure(orig, cur), f"Preset uygulandı: {preset}"

    def classical_features(self, cur, mask):
        if cur is None:
            raise InputError("Görüntü yok.")
        return self._features.table(cur, mask)
