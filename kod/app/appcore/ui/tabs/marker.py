"""ui.tabs.marker — 6 · Yeşil işaretçi sondası."""
from __future__ import annotations

import gradio as gr

from ...domain.imaging import to_rgb
from ...domain.marker import highlight, scan_marker
from ...domain.rendering import disp
from ...errors import InputError
from ..errors import shows_errors
from ..presenters import marker_md
from ..theme import H_LG
from .base import LabTab


class MarkerTab(LabTab):
    title = "6 · Yeşil işaretçi sondası"

    def build(self, state):
        gr.Markdown("Veri seti üretim hattının bıraktığı **yeşil işaretçi kalıntısı** (PHASE 2 Ek-C): G − max(R,B) > 50 ve G > 110. "
                    "Sahtelerin %75,4'ünde bbox iç kenarında görülür ve tüm modellerin kullandığı bir kısayoldur. "
                    "Simülasyondaki 'işaretçi onarılmış' ve 'yalnız işaretçi' senaryoları bu etkiyi ölçer.")
        self.run_button = gr.Button("Mevcut görüntüde işaretçiyi ara", variant="primary", elem_id="tip-btn_green")
        with gr.Row():
            with gr.Column(scale=2):
                self.view = gr.Image(label="İşaretçi pikselleri (magenta)", type="numpy", height=H_LG, interactive=False)
            with gr.Column(scale=1):
                self.text = gr.Markdown(" ")

    def wire(self, state, views):
        self.run_button.click(shows_errors(self.run_green), [state.current, state.mask, state.authentic], [self.view, self.text], api_name="run_green")

    def run_green(self, cur, mask, auth):
        if cur is None:
            raise InputError("Görüntü yok.")
        rgb = to_rgb(cur)
        scan = scan_marker(rgb, mask, auth)
        return disp(highlight(rgb, scan.mask)), marker_md(scan)
