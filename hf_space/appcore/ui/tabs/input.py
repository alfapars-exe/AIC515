"""ui.tabs.input — 2 · Girdi: dosya yükleme, veri seti örneği, taslaklar."""
from __future__ import annotations

import gradio as gr

from ...domain.entities import DocumentInput
from ...errors import InputError
from ..errors import shows_errors, warn
from ..presenters import document_md, draft_info_md, draft_loaded_md, draft_saved_md, sample_md, steps_md
from ..state import document_update
from ..theme import H_LG, H_MD, H_SM
from .base import LabTab


class InputTab(LabTab):
    title = "2 · Girdi"

    def __init__(self, documents, choices):
        self._documents = documents
        self._choices = choices

    def build(self, state):
        with gr.Row():
            with gr.Column(scale=1):
                self.image = gr.Image(label="Sahte (forged) görüntü — PNG/JPG", type="numpy", height=H_MD, elem_id="tip-in_img")
                self.mask = gr.Image(label="GT maskesi (isteğe bağlı, 0/255)", type="numpy", height=H_SM, image_mode="L", elem_id="tip-in_mask")
                self.authentic = gr.Image(label="Authentic eş (isteğe bağlı; piksel-değişim GT için)", type="numpy", height=H_SM, elem_id="tip-in_auth")
                self.upload_button = gr.Button("Yüklenenleri kullan", variant="primary", elem_id="tip-btn_load")
                self.sample = gr.Dropdown(choices=self._choices.all_samples, label="örnek (bölüm:kimlik)", filterable=True, allow_custom_value=True, elem_id="tip-dd_sample")
                self.sample_button = gr.Button("Örneği yükle", elem_id="tip-btn_sample")
                self._build_drafts()
            with gr.Column(scale=1):
                self.info = gr.Markdown("Görüntü yükleyin ya da örnek seçin.")
                self.view_original = gr.Image(label="Orijinal", type="numpy", height=H_LG, interactive=False)
                with gr.Row():
                    self.view_mask = gr.Image(label="GT maskesi", type="numpy", height=H_SM, interactive=False)
                    self.view_authentic = gr.Image(label="Authentic eş", type="numpy", height=H_SM, interactive=False)

    def _build_drafts(self):
        with gr.Accordion("💾 Taslaklar (sonra kullanmak için kaydet)", open=True):
            self.draft_name = gr.Textbox(label="Taslak adı", placeholder="ör. cord fişi · indirim alanı", elem_id="tip-tx_draft")
            self.draft_save_button = gr.Button("💾 Taslak olarak kaydet", variant="secondary", elem_id="tip-btn_dsave")
            self.draft = gr.Dropdown(choices=self._documents.draft_choices(), label="Kayıtlı taslaklar", filterable=True, elem_id="tip-dd_draft")
            with gr.Row():
                self.draft_load_button = gr.Button("📂 Taslağı yükle", variant="primary", elem_id="tip-btn_dload")
                self.draft_refresh_button = gr.Button("↻", scale=0, min_width=48)
                self.draft_delete_button = gr.Button("🗑 Sil", variant="stop", scale=0, min_width=72, elem_id="tip-btn_ddel")
            self.draft_status = gr.Markdown(" ", elem_classes="small-md")

    # ---------------------------------------------------------------- olaylar
    def wire(self, state, views):
        uploads = [self.image, self.mask, self.authentic]
        document = state.document + views.document
        self.upload_button.click(shows_errors(self.on_upload), uploads, document, api_name="on_upload").then(
            lambda: steps_md([]), None, views.steps, api_name="lambda_2")
        self.sample_button.click(shows_errors(self.on_sample), [self.sample], document, api_name="on_sample").then(
            lambda: steps_md([]), None, views.steps, api_name="lambda_3")
        self.draft_save_button.click(
            shows_errors(self.draft_save),
            [self.draft_name, state.original, state.mask, state.authentic, state.steps, *uploads, self.sample],
            [self.draft, self.draft_status], api_name="draft_save")
        self.draft_load_button.click(shows_errors(self.draft_load), [self.draft], document + [views.steps, *uploads, self.draft_status],
                                     api_name="draft_load").then(lambda c: c, [state.current], [views.after], api_name="lambda_4")
        self.draft_delete_button.click(shows_errors(self.draft_delete), [self.draft], [self.draft, self.draft_status], api_name="draft_delete")
        self.draft_refresh_button.click(lambda v: self._draft_dropdown(v), [self.draft], [self.draft], api_name="lambda_5")
        gr.context.Context.root_block.load(lambda: self._draft_dropdown(), None, [self.draft], api_name="lambda_6")

    def on_upload(self, img, mask, auth):
        doc, warnings = self._documents.from_upload(img, mask, auth)
        warn(warnings)
        return document_update(doc, document_md(doc))

    def on_sample(self, key):
        s = self._documents.from_sample(key)
        return document_update(s, sample_md(s) + "  \n" + document_md(s))

    def _draft_dropdown(self, value=None):
        choices = self._documents.draft_choices()
        ids = [i for _, i in choices]
        return gr.Dropdown(choices=choices, value=value if value in ids else (ids[0] if ids else None))

    def draft_save(self, name, orig, mask, auth, steps, up_img, up_mask, up_auth, sample_key):
        """Girdi sekmesinde yüklü olanı (yoksa yükleme alanlarındakini) taslak olarak kaydeder."""
        if orig is not None:
            doc, source = DocumentInput(orig, mask, auth), "yüklü girdi"
        elif up_img is None:
            raise InputError("Kaydedilecek görüntü yok: önce görüntü yükleyin ya da örnek seçin.")
        else:
            (doc, warnings), steps, source = self._documents.from_upload(up_img, up_mask, up_auth), [], "yükleme alanları"
            warn(warnings)
        draft_id, meta, folder = self._documents.save_draft(name, doc, steps, sample_key, source)
        return self._draft_dropdown(draft_id), draft_saved_md(meta, folder)

    def draft_load(self, did):
        d = self._documents.load_draft(did)
        doc = d.document
        return (*document_update(doc, draft_info_md(did, d), d.current, d.steps), steps_md(d.steps),
                doc.image, doc.mask, doc.authentic, draft_loaded_md(did, d))

    def draft_delete(self, did):
        self._documents.delete_draft(did)
        return self._draft_dropdown(), f"🗑 Taslak silindi: `{did}`"
