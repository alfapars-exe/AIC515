"""ui.tabs.simulation — 0 · Simülasyon: örnek seçimi → senaryo → modeller → adım adım sonuç."""
from __future__ import annotations

import gradio as gr

from ...domain.degradations import DEGRADATION_LABELS
from ...domain.entities import Sample
from ...domain.rendering import disp, overlay
from ...domain.scenarios import SCENARIO_LABELS
from ...errors import InputError
from ...formatting import show_df
from ...services.simulation import SimulationRequest
from ..errors import shows_errors
from ..presenters import sample_md, steps_md
from ..state import ALL, DEFAULT_MAX_MP, DEFAULT_SPLIT, document_update
from ..theme import H_MD, H_XL, LEGEND_MD
from .base import LabTab

SUMMARY_COLUMNS = ["Model", "Karar", "Doğru", "Görüntü skoru", "F1 bbox-GT", "IoU bbox-GT", "F1 piksel-GT", "Süre s"]
PREVIEW_SIDE = 900


def sim_summary(df):
    """Simülasyon tablosunun özet görünümü (aynı satırlar, yalnız temel sütunlar)."""
    if df is None or not len(df):
        return None
    return df[[c for c in SUMMARY_COLUMNS if c in df.columns]]


class SimulationTab(LabTab):
    title = "0 · Simülasyon"

    def __init__(self, service, samples, models, choices):
        self._service = service
        self._samples = samples
        self._models = models
        self._choices = choices

    # ---------------------------------------------------------------- bileşenler
    def build(self, state):
        with gr.Row():
            with gr.Column(scale=1, min_width=340):
                self._build_filters()
                self._build_scenario()
                self._build_models()
            with gr.Column(scale=2):
                self._build_results()

    def _build_filters(self):
        c = self._choices
        gr.Markdown("#### 1) Örnek seçimi")
        with gr.Row():
            split = gr.Dropdown(c.splits, value=DEFAULT_SPLIT, label="Bölüm", elem_id="tip-f_split")
            source = gr.Dropdown(c.sources, value=ALL, label="Kaynak veri seti", elem_id="tip-f_source")
        with gr.Row():
            tool = gr.Dropdown(c.tools, value=ALL, label="Inpainting üreticisi", elem_id="tip-f_tool")
            area = gr.Dropdown(c.areas, value=ALL, label="Kurcalanan alan oranı", elem_id="tip-f_area")
        with gr.Row():
            marker = gr.Dropdown(c.markers, value=ALL, label="Yeşil işaretçi kalıntısı", elem_id="tip-f_marker")
            max_mp = gr.Slider(0.1, 40, value=DEFAULT_MAX_MP, step=0.1, label="En fazla megapiksel", elem_id="tip-f_mp")
        pair = gr.Checkbox(False, label="Yalnız authentic eşi olanlar (piksel-GT ve işaretçi senaryoları için gerekli)", elem_id="tip-f_pair")
        with gr.Row():
            self.filter_button = gr.Button("Filtrele", elem_id="tip-b_filter")
            self.random_button = gr.Button("🎲 Rastgele seç", variant="secondary", elem_id="tip-b_rand")
        self.count = gr.Markdown(" ", elem_classes="small-md")
        self.key = gr.Dropdown(choices=c.default_samples, label="Örnek (bölüm:kimlik)", filterable=True, allow_custom_value=True, elem_id="tip-dd_key")
        self.filters = [split, source, tool, area, pair, marker, max_mp]

    def _build_scenario(self):
        gr.Markdown("#### 2) Senaryo")
        self.scenario = gr.Radio(SCENARIO_LABELS, value=SCENARIO_LABELS[0], label="Girdi senaryosu", elem_id="tip-rd_input")
        self.degradation = gr.Dropdown(DEGRADATION_LABELS, value=DEGRADATION_LABELS[0], label="Test-zamanı bozulma", elem_id="tip-dd_deg")
        self.use_pipeline = gr.Checkbox(False, label="Ön işleme sekmesindeki pipeline'ı da uygula", elem_id="tip-ck_pipe")

    def _build_models(self):
        m = self._models
        gr.Markdown("#### 3) Modeller")
        self.localizers = gr.Dropdown(choices=m.localizer_options, value=m.default_localizers, multiselect=True, filterable=True,
                                      label=f"Lokalizasyon modelleri (U-Net · DeepLabV3+ · YOLO11) — {len(m.localizers)} seçenek", elem_id="tip-cg_unet")
        self.classifiers = gr.Dropdown(choices=m.classifier_options, value=m.default_classifiers, multiselect=True,
                                       label="ResNet-18 (patch sınıflandırma)", elem_id="tip-cg_res")
        self.stride = gr.Slider(56, 224, value=112, step=8, label="ResNet kayan pencere adımı (px)", elem_id="tip-sl_stride_sim")
        self.run_button = gr.Button("▶ Simülasyonu başlat", variant="primary", size="lg", elem_id="tip-b_sim")
        self.transfer_button = gr.Button("Bu örneği ön işleme / model sekmelerine aktar", elem_id="tip-b_to_tabs")

    def _build_results(self):
        with gr.Row():
            self.preview_image = gr.Image(label="Seçilen örnek", type="numpy", height=H_MD, interactive=False)
            self.preview_gt = gr.Image(label="Resmî GT (mavi kutu)", type="numpy", height=H_MD, interactive=False)
        self.preview_info = gr.Markdown("Bir örnek seçin ya da 🎲 ile rastgele seçin.")
        self.verdict = gr.Markdown(" ", elem_id="verdict")
        gr.Markdown(LEGEND_MD, elem_classes="legend-md")
        with gr.Tabs():
            with gr.Tab("Sonuç tablosu"):
                self.summary = gr.Dataframe(label="Özet: karar ve temel ölçütler", wrap=True, interactive=False)
                with gr.Accordion("Tüm ölçütler (18 sütun)", open=False):
                    self.table = gr.Dataframe(label="Model bazında sonuçlar", wrap=True, interactive=False)
                self.log = gr.Markdown(" ")
            with gr.Tab("Yakın plan"):
                self.zoom = gr.Image(label="Yakın plan: alan kutusu çevresi (girdi · GT · model tahminleri)", type="numpy", height=H_XL, interactive=False)
            with gr.Tab("Adım adım çıktılar"):
                self.gallery = gr.Gallery(label="Adım adım çıktılar", columns=3, height=H_XL, object_fit="contain", preview=False, format="jpeg")
            with gr.Tab("Rapor dosyaları"):
                self.files = gr.File(label="Simülasyon raporu (MD · JSON · CSV · PNG)", file_count="multiple")

    # ---------------------------------------------------------------- olaylar
    def wire(self, state, views):
        self.filter_button.click(self.sim_filter, self.filters, [self.key, self.count], api_name="sim_filter")
        self.random_button.click(shows_errors(self.sim_random), self.filters, [self.key, self.count], api_name="sim_random")
        self.key.change(shows_errors(self.sim_preview), [self.key], [self.preview_image, self.preview_gt, self.preview_info], api_name="sim_preview")
        self.run_button.click(
            shows_errors(self.simulate),
            [self.key, self.scenario, self.degradation, self.use_pipeline, state.steps, self.localizers, self.classifiers, self.stride],
            [self.log, self.gallery, self.table, self.verdict, self.zoom, self.files, state.simulation], api_name="simulate",
        ).then(sim_summary, [self.table], [self.summary], api_name="sim_summary")
        self.transfer_button.click(shows_errors(self.sim_to_tabs), [state.simulation], state.document + views.document + [views.steps],
                                   api_name="sim_to_tabs")

    def sim_filter(self, split, source, tool, area, pair_only, marker, max_mp):
        df = self._samples.filter(split, source, tool, area, pair_only, marker, max_mp)
        return gr.Dropdown(choices=self._samples.choices(df), value=None), f"{len(df)} örnek filtreye uyuyor."

    def sim_random(self, split, source, tool, area, pair_only, marker, max_mp):
        df = self._samples.filter(split, source, tool, area, pair_only, marker, max_mp)
        key = self._samples.pick_random(df)
        if key is None:
            raise InputError("Filtreye uyan, bucket'ta mevcut örnek bulunamadı.")
        return gr.Dropdown(choices=self._samples.choices(df), value=key), f"{len(df)} örnek filtreye uyuyor · rastgele seçildi: `{key}`"

    def sim_preview(self, key):
        key = (key or "").strip()
        if not key:
            return None, None, "Örnek seçilmedi."
        if key not in self._samples:
            return None, None, f"⚠ '{key}' veri setinde yok (biçim: testing:000000045)."
        if not self._samples.exists(key):
            return None, None, f"⚠ '{key}' dosyası veri kökünde bulunamadı."
        s = self._samples.load(key)
        gt_view = overlay(s.image, None, s.mask > 127) if s.mask is not None else s.image
        return disp(s.image, PREVIEW_SIDE), disp(gt_view, PREVIEW_SIDE), sample_md(s)

    def simulate(self, key, input_type, degradation, use_pipeline, steps, unet_sel, resnet_sel, stride):
        """Adım adım simülasyon (generator). Her adımda arayüz güncellenir."""
        request = SimulationRequest((key or "").strip(), input_type, degradation, list(steps or []) if use_pipeline else [],
                                    list(unet_sel or []), list(resnet_sel or []), int(stride))
        sent = -1
        for u in self._service.run(request):
            # Galeri yalnız yeni görüntü eklendiyse gönderilir (ağ yükünü azaltır)
            gallery = list(u.gallery) if (len(u.gallery) != sent or u.final) else gr.skip()
            sent = len(u.gallery)
            yield "\n".join(u.log), gallery, show_df(u.table), u.verdict, u.zoom, u.files, u.state

    def sim_to_tabs(self, state):
        if not state:
            raise InputError("Önce bir simülasyon çalıştırın.")
        sample = Sample(state["key"], state["forged"], state["mask"], state["auth"], self._samples.load(state["key"]).meta)
        gr.Info(f"{sample.key} diğer sekmelere aktarıldı.")
        return (*document_update(sample, sample_md(sample)), steps_md([]))
