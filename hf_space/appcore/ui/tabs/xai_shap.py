"""ui.tabs.xai_shap — 8a · SHAP Açıklamaları: ① tahmin → ② açıklama → ③ model karşılaştırma."""
from __future__ import annotations

import gradio as gr

from ...xai.shap.modes import MODES
from ...xai.shap.render import DISTRIBUTION, PANEL_NAMES
from ...xai.shap.service import METHODS, REFERENCES
from ...xai.shap.session import SOURCE_UPLOAD, SOURCES, SourceImages
from ..errors import shows_errors, warn
from ..theme import H_LG, H_MD, H_SM, H_XL
from .base import LabTab

ZOOMABLE = ["xai-zoom"]
TARGETS, REFERENCE_LABELS = list(MODES), list(REFERENCES)


def _panel(label, height):
    return gr.Image(label=label, type="numpy", height=height, interactive=False, elem_classes=ZOOMABLE)


def _xai_show_outputs(view, choice):
    """[özet, 6 panel, kaydırıcı (orijinal ↔ bindirme), katkı dağılımı]"""
    view = view or {}
    summary = view.get("sums", {}).get(choice, " ")
    panels = view.get("panels", {}).get(choice)
    if panels is None:
        return [summary] + [None] * (len(PANEL_NAMES) + 2)
    a, b = panels.get(PANEL_NAMES[0]), panels.get(PANEL_NAMES[2])
    slider = (a, b) if a is not None and b is not None and a.shape == b.shape else None
    return [summary] + [panels.get(n) for n in PANEL_NAMES] + [slider, panels.get(DISTRIBUTION)]


class ShapTab(LabTab):
    title = "SHAP Açıklamaları"

    def __init__(self, service, models):
        self._service = service
        self._models = models

    # ---------------------------------------------------------------- bileşenler
    def build(self, state):
        self.session = gr.State(None)
        self.view = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1, min_width=340):
                self._build_inputs()
                self._build_options()
            with gr.Column(scale=2):
                self._build_results()

    def _build_inputs(self):
        m = self._models
        gr.Markdown("#### 1) Görüntü ve modeller")
        self.source = gr.Radio(SOURCES, value=SOURCES[0], label="Görüntü kaynağı", elem_id="tip-x_src")
        with gr.Group(visible=False) as self.upload_group:
            image = gr.Image(label="Görüntü", type="numpy", height=H_SM, elem_id="tip-x_up_img")
            with gr.Row():
                authentic = gr.Image(label="Authentic eş (isteğe bağlı)", type="numpy", height=H_SM, elem_id="tip-x_up_auth")
                gt = gr.Image(label="GT maskesi (isteğe bağlı)", type="numpy", height=H_SM, image_mode="L", elem_id="tip-x_up_gt")
        self.uploads = [image, authentic, gt]
        self.localizers = gr.Dropdown(choices=m.localizer_options, value=self._service.window_models(m.default_localizers), multiselect=True, filterable=True,
                                      label="U-Net / DeepLabV3+ / YOLO11 (YOLO: yalnız tam görüntü hedefleri)", elem_id="tip-x_unet")
        self.classifiers = gr.Dropdown(choices=m.classifier_options, value=m.default_classifiers, multiselect=True, label="ResNet-18", elem_id="tip-x_res")
        gr.Markdown(self._service.unsupported_text(), elem_classes="small-md")
        self.predict_button = gr.Button("① Tahmin yap", variant="primary", elem_id="tip-b_xpred")

    def _build_options(self):
        gr.Markdown("#### 2) SHAP")
        self.target = gr.Radio(TARGETS, value=TARGETS[0], label="Açıklanacak hedef", elem_id="tip-x_target")
        self.top_k = gr.Slider(1, 3, value=3, step=1, label="Tespit sayısı k", elem_id="tip-x_k")
        self.method = gr.Radio(METHODS, value=METHODS[0], label="Yöntem", elem_id="tip-x_method")
        self.reference = gr.Dropdown(REFERENCE_LABELS, value=REFERENCE_LABELS[0], label="Referans (arka plan)", elem_id="tip-x_ref")
        self.evals = gr.Slider(200, 3000, value=800, step=100, label="max_evals (Partition bütçesi)", elem_id="tip-x_evals")
        self.explain_button = gr.Button("② SHAP analizini başlat", variant="primary", elem_id="tip-b_xshap")
        self.compare_button = gr.Button("③ Modelleri karşılaştır", elem_id="tip-b_xcmp")

    def _build_results(self):
        self.status = gr.Markdown("① ile tahmin yapın, ② ile seçilen hedefleri SHAP ile açıklayın, ③ ile modelleri aynı pencerede karşılaştırın.")
        self.predictions = gr.Dataframe(label="Tahminler (uygulamanın kendi çıkarımı)", wrap=True, interactive=False)
        self.table = gr.Dataframe(label="SHAP sonuçları", wrap=True, interactive=False)
        self.location = gr.Image(label="Açıklanan alanların konumu (tam görüntü hedefinde çerçeve = görüntünün tamamı)", type="numpy", height=H_MD, interactive=False)
        self.shown = gr.Dropdown(choices=[], label="Gösterilecek açıklama", elem_id="tip-x_show")
        summary = gr.Markdown(" ")
        gr.Markdown("Görüntüler en-boy oranı korunarak gösterilir · **fare tekerleği**: imleç çevresinde yakınlaştır (32×'e kadar) · "
                    "**sürükle**: kaydır · **çift tık**: sıfırla · sağ üst düğmeler: tam ekran / indir. Natif çözünürlüklü "
                    "PNG/NPY ve 300 dpi PNG + PDF yayın şekilleri aşağıdaki dışa aktarımdadır.", elem_classes="small-md")
        slider = gr.ImageSlider(label="Yan yana karşılaştırma: orijinal ↔ SHAP bindirmesi (kaydırıcıyı sürükleyin)", type="numpy", height=H_XL)
        with gr.Row():
            original = _panel("Orijinal — tam görüntü ya da açıklanan pencere (mavi: GT · magenta: işaretçi · yeşil: hedef)", H_XL)
            blended = _panel("Bindirme (aynı koordinat sistemi)", H_XL)
        with gr.Row():
            heat = _panel("SHAP ısı haritası (kırmızı: SAHTE yönü · mavi: GERÇEK yönü)", H_LG)
            classes = _panel("Sınıf panelleri: SAHTE | GERÇEK (= −SAHTE)", H_LG)
        with gr.Row():
            positive = _panel("Pozitif katkı (SAHTE'yi artıran bölgeler)", H_LG)
            negative = _panel("Negatif katkı (GERÇEK'e iten bölgeler)", H_LG)
        distribution = gr.Image(label="Açıklanan hedef sınıfına (SAHTE) katkı dağılımı: histogram · birikimli kütle · toplamlar (GT içi/dışı)", type="numpy", height=H_MD, interactive=False)
        self.detail = [summary, original, heat, blended, positive, negative, classes, slider, distribution]  # _xai_show_outputs sırası
        self.mass = gr.Image(label="Pozitif SHAP kütlesinin bölgelere dağılımı (GT kutusu / kenar halkası / işaretçi / geri kalan)", type="numpy", interactive=False)
        with gr.Accordion("Tüm paneller (galeri)", open=False):
            self.gallery = gr.Gallery(columns=3, height=H_LG, object_fit="contain", preview=False, format="png")
        with gr.Accordion("Model karşılaştırması (③)", open=True):
            text = gr.Markdown(" ")
            figure = gr.Image(label="IoU · Spearman · ortak/özgü bölge", type="numpy", interactive=False)
            table = gr.Dataframe(label="Karşılaştırılan açıklamalar", wrap=True, interactive=False)
        self.comparison = [text, figure, table]
        self.files = gr.File(label="Dışa aktarım (PNG paneller · JSON · NPZ · MD rapor)", file_count="multiple")

    # ---------------------------------------------------------------- olaylar
    def wire(self, state, views):
        self.source.change(lambda v: gr.update(visible=v == SOURCE_UPLOAD), [self.source], [self.upload_group], api_name="lambda_13")
        self.predict_button.click(
            shows_errors(self.xai_predict),
            [self.source, self.localizers, self.classifiers, state.original, state.current, state.mask, state.authentic, state.simulation, *self.uploads],
            [self.predictions, self.status, self.session], api_name="xai_predict")
        budget = [self.method, self.reference, self.evals]
        self.explain_button.click(
            shows_errors(self.xai_run), [self.session, self.target, self.top_k, *budget],
            [self.status, self.table, self.location, self.shown, self.view, self.mass, self.gallery, self.files] + self.detail, api_name="xai_run")
        self.shown.change(_xai_show_outputs, [self.view, self.shown], self.detail, api_name="_xai_show_outputs")
        self.compare_button.click(shows_errors(self.xai_compare), [self.session, *budget], [*self.comparison, self.files], api_name="xai_compare")

    def xai_predict(self, src, unets, resnets, orig, cur, mask, auth, sim, up_img, up_auth, up_gt):
        """① Tahmin: mevcut gpu_infer DEĞİŞTİRİLMEDEN çağrılır; skor, eşik, karar ve tespit listesi."""
        return self._service.predict(src, SourceImages(orig, cur, mask, auth, sim, up_img, up_auth, up_gt), unets, resnets)

    def xai_run(self, st, mode, k, method, ref, evals):
        """② SHAP: tahminden bağımsız; önbellekte olan (model, hedef, yöntem, referans, bütçe) yeniden hesaplanmaz."""
        r = self._service.explain(st, mode, k, method, ref, evals)
        warn(r.warnings)
        v = r.rendering
        choices = list(v.summaries)
        first = choices[0] if choices else None
        view = dict(panels=v.panels, sums=v.summaries)
        return [r.status, r.table, v.location, gr.update(choices=choices, value=first), view, v.mass_chart, v.gallery, r.files] + _xai_show_outputs(view, first)

    def xai_compare(self, st, method, ref, evals):
        """③ Karşılaştırma: tüm modeller AYNI pencereyi açıklar (önbellek kullanılır); IoU/Dice, Spearman, ortak/özgü bölge."""
        r = self._service.compare(st, method, ref, evals)
        return r.text, r.figure, r.table, r.files
