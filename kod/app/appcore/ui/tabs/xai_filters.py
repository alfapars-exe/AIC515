"""ui.tabs.xai_filters — 8b · Katman Filtreleri: ilk konvolüsyon katmanlarının kernel'leri ve aktivasyon haritaları."""
from __future__ import annotations

import math

import gradio as gr

from ...errors import InputError
from ...xai.filters import export, figures, report
from ...xai.filters.stages import DEVICES, MAX_REGION, MODE_FULL, NORMS, PER_PAGE, REGION_MODES, STAGES
from ..errors import shows_errors
from .base import LabTab

SOURCE_DATASET, SOURCE_INPUT, SOURCE_UPLOAD = SOURCES = ["Veri setinden örnek", "Girdi sekmesindeki görüntü", "Yeni yükleme"]
DEFAULT_MODEL = "PHASE2/unet_bbox_s42"
N_LAYER_VIEWS, N_FILTER_VIEWS = 6, 9
_STAGE_BY_LABEL = {v: k for k, v in STAGES.items()}


def _stage_of(layer, label):
    """Seçili aşama; katmanda yoksa son aşama."""
    stage = _STAGE_BY_LABEL.get(label)
    return stage if stage in layer.stages else list(layer.stages)[-1]


def _image(label, zoom=False, **kw):
    return gr.Image(label=label, type="numpy", interactive=False, **(dict(elem_classes=["xai-zoom"]) if zoom else {}), **kw)


class FiltersTab(LabTab):
    title = "Katman Filtreleri"

    def __init__(self, service, samples, choices):
        self._service = service
        self._samples = samples
        self._choices = choices

    # ---------------------------------------------------------------- bileşenler
    def build(self, state):
        with gr.Row():
            with gr.Column(scale=1, min_width=340):
                self._build_inputs()
                self._build_view_controls()
            with gr.Column(scale=2):
                self._build_results()
        self.token = gr.State(None)

    def _build_inputs(self):
        models, samples = self._service.models, self._choices.default_samples
        default = DEFAULT_MODEL if DEFAULT_MODEL in models else next(iter(models), None)
        gr.Markdown("#### A) Model ve görüntü seçimi")
        self.model = gr.Dropdown([(m.label, k) for k, m in models.items()], value=default, label="Model (kayıtlı eğitilmiş ağırlıklar)", filterable=True)
        self.architecture = gr.Markdown(self.on_model(default) if default else "Model bulunamadı.", elem_classes="small-md")
        self.source = gr.Radio(SOURCES, value=SOURCE_DATASET, label="Görüntü kaynağı")
        self.key = gr.Dropdown(choices=samples, label="Örnek (bölüm:kimlik)", filterable=True, allow_custom_value=True, visible=True,
                               value=samples[0][1] if samples else None)
        self.upload = gr.Image(label="Görüntü yükle (PNG/JPG)", type="numpy", height=220, visible=False)
        self.region = gr.Radio(REGION_MODES, value=MODE_FULL, label="Analiz bölgesi (tam görüntü: orijinalin tamamı, natif)")
        self.size = gr.Slider(64, MAX_REGION, value=512, step=32, label="Kırpma / küçültme boyutu N (px) — yalnız diğer modlarda")
        with gr.Row():
            self.device = gr.Radio(DEVICES, value="otomatik", label="Cihaz")
            self.max_layers = gr.Slider(1, 8, value=6, step=1, label="En fazla ilk conv katmanı")
        self.run_button = gr.Button("▶ Filtreleri çıkar ve görüntüye uygula", variant="primary", size="lg")

    def _build_view_controls(self):
        gr.Markdown("#### Görünüm")
        self.layer = gr.Dropdown([], label="Analiz edilecek ilk katman")
        self.filter = gr.Slider(0, 63, value=0, step=1, label="Filtre numarası")
        self.stage = gr.Radio(list(STAGES.values()), value=STAGES["act"], label="Aktivasyon aşaması")
        self.norm = gr.Dropdown(NORMS, value=NORMS[0], label="Harita normalizasyonu (yalnız görüntüleme; ham değerler tabloda/indirmede)")
        self.per_filter = gr.Checkbox(True, label="Kernel'leri filtre başına ölçekle (kapalı: katman geneli; 0 = gri)")
        self.page = gr.Slider(1, 4, value=1, step=1, label=f"Filtre–harita çiftleri sayfası ({PER_PAGE}'lık)")
        self.raw_button = gr.Button("Ham değerleri indir (NPZ · CSV · JSON)")
        self.raw_files = gr.File(label="Ham çıktı dosyaları", file_count="multiple")

    def _build_results(self):
        self.status = gr.Markdown("Model ve görüntü seçip **▶** ile başlatın. Kernel'ler checkpoint'ten okunur; yeni filtre "
                                  "eğitilmez/üretilmez; derin katmanlara ilerlenmez.")
        with gr.Tabs():
            with gr.Tab("B · Kernel / filtre ağırlıkları"):
                layer_text = gr.Markdown(" ")
                kernels = _image("İlk katmandaki tüm filtreler (gerçek kernel ağırlıkları)", zoom=True)
                kernel = _image("Seçili filtrenin ağırlık matrisi (değerler hücrelerde)")
                kernel_values = gr.Dataframe(label="Seçili filtrenin ağırlık değerleri", wrap=True, interactive=False)
            with gr.Tab("C · Filtre aktivasyon haritaları"):
                self.pairs = _image("Filtre ↔ öznitelik haritası çiftleri", zoom=True)
                maps = _image("Tüm filtrelerin aktivasyon haritaları (grid)", zoom=True)
                activation = _image("Seçili filtrenin aktivasyon haritası (ham değer ölçeği) + histogram")
                statistics = gr.Dataframe(label="Filtre bazında ham aktivasyon istatistikleri", wrap=True, interactive=False)
            with gr.Tab("D · Orijinal görüntü ile karşılaştırma"):
                filter_text = gr.Markdown(" ")
                description = gr.Markdown(" ", elem_classes="small-md")
                blended = _image("Tam görüntü · seçili filtrenin aktivasyonu orijinal üzerine (tekerlek: yakınlaştır · sürükle: kaydır · çift tık: sıfırla)",
                                 zoom=True, height=720)
                slider = gr.ImageSlider(label="Yan yana karşılaştırma: orijinal ↔ aktivasyon bindirmesi (kaydırıcıyı sürükleyin)", type="numpy", height=620)
                colored = _image("Aktivasyon haritası (orijinal en-boy, renk: magma = pozitif · RdBu = işaretli)", zoom=True, height=620)
                with gr.Row():
                    self.hires_button = gr.Button("⤓ Yüksek çözünürlüklü dışa aktar (natif PNG/NPY · 300 dpi PNG · PDF)")
                self.hires_files = gr.File(label="Yüksek çözünürlüklü dosyalar", file_count="multiple")
                comparison = _image("Orijinal ↔ filtre çıktısı (ilk katmanda kanal katkıları W⋆x)")
                strongest = _image("Görüntüde en güçlü yanıt veren filtreler (kenar / çizgi / doku)")
            with gr.Tab("Katman özeti ve doğrulama"):
                self.verification = gr.Markdown(" ")
                self.layers = gr.Dataframe(label="Tespit edilen ilk katmanlar", wrap=True, interactive=False)
        self.layer_out = [layer_text, kernels, self.pairs, maps, statistics, strongest]                                       # render_layer
        self.filter_out = [kernel, kernel_values, activation, comparison, filter_text, blended, slider, colored, description]  # render_filter

    # ---------------------------------------------------------------- olaylar
    def wire(self, state, views):
        layer_in = [self.token, self.layer, self.stage, self.norm, self.per_filter, self.page]
        filter_in = [self.token, self.layer, self.filter, self.stage, self.norm]
        self.model.change(self.on_model, [self.model], [self.architecture], api_name="on_model")
        self.source.change(lambda s: (gr.update(visible=s == SOURCE_DATASET), gr.update(visible=s == SOURCE_UPLOAD)), [self.source],
                           [self.key, self.upload], api_name="lambda")
        self.run_button.click(
            shows_errors(self.on_run),
            [self.model, self.source, self.key, self.upload, state.original, state.mask, self.region, self.size, self.device, self.max_layers,
             self.stage, self.norm, self.per_filter],
            [self.token, self.status, self.layer, self.filter, self.page, self.stage, self.verification, self.layers] + self.layer_out + self.filter_out,
            api_name="on_run")
        self.layer.input(self.on_layer, [self.token, self.layer, self.stage, self.norm, self.per_filter],
                         [self.filter, self.page, self.stage] + self.layer_out + self.filter_out, api_name="on_layer")
        for control, suffix in ((self.stage, ""), (self.norm, "_1")):
            control.input(self.render_layer, layer_in, self.layer_out, api_name="render_layer" + suffix).then(
                self.render_filter, filter_in, self.filter_out, api_name="render_filter" + suffix)
        self.per_filter.input(self.render_layer, layer_in, self.layer_out, api_name="render_layer_2")
        self.filter.release(self.render_filter, filter_in, self.filter_out, api_name="render_filter_2")
        self.page.release(self.render_pairs, layer_in, [self.pairs], api_name="render_pairs")
        self.hires_button.click(shows_errors(self.on_hr), filter_in, [self.hires_files], api_name="on_hr")
        self.raw_button.click(lambda t, li, f: self._raw_files(t, li, f), [self.token, self.layer, self.filter], [self.raw_files], api_name="lambda_1")

    def on_model(self, key):
        return self._service.describe_model(key)

    def _source_image(self, source, key, upload, original, mask):
        """(görüntü, maske, açıklama)"""
        if source == SOURCE_DATASET:
            if not key:
                raise InputError("Veri setinden bir örnek seçin.")
            try:
                s = self._samples.load(key)
            except Exception as e:  # noqa: BLE001 — okunamayan dosya kullanıcıya bildirilir
                raise InputError(f"Örnek yüklenemedi: {e}") from e
            return s.image, s.mask, f"veri seti `{key}`"
        if source == SOURCE_INPUT:
            if original is None:
                raise InputError("Girdi sekmesinde yüklü görüntü yok.")
            return original, mask, "Girdi sekmesindeki görüntü"
        if upload is None:
            raise InputError("Bir görüntü yükleyin.")
        return upload, None, "yüklenen görüntü"

    @staticmethod
    def _layer_controls(layer, stage_label):
        """(filtre kaydırıcısı, sayfa kaydırıcısı, aşama seçimi, seçilen aşama etiketi)"""
        labels = [STAGES[k] for k in layer.stages]
        chosen = stage_label if stage_label in labels else labels[-1]
        return (gr.update(maximum=layer.n_filters - 1, value=0), gr.update(maximum=max(1, math.ceil(layer.n_filters / PER_PAGE)), value=1),
                gr.update(choices=labels, value=chosen), chosen)

    def on_run(self, key, src, skey, up, orig, msk, region_mode, size, dev, maxl, stage_lab, norm, pf):
        if not key:
            raise InputError("Model seçin.")
        img, mask, description = self._source_image(src, skey, up, orig, msk)
        an = self._service.run(key, img, mask, region_mode, size, dev, maxl)
        filters, pages, stages, chosen = self._layer_controls(an.layers[0], stage_lab)
        verification = report.verify_md(an)
        status = (f"**{an.model_label}** · `{an.arch}` · kaynak: {description} · {len(an.layers)} ilk conv katmanı tespit edildi.  \n" + verification)
        layers = [(f"{L.idx} · {L.name} · {L.weight.shape[0]} filtre {L.conv['kernel'][0]}×{L.conv['kernel'][1]} · 1/{L.out_stride:g}", L.idx)
                  for L in an.layers]
        return ([an.token, status, gr.update(choices=layers, value=0), filters, pages, stages, verification, report.layers_df(an)]
                + self.render_layer(an.token, 0, chosen, norm, pf, 1) + self.render_filter(an.token, 0, 0, chosen, norm))

    def on_layer(self, token, li, stage_lab, norm, pf):
        an = self._service.get(token)
        if an is None or li is None:
            return [gr.update()] * 3 + [None] * (N_LAYER_VIEWS + N_FILTER_VIEWS)
        filters, pages, stages, chosen = self._layer_controls(an.layers[int(li)], stage_lab)
        return ([filters, pages, stages] + self.render_layer(token, li, chosen, norm, pf, 1) + self.render_filter(token, li, 0, chosen, norm))

    @figures.plot_locked
    def render_layer(self, token, li, stage_lab, norm, per_filter, page):
        an = self._service.get(token)
        if an is None:
            return [" "] + [None] * (N_LAYER_VIEWS - 1)
        L = an.layers[int(li)]
        st = _stage_of(L, stage_lab)
        return [report.layer_md(an, L), figures.fig_kernel_grid(L, bool(per_filter)), figures.fig_pairs(an, L, st, int(page), norm, bool(per_filter)),
                figures.fig_act_grid(an, L, st, norm), report.stats_df(an, L, st), figures.fig_top_filters(an, L, st, norm)]

    @figures.plot_locked
    def render_filter(self, token, li, f, stage_lab, norm):
        an = self._service.get(token)
        if an is None:
            return [None, None, None, None, " ", None, None, None, " "]
        L = an.layers[int(li)]
        f = int(min(max(0, int(f)), L.n_filters - 1))
        st = _stage_of(L, stage_lab)
        base, colored, blended, description = figures.act_on_original(an, L, f, st, norm)
        return [figures.fig_kernel_detail(an, L, f), report.kernel_values_df(an, L, f), figures.fig_act_detail(an, L, st, f),
                figures.fig_compare(an, L, f, st, norm), report.filter_md(an, L, f), blended, (base, blended), colored, description]

    @figures.plot_locked
    def render_pairs(self, token, li, stage_lab, norm, per_filter, page):
        an = self._service.get(token)
        if an is None:
            return None
        L = an.layers[int(li)]
        return figures.fig_pairs(an, L, _stage_of(L, stage_lab), int(page), norm, bool(per_filter))

    @figures.plot_locked
    def on_hr(self, token, li, f, stage_lab, norm):
        an = self._service.get(token)
        if an is None:
            raise InputError("Önce analizi çalıştırın.")
        L = an.layers[int(li or 0)]
        return export.export_full_hr(an, L, int(f), _stage_of(L, stage_lab), norm)

    def _raw_files(self, token, li, f):
        an = self._service.get(token)
        return export.export_raw(an, an.layers[int(li or 0)], int(f)) if an else None
