"""ui.lab_app — laboratuvar uygulaması: sekmeler, olay bağlantıları, /analiz ürün sayfası ve MCP aracı."""
from __future__ import annotations

import gradio as gr

from .. import runtime
from .mcp import restrict_mcp_tools
from .product_page import ProductPage
from .state import DocumentViews, LabState, ModelChoices, SampleChoices
from .tabs.batch import BatchTab
from .tabs.input import InputTab
from .tabs.localization import LocalizationTab
from .tabs.marker import MarkerTab
from .tabs.preprocessing import PreprocessingTab
from .tabs.resnet import ResNetTab
from .tabs.results import ResultsTab
from .tabs.simulation import SimulationTab
from .theme import TIP_JS
from .zoom import ZOOM_JS

XAI_MD = ("**Açıklanabilirlik (XAI)** — birbirinden bağımsız iki özellik: **SHAP Açıklamaları** modelin tahmin "
          "kararına görüntü bölgelerinin katkısını açıklar (`xai/shap/`); **Katman Filtreleri** eğitilmiş modelin ilk "
          "konvolüsyon katmanlarındaki gerçek filtre ağırlıklarını ve bunların görüntüye uygulanmasıyla oluşan aktivasyon "
          "haritalarını gösterir (`xai/filters/`; filtre eğitilmez/üretilmez, ağırlıklar ve mimari değişmez).")


def status_line(c, models) -> str:
    """Başlık altındaki durum satırı: uygulamanın gerçekten çalışır durumda olduğunu tek bakışta gösterir."""
    device = {"cuda": "GPU (CUDA)", "cpu": "CPU"}.get(str(c.device), str(c.device)) + (" · ZeroGPU" if runtime.ZERO_GPU else "")
    dataset = c.settings.dataset
    return (f"**Durum** · {len(c.store.loaded)} model yüklü ({len(models.localizers)} lokalizasyon · {len(models.classifiers)} sınıflandırma) · cihaz: {device} · "
            f"veri seti: {len(c.samples.index()):,} örnek".replace(",", ".") + f" · veri kökü: `{dataset.parent.parent if dataset.exists() else 'bulunamadı'}`")


def _xai_tabs(c, models, samples):
    """(kurulabilen XAI sekmeleri, [(başlık, hata)]). XAI isteğe bağlıdır: kurulamazsa diğer sekmeler etkilenmez."""
    def shap():
        from .tabs.xai_shap import ShapTab
        return ShapTab(c.shap, models)

    def filters():
        from .tabs.xai_filters import FiltersTab
        return FiltersTab(c.filters, c.samples, samples)

    tabs, failed = [], []
    for title, build in (("SHAP Açıklamaları", shap), ("Katman Filtreleri", filters)):
        try:
            if not runtime.TORCH_OK:
                raise RuntimeError(runtime.TORCH_ERROR)
            tabs.append(build())
        except Exception as e:  # noqa: BLE001
            failed.append((title, str(e)))
    return tabs, failed


def build_lab_app(c) -> gr.Blocks:
    models, choices = ModelChoices.build(c.catalog, c.store), SampleChoices.build(c.samples)
    simulation = SimulationTab(c.simulation, c.samples, models, choices)
    batch = BatchTab(c.batch, models, choices)
    document = InputTab(c.documents, choices)
    preprocessing = PreprocessingTab(c.pipeline, c.features)
    localization = LocalizationTab(c.inspector, c.thresholds, models)
    tabs = [simulation, batch, document, preprocessing, localization, ResNetTab(c.inspector, models), MarkerTab(), ResultsTab(c.results)]
    xai, failed = _xai_tabs(c, models, choices)

    with gr.Blocks(title="AIC515 · AIForge-Doc Sahtecilik Lokalizasyonu") as demo:
        gr.Navbar(main_page_name="Laboratuvar")  # sayfalar: Laboratuvar (deney sekmeleri, kök) · Analiz (ürün sayfası, /analiz)
        gr.Markdown("# AIC515 Görüntü İşleme · AIForge-Doc — Belge Sahteciliği Tespiti ve Lokalizasyonu")
        gr.Markdown(status_line(c, models), elem_classes="status-md")
        state = LabState()
        for tab in tabs:
            tab.render(state)
        with gr.Tab("8 · Açıklanabilirlik (XAI)"):
            gr.Markdown(XAI_MD, elem_classes="small-md")
            with gr.Tabs():
                for tab in xai:
                    tab.render(state)
                for title, error in failed:
                    with gr.Tab(title):
                        gr.Markdown(f"⚠️ {title} kullanılamıyor: `{error}`")

        views = DocumentViews(document.info, document.view_original, preprocessing.before, document.view_mask, document.view_authentic,
                              preprocessing.steps_box, preprocessing.after)
        # Bağlama sırası olay kimliklerini (REST `fn_index`) belirler: katman filtreleri ilk sıradadır.
        for tab in [*reversed(xai[1:]), *tabs, *xai[:1]]:
            tab.wire(state, views)
        for js, name in ((TIP_JS, "js_fn"), (ZOOM_JS, "js_fn_1")):  # sol panel açıklamaları · görüntü yakınlaştırma
            demo.load(None, None, None, js=js, api_name=name)

    with demo.route("Analiz", "/analiz"):
        gr.Navbar(main_page_name="Laboratuvar")
        ProductPage(c.analyzer, c.reports, c.images).render()

    restrict_mcp_tools()  # MCP'de yalnız analyze_document yayımlanır; deney sekmelerinin olayları REST API olarak kalır
    demo.queue(default_concurrency_limit=2)
    return demo


def build_product_app(c) -> gr.Blocks:
    """Yalnız ürün sayfası: veri seti, deney sekmeleri ve XAI yüklenmez."""
    with gr.Blocks(title="Belge Sahteciliği Analizi · AIForge-Doc") as demo:
        ProductPage(c.analyzer, c.reports, c.images).render()
    restrict_mcp_tools()
    demo.queue(default_concurrency_limit=2)
    return demo
