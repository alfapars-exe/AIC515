"""appcore.product — ürün sayfası: görüntü yükle → karar kartı, işaretli bölgeler, rapor. MCP aracı kaydı.

`build_product_page()` bir gr.Blocks / demo.route bağlamı içinde çağrılır. Araştırma uygulamasında `/analiz` sayfası,
`app_product.py` girişinde ana sayfadır. Aynı çağrı `analyze_document` işlevini API ve MCP aracı olarak kaydeder."""
from __future__ import annotations
from ._common import *  # noqa: F401,F403 — ortak içe aktarmalar
from .analyze import (  # noqa: F401
    ANALYZE_SCOPE, AnalyzeError, analyze_document, analyze_image, analyze_models, write_analysis_files
)

# ================================================================== ÜRÜN SAYFASI
MCP_TOOLS = ("/analyze_document",)   # MCP sunucusunda görünecek uç noktalar (diğer olaylar araç olarak yayımlanmaz)
PROFILE_LABELS = {"Standart · 3 model (önerilen)": "standart", "Hızlı · yalnız kutu dedektörü": "hizli"}
REGION_COLS = ["No", "x0", "y0", "x1", "y1", "Skor", "Alan %"]
MODEL_COLS = ["Model", "Tür", "Skor", "Eşik", "Karar", "Val TPR", "Val FPR", "Süre s"]

_SVG = lambda d, s=22: (f'<svg aria-hidden="true" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
                        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{d}</svg>')
ICON = {
    "SAHTE": _SVG('<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4"/><path d="M12 17h.01"/>'),
    "GERÇEK": _SVG('<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>'),
    "BELİRSİZ": _SVG('<circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3"/><path d="M12 17h.01"/>'),
    "empty": _SVG('<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><circle cx="11.5" cy="14.5" r="2.5"/><path d="m13.3 16.3 2.2 2.2"/>'),
    "logo": _SVG('<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="m9 15 2 2 4-4"/>'),
    "warn": _SVG('<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4"/><path d="M12 17h.01"/>', 18),
    "flask": _SVG('<path d="M9 3h6"/><path d="M10 3v6.5L4.6 18a2 2 0 0 0 1.7 3h11.4a2 2 0 0 0 1.7-3L14 9.5V3"/><path d="M7.5 14h9"/>', 16),
}
_CLS = {"SAHTE": "is-forged", "GERÇEK": "is-genuine", "BELİRSİZ": "is-unsure"}
_TITLE = {"SAHTE": "Sahtecilik bulgusu var", "GERÇEK": "Sahtecilik bulgusu yok", "BELİRSİZ": "Belirsiz"}


def _esc(s) -> str:
    import html
    return html.escape(str(s))


def header_html(lab_href: str | None = None) -> str:
    link = (f'<a class="aic-link" href="{_esc(lab_href)}">{ICON["flask"]}Laboratuvar (deney sekmeleri)</a>' if lab_href else "")
    return (f'<header class="aic-head"><div class="aic-brand"><div class="aic-logo">{ICON["logo"]}</div><div>'
            '<h1>Belge Sahteciliği Analizi</h1>'
            '<p>Fiş, fatura ya da form görüntüsünü yükleyin; üretken yapay zekâ ile değiştirilmiş alanlar aranır ve işaretlenir.</p>'
            f'</div></div>{link}</header>')


def empty_html() -> str:
    return (f'<section class="aic-verdict is-empty" role="status"><div class="aic-ico">{ICON["empty"]}</div><div>'
            '<p class="aic-title">Henüz analiz yapılmadı</p>'
            '<p class="aic-sum">Soldan bir belge görüntüsü yükleyip <b>Analiz et</b> düğmesine basın.</p>'
            '<ol class="aic-steps"><li>Görüntü tam çözünürlükte üç modelden geçirilir.</li>'
            '<li>Her model, doğrulama kümesinde kalibre edilmiş kendi eşiğiyle karar verir.</li>'
            '<li>Karar çoğunluk oyudur; şüpheli bölgeler görüntü üzerinde numaralanır.</li></ol></div></section>')


def verdict_html(r: dict) -> str:
    v = r["karar"]
    chips = [f"Güven: {r['guven']}", f"Sahte oyu: {r['sahte_oyu']}/{r['model_sayisi']}", f"Bölge: {len(r['bolgeler'])}",
             f"{r['boyut']['genislik']}×{r['boyut']['yukseklik']} px", f"{r['sure_s']:.1f} s · {r['cihaz']}"]
    return (f'<section class="aic-verdict {_CLS[v]}" role="status" aria-live="polite"><div class="aic-ico">{ICON[v]}</div><div>'
            f'<p class="aic-kicker">Karar · {_esc(v)}</p><p class="aic-title">{_TITLE[v]}</p><p class="aic-sum">{_esc(r["ozet"])}</p>'
            f'<div class="aic-chips">{"".join(f"<span class=aic-chip>{_esc(c)}</span>" for c in chips)}</div></div></section>')


def notes_html(r: dict) -> str:
    items = "".join(f"<li>{ICON['warn']}<span>{_esc(u)}</span></li>" for u in r["uyarilar"])
    return (f'<ul class="aic-notes">{items}</ul>' if items else "") + f'<p class="aic-scope"><b>Kapsam.</b> {_esc(r["kapsam"])}</p>'


def _tables(r: dict):
    reg = pd.DataFrame([[b["no"], b["x0"], b["y0"], b["x1"], b["y1"], b["skor"], b["alan_yuzde"]] for b in r["bolgeler"]], columns=REGION_COLS)
    mod = pd.DataFrame([[m["ad"], m["tur"], m["skor"], m["esik"], m["karar"], m.get("dogrulama", {}).get("tpr"), m.get("dogrulama", {}).get("fpr"),
                         m["sure_s"]] for m in r["modeller"]], columns=MODEL_COLS)
    return reg, mod


def run_analysis(img, profile_label, progress=gr.Progress()):
    """Ürün sayfası olayı: görüntü → karar kartı, kaydırıcı, ısı haritası, tablolar, notlar, rapor dosyaları."""
    if img is None:
        raise gr.Error("Önce bir belge görüntüsü yükleyin (PNG ya da JPG).")
    progress(0.15, desc="Modeller çalışıyor…")
    try:
        r, v = analyze_image(img, PROFILE_LABELS.get(profile_label, "standart"))
    except AnalyzeError as e:
        raise gr.Error(str(e))
    progress(0.9, desc="Rapor hazırlanıyor…")
    reg, mod = _tables(r)
    return verdict_html(r), (v["girdi"], v["bindirme"]), v["isi"], reg, mod, notes_html(r), write_analysis_files(r, v)


def build_product_page(lab_href: str | None = None):
    """Ürün sayfası bileşenleri + `analyze_document` API/MCP kaydı. Bir Blocks ya da route bağlamında çağrılır."""
    gr.HTML(header_html(lab_href))
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, min_width=320):
            p_img = gr.Image(label="Belge görüntüsü (PNG ya da JPG)", type="numpy", image_mode="RGB", sources=["upload", "clipboard"], height=420)
            p_profile = gr.Radio(list(PROFILE_LABELS), value=list(PROFILE_LABELS)[0], label="Analiz profili",
                                 info="Standart: kutu dedektörü, U-Net ve ResNet-18 birlikte oy verir. Hızlı: tek model, daha kısa süre.")
            p_run = gr.Button("Analiz et", variant="primary", size="lg")
            gr.Markdown("Kayıpsız PNG önerilir; JPEG sıkıştırması ve yeniden ölçekleme sahtecilik izlerini zayıflatır. "
                        f"Yüklü model: {len(analyze_models('standart'))}/3.", elem_classes="small-md")
        with gr.Column(scale=7, min_width=320):
            p_verdict = gr.HTML(empty_html())
            with gr.Tabs():
                with gr.Tab("İşaretli bölgeler"):
                    p_slider = gr.ImageSlider(label="Orijinal ↔ işaretli (kaydırın)", type="numpy", height=520, interactive=False)
                with gr.Tab("Isı haritası"):
                    p_heat = gr.Image(label="Lokalizasyon olasılığı: mavi (düşük) → kırmızı (yüksek)", height=520, interactive=False)
            p_notes = gr.HTML()
            with gr.Accordion("Bölge koordinatları", open=False):
                p_reg = gr.Dataframe(headers=REGION_COLS, interactive=False, wrap=True)
            with gr.Accordion("Model dökümü", open=False):
                p_mod = gr.Dataframe(headers=MODEL_COLS, interactive=False, wrap=True)
            p_files = gr.File(label="Rapor dosyaları (MD · JSON · PNG)", file_count="multiple", interactive=False)
    p_run.click(run_analysis, [p_img, p_profile], [p_verdict, p_slider, p_heat, p_reg, p_mod, p_notes, p_files],
                api_name="analiz_ui", api_visibility="undocumented")
    gr.api(analyze_document, api_name="analyze_document")


def restrict_mcp_tools(endpoints=MCP_TOOLS):
    """MCP sunucusunda yalnız `endpoints` uç noktaları araç olarak yayımlanır (REST API adları ve belgeleri değişmez).
    Gradio her herkese açık olayı araç yapar; araştırma sekmelerinin onlarca olayı bir MCP istemcisi için gürültüdür."""
    try:
        from gradio import mcp as _gmcp
        base = _gmcp.GradioMCPServer.get_tool_to_endpoint
        if getattr(base, "_aic_filtered", False):
            return True

        def get_tool_to_endpoint(self):
            return {t: e for t, e in base(self).items() if e in endpoints}

        get_tool_to_endpoint._aic_filtered = True
        _gmcp.GradioMCPServer.get_tool_to_endpoint = get_tool_to_endpoint
        return True
    except Exception as e:  # gradio[mcp] kurulu değilse uygulama MCP'siz açılır
        print(f"[ai515] MCP araç süzgeci uygulanamadı: {e}", flush=True)
        return False


def mcp_available() -> bool:
    import importlib.util
    return importlib.util.find_spec("mcp") is not None
