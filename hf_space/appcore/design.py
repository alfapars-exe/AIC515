"""appcore.design — tasarım sistemi: Gradio teması (THEME) ve ortak CSS belirteçleri (BASE_CSS).

Kaynak: docs/design-system/aiforge-doc/MASTER.md (ui-ux-pro-max ile üretildi, Gradio'ya uyarlandı). Renkler anlamsal
belirteçlerdir (--aic-*); bileşenlerde ham renk kodu kullanılmaz. Açık ve koyu kip birlikte tanımlıdır; karar durumları
renge ek olarak simge ve metinle de ayrışır. Bu modül yalnız gradio'ya bağlıdır (ürün sayfası veri seti olmadan açılır)."""
from __future__ import annotations
import gradio as gr


class _WebFont(gr.themes.GoogleFont):
    """GoogleFont; launch() özel temayı yerleşik temalarla karşılaştırırken Font.__eq__ bir str ile karşılaşınca
    AttributeError veriyor (Gradio 6.31) → karşılaştırma tür denetimli yapılır."""

    def __eq__(self, other):
        return isinstance(other, gr.themes.Font) and super().__eq__(other)

    __hash__ = None


_FONT = [_WebFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"]
_MONO = [_WebFont("JetBrains Mono"), "ui-monospace", "Consolas", "monospace"]

THEME = gr.themes.Base(primary_hue=gr.themes.colors.indigo, secondary_hue=gr.themes.colors.violet, neutral_hue=gr.themes.colors.slate,
                       radius_size=gr.themes.sizes.radius_md, spacing_size=gr.themes.sizes.spacing_md, text_size=gr.themes.sizes.text_md,
                       font=_FONT, font_mono=_MONO).set(
    body_background_fill="#F8FAFC", body_background_fill_dark="#0F172A",
    background_fill_primary="#FFFFFF", background_fill_primary_dark="#192134",
    background_fill_secondary="#F1F5F9", background_fill_secondary_dark="#131C31",
    block_background_fill="#FFFFFF", block_background_fill_dark="#192134",
    block_border_width="1px", block_border_color="#E2E8F0", block_border_color_dark="#2B3650",
    block_shadow="0 1px 2px rgba(15,23,42,.05)", block_shadow_dark="none",
    block_label_text_weight="600", block_title_text_weight="600",
    border_color_primary="#E2E8F0", border_color_primary_dark="#2B3650",
    body_text_color="#0F172A", body_text_color_dark="#F1F5F9",
    body_text_color_subdued="#475569", body_text_color_subdued_dark="#A8B5C8",
    button_primary_background_fill="#4338CA", button_primary_background_fill_hover="#3730A3",
    button_primary_background_fill_dark="#6366F1", button_primary_background_fill_hover_dark="#818CF8",
    button_primary_text_color="#FFFFFF", button_primary_text_color_dark="#0B1020",
    button_large_text_weight="600", button_small_text_weight="600",
    input_background_fill="#FFFFFF", input_background_fill_dark="#131C31",
    input_border_color_focus="#4338CA", input_border_color_focus_dark="#818CF8",
    link_text_color="#4338CA", link_text_color_dark="#A5B4FC",
    table_even_background_fill="#FFFFFF", table_odd_background_fill="#F8FAFC",
    table_even_background_fill_dark="#192134", table_odd_background_fill_dark="#162036",
)

BASE_CSS = """
:root {
  --aic-primary:#4338CA; --aic-on-primary:#FFFFFF; --aic-surface:#FFFFFF; --aic-surface-2:#F1F5F9; --aic-border:#E2E8F0;
  --aic-text:#0F172A; --aic-muted:#475569;
  --aic-danger:#B91C1C; --aic-danger-bg:#FEF2F2; --aic-danger-bd:#FCA5A5;
  --aic-ok:#166534; --aic-ok-bg:#F0FDF4; --aic-ok-bd:#86EFAC;
  --aic-warn:#92400E; --aic-warn-bg:#FFFBEB; --aic-warn-bd:#FCD34D;
  --aic-radius:10px; --aic-ease:cubic-bezier(.2,.8,.2,1);
}
.dark {
  --aic-primary:#818CF8; --aic-on-primary:#0B1020; --aic-surface:#192134; --aic-surface-2:#131C31; --aic-border:#2B3650;
  --aic-text:#F1F5F9; --aic-muted:#A8B5C8;
  --aic-danger:#FCA5A5; --aic-danger-bg:#3B1217; --aic-danger-bd:#7F1D1D;
  --aic-ok:#86EFAC; --aic-ok-bg:#0F2A1B; --aic-ok-bd:#166534;
  --aic-warn:#FCD34D; --aic-warn-bg:#33240A; --aic-warn-bd:#92400E;
}
footer {display:none !important}
.gradio-container :focus-visible {outline:3px solid var(--aic-primary) !important; outline-offset:2px; border-radius:4px}
.gradio-container button {cursor:pointer; transition:background-color .16s var(--aic-ease), border-color .16s var(--aic-ease), box-shadow .16s var(--aic-ease)}
.gradio-container button:disabled {cursor:not-allowed; opacity:.5}
.gradio-container button.primary {min-height:44px}
.gradio-container table {font-variant-numeric:tabular-nums}
/* sekme çubuğu sıkı tutulur: dokuz deney sekmesi 1600 px'te taşma menüsüne düşmeden sığmalı (kod/tests/ui_test.py) */
.gradio-container .tab-container button, .gradio-container [role="tab"] {font-weight:500; font-size:13px; padding:0 10px}  /* .tab-container: Gradio'nun taşma ölçümü yaptığı gizli satır dahil */
.gradio-container [role="tab"][aria-selected="true"] {color:var(--aic-primary)}

/* ---- sayfa başlığı */
.aic-head {display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px 24px; padding:4px 2px 2px}
.aic-head h1 {font-size:1.5rem; line-height:1.25; font-weight:700; letter-spacing:-.01em; margin:0; color:var(--aic-text); text-wrap:balance}
.aic-head p {margin:4px 0 0; color:var(--aic-muted); font-size:.95rem; line-height:1.5; max-width:70ch}
.aic-brand {display:flex; align-items:center; gap:12px; min-width:0}
.aic-logo {flex:none; width:40px; height:40px; border-radius:10px; background:var(--aic-primary); color:var(--aic-on-primary); display:grid; place-items:center}
.aic-link {display:inline-flex; align-items:center; gap:6px; min-height:40px; padding:0 14px; border:1px solid var(--aic-border); border-radius:8px;
  color:var(--aic-text) !important; background:var(--aic-surface); text-decoration:none !important; font-weight:600; font-size:.9rem; white-space:nowrap}
.aic-link:hover {border-color:var(--aic-primary); color:var(--aic-primary) !important}

/* ---- karar kartı */
.aic-verdict {display:flex; gap:16px; align-items:flex-start; padding:18px 20px; border-radius:var(--aic-radius); border:1px solid var(--aic-border);
  border-left-width:6px; background:var(--aic-surface); color:var(--aic-text); animation:aic-in .22s var(--aic-ease)}
.aic-verdict .aic-ico {flex:none; width:44px; height:44px; border-radius:50%; display:grid; place-items:center}
.aic-verdict .aic-kicker {font-size:.78rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase; color:var(--aic-muted); margin:0}
.aic-verdict .aic-title {font-size:1.75rem; line-height:1.15; font-weight:700; margin:2px 0 6px; letter-spacing:-.01em}
.aic-verdict .aic-sum {margin:0; font-size:1rem; line-height:1.5; overflow-wrap:anywhere}
.aic-chips {display:flex; flex-wrap:wrap; gap:8px; margin-top:12px}
.aic-chip {display:inline-flex; align-items:center; gap:6px; padding:4px 10px; border-radius:999px; font-size:.82rem; font-weight:600;
  background:var(--aic-surface-2); color:var(--aic-text); border:1px solid var(--aic-border); font-variant-numeric:tabular-nums}
.aic-verdict.is-forged {border-color:var(--aic-danger-bd); background:var(--aic-danger-bg)} .aic-verdict.is-forged .aic-title {color:var(--aic-danger)}
.aic-verdict.is-forged .aic-ico {background:var(--aic-danger); color:var(--aic-danger-bg)}
.aic-verdict.is-genuine {border-color:var(--aic-ok-bd); background:var(--aic-ok-bg)} .aic-verdict.is-genuine .aic-title {color:var(--aic-ok)}
.aic-verdict.is-genuine .aic-ico {background:var(--aic-ok); color:var(--aic-ok-bg)}
.aic-verdict.is-unsure {border-color:var(--aic-warn-bd); background:var(--aic-warn-bg)} .aic-verdict.is-unsure .aic-title {color:var(--aic-warn)}
.aic-verdict.is-unsure .aic-ico {background:var(--aic-warn); color:var(--aic-warn-bg)}
.aic-verdict.is-empty {border-left-width:1px; border-style:dashed; animation:none} .aic-verdict.is-empty .aic-title {font-size:1.1rem; margin:0 0 4px}
.aic-verdict.is-empty .aic-ico {background:var(--aic-surface-2); color:var(--aic-muted)}
.aic-notes {margin:0; padding:0; list-style:none; display:grid; gap:8px}
.aic-notes li {display:flex; gap:10px; padding:10px 12px; border-radius:8px; border:1px solid var(--aic-warn-bd); background:var(--aic-warn-bg); color:var(--aic-text);
  font-size:.92rem; line-height:1.5}
.aic-notes li svg {flex:none; color:var(--aic-warn); margin-top:2px}
.aic-scope {margin:10px 0 0; color:var(--aic-muted); font-size:.88rem; line-height:1.55; max-width:80ch}
.aic-steps {margin:8px 0 0; padding-left:18px; color:var(--aic-muted); font-size:.92rem; line-height:1.6}
@keyframes aic-in {from {opacity:0; transform:translateY(6px)} to {opacity:1; transform:none}}
@media (prefers-reduced-motion: reduce) {.aic-verdict {animation:none} .gradio-container button {transition:none}}
@media (max-width: 640px) {.aic-verdict {padding:14px} .aic-verdict .aic-title {font-size:1.4rem} .aic-head h1 {font-size:1.25rem}}
"""
