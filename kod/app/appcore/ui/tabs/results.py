"""ui.tabs.results — 7 · Sonuçlar ve model kartı."""
from __future__ import annotations

import gradio as gr

from .base import LabTab

NOTES_MD = (
    "### Notlar\n"
    "- Modeller **ham PNG, natif çözünürlük, ImageNet normalizasyonu** ile eğitildi; ön işleme ve bozulmalar test-zamanı müdahaleleridir.\n"
    "- Tam görüntü çıkarımı 512 px pencere / 448 px adım / örtüşme ortalaması; uzun kenar > 4096 px ise 4096'ya küçültülür.\n"
    "- Metrikler boru hattıyla aynı tanımla hesaplanır: 8-bit nicemlenmiş olasılık, 256 kutulu histogram, tüm pikseller (alt-örnekleme yok).\n"
    "- Görüntü-düzeyi skor = olasılık haritasının en yüksek %1 piksel ortalaması; eşik val'de Youden-J ile seçildi.\n"
    "- Veri seti: AIForge-Doc v1 (Scam.AI, CC BY-NC-SA 4.0, kapılı); harici test: AIForge-Doc v2 (GPT-Image-2, aynı lisans), yalnız sonuç tabloları.")


class ResultsTab(LabTab):
    title = "7 · Sonuçlar ve model kartı"

    def __init__(self, results):
        self._results = results

    def build(self, state):
        gr.Markdown(self._results.markdown())
        gr.Markdown(NOTES_MD)
