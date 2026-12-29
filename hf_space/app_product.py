"""
app_product.py — Belge Sahteciliği Analizi · yalnız ürün sayfası (TR)

Araştırma uygulamasının (app.py) `/analiz` sayfasıyla aynı ekran ve aynı çekirdek (services/analysis.py), ancak deney
sekmeleri, veri seti dizini ve XAI yüklenmez: yalnız üç model ağırlığı gerekir (models/ altında).

  Arayüz : görüntü yükle → karar (SAHTE / GERÇEK / BELİRSİZ), işaretli bölgeler, model dökümü, rapor dosyaları.
  MCP    : http://<host>:<port>/gradio_api/mcp/ — araç: analyze_document(image, profile)   (pip install "gradio[mcp]")
  API    : gradio_client → client.predict(image=..., profile="standart", api_name="/analyze_document")

Çalıştırma (proje kökü):   python kod/app/app_product.py      → http://127.0.0.1:7862
Ortam değişkenleri: APP_PORT (7862), APP_HOST (127.0.0.1), APP_NO_BROWSER=1, AI515_DATA_ROOT (models/ kökü).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # appcore/

from appcore.container import build_container  # noqa: E402 — appcore, `spaces`i torch'tan önce içe aktarır
from appcore.ui.design import BASE_CSS  # noqa: E402
from appcore.ui.lab_app import build_product_app  # noqa: E402
from appcore.ui.launch import launch  # noqa: E402

CSS = BASE_CSS + "\n.small-md p {font-size: 0.9em; color: var(--aic-muted)}\n"

container = build_container()
demo = build_product_app(container)

if __name__ == "__main__":
    launch(demo, CSS, 7862, container.settings.in_space)
