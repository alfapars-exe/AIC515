"""
app_product.py — Belge Sahteciliği Analizi · yalnız ürün sayfası (TR)

Araştırma uygulamasının (app.py) `/analiz` sayfasıyla aynı ekran ve aynı çekirdek (appcore/analyze.py), ancak deney
sekmeleri, veri seti dizini ve XAI yüklenmez: yalnız üç model ağırlığı gerekir (models/ altında).

  Arayüz : görüntü yükle → karar (SAHTE / GERÇEK / BELİRSİZ), işaretli bölgeler, model dökümü, rapor dosyaları.
  MCP    : http://<host>:<port>/gradio_api/mcp/ — araç: analyze_document(image, profile)   (pip install "gradio[mcp]")
  API    : gradio_client → client.predict(image=..., profile="standart", api_name="/analyze_document")

Çalıştırma (proje kökü):   python kod/app/app_product.py      → http://127.0.0.1:7862
Ortam değişkenleri: APP_PORT (7862), APP_HOST (127.0.0.1), APP_NO_BROWSER=1, AI515_DATA_ROOT (models/ kökü).
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # appcore/

from appcore._common import gr  # noqa: E402 — `spaces` torch'tan önce içe aktarılır
from appcore.config import IN_SPACE  # noqa: E402
from appcore.design import BASE_CSS, THEME  # noqa: E402
from appcore.product import build_product_page, mcp_available, restrict_mcp_tools  # noqa: E402

CSS = BASE_CSS + "\n.small-md p {font-size: 0.9em; color: var(--aic-muted)}\n"

with gr.Blocks(title="Belge Sahteciliği Analizi · AIForge-Doc") as demo:
    build_product_page()

restrict_mcp_tools()
demo.queue(default_concurrency_limit=2)

if __name__ == "__main__":
    port = int(os.environ.get("APP_PORT", "7862"))
    host = os.environ.get("APP_HOST", "0.0.0.0" if IN_SPACE else "127.0.0.1")
    demo.launch(server_name=host, server_port=port, inbrowser=(os.environ.get("APP_NO_BROWSER") is None and not IN_SPACE),
                css=CSS, theme=THEME, show_error=True, mcp_server=mcp_available())
