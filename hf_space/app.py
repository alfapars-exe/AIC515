"""
app.py — AIC515 Görüntü İşleme · AIForge-Doc Sahtecilik Lokalizasyonu — Simülasyon + Aşamalı İşlem Hattı (TR)

Sekmeler
  0 · Simülasyon   : veri setinden bir örnek seç (filtre / rastgele / kimlik) → girdi senaryosu (sahte, authentic,
                     işaretçi aktarımı/onarımı) → bozulma → ResNet-18 + U-Net'ler → adım adım çıktı, metrikler
                     (bbox ve piksel-değişim GT'si), görüntü-düzeyi karar, yakın plan paneli, indirilebilir rapor.
  1 · Toplu test   : N örnek üzerinde aynı hat; model başına toplu metrikler, tespit doğruluğu, boru hattının
                     kayıtlı sonuçlarıyla yeniden-üretim karşılaştırması, CSV/JSON.
  2–7              : girdi yükleme, 61 ön işleme işlemi (aşamalı pipeline), U-Net, ResNet-18, yeşil işaretçi, sonuçlar.
  8 · Açıklanabilirlik (XAI) : iki bağımsız alt sekme —
      SHAP Açıklamaları : tahmin → SHAP (Partition / Gradient; authentic / blur / inpaint referansı) → model karşılaştırması;
                     appcore/xai/shap (docs/XAI.md).
      Katman Filtreleri : SHAP'tan bağımsız — ilk conv katmanlarının checkpoint'teki gerçek kernel'leri, görüntüye
                     uygulanmış aktivasyon haritaları (conv / BN / aktivasyon), orijinalle karşılaştırma; appcore/xai/filters
                     (docs/XAI_FILTERS.md).

Sayfalar
  /         : Laboratuvar — yukarıdaki deney sekmeleri.
  /analiz   : ürün sayfası — görüntü yükle → karar, işaretli bölgeler, rapor (ui/product_page.py, services/analysis.py).
  MCP       : /gradio_api/mcp/ — araç: analyze_document (gradio[mcp] kuruluysa).

Çalıştırma
  Yerel (proje kökü):   python app/app.py                        → http://127.0.0.1:7860
  Hugging Face Space :  ZeroGPU (@spaces.GPU); veri/modeller özel bucket'tan AI515_DATA_ROOT (/data) altına bağlanır.

Bu dosya kompozisyon köküdür: ayarlar → kapsayıcı → model ön yükleme → arayüz. Katmanlar: appcore/__init__.py, README_APP.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # appcore/

from appcore.container import build_container  # noqa: E402 — appcore, `spaces`i torch'tan önce içe aktarır
from appcore.ui.lab_app import build_lab_app  # noqa: E402
from appcore.ui.launch import launch  # noqa: E402
from appcore.ui.theme import CSS  # noqa: E402

container = build_container()
container.store.preload()  # ZeroGPU: modeller içe aktarma sırasında yerleştirilir
demo = build_lab_app(container)

if __name__ == "__main__":
    launch(demo, CSS, 7860, container.settings.in_space)
