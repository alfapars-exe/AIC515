"""appcore — AIForge-Doc uygulaması.

Bağımlılık yönü:  ui → services → domain ← infrastructure / modeling / xai
  domain/          saf iş kuralları (ölçütler, GT türetimi, senaryolar, bozulmalar, ön işleme kaydı, portlar)
  modeling/        model aileleri (U-Net, DeepLabV3+, YOLO, ResNet), katalog ve depo
  infrastructure/  veri seti, eşikler, referans tablo, taslaklar, rapor dosyaları, GPU görevleri
  services/        kullanım senaryoları (simülasyon, toplu test, belge analizi, ön işleme hattı)
  xai/             SHAP açıklamaları ve katman filtreleri
  ui/              Gradio arayüzü, ürün sayfası, MCP
  container.py     nesnelerin kurulduğu tek yer (kompozisyon kökü app.py bunu çağırır)
"""
import os as _os

_os.environ.setdefault("USERNAME", "user")  # torch inductor getpass sorunu (ENV_SETUP.md)

try:  # ZeroGPU: `spaces` torch/CUDA'dan önce içe aktarılmalıdır; bu paket her torch içe aktarımından önce yüklenir
    import spaces
except Exception:  # noqa: BLE001 — yerelde paket yoktur
    spaces = None
