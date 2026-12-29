"""xai.filters.stages — aşama, normalizasyon ve bölge seçenekleri (arayüz etiketleri)."""
from __future__ import annotations

from collections import OrderedDict

STAGES = OrderedDict([("conv", "Conv çıktısı (ham, BN öncesi)"),
                      ("norm", "Normalizasyon (BatchNorm) sonrası"),
                      ("act", "Aktivasyon sonrası (sonraki katmana giden)")])
NORMS = ["Harita başına min-max", "Harita başına %1–%99 kırpma", "Katman genelinde simetrik (0 = gri)",
         "Katman genelinde min-max (ölçek korunur)"]
MODE_FULL = "Tam görüntü · natif çözünürlük, döşemeli (önerilen)"
MODE_CROP = "Natif çözünürlük kırpma (sahte bölge / merkez)"
MODE_SCALED = "Tam görüntü (uzun kenar ≤ N, küçültme)"
REGION_MODES = [MODE_FULL, MODE_CROP, MODE_SCALED]
DEVICES = ["otomatik", "GPU (cuda)", "CPU"]
MAX_REGION = 1536
PER_PAGE = 16
