"""services.insights — simülasyon sonucunun yorum maddeleri."""
from __future__ import annotations

import math

import pandas as pd

from ..domain.degradations import get_degradation
from ..domain.marker import RESIDUE_MIN_PX
from ..domain.scenarios import get_scenario

BBOX_MODEL = "bbox-GT (s"        # Faz 2 bbox modeli, görünen adından tanınır
BBOX_MODEL_S42 = "bbox-GT (s42)"


def insights(table, scenario, degradation, ring_px, gt_note, has_authentic, comparable) -> list[str]:
    def get(name_part, col):
        return next((r[col] for _, r in table.iterrows() if name_part in r["Model"] and pd.notna(r.get(col))), None)

    out = ["#### Yorum"]
    scenario = get_scenario(scenario)
    rb = get(BBOX_MODEL, "Dikdörtgensellik")
    if rb is not None and not math.isnan(rb):
        out.append(f"- **Kutu davranışı:** bbox-GT modelinin tahmini dikdörtgensellik {rb:.2f} — " +
                   ("kutunun tamamını işaretliyor (kutu maskesiyle eğitimin beklenen sonucu)." if rb > 0.7 else "tahmin glif düzeyinde parçalı."))
    f1b, f1p = get(BBOX_MODEL, "F1 bbox-GT"), get(BBOX_MODEL, "F1 piksel-GT")
    if f1b is not None and f1p is not None:
        out.append(f"- **H1 (GT seçimi):** aynı tahmin bbox-GT ile F1 {f1b:.3f}, piksel-değişim GT ile F1 {f1p:.3f} → fark {f1b - f1p:+.3f}. "
                   "Kutu maskesi, değişmeyen kutu piksellerini de doğru sayar; raporlanan skor GT tanımına bağlıdır.")
    if gt_note:
        out.append(f"- **GT analizi:** {gt_note}.")
    if ring_px >= RESIDUE_MIN_PX:
        out.append(f"- **Yeşil işaretçi:** kutu kenarında {ring_px} px kalıntı var. 'Sahte, yeşil işaretçi onarılmış' senaryosuyla tekrar çalıştırıp skorun ne kadar düştüğüne bakın (Faz 3, 3 tohum ortalaması, rapor Tablo 27: AP 0,988 → 0,766).")
    if scenario.is_shortcut_test:
        cov = get(BBOX_MODEL, "Kutu kapsama")
        if cov is not None:
            out.append(f"- **Kısayol testi:** içerik değişmediği hâlde bbox-GT modeli kutunun %{100 * cov:.0f}'ini işaretledi" +
                       (" → model içeriği değil işaretçiyi kullanıyor." if cov > 0.3 else " → bu örnekte işaretçi tek başına yeterli olmadı."))
    if scenario.is_negative_control:
        out.append("- **Negatif kontrol:** girdi orijinal belgedir; 'GERÇEK' kararı ve düşük pozitif piksel oranı beklenir.")
    if not get_degradation(degradation).identity:
        out.append(f"- **Bozulma ({degradation}):** PHASE 2'de ΔAUPRC (bbox modeli) JPEG Q75 −0,154, 0,75× −0,112, blur σ=1 −0,190; 'Yok' ile karşılaştırın.")
    if comparable:
        rf, uf = get(BBOX_MODEL_S42, "Ref F1@0.5 (boru hattı)"), get(BBOX_MODEL_S42, "Uyg. F1@0.5")
        if rf is not None and uf is not None:
            out.append(f"- **Yeniden üretim:** boru hattının kayıtlı F1 (τ = 0,5) = {rf:.3f}, uygulamanın hesapladığı = {uf:.3f} (fark {uf - rf:+.3f}).")
    if not has_authentic:
        out.append("- Authentic eş olmadığı için piksel-değişim GT'si ve işaretçi senaryoları bu örnekte kullanılamaz.")
    return out
