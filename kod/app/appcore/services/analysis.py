"""services.analysis — ürün çekirdeği: tek bir belge görüntüsünü (GT ve veri seti olmadan) analiz eder.

Ürün sayfası ve MCP aracı aynı servisi çağırır. Karar, her modelin val kümesinde kalibre edilmiş görüntü eşiğine göre verdiği
oyların çoğunluğudur; uydurma bir "olasılık" üretilmez. Sonuç sözlüğünün anahtarları dışa açık JSON sözleşmesidir.
"""
from __future__ import annotations

import datetime
import time

import cv2
import numpy as np

from ..domain.decision import majority_vote
from ..domain.imaging import to_rgb
from ..domain.marker import RESIDUE_MIN_PX, count_on_box_edges, green_marker_mask
from ..domain.metrics import image_score
from ..domain.regions import draw_regions, find_regions, region_boxes
from ..domain.rendering import blend_heatmap
from ..errors import AnalyzeError

# Varsayılan topluluk: v2 harici testinde en iyi genelleyen kutu dedektörü + işaretçisiz eğitilmiş iki model
# (yeşil işaretçi kısayoluna dayanmayan ağırlıklar; bkz. reports/PHASE3_Sonuclar_ve_Kapanis.md).
PROFILES = {
    "standart": ("YOLO/aiforge-tiles-yolo11s-img1024-conserv-s42", "PHASE2/unet_bbox_mr_s42", "PHASE4/resnet18_ft_full_mr_s42"),
    "hizli": ("YOLO/aiforge-tiles-yolo11s-img1024-conserv-s42",),
}
MIN_SIDE = 64          # daha küçük görüntü belge değildir
MAX_SIDE = 4096        # U-Net protokolündeki üst sınır; daha büyük girdi önceden küçültülür
SCOPE = ("Modeller AIForge-Doc v1 üzerinde eğitildi: fiş ve form görüntülerinde üretken yapay zekâ (Gemini, Ideogram) ile "
         "tek alanı değiştirilmiş belgeler. Başka belge türlerinde, başka düzenleme araçlarında ve yeniden sıkıştırılmış "
         "(JPEG) ya da yeniden ölçeklenmiş görüntülerde doğruluk düşer. Sonuç bir ön inceleme çıktısıdır; tek başına delil değildir.")


def profile_key(profile) -> str:
    return (profile or "standart").strip().lower()


def prepare_document(img):
    """(RGB uint8, (orijinal genişlik, yükseklik), ölçek)"""
    if img is None or not isinstance(img, np.ndarray) or img.size == 0 or img.ndim not in (2, 3):
        raise AnalyzeError("Görüntü okunamadı. PNG ya da JPG biçiminde bir belge görüntüsü yükleyin.")
    if img.dtype != np.uint8:
        unit = img.dtype.kind == "f" and float(img.max()) <= 1.0
        img = np.clip(img.astype(np.float32) * (255.0 if unit else 1.0), 0, 255).astype(np.uint8)
    img = np.ascontiguousarray(to_rgb(img))
    if img.ndim != 3 or img.shape[2] != 3:
        raise AnalyzeError("Görüntü kanal sayısı desteklenmiyor. RGB, RGBA ya da gri seviye bir görüntü yükleyin.")
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise AnalyzeError(f"Görüntü çok küçük ({w}×{h} px). En kısa kenarı en az {MIN_SIDE} px olan bir tarama yükleyin.")
    scale = 1.0
    if max(h, w) > MAX_SIDE:
        scale = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return img, (w, h), scale


class DocumentAnalyzer:
    def __init__(self, engine, models, thresholds, policy, profiles=PROFILES):
        self._engine = engine
        self._models = models
        self._thresholds = thresholds
        self._policy = policy
        self.profiles = profiles

    def models(self, profile="standart") -> list[str]:
        """Profildeki modellerden ağırlık dosyası bulunanlar."""
        names = self.profiles.get(profile_key(profile))
        if names is None:
            raise AnalyzeError(f"Bilinmeyen profil: {profile!r}. Geçerli değerler: {', '.join(self.profiles)}.")
        return [n for n in names if self._models.is_available(n)]

    def analyze(self, img, profile="standart"):
        """(sonuç sözlüğü [JSON'a yazılabilir], görseller sözlüğü [numpy RGB]).

        sonuç: karar (SAHTE | GERÇEK | BELİRSİZ), guven (yüksek | orta | düşük), ozet, modeller[], bolgeler[], uyarilar[], ..."""
        t0 = time.time()
        img, original_size, scale = prepare_document(img)
        names = self.models(profile)
        if not names:
            raise AnalyzeError("Model ağırlıkları bulunamadı (models/ klasörü). Kurulum için kod/app/README_APP.md dosyasına bakın.")
        localizers = [n for n in names if not self._models.is_classifier(n)]
        out = self._engine.predict(localizers, [n for n in names if n not in localizers], [img], 112)[0]
        rows = [self._model_row(n, out[n]) for n in names]
        flagged = [r["anahtar"] for r in rows if r["karar"] == "SAHTE"]
        verdict = majority_vote(len(flagged), len(rows))

        # lokalizasyon: SAHTE diyen ilk lokalizasyon modeli (profil sırası: kutu dedektörü, sonra U-Net)
        flagged_maps = [n for n in flagged if n in localizers]
        locator = next(iter(flagged_maps or localizers), None)
        binm, regions = self._locate(locator, out[locator].probability) if flagged_maps else (None, [])
        warnings = self._warnings(img, original_size, scale, rows, verdict, regions)
        result = dict(karar=verdict.text, guven=verdict.confidence, ozet=self._summary(verdict, regions), sahte_oyu=verdict.flagged,
                      model_sayisi=verdict.total, profil=profile_key(profile), modeller=rows, bolgeler=regions,
                      lokalizasyon_modeli=self._models.label(locator) if flagged_maps else None, uyarilar=warnings, kapsam=SCOPE,
                      boyut=dict(genislik=int(img.shape[1]), yukseklik=int(img.shape[0]),
                                 orijinal_genislik=int(original_size[0]), orijinal_yukseklik=int(original_size[1])),
                      cihaz=self._engine.compute.label, sure_s=round(time.time() - t0, 2),
                      zaman=datetime.datetime.now().isoformat(timespec="seconds"))
        views = dict(girdi=img, bindirme=draw_regions(img, binm, regions) if regions else img.copy(),
                     isi=blend_heatmap(img, out[locator].probability) if locator else None)
        print(f"[analiz] {img.shape[1]}×{img.shape[0]} · {result['profil']} · {verdict.text} ({verdict.flagged}/{verdict.total}) · "
              f"{len(regions)} bölge · {result['sure_s']:.1f}s", flush=True)
        return result, views

    def _model_row(self, name, pred):
        d = self._policy.for_patches(name, pred.scores) if self._models.is_classifier(name) else self._policy.for_map(name, image_score(pred.probability))
        row = dict(ad=self._models.label(name), anahtar=name, tur=self._models.task(name), skor=round(float(d.score), 4), esik=round(float(d.threshold), 4),
                   karar=d.text, kalibre=bool(d.calibrated), sure_s=round(float(pred.seconds), 2))
        calibration = self._thresholds.calibration(name)
        if calibration:
            row["dogrulama"] = calibration  # val: 487 sahte + 487 authentic eş
        return row

    def _locate(self, name, prob):
        binm, regions = find_regions(prob, self._thresholds.pixel_threshold(name, "bbox"))
        if not regions:  # piksel eşiği görüntü eşiğinden yüksekse bölge çıkmayabilir → görüntü eşiğine in
            binm, regions = find_regions(prob, self._thresholds.image_threshold(name)[0])
        return binm, regions

    @staticmethod
    def _summary(v, regions) -> str:
        if v.text == "SAHTE":
            return f"{v.total} modelin {v.flagged} tanesi sahtecilik sinyali verdi" + (f"; {len(regions)} şüpheli bölge işaretlendi." if regions else ".")
        if v.text == "GERÇEK":
            return f"{v.total} modelin hiçbiri sahtecilik sinyali vermedi." if v.flagged == 0 else f"{v.total} modelin yalnız {v.flagged} tanesi sahtecilik sinyali verdi."
        return f"Modeller ikiye bölündü ({v.flagged}/{v.total} sahte). Karar verilemedi."

    @staticmethod
    def _warnings(img, original_size, scale, rows, verdict, regions) -> list[str]:
        out = [f"{r['ad']}: görüntü eşiği kalibre edilmemiş (0,5 kullanıldı)." for r in rows if not r["kalibre"]]
        if scale != 1.0:
            out.append(f"Görüntü {original_size[0]}×{original_size[1]} px; analiz için uzun kenar {MAX_SIDE} px olacak şekilde küçültüldü. "
                       "Bölge koordinatları küçültülmüş görüntüye göredir.")
        n_marker = count_on_box_edges(green_marker_mask(img), region_boxes(regions)) if regions else 0
        if n_marker >= RESIDUE_MIN_PX:
            out.append(f"İşaretli bölgelerin kenarında {n_marker} px yeşil çerçeve kalıntısı var. Bu, veri setindeki bazı sahte örneklerde görülen bir "
                       "artefakttır; karar içerikten çok bu izden etkilenmiş olabilir.")
        if verdict.text == "SAHTE" and not regions:
            out.append("Görüntü düzeyinde sahtecilik sinyali var ancak bölge lokalize edilemedi.")
        if verdict.text != "SAHTE" and verdict.flagged:
            who = ", ".join(r["ad"] for r in rows if r["karar"] == "SAHTE")
            out.append(f"Modeller hemfikir değil: {who} sahtecilik sinyali verdi. İşaretlenen bölgeyi elle inceleyin.")
        return out
