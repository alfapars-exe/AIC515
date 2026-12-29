# `kod/app/` — Simülasyon + Aşamalı Görüntü İşleme + Derin Öğrenme Arayüzü (Gradio)

AIC515 Görüntü İşleme dönem projesi (AIForge-Doc v1 sahtecilik lokalizasyonu) için etkileşimli ön yüz.
Veri setinden bir örnek seçip **simülasyon** olarak adım adım test etmeye, N örnekte **toplu test** koşturmaya,
dersin 1–14. hafta konularını aşamalı uygulamaya, projenin ResNet-18 / U-Net / DeepLabV3+ / YOLO11 modellerini
karşılaştırmaya ve kararlarını **açıklamaya (XAI)** yarar.

- **Canlı:** https://huggingface.co/spaces/infinayazilim/ai515 (ZeroGPU; veri seti ve modeller özel Storage Bucket'tan)
- **Kod:** `kod/app/` — tek doğruluk kaynağı. Space paketi (`hf_space/`) elle düzenlenmez; `kod/tools/build_space.py` ile buradan türetilir.

## Kod mimarisi

`app.py` ve `app_product.py` yalnız kompozisyon köküdür: ayarları okur, `appcore/container.py` ile nesneleri kurar, arayüzü
oluşturur. Bağımlılıklar tek yönlüdür ve `kod/tests/unit/test_architecture.py` ile denetlenir:

```
ui → services → domain ← infrastructure / modeling / xai
```

| Katman | Klasör / modül | Görev |
|---|---|---|
| Kök | `settings.py` · `container.py` · `runtime.py` · `errors.py` | yollar ve ortam bayrakları · nesnelerin kurulduğu tek yer (tembel) · torch/ZeroGPU algılama ve `gpu()` · hata ailesi (`AppError`) |
| Alan | `domain/` | gradio, torch ve dosya erişimi içermez: görüntü ve frekans yardımcıları, GT türetimi, yeşil işaretçi, ölçütler, karar kuralları, senaryolar, bozulmalar, `preprocessing/` (61 işlem, kategori başına modül), `ports.py` (servislerin beklediği arayüzler) |
| Modeller | `modeling/` | model aileleri (`segmentation.py`: U-Net, DeepLabV3+; `yolo.py`; `resnet.py`), `ModelCatalog` (keşif, adlandırma), `ModelStore` (yükleme, önbellek) |
| Altyapı | `infrastructure/` | veri seti deposu, eşik dosyaları, referans tablo, taslaklar, rapor dosyaları, görüntü kaynağı, GPU görevleri (`gpu.py`) |
| Servisler | `services/` | simülasyon, toplu test, belge analizi, değerlendirme, model inceleme, sonuçlar; gradio ve torch bilmez, sahte bağımlılıklarla test edilir |
| XAI | `xai/shap/`, `xai/filters/`, `xai/viewer.py` | SHAP açıklamaları (`docs/XAI.md`) · katman filtreleri (`docs/XAI_FILTERS.md`) · ortak görüntüleyici |
| Arayüz | `ui/` | `lab_app.py` + sekme başına bir sınıf (`tabs/`), ürün sayfası, MCP aracı, tema; `AppError` yalnız burada `gr.Error`'a çevrilir |
| Veri dosyaları | `meta/` | eşikler, referans sonuçlar, işaretçi listesi, Faz 3 ve v2 tabloları |

### Genişletme

| Eklenecek | Yapılacak |
|---|---|
| Model ailesi | `modeling/` altında `Localizer` ya da `PatchClassifier` alt sınıfı + `@register_family`; modülü `modeling/__init__.py`'ye ekleyin. SHAP desteği için `xai/shap/families/` altında `FamilyExplainer` alt sınıfı ve `EXPLAINERS` satırı |
| Yeni checkpoint | Dosyayı ailenin `sources` desenine uyan adla `models/` altına koyun; kod değişmez |
| Girdi senaryosu | `domain/scenarios.py`: `InputScenario` alt sınıfı + `SCENARIOS` |
| Bozulma | `domain/degradations.py`: `DEGRADATIONS`'a bir `Degradation` |
| Ön işleme işlemi | `domain/preprocessing/` altındaki kategori modülünde `@op(...)` ile süslenmiş işlev |

Kategori ve işlem adları kayıtlı pipeline adımlarında ve raporlarda geçer; var olan adları değiştirmeyin.

## Kurulum / yerel çalıştırma (Windows, docforensics ortamı)

```powershell
conda activate docforensics
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128   # ilk kurulum
cd "<proje kökü>"            # ör. ...\AI 515\Vize Proje
python kod\app\app.py          # tarayıcıda http://127.0.0.1:7860 açılır
```

Ortam değişkenleri (isteğe bağlı): `VIZE_ROOT` proje kökü (varsayılan: `kod/` klasörünün üstü — otomatik bulunur), `AI515_DATA_ROOT` veri/model kökü (varsayılan: proje kökü),
`APP_PORT` (7860), `APP_HOST` (127.0.0.1), `APP_NO_BROWSER=1`. GPU varsa otomatik kullanılır; yoksa CPU'da çalışır.
`spaces` paketi yalnız Space'te vardır; yerelde `@spaces.GPU` dekoratörü etkisiz kalır.
Başlığın altındaki **Durum** satırı yüklü model sayısını, cihazı, örnek sayısını ve veri kökünü gösterir; uygulamanın
gerçekten çalışır durumda olduğu buradan tek bakışta doğrulanır.

## Ürün sayfası ve MCP aracı

Deney sekmelerinin yanında, tek bir görüntüyü GT ve veri seti olmadan analiz eden ayrı bir ürün sayfası vardır.

| Giriş | Adres | İçerik |
|---|---|---|
| `python kod\app\app.py` | `/` | Laboratuvar: aşağıdaki deney sekmeleri |
| | `/analiz` | Ürün sayfası: görüntü yükle → karar (SAHTE / GERÇEK / BELİRSİZ), işaretli bölgeler, model dökümü, rapor (MD · JSON · PNG) |
| | `/gradio_api/mcp/` | MCP sunucusu (Streamable HTTP); tek araç: `analyze_document` |
| `python kod\app\app_product.py` | `/` (7862) | Yalnız ürün sayfası + MCP; veri seti dizini, deney sekmeleri ve XAI yüklenmez (üç ağırlık yeter) |

**Çekirdek** `appcore/services/analysis.py · DocumentAnalyzer.analyze(img, profile)`: `standart` profilde üç model birlikte oy verir —
YOLO11s kutu dedektörü (`aiforge-tiles-yolo11s-img1024-conserv-s42`), işaretçisiz eğitilmiş U-Net (`unet_bbox_mr_s42`) ve
işaretçisiz eğitilmiş ResNet-18 (`resnet18_ft_full_mr_s42`); `hizli` profilde yalnız kutu dedektörü çalışır. Her model, val
kümesinde (487 sahte + 487 authentic) kalibre edilmiş kendi görüntü eşiğiyle karar verir (`meta/image_tau.json`,
`meta/resnet_image_tau.json`); karar çoğunluk oyudur, güven oy birliğine göre *yüksek / orta / düşük* olarak verilir.
Çıktıda uydurma bir olasılık yoktur; her modelin skoru, eşiği ve val TPR/FPR değeri ayrıca listelenir. Bölgeler, sahte diyen
ilk lokalizasyon modelinin haritasındaki bağlı bileşenlerdir. Çıkarım ve eşik kodu deney sekmeleriyle aynıdır (`infrastructure/gpu.py`,
`domain/metrics.py`, `domain/decision.py`).

**MCP** (`pip install "gradio[mcp]==6.31.0"`; paket yoksa uygulama MCP'siz açılır):

```powershell
claude mcp add --transport http ai515 http://127.0.0.1:7860/gradio_api/mcp/
```

`analyze_document(image, profile="standart", include_overlay=False)` → JSON metni. `image`: http(s) adresi, `data:image/...;base64`
URI ya da ham base64; yerelde mutlak dosya yolu da kabul edilir (Space'te dosya yolu ve iç ağ adresleri reddedilir).
`include_overlay=True` işaretli görüntüyü `bindirme_jpeg_base64` alanında ekler (JPEG, uzun kenar ≤ 768 px). Hatalı girdide
`{"hata": "<neden ve çözüm>"}` döner. Space'te araç adı Space önekiyle gelir (`ai515_analyze_document`) ve özel Space için `Authorization: Bearer <HF token>` başlığı gerekir. MCP'de yalnız bu araç yayımlanır (`appcore/ui/mcp.py`); deney sekmelerinin
olayları REST API (`gradio_client`) olarak eskisi gibi erişilebilir. Aynı işlev REST'ten de çağrılır:
`Client(url).predict(image=..., profile="standart", include_overlay=False, api_name="/analyze_document")`.

Tasarım sistemi: `docs/design-system/aiforge-doc/MASTER.md` → `appcore/ui/design.py` (tema + CSS belirteçleri, açık/koyu kip).

## Sekmeler
| Sekme | İçerik |
|---|---|
| **0 · Simülasyon** | (1) **Örnek seçimi:** bölüm, kaynak veri seti, üretici (Gemini/Ideogram), alan oranı, yeşil işaretçi, en fazla MP filtreleri; *Filtrele*, *Rastgele seç* ya da kimlikle seçim (`testing:000000700`). (2) **Senaryo:** sahte belge · authentic eş (negatif kontrol) · sahte, işaretçi onarılmış · authentic + yalnız işaretçi (kısayol testi); test-zamanı bozulması (JPEG Q75/Q50, 0.75×/0.5× ölçek, blur σ=1, gürültü σ=5); isteğe bağlı ön işleme pipeline'ı. (3) **Modeller:** U-Net (bbox/piksel/glif GT, PHASE 1 RGB/RGB+freq) ve ResNet-18 (ft/probe/scratch). Çıktı: 7 adımlı canlı günlük, adım adım galeri, yakın plan paneli, model başına tablo (görüntü skoru/eşiği, karar, doğru/yanlış, F1/IoU/AP/Oracle-F1 bbox-GT ve piksel-GT, kutu kapsama), otomatik yorum ve MD/JSON/CSV/PNG raporu. *Bu örneği ön işleme / model sekmelerine aktar* düğmesi. |
| **1 · Toplu test** | Aynı filtrelerle N rastgele örnek (tohumlu); mod: yalnız sahte (lokalizasyon) ya da sahte + authentic eşi (dengeli tespit). Model bazında ortalama F1/IoU/AP (iki GT), TPR/FPR/doğruluk/görüntü AUROC ve boru hattının kayıtlı sonuçlarıyla **yeniden üretim farkı**; grafik + CSV/JSON. |
| **2 · Girdi** | Sahte görüntü + isteğe bağlı GT maskesi + authentic eş yükleme **veya** veri setinden örnek seçme (metadata ve authentic eş otomatik). |
| **3 · Ön işleme (aşamalı pipeline)** | 13 kategori / 61 işlem: renk, yoğunluk dönüşümleri, histogram (eşitleme, CLAHE), eşikleme (global, Otsu, adaptif, Sauvola), gürültü ekleme/giderme, keskinleştirme, kenar (Sobel, Prewitt, Scharr, Laplacian, LoG, Canny), morfoloji, geometrik, normalizasyon, frekans domeni (FFT, ideal/Gauss/Butterworth, D2 kanalları, 8×8 DCT), klasik segmentasyon (K-Means, watershed, bağlı bileşen), dayanıklılık bozulmaları ve yeşil işaretçi onarımı. **Önizle → Pipeline'a ekle → Geri al / Sıfırla**; presetler; önce/sonra + histogram; 56 klasik öznitelik. |
| **4 · U-Net lokalizasyonu** | Tüm checkpoint'ler; `infer_fullimage.py` protokolü (512 pencere, 448 adım); eşik `tau.json`'dan; Otsu/morfolojik son-işleme; GT olarak bbox ya da piksel-değişim GT'si (H1); **Karşılaştır**: orijinal vs pipeline çıktısı. |
| **5 · ResNet-18 patch sınıflandırma** | 224 px kayan pencere → patch ısı haritası, görüntü skoru, GT ile kesişen/temiz patch skorları. |
| **6 · Yeşil işaretçi sondası** | G − max(R,B) > 50 ve G > 110 dedektörü (PHASE 2 Ek-C). |
| **7 · Sonuçlar ve model kartı** | Özet tablolar, görüntü-düzeyi eşikler, ölçüt tanımları. |
| **8 · Açıklanabilirlik (XAI) › SHAP Açıklamaları** | Tahmin → SHAP (Partition / Gradient; authentic / blur / inpaint referansı) → model karşılaştırması; `appcore/xai/shap/` (`docs/XAI.md`). **Varsayılan: tam görüntü SHAP** (`xai/shap/grid.py`) — modelin uygulamadaki tam görüntü skoru / tespit / GT hedefi orijinal görüntünün tamamında, tek referansla açıklanır (U-Net, DeepLabV3+, ResNet-18, YOLO11 kutu güveni); E[f]+ΣSHAP=f(x) doğrulanınca "tam görüntü SHAP (doğrulandı)" etiketi. Döşemeli yerel mozaik ayrı ve "tam görüntü SHAP değildir" etiketli; pencere hedefleri korunur. Büyük, yakınlaştırılabilir paneller, orijinal↔bindirme kaydırıcısı, katkı dağılımı, natif PNG/NPY + 300 dpi PNG/PDF dışa aktarım. |
| **8 · Açıklanabilirlik (XAI) › Katman Filtreleri** | SHAP Açıklamaları alt sekmesinden bağımsız XAI (`appcore/xai/filters/`, `docs/XAI_FILTERS.md`). Seçilen modelin (U-Net, DeepLabV3+, ResNet-18, YOLO11) mimarisi checkpoint'ten tespit edilir; ilk conv katmanlarının (çıkış ≥ girdinin 1/4'ü) **gerçek kernel ağırlıkları** (B), görüntüye uygulanmış **aktivasyon haritaları** — conv / BN / ReLU-SiLU aşamaları, filtre↔harita çiftleri (C) — ve orijinalle karşılaştırma, kanal katkıları, en güçlü filtreler (D). **Varsayılan analiz bölgesi: tam görüntü, natif çözünürlük, döşemeli** (1024 px çekirdek + 64 px pay; tek geçişle birebir aynı); D bölümünde orijinal koordinatlarda yakınlaştırılabilir aktivasyon görüntüleyici, kaydırıcı ve yüksek çözünürlüklü dışa aktarım. Her katmanda bağımsız `F.conv2d` = modelin conv çıktısı doğrulaması; ham değerler NPZ/CSV/JSON. Test: `python kod\tests\test_xai_filters.py` (87 kontrol); rapor: `reports/xai_filters/RAPOR.md`, ölçüm: `reports/xai_fullimage/`. |

## Ölçütler (boru hattıyla birebir)
- Olasılıklar 8-bit'e nicemlenir; AP 256 kutulu histogramla tüm pikseller üzerinden kesin hesaplanır; F1@τ: `u8 >= ceil(255·τ)`.
- Görüntü-düzeyi skor = olasılık haritasının en yüksek %1 piksel ortalaması; eşik val'de 487 sahte + 487 authentic üzerinde Youden-J (`meta/image_tau.json`). ResNet-18: en yüksek patch skoru, eşik 0.5.
- Piksel-değişim GT'si: `D = max_c |sahte − authentic|`, (D > 8) → 3×3 açma → <8 px bileşen filtresi → 3×3 kapama.

## Testler
```powershell
powershell -ExecutionPolicy Bypass -File kod\tests\run_all_tests.ps1 -N 35   # beş paketin tümü → tests\run_all_summary.txt
$env:AI515_TEST_N=35; python kod\tests\test_app.py     # işlemler, senaryolar, bozulmalar, hatalı girdiler, yeniden üretim
python kod\tests\test_app_p3.py                        # Faz 3 modelleri (DeepLabV3+, YOLO11, birleşik kayıp): kayıtlı tahminlerle karşılaştırma
python -m pytest kod\tests\unit -q                    # birim + katman kuralları (model, GPU ve veri seti gerekmez)
python -m pytest kod\tests\test_xai.py -q              # SHAP paketi
python kod\tests\test_xai_filters.py                   # katman filtreleri
python kod\tests\test_analyze.py                       # ürün çekirdeği + MCP/API işlevi (48 kontrol)
python kod\tests\ui_test.py http://127.0.0.1:7860/     # Playwright tarayıcı testi (uygulama açıkken)
python kod\tools\capture_screens.py http://127.0.0.1:7860/   # rapor için güncel ekran görüntüleri → app\ekran_*.png
python kod\hf_space\live_test.py --n 24                # canlı Space: 4 senaryo + 24 çift toplu test
```
Son sonuçlar (10 Kasım 2026, kod `kod/` altına taşındıktan ve `app.py` modüllere bölündükten sonra, RTX 5080):
`test_app` 289 kontrol / 0 hata (36 model; Faz 4 modelleri eklendikten sonra) · `test_app_p3` 0 hata · `test_xai_filters` 91 kontrol / 0 hata (50 kayıtlı ağırlık; 11 Kasım 2026, ek tohumlar dahil) · `test_xai` 15/15.
Katmanlı mimariye geçişten sonra (29 Aralık 2026): eski ve yeni kodun CPU çıktıları karşılaştırıldı; 76 olasılık haritası, simülasyon, toplu test ve
`analyze_document` sonuçları süre alanları dışında birebir aynı. CPU'da `test_app` (N=35) 289 kontrol / 0 hata · `test_xai_filters` 125 / 0 · `test_analyze` 48/48 · birim + `test_xai` geçti.
`test_app_p3` CPU'da GPU kaydına göre 2 YOLO skor sapması verir (training:000000019; eski kodda da aynı), GPU'da 0 hata.
Not: GPU'da çıkarım bf16 yarı duyarlıkla yapıldığından (`appcore/runtime.py: autocast`) SHAP adaptör testlerinin
eşleşme toleransı CUDA'da 5e-3, CPU'da 1e-5'tir (`kod/tests/test_xai.py: _tol`).

## Hugging Face Space'e dağıtım
Space paketi `hf_space/` **türetilmiş** bir klasördür: `kod/tools/build_space.py` onu `kod/app/`, `kod/baselines/features_classical.py`,
`kod/hf_space/space_src/` (Space README + requirements) ve sonuç dosyalarından üretir; `deploy_hf.py` her çalıştığında bunu kendisi çağırır.
Veri seti ve modeller Space reposuna değil, özel **Storage Bucket**'a (`infinayazilim/ai515-data`) yüklenir ve Space'e salt-okunur
`/data` olarak bağlanır (`AI515_DATA_ROOT=/data`). Donanım: ZeroGPU (`zero-a10g` bayrağı).

```powershell
conda activate docforensics
pip install -U "huggingface_hub>=2.4" gradio_client
hf auth login                       # WRITE yetkili token (org: infinayazilim)
cd "<proje kökü>"            # ör. ...\AI 515\Vize Proje
python kod\tools\build_space.py --check                                   # hf_space/ kaynaklarla aynı mı? (yazmaz)
python kod\hf_space\deploy_hf.py --dry-run                                # plan
python kod\hf_space\deploy_hf.py --hardware zero-a10g                     # veri + modeller + Space
python kod\hf_space\deploy_hf.py --skip-data --skip-models --hardware zero-a10g   # yalnız kodu güncelle
```
Lisans: AIForge-Doc v1 CC BY-NC-SA 4.0 + kapılı → bucket **özel** kalmalıdır; ham veri yeniden dağıtılmaz.
