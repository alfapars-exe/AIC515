# AIForge-Doc — Tasarım Sistemi (ana dosya)

Uygulama: `kod/app/appcore/design.py` (Gradio teması `THEME` + ortak CSS `BASE_CSS`). Bu dosya ile kod arasında fark
olursa kod geçerlidir; değişiklik önce burada yazılır, sonra `design.py`'ye işlenir.
Sayfaya özgü kurallar `pages/<sayfa>.md` içinde tutulur ve bu dosyanın önüne geçer (şu an yok).

## Kaynak ve uyarlama

- Üretici: ui-ux-pro-max `search.py --design-system` (21 Aralık 2026), sorgu: *document forensics fraud detection analysis tool*.
- **Alınanlar:** renk paleti (gece çividi + mor, slate nötrler) ve yazı tipi önerisi (Inter; "teknik, hassas, profesyonel araç").
- **Alınmayanlar:** üreticinin ürün eşleşmesi konu dışıydı (kategori "Sleep Tracker", sayfa deseni "Hero + Testimonials + CTA",
  stil "yalnız koyu OLED"). Bu uygulama bir pazarlama sayfası değil, analiz aracıdır ve beyaz zeminli belge taramaları gösterir;
  bu yüzden açık kip varsayılan, koyu kip eşdeğer olarak tanımlandı ve sayfa düzeni skill'in kural listesinden
  (erişilebilirlik, geri bildirim, düzen, tipografi) türetildi.
- Gradio, skill'in yığın listesinde yok; kurallar Gradio tema belirteçleri ve CSS değişkenleriyle uygulandı.

## Renk belirteçleri

Bileşenlerde ham renk kodu kullanılmaz; yalnız `--aic-*` değişkenleri ve Gradio tema değişkenleri.

| Belirteç | Açık | Koyu | Kullanım |
|---|---|---|---|
| `--aic-primary` | `#4338CA` | `#818CF8` | birincil düğme, seçili sekme, odak halkası, bağlantı |
| `--aic-on-primary` | `#FFFFFF` | `#0B1020` | birincil yüzey üstündeki metin |
| `--aic-surface` / `-2` | `#FFFFFF` / `#F1F5F9` | `#192134` / `#131C31` | kart / ikincil yüzey |
| sayfa zemini | `#F8FAFC` | `#0F172A` | `body_background_fill` |
| `--aic-border` | `#E2E8F0` | `#2B3650` | kenarlık, ayırıcı |
| `--aic-text` | `#0F172A` | `#F1F5F9` | gövde metni |
| `--aic-muted` | `#475569` | `#A8B5C8` | yardımcı metin (zemin üstünde ≥ 4.5:1) |
| `--aic-danger` (+`-bg`, `-bd`) | `#B91C1C` | `#FCA5A5` | karar: SAHTE |
| `--aic-ok` (+`-bg`, `-bd`) | `#166534` | `#86EFAC` | karar: GERÇEK |
| `--aic-warn` (+`-bg`, `-bd`) | `#92400E` | `#FCD34D` | karar: BELİRSİZ, uyarı notları |

Görüntü bindirmeleri (veri rengi, tema dışı): model tahmini kırmızı `#FF2828`, bölge kutusu ve numarası çivit `#4338CA`,
resmî GT mavi `#00A0FF`, piksel-değişim GT sarı `#E0B000`, yeşil işaretçi magenta `#D020D0`.

## Tipografi

- Gövde ve başlık: **Inter** (Google Fonts) → `ui-sans-serif, system-ui, sans-serif`. Kod/sayı: **JetBrains Mono**.
- Ölçek: 12.5 · 14 · 15 · 16 · 18 · 24 · 28 px. Gövde 16 px, satır aralığı 1.5; başlık ağırlığı 700, etiket 600.
- Tablolar ve rozetlerde `font-variant-numeric: tabular-nums`. Kısa başlıklarda `text-wrap: balance`.
- Satır uzunluğu: açıklama metinleri en çok 70–80 karakter (`max-width: 70ch`).

## Aralık, köşe, gölge, hareket

- Aralık 4/8 px ızgarası (4 · 8 · 12 · 16 · 20 · 24). Köşe: kart 10 px, düğme/rozet 8 px / tam yuvarlak.
- Gölge tek düzey: `0 1px 2px rgba(15,23,42,.05)`; koyu kipte gölge yok, kenarlık ayırır.
- Hareket: yalnız opaklık ve `transform`; giriş 220 ms, düğme durumu 160 ms, eğri `cubic-bezier(.2,.8,.2,1)`.
  `prefers-reduced-motion: reduce` altında animasyon ve geçiş kapalı.

## Bileşen kuralları

- **Karar kartı** (`.aic-verdict`): durum üç yolla birlikte verilir — renk, simge (SVG) ve metin. `role="status"`,
  `aria-live="polite"`. Özet tek cümle; ayrıntı rozetlerde (güven, oy, bölge sayısı, boyut, süre).
- **Tek birincil eylem:** sayfada bir tane birincil düğme ("Analiz et"), en az 44 px yükseklik.
- **Boş durum:** ne yapılacağını ve analizin nasıl çalıştığını üç adımda anlatır; boş panel bırakılmaz.
- **Yükleniyor:** düğme çalışırken Gradio ilerleme göstergesi ve adım metni ("Modeller çalışıyor…").
- **Hata:** neden + nasıl düzeltilir (ör. "Görüntü çok küçük (10×10 px). En kısa kenarı en az 64 px olan bir tarama yükleyin.").
- **Aşamalı açıklama:** koordinat tablosu ve model dökümü kapalı akordeonda; karar ve görsel her zaman açık.
- **Simge:** tek aile (2 px çizgili SVG, Lucide biçemi), yapısal simge olarak emoji yok. Metnin yanındaki simgeler `aria-hidden`.
- **Odak:** tüm etkileşimli öğelerde 3 px `--aic-primary` halka, 2 px boşluk.
- **Duyarlı düzen:** 375 px'te tek sütun, yatay kaydırma yok; sütunlar `min_width=320` ile alt alta iner.
- **Sekme çubuğu:** 13 px / 500 ağırlık / 10 px yatay dolgu; dokuz deney sekmesi 1600 px genişlikte taşma menüsüne düşmeden sığar.

## Bilinen sapmalar

- Deney sekmelerindeki bazı düğme etiketlerinde emoji duruyor ("🎲 Rastgele seç", "▶ Simülasyonu başlat"):
  `kod/tests/ui_test.py` ve `kod/tools/capture_screens.py` bu adlara bağlı; adlar değiştirilirse testlerle birlikte değiştirilmeli.
- Matplotlib grafikleri (histogram, toplu test) açık zeminlidir; koyu kipte beyaz kart olarak görünür.

## Teslim öncesi denetim

- [ ] Açık ve koyu kipte gövde ve yardımcı metin kontrastı ≥ 4.5:1
- [ ] Klavye ile tüm akış: yükle → profil → Analiz et → sekmeler → akordeonlar → dosyalar; odak halkası görünür
- [ ] 375 · 768 · 1024 · 1440 px: yatay kaydırma yok
- [ ] Karar yalnız renkle verilmiyor (simge + metin)
- [ ] `prefers-reduced-motion` altında animasyon yok
- [ ] Tarayıcı konsolunda hata yok
