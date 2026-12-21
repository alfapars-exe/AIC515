"""appcore.analyze — ürün çekirdeği: tek bir belge görüntüsünü (GT ve veri seti olmadan) analiz eder.

Ürün sayfası (appcore.product) ve MCP aracı (`analyze_document`) aynı işlevi çağırır: `analyze_image`.
Çıkarım, eşikler ve bindirme appcore.models / appcore.metrics içindeki boru hattı işlevleridir; burada yeni
çıkarım kodu yoktur. Karar, her modelin val kümesinde kalibre edilmiş görüntü eşiğine göre verdiği oyların
çoğunluğudur; uydurma bir "olasılık" üretilmez."""
from __future__ import annotations
from ._common import *  # noqa: F401,F403 — ortak içe aktarmalar
from .config import (  # noqa: F401
    DEVICE, IN_SPACE, ZERO_GPU
)
from .imaging import (  # noqa: F401
    green_marker_mask, to_rgb
)
from .models import (  # noqa: F401
    ckpt_path, friendly, gpu_infer
)
from .metrics import (  # noqa: F401
    IMG_TAU, RESNET_TAU, default_tau, heatmap_rgb, image_score, image_threshold, overlay, postprocess, resnet_decision
)

# ================================================================== ÜRÜN ANALİZİ
# Varsayılan topluluk: v2 harici testinde en iyi genelleyen kutu dedektörü + işaretçisiz eğitilmiş iki model
# (yeşil işaretçi kısayoluna dayanmayan ağırlıklar; bkz. reports/PHASE3_Sonuclar_ve_Kapanis.md).
ANALYZE_PROFILES = {
    "standart": ("YOLO/aiforge-tiles-yolo11s-img1024-conserv-s42", "PHASE2/unet_bbox_mr_s42", "PHASE4/resnet18_ft_full_mr_s42"),
    "hizli": ("YOLO/aiforge-tiles-yolo11s-img1024-conserv-s42",),
}
ANALYZE_MIN_SIDE = 64          # daha küçük görüntü belge değildir
ANALYZE_MAX_SIDE = 4096        # U-Net protokolündeki üst sınır; daha büyük girdi önceden küçültülür
ANALYZE_MAX_BYTES = 40 * 2**20  # URL / base64 ile gelen dosya üst sınırı
ANALYZE_MAX_REGIONS = 10
ANALYZE_SCOPE = ("Modeller AIForge-Doc v1 üzerinde eğitildi: fiş ve form görüntülerinde üretken yapay zekâ (Gemini, Ideogram) ile "
                 "tek alanı değiştirilmiş belgeler. Başka belge türlerinde, başka düzenleme araçlarında ve yeniden sıkıştırılmış "
                 "(JPEG) ya da yeniden ölçeklenmiş görüntülerde doğruluk düşer. Sonuç bir ön inceleme çıktısıdır; tek başına delil değildir.")


class AnalyzeError(ValueError):
    """Girdi kaynaklı, kullanıcıya gösterilebilir hata (neden + nasıl düzeltilir)."""


def analyze_models(profile: str = "standart"):
    """Profildeki modellerden ağırlık dosyası bulunanlar."""
    names = ANALYZE_PROFILES.get((profile or "standart").strip().lower())
    if names is None:
        raise AnalyzeError(f"Bilinmeyen profil: {profile!r}. Geçerli değerler: {', '.join(ANALYZE_PROFILES)}.")
    return [n for n in names if ckpt_path(n).exists()]


def _calibration(name: str):
    """Val kümesindeki (487 sahte + 487 authentic) kalibrasyon satırı: TPR, FPR, AUROC. Yoksa None."""
    stem = name.split("/", 1)[-1]
    e = (RESNET_TAU if "resnet18" in stem else IMG_TAU).get(stem)
    return {k: e[k] for k in ("tpr", "fpr", "auroc") if k in e} if isinstance(e, dict) else None


def _prepare(img):
    if img is None or not isinstance(img, np.ndarray) or img.size == 0 or img.ndim not in (2, 3):
        raise AnalyzeError("Görüntü okunamadı. PNG ya da JPG biçiminde bir belge görüntüsü yükleyin.")
    if img.dtype != np.uint8:
        img = np.clip(img.astype(np.float32) * (255.0 if img.dtype.kind == "f" and float(img.max()) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    img = np.ascontiguousarray(to_rgb(img))
    if img.ndim != 3 or img.shape[2] != 3:
        raise AnalyzeError("Görüntü kanal sayısı desteklenmiyor. RGB, RGBA ya da gri seviye bir görüntü yükleyin.")
    h, w = img.shape[:2]
    if min(h, w) < ANALYZE_MIN_SIDE:
        raise AnalyzeError(f"Görüntü çok küçük ({w}×{h} px). En kısa kenarı en az {ANALYZE_MIN_SIDE} px olan bir tarama yükleyin.")
    scale = 1.0
    if max(h, w) > ANALYZE_MAX_SIDE:
        scale = ANALYZE_MAX_SIDE / max(h, w)
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return img, (w, h), scale


def _regions(prob, thr):
    """Olasılık haritası → (ikili maske, bölge listesi). Bölgeler bağlı bileşenlerdir; skor = bileşendeki en yüksek olasılık."""
    binm, _ = postprocess(prob, thr, 0, False)
    n, lab, st, _ = cv2.connectedComponentsWithStats(binm.astype(np.uint8), connectivity=8)
    total = float(prob.shape[0] * prob.shape[1])
    min_area = max(16, int(2e-5 * total))  # tek tük pikselleri ele
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < min_area:
            continue
        out.append(dict(x0=x, y0=y, x1=x + w, y1=y + h, skor=round(float(prob[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i].max()), 3),
                        alan_yuzde=round(100.0 * a / total, 3)))
    out.sort(key=lambda r: -r["skor"])
    out = out[:ANALYZE_MAX_REGIONS]
    for k, r in enumerate(out, 1):
        r["no"] = k
    return binm, out


def _draw(img, binm, regions):
    out = overlay(img, binm)
    t = max(2, round(max(img.shape[:2]) / 500))
    fs = max(0.6, max(img.shape[:2]) / 1400)
    for r in regions:
        cv2.rectangle(out, (r["x0"], r["y0"]), (r["x1"] - 1, r["y1"] - 1), (67, 56, 202), t)
        label = str(r["no"])
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        x, y = r["x0"], max(r["y0"], th + 8)
        cv2.rectangle(out, (x, y - th - 8), (x + tw + 8, y), (67, 56, 202), -1)
        cv2.putText(out, label, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t, cv2.LINE_AA)
    return out


def _marker_note(img, regions):
    """Bölge kenarlarında yeşil işaretçi kalıntısı (veri seti artefaktı) var mı? → piksel sayısı."""
    if not regions:
        return 0
    gm = green_marker_mask(img)
    if not gm.any():
        return 0
    n, H, W = 0, img.shape[0], img.shape[1]
    for r in regions:
        p = 8
        y0, y1, x0, x1 = max(0, r["y0"] - p), min(H, r["y1"] + p), max(0, r["x0"] - p), min(W, r["x1"] + p)
        ring = np.ones((y1 - y0, x1 - x0), bool)
        iy0, iy1, ix0, ix1 = r["y0"] + p - y0, r["y1"] - p - y0, r["x0"] + p - x0, r["x1"] - p - x0
        if iy1 > iy0 and ix1 > ix0:
            ring[iy0:iy1, ix0:ix1] = False
        n += int((gm[y0:y1, x0:x1] & ring).sum())
    return n


def analyze_image(img, profile: str = "standart"):
    """Tek belge görüntüsünü analiz eder → (sonuç sözlüğü [JSON'a yazılabilir], görseller sözlüğü [numpy RGB]).

    sonuç: karar (SAHTE | GERÇEK | BELİRSİZ), guven (yüksek | orta | düşük), ozet, modeller[], bolgeler[], uyarilar[], ..."""
    t0 = time.time()
    img, (w0, h0), scale = _prepare(img)
    names = analyze_models(profile)
    if not names:
        raise AnalyzeError("Model ağırlıkları bulunamadı (models/ klasörü). Kurulum için kod/app/README_APP.md dosyasına bakın.")
    seg = [n for n in names if "resnet18" not in n]
    res = [n for n in names if "resnet18" in n]
    out = gpu_infer(seg, res, [img], 112)[0]

    models, warnings_, probs = [], [], {}
    for n in names:
        if n in res:
            _hm, info = out[n]
            sc, thr, cal = resnet_decision(n, info["scores"])
            kind = "parça sınıflandırma"
        else:
            prob, info = out[n]
            probs[n] = prob
            sc = image_score(prob); thr, cal = image_threshold(n)
            kind = "kutu tespiti" if n.startswith("YOLO/") else "piksel segmentasyonu"
        row = dict(ad=friendly(n), anahtar=n, tur=kind, skor=round(float(sc), 4), esik=round(float(thr), 4),
                   karar="SAHTE" if sc >= thr else "GERÇEK", kalibre=bool(cal), sure_s=round(float(info["sec"]), 2))
        c = _calibration(n)
        if c:
            row["dogrulama"] = c  # val: 487 sahte + 487 authentic eş
        if not cal:
            warnings_.append(f"{friendly(n)}: görüntü eşiği kalibre edilmemiş (0,5 kullanıldı).")
        models.append(row)

    k, n_f = len(models), sum(m["karar"] == "SAHTE" for m in models)
    if n_f == k:
        verdict, conf = "SAHTE", ("yüksek" if k > 1 else "orta")
    elif n_f == 0:
        verdict, conf = "GERÇEK", ("yüksek" if k > 1 else "orta")
    elif 2 * n_f > k:
        verdict, conf = "SAHTE", "orta"
    elif 2 * n_f < k:
        verdict, conf = "GERÇEK", "orta"
    else:
        verdict, conf = "BELİRSİZ", "düşük"

    # lokalizasyon: SAHTE diyen ilk lokalizasyon modeli (profil sırası: kutu dedektörü, sonra U-Net)
    flagged = [m["anahtar"] for m in models if m["karar"] == "SAHTE" and m["anahtar"] in probs]
    loc = flagged[0] if flagged else (seg[0] if seg else None)
    binm, regions = None, []
    if flagged:
        binm, regions = _regions(probs[loc], default_tau(loc, "bbox"))
        if not regions:  # piksel eşiği görüntü eşiğinden yüksekse bölge çıkmayabilir → görüntü eşiğine in
            binm, regions = _regions(probs[loc], image_threshold(loc)[0])
    if scale != 1.0:
        warnings_.append(f"Görüntü {w0}×{h0} px; analiz için uzun kenar {ANALYZE_MAX_SIDE} px olacak şekilde küçültüldü. Bölge koordinatları küçültülmüş görüntüye göredir.")
    n_marker = _marker_note(img, regions)
    if n_marker >= 20:
        warnings_.append(f"İşaretli bölgelerin kenarında {n_marker} px yeşil çerçeve kalıntısı var. Bu, veri setindeki bazı sahte örneklerde görülen bir "
                         "artefakttır; karar içerikten çok bu izden etkilenmiş olabilir.")
    if verdict == "SAHTE" and not regions:
        warnings_.append("Görüntü düzeyinde sahtecilik sinyali var ancak bölge lokalize edilemedi.")
    if verdict != "SAHTE" and n_f:
        who = ", ".join(m["ad"] for m in models if m["karar"] == "SAHTE")
        warnings_.append(f"Modeller hemfikir değil: {who} sahtecilik sinyali verdi. İşaretlenen bölgeyi elle inceleyin.")

    summary = {"SAHTE": f"{k} modelin {n_f} tanesi sahtecilik sinyali verdi" + (f"; {len(regions)} şüpheli bölge işaretlendi." if regions else "."),
               "GERÇEK": (f"{k} modelin hiçbiri sahtecilik sinyali vermedi." if n_f == 0 else f"{k} modelin yalnız {n_f} tanesi sahtecilik sinyali verdi."),
               "BELİRSİZ": f"Modeller ikiye bölündü ({n_f}/{k} sahte). Karar verilemedi."}[verdict]
    result = dict(karar=verdict, guven=conf, ozet=summary, sahte_oyu=n_f, model_sayisi=k, profil=(profile or "standart").strip().lower(),
                  modeller=models, bolgeler=regions, lokalizasyon_modeli=friendly(loc) if (loc and flagged) else None,
                  uyarilar=warnings_, kapsam=ANALYZE_SCOPE,
                  boyut=dict(genislik=int(img.shape[1]), yukseklik=int(img.shape[0]), orijinal_genislik=int(w0), orijinal_yukseklik=int(h0)),
                  cihaz=("ZeroGPU" if ZERO_GPU else str(DEVICE)), sure_s=round(time.time() - t0, 2),
                  zaman=datetime.datetime.now().isoformat(timespec="seconds"))
    views = dict(girdi=img, bindirme=_draw(img, binm, regions) if regions else img.copy(),
                 isi=cv2.addWeighted(img, 0.55, heatmap_rgb(probs[loc]), 0.45, 0) if loc else None)
    print(f"[analiz] {img.shape[1]}×{img.shape[0]} · {result['profil']} · {verdict} ({n_f}/{k}) · {len(regions)} bölge · {result['sure_s']:.1f}s", flush=True)
    return result, views


# ------------------------------------------------------------------ rapor dosyaları
def analysis_markdown(result: dict) -> str:
    L = [f"# Belge analiz raporu", "", f"- Zaman: {result['zaman']}", f"- Karar: **{result['karar']}** (güven: {result['guven']})",
         f"- Özet: {result['ozet']}", f"- Görüntü: {result['boyut']['genislik']}×{result['boyut']['yukseklik']} px · profil: {result['profil']} · "
         f"cihaz: {result['cihaz']} · süre: {result['sure_s']} s", "", "## Modeller", "",
         "| Model | Tür | Skor | Eşik | Karar | Val TPR | Val FPR |", "|---|---|---|---|---|---|---|"]
    for m in result["modeller"]:
        d = m.get("dogrulama", {})
        L.append(f"| {m['ad']} | {m['tur']} | {m['skor']:.3f} | {m['esik']:.3f} | {m['karar']} | {d.get('tpr', '—')} | {d.get('fpr', '—')} |")
    L += ["", "## Şüpheli bölgeler", ""]
    if result["bolgeler"]:
        L += ["| No | x0 | y0 | x1 | y1 | Skor | Alan % |", "|---|---|---|---|---|---|---|"]
        L += [f"| {r['no']} | {r['x0']} | {r['y0']} | {r['x1']} | {r['y1']} | {r['skor']:.3f} | {r['alan_yuzde']:.3f} |" for r in result["bolgeler"]]
    else:
        L.append("Bölge işaretlenmedi.")
    if result["uyarilar"]:
        L += ["", "## Uyarılar", ""] + [f"- {u}" for u in result["uyarilar"]]
    L += ["", "## Kapsam", "", result["kapsam"], "", "![bindirme](analiz_bindirme.png)"]
    return "\n".join(L)


def write_analysis_files(result: dict, views: dict):
    """Rapor dosyalarını geçici klasöre yazar → [md, json, bindirme png, ısı haritası png] yolları."""
    d = Path(tempfile.mkdtemp(prefix="ai515_analiz_"))
    files = []
    (d / "analiz_rapor.md").write_text(analysis_markdown(result), encoding="utf-8"); files.append(d / "analiz_rapor.md")
    (d / "analiz_sonuc.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"); files.append(d / "analiz_sonuc.json")
    for key, fn in (("bindirme", "analiz_bindirme.png"), ("isi", "analiz_isi_haritasi.png")):
        if views.get(key) is not None:
            cv2.imwrite(str(d / fn), cv2.cvtColor(views[key], cv2.COLOR_RGB2BGR)); files.append(d / fn)
    return [str(f) for f in files]


# ------------------------------------------------------------------ MCP / API girişi
def _decode(buf: bytes):
    if len(buf) > ANALYZE_MAX_BYTES:
        raise AnalyzeError(f"Dosya çok büyük ({len(buf) / 2**20:.0f} MB). Üst sınır {ANALYZE_MAX_BYTES // 2**20} MB.")
    arr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise AnalyzeError("Dosya bir görüntü olarak çözülemedi. PNG ya da JPG gönderin.")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def _public_host(host: str) -> bool:
    import ipaddress, socket
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    for i in infos:
        ip = ipaddress.ip_address(i[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return True


def load_image_source(src: str):
    """MCP/API girdisi → RGB uint8. Kabul edilenler: http(s) URL, data:image/...;base64 URI, ham base64 ve
    (yalnız yerel çalışmada) dosya yolu. Space'te dosya yolu ve iç ağ adresleri reddedilir."""
    import base64, urllib.parse, urllib.request
    s = (src or "").strip()
    if not s:
        raise AnalyzeError("Görüntü verilmedi. Bir http(s) adresi, data URI ya da base64 veri gönderin.")
    if s.startswith("data:"):
        try:
            buf = base64.b64decode(s.split(",", 1)[1], validate=False)
        except (IndexError, ValueError):
            raise AnalyzeError("data URI çözülemedi. Biçim: data:image/png;base64,<veri>.")
        return _decode(buf)
    if re.match(r"^https?://", s, re.I):
        host = urllib.parse.urlsplit(s).hostname or ""
        if IN_SPACE and not _public_host(host):
            raise AnalyzeError("Bu adres herkese açık bir sunucuya çözülmüyor. Herkese açık bir http(s) adresi gönderin.")
        req = urllib.request.Request(s, headers={"User-Agent": "ai515-analyze/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 — şema yukarıda http(s) ile sınırlandı
                buf = r.read(ANALYZE_MAX_BYTES + 1)
        except Exception as e:
            raise AnalyzeError(f"Görüntü indirilemedi ({type(e).__name__}). Adresin doğrudan görüntü dosyasına gittiğini doğrulayın.")
        return _decode(buf)
    if not IN_SPACE:
        p = Path(s[7:] if s.lower().startswith("file://") else s)
        if p.is_file():
            return _decode(p.read_bytes())
    if len(s) > 256 and re.fullmatch(r"[A-Za-z0-9+/=\s]+", s):
        try:
            return _decode(base64.b64decode(s))
        except ValueError:
            pass
    raise AnalyzeError("Görüntü kaynağı anlaşılamadı. Bir http(s) adresi, data URI ya da base64 veri gönderin"
                       + ("." if IN_SPACE else " (yerelde dosya yolu da kabul edilir)."))


def analyze_document(image: str, profile: str = "standart", include_overlay: bool = False) -> str:
    """Analyze a document image (receipt, invoice, form) for AI-generated forgery and report the result as JSON.

    Runs an ensemble of forgery localizers trained on AIForge-Doc and returns a verdict with the suspicious regions.
    Verdict values: "SAHTE" (forged), "GERÇEK" (genuine), "BELİRSİZ" (models disagree). Result text is in Turkish.

    Args:
        image: The document image as an http(s) URL, a data:image/...;base64 URI, or raw base64 (PNG or JPG). When the server runs locally, an absolute file path is also accepted.
        profile: "standart" (3 models: box detector, U-Net segmenter, ResNet-18 patch classifier) or "hizli" (box detector only).
        include_overlay: If true, the result also carries "bindirme_jpeg_base64": the image with the suspicious regions marked and numbered (JPEG, longest side at most 768 px). Large; request it only when the marked image is needed.

    Returns:
        A JSON object (as text) with: karar (verdict), guven (confidence: yüksek/orta/düşük), ozet (summary), modeller (per-model score, calibrated threshold, decision and validation TPR/FPR), bolgeler (suspicious regions as pixel boxes x0,y0,x1,y1 with score), uyarilar (warnings), kapsam (scope and limitations), boyut (analyzed size) and dosyalar (server-side paths of the report files). On invalid input: {"hata": "<reason and how to fix>"}.
    """
    try:
        result, views = analyze_image(load_image_source(image), profile)
    except AnalyzeError as e:
        return json.dumps({"hata": str(e)}, ensure_ascii=False)
    result["dosyalar"] = write_analysis_files(result, views)
    if include_overlay:
        import base64
        ov = views["bindirme"]; s = 768 / max(ov.shape[:2])
        if s < 1:
            ov = cv2.resize(ov, (max(1, round(ov.shape[1] * s)), max(1, round(ov.shape[0] * s))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(ov, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            result["bindirme_jpeg_base64"] = base64.b64encode(buf.tobytes()).decode("ascii")
    return json.dumps(result, ensure_ascii=False)
