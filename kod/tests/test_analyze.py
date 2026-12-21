"""test_analyze.py — ürün çekirdeği (appcore/analyze.py) ve ürün sayfası yardımcıları (appcore/product.py).

Veri setinden N sahte + N authentic eş üzerinde: sonuç şeması, karar, bölge–GT kesişimi; hatalı girdiler; MCP/API
işlevi (dosya yolu, data URI, geçersiz kaynak); rapor dosyaları. Araştırma arayüzü (appcore.ui) yüklenmez.

Kullanım (proje kökü):  python kod/tests/test_analyze.py        ($env:AI515_ANALYZE_N, varsayılan 6)
Çıkış kodu: başarısız kontrol sayısı (0 = tümü geçti)."""
from __future__ import annotations
import base64, json, os, sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

KOD = next(p for p in Path(__file__).resolve().parents if (p / "_paths.py").is_file())
sys.path.insert(0, str(KOD / "app"))

import numpy as np  # noqa: E402
import cv2  # noqa: E402
from appcore import analyze as A  # noqa: E402
from appcore import product as P  # noqa: E402
from appcore.config import DATA  # noqa: E402

N = int(os.environ.get("AI515_ANALYZE_N", "6"))
FAIL, TOTAL = [], 0


def check(ok, msg):
    global TOTAL
    TOTAL += 1
    if not ok:
        FAIL.append(msg)
    print(("  ok   " if ok else "  HATA ") + msg, flush=True)


KEYS = {"karar", "guven", "ozet", "sahte_oyu", "model_sayisi", "profil", "modeller", "bolgeler", "uyarilar", "kapsam", "boyut", "cihaz", "sure_s", "zaman"}
T = DATA / "TestingSet"
forged = sorted((T / "images").glob("*.png"))[:N]
check(len(forged) == N, f"test kümesinde {N} sahte görüntü bulundu ({T})")
check(len(A.analyze_models("standart")) == 3 and len(A.analyze_models("hizli")) == 1, "profil modelleri: standart 3 · hızlı 1")

print("— sahte görüntüler")
n_forged_ok, n_hit = 0, 0
for p in forged:
    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    r, v = A.analyze_image(img)
    check(KEYS <= set(r) and r["karar"] in ("SAHTE", "GERÇEK", "BELİRSİZ") and r["guven"] in ("yüksek", "orta", "düşük"), f"{p.name}: şema")
    check(json.loads(json.dumps(r, ensure_ascii=False)) == r, f"{p.name}: JSON'a yazılabilir")
    check(r["sahte_oyu"] == sum(m["karar"] == "SAHTE" for m in r["modeller"]) and all((m["skor"] >= m["esik"]) == (m["karar"] == "SAHTE") for m in r["modeller"]),
          f"{p.name}: oylar skor ve eşikle tutarlı")
    check(v["bindirme"].shape == v["girdi"].shape == img.shape, f"{p.name}: bindirme boyutu")
    n_forged_ok += r["karar"] == "SAHTE"
    m = cv2.imread(str(T / "masks" / p.name), cv2.IMREAD_GRAYSCALE)
    if m is not None and r["bolgeler"]:
        b = r["bolgeler"][0]
        n_hit += bool((m[b["y0"]:b["y1"], b["x0"]:b["x1"]] > 127).any())
check(n_forged_ok >= N - 1, f"sahte görüntülerde karar SAHTE: {n_forged_ok}/{N} (en az {N - 1})")
check(n_hit >= N - 1, f"1 numaralı bölge GT kutusuyla kesişiyor: {n_hit}/{N} (en az {N - 1})")

print("— authentic görüntüler")
auth = sorted((T / "authentic").glob("*.png"))[:N]
n_auth_ok = 0
for p in auth:
    r, _ = A.analyze_image(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
    n_auth_ok += r["karar"] != "SAHTE"
    print(f"  bilgi {p.name}: {r['karar']} ({r['sahte_oyu']}/{r['model_sayisi']})", flush=True)
check(n_auth_ok >= max(1, N - 2), f"authentic görüntülerde SAHTE denmedi: {n_auth_ok}/{len(auth)} (en az {max(1, N - 2)})")

print("— girdi biçimleri ve hatalar")
base = cv2.cvtColor(cv2.imread(str(forged[0])), cv2.COLOR_BGR2RGB)
for name, x in (("gri seviye", cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)), ("RGBA", np.dstack([base, np.full(base.shape[:2], 255, np.uint8)])),
                ("float [0,1]", base.astype(np.float32) / 255.0)):
    r, _ = A.analyze_image(x, "hizli")
    check(r["model_sayisi"] == 1 and r["boyut"]["genislik"] == base.shape[1], f"{name}: kabul edildi ({r['karar']})")
big = cv2.resize(base, (5000, 3000), interpolation=cv2.INTER_NEAREST)
r, v = A.analyze_image(big, "hizli")
check(max(v["girdi"].shape[:2]) == A.ANALYZE_MAX_SIDE and any("küçültüldü" in u for u in r["uyarilar"]), "5000 px girdi küçültüldü ve uyarı verildi")
for name, x in (("None", None), ("boş dizi", np.zeros((0, 0, 3), np.uint8)), ("10×10", np.zeros((10, 10, 3), np.uint8)), ("5 kanal", np.zeros((100, 100, 5), np.uint8))):
    try:
        A.analyze_image(x); check(False, f"{name}: hata bekleniyordu")
    except A.AnalyzeError as e:
        check(len(str(e)) > 20, f"{name}: {e}")
try:
    A.analyze_image(base, "yok"); check(False, "bilinmeyen profil: hata bekleniyordu")
except A.AnalyzeError as e:
    check("standart" in str(e), f"bilinmeyen profil: {e}")

print("— MCP / API işlevi")
j = json.loads(A.analyze_document(str(forged[0])))
check(j.get("karar") in ("SAHTE", "GERÇEK", "BELİRSİZ") and "bindirme_jpeg_base64" not in j, "dosya yolu → JSON sonuç (bindirme istenmedi)")
check(len(j["dosyalar"]) == 4 and all(Path(f).is_file() and Path(f).stat().st_size > 0 for f in j["dosyalar"]), "rapor dosyaları yazıldı (MD, JSON, 2 PNG)")
uri = "data:image/png;base64," + base64.b64encode(forged[0].read_bytes()).decode()
j2 = json.loads(A.analyze_document(uri, "hizli", True))
ov = cv2.imdecode(np.frombuffer(base64.b64decode(j2.get("bindirme_jpeg_base64", "")), np.uint8), cv2.IMREAD_COLOR)
check(j2.get("karar") == json.loads(A.analyze_document(str(forged[0]), "hizli"))["karar"] and ov is not None and max(ov.shape[:2]) <= 768,
      "data URI → aynı karar; bindirme JPEG çözülüyor (≤ 768 px)")
for name, src in (("boş", ""), ("anlamsız metin", "bu-bir-goruntu-degil"), ("bozuk data URI", "data:image/png;base64,AAAA"), ("olmayan dosya", r"C:\yok\yok.png")):
    j3 = json.loads(A.analyze_document(src))
    check(set(j3) == {"hata"} and len(j3["hata"]) > 20, f"{name}: {j3.get('hata')}")

print("— ürün sayfası yardımcıları")
r, v = A.analyze_image(base)
h = P.verdict_html(r)
check('role="status"' in h and r["karar"] in h and "<svg" in h, "karar kartı: durum rolü, metin ve simge birlikte")
reg, mod = P._tables(r)
check(list(reg.columns) == P.REGION_COLS and list(mod.columns) == P.MODEL_COLS and len(mod) == r["model_sayisi"], "tablolar")
check("<script" not in P.notes_html({"uyarilar": ["<script>x</script>"], "kapsam": "k"}), "uyarı metni HTML'den kaçırılıyor")

print(f"\n{TOTAL - len(FAIL)}/{TOTAL} kontrol geçti" + ("" if not FAIL else "\nBAŞARISIZ:\n  " + "\n  ".join(FAIL)))
sys.exit(len(FAIL))
