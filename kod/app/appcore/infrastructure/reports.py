"""infrastructure.reports — indirilebilir rapor dosyaları (geçici klasöre yazılır)."""
from __future__ import annotations

import datetime
import json
import tempfile
from pathlib import Path

import cv2


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _outdir(prefix) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))


def _write_rgb(path, img):
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def _write_json(path, obj, **kw):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, **kw), encoding="utf-8")


def _records(df):
    return json.loads(df.to_json(orient="records", force_ascii=False))


class ReportWriter:
    def __init__(self, compute):
        self._compute = compute

    def simulation(self, key, meta, scenario, degradation, steps, table, zoom, verdict) -> list[str]:
        d = _outdir("ai515_sim_")
        stem = key.replace(":", "_")
        rep = dict(zaman=now(), ornek=meta, girdi=scenario, bozulma=degradation, on_isleme=[f"{s['name']} — {s['info']}" for s in (steps or [])],
                   cihaz=self._compute.device, zero_gpu=self._compute.zero_gpu, metrikler=_records(table), yorum=verdict)
        md = [f"# Simülasyon raporu — {key}", "", f"- Zaman: {rep['zaman']}", f"- Girdi senaryosu: {scenario}", f"- Bozulma: {degradation}",
              f"- Ön işleme: {', '.join(rep['on_isleme']) or 'yok'}", "", verdict, "", table.to_markdown(index=False, floatfmt=".3f"), "",
              f"![yakın plan]({stem}_yakin_plan.png)"]
        files = [d / f"{stem}_{n}" for n in ("rapor.md", "rapor.json", "metrikler.csv", "yakin_plan.png")]
        files[0].write_text("\n".join(md), encoding="utf-8")
        _write_json(files[1], rep, default=str)
        table.to_csv(files[2], index=False)
        _write_rgb(files[3], zoom)
        return [str(f) for f in files]

    def batch(self, config, per, summary, figure) -> list[str]:
        d = _outdir("ai515_batch_")
        files = [d / n for n in ("toplu_test_ozet.csv", "toplu_test_ornek_bazinda.csv", "toplu_test.json", "toplu_test_grafik.png")]
        summary.to_csv(files[0], index=False)
        per.to_csv(files[1], index=False)
        _write_json(files[2], dict(zaman=now(), **config, ozet=_records(summary)))
        figure.savefig(files[3], dpi=120)
        return [str(f) for f in files]

    def analysis(self, result: dict, views: dict) -> list[str]:
        """[md, json, bindirme png, ısı haritası png] yolları."""
        d = _outdir("ai515_analiz_")
        files = [d / "analiz_rapor.md", d / "analiz_sonuc.json"]
        files[0].write_text(analysis_markdown(result), encoding="utf-8")
        _write_json(files[1], result)
        for key, fn in (("bindirme", "analiz_bindirme.png"), ("isi", "analiz_isi_haritasi.png")):
            if views.get(key) is not None:
                _write_rgb(d / fn, views[key]); files.append(d / fn)
        return [str(f) for f in files]


def analysis_markdown(result: dict) -> str:
    L = ["# Belge analiz raporu", "", f"- Zaman: {result['zaman']}", f"- Karar: **{result['karar']}** (güven: {result['guven']})",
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
