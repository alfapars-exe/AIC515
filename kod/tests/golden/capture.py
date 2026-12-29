"""golden.capture — uygulamanın gözlenebilir davranışını kaydeder (refactor öncesi/sonrası karşılaştırma için).

    python kod/tests/golden/capture.py <koşu adı> [--api old|new] [--app <app klasörü>] [--only ui,ops,...]

Çıktı: <VIZE_ROOT>/_backup/golden/<koşu adı>/{<bölüm>.json, maps.npz}. Veri seti erişim koşullu olduğundan çıktılar
depo DIŞINDA tutulur; yalnız bu betikler sürümlenir. Karşılaştırma: compare.py.
"""
from __future__ import annotations

import argparse
import faulthandler
import importlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

if os.environ.get("GOLDEN_TRACE"):
    faulthandler.dump_traceback_later(int(os.environ["GOLDEN_TRACE"]), exit=True)

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
KOD = HERE.parents[1]
os.environ.setdefault("USERNAME", "user")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("VIZE_ROOT", str(KOD.parent))

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--api", default="old", choices=["old", "new"])
ap.add_argument("--app", default=str(KOD / "app"))
ap.add_argument("--only", default="")
args = ap.parse_args()

ROOT = Path(os.environ["VIZE_ROOT"])
OUT = ROOT / "_backup" / "golden" / args.run
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, args.app)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from serialize import to_json  # noqa: E402

A = importlib.import_module("app") if args.api == "old" else importlib.import_module("lab_api").load()
print("uygulama:", args.app, "| api:", args.api, flush=True)

SECTIONS, MAPS = {}, {}
PROFILES = list(A.ANALYZE_PROFILES)


def section(fn):
    SECTIONS[fn.__name__] = fn
    return fn


def seed():
    random.seed(0); np.random.seed(0); cv2.setRNGSeed(0)
    import torch
    torch.manual_seed(0)


def call(fn, *a, **k):
    """Çağrının sonucu ya da hata türü + mesajı (hata metinleri de sözleşmenin parçasıdır)."""
    seed()
    try:
        r = fn(*a, **k)
        if hasattr(r, "__next__"):
            r = list(r)
        return to_json(r)
    except Exception as e:  # noqa: BLE001
        return {"__error__": getattr(e, "message", None) or str(e)}


def pick_keys():
    """Boyuta göre belirlenmiş sabit örnekler: eşli/işaretçili, eşli/işaretçisiz, eşsiz; iki bölümden."""
    df = A.dataset_index()
    df = df[df["megapixels"].astype(float).between(0.3, 2.0)]
    keys = []
    for split in ("testing", "training"):
        d = df[df["split"].eq(split)]
        for m in (d.has_pair & d.has_marker, d.has_pair & ~d.has_marker, ~d.has_pair):
            for k in sorted(d[m].index)[:40]:
                if A.sample_exists(k):
                    keys.append(k); break
    return keys


KEYS = pick_keys()
print("örnekler:", KEYS, flush=True)
SMALL = min(KEYS, key=lambda k: float(A.dataset_index().loc[k, "megapixels"]) if A.dataset_index().loc[k, "has_pair"] else 99.0)
SHA_NOTE = {"keys": KEYS, "small": SMALL}


def models():
    """Aileleri kapsayan küçük küme."""
    u = list(A._DEF_UNETS)
    for part in ("dlv3p", "rgbfreq", "convnext"):
        u += [n for n in A._UNETS if part in n and n not in u][:1]
    return u, list(A._DEF_RESNET) + [n for n in A._RESNETS if "probe" in n][:1]


@section
def catalog():
    names = list(A._UNETS) + list(A._RESNETS)
    return dict(sel=SHA_NOTE, unets=A._UNETS, resnets=A._RESNETS, def_unets=A._DEF_UNETS, def_resnet=A._DEF_RESNET,
                labels={n: A.friendly(n) for n in names},
                tau={n: [A.default_tau(n, "bbox"), A.default_tau(n, "pixel_eps8_morph"), *A.image_threshold(n)] for n in A._UNETS},
                index_n=len(A.dataset_index()), label0=[A.dataset_index().loc[k, "label"] for k in KEYS],
                filters=[len(A.filter_index("test (testing)")), len(A.filter_index(marker="var")), len(A.filter_index(pair_only=True, max_mp=3))],
                input_types=A.INPUT_TYPES, degradations=A.DEGRADATIONS, categories={c: list(v) for c, v in A.OPS.items()},
                presets=to_json(A.PRESETS), results=A.results_markdown())


@section
def ui():
    """Gradio yüzeyi: bileşenler sırayla + olay bağları + API bilgisi."""
    def surface(demo):
        cfg = demo.config
        by = {c["id"]: c for c in cfg["components"]}

        def nm(i):
            p = by[i]["props"] if i in by else {}
            return [by[i]["type"] if i in by else "?", p.get("label"), p.get("elem_id")]
        comps = []
        for c in cfg["components"]:
            p = {k: v for k, v in c["props"].items() if k in ("label", "elem_id", "value", "choices", "minimum", "maximum", "step", "visible",
                                                                    "interactive", "multiselect", "info", "placeholder", "headers", "open",
                                                                    "variant", "elem_classes", "columns", "height", "scale", "lines")}
            comps.append([c["type"], to_json(p)])
        deps = []
        for d in cfg["dependencies"]:
            deps.append(dict(api_name=d.get("api_name"), targets=[[nm(t[0]) if t[0] is not None else None, t[1]] for t in d["targets"]],
                             inputs=[nm(i) for i in d["inputs"]], outputs=[nm(i) for i in d["outputs"]],
                             queue=d.get("queue"), show_progress=d.get("show_progress"), js=bool(d.get("js")),
                             trigger_mode=d.get("trigger_mode"), concurrency_id=bool(d.get("concurrency_id"))))
        return dict(components=comps, dependencies=deps, api=to_json(demo.get_api_info()))
    out = dict(lab=surface(A.demo))
    return out


@section
def maps():
    """Tüm modeller × örnekler: 8 bit olasılık haritaları, kutular, patch skorları."""
    out = {}
    for i, k in enumerate(KEYS):
        img = A.load_dataset_sample(k)[0]
        us, rs = (A._UNETS, A._RESNETS) if i == 0 else models()
        seed()
        res = A.gpu_infer(list(us), list(rs), [img], 112)[0]
        for n, (hm, info) in res.items():
            MAPS[f"{k}|{n}"] = np.round(np.asarray(hm) * 255).astype(np.uint8)
            out[f"{k}|{n}"] = to_json({a: b for a, b in info.items()})
    return out


@section
def ops():
    forged, mask, auth, _ = A.load_dataset_sample(SMALL)
    bb = A.bbox_of(mask)
    h, w = forged.shape[:2]
    y0 = int(np.clip((bb[1] + bb[3]) // 2 - 160, 0, max(0, h - 320))); x0 = int(np.clip((bb[0] + bb[2]) // 2 - 200, 0, max(0, w - 400)))
    im, au = forged[y0:y0 + 320, x0:x0 + 400].copy(), auth[y0:y0 + 320, x0:x0 + 400].copy()
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    out = {}
    for cat, d in A.OPS.items():
        for name, spec in d.items():
            p = [x[5] for x in spec["params"]] + [0] * (3 - len(spec["params"]))
            for mode in (spec["modes"] or [None]):
                for tag, src in (("rgb", im), ("gri", gray)):
                    out[f"{cat}|{name}|{mode}|{tag}"] = call(A.run_op, src, cat, name, *p, mode, au)
            out[f"spec|{cat}|{name}"] = to_json(dict(params=spec["params"], modes=spec["modes"], doc=spec["doc"]))
            out[f"upd|{cat}|{name}"] = call(A.param_updates, cat, name)
    for pre in A.PRESETS:
        out[f"preset|{pre}"] = call(A.apply_preset, im, pre, au)
    out["none"] = call(A.run_op, None, list(A.OPS)[0], list(A.OPS[list(A.OPS)[0]])[0], 0, 0, 0, None, None)
    for t in A.INPUT_TYPES:
        out[f"input|{t}"] = call(A.build_input, forged, auth, t)
        out[f"input_noauth|{t}"] = call(A.build_input, forged, None, t)
    for g in A.DEGRADATIONS:
        out[f"degrade|{g}"] = call(A.degrade, forged, g)
    return out


@section
def tabs():
    """Sekme işleyicileri: U-Net, ResNet, işaretçi, öznitelik, önizleme."""
    out = {}
    us, rs = models()
    for k in KEYS[:3]:
        f, m, a, _ = A.load_dataset_sample(k)
        for n in us[:4]:
            for gt in ("bbox (resmî)", "piksel-değişim"):
                out[f"unet|{k}|{n}|{gt}"] = call(A.run_unet, f, f, m, a, n, "Orijinal görüntü", 0.5, False, 0, gt)
        out[f"unet_otsu|{k}"] = call(A.run_unet, f, f, m, a, us[0], "Pipeline çıktısı", 0.5, True, 3, "bbox")
        for n in rs:
            out[f"resnet|{k}|{n}"] = call(A.run_resnet, f, f, m, n, "Orijinal görüntü", 112)
        out[f"green|{k}"] = call(A.run_green, f, m, a)
        out[f"feat|{k}"] = call(A.classical_features, f, m)
        out[f"sim_preview|{k}"] = call(A.sim_preview, k)
        out[f"on_sample|{k}"] = call(A.on_sample, k)
        out[f"on_upload|{k}"] = call(A.on_upload, f, m, a)
    f, m, a, _ = A.load_dataset_sample(SMALL)
    c, o = list(A.OPS)[1], None
    o = list(A.OPS[c])[0]
    out["preview"] = call(A.preview, f, c, o, 1, 1, 1, None, a)
    seed()
    st = A.apply_step(f, f, [], c, o, 1, 1, 1, None, a)
    out["apply"] = to_json(st)
    out["undo"] = call(A.undo, f, st[2], a)
    out["reset"] = call(A.reset, f)
    out["compare_unet"] = call(A.compare_unet, f, st[0], m, a, us[0], 0.5, False, 0, "bbox", st[2])
    out["compare_unet_bos"] = call(A.compare_unet, f, f, m, a, us[0], 0.5, False, 0, "bbox", [])
    out["filter"] = call(A.sim_filter, "test (testing)", "hepsi", "Gemini", "hepsi", True, "var", 10)
    out["preview_yok"] = [call(A.sim_preview, ""), call(A.sim_preview, "testing:999999999")]
    out["hatalar"] = [call(A.run_unet, None, None, None, None, us[0], "Orijinal görüntü", .5, False, 0, "bbox"),
                      call(A.run_resnet, None, None, None, rs[0], "Orijinal görüntü", 112), call(A.run_green, None, None, None),
                      call(A.classical_features, None, None), call(A.sim_to_tabs, None), call(A.apply_preset, None, "x", None)]
    return out


@section
def simulate():
    out = {}
    us, rs = models()
    paired, nopair = SMALL, KEYS[2]
    c = list(A.OPS)[1]
    steps = [dict(cat=c, name=list(A.OPS[c])[0], info="", p=[1, 1, 1], mode=None)]

    def run(tag, *a):
        out[tag] = call(A.simulate, *a)
    for t in A.INPUT_TYPES:
        run(f"girdi|{t}", paired, t, A.DEGRADATIONS[0], False, [], us[:4], rs[:1], 112)
    for g in A.DEGRADATIONS[1:]:
        run(f"bozulma|{g}", paired, A.INPUT_TYPES[0], g, False, [], us[:1], rs[:1], 112)
    run("pipeline", paired, A.INPUT_TYPES[0], A.DEGRADATIONS[0], True, steps, us[:1], [], 112)
    run("essiz", nopair, A.INPUT_TYPES[0], A.DEGRADATIONS[0], False, [], us, rs, 112)
    run("essiz_senaryo", nopair, A.INPUT_TYPES[1], A.DEGRADATIONS[0], False, [], us[:1], [], 112)
    run("bos", "", A.INPUT_TYPES[0], A.DEGRADATIONS[0], False, [], us[:1], [], 112)
    run("yok", "testing:x", A.INPUT_TYPES[0], A.DEGRADATIONS[0], False, [], us[:1], [], 112)
    run("modelsiz", paired, A.INPUT_TYPES[0], A.DEGRADATIONS[0], False, [], [], [], 112)
    return out


@section
def batch():
    us, rs = models()
    split = "test (testing)"
    out = {}
    for i, mode in enumerate(A.BATCH_MODES):
        out[mode] = call(A.batch_test, split, "hepsi", "hepsi", "hepsi", "hepsi", 6, 7, mode, A.DEGRADATIONS[0], us[:2] + us[3:4], rs[:1], 2.0)
    out["jpeg"] = call(A.batch_test, split, "hepsi", "hepsi", "hepsi", "hepsi", 4, 7, A.BATCH_MODES[0], A.DEGRADATIONS[1], us[:1], [], 2.0)
    out["modelsiz"] = call(A.batch_test, split, "hepsi", "hepsi", "hepsi", "hepsi", 4, 7, A.BATCH_MODES[0], A.DEGRADATIONS[0], [], [], 2.0)
    return out


@section
def analyze():
    out = {}
    for k in KEYS:
        f, _, a, _ = A.load_dataset_sample(k)
        for tag, im in (("sahte", f), ("authentic", a)):
            if im is None:
                continue
            for prof in PROFILES:
                out[f"{k}|{tag}|{prof}"] = call(A.analyze_image, im, prof)
    p = str(A.sample_files(SMALL)[0])
    for ov in (False, True):
        out[f"mcp|{ov}"] = call(A.analyze_document, p, PROFILES[0], ov)
    for bad in ("", "http://127.0.0.1/x.png", "file:///c:/x.png", "data:image/png;base64,AAAA", "http://169.254.169.254/"):
        out[f"mcp_hata|{bad}"] = call(A.analyze_document, bad, PROFILES[0], False)
    out["profil_hata"] = call(A.analyze_image, A.load_dataset_sample(SMALL)[0], "yok")
    return out


@section
def xai():
    out = {}
    f, m, a, _ = A.load_dataset_sample(SMALL)
    us = [n for n in A._DEF_UNETS if not n.startswith("YOLO/")][:1] + [n for n in A._UNETS if n.startswith("YOLO/")][:1]
    rs = list(A._DEF_RESNET)
    seed()
    df, md, st = A.xai_predict(A.XAI_SOURCES[0], us, rs, f, f, m, a, None, None, None, None)
    out["predict"] = to_json([df, md])
    out["predict_yok"] = call(A.xai_predict, A.XAI_SOURCES[0], us, rs, None, None, None, None, None, None, None, None)
    for i, t in enumerate(A.XAI_TARGETS):
        out[f"run|{t}"] = call(A.xai_run, st, t, 1, A.XAI_METHODS[0], A.XAI_REFS[0], 100)
    for r in A.XAI_REFS[1:]:
        out[f"ref|{r}"] = call(A.xai_run, st, A.XAI_TARGETS[4], 1, A.XAI_METHODS[0], r, 100)
    out["gradient"] = call(A.xai_run, st, A.XAI_TARGETS[4], 1, A.XAI_METHODS[1], A.XAI_REFS[2], 100)
    out["compare"] = call(A.xai_compare, st, A.XAI_METHODS[0], A.XAI_REFS[0], 100)
    return out


@section
def filters():
    XF = A.XF if args.api == "new" else importlib.import_module("xai_filters")
    f, m, _, _ = A.load_dataset_sample(SMALL)
    specs = XF.discover_models(ROOT / "models", ROOT / "phase3_yolo" / "runs")
    out = {"specs": [[s.key, s.label, s.kind] for s in specs]}
    by = {s.key: s for s in specs}
    keys = [k for k in ("PHASE2/unet_bbox_s42", "PHASE1/unet_rgbfreq_best", "PHASE1/resnet18_ft_best", "PHASE2/dlv3p_bbox_s42") if k in by]
    keys += [k for k in by if k.startswith("YOLO")][:1]
    for k in keys:
        for mode in XF.REGION_MODES:
            seed()
            an = XF.run_analysis(by[k], f, m, mode, 384, "CPU", 6)
            d = [to_json(XF.layers_df(an)), to_json(XF.verify_md(an))]
            for L in an.layers:
                d.append([L.name, to_json(L.weight), to_json(L.stages), XF.verify_ok(L)])
            L = an.layers[0]; st = list(L.stages)[-1]
            d.append(to_json([XF.arch_md(XF.load_model(by[k])), XF.layer_md(an, L), XF.filter_md(an, L, 0), XF.stats_df(an, L, st),
                              XF.fig_kernel_grid(L), XF.fig_pairs(an, L, st, 0, XF.NORMS[0]), XF.fig_top_filters(an, L, st, XF.NORMS[0]),
                              XF.fig_compare(an, L, 0, st, XF.NORMS[1]), XF.fig_kernel_detail(an, L, 0)]))
            out[f"{k}|{mode}"] = d
    return out


only = [s for s in args.only.split(",") if s]
bad = []
for name, fn in SECTIONS.items():
    if only and name not in only:
        continue
    t = time.time()
    try:
        r = fn()
    except Exception:  # noqa: BLE001
        bad.append(name); traceback.print_exc(); continue
    (OUT / f"{name}.json").write_text(json.dumps(r, ensure_ascii=False, indent=0, default=str), encoding="utf-8")
    print(f"[{name}] {time.time() - t:.0f} s", flush=True)
if MAPS:
    np.savez_compressed(OUT / "maps.npz", **{k.replace("/", "\\"): v for k, v in MAPS.items()})
print("HATALI BÖLÜMLER:" if bad else "TAMAM", bad, flush=True)
sys.stdout.flush()
os._exit(1 if bad else 0)
