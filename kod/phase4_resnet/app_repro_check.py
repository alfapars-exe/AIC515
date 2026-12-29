# Uygulama (kod/app) ResNet kararının Faz 4 boru hattıyla aynı olduğunu doğrular: 20 val sahte + 20 authentic.
# Kayıtlı skorlar GPU + bf16 ile üretildi; CPU (fp32) koşusunda skor farkı büyür (kontrolü GPU'da koşun).
import os, sys, json
os.environ.setdefault("USERNAME", "user")
HERE = os.path.dirname(os.path.abspath(__file__)); KOD = os.path.dirname(HERE)   # kod/phase4_resnet, kod çatısı
sys.path.insert(0, os.path.join(KOD, "app")); sys.path.insert(0, HERE)
import numpy as np
import p4common as P
from appcore.container import build_container
from appcore.ui.state import ModelChoices
D = P.D
C = build_container()   # arayüz kurulmaz; modeller ilk kullanımda yüklenir
choices = ModelChoices.build(C.catalog, C.store)   # çıkarımdan ÖNCE: sonrasında yalnız yüklenmiş modeller listelenir
out = {}
for stem in ("resnet18_ft_full_s42", "resnet18_ft_full_mr_s42", "resnet18_ft_best"):
    name = ("PHASE1/" if stem.endswith("_best") else "PHASE4/") + stem
    tab = D.split_table("val").iloc[:20]
    diffs, agree, n = [], 0, 0
    for kind in ("val_forged", "val_auth"):
        z = np.load(P.PRED / stem / f"{kind}.npz"); ids = [str(i) for i in z["ids"]]; off = z["offsets"]
        ref = {i: float(z["scores"][off[k]:off[k + 1]].max()) for k, i in enumerate(ids)}
        for i, r in tab.iterrows():
            img = D.read_rgb(D.img_path(i, "train") if kind == "val_forged" else D.auth_path(r["pair_name"], "train"))
            pred = C.engine.predict([], [name], [img], 112)[0][name]
            d = C.policy.for_patches(name, pred.scores)
            assert d.calibrated, name
            diffs.append(abs(d.score - ref[i])); agree += int(d.forged == (ref[i] >= d.threshold)); n += 1
    out[name] = dict(friendly=C.catalog.label(name), thr=d.threshold, n=n, max_abs_diff=float(max(diffs)), mean_abs_diff=float(np.mean(diffs)), decisions_agree=agree)
out["_def_resnet"] = choices.default_classifiers; out["_resnets"] = choices.classifiers
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(P.RES / "app_repro_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
