"""golden.compare — iki altın koşuyu karşılaştırır.

    python kod/tests/golden/compare.py <koşu A> <koşu B> [--rel 0] [--abs 0] [--map 0] [--show 15]

Metin, sıra ve yapı birebir olmalı; sayılar |a-b| <= abs + rel*|a| içinde kalmalı. Dizilerde sha farklıysa özet istatistik ve
16x16 küçük resim aynı toleransla karşılaştırılır. Metin içindeki sayılar da toleransa tabidir.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--rel", type=float, default=0.0)
ap.add_argument("--abs", type=float, default=0.0)
ap.add_argument("--map", type=int, default=0, help="8 bit haritada izin verilen en büyük fark")
ap.add_argument("--show", type=int, default=15)
args = ap.parse_args()
BASE = Path(os.environ.get("VIZE_ROOT", Path(__file__).resolve().parents[3])) / "_backup" / "golden"
NUM = re.compile(r"-?\d+(?:[.,]\d+)?(?:e[-+]?\d+)?")
diffs, worst = [], Counter()


def num(path, x, y):
    d = abs(x - y)
    if d > 0:
        sec = path.split("/")[0]
        worst[sec] = max(worst[sec], d / max(1.0, abs(x)))
    if d > args.abs + args.rel * abs(x):
        diffs.append((path, x, y))


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def walk(path, x, y):
    if isnum(x) and isnum(y):
        return num(path, x, y)
    if type(x) is not type(y):
        return diffs.append((path, str(x)[:80], str(y)[:80]))
    if isinstance(x, dict):
        if "__nd__" in x and x.get("sha") == y.get("sha"):
            return None if x["__nd__"] == y.get("__nd__") else diffs.append((path, x["__nd__"], y.get("__nd__")))
        if list(x) != list(y):
            only = [k for k in x if k not in y][:4], [k for k in y if k not in x][:4]
            diffs.append((path + " [anahtarlar]", only[0], only[1] if any(only) else "sıra farklı"))
        for k in x:
            if k in y and k != "sha":
                walk(f"{path}/{k}", x[k], y[k])
        if "__nd__" in x and not (args.rel or args.abs):
            diffs.append((path, "sha " + str(x.get("sha")), y.get("sha")))
        return None
    if isinstance(x, list):
        if len(x) != len(y):
            return diffs.append((path + " [uzunluk]", len(x), len(y)))
        for i, (p, q) in enumerate(zip(x, y)):
            walk(f"{path}/{i}", p, q)
        return None
    if x != y:
        if isinstance(x, str) and NUM.sub("#", x) == NUM.sub("#", y):
            for p, q in zip(NUM.findall(x), NUM.findall(y)):
                if p != q:
                    try:
                        num(path + "~", float(p.replace(",", ".")), float(q.replace(",", ".")))
                    except ValueError:
                        diffs.append((path, p, q))
            return None
        i = next((i for i, (p, q) in enumerate(zip(str(x), str(y))) if p != q), 0)
        diffs.append((path, str(x)[max(0, i - 30):i + 60], str(y)[max(0, i - 30):i + 60]))


a, b = BASE / args.a, BASE / args.b
names = sorted({p.name for p in a.glob("*.json")} | {p.name for p in b.glob("*.json")})
for n in names:
    if not (a / n).exists() or not (b / n).exists():
        print(f"{n:16s} yalnız bir koşuda var — atlandı"); continue
    before = len(diffs)
    walk(n[:-5], json.loads((a / n).read_text(encoding="utf-8")), json.loads((b / n).read_text(encoding="utf-8")))
    k = len(diffs) - before
    print(f"{n:16s} {'AYNI' if not k else str(k) + ' FARK'}  (en büyük sayısal fark {worst.get(n[:-5], 0):.2e})")
if (a / "maps.npz").exists() and (b / "maps.npz").exists():
    A, B = np.load(a / "maps.npz"), np.load(b / "maps.npz")
    if sorted(A.files) != sorted(B.files):
        diffs.append(("maps.npz", len(A.files), len(B.files)))
    mx = 0
    for k in A.files:
        if k in B.files:
            d = int(np.abs(A[k].astype(int) - B[k].astype(int)).max()) if A[k].shape == B[k].shape else 999
            mx = max(mx, d)
            if d > args.map:
                diffs.append((f"maps/{k}", 0, d))
    print(f"maps.npz         {len(A.files)} harita · en büyük fark {mx}/255")
for p, x, y in diffs[:args.show]:
    print(f"  {p}\n     A: {x}\n     B: {y}")
print(f"SONUÇ: {len(diffs)} fark")
sys.exit(1 if diffs else 0)
