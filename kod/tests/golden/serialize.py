"""golden.serialize — uygulama çıktılarını karşılaştırılabilir JSON'a çevirir (zaman, geçici yol ve süre alanları ayıklanır)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_RX = [
    (re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(:\d\d)?"), "<zaman>"),
    (re.compile(r"\b\d{8}[-_]\d{6}\b"), "<zaman>"),
    (re.compile(r"(?i)[a-z]:[\\/][^\s`'\"|)]*"), "<yol>"),
    (re.compile(r"\b\d+[.,]\d+ ?(s|sn|ms)\b"), "<sure>"),
    (re.compile(r"\(\d+[.,]?\d*\s*(s|sn|ms|saniye)\)"), "(<sure>)"),
]
_TIME_COL = re.compile(r"(?i)süre|\bsec\b|\bms\b|saniye|zaman|tepe|gpu_mb|time|elapsed")
_SKIP_KEY = re.compile(r"(?i)^(sec|elapsed|zaman|sure.*|süre.*|seconds|time|peak_gpu_mb|token|request_id|islem_suresi.*)$")


def text(s: str) -> str:
    for rx, rep in _RX:
        s = rx.sub(rep, s)
    return s


def array(a: np.ndarray) -> dict:
    a = np.asarray(a)
    out = {"__nd__": list(a.shape), "dtype": str(a.dtype)}
    if a.size == 0:
        return out
    c = np.ascontiguousarray(a)
    out["sha"] = hashlib.sha1(c.tobytes()).hexdigest()[:16]
    if a.dtype.kind in "fiub":
        f = a.astype(np.float64)
        out["mean"], out["std"] = float(np.nanmean(f)), float(np.nanstd(f))
        out["min"], out["max"] = float(np.nanmin(f)), float(np.nanmax(f))
        if a.ndim in (2, 3) and min(a.shape[:2]) >= 8 and (a.ndim == 2 or a.shape[2] <= 8):
            g = f if a.ndim == 2 else f.mean(axis=2)
            out["thumb"] = np.round(cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA), 4).tolist()
    return out


def _component(c) -> dict:
    keys = ("choices", "value", "visible", "label", "minimum", "maximum", "step", "interactive", "elem_id", "info", "open", "multiselect")
    d = {"__component__": type(c).__name__}
    for k in keys:
        if hasattr(c, k):
            v = getattr(c, k)
            if k == "choices" and isinstance(v, (list, tuple)) and len(v) > 200:
                v = {"n": len(v), "sha": hashlib.sha1(repr(v).encode()).hexdigest()[:16]}
            d[k] = to_json(v)
    return d


def _file(p: Path):
    """Dosya çıktısı: ad (zamansız) + metin/CSV/JSON ise içerik."""
    d = {"__file__": text(re.sub(r"\d{6,}", "<n>", p.name)) if not re.search(r"(training|testing)", p.name) else p.name}
    if p.is_file() and p.suffix.lower() == ".csv":
        d["csv"] = to_json(pd.read_csv(p))
    elif p.is_file() and p.suffix.lower() == ".json" and p.stat().st_size < 3_000_000:
        d["json"] = to_json(json.loads(p.read_text(encoding="utf-8")))
    elif p.is_file() and p.suffix.lower() == ".md":
        d["md"] = text(p.read_text(encoding="utf-8"))
    return d


def to_json(o, depth=0):
    if depth > 12:
        return "<derin>"
    if o is None or isinstance(o, (bool, int)):
        return o
    if isinstance(o, (float, np.floating)):
        o = float(o)
        return None if math.isnan(o) else ("inf" if math.isinf(o) else o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (str, Path)):
        s = str(o)
        if len(s) < 400 and "\n" not in s and re.match(r"(?i)[a-z]:[\\/]", s):
            return _file(Path(s))
        return text(s)
    if isinstance(o, np.ndarray):
        return array(o)
    if isinstance(o, pd.DataFrame):
        cols = [str(c) for c in o.columns]
        rows = []
        for r in o.itertuples(index=False):
            rows.append(["<sure>" if _TIME_COL.search(c) or (i and isinstance(r[0], str) and _TIME_COL.search(r[0]))
                         else to_json(v, depth + 1) for i, (c, v) in enumerate(zip(cols, r))])
        return {"__df__": cols, "rows": rows}
    if isinstance(o, dict):
        return {str(k): ("<atlandi>" if _SKIP_KEY.match(str(k)) else to_json(v, depth + 1)) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_json(v, depth + 1) for v in (sorted(o, key=str) if isinstance(o, set) else o)]
    if hasattr(o, "canvas") and hasattr(o, "savefig"):  # matplotlib
        o.canvas.draw()
        return {"__fig__": array(np.asarray(o.canvas.buffer_rgba())[..., :3])}
    if hasattr(o, "get_config") and hasattr(o, "elem_id"):
        return _component(o)
    if dataclasses.is_dataclass(o):
        return {"__dc__": {f.name: ("<atlandi>" if _SKIP_KEY.match(f.name) else to_json(getattr(o, f.name), depth + 1))
                           for f in dataclasses.fields(o)}}
    return f"<{type(o).__name__}>"
