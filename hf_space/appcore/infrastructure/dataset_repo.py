"""infrastructure.dataset_repo — AIForge-Doc v1 dizini, filtreleme ve örnek yükleme."""
from __future__ import annotations

import random
from collections import OrderedDict
from functools import cached_property
from pathlib import Path

import cv2
import pandas as pd

from ..domain.entities import Sample

TOOL_SHORT = {"gemini-nano": "Gemini", "qwen-inpaint": "Ideogram"}
SPLIT_DIR = {"training": "TrainingSet", "testing": "TestingSet"}
SPLIT_LABELS = {"eğitim (training)": "training", "test (testing)": "testing"}
CACHE_SIZE = 7
_COLUMNS = ["new_id", "split", "pair_name", "pair_accepted", "pair_same_size", "assigned_tool", "source_dataset", "area_bin", "field_name",
            "original_value", "forged_value", "W", "H", "megapixels", "language", "doc_type"]
_TEXT = ("assigned_tool", "source_dataset", "area_bin", "pair_name", "field_name", "original_value", "forged_value", "language", "doc_type")


def read_rgb(p: Path):
    a = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if a is None:
        raise FileNotFoundError(str(p))
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


class DatasetRepository:
    """ports.SampleRepository. Örnek anahtarı: '<split>:<9 haneli id>'."""

    def __init__(self, settings):
        self._data = settings.dataset
        self._table_dirs = (settings.meta, settings.audit, settings.root / "phase2" / "gt")
        self._exists: dict[str, bool] = {}
        self._cache: OrderedDict[str, Sample] = OrderedDict()

    # ---------------------------------------------------------------- dizin
    def index(self) -> pd.DataFrame:
        return self._index

    @cached_property
    def _index(self) -> pd.DataFrame:
        """samples_forged.csv (+ yeşil işaretçi bayrağı) → örnek dizini."""
        df = self._read_table("samples_forged.csv")
        if df is None:
            df = self._scan_files()
        df = df[[c for c in _COLUMNS if c in df.columns]].copy()
        df["new_id"] = df["new_id"].astype(str).str.zfill(9)
        for c in _TEXT:
            if c not in df.columns:
                df[c] = ""
            df[c] = df[c].fillna("").astype(str)
        for c in ("W", "H"):
            if c not in df.columns:
                df[c] = 0
        if "megapixels" not in df.columns:
            df["megapixels"] = df["W"] * df["H"] / 1e6
        df["has_pair"] = df.get("pair_accepted", pd.Series(False, index=df.index)).astype(str).eq("True")
        df = self._with_marker_flag(df)
        df["tool"] = df["assigned_tool"].map(TOOL_SHORT).fillna(df["assigned_tool"])
        df["key"] = df["split"] + ":" + df["new_id"]
        df["label"] = df.apply(lambda r: f"{r.split}:{r.new_id} · {r.source_dataset} · {r.tool} · alan {r.area_bin} · "
                                         f"{r.megapixels:.1f} MP" + (" · eşli" if r.has_pair else "") + (" · işaretçi" if r.has_marker else ""), axis=1)
        return df.set_index("key", drop=False)

    def _read_table(self, name):
        for d in self._table_dirs:
            if (d / name).exists():
                return pd.read_csv(d / name, dtype={"new_id": str}, low_memory=False)
        return None

    def _scan_files(self):
        rows = [dict(new_id=p.stem, split=split) for split, d in SPLIT_DIR.items() for p in sorted((self._data / d / "images").glob("*.png"))]
        return pd.DataFrame(rows, columns=["new_id", "split"])

    def _with_marker_flag(self, df):
        g = self._read_table("green_marker_all_forged.csv")
        if g is None or "has_marker" not in g.columns:
            return df.assign(has_marker=False)
        g["new_id"] = g["new_id"].astype(str).str.zfill(9)
        df = df.merge(g[["new_id", "split", "has_marker"]], on=["new_id", "split"], how="left")
        df["has_marker"] = df["has_marker"].astype(str).eq("True")
        return df

    def __contains__(self, key) -> bool:
        return key in self._index.index

    def filter(self, split="hepsi", source="hepsi", tool="hepsi", area="hepsi", pair_only=False, marker="hepsi", max_mp=40.0):
        df = self._index
        m = pd.Series(True, index=df.index)
        if split != "hepsi":
            m &= df["split"].eq(SPLIT_LABELS.get(split, split))
        for col, value in (("source_dataset", source), ("tool", tool), ("area_bin", area)):
            if value != "hepsi":
                m &= df[col].eq(value)
        if pair_only:
            m &= df["has_pair"]
        if marker != "hepsi" and marker in ("var", "yok"):
            m &= df["has_marker"] if marker == "var" else ~df["has_marker"]
        if max_mp:
            m &= df["megapixels"].astype(float) <= float(max_mp)
        return df[m]

    def choices(self, df=None, limit=6000):
        """[(etiket, anahtar)]"""
        df = self._index if df is None else df
        return [(r.label, r.key) for r in df.head(limit).itertuples()]

    def pick_random(self, df, tries=60):
        """Dosyası gerçekten bulunan rastgele bir örnek anahtarı ya da None."""
        keys = list(df.index)
        random.shuffle(keys)
        return next((k for k in keys[:tries] if self.exists(k)), None)

    def draw(self, df, n: int, seed: int) -> list[str]:
        """Tohumlu, yinelenebilir örneklem (yalnız dosyası bulunanlar)."""
        keys = list(df.index)
        random.Random(seed).shuffle(keys)
        return [k for k in keys if self.exists(k)][:n]

    # ---------------------------------------------------------------- dosyalar
    def files(self, key):
        """(görüntü, maske, authentic | None) yolları"""
        split, nid = key.split(":")
        d = self._data / SPLIT_DIR.get(split, "TrainingSet")
        r = self._index.loc[key] if key in self else None
        auth = d / "authentic" / r.pair_name if (r is not None and r.has_pair and r.pair_name) else None
        return d / "images" / f"{nid}.png", d / "masks" / f"{nid}.png", auth

    def exists(self, key) -> bool:
        if key not in self._exists:
            self._exists[key] = self.files(key)[0].exists()
        return self._exists[key]

    def load(self, key) -> Sample:
        if key not in self._cache:
            while len(self._cache) >= CACHE_SIZE:
                self._cache.popitem(last=False)
            self._cache[key] = self._read(key)
        return self._cache[key]

    def _read(self, key) -> Sample:
        ip, mp, ap = self.files(key)
        if not ip.exists():
            raise FileNotFoundError(f"{ip} bulunamadı (veri seti bucket'a yükleniyor olabilir).")
        img = read_rgb(ip)
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.exists() else None
        auth = read_rgb(ap) if (ap is not None and ap.exists()) else None
        if auth is not None and auth.shape != img.shape:
            auth = None
        split, nid = key.split(":")
        meta = dict(key=key, new_id=nid, split=split)
        if key in self:
            r = self._index.loc[key]
            meta.update(source=r.source_dataset, tool=r.tool, area_bin=r.area_bin, field=r.field_name, original=r.original_value,
                        forged=r.forged_value, language=r.language, doc_type=r.doc_type, has_marker_index=bool(r.has_marker),
                        pair_name=r.pair_name if r.has_pair else "")
        return Sample(key, img, mask, auth, meta)
