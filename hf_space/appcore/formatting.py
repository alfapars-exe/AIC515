"""appcore.formatting — tablo ve sayı biçimlendirme."""
from __future__ import annotations

import math

import pandas as pd


def show_df(df, nd=3):
    """Arayüz için: sayıları yuvarla, boşları '—' yap (CSV çıktıları ham kalır)."""
    if df is None or not len(df):
        return df
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].round(nd)
    return d.astype(object).where(pd.notna(d), "—")


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)
