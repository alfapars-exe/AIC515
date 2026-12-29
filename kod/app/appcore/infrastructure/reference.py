"""infrastructure.reference — boru hattının kayıtlı görüntü başına sonuçları (s42)."""
from __future__ import annotations

from functools import cached_property

import pandas as pd


class CsvReferenceResults:
    """ports.ReferenceResults."""

    def __init__(self, path):
        self._path = path

    @cached_property
    def table(self) -> pd.DataFrame:
        if not self._path.exists():
            return pd.DataFrame()
        t = pd.read_csv(self._path, dtype={"new_id": str})
        t["new_id"] = t["new_id"].astype(str).str.zfill(9)
        return t.set_index(["split", "new_id", "model", "gt"]).sort_index()

    def lookup(self, split, sample_id, stem, gt):
        try:
            row = self.table.loc[(split, sample_id, stem, gt)]
        except (KeyError, IndexError, TypeError, pd.errors.IndexingError):
            return None
        return row.iloc[0] if isinstance(row, pd.DataFrame) else row
