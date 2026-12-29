"""infrastructure.result_files — 'Sonuçlar' sekmesinin kaynak dosyaları."""
from __future__ import annotations

import pandas as pd


class ResultFiles:
    def __init__(self, settings):
        self._s = settings

    @staticmethod
    def _text(p):
        return p.read_text(encoding="utf-8") if p.exists() else None

    def phase3_tables(self):
        return self._text(self._s.meta / "phase3_tables.md")

    def v2_tables(self):
        return self._text(self._s.meta / "v2_tables.md")

    def baseline_tables(self):
        return self._text(self._s.results_md)

    def phase2_summary(self):
        p = self._s.phase2_summary
        return pd.read_csv(p) if p.exists() else None
