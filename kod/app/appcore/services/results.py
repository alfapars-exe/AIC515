"""services.results — 'Sonuçlar' sekmesinin metni: rapor tabloları ve kalibre eşikler."""
from __future__ import annotations

import pandas as pd

_PHASE2_COLUMNS = ["train_gt", "gt", "auprc_pooled_mean", "auprc_pooled_std", "f1_tau_mean", "f1_tau_std", "iou_tau_mean", "n_images"]


class ResultsService:
    def __init__(self, files, thresholds, names):
        self._files = files
        self._thresholds = thresholds
        self._names = names

    def markdown(self) -> str:
        parts = []
        for text in (self._files.phase3_tables(), self._files.v2_tables()):
            if text:
                parts.append(text + "\n\n---\n")
        baseline = self._files.baseline_tables()
        if baseline:
            parts += ["## Küçük-veri (smoke) baseline sonuçları\n", baseline]
        df = self._files.phase2_summary()
        if df is not None:
            parts.append("\n\n## PHASE 2 — resmî test (812), 3 tohum: eğitim GT × değerlendirme GT — `summary_test_agg.csv`\n")
            parts.append(df[df["subset"] == "all"][_PHASE2_COLUMNS].round(3).to_markdown(index=False))
        parts += self._threshold_table("\n\n## Görüntü-düzeyi karar eşikleri (val 487 sahte + 487 eşleşen authentic, Youden-J)\n",
                                       self._thresholds.image, lambda k: "PHASE2/")
        parts += self._threshold_table("\n\n## ResNet-18 görüntü-düzeyi karar eşikleri (skor = maks patch; val 487 + 487, Youden-J) — Faz 4\n",
                                       self._thresholds.patch, lambda k: "PHASE1/" if k.endswith("_best") else "PHASE4/")
        return "\n".join(parts) if parts else "Sonuç dosyaları bulunamadı."

    def _threshold_table(self, title, table, phase_of):
        if not table:
            return []
        rows = [(self._names.label(phase_of(k) + k), v["thr"], v["auroc"], v["tpr"], v["fpr"]) for k, v in table.items() if isinstance(v, dict) and "thr" in v]
        return [title, pd.DataFrame(rows, columns=["model", "eşik", "AUROC", "TPR", "FPR"]).to_markdown(index=False)]
