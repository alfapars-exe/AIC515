"""appcore.settings — yollar ve ortam bayrakları (ortam değişkenlerinden bir kez okunur, sonra değişmez)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_dir: Path      # app.py'nin bulunduğu klasör
    code_dir: Path     # kod çatısı (baselines/ burada)
    root: Path         # proje kökü (çıktılar)
    data_root: Path    # veri + modeller (Space'te bucket)
    dataset: Path
    models: Path
    audit: Path
    meta: Path         # uygulamayla gelen küçük tablolar (eşikler, referans sonuçlar, işaretçi listesi)
    results_md: Path
    phase2_summary: Path
    tau_json: Path
    in_space: bool

    @property
    def yolo_runs(self) -> Path:
        return self.root / "phase3_yolo" / "runs"

    @classmethod
    def from_env(cls, env=None) -> "Settings":
        """Yerelde app/ proje kökünün altındadır; Space'te app.py repo kökündedir ve veri/modeller AI515_DATA_ROOT altına
        bağlanıp proje dizin yapısını izler (data/, models/, dataset_audit/)."""
        env = os.environ if env is None else env
        app_dir = Path(__file__).resolve().parent.parent
        code_dir = app_dir if (app_dir / "baselines").exists() else app_dir.parent
        root = Path(env.get("VIZE_ROOT") or (code_dir.parent if code_dir.name.lower() == "kod" else code_dir))
        data_root = Path(env.get("AI515_DATA_ROOT") or root)
        models = data_root / "models"
        if not any(models.glob("*.pt")) and any((root / "models").glob("*.pt")):
            models = root / "models"
        audit = data_root / "dataset_audit"
        if not (audit / "samples_forged.csv").exists() and (root / "dataset_audit" / "samples_forged.csv").exists():
            audit = root / "dataset_audit"
        meta = app_dir / "meta"
        tau = root / "phase2" / "experiments" / "results" / "tau.json"
        if not tau.exists() and (meta / "tau.json").exists():
            tau = meta / "tau.json"
        return cls(app_dir=app_dir, code_dir=code_dir, root=root, data_root=data_root,
                   dataset=data_root / "data" / "AIForge-Doc-v1", models=models, audit=audit, meta=meta,
                   results_md=root / "baselines" / "results" / "results_tables.md",
                   phase2_summary=root / "phase2" / "experiments" / "results" / "summary_test_agg.csv",
                   tau_json=tau, in_space=bool(env.get("SPACE_ID")))
