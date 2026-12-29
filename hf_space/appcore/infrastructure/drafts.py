"""infrastructure.drafts — taslak deposu.

Her taslak bir klasör: image.png · mask.png (ops.) · auth.png (ops.) · meta.json (ad, tarih, kaynak, pipeline adımları).
Konum: AI515_DRAFTS_DIR > yerelde <proje>/drafts > Space'te <veri kökü>/drafts (yazılabilirse) > geçici klasör.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import tempfile
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from ..domain.entities import DocumentInput
from ..domain.imaging import to_gray, to_rgb
from ..errors import AppError, InputError

_ID = re.compile(r"^[A-Za-z0-9_\-]{1,80}$")


def slug(name: str) -> str:
    tr = str.maketrans("çğıöşüÇĞİÖŞÜ ", "cgiosuCGIOSU_")
    s = re.sub(r"[^A-Za-z0-9_\-]+", "", (name or "").translate(tr))[:40].strip("_-")
    return s or "taslak"


def _png_write(path: Path, arr: np.ndarray):
    a = arr if arr.ndim == 2 else cv2.cvtColor(to_rgb(arr), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", a)
    if not ok:
        raise AppError(f"PNG yazılamadı: {path.name}")
    path.write_bytes(buf.tobytes())


def _png_read(path: Path, gray=False):
    if not path.exists():
        return None
    a = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    return a if gray else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


class DraftRepository:
    def __init__(self, settings):
        cands = [os.environ.get("AI515_DRAFTS_DIR")]
        cands += [settings.data_root / "drafts", Path(tempfile.gettempdir()) / "ai515_drafts"] if settings.in_space else [settings.root / "drafts"]
        self._candidates = [Path(c) for c in cands if c]

    @cached_property
    def root(self) -> Path:
        """İlk yazılabilir aday klasör."""
        for d in self._candidates:
            try:
                d.mkdir(parents=True, exist_ok=True)
                t = d / ".write_test"; t.write_text("ok"); t.unlink()
                return d
            except OSError:
                continue
        raise RuntimeError("Taslak klasörü oluşturulamadı.")

    def _dir(self, draft_id, message) -> Path:
        if not draft_id or not _ID.match(str(draft_id)):
            raise InputError(message)
        return self.root / draft_id

    def list(self):
        """[(etiket, kimlik)] — en yeni önce."""
        try:
            dirs = [d for d in self.root.iterdir() if d.is_dir() and _ID.match(d.name) and (d / "meta.json").exists()]
        except (OSError, RuntimeError):
            return []
        out = []
        for d in dirs:
            try:
                m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            tags = [t for t, k in (("maske", "has_mask"), ("eş", "has_auth")) if m.get(k)]
            n = len(m.get("steps") or [])
            if n:
                tags.append(f"{n} adım")
            lbl = f"{m.get('name', d.name)} · {m.get('created', '')[:16].replace('T', ' ')} · {m.get('w')}×{m.get('h')}" + (f" · {', '.join(tags)}" if tags else "")
            out.append((m.get("created", ""), lbl, d.name))
        out.sort(reverse=True)
        return [(lbl, i) for _, lbl, i in out]

    def save(self, name, doc: DocumentInput, steps, sample_key, source):
        """(kimlik, meta, klasör)"""
        base = f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{slug(name)}"
        d, k = self.root / base, 1
        while d.exists():
            k += 1; d = self.root / f"{base}_{k}"
        d.mkdir(parents=True)
        _png_write(d / "image.png", doc.image)
        if doc.mask is not None:
            _png_write(d / "mask.png", to_gray(doc.mask))
        if doc.authentic is not None:
            _png_write(d / "auth.png", doc.authentic)
        h, w = doc.image.shape[:2]
        meta = dict(name=(name or "").strip() or d.name, created=datetime.datetime.now().isoformat(timespec="seconds"),
                    w=w, h=h, has_mask=doc.mask is not None, has_auth=doc.authentic is not None,
                    sample_key=(sample_key or "").strip() or None, steps=list(steps or []), source=source)
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
        return d.name, meta, d

    def load(self, draft_id):
        """(belge, meta)"""
        d = self._dir(draft_id, "Geçerli bir taslak seçin.")
        if not (d / "meta.json").exists():
            raise InputError("Geçerli bir taslak seçin.")
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        img = _png_read(d / "image.png")
        if img is None:
            raise AppError("Taslağın görüntü dosyası eksik.")
        return DocumentInput(img, _png_read(d / "mask.png", gray=True), _png_read(d / "auth.png")), meta

    def delete(self, draft_id):
        d = self._dir(draft_id, "Silinecek taslağı seçin.")
        if d.is_dir():
            shutil.rmtree(d)
