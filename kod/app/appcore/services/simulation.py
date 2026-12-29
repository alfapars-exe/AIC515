"""services.simulation — tek örnek simülasyonu. Yedi adımın her birinde bir SimulationUpdate üretir; arayüzü bilmez."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ..domain.decision import Decision, label_text
from ..domain.degradations import get_degradation
from ..domain.entities import Sample
from ..domain.ground_truth import bbox_of, derive_pixel_gt
from ..domain.imaging import to_rgb
from ..domain.marker import MarkerScan, highlight, scan_marker
from ..domain.rendering import blend_heatmap, change_heatmap, disp, heatmap_rgb, overlay, zoom_box
from ..domain.scenarios import ScenarioInput, get_scenario
from ..errors import InputError
from ..figures import montage
from .insights import insights

COLUMNS = ["Model", "Görüntü skoru", "Görüntü eşiği", "Karar", "Doğru", "τ piksel", "F1 bbox-GT", "IoU bbox-GT", "AP bbox-GT",
           "Oracle-F1", "F1 piksel-GT", "AP piksel-GT", "Kutu kapsama", "Pozitif piksel %", "Dikdörtgensellik",
           "Ref F1@0.5 (boru hattı)", "Uyg. F1@0.5", "Süre s"]
PIXEL_GT_COLOR = (255, 200, 0)


@dataclass(frozen=True)
class SimulationRequest:
    key: str
    scenario: str
    degradation: str
    steps: list                 # ön işleme adımları (kullanılmayacaksa boş)
    localizers: list
    classifiers: list
    stride: int = 112


@dataclass
class SimulationUpdate:
    log: list
    gallery: list               # [(görüntü, başlık)] — birikimli
    table: pd.DataFrame
    verdict: str = ""
    zoom: Optional[np.ndarray] = None
    files: Optional[list] = None
    state: Optional[dict] = None
    final: bool = False


@dataclass
class _Run:
    """Tek koşunun adımlar arasında taşınan durumu."""
    request: SimulationRequest
    started: float = field(default_factory=time.time)
    log: list = field(default_factory=list)
    gallery: list = field(default_factory=list)
    sample: Optional[Sample] = None
    gt_pixel: Optional[np.ndarray] = None
    diff: Optional[np.ndarray] = None
    gt_note: str = ""
    marker: Optional[MarkerScan] = None
    input: Optional[ScenarioInput] = None
    comparable: bool = False
    infer_started: float = 0.0
    table: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=COLUMNS))
    closeups: list = field(default_factory=list)
    decisions: list = field(default_factory=list)   # [(model adı, Decision)]

    def done(self, msg):
        self.log.append(f"- ✓ **{msg}** · {time.time() - self.started:.1f} s")

    def show(self, img, caption):
        self.gallery.append((disp(img), caption))

    def update(self, **kw) -> SimulationUpdate:
        return SimulationUpdate(list(self.log), list(self.gallery), self.table, **kw)

    @property
    def same_geometry(self) -> bool:
        return self.input.image.shape[:2] == self.sample.image.shape[:2]

    @property
    def gt_box(self):
        return self.sample.mask if self.same_geometry else None

    @property
    def gt_change(self):
        return self.gt_pixel if self.same_geometry else None

    @property
    def gt_box_bool(self):
        return None if self.gt_box is None else self.gt_box > 127


class SimulationService:
    def __init__(self, samples, engine, evaluator, names, pipeline, reports):
        self._samples = samples
        self._engine = engine
        self._evaluator = evaluator
        self._names = names
        self._pipeline = pipeline
        self._reports = reports

    def run(self, request: SimulationRequest):
        self._validate(request)
        run, dev = _Run(request), self._engine.compute.label
        run.log.append(f"### Simülasyon · `{request.key}`")
        run.log.append("- ⏳ veri yükleniyor…"); yield run.update()
        self._load(run); yield run.update()
        self._analyze_ground_truth(run); yield run.update()
        self._scan_marker(run); yield run.update()
        self._build_input(run); yield run.update()
        run.log.append(f"- ⏳ {len(request.localizers)} U-Net + {len(request.classifiers)} ResNet çalışıyor ({dev})…"); yield run.update()
        results = self._infer(run, dev)
        self._evaluate(run, results); yield run.update()
        yield self._report(run)

    # ------------------------------------------------------------- adımlar
    def _validate(self, q):
        if not q.key:
            raise InputError("Önce bir örnek seçin (filtre + 'Rastgele seç' ya da listeden).")
        if q.key not in self._samples:
            raise InputError(f"'{q.key}' veri setinde yok. Biçim: training:000000123 ya da testing:000000045.")
        if not q.localizers and not q.classifiers:
            raise InputError("En az bir model seçin.")

    def _load(self, run):
        run.sample = s = self._samples.load(run.request.key)
        run.log.pop()
        run.done(f"1/7 Veri yüklendi — {s.image.shape[1]}×{s.image.shape[0]} px, GT {'var' if s.mask is not None else 'yok'}, "
                 f"authentic {'var' if s.authentic is not None else 'yok'}")
        run.show(s.image, "1 · Sahte görüntü (forged)")
        if s.mask is not None:
            run.show(overlay(s.image, None, s.mask > 127), "1 · Resmî GT: alan kutusu (bbox)")

    def _analyze_ground_truth(self, run):
        s = run.sample
        if s.authentic is not None:
            run.show(s.authentic, "2 · Authentic eş (orijinal)")
            run.gt_pixel, run.diff = derive_pixel_gt(s.image, s.authentic)
            if s.mask is not None:
                gb, changed = s.mask > 127, run.diff > 8
                inside = float(changed[gb].mean()) if gb.any() else float("nan")
                outside = int((changed & ~gb).sum())
                run.gt_note = f"bbox piksellerinin %{100 * inside:.0f}'i gerçekten değişmiş (ε=8); bbox dışında {outside} değişen piksel"
            run.show(change_heatmap(run.diff), "2 · |sahte − authentic| × 4")
            run.show(overlay(s.image, None, run.gt_pixel, gt_color=PIXEL_GT_COLOR), "2 · Türetilmiş piksel-değişim GT (eps8_morph)")
        run.done("2/7 Ground truth analizi — " + (run.gt_note or "authentic eş yok → yalnız bbox GT"))

    def _scan_marker(self, run):
        s = run.sample
        run.marker = m = scan_marker(s.image, s.mask, s.authentic)
        run.show(highlight(s.image, m.mask), f"3 · Yeşil işaretçi pikselleri (magenta): {m.total} px")
        run.done(f"3/7 Yeşil işaretçi taraması — kutu kenarında {m.ring or 0} px → " + ("**kalıntı VAR**" if m.residue else "kalıntı yok"))

    def _build_input(self, run):
        q, s = run.request, run.sample
        scenario, degradation = get_scenario(q.scenario), get_degradation(q.degradation)
        built = scenario.build(s.image, s.authentic)
        img, note = built.image, built.note
        if not degradation.identity:
            img = degradation.apply(img); note += f" + {q.degradation}"
        if q.steps:
            img = to_rgb(self._pipeline.replay(img, q.steps, s.authentic)); note += f" + ön işleme pipeline'ı ({len(q.steps)} adım)"
        run.input = ScenarioInput(img, built.label, note)
        run.comparable = scenario.is_plain_forged and degradation.identity and not q.steps
        run.show(img, f"4 · Model girdisi: {note}")
        run.done(f"4/7 Model girdisi hazır — {note}; gerçek etiket **{label_text(built.label)}**")

    def _infer(self, run, dev):
        q = run.request
        run.infer_started = time.time()
        results = self._engine.predict(q.localizers, q.classifiers, [run.input.image], q.stride)[0]
        run.log.pop()
        run.done(f"5/7 Çıkarım tamamlandı — {time.time() - run.infer_started:.1f} s ({dev})")
        return results

    def _evaluate(self, run, results):
        rows = [self._patch_row(run, n, results[n]) for n in run.request.classifiers]
        rows += [self._localization_row(run, n, results[n]) for n in run.request.localizers]
        run.table = pd.DataFrame(rows, columns=COLUMNS)
        run.done("6/7 Değerlendirme — metrikler hesaplandı")

    def _base_row(self, run, model, decision: Decision, seconds):
        name = self._names.label(model)
        run.decisions.append((name, decision))
        return {"Model": name, "Görüntü skoru": decision.score, "Görüntü eşiği": decision.threshold_text, "Karar": decision.text,
                "Doğru": decision.correct_mark(run.input.label), "Süre s": seconds}

    def _patch_row(self, run, model, pred):
        d = self._evaluator.patches(model, pred.scores)
        row = self._base_row(run, model, d, pred.seconds)
        blended = blend_heatmap(run.input.image, pred.heatmap)
        run.show(overlay(blended, None, run.gt_box_bool), f"5 · {row['Model']} — patch skor haritası (maks {d.score:.2f})")
        run.closeups.append((f"{row['Model']}\npatch skoru", blended))
        return row

    def _localization_row(self, run, model, pred):
        img, prob = run.input.image, pred.probability
        ev = self._evaluator.localization(model, prob, run.input.label, run.gt_box, run.gt_change, run.sample.meta, run.comparable)
        row = self._base_row(run, model, ev.decision, pred.seconds)
        row.update({"τ piksel": ev.tau, "Pozitif piksel %": 100 * ev.binary.mean(), "Dikdörtgensellik": ev.rectangularity})
        if ev.box_coverage is not None:
            row["Kutu kapsama"] = ev.box_coverage
        if ev.bbox:
            row.update({"F1 bbox-GT": ev.bbox["F1"], "IoU bbox-GT": ev.bbox["IoU"], "AP bbox-GT": ev.bbox["AP"], "Oracle-F1": ev.bbox["OracleF1"],
                        "Uyg. F1@0.5": ev.bbox_at_half["F1"]})
        if ev.reference is not None:
            row["Ref F1@0.5 (boru hattı)"] = float(ev.reference["f1_0p5"])
        if ev.pixel:
            row.update({"F1 piksel-GT": ev.pixel["F1"], "AP piksel-GT": ev.pixel["AP"]})
        name = row["Model"]
        run.show(heatmap_rgb(prob), f"6 · {name} — olasılık haritası")
        run.show(overlay(img, ev.binary, run.gt_box_bool, ev.box), f"6 · {name} — τ={ev.tau:.2f} (kırmızı tahmin · mavi GT · yeşil tahmin kutusu)")
        run.closeups.append((f"{name}\nτ={ev.tau:.2f}", overlay(img, ev.binary, None, None)))
        return row

    # ------------------------------------------------------------- 7 · rapor
    def _closeup(self, run):
        q, s, img = run.request, run.sample, run.input.image
        panels = [("Model girdisi", img)]
        if s.authentic is not None and get_scenario(q.scenario).is_plain_forged and run.same_geometry:
            panels += [("Authentic", s.authentic), ("|sahte − authentic| × 4", change_heatmap(run.diff))]
        if run.gt_box is not None:
            panels.append(("GT: bbox", overlay(img, None, run.gt_box_bool)))
        if run.gt_change is not None:
            panels.append(("GT: piksel-değişim", overlay(img, None, run.gt_change, gt_color=PIXEL_GT_COLOR)))
        box = zoom_box(bbox_of(s.mask) if run.same_geometry else None, img.shape)
        return montage(panels + run.closeups, box, f"{q.key} · yakın plan (alan kutusu çevresi) · girdi: {q.scenario}")

    def _verdict(self, run) -> str:
        q, label = run.request, run.input.label
        lines = [f"### Gerçek etiket: **{label_text(label)}** — {run.input.note}"]
        for name, d in run.decisions:
            lines.append(f"- {'✅' if int(d.forged) == label else '❌'} **{name}** → **{d.text}** (skor {d.score:.3f} {'≥' if d.forged else '<'} eşik {d.threshold:.3f})")
        lines.append("")
        lines += insights(run.table, q.scenario, q.degradation, run.marker.ring or 0, run.gt_note, run.sample.authentic is not None, run.comparable)
        return "\n".join(lines)

    def _report(self, run) -> SimulationUpdate:
        q, s = run.request, run.sample
        zoom, verdict = self._closeup(run), self._verdict(run)
        files = self._reports.simulation(q.key, s.meta, q.scenario, q.degradation, q.steps, run.table, zoom, verdict)
        run.done(f"7/7 Rapor hazır — toplam {time.time() - run.started:.1f} s")
        print(f"[sim] {q.key} · {q.scenario} · {q.degradation} · {len(q.localizers)}U+{len(q.classifiers)}R · "
              f"çıkarım {time.time() - run.infer_started:.1f}s · toplam {time.time() - run.started:.1f}s", flush=True)
        state = dict(key=q.key, inp=run.input.image, forged=s.image, mask=s.mask, auth=s.authentic)
        return run.update(verdict=verdict, zoom=zoom, files=files, state=state, final=True)
