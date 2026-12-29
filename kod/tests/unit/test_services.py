"""Servisler: belge analizi, simülasyon ve toplu test (sahte InferenceEngine ile)."""
import json

import numpy as np
import pytest

from appcore.domain.decision import DecisionPolicy
from appcore.domain.degradations import DEGRADATIONS
from appcore.domain.preprocessing import OPERATIONS, PRESETS, PreprocessingPipeline
from appcore.domain.scenarios import SCENARIOS
from appcore.errors import AnalyzeError, InputError
from appcore.services.analysis import MAX_SIDE, DocumentAnalyzer, prepare_document
from appcore.services.batch import MODES, BatchRequest, BatchTestService, SampleFilter
from appcore.services.evaluation import Evaluator
from appcore.services.simulation import SimulationRequest, SimulationService
from fakes import FakeEngine, FakeModels, FakeReferences, FakeReports, FakeSamples, FakeThresholds, make_sample


def analyzer(scores, profile=None):
    t = FakeThresholds()
    return DocumentAnalyzer(FakeEngine(scores), FakeModels(), t, DecisionPolicy(t), {"standart": tuple(profile or scores)})


def evaluator():
    t = FakeThresholds()
    return Evaluator(DecisionPolicy(t), t, FakeReferences())


IMG = make_sample().image


# ---------------------------------------------------------------- belge analizi
@pytest.mark.parametrize("scores, verdict, confidence, votes", [
    ({"a": .9, "b": .9, "cls": .9}, "SAHTE", "yüksek", 3), ({"a": .9, "b": .9, "cls": .1}, "SAHTE", "orta", 2),
    ({"a": .1, "b": .1, "cls": .9}, "GERÇEK", "orta", 1), ({"a": .1, "b": .1, "cls": .1}, "GERÇEK", "yüksek", 0),
    ({"a": .9, "cls": .1}, "BELİRSİZ", "düşük", 1), ({"a": .9}, "SAHTE", "orta", 1)])
def test_analysis_vote_table(scores, verdict, confidence, votes):
    result, views = analyzer(scores).analyze(IMG)
    assert (result["karar"], result["guven"], result["sahte_oyu"], result["model_sayisi"]) == (verdict, confidence, votes, len(scores))
    json.dumps(result, ensure_ascii=False)
    assert views["bindirme"].shape == IMG.shape


def test_analysis_region_comes_from_first_flagging_localizer():
    result, _ = analyzer({"a": .1, "b": .9, "cls": .9}).analyze(IMG)
    assert result["lokalizasyon_modeli"] == "B" and len(result["bolgeler"]) == 1


def test_analysis_warnings_and_missing_models():
    result, _ = analyzer({"a_kalibresiz": .9}).analyze(IMG)
    assert any("kalibre edilmemiş" in w for w in result["uyarilar"])
    assert analyzer({"a": .9, "yok": .9}).models() == ["a"]
    with pytest.raises(AnalyzeError, match="ağırlık"):
        analyzer({"yok": .9}).analyze(IMG)
    with pytest.raises(AnalyzeError, match="Bilinmeyen profil"):
        analyzer({"a": .9}).analyze(IMG, "olmayan")


def test_prepare_document_limits():
    img, size, scale = prepare_document(np.zeros((100, MAX_SIDE * 2, 3), np.uint8))
    assert img.shape[1] == MAX_SIDE and size == (MAX_SIDE * 2, 100) and scale == 0.5
    for bad in (None, np.zeros((10, 10, 3), np.uint8)):
        with pytest.raises(AnalyzeError):
            prepare_document(bad)


# ---------------------------------------------------------------- simülasyon
def simulation(scores=None, reports=None):
    return SimulationService(FakeSamples([make_sample()]), FakeEngine(scores or {"a": .9, "cls": .9}), evaluator(), FakeModels(),
                             PreprocessingPipeline(OPERATIONS, PRESETS), reports or FakeReports())


def request(**kw):
    base = dict(key="testing:000000001", scenario=SCENARIOS[0].label, degradation=DEGRADATIONS[0].label, steps=[], localizers=["a"], classifiers=["cls"])
    return SimulationRequest(**{**base, **kw})


def test_simulation_steps_in_order_and_report():
    reports = FakeReports()
    updates = list(simulation(reports=reports).run(request()))
    assert [u.final for u in updates] == [False] * (len(updates) - 1) + [True]
    last = updates[-1]
    done = [line for line in last.log if "✓" in line]
    assert [line.split("**")[1][:3] for line in done] == [f"{i}/7" for i in range(1, 8)]
    assert not any("⏳" in line for line in last.log)
    sizes = [len(u.gallery) for u in updates]
    assert sizes == sorted(sizes)
    assert list(last.table["Model"]) == ["CLS", "A"] and set(last.table["Karar"]) == {"SAHTE"}
    assert last.table.set_index("Model").loc["A", "F1 bbox-GT"] == pytest.approx(1.0, abs=1e-3)
    assert last.files == ["rapor.md"] and [c[0] for c in reports.calls] == ["simulation"]


@pytest.mark.parametrize("change", [dict(key=""), dict(key="testing:999999999"), dict(localizers=[], classifiers=[])])
def test_simulation_rejects_bad_requests(change):
    with pytest.raises(InputError):
        next(simulation().run(request(**change)))


# ---------------------------------------------------------------- toplu test
def batch_request(mode, **kw):
    return BatchRequest(**{**dict(filter=SampleFilter("s", "k", "t", "a", "m", 2.0), n=3, seed=1, mode=mode,
                                  degradation=DEGRADATIONS[0].label, localizers=["a"], classifiers=["cls"]), **kw})


def test_batch_paired_counts_and_skips_broken_sample():
    samples = FakeSamples([make_sample("testing:000000001"), make_sample("testing:000000002")], broken=["testing:000000003"])
    reports = FakeReports()
    service = BatchTestService(samples, FakeEngine({"a": .9, "cls": .1}), evaluator(), FakeModels(), reports)
    updates = list(service.run(batch_request(MODES[1])))
    last = updates[-1]
    assert len(last.per_sample) == 2 * 2 * 2  # örnek × (sahte, authentic) × model
    s = last.summary.set_index("Model")
    assert s.loc["A", "Tespit TPR"] == 1.0 and s.loc["A", "Yanlış alarm FPR"] == 1.0 and s.loc["CLS", "Tespit TPR"] == 0.0
    assert last.files == ["ozet.csv"] and samples.filter_args[4] is True
    config = reports.calls[0][1][0]
    assert list(config) == ["filtre", "n", "seed", "mod", "bozulma", "unet", "resnet", "cihaz", "zero_gpu", "sure_s", "ornekler"]


def test_batch_forged_only_and_errors():
    service = BatchTestService(FakeSamples([make_sample()]), FakeEngine({"a": .9, "cls": .9}), evaluator(), FakeModels(), FakeReports())
    last = list(service.run(batch_request(MODES[0])))[-1]
    assert set(last.per_sample["Girdi"]) == {"sahte"}
    with pytest.raises(InputError):
        next(service.run(batch_request(MODES[0], localizers=[], classifiers=[])))
    empty = BatchTestService(FakeSamples([]), FakeEngine({}), evaluator(), FakeModels(), FakeReports())
    with pytest.raises(InputError):
        next(empty.run(batch_request(MODES[0])))
