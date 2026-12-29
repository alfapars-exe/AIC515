import numpy as np
import pytest

from appcore.domain.decision import Decision, DecisionPolicy, majority_vote, top_k_mean
from appcore.domain.degradations import DEGRADATIONS, get_degradation
from appcore.domain.ground_truth import bbox_of, derive_pixel_gt
from appcore.domain.marker import RESIDUE_MIN_PX, count_on_box_edges, scan_marker
from appcore.domain.metrics import hist_metrics, image_score, postprocess, rectangularity
from appcore.domain.preprocessing import OPERATIONS, PRESETS, PreprocessingPipeline
from appcore.domain.scenarios import SCENARIOS, get_scenario
from appcore.errors import InputError, MissingPairError

GREEN = (0, 255, 0)


@pytest.fixture
def pair():
    """Beyaz belge; sahtede kutu içinde koyu bir karakter ve kutu kenarında yeşil çizgi."""
    auth = np.full((120, 160, 3), 240, np.uint8)
    forged = auth.copy()
    forged[50:60, 70:90] = 20
    forged[40, 60:100] = GREEN
    mask = np.zeros((120, 160), np.uint8)
    mask[40:70, 60:100] = 255
    return forged, auth, mask


def test_hist_metrics_perfect_and_empty():
    gt = np.zeros((10, 10), bool); gt[2:5, 2:5] = True
    m = hist_metrics(gt.astype(np.float32), gt, 0.5)
    assert (m["F1"], m["IoU"], m["AP"], m["TP"], m["FP"], m["FN"]) == (1.0, 1.0, 1.0, 9, 0, 0)
    assert np.isnan(hist_metrics(gt.astype(np.float32), np.zeros_like(gt), 0.5)["F1"])


def test_image_score_is_top_percent_mean():
    p = np.zeros((100, 100), np.float32); p[0, :100] = 1.0
    assert image_score(p) == pytest.approx(1.0)


def test_postprocess_threshold_is_inclusive_on_8bit():
    p = np.array([[127 / 255, 128 / 255]], np.float32)
    assert postprocess(p, 0.5, 0, False)[0].tolist() == [[False, True]]


def test_rectangularity_of_box():
    b = np.zeros((20, 20), bool); b[3:8, 4:10] = True
    assert rectangularity(b) == (1.0, (4, 3, 10, 8))


def test_decision_threshold_inclusive_and_texts():
    d = Decision(0.5, 0.5, False)
    assert d.forged and d.text == "SAHTE" and d.threshold_text == "0.500 (kalibre değil)"
    assert d.correct_mark(1) == "✓" and d.correct_mark(0) == "✗"


def test_patch_policy_uses_top_k():
    class T:
        def patch_rule(self, model): return 2, 0.6, True
        def image_threshold(self, model): return 0.3, True
    s = [(0.9, 0, 0), (0.1, 0, 1), (0.5, 1, 0)]
    d = DecisionPolicy(T()).for_patches("m", s)
    assert d.score == pytest.approx(0.7) and d.forged
    assert top_k_mean(s, 1) == pytest.approx(0.9)


def test_marker_scan_with_and_without_reference(pair):
    forged, auth, mask = pair
    s = scan_marker(forged, mask, auth)
    assert s.total == 40 and s.ring == 40 and s.inside == 40 and s.residue
    assert not scan_marker(forged, mask, forged).residue        # belgenin kendi yeşili düşülür
    assert scan_marker(forged).ring is None
    assert RESIDUE_MIN_PX == 20


def test_box_edges_exclude_interior():
    m = np.zeros((100, 100), bool); m[25, 50] = m[50, 50] = m[5, 5] = m[70, 30] = True
    assert count_on_box_edges(m, [(30, 30, 70, 70)]) == 2
    assert count_on_box_edges(m, [(30, 30, 70, 70)] * 2) == 4 and count_on_box_edges(m, []) == 0
    assert count_on_box_edges(np.ones((20, 20), bool), [(5, 5, 9, 9)]) == 17 * 17 and count_on_box_edges(m, [(0, 0, 100, 100)]) == 1


@pytest.mark.parametrize("flagged,total,text,conf", [(3, 3, "SAHTE", "yüksek"), (0, 3, "GERÇEK", "yüksek"), (1, 1, "SAHTE", "orta"), (0, 1, "GERÇEK", "orta"),
                                                     (2, 3, "SAHTE", "orta"), (1, 3, "GERÇEK", "orta"), (1, 2, "BELİRSİZ", "düşük")])
def test_majority_vote(flagged, total, text, conf):
    v = majority_vote(flagged, total)
    assert (v.text, v.confidence) == (text, conf)


def test_derived_gt_and_bbox(pair):
    forged, auth, mask = pair
    gt, D = derive_pixel_gt(forged, auth)
    assert gt[55, 80] and not gt[90, 10] and D.max() > 200
    assert derive_pixel_gt(forged, auth[:-1]) is None
    assert bbox_of(mask) == (60, 40, 100, 70) and bbox_of(mask * 0) is None


def test_scenarios_labels_and_effects(pair):
    forged, auth, _ = pair
    out = {s.label: s.build(forged, auth) for s in SCENARIOS}
    assert [o.label for o in out.values()] == [1, 0, 1, 0, 0, 1]
    v = list(out.values())
    assert np.array_equal(v[0].image, forged) and np.array_equal(v[1].image, auth)
    assert not np.any(np.all(v[2].image == GREEN, axis=-1)) and v[2].image[55, 80, 0] == 20    # onarılmış, içerik sahte
    assert np.any(np.all(v[3].image == GREEN, axis=-1)) and v[3].image[55, 80, 0] == 240       # yalnız işaretçi
    assert np.array_equal(v[4].image, auth)
    assert v[5].image[55, 80, 0] == 20 and not np.any(np.all(v[5].image == GREEN, axis=-1))


def test_scenarios_need_pair(pair):
    forged = pair[0]
    assert SCENARIOS[0].build(forged, None).label == 1
    for s in SCENARIOS[1:]:
        with pytest.raises(MissingPairError):
            s.build(forged, None)
    with pytest.raises(InputError):
        get_scenario("yok")


def test_degradations_keep_shape(pair):
    for d in DEGRADATIONS:
        out = d.apply(pair[0])
        assert out.shape == pair[0].shape and out.dtype == np.uint8
        assert np.array_equal(out, pair[0]) == d.identity, d.label
    assert get_degradation("").identity and get_degradation(None).identity


def test_registry_shape_and_every_operation_runs(pair):
    forged, auth, _ = pair
    assert len(OPERATIONS.categories) == 13 and len(list(OPERATIONS)) == 61
    assert [c.split(" ")[0] for c in OPERATIONS.categories] == [str(i) for i in range(1, 14)]
    for o in OPERATIONS:
        for img in (forged, forged[..., 0]):
            if o.needs_reference and img.ndim == 2:
                continue
            for mode in o.modes or (None,):
                out, info = o.apply(img, *o.defaults(), mode, auth)
                assert out.dtype == np.uint8 and isinstance(info, str), o.name


def test_pipeline_append_replay_presets(pair):
    forged, auth, _ = pair
    p = PreprocessingPipeline(OPERATIONS, PRESETS)
    for name in PRESETS:
        cur, steps = p.run_preset(forged, name)
        assert set().union(*(s.keys() for s in steps)) <= {"cat", "name", "info", "p", "mode"}
        assert np.array_equal(p.replay(forged, steps), cur)
    with pytest.raises(InputError):
        p.run(None, OPERATIONS.categories[0], "x", 0, 0, 0, None)
    rep = [o for o in OPERATIONS if o.needs_reference][0]
    with pytest.raises(MissingPairError):
        p.run(forged, rep.category, rep.name, 0, 0, 0, None, None)
