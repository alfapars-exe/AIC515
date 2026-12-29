"""XAI (SHAP) birim ve bütünlük testleri.

Çalıştırma (proje kökü, `docforensics` ortamı):   pytest tests/test_xai.py -q
Not: app.py içe aktarılır (modeller yüklenir). Model/veri yoksa ilgili testler atlanır. CPU'da ~3–6 dk.
"""
from __future__ import annotations
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(os.environ.get("AI515_APP_DIR", ROOT / "app"))
sys.path.insert(0, str(APP_DIR))

from appcore import runtime  # noqa: E402
from appcore.domain.frequency import project_freq_channels  # noqa: E402
from appcore.domain.metrics import image_score  # noqa: E402
from appcore.modeling.segmentation import window_forward  # noqa: E402
from appcore.modeling.windows import norm_chw, window_grid  # noqa: E402
from appcore.xai.shap import compare  # noqa: E402
from appcore.xai.shap.config import ExplainConfig, XAIUnsupported  # noqa: E402
from appcore.xai.shap.export import export_results  # noqa: E402
from appcore.xai.shap.manager import ExplanationCache  # noqa: E402
from appcore.xai.shap.results import ExplanationResult  # noqa: E402
from appcore.xai.shap.runner import ExplanationRunner  # noqa: E402
from appcore.xai.shap.specs import UNSUPPORTED_MODELS  # noqa: E402
from appcore.xai.shap.targets import INPUT_SPACES, TargetSpec  # noqa: E402
from appcore.xai.shap.window import model_fingerprint  # noqa: E402


class Lab:
    """Uygulamanın kapsayıcısı + SHAP alt sisteminin testlerde kullanılan parçaları."""

    def __init__(self, container):
        self.c, self.store, self.device = container, container.store, container.device
        self.registry = container.shap.registry
        self.specs = self.registry.specs

    def predict(self, localizers, classifiers, images):
        return self.c.engine.predict(localizers, classifiers, images, 112)

    def predict_for(self, names, sample):
        """(tahminler, karar hedefleri)"""
        pred = self.predict([n for n in names if "resnet" not in n], [n for n in names if "resnet" in n], [sample["rgb"]])[0]
        return pred, self.registry.decision_targets(pred, sample["rgb"].shape)

    def run(self, jobs, rgb, auth, cfg, registry=None):
        return ExplanationRunner(registry or self.registry, self.device).run(jobs, rgb, auth, cfg)

    def adapter(self, name):
        return self.registry.explainer(name).window_adapter(self.specs[name])


@pytest.fixture(scope="session")
def app():
    os.environ.setdefault("APP_NO_BROWSER", "1")
    if not runtime.TORCH_OK:
        pytest.skip("torch yok")
    import app as A  # noqa: E402
    if not A.container.store.loaded:
        pytest.skip("checkpoint bulunamadı (models/)")
    return Lab(A.container)


@pytest.fixture(scope="session")
def sample(app):
    """Eşli küçük bir test örneği (yoksa sentetik)."""
    samples = app.c.samples
    idx = samples.index()
    cand = idx[(idx.split == "testing") & idx.has_pair & (idx.megapixels <= 0.3)]
    for k in cand.index:
        if samples.exists(k):
            s = samples.load(k)
            if s.authentic is not None:
                return dict(key=k, rgb=s.image, mask=s.mask, auth=s.authentic)
    rng = np.random.default_rng(0)
    rgb = (rng.random((400, 300, 3)) * 255).astype(np.uint8)
    return dict(key="synthetic", rgb=rgb, mask=None, auth=None)


def _pick(app, family, in_ch=None):
    for n, sp in app.specs.items():
        if sp.family == family and sp.status == "OK" and (in_ch is None or sp.in_ch == in_ch):
            return n
    pytest.skip(f"{family} (in_ch={in_ch}) modeli yok")


# ------------------------------------------------------------------ kayıt
def test_registry(app):
    specs, catalog = app.specs, app.c.catalog
    # pencere adaptörleri: segmentasyon + ResNet; YOLO11 kutu dedektörleri yalnız tam görüntü hedefleriyle (families/yolo.py)
    assert len(specs) == len(catalog.localizers()) + len(catalog.classifiers())
    assert all(sp.status == "OK" for n, sp in specs.items() if n in app.store.loaded)
    fams = {sp.family for sp in specs.values()}
    assert fams <= {"unet", "resnet", "yolo"}
    assert all(sp.family == "yolo" for n, sp in specs.items() if n.startswith("YOLO/"))
    unsup = {sp.name: sp.status for sp in UNSUPPORTED_MODELS}
    assert unsup["CLASSICAL/svm_rbf"] == "UNSUPPORTED" and unsup["CLASSICAL/random_forest"] == "UNSUPPORTED"
    rows = app.registry.inventory_rows()
    assert len(rows) == len(specs) + len(UNSUPPORTED_MODELS)


# ------------------------------------------------------------------ çıkarım, ilk sürümün ileri geçişiyle bit düzeyinde aynı
OLD_PREDICT_UNET = textwrap.dedent('''
def _old_predict_unet(name, rgb_u8, win=512, stride=448, max_side=4096, batch=8):
    model, in_ch, _ = get_model(name)
    H0, W0 = rgb_u8.shape[:2]
    resized = max(H0, W0) > max_side
    img = rgb_u8
    if resized:
        s = max_side / max(H0, W0)
        img = cv2.resize(img, (max(1, int(round(W0 * s))), max(1, int(round(H0 * s)))), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    ph, pw = max(0, win - h), max(0, win - w)
    if ph or pw:
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
    H, W = img.shape[:2]
    x = torch.from_numpy(norm_chw(img))
    if in_ch == 5:
        x = torch.cat([x, torch.from_numpy(project_freq_channels(img))], 0)
    x = x.to(DEVICE)
    wins = _windows(H, W, win, stride)
    acc = torch.zeros((H, W), dtype=torch.float32, device=DEVICE); cnt = torch.zeros_like(acc)
    with torch.no_grad():
        for i in range(0, len(wins), batch):
            chunk = wins[i:i + batch]
            xb = torch.stack([x[:, y:y + win, xx:xx + win] for (y, xx) in chunk])
            if in_ch == 5:
                fc = xb[:, 3:]
                mu = fc.mean(dim=(2, 3), keepdim=True); sd = fc.std(dim=(2, 3), keepdim=True) + 1e-6
                xb = torch.cat([xb[:, :3], (fc - mu) / sd], 1)
            with _autocast():
                out = torch.sigmoid(model(xb).float())[:, 0]
            for j, (y, xx) in enumerate(chunk):
                acc[y:y + win, xx:xx + win] += out[j]; cnt[y:y + win, xx:xx + win] += 1
    p = (acc / cnt).cpu().numpy()[:h, :w]
    if resized:
        p = cv2.resize(p, (W0, H0), interpolation=cv2.INTER_LINEAR)
    return p.astype(np.float32)
''')


def _old_fn(app):
    import cv2
    torch = runtime.torch

    def get_model(name):
        m = app.store.get(name)
        return m.module, m.in_channels, None

    ns = dict(get_model=get_model, cv2=cv2, np=np, torch=torch, norm_chw=norm_chw, project_freq_channels=project_freq_channels,
              DEVICE=app.device, _windows=window_grid, _autocast=lambda: runtime.autocast(app.device))
    exec(OLD_PREDICT_UNET, ns)
    return ns["_old_predict_unet"]


@pytest.mark.parametrize("in_ch", [3, 5])
def test_unet_refactor_bitwise(app, sample, in_ch):
    n = _pick(app, "unet", in_ch)
    old = _old_fn(app)
    for img in (sample["rgb"], np.ascontiguousarray(sample["rgb"][:300, :200])):   # normal + dolgu gerektiren
        new = app.store.predict_map(n, img).probability
        assert np.array_equal(new, old(n, img)), f"{n}: harita değişti"


def test_unet_refactor_bitwise_resized(app):
    """Uzun kenar > 4096 → küçültme yolu (sentetik, ince görüntü)."""
    n = _pick(app, "unet", 3)
    rng = np.random.default_rng(1)
    img = (rng.random((520, 4300, 3)) * 255).astype(np.uint8)
    new = app.store.predict_map(n, img)
    assert new.resized
    assert np.array_equal(new.probability, _old_fn(app)(n, img))


# ------------------------------------------------------------------ adaptörler
def _tol(app):
    """Adaptör f(x) ile uygulama skoru arasındaki izin verilen fark.
    CPU'da çıkarım fp32'dir → 1e-5. CUDA'da uygulama bf16 autocast kullanır (runtime.autocast);
    bf16 ~3 anlamlı basamak taşır ve parti bileşimi yuvarlamayı etkiler → 5e-3."""
    return 1e-5 if str(app.device).startswith("cpu") else 5e-3


def test_adapter_shapes_and_fx_resnet(app, sample):
    n = _pick(app, "resnet")
    res, tg = app.predict_for([n], sample)
    t = tg[0]
    assert t.kind == "patch" and (t.h, t.w) == (224, 224)
    ad = app.adapter(n)
    img_p = INPUT_SPACES["resnet"].prepare(sample["rgb"])[0]
    win = img_p[t.y:t.y + 224, t.x:t.x + 224]
    out = ad.predict_batch(np.stack([win, win, win]), t, img_p)
    assert out.shape == (3, 1)
    smax = max(s for s, _, _ in res[n].scores)
    assert abs(out[0, 0] - smax) < _tol(app), "adaptör f(x) ≠ uygulamanın maks patch skoru"


def test_window_max_patch_matches_app(app, sample):
    n = _pick(app, "resnet")
    res = app.predict([], [n], [sample["rgb"]])[0]
    t = app.registry.common_window_targets([n], res, sample["rgb"].shape, sample["mask"])[0]
    ad = app.adapter(n)
    img_p = INPUT_SPACES["resnet"].prepare(sample["rgb"])[0]
    fx = ad.predict_batch(img_p[t.y:t.y + t.h, t.x:t.x + t.w][None], t, img_p)[0, 0]
    inside = [s for s, y, x in res[n].scores if (y - t.y, x - t.x) in set(map(tuple, t.patches))]
    assert inside and abs(fx - max(inside)) < _tol(app)


@pytest.mark.parametrize("in_ch", [3, 5])
def test_adapter_fx_unet_window(app, sample, in_ch):
    """Adaptör f(x) = aynı pencerede uygulamanın pencere ileri geçişi (segmentation.window_forward) + aynı indirgeme."""
    torch = pytest.importorskip("torch")
    n = _pick(app, "unet", in_ch)
    res, tg = app.predict_for([n], sample)
    t = tg[0]
    assert t.kind == "window_image_score" and (t.h, t.w) == (512, 512)
    ad = app.adapter(n)
    img_p = INPUT_SPACES["unet"].prepare(sample["rgb"])[0]
    win = img_p[t.y:t.y + t.h, t.x:t.x + t.w]
    out = ad.predict_batch(np.stack([win, win]), t, img_p)
    assert out.shape == (2, 1)
    model, c = app.store.get(n).module, app.store.get(n).in_channels
    x = torch.from_numpy(norm_chw(img_p))
    if c == 5:
        x = torch.cat([x, torch.from_numpy(project_freq_channels(img_p))], 0)
    with torch.no_grad():
        p = window_forward(model, c, x[None, :, t.y:t.y + t.h, t.x:t.x + t.w].to(app.device)).float().cpu().numpy()[0]
    ref = image_score(p[t.valid])
    assert abs(out[0, 0] - ref) < _tol(app)
    # Not: tam görüntü haritası (engine.predict) 448 adımlı pencerelerin örtüşme ORTALAMASIDIR; açıklanan pencere hedefe
    # ortalandığı için o haritayla birebir aynı olması beklenmez — eşitlik pencere ileri geçişi düzeyinde test edilir.


# ------------------------------------------------------------------ SHAP: toplamsallık, desteklenmeyen model, bütünlük
def test_partition_additivity_resnet(app, sample):
    n = _pick(app, "resnet")
    _, tg = app.predict_for([n], sample)
    cfg = ExplainConfig(method="partition", reference="auto", max_evals=200, batch_size=64)
    r = app.run(tg, sample["rgb"], sample["auth"], cfg)[0]
    assert r.status == "OK", r.message
    assert r.values.shape == (224, 224, 3)
    assert r.add_err < 1e-3, f"toplamsallık hatası {r.add_err}"
    if sample["auth"] is not None:
        assert r.reference == "authentic eş"


def test_partition_additivity_unet(app, sample):
    n = _pick(app, "unet", 3)
    _, tg = app.predict_for([n], sample)
    cfg = ExplainConfig(method="partition", reference="blur", max_evals=60, batch_size=8)
    r = app.run(tg, sample["rgb"], None, cfg)[0]
    assert r.status == "OK", r.message
    assert r.values.shape == (512, 512, 3)
    assert r.add_err < 1e-3


def test_unsupported_model_no_fake_output(app, sample):
    sp = UNSUPPORTED_MODELS[0]
    registry = app.registry.with_spec(sp)
    with pytest.raises(XAIUnsupported):
        registry.explainer(sp.name)
    t = TargetSpec(sp.name, "patch", "resnet", 0, 0, 224, 224)
    r = app.run([t], sample["rgb"], None, ExplainConfig(max_evals=50), registry)[0]
    assert r.status == "UNSUPPORTED" and r.values is None


def _map(pred):
    return pred.heatmap if hasattr(pred, "heatmap") else pred.probability


def test_integrity_weights_grads_predictions(app, sample):
    """SHAP (Partition + Gradient) öncesi/sonrası: state_dict sha256 aynı, param.grad None, tahminler bit düzeyinde aynı."""
    un, rn = _pick(app, "unet", 3), _pick(app, "resnet")
    fps = {n: model_fingerprint(app.store.get(n).module) for n in (un, rn)}
    before = app.predict([un], [rn], [sample["rgb"]])[0]
    res, tg = app.predict_for([un, rn], sample)
    for method, me in (("partition", 40), ("gradient", 2)):
        cfg = ExplainConfig(method=method, reference="blur", max_evals=me, grad_nsamples=2, batch_size=8)
        out = app.run(tg, sample["rgb"], None, cfg)
        assert all(r.status == "OK" for r in out), [r.message for r in out]
    for n in (un, rn):
        m = app.store.get(n).module
        assert model_fingerprint(m) == fps[n], f"{n}: ağırlıklar değişti"
        assert all(p.grad is None for p in m.parameters()), f"{n}: param.grad dolu"
        assert not m.training
    after = app.predict([un], [rn], [sample["rgb"]])[0]
    for n in (un, rn):
        assert np.array_equal(_map(before[n]), _map(after[n]))


def test_gradient_channel_groups_rgbfreq(app, sample):
    n = _pick(app, "unet", 5)
    _, tg = app.predict_for([n], sample)
    cfg = ExplainConfig(method="gradient", reference="blur", grad_nsamples=2, batch_size=2)
    r = app.run(tg, sample["rgb"], None, cfg)[0]
    assert r.status == "OK", r.message
    assert r.values.shape == (512, 512, 5)
    assert set(r.groups) == {"RGB", "FFT-HP", "Laplacian"}


# ------------------------------------------------------------------ yönetici, karşılaştırma, dışa aktarım
def test_manager_cache(app, sample):
    calls = {"n": 0}

    def compute(rgb, auth, jobs, cfg):
        calls["n"] += len(jobs)
        return app.run(jobs, rgb, auth, cfg)

    mgr = ExplanationCache(compute)
    n = _pick(app, "resnet")
    _, tg = app.predict_for([n], sample)
    cfg = ExplainConfig(max_evals=60, batch_size=64)
    a = mgr.explain(sample["rgb"], sample["auth"], tg, cfg)
    b = mgr.explain(sample["rgb"], sample["auth"], tg, cfg)
    assert calls["n"] == 1 and b[0].cached and np.array_equal(a[0].values, b[0].values)
    mgr.explain(sample["rgb"], sample["auth"], tg, ExplainConfig(max_evals=80, batch_size=64))
    assert calls["n"] == 2   # farklı bütçe → yeniden hesap


def test_compare_and_export(tmp_path):
    S = ExplanationResult
    rng = np.random.default_rng(0)
    base = rng.normal(size=(64, 64, 3)).astype(np.float16)
    mk = lambda v, lab, kind: S("m" + lab, lab, "unet", "partition", dict(kind=kind, window=[0, 0, 64, 64], scale=1.0, label=lab),
                                "blur(32,32)", values=v, fx=0.5, base=0.1, sum_shap=0.4, add_err=0.0)
    rs = [mk(base, "A", "window_image_score"), mk(base, "B", "window_image_score"),
          mk(rng.normal(size=(64, 64, 3)).astype(np.float16), "C", "window_max_patch")]
    cmp = compare.compare_results(rs)
    assert np.allclose(np.diag(cmp["iou"]), 1) and np.allclose(cmp["iou"], cmp["iou"].T)
    assert cmp["iou"][0, 1] == pytest.approx(1.0) and cmp["spearman"][0, 1] == pytest.approx(1.0)
    assert not cmp["check"]["same_kind"] and "⚠️" in cmp["note"]
    files = export_results(rs, tmp_path, {"title": "t"}, comparison=cmp,
                                   extra_images={"k.png": compare.comparison_figure(cmp)})
    names = {Path(f).name for f in files}
    assert {"shap_report.json", "shap_report.md", "shap_values.npz", "k.png"} <= names
