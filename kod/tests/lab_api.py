"""lab_api — laboratuvar uygulamasını (app.py) kurar; sekme işleyicilerini ve servisleri testlerin kullandığı tek ad alanında toplar.

Testler arayüzle aynı yoldan geçer: `A.simulate`, `A.run_unet` … sekme metotlarıdır. Alt sistemlere `A.container` ile ulaşılır."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
from types import SimpleNamespace


def _operations(registry):
    return OrderedDict((c, OrderedDict((n, dict(params=registry.get(c, n).params, modes=registry.get(c, n).modes, doc=registry.get(c, n).doc))
                                       for n in registry.names(c))) for c in registry.categories)


def _filters(c):
    from appcore.xai import filters as F
    service = c.filters
    names = {n: getattr(F, n) for n in ("discover_models", "layers_df", "verify_md", "verify_ok", "arch_md", "layer_md", "filter_md", "stats_df",
                                        "fig_kernel_grid", "fig_pairs", "fig_top_filters", "fig_compare", "fig_kernel_detail", "NORMS", "REGION_MODES")}
    analyzer = service.analyzer
    return SimpleNamespace(**names, run_analysis=analyzer.run, load_model=analyzer.loader.load)


def load():
    import app
    from appcore.domain.degradations import DEGRADATION_LABELS, get_degradation
    from appcore.domain.ground_truth import bbox_of
    from appcore.domain.scenarios import SCENARIO_LABELS, get_scenario
    from appcore.services.analysis import PROFILES
    from appcore.services.batch import MODES as BATCH_MODES
    from appcore.ui.mcp import make_analyze_document
    from appcore.ui.state import ModelChoices, SampleChoices
    from appcore.ui.tabs.batch import BatchTab
    from appcore.ui.tabs.input import InputTab
    from appcore.ui.tabs.localization import LocalizationTab
    from appcore.ui.tabs.marker import MarkerTab
    from appcore.ui.tabs.preprocessing import PreprocessingTab
    from appcore.ui.tabs.resnet import ResNetTab
    from appcore.ui.tabs.simulation import SimulationTab
    from appcore.ui.tabs.xai_shap import METHODS, REFERENCE_LABELS, SOURCES, TARGETS, ShapTab

    c = app.container
    models, samples = ModelChoices.build(c.catalog, c.store), SampleChoices.build(c.samples)
    A = SimpleNamespace(demo=app.demo, container=c)

    # işleyiciler: sekme metotları
    tabs = [(SimulationTab(c.simulation, c.samples, models, samples), "sim_filter sim_random sim_preview sim_to_tabs simulate"),
            (BatchTab(c.batch, models, samples), "batch_test"),
            (InputTab(c.documents, samples), "on_sample on_upload"),
            (PreprocessingTab(c.pipeline, c.features), "param_updates apply_preset preview apply_step undo reset classical_features"),
            (LocalizationTab(c.inspector, c.thresholds, models), "run_unet compare_unet"),
            (ResNetTab(c.inspector, models), "run_resnet"), (MarkerTab(), "run_green"),
            (ShapTab(c.shap, models), "xai_predict xai_run xai_compare")]
    for tab, names in tabs:
        for n in names.split():
            setattr(A, n, getattr(tab, n))

    # veri seti ve modeller
    def load_sample(key):
        s = c.samples.load(key)
        return s.image, s.mask, s.authentic, s.meta

    def gpu_infer(localizers, classifiers, images, stride):
        out = []
        for res in c.engine.predict(localizers, classifiers, images, stride):
            d = {}
            for n, r in res.items():
                info = {k: v for k, v in vars(r).items() if v is not None}
                if "resized" in info:
                    info["resized"] = int(info["resized"])
                info["sec"] = info.pop("seconds")
                d[n] = (info.pop("probability", None) if "probability" in info else info.pop("heatmap"), info)
            out.append(d)
        return out

    A.dataset_index, A.sample_exists, A.sample_files, A.filter_index = c.samples.index, c.samples.exists, c.samples.files, c.samples.filter
    A.load_dataset_sample, A.gpu_infer = load_sample, gpu_infer
    A._UNETS, A._RESNETS, A._DEF_UNETS, A._DEF_RESNET = models.localizers, models.classifiers, models.default_localizers, models.default_classifiers
    A.friendly, A.default_tau, A.image_threshold = c.catalog.label, c.thresholds.pixel_threshold, c.thresholds.image_threshold
    A.results_markdown = c.results.markdown

    # alan kuralları
    A.OPS, A.PRESETS, A.INPUT_TYPES, A.DEGRADATIONS, A.bbox_of = _operations(c.pipeline.registry), c.pipeline.presets, SCENARIO_LABELS, DEGRADATION_LABELS, bbox_of
    A.run_op = c.pipeline.run
    A.build_input = lambda forged, auth, label: tuple(asdict(get_scenario(label).build(forged, auth)).values())
    A.degrade = lambda img, label: get_degradation(label).apply(img)

    A.BATCH_MODES, A.ANALYZE_PROFILES = BATCH_MODES, PROFILES
    A.analyze_image = c.analyzer.analyze
    A.analyze_document = make_analyze_document(c.analyzer, c.images, c.reports)
    A.XAI_SOURCES, A.XAI_TARGETS, A.XAI_METHODS, A.XAI_REFS = SOURCES, TARGETS, METHODS, REFERENCE_LABELS
    A.XF = _filters(c)
    return A
