"""appcore.container — nesnelerin kurulduğu ve birbirine bağlandığı tek yer.

Her servis ilk erişimde kurulur; ürün girişi (app_product.py) bu sayede veri setini ve XAI'yi hiç yüklemez."""
from __future__ import annotations

from functools import cached_property

from . import runtime
from .domain.decision import DecisionPolicy
from .domain.preprocessing import OPERATIONS, PRESETS, PreprocessingPipeline
from .infrastructure import gpu
from .infrastructure.dataset_repo import DatasetRepository
from .infrastructure.drafts import DraftRepository
from .infrastructure.features import ClassicalFeatures
from .infrastructure.image_source import ImageSource
from .infrastructure.reference import CsvReferenceResults
from .infrastructure.reports import ReportWriter
from .infrastructure.result_files import ResultFiles
from .infrastructure.thresholds import FileThresholds
from .modeling import FAMILIES, ModelCatalog, ModelStore
from .services.analysis import DocumentAnalyzer
from .services.batch import BatchTestService
from .services.documents import DocumentService
from .services.evaluation import Evaluator
from .services.inspection import ModelInspector
from .services.results import ResultsService
from .services.simulation import SimulationService
from .settings import Settings


class Container:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = runtime.DEVICE

    # ---------------------------------------------------------------- modeller
    @cached_property
    def catalog(self):
        return ModelCatalog(self.settings.models, FAMILIES)

    @cached_property
    def store(self):
        store = ModelStore(self.catalog, self.device)
        gpu.bind(store)  # GPU görevleri modül düzeyindedir; modele bu bağ üzerinden ulaşır
        return store

    @cached_property
    def engine(self):
        self.store  # noqa: B018 — GPU görevi depoya bağlanmadan çağrılamaz
        return gpu.GpuInferenceEngine()

    # ---------------------------------------------------------------- dosyalar
    @cached_property
    def thresholds(self):
        return FileThresholds(self.settings)

    @cached_property
    def samples(self):
        return DatasetRepository(self.settings)

    @cached_property
    def drafts(self):
        return DraftRepository(self.settings)

    @cached_property
    def reports(self):
        return ReportWriter(self.engine.compute)

    @cached_property
    def images(self):
        return ImageSource(restricted=self.settings.in_space)

    @cached_property
    def features(self):
        return ClassicalFeatures(self.settings.code_dir)

    # ---------------------------------------------------------------- servisler
    @cached_property
    def policy(self):
        return DecisionPolicy(self.thresholds)

    @cached_property
    def pipeline(self):
        return PreprocessingPipeline(OPERATIONS, PRESETS)

    @cached_property
    def evaluator(self):
        references = CsvReferenceResults(self.settings.meta / "reference_per_image_s42.csv")
        return Evaluator(self.policy, self.thresholds, references)

    @cached_property
    def simulation(self):
        return SimulationService(self.samples, self.engine, self.evaluator, self.catalog, self.pipeline, self.reports)

    @cached_property
    def batch(self):
        return BatchTestService(self.samples, self.engine, self.evaluator, self.catalog, self.reports)

    @cached_property
    def analyzer(self):
        return DocumentAnalyzer(self.engine, self.catalog, self.thresholds, self.policy)

    @cached_property
    def inspector(self):
        return ModelInspector(self.engine, self.policy, self.catalog)

    @cached_property
    def documents(self):
        return DocumentService(self.samples, self.drafts, self.pipeline)

    @cached_property
    def results(self):
        return ResultsService(ResultFiles(self.settings), self.thresholds, self.catalog)

    # ---------------------------------------------------------------- XAI (isteğe bağlı: torch gerektirir)
    @cached_property
    def shap(self):
        from .xai.shap.service import ShapService
        return ShapService(self.catalog, self.store, self.thresholds, self.policy, self.engine)

    @cached_property
    def filters(self):
        from .xai.filters.analysis import FilterAnalyzer
        from .xai.filters.loading import ModelLoader
        from .xai.filters.service import FilterService
        return FilterService(self.settings.models, self.settings.yolo_runs, FilterAnalyzer(ModelLoader(), compact=runtime.ZERO_GPU))


def build_container(settings: Settings | None = None) -> Container:
    return Container(settings or Settings.from_env())
