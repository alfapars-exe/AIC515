"""appcore.modeling — model aileleri, katalog ve depo.

Yeni model ailesi: base.ModelFamily'den türeyen bir sınıf yazıp `@register_family` ile süsleyin ve modülü aşağıya ekleyin.
"""
from . import resnet, segmentation, yolo  # noqa: F401 — aileler kendilerini kaydeder
from .catalog import ModelCatalog  # noqa: F401
from .registry import FAMILIES  # noqa: F401
from .store import ModelStore  # noqa: F401
