"""appcore.xai.filters — Katman Filtreleri (Filter Visualization / Convolutional Kernels).

SHAP'tan bağımsız ikinci açıklanabilirlik özelliği: eğitilmiş modellerin KAYITLI ağırlıklarından ilk konvolüsyon katmanlarının gerçek
kernel matrislerini çıkarır, modelin kendi ön işlemesinden geçmiş görüntüye uygular ve aktivasyon haritalarını gösterir. Hiçbir filtre
eğitilmez ya da elle üretilmez; konvolüsyon katmanı olmayan modelde filtre üretilmez (NoConvError).

Modüller: discovery (dosyalar, adlar) · loading (checkpoint → mimari) · regions (bölge, ön işleme) · analysis (ileri geçiş kancaları) ·
kernels (kernel geometrisi) · figures · report · export · service   (ayrıntı: docs/XAI_FILTERS.md)

Desteklenen modeller (mimari checkpoint'ten tespit edilir): smp.Unet / smp.DeepLabV3Plus (ResNet kodlayıcı, 3 ya da 5 kanal) ·
torchvision ResNet · Ultralytics YOLO (tam checkpoint ya da export_yolo_stem ile çıkarılmış ilk-katman dosyası).
"""
from .analysis import Analysis, FilterAnalyzer, LayerRecord, analyze, analyze_full, block_mean, pick_device, probe_layers
from .discovery import FilterModel, discover_models, friendly_label
from .export import export_full_hr, export_raw
from .figures import (PLOT_LOCK, act_on_original, fig_act_detail, fig_act_grid, fig_compare, fig_kernel_detail, fig_kernel_grid, fig_pairs,
                      fig_top_filters, norm_map, plot_locked)
from .kernels import channel_contributions, describe_filter
from .loading import LoadedModel, ModelLoader, NoConvError, export_yolo_stem, state_sha
from .regions import preprocess, select_region
from .report import arch_md, filter_md, kernel_values_df, layer_md, layers_df, stats_df, verify_md, verify_ok
from .stages import DEVICES, MAX_REGION, MODE_CROP, MODE_FULL, MODE_SCALED, NORMS, PER_PAGE, REGION_MODES, STAGES
