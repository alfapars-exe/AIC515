"""xai.shap.families — model ailesi başına SHAP desteği. Yeni aile: FamilyExplainer alt sınıfı + EXPLAINERS'a bir satır."""
from .resnet import ResNetExplainer
from .segmentation import SegmentationExplainer
from .yolo import YoloExplainer

EXPLAINERS = (ResNetExplainer, SegmentationExplainer, YoloExplainer)   # XAI model listesinin sırası
