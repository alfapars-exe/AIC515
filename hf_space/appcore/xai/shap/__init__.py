"""appcore.xai.shap — SHAP tabanlı açıklamalar.

Tasarım ilkeleri
  * Açıklama, çıkarımın KENDİ ön işleme ve ileri geçiş işlevlerini kullanır (modeling.windows, modeling.segmentation).
  * Açıklanan şey her zaman modelin gerçek çıktısından türetilmiş, olasılık ölçeğinde SKALER bir hedeftir — bkz. targets.py.
  * Desteklenmeyen model için sahte SHAP üretilmez; açık bir hata/durum döner.

Modüller: specs · targets · config · results · families/ (aile başına hedefler + değerlendiriciler) · window (pencere açıklayıcıları) ·
grid (ızgara maskeli Partition) · registry · runner · manager · viz · viewer · compare · export   (ayrıntı: docs/XAI.md)
"""
