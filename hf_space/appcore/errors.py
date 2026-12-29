"""appcore.errors — kullanıcıya gösterilebilir alan hataları.

Servisler ve domain yalnız bu aileyi fırlatır; arayüz katmanı (ui/errors.py) bunları gr.Error'a çevirir. İletiler Türkçedir ve
olduğu gibi gösterilir.
"""
from __future__ import annotations


class AppError(Exception):
    """Kullanıcıya iletisi gösterilecek beklenen hata."""

    @property
    def message(self) -> str:
        return str(self)


class InputError(AppError):
    """Eksik ya da geçersiz kullanıcı girdisi."""


class MissingPairError(InputError):
    """İşlem aynı boyutta bir authentic eş gerektiriyor."""


class ModelUnavailableError(AppError):
    """Seçilen model ya da çalışma zamanı (torch) kullanılamıyor."""


class AnalyzeError(InputError):
    """Belge analizi girdisi okunamadı ya da reddedildi."""
