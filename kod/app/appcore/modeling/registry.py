"""modeling.registry — aile kaydı."""
from __future__ import annotations

from .base import ModelFamily

FAMILIES: list[ModelFamily] = []


def register_family(cls):
    FAMILIES.append(cls())
    return cls
