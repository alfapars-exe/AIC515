"""domain.preprocessing.registry — ön işleme işlemlerinin kaydı.

Yeni işlem eklemek: ilgili kategori modülünde `@op(...)` ile süslenmiş bir işlev yazmak yeterlidir.
İşlev imzası: f(img_u8, p1, p2, p3, mode) -> (out_u8, bilgi). `needs_reference=True` ise authentic eş altıncı argümandır.
Kategori ve işlem adları kalıcı sözleşmedir: kayıtlı taslaklar ve PRESETS bu adlarla arar.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional


class Param(NamedTuple):
    key: str
    label: str
    minimum: float
    maximum: float
    step: float
    default: float


@dataclass(frozen=True)
class Operation:
    category: str
    name: str
    fn: Callable
    params: tuple = ()
    modes: Optional[tuple] = None
    doc: str = ""
    needs_reference: bool = False

    def apply(self, img, p1, p2, p3, mode, reference=None):
        if self.needs_reference:
            return self.fn(img, p1, p2, p3, mode, reference)
        return self.fn(img, p1, p2, p3, mode)

    def defaults(self) -> list:
        """Üç kaydırıcının varsayılanları (tanımsız olanlar 0)."""
        return [p.default for p in self.params] + [0] * (3 - len(self.params))

    @property
    def default_mode(self):
        return self.modes[0] if self.modes else None


class OperationRegistry:
    def __init__(self):
        self._ops: dict[str, dict[str, Operation]] = {}

    def operation(self, category, name, params=(), modes=None, doc="", needs_reference=False):
        def deco(fn):
            self._ops.setdefault(category, {})[name] = Operation(
                category, name, fn, tuple(Param(*p) for p in params), tuple(modes) if modes else None, doc, needs_reference)
            return fn
        return deco

    @property
    def categories(self) -> list[str]:
        return list(self._ops)

    def names(self, category) -> list[str]:
        return list(self._ops[category])

    def get(self, category, name) -> Operation:
        return self._ops[category][name]

    def __iter__(self):
        return (o for d in self._ops.values() for o in d.values())


OPERATIONS = OperationRegistry()
op = OPERATIONS.operation
