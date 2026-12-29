"""ui.errors — alan hatalarını (AppError) Gradio bildirimine çeviren tek yer."""
from __future__ import annotations

import functools
import inspect

import gradio as gr

from ..errors import AppError


def shows_errors(fn):
    """Olay işleyicisini sarar: AppError → gr.Error. İmza korunur (Gradio parametre adlarını API belgesine yazar)."""
    if inspect.isgeneratorfunction(fn):
        @functools.wraps(fn)
        def stream(*a, **k):
            try:
                yield from fn(*a, **k)
            except AppError as e:
                raise gr.Error(e.message) from e
        return stream

    @functools.wraps(fn)
    def call(*a, **k):
        try:
            return fn(*a, **k)
        except AppError as e:
            raise gr.Error(e.message) from e
    return call


def warn(messages):
    for m in messages:
        gr.Warning(m)
