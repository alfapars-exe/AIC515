"""xai.shap.task — SHAP işlerinin GPU görevi. ZeroGPU: modül düzeyi işlev, numpy + meta veri; açıklayıcılar görevin İÇİNDE kurulur
(bkz. infrastructure/gpu.py)."""
from __future__ import annotations

from ...runtime import gpu
from .runner import ExplanationRunner

MAX_CALL_S = 100          # ZeroGPU çağrı sınırı 120 s; pay bırakılır
_RUNNER: ExplanationRunner | None = None


def bind(runner: ExplanationRunner):
    global _RUNNER
    _RUNNER = runner


def _seconds(rgb, auth, jobs, cfg):
    return int(min(120, max(30, 15 + sum(_RUNNER.registry.seconds(t, cfg) for t in jobs))))


@gpu(duration=_seconds)
def _explain(rgb, auth, jobs, cfg):
    return _RUNNER.run(jobs, rgb, auth, cfg)


def explain(rgb, auth, jobs, cfg):
    """İşleri süre sınırına sığacak parçalara bölerek çalıştırır."""
    out, chunk, est = [], [], 0.0
    for t in jobs:
        c = _RUNNER.registry.seconds(t, cfg)
        if chunk and est + c > MAX_CALL_S:
            out += _explain(rgb, auth, chunk, cfg); chunk, est = [], 0.0
        chunk.append(t); est += c
    if chunk:
        out += _explain(rgb, auth, chunk, cfg)
    return out
