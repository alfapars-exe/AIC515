"""Katman kuralları: bağımlılıklar yalnız içeri doğru gider (ui → services → domain ← infrastructure / modeling / xai)."""
import ast
import os
from pathlib import Path

import pytest

APP = Path(os.environ.get("AI515_APP_DIR") or Path(__file__).resolve().parents[2] / "app")
CORE = APP / "appcore"
HEAVY = {"torch", "torchvision", "ultralytics", "segmentation_models_pytorch", "shap", "spaces"}

# katman → (yasak dış paketler, yasak iç katmanlar)
RULES = {
    "domain": (HEAVY | {"gradio", "matplotlib"}, {"services", "infrastructure", "modeling", "xai", "ui", "container", "runtime", "settings"}),
    "services": (HEAVY | {"gradio"}, {"infrastructure", "modeling", "xai", "ui", "container", "runtime"}),
    "infrastructure": ({"gradio"}, {"services", "ui", "container"}),
    "modeling": ({"gradio", "shap"}, {"services", "ui", "container", "infrastructure", "xai"}),
    "xai": ({"gradio"}, {"services", "ui", "container"}),
    "ui": (HEAVY, {"infrastructure", "container"}),
}


def imports(path):
    """(dış paketler, appcore içi katmanlar) — işlev içindeki içe aktarmalar dahil."""
    package = ("appcore",) + path.relative_to(CORE).parent.parts
    outer, inner = set(), set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = ".".join(package[:len(package) - node.level + 1]) if node.level else ""
            module = ".".join(x for x in (base, node.module) if x)
            names = [f"{module}.{a.name}" for a in node.names]
        else:
            continue
        for n in names:
            parts = n.split(".")
            if parts[0] == "appcore":
                inner.add(parts[1] if len(parts) > 1 else "")
            else:
                outer.add(parts[0])
    return outer, inner


@pytest.mark.parametrize("layer", RULES)
def test_layer_dependencies(layer):
    files = sorted((CORE / layer).rglob("*.py"))
    assert files
    bad_outer, bad_inner = RULES[layer]
    problems = []
    for f in files:
        outer, inner = imports(f)
        hits = (outer & bad_outer) | (inner & (bad_inner - {layer}))
        if hits:
            problems.append(f"{f.relative_to(CORE)}: {sorted(hits)}")
    assert not problems, "\n".join(problems)


def test_no_star_imports():
    bad = [str(f.relative_to(APP)) for f in APP.rglob("*.py")
           for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))) if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)]
    assert not bad
