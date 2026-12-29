"""Birim testleri: veri seti, model ve GPU gerektirmez.   python -m pytest kod/tests/unit -q"""
import os
import sys
from pathlib import Path

APP = Path(os.environ.get("AI515_APP_DIR") or Path(__file__).resolve().parents[2] / "app")
sys.path[:0] = [str(APP), str(Path(__file__).resolve().parent)]
os.environ.setdefault("USERNAME", "user")
