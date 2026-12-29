"""ui.launch — iki girişin (app.py, app_product.py) ortak sunucu ayarları: APP_PORT, APP_HOST, APP_NO_BROWSER."""
from __future__ import annotations

import os

from .design import THEME
from .mcp import mcp_available


def launch(demo, css: str, default_port: int, in_space: bool):
    demo.launch(server_name=os.environ.get("APP_HOST", "0.0.0.0" if in_space else "127.0.0.1"),
                server_port=int(os.environ.get("APP_PORT", default_port)),
                inbrowser=os.environ.get("APP_NO_BROWSER") is None and not in_space,
                css=css, theme=THEME, show_error=True, mcp_server=mcp_available())  # MCP: /gradio_api/mcp/ (araç: analyze_document)
