"""ui.tabs.base — laboratuvar sekmesi arayüzü."""
from __future__ import annotations

from abc import ABC, abstractmethod

import gradio as gr


class LabTab(ABC):
    """build() bileşenleri kurar, wire() olayları bağlar. İkisi ayrıdır: olaylar başka sekmelerin bileşenlerini de günceller."""

    title: str

    def render(self, state):
        with gr.Tab(self.title):
            self.build(state)

    @abstractmethod
    def build(self, state): ...

    def wire(self, state, views):
        """Olay bağlantısı olmayan sekme bunu yazmaz."""
