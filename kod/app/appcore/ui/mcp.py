"""ui.mcp — MCP aracı: `analyze_document` kaydı ve MCP sunucusunda yayımlanan araçların süzgeci."""
from __future__ import annotations

import base64
import importlib.util
import json

import cv2
import gradio as gr

from ..errors import AnalyzeError

MCP_TOOLS = ("/analyze_document",)   # MCP sunucusunda görünecek uç noktalar (diğer olaylar araç olarak yayımlanmaz)
OVERLAY_SIDE, OVERLAY_QUALITY = 768, 80


def _overlay_base64(img) -> str | None:
    s = OVERLAY_SIDE / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, OVERLAY_QUALITY])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def make_analyze_document(analyzer, images, reports):
    """REST/MCP uç noktası. İmza ve İngilizce docstring aracın istemcilere görünen şemasıdır; değiştirmeyin."""
    def analyze_document(image: str, profile: str = "standart", include_overlay: bool = False) -> str:
        """Analyze a document image (receipt, invoice, form) for AI-generated forgery and report the result as JSON.

        Runs an ensemble of forgery localizers trained on AIForge-Doc and returns a verdict with the suspicious regions.
        Verdict values: "SAHTE" (forged), "GERÇEK" (genuine), "BELİRSİZ" (models disagree). Result text is in Turkish.

        Args:
            image: The document image as an http(s) URL, a data:image/...;base64 URI, or raw base64 (PNG or JPG). When the server runs locally, an absolute file path is also accepted.
            profile: "standart" (3 models: box detector, U-Net segmenter, ResNet-18 patch classifier) or "hizli" (box detector only).
            include_overlay: If true, the result also carries "bindirme_jpeg_base64": the image with the suspicious regions marked and numbered (JPEG, longest side at most 768 px). Large; request it only when the marked image is needed.

        Returns:
            A JSON object (as text) with: karar (verdict), guven (confidence: yüksek/orta/düşük), ozet (summary), modeller (per-model score, calibrated threshold, decision and validation TPR/FPR), bolgeler (suspicious regions as pixel boxes x0,y0,x1,y1 with score), uyarilar (warnings), kapsam (scope and limitations), boyut (analyzed size) and dosyalar (server-side paths of the report files). On invalid input: {"hata": "<reason and how to fix>"}.
        """
        try:
            result, views = analyzer.analyze(images.load(image), profile)
        except AnalyzeError as e:
            return json.dumps({"hata": e.message}, ensure_ascii=False)
        result["dosyalar"] = reports.analysis(result, views)
        if include_overlay:
            encoded = _overlay_base64(views["bindirme"])
            if encoded:
                result["bindirme_jpeg_base64"] = encoded
        return json.dumps(result, ensure_ascii=False)

    return analyze_document


def register_document_tool(analyzer, images, reports):
    gr.api(make_analyze_document(analyzer, images, reports), api_name="analyze_document")


def restrict_mcp_tools(endpoints=MCP_TOOLS):
    """MCP sunucusunda yalnız `endpoints` uç noktaları araç olarak yayımlanır (REST API adları ve belgeleri değişmez).
    Gradio her herkese açık olayı araç yapar; araştırma sekmelerinin onlarca olayı bir MCP istemcisi için gürültüdür."""
    try:
        from gradio import mcp as _gmcp
        base = _gmcp.GradioMCPServer.get_tool_to_endpoint
        if getattr(base, "_aic_filtered", False):
            return True

        def get_tool_to_endpoint(self):
            return {t: e for t, e in base(self).items() if e in endpoints}

        get_tool_to_endpoint._aic_filtered = True
        _gmcp.GradioMCPServer.get_tool_to_endpoint = get_tool_to_endpoint
        return True
    except Exception as e:  # gradio[mcp] kurulu değilse uygulama MCP'siz açılır
        print(f"[ai515] MCP araç süzgeci uygulanamadı: {e}", flush=True)
        return False


def mcp_available() -> bool:
    return importlib.util.find_spec("mcp") is not None
