"""infrastructure.image_source — MCP/API girdisi (URL, data URI, base64, yerel yol) → RGB uint8."""
from __future__ import annotations

import base64
import ipaddress
import re
import socket
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from ..errors import AnalyzeError

MAX_BYTES = 40 * 2**20  # URL / base64 ile gelen dosya üst sınırı


def decode_image(buf: bytes):
    if len(buf) > MAX_BYTES:
        raise AnalyzeError(f"Dosya çok büyük ({len(buf) / 2**20:.0f} MB). Üst sınır {MAX_BYTES // 2**20} MB.")
    arr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise AnalyzeError("Dosya bir görüntü olarak çözülemedi. PNG ya da JPG gönderin.")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def is_public_host(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    for i in infos:
        ip = ipaddress.ip_address(i[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return True


class ImageSource:
    """`restricted` (Space): dosya yolu ve iç ağ adresleri reddedilir."""

    def __init__(self, restricted: bool):
        self.restricted = restricted

    def load(self, src: str):
        s = (src or "").strip()
        if not s:
            raise AnalyzeError("Görüntü verilmedi. Bir http(s) adresi, data URI ya da base64 veri gönderin.")
        if s.startswith("data:"):
            return self._from_data_uri(s)
        if re.match(r"^https?://", s, re.I):
            return self._from_url(s)
        if not self.restricted:
            p = Path(s[7:] if s.lower().startswith("file://") else s)
            if p.is_file():
                return decode_image(p.read_bytes())
        if len(s) > 256 and re.fullmatch(r"[A-Za-z0-9+/=\s]+", s):
            try:
                buf = base64.b64decode(s)
            except ValueError:
                buf = None
            if buf is not None:
                return decode_image(buf)
        raise AnalyzeError("Görüntü kaynağı anlaşılamadı. Bir http(s) adresi, data URI ya da base64 veri gönderin"
                           + ("." if self.restricted else " (yerelde dosya yolu da kabul edilir)."))

    @staticmethod
    def _from_data_uri(s):
        try:
            buf = base64.b64decode(s.split(",", 1)[1], validate=False)
        except (IndexError, ValueError):
            raise AnalyzeError("data URI çözülemedi. Biçim: data:image/png;base64,<veri>.")
        return decode_image(buf)

    def _from_url(self, s):
        if self.restricted and not is_public_host(urllib.parse.urlsplit(s).hostname or ""):
            raise AnalyzeError("Bu adres herkese açık bir sunucuya çözülmüyor. Herkese açık bir http(s) adresi gönderin.")
        req = urllib.request.Request(s, headers={"User-Agent": "ai515-analyze/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 — şema çağıran tarafta http(s) ile sınırlandı
                buf = r.read(MAX_BYTES + 1)
        except Exception as e:  # noqa: BLE001
            raise AnalyzeError(f"Görüntü indirilemedi ({type(e).__name__}). Adresin doğrudan görüntü dosyasına gittiğini doğrulayın.")
        return decode_image(buf)
