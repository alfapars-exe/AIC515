"""ui.zoom — .xai-zoom görüntülerinde tekerlekle yakınlaştırma, sürükleyerek kaydırma, çift tıkla sıfırlama."""

# Büyük, en-boy korumalı görüntü kutuları; yakınlaştırılabilir görüntülerde imleç ipucu
ZOOM_CSS = """
.xai-zoom .image-frame, .xai-zoom [data-testid="image"] {overflow:hidden !important;}
.xai-zoom img {object-fit:contain !important; cursor:zoom-in; user-select:none; -webkit-user-drag:none;}
.xai-zoom-note {font-size:.8em; opacity:.7}
"""

# Fare tekerleği: imleç noktası çevresinde yakınlaştırma (1–32×) · sürükleme: kaydırma · çift tık: sıfırlama.
# Gradio görüntüyü yenilediğinde (yeni src) dönüşüm sıfırlanır. Tam ekran için bileşenin kendi düğmesi kullanılır.
ZOOM_JS = """
() => {
  if (window.__xaiZoom) return; window.__xaiZoom = true;
  const init = (img) => {
    if (img.dataset.xz) return; img.dataset.xz = '1';
    let s = 1, tx = 0, ty = 0, drag = null;
    const box = img.parentElement; if (!box) return;
    box.style.overflow = 'hidden';
    const apply = () => { img.style.transformOrigin = '0 0'; img.style.transform = `translate(${tx}px,${ty}px) scale(${s})`;
                          img.style.cursor = s > 1 ? (drag ? 'grabbing' : 'grab') : 'zoom-in'; };
    const reset = () => { s = 1; tx = 0; ty = 0; apply(); };
    box.addEventListener('wheel', (e) => {
      if (!e.target || e.target !== img) return;
      e.preventDefault();
      const r = img.getBoundingClientRect();
      const px = e.clientX - r.left, py = e.clientY - r.top;
      const ns = Math.min(32, Math.max(1, s * (e.deltaY < 0 ? 1.25 : 0.8)));
      const k = ns / s; tx -= px * (k - 1); ty -= py * (k - 1); s = ns;
      if (s === 1) { tx = 0; ty = 0; }
      apply();
    }, {passive: false});
    img.addEventListener('mousedown', (e) => { if (s <= 1) return; e.preventDefault(); drag = {x: e.clientX, y: e.clientY}; apply(); });
    window.addEventListener('mousemove', (e) => { if (!drag) return; tx += e.clientX - drag.x; ty += e.clientY - drag.y;
                                                  drag = {x: e.clientX, y: e.clientY}; apply(); });
    window.addEventListener('mouseup', () => { if (drag) { drag = null; apply(); } });
    img.addEventListener('dblclick', reset);
    img.addEventListener('load', reset);
  };
  const scan = () => document.querySelectorAll('.xai-zoom img').forEach(init);
  new MutationObserver(scan).observe(document.body, {childList: true, subtree: true});
  scan();
}
"""
