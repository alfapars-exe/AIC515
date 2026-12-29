"""ui.presenters — servis sonuçlarını arayüz metnine çeviren saf işlevler (Markdown)."""
from __future__ import annotations

from ..domain.entities import DocumentInput, Sample
from ..domain.marker import MarkerScan
from ..domain.metrics import rectangularity

EMPTY_PIPELINE = "_Pipeline boş — orijinal görüntü._"


def _pixels(w, h) -> str:
    return f"{w}×{h} px ({w * h / 1e6:.2f} MP)"


def document_md(doc: DocumentInput) -> str:
    """Yüklü belgenin boyutu, GT maskesi ve authentic eşi."""
    img = doc.image
    h, w = img.shape[:2]
    s = f"**Boyut:** {_pixels(w, h)} · **kanal:** {1 if img.ndim == 2 else img.shape[2]}"
    if doc.mask is not None:
        m = doc.mask > 127
        s += f"  \n**GT maskesi:** {int(m.sum())} px (%{100 * m.mean():.2f} alan)"
        rect, bb = rectangularity(m)
        if bb:
            s += f", bbox {bb[2] - bb[0]}×{bb[3] - bb[1]} (dikdörtgensellik {rect:.2f})"
    if doc.authentic is not None:
        a = doc.authentic
        s += f"  \n**Authentic eş:** {a.shape[1]}×{a.shape[0]} " + ("✓ aynı boyut" if a.shape[:2] == img.shape[:2] else "⚠ boyut farklı")
    return s


def sample_md(sample: Sample) -> str:
    """Veri seti örneğinin künyesi."""
    meta = sample.meta
    h, w = sample.image.shape[:2]
    s = (f"**{meta.get('key')}** · {meta.get('source', '?')} · {meta.get('tool', '?')} · {meta.get('doc_type', '')} · "
         f"dil `{meta.get('language', '')}` · {_pixels(w, h)}")
    if meta.get("field"):
        s += (f"  \nDeğiştirilen alan `{meta['field']}`: `{meta.get('original', '')}` → `{meta.get('forged', '')}` · "
              f"alan dilimi {meta.get('area_bin', '')}")
    if sample.mask is not None:
        m = sample.mask > 127
        s += f"  \nGT (bbox) maskesi: {int(m.sum())} px (%{100 * m.mean():.2f})"
    return s + "  \nAuthentic eş: " + (f"`{meta.get('pair_name')}` ✓" if sample.authentic is not None
                                       else "yok (resmî test authentic'leri çoğunlukla ayna değildir)")


def steps_md(steps) -> str:
    if not steps:
        return EMPTY_PIPELINE
    return "\n".join(f"{i}. **{s['name']}** ({s['cat'].split('·')[1].strip()}) — {s['info']}" for i, s in enumerate(steps, 1))


def marker_md(scan: MarkerScan) -> str:
    s = f"Yeşil işaretçi pikseli: **{scan.total}**"
    if scan.ring is None:
        return s
    return (s + f" · bbox kenar halkasında (±6 px): **{scan.ring}** · bbox içinde: {scan.inside}  \n→ "
            + ("**kalıntı var** (eşik ≥20 px; sahtelerin %75,4'ünde görülen üretim-hattı artefaktı)" if scan.residue
               else "kalıntı eşiğin altında"))


def draft_saved_md(meta, folder) -> str:
    return (f"💾 Taslak kaydedildi: **{meta['name']}** ({meta['w']}×{meta['h']}" + (", maske" if meta["has_mask"] else "")
            + (", authentic eş" if meta["has_auth"] else "") + (f", {len(meta['steps'])} pipeline adımı" if meta["steps"] else "")
            + f") · kaynak: {meta['source']} · `{folder}`")


def draft_info_md(draft_id, draft) -> str:
    """Yüklenen taslağın künyesi + belge bilgisi + uyarılar."""
    meta = draft.meta
    return (f"📂 **Taslak:** {meta.get('name', draft_id)} · {meta.get('created', '')[:16].replace('T', ' ')}"
            + (f" · örnek `{meta['sample_key']}`" if meta.get("sample_key") else "") + "  \n" + document_md(draft.document)
            + "".join(f"  \n⚠ {w}" for w in draft.warnings))


def draft_loaded_md(draft_id, draft) -> str:
    return f"📂 Yüklendi: **{draft.meta.get('name', draft_id)}**" + (
        f" ({len(draft.steps)} pipeline adımı geri yüklendi)" if draft.steps else "")
