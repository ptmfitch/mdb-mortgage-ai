import re
from datetime import datetime

import fitz
from bson import ObjectId

from src.schemas import FIELD_LABELS
from src.vector_search import search_chunks


def _format_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.strftime("%d %b %Y")
    return str(value)


def _search_variants(field: str, value) -> list[str]:
    if value is None:
        return []

    variants: list[str] = []
    if isinstance(value, datetime):
        variants.extend(
            [
                value.strftime("%d %b %Y"),
                value.strftime("%d %B %Y"),
                value.strftime("%d/%m/%Y"),
                value.strftime("%Y-%m-%d"),
                value.strftime("%d-%m-%Y"),
            ]
        )
    elif field in {"annualGrossIncome", "dependents"}:
        text = str(value)
        variants.append(text)
        if text.isdigit():
            variants.append(f"{int(text):,}")
    else:
        text = str(value).strip()
        if text:
            variants.append(text)

    deduped: list[str] = []
    seen: set[str] = set()
    for variant in variants:
        key = variant.casefold()
        if key not in seen and len(variant) >= 2:
            seen.add(key)
            deduped.append(variant)
    return deduped


def _snippet_around_match(text: str, match_text: str, radius: int = 80) -> str:
    pattern = re.compile(re.escape(match_text), re.IGNORECASE)
    found = pattern.search(text)
    if not found:
        return text[: radius * 2]
    start = max(found.start() - radius, 0)
    end = min(found.end() + radius, len(text))
    snippet = text[start:end].strip()
    if start > 0:
        snippet = f"...{snippet}"
    if end < len(text):
        snippet = f"{snippet}..."
    return snippet


def _find_raw_in_chunk(chunk_text: str, variant: str) -> str | None:
    pattern = re.compile(re.escape(variant), re.IGNORECASE)
    found = pattern.search(chunk_text)
    if found:
        return found.group(0)
    return None


def _resolve_raw_text(
    chunk_text: str,
    document_raw: str | None,
    variants: list[str],
) -> str | None:
    if document_raw:
        if document_raw.lower() in chunk_text.lower():
            return _find_raw_in_chunk(chunk_text, document_raw) or document_raw
        return document_raw
    for variant in variants:
        found = _find_raw_in_chunk(chunk_text, variant)
        if found:
            return found
    return None


def _match_chunk(chunks: list[dict], variants: list[str]) -> dict | None:
    for chunk in chunks:
        chunk_text = chunk.get("text", "")
        for variant in variants:
            if variant and variant.lower() in chunk_text.lower():
                raw_in_chunk = _find_raw_in_chunk(chunk_text, variant) or variant
                return {
                    "page": chunk.get("page"),
                    "chunkId": chunk.get("_id"),
                    "documentId": chunk.get("documentId"),
                    "matchText": variant,
                    "rawText": raw_in_chunk,
                    "snippet": _snippet_around_match(chunk_text, raw_in_chunk),
                }
    return None


def build_field_evidence(
    extracted_data: dict,
    chunks: list[dict],
    application_id: ObjectId | None = None,
    raw_text: dict[str, str] | None = None,
) -> dict:
    evidence: dict[str, dict] = {}
    document_raw_by_field = raw_text or {}
    for field, value in extracted_data.items():
        if value is None or (isinstance(value, str) and not value.strip()):
            continue

        document_raw = document_raw_by_field.get(field)
        variants = _search_variants(field, value)
        if document_raw:
            variants = _dedupe_terms([document_raw, *variants])

        match = _match_chunk(chunks, variants)
        if not match and application_id:
            label = FIELD_LABELS.get(field, field)
            query = f"{label}: {document_raw or variants[0]}" if variants else label
            results = search_chunks(application_id, query, limit=1)
            if results:
                top = results[0]
                chunk_text = top.get("text", "")
                primary = document_raw or (variants[0] if variants else _format_value(value))
                resolved_raw = _resolve_raw_text(chunk_text, document_raw, variants)
                snippet_source = resolved_raw or primary
                snippet = (
                    _snippet_around_match(chunk_text, snippet_source)
                    if snippet_source and snippet_source.lower() in chunk_text.lower()
                    else chunk_text[:200]
                )
                match = {
                    "page": top.get("page"),
                    "chunkId": top.get("_id"),
                    "documentId": top.get("documentId"),
                    "matchText": primary,
                    "rawText": resolved_raw or document_raw,
                    "snippet": snippet,
                    "source": "vector_search",
                }

        if match:
            if document_raw and not match.get("rawText"):
                match["rawText"] = document_raw
            match["source"] = match.get("source", "text_match")
            evidence[field] = match
    return evidence


def _dedupe_terms(terms: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for term in terms:
        cleaned = term.strip()
        if len(cleaned) < 2:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            deduped.append(cleaned)
    return deduped


def _page_search_variants(text: str) -> list[str]:
    text = text.strip().strip(".")
    if not text:
        return []

    variants = [text, " ".join(text.split())]
    if "," in text:
        variants.append(text.replace(",", ""))
    if "£" in text:
        variants.append(text.replace("£", ""))

    for part in re.split(r"[,;\n|]+", text):
        part = part.strip()
        if len(part) >= 3:
            variants.append(part)

    words = [word for word in re.findall(r"[\w£@.+-]+", text) if len(word) >= 2]
    if len(words) >= 2:
        variants.append(" ".join(words[:3]))
        variants.append(" ".join(words[-3:]))
    if len(words) >= 4:
        variants.append(" ".join(words[:5]))

    return _dedupe_terms(variants)


def _page_search_terms(
    match_text: str,
    snippet: str | None = None,
    field_label: str | None = None,
    raw_text: str | None = None,
) -> list[str]:
    terms: list[str] = []
    if raw_text:
        terms.extend(_page_search_variants(raw_text))
    for source in (match_text, field_label):
        if source:
            terms.extend(_page_search_variants(source))
    if not raw_text and snippet:
        terms.extend(_page_search_variants(snippet))
    return _dedupe_terms(terms)


def _find_rects_on_page(page: fitz.Page, terms: list[str]) -> list[fitz.Rect]:
    rects: list[fitz.Rect] = []
    for term in terms:
        for variant in _page_search_variants(term):
            found = page.search_for(variant)
            if found:
                rects.extend(found)
                break
    return rects


def _line_text(line: dict) -> str:
    return "".join(span.get("text", "") for span in line.get("spans", []))


def _clip_from_matching_lines(page: fitz.Page, terms: list[str]) -> fitz.Rect | None:
    lowered_terms = [term.casefold() for term in terms if term]
    if not lowered_terms:
        return None

    scored_lines: list[tuple[int, fitz.Rect]] = []
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_text = _line_text(line).casefold()
            if not line_text.strip():
                continue
            score = sum(1 for term in lowered_terms if term in line_text)
            if score:
                scored_lines.append((score, fitz.Rect(line["bbox"])))

    if not scored_lines:
        return None

    scored_lines.sort(key=lambda item: (item[0], -item[1].y0), reverse=True)
    anchor = scored_lines[0][1]
    anchor_mid = (anchor.y0 + anchor.y1) / 2
    line_height = max(anchor.height, 8)

    selected = [rect for score, rect in scored_lines if abs(((rect.y0 + rect.y1) / 2) - anchor_mid) <= line_height * 8]
    if not selected:
        selected = [anchor]

    clip = selected[0]
    for rect in selected[1:]:
        clip |= rect
    return clip


def _cluster_rects(rects: list[fitz.Rect], gap: float = 36) -> list[fitz.Rect]:
    if not rects:
        return []

    ordered = sorted(rects, key=lambda rect: (rect.y0, rect.x0))
    clusters: list[fitz.Rect] = []
    current = fitz.Rect(ordered[0])

    for rect in ordered[1:]:
        expanded = current + (0, -gap, 0, gap)
        if expanded.intersects(rect):
            current |= rect
        else:
            clusters.append(current)
            current = fitz.Rect(rect)
    clusters.append(current)
    return clusters


def _best_clip_from_rects(page: fitz.Page, rects: list[fitz.Rect]) -> fitz.Rect | None:
    if not rects:
        return None

    page_rect = page.rect
    page_area = page_rect.width * page_rect.height
    clusters = _cluster_rects(rects)
    clusters.sort(key=lambda clip: clip.get_area(), reverse=True)

    for clip in clusters:
        if clip.get_area() <= page_area * 0.65:
            return clip
    return clusters[0]


def _cap_clip_size(page: fitz.Page, clip: fitz.Rect, max_height_ratio: float = 0.42) -> fitz.Rect:
    page_rect = page.rect
    max_height = page_rect.height * max_height_ratio
    if clip.height <= max_height:
        return clip

    center_y = (clip.y0 + clip.y1) / 2
    half_height = max_height / 2
    capped = fitz.Rect(clip.x0, center_y - half_height, clip.x1, center_y + half_height)
    return capped & page_rect


def _evidence_clip(
    page: fitz.Page,
    match_text: str,
    snippet: str | None = None,
    field_label: str | None = None,
    raw_text: str | None = None,
) -> fitz.Rect | None:
    terms = _page_search_terms(
        match_text,
        snippet=snippet,
        field_label=field_label,
        raw_text=raw_text,
    )
    rects = _find_rects_on_page(page, terms)
    clip = _best_clip_from_rects(page, rects)

    if clip is None or clip.get_area() > page.rect.get_area() * 0.65:
        line_clip = _clip_from_matching_lines(page, terms)
        if line_clip is not None:
            clip = line_clip

    if clip is None:
        return None

    clip = clip + (-36, -48, 36, 48)
    clip &= page.rect
    return _cap_clip_size(page, clip)


def render_page_evidence(
    pdf_bytes: bytes,
    page_num: int,
    match_text: str,
    *,
    snippet: str | None = None,
    field_label: str | None = None,
    raw_text: str | None = None,
    zoom: float = 2.0,
) -> bytes | None:
    if not pdf_bytes or not page_num or not (raw_text or match_text):
        return None

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page_index = max(page_num - 1, 0)
        if page_index >= doc.page_count:
            return None

        page = doc[page_index]
        clip = _evidence_clip(
            page,
            match_text,
            snippet=snippet,
            field_label=field_label,
            raw_text=raw_text,
        )
        matrix = fitz.Matrix(zoom, zoom)
        if clip is None:
            return None

        pixmap = page.get_pixmap(matrix=matrix, clip=clip, alpha=False)
        return pixmap.tobytes("png")
    finally:
        doc.close()


def evidence_image_from_application(
    application: dict,
    field: str,
    pdf_bytes: bytes | None,
) -> bytes | None:
    evidence = application.get("fieldEvidence", {}).get(field)
    if not evidence or not pdf_bytes:
        return None
    page = evidence.get("page")
    match_text = evidence.get("matchText")
    raw_text = evidence.get("rawText")
    if not page or not (raw_text or match_text):
        return None
    return render_page_evidence(
        pdf_bytes,
        page,
        match_text or raw_text,
        snippet=evidence.get("snippet"),
        field_label=FIELD_LABELS.get(field, field),
        raw_text=raw_text,
    )
