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


def _match_chunk(chunks: list[dict], variants: list[str]) -> dict | None:
    for chunk in chunks:
        chunk_text = chunk.get("text", "")
        for variant in variants:
            if variant and variant.lower() in chunk_text.lower():
                return {
                    "page": chunk.get("page"),
                    "chunkId": chunk.get("_id"),
                    "documentId": chunk.get("documentId"),
                    "matchText": variant,
                    "snippet": _snippet_around_match(chunk_text, variant),
                }
    return None


def build_field_evidence(
    extracted_data: dict,
    chunks: list[dict],
    application_id: ObjectId | None = None,
) -> dict:
    evidence: dict[str, dict] = {}
    for field, value in extracted_data.items():
        if value is None or (isinstance(value, str) and not value.strip()):
            continue

        variants = _search_variants(field, value)
        match = _match_chunk(chunks, variants)
        if not match and application_id:
            label = FIELD_LABELS.get(field, field)
            query = f"{label}: {variants[0]}" if variants else label
            results = search_chunks(application_id, query, limit=1)
            if results:
                top = results[0]
                match = {
                    "page": top.get("page"),
                    "chunkId": top.get("_id"),
                    "documentId": top.get("documentId"),
                    "matchText": variants[0] if variants else _format_value(value),
                    "snippet": top.get("text", "")[:160],
                    "source": "vector_search",
                }

        if match:
            match["source"] = match.get("source", "text_match")
            evidence[field] = match
    return evidence


def render_page_evidence(
    pdf_bytes: bytes,
    page_num: int,
    match_text: str,
    zoom: float = 2.0,
) -> bytes | None:
    if not pdf_bytes or not page_num or not match_text:
        return None

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page_index = max(page_num - 1, 0)
        if page_index >= doc.page_count:
            return None

        page = doc[page_index]
        rects = []
        for variant in {match_text, match_text.strip()}:
            if variant:
                rects.extend(page.search_for(variant))

        matrix = fitz.Matrix(zoom, zoom)
        if rects:
            clip = rects[0]
            for rect in rects[1:]:
                clip |= rect
            clip = clip + (-24, -24, 24, 24)
            clip &= page.rect
            pixmap = page.get_pixmap(matrix=matrix, clip=clip, alpha=False)
        else:
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)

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
    if not page or not match_text:
        return None
    return render_page_evidence(pdf_bytes, page, match_text)
