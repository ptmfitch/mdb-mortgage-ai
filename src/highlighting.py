import html
import re
from datetime import datetime

from src.schemas import FIELD_LABELS


def _format_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.strftime("%d/%m/%Y")
    return str(value)


def highlight_chunk_text(text: str, extracted_data: dict) -> tuple[str, list[str]]:
    highlighted = html.escape(text)
    matched_fields: list[str] = []

    values = []
    for field, value in extracted_data.items():
        formatted = _format_value(value)
        if formatted and len(formatted) >= 3:
            values.append((field, formatted))

    values.sort(key=lambda item: len(item[1]), reverse=True)

    for field, value in values:
        escaped_value = html.escape(value)
        pattern = re.compile(re.escape(value), re.IGNORECASE)
        if pattern.search(highlighted):
            highlighted = pattern.sub(
                f'<mark title="{FIELD_LABELS.get(field, field)}">{escaped_value}</mark>',
                highlighted,
                count=1,
            )
            matched_fields.append(field)

    return highlighted, matched_fields
