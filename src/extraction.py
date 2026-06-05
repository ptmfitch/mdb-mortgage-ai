import json
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage

from src.grove_llm import get_llm
from src.schemas import MortgageV1, MortgageV2, SchemaVersion


def _parse_llm_json(response: str) -> dict:
    if response.startswith("```"):
        response = response.strip("`")
        if response.startswith("json"):
            response = response[4:]
        response = response.strip()
    return json.loads(response)


def _coerce_extracted_data(raw: dict, schema_version: SchemaVersion) -> dict:
    if schema_version == "v2":
        model = MortgageV2.model_validate(raw)
    else:
        model = MortgageV1.model_validate(raw)
    data = model.model_dump()
    if isinstance(data.get("dateOfBirth"), datetime):
        data["dateOfBirth"] = data["dateOfBirth"]
    return data


def _split_fields_payload(raw: dict, schema_version: SchemaVersion) -> tuple[dict, dict[str, str]]:
    if "fields" not in raw:
        return _coerce_extracted_data(raw, schema_version), {}

    values: dict = {}
    raw_text: dict[str, str] = {}
    for field_name, field_data in raw["fields"].items():
        if isinstance(field_data, dict):
            values[field_name] = field_data.get("value")
            document_raw = field_data.get("rawText")
            if document_raw is not None and str(document_raw).strip():
                raw_text[field_name] = str(document_raw).strip()
        else:
            values[field_name] = field_data

    return _coerce_extracted_data(values, schema_version), raw_text


def extract_fields(document_text: str, schema_version: SchemaVersion) -> tuple[dict, dict[str, str]]:
    llm = get_llm()
    fields = (
        "fullName, dateOfBirth, currentAddress, employmentStatus, occupation, "
        "annualGrossIncome, contactPhone, emailAddress, nationalInsuranceNo"
    )
    if schema_version == "v2":
        fields += ", dependents"

    system = SystemMessage(
        content=(
            "Extract mortgage application fields from the document. Return valid JSON only.\n"
            "Use this structure:\n"
            "{\n"
            '  "fields": {\n'
            '    "fieldName": {"value": <normalized or null>, "rawText": <exact document substring or null>},\n'
            "    ...\n"
            "  }\n"
            "}\n"
            "For each field, value is the normalized parsed value; rawText is copied exactly "
            "as it appears in the document (same casing, punctuation, and spacing).\n"
            "dateOfBirth value must be ISO-8601 if present; rawText is the date string from the document.\n"
            "annualGrossIncome and dependents value must be integers; rawText is the number as shown."
        )
    )
    human = HumanMessage(
        content=(
            f"Schema version: {schema_version}\n"
            f"Fields: {fields}\n\n"
            f"Document:\n{document_text}"
        )
    )
    response = llm.invoke([system, human]).content.strip()
    raw = _parse_llm_json(response)
    return _split_fields_payload(raw, schema_version)


def classify_schema(document_text: str) -> SchemaVersion:
    llm = get_llm()
    prompt = (
        "Does this mortgage application document contain information about dependents? "
        "Reply with only 'v2' if yes or 'v1' if no.\n\n"
        f"{document_text[:4000]}"
    )
    choice = llm.invoke(prompt).content.strip().lower()
    return "v2" if "v2" in choice else "v1"


def merge_supplement(extracted_data: dict, field: str, value) -> dict:
    merged = dict(extracted_data)
    if field in {"annualGrossIncome", "dependents"}:
        merged[field] = int(value)
    elif field == "dateOfBirth":
        if isinstance(value, datetime):
            merged[field] = value
        else:
            merged[field] = datetime.fromisoformat(str(value))
    else:
        merged[field] = str(value)
    return merged
