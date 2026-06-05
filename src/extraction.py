import json
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage

from src.grove_llm import get_llm
from src.schemas import MortgageV1, MortgageV2, SchemaVersion


def classify_schema(document_text: str) -> SchemaVersion:
    llm = get_llm()
    prompt = (
        "Does this mortgage application document contain information about dependents? "
        "Reply with only 'v2' if yes or 'v1' if no.\n\n"
        f"{document_text[:4000]}"
    )
    choice = llm.invoke(prompt).content.strip().lower()
    return "v2" if "v2" in choice else "v1"


def _coerce_extracted_data(raw: dict, schema_version: SchemaVersion) -> dict:
    if schema_version == "v2":
        model = MortgageV2.model_validate(raw)
    else:
        model = MortgageV1.model_validate(raw)
    data = model.model_dump()
    if isinstance(data.get("dateOfBirth"), datetime):
        data["dateOfBirth"] = data["dateOfBirth"]
    return data


def extract_fields(document_text: str, schema_version: SchemaVersion) -> dict:
    llm = get_llm()
    fields = (
        "fullName, dateOfBirth, currentAddress, employmentStatus, occupation, "
        "annualGrossIncome, contactPhone, emailAddress, nationalInsuranceNo"
    )
    if schema_version == "v2":
        fields += ", dependents"

    system = SystemMessage(
        content=(
            "Extract mortgage application fields from the document. "
            "Return valid JSON only. Use null for missing values. "
            "dateOfBirth must be ISO-8601 if present. annualGrossIncome and dependents must be integers."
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
    if response.startswith("```"):
        response = response.strip("`")
        if response.startswith("json"):
            response = response[4:]
        response = response.strip()

    raw = json.loads(response)
    return _coerce_extracted_data(raw, schema_version)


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
