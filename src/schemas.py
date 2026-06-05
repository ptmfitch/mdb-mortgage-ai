from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

V1_REQUIRED_FIELDS = [
    "fullName",
    "dateOfBirth",
    "currentAddress",
    "employmentStatus",
    "occupation",
    "annualGrossIncome",
    "contactPhone",
    "emailAddress",
    "nationalInsuranceNo",
]

V2_REQUIRED_FIELDS = V1_REQUIRED_FIELDS + ["dependents"]

FIELD_LABELS = {
    "fullName": "Full Name",
    "dateOfBirth": "Date of Birth",
    "currentAddress": "Current Address",
    "employmentStatus": "Employment Status",
    "occupation": "Occupation",
    "annualGrossIncome": "Annual Gross Income",
    "contactPhone": "Contact Phone",
    "emailAddress": "Email Address",
    "nationalInsuranceNo": "National Insurance No",
    "dependents": "Dependents",
}


class MortgageV1(BaseModel):
    fullName: str | None = None
    dateOfBirth: datetime | None = None
    currentAddress: str | None = None
    employmentStatus: str | None = None
    occupation: str | None = None
    annualGrossIncome: int | None = None
    contactPhone: str | None = None
    emailAddress: str | None = None
    nationalInsuranceNo: str | None = None


class MortgageV2(MortgageV1):
    dependents: int | None = None


SchemaVersion = Literal["v1", "v2"]


def get_required_fields(schema_version: SchemaVersion) -> list[str]:
    return V2_REQUIRED_FIELDS if schema_version == "v2" else V1_REQUIRED_FIELDS


def find_missing_fields(
    extracted_data: dict, schema_version: SchemaVersion
) -> list[str]:
    missing = []
    for field in get_required_fields(schema_version):
        value = extracted_data.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(field)
    return missing
