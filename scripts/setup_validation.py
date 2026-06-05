#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATABASE_NAME
from src.db import get_client

shared_fields = {
    "fullName": {"bsonType": "string"},
    "annualGrossIncome": {"bsonType": "int", "minimum": 0},
    "dateOfBirth": {"bsonType": "date"},
}

validator = {
    "$jsonSchema": {
        "bsonType": "object",
        "properties": {
            "processingStatus": {
                "enum": [
                    "UPLOADED",
                    "PROCESSING",
                    "INCOMPLETE",
                    "READY",
                    "APPROVED",
                    "REJECTED",
                    "NEW",
                    "EXTRACTED",
                ]
            },
            "schemaVersion": {"enum": ["v1", "v2"]},
            "extractedData": {"bsonType": "object"},
        },
        "anyOf": [
            {
                "description": "In-progress applications do not require extracted data yet",
                "properties": {
                    "processingStatus": {
                        "enum": [
                            "UPLOADED",
                            "PROCESSING",
                            "INCOMPLETE",
                            "READY",
                            "NEW",
                        ]
                    }
                },
            },
            {
                "description": "Completed v1 extraction",
                "required": ["extractedData", "schemaVersion"],
                "properties": {
                    "schemaVersion": {"enum": ["v1"]},
                    "extractedData": {
                        "bsonType": "object",
                        "required": ["fullName", "annualGrossIncome", "dateOfBirth"],
                        "properties": {**shared_fields},
                    },
                },
            },
            {
                "description": "Completed v2 extraction",
                "required": ["extractedData", "schemaVersion"],
                "properties": {
                    "schemaVersion": {"enum": ["v2"]},
                    "extractedData": {
                        "bsonType": "object",
                        "required": ["fullName", "annualGrossIncome", "dateOfBirth", "dependents"],
                        "properties": {
                            **shared_fields,
                            "dependents": {"bsonType": "int"},
                        },
                    },
                },
            },
        ],
    }
}


def main() -> None:
    db = get_client()[DATABASE_NAME]
    if "applications" not in db.list_collection_names():
        db.create_collection("applications")
        print("Created collection 'applications'.")
    db.command("collMod", "applications", validator=validator)
    print("Applied JSON Schema validation to applications collection.")


if __name__ == "__main__":
    main()
