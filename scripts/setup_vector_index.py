#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    CHUNK_VECTOR_INDEX,
    DATABASE_NAME,
    MEMORY_VECTOR_INDEX,
    get_settings,
)
from src.db import get_client


def index_exists(collection, index_name: str) -> bool:
    for index in collection.list_search_indexes():
        if index.get("name") == index_name:
            return True
    return False


def create_vector_index(collection, index_name: str, dimensions: int) -> None:
    if index_exists(collection, index_name):
        print(f"Index '{index_name}' already exists on {collection.name}; skipping.")
        return

    collection.create_search_index(
        {
            "name": index_name,
            "type": "vectorSearch",
            "definition": {
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": dimensions,
                        "similarity": "cosine",
                    },
                    {
                        "type": "filter",
                        "path": "applicationId",
                    },
                ]
            },
        }
    )
    print(f"Created index '{index_name}' on {collection.name}.")


def ensure_collection(db, name: str):
    if name not in db.list_collection_names():
        db.create_collection(name)
        print(f"Created collection '{name}'.")


def main() -> None:
    settings = get_settings()
    db = get_client()[DATABASE_NAME]
    dimensions = settings.voyage_embedding_dimensions

    ensure_collection(db, "chunks")
    ensure_collection(db, "agent_memory")
    create_vector_index(db.chunks, CHUNK_VECTOR_INDEX, dimensions)
    create_vector_index(db.agent_memory, MEMORY_VECTOR_INDEX, dimensions)
    print("Vector index setup complete.")


if __name__ == "__main__":
    main()
