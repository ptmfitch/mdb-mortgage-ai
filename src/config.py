import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

DATABASE_NAME = "MortgageLending"
CHUNK_VECTOR_INDEX = "chunk_vector_index"
MEMORY_VECTOR_INDEX = "memory_vector_index"


@dataclass(frozen=True)
class Settings:
    mongodb_uri: str
    grove_api_key: str
    grove_base_url: str
    grove_model: str
    voyage_api_key: str
    voyage_model: str
    voyage_embedding_dimensions: int


def get_settings() -> Settings:
    mongodb_uri = os.environ.get("MONGODB_URI", "")
    grove_api_key = os.environ.get("GROVE_API_KEY", "")
    voyage_api_key = os.environ.get("VOYAGE_API_KEY", "")

    if not mongodb_uri:
        raise ValueError("MONGODB_URI is not set")
    if not grove_api_key:
        raise ValueError("GROVE_API_KEY is not set")
    if not voyage_api_key:
        raise ValueError("VOYAGE_API_KEY is not set")

    return Settings(
        mongodb_uri=mongodb_uri,
        grove_api_key=grove_api_key,
        grove_base_url=os.environ.get(
            "GROVE_BASE_URL",
            "https://grove-gateway-prod.azure-api.net/grove-foundry-prod/openai/v1",
        ),
        grove_model=os.environ.get("GROVE_MODEL", "Mistral-Large-3"),
        voyage_api_key=voyage_api_key,
        voyage_model=os.environ.get("VOYAGE_MODEL", "voyage-3-lite"),
        voyage_embedding_dimensions=int(
            os.environ.get("VOYAGE_EMBEDDING_DIMENSIONS", "512")
        ),
    )
