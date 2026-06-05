from typing import List

import requests
from langchain_core.embeddings import Embeddings

from src.config import Settings, get_settings

VOYAGE_EMBEDDINGS_URL = "https://ai.mongodb.com/v1/embeddings"


class VoyageEmbeddings(Embeddings):
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        response = requests.post(
            VOYAGE_EMBEDDINGS_URL,
            headers={
                "Authorization": f"Bearer {self.settings.voyage_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.settings.voyage_model,
                "input": texts,
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()["data"]
        return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]
