from bson import ObjectId

from src.config import CHUNK_VECTOR_INDEX, MEMORY_VECTOR_INDEX
from src.db import get_db
from src.embeddings import VoyageEmbeddings


def search_chunks(
    application_id: ObjectId,
    query: str,
    limit: int = 5,
    embeddings: VoyageEmbeddings | None = None,
) -> list[dict]:
    embedder = embeddings or VoyageEmbeddings()
    query_vector = embedder.embed_query(query)
    pipeline = [
        {
            "$vectorSearch": {
                "index": CHUNK_VECTOR_INDEX,
                "path": "embedding",
                "queryVector": query_vector,
                "numCandidates": max(limit * 10, 50),
                "limit": limit,
                "filter": {"applicationId": application_id},
            }
        },
        {
            "$project": {
                "text": 1,
                "page": 1,
                "chunkIndex": 1,
                "metadata": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    return list(get_db()["chunks"].aggregate(pipeline))


def search_memory(
    application_id: ObjectId,
    query: str,
    limit: int = 3,
    embeddings: VoyageEmbeddings | None = None,
) -> list[dict]:
    embedder = embeddings or VoyageEmbeddings()
    query_vector = embedder.embed_query(query)
    pipeline = [
        {
            "$vectorSearch": {
                "index": MEMORY_VECTOR_INDEX,
                "path": "embedding",
                "queryVector": query_vector,
                "numCandidates": max(limit * 10, 30),
                "limit": limit,
                "filter": {"applicationId": application_id},
            }
        },
        {
            "$project": {
                "role": 1,
                "content": 1,
                "turnIndex": 1,
                "metadata": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    return list(get_db()["agent_memory"].aggregate(pipeline))
