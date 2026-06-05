from datetime import datetime

from bson import ObjectId

from src.db import get_db
from src.embeddings import VoyageEmbeddings
from src.vector_search import search_memory


def get_next_turn_index(application_id: ObjectId) -> int:
    latest = get_db()["agent_memory"].find_one(
        {"applicationId": application_id},
        sort=[("turnIndex", -1)],
        projection={"turnIndex": 1},
    )
    if not latest:
        return 0
    return latest["turnIndex"] + 1


def store_turn(
    application_id: ObjectId,
    role: str,
    content: str,
    action: str,
    cited_chunk_ids: list[ObjectId] | None = None,
    fields_discussed: list[str] | None = None,
    embeddings: VoyageEmbeddings | None = None,
) -> ObjectId:
    embedder = embeddings or VoyageEmbeddings()
    turn_index = get_next_turn_index(application_id)
    doc = {
        "applicationId": application_id,
        "turnIndex": turn_index,
        "role": role,
        "content": content,
        "embedding": embedder.embed_query(content),
        "createdAt": datetime.utcnow(),
        "metadata": {
            "action": action,
            "citedChunkIds": cited_chunk_ids or [],
            "fieldsDiscussed": fields_discussed or [],
        },
    }
    result = get_db()["agent_memory"].insert_one(doc)
    return result.inserted_id


def list_qa_turns(application_id: ObjectId, limit: int = 8) -> list[dict]:
    turns = list(
        get_db()["agent_memory"]
        .find({"applicationId": application_id, "metadata.action": "qa"})
        .sort("turnIndex", -1)
        .limit(limit)
    )
    turns.reverse()
    return turns


def list_turns(application_id: ObjectId) -> list[dict]:
    return list(
        get_db()["agent_memory"]
        .find({"applicationId": application_id})
        .sort("turnIndex", 1)
    )


def recall_turns(
    application_id: ObjectId,
    query: str,
    limit: int = 3,
    embeddings: VoyageEmbeddings | None = None,
) -> list[dict]:
    return search_memory(application_id, query, limit=limit, embeddings=embeddings)
