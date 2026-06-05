from functools import lru_cache

import gridfs
import pymongo
from bson import ObjectId

from src.config import DATABASE_NAME, Settings, get_settings


@lru_cache
def get_client() -> pymongo.MongoClient:
    settings = get_settings()
    return pymongo.MongoClient(settings.mongodb_uri)


def get_db(settings: Settings | None = None):
    _ = settings
    return get_client()[DATABASE_NAME]


def get_gridfs(settings: Settings | None = None) -> gridfs.GridFS:
    return gridfs.GridFS(get_db(settings))


def oid(value: str | ObjectId) -> ObjectId:
    if isinstance(value, ObjectId):
        return value
    return ObjectId(value)
