from bson import ObjectId

from src.db import get_db, get_gridfs


def reset_demo_data() -> dict:
    db = get_db()
    fs = get_gridfs()

    file_ids = [grid_file._id for grid_file in fs.find()]
    for file_id in file_ids:
        fs.delete(file_id)

    apps_deleted = db.applications.delete_many({}).deleted_count
    chunks_deleted = db.chunks.delete_many({}).deleted_count
    memory_deleted = db.agent_memory.delete_many({}).deleted_count

    # Safety net for orphaned GridFS metadata/chunks after partial deletes.
    fs_files_deleted = db["fs.files"].delete_many({}).deleted_count
    fs_chunks_deleted = db["fs.chunks"].delete_many({}).deleted_count

    return {
        "applications": apps_deleted,
        "chunks": chunks_deleted,
        "agent_memory": memory_deleted,
        "gridfs_files": len(file_ids),
        "fs_files_orphans": fs_files_deleted,
        "fs_chunks_orphans": fs_chunks_deleted,
    }


def delete_application(application_id: ObjectId) -> dict:
    db = get_db()
    fs = get_gridfs()
    application = db.applications.find_one({"_id": application_id})
    if not application:
        return {"deleted": False}

    deleted_files = 0
    for document_id in application.get("documentIds", []):
        if fs.exists(document_id):
            fs.delete(document_id)
            deleted_files += 1

    legacy_id = application.get("pdfReferenceId")
    if legacy_id and fs.exists(legacy_id):
        fs.delete(legacy_id)
        deleted_files += 1

    chunks_deleted = db.chunks.delete_many({"applicationId": application_id}).deleted_count
    memory_deleted = db.agent_memory.delete_many({"applicationId": application_id}).deleted_count
    db.applications.delete_one({"_id": application_id})

    return {
        "deleted": True,
        "chunks": chunks_deleted,
        "agent_memory": memory_deleted,
        "gridfs_files": deleted_files,
    }
