from datetime import datetime
from typing import TypedDict

from bson import ObjectId
from langgraph.graph import END, StateGraph

from src.chunking import chunk_pages, embed_chunks, extract_pages
from src.db import get_db, get_gridfs
from src.embeddings import VoyageEmbeddings
from src.evidence import build_field_evidence
from src.extraction import classify_schema, extract_fields, merge_supplement
from src.grove_llm import get_llm
from src.memory import list_qa_turns, list_turns, recall_turns, store_turn
from src.processing_progress import report
from src.schemas import FIELD_LABELS, find_missing_fields

READY_FOR_APPROVAL_MESSAGE = (
    "Your application is complete. The agent has everything needed and can send it for approval."
)
from src.vector_search import search_chunks


class ProcessState(TypedDict, total=False):
    application_id: ObjectId
    pdf_bytes: bytes
    document_id: ObjectId
    filename: str
    document_text: str
    schema_version: str
    extracted_data: dict
    extracted_raw_text: dict[str, str]
    missing_fields: list[str]
    status: str
    message: str


def create_application(filename: str) -> ObjectId:
    borrower_name = filename.replace(".pdf", "").replace("Mortgage Application - ", "").strip()
    doc = {
        "borrowerName": borrower_name or "Unknown Applicant",
        "processingStatus": "UPLOADED",
        "documentIds": [],
        "supplementalInputs": [],
        "missingFields": [],
        "receivedAt": datetime.utcnow(),
    }
    result = get_db().applications.insert_one(doc)
    borrower = borrower_name or "Unknown Applicant"
    report(
        "create_application",
        application_id=result.inserted_id,
        borrower_name=borrower,
    )
    return result.inserted_id


def _ingest_document(state: ProcessState) -> ProcessState:
    db = get_db()
    fs = get_gridfs()
    application_id = state["application_id"]
    pdf_bytes = state["pdf_bytes"]
    filename = state["filename"]

    db.applications.update_one(
        {"_id": application_id},
        {"$set": {"processingStatus": "PROCESSING"}},
    )

    document_id = fs.put(pdf_bytes, filename=filename)
    report("gridfs_upload", document_id=document_id, filename=filename)

    pages = extract_pages(pdf_bytes)
    report("extract_pages", page_count=len(pages))

    chunks = chunk_pages(pages)
    report("chunk_pages", chunk_count=len(chunks))

    embeddings = embed_chunks(chunks, VoyageEmbeddings())
    embedding_dims = len(embeddings[0]) if embeddings else 0
    report("embed_chunks", chunk_count=len(chunks), embedding_dims=embedding_dims)

    chunk_docs = []
    for chunk, embedding in zip(chunks, embeddings):
        chunk_docs.append(
            {
                "applicationId": application_id,
                "documentId": document_id,
                "chunkIndex": chunk.chunk_index,
                "text": chunk.text,
                "page": chunk.page,
                "embedding": embedding,
                "metadata": {"filename": filename},
            }
        )
    if chunk_docs:
        db.chunks.insert_many(chunk_docs)
    report("insert_chunks", chunk_count=len(chunk_docs), embedding_dims=embedding_dims)

    document_text = "\n\n".join(page.text for page in pages)
    db.applications.update_one(
        {"_id": application_id},
        {
            "$set": {"pdfReferenceId": document_id},
            "$addToSet": {"documentIds": document_id},
        },
    )

    return {
        **state,
        "document_id": document_id,
        "document_text": document_text,
    }


def _classify_schema(state: ProcessState) -> ProcessState:
    schema_version = classify_schema(state["document_text"])
    report("classify_schema", schema_version=schema_version)
    return {**state, "schema_version": schema_version}


def _extract_fields(state: ProcessState) -> ProcessState:
    extracted_data, extracted_raw_text = extract_fields(
        state["document_text"],
        state["schema_version"],
    )
    field_count = sum(1 for value in extracted_data.values() if value is not None)
    report(
        "extract_fields",
        schema_version=state["schema_version"],
        field_count=field_count,
    )
    return {
        **state,
        "extracted_data": extracted_data,
        "extracted_raw_text": extracted_raw_text,
    }


def _check_completeness(state: ProcessState) -> ProcessState:
    missing_fields = find_missing_fields(state["extracted_data"], state["schema_version"])
    status = "READY" if not missing_fields else "INCOMPLETE"
    if missing_fields:
        labels = ", ".join(FIELD_LABELS.get(field, field) for field in missing_fields)
        message = (
            f"Extraction complete, but these fields are still missing: {labels}. "
            "Upload another document or provide the values in the review tab."
        )
    else:
        message = READY_FOR_APPROVAL_MESSAGE

    db = get_db()
    chunks = list(db.chunks.find({"applicationId": state["application_id"]}))
    field_evidence = build_field_evidence(
        state["extracted_data"],
        chunks,
        application_id=state["application_id"],
        raw_text=state.get("extracted_raw_text"),
    )
    db.applications.update_one(
        {"_id": state["application_id"]},
        {
            "$set": {
                "schemaVersion": state["schema_version"],
                "extractedData": state["extracted_data"],
                "extractedRawText": state.get("extracted_raw_text", {}),
                "fieldEvidence": field_evidence,
                "missingFields": missing_fields,
                "processingStatus": status,
                "extractedAt": datetime.utcnow(),
            }
        },
    )

    report(
        "check_completeness",
        status=status,
        missing_count=len(missing_fields),
    )

    store_turn(
        state["application_id"],
        role="assistant" if status == "READY" else "system",
        content=message,
        action="extract_status",
        fields_discussed=missing_fields,
    )

    return {
        **state,
        "missing_fields": missing_fields,
        "status": status,
        "message": message,
    }


def build_process_graph():
    graph = StateGraph(ProcessState)
    graph.add_node("ingest_document", _ingest_document)
    graph.add_node("classify_schema", _classify_schema)
    graph.add_node("extract_fields", _extract_fields)
    graph.add_node("check_completeness", _check_completeness)
    graph.set_entry_point("ingest_document")
    graph.add_edge("ingest_document", "classify_schema")
    graph.add_edge("classify_schema", "extract_fields")
    graph.add_edge("extract_fields", "check_completeness")
    graph.add_edge("check_completeness", END)
    return graph.compile()


def process_uploaded_pdf(application_id: ObjectId, pdf_bytes: bytes, filename: str) -> ProcessState:
    graph = build_process_graph()
    return graph.invoke(
        {
            "application_id": application_id,
            "pdf_bytes": pdf_bytes,
            "filename": filename,
        }
    )


def process_supplement_pdf(application_id: ObjectId, pdf_bytes: bytes, filename: str) -> ProcessState:
    application = get_db().applications.find_one({"_id": application_id})
    if not application:
        raise ValueError("Application not found")

    result = _ingest_document(
        {
            "application_id": application_id,
            "pdf_bytes": pdf_bytes,
            "filename": filename,
        }
    )
    combined_text = result["document_text"]
    for document_id in application.get("documentIds", []):
        if document_id == result["document_id"]:
            continue
        grid_out = get_gridfs().get(document_id)
        combined_text += "\n\n" + "\n\n".join(
            page.text for page in extract_pages(grid_out.read())
        )

    schema_version = application.get("schemaVersion") or classify_schema(combined_text)
    extracted_data, extracted_raw_text = extract_fields(combined_text, schema_version)
    missing_fields = find_missing_fields(extracted_data, schema_version)
    status = "READY" if not missing_fields else "INCOMPLETE"
    message = (
        f"Supplement processed. {READY_FOR_APPROVAL_MESSAGE}"
        if status == "READY"
        else f"Still missing: {', '.join(missing_fields)}"
    )

    db = get_db()
    chunks = list(db.chunks.find({"applicationId": application_id}))
    field_evidence = build_field_evidence(
        extracted_data,
        chunks,
        application_id=application_id,
        raw_text=extracted_raw_text,
    )
    db.applications.update_one(
        {"_id": application_id},
        {
            "$set": {
                "schemaVersion": schema_version,
                "extractedData": extracted_data,
                "extractedRawText": extracted_raw_text,
                "fieldEvidence": field_evidence,
                "missingFields": missing_fields,
                "processingStatus": status,
                "extractedAt": datetime.utcnow(),
            }
        },
    )
    store_turn(application_id, "system", message, action="gap_fill")
    return {
        "application_id": application_id,
        "schema_version": schema_version,
        "extracted_data": extracted_data,
        "missing_fields": missing_fields,
        "status": status,
        "message": message,
    }


def _refresh_field_evidence(application_id: ObjectId, extracted_data: dict) -> dict:
    application = get_db().applications.find_one({"_id": application_id}) or {}
    chunks = list(get_db().chunks.find({"applicationId": application_id}))
    return build_field_evidence(
        extracted_data,
        chunks,
        application_id=application_id,
        raw_text=application.get("extractedRawText"),
    )


def _parse_review_value(field: str, raw_value: str):
    if not raw_value.strip():
        return None
    if field in {"annualGrossIncome", "dependents"}:
        cleaned = raw_value.replace(",", "").strip()
        return int(cleaned)
    if field == "dateOfBirth":
        for fmt in ("%d %b %Y", "%d %B %Y", "%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
            try:
                return datetime.strptime(raw_value.strip(), fmt)
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(raw_value.strip())
        except ValueError as exc:
            raise ValueError("use a date like 02 Nov 2000") from exc
    return raw_value.strip()


def update_review_fields(application_id: ObjectId, updates: dict[str, str]) -> dict:
    application = get_db().applications.find_one({"_id": application_id})
    if not application:
        raise ValueError("Application not found")

    schema_version = application.get("schemaVersion", "v1")
    extracted_data = dict(application.get("extractedData", {}))
    changed_fields: list[str] = []

    for field, raw_value in updates.items():
        try:
            parsed = _parse_review_value(field, raw_value) if raw_value.strip() else None
        except ValueError as exc:
            raise ValueError(f"Invalid value for {FIELD_LABELS.get(field, field)}: {exc}") from exc
        if extracted_data.get(field) == parsed:
            continue
        if parsed is None:
            extracted_data[field] = None
        else:
            extracted_data = merge_supplement(extracted_data, field, parsed)
        changed_fields.append(field)

    missing_fields = find_missing_fields(extracted_data, schema_version)
    status = "READY" if not missing_fields else "INCOMPLETE"
    field_evidence = _refresh_field_evidence(application_id, extracted_data)

    get_db().applications.update_one(
        {"_id": application_id},
        {
            "$set": {
                "extractedData": extracted_data,
                "fieldEvidence": field_evidence,
                "missingFields": missing_fields,
                "processingStatus": status,
            }
        },
    )

    if changed_fields:
        labels = ", ".join(FIELD_LABELS.get(field, field) for field in changed_fields)
        store_turn(
            application_id,
            role="user",
            content=f"Updated fields during review: {labels}",
            action="review_edit",
            fields_discussed=changed_fields,
        )

    if not changed_fields:
        message = "No changes to save."
    elif status == "READY":
        message = f"Review updates saved. {READY_FOR_APPROVAL_MESSAGE}"
    else:
        message = "Review updates saved."
    return {
        "extracted_data": extracted_data,
        "missing_fields": missing_fields,
        "status": status,
        "message": message,
        "changed_fields": changed_fields,
    }


def apply_text_supplement(application_id: ObjectId, field: str, value: str) -> dict:
    application = get_db().applications.find_one({"_id": application_id})
    if not application:
        raise ValueError("Application not found")

    schema_version = application.get("schemaVersion", "v1")
    extracted_data = merge_supplement(application.get("extractedData", {}), field, value)
    missing_fields = find_missing_fields(extracted_data, schema_version)
    status = "READY" if not missing_fields else "INCOMPLETE"

    field_evidence = _refresh_field_evidence(application_id, extracted_data)
    get_db().applications.update_one(
        {"_id": application_id},
        {
            "$set": {
                "extractedData": extracted_data,
                "fieldEvidence": field_evidence,
                "missingFields": missing_fields,
                "processingStatus": status,
            },
            "$push": {
                "supplementalInputs": {
                    "field": field,
                    "source": "text",
                    "value": value,
                }
            },
        },
    )
    store_turn(
        application_id,
        role="user",
        content=f"Provided {FIELD_LABELS.get(field, field)}: {value}",
        action="gap_fill",
        fields_discussed=[field],
    )
    message = (
        f"Field updated. {READY_FOR_APPROVAL_MESSAGE}"
        if status == "READY"
        else f"Still missing: {', '.join(missing_fields)}"
    )
    store_turn(application_id, role="assistant", content=message, action="gap_fill")
    return {
        "extracted_data": extracted_data,
        "missing_fields": missing_fields,
        "status": status,
        "message": message,
    }


def _format_recent_qa_context(turns: list[dict]) -> str:
    if not turns:
        return "None"
    return "\n\n".join(
        f"[{turn['role']} turn={turn.get('turnIndex', '?')}]\n{turn['content']}"
        for turn in turns
    )


def _previous_user_qa_questions(turns: list[dict]) -> list[str]:
    return [turn["content"] for turn in turns if turn.get("role") == "user"]


def _content_filter_blocked(exc: Exception) -> bool:
    error_text = str(exc).casefold()
    return "content_filter" in error_text or "responsibleai" in error_text


def _content_filter_explanation(question: str) -> str:
    return (
        "I wasn't able to answer your question because the AI provider's responsible-AI "
        "content filter blocked the request before a response could be generated. "
        "This sometimes happens with certain phrasing, even when the question itself is harmless.\n\n"
        f'Your question was: "{question}"\n\n'
        "Try rephrasing it — for example, ask about a specific field on the application, "
        "a detail from the uploaded document, or the applicant's employment or income."
    )


def answer_question(application_id: ObjectId, question: str) -> dict:
    application = get_db().applications.find_one({"_id": application_id})
    if not application:
        raise ValueError("Application not found")

    recent_qa = list_qa_turns(application_id, limit=8)
    previous_questions = _previous_user_qa_questions(recent_qa)
    chunks = search_chunks(application_id, question, limit=5)
    memory_turns = recall_turns(application_id, question, limit=3)
    extracted_data = application.get("extractedData", {})

    chunk_context = "\n\n".join(
        f"[Chunk p{chunk.get('page', '?')} score={chunk.get('score', 0):.3f}]\n{chunk['text']}"
        for chunk in chunks
    )
    memory_context = "\n\n".join(
        f"[{turn['role']} turn={turn.get('turnIndex', '?')} score={turn.get('score', 0):.3f}]\n{turn['content']}"
        for turn in memory_turns
    )
    fields_context = "\n".join(
        f"- {FIELD_LABELS.get(key, key)}: {value}"
        for key, value in extracted_data.items()
        if value is not None
    )
    previous_questions_context = (
        "\n".join(f"- {item}" for item in previous_questions) if previous_questions else "None"
    )

    prompt = (
        "You are a mortgage application assistant. Answer using the extracted fields, "
        "document evidence, and conversation history. Cite evidence when possible.\n\n"
        f"EXTRACTED FIELDS:\n{fields_context or 'None'}\n\n"
        f"DOCUMENT EVIDENCE:\n{chunk_context or 'None'}\n\n"
        "RECENT CONVERSATION (chronological, excludes the current question):\n"
        f"{_format_recent_qa_context(recent_qa)}\n\n"
        "PREVIOUS USER QUESTIONS (oldest to newest):\n"
        f"{previous_questions_context}\n\n"
        f"RELEVANT MEMORY (semantic search):\n{memory_context or 'None'}\n\n"
        "If the user asks what they previously or just asked, answer using PREVIOUS USER "
        "QUESTIONS only. The current question is not a previous question.\n\n"
        f"CURRENT QUESTION:\n{question}"
    )

    store_turn(application_id, role="user", content=question, action="qa")
    try:
        answer = get_llm().invoke(prompt).content.strip()
    except Exception as exc:
        if _content_filter_blocked(exc):
            answer = _content_filter_explanation(question)
        else:
            raise
    cited_chunk_ids = [chunk["_id"] for chunk in chunks if "_id" in chunk]

    store_turn(
        application_id,
        role="assistant",
        content=answer,
        action="qa",
        cited_chunk_ids=cited_chunk_ids,
    )

    return {
        "answer": answer,
        "chunks": chunks,
        "memory_turns": memory_turns,
        "history": list_turns(application_id),
    }


def make_decision(application_id: ObjectId, status: str, notes: str = "") -> None:
    get_db().applications.update_one(
        {"_id": application_id},
        {
            "$set": {
                "processingStatus": status,
                "decision": {
                    "status": status,
                    "decidedAt": datetime.utcnow(),
                    "notes": notes,
                },
            }
        },
    )
    store_turn(
        application_id,
        role="system",
        content=f"Application {status.lower()}. {notes}".strip(),
        action="decision",
    )
