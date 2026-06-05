from datetime import datetime

import streamlit as st
from bson import ObjectId

from src.agent import (
    READY_FOR_APPROVAL_MESSAGE,
    answer_question,
    apply_text_supplement,
    create_application,
    process_supplement_pdf,
    process_uploaded_pdf,
    update_review_fields,
)
from src.config import get_settings
from src.db import get_db, get_gridfs
from src.evidence import build_field_evidence, evidence_image_from_application
from src.embeddings import VoyageEmbeddings
from src.grove_llm import get_llm
from src.highlighting import highlight_chunk_text
from src.reset import reset_demo_data
from src.schemas import FIELD_LABELS
from src.memory import list_turns
from src.processing_display import ProcessingDisplay
from src.processing_progress import reset_progress_callback, set_progress_callback


def format_field_value(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, datetime):
        return value.strftime("%d %b %Y")
    return str(value)


def check_connections() -> dict[str, bool]:
    status = {"mongodb": False, "grove": False, "voyage": False}
    try:
        get_db().command("ping")
        status["mongodb"] = True
    except Exception:
        pass
    try:
        get_llm().invoke("Reply with OK only.").content
        status["grove"] = True
    except Exception:
        pass
    try:
        VoyageEmbeddings().embed_query("connectivity test")
        status["voyage"] = True
    except Exception:
        pass
    return status


def render_connection_status() -> None:
    st.sidebar.subheader("Connections")
    if st.sidebar.button("Test connections"):
        st.session_state["connection_status"] = check_connections()
    status = st.session_state.get("connection_status")
    if not status:
        st.sidebar.caption("Press **Test connections** to verify MongoDB, Grove, and Voyage.")
        return
    for service, ok in status.items():
        icon = "✅" if ok else "❌"
        st.sidebar.write(f"{icon} {service.title()}")


def load_applications() -> list[dict]:
    return list(get_db().applications.find().sort("receivedAt", -1))


def load_primary_pdf(application: dict) -> bytes | None:
    document_ids = application.get("documentIds", [])
    if not document_ids:
        legacy_id = application.get("pdfReferenceId")
        if legacy_id:
            document_ids = [legacy_id]
    if not document_ids:
        return None
    return get_gridfs().get(document_ids[0]).read()


def review_fields_for_schema(schema_version: str) -> list[str]:
    return [
        field
        for field in FIELD_LABELS
        if field != "dependents" or schema_version == "v2"
    ]


def render_agentic_review(application: dict, application_id: ObjectId) -> None:
    extracted = application.get("extractedData", {})
    missing = set(application.get("missingFields", []))
    schema_version = application.get("schemaVersion", "v1")
    field_evidence = application.get("fieldEvidence", {})
    if not field_evidence and extracted:
        chunks = list(get_db().chunks.find({"applicationId": application_id}))
        field_evidence = build_field_evidence(
            extracted,
            chunks,
            application_id=application_id,
            raw_text=application.get("extractedRawText"),
        )
        if field_evidence:
            get_db().applications.update_one(
                {"_id": application_id},
                {"$set": {"fieldEvidence": field_evidence}},
            )

    if not extracted:
        st.info("No extracted fields yet. Upload a PDF to begin.")
        return

    st.caption(
        "The agent extracted these fields from your document. Edit any value that looks wrong, "
        "then save your changes."
    )
    pdf_bytes = load_primary_pdf(application)

    header = st.columns([2, 3, 1, 2])
    header[0].markdown("**Field**")
    header[1].markdown("**Value**")
    header[2].markdown("**Status**")
    header[3].markdown("**Evidence**")

    updates: dict[str, str] = {}
    fields = review_fields_for_schema(schema_version)
    for field in fields:
        label = FIELD_LABELS[field]
        row = st.columns([2, 3, 1, 2])
        row[0].write(label)
        updates[field] = row[1].text_input(
            label,
            value=format_field_value(extracted.get(field)),
            key=f"review_{application_id}_{field}",
            label_visibility="collapsed",
        )
        row[2].write("Missing" if field in missing else "OK")

        evidence = field_evidence.get(field)
        with row[3]:
            image_bytes = evidence_image_from_application(application, field, pdf_bytes)
            if image_bytes:
                st.image(image_bytes, caption=f"p.{evidence.get('page', '?')}")
            elif evidence:
                st.caption(f"p.{evidence.get('page', '?')}")
            else:
                st.caption("No evidence")

    if st.button("Save review changes", type="primary"):
        try:
            result = update_review_fields(application_id, updates)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.success(result["message"])
            st.rerun()


def render_application_status(application: dict) -> None:
    status = application.get("processingStatus", "UPLOADED")
    missing = application.get("missingFields", [])

    if status == "READY":
        st.success(READY_FOR_APPROVAL_MESSAGE)
    elif status == "INCOMPLETE":
        labels = ", ".join(FIELD_LABELS.get(field, field) for field in missing)
        st.warning(
            "The agent still needs more information before your application can be sent for approval. "
            f"Missing: {labels}"
        )
    elif status == "PROCESSING":
        st.info("The agent is processing your document.")
    else:
        st.info(f"Application status: {status}")


def _visible_chat_turns(turns: list[dict]) -> list[dict]:
    visible: list[dict] = []
    for index, turn in enumerate(turns):
        content = turn.get("content", "")
        role = turn.get("role", "")
        if role == "system" and content:
            prev = turns[index - 1] if index else None
            nxt = turns[index + 1] if index + 1 < len(turns) else None
            if (prev and prev.get("content") == content) or (
                nxt and nxt.get("content") == content
            ):
                continue
        visible.append(turn)
    return visible


def render_chat_history(application_id: ObjectId) -> None:
    turns = _visible_chat_turns(list_turns(application_id))
    if not turns:
        st.caption("No conversation yet.")
        return
    for turn in turns:
        role = turn.get("role", "assistant")
        with st.chat_message(role if role in {"user", "assistant"} else "assistant"):
            st.markdown(turn.get("content", ""))


st.set_page_config(page_title="MongoDB Mortgage AI Demo", layout="wide")
st.title("MongoDB Agentic Mortgage AI Demo")
st.caption("Upload your mortgage application, review extracted fields, and chat with the agent.")

try:
    get_settings()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

render_connection_status()

if st.sidebar.button("Reset Demo", type="primary"):
    try:
        result = reset_demo_data()
    except Exception as exc:
        st.session_state["reset_error"] = str(exc)
    else:
        st.session_state.pop("current_application_id", None)
        st.session_state.pop("last_qa_result", None)
        st.session_state["reset_message"] = (
            f"Reset complete: {result['applications']} applications, "
            f"{result['chunks']} chunks, {result['agent_memory']} memory turns, "
            f"{result['gridfs_files']} files deleted."
        )
    st.rerun()

reset_message = st.session_state.pop("reset_message", None)
reset_error = st.session_state.pop("reset_error", None)
if reset_message:
    st.sidebar.success(reset_message)
if reset_error:
    st.sidebar.error(f"Reset failed: {reset_error}")

current_id = st.session_state.get("current_application_id")
current_app = get_db().applications.find_one({"_id": current_id}) if current_id else None

if not current_app:
    applications = load_applications()
    if applications:
        current_app = applications[0]
        current_id = current_app["_id"]
        st.session_state["current_application_id"] = current_id
    else:
        st.session_state.pop("current_application_id", None)
        current_id = None

if current_app:
    st.sidebar.subheader("Your application")
    if current_app.get("processingStatus") == "READY":
        st.sidebar.success("Ready to send for approval")
    elif current_app.get("processingStatus") == "INCOMPLETE":
        st.sidebar.warning("More information needed")
    else:
        st.sidebar.caption(f"Status: {current_app.get('processingStatus', '—')}")

tab_upload, tab_review, tab_chat = st.tabs(
    ["Upload & Process", "Application Review", "Ask the Document"]
)

with tab_upload:
    st.subheader("Upload mortgage application PDF")
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"])
    if uploaded and st.button("Process application", type="primary"):
        with st.status(
            "Uploading, chunking, embedding, and extracting...",
            expanded=True,
        ) as status:
            display = ProcessingDisplay(st.empty())
            display.begin(uploaded.name)

            progress_token = set_progress_callback(display.on_progress)
            try:
                application_id = create_application(uploaded.name)
                result = process_uploaded_pdf(
                    application_id,
                    uploaded.getvalue(),
                    uploaded.name,
                )
            finally:
                reset_progress_callback(progress_token)

            display.finish()
            status.update(
                label="Processing complete",
                state="complete",
                expanded=False,
            )

        st.session_state["current_application_id"] = application_id
        st.success(result.get("message", "Processing complete."))
        st.json(
            {
                "status": result.get("status"),
                "schemaVersion": result.get("schema_version"),
                "missingFields": result.get("missing_fields", []),
            }
        )
        st.rerun()

    if current_app:
        render_application_status(current_app)
        st.write(f"Schema version: `{current_app.get('schemaVersion', '—')}`")

with tab_review:
    if not current_app:
        st.info("Upload a PDF to create an application.")
    else:
        render_application_status(current_app)
        render_agentic_review(current_app, current_id)
        missing = current_app.get("missingFields", [])
        if missing:
            st.warning(
                "Missing fields: "
                + ", ".join(FIELD_LABELS.get(field, field) for field in missing)
            )
            with st.form("supplement_form"):
                field = st.selectbox(
                    "Field to update",
                    missing,
                    format_func=lambda f: FIELD_LABELS.get(f, f),
                )
                value = st.text_input("Value")
                submitted = st.form_submit_button("Apply text supplement")
                if submitted and value:
                    result = apply_text_supplement(current_id, field, value)
                    st.success(result["message"])
                    st.rerun()

            supplement_pdf = st.file_uploader(
                "Upload supplemental PDF",
                type=["pdf"],
                key="supplement_pdf",
            )
            if supplement_pdf and st.button("Process supplemental PDF"):
                with st.spinner("Processing supplemental document..."):
                    result = process_supplement_pdf(
                        current_id,
                        supplement_pdf.getvalue(),
                        supplement_pdf.name,
                    )
                    st.success(result.get("message", "Supplement processed."))
                    st.rerun()

with tab_chat:
    if not current_app:
        st.info("Upload a PDF before asking questions.")
    else:
        render_chat_history(current_id)
        question = st.chat_input("Ask about this application")
        if question:
            with st.spinner("Searching documents and agent memory..."):
                result = answer_question(current_id, question)
                st.session_state["last_qa_result"] = result
                st.rerun()

        result = st.session_state.get("last_qa_result")
        if result:
            st.subheader("Latest answer")
            st.markdown(result["answer"])

            if result.get("memory_turns"):
                st.subheader("Recalled memory")
                for turn in result["memory_turns"]:
                    st.markdown(
                        f"**{turn.get('role', 'unknown').title()}** "
                        f"(turn {turn.get('turnIndex', '?')}, "
                        f"score {turn.get('score', 0):.3f}): {turn.get('content', '')}"
                    )

            if result.get("chunks"):
                st.subheader("Source chunks")
                extracted = current_app.get("extractedData", {})
                for index, chunk in enumerate(result["chunks"], start=1):
                    highlighted, matched = highlight_chunk_text(chunk.get("text", ""), extracted)
                    title = (
                        f"Chunk {index} · page {chunk.get('page', '?')} · "
                        f"score {chunk.get('score', 0):.3f}"
                    )
                    with st.expander(title):
                        st.markdown(highlighted, unsafe_allow_html=True)
                        if matched:
                            st.caption(
                                "Highlighted fields: "
                                + ", ".join(FIELD_LABELS.get(field, field) for field in matched)
                            )

