from __future__ import annotations

import html
import time
from dataclasses import dataclass, field


@dataclass
class CodeLine:
    text: str
    state: str = "pending"  # pending | active | done


@dataclass
class ProcessingDisplay:
    """Live terminal-style pseudocode shown during PDF processing."""

    placeholder: object
    _lines: list[CodeLine] = field(default_factory=list)
    _started_at: float = field(default_factory=time.time)

    _TERMINAL_CSS = """
    <style>
    .proc-terminal {
        background: #0d1117;
        border: 1px solid #30363d;
        border-radius: 8px;
        font-family: "SF Mono", "Fira Code", "Consolas", monospace;
        font-size: 13px;
        line-height: 1.55;
        padding: 14px 16px;
        margin: 8px 0 0 0;
        overflow-x: auto;
    }
    .proc-header {
        color: #8b949e;
        font-size: 11px;
        letter-spacing: 0.04em;
        margin-bottom: 10px;
        text-transform: uppercase;
    }
    .proc-line {
        white-space: pre-wrap;
        word-break: break-word;
        padding: 1px 0 1px 12px;
        border-left: 2px solid transparent;
        transition: color 0.15s ease;
    }
    .proc-line.pending { color: #484f58; }
    .proc-line.active {
        color: #79c0ff;
        border-left-color: #58a6ff;
        background: rgba(56, 139, 253, 0.08);
    }
    .proc-line.done { color: #7ee787; border-left-color: #238636; }
    .proc-cursor {
        display: inline-block;
        animation: proc-blink 1s step-end infinite;
        color: #58a6ff;
    }
    @keyframes proc-blink { 50% { opacity: 0; } }
    .proc-kw { color: #ff7b72; }
    .proc-fn { color: #d2a8ff; }
    .proc-str { color: #a5d6ff; }
    .proc-num { color: #79c0ff; }
    .proc-cmt { color: #8b949e; font-style: italic; }
    </style>
    """

    def _esc(self, text: str) -> str:
        return html.escape(text, quote=False)

    def _render_html(self) -> str:
        elapsed = time.time() - self._started_at
        body: list[str] = []
        for line in self._lines:
            content = line.text
            if line.state == "active":
                content += '<span class="proc-cursor">▌</span>'
            body.append(f'<div class="proc-line {line.state}">{content}</div>')
        return (
            f"{self._TERMINAL_CSS}"
            f'<div class="proc-terminal">'
            f'<div class="proc-header">agent pipeline · {elapsed:.1f}s</div>'
            f"{''.join(body)}"
            f"</div>"
        )

    def _flush(self) -> None:
        self.placeholder.markdown(self._render_html(), unsafe_allow_html=True)

    def _activate_next_pending(self) -> None:
        for line in self._lines:
            if line.state == "pending":
                line.state = "active"
                return

    def _complete_active(self) -> None:
        for line in self._lines:
            if line.state == "active":
                line.state = "done"
                return

    def _append(self, text: str, *, state: str = "pending") -> None:
        self._complete_active()
        self._lines.append(CodeLine(text=text, state=state))
        if state == "pending":
            self._activate_next_pending()
        self._flush()

    def begin(self, filename: str) -> None:
        self._lines = [
            CodeLine(
                text=(
                    '<span class="proc-cmt"># MongoDB Agentic Mortgage AI — document pipeline</span>'
                ),
                state="done",
            ),
            CodeLine(
                text=f'<span class="proc-cmt"># input: {self._esc(filename)}</span>',
                state="done",
            ),
        ]
        self._flush()

    def on_progress(self, step: str, details: dict) -> None:
        handlers = {
            "create_application": self._on_create_application,
            "gridfs_upload": self._on_gridfs_upload,
            "extract_pages": self._on_extract_pages,
            "chunk_pages": self._on_chunk_pages,
            "embed_chunks": self._on_embed_chunks,
            "insert_chunks": self._on_insert_chunks,
            "classify_schema": self._on_classify_schema,
            "extract_fields": self._on_extract_fields,
            "check_completeness": self._on_check_completeness,
        }
        handler = handlers.get(step)
        if handler:
            handler(details)

    def _on_create_application(self, d: dict) -> None:
        name = self._esc(d.get("borrower_name", "Unknown Applicant"))
        app_id = self._esc(str(d.get("application_id", "")))
        self._append(
            f'<span class="proc-kw">application_id</span> = db.applications.insert_one({{'
        )
        self._append(f'    <span class="proc-str">"borrowerName"</span>: <span class="proc-str">"{name}"</span>,')
        self._append(f'    <span class="proc-str">"processingStatus"</span>: <span class="proc-str">"UPLOADED"</span>,')
        self._append(f'    <span class="proc-str">"documentIds"</span>: [],')
        self._append(f'    <span class="proc-str">"receivedAt"</span>: datetime.utcnow(),')
        self._append(f'}}).inserted_id  <span class="proc-cmt"># → {app_id[:12]}…</span>')
        self._complete_active()

    def _on_gridfs_upload(self, d: dict) -> None:
        filename = self._esc(d.get("filename", "application.pdf"))
        doc_id = self._esc(str(d.get("document_id", ""))[:12])
        self._append(
            f'db.applications.update_one({{...}}, {{'
            f'<span class="proc-str">"$set"</span>: {{<span class="proc-str">"processingStatus"</span>: <span class="proc-str">"PROCESSING"</span>}}}})'
        )
        self._complete_active()
        self._append(
            f'<span class="proc-kw">document_id</span> = gridfs.put(pdf_bytes, filename=<span class="proc-str">"{filename}"</span>)'
        )
        self._complete_active()
        self._append(f'<span class="proc-cmt"># stored in GridFS → {doc_id}…</span>')
        self._complete_active()

    def _on_extract_pages(self, d: dict) -> None:
        count = d.get("page_count", 0)
        self._append(
            f'<span class="proc-kw">pages</span> = <span class="proc-fn">extract_pages</span>(pdf_bytes)  '
            f'<span class="proc-cmt"># PyPDF2 text extraction</span>'
        )
        self._complete_active()
        self._append(f'<span class="proc-cmt"># → {count} page{"s" if count != 1 else ""} with text</span>')
        self._complete_active()

    def _on_chunk_pages(self, d: dict) -> None:
        count = d.get("chunk_count", 0)
        self._append(
            f'<span class="proc-kw">chunks</span> = <span class="proc-fn">chunk_pages</span>(pages, '
            f'chunk_size=<span class="proc-num">500</span>, overlap=<span class="proc-num">50</span>)'
        )
        self._complete_active()
        self._append(
            f'<span class="proc-cmt"># RecursiveCharacterTextSplitter → {count} chunk{"s" if count != 1 else ""}</span>'
        )
        self._complete_active()

    def _on_embed_chunks(self, d: dict) -> None:
        count = d.get("chunk_count", 0)
        dims = d.get("embedding_dims", 1024)
        self._append(
            f'<span class="proc-kw">embeddings</span> = voyage.<span class="proc-fn">embed_documents</span>(['
            f'c.text <span class="proc-kw">for</span> c <span class="proc-kw">in</span> chunks])'
        )
        self._complete_active()
        self._append(
            f'<span class="proc-cmt"># Voyage AI → {count} vectors × {dims} dims</span>'
        )
        self._complete_active()

    def _on_insert_chunks(self, d: dict) -> None:
        count = d.get("chunk_count", 0)
        self._append(f'db.chunks.insert_many([')
        self._append(
            f'    {{<span class="proc-str">"applicationId"</span>, <span class="proc-str">"documentId"</span>, '
            f'<span class="proc-str">"text"</span>, <span class="proc-str">"page"</span>, '
            f'<span class="proc-str">"embedding"</span>: vector[{d.get("embedding_dims", 1024)}]}},'
        )
        self._append(f'    <span class="proc-cmt"># … × {count} chunks</span>')
        self._append(f'])')
        for _ in range(4):
            self._complete_active()

    def _on_classify_schema(self, d: dict) -> None:
        version = self._esc(d.get("schema_version", "v1"))
        self._append(
            f'<span class="proc-kw">schema_version</span> = grove_llm.<span class="proc-fn">invoke</span>('
            f'<span class="proc-str">"Does document contain dependents?"</span>)'
        )
        self._complete_active()
        self._append(f'<span class="proc-cmt"># → schema {version}</span>')
        self._complete_active()

    def _on_extract_fields(self, d: dict) -> None:
        count = d.get("field_count", 0)
        self._append(
            f'<span class="proc-kw">extracted_data</span> = grove_llm.<span class="proc-fn">invoke</span>('
            f'extract_mortgage_fields(document_text, schema=<span class="proc-str">"{self._esc(d.get("schema_version", "v1"))}"</span>))'
        )
        self._complete_active()
        self._append(f'<span class="proc-cmt"># structured JSON → {count} fields populated</span>')
        self._complete_active()

    def _on_check_completeness(self, d: dict) -> None:
        status = self._esc(d.get("status", "INCOMPLETE"))
        missing = d.get("missing_count", 0)
        self._append(
            f'<span class="proc-kw">field_evidence</span> = <span class="proc-fn">build_field_evidence</span>(extracted_data, chunks)'
        )
        self._complete_active()
        self._append(
            f'missing = <span class="proc-fn">find_missing_fields</span>(extracted_data)  '
            f'<span class="proc-cmt"># → {missing} missing</span>'
        )
        self._complete_active()
        self._append(
            f'db.applications.update_one({{...}}, {{<span class="proc-str">"$set"</span>: {{'
            f'<span class="proc-str">"extractedData"</span>, <span class="proc-str">"processingStatus"</span>: '
            f'<span class="proc-str">"{status}"</span>}}}})'
        )
        self._complete_active()

    def finish(self) -> None:
        self._complete_active()
        for line in self._lines:
            if line.state in {"pending", "active"}:
                line.state = "done"
        self._flush()
