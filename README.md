# MongoDB Mortgage AI Demo

A hands-on demonstration of **agentic RAG** (Retrieval-Augmented Generation) for mortgage lending, built on MongoDB and LangChain. The demo shows how MongoDB acts as the operational backbone for AI workloads: storing unstructured documents, orchestrating multi-step LLM extraction, and enforcing data quality with schema validation.

## What This Demo Shows

Mortgage lenders receive application PDFs in varying formats. An AI pipeline must:

1. **Retrieve** the source document from storage
2. **Reason** about which schema version applies
3. **Generate** structured applicant data from unstructured text
4. **Persist** results in a governed, queryable format

This repo implements that pipeline end to end using MongoDB Atlas and Azure OpenAI.

| Capability | How this demo demonstrates it |
|---|---|
| **Retrieval** | PDFs stored in [GridFS](https://www.mongodb.com/docs/manual/core/gridfs/); application metadata in the `applications` collection |
| **Augmentation** | Extracted PDF text is passed to an LLM with version-specific Pydantic schemas |
| **Generation** | LangChain structured output produces typed `extractedData` fields |
| **Agentic behaviour** | A classification step decides v1 vs v2 schema before extraction — a two-step agent workflow |
| **Data governance** | MongoDB `$jsonSchema` validation enforces polymorphic v1/v2 rules at write time |

## Architecture

```mermaid
flowchart LR
    subgraph ingest ["1. Ingest"]
        PDF["Mortgage PDF"]
        GridFS["GridFS"]
        AppNew["applications<br/>status: NEW"]
        PDF --> GridFS
        PDF --> AppNew
    end

    subgraph extract ["2. Extract (Agentic RAG)"]
        Fetch["Fetch PDF from GridFS"]
        Parse["Extract text (PyPDF2)"]
        Classify["LLM: classify v1 or v2"]
        Schema["Select Pydantic schema"]
        Extract["LLM: structured extraction"]
        AppExt["applications<br/>status: EXTRACTED"]
        Fetch --> Parse --> Classify --> Schema --> Extract --> AppExt
    end

    subgraph validate ["3. Validate"]
        JSONSchema["$jsonSchema validator"]
        Reject["Reject invalid writes"]
        JSONSchema --> Reject
    end

    AppNew --> Fetch
    AppExt --> JSONSchema
```

### Data model

Database: `MortgageLending`

**`applications` collection** — one document per mortgage application:

| Field | Type | Description |
|---|---|---|
| `borrowerName` | string | Applicant name (used for demo selection) |
| `pdfReferenceId` | ObjectId | Reference to PDF in GridFS |
| `processingStatus` | string | `NEW` → `EXTRACTED` |
| `receivedAt` | date | When the application was ingested |
| `schemaVersion` | string | `v1` or `v2` (set after extraction) |
| `extractedData` | object | Structured fields extracted by the LLM |
| `extractedAt` | date | When extraction completed |

**Schema versions** (polymorphic documents in a single collection):

- **v1** — base applicant fields: name, DOB, address, employment, income, contact details, NI number
- **v2** — v1 fields plus `dependents` (integer)

The validator in `validate.py` uses `anyOf` to accept either version while enforcing version-specific required fields.

**GridFS** — stores the original PDF files. The `applications` document holds a `pdfReferenceId` pointer rather than embedding the binary, keeping documents small and retrieval efficient.

## Prerequisites

- **Python 3.10+**
- **MongoDB Atlas** cluster (or local MongoDB with GridFS support)
- **Azure OpenAI** deployment (used by LangChain in `extract.py`)
- **Sample mortgage PDFs** placed in an `applications/` directory at the repo root

### Sample PDFs

Create an `applications/` folder and add mortgage application PDFs. The ingest script expects filenames like:

```
applications/Mortgage Application - Eleanor Vance.pdf
applications/Mortgage Application - Penelope Cruz - v2.pdf
```

The v2 variant should include a dependents field so the classifier routes to the extended schema.

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure credentials

Each script has placeholder connection strings at the top. Set these before running:

| Script | Variables |
|---|---|
| `ingest.py`, `extract.py`, `validate.py`, `insert_invalid.py` | `mongodb_srv` — MongoDB connection string |
| `extract.py` | `azure_api_key` — Azure OpenAI API key |

For production or shared demos, prefer environment variables:

```bash
export MONGODB_URI="mongodb+srv://<user>:<pass>@<cluster>/"
export AZURE_OPENAI_API_KEY="<your-key>"
```

Then update the scripts to read from `os.environ` instead of hardcoded strings.

### 3. Apply schema validation

Run once to attach the JSON Schema validator to the `applications` collection:

```bash
python validate.py
```

This configures polymorphic validation: v1 documents must include core fields with correct types; v2 documents must additionally include `dependents` as an integer.

## Demo Walkthrough

Run the scripts in this order to tell the full story.

### Step 1 — Ingest a mortgage application

```bash
python ingest.py
```

**What happens:**

- Connects to the `MortgageLending` database
- Uploads a PDF to GridFS
- Inserts an `applications` record with `processingStatus: "NEW"`

By default, `ingest.py` ingests **Eleanor Vance** (v1). Uncomment the Penelope Cruz lines to ingest a v2 application instead.

**Verify in MongoDB:** Check `MortgageLending.applications` for a `NEW` record and `MortgageLending.fs.files` for the stored PDF.

### Step 2 — Agentic extraction (RAG pipeline)

```bash
python extract.py
```

**What happens:**

1. **Retrieve** — Finds the first `NEW` application and fetches its PDF from GridFS
2. **Parse** — Extracts raw text from the PDF with PyPDF2
3. **Classify (agent step)** — Asks the LLM whether the document mentions dependents; returns `v1` or `v2`
4. **Select schema** — Binds the appropriate Pydantic model (`MortgageV1` or `MortgageV2`)
5. **Extract (RAG generation)** — Invokes structured output extraction against the full document text
6. **Persist** — Updates the application with `extractedData`, `schemaVersion`, and `processingStatus: "EXTRACTED"`

This is the core agentic RAG loop: retrieval grounds the LLM in real document content, and the classification step makes the agent adaptive to evolving form versions without hard-coded routing rules.

**Verify in MongoDB:** The application document should now contain populated `extractedData` and `schemaVersion`.

### Step 3 — Demonstrate schema enforcement

```bash
python insert_invalid.py
```

**What happens:**

Attempts to insert a deliberately invalid document:

- `annualGrossIncome` is a string (`"SEVENTY THOUSAND"`) instead of an integer
- Claims `schemaVersion: "v2"` but omits the required `dependents` field

MongoDB rejects the write with a validation error, demonstrating that AI-extracted data can be governed at the database layer — not just in application code.

Expected output:

```
--- DATABASE REJECTED WRITE ---
Status: 400 Bad Request (Validation Failed)
Server Message: ...
-------------------------------
```

## Script Reference

| Script | Purpose |
|---|---|
| `ingest.py` | Upload PDF to GridFS; create `NEW` application record |
| `extract.py` | Agentic RAG pipeline: retrieve → classify → extract → persist |
| `validate.py` | Apply `$jsonSchema` validation rules to `applications` |
| `insert_invalid.py` | Prove validation rejects malformed AI output |
| `sample/sample_chat.py` | Minimal Azure OpenAI connectivity test |
| `sample/sample_langchain.py` | Minimal LangChain + Azure AI model test |

## Key MongoDB Patterns in This Demo

### GridFS for unstructured documents

Mortgage PDFs can be large and are accessed independently of metadata. GridFS stores files in chunks while `applications` holds lightweight references — the standard pattern for document-centric AI pipelines.

### Polymorphic schema versioning

Different application form versions coexist in one collection. The `schemaVersion` field drives validation rules via `anyOf`, so v1 and v2 documents are both valid without separate collections.

### Schema validation as an AI guardrail

LLMs can hallucinate or return wrong types. MongoDB's native `$jsonSchema` validator catches type mismatches and missing fields before bad data enters downstream systems (credit checks, underwriting APIs, reporting).

### Operational state machine

`processingStatus` (`NEW` → `EXTRACTED`) models the application lifecycle. In a production system this extends to `VALIDATED`, `APPROVED`, `REJECTED`, etc., with each stage potentially triggering further agent actions.

## Extending the Demo

This repo focuses on document retrieval and structured extraction. Common extensions for a fuller agentic RAG platform on MongoDB:

| Extension | MongoDB capability |
|---|---|
| Semantic search across past applications | [Atlas Vector Search](https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-overview/) — embed `extractedData` or PDF chunks |
| Natural-language queries by loan officers | Vector Search + `$vectorSearch` aggregation stage |
| Multi-agent underwriting workflow | LangGraph (already in `requirements.txt`) with MongoDB as shared state |
| Audit trail of extractions | [Document versioning pattern](https://www.mongodb.com/docs/manual/data-modeling/design-patterns/) or a `revisions` array |
| Real-time processing queue | Change Streams on `applications` to trigger extraction when status is `NEW` |

## Troubleshooting

| Issue | Check |
|---|---|
| `No applications with status NEW found` | Run `ingest.py` first, or reset an existing record's `processingStatus` to `NEW` |
| `FileNotFoundError` for PDF | Ensure `applications/` exists with the expected filename |
| Azure OpenAI errors | Verify `azure_api_key` and deployment configuration in `extract.py` |
| Validation write rejected unexpectedly | Run `validate.py` only once; check `schemaVersion` matches `extractedData` fields |
| Connection timeout | Confirm Atlas IP allowlist includes your machine |

## License

Demo code for MongoDB presentations and workshops. Adapt freely for your own mortgage or document-processing use cases.
