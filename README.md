# MongoDB Agentic Mortgage AI Demo

An end-to-end **agentic RAG** demo for mortgage lending. Upload a PDF in Streamlit, chunk and embed it with MongoDB Voyage AI, extract structured mortgage fields via Grove (Mistral-Large-3), fill gaps interactively, ask questions with hybrid retrieval over **document chunks** and **agent memory**, then approve or reject the application.

## Architecture

```mermaid
flowchart TB
    subgraph ui [Streamlit UI]
        Upload[Upload PDF]
        Chat[Chat / Q&A]
        Review[Extracted Fields]
        Decision[Approve / Reject / Reset]
    end

    subgraph agent [LangGraph Agent]
        Ingest[Chunk + Embed]
        Extract[Classify + Extract]
        Memory[Agent Memory RAG]
    end

    subgraph mongo [MongoDB Atlas MortgageLending]
        Apps[applications]
        Chunks[chunks]
        AgentMemory[agent_memory]
        GridFS[GridFS]
    end

    subgraph apis [APIs]
        Grove[Grove Mistral-Large-3]
        Voyage[Voyage embeddings]
    end

    Upload --> Ingest --> Chunks
    Ingest --> Extract --> Apps
    Extract --> Grove
    Chat --> Memory
    Memory --> Chunks
    Memory --> AgentMemory
    Memory --> Grove
    Chunks --> Voyage
    AgentMemory --> Voyage
```

## Prerequisites

- Python 3.10+
- MongoDB Atlas cluster (`dev-sandbox` or your own) with Vector Search enabled
- Grove API key (OpenAI-compatible chat completions)
- MongoDB Voyage AI embeddings API key (Atlas model API key)

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

Copy the example file and fill in your credentials:

```bash
cp .env.example .env
```

| Variable | Description |
|---|---|
| `MONGODB_URI` | Atlas connection string |
| `GROVE_API_KEY` | Grove gateway API key |
| `GROVE_BASE_URL` | `https://grove-gateway-prod.azure-api.net/grove-foundry-prod/openai/v1` |
| `GROVE_MODEL` | `Mistral-Large-3` |
| `VOYAGE_API_KEY` | Atlas model API key for `https://ai.mongodb.com/v1/embeddings` |
| `VOYAGE_MODEL` | `voyage-3-lite` (512 dimensions) |
| `VOYAGE_EMBEDDING_DIMENSIONS` | `512` |

### 3. First-run database setup

```bash
python scripts/setup_vector_index.py
python scripts/setup_validation.py
```

This creates `chunks`, `agent_memory`, and `applications` collections, vector search indexes, and JSON Schema validation rules. Indexes persist across demo resets.

## Run the demo

```bash
streamlit run app.py
```

Or with the virtualenv:

```bash
.venv/bin/streamlit run app.py
```

## Demo walkthrough

1. **Test connections** in the sidebar (MongoDB, Grove, Voyage).
2. **Reset Demo** for a clean slate (clears applications, chunks, agent memory, and GridFS files; keeps collections and indexes).
3. **Upload & Process** — upload a mortgage PDF from `applications/` or your own file.
4. **Application Review** — inspect extracted fields; if incomplete, provide missing values as text or upload a supplemental PDF.
5. **Ask the Document** — ask natural-language questions; view answers, recalled memory turns, and source chunks with highlighted extracted field values.
6. **Decision** — approve, reject, or delete the application.
7. **Reset Demo** again before the next presentation.

### Suggested presenter flow

| Step | Action | What to highlight |
|---|---|---|
| 1 | Reset Demo | Clean MongoDB state |
| 2 | Upload Eleanor Vance PDF | Chunking, Voyage embeddings, Grove extraction |
| 3 | Ask "What is the applicant's income?" | Vector search over `chunks` |
| 4 | Ask a follow-up about earlier chat | Vector search over `agent_memory` |
| 5 | Approve application | Status update + schema validation |
| 6 | Reset Demo | Data wiped, indexes remain |

## Project structure

```
app.py                     # Streamlit UI
src/
  agent.py                 # LangGraph processing pipeline + Q&A
  chunking.py              # PDF parsing and text splitting
  embeddings.py            # Voyage AI embeddings client
  grove_llm.py             # Grove LLM client
  memory.py                # Agent memory store and recall
  vector_search.py         # $vectorSearch for chunks and memory
  reset.py                 # Demo reset and per-application delete
scripts/
  setup_vector_index.py    # Create Atlas Vector Search indexes
  setup_validation.py      # Apply JSON Schema to applications
```

Legacy CLI scripts (`ingest.py`, `extract.py`, `validate.py`) remain for reference but the Streamlit app is the primary demo path.

## Data model

### `applications`
Mortgage application metadata, extracted fields, processing status, and decisions.

### `chunks`
Document text chunks with Voyage embeddings for semantic retrieval.

### `agent_memory`
One document per conversation turn, each with an embedding for semantic recall of prior interactions.

### GridFS
Original PDF files referenced by `documentIds` on each application.

## API notes

**Grove** (chat):
```bash
curl -X POST "$GROVE_BASE_URL/chat/completions" \
  -H "Content-Type: application/json" \
  -H "api-key: $GROVE_API_KEY" \
  -d '{"model": "Mistral-Large-3", "messages": [{"role": "user", "content": "Hello!"}]}'
```

**Voyage** (embeddings via Atlas):
```bash
curl -X POST "https://ai.mongodb.com/v1/embeddings" \
  -H "Authorization: Bearer $VOYAGE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "voyage-3-lite", "input": ["sample text"]}'
```

## Troubleshooting

| Issue | Fix |
|---|---|
| `MONGODB_URI is not set` | Create `.env` from `.env.example` |
| Vector search returns nothing | Run `scripts/setup_vector_index.py`; wait for indexes to build |
| Document failed validation on upload | Re-run `scripts/setup_validation.py` (validator allows in-progress statuses) |
| Grove errors | Check `GROVE_API_KEY` and `GROVE_BASE_URL` |
| Voyage errors | Confirm Atlas model API key is scoped to `ai.mongodb.com/v1/embeddings` |
| Connection timeout | Add your IP to the Atlas cluster allowlist |

## License

Demo code for MongoDB presentations and workshops.
