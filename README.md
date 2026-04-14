# Meditation RAG — LangChain Portfolio Demo

A production-style **Retrieval-Augmented Generation** system built on top of real meditation content from the [Pluto](https://github.com/) pipeline. Demonstrates multi-strategy retrieval, structured metadata filtering, and MCP server integration — designed as a portfolio piece while serving as a practical internal tool.

## What It Does

The system ingests guided-meditation transcripts (segmented with emotion vectors, pause timings, and brainwave metadata), stores them in a vector database, and exposes three interaction modes:

| Mode | Description |
|---|---|
| **RAG Q&A** | Ask natural language questions about meditation content; the LLM answers grounded in retrieved segments |
| **Multi-Strategy Comparison** | Side-by-side comparison of 4 retrieval strategies on the same query |
| **Mood Search** | Describe a mood or need in natural language; a two-step chain extracts structured parameters and returns personalised recommendations |

## Technical Highlights

### Multi-Strategy Retrieval
Four retrieval strategies, each with different trade-offs:

```
Semantic      — pure cosine similarity over BGE-M3 embeddings
Self-Query    — LLM decomposes the question into (semantic query + metadata filters) automatically
Metadata Filter — structured Chroma $where filter built from explicit parameters
Ensemble (RRF)  — Reciprocal Rank Fusion of semantic + self-query (highest quality)
```

### Rich Metadata Schema
Each segment carries structured metadata enabling precise filtering:
- **Emotion vector** — 8-dimensional (calm, happy, melancholic, sad, afraid, disgusted, surprised, angry)
- **Pause timing** — `avg_pause`, `max_pause` in seconds (marks contemplative moments)
- **Brainwave band** — delta / theta / alpha / beta (from binaural beats config)
- **Script phase** — intro / breathing / induction / visualization / affirmation / closing

### MCP Server
The RAG system is also exposed as a **Model Context Protocol server**, allowing Claude agents to call it as a tool set:

```python
rag_query(question, strategy)        # RAG Q&A
mood_search(description)             # Mood-driven recommendation
segment_search(query, phase, ...)    # Raw retrieval with filters
get_vectorstore_stats()              # Collection statistics
ingest_pluto_data(product_dir)       # Ingest new content
```

## Stack

| Layer | Technology |
|---|---|
| LLM | MiniMax M2.7 (OpenAI-compatible API) |
| Embeddings | BAAI/bge-m3 (local, multilingual) |
| Vector Store | ChromaDB (persistent) |
| Orchestration | LangChain / LCEL |
| Retrieval | Semantic, Self-Query, Metadata Filter, Ensemble RRF |
| UI | Streamlit |
| Agent Integration | MCP (Model Context Protocol) |

## Project Structure

```
src/
├── app.py              # Streamlit demo UI (3 tabs)
├── config.py           # Pydantic settings (loads from .env)
├── mcp_server.py       # MCP server — exposes RAG as Claude tools
├── chains/
│   ├── qa_chain.py     # LCEL RAG Q&A chain
│   └── mood_search.py  # Two-step mood-to-recommendation chain
├── retrieval/
│   ├── semantic.py     # Cosine similarity retriever
│   ├── self_query.py   # LLM-powered self-query retriever
│   ├── metadata_filter.py  # Structured Chroma filter retriever
│   └── ensemble.py     # RRF ensemble retriever
├── vectorstore/
│   └── store.py        # ChromaDB wrapper + embedding builder
└── ingestion/
    ├── loader.py       # Pluto product directory parser
    ├── chunker.py      # Segment chunking with metadata extraction
    └── pipeline.py     # Ingestion orchestration
scripts/
└── ingest.py           # CLI ingestion entry point
```

## Setup

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — set API_KEY, MODEL_NAME, and PLUTO_PRODUCT_DIR
```

| Variable | Description |
|---|---|
| `API_URL` | OpenAI-compatible LLM endpoint |
| `MODEL_NAME` | Model name (e.g. `MiniMax-M2.7`) |
| `API_KEY` | API key for the LLM endpoint |
| `API_PROXY_TOKEN` | Proxy authentication header (`X-Proxy-Token`) |
| `EMBEDDING_PROVIDER` | `local` (bge-m3, free) or `minimax` (embo-01) |
| `PLUTO_PRODUCT_DIR` | Path to the Pluto product content directory |

### 3. Ingest content

```bash
python3 scripts/ingest.py
```

### 4. Run the Streamlit UI

```bash
streamlit run src/app.py
```

### 5. (Optional) Run as MCP server

```bash
python3 src/mcp_server.py
```

Add to Claude Code's MCP config:

```json
{
  "mcpServers": {
    "meditation-rag": {
      "command": "/absolute/path/to/.venv/bin/python3",
      "args": ["/absolute/path/to/src/mcp_server.py"]
    }
  }
}
```

## Architecture

```
User Query
    │
    ▼
Retrieval Strategy
    ├── Semantic ──────────────┐
    ├── Self-Query (LLM) ─────┤
    ├── Metadata Filter ───────┤──► ChromaDB (BGE-M3 embeddings)
    └── Ensemble (RRF) ────────┘
                                        │
                              Retrieved Segments
                              (text + metadata)
                                        │
                                        ▼
                              LLM (MiniMax M2.7)
                                        │
                                        ▼
                                    Answer
```

## Key Design Decisions

- **Local embeddings by default** — `BAAI/bge-m3` runs on CPU, has strong multilingual (especially Chinese) support, and costs nothing. The system can optionally use a remote embedding API.
- **LCEL chains** — All chains use LangChain Expression Language for composability and streaming support.
- **Incremental ingestion** — Products already in the vector store are skipped automatically to avoid duplicate embeddings.
- **MCP-first** — The same logic powering the Streamlit demo is exposed as MCP tools, so a Claude agent can call it directly without HTTP overhead.
