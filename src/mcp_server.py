"""
MCP server for the Meditation RAG system.

Exposes five tools to Claude Code / Pluto agent:
  - rag_query        — RAG Q&A with selectable retrieval strategy
  - mood_search      — Mood-driven segment discovery and recommendation
  - segment_search   — Raw retrieval with optional metadata filters
  - get_vectorstore_stats — Collection statistics
  - ingest_pluto_data     — Ingest new Pluto product content

Run:
  python src/mcp_server.py

Configure in Pluto's .claude/settings.json:
  {
    "mcpServers": {
      "meditation-rag": {
        "command": "python",
        "args": ["src/mcp_server.py"],
        "cwd": "/absolute/path/to/LangChainRAG"
      }
    }
  }
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

# Project root on path when running directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from mcp.server.fastmcp import FastMCP

from src.config import settings
from src.vectorstore.store import MeditationVectorStore, build_embedding_model

mcp = FastMCP("meditation-rag")


# ─── Lazy singletons (loaded once on first tool call) ─────────────────────────

@lru_cache(maxsize=1)
def _get_vectorstore() -> MeditationVectorStore:
    embeddings = build_embedding_model(
        provider=settings.embedding_provider,
        api_url=settings.api_url,
        api_key=settings.api_key,
        api_proxy_token=settings.api_proxy_token,
    )
    return MeditationVectorStore(
        embeddings=embeddings,
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
    )


@lru_cache(maxsize=1)
def _get_llm():
    from langchain_openai import ChatOpenAI
    extra_headers = {}
    if settings.api_proxy_token:
        extra_headers["X-Proxy-Token"] = settings.api_proxy_token
    return ChatOpenAI(
        base_url=settings.api_url,
        api_key=settings.api_key,
        model=settings.model_name,
        temperature=0.3,
        default_headers=extra_headers if extra_headers else None,
    )


# ─── Tools ────────────────────────────────────────────────────────────────────

@mcp.tool()
def rag_query(question: str, strategy: str = "semantic") -> str:
    """
    Ask a question about meditation content using RAG.

    Args:
        question: Natural language question about the meditation content.
        strategy: Retrieval strategy — one of:
            "semantic"   — pure embedding similarity (default, fastest)
            "self_query" — LLM decomposes question into query + metadata filters
            "ensemble"   — RRF fusion of semantic + self_query (highest quality)

    Returns:
        LLM-generated answer grounded in retrieved meditation segments.
    """
    try:
        vs = _get_vectorstore()
        llm = _get_llm()

        if strategy == "self_query":
            from src.retrieval.self_query import build_self_query_retriever
            retriever = build_self_query_retriever(vs, llm, k=5)
        elif strategy == "ensemble":
            from src.retrieval.ensemble import build_ensemble_retriever
            retriever = build_ensemble_retriever(vs, llm, k=5)
        else:
            from src.retrieval.semantic import build_semantic_retriever
            retriever = build_semantic_retriever(vs, k=5)

        from src.chains.qa_chain import build_qa_chain
        return build_qa_chain(retriever, llm).invoke(question)
    except Exception as e:
        return f"[rag_query error] {e}"


@mcp.tool()
def mood_search(description: str) -> str:
    """
    Find meditation segments matching a mood or emotional state.

    Two-step chain: the LLM first extracts structured retrieval parameters
    (phase, brainwave band, emotion) from the description, retrieves matching
    segments, then returns a personalised recommendation.

    Args:
        description: Natural language mood or need, e.g.
            "我很焦虑睡不着" / "需要充满正能量的冥想" / "想要平静放松的引导".

    Returns:
        Recommendation text with suggested segments and reasons.
    """
    try:
        vs = _get_vectorstore()
        llm = _get_llm()
        from src.chains.mood_search import build_mood_search_chain
        result = build_mood_search_chain(vs, llm).invoke(description)
        return result.get("answer", str(result))
    except Exception as e:
        return f"[mood_search error] {e}"


@mcp.tool()
def segment_search(
    query: str,
    k: int = 5,
    phase: str | None = None,
    dominant_emotion: str | None = None,
    brainwave_band: str | None = None,
    method_name: str | None = None,
    min_avg_pause: float | None = None,
    max_avg_pause: float | None = None,
) -> str:
    """
    Search meditation segments by semantic similarity with optional metadata filters.
    Returns raw segment data (text + metadata) as JSON.

    Args:
        query: Semantic search query (Chinese or English).
        k: Number of segments to return (default 5).
        phase: Script phase filter — intro | setup | breathing | induction |
               visualization | affirmation | interactive | closing | unknown
        dominant_emotion: Emotion filter — calm | happy | melancholic |
                          sad | afraid | disgusted | angry | surprised
        brainwave_band: Binaural target — theta | delta | alpha | beta | none
        method_name: Exact method name, e.g. "Train", "Julia", "Alice".
        min_avg_pause: Minimum average sentence pause (seconds). Use ≥2.5 for
                       slow/contemplative pacing.
        max_avg_pause: Maximum average sentence pause (seconds).

    Returns:
        JSON array of segments, each with: text, product_id, method_name,
        phase, dominant_emotion, avg_pause, brainwave_band, duration.
    """
    try:
        from src.retrieval.metadata_filter import build_metadata_filter_retriever
        vs = _get_vectorstore()
        retriever = build_metadata_filter_retriever(
            vs=vs,
            k=k,
            phase=phase,
            dominant_emotion=dominant_emotion,
            brainwave_band=brainwave_band,
            method_name=method_name,
            min_avg_pause=min_avg_pause,
            max_avg_pause=max_avg_pause,
        )
        docs = retriever.invoke(query)
        results = [
            {
                "text": doc.page_content,
                "product_id": doc.metadata.get("product_id"),
                "method_name": doc.metadata.get("method_name"),
                "phase": doc.metadata.get("phase"),
                "dominant_emotion": doc.metadata.get("dominant_emotion"),
                "avg_pause": doc.metadata.get("avg_pause"),
                "brainwave_band": doc.metadata.get("brainwave_band"),
                "duration": doc.metadata.get("duration"),
            }
            for doc in docs
        ]
        return json.dumps(results, ensure_ascii=False, indent=2)
    except Exception as e:
        return f"[segment_search error] {e}"


@mcp.tool()
def get_vectorstore_stats() -> str:
    """
    Return statistics about the meditation segment vector store.

    Returns:
        JSON with total_segments, total_products, phase distribution,
        and top method name distribution.
    """
    try:
        stats = _get_vectorstore().get_stats()
        return json.dumps(stats, ensure_ascii=False, indent=2)
    except Exception as e:
        return f"[get_vectorstore_stats error] {e}"


@mcp.tool()
def ingest_pluto_data(product_dir: str, force: bool = False) -> str:
    """
    Ingest meditation content from a Pluto product directory into the vector store.

    Only needed when new products are added to Pluto. Already-ingested products
    are skipped by default to avoid duplicates.

    Args:
        product_dir: Absolute path to the Pluto product directory
                     (e.g. /path/to/pluto/src/product/).
        force: If True, re-ingest all products even if already present.

    Returns:
        Plain-text ingestion summary.
    """
    try:
        from src.ingestion.pipeline import ingest_pluto_dir
        result = ingest_pluto_dir(
            product_base_dir=Path(product_dir),
            vectorstore=_get_vectorstore(),
            skip_existing=not force,
        )
        return (
            f"导入完成: {result['products']} 个产品, "
            f"{result['segments']} 个片段, "
            f"跳过 {result['skipped']} 个已存在产品"
        )
    except Exception as e:
        return f"[ingest_pluto_data error] {e}"


if __name__ == "__main__":
    mcp.run()
