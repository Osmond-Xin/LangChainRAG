"""
ChromaDB vector store wrapper with MiniMax / local embedding support.

Provides a unified interface for ingestion, retrieval, and statistics.
"""

from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def build_embedding_model(
    provider: str,
    api_url: str,
    api_key: str,
    api_proxy_token: str = "",
) -> Embeddings:
    """
    Build an embedding model based on the configured provider.

    "minimax": MiniMax embo-01 via OpenAI-compatible /embeddings endpoint
    "local": BAAI/bge-m3 via sentence-transformers (free, strong Chinese support)
    """
    if provider == "minimax":
        from langchain_openai import OpenAIEmbeddings
        extra_headers = {}
        if api_proxy_token:
            extra_headers["X-Proxy-Token"] = api_proxy_token
        return OpenAIEmbeddings(
            model="embo-01",
            base_url=api_url,
            api_key=api_key,
            default_headers=extra_headers if extra_headers else None,
            # embo-01 produces 1536-dim vectors
        )
    else:
        # Default: local bge-m3 (multilingual, zero cost)
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="BAAI/bge-m3",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


class MeditationVectorStore:
    """
    Wraps ChromaDB for meditation segment storage and retrieval.

    Supports:
    - Incremental ingestion (skip already-ingested products)
    - Rich metadata filtering
    - Multiple retriever strategies
    """

    def __init__(self, embeddings: Embeddings, persist_dir: str, collection_name: str):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        self._store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )

    @property
    def store(self) -> Chroma:
        return self._store

    def add_documents(self, docs: list[Document], product_id: str | None = None) -> None:
        """Add documents to the vector store. Uses segment_id as the Chroma ID."""
        ids = [doc.metadata["segment_id"] for doc in docs]
        self._store.add_documents(documents=docs, ids=ids)

    def get_ingested_product_ids(self) -> set[str]:
        """Return the set of product_ids already stored in Chroma."""
        result = self._store.get(include=["metadatas"])
        product_ids = {
            m["product_id"]
            for m in result.get("metadatas", [])
            if m and "product_id" in m
        }
        return product_ids

    def as_retriever(self, k: int = 5, where: dict | None = None):
        """Return a basic semantic retriever (optionally with metadata filter)."""
        search_kwargs: dict = {"k": k}
        if where:
            search_kwargs["filter"] = where
        return self._store.as_retriever(search_kwargs=search_kwargs)

    def get_stats(self) -> dict:
        """Return statistics about the stored collection."""
        result = self._store.get(include=["metadatas"])
        metadatas = result.get("metadatas", []) or []

        total_docs = len(metadatas)
        product_ids: set[str] = set()
        method_names: dict[str, int] = {}
        phase_counts: dict[str, int] = {}

        for m in metadatas:
            if not m:
                continue
            product_ids.add(m.get("product_id", ""))
            method = m.get("method_name", "Unknown")
            method_names[method] = method_names.get(method, 0) + 1
            phase = m.get("phase", "unknown")
            phase_counts[phase] = phase_counts.get(phase, 0) + 1

        return {
            "total_segments": total_docs,
            "total_products": len(product_ids),
            "methods": dict(sorted(method_names.items(), key=lambda x: -x[1])),
            "phases": dict(sorted(phase_counts.items(), key=lambda x: -x[1])),
        }

    def clear(self) -> None:
        """Delete all documents from the collection."""
        self._store.delete_collection()
        self._store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self._store._embedding_function,
            persist_directory=self.persist_dir,
        )
