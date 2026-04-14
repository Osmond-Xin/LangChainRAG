"""Semantic retriever: pure vector similarity search."""

from langchain_core.vectorstores import VectorStoreRetriever

from src.vectorstore.store import MeditationVectorStore


def build_semantic_retriever(vs: MeditationVectorStore, k: int = 5) -> VectorStoreRetriever:
    """
    Basic semantic retriever using cosine similarity over the embedding space.

    Best for: open-ended queries about meditation content, mood, or themes.
    """
    return vs.as_retriever(k=k)
