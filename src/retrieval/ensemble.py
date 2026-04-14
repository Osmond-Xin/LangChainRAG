"""
Ensemble retriever using Reciprocal Rank Fusion (RRF).

Combines semantic retrieval and self-query retrieval. RRF re-ranks documents
by their position in each retriever's result list, producing results that
are both semantically relevant AND structurally well-matched.

This is the highest-quality retrieval strategy for the demo.
"""

from __future__ import annotations

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.language_models import BaseChatModel

from src.retrieval.self_query import build_self_query_retriever
from src.retrieval.semantic import build_semantic_retriever
from src.vectorstore.store import MeditationVectorStore


def build_ensemble_retriever(
    vs: MeditationVectorStore,
    llm: BaseChatModel,
    k: int = 5,
    semantic_weight: float = 0.4,
    self_query_weight: float = 0.6,
) -> EnsembleRetriever:
    """
    Reciprocal Rank Fusion of semantic + self-query retrievers.

    Weights control how much each retriever contributes to the final ranking:
    - semantic_weight: pure embedding similarity
    - self_query_weight: LLM-structured query + metadata filter

    Default gives more weight to self-query since it incorporates
    domain knowledge from the LLM's query decomposition.
    """
    semantic = build_semantic_retriever(vs, k=k * 2)   # over-fetch for RRF
    self_query = build_self_query_retriever(vs, llm, k=k * 2)

    return EnsembleRetriever(
        retrievers=[semantic, self_query],
        weights=[semantic_weight, self_query_weight],
    )
