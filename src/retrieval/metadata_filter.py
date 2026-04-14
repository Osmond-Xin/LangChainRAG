"""
Metadata-filter retriever.

Builds a Chroma $where filter from structured parameters and combines it
with semantic search. Demonstrates Chroma's native metadata filtering.
"""

from __future__ import annotations

from langchain_core.vectorstores import VectorStoreRetriever

from src.vectorstore.store import MeditationVectorStore


def build_metadata_filter_retriever(
    vs: MeditationVectorStore,
    k: int = 5,
    method_name: str | None = None,
    phase: str | None = None,
    min_avg_pause: float | None = None,
    max_avg_pause: float | None = None,
    dominant_emotion: str | None = None,
    brainwave_band: str | None = None,
    min_emotion_intensity: float | None = None,
) -> VectorStoreRetriever:
    """
    Semantic retriever with optional structured metadata filters.

    Supported filters:
    - method_name: exact match (e.g. "Train")
    - phase: exact match (e.g. "breathing", "visualization", "affirmation")
    - min_avg_pause / max_avg_pause: pause duration range in seconds
    - dominant_emotion: exact match (e.g. "calm", "happy")
    - brainwave_band: "delta" | "theta" | "alpha" | "beta" | "none"
    - min_emotion_intensity: threshold on summed emotion values

    All non-None filters are combined with $and.
    """
    conditions: list[dict] = []

    if method_name:
        conditions.append({"method_name": {"$eq": method_name}})
    if phase:
        conditions.append({"phase": {"$eq": phase}})
    if dominant_emotion:
        conditions.append({"dominant_emotion": {"$eq": dominant_emotion}})
    if brainwave_band:
        conditions.append({"brainwave_band": {"$eq": brainwave_band}})
    if min_avg_pause is not None:
        conditions.append({"avg_pause": {"$gte": min_avg_pause}})
    if max_avg_pause is not None:
        conditions.append({"avg_pause": {"$lte": max_avg_pause}})
    if min_emotion_intensity is not None:
        conditions.append({"emotion_intensity": {"$gte": min_emotion_intensity}})

    where: dict | None = None
    if len(conditions) == 1:
        where = conditions[0]
    elif len(conditions) > 1:
        where = {"$and": conditions}

    return vs.as_retriever(k=k, where=where)
