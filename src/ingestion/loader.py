"""
Custom LangChain DocumentLoader for Pluto meditation transcript files.

Reads transcript.json (+ optional meta.json) from a product directory,
chunks the content into semantic phases, and yields LangChain Documents
with rich metadata ready for ChromaDB ingestion.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from src.ingestion.chunker import chunk_product
from src.models.meditation import (
    BinauralBeats,
    MeditationProduct,
    MeditationSentence,
)

# Keyword patterns for inferring method name from transcript text
METHOD_KEYWORDS: list[tuple[str, list[str]]] = [
    ("Julia", ["朱莉娅", "Julia"]),
    ("Train", ["火车", "train"]),
    ("Alice", ["爱丽丝", "兔子洞", "Alice"]),
    ("Lucid Dream", ["清醒梦", "lucid"]),
    ("ADHD", ["ADHD", "注意力"]),
    ("Hug", ["拥抱", "Hug"]),
    ("Estelle", ["埃斯特尔", "Estelle"]),
    ("Void State", ["虚空", "void"]),
    ("Raindrop", ["雨滴", "Raindrop"]),
    ("Waiting Room", ["等候室", "Waiting Room"]),
    ("Intention", ["意图", "Intention"]),
    ("Red Door", ["红门", "Red Door"]),
    ("Double Staircase", ["双楼梯", "Staircase"]),
    ("Raven", ["乌鸦", "Raven"]),
    ("Sunni", ["Sunni"]),
    ("5 Senses", ["五感", "5 senses", "五种感官"]),
]


def _infer_method_name(sentences: list[MeditationSentence], product_id: str) -> str:
    """Guess meditation method from transcript text when meta.json is absent."""
    full_text = " ".join(s.text for s in sentences)
    for method, keywords in METHOD_KEYWORDS:
        if any(kw.lower() in full_text.lower() for kw in keywords):
            return method
    return f"Product-{product_id}"


class MeditationTranscriptLoader(BaseLoader):
    """
    LangChain BaseLoader for a single Pluto meditation product directory.

    Args:
        product_dir: Path to the product directory containing transcript.json
        product_id: Identifier string (e.g. "01", "kaiqi_demo")
        method_name: Override method name; if None, inferred from text or meta.json
    """

    def __init__(
        self,
        product_dir: Path,
        product_id: str,
        method_name: str | None = None,
    ):
        self.product_dir = Path(product_dir)
        self.product_id = product_id
        self.method_name = method_name

    def lazy_load(self) -> Iterator[Document]:
        transcript_path = self.product_dir / "transcript.json"
        if not transcript_path.exists():
            return

        with open(transcript_path, encoding="utf-8") as f:
            data = json.load(f)

        # Parse sentences
        sentences = [
            MeditationSentence(**s) for s in data.get("sentences", [])
        ]
        if not sentences:
            return

        # Parse binaural beats (optional)
        binaural = None
        if "binaural_beats" in data:
            binaural = BinauralBeats(**data["binaural_beats"])

        # Load meta.json if available
        youtube_title = None
        youtube_description = None
        meta_path = self.product_dir / "meta.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            youtube_title = meta.get("youtube_title")
            youtube_description = meta.get("youtube_description")

        # Determine method name
        method_name = (
            self.method_name
            or _infer_method_from_meta(youtube_title)
            or _infer_method_name(sentences, self.product_id)
        )

        product = MeditationProduct(
            product_id=self.product_id,
            method_name=method_name,
            youtube_title=youtube_title,
            youtube_description=youtube_description,
            total_duration=data.get("total_duration", 0.0),
            binaural_beats=binaural,
            sentences=sentences,
        )

        # Chunk into semantic segments and yield Documents
        segments = chunk_product(product)
        for segment in segments:
            yield Document(
                page_content=segment.text,
                metadata=segment.to_chroma_metadata(),
            )


def _infer_method_from_meta(youtube_title: str | None) -> str | None:
    """Extract method name from YouTube title if recognisable."""
    if not youtube_title:
        return None
    title_lower = youtube_title.lower()
    for method, keywords in METHOD_KEYWORDS:
        if any(kw.lower() in title_lower for kw in keywords):
            return method
    return None
