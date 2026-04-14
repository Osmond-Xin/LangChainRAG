"""
End-to-end ingestion pipeline.

Scans a Pluto product directory, loads all transcript.json files,
chunks them into segments, and upserts into ChromaDB.
Also supports appending a single transcript file for future meditations.
"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.documents import Document
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from src.ingestion.loader import MeditationTranscriptLoader

console = Console()


def load_product_docs(product_dir: Path, product_id: str, method_name: str | None = None) -> list[Document]:
    """Load and chunk a single product directory into Documents."""
    loader = MeditationTranscriptLoader(
        product_dir=product_dir,
        product_id=product_id,
        method_name=method_name,
    )
    return list(loader.lazy_load())


def ingest_pluto_dir(
    product_base_dir: Path,
    vectorstore,
    skip_existing: bool = True,
) -> dict:
    """
    Scan all product subdirectories in product_base_dir and ingest into vectorstore.

    Returns a summary dict with counts.
    """
    product_base_dir = Path(product_base_dir)
    if not product_base_dir.exists():
        raise FileNotFoundError(f"Product directory not found: {product_base_dir}")

    # Find all subdirectories with a transcript.json
    product_dirs = sorted([
        d for d in product_base_dir.iterdir()
        if d.is_dir() and (d / "transcript.json").exists()
    ])

    if not product_dirs:
        console.print("[yellow]No transcript.json files found.[/yellow]")
        return {"products": 0, "segments": 0, "skipped": 0}

    # Get already-ingested product IDs to support incremental upserts
    existing_ids: set[str] = set()
    if skip_existing:
        try:
            existing_ids = vectorstore.get_ingested_product_ids()
        except Exception:
            pass

    total_segments = 0
    skipped = 0
    ingested_products = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Ingesting products...", total=len(product_dirs))

        for product_dir in product_dirs:
            product_id = product_dir.name
            progress.update(task, description=f"Loading {product_id}...")

            if product_id in existing_ids:
                skipped += 1
                progress.advance(task)
                continue

            docs = load_product_docs(product_dir, product_id)
            if docs:
                vectorstore.add_documents(docs, product_id=product_id)
                total_segments += len(docs)
                ingested_products += 1

            progress.advance(task)

    return {
        "products": ingested_products,
        "segments": total_segments,
        "skipped": skipped,
    }


def ingest_single_file(
    transcript_path: Path,
    product_id: str,
    method_name: str,
    vectorstore,
) -> int:
    """
    Ingest a single transcript.json file into the vectorstore.
    Useful for adding new meditations not in the Pluto product directory.

    Returns: number of segments ingested.
    """
    transcript_path = Path(transcript_path)
    product_dir = transcript_path.parent

    docs = load_product_docs(product_dir, product_id, method_name=method_name)
    if docs:
        vectorstore.add_documents(docs, product_id=product_id)
    return len(docs)
