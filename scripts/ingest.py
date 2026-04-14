#!/usr/bin/env python3
"""
One-shot ingestion script.

Usage:
  # Ingest all Pluto products
  python scripts/ingest.py --source /path/to/pluto/src/product/

  # Use PLUTO_PRODUCT_DIR from .env
  python scripts/ingest.py

  # Append a single new transcript
  python scripts/ingest.py --file /path/to/transcript.json --product-id new_001 --method "Custom"

  # Force re-ingest (ignore existing)
  python scripts/ingest.py --force
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table import Table

from src.config import settings
from src.ingestion.pipeline import ingest_pluto_dir, ingest_single_file
from src.vectorstore.store import MeditationVectorStore, build_embedding_model

console = Console()


def main():
    parser = argparse.ArgumentParser(description="Ingest meditation transcripts into ChromaDB")
    parser.add_argument("--source", type=Path, help="Pluto product base directory")
    parser.add_argument("--file", type=Path, help="Single transcript.json file to ingest")
    parser.add_argument("--product-id", type=str, help="Product ID for single file ingestion")
    parser.add_argument("--method", type=str, help="Method name for single file ingestion")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if product already exists")
    args = parser.parse_args()

    console.print("\n[bold blue]Meditation RAG — Data Ingestion[/bold blue]")
    console.print(f"  LLM model : {settings.model_name}")
    console.print(f"  Embedding : {settings.embedding_provider}")
    console.print(f"  ChromaDB  : {settings.chroma_persist_dir}\n")

    # Build embedding model
    console.print("[dim]Loading embedding model...[/dim]")
    embeddings = build_embedding_model(
        provider=settings.embedding_provider,
        api_url=settings.api_url,
        api_key=settings.api_key,
    )

    # Init vector store
    vs = MeditationVectorStore(
        embeddings=embeddings,
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
    )

    if args.file:
        # Single file mode
        if not args.product_id:
            console.print("[red]--product-id is required with --file[/red]")
            sys.exit(1)
        if not args.file.exists():
            console.print(f"[red]File not found: {args.file}[/red]")
            sys.exit(1)

        console.print(f"Ingesting single file: [bold]{args.file}[/bold]")
        n = ingest_single_file(
            transcript_path=args.file,
            product_id=args.product_id,
            method_name=args.method or args.product_id,
            vectorstore=vs,
        )
        console.print(f"[green]Done:[/green] {n} segments ingested for product '{args.product_id}'")

    else:
        # Batch mode
        source = args.source or (Path(settings.pluto_product_dir) if settings.pluto_product_dir else None)
        if not source:
            console.print("[red]No source directory. Set PLUTO_PRODUCT_DIR in .env or pass --source.[/red]")
            sys.exit(1)

        result = ingest_pluto_dir(
            product_base_dir=source,
            vectorstore=vs,
            skip_existing=not args.force,
        )

        console.print(f"\n[green bold]Ingestion complete![/green bold]")
        console.print(f"  Products ingested : {result['products']}")
        console.print(f"  Segments created  : {result['segments']}")
        console.print(f"  Products skipped  : {result['skipped']} (already in DB)")

    # Print final stats
    stats = vs.get_stats()
    console.print(f"\n[bold]Vector Store Summary[/bold]")
    console.print(f"  Total segments : {stats['total_segments']}")
    console.print(f"  Total products : {stats['total_products']}")

    if stats["methods"]:
        table = Table(title="Method Distribution", show_header=True)
        table.add_column("Method", style="cyan")
        table.add_column("Segments", justify="right")
        for method, count in stats["methods"].items():
            table.add_row(method, str(count))
        console.print(table)


if __name__ == "__main__":
    main()
