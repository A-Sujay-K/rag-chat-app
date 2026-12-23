"""
ingest.py — CLI script to ingest documents into the vector store.

Usage:
    python ingest.py

This reads all supported files from the configured DATA_DIR,
chunks and embeds them, and stores the vectors in ChromaDB.
Run this once after adding or updating documents in the data/ folder.
"""

import logging
import sys
import time

from config import (
    DATA_DIR,
    EMBEDDING_PROVIDER,
    LLM_PROVIDER,
    LOG_LEVEL,
    validate_config,
)
from rag_engine import ingest_documents

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    print("=" * 60)
    print("  RAG Document Ingestion Pipeline")
    print("=" * 60)
    print(f"  Data folder   : {DATA_DIR}")
    print(f"  LLM provider  : {LLM_PROVIDER}")
    print(f"  Embed provider: {EMBEDDING_PROVIDER}")
    print("=" * 60)
    print()

    start = time.time()

    try:
        validate_config()
        ingest_documents()
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception:
        logger.exception("Unexpected error during ingestion.")
        sys.exit(1)

    elapsed = time.time() - start
    print(f"\nCompleted in {elapsed:.1f} seconds")
    print("You can now run: chainlit run app.py -w")


if __name__ == "__main__":
    main()
