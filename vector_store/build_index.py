"""
Builds the vector index of historical fraud cases.

Reads historical_cases from MySQL and embeds each case's compact
embedding_text field with all-MiniLM-L6-v2, storing the vectors in a
persistent ChromaDB collection. The full narrative and evidence JSON are
saved as metadata, so a query returns both the similarity-ranked match and
the readable text the Investigation Agent needs.

The collection is deleted and rebuilt on every run, so re-running keeps the
index in sync with the table.

"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chromadb
from sentence_transformers import SentenceTransformer
from sqlalchemy import text

from utils.db import get_engine
from utils.logging_config import get_logger

logger = get_logger(__name__)

MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "historical_cases"
CHROMA_PATH = str(Path(__file__).resolve().parent / "chroma_db")
BATCH_SIZE = 200  # encode/insert in batches rather than one giant call


def fetch_all_historical_cases():
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text("""
                SELECT source_transaction_id, narrative, embedding_text, evidence, generation_method
                FROM historical_cases
            """)
        ).fetchall()
    return rows


def build_index():
    logger.info(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    logger.info("Fetching all historical_cases rows...")
    rows = fetch_all_historical_cases()
    logger.info(f"Fetched {len(rows)} rows")

    logger.info(f"Connecting to persistent ChromaDB at {CHROMA_PATH}")
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Rebuild from scratch each run; keeps the index in sync if
    # historical_cases or embedding_text logic changes upstream.
    try:
        client.delete_collection(COLLECTION_NAME)
        logger.info("Deleted existing collection (rebuilding fresh).")
    except Exception:
        pass  # collection didn't exist yet, fine on first run

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"embedding_model": MODEL_NAME, "source_table": "historical_cases"},
    )

    total = len(rows)
    for start in range(0, total, BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]

        ids = [str(r.source_transaction_id) for r in batch]
        embedding_texts = [r.embedding_text for r in batch]
        embeddings = model.encode(embedding_texts).tolist()

        metadatas = [
            {
                "source_transaction_id": r.source_transaction_id,
                "narrative": r.narrative,
                "evidence": r.evidence,
                "generation_method": r.generation_method,
            }
            for r in batch
        ]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=embedding_texts,  # Chroma's own copy, used for its keyword-search features
        )
        logger.info(f"Indexed {min(start + BATCH_SIZE, total)}/{total} cases...")

    logger.info(f"Done. Collection '{COLLECTION_NAME}' now has {collection.count()} vectors.")
    return collection


if __name__ == "__main__":
    build_index()