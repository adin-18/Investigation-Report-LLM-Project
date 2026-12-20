"""
Retrieval Agent.

Takes a flagged transaction's evidence and finds the most similar past
fraud cases in the vector index. It builds a short query from the
transaction's key attributes, in the same format used when the index
was built, and returns the top-k matching case narratives.

The returned narratives are passed to the Investigation Agent and the
Baseline Agent as supporting context (the `retrieved_cases` argument).
"""
import json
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
CHROMA_PATH = str(Path(__file__).resolve().parent.parent / "vector_store" / "chroma_db")
DEFAULT_TOP_K = 5

# Loaded once at module import, reused across calls avoids reloading the
# model and reconnecting to Chroma on every single retrieval call.
_model = None
_collection = None


def _get_model():
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {MODEL_NAME}")
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _get_collection():
    global _collection
    if _collection is None:
        logger.info(f"Connecting to ChromaDB at {CHROMA_PATH}")
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


def build_query_text(evidence: dict) -> str:
    """
    Mirrors build_embedding_text() from the historical_cases generator
    notebook exactly the query representation must match the format the
    index was built on, or similarity comparisons are meaningless.
    """
    parts = []
    if evidence.get("TransactionAmt") is not None:
        parts.append(f"amount:{evidence['TransactionAmt']:.2f}")
    if evidence.get("card4"):
        parts.append(evidence["card4"])
    if evidence.get("card6"):
        parts.append(evidence["card6"])
    if evidence.get("DeviceType"):
        parts.append(evidence["DeviceType"])
    if evidence.get("ProductCD"):
        parts.append(f"product-{evidence['ProductCD']}")
    if evidence.get("P_emaildomain"):
        parts.append(evidence["P_emaildomain"])
    if evidence.get("R_emaildomain") and evidence.get("R_emaildomain") != evidence.get("P_emaildomain"):
        parts.append(evidence["R_emaildomain"])
    if evidence.get("dist1") is not None:
        parts.append(f"distance-{evidence['dist1']:.0f}")

    c_cols = [f"C{i}" for i in range(1, 15)]
    active_c = [c for c in c_cols if evidence.get(c) not in (None, 0, 0.0)]
    if active_c:
        parts.append(" ".join(active_c))

    d_cols = [f"D{i}" for i in range(1, 16)]
    active_d_vals = [evidence[d] for d in d_cols if evidence.get(d) is not None]
    if active_d_vals:
        unique_vals = sorted(set(active_d_vals))
        parts.append(f"interval-{unique_vals[0]:.0f}-{unique_vals[-1]:.0f}")

    return " ".join(str(p) for p in parts)


def retrieve_similar_cases(evidence_json: str, top_k: int = DEFAULT_TOP_K) -> list:
    """
    Main entry point. Takes a flagged transaction's evidence JSON (same
    format as fraud_flags.evidence), returns a list of dicts:
        [{"case_id": ..., "narrative": ..., "distance": ...}, ...]
    ordered by similarity (closest first). Returns fewer than top_k, or an
    empty list, if the corpus doesn't have that many relevant matches --
    callers should not assume exactly top_k results.
    """
    evidence = json.loads(evidence_json) if isinstance(evidence_json, str) else evidence_json

    query_text = build_query_text(evidence)
    if not query_text.strip():
        logger.warning("Empty query text built from evidence: no fields present to query on.")
        return []

    model = _get_model()
    collection = _get_collection()

    query_embedding = model.encode([query_text], show_progress_bar=False).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)

    retrieved = []
    for i in range(len(results["ids"][0])):
        retrieved.append({
            "case_id": results["ids"][0][i],
            "narrative": results["metadatas"][0][i]["narrative"],
            "distance": results["distances"][0][i],
        })

    logger.info(f"Retrieved {len(retrieved)} similar cases (requested top_k={top_k})")
    return retrieved


def retrieve_narratives_only(evidence_json: str, top_k: int = DEFAULT_TOP_K) -> list:
    """
    Convenience wrapper matching investigation_agent.build_user_prompt()'s
    retrieved_cases parameter, which expects a plain list of narrative
    strings, not the full dict with case_id/distance metadata.
    """
    cases = retrieve_similar_cases(evidence_json, top_k)
    return [c["narrative"] for c in cases]


def fetch_one_flagged_transaction():
    engine = get_engine()
    with engine.connect() as conn:
        row = conn.execute(text("""
            SELECT transaction_id, fraud_probability, evidence
            FROM fraud_flags
            ORDER BY fraud_probability DESC
            LIMIT 1
        """)).fetchone()
    return row


if __name__ == "__main__":
    transaction_id, fraud_probability, evidence_json = fetch_one_flagged_transaction()

    print(f"\nTesting retrieval for transaction_id={transaction_id} (fraud_probability={fraud_probability})")

    results = retrieve_similar_cases(evidence_json, top_k=5)

    print(f"\nRetrieved {len(results)} cases:")
    for r in results:
        print(f"\n  Case {r['case_id']} (distance: {r['distance']:.4f})")
        print(f"  {r['narrative'][:150]}")