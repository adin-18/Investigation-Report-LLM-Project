"""
Manual retrieval check.

Picks 5 flagged transactions from fraud_flags, builds each one's query text
in the same format used to build the index, retrieves its 5 most similar
historical cases, and prints them side by side for inspection. This is a
quick sanity check that retrieval returns sensible cases, not a formal
precision/recall evaluation.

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
CHROMA_PATH = str(Path(__file__).resolve().parent / "chroma_db")


def build_query_text_from_evidence(evidence: dict) -> str:
    """
    Mirrors build_embedding_text() from the historical_cases generator, so
    a flagged transaction's query representation matches the format the
    index was actually built on.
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


def fetch_sample_flagged_transactions(n=5):
    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text(f"""
                SELECT transaction_id, fraud_probability, evidence
                FROM fraud_flags
                ORDER BY RAND()
                LIMIT {n}
            """)
        ).fetchall()
    return rows


def run_manual_check():
    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(COLLECTION_NAME)

    transactions = fetch_sample_flagged_transactions(5)

    for txn in transactions:
        transaction_id, fraud_probability, evidence_json = txn
        evidence = json.loads(evidence_json)
        query_text = build_query_text_from_evidence(evidence)

        query_embedding = model.encode([query_text]).tolist()
        results = collection.query(query_embeddings=query_embedding, n_results=5)

        
        print(f"FLAGGED TRANSACTION {transaction_id} (fraud_probability={fraud_probability})")
        print(f"Query representation: {query_text}")

        for i in range(len(results["ids"][0])):
            case_id = results["ids"][0][i]
            distance = results["distances"][0][i]
            narrative = results["metadatas"][0][i]["narrative"]
            print(f"\n  #{i+1} Historical case {case_id} (distance: {distance:.4f})")
            print(f"     {narrative[:180]}")

        print("\n Manually check: do these retrieved cases share the query's card type, device, email domain, or product category?\n")


if __name__ == "__main__":
    run_manual_check()