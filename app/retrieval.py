import json
import re
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder


# --------------------------------------------------
# PROJECT SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "help_center.json"
DB_PATH = ROOT / "models" / "partD_chroma_db"

COLLECTION_NAME = "zomato_help_center"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# --------------------------------------------------
# LOAD DOCUMENTS
# --------------------------------------------------

with open(DATA_PATH, "r", encoding="utf-8") as file:
    DOCUMENTS = json.load(file)

DOC_LOOKUP = {
    item["doc_id"]: f'{item["doc_id"]}: {item["text"]}'
    for item in DOCUMENTS
}

DOC_IDS = list(DOC_LOOKUP.keys())
DOC_TEXTS = [DOC_LOOKUP[doc_id] for doc_id in DOC_IDS]


# --------------------------------------------------
# LOAD PERSISTENT CHROMA COLLECTION
# --------------------------------------------------

client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_collection(name=COLLECTION_NAME)


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL,
    device="cpu"
)

print("Embedding model loaded.")

cross_encoder = None


def load_cross_encoder():
    """Load cross-encoder only when needed."""
    global cross_encoder

    if cross_encoder is None:
        print("Loading cross-encoder model...")
        cross_encoder = CrossEncoder(
            CROSS_ENCODER_MODEL,
            device="cpu"
        )
        print("Cross-encoder loaded.")

    return cross_encoder


# --------------------------------------------------
# TOKENIZATION FOR BM25
# --------------------------------------------------

def tokenize(text):
    """Tokenize text using the required regex."""
    return re.findall(r"[a-z0-9]+", text.lower())


# --------------------------------------------------
# DENSE RETRIEVAL
# --------------------------------------------------

def dense_retrieve(question, top_k=10):
    """Retrieve documents using cosine similarity."""

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    assert query_embedding.ndim == 2
    assert query_embedding.shape[1] == embedding_model.get_embedding_dimension()
    assert np.isclose(
        np.linalg.norm(query_embedding[0]),
        1.0,
        atol=1e-5
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, len(DOC_IDS))
    )

    retrieved = []

    for doc_id, distance in zip(
        results["ids"][0],
        results["distances"][0]
    ):
        retrieved.append({
            "doc_id": doc_id,
            "score": 1.0 - distance
        })

    return retrieved


# --------------------------------------------------
# BM25 RETRIEVAL
# --------------------------------------------------

def bm25_retrieve(question, top_k=10):
    """Retrieve documents using BM25 keyword matching."""

    from rank_bm25 import BM25Okapi

    tokenized_documents = [
        tokenize(text)
        for text in DOC_TEXTS
    ]

    bm25 = BM25Okapi(tokenized_documents)

    query_tokens = tokenize(question)
    scores = bm25.get_scores(query_tokens)

    results = []

    for index, score in enumerate(scores):
        # Keep only positive BM25 results.
        if score > 0:
            results.append({
                "doc_id": DOC_IDS[index],
                "score": float(score)
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


# --------------------------------------------------
# HYBRID RETRIEVAL USING RRF
# --------------------------------------------------

def hybrid_retrieve(question, top_k=10, rrf_k=60):
    """Combine Dense and BM25 rankings using Reciprocal Rank Fusion."""

    dense_results = dense_retrieve(question, top_k=10)
    bm25_results = bm25_retrieve(question, top_k=10)

    rrf_scores = {}

    for ranking in [dense_results, bm25_results]:
        for rank, item in enumerate(ranking, start=1):
            doc_id = item["doc_id"]

            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0.0)
                + 1.0 / (rrf_k + rank)
            )

    results = [
        {
            "doc_id": doc_id,
            "score": score
        }
        for doc_id, score in rrf_scores.items()
    ]

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


# --------------------------------------------------
# CROSS-ENCODER RERANKING
# --------------------------------------------------

def cross_encoder_retrieve(question, top_k=10):
    """Rerank Hybrid top-10 documents using a cross-encoder."""

    hybrid_results = hybrid_retrieve(
        question,
        top_k=10
    )

    if not hybrid_results:
        return []

    model = load_cross_encoder()

    pairs = [
        (
            question,
            DOC_LOOKUP[item["doc_id"]]
        )
        for item in hybrid_results
    ]

    scores = model.predict(pairs)

    reranked = []

    for item, score in zip(hybrid_results, scores):
        reranked.append({
            "doc_id": item["doc_id"],
            "score": float(score)
        })

    reranked.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return reranked[:top_k]


# --------------------------------------------------
# QUICK MODULE TEST
# --------------------------------------------------

if __name__ == "__main__":

    test_question = (
        "How long until my cancelled order's money comes back?"
    )

    print("\n===== RETRIEVAL MODULE TEST =====")
    print("Question:", test_question)

    methods = {
        "DENSE": dense_retrieve,
        "BM25": bm25_retrieve,
        "HYBRID RRF": hybrid_retrieve,
        "CROSS-ENCODER": cross_encoder_retrieve
    }

    for method_name, method in methods.items():

        print(f"\n{method_name} TOP RESULTS:")

        results = method(test_question, top_k=3)

        for rank, result in enumerate(results, start=1):
            print(
                f"{rank}. {result['doc_id']} "
                f"(score: {result['score']:.4f})"
            )