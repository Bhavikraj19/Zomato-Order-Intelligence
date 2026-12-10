
import json
from pathlib import Path

import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "help_center.json"
DB_PATH = ROOT / "models" / "partD_chroma_db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "zomato_help_center"


# --------------------------------------------------
# 2. LOAD HELP-CENTRE DOCUMENTS
# --------------------------------------------------

print("\n===== PART D - TASK 2: RETRIEVAL INDEX =====")

with open(DATA_PATH, "r", encoding="utf-8") as file:
    documents = json.load(file)

print("Documents loaded:", len(documents))


# --------------------------------------------------
# 3. DOCUMENT LENGTH ANALYSIS
# --------------------------------------------------

original_texts = [item["text"] for item in documents]

indexed_texts = [
    f'{item["doc_id"]}: {item["text"]}'
    for item in documents
]

longest_original = max(len(text) for text in original_texts)
longest_indexed = max(len(text) for text in indexed_texts)

print("\n===== DOCUMENT LENGTH ANALYSIS =====")
print("Longest original policy text:", longest_original, "characters")
print("Longest indexed string:", longest_indexed, "characters")


# --------------------------------------------------
# 4. RECURSIVE CHARACTER SPLITTER TEST
# --------------------------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=0
)

original_chunks = [
    splitter.split_text(text)
    for text in original_texts
]

indexed_chunks = [
    splitter.split_text(text)
    for text in indexed_texts
]

original_chunk_counts = [len(chunks) for chunks in original_chunks]
indexed_chunk_counts = [len(chunks) for chunks in indexed_chunks]

print("\n===== RECURSIVE CHARACTER SPLITTER TEST =====")
print("Chunk size: 300 characters")
print("Chunk overlap: 0")

print(
    "Original policy documents with one chunk:",
    sum(count == 1 for count in original_chunk_counts),
    "/",
    len(documents)
)

print(
    "Indexed strings with one chunk:",
    sum(count == 1 for count in indexed_chunk_counts),
    "/",
    len(documents)
)

print("Original policy chunk counts:", original_chunk_counts)
print("Indexed string chunk counts:", indexed_chunk_counts)

if all(count == 1 for count in original_chunk_counts):
    print("Result: All original policies remain single chunks.")

if all(count == 1 for count in indexed_chunk_counts):
    print("Result: All indexed strings remain single chunks.")

print(
    "Observation: Splitting these short, self-contained policy documents "
    "would unnecessarily divide their context."
)


# --------------------------------------------------
# 5. PREPARE INDEXED TEXT AND METADATA
# --------------------------------------------------

document_ids = []
metadatas = []

for item in documents:
    doc_id = item["doc_id"]
    text = item["text"]

    parts = doc_id.split("-")

    assert parts[0] == "ZPOL", f"Invalid document ID: {doc_id}"
    assert len(parts) >= 3, f"Invalid document ID: {doc_id}"

    category = parts[1]

    document_ids.append(doc_id)

    metadatas.append({
        "doc_id": doc_id,
        "category": category,
        "text": text
    })

assert len(indexed_texts) == len(documents)
assert len(set(document_ids)) == len(document_ids)

print("\nIndexed strings prepared:", len(indexed_texts))


# --------------------------------------------------
# 6. LOAD LOCAL SENTENCE EMBEDDING MODEL
# --------------------------------------------------

print("\nLoading sentence embedding model...")

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

print("Embedding model loaded successfully.")


# --------------------------------------------------
# 7. GENERATE NORMALIZED DOCUMENT EMBEDDINGS
# --------------------------------------------------

print("\nGenerating document embeddings...")

embeddings = model.encode(
    indexed_texts,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

expected_dimension = model.get_sentence_embedding_dimension()

assert embeddings.ndim == 2
assert embeddings.shape[0] == len(documents)
assert embeddings.shape[1] == expected_dimension

embedding_norms = np.linalg.norm(embeddings, axis=1)

assert np.allclose(
    embedding_norms,
    1.0,
    atol=1e-5
), "Document embeddings are not normalized!"

print("Embedding shape:", embeddings.shape)
print("Embedding dimension:", expected_dimension)
print("All document embeddings have unit length.")


# --------------------------------------------------
# 8. CREATE PERSISTENT CHROMA DATABASE
# --------------------------------------------------

DB_PATH.mkdir(parents=True, exist_ok=True)

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

existing_collections = client.list_collections()

existing_names = {
    item if isinstance(item, str) else item.name
    for item in existing_collections
}

if COLLECTION_NAME in existing_names:
    client.delete_collection(name=COLLECTION_NAME)
    print("Previous collection deleted.")

collection = client.create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

print("New Chroma collection created.")


# --------------------------------------------------
# 9. STORE DOCUMENTS, EMBEDDINGS AND METADATA
# --------------------------------------------------

collection.add(
    ids=document_ids,
    documents=indexed_texts,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
)

print("Documents stored successfully.")


# --------------------------------------------------
# 10. VERIFY STORED DOCUMENT COUNT
# --------------------------------------------------

stored_count = collection.count()

assert stored_count == len(documents)

print("\nStored document count:", stored_count)


# --------------------------------------------------
# 11. TEST CATEGORY-FILTERED RETRIEVAL
# --------------------------------------------------

test_query = "How long does a refund take?"

query_embedding = model.encode(
    [test_query],
    convert_to_numpy=True,
    normalize_embeddings=True
)

assert query_embedding.shape[1] == expected_dimension

query_norm = np.linalg.norm(query_embedding[0])

assert np.isclose(query_norm, 1.0, atol=1e-5)

results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=3,
    where={"category": "RF"}
)

print("\n===== FILTERED RETRIEVAL TEST =====")
print("Query:", test_query)
print("Category filter: RF")

for doc_id, result_text, distance in zip(
    results["ids"][0],
    results["documents"][0],
    results["distances"][0]
):
    print("\nDocument ID:", doc_id)
    print("Document:", result_text)
    print("Cosine distance:", round(distance, 4))


# --------------------------------------------------
# 12. FINAL RESULT
# --------------------------------------------------

print("\n======================================")
print("RETRIEVAL INDEX BUILT SUCCESSFULLY!")
print("Total documents:", stored_count)
print("Embedding dimension:", expected_dimension)
print("Similarity metric: Cosine")
print("Database location:", DB_PATH)
print("======================================")
