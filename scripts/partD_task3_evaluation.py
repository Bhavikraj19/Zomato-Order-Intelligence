import json
import sys
from pathlib import Path

# Make project root importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.retrieval import (
    dense_retrieve,
    bm25_retrieve,
    hybrid_retrieve,
    cross_encoder_retrieve
)


# --------------------------------------------------
# LOAD GOLDEN QUESTIONS
# --------------------------------------------------

GOLDEN_PATH = ROOT / "data" / "golden_set.json"

with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
    golden_questions = json.load(file)

assert len(golden_questions) == 16

print("\n===== PART D - TASK 3: RETRIEVAL EVALUATION =====")
print("Golden questions:", len(golden_questions))


# --------------------------------------------------
# RETRIEVAL METHODS
# --------------------------------------------------

methods = {
    "Dense": dense_retrieve,
    "BM25": bm25_retrieve,
    "Hybrid RRF": hybrid_retrieve,
    "Cross-encoder": cross_encoder_retrieve
}

rank_results = {
    method_name: []
    for method_name in methods
}


# --------------------------------------------------
# EVALUATE EACH QUESTION
# --------------------------------------------------

for index, item in enumerate(golden_questions, start=1):

    question = item["question"]
    expected_doc_id = item["expected_doc_id"]

    print(f"\nQuestion {index}/16: {question}")

    for method_name, method in methods.items():

        results = method(question, top_k=10)

        rank = None

        for position, result in enumerate(results, start=1):
            if result["doc_id"] == expected_doc_id:
                rank = position
                break

        rank_results[method_name].append(rank)

        print(
            f"  {method_name}: "
            f"{'Miss' if rank is None else 'Rank ' + str(rank)}"
        )


# --------------------------------------------------
# CALCULATE HIT@3 AND MRR
# --------------------------------------------------

print("\n\n===== RETRIEVAL METRICS =====")

metrics = {}

for method_name, ranks in rank_results.items():

    hit_at_3 = sum(
        rank is not None and rank <= 3
        for rank in ranks
    ) / len(ranks)

    mrr = sum(
        0.0 if rank is None else 1.0 / rank
        for rank in ranks
    ) / len(ranks)

    metrics[method_name] = {
        "Hit@3": hit_at_3,
        "MRR": mrr
    }

    print(f"\n{method_name}")
    print(f"  Hit@3: {hit_at_3:.4f} ({hit_at_3 * 100:.2f}%)")
    print(f"  MRR:    {mrr:.4f}")


# --------------------------------------------------
# PRINT 16-ROW RANK TABLE
# --------------------------------------------------

print("\n\n===== EXPECTED DOCUMENT RANK TABLE =====")

headers = [
    "No.",
    "Expected Doc",
    "Dense",
    "BM25",
    "Hybrid RRF",
    "Cross-encoder"
]

print(" | ".join(headers))
print("-" * 95)

for index, item in enumerate(golden_questions):

    row = [
        str(index + 1),
        item["expected_doc_id"]
    ]

    for method_name in methods:
        rank = rank_results[method_name][index]
        row.append("Miss" if rank is None else str(rank))

    print(" | ".join(row))


# --------------------------------------------------
# SAVE RESULTS AS JSON
# --------------------------------------------------

output_path = ROOT / "reports" / "partD_task3_results.json"

output_path.parent.mkdir(parents=True, exist_ok=True)

output = {
    "total_questions": len(golden_questions),
    "metrics": metrics,
    "questions": []
}

for index, item in enumerate(golden_questions):

    question_result = {
        "question": item["question"],
        "expected_doc_id": item["expected_doc_id"],
        "ranks": {}
    }

    for method_name in methods:
        question_result["ranks"][method_name] = (
            rank_results[method_name][index]
        )

    output["questions"].append(question_result)

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(output, file, indent=2)

print("\nResults saved to:", output_path)
print("\n===== TASK 3 EVALUATION FINISHED =====")