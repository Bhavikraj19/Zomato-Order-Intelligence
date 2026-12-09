import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.retrieval import dense_retrieve


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "partD_oos_questions.json"

OUTPUT_PATH = ROOT / "reports" / "partD_task4_threshold_results.json"
THRESHOLD_PATH = ROOT / "models" / "answer_threshold.json"

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


# --------------------------------------------------
# LOAD EVALUATION QUESTIONS
# --------------------------------------------------

with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
    golden_questions = json.load(file)

with open(OOS_PATH, "r", encoding="utf-8") as file:
    oos_questions = json.load(file)

assert len(golden_questions) == 16
assert len(oos_questions) == 8

print("\n===== PART D - TASK 4: THRESHOLD EVALUATION =====")
print("In-scope questions:", len(golden_questions))
print("Out-of-scope questions:", len(oos_questions))


# --------------------------------------------------
# CALCULATE DENSE SIMILARITY SCORES
# --------------------------------------------------

def get_similarity(question):
    results = dense_retrieve(question, top_k=1)

    if not results:
        return None

    return float(results[0]["score"])


print("\nCalculating in-scope similarity scores...")

in_scope_scores = []

for item in golden_questions:
    score = get_similarity(item["question"])
    in_scope_scores.append(score)

print("In-scope scores calculated:", len(in_scope_scores))


print("\nCalculating out-of-scope similarity scores...")

oos_scores = []

for item in oos_questions:
    score = get_similarity(item["question"])
    oos_scores.append(score)

print("Out-of-scope scores calculated:", len(oos_scores))


# --------------------------------------------------
# EVALUATE ALL THRESHOLDS
# --------------------------------------------------

evaluation_results = []

print("\n===== THRESHOLD COMPARISON =====")

print(
    f"{'Threshold':<12}"
    f"{'In-scope answered':<20}"
    f"{'OOS refused':<16}"
    f"{'Combined correct':<18}"
)

print("-" * 66)

for threshold in THRESHOLDS:

    # In-scope questions should pass the threshold.
    golden_answered = sum(
        score is not None and score >= threshold
        for score in in_scope_scores
    )

    # Out-of-scope questions should be refused.
    oos_refused = sum(
        score is None or score < threshold
        for score in oos_scores
    )

    in_scope_share = golden_answered / len(golden_questions)
    oos_refused_share = oos_refused / len(oos_questions)

    combined_correct = (
        golden_answered + oos_refused
    ) / (
        len(golden_questions) + len(oos_questions)
    )

    result = {
        "threshold": threshold,
        "golden_answered": golden_answered,
        "in_scope_answered_share": in_scope_share,
        "oos_refused": oos_refused,
        "oos_refused_share": oos_refused_share,
        "combined_correct": combined_correct
    }

    evaluation_results.append(result)

    print(
        f"{threshold:<12.2f}"
        f"{in_scope_share:<20.2%}"
        f"{oos_refused_share:<16.2%}"
        f"{combined_correct:<18.2%}"
    )


# --------------------------------------------------
# SELECT BEST THRESHOLD
# Highest combined score; ties go to lower threshold.
# --------------------------------------------------

best_result = sorted(
    evaluation_results,
    key=lambda result: (
        -result["combined_correct"],
        result["threshold"]
    )
)[0]

best_threshold = best_result["threshold"]


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)

output = {
    "total_in_scope": len(golden_questions),
    "total_out_of_scope": len(oos_questions),
    "threshold_results": evaluation_results,
    "selected_threshold": best_threshold,
    "selection_rule": "Highest combined correct behaviour; ties select lower threshold."
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(output, file, indent=2)

with open(THRESHOLD_PATH, "w", encoding="utf-8") as file:
    json.dump(
        {"threshold": best_threshold},
        file,
        indent=2
    )


# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\n===== SELECTED THRESHOLD =====")
print("Best threshold:", best_threshold)
print(
    "Combined correct behaviour:",
    f"{best_result['combined_correct']:.2%}"
)

print("\nResults saved to:", OUTPUT_PATH)
print("Selected threshold saved to:", THRESHOLD_PATH)

print("\n===== TASK 4 THRESHOLD EVALUATION COMPLETE =====")