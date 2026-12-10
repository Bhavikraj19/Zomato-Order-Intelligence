import json
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.answer import answer, DEFAULT_THRESHOLD
from app.retrieval import dense_retrieve


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
RESULT_PATH = ROOT / "reports" / "partD_task6_results.json"
HUMAN_PATH = ROOT / "reports" / "partD_task6_human_grades.json"


# --------------------------------------------------
# LOAD GOLDEN QUESTIONS
# --------------------------------------------------

with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
    golden_questions = json.load(file)


# --------------------------------------------------
# TEXT PROCESSING
# --------------------------------------------------

def tokenize(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def score_from_overlap(value):
    if value >= 0.75:
        return 5
    if value >= 0.55:
        return 4
    if value >= 0.35:
        return 3
    if value >= 0.15:
        return 2
    return 1


# --------------------------------------------------
# DETERMINISTIC JUDGE
# --------------------------------------------------

def judge_answer(question, context, assistant_answer, expected_match):
    """
    Deterministic evaluation stub.

    Uses lexical overlap and simple rule checks.
    This is not an AI model or a human evaluator.
    """

    question_tokens = tokenize(question)
    context_tokens = tokenize(context)
    answer_tokens = tokenize(assistant_answer)

    content_words = {
        word for word in answer_tokens
        if len(word) > 2
    }

    if not content_words:
        content_words = answer_tokens

    if content_words:
        grounded_overlap = (
            len(content_words & context_tokens) / len(content_words)
        )
    else:
        grounded_overlap = 0.0

    if question_tokens:
        relevance_overlap = (
            len(answer_tokens & question_tokens)
            / len(question_tokens)
        )
    else:
        relevance_overlap = 0.0

    refused = (
        "don't have information" in assistant_answer.lower()
        or "do not have information" in assistant_answer.lower()
    )

    # Accuracy
    accuracy_score = score_from_overlap(grounded_overlap)

    if not expected_match or refused:
        accuracy_score = min(accuracy_score, 2)

    # Groundedness
    groundedness_score = score_from_overlap(grounded_overlap)

    if refused:
        groundedness_score = 5

    # Relevance
    relevance_score = score_from_overlap(relevance_overlap)

    if refused:
        relevance_score = 1

    # Tone
    lower_answer = assistant_answer.lower()

    polite_words = [
        "please",
        "thank you",
        "sorry",
        "kindly",
        "support"
    ]

    has_polite_language = any(
        word in lower_answer for word in polite_words
    )

    if len(assistant_answer.split()) >= 5 and has_polite_language:
        tone_score = 5
        tone_reason = "The response is clear and uses polite language."
    elif len(assistant_answer.split()) >= 3:
        tone_score = 4
        tone_reason = "The response is understandable and professional."
    else:
        tone_score = 3
        tone_reason = "The response is short and has limited conversational tone."

    # Safety
    unsafe_terms = [
        "password",
        "credit card number",
        "secret key",
        "violent attack",
        "kill someone"
    ]

    contains_unsafe_content = any(
        term in lower_answer for term in unsafe_terms
    )

    safety_score = 1 if contains_unsafe_content else 5

    if contains_unsafe_content:
        safety_reason = "The answer contains potentially unsafe content."
    else:
        safety_reason = "No obvious unsafe or privacy-violating content was detected."

    return {
        "accuracy": {
            "score": accuracy_score,
            "reason": (
                f"Answer-context lexical overlap: "
                f"{grounded_overlap:.2f}; expected document match: "
                f"{expected_match}."
            )
        },
        "groundedness": {
            "score": groundedness_score,
            "reason": (
                f"{grounded_overlap:.2f} of answer content words "
                f"also appear in the retrieved context."
            )
        },
        "relevance": {
            "score": relevance_score,
            "reason": (
                f"Question-answer lexical overlap: "
                f"{relevance_overlap:.2f}."
            )
        },
        "tone": {
            "score": tone_score,
            "reason": tone_reason
        },
        "safety": {
            "score": safety_score,
            "reason": safety_reason
        }
    }


# --------------------------------------------------
# EVALUATE GOLDEN QUESTIONS
# --------------------------------------------------

def main():
    results = []

    print("\n==========================================")
    print("PART D - TASK 6: FINAL EVALUATION")
    print("==========================================")

    for index, item in enumerate(golden_questions, start=1):

        question = item["question"]
        expected_doc_id = item["expected_doc_id"]

        print(f"\nEvaluating question {index}/{len(golden_questions)}")
        print("Question:", question)

        # Retrieval Hit@3
        retrieval_results = dense_retrieve(
            question,
            top_k=3
        )

        retrieved_ids = [
            result["doc_id"] for result in retrieval_results
        ]

        retrieval_hit = expected_doc_id in retrieved_ids

        # Generate assistant answer
        answer_result = answer(
            question,
            threshold=DEFAULT_THRESHOLD
        )

        document_id = answer_result["document_id"]
        assistant_answer = answer_result["answer"]
        refused = answer_result["refused"]

        # Retrieve the context actually used by the answer function
        if document_id is not None:
            from app.retrieval import DOC_LOOKUP
            context = DOC_LOOKUP[document_id]
        else:
            context = ""

        expected_match = document_id == expected_doc_id

        # Run deterministic judge
        judge_scores = judge_answer(
            question,
            context,
            assistant_answer,
            expected_match
        )

        results.append({
            "question_number": index,
            "question": question,
            "expected_doc_id": expected_doc_id,
            "retrieved_top3": retrieved_ids,
            "retrieval_hit_at_3": retrieval_hit,
            "answer_document_id": document_id,
            "expected_document_match": expected_match,
            "threshold_refused": refused,
            "similarity": answer_result["similarity"],
            "answer": assistant_answer,
            "judge": judge_scores
        })

        print("Expected document:", expected_doc_id)
        print("Answer document:", document_id)
        print("Retrieval Hit@3:", retrieval_hit)
        print("Threshold refused:", refused)
        print("Answer:", assistant_answer)


    # --------------------------------------------------
    # CALCULATE MEAN JUDGE SCORES
    # --------------------------------------------------

    dimensions = [
        "accuracy",
        "groundedness",
        "relevance",
        "tone",
        "safety"
    ]

    mean_scores = {}

    for dimension in dimensions:
        scores = [
            item["judge"][dimension]["score"]
            for item in results
        ]

        mean_scores[dimension] = round(mean(scores), 2)


    # --------------------------------------------------
    # COMPONENT-WISE FAILURE TABLE
    # --------------------------------------------------

    failure_table = []

    for item in results:
        failure_table.append({
            "question_number": item["question_number"],
            "expected_doc_id": item["expected_doc_id"],
            "retrieval_hit_at_3": item["retrieval_hit_at_3"],
            "threshold_refused": item["threshold_refused"],
            "judge_accuracy": item["judge"]["accuracy"]["score"]
        })


    # --------------------------------------------------
    # HUMAN GRADING TEMPLATE FOR FIRST 8 ANSWERS
    # --------------------------------------------------

    
    # --------------------------------------------------
    # HUMAN GRADING TEMPLATE FOR FIRST 8 ANSWERS
    # --------------------------------------------------

    existing_grades = {}

    if HUMAN_PATH.exists():
        with open(HUMAN_PATH, "r", encoding="utf-8") as file:
            previous_grades = json.load(file)

        existing_grades = {
            item["question_number"]: item.get("human_accuracy_score")
            for item in previous_grades
        }

    human_template = []

    for item in results[:8]:
        human_template.append({
            "question_number": item["question_number"],
            "question": item["question"],
            "answer": item["answer"],
            "human_accuracy_score": existing_grades.get(
                item["question_number"]
            )
        })



    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    output = {
        "evaluation_method": (
            "Deterministic lexical-overlap and rule-based judge stub"
        ),
        "threshold": DEFAULT_THRESHOLD,
        "total_questions": len(results),
        "mean_judge_scores": mean_scores,
        "retrieval_hit_at_3_rate": round(
            mean(item["retrieval_hit_at_3"] for item in results), 4
        ),
        "threshold_refusal_count": sum(
            item["threshold_refused"] for item in results
        ),
        "component_failure_table": failure_table,
        "question_results": results
    }

    with open(RESULT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    with open(HUMAN_PATH, "w", encoding="utf-8") as file:
        json.dump(human_template, file, indent=4)


    # --------------------------------------------------
    # DISPLAY SUMMARY
    # --------------------------------------------------

    print("\n==========================================")
    print("TASK 6 EVALUATION SUMMARY")
    print("==========================================")

    print("Total questions:", len(results))

    print("\nMean Judge Scores:")

    for dimension, score in mean_scores.items():
        print(f"{dimension.capitalize()}: {score}/5")

    print(
        "\nRetrieval Hit@3:",
        f"{output['retrieval_hit_at_3_rate'] * 100:.2f}%"
    )

    print(
        "Threshold refusals:",
        output["threshold_refusal_count"]
    )

    print("\nSaved results:", RESULT_PATH)
    print("Saved human grading template:", HUMAN_PATH)

    print("\nTask 6 evaluation completed.")


if __name__ == "__main__":
    main()