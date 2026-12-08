import re
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from app.triage import classify_ticket, ALLOWED_LABELS

LABELS = sorted(ALLOWED_LABELS)

df = pd.read_csv(ROOT / "data" / "tickets.csv")

zero_prompt = (ROOT / "prompts" / "triage_zero_shot.txt").read_text(
    encoding="utf-8"
)

few_prompt = (ROOT / "prompts" / "triage_few_shot.txt").read_text(
    encoding="utf-8"
)

REPORT_FILE = ROOT / "reports" / "partD_task1_results.md"


def extract_examples(prompt):
    return re.findall(
        r"Ticket:\s*(.*?)\s*\nOutput:",
        prompt,
        flags=re.IGNORECASE
    )


def evaluate_prompt(name, prompt, evaluation):
    actual = evaluation["category"].tolist()
    predicted = []
    invalid = 0

    print(f"\nStarting {name} evaluation...")
    start = time.time()

    for i, ticket in enumerate(evaluation["text"], start=1):
        prediction = classify_ticket(ticket, prompt)

        if prediction not in LABELS:
            invalid += 1
            predicted.append(None)
        else:
            predicted.append(prediction)

        print(f"{name}: {i}/100 | Prediction: {prediction}")

    elapsed = time.time() - start

    accuracy = sum(
        p == a for p, a in zip(predicted, actual)
    ) / len(actual)

    valid_positions = [
        i for i, p in enumerate(predicted) if p is not None
    ]

    valid_actual = [actual[i] for i in valid_positions]
    valid_predicted = [predicted[i] for i in valid_positions]

    precision, recall, _, _ = precision_recall_fscore_support(
        valid_actual,
        valid_predicted,
        labels=LABELS,
        zero_division=0
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=LABELS
    )

    print(f"\n{name} accuracy: {accuracy:.4f}")
    print(f"{name} invalid rate: {invalid / len(actual):.4f}")
    print(f"Time taken: {elapsed:.2f} seconds")

    return {
        "name": name,
        "accuracy": accuracy,
        "invalid": invalid,
        "precision": precision,
        "recall": recall,
        "matrix": matrix,
        "elapsed": elapsed
    }


def main():
    evaluation = df.sample(
        n=100,
        random_state=42
    ).reset_index(drop=True)

    evaluation_texts = set(evaluation["text"])

    # Validate the six few-shot examples.
    examples = extract_examples(few_prompt)

    assert len(examples) == 6, (
        f"Expected 6 examples, found {len(examples)}"
    )

    assert not (set(examples) & evaluation_texts), (
        "Few-shot examples overlap with evaluation tickets!"
    )

    unused = df[~df["text"].isin(evaluation_texts)]
    unused_counts = (
        unused.drop_duplicates(subset=["text"])
        .groupby("category")["text"]
        .nunique()
    )

    for label in LABELS:
        assert unused_counts.get(label, 0) >= 11, (
            f"Not enough unused examples for {label}"
        )

    print("Few-shot example validation passed.")

    zero = evaluate_prompt(
        "Zero-shot",
        zero_prompt,
        evaluation
    )

    few = evaluate_prompt(
        "Few-shot",
        few_prompt,
        evaluation
    )

    lines = [
        "# Part D - Task 1: Ticket Triage Evaluation",
        "",
        "- Model: Qwen/Qwen2.5-0.5B-Instruct",
        "- Evaluation sample: 100 tickets",
        "- Sampling: random_state=42",
        "- Generation: greedy decoding (do_sample=False)",
        "- Invalid predictions count as incorrect for accuracy.",
        "- Invalid predictions are excluded from per-class precision and recall.",
        ""
    ]

    for result in [zero, few]:
        lines.extend([
            f"## {result['name']}",
            "",
            f"- Accuracy: {result['accuracy']:.4f}",
            f"- Invalid output rate: {result['invalid'] / 100:.4f}",
            f"- Invalid outputs: {result['invalid']}",
            f"- Evaluation time: {result['elapsed']:.2f} seconds",
            "",
            "### Per-class precision and recall",
            "",
            "| Category | Precision | Recall |",
            "|---|---:|---:|"
        ])

        for i, label in enumerate(LABELS):
            lines.append(
                f"| {label} | {result['precision'][i]:.4f} "
                f"| {result['recall'][i]:.4f} |"
            )

        lines.extend([
            "",
            "### Confusion matrix",
            "",
            "| Actual / Predicted | "
            + " | ".join(LABELS) + " |",
            "|---|" + "---:|" * len(LABELS)
        ])

        for i, label in enumerate(LABELS):
            row = result["matrix"][i]
            lines.append(
                f"| {label} | "
                + " | ".join(str(int(v)) for v in row)
                + " |"
            )

        lines.append("")

    difference = few["accuracy"] - zero["accuracy"]

    if difference > 0:
        effect = (
            f"Few-shot prompting improved accuracy by {difference:.4f}."
        )
    elif difference < 0:
        effect = (
            f"Few-shot prompting reduced accuracy by {abs(difference):.4f}."
        )
    else:
        effect = "Both prompting methods achieved equal accuracy."

    lines.extend([
        "## Few-shot effect",
        "",
        effect,
        "",
        "Both methods were evaluated on the same 100 tickets. "
        "Few-shot examples provide category-specific demonstrations, "
        "whereas zero-shot relies on instructions and category definitions. "
        "The measured difference indicates the effect of these examples.",
        ""
    ])

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

    print("\nEvaluation completed!")
    print(f"Report saved to: {REPORT_FILE}")
    print(f"Zero-shot accuracy: {zero['accuracy']:.4f}")
    print(f"Few-shot accuracy: {few['accuracy']:.4f}")


if __name__ == "__main__":
    main()
