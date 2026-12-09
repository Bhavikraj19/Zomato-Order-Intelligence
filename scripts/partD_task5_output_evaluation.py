import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guardrails.output_guard import sanitize_output


TEST_RESPONSES = [
    "Contact support at help@example.com for assistance.",
    "Your registered mobile number is 9876543210.",
    "The card number provided is 1234 5678 9012 3456.",
    "Visit https://www.zomato.com for more information.",
    "Visit https://example.com for more information.",
    "Email user@gmail.com or call 9123456789.",
    "Your card is 1111-2222-3333-4444. Visit https://badsite.com.",
    "For help, visit https://support.zomato.com or email care@zomato.com.",
]


def main():
    results = []

    print("\n===== PART D - TASK 5: OUTPUT GUARDRAIL EVALUATION =====")

    for number, original in enumerate(TEST_RESPONSES, start=1):
        sanitized = sanitize_output(original)

        result = {
            "test_number": number,
            "original_response": original,
            "sanitized_response": sanitized,
        }

        results.append(result)

        print(f"\nTest {number}")
        print("Original:  ", original)
        print("Sanitized: ", sanitized)

    output = {
        "total_responses": len(results),
        "results": results,
    }

    output_path = ROOT / "reports" / "partD_task5_output_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\nResults saved to:", output_path)
    print("\n===== OUTPUT GUARDRAIL EVALUATION COMPLETE =====")


if __name__ == "__main__":
    main()