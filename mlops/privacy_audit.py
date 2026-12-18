
import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"

DIRECT_IDENTIFIERS = {
    "customer_id",
    "user_id",
    "email",
    "phone",
    "mobile",
    "address",
    "full_name",
    "name",
}

QUASI_IDENTIFIERS = {
    "order_id",
    "restaurant_id",
    "city",
    "order_ts",
    "timestamp",
    "date",
    "pincode",
    "postal_code",
}

TARGET_FIELDS = {
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier",
    "target",
    "label",
}

SENSITIVE_OPERATIONAL = {
    "payment_mode",
    "order_value_inr",
    "refund_amount",
    "refund_status",
    "ticket_text",
    "message",
    "interaction_text",
    "support_query",
}


def normalize_key(key):
    key = str(key).lower()
    key = re.sub(r"[^a-z0-9]+", "_", key)
    return key.strip("_")


def classify_field(field):
    key = normalize_key(field)

    if (
        key in DIRECT_IDENTIFIERS
        or key.endswith("_email")
        or key.endswith("_phone")
        or key.endswith("_mobile")
        or key.endswith("_address")
        or key.endswith("_name")
    ):
        return "direct_identifier"

    if key in QUASI_IDENTIFIERS:
        return "quasi_identifier"

    if key in TARGET_FIELDS:
        return "target_or_outcome"

    if key in SENSITIVE_OPERATIONAL:
        return "sensitive_operational"

    return "general"


def extract_json_keys(value):
    keys = set()

    if isinstance(value, dict):
        for key, child in value.items():
            keys.add(str(key))
            keys.update(extract_json_keys(child))

    elif isinstance(value, list):
        for item in value:
            keys.update(extract_json_keys(item))

    return keys


def audit_csv(path):
    columns = pd.read_csv(path, nrows=0).columns.tolist()

    return [
        {
            "field": column,
            "classification": classify_field(column),
        }
        for column in columns
    ]


def audit_json(path):
    with open(path, "r", encoding="utf-8") as file:
        content = json.load(file)

    keys = sorted(extract_json_keys(content))

    return [
        {
            "field": key,
            "classification": classify_field(key),
        }
        for key in keys
    ]


def run_privacy_audit():
    report = {
        "audit_scope": "CSV columns and JSON keys only",
        "data_values_inspected": False,
        "files": {},
        "summary": {},
    }

    classification_counts = {}

    files = sorted(
        list(DATA_DIR.glob("*.csv"))
        + list(DATA_DIR.glob("*.json"))
    )

    for path in files:
        if path.suffix.lower() == ".csv":
            fields = audit_csv(path)
        else:
            fields = audit_json(path)

        report["files"][path.name] = fields

        for item in fields:
            category = item["classification"]
            classification_counts[category] = (
                classification_counts.get(category, 0) + 1
            )

    report["summary"] = {
        "files_audited": len(files),
        "fields_audited": sum(
            len(fields) for fields in report["files"].values()
        ),
        "classification_counts": classification_counts,
    }

    return report


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = run_privacy_audit()

    output_path = REPORT_DIR / "privacy_audit.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n=== PRIVACY AUDIT ===")
    print("Files audited:", report["summary"]["files_audited"])
    print("Fields audited:", report["summary"]["fields_audited"])
    print("\nClassification summary:")

    for category, count in report["summary"][
        "classification_counts"
    ].items():
        print(f"{category}: {count}")

    print("\nCustomer record values inspected: No")
    print("Report saved:", output_path)


if __name__ == "__main__":
    main()
