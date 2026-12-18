
import json

from mlops.privacy_audit import (
    classify_field,
    run_privacy_audit,
)


def test_customer_id_is_direct_identifier():
    assert classify_field("customer_id") == "direct_identifier"


def test_email_is_direct_identifier():
    assert classify_field("email") == "direct_identifier"


def test_city_is_quasi_identifier():
    assert classify_field("city") == "quasi_identifier"


def test_cancelled_is_target():
    assert classify_field("cancelled") == "target_or_outcome"


def test_payment_mode_is_sensitive_operational():
    assert classify_field("payment_mode") == "sensitive_operational"


def test_unknown_field_is_general():
    assert classify_field("unknown_column") == "general"


def test_privacy_audit_covers_data_files():
    report = run_privacy_audit()

    assert report["summary"]["files_audited"] > 0
    assert report["summary"]["fields_audited"] > 0
    assert report["data_values_inspected"] is False


def test_audit_report_contains_classifications():
    report = run_privacy_audit()

    assert "classification_counts" in report["summary"]
    assert "direct_identifier" in report["summary"]["classification_counts"]
    assert "general" in report["summary"]["classification_counts"]
