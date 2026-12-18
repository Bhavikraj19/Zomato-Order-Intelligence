
# Risk Register — Zomato Order Intelligence Platform

## 1. Purpose

This risk register identifies technical, operational, privacy, fairness, and safety risks associated with the platform.

Likelihood and impact are qualitative assessments for this synthetic-data project.

## 2. Risk Assessment

| ID | Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|---|
| R01 | ETA prediction errors | Medium | High | Monitor MAE and RMSE; retrain when necessary | ML Team |
| R02 | Cancellation false negatives | Medium | High | Monitor recall and review missed cancellations | ML Team |
| R03 | Cancellation false positives | High | Medium | Use human review before intervention | Operations |
| R04 | Data drift | Medium | High | Run periodic PSI and KS drift checks | MLOps Team |
| R05 | City-wise performance disparities | Medium | High | Evaluate selection rates, TPR and FPR by city | Responsible AI Team |
| R06 | Customer information exposure | Medium | High | Minimize personal data access and avoid logging sensitive values | Security Team |
| R07 | Prompt injection | Medium | High | Apply input guardrails and output sanitization | AI Safety Team |
| R08 | Unsupported support answers | Medium | Medium | Use retrieval grounding and confidence thresholds | AI Team |
| R09 | Missing or invalid input data | High | Medium | Validate API inputs and monitor data quality | Backend Team |
| R10 | Synthetic-to-real data mismatch | High | High | Validate using representative production data before deployment | Project Team |

## 3. Risk Severity

- High: Requires active monitoring and a documented mitigation plan.
- Medium: Requires regular review and appropriate controls.
- Low: Can be monitored through routine project checks.

## 4. Key Mitigation Controls

### Model Performance
- Track ETA MAE and RMSE.
- Track cancellation precision, recall and PR-AUC.
- Avoid changing the cancellation threshold using test-set results.

### Data Quality and Drift
- Validate required input columns.
- Monitor missing values and unexpected categories.
- Run scheduled drift checks.

### Privacy
- Audit dataset fields.
- Avoid printing customer records in audit output.
- Restrict access to sensitive information.

### Fairness
- Compare model selection rates across cities.
- Monitor TPR and FPR differences.
- Investigate substantial disparities before operational use.

### Support Assistant Safety
- Apply input validation and guardrails.
- Sanitize outputs.
- Refuse unsupported or out-of-scope requests when appropriate.

### Human Oversight
- Keep humans involved in high-impact operational decisions.
- Do not automatically penalize customers based on predicted cancellation risk.
- Provide a review path for unusual predictions.

## 5. Review Schedule

| Activity | Suggested Frequency |
|---|---|
| Model performance review | Monthly |
| Data drift monitoring | Weekly |
| Fairness evaluation | Monthly |
| Privacy audit | Before releases and major data changes |
| Guardrail testing | Every significant assistant update |
| Risk register review | Monthly |

## 6. Deployment Readiness

This project uses synthetic data and is intended for educational demonstration.

Before real-world deployment:
- Validate models using representative production data.
- Complete a formal privacy and security review.
- Investigate fairness disparities.
- Establish monitoring and incident-response procedures.
- Obtain appropriate human and organizational approval.

## 7. Ownership Disclaimer

The roles listed above are proposed responsibility areas for the project. They do not represent assigned production personnel.
