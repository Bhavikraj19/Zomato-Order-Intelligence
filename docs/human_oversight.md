
# Human Oversight and Cancellation Risk Bands

## 1. Purpose

The cancellation-risk model supports operational decision-making by identifying orders that may require additional attention.

Risk predictions must not trigger automatic punitive actions against customers.

## 2. Risk Band Definitions

| Risk Band | Probability | Recommended Action |
|---|---|---|
| Low | Below 0.12 | Routine monitoring |
| Medium | 0.12 to below 0.30 | Monitor order status and consider a support check |
| High | 0.30 and above | Prioritized human review and proactive customer assistance |

The existing cancellation threshold of 0.12 is preserved.

## 3. Evaluation Results

Evaluation was performed on the held-out test dataset containing 2,392 orders.

| Risk Band | Orders | Orders per 1,000 | Actual Cancellations | Cancellation Rate |
|---|---:|---:|---:|---:|
| Low | 2,061 | 861.62 | 75 | 3.64% |
| Medium | 260 | 108.70 | 48 | 18.46% |
| High | 71 | 29.68 | 34 | 47.89% |

## 4. Cost Implications

The cancellation model uses the following cost assumptions:

- False negative cost: ₹120.
- False positive cost: ₹15.

Test results:

| Metric | Result |
|---|---:|
| Actual cancellations | 157 |
| Flagged orders | 331 |
| False negatives | 75 |
| False positives | 249 |
| Total estimated cost | ₹12,735 |
| Estimated cost per 1,000 orders | ₹5,324 |

The estimated cost is calculated using:

Total Cost = (False Negatives × ₹120) + (False Positives × ₹15)

Cost per 1,000 orders = Total Cost / Test Orders × 1,000

## 5. Human Oversight Actions

### Low Risk
- Continue normal order monitoring.
- No additional intervention is normally required.
- Escalate if independent operational signals indicate a problem.

### Medium Risk
- Monitor order progress.
- Consider a support check when appropriate.
- Review unusual delays or preparation issues.

### High Risk
- Prioritize human review.
- Consider proactive customer assistance.
- Review restaurant and delivery conditions.
- Allow support staff to make the final intervention decision.

## 6. Responsible AI Safeguards

- Risk scores are decision-support signals, not certainty.
- Customers must not be penalized solely because of predicted risk.
- Human review is required before significant intervention.
- Monitor risk-band distribution and performance over time.
- Reassess the policy when model performance or operating conditions change.

## 7. Evaluation Limitations

- Evaluation uses synthetic project data.
- Risk bands are operational categories, not guaranteed cancellation outcomes.
- The high-risk threshold of 0.30 is a proposed operational boundary, not a separately optimized threshold.
- Cost estimates depend on the assumed false-positive and false-negative costs.
- Real-world deployment requires validation using representative production data.

## 8. Reproducibility

Run the following command to regenerate the report:

`python -m mlops.human_oversight`

Generated report:

`reports/human_oversight.json`
