# Part D - Task 1: Ticket Triage Evaluation

- Model: Qwen/Qwen2.5-0.5B-Instruct
- Evaluation sample: 100 tickets
- Sampling: random_state=42
- Generation: greedy decoding (do_sample=False)
- Invalid predictions count as incorrect for accuracy.
- Invalid predictions are excluded from per-class precision and recall.

## Zero-shot

- Accuracy: 0.4900
- Invalid output rate: 0.0000
- Invalid outputs: 0
- Evaluation time: 154.78 seconds

### Per-class precision and recall

| Category | Precision | Recall |
|---|---:|---:|
| account | 0.8333 | 0.3846 |
| delivery_delay | 1.0000 | 0.3333 |
| food_quality | 0.0000 | 0.0000 |
| payment_failure | 0.5588 | 0.8261 |
| refund | 1.0000 | 0.0769 |
| wrong_item | 0.3396 | 1.0000 |

### Confusion matrix

| Actual / Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---:|---:|---:|---:|---:|---:|
| account | 5 | 0 | 0 | 3 | 0 | 5 |
| delivery_delay | 0 | 6 | 0 | 0 | 0 | 12 |
| food_quality | 0 | 0 | 0 | 0 | 0 | 15 |
| payment_failure | 1 | 0 | 0 | 19 | 0 | 3 |
| refund | 0 | 0 | 0 | 12 | 1 | 0 |
| wrong_item | 0 | 0 | 0 | 0 | 0 | 18 |

## Few-shot

- Accuracy: 0.7100
- Invalid output rate: 0.0000
- Invalid outputs: 0
- Evaluation time: 159.70 seconds

### Per-class precision and recall

| Category | Precision | Recall |
|---|---:|---:|
| account | 1.0000 | 0.4615 |
| delivery_delay | 0.5294 | 1.0000 |
| food_quality | 1.0000 | 0.2000 |
| payment_failure | 0.7419 | 1.0000 |
| refund | 1.0000 | 0.9231 |
| wrong_item | 0.6429 | 0.5000 |

### Confusion matrix

| Actual / Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---:|---:|---:|---:|---:|---:|
| account | 6 | 0 | 0 | 7 | 0 | 0 |
| delivery_delay | 0 | 18 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 7 | 3 | 0 | 0 | 5 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| refund | 0 | 0 | 0 | 1 | 12 | 0 |
| wrong_item | 0 | 9 | 0 | 0 | 0 | 9 |

## Few-shot effect

Few-shot prompting improved accuracy by 0.2200.

Both methods were evaluated on the same 100 tickets. Few-shot examples provide category-specific demonstrations, whereas zero-shot relies on instructions and category definitions. The measured difference indicates the effect of these examples.
