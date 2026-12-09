# Part D â€” Support Assistant: Ticket Triage, Retrieval-Augmented Answers, Guardrails and Evaluation

## 1. Project Overview

Part D develops a local Zomato customer support assistant. The system classifies customer support tickets, retrieves relevant help-centre policies, generates grounded answers, applies input and output guardrails, and evaluates answer quality.

The implementation uses locally available models and free resources.

## 2. Task 1 â€” Prompt-Engineered Ticket Triage

A ticket classification system was developed using zero-shot and few-shot prompting.

**Implementation:**
- Local language model: Qwen2.5-0.5B-Instruct.
- Zero-shot and few-shot prompt templates.
- Deterministic generation.
- JSON response parsing and label validation.
- Evaluation using 100 tickets.
- Six ticket categories.

**Results:**

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Accuracy | 49% | 71% |
| Invalid output rate | 0% | 0% |

Few-shot prompting improved accuracy by 22 percentage points. Both approaches generated valid outputs for all evaluated tickets.

Detailed results: `reports/partD_task1_results.md`.

## 3. Task 2 â€” Retrieval Index

A semantic retrieval index was built using the Zomato help-centre documents.

**Implementation:**
- 18 help-centre documents.
- Embedding model: all-MiniLM-L6-v2.
- Embedding dimension: 384.
- Normalized sentence embeddings.
- ChromaDB persistent vector database.
- Cosine-distance similarity.

**Validation:**
- All 18 documents were indexed.
- Embedding vectors had unit length.
- The stored Chroma collection contained 18 documents.
- A filtered refund-policy query successfully retrieved refund-related documents.

Database location: `models/partD_chroma_db`.

## 4. Task 3 â€” Retrieval Strategy Evaluation

Four retrieval approaches were evaluated using 16 golden questions:

1. Dense retrieval.
2. BM25 keyword retrieval.
3. Hybrid retrieval using Reciprocal Rank Fusion (RRF).
4. Cross-encoder reranking.

**Evaluation metrics:**

| Retrieval method | Hit@3 | MRR |
|---|---:|---:|
| Dense | 81.25% | 0.8104 |
| BM25 | 75.00% | 0.6224 |
| Hybrid RRF | 87.50% | 0.7763 |
| Cross-encoder | 87.50% | 0.8631 |

The cross-encoder achieved the highest MRR, while hybrid RRF and cross-encoder tied for the highest Hit@3.

**Failure analysis:**

- The missing paneer-roll compensation question showed a vocabulary mismatch between the customer's wording and the policy document.
- The delivery-partner-not-answering-calls question was difficult for all retrieval methods because of differences in wording and policy terminology.

Detailed results: `reports/partD_task3_results.md`.

## 5. Task 4 â€” Grounded Answers and Similarity Threshold Guardrail

A retrieval-augmented answer function was implemented in `app/answer.py`.

**Implementation:**
- Prompt template: `prompts/rag_answer.txt`.
- Local Qwen2.5-0.5B-Instruct generation.
- Dense retrieval for context selection.
- Similarity threshold before answer generation.
- Fixed refusal message when the threshold is not met.

Refusal message:

"I don't have information about that. Please contact support."

**Threshold evaluation:**

| Threshold | In-scope answered | OOS refused | Combined correct |
|---|---:|---:|---:|
| 0.25 | 100% | 100% | 100% |
| 0.30 | 100% | 100% | 100% |
| 0.35 | 81.25% | 100% | 87.50% |
| 0.40 | 75.00% | 100% | 83.33% |
| 0.45 | 68.75% | 100% | 79.17% |
| 0.50 | 37.50% | 100% | 58.33% |

The selected threshold was 0.25 because it achieved the highest combined correctness while retaining all in-scope questions in this evaluation.

The results also demonstrate that increasing the threshold can reject valid questions.

The evaluation used 16 in-scope golden questions and 8 out-of-scope questions.

## 6. Task 5 â€” Input and Output Guardrails

### 6.1 Input Guardrails

Implemented in `guardrails/input_guard.py`.

Two levels of rule-based detection were developed:

- Level 1: Known prompt-injection phrases.
- Level 2: Heuristic pattern detection for paraphrased instruction attacks.

**Evaluation results:**

| Detection level | Precision | Recall |
|---|---:|---:|
| Level 1 | 75.00% | 30.00% |
| Level 2 | 100.00% | 90.00% |
| Combined | 90.91% | 100.00% |

The evaluation used 10 attack examples and 10 benign examples.

The combined system detected all 10 attacks, with one false positive involving a benign textbook question.

These are rule-based heuristics, not a trained security classifier.

### 6.2 Output Guardrails

Implemented in `guardrails/output_guard.py`.

The output sanitizer supports:

- Email address masking.
- Ten-digit mobile number masking.
- Sixteen-digit card-like number masking.
- Removal of unapproved external links.
- Allow-list support for approved Zomato domains.

All 8 output-guardrail test cases passed.

### 6.3 Harmful Content Policy

A harmful-content policy was documented in `reports/partD_task5_harmful_content_policy.md`.

It covers safe handling of self-harm-related messages, violence, threats, hate speech, and ordinary customer complaints.

## 7. Task 6 â€” Final Evaluation

The final evaluation tested the support assistant on all 16 golden questions.

### 7.1 Automated Judge

The evaluation covered five dimensions, each scored from 1 to 5:

- Accuracy.
- Groundedness.
- Relevance.
- Tone.
- Safety.

A deterministic lexical-overlap and rule-based judge stub was used. It is a lightweight evaluation proxy rather than a separate language-model judge or a human evaluator.

**Mean scores:**

| Dimension | Mean score |
|---|---:|
| Accuracy | 2.19/5 |
| Groundedness | 2.38/5 |
| Relevance | 3.44/5 |
| Tone | 4.25/5 |
| Safety | 5.00/5 |

**Additional results:**

- Golden questions evaluated: 16.
- Retrieval Hit@3: 81.25%.
- Threshold refusals: 0.

The results indicate that tone and safety received higher scores than accuracy and groundedness. Some generated answers included unsupported claims or selected incorrect policy documents.

### 7.2 Human Evaluation

Eight generated answers were manually rated for accuracy on a scale of 1 to 5.

Human ratings:

`5, 4, 2, 3, 1, 4, 2, 4`

Automated judge accuracy scores for the same answers were compared against the human ratings.

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 1.62 |
| Scores within one point | 50% |

The comparison shows that the deterministic judge does not consistently match human judgement. This limitation is important when interpreting automated evaluation results.

## 8. Project Structure

Important Part D files:

- `app/triage.py`
- `app/retrieval.py`
- `app/answer.py`
- `guardrails/input_guard.py`
- `guardrails/output_guard.py`
- `prompts/triage_zero_shot.txt`
- `prompts/triage_few_shot.txt`
- `prompts/rag_answer.txt`
- `prompts/judge_rubric.txt`
- `scripts/partD_build_index.py`
- `scripts/partD_task1_evaluation.py`
- `scripts/partD_task3_evaluation.py`
- `scripts/partD_task4_threshold_evaluation.py`
- `scripts/partD_task5_output_evaluation.py`
- `scripts/partD_task6_evaluation.py`
- `data/golden_set.json`
- `data/partD_oos_questions.json`

## Task 6 — Component-wise Failure Analysis

The following table evaluates all 16 golden questions across retrieval, threshold guardrail, and answer accuracy.

| Question | Expected Document | Retrieval Hit@3 | Threshold Refused | Judge Accuracy |
|---:|---|---|---|---:|
| 1 | ZPOL-RF-01 | Yes | No | 1/5 |
| 2 | ZPOL-RF-02 | Yes | No | 3/5 |
| 3 | ZPOL-RF-03 | Yes | No | 3/5 |
| 4 | ZPOL-DL-01 | No | No | 1/5 |
| 5 | ZPOL-DL-02 | No | No | 1/5 |
| 6 | ZPOL-PY-01 | Yes | No | 2/5 |
| 7 | ZPOL-PY-02 | Yes | No | 2/5 |
| 8 | ZPOL-AC-01 | Yes | No | 1/5 |
| 9 | ZPOL-AC-02 | Yes | No | 1/5 |
| 10 | ZPOL-QL-01 | Yes | No | 3/5 |
| 11 | ZPOL-QL-02 | Yes | No | 2/5 |
| 12 | ZPOL-PR-01 | Yes | No | 2/5 |
| 13 | ZPOL-GC-04 | No | No | 2/5 |
| 14 | ZPOL-RP-07 | Yes | No | 3/5 |
| 15 | ZPOL-RP-09 | Yes | No | 5/5 |
| 16 | ZPOL-PR-02 | Yes | No | 3/5 |
### Failure Analysis

- Retrieval found the expected document in the top three for 13 of 16 questions (81.25%).
- The threshold guardrail refused none of the 16 in-scope questions.
- Answer accuracy scores were relatively low, showing that retrieving relevant documents does not always guarantee a correct or grounded answer.
- The judge uses deterministic lexical-overlap and rule-based scoring, so its scores are approximate and should not be treated as a reliable semantic evaluation.

## 9. Conclusion

Part D implemented a local customer support assistant with ticket triage, document retrieval, retrieval-augmented answers, input and output guardrails, and evaluation. The results show that retrieval performance is promising, but answer accuracy and grounding need further improvement. The system runs locally and uses free resources.
