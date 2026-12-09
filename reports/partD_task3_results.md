# Part D - Task 3: Retrieval Strategy Evaluation

## 1. Objective

The objective was to compare four retrieval strategies using 16 golden evaluation questions and their expected document IDs.

The four strategies evaluated were:

1. Dense retrieval using sentence embeddings and cosine similarity.
2. BM25 keyword-based retrieval.
3. Hybrid retrieval using Reciprocal Rank Fusion (RRF).
4. Cross-encoder reranking of the Hybrid RRF top-10 results.

## 2. Evaluation Dataset

- Total golden questions: 16
- Help-centre documents: 18
- Expected document IDs: `expected_doc_id` from `data/golden_set.json`
- Maximum retrieval depth: 10 documents
- BM25 tokenization: `re.findall(r"[a-z0-9]+", text.lower())`
- RRF constant: k = 60
- Hybrid retrieval: Dense top 10 + BM25 top 10
- Cross-encoder: Reranks Hybrid RRF top 10

## 3. Evaluation Metrics

**Hit@3:** Fraction of questions for which the expected document appears in the top three retrieved results.

**Mean Reciprocal Rank (MRR):** Average reciprocal rank of the expected document. A missing document contributes zero.

## 4. Overall Results

| Retrieval Method | Hit@3 | MRR |
|---|---:|---:|
| Dense | 81.25% | 0.8104 |
| BM25 | 75.00% | 0.6224 |
| Hybrid RRF | 87.50% | 0.7763 |
| Cross-encoder | 87.50% | 0.8631 |

The Hybrid RRF and Cross-encoder methods achieved the highest Hit@3 of 87.50%. The Cross-encoder achieved the highest MRR of 0.8631, indicating better ranking of relevant documents overall.

## 5. Expected Document Rank Table

| No. | Expected Document | Dense | BM25 | Hybrid RRF | Cross-encoder |
|---:|---|---:|---:|---:|---:|
| 1 | ZPOL-RF-01 | 2 | 8 | 3 | 7 |
| 2 | ZPOL-RF-02 | 1 | 3 | 1 | 1 |
| 3 | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | ZPOL-DL-02 | 5 | Miss | 9 | 6 |
| 6 | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | ZPOL-AC-01 | 1 | Miss | 1 | 1 |
| 9 | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | ZPOL-QL-01 | 1 | Miss | 7 | 1 |
| 11 | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

A rank of Miss means the expected document was not found in the top 10 results.

## 6. Failure Analysis

### Failure 1: Missing-item compensation vocabulary mismatch

Question: "I never received the paneer roll I paid for, can I get compensated?"

Expected document: `ZPOL-RF-01`

- Dense retrieval ranked it 2nd.
- BM25 ranked it 8th.
- Hybrid RRF ranked it 3rd.
- Cross-encoder ranked it 7th.

The question uses words such as "paneer roll" and "compensated", while the policy discusses "wrong or missing items" and refunds. This creates a vocabulary mismatch. Dense retrieval and Hybrid RRF handle this example better than BM25 and cross-encoder.

### Failure 2: Delivery partner not answering calls

Question: "The delivery partner is not picking up calls."

Expected document: `ZPOL-DL-02`

- Dense retrieval ranked it 5th.
- BM25 did not retrieve it in the top 10.
- Hybrid RRF ranked it 9th.
- Cross-encoder ranked it 6th.

None of the four methods placed the expected document in the top three. The wording of the question may differ from the wording of the policy, making the relevant document difficult to identify. This is a remaining retrieval limitation.

## 7. Conclusion

All four retrieval strategies were successfully implemented and evaluated.

- Dense retrieval achieved 81.25% Hit@3.
- BM25 achieved 75.00% Hit@3.
- Hybrid RRF achieved 87.50% Hit@3.
- Cross-encoder achieved 87.50% Hit@3 and the highest MRR of 0.8631.

The Cross-encoder provides the strongest overall ranking performance, while Hybrid RRF also performs well at retrieving relevant documents within the top three.

The evaluation also identified vocabulary mismatch as an important limitation, especially for delivery-partner and compensation-related questions.