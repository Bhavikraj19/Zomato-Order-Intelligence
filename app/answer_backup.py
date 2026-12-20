
import sys
from pathlib import Path

# Add project root to Python import path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from app.retrieval import (
    dense_retrieve,
    cross_encoder_retrieve,
    DOC_LOOKUP
)


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

DEFAULT_THRESHOLD = 0.25

REFUSAL_MESSAGE = (
    "I don't have information about that. Please contact support."
)


# --------------------------------------------------
# LOAD PROMPT
# --------------------------------------------------

with open(PROMPT_PATH, "r", encoding="utf-8") as file:
    RAG_PROMPT = file.read()


# --------------------------------------------------
# LOAD LOCAL LANGUAGE MODEL
# --------------------------------------------------

_tokenizer = None
_model = None


def load_answer_model():
    """Load Qwen model only once."""

    global _tokenizer, _model

    if _model is None:

        print("Loading local Qwen answer model...")

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.float32
        )

        _model.eval()

        print("Qwen answer model loaded.")

    return _tokenizer, _model


# --------------------------------------------------
# GENERATE GROUNDED ANSWER
# --------------------------------------------------

def generate_grounded_answer(question, context):
    """Generate an answer using only the retrieved context."""

    tokenizer, model = load_answer_model()

    prompt = RAG_PROMPT.replace(
        "{context}",
        context
    ).replace(
        "{question}",
        question
    )

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    input_length = inputs["input_ids"].shape[-1]

    generated_answer = tokenizer.decode(
        output[0][input_length:],
        skip_special_tokens=True
    ).strip()

    return generated_answer


# --------------------------------------------------
# MAIN ANSWER FUNCTION
# --------------------------------------------------

def answer(question, threshold=DEFAULT_THRESHOLD):
    """
    Apply dense cosine similarity as the OOS threshold guardrail.
    Use the cross-encoder to select the final answer context.
    """

    # Step 1: Check dense cosine similarity.
    dense_results = dense_retrieve(
        question,
        top_k=1
    )

    if not dense_results:
        return {
            "answer": REFUSAL_MESSAGE,
            "refused": True,
            "similarity": None,
            "document_id": None
        }

    similarity = dense_results[0]["score"]

    # Step 2: Refuse questions below the threshold.
    if similarity < threshold:
        return {
            "answer": REFUSAL_MESSAGE,
            "refused": True,
            "similarity": similarity,
            "document_id": dense_results[0]["doc_id"]
        }

    # Step 3: Use the best Task 3 retriever for final context selection.
    reranked_results = cross_encoder_retrieve(
        question,
        top_k=1
    )

    if not reranked_results:
        return {
            "answer": REFUSAL_MESSAGE,
            "refused": True,
            "similarity": similarity,
            "document_id": None
        }

    best_result = reranked_results[0]
    document_id = best_result["doc_id"]

    # Step 4: Generate an answer from the selected document only.
    context = DOC_LOOKUP[document_id]

    generated_answer = generate_grounded_answer(
        question,
        context
    )

    return {
        "answer": generated_answer,
        "refused": False,
        "similarity": similarity,
        "document_id": document_id
    }


# --------------------------------------------------
# QUICK TEST
# --------------------------------------------------

if __name__ == "__main__":

    test_question = (
        "How long until my cancelled order's money comes back?"
    )

    print("\n===== GROUNDED ANSWER TEST =====")

    result = answer(
        test_question,
        threshold=DEFAULT_THRESHOLD
    )

    print("Question:", test_question)
    print("Retrieved document:", result["document_id"])

    if result["similarity"] is not None:
        print("Dense cosine similarity:", round(result["similarity"], 4))

    print("Refused:", result["refused"])
    print("Answer:", result["answer"])
