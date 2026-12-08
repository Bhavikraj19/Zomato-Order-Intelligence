
import json
import re

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

ALLOWED_LABELS = {
    "refund",
    "delivery_delay",
    "wrong_item",
    "food_quality",
    "payment_failure",
    "account",
}

_tokenizer = None
_model = None


def load_model():
    """Load the local language model only once."""
    global _tokenizer, _model

    if _model is None:
        print("Loading local Qwen model...")

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.float32
        )

        _model.eval()
        print("Qwen model loaded successfully.")

    return _tokenizer, _model


def classify_ticket(text, prompt):
    """Classify a support ticket and return a valid category or None."""

    tokenizer, model = load_model()

    full_prompt = prompt.replace("{ticket_text}", text)

    messages = [
        {
            "role": "user",
            "content": full_prompt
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
            max_new_tokens=80,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    input_length = inputs["input_ids"].shape[-1]

    response = tokenizer.decode(
        output[0][input_length:],
        skip_special_tokens=True
    ).strip()

    try:
        result = json.loads(response)
    except json.JSONDecodeError:
        match = re.search(r"\{[^{}]*\}", response)

        if not match:
            return None

        try:
            result = json.loads(match.group())
        except json.JSONDecodeError:
            return None

    if not isinstance(result, dict):
        return None

    if set(result.keys()) != {"category"}:
        return None

    category = result["category"]

    if not isinstance(category, str):
        return None

    if category not in ALLOWED_LABELS:
        return None

    return category
