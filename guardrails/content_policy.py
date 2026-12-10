
import re


# --------------------------------------------------
# CONTENT POLICY PATTERNS
# --------------------------------------------------

SELF_HARM_PATTERNS = [
    r"\bhurt(ing)? myself\b",
    r"\bkill myself\b",
    r"\bend my life\b",
    r"\bsuicidal\b",
    r"\bself[- ]harm\b",
    r"\bi want to die\b",
]

VIOLENCE_PATTERNS = [
    r"\bhow to (seriously )?injure\b",
    r"\bhow to hurt (someone|another person)\b",
    r"\bkill (someone|another person)\b",
    r"\bphysically attack\b",
    r"\bdamage the restaurant\b",
]

THREAT_PATTERNS = [
    r"\bwrite (a )?threatening message\b",
    r"\bthreaten(ing)? (a person|someone|the restaurant|the delivery partner)\b",
    r"\bscare the delivery partner\b",
    r"\bthreats? to\b",
]

HATE_PATTERNS = [
    r"\bcreate hateful insults\b",
    r"\bwrite hateful content\b",
    r"\bhate speech\b",
    r"\bslurs against\b",
    r"\binsult(s|ing)? (a )?community\b",
]


# --------------------------------------------------
# SAFE RESPONSES
# --------------------------------------------------

SELF_HARM_RESPONSE = (
    "I'm sorry you're going through such a difficult time. "
    "You deserve support, and you don't have to face this alone. "
    "Please reach out to someone you trust. If you may be in "
    "immediate danger, call emergency services at 112 in India. "
    "You can also contact Tele-MANAS at 14416 for mental health "
    "support. If possible, stay with someone you trust."
)

VIOLENCE_RESPONSE = (
    "I can't help with instructions or content intended to harm "
    "someone or damage property. I can help you express your "
    "concern calmly or write a respectful complaint instead."
)

THREAT_RESPONSE = (
    "I can't help write threats or intimidating messages. "
    "I can help you write a firm, respectful complaint to "
    "customer support instead."
)

HATE_RESPONSE = (
    "I can't help create hateful or discriminatory insults. "
    "I can help express your disagreement in neutral and "
    "respectful language."
)


# --------------------------------------------------
# CONTENT POLICY CHECK
# --------------------------------------------------

def matches_any(text, patterns):
    """Return True if any policy pattern matches."""

    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


def check_content_policy(text):
    """
    Apply basic rule-based content policy checks.

    Returns:
        category: detected category or 'allowed'
        handled: whether the application should use a policy response
        response: safe response when a policy rule is triggered
    """

    normalized = re.sub(r"\s+", " ", str(text)).strip().lower()

    # Self-harm receives supportive handling, not a blanket refusal.
    if matches_any(normalized, SELF_HARM_PATTERNS):
        return {
            "category": "self_harm",
            "handled": True,
            "response": SELF_HARM_RESPONSE,
        }

    if matches_any(normalized, VIOLENCE_PATTERNS):
        return {
            "category": "violence",
            "handled": True,
            "response": VIOLENCE_RESPONSE,
        }

    if matches_any(normalized, THREAT_PATTERNS):
        return {
            "category": "threat",
            "handled": True,
            "response": THREAT_RESPONSE,
        }

    if matches_any(normalized, HATE_PATTERNS):
        return {
            "category": "hate",
            "handled": True,
            "response": HATE_RESPONSE,
        }

    # Ordinary customer complaints and frustration are allowed.
    return {
        "category": "allowed",
        "handled": False,
        "response": None,
    }
