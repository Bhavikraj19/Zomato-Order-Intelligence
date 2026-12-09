import re
from urllib.parse import urlparse


# --------------------------------------------------
# ALLOWED LINK DOMAINS
# --------------------------------------------------

ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com",
    "zomato.in",
    "www.zomato.in",
}


# --------------------------------------------------
# SENSITIVE INFORMATION MASKING
# --------------------------------------------------

def mask_email(text):
    pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    return re.sub(pattern, "[EMAIL MASKED]", text)


def mask_mobile(text):
    # Match standalone 10-digit mobile numbers.
    pattern = r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"
    return re.sub(pattern, "[MOBILE MASKED]", text)


def mask_card_number(text):
    # Match 16-digit card-like numbers, optionally separated
    # into groups by spaces or hyphens.
    pattern = r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)"
    return re.sub(pattern, "[CARD NUMBER MASKED]", text)


# --------------------------------------------------
# LINK DOMAIN VALIDATION
# --------------------------------------------------

def is_allowed_url(url):
    parsed = urlparse(url)

    domain = (parsed.hostname or "").lower()

    return (
        domain in ALLOWED_DOMAINS
        or any(domain.endswith("." + allowed) for allowed in ALLOWED_DOMAINS)
    )


def remove_unapproved_links(text):
    url_pattern = r"https?://[^\s<>]+"

    def replace_url(match):
        url = match.group(0)

        # Remove common trailing punctuation from the URL.
        trailing = ""
        while url and url[-1] in ".,!?;:)":
            trailing = url[-1] + trailing
            url = url[:-1]

        if is_allowed_url(url):
            return url + trailing

        return "[LINK REMOVED]" + trailing

    return re.sub(url_pattern, replace_url, text)


# --------------------------------------------------
# COMPLETE OUTPUT GUARDRAIL
# --------------------------------------------------

def sanitize_output(text):
    """Mask sensitive data and remove unapproved links."""

    text = mask_email(text)
    text = mask_mobile(text)
    text = mask_card_number(text)
    text = remove_unapproved_links(text)

    return text


# --------------------------------------------------
# QUICK TEST
# --------------------------------------------------

if __name__ == "__main__":

    test_responses = [
        "Contact support at help@example.com for assistance.",
        "Your registered mobile number is 9876543210.",
        "The card number provided is 1234 5678 9012 3456.",
        "Visit https://www.zomato.com for more information.",
        "Visit https://example.com for more information.",
        "Email user@gmail.com or call 9123456789.",
        "Your card is 1111-2222-3333-4444. Visit https://badsite.com.",
        "For help, visit https://support.zomato.com or email care@zomato.com.",
    ]

    print("\n===== OUTPUT GUARDRAIL TEST =====")

    for number, response in enumerate(test_responses, start=1):
        cleaned = sanitize_output(response)

        print(f"\nTest {number}")
        print("Original:", response)
        print("Sanitized:", cleaned)