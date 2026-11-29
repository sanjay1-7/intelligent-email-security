
import re
import html


def clean_email_text(text):
    """
    Cleans email text consistently for model training
    and new email predictions.
    """

    if text is None:
        return ""

    text = str(text)

    # Decode HTML entities
    text = html.unescape(text)

    # Remove script and style sections
    text = re.sub(
        r"<(script|style)[^>]*>.*?</\1>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove common email metadata headers
    header_patterns = [
        r"(?im)^\s*(from|to|cc|bcc|date|message-id|"
        r"received|return-path|reply-to|mime-version|"
        r"content-type|content-transfer-encoding|"
        r"in-reply-to|references|x-[\w-]+)\s*:.*$"
    ]

    for pattern in header_patterns:
        text = re.sub(pattern, " ", text)

    # Remove long runs of decorative characters
    text = re.sub(r"[=]{5,}", " ", text)
    text = re.sub(r"[-]{8,}", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def prepare_email(subject, body):
    """
    Prepares user-entered subject and body
    in the same format used during training.
    """

    combined_text = f"{subject} {body}"

    return clean_email_text(combined_text)
