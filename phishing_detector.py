import re
import ipaddress
import html
from urllib.parse import urlparse


# Common URL-shortening services. A match is made against the hostname,
# not against arbitrary text elsewhere in the URL.
SHORTENER_HOSTS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "is.gd",
    "cutt.ly",
    "rb.gy",
    "ow.ly",
    "buff.ly",
    "rebrand.ly",
    "shorturl.at",
}

# Words that can be relevant when they appear in a URL's host or path.
URL_RISK_WORDS = {
    "login",
    "signin",
    "verify",
    "verification",
    "secure",
    "update",
    "account",
    "password",
    "banking",
    "confirm",
    "wallet",
    "payment",
    "authenticate",
}

# These words are more concerning in a hostname/subdomain than in a normal
# URL query string. They are still only heuristic indicators.
SENSITIVE_SUBDOMAIN_WORDS = {
    "login",
    "signin",
    "verify",
    "secure",
    "account",
    "banking",
    "wallet",
    "password",
}


def extract_urls(text):
    """Extract HTTP(S) and www URLs while removing common trailing punctuation."""
    text = html.unescape(str(text or ""))

    pattern = r"""(?i)\b(?:https?://|www\.)[^\s<>"']+"""
    found = re.findall(pattern, text)

    cleaned_urls = []
    for url in found:
        url = url.rstrip(".,;:!?)]}")
        # Remove common trailing HTML/email punctuation.
        url = url.rstrip("&")
        if url and url not in cleaned_urls:
            cleaned_urls.append(url)

    return cleaned_urls


def _normalise_url(url):
    """Make a URL parseable and return its parsed representation."""
    candidate = url.strip()

    if candidate.lower().startswith("www."):
        candidate = "http://" + candidate

    parsed = urlparse(candidate)

    # urlparse can interpret malformed values unexpectedly. Require a host.
    hostname = parsed.hostname
    if not hostname:
        return None, None

    return parsed, hostname.lower().rstrip(".")


def _is_ip_address(hostname):
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def analyze_phishing(subject, body):
    """
    Analyse an email for common phishing indicators.

    This is a heuristic, rule-based check. It does not visit URLs, verify
    domain ownership, or query a live threat-intelligence/reputation service.
    A low score does not prove that a message or URL is safe.
    """

    subject = str(subject or "")
    body = str(body or "")
    email_text = html.unescape(f"{subject} {body}").lower()

    urls = extract_urls(f"{subject} {body}")

    score = 0
    indicators = []

    def add_indicator(points, message):
        nonlocal score
        score += points
        indicators.append(message)

    # --------------------------------------------------
    # 1. URL and domain analysis
    # --------------------------------------------------

    for url in urls:
        parsed, hostname = _normalise_url(url)

        if parsed is None or hostname is None:
            continue

        # User information embedded before the host can disguise the
        # destination, for example: trusted.example@malicious.example
        if parsed.username or parsed.password:
            add_indicator(
                25,
                "URL contains user information before the destination domain."
            )

        # Internationalised/punycode domains can visually resemble other
        # domains. Their presence is a warning sign, not proof of fraud.
        if "xn--" in hostname:
            add_indicator(
                15,
                "URL contains an internationalized (punycode) domain."
            )

        # IP-address destinations are less common in ordinary email links.
        if _is_ip_address(hostname):
            add_indicator(
                25,
                "URL uses an IP address instead of a domain name."
            )

        # Match exact shortener hosts or their subdomains.
        if any(
            hostname == shortener or hostname.endswith("." + shortener)
            for shortener in SHORTENER_HOSTS
        ):
            add_indicator(
                15,
                "URL uses a link-shortening service, which hides the final destination."
            )

        if parsed.scheme.lower() == "http":
            add_indicator(
                5,
                "URL uses HTTP rather than HTTPS."
            )

        # A large number of hyphens is a weak heuristic, so keep its score low.
        if hostname.count("-") >= 3:
            add_indicator(
                5,
                "URL hostname contains several hyphens."
            )

        host_labels = [label for label in hostname.split(".") if label]

        # Excessive subdomains can make the true registered domain harder
        # for a reader to notice. This is only a heuristic.
        if len(host_labels) >= 5:
            add_indicator(
                10,
                "URL contains an unusually long chain of subdomains."
            )

        sensitive_labels = [
            label for label in host_labels[:-1]
            if label in SENSITIVE_SUBDOMAIN_WORDS
        ]
        if sensitive_labels:
            add_indicator(
                10,
                "URL uses a login, account, verification, or security-related subdomain."
            )

        # Check URL host and path, not the entire query string. Tracking IDs
        # and unsubscribe tokens often contain arbitrary words and numbers.
        host_and_path = f"{hostname}{parsed.path}".lower()
        if any(word in host_and_path for word in URL_RISK_WORDS):
            add_indicator(
                5,
                "URL contains account, login, payment, or verification-related wording."
            )

    # --------------------------------------------------
    # 2. Suspicious email phrase analysis
    # --------------------------------------------------

    phishing_phrases = [
        "verify your account",
        "account suspended",
        "account blocked",
        "click here immediately",
        "confirm your password",
        "update your bank details",
        "unusual activity",
        "urgent action required",
        "your account will be closed",
        "reset your password immediately",
        "confirm your identity",
        "payment failed",
    ]

    for phrase in phishing_phrases:
        if phrase in email_text:
            add_indicator(
                10,
                "Suspicious phrase detected: " + phrase
            )

    # --------------------------------------------------
    # 3. Final score and risk level
    # --------------------------------------------------

    score = min(score, 100)
    indicators = list(dict.fromkeys(indicators))

    if score >= 60:
        risk_level = "HIGH"
    elif score >= 30:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return {
        "urls": urls,
        "score": score,
        "risk_level": risk_level,
        "indicators": indicators,
    }
