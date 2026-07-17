"""
Feature engineering for phishing email detection.

Produces a numeric feature matrix from raw email fields (subject, body,
sender) capturing well-known phishing signals:
    - URL-based features (count, IP-based links, shortened links, brand
      look-alike domains, suspicious TLDs)
    - Keyword / urgency features ("verify", "suspended", "click here", ...)
    - Structural features (exclamation marks, all-caps words, length,
      presence of dollar amounts, HTML-ish tags)
    - Sender-based features (suspicious domain patterns)

These handcrafted features are combined with TF-IDF text features in
model.py.
"""

import re
import numpy as np
import pandas as pd

URL_REGEX = re.compile(r"https?://[^\s\)\]\"']+", re.IGNORECASE)
IP_URL_REGEX = re.compile(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")
SHORTENER_DOMAINS = ("bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly")
SUSPICIOUS_TLDS = (".ru", ".tk", ".xyz", ".info", ".click", ".top", ".cn")

URGENCY_KEYWORDS = [
    "urgent", "immediately", "action required", "verify your account",
    "suspended", "unusual activity", "final notice", "click here",
    "confirm your identity", "limited time", "act now", "password will expire",
    "security alert", "restricted", "unauthorized", "locked", "expire",
    "update your payment", "credit card", "ssn", "social security",
    "winner", "congratulations", "claim your", "free gift", "refund",
]

BRAND_NAMES = [
    "paypal", "apple", "microsoft", "bank of america", "netflix", "amazon",
    "chase", "dhl", "irs", "linkedin", "wells fargo", "google", "facebook",
    "instagram", "dropbox",
]


def _extract_urls(text):
    return URL_REGEX.findall(text or "")


def _count_keywords(text, keywords):
    text_lower = (text or "").lower()
    return sum(text_lower.count(kw) for kw in keywords)


def _has_ip_url(urls):
    return any(IP_URL_REGEX.match(u) for u in urls)


def _has_shortener(urls):
    return any(any(dom in u for dom in SHORTENER_DOMAINS) for u in urls)


def _has_suspicious_tld(urls):
    return any(any(u.lower().split("/")[2].endswith(tld) if "//" in u and len(u.split("/")) > 2 else False
                   for tld in SUSPICIOUS_TLDS) for u in urls)


def _brand_domain_mismatch(text, sender):
    """Flags when a well-known brand is mentioned in the body/subject but
    the sender's domain does not contain that brand name — a classic
    spoofing signal."""
    text_lower = (text or "").lower()
    sender_lower = (sender or "").lower()
    for brand in BRAND_NAMES:
        brand_token = brand.replace(" ", "")
        if brand in text_lower and brand_token not in sender_lower:
            return 1
    return 0


def _all_caps_word_count(text):
    words = re.findall(r"\b[A-Z]{3,}\b", text or "")
    return len(words)


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    df must contain columns: 'subject', 'body', 'sender'
    Returns a DataFrame of numeric handcrafted features (one row per email).
    """
    feats = pd.DataFrame(index=df.index)
    combined_text = (df["subject"].fillna("") + " " + df["body"].fillna(""))

    urls_per_email = combined_text.apply(_extract_urls)

    feats["url_count"] = urls_per_email.apply(len)
    feats["has_ip_url"] = urls_per_email.apply(_has_ip_url).astype(int)
    feats["has_shortener"] = urls_per_email.apply(_has_shortener).astype(int)
    feats["has_suspicious_tld"] = urls_per_email.apply(_has_suspicious_tld).astype(int)

    feats["urgency_keyword_count"] = combined_text.apply(
        lambda t: _count_keywords(t, URGENCY_KEYWORDS)
    )
    feats["exclamation_count"] = combined_text.apply(lambda t: t.count("!"))
    feats["dollar_sign_present"] = combined_text.apply(lambda t: int("$" in t))
    feats["all_caps_word_count"] = combined_text.apply(_all_caps_word_count)
    feats["body_length"] = df["body"].fillna("").apply(len)
    feats["subject_length"] = df["subject"].fillna("").apply(len)

    feats["brand_sender_mismatch"] = [
        _brand_domain_mismatch(t, s)
        for t, s in zip(combined_text, df["sender"].fillna(""))
    ]

    sender_domain = df["sender"].fillna("").apply(
        lambda s: s.split("@")[-1] if "@" in s else ""
    )
    feats["sender_suspicious_tld"] = sender_domain.apply(
        lambda d: int(any(d.lower().endswith(tld) for tld in SUSPICIOUS_TLDS))
    )

    return feats


FEATURE_NAMES = [
    "url_count", "has_ip_url", "has_shortener", "has_suspicious_tld",
    "urgency_keyword_count", "exclamation_count", "dollar_sign_present",
    "all_caps_word_count", "body_length", "subject_length",
    "brand_sender_mismatch", "sender_suspicious_tld",
]
