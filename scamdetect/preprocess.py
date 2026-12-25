"""Step 3 of the proposal (section 4.3): preprocessing.

Turns a raw message into clean, consistent text for TF-IDF:
  1. Unicode clean-up (NFC form, drop invisible zero-width characters common in Khmer)
  2. Khmer digits -> Arabic digits   (១២៣ -> 123)
  3. Links -> <URL>, Cambodian phone numbers -> <PHONE>
  4. English lowercased (placeholders like <NAME> stay upper-case)
  5. Khmer split into words with khmer-nltk (Khmer has no spaces between words)

Output is the words joined by single spaces, e.g.
  "សូមអបអរសាទរ! ចុច http://x.top"  ->  "សូម អបអរសាទរ ! ចុច <URL>"

NOTE: security features (features.py) are computed on the ORIGINAL text, because
after this step every link is just <URL> and you can no longer see its domain.
"""
import logging
import re
import unicodedata

# Khmer digits ០-៩ are U+17E0..U+17E9
_KHMER_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")

# Zero-width space/joiners and BOM: invisible, but they make the "same" word look different
_INVISIBLE = re.compile(r"[​‌‍⁠﻿]")

# Top-level domains we accept for links written WITHOUT http:// (e.g. "ababank.com").
# A closed list avoids treating things like "Mr.Smith" or "e.g" as links.
_TLDS = (
    "com|net|org|info|biz|io|co|me|ly|cc|kh|cn|ru|uk|us|sg|th|vn|asia|app|link|click|top|xyz|"
    "icu|shop|site|online|vip|club|live|buzz|store|win|bid|loan|work|tk|ml|ga|cf|gq|pw|fun|"
    "best|today|website|space|tech|pro|cloud|monster|rest|gov|edu|at|gd|to|be|gl|id"
)
URL_RE = re.compile(
    r"(?:https?:/{1,3}|www\.)[^\s<>\"'។]+"                     # http://..., www....
    # bare domain.tld/path. The TLD must not run on into more Latin letters/digits; a plain \b
    # failed when Chinese/Khmer text follows with no space ("naga755.com柬埔寨").
    r"|\b[\w-]+(?:\.[\w-]+)*\.(?:" + _TLDS + r")(?![A-Za-z0-9-])(?:/[^\s<>\"'។]*)?",
    re.IGNORECASE,
)

# Cambodian phone numbers: 0XX XXX XXX(X) or +855 XX XXX XXX(X), optional spaces/dashes.
# (?<!\d) and (?!\d) stop us from grabbing digits out of long transaction IDs.
PHONE_RE = re.compile(r"(?<![\d.,])(?:\+?855[\s-]?|0)\d{2}[\s-]?\d{3}[\s-]?\d{3,4}(?![\d.,])")

_PLACEHOLDER_RE = re.compile(r"<\s*(url|phone|name|account)\s*>", re.IGNORECASE)
_KHMER_CHAR = re.compile(r"[ក-៿]")

_tokenizer = None


def _khmer_word_tokenize(text):
    """Load khmer-nltk only when first needed (it is slow to import and noisy in logs)."""
    global _tokenizer
    if _tokenizer is None:
        logging.getLogger("khmer-nltk").setLevel(logging.WARNING)
        from khmernltk import word_tokenize
        _tokenizer = word_tokenize
    return _tokenizer(text)


def normalize_digits(text):
    """Unicode clean-up + Khmer digits -> Arabic digits. Shared with features.py."""
    text = unicodedata.normalize("NFC", str(text))
    text = _INVISIBLE.sub("", text)
    return text.translate(_KHMER_DIGITS)


def preprocess(text, segment=True):
    """Clean one message. segment=False skips khmer-nltk (useful for quick checks)."""
    text = normalize_digits(text)
    text = URL_RE.sub(" <URL> ", text)
    text = PHONE_RE.sub(" <PHONE> ", text)
    text = text.lower()                                   # only affects Latin letters
    text = _PLACEHOLDER_RE.sub(lambda m: f" <{m.group(1).upper()}> ", text)

    if segment and _KHMER_CHAR.search(text):
        tokens = _khmer_word_tokenize(text)
    else:
        tokens = text.split()
    tokens = [t.strip() for t in tokens if t.strip()]
    return " ".join(tokens)
