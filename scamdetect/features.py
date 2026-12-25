"""Step 4b of the proposal (section 4.4): security features.

Each message becomes a short list of numbers that a security analyst would look at.
The 8 features promised in the proposal, plus 2 extra cybersecurity ones:

  #  name                 proposal  what it measures
  1  n_links              yes       how many links the message contains
  2  has_short_url        yes       1 if any link uses a public URL shortener (bit.ly, ...)
  3  suspicious_tld       yes       1 if any link ends in a cheap/abused domain ending (.top, .xyz, ...)
  4  bank_wallet_mentions yes       how many times a bank / e-wallet is mentioned (ABA, Wing, ...)
  5  money_amounts        yes       how many money amounts appear ($50, 50,000 KHR, 100 USDT, ...)
  6  urgency_words        yes       how many urgency/pressure words appear (urgent, ប្រញាប់, ...)
  7  asks_credentials     yes       how many OTP / PIN / password / code requests appear
  8  length_chars         yes       message length in characters
  9  lookalike_domain     extra     1 if a link's domain imitates a brand but isn't its real site
 10  risky_file_ext       extra     1 if it mentions a risky file type (.apk, .exe, ...)

These are SIGNALS, not rules. Real banks also send links and mention OTPs ("never share
your OTP"), so the model learns from the data how much each signal should count.
Features are computed on the ORIGINAL text (before links become <URL>).
"""
from pathlib import Path
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .preprocess import URL_RE, normalize_digits

FEATURE_NAMES = [
    "n_links", "has_short_url", "suspicious_tld", "bank_wallet_mentions", "money_amounts",
    "urgency_words", "asks_credentials", "length_chars", "lookalike_domain", "risky_file_ext",
]

# --- word lists (edit these as you find new scam patterns) -----------------------------

# Public shorteners anyone can use. Official company shorteners (sl.cellcard.com.kh,
# go.gov.kh) are NOT here: they only redirect to that company's own pages.
SHORTENERS = {
    "bit.ly", "tinyurl.com", "shorturl.at", "cutt.ly", "t.ly", "is.gd", "ow.ly", "rebrand.ly",
    "s.id", "goo.gl", "tiny.cc", "rb.gy", "t.co", "shorturl.asia", "iiil.io", "u.to", "v.gd",
}

# Domain endings that are very cheap and heavily used by scam/phishing sites.
SUSPICIOUS_TLDS = {
    "top", "xyz", "icu", "cc", "shop", "click", "vip", "club", "site", "online", "live", "buzz",
    "cn", "ru", "tk", "ml", "ga", "cf", "gq", "pw", "work", "loan", "win", "bid", "monster",
    "rest", "fun", "best", "store",
}

# brand keyword -> the brand's real domains. A domain that contains the keyword but is
# not one of these (e.g. acleda-secure-verify.com, telegrame.com.cn) is a lookalike.
BRANDS = {
    "aba": {"ababank.com", "aba.com.kh"},
    "acleda": {"acledabank.com.kh", "acleda.com.kh"},
    "wing": {"wingbank.com.kh", "wing.com.kh", "wingmall.onelink.me"},
    "truemoney": {"truemoney.com.kh"},
    "pipay": {"pipay.com"},
    "bakong": {"bakong.nbc.gov.kh", "nbc.gov.kh"},
    "telegram": {"telegram.org", "t.me", "telegram.me"},
    "facebook": {"facebook.com", "fb.com"},
    "discord": {"discord.com", "discord.gg"},
    "steam": {"steampowered.com", "steamcommunity.com"},
    "cellcard": {"cellcard.com.kh"},
    "smart": {"smart.com.kh"},
    "metfone": {"metfone.com.kh"},
    "gov": set(),          # any *.gov.kh is real; "gov" anywhere else is a lookalike
}

BANK_WALLET_RE = re.compile(
    r"\b(?:aba|acleda|wing|true\s?money|pi\s?pay|bakong|khqr|canadia|prince\s?bank|sathapana|"
    r"ppcbank|chip\s?mong|hattha|amk|vattanac|cpbank|ftb|maybank|e-?wallet|bank)\b"
    r"|ធនាគារ|គណនី|វីង|អេស៊ីលីដា|អេប៊ីអេ|បាគង|កាបូប",
    re.IGNORECASE,
)

# after normalize_digits, so Khmer digits are already 0-9
_NUM = r"\d[\d,]*(?:\.\d+)?"
MONEY_RE = re.compile(
    rf"(?:\$|usd|khr|៛)\s?{_NUM}"
    rf"|{_NUM}\s?(?:\$|usdt|usd|khr|riel|dollars?|៛|រៀល|ដុល្លារ|ម៉ឺន|លាន)",
    re.IGNORECASE,
)

URGENCY_RE = re.compile(
    r"\b(?:urgent(?:ly)?|immediately|right\s+now|act\s+now|asap|hurry|expir(?:e|es|ed|ing)|"
    r"suspend(?:ed)?|block(?:ed)?|deadline|last\s+chance|limited|today\s+only|"
    r"within\s+\d+\s*(?:minutes?|hours?|days?)|final\s+(?:notice|warning))\b"
    r"|ប្រញាប់|រួសរាន់|ភ្លាមៗ|បន្ទាន់|ផុតកំណត់|មានកំណត់|ចុងក្រោយ|ព្យួរ|ត្រូវបានបិទ|ក្នុងរយៈពេល",
    re.IGNORECASE,
)

CREDENTIAL_RE = re.compile(
    r"\b(?:otp|pin|password|passcode|verification\s+code|security\s+code|cvv|one[-\s]time\s+code)\b"
    r"|លេខកូដ|លេខសម្ងាត់|ពាក្យសម្ងាត់|កូដ\s?សម្ងាត់|កូដផ្ទៀងផ្ទាត់",
    re.IGNORECASE,
)


def _load_extensions():
    """Risky file types come from PossibleScamExtensions.txt so the team can edit one list."""
    path = Path(__file__).resolve().parent.parent / "PossibleScamExtensions.txt"
    exts = {".apk", ".exe", ".scr"}            # fallback if the file is missing
    if path.exists():
        exts |= {line.strip().lower() for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip().startswith(".")}
    return exts


RISKY_EXTS = _load_extensions()
RISKY_EXT_RE = re.compile(
    # Any non-space before the dot (Khmer vowel signs like "ែ" or "់" are not \w, and
    # anonymised names end in ">"), or Telegram's shortened "name…exe". The extension must
    # not run on into more letters/digits of any script (".exe" yes, ".executive" no,
    # "naga755.com柬埔寨" no: that is a website followed by Chinese text).
    # It must also be the LAST extension: "screenshot.exe.png" is a picture (the computer
    # opens it as .png), but "invoice.pdf.exe" is a program pretending to be a PDF.
    r"(?:\S\.|…)(?:" + "|".join(sorted((re.escape(e[1:]) for e in RISKY_EXTS), key=len, reverse=True))
    + r")(?![^\W_])(?!\.[^\W_])",
    re.IGNORECASE,
)

# --- helpers ----------------------------------------------------------------------------


def _domain(url):
    """'https://www.Go.gov.kh/x?y' -> 'go.gov.kh'"""
    host = re.sub(r"^(?:https?:/{1,3})?", "", url, flags=re.I).split("/")[0].split("?")[0]
    host = host.lower().strip(".:")
    return host[4:] if host.startswith("www.") else host


def _is_or_under(host, domain):
    return host == domain or host.endswith("." + domain)


_ALL_REAL_DOMAINS = {d for ds in BRANDS.values() for d in ds}


def _is_lookalike(host):
    # A real site of ANY brand is fine (acledabank.com.kh contains "aba" but is ACLEDA's)
    if host.endswith(".gov.kh") or any(_is_or_under(host, d) for d in _ALL_REAL_DOMAINS):
        return False
    return any(brand in host for brand in BRANDS)


def _split_links_and_files(text):
    """Find links, but treat 'image_2026_10.com'-style matches as FILE names: real
    hostnames cannot contain '_', so with no http:// in front it is a disguised file."""
    hosts, files = [], []
    for m in URL_RE.finditer(text):
        raw = m.group(0)
        has_scheme = re.match(r"https?:|www\.", raw, re.I)
        ext = "." + raw.rsplit(".", 1)[-1].lower()
        if not has_scheme and "_" in raw and ext in RISKY_EXTS:
            files.append(raw)
            continue
        host = _domain(raw)
        if "." in host:
            hosts.append(host)
    return hosts, files


# --- main function ---------------------------------------------------------------------


def security_features(text):
    """Return a dict {feature_name: number} for one raw message."""
    text = normalize_digits(text)
    hosts, disguised_files = _split_links_and_files(text)
    text_without_links = URL_RE.sub(" ", text)     # so ".com" in a website isn't a "file"
    return {
        "n_links": len(hosts),
        "has_short_url": int(any(any(_is_or_under(h, s) for s in SHORTENERS) for h in hosts)),
        "suspicious_tld": int(any(h.rsplit(".", 1)[-1] in SUSPICIOUS_TLDS for h in hosts)),
        "bank_wallet_mentions": len(BANK_WALLET_RE.findall(text)),
        "money_amounts": len(MONEY_RE.findall(text)),
        "urgency_words": len(URGENCY_RE.findall(text)),
        "asks_credentials": len(CREDENTIAL_RE.findall(text)),
        "length_chars": len(text),
        "lookalike_domain": int(any(_is_lookalike(h) for h in hosts)),
        "risky_file_ext": int(bool(disguised_files or RISKY_EXT_RE.search(text_without_links))),
    }


class SecurityFeatures(BaseEstimator, TransformerMixin):
    """scikit-learn wrapper so the features can sit inside a Pipeline next to TF-IDF.

    It "learns" nothing (fit does nothing); transform turns a list of raw texts into a
    (n_messages x 10) table of numbers.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([[security_features(t)[n] for n in FEATURE_NAMES] for t in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES, dtype=object)
