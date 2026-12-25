"""Slot-swap augmentation: make synthetic variants of TRAIN rows only.

    python -X utf8 scripts/augment.py                 # writes data/synthetic.csv
    python -X utf8 scripts/augment.py --n 3 --max-per-template 10 --seed 0
    python -X utf8 scripts/augment.py --preview 15    # print some pairs, write nothing

What gets swapped (the wording is never changed, only "surface" slots):
  * URLs       scam:  new random suspicious domain / shortener link
               legit: same real domain, only random IDs in the path change
  * Filenames  scam attachments: dangerous extension, photo_<timestamp>, double ext.
  * Hours      "24 ម៉ោង" / "24 hours" -> another deadline (keeps Khmer/Arabic digits)
  * Money      "$50" -> another plausible amount
  * Banks      scam only: ABA / ACLEDA / Wing swapped with each other
  * Codes      OTPs, transaction IDs: digits re-mapped consistently within a message

Each synthetic row keeps the parent's label, template_id (so it stays in the parent's
CV group) and metadata, and adds is_synthetic=1, parent_id, gen_method.

Standard library only.
"""
import argparse
import csv
import random
import re
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_split import MESSAGES, ROOT, SPLIT, group_key, load_messages, load_split  # noqa: E402

OUT = ROOT / "data" / "synthetic.csv"

KM_DIGITS = "០១២៣៤៥៦៧៨៩"
TO_KM = str.maketrans("0123456789", KM_DIGITS)
FROM_KM = str.maketrans(KM_DIGITS, "0123456789")

DANGEROUS_EXT = ["exe", "scr", "com", "bat", "rar", "zip", "7z", "z"]
DECOY_EXT = ["pdf", "docx", "xlsx", "jpg", "png", "PDF"]
SCAM_TLDS = ["top", "shop", "xyz", "click", "vip", "icu", "cc", "site", "online", "com.cn"]
SHORTENERS = ["bit.ly", "iiil.io", "2th.me", "shorturl.at", "tinyurl.com", "cutt.ly"]
BRAND_HINTS = {
    "telegram": ["telegrame", "te1egram", "telegrarn", "tg-verify", "teIegram-web", "upintele"],
    "aba": ["aba-bank-verify", "ababank1", "aba-secure-kh", "abaa-bank"],
    "acleda": ["acleda-bank-alert", "acleda-secure", "acieda-kh"],
    "wing": ["wing-bonus-kh", "wingmoney-reward", "w1ng-kh"],
    "gov": ["cambodia-gov-aid", "kh-assistance", "gov-kh-support"],
}
BANKS = ["ABA", "ACLEDA", "Wing"]
HOURS = [2, 6, 8, 12, 24, 48, 72]

# URL: scheme- or www-prefixed. Bare domains (e.g. "nea.gov.kh") are only matched in
# rows without attachments, because filenames like "image_...-18.com" look like domains.
URL_RE = re.compile(r"(?:https?:/+|www\.)[^\sក-៿]+", re.IGNORECASE)
BARE_URL_RE = re.compile(
    r"(?:https?:/+|www\.)[^\sក-៿]+"
    r"|(?<![A-Za-z0-9_.-])(?:[A-Za-z0-9-]+\.)+(?:kh|xyz|top|shop|io|me|ly|at|cn|click|co|net|org|com)"
    r"(?:/[^\sក-៿]*)?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
# Filename ending in a dangerous extension (optionally a decoy extension before it).
FILE_RE = re.compile(
    r"(?P<stem>[^\s/]*?)(?P<decoy>\.(?:pdf|docx|xlsx|dwg|jpg|png))?"
    r"(?P<ext>(?:\.(?:exe|scr|com|bat|vbs|ps1|msi|rar|zip|7z|z))+)(?=\s|$)",
    re.IGNORECASE,
)
PHOTO_TS_RE = re.compile(r"photo_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2,3}")
HOURS_RE = re.compile(r"(?P<num>[0-9]+|[០-៩]+)(?P<sp>\s*)(?P<unit>ម៉ោង|hours?\b|HOURS\b)")
MONEY_RE = re.compile(r"\$\s?(?P<amt>\d+(?:[.,]\d+)?)")
BANK_RE = re.compile(r"\b(ABA|ACLEDA|WING|Wing)\b")
LONG_DIGITS_RE = re.compile(r"\d{6,}")
OTP_DIGITS_RE = re.compile(r"\d{3,}")


def rand_alnum(rng, n, alphabet=string.ascii_letters + string.digits):
    return "".join(rng.choice(alphabet) for _ in range(n))


def brand_of(text):
    t = text.lower()
    if "telegram" in t or "តេឡេក្រាម" in text or "គណនី" in text and "ផ្ទៀងផ្ទាត់" in text:
        return "telegram"
    for b in ("aba", "acleda", "wing"):
        if re.search(rf"\b{b}", t):
            return b
    if "រដ្ឋាភិបាល" in text or "government" in t or "អំណោយ" in text:
        return "gov"
    return None


def scam_url(rng, original, text):
    if any(s in original.lower() for s in SHORTENERS):
        return f"https://{rng.choice(SHORTENERS)}/{rand_alnum(rng, rng.randint(5, 9))}"
    brand = brand_of(text)
    style = rng.random()
    tld = rng.choice(SCAM_TLDS)
    if brand and style < 0.5:
        host = f"{rng.choice(BRAND_HINTS[brand])}.{tld}"
    elif style < 0.8:
        host = f"{rand_alnum(rng, rng.randint(5, 10), string.ascii_letters)}.{rand_alnum(rng, rng.randint(5, 8), string.ascii_lowercase)}.{tld}"
    else:
        host = f"{rand_alnum(rng, rng.randint(2, 3), string.ascii_lowercase)}{rng.randint(10000, 99999)}.{rand_alnum(rng, 6, string.ascii_lowercase)}.{tld}"
    path = rng.choice(["", "", "/verify", "/login", "/claim", f"/{rand_alnum(rng, 6)}"])
    scheme = rng.choice(["https://", "https://", "http://"])
    return scheme + host + path


def legit_url(rng, original):
    """Keep the real domain; re-randomize ID-like path segments (>=5 mixed chars)."""
    m = re.match(r"((?:https?:/+)?[^/\s]+)(.*)", original)
    host, path = m.group(1), m.group(2)

    def repl(seg):
        s = seg.group(0)
        # ID-like: contains a digit, or is short with mixed case ("vhCrx"). Readable
        # slugs such as "BachelorsApplication" or "survey" are left alone.
        id_like = re.search(r"\d", s) or (len(s) <= 12 and re.search(r"[a-z][A-Z]|[A-Z].*[A-Z]", s))
        if len(s) >= 5 and re.search(r"[A-Za-z]", s) and id_like:
            return "".join(
                rng.choice(string.ascii_uppercase) if c.isupper()
                else rng.choice(string.ascii_lowercase) if c.islower()
                else rng.choice(string.digits) if c.isdigit() else c
                for c in s
            )
        return s

    return host + re.sub(r"[A-Za-z0-9]+", repl, path)


def swap_urls(rng, text, is_scam, has_attachment, used):
    def repl(m):
        u = m.group(0)
        new = scam_url(rng, u, text) if is_scam else legit_url(rng, u)
        if new != u:
            used.add("url")
        return new
    return (URL_RE if has_attachment else BARE_URL_RE).sub(repl, text)


def swap_files(rng, text, used):
    def ts(_):
        y = rng.choice([2024, 2025, 2026])
        return f"photo_{y}-{rng.randint(1, 12):02}-{rng.randint(1, 28):02}_{rng.randint(0, 23):02}-{rng.randint(0, 59):02}-{rng.randint(0, 59):02}"

    new = PHOTO_TS_RE.sub(ts, text)
    if new != text:
        used.add("photo_ts")

    def repl(m):
        decoy = m.group("decoy") or ""
        r = rng.random()
        if decoy and r < 0.3:
            decoy = "." + rng.choice(DECOY_EXT)
        elif not decoy and r < 0.3:
            decoy = "." + rng.choice(DECOY_EXT)
        ext = "." + rng.choice(DANGEROUS_EXT)
        if rng.random() < 0.1:
            ext = ext + ext  # e.g. .exe.exe, seen in S048
        out = m.group("stem") + decoy + ext
        if out != m.group(0):
            used.add("file_ext")
        return out

    return FILE_RE.sub(repl, new)


def swap_hours(rng, text, used):
    def repl(m):
        num = m.group("num")
        km = num[0] in KM_DIGITS
        old = int(num.translate(FROM_KM))
        new = rng.choice([h for h in HOURS if h != old])
        s = str(new).translate(TO_KM) if km else str(new)
        unit = m.group("unit")
        if unit.lower().startswith("hour"):
            unit = ("HOURS" if unit.isupper() else "hours") if new != 1 else unit
        used.add("hours")
        return s + m.group("sp") + unit
    return HOURS_RE.sub(repl, text)


def swap_money(rng, text, used):
    factor = rng.choice([0.5, 0.75, 1.5, 2, 3, 5])  # one factor per message keeps "$2-$5" ordered

    def repl(m):
        amt = m.group("amt")
        sep = "," if "," in amt else "."
        if re.fullmatch(r"\d{1,3}[.,]\d{3}", amt):  # "$1.500" = 1,500 (thousands separator)
            new = round(int(re.sub(r"[.,]", "", amt)) * factor / 100) * 100
            used.add("money")
            return m.group(0)[: m.start("amt") - m.start(0)] + f"{new:,}".replace(",", sep)
        val = float(amt.replace(",", "."))
        new = val * factor
        if sep in amt:
            decimals = len(amt.split(sep)[1])
            s = f"{new:.{decimals}f}".replace(".", sep)
        else:
            s = str(max(1, round(new)))
        used.add("money")
        return m.group(0)[: m.start("amt") - m.start(0)] + s
    return MONEY_RE.sub(repl, text)


def swap_bank(rng, text, used):
    found = {b.upper() for b in BANK_RE.findall(text)}
    if not found:
        return text
    src = sorted(found)[0]
    dst = rng.choice([b for b in BANKS if b.upper() != src])
    used.add("bank")

    def repl(m):
        if m.group(0).upper() != src:
            return m.group(0)
        return dst.upper() if m.group(0).isupper() and len(m.group(0)) > 3 else dst
    return BANK_RE.sub(repl, text)


def remap_codes(rng, text, is_otp, used):
    """Consistent digit cipher so '116-557' and '/116557' stay in sync."""
    digits = list("0123456789")
    rng.shuffle(digits)
    table = str.maketrans("0123456789", "".join(digits))
    pattern = OTP_DIGITS_RE if is_otp else LONG_DIGITS_RE

    def repl(m):
        s = m.group(0)
        if is_otp and re.fullmatch(r"(19|20)\d\d", s):  # leave years alone
            return s
        used.add("code")
        if s.startswith("0"):  # Cambodian phone number: keep the 0xx operator prefix
            return s[:3] + s[3:].translate(table)
        return s.translate(table)
    return pattern.sub(repl, text)


def make_variant(rng, row):
    text = row["text"]
    is_scam = row["label"] == "1"
    is_otp = bool(re.search(r"\bcode\b|OTP", text, re.IGNORECASE)) or "OTP" in row["template_id"]
    used = set()

    has_attachment = row["has_attachment"] == "1"
    # URLs first: a swapped-in extension like ".com" would otherwise look like a domain
    text = swap_urls(rng, text, is_scam, has_attachment, used)
    if has_attachment:
        text = swap_files(rng, text, used)
    text = swap_hours(rng, text, used)
    text = swap_money(rng, text, used)
    if is_scam and rng.random() < 0.6:
        text = swap_bank(rng, text, used)
    text = remap_codes(rng, text, is_otp, used)
    return text, sorted(used)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="variants per train row")
    ap.add_argument("--max-per-template", type=int, default=10,
                    help="cap synthetic rows per template_id so big templates don't dominate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", type=int, default=0, help="print N examples and exit")
    ap.add_argument("--include-llm", action="store_true",
                    help="also slot-swap rows from data/synthetic_llm.csv (skips review_status=rejected)")
    args = ap.parse_args()

    rows = load_messages()
    split = load_split()
    if not split:
        raise SystemExit(f"{SPLIT} not found. Run scripts/make_split.py first.")
    missing = [r["id"] for r in rows if r["id"] not in split]
    if missing:
        raise SystemExit(f"Rows not in split.csv: {missing[:10]}... Run make_split.py again.")

    rng = random.Random(args.seed)
    train = [r for r in rows if split[r["id"]] == "train"]
    if args.include_llm:
        llm_path = ROOT / "data" / "synthetic_llm.csv"
        with open(llm_path, encoding="utf-8-sig", newline="") as f:
            llm = [r for r in csv.DictReader(f) if r["review_status"] != "rejected"]
        print(f"Also augmenting {len(llm)} LLM-generated rows (non-rejected).")
        rows = rows + llm  # so --preview can find their text
        train = train + [{k: r[k] for k in rows[0]} for r in llm]
    by_template = defaultdict(list)
    for r in train:
        by_template[group_key(r)].append(r)

    out, no_slots = [], []
    for tid, members in by_template.items():
        budget = min(args.max_per_template, args.n * len(members))
        seen = {r["text"] for r in members}
        produced = Counter()
        attempts = 0
        # round-robin over members until the template's budget is used up
        while sum(produced.values()) < budget and attempts < budget * 6:
            parent = members[attempts % len(members)]
            attempts += 1
            if produced[parent["id"]] >= args.n:
                continue
            text, used = make_variant(rng, parent)
            if not used or text in seen:
                continue
            seen.add(text)
            produced[parent["id"]] += 1
            syn = dict(parent)
            syn.update(
                id=f"{parent['id']}_syn{produced[parent['id']]:02}",
                text=text,
                annotator1="",
                annotator2="",
                notes=f"synthetic slot-swap of {parent['id']}",
                is_synthetic="1",
                parent_id=parent["id"],
                gen_method="slot_swap:" + "+".join(used),
            )
            out.append(syn)
        for r in members:
            if produced[r["id"]] == 0:
                no_slots.append(r["id"])

    if args.preview:
        for s in rng.sample(out, min(args.preview, len(out))):
            parent = next(r for r in rows if r["id"] == s["parent_id"])
            print(f"=== {s['id']}  [{s['gen_method']}]")
            print("  real:", parent["text"].replace("\n", " / ")[:200])
            print("  syn :", s["text"].replace("\n", " / ")[:200])
        return

    fields = list(rows[0].keys()) + ["is_synthetic", "parent_id", "gen_method"]
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)

    lab = Counter(s["label"] for s in out)
    print(f"Train rows: {len(train)}  ->  synthetic rows: {len(out)} (scam {lab['1']}, legit {lab['0']})")
    print("By scam_type:", dict(Counter(s["scam_type"] or "(legit)" for s in out)))
    print("Slots used:", dict(Counter(u for s in out for u in s["gen_method"][10:].split("+"))))
    print(f"Train rows with no swappable slot ({len(no_slots)}):", " ".join(no_slots))
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
