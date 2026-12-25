"""Turn data/llm_generated/*.jsonl into data/synthetic_llm.csv.

    python -X utf8 scripts/build_llm_synthetic.py

JSONL keys per line:
    f     family name -> template_id "G_<family>" (keeps a family in one CV group)
    y     label (1 scam / 0 legit)
    src   sms / telegram / messenger
    type  scam_type (scam rows only)
    att   1 if the message is a file attachment (optional)
    t     message text (use <NAME>, <PHONE>, <ACCOUNT> placeholders)

The script:
  * derives `language` (km / en / mixed) from the text itself
  * drops exact duplicates and anything too similar to a TEST message (leakage guard)
  * keeps review_status / annotator / notes from a previous run, matched by text, so
    re-running never wipes human review. Set review_status to approved / rejected / edited
    in the CSV; rejected rows are excluded by augment.py and should be dropped from training.

Standard library only.
"""
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_split import ROOT, load_messages, load_split  # noqa: E402

SRC_DIR = ROOT / "data" / "llm_generated"
OUT = ROOT / "data" / "synthetic_llm.csv"
GEN_METHOD = "llm:claude-opus-5-5"
MAX_SIM_TO_TEST = 0.45
KEEP_FROM_PREVIOUS = ["review_status", "annotator1", "annotator2", "notes"]

KHMER = re.compile(r"[ក-៿]")
STRIP = re.compile(r"https?://\S+|www\.\S+|\S+@\S+|<[A-Z]+>|@\w+|\S+\.(?:apk|exe|pdf|docx|xlsx|jpg)\b", re.I)
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")


def language(text):
    has_km = bool(KHMER.search(text))
    has_en = bool(LATIN_WORD.search(STRIP.sub(" ", text)))
    return "mixed" if has_km and has_en else "km" if has_km else "en"


def ngrams(text, n=4):
    t = re.sub(r"\s+", " ", STRIP.sub(" ", text.lower())).strip()
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def main():
    real = load_messages()
    split = load_split()
    if not split:
        raise SystemExit("Run scripts/make_split.py first.")
    test_grams = [(r["id"], ngrams(r["text"])) for r in real if split.get(r["id"]) == "test"]
    real_texts = {r["text"].strip() for r in real}

    previous = {}
    if OUT.exists():
        with open(OUT, encoding="utf-8-sig", newline="") as f:
            previous = {r["text"]: r for r in csv.DictReader(f)}

    items, errors = [], []
    for path in sorted(SRC_DIR.glob("*.jsonl")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                assert d["y"] in (0, 1) and d["t"].strip() and d["f"] and d["src"]
                assert d["y"] == 0 or d.get("type"), "scam rows need a type"
            except Exception as e:  # noqa: BLE001
                errors.append(f"{path.name}:{n}: {e!r}")
                continue
            items.append((path.name, d))
    if errors:
        raise SystemExit("Bad lines:\n" + "\n".join(errors))

    rows, seen, dropped = [], set(), []
    for fname, d in items:
        text = d["t"].strip()
        if text in seen or text in real_texts:
            dropped.append(("duplicate", d["f"], text[:60]))
            continue
        g = ngrams(text)
        tid, sim = max(((i, jaccard(g, tg)) for i, tg in test_grams), key=lambda x: x[1])
        if sim >= MAX_SIM_TO_TEST:
            dropped.append((f"too close to test {tid} ({sim:.2f})", d["f"], text[:60]))
            continue
        seen.add(text)
        row = {
            "id": f"G{len(rows) + 1:03}",
            "text": text,
            "label": str(d["y"]),
            "source": d["src"],
            "language": language(text),
            "scam_type": d.get("type", "") if d["y"] == 1 else "",
            "template_id": "G_" + d["f"],
            "has_attachment": str(d.get("att", 0)),
            "source_files": f"llm_generated/{fname}",
            "annotator1": "",
            "annotator2": "",
            "notes": "",
            "is_synthetic": "1",
            "parent_id": "",
            "gen_method": GEN_METHOD,
            "review_status": "pending",
        }
        if text in previous:
            for k in KEEP_FROM_PREVIOUS:
                row[k] = previous[text].get(k, row[k])
        rows.append(row)

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    print(f"Wrote {len(rows)} rows to {OUT.relative_to(ROOT)}  "
          f"(scam {sum(r['label'] == '1' for r in rows)}, legit {sum(r['label'] == '0' for r in rows)})")
    print("language:", dict(Counter(r["language"] for r in rows)))
    print("scam_type:", dict(Counter(r["scam_type"] for r in rows if r["label"] == "1")))
    print("families:", len({r["template_id"] for r in rows}))
    print("review_status:", dict(Counter(r["review_status"] for r in rows)))
    for reason, fam, t in dropped:
        print(f"DROPPED [{reason}] {fam}: {t}")


if __name__ == "__main__":
    main()
