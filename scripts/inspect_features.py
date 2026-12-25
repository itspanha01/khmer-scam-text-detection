"""Show how the 10 security features differ between scam and legit messages.

Run from the project folder:
    .venv\\Scripts\\python.exe scripts\\inspect_features.py

Prints (and saves to docs/feature_summary.csv) the average of each feature for
scam vs legit, on REAL messages and on generated (LLM) messages separately.
Good for a slide: "which signals separate scams from normal messages?"
It also prints 3 examples of preprocessing so you can see the cleaned text.
"""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))           # so "import scamdetect" works from scripts/
from scamdetect import FEATURE_NAMES, preprocess, security_features  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")  # Windows console + Khmer text


def load(name, group):
    df = pd.read_csv(ROOT / "data" / f"{name}.csv", encoding="utf-8-sig")
    return df.assign(group=group)


df = pd.concat([load("messages", "real"), load("synthetic_llm", "generated")], ignore_index=True)
feats = pd.DataFrame([security_features(t) for t in df.text])
feats["group"] = df.group
feats["label"] = df.label.map({1: "scam", 0: "legit"})

summary = feats.groupby(["group", "label"])[FEATURE_NAMES].mean().round(2).T
summary = summary[[("real", "scam"), ("real", "legit"), ("generated", "scam"), ("generated", "legit")]]
counts = feats.groupby(["group", "label"]).size()

pd.set_option("display.width", 200)
print("Average value of each security feature (counts = number of messages):")
print({f"{g}/{l}": int(n) for (g, l), n in counts.items()})
print(summary)
summary.to_csv(ROOT / "docs" / "feature_summary.csv", encoding="utf-8-sig")
print("\nSaved docs/feature_summary.csv")

print("\nPreprocessing examples (before -> after):")
for i in [0, 47, 70]:
    print("-", df.text[i][:120].replace("\n", " "))
    print(" ", preprocess(df.text[i])[:160])
