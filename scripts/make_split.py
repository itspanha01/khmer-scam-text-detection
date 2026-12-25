"""Freeze a real-data train/test split, grouped by template_id.

    python -X utf8 scripts/make_split.py            # create data/split.csv (or extend it)
    python -X utf8 scripts/make_split.py --check    # print split stats only

Rules:
  * Every row with the same template_id lands on the same side, so near-duplicate
    scam templates can never appear in both train and test.
  * The split is stratified by label (~25% of each class goes to test).
  * Once data/split.csv exists, existing assignments are NEVER changed. New rows join
    their template's side; rows with a brand-new template_id are assigned by a stable
    hash, so re-running after adding data keeps the test set frozen.
  * Synthetic data must only ever be generated from / added to the TRAIN side.

Standard library only.
"""
import argparse
import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MESSAGES = ROOT / "data" / "messages.csv"
SPLIT = ROOT / "data" / "split.csv"


def load_messages(path=MESSAGES):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_split(path=SPLIT):
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["id"]: r["split"] for r in csv.DictReader(f)}


def group_key(row):
    return row["template_id"].strip() or row["id"]


def hash_side(key, test_frac):
    h = int(hashlib.sha1(key.encode("utf-8")).hexdigest(), 16) % 10_000
    return "test" if h < test_frac * 10_000 else "train"


def initial_split(rows, test_frac, seed):
    """Greedy grouped stratified holdout: per label, add random whole groups to test
    while they still fit under the target count. Large templates (e.g. TG_VERIFY)
    rarely fit, so the test set ends up covering many distinct templates."""
    groups = defaultdict(list)
    for r in rows:
        groups[group_key(r)].append(r)

    rng = random.Random(seed)
    side = {}
    for label in sorted({r["label"] for r in rows}):
        label_groups = [g for g, rs in groups.items() if rs[0]["label"] == label]
        mixed = [g for g in label_groups if len({r["label"] for r in groups[g]}) > 1]
        if mixed:
            raise SystemExit(f"template_id groups with mixed labels: {mixed}")
        target = round(test_frac * sum(len(groups[g]) for g in label_groups))
        rng.shuffle(label_groups)
        taken = 0
        for g in label_groups:
            if taken + len(groups[g]) <= target:
                side[g] = "test"
                taken += len(groups[g])
            else:
                side[g] = "train"
    return {r["id"]: side[group_key(r)] for r in rows}


def extend_split(rows, existing, test_frac):
    group_side = {}
    for r in rows:
        if r["id"] in existing:
            group_side.setdefault(group_key(r), existing[r["id"]])
    out = dict(existing)
    new = 0
    for r in rows:
        if r["id"] not in out:
            g = group_key(r)
            out[r["id"]] = group_side.setdefault(g, hash_side(g, test_frac))
            new += 1
    return out, new


def report(rows, split):
    c = Counter((split.get(r["id"], "?"), r["label"]) for r in rows)
    for s in ("train", "test"):
        n_scam, n_legit = c[(s, "1")], c[(s, "0")]
        n_groups = len({group_key(r) for r in rows if split.get(r["id"]) == s})
        print(f"{s:5}: {n_scam + n_legit:3} rows  (scam {n_scam}, legit {n_legit}), {n_groups} templates")
    test_types = Counter(r["scam_type"] for r in rows if split.get(r["id"]) == "test" and r["label"] == "1")
    print("test scam types:", dict(test_types))
    # sanity: no template on both sides
    sides = defaultdict(set)
    for r in rows:
        sides[group_key(r)].add(split.get(r["id"]))
    leaks = [g for g, s in sides.items() if len(s) > 1]
    print("templates on both sides:", leaks or "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check", action="store_true", help="only print stats")
    args = ap.parse_args()

    rows = load_messages()
    existing = load_split()

    if args.check:
        report(rows, existing)
        return

    if existing:
        split, new = extend_split(rows, existing, args.test_frac)
        print(f"Existing split kept; {new} new row(s) assigned.")
    else:
        split = initial_split(rows, args.test_frac, args.seed)
        print(f"Created new split (seed={args.seed}, test_frac={args.test_frac}).")

    with open(SPLIT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "template_id", "label", "split"])
        for r in rows:
            w.writerow([r["id"], group_key(r), r["label"], split[r["id"]]])
    report(rows, split)


if __name__ == "__main__":
    main()
