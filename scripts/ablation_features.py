"""Ablation test: which security features is the gain really coming from?

Why: in our real data, 54% of scams mention a risky file (.apk, .exe ...) but NO legitimate
message mentions a file at all. So the model could learn the shortcut "file = scam".
That works on our data but may not hold in the real world (banks do send PDF statements).

How: same 5-fold grouped CV as train_baselines.py, real data only (experiment A).
For each model we train:
  - text only
  - text + all 10 security features
  - text + all features EXCEPT one   (repeated for each of the 10 features)
If dropping a feature makes F1 fall a lot, the model leans heavily on that feature.

Run:      .venv\\Scripts\\python scripts\\ablation_features.py
Output:   docs/results_ablation.csv
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scamdetect import FEATURE_NAMES, SecurityFeatures, preprocess  # noqa: E402

SEED, N_FOLDS = 42, 5

real = pd.read_csv(ROOT / "data" / "messages.csv", encoding="utf-8-sig")
real["raw"] = real.text.astype(str)
print(f"Preprocessing {len(real)} real messages...", flush=True)
real["clean"] = real.raw.map(preprocess)


def keep_columns(indices):
    return FunctionTransformer(lambda X: X[:, indices])


def make_model(model_name, feature_list):
    parts = [("text", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True), "clean")]
    if feature_list:
        idx = [FEATURE_NAMES.index(f) for f in feature_list]
        sec = make_pipeline(SecurityFeatures(), keep_columns(idx), FunctionTransformer(np.log1p), MaxAbsScaler())
        parts.append(("security", sec, "raw"))
    clf = {
        "LogReg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "NaiveBayes": MultinomialNB(alpha=0.1),
        "SVM": LinearSVC(class_weight="balanced"),
    }[model_name]
    return Pipeline([("features", ColumnTransformer(parts)), ("clf", clf)])


SETUPS = {"text only": [], "text + all 10": FEATURE_NAMES}
for f in FEATURE_NAMES:
    SETUPS[f"all except {f}"] = [x for x in FEATURE_NAMES if x != f]

folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
             .split(real, real.label, groups=real.template_id))

rows = []
for model_name in ["LogReg", "NaiveBayes", "SVM"]:
    for setup, feats in SETUPS.items():
        f1s, y_true, y_pred = [], [], []
        for tr, te in folds:
            train, test = real.iloc[tr], real.iloc[te]
            m = make_model(model_name, feats).fit(train[["raw", "clean"]], train.label)
            p = m.predict(test[["raw", "clean"]])
            f1s.append(f1_score(test.label, p, zero_division=0))
            y_true += list(test.label)
            y_pred += list(p)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append({"model": model_name, "setup": setup, "f1": np.mean(f1s), "f1_std": np.std(f1s),
                     "missed_scams(FN)": fn, "false_alarms(FP)": fp})
        print(f"{model_name:10s} {setup:32s} F1 = {np.mean(f1s):.3f}", flush=True)

table = pd.DataFrame(rows)
full = table[table.setup == "text + all 10"].set_index("model").f1
table["drop_vs_all10"] = table.f1 - table.model.map(full)
out = ROOT / "docs" / "results_ablation.csv"
table.round(3).to_csv(out, index=False, encoding="utf-8-sig")

print("\nF1 change when ONE feature is removed (negative = that feature was helping):")
pivot = table[table.setup.str.startswith("all except")].pivot(index="setup", columns="model", values="drop_vs_all10")
print(pivot.round(3).to_string())
print(f"\nSaved {out.relative_to(ROOT)}")
