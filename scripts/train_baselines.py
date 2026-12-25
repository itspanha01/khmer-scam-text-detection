"""Step 5: train and compare the baseline models (proposal section 4.5).

What it compares (3 x 2 x 3 = 18 combinations):
  models     : Logistic Regression, Naive Bayes, linear SVM
  features   : "text"      = TF-IDF on the cleaned text only
               "text+sec"  = TF-IDF + the 10 security features
  train data : A = real only
               B = real + LLM-written messages
               C = real + LLM-written + slot-swapped messages

How it measures (5-fold grouped cross-validation):
  The 106 real messages are cut into 5 parts ("folds"). Each round, 4 parts are used to
  train and the 5th part is the test. After 5 rounds every real message was tested once.
  - Groups = template_id, so near-copies of the same scam never sit on both sides.
  - Test folds contain REAL messages only. Synthetic messages are only ever training data.
  - A synthetic message is dropped from training when its template is in the test fold
    (otherwise the model would "see" a disguised copy of the test message).

Run:      .venv\\Scripts\\python scripts\\train_baselines.py
Output:   a table in the terminal + docs/results_cv.csv (one row per combination)
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# The data loading, model recipe and folds live in scamdetect/modeling.py (shared with
# scripts/evaluate_best.py and the bot).
from scamdetect.modeling import (  # noqa: E402
    EXPERIMENTS, MODELS, load_data, make_folds, make_model, split_real, training_rows,
)

FEATURE_SETS = {"text": False, "text+sec": True}

data = load_data()
real_rows, synthetic_rows = split_real(data)
folds = make_folds(real_rows)

results = []
for exp_name, kinds in EXPERIMENTS.items():
    for model_name in MODELS:
        for feat_name, use_sec in FEATURE_SETS.items():
            fold_scores, all_true, all_pred, n_train = [], [], [], []
            for train_idx, test_idx in folds:
                train_real, test = real_rows.iloc[train_idx], real_rows.iloc[test_idx]
                train = training_rows(train_real, test, synthetic_rows, kinds)

                model = make_model(model_name, use_sec)
                model.fit(train[["raw", "clean"]], train.label)
                pred = model.predict(test[["raw", "clean"]])

                fold_scores.append([
                    accuracy_score(test.label, pred),
                    precision_score(test.label, pred, zero_division=0),
                    recall_score(test.label, pred, zero_division=0),
                    f1_score(test.label, pred, zero_division=0),
                ])
                all_true += list(test.label)
                all_pred += list(pred)
                n_train.append(len(train))

            mean, std = np.mean(fold_scores, axis=0), np.std(fold_scores, axis=0)
            tn, fp, fn, tp = confusion_matrix(all_true, all_pred, labels=[0, 1]).ravel()
            results.append({
                "experiment": exp_name, "model": model_name, "features": feat_name,
                "avg_train_rows": int(np.mean(n_train)),
                "accuracy": mean[0], "precision": mean[1], "recall": mean[2],
                "f1": mean[3], "f1_std": std[3],
                "missed_scams(FN)": fn, "false_alarms(FP)": fp,
            })
            print(f"{exp_name:24s} {model_name:10s} {feat_name:9s}  F1 = {mean[3]:.3f} ± {std[3]:.3f}")


# --- report ---------------------------------------------------------------------------

table = pd.DataFrame(results)
out = ROOT / "docs" / "results_cv.csv"
table.round(3).to_csv(out, index=False, encoding="utf-8-sig")

pd.set_option("display.width", 200)
print("\n=== Results (mean over 5 folds; scam = positive class) ===")
print(table.round(3).to_string(index=False))

best = table.sort_values("f1", ascending=False).iloc[0]
print(f"\nBest by F1: {best.experiment} / {best.model} / {best.features}  (F1 = {best.f1:.3f})")
print("\nDo the security features help? (F1 with features minus F1 without)")
pivot = table.pivot_table(index=["experiment", "model"], columns="features", values="f1")
print((pivot["text+sec"] - pivot["text"]).round(3).to_string())
print(f"\nSaved {out.relative_to(ROOT)}")
