"""Compare XLM-R (run on Colab) with the classic SVM on exactly the same folds.

Needs: data/xlmr_results/xlmr_predictions.csv and results_xlmr.csv (downloaded from xlmr_colab.ipynb).
Re-trains the SVM on the same 5 folds (seconds) so both models are scored on the same messages.

Makes (docs/eval/):
  xlmr_comparison.csv / .png : F1, precision, recall per model and setup (mean over the 5 folds)
  xlmr_by_language.csv / .png: recall and F1 per language (setup C)
  xlmr_vs_svm_errors.csv     : messages that one model gets right and the other gets wrong (setup C)

Run:  .venv\\Scripts\\python -X utf8 scripts\\compare_xlmr.py
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scamdetect.modeling import (  # noqa: E402
    EXPERIMENTS, load_data, make_folds, make_model, split_real, training_rows,
)

OUT = ROOT / "docs" / "eval"
OUT.mkdir(parents=True, exist_ok=True)
XLMR = ROOT / "data" / "xlmr_results" / "xlmr_predictions.csv"
SETUPS = {"A: real only": EXPERIMENTS["A: real only"], "C: real + synthetic": EXPERIMENTS["C: real + LLM + swaps"]}
LANG_NAMES = {"km": "Khmer", "en": "English", "mixed": "Mixed", "zh": "Chinese"}

xlmr = pd.read_csv(XLMR, encoding="utf-8-sig")

# --- 1. SVM out-of-fold predictions on the same folds ------------------------------------
data = load_data()
real, synthetic = split_real(data)
folds = make_folds(real)
fold_of = pd.Series(-1, index=real.index)
for k, (_, test_idx) in enumerate(folds):
    fold_of[test_idx] = k
check = real.assign(fold=fold_of).merge(xlmr[xlmr.setup == "A: real only"][["id", "fold"]], on="id")
if len(check) != len(real) or not (check.fold_x == check.fold_y).all():
    sys.exit("The XLM-R predictions were made on different folds. Re-export with scripts/export_folds.py "
             "and re-run the Colab notebook.")

rows = []
for setup, kinds in SETUPS.items():
    for name, use_sec in [("SVM text", False), ("SVM text+sec", True)]:
        pred = pd.Series(0, index=real.index)
        for train_idx, test_idx in folds:
            train = training_rows(real.iloc[train_idx], real.iloc[test_idx], synthetic, kinds)
            m = make_model("SVM", use_sec).fit(train[["raw", "clean"]], train.label)
            pred[test_idx] = m.predict(real.iloc[test_idx][["raw", "clean"]])
        rows.append(real[["id", "language", "label"]].assign(setup=setup, model=name, pred=pred.values,
                                                              fold=fold_of.values))
x = xlmr.assign(model="XLM-R text")[["id", "language", "label", "setup", "model", "pred", "fold"]]
preds = pd.concat(rows + [x], ignore_index=True)
MODEL_ORDER = ["SVM text", "XLM-R text", "SVM text+sec"]


# --- 2. overall table (mean over folds, like results_cv.csv) ----------------------------
def fold_mean(g):
    per = [[precision_score(f.label, f.pred, zero_division=0), recall_score(f.label, f.pred, zero_division=0),
            f1_score(f.label, f.pred, zero_division=0)] for _, f in g.groupby("fold")]
    mean, std = np.mean(per, axis=0), np.std(per, axis=0)
    return pd.Series({"precision": mean[0], "recall": mean[1], "f1": mean[2], "f1_std": std[2],
                      "missed_scams(FN)": int(((g.label == 1) & (g.pred == 0)).sum()),
                      "false_alarms(FP)": int(((g.label == 0) & (g.pred == 1)).sum())})


table = (preds.groupby(["setup", "model"])[["label", "pred", "fold"]].apply(fold_mean)
         .reset_index())
table["model"] = pd.Categorical(table.model, MODEL_ORDER)
table = table.sort_values(["setup", "model"])
table.round(3).to_csv(OUT / "xlmr_comparison.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print("\n=== Same folds, same test messages (mean over 5 folds) ===")
print(table.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(7.5, 4))
setups = list(SETUPS)
x_pos = np.arange(len(setups))
colors = {"SVM text": "#95a5a6", "XLM-R text": "#8e44ad", "SVM text+sec": "#2e86c1"}
for i, model in enumerate(MODEL_ORDER):
    vals = [table[(table.setup == s) & (table.model == model)].f1.iloc[0] for s in setups]
    errs = [table[(table.setup == s) & (table.model == model)].f1_std.iloc[0] for s in setups]
    bars = ax.bar(x_pos + (i - 1) * 0.27, vals, 0.27, yerr=errs, capsize=3, label=model, color=colors[model])
    ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
ax.set_xticks(x_pos, setups)
ax.set_ylim(0, 1.25)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylabel("F1 (mean of 5 folds, bar = ± std)")
ax.set_title(f"XLM-R vs SVM on the same {len(real)} real messages")
ax.legend(loc="upper center", ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "xlmr_comparison.png", dpi=150)
plt.close(fig)


# --- 3. by language (setup C) -----------------------------------------------------------
c = preds[preds.setup == "C: real + synthetic"]
lang = []
for code, lname in LANG_NAMES.items():
    for model in MODEL_ORDER:
        g = c[(c.language == code) & (c.model == model)]
        if len(g):
            lang.append({"language": lname, "model": model, "messages": len(g), "scams": int(g.label.sum()),
                         "recall": recall_score(g.label, g.pred, zero_division=0),
                         "f1": f1_score(g.label, g.pred, zero_division=0)})
lang = pd.DataFrame(lang)
lang.round(3).to_csv(OUT / "xlmr_by_language.csv", index=False, encoding="utf-8-sig")
print("\n=== By language, setup C ===")
print(lang.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(7.5, 4))
names = [n for n in LANG_NAMES.values() if n in set(lang.language)]
x_pos = np.arange(len(names))
for i, model in enumerate(MODEL_ORDER):
    vals = [lang[(lang.language == n) & (lang.model == model)].recall.iloc[0] for n in names]
    ax.bar(x_pos + (i - 1) * 0.27, vals, 0.27, label=model, color=colors[model])
counts = lang.drop_duplicates("language").set_index("language")
ax.set_xticks(x_pos, [f"{n}\n({counts.loc[n, 'scams']} scams)" for n in names])
ax.set_ylim(0, 1.2)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylabel("recall (share of scams caught)")
ax.set_title("Scams caught per language (setup C)")
ax.legend(loc="upper center", ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "xlmr_by_language.png", dpi=150)
plt.close(fig)


# --- 4. where they disagree (setup C) ---------------------------------------------------
wide = c.pivot_table(index=["id", "language", "label"], columns="model", values="pred").reset_index()
wide = wide.merge(real[["id", "text"]], on="id")
diff = wide[(wide["XLM-R text"] == wide.label) != (wide["SVM text+sec"] == wide.label)].copy()
diff["only_right"] = np.where(diff["XLM-R text"] == diff.label, "XLM-R", "SVM text+sec")
diff = diff.sort_values(["only_right", "label"])
diff[["id", "language", "label", "only_right", "SVM text", "XLM-R text", "SVM text+sec", "text"]].to_csv(
    OUT / "xlmr_vs_svm_errors.csv", index=False, encoding="utf-8-sig")
both_wrong = wide[(wide["XLM-R text"] != wide.label) & (wide["SVM text+sec"] != wide.label)]
print(f"\nSetup C: XLM-R right & SVM text+sec wrong: {(diff.only_right == 'XLM-R').sum()}, "
      f"SVM text+sec right & XLM-R wrong: {(diff.only_right == 'SVM text+sec').sum()}, "
      f"both wrong: {len(both_wrong)} {both_wrong.id.tolist()}")
print(f"Saved to {OUT.relative_to(ROOT)}")
