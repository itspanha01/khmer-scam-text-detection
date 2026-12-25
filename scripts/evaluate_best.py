"""Step 6: a closer look at the models (proposal section 4.6).

Uses the best setup from train_baselines.py (C = real + LLM + swaps, text + security features)
and the same 5 grouped folds. Every real message gets a score from a model that never saw it.

What it makes (all in docs/eval/):
  1. threshold_tuning.csv    : recall / precision / F1 at the normal cut-off vs a recall-first cut-off
  2. confusion_matrix.png    : how many scams were caught / missed, legit flagged / passed (SVM)
  3. by_language.csv/.png    : scores split into Khmer / English / mixed messages (SVM)
  4. errors.csv              : every message the SVM got wrong, to discuss in the report
  5. importance_security.png : how much each security feature pushes towards "scam" (SVM)
     importance_ngrams.csv   : the character chunks that push hardest towards scam / legit

About the "recall-first cut-off":
  A model gives each message a score; above the cut-off (normally 0) it says "scam".
  Lowering the cut-off catches more scams (higher recall) but raises more false alarms.
  The proposal puts recall first, so we pick the cut-off that maximises F2, a version of F1
  that counts recall twice as much as precision. To keep it honest, the cut-off is chosen
  INSIDE each training fold (an inner 4-fold CV on the training messages only) and then
  applied to the untouched test fold, so the test messages never influence the choice.

Run:  .venv\\Scripts\\python -X utf8 scripts\\evaluate_best.py
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    confusion_matrix, f1_score, fbeta_score, precision_score, recall_score,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scamdetect import FEATURE_NAMES  # noqa: E402
from scamdetect.modeling import (  # noqa: E402
    EXPERIMENTS, MODELS, load_data, make_folds, make_model, split_real, training_rows,
)

OUT = ROOT / "docs" / "eval"
OUT.mkdir(parents=True, exist_ok=True)
KINDS = EXPERIMENTS["C: real + LLM + swaps"]
LANG_NAMES = {"km": "Khmer", "en": "English", "mixed": "Mixed", "zh": "Chinese"}


def scores(model, rows):
    """One number per message; > 0 means 'scam' at the normal cut-off (for all 3 models)."""
    X = rows[["raw", "clean"]]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    logp = model.predict_log_proba(X)                     # Naive Bayes
    return logp[:, 1] - logp[:, 0]


def pick_threshold(y, s):
    """Cut-off with the best F2 on (inner) out-of-fold scores; ties -> the higher cut-off."""
    best_t, best_f2 = 0.0, -1.0
    for t in np.unique(s):
        f2 = fbeta_score(y, (s >= t).astype(int), beta=2, zero_division=0)
        if f2 > best_f2 or (f2 == best_f2 and t > best_t):
            best_t, best_f2 = t, f2
    return best_t


def metrics(y, pred):
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "missed_scams(FN)": int(((y == 1) & (pred == 0)).sum()),
        "false_alarms(FP)": int(((y == 0) & (pred == 1)).sum()),
    }


# --- 1. out-of-fold scores, normal and tuned cut-off ------------------------------------

data = load_data()
real, synthetic = split_real(data)
folds = make_folds(real)

oof = {m: pd.DataFrame({"score": np.nan, "threshold": np.nan}, index=real.index) for m in MODELS}
for model_name in MODELS:
    print(f"{model_name}: ", end="", flush=True)
    for train_idx, test_idx in folds:
        train_real, test = real.iloc[train_idx], real.iloc[test_idx]
        synth_ok = synthetic[~synthetic.template_id.isin(set(test.template_id))]

        # inner CV on the training messages only -> choose the cut-off
        inner = train_real.reset_index(drop=True)
        inner_scores = np.zeros(len(inner))
        for in_tr, in_te in make_folds(inner, n_folds=4):
            in_train = training_rows(inner.iloc[in_tr], inner.iloc[in_te], synth_ok, KINDS)
            m = make_model(model_name, True).fit(in_train[["raw", "clean"]], in_train.label)
            inner_scores[in_te] = scores(m, inner.iloc[in_te])
        threshold = pick_threshold(inner.label.values, inner_scores)

        # outer model on the full training fold -> score the untouched test fold
        train = training_rows(train_real, test, synthetic, KINDS)
        m = make_model(model_name, True).fit(train[["raw", "clean"]], train.label)
        oof[model_name].loc[test.index, "score"] = scores(m, test)
        oof[model_name].loc[test.index, "threshold"] = threshold
        print(".", end="", flush=True)
    print(" done")

y = real.label.values
rows = []
for model_name in MODELS:
    s, t = oof[model_name].score.values, oof[model_name].threshold.values
    for cut_name, pred in [("normal (0)", (s > 0).astype(int)), ("recall-first (F2)", (s >= t).astype(int))]:
        rows.append({"model": model_name, "cut_off": cut_name, **metrics(y, pred)})
tuning = pd.DataFrame(rows)
tuning.round(3).to_csv(OUT / "threshold_tuning.csv", index=False, encoding="utf-8-sig")
print(f"\n=== Normal vs recall-first cut-off (setup C, text+sec; all {len(real)} real messages) ===")
print(tuning.round(3).to_string(index=False))

svm_s, svm_t = oof["SVM"].score.values, oof["SVM"].threshold.values
pred_normal = (svm_s > 0).astype(int)
pred_tuned = (svm_s >= svm_t).astype(int)


# --- 2. confusion matrices ---------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, (title, pred) in zip(axes, [("Normal cut-off", pred_normal), ("Recall-first cut-off", pred_tuned)]):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["said legit", "said scam"])
    ax.set_yticks([0, 1], ["really legit", "really scam"])
    m = metrics(y, pred)
    ax.set_title(f"{title}\nrecall {m['recall']:.2f} · precision {m['precision']:.2f}")
fig.suptitle(f"SVM, text + security features ({len(real)} real messages, 5-fold CV)")
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=150)
plt.close(fig)


# --- 3. by language ----------------------------------------------------------------------

lang_rows = []
for code, name in LANG_NAMES.items():
    k = (real.language == code).values
    for cut_name, pred in [("normal (0)", pred_normal), ("recall-first (F2)", pred_tuned)]:
        lang_rows.append({"language": name, "cut_off": cut_name, "messages": int(k.sum()),
                          "scams": int(y[k].sum()), **metrics(y[k], pred[k])})
by_lang = pd.DataFrame(lang_rows)
by_lang.round(3).to_csv(OUT / "by_language.csv", index=False, encoding="utf-8-sig")
print("\n=== SVM by language ===")
print(by_lang.round(3).to_string(index=False))

normal = by_lang[by_lang.cut_off == "normal (0)"]
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(normal))
for i, metric in enumerate(["precision", "recall", "f1"]):
    ax.bar(x + (i - 1) * 0.27, normal[metric], 0.27, label=metric)
ax.set_xticks(x, [f"{r.language}\n({r.messages} msgs, {r.scams} scams)" for r in normal.itertuples()])
ax.set_ylim(0, 1.2)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_title("SVM scores by message language (normal cut-off)")
ax.legend(loc="upper center", ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "by_language.png", dpi=150)
plt.close(fig)


# --- 4. errors ---------------------------------------------------------------------------

err = real[["id", "language", "label", "text"]].copy()
err["svm_score"] = svm_s.round(3)
err["wrong_normal"] = pred_normal != y
err["wrong_recall_first"] = pred_tuned != y
err["error_type"] = np.where(y == 1, "missed scam", "false alarm")
err = err[err.wrong_normal | err.wrong_recall_first].sort_values(["error_type", "svm_score"])
err.to_csv(OUT / "errors.csv", index=False, encoding="utf-8-sig")


# --- 5. what the model relies on ---------------------------------------------------------
# Train one SVM on everything (all real + synthetic) and read its weights. Positive weight =
# pushes towards "scam". Security features are scaled to 0..1, so their weights are
# comparable to each other (not exactly to the text chunks, which are TF-IDF values).

final = make_model("SVM", True).fit(data[["raw", "clean"]], data.label)
coef = final.named_steps["clf"].coef_.ravel()
ngrams = final.named_steps["features"].named_transformers_["text"].get_feature_names_out()
n_text = len(ngrams)
sec = pd.Series(coef[n_text:], index=FEATURE_NAMES).sort_values()

top = pd.Series(coef[:n_text], index=ngrams).sort_values()
pd.concat([
    pd.DataFrame({"direction": "scam", "chunk": top.index[::-1][:30], "weight": top.values[::-1][:30]}),
    pd.DataFrame({"direction": "legit", "chunk": top.index[:30], "weight": top.values[:30]}),
]).round(3).to_csv(OUT / "importance_ngrams.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(sec.index, sec.values, color=["#c0392b" if v > 0 else "#2e86c1" for v in sec.values])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("weight  (right = pushes towards scam, left = towards legit)")
ax.set_title("Security features: what the SVM learned")
fig.tight_layout()
fig.savefig(OUT / "importance_security.png", dpi=150)
plt.close(fig)
print("\n=== Security feature weights (SVM trained on all data) ===")
print(sec[::-1].round(3).to_string())

print(f"\n{len(err)} wrong messages listed in errors.csv")
print(f"Saved everything to {OUT.relative_to(ROOT)}")
