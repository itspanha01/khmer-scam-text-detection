"""Shared model-building code: loading the data, the model recipe, and the CV folds.

Used by scripts/train_baselines.py, scripts/evaluate_best.py and (later) the Telegram bot,
so every place builds the model exactly the same way.
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler
from sklearn.svm import LinearSVC

from .features import SecurityFeatures
from .preprocess import preprocess

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
N_FOLDS = 5
MODELS = ["LogReg", "NaiveBayes", "SVM"]
EXPERIMENTS = {
    "A: real only": {"real"},
    "B: real + LLM": {"real", "llm"},
    "C: real + LLM + swaps": {"real", "llm", "swap"},
}


def load_data(verbose=True):
    """All messages (real + approved/pending LLM + slot swaps) with `raw` and `clean` text."""
    def read(name):
        return pd.read_csv(ROOT / "data" / name, encoding="utf-8-sig")

    real, llm, swaps = read("messages.csv"), read("synthetic_llm.csv"), read("synthetic.csv")
    llm = llm[llm.review_status != "rejected"]          # rejected LLM rows never train
    real["kind"], llm["kind"], swaps["kind"] = "real", "llm", "swap"
    cols = ["id", "text", "label", "template_id", "language", "kind"]
    for df in (llm, swaps):
        if "language" not in df:
            df["language"] = ""
    data = pd.concat([real, llm, swaps], ignore_index=True)[cols]

    # Clean every text once up front (khmer-nltk is slow). Keep the raw text for the
    # security features: they need to see real domains, not <URL>.
    if verbose:
        print(f"Preprocessing {len(data)} messages...", flush=True)
    t0 = time.time()
    data["raw"] = data.text.astype(str)
    data["clean"] = data.raw.map(preprocess)
    if verbose:
        print(f"  done in {time.time() - t0:.0f}s\n")
    return data


def make_model(model_name, use_security):
    # Character chunks of 2-5 letters: robust for Khmer, where word splitting is imperfect.
    text_part = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    parts = [("text", text_part, "clean")]
    if use_security:
        # log1p squashes big counts (length_chars ~ 1000) so they don't drown the rest;
        # MaxAbsScaler puts every feature in 0..1 and keeps them >= 0 (Naive Bayes needs that).
        sec_part = make_pipeline(SecurityFeatures(), FunctionTransformer(np.log1p), MaxAbsScaler())
        parts.append(("security", sec_part, "raw"))
    features = ColumnTransformer(parts)

    classifier = {
        "LogReg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "NaiveBayes": MultinomialNB(alpha=0.1),
        "SVM": LinearSVC(class_weight="balanced"),
    }[model_name]
    return Pipeline([("features", features), ("clf", classifier)])


def split_real(data):
    """(real rows with a fresh 0..n-1 index, synthetic rows)."""
    return data[data.kind == "real"].reset_index(drop=True), data[data.kind != "real"]


def make_folds(rows, n_folds=N_FOLDS, seed=SEED):
    """Grouped stratified folds: near-copies (same template_id) never sit on both sides."""
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(cv.split(rows, rows.label, groups=rows.template_id))


class ScamDetector:
    """The final model used by the Telegram bot: SVM + security features, plus a confidence score.

    The SVM only gives a score (> 0 means scam). To turn it into a percentage we fit a tiny
    logistic curve ("Platt scaling") on scores the SVM gave to messages it had NOT seen
    (grouped cross-validation), so the percentage is not over-confident.
    """

    def __init__(self, pipeline, platt, trained_on):
        self.pipeline, self.platt, self.trained_on = pipeline, platt, trained_on
        clf = pipeline.named_steps["clf"]
        n_text = len(pipeline.named_steps["features"].named_transformers_["text"].vocabulary_)
        self.security_weights = dict(zip(_feature_names(), clf.coef_.ravel()[n_text:]))

    def check(self, text):
        """-> dict(is_scam, confidence 0..1 for that verdict, scam_probability, reasons)."""
        from .features import security_features
        rows = pd.DataFrame({"raw": [text], "clean": [preprocess(text)]})
        score = float(self.pipeline.decision_function(rows)[0])
        p_scam = float(self.platt.predict_proba([[score]])[0, 1])
        is_scam = score > 0                    # the same cut-off as in the evaluation
        feats = security_features(text)
        reasons = [name for name, value in feats.items()
                   if value and self.security_weights.get(name, 0) > 0.3 and name != "length_chars"]
        return {"is_scam": is_scam, "confidence": p_scam if is_scam else 1 - p_scam,
                "scam_probability": p_scam, "score": score, "reasons": reasons}


def _feature_names():
    from .features import FEATURE_NAMES
    return FEATURE_NAMES


def train_final(data, verbose=True):
    """Train the bot's model on ALL messages (real + synthetic) and calibrate its confidence."""
    from sklearn.linear_model import LogisticRegression as _LR

    data = data.reset_index(drop=True)
    X, y = data[["raw", "clean"]], data.label.astype(int)
    # 1. honest scores for every message from models that didn't see it (or its template)
    oof = np.zeros(len(data))
    for train_idx, test_idx in make_folds(data):
        m = make_model("SVM", True).fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[test_idx] = m.decision_function(X.iloc[test_idx])
    platt = _LR().fit(oof.reshape(-1, 1), y)
    # 2. the real model, trained on everything
    pipeline = make_model("SVM", True).fit(X, y)
    trained_on = {"messages": len(data), "real": int((data.kind == "real").sum()),
                  "scams": int(y.sum()), "date": time.strftime("%Y-%m-%d")}
    if verbose:
        print(f"Trained on {trained_on}")
    return ScamDetector(pipeline, platt, trained_on)


def training_rows(train_real, test, synthetic_rows, kinds):
    """Real training rows + synthetic rows of the allowed kinds, minus any synthetic row whose
    template is in the test fold (otherwise the model would see a disguised test message)."""
    extra = synthetic_rows[synthetic_rows.kind.isin(kinds)]
    extra = extra[~extra.template_id.isin(set(test.template_id))]
    return pd.concat([train_real, extra])
