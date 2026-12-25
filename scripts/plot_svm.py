"""Draw two SVM pictures for the slides.

1. docs/eval/svm_toy.png      - a clean 2D illustration (made-up points), like Figure 4.1.
2. docs/eval/svm_real_2d.png  - our 154 real messages, squashed from ~18,010 numbers
                                down to 2 so they can be drawn.

Run from the project folder:
    .venv\\Scripts\\python -X utf8 scripts\\plot_svm.py
    .venv\\Scripts\\python -X utf8 scripts\\plot_svm.py --toy-only   (no project data needed)
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")  # save to file, no window needed
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "eval"

LEGIT_COLOR, SCAM_COLOR = "#1D9E75", "#D85A30"


def draw_svm(ax, X, y, clf, title, xlabel, ylabel):
    """Points, the boundary (score = 0), the two margin edges (score = -1, +1) and support vectors."""
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c=LEGIT_COLOR, marker="o", s=45, label="Legit message")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c=SCAM_COLOR, marker="s", s=45, label="Scam message")

    # Score every point of a fine grid, then draw the lines where the score is -1, 0 and +1.
    pad_x = (X[:, 0].max() - X[:, 0].min()) * 0.08
    pad_y = (X[:, 1].max() - X[:, 1].min()) * 0.08
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - pad_x, X[:, 0].max() + pad_x, 300),
        np.linspace(X[:, 1].min() - pad_y, X[:, 1].max() + pad_y, 300),
    )
    zz = clf.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=[zz.min(), 0, zz.max()], colors=[LEGIT_COLOR, SCAM_COLOR], alpha=0.07)
    ax.contour(xx, yy, zz, levels=[-1, 0, 1], colors="black",
               linestyles=["--", "-", "--"], linewidths=[1, 2, 1])

    sv = clf.support_vectors_
    ax.scatter(sv[:, 0], sv[:, 1], s=320, facecolors="none", edgecolors="black",
               linewidths=2, label="Support vector")

    # Legend entries for the lines (contour lines don't add themselves to the legend)
    ax.plot([], [], "k-", lw=2, label="Boundary (score = 0)")
    ax.plot([], [], "k--", lw=1, label="Edge of the widest gap")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    # Legend under the plot, so it never covers the points or the lines
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8, frameon=False)


def toy_plot():
    """Made-up, cleanly separated points: shows the idea of the SVM."""
    X, y = make_blobs(n_samples=40, centers=[[2, 2], [6, 6]], cluster_std=1.0, random_state=232)
    clf = SVC(kernel="linear", C=1000).fit(X, y)  # large C = "hard" margin, as in the textbook picture
    fig, ax = plt.subplots(figsize=(7, 5.5))
    draw_svm(ax, X, y, clf, "Linear SVM: the boundary with the widest gap",
             "Feature 1", "Feature 2")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    path = OUT / "svm_toy.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def real_plot():
    """Our 154 real messages. The model really uses ~18,010 numbers per message; TruncatedSVD
    squashes them to the 2 directions that keep the most information, so they can be drawn.
    The SVM here is re-trained on those 2 numbers only, so it is an ILLUSTRATION of our data,
    not the exact boundary of the bot's model (which lives in ~18,010 dimensions)."""
    sys.path.insert(0, str(ROOT))
    from sklearn.decomposition import TruncatedSVD
    from scamdetect.modeling import load_data, make_model

    data = load_data()
    real = data[data.kind == "real"].reset_index(drop=True)
    y = real.label.astype(int).values

    # The exact same features as the real model: TF-IDF + the 10 security signs.
    features = make_model("SVM", True).named_steps["features"]
    X_full = features.fit_transform(real[["raw", "clean"]])
    print(f"Each message has {X_full.shape[1]:,} numbers; squashing to 2 for the picture.")

    X2 = TruncatedSVD(n_components=2, random_state=42).fit_transform(X_full)
    clf = SVC(kernel="linear", C=1.0, class_weight="balanced").fit(X2, y)
    acc = (clf.predict(X2) == y).mean()

    fig, ax = plt.subplots(figsize=(7, 5.5))
    draw_svm(ax, X2, y, clf, f"Our {len(real)} real messages, squashed to 2 dimensions",
             "Direction 1 (TruncatedSVD)", "Direction 2 (TruncatedSVD)")
    fig.text(0.5, 0.01, f"Illustration only: with just 2 of {X_full.shape[1]:,} numbers, "
             f"{acc:.0%} of messages land on the correct side.\n"
             "The real model uses all of them (F1 0.903 in 5-fold cross-validation).",
             ha="center", va="bottom", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = OUT / "svm_real_2d.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    toy_plot()
    if "--toy-only" not in sys.argv:
        real_plot()