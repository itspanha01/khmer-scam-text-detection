"""Export the exact cross-validation folds for the XLM-R notebook (Google Colab).

Writes data/xlmr_folds.csv: every message (real + approved LLM + slot swaps) with
  fold = 0..4 for real messages (the fold in which it is the TEST message), -1 for synthetic.
The notebook rebuilds each training set the same way scamdetect/modeling.py does:
  real rows of the other folds + synthetic rows whose template_id is not in the test fold.
So XLM-R and the classic models are tested on exactly the same messages.

Run:  .venv\\Scripts\\python -X utf8 scripts\\export_folds.py
Then upload data/xlmr_folds.csv in the notebook xlmr_colab.ipynb.
"""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scamdetect.modeling import load_data, make_folds, split_real  # noqa: E402

data = load_data(verbose=False)          # rejected LLM rows are already dropped here
real, synthetic = split_real(data)
real["fold"] = -1
for k, (_, test_idx) in enumerate(make_folds(real)):
    real.loc[test_idx, "fold"] = k
synthetic = synthetic.assign(fold=-1)

out = pd.concat([real, synthetic], ignore_index=True)
out = out[["id", "text", "label", "language", "kind", "template_id", "fold"]]
path = ROOT / "data" / "xlmr_folds.csv"
out.to_csv(path, index=False, encoding="utf-8-sig")
print(f"Saved {path.relative_to(ROOT)}: {len(out)} rows "
      f"({(out.kind == 'real').sum()} real in 5 folds, {(out.kind != 'real').sum()} synthetic)")
print(out[out.kind == "real"].groupby("fold").label.agg(["count", "sum"]).rename(columns={"sum": "scams"}))
