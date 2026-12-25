"""Train the final model for the Telegram bot and save it to models/scam_model.joblib.

Model = the best setup from the experiments: SVM + TF-IDF + the 10 security features, trained on
ALL messages (real + approved LLM + slot swaps), with a calibrated confidence score.
Re-run this whenever data/messages.csv changes. (models/ is not in git; it's rebuilt from the data.)

Run:  .venv\\Scripts\\python -X utf8 scripts\\train_final.py
"""
from pathlib import Path
import sys
import time

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scamdetect.modeling import load_data, train_final  # noqa: E402

detector = train_final(load_data())
out = ROOT / "models" / "scam_model.joblib"
out.parent.mkdir(exist_ok=True)
joblib.dump(detector, out)
print(f"Saved {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB)")

# quick sanity check + speed (the proposal promises a verdict in under 2 seconds)
for text in ["គណនីរបស់អ្នកនឹងត្រូវបានផ្អាកក្នុងរយៈពេល 12 ម៉ោង! https://go.upintele.shop",
             "Your Grab verification code is 2741. Never share this code with anyone.",
             "តារាងប្រាក់ខែ.exe"]:
    t0 = time.time()
    r = detector.check(text)
    print(f"  {'SCAM ' if r['is_scam'] else 'legit'} {r['confidence']:.0%}  {r['reasons']}  "
          f"({(time.time() - t0) * 1000:.0f} ms)  {text[:50]}")
