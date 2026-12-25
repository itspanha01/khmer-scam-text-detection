# Scam Text Detection for Khmer and Mixed-Language Messages

A machine learning model that detects scam messages in Khmer, English, mixed Khmer–English and
Chinese, and runs as a Telegram bot that explains *why* a message looks suspicious.

Most scam filters are built for English. Khmer is harder: it has no spaces between words, real
messages mix languages, and we found no public Khmer scam dataset, so we built one.

<p align="center"><img src="docs/images/telegram_test1.png" alt="The Telegram bot flags a fake ABA bank message as a likely scam and lists the warning signs" width="507"></p>

## Results

Mean over 5 grouped cross-validation folds, tested on 154 real messages (71 scam, 83 legitimate).
All rows use real + synthetic training data.

| Model | Precision | Recall | F1 |
|---|---|---|---|
| **Linear SVM, text + security features** | **0.957** | 0.859 | **0.903** |
| XLM-RoBERTa, text only | 0.823 | **0.874** | 0.845 |
| Linear SVM, text only | 0.819 | 0.793 | 0.800 |

- **Security features help most.** On real data alone they raise F1 by 0.17 to 0.27, depending on the model.
- **A small model with domain knowledge beat a large one** on a dataset of this size.
- All 18 combinations of model, features and training data are in [`docs/results_cv.csv`](docs/results_cv.csv).

## How it works

1. **Clean the text:** split Khmer words, normalize Khmer digits, replace links and phone numbers with tokens.
2. **Turn text into numbers:** character n-gram TF-IDF.
3. **Add 10 security features:** link count, shortened links, suspicious domain endings (`.top`, `.xyz`),
   look-alike domains, risky file types (`.exe`, `.apk`), urgency words, requests for codes or passwords,
   bank mentions, money amounts and message length.
4. **Classify:** a linear SVM, with a calibrated confidence percentage.

## Why the scores are fair

- **Real test data only.** Synthetic messages are used for training, never for testing.
- **No near-copies across folds.** Scammers reuse templates, so messages from the same template always stay
  on the same side of the split (`StratifiedGroupKFold`).
- **Reliable labels.** Two people labeled every message independently: 96.1% agreement, Cohen's kappa 0.922.

## Dataset

| File | Contents |
|---|---|
| `data/messages.csv` | 154 real messages, anonymized and double-labeled |
| `data/synthetic_llm.csv` | 150 LLM-written messages, training only |
| `data/synthetic.csv` | 388 variants with swapped links, amounts, banks and file names, training only |

Personal names and private phone numbers were replaced with `<NAME>` and `<PHONE>`. The original
screenshots are not published.

> **Warning:** the data contains real scam links. Do not open them.

## Run it

```
pip install -r requirements.txt

python -X utf8 scripts/train_baselines.py     # main results table
python -X utf8 scripts/train_final.py         # train and save models/scam_model.joblib
python -X utf8 scripts/evaluate_best.py       # confusion matrix, per-language scores, errors
python -X utf8 scripts/ablation_features.py   # remove one security feature at a time
python -X utf8 scripts/compare_xlmr.py        # SVM vs XLM-RoBERTa
```

Try the model in the terminal, without Telegram (run `train_final.py` first):

```
python -X utf8 bot/scam_bot.py --test "Your ABA account is locked. Verify now: https://aba-verify.top/login"
```

To run the Telegram bot, create one with @BotFather, set `TELEGRAM_BOT_TOKEN`, then run
`python -X utf8 bot/scam_bot.py`. The bot does not save messages.

## Where to look

| Path | Contents |
|---|---|
| [`Tutorial_Step_by_Step.ipynb`](Tutorial_Step_by_Step.ipynb) | The whole project in order, with explanations. Start here |
| [`Scam_text_detection_model_training.ipynb`](Scam_text_detection_model_training.ipynb) | Working notebook from building the model step by step |
| [`xlmr_colab.ipynb`](xlmr_colab.ipynb) | XLM-RoBERTa fine-tuning on Google Colab |
| [`report/Final_Report.pdf`](report/Final_Report.pdf) | Full report |
| `scamdetect/` | Preprocessing, security features and models |
| `scripts/` | Training, evaluation and data generation |
| `bot/` | Telegram bot |

## Limitations

- The dataset is small, so scores on new kinds of scams may be lower.
- Chinese is the weak spot: only 5 messages, and the model caught 1 of them.
- The bot reads text and file names, not text inside images or the files themselves.

## Team

Thai Sopanha and Serey Sovanvatana. Final project for ITM 390 Machine Learning,
American University of Phnom Penh, 2026.
