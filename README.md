# Khmer Scam Text Detection

A machine learning model that spots scam messages written in Khmer, English or a mix of both. It runs as a Telegram bot: forward a message, and it tells you whether it looks like a scam and why.

**Result:** F1 score of 0.903 on 154 real messages. It caught 61 of 71 scams, with 3 false alarms on 83 legitimate messages.

<p align="center"><img src="docs/images/telegram_test1.png" alt="The Telegram bot flags a fake ABA bank message as a likely scam and lists the warning signs" width="507"></p>

## Why we built it

Most scam filters are made for English. Khmer has no spaces between words, and everyday messages often mix Khmer and English. We didn't find a public Khmer scam dataset, so we collected and labeled our own.

## Results

| Model | Precision | Recall | F1 |
|---|---|---|---|
| **Linear SVM, text + security features (final model)** | **0.957** | 0.859 | **0.903** |
| XLM-RoBERTa, text only | 0.823 | **0.874** | 0.845 |
| Linear SVM, text only | 0.819 | 0.793 | 0.800 |

These are averages over 5 cross-validation folds. All three models were trained on real and synthetic messages and tested on real ones only.

- **Security features made the biggest difference.** With real training data only, they raised F1 by 0.17 to 0.27, depending on the model.
- **XLM-RoBERTa was better at reading text alone,** but it scored below the much smaller SVM once the SVM had security features. We didn't test XLM-RoBERTa with those features.

<p align="center"><img src="docs/eval/xlmr_comparison.png" alt="Bar chart of F1 scores: the SVM with security features scores highest with both real-only and real plus synthetic training data" width="600"></p>

The scores for all 18 combinations of classic model, features and training data are in [`docs/results_cv.csv`](docs/results_cv.csv).

## How it works

1. **Clean the text.** Split Khmer into words, convert Khmer digits, and replace links and phone numbers with placeholders.
2. **Turn it into numbers.** TF-IDF scores short pieces of text, 2 to 5 characters long.
3. **Add 10 security features.** These are warning signs taken from the original message:
   - **Links:** number of links, shortened links, suspicious endings (`.top`, `.xyz`), fake look-alike websites
   - **Files:** risky types such as `.exe` and `.apk`
   - **Wording:** urgency, requests for codes or passwords, bank names, money amounts, message length
4. **Classify.** A linear SVM decides, and the bot shows a confidence percentage.

## How we tested it fairly

- **Real messages only:** synthetic messages were never used for testing.
- **No near-copies:** scammers reuse templates, so messages from the same template never appear in both training and testing.
- **Checked labels:** two people labeled every message separately and agreed on 96.1% of them (Cohen's kappa 0.922).

## Run it yourself

Tested with Python 3.13 on Windows.

```
git clone https://github.com/itspanha01/khmer-scam-text-detection.git
cd khmer-scam-text-detection
pip install -r requirements.txt
```

Train the model, then try it on a message:

```
python -X utf8 scripts/train_final.py
python -X utf8 bot/scam_bot.py --test "Your ABA account is locked. Verify now: https://aba-verify.top/login"
```

Reproduce the experiments:

```
python -X utf8 scripts/train_baselines.py     # compare the 18 combinations
python -X utf8 scripts/evaluate_best.py       # confusion matrix, scores per language, mistakes
python -X utf8 scripts/ablation_features.py   # remove one security feature at a time
python -X utf8 scripts/compare_xlmr.py        # SVM vs saved XLM-RoBERTa predictions
```

**Telegram bot:** create a bot with @BotFather, set its token as the `TELEGRAM_BOT_TOKEN` environment variable, and run `python -X utf8 bot/scam_bot.py`. The bot does not save messages.

## Data

| File | Messages | Used for |
|---|---|---|
| [`data/messages.csv`](data/messages.csv) | 154 real (71 scam, 83 legitimate) | Training and testing |
| [`data/synthetic_llm.csv`](data/synthetic_llm.csv) | 150 written by an LLM, 146 approved after review | Training only |
| [`data/synthetic.csv`](data/synthetic.csv) | 388 variants with details such as links, banks and amounts swapped | Training only |

Personal names and private phone numbers were replaced with `<NAME>` and `<PHONE>`. The original screenshots are not published.

> [!WARNING]
> The data contains real scam links. Do not open them.

## Limitations

- **Small dataset:** 154 messages is not much, and 40 of the 71 scams are malicious files. Other scam types have few examples.
- **Scores may be optimistic:** we designed the features and chose the model using the same 154 messages. Expect lower scores on new kinds of scams.
- **Chinese is weak:** the final model caught only 1 of 5 Chinese scam messages.
- **Text only:** the bot reads messages and file names. It doesn't scan files or read text inside images.

## Explore the project

| Path | What's there |
|---|---|
| [`Tutorial_Step_by_Step.ipynb`](Tutorial_Step_by_Step.ipynb) | **Start here:** the whole project, explained in order |
| [`report/Final_Report.pdf`](report/Final_Report.pdf) | Full report |
| [`Scam_text_detection_model_training.ipynb`](Scam_text_detection_model_training.ipynb) | Working notebook from building the model |
| [`xlmr_colab.ipynb`](xlmr_colab.ipynb) | XLM-RoBERTa training on Google Colab |
| [`scamdetect/`](scamdetect) | Text cleaning, security features and models |
| [`scripts/`](scripts) | Training, evaluation and synthetic data |
| [`bot/`](bot) | Telegram bot |

## Team

Thai Sopanha and Serey Sovanvatana. Final project for ITM 390 Machine Learning, American University of Phnom Penh, 2026.
