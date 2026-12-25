"""Telegram bot: forward it a suspicious message, it replies scam / legit with a confidence score.

Setup (once):
  1. In Telegram, talk to @BotFather -> /newbot -> copy the token it gives you.
  2. Put the token in a file called telegram_token.txt in the project folder (one line, nothing else).
     That file is in .gitignore, so it never goes to GitHub. NEVER share or commit the token.
  3. .venv\\Scripts\\python -X utf8 scripts\\train_final.py      (makes models/scam_model.joblib)

Run the bot (it works while this window stays open):
  .venv\\Scripts\\python -X utf8 bot\\scam_bot.py

Try it without Telegram:
  .venv\\Scripts\\python -X utf8 bot\\scam_bot.py --test              (type messages, empty line to quit)
  .venv\\Scripts\\python -X utf8 bot\\scam_bot.py --test "some text"

What it reads from a message: the text, or for a forwarded FILE the file name + caption (the same way
the files are written in our dataset), or a photo's caption. It cannot read text inside images.
Privacy: messages are only kept in memory to answer; nothing is saved to disk.
Uses only the Python standard library to talk to Telegram (long polling, no webhook/server needed).
"""
from pathlib import Path
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MODEL_PATH = ROOT / "models" / "scam_model.joblib"
TOKEN_PATH = ROOT / "telegram_token.txt"

from scamdetect.features import security_features   # noqa: E402  (needs ROOT on sys.path)

# Plain-language explanation for each security feature that can push towards "scam".
REASONS = {
    "risky_file_ext": ("ឯកសារប្រភេទគ្រោះថ្នាក់ (.exe .apk .rar .zip ...)",
                       "risky file type (.exe .apk .rar .zip ...)"),
    "suspicious_tld": ("តំណភ្ជាប់ទៅគេហទំព័រថោក ដែលអ្នកបោកប្រាស់ច្រើនប្រើ (.xyz .top .shop ...)",
                       "link to a cheap domain often used by scammers (.xyz .top .shop ...)"),
    "urgency_words": ("ពាក្យបង្ខំឲ្យប្រញាប់ (បន្ទាន់, ក្នុងរយៈពេល ... ម៉ោង)",
                      "pressure words (urgent, within ... hours)"),
    "money_amounts": ("និយាយពីចំនួនលុយ", "mentions money amounts"),
    "lookalike_domain": ("គេហទំព័រក្លែងក្លាយ ធ្វើត្រាប់តាមស្ថាប័នល្បី", "fake look-alike website of a known brand"),
    "asks_credentials": ("សុំលេខកូដ / ពាក្យសម្ងាត់ / PIN", "asks for a code / password / PIN"),
    "has_short_url": ("តំណភ្ជាប់ខ្លី លាក់អាសយដ្ឋានពិត", "shortened link hides the real address"),
}

WELCOME = (
    "សួស្តី! 👋 សូមបញ្ជូនបន្ត (Forward) ឬបិទភ្ជាប់សារដែលអ្នកសង្ស័យ ខ្ញុំនឹងប្រាប់ថាវាទំនងជាការបោកប្រាស់ ឬអត់។\n"
    "Hi! 👋 Forward or paste a suspicious message (text, or a file with its name) and I'll tell you "
    "if it looks like a scam.\n\n"
    "⚠️ នេះជាគម្រោងសិក្សា (AUPP ML project). It can be wrong: never send money, codes or passwords "
    "because of a message, even if I say it looks legit."
)


def load_detector():
    if not MODEL_PATH.exists():
        sys.exit(f"No model at {MODEL_PATH}. Run first:  .venv\\Scripts\\python -X utf8 scripts\\train_final.py")
    detector = joblib.load(MODEL_PATH)
    detector.check("warm up")          # loads the Khmer word splitter now, not on the first user
    return detector


def message_text(msg):
    """The text we can judge from a Telegram message, or '' if there is none."""
    parts = []
    if msg.get("document"):
        parts.append(msg["document"].get("file_name", ""))
    if msg.get("text"):
        parts.append(msg["text"])
    if msg.get("caption"):
        parts.append(msg["caption"])
    return "\n".join(p for p in parts if p).strip()


NO_TEXT_REPLY = ("ខ្ញុំអានបានតែអក្សរ ឬឈ្មោះឯកសារ។ I can only read text or a file name, "
                 "not pictures. Please paste the message text.")

NOT_A_FILE_REPLY = ("📝 នេះគ្រាន់តែជាអក្សរ មិនមែនឯកសារទេ។ This is only text that looks like a file name; "
                    "no file was attached, so there is nothing that can run on your phone.\n"
                    "If someone sent you a FILE, forward the file itself and I will check its name.")


def is_bare_file_name(msg, text):
    """True for a typed message like 'photo.exe' with no file attached.
    Our dataset writes forwarded files as their name, so the model would treat this text
    as if it were a real file. The bot knows better: it can see there is no document."""
    text = text.strip()
    one_word = text and not re.search(r"\s", text)
    return not msg.get("document") and one_word and security_features(text)["risky_file_ext"] == 1


def verdict(detector, text, has_file=True):
    r = detector.check(text)
    pct = min(r["confidence"], 0.99)
    # Only call it a virus FILE when a file was really attached (or in --test mode).
    risky_file = "risky_file_ext" in r["reasons"] and has_file
    if r["is_scam"] and risky_file:
        # A dangerous file is a malware threat: the advice is "don't open it", not "don't pay".
        head = f"🦠 អាចជាមេរោគ · Possible VIRUS / malware file ({pct:.0%} sure)"
        advice = ("កុំបើក ឬដំណើរការឯកសារនេះ (ជាពិសេសលើកុំព្យូទ័រ) លុបវាចោល។\n"
                  "Don't open or run this file (especially on a computer). Delete it.\n"
                  "Scammers name viruses like salary lists, tax notices or photos so you open them.")
    elif r["is_scam"]:
        head = f"🚨 ទំនងជាការបោកប្រាស់ · Likely SCAM ({pct:.0%} sure)"
        advice = "កុំចុចតំណភ្ជាប់ កុំបើកឯកសារ កុំផ្ញើលុយ ឬលេខកូដ។\nDon't click links, open files, or send money/codes."
    else:
        head = f"✅ មើលទៅធម្មតា · Looks legit ({pct:.0%} sure)"
        advice = "ប៉ុន្តែនៅតែប្រុងប្រយ័ត្ន។ But stay careful: check with the bank/company directly if unsure."
        if risky_file:
            advice = ("⚠️ ប្រភេទឯកសារនេះអាចផ្ទុកមេរោគ។ បើកតែពេលអ្នកស្គាល់អ្នកផ្ញើ ហើយរំពឹងថានឹងទទួលវា។\n"
                      "This file type can carry viruses. Open it only if you know the sender and expected it.")
    if pct < 0.65:
        head += "\n🤔 មិនច្បាស់ · Not sure: be extra careful."
    lines = [head]
    if r["reasons"]:
        lines.append("\nសញ្ញាព្រមាន · Warning signs:")
        lines += [f"• {REASONS[k][0]}\n  {REASONS[k][1]}" for k in r["reasons"] if k in REASONS]
    lines.append("\n" + advice)
    return "\n".join(lines), r


# --- Telegram (Bot API over HTTPS, standard library only) --------------------------------

class Telegram:
    def __init__(self, token):
        self.base = f"https://api.telegram.org/bot{token}/"

    def call(self, method, timeout=40, **params):
        data = urllib.parse.urlencode(params).encode()
        with urllib.request.urlopen(self.base + method, data=data, timeout=timeout) as resp:
            out = json.load(resp)
        if not out.get("ok"):
            raise RuntimeError(out.get("description", "Telegram error"))
        return out["result"]

    def send(self, chat_id, text, reply_to=None):
        params = {"chat_id": chat_id, "text": text}
        if reply_to:
            params["reply_to_message_id"] = reply_to
        self.call("sendMessage", **params)


def read_token():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token and TOKEN_PATH.exists():
        token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    if not token:
        sys.exit(f"No bot token. Put it in {TOKEN_PATH.name} (one line) or set TELEGRAM_BOT_TOKEN.")
    return token


def run_bot():
    detector = load_detector()
    tg = Telegram(read_token())
    me = tg.call("getMe")
    print(f"Bot @{me['username']} is running. Press Ctrl+C to stop.")
    offset = None
    answered_albums = []        # media_group_ids we already replied to (only the last 200)
    while True:
        try:
            params = {"timeout": 30, "allowed_updates": json.dumps(["message"])}
            if offset is not None:
                params["offset"] = offset
            updates = tg.call("getUpdates", **params)
        except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as e:
            print(f"  connection problem ({e}), retrying in 5 s")
            time.sleep(5)
            continue
        # An album (e.g. 4 photos sent together) arrives as 4 separate messages that share
        # one "media_group_id". Join them into ONE message so we answer only once.
        messages, albums = [], {}
        for update in updates:
            offset = update["update_id"] + 1
            msg = update.get("message")
            if not msg:
                continue
            group = msg.get("media_group_id")
            if group is None:
                messages.append(msg)
            elif group in answered_albums:
                continue                    # rest of an album we already answered
            elif group in albums:
                first = albums[group]       # add this item's caption / file name to the first one
                first["_extra"] = "\n".join(p for p in (first.get("_extra", ""), message_text(msg)) if p)
                if msg.get("document"):
                    first["_has_file"] = True
            else:
                albums[group] = msg
                messages.append(msg)
                answered_albums.append(group)
                del answered_albums[:-200]

        for msg in messages:
            chat, mid = msg["chat"]["id"], msg["message_id"]
            text = "\n".join(p for p in (message_text(msg), msg.get("_extra", "")) if p)
            has_file = bool(msg.get("document") or msg.get("_has_file"))
            try:
                if text.startswith(("/start", "/help")):
                    tg.send(chat, WELCOME)
                elif not text:
                    tg.send(chat, NO_TEXT_REPLY, mid)
                elif is_bare_file_name(msg, text):
                    tg.send(chat, NOT_A_FILE_REPLY, mid)
                else:
                    t0 = time.time()
                    reply, r = verdict(detector, text, has_file)
                    tg.send(chat, reply, mid)
                    # log the verdict only, never the message itself (privacy)
                    print(f"  {'SCAM ' if r['is_scam'] else 'legit'} {r['confidence']:.0%} "
                          f"in {(time.time() - t0) * 1000:.0f} ms")
            except (urllib.error.URLError, RuntimeError, OSError) as e:
                print(f"  could not reply ({e})")


def run_test(args):
    detector = load_detector()
    texts = [" ".join(args)] if args else iter(lambda: input("\nmessage> "), "")
    for text in texts:
        t0 = time.time()
        reply, _ = verdict(detector, text.replace("\\n", "\n"))
        print(reply + f"\n({(time.time() - t0) * 1000:.0f} ms)")


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_test([a for a in sys.argv[1:] if a != "--test"])
    else:
        run_bot()
