# Tokenizer playground

Flask backend + single-page frontend for the `BasicTokenizer` from the notebook (GPT-2 style byte-level BPE).

## Run locally

    python -m venv env
    env\Scripts\activate          (Mac/Linux: source env/bin/activate)
    pip install -r requirements.txt
    python app.py                 # open http://127.0.0.1:5000

Running `python app.py` enables the "Model" panel (train your own tokenizers). Hosted runs do not (see below).

## Models

The regex toggle switches between two separate tokenizers, because plain BPE and regex-split BPE learn different merges.
On start the server loads `tokenizer_model_regex.json` and `tokenizer_model_basic.json` (both written by the notebook's save cell).
If a file is missing, that model is trained on `training_text.txt` at startup with a vocabulary of 300 (256 bytes + 44 merges, plus 1 special token).

## API

- `GET  /api/info`
- `POST /api/tokenize {text, allow_special, regex}`
- `POST /api/decode   {ids, regex}`
- `POST /api/train    {text, vocab_size}`  (only when ENABLE_TRAINING=1)

## Hosting

Any host that runs a Python web service works (Render, Railway, Fly.io, PythonAnywhere, ...). Check the host's current docs and plan limits.

1. Put this folder in a GitHub repo. Include `training_text.txt` and `training_text_b.txt`. Optionally include your two `tokenizer_model_*.json` files so the site uses your notebook's models and starts instantly.
2. Create a web service from the repo:
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app --preload --workers 2 --timeout 60 --bind 0.0.0.0:$PORT`
   - Python 3.11 or newer.
   (The `Procfile` has the same command for hosts that read it.)
3. Do NOT set `ENABLE_TRAINING`. Training replaces the models for every visitor, so on a public site it stays off and the Model panel is hidden.

Built-in limits: 10,000 characters per tokenize request, 5,000 ids per decode, 256 KB request bodies.
Some hosts put idle free services to sleep, so the first visit after a while can be slow.
