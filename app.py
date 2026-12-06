import os
from flask import Flask, jsonify, request, send_from_directory

from tokenizer import BasicTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_TEXT_PATH = os.path.join(HERE, "training_text.txt")      # text A
TRAIN_TEXT_B_PATH = os.path.join(HERE, "training_text_b.txt")  # text B
DEFAULT_VOCAB = 300  # vocabulary size used when no model file exists (256 bytes + 44 merges)
# written by the notebook's save cell; if a file is missing that model is trained on startup
MODEL_PATHS = {
  "regex": os.path.join(HERE, "tokenizer_model_regex.json"),
  "basic": os.path.join(HERE, "tokenizer_model_basic.json"),
}
EOT = "<|endoftext|>"

# limits so a public deployment can't be used to hog the server
MAX_TEXT_CHARS = 10_000
MAX_IDS = 5_000
MAX_TRAIN_CHARS = 50_000
MAX_VOCAB = int(os.environ.get("MAX_VOCAB", 1000))  # raise locally if you want bigger vocabularies

app = Flask(__name__, static_folder=os.path.join(HERE, "static"))
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024  # request body limit

MODELS = {}
SOURCES = {}  # where each model came from, shown in the page

def build_models():
  with open(TRAIN_TEXT_PATH, encoding="utf-8") as f:
    train_text = f.read()
  for name in ("regex", "basic"):
    t = BasicTokenizer(regex=(name == "regex"))
    if os.path.exists(MODEL_PATHS[name]):
      t.load(MODEL_PATHS[name])
      SOURCES[name] = f"loaded from {os.path.basename(MODEL_PATHS[name])}"
    else:
      t.train(train_text, DEFAULT_VOCAB)
      t.register_special_tokens({EOT: DEFAULT_VOCAB})
      SOURCES[name] = "trained at startup on training_text.txt (no model file found)"
    MODELS[name] = t
    print(f"[{name}] {SOURCES[name]}")

def training_enabled():
  # training replaces the models for everybody, so it is off unless ENABLE_TRAINING=1
  return os.environ.get("ENABLE_TRAINING") == "1"

def model_info(t):
  return {"vocab_size": len(t.vocab), "num_merges": len(t.merges), "special_tokens": t.special_tokens}

def info():
  return {"training_enabled": training_enabled(), "max_vocab": MAX_VOCAB, "max_train_chars": MAX_TRAIN_CHARS, "models": {name: {**model_info(t), "source": SOURCES[name]} for name, t in MODELS.items()}}

def pick(data):
  # the regex and basic tokenizers learn different merges, so ids only make sense with their own model
  return MODELS["regex" if data.get("regex", True) else "basic"]

def show(b):
  # printable text for a token, or \xNN escapes when its bytes are not valid utf-8 alone
  try:
    return b.decode("utf-8"), True
  except UnicodeDecodeError:
    return "".join(f"\\x{x:02x}" for x in b), False

def describe(tok, parents, idx):
  b = tok.vocab[idx]
  text, valid = show(b)
  piece = {"id": idx, "text": text, "valid": valid, "hex": b.hex(" ")}
  if idx in tok.special_tokens.values():
    piece["kind"] = "special"
  elif idx < 256:
    piece["kind"] = "byte"
  else:
    piece["kind"] = "merge"
    piece["parts"] = [{"id": p, "text": show(tok.vocab[p])[0]} for p in parents[idx]]
  return piece

def error(message, status=400):
  return jsonify({"error": message}), status

@app.get("/")
def index():
  return send_from_directory(app.static_folder, "index.html")

@app.get("/api/info")
def get_info():
  return jsonify(info())

@app.post("/api/tokenize")
def tokenize():
  data = request.get_json(silent=True) or {}
  text = data.get("text", "")
  if not isinstance(text, str):
    return error("text must be a string.")
  if len(text) > MAX_TEXT_CHARS:
    return error(f"Text is limited to {MAX_TEXT_CHARS:,} characters.", 413)
  try:
    n_bytes = len(text.encode("utf-8"))
  except UnicodeEncodeError:
    return error("That text contains characters that can't be encoded as UTF-8.")
  tok = pick(data)
  ids = tok.encode(text, allow_special=bool(data.get("allow_special")))
  parents = {idx: pair for pair, idx in tok.merges.items()}
  return jsonify({
    "ids": ids,
    "tokens": [describe(tok, parents, i) for i in ids],
    "stats": {
      "chars": len(text),
      "bytes": n_bytes,
      "tokens": len(ids),
      "ratio": round(n_bytes / len(ids), 2) if ids else None,
    },
  })

@app.post("/api/decode")
def decode():
  data = request.get_json(silent=True) or {}
  ids = data.get("ids", [])
  tok = pick(data)
  if not isinstance(ids, list) or len(ids) > MAX_IDS:
    return error(f"Send a list of at most {MAX_IDS:,} ids.")
  if not all(isinstance(i, int) and not isinstance(i, bool) and i in tok.vocab for i in ids):
    return error(f"ids must be integers between 0 and {len(tok.vocab) - 1}.")
  return jsonify({"text": tok.decode(ids)})

@app.get("/api/training-texts")
def training_texts():
  # the two preset texts shown in the training panel (only needed when training is on)
  if not training_enabled():
    return error("Training is turned off on this server.", 403)
  out = {}
  for key, path in (("a", TRAIN_TEXT_PATH), ("b", TRAIN_TEXT_B_PATH)):
    with open(path, encoding="utf-8") as f:
      out[key] = f.read()
  return jsonify(out)

@app.post("/api/train")
def train():
  if not training_enabled():
    return error("Training is turned off on this server.", 403)
  data = request.get_json(silent=True) or {}
  text = data.get("text", "")
  try:
    vocab_size = int(data.get("vocab_size", DEFAULT_VOCAB))
  except (TypeError, ValueError):
    return error("Vocab size must be a number.")
  if not isinstance(text, str) or len(text) < 2:
    return error("Add some training text first.")
  if len(text) > MAX_TRAIN_CHARS:
    return error(f"Training text is limited to {MAX_TRAIN_CHARS:,} characters here.")
  if not 256 <= vocab_size <= MAX_VOCAB:
    return error(f"Vocab size must be between 256 and {MAX_VOCAB}.")
  new = {}
  for name in ("regex", "basic"):  # train both so the regex toggle compares like with like
    t = BasicTokenizer(regex=(name == "regex"))
    t.train(text, vocab_size)
    t.register_special_tokens({EOT: len(t.vocab)})
    new[name] = t
  MODELS.update(new)
  for name in new:
    SOURCES[name] = "trained in the playground (in memory only)"
  return jsonify(info())

build_models()

if __name__ == "__main__":
  # local run: training is allowed. A hosted run (gunicorn) never reaches this block.
  os.environ.setdefault("ENABLE_TRAINING", "1")
  app.run(debug=True, port=int(os.environ.get("PORT", 5000)))
