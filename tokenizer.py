import json
import regex as re

# the GPT-2 split pattern: contractions, letters, numbers, punctuation, whitespace
GPT2_SPLIT_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class BasicTokenizer():
  def __init__(self, regex=False):
    self.merges = {}            # (int, int) -> int
    self.special_tokens = {}    # str -> int, e.g. {'<|endoftext|>': 512}
    self.pattern = GPT2_SPLIT_PATTERN if regex else None
    self.compiled_pattern = re.compile(self.pattern) if regex else None
    self.vocab = self._build_vocab()

  def _build_vocab(self):
    vocab = {idx: bytes([idx]) for idx in range(256)}
    for (p0, p1), idx in self.merges.items():
      vocab[idx] = vocab[p0] + vocab[p1]
    for special, idx in self.special_tokens.items():
      vocab[idx] = special.encode("utf-8")
    return vocab

  def _split(self, text):
    # without regex the whole text is one chunk, so merges can cross word boundaries
    if self.compiled_pattern is None:
      return [text]
    return re.findall(self.compiled_pattern, text)

  def get_pairs(self, ids, counts=None):
    # pass counts in to accumulate stats over many chunks
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]): # Pythonic way to iterate consecutive elements
      counts[pair] = counts.get(pair, 0) + 1
    return counts

  @staticmethod
  def merge(tokens, pair, newToken_idx):
    new_tokens = []
    i = 0
    while i < len(tokens):
      if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
        new_tokens.append(newToken_idx)
        i += 2
      else:
        new_tokens.append(tokens[i])
        i += 1
    return new_tokens

  def train(self, text, vocab_size, verbose=False):
    assert vocab_size >= 256
    no_merges = vocab_size - 256
    chunks = [list(chunk.encode("utf-8")) for chunk in self._split(text)]
    merges = {}
    vocab = {idx: bytes([idx]) for idx in range(256)}
    for i in range(no_merges):
      pairs = {}
      for chunk_ids in chunks:
        self.get_pairs(chunk_ids, pairs)
      if not pairs:
        break # every chunk is a single token already
      best_pair = max(pairs, key=pairs.get)
      newToken_idx = 256 + i
      chunks = [self.merge(chunk_ids, best_pair, newToken_idx) for chunk_ids in chunks]
      merges[best_pair] = newToken_idx
      vocab[newToken_idx] = vocab[best_pair[0]] + vocab[best_pair[1]]
      if verbose:
        print(f"merge {i+1}/{no_merges}: {best_pair} -> {newToken_idx} ({vocab[newToken_idx]}) had {pairs[best_pair]} occurrences")
    self.merges = merges
    self.special_tokens = {} # old special ids could now collide with merges
    self.vocab = self._build_vocab()

  def register_special_tokens(self, special_tokens):
    # call after train(), ids must not collide with bytes or merges
    taken = set(range(256)) | set(self.merges.values())
    for special, idx in special_tokens.items():
      assert idx not in taken, f"id {idx} for {special} is already used"
    self.special_tokens = dict(special_tokens)
    self.vocab = self._build_vocab()

  def decode(self, ids):
    tokens = b"".join(self.vocab[id] for id in ids)
    text = tokens.decode("utf-8", errors="replace")
    return text

  def _encode_chunk(self, text):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
      pairs = self.get_pairs(ids)
      pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
      if pair not in self.merges:
        break # nothing else can be merged
      ids = self.merge(ids, pair, self.merges[pair])
    return ids

  def encode(self, text, allow_special=False):
    if allow_special and self.special_tokens:
      # longest first so overlapping specials resolve sensibly
      specials = sorted(self.special_tokens, key=len, reverse=True)
      parts = re.split("(" + "|".join(re.escape(s) for s in specials) + ")", text)
    else:
      parts = [text]
    ids = []
    for part in parts:
      if allow_special and part in self.special_tokens:
        ids.append(self.special_tokens[part])
      else:
        for chunk in self._split(part):
          ids.extend(self._encode_chunk(chunk))
    return ids

  def save(self, path):
    model = {
      "regex": self.pattern is not None,
      "merges": [[p0, p1, idx] for (p0, p1), idx in self.merges.items()],
      "special_tokens": self.special_tokens,
    }
    with open(path, "w", encoding="utf-8") as f:
      json.dump(model, f, indent=2)

  def load(self, path):
    with open(path, "r", encoding="utf-8") as f:
      model = json.load(f)
    self.pattern = GPT2_SPLIT_PATTERN if model["regex"] else None
    self.compiled_pattern = re.compile(self.pattern) if model["regex"] else None
    self.merges = {(p0, p1): idx for p0, p1, idx in model["merges"]}
    self.special_tokens = model["special_tokens"]
    self.vocab = self._build_vocab()
