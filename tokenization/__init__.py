"""
tokenization/__init__.py
========================
Byte-Pair Encoding (BPE) Tokenizer — implemented from scratch.

Mirrors the approach used in GPT-2 / GPT-4 tokenizers:
1. Pre-tokenize text into words
2. Represent each word as a sequence of characters + </w> end-of-word marker
3. Iteratively merge the most frequent byte pair
4. Encode / decode using the learned merge rules
"""

import re
import json
from collections import Counter, defaultdict
from pathlib import Path


class BPETokenizer:
    """
    Minimal BPE tokenizer trained from scratch on a text corpus.

    Attributes
    ----------
    vocab       : token → id
    merges      : ordered list of merge rules (pair → merged_token)
    """

    PAD   = "<pad>"
    UNK   = "<unk>"
    BOS   = "<bos>"
    EOS   = "<eos>"
    SPECIAL_TOKENS = [PAD, UNK, BOS, EOS]

    def __init__(self, vocab_size: int = 500):
        self.vocab_size = vocab_size
        self.vocab: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.merges: list[tuple[str, str]] = []
        self._bpe_ranks: dict[tuple[str, str], int] = {}

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _pre_tokenize(self, text: str) -> list[str]:
        """Split text into words using a GPT-2-style regex."""
        pattern = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?[^\s\w]+|\s+"""
        return re.findall(pattern, text.lower())

    def _word_to_chars(self, word: str) -> tuple[str, ...]:
        """Convert a word to a tuple of characters with end-of-word marker."""
        chars = list(word)
        if chars:
            chars[-1] = chars[-1] + "</w>"
        return tuple(chars)

    def _get_vocab_freq(self, corpus: list[str]) -> dict[tuple[str, ...], int]:
        """Count how often each character-sequence (word representation) appears."""
        freq: dict[tuple[str, ...], int] = Counter()
        for text in corpus:
            for word in self._pre_tokenize(text):
                freq[self._word_to_chars(word)] += 1
        return freq

    def _get_pair_stats(self, vocab_freq: dict) -> Counter:
        pairs: Counter = Counter()
        for word, freq in vocab_freq.items():
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += freq
        return pairs

    def _merge_pair(self, pair: tuple[str, str], vocab_freq: dict) -> dict:
        new_vocab: dict[tuple[str, ...], int] = {}
        bigram = " ".join(pair)
        replacement = "".join(pair)
        for word, freq in vocab_freq.items():
            word_str = " ".join(word)
            word_str = word_str.replace(bigram, replacement)
            new_word = tuple(word_str.split())
            new_vocab[new_word] = freq
        return new_vocab

    def train(self, corpus: list[str]) -> "BPETokenizer":
        """Learn BPE merge rules from a list of text documents."""
        print(f"[tokenizer] Training BPE on {len(corpus)} documents …")

        vocab_freq = self._get_vocab_freq(corpus)

        # Seed vocabulary with all unique characters
        char_vocab: set[str] = set()
        for word in vocab_freq:
            char_vocab.update(word)

        all_tokens = list(self.SPECIAL_TOKENS) + sorted(char_vocab)
        self.vocab = {tok: i for i, tok in enumerate(all_tokens)}
        self.id_to_token = {i: tok for tok, i in self.vocab.items()}

        n_merges = self.vocab_size - len(self.vocab)
        for step in range(max(n_merges, 0)):
            pairs = self._get_pair_stats(vocab_freq)
            if not pairs:
                break
            best_pair = max(pairs, key=pairs.get)
            vocab_freq = self._merge_pair(best_pair, vocab_freq)
            merged = "".join(best_pair)
            if merged not in self.vocab:
                new_id = len(self.vocab)
                self.vocab[merged] = new_id
                self.id_to_token[new_id] = merged
            self.merges.append(best_pair)
            self._bpe_ranks[best_pair] = step

        print(f"[tokenizer] Vocabulary size: {len(self.vocab)}")
        return self

    # ------------------------------------------------------------------
    # Encoding / Decoding
    # ------------------------------------------------------------------

    def _bpe(self, word: str) -> list[str]:
        """Apply learned BPE merges to a single word."""
        chars = list(self._word_to_chars(word))
        if len(chars) == 1:
            return chars

        while True:
            pairs = [(chars[i], chars[i + 1]) for i in range(len(chars) - 1)]
            eligible = [(p, self._bpe_ranks[p]) for p in pairs if p in self._bpe_ranks]
            if not eligible:
                break
            best_pair = min(eligible, key=lambda x: x[1])[0]
            merged = "".join(best_pair)
            new_chars = []
            i = 0
            while i < len(chars):
                if i < len(chars) - 1 and (chars[i], chars[i + 1]) == best_pair:
                    new_chars.append(merged)
                    i += 2
                else:
                    new_chars.append(chars[i])
                    i += 1
            chars = new_chars
        return chars

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        tokens: list[int] = []
        if add_special_tokens:
            tokens.append(self.vocab[self.BOS])
        for word in self._pre_tokenize(text):
            for subword in self._bpe(word):
                tokens.append(self.vocab.get(subword, self.vocab[self.UNK]))
        if add_special_tokens:
            tokens.append(self.vocab[self.EOS])
        return tokens

    def decode(self, ids: list[int]) -> str:
        tokens = [self.id_to_token.get(i, self.UNK) for i in ids]
        # Filter special tokens
        tokens = [t for t in tokens if t not in self.SPECIAL_TOKENS]
        text = " ".join(tokens)
        # Remove end-of-word markers and clean up spacing
        text = text.replace("</w>", "").replace("  ", " ").strip()
        return text

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "vocab": self.vocab,
            "merges": self.merges,
            "vocab_size": self.vocab_size,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[tokenizer] Saved to {path}")

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path) as f:
            data = json.load(f)
        tok = cls(vocab_size=data["vocab_size"])
        tok.vocab = data["vocab"]
        tok.id_to_token = {int(i): t for t, i in tok.vocab.items()}
        tok.merges = [tuple(m) for m in data["merges"]]
        tok._bpe_ranks = {tuple(m): i for i, m in enumerate(tok.merges)}
        return tok
