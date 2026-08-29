#!/usr/bin/env python3
"""
tokenizer_app.py
=================
A standalone Python tokenizer application.

Features
--------
- Multiple tokenization strategies (no external deps required):
    * word        - splits on word boundaries (keeps punctuation as separate tokens)
    * sentence    - splits text into sentences
    * char        - splits into individual characters
    * whitespace  - naive split on whitespace only
    * regex       - user-supplied regex pattern
    * bpe         - simple trainable Byte Pair Encoding subword tokenizer
- CLI interface (argparse) for use as a command-line tool
- Can also be imported and used as a library
- Reads from a file, stdin, or an inline string
- Outputs to stdout or a file, in plain-text or JSON format
- Basic token statistics (count, unique tokens, vocab frequency)

Usage examples
---------------
    python tokenizer_app.py --text "Hello, world! This is great." --mode word
    python tokenizer_app.py --file input.txt --mode sentence --output out.json --format json
    echo "Some text" | python tokenizer_app.py --mode char
    python tokenizer_app.py --file corpus.txt --mode bpe --bpe-merges 200 --output vocab.json --format json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from typing import List, Dict, Tuple


# ----------------------------------------------------------------------
# Core Tokenizer
# ----------------------------------------------------------------------

class Tokenizer:
    """A multi-strategy tokenizer."""

    # Word tokens: words (with internal apostrophes/hyphens) OR single punctuation marks
    _WORD_PATTERN = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]", re.UNICODE)

    # Naive sentence splitter: split after ., !, or ? followed by whitespace + capital/EOF
    _SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(]|$)")

    def __init__(self):
        self.bpe_merges: List[Tuple[str, str]] = []
        self.bpe_vocab: Dict[str, int] = {}

    # ---------------- basic strategies ----------------

    def tokenize_word(self, text: str) -> List[str]:
        return self._WORD_PATTERN.findall(text)

    def tokenize_sentence(self, text: str) -> List[str]:
        text = text.strip()
        if not text:
            return []
        sentences = self._SENTENCE_PATTERN.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def tokenize_char(self, text: str) -> List[str]:
        return list(text)

    def tokenize_whitespace(self, text: str) -> List[str]:
        return text.split()

    def tokenize_regex(self, text: str, pattern: str) -> List[str]:
        try:
            compiled = re.compile(pattern)
        except re.error as e:
            raise ValueError(f"Invalid regex pattern: {e}")
        return compiled.findall(text)

    # ---------------- BPE (Byte Pair Encoding) ----------------

    def train_bpe(self, text: str, num_merges: int = 100) -> None:
        """Train a simple BPE tokenizer on the given text."""
        words = text.split()
        # Represent each word as a tuple of characters + end-of-word marker
        vocab: Dict[Tuple[str, ...], int] = Counter(
            tuple(list(w) + ["</w>"]) for w in words
        )

        merges: List[Tuple[str, str]] = []

        for _ in range(num_merges):
            pairs = self._get_pair_stats(vocab)
            if not pairs:
                break
            best_pair = max(pairs, key=pairs.get)
            vocab = self._merge_vocab(best_pair, vocab)
            merges.append(best_pair)

        self.bpe_merges = merges
        # Build final token frequency vocab
        token_freq: Counter = Counter()
        for word_tuple, freq in vocab.items():
            for tok in word_tuple:
                token_freq[tok] += freq
        self.bpe_vocab = dict(token_freq)

    @staticmethod
    def _get_pair_stats(vocab: Dict[Tuple[str, ...], int]) -> Dict[Tuple[str, str], int]:
        pairs: Dict[Tuple[str, str], int] = defaultdict(int)
        for word_tuple, freq in vocab.items():
            for i in range(len(word_tuple) - 1):
                pairs[(word_tuple[i], word_tuple[i + 1])] += freq
        return pairs

    @staticmethod
    def _merge_vocab(
        pair: Tuple[str, str], vocab: Dict[Tuple[str, ...], int]
    ) -> Dict[Tuple[str, ...], int]:
        new_vocab: Dict[Tuple[str, ...], int] = {}
        bigram = pair
        for word_tuple, freq in vocab.items():
            new_word: List[str] = []
            i = 0
            while i < len(word_tuple):
                if (
                    i < len(word_tuple) - 1
                    and word_tuple[i] == bigram[0]
                    and word_tuple[i + 1] == bigram[1]
                ):
                    new_word.append(bigram[0] + bigram[1])
                    i += 2
                else:
                    new_word.append(word_tuple[i])
                    i += 1
            new_vocab[tuple(new_word)] = freq
        return new_vocab

    def tokenize_bpe(self, text: str) -> List[str]:
        """Apply a previously trained BPE model to new text."""
        if not self.bpe_merges:
            raise ValueError("BPE model has not been trained yet. Call train_bpe() first.")

        tokens: List[str] = []
        for word in text.split():
            chars = list(word) + ["</w>"]
            for merge in self.bpe_merges:
                chars = self._apply_merge(chars, merge)
            tokens.extend(chars)
        return tokens

    @staticmethod
    def _apply_merge(chars: List[str], merge: Tuple[str, str]) -> List[str]:
        new_chars: List[str] = []
        i = 0
        while i < len(chars):
            if (
                i < len(chars) - 1
                and chars[i] == merge[0]
                and chars[i + 1] == merge[1]
            ):
                new_chars.append(merge[0] + merge[1])
                i += 2
            else:
                new_chars.append(chars[i])
                i += 1
        return new_chars

    # ---------------- dispatcher ----------------

    def tokenize(self, text: str, mode: str, regex_pattern: str = None,
                 bpe_merges: int = 100) -> List[str]:
        if mode == "word":
            return self.tokenize_word(text)
        elif mode == "sentence":
            return self.tokenize_sentence(text)
        elif mode == "char":
            return self.tokenize_char(text)
        elif mode == "whitespace":
            return self.tokenize_whitespace(text)
        elif mode == "regex":
            if not regex_pattern:
                raise ValueError("regex mode requires --pattern")
            return self.tokenize_regex(text, regex_pattern)
        elif mode == "bpe":
            self.train_bpe(text, num_merges=bpe_merges)
            return self.tokenize_bpe(text)
        else:
            raise ValueError(f"Unknown tokenization mode: {mode}")

    # ---------------- statistics ----------------

    @staticmethod
    def stats(tokens: List[str]) -> Dict:
        counter = Counter(tokens)
        return {
            "total_tokens": len(tokens),
            "unique_tokens": len(counter),
            "top_10_frequent": counter.most_common(10),
        }


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def read_input(args: argparse.Namespace) -> str:
    if args.text is not None:
        return args.text
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            return f.read()
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("No input provided. Use --text, --file, or pipe text via stdin.")


def write_output(tokens: List[str], stats: Dict, args: argparse.Namespace) -> None:
    if args.format == "json":
        payload = {"tokens": tokens, "stats": stats}
        rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    else:
        rendered = "\n".join(tokens)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(rendered)
        print(f"Wrote {len(tokens)} tokens to {args.output}")
    else:
        print(rendered)
        if args.format != "json":
            print("\n--- stats ---", file=sys.stderr)
            print(json.dumps(stats, ensure_ascii=False, indent=2), file=sys.stderr)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="A multi-strategy text tokenizer application."
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--text", type=str, help="Inline text to tokenize")
    src.add_argument("--file", type=str, help="Path to a text file to tokenize")

    parser.add_argument(
        "--mode",
        type=str,
        default="word",
        choices=["word", "sentence", "char", "whitespace", "regex", "bpe"],
        help="Tokenization strategy to use (default: word)",
    )
    parser.add_argument(
        "--pattern", type=str, default=None,
        help="Regex pattern to use when --mode regex is selected"
    )
    parser.add_argument(
        "--bpe-merges", type=int, default=100,
        help="Number of merge operations for BPE training (default: 100)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to write output to (default: stdout)"
    )
    parser.add_argument(
        "--format", type=str, default="plain", choices=["plain", "json"],
        help="Output format (default: plain)"
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    text = read_input(args)
    tokenizer = Tokenizer()

    tokens = tokenizer.tokenize(
        text, mode=args.mode, regex_pattern=args.pattern, bpe_merges=args.bpe_merges
    )
    token_stats = Tokenizer.stats(tokens)
    write_output(tokens, token_stats, args)


if __name__ == "__main__":
    main()