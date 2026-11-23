#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Write a frequency-ranked draft vocabulary for ``draft_vocab_path``.

Token frequencies come from sample text grouped in named categories, and each
category weighs the same whatever its size. Files are split 80/20 by a hash of
their path: the 80 % ranks the tokens, and the 20 % reports per category the
share of tokens the list covers. A token outside the list is never drafted, so
that coverage bounds the acceptance the list can cost. Added tokens (special,
tool and reasoning markers) and single-character ASCII tokens are always kept.

    python tools/rdna/build_draft_vocab.py --tokenizer /path/to/tokenizer.json \\
        --size 32768 --out draft_vocab.txt \\
        --corpus 'python=vllm/**/*.py' --corpus 'docs=docs/**/*.md'
"""

import argparse
import glob
import hashlib
import sys
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer


def is_holdout(path: str) -> bool:
    return hashlib.sha256(path.encode()).digest()[0] % 5 == 0


def parse_corpora(specs: list[str]) -> dict[str, list[str]]:
    corpora: dict[str, list[str]] = {}
    for spec in specs:
        name, sep, pattern = spec.partition("=")
        if not sep or not name or not pattern:
            raise SystemExit(f"--corpus takes NAME=GLOB, got {spec!r}")
        corpora.setdefault(name, []).append(pattern)
    return corpora


def corpus_files(patterns: list[str], max_bytes: int) -> list[str]:
    matches = {p for pat in patterns for p in glob.glob(pat, recursive=True)}
    paths = sorted(
        (p for p in matches if Path(p).is_file()),
        key=lambda p: hashlib.sha256(p.encode()).hexdigest(),
    )
    chosen, total = [], 0
    for path in paths:
        size = Path(path).stat().st_size
        if total + size <= max_bytes:
            chosen.append(path)
            total += size
    return chosen


def count_tokens(tok: Tokenizer, files: list[str]) -> tuple[Counter, Counter]:
    train: Counter = Counter()
    held: Counter = Counter()
    for path in files:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        ids = tok.encode(text, add_special_tokens=False).ids
        (held if is_holdout(path) else train).update(ids)
    return train, held


def always_kept(tok: Tokenizer) -> set[int]:
    keep = set(tok.get_added_tokens_decoder())
    for token_id in range(tok.get_vocab_size(with_added_tokens=True)):
        text = tok.decode([token_id])
        if len(text) == 1 and ord(text) < 128:
            keep.add(token_id)
    return keep


def select(train: dict[str, Counter], keep: set[int], size: int) -> list[int]:
    if len(keep) > size:
        raise SystemExit(f"--size {size} is below the {len(keep)} always-kept tokens")
    score: Counter = Counter()
    for counts in train.values():
        total = sum(counts.values())
        if total == 0:
            continue
        for token_id, n in counts.items():
            score[token_id] += n / total
    chosen = set(keep)
    for token_id, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(chosen) >= size:
            break
        chosen.add(token_id)
    return sorted(chosen)


def coverage(held: Counter, chosen: set[int]) -> float | None:
    total = sum(held.values())
    if total == 0:
        return None
    return sum(n for token_id, n in held.items() if token_id in chosen) / total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokenizer", required=True, help="tokenizer.json")
    parser.add_argument("--out", required=True, help="output file, one id per line")
    parser.add_argument("--size", type=int, default=32768)
    parser.add_argument(
        "--corpus",
        action="append",
        required=True,
        metavar="NAME=GLOB",
        help="sample text of one category; repeat for more globs or categories",
    )
    parser.add_argument(
        "--max-mb", type=int, default=16, help="text read per category (MB)"
    )
    args = parser.parse_args(argv)

    tok = Tokenizer.from_file(args.tokenizer)
    train: dict[str, Counter] = {}
    held: dict[str, Counter] = {}
    for name, patterns in parse_corpora(args.corpus).items():
        files = corpus_files(patterns, args.max_mb << 20)
        if not files:
            raise SystemExit(f"corpus {name!r}: no files match {patterns}")
        train[name], held[name] = count_tokens(tok, files)
        print(
            f"{name}: {len(files)} files, {sum(train[name].values())} ranking "
            f"tokens, {sum(held[name].values())} held-out tokens"
        )

    keep = always_kept(tok)
    ids = select(train, keep, args.size)
    chosen = set(ids)
    print(f"{len(ids)} ids ({len(keep)} always kept)")
    for name, counts in held.items():
        share = coverage(counts, chosen)
        shown = "no held-out text" if share is None else f"{100 * share:.2f} %"
        print(f"  held-out coverage {name}: {shown}")
    Path(args.out).write_text("\n".join(map(str, ids)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
