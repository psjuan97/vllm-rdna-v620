# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests of tools/rdna/build_draft_vocab.py.

The file it writes is the drafter's whole vocabulary: a token left out can never
be drafted, so a dropped special token or a size overrun silently lowers
acceptance. A tiny word-level tokenizer stands in for the model's.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "build_draft_vocab", ROOT / "tools" / "rdna" / "build_draft_vocab.py"
)
assert _spec is not None and _spec.loader is not None
bdv = importlib.util.module_from_spec(_spec)
sys.modules["build_draft_vocab"] = bdv
_spec.loader.exec_module(bdv)

WORDS = ["[UNK]", "x", "alpha", "beta", "gamma", "delta", "hola", "adios", "rare"]


@pytest.fixture
def tokenizer_path(tmp_path: Path) -> Path:
    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.add_special_tokens(["<tool_call>"])
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    return path


def _write_corpus(root: Path, name: str, text: str, copies: int) -> None:
    (root / name).mkdir(parents=True)
    for i in range(copies):
        (root / name / f"{i}.txt").write_text(text)


def test_keeps_added_and_ascii_tokens_and_the_most_frequent(
    tmp_path: Path, tokenizer_path: Path
) -> None:
    _write_corpus(tmp_path, "code", "alpha alpha alpha beta rare", copies=10)
    _write_corpus(tmp_path, "es", "hola hola adios", copies=10)
    out = tmp_path / "ids.txt"
    # Always kept: <tool_call> (added) and "x" (one ASCII character). Each
    # category weighs the same, so the top word of each fills the two slots.
    assert (
        bdv.main(
            [
                "--tokenizer", str(tokenizer_path),
                "--out", str(out),
                "--size", "4",
                "--corpus", f"code={tmp_path}/code/*.txt",
                "--corpus", f"es={tmp_path}/es/*.txt",
            ]
        )
        == 0
    )  # fmt: skip
    ids = [int(t) for t in out.read_text().split()]
    tool_call = len(WORDS)
    expected = sorted(
        [tool_call, WORDS.index("x"), WORDS.index("alpha"), WORDS.index("hola")]
    )
    assert ids == expected


def test_size_below_the_always_kept_set_is_refused(
    tmp_path: Path, tokenizer_path: Path
) -> None:
    _write_corpus(tmp_path, "code", "alpha beta", copies=2)
    with pytest.raises(SystemExit, match="always-kept"):
        bdv.main(
            [
                "--tokenizer", str(tokenizer_path),
                "--out", str(tmp_path / "ids.txt"),
                "--size", "1",
                "--corpus", f"code={tmp_path}/code/*.txt",
            ]
        )  # fmt: skip


def test_coverage_counts_held_out_tokens_inside_the_list() -> None:
    held = bdv.Counter({1: 6, 2: 3, 3: 1})
    assert bdv.coverage(held, {1, 2}) == pytest.approx(0.9)
    assert bdv.coverage(bdv.Counter(), {1}) is None
