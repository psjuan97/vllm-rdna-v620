# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frequency-ranked draft vocabulary of the Qwen4Exp MTP drafter.

With ``draft_vocab_path`` the drafter takes its greedy drafts from a copy of
some rows of the lm_head's int8 shadow, through ``gemv_i8_rows`` (up to
``VLLM_RDNA_DECODE_I8_MAX`` rows per ``gemv_i8_rdna2`` launch). A wrong row gather, id mapping or chunk boundary
drafts the wrong token, which never crashes and only lowers acceptance, so the
drafts are compared with the argmax over the same rows of the full head.

Run `pytest tests/kernels/rocm/qwen4_exp/test_mtp_draft_vocab_rdna2.py`.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("gemv_i8_rdna2 is ROCm-only", allow_module_level=True)

from vllm.platforms.rocm import on_gfx10x  # noqa: E402

if not on_gfx10x():
    pytest.skip("gemv_i8_rdna2 is gfx10x-only", allow_module_level=True)

from vllm.model_executor.layers.rdna_ops import gemv_i8_rows  # noqa: E402
from vllm.models.qwen4_exp.amd.mtp import Qwen4ExpMTP  # noqa: E402

DEVICE = "cuda"
VOCAB = 4096
HIDDEN = 2560


def _head(seed: int) -> SimpleNamespace:
    g = torch.Generator().manual_seed(seed)
    w8 = torch.randint(-127, 128, (VOCAB, HIDDEN), dtype=torch.int8, generator=g)
    scale = torch.rand(VOCAB, generator=g) * 1e-3 + 1e-4
    return SimpleNamespace(
        weight_i8=w8.to(DEVICE), weight_i8_scale=scale.half().to(DEVICE), tp_size=1
    )


def _drafter(head: SimpleNamespace, dtype: torch.dtype = torch.float16):
    model = Qwen4ExpMTP.__new__(Qwen4ExpMTP)
    torch.nn.Module.__init__(model)
    model.lm_head = head
    model.config = SimpleNamespace(vocab_size=VOCAB)
    model.vllm_config = SimpleNamespace(model_config=SimpleNamespace(dtype=dtype))
    return model


def _hidden(rows: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, HIDDEN, generator=g).half().to(DEVICE)


@pytest.mark.parametrize("rows", [1, 8, 9, 12, 24, 32, 33, 40])
def test_gemv_i8_rows_matches_fp32_reference(rows: int) -> None:
    head = _head(seed=rows)
    x = _hidden(rows, seed=1000 + rows)
    out = gemv_i8_rows(x, head.weight_i8, head.weight_i8_scale, None)
    w = head.weight_i8.double() * head.weight_i8_scale.double()[:, None]
    ref = x.double() @ w.t()
    worst = (out.double() - ref).abs().max().item()
    print(f"rows={rows}: worst abs error {worst:.3e}")
    assert out.shape == (rows, VOCAB)
    torch.testing.assert_close(out.double(), ref, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("rows", [1, 3, 12])
def test_drafts_are_the_subset_argmax(rows: int, tmp_path: Path) -> None:
    head = _head(seed=7)
    g = torch.Generator().manual_seed(rows)
    ids = torch.randperm(VOCAB, generator=g)[: VOCAB // 4]
    # Unsorted, with a duplicate: the drafter sorts and dedups the file.
    path = tmp_path / "ids.txt"
    path.write_text(" ".join(map(str, [*ids.tolist(), int(ids[0])])))
    model = _drafter(head)
    model.build_draft_vocab(str(path))

    h = _hidden(rows, seed=2000 + rows)
    drafts = model.get_top_tokens(h)

    subset = ids.sort().values.to(DEVICE)
    logits = gemv_i8_rows(h, head.weight_i8[subset], head.weight_i8_scale[subset], None)
    assert torch.equal(drafts, subset[logits.argmax(dim=-1)])


@pytest.mark.parametrize(
    "case, match",
    [
        ("out_of_range", "token ids must lie"),
        ("sharded", "unsharded"),
        ("no_shadow", "int8 shadow"),
        ("bf16", "float16"),
    ],
)
def test_build_draft_vocab_refuses_unsupported_setups(
    case: str, match: str, tmp_path: Path
) -> None:
    head = _head(seed=3)
    dtype = torch.bfloat16 if case == "bf16" else torch.float16
    if case == "sharded":
        head.tp_size = 2
    if case == "no_shadow":
        head.weight_i8 = None
    path = tmp_path / "ids.txt"
    path.write_text(f"0 1 {VOCAB if case == 'out_of_range' else 2}")
    with pytest.raises(ValueError, match=match):
        _drafter(head, dtype).build_draft_vocab(str(path))
