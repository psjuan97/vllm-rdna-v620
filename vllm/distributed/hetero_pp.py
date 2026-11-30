# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Heterogeneous pipeline parallelism: a different tensor-parallel size per pipeline stage.

Enabled with ``VLLM_HETERO_STAGE_TP`` = comma-separated TP size per stage, e.g. ``2,1`` = stage 0 on two
GPUs in TP=2 and stage 1 on one GPU. Launch vLLM with ``--tensor-parallel-size 1 --pipeline-parallel-size
<number of stages>``; the world size becomes the sum of the stage sizes. Ranks are laid out stage by
stage (``2,1`` -> stage 0 = ranks 0,1; stage 1 = rank 2), so the device order picks which GPUs form
each stage.

Per rank, the tensor-parallel (and expert-parallel) group is the rank's own stage, so every layer is
sharded with that stage's TP size by the normal model code. The pipeline group seen by the rest of
vLLM is a ``HeteroPPGroup``: rank_in_group / world_size / is_first_rank / is_last_rank describe
*stages*; ``first_rank`` / ``last_rank`` / ``ranks`` are the global ranks of the stage leaders (TP
rank 0 of each stage). Activations between TP ranks of a stage are replicated, so only the leader of
stage s sends the intermediate tensors, to every rank of stage s+1, and every rank of stage s+1
receives them from that leader. Collectives (broadcast, sibling groups) run over all ranks.

Limitations of this prototype: no DP / PCP / DCP / elastic EP; the all-gather send optimisation is off.
"""

import contextlib
import os
from typing import Any

import torch

_STAGES: list[list[int]] | None = None


def stage_tp_sizes() -> list[int] | None:
    raw = os.environ.get("VLLM_HETERO_STAGE_TP", "").strip()
    if not raw:
        return None
    sizes = [int(x) for x in raw.split(",") if x.strip()]
    if len(sizes) < 2 or any(s < 1 for s in sizes):
        raise ValueError(f"VLLM_HETERO_STAGE_TP={raw!r}: need >= 2 stages of size >= 1")
    return sizes


_OPTED_OUT = False


def opt_out_process() -> None:
    """Disable hetero group building in this process (e.g. the PLE offload worker, which runs its own
    1-rank world). stage_tp_sizes()/first_stage_tp_size() still describe the serving topology."""
    global _OPTED_OUT
    _OPTED_OUT = True


def enabled() -> bool:
    return not _OPTED_OUT and stage_tp_sizes() is not None


def stages() -> list[list[int]]:
    """Global ranks of every stage, stage by stage: [[0, 1], [2]] for '2,1'."""
    global _STAGES
    if _STAGES is None:
        sizes = stage_tp_sizes()
        assert sizes is not None
        out, r = [], 0
        for s in sizes:
            out.append(list(range(r, r + s)))
            r += s
        _STAGES = out
    return _STAGES


def world_size() -> int:
    return sum(len(s) for s in stages())


def stage_of(rank: int) -> int:
    for i, s in enumerate(stages()):
        if rank in s:
            return i
    raise ValueError(f"rank {rank} is in no stage of {stages()}")


class HeteroPPGroup:
    """Pipeline view over a GroupCoordinator that spans every rank (see module docstring)."""

    def __init__(self, base, rank: int):
        self._base = base
        self.stages = stages()
        self.rank = rank
        self.stage = stage_of(rank)
        self.tp_rank_in_stage = self.stages[self.stage].index(rank)
        # PP semantics for the callers
        self.world_size = len(self.stages)
        self.rank_in_group = self.stage
        self.ranks = [s[0] for s in self.stages]

    def __getattr__(self, name: str) -> Any:  # device_group, cpu_group, unique_name, graph_capture, ...
        return getattr(self._base, name)

    # --- stage topology -------------------------------------------------------------------------
    @property
    def first_rank(self) -> int:
        return self.stages[0][0]

    @property
    def last_rank(self) -> int:
        return self.stages[-1][0]

    @property
    def is_first_rank(self) -> bool:
        return self.stage == 0

    @property
    def is_last_rank(self) -> bool:
        return self.stage == len(self.stages) - 1

    @property
    def next_rank(self) -> int:
        return self.stages[(self.stage + 1) % len(self.stages)][0]

    @property
    def prev_rank(self) -> int:
        return self.stages[(self.stage - 1) % len(self.stages)][0]

    def _base_idx(self, global_rank: int) -> int:
        return self._base.ranks.index(global_rank)

    # --- point to point between stages --------------------------------------------------------------
    def isend_tensor_dict(self, tensor_dict, dst=None, all_gather_group=None, all_gather_tensors=None):
        # Stage outputs are replicated across the stage's TP ranks: the leader sends one full copy to
        # every rank of the next stage; the other TP ranks send nothing.
        if self.is_last_rank or self.tp_rank_in_stage != 0:
            return []
        handles = []
        for r in self.stages[self.stage + 1]:
            handles += self._base.isend_tensor_dict(tensor_dict, dst=self._base_idx(r))
        return handles

    def send_tensor_dict(self, tensor_dict, dst=None, all_gather_group=None, all_gather_tensors=None):
        for h in self.isend_tensor_dict(tensor_dict):
            h.wait()
        return None

    def irecv_tensor_dict(self, src=None, all_gather_group=None, all_gather_tensors=None):
        if self.is_first_rank:
            return None, [], []
        return self._base.irecv_tensor_dict(src=self._base_idx(self.stages[self.stage - 1][0]))

    def recv_tensor_dict(self, src=None, all_gather_group=None, all_gather_tensors=None):
        if self.is_first_rank:
            return None
        return self._base.recv_tensor_dict(src=self._base_idx(self.stages[self.stage - 1][0]))

    # --- collectives over every rank, with `src` given as a stage index ------------------------------
    def broadcast_tensor_dict(self, tensor_dict=None, src: int = 0, *args, **kwargs):
        return self._base.broadcast_tensor_dict(tensor_dict, self._base_idx(self.stages[src][0]), *args, **kwargs)

    def broadcast_object(self, obj=None, src: int = 0):
        return self._base.broadcast_object(obj, src=self._base_idx(self.stages[src][0]))

    def make_sibling_device_group(self, group_desc: str | None = None):
        return self._base.make_sibling_device_group(group_desc=group_desc)

    def destroy(self):
        return self._base.destroy()

    def __repr__(self) -> str:
        return f"HeteroPPGroup(stage={self.stage}/{len(self.stages)}, rank={self.rank}, stages={self.stages})"


def build_groups(init_model_parallel_group, local_rank: int, backend: str, is_moe: bool, enable_eplb: bool):
    """Create every model-parallel group for the heterogeneous layout. All ranks call this in the
    same order (torch new_group is collective). Returns a dict of group name -> coordinator."""
    st = stages()
    n = world_size()
    singles = [[r] for r in range(n)]
    out = {}
    out["tp"] = init_model_parallel_group(st, local_rank, backend, use_message_queue_broadcaster=True, group_name="tp")
    out["dcp"] = init_model_parallel_group(singles, local_rank, backend, group_name="dcp")
    out["pcp"] = init_model_parallel_group(singles, local_rank, backend, group_name="pcp")
    base_pp = init_model_parallel_group([list(range(n))], local_rank, backend, group_name="pp")
    out["pp"] = HeteroPPGroup(base_pp, torch.distributed.get_rank())
    out["dp"] = init_model_parallel_group(singles, local_rank, backend, group_name="dp")
    out["ep"] = init_model_parallel_group(st, local_rank, backend, group_name="ep") if is_moe else None
    out["eplb"] = (
        init_model_parallel_group(st, local_rank, backend, group_name="eplb") if is_moe and enable_eplb else None
    )
    return out


def adjust_kv_cache_specs(specs: dict, vllm_config) -> dict:
    """Optionally pad the TP-sharded attention pages of a TP>1 stage to their TP=1 size
    (VLLM_HETERO_PAD_ATTN=1), so a layer type has one page size across stages. The QSA indexer caches
    (MLAAttentionSpec / CircularBufferSpec, one KV head at any TP) are left alone. Off by default: the
    planner may cope with per-stage page sizes; this is the fallback if it does not."""
    if os.environ.get("VLLM_HETERO_PAD_ATTN", "0") != "1":
        return specs
    from dataclasses import replace

    from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    tp = get_tensor_model_parallel_world_size()
    if tp == 1:
        return specs
    total = vllm_config.model_config.get_total_num_kv_heads()
    out = {}
    for name, spec in specs.items():
        if (
            type(spec) is FullAttentionSpec
            and spec.page_size_padded is None
            and spec.num_kv_heads < total
            and total % spec.num_kv_heads == 0
        ):
            out[name] = replace(spec, page_size_padded=spec.unpadded_page_size_bytes * (total // spec.num_kv_heads))
        else:
            out[name] = spec
    return out


def first_stage_tp_size(parallel_config) -> int:
    """TP size of the first pipeline stage (where the PLE layers live). The global config says TP=1 in
    hetero mode; the PLE offload worker expects one registration per first-stage TP rank."""
    sizes = stage_tp_sizes()
    return sizes[0] if sizes else parallel_config.tensor_parallel_size


def local_tp_size(parallel_config) -> int:
    """TP size of this rank's stage (the TP group), falling back to the config outside hetero mode or before the
    groups exist (engine process)."""
    if not enabled():
        return parallel_config.tensor_parallel_size
    from vllm.distributed.parallel_state import (
        get_tensor_model_parallel_world_size,
        model_parallel_is_initialized,
    )

    if not model_parallel_is_initialized():
        return parallel_config.tensor_parallel_size
    return get_tensor_model_parallel_world_size()


@contextlib.contextmanager
def local_tp_view(parallel_config):
    """Temporarily present this stage's TP size as parallel_config.tensor_parallel_size (worker side only), so
    per-rank sizing done from the config (hybrid page alignment, Mamba state shapes) matches the layers this rank
    actually built. Restored on exit; a no-op outside hetero mode."""
    tp = local_tp_size(parallel_config)
    old = parallel_config.tensor_parallel_size
    if tp == old:
        yield
        return
    parallel_config.tensor_parallel_size = tp
    try:
        yield
    finally:
        parallel_config.tensor_parallel_size = old
