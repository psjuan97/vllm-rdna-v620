# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-shot all-reduce for 2-rank groups through shared, GPU-mapped host memory.

For PCIe boxes whose GPUs have no peer access (RCCL then stages through the host with a ~75 us floor per
call). Each rank writes its fp16 tensor into its slot of a /dev/shm region registered with hipHostRegister,
publishes a per-block flag (system-scope release), waits for the peer's flag and adds the peer slot.
Measured on 2x V620 without P2P: 9-16 us for 3-12 rows x 2560 fp16 vs ~80 us RCCL; RCCL wins above ~64 rows,
so only messages up to VLLM_HOST_AR_MAX_KB (default 320) take this path. Opt-in: VLLM_HOST_AR=1.
Graph-safe: the sequence counter lives in device memory. A peer that never arrives makes the kernel give up
after VLLM_HOST_AR_TIMEOUT_S (default 30), return the local input, and record it; a watcher thread logs it.
"""

from __future__ import annotations

import mmap
import os
import threading
import time
import uuid

import torch
import torch.distributed as dist

from vllm.logger import init_logger

logger = init_logger(__name__)

_EXT = None
_NFLAG = 64


def _load_ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        from vllm import envs

        bdir = os.path.join(envs.VLLM_CACHE_ROOT, "host_ar_build")
        os.makedirs(bdir, exist_ok=True)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "host_ar_kernel.hip")
        _EXT = load(name="vllm_host_ar", sources=[src], extra_cuda_cflags=["-O3"], build_directory=bdir)
    return _EXT


class HostMemAllReduce:
    def __init__(self, group: dist.ProcessGroup, device: torch.device):
        self.disabled = True
        self.group = group
        self.rank = dist.get_rank(group)
        assert dist.get_world_size(group) == 2
        self.device = device
        self.max_bytes = int(os.getenv("VLLM_HOST_AR_MAX_KB", "320")) * 1024
        self.max_elems = self.max_bytes // 2
        timeout_s = float(os.getenv("VLLM_HOST_AR_TIMEOUT_S", "30"))
        # s_sleep(2) ~ 128 cycles ~ 0.1 us at ~1.3 GHz plus the PCIe poll (~1-2 us): ~2 us per spin
        self.max_spins = int(timeout_s * 5e5)
        ext = _load_ext()
        slots_bytes = 4 * self.max_bytes
        total = slots_bytes + 2 * _NFLAG * 4 + 64
        name = [f"/dev/shm/vllm_host_ar_{uuid.uuid4().hex}" if self.rank == 0 else None]
        if self.rank == 0:
            with open(name[0], "wb") as f:
                f.truncate(total)
        dist.broadcast_object_list(name, src=dist.get_global_rank(group, 0), group=group)
        self.path = name[0]
        fd = os.open(self.path, os.O_RDWR)
        self.mm = mmap.mmap(fd, total)
        os.close(fd)
        import ctypes

        self._buf = (ctypes.c_char * total).from_buffer(self.mm)
        self.host_base = ctypes.addressof(self._buf)
        self.abort_host = ctypes.c_uint32.from_buffer(self.mm, slots_bytes + 2 * _NFLAG * 4)
        with torch.cuda.device(device):
            dev = ext.register_host(self.host_base, total)
        dist.barrier(group=group)
        if self.rank == 0:
            os.unlink(self.path)
        self.slots, self.flags = dev, dev + slots_bytes
        self.abort_dev = dev + slots_bytes + 2 * _NFLAG * 4
        self.state = torch.zeros(2, dtype=torch.int32, device=device)
        self.ext = ext
        self.disabled = False
        threading.Thread(target=self._watch, daemon=True, name="host_ar_watch").start()
        logger.info("host_ar: 2-rank host-memory all-reduce on (rank %d, <= %d KiB, region %d B)",
                    self.rank, self.max_bytes // 1024, total)

    def _watch(self):
        last = 0
        while True:
            time.sleep(2.0)
            v = self.abort_host.value
            if v != last:
                logger.error("host_ar: rank %d gave up waiting for its peer at sequence %d; results of that "
                             "step are wrong", self.rank, v)
                last = v

    def should_use(self, inp: torch.Tensor) -> bool:
        return (not self.disabled and inp.dtype == torch.float16 and inp.is_contiguous()
                and inp.numel() % 8 == 0 and inp.numel() * 2 <= self.max_bytes)

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(inp)
        nblocks = max(1, min(_NFLAG, inp.numel() // 2048))
        self.ext.host_ar(inp, out, self.state, self.slots, self.flags, self.abort_dev, self.rank,
                         self.max_elems, nblocks, _NFLAG, self.max_spins)
        return out
