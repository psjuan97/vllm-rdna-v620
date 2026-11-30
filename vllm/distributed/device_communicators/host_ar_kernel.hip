// 2-rank one-shot all-reduce through shared, GPU-mapped host memory (for PCIe boxes without GPU P2P).
// Graph-safe: the sequence number lives in device memory; the last block to finish bumps it.
// Layout of the shared host region: slots[parity][rank][max_elems] fp16, then flags[rank][nflag] u32,
// then abort word u32. fp16 a+b is commutative and correctly rounded, so both ranks get identical bits.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>

typedef unsigned v4u __attribute__((ext_vector_type(4)));
#define CHECK_HIP(x) TORCH_CHECK((x) == hipSuccess, "HIP error: ", hipGetErrorString(x))

__global__ void host_ar_kernel(const __half* __restrict__ x, __half* __restrict__ out, __half* slots,
                               unsigned* flags, unsigned* abort_word, unsigned* ctr, unsigned* done, int rank,
                               int n, long slot_stride, int nflag, unsigned max_spins) {
  const int b = blockIdx.x, peer = rank ^ 1;
  const unsigned seq = __hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
  const int par = seq & 1;
  int per = (n + gridDim.x - 1) / gridDim.x;
  per = (per + 7) & ~7;
  const int start = b * per, end = min(n, start + per);
  __half* mine = slots + (long)(par * 2 + rank) * slot_stride;
  const __half* theirs = slots + (long)(par * 2 + peer) * slot_stride;
  for (int i = start + threadIdx.x * 8; i < end; i += blockDim.x * 8)
    *reinterpret_cast<uint4*>(mine + i) = *reinterpret_cast<const uint4*>(x + i);
  __threadfence_system();
  __syncthreads();
  __shared__ int aborted;
  if (threadIdx.x == 0) {
    aborted = 0;
    __hip_atomic_store(&flags[rank * nflag + b], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    unsigned spins = 0;
    while ((int)(__hip_atomic_load(&flags[peer * nflag + b], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0) {
      __builtin_amdgcn_s_sleep(2);
      if (++spins > max_spins) {  // peer never arrived: record and fall through (result = local input)
        __hip_atomic_store(abort_word, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        aborted = 1;
        break;
      }
    }
  }
  __syncthreads();
  for (int i = start + threadIdx.x * 8; i < end; i += blockDim.x * 8) {
    uint4 a = *reinterpret_cast<const uint4*>(x + i);
    if (!aborted) {
      v4u pv = __builtin_nontemporal_load(reinterpret_cast<const v4u*>(theirs + i));
      uint4 p;
      p.x = pv.x; p.y = pv.y; p.z = pv.z; p.w = pv.w;
      __half2* ah = reinterpret_cast<__half2*>(&a);
      const __half2* ph = reinterpret_cast<const __half2*>(&p);
#pragma unroll
      for (int k = 0; k < 4; ++k) ah[k] = __hadd2(ah[k], ph[k]);
    }
    *reinterpret_cast<uint4*>(out + i) = a;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned d = __hip_atomic_fetch_add(done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (d == gridDim.x - 1) {
      __hip_atomic_store(done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(ctr, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

int64_t register_host(int64_t host_ptr, int64_t bytes) {
  CHECK_HIP(hipHostRegister(reinterpret_cast<void*>(host_ptr), bytes, hipHostRegisterMapped));
  void* dptr = nullptr;
  CHECK_HIP(hipHostGetDevicePointer(&dptr, reinterpret_cast<void*>(host_ptr), 0));
  return reinterpret_cast<int64_t>(dptr);
}

void unregister_host(int64_t host_ptr) { (void)hipHostUnregister(reinterpret_cast<void*>(host_ptr)); }

// state: int32 device tensor [2] = {ctr, done}
void host_ar(torch::Tensor x, torch::Tensor out, torch::Tensor state, int64_t slots, int64_t flags,
             int64_t abort_word, int64_t rank, int64_t slot_stride, int64_t nblocks, int64_t nflag,
             int64_t max_spins) {
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && x.scalar_type() == at::kHalf);
  TORCH_CHECK(x.numel() % 8 == 0 && x.numel() <= slot_stride && nblocks >= 1 && nblocks <= nflag);
  auto stream = at::hip::getCurrentHIPStream();
  unsigned* st = reinterpret_cast<unsigned*>(state.data_ptr());
  hipLaunchKernelGGL(host_ar_kernel, dim3(nblocks), dim3(256), 0, stream,
                     reinterpret_cast<const __half*>(x.data_ptr()), reinterpret_cast<__half*>(out.data_ptr()),
                     reinterpret_cast<__half*>(slots), reinterpret_cast<unsigned*>(flags),
                     reinterpret_cast<unsigned*>(abort_word), st, st + 1, (int)rank, (int)x.numel(),
                     (long)slot_stride, (int)nflag, (unsigned)max_spins);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("register_host", &register_host);
  m.def("unregister_host", &unregister_host);
  m.def("host_ar", &host_ar);
}
