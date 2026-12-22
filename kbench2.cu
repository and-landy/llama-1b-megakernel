// Persistent kernel + counter hops  vs  CUDA graph of PDL-chained stage kernels, same streaming workload.
// Workload per "token": 16 layers x stages {A: 85KB, B: 56KB, C: 680KB per SM} + LM 3.5MB per SM, 148 SMs.
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int cnt) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt)); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n W_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra W_%=;\n}" :: "r"(smem_u32(b)), "r"(phase) : "memory"); }
__device__ __forceinline__ void cbar() { asm volatile("bar.sync 1, 512;" ::: "memory"); }

constexpr int CH = 8192;  // chunk bytes
constexpr int NST = 49;   // stages per token
__host__ __device__ inline int stage_bytes(int s) {  // per SM
  if (s == 48) return 3552 * 1024;
  int k = s % 3;
  return k == 0 ? 88 * 1024 : (k == 1 ? 56 * 1024 : 680 * 1024);
}

// stream `bytes` from src through NW warps x 1 slot each (slot CH bytes)
template <int NW>
__device__ void stream_stage(const uint8_t* src, int bytes, uint8_t* ring, uint64_t* full, uint32_t& ph_bits, uint64_t pol,
                             int pre_issued, float& acc) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int nch = bytes / CH;
  auto issue = [&](int c) {
    if (c >= nch) return;
    mbar_expect_tx(&full[c % NW], CH);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(smem_u32(ring + (c % NW) * CH)), "l"(src + (size_t)c * CH), "r"(CH), "r"(smem_u32(&full[c % NW])), "l"(pol) : "memory");
  };
  if (!pre_issued && lane == 0) issue(warp);
  for (int c = warp; c < nch; c += NW) {
    const uint32_t ph = (ph_bits >> warp) & 1;
    mbar_wait(&full[warp], ph);
    ph_bits ^= (1u << warp);
    acc += *(const float*)(ring + warp * CH + lane * 4);
    __syncwarp();
    if (lane == 0) { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); issue(c + NW); }
  }
}

// ---------------- persistent: all stages in one kernel, counter hop between stages
template <int NW>
__global__ void __launch_bounds__(512, 1) persist(const uint8_t* base, size_t per_sm, unsigned* cnt, int ntok, float* out) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint64_t full[NW];
  if (threadIdx.x < NW) mbar_init(&full[threadIdx.x], 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  uint32_t ph = 0; float acc = 0;
  const uint8_t* src = base + blockIdx.x * per_sm;
  unsigned hop = 0;
  for (int t = 0; t < ntok; t++) {
    size_t off = 0;
    for (int s = 0; s < NST; s++) {
      stream_stage<NW>(src + off, stage_bytes(s), smem, full, ph, pol, 0, acc);
      off += stage_bytes(s);
      hop++;
      cbar();
      if (threadIdx.x == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(cnt) : "memory");
        unsigned v;
        do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory"); } while (v < hop * gridDim.x);
      }
      cbar();
    }
  }
  if (acc == 1234.f) out[0] = acc;
}

// ---------------- persistent, continuous ring across stages (like mk2), refill of each warp's last chunk in a stage
// deferred until after the stage's release
__global__ void __launch_bounds__(512, 1) persist_cont(const uint8_t* base, size_t per_sm, unsigned* cnt, int ntok, float* out) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint64_t full[16];
  if (threadIdx.x < 16) mbar_init(&full[threadIdx.x], 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint8_t* src = base + blockIdx.x * per_sm;
  int stage_first[NST + 1];
  { int c = 0; for (int s = 0; s < NST; s++) { stage_first[s] = c; c += stage_bytes(s) / CH; } stage_first[NST] = c; }
  const int CT = stage_first[NST];
  const int total = CT * ntok;
  auto issue = [&](int c) {
    if (c >= total) return;
    const size_t off = (size_t)(c % CT) * CH;
    mbar_expect_tx(&full[c & 15], CH);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(smem_u32(smem + (c & 15) * CH)), "l"(src + off), "r"(CH), "r"(smem_u32(&full[c & 15])), "l"(pol) : "memory");
  };
  if (lane == 0) issue(warp);
  float acc = 0;
  unsigned hop = 0;
  for (int t = 0; t < ntok; t++) {
    for (int s = 0; s < NST; s++) {
      const int c0 = t * CT + stage_first[s], c1 = t * CT + stage_first[s + 1];
      int pend = -1;
      for (int c = c0 + ((warp - c0) & 15); c < c1; c += 16) {
        mbar_wait(&full[warp], (c >> 4) & 1);
        acc += *(const float*)(smem + warp * CH + lane * 4);
        __syncwarp();
        if (lane == 0) {
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          if (c + 16 >= c1) pend = c + 16; else issue(c + 16);
        }
      }
      hop++;
      cbar();
      if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(cnt) : "memory");
      cbar();
      if (lane == 0 && pend >= 0) issue(pend);
      if (threadIdx.x == 0) {
        unsigned v;
        do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory"); } while (v < hop * gridDim.x);
      }
      cbar();
    }
  }
  if (acc == 1234.f) out[0] = acc;
}

__global__ void __launch_bounds__(512, 1) persist_die(const uint8_t* base, size_t per_sm, unsigned* c0p, unsigned* c1p, const int* sdie, int ntok, float* out) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint64_t full[16];
  if (threadIdx.x < 16) mbar_init(&full[threadIdx.x], 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  unsigned smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_));
  const int md = sdie[smid_];
  unsigned* cnt = md ? c1p : c0p;      // own-die copy (polled)
  unsigned* cno = md ? c0p : c1p;      // other die's copy
  const uint8_t* src = base + blockIdx.x * per_sm;
  int stage_first[NST + 1];
  { int c = 0; for (int s = 0; s < NST; s++) { stage_first[s] = c; c += stage_bytes(s) / CH; } stage_first[NST] = c; }
  const int CT = stage_first[NST];
  const int total = CT * ntok;
  auto issue = [&](int c) {
    if (c >= total) return;
    const size_t off = (size_t)(c % CT) * CH;
    mbar_expect_tx(&full[c & 15], CH);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(smem_u32(smem + (c & 15) * CH)), "l"(src + off), "r"(CH), "r"(smem_u32(&full[c & 15])), "l"(pol) : "memory");
  };
  if (lane == 0) issue(warp);
  float acc = 0;
  unsigned hop = 0;
  for (int t = 0; t < ntok; t++) {
    for (int s = 0; s < NST; s++) {
      const int c0 = t * CT + stage_first[s], c1 = t * CT + stage_first[s + 1];
      int pend = -1;
      for (int c = c0 + ((warp - c0) & 15); c < c1; c += 16) {
        mbar_wait(&full[warp], (c >> 4) & 1);
        acc += *(const float*)(smem + warp * CH + lane * 4);
        __syncwarp();
        if (lane == 0) {
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          if (c + 16 >= c1) pend = c + 16; else issue(c + 16);
        }
      }
      hop++;
      cbar();
      if (threadIdx.x == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(cno) : "memory");
        asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(cnt) : "memory");
      }
      cbar();
      if (lane == 0 && pend >= 0) issue(pend);
      if (threadIdx.x == 0) {
        unsigned v;
        do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory"); } while (v < hop * gridDim.x);
      }
      cbar();
    }
  }
  if (acc == 1234.f) out[0] = acc;
}

__global__ void __launch_bounds__(512, 1) persist_k(const uint8_t* base, size_t per_sm, unsigned* c0p, unsigned* c1p, const int* sdie, int ntok, float* out, int K) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint32_t* xact = (uint32_t*)(smem + 16 * CH);  // K x 2048 bf16 activations (K <= 8 -> 32KB)
  for (int i = threadIdx.x; i < K * 1024; i += blockDim.x) xact[i] = 0x3f803f80u;
  __shared__ uint64_t full[16];
  if (threadIdx.x < 16) mbar_init(&full[threadIdx.x], 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  unsigned smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_));
  const int md = sdie[smid_];
  unsigned* cnt = md ? c1p : c0p;      // own-die copy (polled)
  unsigned* cno = md ? c0p : c1p;      // other die's copy
  const uint8_t* src = base + blockIdx.x * per_sm;
  int stage_first[NST + 1];
  { int c = 0; for (int s = 0; s < NST; s++) { stage_first[s] = c; c += stage_bytes(s) / CH; } stage_first[NST] = c; }
  const int CT = stage_first[NST];
  const int total = CT * ntok;
  auto issue = [&](int c) {
    if (c >= total) return;
    const size_t off = (size_t)(c % CT) * CH;
    mbar_expect_tx(&full[c & 15], CH);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(smem_u32(smem + (c & 15) * CH)), "l"(src + off), "r"(CH), "r"(smem_u32(&full[c & 15])), "l"(pol) : "memory");
  };
  if (lane == 0) issue(warp);
  float acc = 0;
  unsigned hop = 0;
  for (int t = 0; t < ntok; t++) {
    for (int s = 0; s < NST; s++) {
      const int c0 = t * CT + stage_first[s], c1 = t * CT + stage_first[s + 1];
      int pend = -1;
      for (int c = c0 + ((warp - c0) & 15); c < c1; c += 16) {
        mbar_wait(&full[warp], (c >> 4) & 1);
        {
          // tensor-core variant, fragment-ordered layouts (host would pre-permute weights; activations are written by
          // us): k-step j of the chunk = 256B = 32 lanes x {b0,b1}; activations likewise {a0,a2} per lane per k-step.
          // 4 independent accumulators so consecutive MMAs do not serialize.
          const uint8_t* sl = smem + warp * CH;
          const uint8_t* xa = (const uint8_t*)xact + (size_t)((c % 4) * 32) * 256;
          float cc[4][4] = {};
#pragma unroll
          for (int kb = 0; kb < 32; kb += 4) {
#pragma unroll
            for (int u = 0; u < 4; u++) {
              const uint2 b = *(const uint2*)(sl + (kb + u) * 256 + lane * 8);
              uint2 a = make_uint2(0u, 0u);
              if ((lane >> 2) < K) a = *(const uint2*)(xa + (kb + u) * 256 + lane * 8);
              asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                           : "+f"(cc[u][0]), "+f"(cc[u][1]), "+f"(cc[u][2]), "+f"(cc[u][3])
                           : "r"(a.x), "r"(0u), "r"(a.y), "r"(0u), "r"(b.x), "r"(b.y));
            }
          }
#pragma unroll
          for (int u = 0; u < 4; u++) acc += cc[u][0] + cc[u][1] + cc[u][2] + cc[u][3];
        }
        __syncwarp();
        if (lane == 0) {
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          if (c + 16 >= c1) pend = c + 16; else issue(c + 16);
        }
      }
      hop++;
      cbar();
      if (threadIdx.x == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(cno) : "memory");
        asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(cnt) : "memory");
      }
      cbar();
      if (lane == 0 && pend >= 0) issue(pend);
      if (threadIdx.x == 0) {
        unsigned v;
        do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory"); } while (v < hop * gridDim.x);
      }
      cbar();
    }
  }
  if (acc == 1234.f) out[0] = acc;
}

__global__ void diep(unsigned* pool, int np, int active, float* lat, int* sm) {
  if (blockIdx.x != active || threadIdx.x) return;
  unsigned sid; asm volatile("mov.u32 %0, %%smid;" : "=r"(sid)); sm[active] = sid;
  for (int j = 0; j < np; j++) {
    unsigned* q = pool + j * 1024; unsigned v = atomicAdd(q, 1u);
    long long t0 = clock64(); for (int i = 0; i < 6; i++) v = atomicAdd(q, v & 1u); long long t1 = clock64();
    lat[active * np + j] = (t1 - t0) / 6.f + (v == 0x7fffffffu);
  }
}
// ---------------- PDL stage kernel: prefetch first chunks, then wait on predecessor, then stream
template <int NW>
__global__ void __launch_bounds__(512) stage_k(const uint8_t* base, size_t per_sm, size_t off, int bytes, float* out) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint64_t full[NW];
  if (threadIdx.x < NW) mbar_init(&full[threadIdx.x], 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  const uint8_t* src = base + blockIdx.x * per_sm + off;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  // weights do not depend on the predecessor: issue the first chunk per warp before waiting
  if (lane == 0 && warp < bytes / CH) {
    mbar_expect_tx(&full[warp], CH);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(smem_u32(smem + warp * CH)), "l"(src + (size_t)warp * CH), "r"(CH), "r"(smem_u32(&full[warp])), "l"(pol) : "memory");
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  uint32_t ph = 0; float acc = 0;
  stream_stage<NW>(src, bytes, smem, full, ph, pol, 1, acc);
  if (acc == 1234.f) out[0] = acc;
}

int main() {
  const int nsm = 148, ntok = 16;
  size_t per_sm = 0;
  for (int s = 0; s < NST; s++) per_sm += stage_bytes(s);
  uint8_t* buf; cudaMalloc(&buf, per_sm * nsm); cudaMemset(buf, 1, per_sm * nsm);
  unsigned* cnt; cudaMalloc(&cnt, 4);
  float* out; cudaMalloc(&out, 4);
  printf("per token: %.3f GB\n", per_sm * nsm / 1e9);
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  auto timeit = [&](auto fn, const char* name) {
    for (int i = 0; i < 2; i++) fn();
    std::vector<float> ts;
    for (int i = 0; i < 5; i++) { cudaEventRecord(a); fn(); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); ts.push_back(ms); }
    std::sort(ts.begin(), ts.end());
    printf("%-40s %.1f us/token  (%s)\n", name, ts[2] * 1e3 / ntok, cudaGetErrorString(cudaGetLastError()));
  };
  // persistent with 16 warps x 8KB ring (128KB) -- like mk2
  {
    auto k = persist<16>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 16 * CH);
    timeit([&] { cudaMemsetAsync(cnt, 0, 4); k<<<nsm, 512, 16 * CH>>>(buf, per_sm, cnt, ntok, out); }, "persistent + counter hops (16x8KB)");
  }
  {
    cudaFuncSetAttribute(persist_cont, cudaFuncAttributeMaxDynamicSharedMemorySize, 16 * CH);
    timeit([&] { cudaMemsetAsync(cnt, 0, 4); persist_cont<<<nsm, 512, 16 * CH>>>(buf, per_sm, cnt, ntok, out); }, "persistent continuous ring + DEFER (mk2-like)");
  }
  {
    // classify SM dies (atomic RTT to page 0) and find one counter page homed on each die
    unsigned* pool; cudaMalloc(&pool, 64 * 4096); cudaMemset(pool, 0, 64 * 4096);
    float* lat; cudaMalloc(&lat, 148 * 64 * 4); int* sm; cudaMalloc(&sm, 148 * 4);
    for (int a = 0; a < nsm; a++) diep<<<nsm, 32>>>(pool, 64, a, lat, sm);
    std::vector<float> L(nsm * 64); std::vector<int> S(nsm);
    cudaMemcpy(L.data(), lat, nsm * 64 * 4, cudaMemcpyDeviceToHost); cudaMemcpy(S.data(), sm, nsm * 4, cudaMemcpyDeviceToHost);
    float mn = 1e9, mx = 0; for (int b = 0; b < nsm; b++) { mn = std::min(mn, L[b * 64]); mx = std::max(mx, L[b * 64]); }
    const float thr = 0.5f * (mn + mx);
    std::vector<int> die(1024, 0), bd(nsm); for (int b = 0; b < nsm; b++) { bd[b] = L[b * 64] > thr; die[S[b]] = bd[b]; }
    int pg[2] = {-1, -1};
    for (int j = 0; j < 64; j++) {
      double a0 = 0, a1 = 0; int n0 = 0, n1 = 0;
      for (int b = 0; b < nsm; b++) { if (bd[b]) { a1 += L[b * 64 + j]; n1++; } else { a0 += L[b * 64 + j]; n0++; } }
      const int h = (a0 / n0 < a1 / n1) ? 0 : 1;
      if (pg[h] < 0) pg[h] = j;
    }
    printf("die split %d/%d, counter pages %d %d\n", (int)std::count(bd.begin(), bd.end(), 0), (int)std::count(bd.begin(), bd.end(), 1), pg[0], pg[1]);
    int* d_die; cudaMalloc(&d_die, 1024 * 4); cudaMemcpy(d_die, die.data(), 1024 * 4, cudaMemcpyHostToDevice);
    unsigned* c0 = pool + pg[0] * 1024; unsigned* c1 = pool + pg[1] * 1024;
    cudaFuncSetAttribute(persist_die, cudaFuncAttributeMaxDynamicSharedMemorySize, 16 * CH);
    timeit([&] { cudaMemsetAsync(pool, 0, 64 * 4096); persist_die<<<nsm, 512, 16 * CH>>>(buf, per_sm, c0, c1, d_die, ntok, out); },
           "persistent continuous ring + DEFER + DIE2");
  }
  {
    // reuse die classification from the DIE2 block above (pool / d_die / c0 / c1 are re-derived here)
    unsigned* pool2; cudaMalloc(&pool2, 64 * 4096); cudaMemset(pool2, 0, 64 * 4096);
    float* lat2; cudaMalloc(&lat2, 148 * 64 * 4); int* sm2; cudaMalloc(&sm2, 148 * 4);
    for (int a = 0; a < nsm; a++) diep<<<nsm, 32>>>(pool2, 64, a, lat2, sm2);
    std::vector<float> L(nsm * 64); std::vector<int> S(nsm);
    cudaMemcpy(L.data(), lat2, nsm * 64 * 4, cudaMemcpyDeviceToHost); cudaMemcpy(S.data(), sm2, nsm * 4, cudaMemcpyDeviceToHost);
    float mn = 1e9, mx = 0; for (int b = 0; b < nsm; b++) { mn = std::min(mn, L[b * 64]); mx = std::max(mx, L[b * 64]); }
    const float thr = 0.5f * (mn + mx);
    std::vector<int> die(1024, 0), bd(nsm); for (int b = 0; b < nsm; b++) { bd[b] = L[b * 64] > thr; die[S[b]] = bd[b]; }
    int pg[2] = {-1, -1};
    for (int j = 0; j < 64; j++) {
      double a0 = 0, a1 = 0; int n0 = 0, n1 = 0;
      for (int b = 0; b < nsm; b++) { if (bd[b]) { a1 += L[b * 64 + j]; n1++; } else { a0 += L[b * 64 + j]; n0++; } }
      const int h = (a0 / n0 < a1 / n1) ? 0 : 1; if (pg[h] < 0) pg[h] = j;
    }
    int* d_die; cudaMalloc(&d_die, 1024 * 4); cudaMemcpy(d_die, die.data(), 1024 * 4, cudaMemcpyHostToDevice);
    unsigned* c0 = pool2 + pg[0] * 1024; unsigned* c1 = pool2 + pg[1] * 1024;
    cudaFuncSetAttribute(persist_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 16 * CH + 8 * 4096);
    for (int K : {1, 2, 4, 8}) {
      char nm[64]; snprintf(nm, 64, "persistent DIE2 + K=%d tensor-core (mma) compute", K);
      timeit([&] { cudaMemsetAsync(pool2, 0, 64 * 4096); persist_k<<<nsm, 512, 16 * CH + 8 * 4096>>>(buf, per_sm, c0, c1, d_die, ntok, out, K); }, nm);
    }
  }
  // PDL chain in a CUDA graph; smem per stage kernel <= ~110KB so two kernels co-reside per SM
  for (int nw : {8, 12, 16}) {
    void* kp = nw == 8 ? (void*)stage_k<8> : (nw == 12 ? (void*)stage_k<12> : (void*)stage_k<16>);
    const int smb = nw == 16 ? 200 * 1024 : nw * CH;  // nw==16: 200KB smem -> no co-residency
    cudaFuncSetAttribute(kp, cudaFuncAttributeMaxDynamicSharedMemorySize, smb);
    cudaStream_t st; cudaStreamCreate(&st);
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
    for (int t = 0; t < ntok; t++) {
      size_t off = 0;
      for (int s = 0; s < NST; s++) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(nsm); cfg.blockDim = dim3(nw * 32); cfg.dynamicSmemBytes = smb; cfg.stream = st;
        cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at; cfg.numAttrs = 1;
        int bytes = stage_bytes(s);
        if (nw == 8) cudaLaunchKernelEx(&cfg, stage_k<8>, (const uint8_t*)buf, per_sm, off, bytes, out);
        else if (nw == 12) cudaLaunchKernelEx(&cfg, stage_k<12>, (const uint8_t*)buf, per_sm, off, bytes, out);
        else cudaLaunchKernelEx(&cfg, stage_k<16>, (const uint8_t*)buf, per_sm, off, bytes, out);
        off += bytes;
      }
    }
    cudaStreamEndCapture(st, &g);
    cudaGraphInstantiate(&ge, g, 0);
    char name[64]; snprintf(name, 64, "PDL graph chain (%d x 8KB per kernel)", nw);
    for (int i = 0; i < 2; i++) { cudaGraphLaunch(ge, st); }
    cudaStreamSynchronize(st);
    std::vector<float> ts;
    for (int i = 0; i < 5; i++) { cudaEventRecord(a, st); cudaGraphLaunch(ge, st); cudaEventRecord(b, st); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); ts.push_back(ms); }
    std::sort(ts.begin(), ts.end());
    printf("%-40s %.1f us/token  (%s)\n", name, ts[2] * 1e3 / ntok, cudaGetErrorString(cudaGetLastError()));
  }
  // pure streaming floor (no hops): persistent with hop check disabled is approximated by one stage of all bytes
  printf("roofline at 7.2TB/s: %.1f us/token\n", per_sm * nsm / 7.2e12 * 1e6);
}
