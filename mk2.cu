// Llama-3.2-1B batch-1 decode megakernel for B200 (sm_100a) -- v2.
// Every SM owns a pre-laid-out contiguous weight stream in exact consumption order.
// The stream is cut into variable-size chunks; chunk c (global index across tokens) goes to ring slot c%16
// and is processed only by consumer warp c%16. One loader lane streams chunks with cp.async.bulk and never
// waits on activations. Cross-SM dependencies: monotonic global counters, 3 per layer.
//   A: RMSnorm + QKV(+RoPE, KV append)     chunks = one q/k/v row pair (8KB)
//   B: attention per kv group (redundant per SM) + O-proj split-K by group   chunks = 8 rows x 256 cols (4KB)
//   C: RMSnorm + gate/up pair (8KB chunks) -> SiLU -> down (column blocks of 64 cols x c_n)
//   LM: final norm + LM head (3 rows / chunk) + argmax; last-arriving SM publishes the next token.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

#define NCW 16
#ifdef DIE2DC
#ifndef CTMA
#define CTMA
#endif
#endif
#ifndef L2W0
#define L2W0 12
#endif
#ifndef PFD
#define PFD 0
#endif
#define NT (NCW * 32)
#ifndef SLOTB
#if RPC == 2
#define SLOTB 9216
#else
#define SLOTB 13312
#endif
#endif
#define HID 2048
#define NLAYER 16
#define NKVH 8
#define HDIM 64
#define ATT_W 68
#define NDB 32  // down column blocks (64 cols each)
#ifndef RPC
#define RPC 3   // 4KB rows per chunk for A / G / LM
#endif
#ifndef RPCA
#define RPCA RPC
#endif
#ifndef RPCG
#define RPCG RPC
#endif
#ifndef LMR
#define LMR RPC
#endif
#ifdef BSEP
#define BMAXB 61440  // separate smem region for the O-proj weights (<=120 rows x 512B)
#endif
#ifndef BROWS
#define BROWS 24  // O-proj rows (512B each) per chunk, multiple of 8
#endif

struct SMMeta {
  int a_row0, a_n, b_grp, b_row0, b_n, c_j0, c_n, v_row0, v_n, m_off, m_n, pad0;
  long long stream_off, stream_bytes;
};

struct Params {
  const uint8_t* streams;
  const SMMeta* meta;
  const uint16_t* embed;
  const uint16_t* attn_norm;
  const uint16_t* mlp_norm;
  const uint16_t* final_norm;
  const float* rope_cos;
  const float* rope_sin;
  uint16_t* kcache;
  uint16_t* vcache;
  float* qbuf;
  float* Mp;
  float* M;
  float* dB;
  float* dC;
  unsigned* cnt;
  float* lm_val;
  int* lm_idx;
  int* tokens;
  float* logits;
  float* dbg;
  unsigned long long* tim;
  const int* smap;  // smid -> meta index
  unsigned long long* stat;  // optional [nsm(meta idx)][4]: accumulated ns in stage C, LM
  int pos0, ntok, maxlen, nsm;
  float eps, attn_scale;
  int vocab, pad;
  unsigned* const* cpg;  // DIE2: [2][24] counter pages, page table per die (each page homed in that die's L2)
  const int* smdie;      // DIE2: smid -> die
  float* const* vtab;    // DIE2D: [buf(dB,dC)][par][layer][die][half] -> 4KB page homed on that die
  const uint16_t* pool_w;  // LMSTEAL: LM rows [pool_row0, vocab) (row-major bf16), stolen in 2-row units
  int pool_row0, pool_units;
  unsigned long long* ll;  // LLQKV: [3072] (tag << 32 | float bits) of the RoPE'd q/k/v rows of the current layer
};

// ------------------------------------------------------------------ PTX helpers
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int cnt) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  asm volatile(
      "{\n .reg .pred p;\n W_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra W_%=;\n}" ::"r"(
          smem_u32(b)),
      "r"(phase)
      : "memory");
}
__device__ __forceinline__ void tma_load_1d(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   smem_u32(dst)),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}
__device__ __forceinline__ void tma_load_1d_hint(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
      : "memory");
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_release_add(unsigned* p, unsigned v) {
#ifdef RELAXED_SIGNAL
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ unsigned atom_acqrel_add(unsigned* p, unsigned v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ void st_release(unsigned* p, unsigned v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red_add_v2(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" ::"l"(p), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ void cbar() { asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory"); }
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// reduce 8 per-lane values across the warp; returns in lane l the total of value index r(l) =
// 4*bit4(l) + 2*bit3(l) + bit2(l)  (lanes with l%4==0 hold distinct rows 0..7)
__device__ __forceinline__ float warp_sum8(float* v, int lane) {
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const bool hi = lane & 16;
    const float send = hi ? v[k] : v[k + 4], keep = hi ? v[k + 4] : v[k];
    v[k] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const bool hi = lane & 8;
    const float send = hi ? v[k] : v[k + 2], keep = hi ? v[k + 2] : v[k];
    v[k] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
  }
  {
    const bool hi = lane & 4;
    const float send = hi ? v[0] : v[1], keep = hi ? v[1] : v[0];
    v[0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
  }
  v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
  v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
  return v[0];
}
// transposed 2-value warp reduction: lanes 0..15 end with sum(a), lanes 16..31 with sum(b) (5 shuffles)
__device__ __forceinline__ float warp_sum2t(float a, float b, int lane) {
  const bool hi = lane & 16;
  float x = (hi ? b : a) + __shfl_xor_sync(0xffffffffu, hi ? a : b, 16);
#pragma unroll
  for (int o = 8; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

// mixed-precision FMA: bf16 x bf16 + f32 -> f32 (native FHFMA.BF16 on sm_100), selecting 16-bit halves
#define FBF_DEF(NAME, SA, SB)                                                                          \
  __device__ __forceinline__ float NAME(uint32_t a, uint32_t b, float c) {                             \
    float r;                                                                                           \
    asm("{\n .reg .b16 a0, a1, b0, b1;\n mov.b32 {a0, a1}, %1;\n mov.b32 {b0, b1}, %2;\n"            \
        " fma.rn.f32.bf16 %0, " SA ", " SB ", %3;\n}"                                                 \
        : "=f"(r) : "r"(a), "r"(b), "f"(c));                                                           \
    return r;                                                                                          \
  }
FBF_DEF(fbf_ll, "a0", "b0")
FBF_DEF(fbf_hh, "a1", "b1")
FBF_DEF(fbf_lh, "a0", "b1")
FBF_DEF(fbf_hl, "a1", "b0")
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

__device__ __forceinline__ float dot2048_regs(const uint4* v, const uint32_t* xr) {
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    a0 = fbf_ll(v[k].x, xr[k * 4 + 0], a0);
    a1 = fbf_hh(v[k].x, xr[k * 4 + 0], a1);
    a2 = fbf_ll(v[k].y, xr[k * 4 + 1], a2);
    a3 = fbf_hh(v[k].y, xr[k * 4 + 1], a3);
    a0 = fbf_ll(v[k].z, xr[k * 4 + 2], a0);
    a1 = fbf_hh(v[k].z, xr[k * 4 + 2], a1);
    a2 = fbf_ll(v[k].w, xr[k * 4 + 3], a2);
    a3 = fbf_hh(v[k].w, xr[k * 4 + 3], a3);
  }
  return (a0 + a1) + (a2 + a3);
}
// dot of a 2048-wide bf16 row (smem) with the lane-private packed bf16 activation slice xr[32]
__device__ __forceinline__ float dot2048(const uint8_t* row, const uint32_t* xr, int lane) {
#ifdef NOCOMPUTE
  return __uint_as_float(*(const uint32_t*)(row + lane * 16) & 0x3f800000u) * __uint_as_float(xr[0] & 0x3f800000u);
#endif
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const uint4 v = *(const uint4*)(row + k * 512 + lane * 16);
    a0 = fbf_ll(v.x, xr[k * 4 + 0], a0);
    a1 = fbf_hh(v.x, xr[k * 4 + 0], a1);
    a2 = fbf_ll(v.y, xr[k * 4 + 1], a2);
    a3 = fbf_hh(v.y, xr[k * 4 + 1], a3);
    a0 = fbf_ll(v.z, xr[k * 4 + 2], a0);
    a1 = fbf_hh(v.z, xr[k * 4 + 2], a1);
    a2 = fbf_ll(v.w, xr[k * 4 + 3], a2);
    a3 = fbf_hh(v.w, xr[k * 4 + 3], a3);
  }
  return (a0 + a1) + (a2 + a3);
}

#ifdef DIE2
#define CNT(i) (sm.cpg[sm.mydie][(i) >> 5] + ((i) & 31) * 32)
#define VP(buf, pr, l_, d_, e) (sm.vt[((((buf) * 2 + (pr)) * 16 + (l_)) * 2 + (d_)) * 2 + ((e) >> 10)] + ((e) & 1023))
#define CNTO(i) (sm.cpg[sm.mydie ^ 1][(i) >> 5] + ((i) & 31) * 32)
#else
#define CNT(i) (p.cnt + (i) * 32)
#endif
#ifndef NDC
#define NDC 1
#endif
#define NH1 32
#ifdef HEAD1
#define BRB 128   // O-proj row bytes (64 cols of one head)
#ifndef BRC
#define BRC 64    // O-proj rows per chunk
#endif
#else
#define BRB 512
#define BRC BROWS
#endif
#ifdef NOPFENCE
#define PFENCE() do { } while (0)
#else
#define PFENCE() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#endif
#if defined(KVKEEP)
// K/V cache reads/writes marked L2 evict_last: the (small) cache stays L2-resident under the evict_first weight stream
__device__ __forceinline__ uint4 kvld(const uint4* a, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a), "l"(pol));
  return v;
}
__device__ __forceinline__ unsigned kvld(const unsigned* a, uint64_t pol) {
  unsigned v;
  asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(a), "l"(pol));
  return v;
}
#define KVLD(a) kvld((a), kvpol)
#elif defined(KVL1)
#define KVLD __ldg
#else
#define KVLD __ldcg
#endif
#ifdef TIMING
#define TREC(t_, ev_, k_)                                                                         \
  do {                                                                                            \
    if (p.tim && threadIdx.x == SIG_T)                                                                \
      p.tim[(((size_t)blockIdx.x * p.ntok + (t_)) * 49 + (ev_)) * 8 + (k_)] = gtime();            \
  } while (0)
#define TACQ(t_, ev_, st_)                                                                          \
  do {                                                                                              \
    if (p.tim && threadIdx.x == SIG_T) {                                                            \
      p.tim[(((size_t)blockIdx.x * p.ntok + (t_)) * 49 + (ev_)) * 8 + 7] = sm.acqw[st_];            \
      sm.acqw[st_] = 0;                                                                             \
    }                                                                                               \
  } while (0)
#else
#define TREC(t_, ev_, k_) do { } while (0)
#define TACQ(t_, ev_, st_) do { } while (0)
#endif

#ifndef SIG_T
#define SIG_T 1
#endif
__device__ __forceinline__ void wait_counter(const unsigned* c, unsigned target) {
#ifdef POLLALL
  // every warp polls (each stage is already preceded by a block barrier), no block barrier on the critical path
  if ((threadIdx.x & 31) == 0) {
    while (ld_acquire(c) < target) {
    }
  }
  __syncwarp();
#else
  if (threadIdx.x == SIG_T) {
#ifdef POLLRELAX
    // relaxed poll: no L1 invalidation (keeps L1-cached immutable K/V); all cross-SM data is read with ld.cg (L2)
    // after the loop's branch resolves, so it observes the producers' release-ordered writes.
    unsigned v;
    do { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory"); } while (v < target);
#else
    while (ld_acquire(c) < target) {
    }
#endif
  }
  cbar();
#endif
}
__device__ __forceinline__ void signal_counter(unsigned* c) {
  cbar();
  if (threadIdx.x == SIG_T) {
#ifdef STRONG_FENCE
    __threadfence();
#endif
    red_release_add(c, 1u);
  }
}

// shared state
#ifdef XTMA
#define XTMA_FETCH(dst4, gsrc)                                                                              \
  do {                                                                                                     \
    if (threadIdx.x == SIG_T) {                                                                            \
      asm volatile("fence.proxy.async.global;" ::: "memory");                                             \
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                        \
      mbar_expect_tx(&bfull, HID * 4);                                                                     \
      tma_load_1d_hint(sm.xs, (gsrc), HID * 4, &bfull, pol_n);                                             \
    }                                                                                                      \
    mbar_wait(&bfull, xph & 1);                                                                            \
    xph++;                                                                                                 \
    dst4 = *(const float4*)(sm.xs + 4 * tid);                                                              \
  } while (0)
#endif

#ifdef DIE2
// one release fence, then bump this counter's copy in both dies' L2 (pollers read their own die's copy)
#define REL_CNT(i)                                                                                         \
  do {                                                                                                     \
    asm volatile("fence.acq_rel.gpu;" ::: "memory");                                                      \
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(CNTO(i)) : "memory");                    \
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(CNT(i)) : "memory");                     \
  } while (0)
#else
#define REL_CNT(i) red_release_add(CNT(i), 1u)
#endif

#ifdef LLQKV
__device__ __forceinline__ void ll_st(unsigned long long* a, float v, unsigned tag) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(a), "l"(((unsigned long long)tag << 32) | __float_as_uint(v)) : "memory");
}
__device__ __forceinline__ unsigned long long ll_ld(const unsigned long long* a) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
  return v;
}
#endif

struct Smem {
  float xs[HID];
  float scratch[NCW * ATT_W];
  float qs[256];
  float ao[256];
  uint16_t sj[128];
  float raw[256];  // stage A raw q/k/v dots (<=24) and stage C gate/up dots (<=128)
  float misc[64];
  unsigned acqw[4];
#ifdef BSEP
  uint8_t bw[BMAXB];
#endif
#ifdef WARPNORM
  float xbuf[2][HID];
  uint16_t gs[HID];
#endif
  unsigned sjtag[128];
#ifdef BTMA
  __align__(16) float obuf[640];
#endif
  SMMeta me;
  int midx;
#ifdef DIE2
  unsigned* cpg[2][24];
  int mydie;
#endif
#ifdef DIE2D
  float* vt[256];
#endif
};

// Load residual x (two fp32 buffers summed, or embedding), write my materialized slice, RMS-normalize with weight w,
// leave normalized vector in xs and lane-private slice in xr.
__device__ __forceinline__ void prep_norm(float4 x, float* mat_dst, const uint2 g, float eps, Smem& sm,
                                          uint32_t* xr, int tid, int warp, int lane) {
  if (mat_dst) {
    const int e = 4 * tid, m0 = sm.me.m_off, m1 = sm.me.m_off + sm.me.m_n;
    if (e + 3 >= m0 && e < m1) {
      if (e + 0 >= m0 && e + 0 < m1) mat_dst[e + 0] = x.x;
      if (e + 1 >= m0 && e + 1 < m1) mat_dst[e + 1] = x.y;
      if (e + 2 >= m0 && e + 2 < m1) mat_dst[e + 2] = x.z;
      if (e + 3 >= m0 && e + 3 < m1) mat_dst[e + 3] = x.w;
    }
  }
  float ss = warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
  if (lane == 0) sm.misc[warp] = ss;
#ifdef DEFNORM
  // deferred RMSNorm: matvecs run on bf16(g*x); consumers multiply dot results by r = norm_r() afterwards
  *(float4*)(sm.xs + 4 * tid) = make_float4(x.x * bf_lo(g.x), x.y * bf_hi(g.x), x.z * bf_lo(g.y), x.w * bf_hi(g.y));
  cbar();
#else
  cbar();
  ss = 0.f;
#pragma unroll
  for (int i = 0; i < NCW; i++) ss += sm.misc[i];
  const float r = rsqrtf(ss * (1.f / HID) + eps);
  *(float4*)(sm.xs + 4 * tid) =
      make_float4(x.x * r * bf_lo(g.x), x.y * r * bf_hi(g.x), x.z * r * bf_lo(g.y), x.w * r * bf_hi(g.y));
  cbar();
#endif
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const float4 u = *(const float4*)(sm.xs + k * 256 + lane * 8);
    const float4 v = *(const float4*)(sm.xs + k * 256 + lane * 8 + 4);
    xr[k * 4 + 0] = pack_bf2(u.x, u.y); xr[k * 4 + 1] = pack_bf2(u.z, u.w);
    xr[k * 4 + 2] = pack_bf2(v.x, v.y); xr[k * 4 + 3] = pack_bf2(v.z, v.w);
  }
}

__device__ __forceinline__ float norm_r(const Smem& sm, float eps) {
#ifdef DEFNORM
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < NCW; i++) ss += sm.misc[i];
  return rsqrtf(ss * (1.f / HID) + eps);
#else
  return 1.f;
#endif
}

#ifdef WARPNORM
// every warp builds its own packed bf16(g*x) slice (no block barrier); returns the RMSNorm scalar r.
// x = xin (smem, fp32) + delta (global, ld.cg) or the bf16 embedding row. Warps 0..7 store x into xout (smem).
__device__ __forceinline__ float warp_norm(const float* delta, const uint16_t* emb, const float* xin, float* xout,
                                           const uint16_t* gsm, float eps, uint32_t* xr, int warp, int lane) {
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const int base = k * 256 + lane * 8;
    float x[8];
    if (emb) {
      const uint4 e = __ldg((const uint4*)(emb + base));
      x[0] = bf_lo(e.x); x[1] = bf_hi(e.x); x[2] = bf_lo(e.y); x[3] = bf_hi(e.y);
      x[4] = bf_lo(e.z); x[5] = bf_hi(e.z); x[6] = bf_lo(e.w); x[7] = bf_hi(e.w);
    } else {
      const float4 a0 = *(const float4*)(xin + base), a1 = *(const float4*)(xin + base + 4);
      const float4 d0 = __ldcg((const float4*)(delta + base)), d1 = __ldcg((const float4*)(delta + base + 4));
      x[0] = a0.x + d0.x; x[1] = a0.y + d0.y; x[2] = a0.z + d0.z; x[3] = a0.w + d0.w;
      x[4] = a1.x + d1.x; x[5] = a1.y + d1.y; x[6] = a1.z + d1.z; x[7] = a1.w + d1.w;
    }
    const uint4 g = *(const uint4*)(gsm + base);
    xr[k * 4 + 0] = pack_bf2(x[0] * bf_lo(g.x), x[1] * bf_hi(g.x));
    xr[k * 4 + 1] = pack_bf2(x[2] * bf_lo(g.y), x[3] * bf_hi(g.y));
    xr[k * 4 + 2] = pack_bf2(x[4] * bf_lo(g.z), x[5] * bf_hi(g.z));
    xr[k * 4 + 3] = pack_bf2(x[6] * bf_lo(g.w), x[7] * bf_hi(g.w));
#pragma unroll
    for (int i = 0; i < 8; i++) ss = fmaf(x[i], x[i], ss);
    if (xout && warp == k) {
      *(float4*)(xout + base) = make_float4(x[0], x[1], x[2], x[3]);
      *(float4*)(xout + base + 4) = make_float4(x[4], x[5], x[6], x[7]);
    }
  }
  ss = warp_sum(ss);
  return rsqrtf(ss * (1.f / HID) + eps);
}
#endif

__device__ __forceinline__ float4 ld_sum2(const float* a, const float* b, int tid) {
  const float4 u = __ldcg((const float4*)a + tid);
  const float4 v = __ldcg((const float4*)b + tid);
  return make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
}

extern "C" __global__ void __launch_bounds__(NT, 1) mk_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint64_t full[NCW];
  __shared__ uint64_t bfull;
  uint8_t* ring = smem;
  Smem& sm = *(Smem*)(smem + NCW * SLOTB);

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    unsigned sid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sid));
    sm.midx = p.smap ? p.smap[sid] : blockIdx.x;
#ifdef DIE2
    sm.mydie = p.smdie[sid];
    for (int d = 0; d < 2; d++)
      for (int k = 0; k < 24; k++) sm.cpg[d][k] = p.cpg[d * 24 + k];
#endif
#ifdef DIE2D
    for (int k = 0; k < 256; k++) sm.vt[k] = p.vtab[k];
#endif
    for (int i = 0; i < 128; i++) sm.sjtag[i] = 0u;
    sm.me = p.meta[sm.midx];
    sm.acqw[0] = sm.acqw[1] = sm.acqw[2] = sm.acqw[3] = 0;
    for (int i = 0; i < NCW; i++) {
      mbar_init(&full[i], 1);
    }
    mbar_init(&bfull, 1);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();

  const int a_n = sm.me.a_n, b_n = sm.me.b_n, c_n = sm.me.c_n, v_n = sm.me.v_n;
  #ifdef BSEP
  const int nb = 0;
#else
  const int nb = (b_n + BRC - 1) / BRC;
#endif
  const int na = (a_n + RPCA - 1) / RPCA, ng = (2 * c_n + RPCG - 1) / RPCG, nv = (v_n + LMR - 1) / LMR;
  const int CL = na + nb + ng + NDB;            // chunks per layer
  const int CT = NLAYER * CL + nv;               // chunks per token
  const int LB = a_n * 4096 + b_n * BRB + c_n * 12288;  // bytes per layer

  // ---------------------------------------------------------------- self-loading warps
  // Chunk c lives in slot c%16 and is consumed by warp c%16; after consuming c, that warp issues c+16.
  const uint8_t* src = p.streams + sm.me.stream_off;
  const int total_chunks = CT * p.ntok;
  uint64_t pol;
#ifdef WEIGHT_EVICT_NORMAL
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
#else
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
#if defined(KEEPG) || defined(KEEPL)
#ifndef KEEPG0
#define KEEPG0 NCW
#endif
  uint64_t pol_keep;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_keep));
#endif
  auto chunk_loc = [&](int c, uint32_t& off, uint32_t& bytes) {
    int r = c % CT;
    if (r < NLAYER * CL) {
      const int l = r / CL;
      r -= l * CL;
      const uint32_t lo = (uint32_t)l * LB;
      if (r < na) { off = lo + r * (RPCA * 4096); bytes = min(RPCA, a_n - RPCA * r) * 4096; }
      else if (r < na + nb) { off = lo + a_n * 4096 + (r - na) * (BRC * BRB); bytes = min(BRC, b_n - (r - na) * BRC) * BRB; }
      else if (r < na + nb + ng) {
        const int i = r - na - nb;
        off = lo + a_n * 4096 + b_n * BRB + i * (RPCG * 4096);
        bytes = min(RPCG, 2 * c_n - RPCG * i) * 4096;
      } else {
        const int i = r - na - nb - ng;
        off = lo + a_n * 4096 + b_n * BRB + c_n * 8192 + i * c_n * 128;
        bytes = c_n * 128;
      }
    } else {
      r -= NLAYER * CL;
      off = (uint32_t)NLAYER * LB + r * (LMR * 4096);
      bytes = min(LMR, v_n - r * LMR) * 4096;
    }
  };
#ifdef INCLOC
  // per-warp incremental chunk position (each warp issues c, c+16, c+32, ... in order): no runtime divisions
  int il = 0, irr = warp, ir = warp;  // layer (NLAYER = LM part), index within layer/LM, index within token
  bool ifirst = true;
  auto chunk_loc_inc = [&](uint32_t& off, uint32_t& bytes) {
    if (!ifirst) {
      ir += NCW;
      if (ir >= CT) { ir -= CT; il = 0; irr = ir; while (irr >= CL) { irr -= CL; il++; } }
      else { irr += NCW; while (il < NLAYER && irr >= CL) { irr -= CL; il++; } }
    }
    ifirst = false;
    const int r = irr;
    if (il < NLAYER) {
      const uint32_t lo = (uint32_t)il * LB;
      if (r < na) { off = lo + r * (RPCA * 4096); bytes = min(RPCA, a_n - RPCA * r) * 4096; }
      else if (r < na + nb) { off = lo + a_n * 4096 + (r - na) * (BRC * BRB); bytes = min(BRC, b_n - (r - na) * BRC) * BRB; }
      else if (r < na + nb + ng) {
        const int i = r - na - nb;
        off = lo + a_n * 4096 + b_n * BRB + i * (RPCG * 4096);
        bytes = min(RPCG, 2 * c_n - RPCG * i) * 4096;
      } else {
        const int i = r - na - nb - ng;
        off = lo + a_n * 4096 + b_n * BRB + c_n * 8192 + i * c_n * 128;
        bytes = c_n * 128;
      }
    } else {
      off = (uint32_t)NLAYER * LB + r * (LMR * 4096);
      bytes = min(LMR, v_n - r * LMR) * 4096;
    }
  };
#endif
  auto issue = [&](int c) {
    if (c >= total_chunks) return;
    uint32_t off, bytes;
#ifdef INCLOC
    chunk_loc_inc(off, bytes);
#else
    chunk_loc(c, off, bytes);
#endif
#if PFD > 0
    if (c + PFD < total_chunks) {
      uint32_t poff, pbytes;
      chunk_loc(c + PFD, poff, pbytes);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src + poff), "r"(pbytes) : "memory");
    }
#endif
    uint64_t* fb = &full[c & (NCW - 1)];
    mbar_expect_tx(fb, bytes);
#ifdef KEEPL
    uint64_t usepol = pol;
    if (c % CT >= NLAYER * CL + nv - KEEPL) usepol = pol_keep;  // last KEEPL LM chunks stay L2-resident across tokens
    tma_load_1d_hint(ring + (c & (NCW - 1)) * SLOTB, src + off, bytes, fb, usepol);
#elif defined(KEEPG)
    uint64_t usepol = pol;
    {
      const int rr = c % CT;
      if (rr < NLAYER * CL) {
        const int ri = rr % CL;
        if (ri >= na + nb + KEEPG0 && ri < na + nb + KEEPG0 + KEEPG) usepol = pol_keep;
      }
    }
    tma_load_1d_hint(ring + (c & (NCW - 1)) * SLOTB, src + off, bytes, fb, usepol);
#else
    tma_load_1d_hint(ring + (c & (NCW - 1)) * SLOTB, src + off, bytes, fb, pol);
#endif
  };
  if (lane == 0) issue(warp);
#ifdef BSEP
  auto issue_b = [&](int t2, int l2) {
    if (t2 >= p.ntok) return;
    const uint32_t off = (uint32_t)l2 * LB + a_n * 4096, bytes = b_n * 512;
    mbar_expect_tx(&bfull, bytes);
    tma_load_1d_hint(sm.bw, src + off, bytes, &bfull, pol);
  };
  if (threadIdx.x == 0) issue_b(0, 0);
#endif

  // ---------------------------------------------------------------- consumers
  const int tid = threadIdx.x;
  uint8_t* myslot = ring + warp * SLOTB;
  uint32_t xr[32];
#ifdef KVKEEP
  uint64_t kvpol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(kvpol));
#endif
#ifdef XTMA
  unsigned xph = 0;
  uint64_t pol_n;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_n));
#endif
  float4 xres;  // this thread's 4 elements of the residual stream (kept locally by every SM)
  int xcur = 0;
  int tokW = 0;
  float rnW = 1.f;
  unsigned long long* amax = (unsigned long long*)(p.cnt + 50 * 32);  // [2] packed argmax keys

#ifdef TIMING
#define ACQ(c)                                                                          \
  do {                                                                                  \
    const unsigned long long _t0 = gtime();                                             \
    mbar_wait(&full[warp], ((c) >> 4) & 1);                                             \
    if (lane == 0) atomicMax(&sm.acqw[acq_stage], (unsigned)(gtime() - _t0));           \
  } while (0)
#else
#define ACQ(c) mbar_wait(&full[warp], ((c) >> 4) & 1)
#endif
#define REL(c)                                                             \
  do {                                                                     \
    __syncwarp();                                                          \
    if (lane == 0) {                                                       \
      PFENCE();                                                            \
      issue((c) + NCW);                                                    \
    }                                                                      \
  } while (0)
#define FIRST(base) ((warp - (base)) & (NCW - 1))
  int pend = -1;  // deferred chunk issue (issued after the stage's release so the fence does not wait for it)
#ifdef DEFER
#ifndef DEFW
#define DEFW 0
#endif
#define REL_LAST(c, last)                                            \
  do {                                                               \
    if ((last) && !(acq_stage == 2 && warp < DEFW)) {                \
      __syncwarp();                                                  \
      if (lane == 0) {                                               \
        PFENCE();                                                    \
        pend = (c) + NCW;                                            \
      }                                                              \
    } else {                                                         \
      REL(c);                                                        \
    }                                                                \
  } while (0)
#define FLUSH_PEND()                          \
  do {                                        \
    cbar();                                   \
    if (lane == 0 && pend >= 0) issue(pend);  \
    pend = -1;                                \
  } while (0)
#else
#define REL_LAST(c, last) REL(c)
#define FLUSH_PEND() do { } while (0)
#endif
#ifndef FPL
#define FPL 0
#endif
// deferred refills issued without a block barrier, after the post-hop vector load has returned
#ifndef PFA
#define PFA 0
#endif
// L2 prefetch of a byte range of this SM's stream (16KB pieces), issued by one thread
#define PF_RANGE(off_, bytes_)                                                                              \
  do {                                                                                                     \
    for (uint32_t o_ = 0; o_ < (uint32_t)(bytes_); o_ += 16384u) {                                         \
      const uint32_t n_ = min(16384u, (uint32_t)(bytes_) - o_);                                            \
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src + (off_) + o_), "r"(n_) : "memory"); \
    }                                                                                                      \
  } while (0)
#define LATE_FLUSH()                         \
  do {                                       \
    if (lane == 0 && pend >= 0) issue(pend); \
    pend = -1;                               \
  } while (0)

  int acq_stage = 0;
#ifdef STATS
  unsigned long long st_c = 0, st_l = 0, st_t0 = 0;
#endif
  for (int t = 0; t < p.ntok; t++) {
    const int par = t & 1;
    const int pos = p.pos0 + t;
    const unsigned target = (unsigned)p.nsm * (unsigned)(t + 1);
#ifdef B_ATOMIC
    float* dBp = p.dB + (size_t)par * NLAYER * HID;
#else
    float* dBp = p.dB + (size_t)par * NLAYER * NKVH * HID;
#endif
    float* dCp = p.dC + (size_t)par * NLAYER * HID;
    const int S = pos + 1;

    for (int l = 0; l < NLAYER; l++) {
      const int cb = t * CT + l * CL;  // global chunk index of this layer's first chunk
      // ============================================================ Stage A
      TREC(t, 3 * l, 0);
#ifdef L2W
      // HBM idles during the latency-bound A/B stages: pull this layer's gate/up weights beyond the ring's reach into L2
      if (threadIdx.x == NT - 1) {
        const uint32_t g0 = (uint32_t)l * LB + a_n * 4096 + b_n * BRB;
        const uint32_t gb = (uint32_t)c_n * 8192;
        uint32_t o = min((uint32_t)L2W0 * 8192u, gb), e = min(o + (uint32_t)L2W * 1024u, gb + (uint32_t)c_n * 4096u);
        for (; o < e; o += 16384u) {
          const uint32_t n = min(16384u, e - o);
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src + g0 + o), "r"(n) : "memory");
        }
      }
#endif
      // loads that do not depend on the incoming data are issued before the wait (the acquire poll invalidates L1)
      const uint2 gnA = __ldg((const uint2*)(p.attn_norm + (size_t)l * HID) + tid);
#ifdef WARPNORM
      *(uint2*)(sm.gs + 4 * tid) = gnA;
      if (t == 0 && l == 0) cbar();
#endif
      float rope_c = 0.f, rope_s = 0.f;
      if (tid < (a_n >> 1)) {
#ifdef AGROUP
        const int RL0 = sm.me.a_row0 + 2 * tid - 384 * sm.me.b_grp;
        const int fi0 = ((RL0 < 256 ? RL0 : (RL0 - 256))) & 63;
#else
        const int fi0 = (sm.me.a_row0 + 2 * tid) & 63;
#endif
        rope_c = __ldg(p.rope_cos + (size_t)pos * 32 + (fi0 >> 1));
        rope_s = __ldg(p.rope_sin + (size_t)pos * 32 + (fi0 >> 1));
      }
      float4 x;
      if (l == 0) {
        int tok;
        if (t == 0) {
          tok = __ldcg(p.tokens);
        } else {
          wait_counter(CNT(3 * NLAYER), (unsigned)p.nsm * (unsigned)t);
          const unsigned long long key = __ldcg(amax + ((t - 1) & 1));
          tok = (int)(0xffffffffu - (unsigned)(key & 0xffffffffull));
          if (blockIdx.x == 0 && tid == 0) p.tokens[t] = tok;
        }
        TREC(t, 3 * l, 1);
        tokW = tok;
        const uint2 e = __ldg((const uint2*)(p.embed + (size_t)tok * HID) + tid);
        x = make_float4(bf_lo(e.x), bf_hi(e.x), bf_lo(e.y), bf_hi(e.y));
        {  // zero my slice of the other parity's delta buffers
          const int which = tid >> 8, rem = tid & 255;
          const int ll = rem >> 4, e0 = rem & 15;
#ifdef B_ATOMIC
          if (e0 < sm.me.m_n) {
#else
          if (which && e0 < sm.me.m_n) {
#endif
            float* buf = (which ? p.dC : p.dB) + ((size_t)(par ^ 1) * NLAYER + ll) * HID;
#if defined(DIE2D)
#ifndef DIE2DC
            if (which) buf[sm.me.m_off + e0] = 0.f; else
#endif
            { *VP(which, par ^ 1, ll, 0, sm.me.m_off + e0) = 0.f; *VP(which, par ^ 1, ll, 1, sm.me.m_off + e0) = 0.f; }
#else
            buf[sm.me.m_off + e0] = 0.f;
#endif
            if (which) {
#pragma unroll
              for (int cp = 1; cp < NDC; cp++) buf[(size_t)cp * 2 * NLAYER * HID + sm.me.m_off + e0] = 0.f;
            }
          }
        }
      } else {
        wait_counter(CNT(3 * (l - 1) + 2), target);
        TREC(t, 3 * l, 1);
#ifdef XTMA
        float4 d;
        XTMA_FETCH(d, dCp + (size_t)(l - 1) * HID);
#elif defined(DIE2DC)
        float4 d = __ldcg((const float4*)VP(1, par, l - 1, sm.mydie, 4 * tid));
#else
        float4 d = __ldcg((const float4*)(dCp + (size_t)(l - 1) * HID) + tid);
#endif
#pragma unroll
        for (int cp = 1; cp < NDC; cp++) {
          const float4 e = __ldcg((const float4*)(dCp + (size_t)cp * 2 * NLAYER * HID + (size_t)(l - 1) * HID) + tid);
          d.x += e.x; d.y += e.y; d.z += e.z; d.w += e.w;
        }
        x = make_float4(xres.x + d.x, xres.y + d.y, xres.z + d.z, xres.w + d.w);
      }
      xres = x;
#ifdef WPF
      // HBM is idle during the A/B window: pull this layer's first MLP chunks beyond the ring head into L2
      if (tid == 0) {
        uint64_t pl;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pl));
        const int g0 = cb + na + nb + NCW;  // first G chunk not covered by the ring at C start
        for (int c = g0; c < g0 + WPF && c < cb + CL; c++) {
          uint32_t poff, pbytes;
          chunk_loc(c, poff, pbytes);
          asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(src + poff), "r"(pbytes), "l"(pl)
                       : "memory");
        }
      }
#endif
#ifdef WARPNORM
      rnW = warp_norm(l == 0 ? nullptr : dCp + (size_t)(l - 1) * HID, l == 0 ? p.embed + (size_t)tokW * HID : nullptr,
                      sm.xbuf[xcur], sm.xbuf[xcur ^ 1], sm.gs, p.eps, xr, warp, lane);
      xcur ^= 1;
#else
      prep_norm(x, nullptr, gnA, p.eps, sm, xr, tid, warp, lane);
#if FPL >= 1
      LATE_FLUSH();
#endif
#endif
      TREC(t, 3 * l, 3);
      acq_stage = 0;
      for (int i = FIRST(cb); i < na; i += NCW) {
        ACQ(cb + i);
        const int nr = min(RPCA, a_n - RPCA * i);
        float d[RPCA];
#pragma unroll
        for (int r = 0; r < RPCA; r++) d[r] = (r < nr) ? dot2048(myslot + r * 4096, xr, lane) : 0.f;
        REL_LAST(cb + i, i + NCW >= na);
#if defined(R2T) && RPCA == 2
        {
          const float x = warp_sum2t(d[0], d[1], lane);
          if ((lane & 15) == 0 && (lane >> 4) < nr) sm.raw[2 * i + (lane >> 4)] = x;
        }
#else
#pragma unroll
        for (int r = 0; r < RPCA; r++) d[r] = warp_sum(d[r]);
        if (lane < nr) {
          float v = d[0];
#pragma unroll
          for (int r = 1; r < RPCA; r++) if (lane == r) v = d[r];
          sm.raw[RPCA * i + lane] = v;
        }
#endif
      }
      cbar();
      if (tid < (a_n >> 1)) {
#ifdef AGROUP
        // A rows are in group-major order: group g block = [q of heads 4g..4g+3 (256), k_g (64), v_g (64)]
        const int RL = sm.me.a_row0 + 2 * tid - 384 * sm.me.b_grp;
        const int R = RL < 256 ? 256 * sm.me.b_grp + RL
                               : (RL < 320 ? 2048 + 64 * sm.me.b_grp + (RL - 256) : 2560 + 64 * sm.me.b_grp + (RL - 320));
#else
        const int R = sm.me.a_row0 + 2 * tid;
#endif
#ifdef WARPNORM
        const float rn = rnW;
#else
        const float rn = norm_r(sm, p.eps);
#endif
        const float d0 = sm.raw[2 * tid] * rn, d1 = sm.raw[2 * tid + 1] * rn;
        if (R < 2560) {
          const int fi = (R & 63) >> 1;
          const float c = rope_c, s = rope_s;
          (void)fi;
          const float o0 = d0 * c - d1 * s;
          const float o1 = d1 * c + d0 * s;
#ifdef LLQKV
          ll_st(p.ll + R, o0, (unsigned)(t * NLAYER + l + 1));
          ll_st(p.ll + R + 1, o1, (unsigned)(t * NLAYER + l + 1));
#endif
          if (R < 2048) {
            *(float2*)(p.qbuf + R) = make_float2(o0, o1);
          } else {
            const int h = (R - 2048) >> 6;
            uint16_t* kp = p.kcache + (((size_t)(l * NKVH + h) * p.maxlen + pos) * HDIM) + (R & 63);
#ifdef KVKEEP
            asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;" ::"l"(kp), "r"((uint32_t)f2bf(o0) | ((uint32_t)f2bf(o1) << 16)), "l"(kvpol) : "memory");
#else
            *(uint32_t*)kp = (uint32_t)f2bf(o0) | ((uint32_t)f2bf(o1) << 16);
#endif
          }
        } else {
          const int h = (R - 2560) >> 6;
#ifdef LLQKV
          ll_st(p.ll + R, d0, (unsigned)(t * NLAYER + l + 1));
          ll_st(p.ll + R + 1, d1, (unsigned)(t * NLAYER + l + 1));
#endif
          uint16_t* vp = p.vcache + (((size_t)(l * NKVH + h) * p.maxlen + pos) * HDIM) + (R & 63);
#ifdef KVKEEP
          asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;" ::"l"(vp), "r"((uint32_t)f2bf(d0) | ((uint32_t)f2bf(d1) << 16)), "l"(kvpol) : "memory");
#else
          *(uint32_t*)vp = (uint32_t)f2bf(d0) | ((uint32_t)f2bf(d1) << 16);
#endif
        }
      }
      TREC(t, 3 * l, 4);
      cbar();
      TREC(t, 3 * l, 6);
#ifdef AGROUP
      if (threadIdx.x == SIG_T) REL_CNT(64 + l * NKVH + sm.me.b_grp);
#elif !defined(LLQKV)
      if (threadIdx.x == SIG_T) REL_CNT(3 * l + 0);
#endif
#ifndef EARLYKV
      FLUSH_PEND();
#endif
      TREC(t, 3 * l, 2);
      TACQ(t, 3 * l, 0);

      // ============================================================ Stage B
#ifdef BREG
      // copy my O-proj chunk (8 rows) into registers now and free the ring slot so MLP chunks prefetch during attention
      uint4 wb[8];
      const int bi_reg = FIRST(cb + na);
      if (bi_reg < nb) {
        ACQ(cb + na + bi_reg);
#pragma unroll
        for (int r = 0; r < 8; r++) wb[r] = *(const uint4*)(myslot + r * 512 + lane * 16);
        REL(cb + na + bi_reg);
      }
#endif
#ifdef HEAD1
      // one attention head per SM (b_grp = head 0..31): 16 warps split the positions of that head
      const int hh = sm.me.b_grp, g = hh >> 2;
      const uint16_t* Kb = p.kcache + ((size_t)(l * NKVH + g) * p.maxlen) * HDIM;
      const uint16_t* Vb = p.vcache + ((size_t)(l * NKVH + g) * p.maxlen) * HDIM;
#ifdef SPLITH
      // long context: the a_ng SMs of this head split the positions, then exchange partial softmax states
      const int a_ng = sm.me.pad0 & 255, a_gi = sm.me.pad0 >> 8;
      const bool asplit = S > SPLITH;
      const int apb = asplit ? (int)((long long)S * a_gi / a_ng) : 0;
      const int ape = asplit ? (int)((long long)S * (a_gi + 1) / a_ng) : S;
#else
      const int apb = 0, ape = S;
#endif
#ifdef ATTW
      // only as many warps as 32-position blocks: the per-warp cost is mostly fixed (reductions, 32-way PV unroll)
      const int nwa = max(1, min(NCW, (ape - apb + 31) >> 5));
      const int acs = (ape - apb + nwa - 1) / nwa;
      const int asb = warp < nwa ? apb + warp * acs : ape, ase = min(ape, asb + acs);
#else
      const int acs = (ape - apb + NCW - 1) / NCW;
      const int asb = apb + warp * acs, ase = min(ape, asb + acs);
#endif
      const int anv0 = max(0, min(32, ase - asb));
#ifdef AOREG
      float aoL[8];
#endif
      uint4 kreg[8];
      uint32_t vreg[32];
      {
        const int s = asb + lane;
        if (s < ase && s != pos) {
#pragma unroll
          for (int k = 0; k < 8; k++) kreg[k] = KVLD((const uint4*)(Kb + (size_t)s * HDIM) + k);
        }
#pragma unroll
        for (int j = 0; j < 32; j++)
          if (j < anv0 && asb + j != pos) vreg[j] = KVLD((const unsigned*)(Vb + (size_t)(asb + j) * HDIM) + lane);
      }
#ifdef EARLYKV
      FLUSH_PEND();
#endif
#ifdef L2WB
      // right after this SM's stage-A release: pull this layer's gate/up rows beyond the ring's reach into L2
      // (completes during the attention window, before the stage-B release has to drain it)
      if (threadIdx.x == NT - 1) {
        const uint32_t g0 = (uint32_t)l * LB + a_n * 4096 + b_n * BRB;
        const uint32_t gb = (uint32_t)c_n * 12288u;
        const uint32_t o0 = min((uint32_t)L2W0 * 8192u, gb), e = min(o0 + (uint32_t)L2WB * 1024u, gb);
        if (e > o0) PF_RANGE(g0 + o0, e - o0);
      }
#endif
      TREC(t, 3 * l + 1, 0);
#ifdef LLQKV
      // no global hop: warp 0 polls just this head's 64 q + group's 64 k + 64 v tagged words
      if (warp == 0) {
        const unsigned tag = (unsigned)(t * NLAYER + l + 1);
        const unsigned long long* aq = p.ll + hh * 64 + 2 * lane;
        const unsigned long long* ak = p.ll + 2048 + g * 64 + 2 * lane;
        const unsigned long long* av = p.ll + 2560 + g * 64 + 2 * lane;
        unsigned long long w0, w1, w2, w3, w4, w5;
        for (;;) {
          w0 = ll_ld(aq); w1 = ll_ld(aq + 1); w2 = ll_ld(ak); w3 = ll_ld(ak + 1); w4 = ll_ld(av); w5 = ll_ld(av + 1);
          const bool ok = (unsigned)(w0 >> 32) == tag && (unsigned)(w1 >> 32) == tag && (unsigned)(w2 >> 32) == tag &&
                          (unsigned)(w3 >> 32) == tag && (unsigned)(w4 >> 32) == tag && (unsigned)(w5 >> 32) == tag;
          if (__all_sync(0xffffffffu, ok)) break;
#ifdef LLSLEEP
          __nanosleep(LLSLEEP);
#endif
        }
        sm.qs[2 * lane] = __uint_as_float((unsigned)w0); sm.qs[2 * lane + 1] = __uint_as_float((unsigned)w1);
        sm.qs[64 + 2 * lane] = __uint_as_float((unsigned)w2); sm.qs[64 + 2 * lane + 1] = __uint_as_float((unsigned)w3);
        sm.qs[128 + 2 * lane] = __uint_as_float((unsigned)w4); sm.qs[128 + 2 * lane + 1] = __uint_as_float((unsigned)w5);
      }
      cbar();
      TREC(t, 3 * l + 1, 1);
      float* qw = sm.scratch + warp * ATT_W;
      *(float2*)(qw + 2 * lane) = *(const float2*)(sm.qs + 2 * lane);
      if (pos >= asb && pos < asb + anv0) {
        if (asb + lane == pos) {
#pragma unroll
          for (int k = 0; k < 8; k++) {
            const float* e = sm.qs + 64 + 8 * k;
            kreg[k] = make_uint4((uint32_t)f2bf(e[0]) | ((uint32_t)f2bf(e[1]) << 16), (uint32_t)f2bf(e[2]) | ((uint32_t)f2bf(e[3]) << 16),
                                 (uint32_t)f2bf(e[4]) | ((uint32_t)f2bf(e[5]) << 16), (uint32_t)f2bf(e[6]) | ((uint32_t)f2bf(e[7]) << 16));
          }
        }
        const uint32_t vn = (uint32_t)f2bf(sm.qs[128 + 2 * lane]) | ((uint32_t)f2bf(sm.qs[128 + 2 * lane + 1]) << 16);
#pragma unroll
        for (int j = 0; j < 32; j++)
          if (asb + j == pos) vreg[j] = vn;
      }
#else
      wait_counter(CNT(3 * l + 0), target);
      TREC(t, 3 * l + 1, 1);
      if (l == 0 && blockIdx.x == 0 && tid == 0) amax[(t + 1) & 1] = 0ull;
      float* qw = sm.scratch + warp * ATT_W;
      *(float2*)(qw + 2 * lane) = __ldcg((const float2*)(p.qbuf + hh * 64) + lane);
      if (pos >= asb && pos < asb + anv0) {
        if (asb + lane == pos) {
#pragma unroll
          for (int k = 0; k < 8; k++) kreg[k] = __ldcg((const uint4*)(Kb + (size_t)pos * HDIM) + k);
        }
#pragma unroll
        for (int j = 0; j < 32; j++)
          if (asb + j == pos) vreg[j] = __ldcg((const unsigned*)(Vb + (size_t)pos * HDIM) + lane);
      }
#endif
      __syncwarp();

      {
        float m_run = -INFINITY, l_run = 0.f, acc0 = 0.f, acc1 = 0.f;
        const float sc_mul = p.attn_scale * 1.4426950408889634f;
        for (int s0 = asb; s0 < ase; s0 += 32) {
          const int s = s0 + lane;
          const bool valid = s < ase;
          const int nvj = min(32, ase - s0);
          if (s0 != asb) {
            if (valid) {
#pragma unroll
              for (int k = 0; k < 8; k++) kreg[k] = __ldcg((const uint4*)(Kb + (size_t)s * HDIM) + k);
            }
#pragma unroll
            for (int j = 0; j < 32; j++)
              if (j < nvj) vreg[j] = __ldcg((const unsigned*)(Vb + (size_t)(s0 + j) * HDIM) + lane);
          }
          float sc = -INFINITY;
          if (valid) {
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) {
              const uint4 kv = kreg[k];
              const float4 q0 = *(const float4*)(qw + k * 8);
              const float4 q1 = *(const float4*)(qw + k * 8 + 4);
              d0 = fmaf(q0.x, bf_lo(kv.x), d0); d1 = fmaf(q0.y, bf_hi(kv.x), d1);
              d0 = fmaf(q0.z, bf_lo(kv.y), d0); d1 = fmaf(q0.w, bf_hi(kv.y), d1);
              d0 = fmaf(q1.x, bf_lo(kv.z), d0); d1 = fmaf(q1.y, bf_hi(kv.z), d1);
              d0 = fmaf(q1.z, bf_lo(kv.w), d0); d1 = fmaf(q1.w, bf_hi(kv.w), d1);
            }
            sc = (d0 + d1) * sc_mul;
          }
#ifdef TIMING
          if (__float_as_uint(sc) == 0x12345678u && p.dbg) p.dbg[1] = 1.f;  // scores (all K rows) landed
          __syncwarp();
          TREC(t, 3 * l + 1, 3);
#endif
          const float mn = fmaxf(m_run, warp_max(sc));
          const float corr = exp2f(m_run - mn);
          const float pv = valid ? exp2f(sc - mn) : 0.f;
          l_run = l_run * corr + warp_sum(pv);
          acc0 *= corr;
          acc1 *= corr;
          m_run = mn;
#pragma unroll
          for (int j = 0; j < 32; j++) {
            if (j < nvj) {
              const float pj = __shfl_sync(0xffffffffu, pv, j);
              acc0 = fmaf(pj, bf_lo(vreg[j]), acc0);
              acc1 = fmaf(pj, bf_hi(vreg[j]), acc1);
            }
          }
        }
        TREC(t, 3 * l + 1, 6);
        __syncwarp();
        *(float2*)(qw + 2 * lane) = make_float2(acc0, acc1);
        if (lane == 0) { qw[64] = m_run; qw[65] = l_run; }
        cbar();
#ifdef AOREG
        // short context: every warp combines the 8 output dims its lanes need (same arithmetic order as below),
        // so no second block barrier before the O-proj
#ifdef SPLITH
        if (!asplit)
#endif
        {
          float M = -INFINITY;
#pragma unroll
          for (int q = 0; q < NCW; q++) M = fmaxf(M, sm.scratch[q * ATT_W + 64]);
          float num[8], den = 0.f;
#pragma unroll
          for (int i = 0; i < 8; i++) num[i] = 0.f;
#pragma unroll
          for (int q = 0; q < NCW; q++) {
            const float e = exp2f(sm.scratch[q * ATT_W + 64] - M);
            const float4 a0 = *(const float4*)(sm.scratch + q * ATT_W + (lane & 7) * 8);
            const float4 a1 = *(const float4*)(sm.scratch + q * ATT_W + (lane & 7) * 8 + 4);
            num[0] = fmaf(a0.x, e, num[0]); num[1] = fmaf(a0.y, e, num[1]); num[2] = fmaf(a0.z, e, num[2]); num[3] = fmaf(a0.w, e, num[3]);
            num[4] = fmaf(a1.x, e, num[4]); num[5] = fmaf(a1.y, e, num[5]); num[6] = fmaf(a1.z, e, num[6]); num[7] = fmaf(a1.w, e, num[7]);
            den = fmaf(sm.scratch[q * ATT_W + 65], e, den);
          }
#pragma unroll
          for (int i = 0; i < 8; i++) aoL[i] = num[i] / den;
        }
#ifdef SPLITH
        if (asplit)
#endif
#endif
        if (tid < 64) {
          float M = -INFINITY;
#pragma unroll
          for (int q = 0; q < NCW; q++) M = fmaxf(M, sm.scratch[q * ATT_W + 64]);
          float num = 0.f, den = 0.f;
#pragma unroll
          for (int q = 0; q < NCW; q++) {
            const float e = exp2f(sm.scratch[q * ATT_W + 64] - M);  // empty part: m=-inf -> 0
            num = fmaf(sm.scratch[q * ATT_W + tid], e, num);
            den = fmaf(sm.scratch[q * ATT_W + 65], e, den);
          }
#ifdef SPLITH
          if (asplit) {
            float* pp = p.Mp + (((size_t)l * NH1 + hh) * 8 + a_gi) * 66;
            pp[tid] = num;
            if (tid == 0) { pp[64] = M; pp[65] = den; }
          } else
#endif
          sm.ao[tid] = num / den;
        }
#ifdef AOREG
#ifdef SPLITH
        if (asplit)
#endif
#endif
        cbar();
#ifdef SPLITH
        if (asplit) {
          const int ts0 = max(0, SPLITH - p.pos0);
          if (threadIdx.x == SIG_T) REL_CNT(192 + l * NH1 + hh);
          wait_counter(CNT(192 + l * NH1 + hh), (unsigned)a_ng * (unsigned)(t - ts0 + 1));
          if (tid < 64) {
            const float* pp0 = p.Mp + ((size_t)l * NH1 + hh) * 8 * 66;
            float M = -INFINITY;
            for (int q = 0; q < a_ng; q++) M = fmaxf(M, __ldcg(pp0 + q * 66 + 64));
            float num = 0.f, den = 0.f;
            for (int q = 0; q < a_ng; q++) {
              const float e = exp2f(__ldcg(pp0 + q * 66 + 64) - M);
              num = fmaf(__ldcg(pp0 + q * 66 + tid), e, num);
              den = fmaf(__ldcg(pp0 + q * 66 + 65), e, den);
            }
            sm.ao[tid] = num / den;
          }
          cbar();
#ifdef AOREG
#pragma unroll
          for (int i = 0; i < 8; i++) aoL[i] = sm.ao[(lane & 7) * 8 + i];
#endif
        }
#endif
      }
      TREC(t, 3 * l + 1, 4);
      acq_stage = 1;
      {
        // O-proj rows of this head: 128B rows, lane l covers row (l>>3) of a 4-row group, cols 8*(l&7)..+8
#ifdef AOREG
        const float4 u = make_float4(aoL[0], aoL[1], aoL[2], aoL[3]);
        const float4 v = make_float4(aoL[4], aoL[5], aoL[6], aoL[7]);
#else
        const float4 u = *(const float4*)(sm.ao + (lane & 7) * 8);
        const float4 v = *(const float4*)(sm.ao + (lane & 7) * 8 + 4);
#endif
        const uint32_t ar[4] = {pack_bf2(u.x, u.y), pack_bf2(u.z, u.w), pack_bf2(v.x, v.y), pack_bf2(v.z, v.w)};
        float* dst = dBp + (size_t)l * HID + sm.me.b_row0;
        const int cbB = cb + na;
#ifdef BSHARE
        // all warps share the O-proj rows of all B chunks (owners refill their slots after a block barrier)
        {
          const int ngr = (b_n + 3) >> 2;  // 4-row groups
          for (int gi = warp; gi < ngr; gi += NCW) {
            const int ci = gi / (BRC / 4), gq = gi % (BRC / 4);
            const int c = cbB + ci;
            mbar_wait(&full[c & (NCW - 1)], (c >> 4) & 1);
            const uint8_t* sl = ring + (c & (NCW - 1)) * SLOTB;
            const uint4 w = *(const uint4*)(sl + gq * 512 + lane * 16);
            float x = fbf_hh(w.x, ar[0], fbf_ll(w.x, ar[0], 0.f)) + fbf_hh(w.y, ar[1], fbf_ll(w.y, ar[1], 0.f)) +
                      fbf_hh(w.z, ar[2], fbf_ll(w.z, ar[2], 0.f)) + fbf_hh(w.w, ar[3], fbf_ll(w.w, ar[3], 0.f));
            x += __shfl_xor_sync(0xffffffffu, x, 1);
            x += __shfl_xor_sync(0xffffffffu, x, 2);
            x += __shfl_xor_sync(0xffffffffu, x, 4);
            const int row = gi * 4 + (lane >> 3);
            if ((lane & 7) == 0 && row < b_n) atomicAdd(dst + row, x);
          }
          cbar();  // everyone done reading the B chunks
          for (int i = FIRST(cbB); i < nb; i += NCW) {
            ACQ(cbB + i);  // (already complete) keeps the per-warp phase bookkeeping trivial
            REL_LAST(cbB + i, i + NCW >= nb);
          }
        }
        if (false)
#endif
        for (int i = FIRST(cbB); i < nb; i += NCW) {
          ACQ(cbB + i);
          const int nr = min(BRC, b_n - i * BRC);
          float res[BRC / 4];
#pragma unroll
          for (int q = 0; q < BRC / 4; q++) {
            res[q] = 0.f;
            if (q * 4 < nr) {
              const uint4 w = *(const uint4*)(myslot + q * 512 + lane * 16);
              res[q] = fbf_hh(w.x, ar[0], fbf_ll(w.x, ar[0], 0.f)) + fbf_hh(w.y, ar[1], fbf_ll(w.y, ar[1], 0.f)) +
                       fbf_hh(w.z, ar[2], fbf_ll(w.z, ar[2], 0.f)) + fbf_hh(w.w, ar[3], fbf_ll(w.w, ar[3], 0.f));
            }
          }
          REL_LAST(cbB + i, i + NCW >= nb);
#pragma unroll
          for (int q = 0; q < BRC / 4; q++) {
            float x = res[q];
            x += __shfl_xor_sync(0xffffffffu, x, 1);
            x += __shfl_xor_sync(0xffffffffu, x, 2);
            x += __shfl_xor_sync(0xffffffffu, x, 4);
#ifdef B4RED
            {
              const float x1 = __shfl_sync(0xffffffffu, x, 8), x2 = __shfl_sync(0xffffffffu, x, 16),
                          x3 = __shfl_sync(0xffffffffu, x, 24);
              if (lane == 0 && q * 4 < nr) {
                float* pd = dst + i * BRC + q * 4;
                if (q * 4 + 4 <= nr && (((uintptr_t)pd) & 15) == 0)
                  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(pd), "f"(x), "f"(x1), "f"(x2), "f"(x3) : "memory");
                else {
                  atomicAdd(pd, x);
                  if (q * 4 + 1 < nr) atomicAdd(pd + 1, x1);
                  if (q * 4 + 2 < nr) atomicAdd(pd + 2, x2);
                  if (q * 4 + 3 < nr) atomicAdd(pd + 3, x3);
                }
              }
            }
#else
            const int row = q * 4 + (lane >> 3);
#ifdef BTMA
            if ((lane & 7) == 0 && row < nr) sm.obuf[i * BRC + row] = x;
#else
            if ((lane & 7) == 0 && row < nr) atomicAdd(dst + i * BRC + row, x);
#endif
#endif
          }
        }
      }
#else
      const int g = sm.me.b_grp;
      const uint16_t* Kb = p.kcache + ((size_t)(l * NKVH + g) * p.maxlen) * HDIM;
      const uint16_t* Vb = p.vcache + ((size_t)(l * NKVH + g) * p.maxlen) * HDIM;
      // warp w: head h = w>>2 of the group, position quarter qi = w&3 (contiguous range), lane-per-position scores,
      // warp-local online softmax, lane-per-dim-pair PV. One block barrier to combine quarters.
      const int ah = warp >> 2, aq = warp & 3;
#ifdef SPLITA
      // long context: the ng SMs of the group split the positions, then exchange partial softmax states
      const int a_ng = sm.me.pad0 & 255, a_gi = sm.me.pad0 >> 8;
      const bool asplit = S > SPLITA;
      const int apb = asplit ? (int)((long long)S * a_gi / a_ng) : 0;
      const int ape = asplit ? (int)((long long)S * (a_gi + 1) / a_ng) : S;
#else
      const int apb = 0, ape = S;
#endif
      const int acs = (ape - apb + 3) >> 2;
      const int asb = apb + aq * acs, ase = min(ape, asb + acs);
      const int anv0 = max(0, min(32, ase - asb));
      uint4 kreg[8];
      uint32_t vreg[32];
#ifndef KV_AFTER
#ifdef POLLW15
      if (warp != NCW - 1)
#endif
      {
        const int s = asb + lane;
        if (s < ase && s != pos) {
#pragma unroll
          for (int k = 0; k < 8; k++) kreg[k] = KVLD((const uint4*)(Kb + (size_t)s * HDIM) + k);
        }
#ifndef V_AFTER
#pragma unroll
        for (int j = 0; j < 32; j++)
          if (j < anv0 && asb + j != pos) vreg[j] = KVLD((const unsigned*)(Vb + (size_t)(asb + j) * HDIM) + lane);
#endif
      }
#endif
#ifdef EARLYKV
      FLUSH_PEND();  // K/V preloads above were issued while stage A's release was draining
#endif
      TREC(t, 3 * l + 1, 0);
#ifdef AGROUP
      wait_counter(CNT(64 + l * NKVH + sm.me.b_grp), (unsigned)(sm.me.pad0 & 255) * (unsigned)(t + 1));
#else
      wait_counter(CNT(3 * l + 0), target);
#endif
#ifdef KV_AFTER
      {
        const int s = asb + lane;
        if (s < ase) {
#pragma unroll
          for (int k = 0; k < 8; k++) kreg[k] = KVLD((const uint4*)(Kb + (size_t)s * HDIM) + k);
        }
      }
#endif
#if defined(KV_AFTER) || defined(V_AFTER)
#pragma unroll
      for (int j = 0; j < 32; j++)
        if (j < anv0) vreg[j] = KVLD((const unsigned*)(Vb + (size_t)(asb + j) * HDIM) + lane);
#elif defined(POLLW15)
      if (warp == NCW - 1) {
        const int s = asb + lane;
        if (s < ase && s != pos) {
#pragma unroll
          for (int k = 0; k < 8; k++) kreg[k] = KVLD((const uint4*)(Kb + (size_t)s * HDIM) + k);
        }
#pragma unroll
        for (int j = 0; j < 32; j++)
          if (j < anv0 && asb + j != pos) vreg[j] = KVLD((const unsigned*)(Vb + (size_t)(asb + j) * HDIM) + lane);
      }
#endif
      TREC(t, 3 * l + 1, 1);
      if (l == 0 && blockIdx.x == 0 && tid == 0) amax[(t + 1) & 1] = 0ull;
      float* qw = sm.scratch + warp * ATT_W;  // per-warp: q[64] then later m,l,acc
      *(float2*)(qw + 2 * lane) = __ldcg((const float2*)(p.qbuf + g * 256 + ah * 64) + lane);
      if (pos >= asb && pos < asb + anv0) {
        if (asb + lane == pos) {
#pragma unroll
          for (int k = 0; k < 8; k++) kreg[k] = __ldcg((const uint4*)(Kb + (size_t)pos * HDIM) + k);
        }
#pragma unroll
        for (int j = 0; j < 32; j++)
          if (asb + j == pos) vreg[j] = __ldcg((const unsigned*)(Vb + (size_t)pos * HDIM) + lane);
      }
      __syncwarp();
      TREC(t, 3 * l + 1, 6);
#ifdef NOATT
      if (tid < 256) sm.ao[tid] = qw[0] * 0.f + 0.01f;
      cbar();
      if (false)
#endif
      {
        float m_run = -INFINITY, l_run = 0.f, acc0 = 0.f, acc1 = 0.f;
        const float sc_mul = p.attn_scale * 1.4426950408889634f;
        for (int s0 = asb; s0 < ase; s0 += 32) {
          const int s = s0 + lane;
          const bool valid = s < ase;
          const int nvj = min(32, ase - s0);
          if (s0 != asb) {
            if (valid) {
#pragma unroll
              for (int k = 0; k < 8; k++) kreg[k] = __ldcg((const uint4*)(Kb + (size_t)s * HDIM) + k);
            }
#pragma unroll
            for (int j = 0; j < 32; j++)
              if (j < nvj) vreg[j] = __ldcg((const unsigned*)(Vb + (size_t)(s0 + j) * HDIM) + lane);
          }
          float sc = -INFINITY;
          if (valid) {
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) {
              const uint4 kv = kreg[k];
              const float4 q0 = *(const float4*)(qw + k * 8);
              const float4 q1 = *(const float4*)(qw + k * 8 + 4);
              d0 = fmaf(q0.x, bf_lo(kv.x), d0); d1 = fmaf(q0.y, bf_hi(kv.x), d1);
              d0 = fmaf(q0.z, bf_lo(kv.y), d0); d1 = fmaf(q0.w, bf_hi(kv.y), d1);
              d0 = fmaf(q1.x, bf_lo(kv.z), d0); d1 = fmaf(q1.y, bf_hi(kv.z), d1);
              d0 = fmaf(q1.z, bf_lo(kv.w), d0); d1 = fmaf(q1.w, bf_hi(kv.w), d1);
            }
            sc = (d0 + d1) * sc_mul;
          }
          const float mn = fmaxf(m_run, warp_max(sc));
          const float corr = exp2f(m_run - mn);
          const float pv = valid ? exp2f(sc - mn) : 0.f;
          l_run = l_run * corr + warp_sum(pv);
          acc0 *= corr;
          acc1 *= corr;
          m_run = mn;
#pragma unroll
          for (int j = 0; j < 32; j++) {
            if (j < nvj) {
              const float pj = __shfl_sync(0xffffffffu, pv, j);
              acc0 = fmaf(pj, bf_lo(vreg[j]), acc0);
              acc1 = fmaf(pj, bf_hi(vreg[j]), acc1);
            }
          }
        }
        __syncwarp();
        *(float2*)(qw + 2 * lane) = make_float2(acc0, acc1);
        if (lane == 0) { qw[64] = m_run; qw[65] = l_run; }
        cbar();
        if (tid < 256) {
          const int h = tid >> 6, d = tid & 63;
          const float* w0 = sm.scratch + (h * 4) * ATT_W;
          float M = -INFINITY;
#pragma unroll
          for (int q = 0; q < 4; q++) M = fmaxf(M, w0[q * ATT_W + 64]);
          float num = 0.f, den = 0.f;
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const float e = exp2f(w0[q * ATT_W + 64] - M);  // empty quarter: m=-inf -> 0
            num = fmaf(w0[q * ATT_W + d], e, num);
            den = fmaf(w0[q * ATT_W + 65], e, den);
          }
#ifdef SPLITA
          if (asplit) {  // publish this SM's partial state (unnormalized) for head h
            float* pp = p.Mp + ((((size_t)l * NKVH + g) * 32 + a_gi) * 4 + h) * 66;
            pp[d] = num;
            if (d == 0) { pp[64] = M; pp[65] = den; }
          } else
#endif
          sm.ao[tid] = num / den;
        }
        cbar();
#ifdef SPLITA
        if (asplit) {
          const int ts0 = max(0, SPLITA - p.pos0);
          if (threadIdx.x == SIG_T) REL_CNT(192 + l * NKVH + g);
          wait_counter(CNT(192 + l * NKVH + g), (unsigned)a_ng * (unsigned)(t - ts0 + 1));
          if (tid < 256) {
            const int h = tid >> 6, d = tid & 63;
            const float* pp0 = p.Mp + (((size_t)l * NKVH + g) * 32 * 4 + h) * 66;
            float M = -INFINITY;
            for (int q = 0; q < a_ng; q++) M = fmaxf(M, __ldcg(pp0 + (size_t)q * 4 * 66 + 64));
            float num = 0.f, den = 0.f;
            for (int q = 0; q < a_ng; q++) {
              const float* pq = pp0 + (size_t)q * 4 * 66;
              const float e = exp2f(__ldcg(pq + 64) - M);
              num = fmaf(__ldcg(pq + d), e, num);
              den = fmaf(__ldcg(pq + 65), e, den);
            }
            sm.ao[tid] = num / den;
          }
          cbar();
        }
#endif
      }
      TREC(t, 3 * l + 1, 4);
      acq_stage = 1;
      {
        const float4 u = *(const float4*)(sm.ao + lane * 8);
        const float4 v = *(const float4*)(sm.ao + lane * 8 + 4);
        const uint32_t ar[4] = {pack_bf2(u.x, u.y), pack_bf2(u.z, u.w), pack_bf2(v.x, v.y), pack_bf2(v.z, v.w)};
#ifdef B_ATOMIC
        float* dst = dBp + (size_t)l * HID + sm.me.b_row0;
#else
        float* dst = dBp + ((size_t)l * NKVH + g) * HID + sm.me.b_row0;
#endif
#ifdef BSEP
        mbar_wait(&bfull, (unsigned)((t * NLAYER + l) & 1));
        for (int r = warp; r < b_n; r += NCW) {
          const uint4 w = *(const uint4*)(sm.bw + r * 512 + lane * 16);
          float v = fbf_hh(w.x, ar[0], fbf_ll(w.x, ar[0], 0.f)) + fbf_hh(w.y, ar[1], fbf_ll(w.y, ar[1], 0.f)) +
                    fbf_hh(w.z, ar[2], fbf_ll(w.z, ar[2], 0.f)) + fbf_hh(w.w, ar[3], fbf_ll(w.w, ar[3], 0.f));
          v = warp_sum(v);
#ifdef B_ATOMIC
          if (lane == 0) atomicAdd(dst + r, v);
#else
          if (lane == 0) dst[r] = v;
#endif
        }
#endif
        const int cbB = cb + na;
        for (int i = FIRST(cbB); i < nb; i += NCW) {
#ifndef BREG
          ACQ(cbB + i);
#endif
          const int ng8 = min(BROWS, b_n - i * BROWS) >> 3;
          float res[BROWS / 8];
#pragma unroll
          for (int q = 0; q < BROWS / 8; q++) {
            res[q] = 0.f;
            if (q < ng8) {
              float pr[8];
#pragma unroll
              for (int r = 0; r < 8; r++) {
#ifdef BREG
                const uint4 w = wb[r];
#else
                const uint4 w = *(const uint4*)(myslot + (q * 8 + r) * 512 + lane * 16);
#endif
                pr[r] = fbf_hh(w.x, ar[0], fbf_ll(w.x, ar[0], 0.f)) + fbf_hh(w.y, ar[1], fbf_ll(w.y, ar[1], 0.f)) +
                        fbf_hh(w.z, ar[2], fbf_ll(w.z, ar[2], 0.f)) + fbf_hh(w.w, ar[3], fbf_ll(w.w, ar[3], 0.f));
              }
#ifdef TRED
              res[q] = warp_sum8(pr, lane);  // lane l (l%4==0) holds row 4*b4+2*b3+b2
#else
#pragma unroll
              for (int r = 0; r < 8; r++) {
                const float v = warp_sum(pr[r]);
                if (lane == q * 8 + r) res[q] = v;
              }
#endif
            }
          }
#ifndef BREG
          REL_LAST(cbB + i, i + NCW >= nb);
#endif
#pragma unroll
          for (int q = 0; q < BROWS / 8; q++)
#ifdef TRED
            if (q < ng8 && (lane & 3) == 0)
              atomicAdd(dst + i * BROWS + q * 8 + (((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1)), res[q]);
#elif defined(B_ATOMIC)
            if (q < ng8 && (lane >> 3) == q) atomicAdd(dst + i * BROWS + lane, res[q]);
#else
            if (q < ng8 && (lane >> 3) == q) dst[i * BROWS + lane] = res[q];
#endif
        }
      }
#endif
      TREC(t, 3 * l + 1, 5);
#if defined(BTMA) && defined(HEAD1)
      // O-proj partial rows -> one TMA bulk add-reduce into the residual delta, then release
      cbar();
      if (threadIdx.x == SIG_T) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#ifdef DIE2D
        {
          const int r0 = sm.me.b_row0, r1 = sm.me.b_row0 + sm.me.b_n;
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int a = max(r0, h * 1024), b = min(r1, h * 1024 + 1024);
            if (a < b) {
#pragma unroll
              for (int d = 0; d < 2; d++)
                asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                             ::"l"(VP(0, par, l, d ^ sm.mydie ^ 1, a)), "r"(smem_u32(sm.obuf + (a - r0))), "r"((b - a) * 4) : "memory");
            }
          }
        }
#else
        float* dstb = dBp + (size_t)l * HID + sm.me.b_row0;
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                     ::"l"(dstb), "r"(smem_u32(sm.obuf)), "r"(sm.me.b_n * 4) : "memory");
#endif
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
        REL_CNT(3 * l + 1);
      }
#else
      cbar(); if (threadIdx.x == SIG_T) REL_CNT(3 * l + 1);
#endif
#if FPL >= 2
      cbar();
#else
      FLUSH_PEND();
#endif
#ifdef BSEP
      if (tid == 0) {  // all warps are done with bw (barriers above): load the next layer's O-proj weights
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (l + 1 < NLAYER) issue_b(t, l + 1); else issue_b(t + 1, 0);
      }
#endif
      TREC(t, 3 * l + 1, 2);
      TACQ(t, 3 * l + 1, 1);

      // ============================================================ Stage C
      TREC(t, 3 * l + 2, 0);
      const uint2 gnC = __ldg((const uint2*)(p.mlp_norm + (size_t)l * HID) + tid);
#ifdef WARPNORM
      *(uint2*)(sm.gs + 4 * tid) = gnC;
#endif
      wait_counter(CNT(3 * l + 1), target);
#ifdef LLQKV
      if (l == 0 && blockIdx.x == 0 && tid == 0) amax[(t + 1) & 1] = 0ull;  // every SM is past A0's key read
#endif
#ifdef STATS
  #ifdef STATS
    if (tid == 0 && p.stat) st_t0 = gtime();
#endif
#endif
      TREC(t, 3 * l + 2, 1);
      {
#if defined(B_ATOMIC) && defined(XTMA)
        float4 d;
        XTMA_FETCH(d, dBp + (size_t)l * HID);
#elif defined(B_ATOMIC) && defined(DIE2D)
        const float4 d = __ldcg((const float4*)VP(0, par, l, sm.mydie, 4 * tid));
#elif defined(B_ATOMIC)
        const float4 d = __ldcg((const float4*)(dBp + (size_t)l * HID) + tid);
#else
        float4 d = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 pg[NKVH];
#pragma unroll
        for (int gg = 0; gg < NKVH; gg++) pg[gg] = __ldcg((const float4*)(dBp + ((size_t)l * NKVH + gg) * HID) + tid);
#pragma unroll
        for (int gg = 0; gg < NKVH; gg++) { d.x += pg[gg].x; d.y += pg[gg].y; d.z += pg[gg].z; d.w += pg[gg].w; }
#endif
        x = make_float4(xres.x + d.x, xres.y + d.y, xres.z + d.z, xres.w + d.w);
        xres = x;
      }
#ifdef WARPNORM
      rnW = warp_norm(dBp + (size_t)l * HID, nullptr, sm.xbuf[xcur], sm.xbuf[xcur ^ 1], sm.gs, p.eps, xr, warp, lane);
      xcur ^= 1;
#else
      prep_norm(x, nullptr, gnC, p.eps, sm, xr, tid, warp, lane);
#if FPL >= 2
      LATE_FLUSH();
#endif
#endif
      TREC(t, 3 * l + 2, 3);
#if PFA >= 1
      // the next layer's QKV (and O-proj) rows are only TMA-issued after this stage's release: stage them in L2 now
      if (threadIdx.x == NT - 1 && l + 1 < NLAYER) {
        PF_RANGE((uint32_t)(l + 1) * LB, a_n * 4096);
#if PFA >= 2
        PF_RANGE((uint32_t)(l + 1) * LB + a_n * 4096, b_n * BRB);
#endif
      }
#endif
      acq_stage = 2;
      const int cbG = cb + na + nb;
      const unsigned sj_stamp = (unsigned)(t * NLAYER + l + 1);
      (void)sj_stamp;
      for (int i = FIRST(cbG); i < ng; i += NCW) {
        ACQ(cbG + i);
        const int nr = min(RPCG, 2 * c_n - RPCG * i);
        float d[RPCG];
#if defined(EARLYREL2)
        {
          d[0] = dot2048(myslot, xr, lane);
          uint4 w1[8];
#pragma unroll
          for (int k = 0; k < 8; k++) w1[k] = *(const uint4*)(myslot + 4096 + k * 512 + lane * 16);
          REL(cbG + i);
          d[1] = (nr > 1) ? dot2048_regs(w1, xr) : 0.f;
        }
#elif defined(EARLYREL) && RPCG == 2
        {
          uint4 w0[8], w1[8];
#pragma unroll
          for (int k = 0; k < 8; k++) {
            w0[k] = *(const uint4*)(myslot + k * 512 + lane * 16);
            w1[k] = *(const uint4*)(myslot + 4096 + k * 512 + lane * 16);
          }
          REL(cbG + i);  // slot contents are in registers: refill immediately
          d[0] = dot2048_regs(w0, xr);
          d[1] = (nr > 1) ? dot2048_regs(w1, xr) : 0.f;
        }
#else
#pragma unroll
        for (int r = 0; r < RPCG; r++) d[r] = (r < nr) ? dot2048(myslot + r * 4096, xr, lane) : 0.f;
        REL(cbG + i);
#endif
#if defined(R2T) && RPCG == 2
        {
          const float x = warp_sum2t(d[0], d[1], lane);
          if ((lane & 15) == 0 && (lane >> 4) < nr) sm.raw[2 * i + (lane >> 4)] = x;
        }
#else
#pragma unroll
        for (int r = 0; r < RPCG; r++) d[r] = warp_sum(d[r]);
#if defined(SJFLAG) && RPCG == 2
        if (lane == 0) {  // chunk i = (gate_i, up_i): produce s_i here and flag it (no block barrier)
          const float rn = norm_r(sm, p.eps);
          const float gg = d[0] * rn, uu = d[1] * rn;
          sm.sj[i] = (uint16_t)(pack_bf2(gg / (1.f + __expf(-gg)) * uu, 0.f) & 0xffffu);
          __threadfence_block();
          *(volatile unsigned*)&sm.sjtag[i] = sj_stamp;
        }
#else
        if (lane < nr) {
          float v = d[0];
#pragma unroll
          for (int r = 1; r < RPCG; r++) if (lane == r) v = d[r];
          sm.raw[RPCG * i + lane] = v;
        }
#endif
#endif
      }
#ifndef SJFLAG
      cbar();
      if (tid < c_n) {
#ifdef WARPNORM
        const float rn = rnW;
#else
        const float rn = norm_r(sm, p.eps);
#endif
        const float gg = sm.raw[2 * tid] * rn, uu = sm.raw[2 * tid + 1] * rn;
        sm.sj[tid] = (uint16_t)(pack_bf2(gg / (1.f + __expf(-gg)) * uu, 0.f) & 0xffffu);
      }
      cbar();
#endif
      TREC(t, 3 * l + 2, 4);
      {
        const int cbD = cbG + ng;
        float* dst = dCp + (size_t)(blockIdx.x % NDC) * 2 * NLAYER * HID + (size_t)l * HID;
        for (int i = FIRST(cbD); i < NDB; i += NCW) {
          ACQ(cbD + i);
          float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
          int j = 0;
#ifdef SJFLAG
          int rdy = 0;  // s_0 .. s_{rdy-1} known to be ready
#ifdef SJWAITALL
          for (int r0 = 0; r0 < c_n; r0 += 32) {
            const int r = r0 + lane;
            while (!__all_sync(0xffffffffu, r >= c_n || *(volatile unsigned*)&sm.sjtag[r] == sj_stamp)) {}
          }
          asm volatile("fence.acq_rel.cta;" ::: "memory");
          rdy = 1 << 20;
#endif
#endif
#pragma unroll 4
          for (; j + 1 < c_n; j += 2) {
#ifdef SJFLAG
            if (j >= rdy) {  // one warp-wide check per 16 rows: lane k checks row rdy+k
              const int r = rdy + lane;
              while (!__all_sync(0xffffffffu, lane >= 16 || r >= c_n || *(volatile unsigned*)&sm.sjtag[r] == sj_stamp)) {
#ifdef SJSLEEP
                __nanosleep(SJSLEEP);
#endif
              }
              asm volatile("fence.acq_rel.cta;" ::: "memory");
              rdy += 16;
            }
#endif
            const uint32_t w0 = *(const uint32_t*)(myslot + j * 128 + lane * 4);
            const uint32_t w1 = *(const uint32_t*)(myslot + (j + 1) * 128 + lane * 4);
            const uint32_t s01 = *(const uint32_t*)(sm.sj + j);  // (s_j, s_j+1)
            a0 = fbf_ll(w0, s01, a0);
            a1 = fbf_hl(w0, s01, a1);
            b0 = fbf_lh(w1, s01, b0);
            b1 = fbf_hh(w1, s01, b1);
          }
          if (j < c_n) {
#ifdef SJFLAG
            if (j >= rdy) {
              while (*(volatile unsigned*)&sm.sjtag[j] != sj_stamp) {}
              asm volatile("fence.acq_rel.cta;" ::: "memory");
            }
#endif
            const uint32_t w0 = *(const uint32_t*)(myslot + j * 128 + lane * 4);
            const uint32_t s01 = (uint32_t)sm.sj[j];
            a0 = fbf_ll(w0, s01, a0);
            a1 = fbf_hl(w0, s01, a1);
          }
          REL_LAST(cbD + i, i + NCW >= NDB);
#ifdef RED4
          {
            const float c0 = a0 + b0, c1 = a1 + b1;
            const float n0 = __shfl_down_sync(0xffffffffu, c0, 1), n1 = __shfl_down_sync(0xffffffffu, c1, 1);
            if ((lane & 1) == 0)
              asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(dst + i * 64 + 2 * lane), "f"(c0), "f"(c1),
                           "f"(n0), "f"(n1) : "memory");
          }
#elif defined(CTMA)
          // xs is free here (only prep_norm uses it, after the next wait): stage the 2048-float partial
          *(float2*)(sm.xs + i * 64 + 2 * lane) = make_float2(a0 + b0, a1 + b1);
#else
          red_add_v2(dst + i * 64 + 2 * lane, a0 + b0, a1 + b1);
#endif
        }
      }
      TREC(t, 3 * l + 2, 5);
#ifdef CTMA
      cbar();
      if (threadIdx.x == SIG_T) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#ifdef DIE2DC
#pragma unroll
        for (int d = 0; d < 2; d++)
#pragma unroll
          for (int h = 0; h < 2; h++)
            asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                         ::"l"(VP(1, par, l, d ^ sm.mydie ^ 1, h * 1024)), "r"(smem_u32(sm.xs + h * 1024)), "r"(4096) : "memory");
#else
        float* dstc = dCp + (size_t)(blockIdx.x % NDC) * 2 * NLAYER * HID + (size_t)l * HID;
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                     ::"l"(dstc), "r"(smem_u32(sm.xs)), "r"(HID * 4) : "memory");
#endif
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
        REL_CNT(3 * l + 2);
      }
#else
      cbar(); if (threadIdx.x == SIG_T) REL_CNT(3 * l + 2);
#endif
#ifdef STATS
      if (tid == 0 && p.stat) st_c += gtime() - st_t0;
#endif
#if FPL >= 1
      cbar();
#else
      FLUSH_PEND();
#endif
      TREC(t, 3 * l + 2, 2);
      TACQ(t, 3 * l + 2, 2);
    }

    // ============================================================ LM head
    float lm_rn = 1.f;
    TREC(t, 48, 0);
    const uint2 gnL = __ldg((const uint2*)p.final_norm + tid);
#ifdef WARPNORM
    *(uint2*)(sm.gs + 4 * tid) = gnL;
#endif
    wait_counter(CNT(3 * (NLAYER - 1) + 2), target);
#ifdef STATS
    if (tid == 0 && p.stat) st_t0 = gtime();
#endif
    TREC(t, 48, 1);
#if PFA >= 1
    if (threadIdx.x == NT - 1 && t + 1 < p.ntok) PF_RANGE(0u, a_n * 4096);
#endif
    {
#ifdef DIE2DC
      float4 d = __ldcg((const float4*)VP(1, par, NLAYER - 1, sm.mydie, 4 * tid));
#else
      float4 d = __ldcg((const float4*)(dCp + (size_t)(NLAYER - 1) * HID) + tid);
#endif
#pragma unroll
      for (int cp = 1; cp < NDC; cp++) {
        const float4 e = __ldcg((const float4*)(dCp + (size_t)cp * 2 * NLAYER * HID + (size_t)(NLAYER - 1) * HID) + tid);
        d.x += e.x; d.y += e.y; d.z += e.z; d.w += e.w;
      }
      const float4 x = make_float4(xres.x + d.x, xres.y + d.y, xres.z + d.z, xres.w + d.w);
#ifdef WARPNORM
      (void)x;
      lm_rn = warp_norm(dCp + (size_t)(NLAYER - 1) * HID, nullptr, sm.xbuf[xcur], nullptr, sm.gs, p.eps, xr, warp, lane);
#else
      prep_norm(x, nullptr, gnL, p.eps, sm, xr, tid, warp, lane);
#if FPL >= 1
      LATE_FLUSH();
#endif
      lm_rn = norm_r(sm, p.eps);
#endif
    }
    {
      float best = -INFINITY;
      int bidx = 0x7fffffff;
      const int cbL = t * CT + NLAYER * CL;
      for (int i = FIRST(cbL); i < nv; i += NCW) {
        ACQ(cbL + i);
        const int nr = min(LMR, v_n - i * LMR);
        float d[LMR];
#if defined(EARLYREL2)
        {
          d[0] = dot2048(myslot, xr, lane);
          uint4 w1[8];
#pragma unroll
          for (int k = 0; k < 8; k++) w1[k] = *(const uint4*)(myslot + 4096 + k * 512 + lane * 16);
          REL_LAST(cbL + i, i + NCW >= nv);
          d[1] = (nr > 1) ? dot2048_regs(w1, xr) : -INFINITY;
        }
#elif defined(EARLYREL) && LMR == 2
        {
          uint4 w0[8], w1[8];
#pragma unroll
          for (int k = 0; k < 8; k++) {
            w0[k] = *(const uint4*)(myslot + k * 512 + lane * 16);
            w1[k] = *(const uint4*)(myslot + 4096 + k * 512 + lane * 16);
          }
          REL_LAST(cbL + i, i + NCW >= nv);
          d[0] = dot2048_regs(w0, xr);
          d[1] = (nr > 1) ? dot2048_regs(w1, xr) : -INFINITY;
        }
#else
#pragma unroll
        for (int r = 0; r < LMR; r++) d[r] = (r < nr) ? dot2048(myslot + r * 4096, xr, lane) : -INFINITY;
        REL_LAST(cbL + i, i + NCW >= nv);
#endif
#if defined(R2T) && LMR == 2
        {
          const float v = warp_sum2t(d[0], d[1], lane);  // lanes<16: row 0, lanes>=16: row 1 (-inf if absent)
          const int r = lane >> 4;
          const int idx = sm.me.v_row0 + i * LMR + r;
          if (p.logits && (lane & 15) == 0 && r < nr) p.logits[(size_t)t * p.vocab + idx] = v * lm_rn;
          if (r < nr && v > best) { best = v; bidx = idx; }
        }
      }
      {  // merge lane 16's candidate into lane 0 (lane 0 rows have smaller indices on ties within a chunk)
        const float ob = __shfl_sync(0xffffffffu, best, 16);
        const int oi = __shfl_sync(0xffffffffu, bidx, 16);
        if (ob > best || (ob == best && oi < bidx)) { best = ob; bidx = oi; }
      }
#else
#pragma unroll
        for (int r = 0; r < LMR; r++) {
          if (r < nr) {
            const float v = warp_sum(d[r]);
            const int idx = sm.me.v_row0 + i * LMR + r;
            if (p.logits && lane == 0) p.logits[(size_t)t * p.vocab + idx] = v * lm_rn;
            if (v > best) { best = v; bidx = idx; }
          }
        }
      }
#endif
#ifdef LMSTEAL
      // dynamic tail: whichever SMs finish their static vocab slice first take 2-row units from a shared pool
      cbar();
#ifdef STATS
      if (tid == 0 && p.stat) st_l += gtime() - st_t0;  // static part only (drives the rebalancer)
#endif
      {
        unsigned* ctr = p.cnt + 2048 + t;
        for (;;) {
          int u = 0;
          if (lane == 0) u = (int)atomicAdd(ctr, 1u);
          u = __shfl_sync(0xffffffffu, u, 0);
          if (u >= p.pool_units) break;
          const uint8_t* wp = (const uint8_t*)p.pool_w + (size_t)u * 8192;
          uint4 w0[8], w1[8];
#pragma unroll
          for (int k = 0; k < 8; k++) {
            w0[k] = __ldg((const uint4*)(wp + k * 512 + lane * 16));
            w1[k] = __ldg((const uint4*)(wp + 4096 + k * 512 + lane * 16));
          }
          const float v0 = warp_sum(dot2048_regs(w0, xr)), v1 = warp_sum(dot2048_regs(w1, xr));
          const int r0 = p.pool_row0 + 2 * u;
          if (p.logits && lane == 0) {
            p.logits[(size_t)t * p.vocab + r0] = v0 * lm_rn;
            p.logits[(size_t)t * p.vocab + r0 + 1] = v1 * lm_rn;
          }
          if (v0 > best || (v0 == best && r0 < bidx)) { best = v0; bidx = r0; }
          if (v1 > best || (v1 == best && r0 + 1 < bidx)) { best = v1; bidx = r0 + 1; }
        }
      }
      if (lane == 0) { sm.misc[warp] = best; sm.misc[NCW + warp] = __int_as_float(bidx); }
      cbar();
#else
      if (lane == 0) { sm.misc[warp] = best; sm.misc[NCW + warp] = __int_as_float(bidx); }
      cbar();
#ifdef STATS
      if (tid == 0 && p.stat) st_l += gtime() - st_t0;
#endif
#endif
      if (tid == SIG_T) {
        float bv = sm.misc[0];
        int bi = __float_as_int(sm.misc[NCW]);
        for (int w = 1; w < NCW; w++) {
          const float v = sm.misc[w];
          const int i = __float_as_int(sm.misc[NCW + w]);
          if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        const unsigned u = __float_as_uint(bv);
        const unsigned ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        const unsigned long long key = ((unsigned long long)ord << 32) | (0xffffffffu - (unsigned)bi);
        atomicMax(amax + par, key);
        REL_CNT(3 * NLAYER);
      }
      FLUSH_PEND();
      TREC(t, 48, 2);
    }
  }
#ifdef STATS
  if (tid == 0 && p.stat) { p.stat[sm.midx * 4 + 0] = st_c; p.stat[sm.midx * 4 + 1] = st_l; }
#endif
  if (blockIdx.x == 0) {
    wait_counter(CNT(3 * NLAYER), (unsigned)p.nsm * (unsigned)p.ntok);
    if (tid == 0) {
      const unsigned long long key = __ldcg(amax + ((p.ntok - 1) & 1));
      p.tokens[p.ntok] = (int)(0xffffffffu - (unsigned)(key & 0xffffffffull));
    }
  }
}

extern "C" int mk_smem_bytes() { return NCW * SLOTB + (int)sizeof(Smem); }

extern "C" int mk_launch(const Params* p, void* stream) {
  static int inited = 0;
  const int smem = mk_smem_bytes();
  if (!inited) {
    cudaError_t e = cudaFuncSetAttribute(mk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return (int)e;
    inited = 1;
  }
  mk_kernel<<<p->nsm, NT, smem, (cudaStream_t)stream>>>(*p);
  return (int)cudaGetLastError();
}
#ifdef HEAD1
extern "C" int mk_head1() { return 1; }
#else
extern "C" int mk_head1() { return 0; }
#endif
extern "C" int mk_sync() { return (int)cudaDeviceSynchronize(); }
extern "C" int mk_sizeof_params() { return (int)sizeof(Params); }
extern "C" int mk_sizeof_meta() { return (int)sizeof(SMMeta); }
#ifdef AGROUP
extern "C" int mk_layout_version() { return 5; }
#else
extern "C" int mk_layout_version() { return 2; }
#endif

// ---------------------------------------------------------------- bandwidth probe (per-SM speed calibration)
extern "C" __global__ void __launch_bounds__(512, 1) mk_probe_kernel(const uint8_t* __restrict__ base, int nch,
                                                                      unsigned long long* out) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint64_t full[NCW];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (threadIdx.x == 0) for (int i = 0; i < NCW; i++) mbar_init(&full[i], 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  const unsigned long long t0 = gtime();
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  const uint8_t* src = base + (size_t)blockIdx.x * nch * 12288;
  auto issue = [&](int c) {
    if (c >= nch) return;
    mbar_expect_tx(&full[c % NCW], 12288);
    tma_load_1d_hint(smem + (c % NCW) * 12288, src + (size_t)c * 12288, 12288, &full[c % NCW], pol);
  };
  if (lane == 0) issue(warp);
  float acc = 0.f;
  for (int c = warp; c < nch; c += NCW) {
    mbar_wait(&full[warp], (c / NCW) & 1);
    acc += *(const float*)(smem + warp * 12288 + lane * 4);
    __syncwarp();
    if (lane == 0) { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); issue(c + NCW); }
  }
  __syncthreads();
  unsigned sid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sid));
  if (threadIdx.x == 0) out[blockIdx.x] = ((gtime() - t0) << 8) | sid | (acc == 1234.5f ? 1ull : 0ull);
}
extern "C" int mk_probe(const void* buf, int nch, int nblk, unsigned long long* out, void* stream) {
  cudaFuncSetAttribute(mk_probe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, NCW * 12288);
  mk_probe_kernel<<<nblk, 512, NCW * 12288, (cudaStream_t)stream>>>((const uint8_t*)buf, nch, out);
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------- die-locality probe (host picks per-die counter pages)
__global__ void mk_die_probe_kernel(unsigned* pool, int npages, int active, float* lat, int* smid) {
  if (blockIdx.x != active || threadIdx.x) return;
  unsigned sid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sid));
  smid[active] = (int)sid;
  for (int j = 0; j < npages; j++) {
    unsigned* q = pool + (size_t)j * 1024;
    unsigned v = 0;
    for (int i = 0; i < 2; i++) v += atomicAdd(q, 1u);
    long long t0 = clock64();
    for (int i = 0; i < 8; i++) v = atomicAdd(q, v & 1u);
    long long t1 = clock64();
    lat[active * npages + j] = (float)(t1 - t0) / 8.f + (v == 0x7fffffffu);
  }
}
extern "C" int mk_die_probe(unsigned* pool, int npages, int nsm, float* lat, int* smid, void* stream) {
  for (int a = 0; a < nsm; a++) mk_die_probe_kernel<<<nsm, 32, 0, (cudaStream_t)stream>>>(pool, npages, a, lat, smid);
  return (int)cudaGetLastError();
}
extern "C" int mk_die2() {
#ifdef DIE2
  return 1;
#else
  return 0;
#endif
}
extern "C" int mk_die2d() {
#ifdef DIE2D
  return 1;
#else
  return 0;
#endif
}

extern "C" int mk_lmsteal() {
#ifdef LMSTEAL
  return 1;
#else
  return 0;
#endif
}

extern "C" int mk_llqkv() {
#ifdef LLQKV
  return 1;
#else
  return 0;
#endif
}
