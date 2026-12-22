// mks11.cu: mks10.cu with the best configuration resolved (DIE2 MMAS INCOFF EARLYK SIGSYNC VSM RLOOP UNI SLIM NOWUNR
// LM8 LMII DLOC DMI8 APF GPF); experimental branches removed. PROF2/TIMING/VF1 blocks kept.
#ifndef QMAX
#define QMAX 4
#endif
#define VR 0
#ifndef APF
#define APF 16
#endif
#ifndef GPF
#define GPF 1
#endif
#define IIU 2
#define DLOC 1
#define LMII 1
#define LM8 1
#define DMI8 1
#define UNI 1
// mks2.cu — speculative decoding (EAGLE-1 draft head) for Llama-3.2-1B inside ONE persistent kernel (M3 of
// spec/DESIGN.md). Every round: verify Q = k+1 tokens with the target (tensor-core tiles, as mks.cu), accept the
// longest matching draft prefix + the target's next token, then k draft passes (fc + 1 decoder layer + sub-vocab LM
// head) produce the next drafts. All SMs run the round logic in lockstep; output is exactly the target's greedy chain.
#include <cuda_runtime.h>
#include <stdint.h>

#define NCW 16
#define NT (NCW * 32)
#define HID 2048
#define NLAYER 16
#define NH 32
#define NKV 8
#define HDIM 64
#define KMAX (QMAX - 1)
#define TILE 8192
#ifdef VQ8
#define NAQ(n) ((((n) + 1) / 2) * 4)
#else
#define NAQ(n) ((n) * 4)
#endif
#ifndef CGUB
#define CGUB 6784
#endif
#ifndef MAXLMB
#define MAXLMB 120
#endif
#ifndef DLW
#define DLW 48
#endif
#define MAXCB 8
#ifdef VF1
#define NFS 1
#else
#define NFS 3
#endif
#define NCNT 256

struct Params {
  const uint8_t* streams;
  const int* meta;              // [nsm][32]
  const uint16_t* embed;        // [V][2048]
  const uint16_t* attn_norm;    // [L+1][2048]  (index L = draft layer)
  const uint16_t* mlp_norm;     // [L+1][2048]
  const uint16_t* final_norm;   // [2048]
  const float* fc_bias;         // [2048]
  const float* rope_cos;        // [maxlen][32]
  const float* rope_sin;
  uint16_t* kcache;             // [L+1][NKV][maxlen][64] (layer L = draft)
  uint16_t* vcache;
  const int* subids;            // [nsub] draft LM rows -> token ids
  float* qbuf;                  // [QMAX][2048]
  float* hbuf;                  // [2][KMAX][QMAX][2048] fc outputs
  float* dB;                    // [2][L + KMAX][QMAX][2048]
  float* dC;                    // [2][L + KMAX][QMAX][2048]
  unsigned* cnt;                // [NCNT * 32]
  unsigned long long* amax;     // [2][QMAX + KMAX]
  int* out;                     // [ntok + QMAX] generated tokens
  int* stats;                   // [0] rounds, [1] emitted, [2 + r] accepted n of round r
  int pos0, tok0, ntok, K;
  int maxlen, nsm, vocab, nsub;
  float eps, attn_scale;
  int max_rounds, pad;
  unsigned long long* tim;   // optional [nsm][32] globaltimer stamps (TIMING builds)
  unsigned long long* stat;  // optional [nsm][4] ns in MLP loops, LM loops, sub-LM loops (for rebalancing)
  unsigned* const* cpg;      // DIE2: [2][8] counter pages (each homed in that die's L2), 32 counters per page
  const int* smdie;          // DIE2: smid -> die
  const uint16_t* eproj;     // [V][2048] bf16: W_fc[:, 2048:] @ emb(token) (embedding half of the draft fc)
  float* hF;                 // [QMAX][2048] feature half of the draft fc, W_fc[:, :2048] @ f
  float* snap;               // FUSE: [nsm][2][QMAX][2048] per-SM residual snapshots after layers 2 and 8
  const float* lmsc;         // LM8: [V] int8 row scales of the LM head
  const float* lmen;         // LM8: [V] row error norms ||w - s q||_2 + margin (certified bound)
  unsigned* mlo;             // LM8: [2][QMAX] ordered-float max of logit lower bounds
  const float* lmwn;         // LMII: [V] ||w_r||_2
  const unsigned* dloff;     // DLOC: per-2MB-region home offset bits
  unsigned dlmask; int dlpad; // DLOC: GF(2) mask of page-index bits (within a 2MB region) in the die hash
  const int* smrow;          // DLOC: smid -> meta row
  unsigned* qflag;           // QFL: [384] QKV row-block ready generation
  const float* ffs;          // FFI8: [4][2048] fc row scales (3 verify sources, draft)
  const float* dds;          // DMD8: draft down row scales [2048]
  const float* dgs; const float* dus;   // DMI8: draft gate / up int8 row scales [I]
  unsigned ddb0, ddb1, dpg, dtot;  // DLD: die-page base of the delta copies per die, pages per buffer, floats per buffer
  float* dbgl;
  uint32_t* qkb;
  unsigned long long* dC64;
  unsigned long long* lks;   // LMSLOT: per parity [nsm][QMAX] phase-1 bounds, [nsm][QMAX] verify keys, [KMAX][nsm] draft keys (0 = empty)
  float* hFs;                // LMSLOT: [2][KMAX][QMAX][2048] draft fc features per LM instance (0x7FFFFFFF = empty)   // CNTD: stage-C deltas as count-carrying fixed point: sum_i (2^52 + round(v_i * 2^30))              // DFLAG: [QMAX][2048] q (fp32 bits) + [QMAX][512] packed k/v words; 0x7FFFFFFF = not yet written               // DBGL: [round][4] = (accepted n, draft logit of d1, d2, d3)
  unsigned kvdie, kvb0, kvb1, kvppr;   // KVLOC: die of KV head g (bit g), per-die logical base page, pages per row block
  float* esum; float ath1, ath2;      // ADEPTH: [2][KMAX] draft softmax denominators, thresholds after pass 0 / 1
};

enum { M_SLO = 0, M_SHI, M_ABLK0, M_NAB, M_HEAD, M_OT0, M_NOT, M_CBLK0, M_NCB, M_VBLK0, M_NVB, M_FB0, M_NFB, M_SB0, M_NSB,
       M_CTV, M_CTD };

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async4(uint32_t* dst, const unsigned* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n W_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n @!p bra W_%=;\n}" ::"r"(smem_u32(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void cbar() { asm volatile("bar.sync 1, %0;" ::"n"(NT) : "memory"); }
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
// hardware RNE conversion (same result as the manual rounding for finite values; 1 instruction instead of ~5)
__device__ __forceinline__ uint16_t f2bf(float f) { uint16_t r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ uint32_t pack2(float a, float b) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r; }
#define WUNR
#ifndef LCAP
#define LCAP 64
#endif
#define LMXOFF 0         // bf16 activations stay where norm_act wrote them; int8 activations at act + 32768
#include <cuda_fp16.h>
__device__ __forceinline__ uint32_t pack2h(float a, float b) { const __half2 h = __floats2half2_rn(a, b); return *(const uint32_t*)&h; }
__device__ __forceinline__ void mma16(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
               : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
// 4 int8 -> 2 f16x2 (exact): f16(1024 + (b ^ 0x80)) - 1152
__device__ __forceinline__ void i8x4_h2(uint32_t w, uint32_t& lo, uint32_t& hi) {
  const uint32_t x = w ^ 0x80808080u;
  uint32_t a = __byte_perm(x, 0x64646464u, 0x4140), b = __byte_perm(x, 0x64646464u, 0x4342);
  const uint32_t m = 0x64806480u;
  asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(a) : "r"(m));
  asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(b) : "r"(m));
  lo = a; hi = b;
}
// INT8 tile: 8 rows x 1024 cols, same byte layout as the e4m3 tiles ([kg 16][lane 32][ks 4][half 2][e 2]); f16 activations
__device__ __forceinline__ void tile_8x1024_i8(const uint8_t* tile, const uint8_t* act, int ko, int lane, float& r0, float& r1) {
  float c[4][4] = {};
#pragma unroll 4
  for (int kg = 0; kg < 16; kg++) {
    const uint4 w = *(const uint4*)(tile + kg * 512 + lane * 16);
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const uint2 a = *(const uint2*)(act + (ko + kg * 4 + u) * 256 + lane * 8);
      uint32_t b0, b1; i8x4_h2(ww[u], b0, b1);
      mma16(c[u][0], c[u][1], c[u][2], c[u][3], a.x, a.y, b0, b1);
    }
  }
  r0 = (c[0][0] + c[1][0]) + (c[2][0] + c[3][0]);
  r1 = (c[0][1] + c[1][1]) + (c[2][1] + c[3][1]);
}
__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
               : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
// int8 x int8 tile: 8 weight rows x 1024 cols, [kp 16][lane 32][16B = kstep 2kp (b0 b1), kstep 2kp+1 (b0 b1)];
// activations int8 [kstep 64][lane 16][a0 | a2] (tokens = rows 0..3), group scales hs[t][col / 128]; kso = k-step offset
#define IIS_(x) #x
#define IIP_(n) _Pragma(IIS_(unroll n))
#define IIPX(n) IIP_(n)
// W16I: int8 x int8, 16 weight rows x 512 cols per 8 KB chunk as the m16n8k32 A operand ([ks 16][lane][a0..a3]),
// activations (existing per-token fragment layout) as B; per-token per-128-col scales hs. r as tile_16x256.
__device__ __forceinline__ void tile_16x512_ii(const uint8_t* tile, const uint8_t* aq, const float (*hs)[16], int kso, int lane, float* r) {
  const int g = lane >> 2, q = lane & 3;
  const bool bv = g < QMAX;
  const float s0 = 2 * q < QMAX ? 1.f : 0.f, s1 = 2 * q + 1 < QMAX ? 1.f : 0.f;
  float f[4] = {0.f, 0.f, 0.f, 0.f};
#ifndef W16IU
#define W16IU 4
#endif
  IIPX(W16IU)
  for (int grp = 0; grp < 4; grp++) {
    int c[2][4] = {};
#pragma unroll
    for (int k4 = 0; k4 < 4; k4++) {
      const int ks = kso + grp * 4 + k4;
      const uint4 w = *(const uint4*)(tile + ((grp * 4 + k4) * 32 + lane) * 16);
      uint2 b = make_uint2(0u, 0u);
      if (bv) b = *(const uint2*)(aq + (ks * (4 * QMAX) + lane) * 8);
      int* cc = c[k4 & 1];
      asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+r"(cc[0]), "+r"(cc[1]), "+r"(cc[2]), "+r"(cc[3])
                   : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(b.x), "r"(b.y));
    }
    const int gi = (kso >> 2) + grp;
    const float h0 = s0 != 0.f ? hs[2 * q][gi] : 0.f, h1 = s1 != 0.f ? hs[min(2 * q + 1, QMAX - 1)][gi] : 0.f;
    f[0] = fmaf((float)(c[0][0] + c[1][0]), h0, f[0]);
    f[1] = fmaf((float)(c[0][1] + c[1][1]), h1, f[1]);
    f[2] = fmaf((float)(c[0][2] + c[1][2]), h0, f[2]);
    f[3] = fmaf((float)(c[0][3] + c[1][3]), h1, f[3]);
  }
#pragma unroll
  for (int e = 0; e < 4; e++) r[e] = f[e];
}
__device__ __forceinline__ void tile_8x1024_ii(const uint8_t* tile, const uint8_t* aq, const float (*hs)[16], int kso, int lane, float& r0, float& r1) {
  float f0 = 0.f, f1 = 0.f;
  const int g = lane >> 2;
  const bool av = lane < 4 * QMAX;
  IIPX(IIU)
  for (int grp = 0; grp < 8; grp++) {
    int c[2][4] = {};
#pragma unroll
    for (int kp = 0; kp < 2; kp++) {
      const uint4 w = *(const uint4*)(tile + ((grp * 2 + kp) * 32 + lane) * 16);
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int ks = kso + grp * 4 + kp * 2 + h;
        uint2 a = make_uint2(0u, 0u);
        if (av) a = *(const uint2*)(aq + (ks * (4 * QMAX) + lane) * 8);
        mma_s8(c[h][0], c[h][1], c[h][2], c[h][3], a.x, a.y, h ? w.z : w.x, h ? w.w : w.y);
      }
    }
    const float sc = av ? hs[g][(kso >> 2) + grp] : 0.f;
    f0 = fmaf((float)(c[0][0] + c[1][0]), sc, f0);
    f1 = fmaf((float)(c[0][1] + c[1][1]), sc, f1);
  }
  r0 = f0; r1 = f1;
}
__device__ __forceinline__ unsigned ford(float f) { const unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float fdec(unsigned o) { return __uint_as_float((o & 0x80000000u) ? (o & 0x7fffffffu) : ~o); }
__device__ __forceinline__ float warp_sum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ float warp_max(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ __forceinline__ void mma(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
               : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#define MMA4_DEFINED
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
#define QSENT 0x7FFFFFFFu
__device__ __forceinline__ void st_rlx(uint32_t* p, uint32_t v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void st_rlx2(uint32_t* p, uint32_t a, uint32_t b) { asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1,%2};" ::"l"(p), "r"(a), "r"(b) : "memory"); }
__device__ __forceinline__ uint32_t spin1(const uint32_t* p) {
  uint32_t v;
  do { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); } while (v == QSENT);
  return v;
}
__device__ __forceinline__ uint32_t ld_rlx(const uint32_t* p) { uint32_t v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ uint4 ld_rlx4(const uint32_t* p) {
  uint4 v; asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ bool has_sent(const uint4& v) { return v.x == QSENT || v.y == QSENT || v.z == QSENT || v.w == QSENT; }
__device__ __forceinline__ void spin8(const uint32_t* p, uint4& a, uint4& b) {
  a = ld_rlx4(p); b = ld_rlx4(p + 4);
  while (has_sent(a) || has_sent(b)) { a = ld_rlx4(p); b = ld_rlx4(p + 4); }
}
__device__ __forceinline__ uint4 spin4(const uint32_t* p) {
  uint4 v;
  do { asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); }
  while (v.x == QSENT || v.y == QSENT || v.z == QSENT || v.w == QSENT);
  return v;
}
__device__ __forceinline__ void red64(unsigned long long* p, float v) {
  const unsigned long long e = (1ull << 52) + (unsigned long long)__float2ll_rn(v * 1073741824.f);
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(p), "l"(e) : "memory");
}
__device__ __forceinline__ void ld64x2(const unsigned long long* p, unsigned long long& a, unsigned long long& b) {
  asm volatile("ld.relaxed.gpu.global.v2.u64 {%0,%1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
}
__device__ __forceinline__ unsigned long long ld_rlx64(const unsigned long long* p) {
  unsigned long long v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_rlx64(unsigned long long* p, unsigned long long v) { asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory"); }
#ifdef LMSLOT
#define LMAX_T(t, k) atomicMax(&sm.ck[t], (unsigned long long)(k))
#else
#define LMAX_T(t, k) atomicMax(am + (t), (k))
#endif
#ifdef VD8
__device__ __forceinline__ void tile_128x64_ii(const uint8_t* tile, const uint8_t* aq, int lane, float (&r)[16][2]) {
  uint2 a[2];
#pragma unroll
  for (int ks = 0; ks < 2; ks++) a[ks] = lane < 4 * QMAX ? *(const uint2*)(aq + (ks * (4 * QMAX) + lane) * 8) : make_uint2(0u, 0u);
#pragma unroll
  for (int rb = 0; rb < 16; rb++) {
    int c[4] = {0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      const uint2 w = *(const uint2*)(tile + ((rb * 2 + ks) * 32 + lane) * 8);
      mma_s8(c[0], c[1], c[2], c[3], a[ks].x, a[ks].y, w.x, w.y);
    }
    r[rb][0] = (float)c[0]; r[rb][1] = (float)c[1];
  }
}
#endif
__device__ __forceinline__ void red2(float* p, float a, float b) { asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" ::"l"(p), "f"(a), "f"(b) : "memory"); }
__device__ __forceinline__ int afrag_off(int tok, int col) {
  const int j = col >> 4, c = col & 15, half = c >> 3, q = (c & 7) >> 1, e = c & 1;
  return j * 256 + (tok * 4 + q) * 8 + half * 4 + e * 2;
}
__device__ __forceinline__ unsigned long long key_of(float v, int idx) {
  if (v == -INFINITY) return 0ull;
  const unsigned u = __float_as_uint(v);
  const unsigned ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((unsigned long long)ord << 32) | (0xffffffffu - (unsigned)idx);
}
__device__ __forceinline__ int idx_of(unsigned long long k) { return (int)(0xffffffffu - (unsigned)(k & 0xffffffffull)); }

__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#if defined(PROF2)
// whole-round profile: every stage boundary of round PROFR on every SM -> tim[sm][256], slot = pctx + f(k)
#define P2SLOT(k) (pctx >= 200 ? ((k) >= 20 ? (k) - 20 : ((k) == 11 ? 10 : ((k) == 12 ? 11 : -1000))) : \
                   (pctx == 192 ? ((k) >= 7 && (k) <= 10 ? (k) - 7 : -1000) : \
                   ((k) <= 6 ? (k) : ((k) == 11 ? 7 : ((k) == 12 ? 8 : ((k) == 13 ? 9 : ((k) == 14 ? 10 : ((k) == 15 ? 11 : -1000))))))))
#define TS(cond, k) do { if (rnd_ts == PROFR && tid == 0 && p.tim && P2SLOT(k) >= 0) p.tim[blockIdx.x * 256 + pctx + P2SLOT(k)] = gtime(); } while (0)
#define LTS(slot) do { if (rnd_ts == PROFR && tid == 0 && p.tim && mlo) p.tim[blockIdx.x * 256 + (slot)] = gtime(); } while (0)
#define TSW(cond, k) do { } while (0)
#elif defined(TIMING)
#define TS(cond, k) do { if ((cond) && tid == 0 && p.tim) p.tim[blockIdx.x * 64 + (k)] = gtime(); } while (0)
#define TSW(cond, k) do { if ((cond) && lane == 0 && p.tim) p.tim[blockIdx.x * 64 + (k)] = gtime(); } while (0)
#else
#define TS(cond, k) do { } while (0)
#ifndef LTS
#define LTS(slot) do { } while (0)
#endif
#define TSW(cond, k) do { } while (0)
#endif

#ifdef ATTW
#define ACSF(S) max(ATTW, ((S) + NCW - 1) / NCW)   // >= ATTW keys per warp: fewer attention warps at short context
#else
#define ACSF(S) (((S) + NCW - 1) / NCW)
#endif
#define ATT_SEL(kvl_) (rnd_ts == 3 && (kvl_) == 5)

struct Smem {
  uint8_t act[32768 + NCW * (16 - VR) * 32 * 4];   // VSM: per-warp V staging of (32-VR) keys spills past the 32 KB act
  union {
    float acc[MAXLMB * QMAX * 8];
    float part[NCW][QMAX][66];
  };
  float qs[QMAX][64];
#ifndef ATTPV
  float pw[NCW][QMAX][32];
  float pc[NCW][QMAX];
#endif
  uint8_t ofrag[1024];
  float misc[NCW][QMAX];
  float rr[QMAX];
  float hn[QMAX];
  float hs[QMAX][16];          // per-token, per-128-col-group activation scales
#ifdef VD8
  float dsc[QMAX];
#endif
  float hsum[NCW][QMAX][3];
  float dh[QMAX], hq[QMAX];
  int ncand;
  int adec;
  int cand[LCAP];
  unsigned long long bkey[NCW][QMAX];
  unsigned long long ck[QMAX];
  unsigned long long gk[QMAX];
  int toks[QMAX];
  int av[QMAX];
  int dt[QMAX + 1];
  unsigned* cpg[2][8];
  int mydie;
  unsigned dloff[DLW];
};

// W16: 16 weight rows x 256 cols per 8 KB chunk as the mma A operand (no zero padding), activations as B (n = tokens):
// r[0], r[1] = rows lane/4, tokens 2(lane&3)+{0,1}; r[2], r[3] = rows 8 + lane/4, same tokens. 16 mma per chunk.
__device__ __forceinline__ void tile_16x256(const uint8_t* tile, const uint8_t* act, int ko, int lane, float* r) {
  float c[4][4] = {};
#pragma unroll
  for (int j = 0; j < 16; j += 4) {
#pragma unroll
    for (int u = 0; u < 4; u++) {
      uint4 a = *(const uint4*)(tile + (j + u) * 512 + lane * 16);
      const uint2 b = *(const uint2*)(act + (ko + j + u) * 256 + lane * 8);
#ifdef DECEMU
      {
        unsigned zb; asm volatile("mov.u32 %0, 0;" : "=r"(zb));
        uint32_t* w = (uint32_t*)&a;
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const uint32_t x = w[q];
          const uint32_t sm8 = x & 0x807F807Fu;                         // sign + mantissa of both halves
          const uint32_t ex = (x >> 7) & 0x00FF00FFu;                   // stands in for the stored offsets
          const uint32_t nib = ex & 0x000F000Fu, hb = ex & 0x00F000F0u;  // nibble plane + high-bit plane
          const uint32_t e2 = __vadd2(nib | hb, zb * 0x00010001u);        // + per-chunk base (0 here)
          w[q] = sm8 | (e2 << 7);
        }
      }
#endif
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[u][0]), "+f"(c[u][1]), "+f"(c[u][2]), "+f"(c[u][3])
                   : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    }
  }
#pragma unroll
  for (int e = 0; e < 4; e++) r[e] = (c[0][e] + c[1][e]) + (c[2][e] + c[3][e]);
}
#ifdef CGU
__device__ __forceinline__ uint32_t cgu_word(uint32_t smw, uint32_t sel, uint32_t nw, uint32_t hb4, int q, uint32_t bp) {
  uint32_t t; asm("prmt.b32 %0, %1, 0, %2;" : "=r"(t) : "r"(smw), "r"(sel));
  const uint32_t e = ((nw >> (4 * q)) & 0x000F000Fu) | ((hb4 >> q) & 0x00100010u);
  return (t & 0x807F807Fu) | ((e + bp) << 7);
}
__device__ __forceinline__ void tile_16x256_c(const uint8_t* tile, const uint8_t* act, int ko, int lane, float* r) {
  const uint32_t hdr = *(const uint32_t*)tile;
  const uint32_t bp = (hdr & 0xFFu) * 0x00010001u;
  const int nexc = (int)((hdr >> 8) & 0xFFu);
  float c[4][4] = {};
#pragma unroll
  for (int j = 0; j < 16; j += 4) {
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int jj = j + u, f = jj * 32 + lane;
      const uint2 sm8 = *(const uint2*)(tile + 16 + f * 8);
      const uint32_t nw = *(const uint32_t*)(tile + 16 + 4096 + f * 4);
      const uint32_t hb = *(const uint8_t*)(tile + 16 + 6144 + f);
      const uint32_t hb4 = ((hb & 0x0Fu) << 4) | ((hb & 0xF0u) << 16);
      uint32_t w0 = cgu_word(sm8.x, 0x9180u, nw, hb4, 0, bp), w1 = cgu_word(sm8.x, 0xB3A2u, nw, hb4, 1, bp);
      uint32_t w2 = cgu_word(sm8.y, 0x9180u, nw, hb4, 2, bp), w3 = cgu_word(sm8.y, 0xB3A2u, nw, hb4, 3, bp);
      if (nexc) {   // rare (2 chunks in the model): exact bf16 values whose exponent is outside the 5-bit window
        for (int x = 0; x < nexc; x++) {
          const uint32_t pv = *(const uint32_t*)(tile + 4 + 4 * x);
          const int pos = (int)(pv & 0xFFFFu);
          if ((pos >> 8) == jj && ((pos >> 3) & 31) == lane) {
            const int k = pos & 7, sh = (k & 1) * 16;
            const uint32_t m = ~(0xFFFFu << sh), v = (pv >> 16) << sh;
            if ((k >> 1) == 0) w0 = (w0 & m) | v; else if ((k >> 1) == 1) w1 = (w1 & m) | v;
            else if ((k >> 1) == 2) w2 = (w2 & m) | v; else w3 = (w3 & m) | v;
          }
        }
      }
      const uint2 b = *(const uint2*)(act + (ko + jj) * 256 + lane * 8);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[u][0]), "+f"(c[u][1]), "+f"(c[u][2]), "+f"(c[u][3])
                   : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(b.x), "r"(b.y));
    }
  }
#pragma unroll
  for (int e = 0; e < 4; e++) r[e] = (c[0][e] + c[1][e]) + (c[2][e] + c[3][e]);
}
#endif
// ERL: tile_16x256 from A fragments already loaded into registers (slot released before the mma)
__device__ __forceinline__ void tile_16x256_r(const uint4 (&av)[16], const uint8_t* act, int ko, int lane, float* r) {
  float c[4][4] = {};
#pragma unroll
  for (int j = 0; j < 16; j += 4) {
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const uint4 a = av[j + u];
      const uint2 b = *(const uint2*)(act + (ko + j + u) * 256 + lane * 8);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[u][0]), "+f"(c[u][1]), "+f"(c[u][2]), "+f"(c[u][3])
                   : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    }
  }
#pragma unroll
  for (int e = 0; e < 4; e++) r[e] = (c[0][e] + c[1][e]) + (c[2][e] + c[3][e]);
}
// ACTR: tile_16x256 with the warp's 16 activation B fragments held in registers (loaded once per stage)
__device__ __forceinline__ void tile_16x256_b(const uint8_t* tile, const uint2 (&bf)[16], int lane, float* r) {
  float c[4][4] = {};
#pragma unroll
  for (int j = 0; j < 16; j += 4) {
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const uint4 a = *(const uint4*)(tile + (j + u) * 512 + lane * 16);
      const uint2 b = bf[j + u];
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[u][0]), "+f"(c[u][1]), "+f"(c[u][2]), "+f"(c[u][3])
                   : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    }
  }
#pragma unroll
  for (int e = 0; e < 4; e++) r[e] = (c[0][e] + c[1][e]) + (c[2][e] + c[3][e]);
}
__device__ __forceinline__ void tile_8x512(const uint8_t* tile, const uint8_t* act, int ko, int lane, float& r0, float& r1) {
  float c[4][4] = {};
#pragma unroll
  for (int j = 0; j < 32; j += 4) {
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const uint2 b = *(const uint2*)(tile + (j + u) * 256 + lane * 8);
      const uint2 a = *(const uint2*)(act + (ko + j + u) * 256 + lane * 8);
      mma(c[u][0], c[u][1], c[u][2], c[u][3], a.x, a.y, b.x, b.y);
    }
  }
  r0 = (c[0][0] + c[1][0]) + (c[2][0] + c[3][0]);
  r1 = (c[0][1] + c[1][1]) + (c[2][1] + c[3][1]);
}
// half of an 8x512 tile: k-steps [16h, 16h + 16)
__device__ __forceinline__ void tile_8x512_half(const uint8_t* tile, const uint8_t* act, int ko, int lane, int h, float& r0, float& r1) {
  float c[4][4] = {};
#pragma unroll
  for (int j = 0; j < 16; j += 4) {
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int jj = h * 16 + j + u;
      const uint2 b = *(const uint2*)(tile + jj * 256 + lane * 8);
      const uint2 a = *(const uint2*)(act + (ko + jj) * 256 + lane * 8);
      mma(c[u][0], c[u][1], c[u][2], c[u][3], a.x, a.y, b.x, b.y);
    }
  }
  r0 = (c[0][0] + c[1][0]) + (c[2][0] + c[3][0]);
  r1 = (c[0][1] + c[1][1]) + (c[2][1] + c[3][1]);
}
// W16D: 64 weight rows x 64 cols as 4 m-tiles (A operand, LDS.128) x 4 k-steps; activations = B. r[mt][0..3] as tile_16x256.
__device__ __forceinline__ void tile_64x64w(const uint8_t* tile, const uint8_t* a64, int lane, float (&r)[4][4]) {
  uint2 b[4];
#pragma unroll
  for (int j = 0; j < 4; j++) b[j] = *(const uint2*)(a64 + j * 256 + lane * 8);
#pragma unroll
  for (int mt = 0; mt < 4; mt++) {
    r[mt][0] = r[mt][1] = r[mt][2] = r[mt][3] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint4 a = *(const uint4*)(tile + (mt * 4 + j) * 512 + lane * 16);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(r[mt][0]), "+f"(r[mt][1]), "+f"(r[mt][2]), "+f"(r[mt][3])
                   : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b[j].x), "r"(b[j].y));
    }
  }
}
// W16D output: pair rows (2k, 2k+1) of one token per lane via one shfl per value pair, then red.v2 (same red count as before)
__device__ __forceinline__ void red_w16(float* dst, int HIDs, int rowbase, int Q, int lane, const float (&r)[4][4]) {
  const int g = lane >> 2, q = lane & 3;
  const bool odd = g & 1;
  const int tok = 2 * q + (odd ? 1 : 0);
#pragma unroll
  for (int mt = 0; mt < 4; mt++) {
    const float x = odd ? r[mt][0] : r[mt][1], y = odd ? r[mt][2] : r[mt][3];
    const float px = __shfl_xor_sync(0xffffffffu, x, 4), py = __shfl_xor_sync(0xffffffffu, y, 4);
    if (tok < Q) {
      const int row = rowbase + mt * 16 + (g & ~1);
      if (!odd) { red2(dst + tok * HIDs + row, r[mt][0], px); red2(dst + tok * HIDs + row + 8, r[mt][2], py); }
      else { red2(dst + tok * HIDs + row, px, r[mt][1]); red2(dst + tok * HIDs + row + 8, py, r[mt][3]); }
    }
  }
}
__device__ __forceinline__ void tile_64x64(const uint8_t* tile, const uint8_t* a64, int lane, float (&r)[8][2]) {
#pragma unroll
  for (int rb = 0; rb < 8; rb++) {
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint2 b = *(const uint2*)(tile + (rb * 4 + j) * 256 + lane * 8);
      const uint2 a = *(const uint2*)(a64 + j * 256 + lane * 8);
      mma(c0, c1, c2, c3, a.x, a.y, b.x, b.y);
    }
    r[rb][0] = c0; r[rb][1] = c1;
  }
}

// write bf16 activations (fragment order) of my 4 columns for rows < Q (zeros otherwise), optionally scaled by g;
// per-row rms -> sm.rr when g != nullptr
template <class XT>
__device__ __forceinline__ void norm_act(Smem& sm, const XT& x, const uint16_t* g, int Q, float eps, int tid, const uint2* gp = nullptr, bool lite = false) {
  const int warp = tid >> 5, lane = tid & 31;
  float g0 = 1.f, g1 = 1.f, g2 = 1.f, g3 = 1.f;
  if (g) { const uint2 gg = gp ? *gp : *(const uint2*)(g + 4 * tid); g0 = bf_lo(gg.x); g1 = bf_hi(gg.x); g2 = bf_lo(gg.y); g3 = bf_hi(gg.y); }
#pragma unroll
  for (int t = 0; t < QMAX; t++) {
    const int c = 4 * tid;
    if (t < Q) {
      if (g) {
        const float ss = warp_sum(x[t][0] * x[t][0] + x[t][1] * x[t][1] + x[t][2] * x[t][2] + x[t][3] * x[t][3]);
        if (lane == 0) sm.misc[warp][t] = ss;
      }
      *(uint32_t*)(sm.act + afrag_off(t, c)) = pack2(x[t][0] * g0, x[t][1] * g1);
      *(uint32_t*)(sm.act + afrag_off(t, c + 2)) = pack2(x[t][2] * g2, x[t][3] * g3);
    } else {
      *(uint32_t*)(sm.act + afrag_off(t, c)) = 0u;
      *(uint32_t*)(sm.act + afrag_off(t, c + 2)) = 0u;
    }
  }
  if (lite) return;   // LRR: caller syncs; per-row rms computed from sm.misc later
  cbar();
#ifdef VF1
  if (!g && tid < QMAX) sm.rr[tid] = 1.f;   // no norm (vLLM EAGLE draft paths)
#endif
  if (g && tid < QMAX) {
    float s = 0.f;
    WUNR for (int w = 0; w < NCW; w++) s += sm.misc[w][tid];
    sm.rr[tid] = rsqrtf(s * (1.f / HID) + eps);
  }
  cbar();
}

extern "C" __global__ void __launch_bounds__(NT, 1) mks2_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint64_t full[NCW];
  uint8_t* ring = smem;
  Smem& sm = *(Smem*)(smem + NCW * TILE);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  unsigned smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_));
  const int* me = p.meta + p.smrow[smid_] * 32;
  const int srow = p.smrow ? p.smrow[smid_] : (int)blockIdx.x;   // stat row = meta row (rebalance)
  const uint8_t* src = p.streams;
  const unsigned dlb = (unsigned)me[M_SLO], dlm = p.dlmask;
#ifdef KVLOC
  auto kvrow = [&](unsigned isv, int kvl, int g, int s) -> uint16_t* {
    const unsigned d = (p.kvdie >> g) & 1u;
    const unsigned n = (d ? p.kvb1 : p.kvb0) + ((unsigned)(kvl * NKV + g) * 2u + isv) * p.kvppr + ((unsigned)s >> 5);
    const unsigned r = n >> 8, pb = (n & 255u) << 1;
    const unsigned P = (r << 9) | pb | ((__popc(pb & dlm) ^ (sm.dloff[r >> 5] >> (r & 31)) ^ d) & 1u);
    return (uint16_t*)(src + (size_t)P * 4096) + (s & 31) * HDIM;
  };
  auto kvrowc = [&](unsigned isv, int kvl_, int g_, int s, unsigned& pc, uint16_t*& pb) -> uint16_t* {
    const unsigned pg = (unsigned)s >> 5;
    if (pg != pc) { pc = pg; pb = kvrow(isv, kvl_, g_, s & ~31); }
    return pb + (s & 31) * HDIM;
  };
#ifdef KVLOC2
#define KROW(s_) kvrowc(0u, kvl, g, (s_), kpc_, kpb_)
#define VROW(s_) kvrowc(1u, kvl, g, (s_), vpc_, vpb_)
#define KVCACHE unsigned kpc_ = 0xffffffffu, vpc_ = 0xffffffffu; uint16_t* kpb_ = nullptr; uint16_t* vpb_ = nullptr; (void)kpb_; (void)vpb_; (void)kpc_; (void)vpc_;
#else
#define KROW(s_) kvrow(0u, kvl, g, (s_))
#define VROW(s_) kvrow(1u, kvl, g, (s_))
#define KVCACHE
#endif
#define KWR(l_, h_, s_) kvrow(0u, (l_), (h_), (s_))
#define VWR(l_, h_, s_) kvrow(1u, (l_), (h_), (s_))
#else
#define KVCACHE
#define KROW(s_) (Kb0 + (size_t)(s_) * HDIM)
#define VROW(s_) (Vb0 + (size_t)(s_) * HDIM)
#define KWR(l_, h_, s_) (p.kcache + (((size_t)((l_) * NKV + (h_)) * p.maxlen + (s_)) * HDIM))
#define VWR(l_, h_, s_) (p.vcache + (((size_t)((l_) * NKV + (h_)) * p.maxlen + (s_)) * HDIM))
#endif
  const unsigned dld = (unsigned)p.smdie[smid_];
  for (int i = threadIdx.x; i < DLW; i += NT) sm.dloff[i] = p.dloff[i];
  const int ab0 = me[M_ABLK0], nab = me[M_NAB], head = me[M_HEAD], ot0 = me[M_OT0], not_ = me[M_NOT];
  const int ncb = me[M_NCB], vb0 = me[M_VBLK0], nvb = me[M_NVB], fb0 = me[M_FB0], nfb = me[M_NFB];
  const int sb0 = me[M_SB0], nsb = me[M_NSB];
  const int K = p.K;
  // per-layer chunk counts (target and draft layers share the split)
#if defined(VI8) && defined(VD8)
  const int nA = nab * 4, nB = not_, nG = ncb * 8, nD = 32, CL = nA + nB + ncb * 4 + 16;
#elif defined(VI8)
  const int nA = NAQ(nab), nB = not_, nG = ncb * 8, nD = 32, CL = nA + nB + ncb * 4 + nD;
#else
  const int nA = nab * 4, nB = not_, nG = ncb * 8, nD = 32, CL = nA + nB + nG + nD;
#endif
  const int nL = nvb * 2, nFF = nfb * 4, nS = nsb * 2;   // int8 LM tiles: 8 rows x 1024 cols
  // FCX: the draft fc's feature half (W_f f) is computed in the LM stage that precedes each draft pass (features are
  // known there), the embedding half is a table lookup -> no fc stage / hop in the draft pass
  const int CTV = NLAYER * CL + NFS * nFF + nL;  // verify chunks: layers, fused fc feature tiles (3 blocks), LM
#ifdef VD8
  const int nG8 = ncb * 4, CLD = nA + nB + nG8 + 16;
#else
  const int nG8 = ncb * 4, CLD = nA + nB + nG8 + nD;
#endif
  const int CTD = CLD + nFF + nS;           // one draft pass: layer, fc feature tiles, sub-vocab LM
  const int CR = CTV + K * CTD;            // one round
#ifdef CGU
  const int CGB = CGUB, nGc = (nG * CGB + TILE - 1) / TILE, CLc = nA + nB + nGc + nD, NCL = NLAYER * CL;
  auto cgu_b = [&](int o) -> unsigned {   // byte offset of within-round chunk o in this SM's stream
    if (o < NCL) {
      const int L = o / CL, r = o - L * CL, base = L * CLc;
      if (r < nA + nB) return (unsigned)(base + r) * TILE;
      if (r < nA + nB + nG) return (unsigned)(base + nA + nB) * TILE + (unsigned)(r - nA - nB) * CGB;
      return (unsigned)(base + r - nG + nGc) * TILE;
    }
    return (unsigned)(o - NLAYER * (CL - CLc)) * TILE;
  };
  auto cgu_n = [&](int o) -> unsigned {
    if (o < NCL) { const int r = o % CL; if (r >= nA + nB && r < nA + nB + nG) return (unsigned)CGB; }
    return (unsigned)TILE;
  };
#endif
  if (tid < NCW) mbar_init(&full[tid], 1);
  if (tid == 0) {
    unsigned sid; asm volatile("mov.u32 %0, %%smid;" : "=r"(sid));
    sm.mydie = p.smdie[sid];
    for (int d = 0; d < 2; d++) for (int k = 0; k < 8; k++) sm.cpg[d][k] = p.cpg[d * 8 + k];
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#ifdef L2KD
  uint64_t polk;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(polk));
#endif
  auto chunk_off = [&](long long c) -> size_t {
    const int rc = (int)(c % CR);
    const int o = rc < CTV ? rc : CTV + (rc - CTV) % CTD;
    return (size_t)o * TILE;
  };
  // each warp issues its chunks in order c = warp, warp+16, ... -> track (c mod CR) incrementally (no 64-bit division)
  const size_t TSTR = TILE;
  auto pfch = [&](unsigned long long n, int h) {
    int o = (int)(n % (unsigned long long)CR);
    if (o >= CTV) { o -= CTV; while (o >= CTD) o -= CTD; o += CTV; }
#ifdef CGU
    const unsigned pn = dlb + (cgu_b(o) >> 12) + h, r = pn >> 8, pb = (pn & 255u) << 1;
#else
    const unsigned pn = dlb + 2u * (unsigned)o + h, r = pn >> 8, pb = (pn & 255u) << 1;
#endif
    const unsigned P = (r << 9) | pb | ((__popc(pb & dlm) ^ (sm.dloff[r >> 5] >> (r & 31)) ^ dld) & 1u);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src + (size_t)P * 4096), "r"(4096) : "memory");
  };
  int irc = warp - 16;
  auto issue = [&](long long c) {
    irc += 16; if (irc >= CR) irc -= CR;
    int o = irc;
#ifdef L2KD
    uint64_t pp = pol;
    if (o >= CTV) { o -= CTV; while (o >= CTD) o -= CTD; if (L2KD == 1 || o < CLD) pp = polk; o += CTV; }
#else
    if (o >= CTV) { o -= CTV; while (o >= CTD) o -= CTD; o += CTV; }
    const uint64_t pp = pol;
#endif
#ifdef CGU
    {
      const unsigned B0 = cgu_b(o), NB = cgu_n(o);
      mbar_expect_tx(&full[warp], NB);
      unsigned done = 0;
      while (done < NB) {
        const unsigned B = B0 + done, n = dlb + (B >> 12), in = B & 4095u, len = min(NB - done, 4096u - in);
        const unsigned r = n >> 8, pb = (n & 255u) << 1;
        const unsigned P = (r << 9) | pb | ((__popc(pb & dlm) ^ (sm.dloff[r >> 5] >> (r & 31)) ^ dld) & 1u);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(smem_u32(ring + warp * TILE + done)), "l"(src + (size_t)P * 4096 + in), "r"(len), "r"(smem_u32(&full[warp])), "l"(pp)
                     : "memory");
        done += len;
      }
    }
    if (false) {
#endif
    mbar_expect_tx(&full[warp], TILE);
#ifdef ONECP
    {   // one 8 KB bulk copy when both 4 KB pages are physically adjacent (always without DLOC), else two
      unsigned Pp[2];
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const unsigned n = dlb + 2u * (unsigned)o + h, r = n >> 8, pb = (n & 255u) << 1;
        Pp[h] = (r << 9) | pb | ((__popc(pb & dlm) ^ (sm.dloff[r >> 5] >> (r & 31)) ^ dld) & 1u);
      }
      if (Pp[1] == Pp[0] + 1u) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(smem_u32(ring + warp * TILE)), "l"(src + (size_t)Pp[0] * 4096), "r"(8192), "r"(smem_u32(&full[warp])), "l"(pp)
                     : "memory");
      } else {
#pragma unroll
        for (int h = 0; h < 2; h++)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                       ::"r"(smem_u32(ring + warp * TILE + h * 4096)), "l"(src + (size_t)Pp[h] * 4096), "r"(4096), "r"(smem_u32(&full[warp])), "l"(pp)
                       : "memory");
      }
    }
    if (false)
#endif
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const unsigned n = dlb + 2u * (unsigned)o + h, r = n >> 8, pb = (n & 255u) << 1;
      const unsigned P = (r << 9) | pb | ((__popc(pb & dlm) ^ (sm.dloff[r >> 5] >> (r & 31)) ^ dld) & 1u);
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(smem_u32(ring + warp * TILE + h * 4096)), "l"(src + (size_t)P * 4096), "r"(4096), "r"(smem_u32(&full[warp])), "l"(pp)
                   : "memory");
    }
#ifdef CGU
    }
#endif
  };
#define DFIRST(c0, end) first(c0)
#define DNEXT(c, c0, end) ((c) + 16)
  if (lane == 0) issue(warp);
  long long nextc = warp;  // next chunk this warp will consume (one is always in flight)
  const uint8_t* myslot = ring + warp * TILE;
  auto acquire = [&](long long c) { mbar_wait(&full[warp], (unsigned)((c >> 4) & 1)); };
  long long pend = -1;
  auto release = [&](long long c) {
    __syncwarp();
#ifdef NOPF
    if (lane == 0) issue(c + 16);
#else
    if (lane == 0) { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); issue(c + 16); }
#endif
    nextc = c + 16;
  };
  // last chunk of a stage: the refill is issued only after the stage's release (the release fence waits for
  // in-flight bulk loads)
  auto release_last = [&](long long c, long long end) {
#ifdef EARLYR
    if (c + 16 < end || warp < EARLYR) { release(c); return; }   // warps < EARLYR refill before the hop fence
#else
    if (c + 16 < end) { release(c); return; }
#endif
    __syncwarp();
    if (lane == 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    pend = c + 16;
    nextc = c + 16;
  };
  auto flush = [&]() {
    if (pend >= 0) { if (lane == 0) issue(pend); pend = -1; }
  };
  auto first = [&](long long c0) { return c0 + ((warp - c0) & 15); };
  // skip (consume without compute) chunks [c0, c1) owned by this warp -- keeps the ring in step
  auto skip = [&](long long c0, long long c1) {
    for (long long c = first(c0); c < c1; c += 16) { acquire(c); release(c); }
  };

  unsigned long long hopg = 0;
  const unsigned nsm = p.nsm;
  auto cntp = [&](int d, unsigned long long g) { const int i = (int)(g % NCNT); return sm.cpg[d][i >> 5] + (i & 31) * 32; };
  auto hop_signal = [&]() {
    cbar();
    if (tid == 0) {
#if defined(NOFENCE)
      // timing experiment only (no release ordering: results may be wrong)
#elif defined(FREL)
      asm volatile("fence.release.gpu;" ::: "memory");   // release-only: no L1 invalidate (CCTL.IVALL)
#else
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
      asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(cntp(sm.mydie ^ 1, hopg)) : "memory");
      asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(cntp(sm.mydie, hopg)) : "memory");
    }
    cbar();   // no new loads (refills, K/V preloads) in flight while thread 0's release fence drains the SM
    hopg++;
    flush();
  };
  auto hop_wait = [&]() {
    const unsigned long long g = hopg - 1;
    if (tid == 0) {
      const unsigned target = nsm * (unsigned)(g / NCNT + 1);
      const unsigned* c = cntp(sm.mydie, g);
      unsigned v;
      do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory"); } while (v < target);
    }
    cbar();
  };

  float x[QMAX][4];
  int rnd_ts = 0;
  int pctx = 0;   // PROF2 slot base  // round index for TIMING stamps inside the helpers
  // ---------------- stage helpers (operate on x, Q rows) ----------------
  // A: norm + QKV + RoPE + KV append into layer `kvl` caches at positions posv+t
  // K rows < posv of this SM's head/slice for layer kvl, issued at the start of the layer (before stage A) so the
  // HBM latency under the weight stream overlaps the QKV stage; consumed by stage_attn's first sub-chunk
  uint4 kfE[4][2];
  auto preload_k = [&](int Q, int posv, int kvl) {
    const int g = head >> 2;
    const int S = posv + Q;
    const uint16_t* Kb0 = p.kcache + ((size_t)(kvl * NKV + g) * p.maxlen) * HDIM;
    KVCACHE
    const int acs = ACSF(S), asb = warp * acs, ase = min(S, asb + acs);
    const int kq = lane >> 2, kc = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int s = asb + nt * 8 + kq;
      if (s < ase && s < posv) {
        const uint4* src = (const uint4*)(KROW(s) + 16 * kc);
        kfE[nt][0] = __ldcg(src); kfE[nt][1] = __ldcg(src + 1);
      } else { kfE[nt][0] = make_uint4(0, 0, 0, 0); kfE[nt][1] = make_uint4(0, 0, 0, 0); }
    }
  };
#ifdef VQ8
  auto quant_i8q = [&](int Q, bool userr) {
    // int8 activations u = bf16(x*g) * rn, one scale per (token, 128-col group = this warp's columns)
#pragma unroll
    for (int t = 0; t < QMAX; t++) {
      const int c = 4 * tid;
      float u[4] = {0.f, 0.f, 0.f, 0.f};
      if (t < Q) {
        const uint32_t u0 = *(const uint32_t*)(sm.act + afrag_off(t, c)), u1 = *(const uint32_t*)(sm.act + afrag_off(t, c + 2));
        const float rn = userr ? sm.rr[t] : 1.f;
        u[0] = bf_lo(u0) * rn; u[1] = bf_hi(u0) * rn; u[2] = bf_lo(u1) * rn; u[3] = bf_hi(u1) * rn;
      }
      float m = fmaxf(fmaxf(fabsf(u[0]), fabsf(u[1])), fmaxf(fabsf(u[2]), fabsf(u[3])));
      for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      const float sc = m > 0.f ? m * (1.f / 127.f) : 1.f, isc = 1.f / sc;
      uint32_t pk = 0u; float h2 = 0.f, d2 = 0.f, q2 = 0.f;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int q = max(-127, min(127, __float2int_rn(u[e] * isc)));
        const float dq = sc * (float)q;
        h2 += u[e] * u[e]; d2 += (u[e] - dq) * (u[e] - dq); q2 += dq * dq;
        pk |= ((uint32_t)q & 0xffu) << (8 * e);
      }
      const int ks = c >> 5, k = c & 31;
      *(uint32_t*)(sm.act + 32768 + (ks * (4 * QMAX) + t * 4 + ((k & 15) >> 2)) * 8 + (k >= 16 ? 4 : 0)) = pk;
      h2 = warp_sum(h2); d2 = warp_sum(d2); q2 = warp_sum(q2);
      if (lane == 0) { sm.hs[t][warp] = sc; sm.hsum[warp][t][0] = h2; sm.hsum[warp][t][1] = d2; sm.hsum[warp][t][2] = q2; }
    }
  };
#endif
  auto stage_qkv = [&](long long cb, const uint16_t* nw, int Q, int posv, int kvl, const uint2* gp = nullptr) {
#ifdef HOIST
    float hcs = 1.f, hsn = 0.f;   // rope factors of my (first) epilogue entry: off the post-loop critical path
    if (tid < nab * QMAX * 4) {
      const int blk = tid / (QMAX * 4), tok = (tid / 4) % QMAX, pr = tid & 3, R = (ab0 + blk) * 8 + pr * 2;
      if (tok < Q && R < 2560) { const int fi = (R & 63) >> 1, ps = posv + tok; hcs = __ldg(p.rope_cos + ps * 32 + fi); hsn = __ldg(p.rope_sin + ps * 32 + fi); }
    }
#endif
#ifdef LRRQ
#ifdef VQ8
    for (int i = tid; i < ((nab + 1) & ~1) * QMAX * 8; i += NT) sm.acc[i] = 0.f;
    norm_act(sm, x, nw, Q, p.eps, tid, gp, true);
    quant_i8q(Q, false);
#else
    for (int i = tid; i < nab * QMAX * 8; i += NT) sm.acc[i] = 0.f;
    norm_act(sm, x, nw, Q, p.eps, tid, gp, true);
#endif
    cbar();
#else
    norm_act(sm, x, nw, Q, p.eps, tid, gp);
    for (int i = tid; i < nab * QMAX * 8; i += NT) sm.acc[i] = 0.f;
    cbar();
#endif
    for (long long c = DFIRST(cb, cb + nA); c < cb + nA; c = DNEXT(c, cb, cb + nA)) {
      acquire(c);
#ifdef VQ8
      {
        const int i = (int)(c - cb), b16 = i >> 2;
        float r[4];
        tile_16x512_ii(myslot, sm.act + 32768, sm.hs, (i & 3) * 16, lane, r);
        release_last(c, cb + nA);
        const int g = lane >> 2, q = lane & 3;
#pragma unroll
        for (int e = 0; e < 2; e++)
          if (2 * q + e < Q) {
            atomicAdd(&sm.acc[((2 * b16) * QMAX + 2 * q + e) * 8 + g], r[e]);
            atomicAdd(&sm.acc[((2 * b16 + 1) * QMAX + 2 * q + e) * 8 + g], r[2 + e]);
          }
      }
#elif defined(W16Q)
      const int i = (int)(c - cb), b16 = i >> 3;
      float r[4];
      tile_16x256(myslot, sm.act, (i & 7) * 16, lane, r);
      release_last(c, cb + nA);
      const int g = lane >> 2, q = lane & 3;
#pragma unroll
      for (int e = 0; e < 2; e++)
        if (2 * q + e < Q) {
          atomicAdd(&sm.acc[((2 * b16) * QMAX + 2 * q + e) * 8 + g], r[e]);
          atomicAdd(&sm.acc[((2 * b16 + 1) * QMAX + 2 * q + e) * 8 + g], r[2 + e]);
        }
#else
      const int i = (int)(c - cb), blk = i >> 2, tl = i & 3;
      float r0, r1;
      tile_8x512(myslot, sm.act, tl * 32, lane, r0, r1);
      release_last(c, cb + nA);
      const int tok = lane >> 2, row = (lane & 3) * 2;
      if (tok < Q) { atomicAdd(&sm.acc[(blk * QMAX + tok) * 8 + row], r0); atomicAdd(&sm.acc[(blk * QMAX + tok) * 8 + row + 1], r1); }
#endif
    }
    cbar();
    for (int i = tid; i < nab * QMAX * 4; i += NT) {
      const int blk = i / (QMAX * 4), tok = (i / 4) % QMAX, pr = i & 3;
      if (tok >= Q) continue;
      const int R = (ab0 + blk) * 8 + pr * 2;
#ifdef LRRQ
      float rs = 0.f;
#pragma unroll
      for (int w = 0; w < NCW; w++) rs += sm.misc[w][tok];
      const float rn = rsqrtf(rs * (1.f / HID) + p.eps);
#else
      const float rn = sm.rr[tok];
#endif
      float d0 = sm.acc[(blk * QMAX + tok) * 8 + pr * 2] * rn, d1 = sm.acc[(blk * QMAX + tok) * 8 + pr * 2 + 1] * rn;
#ifdef VQ8
      d0 *= p.dds[kvl * 3072 + R]; d1 *= p.dds[kvl * 3072 + R + 1];
#endif
      const int ps = posv + tok;
      if (R < 2560) {
        const int fi = (R & 63) >> 1;
#ifdef HOIST
        const float cs = i == tid ? hcs : p.rope_cos[ps * 32 + fi], sn = i == tid ? hsn : p.rope_sin[ps * 32 + fi];
#else
        const float cs = p.rope_cos[ps * 32 + fi], sn = p.rope_sin[ps * 32 + fi];
#endif
        const float o0 = d0 * cs - d1 * sn, o1 = d1 * cs + d0 * sn;
        d0 = o0; d1 = o1;
      }
#ifdef DFLAG
      if (R < 2048) st_rlx2(p.qkb + tok * 2048 + R, __float_as_uint(d0), __float_as_uint(d1));
      else {
        const uint32_t pk = pack2(d0, d1);
        if (R < 2560) *(uint32_t*)(KWR(kvl, (R - 2048) >> 6, ps) + (R & 63)) = pk;
        else *(uint32_t*)(VWR(kvl, (R - 2560) >> 6, ps) + (R & 63)) = pk;
        st_rlx(p.qkb + QMAX * 2048 + tok * 512 + ((R - 2048) >> 1), pk);
      }
#else
      if (R < 2048) *(float2*)(p.qbuf + tok * HID + R) = make_float2(d0, d1);
      else if (R < 2560) *(uint32_t*)(KWR(kvl, (R - 2048) >> 6, ps) + (R & 63)) = pack2(d0, d1);
      else *(uint32_t*)(VWR(kvl, (R - 2560) >> 6, ps) + (R & 63)) = pack2(d0, d1);
#endif
    }
  };
  // B: causal attention (query t sees keys <= posv+t) of my head over layer kvl, O-proj -> dst
  auto stage_attn = [&](long long cb, int Q, int posv, int kvl, float* dst) {
#if defined(PROF2) && defined(ATTD)
    const bool ast_ = rnd_ts == PROFR && tid == 0 && p.tim && kvl >= NLAYER;
    if (ast_) p.tim[blockIdx.x * 256 + 62] = gtime();
#endif
    const int g = head >> 2;
    const int S = posv + Q;
    const uint16_t* Kb0 = p.kcache + ((size_t)(kvl * NKV + g) * p.maxlen) * HDIM;
    KVCACHE
    const uint16_t* Vb0 = p.vcache + ((size_t)(kvl * NKV + g) * p.maxlen) * HDIM;
    const int acs = ACSF(S), asb = warp * acs, ase = min(S, asb + acs);
    // tensor-core scores: S[t][key] = q_t . k_key with m16n8k16 (A = query rows 0..7, B = 8 keys per n-tile).
    // Dims are permuted consistently in q and k: lane (key kq = lane/4, c = lane&3) holds dims [16c, 16c+16)
    // (coalesced 32 B loads); in k-step kk mma k-index 2c+e <-> dim 16c+4kk+e, 8+2c+e <-> 16c+4kk+2+e.
    const int kq = lane >> 2, kc = lane & 3;
    uint4 kf[4][2];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) { kf[nt][0] = make_uint4(0, 0, 0, 0); kf[nt][1] = make_uint4(0, 0, 0, 0); }
    uint32_t vreg[VR > 0 ? VR : 1];   // keys >= VR of a 32-key sub-chunk go to smem via cp.async (frees registers, no spills)
    uint32_t* vbw = (uint32_t*)sm.act + warp * (32 - VR) * 32;
#define VLD(j, ptr) do { if ((j) < VR) vreg[(j) < VR ? (j) : 0] = __ldcg(ptr); else cp_async4(vbw + ((j) - VR) * 32 + lane, ptr); } while (0)
#define VGET(j) ((j) < VR ? vreg[(j) < VR ? (j) : 0] : vbw[((j) - VR) * 32 + lane])
#ifdef ATTPV
#define VSW(j) ((((lane >> 2) ^ ((j) & 7)) << 2) | (lane & 3))
#else
#define VSW(j) lane
#endif
    {  // rows < posv were written in earlier rounds: load them before waiting for this round's QKV
      const int nv = min(32, ase - asb);
#pragma unroll
      for (int nt = 0; nt < 4; nt++) { kf[nt][0] = kfE[nt][0]; kf[nt][1] = kfE[nt][1]; }
#pragma unroll
      for (int j = 0; j < VR; j++)
        if (j < nv && asb + j < posv) VLD(j, (const unsigned*)(VROW(asb + j)) + lane);
      { const int je = min(nv, posv - asb);
#pragma unroll 2
        for (int j = VR; j < je; j++) cp_async4(vbw + (j - VR) * 32 + VSW(j), (const unsigned*)(VROW(asb + j)) + lane); }
    }
#ifndef DFLAG
    hop_wait();
#endif
    TS(1, 14);
#ifdef ENEW
    {  // this round's new K/V rows in my first sub-chunk: issue together with the q load (not after it)
      const int e1 = min(ase, asb + 32);
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const int s = asb + nt * 8 + kq;
        if (s < e1 && s >= posv) { const uint4* src = (const uint4*)(KROW(s) + 16 * kc); kf[nt][0] = __ldcg(src); kf[nt][1] = __ldcg(src + 1); }
      }
      for (int j = max(posv, asb); j < e1; j++) cp_async4(vbw + (j - asb - VR) * 32 + VSW(j - asb), (const unsigned*)(VROW(j)) + lane);
    }
#endif
#ifdef DFLAG
    for (int i = tid; i < QMAX * 64; i += NT) sm.qs[i >> 6][i & 63] = (i >> 6) < Q ? __uint_as_float(spin1(p.qkb + (i >> 6) * 2048 + head * 64 + (i & 63))) : 0.f;
#else
    for (int i = tid; i < QMAX * 64; i += NT) sm.qs[i >> 6][i & 63] = (i >> 6) < Q ? __ldcg(p.qbuf + (i >> 6) * HID + head * 64 + (i & 63)) : 0.f;
#endif
    cbar();
    TS(ATT_SEL(kvl), 11);
#if defined(PROF2) && defined(ATTD)
    if (ast_) p.tim[blockIdx.x * 256 + 63] = gtime();
#endif
#ifndef APFLATE
#ifdef APFS
    const int apt = (lane < 2 && warp < APF) ? warp * 2 + lane : 1 << 20;   // spread the prefetch issue over the warps
#else
    const int apt = tid;
#endif
    if (apt < 2 * APF) {   // L2-prefetch the gate/up chunks just past the ring while attention keeps DRAM idle
      const unsigned long long n = (unsigned long long)(cb + nB + 16) + (apt >> 1);
      int o = (int)(n % (unsigned long long)CR);
      if (o >= CTV) { o -= CTV; while (o >= CTD) o -= CTD; o += CTV; }
#ifdef CGU
      const unsigned pn = dlb + (cgu_b(o) >> 12) + (apt & 1), r = pn >> 8, pb = (pn & 255u) << 1;
#else
      const unsigned pn = dlb + 2u * (unsigned)o + (apt & 1), r = pn >> 8, pb = (pn & 255u) << 1;
#endif
      const unsigned P = (r << 9) | pb | ((__popc(pb & dlm) ^ (sm.dloff[r >> 5] >> (r & 31)) ^ dld) & 1u);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src + (size_t)P * 4096), "r"(4096) : "memory");
    }
#endif
    const uint16_t* Kb = Kb0;
    const uint16_t* Vb = Vb0;
    float a0[QMAX], a1[QMAX];
#pragma unroll
    for (int t = 0; t < QMAX; t++) { a0[t] = 0.f; a1[t] = 0.f; }
    float m_run = -INFINITY, l_run = 0.f;   // query row kq (replicated over the row's 4 lanes)
    uint32_t qa[4][2];
#ifdef QAV
    {  // branch-free: rows >= Q of sm.qs are zero; rows >= QMAX masked
      const uint32_t mk = kq < QMAX ? 0xffffffffu : 0u;
      const float4* qr = (const float4*)(sm.qs[min(kq, QMAX - 1)] + 16 * kc);
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const float4 v = qr[kk];
        qa[kk][0] = pack2(v.x, v.y) & mk;
        qa[kk][1] = pack2(v.z, v.w) & mk;
      }
    }
#else
    {
      const bool ok = kq < Q;
      const float* qr = sm.qs[ok ? kq : 0] + 16 * kc;
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        qa[kk][0] = ok ? pack2(qr[4 * kk], qr[4 * kk + 1]) : 0u;
        qa[kk][1] = ok ? pack2(qr[4 * kk + 2], qr[4 * kk + 3]) : 0u;
      }
    }
#endif
#ifdef ATTPV
    const float scl = p.attn_scale * 1.4426950408889634f;
    // PV on tensor cores: O^T[dim][tok] += V^T[dim][key] * P^T[key][tok]; A = V^T via ldmatrix.trans from the swizzled
    // staging rows, B = P^T straight from the score accumulators (bf16), C: m-tile mt = dims 16mt.., n = tokens 0..7
    float oacc[4][4];
#pragma unroll
    for (int mt = 0; mt < 4; mt++) { oacc[mt][0] = oacc[mt][1] = oacc[mt][2] = oacc[mt][3] = 0.f; }
    const uint32_t vbase = smem_u32(vbw);
    for (int s0 = asb; s0 < ase; s0 += 32) {
      const int nv = min(32, ase - s0);
#ifdef ENEW
      const int lo = (s0 == asb) ? asb + 32 : 0;
#else
      const int lo = (s0 == asb) ? posv : 0;
#endif
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const int s = s0 + nt * 8 + kq;
        if (s < ase && s >= lo) {
#ifdef DFLAG
          if (s >= posv) {   // this round's rows: from the flagged staging buffer (no A->B barrier)
            const uint32_t* kp = p.qkb + QMAX * 2048 + (s - posv) * 512 + g * 32 + 8 * kc;
            spin8(kp, kf[nt][0], kf[nt][1]);
          } else
#endif
          {
          const uint4* src = (const uint4*)(KROW(s) + 16 * kc);
          kf[nt][0] = __ldcg(src); kf[nt][1] = __ldcg(src + 1);
          }
        }
      }
#pragma unroll 2
#ifdef DFLAG
      {  // old rows via cp.async; this round's rows (<= QMAX, consecutive): all loads issued first, then re-polled
        const int j0 = max(0, lo - s0), jn = max(j0, posv - s0);
        for (int j = j0; j < min(nv, jn); j++) cp_async4(vbw + j * 32 + VSW(j), (const unsigned*)(VROW(s0 + j)) + lane);
        if (jn < nv) {
          const uint32_t* vp = p.qkb + QMAX * 2048 + (s0 + jn - posv) * 512 + 256 + g * 32 + lane;
          uint32_t vv[QMAX];
#pragma unroll
          for (int k = 0; k < QMAX; k++) vv[k] = jn + k < nv ? ld_rlx(vp + k * 512) : 0u;
#pragma unroll
          for (int k = 0; k < QMAX; k++)
            if (jn + k < nv) {
              while (vv[k] == QSENT) vv[k] = ld_rlx(vp + k * 512);
              vbw[(jn + k) * 32 + VSW(jn + k)] = vv[k];
            }
        }
      }
#else
      for (int j = max(0, lo - s0); j < nv; j++) cp_async4(vbw + j * 32 + VSW(j), (const unsigned*)(VROW(s0 + j)) + lane);
#endif
      const int nks = (nv + 15) >> 4;
      for (int j = nv; j < nks * 16; j++) vbw[j * 32 + lane] = 0u;   // rows past the keys: P is 0 there, V must be finite
      float sc[4][2];
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        mma(c0, c1, c2, c3, qa[0][0], qa[0][1], kf[nt][0].x, kf[nt][0].y);
        mma(c0, c1, c2, c3, qa[1][0], qa[1][1], kf[nt][0].z, kf[nt][0].w);
        mma(c0, c1, c2, c3, qa[2][0], qa[2][1], kf[nt][1].x, kf[nt][1].y);
        mma(c0, c1, c2, c3, qa[3][0], qa[3][1], kf[nt][1].z, kf[nt][1].w);
        const int key = s0 + nt * 8 + 2 * kc;
        sc[nt][0] = (kq < Q && key < ase && key <= posv + kq) ? c0 * scl : -INFINITY;
        sc[nt][1] = (kq < Q && key + 1 < ase && key + 1 <= posv + kq) ? c1 * scl : -INFINITY;
        mx = fmaxf(mx, fmaxf(sc[nt][0], sc[nt][1]));
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mn = fmaxf(m_run, mx);
      const float corr = (mn == -INFINITY) ? 1.f : exp2f(m_run - mn);
      float sum = 0.f;
      uint32_t pb[4];
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const float p0 = (sc[nt][0] == -INFINITY) ? 0.f : exp2f(sc[nt][0] - mn);
        const float p1 = (sc[nt][1] == -INFINITY) ? 0.f : exp2f(sc[nt][1] - mn);
        sum += p0 + p1;
        pb[nt] = pack2(p0, p1);
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      l_run = l_run * corr + sum;
      m_run = mn;
      const float cr0 = __shfl_sync(0xffffffffu, corr, (2 * kc) * 4), cr1 = __shfl_sync(0xffffffffu, corr, (2 * kc + 1) * 4);
#pragma unroll
      for (int mt = 0; mt < 4; mt++) { oacc[mt][0] *= cr0; oacc[mt][1] *= cr1; oacc[mt][2] *= cr0; oacc[mt][3] *= cr1; }
      asm volatile("cp.async.wait_all;" ::: "memory");
      __syncwarp();
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        if (ks < nks) {
          const int key = ks * 16 + ((lane >> 4) << 3) + (lane & 7);   // matrices: (k0-7,d0-7) (k0-7,d8-15) (k8-15,d0-7) (k8-15,d8-15)
#pragma unroll
          for (int mt = 0; mt < 4; mt++) {
            const int ch = mt * 2 + ((lane >> 3) & 1);
            uint32_t a0, a1, a2, a3;
            ldsm4t(vbase + key * 128 + ((ch ^ (key & 7)) << 4), a0, a1, a2, a3);
            mma4(oacc[mt], a0, a1, a2, a3, pb[2 * ks], pb[2 * ks + 1]);
          }
        }
      }
      __syncwarp();
    }
#else
    const float scl = p.attn_scale * 1.4426950408889634f;
    for (int s0 = asb; s0 < ase; s0 += 32) {
      const int nv = min(32, ase - s0);
#ifdef ENEW
      const int lo = (s0 == asb) ? asb + 32 : 0;
#else
      const int lo = (s0 == asb) ? posv : 0;
#endif
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const int s = s0 + nt * 8 + kq;
        if (s < ase && s >= lo) {
          const uint4* src = (const uint4*)(KROW(s) + 16 * kc);
          kf[nt][0] = __ldcg(src); kf[nt][1] = __ldcg(src + 1);
        }
      }
#pragma unroll
      for (int j = 0; j < VR; j++)
        if (j < nv && s0 + j >= lo) VLD(j, (const unsigned*)(VROW(s0 + j)) + lane);
#pragma unroll 2
      for (int j = max(VR, lo - s0); j < nv; j++) cp_async4(vbw + (j - VR) * 32 + lane, (const unsigned*)(VROW(s0 + j)) + lane);
      float sc[4][2];
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        mma(c0, c1, c2, c3, qa[0][0], qa[0][1], kf[nt][0].x, kf[nt][0].y);
        mma(c0, c1, c2, c3, qa[1][0], qa[1][1], kf[nt][0].z, kf[nt][0].w);
        mma(c0, c1, c2, c3, qa[2][0], qa[2][1], kf[nt][1].x, kf[nt][1].y);
        mma(c0, c1, c2, c3, qa[3][0], qa[3][1], kf[nt][1].z, kf[nt][1].w);
        const int key = s0 + nt * 8 + 2 * kc;
        sc[nt][0] = (kq < Q && key < ase && key <= posv + kq) ? c0 * scl : -INFINITY;
        sc[nt][1] = (kq < Q && key + 1 < ase && key + 1 <= posv + kq) ? c1 * scl : -INFINITY;
        mx = fmaxf(mx, fmaxf(sc[nt][0], sc[nt][1]));
      }
      TSW(ATT_SEL(kvl) && s0 == asb, 32 + warp);
#if defined(PROF2) && defined(AWS)
      if (rnd_ts == PROFR && kvl == 6 && s0 == asb && lane == 0 && p.tim) p.tim[blockIdx.x * 256 + 224 + warp] = gtime();
#endif
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mn = fmaxf(m_run, mx);
      const float corr = (mn == -INFINITY) ? 1.f : exp2f(m_run - mn);
      float sum = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const float pv = (sc[nt][e] == -INFINITY) ? 0.f : exp2f(sc[nt][e] - mn);
          sum += pv;
          if (kq < QMAX) sm.pw[warp][kq][nt * 8 + 2 * kc + e] = pv;
        }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      l_run = l_run * corr + sum;
      m_run = mn;
      if (kc == 0 && kq < QMAX) sm.pc[warp][kq] = corr;
      __syncwarp();
      asm volatile("cp.async.wait_all;" ::: "memory");
#if defined(PROF2) && defined(AWS)
      if (rnd_ts == PROFR && kvl == 6 && s0 == asb && lane == 0 && p.tim) p.tim[blockIdx.x * 256 + 240 + warp] = gtime();
#endif
#pragma unroll
      for (int t = 0; t < QMAX; t++)
        if (t < Q) { const float cr = sm.pc[warp][t]; a0[t] *= cr; a1[t] *= cr; }
#pragma unroll
      for (int j = 0; j < VR; j++) {
        if (j < nv) {
          const float v0 = bf_lo(vreg[j]), v1 = bf_hi(vreg[j]);
#pragma unroll
          for (int t = 0; t < QMAX; t++) { const float pj = sm.pw[warp][t][j]; a0[t] = fmaf(pj, v0, a0[t]); a1[t] = fmaf(pj, v1, a1[t]); }
        }
      }
#pragma unroll 2
      for (int j = VR; j < nv; j++) {
        const uint32_t vv = vbw[(j - VR) * 32 + lane];
        const float v0 = bf_lo(vv), v1 = bf_hi(vv);
#pragma unroll
        for (int t = 0; t < QMAX; t++) { const float pj = sm.pw[warp][t][j]; a0[t] = fmaf(pj, v0, a0[t]); a1[t] = fmaf(pj, v1, a1[t]); }
      }
      if (false)
#pragma unroll
      for (int j = 0; j < 32; j++) {
        if (j < nv) {
          const uint32_t vv = VGET(j);
          const float v0 = bf_lo(vv), v1 = bf_hi(vv);
#pragma unroll
          for (int t = 0; t < QMAX; t++)
            if (t < Q) { const float pj = sm.pw[warp][t][j]; a0[t] = fmaf(pj, v0, a0[t]); a1[t] = fmaf(pj, v1, a1[t]); }
        }
      }
      __syncwarp();
    }
#endif
    TSW(ATT_SEL(kvl), 48 + warp);
#ifdef TIMING
    if (ATT_SEL(kvl) && tid == 0 && p.tim) { p.tim[blockIdx.x * 64 + 17] = asb; p.tim[blockIdx.x * 64 + 18] = ase; p.tim[blockIdx.x * 64 + 19] = posv; }
#endif
#ifdef ATTPV
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
#pragma unroll
      for (int e = 0; e < 2; e++)
        if (2 * kc + e < QMAX) { sm.part[warp][2 * kc + e][mt * 16 + kq] = oacc[mt][e]; sm.part[warp][2 * kc + e][mt * 16 + 8 + kq] = oacc[mt][2 + e]; }
#else
#pragma unroll
    for (int t = 0; t < QMAX; t++) { sm.part[warp][t][2 * lane] = a0[t]; sm.part[warp][t][2 * lane + 1] = a1[t]; }
#endif
    if (kc == 0 && kq < QMAX) { sm.part[warp][kq][64] = m_run; sm.part[warp][kq][65] = l_run; }
    cbar();
    TS(1, 15);
#if defined(PROF2) && defined(ATTD)
    if (ast_) p.tim[blockIdx.x * 256 + 64] = gtime();
#endif
#ifdef COMB2
    if (tid < QMAX * 64) {   // a warp covers 32 outputs of one token: per-warp weights computed once (lane w), broadcast by shfl
      const int t = tid >> 6, d = tid & 63;
      float o = 0.f;
      if (t < Q) {
        const float mw = lane < NCW ? sm.part[lane][t][64] : -INFINITY;
        const float lw = lane < NCW ? sm.part[lane][t][65] : 0.f;
        const float M = warp_max(mw);
        const float e = (mw == -INFINITY) ? 0.f : exp2f(mw - M);
        const float den = warp_sum(e * lw);
        float num = 0.f;
#pragma unroll
        for (int w = 0; w < NCW; w++) num = fmaf(sm.part[w][t][d], __shfl_sync(0xffffffffu, e, w), num);
        o = num / den;
      }
      *(uint16_t*)(sm.ofrag + afrag_off(t, d)) = f2bf(o);
    }
#else
    for (int i = tid; i < QMAX * 64; i += NT) {
      const int t = i >> 6, d = i & 63;
      float o = 0.f;
      if (t < Q) {
        float M = -INFINITY;
        WUNR for (int w = 0; w < NCW; w++) M = fmaxf(M, sm.part[w][t][64]);
        float num = 0.f, den = 0.f;
        WUNR for (int w = 0; w < NCW; w++) {
          const float mw = sm.part[w][t][64];
          const float e = (mw == -INFINITY) ? 0.f : exp2f(mw - M);
          num = fmaf(sm.part[w][t][d], e, num); den = fmaf(sm.part[w][t][65], e, den);
        }
        o = num / den;
      }
      *(uint16_t*)(sm.ofrag + afrag_off(t, d)) = f2bf(o);
    }
#endif
    cbar();
    TS(ATT_SEL(kvl), 12);
#if defined(PROF2) && defined(ATTD)
    if (ast_) p.tim[blockIdx.x * 256 + 65] = gtime();
#endif
#ifdef APFLATE
    if (tid < 2 * APF) {   // L2-prefetch the gate/up chunks just past the ring while attention keeps DRAM idle
      const unsigned long long n = (unsigned long long)(cb + nB + 16) + (tid >> 1);
      int o = (int)(n % (unsigned long long)CR);
      if (o >= CTV) { o -= CTV; while (o >= CTD) o -= CTD; o += CTV; }
      const unsigned pn = dlb + 2u * (unsigned)o + (tid & 1), r = pn >> 8, pb = (pn & 255u) << 1;
      const unsigned P = (r << 9) | pb | ((__popc(pb & dlm) ^ (sm.dloff[r >> 5] >> (r & 31)) ^ dld) & 1u);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src + (size_t)P * 4096), "r"(4096) : "memory");
    }
#endif
    for (long long c = DFIRST(cb, cb + nB); c < cb + nB; c = DNEXT(c, cb, cb + nB)) {
      acquire(c);
      const int i = (int)(c - cb), rowbase = (ot0 + i) * 64;
#if defined(W16D) && !defined(W16NO)
      float r[4][4];
      tile_64x64w(myslot, sm.ofrag, lane, r);
      release_last(c, cb + nB);
      red_w16(dst, HID, rowbase, Q, lane, r);
#else
      float r[8][2];
      tile_64x64(myslot, sm.ofrag, lane, r);
      release_last(c, cb + nB);
      const int tok = lane >> 2;
      if (tok < Q) {
#pragma unroll
        for (int rb = 0; rb < 8; rb++) red2(dst + tok * HID + rowbase + rb * 8 + (lane & 3) * 2, r[rb][0], r[rb][1]);
      }
#endif
    }
  };
  // C: norm + gate/up + SiLU + down -> dst
  auto quant_i8 = [&](int Q, bool userr, bool sums = true) {
#ifdef QPH
    if (Q > 1) {
      const int c = 4 * tid, ks = c >> 5, k = c & 31;
      float u[QMAX][4], m[QMAX], h2[QMAX], d2[QMAX], q2[QMAX], sc[QMAX];
#pragma unroll
      for (int t = 0; t < QMAX; t++) {
        u[t][0] = u[t][1] = u[t][2] = u[t][3] = 0.f;
        if (t < Q) {
          const uint32_t u0 = *(const uint32_t*)(sm.act + afrag_off(t, c)), u1 = *(const uint32_t*)(sm.act + afrag_off(t, c + 2));
          const float rn = userr ? sm.rr[t] : 1.f;
          u[t][0] = bf_lo(u0) * rn; u[t][1] = bf_hi(u0) * rn; u[t][2] = bf_lo(u1) * rn; u[t][3] = bf_hi(u1) * rn;
        }
        m[t] = fmaxf(fmaxf(fabsf(u[t][0]), fabsf(u[t][1])), fmaxf(fabsf(u[t][2]), fabsf(u[t][3])));
      }
#pragma unroll
      for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int t = 0; t < QMAX; t++) if (t < Q) m[t] = fmaxf(m[t], __shfl_xor_sync(0xffffffffu, m[t], o));
#pragma unroll
      for (int t = 0; t < QMAX; t++) {
        sc[t] = m[t] > 0.f ? m[t] * (1.f / 127.f) : 1.f;
        const float isc = 1.f / sc[t];
        uint32_t pk = 0u; h2[t] = 0.f; d2[t] = 0.f; q2[t] = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int q = max(-127, min(127, __float2int_rn(u[t][e] * isc)));
          const float dq = sc[t] * (float)q;
          h2[t] += u[t][e] * u[t][e]; d2[t] += (u[t][e] - dq) * (u[t][e] - dq); q2[t] += dq * dq;
          pk |= ((uint32_t)q & 0xffu) << (8 * e);
        }
        if (t < Q) *(uint32_t*)(sm.act + 32768 + (ks * (4 * QMAX) + t * 4 + ((k & 15) >> 2)) * 8 + (k >= 16 ? 4 : 0)) = pk;
      }
      if (sums) {
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
          for (int t = 0; t < QMAX; t++) if (t < Q) {
            h2[t] += __shfl_xor_sync(0xffffffffu, h2[t], o); d2[t] += __shfl_xor_sync(0xffffffffu, d2[t], o); q2[t] += __shfl_xor_sync(0xffffffffu, q2[t], o);
          }
      }
      if (lane == 0) {
#pragma unroll
        for (int t = 0; t < QMAX; t++) if (t < Q) { sm.hs[t][warp] = sc[t]; sm.hsum[warp][t][0] = h2[t]; sm.hsum[warp][t][1] = d2[t]; sm.hsum[warp][t][2] = q2[t]; }
      }
      return;
    }
#endif
    // int8 activations u = bf16(x*g) * rn, one scale per (token, 128-col group = this warp's columns)
#pragma unroll
    for (int t = 0; t < QMAX; t++) {
#ifdef QSKIP
      if (t >= Q) break;
#endif
      const int c = 4 * tid;
      float u[4] = {0.f, 0.f, 0.f, 0.f};
      if (t < Q) {
        const uint32_t u0 = *(const uint32_t*)(sm.act + afrag_off(t, c)), u1 = *(const uint32_t*)(sm.act + afrag_off(t, c + 2));
        const float rn = userr ? sm.rr[t] : 1.f;
        u[0] = bf_lo(u0) * rn; u[1] = bf_hi(u0) * rn; u[2] = bf_lo(u1) * rn; u[3] = bf_hi(u1) * rn;
      }
      float m = fmaxf(fmaxf(fabsf(u[0]), fabsf(u[1])), fmaxf(fabsf(u[2]), fabsf(u[3])));
      for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      const float sc = m > 0.f ? m * (1.f / 127.f) : 1.f, isc = 1.f / sc;
      uint32_t pk = 0u; float h2 = 0.f, d2 = 0.f, q2 = 0.f;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int q = max(-127, min(127, __float2int_rn(u[e] * isc)));
        const float dq = sc * (float)q;
        h2 += u[e] * u[e]; d2 += (u[e] - dq) * (u[e] - dq); q2 += dq * dq;
        pk |= ((uint32_t)q & 0xffu) << (8 * e);
      }
      const int ks = c >> 5, k = c & 31;
      *(uint32_t*)(sm.act + 32768 + (ks * (4 * QMAX) + t * 4 + ((k & 15) >> 2)) * 8 + (k >= 16 ? 4 : 0)) = pk;
#ifdef QSKIP
      if (sums) { h2 = warp_sum(h2); d2 = warp_sum(d2); q2 = warp_sum(q2); }
#else
      h2 = warp_sum(h2); d2 = warp_sum(d2); q2 = warp_sum(q2);
#endif
      if (lane == 0) { sm.hs[t][warp] = sc; sm.hsum[warp][t][0] = h2; sm.hsum[warp][t][1] = d2; sm.hsum[warp][t][2] = q2; }
    }
  };
#ifdef VI8
  int i8off = 0;
#endif
  auto stage_mlp = [&](long long cb, const uint16_t* nw, int Q, float* dst, bool i8 = false, const uint2* gp = nullptr) {
#if defined(PROF2) && defined(MWTD)
#ifdef MWTV
    const bool mst_ = rnd_ts == PROFR && tid == 0 && p.tim && !i8 && nw == p.mlp_norm + 6 * HID;
#else
    const bool mst_ = rnd_ts == PROFR && tid == 0 && p.tim && i8;
#endif
    if (mst_) p.tim[blockIdx.x * 256 + 56] = gtime();
#endif
#ifdef LRR
    for (int i = tid; i < 2 * MAXCB * QMAX * 8; i += NT) sm.acc[i] = 0.f;
    norm_act(sm, x, nw, Q, p.eps, tid, gp, true);
    if (i8) quant_i8(Q, false, false);   // reads only this thread's own act entries
    const int nGx = i8 ? nG8 : nG;
    cbar();
#else
    norm_act(sm, x, nw, Q, p.eps, tid, gp);
    if (i8) quant_i8(Q, false, false);
    const int nGx = i8 ? nG8 : nG;
    for (int i = tid; i < 2 * MAXCB * QMAX * 8; i += NT) sm.acc[i] = 0.f;
    cbar();
#endif
#if defined(PROF2) && defined(MWTD)
    if (mst_) p.tim[blockIdx.x * 256 + 57] = gtime();
#endif
    const unsigned long long st0 = p.stat ? gtime() : 0ull;
    const long long gpend = cb + nGx + nD - 16;   // stay clear of the hop at the end of stage C
#if defined(PROF2) && defined(GWT)
    const bool gw = rnd_ts == PROFR && lane == 0 && p.tim && nw == p.mlp_norm + 6 * HID && !i8;
    unsigned long long gws = 0, gcs = 0, gt0 = gtime();
#endif
#if defined(ACTR) && defined(W16)
    uint2 bfr[16];
    if (!i8) {   // every chunk of this warp uses the same k tile ((c - cb) & 7)
      const int kt = (int)((DFIRST(cb, cb + nGx) - cb) & 7);
#pragma unroll
      for (int j = 0; j < 16; j++) bfr[j] = *(const uint2*)(sm.act + (kt * 16 + j) * 256 + lane * 8);
    }
#endif
    for (long long c = DFIRST(cb, cb + nGx); c < cb + nGx; c = DNEXT(c, cb, cb + nGx)) {
      if (lane < 2 && c + 16 * (GPF + 1) < gpend) pfch((unsigned long long)(c + 16 * (GPF + 1)), lane);
#if defined(PROF2) && defined(GWT)
      const unsigned long long ga = gw ? gtime() : 0ull;
      acquire(c);
      const unsigned long long gb = gw ? gtime() : 0ull;
#ifndef GWT2
      gws += gb - ga;
#endif
#else
      acquire(c);
#endif
      const int i = (int)(c - cb);
#ifdef W16
      if (!i8) {   // 16-row x 256-col chunks: block pair b16 (8-row blocks 2 b16, 2 b16 + 1), gate/up, k tile i & 7
        const int b16 = i >> 4, wh = (i >> 3) & 1;
        int i0 = wh * MAXCB + 2 * b16, i1 = i0 + 1;
#ifdef W16H
        if (i >= 16 * (ncb >> 1)) { i0 = 2 * (ncb >> 1); i1 = MAXCB + 2 * (ncb >> 1); }   // mixed unit: 8 gate + 8 up rows
#endif
        float r[4];
#ifdef ACTR
        tile_16x256_b(myslot, bfr, lane, r);
        if (false)
#endif
#ifdef ERL
        {
          uint4 av[16];
#pragma unroll
          for (int k = 0; k < 16; k++) av[k] = *(const uint4*)(myslot + k * 512 + lane * 16);
#ifdef ERLD
          {   // register dependency on every loaded word: all LDS have returned before the refill is issued
            unsigned dep = 0u;
#pragma unroll
            for (int k = 0; k < 16; k++) dep |= av[k].x | av[k].y | av[k].z | av[k].w;
            asm volatile("" :: "r"(dep) : "memory");
          }
          __syncwarp();
          if (lane == 0) issue(c + 16);
#else
          __syncwarp();
          if (lane == 0) { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); issue(c + 16); }
#endif
          nextc = c + 16;
          tile_16x256_r(av, sm.act, (i & 7) * 16, lane, r);
        }
        if (false)
#endif
#ifdef CGU
        tile_16x256_c(myslot, sm.act, (i & 7) * 16, lane, r);
#else
        tile_16x256(myslot, sm.act, (i & 7) * 16, lane, r);
#endif
#ifdef ERL
        if (false)
#endif
#if defined(PROF2) && defined(GWT2)
        { const unsigned long long t1 = gw ? gtime() : 0ull; release(c); if (gw) { gws += t1 - gb; gcs += gtime() - t1; } }
#else
        release(c);
#endif
        const int g = lane >> 2, q = lane & 3;
#pragma unroll
        for (int e = 0; e < 2; e++)
          if (2 * q + e < Q) {
#ifdef NOATOM
            sm.acc[(i0 * QMAX + 2 * q + e) * 8 + g] = r[e]; sm.acc[(i1 * QMAX + 2 * q + e) * 8 + g] = r[2 + e];   // timing bound only (wrong results)
#else
            atomicAdd(&sm.acc[(i0 * QMAX + 2 * q + e) * 8 + g], r[e]);
            atomicAdd(&sm.acc[(i1 * QMAX + 2 * q + e) * 8 + g], r[2 + e]);
#endif
          }
      } else
#endif
      {
      int blk, which;
      float r0, r1;
#ifdef W16I
      if (i8) {   // 16-row units: [gate 4 chunks][up 4 chunks] of 512 cols
        const int b16 = i >> 3, wh = (i >> 2) & 1;
        int i0 = wh * MAXCB + 2 * b16, i1 = i0 + 1;
#ifdef W16H
        if (i >= 8 * (ncb >> 1)) { i0 = 2 * (ncb >> 1); i1 = MAXCB + 2 * (ncb >> 1); }
#endif
        float r[4];
        tile_16x512_ii(myslot, sm.act + 32768, sm.hs, (i & 3) * 16, lane, r);
        release(c);
        const int g = lane >> 2, q = lane & 3;
#pragma unroll
        for (int e = 0; e < 2; e++)
          if (2 * q + e < Q) {
#ifdef NOATOM
            sm.acc[(i0 * QMAX + 2 * q + e) * 8 + g] = r[e]; sm.acc[(i1 * QMAX + 2 * q + e) * 8 + g] = r[2 + e];   // timing bound only (wrong results)
#else
            atomicAdd(&sm.acc[(i0 * QMAX + 2 * q + e) * 8 + g], r[e]);
            atomicAdd(&sm.acc[(i1 * QMAX + 2 * q + e) * 8 + g], r[2 + e]);
#endif
          }
        continue;
      }
#endif
      if (i8) { blk = i >> 2; which = (i >> 1) & 1; tile_8x1024_ii(myslot, sm.act + 32768, sm.hs, (i & 1) * 32, lane, r0, r1); }
      else
      { blk = i >> 3; which = (i >> 2) & 1;
        tile_8x512(myslot, sm.act, (i & 3) * 32, lane, r0, r1); }
      release(c);
      const int tok = lane >> 2, row = (lane & 3) * 2;
      if (tok < Q) { float* a = &sm.acc[((which * MAXCB + blk) * QMAX + tok) * 8 + row]; atomicAdd(a, r0); atomicAdd(a + 1, r1); }
      }
#if defined(PROF2) && defined(GWT)
#ifndef GWT2
      if (gw) gcs += gtime() - gb;
#endif
#endif
    }
#if defined(PROF2) && defined(GWT)
    if (gw) { p.tim[blockIdx.x * 256 + 224 + warp] = gws; p.tim[blockIdx.x * 256 + 240 + warp] = gcs; p.tim[blockIdx.x * 256 + 0 + warp] = gt0; p.tim[blockIdx.x * 256 + 16 + warp] = gtime(); }
#endif
#if defined(PROF2) && defined(WSTAMP)
    if (rnd_ts == PROFR && lane == 0 && p.tim && nw == p.mlp_norm + 5 * HID && !i8) p.tim[blockIdx.x * 256 + 240 + warp] = gtime();
#endif
    cbar();
    TS(rnd_ts == 3 && nw == p.mlp_norm + 5 * HID, 13);
#if defined(PROF2) && defined(MWTD)
    if (mst_) p.tim[blockIdx.x * 256 + 58] = gtime();
#endif
    for (int i = tid; i < QMAX * 64; i += NT) {
      const int t = i >> 6, r = i & 63;
      float sv = 0.f;
#ifdef LRR
      float rs = 0.f;
#pragma unroll
      for (int w = 0; w < NCW; w++) rs += sm.misc[w][t];
      const float rn = rsqrtf(rs * (1.f / HID) + p.eps);
      if (r == 0) sm.rr[t] = rn;
#endif
      if (t < Q && r < ncb * 8) {
#ifndef LRR
        const float rn = sm.rr[t];
#endif
        float gg = sm.acc[((0 * MAXCB + (r >> 3)) * QMAX + t) * 8 + (r & 7)] * rn;
        float uu = sm.acc[((1 * MAXCB + (r >> 3)) * QMAX + t) * 8 + (r & 7)] * rn;
#ifdef VI8
        if (i8) { gg *= p.dgs[i8off + me[M_CBLK0] * 8 + r]; uu *= p.dus[i8off + me[M_CBLK0] * 8 + r]; }
#else
        if (i8) { gg *= p.dgs[me[M_CBLK0] * 8 + r]; uu *= p.dus[me[M_CBLK0] * 8 + r]; }
#endif
        sv = gg / (1.f + __expf(-gg)) * uu;
      }
#ifdef VD8
      if (i8) sm.qs[t][r] = sv; else
#endif
      *(uint16_t*)(sm.ofrag + afrag_off(t, r)) = f2bf(sv);
    }
    cbar();
#ifdef VD8
    if (i8) {   // per-token int8 quantization of this SM's 64 SiLU outputs -> s8 A fragments in ofrag
      if (tid < QMAX) { float m = 0.f; for (int r = 0; r < 64; r++) m = fmaxf(m, fabsf(sm.qs[tid][r])); sm.dsc[tid] = m > 0.f ? m * (1.f / 127.f) : 1.f; }
      cbar();
      for (int i = tid; i < QMAX * 16; i += NT) {
        const int t = i >> 4, k = (i & 15) * 4, ks = k >> 5, kk = k & 31;
        const float is = 1.f / sm.dsc[t];
        uint32_t pk = 0u;
#pragma unroll
        for (int e = 0; e < 4; e++) pk |= ((uint32_t)max(-127, min(127, __float2int_rn(sm.qs[t][k + e] * is))) & 0xffu) << (8 * e);
        *(uint32_t*)(sm.ofrag + (ks * (4 * QMAX) + t * 4 + ((kk & 15) >> 2)) * 8 + (kk >= 16 ? 4 : 0)) = pk;
      }
      cbar();
    }
    const int nDx = i8 ? 16 : nD;
#else
    const int nDx = nD;
#endif
    const long long cbD = cb + nGx;
    for (long long c = DFIRST(cbD, cbD + nDx); c < cbD + nDx; c = DNEXT(c, cbD, cbD + nDx)) {
      acquire(c);
#ifdef VD8
      if (i8) {
        const int rowbase = (int)(c - cbD) * 128;
        float rq[16][2];
        tile_128x64_ii(myslot, sm.ofrag, lane, rq);
        release_last(c, cbD + nDx);
        const int tok = lane >> 2;
        if (tok < Q) {
          const float hsc = sm.dsc[tok];
          const float* ds = p.dds + (i8off >> 2);
#pragma unroll
          for (int rb = 0; rb < 16; rb++) {
            const int row = rowbase + rb * 8 + (lane & 3) * 2;
            red2(dst + tok * HID + row, rq[rb][0] * hsc * ds[row], rq[rb][1] * hsc * ds[row + 1]);
          }
        }
        continue;
      }
#endif
      const int rowbase = (int)(c - cbD) * 64;
#if defined(W16D) && !defined(W16ND)
      float rw[4][4];
      tile_64x64w(myslot, sm.ofrag, lane, rw);
      release_last(c, cbD + nDx);
      red_w16(dst, HID, rowbase, Q, lane, rw);
      continue;
#endif
      float r[8][2];
      tile_64x64(myslot, sm.ofrag, lane, r);
      release_last(c, cbD + nDx);
      const int tok = lane >> 2;
      if (tok < Q) {
#pragma unroll
#ifdef CNTD
        for (int rb = 0; rb < 8; rb++) {
          unsigned long long* q = p.dC64 + (dst - p.dC) + tok * HID + rowbase + rb * 8 + (lane & 3) * 2;
          red64(q, r[rb][0]); red64(q + 1, r[rb][1]);
        }
#else
        for (int rb = 0; rb < 8; rb++) red2(dst + tok * HID + rowbase + rb * 8 + (lane & 3) * 2, r[rb][0], r[rb][1]);
#endif
      }
    }
#if defined(PROF2) && defined(MWTD)
    if (mst_) p.tim[blockIdx.x * 256 + 60] = gtime();
#endif
    if (p.stat) { cbar(); if (tid == 0) p.stat[srow * 4 + 0] += gtime() - st0; }
  };
  // LM: final norm, logits for my row blocks; argmax per row t in [t0, Q) -> amax[t - t0]; rows map through rowmap
  // exact bf16 dot of LM row `row` with token t's bf16 activations (copy at act + 32768), columns [c0, c0 + n)
  auto lm_exact_part = [&](int row, int t, int c0, int n) -> float {
    const uint16_t* w = p.embed + (size_t)row * HID;
    float z = 0.f;
    for (int c = c0; c < c0 + n; c += 2) {
      const uint32_t ww = __ldg((const unsigned*)(w + c));
      const uint32_t hh = *(const uint32_t*)(sm.act + LMXOFF + afrag_off(t, c));
      z = fmaf(bf_lo(hh), bf_lo(ww), z); z = fmaf(bf_hi(hh), bf_hi(ww), z);
    }
    return z;
  };
  // warp-cooperative exact logit: lane covers 64 contiguous columns, all 8 x 16B loads in flight before the math
  auto lm_exact_warp = [&](int row, int t) -> float {
    const uint4* w = (const uint4*)(p.embed + (size_t)row * HID + lane * 64);
    uint4 v[8];
#pragma unroll
    for (int k = 0; k < 8; k++) v[k] = __ldg(w + k);
    float z = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const uint32_t ww[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const uint32_t hh = *(const uint32_t*)(sm.act + LMXOFF + afrag_off(t, lane * 64 + k * 8 + e * 2));
        z = fmaf(bf_lo(hh), bf_lo(ww[e]), z); z = fmaf(bf_hi(hh), bf_hi(ww[e]), z);
      }
    }
    return warp_sum(z);
  };
  // LMSLOT: max over the nsm per-SM slots base[s * stride + t] for tokens t < ntok (warp t); spins on empty (0) slots -> sm.gk[t]
  auto gather_max = [&](const unsigned long long* base, int stride, int ntok) {
    if (warp < ntok) {
      unsigned long long v[5];
#pragma unroll
      for (int k = 0; k < 5; k++) { const int s = lane + 32 * k; v[k] = s < (int)nsm ? ld_rlx64(base + (size_t)s * stride + warp) : 1ull; }
      unsigned long long m = 1ull;
#pragma unroll
      for (int k = 0; k < 5; k++) {
        const int s = lane + 32 * k;
        while (v[k] == 0ull) v[k] = ld_rlx64(base + (size_t)s * stride + warp);
        m = v[k] > m ? v[k] : m;
      }
      for (int o = 16; o; o >>= 1) { const unsigned long long m2 = __shfl_xor_sync(0xffffffffu, m, o); m = m2 > m ? m2 : m; }
      if (lane == 0) sm.gk[warp] = m;
    }
    cbar();
  };
#ifdef ADEPTH
  float* esp = nullptr;
#endif
  auto stage_lm = [&](long long cb, int nchunks, int blk0, int Q, int t0, const int* rowmap, unsigned long long* am, unsigned* mlo) {
#if defined(PROF2) && defined(LWTD)
    const bool dst_ = rnd_ts == PROFR && tid == 0 && p.tim && rowmap != nullptr;
    if (dst_) p.tim[blockIdx.x * 256 + 48] = gtime();
#endif
    LTS(199);
#ifdef VLITE
    if (mlo) norm_act(sm, x, p.final_norm, Q, p.eps, tid, nullptr, true); else
#endif
#ifdef DLITE
    if (!mlo) norm_act(sm, x, p.final_norm, Q, p.eps, tid, nullptr, true); else
#endif
#ifdef VF1
    norm_act(sm, x, mlo ? p.final_norm : nullptr, Q, p.eps, tid);
#else
    norm_act(sm, x, p.final_norm, Q, p.eps, tid);
#endif
#if defined(PROF2) && defined(LWTD)
    if (dst_) p.tim[blockIdx.x * 256 + 52] = gtime();
#endif
#ifdef VLITE
    quant_i8(Q, false, mlo != nullptr);
#elif defined(DLITE)
    quant_i8(Q, mlo != nullptr, mlo != nullptr);
#else
    quant_i8(Q, true, mlo != nullptr);
#endif
#if defined(PROF2) && defined(LWTD)
    if (dst_) p.tim[blockIdx.x * 256 + 53] = gtime();
#endif
    const int nblk = nchunks >> 1;
    for (int i = tid; i < nblk * QMAX * 8; i += NT) sm.acc[i] = 0.f;
    cbar();
#if defined(PROF2) && defined(LWTD)
    if (dst_) p.tim[blockIdx.x * 256 + 54] = gtime();
#endif
    if (tid < QMAX) {
      float a = 0.f, b = 0.f, d = 0.f;
      for (int w = 0; w < NCW; w++) { a += sm.hsum[w][tid][0]; b += sm.hsum[w][tid][1]; d += sm.hsum[w][tid][2]; }
#ifdef VLITE
      float rs = 0.f;
      for (int w = 0; w < NCW; w++) rs += sm.misc[w][tid];
      const float rr = rsqrtf(rs * (1.f / HID) + p.eps);
      if (mlo) sm.rr[tid] = rr;
      const float sr = mlo ? rr : 1.f;
      sm.hn[tid] = sqrtf(a) * sr * 1.0001f; sm.dh[tid] = sqrtf(b) * sr * 1.0001f + 1e-12f; sm.hq[tid] = sqrtf(d) * sr * 1.0001f;
#else
      sm.hn[tid] = sqrtf(a) * 1.0001f; sm.dh[tid] = sqrtf(b) * 1.0001f + 1e-12f; sm.hq[tid] = sqrtf(d) * 1.0001f;
#endif
#ifdef ADEPTH
      if (!mlo) { float rs = 0.f; for (int w = 0; w < NCW; w++) rs += sm.misc[w][tid]; sm.rr[tid] = rsqrtf(rs * (1.f / HID) + p.eps); }
#endif
    }
    if (tid == 0) sm.ncand = 0;
#ifdef HOIST
    float hsc[2], hen[2], hwn[2]; int hrw[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const int i = tid + k * NT;
      hsc[k] = 0.f; hen[k] = 0.f; hwn[k] = 0.f; hrw[k] = 0;
      if (i < nblk * 8) {
        const int rowv = (blk0 + (i >> 3)) * 8 + (i & 7);
        const int row = rowmap ? __ldg(rowmap + rowv) : rowv;
#ifdef SUBSC
        hrw[k] = row; hsc[k] = rowmap ? __ldg(p.dds + rowv) : __ldg(p.lmsc + row);
#else
        hrw[k] = row; hsc[k] = __ldg(p.lmsc + row);
#endif
        if (mlo) { hen[k] = __ldg(p.lmen + row); hwn[k] = __ldg(p.lmwn + row); }
      }
    }
#endif
    const unsigned long long st0 = p.stat ? gtime() : 0ull;
#if defined(PROF2) && defined(LWT)
#ifdef LWTD
    const bool lw = rnd_ts == PROFR && lane == 0 && p.tim && rowmap != nullptr;   // draft sub-LM
#else
    const bool lw = rnd_ts == PROFR && lane == 0 && p.tim && rowmap == nullptr;
#endif
    unsigned long long lws = 0, lcs = 0, lt0 = gtime();
#endif
#if defined(PROF2) && defined(LWTD)
    if (dst_) p.tim[blockIdx.x * 256 + 49] = gtime();
#endif
    for (long long c = DFIRST(cb, cb + nchunks); c < cb + nchunks; c = DNEXT(c, cb, cb + nchunks)) {
#if defined(PROF2) && defined(LWT)
      const unsigned long long la = lw ? gtime() : 0ull;
      acquire(c);
      const unsigned long long lb = lw ? gtime() : 0ull; lws += lb - la;
#else
      acquire(c);
#endif
#ifdef W16I
      const int i = (int)(c - cb), b16 = i >> 2;
      float r[4];
      tile_16x512_ii(myslot, sm.act + 32768, sm.hs, (i & 3) * 16, lane, r);
      release_last(c, cb + nchunks);
      const int g = lane >> 2, q = lane & 3;
#pragma unroll
      for (int e = 0; e < 2; e++)
        if (2 * q + e < Q && 2 * q + e >= t0) {
          atomicAdd(&sm.acc[((2 * b16) * QMAX + 2 * q + e) * 8 + g], r[e]);
          atomicAdd(&sm.acc[((2 * b16 + 1) * QMAX + 2 * q + e) * 8 + g], r[2 + e]);
        }
#if defined(PROF2) && defined(LWT)
      if (lw) lcs += gtime() - lb;
#endif
#else
      const int i = (int)(c - cb), blk = i >> 1, tl = i & 1;
      float r0, r1;
      tile_8x1024_ii(myslot, sm.act + 32768, sm.hs, tl * 32, lane, r0, r1);
      release_last(c, cb + nchunks);
      const int tok = lane >> 2, row = (lane & 3) * 2;
      if (tok < Q && tok >= t0) { atomicAdd(&sm.acc[(blk * QMAX + tok) * 8 + row], r0); atomicAdd(&sm.acc[(blk * QMAX + tok) * 8 + row + 1], r1); }
#endif
    }
#if defined(PROF2) && defined(LWT)
    if (lw) { p.tim[blockIdx.x * 256 + warp] = lws; p.tim[blockIdx.x * 256 + 16 + warp] = lcs; p.tim[blockIdx.x * 256 + 32 + warp] = gtime() - lt0; }
#endif
    cbar();
    if (p.stat && tid == 0) p.stat[srow * 4 + (rowmap ? 2 : 1)] += gtime() - st0;
#if defined(PROF2) && defined(LWTD)
    if (dst_) p.tim[blockIdx.x * 256 + 50] = gtime();
#endif
    LTS(196);
    float bv[QMAX]; int bi[QMAX];
#ifdef ADEPTH
    float aes = 0.f;
#endif
#pragma unroll
    for (int t = 0; t < QMAX; t++) { bv[t] = -INFINITY; bi[t] = 0x7fffffff; }
#ifdef HOIST
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const int i = tid + k * NT;
      if (i >= nblk * 8) break;
      const int blk = i >> 3, r = i & 7;
      const int row = hrw[k];
      const float sc = hsc[k], en = hen[k], wn = hwn[k];
#else
    for (int i = tid; i < nblk * 8; i += NT) {
      const int blk = i >> 3, r = i & 7, rowv = (blk0 + blk) * 8 + r;
      const int row = rowmap ? rowmap[rowv] : rowv;
      const float sc = p.lmsc[row], en = mlo ? p.lmen[row] : 0.f;
      const float wn = mlo ? p.lmwn[row] : 0.f;
#endif
#define LMBOUND(t) (sm.dh[t] * wn + sm.hq[t] * en + 2.5e-4f * sm.hn[t] * wn)
#pragma unroll
      for (int t = 0; t < QMAX; t++)
        if (t < Q && t >= t0) {
#ifdef VLITE
          const float v = sm.acc[(blk * QMAX + t) * 8 + r] * sc * (mlo ? sm.rr[t] : 1.f);
#else
          const float v = sm.acc[(blk * QMAX + t) * 8 + r] * sc;
#endif
#ifdef ADEPTH
          if (!mlo && t == Q - 1) aes += __expf(sm.rr[t] * v);
#endif
          if (mlo) { sm.acc[(blk * QMAX + t) * 8 + r] = v; bv[t] = fmaxf(bv[t], v - LMBOUND(t)); }   // lower bound
          else if (v > bv[t] || (v == bv[t] && row < bi[t])) { bv[t] = v; bi[t] = row; }
        }
    }
    if (!mlo) {   // draft: approximate argmax
#pragma unroll
      for (int t = 0; t < QMAX; t++) {
        unsigned long long k = key_of(bv[t], bi[t]);
        for (int o = 16; o; o >>= 1) { const unsigned long long k2 = __shfl_xor_sync(0xffffffffu, k, o); k = k2 > k ? k2 : k; }
        if (lane == 0) sm.bkey[warp][t] = k;
      }
#if defined(ADEPTH) && !defined(ADNOADD)
      { const float w_ = warp_sum(aes); if (lane == 0 && esp) atomicAdd(esp, w_); }
#endif
      cbar();
      if (tid < Q && tid >= t0) {
        unsigned long long k = 0;
        WUNR for (int w = 0; w < NCW; w++) k = sm.bkey[w][tid] > k ? sm.bkey[w][tid] : k;
#ifdef LMSLOT
        st_rlx64(am + (tid - t0), k > 1ull ? k : 1ull);   // am = my slot
#else
        atomicMax(am + (tid - t0), k);
#endif
      }
#if defined(PROF2) && defined(LWTD)
      if (dst_) p.tim[blockIdx.x * 256 + 51] = gtime();
#endif
      return;
    }
    // verify phase 1: global max M_t of the lower bounds
#pragma unroll
    for (int t = 0; t < QMAX; t++) {
      float m = bv[t];
      for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      if (lane == 0) sm.misc[warp][t] = m;
    }
    cbar();
#ifdef LMSLOT
    if (tid < QMAX) sm.ck[tid] = 1ull;
    if (tid < Q) {
      float m = -INFINITY;
      for (int w = 0; w < NCW; w++) m = fmaxf(m, sm.misc[w][tid]);
      st_rlx64(am + (size_t)blockIdx.x * QMAX + tid, (1ull << 32) | ford(m));   // am = phase-1 slot base
    }
    LTS(198);
    gather_max(am, QMAX, Q);
    LTS(197);
    float M[QMAX];
#pragma unroll
    for (int t = 0; t < QMAX; t++) M[t] = t < Q ? fdec((unsigned)(sm.gk[t] & 0xffffffffull)) : INFINITY;
#else
    if (tid < Q) {
      float m = -INFINITY;
      for (int w = 0; w < NCW; w++) m = fmaxf(m, sm.misc[w][tid]);
      atomicMax(mlo + tid, ford(m));
    }
    LTS(198);
    hop_signal(); hop_wait();
    LTS(197);
    // phase 2: candidates = my rows whose upper bound reaches M_t; exact bf16 logits for them -> amax
    float M[QMAX];
#ifdef MSH
    // one L2 read of the 4 maxima per SM (not 64 hot-line requests), shared through smem
    if (tid < QMAX) sm.misc[0][tid] = tid < Q ? fdec(__ldcg(mlo + tid)) : INFINITY;
    cbar();
#pragma unroll
    for (int t = 0; t < QMAX; t++) M[t] = sm.misc[0][t];
#else
#pragma unroll
    for (int t = 0; t < QMAX; t++) M[t] = t < Q ? fdec(__ldcg(mlo + t)) : INFINITY;
#endif
#endif
#if defined(PROF2) && defined(NCP)
    if (rnd_ts == PROFR && tid == 0 && p.tim) { float mm = M[0] + M[1] + M[2] + M[3]; p.tim[blockIdx.x * 256 + 6] = gtime() + (mm == 12345.f); }
#endif
#ifdef HOIST
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const int i = tid + k * NT;
      if (i >= nblk * 8) break;
      const int blk = i >> 3, r = i & 7, row = hrw[k];
      const float en = hen[k], wn = hwn[k];
#else
    for (int i = tid; i < nblk * 8; i += NT) {
      const int blk = i >> 3, r = i & 7, row = (blk0 + blk) * 8 + r;
      const float en = p.lmen[row];
      const float wn = p.lmwn[row];
#endif
#pragma unroll
      for (int t = 0; t < QMAX; t++)
        if (t < Q && sm.acc[(blk * QMAX + t) * 8 + r] + LMBOUND(t) >= M[t]) {
          const int k = atomicAdd(&sm.ncand, 1);
          if (k < LCAP) sm.cand[k] = (t << 24) | row;
          else LMAX_T(t, key_of(lm_exact_part(row, t, 0, HID) * sm.rr[t], row));   // overflow: serial exact
        }
    }
    cbar();
#if defined(PROF2) && defined(NCP)
    if (rnd_ts == PROFR && tid == 0 && p.tim) { p.tim[blockIdx.x * 256 + 5] = (long long)sm.ncand * 1000; p.tim[blockIdx.x * 256 + 7] = gtime(); }
#endif
    const int nc = min(sm.ncand, LCAP);
    for (int k = warp; k < nc; k += NCW) {
      const int t = sm.cand[k] >> 24, row = sm.cand[k] & 0xffffff;
      const float z = lm_exact_warp(row, t) * sm.rr[t];
      if (lane == 0) LMAX_T(t, key_of(z, row));
    }
#ifdef LMSLOT
    cbar();
    if (tid < Q) st_rlx64(am + (size_t)(nsm + blockIdx.x) * QMAX + tid, sm.ck[tid]);
#endif
  };
  // CNTD: wait until all nsm contributions of my 4 columns have landed (count field), then add the decoded sums
  auto add_delta64 = [&](const float* df, int Q) {
    const unsigned long long* d = p.dC64 + (df - p.dC) + 4 * tid;
    const unsigned long long N = nsm;
    unsigned long long a0, a1, a2, a3, b0, b1, b2, b3;   // token t (a) and t+1 (b, prefetched)
    ld64x2(d, a0, a1); ld64x2(d + 2, a2, a3);
#pragma unroll
    for (int t = 0; t < QMAX; t++)
      if (t < Q) {
        if (t + 1 < Q) { ld64x2(d + (t + 1) * HID, b0, b1); ld64x2(d + (t + 1) * HID + 2, b2, b3); }
        while ((((a0 + (1ull << 51)) >> 52) != N) || (((a1 + (1ull << 51)) >> 52) != N) ||
               (((a2 + (1ull << 51)) >> 52) != N) || (((a3 + (1ull << 51)) >> 52) != N)) {
          ld64x2(d + t * HID, a0, a1); ld64x2(d + t * HID + 2, a2, a3);
        }
        x[t][0] += (float)(long long)(a0 - (N << 52)) * (1.f / 1073741824.f);
        x[t][1] += (float)(long long)(a1 - (N << 52)) * (1.f / 1073741824.f);
        x[t][2] += (float)(long long)(a2 - (N << 52)) * (1.f / 1073741824.f);
        x[t][3] += (float)(long long)(a3 - (N << 52)) * (1.f / 1073741824.f);
        a0 = b0; a1 = b1; a2 = b2; a3 = b3;
      }
  };
  auto add_delta = [&](const float* d, int Q) {
#pragma unroll
    for (int t = 0; t < QMAX; t++)
      if (t < Q) {
        const float4 v = __ldcg((const float4*)(d + t * HID) + tid);
        x[t][0] += v.x; x[t][1] += v.y; x[t][2] += v.z; x[t][3] += v.w;
      }
  };

  auto fc_feature = [&](long long cb, int Qr) {
    norm_act(sm, x, nullptr, Qr, p.eps, tid);   // bf16(f)
    for (int i = tid; i < nfb * QMAX * 8; i += NT) sm.acc[i] = 0.f;
    cbar();
    for (long long c = first(cb); c < cb + nFF; c += 16) {
      acquire(c);
      const int i = (int)(c - cb), blk = i >> 2, tl = i & 3;
      float r0, r1;
      tile_8x512(myslot, sm.act, tl * 32, lane, r0, r1);
      release(c);
      const int tok = lane >> 2, row = (lane & 3) * 2;
      if (tok < Qr) { atomicAdd(&sm.acc[(blk * QMAX + tok) * 8 + row], r0); atomicAdd(&sm.acc[(blk * QMAX + tok) * 8 + row + 1], r1); }
    }
    cbar();
    for (int i = tid; i < nfb * QMAX * 8; i += NT) {
      const int blk = i / (QMAX * 8), tok = (i / 8) % QMAX, r = i & 7;
      if (tok < Qr) p.hF[tok * HID + (fb0 + blk) * 8 + r] = sm.acc[i];
    }
  };

  // ---------------- round loop ----------------
  if (tid < QMAX) sm.toks[tid] = tid == 0 ? p.tok0 : 0;
  cbar();
  int Q = 1, pos = p.pos0, nout = 0, round = 0;
  const size_t LSZ = (size_t)QMAX * HID;
  const int NBUF = NLAYER + KMAX;
  while (true) {
    const int par = round & 1;
    rnd_ts = round;
    const long long rb = (long long)round * CR;
    float* dB = p.dB + (size_t)par * NBUF * LSZ;
    float* dC = p.dC + (size_t)par * NBUF * LSZ;
    unsigned long long* am = p.amax + par * (QMAX + KMAX);
#ifdef LMSLOT
    unsigned long long* lk = p.lks + (size_t)par * nsm * (2 * QMAX + KMAX);
#endif
    // ======== UNI: verify layers, LM/accept and draft passes as ONE step loop -> every stage is inlined once (icache)
#pragma unroll
    for (int t = 0; t < QMAX; t++) {
      if (t < Q) {
        const uint2 e = *(const uint2*)(p.embed + (size_t)sm.toks[t] * HID + 4 * tid);
        x[t][0] = bf_lo(e.x); x[t][1] = bf_hi(e.x); x[t][2] = bf_lo(e.y); x[t][3] = bf_hi(e.y);
      } else { x[t][0] = x[t][1] = x[t][2] = x[t][3] = 0.f; }
    }
    int n = 0, Qd = 1, dpos = pos, hrow = 0;
    int keff = K;
    long long cbd = rb + CTV;
    bool done = false;
#pragma unroll 1
    for (int s = 0; ; s++) {
      const bool dr = s >= NLAYER;
      const int j = s - NLAYER;
#ifdef ADEPTH
      esp = dr ? p.esum + par * KMAX + j : nullptr;
#endif
      if (dr && j >= K) break;
      const int l = dr ? NLAYER : s;
      const int Qx = dr ? Qd : Q, px = dr ? dpos : pos;
      const long long cbx = dr ? cbd : rb + (long long)s * CL;
      float* dBx = dB + (size_t)s * LSZ;
      float* dCx = dC + (size_t)s * LSZ;
      const bool TT = dr ? (round == 4 && j == 1) : (round == 3 && s == 5);
      pctx = dr ? 200 + j * 12 : s * 12;
      TS(TT, dr ? 20 : 0);
      if (dr) {  // draft layer input h = W_f f (hF, from the previous LM stage) + E'[token] + b
        const float4 bb = *((const float4*)p.fc_bias + tid);
#pragma unroll
        for (int t = 0; t < QMAX; t++) {
          if (t < Qd) {
            const int srow = (j == 0) ? t : hrow;
            const int tk = (j == 0) ? sm.av[t] : sm.dt[j];
#ifdef LMSLOT
            const uint4 vu = spin4((const uint32_t*)(p.hFs + ((size_t)(par * KMAX + j) * QMAX + srow) * HID) + 4 * tid);
            const float4 v = make_float4(__uint_as_float(vu.x), __uint_as_float(vu.y), __uint_as_float(vu.z), __uint_as_float(vu.w));
#else
            const float4 v = __ldcg((const float4*)(p.hF + srow * HID) + tid);
#endif
            const uint2 ev = *(const uint2*)(p.eproj + (size_t)tk * HID + 4 * tid);
            x[t][0] = v.x + bf_lo(ev.x) + bb.x; x[t][1] = v.y + bf_hi(ev.x) + bb.y;
            x[t][2] = v.z + bf_lo(ev.y) + bb.z; x[t][3] = v.w + bf_hi(ev.y) + bb.w;
          } else { x[t][0] = x[t][1] = x[t][2] = x[t][3] = 0.f; }
        }
        TS(TT, 22);
      }
      preload_k(Qx, px, l);
#ifdef GPRE
      const uint2 gA = __ldg((const uint2*)(p.attn_norm + l * HID) + tid);   // norm gain: load before the wait, off the critical path
#define GPA &gA
#else
#define GPA nullptr
#endif
#if defined(CNTD) && defined(CNTDH)
      if (!dr && s > 0) { hop_wait(); add_delta64(dC + (size_t)(s - 1) * LSZ, Q); }
#elif defined(CNTD)
      if (!dr && s > 0) add_delta64(dC + (size_t)(s - 1) * LSZ, Q);
#else
      if (!dr && s > 0) { hop_wait(); add_delta(dC + (size_t)(s - 1) * LSZ, Q); }
#endif
      if (s == 3 || s == 9) {   // residual after layers 2 / 8 (EAGLE-3 low / mid features), this thread's columns
        float* sn = p.snap + ((size_t)(blockIdx.x * 2 + (s == 9)) * QMAX) * HID;
#pragma unroll
        for (int t = 0; t < QMAX; t++) *((float4*)(sn + t * HID) + tid) = make_float4(x[t][0], x[t][1], x[t][2], x[t][3]);
      }
      if (!dr) TS(TT, 1);
#ifdef VF1
      stage_qkv(cbx, dr ? nullptr : p.attn_norm + l * HID, Qx, px, l);
#else
      stage_qkv(cbx, p.attn_norm + l * HID, Qx, px, l, GPA);
#endif
      TS(TT, dr ? 23 : 2);
#ifdef DFLAG
      flush();
#else
      hop_signal();
#endif
      if (!dr) TS(TT, 3);
      stage_attn(cbx + nA, Qx, px, l, dBx);
#ifndef DFLAG
      if (s == 0) {
        // (after the A->B wait inside stage_attn) every SM is past round-1 entirely: zero my slice of the other parity's buffers
        const size_t nn = (size_t)NBUF * LSZ, per = (nn + nsm - 1) / nsm, a = blockIdx.x * per, b = min(nn, a + per);
        float* zB = p.dB + (size_t)(par ^ 1) * NBUF * LSZ;
        float* zC = p.dC + (size_t)(par ^ 1) * NBUF * LSZ;
        for (size_t i = a + tid; i < b; i += NT) { zB[i] = 0.f; zC[i] = 0.f; }
#ifdef CNTD
        { unsigned long long* z64 = p.dC64 + (size_t)(par ^ 1) * NBUF * LSZ; for (size_t i = a + tid; i < b; i += NT) z64[i] = 0ull; }
#endif
#ifdef LMSLOT
        {
          const size_t nl = (size_t)nsm * (2 * QMAX + KMAX), pl = (nl + nsm - 1) / nsm, la = blockIdx.x * pl, lb = min(nl, la + pl);
          unsigned long long* zl = p.lks + (size_t)(par ^ 1) * nl;
          for (size_t i = la + tid; i < lb; i += NT) zl[i] = 0ull;
          const size_t nh = (size_t)KMAX * QMAX * HID, ph = (nh + nsm - 1) / nsm, ha = blockIdx.x * ph, hb = min(nh, ha + ph);
          uint32_t* zh = (uint32_t*)(p.hFs + (size_t)(par ^ 1) * nh);
          for (size_t i = ha + tid; i < hb; i += NT) zh[i] = QSENT;
        }
#endif
        if (blockIdx.x == 0 && tid < QMAX + KMAX) p.amax[(par ^ 1) * (QMAX + KMAX) + tid] = 0ull;
#if defined(ADEPTH) && !defined(ADNOZERO)
        if (blockIdx.x == 0 && tid < KMAX) p.esum[(par ^ 1) * KMAX + tid] = 0.f;
#endif
        if (blockIdx.x == 0 && tid < QMAX) p.mlo[(par ^ 1) * QMAX + tid] = 0u;
      }
#endif
      TS(TT, dr ? 24 : 4);
#ifdef GPRE
      const uint2 gC = __ldg((const uint2*)(p.mlp_norm + l * HID) + tid);
#define GPC &gC
#else
#define GPC nullptr
#endif
      hop_signal(); hop_wait();
      TS(TT, dr ? 25 : 5);
#ifdef DFLAG
      if (s == 0) {
        // (after the B->C wait) every SM is past round-1 entirely: zero my slice of the other parity's buffers
        const size_t nn = (size_t)NBUF * LSZ, per = (nn + nsm - 1) / nsm, a = blockIdx.x * per, b = min(nn, a + per);
        float* zB = p.dB + (size_t)(par ^ 1) * NBUF * LSZ;
        float* zC = p.dC + (size_t)(par ^ 1) * NBUF * LSZ;
        for (size_t i = a + tid; i < b; i += NT) { zB[i] = 0.f; zC[i] = 0.f; }
#ifdef CNTD
        { unsigned long long* z64 = p.dC64 + (size_t)(par ^ 1) * NBUF * LSZ; for (size_t i = a + tid; i < b; i += NT) z64[i] = 0ull; }
#endif
#ifdef LMSLOT
        {
          const size_t nl = (size_t)nsm * (2 * QMAX + KMAX), pl = (nl + nsm - 1) / nsm, la = blockIdx.x * pl, lb = min(nl, la + pl);
          unsigned long long* zl = p.lks + (size_t)(par ^ 1) * nl;
          for (size_t i = la + tid; i < lb; i += NT) zl[i] = 0ull;
          const size_t nh = (size_t)KMAX * QMAX * HID, ph = (nh + nsm - 1) / nsm, ha = blockIdx.x * ph, hb = min(nh, ha + ph);
          uint32_t* zh = (uint32_t*)(p.hFs + (size_t)(par ^ 1) * nh);
          for (size_t i = ha + tid; i < hb; i += NT) zh[i] = QSENT;
        }
#endif
        if (blockIdx.x == 0 && tid < QMAX + KMAX) p.amax[(par ^ 1) * (QMAX + KMAX) + tid] = 0ull;
#if defined(ADEPTH) && !defined(ADNOZERO)
        if (blockIdx.x == 0 && tid < KMAX) p.esum[(par ^ 1) * KMAX + tid] = 0.f;
#endif
        if (blockIdx.x == 0 && tid < QMAX) p.mlo[(par ^ 1) * QMAX + tid] = 0u;
      }
      // every consumer has read this layer's staging entries (B->C barrier): put my entries back to "not written"
      for (int i = tid; i < nab * QMAX * 4; i += NT) {
        const int blk = i / (QMAX * 4), tok = (i / 4) % QMAX, pr = i & 3;
        const int R = (ab0 + blk) * 8 + pr * 2;
        if (R < 2048) st_rlx2(p.qkb + tok * 2048 + R, QSENT, QSENT);
        else st_rlx(p.qkb + QMAX * 2048 + tok * 512 + ((R - 2048) >> 1), QSENT);
      }
#endif
      add_delta(dBx, Qx);
#ifdef VI8
      i8off = dr ? NLAYER * 8192 : l * 8192;
      stage_mlp(cbx + nA + nB, p.mlp_norm + l * HID, Qx, dCx, true, GPC);
#else
      stage_mlp(cbx + nA + nB, p.mlp_norm + l * HID, Qx, dCx, dr, GPC);
#endif
      TS(TT, dr ? 26 : 6);
#if defined(CNTD) && !defined(CNTDH)
      flush();
#else
      hop_signal();
#endif
      if (!dr && s < NLAYER - 1) continue;
      // ---- LM step: verify (full vocab, fused 3-source fc feature) after the last layer; draft (sub-vocab, 1 source) after each pass
      if (!dr) { pctx = 192; TS(round == 3, 7); }
#ifdef CNTD
#ifdef CNTDH
      hop_wait();
#endif
      TS(dr ? TT : round == 3, dr ? 27 : 8);
      add_delta64(dCx, Qx);
#else
      auto fc_src = [&](int k, long long cbF) {

          float v[QMAX][4];
          const bool fx = dr || k == NFS - 1;
#pragma unroll
          for (int t = 0; t < QMAX; t++) {
            if (!fx) {
              const float4 u = *((const float4*)(p.snap + ((size_t)(blockIdx.x * 2 + k) * QMAX + t) * HID) + tid);
              v[t][0] = u.x; v[t][1] = u.y; v[t][2] = u.z; v[t][3] = u.w;
            } else { v[t][0] = x[t][0]; v[t][1] = x[t][1]; v[t][2] = x[t][2]; v[t][3] = x[t][3]; }
          }
#ifdef VF1
          norm_act(sm, v, dr ? nullptr : p.final_norm, Qx, p.eps, tid);   // vLLM EAGLE: post-final-norm feature
#else
          norm_act(sm, v, nullptr, Qx, p.eps, tid);
#endif
          const long long c0 = cbF + (long long)k * nFF;
          for (long long c = DFIRST(c0, c0 + nFF); c < c0 + nFF; c = DNEXT(c, c0, c0 + nFF)) {
            acquire(c);
            const int i = (int)(c - c0);
            float r0, r1;
            const int blk = i >> 2, tl = i & 3;
            tile_8x512(myslot, sm.act, tl * 32, lane, r0, r1);
#ifdef VF1
            if (!dr) { const float rn = sm.rr[min(lane >> 2, QMAX - 1)]; r0 *= rn; r1 *= rn; }
#endif
            release(c);
            const int tok = lane >> 2, row = (lane & 3) * 2;
            if (tok < Qx) { atomicAdd(&sm.acc[(blk * QMAX + tok) * 8 + row], r0); atomicAdd(&sm.acc[(blk * QMAX + tok) * 8 + row + 1], r1); }
          }
          cbar();
      };
#ifdef FCE
      // snapshot sources (layers 2 / 8) of the fused fc feature do not depend on the last layer: overlap the final hop
      if (!dr) {
        for (int i = tid; i < nfb * QMAX * 8; i += NT) sm.acc[i] = 0.f;
#pragma unroll 1
        for (int k = 0; k < NFS - 1; k++) fc_src(k, rb + (long long)NLAYER * CL);
      }
#endif
      hop_wait();
      TS(dr ? TT : round == 3, dr ? 27 : 8);
      add_delta(dCx, Qx);
#endif   // verify: x = final hidden (EAGLE features); draft: x = f^ rows
#ifdef SKIPFC
      if (dr && j == K - 1) skip(cbx + CLD, cbx + CLD + nFF);   // last draft pass: no next pass needs its fc feature
      else
#endif
      {
        const int nsrc = dr ? 1 : NFS;
        const long long cbF = dr ? cbx + CLD : rb + (long long)NLAYER * CL;
#ifdef FCE
        if (dr) for (int i = tid; i < nfb * QMAX * 8; i += NT) sm.acc[i] = 0.f;
        const int k0 = dr ? 0 : NFS - 1;
#else
        for (int i = tid; i < nfb * QMAX * 8; i += NT) sm.acc[i] = 0.f;
        const int k0 = 0;
#endif
#pragma unroll 1
        for (int k = k0; k < nsrc; k++) fc_src(k, cbF);
        for (int i = tid; i < nfb * QMAX * 8; i += NT) {
          const int blk = i / (QMAX * 8), tok = (i / 8) % QMAX, r = i & 7;
#ifdef LMSLOT
          if (tok < Qx) st_rlx((uint32_t*)(p.hFs + ((size_t)(par * KMAX + (dr ? j + 1 : 0)) * QMAX + tok) * HID + (fb0 + blk) * 8 + r), __float_as_uint(sm.acc[i]));
#else
          if (tok < Qx) p.hF[tok * HID + (fb0 + blk) * 8 + r] = sm.acc[i];
#endif
        }
      }
      if (dr) hrow = Qd - 1;
      stage_lm(dr ? cbx + CLD + nFF : rb + (long long)NLAYER * CL + NFS * nFF, dr ? nS : nL, dr ? sb0 : vb0, Qx, dr ? Qx - 1 : 0,
#ifdef LMSLOT
               dr ? p.subids : nullptr, dr ? lk + (size_t)2 * nsm * QMAX + (size_t)j * nsm + blockIdx.x : lk, dr ? nullptr : p.mlo + par * QMAX);
      TS(dr ? TT : round == 3, dr ? 28 : 9);
      flush();
      if (dr) gather_max(lk + (size_t)2 * nsm * QMAX + (size_t)j * nsm, 1, 1);
      else gather_max(lk + (size_t)nsm * QMAX, QMAX, Q);
#else
               dr ? p.subids : nullptr, dr ? am + QMAX + j : am, dr ? nullptr : p.mlo + par * QMAX);
      TS(dr ? TT : round == 3, dr ? 28 : 9);
      hop_signal(); hop_wait();
#endif
      TS(dr ? TT : round == 3, dr ? 29 : 10);
      if (!dr) {
        // ======== accept (identical on every SM)
#ifdef LMSLOT
        if (tid < QMAX) sm.av[tid] = tid < Q ? idx_of(sm.gk[tid]) : 0;
#else
        if (tid < QMAX) sm.av[tid] = tid < Q ? idx_of(__ldcg(am + tid)) : 0;
#endif
        cbar();
        n = 0;
        while (n < Q - 1 && sm.toks[n + 1] == sm.av[n]) n++;
        if (blockIdx.x == 0 && tid == 0) {
          for (int t = 0; t <= n; t++) if (nout + t < p.ntok) p.out[nout + t] = sm.av[t];
          if (round + 2 < p.max_rounds) p.stats[2 + round] = n;
#ifdef DBGL
          if (p.dbgl && round < p.max_rounds) p.dbgl[round * 4] = (float)n;
#endif
        }
        nout += n + 1;
        round++;
        if (nout >= p.ntok || round >= p.max_rounds) { done = true; break; }
        Qd = n + 1; dpos = pos; hrow = 0; cbd = rb + CTV;
      } else {
#ifdef LMSLOT
        if (tid == 0) sm.dt[j + 1] = idx_of(sm.gk[0]);
#else
        if (tid == 0) sm.dt[j + 1] = idx_of(__ldcg(am + QMAX + j));
#endif
#ifdef DBGL
        if (blockIdx.x == 0 && tid == 0 && p.dbgl && round < p.max_rounds) p.dbgl[round * 4 + 1 + j] = fdec((unsigned)(__ldcg(am + QMAX + j) >> 32));
#endif
        cbar();
#if defined(ADEPTH) && !defined(ADNODEC)
        if (j < K - 1) {
          if (tid == 0) {
            const unsigned long long kk = __ldcg(am + QMAX + j);
            const float vmax = fdec((unsigned)(kk >> 32));
            const float es = __ldcg(p.esum + par * KMAX + j);
            const float pr = __expf(sm.rr[Qd - 1] * vmax) / es;
            sm.adec = (es > 0.f && pr < (j == 0 ? p.ath1 : p.ath2)) ? 1 : 0;
          }
          cbar();
          if (sm.adec) {
            keff = j + 1;
            skip(cbd + CTD, rb + CR);   // rest of this round: consume chunks, no compute, no hops
            break;
          }
        }
#endif
        // next pass: single row (f^ of last row, token dt[j+1]) at the next position
        if (Qd > 1) {
#pragma unroll
          for (int c4 = 0; c4 < 4; c4++) {
            float v = x[0][c4];
#pragma unroll
            for (int t = 1; t < QMAX; t++) if (t == Qd - 1) v = x[t][c4];
            x[0][c4] = v;
          }
        }
        dpos = dpos + Qd;
        Qd = 1;
        cbd += CTD;
      }
    }
    if (done) break;
    // next round input: [a_n, d_1..d_K] at pos + n + 1
    pos += n + 1;
    Q = keff + 1;
    cbar();
    if (tid < QMAX) sm.toks[tid] = tid == 0 ? sm.av[n] : (tid <= keff ? sm.dt[tid] : 0);
    cbar();
  }
  if (blockIdx.x == 0 && tid == 0) { p.stats[0] = round; p.stats[1] = nout; }
  // drain: one chunk per warp is always in flight
  acquire(nextc);
}

extern "C" int mks2_smem_bytes() { return NCW * TILE + (int)sizeof(Smem); }
extern "C" int mks2_sizeof_params() { return (int)sizeof(Params); }
extern "C" int mks2_launch(const Params* p, void* stream) {
  const int smem = mks2_smem_bytes();
  cudaFuncSetAttribute(mks2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  mks2_kernel<<<p->nsm, NT, smem, (cudaStream_t)stream>>>(*p);
  return (int)cudaGetLastError();
}
extern "C" int mks2_qmax() { return QMAX; }
extern "C" int mks2_maxlmb() { return MAXLMB; }
#ifdef W16I
extern "C" int mks2_w16i() { return 1; }
#else
extern "C" int mks2_w16i() { return 0; }
#endif
#if defined(W16D) && defined(W16NO)
extern "C" int mks2_w16d() { return 2; }   // down only
#elif defined(W16D) && defined(W16ND)
extern "C" int mks2_w16d() { return 3; }   // O only
#elif defined(W16D)
extern "C" int mks2_w16d() { return 1; }
#else
extern "C" int mks2_w16d() { return 0; }
#endif
#ifdef W16Q
extern "C" int mks2_w16q() { return 1; }
#else
extern "C" int mks2_w16q() { return 0; }
#endif
#ifdef W16
extern "C" int mks2_w16() { return 1; }
#else
extern "C" int mks2_w16() { return 0; }
#endif

__global__ void mks2_die_probe_kernel(unsigned* pool, int npages, int active, float* lat, int* smid) {
  if (blockIdx.x != active || threadIdx.x) return;
  unsigned sid; asm volatile("mov.u32 %0, %%smid;" : "=r"(sid)); smid[active] = (int)sid;
  for (int j = 0; j < npages; j++) {
    unsigned* q = pool + (size_t)j * 1024;
    unsigned v = atomicAdd(q, 1u);
    long long t0 = clock64();
    for (int i = 0; i < 8; i++) v = atomicAdd(q, v & 1u);
    long long t1 = clock64();
    lat[active * npages + j] = (float)(t1 - t0) / 8.f + (v == 0x7fffffffu);
  }
}
// every block (1 thread) times atomics on a list of addresses (2 passes, second recorded)
__global__ void mks2_addr_probe_kernel(unsigned long long* addrs, int n, float* lat, int* smid) {
  if (threadIdx.x) return;
  unsigned sid; asm volatile("mov.u32 %0, %%smid;" : "=r"(sid)); smid[blockIdx.x] = (int)sid;
  const int j0 = (int)((blockIdx.x * 97u) % (unsigned)n);   // rotated start: blocks do not hammer the same line together
  for (int pass = 0; pass < 2; pass++)
    for (int jj = 0; jj < n; jj++) {
      const int j = (j0 + jj) % n;
      unsigned* q = (unsigned*)addrs[j];
      unsigned v = atomicAdd(q, 1u);
      long long t0 = clock64();
      for (int i = 0; i < 8; i++) v = atomicAdd(q, v & 1u);
      long long t1 = clock64();
      if (pass) lat[blockIdx.x * n + j] = (float)(t1 - t0) / 8.f + (v == 0x7fffffffu);
    }
}
extern "C" int mks2_addr_probe(unsigned long long* addrs, int n, int nblk, float* lat, int* smid, void* stream) {
  mks2_addr_probe_kernel<<<nblk, 32, 0, (cudaStream_t)stream>>>(addrs, n, lat, smid);
  return (int)cudaGetLastError();
}
extern "C" int mks2_die_probe(unsigned* pool, int npages, int nsm, float* lat, int* smid, void* stream) {
  for (int a = 0; a < nsm; a++) mks2_die_probe_kernel<<<nsm, 32, 0, (cudaStream_t)stream>>>(pool, npages, a, lat, smid);
  return (int)cudaGetLastError();
}
extern "C" int mks2_die2() {
  return 1;
}

#ifdef CGU
extern "C" int mks2_cgu() { return 1; }
#else
extern "C" int mks2_cgu() { return 0; }
#endif

#ifdef VI8
extern "C" int mks2_vi8() { return 1; }
#else
extern "C" int mks2_vi8() { return 0; }
#endif

#ifdef VD8
extern "C" int mks2_vd8() { return 1; }
#else
extern "C" int mks2_vd8() { return 0; }
#endif

#ifdef VQ8
extern "C" int mks2_vq8() { return 1; }
#else
extern "C" int mks2_vq8() { return 0; }
#endif

#ifdef W16H
extern "C" int mks2_w16h() { return 1; }
#else
extern "C" int mks2_w16h() { return 0; }
#endif

#ifdef SUBSC
extern "C" int mks2_subsc() { return 1; }
#else
extern "C" int mks2_subsc() { return 0; }
#endif

#ifdef KVLOC
extern "C" int mks2_kvloc() { return 1; }
#else
extern "C" int mks2_kvloc() { return 0; }
#endif

#ifdef ADEPTH
extern "C" int mks2_adepth() { return 1; }
#else
extern "C" int mks2_adepth() { return 0; }
#endif
