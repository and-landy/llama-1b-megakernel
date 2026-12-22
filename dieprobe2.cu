// Verify die-home hash: home(page) == parity(page bits 0..8 within 2MB region) ^ off[region]
#include <cstdio>
#include <vector>
#include <cstdint>
__global__ void lat_kernel(unsigned* pool, const int* pages, int n, int active, float* lat, int* smid) {
  if (blockIdx.x != active || threadIdx.x) return;
  unsigned sid; asm volatile("mov.u32 %0, %%smid;" : "=r"(sid)); smid[active] = sid;
  for (int pass = 0; pass < 2; pass++)
    for (int j = 0; j < n; j++) {
      unsigned* q = pool + (size_t)pages[j] * 1024;
      unsigned v = atomicAdd(q, 1u);
      long long t0 = clock64();
      for (int i = 0; i < 8; i++) v = atomicAdd(q, v & 1u);
      long long t1 = clock64();
      if (pass) lat[active * n + j] = (float)(t1 - t0) / 8.f + (v == 0x7fffffffu);
    }
}
int main() {
  const int nsm = 148; const size_t NP = 16384;   // 64 MB
  unsigned* pool; cudaMalloc(&pool, NP * 4096); cudaMemset(pool, 0, NP * 4096);
  printf("pool %% 2MB = %llu\n", (unsigned long long)((uintptr_t)pool % (2u << 20)));
  // step 1: classify SMs with 64 pages
  int n1 = 64; int *pg; float* lat; int* smid;
  cudaMallocManaged(&pg, NP * 4); cudaMallocManaged(&lat, (size_t)nsm * NP * 4); cudaMallocManaged(&smid, nsm * 4);
  for (int j = 0; j < n1; j++) pg[j] = j;
  for (int a = 0; a < nsm; a++) lat_kernel<<<nsm, 32>>>(pool, pg, n1, a, lat, smid);
  cudaDeviceSynchronize();
  std::vector<int> die(nsm);
  float mn = 1e30f, mx = 0; for (int a = 0; a < nsm; a++) { mn = fminf(mn, lat[a * n1]); mx = fmaxf(mx, lat[a * n1]); }
  int nd0 = 0; std::vector<int> d0s, d1s;
  for (int a = 0; a < nsm; a++) { die[a] = lat[a * n1] > (mn + mx) / 2; nd0 += !die[a]; (die[a] ? d1s : d0s).push_back(a); }
  printf("page0 lat min %.0f max %.0f; SMs near page0: %d, far: %d\n", mn, mx, nd0, nsm - nd0);
  // robustness: per SM, agreement of its fast-page set with its group's majority over 64 pages
  // step 2: home of every page via 3 SMs per die (mean latency)
  for (size_t j = 0; j < NP; j++) pg[j] = (int)j;
  int sel[6] = {d0s[0], d0s[d0s.size() / 2], d0s.back(), d1s[0], d1s[d1s.size() / 2], d1s.back()};
  for (int k = 0; k < 6; k++) lat_kernel<<<nsm, 32>>>(pool, pg, (int)NP, sel[k], lat, smid);
  cudaDeviceSynchronize();
  std::vector<int> home(NP);
  for (size_t j = 0; j < NP; j++) {
    float l0 = 0, l1 = 0; for (int k = 0; k < 3; k++) { l0 += lat[(size_t)sel[k] * NP + j]; l1 += lat[(size_t)sel[3 + k] * NP + j]; }
    home[j] = l0 < l1 ? 0 : 1;
  }
  printf("first 64 pages: "); for (int j = 0; j < 64; j++) printf("%d", home[j]); printf("\n");
  // step 3: fit home[p] = home[0] ^ parity(p & mask) (linear GF(2) hash of page-index bits), per 2MB-region offsets
  unsigned mask = 0;
  for (int b = 0; b < 14; b++) if (home[1u << b] ^ home[0]) mask |= 1u << b;
  int bad = 0; for (size_t p = 0; p < NP; p++) bad += home[p] != (home[0] ^ (__builtin_popcount((unsigned)p & mask) & 1));
  printf("global linear fit: mask 0x%x, inconsistent %d / %zu\n", mask, bad, NP);
  // fit only low 9 bits, per-region offset
  unsigned m9 = mask & 0x1ff; int nreg = NP / 512, bad2 = 0;
  for (int r = 0; r < nreg; r++) {
    int off = home[r * 512] ^ (__builtin_popcount(0u) & 1);
    for (int p = 0; p < 512; p++) bad2 += home[r * 512 + p] != (off ^ (__builtin_popcount((unsigned)p & m9) & 1));
  }
  printf("low-9-bit mask 0x%x with per-region offsets: inconsistent %d\n", m9, bad2);
  return 0;
}
