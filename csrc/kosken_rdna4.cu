// Kosken RDNA4 (gfx1201) decode kernels for Qwen4-35B-A3B-W4A16-Kosken, and the MoE kernels
// for Mellum2.1-12B-A2.5B-W4A16-Kosken too (experimental).
//
// Design rules (measured on the R9700): one workgroup reads about 15 GB/s, so every
// weight-reading kernel spreads its weights over 64+ workgroups and issues all its loads
// before it uses them. No float atomics: every sum has a fixed order (deterministic).
// All kernels are CUDA-graph safe: the grids depend only on M.
#include <torch/all.h>
#include <torch/library.h>
#include <cstdlib>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define WAVE 32
#define NT 256
#define NWAVES (NT / WAVE)

// ---------------------------------------------------------------- helpers

__device__ __forceinline__ float bf2f(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ float h2f(uint16_t v) { return __half2float(__ushort_as_half(v)); }
__device__ __forceinline__ float ld_scale(const uint16_t* p, int is_bf16) {
  const uint16_t v = *p;
  return is_bf16 ? bf2f(v) : h2f(v);
}
// Wave32 sum with DPP row_xmask (xor 1, 2, 4, 8 inside each 16-lane row) and permlanex16
// (swap the two rows). No LDS traffic, unlike __shfl_xor (ds_bpermute).
#define DPPX(v, c) __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), c, 0xf, 0xf, true))
__device__ __forceinline__ float wave_sum(float v) {
  v += DPPX(v, 0x161);
  v += DPPX(v, 0x162);
  v += DPPX(v, 0x164);
  v += DPPX(v, 0x168);
  v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v),
                                                   0x76543210u, 0xfedcba98u, false, false));
  return v;
}
__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
  for (int o = WAVE / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, WAVE));
  return v;
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.f / (1.f + __expf(-x)); }

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float* o) {
  o[0] = bf2f(v.x & 0xffffu); o[1] = bf2f(v.x >> 16);
  o[2] = bf2f(v.y & 0xffffu); o[3] = bf2f(v.y >> 16);
  o[4] = bf2f(v.z & 0xffffu); o[5] = bf2f(v.z >> 16);
  o[6] = bf2f(v.w & 0xffffu); o[7] = bf2f(v.w >> 16);
}

static inline const uint16_t* u16(const at::Tensor& t) { return (const uint16_t*)t.data_ptr(); }

// ================================================================ MoE
//
// moe_route    : router GEMV over 64+ workgroups; the last workgroup to finish does the
//                softmax / top-k / renorm for every row and builds the expert -> pairs CSR.
// moe_up       : grid (active slot, row block): gate/up GEMV + SiLU*up for the pairs of
//                the slot's expert (routed int4, or the shared expert), h in fp32 [M*9, I].
// moe_down     : grid (active slot, row block): down GEMV of each pair -> y [M*9, H] fp32.
// moe_finalize : out[m] = bf16(bf16(sum of the routed y) + shared y), in a fixed order.
//
// Each thread keeps NW uint4 of one weight row in registers; TPR threads (consecutive lanes)
// share a row and combine their partial sums with DPP. No atomics: deterministic.
//
// The kernels are templates on hidden (HH) and intermediate (II) size. Built shapes:
//   2048 / 512  Qwen4-35B-A3B, with the shared expert (int8 or bf16)
//   2304 / 896  Mellum2.1-12B-A2.5B, no shared expert; with group size 128 it runs the WMMA
//               kernels further down (moe_route_mma, moe_up_mma, moe_down_mma) instead

#define TOPK_MAX 16
#define PS (TOPK_MAX + 1)  // pair slots per token: the routed top-k, then the shared expert
#define SH TOPK_MAX        // slot of the shared expert
#ifndef RTILE
#define RTILE 8   // activation rows (or pairs) per LDS tile
#endif
#ifndef WPT
#define WPT 8     // uint4 of weights per thread
#endif

template <int TPR>
__device__ __forceinline__ float group_sum(float v) {
  if (TPR >= 2) v += DPPX(v, 0x161);
  if (TPR >= 4) v += DPPX(v, 0x162);
  if (TPR >= 8) v += DPPX(v, 0x164);
  if (TPR >= 16) v += DPPX(v, 0x168);
  if (TPR >= 32)
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v),
                                                     0x76543210u, 0xfedcba98u, false, false));
  return v;
}

// elements per uint4 of a weight kind: 0 int4, 1 int8, 2 bf16
template <int KIND> struct KindT { static constexpr int EPU = KIND == 0 ? 32 : (KIND == 1 ? 16 : 8); };

// Tiling of a GEMV over rows of K elements: NW uint4 per thread, TPR threads per row
// (a power of two, so group_sum works), TPR * NW * EPU == K. The default is the Qwen4 tiling
// (NW = WPT); K that WPT does not divide get their own specialization.
template <int KIND, int K> struct Tile {
  static constexpr int EPU = KindT<KIND>::EPU;
  static constexpr int NW = WPT;
  static constexpr int TPR = K / (WPT * EPU);
};
template <> struct Tile<0, 2304> {  // Mellum up: 2304 = 8 threads x 9 uint4 x 32
  static constexpr int EPU = 32, NW = 9, TPR = 8;
};
template <> struct Tile<0, 896> {   // Mellum down: 896 = 4 threads x 7 uint4 x 32
  static constexpr int EPU = 32, NW = 7, TPR = 4;
};
template <int KIND, int K> __host__ __device__ constexpr bool tile_ok() {
  using T = Tile<KIND, K>;
  return T::TPR >= 1 && T::TPR <= WAVE && (T::TPR & (T::TPR - 1)) == 0 &&
         T::TPR * T::NW * T::EPU == K;
}
// only the Qwen4 shape has a shared expert
template <int HH, int II> __host__ __device__ constexpr bool has_shared_shape() {
  return HH == 2048 && II == 512;
}

// dot of one uint4 of weights (EPU elements) with EPU floats
// Opaque copy: stops the compiler from hoisting the weight decode out of the row loop
// (it would decode all 8 uint4 = 256 values at once and spill).
__device__ __forceinline__ uint4 opaque(uint4 v) {
  asm volatile("" : "+v"(v.x), "+v"(v.y), "+v"(v.z), "+v"(v.w));
  return v;
}

template <int KIND>
__device__ __forceinline__ float dotw(uint4 v, const float* x) {
  const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint32_t w = w4[j];
    if (KIND == 0) {
#pragma unroll
      for (int b = 0; b < 8; b++) s += (float)((int)((w >> (4 * b)) & 0xfu) - 8) * x[j * 8 + b];
    } else if (KIND == 1) {
#pragma unroll
      for (int b = 0; b < 4; b++) s += (float)(int8_t)((w >> (8 * b)) & 0xffu) * x[j * 4 + b];
    } else {
      s += bf2f(w & 0xffffu) * x[j * 2] + bf2f(w >> 16) * x[j * 2 + 1];
    }
  }
  return s;
}

struct MoeArgs {
  const uint16_t* x; int ldx; int M; int H; int I; int E; int topk; int renorm;
  const uint16_t* wg; const uint16_t* wsg;
  const uint8_t* w13; const uint16_t* s13; const uint8_t* w2; const uint16_t* s2;
  int GS; int s_bf16;
  const float* bias; float rscale;  // bias != nullptr: sigmoid scores, top-k on score + bias (MiniCPM5)
  int skind; const void* sw13; const float* ss13; const void* sw2; const float* ss2;
  float* logits; int* counter; float* pair_w;
  int* n_act; int* act; int* off; int* pairs;
  float* h; float* y; uint16_t* out; int ldo;
  float* hsh;  // WMMA path with a shared expert: its h in fp32 [M * PS, I] (h holds bf16 there)
};

__device__ __forceinline__ int block_excl_scan(int v, int* tmp, int* total) {
  const int t = threadIdx.x, wave = t / WAVE, lane = t % WAVE;
  int x = v;
#pragma unroll
  for (int o = 1; o < WAVE; o <<= 1) {
    const int y = __shfl_up(x, o, WAVE);
    if (lane >= o) x += y;
  }
  if (lane == WAVE - 1) tmp[wave] = x;
  __syncthreads();
  int pre = 0, tot = 0;
#pragma unroll
  for (int w = 0; w < NWAVES; w++) {
    pre += (w < wave) ? tmp[w] : 0;
    tot += tmp[w];
  }
  __syncthreads();
  *total = tot;
  return pre + x - v;
}

template <int HH>
__global__ __launch_bounds__(NT) void moe_route_kernel(MoeArgs A) {
  __shared__ __align__(16) uint16_t xs[RTILE * HH];
  __shared__ float part[NWAVES][RTILE];
  __shared__ int is_last;
  const int t = threadIdx.x, wave = t / WAVE, lane = t % WAVE;
  const int H = A.H, has_sh = A.wsg != nullptr, NO = A.E + has_sh;
  // 4 outputs per workgroup, 2 waves per output (k halves), RW uint4 per lane:
  // 4 for H = 2048 (128 uint4 per half), 5 for H = 2304 (144 per half, the last one partial)
  static_assert(HH % 16 == 0, "hidden size must be a multiple of 16");
  constexpr int HU = HH / 16, RW = (HU + WAVE - 1) / WAVE;
  const int o = blockIdx.x * 4 + wave / 2, half = wave % 2;
  const bool ok = o < NO;
  uint4 wv[RW];
  if (ok) {
    const uint16_t* w = (o < A.E) ? A.wg + (size_t)o * H : A.wsg;
#pragma unroll
    for (int i = 0; i < RW; i++)
      if (HU % WAVE == 0 || lane + i * WAVE < HU)
        wv[i] = *reinterpret_cast<const uint4*>(w + half * (H / 2) + (lane + i * WAVE) * 8);
  }
  for (int m0 = 0; m0 < A.M; m0 += RTILE) {
    const int mt = min(RTILE, A.M - m0);
    __syncthreads();
    for (int i = t; i < mt * (H / 8); i += NT) {
      const int q = i / (H / 8), k = (i % (H / 8)) * 8;
      *reinterpret_cast<uint4*>(xs + q * H + k) =
          *reinterpret_cast<const uint4*>(A.x + (size_t)(m0 + q) * A.ldx + k);
    }
    __syncthreads();
    for (int q = 0; q < mt; q++) {
      float acc = 0.f;
      if (ok) {
#pragma unroll
        for (int i = 0; i < RW; i++) {
          if (HU % WAVE == 0 || lane + i * WAVE < HU) {
            float xf[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(xs + q * H + half * (H / 2) +
                                                           (lane + i * WAVE) * 8), xf);
            acc += dotw<2>(wv[i], xf);
          }
        }
      }
      acc = wave_sum(acc);
      if (lane == 0) part[wave][q] = acc;
    }
    __syncthreads();
    if (ok && half == 0 && lane < mt)
      A.logits[(size_t)(m0 + lane) * (A.E + 1) + o] =
          A.bias ? part[wave][lane] + part[wave + 1][lane] : rbf(part[wave][lane] + part[wave + 1][lane]);
  }

  // ---- the last workgroup: top-k per row and the CSR
  __threadfence();
  __syncthreads();
  if (t == 0) is_last = (atomicAdd(A.counter, 1) == (int)gridDim.x - 1);
  __syncthreads();
  if (!is_last) return;
  __threadfence();

  __shared__ int ids_s[64 * TOPK_MAX];
  __shared__ int scan_tmp[NWAVES];
  const int E = A.E, M = A.M, K = A.topk;
  for (int m = wave; m < M; m += NWAVES) {
    const float* lg = A.logits + (size_t)m * (E + 1);
    float v[8];  // E <= 256: 8 per lane
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int e = lane + j * WAVE;
      v[j] = (e < E) ? __builtin_nontemporal_load(lg + e) : -INFINITY;
    }
    if (A.bias) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int e = lane + j * WAVE;
        v[j] = (e < E) ? sigmoid_f(v[j]) + A.bias[e] : -INFINITY;
      }
    } else {
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; j++) mx = fmaxf(mx, v[j]);
      mx = wave_max(mx);
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        v[j] = (lane + j * WAVE < E) ? __expf(v[j] - mx) : 0.f;
        s += v[j];
      }
      s = wave_sum(s);
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = (lane + j * WAVE < E) ? v[j] / s : -INFINITY;
    }
    float tsum = 0.f;
    for (int i = 0; i < K; i++) {
      float bv = -INFINITY;
      int bi = 0x7fffffff;
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (v[j] > bv) { bv = v[j]; bi = lane + j * WAVE; }
#pragma unroll
      for (int of = WAVE / 2; of > 0; of >>= 1) {
        const float ov = __shfl_xor(bv, of, WAVE);
        const int oi = __shfl_xor(bi, of, WAVE);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (lane + j * WAVE == bi) v[j] = -INFINITY;
      if (bi >= E) bi = i;  // NaN row (garbage input of a graph capture): any valid expert
      if (A.bias) bv = sigmoid_f(__builtin_nontemporal_load(lg + bi));  // the weight has no bias
      tsum += bv;
      if (lane == 0) { ids_s[m * K + i] = bi; A.pair_w[m * PS + i] = bv; }
    }
    if (lane == 0) {
      if (A.renorm)
        for (int i = 0; i < K; i++) A.pair_w[m * PS + i] /= tsum;
      if (A.rscale != 1.f)
        for (int i = 0; i < K; i++) A.pair_w[m * PS + i] *= A.rscale;
      A.pair_w[m * PS + SH] = has_sh ? rbf(sigmoid_f(__builtin_nontemporal_load(lg + E))) : 1.f;  // no gate: weight 1
    }
  }
  __syncthreads();
  // per-expert pair counts: thread e scans the pairs in order (deterministic)
  int c = 0;
  if (t < E)
    for (int p = 0; p < M * K; p++) c += (ids_s[p] == t);
  int na_r, np_r;
  const int slot = block_excl_scan(c > 0 ? 1 : 0, scan_tmp, &na_r);
  const int off0 = block_excl_scan(c, scan_tmp, &np_r);
  if (c > 0) {
    A.act[slot] = t;
    A.off[slot] = off0;
    int o3 = off0;
    for (int p = 0; p < M * K; p++)
      if (ids_s[p] == t) A.pairs[o3++] = (p / K) * PS + (p % K);
  }
  if (t == 0) {
    int na = na_r, np = np_r;
    if (A.skind) {
      A.act[na] = E;
      A.off[na] = np;
      for (int m = 0; m < M; m++) A.pairs[np + m] = m * PS + SH;
      na++;
      np += M;
    }
    A.off[na] = np;
    *A.n_act = na;
    *A.counter = 0;
  }
}

// ---- up: rows of w13 (gate j at even r, up j at odd r) for the pairs of one slot
template <int KIND, int HH>
__device__ __forceinline__ void up_body(const MoeArgs A, int e, int blk, int n, const int* prs,
                                        uint16_t* xs, float (*gu)[32]) {
  static_assert(tile_ok<KIND, HH>(), "no up tiling for this hidden size");
  constexpr int EPU = Tile<KIND, HH>::EPU, NW = Tile<KIND, HH>::NW;
  constexpr int TPR = Tile<KIND, HH>::TPR; // 2048: 8 (int4), 16 (int8), 32 (bf16); 2304: 8
  constexpr int ROWS = NT / TPR;           // 32, 16, 8
  constexpr int JW = ROWS / 2;             // j per workgroup
  static_assert(ROWS <= 32, "gu holds 32 rows");
  const int t = threadIdx.x, I = A.I, H = A.H;
  if (blk * JW >= I) return;
  const int r = t / TPR, ks = t % TPR;
  const int j = blk * JW + r / 2;
  const bool shared = (e == A.E);
  const size_t row = (shared ? 0 : (size_t)e * 2 * I) + ((r & 1) ? I + j : j);
  // chunk c = i * TPR + ks: lanes next to each other read neighbouring 16 B (coalesced)
  uint4 wv[NW];
  float sc[NW];
#pragma unroll
  for (int i = 0; i < NW; i++) {
    const int kc = (i * TPR + ks) * EPU;  // first element of the chunk
    if (KIND == 0) {
      wv[i] = *reinterpret_cast<const uint4*>(A.w13 + row * (H / 2) + kc / 2);
      sc[i] = ld_scale(A.s13 + row * (H / A.GS) + kc / A.GS, A.s_bf16);
    } else if (KIND == 1) {
      wv[i] = *reinterpret_cast<const uint4*>((const int8_t*)A.sw13 + row * H + kc);
      sc[i] = 1.f;
    } else {
      wv[i] = *reinterpret_cast<const uint4*>((const uint16_t*)A.sw13 + row * H + kc);
      sc[i] = 1.f;
    }
  }
  const float rs = (KIND == 1) ? A.ss13[(r & 1) ? I + j : j] : 1.f;
  for (int q0 = 0; q0 < n; q0 += RTILE) {
    const int nt = min(RTILE, n - q0);
    __syncthreads();
    for (int i = t; i < nt * (H / 8); i += NT) {
      const int q = i / (H / 8), k = (i % (H / 8)) * 8;
      *reinterpret_cast<uint4*>(xs + q * H + k) = *reinterpret_cast<const uint4*>(
          A.x + (size_t)(prs[q0 + q] / PS) * A.ldx + k);
    }
    __syncthreads();
#pragma unroll 1
    for (int q = 0; q < nt; q++) {
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < NW; i++) {
        float xf[EPU];
#pragma unroll
        for (int u = 0; u < EPU / 8; u++)
          unpack_bf16x8(*reinterpret_cast<const uint4*>(xs + q * H + (i * TPR + ks) * EPU + u * 8),
                        xf + u * 8);
        acc += sc[i] * dotw<KIND>(opaque(wv[i]), xf);
        __builtin_amdgcn_sched_barrier(0);
      }
      acc = group_sum<TPR>(acc);
      if (ks == 0) gu[q][r] = acc * rs;
    }
    __syncthreads();
    for (int i = t; i < nt * JW; i += NT) {
      const int q = i / JW, jj = i % JW;
      const float g = gu[q][2 * jj], u = gu[q][2 * jj + 1];
      A.h[(size_t)prs[q0 + q] * I + blk * JW + jj] = rbf(silu_f(rbf(g)) * rbf(u));
    }
  }
}

template <int HH, int II>
__global__ __launch_bounds__(NT) void moe_up_kernel(MoeArgs A) {
  __shared__ __align__(16) uint16_t xs[RTILE * HH];
  __shared__ float gu[RTILE][32];
  const int s = blockIdx.x;
  if (s >= *A.n_act) return;
  const int e = A.act[s], p0 = A.off[s], n = A.off[s + 1] - p0;
  if (e < A.E) up_body<0, HH>(A, e, blockIdx.y, n, A.pairs + p0, xs, gu);
  else if constexpr (has_shared_shape<HH, II>()) {
    if (A.skind == 1) up_body<1, HH>(A, e, blockIdx.y, n, A.pairs + p0, xs, gu);
    else up_body<2, HH>(A, e, blockIdx.y, n, A.pairs + p0, xs, gu);
  }
}

// ---- down: rows d of w2 for the pairs of one slot -> y[pair][d]
template <int KIND, int II>
__device__ __forceinline__ void down_body(const MoeArgs A, int e, int blk, int n,
                                          const int* prs, float* hs) {
  static_assert(tile_ok<KIND, II>(), "no down tiling for this intermediate size");
  constexpr int EPU = Tile<KIND, II>::EPU, NW = Tile<KIND, II>::NW;
  constexpr int I_ = II;
  constexpr int TPR = Tile<KIND, II>::TPR; // 512: 2 (int4), 4 (int8), 8 (bf16); 896: 4
  constexpr int ROWS = NT / TPR;           // 128, 64, 32; 896: 64
  const int t = threadIdx.x, I = A.I, H = A.H;
  if (blk * ROWS >= H) return;
  const int d = blk * ROWS + t / TPR, ks = t % TPR;
  const bool shared = (e == A.E);
  const size_t row = (shared ? 0 : (size_t)e * H) + d;
  uint4 wv[NW];
  float sc[NW];
#pragma unroll
  for (int i = 0; i < NW; i++) {
    const int kc = (i * TPR + ks) * EPU;
    if (KIND == 0) {
      wv[i] = *reinterpret_cast<const uint4*>(A.w2 + row * (I / 2) + kc / 2);
      sc[i] = ld_scale(A.s2 + row * (I / A.GS) + kc / A.GS, A.s_bf16);
    } else if (KIND == 1) {
      wv[i] = *reinterpret_cast<const uint4*>((const int8_t*)A.sw2 + row * I + kc);
      sc[i] = 1.f;
    } else {
      wv[i] = *reinterpret_cast<const uint4*>((const uint16_t*)A.sw2 + row * I + kc);
      sc[i] = 1.f;
    }
  }
  const float rs = (KIND == 1) ? A.ss2[d] : 1.f;
  for (int q0 = 0; q0 < n; q0 += RTILE) {
    const int nt = min(RTILE, n - q0);
    __syncthreads();
    for (int i = t; i < nt * (I_ / 4); i += NT) {
      const int q = i / (I_ / 4), k = (i % (I_ / 4)) * 4;
      *reinterpret_cast<float4*>(hs + q * I_ + k) =
          *reinterpret_cast<const float4*>(A.h + (size_t)prs[q0 + q] * I + k);
    }
    __syncthreads();
#pragma unroll 1
    for (int q = 0; q < nt; q++) {
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < NW; i++) {
        acc += sc[i] * dotw<KIND>(opaque(wv[i]), hs + q * I_ + (i * TPR + ks) * EPU);
        __builtin_amdgcn_sched_barrier(0);
      }
      acc = group_sum<TPR>(acc) * rs;
      if (ks == 0) {
        const int pc = prs[q0 + q];
        const float w = A.pair_w[pc];
        // stock rounding: routed y = bf16(w * v); shared y = bf16(bf16(v) * gate)
        A.y[(size_t)pc * H + d] = shared ? rbf(rbf(acc) * w) : rbf(acc * w);
      }
    }
  }
}

template <int HH, int II>
__global__ __launch_bounds__(NT) void moe_down_kernel(MoeArgs A) {
  __shared__ __align__(16) float hs[RTILE * II];
  const int s = blockIdx.x;
  if (s >= *A.n_act) return;
  const int e = A.act[s], p0 = A.off[s], n = A.off[s + 1] - p0;
  if (e < A.E) down_body<0, II>(A, e, blockIdx.y, n, A.pairs + p0, hs);
  else if constexpr (has_shared_shape<HH, II>()) {
    if (A.skind == 1) down_body<1, II>(A, e, blockIdx.y, n, A.pairs + p0, hs);
    else down_body<2, II>(A, e, blockIdx.y, n, A.pairs + p0, hs);
  }
}

// The int8 shared expert alone (the last active slot), next to the WMMA kernels.
template <int HH, int II>
__global__ __launch_bounds__(NT) void moe_shared_up_kernel(MoeArgs A) {
  __shared__ __align__(16) uint16_t xs[RTILE * HH];
  __shared__ float gu[RTILE][32];
  const int s = *A.n_act - 1, p0 = A.off[s];
  A.h = A.hsh;
  up_body<1, HH>(A, A.E, blockIdx.x, A.off[s + 1] - p0, A.pairs + p0, xs, gu);
}

template <int HH, int II>
__global__ __launch_bounds__(NT) void moe_shared_down_kernel(MoeArgs A) {
  __shared__ __align__(16) float hs[RTILE * II];
  const int s = *A.n_act - 1, p0 = A.off[s];
  A.h = A.hsh;
  down_body<1, II>(A, A.E, blockIdx.x, A.off[s + 1] - p0, A.pairs + p0, hs);
}

__global__ __launch_bounds__(NT) void moe_finalize_kernel(MoeArgs A) {
  const int m = blockIdx.x, d = blockIdx.y * NT + threadIdx.x;
  if (d >= A.H) return;
  float s = 0.f;
  for (int k = 0; k < A.topk; k++) s += A.y[(size_t)(m * PS + k) * A.H + d];
  s = rbf(s);
  if (A.skind) s += A.y[(size_t)(m * PS + SH) * A.H + d];
  A.out[(size_t)m * A.ldo + d] = f2bf(s);
}

// ---------------------------------------------------------------- MoE with WMMA (Mellum)
//
// For the Mellum shape with group size 128, moe_route_mma / moe_up_mma / moe_down_mma replace
// the four kernels above. Each active expert's weights are read once and multiplied with all
// the tokens routed to it (up to 16 per pass) on the matrix cores: v_wmma_f32_16x16x16_bf16,
// tokens as the 16 A rows, weight rows as the 16 B columns. The cost grows with the number of
// distinct experts, not with M * top-k.
//
// Operand layout on gfx12 (wave32): lane l holds A row l%16 and B column l%16, with the 8
// K values (l/16)*8 .. +7 of the 16-wide step; D[v] of lane l is (row v + 8*(l/16), col l%16).
// The K order only has to agree between A and B, so in group g (128 K) the lane half hh
// takes K g*128 + hh*64 + 8j .. +7 in step j = 0..7: 128 B of activations and 32 B of
// weights per lane, both contiguous.
//
// int4 -> bf16 without conversions: (0x4300 | q) is the bf16 of 128 + q, exact. Per group the
// offset comes out as 136 * (row sum of A), so each group sum is sum(x * (q - 8)) in fp32;
// times the group scale in fp32 it adds to the result. No bf16 rounding of the dequantized
// weights. The partial sums over the groups are added in a fixed order: no float atomics.

typedef short v8s_t __attribute__((ext_vector_type(8)));
typedef float v8f_t __attribute__((ext_vector_type(8)));

// 8 int4 codes (nibble i = element i) -> 8 bf16 of 128 + code
__device__ __forceinline__ v8s_t dec8_bf16(uint32_t w) {
  const uint32_t ws = w >> 4;
  uint4 r;
  r.x = (__builtin_amdgcn_perm(ws, w, 0x0c040c00u) & 0x000f000fu) | 0x43004300u;
  r.y = (__builtin_amdgcn_perm(ws, w, 0x0c050c01u) & 0x000f000fu) | 0x43004300u;
  r.z = (__builtin_amdgcn_perm(ws, w, 0x0c060c02u) & 0x000f000fu) | 0x43004300u;
  r.w = (__builtin_amdgcn_perm(ws, w, 0x0c070c03u) & 0x000f000fu) | 0x43004300u;
  return __builtin_bit_cast(v8s_t, r);
}

#define MMA_GS 128

// The waves of a workgroup split K: wave w takes group w (128 K), so every row of a 16-row
// weight strip is requested whole and at once. A workgroup walks R tiles of strips; the
// weights of tile r + 1 are in flight while tile r computes, and each wave loads its slice of
// the token rows (A) and their sums once. The partial tiles are added over the waves in LDS in
// a fixed order (deterministic).
struct MmaA {
  uint4 av[8];  // this lane's A row (token lane % 16), K g*128 + hh*64 .. +63
  float sx[8];  // 136 * sum of A rows hh*8 + v over the group (the D rows of this lane)
  __device__ __forceinline__ void load(const uint16_t* arow, int g) {
    const int lane = threadIdx.x % WAVE, hh = lane / 16;
#pragma unroll
    for (int j = 0; j < 8; j++)
      av[j] = arow ? *reinterpret_cast<const uint4*>(arow + g * MMA_GS + hh * 64 + j * 8)
                   : make_uint4(0, 0, 0, 0);
    float sl = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float f[8];
      unpack_bf16x8(av[j], f);
      sl += ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]));
    }
    // add the two K halves of the row, then fetch the sums of the D rows hh*8 + v
    sl += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(sl), __float_as_int(sl),
                                                      0x76543210u, 0xfedcba98u, false, false));
#pragma unroll
    for (int v = 0; v < 8; v++) sx[v] = 136.f * __shfl(sl, hh * 8 + v, WAVE);
  }
};

template <int NS>
struct MmaW {
  uint4 wv[NS][2];
  float sc[NS];
  // group g of this lane's rows (32 B each) and their scales
  __device__ __forceinline__ void load(const uint8_t* const* wrow, const uint16_t* const* srow,
                                       int s_bf16, int g) {
    const int hh = (threadIdx.x % WAVE) / 16;
#pragma unroll
    for (int t = 0; t < NS; t++) {
      const uint4* p = reinterpret_cast<const uint4*>(wrow[t] + g * (MMA_GS / 2) + hh * 32);
      wv[t][0] = p[0];
      wv[t][1] = p[1];
      sc[t] = ld_scale(srow[t] + g, s_bf16);
    }
  }
  // part[t] = scale * (A x (W_t + 136)^T - 136 * rowsum(A)) over the group
  __device__ __forceinline__ void run(const MmaA& A, v8f_t* part) const {
    v8f_t c[NS];
#pragma unroll
    for (int t = 0; t < NS; t++) c[t] = v8f_t{};
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const v8s_t a = __builtin_bit_cast(v8s_t, A.av[j]);
#pragma unroll
      for (int t = 0; t < NS; t++) {
        const uint4 w4 = wv[t][j / 4];
        const uint32_t w = (j % 4 == 0) ? w4.x : (j % 4 == 1) ? w4.y : (j % 4 == 2) ? w4.z : w4.w;
        c[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, dec8_bf16(w), c[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < NS; t++)
#pragma unroll
      for (int v = 0; v < 8; v++) part[t][v] = sc[t] * (c[t][v] - A.sx[v]);
  }
};

// up: grid (I / (R * 16), slot); H / 128 waves; tile r = j (blockIdx.x * R + r) * 16 .. +15,
// its gate and up strips; h (bf16) [pair, I].
template <int HH, int II, int R>
__global__ __launch_bounds__(HH / MMA_GS * WAVE) void moe_up_mma_kernel(MoeArgs A) {
  constexpr int NW = HH / MMA_GS, NTH = NW * WAVE;
  __shared__ __align__(16) float red[NW][2][8][WAVE];
  const int s = blockIdx.y;
  if (s >= *A.n_act) return;
  const int e = A.act[s];
  if (e >= A.E) return;  // the shared expert has its own kernels
  const int t = threadIdx.x, wave = t / WAVE, lane = t % WAVE, nn = lane % 16;
  auto rows = [&](int r, const uint8_t** wrow, const uint16_t** srow) {
    const size_t rg = (size_t)e * 2 * II + (blockIdx.x * R + r) * 16 + nn;
    wrow[0] = A.w13 + rg * (HH / 2);
    wrow[1] = A.w13 + (rg + II) * (HH / 2);
    srow[0] = A.s13 + rg * (HH / MMA_GS);
    srow[1] = A.s13 + (rg + II) * (HH / MMA_GS);
  };
  const uint8_t* wrow[2];
  const uint16_t* srow[2];
  MmaW<2> wb[2];
  rows(0, wrow, srow);
  wb[0].load(wrow, srow, A.s_bf16, wave);
  const int p0 = A.off[s], n = A.off[s + 1] - p0;
  const int* prs = A.pairs + p0;
  uint16_t* h = reinterpret_cast<uint16_t*>(A.h);
  for (int q0 = 0; q0 < n; q0 += 16) {
    const int nt = min(16, n - q0);
    if (q0) wb[0].load(wrow, srow, A.s_bf16, wave);
    MmaA a;
    a.load(nn < nt ? A.x + (size_t)(prs[q0 + nn] / PS) * A.ldx : nullptr, wave);
#pragma unroll
    for (int r = 0; r < R; r++) {
      if (r + 1 < R) {
        const uint8_t* wn[2];
        const uint16_t* sn[2];
        rows(r + 1, wn, sn);
        wb[(r + 1) & 1].load(wn, sn, A.s_bf16, wave);
      }
      v8f_t part[2];
      wb[r & 1].run(a, part);
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int v = 0; v < 8; v++) red[wave][i][v][lane] = part[i][v];
      __syncthreads();
      for (int i = t; i < 256; i += NTH) {
        const int v = i / WAVE, l = i % WAVE, q = v + 8 * (l / 16);
        if (q < nt) {
          float g = 0.f, u = 0.f;
#pragma unroll
          for (int w = 0; w < NW; w++) {
            g += red[w][0][v][l];
            u += red[w][1][v][l];
          }
          h[(size_t)prs[q0 + q] * II + (blockIdx.x * R + r) * 16 + l % 16] =
              f2bf(silu_f(rbf(g)) * rbf(u));
        }
      }
    }
  }
}

// down: grid (H / (R * NTL * 16), slot); I / 128 waves; tile r = NTL strips of 16 rows d;
// y [pair, H] fp32 = bf16(w * (h . W2[d])). FIN: also the finalize (out), for small M.
template <int HH, int II, int NTL, int R, bool FIN>
__global__ __launch_bounds__(II / MMA_GS * WAVE) void moe_down_mma_kernel(MoeArgs A) {
  constexpr int NW = II / MMA_GS, NTH = NW * WAVE, DB = R * NTL * 16;
  __shared__ __align__(16) float red[NW][NTL][8][WAVE];
  const int s = blockIdx.y;
  const int t = threadIdx.x, wave = t / WAVE, lane = t % WAVE, nn = lane % 16;
  const int na = *A.n_act;
  if (s >= na) return;
  const int e = A.act[s];
  if (e >= A.E) return;
  const int d0 = blockIdx.x * DB;
  auto rows = [&](int r, const uint8_t** wrow, const uint16_t** srow) {
#pragma unroll
    for (int i = 0; i < NTL; i++) {
      const size_t rr = (size_t)e * HH + d0 + (r * NTL + i) * 16 + nn;
      wrow[i] = A.w2 + rr * (II / 2);
      srow[i] = A.s2 + rr * (II / MMA_GS);
    }
  };
  const uint8_t* wrow[NTL];
  const uint16_t* srow[NTL];
  MmaW<NTL> wb[2];
  rows(0, wrow, srow);
  wb[0].load(wrow, srow, A.s_bf16, wave);
  const int p0 = A.off[s], n = A.off[s + 1] - p0;
  const int* prs = A.pairs + p0;
  const uint16_t* h = reinterpret_cast<const uint16_t*>(A.h);
  for (int q0 = 0; q0 < n; q0 += 16) {
    const int nt = min(16, n - q0);
    if (q0) wb[0].load(wrow, srow, A.s_bf16, wave);
    MmaA a;
    a.load(nn < nt ? h + (size_t)prs[q0 + nn] * II : nullptr, wave);
#pragma unroll
    for (int r = 0; r < R; r++) {
      if (r + 1 < R) {
        const uint8_t* wn[NTL];
        const uint16_t* sn[NTL];
        rows(r + 1, wn, sn);
        wb[(r + 1) & 1].load(wn, sn, A.s_bf16, wave);
      }
      v8f_t part[NTL];
      wb[r & 1].run(a, part);
      __syncthreads();
#pragma unroll
      for (int i = 0; i < NTL; i++)
#pragma unroll
        for (int v = 0; v < 8; v++) red[wave][i][v][lane] = part[i][v];
      __syncthreads();
      for (int i = t; i < NTL * 256; i += NTH) {
        const int dt = i / 256, v = (i % 256) / WAVE, l = i % WAVE, q = v + 8 * (l / 16);
        if (q < nt) {
          float acc = 0.f;
#pragma unroll
          for (int w = 0; w < NW; w++) acc += red[w][dt][v][l];
          const int pc = prs[q0 + q];
          A.y[(size_t)pc * HH + d0 + (r * NTL + dt) * 16 + l % 16] = rbf(acc * A.pair_w[pc]);
        }
      }
    }
  }
  if constexpr (!FIN) return;
  // finalize, fused: the last active workgroup of this d block adds the top-k rows of y of
  // every token in a fixed order (counter[1 + d block], reset for the next launch)
  __shared__ int is_last;
  __threadfence();
  __syncthreads();
  if (t == 0) is_last = atomicAdd(A.counter + 1 + blockIdx.x, 1) == na - 1;
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  for (int i = t; i < A.M * DB; i += NTH) {
    const int m = i / DB, d = d0 + i % DB;
    float acc = 0.f;
    for (int k = 0; k < A.topk; k++)
      acc += __builtin_nontemporal_load(A.y + (size_t)(m * PS + k) * HH + d);
    A.out[(size_t)m * A.ldo + d] = f2bf(rbf(acc));
  }
  if (t == 0) A.counter[1 + blockIdx.x] = 0;
}

#ifndef MMA_MIN_M
#define MMA_MIN_M 1     // MiniCPM5: WMMA from this many tokens on (faster at every size, 1 to 64)
#endif
#ifndef MMA_UP_R
#define MMA_UP_R 4      // up: tiles of 16 j per workgroup
#endif
#ifndef MMA_DN_R
#define MMA_DN_R 4      // down: tiles per workgroup
#endif
#ifndef MMA_DN_NTL
#define MMA_DN_NTL 1    // down: strips of 16 rows d per tile
#endif
#ifndef MMA_FIN_MAX_M
#define MMA_FIN_MAX_M 8 // down: fused finalize up to this M
#endif

// route for the WMMA path (E <= 64, E % 16 == 0, no shared expert). Same results as
// moe_route_kernel up to the fp32 order of the router sums.
// grid (E / 16, ceil(M / 16)): a 16 token x 16 expert tile of bf16 logits per workgroup, the
// 8 waves split K (H / 8 each) and add their WMMA tiles in a fixed order. The last workgroup
// does softmax / top-k (by rank: ties go to the lower expert id, as in moe_route_kernel) /
// renorm, and builds the CSR from per-expert token bitmasks (pairs in token order).
template <int HH>
__global__ __launch_bounds__(NT) void moe_route_mma_kernel(MoeArgs A) {
  constexpr int KW = HH / NWAVES, KH = KW / 2, NS = KH / 8;  // 2304: 288 per wave, 18 steps
  static_assert(KW % 16 == 0, "K per wave must be a multiple of 16");
  __shared__ __align__(16) float red[NWAVES][8][32];
  __shared__ int is_last;
  const int t = threadIdx.x, wave = t / WAVE, lane = t % WAVE, nn = lane % 16, hh = lane / 16;
  const int M = A.M, E = A.E, K = A.topk;
  {
    const int m = blockIdx.y * 16 + nn, e = blockIdx.x * 16 + nn;
    const int k0 = wave * KW + hh * KH;
    uint4 av[NS], bv[NS];
#pragma unroll
    for (int i = 0; i < NS; i++) {
      av[i] = m < M ? *reinterpret_cast<const uint4*>(A.x + (size_t)m * A.ldx + k0 + i * 8)
                    : make_uint4(0, 0, 0, 0);
      bv[i] = *reinterpret_cast<const uint4*>(A.wg + (size_t)e * HH + k0 + i * 8);
    }
    v8f_t c = {};
#pragma unroll
    for (int i = 0; i < NS; i++)
      c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(v8s_t, av[i]),
                                                           __builtin_bit_cast(v8s_t, bv[i]), c);
#pragma unroll
    for (int v = 0; v < 8; v++) red[wave][v][lane] = c[v];
    __syncthreads();
    // thread -> (token v + 8 * (lane / 16), expert lane % 16) of the D layout
    const int v = t / WAVE, l = t % WAVE;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NWAVES; w++) s += red[w][v][l];
    const int mo = blockIdx.y * 16 + v + 8 * (l / 16), eo = blockIdx.x * 16 + l % 16;
    if (mo < M) A.logits[(size_t)mo * (E + 1) + eo] = rbf(s);
  }

  __threadfence();
  __syncthreads();
  if (t == 0) is_last = (atomicAdd(A.counter, 1) == (int)(gridDim.x * gridDim.y) - 1);
  __syncthreads();
  if (!is_last) return;
  __threadfence();

  __shared__ float probs[NWAVES][64];
  __shared__ float wsel[64][TOPK_MAX];
  __shared__ signed char kslot[64][64];
  __shared__ uint32_t tmask[64][2];
  __shared__ int scan_tmp[NWAVES];
  if (t < 64) tmask[t][0] = tmask[t][1] = 0u;
  __syncthreads();
  for (int m = wave; m < M; m += NWAVES) {
    const float* lg = A.logits + (size_t)m * (E + 1);
    const int e0 = lane, e1 = lane + WAVE;
    float v0 = e0 < E ? __builtin_nontemporal_load(lg + e0) : -INFINITY;
    float v1 = e1 < E ? __builtin_nontemporal_load(lg + e1) : -INFINITY;
    const float mx = wave_max(fmaxf(v0, v1));
    v0 = e0 < E ? __expf(v0 - mx) : 0.f;
    v1 = e1 < E ? __expf(v1 - mx) : 0.f;
    const float s = wave_sum(v0 + v1);
    v0 = e0 < E ? v0 / s : -1.f;
    v1 = e1 < E ? v1 / s : -1.f;
    // rank keys: NaN (from NaN or inf logits, e.g. garbage rows of a CUDA graph capture)
    // ranks lowest, so (key, id) stays a strict order and every row picks exactly K experts
    const float k0 = v0 == v0 ? v0 : -2.f, k1 = v1 == v1 ? v1 : -2.f;
    probs[wave][e0] = k0;
    probs[wave][e1] = k1;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    int r0 = 0, r1 = 0;
    for (int i = 0; i < E; i++) {
      const float p = probs[wave][i];
      r0 += (p > k0) || (p == k0 && i < e0);
      r1 += (p > k1) || (p == k1 && i < e1);
    }
    __builtin_amdgcn_wave_barrier();
    if (e0 < E && r0 < K) {
      wsel[m][r0] = v0;
      kslot[m][e0] = r0;
      atomicOr(&tmask[e0][m / 32], 1u << (m % 32));
    }
    if (e1 < E && r1 < K) {
      wsel[m][r1] = v1;
      kslot[m][e1] = r1;
      atomicOr(&tmask[e1][m / 32], 1u << (m % 32));
    }
  }
  __syncthreads();
  if (t < M) {
    float tsum = 0.f;
    for (int i = 0; i < K; i++) tsum += wsel[t][i];
    for (int i = 0; i < K; i++) A.pair_w[t * PS + i] = A.renorm ? wsel[t][i] / tsum : wsel[t][i];
    A.pair_w[t * PS + SH] = 0.f;
  }
  const uint32_t lo = t < E ? tmask[t][0] : 0u, hi = t < E ? tmask[t][1] : 0u;
  const int c = __popc(lo) + __popc(hi);
  int na, np;
  const int slot = block_excl_scan(c > 0 ? 1 : 0, scan_tmp, &na);
  const int off0 = block_excl_scan(c, scan_tmp, &np);
  if (c > 0) {
    A.act[slot] = t;
    A.off[slot] = off0;
    int o = off0;
    for (uint32_t b = lo; b; b &= b - 1) {
      const int m = __builtin_ctz(b);
      A.pairs[o++] = m * PS + kslot[m][t];
    }
    for (uint32_t b = hi; b; b &= b - 1) {
      const int m = 32 + __builtin_ctz(b);
      A.pairs[o++] = m * PS + kslot[m][t];
    }
  }
  if (t == 0) {
    A.off[na] = np;
    *A.n_act = na;
    *A.counter = 0;
  }
}

// Launch the four MoE kernels for one built shape. The up and down grids cover the
// narrowest workgroup of the weight kinds in use: with a shared expert, the bf16 one
// (4 j, 32 rows per workgroup), else the routed int4 one.
template <int HH, int II>
static void moe_launch(const MoeArgs& A, int nout, int slots, hipStream_t stream, bool mma) {
  static_assert(II % (NT / Tile<0, HH>::TPR / 2) == 0, "up workgroups must tile I");
  static_assert(HH % (NT / Tile<0, II>::TPR) == 0, "down workgroups must tile H");
  if constexpr (!has_shared_shape<HH, II>()) {
    if (mma) {
      static_assert(HH % MMA_GS == 0 && II % MMA_GS == 0, "the WMMA path needs group size 128");
      constexpr int UR = MMA_UP_R, DR = MMA_DN_R, DT = MMA_DN_NTL;
      static_assert(II % (UR * 16) == 0 && HH % (DR * DT * 16) == 0, "WMMA grids must tile");
      static_assert(HH / (DR * DT * 16) <= 256, "one finalize counter per down d block");
      if (A.E % 16 == 0 && A.E <= 64)
        hipLaunchKernelGGL((moe_route_mma_kernel<HH>), dim3(A.E / 16, (A.M + 15) / 16), dim3(NT),
                           0, stream, A);
      else
        hipLaunchKernelGGL((moe_route_kernel<HH>), dim3((nout + 3) / 4), dim3(NT), 0, stream, A);
      hipLaunchKernelGGL((moe_up_mma_kernel<HH, II, UR>), dim3(II / (UR * 16), slots),
                         dim3(HH / MMA_GS * WAVE), 0, stream, A);
      // the fused finalize is one workgroup per d block: a long tail at large M
      const dim3 dn_grid(HH / (DR * DT * 16), slots), dn_block(II / MMA_GS * WAVE);
      if (A.M <= MMA_FIN_MAX_M) {
        hipLaunchKernelGGL((moe_down_mma_kernel<HH, II, DT, DR, true>), dn_grid, dn_block, 0,
                           stream, A);
      } else {
        hipLaunchKernelGGL((moe_down_mma_kernel<HH, II, DT, DR, false>), dn_grid, dn_block, 0,
                           stream, A);
        hipLaunchKernelGGL(moe_finalize_kernel, dim3(A.M, (HH + NT - 1) / NT), dim3(NT), 0, stream, A);
      }
      return;
    }
  }
  if constexpr (has_shared_shape<HH, II>()) {
    if (mma) {  // MiniCPM5: routed experts on the matrix cores, the int8 shared expert next to them
      constexpr int UR = MMA_UP_R, DR = MMA_DN_R, DT = MMA_DN_NTL;
      static_assert(HH % MMA_GS == 0 && II % MMA_GS == 0 && II % (UR * 16) == 0 && HH % (DR * DT * 16) == 0,
                    "WMMA grids must tile");
      const int rs = slots - 1;  // without the shared slot
      hipLaunchKernelGGL((moe_route_kernel<HH>), dim3((nout + 3) / 4), dim3(NT), 0, stream, A);
      hipLaunchKernelGGL((moe_up_mma_kernel<HH, II, UR>), dim3(II / (UR * 16), rs), dim3(HH / MMA_GS * WAVE), 0, stream, A);
      hipLaunchKernelGGL((moe_shared_up_kernel<HH, II>), dim3(II / 8), dim3(NT), 0, stream, A);
      hipLaunchKernelGGL((moe_down_mma_kernel<HH, II, DT, DR, false>), dim3(HH / (DR * DT * 16), rs),
                         dim3(II / MMA_GS * WAVE), 0, stream, A);
      hipLaunchKernelGGL((moe_shared_down_kernel<HH, II>), dim3(HH / 64), dim3(NT), 0, stream, A);
      hipLaunchKernelGGL(moe_finalize_kernel, dim3(A.M, (HH + NT - 1) / NT), dim3(NT), 0, stream, A);
      return;
    }
  }
  hipLaunchKernelGGL((moe_route_kernel<HH>), dim3((nout + 3) / 4), dim3(NT), 0, stream, A);
  // up: 16 j per block for int4, 8 for int8, 4 for bf16 -> I / 4 blocks at most
  const int up_y = A.skind == 2 ? II / 4 : A.skind ? II / 8 : II / (NT / Tile<0, HH>::TPR / 2);
  hipLaunchKernelGGL((moe_up_kernel<HH, II>), dim3(slots, up_y), dim3(NT), 0, stream, A);
  // down: 128 rows per block for int4, 64 for int8, 32 for bf16 -> H / 32 blocks at most
  const int dn_y = A.skind == 2 ? HH / 32 : A.skind ? HH / 64 : HH / (NT / Tile<0, II>::TPR);
  hipLaunchKernelGGL((moe_down_kernel<HH, II>), dim3(slots, dn_y), dim3(NT), 0, stream, A);
  hipLaunchKernelGGL(moe_finalize_kernel, dim3(A.M, (HH + NT - 1) / NT), dim3(NT), 0, stream, A);
}

static at::Tensor& route_counter(const at::Device& dev) {
  static at::Tensor c[16];
  const int i = dev.index() < 0 ? 0 : dev.index();
  // [0]: moe_route; [1 + d block]: the fused finalize of moe_down_mma
  if (!c[i].defined()) c[i] = at::zeros({1 + 256}, at::TensorOptions().device(dev).dtype(at::kInt));
  return c[i];
}

at::Tensor moe_fused(const at::Tensor& x, const at::Tensor& wg,
                     const std::optional<at::Tensor>& wsg, const at::Tensor& w13,
                     const at::Tensor& s13, const at::Tensor& w2, const at::Tensor& s2,
                     int64_t group_size, int64_t topk, bool renorm,
                     const std::optional<at::Tensor>& sw13, const std::optional<at::Tensor>& ss13,
                     const std::optional<at::Tensor>& sw2, const std::optional<at::Tensor>& ss2,
                     int64_t shared_kind, const std::optional<at::Tensor>& bias, double scale) {
  TORCH_CHECK(x.dtype() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1);
  const at::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int M = x.size(0), H = x.size(1), E = wg.size(0), I = w2.size(2) * 2;
  const bool qwen4 = H == 2048 && I == 512, mellum = H == 2304 && I == 896;
  TORCH_CHECK(qwen4 || mellum,
              "built for hidden/intermediate 2048/512 (Qwen4) and 2304/896 (Mellum), got ", H,
              "/", I);
  TORCH_CHECK(qwen4 || shared_kind == 0, "a shared expert is built for 2048/512 only");
  TORCH_CHECK(E <= 256 && topk <= TOPK_MAX && M <= 64, "E <= 256, topk <= 16, M <= 64");
  TORCH_CHECK(!bias || (qwen4 && bias->numel() == E && bias->dtype() == at::kFloat && bias->is_contiguous()),
              "the router bias must be fp32 [E], for 2048/512");
  TORCH_CHECK(scale == 1.0 || qwen4, "a routed scale is built for 2048/512 only");
  TORCH_CHECK(group_size >= 32 && group_size % 32 == 0);
  TORCH_CHECK(H % group_size == 0 && I % group_size == 0, "group size must divide H and I");
  TORCH_CHECK(w13.dim() == 3 && w13.size(0) == E && w13.size(1) == 2 * I && w13.size(2) * 2 == H &&
                  w2.dim() == 3 && w2.size(0) == E && w2.size(1) == H && wg.size(1) == H,
              "expert weights must be uint8 [E, 2I, H/2] and [E, H, I/2]");
  auto opts = x.options();
  auto out = at::empty({M, H}, opts);
  if (M == 0) return out;
  auto iopt = opts.dtype(at::kInt), fopt = opts.dtype(at::kFloat);
  auto logits = at::empty({M, E + 1}, fopt);
  auto pair_w = at::empty({M * PS}, fopt);
  auto meta = at::empty({1 + (E + 1) + (E + 2) + M * PS}, iopt);
  auto h = at::empty({M * PS, I}, fopt);
  auto y = at::empty({M * PS, H}, fopt);

  MoeArgs A;
  A.x = u16(x); A.ldx = x.stride(0); A.M = M; A.H = H; A.I = I; A.E = E;
  A.topk = topk; A.renorm = renorm;
  A.bias = bias ? bias->data_ptr<float>() : nullptr; A.rscale = (float)scale;
  A.wg = u16(wg); A.wsg = (shared_kind && wsg) ? u16(*wsg) : nullptr;
  A.w13 = (const uint8_t*)w13.data_ptr(); A.s13 = u16(s13);
  A.w2 = (const uint8_t*)w2.data_ptr(); A.s2 = u16(s2);
  A.GS = group_size; A.s_bf16 = s13.dtype() == at::kBFloat16;
  A.skind = shared_kind; A.sw13 = sw13 ? sw13->data_ptr() : nullptr;
  A.ss13 = ss13 ? ss13->data_ptr<float>() : nullptr;
  A.sw2 = sw2 ? sw2->data_ptr() : nullptr; A.ss2 = ss2 ? ss2->data_ptr<float>() : nullptr;
  A.logits = logits.data_ptr<float>(); A.counter = route_counter(x.device()).data_ptr<int>();
  A.pair_w = pair_w.data_ptr<float>();
  A.n_act = meta.data_ptr<int>(); A.act = A.n_act + 1; A.off = A.act + (E + 1);
  A.pairs = A.off + (E + 2);
  A.h = h.data_ptr<float>(); A.y = y.data_ptr<float>();
  A.out = (uint16_t*)out.data_ptr(); A.ldo = out.stride(0);

  const int nout = E + (A.wsg ? 1 : 0);
  const int slots = std::min(E, M * (int)topk) + (shared_kind ? 1 : 0);
  if (qwen4) {
    // KOSKEN_MOE_MMA_MIN_M: the plain kernels below this many tokens (to compare the two paths)
    const char* mm = std::getenv("KOSKEN_MOE_MMA_MIN_M");
    const bool mma = bias && shared_kind == 1 && group_size == MMA_GS && M >= (mm && *mm ? std::atoi(mm) : MMA_MIN_M);
    at::Tensor hsh;
    if (mma) { hsh = at::empty({M * PS, I}, fopt); A.hsh = hsh.data_ptr<float>(); }
    moe_launch<2048, 512>(A, nout, slots, stream, mma);
  } else {
    // WMMA expert kernels (weights read once per active expert) for group size 128
    moe_launch<2304, 896>(A, nout, slots, stream, group_size == MMA_GS);
  }
  return out;
}

// ================================================================ hyper-connection
//
// hc_norm : grid (M, HC): combine (optional) + grouped Gemma RMSNorm -> state, xn.
// hc_down : grid over pairs of rows of Wdi: xn . Wdi^T -> lowrank (bf16), injection (bf16).
// hc_up   : grid over blocks of 16 d: SiLU(lowrank / HC) . Wup^T -> gate; gated mean -> block_input.

__global__ __launch_bounds__(NT) void hc_norm_kernel(
    const uint16_t* __restrict__ res, int ldr, const uint16_t* __restrict__ blk, int ldb,
    const uint16_t* __restrict__ inj, int ldi, const uint16_t* __restrict__ nw, int w_shared,
    float eps, int HC, int D, uint16_t* __restrict__ state, uint16_t* __restrict__ xn) {
  __shared__ float red[NWAVES];
  const int m = blockIdx.x, s = blockIdx.y, t = threadIdx.x, wave = t / WAVE, lane = t % WAVE;
  const int HCD = HC * D;
  const float injv = blk ? 2.f * sigmoid_f(bf2f(inj[(size_t)m * ldi + s]) / HC) : 0.f;
  // D = 2048: 8 elements per thread
  float v[8];
  const int k = t * 8;
  {
    float r[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(res + (size_t)m * ldr + s * D + k), r);
    if (blk) {
      float b[8];
      unpack_bf16x8(*reinterpret_cast<const uint4*>(blk + (size_t)m * ldb + k), b);
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = rbf(r[i] + b[i] * injv);
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) v[i] = r[i];
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += v[i] * v[i];
  ss = wave_sum(ss);
  if (lane == 0) red[wave] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < NWAVES; w++) tot += red[w];
  const float rr = rsqrtf(tot / D + eps);
  float wf[8];
  unpack_bf16x8(*reinterpret_cast<const uint4*>(nw + (w_shared ? k : s * D + k)), wf);
  uint16_t o1[8], o2[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float y = v[i] * rr;
    y += y * wf[i];
    o1[i] = f2bf(v[i]);
    o2[i] = f2bf(y);
  }
  const size_t base = (size_t)m * HCD + s * D + k;
  if (state) *reinterpret_cast<uint4*>(state + base) = *reinterpret_cast<uint4*>(o1);
  *reinterpret_cast<uint4*>(xn + base) = *reinterpret_cast<uint4*>(o2);
}

#define HD_MT 8  // rows per pass in hc_down

// 2 rows of Wdi per workgroup, 4 waves per row (k quarters of 2048), 8 uint4 per lane.
__global__ __launch_bounds__(NT) void hc_down_kernel(const uint16_t* __restrict__ xn, int M,
                                                     int HCD, const uint16_t* __restrict__ wdi,
                                                     int NR, int R, int HC,
                                                     uint16_t* __restrict__ lowrank,
                                                     uint16_t* __restrict__ injo) {
  __shared__ float part[NWAVES][HD_MT];
  const int t = threadIdx.x, wave = t / WAVE, lane = t % WAVE;
  const int row = blockIdx.x * 2 + wave / 4, qtr = wave % 4;
  const bool ok = row < NR;
  const int KQ = HCD / 4;          // 2048
  const int PL = KQ / 8 / WAVE;    // 8 uint4 per lane
  uint4 wv[8];
  if (ok)
#pragma unroll
    for (int i = 0; i < 8; i++)
      if (i < PL)
        wv[i] = *reinterpret_cast<const uint4*>(wdi + (size_t)row * HCD + qtr * KQ +
                                                (lane + i * WAVE) * 8);
  for (int m0 = 0; m0 < M; m0 += HD_MT) {
    const int mt = min(HD_MT, M - m0);
    float acc[HD_MT];
#pragma unroll
    for (int q = 0; q < HD_MT; q++) acc[q] = 0.f;
    if (ok) {
#pragma unroll
      for (int q = 0; q < HD_MT; q++) {
        if (q < mt) {
          uint4 xv[8];
#pragma unroll
          for (int i = 0; i < 8; i++)
            if (i < PL)
              xv[i] = *reinterpret_cast<const uint4*>(xn + (size_t)(m0 + q) * HCD + qtr * KQ +
                                                      (lane + i * WAVE) * 8);
#pragma unroll
          for (int i = 0; i < 8; i++) {
            if (i < PL) {
              float a[8], b[8];
              unpack_bf16x8(wv[i], a);
              unpack_bf16x8(xv[i], b);
#pragma unroll
              for (int e = 0; e < 8; e++) acc[q] += a[e] * b[e];
            }
          }
        }
      }
    }
#pragma unroll
    for (int q = 0; q < HD_MT; q++)
      if (q < mt) {
        const float s = wave_sum(acc[q]);
        if (lane == 0) part[wave][q] = s;
      }
    __syncthreads();
    if (ok && qtr == 0 && lane < mt) {
      const float s = part[wave][lane] + part[wave + 1][lane] + part[wave + 2][lane] +
                      part[wave + 3][lane];
      const int m = m0 + lane;
      if (row < R) lowrank[(size_t)m * R + row] = f2bf(s);
      else if (row < R + HC && injo) injo[(size_t)m * HC + (row - R)] = f2bf(s);
    }
    __syncthreads();
  }
}

#define HU_D 16   // d values per workgroup
#define HU_MT 8   // rows per pass

// 64 rows of Wup (4 streams x 16 d) per workgroup, 8 rows per wave, 1 uint4 per lane per row.
__global__ __launch_bounds__(NT) void hc_up_kernel(const uint16_t* __restrict__ lowrank, int R,
                                                   const uint16_t* __restrict__ wup,
                                                   const uint16_t* __restrict__ xn, int M, int HC,
                                                   int D, uint16_t* __restrict__ bi) {
  __shared__ float ls[HU_MT][256];
  __shared__ float gs[HU_MT][64];
  const int t = threadIdx.x, wave = t / WAVE, lane = t % WAVE;
  const int d0 = blockIdx.x * HU_D, HCD = HC * D;
  uint4 wv[8];
#pragma unroll
  for (int r = 0; r < 8; r++) {
    const int rr = wave * 8 + r, s = rr / HU_D, j = rr % HU_D;
    wv[r] = *reinterpret_cast<const uint4*>(wup + (size_t)(s * D + d0 + j) * R + lane * 8);
  }
  for (int m0 = 0; m0 < M; m0 += HU_MT) {
    const int mt = min(HU_MT, M - m0);
    __syncthreads();
    for (int i = t; i < mt * R; i += NT) {
      const int q = i / R, j = i % R;
      const float v = bf2f(lowrank[(size_t)(m0 + q) * R + j]) / HC;
      ls[q][j] = rbf(v * sigmoid_f(v));
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 8; r++) {
      float wf[8];
      unpack_bf16x8(wv[r], wf);
#pragma unroll
      for (int q = 0; q < HU_MT; q++) {
        if (q < mt) {
          float s = 0.f;
#pragma unroll
          for (int e = 0; e < 8; e++) s += wf[e] * ls[q][lane * 8 + e];
          s = wave_sum(s);
          if (lane == 0) gs[q][wave * 8 + r] = rbf(s);
        }
      }
    }
    __syncthreads();
    for (int i = t; i < mt * HU_D; i += NT) {
      const int q = i / HU_D, j = i % HU_D, m = m0 + q;
      float acc = 0.f;
      for (int s = 0; s < HC; s++)
        acc += sigmoid_f(gs[q][s * HU_D + j]) * bf2f(xn[(size_t)m * HCD + s * D + d0 + j]);
      bi[(size_t)m * D + d0 + j] = f2bf(acc / HC);
    }
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_mix(
    const at::Tensor& res, const std::optional<at::Tensor>& blk,
    const std::optional<at::Tensor>& inj, const at::Tensor& nw, double eps,
    const at::Tensor& wdi, const at::Tensor& wup, int64_t hc, int64_t R, bool want_inj) {
  TORCH_CHECK(res.dtype() == at::kBFloat16 && res.stride(1) == 1);
  TORCH_CHECK(wdi.is_contiguous() && wup.is_contiguous() && nw.is_contiguous());
  const at::cuda::CUDAGuard guard(res.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int M = res.size(0), HCD = res.size(1), D = HCD / hc, NR = wdi.size(0);
  TORCH_CHECK(D == 2048 && hc == 4 && R == 256, "built for HC 4 x 2048 and rank 256");
  TORCH_CHECK(wup.size(0) == HCD && wup.size(1) == R && wdi.size(1) == HCD);
  TORCH_CHECK(!blk || (inj && blk->stride(1) == 1 && inj->stride(1) == 1));
  auto opts = res.options();
  at::Tensor state = blk ? at::empty({M, HCD}, opts) : at::empty({0}, opts);
  auto xn = at::empty({M, HCD}, opts);
  auto lowrank = at::empty({M, R}, opts);
  at::Tensor injo = want_inj ? at::empty({M, hc}, opts) : at::empty({0}, opts);
  auto bi = at::empty({M, D}, opts);
  if (M == 0) return {state, bi, injo};
  hipLaunchKernelGGL(hc_norm_kernel, dim3(M, hc), dim3(NT), 0, stream, u16(res),
                     (int)res.stride(0), blk ? u16(*blk) : nullptr, blk ? (int)blk->stride(0) : 0,
                     inj ? u16(*inj) : nullptr, inj ? (int)inj->stride(0) : 0, u16(nw),
                     (int)(nw.numel() == D), (float)eps, (int)hc, D,
                     blk ? (uint16_t*)state.data_ptr() : nullptr, (uint16_t*)xn.data_ptr());
  const int rows = want_inj ? (int)(R + hc) : (int)R;
  hipLaunchKernelGGL(hc_down_kernel, dim3((rows + 1) / 2), dim3(NT), 0, stream,
                     (const uint16_t*)xn.data_ptr(), M, HCD, u16(wdi), rows, (int)R, (int)hc,
                     (uint16_t*)lowrank.data_ptr(),
                     want_inj ? (uint16_t*)injo.data_ptr() : nullptr);
  hipLaunchKernelGGL(hc_up_kernel, dim3(D / HU_D), dim3(NT), 0, stream,
                     (const uint16_t*)lowrank.data_ptr(), (int)R, u16(wup),
                     (const uint16_t*)xn.data_ptr(), M, (int)hc, D, (uint16_t*)bi.data_ptr());
  return {state, bi, injo};
}

TORCH_LIBRARY(kosken_rdna4, m) {
  m.def(
      "moe_fused(Tensor x, Tensor wg, Tensor? wsg, Tensor w13, Tensor s13, Tensor w2, "
      "Tensor s2, int group_size, int topk, bool renorm, Tensor? sw13, Tensor? ss13, "
      "Tensor? sw2, Tensor? ss2, int shared_kind, Tensor? bias=None, float scale=1.0) -> Tensor");
  m.def(
      "hc_mix(Tensor res, Tensor? blk, Tensor? inj, Tensor nw, float eps, Tensor wdi, "
      "Tensor wup, int hc, int R, bool want_inj) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(kosken_rdna4, CUDA, m) {
  m.impl("moe_fused", &moe_fused);
  m.impl("hc_mix", &hc_mix);
}
