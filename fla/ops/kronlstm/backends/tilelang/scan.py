# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""The two KronLSTM scans in TileLang: `chunk_kronlstm_fwd_h` and `chunk_kronlstm_bwd_dhu` of `chunk_fwd.py` /
`chunk_bwd.py`, same contracts. Unsplit, the outputs are bitwise those of the Triton scans under their pipelined
configs (`num_stages >= 2`, what the autotuner picks on an H100 at K = V = 128).

One program per (sequence, head) with the whole `[K, V]` fp32 state (gradient) as a register tile, as the Triton
kernels hold it. Every per-chunk tile arrives by TMA two chunks ahead (`T.Pipelined`), the chunk states leave by TMA,
and the dots are the same wgmma k16 chains. Triton's arithmetic order is kept where TileLang's own ops would change it:
exp2 is `ex2.approx.ftz.f32`, the backward's decay and add are one fma, and the three sums over a row or column (the
score `rowsum(pv . v)`, the solve `Tinv x`, the backward's `Tinv^T du`) are inline-CUDA helpers that run Triton's
per-thread fma chains and warp butterflies on the same element sets, reading the wgmma accumulators in place.

Per chunk the forward computes (the backward mirrors it, see `_build_bwd_dhu`)

    S_bf16 -> h[chunk]                       the state at the chunk's start, in the inputs' dtype
    pv = K_up S_bf16                         the score on the decayed state ...
    p  = rowsum(pv . V)                      ... one scalar per row, over all of V
    u  = Tinv (pay - beta* p)                the solve applied
    v_new = u . V
    S  = 2^(gc_last) S + K_tail^T v_new      decay per key dimension, then the rank-BT write

The chain is serial over chunks, so with few (sequence, head) pairs most SMs idle. The V split gives each pair NV
programs, each owning BV = V / NV columns of the state: every matmul, the decay and the write stay within a tile, and
the only coupling is p (and the backward's du), a sum over all V. The NV programs run as one thread-block cluster and
swap their partial row sums every chunk through each other's shared memory; every tile adds the NV partials in tile
order, so all tiles solve with the same u and the result is deterministic. It is not bitwise the unsplit scan (the
row sums are grouped per tile), with the same error against a float64 reference. NV comes from `pick_nv`: a split
only where all clusters are co-resident, and `FLA_KRONLSTM_VSPLIT=0` keeps the unsplit kernels.

Tokens are flat `[n_tokens, H, D]` and every call uses the packed layout (dense inputs get `cu_seqlens = [0, T, 2T, ..]`).
A packed batch's last chunk may run past the token rows, so the host pads them by one chunk; rows past a sequence's end
then hold its neighbour's tokens and are zeroed where they would reach the state. The per-chunk vectors (beta*, pay,
the decay at the chunk's last step) are gathered on the host into `[n_chunks, H, .]` tensors so that they are
prefetched tiles too. Shared memory, unsplit: 180 KB (forward) and 212 KB (backward) per block, which fits an H100 and
not an A100; the backend's verifier checks the device's limit.
"""

import tilelang
import tilelang.language as T
import torch
from tilelang.layout import make_full_bank_swizzled_layout, make_half_bank_swizzled_layout

from fla.ops.kronlstm.backends.tilelang import NUM_STAGES, THREADS, pick_nv

__all__ = ['chunk_kronlstm_bwd_dhu_tilelang', 'chunk_kronlstm_fwd_h_tilelang']

# Triton's arithmetic on TileLang's tiles, as inline CUDA: exp2 is ex2.approx.ftz.f32, and the three row / column sums
# run Triton's per-thread fma chains and warp butterflies on the same element sets. Consumer threads are
# threadIdx.x 128..383 (TileLang's TMA producer warpgroup is 0..127); a wgmma accumulator [64, BV] over the two consumer
# warpgroups holds, per thread, rows r0 = 16 warp + lane / 4 (acc[4j], acc[4j + 1]) and r0 + 8 (acc[4j + 2], acc[4j + 3]),
# columns half BV / 2 + 8j + 2q + {0, 1}, q = lane % 4, j < KRON_NJ = BV / 16.
_SRC_COMMON = r"""
// the 256 consumer threads (TileLang's own consumer barrier, named barrier 3)
__device__ __forceinline__ void kron_consumer_sync() { asm volatile("bar.sync 3, 256;" ::: "memory"); }

__device__ __forceinline__ float kron_ex2_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float kron_bf_lo(unsigned int w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float kron_bf_hi(unsigned int w) { return __uint_as_float(w & 0xffff0000u); }
"""

# v [64, BV] bf16 as 32-bit words: the pair (r, BV / 2 half + 8j + 2q), (r, ... + 1). The wgmma rows r0, r0 + 8 of a warp
# hit 32 distinct banks in both swizzles.
_VWORD_FULL = r"""
// TileLang's full-bank swizzle (BV >= 64): [64, 64] subtiles of 2048 words, 16-byte chunk ^ row % 8
__device__ __forceinline__ unsigned int kron_vword(const unsigned int* vw, int half, int r, int j, int q) {
  const int g = half * KRON_NJ + j;
  return vw[(g >> 3) * 2048 + r * 32 + (((g & 7) ^ (r & 7)) << 2) + q];
}
"""

_VWORD_HALF = r"""
// TileLang's half-bank swizzle (BV = 32): 16 words per row, 16-byte chunk ^ (row / 2) % 4
__device__ __forceinline__ unsigned int kron_vword(const unsigned int* vw, int half, int r, int j, int q) {
  const int g = half * KRON_NJ + j;
  return vw[r * 16 + ((g ^ ((r >> 1) & 3)) << 2) + q];
}
"""

_SRC_SUMS = r"""
// s_r = sum_c acc[r, c] v[r, c] for the rows r0, r0 + 8 of this thread, Triton's order: its lane's chain over the columns
// {8j + 2q, 8j + 2q + 1} (the pair 2q + 1, 2q first), the first consumer warpgroup's half handed to the second, which
// continues it and runs the butterfly over q (lanes ^ 2, ^ 1). Valid in the second warpgroup only.
__device__ __forceinline__ void kron_rowdot(const float* acc, const unsigned int* vw, float* hand, float& s0, float& s1) {
  const int tid = threadIdx.x;
  const int half = (tid >> 7) - 1;
  const int r0 = ((tid & 127) >> 5) * 16 + ((tid & 31) >> 2);
  const int q = tid & 3;
  unsigned int w0[KRON_NJ], w1[KRON_NJ];
  #pragma unroll
  for (int j = 0; j < KRON_NJ; ++j) {
    w0[j] = kron_vword(vw, half, r0, j, q);
    w1[j] = kron_vword(vw, half, r0 + 8, j, q);
  }
  if (half == 0) {
    s0 = __fmaf_rn(acc[0], kron_bf_lo(w0[0]), __fmul_rn(acc[1], kron_bf_hi(w0[0])));
    s1 = __fmaf_rn(acc[2], kron_bf_lo(w1[0]), __fmul_rn(acc[3], kron_bf_hi(w1[0])));
    #pragma unroll
    for (int j = 1; j < KRON_NJ; ++j) {
      s0 = __fmaf_rn(acc[4 * j], kron_bf_lo(w0[j]), s0);
      s0 = __fmaf_rn(acc[4 * j + 1], kron_bf_hi(w0[j]), s0);
      s1 = __fmaf_rn(acc[4 * j + 2], kron_bf_lo(w1[j]), s1);
      s1 = __fmaf_rn(acc[4 * j + 3], kron_bf_hi(w1[j]), s1);
    }
    hand[r0 * 4 + q] = s0;
    hand[(r0 + 8) * 4 + q] = s1;
  }
  kron_consumer_sync();
  if (half == 1) {
    s0 = hand[r0 * 4 + q];
    s1 = hand[(r0 + 8) * 4 + q];
    #pragma unroll
    for (int j = 0; j < KRON_NJ; ++j) {
      s0 = __fmaf_rn(acc[4 * j], kron_bf_lo(w0[j]), s0);
      s0 = __fmaf_rn(acc[4 * j + 1], kron_bf_hi(w0[j]), s0);
      s1 = __fmaf_rn(acc[4 * j + 2], kron_bf_lo(w1[j]), s1);
      s1 = __fmaf_rn(acc[4 * j + 3], kron_bf_hi(w1[j]), s1);
    }
    s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, 2));
    s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, 1));
    s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, 2));
    s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, 1));
  }
}

// u = Tinv x with Triton's 8 lanes per row, each a chain over 8 consecutive columns (column 1 before 0), then the
// butterfly ^ 4, ^ 2, ^ 1. Ti [64, 64] row-major.
__device__ __forceinline__ void kron_solve(const float* Ti, const float* x, float* u) {
  const int t = threadIdx.x - 128;
  const int m = t & 7;
  const float4 xa = *reinterpret_cast<const float4*>(x + 8 * m);
  const float4 xb = *reinterpret_cast<const float4*>(x + 8 * m + 4);
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int r = pass * 32 + (t >> 3);
    const float4 a = *reinterpret_cast<const float4*>(Ti + r * 64 + 8 * m);
    const float4 b = *reinterpret_cast<const float4*>(Ti + r * 64 + 8 * m + 4);
    float s = __fmaf_rn(a.x, xa.x, __fmul_rn(a.y, xa.y));
    s = __fmaf_rn(a.z, xa.z, s);
    s = __fmaf_rn(a.w, xa.w, s);
    s = __fmaf_rn(b.x, xb.x, s);
    s = __fmaf_rn(b.y, xb.y, s);
    s = __fmaf_rn(b.z, xb.z, s);
    s = __fmaf_rn(b.w, xb.w, s);
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 4));
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
    if (m == 0) u[r] = s;
  }
  kron_consumer_sync();
}

// The forward's score and solve: p = rowsum(pv . v), x = pay - beta* p (0 past the sequence's end, nv valid rows),
// u = Tinv x. bp = [beta*; pay] of the chunk.
__device__ __forceinline__ void kron_score_solve(const float* pv, const void* vs, const float* bp, const float* Ti, int nv,
                                                 float* hand, float* x, float* u) {
  const int tid = threadIdx.x;
  float s0, s1;
  kron_rowdot(pv, reinterpret_cast<const unsigned int*>(vs), hand, s0, s1);
  if ((tid >> 7) == 2 && (tid & 3) == 0) {
    const int r0 = ((tid & 127) >> 5) * 16 + ((tid & 31) >> 2);
    x[r0] = r0 < nv ? __fmaf_rn(-bp[r0], s0, bp[64 + r0]) : 0.f;
    x[r0 + 8] = r0 + 8 < nv ? __fmaf_rn(-bp[r0 + 8], s1, bp[64 + r0 + 8]) : 0.f;
  }
  kron_consumer_sync();
  kron_solve(Ti, x, u);
}

// Tinv rows r0, r0 + 8 (r0 = 16 warp + lane / 4) at the columns 32 warpgroup + 8j + 2q + e of this thread, 0 past the
// sequence's end (nv valid rows): ti[2k], ti[2k + 1] for k = 2j + e.
__device__ __forceinline__ void kron_ti_load(float* ti, const float* Tinv0, int row_stride, int nv) {
  const int t = threadIdx.x - 128;
  const int r0 = ((t >> 5) & 3) * 16 + ((t & 31) >> 2);
  const int c0 = (t >> 7) * 32 + 2 * (t & 3);
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int c = c0 + 8 * (k >> 1) + (k & 1);
    ti[2 * k] = r0 < nv ? Tinv0[r0 * row_stride + c] : 0.f;
    ti[2 * k + 1] = r0 + 8 < nv ? Tinv0[(r0 + 8) * row_stride + c] : 0.f;
  }
}

// dr = Tinv^T du: Triton's column sums on its mma layout, per thread fma(Ti[r0], du[r0], Ti[r0 + 8] du[r0 + 8]), the
// butterfly over a warp's rows (lanes ^ 16, ^ 8, ^ 4), then the four warps' partials as (W0 + W2) + (W1 + W3).
__device__ __forceinline__ void kron_dr(const float* ti, const float* du, float* wsum, float* dr) {
  const int t = threadIdx.x - 128;
  const int w = (t >> 5) & 3;
  const int i = (t & 31) >> 2;
  const int r0 = w * 16 + i;
  const int c0 = (t >> 7) * 32 + 2 * (t & 3);
  const float d0 = du[r0];
  const float d1 = du[r0 + 8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float s = __fmaf_rn(ti[2 * k], d0, __fmul_rn(ti[2 * k + 1], d1));
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 16));
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 8));
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 4));
    if (i == 0) wsum[w * 64 + c0 + 8 * (k >> 1) + (k & 1)] = s;
  }
  kron_consumer_sync();
  if (t < 64) dr[t] = __fadd_rn(__fadd_rn(wsum[t], wsum[128 + t]), __fadd_rn(wsum[64 + t], wsum[192 + t]));
  kron_consumer_sync();
}

// The backward's du = rowsum(dv . v) (0 past the sequence's end) and dr = Tinv^T du.
__device__ __forceinline__ void kron_du_dr(const float* dv, const void* vs, const float* ti, int nv, float* hand, float* du,
                                           float* wsum, float* dr) {
  const int tid = threadIdx.x;
  float s0, s1;
  kron_rowdot(dv, reinterpret_cast<const unsigned int*>(vs), hand, s0, s1);
  if ((tid >> 7) == 2 && (tid & 3) == 0) {
    const int r0 = ((tid & 127) >> 5) * 16 + ((tid & 31) >> 2);
    du[r0] = r0 < nv ? s0 : 0.f;
    du[r0 + 8] = r0 + 8 < nv ? s1 : 0.f;
  }
  kron_consumer_sync();
  kron_dr(ti, du, wsum, dr);
}
"""

# The V split's exchange. Each tile's pbuf [2][NV][64] receives the NV partial row sums of a chunk; slot i % 2 holds
# chunk i's, and the barrier of that slot completes once all NV * 256 bytes have landed, so its phase k is chunk
# 2k + slot (parity (i / 2) % 2). A tile reuses a slot two chunks later only after every tile has pushed the chunk in
# between, which each does after it has read the slot.
_SRC_XCHG = r"""
__device__ __forceinline__ unsigned kron_smem_u32(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }

// Called by the 32 threads that hold rows r0, r0 + 8 (second consumer warpgroup, q = 0): push the two partials into
// every tile's pbuf (st.async, complete_tx on that tile's barrier), wait on this tile's barrier, and return the sums
// over the tiles in rank order.
__device__ __forceinline__ void kron_xchg(float& s0, float& s1, int r0, float* pbuf, void* bar_, int i) {
  unsigned long long* bar = reinterpret_cast<unsigned long long*>(bar_);
  const int slot = i & 1;
  const unsigned parity = (i >> 1) & 1;
  unsigned rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const unsigned lbar = kron_smem_u32(&bar[slot]);
  if (r0 == 0)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(lbar), "r"(KRON_NV * 256) : "memory");
  const unsigned a0 = kron_smem_u32(&pbuf[(slot * KRON_NV + rank) * 64 + r0]);
  #pragma unroll
  for (int p = 0; p < KRON_NV; ++p) {
    unsigned ra, rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a0), "r"(p));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(lbar), "r"(p));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                 :: "r"(ra), "f"(s0), "r"(rb) : "memory");
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                 :: "r"(ra + 32), "f"(s1), "r"(rb) : "memory");
  }
  unsigned ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(lbar), "r"(parity) : "memory");
  const float* b = pbuf + slot * KRON_NV * 64;
  float t0 = b[r0], t1 = b[r0 + 8];
  #pragma unroll
  for (int p = 1; p < KRON_NV; ++p) {
    t0 = __fadd_rn(t0, b[p * 64 + r0]);
    t1 = __fadd_rn(t1, b[p * 64 + r0 + 8]);
  }
  s0 = t0;
  s1 = t1;
}

__device__ __forceinline__ void kron_score_solve_x(const float* pv, const void* vs, const float* bp, const float* Ti, int nv,
                                                   float* hand, float* x, float* u, float* pbuf, void* bar, int i) {
  const int tid = threadIdx.x;
  float s0, s1;
  kron_rowdot(pv, reinterpret_cast<const unsigned int*>(vs), hand, s0, s1);
  if ((tid >> 7) == 2 && (tid & 3) == 0) {
    const int r0 = ((tid & 127) >> 5) * 16 + ((tid & 31) >> 2);
    kron_xchg(s0, s1, r0, pbuf, bar, i);
    x[r0] = r0 < nv ? __fmaf_rn(-bp[r0], s0, bp[64 + r0]) : 0.f;
    x[r0 + 8] = r0 + 8 < nv ? __fmaf_rn(-bp[r0 + 8], s1, bp[64 + r0 + 8]) : 0.f;
  }
  kron_consumer_sync();
  kron_solve(Ti, x, u);
}

__device__ __forceinline__ void kron_du_dr_x(const float* dv, const void* vs, const float* ti, int nv, float* hand, float* du,
                                             float* wsum, float* dr, float* pbuf, void* bar, int i) {
  const int tid = threadIdx.x;
  float s0, s1;
  kron_rowdot(dv, reinterpret_cast<const unsigned int*>(vs), hand, s0, s1);
  if ((tid >> 7) == 2 && (tid & 3) == 0) {
    const int r0 = ((tid & 127) >> 5) * 16 + ((tid & 31) >> 2);
    kron_xchg(s0, s1, r0, pbuf, bar, i);
    du[r0] = r0 < nv ? s0 : 0.f;
    du[r0 + 8] = r0 + 8 < nv ? s1 : 0.f;
  }
  kron_consumer_sync();
  kron_dr(ti, du, wsum, dr);
}
"""


def _exact_src(BV, NV):
    assert BV in (32, 64, 128), BV
    defs = f'\n#define KRON_NJ {BV // 16}\n#define KRON_NV {NV}\n'
    return _SRC_COMMON + defs + (_VWORD_HALF if BV == 32 else _VWORD_FULL) + _SRC_SUMS + (_SRC_XCHG if NV > 1 else '')


def _v_layout(buf, BV):
    return make_half_bank_swizzled_layout(buf) if BV == 32 else make_full_bank_swizzled_layout(buf)


_DENSE_LAYOUTS = {}


def _dense_layout(B, T_, BT, device):
    key = (B, T_, BT, device)
    if key not in _DENSE_LAYOUTS:
        NT = (T_ + BT - 1) // BT
        cu = torch.arange(0, B + 1, device=device, dtype=torch.int32) * T_
        off = torch.arange(0, B + 1, device=device, dtype=torch.int32) * NT
        _DENSE_LAYOUTS[key] = (cu, off, B * NT)
    return _DENSE_LAYOUTS[key]


def _token_rows(B, T_, pad):
    """`[B, T, H, .]` to `[B T (+ pad), H, .]`, contiguous."""
    def flat(x):
        x = x.reshape(B * T_, *x.shape[2:])
        return torch.nn.functional.pad(x, (0,) * (2 * (x.dim() - 1)) + (0, pad)).contiguous() if pad else x.contiguous()
    return flat


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
                            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: False})
def _build_fwd_h(H, K, V, NV, BT, in_dtype, USE_INITIAL_STATE: bool, STORE_FINAL_STATE: bool, IS_DENSE: bool):
    threads, num_stages = THREADS, NUM_STAGES
    acc = 'float32'
    BV = V // NV
    n_tokens, n_seq_plus_one, n_chunks, n_h0, n_ht = T.dynamic('n_tokens, n_seq_plus_one, n_chunks, n_h0, n_ht')
    n_seqs = n_seq_plus_one - 1
    src = _exact_src(BV, NV)

    @T.prim_func
    def kronlstm_fwd_h_tl(
        k_up: T.Tensor((n_tokens, H, K), in_dtype),
        k_tail: T.Tensor((n_tokens, H, K), in_dtype),
        v: T.Tensor((n_tokens, H, V), in_dtype),
        gc_last: T.Tensor((n_chunks, H, K), acc),
        Tinv: T.Tensor((n_tokens, H, BT), acc),
        bp: T.Tensor((n_chunks, H, 2, BT), acc),         # beta* and pay, per chunk
        h0: T.Tensor((n_h0, H, K, V), acc),
        cu_seqlens: T.Tensor((n_seq_plus_one,), 'int32'),
        chunk_offsets: T.Tensor((n_seq_plus_one,), 'int32'),
        h: T.Tensor((n_chunks, H, K, V), in_dtype),
        v_new: T.Tensor((n_tokens, H, V), in_dtype),
        u: T.Tensor((n_tokens, H), acc),
        ht: T.Tensor((n_ht, H, K, V), acc),
    ):
        # the NV tiles of a (sequence, head) are neighbours along x: one cluster
        with T.Kernel(n_seqs * NV, H, threads=threads, cluster_dims=(NV, 1, 1) if NV > 1 else None) as (i_nv, i_h):
            T.import_source(src)
            i_n = i_nv // NV
            i_v = i_nv % NV
            v0 = i_v * BV
            bos = cu_seqlens[i_n]
            eos = cu_seqlens[i_n + 1]
            boh = chunk_offsets[i_n]
            n_ch = chunk_offsets[i_n + 1] - boh

            b_h = T.alloc_fragment((K, BV), acc)
            h_shared = T.alloc_shared((K, BV), in_dtype)
            kup_shared = T.alloc_shared((BT, K), in_dtype)
            ktail_shared = T.alloc_shared((BT, K), in_dtype)
            v_shared = T.alloc_shared((BT, BV), in_dtype)
            uv_shared = T.alloc_shared((BT, BV), in_dtype)
            Ti_shared = T.alloc_shared((BT, BT), acc)
            pv_frag = T.alloc_fragment((BT, BV), acc)
            hand_s = T.alloc_shared((BT * 4,), acc)
            x_s = T.alloc_shared((BT,), acc)
            u_shared = T.alloc_shared((BT,), acc)
            bp_shared = T.alloc_shared((2, BT), acc)
            gl_shared = T.alloc_shared((K,), acc)
            T.annotate_layout({v_shared: _v_layout(v_shared, BV)})
            if NV > 1:
                pbuf = T.alloc_shared((2 * NV * BT,), acc)
                xbar = T.alloc_cluster_barrier([1, 1])
                # every tile's barriers are initialised before a peer's first push lands on them
                T.cluster_sync()

            if USE_INITIAL_STATE:
                for k_idx, vv in T.Parallel(K, BV):
                    b_h[k_idx, vv] = T.ieee_add(h0[i_n, i_h, k_idx, v0 + vv], T.float32(0.0))
            else:
                T.clear(b_h)

            for i_t in T.Pipelined(n_ch, num_stages=num_stages):
                t0 = bos + i_t * BT
                T.copy(b_h, h_shared)
                T.copy(h_shared, h[boh + i_t, i_h, 0:K, v0:v0 + BV])
                T.copy(k_up[t0:t0 + BT, i_h, 0:K], kup_shared)
                T.copy(k_tail[t0:t0 + BT, i_h, 0:K], ktail_shared)
                T.copy(v[t0:t0 + BT, i_h, v0:v0 + BV], v_shared)
                T.copy(Tinv[t0:t0 + BT, i_h, 0:BT], Ti_shared)
                T.copy(bp[boh + i_t, i_h, 0:2, 0:BT], bp_shared)
                T.copy(gc_last[boh + i_t, i_h, 0:K], gl_shared)
                # the score on the decayed state
                T.gemm(kup_shared, h_shared, pv_frag, clear_accum=True)
                # p = rowsum(pv . v) (over all tiles when split), x = pay - beta* p, u = Tinv x, in Triton's order
                if NV > 1:
                    T.call_extern('handle', 'kron_score_solve_x', pv_frag.data, T.address_of(v_shared[0, 0]),
                                  T.address_of(bp_shared[0, 0]), T.address_of(Ti_shared[0, 0]), eos - t0,
                                  T.address_of(hand_s[0]), T.address_of(x_s[0]), T.address_of(u_shared[0]),
                                  T.address_of(pbuf[0]), T.address_of(xbar[0]), i_t)
                else:
                    T.call_extern('handle', 'kron_score_solve', pv_frag.data, T.address_of(v_shared[0, 0]),
                                  T.address_of(bp_shared[0, 0]), T.address_of(Ti_shared[0, 0]), eos - t0,
                                  T.address_of(hand_s[0]), T.address_of(x_s[0]), T.address_of(u_shared[0]))
                if IS_DENSE and NV == 1:
                    T.copy(u_shared, u[t0:t0 + BT, i_h])
                else:
                    for r in T.Parallel(BT):
                        if i_v == 0 and t0 + r < eos:
                            u[t0 + r, i_h] = u_shared[r]
                for r, c in T.Parallel(BT, BV):
                    if t0 + r < eos:
                        uv_shared[r, c] = T.Cast(in_dtype, T.ieee_mul(u_shared[r], T.Cast(acc, v_shared[r, c])))
                    else:
                        uv_shared[r, c] = T.Cast(in_dtype, 0.0)
                if IS_DENSE:
                    T.copy(uv_shared, v_new[t0:t0 + BT, i_h, v0:v0 + BV])
                else:
                    for r, c in T.Parallel(BT, BV):
                        if t0 + r < eos:
                            v_new[t0 + r, i_h, v0 + c] = uv_shared[r, c]
                # decay by 2^gc at the chunk's last step, then the write
                for k_idx, vv in T.Parallel(K, BV):
                    b_h[k_idx, vv] = T.ieee_mul(b_h[k_idx, vv], T.call_extern(acc, 'kron_ex2_ftz', gl_shared[k_idx]))
                T.gemm(ktail_shared, uv_shared, b_h, transpose_A=True)

            if STORE_FINAL_STATE:
                for k_idx, vv in T.Parallel(K, BV):
                    ht[i_n, i_h, k_idx, v0 + vv] = b_h[k_idx, vv]

    return kronlstm_fwd_h_tl


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
                            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: False})
def _build_bwd_dhu(H, K, V, NV, BT, in_dtype, USE_INITIAL_STATE: bool, USE_FINAL_STATE_GRADIENT: bool, IS_DENSE: bool):
    threads, num_stages = THREADS, NUM_STAGES
    acc = 'float32'
    BV = V // NV
    n_tokens, n_seq_plus_one, n_chunks, n_dh0, n_dht = T.dynamic('n_tokens, n_seq_plus_one, n_chunks, n_dh0, n_dht')
    n_seqs = n_seq_plus_one - 1
    src = _exact_src(BV, NV)

    @T.prim_func
    def kronlstm_bwd_dhu_tl(
        q_up: T.Tensor((n_tokens, H, K), in_dtype),
        k_up: T.Tensor((n_tokens, H, K), in_dtype),
        k_tail: T.Tensor((n_tokens, H, K), in_dtype),
        v: T.Tensor((n_tokens, H, V), in_dtype),
        do: T.Tensor((n_tokens, H, V), in_dtype),
        dv_intra: T.Tensor((n_tokens, H, V), in_dtype),
        gc_last: T.Tensor((n_chunks, H, K), acc),
        Tinv: T.Tensor((n_tokens, H, BT), acc),
        bsc: T.Tensor((n_chunks, H, BT), acc),
        dht: T.Tensor((n_dht, H, K, V), acc),
        cu_seqlens: T.Tensor((n_seq_plus_one,), 'int32'),
        chunk_offsets: T.Tensor((n_seq_plus_one,), 'int32'),
        scale: T.float32,
        dh: T.Tensor((n_chunks, H, K, V), in_dtype),
        dv_new: T.Tensor((n_tokens, H, V), in_dtype),
        dr: T.Tensor((n_tokens, H), acc),
        dh0: T.Tensor((n_dh0, H, K, V), acc),
    ):
        with T.Kernel(n_seqs * NV, H, threads=threads, cluster_dims=(NV, 1, 1) if NV > 1 else None) as (i_nv, i_h):
            T.import_source(src)
            i_n = i_nv // NV
            i_v = i_nv % NV
            v0 = i_v * BV
            bos = cu_seqlens[i_n]
            eos = cu_seqlens[i_n + 1]
            boh = chunk_offsets[i_n]
            n_ch = chunk_offsets[i_n + 1] - boh

            b_dh = T.alloc_fragment((K, BV), acc)
            t_frag = T.alloc_fragment((K, BV), acc)
            dh_shared = T.alloc_shared((K, BV), in_dtype)
            ktail_shared = T.alloc_shared((BT, K), in_dtype)
            qup_shared = T.alloc_shared((BT, K), in_dtype)
            kup_shared = T.alloc_shared((BT, K), in_dtype)
            do_shared = T.alloc_shared((BT, BV), in_dtype)
            vt_shared = T.alloc_shared((BT, BV), in_dtype)          # dv_new on its way out, then (dp . v)
            dv_frag = T.alloc_fragment((BT, BV), acc)
            dvi_frag = T.alloc_fragment((BT, BV), in_dtype)
            v_shared = T.alloc_shared((BT, BV), in_dtype)
            ti_l = T.alloc_local((16,), acc)
            hand_s = T.alloc_shared((BT * 4,), acc)
            w_s = T.alloc_shared((4 * BT,), acc)
            du_s = T.alloc_shared((BT,), acc)
            dr_s = T.alloc_shared((BT,), acc)
            bs_shared = T.alloc_shared((BT,), acc)
            gl_shared = T.alloc_shared((K,), acc)
            T.annotate_layout({v_shared: _v_layout(v_shared, BV)})
            if NV > 1:
                pbuf = T.alloc_shared((2 * NV * BT,), acc)
                xbar = T.alloc_cluster_barrier([1, 1])
                T.cluster_sync()

            if USE_FINAL_STATE_GRADIENT:
                for k_idx, vv in T.Parallel(K, BV):
                    b_dh[k_idx, vv] = T.ieee_add(dht[i_n, i_h, k_idx, v0 + vv], T.float32(0.0))
            else:
                T.clear(b_dh)

            for i_r in T.Pipelined(n_ch, num_stages=num_stages):
                i_t = n_ch - 1 - i_r
                t0 = bos + i_t * BT
                T.copy(b_dh, dh_shared)
                T.copy(dh_shared, dh[boh + i_t, i_h, 0:K, v0:v0 + BV])
                T.copy(k_tail[t0:t0 + BT, i_h, 0:K], ktail_shared)
                T.copy(q_up[t0:t0 + BT, i_h, 0:K], qup_shared)
                T.copy(k_up[t0:t0 + BT, i_h, 0:K], kup_shared)
                T.copy(do[t0:t0 + BT, i_h, v0:v0 + BV], do_shared)
                T.copy(bsc[boh + i_t, i_h, 0:BT], bs_shared)
                T.copy(gc_last[boh + i_t, i_h, 0:K], gl_shared)
                T.copy(v[t0:t0 + BT, i_h, v0:v0 + BV], v_shared)
                T.copy(dv_intra[t0:t0 + BT, i_h, v0:v0 + BV], dvi_frag)
                T.call_extern('handle', 'kron_ti_load', T.address_of(ti_l[0]), T.address_of(Tinv[t0, i_h, 0]), H * BT,
                              eos - t0)
                if t0 + BT > eos:
                    for r, c in T.Parallel(BT, BV):
                        if t0 + r >= eos:
                            do_shared[r, c] = T.Cast(in_dtype, 0.0)
                # dv_new = K_tail dS_{n+1} + dv_intra
                T.gemm(ktail_shared, dh_shared, dv_frag, clear_accum=True)
                for r, c in T.Parallel(BT, BV):
                    dv_frag[r, c] = T.ieee_add(dv_frag[r, c], T.Cast(acc, dvi_frag[r, c]))
                for r, c in T.Parallel(BT, BV):
                    vt_shared[r, c] = T.Cast(in_dtype, dv_frag[r, c])
                if IS_DENSE:
                    T.copy(vt_shared, dv_new[t0:t0 + BT, i_h, v0:v0 + BV])
                else:
                    for r, c in T.Parallel(BT, BV):
                        if t0 + r < eos:
                            dv_new[t0 + r, i_h, v0 + c] = vt_shared[r, c]
                # du = rowsum(dv . v) (over all tiles when split), dr = Tinv^T du, in Triton's order
                if NV > 1:
                    T.call_extern('handle', 'kron_du_dr_x', dv_frag.data, T.address_of(v_shared[0, 0]),
                                  T.address_of(ti_l[0]), eos - t0, T.address_of(hand_s[0]), T.address_of(du_s[0]),
                                  T.address_of(w_s[0]), T.address_of(dr_s[0]), T.address_of(pbuf[0]),
                                  T.address_of(xbar[0]), i_r)
                else:
                    T.call_extern('handle', 'kron_du_dr', dv_frag.data, T.address_of(v_shared[0, 0]),
                                  T.address_of(ti_l[0]), eos - t0, T.address_of(hand_s[0]), T.address_of(du_s[0]),
                                  T.address_of(w_s[0]), T.address_of(dr_s[0]))
                if IS_DENSE and NV == 1:
                    T.copy(dr_s, dr[t0:t0 + BT, i_h])
                else:
                    for r in T.Parallel(BT):
                        if i_v == 0 and t0 + r < eos:
                            dr[t0 + r, i_h] = dr_s[r]
                # (dp . v) = ((0 - beta*) dr) . v, zero past the sequence's end
                for r, c in T.Parallel(BT, BV):
                    if t0 + r < eos:
                        vt_shared[r, c] = T.Cast(in_dtype, T.ieee_mul(
                            T.ieee_mul(T.ieee_sub(T.float32(0.0), bs_shared[r]), dr_s[r]), T.Cast(acc, v_shared[r, c])))
                    else:
                        vt_shared[r, c] = T.Cast(in_dtype, 0.0)
                # dS_n = D dS_{n+1} + (scale Q_up^T do + K_up^T (dp . v)), the bracket as Triton's dots combine
                T.gemm(qup_shared, do_shared, t_frag, transpose_A=True, clear_accum=True)
                for k_idx, vv in T.Parallel(K, BV):
                    t_frag[k_idx, vv] = T.ieee_mul(t_frag[k_idx, vv], scale)
                T.gemm(kup_shared, vt_shared, t_frag, transpose_A=True)
                # the decay and the add are one fma, as Triton contracts them
                for k_idx, vv in T.Parallel(K, BV):
                    b_dh[k_idx, vv] = T.ieee_fmaf(b_dh[k_idx, vv], T.call_extern(acc, 'kron_ex2_ftz', gl_shared[k_idx]),
                                                  t_frag[k_idx, vv])

            if USE_INITIAL_STATE:
                for k_idx, vv in T.Parallel(K, BV):
                    dh0[i_n, i_h, k_idx, v0 + vv] = b_dh[k_idx, vv]

    return kronlstm_bwd_dhu_tl


_ARANGE = {}


def _arange(n, device):
    key = (n, device)
    if key not in _ARANGE:
        _ARANGE[key] = torch.arange(n, device=device)
    return _ARANGE[key]


def _chunk_rows(B, T_, BT, n_chunks, cu, chunk_indices, dev):
    """First and last token row of every chunk in the flat layout."""
    if chunk_indices is None:
        first = _arange(n_chunks, dev) * BT
        if T_ % BT == 0:
            return first, first + BT - 1
        idx = torch.stack([_arange(n_chunks, dev) // (n_chunks // B), _arange(n_chunks, dev) % (n_chunks // B)], -1)
    else:
        idx = chunk_indices.to(torch.int64)
    first = cu[idx[:, 0]].to(torch.int64) + idx[:, 1] * BT
    return first, torch.minimum(first + BT, cu[idx[:, 0] + 1].to(torch.int64)) - 1


def _per_chunk(x, first, BT, dense):
    """[rows, H, ...] -> [n_chunks, H, ..., BT]: the chunk's rows of a per-token vector."""
    if dense:
        y = x.view(-1, BT, *x.shape[1:])
    else:
        y = x[first[:, None] + _arange(BT, x.device)[None, :]]
    return y.permute(0, *range(2, y.dim()), 1).contiguous()


def chunk_kronlstm_fwd_h_tilelang(k_up, k_tail, v, gc, Tinv, bs, pay, initial_state, output_final_state, chunk_size,
                                  cu_seqlens=None, chunk_indices=None, chunk_offsets=None):
    """`chunk_kronlstm_fwd_h` in TileLang: returns `(h, v_new, u, ht)` with the same shapes and dtypes."""
    B, T_, H, K = k_up.shape
    V = v.shape[-1]
    BT = chunk_size
    dev = k_up.device
    if cu_seqlens is None:
        cu, off, n_chunks = _dense_layout(B, T_, BT, dev)
    else:
        cu, off = cu_seqlens.to(torch.int32).contiguous(), chunk_offsets.to(torch.int32).contiguous()
        n_chunks = len(chunk_indices)
    N = cu.shape[0] - 1
    in_dtype = str(k_up.dtype).split('.')[-1]
    dense = cu_seqlens is None and T_ % BT == 0      # whole tiles: v_new and u leave through TMA stores
    pad = 0 if dense else BT                          # otherwise a sequence's last chunk may run past the token rows
    flat = _token_rows(B, T_, pad)
    h0 = initial_state.float().contiguous() if initial_state is not None else \
        torch.empty((1, H, K, V), dtype=torch.float32, device=dev)
    ht = torch.empty((N if output_final_state else 1, H, K, V), dtype=torch.float32, device=dev)
    h = torch.empty((n_chunks, H, K, V), dtype=k_up.dtype, device=dev)
    v_new = torch.empty((B * T_ + pad, H, V), dtype=v.dtype, device=dev)
    u = torch.empty((B * T_ + pad, H), dtype=torch.float32, device=dev)
    first, last = _chunk_rows(B, T_, BT, n_chunks, cu, chunk_indices if cu_seqlens is not None else None, dev)
    gc_last = gc.reshape(B * T_, H, K).index_select(0, last).contiguous()
    bp = _per_chunk(torch.stack([flat(bs), flat(pay)], -1), first, BT, dense)        # [n_chunks, H, 2, BT]
    kernel = _build_fwd_h(H, K, V, pick_nv(N * H, V, dev), BT, in_dtype, initial_state is not None, output_final_state,
                          dense)
    kernel(flat(k_up), flat(k_tail), flat(v), gc_last, flat(Tinv), bp, h0, cu, off, h, v_new, u, ht)
    h = h.view(1, n_chunks, H, K, V) if cu_seqlens is not None else h.view(B, n_chunks // B, H, K, V)
    return h, v_new[:B * T_].view(B, T_, H, V), u[:B * T_].view(B, T_, H), ht if output_final_state else None


def chunk_kronlstm_bwd_dhu_tilelang(q_up, k_up, k_tail, v, gc, Tinv, bs, do, dv_intra, dht, has_h0, scale, chunk_size,
                                    cu_seqlens=None, chunk_indices=None, chunk_offsets=None):
    """`chunk_kronlstm_bwd_dhu` in TileLang: returns `(dh, dh0, dv_new, dr)` with the same shapes and dtypes."""
    B, T_, H, K = k_up.shape
    V = v.shape[-1]
    BT = chunk_size
    dev = k_up.device
    if cu_seqlens is None:
        cu, off, n_chunks = _dense_layout(B, T_, BT, dev)
    else:
        cu, off = cu_seqlens.to(torch.int32).contiguous(), chunk_offsets.to(torch.int32).contiguous()
        n_chunks = len(chunk_indices)
    N = cu.shape[0] - 1
    in_dtype = str(k_up.dtype).split('.')[-1]
    dense = cu_seqlens is None and T_ % BT == 0
    pad = 0 if dense else BT
    flat = _token_rows(B, T_, pad)
    first, last = _chunk_rows(B, T_, BT, n_chunks, cu, chunk_indices if cu_seqlens is not None else None, dev)
    gc_last = gc.reshape(B * T_, H, K).index_select(0, last).contiguous()                  # [n_chunks, H, K]
    bsc = _per_chunk(flat(bs), first, BT, dense)                                           # [n_chunks, H, BT]
    dht_t = dht.float().contiguous() if dht is not None else torch.empty((1, H, K, V), dtype=torch.float32, device=dev)
    dh0 = torch.empty((N if has_h0 else 1, H, K, V), dtype=torch.float32, device=dev)
    dh = torch.empty((n_chunks, H, K, V), dtype=k_up.dtype, device=dev)
    dv_new = torch.empty((B * T_ + pad, H, V), dtype=do.dtype, device=dev)
    dr = torch.empty((B * T_ + pad, H), dtype=torch.float32, device=dev)
    kernel = _build_bwd_dhu(H, K, V, pick_nv(N * H, V, dev), BT, in_dtype, has_h0, dht is not None, dense)
    kernel(flat(q_up), flat(k_up), flat(k_tail), flat(v), flat(do), flat(dv_intra), gc_last, flat(Tinv), bsc, dht_t,
           cu, off, float(scale), dh, dv_new, dr, dh0)
    dh = dh.view(1, n_chunks, H, K, V) if cu_seqlens is not None else dh.view(B, n_chunks // B, H, K, V)
    return dh, dh0 if has_h0 else None, dv_new[:B * T_].view(B, T_, H, V), dr[:B * T_].view(B, T_, H)
