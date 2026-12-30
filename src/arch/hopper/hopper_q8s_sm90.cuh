#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_q8s_sm90.cuh
// Native Hopper (sm_90a) Physical-Roofline Split-Q8S (`Q8_0` Exact Lossless Planar Layout) Kernels:
//
// Layout (`K % 128 == 0`, <= 255 B alignment padding vs raw Q8_0, 100.000% bit-exact lossless):
//   - `[0 .. N*K - 1]`       : contiguous `int8_t qs[N][K]` (128B row stride, 16B/TMA Swizzle128B ready)
//   - `[al256(N*K) .. end]`  : contiguous `__half d[N][K/32]` (coalesced 64B/warp GEMV & LDG.64 WGMMA loads)
//
// Kernels:
//   1. `k_hopper_q8s_gemv_pdl_sm90<M_TILE>` (`M = 1..4`):
//        - 128 threads (4 warps = 4 output rows/CTA -> 1,024 CTAs on N=4096 = 7.76 waves on 132 SMs, 0 atomics!)
//        - In-CTA K_CHUNK=4096 L2->SMEM Q8_1 quantizer (4 iterations, ~40 ns, ZERO extra quantize launch!)
//        - 1-ahead software-pipelined 128-bit `ld.global.nc.L1::no_allocate.L2::256B.v4.u32` (32-64 KB/SM in flight)
//        - `__dp4a` + `hop_s32_to_f32_exact22` + `HopperOutSeg4` + Hopper PDL (`pdl_wait`/`pdl_launch_dependents`)
//   2. `k_hopper_q8s_exact_fp32_gemv_sm90`:
//        - Exact FP32 reference/fallback kernel reading Q8S `qs` + `d` with zero activation quantization
//   3. `k_hopper_q8s_quant_x_t_pdl_sm90` + `k_hopper_q8s_wgmma_sm90<BN, USE_SPLITK>` +
//      `k_hopper_q8s_splitk_reduce_pdl_sm90` (`M = 5..128`, or arbitrary M via m_tiles):
//        - ZERO strip unpack, ZERO 8.25 GB HBM write/read (`1.00x` HBM3 weight bytes!)
//        - `W[64, 128] x X_q[BN, 128]^T` using `wgmma.m64n{8,16,32,64,128}k32.s32.s8.s8` + TMA 2D `Swizzle128B`
//        - Exact Block-32 scaling via `hop_s32_to_f32_exact22` + double-buffered `iacc` overlap (`BN <= 64`)
//        - Wave-aware Split-K (`S=1..4`) + dead-SMEM transposed `float4` coalesced epilogue + Hopper PDL!
//   4. `k_hopper_unpack_q8s_strip_e4m3_sm90` (`M >= 129` Prefill):
//        - Coalesced 2x `uint4` (`L1::no_allocate.L2::256B`) Q8S -> Block-128 E4M3 strip for 128x256 V2 QGMMA!
//
// Strict compiler discipline: 0 B lmem/stack/spills across every single instantiation!

#include <cstddef>
#include <cstdint>

#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_policy.h"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"
#include "gpu/arch_policy.cuh"

namespace vx::arch::hopper {

inline constexpr size_t hop_q8s_align256(size_t n) {
  return (n + 255ull) & ~size_t(255ull);
}

inline constexpr size_t hop_q8s_d_offset(int nrows, int ncols) {
  return hop_q8s_align256(static_cast<size_t>(nrows) * static_cast<size_t>(ncols));
}

inline constexpr size_t hop_q8s_total_bytes(int nrows, int ncols) {
  return hop_q8s_d_offset(nrows, ncols) +
         static_cast<size_t>(nrows) * static_cast<size_t>(ncols >> 5) * sizeof(uint16_t);
}

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Streaming 128-bit weight load: bypasses L1 allocation (preserves L1 for activations) and
// prefetches 256B lines into H100/H200 L2 cache.
__device__ __forceinline__ uint4 hop_ld_nc_l1na_l2_256b_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint4 v;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
#else
  return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ int32_t hop_dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(static_cast<int32_t>(a), static_cast<int32_t>(b), c);
#else
  int32_t sum = c;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int8_t sa = static_cast<int8_t>((a >> (i * 8)) & 0xFFu);
    const int8_t sb = static_cast<int8_t>((b >> (i * 8)) & 0xFFu);
    sum += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
  }
  return sum;
#endif
}

__device__ __forceinline__ uint32_t hop_pack_s8x4_from_f32(float f0, float f1, float f2, float f3, float inv) {
  const int32_t q0 = max(-127, min(127, __float2int_rn(f0 * inv)));
  const int32_t q1 = max(-127, min(127, __float2int_rn(f1 * inv)));
  const int32_t q2 = max(-127, min(127, __float2int_rn(f2 * inv)));
  const int32_t q3 = max(-127, min(127, __float2int_rn(f3 * inv)));
  return (static_cast<uint32_t>(q0) & 0xFFu) |
         ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
         ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
         ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

__device__ __forceinline__ uint32_t hop_q8s_i8x4_to_e4m3x4(uint32_t w, float scale_q) {
  const float q0 = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * scale_q;
  const float q1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * scale_q;
  const float q2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * scale_q;
  const float q3 = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * scale_q;
  const uint16_t lo = vx::gpu::cvt_f32x2_to_e4m3x2_u16(q0, q1);
  const uint16_t hi = vx::gpu::cvt_f32x2_to_e4m3x2_u16(q2, q3);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void hop_q8s_store_outseg4_scalar(
    const HopperOutSeg4& out_segs, int row, int m, float val, bool accumulate) {
  int sg = 0, sb = 0;
  if (out_segs.nseg > 1 && row >= out_segs.end_row[0]) {
    sg = 1; sb = out_segs.end_row[0];
    if (out_segs.nseg > 2 && row >= out_segs.end_row[1]) {
      sg = 2; sb = out_segs.end_row[1];
      if (out_segs.nseg > 3 && row >= out_segs.end_row[2]) {
        sg = 3; sb = out_segs.end_row[2];
      }
    }
  }
  float* ys = out_segs.y[0];
  int ldy = out_segs.ldy[0];
  float sc = out_segs.scale[0];
  if (sg == 1)      { ys = out_segs.y[1]; ldy = out_segs.ldy[1]; sc = out_segs.scale[1]; }
  else if (sg == 2) { ys = out_segs.y[2]; ldy = out_segs.ldy[2]; sc = out_segs.scale[2]; }
  else if (sg == 3) { ys = out_segs.y[3]; ldy = out_segs.ldy[3]; sc = out_segs.scale[3]; }
  float* dst = ys + static_cast<size_t>(m) * static_cast<size_t>(ldy) + (row - sb);
  const float scaled = val * sc;
  *dst = accumulate ? (*dst + scaled) : scaled;
}

// =================================================================================================
// 1. Pillar 2: Native Hopper sm_90a Q8S Decode GEMV (`M = 1..4`, 1-Ahead Streaming L2::256B + PDL)
//    - 128 threads = 4 warps = 4 output rows/CTA (`N=4096` -> `1,024` CTAs = `7.76` waves on 132 SMs!)
//    - In-CTA K_CHUNK=4096 L2->SMEM Q8_1 quantizer: ZERO extra quantize kernel launch, ZERO scratch!
//    - Static SMEM: M=1 -> 4.6 KiB (up to 16 CTAs/SM), M=4 -> 18.5 KiB (up to 8 CTAs/SM), 0 B spill!
// =================================================================================================
template <int M_TILE>
__global__ void __launch_bounds__(128, 4) k_hopper_q8s_gemv_pdl_sm90(
    const int8_t* __restrict__ w_qs,
    const __half* __restrict__ w_d,
    int N,
    int K,
    const float* CX_PDL_RESTRICT x_f32,
    int ldx,
    int M_valid,
    HopperOutSeg4 out_segs,
    bool accumulate) {
  static_assert(M_TILE >= 1 && M_TILE <= 4, "M_TILE must be in [1, 4]");
  constexpr int kChunkElems = 4096;
  constexpr int kChunkBlks32 = kChunkElems >> 5;   // 128
  constexpr int kChunkU4 = kChunkElems >> 4;       // 256 uint4s

  __shared__ alignas(16) uint4 s_xq[M_TILE][kChunkU4];      // M_TILE * 4 KiB
  __shared__ alignas(16) float s_xd[M_TILE][kChunkBlks32];  // M_TILE * 512 B

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31
  const int row = (static_cast<int>(blockIdx.x) << 2) + warp;
  const bool row_ok = (row < N);

  const int8_t* const qs_row = row_ok ? (w_qs + static_cast<size_t>(row) * static_cast<size_t>(K)) : nullptr;
  const __half* const d_row = row_ok ? (w_d + static_cast<size_t>(row) * static_cast<size_t>(K >> 5)) : nullptr;

  float acc[M_TILE];
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

  // Wait for preceding producer kernel (RMSNorm / SwiGLU / FlashAttn) before reading x_f32.
  pdl_wait();

  const int q_grp = tid >> 2;  // 0..31 (32 blocks of 32 elems quantized per pass by 128 threads)
  const int q_l4 = tid & 3;    // 0..3  (8 floats = 2x float4 per lane)
  const unsigned q_mask4 = 0xFu << ((lane & 28));
  const bool x_vec4 = ((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u);

  for (int k_chunk = 0; k_chunk < K; k_chunk += kChunkElems) {
    const int chunk_len = min(kChunkElems, K - k_chunk);
    const int chunk_blks = chunk_len >> 5;  // <= 128

    // Step A: All 128 threads cooperatively quantize X[0..M_valid-1, k_chunk .. k_chunk+chunk_len) -> SMEM Q8_1!
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      if (m < M_valid) {
        const float* xm = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(ldx) + k_chunk;
        uint2* dst_u2 = reinterpret_cast<uint2*>(s_xq[m]);
        for (int b = q_grp; b < chunk_blks; b += 32) {
          const int col = (b << 5) + (q_l4 << 3);
          float4 f0, f1;
          if (x_vec4) {
            f0 = *reinterpret_cast<const float4*>(xm + col);
            f1 = *reinterpret_cast<const float4*>(xm + col + 4);
          } else {
            f0 = make_float4(xm[col + 0], xm[col + 1], xm[col + 2], xm[col + 3]);
            f1 = make_float4(xm[col + 4], xm[col + 5], xm[col + 6], xm[col + 7]);
          }
          float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
          amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
          amax = fmaxf(amax, __shfl_xor_sync(q_mask4, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(q_mask4, amax, 2));
          const float inv = (amax > 1e-30f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
          const float sc = (amax > 1e-30f && isfinite(amax)) ? (amax * (1.0f / 127.0f)) : 0.0f;
          uint2 q2;
          q2.x = hop_pack_s8x4_from_f32(f0.x, f0.y, f0.z, f0.w, inv);
          q2.y = hop_pack_s8x4_from_f32(f1.x, f1.y, f1.z, f1.w, inv);
          dst_u2[(b << 2) + q_l4] = q2;
          if (q_l4 == 0) s_xd[m][b] = sc;
        }
      }
    }
    __syncthreads();

    // Step B: 1-ahead software-pipelined HBM3 streaming GEMV (512 B/warp/step = 4 exact 128B sectors!).
    // Each lane owns 16 int8 weights (half a 32-elem Q8_0 block): lanes (2j, 2j+1) share block `b = step*16 + (lane>>1)`.
    if (row_ok) {
      const int n_steps = chunk_len >> 9;  // chunk_len / 512 (exact when K % 512 == 0; tail handled below)
      const int tail_off = n_steps << 9;
      const int lane_b = lane >> 1;        // 0..15
      const int lane_byte = lane << 4;     // 0..496

      if (n_steps > 0) {
        uint4 w_cur = hop_ld_nc_l1na_l2_256b_u4(qs_row + k_chunk + lane_byte);
        float d_cur = __half2float(__ldg(d_row + (k_chunk >> 5) + lane_b));

        for (int st = 0; st < n_steps; ++st) {
          uint4 w_nxt{};
          float d_nxt = 0.0f;
          if (st + 1 < n_steps) {
            const int nxt_k = k_chunk + ((st + 1) << 9);
            w_nxt = hop_ld_nc_l1na_l2_256b_u4(qs_row + nxt_k + lane_byte);
            d_nxt = __half2float(__ldg(d_row + (nxt_k >> 5) + lane_b));
          }
          const int x_u4_idx = (st << 5) + lane;
          const int b_loc = (st << 4) + lane_b;
#pragma unroll
          for (int m = 0; m < M_TILE; ++m) {
            if (m < M_valid) {
              const uint4 xv = s_xq[m][x_u4_idx];
              int32_t dot = hop_dp4a_s8(w_cur.x, xv.x, 0);
              dot = hop_dp4a_s8(w_cur.y, xv.y, dot);
              dot = hop_dp4a_s8(w_cur.z, xv.z, dot);
              dot = hop_dp4a_s8(w_cur.w, xv.w, dot);
              acc[m] = fmaf(hop_s32_to_f32_exact22(dot), d_cur * s_xd[m][b_loc], acc[m]);
            }
          }
          w_cur = w_nxt;
          d_cur = d_nxt;
        }
      }

      // Tail for K not a multiple of 512 (K is always a multiple of 128 -> tail is 128, 256, or 384 elems)
      if (tail_off < chunk_len) {
        const int tail_bytes = chunk_len - tail_off;
        if (lane_byte < tail_bytes) {
          const uint4 w_t = hop_ld_nc_l1na_l2_256b_u4(qs_row + k_chunk + tail_off + lane_byte);
          const float d_t = __half2float(__ldg(d_row + ((k_chunk + tail_off) >> 5) + lane_b));
          const int x_u4_idx = (tail_off >> 4) + lane;
          const int b_loc = (tail_off >> 5) + lane_b;
#pragma unroll
          for (int m = 0; m < M_TILE; ++m) {
            if (m < M_valid) {
              const uint4 xv = s_xq[m][x_u4_idx];
              int32_t dot = hop_dp4a_s8(w_t.x, xv.x, 0);
              dot = hop_dp4a_s8(w_t.y, xv.y, dot);
              dot = hop_dp4a_s8(w_t.z, xv.z, dot);
              dot = hop_dp4a_s8(w_t.w, xv.w, dot);
              acc[m] = fmaf(hop_s32_to_f32_exact22(dot), d_t * s_xd[m][b_loc], acc[m]);
            }
          }
        }
      }
    }
    if (k_chunk + kChunkElems < K) {
      __syncthreads();
    }
  }

  if (row_ok) {
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      if (m < M_valid) {
        float sum = acc[m];
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
          sum += __shfl_xor_sync(0xFFFFFFFFu, sum, sh);
        }
        if (lane == 0) {
          hop_q8s_store_outseg4_scalar(out_segs, row, m, sum, accumulate);
        }
      }
    }
  }
  pdl_launch_dependents();
}

// Exact FP32 reference / fallback GEMV for Q8S weights (zero activation quantization, any M >= 1, any N >= 1).
template <int = 0>
__global__ void __launch_bounds__(128, 4) k_hopper_q8s_exact_fp32_gemv_sm90(
    const int8_t* __restrict__ w_qs,
    const __half* __restrict__ w_d,
    int N,
    int K,
    const float* CX_PDL_RESTRICT x_f32,
    int ldx,
    int M,
    HopperOutSeg4 out_segs,
    bool accumulate) {
  pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = (static_cast<int>(blockIdx.x) << 2) + warp;
  const int m = static_cast<int>(blockIdx.y);
  if (row >= N || m >= M) {
    pdl_launch_dependents();
    return;
  }

  const int8_t* const qs_row = w_qs + static_cast<size_t>(row) * static_cast<size_t>(K);
  const __half* const d_row = w_d + static_cast<size_t>(row) * static_cast<size_t>(K >> 5);
  const float* const xm = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(ldx);
  const int nb32 = K >> 5;

  float acc = 0.0f;
  for (int b = 0; b < nb32; ++b) {
    const float d = __half2float(__ldg(d_row + b));
    const int k = (b << 5) + lane;
    const float w = static_cast<float>(__ldg(qs_row + k)) * d;
    acc = fmaf(w, xm[k], acc);
  }
#pragma unroll
  for (int sh = 16; sh > 0; sh >>= 1) {
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, sh);
  }
  if (lane == 0) {
    hop_q8s_store_outseg4_scalar(out_segs, row, m, acc, accumulate);
  }
  pdl_launch_dependents();
}

// =================================================================================================
// 2. Pillar 3: Zero-Strip Direct Q8S INT8 WGMMA (`M = 5..128` or multi-tile `M`) + TMA 2D + Split-K + PDL
//    - Step 1: `k_hopper_q8s_quant_x_t_pdl_sm90` quantizes X[M, K] ->
//        * `x_q[m_tiles * BN, K]` (int8, 0-padded rows for m >= M, TMA 2D Swizzle128B ready)
//        * `x_d_t[m_tiles, K/32, BN]` (FP32 transposed per m_tile, 16B-aligned rows for 1D TMA bulk!)
//    - Step 2: `k_hopper_q8s_wgmma_sm90<BN, USE_SPLITK>` computes `W[64, K] x X_q[BN, K]^T` directly
//        from Q8S `qs[N][K]` via TMA 2D (`1.00x` HBM3 weight bytes, ZERO strip unpack!)
//    - Step 3 (only when n_splits > 1): `k_hopper_q8s_splitk_reduce_pdl_sm90` deterministic L2 reduce!
// =================================================================================================
template <int = 0>
__global__ void __launch_bounds__(256, 4) k_hopper_q8s_quant_x_t_pdl_sm90(
    const float* CX_PDL_RESTRICT x_f32,
    int ldx,
    int M,
    int K,
    int BN,
    int m_padded,
    int8_t* CX_PDL_RESTRICT x_q,
    float* CX_PDL_RESTRICT x_d_t) {
  pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int grp4 = tid >> 2;   // 0..63 (64 blocks of 32 elems per CTA!)
  const int l4 = tid & 3;      // 0..3  (8 floats = 2x float4 per lane)
  const unsigned mask4 = 0xFu << ((tid & 28));
  const int nb32 = K >> 5;
  const int total_jobs = m_padded * nb32;
  const bool x_vec4 = ((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u);

  for (int job = static_cast<int>(blockIdx.x) * 64 + grp4; job < total_jobs;
       job += static_cast<int>(gridDim.x) * 64) {
    const int m = job / nb32;
    const int b = job - m * nb32;
    const int m_tile = m / BN;
    const int m_loc = m - m_tile * BN;
    const size_t xq_off = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(b << 5) + (l4 << 3);
    const size_t xd_off = (static_cast<size_t>(m_tile) * static_cast<size_t>(nb32) + static_cast<size_t>(b)) *
                              static_cast<size_t>(BN) +
                          static_cast<size_t>(m_loc);

    if (m >= M) {
      *reinterpret_cast<uint2*>(x_q + xq_off) = make_uint2(0u, 0u);
      if (l4 == 0) x_d_t[xd_off] = 0.0f;
      continue;
    }

    const float* xm = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(ldx) + (b << 5) + (l4 << 3);
    float4 f0, f1;
    if (x_vec4) {
      f0 = *reinterpret_cast<const float4*>(xm);
      f1 = *reinterpret_cast<const float4*>(xm + 4);
    } else {
      f0 = make_float4(xm[0], xm[1], xm[2], xm[3]);
      f1 = make_float4(xm[4], xm[5], xm[6], xm[7]);
    }
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
    const float inv = (amax > 1e-30f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    const float sc = (amax > 1e-30f && isfinite(amax)) ? (amax * (1.0f / 127.0f)) : 0.0f;
    uint2 q2;
    q2.x = hop_pack_s8x4_from_f32(f0.x, f0.y, f0.z, f0.w, inv);
    q2.y = hop_pack_s8x4_from_f32(f1.x, f1.y, f1.z, f1.w, inv);
    *reinterpret_cast<uint2*>(x_q + xq_off) = q2;
    if (l4 == 0) x_d_t[xd_off] = sc;
  }
  pdl_launch_dependents();
}

// Compile-time WGMMA dispatch helper for `m64n{BN}k32.s32.s8.s8` (`BN in {8, 16, 32, 64, 128}`).
template <int BN>
__device__ __forceinline__ void hop_q8s_wgmma_s8_dispatch(
    int32_t (&iacc)[BN / 2], uint64_t da, uint64_t db) {
  if constexpr (BN == 8)        wgmma_m64n8k32_s32_s8_ss<0>(iacc, da, db);
  else if constexpr (BN == 16)  wgmma_m64n16k32_s32_s8_ss<0>(iacc, da, db);
  else if constexpr (BN == 32)  wgmma_m64n32k32_s32_s8_ss<0>(iacc, da, db);
  else if constexpr (BN == 64)  wgmma_m64n64k32_s32_s8_ss<0>(iacc, da, db);
  else if constexpr (BN == 128) wgmma_m64n128k32_s32_s8_ss<0>(iacc, da, db);
}

template <int BN>
__device__ __forceinline__ void hop_q8s_fence_s32_dispatch(int32_t (&iacc)[BN / 2]) {
  if constexpr (BN == 8)        warpgroup_fence_s32x4(iacc);
  else if constexpr (BN == 16)  warpgroup_fence_s32x8(iacc);
  else if constexpr (BN == 32)  warpgroup_fence_s32x16(iacc);
  else if constexpr (BN == 64)  warpgroup_fence_s32x32(iacc);
  else if constexpr (BN == 128) warpgroup_fence_s32x64(iacc);
}

template <int BN, bool USE_SPLITK>
__global__ void __launch_bounds__(256, (BN <= 64) ? 2 : 1) k_hopper_q8s_wgmma_sm90(
    const __grid_constant__ HopperTensorMap tmap_w,
    const __grid_constant__ HopperTensorMap tmap_x,
    const __half* __restrict__ w_d,
    const float* CX_PDL_RESTRICT x_d_t,
    int M,
    int N,
    int K,
    int n_splits,
    float* CX_PDL_RESTRICT d_part,
    HopperOutSeg4 out_segs,
    bool accumulate) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  static_assert(BN == 8 || BN == 16 || BN == 32 || BN == 64 || BN == 128, "BN must be 8, 16, 32, 64, or 128");
  constexpr int kStages = 4;
  constexpr int kRegs = BN / 2;           // 4, 8, 16, 32, 64
  constexpr int kSubTiles = BN / 8;       // 1, 2, 4, 8, 16
  constexpr uint32_t kWBytes = 64u * 128u;
  constexpr uint32_t kXBytes = static_cast<uint32_t>(BN) * 128u;
  constexpr uint32_t kDxBytes = 4u * static_cast<uint32_t>(BN) * static_cast<uint32_t>(sizeof(float));
  constexpr uint32_t kStageTxBytes = kWBytes + kXBytes + kDxBytes;

  // Epilogue transposed staging reuses dead `W` + `X` SMEM (`BN * 68 * 4 B` <= `32 KiB + 4*BN*128 B` always!).
  struct alignas(1024) Q8sWgmmaSmem {
    union {
      struct {
        alignas(1024) int8_t W[kStages][64 * 128];  // 32 KiB
        alignas(1024) int8_t X[kStages][BN * 128];  // 4..64 KiB
      } pipe;
      alignas(16) float ep[BN][68];                 // 2.1..34.8 KiB (stride 68 = 0 bank conflicts!)
    } data;
    alignas(16) float dx[kStages][4][BN];           // 0.5..8 KiB (separate from ep!)
    alignas(8)  uint64_t full_bar[kStages];
    alignas(8)  uint64_t empty_bar[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  Q8sWgmmaSmem& sm = *reinterpret_cast<Q8sWgmmaSmem*>(raw_smem);

  const int n0 = static_cast<int>(blockIdx.x) << 6;
  const int m_tile = static_cast<int>(blockIdx.y);
  const int m0 = m_tile * BN;
  const int sp = USE_SPLITK ? static_cast<int>(blockIdx.z) : 0;
  if (n0 >= N || m0 >= M) {
    pdl_launch_dependents();
    return;
  }

  const int nb128 = K >> 7;
  const int nb32 = K >> 5;
  int blk_beg = 0;
  int blk_end = nb128;
  if constexpr (USE_SPLITK) {
    const int blks_per_sp = (nb128 + n_splits - 1) / n_splits;
    blk_beg = sp * blks_per_sp;
    blk_end = min(nb128, blk_beg + blks_per_sp);
  }
  const int n_blks = blk_end - blk_beg;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;      // 0 = Consumer, 1 = TMA Producer
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (n_blks <= 0) {
    if constexpr (USE_SPLITK) {
      const int m_valid = min(BN, M - m0);
      const int n_valid = min(64, N - n0);
      const int total = m_valid * n_valid;
      float* part_base = d_part + (static_cast<size_t>(sp) * static_cast<size_t>(M) + static_cast<size_t>(m0)) *
                                      static_cast<size_t>(N) +
                         static_cast<size_t>(n0);
      for (int idx = tid; idx < total; idx += 256) {
        const int ml = idx / n_valid;
        const int nl = idx - ml * n_valid;
        part_base[static_cast<size_t>(ml) * static_cast<size_t>(N) + nl] = 0.0f;
      }
    }
    pdl_launch_dependents();
    return;
  }

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.full_bar[s], 1u);
      mbarrier_init(&sm.empty_bar[s], 4u);  // 4 elected consumer warps
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  pdl_wait();

  if (wg == 1) {
    // ---- WG1: Single-Thread TMA 2D (W + X) + TMA 1D (dx) Producer ----
    if (warp == 0 && elect_one_sync()) {
      const float* dx_tile_base = x_d_t + static_cast<size_t>(m_tile) * static_cast<size_t>(nb32) * static_cast<size_t>(BN);
      uint32_t empty_ph_mask = 0u;
#pragma unroll 1
      for (int it = 0; it < n_blks; ++it) {
        const int st = it & 3;
        if (it >= kStages) {
          mbarrier_wait_parity(&sm.empty_bar[st], (empty_ph_mask >> st) & 1u);
          empty_ph_mask ^= (1u << st);
        }
        const int blk = blk_beg + it;
        mbarrier_arrive_expect_tx(&sm.full_bar[st], kStageTxBytes);
        tma_load_2d(sm.data.pipe.W[st], &tmap_w, blk << 7, n0, &sm.full_bar[st]);
        tma_load_2d(sm.data.pipe.X[st], &tmap_x, blk << 7, m0, &sm.full_bar[st]);
        tma_cp_async_bulk_1d(
            sm.dx[st],
            dx_tile_base + static_cast<size_t>(blk << 2) * static_cast<size_t>(BN),
            kDxBytes,
            &sm.full_bar[st]);
      }
    }
    return;
  }

  // ---- WG0: INT8 WGMMA Consumer (`W[64, 128] x X_q[BN, 128]^T`, Exact Block-32 Scaling) ----
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;
  const int gn0 = n0 + r0;
  const int gn1 = n0 + r1;

  const uint64_t dw0_base = make_gmma_desc_sw128(sm.data.pipe.W[0], 1024u, 16u);
  const uint64_t dx0_base = make_gmma_desc_sw128(sm.data.pipe.X[0], 1024u, 16u);
  const __half* const wd_row0 = (gn0 < N) ? (w_d + static_cast<size_t>(gn0) * static_cast<size_t>(nb32)) : nullptr;
  const __half* const wd_row1 = (gn1 < N) ? (w_d + static_cast<size_t>(gn1) * static_cast<size_t>(nb32)) : nullptr;

  float facc[kRegs];
#pragma unroll
  for (int i = 0; i < kRegs; ++i) facc[i] = 0.0f;

  auto promote_sb = [&](int st, int sb, float dw_a, float dw_b, int32_t (&ia)[kRegs]) {
    const float* dxs = sm.dx[st][sb];
#pragma unroll
    for (int i = 0; i < kSubTiles; ++i) {
      const int c0 = (i << 3) + (t4 << 1);
      const float dx0 = dxs[c0];
      const float dx1 = dxs[c0 + 1];
      facc[4 * i + 0] = fmaf(hop_s32_to_f32_exact22(ia[4 * i + 0]), dw_a * dx0, facc[4 * i + 0]);
      facc[4 * i + 1] = fmaf(hop_s32_to_f32_exact22(ia[4 * i + 1]), dw_a * dx1, facc[4 * i + 1]);
      facc[4 * i + 2] = fmaf(hop_s32_to_f32_exact22(ia[4 * i + 2]), dw_b * dx0, facc[4 * i + 2]);
      facc[4 * i + 3] = fmaf(hop_s32_to_f32_exact22(ia[4 * i + 3]), dw_b * dx1, facc[4 * i + 3]);
    }
  };

  uint32_t full_ph_mask = 0u;
#pragma unroll 1
  for (int it = 0; it < n_blks; ++it) {
    const int st = it & 3;
    const int blk = blk_beg + it;
    const int sb_base = blk << 2;

    // Load 4 consecutive __half weight scales per row via single coalesced LDG.64 (`uint2`)!
    union { uint2 u2; __half2 h2[2]; } w0_u{}, w1_u{};
    if (wd_row0) w0_u.u2 = __ldg(reinterpret_cast<const uint2*>(wd_row0 + sb_base));
    if (wd_row1) w1_u.u2 = __ldg(reinterpret_cast<const uint2*>(wd_row1 + sb_base));
    const float2 d0a = __half22float2(w0_u.h2[0]);
    const float2 d0b = __half22float2(w0_u.h2[1]);
    const float2 d1a = __half22float2(w1_u.h2[0]);
    const float2 d1b = __half22float2(w1_u.h2[1]);

    mbarrier_wait_parity(&sm.full_bar[st], (full_ph_mask >> st) & 1u);
    full_ph_mask ^= (1u << st);

    const uint32_t st_u = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, st, 0));
    const uint64_t da = dw0_base + (static_cast<uint64_t>(st_u) * (kWBytes >> 4));
    const uint64_t db = dx0_base + (static_cast<uint64_t>(st_u) * (kXBytes >> 4));

    if constexpr (BN <= 64) {
      // Double-buffered `iacc0`/`iacc1`: overlaps WGMMA(sb+1) with Block-32 FP32 promotion of sb!
      int32_t iacc0[kRegs];
      int32_t iacc1[kRegs];

      wgmma_fence();
      hop_q8s_wgmma_s8_dispatch<BN>(iacc0, da + 0ull, db + 0ull);
      wgmma_commit_group();
      hop_q8s_wgmma_s8_dispatch<BN>(iacc1, da + 2ull, db + 2ull);
      wgmma_commit_group();
      wgmma_wait_group<1>();
      __syncwarp();
      hop_q8s_fence_s32_dispatch<BN>(iacc0);
      promote_sb(st, 0, d0a.x, d1a.x, iacc0);

      wgmma_fence();
      hop_q8s_wgmma_s8_dispatch<BN>(iacc0, da + 4ull, db + 4ull);
      wgmma_commit_group();
      wgmma_wait_group<1>();
      __syncwarp();
      hop_q8s_fence_s32_dispatch<BN>(iacc1);
      promote_sb(st, 1, d0a.y, d1a.y, iacc1);

      wgmma_fence();
      hop_q8s_wgmma_s8_dispatch<BN>(iacc1, da + 6ull, db + 6ull);
      wgmma_commit_group();
      wgmma_wait_group<1>();
      __syncwarp();
      hop_q8s_fence_s32_dispatch<BN>(iacc0);
      promote_sb(st, 2, d0b.x, d1b.x, iacc0);

      wgmma_wait_group<0>();
      __syncwarp();
      hop_q8s_fence_s32_dispatch<BN>(iacc1);
      promote_sb(st, 3, d0b.y, d1b.y, iacc1);

      // Signal TMA producer ONLY after all 4 promotions read sm.dx[st] (so sm.dx[st] is never overwritten early!).
      if (elect_one_sync()) mbarrier_arrive(&sm.empty_bar[st]);
    } else {
      // BN == 128: single `iacc[64]` keeps total regs <= 192 -> 0 B spill!
      int32_t iacc[kRegs];
      const float dw0_arr[4] = {d0a.x, d0a.y, d0b.x, d0b.y};
      const float dw1_arr[4] = {d1a.x, d1a.y, d1b.x, d1b.y};
#pragma unroll
      for (int sb = 0; sb < 4; ++sb) {
        wgmma_fence();
        hop_q8s_wgmma_s8_dispatch<BN>(iacc, da + static_cast<uint64_t>(sb << 1), db + static_cast<uint64_t>(sb << 1));
        wgmma_commit_group();
        wgmma_wait_group<0>();
        __syncwarp();
        hop_q8s_fence_s32_dispatch<BN>(iacc);
        promote_sb(st, sb, dw0_arr[sb], dw1_arr[sb], iacc);
      }
      if (elect_one_sync()) mbarrier_arrive(&sm.empty_bar[st]);
    }
  }

  // ---- Transposed Dead-SMEM Coalesced Epilogue (`WG0`-only barrier `bar.sync 1, 128`) ----
  // Wait for WG0 warps to finish reading pipe SMEM before reusing `sm.data.ep`.
  asm volatile("bar.sync 1, 128;\n" ::: "memory");

#pragma unroll
  for (int i = 0; i < kSubTiles; ++i) {
    const int c0 = (i << 3) + (t4 << 1);
    sm.data.ep[c0 + 0][r0] = facc[4 * i + 0];
    sm.data.ep[c0 + 1][r0] = facc[4 * i + 1];
    sm.data.ep[c0 + 0][r1] = facc[4 * i + 2];
    sm.data.ep[c0 + 1][r1] = facc[4 * i + 3];
  }
  asm volatile("bar.sync 1, 128;\n" ::: "memory");

  const int m_valid = min(BN, M - m0);
  const int n_valid = min(64, N - n0);

  if constexpr (USE_SPLITK) {
    float* const part_base =
        d_part + (static_cast<size_t>(sp) * static_cast<size_t>(M) + static_cast<size_t>(m0)) *
                     static_cast<size_t>(N) +
        static_cast<size_t>(n0);
    const bool vec4_ok = ((n_valid & 3) == 0) && ((N & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(part_base) & 15u) == 0u);
    if (vec4_ok) {
      const int n4 = n_valid >> 2;
      const int total4 = m_valid * n4;
      for (int idx = wtid; idx < total4; idx += 128) {
        const int ml = idx / n4;
        const int c4 = (idx - ml * n4) << 2;
        const float4 v = *reinterpret_cast<const float4*>(&sm.data.ep[ml][c4]);
        *reinterpret_cast<float4*>(part_base + static_cast<size_t>(ml) * static_cast<size_t>(N) + c4) = v;
      }
    } else {
      const int total = m_valid * n_valid;
      for (int idx = wtid; idx < total; idx += 128) {
        const int ml = idx / n_valid;
        const int nl = idx - ml * n_valid;
        part_base[static_cast<size_t>(ml) * static_cast<size_t>(N) + nl] = sm.data.ep[ml][nl];
      }
    }
  } else {
    // Direct coalesced HopperOutSeg4 write (zero Split-K buffer traffic!).
    int single_seg = -1;
    int seg_row_base = 0;
    const int n_end = n0 + n_valid;
    if (out_segs.nseg <= 1) {
      single_seg = 0; seg_row_base = 0;
    } else if (n0 >= 0 && n_end <= out_segs.end_row[0]) {
      single_seg = 0; seg_row_base = 0;
    } else if (n0 >= out_segs.end_row[0] && n_end <= out_segs.end_row[1]) {
      single_seg = 1; seg_row_base = out_segs.end_row[0];
    } else if (out_segs.nseg > 2 && n0 >= out_segs.end_row[1] && n_end <= out_segs.end_row[2]) {
      single_seg = 2; seg_row_base = out_segs.end_row[1];
    } else if (out_segs.nseg > 3 && n0 >= out_segs.end_row[2] && n_end <= out_segs.end_row[3]) {
      single_seg = 3; seg_row_base = out_segs.end_row[2];
    }

    if (single_seg >= 0) {
      float* y_seg = out_segs.y[0];
      int ldy = out_segs.ldy[0];
      float sc = out_segs.scale[0];
      if (single_seg == 1)      { y_seg = out_segs.y[1]; ldy = out_segs.ldy[1]; sc = out_segs.scale[1]; }
      else if (single_seg == 2) { y_seg = out_segs.y[2]; ldy = out_segs.ldy[2]; sc = out_segs.scale[2]; }
      else if (single_seg == 3) { y_seg = out_segs.y[3]; ldy = out_segs.ldy[3]; sc = out_segs.scale[3]; }
      const int col_base = n0 - seg_row_base;
      const bool vec4_ok = ((n_valid & 3) == 0) && ((col_base & 3) == 0) && ((ldy & 3) == 0) &&
                           ((reinterpret_cast<uintptr_t>(y_seg) & 15u) == 0u);
      if (vec4_ok) {
        const int n4 = n_valid >> 2;
        const int total4 = m_valid * n4;
        for (int idx = wtid; idx < total4; idx += 128) {
          const int ml = idx / n4;
          const int c4 = (idx - ml * n4) << 2;
          const float4 v = *reinterpret_cast<const float4*>(&sm.data.ep[ml][c4]);
          float4* dst = reinterpret_cast<float4*>(
              y_seg + static_cast<size_t>(m0 + ml) * static_cast<size_t>(ldy) + col_base + c4);
          if (accumulate) {
            const float4 cur = *dst;
            *dst = make_float4(fmaf(v.x, sc, cur.x), fmaf(v.y, sc, cur.y),
                               fmaf(v.z, sc, cur.z), fmaf(v.w, sc, cur.w));
          } else {
            *dst = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
          }
        }
      } else {
        const int total = m_valid * n_valid;
        for (int idx = wtid; idx < total; idx += 128) {
          const int ml = idx / n_valid;
          const int nl = idx - ml * n_valid;
          float* dst = y_seg + static_cast<size_t>(m0 + ml) * static_cast<size_t>(ldy) + col_base + nl;
          const float val = sm.data.ep[ml][nl] * sc;
          *dst = accumulate ? (*dst + val) : val;
        }
      }
    } else {
      const int total = m_valid * n_valid;
      for (int idx = wtid; idx < total; idx += 128) {
        const int ml = idx / n_valid;
        const int nl = idx - ml * n_valid;
        hop_q8s_store_outseg4_scalar(out_segs, n0 + nl, m0 + ml, sm.data.ep[ml][nl], accumulate);
      }
    }
  }
  pdl_launch_dependents();
#else
  (void)tmap_w; (void)tmap_x; (void)w_d; (void)x_d_t;
  (void)M; (void)N; (void)K; (void)n_splits; (void)d_part; (void)out_segs; (void)accumulate;
#endif
}

// Deterministic L2-resident Split-K reduction into `HopperOutSeg4` + Hopper PDL.
template <int = 0>
__global__ void __launch_bounds__(256, 4) k_hopper_q8s_splitk_reduce_pdl_sm90(
    const float* CX_PDL_RESTRICT d_part,
    int M,
    int N,
    int n_splits,
    HopperOutSeg4 out_segs,
    bool accumulate) {
  pdl_wait();
  const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
  const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * 256;

  // Fast coalesced float4 path when single-segment & 4-aligned
  if (out_segs.nseg <= 1 && ((N & 3) == 0) && ((out_segs.ldy[0] & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(d_part) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_segs.y[0]) & 15u) == 0u)) {
    const int n4 = N >> 2;
    const int total4 = M * n4;
    const float sc = out_segs.scale[0];
    const int ldy4 = out_segs.ldy[0] >> 2;
    float4* const y4 = reinterpret_cast<float4*>(out_segs.y[0]);
    const float4* const p4 = reinterpret_cast<const float4*>(d_part);
    const size_t sp_stride4 = static_cast<size_t>(total4);
    for (int idx = tid; idx < total4; idx += stride) {
      const int m = idx / n4;
      const int c4 = idx - m * n4;
      float4 acc = p4[idx];
      for (int s = 1; s < n_splits; ++s) {
        const float4 v = p4[static_cast<size_t>(s) * sp_stride4 + static_cast<size_t>(idx)];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
      float4* dst = y4 + static_cast<size_t>(m) * static_cast<size_t>(ldy4) + c4;
      if (accumulate) {
        const float4 cur = *dst;
        *dst = make_float4(fmaf(acc.x, sc, cur.x), fmaf(acc.y, sc, cur.y),
                           fmaf(acc.z, sc, cur.z), fmaf(acc.w, sc, cur.w));
      } else {
        *dst = make_float4(acc.x * sc, acc.y * sc, acc.z * sc, acc.w * sc);
      }
    }
    pdl_launch_dependents();
    return;
  }

  for (size_t idx = static_cast<size_t>(tid); idx < mn; idx += static_cast<size_t>(stride)) {
    const int m = static_cast<int>(idx / static_cast<size_t>(N));
    const int n = static_cast<int>(idx - static_cast<size_t>(m) * static_cast<size_t>(N));
    float acc = d_part[idx];
    for (int s = 1; s < n_splits; ++s) {
      acc += d_part[static_cast<size_t>(s) * mn + idx];
    }
    hop_q8s_store_outseg4_scalar(out_segs, n, m, acc, accumulate);
  }
  pdl_launch_dependents();
}

// =================================================================================================
// 3. Pillar 3b: Coalesced 128-bit Q8S -> Block-128 E4M3 Strip Unpack (`M >= 129` Prefill) + PDL
//    Replaces unaligned 34B funnel-shift loads with 2x `ld.global.nc.L1::no_allocate.L2::256B.v4.u32`
//    and coalesced `__half` scale loads feeding `k_hopper_fp8_wgmma_128x256_v2_sm90`!
// =================================================================================================
template <int = 0>
__global__ void __launch_bounds__(256, 4) k_hopper_unpack_q8s_strip_e4m3_sm90(
    const int8_t* __restrict__ w_qs,
    const __half* __restrict__ w_d,
    int N_total,
    int row_offset,
    int n_strip,
    int sfb_stride,
    int K,
    uint8_t* CX_PDL_RESTRICT d_w_e4m3,
    float* CX_PDL_RESTRICT d_sfb_t,
    bool wait_before_write) {
  if (wait_before_write) pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_loc8 = lane >> 2;  // 0..7 rows per warp
  const int sb = lane & 3;       // 0..3 (four 32-elem sub-blocks per K=128 block)
  const unsigned lane_mask4 = 0xFu << (r_loc8 << 2);
  const int nb128 = K >> 7;
  const int nb32 = K >> 5;
  const int n_rg = (sfb_stride + 7) >> 3;
  const int total_jobs = n_rg * nb128;

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_jobs;
       job += static_cast<int>(gridDim.x) * 8) {
    const int rg_loc = job / nb128;
    const int blk128 = job - rg_loc * nb128;
    const int r_out = (rg_loc << 3) + r_loc8;
    if (r_out >= n_strip) {
      if (r_out < sfb_stride && sb == 0) {
        d_sfb_t[static_cast<size_t>(blk128) * static_cast<size_t>(sfb_stride) + static_cast<size_t>(r_out)] = 1.0f;
      }
      continue;
    }

    const int g_row = row_offset + r_out;
    float d_clean = 0.0f;
    if (g_row < N_total) {
      const float d_raw = __half2float(__ldg(w_d + static_cast<size_t>(g_row) * static_cast<size_t>(nb32) +
                                             (blk128 << 2) + sb));
      d_clean = isfinite(d_raw) ? d_raw : 0.0f;
    }

    float max_abs = 128.0f * fabsf(d_clean);
    max_abs = fmaxf(max_abs, __shfl_xor_sync(lane_mask4, max_abs, 1));
    max_abs = fmaxf(max_abs, __shfl_xor_sync(lane_mask4, max_abs, 2));
    const bool valid_blk = (max_abs > 1e-30f) && isfinite(max_abs);
    if (sb == 0) {
      d_sfb_t[static_cast<size_t>(blk128) * static_cast<size_t>(sfb_stride) + static_cast<size_t>(r_out)] =
          valid_blk ? (max_abs * (1.0f / 448.0f)) : 0.0f;
    }

    uint4 out0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 out1 = make_uint4(0u, 0u, 0u, 0u);
    if (valid_blk && d_clean != 0.0f && g_row < N_total) {
      const float scale_q = d_clean * (448.0f / max_abs);
      const int8_t* qp = w_qs + static_cast<size_t>(g_row) * static_cast<size_t>(K) +
                         (blk128 << 7) + (sb << 5);
      const uint4 q0 = hop_ld_nc_l1na_l2_256b_u4(qp);
      const uint4 q1 = hop_ld_nc_l1na_l2_256b_u4(qp + 16);
      out0.x = hop_q8s_i8x4_to_e4m3x4(q0.x, scale_q);
      out0.y = hop_q8s_i8x4_to_e4m3x4(q0.y, scale_q);
      out0.z = hop_q8s_i8x4_to_e4m3x4(q0.z, scale_q);
      out0.w = hop_q8s_i8x4_to_e4m3x4(q0.w, scale_q);
      out1.x = hop_q8s_i8x4_to_e4m3x4(q1.x, scale_q);
      out1.y = hop_q8s_i8x4_to_e4m3x4(q1.y, scale_q);
      out1.z = hop_q8s_i8x4_to_e4m3x4(q1.z, scale_q);
      out1.w = hop_q8s_i8x4_to_e4m3x4(q1.w, scale_q);
    }

    uint8_t* dst = d_w_e4m3 + static_cast<size_t>(r_out) * static_cast<size_t>(K) +
                   (blk128 << 7) + (sb << 5);
    *reinterpret_cast<uint4*>(dst) = out0;
    *reinterpret_cast<uint4*>(dst + 16) = out1;
  }
  if (!wait_before_write) pdl_wait();
  pdl_launch_dependents();
}

#endif  // defined(__CUDACC__)

}  // namespace vx::arch::hopper
