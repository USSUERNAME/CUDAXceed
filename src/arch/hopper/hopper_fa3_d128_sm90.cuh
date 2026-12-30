#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_fa3_d128_sm90.cuh
// Native Hopper (sm_90a) 2-CTA/SM Cooperative 2-Warpgroup Double-Buffered FlashAttention-3 (`D = 128`)
// with Split-KV SM Saturation for Dense Prefill:
//   - `kBQ = 128` (2 WGs x 64 Q-rows = 256 threads), `kBK = 64`, `kD = 128`, `97 KiB` SMEM (`Q[32K]+2*K[32K]+2*V[32K]+slots`):
//     fits **2 CTAs/SM** (`194 KiB <= 227 KiB`, `<= 128 regs`, STRICT `0 B` spills -> `4 WGs/SM`, `512` KV-dequant threads/SM!)
//   - **4x higher KV-dequant throughput/SM** vs 1-CTA/128T warp-specialized producer (all 256T/CTA x 2 CTAs/SM
//     cooperatively load & dequant KV in ONLY 4 `uint4`s/thread, with ZERO `bar.sync 2/3` artificial serialization!)
//   - **100% Async WGMMA + KV Load/Dequant Overlap**:
//     - `V[cur]` load+dequant runs overlapped BEHIND `Q * K[cur]^T` SS WGMMA (`8x HGMMA.64x64x16.F32`)
//     - `K[nxt]` load+dequant runs overlapped BEHIND `P * V[cur]` RS WGMMA (`8x HGMMA.64x64x16.F32`)
//     - `2 CTAs/SM` hides Online Softmax (`MUFU.EX2`) of CTA 0 behind WGMMA of CTA 1 with only 2 hardware `__syncthreads()`!
//   - Compile-time `<KV_INT8, HAS_SOFTCAP, SPLIT_KV>` specialization + Split-KV + PDL combine!
//   - Full parity: GQA, causal + `prefix_len`, SWA circular ring, attention logit `softcap`, 16-token paged KV.

#include <cstdint>

#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace vx::arch::hopper {

__device__ __forceinline__ uint4 hop_int8x8_to_half8_scaled(uint2 q_u2, __half sc_h) {
  const __half2 sc_h2 = __half2half2(sc_h);
  const uint32_t u0 = q_u2.x ^ 0x80808080u;
  const uint32_t u1 = q_u2.y ^ 0x80808080u;
  const uint32_t exp64 = 0x64006400u;
  const uint32_t nb_u = 0xE480E480u;
  const __half2 neg_bias = *reinterpret_cast<const __half2*>(&nb_u);
  const uint32_t p0 = __byte_perm(u0, exp64, 0x5150u);
  const uint32_t p1 = __byte_perm(u0, exp64, 0x5352u);
  const uint32_t p2 = __byte_perm(u1, exp64, 0x5150u);
  const uint32_t p3 = __byte_perm(u1, exp64, 0x5352u);
  union { uint4 u4; __half2 h2[4]; } out;
  out.h2[0] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p0), neg_bias), sc_h2);
  out.h2[1] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p1), neg_bias), sc_h2);
  out.h2[2] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p2), neg_bias), sc_h2);
  out.h2[3] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p3), neg_bias), sc_h2);
  return out.u4;
}

__device__ __forceinline__ float hop_fast_tanhf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return tanhf(x);
#endif
}

__device__ __forceinline__ float hop_fast_exp2f(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

template <bool KV_INT8, bool HAS_SOFTCAP = false, bool SPLIT_KV = false>
__global__ void __launch_bounds__(256, 2) k_hopper_fa3_d128_wgmma_sm90(
    const float* CX_PDL_RESTRICT q,
    const void* CX_PDL_RESTRICT k_cache_raw,
    const void* CX_PDL_RESTRICT v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* CX_PDL_RESTRICT attn_out,
    const __half* CX_PDL_RESTRICT k_scale_cache,
    const __half* CX_PDL_RESTRICT v_scale_cache,
    const int32_t* __restrict__ block_table,
    int n_splits,
    float* CX_PDL_RESTRICT part_o,
    float* CX_PDL_RESTRICT part_m,
    float* CX_PDL_RESTRICT part_l) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kBQ = 128;
  constexpr int kBK = 64;
  constexpr int kD = 128;
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kNegInf = -1e30f;

  // 97 KiB SMEM -> 2 CTAs/SM = 194 KiB <= 227 KiB on H100/H200!
  // Precomputing `kv_slot[2][64]` in SMEM eliminates live slot arrays & descriptor registers -> 0 B spill @ <=128 regs!
  struct alignas(1024) Fa3D128Smem2Wg {
    alignas(1024) __half  Q[2][2][64 * 64];  // 32 KiB: [wg 0..1][d_sl 0..1][64 rows x 64 half]
    alignas(1024) __half  K[2][2][64 * 64];  // 32 KiB: [stage 0..1][d_sl 0..1][64 rows x 64 half]
    alignas(1024) __half  V[2][2][64 * 64];  // 32 KiB: [stage 0..1][d_sl 0..1][64 rows x 64 half]
    alignas(16)   int32_t kv_slot[2][64];    // 512 B: double-buffered precomputed KV row slots
    alignas(16)   int32_t meta[8];           // 32 B: CTA-uniform bounds (keeps 8/8 variants 0 B spill!)
  };
  extern __shared__ uint8_t raw_smem[];
  Fa3D128Smem2Wg& sm = *reinterpret_cast<Fa3D128Smem2Wg*>(raw_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) return;

  const int sp = SPLIT_KV ? static_cast<int>(blockIdx.z) : 0;
  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int t_begin_all = (cta_t_start / kBK) * kBK;
  const int total_tiles_all = (cta_t_end > t_begin_all) ? ((cta_t_end - t_begin_all + kBK - 1) / kBK) : 0;

  int tile_beg = 0;
  int tile_end = total_tiles_all;
  if constexpr (SPLIT_KV) {
    const int tiles_per_sp = (total_tiles_all + n_splits - 1) / n_splits;
    tile_beg = sp * tiles_per_sp;
    tile_end = min(total_tiles_all, tile_beg + tiles_per_sp);
  }
  const int n_tiles = tile_end - tile_beg;
  const int tid = static_cast<int>(threadIdx.x);  // 0..255 (2 WGs)

  if (n_tiles <= 0) {
    if constexpr (SPLIT_KV) {
      if (tid < kBQ) {
        const int fq = base_flat_q + tid;
        if (fq < total_q) {
          const int q_m = fq / gqa;
          const int q_h = hkv * gqa + (fq - q_m * gqa);
          const size_t ml_idx = static_cast<size_t>(q_m * n_head + q_h) * static_cast<size_t>(n_splits) + sp;
          part_m[ml_idx] = kNegInf;
          part_l[ml_idx] = 0.0f;
        }
      }
    } else {
      for (int idx = tid; idx < kBQ * (kD / 4); idx += 256) {
        const int rq = idx >> 5;
        const int c4 = (idx & 31) << 2;
        const int fq = base_flat_q + rq;
        if (fq < total_q) {
          const int q_m = fq / gqa;
          const int q_h = hkv * gqa + (fq - q_m * gqa);
          *reinterpret_cast<float4*>(attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * kD + c4) =
              make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    }
    pdl_launch_dependents();
    return;
  }

  pdl_wait();

  const int t_begin = t_begin_all + tile_beg * kBK;
  const int wg = tid >> 7;      // 0 or 1
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  // 1) All 256 threads cooperatively load Q[0..127, 0..127] -> 128B-swizzled sm.Q[wg][d_sl]
  {
    const float q_scale = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2e);
    const int c8 = tid & 15;
    const int d8 = c8 << 3;
    const int d_sl = c8 >> 3;
    const uint32_t col_b = static_cast<uint32_t>((c8 & 7) << 4);
    const int rq_base = tid >> 4;
#pragma unroll 1
    for (int u = 0; u < 8; ++u) {
      const int rq = rq_base + (u << 4);
      const int fq = base_flat_q + rq;
      uint4 qh4 = make_uint4(0u, 0u, 0u, 0u);
      if (fq < total_q) {
        const int q_m = fq / gqa;
        const int q_h = hkv * gqa + (fq - q_m * gqa);
        const float* qp = q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d8;
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
        const __half2 h0 = __floats2half2_rn(f0.x * q_scale, f0.y * q_scale);
        const __half2 h1 = __floats2half2_rn(f0.z * q_scale, f0.w * q_scale);
        const __half2 h2 = __floats2half2_rn(f1.x * q_scale, f1.y * q_scale);
        const __half2 h3 = __floats2half2_rn(f1.z * q_scale, f1.w * q_scale);
        qh4 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                         *reinterpret_cast<const uint32_t*>(&h1),
                         *reinterpret_cast<const uint32_t*>(&h2),
                         *reinterpret_cast<const uint32_t*>(&h3));
      }
      *reinterpret_cast<uint4*>(
          reinterpret_cast<uint8_t*>(sm.Q[rq >> 6][d_sl]) +
          gmma_sw128_2d_byte_offset(static_cast<uint32_t>(rq & 63), col_b)) = qh4;
    }
  }

  auto resolve_slot_one = [&](int t) -> int {
    if (t < cta_t_start || t >= cta_t_end) return -1;
    if (block_table != nullptr) {
      const int bid = __ldg(block_table + (t >> 4));
      return (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
    }
    if (is_sliding && kv_ring_cap > 0) {
      return t % kv_ring_cap;
    }
    return t;
  };

  // Precompute slots for jt=0 into sm.kv_slot[0] (64 threads in parallel) + store CTA-uniform meta
  if (tid < kBK) {
    sm.kv_slot[0][tid] = resolve_slot_one(t_begin + tid);
  }
  if (tid == 0) {
    sm.meta[0] = cta_t_start;
    sm.meta[1] = cta_t_end;
    sm.meta[2] = cta_full_min_t;
    sm.meta[3] = base_flat_q;
    sm.meta[4] = total_q;
    sm.meta[5] = gqa;
    sm.meta[6] = t_begin;
    sm.meta[7] = n_tiles;
  }
  __syncthreads();

  auto load_kv_tile = [&](int st, bool is_v) {
    const int kv_c8 = tid & 15;
    const int kv_d8 = kv_c8 << 3;
    const int kv_sl = kv_c8 >> 3;
    const uint32_t kv_col_b = static_cast<uint32_t>((kv_c8 & 7) << 4);
    const int kv_r_base = tid >> 4;
    const void* raw = is_v ? v_cache_raw : k_cache_raw;
    const __half* sc_cache = is_v ? v_scale_cache : k_scale_cache;
    __half* dst_base = is_v ? sm.V[st][kv_sl] : sm.K[st][kv_sl];
#pragma unroll 1
    for (int u = 0; u < 4; ++u) {
      const int k_row = kv_r_base + (u << 4);
      const int slot = sm.kv_slot[st][k_row];
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * static_cast<size_t>(n_head_kv) + hkv;
        if constexpr (KV_INT8) {
          const __half sc = __ldg(&sc_cache[head_idx]);
          const uint2 q_u2 = __ldg(reinterpret_cast<const uint2*>(
              static_cast<const int8_t*>(raw) + head_idx * kD + kv_d8));
          kv4 = hop_int8x8_to_half8_scaled(q_u2, sc);
        } else {
          kv4 = __ldg(reinterpret_cast<const uint4*>(
              static_cast<const __half*>(raw) + head_idx * kD + kv_d8));
        }
      }
      *reinterpret_cast<uint4*>(
          reinterpret_cast<uint8_t*>(dst_base) +
          gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_row), kv_col_b)) = kv4;
    }
  };

  // Preload K[0]
  load_kv_tile(0, /*is_v=*/false);
  fence_proxy_async_shared_cta();
  __syncthreads();

  float o_acc[2][32];
#pragma unroll
  for (int vsl = 0; vsl < 2; ++vsl) {
#pragma unroll
    for (int i = 0; i < 32; ++i) o_acc[vsl][i] = 0.0f;
  }
  float m_row0 = kNegInf;
  float m_row1 = kNegInf;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  for (int jt = 0; jt < sm.meta[7]; ++jt) {
    const int cur = jt & 1;
    const int nxt = cur ^ 1;
    const int t0 = sm.meta[6] + jt * kBK;

    // ---- Phase 1: Issue 8x SS FP16 WGMMA `S = Q * K[cur]^T` (async; scoped descs -> 0 live regs in softmax!) ----
    float s_acc[32];
    {
      const uint64_t dq0 = make_gmma_desc_sw128(sm.Q[wg][0], 1024u, 16u);
      const uint64_t dq1 = dq0 + 512ull;
      const uint64_t dk0 = make_gmma_desc_sw128(sm.K[cur][0], 1024u, 16u);
      const uint64_t dk1 = dk0 + 512ull;
      wgmma_fence();
      wgmma_m64n64k16_f32_f16_ss<0, 0, 0>(s_acc, dq0 + 0ull, dk0 + 0ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq0 + 2ull, dk0 + 2ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq0 + 4ull, dk0 + 4ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq0 + 6ull, dk0 + 6ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq1 + 0ull, dk1 + 0ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq1 + 2ull, dk1 + 2ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq1 + 4ull, dk1 + 4ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq1 + 6ull, dk1 + 6ull);
      wgmma_commit_group();
    }

    // OVERLAPPED behind Q*K^T WGMMA: load V[cur] + precompute slots for jt+1!
    load_kv_tile(cur, /*is_v=*/true);
    if (jt + 1 < sm.meta[7] && tid < kBK) {
      const int t_n = t0 + kBK + tid;
      int sl_n = -1;
      if (t_n >= sm.meta[0] && t_n < sm.meta[1]) {
        if (block_table != nullptr) {
          const int bid = __ldg(block_table + (t_n >> 4));
          sl_n = (bid >= 0) ? ((bid << 4) + (t_n & 15)) : -1;
        } else if (is_sliding && kv_ring_cap > 0) {
          sl_n = t_n % kv_ring_cap;
        } else {
          sl_n = t_n;
        }
      }
      sm.kv_slot[nxt][tid] = sl_n;
    }
    fence_proxy_async_shared_cta();
    wgmma_wait_group<0>();
    __syncthreads();

    // ---- Phase 2: Online Softmax + Conditional O Rescale + In-Place P_reg Pack (0 extra regs!) ----
    if constexpr (HAS_SOFTCAP) {
      const float inv_softcap = 1.0f / softcap;
      const float softcap_log2e = softcap * kLog2e;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        s_acc[i] = softcap_log2e * hop_fast_tanhf(s_acc[i] * inv_softcap);
      }
    }

    const int m_base_q = sm.meta[3];
    const int m_total_q = sm.meta[4];
    const int m_gqa = sm.meta[5];
    const int m_t_end = sm.meta[1];
    const int fq0 = m_base_q + (wg << 6) + r0;
    const int fq1 = m_base_q + (wg << 6) + r1;
    const bool vq0 = (fq0 < m_total_q);
    const bool vq1 = (fq1 < m_total_q);
    const int q_pos0 = vq0 ? (prefix_len + (fq0 / m_gqa)) : -1;
    const int q_pos1 = vq1 ? (prefix_len + (fq1 / m_gqa)) : -1;

    float local_max0 = kNegInf;
    float local_max1 = kNegInf;
    const bool full_valid = vq0 && vq1 && (t0 >= sm.meta[2]) &&
                            ((t0 + kBK - 1) <= min(q_pos0, q_pos1)) && (t0 + kBK <= m_t_end);
    if (full_valid) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
    } else {
      const int min_t0 = (vq0 && is_sliding) ? max(0, q_pos0 - sliding_window + 1) : 0;
      const int min_t1 = (vq1 && is_sliding) ? max(0, q_pos1 - sliding_window + 1) : 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = t0 + (i << 3) + (t4 << 1);
        const int c1 = c0 + 1;
        if (!(vq0 && (c0 >= min_t0) && (c0 <= q_pos0) && (c0 < m_t_end))) s_acc[4 * i + 0] = kNegInf;
        if (!(vq0 && (c1 >= min_t0) && (c1 <= q_pos0) && (c1 < m_t_end))) s_acc[4 * i + 1] = kNegInf;
        if (!(vq1 && (c0 >= min_t1) && (c0 <= q_pos1) && (c0 < m_t_end))) s_acc[4 * i + 2] = kNegInf;
        if (!(vq1 && (c1 >= min_t1) && (c1 <= q_pos1) && (c1 < m_t_end))) s_acc[4 * i + 3] = kNegInf;
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
    }
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 2));

    const float new_m0 = fmaxf(m_row0, local_max0);
    const float new_m1 = fmaxf(m_row1, local_max1);
    const float alpha0 = (new_m0 > m_row0 && l_row0 > 0.0f) ? hop_fast_exp2f(m_row0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > m_row1 && l_row1 > 0.0f) ? hop_fast_exp2f(m_row1 - new_m1) : 1.0f;

    if (jt > 0 && (alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
      for (int vsl = 0; vsl < 2; ++vsl) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          o_acc[vsl][4 * i + 0] *= alpha0;
          o_acc[vsl][4 * i + 1] *= alpha0;
          o_acc[vsl][4 * i + 2] *= alpha1;
          o_acc[vsl][4 * i + 3] *= alpha1;
        }
      }
    }

    // Pack P[64x64] directly into the lower 16 words of `s_acc` (disjoint order: ks reads 8*ks..8*ks+7, writes 4*ks..4*ks+3)!
    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    const bool nm0_ok = full_valid || (new_m0 > -1e29f);
    const bool nm1_ok = full_valid || (new_m1 > -1e29f);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int i0 = ks << 1;
      const int i1 = i0 + 1;
      const float p00 = (full_valid || (nm0_ok && s_acc[4 * i0 + 0] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i0 + 0] - new_m0) : 0.0f;
      const float p01 = (full_valid || (nm0_ok && s_acc[4 * i0 + 1] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i0 + 1] - new_m0) : 0.0f;
      const float p10 = (full_valid || (nm1_ok && s_acc[4 * i0 + 2] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i0 + 2] - new_m1) : 0.0f;
      const float p11 = (full_valid || (nm1_ok && s_acc[4 * i0 + 3] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i0 + 3] - new_m1) : 0.0f;
      const float p02 = (full_valid || (nm0_ok && s_acc[4 * i1 + 0] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i1 + 0] - new_m0) : 0.0f;
      const float p03 = (full_valid || (nm0_ok && s_acc[4 * i1 + 1] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i1 + 1] - new_m0) : 0.0f;
      const float p12 = (full_valid || (nm1_ok && s_acc[4 * i1 + 2] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i1 + 2] - new_m1) : 0.0f;
      const float p13 = (full_valid || (nm1_ok && s_acc[4 * i1 + 3] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i1 + 3] - new_m1) : 0.0f;
      local_sum0 += (p00 + p01) + (p02 + p03);
      local_sum1 += (p10 + p11) + (p12 + p13);
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p10, p11);
      const __half2 h2 = __floats2half2_rn(p02, p03);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      s_acc[4 * ks + 0] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h0));
      s_acc[4 * ks + 1] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h1));
      s_acc[4 * ks + 2] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h2));
      s_acc[4 * ks + 3] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h3));
    }
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 2);

    l_row0 = fmaf(l_row0, alpha0, local_sum0);
    l_row1 = fmaf(l_row1, alpha1, local_sum1);
    m_row0 = new_m0;
    m_row1 = new_m1;

    // ---- Phase 3: Issue 8x RS FP16 WGMMA `O += P * V[cur]` (async) ----
    {
      const uint64_t dv0 = make_gmma_desc_sw128(sm.V[cur][0], 1024u, 16u);
      const uint64_t dv1 = dv0 + 512ull;
      const uint32_t p00 = __float_as_uint(s_acc[0]),  p01 = __float_as_uint(s_acc[1]),
                     p02 = __float_as_uint(s_acc[2]),  p03 = __float_as_uint(s_acc[3]);
      const uint32_t p10 = __float_as_uint(s_acc[4]),  p11 = __float_as_uint(s_acc[5]),
                     p12 = __float_as_uint(s_acc[6]),  p13 = __float_as_uint(s_acc[7]);
      const uint32_t p20 = __float_as_uint(s_acc[8]),  p21 = __float_as_uint(s_acc[9]),
                     p22 = __float_as_uint(s_acc[10]), p23 = __float_as_uint(s_acc[11]);
      const uint32_t p30 = __float_as_uint(s_acc[12]), p31 = __float_as_uint(s_acc[13]),
                     p32 = __float_as_uint(s_acc[14]), p33 = __float_as_uint(s_acc[15]);
      wgmma_fence();
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p00, p01, p02, p03, dv0 + 0ull);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p10, p11, p12, p13, dv0 + 128ull);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p20, p21, p22, p23, dv0 + 256ull);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p30, p31, p32, p33, dv0 + 384ull);

      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p00, p01, p02, p03, dv1 + 0ull);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p10, p11, p12, p13, dv1 + 128ull);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p20, p21, p22, p23, dv1 + 256ull);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p30, p31, p32, p33, dv1 + 384ull);
      wgmma_commit_group();
    }

    // OVERLAPPED behind P*V WGMMA: all 256 threads cooperatively prefetch & dequant K[nxt]!
    if (jt + 1 < sm.meta[7]) {
      load_kv_tile(nxt, /*is_v=*/false);
      fence_proxy_async_shared_cta();
    }
    wgmma_wait_group<0>();
    if (jt + 1 < sm.meta[7]) {
      __syncthreads();
    }
  }

  pdl_launch_dependents();

  // Final output write (reload CTA-uniform bounds from SMEM so 0 live scalar regs cross main loop)
  const int f_base_q = sm.meta[3];
  const int f_total_q = sm.meta[4];
  const int f_gqa = sm.meta[5];
  const int fq0 = f_base_q + (wg << 6) + r0;
  const int fq1 = f_base_q + (wg << 6) + r1;
  const bool vq0 = (fq0 < f_total_q);
  const bool vq1 = (fq1 < f_total_q);
  const int q_m0 = vq0 ? (fq0 / f_gqa) : 0;
  const int q_h0 = vq0 ? (hkv * f_gqa + (fq0 - q_m0 * f_gqa)) : 0;
  const int q_m1 = vq1 ? (fq1 / f_gqa) : 0;
  const int q_h1 = vq1 ? (hkv * f_gqa + (fq1 - q_m1 * f_gqa)) : 0;
  if constexpr (!SPLIT_KV) {
    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    float* out0 = vq0 ? (attn_out + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD) : nullptr;
    float* out1 = vq1 ? (attn_out + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD) : nullptr;
#pragma unroll
    for (int vsl = 0; vsl < 2; ++vsl) {
      const int d_base = vsl << 6;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d0 = d_base + (i << 3) + (t4 << 1);
        if (vq0) {
          *reinterpret_cast<float2*>(out0 + d0) =
              make_float2(o_acc[vsl][4 * i + 0] * inv_l0, o_acc[vsl][4 * i + 1] * inv_l0);
        }
        if (vq1) {
          *reinterpret_cast<float2*>(out1 + d0) =
              make_float2(o_acc[vsl][4 * i + 2] * inv_l1, o_acc[vsl][4 * i + 3] * inv_l1);
        }
      }
    }
  } else {
    const size_t ml0 = vq0 ? (static_cast<size_t>(q_m0 * n_head + q_h0) * static_cast<size_t>(n_splits) + sp) : 0u;
    const size_t ml1 = vq1 ? (static_cast<size_t>(q_m1 * n_head + q_h1) * static_cast<size_t>(n_splits) + sp) : 0u;
    float* po0 = vq0 ? (part_o + ml0 * kD) : nullptr;
    float* po1 = vq1 ? (part_o + ml1 * kD) : nullptr;
#pragma unroll
    for (int vsl = 0; vsl < 2; ++vsl) {
      const int d_base = vsl << 6;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d0 = d_base + (i << 3) + (t4 << 1);
        if (vq0) {
          *reinterpret_cast<float2*>(po0 + d0) = make_float2(o_acc[vsl][4 * i + 0], o_acc[vsl][4 * i + 1]);
        }
        if (vq1) {
          *reinterpret_cast<float2*>(po1 + d0) = make_float2(o_acc[vsl][4 * i + 2], o_acc[vsl][4 * i + 3]);
        }
      }
    }
    if (t4 == 0) {
      if (vq0) {
        part_m[ml0] = m_row0;  // base-2 log space
        part_l[ml0] = l_row0;
      }
      if (vq1) {
        part_m[ml1] = m_row1;
        part_l[ml1] = l_row1;
      }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap;
  (void)attn_out; (void)k_scale_cache; (void)v_scale_cache; (void)block_table;
  (void)n_splits; (void)part_o; (void)part_m; (void)part_l;
#endif
}

// Coalesced Hopper Split-KV Combine Kernel (`D = 128`, 1 warp per `(q_m, q_h)` row, `float4` loads/stores + PDL).
// Merges `n_splits <= 16` partial outputs in exact base-2 log-sum-exp space (`exp2f`, 1-cycle MUFU.EX2!).
__global__ void __launch_bounds__(256, 4) k_hopper_fa3_splitkv_combine_d128(
    const float* CX_PDL_RESTRICT part_o,
    const float* CX_PDL_RESTRICT part_m,
    const float* CX_PDL_RESTRICT part_l,
    int n_rows,
    int n_splits,
    float* CX_PDL_RESTRICT attn_out) {
  pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= n_rows) {
    pdl_launch_dependents();
    return;
  }

  const size_t base_ml = static_cast<size_t>(row) * static_cast<size_t>(n_splits);
  float m_max = -1e30f;
  for (int sp = lane; sp < n_splits; sp += 32) {
    const float ls = __ldg(part_l + base_ml + sp);
    if (ls > 0.0f) {
      m_max = fmaxf(m_max, __ldg(part_m + base_ml + sp));
    }
  }
#pragma unroll
  for (int sh = 16; sh > 0; sh >>= 1) {
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, sh));
  }

  float l_tot = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const int d4 = lane << 2;  // 32 lanes x 4 floats = 128 head_dim!
  if (m_max > -1e29f) {
    for (int sp = 0; sp < n_splits; ++sp) {
      const float ls = __ldg(part_l + base_ml + sp);
      if (ls <= 0.0f) continue;
      const float ms = __ldg(part_m + base_ml + sp);
      const float w = exp2f(ms - m_max);
      l_tot = fmaf(ls, w, l_tot);
      const float4 ov = __ldg(reinterpret_cast<const float4*>(part_o + (base_ml + sp) * 128u + d4));
      acc.x = fmaf(ov.x, w, acc.x);
      acc.y = fmaf(ov.y, w, acc.y);
      acc.z = fmaf(ov.z, w, acc.z);
      acc.w = fmaf(ov.w, w, acc.w);
    }
  }

  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  *reinterpret_cast<float4*>(attn_out + static_cast<size_t>(row) * 128u + d4) =
      make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
  pdl_launch_dependents();
}

// =================================================================================================
// 2. Pillar 4: True 3-WG Warp-Specialized Ping-Pong `kBQ=128, kBK=128, kD=128` 100% RS Hopper FA3
//    - 384 threads: WG0 + WG1 Consumers (`setmaxnreg 232`) + WG2 Async Producer (`setmaxnreg 40`)
//    - Q kept 100% in consumer registers (`q_reg[8][4]` = 32 regs) -> ZERO `sm.Q` SMEM and BOTH
//      `Q*K^T` (`TransB=0`) and `P*V` (`TransB=1`) execute full-rate `923 TFLOPS` RS WGMMA (`m64n128k16`)!
//    - 3-stage K/V SMEM ring (`194 KiB <= 227 KiB`):
//        * `USE_TMA=true`  (contiguous non-sliding FP16): 1-thread `tma_load_2d` (zero ALU/LSU!)
//        * `USE_TMA=false` (KV_INT8 / paged / SWA ring): 128-thread async WG2 producer via mbarrier
//    - Hardware `bar.sync 2/3` WG0<->WG1 Ping-Pong overlaps Softmax (`MUFU.EX2`) with WGMMA,
//      2x larger `kBK=128` cuts Softmax & O-rescale overhead in half, dedicated branchless `full_valid`
//      fast-path Softmax, and in-place disjoint `s_acc[64] -> p_reg[32]` packing (STRICT 0 B spills!).
// =================================================================================================
template <bool KV_INT8, bool HAS_SOFTCAP = false, bool SPLIT_KV = false, bool USE_TMA = false>
__global__ void __launch_bounds__(384, 1) k_hopper_fa3_d128_ws3_sm90(
    const __grid_constant__ HopperTensorMap tmap_k,
    const __grid_constant__ HopperTensorMap tmap_v,
    const float* CX_PDL_RESTRICT q,
    const void* CX_PDL_RESTRICT k_cache_raw,
    const void* CX_PDL_RESTRICT v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* CX_PDL_RESTRICT attn_out,
    const __half* CX_PDL_RESTRICT k_scale_cache,
    const __half* CX_PDL_RESTRICT v_scale_cache,
    const int32_t* __restrict__ block_table,
    int n_splits,
    float* CX_PDL_RESTRICT part_o,
    float* CX_PDL_RESTRICT part_m,
    float* CX_PDL_RESTRICT part_l) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kBQ = 128;
  constexpr int kBK = 128;
  constexpr int kD = 128;
  constexpr int kStages = 3;
  constexpr uint32_t kSliceBytes = kBK * 64u * 2u;  // 128 rows x 64 FP16 = 16,384 B
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kNegInf = -1e30f;

  // 194 KiB SMEM (`<= 227 KiB`): 3-stage double-slice K/V + slots + mbarriers (ZERO Q SMEM!).
  struct alignas(1024) Fa3D128Ws3Smem {
    alignas(1024) __half   K[kStages][2][kBK * 64];  // 96 KiB
    alignas(1024) __half   V[kStages][2][kBK * 64];  // 96 KiB
    alignas(16)   int32_t  kv_slot[kStages][kBK];    // 1.5 KiB (used when !USE_TMA)
    alignas(8)    uint64_t k_full_bar[kStages];
    alignas(8)    uint64_t v_full_bar[kStages];
    alignas(8)    uint64_t k_empty_bar[kStages];
    alignas(8)    uint64_t v_empty_bar[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  Fa3D128Ws3Smem& sm = *reinterpret_cast<Fa3D128Ws3Smem*>(raw_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) {
    pdl_launch_dependents();
    return;
  }

  const int sp = SPLIT_KV ? static_cast<int>(blockIdx.z) : 0;
  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int t_begin_all = (cta_t_start / kBK) * kBK;
  const int total_tiles_all = (cta_t_end > t_begin_all) ? ((cta_t_end - t_begin_all + kBK - 1) / kBK) : 0;

  int tile_beg = 0;
  int tile_end = total_tiles_all;
  if constexpr (SPLIT_KV) {
    const int tiles_per_sp = (total_tiles_all + n_splits - 1) / n_splits;
    tile_beg = sp * tiles_per_sp;
    tile_end = min(total_tiles_all, tile_beg + tiles_per_sp);
  }
  const int n_tiles = tile_end - tile_beg;
  const int tid = static_cast<int>(threadIdx.x);  // 0..383

  if (n_tiles <= 0) {
    if constexpr (SPLIT_KV) {
      if (tid < kBQ) {
        const int fq = base_flat_q + tid;
        if (fq < total_q) {
          const int q_m = fq / gqa;
          const int q_h = hkv * gqa + (fq - q_m * gqa);
          const size_t ml_idx = static_cast<size_t>(q_m * n_head + q_h) * static_cast<size_t>(n_splits) + sp;
          part_m[ml_idx] = kNegInf;
          part_l[ml_idx] = 0.0f;
        }
      }
    } else {
      for (int idx = tid; idx < kBQ * (kD / 4); idx += 384) {
        const int rq = idx >> 5;
        const int c4 = (idx & 31) << 2;
        const int fq = base_flat_q + rq;
        if (fq < total_q) {
          const int q_m = fq / gqa;
          const int q_h = hkv * gqa + (fq - q_m * gqa);
          *reinterpret_cast<float4*>(attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * kD + c4) =
              make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    }
    pdl_launch_dependents();
    return;
  }

  if (tid == 0) {
    constexpr uint32_t kFullArrive = USE_TMA ? 1u : 128u;
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.k_full_bar[s], kFullArrive);
      mbarrier_init(&sm.v_full_bar[s], kFullArrive);
      mbarrier_init(&sm.k_empty_bar[s], 8u);
      mbarrier_init(&sm.v_empty_bar[s], 8u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  pdl_wait();

  const int t_begin = t_begin_all + tile_beg * kBK;
  const int wg = tid >> 7;      // 0, 1 = Consumers; 2 = Producer
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (wg == 2) {
    // ---- WG2: Dedicated Async KV Producer (`setmaxnreg 40`) ----
    warpgroup_reg_dealloc<40>();

    if constexpr (USE_TMA) {
      if (warp == 0 && elect_one_sync()) {
        int st = 0;
        uint32_t ph = 0u;
        const int col0 = hkv * kD;
#pragma unroll 1
        for (int jt = 0; jt < n_tiles; ++jt) {
          const int t0 = t_begin + jt * kBK;
          if (jt >= kStages) {
            mbarrier_wait_parity(&sm.k_empty_bar[st], ph ^ 1u);
          }
          mbarrier_arrive_expect_tx(&sm.k_full_bar[st], 2u * kSliceBytes);
          tma_load_2d(sm.K[st][0], &tmap_k, col0,      t0, &sm.k_full_bar[st]);
          tma_load_2d(sm.K[st][1], &tmap_k, col0 + 64, t0, &sm.k_full_bar[st]);

          if (jt >= kStages) {
            mbarrier_wait_parity(&sm.v_empty_bar[st], ph ^ 1u);
          }
          mbarrier_arrive_expect_tx(&sm.v_full_bar[st], 2u * kSliceBytes);
          tma_load_2d(sm.V[st][0], &tmap_v, col0,      t0, &sm.v_full_bar[st]);
          tma_load_2d(sm.V[st][1], &tmap_v, col0 + 64, t0, &sm.v_full_bar[st]);

          if (++st == kStages) { st = 0; ph ^= 1u; }
        }
      }
    } else {
      const int kv_c8 = wtid & 15;
      const int kv_d8 = kv_c8 << 3;
      const int kv_sl = kv_c8 >> 3;
      const uint32_t kv_col_b = static_cast<uint32_t>((kv_c8 & 7) << 4);
      const int kv_r_base = wtid >> 4;  // 0..7 (16 iterations -> 128 rows!)

      auto load_kv_128 = [&](int st, bool is_v) {
        const void* raw = is_v ? v_cache_raw : k_cache_raw;
        const __half* sc_cache = is_v ? v_scale_cache : k_scale_cache;
        __half* dst_base = is_v ? sm.V[st][kv_sl] : sm.K[st][kv_sl];
#pragma unroll 1
        for (int u = 0; u < 16; ++u) {
          const int k_row = kv_r_base + (u << 3);
          const int slot = sm.kv_slot[st][k_row];
          uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
          if (slot >= 0) {
            const size_t head_idx = static_cast<size_t>(slot) * static_cast<size_t>(n_head_kv) + hkv;
            if constexpr (KV_INT8) {
              const __half sc = sc_cache[head_idx];
              const uint2 q_u2 = *reinterpret_cast<const uint2*>(
                  static_cast<const int8_t*>(raw) + head_idx * kD + kv_d8);
              kv4 = hop_int8x8_to_half8_scaled(q_u2, sc);
            } else {
              kv4 = *reinterpret_cast<const uint4*>(
                  static_cast<const __half*>(raw) + head_idx * kD + kv_d8);
            }
          }
          *reinterpret_cast<uint4*>(
              reinterpret_cast<uint8_t*>(dst_base) +
              gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_row), kv_col_b)) = kv4;
        }
      };

      int st = 0;
      uint32_t ph = 0u;
#pragma unroll 1
      for (int jt = 0; jt < n_tiles; ++jt) {
        const int t0 = t_begin + jt * kBK;
        if (jt >= kStages) {
          mbarrier_wait_parity(&sm.k_empty_bar[st], ph ^ 1u);
        }
        const int t_n = t0 + wtid;
        int sl_n = -1;
        if (t_n >= cta_t_start && t_n < cta_t_end) {
          if (block_table != nullptr) {
            const int bid = __ldg(block_table + (t_n >> 4));
            sl_n = (bid >= 0) ? ((bid << 4) + (t_n & 15)) : -1;
          } else if (is_sliding && kv_ring_cap > 0) {
            sl_n = t_n % kv_ring_cap;
          } else {
            sl_n = t_n;
          }
        }
        sm.kv_slot[st][wtid] = sl_n;
        asm volatile("bar.sync 4, 128;\n" ::: "memory");

        load_kv_128(st, /*is_v=*/false);
        fence_proxy_async_shared_cta();
        mbarrier_arrive(&sm.k_full_bar[st]);

        if (jt >= kStages) {
          mbarrier_wait_parity(&sm.v_empty_bar[st], ph ^ 1u);
        }
        load_kv_128(st, /*is_v=*/true);
        fence_proxy_async_shared_cta();
        mbarrier_arrive(&sm.v_full_bar[st]);

        if (++st == kStages) { st = 0; ph ^= 1u; }
      }
    }
    return;
  }

  // ---- WG0 & WG1: Ping-Pong 100% RS WGMMA Consumers (`setmaxnreg 232`) ----
  warpgroup_reg_alloc<232>();

  const int wg_u = __shfl_sync(0xFFFFFFFFu, wg, 0);
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  const int fq0 = base_flat_q + (wg_u << 6) + r0;
  const int fq1 = base_flat_q + (wg_u << 6) + r1;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int q_m0 = vq0 ? (fq0 / gqa) : 0;
  const int q_h0 = vq0 ? (hkv * gqa + (fq0 - q_m0 * gqa)) : 0;
  const int q_m1 = vq1 ? (fq1 / gqa) : 0;
  const int q_h1 = vq1 ? (hkv * gqa + (fq1 - q_m1 * gqa)) : 0;
  const int q_pos0 = vq0 ? (prefix_len + q_m0) : -1;
  const int q_pos1 = vq1 ? (prefix_len + q_m1) : -1;
  const int min_pos_pair = min(q_pos0, q_pos1);
  const int min_t0 = (vq0 && is_sliding) ? max(0, q_pos0 - sliding_window + 1) : 0;
  const int min_t1 = (vq1 && is_sliding) ? max(0, q_pos1 - sliding_window + 1) : 0;

  // Load Q directly into 32 `uint32_t` registers (`q_reg[8][4]`) in exact RS `m64n128k16` layout!
  uint32_t q_reg[8][4];
  {
    const float q_scale = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2e);
    const float* qp0 = vq0 ? (q + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD) : nullptr;
    const float* qp1 = vq1 ? (q + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD) : nullptr;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int d_lo = (ks << 4) + (t4 << 1);
      const int d_hi = d_lo + 8;
      float2 a0 = qp0 ? *reinterpret_cast<const float2*>(qp0 + d_lo) : make_float2(0.0f, 0.0f);
      float2 a1 = qp1 ? *reinterpret_cast<const float2*>(qp1 + d_lo) : make_float2(0.0f, 0.0f);
      float2 a2 = qp0 ? *reinterpret_cast<const float2*>(qp0 + d_hi) : make_float2(0.0f, 0.0f);
      float2 a3 = qp1 ? *reinterpret_cast<const float2*>(qp1 + d_hi) : make_float2(0.0f, 0.0f);
      const __half2 h0 = __floats2half2_rn(a0.x * q_scale, a0.y * q_scale);
      const __half2 h1 = __floats2half2_rn(a1.x * q_scale, a1.y * q_scale);
      const __half2 h2 = __floats2half2_rn(a2.x * q_scale, a2.y * q_scale);
      const __half2 h3 = __floats2half2_rn(a3.x * q_scale, a3.y * q_scale);
      q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
      q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
      q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
      q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
  }

  float o_acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) o_acc[i] = 0.0f;
  float m_row0 = kNegInf;
  float m_row1 = kNegInf;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  // Base descriptors for K[0][0] (K-major, SBO=1024, LBO=16) and V[0][0] (MN-major, SBO=1024, LBO=16384).
  const uint64_t dk_base0 = make_gmma_desc_sw128(sm.K[0][0], 1024u, 16u);
  const uint64_t dv_base0 = make_gmma_desc_sw128(sm.V[0][0], 1024u, 16384u);

  // Release WG0 to enter first WGMMA immediately while WG1 waits on bar 3.
  if (wg_u == 1) asm volatile("bar.arrive 2, 256;\n" ::: "memory");

  int st = 0;
  uint32_t ph = 0u;
#pragma unroll 1
  for (int jt = 0; jt < n_tiles; ++jt) {
    const int t0 = t_begin + jt * kBK;
    const uint32_t st_u = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, st, 0));
    const uint64_t st_desc_off = static_cast<uint64_t>(st_u) << 11;  // 32,768 B >> 4 = 2048

    // ---- Phase 1: Wait K[st] -> Ping-Pong WGMMA Gate -> 8x RS `Q * K^T` (`923 TFLOPS` ceiling!) ----
    mbarrier_wait_parity(&sm.k_full_bar[st], ph);

    if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
    else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

    float s_acc[64];
    {
      const uint64_t dk0 = dk_base0 + st_desc_off;
      const uint64_t dk1 = dk0 + 1024ull;  // +16,384 B
      wgmma_fence();
      wgmma_m64n128k16_f32_f16_rs<0, 0>(s_acc, q_reg[0][0], q_reg[0][1], q_reg[0][2], q_reg[0][3], dk0 + 0ull);
      wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[1][0], q_reg[1][1], q_reg[1][2], q_reg[1][3], dk0 + 2ull);
      wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[2][0], q_reg[2][1], q_reg[2][2], q_reg[2][3], dk0 + 4ull);
      wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[3][0], q_reg[3][1], q_reg[3][2], q_reg[3][3], dk0 + 6ull);
      wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[4][0], q_reg[4][1], q_reg[4][2], q_reg[4][3], dk1 + 0ull);
      wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[5][0], q_reg[5][1], q_reg[5][2], q_reg[5][3], dk1 + 2ull);
      wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[6][0], q_reg[6][1], q_reg[6][2], q_reg[6][3], dk1 + 4ull);
      wgmma_commit_group();
      wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[7][0], q_reg[7][1], q_reg[7][2], q_reg[7][3], dk1 + 6ull);
      wgmma_commit_group();
      wgmma_wait_group<1>();
    }

    if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
    else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

    wgmma_wait_group<0>();
    if (elect_one_sync()) mbarrier_arrive(&sm.k_empty_bar[st]);
    __syncwarp();
    warpgroup_fence_f32x64(s_acc);

    // ---- Phase 2: Online Softmax (overlapped with peer WG's WGMMA!) + O-Rescale + In-Place P Pack ----
    if constexpr (HAS_SOFTCAP) {
      const float inv_softcap = 1.0f / softcap;
      const float softcap_log2e = softcap * kLog2e;
#pragma unroll
      for (int i = 0; i < 64; ++i) {
        s_acc[i] = softcap_log2e * hop_fast_tanhf(s_acc[i] * inv_softcap);
      }
    }

    float local_max0 = kNegInf;
    float local_max1 = kNegInf;
    const bool full_valid = vq0 && vq1 && (t0 >= cta_full_min_t) &&
                            ((t0 + kBK - 1) <= min_pos_pair) && (t0 + kBK <= cta_t_end);
    if (full_valid) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int c0 = t0 + (i << 3) + (t4 << 1);
        const int c1 = c0 + 1;
        if (!(vq0 && (c0 >= min_t0) && (c0 <= q_pos0) && (c0 < cta_t_end))) s_acc[4 * i + 0] = kNegInf;
        if (!(vq0 && (c1 >= min_t0) && (c1 <= q_pos0) && (c1 < cta_t_end))) s_acc[4 * i + 1] = kNegInf;
        if (!(vq1 && (c0 >= min_t1) && (c0 <= q_pos1) && (c0 < cta_t_end))) s_acc[4 * i + 2] = kNegInf;
        if (!(vq1 && (c1 >= min_t1) && (c1 <= q_pos1) && (c1 < cta_t_end))) s_acc[4 * i + 3] = kNegInf;
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
    }
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 2));

    const float new_m0 = fmaxf(m_row0, local_max0);
    const float new_m1 = fmaxf(m_row1, local_max1);
    const float alpha0 = (new_m0 > m_row0 && l_row0 > 0.0f) ? hop_fast_exp2f(m_row0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > m_row1 && l_row1 > 0.0f) ? hop_fast_exp2f(m_row1 - new_m1) : 1.0f;

    if (jt > 0 && (alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        o_acc[4 * i + 0] *= alpha0;
        o_acc[4 * i + 1] *= alpha0;
        o_acc[4 * i + 2] *= alpha1;
        o_acc[4 * i + 3] *= alpha1;
      }
    }

    // Disjoint in-place `s_acc[0..63]` -> `P[0..31]` (`ks = 0..7`: reads 8*ks..8*ks+7, writes 4*ks..4*ks+3!).
    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    if (full_valid) {
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int b = ks << 3;
        const float p00 = hop_fast_exp2f(s_acc[b + 0] - new_m0);
        const float p01 = hop_fast_exp2f(s_acc[b + 1] - new_m0);
        const float p10 = hop_fast_exp2f(s_acc[b + 2] - new_m1);
        const float p11 = hop_fast_exp2f(s_acc[b + 3] - new_m1);
        const float p02 = hop_fast_exp2f(s_acc[b + 4] - new_m0);
        const float p03 = hop_fast_exp2f(s_acc[b + 5] - new_m0);
        const float p12 = hop_fast_exp2f(s_acc[b + 6] - new_m1);
        const float p13 = hop_fast_exp2f(s_acc[b + 7] - new_m1);
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        const __half2 h0 = __floats2half2_rn(p00, p01);
        const __half2 h1 = __floats2half2_rn(p10, p11);
        const __half2 h2 = __floats2half2_rn(p02, p03);
        const __half2 h3 = __floats2half2_rn(p12, p13);
        s_acc[4 * ks + 0] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h0));
        s_acc[4 * ks + 1] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h1));
        s_acc[4 * ks + 2] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h2));
        s_acc[4 * ks + 3] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h3));
      }
    } else {
      const bool nm0_ok = (new_m0 > -1e29f);
      const bool nm1_ok = (new_m1 > -1e29f);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int b = ks << 3;
        const float p00 = (nm0_ok && s_acc[b + 0] > -1e29f) ? hop_fast_exp2f(s_acc[b + 0] - new_m0) : 0.0f;
        const float p01 = (nm0_ok && s_acc[b + 1] > -1e29f) ? hop_fast_exp2f(s_acc[b + 1] - new_m0) : 0.0f;
        const float p10 = (nm1_ok && s_acc[b + 2] > -1e29f) ? hop_fast_exp2f(s_acc[b + 2] - new_m1) : 0.0f;
        const float p11 = (nm1_ok && s_acc[b + 3] > -1e29f) ? hop_fast_exp2f(s_acc[b + 3] - new_m1) : 0.0f;
        const float p02 = (nm0_ok && s_acc[b + 4] > -1e29f) ? hop_fast_exp2f(s_acc[b + 4] - new_m0) : 0.0f;
        const float p03 = (nm0_ok && s_acc[b + 5] > -1e29f) ? hop_fast_exp2f(s_acc[b + 5] - new_m0) : 0.0f;
        const float p12 = (nm1_ok && s_acc[b + 6] > -1e29f) ? hop_fast_exp2f(s_acc[b + 6] - new_m1) : 0.0f;
        const float p13 = (nm1_ok && s_acc[b + 7] > -1e29f) ? hop_fast_exp2f(s_acc[b + 7] - new_m1) : 0.0f;
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        const __half2 h0 = __floats2half2_rn(p00, p01);
        const __half2 h1 = __floats2half2_rn(p10, p11);
        const __half2 h2 = __floats2half2_rn(p02, p03);
        const __half2 h3 = __floats2half2_rn(p12, p13);
        s_acc[4 * ks + 0] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h0));
        s_acc[4 * ks + 1] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h1));
        s_acc[4 * ks + 2] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h2));
        s_acc[4 * ks + 3] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h3));
      }
    }
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 2);

    l_row0 = fmaf(l_row0, alpha0, local_sum0);
    l_row1 = fmaf(l_row1, alpha1, local_sum1);
    m_row0 = new_m0;
    m_row1 = new_m1;

    // ---- Phase 3: Wait V[st] -> Ping-Pong WGMMA Gate -> 8x RS `O += P * V` (`m64n128k16`, `TransB=1`) ----
    mbarrier_wait_parity(&sm.v_full_bar[st], ph);

    if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
    else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

    {
      const uint64_t dv = dv_base0 + st_desc_off;
      wgmma_fence();
      wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, __float_as_uint(s_acc[0]),  __float_as_uint(s_acc[1]),  __float_as_uint(s_acc[2]),  __float_as_uint(s_acc[3]),  dv + 0ull);
      wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, __float_as_uint(s_acc[4]),  __float_as_uint(s_acc[5]),  __float_as_uint(s_acc[6]),  __float_as_uint(s_acc[7]),  dv + 128ull);
      wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, __float_as_uint(s_acc[8]),  __float_as_uint(s_acc[9]),  __float_as_uint(s_acc[10]), __float_as_uint(s_acc[11]), dv + 256ull);
      wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, __float_as_uint(s_acc[12]), __float_as_uint(s_acc[13]), __float_as_uint(s_acc[14]), __float_as_uint(s_acc[15]), dv + 384ull);
      wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, __float_as_uint(s_acc[16]), __float_as_uint(s_acc[17]), __float_as_uint(s_acc[18]), __float_as_uint(s_acc[19]), dv + 512ull);
      wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, __float_as_uint(s_acc[20]), __float_as_uint(s_acc[21]), __float_as_uint(s_acc[22]), __float_as_uint(s_acc[23]), dv + 640ull);
      wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, __float_as_uint(s_acc[24]), __float_as_uint(s_acc[25]), __float_as_uint(s_acc[26]), __float_as_uint(s_acc[27]), dv + 768ull);
      wgmma_commit_group();
      wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, __float_as_uint(s_acc[28]), __float_as_uint(s_acc[29]), __float_as_uint(s_acc[30]), __float_as_uint(s_acc[31]), dv + 896ull);
      wgmma_commit_group();
      wgmma_wait_group<1>();
    }

    if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
    else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

    wgmma_wait_group<0>();
    if (elect_one_sync()) mbarrier_arrive(&sm.v_empty_bar[st]);
    __syncwarp();
    warpgroup_fence_f32x64(o_acc);

    if (++st == kStages) { st = 0; ph ^= 1u; }
  }

  pdl_launch_dependents();

  // Final output write (`o_acc[64]` covers all `d = 0..127` in `i = 0..15`!).
  if constexpr (!SPLIT_KV) {
    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    float* out0 = vq0 ? (attn_out + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD) : nullptr;
    float* out1 = vq1 ? (attn_out + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD) : nullptr;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d0 = (i << 3) + (t4 << 1);
      if (vq0) {
        *reinterpret_cast<float2*>(out0 + d0) =
            make_float2(o_acc[4 * i + 0] * inv_l0, o_acc[4 * i + 1] * inv_l0);
      }
      if (vq1) {
        *reinterpret_cast<float2*>(out1 + d0) =
            make_float2(o_acc[4 * i + 2] * inv_l1, o_acc[4 * i + 3] * inv_l1);
      }
    }
  } else {
    const size_t ml0 = vq0 ? (static_cast<size_t>(q_m0 * n_head + q_h0) * static_cast<size_t>(n_splits) + sp) : 0u;
    const size_t ml1 = vq1 ? (static_cast<size_t>(q_m1 * n_head + q_h1) * static_cast<size_t>(n_splits) + sp) : 0u;
    float* po0 = vq0 ? (part_o + ml0 * kD) : nullptr;
    float* po1 = vq1 ? (part_o + ml1 * kD) : nullptr;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d0 = (i << 3) + (t4 << 1);
      if (vq0) *reinterpret_cast<float2*>(po0 + d0) = make_float2(o_acc[4 * i + 0], o_acc[4 * i + 1]);
      if (vq1) *reinterpret_cast<float2*>(po1 + d0) = make_float2(o_acc[4 * i + 2], o_acc[4 * i + 3]);
    }
    if (t4 == 0) {
      if (vq0) { part_m[ml0] = m_row0; part_l[ml0] = l_row0; }
      if (vq1) { part_m[ml1] = m_row1; part_l[ml1] = l_row1; }
    }
  }
#else
  (void)tmap_k; (void)tmap_v; (void)q; (void)k_cache_raw; (void)v_cache_raw;
  (void)M; (void)prefix_len; (void)n_head; (void)n_head_kv;
  (void)attn_scale; (void)softcap; (void)is_sliding; (void)sliding_window; (void)kv_ring_cap;
  (void)attn_out; (void)k_scale_cache; (void)v_scale_cache; (void)block_table;
  (void)n_splits; (void)part_o; (void)part_m; (void)part_l;
#endif
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
