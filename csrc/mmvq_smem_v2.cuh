#pragma once
// Phase 2 unified exact MMVQ kernel, v2: shared-memory X_q8 staging with a
// padded 48-byte block layout (32B int8 payload 16B-aligned + 4B half2 ds),
// vectorized 16-byte X loads and RL weight rows per lane (X reuse).
//
// Keeps the *exact* arithmetic of the Phase 1 k_mmvq_warp kernel
// (same per-sub8 decode, same integer dp4a sum, same per-token float scale
// expression, same modulo-4 super-block fan-in and butterfly reduction order):
//   - T=1 nospec tokens are bit-identical to Phase 1 MMVQ (llama.cpp parity),
//   - T=1/16/32/64/128 verify tokens are identical to each other (0-DIFF).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

#include "glimmer_format.hpp"
#include "ggml_iq_common.cuh"

namespace glimmer {

// 48-byte padded q8_1 block in global/smem for the v2 kernel:
//   bytes  0..31: int8 qs[32] (16-byte aligned)
//   bytes 32..35: half2 ds {d, s}
static constexpr int Q8PAD_BYTES = 48;

__global__ void k_quantize_bf16_to_q8_pad(
    const __nv_bfloat16* __restrict__ x, // [B, K]
    uint8_t* __restrict__ out,           // [B, K/32] x 48 bytes
    int K
) {
    const int b = blockIdx.x;
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int n_blks = K >> 5;
    if (blk >= n_blks) return;
    float v = __bfloat162float(x[(size_t)b * K + blk * 32 + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax * (1.0f / 127.0f);
    int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
    q = max(-127, min(127, q));
    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
    uint8_t* dst = out + ((size_t)b * n_blks + blk) * Q8PAD_BYTES;
    dst[lane] = (uint8_t)(int8_t)q;
    if (lane == 0) *reinterpret_cast<half2*>(dst + 32) = __floats2half2_rn(d, d * (float)sum_q);
}

// Decoded 32-element weight slice: 8 int32 words (each 4 signed int8 values)
// paired with X word i, plus up to 4 per-slice scale parameters.
struct SliceDec {
    int v[8];
    float p0, p1, p2, p3;
};

template<int GTYPE>
__device__ __forceinline__ void mmvq_decode(const uint8_t* __restrict__ row_ptr, int kbx, int sub8, SliceDec& d) {
    if constexpr (GTYPE == q4iq::GGML_TYPE_IQ3_XXS) {
        const q4iq::block_iq3_xxs* b = reinterpret_cast<const q4iq::block_iq3_xxs*>(row_ptr) + kbx;
        const int iqs = sub8 * 2;
        const int2 q3_packed = make_int2(q4iq::get_int_b2(b->qs, iqs), q4iq::get_int_b2(b->qs, iqs + 1));
        const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_packed);
        const uint32_t aux32 = (uint32_t)q4iq::get_int_b2(b->qs, 16 + sub8);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int g0 = (int)q4iq::iq3xxs_grid[q3[2 * l + 0]];
            const int g1 = (int)q4iq::iq3xxs_grid[q3[2 * l + 1]];
            const uint32_t signs = q4iq::unpack_ksigns((uint8_t)(aux32 >> (7 * l)));
            const int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
            const int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
            d.v[2 * l + 0] = __vsub4(g0 ^ s0, s0);
            d.v[2 * l + 1] = __vsub4(g1 ^ s1, s1);
        }
        const int ls = (int)(aux32 >> 28);
        d.p0 = __half2float(b->d) * (0.5f + (float)ls) * 0.5f;
    } else if constexpr (GTYPE == q4iq::GGML_TYPE_IQ2_S) {
        const q4iq::block_iq2_s* b = reinterpret_cast<const q4iq::block_iq2_s*>(row_ptr) + kbx;
        const int qs_packed = q4iq::get_int_b2(b->qs, sub8);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        const int qh = b->qh[sub8];
        const int signs32 = q4iq::get_int_b2(b->qs, 8 + sub8);
        const uint8_t* signs8 = reinterpret_cast<const uint8_t*>(&signs32);
        int gl[4], gh[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int* gp = reinterpret_cast<const int*>(q4iq::iq2s_grid + (qs[l] | ((qh << (8 - 2 * l)) & 0x300)));
            const int s0 = __vcmpne4(((signs8[l] & 0x03) << 7) | ((signs8[l] & 0x0C) << 21), 0);
            const int s1 = __vcmpne4(((signs8[l] & 0x30) << 3) | ((signs8[l] & 0xC0) << 17), 0);
            gl[l] = __vsub4(gp[0] ^ s0, s0);
            gh[l] = __vsub4(gp[1] ^ s1, s1);
        }
        // words 0..3 -> sumi0 (gl0,gh0,gl1,gh1); words 4..7 -> sumi1 (gl2,gh2,gl3,gh3)
        d.v[0] = gl[0]; d.v[1] = gh[0]; d.v[2] = gl[1]; d.v[3] = gh[1];
        d.v[4] = gl[2]; d.v[5] = gh[2]; d.v[6] = gl[3]; d.v[7] = gh[3];
        d.p0 = __half2float(b->d);
        d.p1 = (0.5f + (float)(b->scales[sub8] & 0x0F)) * 0.25f;
        d.p2 = (0.5f + (float)(b->scales[sub8] >> 4))   * 0.25f;
    } else if constexpr (GTYPE == q4iq::GGML_TYPE_IQ3_S) {
        const q4iq::block_iq3_s* b = reinterpret_cast<const q4iq::block_iq3_s*>(row_ptr) + kbx;
        const int iqs = sub8 * 2;
        const int2 qs_packed = make_int2(q4iq::get_int_b2(b->qs, iqs), q4iq::get_int_b2(b->qs, iqs + 1));
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        const int qh = b->qh[sub8];
        const int signs32 = q4iq::get_int_b2(b->signs, sub8);
        const uint8_t* signs8 = reinterpret_cast<const uint8_t*>(&signs32);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int g0 = (int)q4iq::iq3s_grid[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100)];
            const int g1 = (int)q4iq::iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100)];
            const int s0 = __vcmpne4(((signs8[l] & 0x03) << 7) | ((signs8[l] & 0x0C) << 21), 0);
            const int s1 = __vcmpne4(((signs8[l] & 0x30) << 3) | ((signs8[l] & 0xC0) << 17), 0);
            d.v[2 * l + 0] = __vsub4(g0 ^ s0, s0);
            d.v[2 * l + 1] = __vsub4(g1 ^ s1, s1);
        }
        d.p0 = __half2float(b->d) * (float)(1 + 2 * ((b->scales[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F));
    } else if constexpr (GTYPE == q4iq::GGML_TYPE_Q4_K) {
        const q4iq::block_q4_K* b = reinterpret_cast<const q4iq::block_q4_K*>(row_ptr) + kbx;
        const int chunk = sub8 >> 1;
        const int shift = (sub8 & 1) * 4;
        uint8_t sc, m;
        q4iq::get_scale_min_k4(sub8, b->scales, sc, m);
        const float2 dm = __half22float2(b->dm);
        d.p0 = dm.x * (float)sc;
        d.p1 = dm.y * (float)m;
        const int* q4 = reinterpret_cast<const int*>(b->qs + chunk * 32);
        #pragma unroll
        for (int i = 0; i < 8; ++i) d.v[i] = (q4[i] >> shift) & 0x0F0F0F0F;
    } else if constexpr (GTYPE == q4iq::GGML_TYPE_Q5_K) {
        const q4iq::block_q5_K* b = reinterpret_cast<const q4iq::block_q5_K*>(row_ptr) + kbx;
        const int chunk = sub8 >> 1;
        const int shift = (sub8 & 1) * 4;
        uint8_t sc, m;
        q4iq::get_scale_min_k4(sub8, b->scales, sc, m);
        const float2 dm = __half22float2(b->dm);
        d.p0 = dm.x * (float)sc;
        d.p1 = dm.y * (float)m;
        const uint32_t* ql = reinterpret_cast<const uint32_t*>(b->qs + chunk * 32);
        const uint32_t* qh = reinterpret_cast<const uint32_t*>(b->qh);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t lo = (ql[i] >> shift) & 0x0F0F0F0Fu;
            uint32_t hi_bit = ((qh[i] >> sub8) << 4) & 0x10101010u;
            d.v[i] = (int)(lo | hi_bit);
        }
    } else if constexpr (GTYPE == q4iq::GGML_TYPE_Q6_K) {
        const q4iq::block_q6_K* b = reinterpret_cast<const q4iq::block_q6_K*>(row_ptr) + kbx;
        const int ip = sub8 >> 2;
        const int qg = sub8 & 3;
        const int ql_off = 64 * ip + 32 * (qg & 1);
        const int ql_sh = (qg >= 2) ? 4 : 0;
        const int qh_off = 32 * ip;
        const int qh_sh = 2 * qg;
        const float d6 = __half2float(b->d);
        d.p0 = d6 * (float)b->scales[2 * sub8 + 0];
        d.p1 = d6 * (float)b->scales[2 * sub8 + 1];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int ql_w = q4iq::get_int_b2(b->ql + ql_off, i);
            int qh_w = q4iq::get_int_b2(b->qh + qh_off, i);
            int lo = (ql_w >> ql_sh) & 0x0F0F0F0F;
            int hi = ((qh_w >> qh_sh) << 4) & 0x30303030;
            d.v[i] = __vsub4(lo | hi, 0x20202020);
        }
    } else if constexpr (GTYPE == q4iq::GGML_TYPE_Q4_0) {
        const q4iq::block_q4_0* b = reinterpret_cast<const q4iq::block_q4_0*>(row_ptr) + kbx * 8 + sub8;
        d.p0 = __half2float(b->d);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q = q4iq::get_int_b2(b->qs, i);
            d.v[i]     = (q >> 0) & 0x0F0F0F0F;  // paired with words 0..3
            d.v[i + 4] = (q >> 4) & 0x0F0F0F0F;  // paired with words 4..7
        }
    } else if constexpr (GTYPE == q4iq::GGML_TYPE_Q8_0) {
        const q4iq::block_q8_0* b = reinterpret_cast<const q4iq::block_q8_0*>(row_ptr) + kbx * 8 + sub8;
        d.p0 = __half2float(b->d);
        #pragma unroll
        for (int i = 0; i < 8; ++i) d.v[i] = q4iq::get_int_b2(b->qs, i);
    } else if constexpr (GTYPE == q4iq::GGML_TYPE_IQ4_XS) {
        const q4iq::block_iq4_xs* b = reinterpret_cast<const q4iq::block_iq4_xs*>(row_ptr) + kbx;
        const int ls = ((b->scales_l[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F)
                     | (((b->scales_h >> (2 * sub8)) & 0x03) << 4);
        d.p0 = __half2float(b->d) * (float)(ls - 32);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int2 t = q4iq::get_int_from_table_16(q4iq::get_int_b4(b->qs, sub8 * 4 + j));
            d.v[j]     = t.x; // words 0..3
            d.v[j + 4] = t.y; // words 4..7
        }
    }
}

// Accumulate one decoded weight slice against one token's q8 words, matching
// the exact float expression of the Phase 1 dot256_sub8_* helper.
template<int GTYPE>
__device__ __forceinline__ void mmvq_accum(const SliceDec& d, const int* w, const half2 ds2, float& acc) {
    if constexpr (GTYPE == q4iq::GGML_TYPE_IQ2_S) {
        int sumi0 = 0, sumi1 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) sumi0 = __dp4a(d.v[i], w[i], sumi0);
        #pragma unroll
        for (int i = 4; i < 8; ++i) sumi1 = __dp4a(d.v[i], w[i], sumi1);
        const float db = d.p0, ls0 = d.p1, ls1 = d.p2;
        acc += db * __low2float(ds2) * ((float)sumi0 * ls0 + (float)sumi1 * ls1);
    } else if constexpr (GTYPE == q4iq::GGML_TYPE_Q6_K) {
        int s0 = 0, s1 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s0 = __dp4a(d.v[i],     w[i],     s0);
            s1 = __dp4a(d.v[i + 4], w[i + 4], s1);
        }
        const float d8 = __low2float(ds2);
        acc += d8 * (d.p0 * (float)s0 + d.p1 * (float)s1);
    } else if constexpr (GTYPE == q4iq::GGML_TYPE_Q4_0) {
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sumi = __dp4a(d.v[i], w[i], sumi);
        const float2 ds8 = __half22float2(ds2);
        acc += d.p0 * ((float)sumi * ds8.x - 8.0f * ds8.y);
    } else if constexpr (GTYPE == q4iq::GGML_TYPE_Q4_K || GTYPE == q4iq::GGML_TYPE_Q5_K) {
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sumi = __dp4a(d.v[i], w[i], sumi);
        const float2 ds8 = __half22float2(ds2);
        acc += d.p0 * ds8.x * (float)sumi - d.p1 * ds8.y;
    } else {
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sumi = __dp4a(d.v[i], w[i], sumi);
        acc += d.p0 * __low2float(ds2) * (float)sumi;
    }
}

template<int GTYPE, int BMAX, int RL, int SPLIT_SB0 = 1, int MINB = (SPLIT_SB0 ? ((BMAX >= 16) ? 1 : 2) : 2)>
__global__ void __launch_bounds__(256, MINB) k_mmvq_smem2(
    const uint8_t* __restrict__ W,          // [N, row_bytes]
    const uint8_t* __restrict__ X_q8p,      // [BMAX, K/32] x 48 bytes
    void* __restrict__ Y,                   // [BMAX, N] bf16 or f32
    int N, int K, size_t row_bytes, int active_B, int out_f32
) {
    constexpr int ROWS_PER_BLOCK = 32 * RL;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 3;
    const int sub8 = lane & 7;
    const int n_blks = K >> 5;
    const int n_sb = K >> 8;

    const int row0 = blockIdx.x * ROWS_PER_BLOCK;
    int row[RL];
    bool row_ok[RL];
    const uint8_t* rp[RL];
    #pragma unroll
    for (int r = 0; r < RL; ++r) {
        row[r] = row0 + (wid * 4 + grp) * RL + r;
        row_ok[r] = row[r] < N;
        rp[r] = W + (size_t)(row_ok[r] ? row[r] : (N - 1)) * row_bytes;
    }

    __shared__ __align__(16) uint8_t sx[BMAX * 8 * Q8PAD_BYTES];

    constexpr int NACC = SPLIT_SB0 ? 4 : 1;
    float acc[RL][NACC][BMAX];
    #pragma unroll
    for (int r = 0; r < RL; ++r)
        #pragma unroll
        for (int s = 0; s < NACC; ++s)
            #pragma unroll
            for (int t = 0; t < BMAX; ++t) acc[r][s][t] = 0.0f;

    constexpr int U4_PER_TOKEN = 8 * Q8PAD_BYTES / 16; // 24
    constexpr int TOTAL_U4 = BMAX * U4_PER_TOKEN;

    for (int kb0 = 0; kb0 < n_sb; kb0 += 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kbx = kb0 + j;
            if (kbx < n_sb) {
                // ---- stage padded X chunk (384 B per token) ----
                #pragma unroll
                for (int i = 0; i < (TOTAL_U4 + 255) / 256; ++i) {
                    const int idx = tid + i * 256;
                    if (idx < TOTAL_U4) {
                        const int t = idx / U4_PER_TOKEN;
                        const int c = idx - t * U4_PER_TOKEN;
                        uint4 v = make_uint4(0u, 0u, 0u, 0u);
                        if (t < active_B) {
                            const uint8_t* src = X_q8p + ((size_t)t * n_blks + (size_t)kbx * 8) * Q8PAD_BYTES;
                            v = *reinterpret_cast<const uint4*>(src + c * 16);
                        }
                        *reinterpret_cast<uint4*>(sx + (size_t)t * (8 * Q8PAD_BYTES) + c * 16) = v;
                    }
                }
                __syncthreads();

                // ---- decode weights for RL rows ----
                SliceDec dec[RL];
                #pragma unroll
                for (int r = 0; r < RL; ++r) {
                    mmvq_decode<GTYPE>(rp[r], kbx, sub8, dec[r]);
                }

                // ---- exact per-token accumulation ----
                #pragma unroll
                for (int t = 0; t < BMAX; ++t) {
                    const uint8_t* xp = sx + (size_t)t * (8 * Q8PAD_BYTES) + sub8 * Q8PAD_BYTES;
                    const int4 wa = *reinterpret_cast<const int4*>(xp);
                    const int4 wb = *reinterpret_cast<const int4*>(xp + 16);
                    const int w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
                    const half2 ds2 = *reinterpret_cast<const half2*>(xp + 32);
                    #pragma unroll
                    for (int r = 0; r < RL; ++r) {
                        mmvq_accum<GTYPE>(dec[r], w, ds2, acc[r][SPLIT_SB0 ? j : 0][t]);
                    }
                }
                __syncthreads();
            }
        }
    }

    // ---- exact butterfly reduction (off = 16, 8, 4, 2, 1) ----
    #pragma unroll
    for (int r = 0; r < RL; ++r) {
        #pragma unroll
        for (int t = 0; t < BMAX; ++t) {
            float v;
            if constexpr (SPLIT_SB0) {
                const float p0 = acc[r][0][t], p1 = acc[r][1][t], p2 = acc[r][2][t], p3 = acc[r][3][t];
                const float v0 = p0 + p2, v1 = p1 + p3;
                v = v0 + v1;
            } else {
                v = acc[r][0][t];
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (sub8 == 0 && row_ok[r] && t < active_B) {
                if (out_f32) reinterpret_cast<float*>(Y)[(size_t)t * N + row[r]] = v;
                else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row[r]] = __float2bfloat16(v);
            }
        }
    }
}

} // namespace glimmer
