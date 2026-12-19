#pragma once
// Quantized / BF16 / F32 matrix-vector and matrix-tile helpers for glimmer_fast.
// The 13 GGML quant dot-product kernels are the same qwen4_fast / GGML block
// arithmetic in ggml_iq_common.cuh (Q4_0, Q8_0, IQ4_NL, IQ4_XS, Q4_K, Q5_K,
// Q6_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

#include "glimmer_format.hpp"
#include "ggml_iq_common.cuh"

namespace glimmer {

using q4iq::block_q8_1;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

#define GLIMMER_DISPATCH_QUANT(GTYPE_VAR, MACRO_CALL) \
    switch (GTYPE_VAR) { \
        case q4iq::GGML_TYPE_Q8_0:    MACRO_CALL(q4iq::GGML_TYPE_Q8_0);    break; \
        case q4iq::GGML_TYPE_Q4_0:    MACRO_CALL(q4iq::GGML_TYPE_Q4_0);    break; \
        case q4iq::GGML_TYPE_IQ4_NL:  MACRO_CALL(q4iq::GGML_TYPE_IQ4_NL);  break; \
        case q4iq::GGML_TYPE_IQ4_XS:  MACRO_CALL(q4iq::GGML_TYPE_IQ4_XS);  break; \
        case q4iq::GGML_TYPE_Q4_K:    MACRO_CALL(q4iq::GGML_TYPE_Q4_K);    break; \
        case q4iq::GGML_TYPE_Q5_K:    MACRO_CALL(q4iq::GGML_TYPE_Q5_K);    break; \
        case q4iq::GGML_TYPE_Q6_K:    MACRO_CALL(q4iq::GGML_TYPE_Q6_K);    break; \
        case q4iq::GGML_TYPE_IQ3_S:   MACRO_CALL(q4iq::GGML_TYPE_IQ3_S);   break; \
        case q4iq::GGML_TYPE_IQ3_XXS: MACRO_CALL(q4iq::GGML_TYPE_IQ3_XXS); break; \
        case q4iq::GGML_TYPE_IQ2_S:   MACRO_CALL(q4iq::GGML_TYPE_IQ2_S);   break; \
        case q4iq::GGML_TYPE_IQ2_XS:  MACRO_CALL(q4iq::GGML_TYPE_IQ2_XS);  break; \
        case q4iq::GGML_TYPE_IQ2_XXS: MACRO_CALL(q4iq::GGML_TYPE_IQ2_XXS); break; \
        case q4iq::GGML_TYPE_IQ1_M:   MACRO_CALL(q4iq::GGML_TYPE_IQ1_M);   break; \
        default: break; \
    }

// ---------------------------------------------------------------------------
// Quantized multi-token MMVQ: Y[B_TOK, N] = W[N, K] @ X_q8[B_TOK, K/32]
// One warp computes one output row; 4 warps per block => 4 rows/block.
// K must be a multiple of 256 (all Muse-Glimmer projections satisfy this).
// Weight is read ONCE for all B_TOK tokens.
// ---------------------------------------------------------------------------
template<int GTYPE, int B_TOK, bool OUT_F32>
__global__ void __launch_bounds__(128) k_mmvq_warp(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, size_t row_bytes, int active_B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const uint8_t* rp = W + (size_t)row * row_bytes;
    const int n_sb = K >> 8;
    const int x_stride_blk = K >> 5;
    const int sub8 = lane & 7;
    const int sb0  = lane >> 3;

    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;

    for (int kbx = sb0; kbx < n_sb; kbx += 4) {
        q4iq::dot256_sub8_typed<GTYPE, B_TOK>(rp, kbx, sub8, X_q8, x_stride_blk, acc);
    }

    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(size_t)t * N + row] = acc[t];
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(acc[t]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dequantize a row tile [Ntile, K] of any GGML quant format into BF16 (row-major).
// Grid: (Ntile, K/256), Block: 32 (one warp per 256-element super-block).
// Used for (a) the cuBLAS BF16-TC path for prefill/verify B>16 and (b) selector
// predecessor/successor codebooks.
// ---------------------------------------------------------------------------
template<int GTYPE>
__global__ void __launch_bounds__(32) k_dequant_tile_bf16(
    const uint8_t* __restrict__ W,
    int row0, int Ntile, int K, size_t row_bytes,
    __nv_bfloat16* __restrict__ out
) {
    const int r = blockIdx.x;
    const int kbx = blockIdx.y;
    if (r >= Ntile) return;
    const int lane = threadIdx.x;
    const uint8_t* rp = W + (size_t)(row0 + r) * row_bytes;
    __shared__ half sh[256];
    q4iq::dequant256_warp32_to_half<GTYPE>(rp, kbx, sh, lane);
    __syncwarp();
    __nv_bfloat16* dst = out + (size_t)r * K + kbx * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = lane + i * 32;
        dst[k] = __float2bfloat16(__half2float(sh[k]));
    }
}

// ---------------------------------------------------------------------------
// Embedding gather: dequantize rows ids[t] of W[V, K] into BF16 [ntok, K].
// Grid: (ntok, K/256), Block: 32.
// ---------------------------------------------------------------------------
template<int GTYPE>
__global__ void __launch_bounds__(32) k_gather_rows_bf16(
    const uint8_t* __restrict__ W,
    const int64_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int ntok, int K, size_t row_bytes
) {
    const int t = blockIdx.x;
    const int kbx = blockIdx.y;
    if (t >= ntok) return;
    const int lane = threadIdx.x;
    const int64_t tok = ids[t];
    const uint8_t* rp = W + (size_t)tok * row_bytes;
    __shared__ half sh[256];
    q4iq::dequant256_warp32_to_half<GTYPE>(rp, kbx, sh, lane);
    __syncwarp();
    __nv_bfloat16* dst = out + (size_t)t * K + kbx * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = lane + i * 32;
        dst[k] = __float2bfloat16(__half2float(sh[k]));
    }
}

// DFlash-2 draft block embedding: slot 0 = anchor[0], slots 1..15 = MASK_TOKEN_ID,
// raw target token embedding table (no target embedding RMSNorm).
template<int GTYPE>
__global__ void __launch_bounds__(32) k_embed_dflash_block(
    const uint8_t* __restrict__ W,
    const int64_t* __restrict__ anchor,
    __nv_bfloat16* __restrict__ out,
    int K, size_t row_bytes
) {
    const int b = blockIdx.x;      // 0..DF_BLOCK_SIZE-1
    const int kbx = blockIdx.y;
    if (b >= DF_BLOCK_SIZE) return;
    const int lane = threadIdx.x;
    const int64_t tok = (b == 0) ? anchor[0] : DF_MASK_TOKEN_ID;
    const uint8_t* rp = W + (size_t)tok * row_bytes;
    __shared__ half sh[256];
    q4iq::dequant256_warp32_to_half<GTYPE>(rp, kbx, sh, lane);
    __syncwarp();
    __nv_bfloat16* dst = out + (size_t)b * K + kbx * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = lane + i * 32;
        dst[k] = __float2bfloat16(__half2float(sh[k]));
    }
}

// ---------------------------------------------------------------------------
// BF16 / F32 fallback MMV (needed if a GGUF stores a matrix in BF16/F32).
// Grid: N blocks, Block: 256. Reduces across K in shared memory per token.
// ---------------------------------------------------------------------------
template<int B_TOK, bool OUT_F32>
__global__ void __launch_bounds__(256) k_mmv_bf16(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* wr = W + (size_t)row * K;
    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;
    for (int k = tid; k < K; k += 256) {
        const float w = __bfloat162float(wr[k]);
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) acc[t] = fmaf(w, __bfloat162float(X[(size_t)t * K + k]), acc[t]);
        }
    }
    __shared__ float sm[8][B_TOK];
    const int wid = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        float v = warp_reduce_sum(acc[t]);
        if (lane == 0) sm[wid][t] = v;
    }
    __syncthreads();
    if (tid < 32) {
        for (int t = 0; t < active_B; ++t) {
            float v = (tid < 8) ? sm[tid][t] : 0.0f;
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (tid == 0) {
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)t * N + row] = v;
                else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(v);
            }
        }
    }
}

template<int B_TOK, bool OUT_F32>
__global__ void __launch_bounds__(256) k_mmv_f32(
    const float* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const float* wr = W + (size_t)row * K;
    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;
    for (int k = tid; k < K; k += 256) {
        const float w = wr[k];
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) acc[t] = fmaf(w, __bfloat162float(X[(size_t)t * K + k]), acc[t]);
        }
    }
    __shared__ float sm[8][B_TOK];
    const int wid = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        float v = warp_reduce_sum(acc[t]);
        if (lane == 0) sm[wid][t] = v;
    }
    __syncthreads();
    if (tid < 32) {
        for (int t = 0; t < active_B; ++t) {
            float v = (tid < 8) ? sm[tid][t] : 0.0f;
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (tid == 0) {
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)t * N + row] = v;
                else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(v);
            }
        }
    }
}

} // namespace glimmer
