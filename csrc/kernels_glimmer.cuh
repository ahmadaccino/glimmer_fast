#pragma once
// Muse-Glimmer-1.5-30B target-model + DFlash-2 drafter CUDA kernels that are
// not quantized matmuls (those live in quant_matvec.cuh / ggml_iq_common.cuh).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

#include "glimmer_format.hpp"
#include "quant_matvec.cuh"

namespace glimmer {

// Double-precision RoPE inverse frequencies for Muse-Glimmer theta=500000
// (head_dim 128), plus qwen4_fast's double 2*pi range reduction + SFU sincos.
__constant__ double c_glimmer_rope_inv_freq_128[64] = {
    1.00000000000000000e+00, 8.14617233856544720e-01, 6.63601237696088475e-01, 5.40581004635766971e-01,
    4.40366602671780460e-01, 3.58730223751289934e-01, 2.92227822573015106e-01, 2.38053820480350703e-01,
    1.93922744748685760e-01, 1.57972809909043166e-01, 1.28687373432650520e-01, 1.04830952177969963e-01,
    8.53971002857656092e-02, 6.95659496141603217e-02, 5.66696214452910435e-02, 4.61640502654605198e-02,
    3.76060309308639332e-02, 3.06345208932240418e-02, 2.49554086705586937e-02, 2.03291059809701559e-02,
    1.65604400809944464e-02, 1.34904198902267482e-02, 1.09895285345398257e-02, 8.95225933619439931e-03,
    7.29266473721710846e-03, 5.94073037567496680e-03, 4.83942134571989282e-03, 3.94227603011665633e-03,
    3.21144599475259133e-03, 2.61609925292503528e-03, 2.13111953691196530e-03, 1.73604670217686590e-03,
    1.41421356237309503e-03, 1.15204274026278080e-03, 9.38473870357380132e-04, 7.64496988317174661e-04,
    6.22772421914595986e-04, 5.07321147662209205e-04, 4.13272549985516503e-04, 3.36658941498042060e-04,
    2.74248175676207299e-04, 2.23407290259555714e-04, 1.81991428814625464e-04, 1.48253354326570463e-04,
    1.20769737411465043e-04, 9.83811094237089097e-05, 8.01429472224797935e-05, 6.52858259794875475e-05,
    5.31829589694498900e-05, 4.33237549239993830e-05, 3.52922773964672333e-05, 2.87496973892079923e-05,
    2.34199989614093415e-05, 1.90783347708664297e-05, 1.55415402976323441e-05, 1.26604065671272808e-05,
    1.03133853772124596e-05, 8.40146146768134995e-06, 6.84397530115492837e-06, 5.57522022840934022e-06,
    4.54167048060786952e-06, 3.69972304400070692e-06, 3.01385815213917078e-06, 2.45514079113160887e-06,
};
__device__ __forceinline__ void glimmer_rope_sincos_f64(double ang, float& sn, float& cs) {
    constexpr double INV_2PI = 0.159154943091895335768883763372514;
    constexpr double TWO_PI  = 6.283185307179586476925286766559006;
    double turns = ang * INV_2PI;
    double frac  = turns - floor(turns);
    __sincosf((float)(frac * TWO_PI), &sn, &cs);
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + __expf(-x)); }

// ---------------------------------------------------------------------------
// RMSNorm: weighted or weightless; optional residual add (out = residual + norm(x)).
// In normal mode out = norm(x) (out may alias x). In residual mode out is the
// residual stream updated in place. Grid: rows, Block: 256.
// ---------------------------------------------------------------------------
template<bool WEIGHTED, bool ADD_RESIDUAL>
__global__ void __launch_bounds__(256) k_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows, int H, float eps
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * H;
    __nv_bfloat16* orow = out + (size_t)row * H;

    float ss = 0.0f;
    for (int k = tid; k < H; k += 256) {
        const float v = bf16_to_f32(xr[k]);
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4);
        v += __shfl_xor_sync(0xFFu, v, 2);
        v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) sm[0] = rsqrtf(v * (1.0f / (float)H) + eps);
    }
    __syncthreads();
    const float inv = sm[0];

    for (int k = tid; k < H; k += 256) {
        float v = bf16_to_f32(xr[k]) * inv;
        if constexpr (WEIGHTED) v *= w[k];
        const __nv_bfloat16 nb = f32_to_bf16(v);
        if constexpr (ADD_RESIDUAL) {
            const float r = bf16_to_f32(orow[k]);
            orow[k] = f32_to_bf16(r + bf16_to_f32(nb));
        } else {
            orow[k] = nb;
        }
    }
}

// ---------------------------------------------------------------------------
// Per-head Q/K RMSNorm + optional rotate-half RoPE.
// Input raw [B, n_heads*128] -> output [B, n_heads*128] (BF16). Grid: (B, n_heads),
// Block: 128. `pos_base_ptr` device scalar (or pos_base_imm if ptr null).
// Weight `w` is [128] F32; for target Q it is 3.87 folded in GGUF; for drafter
// q_norm/k_norm it is the learned learned norm weight. Pass w=nullptr for
// weightless (equivalent to weight=1).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_qknorm_rope(
    const __nv_bfloat16* __restrict__ raw,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    const int* __restrict__ pos_base_ptr,
    int pos_base_imm,
    int B, int n_heads, int apply_rope, float rope_theta, float eps
) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    if (b >= B || h >= n_heads) return;

    const int pos = ((pos_base_ptr != nullptr) ? pos_base_ptr[0] : pos_base_imm) + b;
    const size_t base = ((size_t)b * n_heads + h) * 128;
    float v = bf16_to_f32(raw[base + d]);

    // sum of squares over 128 threads (4 warps)
    float ss = v * v;
    ss = warp_reduce_sum(ss);
    __shared__ float sm[4];
    const int wid = d >> 5;
    if ((d & 31) == 0) sm[wid] = ss;
    __syncthreads();
    if (d == 0) {
        float s = sm[0] + sm[1] + sm[2] + sm[3];
        sm[0] = rsqrtf(s * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    float nv = v * inv;
    if (w != nullptr) nv *= w[d];
    // Match llama.cpp/HF: RMSNorm produces BF16 before RoPE.
    nv = bf16_to_f32(f32_to_bf16(nv));

    __shared__ float sbuf[128];
    if (apply_rope) {
        sbuf[d] = nv;
        __syncthreads();
        const int pair = d & 63;
        // Muse-Glimmer uses theta=500000; drafter also uses theta=500000.
        const double inv_freq = (rope_theta == ROPE_THETA)
            ? c_glimmer_rope_inv_freq_128[pair]
            : pow((double)rope_theta, -(double)(2 * pair) / 128.0);
        const double ang = (double)pos * inv_freq;
        float sn = 0.0f, cs = 0.0f;
        glimmer_rope_sincos_f64(ang, sn, cs);
        const float xr = (d < 64) ? (sbuf[d] * cs - sbuf[d + 64] * sn)
                                  : (sbuf[d] * cs + sbuf[d - 64] * sn);
        out[base + d] = f32_to_bf16(xr);
    } else {
        out[base + d] = f32_to_bf16(nv);
    }
}

// ---------------------------------------------------------------------------
// Elementwise ops
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_sigmoid_mul_inplace(
    __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ gate, int n
) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        a[i] = f32_to_bf16(bf16_to_f32(a[i]) * sigmoid_f32(bf16_to_f32(gate[i])));
    }
}

__global__ void __launch_bounds__(256) k_silu_mul(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int n
) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const float g = bf16_to_f32(gate[i]);
        const float u = bf16_to_f32(up[i]);
        out[i] = f32_to_bf16(silu_f32(g) * u);
    }
}

__global__ void __launch_bounds__(256) k_add_bf16_inplace(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int n
) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
    }
}

__global__ void __launch_bounds__(256) k_capture_tap(
    const __nv_bfloat16* __restrict__ x,   // [B, H]
    __nv_bfloat16* __restrict__ taps,      // [B, NUM_TAPS, H]
    int B, int H, int tap
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const __nv_bfloat16* src = x + (size_t)b * H;
    __nv_bfloat16* dst = taps + ((size_t)b * NUM_TAPS + tap) * H;
    for (int k = threadIdx.x; k < H; k += blockDim.x) dst[k] = src[k];
}

// Store normed+RoPE'd K and raw V for B consecutive positions into the target
// KV cache. Grid: B, Block: 256. Position base read from device scalar.
__global__ void __launch_bounds__(256) k_store_kv_cache(
    const __nv_bfloat16* __restrict__ ksrc, // [B, KV_DIM]
    const __nv_bfloat16* __restrict__ vsrc, // [B, KV_DIM]
    __nv_bfloat16* __restrict__ kdst,       // [max_seq, KV_DIM]
    __nv_bfloat16* __restrict__ vdst,       // [max_seq, KV_DIM]
    const int* __restrict__ pos_base_ptr,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int pos = pos_base_ptr[0] + b;
    const __nv_bfloat16* ks = ksrc + (size_t)b * KV_DIM;
    const __nv_bfloat16* vs = vsrc + (size_t)b * KV_DIM;
    __nv_bfloat16* kd = kdst + (size_t)pos * KV_DIM;
    __nv_bfloat16* vd = vdst + (size_t)pos * KV_DIM;
    for (int d = threadIdx.x; d < KV_DIM; d += blockDim.x) { kd[d] = ks[d]; vd[d] = vs[d]; }
}

// ---------------------------------------------------------------------------
// Target causal attention (optionally sliding-window 2048).
// Grid: (NUM_Q_HEADS=32, B), Block: 128 (4 warps). Each warp processes a
// strided subset of keys; online softmax with 128 output dims distributed 4
// per lane (lane covers dims lane*4..lane*4+3). Cache is BF16 [max_seq, KV_DIM].
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_attn_target(
    const __nv_bfloat16* __restrict__ q,        // [B, Q_DIM] (normed + RoPE)
    const __nv_bfloat16* __restrict__ k_cache,  // [max_seq, KV_DIM]
    const __nv_bfloat16* __restrict__ v_cache,  // [max_seq, KV_DIM]
    __nv_bfloat16* __restrict__ out,            // [B, Q_DIM]
    const int* __restrict__ pos_base_ptr,
    int pos_base_imm,
    int B, int sliding, int window
) {
    const int qh = blockIdx.x;
    const int b  = blockIdx.y;
    if (qh >= NUM_Q_HEADS || b >= B) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh / Q_PER_KV;
    const int pos = ((pos_base_ptr != nullptr) ? pos_base_ptr[0] : pos_base_imm) + b;
    const int start = sliding ? max(0, pos - window + 1) : 0;
    const int end = pos;

    const size_t qbase = ((size_t)b * Q_DIM) + (size_t)qh * 128 + lane * 4;
    float qv[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) qv[c] = bf16_to_f32(q[qbase + c]);

    float m = -1e30f, l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr float SCALE = 0.08838834764831845f; // 1/sqrt(128)

    for (int j = start + wid; j <= end; j += 4) {
        const size_t kbase = (size_t)j * KV_DIM + (size_t)kvh * 128 + lane * 4;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) dot = fmaf(qv[c], bf16_to_f32(k_cache[kbase + c]), dot);
        dot = warp_reduce_sum(dot) * SCALE;
        const float m_new = fmaxf(m, dot);
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float p = __expf(dot - m_new);
        l = l * alpha + p;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[c] = acc[c] * alpha + p * bf16_to_f32(v_cache[kbase + c]);
        }
        m = m_new;
    }

    __shared__ float s_acc[4][128];
    __shared__ float s_m[4], s_l[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) s_acc[wid][lane * 4 + c] = acc[c];
    if (lane == 0) { s_m[wid] = m; s_l[wid] = l; }
    __syncthreads();

    if (wid == 0) {
        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
        float gl = 0.0f;
        float go[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] <= 0.0f) continue;
            const float al = __expf(s_m[w] - gm);
            gl += s_l[w] * al;
            #pragma unroll
            for (int c = 0; c < 4; ++c) go[c] += s_acc[w][lane * 4 + c] * al;
        }
        const size_t obase = ((size_t)b * Q_DIM) + (size_t)qh * 128 + lane * 4;
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) out[obase + c] = f32_to_bf16(go[c] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// DFlash-2 drafter non-causal sliding-window GQA attention.
// q [16, DF_Q_DIM], k_block/v_block [16, DF_KV_DIM] (draft block tokens),
// ctx_k/v ring caches [DF_SLIDING_WINDOW, DF_KV_DIM] (last 2048 committed
// context tokens). Query b position = ctx_len + b. Non-causal (future block
// tokens are visible) with sliding window: key p allowed iff
// query_pos - key_pos < DF_SLIDING_WINDOW. Grid: (DF_NUM_Q_HEADS=32, 16),
// Block: 128.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_attn_dflash(
    const __nv_bfloat16* __restrict__ q,          // [16, DF_Q_DIM]
    const __nv_bfloat16* __restrict__ k_block,    // [16, DF_KV_DIM]
    const __nv_bfloat16* __restrict__ v_block,    // [16, DF_KV_DIM]
    const __nv_bfloat16* __restrict__ ctx_k,      // [DF_SLIDING_WINDOW, DF_KV_DIM]
    const __nv_bfloat16* __restrict__ ctx_v,      // [DF_SLIDING_WINDOW, DF_KV_DIM]
    __nv_bfloat16* __restrict__ out,              // [16, DF_Q_DIM]
    const int* __restrict__ ctx_len_ptr,
    int ctx_len_imm
) {
    const int qh = blockIdx.x;
    const int b  = blockIdx.y;
    if (qh >= DF_NUM_Q_HEADS || b >= DF_BLOCK_SIZE) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh / DF_Q_PER_KV; // 0..7

    const int ctx_len = (ctx_len_ptr != nullptr) ? ctx_len_ptr[0] : ctx_len_imm;
    const int qpos = ctx_len + b;
    const int kstart = max(0, qpos - (DF_SLIDING_WINDOW - 1));
    const int ctx_cnt = max(0, ctx_len - kstart);
    const int total = ctx_cnt + DF_BLOCK_SIZE;
    const int win_mask = DF_SLIDING_WINDOW - 1;

    const size_t qbase = ((size_t)b * DF_Q_DIM) + (size_t)qh * 128 + lane * 4;
    float qv[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) qv[c] = bf16_to_f32(q[qbase + c]);

    float m = -1e30f, l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr float SCALE = 0.08838834764831845f;

    for (int ii = wid; ii < total; ii += 4) {
        const __nv_bfloat16* kp;
        const __nv_bfloat16* vp;
        if (ii < ctx_cnt) {
            const int kpos = kstart + ii;
            const int slot = kpos & win_mask;
            const size_t off = (size_t)slot * DF_KV_DIM + (size_t)kvh * 128 + lane * 4;
            kp = ctx_k + off;
            vp = ctx_v + off;
        } else {
            const int tb = ii - ctx_cnt;
            const size_t off = (size_t)tb * DF_KV_DIM + (size_t)kvh * 128 + lane * 4;
            kp = k_block + off;
            vp = v_block + off;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) dot = fmaf(qv[c], bf16_to_f32(kp[c]), dot);
        dot = warp_reduce_sum(dot) * SCALE;
        const float m_new = fmaxf(m, dot);
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float p = __expf(dot - m_new);
        l = l * alpha + p;
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[c] = acc[c] * alpha + p * bf16_to_f32(vp[c]);
        m = m_new;
    }

    __shared__ float s_acc[4][128];
    __shared__ float s_m[4], s_l[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) s_acc[wid][lane * 4 + c] = acc[c];
    if (lane == 0) { s_m[wid] = m; s_l[wid] = l; }
    __syncthreads();

    if (wid == 0) {
        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
        float gl = 0.0f;
        float go[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] <= 0.0f) continue;
            const float al = __expf(s_m[w] - gm);
            gl += s_l[w] * al;
            #pragma unroll
            for (int c = 0; c < 4; ++c) go[c] += s_acc[w][lane * 4 + c] * al;
        }
        const size_t obase = ((size_t)b * DF_Q_DIM) + (size_t)qh * 128 + lane * 4;
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) out[obase + c] = f32_to_bf16(go[c] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// DFlash-2 grouped dynamic convolution (kernel=2, group=16, hidden=6656,
// coeff dim=1664). x [B, H] BF16, coeffs [B,1664] BF16, base [2,2,H] F32
// (flattened side*kernel+tap), output [B,H] BF16. side 0 = before attention/MLP,
// side 1 = after projection. Grid: B, Block: 256.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_dflash_grouped_conv(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ coeffs,
    const float* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    int B, int side
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int H = DF_HIDDEN_SIZE;
    const int G = DF_CONV_GROUPS;
    const __nv_bfloat16* xb = x + (size_t)b * H;
    __nv_bfloat16* ob = out + (size_t)b * H;
    for (int idx = threadIdx.x; idx < H; idx += 256) {
        const int g = idx >> 4; // group_size = 16
        const float c0 = bf16_to_f32(coeffs[(size_t)b * DF_CONV_COEFF_DIM + (size_t)(side * 2 + 0) * G + g]);
        const float c1 = bf16_to_f32(coeffs[(size_t)b * DF_CONV_COEFF_DIM + (size_t)(side * 2 + 1) * G + g]);
        const float b0 = base[(size_t)(side * 2 + 0) * H + idx];
        const float b1 = base[(size_t)(side * 2 + 1) * H + idx];
        float y = (b0 + c0) * bf16_to_f32(xb[idx]);
        if (b >= 1) {
            y = fmaf(b1 + c1, bf16_to_f32(x[(size_t)(b - 1) * H + idx]), y);
        }
        ob[idx] = f32_to_bf16(y);
    }
}

// Store normed+RoPE'd context K and raw V into the DFlash ring caches.
// k_ctx/v_ctx [n_tok, DF_KV_DIM] BF16; ring [DF_SLIDING_WINDOW, DF_KV_DIM].
__global__ void __launch_bounds__(256) k_dflash_store_ctx_ring(
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    __nv_bfloat16* __restrict__ ring_k,
    __nv_bfloat16* __restrict__ ring_v,
    const int* __restrict__ pos_base_ptr,
    int pos_base_imm,
    int n_tok
) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int pos = ((pos_base_ptr != nullptr) ? pos_base_ptr[0] : pos_base_imm) + t;
    const int slot = pos & (DF_SLIDING_WINDOW - 1);
    const __nv_bfloat16* ks = k_ctx + (size_t)t * DF_KV_DIM;
    const __nv_bfloat16* vs = v_ctx + (size_t)t * DF_KV_DIM;
    __nv_bfloat16* kd = ring_k + (size_t)slot * DF_KV_DIM;
    __nv_bfloat16* vd = ring_v + (size_t)slot * DF_KV_DIM;
    for (int d = threadIdx.x; d < DF_KV_DIM; d += blockDim.x) {
        kd[d] = ks[d];
        vd[d] = vs[d];
    }
}

// ---------------------------------------------------------------------------
// Top-16 over full-vocab F32 logits for each of `nrows` rows (used by the
// DFlash-2 drafter on rows 1..15 of its block). Output sorted descending.
// Grid: nrows, Block: 256. Uses ~32 KB shared memory.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_topk16_rows(
    const float* __restrict__ logits, // [nrows, V]
    float* __restrict__ out_vals,     // [nrows, 16]
    int64_t* __restrict__ out_ids,    // [nrows, 16]
    int nrows, int V
) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int tid = threadIdx.x;
    __shared__ float sv[256][16];
    __shared__ int   si[256][16];
    __shared__ float fv[16];
    __shared__ int   fi[16];
    const float NEG = -1e30f;

    #pragma unroll
    for (int k = 0; k < 16; ++k) { sv[tid][k] = NEG; si[tid][k] = -1; }
    const float* rowp = logits + (size_t)row * V;
    for (int idx = tid; idx < V; idx += 256) {
        const float val = rowp[idx];
        if (val <= sv[tid][15]) continue;
        int pos = 15;
        while (pos > 0 && val > sv[tid][pos - 1]) {
            sv[tid][pos] = sv[tid][pos - 1];
            si[tid][pos] = si[tid][pos - 1];
            --pos;
        }
        sv[tid][pos] = val;
        si[tid][pos] = idx;
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) { fv[k] = NEG; fi[k] = -1; }
        for (int t = 0; t < 256; ++t) {
            for (int k = 0; k < 16; ++k) {
                const float val = sv[t][k];
                if (val <= fv[15]) break;
                int pos = 15;
                while (pos > 0 && val > fv[pos - 1]) {
                    fv[pos] = fv[pos - 1];
                    fi[pos] = fi[pos - 1];
                    --pos;
                }
                fv[pos] = val;
                fi[pos] = si[t][k];
            }
        }
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            out_vals[(size_t)row * 16 + k] = fv[k];
            out_ids[(size_t)row * 16 + k] = (int64_t)fi[k];
        }
    }
}

// ---------------------------------------------------------------------------
// DFlash-2 greedy selector chain over the 15 prediction slots of a block-16
// draft. Grid: 1, Block: 512 (16 warps = one warp per top-16 candidate).
// block[0] = anchor; block[1+s] chosen greedily for s=0..14 using
//   score(c) = unary[s,c] + dot(succ_cb[cand], pred_cb[cur] * hproj[s])
// where pred_cb/succ_cb are BF16 dequantized codebooks [V, 256].
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512) k_dflash_selector_greedy(
    const int64_t* __restrict__ anchor_ptr,
    const int64_t* __restrict__ cand_ids,   // [15, 16]
    const float* __restrict__ unary,        // [15, 16]
    const __nv_bfloat16* __restrict__ hproj,// [16, 256] (row slots 0..15; use 1+s)
    const __nv_bfloat16* __restrict__ pred_cb, // [V, 256] BF16
    const __nv_bfloat16* __restrict__ succ_cb, // [V, 256] BF16
    int64_t* __restrict__ out_block         // [16]
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5; // 0..15
    const int lane = tid & 31;
    __shared__ int64_t s_cur;
    __shared__ float s_ph[256];
    __shared__ float s_scores[16];

    if (tid == 0) {
        s_cur = anchor_ptr[0];
        out_block[0] = s_cur;
    }
    __syncthreads();

    for (int s = 0; s < DF_PREDICT_SLOTS; ++s) {
        const int64_t pid = s_cur;
        if (tid < 256) {
            s_ph[tid] = bf16_to_f32(pred_cb[(size_t)pid * 256 + tid]) *
                        bf16_to_f32(hproj[(size_t)(s + 1) * 256 + tid]);
        }
        __syncthreads();
        const int64_t cid = cand_ids[(size_t)s * 16 + warp];
        float acc = 0.0f;
        const __nv_bfloat16* sp = succ_cb + (size_t)cid * 256;
        for (int j = lane; j < 256; j += 32) {
            acc = fmaf(bf16_to_f32(sp[j]), s_ph[j], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            s_scores[warp] = unary[(size_t)s * 16 + warp] + acc;
        }
        __syncthreads();
        if (tid == 0) {
            int best = 0;
            float best_sc = s_scores[0];
            #pragma unroll
            for (int k = 1; k < 16; ++k) {
                if (s_scores[k] > best_sc) { best_sc = s_scores[k]; best = k; }
            }
            const int64_t chosen = cand_ids[(size_t)s * 16 + best];
            s_cur = chosen;
            out_block[1 + s] = chosen;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// LM-head softcap + greedy argmax. logits [nrows, V] F32 ->
// out_ids[nrows] int64. Optionally writes softcapped logits to `out_logits`.
// Grid: nrows, Block: 1024.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(1024) k_softcap_argmax(
    const float* __restrict__ logits,
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_logits_opt,
    int nrows, int V, float scale, float cap
) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int tid = threadIdx.x;
    const float* rp = logits + (size_t)row * V;
    float best_v = -3.4e38f;
    int best_i = 0;
    for (int i = tid; i < V; i += 1024) {
        float y = rp[i] * scale;
        y = cap * tanhf(y / cap);
        if (out_logits_opt != nullptr) out_logits_opt[(size_t)row * V + i] = y;
        if (y > best_v) { best_v = y; best_i = i; }
    }
    __shared__ float smv[32];
    __shared__ int smi[32];
    const int wid = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { smv[wid] = best_v; smi[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < 32) ? smv[lane] : -3.4e38f;
        best_i = (lane < 32) ? smi[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) out_ids[row] = (int64_t)best_i;
    }
}

} // namespace glimmer
