#pragma once
// Phase 2 unified exact MMVQ kernel with shared-memory X_q8 staging.
//
// Keeps the *exact* arithmetic of the Phase 1 k_mmvq_warp kernel
// (q4iq::dot256_sub8_typed, per-lane modulo-4 super-block accumulation and the
// same butterfly warp reduction order), so:
//   - T=1 nospec tokens are bit-identical to Phase 1 MMVQ (llama.cpp parity holds),
//   - T=16/32/64/128 verify tokens are bit-identical to T=1 (0-DIFF).
// What changes is only data movement / parallelism:
//   - A block handles 32 weight rows (8 warps x 4 rows, one 8-lane group per row)
//     so each K-chunk's X_q8 tile (B tokens x 8 q8 blocks) is staged once in
//     shared memory and reused by all 32 rows, eliminating the 16x redundant
//     global X re-reads of k_mmvq_warp for B=16 verify.
//   - Up to 16 tokens are processed per pass (BMAX = 1 / 8 / 16); larger verify
//     widths run multiple 16-token passes.
//   - The per-lane fan-in is saved per (kbx mod 4) and reduced in the original
//     butterfly order (off = 16, 8, 4, 2, 1) at the end.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

#include "glimmer_format.hpp"
#include "ggml_iq_common.cuh"
#include "quant_matvec.cuh"

namespace glimmer {

static constexpr int MMVQ_ROWS_PER_BLOCK = 32; // 8 warps x 4 8-lane groups

template<int GTYPE, int BMAX>
__global__ void __launch_bounds__(256, 2) k_mmvq_smem(
    const uint8_t* __restrict__ W,          // [N, row_bytes]
    const q4iq::block_q8_1* __restrict__ X_q8, // [BMAX, K/32]
    void* __restrict__ Y,                   // [BMAX, N] bf16 or f32
    int N, int K, size_t row_bytes, int active_B, int out_f32
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 3;         // 0..3: row within warp
    const int sub8 = lane & 7;         // 0..7: 32-element subgroup of 256 block
    const int x_stride = K >> 5;       // q8 blocks per token row
    const int n_sb = K >> 8;

    const int row0 = blockIdx.x * MMVQ_ROWS_PER_BLOCK;
    const int row = row0 + wid * 4 + grp;
    const bool row_ok = row < N;
    const uint8_t* rp = W + (size_t)(row_ok ? row : (N - 1)) * row_bytes;

    __shared__ q4iq::block_q8_1 sx[BMAX * 8]; // one K-chunk (8 q8 blocks/token)

    float acc[4][BMAX];
    #pragma unroll
    for (int s = 0; s < 4; ++s)
        #pragma unroll
        for (int t = 0; t < BMAX; ++t) acc[s][t] = 0.0f;

    // Unroll by 4 super-blocks so acc[0..3] are statically indexed registers
    // (matches the modulo-4 super-block fan-in of the Phase 1 kernel).
    constexpr int U4_PER_TOKEN = 18; // 288 B / 16
    constexpr int TOTAL_U4 = BMAX * U4_PER_TOKEN;
    for (int kb0 = 0; kb0 < n_sb; kb0 += 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kbx = kb0 + j;
            if (kbx < n_sb) {
                // ---- stage X_q8 chunk for this super-block (288 B per token) ----
                #pragma unroll
                for (int i = 0; i < (TOTAL_U4 + 255) / 256; ++i) {
                    const int idx = tid + i * 256;
                    if (idx < TOTAL_U4) {
                        const int t = idx / U4_PER_TOKEN;
                        const int c = idx - t * U4_PER_TOKEN;
                        uint4 v = make_uint4(0u, 0u, 0u, 0u);
                        if (t < active_B) {
                            const uint8_t* src = reinterpret_cast<const uint8_t*>(
                                X_q8 + (size_t)t * x_stride + (size_t)kbx * 8);
                            v = *reinterpret_cast<const uint4*>(src + c * 16);
                        }
                        *reinterpret_cast<uint4*>(
                            reinterpret_cast<uint8_t*>(sx) + t * (8 * 36) + c * 16) = v;
                    }
                }
                __syncthreads();

                // ---- exact MMVQ dot for this (row, sub8) over super-block kbx ----
                // Helper indexes x_q8 + t * x_stride_blk + kbx * 8 + sub8; with the
                // staged chunk we want sx + t * 8 + sub8, so pass sx - kbx*8 and
                // x_stride_blk = 8 (final addresses stay inside sx).
                if (row_ok) {
                    const q4iq::block_q8_1* xadj = sx - (size_t)kbx * 8;
                    q4iq::dot256_sub8_typed<GTYPE, BMAX>(rp, kbx, sub8, xadj, 8, acc[j]);
                }
                __syncthreads();
            }
        }
    }

    // ---- reduce in the exact k_mmvq_warp butterfly order ----
    // Conceptual lane l = sb0*8 + sub8 held partial acc[sb0][t]; this kernel's
    // 8-lane group holds all four sb0 partials per sub8.
    #pragma unroll
    for (int t = 0; t < BMAX; ++t) {
        if (t >= active_B) break;
        const float p0 = acc[0][t], p1 = acc[1][t], p2 = acc[2][t], p3 = acc[3][t];
        // off=16: l ^ 16 flips sb0 bit 1
        const float v0 = p0 + p2, v1 = p1 + p3, v2 = p2 + p0, v3 = p3 + p1;
        // off=8: l ^ 8 flips sb0 bit 0
        float v = v0 + v1; // (v2+v3) is identical
        // off=4,2,1: l ^ 4/2/1 flips sub8 bits 2/1/0 -> shuffle within 8-lane group
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (sub8 == 0 && row_ok) {
            if (out_f32) {
                reinterpret_cast<float*>(Y)[(size_t)t * N + row] = v;
            } else {
                reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(v);
            }
        }
    }
}

} // namespace glimmer
