// Clock64 probe for k_mmvq_smem (IQ3_XXS, BMAX=16).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <vector>
#include "../csrc/mmvq_smem.cuh"
using namespace glimmer;

template<int GTYPE, int BMAX, int MODE>
__global__ void __launch_bounds__(256, 2) k_probe(
    const uint8_t* __restrict__ W, const q4iq::block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y, int N, int K, size_t row_bytes, int active_B,
    unsigned long long* cyc)
{
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 3, sub8 = lane & 7;
    const int x_stride = K >> 5, n_sb = K >> 8;
    const int row0 = blockIdx.x * MMVQ_ROWS_PER_BLOCK;
    const int row = row0 + wid * 4 + grp;
    const bool row_ok = row < N;
    const uint8_t* rp = W + (size_t)(row_ok ? row : (N - 1)) * row_bytes;
    __shared__ q4iq::block_q8_1 sx[BMAX * 8];
    float acc[4][BMAX];
    for (int s = 0; s < 4; ++s) for (int t = 0; t < BMAX; ++t) acc[s][t] = 0.f;
    unsigned long long t_stage = 0, t_comp = 0, t_sync = 0, t_fin = 0;
    constexpr int U4_PER_TOKEN = 18, TOTAL_U4 = BMAX * U4_PER_TOKEN;
    for (int kb0 = 0; kb0 < n_sb; kb0 += 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kbx = kb0 + j;
            if (kbx < n_sb) {
                unsigned long long a = clock64();
                #pragma unroll
                for (int i = 0; i < (TOTAL_U4 + 255) / 256; ++i) {
                    const int idx = tid + i * 256;
                    if (idx < TOTAL_U4) {
                        const int t = idx / U4_PER_TOKEN, c = idx - t * U4_PER_TOKEN;
                        uint4 v = make_uint4(0,0,0,0);
                        if (t < active_B) {
                            const uint8_t* src = reinterpret_cast<const uint8_t*>(X_q8 + (size_t)t * x_stride + (size_t)kbx * 8);
                            v = *reinterpret_cast<const uint4*>(src + c * 16);
                        }
                        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sx) + t * (8 * 36) + c * 16) = v;
                    }
                }
                unsigned long long b = clock64(); t_stage += b - a;
                __syncthreads();
                unsigned long long c2 = clock64(); t_sync += c2 - b;
                if (row_ok) {
                    if (MODE == 0) {
                        const q4iq::block_q8_1* xadj = sx - (size_t)kbx * 8;
                        q4iq::dot256_sub8_typed<GTYPE, BMAX>(rp, kbx, sub8, xadj, 8, acc[j]);
                    } else if (MODE == 1) {
                        // dp4a-only synthetic: same instruction count, no LDS
                        int gl[4] = {0x01020304, 0x05060708, 0x090a0b0c, 0x0d0e0f10};
                        int gh[4] = {0x11121314, 0x15161718, 0x191a1b1c, 0x1d1e1f20};
                        #pragma unroll
                        for (int t = 0; t < BMAX; ++t) {
                            int sumi = 0;
                            #pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                sumi = __dp4a(gl[l], 0x01010101 + t, sumi);
                                sumi = __dp4a(gh[l], 0x01010101 + t + l, sumi);
                            }
                            acc[j][t] += 0.001f * (float)sumi;
                        }
                    } else {
                        // LDS-only synthetic: same loads, minimal compute
                        const q4iq::block_q8_1* xadj = sx - (size_t)kbx * 8;
                        int s = 0;
                        #pragma unroll
                        for (int t = 0; t < BMAX; ++t) {
                            const q4iq::block_q8_1* bx = xadj + t * 8 + sub8;
                            #pragma unroll
                            for (int l = 0; l < 8; ++l) s += q4iq::get_int_b4(bx->qs, l);
                            s += (int)__low2float(bx->ds);
                        }
                        acc[j][0] += (float)s;
                    }
                }
                unsigned long long d2 = clock64(); t_comp += d2 - c2;
                __syncthreads();
                t_sync += clock64() - d2;
            }
        }
    }
    unsigned long long f0 = clock64();
    #pragma unroll
    for (int t = 0; t < BMAX; ++t) {
        if (t >= active_B) break;
        const float p0 = acc[0][t], p1 = acc[1][t], p2 = acc[2][t], p3 = acc[3][t];
        const float v0 = p0 + p2, v1 = p1 + p3;
        float v = v0 + v1;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (sub8 == 0 && row_ok) reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(v);
    }
    t_fin = clock64() - f0;
    if (tid == 0 && blockIdx.x == 0) { cyc[0] = t_stage; cyc[1] = t_comp; cyc[2] = t_sync; cyc[3] = t_fin; }
}

template<int MODE>
int run_main() {
    int N = 19968, K = 6656, B = 16;
    size_t row_bytes = (size_t)(K / 256) * 98;
    size_t wbytes = (size_t)N * row_bytes;
    uint8_t* dW; q4iq::block_q8_1* dXq; void* dY; unsigned long long* dC;
    cudaMalloc(&dW, wbytes + 256); cudaMalloc(&dXq, (size_t)16 * (K / 32) * 36 + 256);
    cudaMalloc(&dY, (size_t)16 * N * 4); cudaMalloc(&dC, 32);
    {
        std::vector<uint8_t> h(wbytes); uint32_t st = 12345;
        for (size_t i = 0; i < wbytes; ++i) { st = st * 1664525u + 1013904223u; h[i] = (uint8_t)(st >> 24); }
        for (size_t b = 0; b < wbytes / 98; ++b) { h[b*98] = 0; h[b*98+1] = 0x3C; }
        cudaMemcpy(dW, h.data(), wbytes, cudaMemcpyHostToDevice);
    }
    {
        std::vector<q4iq::block_q8_1> hx((size_t)16 * (K / 32));
        uint32_t st = 777;
        for (auto& b : hx) {
            b.ds = __floats2half2_rn(0.01f, 0.0f);
            for (int i = 0; i < 32; ++i) { st = st * 1664525u + 1013904223u; b.qs[i] = (int8_t)((st >> 24) % 9 - 4); }
        }
        cudaMemcpy(dXq, hx.data(), hx.size() * 36, cudaMemcpyHostToDevice);
    }
    int grid = (N + 31) / 32;
    k_probe<18,16,MODE><<<grid, 256>>>(dW, dXq, dY, N, K, row_bytes, B, dC);
    cudaDeviceSynchronize();
    k_probe<18,16,MODE><<<grid, 256>>>(dW, dXq, dY, N, K, row_bytes, B, dC);
    cudaDeviceSynchronize();
    unsigned long long h[4]; cudaMemcpy(h, dC, 32, cudaMemcpyDeviceToHost);
    printf("MODE=%d per-block cycles: stage=%llu comp=%llu sync=%llu fin=%llu\n", MODE, h[0], h[1], h[2], h[3]);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < 20; ++i) k_probe<18,16,MODE><<<grid, 256>>>(dW, dXq, dY, N, K, row_bytes, B, dC);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    printf("MODE=%d kernel: %.3f ms  %.1f GB/s\n", MODE, ms/20, (double)N*row_bytes/(ms/20*1e6));
    return 0;
}
int main() { run_main<0>(); run_main<1>(); run_main<2>(); return 0; }
