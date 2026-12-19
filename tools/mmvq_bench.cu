// Microbenchmark for k_mmvq_smem.
// Usage: mmvq_bench <type> <N> <K> <B> <reps>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include "../csrc/mmvq_smem_v2.cuh"
using namespace glimmer;

template<int GT, int BMAX, int RL = ((BMAX == 1) ? 1 : 2), int SPLIT = 1, int MINB = (SPLIT ? ((RL >= 2 && BMAX >= 16) ? 1 : 2) : 2)>
static float run_bench(const uint8_t* dW, const uint8_t* dXq, void* dY,
                       int N, int K, size_t row_bytes, int active_B, int out_f32, int reps, const char* label) {
    constexpr int RPB = 32 * RL;
    int grid = (N + RPB - 1) / RPB;
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_mmvq_smem2<GT, BMAX, RL, SPLIT, MINB>, 256, 0);
    k_mmvq_smem2<GT, BMAX, RL, SPLIT, MINB><<<grid, 256>>>(dW, dXq, dY, N, K, row_bytes, active_B, out_f32);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("err %s: %s\n", label, cudaGetErrorString(e)); return -1; }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < reps; ++i)
        k_mmvq_smem2<GT, BMAX, RL, SPLIT, MINB><<<grid, 256>>>(dW, dXq, dY, N, K, row_bytes, active_B, out_f32);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1); ms /= reps;
    double wb = (double)N * row_bytes;
    printf("  %-10s BMAX=%2d RL=%d split=%d minb=%d occ=%d grid=%5d B=%2d: %8.3f ms  %7.1f GB/s\n", label, BMAX, RL, SPLIT, MINB, occ, grid, active_B, ms, wb / (ms * 1e6));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms;
}

template<int GT>
void bench_type(uint32_t gtype, int N, int K, int B, int reps) {
    size_t be = q4iq::ggml_blck_size(gtype), ts = q4iq::ggml_type_size(gtype);
    size_t row_bytes = (size_t)(K / be) * ts;
    size_t wbytes = (size_t)N * row_bytes;
    uint8_t* dW; uint8_t* dXq; void* dY;
    cudaMalloc(&dW, wbytes + 256);
    cudaMalloc(&dXq, (size_t)16 * (K / 32) * 48 + 256);
    cudaMalloc(&dY, (size_t)16 * N * 4 + 256);
    {
        std::vector<uint8_t> h(wbytes);
        uint32_t st = 12345;
        for (size_t i = 0; i < wbytes; ++i) { st = st * 1664525u + 1013904223u; h[i] = (uint8_t)(st >> 24); }
        for (size_t b = 0; b < wbytes / ts; ++b) { h[b*ts] = 0x00; h[b*ts+1] = 0x3C; }
        cudaMemcpy(dW, h.data(), wbytes, cudaMemcpyHostToDevice);
    }
    {
        std::vector<uint8_t> hx((size_t)16 * (K / 32) * 48, 0);
        uint32_t st = 777;
        for (size_t b = 0; b < (size_t)16 * (K / 32); ++b) {
            uint8_t* d = hx.data() + b * 48;
            for (int i = 0; i < 32; ++i) { st = st * 1664525u + 1013904223u; d[i] = (uint8_t)(int8_t)((int)((st >> 24) % 9) - 4); }
            half2 h = __floats2half2_rn(0.01f, 0.0f);
            memcpy(d + 32, &h, 4);
        }
        cudaMemcpy(dXq, hx.data(), hx.size(), cudaMemcpyHostToDevice);
    }
    printf("== type %s N=%d K=%d row_bytes=%zu wbytes=%.1f MB\n", q4iq::ggml_type_name(gtype), N, K, row_bytes, wbytes / 1e6);
    if (B <= 1) { run_bench<GT,1>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "mmvq_smem"); }
    if (B <= 1 && getenv("NOSPLIT1")) { run_bench<GT,1,1,0>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "nosplit1"); }
    else if (B <= 8) { run_bench<GT,8>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "mmvq_smem"); }
    else { run_bench<GT,16>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "mmvq_smem"); }
    if (getenv("NOSPLIT") && B > 1) {
        int grid = (N + 63) / 64;
        if (B <= 8) run_bench<GT,8,2,0>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "nosplit");
        else run_bench<GT,16,2,0>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "nosplit");
    }
    if (getenv("MINB3") && B > 1) {
        if (B <= 8) run_bench<GT,8,2,0,3>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "minb3");
        else run_bench<GT,16,2,0,3>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "minb3");
    }
    if (getenv("MINB4") && B > 1) {
        if (B <= 8) run_bench<GT,8,2,0,4>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "minb4");
        else run_bench<GT,16,2,0,4>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "minb4");
    }
    if (getenv("NOSPLIT1") && B > 1) {
        int grid = (N + 31) / 32;
        if (B <= 8) run_bench<GT,8,1,0>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "nosplit1");
        else run_bench<GT,16,1,0>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "nosplit1");
    }
    if (getenv("RL2") && B <= 1) {
        run_bench<GT,1,2,0>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "rl2");
    }
    if (getenv("RL1") && B > 1) {
        int grid = (N + 31) / 32;
        if (B <= 8) run_bench<GT,8,1>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "rl1");
        else run_bench<GT,16,1>(dW, dXq, dY, N, K, row_bytes, B, 0, reps, "rl1");
    }
    cudaFree(dW); cudaFree(dXq); cudaFree(dY);
}

int main(int argc, char** argv) {
    if (argc < 6) { printf("usage: mmvq_bench <type> <N> <K> <B> <reps>\n"); return 1; }
    std::string ts = argv[1];
    int N = atoi(argv[2]), K = atoi(argv[3]), B = atoi(argv[4]), reps = atoi(argv[5]);
    if (ts == "iq3xxs") bench_type<18>(q4iq::GGML_TYPE_IQ3_XXS, N, K, B, reps);
    else if (ts == "iq2s") bench_type<22>(q4iq::GGML_TYPE_IQ2_S, N, K, B, reps);
    else if (ts == "iq3s") bench_type<21>(q4iq::GGML_TYPE_IQ3_S, N, K, B, reps);
    else if (ts == "q5k") bench_type<13>(q4iq::GGML_TYPE_Q5_K, N, K, B, reps);
    else if (ts == "q4k") bench_type<12>(q4iq::GGML_TYPE_Q4_K, N, K, B, reps);
    else if (ts == "q40") bench_type<2>(q4iq::GGML_TYPE_Q4_0, N, K, B, reps);
    else if (ts == "q80") bench_type<8>(q4iq::GGML_TYPE_Q8_0, N, K, B, reps);
    else { printf("unknown type\n"); return 1; }
    return 0;
}
