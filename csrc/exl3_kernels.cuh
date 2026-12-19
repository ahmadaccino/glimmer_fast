#pragma once
// Native sm_89 EXL3 Tensor-Core kernels for glimmer_fast.
//
// Arithmetic contract (kept identical for T=1 decode and T=16/32/64/128
// verify so speculative modes are 0-DIFF vs nospec):
//   - Input Hadamard: per row, per 128-block: xh = (x * suh) @ H_128,
//     scaled by 1/sqrt(128), in FP32 then rounded to FP16.
//   - GEMM: mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 accumulating
//     over K in increasing k-tile order. Rows are processed in 16-row tiles
//     (MT tiles per block); a single row's k-accumulation sequence is the
//     same for every MT template. Split-K partitions depend only on (K, Npad),
//     never on the token count. Epilogue reduces splits in fixed s order.
//   - Output Hadamard: per row, per 128-block of C: y = (C @ H_128) *
//     1/sqrt(128) * svh, then cast to BF16 (or FP32 for logits).
// All weight decoding uses the mul1 procedural codebook evaluated with the
// same fp16 FMA as exllamav3's decode_3inst<2>.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace glimmer {
namespace exl3k {

static constexpr float HAD_SCALE = 0.08838834764831845f; // 1/sqrt(128)

// 16-byte cp.async copy (sm_80+)
__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t s = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// mul1 codebook pair decode, bit-identical to exllamav3 decode_mul1_product_2
__device__ __forceinline__ __half2 mul1_decode_pair(uint32_t x0, uint32_t x1) {
    x0 *= 0x83DCD12Du;
    x1 *= 0x83DCD12Du;
    const uint32_t s0 = __dp4a(x0, 0x01010101u, 0x6400u);
    const uint32_t s1 = __dp4a(x1, 0x01010101u, 0x6400u);
    const uint32_t hbits = __byte_perm(s0, s1, 0x5410u);
    __half2 h01 = *reinterpret_cast<const __half2*>(&hbits);
    const __half inv = __ushort_as_half(0x1eeeu);
    const __half bias = __ushort_as_half(0xc931u);
    return __hfma2(h01, __halves2half2(inv, inv), __halves2half2(bias, bias));
}

// Decode one 16x16 trellis tile's B fragments for this lane.
//   MODE 0: 2.5 bpw (KA=2, mask 0xAAAA), 20 uint32 words
//   MODE 1: 3.0 bpw integer, 24 uint32 words
//   MODE 2: 6.0 bpw integer, 48 uint32 words
// wptr points to the tile's uint32 words (shared memory in the GEMM kernel,
// global memory in unit probes).
// out[0..3] = {frag0[0], frag0[1], frag1[0], frag1[1]} as packed half2.
template <int MODE>
__device__ __forceinline__ void decode_frag(const uint32_t* __restrict__ wptr, int lane, uint32_t out[4]) {
    uint32_t win[8];
    if constexpr (MODE == 0) {
        // Same extraction as exllamav3 dq8_half<2, mul1> (KA=2, bits2=5,
        // 20 words, gspan=24).
        const int t_offset = lane << 3;
        const int e7 = ((t_offset >> 1) + 4) * 5 + 128 * 5;
        const int e3 = e7 - 10;
        auto wrap20 = [](int i) { int m = i % 20; return m < 0 ? m + 20 : m; };
        const int lo7 = wrap20((e7 - 24) >> 5);
        const int hi7 = wrap20((e7 - 1) >> 5);
        const int s7 = (-e7) & 31;
        const int lo3 = wrap20((e3 - 24) >> 5);
        const int hi3 = wrap20((e3 - 1) >> 5);
        const int s3 = (-e3) & 31;
        const uint32_t t7 = __funnelshift_r(wptr[hi7], wptr[lo7], s7);
        const uint32_t t3 = __funnelshift_r(wptr[hi3], wptr[lo3], s3);
        win[7] = t7 & 0xFFFFu;
        win[6] = (t7 >> 3) & 0xFFFFu;
        win[5] = (t7 >> 5) & 0xFFFFu;
        win[4] = (t7 >> 8) & 0xFFFFu;
        win[3] = t3 & 0xFFFFu;
        win[2] = (t3 >> 3) & 0xFFFFu;
        win[1] = (t3 >> 5) & 0xFFFFu;
        win[0] = (t3 >> 8) & 0xFFFFu;
    } else if constexpr (MODE == 1) {
        // Same extraction as exllamav3 dq_dispatch_pre bits==3 (24 words).
        const int t_offset = lane << 3;
        const int b1 = (t_offset + 257) * 3;
        const int b0 = b1 - 16;
        const int b2 = b1 + 21;
        auto wrap24 = [](int i) { int m = i % 24; return m < 0 ? m + 24 : m; };
        const int i0 = wrap24(b0 >> 5);
        const int i1 = wrap24((b2 - 1) >> 5);
        const int s0 = (-b2) & 31;
        const uint32_t a = wptr[i0];
        const uint32_t b = wptr[i1];
        const uint32_t t7 = __funnelshift_r(b, a, s0);
        const uint32_t t3 = (uint32_t)((((uint64_t)a << 32) | (uint64_t)b) >> (s0 + 12));
        win[7] = t7 & 0xFFFFu;
        win[6] = (t7 >> 3) & 0xFFFFu;
        win[5] = (t7 >> 6) & 0xFFFFu;
        win[4] = (t7 >> 9) & 0xFFFFu;
        win[3] = t3 & 0xFFFFu;
        win[2] = (t3 >> 3) & 0xFFFFu;
        win[1] = (t3 >> 6) & 0xFFFFu;
        win[0] = (t3 >> 9) & 0xFFFFu;
    } else {
        // Same extraction as exllamav3 dq_dispatch_pre bits==6 (48 words).
        int idx2 = ((48 * lane + 1583) >> 5) - 48;
        int idx1 = idx2 - 1;
        int idx0 = idx1 ? (idx1 - 1) : 47;
        auto wrap48 = [](int i) { int m = i % 48; return m < 0 ? m + 48 : m; };
        idx0 = wrap48(idx0); idx1 = wrap48(idx1); idx2 = wrap48(idx2);
        const int sh = (lane & 1) ? 0 : 16;
        const uint32_t u0 = wptr[idx0];
        const uint32_t u1 = wptr[idx1];
        const uint32_t u2 = wptr[idx2];
        const uint32_t lo = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        const uint32_t m0 = __funnelshift_r(lo, mid, 18);
        win[7] = lo & 0xFFFFu;
        win[6] = (lo >> 6) & 0xFFFFu;
        win[5] = (lo >> 12) & 0xFFFFu;
        win[4] = m0 & 0xFFFFu;
        win[3] = (m0 >> 6) & 0xFFFFu;
        win[2] = (m0 >> 12) & 0xFFFFu;
        win[1] = (mid >> 4) & 0xFFFFu;
        win[0] = (mid >> 10) & 0xFFFFu;
    }
    const __half2 p01 = mul1_decode_pair(win[0], win[1]);
    const __half2 p23 = mul1_decode_pair(win[2], win[3]);
    const __half2 p45 = mul1_decode_pair(win[4], win[5]);
    const __half2 p67 = mul1_decode_pair(win[6], win[7]);
    out[0] = *reinterpret_cast<const uint32_t*>(&p01);
    out[1] = *reinterpret_cast<const uint32_t*>(&p23);
    out[2] = *reinterpret_cast<const uint32_t*>(&p45);
    out[3] = *reinterpret_cast<const uint32_t*>(&p67);
}

__device__ __forceinline__ void mma_m16n8k16(float c[4], uint32_t a0, uint32_t a1,
                                             uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 128-point Sylvester Hadamard across one warp: 4-point in-thread then
// 32-point butterfly via shfl_xor. Matches exllamav3 shuffle_had_f4x32.
__device__ __forceinline__ void had128_warp(float v[4], int lane) {
    const float s0 = v[0] + v[1];
    const float d0 = v[0] - v[1];
    const float s1 = v[2] + v[3];
    const float d1 = v[2] - v[3];
    v[0] = s0 + s1; v[1] = d0 + d1; v[2] = s0 - s1; v[3] = d0 - d1;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float sign = (lane & i) ? -1.0f : 1.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] = fmaf(v[j], sign, __shfl_xor_sync(0xFFFFFFFFu, v[j], i));
    }
}

// ---------------------------------------------------------------------------
// Input Hadamard: X (BF16, [B_actual, K]) -> Xh (FP16, tiled layout
// [K/16][B_pad][16], so each 16-row x 16-k A tile for the GEMM is contiguous).
//   Xh[kt, r, k%16] = ((X[r, k] * suh[k]) @ H_128) / sqrt(128), per 128-block
// Padding rows r >= B_actual are written as zeros.
// Grid: min(ceil(B_actual*(K/128)/8), 128) blocks, Block: 256 (8 warps)
// B_pad only sets the tiled Xh stride; padded rows are not written (the
// GEMM rows are independent and padding rows are ignored by the epilogue).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_exl3_input_had(
    const __nv_bfloat16* __restrict__ X,
    const __half* __restrict__ suh,
    __half* __restrict__ Xh,
    int B_actual, int B_pad, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kb_count = K >> 7;
    const int total = B_actual * kb_count;
    for (int task = blockIdx.x * 8 + warp; task < total; task += gridDim.x * 8) {
        const int row = task / kb_count;
        const int kb = task - row * kb_count;
        const int base = kb * 128 + lane * 4;
        const int kt = base >> 4;
        const int kin = base & 15;
        __half* dst = Xh + ((size_t)kt * B_pad + row) * 16 + kin;
        float v[4];
        const __nv_bfloat16* xr = X + (size_t)row * K + base;
        const __half* sr = suh + base;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] = __bfloat162float(xr[j]) * __half2float(sr[j]);
        had128_warp(v, lane);
        const __half2 h01 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
        const __half2 h23 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&h01);
        pack.y = *reinterpret_cast<const uint32_t*>(&h23);
        *reinterpret_cast<uint2*>(dst) = pack;
    }
}

// ---------------------------------------------------------------------------
// EXL3 Tensor-Core GEMM (partial sums, split-K)
//   partial[s][row][n] = Xh[row, :] @ W_inner[:, n]   (FP32)
// Grid: (n_blocks, k_splits), Block: WNT*32 (one warp per 16-column tile)
//   WNT=2 => N_TILE=32 (for Npad<=256), WNT=8 => N_TILE=128
//   MT in {1,2,4,8} 16-row tiles (M_PAD = MT*16)
// Shared memory: double-buffered A tile [2][MT*16][16] half
// ---------------------------------------------------------------------------
template <int MODE, int MT, int WNT>
__global__ __launch_bounds__(WNT * 32) void k_exl3_gemm(
    const __half* __restrict__ Xh,
    const uint32_t* __restrict__ trel,
    float* __restrict__ partial,
    int K, int Npad, int k_splits, int k_tiles
) {
    constexpr int WW = (MODE == 0) ? 20 : ((MODE == 1) ? 24 : 48);
    constexpr int WSTAGES = (MT >= 8) ? 8 : 12; // weight/A cp.async ring (lookahead WSTAGES-1)
    constexpr int A_TILE_HALVES = MT * 16 * 16;
    constexpr int CHUNKS = (WW * 4) / 16;      // 16B chunks per 16x16 weight tile
    __shared__ __align__(16) __half shA[WSTAGES][A_TILE_HALVES];
    __shared__ __align__(16) uint32_t shW[WNT][WSTAGES][WW];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tiles = Npad >> 4;
    const int nt = blockIdx.x * WNT + warp;
    if (nt >= n_tiles) return;

    const int kt0 = (int)(((long long)k_tiles * blockIdx.y) / k_splits);
    const int kt1 = (int)(((long long)k_tiles * (blockIdx.y + 1)) / k_splits);
    if (kt0 >= kt1) return;

    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(trel + (size_t)nt * WW);
    const size_t wstride_b = (size_t)n_tiles * WW * 4;

    float acc[MT][2][4];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[m][n][e] = 0.0f;

    // One cp.async group per k-tile: cooperative A tile (contiguous
    // [MT*16][16] halves from the tiled Xh layout) + this warp's weight tile.
    auto issue_stage = [&](int kt, int slot) {
        if (kt < kt1) {
            constexpr int NCHUNK = MT * 32;
            __half* dst = &shA[slot][0];
            const __half* gbase = Xh + (size_t)kt * (MT * 16) * 16;
            for (int idx = tid; idx < NCHUNK; idx += WNT * 32)
                cp_async_16(dst + idx * 8, gbase + idx * 8);
            const uint8_t* gw = wbase + (size_t)kt * wstride_b;
            for (int c = lane; c < CHUNKS; c += 32)
                cp_async_16(&shW[warp][slot][c * 4], gw + c * 16);
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int i = 0; i < WSTAGES - 1; ++i) issue_stage(kt0 + i, i);

    const int g = lane >> 2;
    const int t = lane & 3;
    const int crow = lane >> 2;
    const int ccol = (lane & 3) * 2;

    for (int kt = kt0; kt < kt1; ++kt) {
        const int rel = kt - kt0;
        const int slot = rel % WSTAGES;
        cp_async_wait<WSTAGES - 2>();
        __syncthreads();
        issue_stage(kt + WSTAGES - 1, (rel + WSTAGES - 1) % WSTAGES);

        uint32_t frag[4];
        decode_frag<MODE>(&shW[warp][slot][0], lane, frag);

        const uint32_t* abuf = reinterpret_cast<const uint32_t*>(&shA[slot][0]);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const uint32_t* Arow = abuf + mt * 128; // 256 half = 128 uint32
            const uint32_t a0 = Arow[g * 8 + t];
            const uint32_t a1 = Arow[(g + 8) * 8 + t];
            const uint32_t a2 = Arow[g * 8 + t + 4];
            const uint32_t a3 = Arow[(g + 8) * 8 + t + 4];
            mma_m16n8k16(acc[mt][0], a0, a1, a2, a3, frag[0], frag[1]);
            mma_m16n8k16(acc[mt][1], a0, a1, a2, a3, frag[2], frag[3]);
        }
    }

    const int m_pad = MT * 16;
    float* ps = partial + (size_t)blockIdx.y * m_pad * Npad;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const int col = nt * 16 + nh * 8 + ccol;
            const int r0 = mt * 16 + crow;
            const int r1 = r0 + 8;
            *reinterpret_cast<float2*>(ps + (size_t)r0 * Npad + col) =
                make_float2(acc[mt][nh][0], acc[mt][nh][1]);
            *reinterpret_cast<float2*>(ps + (size_t)r1 * Npad + col) =
                make_float2(acc[mt][nh][2], acc[mt][nh][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// Epilogue: reduce split-K partials in fixed order, apply output Hadamard +
// svh, cast to BF16 or F32. Grid: (Npad/128, B_actual), Block: 32
// ---------------------------------------------------------------------------
template <bool OUT_F32>
__global__ __launch_bounds__(32) void k_exl3_epilogue(
    const float* __restrict__ partial,
    int k_splits, int m_pad, int N, int Npad,
    const __half* __restrict__ svh,
    void* __restrict__ Y
) {
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    const int col = blk * 128 + lane * 4;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int s = 0; s < k_splits; ++s) {
        const float* p = partial + ((size_t)s * m_pad + row) * Npad + col;
        const float4 q = *reinterpret_cast<const float4*>(p);
        acc0 += q.x; acc1 += q.y; acc2 += q.z; acc3 += q.w;
    }
    float v[4] = {acc0, acc1, acc2, acc3};
    had128_warp(v, lane);
    uint2 svbits = *reinterpret_cast<const uint2*>(svh + col);
    const __half2 sv01 = *reinterpret_cast<const __half2*>(&svbits.x);
    const __half2 sv23 = *reinterpret_cast<const __half2*>(&svbits.y);
    const float s0 = __half2float(__low2half(sv01));
    const float s1 = __half2float(__high2half(sv01));
    const float s2 = __half2float(__low2half(sv23));
    const float s3 = __half2float(__high2half(sv23));
    v[0] = (v[0] * HAD_SCALE) * s0;
    v[1] = (v[1] * HAD_SCALE) * s1;
    v[2] = (v[2] * HAD_SCALE) * s2;
    v[3] = (v[3] * HAD_SCALE) * s3;

    if (col < N) {
        if constexpr (OUT_F32) {
            float* dst = reinterpret_cast<float*>(Y) + (size_t)row * N + col;
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(Y) + (size_t)row * N + col;
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(v[0], v[1]);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(v[2], v[3]);
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&b01),
                *reinterpret_cast<const uint32_t*>(&b23));
        }
    }
}

} // namespace exl3k
} // namespace glimmer
