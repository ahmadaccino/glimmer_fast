#pragma once
// RoPE layout conversion helpers.
//
// llama.cpp / meta-models Muse-Glimmer GGUF stores Q and K projection weights in
// the interleaved (NORM) rotary layout (llama.cpp `_unpermute_for_rope` converts
// HF's rotate-half layout -> GGUF interleaved layout at conversion time).
// qwen4_fast's CUDA RoPE kernels operate on the HF/GPT-NeoX rotate-half layout.
//
// This header provides the exact row permutation to convert GGUF interleaved
// rows back to rotate-half rows at load time, plus host reference RoPE helpers
// used by tests/test_glimmer_host.cpp to prove the equivalence.
//
// DFlash2 drafter GGUF (arch `dflash`) uses NEOX rotate-half directly and must
// NOT be permuted (confirmed by ggml-org/llama.cpp conversion/muse_glimmer.py).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace glimmer {

// GGUF interleaved row index -> rotate-half row index.
// For a head vector g[0..head_dim-1] stored interleaved ([re0,im0,re1,im1,...]),
// the rotate-half vector h[0..head_dim-1] is h[d] = g[perm_gguf_to_rotate_half(d)].
inline int perm_gguf_to_rotate_half(int head_dim, int d) {
    const int half = head_dim / 2;
    return (d < half) ? (2 * d) : (2 * (d - half) + 1);
}

// Inverse permutation: rotate-half row index -> GGUF interleaved row index.
inline int perm_rotate_half_to_gguf(int head_dim, int g) {
    const int half = head_dim / 2;
    return (g & 1) ? (half + (g >> 1)) : (g >> 1);
}

// Copy `n_heads * head_dim` matrix rows, applying the GGUF interleaved ->
// rotate-half row permutation independently inside each head. Quantized rows
// (row_bytes = K/blck * type_size) are moved verbatim, so all 13 GGML quant
// formats are preserved bit-for-bit.
inline void deinterleave_rope_rows_host(
    const uint8_t* src, uint8_t* dst,
    int n_heads, int head_dim, size_t row_bytes
) {
    for (int h = 0; h < n_heads; ++h) {
        const uint8_t* s = src + (size_t)h * head_dim * row_bytes;
        uint8_t* d = dst + (size_t)h * head_dim * row_bytes;
        for (int j = 0; j < head_dim; ++j) {
            const int p = perm_gguf_to_rotate_half(head_dim, j);
            std::memcpy(d + (size_t)j * row_bytes, s + (size_t)p * row_bytes, row_bytes);
        }
    }
}

// Inverse of deinterleave_rope_rows_host (rotate-half -> GGUF interleaved).
inline void interleave_rope_rows_host(
    const uint8_t* src, uint8_t* dst,
    int n_heads, int head_dim, size_t row_bytes
) {
    for (int h = 0; h < n_heads; ++h) {
        const uint8_t* s = src + (size_t)h * head_dim * row_bytes;
        uint8_t* d = dst + (size_t)h * head_dim * row_bytes;
        for (int g = 0; g < head_dim; ++g) {
            const int d_row = perm_rotate_half_to_gguf(head_dim, g);
            std::memcpy(d + (size_t)g * row_bytes, s + (size_t)d_row * row_bytes, row_bytes);
        }
    }
}

inline double rope_inv_freq(int head_dim, int pair, double theta) {
    return 1.0 / std::pow(theta, (2.0 * pair) / (double)head_dim);
}

// Apply standard HF rotate-half RoPE in-place to one head vector at `pos`.
inline void rope_rotate_half_ref(float* x, int head_dim, int pos, double theta) {
    const int half = head_dim / 2;
    std::vector<float> y(head_dim);
    for (int i = 0; i < half; ++i) {
        const double ang = (double)pos * rope_inv_freq(head_dim, i, theta);
        const float c = (float)std::cos(ang);
        const float s = (float)std::sin(ang);
        const float x0 = x[i], x1 = x[half + i];
        y[i]        = x0 * c - x1 * s;
        y[half + i] = x1 * c + x0 * s;
    }
    std::memcpy(x, y.data(), sizeof(float) * (size_t)head_dim);
}

// Apply the interleaved-pair rotary transform to one GGUF-layout head vector.
inline void rope_interleaved_ref(float* g, int head_dim, int pos, double theta) {
    const int half = head_dim / 2;
    std::vector<float> y(head_dim);
    for (int i = 0; i < half; ++i) {
        const double ang = (double)pos * rope_inv_freq(head_dim, i, theta);
        const float c = (float)std::cos(ang);
        const float s = (float)std::sin(ang);
        const float x0 = g[2 * i], x1 = g[2 * i + 1];
        y[2 * i]     = x0 * c - x1 * s;
        y[2 * i + 1] = x1 * c + x0 * s;
    }
    std::memcpy(g, y.data(), sizeof(float) * (size_t)head_dim);
}

} // namespace glimmer
