#pragma once
// Muse-Glimmer-1.5-30B + official DFlash-2 drafter architecture constants and
// GGML quantization type helpers for glimmer_fast.
//
// Target model facts verified against:
//   - AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF (cached IQ4_XS GGUF header +
//     tensor table, 731 tensors, architecture `muse-glimmer`)
//   - meta-models/Muse-Glimmer-1.5-30B config.json (text_config)
//   - meta-models/Muse-Glimmer-1.5-30B-assistant config.json (DFlash2DraftModel)
//   - ggml-org/Muse-Glimmer-1.5-30B-GGUF dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf
//     (architecture `dflash`, 81 tensors) and ggml-org/llama.cpp muse-glimmer.cpp,
//     dflash2.cpp, conversion/muse_glimmer.py.
#include <cstdint>
#include <cstddef>

namespace glimmer {

// ---------------------------------------------------------------------------
// Muse-Glimmer-1.5-30B dense text decoder (vision tower / mmproj ignored)
// ---------------------------------------------------------------------------
static constexpr int NUM_LAYERS      = 52;
static constexpr int HIDDEN_SIZE     = 6656;
static constexpr int INTERMEDIATE    = 19968;
static constexpr int VOCAB_SIZE      = 202048;

static constexpr int NUM_Q_HEADS     = 32;
static constexpr int NUM_KV_HEADS    = 2;
static constexpr int HEAD_DIM        = 128;
static constexpr int Q_DIM           = NUM_Q_HEADS * HEAD_DIM;     // 4096
static constexpr int KV_DIM          = NUM_KV_HEADS * HEAD_DIM;    // 256
static constexpr int Q_PER_KV        = NUM_Q_HEADS / NUM_KV_HEADS; // 16

static constexpr int SLIDING_WINDOW  = 2048;
static constexpr int FULL_ATTN_EVERY = 4; // layers l where (l + 1) % 4 == 0 are full, NoPE
static constexpr int NUM_FULL_LAYERS = NUM_LAYERS / FULL_ATTN_EVERY;          // 13
static constexpr int NUM_SWA_LAYERS  = NUM_LAYERS - NUM_FULL_LAYERS;          // 39

static constexpr float RMS_NORM_EPS   = 1e-5f; // pre-attn / pre-FFN / embed / final norm
static constexpr float POST_NORM_EPS  = 1e-8f; // post-attn / post-FFN sandwich norms
static constexpr float ROPE_THETA     = 500000.0f;
static constexpr float QK_SCALE_FACTOR = 3.87f; // absorbed into GGUF attn_q_norm.weight
static constexpr float LOGIT_SCALE    = 0.19611613513818404f; // 1/sqrt(hidden/256) = 1/sqrt(26)
static constexpr float LOGIT_SOFTCAP  = 20.0f;

// Target layer outputs tapped for the DFlash-2 encoder (HF 0-indexed layer outputs).
// Meta's drafter GGUF stores the same taps 1-indexed (before-layer inputs) as
// [2, 14, 26, 38, 50].
static constexpr int NUM_TAPS         = 5;
static constexpr int TAP_LAYERS[5]    = {1, 13, 25, 37, 49};
static constexpr int TAP_LAYERS_1IDX[5] = {2, 14, 26, 38, 50};

// ---------------------------------------------------------------------------
// Official DFlash-2 drafter (meta-models/Muse-Glimmer-1.5-30B-assistant)
// GGUF architecture name: `dflash`
// ---------------------------------------------------------------------------
static constexpr int DF_NUM_LAYERS    = 5;
static constexpr int DF_HIDDEN_SIZE   = 6656;
static constexpr int DF_INTERMEDIATE  = 19968;
static constexpr int DF_NUM_Q_HEADS   = 32;
static constexpr int DF_NUM_KV_HEADS  = 8;
static constexpr int DF_HEAD_DIM      = 128;
static constexpr int DF_Q_DIM         = DF_NUM_Q_HEADS * DF_HEAD_DIM;   // 4096
static constexpr int DF_KV_DIM        = DF_NUM_KV_HEADS * DF_HEAD_DIM;  // 1024
static constexpr int DF_Q_PER_KV      = DF_NUM_Q_HEADS / DF_NUM_KV_HEADS; // 4
static constexpr int DF_BLOCK_SIZE    = 16;
static constexpr int DF_PREDICT_SLOTS = DF_BLOCK_SIZE - 1;              // 15
static constexpr int64_t DF_MASK_TOKEN_ID = 201818;
static constexpr int DF_CONV_KERNEL   = 2;
static constexpr int DF_CONV_GROUP    = 16;
static constexpr int DF_CONV_GROUPS   = DF_HIDDEN_SIZE / DF_CONV_GROUP; // 416
static constexpr int DF_CONV_COEFF_DIM = 2 * DF_CONV_KERNEL * DF_CONV_GROUPS; // 1664
static constexpr int DF_SEL_RANK      = 256;
static constexpr int DF_SEL_TOPK      = 16;
static constexpr int DF_FC_IN_DIM     = NUM_TAPS * DF_HIDDEN_SIZE;      // 33280
static constexpr int DF_SLIDING_WINDOW = 2048;
static constexpr float DF_RMS_NORM_EPS = 1e-5f;
static constexpr float DF_ROPE_THETA   = 500000.0f;

// ---------------------------------------------------------------------------
// Verified layer schedule helpers
// ---------------------------------------------------------------------------
inline constexpr bool is_full_attn_layer(int layer) {
    return layer >= 0 && layer < NUM_LAYERS && ((layer + 1) % FULL_ATTN_EVERY) == 0;
}
inline constexpr bool is_swa_layer(int layer) {
    return layer >= 0 && layer < NUM_LAYERS && !is_full_attn_layer(layer);
}
inline constexpr bool layer_has_rope(int layer) {
    // Full-attention layers use layer_rope_theta = 0 (NoPE).
    return is_swa_layer(layer);
}
inline constexpr bool layer_uses_sliding_window(int layer) {
    return is_swa_layer(layer);
}
inline constexpr int tap_index_for_layer(int layer) {
    for (int i = 0; i < NUM_TAPS; ++i)
        if (TAP_LAYERS[i] == layer) return i;
    return -1;
}
inline constexpr bool is_tap_layer(int layer) { return tap_index_for_layer(layer) >= 0; }

// Quantization profile expectations for supported targets.
struct QuantProfile {
    const char* name;
    uint32_t qkv_q_type;     // attn_q / attn_k
    uint32_t v_type;         // attn_v
    uint32_t attn_out_type;  // attn_output + token_embd
    uint32_t lm_head_type;   // output.weight
};

// ---------------------------------------------------------------------------
// GGML tensor type IDs (matching gguf v3 / ggml spec) + block layout helpers.
// Also exposed in namespace q4iq because ggml_iq_common.cuh lives there.
// ---------------------------------------------------------------------------
} // namespace glimmer

namespace q4iq {

enum GgmlType : uint32_t {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
};

inline size_t ggml_blck_size(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_F64:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:     return 1;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL:  return 32;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:   return 256;
        default: return 0;
    }
}

inline size_t ggml_type_size(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32:     return 4;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:    return 2;
        case GGML_TYPE_F64:     return 8;
        case GGML_TYPE_I8:      return 1;
        case GGML_TYPE_I16:     return 2;
        case GGML_TYPE_I32:     return 4;
        case GGML_TYPE_I64:     return 8;
        case GGML_TYPE_Q4_0:    return 18;
        case GGML_TYPE_Q4_1:    return 20;
        case GGML_TYPE_Q5_0:    return 22;
        case GGML_TYPE_Q5_1:    return 24;
        case GGML_TYPE_Q8_0:    return 34;
        case GGML_TYPE_Q8_1:    return 36;
        case GGML_TYPE_IQ4_NL:  return 18;
        case GGML_TYPE_Q2_K:    return 84;
        case GGML_TYPE_Q3_K:    return 110;
        case GGML_TYPE_Q4_K:    return 144;
        case GGML_TYPE_Q5_K:    return 176;
        case GGML_TYPE_Q6_K:    return 210;
        case GGML_TYPE_Q8_K:    return 292;
        case GGML_TYPE_IQ2_XXS: return 66;
        case GGML_TYPE_IQ2_XS:  return 74;
        case GGML_TYPE_IQ2_S:   return 82;
        case GGML_TYPE_IQ3_XXS: return 98;
        case GGML_TYPE_IQ3_S:   return 110;
        case GGML_TYPE_IQ4_XS:  return 136;
        case GGML_TYPE_IQ1_S:   return 50;
        case GGML_TYPE_IQ1_M:   return 56;
        default: return 0;
    }
}

inline const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32:     return "F32";
        case GGML_TYPE_F16:     return "F16";
        case GGML_TYPE_BF16:    return "BF16";
        case GGML_TYPE_Q4_0:    return "Q4_0";
        case GGML_TYPE_Q4_K:    return "Q4_K";
        case GGML_TYPE_Q5_K:    return "Q5_K";
        case GGML_TYPE_Q6_K:    return "Q6_K";
        case GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
        case GGML_TYPE_IQ2_XS:  return "IQ2_XS";
        case GGML_TYPE_IQ2_S:   return "IQ2_S";
        case GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
        case GGML_TYPE_IQ3_S:   return "IQ3_S";
        case GGML_TYPE_IQ4_NL:  return "IQ4_NL";
        case GGML_TYPE_IQ4_XS:  return "IQ4_XS";
        case GGML_TYPE_Q8_0:    return "Q8_0";
        case GGML_TYPE_IQ1_S:   return "IQ1_S";
        case GGML_TYPE_IQ1_M:   return "IQ1_M";
        default: return "UNKNOWN";
    }
}

// The 13 quant formats reused from qwen4_fast's kernels_iq_w4 / ggml_iq_common.
inline bool quant_type_supported_for_matvec(uint32_t t) {
    switch (t) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ1_M:   return true;
        default: return false;
    }
}

} // namespace q4iq
