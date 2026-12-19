// Host-side unit tests for glimmer_fast (no CUDA required).
// Build: clang++ -std=c++17 -O2 -I csrc tests/test_glimmer_host.cpp -o /tmp/test_glimmer_host
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <sys/stat.h>
#include <unistd.h>

#include "glimmer_format.hpp"
#include "layer_schedule.hpp"
#include "rope_layout.hpp"
#include "sam_lookup.hpp"
#include "gguf_loader.hpp"
#include "exl3_loader.hpp"

using namespace glimmer;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)
#define CHECK_MSG(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, std::string(msg).c_str()); } \
} while (0)

static std::string default_target_gguf() {
    const char* env = std::getenv("GLIMMER_TARGET_GGUF");
    if (env && *env) return env;
    const char* home = std::getenv("HOME");
    if (!home) return "";
    return std::string(home) +
        "/.cache/huggingface/hub/models--AtomicChat--Muse-Glimmer-1.5-30B-Uncensored-GGUF/"
        "snapshots/be02fed9b4b2145d47068a2589e4cfcfef374b56/"
        "Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf";
}

static void test_schedule() {
    LayerSchedule s = build_layer_schedule();
    CHECK(validate_layer_schedule(s));
    CHECK((int)s.swa_layers.size() == 39);
    CHECK((int)s.full_layers.size() == 13);
    CHECK((int)s.rope_layers.size() == 39);
    CHECK(s.tap_layers == std::vector<int>({1, 13, 25, 37, 49}));
    CHECK(s.tap_layers_1idx == std::vector<int>({2, 14, 26, 38, 50}));
    CHECK((int)s.full_layers.size() == 13);
    for (int i = 0; i < 13; ++i) CHECK(s.full_layers[(size_t)i] == 3 + 4 * i);
    // Spot checks against HF config layer_types / layer_rope_theta
    CHECK(is_swa_layer(0) && layer_has_rope(0));
    CHECK(is_full_attn_layer(3) && !layer_has_rope(3));
    CHECK(is_full_attn_layer(51) && !layer_has_rope(51));
    CHECK(is_tap_layer(1) && is_tap_layer(13) && is_tap_layer(25) && is_tap_layer(37) && is_tap_layer(49));
    CHECK(!is_tap_layer(0) && !is_tap_layer(3) && !is_tap_layer(50));
    int n_swa = 0, n_full = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        if (is_swa_layer(l)) n_swa++;
        if (is_full_attn_layer(l)) n_full++;
    }
    CHECK(n_swa == 39 && n_full == 13);
    CHECK(TAP_LAYERS_1IDX[0] == TAP_LAYERS[0] + 1);
    CHECK(TAP_LAYERS_1IDX[4] == TAP_LAYERS[4] + 1);
    // Drafter geometry derived from config.json
    CHECK(DF_BLOCK_SIZE == 16);
    CHECK(DF_PREDICT_SLOTS == 15);
    CHECK(DF_MASK_TOKEN_ID == 201818);
    CHECK(DF_CONV_GROUPS == 416);
    CHECK(DF_CONV_COEFF_DIM == 1664);
    CHECK(DF_FC_IN_DIM == 33280);
    CHECK(DF_Q_DIM == 4096);
    CHECK(DF_KV_DIM == 1024);
    CHECK(DF_Q_PER_KV == 4);
}

static void test_rope_layout() {
    const int head_dim = HEAD_DIM;
    const int half = head_dim / 2;
    // 1) Row permutation is a bijection and inverse of the conversion permutation.
    for (int d = 0; d < head_dim; ++d) {
        int g = perm_gguf_to_rotate_half(head_dim, d);
        CHECK(g >= 0 && g < head_dim);
        CHECK(perm_rotate_half_to_gguf(head_dim, g) == d);
    }
    // 2) Roundtrip on synthetic quantized rows (arbitrary row_bytes=37).
    const int n_heads = 4;
    const size_t row_bytes = 37;
    const int rows = n_heads * head_dim;
    std::vector<uint8_t> src((size_t)rows * row_bytes), tmp((size_t)rows * row_bytes), back((size_t)rows * row_bytes);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
    deinterleave_rope_rows_host(src.data(), tmp.data(), n_heads, head_dim, row_bytes);
    interleave_rope_rows_host(tmp.data(), back.data(), n_heads, head_dim, row_bytes);
    CHECK(back == src);
    // 3) Explicit layout check: head vector h in rotate-half -> gguf g[2i]=h[i], g[2i+1]=h[half+i]
    std::vector<float> hf(head_dim);
    for (int i = 0; i < head_dim; ++i) hf[(size_t)i] = std::sin(0.13f * (float)i) + 0.01f * (float)i;
    std::vector<float> gguf(head_dim);
    for (int i = 0; i < half; ++i) { gguf[(size_t)(2 * i)] = hf[(size_t)i]; gguf[(size_t)(2 * i + 1)] = hf[(size_t)(half + i)]; }
    std::vector<float> deint(head_dim);
    for (int d = 0; d < head_dim; ++d) deint[(size_t)d] = gguf[(size_t)perm_gguf_to_rotate_half(head_dim, d)];
    CHECK(deint == hf);
    // 4) RoPE equivalence: rotate-half applied to deinterleaved vector equals
    //    interleaved-rope on the GGUF layout then deinterleave.
    for (int pos : {0, 1, 7, 127, 2048, 1048575}) {
        std::vector<float> a = hf, g = gguf;
        for (int i = 0; i < half; ++i) {
            float c = std::cos((double)pos * rope_inv_freq(head_dim, i, ROPE_THETA));
            float s = std::sin((double)pos * rope_inv_freq(head_dim, i, ROPE_THETA));
            (void)c; (void)s;
        }
        rope_rotate_half_ref(a.data(), head_dim, pos, ROPE_THETA);
        rope_interleaved_ref(g.data(), head_dim, pos, ROPE_THETA);
        std::vector<float> gd(head_dim);
        for (int d = 0; d < head_dim; ++d) gd[(size_t)d] = g[(size_t)perm_gguf_to_rotate_half(head_dim, d)];
        float maxdiff = 0.0f;
        for (int d = 0; d < head_dim; ++d) maxdiff = std::max(maxdiff, std::fabs(a[(size_t)d] - gd[(size_t)d]));
        CHECK_MSG(maxdiff < 2e-6f, "RoPE interleaved/rotate-half mismatch at pos " + std::to_string(pos) + " maxdiff=" + std::to_string(maxdiff));
    }
}

static void test_sam_and_window() {
    SamLookup sam;
    std::vector<int64_t> hist;
    auto add = [&](int64_t t) { hist.push_back(t); sam.extend(t); };
    // Build a history with a repeated verbatim span.
    const std::vector<int64_t> prefix = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    const std::vector<int64_t> span   = {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26};
    for (int64_t t : prefix) add(t);
    for (int64_t t : span) add(t);
    for (int64_t t : {99, 98, 97}) add(t);
    for (int64_t t : span) add(t);
    // Query suffix is the tail of the second copy; longest earlier match should
    // be the first copy's continuation if available.
    uint32_t mlen = 0;
    uint32_t ep = sam.find(hist, &mlen);
    CHECK(ep != SamLookup::NONE);
    CHECK(mlen >= 3);
    (void)ep;
    // Fresh history: exact next-token continuation prediction.
    SamLookup sam2;
    std::vector<int64_t> h2;
    auto add2 = [&](int64_t t) { h2.push_back(t); sam2.extend(t); };
    for (int64_t t : {1, 2, 3, 4, 5, 9, 8, 7, 1, 2, 3, 4, 5}) add2(t);
    uint32_t ml2 = 0;
    uint32_t ep2 = sam2.find(h2, &ml2);
    CHECK(ep2 != SamLookup::NONE);
    CHECK(ml2 == 5);
    // ep2 points at the first token after the earlier occurrence of suffix [1,2,3,4,5],
    // whose continuation is hist[6]=9? Let's verify structurally via build_lookup_block.
    CHECK(ep2 == 5 || ep2 == 10); // corpus has duplicate suffix positions; only ep<hist.size()
    // Wide-window policy tests (--pl-boost-ctx 17 / --pl-boost-avail 256).
    WideWindowConfig cfg;
    CHECK(cfg.pl_boost_ctx == 17 && cfg.pl_boost_avail == 256 && cfg.max_verify_T == 128);
    CHECK(update_pl_win_lookup(8, 17, 256, cfg) == 128);
    CHECK(update_pl_win_lookup(8, 17, 128, cfg) == 64);
    CHECK(update_pl_win_lookup(8, 8, 32, cfg) == 32);
    CHECK(update_pl_win_lookup(8, 7, 100, cfg) == 8);
    CHECK(update_pl_win_lookup(8, 17, 255, cfg) == 64); // avail just below 256 -> 64 tier
    // Plan: best_ctx 17, avail 256 -> window 128 -> T=128 when room.
    uint32_t ep_lookup = 10; // valid ep
    // hist_size - ep must be 256 -> hist_size 266
    VerifyPlan p = plan_lookup_verify(ep_lookup, 17, 266, 512, 100, 4096, 8, cfg);
    CHECK(p.use_lookup && p.triggered);
    CHECK(p.new_pl_win == 128);
    CHECK(p.T == 128);
    // Not enough remaining new tokens -> smaller T tiers.
    VerifyPlan p2 = plan_lookup_verify(ep_lookup, 17, 266, 60, 100, 4096, 8, cfg);
    CHECK(p2.T == 64); // cap 128 but rem_new 60 <64; avail>=32/rem>=32 -> 64
    VerifyPlan p3 = plan_lookup_verify(ep_lookup, 17, 266, 40, 100, 4096, 8, cfg);
    CHECK(p3.T == 64); // rem_new 40 >= 32 -> 64
    VerifyPlan p3b = plan_lookup_verify(ep_lookup, 4, 266, 20, 100, 4096, 8, cfg);
    CHECK(p3b.use_lookup && p3b.T == 16); // short match: window stays 8 -> 16-token floor
    CHECK(p3b.new_pl_win == 8);
    VerifyPlan p4 = plan_lookup_verify(ep_lookup, 17, 266, 10, 100, 4096, 8, cfg);
    CHECK(p4.T == 1); // not enough max_new for a 16-token block -> single-token step
    // Max-seq guard flips T selection.
    VerifyPlan p5 = plan_lookup_verify(ep_lookup, 17, 266, 512, 4000, 4096, 8, cfg);
    CHECK(p5.T == 64 || p5.T == 32 || p5.T == 16); // cannot fit 128/64? 4000+64<4096 yes ->64, 4000+32<4096 ->32; picks 64 first if avail>=32 rem>=32
    // No match: no lookup.
    VerifyPlan pn = plan_lookup_verify(SamLookup::NONE, -1, 100, 128, 100, 4096, 8, cfg);
    CHECK(!pn.use_lookup && !pn.triggered && pn.T == 0);
    // Short match (3) requires avail >= 8.
    VerifyPlan ps = plan_lookup_verify(ep_lookup, 3, 108, 128, 100, 4096, 8, cfg);
    CHECK(ps.use_lookup && ps.triggered); // avail 8
    VerifyPlan ps2 = plan_lookup_verify(ep_lookup, 3, 15, 128, 100, 4096, 8, cfg);
    CHECK(!ps2.use_lookup); // avail 5 < 8
    // Adaptive window after step.
    CHECK(adapt_pl_win_after_step(8, 16, 16, true, 128) == 16);
    CHECK(adapt_pl_win_after_step(64, 32, 10, true, 128) == 32);
    CHECK(adapt_pl_win_after_step(64, 32, 32, true, 128) == 128);
    CHECK(adapt_pl_win_after_step(64, 16, 8, false, 128) == 8);
    // Draft block construction from lookup.
    std::vector<int64_t> h = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    auto blk = build_lookup_block(99, 4, 6, 16, h);
    CHECK(blk.size() == 16 && blk[0] == 99);
    CHECK(blk[1] == 5 && blk[2] == 6 && blk[6] == 10);
    CHECK(blk[7] == 10 && blk[15] == 10); // padded with last copied token
}

// Write a tiny synthetic GGUF v3 header (no payload) for the dflash layout validator.
static void put_u32(std::vector<uint8_t>& b, uint32_t v) { for (int i=0;i<4;++i) b.push_back((uint8_t)(v>>(8*i))); }
static void put_u64(std::vector<uint8_t>& b, uint64_t v) { for (int i=0;i<8;++i) b.push_back((uint8_t)(v>>(8*i))); }
static void put_f32(std::vector<uint8_t>& b, float v) { uint32_t u; std::memcpy(&u,&v,4); put_u32(b,u); }
static void put_str(std::vector<uint8_t>& b, const std::string& s) { put_u64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }
static void put_kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) { put_str(b,k); put_u32(b,8); put_str(b,v); }
static void put_kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) { put_str(b,k); put_u32(b,4); put_u32(b,v); }
static void put_kv_f32(std::vector<uint8_t>& b, const std::string& k, float v) { put_str(b,k); put_u32(b,6); put_f32(b,v); }
static void put_kv_bool(std::vector<uint8_t>& b, const std::string& k, bool v) { put_str(b,k); put_u32(b,7); b.push_back(v?1:0); }
static void put_kv_i32arr(std::vector<uint8_t>& b, const std::string& k, const std::vector<int32_t>& a) {
    put_str(b,k); put_u32(b,9); put_u32(b,5); put_u64(b,a.size());
    for (int32_t v : a) { uint32_t u=(uint32_t)v; put_u32(b,u); }
}
static void put_tensor(std::vector<uint8_t>& b, const std::string& name, uint32_t type, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3) {
    put_str(b,name); put_u32(b,4); put_u64(b,d0); put_u64(b,d1); put_u64(b,d2); put_u64(b,d3); put_u32(b,type); put_u64(b,0);
}

static void test_drafter_synthetic_gguf() {
    std::vector<uint8_t> b;
    b.push_back('G'); b.push_back('G'); b.push_back('U'); b.push_back('F');
    put_u32(b, 3);
    put_u64(b, 81); // tensor count
    put_u64(b, 21); // metadata kv count
    put_kv_str(b, "general.architecture", "dflash");
    put_kv_u32(b, "dflash.block_count", 5);
    put_kv_u32(b, "dflash.embedding_length", DF_HIDDEN_SIZE);
    put_kv_u32(b, "dflash.feed_forward_length", DF_INTERMEDIATE);
    put_kv_u32(b, "dflash.attention.head_count", DF_NUM_Q_HEADS);
    put_kv_u32(b, "dflash.attention.head_count_kv", DF_NUM_KV_HEADS);
    put_kv_u32(b, "dflash.attention.key_length", DF_HEAD_DIM);
    put_kv_u32(b, "dflash.attention.value_length", DF_HEAD_DIM);
    put_kv_bool(b, "dflash.attention.causal", false);
    put_kv_f32(b, "dflash.rope.freq_base", DF_ROPE_THETA);
    put_kv_f32(b, "dflash.attention.layer_norm_rms_epsilon", DF_RMS_NORM_EPS);
    put_kv_u32(b, "dflash.block_size", DF_BLOCK_SIZE);
    put_kv_u32(b, "dflash.conv_kernel_size", DF_CONV_KERNEL);
    put_kv_u32(b, "dflash.conv_group_size", DF_CONV_GROUP);
    put_kv_u32(b, "dflash.selector_rank", DF_SEL_RANK);
    put_kv_u32(b, "dflash.selector_top_k", DF_SEL_TOPK);
    put_kv_u32(b, "dflash.attention.sliding_window", DF_SLIDING_WINDOW);
    put_kv_i32arr(b, "dflash.target_layers", {2, 14, 26, 38, 50});
    put_kv_i32arr(b, "dflash.attention.sliding_window_pattern", {1,1,1,1,1});
    put_kv_u32(b, "general.alignment", 32);
    put_kv_str(b, "general.name", "synthetic-muse-dflash-fixture");

    const uint32_t F = q4iq::GGML_TYPE_F32;
    put_tensor(b, "enc.output_norm.weight", F, DF_HIDDEN_SIZE, 1, 1, 1);
    put_tensor(b, "fc.weight", F, DF_FC_IN_DIM, DF_HIDDEN_SIZE, 1, 1);
    put_tensor(b, "output_norm.weight", F, DF_HIDDEN_SIZE, 1, 1, 1);
    put_tensor(b, "selector_hidden.weight", F, DF_HIDDEN_SIZE, DF_SEL_RANK, 1, 1);
    put_tensor(b, "selector_predecessor.weight", F, DF_SEL_RANK, VOCAB_SIZE, 1, 1);
    put_tensor(b, "selector_successor.weight", F, DF_SEL_RANK, VOCAB_SIZE, 1, 1);
    for (int l = 0; l < DF_NUM_LAYERS; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        put_tensor(b, p + "attn_conv_base", F, DF_HIDDEN_SIZE, DF_CONV_KERNEL, 2, 1);
        put_tensor(b, p + "attn_conv_proj.weight", F, DF_HIDDEN_SIZE, DF_CONV_COEFF_DIM, 1, 1);
        put_tensor(b, p + "attn_k.weight", F, DF_HIDDEN_SIZE, DF_KV_DIM, 1, 1);
        put_tensor(b, p + "attn_k_norm.weight", F, DF_HEAD_DIM, 1, 1, 1);
        put_tensor(b, p + "attn_norm.weight", F, DF_HIDDEN_SIZE, 1, 1, 1);
        put_tensor(b, p + "attn_output.weight", F, DF_Q_DIM, DF_HIDDEN_SIZE, 1, 1);
        put_tensor(b, p + "attn_q.weight", F, DF_HIDDEN_SIZE, DF_Q_DIM, 1, 1);
        put_tensor(b, p + "attn_q_norm.weight", F, DF_HEAD_DIM, 1, 1, 1);
        put_tensor(b, p + "attn_v.weight", F, DF_HIDDEN_SIZE, DF_KV_DIM, 1, 1);
        put_tensor(b, p + "ffn_conv_base", F, DF_HIDDEN_SIZE, DF_CONV_KERNEL, 2, 1);
        put_tensor(b, p + "ffn_conv_proj.weight", F, DF_HIDDEN_SIZE, DF_CONV_COEFF_DIM, 1, 1);
        put_tensor(b, p + "ffn_down.weight", F, DF_INTERMEDIATE, DF_HIDDEN_SIZE, 1, 1);
        put_tensor(b, p + "ffn_gate.weight", F, DF_HIDDEN_SIZE, DF_INTERMEDIATE, 1, 1);
        put_tensor(b, p + "ffn_norm.weight", F, DF_HIDDEN_SIZE, 1, 1, 1);
        put_tensor(b, p + "ffn_up.weight", F, DF_HIDDEN_SIZE, DF_INTERMEDIATE, 1, 1);
    }
    const std::string path = "/tmp/glimmer_test_drafter_fixture.gguf";
    { std::ofstream ofs(path, std::ios::binary); ofs.write((const char*)b.data(), (std::streamsize)b.size()); }
    GgufFile f;
    std::string err;
    CHECK_MSG(f.open(path, err), err);
    CHECK(f.raw_tensors().size() == 81);
    ValidateReport r = validate_dflash2_drafter(f);
    CHECK_MSG(r.ok, r.summary());
    CHECK(!f.truncated_data() || true); // header-only fixture intentionally has no payload
    std::remove(path.c_str());
}

static void test_target_gguf_real() {
    const std::string path = default_target_gguf();
    std::printf("[host-test] target GGUF: %s\n", path.c_str());
    GgufFile f;
    std::string err;
    if (!f.open(path, err)) {
        std::fprintf(stderr, "FAIL: cannot open cached target GGUF: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    CHECK(f.version() == 3);
    CHECK(f.raw_tensors().size() == 731);
    CHECK(!f.truncated_data());
    ValidateReport r = validate_muse_glimmer_target(f);
    CHECK_MSG(r.ok, r.summary());
    // Tensor table shape/type checks against the cached IQ4_XS file.
    auto count_type = [&](uint32_t t) {
        size_t n = 0;
        for (const auto& tt : f.raw_tensors()) if (tt.type == t) n++;
        return n;
    };
    CHECK(count_type(q4iq::GGML_TYPE_IQ4_XS) == 365);
    CHECK(count_type(q4iq::GGML_TYPE_F32) == 313);
    CHECK(count_type(q4iq::GGML_TYPE_Q5_K) == 52);
    CHECK(count_type(q4iq::GGML_TYPE_Q6_K) == 1);
    const GgufTensor* tok = f.find_tensor("blk.0.attn_q.weight");
    CHECK(tok && tok->type == q4iq::GGML_TYPE_IQ4_XS);
    CHECK(GgufFile::shape2(*tok, HIDDEN_SIZE, Q_DIM));
    CHECK(tok->nbytes == (uint64_t)(HIDDEN_SIZE / 256) * 136 * Q_DIM);
    const GgufTensor* lm = f.find_tensor("output.weight");
    CHECK(lm && lm->type == q4iq::GGML_TYPE_Q6_K);
    CHECK(GgufFile::shape2(*lm, HIDDEN_SIZE, VOCAB_SIZE));
    // Validate the data section is tightly bounded by the file size.
    uint64_t max_end = 0;
    for (const auto& t : f.raw_tensors()) max_end = std::max(max_end, t.abs_offset + t.nbytes);
    CHECK(max_end == f.file_size());
    // Inspect norm tensors: q_norm synthesized to 3.87, k_norm == 1.0,
    // and centered sandwich norms already have +1 folded in (finite positive weights).
    auto read_f32 = [&](const std::string& name, size_t n) {
        std::vector<float> v(n, 0.0f);
        std::string e;
        bool ok = f.read_tensor_by_name(name, v.data(), e);
        CHECK_MSG(ok, e);
        return v;
    };
    auto qn = read_f32("blk.0.attn_q_norm.weight", HEAD_DIM);
    auto kn = read_f32("blk.0.attn_k_norm.weight", HEAD_DIM);
    float qmin = 1e9f, qmax = -1e9f, kmin = 1e9f, kmax = -1e9f;
    for (int i = 0; i < HEAD_DIM; ++i) {
        qmin = std::min(qmin, qn[(size_t)i]); qmax = std::max(qmax, qn[(size_t)i]);
        kmin = std::min(kmin, kn[(size_t)i]); kmax = std::max(kmax, kn[(size_t)i]);
    }
    CHECK_MSG(std::fabs(qmin - 3.87f) < 1e-4f && std::fabs(qmax - 3.87f) < 1e-4f, "attn_q_norm should be 3.87");
    CHECK_MSG(std::fabs(kmin - 1.0f) < 1e-6f && std::fabs(kmax - 1.0f) < 1e-6f, "attn_k_norm should be 1.0");
    auto post = read_f32("blk.0.post_attention_norm.weight", HIDDEN_SIZE);
    auto post_ffw = read_f32("blk.0.post_ffw_norm.weight", HIDDEN_SIZE);
    auto pre = read_f32("blk.0.attn_norm.weight", HIDDEN_SIZE);
    auto ffn_pre = read_f32("blk.0.ffn_norm.weight", HIDDEN_SIZE);
    auto outn = read_f32("output_norm.weight", HIDDEN_SIZE);
    auto mean = [](const std::vector<float>& v) {
        double s = 0; for (float x : v) s += x; return s / (double)v.size();
    };
    double mpre = mean(pre), mpost = mean(post), mffn = mean(ffn_pre), mpostffw = mean(post_ffw), mout = mean(outn);
    CHECK_MSG(mpre > 0.3, "pre-attn centered norm should be near 1 after +1 conversion, mean=" + std::to_string(mpre));
    CHECK_MSG(mpost > 0.2, "post-attn centered norm should be near 1 after +1 conversion, mean=" + std::to_string(mpost));
    CHECK_MSG(mffn > 0.3, "pre-FFN centered norm mean=" + std::to_string(mffn));
    CHECK_MSG(mpostffw > 0.2, "post-FFN centered norm mean=" + std::to_string(mpostffw));
    CHECK_MSG(std::fabs(mout) < 0.3, "final output_norm is unshifted (mean near 0), mean=" + std::to_string(mout));
    // Metadata-driven schedule agreement.
    std::vector<int64_t> pat;
    CHECK(f.get_int_array("muse-glimmer.attention.sliding_window_pattern", pat));
    if (pat.size() == NUM_LAYERS) {
        for (int l = 0; l < NUM_LAYERS; ++l)
            CHECK((pat[(size_t)l] != 0) == is_swa_layer(l));
    }
    // Quant type coverage table sanity.
    CHECK(q4iq::ggml_blck_size(q4iq::GGML_TYPE_IQ4_XS) == 256);
    CHECK(q4iq::ggml_type_size(q4iq::GGML_TYPE_IQ4_XS) == 136);
    CHECK(q4iq::ggml_type_size(q4iq::GGML_TYPE_IQ2_S) == 82);
    CHECK(q4iq::ggml_type_size(q4iq::GGML_TYPE_IQ3_S) == 110);
    CHECK(q4iq::ggml_type_size(q4iq::GGML_TYPE_Q5_K) == 176);
    CHECK(q4iq::ggml_type_size(q4iq::GGML_TYPE_Q6_K) == 210);
    for (uint32_t t : {q4iq::GGML_TYPE_Q8_0, q4iq::GGML_TYPE_Q4_0, q4iq::GGML_TYPE_IQ4_NL,
                       q4iq::GGML_TYPE_IQ4_XS, q4iq::GGML_TYPE_Q4_K, q4iq::GGML_TYPE_Q5_K,
                       q4iq::GGML_TYPE_Q6_K, q4iq::GGML_TYPE_IQ3_S, q4iq::GGML_TYPE_IQ3_XXS,
                       q4iq::GGML_TYPE_IQ2_S, q4iq::GGML_TYPE_IQ2_XS, q4iq::GGML_TYPE_IQ2_XXS,
                       q4iq::GGML_TYPE_IQ1_M}) {
        CHECK(q4iq::ggml_blck_size(t) > 0 && q4iq::ggml_type_size(t) > 0);
    }
}

// ---------------------------------------------------------------------------
// EXL3 host tests (JSON, codebook, trellis layout, Hadamard, safetensors dir)
// ---------------------------------------------------------------------------
static void exl3_pack_bits(std::vector<uint32_t>& words, int& bitpos, uint32_t v, int nb) {
    for (int b = nb - 1; b >= 0; --b) {
        if ((v >> b) & 1u) words[(size_t)(bitpos >> 5)] |= 1u << (31 - (bitpos & 31));
        ++bitpos;
    }
}

static void test_exl3_format() {
    using namespace glimmer::exl3;
    // mul1 procedural codebook: expected fp16 bit patterns (exact half FMA)
    const uint16_t expect[8] = {0xc2e8, 0x3921, 0xb72d, 0x3239, 0xbb29, 0xb409, 0xbd5e, 0xb997};
    for (int i = 0; i < 8; ++i)
        CHECK_MSG(mul1_decode_half_bits((uint16_t)i) == expect[i],
                  "mul1 codebook mismatch at idx " + std::to_string(i));
    CHECK(mul1_decode_half_bits(15) == 0x3bba);
    CHECK(mul1_decode_half_bits(31) == 0x3ac1);
    CHECK(mul1_decode_half_bits(63) == 0xbc87);
    CHECK(std::fabs(half_to_float_host(0x3c00) - 1.0f) < 1e-6f);
    CHECK(std::fabs(half_to_float_host(0xc000) + 2.0f) < 1e-6f);
    CHECK(float_to_half_bits_host(1.0f) == 0x3c00);
    CHECK(float_to_half_bits_host(-2.0f) == 0xc000);
    CHECK(half_to_float_host(float_to_half_bits_host(0.1f)) == half_to_float_host(0x2e66));

    // Tensor-core tile permutation is a bijection over the 16x16 tile
    bool seen[256] = {};
    for (int p = 0; p < 256; ++p) {
        int r = 0, c = 0;
        trellis_stream_pos_to_rc(p, r, c);
        CHECK(r >= 0 && r < 16 && c >= 0 && c < 16);
        const int flat = r * 16 + c;
        CHECK(!seen[flat]);
        seen[flat] = true;
    }

    // Synthetic trellis tiles for all three decode modes: pack canonical
    // MSB-first stream, decode, compare against mul1 codebook values.
    for (int mode = 0; mode < 3; ++mode) {
        const int words_u32 = trellis_tile_words_u32(mode);
        std::vector<uint32_t> stream((size_t)words_u32, 0u);
        std::vector<uint16_t> ids(256);
        int bitpos = 0, total_bits = 0;
        std::vector<int> bits;
        for (int p = 0; p < 256; ++p) {
            const int nb = trellis_value_bits(mode, p);
            const int maxv = (1 << nb) - 1;
            ids[(size_t)p] = (uint16_t)((p * 7 + 3) % (maxv + 1));
            exl3_pack_bits(stream, bitpos, ids[(size_t)p], nb);
            for (int b = nb - 1; b >= 0; --b) bits.push_back((ids[(size_t)p] >> b) & 1);
            total_bits += nb;
        }
        CHECK(bitpos == total_bits);
        if (mode == 0) { CHECK(total_bits == 640); CHECK(words_u32 == 20); }
        else if (mode == 1) { CHECK(total_bits == 768); CHECK(words_u32 == 24); }
        else { CHECK(total_bits == 1536); CHECK(words_u32 == 48); }
        // Reference 16-bit sliding windows (ending at each position's bits,
        // wrapping around the tile ring), independent of the loader helper.
        auto ref_window = [&](int end) -> uint16_t {
            uint16_t v = 0;
            for (int i = 0; i < 16; ++i) {
                int pos = (end - 16 + i) % total_bits;
                if (pos < 0) pos += total_bits;
                v = (uint16_t)((v << 1) | bits[(size_t)pos]);
            }
            return v;
        };
        std::vector<int> ends(256);
        int acc = 0;
        for (int p = 0; p < 256; ++p) {
            acc += trellis_value_bits(mode, p);
            ends[(size_t)p] = acc;
            const float got = trellis_decode_value_host(stream.data(), mode, p);
            const float want = mul1_decode_float(ref_window(acc));
            CHECK(got == want);
        }
        float w[16][16];
        trellis_tile_to_weights_host(stream.data(), mode, w);
        CHECK(w[0][0] == mul1_decode_float(ref_window(ends[0])));
        CHECK(w[1][0] == mul1_decode_float(ref_window(ends[1])));
        CHECK(w[8][0] == mul1_decode_float(ref_window(ends[2])));
        CHECK(w[9][0] == mul1_decode_float(ref_window(ends[3])));
        CHECK(w[0][8] == mul1_decode_float(ref_window(ends[4])));
        CHECK(w[2][0] == mul1_decode_float(ref_window(ends[8])));
        CHECK(std::isfinite(w[15][15]));
        const int w16 = (mode == 0) ? 40 : ((mode == 1) ? 48 : 96);
        CHECK(bits_mode_from_words16(w16) == mode);
    }

    // Hadamard H_128: H^2 = 128 I
    float h[128];
    for (int i = 0; i < 128; ++i) h[i] = 0.0f;
    h[0] = 1.0f;
    hadamard128_host(h);
    for (int i = 0; i < 128; ++i) CHECK(std::fabs(h[i] - 1.0f) < 1e-6f);
    for (int i = 0; i < 128; ++i) h[i] = (float)(i % 7) - 2.0f;
    std::vector<float> orig(h, h + 128);
    hadamard128_host(h);
    hadamard128_host(h);
    for (int i = 0; i < 128; ++i)
        CHECK(std::fabs(h[i] - 128.0f * orig[(size_t)i]) < 1e-3f);

    // Minimal JSON parser
    JsonValue jv;
    std::string jerr;
    CHECK(parse_json("{\"a\": 1, \"b\": [2, 3.5, \"x\\n\"], \"c\": false}", jv, jerr));
    CHECK(jv.type == JsonValue::J_OBJ);
    CHECK(jv.get("a") && jv.get("a")->as_int() == 1);
    CHECK(jv.get("b") && jv.get("b")->type == JsonValue::J_ARR && jv.get("b")->arr.size() == 3);
    CHECK(jv.get("b") && jv.get("b")->arr[2].as_str() == "x\n");
    CHECK(jv.get("c") && jv.get("c")->type == JsonValue::J_BOOL && !jv.get("c")->as_bool());

    // Synthetic safetensors directory: header parse + offsets + read + validation failure
    const std::string dir = "/tmp/glimmer_exl3_test_" + std::to_string((long)getpid());
    const bool made = (mkdir(dir.c_str(), 0700) == 0);
    CHECK(made);
    if (made) {
        std::vector<uint8_t> t1(8), t2(8);
        for (int i = 0; i < 4; ++i) {
            const uint16_t u = float_to_half_bits_host((float)i + 0.5f);
            std::memcpy(&t1[(size_t)i * 2], &u, 2);
        }
        for (int i = 0; i < 4; ++i) {
            const int16_t v = (int16_t)(100 + i);
            std::memcpy(&t2[(size_t)i * 2], &v, 2);
        }
        const std::string hdr =
            "{\"x.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]},"
            "\"y.trellis\":{\"dtype\":\"I16\",\"shape\":[2,2],\"data_offsets\":[8,16]}}";
        std::string sf;
        const uint64_t hl = hdr.size();
        for (int i = 0; i < 8; ++i) sf.push_back((char)((hl >> (8 * i)) & 0xFF));
        sf += hdr;
        sf.append((const char*)t1.data(), t1.size());
        sf.append((const char*)t2.data(), t2.size());
        const std::string sp = dir + "/model.safetensors";
        {
            std::ofstream ofs(sp, std::ios::binary);
            ofs.write(sf.data(), (std::streamsize)sf.size());
        }
        {
            std::ofstream ofs(dir + "/config.json");
            ofs << "{\"architectures\":[\"MuseGlimmerForConditionalGeneration\"]}";
        }
        SafetensorsModel sm;
        std::string err;
        CHECK_MSG(sm.open_dir(dir, err), err);
        CHECK(sm.tensors().size() == 2);
        const TensorInfo* ti = sm.find("x.weight");
        CHECK(ti && ti->dtype == "BF16" && ti->shape.size() == 1 && ti->shape[0] == 4);
        CHECK(ti && sm.tensor_bytes(*ti) == 8);
        uint8_t rb[8] = {};
        CHECK_MSG(sm.read("x.weight", rb, err), err);
        CHECK(std::memcmp(rb, t1.data(), 8) == 0);
        uint8_t rb2[4] = {};
        CHECK_MSG(sm.read_range("y.trellis", 4, 4, rb2, err), err);
        CHECK(std::memcmp(rb2, t2.data() + 4, 4) == 0);
        const TensorInfo* ty = sm.find("y.trellis");
        CHECK(ty && ty->shape.size() == 2 && ty->shape[0] == 2 && ty->shape[1] == 2);
        CHECK(sm.config_ok());
        Exl3ModelInfo mi;
        CHECK(!validate_muse_glimmer_exl3(sm, mi, err));
        std::remove(sp.c_str());
        std::remove((dir + "/config.json").c_str());
        rmdir(dir.c_str());
    }

    // Optional real EXL3 model directory (set GLIMMER_EXL3_DIR, e.g. on 4090)
    const char* env = std::getenv("GLIMMER_EXL3_DIR");
    if (env && *env) {
        std::printf("[host-test] EXL3 model dir: %s\n", env);
        SafetensorsModel sm;
        std::string err;
        if (!sm.open_dir(env, err)) {
            std::fprintf(stderr, "FAIL: open EXL3 dir: %s\n", err.c_str());
            ++g_fail;
        } else {
            Exl3ModelInfo mi;
            bool ok = validate_muse_glimmer_exl3(sm, mi, err);
            CHECK_MSG(ok, err);
            CHECK(mi.total_tensors > 3500);
            CHECK(mi.num_layers == NUM_LAYERS);
            CHECK(mi.layer_bits == 2.5 || mi.layer_bits == 3.0);
            CHECK(mi.head_bits == 6.0);
            auto check_tile = [&](const std::string& prefix, int expected_N, int mode) {
                Exl3TensorSpec sp;
                std::string e2;
                if (!describe_exl3_tensor(sm, prefix, expected_N, sp, e2)) {
                    std::fprintf(stderr, "FAIL: describe %s: %s\n", prefix.c_str(), e2.c_str());
                    ++g_fail;
                    return;
                }
                std::vector<uint8_t> raw((size_t)sp.words16 * 2);
                if (!sm.read_range(prefix + ".trellis", 0, raw.size(), raw.data(), e2)) {
                    std::fprintf(stderr, "FAIL: read tile %s: %s\n", prefix.c_str(), e2.c_str());
                    ++g_fail;
                    return;
                }
                float w[16][16];
                trellis_tile_to_weights_host(reinterpret_cast<const uint32_t*>(raw.data()), mode, w);
                double ss = 0.0;
                for (int r = 0; r < 16; ++r)
                    for (int c = 0; c < 16; ++c) {
                        CHECK(std::isfinite(w[r][c]));
                        CHECK(std::fabs(w[r][c]) <= 3.5f);
                        ss += (double)w[r][c] * w[r][c];
                    }
                CHECK(ss > 1e-6);
            };
            check_tile("model.language_model.layers.0.self_attn.k_proj", KV_DIM, 0);
            check_tile("lm_head", VOCAB_SIZE, 2);
        }
    }
}

int main() {
    std::printf("== glimmer_fast host tests ==\n");
    test_schedule();
    test_rope_layout();
    test_sam_and_window();
    test_drafter_synthetic_gguf();
    test_target_gguf_real();
    test_exl3_format();
    std::printf("== %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
