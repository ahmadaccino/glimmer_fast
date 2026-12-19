// glimmer_fast Phase 1 CUDA engine:
//   - Muse-Glimmer-1.5-30B dense 52-layer decoder (39 SWA+RoPE, 13 full NoPE,
//     sandwich norms, Q/K RMSNorm with 3.87 folded, attention output gate,
//     SwiGLU MLP, logit scale 0.196116 + tanh softcap 20)
//   - GGUF v3 loader with interleaved->rotate-half Q/K de-interleaver
//   - DFlash-2 block-16 drafter (non-causal SWA, grouped dynamic convs,
//     top-16/rank-256 selector), sharing target token_embd + lm_head
//   - SAM prompt lookup with wide verbatim-copy windows
//   - CUDA graph capture for verify widths {1,16,32,64,128}, draft block, and
//     commit widths {1..16,32,64,128}
//
// Build (RTX 4090 sm_89):
//   make sm89        (nvcc -O3 -std=c++17 --use_fast_math -arch=sm_89 -lcublas)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <array>
#include <functional>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>
#include <iostream>
#include <thread>
#include <memory>
#include <type_traits>
#include <sys/stat.h>

#include "glimmer_format.hpp"
#include "gguf_loader.hpp"
#include "rope_layout.hpp"
#include "sam_lookup.hpp"
#include "layer_schedule.hpp"
#include "quant_matvec.cuh"
#include "mmvq_smem.cuh"
#include "mmvq_smem_v2.cuh"
#include "kernels_glimmer.cuh"
#include "exl3_loader.hpp"
#include "exl3_kernels.cuh"

namespace glimmer {

#define CUDA_CHECK(call) do { \
    cudaError_t _rc = (call); \
    if (_rc != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__, __LINE__, cudaGetErrorString(_rc), #call); \
        std::exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _rc = (call); \
    if (_rc != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: %d (%s)\n", __FILE__, __LINE__, (int)_rc, #call); \
        std::exit(1); \
    } \
} while (0)

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }
static inline double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct GMat {
    const uint8_t* ptr = nullptr;
    uint32_t gtype = 0;
    int N = 0;            // output rows
    int K = 0;            // input columns
    size_t row_bytes = 0;
    size_t nbytes = 0;
    bool is_bf16 = false;
    bool is_f32 = false;
    // EXL3 (ExLlamaV3) quantized linear fields
    bool is_exl3 = false;
    const void* trel = nullptr; // const uint32_t* [K/16, Npad/16, words]
    const void* suh = nullptr;  // const __half* [K]
    const void* svh = nullptr;  // const __half* [Npad]
    int Npad = 0;               // padded output width (multiple of 128)
    int k_tiles = 0;            // K/16
    int bits_mode = 0;          // 0: 2.5bpw frac, 1: 3.0bpw int, 2: 6.0bpw int
};

static int exl3_wnt_for(int Npad) { (void)Npad; return 8; }
static int exl3_split_target() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GLIMMER_EXL3_SPLIT_TARGET");
        v = (e && *e) ? std::atoi(e) : 512;
        if (v < 1) v = 1;
    }
    return v;
}
static int exl3_k_splits_for(int K, int Npad, int wnt) {
    const int k_tiles = K / 16;
    const int n_tile = wnt * 16;
    const int nblocks = Npad / n_tile;
    const int target = exl3_split_target();
    int ks = (target + nblocks - 1) / nblocks;
    if (ks < 1) ks = 1;
    if (ks > 64) ks = 64;
    if (ks > k_tiles) ks = k_tiles;
    return ks;
}
static bool path_is_dir(const std::string& p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

struct LayerWeights {
    GMat wq, wk, wv, wo, wgate;
    GMat mlp_gate, mlp_up, mlp_down;
    const float* attn_norm = nullptr;
    const float* post_attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* post_ffn_norm = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
};

struct DFLayerWeights {
    GMat wq, wk, wv, wo, wgate, wup, wdown;
    GMat aconv_proj, fconv_proj;
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const float* aconv_base = nullptr;
    const float* fconv_base = nullptr;
};

struct ModelWeights {
    GMat token_embd, output;
    const float* output_norm = nullptr;
    LayerWeights layers[NUM_LAYERS];
};

struct DrafterWeights {
    GMat fc, sel_hidden;
    const __nv_bfloat16* sel_pred_cb = nullptr;
    const __nv_bfloat16* sel_succ_cb = nullptr;
    const float* enc_output_norm = nullptr;
    const float* output_norm = nullptr;
    DFLayerWeights layers[DF_NUM_LAYERS];
};

struct GenResult {
    std::vector<int64_t> ids;
    int tokens = 0;
    double prefill_sec = 0.0;
    double decode_sec = 0.0;
    double avg_accept = 1.0;
    double ttft = 0.0;
    int steps = 0;
    int total_accepted = 0;
    double prefill_tps = 0.0;
};

class Engine {
public:
    Engine() = default;
    ~Engine() { shutdown(); }

    void set_format_hint(const std::string& f) { format_override_ = f; }

    bool init(const std::string& model_path, const std::string& dflash_path,
              int max_seq, int max_verify_T, int pl_boost_ctx, int pl_boost_avail,
              std::string& err) {
        model_path_ = model_path;
        dflash_path_ = dflash_path;
        max_seq_ = max_seq;
        max_verify_T_ = max_verify_T;
        pl_boost_ctx_ = pl_boost_ctx;
        pl_boost_avail_ = pl_boost_avail;
        prefill_chunk_ = 512;

        if (max_verify_T_ < 16) max_verify_T_ = 16;
        if (max_verify_T_ > 128) max_verify_T_ = 128;
        if (max_seq_ < 2048) { err = "max_seq must be >= 2048"; return false; }

        if (format_override_.empty() || format_override_ == "auto") {
            format_ = path_is_dir(model_path) ? "exl3" : "gguf";
        } else {
            format_ = format_override_;
        }
        if (format_ != "gguf" && format_ != "exl3") { err = "unknown --format " + format_; return false; }
        printf("Target format: %s\n", format_.c_str());

        if (!load_target()) return false;
        if (!dflash_path_.empty()) {
            if (!load_drafter()) return false;
            has_df_ = true;
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaStreamCreateWithFlags(&s_fork_[i], cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_go_, cudaEventDisableTiming));
        for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaEventCreateWithFlags(&ev_done_[i], cudaEventDisableTiming));
        CUBLAS_CHECK(cublasCreate(&cublas_));
        CUBLAS_CHECK(cublasSetStream(cublas_, stream_));

        allocate_caches_and_scratch();
        use_mmvq_smem_ = (std::getenv("GLIMMER_NO_SMEM_MMVQ") == nullptr);
        prof_enabled_ = (std::getenv("GLIMMER_PROF") != nullptr);
        warmup();
        capture_graphs();
        {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const double used_mib = (double)(total_b - free_b) / 1048576.0;
                const double total_mib = (double)total_b / 1048576.0;
                printf("VRAM_USED_MIB=%.0f VRAM_TOTAL_MIB=%.0f\n", used_mib, total_mib);
            }
        }
        printf("Engine ready: model=%s%s max_seq=%d max_verify_T=%d graphs=%d\n",
               model_path_.c_str(), has_df_ ? (" + drafter=" + dflash_path_).c_str() : "",
               max_seq_, max_verify_T_, graphs_captured_ ? 1 : 0);
        return true;
    }

    void shutdown() {
        if (stream_) { cudaStreamSynchronize(stream_); }
        // Individual frees omitted for brevity; process exit or explicit free_all().
        free_all();
        if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
        for (int i = 0; i < 3; ++i) {
            if (ev_done_[i]) { cudaEventDestroy(ev_done_[i]); ev_done_[i] = nullptr; }
            if (s_fork_[i]) { cudaStreamDestroy(s_fork_[i]); s_fork_[i] = nullptr; }
        }
        if (ev_go_) { cudaEventDestroy(ev_go_); ev_go_ = nullptr; }
        if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    }

    // ---------------- public generation API ----------------
    GenResult generate(const std::vector<int64_t>& prompt_ids, int max_new,
                       const std::vector<int64_t>& stop_ids, const std::string& mode) {
        GenResult res;
        if (prompt_ids.empty() || max_new <= 0) return res;
        if ((int)prompt_ids.size() >= max_seq_) {
            fprintf(stderr, "ERROR: prompt length %zu >= max_seq %d\n", prompt_ids.size(), max_seq_);
            return res;
        }
        const bool use_lookup = (mode == "hybrid");
        const bool use_df = (mode == "dflash2" || mode == "hybrid") && has_df_;

        cur_pos_ = 0;
        df_ctx_len_ = 0;
        sam_.clear();
        std::vector<int64_t> hist = prompt_ids;
        std::vector<int64_t> out;
        out.reserve((size_t)max_new);

        double tpf0 = now_sec();
        int64_t anchor = prefill(prompt_ids);
        res.prefill_sec = now_sec() - tpf0;
        res.ttft = res.prefill_sec;
        res.prefill_tps = (res.prefill_sec > 0) ? (double)prompt_ids.size() / res.prefill_sec : 0.0;

        out.push_back(anchor);
        hist.push_back(anchor);
        auto is_stop = [&](int64_t t) {
            return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end();
        };

        if (use_lookup) {
            for (int64_t t : hist) sam_.extend(t);
        }

        if (is_stop(anchor) || max_new <= 1) {
            res.ids = out;
            res.tokens = (int)out.size();
            res.decode_sec = 1e-9;
            res.avg_accept = 1.0;
            return res;
        }

        int pl_win = 8;
        int lookup_cap = max_verify_T_;
        int steps = 0;
        int total_acc = 0;
        double tdec0 = now_sec();
        int64_t draft_blk[256];
        int64_t verify_ids[256];
        int64_t emitted[256];

        while ((int)out.size() < max_new && cur_pos_ + 1 < max_seq_) {
            const int rem_new = max_new - (int)out.size();
            int T = 1;
            bool got_lookup = false;
            bool lookup_used = false;
            bool used_draft = false;

            if (use_df && mode != "nospec") {
                if (use_lookup && hist.size() >= 4) {
                    uint32_t mlen = 0;
                    uint32_t ep = sam_.find(hist, &mlen);
                    WideWindowConfig cfg;
                    cfg.pl_boost_ctx = pl_boost_ctx_;
                    cfg.pl_boost_avail = pl_boost_avail_;
                    // Adaptive caps: (a) after a short lookup acceptance do not
                    // immediately re-pay a 64/128-token verify window (grow back
                    // after a full-width accept); (b) a short current suffix
                    // match cannot justify a wide verify window. Both preserve
                    // exact target numerics / 0-DIFF speculation.
                    const int match_cap = ((int)mlen >= pl_boost_ctx_) ? max_verify_T_
                                        : (((int)mlen >= 8) ? 32 : 16);
                    cfg.max_verify_T = std::min(std::min(max_verify_T_, lookup_cap), match_cap);
                    VerifyPlan plan = plan_lookup_verify(
                        ep, (ep == SamLookup::NONE) ? -1 : (int)mlen,
                        (int)hist.size(), rem_new, cur_pos_, max_seq_, pl_win, cfg);
                    if (plan.use_lookup && plan.T >= 2) {
                        T = std::min(plan.T, max_verify_T_);
                        auto blk = build_lookup_block(anchor, plan.ep, plan.avail, T, hist);
                        for (int k = 0; k < T; ++k) draft_blk[k] = blk[(size_t)k];
                        got_lookup = true;
                        lookup_used = true;
                        pl_win = plan.new_pl_win;
                        if (std::getenv("GLIMMER_LOOKUP_DEBUG")) {
                            fprintf(stderr, "[lookup] step=%d T=%d best_ctx=%d avail=%d pl_win=%d ep=%d\n",
                                    steps, T, (int)mlen, plan.avail, pl_win, plan.ep);
                        }
                    }
                }
                if (!got_lookup) {
                    if (max_seq_ - cur_pos_ > DF_BLOCK_SIZE) {
                        int64_t anchor_dev = anchor;
                        CUDA_CHECK(cudaMemcpyAsync(d_anchor_, &anchor_dev, sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
                        int ctxlen_dev = cur_pos_;
                        CUDA_CHECK(cudaMemcpyAsync(d_ctx_len_, &ctxlen_dev, sizeof(int), cudaMemcpyHostToDevice, stream_));
                        if (graph_draft_) CUDA_CHECK(cudaGraphLaunch(graph_draft_, stream_));
                        else draft_body();
                        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, d_draft_block_, DF_BLOCK_SIZE * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream_));
                        CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_draft_block_, DF_BLOCK_SIZE * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_));
                        T = DF_BLOCK_SIZE;
                        used_draft = true;
                        pl_win = 8;
                    } else {
                        T = 1; // fall through to single-token target step
                    }
                }
            } else {
                T = 1;
            }

            if (got_lookup) {
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, draft_blk, (size_t)T * sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
            } else if (!used_draft) {
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, &anchor, sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
                draft_blk[0] = anchor;
                T = 1;
            }

            int pbase = cur_pos_;
            CUDA_CHECK(cudaMemcpyAsync(d_pos_base_, &pbase, sizeof(int), cudaMemcpyHostToDevice, stream_));
            launch_verify(T);
            CUDA_CHECK(cudaMemcpyAsync(verify_ids, d_out_ids_, (size_t)T * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));

            int n_acc = 1;
            emitted[0] = verify_ids[0];
            if (T > 1) {
                for (int k = 0; k < T - 1; ++k) {
                    if (verify_ids[k] == draft_blk[k + 1]) {
                        emitted[n_acc] = verify_ids[k + 1];
                        n_acc++;
                    } else {
                        break;
                    }
                }
            }

            if (lookup_used && std::getenv("GLIMMER_LOOKUP_DEBUG")) {
                fprintf(stderr, "[lookup_acc] step=%d T=%d n_acc=%d\n", steps, T, n_acc);
            }
            if (has_df_) {
                int cpos = cur_pos_;
                CUDA_CHECK(cudaMemcpyAsync(d_commit_pos_, &cpos, sizeof(int), cudaMemcpyHostToDevice, stream_));
                launch_commit(n_acc);
            }

            cur_pos_ += n_acc;
            df_ctx_len_ = cur_pos_;
            steps++;
            total_acc += n_acc;

            bool stopped = false;
            for (int k = 0; k < n_acc && (int)out.size() < max_new; ++k) {
                const int64_t tok = emitted[k];
                out.push_back(tok);
                hist.push_back(tok);
                if (use_lookup) sam_.extend(tok);
                if (is_stop(tok)) { stopped = true; break; }
            }
            if (lookup_used) {
                pl_win = adapt_pl_win_after_step(pl_win, T, n_acc, true, max_verify_T_);
                if (n_acc == T) lookup_cap = max_verify_T_;
                else lookup_cap = std::max(16, std::min(max_verify_T_, n_acc + 16));
            } else {
                pl_win = 8;
            }
            anchor = emitted[n_acc - 1];
            if (stopped) break;
        }
        res.decode_sec = (now_sec() - tdec0);
        if (res.decode_sec < 1e-9) res.decode_sec = 1e-9;
        res.ids = out;
        res.tokens = (int)out.size();
        res.steps = steps;
        res.total_accepted = total_acc;
        res.avg_accept = (steps > 0) ? (double)total_acc / (double)steps : 1.0;
        return res;
    }

    bool dump_logits_file(const std::vector<int64_t>& prompt_ids, const std::string& path, std::string& err) {
        if ((int)prompt_ids.size() >= max_seq_) { err = "prompt too long"; return false; }
        cur_pos_ = 0; df_ctx_len_ = 0; sam_.clear();
        const int N = (int)prompt_ids.size();
        for (int p = 0; p < N; p += prefill_chunk_) {
            const int B = std::min(prefill_chunk_, N - p);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, prompt_ids.data() + p, (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
            int pbase = p;
            CUDA_CHECK(cudaMemcpyAsync(d_pos_base_, &pbase, sizeof(int), cudaMemcpyHostToDevice, stream_));
            forward_target_body(B, (p + B == N) ? 1 : 0, false, true);
        }
        std::vector<float> raw((size_t)VOCAB_SIZE);
        CUDA_CHECK(cudaMemcpyAsync(raw.data(), d_logits_, (size_t)VOCAB_SIZE * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::vector<float> outc((size_t)VOCAB_SIZE);
        for (int i = 0; i < VOCAB_SIZE; ++i) {
            float y = raw[(size_t)i] * LOGIT_SCALE;
            outc[(size_t)i] = LOGIT_SOFTCAP * tanhf(y / LOGIT_SOFTCAP);
        }
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) { err = "cannot open " + path; return false; }
        ofs.write(reinterpret_cast<const char*>(outc.data()), (std::streamsize)(outc.size() * sizeof(float)));
        return (bool)ofs;
    }

    int max_seq() const { return max_seq_; }
    int max_verify_T() const { return max_verify_T_; }

private:
    // ======================= profiling =======================
public:
    enum ProfSlot {
        PS_EMBED = 0, PS_QKVG, PS_ROPEKV, PS_ATTN, PS_ATTNO, PS_ANORM,
        PS_MLPGU, PS_MLPACT, PS_MLPDOWN, PS_FFNNORM, PS_FINALNORM, PS_LMH, PS_ARGMAX,
        PS_WQ = 13, PS_WK, PS_WV, PS_WGATE, PS_MLPGATE, PS_MLPUP, PS_WO,
        PS_DF_EMBED = 20, PS_DF_ACONV, PS_DF_QKV, PS_DF_ROPE, PS_DF_ATTN, PS_DF_WO, PS_DF_FCONV,
        PS_DF_GU, PS_DF_ACT, PS_DF_DOWN, PS_DF_FNORM, PS_DF_LMH, PS_DF_TOPK, PS_DF_SEL,
        PS_CM_FC = 40, PS_CM_KV,
        PS_NUM = 48
    };
    static const char* prof_slot_name(int s) {
        static const char* names[PS_NUM] = {
            "target.embed+anorm", "target.qkvg_mm", "target.rope+kvstore", "target.attn",
            "target.wo+gate_mul", "target.attn_ffn_norm", "target.mlp_gate_up", "target.silu_mul",
            "target.mlp_down", "target.post_ffn_norm", "target.final_norm", "target.lm_head",
            "target.argmax",
            "target.wq_mm", "target.wk_mm", "target.wv_mm", "target.wgate_mm",
            "target.mlp_gate_mm", "target.mlp_up_mm", "target.wo_mm",
            "df.embed", "df.aconv_proj+conv", "df.qkv_mm", "df.qk_rope", "df.attn", "df.wo+conv",
            "df.fnorm+conv", "df.gate_up", "df.silu", "df.down+conv+add", "df.final_norm",
            "df.lm_head", "df.topk16", "df.selector",
            nullptr,
            "commit.fc", "commit.kv"
        };
        if (s < 0 || s >= PS_NUM || !names[s]) return "other";
        return names[s];
    }
    void prof_mark(int slot) {
        if (!prof_enabled_) return;
        cudaEvent_t ev = nullptr;
        if (cudaEventCreate(&ev) != cudaSuccess) return;
        cudaEventRecord(ev, stream_);
        prof_events_.push_back({slot, ev});
    }
    void prof_reset() {
        for (auto& p : prof_events_) if (p.second) cudaEventDestroy(p.second);
        prof_events_.clear();
    }
    void prof_dump(const char* label, int reps) {
        if (prof_events_.empty()) return;
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        double sum[PS_NUM];
        for (int i = 0; i < PS_NUM; ++i) sum[i] = 0.0;
        for (size_t i = 1; i < prof_events_.size(); ++i) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, prof_events_[i - 1].second, prof_events_[i].second) == cudaSuccess) {
                const int s = prof_events_[i].first;
                if (s >= 0 && s < PS_NUM) sum[s] += ms;
            }
        }
        double total = 0.0;
        for (int i = 0; i < PS_NUM; ++i) total += sum[i];
        printf("[PROF] %s: total=%.3f ms/rep (reps=%d)\n", label, total / reps, reps);
        for (int i = 0; i < PS_NUM; ++i) {
            if (sum[i] > 0.0) printf("[PROF]   %-24s %8.3f ms/rep (%5.1f%%)\n", prof_slot_name(i), sum[i] / reps,
                                      total > 0 ? 100.0 * sum[i] / total : 0.0);
        }
        prof_reset();
    }
    double time_graph(cudaGraphExec_t g, int reps, bool is_draft = false, bool body_fallback_t1 = false,
                      int fallback_T = 1, int commit_n = 0) {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        CUDA_CHECK(cudaEventRecord(e0, stream_));
        for (int i = 0; i < reps; ++i) {
            if (g) CUDA_CHECK(cudaGraphLaunch(g, stream_));
            else if (is_draft) draft_body();
            else if (commit_n > 0) dflash_commit_body(commit_n, d_taps_, false);
            else forward_target_body(fallback_T, fallback_T, true, false);
        }
        CUDA_CHECK(cudaEventRecord(e1, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
        return (double)ms / reps;
    }
    void run_profile(int reps) {
        if (reps < 1) reps = 1;
        int zero = 0;
        CUDA_CHECK(cudaMemcpyAsync(d_pos_base_, &zero, sizeof(int), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_ctx_len_, &zero, sizeof(int), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        printf("[PROF] smem_mmvq=%d reps=%d\n", use_mmvq_smem_ ? 1 : 0, reps);
        for (int T : {1, 16, 32, 64, 128}) {
            if (T > max_verify_T_ && T != 1) continue;
            cudaGraphExec_t g = graph_verify_arr_[T];
            double ms = time_graph(g, reps, false, true, T);
            printf("[PROF] verify T=%3d : %8.3f ms/step  (%.1f tok/s if 1 tok, %.1f tok/s at T)\n",
                   T, ms, 1000.0 / ms, 1000.0 * T / ms);
        }
        if (has_df_) {
            double ms = time_graph(graph_draft_, reps, true);
            printf("[PROF] draft block  : %8.3f ms/step\n", ms);
            for (int n : {1, 4, 8, 16}) {
                cudaGraphExec_t g = graph_commit_arr_[n];
                double cms = time_graph(g, reps, false, false, 1, n);
                printf("[PROF] commit n=%2d  : %8.3f ms/step\n", n, cms);
            }
        }
        // Detailed sub-phase breakdown (direct body launches, same kernels as graphs).
        prof_enabled_ = true;
        prof_reset();
        for (int i = 0; i < reps; ++i) forward_target_body(1, 1, true, false);
        prof_dump("verify T=1 body", reps);
        for (int i = 0; i < reps; ++i) forward_target_body(16, 16, true, false);
        prof_dump("verify T=16 body", reps);
        if (has_df_) {
            for (int i = 0; i < reps; ++i) draft_body();
            prof_dump("draft body (B=16)", reps);
            for (int i = 0; i < reps; ++i) dflash_commit_body(16, d_taps_, false);
            prof_dump("commit body (n=16)", reps);
        }
        prof_enabled_ = false;
        prof_reset();
    }

private:
    // ======================= state =======================
    std::string model_path_, dflash_path_;
    std::string format_ = "gguf";
    std::string format_override_;
    std::unique_ptr<exl3::SafetensorsModel> exl3_model_;
    __half* d_exl3_xh_ = nullptr;
    float* d_exl3_partial_ = nullptr;
    float* d_exl3_qnorm_f32_ = nullptr;
    float* d_exl3_knorm_f32_ = nullptr;
    size_t exl3_max_k_ = 0;
    size_t exl3_max_npad_ = 0;
    size_t exl3_max_partial_bytes_ = 0;
    bool use_mmvq_smem_ = true;
    bool prof_enabled_ = false;
    std::vector<std::pair<int, cudaEvent_t>> prof_events_;
    int max_seq_ = 32768;
    int max_verify_T_ = 128;
    int prefill_chunk_ = 512;
    int pl_boost_ctx_ = 17;
    int pl_boost_avail_ = 256;
    int cur_pos_ = 0;
    int df_ctx_len_ = 0;
    bool has_df_ = false;
    bool graphs_captured_ = false;

    cudaStream_t stream_ = nullptr;
    cudaStream_t s_fork_[3] = {nullptr, nullptr, nullptr};
    cudaEvent_t ev_go_ = nullptr;
    cudaEvent_t ev_done_[3] = {nullptr, nullptr, nullptr};
    cublasHandle_t cublas_ = nullptr;

    // Host-side persistent SAM for hybrid mode
    SamLookup sam_;
    LayerSchedule schedule_;

    // Allocations
    std::vector<void*> allocs_;
    void* gpu_alloc(size_t bytes) {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        allocs_.push_back(p);
        return p;
    }
    void free_all() {
        for (auto* g : graphs_) if (g) cudaGraphExecDestroy(g);
        graphs_.clear();
        for (auto& kv : graph_verify_) if (kv.second) cudaGraphExecDestroy(kv.second);
        graph_verify_.clear();
        for (auto& kv : graph_commit_) if (kv.second) cudaGraphExecDestroy(kv.second);
        graph_commit_.clear();
        graph_draft_ = nullptr;
        for (int i = 0; i < 129; ++i) { graph_verify_arr_[i] = nullptr; graph_commit_arr_[i] = nullptr; }
        for (void* p : allocs_) if (p) cudaFree(p);
        allocs_.clear();
    }

    // Loaded weight descriptors
    ModelWeights mw_;
    DrafterWeights dw_;
    std::vector<std::unique_ptr<GgufFile>> loaders_;

    // Target caches
    __nv_bfloat16* d_k_cache_ = nullptr;
    __nv_bfloat16* d_v_cache_ = nullptr;
    __nv_bfloat16* d_df_k_cache_ = nullptr;
    __nv_bfloat16* d_df_v_cache_ = nullptr;

    // Target scratch
    static constexpr int MAX_B_ = 512;
    __nv_bfloat16* d_x_ = nullptr;
    __nv_bfloat16* d_h_ = nullptr;
    __nv_bfloat16* d_xn_ = nullptr;
    __nv_bfloat16* d_q_raw_ = nullptr;
    __nv_bfloat16* d_k_raw_ = nullptr;
    __nv_bfloat16* d_v_raw_ = nullptr;
    __nv_bfloat16* d_qn_ = nullptr;
    __nv_bfloat16* d_kn_ = nullptr;
    __nv_bfloat16* d_gate_ = nullptr;
    __nv_bfloat16* d_attn_ = nullptr;
    __nv_bfloat16* d_attn_o_ = nullptr;
    __nv_bfloat16* d_mlp_gate_ = nullptr;
    __nv_bfloat16* d_mlp_up_ = nullptr;
    __nv_bfloat16* d_mlp_act_ = nullptr;
    __nv_bfloat16* d_mlp_down_ = nullptr;
    __nv_bfloat16* d_taps_ = nullptr;
    float* d_logits_ = nullptr;
    int64_t* d_out_ids_ = nullptr;
    int64_t* d_tok_ids_ = nullptr;
    int* d_pos_base_ = nullptr;
    int* d_ctx_len_ = nullptr;
    int* d_commit_pos_ = nullptr;
    int64_t* d_anchor_ = nullptr;
    int64_t* d_draft_block_ = nullptr;
    q4iq::block_q8_1* d_q8_ = nullptr;
    uint8_t* d_q8p_ = nullptr;
    __nv_bfloat16* d_wtile_ = nullptr;
    size_t wtile_elems_ = 0;

    // Drafter scratch
    __nv_bfloat16* d_df_x_ = nullptr;
    __nv_bfloat16* d_df_h_ = nullptr;
    __nv_bfloat16* d_df_ac_ = nullptr;
    __nv_bfloat16* d_df_c1_ = nullptr;
    __nv_bfloat16* d_df_qraw_ = nullptr;
    __nv_bfloat16* d_df_kraw_ = nullptr;
    __nv_bfloat16* d_df_vraw_ = nullptr;
    __nv_bfloat16* d_df_qrot_ = nullptr;
    __nv_bfloat16* d_df_krot_ = nullptr;
    __nv_bfloat16* d_df_attn_ = nullptr;
    __nv_bfloat16* d_df_o_ = nullptr;
    __nv_bfloat16* d_df_c1b_ = nullptr;
    __nv_bfloat16* d_df_mc_ = nullptr;
    __nv_bfloat16* d_df_c2_ = nullptr;
    __nv_bfloat16* d_df_gate_ = nullptr;
    __nv_bfloat16* d_df_up_ = nullptr;
    __nv_bfloat16* d_df_act_ = nullptr;
    __nv_bfloat16* d_df_dn_ = nullptr;
    __nv_bfloat16* d_df_xn_ = nullptr;
    float* d_df_logits_ = nullptr;
    float* d_df_vals_ = nullptr;
    int64_t* d_df_ids_ = nullptr;
    __nv_bfloat16* d_df_hproj_ = nullptr;
    __nv_bfloat16* d_df_ctx_h_ = nullptr;
    __nv_bfloat16* d_df_kctx_ = nullptr;
    __nv_bfloat16* d_df_vctx_ = nullptr;

    // Graphs
    cudaGraphExec_t graph_verify_arr_[129]{};
    cudaGraphExec_t graph_commit_arr_[129]{};
    cudaGraphExec_t graph_draft_ = nullptr;
    std::unordered_map<int, cudaGraphExec_t> graph_verify_;
    std::unordered_map<int, cudaGraphExec_t> graph_commit_;
    std::vector<cudaGraphExec_t> graphs_;

    // ======================= helpers =======================
    LayerSchedule& schedule() { return schedule_; }

    static bool is_target_qk_tensor(const std::string& name) {
        if (name.rfind("blk.", 0) != 0) return false;
        if (name.find(".attn_q.weight") != std::string::npos) return true;
        if (name.find(".attn_k.weight") != std::string::npos) return true;
        return false;
    }

    bool make_gmat(const std::unordered_map<std::string, void*>& ptrs, const std::unordered_map<std::string, uint64_t>& rowbytes,
                   const std::string& name, GMat& out) {
        const GgufTensor* t = current_loader_->find_tensor(name);
        if (!t) return false;
        auto it = ptrs.find(name);
        if (it == ptrs.end()) return false;
        out.ptr = reinterpret_cast<const uint8_t*>(it->second);
        out.gtype = t->type;
        out.K = (int)t->dims[0];
        out.N = (int)t->dims[1];
        out.row_bytes = (size_t)rowbytes.at(name);
        out.nbytes = t->nbytes;
        out.is_bf16 = (t->type == q4iq::GGML_TYPE_BF16);
        out.is_f32 = (t->type == q4iq::GGML_TYPE_F32);
        return true;
    }

    // Load a complete GGUF's tensors into one GPU slab. Returns pointer map.
    bool load_slab(GgufFile& gf, bool deinterleave_target_qk,
                   std::unordered_map<std::string, void*>& ptrs,
                   std::unordered_map<std::string, uint64_t>& rowbytes,
                   uint8_t** slab_out, size_t& slab_bytes_out, std::string& err) {
        const auto& tensors = gf.raw_tensors();
        size_t total = 0;
        for (const auto& t : tensors) total += align256((size_t)t.nbytes);
        uint8_t* slab = reinterpret_cast<uint8_t*>(gpu_alloc(total));
        slab_bytes_out = total;
        size_t cur = 0;
        size_t max_bytes = 0, max_qk = 0;
        for (const auto& t : tensors) {
            if (!t.type_known) { err = "unknown type for tensor " + t.name; return false; }
            max_bytes = std::max(max_bytes, (size_t)t.nbytes);
            if (is_target_qk_tensor(t.name) && deinterleave_target_qk) max_qk = std::max(max_qk, (size_t)t.nbytes);
        }
        std::vector<uint8_t> hbuf(max_bytes);
        std::vector<uint8_t> htmp(max_qk ? max_qk : 1);
        const size_t N_rows = tensors.empty() ? 1 : (size_t)tensors[0].dims[1];
        (void)N_rows;
        for (const auto& t : tensors) {
            if (t.nbytes != 0 && !gf.read_tensor(t, hbuf.data(), err)) return false;
            uint8_t* dst = slab + cur;
            const size_t row_bytes = (t.dims[1] > 0) ? (size_t)t.nbytes / (size_t)t.dims[1] : 0;
            if (deinterleave_target_qk && is_target_qk_tensor(t.name)) {
                const int n_heads = (t.name.find(".attn_q.weight") != std::string::npos)
                                  ? NUM_Q_HEADS : NUM_KV_HEADS;
                if ((int)t.dims[1] != n_heads * HEAD_DIM) {
                    err = "unexpected Q/K row count for " + t.name; return false;
                }
                deinterleave_rope_rows_host(hbuf.data(), htmp.data(), n_heads, HEAD_DIM, row_bytes);
                CUDA_CHECK(cudaMemcpy(dst, htmp.data(), (size_t)t.nbytes, cudaMemcpyHostToDevice));
            } else {
                if (t.nbytes) CUDA_CHECK(cudaMemcpy(dst, hbuf.data(), (size_t)t.nbytes, cudaMemcpyHostToDevice));
            }
            ptrs[t.name] = dst;
            rowbytes[t.name] = row_bytes;
            cur += align256((size_t)t.nbytes);
        }
        *slab_out = slab;
        return true;
    }

    // Return a device F32 pointer for a vector/conv-base tensor (F32 direct from
    // slab, otherwise converted on host).
    const float* get_f32(const GgufFile& gf, const std::unordered_map<std::string, void*>& ptrs,
                         const std::unordered_map<std::string, uint64_t>& rowbytes,
                         const std::string& name, size_t expected_len) {
        const GgufTensor* t = gf.find_tensor(name);
        if (!t) { fprintf(stderr, "Missing f32 tensor %s\n", name.c_str()); std::exit(1); }
        const size_t nelem = (size_t)t->nelem;
        if (nelem != expected_len) {
            fprintf(stderr, "Tensor %s nelem %zu != expected %zu\n", name.c_str(), nelem, expected_len);
            std::exit(1);
        }
        if (t->type == q4iq::GGML_TYPE_F32) {
            return reinterpret_cast<const float*>(ptrs.at(name));
        }
        std::vector<uint8_t> raw((size_t)t->nbytes);
        std::string err;
        if (!gf.read_tensor(*t, raw.data(), err)) { fprintf(stderr, "%s\n", err.c_str()); std::exit(1); }
        std::vector<float> f32(nelem);
        if (t->type == q4iq::GGML_TYPE_F16) {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < nelem; ++i) f32[i] = __half2float(*reinterpret_cast<const half*>(&h[i]));
        } else if (t->type == q4iq::GGML_TYPE_BF16) {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0; i < nelem; ++i) {
                uint32_t u = (uint32_t)h[i] << 16;
                float v; std::memcpy(&v, &u, 4); f32[i] = v;
            }
        } else {
            fprintf(stderr, "Tensor %s has non-float type %u for f32 vector\n", name.c_str(), t->type);
            std::exit(1);
        }
        float* d = reinterpret_cast<float*>(gpu_alloc(nelem * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d, f32.data(), nelem * sizeof(float), cudaMemcpyHostToDevice));
        return d;
    }

    bool exl3_upload(const exl3::SafetensorsModel& m, const std::string& name,
                     uint8_t* slab, size_t& cur, const void*& ptr_out, std::string& err) {
        const exl3::TensorInfo* ti = m.find(name);
        if (!ti) { err = "missing tensor " + name; return false; }
        const size_t nb = (size_t)m.tensor_bytes(*ti);
        std::vector<uint8_t> buf(nb);
        if (!m.read(name, buf.data(), err)) return false;
        uint8_t* dst = slab + cur;
        if (nb) CUDA_CHECK(cudaMemcpy(dst, buf.data(), nb, cudaMemcpyHostToDevice));
        cur += align256(nb);
        ptr_out = dst;
        return true;
    }

    bool exl3_make_gmat(const exl3::SafetensorsModel& m, const std::string& prefix, int expected_N,
                        uint8_t* slab, size_t& cur, GMat& out, std::string& err) {
        exl3::Exl3TensorSpec sp;
        if (!exl3::describe_exl3_tensor(m, prefix, expected_N, sp, err)) return false;
        const void* trel = nullptr;
        const void* suh = nullptr;
        const void* svh = nullptr;
        if (!exl3_upload(m, prefix + ".trellis", slab, cur, trel, err)) return false;
        if (!exl3_upload(m, prefix + ".suh", slab, cur, suh, err)) return false;
        if (!exl3_upload(m, prefix + ".svh", slab, cur, svh, err)) return false;
        out = GMat();
        out.is_exl3 = true;
        out.gtype = 0xEEEEu;
        out.K = sp.K;
        out.N = sp.N;
        out.Npad = sp.Npad;
        out.k_tiles = sp.k_tiles;
        out.bits_mode = sp.bits_mode;
        out.trel = trel;
        out.suh = suh;
        out.svh = svh;
        const int wnt = exl3_wnt_for(sp.Npad);
        const int ks = exl3_k_splits_for(sp.K, sp.Npad, wnt);
        exl3_max_k_ = std::max(exl3_max_k_, (size_t)sp.K);
        exl3_max_npad_ = std::max(exl3_max_npad_, (size_t)sp.Npad);
        exl3_max_partial_bytes_ = std::max(exl3_max_partial_bytes_,
                                           (size_t)ks * (size_t)128 * (size_t)sp.Npad * sizeof(float));
        return true;
    }

    bool exl3_load_norm_f32(const exl3::SafetensorsModel& m, const std::string& name,
                            bool add_one, const float*& out, std::string& err) {
        const exl3::TensorInfo* ti = m.find(name);
        if (!ti || ti->dtype != "BF16" || ti->shape.size() != 1 || (int)ti->shape[0] != HIDDEN_SIZE) {
            err = "bad norm tensor " + name;
            return false;
        }
        std::vector<uint8_t> raw((size_t)m.tensor_bytes(*ti));
        if (!m.read(name, raw.data(), err)) return false;
        std::vector<float> f(HIDDEN_SIZE);
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            uint16_t u = 0;
            std::memcpy(&u, raw.data() + (size_t)i * 2, 2);
            const uint32_t bits = (uint32_t)u << 16;
            float v = 0.0f;
            std::memcpy(&v, &bits, 4);
            f[(size_t)i] = v + (add_one ? 1.0f : 0.0f);
        }
        float* d = reinterpret_cast<float*>(gpu_alloc((size_t)HIDDEN_SIZE * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d, f.data(), (size_t)HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
        out = d;
        return true;
    }

    bool load_target_exl3() {
        std::string err;
        exl3_model_ = std::make_unique<exl3::SafetensorsModel>();
        if (!exl3_model_->open_dir(model_path_, err)) {
            fprintf(stderr, "ERROR: %s\n", err.c_str());
            return false;
        }
        exl3::Exl3ModelInfo mi;
        if (!exl3::validate_muse_glimmer_exl3(*exl3_model_, mi, err)) {
            fprintf(stderr, "ERROR: EXL3 validation failed: %s\n", err.c_str());
            return false;
        }
        printf("Target EXL3: %s (%d tensors, %d language tensors, layer_bits=%.1f head_bits=%.1f, lang=%.2f GiB)\n",
               model_path_.c_str(), mi.total_tensors, mi.lang_tensors, mi.layer_bits, mi.head_bits,
               (double)mi.lang_bytes / 1073741824.0);
        const auto& m = *exl3_model_;

        // Compute GPU slab size for embed + lm_head + 52*8 linears' trellis/suh/svh.
        size_t total = 0;
        auto add_name = [&](const std::string& n) -> bool {
            const exl3::TensorInfo* ti = m.find(n);
            if (!ti) { err = "missing required tensor " + n; return false; }
            total += align256((size_t)m.tensor_bytes(*ti));
            return true;
        };
        if (!add_name("model.language_model.embed_tokens.weight")) { fprintf(stderr, "ERROR: %s\n", err.c_str()); return false; }
        for (const char* s : {".trellis", ".suh", ".svh"}) {
            if (!add_name(std::string("lm_head") + s)) { fprintf(stderr, "ERROR: %s\n", err.c_str()); return false; }
        }
        const char* const* lnames = exl3::exl3_layer_linear_names();
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const std::string lp = exl3::exl3_layer_prefix(l);
            for (int mi_ = 0; mi_ < 8; ++mi_) {
                for (const char* s : {".trellis", ".suh", ".svh"}) {
                    if (!add_name(lp + lnames[mi_] + s)) {
                        fprintf(stderr, "ERROR: %s\n", err.c_str());
                        return false;
                    }
                }
            }
        }
        uint8_t* slab = reinterpret_cast<uint8_t*>(gpu_alloc(total));
        size_t cur = 0;

        // Embedding
        const void* embed_ptr = nullptr;
        if (!exl3_upload(m, "model.language_model.embed_tokens.weight", slab, cur, embed_ptr, err)) {
            fprintf(stderr, "ERROR: loading embed_tokens: %s\n", err.c_str());
            return false;
        }
        mw_.token_embd = GMat();
        mw_.token_embd.ptr = reinterpret_cast<const uint8_t*>(embed_ptr);
        mw_.token_embd.gtype = q4iq::GGML_TYPE_BF16;
        mw_.token_embd.is_bf16 = true;
        mw_.token_embd.K = HIDDEN_SIZE;
        mw_.token_embd.N = VOCAB_SIZE;
        mw_.token_embd.row_bytes = (size_t)HIDDEN_SIZE * 2;
        mw_.token_embd.nbytes = (size_t)VOCAB_SIZE * HIDDEN_SIZE * 2;

        // lm_head (6 bpw EXL3, padded N=202112)
        if (!exl3_make_gmat(m, "lm_head", VOCAB_SIZE, slab, cur, mw_.output, err)) {
            fprintf(stderr, "ERROR: loading lm_head: %s\n", err.c_str());
            return false;
        }
        if (!exl3_load_norm_f32(m, "model.language_model.norm.weight", false, mw_.output_norm, err)) {
            fprintf(stderr, "ERROR: %s\n", err.c_str());
            return false;
        }

        // Shared weightless QK-norm weights: q scaled by qk_scale_factor (3.87), k by 1.0
        {
            std::vector<float> qn((size_t)HEAD_DIM, QK_SCALE_FACTOR);
            std::vector<float> kn((size_t)HEAD_DIM, 1.0f);
            d_exl3_qnorm_f32_ = reinterpret_cast<float*>(gpu_alloc((size_t)HEAD_DIM * sizeof(float)));
            d_exl3_knorm_f32_ = reinterpret_cast<float*>(gpu_alloc((size_t)HEAD_DIM * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_exl3_qnorm_f32_, qn.data(), (size_t)HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_exl3_knorm_f32_, kn.data(), (size_t)HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice));
        }

        const exl3::Exl3ArchDims dims;
        GMat* lws[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const std::string lp = exl3::exl3_layer_prefix(l);
            auto& lw = mw_.layers[l];
            lws[0] = &lw.wq; lws[1] = &lw.wk; lws[2] = &lw.wv; lws[3] = &lw.wo;
            lws[4] = &lw.wgate; lws[5] = &lw.mlp_gate; lws[6] = &lw.mlp_up; lws[7] = &lw.mlp_down;
            for (int mi_ = 0; mi_ < 8; ++mi_) {
                if (!exl3_make_gmat(m, lp + lnames[mi_], dims.N[mi_], slab, cur, *lws[mi_], err)) {
                    fprintf(stderr, "ERROR: loading %s%s: %s\n", lp.c_str(), lnames[mi_], err.c_str());
                    return false;
                }
            }
            // Sandwich ("centered") norms: effective weight = stored BF16 + 1.0
            if (!exl3_load_norm_f32(m, lp + "input_layernorm.weight", true, lw.attn_norm, err) ||
                !exl3_load_norm_f32(m, lp + "post_attention_layernorm.weight", true, lw.post_attn_norm, err) ||
                !exl3_load_norm_f32(m, lp + "pre_feedforward_layernorm.weight", true, lw.ffn_norm, err) ||
                !exl3_load_norm_f32(m, lp + "post_feedforward_layernorm.weight", true, lw.post_ffn_norm, err)) {
                fprintf(stderr, "ERROR: loading norms layer %d: %s\n", l, err.c_str());
                return false;
            }
            lw.q_norm = d_exl3_qnorm_f32_;
            lw.k_norm = d_exl3_knorm_f32_;
        }
        schedule_ = build_layer_schedule();
        if (!validate_layer_schedule(schedule_)) { fprintf(stderr, "ERROR: layer schedule invalid\n"); return false; }
        printf("Loaded EXL3 weights to GPU: %.2f GiB (scratch: max_k=%zu max_npad=%zu partial=%.1f MiB)\n",
               (double)total / 1073741824.0, exl3_max_k_, exl3_max_npad_,
               (double)exl3_max_partial_bytes_ / 1048576.0);
        return true;
    }

    bool load_target() {
        if (format_ == "exl3") return load_target_exl3();
        auto gf_ptr = std::make_unique<GgufFile>();
        std::string err;
        if (!gf_ptr->open(model_path_, err)) { fprintf(stderr, "ERROR: %s\n", err.c_str()); return false; }
        ValidateReport rep = validate_muse_glimmer_target(*gf_ptr);
        if (!rep.ok) { fprintf(stderr, "ERROR: target GGUF validation failed:\n%s\n", rep.summary().c_str()); return false; }
        printf("Target GGUF: %s (%zu tensors, %s)\n", model_path_.c_str(), gf_ptr->raw_tensors().size(),
               rep.summary().c_str());
        loaders_.push_back(std::move(gf_ptr));
        current_loader_ = loaders_.back().get();
        GgufFile& gf = *current_loader_;

        std::unordered_map<std::string, void*> ptrs;
        std::unordered_map<std::string, uint64_t> rbs;
        uint8_t* slab = nullptr; size_t slab_bytes = 0;
        if (!load_slab(gf, true, ptrs, rbs, &slab, slab_bytes, err)) {
            fprintf(stderr, "ERROR: loading target tensors: %s\n", err.c_str()); return false;
        }
        printf("Loaded target weights to GPU: %.2f GiB\n", slab_bytes / 1073741824.0);
        if (!make_gmat(ptrs, rbs, "token_embd.weight", mw_.token_embd)) return false;
        if (!make_gmat(ptrs, rbs, "output.weight", mw_.output)) return false;
        mw_.output_norm = get_f32(gf, ptrs, rbs, "output_norm.weight", HIDDEN_SIZE);

        for (int l = 0; l < NUM_LAYERS; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& lw = mw_.layers[l];
            if (!make_gmat(ptrs, rbs, p + "attn_q.weight", lw.wq)) return false;
            if (!make_gmat(ptrs, rbs, p + "attn_k.weight", lw.wk)) return false;
            if (!make_gmat(ptrs, rbs, p + "attn_v.weight", lw.wv)) return false;
            if (!make_gmat(ptrs, rbs, p + "attn_output.weight", lw.wo)) return false;
            if (!make_gmat(ptrs, rbs, p + "attn_gate.weight", lw.wgate)) return false;
            if (!make_gmat(ptrs, rbs, p + "ffn_gate.weight", lw.mlp_gate)) return false;
            if (!make_gmat(ptrs, rbs, p + "ffn_up.weight", lw.mlp_up)) return false;
            if (!make_gmat(ptrs, rbs, p + "ffn_down.weight", lw.mlp_down)) return false;
            lw.attn_norm = get_f32(gf, ptrs, rbs, p + "attn_norm.weight", HIDDEN_SIZE);
            lw.post_attn_norm = get_f32(gf, ptrs, rbs, p + "post_attention_norm.weight", HIDDEN_SIZE);
            lw.ffn_norm = get_f32(gf, ptrs, rbs, p + "ffn_norm.weight", HIDDEN_SIZE);
            lw.post_ffn_norm = get_f32(gf, ptrs, rbs, p + "post_ffw_norm.weight", HIDDEN_SIZE);
            lw.q_norm = get_f32(gf, ptrs, rbs, p + "attn_q_norm.weight", HEAD_DIM);
            lw.k_norm = get_f32(gf, ptrs, rbs, p + "attn_k_norm.weight", HEAD_DIM);
        }
        schedule_ = build_layer_schedule();
        if (!validate_layer_schedule(schedule_)) { fprintf(stderr, "ERROR: layer schedule invalid\n"); return false; }
        return true;
    }

    bool load_drafter() {
        auto gf_ptr = std::make_unique<GgufFile>();
        std::string err;
        if (!gf_ptr->open(dflash_path_, err)) { fprintf(stderr, "ERROR: %s\n", err.c_str()); return false; }
        ValidateReport rep = validate_dflash2_drafter(*gf_ptr);
        if (!rep.ok) { fprintf(stderr, "ERROR: drafter GGUF validation failed:\n%s\n", rep.summary().c_str()); return false; }
        printf("Drafter GGUF: %s (%zu tensors, %s)\n", dflash_path_.c_str(), gf_ptr->raw_tensors().size(),
               rep.summary().c_str());
        loaders_.push_back(std::move(gf_ptr));
        current_loader_ = loaders_.back().get();
        GgufFile& gf = *current_loader_;

        std::unordered_map<std::string, void*> ptrs;
        std::unordered_map<std::string, uint64_t> rbs;
        uint8_t* slab = nullptr; size_t slab_bytes = 0;
        if (!load_slab(gf, false, ptrs, rbs, &slab, slab_bytes, err)) {
            fprintf(stderr, "ERROR: loading drafter tensors: %s\n", err.c_str()); return false;
        }
        printf("Loaded drafter weights to GPU: %.2f GiB\n", slab_bytes / 1073741824.0);

        if (!make_gmat(ptrs, rbs, "fc.weight", dw_.fc)) return false;
        if (!make_gmat(ptrs, rbs, "selector_hidden.weight", dw_.sel_hidden)) return false;
        dw_.enc_output_norm = get_f32(gf, ptrs, rbs, "enc.output_norm.weight", DF_HIDDEN_SIZE);
        dw_.output_norm = get_f32(gf, ptrs, rbs, "output_norm.weight", DF_HIDDEN_SIZE);

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& lw = dw_.layers[l];
            if (!make_gmat(ptrs, rbs, p + "attn_q.weight", lw.wq)) return false;
            if (!make_gmat(ptrs, rbs, p + "attn_k.weight", lw.wk)) return false;
            if (!make_gmat(ptrs, rbs, p + "attn_v.weight", lw.wv)) return false;
            if (!make_gmat(ptrs, rbs, p + "attn_output.weight", lw.wo)) return false;
            if (!make_gmat(ptrs, rbs, p + "ffn_gate.weight", lw.wgate)) return false;
            if (!make_gmat(ptrs, rbs, p + "ffn_up.weight", lw.wup)) return false;
            if (!make_gmat(ptrs, rbs, p + "ffn_down.weight", lw.wdown)) return false;
            if (!make_gmat(ptrs, rbs, p + "attn_conv_proj.weight", lw.aconv_proj)) return false;
            if (!make_gmat(ptrs, rbs, p + "ffn_conv_proj.weight", lw.fconv_proj)) return false;
            lw.attn_norm = get_f32(gf, ptrs, rbs, p + "attn_norm.weight", DF_HIDDEN_SIZE);
            lw.ffn_norm = get_f32(gf, ptrs, rbs, p + "ffn_norm.weight", DF_HIDDEN_SIZE);
            lw.q_norm = get_f32(gf, ptrs, rbs, p + "attn_q_norm.weight", DF_HEAD_DIM);
            lw.k_norm = get_f32(gf, ptrs, rbs, p + "attn_k_norm.weight", DF_HEAD_DIM);
            lw.aconv_base = get_f32(gf, ptrs, rbs, p + "attn_conv_base", (size_t)4 * DF_HIDDEN_SIZE);
            lw.fconv_base = get_f32(gf, ptrs, rbs, p + "ffn_conv_base", (size_t)4 * DF_HIDDEN_SIZE);
        }

        // Dequantize selector predecessor/successor codebooks to BF16 [VOCAB, 256]
        // on GPU (Q4_0/Q8_0/BF16/F32 source all supported by dequant256 helper).
        const GgufTensor* tp = gf.find_tensor("selector_predecessor.weight");
        const GgufTensor* ts = gf.find_tensor("selector_successor.weight");
        if (!tp || !ts) { fprintf(stderr, "ERROR: selector codebooks missing\n"); return false; }
        __nv_bfloat16* pred = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)VOCAB_SIZE * DF_SEL_RANK * sizeof(__nv_bfloat16)));
        __nv_bfloat16* succ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)VOCAB_SIZE * DF_SEL_RANK * sizeof(__nv_bfloat16)));
        auto dequant_cb = [&](const GgufTensor* t, const void* src, __nv_bfloat16* dst) {
            const int K = (int)t->dims[0], N = (int)t->dims[1];
            const size_t rb = (size_t)t->nbytes / (size_t)N;
            auto launch = [&](auto gt_tag) {
                constexpr int GT = decltype(gt_tag)::value;
                k_dequant_tile_bf16<GT><<<dim3((unsigned)N, (unsigned)(K / 256)), 32, 0, stream_>>>(
                    reinterpret_cast<const uint8_t*>(src), 0, N, K, rb, dst);
            };
            switch (t->type) {
                case q4iq::GGML_TYPE_Q8_0:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q8_0>{});    break;
                case q4iq::GGML_TYPE_Q4_0:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q4_0>{});    break;
                case q4iq::GGML_TYPE_IQ4_NL:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ4_NL>{});  break;
                case q4iq::GGML_TYPE_IQ4_XS:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ4_XS>{});  break;
                case q4iq::GGML_TYPE_Q4_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q4_K>{});    break;
                case q4iq::GGML_TYPE_Q5_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q5_K>{});    break;
                case q4iq::GGML_TYPE_Q6_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q6_K>{});    break;
                case q4iq::GGML_TYPE_IQ3_S:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ3_S>{});   break;
                case q4iq::GGML_TYPE_IQ3_XXS: launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ3_XXS>{}); break;
                case q4iq::GGML_TYPE_IQ2_S:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_S>{});   break;
                case q4iq::GGML_TYPE_IQ2_XS:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_XS>{});  break;
                case q4iq::GGML_TYPE_IQ2_XXS: launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_XXS>{}); break;
                case q4iq::GGML_TYPE_IQ1_M:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ1_M>{});   break;
                case q4iq::GGML_TYPE_BF16:    launch(std::integral_constant<int, q4iq::GGML_TYPE_BF16>{});    break;
                case q4iq::GGML_TYPE_F32:     launch(std::integral_constant<int, q4iq::GGML_TYPE_F32>{});     break;
                default: fprintf(stderr, "ERROR: unsupported selector codebook type %u\n", t->type); std::exit(1);
            }
        };
        dequant_cb(tp, ptrs.at("selector_predecessor.weight"), pred);
        dequant_cb(ts, ptrs.at("selector_successor.weight"), succ);
        dw_.sel_pred_cb = pred;
        dw_.sel_succ_cb = succ;
        return true;
    }

    // ======================= allocation =======================
    void allocate_caches_and_scratch() {
        const size_t H = HIDDEN_SIZE, QD = Q_DIM, KVD = KV_DIM, INTER = INTERMEDIATE;
        // KV caches: full sequence for all 52 target layers (BF16).
        const size_t kv_layer_elems = (size_t)max_seq_ * KVD;
        d_k_cache_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(NUM_LAYERS * kv_layer_elems * sizeof(__nv_bfloat16)));
        d_v_cache_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(NUM_LAYERS * kv_layer_elems * sizeof(__nv_bfloat16)));
        if (has_df_) {
            const size_t df_layer_elems = (size_t)DF_SLIDING_WINDOW * DF_KV_DIM;
            d_df_k_cache_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_NUM_LAYERS * df_layer_elems * sizeof(__nv_bfloat16)));
            d_df_v_cache_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_NUM_LAYERS * df_layer_elems * sizeof(__nv_bfloat16)));
        }

        d_x_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * H * sizeof(__nv_bfloat16)));
        d_h_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * H * sizeof(__nv_bfloat16)));
        d_xn_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * H * sizeof(__nv_bfloat16)));
        d_q_raw_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * QD * sizeof(__nv_bfloat16)));
        d_k_raw_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * KVD * sizeof(__nv_bfloat16)));
        d_v_raw_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * KVD * sizeof(__nv_bfloat16)));
        d_qn_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * QD * sizeof(__nv_bfloat16)));
        d_kn_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * KVD * sizeof(__nv_bfloat16)));
        d_gate_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * QD * sizeof(__nv_bfloat16)));
        d_attn_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * QD * sizeof(__nv_bfloat16)));
        d_attn_o_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * H * sizeof(__nv_bfloat16)));
        d_mlp_gate_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * INTER * sizeof(__nv_bfloat16)));
        d_mlp_up_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * INTER * sizeof(__nv_bfloat16)));
        d_mlp_act_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * INTER * sizeof(__nv_bfloat16)));
        d_mlp_down_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * H * sizeof(__nv_bfloat16)));
        d_taps_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * NUM_TAPS * H * sizeof(__nv_bfloat16)));
        d_logits_ = reinterpret_cast<float*>(gpu_alloc((size_t)max_verify_T_ * VOCAB_SIZE * sizeof(float)));
        d_out_ids_ = reinterpret_cast<int64_t*>(gpu_alloc((size_t)max_verify_T_ * sizeof(int64_t)));
        d_tok_ids_ = reinterpret_cast<int64_t*>(gpu_alloc((size_t)MAX_B_ * sizeof(int64_t)));
        d_pos_base_ = reinterpret_cast<int*>(gpu_alloc(sizeof(int)));
        d_ctx_len_ = reinterpret_cast<int*>(gpu_alloc(sizeof(int)));
        d_commit_pos_ = reinterpret_cast<int*>(gpu_alloc(sizeof(int)));
        d_anchor_ = reinterpret_cast<int64_t*>(gpu_alloc(sizeof(int64_t)));
        d_draft_block_ = reinterpret_cast<int64_t*>(gpu_alloc(DF_BLOCK_SIZE * sizeof(int64_t)));

        const size_t q8_blocks = (size_t)MAX_B_ * (DF_FC_IN_DIM / 32);
        d_q8_ = reinterpret_cast<q4iq::block_q8_1*>(gpu_alloc(q8_blocks * sizeof(q4iq::block_q8_1)));
        d_q8p_ = reinterpret_cast<uint8_t*>(gpu_alloc(q8_blocks * Q8PAD_BYTES));
        wtile_elems_ = 12ULL * 1024 * 1024; // 24 MiB BF16 tile buffer for cuBLAS prefill path
        d_wtile_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(wtile_elems_ * sizeof(__nv_bfloat16)));

        // EXL3 scratch (only when an EXL3 target was loaded)
        if (exl3_max_k_ > 0 && exl3_max_partial_bytes_ > 0) {
            d_exl3_xh_ = reinterpret_cast<__half*>(gpu_alloc((size_t)128 * exl3_max_k_ * sizeof(__half)));
            d_exl3_partial_ = reinterpret_cast<float*>(gpu_alloc(exl3_max_partial_bytes_));
        }

        if (has_df_) {
            d_df_x_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * H * sizeof(__nv_bfloat16)));
            d_df_h_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * H * sizeof(__nv_bfloat16)));
            d_df_ac_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * DF_CONV_COEFF_DIM * sizeof(__nv_bfloat16)));
            d_df_c1_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * H * sizeof(__nv_bfloat16)));
            d_df_qraw_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * DF_Q_DIM * sizeof(__nv_bfloat16)));
            d_df_kraw_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * DF_KV_DIM * sizeof(__nv_bfloat16)));
            d_df_vraw_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * DF_KV_DIM * sizeof(__nv_bfloat16)));
            d_df_qrot_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * DF_Q_DIM * sizeof(__nv_bfloat16)));
            d_df_krot_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * DF_KV_DIM * sizeof(__nv_bfloat16)));
            d_df_attn_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * DF_Q_DIM * sizeof(__nv_bfloat16)));
            d_df_o_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * H * sizeof(__nv_bfloat16)));
            d_df_c1b_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * H * sizeof(__nv_bfloat16)));
            d_df_mc_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * DF_CONV_COEFF_DIM * sizeof(__nv_bfloat16)));
            d_df_c2_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * H * sizeof(__nv_bfloat16)));
            d_df_gate_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)DF_BLOCK_SIZE * DF_INTERMEDIATE * sizeof(__nv_bfloat16)));
            d_df_up_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)DF_BLOCK_SIZE * DF_INTERMEDIATE * sizeof(__nv_bfloat16)));
            d_df_act_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)DF_BLOCK_SIZE * DF_INTERMEDIATE * sizeof(__nv_bfloat16)));
            d_df_dn_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * H * sizeof(__nv_bfloat16)));
            d_df_xn_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * H * sizeof(__nv_bfloat16)));
            d_df_logits_ = reinterpret_cast<float*>(gpu_alloc((size_t)DF_BLOCK_SIZE * VOCAB_SIZE * sizeof(float)));
            d_df_vals_ = reinterpret_cast<float*>(gpu_alloc((size_t)DF_PREDICT_SLOTS * DF_SEL_TOPK * sizeof(float)));
            d_df_ids_ = reinterpret_cast<int64_t*>(gpu_alloc((size_t)DF_PREDICT_SLOTS * DF_SEL_TOPK * sizeof(int64_t)));
            d_df_hproj_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(DF_BLOCK_SIZE * DF_SEL_RANK * sizeof(__nv_bfloat16)));
            d_df_ctx_h_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * H * sizeof(__nv_bfloat16)));
            d_df_kctx_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * DF_KV_DIM * sizeof(__nv_bfloat16)));
            d_df_vctx_ = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)MAX_B_ * DF_KV_DIM * sizeof(__nv_bfloat16)));
        }
    }

    // ======================= exact smem MMVQ =======================
    static bool mmvq_smem_supported(uint32_t gt) {
        switch (gt) {
            case q4iq::GGML_TYPE_Q8_0: case q4iq::GGML_TYPE_Q4_0:
            case q4iq::GGML_TYPE_IQ4_NL: case q4iq::GGML_TYPE_IQ4_XS:
            case q4iq::GGML_TYPE_Q4_K: case q4iq::GGML_TYPE_Q5_K: case q4iq::GGML_TYPE_Q6_K:
            case q4iq::GGML_TYPE_IQ3_S: case q4iq::GGML_TYPE_IQ3_XXS:
            case q4iq::GGML_TYPE_IQ2_S: case q4iq::GGML_TYPE_IQ2_XS:
            case q4iq::GGML_TYPE_IQ2_XXS: case q4iq::GGML_TYPE_IQ1_M: return true;
            default: return false;
        }
    }
    static bool mmvq_v2_supported(uint32_t gt) {
        switch (gt) {
            case q4iq::GGML_TYPE_Q8_0: case q4iq::GGML_TYPE_Q4_0:
            case q4iq::GGML_TYPE_IQ4_XS:
            case q4iq::GGML_TYPE_Q4_K: case q4iq::GGML_TYPE_Q5_K: case q4iq::GGML_TYPE_Q6_K:
            case q4iq::GGML_TYPE_IQ3_S: case q4iq::GGML_TYPE_IQ3_XXS:
            case q4iq::GGML_TYPE_IQ2_S: return true;
            default: return false;
        }
    }
    void quantize_x_q8p(const __nv_bfloat16* X, int B, int K, cudaStream_t st = nullptr) {
        if (!st) st = stream_;
        k_quantize_bf16_to_q8_pad<<<dim3((unsigned)B, (unsigned)(K / 128)), 128, 0, st>>>(
            X, d_q8p_, K);
    }
    void launch_mmvq_smem2(const GMat& W, const __nv_bfloat16* X, void* Y, int B, bool out_f32,
                           bool pre_quantized = false, cudaStream_t st = nullptr) {
        if (!st) st = stream_;
        const int K = W.K, N = W.N;
        if (!pre_quantized) quantize_x_q8p(X, B, K, st);
        const int n_blks = K >> 5;
        for (int off = 0; off < B; off += 16) {
            const int bc = std::min(16, B - off);
            const int bmax = (bc <= 1) ? 1 : ((bc <= 8) ? 8 : 16);
            const int rl = (bmax == 1) ? 1 : 2;
            const uint8_t* xq = d_q8p_ + (size_t)off * n_blks * Q8PAD_BYTES;
            void* Yc = reinterpret_cast<void*>(
                reinterpret_cast<char*>(Y) + (size_t)off * N * (out_f32 ? sizeof(float) : sizeof(__nv_bfloat16)));
            auto launch = [&](auto gt_tag) {
                constexpr int GT = decltype(gt_tag)::value;
                if (bmax == 1) {
                    const int grid = (N + 32 - 1) / 32;
                    k_mmvq_smem2<GT, 1, 1, 1><<<grid, 256, 0, st>>>(W.ptr, xq, Yc, N, K, W.row_bytes, bc, out_f32 ? 1 : 0);
                } else if (bmax == 8) {
                    const int grid = (N + 32 - 1) / 32;
                    k_mmvq_smem2<GT, 8, 1, 1><<<grid, 256, 0, st>>>(W.ptr, xq, Yc, N, K, W.row_bytes, bc, out_f32 ? 1 : 0);
                } else if (N <= 4608) {
                    const int grid = (N + 32 - 1) / 32;
                    k_mmvq_smem2<GT, 16, 1, 1><<<grid, 256, 0, st>>>(W.ptr, xq, Yc, N, K, W.row_bytes, bc, out_f32 ? 1 : 0);
                } else {
                    const int grid = (N + 64 - 1) / 64;
                    k_mmvq_smem2<GT, 16, 2, 1><<<grid, 256, 0, st>>>(W.ptr, xq, Yc, N, K, W.row_bytes, bc, out_f32 ? 1 : 0);
                }
            };
            switch (W.gtype) {
                case q4iq::GGML_TYPE_Q8_0:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q8_0>{});    break;
                case q4iq::GGML_TYPE_Q4_0:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q4_0>{});    break;
                case q4iq::GGML_TYPE_IQ4_XS:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ4_XS>{});  break;
                case q4iq::GGML_TYPE_Q4_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q4_K>{});    break;
                case q4iq::GGML_TYPE_Q5_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q5_K>{});    break;
                case q4iq::GGML_TYPE_Q6_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q6_K>{});    break;
                case q4iq::GGML_TYPE_IQ3_S:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ3_S>{});   break;
                case q4iq::GGML_TYPE_IQ3_XXS: launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ3_XXS>{}); break;
                case q4iq::GGML_TYPE_IQ2_S:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_S>{});   break;
                default: break;
            }
        }
    }
    void launch_mmvq_smem(const GMat& W, const __nv_bfloat16* X, void* Y, int B, bool out_f32) {
        const int K = W.K, N = W.N;
        q4iq::k_quantize_bf16_to_q8_1<<<dim3((unsigned)B, (unsigned)(K / 128)), 128, 0, stream_>>>(X, d_q8_, K);
        const int grid = (N + MMVQ_ROWS_PER_BLOCK - 1) / MMVQ_ROWS_PER_BLOCK;
        for (int off = 0; off < B; off += 16) {
            const int bc = std::min(16, B - off);
            const int bmax = (bc <= 1) ? 1 : ((bc <= 8) ? 8 : 16);
            const q4iq::block_q8_1* xq = d_q8_ + (size_t)off * (K / 32);
            void* Yc = reinterpret_cast<void*>(
                reinterpret_cast<char*>(Y) + (size_t)off * N * (out_f32 ? sizeof(float) : sizeof(__nv_bfloat16)));
            auto launch = [&](auto gt_tag) {
                constexpr int GT = decltype(gt_tag)::value;
                if (bmax == 1) {
                    k_mmvq_smem<GT, 1><<<grid, 256, 0, stream_>>>(W.ptr, xq, Yc, N, K, W.row_bytes, bc, out_f32 ? 1 : 0);
                } else if (bmax == 8) {
                    k_mmvq_smem<GT, 8><<<grid, 256, 0, stream_>>>(W.ptr, xq, Yc, N, K, W.row_bytes, bc, out_f32 ? 1 : 0);
                } else {
                    k_mmvq_smem<GT, 16><<<grid, 256, 0, stream_>>>(W.ptr, xq, Yc, N, K, W.row_bytes, bc, out_f32 ? 1 : 0);
                }
            };
            switch (W.gtype) {
                case q4iq::GGML_TYPE_Q8_0:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q8_0>{});    break;
                case q4iq::GGML_TYPE_Q4_0:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q4_0>{});    break;
                case q4iq::GGML_TYPE_IQ4_NL:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ4_NL>{});  break;
                case q4iq::GGML_TYPE_IQ4_XS:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ4_XS>{});  break;
                case q4iq::GGML_TYPE_Q4_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q4_K>{});    break;
                case q4iq::GGML_TYPE_Q5_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q5_K>{});    break;
                case q4iq::GGML_TYPE_Q6_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q6_K>{});    break;
                case q4iq::GGML_TYPE_IQ3_S:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ3_S>{});   break;
                case q4iq::GGML_TYPE_IQ3_XXS: launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ3_XXS>{}); break;
                case q4iq::GGML_TYPE_IQ2_S:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_S>{});   break;
                case q4iq::GGML_TYPE_IQ2_XS:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_XS>{});  break;
                case q4iq::GGML_TYPE_IQ2_XXS: launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_XXS>{}); break;
                case q4iq::GGML_TYPE_IQ1_M:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ1_M>{});   break;
                default: break;
            }
        }
    }

    // ---------------- EXL3 Tensor-Core matmul ----------------
    // Y[B, N] = X[B, K] @ W_exl3 (input/output Hadamard + suh/svh fused in
    // the kernel pipeline). M is processed in chunks of up to 128 rows; each
    // chunk uses MT in {1,2,4,8} 16-row Tensor Core tiles and the same split-K
    // partition for every token count.
    void exl3_matmul(const GMat& W, const __nv_bfloat16* X, void* Y, int B, bool out_f32) {
        const int N = W.N, Npad = W.Npad, K = W.K;
        const int wnt = exl3_wnt_for(Npad);
        const int ks = exl3_k_splits_for(K, Npad, wnt);
        const int nblocks = Npad / (wnt * 16);
        for (int off = 0; off < B; off += 128) {
            const int bc = std::min(128, B - off);
            const int mt = (bc <= 16) ? 1 : ((bc <= 32) ? 2 : ((bc <= 64) ? 4 : 8));
            const int mpad = mt * 16;
            const __nv_bfloat16* Xc = X + (size_t)off * K;
            void* Yc = reinterpret_cast<void*>(
                reinterpret_cast<char*>(Y) + (size_t)off * N * (out_f32 ? sizeof(float) : sizeof(__nv_bfloat16)));
            const int had_tasks = bc * (K / 128);
            const int had_blocks = std::min(128, std::max(1, (had_tasks + 7) / 8));
            exl3k::k_exl3_input_had<<<dim3((unsigned)had_blocks), 256, 0, stream_>>>(
                Xc, reinterpret_cast<const __half*>(W.suh), d_exl3_xh_, bc, mpad, K);
            auto launch_gemm = [&](auto mode_tag, auto mt_tag, auto wnt_tag) {
                constexpr int MODE = decltype(mode_tag)::value;
                constexpr int MT = decltype(mt_tag)::value;
                constexpr int WNT = decltype(wnt_tag)::value;
                exl3k::k_exl3_gemm<MODE, MT, WNT><<<dim3((unsigned)nblocks, (unsigned)ks), WNT * 32, 0, stream_>>>(
                    d_exl3_xh_, reinterpret_cast<const uint32_t*>(W.trel), d_exl3_partial_,
                    K, Npad, ks, K / 16);
            };
            auto dispatch_mt = [&](auto mode_tag) {
                if (mt == 1) launch_gemm(mode_tag, std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});
                else if (mt == 2) launch_gemm(mode_tag, std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{});
                else if (mt == 4) launch_gemm(mode_tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{});
                else launch_gemm(mode_tag, std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
            };
            if (W.bits_mode == 0) dispatch_mt(std::integral_constant<int, 0>{});
            else if (W.bits_mode == 1) dispatch_mt(std::integral_constant<int, 1>{});
            else dispatch_mt(std::integral_constant<int, 2>{});
            dim3 gep((unsigned)(Npad / 128), (unsigned)bc);
            if (out_f32)
                exl3k::k_exl3_epilogue<true><<<gep, 32, 0, stream_>>>(
                    d_exl3_partial_, ks, mpad, N, Npad,
                    reinterpret_cast<const __half*>(W.svh), Yc);
            else
                exl3k::k_exl3_epilogue<false><<<gep, 32, 0, stream_>>>(
                    d_exl3_partial_, ks, mpad, N, Npad,
                    reinterpret_cast<const __half*>(W.svh), Yc);
        }
    }

    // Matmul with X already quantized into d_q8p_ (see quantize_x_q8p).
    void matmul_preq(const GMat& W, const __nv_bfloat16* X, void* Y, int B, bool out_f32, cudaStream_t st = nullptr) {
        if (W.is_exl3) { exl3_matmul(W, X, Y, B, out_f32); return; }
        if (use_mmvq_smem_ && B > 1 && (W.K % 256) == 0 && !W.is_bf16 && !W.is_f32 &&
            mmvq_v2_supported(W.gtype)) {
            launch_mmvq_smem2(W, X, Y, B, out_f32, true, st);
        } else {
            matmul(W, X, Y, B, out_f32, false);
        }
    }
    // B=1 old MMVQ path with X already quantized into d_q8_, on a chosen stream.
    void launch_mmvq_direct_preq(const GMat& W, const __nv_bfloat16* X, void* Y, int B, bool out_f32, cudaStream_t st) {
        const int K = W.K, N = W.N;
        auto dispatch = [&](auto bt_tag) {
            constexpr int BT = decltype(bt_tag)::value;
            #define CALL_MMQ(GT) do { \
                if (out_f32) k_mmvq_warp<GT, BT, true><<<dim3((unsigned)((N + 3) / 4)), 128, 0, st>>>(W.ptr, d_q8_, Y, N, K, W.row_bytes, B); \
                else         k_mmvq_warp<GT, BT, false><<<dim3((unsigned)((N + 3) / 4)), 128, 0, st>>>(W.ptr, d_q8_, Y, N, K, W.row_bytes, B); \
            } while (0)
            GLIMMER_DISPATCH_QUANT(W.gtype, CALL_MMQ);
            #undef CALL_MMQ
        };
        dispatch(std::integral_constant<int, 1>{});
    }

    // ======================= matmul =======================
    void launch_mmvq_direct(const GMat& W, const __nv_bfloat16* X, void* Y, int B, bool out_f32) {
        // Handles B <= 16 or a 16-token chunk of a larger B.
        const int K = W.K, N = W.N;
        CUDA_CHECK(cudaGetLastError());
        q4iq::k_quantize_bf16_to_q8_1<<<dim3((unsigned)B, (unsigned)(K / 128)), 128, 0, stream_>>>(
            X, d_q8_, K);
        auto dispatch = [&](auto bt_tag) {
            constexpr int BT = decltype(bt_tag)::value;
            #define CALL_MM(GT) do { \
                if (out_f32) k_mmvq_warp<GT, BT, true><<<dim3((unsigned)((N + 3) / 4)), 128, 0, stream_>>>(W.ptr, d_q8_, Y, N, K, W.row_bytes, B); \
                else         k_mmvq_warp<GT, BT, false><<<dim3((unsigned)((N + 3) / 4)), 128, 0, stream_>>>(W.ptr, d_q8_, Y, N, K, W.row_bytes, B); \
            } while (0)
            GLIMMER_DISPATCH_QUANT(W.gtype, CALL_MM);
            #undef CALL_MM
        };
        if (B <= 1) dispatch(std::integral_constant<int, 1>{});
        else if (B <= 8) dispatch(std::integral_constant<int, 8>{});
        else dispatch(std::integral_constant<int, 16>{});
    }

    void launch_mm_bf16_direct(const GMat& W, const __nv_bfloat16* X, void* Y, int B, bool out_f32) {
        auto dispatch = [&](auto bt_tag) {
            constexpr int BT = decltype(bt_tag)::value;
            if (out_f32) {
                if (W.is_f32) k_mmv_f32<BT, true><<<W.N, 256, 0, stream_>>>(reinterpret_cast<const float*>(W.ptr), X, Y, W.N, W.K, B);
                else k_mmv_bf16<BT, true><<<W.N, 256, 0, stream_>>>(reinterpret_cast<const __nv_bfloat16*>(W.ptr), X, Y, W.N, W.K, B);
            } else {
                if (W.is_f32) k_mmv_f32<BT, false><<<W.N, 256, 0, stream_>>>(reinterpret_cast<const float*>(W.ptr), X, Y, W.N, W.K, B);
                else k_mmv_bf16<BT, false><<<W.N, 256, 0, stream_>>>(reinterpret_cast<const __nv_bfloat16*>(W.ptr), X, Y, W.N, W.K, B);
            }
        };
        if (B <= 1) dispatch(std::integral_constant<int, 1>{});
        else if (B <= 8) dispatch(std::integral_constant<int, 8>{});
        else dispatch(std::integral_constant<int, 16>{});
    }

    void launch_dequant_tile(const GMat& W, int row0, int Ntile) {
        const int K = W.K;
        auto launch = [&](auto gt_tag) {
            constexpr int GT = decltype(gt_tag)::value;
            k_dequant_tile_bf16<GT><<<dim3((unsigned)Ntile, (unsigned)(K / 256)), 32, 0, stream_>>>(
                W.ptr, row0, Ntile, K, W.row_bytes, d_wtile_);
        };
        switch (W.gtype) {
            case q4iq::GGML_TYPE_Q8_0:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q8_0>{});    break;
            case q4iq::GGML_TYPE_Q4_0:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q4_0>{});    break;
            case q4iq::GGML_TYPE_IQ4_NL:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ4_NL>{});  break;
            case q4iq::GGML_TYPE_IQ4_XS:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ4_XS>{});  break;
            case q4iq::GGML_TYPE_Q4_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q4_K>{});    break;
            case q4iq::GGML_TYPE_Q5_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q5_K>{});    break;
            case q4iq::GGML_TYPE_Q6_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q6_K>{});    break;
            case q4iq::GGML_TYPE_IQ3_S:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ3_S>{});   break;
            case q4iq::GGML_TYPE_IQ3_XXS: launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ3_XXS>{}); break;
            case q4iq::GGML_TYPE_IQ2_S:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_S>{});   break;
            case q4iq::GGML_TYPE_IQ2_XS:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_XS>{});  break;
            case q4iq::GGML_TYPE_IQ2_XXS: launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_XXS>{}); break;
            case q4iq::GGML_TYPE_IQ1_M:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ1_M>{});   break;
            case q4iq::GGML_TYPE_BF16:    launch(std::integral_constant<int, q4iq::GGML_TYPE_BF16>{});    break;
            case q4iq::GGML_TYPE_F32:     launch(std::integral_constant<int, q4iq::GGML_TYPE_F32>{});     break;
            default: fprintf(stderr, "Unsupported weight type %u in matmul\n", W.gtype); std::exit(1);
        }
    }

    void matmul_tc(const GMat& W, const __nv_bfloat16* X, void* Y, int B, bool out_f32) {
        const int K = W.K, N = W.N;
        int tile_rows = (int)(wtile_elems_ / (size_t)K);
        tile_rows = (tile_rows / 16) * 16;
        if (tile_rows < 16) tile_rows = 16;
        if (tile_rows > N) tile_rows = N;
        const float alpha = 1.0f, beta = 0.0f;
        for (int row0 = 0; row0 < N; row0 += tile_rows) {
            const int ntile = std::min(tile_rows, N - row0);
            launch_dequant_tile(W, row0, ntile);
            void* ysub = reinterpret_cast<void*>(
                reinterpret_cast<char*>(Y) + (size_t)row0 * (out_f32 ? sizeof(float) : sizeof(__nv_bfloat16)));
            CUBLAS_CHECK(cublasGemmEx(
                cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                ntile, B, K,
                &alpha,
                d_wtile_, CUDA_R_16BF, K,
                X,        CUDA_R_16BF, K,
                &beta,
                ysub, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }

    // Universal dispatcher: Y[B,N] = W[N,K] @ X[B,K]^T.
    // allow_tc=false avoids cuBLAS (used inside CUDA graphs / decode).
    void matmul(const GMat& W, const __nv_bfloat16* X, void* Y, int B, bool out_f32, bool allow_tc = true) {
        if (W.is_exl3) { exl3_matmul(W, X, Y, B, out_f32); return; }
        // Phase 2: unified exact MMVQ with shared-memory X_q8 staging.
        // Used for decode/verify graphs (allow_tc=false: no cuBLAS) and for
        // any B <= 16; wide prefill (B > 16, allow_tc=true) keeps the
        // dequant-tile + cuBLAS BF16-TC path.
        if (use_mmvq_smem_ && B > 1 && (W.K % 256) == 0 && !W.is_bf16 && !W.is_f32 &&
            mmvq_smem_supported(W.gtype) && (B <= 16 || !allow_tc)) {
            if (mmvq_v2_supported(W.gtype)) launch_mmvq_smem2(W, X, Y, B, out_f32);
            else launch_mmvq_smem(W, X, Y, B, out_f32);
            return;
        }
        if (B <= 16 || !allow_tc) {
            for (int off = 0; off < B; off += 16) {
                const int bc = std::min(16, B - off);
                const __nv_bfloat16* Xc = X + (size_t)off * W.K;
                void* Yc = reinterpret_cast<void*>(
                    reinterpret_cast<char*>(Y) + (size_t)off * W.N * (out_f32 ? sizeof(float) : sizeof(__nv_bfloat16)));
                if (W.is_bf16 || W.is_f32) launch_mm_bf16_direct(W, Xc, Yc, bc, out_f32);
                else launch_mmvq_direct(W, Xc, Yc, bc, out_f32);
            }
        } else {
            matmul_tc(W, X, Y, B, out_f32);
        }
    }

    // ======================= target forward =======================
    __nv_bfloat16* k_cache_layer(int l) const { return d_k_cache_ + (size_t)l * max_seq_ * KV_DIM; }
    __nv_bfloat16* v_cache_layer(int l) const { return d_v_cache_ + (size_t)l * max_seq_ * KV_DIM; }
    __nv_bfloat16* df_k_cache_layer(int l) const { return d_df_k_cache_ + (size_t)l * DF_SLIDING_WINDOW * DF_KV_DIM; }
    __nv_bfloat16* df_v_cache_layer(int l) const { return d_df_v_cache_ + (size_t)l * DF_SLIDING_WINDOW * DF_KV_DIM; }

    void embed_target(int B) {
        const GMat& E = mw_.token_embd;
        auto launch = [&](auto gt_tag) {
            constexpr int GT = decltype(gt_tag)::value;
            k_gather_rows_bf16<GT><<<dim3((unsigned)B, (unsigned)(E.K / 256)), 32, 0, stream_>>>(
                E.ptr, d_tok_ids_, d_x_, B, E.K, E.row_bytes);
        };
        if (E.is_bf16) launch(std::integral_constant<int, q4iq::GGML_TYPE_BF16>{});
        else if (E.is_f32) launch(std::integral_constant<int, q4iq::GGML_TYPE_F32>{});
        else switch (E.gtype) {
            case q4iq::GGML_TYPE_Q8_0:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q8_0>{});    break;
            case q4iq::GGML_TYPE_Q4_0:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q4_0>{});    break;
            case q4iq::GGML_TYPE_IQ4_NL:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ4_NL>{});  break;
            case q4iq::GGML_TYPE_IQ4_XS:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ4_XS>{});  break;
            case q4iq::GGML_TYPE_Q4_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q4_K>{});    break;
            case q4iq::GGML_TYPE_Q5_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q5_K>{});    break;
            case q4iq::GGML_TYPE_Q6_K:    launch(std::integral_constant<int, q4iq::GGML_TYPE_Q6_K>{});    break;
            case q4iq::GGML_TYPE_IQ3_S:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ3_S>{});   break;
            case q4iq::GGML_TYPE_IQ3_XXS: launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ3_XXS>{}); break;
            case q4iq::GGML_TYPE_IQ2_S:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_S>{});   break;
            case q4iq::GGML_TYPE_IQ2_XS:  launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_XS>{});  break;
            case q4iq::GGML_TYPE_IQ2_XXS: launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_XXS>{}); break;
            case q4iq::GGML_TYPE_IQ1_M:   launch(std::integral_constant<int, q4iq::GGML_TYPE_IQ1_M>{});   break;
            default: fprintf(stderr, "Unsupported token_embd type %u\n", E.gtype); std::exit(1);
        }
        k_rmsnorm<false, false><<<B, 256, 0, stream_>>>(d_x_, nullptr, d_x_, B, HIDDEN_SIZE, RMS_NORM_EPS);
    }

    void forward_target_body(int B, int logits_rows, bool capture_taps, bool allow_tc) {
        embed_target(B);
        prof_mark(PS_EMBED);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& lw = mw_.layers[l];
            k_rmsnorm<true, false><<<B, 256, 0, stream_>>>(d_x_, lw.attn_norm, d_h_, B, HIDDEN_SIZE, RMS_NORM_EPS);
            const bool fork_qkvg = (allow_tc == false) && use_mmvq_smem_ &&
                mmvq_smem_supported(lw.wq.gtype) && mmvq_smem_supported(lw.wk.gtype) &&
                mmvq_smem_supported(lw.wv.gtype) && mmvq_smem_supported(lw.wgate.gtype) &&
                (B > 1 ? (mmvq_v2_supported(lw.wq.gtype) && mmvq_v2_supported(lw.wk.gtype) &&
                          mmvq_v2_supported(lw.wv.gtype) && mmvq_v2_supported(lw.wgate.gtype))
                       : true) && (lw.wq.K == HIDDEN_SIZE || B == 1);
            if (fork_qkvg) {
                // Quantize d_h_ once, then fan out wq / wk / wv / wgate on 4 streams
                // (wk/wv/wgate are small and would otherwise idle most SMs).
                if (B > 1) {
                    quantize_x_q8p(d_h_, B, HIDDEN_SIZE);
                } else {
                    q4iq::k_quantize_bf16_to_q8_1<<<dim3((unsigned)B, (unsigned)(HIDDEN_SIZE / 128)), 128, 0, stream_>>>(d_h_, d_q8_, HIDDEN_SIZE);
                }
                CUDA_CHECK(cudaEventRecord(ev_go_, stream_));
                auto launch_on = [&](cudaStream_t st, const GMat& Wm, void* Yo) {
                    if (B > 1) matmul_preq(Wm, d_h_, Yo, B, false, st);
                    else launch_mmvq_direct_preq(Wm, d_h_, Yo, B, false, st);
                };
                launch_on(stream_, lw.wq, d_q_raw_);
                prof_mark(PS_WQ);
                CUDA_CHECK(cudaStreamWaitEvent(s_fork_[0], ev_go_, 0));
                launch_on(s_fork_[0], lw.wgate, d_gate_);
                CUDA_CHECK(cudaEventRecord(ev_done_[0], s_fork_[0]));
                CUDA_CHECK(cudaStreamWaitEvent(s_fork_[1], ev_go_, 0));
                launch_on(s_fork_[1], lw.wk, d_k_raw_);
                CUDA_CHECK(cudaEventRecord(ev_done_[1], s_fork_[1]));
                CUDA_CHECK(cudaStreamWaitEvent(s_fork_[2], ev_go_, 0));
                launch_on(s_fork_[2], lw.wv, d_v_raw_);
                CUDA_CHECK(cudaEventRecord(ev_done_[2], s_fork_[2]));
                for (int si = 0; si < 3; ++si) CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_done_[si], 0));
                prof_mark(PS_WK);
                prof_mark(PS_WV);
                prof_mark(PS_WGATE);
            } else {
                matmul(lw.wq, d_h_, d_q_raw_, B, false, allow_tc);
                prof_mark(PS_WQ);
                matmul(lw.wk, d_h_, d_k_raw_, B, false, allow_tc);
                prof_mark(PS_WK);
                matmul(lw.wv, d_h_, d_v_raw_, B, false, allow_tc);
                prof_mark(PS_WV);
                matmul(lw.wgate, d_h_, d_gate_, B, false, allow_tc);
                prof_mark(PS_WGATE);
            }
            const int apply_rope = layer_has_rope(l) ? 1 : 0;
            k_qknorm_rope<<<dim3((unsigned)B, NUM_Q_HEADS), 128, 0, stream_>>>(
                d_q_raw_, lw.q_norm, d_qn_, d_pos_base_, 0, B, NUM_Q_HEADS, apply_rope, ROPE_THETA, RMS_NORM_EPS);
            k_qknorm_rope<<<dim3((unsigned)B, NUM_KV_HEADS), 128, 0, stream_>>>(
                d_k_raw_, lw.k_norm, d_kn_, d_pos_base_, 0, B, NUM_KV_HEADS, apply_rope, ROPE_THETA, RMS_NORM_EPS);
            k_store_kv_cache<<<B, 256, 0, stream_>>>(
                d_kn_, d_v_raw_, k_cache_layer(l), v_cache_layer(l), d_pos_base_, B);
            prof_mark(PS_ROPEKV);
            k_attn_target<<<dim3(NUM_Q_HEADS, (unsigned)B), 128, 0, stream_>>>(
                d_qn_, k_cache_layer(l), v_cache_layer(l), d_attn_, d_pos_base_, 0, B,
                is_swa_layer(l) ? 1 : 0, SLIDING_WINDOW);
            prof_mark(PS_ATTN);
            k_sigmoid_mul_inplace<<<(B * Q_DIM + 255) / 256, 256, 0, stream_>>>(d_attn_, d_gate_, B * Q_DIM);
            matmul(lw.wo, d_attn_, d_attn_o_, B, false, allow_tc);
            prof_mark(PS_WO);
            k_rmsnorm<true, true><<<B, 256, 0, stream_>>>(
                d_attn_o_, lw.post_attn_norm, d_x_, B, HIDDEN_SIZE, POST_NORM_EPS);
            k_rmsnorm<true, false><<<B, 256, 0, stream_>>>(
                d_x_, lw.ffn_norm, d_h_, B, HIDDEN_SIZE, RMS_NORM_EPS);
            prof_mark(PS_ANORM);
            if (B > 1 && allow_tc == false && use_mmvq_smem_ && mmvq_v2_supported(lw.mlp_gate.gtype)) {
                quantize_x_q8p(d_h_, B, HIDDEN_SIZE);
                matmul_preq(lw.mlp_gate, d_h_, d_mlp_gate_, B, false);
                prof_mark(PS_MLPGATE);
                matmul_preq(lw.mlp_up, d_h_, d_mlp_up_, B, false);
                prof_mark(PS_MLPUP);
            } else {
                matmul(lw.mlp_gate, d_h_, d_mlp_gate_, B, false, allow_tc);
                prof_mark(PS_MLPGATE);
                matmul(lw.mlp_up, d_h_, d_mlp_up_, B, false, allow_tc);
                prof_mark(PS_MLPUP);
            }
            k_silu_mul<<<(B * INTERMEDIATE + 255) / 256, 256, 0, stream_>>>(
                d_mlp_act_, d_mlp_gate_, d_mlp_up_, B * INTERMEDIATE);
            prof_mark(PS_MLPACT);
            matmul(lw.mlp_down, d_mlp_act_, d_mlp_down_, B, false, allow_tc);
            prof_mark(PS_MLPDOWN);
            k_rmsnorm<true, true><<<B, 256, 0, stream_>>>(
                d_mlp_down_, lw.post_ffn_norm, d_x_, B, HIDDEN_SIZE, POST_NORM_EPS);
            const int tap = tap_index_for_layer(l);
            if (tap >= 0 && capture_taps) {
                k_capture_tap<<<B, 256, 0, stream_>>>(d_x_, d_taps_, B, HIDDEN_SIZE, tap);
            }
            prof_mark(PS_FFNNORM);
        }
        if (logits_rows > 0) {
            const __nv_bfloat16* xlog = nullptr;
            int blog = 0;
            if (logits_rows == B) {
                k_rmsnorm<true, false><<<B, 256, 0, stream_>>>(d_x_, mw_.output_norm, d_xn_, B, HIDDEN_SIZE, RMS_NORM_EPS);
                xlog = d_xn_; blog = B;
            } else {
                k_rmsnorm<true, false><<<1, 256, 0, stream_>>>(
                    d_x_ + (size_t)(B - 1) * HIDDEN_SIZE, mw_.output_norm, d_xn_, 1, HIDDEN_SIZE, RMS_NORM_EPS);
                xlog = d_xn_; blog = 1;
            }
            prof_mark(PS_FINALNORM);
            // Keep the lm-head on the exact direct MMVQ path for all verify
            // widths: a cuBLAS-captured FP32-output GEMM inside verify graphs
            // produced token diffs at T=32 (parity gate). Layer projections
            // still use BF16-TC tiles for wide prefill/verify.
            matmul(mw_.output, xlog, d_logits_, blog, true, false);
            prof_mark(PS_LMH);
            k_softcap_argmax<<<blog, 1024, 0, stream_>>>(
                d_logits_, d_out_ids_, nullptr, blog, VOCAB_SIZE, LOGIT_SCALE, LOGIT_SOFTCAP);
            prof_mark(PS_ARGMAX);
        }
    }

    // ======================= drafter =======================
    void draft_body() {
        const GMat& E = mw_.token_embd;
        auto launch_embed = [&](auto gt_tag) {
            constexpr int GT = decltype(gt_tag)::value;
            k_embed_dflash_block<GT><<<dim3(DF_BLOCK_SIZE, (unsigned)(E.K / 256)), 32, 0, stream_>>>(
                E.ptr, d_anchor_, d_df_x_, E.K, E.row_bytes);
        };
        if (E.is_bf16) launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_BF16>{});
        else if (E.is_f32) launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_F32>{});
        else switch (E.gtype) {
            case q4iq::GGML_TYPE_Q8_0:    launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_Q8_0>{});    break;
            case q4iq::GGML_TYPE_Q4_0:    launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_Q4_0>{});    break;
            case q4iq::GGML_TYPE_IQ4_NL:  launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_IQ4_NL>{});  break;
            case q4iq::GGML_TYPE_IQ4_XS:  launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_IQ4_XS>{});  break;
            case q4iq::GGML_TYPE_Q4_K:    launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_Q4_K>{});    break;
            case q4iq::GGML_TYPE_Q5_K:    launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_Q5_K>{});    break;
            case q4iq::GGML_TYPE_Q6_K:    launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_Q6_K>{});    break;
            case q4iq::GGML_TYPE_IQ3_S:   launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_IQ3_S>{});   break;
            case q4iq::GGML_TYPE_IQ3_XXS: launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_IQ3_XXS>{}); break;
            case q4iq::GGML_TYPE_IQ2_S:   launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_S>{});   break;
            case q4iq::GGML_TYPE_IQ2_XS:  launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_XS>{});  break;
            case q4iq::GGML_TYPE_IQ2_XXS: launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_IQ2_XXS>{}); break;
            case q4iq::GGML_TYPE_IQ1_M:   launch_embed(std::integral_constant<int, q4iq::GGML_TYPE_IQ1_M>{});   break;
            default: fprintf(stderr, "Unsupported token_embd type %u\n", E.gtype); std::exit(1);
        }
        prof_mark(PS_DF_EMBED);

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const auto& lw = dw_.layers[l];
            k_rmsnorm<true, false><<<DF_BLOCK_SIZE, 256, 0, stream_>>>(
                d_df_x_, lw.attn_norm, d_df_h_, DF_BLOCK_SIZE, DF_HIDDEN_SIZE, DF_RMS_NORM_EPS);
            quantize_x_q8p(d_df_h_, DF_BLOCK_SIZE, DF_HIDDEN_SIZE);
            matmul_preq(lw.aconv_proj, d_df_h_, d_df_ac_, DF_BLOCK_SIZE, false);
            k_dflash_grouped_conv<<<DF_BLOCK_SIZE, 256, 0, stream_>>>(
                d_df_h_, d_df_ac_, lw.aconv_base, d_df_c1_, DF_BLOCK_SIZE, 0);
            prof_mark(PS_DF_ACONV);
            quantize_x_q8p(d_df_c1_, DF_BLOCK_SIZE, DF_HIDDEN_SIZE);
            matmul_preq(lw.wq, d_df_c1_, d_df_qraw_, DF_BLOCK_SIZE, false);
            matmul_preq(lw.wk, d_df_c1_, d_df_kraw_, DF_BLOCK_SIZE, false);
            matmul_preq(lw.wv, d_df_c1_, d_df_vraw_, DF_BLOCK_SIZE, false);
            prof_mark(PS_DF_QKV);
            k_qknorm_rope<<<dim3(DF_BLOCK_SIZE, DF_NUM_Q_HEADS), 128, 0, stream_>>>(
                d_df_qraw_, lw.q_norm, d_df_qrot_, d_ctx_len_, 0, DF_BLOCK_SIZE, DF_NUM_Q_HEADS, 1, DF_ROPE_THETA, DF_RMS_NORM_EPS);
            k_qknorm_rope<<<dim3(DF_BLOCK_SIZE, DF_NUM_KV_HEADS), 128, 0, stream_>>>(
                d_df_kraw_, lw.k_norm, d_df_krot_, d_ctx_len_, 0, DF_BLOCK_SIZE, DF_NUM_KV_HEADS, 1, DF_ROPE_THETA, DF_RMS_NORM_EPS);
            prof_mark(PS_DF_ROPE);
            k_attn_dflash<<<dim3(DF_NUM_Q_HEADS, DF_BLOCK_SIZE), 128, 0, stream_>>>(
                d_df_qrot_, d_df_krot_, d_df_vraw_, df_k_cache_layer(l), df_v_cache_layer(l),
                d_df_attn_, d_ctx_len_, 0);
            prof_mark(PS_DF_ATTN);
            matmul(lw.wo, d_df_attn_, d_df_o_, DF_BLOCK_SIZE, false, false);
            k_dflash_grouped_conv<<<DF_BLOCK_SIZE, 256, 0, stream_>>>(
                d_df_o_, d_df_ac_, lw.aconv_base, d_df_c1b_, DF_BLOCK_SIZE, 1);
            k_add_bf16_inplace<<<(DF_BLOCK_SIZE * DF_HIDDEN_SIZE + 255) / 256, 256, 0, stream_>>>(
                d_df_x_, d_df_c1b_, DF_BLOCK_SIZE * DF_HIDDEN_SIZE);
            prof_mark(PS_DF_WO);
            k_rmsnorm<true, false><<<DF_BLOCK_SIZE, 256, 0, stream_>>>(
                d_df_x_, lw.ffn_norm, d_df_h_, DF_BLOCK_SIZE, DF_HIDDEN_SIZE, DF_RMS_NORM_EPS);
            quantize_x_q8p(d_df_h_, DF_BLOCK_SIZE, DF_HIDDEN_SIZE);
            matmul_preq(lw.fconv_proj, d_df_h_, d_df_mc_, DF_BLOCK_SIZE, false);
            k_dflash_grouped_conv<<<DF_BLOCK_SIZE, 256, 0, stream_>>>(
                d_df_h_, d_df_mc_, lw.fconv_base, d_df_c2_, DF_BLOCK_SIZE, 0);
            prof_mark(PS_DF_FCONV);
            quantize_x_q8p(d_df_c2_, DF_BLOCK_SIZE, DF_HIDDEN_SIZE);
            matmul_preq(lw.wgate, d_df_c2_, d_df_gate_, DF_BLOCK_SIZE, false);
            matmul_preq(lw.wup, d_df_c2_, d_df_up_, DF_BLOCK_SIZE, false);
            prof_mark(PS_DF_GU);
            k_silu_mul<<<(DF_BLOCK_SIZE * DF_INTERMEDIATE + 255) / 256, 256, 0, stream_>>>(
                d_df_act_, d_df_gate_, d_df_up_, DF_BLOCK_SIZE * DF_INTERMEDIATE);
            prof_mark(PS_DF_ACT);
            matmul(lw.wdown, d_df_act_, d_df_dn_, DF_BLOCK_SIZE, false, false);
            k_dflash_grouped_conv<<<DF_BLOCK_SIZE, 256, 0, stream_>>>(
                d_df_dn_, d_df_mc_, lw.fconv_base, d_df_c1b_, DF_BLOCK_SIZE, 1);
            k_add_bf16_inplace<<<(DF_BLOCK_SIZE * DF_HIDDEN_SIZE + 255) / 256, 256, 0, stream_>>>(
                d_df_x_, d_df_c1b_, DF_BLOCK_SIZE * DF_HIDDEN_SIZE);
            prof_mark(PS_DF_DOWN);
        }
        k_rmsnorm<true, false><<<DF_BLOCK_SIZE, 256, 0, stream_>>>(
            d_df_x_, dw_.output_norm, d_df_xn_, DF_BLOCK_SIZE, DF_HIDDEN_SIZE, DF_RMS_NORM_EPS);
        prof_mark(PS_DF_FNORM);
        quantize_x_q8p(d_df_xn_, DF_BLOCK_SIZE, DF_HIDDEN_SIZE);
        matmul_preq(mw_.output, d_df_xn_, d_df_logits_, DF_BLOCK_SIZE, true);
        prof_mark(PS_DF_LMH);
        k_topk16_rows<<<DF_PREDICT_SLOTS, 256, 0, stream_>>>(
            d_df_logits_ + VOCAB_SIZE, d_df_vals_, d_df_ids_, DF_PREDICT_SLOTS, VOCAB_SIZE);
        prof_mark(PS_DF_TOPK);
        matmul_preq(dw_.sel_hidden, d_df_xn_, d_df_hproj_, DF_BLOCK_SIZE, false);
        k_dflash_selector_greedy<<<1, 512, 0, stream_>>>(
            d_anchor_, d_df_ids_, d_df_vals_, d_df_hproj_,
            dw_.sel_pred_cb, dw_.sel_succ_cb, d_draft_block_);
        prof_mark(PS_DF_SEL);
    }

    void dflash_commit_body(int n_tok, const __nv_bfloat16* taps_src, bool allow_tc) {
        matmul(dw_.fc, taps_src, d_df_ctx_h_, n_tok, false, allow_tc);
        prof_mark(PS_CM_FC);
        k_rmsnorm<true, false><<<n_tok, 256, 0, stream_>>>(
            d_df_ctx_h_, dw_.enc_output_norm, d_df_ctx_h_, n_tok, DF_HIDDEN_SIZE, DF_RMS_NORM_EPS);
        if (n_tok > 1 && allow_tc == false) quantize_x_q8p(d_df_ctx_h_, n_tok, DF_HIDDEN_SIZE);
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const auto& lw = dw_.layers[l];
            if (n_tok > 1 && allow_tc == false) {
                matmul_preq(lw.wk, d_df_ctx_h_, d_df_kctx_, n_tok, false);
                matmul_preq(lw.wv, d_df_ctx_h_, d_df_vctx_, n_tok, false);
            } else {
                matmul(lw.wk, d_df_ctx_h_, d_df_kctx_, n_tok, false, allow_tc);
                matmul(lw.wv, d_df_ctx_h_, d_df_vctx_, n_tok, false, allow_tc);
            }
            k_qknorm_rope<<<dim3((unsigned)n_tok, DF_NUM_KV_HEADS), 128, 0, stream_>>>(
                d_df_kctx_, lw.k_norm, d_df_kctx_, d_commit_pos_, 0, n_tok, DF_NUM_KV_HEADS, 1, DF_ROPE_THETA, DF_RMS_NORM_EPS);
            k_dflash_store_ctx_ring<<<n_tok, 256, 0, stream_>>>(
                d_df_kctx_, d_df_vctx_, df_k_cache_layer(l), df_v_cache_layer(l), d_commit_pos_, 0, n_tok);
        }
        prof_mark(PS_CM_KV);
    }

    // ======================= prefill / graph launches =======================
    int64_t prefill(const std::vector<int64_t>& ids) {
        const int N = (int)ids.size();
        for (int p = 0; p < N; p += prefill_chunk_) {
            const int B = std::min(prefill_chunk_, N - p);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, ids.data() + p, (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
            int pbase = p;
            CUDA_CHECK(cudaMemcpyAsync(d_pos_base_, &pbase, sizeof(int), cudaMemcpyHostToDevice, stream_));
            const bool last = (p + B == N);
            forward_target_body(B, last ? 1 : 0, true, true);
            if (has_df_) {
                const int keep_start = std::max(p, N - DF_SLIDING_WINDOW);
                if (keep_start < p + B) {
                    const int off = keep_start - p;
                    const int ncommit = p + B - keep_start;
                    int cp = keep_start;
                    CUDA_CHECK(cudaMemcpyAsync(d_commit_pos_, &cp, sizeof(int), cudaMemcpyHostToDevice, stream_));
                    dflash_commit_body(ncommit, d_taps_ + (size_t)off * NUM_TAPS * HIDDEN_SIZE, true);
                }
            }
        }
        int64_t anchor = 0;
        CUDA_CHECK(cudaMemcpyAsync(&anchor, d_out_ids_, sizeof(int64_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_pos_ = N;
        df_ctx_len_ = N;
        return anchor;
    }

    void launch_verify(int T) {
        cudaGraphExec_t g = nullptr;
        if (T >= 1 && T <= 128) g = graph_verify_arr_[T];
        if (g) {
            CUDA_CHECK(cudaGraphLaunch(g, stream_));
        } else {
            forward_target_body(T, T, true, false);
        }
    }

    void launch_commit(int n) {
        if (n <= 0) return;
        cudaGraphExec_t g = nullptr;
        if (n >= 1 && n <= 128) g = graph_commit_arr_[n];
        if (g) {
            CUDA_CHECK(cudaGraphLaunch(g, stream_));
        } else {
            dflash_commit_body(n, d_taps_, false);
        }
    }

    // ======================= graph capture =======================
    cudaGraphExec_t capture(std::function<void()> fn) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        fn();
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        return exec;
    }

    void warmup() {
        // Initialize cuBLAS / kernel code paths before any capture.
        int64_t zero = 0;
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, &zero, sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
        int p0 = 0;
        CUDA_CHECK(cudaMemcpyAsync(d_pos_base_, &p0, sizeof(int), cudaMemcpyHostToDevice, stream_));
        forward_target_body(1, 1, true, true);
        if (max_verify_T_ >= 32) {
            cudaMemsetAsync(d_tok_ids_, 0, 32 * sizeof(int64_t), stream_);
            forward_target_body(32, 32, true, true);
        }
        if (has_df_) {
            CUDA_CHECK(cudaMemcpyAsync(d_anchor_, &zero, sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_ctx_len_, &p0, sizeof(int), cudaMemcpyHostToDevice, stream_));
            draft_body();
            dflash_commit_body(1, d_taps_, true);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    void capture_graphs() {
        if (graphs_captured_) return;
        const int verify_widths[] = {1, 16, 32, 64, 128};
        for (int T : verify_widths) {
            if (T > max_verify_T_ && T != 1) continue;
            cudaGraphExec_t g = capture([&]() {
                // Verify graphs use the same direct quantized MMVQ kernels as
                // nospec/single-token decode: this is the 0-DIFF parity gate.
                // (cuBLAS BF16-TC tiles are used only for prefill outside graphs.)
                forward_target_body(T, T, true, false);
            });
            graph_verify_arr_[T] = g;
            graphs_.push_back(g);
        }
        if (has_df_) {
            graph_draft_ = capture([&]() { draft_body(); });
            graphs_.push_back(graph_draft_);
            for (int n = 1; n <= 16; ++n) {
                cudaGraphExec_t g = capture([&]() { dflash_commit_body(n, d_taps_, false); });
                graph_commit_arr_[n] = g;
                graphs_.push_back(g);
            }
            for (int n : {32, 64, 128}) {
                if (n > max_verify_T_) continue;
                cudaGraphExec_t g = capture([&]() { dflash_commit_body(n, d_taps_, false); });
                graph_commit_arr_[n] = g;
                graphs_.push_back(g);
            }
        }
        graphs_captured_ = true;
        printf("CUDA graphs captured: verify widths 1,16,32,64,128; %scommit widths 1..16,32,64,128\n",
               has_df_ ? "draft block + " : "");
    }

    GgufFile* current_loader_ = nullptr;
};

} // namespace glimmer

// ============================================================================
// CLI
// ============================================================================
static std::vector<int64_t> parse_ids_csv(const std::string& s) {
    std::vector<int64_t> out;
    std::string cur;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == ',') {
            if (!cur.empty()) {
                out.push_back((int64_t)std::strtoll(cur.c_str(), nullptr, 10));
                cur.clear();
            }
        } else if (s[i] >= '0' && s[i] <= '9') {
            cur.push_back(s[i]);
        }
    }
    return out;
}

static std::vector<std::vector<int64_t>> load_ids_file(const std::string& path) {
    std::vector<std::vector<int64_t>> out;
    std::ifstream ifs(path);
    if (!ifs) { fprintf(stderr, "Cannot open ids file %s\n", path.c_str()); return out; }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto ids = parse_ids_csv(line);
        if (!ids.empty()) out.push_back(std::move(ids));
    }
    return out;
}

static std::string ids_to_csv(const std::vector<int64_t>& ids) {
    std::ostringstream os;
    for (size_t i = 0; i < ids.size(); ++i) os << (i ? "," : "") << ids[i];
    return os.str();
}

static void print_result_line(const char* tag, const glimmer::GenResult& r) {
    const double dec_tps = (r.decode_sec > 0) ? (double)r.tokens / r.decode_sec : 0.0;
    const double pf_tps = r.prefill_tps;
    printf("[%s] %d tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs)\n",
           tag, r.tokens, dec_tps, r.avg_accept, pf_tps, r.ttft);
}

int main(int argc, char** argv) {
    std::string model_path, dflash_path, mode = "hybrid-both", ids_str, ids_file, stop_str = "200001,200008";
    std::string dump_logits, format = "auto";
    int max_seq = 32768;
    int max_new = 128;
    int max_verify_T = 128;
    int pl_boost_ctx = 17, pl_boost_avail = 256;
    int profile_reps = 0;
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model_path = next();
        else if (a == "--dflash") dflash_path = next();
        else if (a == "--mode") mode = next();
        else if (a == "--ids") ids_str = next();
        else if (a == "--ids-file") ids_file = next();
        else if (a == "--max-new") max_new = std::stoi(next());
        else if (a == "--max-seq") max_seq = std::stoi(next());
        else if (a == "--stop-ids") stop_str = next();
        else if (a == "--max-verify-t") max_verify_T = std::stoi(next());
        else if (a == "--pl-boost-ctx") pl_boost_ctx = std::stoi(next());
        else if (a == "--pl-boost-avail") pl_boost_avail = std::stoi(next());
        else if (a == "--dump-logits") dump_logits = next();
        else if (a == "--profile") profile_reps = std::stoi(next());
        else if (a == "--format") format = next();
        else if (a == "--quiet") quiet = true;
        else if (a == "--help" || a == "-h") {
            printf("Usage: glimmer_fast_iq --model MUSE.gguf [--dflash DFLASH.gguf] [--mode nospec|dflash2|hybrid|hybrid-both]\n"
                   "       [--ids CSV | --ids-file FILE] [--max-new N] [--max-seq N] [--stop-ids CSV]\n"
                   "       [--max-verify-t 128] [--pl-boost-ctx 17] [--pl-boost-avail 256] [--dump-logits FILE]\n");
            printf("       [--format auto|gguf|exl3] (auto: directory -> exl3 safetensors, file -> gguf)\n");
            return 0;
        } else {
            fprintf(stderr, "Unknown argument %s\n", a.c_str());
            return 1;
        }
    }
    (void)quiet;
    if (model_path.empty()) { fprintf(stderr, "ERROR: --model required\n"); return 1; }
    if (ids_file.empty() && ids_str.empty()) {
        ids_str = "200000"; // BOS fallback for smoke tests
    }
    if (mode != "nospec" && mode != "dflash2" && mode != "hybrid" && mode != "hybrid-both") {
        fprintf(stderr, "ERROR: invalid --mode %s\n", mode.c_str());
        return 1;
    }
    if ((mode == "dflash2" || mode == "hybrid" || mode == "hybrid-both") && dflash_path.empty()) {
        fprintf(stderr, "ERROR: --dflash required for mode %s\n", mode.c_str());
        return 1;
    }

    glimmer::Engine eng;
    eng.set_format_hint(format);
    std::string err;
    if (!eng.init(model_path, dflash_path, max_seq, max_verify_T, pl_boost_ctx, pl_boost_avail, err)) {
        fprintf(stderr, "ERROR: init failed: %s\n", err.c_str());
        return 1;
    }
    auto stop_ids = parse_ids_csv(stop_str);
    if (profile_reps > 0) {
        eng.run_profile(profile_reps);
        return 0;
    }
    std::vector<std::vector<int64_t>> prompts;
    if (!ids_file.empty()) prompts = load_ids_file(ids_file);
    else prompts.push_back(parse_ids_csv(ids_str));

    if (!dump_logits.empty()) {
        if (prompts.size() != 1) { fprintf(stderr, "ERROR: --dump-logits expects exactly one prompt\n"); return 1; }
        if (!eng.dump_logits_file(prompts[0], dump_logits, err)) {
            fprintf(stderr, "ERROR: dump-logits failed: %s\n", err.c_str());
            return 1;
        }
        printf("WROTE_LOGITS %s (%d float32 softcapped logits)\n", dump_logits.c_str(), glimmer::VOCAB_SIZE);
        return 0;
    }

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        printf("=== PROMPT_IDX %zu\n", pi);
        fflush(stdout);
        if (mode == "nospec") {
            auto r = eng.generate(prompts[pi], max_new, stop_ids, "nospec");
            print_result_line("NOSPEC", r);
            printf("ALL_NOSPEC_IDS:%s\n", ids_to_csv(r.ids).c_str());
        } else if (mode == "dflash2") {
            auto r = eng.generate(prompts[pi], max_new, stop_ids, "dflash2");
            print_result_line("DFLASH2", r);
            printf("ALL_DFLASH2_IDS:%s\n", ids_to_csv(r.ids).c_str());
        } else if (mode == "hybrid") {
            auto r = eng.generate(prompts[pi], max_new, stop_ids, "hybrid");
            print_result_line("HYBRID", r);
            printf("ALL_HYBRID_IDS:%s\n", ids_to_csv(r.ids).c_str());
        } else {
            auto rn = eng.generate(prompts[pi], max_new, stop_ids, "nospec");
            auto rd = eng.generate(prompts[pi], max_new, stop_ids, "dflash2");
            auto rh = eng.generate(prompts[pi], max_new, stop_ids, "hybrid");
            print_result_line("NOSPEC", rn);
            print_result_line("DFLASH2", rd);
            print_result_line("HYBRID", rh);
            const size_t n = std::max({rn.ids.size(), rd.ids.size(), rh.ids.size()});
            size_t match = 0;
            for (size_t i = 0; i < n; ++i) {
                const bool ok = (i < rn.ids.size() && i < rd.ids.size() && i < rh.ids.size() &&
                                 rn.ids[i] == rd.ids[i] && rn.ids[i] == rh.ids[i]);
                if (ok) match++;
            }
            printf("[PARITY] %zu/%zu exact match (%s)\n", match, n,
                   (match == n && n > 0) ? "0-DIFF PASS" : "DIFF");
            printf("ALL_NOSPEC_IDS:%s\n", ids_to_csv(rn.ids).c_str());
            printf("ALL_DFLASH2_IDS:%s\n", ids_to_csv(rd.ids).c_str());
            printf("ALL_HYBRID_IDS:%s\n", ids_to_csv(rh.ids).c_str());
        }
        fflush(stdout);
    }
    return 0;
}
