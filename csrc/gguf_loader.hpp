#pragma once
// Pure C++17 GGUF v3 reader + Muse-Glimmer-1.5-30B / DFlash-2 layout validators.
// No CUDA dependency: compiled and exercised by tests/test_glimmer_host.cpp on
// macOS and used by the CUDA engine for loading target and drafter weights.
//
// Verified against:
//   - AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF IQ4_XS (731 tensors)
//   - ggml-org/Muse-Glimmer-1.5-30B-GGUF dflash Q4_0 (81 tensors)
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <sstream>

#include "glimmer_format.hpp"

namespace glimmer {

struct GgufTensor {
    std::string name;
    uint32_t type = 0;
    uint32_t ndim = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint64_t nelem = 0;
    uint64_t nbytes = 0;
    uint64_t rel_offset = 0;
    uint64_t abs_offset = 0;
    bool type_known = false;

    uint64_t ne(int i) const { return (i >= 0 && i < 4) ? dims[i] : 1; }
};

struct MetaValue {
    uint32_t gguf_type = 0;
    bool is_bool = false;
    bool b = false;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::vector<int64_t> ai;
    std::vector<double> af;
    std::vector<std::string> as;
    bool skipped = false;
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile() { close(); }
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    bool open(const std::string& path, std::string& err, bool store_tokenizer_meta = false) {
        close();
        path_ = path;
        fp_ = std::fopen(path.c_str(), "rb");
        if (!fp_) { err = "cannot open " + path; return false; }
        if (fseeko(fp_, 0, SEEK_END) != 0) { err = "seek end failed"; close(); return false; }
        file_size_ = (uint64_t)ftello(fp_);
        fseeko(fp_, 0, SEEK_SET);

        char magic[4];
        if (std::fread(magic, 1, 4, fp_) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
            err = "not a GGUF file (bad magic)"; close(); return false;
        }
        uint32_t version = 0;
        if (!read_u32(version)) { err = "short read: version"; close(); return false; }
        if (version != 3) {
            err = "unsupported GGUF version " + std::to_string(version) + " (expected 3)";
            close(); return false;
        }
        version_ = version;
        uint64_t tensor_count = 0, kv_count = 0;
        if (!read_u64(tensor_count) || !read_u64(kv_count)) {
            err = "short read: counts"; close(); return false;
        }

        meta_.clear();
        for (uint64_t ki = 0; ki < kv_count; ++ki) {
            std::string key;
            if (!read_str(key)) { err = "short read: metadata key"; close(); return false; }
            uint32_t vtype = 0;
            if (!read_u32(vtype)) { err = "short read: metadata type for " + key; close(); return false; }
            const bool skip_key = !store_tokenizer_meta &&
                (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.token_type" ||
                 key == "tokenizer.ggml.merges" || key == "tokenizer.ggml.scores" ||
                 key == "tokenizer.chat_template");
            MetaValue mv;
            if (!read_value(vtype, mv, !skip_key)) {
                err = "failed reading metadata value for " + key; close(); return false;
            }
            if (skip_key) mv.skipped = true;
            meta_[key] = std::move(mv);
        }

        raw_tensors_.clear();
        tensors_.clear();
        tensors_.reserve((size_t)std::min<uint64_t>(tensor_count, 4096));
        raw_tensors_.reserve((size_t)std::min<uint64_t>(tensor_count, 4096));
        by_name_.clear();
        for (uint64_t ti = 0; ti < tensor_count; ++ti) {
            GgufTensor t;
            if (!read_str(t.name)) { err = "short read: tensor name"; close(); return false; }
            if (!read_u32(t.ndim)) { err = "short read: tensor ndim"; close(); return false; }
            if (t.ndim > 4) { err = "tensor " + t.name + " has unsupported ndim " + std::to_string(t.ndim); close(); return false; }
            for (int d = 0; d < 4; ++d) t.dims[d] = 1;
            for (uint32_t d = 0; d < t.ndim; ++d) {
                if (!read_u64(t.dims[d])) { err = "short read: tensor dims"; close(); return false; }
            }
            if (!read_u32(t.type) || !read_u64(t.rel_offset)) {
                err = "short read: tensor type/offset for " + t.name; close(); return false;
            }
            t.nelem = 1;
            for (int d = 0; d < 4; ++d) t.nelem *= t.dims[d];
            const size_t blck = q4iq::ggml_blck_size(t.type);
            const size_t tsize = q4iq::ggml_type_size(t.type);
            if (blck > 0 && tsize > 0 && (t.nelem % blck) == 0) {
                t.nbytes = (t.nelem / blck) * tsize;
                t.type_known = true;
            } else {
                t.nbytes = 0;
                t.type_known = false;
            }
            raw_tensors_.push_back(t);
            if (by_name_.find(t.name) != by_name_.end()) {
                err = "duplicate tensor name " + t.name; close(); return false;
            }
            by_name_[t.name] = raw_tensors_.size() - 1;
        }

        long pos = ftello(fp_);
        if (pos < 0) { err = "ftello failed"; close(); return false; }
        uint64_t header_end = (uint64_t)pos;
        uint64_t alignment = 32;
        int64_t al = 0;
        if (get_i64("general.alignment", al) && al > 0) alignment = (uint64_t)al;
        if (alignment == 0) alignment = 32;
        data_offset_ = (header_end + alignment - 1) / alignment * alignment;

        max_tensor_end_ = 0;
        for (auto& t : raw_tensors_) {
            t.abs_offset = data_offset_ + t.rel_offset;
            if (t.type_known) {
                uint64_t end = t.abs_offset + t.nbytes;
                if (end > max_tensor_end_) max_tensor_end_ = end;
            }
        }
        // Only warn-level: allow header-only synthetic fixtures used by host unit tests.
        // Real reads still fail cleanly if the file is truncated.
        truncated_data_ = (max_tensor_end_ > file_size_);
        return true;
    }

    void close() {
        if (fp_) { std::fclose(fp_); fp_ = nullptr; }
        tensor_ptrs_.clear();
        for (auto& t : raw_tensors_) {
            (void)t;
        }
    }

    bool is_open() const { return fp_ != nullptr; }
    const std::string& path() const { return path_; }
    uint32_t version() const { return version_; }
    uint64_t file_size() const { return file_size_; }
    uint64_t data_offset() const { return data_offset_; }
    bool truncated_data() const { return truncated_data_; }
    const std::vector<GgufTensor>& raw_tensors() const { return raw_tensors_; }

    const GgufTensor* find_tensor(const std::string& name) const {
        auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : &raw_tensors_[it->second];
    }

    // Read full tensor payload (host buffer must be at least nbytes).
    bool read_tensor(const GgufTensor& t, void* dst, std::string& err) const {
        if (!fp_) { err = "file not open"; return false; }
        if (!t.type_known) { err = "unknown/unsupported type for " + t.name; return false; }
        if (t.abs_offset + t.nbytes > file_size_) {
            err = "tensor " + t.name + " extends past EOF (truncated fixture?)"; return false;
        }
        if (fseeko(fp_, (off_t)t.abs_offset, SEEK_SET) != 0) {
            err = "seek failed for " + t.name; return false;
        }
        size_t got = std::fread(dst, 1, (size_t)t.nbytes, fp_);
        if (got != (size_t)t.nbytes) {
            err = "short read for " + t.name; return false;
        }
        return true;
    }

    bool read_tensor_by_name(const std::string& name, void* dst, std::string& err) const {
        const GgufTensor* t = find_tensor(name);
        if (!t) { err = "missing tensor " + name; return false; }
        return read_tensor(*t, dst, err);
    }

    // ---- metadata accessors ----
    bool has_meta(const std::string& key) const { return meta_.find(key) != meta_.end(); }
    const MetaValue* meta(const std::string& key) const {
        auto it = meta_.find(key);
        return it == meta_.end() ? nullptr : &it->second;
    }
    bool get_str(const std::string& key, std::string& out) const {
        const MetaValue* v = meta(key);
        if (!v || v->gguf_type != 8) return false;
        out = v->s; return true;
    }
    bool get_i64(const std::string& key, int64_t& out) const {
        const MetaValue* v = meta(key);
        if (!v) return false;
        if (v->gguf_type == 0 || v->gguf_type == 1 || v->gguf_type == 2 ||
            v->gguf_type == 3 || v->gguf_type == 4 || v->gguf_type == 5 ||
            v->gguf_type == 10 || v->gguf_type == 11) { out = v->i; return true; }
        if (v->gguf_type == 7) { out = v->b ? 1 : 0; return true; }
        return false;
    }
    bool get_f64(const std::string& key, double& out) const {
        const MetaValue* v = meta(key);
        if (!v) return false;
        if (v->gguf_type == 6 || v->gguf_type == 12) { out = v->f; return true; }
        if (v->gguf_type == 4 || v->gguf_type == 5 || v->gguf_type == 0 || v->gguf_type == 1) {
            out = (double)v->i; return true;
        }
        return false;
    }
    bool get_bool(const std::string& key, bool& out) const {
        const MetaValue* v = meta(key);
        if (!v) return false;
        if (v->gguf_type == 7) { out = v->b; return true; }
        if (v->gguf_type == 0 || v->gguf_type == 4) { out = v->i != 0; return true; }
        return false;
    }
    bool get_int_array(const std::string& key, std::vector<int64_t>& out) const {
        const MetaValue* v = meta(key);
        if (!v || v->gguf_type != 9) return false;
        out = v->ai; return true;
    }

    // Dimension helpers: GGUF stores [ne0=K, ne1=N, ...]; trailing 1s are ignored.
    static bool dims_match(const GgufTensor& t, std::initializer_list<uint64_t> want) {
        size_t i = 0;
        for (uint64_t w : want) {
            if (i >= 4) return false;
            if (t.dims[i] != w) return false;
            ++i;
        }
        for (; i < 4; ++i) if (t.dims[i] != 1) return false;
        return true;
    }
    static bool shape2(const GgufTensor& t, uint64_t ne0, uint64_t ne1) {
        if (t.dims[0] != ne0 || t.dims[1] != ne1) return false;
        return t.dims[2] == 1 && t.dims[3] == 1;
    }

private:
    FILE* fp_ = nullptr;
    std::string path_;
    uint32_t version_ = 0;
    uint64_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    uint64_t max_tensor_end_ = 0;
    bool truncated_data_ = false;
    std::vector<GgufTensor> raw_tensors_;
    std::vector<GgufTensor> tensors_;
    std::unordered_map<std::string, size_t> by_name_;
    std::unordered_map<std::string, MetaValue> meta_;
    std::vector<uint64_t> tensor_ptrs_;

    bool read_bytes(void* dst, size_t n) {
        return n == 0 || std::fread(dst, 1, n, fp_) == n;
    }
    bool read_u32(uint32_t& v) { return read_bytes(&v, 4); }
    bool read_u64(uint64_t& v) { return read_bytes(&v, 8); }
    bool read_i64(int64_t& v) { return read_bytes(&v, 8); }
    bool read_i32(int32_t& v) { return read_bytes(&v, 4); }
    bool read_i16(int16_t& v) { return read_bytes(&v, 2); }
    bool read_i8(int8_t& v) { return read_bytes(&v, 1); }
    bool read_f32(float& v) { return read_bytes(&v, 4); }
    bool read_f64(double& v) { return read_bytes(&v, 8); }
    bool read_str(std::string& out) {
        uint64_t n = 0;
        if (!read_u64(n)) return false;
        if (n > (1ULL << 28)) return false;
        out.resize((size_t)n);
        return n == 0 || read_bytes(&out[0], (size_t)n);
    }
    bool skip_bytes(uint64_t n) {
        if (n <= (1ULL << 30)) {
            return fseeko(fp_, (off_t)n, SEEK_CUR) == 0;
        }
        return false;
    }

    bool read_value(uint32_t t, MetaValue& mv, bool store) {
        mv = MetaValue{};
        mv.gguf_type = t;
        switch (t) {
            case 0: { uint8_t v; if (!read_bytes(&v, 1)) return false; mv.i = v; break; }
            case 1: { int8_t v; if (!read_bytes(&v, 1)) return false; mv.i = v; break; }
            case 2: { uint16_t v; if (!read_bytes(&v, 2)) return false; mv.i = v; break; }
            case 3: { int16_t v; if (!read_bytes(&v, 2)) return false; mv.i = v; break; }
            case 4: { uint32_t v; if (!read_bytes(&v, 4)) return false; mv.i = v; break; }
            case 5: { int32_t v; if (!read_bytes(&v, 4)) return false; mv.i = v; break; }
            case 6: { float v; if (!read_bytes(&v, 4)) return false; mv.f = v; break; }
            case 7: { uint8_t v; if (!read_bytes(&v, 1)) return false; mv.b = v != 0; mv.i = mv.b ? 1 : 0; break; }
            case 8: { if (!read_str(mv.s)) return false; break; }
            case 10: { uint64_t v; if (!read_bytes(&v, 8)) return false; mv.i = (int64_t)v; break; }
            case 11: { int64_t v; if (!read_bytes(&v, 8)) return false; mv.i = v; break; }
            case 12: { double v; if (!read_bytes(&v, 8)) return false; mv.f = v; break; }
            case 9: {
                uint32_t et = 0;
                uint64_t n = 0;
                if (!read_u32(et) || !read_u64(n)) return false;
                if (n > (1ULL << 28)) return false;
                for (uint64_t idx = 0; idx < n; ++idx) {
                    switch (et) {
                        case 0: { uint8_t v; if (!read_bytes(&v, 1)) return false; if (store) mv.ai.push_back(v); break; }
                        case 1: { int8_t v; if (!read_bytes(&v, 1)) return false; if (store) mv.ai.push_back(v); break; }
                        case 2: { uint16_t v; if (!read_bytes(&v, 2)) return false; if (store) mv.ai.push_back(v); break; }
                        case 3: { int16_t v; if (!read_bytes(&v, 2)) return false; if (store) mv.ai.push_back(v); break; }
                        case 4: { uint32_t v; if (!read_bytes(&v, 4)) return false; if (store) mv.ai.push_back(v); break; }
                        case 5: { int32_t v; if (!read_bytes(&v, 4)) return false; if (store) mv.ai.push_back(v); break; }
                        case 6: { float v; if (!read_bytes(&v, 4)) return false; if (store) mv.af.push_back(v); break; }
                        case 7: { uint8_t v; if (!read_bytes(&v, 1)) return false; if (store) mv.ai.push_back(v ? 1 : 0); break; }
                        case 8: {
                            std::string s;
                            if (!read_str(s)) return false;
                            if (store) mv.as.push_back(std::move(s));
                            break;
                        }
                        case 10: { uint64_t v; if (!read_bytes(&v, 8)) return false; if (store) mv.ai.push_back((int64_t)v); break; }
                        case 11: { int64_t v; if (!read_bytes(&v, 8)) return false; if (store) mv.ai.push_back(v); break; }
                        case 12: { double v; if (!read_bytes(&v, 8)) return false; if (store) mv.af.push_back(v); break; }
                        default: return false;
                    }
                }
                break;
            }
            default: return false;
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Layout validators
// ---------------------------------------------------------------------------
struct ValidateReport {
    bool ok = false;
    std::vector<std::string> problems;
    std::string summary() const {
        std::ostringstream os;
        if (ok) os << "OK";
        else os << "FAILED (" << problems.size() << " problems)";
        for (size_t i = 0; i < problems.size() && i < 40; ++i) os << "\n  - " << problems[i];
        if (problems.size() > 40) os << "\n  ... (" << (problems.size() - 40) << " more)";
        return os.str();
    }
};

inline bool is_float_type(uint32_t t) {
    return t == q4iq::GGML_TYPE_F32 || t == q4iq::GGML_TYPE_F16 || t == q4iq::GGML_TYPE_BF16;
}
inline bool is_mat_type(uint32_t t) {
    return q4iq::quant_type_supported_for_matvec(t) || t == q4iq::GGML_TYPE_BF16 || t == q4iq::GGML_TYPE_F32;
}
inline bool approx_eq(double a, double b, double rel = 1e-4) {
    return std::fabs(a - b) <= rel * std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
}

inline void require_tensor(const GgufFile& f, const std::string& name,
                           std::vector<uint64_t> dims, bool mat, ValidateReport& r) {
    const GgufTensor* t = f.find_tensor(name);
    if (!t) { r.problems.push_back("missing tensor: " + name); return; }
    if (!t->type_known) { r.problems.push_back("unknown type for " + name); return; }
    bool dm = true;
    for (size_t i = 0; i < 4; ++i) {
        uint64_t want = (i < dims.size()) ? dims[i] : 1;
        if (t->dims[i] != want) dm = false;
    }
    if (!dm) {
        std::ostringstream os;
        os << name << " dims [" << t->dims[0] << "," << t->dims[1] << "," << t->dims[2] << "," << t->dims[3]
           << "] != expected [";
        for (size_t i = 0; i < 4; ++i) os << (i ? "," : "") << ((i < dims.size()) ? dims[i] : 1);
        os << "]";
        r.problems.push_back(os.str());
    }
    if (mat && !is_mat_type(t->type))
        r.problems.push_back(name + " unsupported matrix type " + std::to_string(t->type));
    if (!mat && !is_float_type(t->type))
        r.problems.push_back(name + " expected float vector type, got " + std::to_string(t->type));
}

inline ValidateReport validate_muse_glimmer_target(const GgufFile& f) {
    ValidateReport r;
    std::string arch;
    if (!f.get_str("general.architecture", arch) || arch != "muse-glimmer")
        r.problems.push_back("general.architecture != muse-glimmer (got '" + arch + "')");

    auto chk_i = [&](const char* key, int64_t want) {
        int64_t v = 0;
        if (!f.get_i64(key, v)) { r.problems.push_back(std::string("missing metadata ") + key); return; }
        if (v != want) r.problems.push_back(std::string(key) + "=" + std::to_string(v) + " expected " + std::to_string(want));
    };
    chk_i("muse-glimmer.block_count", NUM_LAYERS);
    chk_i("muse-glimmer.embedding_length", HIDDEN_SIZE);
    chk_i("muse-glimmer.feed_forward_length", INTERMEDIATE);
    chk_i("muse-glimmer.attention.head_count", NUM_Q_HEADS);
    chk_i("muse-glimmer.attention.head_count_kv", NUM_KV_HEADS);
    chk_i("muse-glimmer.attention.key_length", HEAD_DIM);
    chk_i("muse-glimmer.attention.value_length", HEAD_DIM);
    chk_i("muse-glimmer.attention.sliding_window", SLIDING_WINDOW);

    double d = 0.0;
    if (!f.get_f64("muse-glimmer.rope.freq_base", d) || !approx_eq(d, ROPE_THETA))
        r.problems.push_back("muse-glimmer.rope.freq_base != 500000");
    if (!f.get_f64("muse-glimmer.attention.layer_norm_rms_epsilon", d) || !approx_eq(d, RMS_NORM_EPS))
        r.problems.push_back("muse-glimmer.attention.layer_norm_rms_epsilon != 1e-5");
    if (!f.get_f64("muse-glimmer.final_logit_softcapping", d) || !approx_eq(d, LOGIT_SOFTCAP))
        r.problems.push_back("muse-glimmer.final_logit_softcapping != 20");
    if (!f.get_f64("muse-glimmer.logit_scale", d) || !approx_eq(d, LOGIT_SCALE, 1e-5))
        r.problems.push_back("muse-glimmer.logit_scale != 0.1961161345");

    std::vector<int64_t> pat;
    if (!f.get_int_array("muse-glimmer.attention.sliding_window_pattern", pat)) {
        r.problems.push_back("missing muse-glimmer.attention.sliding_window_pattern");
    } else {
        if ((int)pat.size() != NUM_LAYERS) {
            r.problems.push_back("sliding_window_pattern length " + std::to_string(pat.size()) + " != 52");
        } else {
            for (int l = 0; l < NUM_LAYERS; ++l) {
                int want = is_swa_layer(l) ? 1 : 0;
                if ((pat[l] != 0 ? 1 : 0) != want)
                    r.problems.push_back("sliding_window_pattern[" + std::to_string(l) + "] mismatch");
            }
        }
    }

    require_tensor(f, "output.weight", {HIDDEN_SIZE, VOCAB_SIZE}, true, r);
    require_tensor(f, "token_embd.weight", {HIDDEN_SIZE, VOCAB_SIZE}, true, r);
    require_tensor(f, "output_norm.weight", {HIDDEN_SIZE}, false, r);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        require_tensor(f, p + "attn_gate.weight",     {HIDDEN_SIZE, Q_DIM},      true, r);
        require_tensor(f, p + "attn_k.weight",        {HIDDEN_SIZE, KV_DIM},     true, r);
        require_tensor(f, p + "attn_k_norm.weight",   {HEAD_DIM},                false, r);
        require_tensor(f, p + "attn_norm.weight",     {HIDDEN_SIZE},             false, r);
        require_tensor(f, p + "attn_output.weight",   {Q_DIM, HIDDEN_SIZE},      true, r);
        require_tensor(f, p + "attn_q.weight",        {HIDDEN_SIZE, Q_DIM},      true, r);
        require_tensor(f, p + "attn_q_norm.weight",   {HEAD_DIM},                false, r);
        require_tensor(f, p + "attn_v.weight",        {HIDDEN_SIZE, KV_DIM},     true, r);
        require_tensor(f, p + "ffn_down.weight",      {INTERMEDIATE, HIDDEN_SIZE}, true, r);
        require_tensor(f, p + "ffn_gate.weight",      {HIDDEN_SIZE, INTERMEDIATE}, true, r);
        require_tensor(f, p + "ffn_norm.weight",      {HIDDEN_SIZE},             false, r);
        require_tensor(f, p + "ffn_up.weight",        {HIDDEN_SIZE, INTERMEDIATE}, true, r);
        require_tensor(f, p + "post_attention_norm.weight", {HIDDEN_SIZE},       false, r);
        require_tensor(f, p + "post_ffw_norm.weight", {HIDDEN_SIZE},             false, r);
    }
    r.ok = r.problems.empty();
    return r;
}

inline ValidateReport validate_dflash2_drafter(const GgufFile& f) {
    ValidateReport r;
    std::string arch;
    if (!f.get_str("general.architecture", arch) || arch != "dflash")
        r.problems.push_back("general.architecture != dflash (got '" + arch + "')");

    auto chk_i = [&](const char* key, int64_t want) {
        int64_t v = 0;
        if (!f.get_i64(key, v)) { r.problems.push_back(std::string("missing metadata ") + key); return; }
        if (v != want) r.problems.push_back(std::string(key) + "=" + std::to_string(v) + " expected " + std::to_string(want));
    };
    chk_i("dflash.block_count", DF_NUM_LAYERS);
    chk_i("dflash.embedding_length", DF_HIDDEN_SIZE);
    chk_i("dflash.feed_forward_length", DF_INTERMEDIATE);
    chk_i("dflash.attention.head_count", DF_NUM_Q_HEADS);
    chk_i("dflash.attention.head_count_kv", DF_NUM_KV_HEADS);
    chk_i("dflash.attention.key_length", DF_HEAD_DIM);
    chk_i("dflash.attention.value_length", DF_HEAD_DIM);
    chk_i("dflash.block_size", DF_BLOCK_SIZE);
    chk_i("dflash.conv_kernel_size", DF_CONV_KERNEL);
    chk_i("dflash.conv_group_size", DF_CONV_GROUP);
    chk_i("dflash.selector_rank", DF_SEL_RANK);
    chk_i("dflash.selector_top_k", DF_SEL_TOPK);
    chk_i("dflash.attention.sliding_window", DF_SLIDING_WINDOW);

    bool causal = true;
    if (!f.get_bool("dflash.attention.causal", causal)) {
        // Some early drafter conversions omit it; ggml-org drafter has it false.
        r.problems.push_back("missing dflash.attention.causal (expected false)");
    } else if (causal) {
        r.problems.push_back("dflash.attention.causal expected false (non-causal drafter)");
    }

    double d = 0.0;
    if (!f.get_f64("dflash.rope.freq_base", d) || !approx_eq(d, ROPE_THETA))
        r.problems.push_back("dflash.rope.freq_base != 500000");
    if (!f.get_f64("dflash.attention.layer_norm_rms_epsilon", d) || !approx_eq(d, DF_RMS_NORM_EPS))
        r.problems.push_back("dflash.attention.layer_norm_rms_epsilon != 1e-5");

    std::vector<int64_t> tl;
    if (!f.get_int_array("dflash.target_layers", tl)) {
        r.problems.push_back("missing dflash.target_layers");
    } else if (tl.size() != NUM_TAPS ||
               tl[0] != TAP_LAYERS_1IDX[0] || tl[1] != TAP_LAYERS_1IDX[1] ||
               tl[2] != TAP_LAYERS_1IDX[2] || tl[3] != TAP_LAYERS_1IDX[3] ||
               tl[4] != TAP_LAYERS_1IDX[4]) {
        std::ostringstream os; os << "dflash.target_layers mismatch (got [";
        for (size_t i = 0; i < tl.size(); ++i) os << (i ? "," : "") << tl[i];
        os << "] expected [2,14,26,38,50])";
        r.problems.push_back(os.str());
    }

    require_tensor(f, "enc.output_norm.weight", {DF_HIDDEN_SIZE}, false, r);
    require_tensor(f, "output_norm.weight",     {DF_HIDDEN_SIZE}, false, r);
    require_tensor(f, "fc.weight",              {DF_FC_IN_DIM, DF_HIDDEN_SIZE}, true, r);
    require_tensor(f, "selector_hidden.weight", {DF_HIDDEN_SIZE, DF_SEL_RANK}, true, r);
    require_tensor(f, "selector_predecessor.weight", {DF_SEL_RANK, VOCAB_SIZE}, true, r);
    require_tensor(f, "selector_successor.weight",   {DF_SEL_RANK, VOCAB_SIZE}, true, r);
    for (int l = 0; l < DF_NUM_LAYERS; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        require_tensor(f, p + "attn_conv_base",    {DF_HIDDEN_SIZE, DF_CONV_KERNEL, 2}, false, r);
        require_tensor(f, p + "attn_conv_proj.weight", {DF_HIDDEN_SIZE, DF_CONV_COEFF_DIM}, true, r);
        require_tensor(f, p + "attn_k.weight",     {DF_HIDDEN_SIZE, DF_KV_DIM}, true, r);
        require_tensor(f, p + "attn_k_norm.weight", {DF_HEAD_DIM}, false, r);
        require_tensor(f, p + "attn_norm.weight",  {DF_HIDDEN_SIZE}, false, r);
        require_tensor(f, p + "attn_output.weight", {DF_Q_DIM, DF_HIDDEN_SIZE}, true, r);
        require_tensor(f, p + "attn_q.weight",     {DF_HIDDEN_SIZE, DF_Q_DIM}, true, r);
        require_tensor(f, p + "attn_q_norm.weight", {DF_HEAD_DIM}, false, r);
        require_tensor(f, p + "attn_v.weight",     {DF_HIDDEN_SIZE, DF_KV_DIM}, true, r);
        require_tensor(f, p + "ffn_conv_base",     {DF_HIDDEN_SIZE, DF_CONV_KERNEL, 2}, false, r);
        require_tensor(f, p + "ffn_conv_proj.weight", {DF_HIDDEN_SIZE, DF_CONV_COEFF_DIM}, true, r);
        require_tensor(f, p + "ffn_down.weight",   {DF_INTERMEDIATE, DF_HIDDEN_SIZE}, true, r);
        require_tensor(f, p + "ffn_gate.weight",   {DF_HIDDEN_SIZE, DF_INTERMEDIATE}, true, r);
        require_tensor(f, p + "ffn_norm.weight",   {DF_HIDDEN_SIZE}, false, r);
        require_tensor(f, p + "ffn_up.weight",     {DF_HIDDEN_SIZE, DF_INTERMEDIATE}, true, r);
    }
    r.ok = r.problems.empty();
    return r;
}

} // namespace glimmer
