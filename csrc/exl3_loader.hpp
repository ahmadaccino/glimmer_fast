#pragma once
// EXL3 safetensors loader + format helpers (pure C++17, no CUDA dependency).
//
// Format reference: turboderp-org/exllamav3 (MIT), files:
//   exllamav3/modules/quant/exl3.py
//   exllamav3/modules/quant/exl3_lib/quantize.py (tensor_core_perm, pack_trellis*)
//   exllamav3/exllamav3_ext/quant/{bits_k.cuh,codebook.cuh,frac.cu,pack.cu,
//                                   exl3_dq.cuh,hadamard_inner.cuh}
//
// Tensor layout (one linear):
//   <prefix>.trellis  int16 [K/16, Npad/16, 16*Kbits]   packed 16x16 tiles
//   <prefix>.suh      float16 [K]                       input per-channel scale
//   <prefix>.svh      float16 [Npad]                    output per-channel scale
//   <prefix>.mul1     int32 scalar = 0x83DCD12D         codebook marker
//   optional <prefix>.mcg instead of mul1 (not used here)
//
// Trellis bitstream (per tile, 256 weights in tensor_core_perm order):
//   - integer Kbits: 256 values of Kbits each, MSB-first, packed into
//     8*Kbits uint32 words (Kbits*16 uint16).
//   - half-integer KA+0.5 (mul1 only, 2.5 bpw => KA=2, pattern 0xAAAA): the
//     16-bit pattern alternates KA / KA+1 bits (odd positions carry the extra
//     bit), 256 values MSB-first, packed into 4*(2*KA+1) uint32 words
//     (2.5 bpw => 20 uint32 = 40 uint16).
//   Each value is an index into the mul1 procedural codebook:
//     x = idx * 0x83DCD12D; sum = 0x6400 + dp4a(x, 0x01010101);
//     half val = hfma(half(sum & 0xFFFF), half(0x1eee), half(0xc931)).
//   Within a tile, stream position p = 8*lane + j maps to
//     r = ((lane & 3) * 2) + (j & 1) + ((j & 2) ? 8 : 0)
//     c = (lane >> 2) + ((j & 4) ? 8 : 0)
//   (row = input k inside the 16-row tile, col = output n inside 16 cols).
//
// Forward math for a linear W (in=K, out=N):
//   xh[b, k] = ( (x[b, :] * suh) @ H_128 )        per 128-block, H = Sylvester
//   yrot[b, n] = xh[b, :] @ W_inner[: , n]         W_inner = decoded trellis
//   y[b, n] = ( (yrot[b, :] @ H_128) * svh[n] )    per 128 output block
//   (the last output block of lm_head is padded to Npad; only N columns are
//    logically valid but the padded columns participate in the Hadamard).
//
// Muse-Glimmer EXL3 norm conventions (verified against GGUF conversion
// `norm_shift` in llama.cpp and exllamav3's MuseGlimmer architecture):
//   - input_layernorm / post_attention_layernorm / pre_feedforward_layernorm /
//     post_feedforward_layernorm: effective weight = stored BF16 weight + 1.0
//   - final norm: effective weight = stored BF16 weight (no +1)
//   - qk_norm: unweighted RMSNorm; q is scaled by qk_scale_factor (3.87), k by 1.0
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <dirent.h>

#include "glimmer_format.hpp"

namespace glimmer {
namespace exl3 {

// ---------------------------------------------------------------------------
// Minimal JSON parser (enough for safetensors headers and config.json)
// ---------------------------------------------------------------------------
struct JsonValue {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };
    Type type = J_NULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    const JsonValue* get(const std::string& k) const {
        if (type != J_OBJ) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    bool is_num() const { return type == J_NUM; }
    int as_int(int dflt = 0) const { return type == J_NUM ? (int)llround(num) : dflt; }
    double as_double(double dflt = 0.0) const { return type == J_NUM ? num : dflt; }
    bool as_bool(bool dflt = false) const { return type == J_BOOL ? b : dflt; }
    const std::string& as_str() const {
        static const std::string empty;
        return type == J_STR ? str : empty;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s), p_(0) {}
    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err)) return false;
        skip_ws();
        if (p_ != s_.size()) { err = "trailing json data"; return false; }
        return true;
    }
private:
    const std::string& s_;
    size_t p_;
    void skip_ws() { while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) ++p_; }
    bool parse_value(JsonValue& v, std::string& err) {
        skip_ws();
        if (p_ >= s_.size()) { err = "unexpected end of json"; return false; }
        const char c = s_[p_];
        if (c == '{') return parse_obj(v, err);
        if (c == '[') return parse_arr(v, err);
        if (c == '"') { v.type = JsonValue::J_STR; return parse_str(v.str, err); }
        if (c == 't' && s_.compare(p_, 4, "true") == 0) { v.type = JsonValue::J_BOOL; v.b = true; p_ += 4; return true; }
        if (c == 'f' && s_.compare(p_, 5, "false") == 0) { v.type = JsonValue::J_BOOL; v.b = false; p_ += 5; return true; }
        if (c == 'n' && s_.compare(p_, 4, "null") == 0) { v.type = JsonValue::J_NULL; p_ += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_num(v, err);
        err = std::string("bad json char '") + c + "' at " + std::to_string(p_);
        return false;
    }
    bool parse_num(JsonValue& v, std::string& err) {
        const char* start = s_.c_str() + p_;
        char* end = nullptr;
        double d = std::strtod(start, &end);
        if (end == start) { err = "bad json number"; return false; }
        p_ += (size_t)(end - start);
        v.type = JsonValue::J_NUM;
        v.num = d;
        return true;
    }
    bool parse_str(std::string& out, std::string& err) {
        if (s_[p_] != '"') { err = "expected quote"; return false; }
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= s_.size()) { err = "bad escape"; return false; }
                char e = s_[p_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > s_.size()) { err = "bad unicode escape"; return false; }
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s_[p_ + (size_t)i];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                            else { err = "bad unicode escape"; return false; }
                        }
                        p_ += 4;
                        // UTF-8 encode (BMP; surrogate pairs are rare in headers here)
                        if (cp < 0x80) out.push_back((char)cp);
                        else if (cp < 0x800) {
                            out.push_back((char)(0xC0 | (cp >> 6)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back((char)(0xE0 | (cp >> 12)));
                            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated json string";
        return false;
    }
    bool parse_arr(JsonValue& v, std::string& err) {
        v.type = JsonValue::J_ARR;
        v.arr.clear();
        ++p_; // [
        skip_ws();
        if (p_ < s_.size() && s_[p_] == ']') { ++p_; return true; }
        while (true) {
            JsonValue e;
            if (!parse_value(e, err)) return false;
            v.arr.push_back(std::move(e));
            skip_ws();
            if (p_ >= s_.size()) { err = "unterminated json array"; return false; }
            if (s_[p_] == ',') { ++p_; continue; }
            if (s_[p_] == ']') { ++p_; return true; }
            err = "expected ',' or ']' in json array";
            return false;
        }
    }
    bool parse_obj(JsonValue& v, std::string& err) {
        v.type = JsonValue::J_OBJ;
        v.obj.clear();
        ++p_; // {
        skip_ws();
        if (p_ < s_.size() && s_[p_] == '}') { ++p_; return true; }
        while (true) {
            skip_ws();
            std::string key;
            if (p_ >= s_.size() || s_[p_] != '"') { err = "expected object key"; return false; }
            if (!parse_str(key, err)) return false;
            skip_ws();
            if (p_ >= s_.size() || s_[p_] != ':') { err = "expected ':' in json object"; return false; }
            ++p_;
            JsonValue val;
            if (!parse_value(val, err)) return false;
            v.obj[key] = std::move(val);
            skip_ws();
            if (p_ >= s_.size()) { err = "unterminated json object"; return false; }
            if (s_[p_] == ',') { ++p_; continue; }
            if (s_[p_] == '}') { ++p_; return true; }
            err = "expected ',' or '}' in json object";
            return false;
        }
    }
};

inline bool parse_json(const std::string& text, JsonValue& out, std::string& err) {
    JsonParser p(text);
    return p.parse(out, err);
}

inline bool read_file_string(const std::string& path, std::string& out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n < 0) { std::fclose(f); err = "ftell failed for " + path; return false; }
    out.resize((size_t)n);
    if (n > 0 && std::fread(&out[0], 1, (size_t)n, f) != (size_t)n) {
        std::fclose(f); err = "read failed for " + path; return false;
    }
    std::fclose(f);
    return true;
}

// ---------------------------------------------------------------------------
// FP16 host helpers (round-to-nearest-even) + mul1 codebook
// ---------------------------------------------------------------------------
inline float half_to_float_host(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t exp = (uint32_t)(h >> 10) & 31u;
    const uint32_t man = (uint32_t)h & 1023u;
    float v;
    if (exp == 0) {
        v = (man == 0) ? 0.0f : (float)std::ldexp((double)man / 1024.0, -14);
    } else if (exp == 31) {
        v = (man == 0) ? INFINITY : NAN;
    } else {
        v = (float)std::ldexp(1.0 + (double)man / 1024.0, (int)exp - 15);
    }
    return sign ? -v : v;
}

inline uint16_t float_to_half_bits_host(float f) {
    // Round-to-nearest-even using double exact arithmetic.
    if (std::isnan(f)) return 0x7E00u;
    const double d = (double)f;
    uint16_t sign = 0;
    double a = d;
    if (a < 0) { sign = 0x8000u; a = -a; }
    if (a == 0.0) return sign;
    if (a >= 65520.0) return (uint16_t)(sign | 0x7C00u); // overflow -> inf
    int e = 0;
    std::frexp(a, &e); // a = m * 2^e, m in [0.5, 1)
    int he = e - 1 + 15; // biased exponent
    if (he <= 0) {
        // subnormal: value = k * 2^-24
        double scaled = a * 16777216.0; // 2^24
        uint32_t k = (uint32_t)std::floor(scaled + 0.5);
        // correct tie-to-even
        double frac = scaled - std::floor(scaled);
        if (frac == 0.5 && (k & 1u)) k -= 1u;
        if (k >= 1024u) return (uint16_t)(sign | 0x0400u); // rounded to smallest normal
        return (uint16_t)(sign | (uint16_t)k);
    }
    double m = std::ldexp(a, -(e - 1)); // in [1,2)
    double mant = (m - 1.0) * 1024.0;
    uint32_t im = (uint32_t)std::floor(mant);
    double frac = mant - std::floor(mant);
    if (frac > 0.5 || (frac == 0.5 && (im & 1u))) im++;
    if (im >= 1024u) { im = 0; he++; }
    if (he >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint16_t)he << 10) | (uint16_t)im);
}

// mul1 procedural codebook: exact emulation of decode_3inst<2> from
// exllamav3/exllamav3_ext/quant/codebook.cuh.
//   x = idx * 0x83DCD12D; sum = 0x6400 + dp4a(x, 0x01010101);
//   h = __hfma(half(sum & 0xffff), half(0x1eee), half(0xc931))
inline uint16_t mul1_decode_half_bits(uint16_t idx) {
    const uint32_t x = (uint32_t)idx * 0x83DCD12Du;
    uint32_t s = 0x6400u;
    s += (x & 0xFFu);
    s += ((x >> 8) & 0xFFu);
    s += ((x >> 16) & 0xFFu);
    s += ((x >> 24) & 0xFFu);
    const uint16_t hbits = (uint16_t)(s & 0xFFFFu);
    const double a = (double)half_to_float_host(hbits);
    const double inv = (double)half_to_float_host(0x1eeeu);
    const double bias = (double)half_to_float_host(0xc931u);
    // __hfma2 is a single-rounding half FMA; double product+sum is exact for
    // half inputs, so round the exact sum once to half.
    return float_to_half_bits_host((float)(a * inv + bias));
}

inline float mul1_decode_float(uint16_t idx) {
    return half_to_float_host(mul1_decode_half_bits(idx));
}

// ---------------------------------------------------------------------------
// Trellis tile bitstream helpers (host)
// ---------------------------------------------------------------------------
// bit p (0 = first bit, MSB-first) of the most-significant-first stream held in
// little-endian uint32 words
inline uint32_t trellis_bit_host(const uint32_t* words, int p) {
    return (words[p >> 5] >> (31 - (p & 31))) & 1u;
}
inline uint32_t trellis_read_bits_host(const uint32_t* words, int start, int nbits) {
    uint32_t v = 0;
    for (int i = 0; i < nbits; ++i) v = (v << 1) | trellis_bit_host(words, start + i);
    return v;
}

// Number of bits used by stream value `i` for a tile mode.
// mode_bits: 0 => half-integer KA+0.5 with pattern 0xAAAA and KA = floor(K)
//            (2.5 bpw => KA=2); 1 => integer K = 3; 2 => integer K = 6.
inline int trellis_value_bits(int bits_mode, int i) {
    if (bits_mode == 0) return 2 + ((i & 1) ? 1 : 0); // KA=2, 0xAAAA
    if (bits_mode == 1) return 3;
    return 6;
}
inline int trellis_value_offset(int bits_mode, int i) {
    int off = 0;
    for (int j = 0; j < i; ++j) off += trellis_value_bits(bits_mode, j);
    return off;
}
inline int trellis_tile_words_u32(int bits_mode) {
    if (bits_mode == 0) return 20; // 640 bits
    if (bits_mode == 1) return 24; // 768 bits
    return 48;                     // 1536 bits
}

inline int trellis_ring_bits_total(int bits_mode) {
    return trellis_tile_words_u32(bits_mode) * 32;
}
// Exclusive end bit offset of stream position p (sum of widths up to p).
inline int trellis_value_end_offset(int bits_mode, int p) {
    int e = 0;
    for (int j = 0; j <= p; ++j) e += trellis_value_bits(bits_mode, j);
    return e;
}
// EXL3 codebook index for stream position p is the 16-bit window of the
// tile bitstream ENDING at the end of p's own bits, wrapping around the tile
// ring (the quantizer encodes prev-state << K | edge into the 16-bit codebook).
inline uint16_t trellis_window16_host(const uint32_t* words, int bits_mode, int end_bit_exclusive) {
    const int R = trellis_ring_bits_total(bits_mode);
    int start = (end_bit_exclusive - 16) % R;
    if (start < 0) start += R;
    uint32_t v = 0;
    for (int i = 0; i < 16; ++i) {
        const int p = start + i;
        v = (v << 1) | trellis_bit_host(words, p >= R ? p - R : p);
    }
    return (uint16_t)v;
}
// Decode one stream position p (0..255) into a mul1 value (float).
inline float trellis_decode_value_host(const uint32_t* words, int bits_mode, int p) {
    const int end = trellis_value_end_offset(bits_mode, p);
    return mul1_decode_float(trellis_window16_host(words, bits_mode, end));
}

// tensor_core_perm inverse: stream position p -> (row, col) inside the 16x16 tile
inline void trellis_stream_pos_to_rc(int p, int& row, int& col) {
    const int lane = p >> 3;
    const int j = p & 7;
    row = ((lane & 3) * 2) + (j & 1) + ((j & 2) ? 8 : 0);
    col = (lane >> 2) + ((j & 4) ? 8 : 0);
}

// Decode a whole 16x16 tile (packed words as uint32) into row-major weights
// w[16][16] (row = input k inside tile, col = output n inside tile).
inline void trellis_tile_to_weights_host(const uint32_t* words, int bits_mode, float w[16][16]) {
    for (int p = 0; p < 256; ++p) {
        int r = 0, c = 0;
        trellis_stream_pos_to_rc(p, r, c);
        w[r][c] = trellis_decode_value_host(words, bits_mode, p);
    }
}

// Sylvester Hadamard H_128 applied in place (natural order, scale 1).
inline void hadamard128_host(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len << 1) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

// Map trellis words-per-16 to a decode mode: 40 => 0 (2.5 bpw), 48 => 1 (3.0), 96 => 2 (6.0)
inline int bits_mode_from_words16(int words16) {
    if (words16 == 40) return 0;
    if (words16 == 48) return 1;
    if (words16 == 96) return 2;
    return -1;
}

// ---------------------------------------------------------------------------
// Safetensors directory loader
// ---------------------------------------------------------------------------
struct TensorInfo {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
    int shard = -1;
};

class SafetensorsModel {
public:
    SafetensorsModel() = default;
    ~SafetensorsModel() { close(); }
    SafetensorsModel(const SafetensorsModel&) = delete;
    SafetensorsModel& operator=(const SafetensorsModel&) = delete;

    void close() {
        for (auto& s : shards_) if (s.fp) { std::fclose(s.fp); s.fp = nullptr; }
        shards_.clear();
        tensors_.clear();
        config_.type = JsonValue::J_NULL;
        config_ok_ = false;
        dir_.clear();
    }

    bool open_dir(const std::string& dir, std::string& err) {
        close();
        dir_ = dir;
        std::vector<std::string> files;
        DIR* d = opendir(dir.c_str());
        if (!d) { err = "cannot open directory " + dir; return false; }
        while (dirent* e = readdir(d)) {
            std::string n = e->d_name;
            const std::string ext = ".safetensors";
            if (n.size() > ext.size() && n.compare(n.size() - ext.size(), ext.size(), ext) == 0) files.push_back(n);
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        if (files.empty()) { err = "no .safetensors files in " + dir; return false; }

        for (const auto& fn : files) {
            const std::string path = dir + "/" + fn;
            FILE* fp = std::fopen(path.c_str(), "rb");
            if (!fp) { err = "cannot open " + path; close(); return false; }
            uint8_t lbuf[8];
            if (std::fread(lbuf, 1, 8, fp) != 8) { std::fclose(fp); err = "short header " + path; close(); return false; }
            uint64_t hlen = 0;
            for (int i = 0; i < 8; ++i) hlen |= (uint64_t)lbuf[i] << (8 * i);
            if (hlen > 512ULL * 1024 * 1024) { std::fclose(fp); err = "suspicious safetensors header length"; close(); return false; }
            std::string hjson((size_t)hlen, '\0');
            if (std::fread(&hjson[0], 1, (size_t)hlen, fp) != (size_t)hlen) {
                std::fclose(fp); err = "short safetensors header"; close(); return false;
            }
            std::fseek(fp, 0, SEEK_END);
            long fsize = std::ftell(fp);
            JsonValue root;
            std::string jerr;
            if (!parse_json(hjson, root, jerr) || root.type != JsonValue::J_OBJ) {
                std::fclose(fp); err = "bad safetensors header json: " + jerr; close(); return false;
            }
            const int shard_idx = (int)shards_.size();
            Shard sh;
            sh.path = path;
            sh.fp = fp;
            sh.data_start = 8 + hlen;
            sh.file_size = (uint64_t)(fsize < 0 ? 0 : fsize);
            shards_.push_back(sh);
            for (const auto& kv : root.obj) {
                if (kv.first == "__metadata__") continue;
                const JsonValue& tv = kv.second;
                if (tv.type != JsonValue::J_OBJ) continue;
                const JsonValue* dty = tv.get("dtype");
                const JsonValue* shp = tv.get("shape");
                const JsonValue* off = tv.get("data_offsets");
                if (!dty || !shp || !off || shp->type != JsonValue::J_ARR || off->type != JsonValue::J_ARR || off->arr.size() != 2) {
                    std::fclose(fp); err = "malformed tensor entry " + kv.first; close(); return false;
                }
                TensorInfo ti;
                ti.dtype = dty->as_str();
                for (const auto& sv : shp->arr) ti.shape.push_back((uint64_t)sv.as_double());
                ti.begin = (uint64_t)off->arr[0].as_double();
                ti.end = (uint64_t)off->arr[1].as_double();
                ti.shard = shard_idx;
                if (ti.end < ti.begin || sh.data_start + ti.end > sh.file_size) {
                    std::fclose(fp); err = "tensor offset out of range " + kv.first; close(); return false;
                }
                if (tensors_.find(kv.first) != tensors_.end()) {
                    std::fclose(fp); err = "duplicate tensor " + kv.first; close(); return false;
                }
                tensors_[kv.first] = std::move(ti);
            }
        }
        // config.json (optional but validated by validate_model)
        std::string ctext, cerr;
        if (read_file_string(dir + "/config.json", ctext, cerr)) {
            std::string jerr;
            config_ok_ = parse_json(ctext, config_, jerr);
        }
        return true;
    }

    const TensorInfo* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }
    const JsonValue& config() const { return config_; }
    bool config_ok() const { return config_ok_; }
    const std::string& dir() const { return dir_; }

    uint64_t tensor_bytes(const TensorInfo& ti) const { return ti.end - ti.begin; }

    bool read(const std::string& name, void* dst, std::string& err) const {
        const TensorInfo* ti = find(name);
        if (!ti) { err = "missing tensor " + name; return false; }
        return read_info(*ti, dst, name, err);
    }
    bool read_info(const TensorInfo& ti, void* dst, const std::string& name, std::string& err) const {
        if (ti.shard < 0 || ti.shard >= (int)shards_.size() || !shards_[ti.shard].fp) { err = "bad shard for " + name; return false; }
        FILE* fp = shards_[ti.shard].fp;
        if (fseeko(fp, (off_t)(shards_[ti.shard].data_start + ti.begin), SEEK_SET) != 0) {
            err = "seek failed for " + name; return false;
        }
        const size_t n = (size_t)(ti.end - ti.begin);
        if (n > 0 && std::fread(dst, 1, n, fp) != n) { err = "read failed for " + name; return false; }
        return true;
    }
    bool read_range(const std::string& name, uint64_t byte_off, uint64_t len, void* dst, std::string& err) const {
        const TensorInfo* ti = find(name);
        if (!ti) { err = "missing tensor " + name; return false; }
        if (ti->shard < 0 || ti->shard >= (int)shards_.size() || !shards_[ti->shard].fp) {
            err = "bad shard for " + name; return false;
        }
        if (byte_off > ti->end - ti->begin || len > (ti->end - ti->begin) - byte_off) {
            err = "range out of bounds for " + name; return false;
        }
        FILE* fp = shards_[ti->shard].fp;
        if (fseeko(fp, (off_t)(shards_[ti->shard].data_start + ti->begin + byte_off), SEEK_SET) != 0) {
            err = "seek failed for " + name; return false;
        }
        if (len > 0 && std::fread(dst, 1, (size_t)len, fp) != (size_t)len) {
            err = "read failed for " + name; return false;
        }
        return true;
    }

private:
    struct Shard { std::string path; FILE* fp = nullptr; uint64_t data_start = 0; uint64_t file_size = 0; };
    std::string dir_;
    std::vector<Shard> shards_;
    std::map<std::string, TensorInfo> tensors_;
    JsonValue config_;
    bool config_ok_ = false;
};

// ---------------------------------------------------------------------------
// EXL3 tensor description + validation
// ---------------------------------------------------------------------------
struct Exl3TensorSpec {
    int K = 0;          // input dim
    int N = 0;          // logical output dim
    int Npad = 0;       // padded output dim (= svh length, multiple of 128)
    int k_tiles = 0;    // K/16
    int n_tiles = 0;    // Npad/16
    int words16 = 0;    // trellis last dim (uint16)
    int words32 = 0;    // trellis last dim / 2
    double bits = 0.0;  // bits per weight (2.5, 3.0, 6.0)
    int bits_mode = -1; // 0: 2.5 frac, 1: 3 int, 2: 6 int
    std::string prefix;
    std::string suffix; // e.g. ".trellis"
};

inline bool describe_exl3_tensor(const SafetensorsModel& m, const std::string& prefix,
                                 int expected_N, Exl3TensorSpec& out, std::string& err) {
    out = Exl3TensorSpec();
    out.prefix = prefix;
    const TensorInfo* tr = m.find(prefix + ".trellis");
    const TensorInfo* suh = m.find(prefix + ".suh");
    const TensorInfo* svh = m.find(prefix + ".svh");
    const TensorInfo* mul1 = m.find(prefix + ".mul1");
    if (!tr || !suh || !svh || !mul1) {
        err = "missing EXL3 tensors for " + prefix + " (trellis/suh/svh/mul1)";
        return false;
    }
    if (m.find(prefix + ".mcg")) { err = prefix + " uses mcg codebook (unsupported; expected mul1)"; return false; }
    if (tr->dtype != "I16") { err = prefix + ".trellis dtype " + tr->dtype + " != I16"; return false; }
    if (suh->dtype != "F16") { err = prefix + ".suh dtype " + suh->dtype + " != F16"; return false; }
    if (svh->dtype != "F16") { err = prefix + ".svh dtype " + svh->dtype + " != F16"; return false; }
    if (mul1->dtype != "I32" || mul1->shape.size() != 0) { err = prefix + ".mul1 must be scalar I32"; return false; }
    if (tr->shape.size() != 3 || suh->shape.size() != 1 || svh->shape.size() != 1) {
        err = "unexpected EXL3 tensor ranks for " + prefix; return false;
    }
    const int K = (int)suh->shape[0];
    const int Npad = (int)svh->shape[0];
    const int words16 = (int)tr->shape[2];
    if (K <= 0 || K % 128 != 0) { err = prefix + " K not positive multiple of 128"; return false; }
    if (Npad <= 0 || Npad % 128 != 0) { err = prefix + " Npad not positive multiple of 128"; return false; }
    if ((int)tr->shape[0] != K / 16 || (int)tr->shape[1] != Npad / 16) {
        err = "trellis shape mismatch for " + prefix + " (expected [" + std::to_string(K / 16) + "," +
              std::to_string(Npad / 16) + ",w])";
        return false;
    }
    const int bm = bits_mode_from_words16(words16);
    if (bm < 0) { err = prefix + " unsupported EXL3 words16=" + std::to_string(words16) + " (expected 40/48/96)"; return false; }
    const uint64_t expect_tr_bytes = (uint64_t)(K / 16) * (uint64_t)(Npad / 16) * (uint64_t)words16 * 2ULL;
    if (m.tensor_bytes(*tr) != expect_tr_bytes) { err = "trellis byte size mismatch for " + prefix; return false; }
    if (m.tensor_bytes(*suh) != (uint64_t)K * 2ULL) { err = "suh byte size mismatch for " + prefix; return false; }
    if (m.tensor_bytes(*svh) != (uint64_t)Npad * 2ULL) { err = "svh byte size mismatch for " + prefix; return false; }
    if (m.tensor_bytes(*mul1) != 4ULL) { err = "mul1 byte size mismatch for " + prefix; return false; }
    // validate mul1 marker value
    uint32_t marker = 0;
    std::string rerr;
    if (!m.read_info(*mul1, &marker, prefix + ".mul1", rerr)) { err = rerr; return false; }
    if (marker != 0x83DCD12Du) { err = prefix + ".mul1 marker mismatch"; return false; }
    if (expected_N > 0) {
        if (expected_N > Npad || Npad - expected_N >= 128) {
            err = prefix + " Npad " + std::to_string(Npad) + " incompatible with N " + std::to_string(expected_N);
            return false;
        }
        // Only lm_head is padded; all other linears must have N == Npad.
        if (expected_N != Npad && Npad - expected_N != 64) {
            err = prefix + " unexpected padded Npad " + std::to_string(Npad) + " for N " + std::to_string(expected_N);
            return false;
        }
    }
    out.K = K;
    out.N = (expected_N > 0) ? expected_N : Npad;
    out.Npad = Npad;
    out.k_tiles = K / 16;
    out.n_tiles = Npad / 16;
    out.words16 = words16;
    out.words32 = words16 / 2;
    out.bits = (double)words16 / 16.0;
    out.bits_mode = bm;
    return true;
}

// Layer linear suffix list in fixed order (matches LayerWeights field order).
inline const char* const* exl3_layer_linear_names() {
    static const char* const names[8] = {
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
    };
    return names;
}

struct Exl3ArchDims {
    int K[8] = {HIDDEN_SIZE, HIDDEN_SIZE, HIDDEN_SIZE, Q_DIM, HIDDEN_SIZE, HIDDEN_SIZE, HIDDEN_SIZE, INTERMEDIATE};
    int N[8] = {Q_DIM, KV_DIM, KV_DIM, HIDDEN_SIZE, Q_DIM, INTERMEDIATE, INTERMEDIATE, HIDDEN_SIZE};
};

inline std::string exl3_layer_prefix(int layer, const char* suffix = "") {
    return "model.language_model.layers." + std::to_string(layer) + "." + suffix;
}

struct Exl3ModelInfo {
    int num_layers = NUM_LAYERS;
    double layer_bits = 0.0;
    double head_bits = 0.0;
    int total_tensors = 0;
    int lang_tensors = 0;
    uint64_t lang_bytes = 0;
};

// Validate a Muse-Glimmer EXL3 model directory: config values, exact tensor set
// for the 52-layer language model, lm_head, embedding and norms.
inline bool validate_muse_glimmer_exl3(const SafetensorsModel& m, Exl3ModelInfo& info, std::string& err) {
    info = Exl3ModelInfo();
    if (!m.config_ok()) { err = "missing or invalid config.json"; return false; }
    const JsonValue& cfg = m.config();
    const JsonValue* arch = cfg.get("architectures");
    if (!arch || arch->type != JsonValue::J_ARR || arch->arr.empty() ||
        arch->arr[0].as_str() != "MuseGlimmerForConditionalGeneration") {
        err = "architectures[0] != MuseGlimmerForConditionalGeneration"; return false;
    }
    const JsonValue* tc = cfg.get("text_config");
    if (!tc || tc->type != JsonValue::J_OBJ) { err = "missing text_config"; return false; }
    auto expect_int = [&](const char* k, int want) -> bool {
        const JsonValue* v = tc->get(k);
        if (!v || !v->is_num() || v->as_int(-1) != want) {
            err = std::string("text_config.") + k + " mismatch"; return false;
        }
        return true;
    };
    if (!expect_int("hidden_size", HIDDEN_SIZE)) return false;
    if (!expect_int("intermediate_size", INTERMEDIATE)) return false;
    if (!expect_int("num_hidden_layers", NUM_LAYERS)) return false;
    if (!expect_int("num_attention_heads", NUM_Q_HEADS)) return false;
    if (!expect_int("num_key_value_heads", NUM_KV_HEADS)) return false;
    if (!expect_int("head_dim", HEAD_DIM)) return false;
    if (!expect_int("vocab_size", VOCAB_SIZE)) return false;
    if (!expect_int("sliding_window", SLIDING_WINDOW)) return false;
    {
        const JsonValue* v = tc->get("tie_word_embeddings");
        if (!v || v->type != JsonValue::J_BOOL || v->as_bool(true)) { err = "tie_word_embeddings must be false"; return false; }
        const JsonValue* e = tc->get("rms_norm_eps");
        if (!e || !e->is_num() || std::fabs(e->as_double() - 1e-5) > 1e-12) { err = "rms_norm_eps mismatch"; return false; }
        const JsonValue* e2 = tc->get("post_norm_eps");
        if (!e2 || !e2->is_num() || std::fabs(e2->as_double() - 1e-8) > 1e-15) { err = "post_norm_eps mismatch"; return false; }
        const JsonValue* qk = tc->get("qk_scale_factor");
        if (!qk || !qk->is_num() || std::fabs(qk->as_double() - 3.87) > 1e-9) { err = "qk_scale_factor mismatch"; return false; }
        const JsonValue* om = tc->get("output_multiplier");
        if (!om || !om->is_num() || std::fabs(om->as_double() - 0.19611613513818404) > 1e-12) { err = "output_multiplier mismatch"; return false; }
        const JsonValue* sc = tc->get("final_logit_softcapping");
        if (!sc || !sc->is_num() || std::fabs(sc->as_double() - 20.0) > 1e-12) { err = "final_logit_softcapping mismatch"; return false; }
        const JsonValue* lt = tc->get("layer_types");
        if (!lt || lt->type != JsonValue::J_ARR || (int)lt->arr.size() != NUM_LAYERS) { err = "layer_types malformed"; return false; }
        for (int i = 0; i < NUM_LAYERS; ++i) {
            const std::string& s = lt->arr[(size_t)i].as_str();
            if (is_full_attn_layer(i)) { if (s != "full_attention") { err = "layer_types full mismatch at layer " + std::to_string(i); return false; } }
            else { if (s != "sliding_attention") { err = "layer_types sliding mismatch at layer " + std::to_string(i); return false; } }
        }
        // rope theta: rope_parameters.rope_theta and optional layer_rope_theta
        const JsonValue* rp = tc->get("rope_parameters");
        if (rp && rp->type == JsonValue::J_OBJ) {
            const JsonValue* rt = rp->get("rope_theta");
            if (rt && rt->is_num() && std::fabs(rt->as_double() - 500000.0) > 1e-6) { err = "rope_theta mismatch"; return false; }
        }
        const JsonValue* lrt = tc->get("layer_rope_theta");
        if (lrt && lrt->type == JsonValue::J_ARR && (int)lrt->arr.size() == NUM_LAYERS) {
            for (int i = 0; i < NUM_LAYERS; ++i) {
                const double th = lrt->arr[(size_t)i].as_double(-1.0);
                if (is_full_attn_layer(i)) { if (th != 0.0) { err = "layer_rope_theta must be 0 on full-attn layer " + std::to_string(i); return false; } }
                else { if (std::fabs(th - 500000.0) > 1e-6) { err = "layer_rope_theta mismatch at layer " + std::to_string(i); return false; } }
            }
        }
    }

    // Embedding + final norm + lm_head
    const TensorInfo* emb = m.find("model.language_model.embed_tokens.weight");
    if (!emb || emb->dtype != "BF16" || emb->shape.size() != 2 ||
        (int)emb->shape[0] != VOCAB_SIZE || (int)emb->shape[1] != HIDDEN_SIZE) {
        err = "embed_tokens.weight must be BF16 [202048, 6656]"; return false;
    }
    if (m.tensor_bytes(*emb) != (uint64_t)VOCAB_SIZE * HIDDEN_SIZE * 2ULL) { err = "embed_tokens size mismatch"; return false; }
    const TensorInfo* fn = m.find("model.language_model.norm.weight");
    if (!fn || fn->dtype != "BF16" || fn->shape.size() != 1 || (int)fn->shape[0] != HIDDEN_SIZE) {
        err = "model.language_model.norm.weight must be BF16 [6656]"; return false;
    }
    Exl3TensorSpec head;
    if (!describe_exl3_tensor(m, "lm_head", VOCAB_SIZE, head, err)) return false;
    if (head.bits_mode != 2) { err = "lm_head must be 6 bpw (words16=96), got " + std::to_string(head.words16); return false; }
    if (head.K != HIDDEN_SIZE || head.Npad != VOCAB_SIZE + 64) { err = "lm_head dims mismatch"; return false; }

    const Exl3ArchDims dims;
    const char* const* lnames = exl3_layer_linear_names();
    double layer_bits = 0.0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        const std::string lp = exl3_layer_prefix(l);
        for (int mi = 0; mi < 8; ++mi) {
            Exl3TensorSpec sp;
            if (!describe_exl3_tensor(m, lp + lnames[mi], dims.N[mi], sp, err)) return false;
            if (sp.K != dims.K[mi]) {
                err = "K mismatch for " + lp + lnames[mi] + ": got " + std::to_string(sp.K) + " want " + std::to_string(dims.K[mi]);
                return false;
            }
            if (sp.N != dims.N[mi]) { err = "N mismatch for " + lp + lnames[mi]; return false; }
            if (sp.bits_mode != 0 && sp.bits_mode != 1) { err = lp + lnames[mi] + " must be 2.5 or 3.0 bpw"; return false; }
            if (l == 0) layer_bits = sp.bits;
            if (std::fabs(sp.bits - layer_bits) > 1e-9) { err = "mixed layer bitrates unsupported"; return false; }
        }
        static const char* const norm_keys[4] = {
            "input_layernorm.weight", "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight"
        };
        for (const char* nk : norm_keys) {
            const TensorInfo* nt = m.find(lp + nk);
            if (!nt || nt->dtype != "BF16" || nt->shape.size() != 1 || (int)nt->shape[0] != HIDDEN_SIZE) {
                err = "norm " + lp + nk + " must be BF16 [6656]"; return false;
            }
            if (m.tensor_bytes(*nt) != (uint64_t)HIDDEN_SIZE * 2ULL) { err = "norm size mismatch " + lp + nk; return false; }
        }
        // qk_norm must be weightless (no stored tensor)
        if (m.find(lp + "self_attn.qk_norm.weight")) { err = lp + "unexpected qk_norm weight"; return false; }
    }
    if (std::fabs(layer_bits - 2.5) > 1e-9 && std::fabs(layer_bits - 3.0) > 1e-9) {
        err = "layer bitrate must be 2.5 or 3.0 bpw"; return false;
    }
    info.layer_bits = layer_bits;
    info.head_bits = head.bits;
    info.total_tensors = (int)m.tensors().size();
    int lang = 0;
    uint64_t lang_bytes = 0;
    static const std::string lmp = "model.language_model.";
    for (const auto& kv : m.tensors()) {
        if (kv.first.compare(0, lmp.size(), lmp) == 0 || kv.first.compare(0, 8, "lm_head.") == 0) {
            ++lang;
            lang_bytes += m.tensor_bytes(kv.second);
        }
    }
    info.lang_tensors = lang;
    info.lang_bytes = lang_bytes;
    return true;
}

} // namespace exl3
} // namespace glimmer
