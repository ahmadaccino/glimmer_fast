#pragma once
// Zero-overhead Suffix Automaton (SAM) lookup + wide verbatim-copy verify window
// policy, ported from qwen4_fast csrc/sam_lookup_iq.hpp and the --mode hybrid
// generation loop (--pl-boost-ctx 17 / --pl-boost-avail 256).
//
// Pure C++17: host unit tests exercise exact longest-suffix matching and the
// wide-window trigger logic; the CUDA engine uses the same policy host-side.
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace glimmer {

struct SamLookup {
    static constexpr uint32_t NONE      = 0xFFFFFFFFu;
    static constexpr uint32_t MIN_MATCH = 3;

    struct State {
        int32_t  len         = 0;
        int32_t  link        = -1;
        uint32_t endpos      = 0;
        uint32_t prev_endpos = 0;
        std::unordered_map<int64_t, int32_t> next;
    };

    std::vector<State>   st;
    std::vector<int64_t> tok;
    int32_t              last = 0;

    SamLookup() { clear(); }

    void clear() {
        st.clear();
        st.push_back(State{0, -1, 0, 0, {}});
        tok.clear();
        last = 0;
    }

    void extend(int64_t c) {
        const uint32_t pos = static_cast<uint32_t>(tok.size()) + 1u;
        tok.push_back(c);
        const int32_t cur = static_cast<int32_t>(st.size());
        st.push_back(State{st[last].len + 1, 0, pos, 0, {}});

        int32_t p = last;
        while (p != -1 && st[p].next.find(c) == st[p].next.end()) {
            st[p].next[c] = cur;
            p = st[p].link;
        }
        if (p == -1) {
            st[cur].link = 0;
        } else {
            const int32_t q = st[p].next[c];
            if (st[p].len + 1 == st[q].len) {
                st[cur].link = q;
            } else {
                const int32_t clone = static_cast<int32_t>(st.size());
                st.push_back(st[q]);
                st[clone].len = st[p].len + 1;
                while (p != -1) {
                    auto it = st[p].next.find(c);
                    if (it == st[p].next.end() || it->second != q) break;
                    it->second = clone;
                    p = st[p].link;
                }
                st[q].link = st[cur].link = clone;
            }
        }
        for (int32_t u = st[cur].link; u > 0 && st[u].endpos < pos; u = st[u].link) {
            st[u].prev_endpos = st[u].endpos;
            st[u].endpos = pos;
        }
        last = cur;
    }

    // Find the longest matching suffix of `hist` that occurred strictly earlier
    // in `hist`. Returns ep such that hist[ep] is the first token after the
    // earlier occurrence (the next-token continuation), or NONE.
    uint32_t find(const std::vector<int64_t>& hist, uint32_t* out_len) const {
        *out_len = 0;
        if (hist.size() < MIN_MATCH + 1 || st.size() <= 1) return NONE;
        const size_t W = std::min<size_t>(hist.size(), 64);
        const size_t start = hist.size() - W;
        int32_t  v = 0;
        uint32_t l = 0;
        for (size_t i = start; i < hist.size(); ++i) {
            const int64_t c = hist[i];
            while (v != 0 && st[v].next.find(c) == st[v].next.end()) {
                v = st[v].link;
                l = static_cast<uint32_t>(st[v].len);
            }
            auto it = st[v].next.find(c);
            if (it != st[v].next.end()) {
                v = it->second;
                l++;
            } else {
                v = 0;
                l = 0;
            }
        }
        const uint32_t hs = static_cast<uint32_t>(hist.size());
        while (v > 0 && l >= MIN_MATCH) {
            const uint32_t ep = (st[v].endpos < hs) ? st[v].endpos : st[v].prev_endpos;
            if (ep > 0 && ep < hs) {
                *out_len = l;
                return ep;
            }
            v = st[v].link;
            l = static_cast<uint32_t>(st[v].len);
        }
        return NONE;
    }
};

// ---------------------------------------------------------------------------
// SAM wide verbatim-copy verify-window policy (matching qwen4_fast hybrid mode)
// ---------------------------------------------------------------------------
struct WideWindowConfig {
    int pl_boost_ctx   = 17;   // --pl-boost-ctx: match length earning a wide window
    int pl_boost_avail = 256;  // --pl-boost-avail: remaining copied span for 64/128
    int max_verify_T   = 128;  // max verify width (graph exec sized to this)
    int base_window    = 8;    // initial AIMD pl_win
    int min_verify_T   = 16;   // Muse-Glimmer DFlash-2 block size; min lookup width
};

struct VerifyPlan {
    bool use_lookup = false;
    bool triggered  = false;
    int  T          = 0;     // verify width (0 if no lookup)
    int  new_pl_win = 8;     // updated adaptive window before T selection
    int  best_ctx   = -1;
    int  ep         = -1;    // SamLookup NONE -> -1
    int  avail      = 0;
};

inline int update_pl_win_lookup(int pl_win, int best_ctx, int avail, const WideWindowConfig& cfg) {
    int w = pl_win;
    if (best_ctx >= cfg.pl_boost_ctx && avail >= cfg.pl_boost_avail) {
        w = std::max(w, std::min(128, cfg.max_verify_T));
    } else if (best_ctx >= cfg.pl_boost_ctx && avail >= cfg.pl_boost_avail / 2) {
        w = std::max(w, std::min(64, cfg.max_verify_T));
    } else if (best_ctx >= 8 && avail >= 32) {
        w = std::max(w, std::min(32, cfg.max_verify_T));
    }
    return w;
}

inline int adapt_pl_win_after_step(int pl_win, int T, int n_acc, bool used_lookup, int max_verify_T) {
    if (!used_lookup) return 8;
    if (n_acc == T) return std::min(max_verify_T, pl_win * 2);
    if (n_acc * 2 < T) return std::max(8, pl_win / 2);
    return pl_win;
}

inline VerifyPlan plan_lookup_verify(
    uint32_t ep_raw, int best_ctx, int hist_size,
    int rem_new, int cur_pos, int max_seq,
    int pl_win, const WideWindowConfig& cfg
) {
    VerifyPlan p;
    p.new_pl_win = pl_win;
    p.best_ctx = best_ctx;
    p.ep = (ep_raw == SamLookup::NONE) ? -1 : (int)ep_raw;
    p.avail = (p.ep >= 0) ? std::max(0, hist_size - p.ep) : 0;
    p.triggered = (p.ep >= 0) && p.avail >= 4 &&
                  (best_ctx >= 4 || (best_ctx >= 3 && p.avail >= 8));
    if (!p.triggered) return p;
    p.use_lookup = true;
    p.new_pl_win = update_pl_win_lookup(pl_win, best_ctx, p.avail, cfg);
    const int cap_win = std::min(p.new_pl_win, cfg.max_verify_T);
    if (cap_win >= 128 && p.avail >= 64 && rem_new >= 64 && cur_pos + 128 < max_seq) p.T = 128;
    else if (cap_win >= 64 && p.avail >= 32 && rem_new >= 32 && cur_pos + 64 < max_seq) p.T = 64;
    else if (cap_win >= 32 && p.avail >= 16 && rem_new >= 16 && cur_pos + 32 < max_seq) p.T = 32;
    else if (cap_win >= cfg.min_verify_T && p.avail >= 8 && rem_new >= cfg.min_verify_T &&
             cur_pos + cfg.min_verify_T < max_seq) {
        p.T = cfg.min_verify_T;
    } else {
        // qwen4_fast fell back to T=8; Muse-Glimmer's chain block is 16 and the
        // brief's verify widths are 1/16/32/64/128, so use 16 when it still fits.
        if (rem_new >= cfg.min_verify_T && cur_pos + cfg.min_verify_T < max_seq) p.T = cfg.min_verify_T;
        else p.T = 1; // fall through to single-token decode step
    }
    return p;
}

// Build the speculative draft block from a lookup: block[0] = anchor (already
// emitted token), block[k] = hist[ep + k - 1], padded with the last available
// copied token when k exceeds `avail` (identical padding rule to qwen4_fast).
inline std::vector<int64_t> build_lookup_block(
    int64_t anchor, int ep, int avail, int T, const std::vector<int64_t>& hist
) {
    std::vector<int64_t> blk((size_t)T);
    if (T <= 0) return blk;
    blk[0] = anchor;
    for (int k = 1; k < T; ++k) {
        const int idx = (k <= avail && avail > 0) ? (ep + k - 1) : (ep + std::max(0, avail - 1));
        int64_t tok = anchor;
        if (idx >= 0 && idx < (int)hist.size()) tok = hist[(size_t)idx];
        blk[(size_t)k] = tok;
    }
    return blk;
}

} // namespace glimmer
