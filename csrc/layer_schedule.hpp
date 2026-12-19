#pragma once
// Muse-Glimmer-1.5-30B layer schedule: 39 sliding-window + RoPE layers and
// 13 full-attention NoPE layers ((layer + 1) % 4 == 0), plus the five target
// tap layers [1, 13, 25, 37, 49] consumed by the DFlash-2 encoder.
#include <vector>
#include <string>
#include "glimmer_format.hpp"

namespace glimmer {

struct LayerSchedule {
    std::vector<int> swa_layers;
    std::vector<int> full_layers;
    std::vector<int> rope_layers;
    std::vector<int> tap_layers;
    std::vector<int> tap_layers_1idx;
    std::vector<int> tap_indices; // -1 for non-tap layers
};

inline LayerSchedule build_layer_schedule() {
    LayerSchedule s;
    s.tap_indices.assign(NUM_LAYERS, -1);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        if (is_full_attn_layer(l)) s.full_layers.push_back(l);
        else s.swa_layers.push_back(l);
        if (layer_has_rope(l)) s.rope_layers.push_back(l);
        const int ti = tap_index_for_layer(l);
        if (ti >= 0) {
            s.tap_layers.push_back(l);
            s.tap_indices[(size_t)l] = ti;
        }
    }
    for (int v : TAP_LAYERS_1IDX) s.tap_layers_1idx.push_back(v);
    return s;
}

inline bool validate_layer_schedule(const LayerSchedule& s) {
    if ((int)s.swa_layers.size() != NUM_SWA_LAYERS) return false;
    if ((int)s.full_layers.size() != NUM_FULL_LAYERS) return false;
    if ((int)s.rope_layers.size() != NUM_SWA_LAYERS) return false;
    if (s.tap_layers.size() != NUM_TAPS) return false;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        const bool full = ((l + 1) % FULL_ATTN_EVERY) == 0;
        if (full) {
            if (!is_full_attn_layer(l) || is_swa_layer(l) || layer_has_rope(l)) return false;
        } else {
            if (!is_swa_layer(l) || !layer_has_rope(l)) return false;
        }
    }
    for (int i = 0; i < NUM_TAPS; ++i) {
        if (s.tap_layers[(size_t)i] != TAP_LAYERS[i]) return false;
        if (s.tap_layers_1idx[(size_t)i] != TAP_LAYERS_1IDX[i]) return false;
        if (is_full_attn_layer(TAP_LAYERS[i])) return false; // taps live on SWA layers
    }
    return true;
}

} // namespace glimmer
