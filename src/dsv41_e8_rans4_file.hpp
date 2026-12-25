// SPDX-License-Identifier: Apache-2.0
// src/dsv41_e8_rans4_file.hpp
// Unified path resolver for Wave 12 / Stage H2 Native Zero-HLUT4 E8-RANS4 v2_wave64_fast shards:
//   - Backbone layers 0..39: e8_rans4_layer_XX.safetensors
//   - DSpark MTP blocks 0..2: e8_rans4_dspark_mtp_X.safetensors
#pragma once

#include <cstdio>
#include <filesystem>
#include <string>

namespace dsv41 {

inline std::string resolve_e8_rans4_layer_path(const std::string& dir, int layer_id, bool is_mtp) {
    char fn1[96];
    char fn2[96];
    if (is_mtp) {
        std::snprintf(fn1, sizeof(fn1), "/e8_rans4_dspark_mtp_%d.safetensors", layer_id);
        std::snprintf(fn2, sizeof(fn2), "/experts_e8_rans4/e8_rans4_dspark_mtp_%d.safetensors", layer_id);
    } else {
        std::snprintf(fn1, sizeof(fn1), "/e8_rans4_layer_%02d.safetensors", layer_id);
        std::snprintf(fn2, sizeof(fn2), "/experts_e8_rans4/e8_rans4_layer_%02d.safetensors", layer_id);
    }
    const std::string p1 = dir + fn1;
    if (std::filesystem::exists(p1)) return p1;
    const std::string p2 = dir + fn2;
    if (std::filesystem::exists(p2)) return p2;
    return p1;
}

}  // namespace dsv41
