// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_ROUTER_PERM_HPP_INCLUDED
#define DSV41_ROUTER_PERM_HPP_INCLUDED

// Canonical 8,192 B DMA-Aligned `router_perm.safetensors` (38,912 B = 8,192 B header + 30,720 B payload)
// Reader & Writer with Strict 40 x 384 Bijection Validation (0 .bin files on disk).
// Supports both 38,912 B `.safetensors` (verifies LE uint64 hdr_len == 8184 and seeks to 8,192 B)
// and legacy 30,720 B raw binary fallback only if explicitly passed, always enforcing [0..384) bijection.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace dsv41 {

inline constexpr uint32_t kRouterPermLayers   = 40u;
inline constexpr uint32_t kRouterPermExperts  = 384u;
inline constexpr uint64_t kRouterPermPayloadB = uint64_t(kRouterPermLayers) * uint64_t(kRouterPermExperts) * sizeof(uint16_t); // 30,720 B
inline constexpr uint64_t kRouterPermDmaHdrB  = 8192ULL;
inline constexpr uint64_t kRouterPermStBytes  = kRouterPermDmaHdrB + kRouterPermPayloadB; // 38,912 B

inline bool load_router_perm_table(
    const std::string& path,
    std::array<std::array<uint16_t, kRouterPermExperts>, kRouterPermLayers>& out_rank_to_raw,
    std::string* err_msg = nullptr)
{
    if (path.empty() || !std::filesystem::is_regular_file(path)) {
        if (err_msg) *err_msg = "router_perm file not found: " + path;
        return false;
    }
    std::error_code ec;
    const uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec) {
        if (err_msg) *err_msg = "router_perm file_size failed: " + path;
        return false;
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err_msg) *err_msg = "cannot open router_perm: " + path;
        return false;
    }

    uint64_t payload_offset = 0ULL;
    if (file_size == kRouterPermStBytes) {
        uint64_t hdr_len = 0ULL;
        ifs.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
        if (ifs.gcount() != std::streamsize(sizeof(hdr_len)) || hdr_len != (kRouterPermDmaHdrB - 8ULL)) {
            if (err_msg) {
                *err_msg = "router_perm.safetensors invalid DMA header length (" +
                           std::to_string(hdr_len) + " != 8184): " + path;
            }
            return false;
        }
        payload_offset = kRouterPermDmaHdrB;
    } else if (file_size == kRouterPermPayloadB) {
        payload_offset = 0ULL;
    } else if (file_size > kRouterPermPayloadB) {
        // Generic safetensors fallback (arbitrary 8-byte aligned header)
        uint64_t hdr_len = 0ULL;
        ifs.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
        if (ifs.gcount() == std::streamsize(sizeof(hdr_len)) &&
            (8ULL + hdr_len + kRouterPermPayloadB) == file_size) {
            payload_offset = 8ULL + hdr_len;
        } else {
            if (err_msg) {
                *err_msg = "router_perm unexpected file size (" + std::to_string(file_size) + " B): " + path;
            }
            return false;
        }
    } else {
        if (err_msg) {
            *err_msg = "router_perm file too small (" + std::to_string(file_size) + " B): " + path;
        }
        return false;
    }

    ifs.seekg(static_cast<std::streamoff>(payload_offset), std::ios::beg);
    std::array<std::array<uint16_t, kRouterPermExperts>, kRouterPermLayers> tmp{};
    ifs.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(kRouterPermPayloadB));
    if (ifs.gcount() != static_cast<std::streamsize>(kRouterPermPayloadB)) {
        if (err_msg) *err_msg = "router_perm short payload read: " + path;
        return false;
    }

    // Strict 40 x 384 bijection validation (fail-closed against header bytes or duplicate indices)
    for (uint32_t l = 0u; l < kRouterPermLayers; ++l) {
        std::array<uint8_t, kRouterPermExperts> seen{};
        for (uint32_t r = 0u; r < kRouterPermExperts; ++r) {
            const uint16_t raw_e = tmp[l][r];
            if (raw_e >= kRouterPermExperts || seen[raw_e] != 0u) {
                if (err_msg) {
                    *err_msg = "router_perm invalid bijection at layer " + std::to_string(l) +
                               " rank " + std::to_string(r) + " raw=" + std::to_string(raw_e) +
                               " (offset=" + std::to_string(payload_offset) + "): " + path;
                }
                return false;
            }
            seen[raw_e] = 1u;
        }
    }

    out_rank_to_raw = tmp;
    return true;
}

inline bool save_router_perm_safetensors(
    const std::string& path,
    const std::array<std::array<uint16_t, kRouterPermExperts>, kRouterPermLayers>& rank_to_raw,
    uint64_t total_routed_hits = 0ULL)
{
    // Validate bijection before writing
    for (uint32_t l = 0u; l < kRouterPermLayers; ++l) {
        std::array<uint8_t, kRouterPermExperts> seen{};
        for (uint32_t r = 0u; r < kRouterPermExperts; ++r) {
            const uint16_t raw_e = rank_to_raw[l][r];
            if (raw_e >= kRouterPermExperts || seen[raw_e] != 0u) return false;
            seen[raw_e] = 1u;
        }
    }

    std::string hdr =
        "{\"__metadata\":{\"format\":\"pt\",\"alignment_bytes\":\"8192\","
        "\"model\":\"DeepSeek-V4.1-Flash-1214-WHT128-HLUT4\","
        "\"total_routed_hits\":\"" + std::to_string(total_routed_hits) + "\"},"
        "\"router_perm.rank_to_raw\":{\"dtype\":\"U16\",\"shape\":[40,384],\"data_offsets\":[0,30720]}}";
    constexpr size_t kTargetHdrBytes = size_t(kRouterPermDmaHdrB - 8ULL); // 8,184 B
    if (hdr.size() > kTargetHdrBytes) return false;
    hdr.append(kTargetHdrBytes - hdr.size(), ' ');

    const std::string tmp_path = path + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        const uint64_t hdr_len = uint64_t(hdr.size());
        ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        ofs.write(reinterpret_cast<const char*>(rank_to_raw.data()), static_cast<std::streamsize>(kRouterPermPayloadB));
        ofs.flush();
        if (!ofs.good()) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    return !ec;
}

}  // namespace dsv41

#endif  // DSV41_ROUTER_PERM_HPP_INCLUDED
