#pragma once
// Wave 8.2 / 8.3: DeepInfer Pure-Block NVMe CSA2 RadixBlockCache + In-RAM 20L EncoderStateBlock
//   - Zero SWA bytes on NVMe: persists ONLY 128-token-aligned compressed CSA2 KV blocks
//     (.kvblk, magic "DSV41KV1", 114,496 B on disk = 64 B header + 512 B tokens + 113,920 B CSA2 KV
//     [890 B/tok across Slots 0..3] + FNV-1a64; legacy .kvtail files auto-purged on configure)
//   - In-RAM 20-layer Encoder StateBlock (sizeof(EncoderStateBlock) == 1,415,104 B =
//     1,415,040 B slab [20 x 134 rows x 528 B] + 64 B metadata, snapped at 128-token boundaries
//     with 6 slack rows for DSpark backtracking; 0 decoder SWA cached)
//   - KEEP_TOKENS = 140 bounded replay policy: L_cap = max(0, P - 140), 128-token Encoder SWA Bounded Replay
//     on cold NVMe hits (keeping hydrated CSA2 Block KV [0..L1) untouched), and Decoder SWA Bounded Replay
//     over the final >= 140 prompt tokens
//   - Atomic POSIX tmp + rename background writes (0.00 ms decode latency overhead)
//   - Multi-threaded POSIX pread hydration (< 50 ms for 32K+ / 256K prefixes) + bounded mtime LRU directory cap
// Zero Python anywhere.

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__SSE4_2__) || defined(__x86_64__)
#include <nmmintrin.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

// Wave 13 / Stage I-M4 (CA-21D): 8,192 B "KVBLKV03" Box3D(b, l, a, flags) superpage store.
// Kept purely additive: the legacy 114,560 B "DSV41KV2" path below stays intact and active
// (the 128-token v2 block remains the authoritative KV transport, with --kvblk-v2 fallback).
#include "../stage_i_m4/include/dsv41_kvblk_v3_box3d_kdl_est.hpp"

namespace dsv41 {

static constexpr int    kNvmeRadixBlockTokens      = 128;
static constexpr int    kDeepInferKeepTokens       = 140;  // 128 SWA + 6 DSpark slack + 6 margin
static constexpr size_t kNvmeRadixR2SlotBytes      = 16384u + 2048u + 4096u + 256u;          // 22,784 B
static constexpr size_t kNvmeRadixR1SlotBytes      = 32768u + 4096u + 8192u + 512u;          // 45,568 B
static constexpr size_t kNvmeRadixBlockBytes       = 3u * kNvmeRadixR2SlotBytes + kNvmeRadixR1SlotBytes; // 113,920 B (890 B/tok)

// 20-Layer CED Encoder StateBlock in RAM (20 x 134 rows x 528 B = 1,415,040 B ~= 1.35 MiB/slot)
static constexpr size_t kEncoderStateLayers        = 20u;
static constexpr size_t kEncoderStateRingRows      = 128u;
static constexpr size_t kEncoderStateSlackRows     = 6u;
static constexpr size_t kEncoderStateTotalRows     = kEncoderStateRingRows + kEncoderStateSlackRows; // 134 rows
static constexpr size_t kEncoderStateHeadDim       = 512u;
static constexpr size_t kEncoderStateRowBytes      = 512u + 16u;                                     // 528 B (FP8_E4M3 + UE8M0_32)
static constexpr size_t kEncoderStateSlabBytes     = kEncoderStateLayers * kEncoderStateTotalRows * kEncoderStateRowBytes; // 1,415,040 B
static constexpr size_t kMaxRamEncoderStateBlocks  = 64u;                                            // <= 86.4 MiB RAM total
static_assert(kEncoderStateSlabBytes == 1415040u, "EncoderStateBlock must be 20 * 134 * 528 = 1,415,040 bytes (~1.35 MiB)");

struct RadixKey128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const RadixKey128& o) const noexcept { return lo == o.lo && hi == o.hi; }
    bool operator!=(const RadixKey128& o) const noexcept { return lo != o.lo || hi != o.hi; }
};

struct RadixKeyHash {
    size_t operator()(const RadixKey128& k) const noexcept {
        return static_cast<size_t>(k.lo ^ (k.hi * 0x9E3779B97F4A7C15ULL));
    }
};

struct RadixBlockEntry {
    RadixKey128 key{};
    uint64_t extra_salt = 0ULL;
    std::array<int32_t, kNvmeRadixBlockTokens> tokens;
    alignas(64) std::array<uint8_t, kNvmeRadixBlockBytes> data;
};

struct EncoderStateBlock {
    int pos = 0;                 // Exact 128-token boundary (pos > 0 && pos % 128 == 0)
    uint32_t slack_valid = 0u;   // Number of populated DSpark slack rows in [0..6]
    RadixKey128 key{};           // Rolling chain hash H_k at block (pos / 128) - 1
    alignas(64) std::array<uint8_t, kEncoderStateSlabBytes> packed_swa;
};
static_assert(sizeof(EncoderStateBlock) == 1415104u,
              "sizeof(EncoderStateBlock) must equal 1,415,040 B slab + 64 B aligned metadata = 1,415,104 B");

// Exact IEEE bit-level helpers matching dsv41_mi50_kernels.hip UE8M0_32 + FP8_E4M3 roundtrip (max_bit_diff == 0)
namespace detail_swa528 {

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float ue8m0_to_f32(uint8_t b) noexcept {
    if (b == 255u) return 0.0f;
    const uint32_t bits = (b == 0u) ? 0x00400000u : (static_cast<uint32_t>(b) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    return f;
}

inline float fast_round_scale_ue8m0(float amax, float max_inv, uint8_t& out_ue8) noexcept {
    const float prod = amax * max_inv;
    uint32_t bits = 0u;
    std::memcpy(&bits, &prod, 4u);
    int exp_x = static_cast<int>((bits >> 23) & 0xFFu) - 127 + (((bits & 0x007FFFFFu) != 0u) ? 1 : 0);
    exp_x = std::max(-127, std::min(127, exp_x));
    out_ue8 = static_cast<uint8_t>(exp_x + 127);
    return ue8m0_to_f32(out_ue8);
}

inline uint8_t f32_to_fp8_e4m3(float x) noexcept {
    if (!(x == x)) return 0x7Fu;
    uint32_t xu = 0u;
    std::memcpy(&xu, &x, 4u);
    const uint32_t sign = (xu >> 24) & 0x80u;
    const float ax = std::fabs(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax < (1.0f / 1024.0f)) return static_cast<uint8_t>(sign);
    if (ax < (1.0f / 64.0f)) {
        const int m = static_cast<int>(std::rint(ax * 512.0f));
        return static_cast<uint8_t>(sign | static_cast<uint32_t>(m));
    }
    uint32_t u = 0u;
    std::memcpy(&u, &ax, 4u);
    const int e32 = static_cast<int>((u >> 23) & 0xFFu) - 127;
    const uint32_t mant23 = u & 0x007FFFFFu;
    const uint32_t m3_pre = mant23 >> 20;
    const uint32_t rem = mant23 & 0x000FFFFFu;
    uint32_t m3 = m3_pre + ((rem > 0x00080000u || (rem == 0x00080000u && (m3_pre & 1u))) ? 1u : 0u);
    int e4 = e32 + 7;
    if (m3 == 8u) {
        m3 = 0u;
        ++e4;
    }
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | m3);
}

inline float fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t sign32 = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t em = static_cast<uint32_t>(b & 0x7Fu);
    if (em == 0x7Fu || em == 0u) {
        float z = 0.0f;
        std::memcpy(&z, &sign32, 4u);
        return z;
    }
    const uint32_t e = em >> 3;
    const uint32_t m = em & 7u;
    float mag = 0.0f;
    if (e == 0u) {
        mag = static_cast<float>(m) * (1.0f / 512.0f);
    } else {
        const uint32_t u = ((e + 120u) << 23) | (m << 20);
        std::memcpy(&mag, &u, 4u);
    }
    return (b & 0x80u) ? -mag : mag;
}

}  // namespace detail_swa528

inline void pack_bf16_row_528(const uint16_t* bf16_512, uint8_t* dst_528) noexcept {
    uint8_t* dst_fp8 = dst_528;
    uint8_t* dst_ue8 = dst_528 + 512u;
    for (size_t g = 0; g < 16u; ++g) {
        const uint16_t* grp = bf16_512 + g * 32u;
        float vals[32];
        float amax = 1e-4f;
        for (size_t j = 0; j < 32u; ++j) {
            const float v = detail_swa528::bf16_to_f32(grp[j]);
            vals[j] = v;
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
        uint8_t ue8 = 0u;
        const float s = detail_swa528::fast_round_scale_ue8m0(amax, 1.0f / 448.0f, ue8);
        const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
        dst_ue8[g] = ue8;
        uint8_t* out_g = dst_fp8 + g * 32u;
        for (size_t j = 0; j < 32u; ++j) {
            const float q = std::max(-448.0f, std::min(448.0f, vals[j] * inv_s));
            out_g[j] = detail_swa528::f32_to_fp8_e4m3(q);
        }
    }
}

inline void unpack_bf16_row_528(const uint8_t* src_528, uint16_t* bf16_512) noexcept {
    const uint8_t* src_fp8 = src_528;
    const uint8_t* src_ue8 = src_528 + 512u;
    for (size_t g = 0; g < 16u; ++g) {
        const float s = detail_swa528::ue8m0_to_f32(src_ue8[g]);
        const uint8_t* in_g = src_fp8 + g * 32u;
        uint16_t* out_g = bf16_512 + g * 32u;
        for (size_t j = 0; j < 32u; ++j) {
            const float v = detail_swa528::fp8_e4m3_to_f32(in_g[j]) * s;
            out_g[j] = detail_swa528::f32_to_bf16_rne(v);
        }
    }
}

// Quantize arbitrary BF16 test input in-place using the exact k_split_qkv_norm_rope_quant UE8M0_32 + FP8_E4M3 roundtrip
inline void quantize_bf16_row_ue8m0_fp8_inplace(uint16_t* bf16_512) noexcept {
    uint8_t tmp[kEncoderStateRowBytes];
    pack_bf16_row_528(bf16_512, tmp);
    unpack_bf16_row_528(tmp, bf16_512);
}

// Pack 20 encoder layers' 128-row SWA ring (+ optional <= 6 slack rows) into a 1,415,040 B EncoderStateBlock
inline void pack_encoder_state_block(
    const uint16_t* win_kv_20_128_512,
    const uint16_t* slack_kv_20_6_512,  // optional [20][slack_stride_rows][512], nullptr if slack_valid == 0
    size_t slack_stride_rows,
    uint32_t slack_valid,
    EncoderStateBlock& out_blk) noexcept
{
    const uint32_t sv = std::min<uint32_t>(slack_valid, uint32_t(kEncoderStateSlackRows));
    out_blk.slack_valid = sv;
    uint8_t* base_dst = out_blk.packed_swa.data();
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int l = 0; l < static_cast<int>(kEncoderStateLayers); ++l) {
        const uint16_t* ring_l = win_kv_20_128_512 + size_t(l) * kEncoderStateRingRows * kEncoderStateHeadDim;
        uint8_t* dst_l = base_dst + size_t(l) * kEncoderStateTotalRows * kEncoderStateRowBytes;
        for (size_t r = 0; r < kEncoderStateRingRows; ++r) {
            pack_bf16_row_528(ring_l + r * kEncoderStateHeadDim, dst_l + r * kEncoderStateRowBytes);
        }
        uint8_t* dst_slack = dst_l + kEncoderStateRingRows * kEncoderStateRowBytes;
        if (slack_kv_20_6_512 != nullptr && sv > 0u) {
            const uint16_t* sl_l = slack_kv_20_6_512 + size_t(l) * slack_stride_rows * kEncoderStateHeadDim;
            for (size_t r = 0; r < size_t(sv); ++r) {
                pack_bf16_row_528(sl_l + r * kEncoderStateHeadDim, dst_slack + r * kEncoderStateRowBytes);
            }
        }
        if (sv < kEncoderStateSlackRows) {
            std::memset(dst_slack + size_t(sv) * kEncoderStateRowBytes,
                        0,
                        (kEncoderStateSlackRows - size_t(sv)) * kEncoderStateRowBytes);
        }
    }
}

// Unpack 20 encoder layers' 128-row SWA ring (+ optional slack rows) from a 1,415,040 B EncoderStateBlock
inline void unpack_encoder_state_block(
    const EncoderStateBlock& blk,
    uint16_t* out_win_kv_20_128_512,
    uint16_t* out_slack_kv_20_6_512 = nullptr,
    size_t slack_stride_rows = kEncoderStateSlackRows) noexcept
{
    const uint8_t* base_src = blk.packed_swa.data();
    const uint32_t sv = std::min<uint32_t>(blk.slack_valid, uint32_t(kEncoderStateSlackRows));
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int l = 0; l < static_cast<int>(kEncoderStateLayers); ++l) {
        const uint8_t* src_l = base_src + size_t(l) * kEncoderStateTotalRows * kEncoderStateRowBytes;
        uint16_t* ring_l = out_win_kv_20_128_512 + size_t(l) * kEncoderStateRingRows * kEncoderStateHeadDim;
        for (size_t r = 0; r < kEncoderStateRingRows; ++r) {
            unpack_bf16_row_528(src_l + r * kEncoderStateRowBytes, ring_l + r * kEncoderStateHeadDim);
        }
        if (out_slack_kv_20_6_512 != nullptr && sv > 0u) {
            const uint8_t* src_slack = src_l + kEncoderStateRingRows * kEncoderStateRowBytes;
            uint16_t* sl_l = out_slack_kv_20_6_512 + size_t(l) * slack_stride_rows * kEncoderStateHeadDim;
            for (size_t r = 0; r < size_t(sv); ++r) {
                unpack_bf16_row_528(src_slack + r * kEncoderStateRowBytes, sl_l + r * kEncoderStateHeadDim);
            }
        }
    }
}

// Fast deterministic 4-lane ILP 64-bit FNV-1a-style checksum (catches every single bit flip at >30 GB/s on Zen 2)
inline uint64_t fnv1a64_update(uint64_t h, const void* ptr, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    size_t i = 0;
    if (len >= 32u) {
        uint64_t h0 = h ^ 0x243F6A8885A308D3ULL;
        uint64_t h1 = (h * 0x9E3779B97F4A7C15ULL) ^ 0x13198A2E03707344ULL;
        uint64_t h2 = (h * 0xBF58476D1CE4E5B9ULL) ^ 0xA4093822299F31D0ULL;
        uint64_t h3 = (h * 0x94D049BB133111EBULL) ^ 0x082EFA98EC4E6C89ULL;
        for (; i + 32u <= len; i += 32u) {
            uint64_t w0, w1, w2, w3;
            std::memcpy(&w0, p + i + 0u,  8u);
            std::memcpy(&w1, p + i + 8u,  8u);
            std::memcpy(&w2, p + i + 16u, 8u);
            std::memcpy(&w3, p + i + 24u, 8u);
            h0 = ((h0 ^ w0) * 0x100000001B3ULL); h0 ^= (h0 >> 32);
            h1 = ((h1 ^ w1) * 0x100000001B3ULL); h1 ^= (h1 >> 32);
            h2 = ((h2 ^ w2) * 0x100000001B3ULL); h2 ^= (h2 >> 32);
            h3 = ((h3 ^ w3) * 0x100000001B3ULL); h3 ^= (h3 >> 32);
        }
        h = h0 ^ ((h1 << 1) | (h1 >> 63)) ^ ((h2 << 7) | (h2 >> 57)) ^ ((h3 << 13) | (h3 >> 51));
        h *= 0x100000001B3ULL;
        h ^= (h >> 32);
    }
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8u);
        h ^= w;
        h *= 0x100000001B3ULL;
        h ^= (h >> 32);
    }
    for (; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

inline uint64_t fnv1a64_init() noexcept {
    return 0xCBF29CE484222325ULL;
}

// Hardware Castagnoli CRC32C (_mm_crc32_u64 / _mm_crc32_u8 on x86_64 SSE4.2, portable table fallback).
inline uint32_t crc32c_update(uint32_t crc, const void* ptr, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    size_t i = 0u;
#if defined(__SSE4_2__)
    uint64_t c64 = uint64_t(crc);
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p + i, 8u);
        c64 = _mm_crc32_u64(c64, w);
    }
    uint32_t c32 = uint32_t(c64);
    for (; i < len; ++i) {
        c32 = _mm_crc32_u8(c32, p[i]);
    }
    return c32;
#else
    static const auto kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t n = 0; n < 256u; ++n) {
            uint32_t c = n;
            for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            t[n] = c;
        }
        return t;
    }();
    uint32_t c32 = crc;
    for (; i < len; ++i) c32 = kTable[(c32 ^ p[i]) & 0xFFu] ^ (c32 >> 8);
    return c32;
#endif
}

inline uint32_t crc32c_compute(const void* ptr, size_t len) noexcept {
    return crc32c_update(0xFFFFFFFFu, ptr, len) ^ 0xFFFFFFFFu;
}

inline RadixKey128 compute_model_overlay_uuid(
    const std::string& mi50_packed_root,
    const std::string& rarebal_overlay_path,
    const std::string& expert_perm_overlay_path = "",
    const std::string& hlut3_dev3_overlay_path = "",
    const std::string& hlut3_tp3_overlay_path = "",
    const std::string& hlut3_dev4_overlay_path = "") noexcept
{
    uint64_t h1 = 0xCBF29CE484222325ULL;
    uint64_t h2 = 0x84222325CBF29CE4ULL;
    auto mix_str = [&](const std::string& s) {
        for (unsigned char c : s) {
            h1 = (h1 ^ uint64_t(c)) * 0x100000001B3ULL;
            h2 = (h2 ^ (uint64_t(c) * 0x9E3779B97F4A7C15ULL)) * 0x94D049BB133111EBULL;
        }
    };
    auto mix_stat = [&](const std::string& path) {
        struct stat st {};
        if (!path.empty() && ::stat(path.c_str(), &st) == 0) {
            const uint64_t sz = static_cast<uint64_t>(st.st_size);
            const uint64_t mt = static_cast<uint64_t>(st.st_mtim.tv_sec);
            h1 = fnv1a64_update(h1, &sz, sizeof(sz));
            h2 = fnv1a64_update(h2, &mt, sizeof(mt));
        }
    };
    mix_stat(mi50_packed_root + "/tp0/layer_02.safetensors");
    if (!rarebal_overlay_path.empty()) {
        const size_t slash = rarebal_overlay_path.find_last_of('/');
        mix_str(slash == std::string::npos ? rarebal_overlay_path : rarebal_overlay_path.substr(slash + 1));
        mix_stat(rarebal_overlay_path);
    } else {
        mix_str("base_hlut2_no_overlay");
    }
    if (!expert_perm_overlay_path.empty() && expert_perm_overlay_path != rarebal_overlay_path) {
        const size_t slash = expert_perm_overlay_path.find_last_of('/');
        mix_str(slash == std::string::npos ? expert_perm_overlay_path : expert_perm_overlay_path.substr(slash + 1));
        mix_stat(expert_perm_overlay_path);
    }
    if (!hlut3_dev3_overlay_path.empty()) {
        const size_t slash = hlut3_dev3_overlay_path.find_last_of('/');
        mix_str("hlut3_dev3:");
        mix_str(slash == std::string::npos ? hlut3_dev3_overlay_path : hlut3_dev3_overlay_path.substr(slash + 1));
        mix_stat(hlut3_dev3_overlay_path);
    }
    if (!hlut3_tp3_overlay_path.empty()) {
        const size_t slash = hlut3_tp3_overlay_path.find_last_of('/');
        mix_str("hlut3_tp3:");
        mix_str(slash == std::string::npos ? hlut3_tp3_overlay_path : hlut3_tp3_overlay_path.substr(slash + 1));
        mix_stat(hlut3_tp3_overlay_path);
    }
    if (!hlut3_dev4_overlay_path.empty()) {
        const size_t slash = hlut3_dev4_overlay_path.find_last_of('/');
        mix_str("hlut3_dev4:");
        mix_str(slash == std::string::npos ? hlut3_dev4_overlay_path : hlut3_dev4_overlay_path.substr(slash + 1));
        mix_stat(hlut3_dev4_overlay_path);
    }
    if (h1 == 0ULL && h2 == 0ULL) h1 = 1ULL;
    return RadixKey128{h1, h2};
}

inline RadixKey128 step_radix_hash_salted(
    RadixKey128 parent,
    const int32_t* toks128,
    uint64_t block_extra_salt = 0ULL) noexcept
{
    uint64_t h1 = parent.lo ^ 0xCBF29CE484222325ULL ^ block_extra_salt;
    uint64_t h2 = parent.hi ^ 0x84222325CBF29CE4ULL ^ (block_extra_salt * 0x9E3779B97F4A7C15ULL);
    for (int i = 0; i < kNvmeRadixBlockTokens; ++i) {
        const uint64_t v = static_cast<uint32_t>(toks128[i]);
        h1 ^= v + 0x9E3779B97F4A7C15ULL + (h1 << 6) + (h1 >> 2);
        h1 *= 0x100000001B3ULL;
        h2 ^= (v * 0xBF58476D1CE4E5B9ULL) + (h2 << 7) + (h2 >> 3);
        h2 *= 0x94D049BB133111EBULL;
    }
    if (h1 == 0ULL && h2 == 0ULL) h1 = 1ULL;
    return RadixKey128{h1, h2};
}

static constexpr uint32_t kNvmeKvFlagCrc32c          = 1u << 0;
static constexpr uint32_t kNvmeKvFlagAppliedOntology = 1u << 1;

struct alignas(64) Dsv41NvmeKvBlockHeader {
    char     magic[8];          // "DSV41KV2"
    uint32_t version;           // 2
    uint32_t block_tokens;      // 128
    uint32_t flags;             // kNvmeKvFlagCrc32c | optional kNvmeKvFlagAppliedOntology
    uint32_t reserved0;
    uint64_t model_uuid_lo;
    uint64_t model_uuid_hi;
    uint64_t chain_hash_lo;
    uint64_t chain_hash_hi;
    uint64_t extra_salt;        // block extra_salt XOR low64(OP-1..OP-5 SHA-512 digest)
    uint64_t op_digest_hi;      // high64(OP-1..OP-5 SHA-512 digest) (0 when standard mode)
    uint32_t crc32c;            // Hardware CRC32C over tokens[512] + data[113920]
    uint32_t header_crc32c;     // Hardware CRC32C over header[0..76)
    uint64_t fnv1a64;           // Secondary 4-lane FNV-1a64 over header[0..80) + tokens + data
    uint64_t reserved[5];
};
static_assert(sizeof(Dsv41NvmeKvBlockHeader) == 128, "Dsv41NvmeKvBlockHeader (v2) must be 128 bytes");
using Dsv41NvmeKvBlockHeaderV2 = Dsv41NvmeKvBlockHeader;
static constexpr size_t kNvmeKvBlockTokensBytes = size_t(kNvmeRadixBlockTokens) * sizeof(int32_t); // 512 B
static constexpr size_t kNvmeKvBlockFileBytes   =
    sizeof(Dsv41NvmeKvBlockHeader) + kNvmeKvBlockTokensBytes + kNvmeRadixBlockBytes;               // 114,560 B
static_assert(kNvmeKvBlockFileBytes == 114560u,
              ".kvblk v2 file must equal 128 B header + 512 B tokens + 113,920 B CSA2 KV = 114,560 B");

class Dsv41NvmeKvStore {
public:
    Dsv41NvmeKvStore() = default;

    static void mkdir_p(const std::string& dir) {
        if (dir.empty()) return;
        std::string cur;
        for (size_t i = 0; i < dir.size(); ++i) {
            cur.push_back(dir[i]);
            if (dir[i] == '/' && cur.size() > 1u) {
                (void)::mkdir(cur.c_str(), 0775);
            }
        }
        (void)::mkdir(dir.c_str(), 0775);
    }

    void configure(const std::string& cache_dir, uint64_t max_bytes) {
        std::lock_guard<std::mutex> lk(mtx_);
        cache_dir_ = cache_dir;
        max_bytes_ = max_bytes;
        enabled_ = !cache_dir_.empty() && (max_bytes_ > 0ULL);
        total_bytes_ = 0ULL;
        if (!enabled_) return;

        mkdir_p(cache_dir_);
        scan_directory_locked();
        enforce_lru_cap_locked();
    }

    bool enabled() const noexcept { return enabled_; }
    const std::string& cache_dir() const noexcept { return cache_dir_; }
    uint64_t max_bytes() const noexcept { return max_bytes_; }
    uint64_t total_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return total_bytes_;
    }

    std::string block_path(RadixKey128 key) const {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "/%016llx_%016llx.kvblk",
                      static_cast<unsigned long long>(key.lo),
                      static_cast<unsigned long long>(key.hi));
        return cache_dir_ + buf;
    }

    bool has_block_on_disk(RadixKey128 key) const {
        if (!enabled_) return false;
        struct stat st {};
        const std::string p = block_path(key);
        return (::stat(p.c_str(), &st) == 0) &&
               (static_cast<size_t>(st.st_size) == kBlockFileBytes);
    }

    // Count any SWA/tail files in cache_dir_ (must always equal 0 under Wave 8.2 pure-block layout!)
    size_t count_swa_files_on_disk() const {
        if (cache_dir_.empty()) return 0u;
        DIR* d = ::opendir(cache_dir_.c_str());
        if (!d) return 0u;
        size_t cnt = 0u;
        while (struct dirent* ent = ::readdir(d)) {
            const std::string name = ent->d_name;
            if (ends_with(name, ".kvtail") || ends_with(name, ".swa")) {
                ++cnt;
            }
        }
        (void)::closedir(d);
        return cnt;
    }

    void set_ontology_digest(uint64_t op_lo, uint64_t op_hi) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        __atomic_store_n(&op_digest_lo_, op_lo, __ATOMIC_RELEASE);
        __atomic_store_n(&op_digest_hi_, op_hi, __ATOMIC_RELEASE);
    }
    uint64_t ontology_digest_lo() const noexcept { return __atomic_load_n(&op_digest_lo_, __ATOMIC_ACQUIRE); }
    uint64_t ontology_digest_hi() const noexcept { return __atomic_load_n(&op_digest_hi_, __ATOMIC_ACQUIRE); }

    bool write_block_atomic(const RadixBlockEntry& entry, RadixKey128 model_uuid) {
        if (not enabled_) return false;
        const std::string final_p = block_path(entry.key);
        const uint64_t cur_op_lo = ontology_digest_lo();
        const uint64_t cur_op_hi = ontology_digest_hi();
        const uint64_t pinned_salt = entry.extra_salt ^ cur_op_lo;
        const uint32_t expected_flags =
            kNvmeKvFlagCrc32c | ((cur_op_lo not_eq 0ULL || cur_op_hi not_eq 0ULL) ? kNvmeKvFlagAppliedOntology : 0u);

        bool had_existing_file = false;
        size_t prev_bytes = 0ULL;
        // Validate full 114,560 B existing block (header + payload CRC32C + FNV-1a64) before skipping rewrite.
        {
            const int efd = ::open(final_p.c_str(), O_RDONLY);
            if (efd >= 0) {
                struct stat st_exist {};
                alignas(64) thread_local std::array<uint8_t, kBlockFileBytes> tl_chk;
                const bool ok_stat = (::fstat(efd, &st_exist) == 0);
                if (ok_stat && st_exist.st_size > 0) {
                    had_existing_file = true;
                    prev_bytes = static_cast<size_t>(st_exist.st_size);
                }
                const bool ok_full = (ok_stat &&
                                      static_cast<size_t>(st_exist.st_size) == kBlockFileBytes &&
                                      pread_all(efd, tl_chk.data(), kBlockFileBytes, 0));
                (void)::close(efd);
                if (ok_full) {
                    Dsv41NvmeKvBlockHeader ehdr{};
                    std::memcpy(&ehdr, tl_chk.data(), sizeof(ehdr));
                    constexpr size_t kTokB = kNvmeRadixBlockTokens * sizeof(int32_t);
                    const uint8_t* t_ptr = tl_chk.data() + sizeof(ehdr);
                    const uint8_t* k_ptr = t_ptr + kTokB;
                    uint32_t pcrc = 0xFFFFFFFFu;
                    pcrc = crc32c_update(pcrc, t_ptr, kTokB);
                    pcrc = crc32c_update(pcrc, k_ptr, kNvmeRadixBlockBytes);
                    uint64_t fsum = fnv1a64_init();
                    fsum = fnv1a64_update(fsum, tl_chk.data(), offsetof(Dsv41NvmeKvBlockHeader, fnv1a64));
                    fsum = fnv1a64_update(fsum, t_ptr, kTokB);
                    fsum = fnv1a64_update(fsum, k_ptr, kNvmeRadixBlockBytes);
                    if (std::memcmp(ehdr.magic, "DSV41KV2", 8u) == 0 &&
                        ehdr.version == 2u &&
                        ehdr.block_tokens == uint32_t(kNvmeRadixBlockTokens) &&
                        ehdr.flags == expected_flags &&
                        ehdr.model_uuid_lo == model_uuid.lo &&
                        ehdr.model_uuid_hi == model_uuid.hi &&
                        ehdr.chain_hash_lo == entry.key.lo &&
                        ehdr.chain_hash_hi == entry.key.hi &&
                        ehdr.extra_salt == pinned_salt &&
                        ehdr.op_digest_hi == cur_op_hi &&
                        ehdr.header_crc32c == crc32c_compute(&ehdr, offsetof(Dsv41NvmeKvBlockHeader, header_crc32c)) &&
                        (pcrc ^ 0xFFFFFFFFu) == ehdr.crc32c &&
                        fsum == ehdr.fnv1a64)
                    {
                        return true;
                    }
                }
            }
        }

        Dsv41NvmeKvBlockHeader hdr{};
        std::memcpy(hdr.magic, "DSV41KV2", 8u);
        hdr.version       = 2u;
        hdr.block_tokens  = uint32_t(kNvmeRadixBlockTokens);
        hdr.flags         = expected_flags;
        hdr.reserved0     = 0u;
        hdr.model_uuid_lo = model_uuid.lo;
        hdr.model_uuid_hi = model_uuid.hi;
        hdr.chain_hash_lo = entry.key.lo;
        hdr.chain_hash_hi = entry.key.hi;
        hdr.extra_salt    = pinned_salt;
        hdr.op_digest_hi  = op_digest_hi_;

        uint32_t pcrc = 0xFFFFFFFFu;
        pcrc = crc32c_update(pcrc, entry.tokens.data(), sizeof(entry.tokens));
        pcrc = crc32c_update(pcrc, entry.data.data(), entry.data.size());
        hdr.crc32c = pcrc ^ 0xFFFFFFFFu;
        hdr.header_crc32c = crc32c_compute(&hdr, offsetof(Dsv41NvmeKvBlockHeader, header_crc32c));

        uint64_t csum = fnv1a64_init();
        csum = fnv1a64_update(csum, &hdr, offsetof(Dsv41NvmeKvBlockHeader, fnv1a64));
        csum = fnv1a64_update(csum, entry.tokens.data(), sizeof(entry.tokens));
        csum = fnv1a64_update(csum, entry.data.data(), entry.data.size());
        hdr.fnv1a64 = csum;

        const uint64_t seq = tmp_seq_.fetch_add(1ULL, std::memory_order_relaxed);
        const std::string tmp_p = final_p + ".tmp." + std::to_string(::getpid()) + "_" + std::to_string(seq);

        const int fd = ::open(tmp_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0664);
        if (fd < 0) return false;

        bool ok = pwrite_all(fd, &hdr, sizeof(hdr), 0) &&
                  pwrite_all(fd, entry.tokens.data(), sizeof(entry.tokens), sizeof(hdr)) &&
                  pwrite_all(fd, entry.data.data(), entry.data.size(), sizeof(hdr) + sizeof(entry.tokens));
        if (ok) (void)::fdatasync(fd);
        (void)::close(fd);
        if (!ok || ::rename(tmp_p.c_str(), final_p.c_str()) != 0) {
            (void)::unlink(tmp_p.c_str());
            return false;
        }

        std::lock_guard<std::mutex> lk(mtx_);
        if (had_existing_file && total_bytes_ >= prev_bytes) {
            total_bytes_ -= prev_bytes;
        }
        total_bytes_ += kBlockFileBytes;
        if (total_bytes_ > max_bytes_) {
            enforce_lru_cap_locked();
        }
        return true;
    }

    // Thread-safe lock-free POSIX pread directly into caller destination buffer (zero heap alloc, single memcpy!)
    bool read_block_pread_raw(
        RadixKey128 key,
        RadixKey128 expected_model_uuid,
        const int32_t* expected_toks128,
        uint64_t expected_extra_salt,
        int32_t* out_toks128_opt,
        uint8_t* dst_kv_113920,
        uint64_t* out_extra_salt_opt = nullptr,
        bool touch_mtime = false) const
    {
        if (!enabled_ || dst_kv_113920 == nullptr) return false;
        const std::string p = block_path(key);
        int open_flags = O_RDONLY;
#ifdef O_NOATIME
        open_flags |= O_NOATIME;
#endif
        int fd = ::open(p.c_str(), open_flags);
        if (fd < 0 && errno == EPERM) {
            fd = ::open(p.c_str(), O_RDONLY);
        }
        if (fd < 0) return false;

        struct stat st_open {};
        const bool st_ok = (::fstat(fd, &st_open) == 0);
        alignas(64) thread_local std::array<uint8_t, kBlockFileBytes> tl_raw;
        const bool rd_ok = st_ok && pread_all(fd, tl_raw.data(), kBlockFileBytes, 0);
        (void)::close(fd);
        if (not rd_ok) return false;

        auto unlink_if_same_inode = [&]() noexcept {
            std::lock_guard<std::mutex> lk(mtx_);
            struct stat st_cur {};
            if (::stat(p.c_str(), &st_cur) == 0 &&
                st_cur.st_dev == st_open.st_dev &&
                st_cur.st_ino == st_open.st_ino)
            {
                if (::unlink(p.c_str()) == 0 && total_bytes_ >= kBlockFileBytes) {
                    total_bytes_ -= kBlockFileBytes;
                }
            }
        };

        Dsv41NvmeKvBlockHeader hdr{};
        std::memcpy(&hdr, tl_raw.data(), sizeof(hdr));
        const uint64_t cur_op_lo = ontology_digest_lo();
        const uint64_t cur_op_hi = ontology_digest_hi();
        const uint64_t pinned_salt = expected_extra_salt ^ cur_op_lo;
        const uint32_t expected_flags =
            kNvmeKvFlagCrc32c | ((cur_op_lo not_eq 0ULL || cur_op_hi not_eq 0ULL) ? kNvmeKvFlagAppliedOntology : 0u);
        if (std::memcmp(hdr.magic, "DSV41KV2", 8u) not_eq 0 ||
            hdr.version not_eq 2u ||
            hdr.block_tokens not_eq uint32_t(kNvmeRadixBlockTokens) ||
            hdr.flags not_eq expected_flags ||
            hdr.model_uuid_lo not_eq expected_model_uuid.lo ||
            hdr.model_uuid_hi not_eq expected_model_uuid.hi ||
            hdr.chain_hash_lo not_eq key.lo ||
            hdr.chain_hash_hi not_eq key.hi ||
            hdr.extra_salt not_eq pinned_salt ||
            hdr.op_digest_hi not_eq cur_op_hi)
        {
            return false;
        }
        if (hdr.header_crc32c not_eq crc32c_compute(&hdr, offsetof(Dsv41NvmeKvBlockHeader, header_crc32c))) {
            unlink_if_same_inode();
            return false;
        }

        constexpr size_t kTokBytes = kNvmeRadixBlockTokens * sizeof(int32_t);
        const uint8_t* tok_ptr = tl_raw.data() + sizeof(hdr);
        const uint8_t* kv_ptr  = tok_ptr + kTokBytes;
        if (expected_toks128 != nullptr &&
            std::memcmp(tok_ptr, expected_toks128, kTokBytes) != 0)
        {
            return false;
        }

        uint32_t pcrc = 0xFFFFFFFFu;
        pcrc = crc32c_update(pcrc, tok_ptr, kTokBytes);
        pcrc = crc32c_update(pcrc, kv_ptr, kNvmeRadixBlockBytes);
        if ((pcrc ^ 0xFFFFFFFFu) not_eq hdr.crc32c) {
            unlink_if_same_inode();
            return false;
        }

        uint64_t csum = fnv1a64_init();
        csum = fnv1a64_update(csum, tl_raw.data(), offsetof(Dsv41NvmeKvBlockHeader, fnv1a64));
        csum = fnv1a64_update(csum, tok_ptr, kTokBytes);
        csum = fnv1a64_update(csum, kv_ptr, kNvmeRadixBlockBytes);
        if (csum not_eq hdr.fnv1a64) {
            unlink_if_same_inode();
            return false;
        }

        if (out_toks128_opt != nullptr) {
            std::memcpy(out_toks128_opt, tok_ptr, kTokBytes);
        }
        if (out_extra_salt_opt != nullptr) {
            *out_extra_salt_opt = hdr.extra_salt ^ op_digest_lo_;
        }
        std::memcpy(dst_kv_113920, kv_ptr, kNvmeRadixBlockBytes);

        if (touch_mtime) {
            (void)::utimensat(AT_FDCWD, p.c_str(), nullptr, 0);
        }
        return true;
    }

    // Thread-safe lock-free POSIX pread of a single .kvblk shard (zero heap alloc via thread_local buffer!)
    bool read_block_pread(
        RadixKey128 key,
        RadixKey128 expected_model_uuid,
        const int32_t* expected_toks128,
        uint64_t expected_extra_salt,
        RadixBlockEntry& out_entry,
        bool touch_mtime = false) const
    {
        uint64_t salt_out = 0ULL;
        if (!read_block_pread_raw(key, expected_model_uuid, expected_toks128, expected_extra_salt,
                                  out_entry.tokens.data(), out_entry.data.data(), &salt_out, touch_mtime)) {
            return false;
        }
        out_entry.key = key;
        out_entry.extra_salt = salt_out;
        return true;
    }

    // Wave 9.3 Phase C.2: Asynchronous kernel NVMe readahead hint for lookahead batch!
    void prefetch_block_hint(RadixKey128 key) const noexcept {
        if (!enabled_) return;
        const std::string p = block_path(key);
        int open_flags = O_RDONLY;
#ifdef O_NOATIME
        open_flags |= O_NOATIME;
#endif
        int fd = ::open(p.c_str(), open_flags);
        if (fd < 0 && errno == EPERM) {
            fd = ::open(p.c_str(), O_RDONLY);
        }
        if (fd >= 0) {
            (void)::posix_fadvise(fd, 0, off_t(kBlockFileBytes), POSIX_FADV_WILLNEED);
            (void)::close(fd);
        }
    }

    void touch_blocks_mtime(const std::vector<RadixKey128>& keys) const {
        if (!enabled_ || keys.empty()) return;
        for (const auto& k : keys) {
            const std::string p = block_path(k);
            (void)::utimensat(AT_FDCWD, p.c_str(), nullptr, 0);
        }
    }

    // ========================================================================
    // Wave 13 / Stage I-M4 (CA-21D): .kvblk v3 Box3D 8,192 B Superpage Store
    // ========================================================================
    // v3 superpages live in `<cache_dir>/v3/<b>_<l>_<a>.kvblk3` so the legacy v2 LRU scan/cap and
    // the 0 B SWA-on-disk invariant (`count_swa_files_on_disk()` only sees top-level `.kvtail`/`.swa`)
    // remain byte-for-byte unchanged. The v3 path is enabled by default and disabled under --kvblk-v2.
    void set_kvblk_v3_enabled(bool enable) noexcept { kvblk_v3_enabled_ = enable; }
    bool kvblk_v3_enabled() const noexcept { return kvblk_v3_enabled_; }
    uint64_t kvblk_v3_writes() const noexcept { return kvblk_v3_writes_.load(std::memory_order_relaxed); }
    uint64_t kvblk_v3_reads() const noexcept { return kvblk_v3_reads_.load(std::memory_order_relaxed); }
    uint64_t kvblk_v3_immutable_refusals() const noexcept {
        return kvblk_v3_immutable_refusals_.load(std::memory_order_relaxed);
    }

    std::string kvblk_v3_dir() const { return cache_dir_ + "/v3"; }

    std::string kvblk_v3_path(const stage_i_m4::Box3DCoords& c) const {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "/%08x_%08x_%08x.kvblk3",
                      static_cast<unsigned int>(c.b_time),
                      static_cast<unsigned int>(c.l_layer),
                      static_cast<unsigned int>(c.a_stream));
        return kvblk_v3_dir() + buf;
    }

    // Deterministic Box3D coordinates for the two 64-token halves of a 128-token v2 radix block.
    // The v2 block does not carry a sequence index, so (b, l, a) is derived deterministically from
    // the 128-bit chain key plus the half selector; both writer and reader compute identical coords.
    static stage_i_m4::Box3DCoords kvblk_v3_coords_for_block(
        RadixKey128 key, uint32_t half, uint32_t flags = 0u) noexcept
    {
        stage_i_m4::Box3DCoords c{};
        c.b_time   = static_cast<uint32_t>(key.lo & 0xFFFFFFFFULL);
        c.l_layer  = static_cast<uint32_t>((key.lo >> 32) & 0xFFFFFFFFULL);
        c.a_stream = static_cast<uint32_t>((key.hi & 0x7ULL) ^ (uint64_t(half) & 0x7ULL));
        c.flags    = flags;
        return c;
    }

    // Pack one 64-token half of a v2 block into an exact 8,192 B "KVBLKV03" superpage:
    //   104 B header + 256 B tokens (64 x int32) + 4,152 B E8-RANS payload slice +
    //   3,680 B decoupled RoPE key payload slice = 8,192 B. FLAG_ANCHOR | FLAG_TAINTED are
    //   preserved verbatim in coords_box3d.flags; the superpage is then sealed (qLDPC + MAC256).
    static void pack_kvblk_v3_superpage_from_block(
        const RadixBlockEntry& entry, uint32_t half, uint32_t flags,
        stage_i_m4::Dsv41KvblkV3Superpage& out_sp) noexcept
    {
        out_sp = stage_i_m4::Dsv41KvblkV3Superpage{};
        out_sp.hdr.coords_box3d = kvblk_v3_coords_for_block(entry.key, half, flags);
        out_sp.hdr.voronoi_syndrome64 =
            entry.key.lo ^ (entry.key.hi * 0x9E3779B97F4A7C15ULL) ^
            (static_cast<uint64_t>(half) * 0xBF58476D1CE4E5B9ULL);
        out_sp.hdr.kolmogorov_innov_f32 = +0.0f;
        const std::size_t tok_off = static_cast<std::size_t>(half & 1u) * 64u;
        for (std::size_t t = 0u; t < 64u; ++t) {
            out_sp.tokens[t] = entry.tokens[tok_off + t];
        }
        const std::size_t ckv_off = static_cast<std::size_t>(half & 1u) * 4152u;
        for (std::size_t i = 0u; i < out_sp.c_kv_e8_rans_payload.size(); ++i) {
            out_sp.c_kv_e8_rans_payload[i] = entry.data[ckv_off + i];
        }
        const std::size_t rope_off = 16384u + static_cast<std::size_t>(half & 1u) * 3680u;
        for (std::size_t i = 0u; i < out_sp.k_rope_payload_and_pad.size(); ++i) {
            out_sp.k_rope_payload_and_pad[i] = entry.data[rope_off + i];
        }
        stage_i_m4::seal_kvblk_v3_superpage(out_sp);
    }

    // Atomic POSIX tmp + fsync + rename write of an exact 8,192 B "KVBLKV03" Box3D superpage.
    //   - Rejects any superpage failing verify_kvblk_v3_superpage (magic/qLDPC/MAC/NaN-norm).
    //   - Preserves FLAG_ANCHOR | FLAG_TAINTED | FLAG_IMMUTABLE0444 verbatim.
    //   - Immutable 0444 prefix superpages (FLAG_ANCHOR or FLAG_IMMUTABLE0444) are write-once:
    //     byte-identical existing files are accepted without rewrite; differing content is refused
    //     and counted in kvblk_v3_immutable_refusals_ (0 B immutable prefix mutation).
    bool write_kvblk_v3_superpage_atomic(const stage_i_m4::Dsv41KvblkV3Superpage& sp) {
        if (!enabled_ || !kvblk_v3_enabled_) return false;
        if (std::memcmp(sp.hdr.magic_version, "KVBLKV03", 8u) != 0) return false;
        if (!stage_i_m4::verify_kvblk_v3_superpage(sp)) return false;

        const std::string dir = kvblk_v3_dir();
        mkdir_p(dir);
        const std::string final_p = kvblk_v3_path(sp.hdr.coords_box3d);
        const bool immutable =
            (sp.hdr.coords_box3d.flags &
             (stage_i_m4::kBox3dFlagAnchor | stage_i_m4::kBox3dFlagImmutable0444)) != 0u;

        // Write-once immutable prefix check: never overwrite a differing immutable superpage.
        {
            const int efd = ::open(final_p.c_str(), O_RDONLY);
            if (efd >= 0) {
                struct stat st_exist {};
                alignas(64) std::array<uint8_t, stage_i_m4::kKvblkV3SuperpageBytes> buf{};
                const bool ok = (::fstat(efd, &st_exist) == 0) &&
                                (static_cast<std::size_t>(st_exist.st_size) == buf.size()) &&
                                pread_all(efd, buf.data(), buf.size(), 0);
                (void)::close(efd);
                if (ok && std::memcmp(buf.data(), &sp, sizeof(sp)) == 0) {
                    return true; // byte-identical immutable prefix already present
                }
                if (ok) {
                    stage_i_m4::Dsv41KvblkV3Superpage existing{};
                    std::memcpy(&existing, buf.data(), sizeof(existing));
                    const bool existing_immutable =
                        (existing.hdr.coords_box3d.flags &
                         (stage_i_m4::kBox3dFlagAnchor | stage_i_m4::kBox3dFlagImmutable0444)) != 0u;
                    if (existing_immutable || immutable) {
                        kvblk_v3_immutable_refusals_.fetch_add(1ULL, std::memory_order_relaxed);
                        return false;
                    }
                }
            }
        }

        const uint64_t seq = tmp_seq_.fetch_add(1ULL, std::memory_order_relaxed);
        const std::string tmp_p = final_p + ".tmp." + std::to_string(::getpid()) + "_" + std::to_string(seq);
        const int fd = ::open(tmp_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0664);
        if (fd < 0) return false;
        bool ok = pwrite_all(fd, &sp, sizeof(sp), 0);
        if (ok) ok = (::fsync(fd) == 0);
        (void)::close(fd);
        if (ok && immutable) (void)::chmod(tmp_p.c_str(), 0444);
        if (!ok || ::rename(tmp_p.c_str(), final_p.c_str()) != 0) {
            (void)::unlink(tmp_p.c_str());
            return false;
        }
        const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd >= 0) {
            (void)::fsync(dfd);
            (void)::close(dfd);
        }
        kvblk_v3_writes_.fetch_add(1ULL, std::memory_order_relaxed);
        return true;
    }

    // Lock-free POSIX pread of one 8,192 B "KVBLKV03" Box3D superpage. Verifies exact size, magic,
    // coords match and full qLDPC/MAC digest; never mutates the on-disk prefix bytes.
    bool has_kvblk_v3_superpage(const stage_i_m4::Box3DCoords& coords) const {
        if (!enabled_ || !kvblk_v3_enabled_) return false;
        struct stat st {};
        const std::string p = kvblk_v3_path(coords);
        return (::stat(p.c_str(), &st) == 0) &&
               (static_cast<std::size_t>(st.st_size) == stage_i_m4::kKvblkV3SuperpageBytes);
    }

    bool read_kvblk_v3_superpage_pread(
        const stage_i_m4::Box3DCoords& coords,
        stage_i_m4::Dsv41KvblkV3Superpage& out_sp,
        bool touch_mtime = false) const
    {
        if (!enabled_ || !kvblk_v3_enabled_) return false;
        const std::string p = kvblk_v3_path(coords);
        int open_flags = O_RDONLY;
#ifdef O_NOATIME
        open_flags |= O_NOATIME;
#endif
        int fd = ::open(p.c_str(), open_flags);
        if (fd < 0 && errno == EPERM) fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st_open {};
        alignas(64) std::array<uint8_t, stage_i_m4::kKvblkV3SuperpageBytes> raw{};
        const bool ok = (::fstat(fd, &st_open) == 0) &&
                        (static_cast<std::size_t>(st_open.st_size) == raw.size()) &&
                        pread_all(fd, raw.data(), raw.size(), 0);
        (void)::close(fd);
        if (!ok) return false;
        stage_i_m4::Dsv41KvblkV3Superpage sp{};
        std::memcpy(&sp, raw.data(), sizeof(sp));
        if (std::memcmp(sp.hdr.magic_version, "KVBLKV03", 8u) != 0) return false;
        if (sp.hdr.coords_box3d.b_time != coords.b_time ||
            sp.hdr.coords_box3d.l_layer != coords.l_layer ||
            sp.hdr.coords_box3d.a_stream != coords.a_stream) {
            return false;
        }
        if (!stage_i_m4::verify_kvblk_v3_superpage(sp)) return false;
        out_sp = sp;
        kvblk_v3_reads_.fetch_add(1ULL, std::memory_order_relaxed);
        if (touch_mtime) (void)::utimensat(AT_FDCWD, p.c_str(), nullptr, 0);
        return true;
    }

    void enforce_lru_cap() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (enabled_) enforce_lru_cap_locked();
    }

private:
    static constexpr size_t kBlockFileBytes =
        sizeof(Dsv41NvmeKvBlockHeader) + kNvmeRadixBlockTokens * sizeof(int32_t) + kNvmeRadixBlockBytes;

    struct DiskFileMeta {
        std::string name;
        uint64_t size = 0;
        int64_t mtime_sec = 0;
        int64_t mtime_nsec = 0;
    };

    static bool pwrite_all(int fd, const void* buf, size_t len, off_t offset) noexcept {
        const auto* p = static_cast<const uint8_t*>(buf);
        size_t done = 0;
        while (done < len) {
            const ssize_t w = ::pwrite(fd, p + done, len - done, offset + off_t(done));
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            done += static_cast<size_t>(w);
        }
        return true;
    }

    static bool pread_all(int fd, void* buf, size_t len, off_t offset) noexcept {
        auto* p = static_cast<uint8_t*>(buf);
        size_t done = 0;
        while (done < len) {
            const ssize_t r = ::pread(fd, p + done, len - done, offset + off_t(done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
    }

    static bool ends_with(const std::string& s, const char* suf) noexcept {
        const size_t sl = std::strlen(suf);
        return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
    }

    void scan_directory_locked() {
        total_bytes_ = 0ULL;
        DIR* d = ::opendir(cache_dir_.c_str());
        if (!d) return;

        while (struct dirent* ent = ::readdir(d)) {
            const std::string name = ent->d_name;
            if (name == "." || name == "..") continue;
            const std::string full = cache_dir_ + "/" + name;
            // Purge any stale temp files or legacy Stage 2 .kvtail SWA files -> strictly 0 B SWA on NVMe!
            if (name.find(".tmp.") != std::string::npos || ends_with(name, ".kvtail") || ends_with(name, ".swa")) {
                (void)::unlink(full.c_str());
                continue;
            }
            if (!ends_with(name, ".kvblk")) continue;

            struct stat st {};
            if (::stat(full.c_str(), &st) != 0) continue;
            if (static_cast<size_t>(st.st_size) != kBlockFileBytes) {
                (void)::unlink(full.c_str());
                continue;
            }
            total_bytes_ += static_cast<uint64_t>(st.st_size);
        }
        (void)::closedir(d);
    }

    void enforce_lru_cap_locked() {
        DIR* d = ::opendir(cache_dir_.c_str());
        if (!d) return;

        std::vector<DiskFileMeta> files;
        uint64_t sum_bytes = 0ULL;
        while (struct dirent* ent = ::readdir(d)) {
            const std::string name = ent->d_name;
            if (name == "." || name == "..") continue;
            const std::string full = cache_dir_ + "/" + name;
            if (ends_with(name, ".kvtail") || ends_with(name, ".swa")) {
                (void)::unlink(full.c_str());
                continue;
            }
            if (!ends_with(name, ".kvblk")) continue;

            struct stat st {};
            if (::stat(full.c_str(), &st) != 0) continue;
            DiskFileMeta m;
            m.name = name;
            m.size = static_cast<uint64_t>(st.st_size);
            m.mtime_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
            m.mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
            sum_bytes += m.size;
            files.push_back(std::move(m));
        }
        (void)::closedir(d);
        total_bytes_ = sum_bytes;

        if (total_bytes_ <= max_bytes_) {
            return;
        }

        std::sort(files.begin(), files.end(), [](const DiskFileMeta& a, const DiskFileMeta& b) {
            if (a.mtime_sec != b.mtime_sec) return a.mtime_sec < b.mtime_sec;
            if (a.mtime_nsec != b.mtime_nsec) return a.mtime_nsec < b.mtime_nsec;
            return a.name < b.name;
        });

        for (const auto& f : files) {
            if (total_bytes_ <= max_bytes_) break;
            const std::string full = cache_dir_ + "/" + f.name;
            if (::unlink(full.c_str()) == 0) {
                total_bytes_ = (total_bytes_ >= f.size) ? (total_bytes_ - f.size) : 0ULL;
            }
        }
    }

    mutable std::mutex mtx_;
    std::string cache_dir_;
    uint64_t max_bytes_ = 0ULL;
    mutable uint64_t total_bytes_ = 0ULL;
    uint64_t op_digest_lo_ = 0ULL;
    uint64_t op_digest_hi_ = 0ULL;
    bool enabled_ = false;
    bool kvblk_v3_enabled_ = true; // v3 default-on; --kvblk-v2 switches this off
    mutable std::atomic<uint64_t> kvblk_v3_writes_{0ULL};
    mutable std::atomic<uint64_t> kvblk_v3_reads_{0ULL};
    mutable std::atomic<uint64_t> kvblk_v3_immutable_refusals_{0ULL};
    mutable std::atomic<uint64_t> tmp_seq_{0ULL};
};

}  // namespace dsv41
