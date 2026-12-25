// SPDX-License-Identifier: Apache-2.0
// Wave 11 Stage G.1: Zero-Scratch gfx906 Wave64 8,192 B LDS rANS64 + E8-RANS4 Runtime Kernel.
// Invariants: ScratchSize == 0, 0 SGPR/VGPR spills, 0 system-scope RMW atomics,
// 8,192 B LDS block, 32-symbol [-16..+15] rANS64 alphabet, 4,096 B slot table.

#include "dsv41_e8_rans4_kernels.hpp"
#include "../src/safetensors_mmap.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace dsv41 {
namespace {

constexpr uint32_t kRansScaleBits = 12U;
constexpr uint32_t kRansScale     = 1U << kRansScaleBits; // 4,096
constexpr uint32_t kRansL         = 1U << 16U;
constexpr uint32_t kHeadRows      = 256U;
constexpr uint32_t kRowsOut       = 16U;
constexpr uint32_t kRank          = 38U;
constexpr uint32_t kDIn           = 5120U;
constexpr uint32_t kBlocksPerRow  = kDIn / 32U; // 160

constexpr uint32_t kLdsFixedBytes =
    kRansScale + 32U * 4U + 64U + kRowsOut * kRank * 4U + 64U * 4U; // 6,976 B

struct alignas(64) E8Rans4Lds8k {
    uint8_t  slot_to_sym[kRansScale];          // 4,096 B
    uint32_t freq_cum_packed[32];              //   128 B
    uint8_t  sym_exchange[64];                 //    64 B
    float    x_alpha[kRowsOut][kRank];         // 2,432 B
    float    reduce[64];                       //   256 B
    uint8_t  reserved_pad[8192U - kLdsFixedBytes]; // 1,216 B -> exact 8,192 B
};
static_assert(sizeof(E8Rans4Lds8k) == 8192U, "E8-RANS4 LDS block must equal 8,192 B");

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) noexcept {
    return __uint_as_float(static_cast<uint32_t>(b) << 16U);
}

__device__ __forceinline__ float d_canon_zero(float x) noexcept {
    return (x == 0.0f) ? 0.0f : x;
}

__device__ __forceinline__ float d_wave64_sum(float v) noexcept {
    v += __shfl_xor(v, 1, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 32, 64);
    return v;
}

__global__ __launch_bounds__(64, 1)
void k_gfx906_e8_rans4_head_gemv(
    const uint8_t*  __restrict__ g_slot_to_sym,
    const uint32_t* __restrict__ g_freq_cum_packed,
    const uint32_t* __restrict__ g_init_states,
    const uint32_t* __restrict__ g_lane_offsets,
    const uint16_t* __restrict__ g_words,
    const uint8_t*  __restrict__ g_scales_u8,
    const float*    __restrict__ g_row_max_scales,
    const uint16_t* __restrict__ g_col_rms_bf16,
    const uint16_t* __restrict__ g_v_struct_bf16,
    const uint16_t* __restrict__ g_w_core_bf16,
    const uint16_t* __restrict__ g_x_bf16,
    float*          __restrict__ g_logits,
    uint32_t rows_out,
    uint32_t vocab_rows,
    uint32_t head_rows,
    uint32_t d_in,
    uint32_t rank)
{
    __shared__ E8Rans4Lds8k lds;
    const uint32_t lane = threadIdx.x; // 64-thread Wave64 workgroup

    for (uint32_t i = lane; i < kRansScale; i += 64U) lds.slot_to_sym[i] = g_slot_to_sym[i];
    if (lane < 32U) lds.freq_cum_packed[lane] = g_freq_cum_packed[lane];
    float* xa = &lds.x_alpha[0][0];
    for (uint32_t i = lane; i < kRowsOut * kRank; i += 64U) xa[i] = 0.0f;
    __syncthreads();

    // Exact BF16 Dumitrescu V_struct subspace projection (zero LDS reduction barriers via Wave64 __shfl_xor).
    for (uint32_t p = 0; p < rows_out && p < kRowsOut; ++p) {
        for (uint32_t j = 0; j < rank && j < kRank; ++j) {
            float acc = 0.0f;
            for (uint32_t k = lane; k < d_in; k += 64U) {
                acc += d_bf16_to_f32(g_v_struct_bf16[size_t(j) * d_in + k]) *
                       d_bf16_to_f32(g_x_bf16[size_t(p) * d_in + k]);
            }
            const float sum = d_wave64_sum(acc);
            if (lane == 0U) xa[p * kRank + j] = sum;
        }
    }
    __syncthreads();

    uint32_t x_state = g_init_states[lane];
    uint32_t w_ptr   = g_lane_offsets[lane];
    const uint32_t w_end = g_lane_offsets[lane + 1U];
    const uint32_t steps = d_in / 64U;
    const uint32_t blocks_per_row = d_in / 32U;
    const uint32_t myk = lane & 7U;
    const uint32_t grp_last_lane = (lane & ~7U) | 7U;

    for (uint32_t r = 0; r < head_rows && r < kHeadRows; ++r) {
        float acc[kRowsOut];
        #pragma unroll
        for (uint32_t p = 0; p < kRowsOut; ++p) acc[p] = 0.0f;

        const float row_max = g_row_max_scales[r];
        const uint8_t* row_scales = g_scales_u8 + size_t(r) * blocks_per_row;

        for (uint32_t step = 0; step < steps; ++step) {
            const uint32_t slot = x_state & (kRansScale - 1U);
            const uint32_t sym = static_cast<uint32_t>(lds.slot_to_sym[slot]);
            const uint32_t fc = lds.freq_cum_packed[sym];
            const uint32_t f  = fc & 0xFFFFU;
            const uint32_t c  = fc >> 16U;
            x_state = f * (x_state >> kRansScaleBits) + slot - c;
            while (x_state < kRansL && w_ptr < w_end) {
                x_state = (x_state << 16U) | static_cast<uint32_t>(g_words[w_ptr++]);
            }

            // Zero-barrier Wave64 VGPR 8-lane E8 [8,4,4] parity & coset decode (0 __syncthreads!)
            uint32_t par = (myk < 7U) ? (sym & 1U) : 0U;
            par ^= __shfl_xor(par, 1, 8);
            par ^= __shfl_xor(par, 2, 8);
            par ^= __shfl_xor(par, 4, 8);
            const uint32_t s7 = __shfl(sym, grp_last_lane, 64);
            const uint32_t coset = s7 & 1U;
            const uint32_t u = (myk < 7U) ? sym : ((sym & ~1U) | par);
            const float coord = static_cast<float>(static_cast<int>(u) - 16) + 0.5f * static_cast<float>(coset);

            const uint32_t col = step * 64U + lane;
            const uint32_t block = col >> 5U;
            const float st_scale = (static_cast<float>(row_scales[block]) / 255.0f) * row_max;
            const float w = coord * st_scale * d_bf16_to_f32(g_col_rms_bf16[col]);
            #pragma unroll
            for (uint32_t p = 0; p < kRowsOut; ++p) {
                if (p < rows_out) {
                    acc[p] += w * d_bf16_to_f32(g_x_bf16[size_t(p) * d_in + col]);
                }
            }
        }

        #pragma unroll
        for (uint32_t p = 0; p < kRowsOut; ++p) {
            if (p < rows_out) {
                const float bulk = d_wave64_sum(acc[p]);
                if (lane == 0U) {
                    float core = 0.0f;
                    for (uint32_t j = 0; j < rank && j < kRank; ++j) {
                        core += d_bf16_to_f32(g_w_core_bf16[size_t(r) * rank + j]) * lds.x_alpha[p][j];
                    }
                    g_logits[size_t(p) * vocab_rows + r] = d_canon_zero(bulk + core);
                }
            }
        }
    }
}

template <typename T>
static bool copy_tensor(const SafetensorsMmap& st,
                        const std::string& name,
                        size_t expected_count,
                        std::vector<T>& out,
                        std::string& err)
{
    if (!st.contains(name)) {
        err = "missing overlay tensor: " + name;
        return false;
    }
    const auto& e = st.at(name);
    const uint64_t bytes = e.byte_size();
    if (bytes != uint64_t(expected_count) * sizeof(T)) {
        err = "overlay tensor size mismatch: " + name + " (got " + std::to_string(bytes) +
              " B, expected " + std::to_string(uint64_t(expected_count) * sizeof(T)) + " B)";
        return false;
    }
    out.resize(expected_count);
    std::memcpy(out.data(), st.tensor_bytes(name), bytes);
    return true;
}

static bool copy_tensor_var_u16(const SafetensorsMmap& st,
                                const std::string& name,
                                std::vector<uint16_t>& out,
                                std::string& err)
{
    if (!st.contains(name)) {
        err = "missing overlay tensor: " + name;
        return false;
    }
    const auto& e = st.at(name);
    const uint64_t bytes = e.byte_size();
    if ((bytes & 1ULL) != 0ULL || bytes == 0ULL) {
        err = "invalid uint16 words tensor size: " + name;
        return false;
    }
    out.resize(size_t(bytes / 2ULL));
    std::memcpy(out.data(), st.tensor_bytes(name), bytes);
    return true;
}

static inline uint16_t f32_to_bf16_rne(float x) noexcept {
    if (x == 0.0f) return 0x0000U;
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x00007FFFU + ((u >> 16U) & 1U);
    const uint16_t bf = uint16_t(u >> 16U);
    return (bf == 0x8000U) ? 0x0000U : bf;
}

static inline float bf16_to_f32_host(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16U;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint64_t splitmix_next(uint64_t& s) noexcept {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

static bool decode_overlay_host(const E8Rans4HeadOverlay& h, std::vector<uint8_t>& syms)
{
    const size_t total = size_t(h.head_rows) * size_t(h.d_in);
    if (h.init_states.size() != 64U || h.lane_offsets.size() != 65U) return false;
    if (h.lane_offsets[64] != h.words.size()) return false;
    syms.assign(total, 0u);
    std::array<uint32_t, 64> st{};
    std::array<uint32_t, 64> ptr{};
    for (size_t l = 0; l < 64U; ++l) { st[l] = h.init_states[l]; ptr[l] = h.lane_offsets[l]; }
    for (size_t i = 0; i < total; ++i) {
        const size_t lane = i & 63U;
        uint32_t x = st[lane];
        const uint32_t slot = x & (kRansScale - 1U);
        const uint8_t sym = h.slot_to_sym[slot];
        syms[i] = sym;
        const uint32_t fc = h.freq_cum_packed[sym];
        const uint32_t f = fc & 0xFFFFU;
        const uint32_t c = fc >> 16U;
        x = f * (x >> kRansScaleBits) + slot - c;
        while (x < kRansL && ptr[lane] < h.lane_offsets[lane + 1U]) {
            x = (x << 16U) | uint32_t(h.words[ptr[lane]++]);
        }
        st[lane] = x;
    }
    return true;
}

static void host_reference_logits(const E8Rans4HeadOverlay& h,
                                  const std::vector<uint8_t>& syms,
                                  const std::vector<uint16_t>& x_bf16,
                                  uint32_t rows_out,
                                  std::vector<float>& out_logits)
{
    out_logits.assign(size_t(rows_out) * size_t(h.head_rows), 0.0f);
    const uint32_t rank = h.rank;
    const uint32_t d_in = h.d_in;
    std::vector<double> x_alpha(size_t(rows_out) * rank, 0.0);
    for (uint32_t p = 0; p < rows_out; ++p) {
        for (uint32_t j = 0; j < rank; ++j) {
            double acc = 0.0;
            for (uint32_t k = 0; k < d_in; ++k) {
                acc += double(bf16_to_f32_host(h.v_struct_bf16[size_t(j) * d_in + k])) *
                       double(bf16_to_f32_host(x_bf16[size_t(p) * d_in + k]));
            }
            x_alpha[size_t(p) * rank + j] = acc;
        }
    }
    for (uint32_t r = 0; r < h.head_rows; ++r) {
        const double row_max = double(h.row_max_scales[r]);
        for (uint32_t p = 0; p < rows_out; ++p) {
            double bulk = 0.0;
            for (uint32_t c = 0; c < d_in; ++c) {
                const uint32_t base = (c / 8U) * 8U;
                const uint32_t k = c - base;
                uint32_t gf2 = 0U;
                for (uint32_t t = 0; t < 7U; ++t) gf2 ^= (uint32_t(syms[size_t(r) * d_in + base + t]) & 1U);
                const uint32_t s7 = uint32_t(syms[size_t(r) * d_in + base + 7U]);
                const uint32_t coset = s7 & 1U;
                const uint32_t u7 = (s7 & ~1U) | gf2;
                int dk = 0;
                if (k < 7U) dk = int(syms[size_t(r) * d_in + base + k]) - 16;
                else        dk = int(u7) - 16;
                const double coord = double(dk) + 0.5 * double(coset);
                const uint8_t q8 = h.scales_u8[size_t(r) * (d_in / 32U) + (c >> 5U)];
                const double st_scale = (double(q8) / 255.0) * row_max;
                const double w = coord * st_scale * double(bf16_to_f32_host(h.col_rms_bf16[c]));
                bulk += w * double(bf16_to_f32_host(x_bf16[size_t(p) * d_in + c]));
            }
            double core = 0.0;
            for (uint32_t j = 0; j < rank; ++j) {
                core += double(bf16_to_f32_host(h.w_core_bf16[size_t(r) * rank + j])) *
                        x_alpha[size_t(p) * rank + j];
            }
            out_logits[size_t(p) * h.head_rows + r] = float(bulk + core);
        }
    }
}

} // namespace

bool load_e8_rans4_head_overlay(const std::string& path,
                                E8Rans4HeadOverlay& host,
                                std::string& err)
{
    host = E8Rans4HeadOverlay{};
    try {
        std::ifstream in(path, std::ios::binary);
        if (!in.is_open()) {
            err = "cannot open overlay: " + path;
            return false;
        }
        uint64_t hdr_len = 0;
        in.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
        if (!in.good() || hdr_len == 0ULL || ((8ULL + hdr_len) % 8192ULL) != 0ULL) {
            err = "overlay failed 8,192 B DMA alignment check: " + path;
            return false;
        }
        SafetensorsMmap st(path);
        if (!copy_tensor<uint8_t>(st, "stage_g.dsv41.head.rans64.slot_to_sym", kRansScale, host.slot_to_sym, err)) return false;
        if (!copy_tensor<uint32_t>(st, "stage_g.dsv41.head.rans64.freq_cum_packed", 32U, host.freq_cum_packed, err)) return false;
        if (!copy_tensor<uint32_t>(st, "stage_g.dsv41.head.slice256.e8_rans.init_states", 64U, host.init_states, err)) return false;
        if (!copy_tensor<uint32_t>(st, "stage_g.dsv41.head.slice256.e8_rans.lane_offsets", 65U, host.lane_offsets, err)) return false;
        if (!copy_tensor_var_u16(st, "stage_g.dsv41.head.slice256.e8_rans.words", host.words, err)) return false;
        if (!copy_tensor<uint8_t>(st, "stage_g.dsv41.head.slice256.scales_u8", size_t(kHeadRows) * kBlocksPerRow, host.scales_u8, err)) return false;
        if (!copy_tensor<float>(st, "stage_g.dsv41.head.slice256.row_max_scales", kHeadRows, host.row_max_scales, err)) return false;
        if (!copy_tensor<uint16_t>(st, "stage_g.dsv41.head.col_rms", kDIn, host.col_rms_bf16, err)) return false;

        if (!st.contains("stage_g.dsv41.head.v_struct_basis") || !st.contains("stage_g.dsv41.head.slice256.w_core")) {
            err = "overlay missing V_struct / w_core tensors";
            return false;
        }
        const auto& vs_e = st.at("stage_g.dsv41.head.v_struct_basis");
        const auto& wc_e = st.at("stage_g.dsv41.head.slice256.w_core");
        if (vs_e.shape.size() != 2U || wc_e.shape.size() != 2U ||
            vs_e.shape[0] <= 0 || vs_e.shape[1] != int64_t(kDIn) ||
            wc_e.shape[0] != int64_t(kHeadRows) || wc_e.shape[1] != vs_e.shape[0] ||
            vs_e.shape[0] > int64_t(kRank)) {
            err = "overlay V_struct / w_core shape mismatch";
            return false;
        }
        host.rank = uint32_t(vs_e.shape[0]);
        if (!copy_tensor<uint16_t>(st, "stage_g.dsv41.head.v_struct_basis", size_t(host.rank) * kDIn, host.v_struct_bf16, err)) return false;
        if (!copy_tensor<uint16_t>(st, "stage_g.dsv41.head.slice256.w_core", size_t(kHeadRows) * host.rank, host.w_core_bf16, err)) return false;
        host.head_rows = kHeadRows;
        host.d_in = kDIn;

        // Tier marker (must be E8-RANS4 shell_norm_sq = 162.0, 4,096 B scale, 32 symbols).
        if (st.contains("stage_g1.dsv41.tier_params")) {
            std::vector<float> tp;
            if (!copy_tensor<float>(st, "stage_g1.dsv41.tier_params", 4U, tp, err)) return false;
            if (!(tp[1] > 161.5f && tp[1] < 162.5f) || !(tp[2] > 4095.0f && tp[2] < 4097.0f) ||
                !(tp[3] > 31.5f && tp[3] < 32.5f)) {
                err = "overlay tier marker is not E8-RANS4 shell_norm_sq=162.0 / 4096 B / 32 symbols";
                return false;
            }
            host.radial_div_milli = uint32_t(std::lround(tp[0] * 1000.0f));
            host.shell_norm_sq = uint32_t(std::lround(tp[1]));
        }

        if (host.slot_to_sym.size() != kRansScale || host.freq_cum_packed.size() != 32U ||
            host.init_states.size() != 64U || host.lane_offsets.size() != 65U ||
            host.words.empty() || host.lane_offsets[64] != host.words.size()) {
            err = "overlay rANS64 stream dimensions invalid";
            return false;
        }
        uint64_t total_freq = 0ULL;
        for (uint32_t s = 0; s < 32U; ++s) total_freq += uint64_t(host.freq_cum_packed[s] & 0xFFFFU);
        if (total_freq != kRansScale) {
            err = "overlay rANS64 frequencies do not sum to 4,096";
            return false;
        }
        for (uint8_t s : host.slot_to_sym) {
            if (s >= 32U) { err = "overlay slot_to_sym exceeds 32-symbol alphabet"; return false; }
            if ((host.freq_cum_packed[s] & 0xFFFFU) == 0U) {
                err = "overlay slot_to_sym maps a 4,096 B slot to a zero-frequency symbol";
                return false;
            }
        }
        for (size_t l = 0; l < 64U; ++l) {
            if (host.lane_offsets[l] > host.lane_offsets[l + 1U]) {
                err = "overlay lane_offsets not monotone";
                return false;
            }
        }
        for (uint32_t r = 0; r < kHeadRows; ++r) {
            if (!std::isfinite(host.row_max_scales[r]) || host.row_max_scales[r] <= 0.0f) {
                err = "overlay row_max_scales contains non-finite or non-positive value";
                return false;
            }
        }
        host.loaded = true;
        return true;
    } catch (const std::exception& ex) {
        err = std::string("overlay load exception: ") + ex.what();
        return false;
    }
}

bool upload_e8_rans4_head_overlay(const E8Rans4HeadOverlay& host,
                                  int device_id,
                                  E8Rans4HeadOverlayGpu& gpu,
                                  std::string& err)
{
    gpu = E8Rans4HeadOverlayGpu{};
    if (!host.loaded) { err = "overlay not loaded"; return false; }
    if (hipSetDevice(device_id) != hipSuccess) { err = "hipSetDevice failed for E8-RANS4 overlay"; return false; }
    auto upload = [&](auto*& dst, const auto& src) -> bool {
        using T = typename std::decay_t<decltype(src)>::value_type;
        const size_t bytes = src.size() * sizeof(T);
        if (hipMalloc(&dst, std::max<size_t>(bytes, 64)) != hipSuccess) return false;
        if (hipMemcpy(dst, src.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) return false;
        return true;
    };
    bool ok = upload(gpu.d_slot_to_sym, host.slot_to_sym) &&
              upload(gpu.d_freq_cum_packed, host.freq_cum_packed) &&
              upload(gpu.d_init_states, host.init_states) &&
              upload(gpu.d_lane_offsets, host.lane_offsets) &&
              upload(gpu.d_words, host.words) &&
              upload(gpu.d_scales_u8, host.scales_u8) &&
              upload(gpu.d_row_max_scales, host.row_max_scales) &&
              upload(gpu.d_col_rms_bf16, host.col_rms_bf16) &&
              upload(gpu.d_v_struct_bf16, host.v_struct_bf16) &&
              upload(gpu.d_w_core_bf16, host.w_core_bf16);
    if (!ok) {
        err = "E8-RANS4 overlay GPU upload failed";
        free_e8_rans4_head_overlay(gpu);
        return false;
    }
    if (hipDeviceSynchronize() != hipSuccess) {
        err = "E8-RANS4 overlay GPU upload sync failed";
        free_e8_rans4_head_overlay(gpu);
        return false;
    }
    gpu.head_rows = host.head_rows;
    gpu.d_in = host.d_in;
    gpu.rank = host.rank;
    gpu.shell_norm_sq = host.shell_norm_sq;
    gpu.words_count = host.words.size();
    gpu.active = true;
    return true;
}

void free_e8_rans4_head_overlay(E8Rans4HeadOverlayGpu& gpu)
{
    auto rel = [](auto*& p) {
        if (p != nullptr) { (void)hipFree(p); p = nullptr; }
    };
    rel(gpu.d_slot_to_sym);
    rel(gpu.d_freq_cum_packed);
    rel(gpu.d_init_states);
    rel(gpu.d_lane_offsets);
    rel(gpu.d_words);
    rel(gpu.d_scales_u8);
    rel(gpu.d_row_max_scales);
    rel(gpu.d_col_rms_bf16);
    rel(gpu.d_v_struct_bf16);
    rel(gpu.d_w_core_bf16);
    gpu.active = false;
}

void launch_e8_rans4_head_gemv(const E8Rans4HeadOverlayGpu& gpu,
                               const uint16_t* d_x_bf16,
                               float* d_logits,
                               uint32_t rows_out,
                               uint32_t vocab_rows,
                               hipStream_t stream)
{
    if (!gpu.active || d_x_bf16 == nullptr || d_logits == nullptr) return;
    const uint32_t rows = std::min<uint32_t>(rows_out, kRowsOut);
    k_gfx906_e8_rans4_head_gemv<<<1, 64, 0, stream>>>(
        gpu.d_slot_to_sym, gpu.d_freq_cum_packed, gpu.d_init_states,
        gpu.d_lane_offsets, gpu.d_words, gpu.d_scales_u8,
        gpu.d_row_max_scales, gpu.d_col_rms_bf16, gpu.d_v_struct_bf16,
        gpu.d_w_core_bf16, d_x_bf16, d_logits,
        rows, vocab_rows, gpu.head_rows, gpu.d_in, gpu.rank);
}

bool run_e8_rans4_selftest(const std::string& path, std::string& out_msg)
{
    E8Rans4HeadOverlay host;
    std::string err;
    if (!load_e8_rans4_head_overlay(path, host, err)) {
        out_msg = "[E8-RANS4-SELFTEST] FAIL load: " + err;
        return false;
    }
    E8Rans4HeadOverlayGpu gpu;
    if (!upload_e8_rans4_head_overlay(host, 0, gpu, err)) {
        out_msg = "[E8-RANS4-SELFTEST] FAIL upload: " + err;
        return false;
    }

    const uint32_t rows_out = kRowsOut;
    std::vector<uint16_t> x_bf16(size_t(rows_out) * kDIn);
    uint64_t rng = 0xE8E8E8E8E8E8E8E8ULL;
    for (size_t i = 0; i < x_bf16.size(); ++i) {
        const double u = (double((splitmix_next(rng) >> 11U) | 1ULL) + 0.5) / 9007199254740993.0;
        const double z = (u * 2.0 - 1.0) * 1.25;
        x_bf16[i] = f32_to_bf16_rne(float(z));
    }

    uint16_t* d_x = nullptr;
    float* d_logits_a = nullptr;
    float* d_logits_b = nullptr;
    const size_t x_bytes = x_bf16.size() * sizeof(uint16_t);
    const size_t logit_bytes = size_t(rows_out) * kHeadRows * sizeof(float);
    bool ok = true;
    if (hipMalloc(&d_x, x_bytes) != hipSuccess ||
        hipMalloc(&d_logits_a, logit_bytes) != hipSuccess ||
        hipMalloc(&d_logits_b, logit_bytes) != hipSuccess) {
        out_msg = "[E8-RANS4-SELFTEST] FAIL GPU allocation";
        ok = false;
    }
    if (ok && (hipMemcpy(d_x, x_bf16.data(), x_bytes, hipMemcpyHostToDevice) != hipSuccess ||
               hipMemset(d_logits_a, 0, logit_bytes) != hipSuccess ||
               hipMemset(d_logits_b, 0, logit_bytes) != hipSuccess)) {
        out_msg = "[E8-RANS4-SELFTEST] FAIL GPU upload";
        ok = false;
    }
    if (ok) {
        launch_e8_rans4_head_gemv(gpu, d_x, d_logits_a, rows_out, kHeadRows, nullptr);
        if (hipDeviceSynchronize() != hipSuccess) { out_msg = "[E8-RANS4-SELFTEST] FAIL first kernel sync"; ok = false; }
        launch_e8_rans4_head_gemv(gpu, d_x, d_logits_b, rows_out, kHeadRows, nullptr);
        if (hipDeviceSynchronize() != hipSuccess) { out_msg = "[E8-RANS4-SELFTEST] FAIL second kernel sync"; ok = false; }
    }
    std::vector<float> gpu_a(size_t(rows_out) * kHeadRows, 0.0f);
    std::vector<float> gpu_b(size_t(rows_out) * kHeadRows, 0.0f);
    if (ok) {
        if (hipMemcpy(gpu_a.data(), d_logits_a, logit_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(gpu_b.data(), d_logits_b, logit_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
            out_msg = "[E8-RANS4-SELFTEST] FAIL GPU readback";
            ok = false;
        }
    }
    if (d_x) (void)hipFree(d_x);
    if (d_logits_a) (void)hipFree(d_logits_a);
    if (d_logits_b) (void)hipFree(d_logits_b);
    free_e8_rans4_head_overlay(gpu);
    if (!ok) return false;

    uint64_t gpu_repeat_bit_diffs = 0ULL;
    uint64_t nan_inf = 0ULL;
    for (size_t i = 0; i < gpu_a.size(); ++i) {
        uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, &gpu_a[i], 4);
        std::memcpy(&bb, &gpu_b[i], 4);
        if (ba != bb) ++gpu_repeat_bit_diffs;
        if (!std::isfinite(gpu_a[i]) || !std::isfinite(gpu_b[i])) ++nan_inf;
    }

    std::vector<uint8_t> syms;
    if (!decode_overlay_host(host, syms)) {
        out_msg = "[E8-RANS4-SELFTEST] FAIL host rANS64 decode";
        return false;
    }
    std::vector<float> ref_logits;
    host_reference_logits(host, syms, x_bf16, rows_out, ref_logits);
    double max_abs_diff = 0.0;
    for (size_t i = 0; i < gpu_a.size(); ++i) {
        if (!std::isfinite(ref_logits[i])) ++nan_inf;
        max_abs_diff = std::max(max_abs_diff, std::fabs(double(gpu_a[i]) - double(ref_logits[i])));
    }
    const bool pass = (gpu_repeat_bit_diffs == 0ULL) && (nan_inf == 0ULL) && (max_abs_diff < 2e-3);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "[E8-RANS4-SELFTEST] %s overlay=%s head_rows=%u d_in=%u rank=%u shell_norm_sq=%u "
                  "words=%zu rows_out=%u gpu_repeat_bit_diffs=%llu nan_inf=%llu host_max_abs_diff=%.6g",
                  pass ? "PASS" : "FAIL", path.c_str(), host.head_rows, host.d_in, host.rank,
                  host.shell_norm_sq, host.words.size(), rows_out,
                  (unsigned long long)gpu_repeat_bit_diffs, (unsigned long long)nan_inf, max_abs_diff);
    out_msg = buf;
    return pass;
}

} // namespace dsv41
