// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Heterogeneous Runtime for DeepSeek-V4.1-Flash-1214 (Wave 11 — 100% Uniform WHT128-HLUT4)
//   - Tier 1 (5x AMD Instinct MI50, 128 GiB HBM2): TP3 Lossless Spine + 1M CSA2 KV + DeepSeek-ViT +
//     105/L TP3 HLUT4 + 21/L dev3 HLUT4 + 384/384 DSpark MTP HLUT4 + 10/L dev4 HLUT4
//   - Tier 2 (3x Blackhole P150A, 96 GiB GDDR6, 1x3 FABRIC_1D TP3): 130/L HLUT4 [136..266) + HiFi2+FP32acc SwiGLU10
//   - Tier 3 (26-core EPYC 7542 AVX2+FMA+F16C, 512 GiB DDR4 AnonHugePages): 118/L HLUT4 [266..384) + 189 GiB Engram
// Zero Python anywhere.

#include "dsv41_runtime.hpp"
#include "dsv41_kolmogorov_tree_verifier.hpp"
#include "dsv41_lz_lookahead.hpp"
#include "dsv41_nvme_kv_cache.hpp"
#include "../src/dsv41_rarebal.hpp"
#include "dsv41_think_loop_guard.hpp"
#include "dsv41_tree_spec.hpp"
#include "dsv41_hlut4_kernels.hpp"      // Wave 11 zero-scratch gfx906 100% WHT128-HLUT4 kernels
#include "dsv41_hlut4_offload_ipc.hpp"  // Wave 11 16 GiB dev3 + dev4 WHT128-HLUT4 offload engine
#include "dsv41_ddr4_avx2.hpp"          // Wave 11 26-core pinned EPYC AVX2 DDR4 AnonHugePages Tier-3 engine
#include "dsv41_wave9_3_rocblas.hpp"    // Wave 11 Weight-Unpack-Once + rocBLAS FP16->FP32 prefill engine
#include "dsv41_draft_coalesce.hpp"     // Pass-3 Kolmogorov Token-0/1-exact draft coalescer
#include "../src/dsv41_router_perm.hpp" // Pass-3 8,192 B DMA-aligned router_perm.safetensors loader/writer
#include "dsv41_e8_rans4_kernels.hpp"   // Stage G.1 zero-scratch gfx906 rANS64 + E8-RANS4 runtime kernels
#include "dsv41_e8_rans4_moe_kernels.hpp" // Wave 12 Stage H2 zero-scratch gfx906 4-wave native E8-RANS4 MoE kernels
#include "../src/dsv41_e8_rans4_file.hpp"
#include "../p150/dsv41_kdl_est_sync.hpp" // Wave 13 / Stage I-M4: P150A L1 KDL EST table + Box3D cleaner
#include "../stage_i_m4/include/dsv41_kvblk_v3_box3d_kdl_est.hpp" // 8,192 B "KVBLKV03" Box3D superpage

#include <immintrin.h>
#include <sys/stat.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dsv41 {

namespace {

// Wave 13 / Stage I-M4 (CA-21D): --kvblk-v2 fallback switch. fe.cpp does not parse this flag, so the
// runtime honors both an explicit --kvblk-v2 argv token (read from /proc/self/cmdline) and the
// DSV41_KVBLK_V2 environment variable. Default is v3 superpage sidecars enabled with v2 authoritative.
inline bool dsv41_kvblk_v2_forced() noexcept {
    static const bool forced = []() {
        if (const char* env = std::getenv("DSV41_KVBLK_V2")) {
            if (env[0] != '\0' && env[0] != '0') return true;
        }
        std::FILE* f = std::fopen("/proc/self/cmdline", "rb");
        if (f == nullptr) return false;
        char buf[8192];
        const std::size_t n = std::fread(buf, 1u, sizeof(buf), f);
        std::fclose(f);
        static constexpr char kNeedle[] = "--kvblk-v2";
        const std::size_t nl = sizeof(kNeedle) - 1u;
        for (std::size_t i = 0u; i + nl <= n; ++i) {
            if (std::memcmp(buf + i, kNeedle, nl) == 0) return true;
        }
        return false;
    }();
    return forced;
}

static constexpr int kTpSize            = 3;
static constexpr int kVocabSize         = 129280;
static constexpr int kDim               = 5120;
static constexpr int kHcMult            = 4;
static constexpr int kHcMixDim          = 24;
static constexpr int kHcSinkhornIters   = 20;
static constexpr float kNormEps         = 1e-20f;
static constexpr float kHcEps           = 1e-6f;
static constexpr int kNumLayers         = 40;
static constexpr int kNumMtpLayers      = 3;
static constexpr int kTotalBlocks       = kNumLayers + kNumMtpLayers;  // 43
static constexpr int kWindowSize        = 128;
static constexpr int kHeadDim           = 512;
static constexpr int kQLoraRank         = 1280;
static constexpr int kQkvConcatRows     = kQLoraRank + kHeadDim;      // 1792
static constexpr int kOLoraRank         = 1024;
static constexpr int kIndexHeadDim      = 128;
static constexpr int kIndexTopk         = 512;
static constexpr int kCandSourceLayer   = 20;
static constexpr int kSharedInterTp     = 768;   // 2304 / 3
static constexpr int kBackboneExperts   = 384;
static constexpr int kBackboneTopk      = 6;
static constexpr int kMi50BackboneExp   = 136;   // Wave 11: [0..135] on 5x MI50, [136..265] on 3x P150A, [266..383] on DDR4 AVX2
static constexpr int kTp3BackboneDefault  = 105; // [0..105)   on 3x 32G MI50 TP3
static constexpr int kDev3BackboneDefault = 21;  // [105..126) on 16G MI50 c9:00.0
static constexpr int kDev4BackboneDefault = 10;  // [126..136) on 16G MI50 04:00.0 (+ 384/384 MTP)
static constexpr int kP150BackboneDefault = 130; // [136..266) on 3x Blackhole P150A 1x3 TP3
static constexpr int kDdr4BackboneDefault = 118; // [266..384) on 26-core EPYC DDR4 AVX2 AnonHugePages
static constexpr size_t kHlut4Tp3ProjTiles = size_t(kSharedInterTp / 32) * size_t(kDim / 32); // 24 * 160 = 3,840 tiles
static constexpr int kMtpExperts        = 128;
static constexpr int kMtpTopk           = 3;
static constexpr float kRouteScale      = 1.5f;
static constexpr int kDSparkBlockSize   = 5;     // M = 1 + 5 = 6 chain verify tokens!
static constexpr int kTree8NumNodes     = 8;     // Width-[3,2,1,1] causal draft tree (M = 8 verify nodes)
static constexpr int kMaxTreeNodes      = 16;    // Balanced high-branching M = 16 causal draft tree
static constexpr uint64_t kTree8AncMask64     = 0x9345231309050301ULL;
static constexpr TreeAncMask256 kTree8AncMask256 = widen_tree8_anc_mask64(kTree8AncMask64);
static constexpr uint64_t kTree8DepthNibbles64  = 0x32221110ULL;
static constexpr uint64_t kTree8ParentNibbles64 = 0x4211000FULL;
static constexpr float    kTree8Top1ConfThresh  = 0.72f;
static constexpr float    kTree16Top1ConfThresh = 0.82f;
static constexpr std::array<int32_t, kTree8NumNodes>  kTree8Parents = {-1, 0, 0, 0, 1, 1, 2, 4};
static constexpr std::array<uint32_t, kTree8NumNodes> kTree8Depths  = {0u, 1u, 1u, 1u, 2u, 2u, 2u, 3u};
static constexpr int32_t kDSparkNoiseId = 128799;
static constexpr int kMarkovRank        = 256;
static constexpr int kMaxChunkM         = 4096;  // Wave 9.4 Phase C: 4K CED encoder prefill chunks -> 2x larger expert buckets + 1-pass P150A!
static constexpr int kMaxDecChunkM      = 512;   // Decoder M=512 (keeps d_cand_block_mask at 16 MiB!)
static constexpr int kMaxDecM           = 320;   // Padded multiple of 64 for decoder-only taps/heads!
static constexpr int kMaxBatchPrefillRows = 512; // Wave 13 / Stage I-M2B: batch prefill / SWA replay chunk rows (<= 512)
static constexpr int kF32RingMaxM       = 64;    // Dumitrescu mixed-precision FP32 ring + FP32 mHC post -> 1 RNE BF16!
static constexpr int kMhcFusedMaxM      = 16;    // Wave 8.5B cross-sublayer mHC + RMSNorm + UE8M0/WHT128 decode fast path!
static constexpr size_t kPartF32Floats  = 4096u * 5120u;  // 20,971,520 floats = 80.00 MiB (covers M=4096 MoE FP32 accum!)

// Exact 890 B/tok 128-token RadixBlock layout across Slots 0..2 (r=2, 64 slots) and Slot 3 (r=1, 128 slots):
//   Per r=2 slot (0..2): fp4[64*256=16384] + e4m3[64*32=2048] + ik_fp4[64*64=4096] + ik_ue8[64*4=256] = 22,784 B
//   Slot 3 (r=1):        fp4[128*256=32768] + e4m3[128*32=4096] + ik_fp4[128*64=8192] + ik_ue8[128*4=512] = 45,568 B
//   Total = 3 * 22,784 + 45,568 = 113,920 B (exact 890 B/token!)
static constexpr int kRadixBlockTokens      = 128;
static constexpr size_t kRadixR2SlotBytes   = 16384u + 2048u + 4096u + 256u;   // 22,784 B
static constexpr size_t kRadixR1SlotBytes   = 32768u + 4096u + 8192u + 512u;   // 45,568 B
static constexpr size_t kRadixBlockBytes    = 3u * kRadixR2SlotBytes + kRadixR1SlotBytes; // 113,920 B
static constexpr size_t kMaxDdr4RadixBlocks = 65536u;                          // Up to 8.38M tokens (~7.1 GiB max)
static constexpr size_t kWinKvSlabElems     = size_t(kTotalBlocks) * kWindowSize * kHeadDim; // 2,818,048 BF16 (5.375 MiB)
static constexpr size_t kCompStateSlabElems = 3u * 4u * kHeadDim;              // 6,144 floats (24 KiB)

static constexpr int kCompressRatios[kTotalBlocks] = {
    0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0
};

inline bool is_kv_source_layer(int l) {
    return l == 2 || l == 8 || l == 14 || l == 20;
}

inline int kv_source_slot_for_layer(int l) {
    if (l < 2 || l >= kNumLayers) return -1;
    if (l < 8)  return 0;  // layer 2 (r=2)
    if (l < 14) return 1;  // layer 8 (r=2)
    if (l < 20) return 2;  // layer 14 (r=2)
    return 3;              // layer 20 (r=1)
}

inline bool is_index_source_layer(int l) {
    return l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36;
}

inline float bf16_bits_to_f32_host(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_bits_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static std::string trim_line(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

void copy_h2d_fast(void* d_dst, const void* h_src, size_t nbytes) {
    thread_local uint8_t* h_stage = nullptr;
    static constexpr size_t kStageBytes = 32u * 1024u * 1024u;
    if (!h_stage) {
        void* p = nullptr;
        if (hipHostMalloc(&p, kStageBytes, hipHostMallocDefault) == hipSuccess) {
            h_stage = static_cast<uint8_t*>(p);
        } else {
            (void)hipGetLastError();
        }
    }
    if (!h_stage) {
        DSV41_HIP_CHECK(hipMemcpy(d_dst, h_src, nbytes, hipMemcpyHostToDevice));
        return;
    }
    const auto* src_b = static_cast<const uint8_t*>(h_src);
    auto* dst_b = static_cast<uint8_t*>(d_dst);
    for (size_t off = 0; off < nbytes; off += kStageBytes) {
        const size_t chunk = std::min(kStageBytes, nbytes - off);
        std::memcpy(h_stage, src_b + off, chunk);
        DSV41_HIP_CHECK(hipMemcpyAsync(dst_b + off, h_stage, chunk, hipMemcpyHostToDevice, nullptr));
        DSV41_HIP_CHECK(hipStreamSynchronize(nullptr));
    }
}

template <typename T>
T* upload_tensor_to_gpu(const SafetensorsMmap& st, const std::string& name, std::vector<void*>& alloc_tracker) {
    const auto& ent = st.at(name);
    const size_t nbytes = static_cast<size_t>(ent.byte_size());
    void* d_ptr = nullptr;
    DSV41_HIP_CHECK(hipMalloc(&d_ptr, nbytes));
    alloc_tracker.push_back(d_ptr);
    copy_h2d_fast(d_ptr, st.tensor_bytes(name), nbytes);
    return static_cast<T*>(d_ptr);
}

template <typename T>
T* upload_concat2_to_gpu(const SafetensorsMmap& st, const std::string& name_a, const std::string& name_b,
                         std::vector<void*>& alloc_tracker, size_t* out_bytes_a = nullptr) {
    const auto& ea = st.at(name_a);
    const auto& eb = st.at(name_b);
    const size_t ba = static_cast<size_t>(ea.byte_size());
    const size_t bb = static_cast<size_t>(eb.byte_size());
    void* d_ptr = nullptr;
    DSV41_HIP_CHECK(hipMalloc(&d_ptr, ba + bb));
    alloc_tracker.push_back(d_ptr);
    copy_h2d_fast(d_ptr, st.tensor_bytes(name_a), ba);
    copy_h2d_fast(static_cast<uint8_t*>(d_ptr) + ba, st.tensor_bytes(name_b), bb);
    if (out_bytes_a) *out_bytes_a = ba;
    return static_cast<T*>(d_ptr);
}

template <typename T>
T* alloc_gpu_buf(size_t count, std::vector<void*>& alloc_tracker, bool zero_init = true) {
    const size_t nbytes = std::max<size_t>(count * sizeof(T), 64u);
    void* d_ptr = nullptr;
    DSV41_HIP_CHECK(hipMalloc(&d_ptr, nbytes));
    alloc_tracker.push_back(d_ptr);
    if (zero_init) {
        DSV41_HIP_CHECK(hipMemset(d_ptr, 0, nbytes));
    }
    return static_cast<T*>(d_ptr);
}

inline RadixKey128 step_radix_hash(RadixKey128 parent, const int32_t* toks128, uint64_t extra_salt = 0ULL) noexcept {
    return step_radix_hash_salted(parent, toks128, extra_salt);
}

struct EngramGpuWeights {
    uint16_t* d_q_w   = nullptr;  // [4, 5120] BF16
    uint16_t* d_k_w   = nullptr;  // [4, 5120] BF16
    uint8_t*  d_wkv_w = nullptr;  // [25600, 2048] FP8
    uint8_t*  d_wkv_s = nullptr;  // [800, 64] UE8M0
};

struct BlockGpuWeights {
    int block_id = 0;         // 0..39 backbone, 40..42 MTP
    int h_cnt = 0;            // 24 on tp0/1, 16 on tp2
    int g_cnt = 0;            // 3 on tp0/1, 2 on tp2
    int compress_ratio = 0;   // 0, 2, or 1
    bool is_kv_source = false;
    bool is_index_source = false;
    int ih_cnt = 0;           // 11 on tp0/1, 10 on tp2
    int n_routed_experts = 0; // 384 or 128
    int top_k = 0;            // 6 or 3
    int mi50_experts = 0;     // 216 or 128

    // Norms + Hyper-Connections
    uint16_t* d_attn_norm = nullptr;
    uint16_t* d_ffn_norm  = nullptr;
    float* d_hc_attn_base  = nullptr;
    float* d_hc_attn_fn    = nullptr;
    float* d_hc_attn_scale = nullptr;
    float* d_hc_ffn_base   = nullptr;
    float* d_hc_ffn_fn     = nullptr;
    float* d_hc_ffn_scale  = nullptr;

    // Attention (wq_a + wkv concatenated into d_wqkv_w [1792, 5120]!)
    uint16_t* d_q_norm    = nullptr;
    uint16_t* d_kv_norm   = nullptr;
    uint8_t*  d_wqkv_w    = nullptr;
    uint8_t*  d_wqkv_s    = nullptr;
    uint8_t*  d_wq_a_w    = nullptr;
    uint8_t*  d_wq_a_s    = nullptr;
    uint8_t*  d_wkv_w     = nullptr;
    uint8_t*  d_wkv_s     = nullptr;
    float*    d_attn_sink = nullptr;
    uint8_t*  d_wq_b_w    = nullptr;
    uint8_t*  d_wq_b_s    = nullptr;
    uint8_t*  d_wo_a_w    = nullptr;
    uint8_t*  d_wo_a_s    = nullptr;
    uint8_t*  d_wo_b_w    = nullptr;
    uint8_t*  d_wo_b_s    = nullptr;

    // Optional Compressor (layers 2, 8, 14, 20)
    uint16_t* d_comp_norm  = nullptr;
    uint16_t* d_comp_wkv   = nullptr;
    uint16_t* d_comp_wgate = nullptr;  // r=2 only (2, 8, 14)

    // Optional Indexer (layers 2, 8, 14, 20, 24, 28, 32, 36)
    uint8_t*  d_idx_wq_b_w       = nullptr;
    uint8_t*  d_idx_wq_b_s       = nullptr;
    uint16_t* d_idx_weights_proj = nullptr;
    uint16_t* d_idx_wk           = nullptr;  // kv_source only
    uint16_t* d_idx_k_norm       = nullptr;  // kv_source only

    // MoE Gate + Shared Expert (w1 + w3 concatenated into d_sh_w13_w [1536, 5120]!) + HLUT2 Routed Experts
    uint16_t* d_gate_w       = nullptr;
    float*    d_gate_bias    = nullptr;
    float*    d_gate_bias_vl = nullptr;
    uint8_t*  d_sh_w13_w     = nullptr;
    uint8_t*  d_sh_w13_s     = nullptr;
    uint8_t*  d_sh_w2_w      = nullptr;
    uint8_t*  d_sh_w2_s      = nullptr;

    uint64_t* d_signs_h         = nullptr;
    uint64_t* d_signs_i         = nullptr;
    uint64_t* d_signs_i_full    = nullptr; // [36] full 2304-dim WHT128 signs for 4x MI50 SDMA cold-expert streaming

    // Wave 11 100% Uniform WHT128-HLUT4 5-Tier Partition:
    //   [0 .. tp3_hlut4_count)                   -> TP3-sharded HLUT4 on 3x 32G MI50 (GPU[0..2])
    //   [dev3_hlut4_begin .. +dev3_hlut4_count)  -> unsharded HLUT4 on 16G MI50 dev3 (c9:00.0)
    //   [dev4_hlut4_begin .. +dev4_hlut4_count)  -> unsharded HLUT4 on 16G MI50 dev4 (04:00.0)
    //   [p150_hlut4_begin .. +p150_hlut4_count)  -> TP3-sharded HLUT4 on 3x Blackhole P150A
    //   [ddr4_hlut4_begin .. +ddr4_hlut4_count)  -> unsharded HLUT4 on 26-core EPYC DDR4 AVX2
    int tp3_hlut4_count   = 0;
    int dev3_hlut4_begin  = 0;
    int dev3_hlut4_count  = 0;
    int dev4_hlut4_begin  = 0;
    int dev4_hlut4_count  = 0;
    int p150_hlut4_begin  = 136;
    int p150_hlut4_count  = 130;
    int p150_decode_count = 130;
    int ddr4_hlut4_begin  = 266;
    int ddr4_hlut4_count  = 118;
    Hlut4Tile32x32* d_hlut4_gate_tiles = nullptr;
    Hlut4Tile32x32* d_hlut4_up_tiles   = nullptr;
    Hlut4Tile32x32* d_hlut4_down_tiles = nullptr;
    float*          d_hlut4_levels8    = nullptr;
    E8Rans4LayerGpu e8_rans4_gpu;

    // MTP extras (markov_head.embed.weight kept in host DDR4, saving 21.05 MiB HBM2/GPU!)
    uint16_t* d_main_norm       = nullptr;  // mtp_0
    uint8_t*  d_main_proj_w     = nullptr;  // mtp_0 [5120, 5120]
    uint8_t*  d_main_proj_s     = nullptr;  // mtp_0 [160, 160]
    uint16_t* d_mtp_final_norm  = nullptr;  // mtp_2 [5120]
    uint16_t* d_conf_proj_w     = nullptr;  // mtp_2 [1, 5376]
    uint16_t* d_markov_head_w   = nullptr;  // mtp_2 [vocab_rows, 256]
};

struct TpRankContext {
    int tp = 0;
    int vocab_offset = 0;
    int vocab_rows = 0;
    int cand_block_stride = 0;
    hipStream_t stream           = nullptr;
    hipStream_t router_stream    = nullptr;
    hipStream_t engram_stream    = nullptr;
    hipStream_t keep_warm_stream = nullptr;
    hipStream_t cold_h2d_stream  = nullptr;
    hipEvent_t  ev_cold_h2d[2]{};
    hipEvent_t  ev_cold_comp[2]{};
    Hlut4Tile32x32* d_cold_w1[2]{};
    Hlut4Tile32x32* d_cold_w3[2]{};
    Hlut4Tile32x32* d_cold_w2[2]{};
    uint8_t*        d_cold_e8_buf[2]{};
    float*          d_e8_xa_scratch = nullptr;
    float*          d_e8_zb_scratch = nullptr;
    uint8_t*        h_cold_stage[2]{};
    int32_t*        h_cold_act[2]{};
    int32_t*        h_cold_off[2]{};
    Mi50RoutedPair* h_cold_pairs[2]{};
    int32_t*        d_cold_act[2]{};
    int32_t*        d_cold_off[2]{};
    Mi50RoutedPair* d_cold_pairs[2]{};
    uint32_t*   h_dpm_flag       = nullptr;
    uint32_t*   d_dpm_flag       = nullptr;
    uint32_t*   d_dpm_uc_scratch = nullptr;
    hipEvent_t ev_ready       = nullptr;
    hipEvent_t ev_done        = nullptr;
    hipEvent_t ev_x_ready          = nullptr;
    hipEvent_t ev_router_gemm_done = nullptr;
    hipEvent_t ev_router_done      = nullptr;
    hipEvent_t ev_offload_consumed = nullptr;
    bool       offload_consumed_pending = false;
    hipEvent_t ev_router_done_ring[kNumLayers]{};
    hipEvent_t ev_p150_armed_ring[kNumLayers]{};
    hipEvent_t ev_dev3_armed_ring[kTotalBlocks]{};
    hipEvent_t ev_engram_ready[2]{};
    hipEvent_t ev_engram_consumed[2]{};
    hipEvent_t ev_engram_h2d_done[2][2]{};
    hipEvent_t ev_radix_stage[2]{};
    hipEvent_t ev_ar_pushed[4]{};
    hipEvent_t ev_ar_consumed[4]{};
    std::vector<void*> device_allocs;
    std::vector<void*> host_allocs;

    // Top-level Embed / Head / Engram / Blocks
    uint16_t* d_embed_w = nullptr;
    uint16_t* d_norm_w  = nullptr;
    uint16_t* d_head_w  = nullptr;
    EngramGpuWeights engram[2];
    BlockGpuWeights blocks[kTotalBlocks];

    // Persistent KV Caches (contiguous slabs for single-DMA RewindBank!)
    uint16_t* d_win_kv_slab = nullptr;
    uint16_t* d_win_kv[kTotalBlocks]{};
    // Wave 13 / Stage I-M1 (CA-21A): per-slot banked SWA rings. Slot 0 aliases the legacy
    // d_win_kv_slab; slots 1..7 live in d_win_kv_bank_slab (7 * kWinKvSlabElems BF16).
    uint16_t* d_win_kv_bank_slab = nullptr;
    uint16_t* d_win_kv_slot[dsv41::batch::kMaxBatchSlots][kTotalBlocks]{};
    uint16_t* d_last_win_kv_slab = nullptr;
    uint16_t* d_last_win_kv_bf16[kNumLayers]{};
    float*    d_comp_kv_state_slab = nullptr;
    float*    d_comp_kv_state[3]{};      // [2, 512] F32 for r=2 layers (2, 8, 14)
    float*    d_comp_score_state[3]{};   // [2, 512] F32 for r=2 layers (2, 8, 14)
    // Wave 13 / Stage I-M1 (CA-21A): per-slot r=2 compressor state banks. Slot 0 aliases
    // d_comp_kv_state_slab; slots 1..7 live in d_comp_kv_state_bank_slab (7 * kCompStateSlabElems F32).
    float*    d_comp_kv_state_bank_slab = nullptr;
    float*    d_comp_kv_state_slot[dsv41::batch::kMaxBatchSlots][3]{};
    // Wave 13 / Stage I-M1 (CA-21A): 8 x 20 B = 160 B device-uploadable per-row decode descriptors.
    dsv41::batch::BatchDecodeSlotDesc* d_batch_slot_desc = nullptr;
    // Wave 13 / Stage I-M2B (CA-21A.1): 512 x 20 B = 10,240 B per-row descriptors for arena-isolated
    // batch prefill / SWA replay chunks (M <= 512), so prefill writes global KV at arena_base_tok + pos.
    dsv41::batch::BatchDecodeSlotDesc* d_batch_chunk_desc = nullptr;
    float*    d_comp_kv_last[3]{};       // [16, 512] F32 saved during M<=16 verify for rollback
    float*    d_comp_score_last[3]{};    // [16, 512] F32 saved during M<=16 verify for rollback
    int       hot_comp_cap[4]{};         // Hot HBM2 compressed KV slots per source (262144 for r=2, 524288 for r=1)
    uint8_t*  d_comp_kv_fp4[4]{};        // [hot_comp_cap, 256] U8 (slots 0..2: r=2, slot 3: r=1)
    uint8_t*  d_comp_kv_e4m3[4]{};       // [hot_comp_cap, 32]  U8
    uint8_t*  h_ext_comp_kv_fp4[4]{};    // Coherent mapped pinned DDR4 warm tier [max_comp - hot_comp_cap, 256]
    uint8_t*  h_ext_comp_kv_e4m3[4]{};   // Coherent mapped pinned DDR4 warm tier [max_comp - hot_comp_cap, 32]
    uint8_t*  d_ext_comp_kv_fp4[4]{};    // Device mapped view of h_ext_comp_kv_fp4
    uint8_t*  d_ext_comp_kv_e4m3[4]{};   // Device mapped view of h_ext_comp_kv_e4m3
    uint8_t*  d_index_k_fp4[4]{};        // [max_comp, 64]  U8 (68 B/slot packed Indexer K — 100% HBM2 up to 1M!)
    uint8_t*  d_index_k_ue8m0[4]{};      // [max_comp, 4]   U8
    // Wave 11 Stage C (Cut C-4): IkSubAabb128 + TP3 T_comp/3 32-Head HSI buffers (~11.0 MiB/rank)
    int       ik_aabb_max_pages[4]{};    // (max_comp + 127) / 128 per slot (4096 for r=2, 8192 for r=1)
    uint16_t* d_ik_aabb_lo[4]{};         // [max_pages, 128] outward-floored BF16
    uint16_t* d_ik_aabb_hi[4]{};         // [max_pages, 128] outward-ceiled BF16
    uint8_t*  d_ik_aabb_valid[4]{};      // [max_pages] 1=valid full 128-slot page, 0=fail-closed keep
    uint16_t* d_ik_ball_center[4]{};     // [max_pages, 128] BF16 Dumitrescu Euclidean ball centroid
    float*    d_ik_ball_rad[4]{};        // [max_pages] FP32 enclosing Euclidean ball radius
    uint16_t* d_ik_q_all_bf16 = nullptr; // [16, 32, 128] all-gathered 32-head Q
    uint32_t* d_ik_q_all_f16  = nullptr; // [16, 32, 64]  pre-quantized f16x2 32-head Q
    float*    d_ik_q_gsc_f32  = nullptr; // [16, 32, 4]   pre-quantized group scales
    uint16_t* d_ik_w_all_bf16 = nullptr; // [16, 32] all-gathered 32-head weights
    uint16_t* d_ik_est_beta_f16 = nullptr; // [16384] Wave 13 / Stage I-M4 live P150A L1 KDL EST FP16 beta log-bias
    float*    d_ik_u_f32      = nullptr; // [16 * 8192] local page upper bounds + max_u scratch
    int32_t*  d_ik_kept_pages = nullptr; // [8192] pilot + remaining kept global page IDs
    uint8_t*  d_ik_pilot_flags= nullptr; // [8192]
    int32_t*  d_ik_counts     = nullptr; // [32]: [0]=P_pilot, [1]=n_rem, [2]=total_kept, [3]=n_skipped
    float*    d_ik_theta_f32  = nullptr; // [16] per-row global pilot threshold
    float*    d_ik_local_topk_score = nullptr; // [16 * 512]
    int32_t*  d_ik_local_topk_idx   = nullptr; // [16 * 512]
    float*    d_ik_local_blk_score  = nullptr; // [16 * 2048]
    int32_t*  d_ik_local_blk_id     = nullptr; // [16 * 2048]
    int32_t*  d_ik_local_blk_cnt    = nullptr; // [16]
    uint64_t* d_ik_stat_kept        = nullptr; // [4] per-slot kept page counter
    uint64_t* d_ik_stat_total       = nullptr; // [4] per-slot total page counter

    // Workspace Scratch (sized for kMaxChunkM = 512, exact multiple of 64!)
    int32_t*  d_token_ids = nullptr;
    uint16_t* d_h_bf16[2]{};             // [M, 4, 5120] ping-pong
    float*    d_pre_mix_f32[2]{};        // [M, 4] ping-pong
    float*    d_post_mix_f32 = nullptr;  // [M, 4]
    float*    d_comb_mix_f32 = nullptr;  // [M, 16]
    float*    d_hc_rsqrt_f32 = nullptr;  // [M]
    float*    d_hc_mixes_f32 = nullptr;  // [M, 24]

    uint16_t* d_x_bf16    = nullptr;     // [M, 5120]
    uint16_t* d_sub_bf16  = nullptr;     // [M, 5120]
    uint16_t* d_part_bf16 = nullptr;     // [M, 5120]
    float*    d_part_f32  = nullptr;     // [M, 25600] (50.00 MiB — aliased with Indexer part, SplitK, MoE part)
    float*    d_sum_f32   = nullptr;     // [M, 25600] (50.00 MiB — aliased with Indexer sum, MoE sum)

    uint8_t*  d_fp8_act   = nullptr;     // [M, 12288]
    uint8_t*  d_fp8_scale = nullptr;     // [M, 384]

    uint16_t* d_qkv_bf16    = nullptr;   // [M, 1792]
    uint16_t* d_qr_bf16     = nullptr;   // [M, 1280]
    uint16_t* d_q_bf16      = nullptr;   // [M, 24 * 512]
    uint16_t* d_kv_cur_bf16 = nullptr;   // [M, 512]
    uint16_t* d_o_bf16      = nullptr;   // [M, 24 * 512]
    uint16_t* d_wo_mid_bf16 = nullptr;   // [M, 3072]

    int32_t*  d_comp_topk_idxs  = nullptr; // [M, 512]
    uint32_t* d_cand_block_mask = nullptr; // [M, cand_block_stride] bit-packed (1 bit per 8 compressed keys!)
    int32_t*  d_cand_block_ids  = nullptr; // Wave 9.4 Phase D: [kMaxDecChunkM, 2048] compact candidate block IDs (4.0 MiB/rank)
    int32_t*  d_cand_block_cnt  = nullptr; // Wave 9.4 Phase D: [kMaxDecChunkM] valid candidate block count per row (2 KiB/rank)
    uint32_t* d_p150_wg_sync    = nullptr; // [1] device CTA barrier counter on tp=0 for k_stage_and_arm_p150_shm

    float*    d_comp_kv_tmp_f32    = nullptr; // [M, 512]
    float*    d_comp_score_tmp_f32 = nullptr; // [M, 512]
    uint16_t* d_latent_bf16        = nullptr; // [M, 512]

    uint16_t* d_idx_q_bf16       = nullptr; // [M, 12 * 128]
    uint16_t* d_idx_k_tmp_bf16   = nullptr; // [M, 128]
    uint16_t* d_idx_weights_bf16 = nullptr; // [M, 16]
    uint16_t* d_idx_q_remote[2]{};          // [16, 12 * 128] on tp=0 for zero-wire 1M HSI scoring
    uint16_t* d_idx_w_remote[2]{};          // [16, 16] on tp=0 for zero-wire 1M HSI scoring
    uint16_t* h_idx_q_stage      = nullptr; // [16, 12 * 128] pinned stage
    uint16_t* h_idx_w_stage      = nullptr; // [16, 16] pinned stage

    uint16_t* d_engram_in_bf16[2]{};        // [2][M, 2048] double-buffered async prefetch
    uint8_t*  d_image_mask = nullptr;       // [M] uint8_t multimodal token mask (1 = inside image span)

    float*          d_gate_logits_f32 = nullptr; // [M, 384]
    int32_t*        d_topk_ids        = nullptr; // [M, 6]
    float*          d_topk_weights    = nullptr; // [M, 6]
    uint16_t*       d_sh_gateup_bf16  = nullptr; // [M, 1536]
    uint16_t*       d_x_rot_f16       = nullptr; // [M, 5120]
    uint16_t*       d_expert_perm     = nullptr; // [40, 384] U16 logical->physical expert LUT (30,720 B)
    Mi50RoutedPair* d_routed_pairs    = nullptr; // [M * 6]
    int32_t*        d_active_experts  = nullptr; // [256]
    RocblasPrefillEngine rb_prefill;             // Wave 9.3 Phase B fixed 83.5 MiB/rank FP16->FP32 prefill GEMM engine
    int32_t*        d_csr_offsets     = nullptr; // [257]
    uint16_t*       d_inter_bf16      = nullptr; // [M * 6, 768]
    uint16_t*       d_inter_rot_f16   = nullptr; // [M * 6, 768]
    float*          d_moe_part_f32    = nullptr; // aliased to d_part_f32

    // Wave 11 WHT128-HLUT4 staging & sync scratch (TP3 slice N_inter=768, K=5120)
    uint16_t*       d_hlut4_inter_f16   = nullptr; // dedicated 18 MiB intermediate scratch (zero d_o_bf16 aliasing)
    int32_t*        d_hlut4_row_pair_idx= nullptr; // [kMaxChunkM * 8] Cut C-1 deterministic pair indexing
    int32_t*        d_hlut4_row_pair_cnt= nullptr; // [kMaxChunkM]     Cut C-1 deterministic pair counts
    uint32_t*       d_dev3_stage_wg_sync= nullptr; // [3 * 8 * 16] local HBM2 counters on tp=0 for dev3/dev4 staging
    uint16_t*       h_x_rot_f16         = nullptr; // [M * 5120] pinned FP16 rotated input on tp=0 for fallback/MTP prefill
    int8_t*         h_shared_x_i8       = nullptr; // [M * 5120] fallback shared INT8 staging if dev3/dev4 both off
    uint16_t*       h_shared_x_sc       = nullptr; // [M * 40]   fallback shared FP16 block-128 scales
    float*          d_moe_sum_f32     = nullptr; // aliased to d_sum_f32
    uint16_t*       d_p150_out_bf16   = nullptr; // [M, 5120]
    float*          d_ar_recv[4][2]{};           // [slot=0..3][peer=0..1] fine-grained coherent P2P posted-write ring

    // DSpark target hidden & heads (padded to kMaxDecM = 320, multiple of 64!)
    uint16_t* d_target_mean_bf16   = nullptr; // [kMaxDecM, 5120]
    uint16_t* d_main_x_bf16        = nullptr; // [kMaxDecM, 5120]
    float*    d_logits_part_f32    = nullptr; // [64, vocab_rows]
    uint16_t* d_markov_sum_bf16    = nullptr; // [64, 256]
    float*    d_markov_logits_f32  = nullptr; // [64, vocab_rows]
    uint16_t* d_conf_in_bf16       = nullptr; // [64, 5376]
    float*    d_conf_out_f32       = nullptr; // [64]

    // Pinned host staging buffers
    uint16_t*       h_reduce_bf16  = nullptr;
    float*          h_reduce_f32   = nullptr;
    float*          h_logits_part  = nullptr; // [8, vocab_rows]
    uint16_t*       h_engram_bf16[2]{};       // [2][M, 2048]
    uint16_t*       h_engram_bf16_alt[2]{};   // [2][M, 2048] host-only double buffer (0 B VRAM!)
    int32_t*        h_topk_ids     = nullptr; // [M * 6]
    float*          h_topk_w       = nullptr; // [M * 6]
    uint16_t*       h_x_moe_bf16   = nullptr; // [M * 5120]
    uint8_t*        h_radix_stage  = nullptr; // [8 MiB] pinned Radix DMA buffer 0 on tp=0
    uint8_t*        h_radix_stage2 = nullptr; // [8 MiB] pinned Radix DMA buffer 1 on tp=0
    Mi50RoutedPair* h_routed_pairs    = nullptr; // [M * 6] pinned routed pairs on tp=0
    int32_t*        h_active_exp      = nullptr; // [256] pinned active experts on tp=0
    int32_t*        h_csr_offsets     = nullptr; // [257] pinned CSR offsets on tp=0
    int32_t*        h_sub_csr_off     = nullptr; // [257] per-rank pinned sub-slice CSR offsets
    Mi50RoutedPair* h_tp3_hlut3_pairs = nullptr; // [M * 6] dedicated pinned TP3 HLUT3 pairs on tp=0
    int32_t*        h_tp3_active_exp  = nullptr; // [256] dedicated pinned TP3 HLUT3 active experts on tp=0
    int32_t*        h_tp3_csr_offsets = nullptr; // [257] dedicated pinned TP3 HLUT3 CSR offsets on tp=0

    inline uint32_t* hc_wg_sync_ptr() const noexcept {
        return d_conf_out_f32 ? reinterpret_cast<uint32_t*>(d_conf_out_f32 + 32) : nullptr;
    }
};

static bool dsv41_detect_p150_bar0_zeroed(std::string* out_bdf = nullptr) {
    static constexpr const char* kP150Bdfs[] = {
        "0000:01:00.0", "0000:41:00.0", "0000:42:00.0", "0000:43:00.0"
    };
    for (const char* bdf : kP150Bdfs) {
        std::ifstream f(std::string("/sys/bus/pci/devices/") + bdf + "/resource");
        if (!f.good()) continue;
        std::string line;
        if (std::getline(f, line)) {
            if (line.rfind("0x0000000000000000 0x0000000000000000", 0) == 0) {
                if (out_bdf) *out_bdf = bdf;
                return true;
            }
        }
    }
    return false;
}

static void dsv41_wait_p150_resp_or_throw(
    const Dsv41P150ShmChannel* shm,
    uint32_t expected_seq,
    uint64_t timeout_ms,
    const char* site)
{
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0u;
    while (shm->resp_seq.load(std::memory_order_acquire) != expected_seq) {
        dsv41_cpu_relax();
        if ((++spins & 0xFFu) == 0u) {
            const uint64_t elapsed_ms = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count());
            if (elapsed_ms >= timeout_ms) {
                std::string zero_bdf;
                const bool bar0_zero = dsv41_detect_p150_bar0_zeroed(&zero_bdf);
                throw std::runtime_error(
                    std::string("[P150-WATCHDOG] ") + site + " timed out after " +
                    std::to_string(elapsed_ms) + " ms waiting for seq=" + std::to_string(expected_seq) +
                    " (resp_seq=" + std::to_string(shm->resp_seq.load(std::memory_order_acquire)) +
                    (bar0_zero
                         ? (", BAR0_ZEROED on " + zero_bdf + ", err=-7102")
                         : ", err=-7101") + ")");
            }
        }
    }
}

}  // namespace
struct Dsv41Runtime::Impl {
    Impl() {
        for (int l = 0; l < kNumLayers; ++l) {
            for (int e = 0; e < kBackboneExperts; ++e) {
                host_expert_inv_perm[size_t(l)][size_t(e)] = static_cast<uint16_t>(e);
            }
        }
    }

    int max_seq_len = 524288;
    bool p2p_enabled = false;
    uint32_t ar_ping = 0u;
    std::array<TpRankContext, kTpSize> ctx;
    Dsv41EngramEngine engram_cpu;
    Dsv41P150ShmMapping p150_shm;
    bool p150_shm_pinned = false;
    Dsv41P150ShmChannel* d_p150_shm_ptr = nullptr;
    std::array<uint16_t*, kTpSize> d_p150_shm_y_out_bf16{nullptr, nullptr, nullptr};
    std::array<const uint32_t*, kTpSize> d_p150_resp_seq{nullptr, nullptr, nullptr};
    std::array<std::array<uint16_t*, DSV41_P150_FAST_RING_SLOTS>, kTpSize> d_p150_fast_y_out_bf16{};
    uint32_t p150_seq_counter = 0u;
    HostRingAllReduceSlot* h_ar_ring = nullptr;
    uint64_t host_ar_seq = 0u;
    Dsv41GpuStageRtc* h_stage_rtc = nullptr;
    Dsv41GpuStageRtc* d_stage_rtc = nullptr;
    double inv_rtc_ticks_per_ms = 1.0 / 25000.0;
    bool dual_stream_overlap = true;
    bool fused_mhc_norm = true;
    bool fused_dspark_epilogue = true;
    int prefill_superchunk_m = 2048;
    bool rtc_active_in_chunk = false;
    Dsv41TreeWidthMode tree_width_mode = Dsv41TreeWidthMode::Auto;
    int tree16_max_context = Dsv41AdaptiveTreeWidthController::kAutoTree16MaxContext;
    bool tree_static_m8 = false;
    int tree_dyn8_max_depth = 5;
    bool csa2_shared_tree8 = true;
    std::string expert_perm_overlay_path;
    bool expert_perm_disabled = false;
    bool expert_perm_active = false;
    std::array<std::array<uint16_t, kBackboneExperts>, kNumLayers> host_expert_inv_perm{};
    std::string mi50_packed_root_saved;
    std::string rarebal_overlay_path_saved;

    // Stage G.1 / Wave 12 Stage H2 E8-RANS4 state
    std::string e8_rans4_overlay_path;
    std::string experts_e8_rans4_dir;
    E8Rans4HeadOverlayGpu e8_rans4_head_gpu;
    std::atomic<uint64_t> e8_rans4_live_calls{0ULL};
    uint32_t e8_rans4_tensors_active = 0u;
    uint32_t bf16_spine_tensors = 0u;
    uint32_t hlut4_tensors_loaded = 0u;
    uint32_t wht128_tensors_loaded = 0u;
    bool e8_rans4_active = false;
    bool e8_rans4_moe_layers_all = false;

    // Wave 11 100% Uniform WHT128-HLUT4 5-Tier Heterogeneous State (5x MI50 + 3x P150A + 26-core DDR4 AVX2)
    std::string experts_hlut4_dir;
    std::string router_perm_bin_path;
    int w11_tp3_cnt     = kTp3BackboneDefault;
    int w11_dev3_cnt    = kDev3BackboneDefault;
    int w11_dev4_cnt    = kDev4BackboneDefault;
    int w11_p150_cnt    = kP150BackboneDefault;
    int w11_p150_decode_cnt = 0;
    int w11_ddr4_cnt    = kDdr4BackboneDefault;
    int w11_ddr4_threads = Dsv41Ddr4ColdEngine::kDefaultThreads;
    int eff_p150_decode_cnt() const noexcept {
        return (w11_p150_decode_cnt > 0 && w11_p150_decode_cnt <= w11_p150_cnt)
            ? w11_p150_decode_cnt : w11_p150_cnt;
    }

    // Split-SRAM Stage I: Lazily allocated pinned DDR4 wave buffers for K=2..4 layer-major encoder coalescing (0 B extra HBM2!)
    struct PrefillWaveBuffers {
        static constexpr int kMaxWaveK = 4;
        static constexpr int kMaxWaveM = kMaxWaveK * kMaxChunkM; // 8,192
        bool ready = false;
        uint16_t* h_h[kMaxWaveK]{};            // [2048, 4, 5120] BF16 per chunk
        float*    h_pre_mix[kMaxWaveK]{};      // [2048, 4] F32
        float*    h_post_mix[kMaxWaveK]{};     // [2048, 4] F32
        float*    h_comb_mix[kMaxWaveK]{};     // [2048, 4, 4] F32
        int32_t*  h_comp_topk[kMaxWaveK]{};    // [2048, 512] I32
        uint16_t* h_x_moe_bf16 = nullptr;      // [8192, 5120] BF16 (portable mapped)
        float*    h_gpu_out_f32[5]{};          // 5 x [8192, 5120] F32 (portable mapped, disjoint per GPU!)
        float*    h_ddr4_out_f32 = nullptr;    // [8192, 5120] F32 (portable mapped)
        uint16_t* h_p150_out_bf16 = nullptr;   // [8192, 5120] BF16 (portable mapped)
        std::vector<int32_t> h_topk_ids;       // [8192, 6]
        std::vector<float>   h_topk_w;         // [8192, 6]

        void ensure_allocated() {
            if (ready) return;
            DSV41_HIP_CHECK(hipSetDevice(0));
            constexpr unsigned kMapFlags = hipHostMallocPortable | hipHostMallocMapped;
            auto alloc_p = [&](size_t bytes) -> void* {
                void* p = nullptr;
                DSV41_HIP_CHECK(hipHostMalloc(&p, bytes, kMapFlags));
                return p;
            };
            for (int k = 0; k < kMaxWaveK; ++k) {
                h_h[k]         = static_cast<uint16_t*>(alloc_p(size_t(kMaxChunkM) * kHcMult * kDim * sizeof(uint16_t)));
                h_pre_mix[k]   = static_cast<float*>(alloc_p(size_t(kMaxChunkM) * kHcMult * sizeof(float)));
                h_post_mix[k]  = static_cast<float*>(alloc_p(size_t(kMaxChunkM) * kHcMult * sizeof(float)));
                h_comb_mix[k]  = static_cast<float*>(alloc_p(size_t(kMaxChunkM) * kHcMult * kHcMult * sizeof(float)));
                h_comp_topk[k] = static_cast<int32_t*>(alloc_p(size_t(kMaxChunkM) * kIndexTopk * sizeof(int32_t)));
            }
            h_x_moe_bf16   = static_cast<uint16_t*>(alloc_p(size_t(kMaxWaveM) * kDim * sizeof(uint16_t)));
            for (int g = 0; g < 5; ++g) {
                h_gpu_out_f32[g] = static_cast<float*>(alloc_p(size_t(kMaxWaveM) * kDim * sizeof(float)));
            }
            h_ddr4_out_f32  = static_cast<float*>(alloc_p(size_t(kMaxWaveM) * kDim * sizeof(float)));
            h_p150_out_bf16 = static_cast<uint16_t*>(alloc_p(size_t(kMaxWaveM) * kDim * sizeof(uint16_t)));
            h_topk_ids.resize(size_t(kMaxWaveM) * size_t(kBackboneTopk), 0);
            h_topk_w.resize(size_t(kMaxWaveM) * size_t(kBackboneTopk), 0.0f);
            ready = true;
        }

        void free_all() noexcept {
            if (!ready) return;
            auto rel = [](auto*& p) { if (p) { (void)hipHostFree(p); p = nullptr; } };
            for (int k = 0; k < kMaxWaveK; ++k) {
                rel(h_h[k]); rel(h_pre_mix[k]); rel(h_post_mix[k]); rel(h_comb_mix[k]); rel(h_comp_topk[k]);
            }
            rel(h_x_moe_bf16);
            for (int g = 0; g < 5; ++g) rel(h_gpu_out_f32[g]);
            rel(h_ddr4_out_f32);
            rel(h_p150_out_bf16);
            h_topk_ids.clear();
            h_topk_w.clear();
            ready = false;
        }
    };
    PrefillWaveBuffers wave_bufs;
    int hlut3_dev3_id   = 3;
    int hlut3_dev4_id   = 4;
    bool dev4_mtp_planned = true;

    Hlut4OffloadEngine  dev3_engine;
    Hlut4OffloadEngine  dev4_engine;
    Dsv41Ddr4ColdEngine ddr4_engine;
    Dsv41Ddr4FastSlot*  h_ddr4_fast_ring = nullptr;
    float*              h_ddr4_prefill_y_f32 = nullptr;
    uint16_t*           h_ddr4_prefill_y_bf16 = nullptr;

    std::array<std::array<uint16_t, kBackboneExperts>, kNumLayers> w11_rank_to_raw{};
    std::array<std::array<uint16_t, kBackboneExperts>, kNumLayers> w11_raw_to_rank{};
    std::vector<Mi50RoutedPair> dev3_hlut4_pairs_buf;
    std::vector<Mi50RoutedPair> dev4_hlut4_pairs_buf;
    std::vector<Dsv41Ddr4ColdRoute> ddr4_routes_buf;

    // Pass-2 Router Frequency Profiling Hook (--dump-router-stats) + Pass-3 knobs
    bool collect_router_stats = false;
    bool use_ik_sub_aabb = true;
    float draft_cold_coalesce_thresh = 0.0f;
    bool ced_prefill_exact = false;
    std::string router_stats_json_path;
    std::string router_stats_perm_bin_path;
    std::array<std::array<std::atomic<uint64_t>, kBackboneExperts>, kNumLayers> router_hit_hist{};

    // Coherent mapped pinned DDR4 Markov embedding [129280, 256] BF16 (63.1 MiB in DDR4 -> 0 B HBM2!) + GPU DSpark slot
    uint16_t* h_markov_embed_mapped = nullptr;
    DsparkGpuSampleSlot* h_dspark_ctrl = nullptr;
    uint64_t dspark_sample_seq = 0u;
    std::vector<uint16_t> markov_embed_host_bf16;
    std::mutex markov_host_mtx;

    // Prefix Reuse Hierarchy (Wave 8.2 DeepInfer Pure-Block Layout):
    //   Tier 0: Resident GPU KV [0..cached_tokens.size()) (0.0 ms exact continuation)
    //   Tier 1: In-RAM 20-Layer EncoderStateBlock (20 x 134 x 528 B ~= 1.35 MiB/slot, 0 decoder SWA cached)
    //   Tier 2: DDR4 RadixBlockCache + Pure-Block NVMe CSA2 KV (.kvblk @ 890 B/tok, 0 B SWA on disk)
    //           with KEEP_TOKENS = 140 + 128-token Encoder SWA Bounded Replay
    std::vector<int32_t> cached_tokens;
    std::vector<uint64_t> cached_block_salts;
    Dsv41VitEngine vit_engine;
    int win_valid_from_20_39 = 0;
    bool mtp_window_seeded = false;
    int exported_radix_blocks = 0;
    RadixKey128 model_overlay_uuid{1ULL, 0ULL};
    RadixKey128 exported_radix_key{1ULL, 0ULL};

    inline RadixKey128 root_radix_key() const noexcept {
        return RadixKey128{
            model_overlay_uuid.lo ^ nvme_store.ontology_digest_lo(),
            model_overlay_uuid.hi ^ nvme_store.ontology_digest_hi()
        };
    }
    inline uint64_t get_cached_blk_salt(int b) const noexcept {
        return (b >= 0 && static_cast<size_t>(b) < cached_block_salts.size())
            ? cached_block_salts[static_cast<size_t>(b)]
            : 0ULL;
    }

    // Wave 13 / Stage I-M4 (CA-21D): bind the CA-21C 15.00 MiB P150A L1 KDL EST reserve to the live
    // KdlEstEntry table and select v3 superpage sidecars vs the --kvblk-v2 fallback.
    // Caller must hold kdl_est_mtx.
    stage_i_m4::KdlEstSync& kdl_est_locked() {
        if (!kdl_est_sync) kdl_est_sync = std::make_unique<stage_i_m4::KdlEstSync>();
        return *kdl_est_sync;
    }

    void kdl_est_bind_reserve() {
        const bool v3 = !dsv41_kvblk_v2_forced();
        kvblk_v3_enabled.store(v3, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(kdl_est_mtx);
        (void)kdl_est_locked();
        nvme_store.set_kvblk_v3_enabled(v3);
    }

    // Export the live KDL EST FP16 beta log-bias for layer `l` to all 3 rank device buffers and
    // return the 32-bit FLAG_TAINTED page mask. `out_beta_ready` is false (nullptr passed to the
    // MI50 scorers => baseline null path) while the EST is inactive or --kvblk-v2 is in force.
    uint32_t export_kdl_est_beta_to_gpu(int l, int T_comp, bool& out_beta_ready) {
        out_beta_ready = false;
        if (!kvblk_v3_enabled.load(std::memory_order_relaxed)) return 0u;
        const int n_pages = std::min<int>(16384, std::max<int>(1, (T_comp + 127) / 128));
        uint32_t taint_mask = 0u;
        {
            std::lock_guard<std::mutex> lk(kdl_est_mtx);
            if (!kdl_est_sync || !kdl_est_sync->active()) return 0u;
            h_kdl_est_beta_f16.resize(static_cast<size_t>(n_pages));
            kdl_est_sync->export_beta_and_taint_f16(
                h_kdl_est_beta_f16.data(), static_cast<size_t>(n_pages),
                static_cast<uint32_t>(std::clamp(l, 0, 39)), 0u, taint_mask);
        }
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            if (ctx[tp].d_ik_est_beta_f16 == nullptr) continue;
            DSV41_HIP_CHECK(hipMemcpyAsync(
                ctx[tp].d_ik_est_beta_f16, h_kdl_est_beta_f16.data(),
                static_cast<size_t>(n_pages) * sizeof(uint16_t),
                hipMemcpyHostToDevice, ctx[tp].stream));
        }
        out_beta_ready = true;
        return taint_mask;
    }

    std::unordered_map<RadixKey128, std::shared_ptr<EncoderStateBlock>, RadixKeyHash> encoder_state_map;
    std::deque<RadixKey128> encoder_state_fifo;
    std::shared_ptr<EncoderStateBlock> pending_enc_state;
    std::unordered_map<RadixKey128, std::shared_ptr<RadixBlockEntry>, RadixKeyHash> radix_map;
    std::deque<RadixKey128> radix_fifo;
    Dsv41NvmeKvStore nvme_store;

    // Wave 13 / Stage I-M4 (CA-21D): live P150A L1 KDL EST table (15,728,640 B reserve bound on the
    // heap), 8,192 B v3 superpage sidecars, and the v3 / --kvblk-v2 mode switch.
    std::unique_ptr<stage_i_m4::KdlEstSync> kdl_est_sync;
    std::mutex kdl_est_mtx;
    std::atomic<bool> kvblk_v3_enabled{false};
    std::atomic<uint64_t> kdl_est_generation{0ULL};
    std::vector<uint16_t> h_kdl_est_beta_f16;

    // Async POSIX NVMe Pure-Block CSA2 (.kvblk) writer thread (0 B SWA on disk!)
    std::mutex nvme_mtx;
    std::condition_variable nvme_cv;
    std::condition_variable nvme_drained_cv;
    std::deque<std::shared_ptr<RadixBlockEntry>> nvme_write_queue;
    std::vector<RadixKey128> nvme_touch_queue;
    bool nvme_writing_active = false;
    bool stop_workers = false;
    std::thread nvme_writer_thread;

    // Async Engram CPU gather + H2D prefetch worker thread (monotonic seq + early anchor row-0 + 0 B-VRAM chunk c+1 double-buffer!)
    struct EngramJob {
        uint64_t seq = 0ULL;
        int slot = 0;
        int engram_idx = 0;
        int s_start = 0;
        int M = 0;
        int buf_idx = 0;
        int hash_ring_idx = 0;
        bool anchor_only = false;
        std::array<int64_t, 24> anchor_hashes{};
        bool has_image_mask = false;
        std::array<uint8_t, kMaxChunkM> image_mask{};
    };
    std::mutex eg_mtx;
    std::condition_variable eg_cv;
    std::condition_variable eg_done_cv;
    std::deque<EngramJob> eg_queue;
    uint64_t eg_next_seq[2]{0ULL, 0ULL};
    uint64_t eg_done_seq[2]{0ULL, 0ULL};
    uint64_t eg_wait_seq[2]{0ULL, 0ULL};
    uint64_t eg_anchor_seq[2]{0ULL, 0ULL};
    bool eg_prev_was_anchor[2]{false, false};
    int eg_host_ping = 0;
    bool eg_next_chunk_prefetched = false;
    int eg_prefetched_pos = -1;
    int eg_prefetched_m = 0;
    int engram_anchor_pos = -1;
    int32_t engram_anchor_tok = -1;
    std::thread eg_worker_thread;

    // Persistent async post-process(step N-1) worker thread overlapped with step N silicon!
    struct PostProcItem {
        int32_t tok_id = -1;
        size_t gen_len_after = 0;
    };
    std::mutex pp_mtx;
    std::condition_variable pp_cv;
    std::condition_variable pp_done_cv;
    std::deque<PostProcItem> pp_queue;
    const TokenStreamCallback* pp_active_cb = nullptr;
    bool pp_busy = false;
    bool pp_aborted = false;
    size_t pp_stop_gen_len = 0;
    std::thread postproc_worker_thread;

    // Wave 13 / Stage I-M1 (CA-21A) Continuous B=4..8 Decode Batching state.
    //   - batch_exec_mtx serializes all GPU-state mutations between the scheduler worker,
    //     manual begin/step/finish calls, and legacy generate().
    //   - batch_mtx guards only the ingress ticket queue + configuration.
    //   - batch_active_handles is owned exclusively by the scheduler worker thread.
    struct BatchQueuedRequest {
        std::shared_ptr<Dsv41BatchTicket> ticket;
        Dsv41BatchRequest request;
    };
    std::mutex batch_exec_mtx;
    std::mutex batch_mtx;
    std::condition_variable batch_cv;
    std::deque<BatchQueuedRequest> batch_queue;
    std::thread batch_worker_thread;
    bool batch_stop = false;
    std::atomic<bool> batch_worker_started{false};
    bool batch_runtime_ready = false;
    std::atomic<int> batch_b_max{4};
    std::atomic<bool> batch_allow_microspec2{true};
    std::uint64_t batch_next_ticket_id = 1ULL;
    std::uint64_t batch_next_request_id = 1ULL;
    batch::BatchArenaLeaseTable batch_lease_table{4};
    std::atomic<int> batch_active_slots{0};
    std::atomic<std::uint64_t> batch_coalesced_steps{0ULL};
    std::atomic<std::uint64_t> batch_width_sum{0ULL};
    std::atomic<std::uint64_t> batch_width_count{0ULL};
    std::atomic<int> batch_arena_cap_tok{262144};
    std::vector<Dsv41BatchSequenceHandle> batch_active_handles;
    // >= 0 selects d_win_kv_slot[slot][l] / d_comp_kv_state_slot[slot][r2] in forward_backbone_attention.
    int active_batch_slot = -1;
    // Per-row engram context for the M=1 batched 4-gram hash path (non-owning; valid during one forward).
    const std::vector<int32_t>* batch_current_history = nullptr;
    int32_t batch_current_tok = -1;
    const uint8_t* batch_current_img_mask = nullptr;
    // Non-owning pointer to the current row's 24 packer hashes (valid during one forward).
    const int64_t* batch_current_packer_hashes = nullptr;
    // True only for B_active > 1 coalesced ticks; B_active == 1 keeps the legacy engram hash path.
    bool batch_engram_use_packer = false;
    // Per-row isolated 4-gram packer hashes for B_active > 1 (24 int64 per active slot).
    std::vector<int64_t> batch_engram_packer_hashes;
    // CA-21A.1: per-row 48 exact engram hashes (24 L1 + 24 L14) for the batched M=B_active sweep.
    // Built in step_decode_coalesced_locked from the per-slot seq_cache tail (tables resident) or
    // the per-row 4-gram packer (tables absent) so row m sees only its own history.
    std::vector<int64_t> batch_row_hashes;

    // Last 256 weights of `confidence_head.proj.weight` [1, 5376] for exact 0-launch pool parent scoring!
    std::array<float, kMarkovRank> conf_proj_tail256_f32{};

    inline float dot_markov_conf_tail(int32_t tok_id) const noexcept {
        if (tok_id < 0 || size_t(tok_id) * kMarkovRank + kMarkovRank > markov_embed_host_bf16.size()) {
            return 0.0f;
        }
        const uint16_t* emb = markov_embed_host_bf16.data() + size_t(tok_id) * kMarkovRank;
        float acc = 0.0f;
        for (size_t j = 0; j < kMarkovRank; ++j) {
            const uint32_t u = uint32_t(emb[j]) << 16;
            float fv = 0.0f;
            std::memcpy(&fv, &u, sizeof(float));
            acc += conf_proj_tail256_f32[j] * fv;
        }
        return acc;
    }

    // Reusable host scratch buffers
    std::vector<int64_t> engram_hashes_buf;
    std::vector<int64_t> engram_hashes_ring[2];
    std::vector<int32_t> logical_topk_ids_buf;
    struct PendingMmCapture {
        std::vector<int32_t> raw_prompt_ids;
        std::vector<Dsv41ImageSource> images;
    };
    std::vector<PendingMmCapture> pending_mm_captures;
    std::vector<Mi50RoutedPair> mi50_pairs_buf;
    std::vector<Mi50RoutedPair> mi50_sorted_pairs_buf;
    std::vector<int32_t> mi50_active_exp_buf;
    std::vector<int32_t> mi50_csr_buf;
    bool rocblas_prefill_enabled  = true;
    int  rocblas_expert_thresh    = 8;   // Wave 11 Stage C: empirical optimum (854 ms vs 887 ms @ 16; tail_pairs <= 2400!)
    int  rocblas_hlut2_thresh     = 24;
    int  dense_hhhs_thresh_m      = 999999; // Empirical optimum: custom FP8+LUT beats unpack+HHHS on wqkv/wo_a/wo_b/sh_w13; override via DSV41_DENSE_HHHS_M
    float dspark_tree8_conf_thresh = kTree8Top1ConfThresh;
    int   dspark_chain_max_b       = kDSparkBlockSize;
    std::vector<RocblasPrefillEngine::ExpertBucketDesc> rb_buckets_buf;
    std::vector<float> host_full_logits;
    std::vector<double> host_tree_probs_f64;
    std::array<std::vector<float>, kDSparkBlockSize> draft_q_probs;
    std::array<float, kDSparkBlockSize> draft_q_selected{};
    std::array<bool, kDSparkBlockSize> draft_q_materialized{};
    std::vector<RadixKey128> gpu_slot_radix_keys;
    double accum_p150_dev_ms = 0.0;
    double accum_attn_ms = 0.0;
    double accum_hsi_ms = 0.0;
    double accum_hsi_gpu_ms = 0.0;
    double accum_mi50_moe_ms = 0.0;
    double accum_p150_wait_ms = 0.0;
    double accum_d34_wait_ms = 0.0;
    double accum_ddr4_wait_ms = 0.0;
    double accum_allreduce_ms = 0.0;
    double accum_engram_wait_ms = 0.0;
    double sub_att_qkv_ms = 0.0;
    double sub_att_sparse_ms = 0.0;
    double sub_att_wo_ms = 0.0;
    double sub_att_ar_ms = 0.0;
    double sub_moe_router_ms = 0.0;
    double sub_moe_sh_ms = 0.0;
    double sub_moe_hlut_ms = 0.0;
    double sub_moe_tp3_hlut2_ms = 0.0;
    double sub_moe_tp3_hlut3_ms = 0.0;
    double sub_moe_dev3_wait_ms = 0.0;
    double sub_moe_dev4_wait_ms = 0.0;
    double sub_moe_ddr4_wait_ms = 0.0;
    double sub_moe_ar_ms = 0.0;
    double sub_mhc_ms = 0.0;
    double sub_commit_ms = 0.0;
    uint64_t dev3_base_dispatches = 0;
    double dev3_base_busy_ms = 0.0;
    uint64_t dev4_base_dispatches = 0;
    double dev4_base_busy_ms = 0.0;
    bool sync_timers = false;
    struct PrefillXray {
        static constexpr int kMaxL = kNumLayers;
        static constexpr int kMarks = 11; // 0:l0 1:qkv 2:hsi 3:sp 4:wo_ar 5:sh 6:rb 7:tail 8:cold 9:off_fuse 10:ar
        bool initialized = false;
        bool active = false;
        int  stop_layer = 0;
        hipEvent_t ev[kMaxL][kMarks]{};
        hipEvent_t ev_tp_cold[3][kMaxL][2]{};
        hipEvent_t ev_tp_off[3][kMaxL][2]{};
        hipEvent_t res_sub_ev[7]{};
        bool res_sub_active = false;
        int  res_sub_tiles = 0;
        int  res_sub_pairs = 0;
        RocblasPrefillEngine::E8BatchXray rb_sub;
        double host_d3w_ms = 0.0;
        double host_d4w_ms = 0.0;
        double host_ddrw_ms = 0.0;
        double host_p150w_ms = 0.0;
        int sum_rb_e = 0;
        int sum_tail_e = 0;
        int sum_tail_p = 0;
        int sum_cold_e[5]{0, 0, 0, 0, 0};
        int sum_ddr4_p = 0;

        void ensure_init() {
            if (initialized) return;
            DSV41_HIP_CHECK(hipSetDevice(0));
            for (int l = 0; l < kMaxL; ++l) {
                for (int k = 0; k < kMarks; ++k) {
                    DSV41_HIP_CHECK(hipEventCreateWithFlags(&ev[l][k], hipEventDefault));
                }
            }
            for (int k = 0; k < 7; ++k) {
                DSV41_HIP_CHECK(hipEventCreateWithFlags(&res_sub_ev[k], hipEventDefault));
            }
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                for (int l = 0; l < kMaxL; ++l) {
                    for (int s = 0; s < 2; ++s) {
                        DSV41_HIP_CHECK(hipEventCreateWithFlags(&ev_tp_cold[tp][l][s], hipEventDefault));
                        DSV41_HIP_CHECK(hipEventCreateWithFlags(&ev_tp_off[tp][l][s], hipEventDefault));
                    }
                }
            }
            DSV41_HIP_CHECK(hipSetDevice(0));
            initialized = true;
        }
        void destroy() {
            rb_sub.destroy(0);
            if (!initialized) return;
            for (int tp = 0; tp < 3; ++tp) {
                (void)hipSetDevice(tp);
                for (int l = 0; l < kMaxL; ++l) {
                    for (int s = 0; s < 2; ++s) {
                        if (ev_tp_cold[tp][l][s] != nullptr) { (void)hipEventDestroy(ev_tp_cold[tp][l][s]); ev_tp_cold[tp][l][s] = nullptr; }
                        if (ev_tp_off[tp][l][s]  != nullptr) { (void)hipEventDestroy(ev_tp_off[tp][l][s]);  ev_tp_off[tp][l][s]  = nullptr; }
                    }
                }
            }
            (void)hipSetDevice(0);
            for (int k = 0; k < 7; ++k) {
                if (res_sub_ev[k] != nullptr) { (void)hipEventDestroy(res_sub_ev[k]); res_sub_ev[k] = nullptr; }
            }
            for (int l = 0; l < kMaxL; ++l) {
                for (int k = 0; k < kMarks; ++k) {
                    if (ev[l][k] != nullptr) {
                        (void)hipEventDestroy(ev[l][k]);
                        ev[l][k] = nullptr;
                    }
                }
            }
            initialized = false;
        }
        void begin_chunk(int layers) {
            ensure_init();
            active = true;
            res_sub_active = false;
            res_sub_tiles = 0;
            res_sub_pairs = 0;
            stop_layer = std::min(layers, kMaxL);
            host_d3w_ms = host_d4w_ms = host_ddrw_ms = host_p150w_ms = 0.0;
            sum_rb_e = sum_tail_e = sum_tail_p = sum_ddr4_p = 0;
            for (int g = 0; g < 5; ++g) sum_cold_e[g] = 0;
        }
        void mark(int l, int k, hipStream_t stream0) {
            if (!active || l < 0 || l >= stop_layer || k < 0 || k >= kMarks) return;
            DSV41_HIP_CHECK(hipSetDevice(0));
            DSV41_HIP_CHECK(hipEventRecord(ev[l][k], stream0));
        }
        void mark_tp_cold(int tp, int l, int slot, hipStream_t st) {
            if (!active || tp < 0 || tp >= 3 || l < 0 || l >= stop_layer) return;
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipEventRecord(ev_tp_cold[tp][l][slot], st));
        }
        void mark_tp_off(int tp, int l, int slot, hipStream_t st) {
            if (!active || tp < 0 || tp >= 3 || l < 0 || l >= stop_layer) return;
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipEventRecord(ev_tp_off[tp][l][slot], st));
        }
        void finish_and_print(const char* mode, int M) {
            if (!active) return;
            active = false;
            double seg[10]{};
            double cold_tp[3]{0.0, 0.0, 0.0};
            double off_tp[3]{0.0, 0.0, 0.0};
            for (int l = 0; l < stop_layer; ++l) {
                for (int k = 0; k < 10; ++k) {
                    float dt = 0.0f;
                    if (hipEventElapsedTime(&dt, ev[l][k], ev[l][k + 1]) == hipSuccess && dt > 0.0f) {
                        seg[k] += double(dt);
                    }
                }
                for (int tp = 0; tp < 3; ++tp) {
                    float dc = 0.0f, dof = 0.0f;
                    if (hipEventElapsedTime(&dc, ev_tp_cold[tp][l][0], ev_tp_cold[tp][l][1]) == hipSuccess && dc > 0.0f) {
                        cold_tp[tp] += double(dc);
                    }
                    if (hipEventElapsedTime(&dof, ev_tp_off[tp][l][0], ev_tp_off[tp][l][1]) == hipSuccess && dof > 0.0f) {
                        off_tp[tp] += double(dof);
                    }
                }
            }
            const double attn_tot = seg[0] + seg[1] + seg[2] + seg[3];
            std::printf(
                "[PREFILL-XRAY] DETAIL mode=%s M=%d L=%d | attn=%.1f(qkv=%.1f hsi=%.1f sp=%.1f wo=%.1f) sh=%.1f tp3_rb=%.1f tp3_tail=%.1f tp3_cold=%.1f(%.1f/%.1f/%.1f) off_fuse=%.1f(%.1f/%.1f/%.1f) ar=%.1f | host_wait(d3=%.1f d4=%.1f ddr4=%.1f p150=%.1f) | rb_e=%d tail_e=%d tail_p=%d cold_e=%d/%d/%d/%d/%d ddr4_p=%d\n",
                mode, M, stop_layer,
                attn_tot, seg[0], seg[1], seg[2], seg[3],
                seg[4], seg[5], seg[6], seg[7], cold_tp[0], cold_tp[1], cold_tp[2],
                seg[8], off_tp[0], off_tp[1], off_tp[2], seg[9],
                host_d3w_ms, host_d4w_ms, host_ddrw_ms, host_p150w_ms,
                sum_rb_e, sum_tail_e, sum_tail_p,
                sum_cold_e[0], sum_cold_e[1], sum_cold_e[2], sum_cold_e[3], sum_cold_e[4],
                sum_ddr4_p);
            if (res_sub_active) {
                res_sub_active = false;
                double rs[6]{};
                for (int k = 0; k < 6; ++k) {
                    float dt = 0.0f;
                    if (hipEventElapsedTime(&dt, res_sub_ev[k], res_sub_ev[k + 1]) == hipSuccess && dt > 0.0f) {
                        rs[k] = double(dt);
                    }
                }
                const double rtot = rs[0] + rs[1] + rs[2] + rs[3] + rs[4] + rs[5];
                std::printf(
                    "[PREFILL-XRAY] RES_SUB L=2 tiles=%d pairs=%d tot=%.2f ms | xa=%.2f gu=%.2f swiglu=%.2f zb=%.2f dn=%.2f red=%.2f\n",
                    res_sub_tiles, res_sub_pairs, rtot, rs[0], rs[1], rs[2], rs[3], rs[4], rs[5]);
            } else {
                rb_sub.finish_and_print(2);
            }
            std::fflush(stdout);
        }
    };
    PrefillXray prefill_xray;
    struct PreRopeSlotCapture {
        std::vector<uint16_t> lat[3][4];
        std::vector<uint16_t> idxk[3][4];
    };
    PreRopeSlotCapture* pre_rope_cap = nullptr;
    std::unique_ptr<SafetensorsMmap> rarebal_overlay_mmap;
    std::atomic<int> rarebal_mi50_patched_slots{0};
    std::unique_ptr<RarebalLiveCollector> rarebal_collector;

    struct DiagM512Row {
        int chunk = 0;
        int layer = 0;
        uint64_t h_after_eg   = 0;
        uint64_t h_after_attn = 0;
        uint64_t h_d3         = 0;
        uint64_t h_d4         = 0;
        uint64_t h_p150       = 0;
        uint64_t h_ddr4       = 0;
        uint64_t h_tp0_moe    = 0;
        uint64_t h_after_moe  = 0;
    };
    std::vector<DiagM512Row>* diag_m512_log = nullptr;
    int diag_m512_chunk_id = 0;
    std::array<std::vector<float>, 4>* capture_upper_l36_39 = nullptr;

    static uint64_t fnv1a_bytes(const void* ptr, size_t nbytes) {
        if (!ptr || nbytes == 0) return 0ULL;
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < nbytes; ++i) {
            h ^= uint64_t(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    uint64_t hash_gpu_buf(int tp, const void* d_ptr, size_t nbytes) {
        if (!d_ptr || nbytes == 0) return 0ULL;
        DSV41_HIP_CHECK(hipSetDevice(tp));
        DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
        std::vector<uint8_t> tmp(nbytes);
        DSV41_HIP_CHECK(hipMemcpy(tmp.data(), d_ptr, nbytes, hipMemcpyDeviceToHost));
        return fnv1a_bytes(tmp.data(), nbytes);
    }

    void reset_stage_timers() {
        accum_p150_dev_ms = 0.0;
        accum_attn_ms = 0.0;
        accum_hsi_ms = 0.0;
        accum_hsi_gpu_ms = 0.0;
        accum_mi50_moe_ms = 0.0;
        accum_p150_wait_ms = 0.0;
        accum_d34_wait_ms = 0.0;
        accum_ddr4_wait_ms = 0.0;
        accum_allreduce_ms = 0.0;
        accum_engram_wait_ms = 0.0;
        sub_att_qkv_ms = 0.0;
        sub_att_sparse_ms = 0.0;
        sub_att_wo_ms = 0.0;
        sub_att_ar_ms = 0.0;
        sub_moe_router_ms = 0.0;
        sub_moe_sh_ms = 0.0;
        sub_moe_hlut_ms = 0.0;
        sub_moe_tp3_hlut2_ms = 0.0;
        sub_moe_tp3_hlut3_ms = 0.0;
        sub_moe_dev3_wait_ms = 0.0;
        sub_moe_dev4_wait_ms = 0.0;
        sub_moe_ddr4_wait_ms = 0.0;
        sub_moe_ar_ms = 0.0;
        sub_mhc_ms = 0.0;
        sub_commit_ms = 0.0;
        dev3_base_dispatches = dev3_engine.dispatches();
        dev3_base_busy_ms = dev3_engine.busy_ms();
        dev4_base_dispatches = dev4_engine.dispatches();
        dev4_base_busy_ms = dev4_engine.busy_ms();
    }

    inline void sync_tp0_if_profiling() {
        if (sync_timers) {
            DSV41_HIP_CHECK(hipSetDevice(0));
            DSV41_HIP_CHECK(hipStreamSynchronize(ctx[0].stream));
        }
    }

    ~Impl() {
        // Wave 13 / Stage I-M1 (CA-21A): stop and join the continuous-batch scheduler worker
        // before any GPU state or device allocations are torn down.
        {
            std::lock_guard<std::mutex> lk(batch_mtx);
            batch_stop = true;
        }
        batch_cv.notify_all();
        if (batch_worker_thread.joinable()) batch_worker_thread.join();
        {
            std::lock_guard<std::mutex> lk1(nvme_mtx);
            std::lock_guard<std::mutex> lk2(eg_mtx);
            std::lock_guard<std::mutex> lk3(pp_mtx);
            stop_workers = true;
        }
        nvme_cv.notify_all();
        eg_cv.notify_all();
        pp_cv.notify_all();
        if (nvme_writer_thread.joinable()) nvme_writer_thread.join();
        if (eg_worker_thread.joinable()) eg_worker_thread.join();
        if (postproc_worker_thread.joinable()) postproc_worker_thread.join();
        ddr4_engine.detach_fast_ring();
        dev3_engine.shutdown();
        dev4_engine.shutdown();
        Hlut4OffloadEngine::unregister_ddr4_e8_arenas(ddr4_engine);
        ddr4_engine.shutdown();
        prefill_xray.destroy();
        (void)hipSetDevice(0);
        for (int tp = 0; tp < 3; ++tp) {
            for (int blk = 0; blk < kTotalBlocks; ++blk) {
                if (ctx[tp].blocks[blk].e8_rans4_gpu.active) {
                    free_e8_rans4_layer_gpu(ctx[tp].blocks[blk].e8_rans4_gpu, tp);
                }
            }
        }
        free_e8_rans4_head_overlay(e8_rans4_head_gpu);
        if (h_ddr4_fast_ring) {
            (void)hipHostFree(h_ddr4_fast_ring);
            h_ddr4_fast_ring = nullptr;
        }
        if (h_ddr4_prefill_y_f32) {
            (void)hipHostFree(h_ddr4_prefill_y_f32);
            h_ddr4_prefill_y_f32 = nullptr;
        }
        if (h_ddr4_prefill_y_bf16) {
            (void)hipHostFree(h_ddr4_prefill_y_bf16);
            h_ddr4_prefill_y_bf16 = nullptr;
        }
        wave_bufs.free_all();

        for (int tp = 0; tp < kTpSize; ++tp) {
            (void)hipSetDevice(tp);
            ctx[tp].rb_prefill.shutdown();
            if (ctx[tp].h_dpm_flag)    *ctx[tp].h_dpm_flag = 0u;
            if (ctx[tp].keep_warm_stream) (void)hipStreamSynchronize(ctx[tp].keep_warm_stream);
            if (ctx[tp].stream)        (void)hipStreamSynchronize(ctx[tp].stream);
            if (ctx[tp].router_stream) (void)hipStreamSynchronize(ctx[tp].router_stream);
            if (ctx[tp].engram_stream) (void)hipStreamSynchronize(ctx[tp].engram_stream);
            if (ctx[tp].cold_h2d_stream) {
                (void)hipStreamSynchronize(ctx[tp].cold_h2d_stream);
                (void)hipStreamDestroy(ctx[tp].cold_h2d_stream);
                ctx[tp].cold_h2d_stream = nullptr;
            }
            for (int s = 0; s < 2; ++s) {
                if (ctx[tp].ev_cold_h2d[s])  { (void)hipEventDestroy(ctx[tp].ev_cold_h2d[s]);  ctx[tp].ev_cold_h2d[s] = nullptr; }
                if (ctx[tp].ev_cold_comp[s]) { (void)hipEventDestroy(ctx[tp].ev_cold_comp[s]); ctx[tp].ev_cold_comp[s] = nullptr; }
            }
            if (ctx[tp].ev_ready)       (void)hipEventDestroy(ctx[tp].ev_ready);
            if (ctx[tp].ev_done)        (void)hipEventDestroy(ctx[tp].ev_done);
            if (ctx[tp].ev_x_ready)          (void)hipEventDestroy(ctx[tp].ev_x_ready);
            if (ctx[tp].ev_router_gemm_done) (void)hipEventDestroy(ctx[tp].ev_router_gemm_done);
            if (ctx[tp].ev_router_done)      (void)hipEventDestroy(ctx[tp].ev_router_done);
            if (ctx[tp].ev_offload_consumed) (void)hipEventDestroy(ctx[tp].ev_offload_consumed);
            for (int l = 0; l < kNumLayers; ++l) {
                if (ctx[tp].ev_router_done_ring[l]) (void)hipEventDestroy(ctx[tp].ev_router_done_ring[l]);
                if (ctx[tp].ev_p150_armed_ring[l])  (void)hipEventDestroy(ctx[tp].ev_p150_armed_ring[l]);
            }
            for (int b = 0; b < kTotalBlocks; ++b) {
                if (ctx[tp].ev_dev3_armed_ring[b])  (void)hipEventDestroy(ctx[tp].ev_dev3_armed_ring[b]);
            }
            for (int s = 0; s < 2; ++s) {
                if (ctx[tp].ev_engram_ready[s])    (void)hipEventDestroy(ctx[tp].ev_engram_ready[s]);
                if (ctx[tp].ev_engram_consumed[s]) (void)hipEventDestroy(ctx[tp].ev_engram_consumed[s]);
                for (int b = 0; b < 2; ++b) {
                    if (ctx[tp].ev_engram_h2d_done[s][b]) (void)hipEventDestroy(ctx[tp].ev_engram_h2d_done[s][b]);
                }
                if (ctx[tp].ev_radix_stage[s])     (void)hipEventDestroy(ctx[tp].ev_radix_stage[s]);
            }
            for (int s = 0; s < 4; ++s) {
                if (ctx[tp].ev_ar_pushed[s])   (void)hipEventDestroy(ctx[tp].ev_ar_pushed[s]);
                if (ctx[tp].ev_ar_consumed[s]) (void)hipEventDestroy(ctx[tp].ev_ar_consumed[s]);
            }
            if (ctx[tp].keep_warm_stream) (void)hipStreamDestroy(ctx[tp].keep_warm_stream);
            if (ctx[tp].router_stream) (void)hipStreamDestroy(ctx[tp].router_stream);
            if (ctx[tp].engram_stream) (void)hipStreamDestroy(ctx[tp].engram_stream);
            if (ctx[tp].stream)        (void)hipStreamDestroy(ctx[tp].stream);
            // Stage I-M1 bank slabs (d_win_kv_bank_slab, d_comp_kv_state_bank_slab) and
            // d_batch_slot_desc were allocated through alloc_gpu_buf and are freed by this loop.
            for (void* p : ctx[tp].device_allocs) {
                if (p) (void)hipFree(p);
            }
            for (void* p : ctx[tp].host_allocs) {
                if (p) (void)hipHostFree(p);
            }
        }
        if (p150_shm_pinned && p150_shm.ptr) {
            d_p150_shm_ptr = nullptr;
            d_p150_shm_y_out_bf16.fill(nullptr);
            d_p150_resp_seq.fill(nullptr);
            for (auto& arr : d_p150_fast_y_out_bf16) arr.fill(nullptr);
            (void)hipHostUnregister(p150_shm.ptr);
            p150_shm_pinned = false;
        }
        if (h_stage_rtc) {
            (void)hipHostFree(h_stage_rtc);
            h_stage_rtc = nullptr;
            d_stage_rtc = nullptr;
        }
        if (h_dspark_ctrl) {
            (void)hipHostFree(h_dspark_ctrl);
            h_dspark_ctrl = nullptr;
        }
        if (h_markov_embed_mapped) {
            (void)hipHostFree(h_markov_embed_mapped);
            h_markov_embed_mapped = nullptr;
        }
        if (h_ar_ring) {
            (void)hipHostFree(h_ar_ring);
            h_ar_ring = nullptr;
        }
    }

    void start_background_workers() {
        nvme_writer_thread = std::thread([this]() {
            while (true) {
                std::shared_ptr<RadixBlockEntry> blk_item;
                std::vector<RadixKey128> touch_items;
                {
                    std::unique_lock<std::mutex> lk(nvme_mtx);
                    nvme_cv.wait(lk, [&]() {
                        return stop_workers || !nvme_write_queue.empty() || !nvme_touch_queue.empty();
                    });
                    if (stop_workers && nvme_write_queue.empty() && nvme_touch_queue.empty()) break;
                    if (!nvme_write_queue.empty()) {
                        blk_item = std::move(nvme_write_queue.front());
                        nvme_write_queue.pop_front();
                    } else if (!nvme_touch_queue.empty()) {
                        touch_items.swap(nvme_touch_queue);
                    }
                    nvme_writing_active = true;
                }
                if (blk_item && nvme_store.enabled()) {
                    (void)nvme_store.write_block_atomic(*blk_item, model_overlay_uuid);
                    // Wave 13 / Stage I-M4 (CA-21D): emit the two 8,192 B "KVBLKV03" Box3D(b, l, a) superpages
                    // for this 128-token block (one per 64-token half) and sync the live P150A L1 KDL EST.
                    // Superpages are sealed immutable 0444 prefix cells (FLAG_ANCHOR | FLAG_IMMUTABLE0444);
                    // sync consumes them by const reference, so 0 B of the immutable prefix is mutated.
                    if (kvblk_v3_enabled.load(std::memory_order_relaxed) && nvme_store.kvblk_v3_enabled()) {
                        for (uint32_t half = 0u; half < 2u; ++half) {
                            stage_i_m4::Dsv41KvblkV3Superpage sp{};
                            Dsv41NvmeKvStore::pack_kvblk_v3_superpage_from_block(
                                *blk_item, half,
                                stage_i_m4::kBox3dFlagAnchor | stage_i_m4::kBox3dFlagImmutable0444, sp);
                            if (nvme_store.write_kvblk_v3_superpage_atomic(sp)) {
                                stage_i_m4::EstSyncResult sync_res{};
                                {
                                    std::lock_guard<std::mutex> lk(kdl_est_mtx);
                                    sync_res = kdl_est_locked().sync_from_superpage(sp, 0.0f);
                                }
                                if (sync_res.prefix_bytes_mutated == 0u) {
                                    kdl_est_generation.fetch_add(1ULL, std::memory_order_relaxed);
                                }
                            }
                        }
                    }
                } else if (!touch_items.empty() && nvme_store.enabled()) {
                    nvme_store.touch_blocks_mtime(touch_items);
                }
                {
                    std::lock_guard<std::mutex> lk(nvme_mtx);
                    nvme_writing_active = false;
                    if (nvme_write_queue.empty() && nvme_touch_queue.empty()) {
                        nvme_drained_cv.notify_all();
                    }
                }
            }
        });

        eg_worker_thread = std::thread([this]() {
            while (true) {
                EngramJob job;
                {
                    std::unique_lock<std::mutex> lk(eg_mtx);
                    eg_cv.wait(lk, [&]() { return stop_workers || !eg_queue.empty(); });
                    if (stop_workers && eg_queue.empty()) break;
                    job = eg_queue.front();
                    eg_queue.pop_front();
                }
                if (engram_cpu.has_table_shard(job.engram_idx) && job.M > job.s_start) {
                    const int bidx = job.buf_idx & 1;
                    // Host-only double buffer: wait ONLY for previous H2D from this pinned host buffer (NOT GPU consumption!),
                    // so DDR4 AVX2 gather for chunk c+1 overlaps 100% behind GPU layers 15..39 of chunk c!
                    for (int tp = 0; tp < 3; ++tp) {
                        (void)hipSetDevice(tp);
                        (void)hipEventSynchronize(ctx[tp].ev_engram_h2d_done[job.slot][bidx]);
                    }
                    uint16_t* h_dst[3] = {
                        (bidx == 0) ? ctx[0].h_engram_bf16[job.slot] : ctx[0].h_engram_bf16_alt[job.slot],
                        (bidx == 0) ? ctx[1].h_engram_bf16[job.slot] : ctx[1].h_engram_bf16_alt[job.slot],
                        (bidx == 0) ? ctx[2].h_engram_bf16[job.slot] : ctx[2].h_engram_bf16_alt[job.slot],
                    };
                    if (job.anchor_only) {
                        int64_t row0_pair[48]{};
                        std::memcpy(row0_pair + size_t(job.engram_idx) * 24ULL,
                                    job.anchor_hashes.data(),
                                    24ULL * sizeof(int64_t));
                        engram_cpu.gather_dequant_tp3(
                            job.engram_idx, row0_pair, 1, nullptr,
                            h_dst[0], h_dst[1], h_dst[2], 0);
                        for (int tp = 0; tp < 3; ++tp) {
                            (void)hipSetDevice(tp);
                            auto& c = ctx[tp];
                            (void)hipEventSynchronize(c.ev_engram_consumed[job.slot]);
                            (void)hipMemcpyAsync(c.d_engram_in_bf16[job.slot], h_dst[tp],
                                                 2048u * sizeof(uint16_t),
                                                 hipMemcpyHostToDevice, c.engram_stream);
                            (void)hipEventRecord(c.ev_engram_h2d_done[job.slot][bidx], c.engram_stream);
                            (void)hipEventRecord(c.ev_engram_ready[job.slot], c.engram_stream);
                        }
                        for (int tp = 0; tp < 3; ++tp) {
                            (void)hipSetDevice(tp);
                            (void)hipEventSynchronize(ctx[tp].ev_engram_ready[job.slot]);
                        }
                        eg_prev_was_anchor[job.slot] = true;
                    } else {
                        const auto& h_src = (job.hash_ring_idx == 1) ? engram_hashes_ring[1]
                                          : ((job.hash_ring_idx == 2) ? engram_hashes_ring[0] : engram_hashes_buf);
                        engram_cpu.gather_dequant_tp3(
                            job.engram_idx, h_src.data(), job.M,
                            job.has_image_mask ? job.image_mask.data() : nullptr,
                            h_dst[0], h_dst[1], h_dst[2], job.s_start);
                        const size_t elem_off = size_t(job.s_start) * 2048u;
                        const size_t elem_cnt = size_t(job.M - job.s_start) * 2048u;
                        for (int tp = 0; tp < 3; ++tp) {
                            (void)hipSetDevice(tp);
                            auto& c = ctx[tp];
                            (void)hipEventSynchronize(c.ev_engram_consumed[job.slot]);
                            (void)hipMemcpyAsync(c.d_engram_in_bf16[job.slot] + elem_off,
                                                 h_dst[tp] + elem_off,
                                                 elem_cnt * sizeof(uint16_t),
                                                 hipMemcpyHostToDevice, c.engram_stream);
                            (void)hipEventRecord(c.ev_engram_h2d_done[job.slot][bidx], c.engram_stream);
                            (void)hipEventRecord(c.ev_engram_ready[job.slot], c.engram_stream);
                        }
                        for (int tp = 0; tp < 3; ++tp) {
                            (void)hipSetDevice(tp);
                            (void)hipEventSynchronize(ctx[tp].ev_engram_ready[job.slot]);
                        }
                        eg_prev_was_anchor[job.slot] = false;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(eg_mtx);
                    eg_done_seq[job.slot] = job.seq;
                }
                eg_done_cv.notify_all();
            }
        });

        postproc_worker_thread = std::thread([this]() {
            while (true) {
                PostProcItem item;
                const TokenStreamCallback* cb_ptr = nullptr;
                bool skip_call = false;
                {
                    std::unique_lock<std::mutex> lk(pp_mtx);
                    pp_cv.wait(lk, [&]() { return stop_workers || !pp_queue.empty(); });
                    if (stop_workers && pp_queue.empty()) break;
                    item = pp_queue.front();
                    pp_queue.pop_front();
                    cb_ptr = pp_active_cb;
                    skip_call = pp_aborted || (cb_ptr == nullptr) || !(*cb_ptr);
                    pp_busy = true;
                }
                bool keep = true;
                if (!skip_call) {
                    keep = (*cb_ptr)(item.tok_id);
                }
                {
                    std::lock_guard<std::mutex> lk(pp_mtx);
                    if (!skip_call && !keep && !pp_aborted) {
                        pp_aborted = true;
                        pp_stop_gen_len = item.gen_len_after;
                        pp_queue.clear();
                    }
                    pp_busy = false;
                    if (pp_queue.empty()) {
                        pp_done_cv.notify_all();
                    }
                }
            }
        });
    }

    template <typename T>
    T* alloc_pinned(int tp, size_t count) {
        void* p = nullptr;
        DSV41_HIP_CHECK(hipHostMalloc(&p, std::max<size_t>(count * sizeof(T), 64u), hipHostMallocDefault));
        std::memset(p, 0, std::max<size_t>(count * sizeof(T), 64u));
        ctx[tp].host_allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void reset_r2_compressor_state_gpu(int tp) {
        DSV41_HIP_CHECK(hipSetDevice(tp));
        std::vector<float> init_slab(kCompStateSlabElems, 0.0f);
        for (int s = 0; s < 3; ++s) {
            float* sc = init_slab.data() + size_t(s * 4 + 2) * kHeadDim;
            std::fill(sc, sc + 2 * kHeadDim, -INFINITY);
        }
        DSV41_HIP_CHECK(hipMemcpyAsync(ctx[tp].d_comp_kv_state_slab, init_slab.data(),
                                       kCompStateSlabElems * sizeof(float), hipMemcpyHostToDevice, ctx[tp].stream));
        DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
    }

    void load_block_weights(int tp, int block_id, const std::string& st_path) {
        SafetensorsMmap st(st_path);
        auto& b = ctx[tp].blocks[block_id];
        auto& allocs = ctx[tp].device_allocs;

        b.block_id = block_id;
        b.compress_ratio = kCompressRatios[block_id];
        b.is_kv_source = (block_id < kNumLayers) && is_kv_source_layer(block_id);
        b.is_index_source = (block_id < kNumLayers) && is_index_source_layer(block_id);
        if (block_id < kNumLayers) {
            b.n_routed_experts = kBackboneExperts;
            b.top_k = kBackboneTopk;
            b.mi50_experts = kMi50BackboneExp;
        } else {
            b.n_routed_experts = kMtpExperts;
            b.top_k = kMtpTopk;
            b.mi50_experts = kMtpExperts;
        }

        b.h_cnt = static_cast<int>(st.at("attn.attn_sink").shape.at(0));
        b.g_cnt = b.h_cnt / 8;

        b.d_attn_norm     = upload_tensor_to_gpu<uint16_t>(st, "attn_norm.weight", allocs);
        b.d_ffn_norm      = upload_tensor_to_gpu<uint16_t>(st, "ffn_norm.weight", allocs);
        b.d_hc_attn_base  = upload_tensor_to_gpu<float>(st, "hc_attn_base", allocs);
        b.d_hc_attn_fn    = upload_tensor_to_gpu<float>(st, "hc_attn_fn", allocs);
        b.d_hc_attn_scale = upload_tensor_to_gpu<float>(st, "hc_attn_scale", allocs);
        b.d_hc_ffn_base   = upload_tensor_to_gpu<float>(st, "hc_ffn_base", allocs);
        b.d_hc_ffn_fn     = upload_tensor_to_gpu<float>(st, "hc_ffn_fn", allocs);
        b.d_hc_ffn_scale  = upload_tensor_to_gpu<float>(st, "hc_ffn_scale", allocs);

        b.d_q_norm = upload_tensor_to_gpu<uint16_t>(st, "attn.q_norm.weight", allocs);
        b.d_kv_norm = upload_tensor_to_gpu<uint16_t>(st, "attn.kv_norm.weight", allocs);
        size_t wqa_bytes = 0, wqas_bytes = 0;
        b.d_wqkv_w = upload_concat2_to_gpu<uint8_t>(st, "attn.wq_a.weight", "attn.wkv.weight", allocs, &wqa_bytes);
        b.d_wqkv_s = upload_concat2_to_gpu<uint8_t>(st, "attn.wq_a.scale",  "attn.wkv.scale",  allocs, &wqas_bytes);
        b.d_wq_a_w = b.d_wqkv_w;
        b.d_wq_a_s = b.d_wqkv_s;
        b.d_wkv_w  = b.d_wqkv_w + wqa_bytes;
        b.d_wkv_s  = b.d_wqkv_s + wqas_bytes;

        b.d_attn_sink = upload_tensor_to_gpu<float>(st, "attn.attn_sink", allocs);
        b.d_wq_b_w    = upload_tensor_to_gpu<uint8_t>(st, "attn.wq_b.weight", allocs);
        b.d_wq_b_s    = upload_tensor_to_gpu<uint8_t>(st, "attn.wq_b.scale", allocs);
        b.d_wo_a_w    = upload_tensor_to_gpu<uint8_t>(st, "attn.wo_a.weight", allocs);
        b.d_wo_a_s    = upload_tensor_to_gpu<uint8_t>(st, "attn.wo_a.scale", allocs);
        b.d_wo_b_w    = upload_tensor_to_gpu<uint8_t>(st, "attn.wo_b.weight", allocs);
        b.d_wo_b_s    = upload_tensor_to_gpu<uint8_t>(st, "attn.wo_b.scale", allocs);

        if (b.is_kv_source) {
            b.d_comp_norm = upload_tensor_to_gpu<uint16_t>(st, "attn.compressor.norm.weight", allocs);
            b.d_comp_wkv  = upload_tensor_to_gpu<uint16_t>(st, "attn.compressor.wkv.weight", allocs);
            if (b.compress_ratio > 1) {
                b.d_comp_wgate = upload_tensor_to_gpu<uint16_t>(st, "attn.compressor.wgate.weight", allocs);
            }
        }

        if (b.is_index_source) {
            b.ih_cnt             = static_cast<int>(st.at("attn.indexer.weights_proj.weight").shape.at(0));
            b.d_idx_wq_b_w       = upload_tensor_to_gpu<uint8_t>(st, "attn.indexer.wq_b.weight", allocs);
            b.d_idx_wq_b_s       = upload_tensor_to_gpu<uint8_t>(st, "attn.indexer.wq_b.scale", allocs);
            b.d_idx_weights_proj = upload_tensor_to_gpu<uint16_t>(st, "attn.indexer.weights_proj.weight", allocs);
            if (b.is_kv_source) {
                b.d_idx_wk     = upload_tensor_to_gpu<uint16_t>(st, "attn.indexer.wk.weight", allocs);
                b.d_idx_k_norm = upload_tensor_to_gpu<uint16_t>(st, "attn.indexer.k_norm.weight", allocs);
            }
        }

        b.d_gate_w    = upload_tensor_to_gpu<uint16_t>(st, "ffn.gate.weight", allocs);
        b.d_gate_bias = upload_tensor_to_gpu<float>(st, "ffn.gate.bias", allocs);
        if (st.contains("ffn.gate.bias_vl")) {
            b.d_gate_bias_vl = upload_tensor_to_gpu<float>(st, "ffn.gate.bias_vl", allocs);
        }
        if (!e8_rans4_moe_layers_all) {
            b.d_signs_h = upload_tensor_to_gpu<uint64_t>(st, "wht.signs_h", allocs);
            b.d_signs_i = upload_tensor_to_gpu<uint64_t>(st, "wht.signs_i", allocs);
        }

        // Wave 11 100% Uniform WHT128-HLUT4 Tier Assignment
        if (block_id >= kNumLayers) {
            if (dev4_mtp_planned) {
                // 100% of DSpark MTP FFN (FP8 shared_experts + 128 routed HLUT4 experts/block)
                // lives on dev4 (04:00.0), reclaiming +1.3 GiB/rank on GPU[0..2]!
                b.tp3_hlut4_count  = 0;
                b.dev3_hlut4_begin = 0;
                b.dev3_hlut4_count = 0;
                b.dev4_hlut4_begin = 0;
                b.dev4_hlut4_count = kMtpExperts;
                b.p150_hlut4_begin = kMtpExperts;
                b.p150_hlut4_count = 0;
                b.ddr4_hlut4_begin = kMtpExperts;
                b.ddr4_hlut4_count = 0;
            } else {
                // Fallback: TP3-sharded 128 HLUT4 MTP experts on GPU[0..2]
                b.d_sh_w13_w = upload_concat2_to_gpu<uint8_t>(st, "ffn.shared_experts.w1.weight", "ffn.shared_experts.w3.weight", allocs);
                b.d_sh_w13_s = upload_concat2_to_gpu<uint8_t>(st, "ffn.shared_experts.w1.scale",  "ffn.shared_experts.w3.scale",  allocs);
                b.d_sh_w2_w  = upload_tensor_to_gpu<uint8_t>(st, "ffn.shared_experts.w2.weight", allocs);
                b.d_sh_w2_s  = upload_tensor_to_gpu<uint8_t>(st, "ffn.shared_experts.w2.scale", allocs);
                b.tp3_hlut4_count  = kMtpExperts;
                b.dev3_hlut4_begin = kMtpExperts;
                b.dev3_hlut4_count = 0;
                b.dev4_hlut4_begin = kMtpExperts;
                b.dev4_hlut4_count = 0;
                b.p150_hlut4_begin = kMtpExperts;
                b.p150_hlut4_count = 0;
                b.ddr4_hlut4_begin = kMtpExperts;
                b.ddr4_hlut4_count = 0;

                if (e8_rans4_moe_layers_all) {
                    std::vector<uint16_t> mtp_eids(kMtpExperts);
                    for (int e = 0; e < kMtpExperts; ++e) mtp_eids[size_t(e)] = uint16_t(e);
                    std::string lerr;
                    const std::string p = resolve_e8_rans4_layer_path(experts_e8_rans4_dir, block_id - kNumLayers, true);
                    if (!load_e8_rans4_layer_to_gpu(p, mtp_eids, tp, tp, b.e8_rans4_gpu, lerr,
                                                    ctx[tp].d_e8_xa_scratch, ctx[tp].d_e8_zb_scratch)) {
                        throw std::runtime_error("[DSV41_E8] Failed loading TP3 MTP " + p + ": " + lerr);
                    }
                } else {
                    SafetensorsMmap hst(resolve_hlut4_layer_path(experts_hlut4_dir, block_id - kNumLayers, true));
                    const auto hl = inspect_hlut4_layer(hst, block_id - kNumLayers, true);
                    b.d_hlut4_levels8 = alloc_gpu_buf<float>(8u, allocs, false);
                    copy_h2d_fast(b.d_hlut4_levels8, hl.levels_ptr, 8u * sizeof(float));
                    const size_t n_tiles = size_t(kMtpExperts) * kHlut4Tp3ProjTiles;
                    b.d_hlut4_gate_tiles = alloc_gpu_buf<Hlut4Tile32x32>(n_tiles, allocs, false);
                    b.d_hlut4_up_tiles   = alloc_gpu_buf<Hlut4Tile32x32>(n_tiles, allocs, false);
                    b.d_hlut4_down_tiles = alloc_gpu_buf<Hlut4Tile32x32>(n_tiles, allocs, false);
                    const auto* w1_all = reinterpret_cast<const Hlut4Tile32x32*>(hl.w1_ptr);
                    const auto* w3_all = reinterpret_cast<const Hlut4Tile32x32*>(hl.w3_ptr);
                    const auto* w2_all = reinterpret_cast<const Hlut4Tile32x32*>(hl.w2_ptr);
                    constexpr size_t kFullProjTiles = 72u * 160u;
                    std::vector<Hlut4Tile32x32> w2_slice(kHlut4Tp3ProjTiles);
                    for (int e = 0; e < kMtpExperts; ++e) {
                        const size_t gu_src = size_t(e) * kFullProjTiles + size_t(tp) * 24u * 160u;
                        copy_h2d_fast(b.d_hlut4_gate_tiles + size_t(e) * kHlut4Tp3ProjTiles,
                                      w1_all + gu_src, kHlut4Tp3ProjTiles * sizeof(Hlut4Tile32x32));
                        copy_h2d_fast(b.d_hlut4_up_tiles + size_t(e) * kHlut4Tp3ProjTiles,
                                      w3_all + gu_src, kHlut4Tp3ProjTiles * sizeof(Hlut4Tile32x32));
                        const Hlut4Tile32x32* w2_e = w2_all + size_t(e) * kFullProjTiles;
                        for (int nt = 0; nt < 160; ++nt) {
                            std::memcpy(w2_slice.data() + size_t(nt) * 24u,
                                        w2_e + size_t(nt) * 72u + size_t(tp) * 24u,
                                        24u * sizeof(Hlut4Tile32x32));
                        }
                        copy_h2d_fast(b.d_hlut4_down_tiles + size_t(e) * kHlut4Tp3ProjTiles,
                                      w2_slice.data(), kHlut4Tp3ProjTiles * sizeof(Hlut4Tile32x32));
                    }
                }
            }
        } else {
            // Backbone layer 0..39: lossless TP3 FP8 shared_experts + exact 5-tier 100% WHT128-HLUT4 split
            b.d_sh_w13_w = upload_concat2_to_gpu<uint8_t>(st, "ffn.shared_experts.w1.weight", "ffn.shared_experts.w3.weight", allocs);
            b.d_sh_w13_s = upload_concat2_to_gpu<uint8_t>(st, "ffn.shared_experts.w1.scale",  "ffn.shared_experts.w3.scale",  allocs);
            b.d_sh_w2_w  = upload_tensor_to_gpu<uint8_t>(st, "ffn.shared_experts.w2.weight", allocs);
            b.d_sh_w2_s  = upload_tensor_to_gpu<uint8_t>(st, "ffn.shared_experts.w2.scale", allocs);

            b.tp3_hlut4_count  = w11_tp3_cnt;
            b.dev3_hlut4_begin = w11_tp3_cnt;
            b.dev3_hlut4_count = w11_dev3_cnt;
            b.dev4_hlut4_begin = b.dev3_hlut4_begin + b.dev3_hlut4_count;
            b.dev4_hlut4_count = w11_dev4_cnt;
            b.p150_hlut4_begin = b.dev4_hlut4_begin + b.dev4_hlut4_count;
            b.p150_hlut4_count = w11_p150_cnt;
            b.p150_decode_count = eff_p150_decode_cnt();
            b.ddr4_hlut4_begin = b.p150_hlut4_begin + b.p150_decode_count;
            b.ddr4_hlut4_count = w11_ddr4_cnt;

            if (b.tp3_hlut4_count > 0) {
                if (e8_rans4_moe_layers_all) {
                    std::vector<uint16_t> raw_eids(static_cast<size_t>(b.tp3_hlut4_count));
                    for (int slot = 0; slot < b.tp3_hlut4_count; ++slot) {
                        raw_eids[size_t(slot)] = w11_rank_to_raw[size_t(block_id)][size_t(slot)];
                    }
                    std::string lerr;
                    const std::string p = resolve_e8_rans4_layer_path(experts_e8_rans4_dir, block_id, false);
                    if (!load_e8_rans4_layer_to_gpu(p, raw_eids, tp, tp, b.e8_rans4_gpu, lerr,
                                                    ctx[tp].d_e8_xa_scratch, ctx[tp].d_e8_zb_scratch)) {
                        throw std::runtime_error("[DSV41_E8] Failed loading TP3 layer " + p + ": " + lerr);
                    }
                } else {
                    SafetensorsMmap hst(resolve_hlut4_layer_path(experts_hlut4_dir, block_id, false));
                    const auto hl = inspect_hlut4_layer(hst, block_id, false);
                    b.d_hlut4_levels8 = alloc_gpu_buf<float>(8u, allocs, false);
                    copy_h2d_fast(b.d_hlut4_levels8, hl.levels_ptr, 8u * sizeof(float));
                    // Upload full 36-word WHT128 signs_i for 4x Gen4 x16 MI50 SDMA unsharded cold-expert prefill streaming!
                    b.d_signs_i_full = alloc_gpu_buf<uint64_t>(36u, allocs, false);
                    if (hl.signs_i_ptr != nullptr) {
                        copy_h2d_fast(b.d_signs_i_full, hl.signs_i_ptr, 36u * sizeof(uint64_t));
                    } else {
                        const auto si_full = make_wht_signs(kDsv41Inter, layer_wht_seed_i(block_id));
                        copy_h2d_fast(b.d_signs_i_full, si_full.data(), 36u * sizeof(uint64_t));
                    }
                    const size_t n_tiles = size_t(b.tp3_hlut4_count) * kHlut4Tp3ProjTiles;
                    b.d_hlut4_gate_tiles = alloc_gpu_buf<Hlut4Tile32x32>(n_tiles, allocs, false);
                    b.d_hlut4_up_tiles   = alloc_gpu_buf<Hlut4Tile32x32>(n_tiles, allocs, false);
                    b.d_hlut4_down_tiles = alloc_gpu_buf<Hlut4Tile32x32>(n_tiles, allocs, false);
                    const auto* w1_all = reinterpret_cast<const Hlut4Tile32x32*>(hl.w1_ptr);
                    const auto* w3_all = reinterpret_cast<const Hlut4Tile32x32*>(hl.w3_ptr);
                    const auto* w2_all = reinterpret_cast<const Hlut4Tile32x32*>(hl.w2_ptr);
                    constexpr size_t kFullProjTiles = 72u * 160u;
                    std::vector<Hlut4Tile32x32> w2_slice(kHlut4Tp3ProjTiles);
                    for (int slot = 0; slot < b.tp3_hlut4_count; ++slot) {
                        const int raw_eid = int(w11_rank_to_raw[size_t(block_id)][size_t(slot)]);
                        const size_t gu_src = size_t(raw_eid) * kFullProjTiles + size_t(tp) * 24u * 160u;
                        copy_h2d_fast(b.d_hlut4_gate_tiles + size_t(slot) * kHlut4Tp3ProjTiles,
                                      w1_all + gu_src, kHlut4Tp3ProjTiles * sizeof(Hlut4Tile32x32));
                        copy_h2d_fast(b.d_hlut4_up_tiles + size_t(slot) * kHlut4Tp3ProjTiles,
                                      w3_all + gu_src, kHlut4Tp3ProjTiles * sizeof(Hlut4Tile32x32));
                        const Hlut4Tile32x32* w2_e = w2_all + size_t(raw_eid) * kFullProjTiles;
                        for (int nt = 0; nt < 160; ++nt) {
                            std::memcpy(w2_slice.data() + size_t(nt) * 24u,
                                        w2_e + size_t(nt) * 72u + size_t(tp) * 24u,
                                        24u * sizeof(Hlut4Tile32x32));
                        }
                        copy_h2d_fast(b.d_hlut4_down_tiles + size_t(slot) * kHlut4Tp3ProjTiles,
                                      w2_slice.data(), kHlut4Tp3ProjTiles * sizeof(Hlut4Tile32x32));
                    }
                }
            }
        }

        if (block_id == kNumLayers) {
            b.d_main_norm   = upload_tensor_to_gpu<uint16_t>(st, "main_norm.weight", allocs);
            b.d_main_proj_w = upload_tensor_to_gpu<uint8_t>(st, "main_proj.weight", allocs);
            b.d_main_proj_s = upload_tensor_to_gpu<uint8_t>(st, "main_proj.scale", allocs);
        } else if (block_id == kNumLayers + 2) {
            b.d_mtp_final_norm = upload_tensor_to_gpu<uint16_t>(st, "norm.weight", allocs);
            b.d_conf_proj_w    = upload_tensor_to_gpu<uint16_t>(st, "confidence_head.proj.weight", allocs);
            if (tp == 0) {
                const auto& cp = st.at("confidence_head.proj.weight");
                if (size_t(cp.byte_size()) >= size_t(kDim + kMarkovRank) * sizeof(uint16_t)) {
                    const uint16_t* cp_bf16 = reinterpret_cast<const uint16_t*>(st.tensor_bytes("confidence_head.proj.weight"));
                    for (size_t j = 0; j < kMarkovRank; ++j) {
                        const uint32_t u = uint32_t(cp_bf16[size_t(kDim) + j]) << 16;
                        float fv = 0.0f;
                        std::memcpy(&fv, &u, sizeof(float));
                        conf_proj_tail256_f32[j] = fv;
                    }
                }
            }
            b.d_markov_head_w  = upload_tensor_to_gpu<uint16_t>(st, "markov_head.head.weight", allocs);
            {
                std::lock_guard<std::mutex> lk(markov_host_mtx);
                if (markov_embed_host_bf16.empty()) {
                    markov_embed_host_bf16.assign(size_t(kVocabSize) * kMarkovRank, 0u);
                }
                const auto& me = st.at("markov_head.embed.weight");
                const size_t me_bytes = static_cast<size_t>(me.byte_size());
                std::memcpy(markov_embed_host_bf16.data() + size_t(ctx[tp].vocab_offset) * kMarkovRank,
                            st.tensor_bytes("markov_head.embed.weight"),
                            me_bytes);
                if (h_markov_embed_mapped) {
                    std::memcpy(h_markov_embed_mapped + size_t(ctx[tp].vocab_offset) * kMarkovRank,
                                st.tensor_bytes("markov_head.embed.weight"),
                                me_bytes);
                }
            }
        }
    }

    void apply_identity_expert_perm_all_ranks() {
        std::vector<uint16_t> id_perm(size_t(kNumLayers) * size_t(kBackboneExperts));
        for (int l = 0; l < kNumLayers; ++l) {
            for (int e = 0; e < kBackboneExperts; ++e) {
                id_perm[size_t(l) * size_t(kBackboneExperts) + size_t(e)] = static_cast<uint16_t>(e);
                w11_rank_to_raw[size_t(l)][size_t(e)] = static_cast<uint16_t>(e);
                w11_raw_to_rank[size_t(l)][size_t(e)] = static_cast<uint16_t>(e);
                host_expert_inv_perm[size_t(l)][size_t(e)] = static_cast<uint16_t>(e);
            }
        }
        for (int tp = 0; tp < kTpSize; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            copy_h2d_fast(ctx[tp].d_expert_perm, id_perm.data(), id_perm.size() * sizeof(uint16_t));
        }
        DSV41_HIP_CHECK(hipSetDevice(0));
        expert_perm_active = false;
    }

    void apply_expert_perm_from_safetensors(const SafetensorsMmap& st, const std::string& src_path) {
        if (!st.contains("expert_perm_u16")) {
            throw std::runtime_error("expert_perm_u16 tensor missing in " + src_path);
        }
        const auto& ti = st.at("expert_perm_u16");
        const size_t expected_bytes = size_t(kNumLayers) * size_t(kBackboneExperts) * sizeof(uint16_t);
        if (size_t(ti.byte_size()) != expected_bytes) {
            throw std::runtime_error("expert_perm_u16 invalid byte size in " + src_path);
        }
        const auto* p = reinterpret_cast<const uint16_t*>(st.tensor_bytes("expert_perm_u16"));
        for (int l = 0; l < kNumLayers; ++l) {
            std::array<uint8_t, kBackboneExperts> seen{};
            for (int e = 0; e < kBackboneExperts; ++e) {
                const uint16_t pe = p[size_t(l) * size_t(kBackboneExperts) + size_t(e)];
                if (pe >= kBackboneExperts || seen[pe] != 0u) {
                    throw std::runtime_error("expert_perm_u16 is not a valid 384-bijection at layer " + std::to_string(l));
                }
                seen[pe] = 1u;
                w11_raw_to_rank[size_t(l)][size_t(e)] = pe;
                w11_rank_to_raw[size_t(l)][size_t(pe)] = static_cast<uint16_t>(e);
                host_expert_inv_perm[size_t(l)][size_t(pe)] = static_cast<uint16_t>(e);
            }
        }
        for (int tp = 0; tp < kTpSize; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            copy_h2d_fast(ctx[tp].d_expert_perm, p, expected_bytes);
        }
        DSV41_HIP_CHECK(hipSetDevice(0));
        expert_perm_active = true;
    }

    // Wave 11 / Wave 12 5-Tier Plan & Bijection Loader
    void prepare_wave11_tier_plan(const std::string& spine_root) {
        e8_rans4_moe_layers_all = !experts_e8_rans4_dir.empty();
        if (e8_rans4_moe_layers_all) {
            e8_rans4_active = true;
            e8_rans4_tensors_active = 15744u;
            hlut4_tensors_loaded = 0u;
            wht128_tensors_loaded = 0u;
        } else {
            hlut4_tensors_loaded = 15744u;
            wht128_tensors_loaded = 86u;
            if (experts_hlut4_dir.empty()) {
                std::string parent = spine_root;
                while (parent.size() > 1 && parent.back() == '/') parent.pop_back();
                const size_t sl = parent.find_last_of('/');
                if (sl != std::string::npos && sl > 0) parent.resize(sl);
                experts_hlut4_dir = parent + "/experts_hlut4";
            }
        }
        const int p150_dec_cnt = eff_p150_decode_cnt();
        if (w11_tp3_cnt + w11_dev3_cnt + w11_dev4_cnt + p150_dec_cnt + w11_ddr4_cnt != kBackboneExperts) {
            throw std::runtime_error("Wave 11 5-tier expert counts (tp3+dev3+dev4+p150_decode+ddr4) must sum to 384!");
        }
        if (w11_tp3_cnt + w11_dev3_cnt + w11_dev4_cnt + w11_p150_cnt > kBackboneExperts) {
            throw std::runtime_error("Wave 11 P150A prefill range exceeds 384 experts!");
        }
        int dev_cnt = 0;
        if (hipGetDeviceCount(&dev_cnt) != hipSuccess) dev_cnt = 0;
        dev4_mtp_planned = (dev_cnt > hlut3_dev4_id && w11_dev4_cnt >= 0);

        for (int l = 0; l < kNumLayers; ++l) {
            for (int e = 0; e < kBackboneExperts; ++e) {
                w11_rank_to_raw[size_t(l)][size_t(e)] = static_cast<uint16_t>(e);
                w11_raw_to_rank[size_t(l)][size_t(e)] = static_cast<uint16_t>(e);
                host_expert_inv_perm[size_t(l)][size_t(e)] = static_cast<uint16_t>(e);
            }
        }
        expert_perm_active = false;
        if (!expert_perm_disabled && !router_perm_bin_path.empty()) {
            std::array<std::array<uint16_t, kBackboneExperts>, kNumLayers> tmp{};
            std::string rerr;
            if (!load_router_perm_table(router_perm_bin_path, tmp, &rerr)) {
                throw std::runtime_error("[DSV41_W11] " + rerr);
            }
            for (int l = 0; l < kNumLayers; ++l) {
                for (int r = 0; r < kBackboneExperts; ++r) {
                    const uint16_t raw_e = tmp[size_t(l)][size_t(r)];
                    w11_rank_to_raw[size_t(l)][size_t(r)] = raw_e;
                    w11_raw_to_rank[size_t(l)][size_t(raw_e)] = static_cast<uint16_t>(r);
                    host_expert_inv_perm[size_t(l)][size_t(r)] = raw_e;
                }
            }
            expert_perm_active = true;
            std::printf("[DSV41_W11] Loaded & bijection-verified router_perm (%s): 40x384 post-noaux_tc bijection ACTIVE\n",
                        router_perm_bin_path.c_str());
        }
        std::printf("[%s] 100%% Uniform %s Plan: TP3=[0..%d) dev3=[%d..%d) dev4=[%d..%d)+MTP(%d) P150A_pf=[%d..%d) P150A_dec=[%d..%d) DDR4=[%d..384) dir=%s (hlut4=%u wht128=%u)\n",
                    e8_rans4_moe_layers_all ? "DSV41_E8_W12" : "DSV41_W11",
                    e8_rans4_moe_layers_all ? "Native Zero-HLUT4 E8-RANS4" : "WHT128-HLUT4",
                    w11_tp3_cnt,
                    w11_tp3_cnt, w11_tp3_cnt + w11_dev3_cnt,
                    w11_tp3_cnt + w11_dev3_cnt, w11_tp3_cnt + w11_dev3_cnt + w11_dev4_cnt,
                    dev4_mtp_planned ? 384 : 0,
                    w11_tp3_cnt + w11_dev3_cnt + w11_dev4_cnt,
                    w11_tp3_cnt + w11_dev3_cnt + w11_dev4_cnt + w11_p150_cnt,
                    w11_tp3_cnt + w11_dev3_cnt + w11_dev4_cnt,
                    w11_tp3_cnt + w11_dev3_cnt + w11_dev4_cnt + p150_dec_cnt,
                    w11_tp3_cnt + w11_dev3_cnt + w11_dev4_cnt + p150_dec_cnt,
                    e8_rans4_moe_layers_all ? experts_e8_rans4_dir.c_str() : experts_hlut4_dir.c_str(),
                    hlut4_tensors_loaded, wht128_tensors_loaded);
        std::fflush(stdout);
    }

    bool flush_router_stats_locked() {
        if (!collect_router_stats) return false;
        std::array<std::array<uint16_t, kBackboneExperts>, kNumLayers> new_rank_to_raw{};
        uint64_t total_hits = 0ULL;
        uint64_t top266_hits = 0ULL;
        for (int l = 0; l < kNumLayers; ++l) {
            std::array<std::pair<uint64_t, uint16_t>, kBackboneExperts> freq{};
            for (int e = 0; e < kBackboneExperts; ++e) {
                const uint64_t c = router_hit_hist[size_t(l)][size_t(e)].load(std::memory_order_relaxed);
                freq[size_t(e)] = {c, uint16_t(e)};
                total_hits += c;
            }
            std::stable_sort(freq.begin(), freq.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            for (int r = 0; r < kBackboneExperts; ++r) {
                new_rank_to_raw[size_t(l)][size_t(r)] = freq[size_t(r)].second;
                if (r < (w11_tp3_cnt + w11_dev3_cnt + w11_dev4_cnt + w11_p150_cnt)) {
                    top266_hits += freq[size_t(r)].first;
                }
            }
        }
        if (!router_stats_perm_bin_path.empty()) {
            // Emit canonical 38,912 B (8,192 B DMA-aligned) router_perm.safetensors (0 .bin files!)
            if (!save_router_perm_safetensors(router_stats_perm_bin_path, new_rank_to_raw, total_hits)) {
                return false;
            }
        }
        if (!router_stats_json_path.empty()) {
            std::ofstream jfs(router_stats_json_path, std::ios::trunc);
            if (!jfs) return false;
            const double silicon_pct = (total_hits > 0ULL) ? (100.0 * double(top266_hits) / double(total_hits)) : 0.0;
            jfs << "{\n"
                << "  \"total_routed_hits\": " << total_hits << ",\n"
                << "  \"silicon_top266_hits\": " << top266_hits << ",\n"
                << "  \"silicon_hit_rate_pct\": " << silicon_pct << ",\n"
                << "  \"layers\": [\n";
            for (int l = 0; l < kNumLayers; ++l) {
                jfs << "    [";
                for (int e = 0; e < kBackboneExperts; ++e) {
                    if (e > 0) jfs << ",";
                    jfs << router_hit_hist[size_t(l)][size_t(e)].load(std::memory_order_relaxed);
                }
                jfs << "]" << ((l + 1 < kNumLayers) ? "," : "") << "\n";
            }
            jfs << "  ]\n}\n";
        }
        std::printf("[DSV41_W11] Flushed router stats: total_hits=%llu top266_silicon_hit_rate=%.2f%%\n",
                    static_cast<unsigned long long>(total_hits),
                    (total_hits > 0ULL) ? (100.0 * double(top266_hits) / double(total_hits)) : 0.0);
        std::fflush(stdout);
        return true;
    }

    void init_tp_rank(int tp, const std::string& mi50_root, int vocab_offset_in) {
        DSV41_HIP_CHECK(hipSetDevice(tp));
        auto& c = ctx[tp];
        c.tp = tp;
        c.vocab_offset = vocab_offset_in;
        c.cand_block_stride = (max_seq_len + 511) / 256;

        int lo_pri = 0, hi_pri = 0;
        DSV41_HIP_CHECK(hipDeviceGetStreamPriorityRange(&lo_pri, &hi_pri));
        DSV41_HIP_CHECK(hipStreamCreateWithFlags(&c.stream, hipStreamNonBlocking));
        DSV41_HIP_CHECK(hipStreamCreateWithPriority(&c.router_stream, hipStreamNonBlocking, hi_pri));
        DSV41_HIP_CHECK(hipStreamCreateWithFlags(&c.engram_stream, hipStreamNonBlocking));
        DSV41_HIP_CHECK(hipStreamCreateWithPriority(&c.keep_warm_stream, hipStreamNonBlocking, lo_pri));
        DSV41_HIP_CHECK(hipStreamCreateWithFlags(&c.cold_h2d_stream, hipStreamNonBlocking));
        for (int s = 0; s < 2; ++s) {
            DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_cold_h2d[s], hipEventDisableTiming));
            DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_cold_comp[s], hipEventDisableTiming));
        }
        {
            void* hp = nullptr;
            DSV41_HIP_CHECK(hipHostMalloc(&hp, 64, hipHostMallocMapped | hipHostMallocCoherent));
            c.host_allocs.push_back(hp);
            c.h_dpm_flag = static_cast<uint32_t*>(hp);
            *c.h_dpm_flag = 0u;
            void* dp = nullptr;
            DSV41_HIP_CHECK(hipHostGetDevicePointer(&dp, hp, 0));
            c.d_dpm_flag = static_cast<uint32_t*>(dp);

            void* ucp = nullptr;
            DSV41_HIP_CHECK(hipExtMallocWithFlags(&ucp, 65536u, hipDeviceMallocUncached));
            c.device_allocs.push_back(ucp);
            c.d_dpm_uc_scratch = static_cast<uint32_t*>(ucp);
            DSV41_HIP_CHECK(hipMemsetAsync(c.d_dpm_uc_scratch, 0, 65536u, c.stream));
        }

        DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_ready, hipEventDisableTiming));
        DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_done, hipEventDisableTiming));
        DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_x_ready, hipEventDisableTiming));
        DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_router_gemm_done, hipEventDisableTiming));
        DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_router_done, hipEventDisableTiming));
        DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_offload_consumed, hipEventDisableTiming));
        if (tp == 0) {
            for (int l = 0; l < kNumLayers; ++l) {
                DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_router_done_ring[l], hipEventDisableTiming));
                DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_p150_armed_ring[l], hipEventDisableTiming));
            }
            for (int b = 0; b < kTotalBlocks; ++b) {
                DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_dev3_armed_ring[b], hipEventDisableTiming));
            }
        }
        for (int s = 0; s < 2; ++s) {
            DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_engram_ready[s], hipEventDisableTiming));
            DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_engram_consumed[s], hipEventDisableTiming));
            DSV41_HIP_CHECK(hipEventRecord(c.ev_engram_consumed[s], c.stream));
            for (int b = 0; b < 2; ++b) {
                DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_engram_h2d_done[s][b], hipEventDisableTiming));
                DSV41_HIP_CHECK(hipEventRecord(c.ev_engram_h2d_done[s][b], c.engram_stream));
            }
            DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_radix_stage[s], hipEventDisableTiming));
            DSV41_HIP_CHECK(hipEventRecord(c.ev_radix_stage[s], c.stream));
        }
        for (int s = 0; s < 4; ++s) {
            DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_ar_pushed[s], hipEventDisableTiming));
            DSV41_HIP_CHECK(hipEventCreateWithFlags(&c.ev_ar_consumed[s], hipEventDisableTiming));
            DSV41_HIP_CHECK(hipEventRecord(c.ev_ar_consumed[s], c.stream));
        }

        const std::string tp_dir = mi50_root + "/tp" + std::to_string(tp);
        {
            SafetensorsMmap st_emb(tp_dir + "/embed.safetensors");
            c.vocab_rows = static_cast<int>(st_emb.at("embed.weight").shape.at(0));
            c.d_embed_w = upload_tensor_to_gpu<uint16_t>(st_emb, "embed.weight", c.device_allocs);
        }
        {
            SafetensorsMmap st_hd(tp_dir + "/head.safetensors");
            c.d_norm_w = upload_tensor_to_gpu<uint16_t>(st_hd, "norm.weight", c.device_allocs);
            c.d_head_w = upload_tensor_to_gpu<uint16_t>(st_hd, "head.weight", c.device_allocs);
        }
        for (int e_idx = 0; e_idx < 2; ++e_idx) {
            const int lid = (e_idx == 0) ? 1 : 14;
            SafetensorsMmap st_eg(tp_dir + "/engram_layer_" + std::to_string(lid) + ".safetensors");
            c.engram[e_idx].d_q_w   = upload_tensor_to_gpu<uint16_t>(st_eg, "q_weight", c.device_allocs);
            c.engram[e_idx].d_k_w   = upload_tensor_to_gpu<uint16_t>(st_eg, "k_weight", c.device_allocs);
            c.engram[e_idx].d_wkv_w = upload_tensor_to_gpu<uint8_t>(st_eg, "wkv.weight", c.device_allocs);
            c.engram[e_idx].d_wkv_s = upload_tensor_to_gpu<uint8_t>(st_eg, "wkv.scale", c.device_allocs);
        }

        // Shared single per-GPU rank-24 scratch across all 40/43 E8-RANS4 layers (+30.0 MiB/rank reclaimed!)
        if (e8_rans4_moe_layers_all) {
            c.d_e8_xa_scratch = alloc_gpu_buf<float>(4096u * 24u, c.device_allocs, true);
            c.d_e8_zb_scratch = alloc_gpu_buf<float>(4096u * 24u, c.device_allocs, true);
        }

        for (int l = 0; l < kNumLayers; ++l) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "/layer_%02d.safetensors", l);
            load_block_weights(tp, l, tp_dir + buf);
        }
        for (int m = 0; m < kNumMtpLayers; ++m) {
            load_block_weights(tp, kNumLayers + m, tp_dir + "/mtp_" + std::to_string(m) + ".safetensors");
        }

        // Initialize exact FP64-angle register RoPE / YaRN inverse frequencies (< 1 KiB __constant__, 0 B HBM2!)
        init_rope_inv_freq_gpu();

        c.d_win_kv_slab = alloc_gpu_buf<uint16_t>(kWinKvSlabElems, c.device_allocs, true);
        for (int b = 0; b < kTotalBlocks; ++b) {
            c.d_win_kv[b] = c.d_win_kv_slab + size_t(b) * kWindowSize * kHeadDim;
        }
        // Wave 13 / Stage I-M1 (CA-21A): lazily allocate extra per-slot SWA banks inside batch_configure()
        // only when max_batch_slots > 1 (saves +37.6 MiB/rank HBM2 in solo B=1 mode for TP3 5-GPU Cold SDMA!).
        c.d_win_kv_bank_slab = nullptr;
        for (int slot = 0; slot < batch::kMaxBatchSlots; ++slot) {
            for (int b = 0; b < kTotalBlocks; ++b) {
                c.d_win_kv_slot[slot][b] = c.d_win_kv[b];
            }
        }
        c.d_last_win_kv_slab = alloc_gpu_buf<uint16_t>(size_t(kNumLayers) * size_t(kMaxTreeNodes) * kHeadDim, c.device_allocs, true);
        for (int l = 0; l < kNumLayers; ++l) {
            c.d_last_win_kv_bf16[l] = c.d_last_win_kv_slab + size_t(l) * size_t(kMaxTreeNodes) * kHeadDim;
        }
        c.d_comp_kv_state_slab = alloc_gpu_buf<float>(kCompStateSlabElems, c.device_allocs, true);
        for (int s = 0; s < 3; ++s) {
            c.d_comp_kv_state[s]    = c.d_comp_kv_state_slab + size_t(s * 4 + 0) * kHeadDim;
            c.d_comp_score_state[s] = c.d_comp_kv_state_slab + size_t(s * 4 + 2) * kHeadDim;
            c.d_comp_kv_last[s]     = alloc_gpu_buf<float>(size_t(kMaxTreeNodes) * kHeadDim, c.device_allocs, true);
            c.d_comp_score_last[s]  = alloc_gpu_buf<float>(size_t(kMaxTreeNodes) * kHeadDim, c.device_allocs, true);
        }
        c.d_comp_kv_state_bank_slab = nullptr;
        for (int slot = 0; slot < batch::kMaxBatchSlots; ++slot) {
            for (int r2 = 0; r2 < 3; ++r2) {
                c.d_comp_kv_state_slot[slot][r2] = c.d_comp_kv_state[r2];
            }
        }
        // Wave 13 / Stage I-M1 (CA-21A): 8 x 20 B = 160 B per-row decode descriptors.
        c.d_batch_slot_desc = alloc_gpu_buf<batch::BatchDecodeSlotDesc>(batch::kMaxBatchSlots, c.device_allocs, true);
        // Wave 13 / Stage I-M2B (CA-21A.1): 512 x 20 B = 10,240 B per-row prefill / replay descriptors.
        c.d_batch_chunk_desc = alloc_gpu_buf<batch::BatchDecodeSlotDesc>(kMaxBatchPrefillRows, c.device_allocs, true);
        for (int s = 0; s < 4; ++s) {
            const size_t max_comp = (s < 3) ? size_t(max_seq_len / 2 + 64) : size_t(max_seq_len + 64);
            // Wave 11 SB-M5-P3-224G: 100% HBM2-resident compressed KV all the way to 1,048,576 tokens!
            // (+360 MiB/rank -> still leaves 1,676 / 1,678 / 2,102 MiB free HBM2 on TP3 and eliminates 100% of PCIe KV reads!)
            const size_t hot_cap  = max_comp;
            c.hot_comp_cap[s]    = static_cast<int>(hot_cap);
            c.d_comp_kv_fp4[s]   = alloc_gpu_buf<uint8_t>(hot_cap * 256u, c.device_allocs, true);
            c.d_comp_kv_e4m3[s]  = alloc_gpu_buf<uint8_t>(hot_cap * 32u,  c.device_allocs, true);
            if (max_comp > hot_cap) {
                const size_t ext_slots = max_comp - hot_cap;
                void* h_fp4 = nullptr;
                void* h_e4  = nullptr;
                DSV41_HIP_CHECK(hipHostMalloc(&h_fp4, ext_slots * 256u, hipHostMallocMapped | hipHostMallocCoherent));
                DSV41_HIP_CHECK(hipHostMalloc(&h_e4,  ext_slots * 32u,  hipHostMallocMapped | hipHostMallocCoherent));
                std::memset(h_fp4, 0, ext_slots * 256u);
                std::memset(h_e4,  0, ext_slots * 32u);
                c.host_allocs.push_back(h_fp4);
                c.host_allocs.push_back(h_e4);
                c.h_ext_comp_kv_fp4[s]  = static_cast<uint8_t*>(h_fp4);
                c.h_ext_comp_kv_e4m3[s] = static_cast<uint8_t*>(h_e4);
                void* d_fp4 = nullptr;
                void* d_e4  = nullptr;
                DSV41_HIP_CHECK(hipHostGetDevicePointer(&d_fp4, h_fp4, 0));
                DSV41_HIP_CHECK(hipHostGetDevicePointer(&d_e4,  h_e4,  0));
                c.d_ext_comp_kv_fp4[s]  = static_cast<uint8_t*>(d_fp4);
                c.d_ext_comp_kv_e4m3[s] = static_cast<uint8_t*>(d_e4);
            }
            c.d_index_k_fp4[s]   = alloc_gpu_buf<uint8_t>(max_comp * 64u,  c.device_allocs, true);
            c.d_index_k_ue8m0[s] = alloc_gpu_buf<uint8_t>(max_comp * 4u,   c.device_allocs, true);
            const size_t max_pgs = (max_comp + 127u) / 128u;
            c.ik_aabb_max_pages[s] = int(max_pgs);
            c.d_ik_aabb_lo[s]     = alloc_gpu_buf<uint16_t>(max_pgs * 128u, c.device_allocs, true);
            c.d_ik_aabb_hi[s]     = alloc_gpu_buf<uint16_t>(max_pgs * 128u, c.device_allocs, true);
            c.d_ik_aabb_valid[s]  = alloc_gpu_buf<uint8_t>(max_pgs,         c.device_allocs, true);
            c.d_ik_ball_center[s] = alloc_gpu_buf<uint16_t>(max_pgs * 128u, c.device_allocs, true);
            c.d_ik_ball_rad[s]    = alloc_gpu_buf<float>(max_pgs,           c.device_allocs, true);
        }
        c.d_ik_q_all_bf16       = alloc_gpu_buf<uint16_t>(16u * 32u * kIndexHeadDim, c.device_allocs, true);
        c.d_ik_q_all_f16        = alloc_gpu_buf<uint32_t>(16u * 32u * 64u,           c.device_allocs, true);
        c.d_ik_q_gsc_f32        = alloc_gpu_buf<float>(16u * 32u * 4u,               c.device_allocs, true);
        c.d_ik_w_all_bf16       = alloc_gpu_buf<uint16_t>(16u * 32u,                 c.device_allocs, true);
        c.d_ik_est_beta_f16     = alloc_gpu_buf<uint16_t>(16384u,                    c.device_allocs, true);
        c.d_ik_u_f32            = alloc_gpu_buf<float>(16u * 8192u,                  c.device_allocs, true);
        c.d_ik_kept_pages       = alloc_gpu_buf<int32_t>(8192u,                      c.device_allocs, true);
        c.d_ik_pilot_flags      = alloc_gpu_buf<uint8_t>(8192u,                      c.device_allocs, true);
        c.d_ik_counts           = alloc_gpu_buf<int32_t>(32u,                        c.device_allocs, true);
        c.d_ik_theta_f32        = alloc_gpu_buf<float>(16u,                          c.device_allocs, true);
        c.d_ik_local_topk_score = alloc_gpu_buf<float>(16u * 512u,                   c.device_allocs, true);
        c.d_ik_local_topk_idx   = alloc_gpu_buf<int32_t>(16u * 512u,                 c.device_allocs, true);
        c.d_ik_local_blk_score  = alloc_gpu_buf<float>(16u * 2048u,                  c.device_allocs, true);
        c.d_ik_local_blk_id     = alloc_gpu_buf<int32_t>(16u * 2048u,                c.device_allocs, true);
        c.d_ik_local_blk_cnt    = alloc_gpu_buf<int32_t>(16u,                        c.device_allocs, true);
        c.d_ik_stat_kept        = alloc_gpu_buf<uint64_t>(4u,                        c.device_allocs, true);
        c.d_ik_stat_total       = alloc_gpu_buf<uint64_t>(4u,                        c.device_allocs, true);

        const size_t M = kMaxChunkM;
        c.d_token_ids      = alloc_gpu_buf<int32_t>(M, c.device_allocs);
        c.d_h_bf16[0]      = alloc_gpu_buf<uint16_t>(M * kHcMult * kDim, c.device_allocs);
        c.d_h_bf16[1]      = alloc_gpu_buf<uint16_t>(M * kHcMult * kDim, c.device_allocs);
        c.d_pre_mix_f32[0] = alloc_gpu_buf<float>(M * kHcMult, c.device_allocs);
        c.d_pre_mix_f32[1] = alloc_gpu_buf<float>(M * kHcMult, c.device_allocs);
        c.d_post_mix_f32   = alloc_gpu_buf<float>(M * kHcMult, c.device_allocs);
        c.d_comb_mix_f32   = alloc_gpu_buf<float>(M * 16u, c.device_allocs);
        c.d_hc_rsqrt_f32   = alloc_gpu_buf<float>(M, c.device_allocs);
        c.d_hc_mixes_f32   = alloc_gpu_buf<float>(M * kHcMixDim, c.device_allocs);

        c.d_x_bf16    = alloc_gpu_buf<uint16_t>(M * kDim, c.device_allocs);
        c.d_sub_bf16  = alloc_gpu_buf<uint16_t>(M * kDim, c.device_allocs);
        c.d_part_bf16 = alloc_gpu_buf<uint16_t>(M * kDim, c.device_allocs);
        c.d_part_f32  = alloc_gpu_buf<float>(kPartF32Floats, c.device_allocs);
        // Track 8D: Deduplicate d_sum_f32 onto d_part_f32 (in-place barrier-separated HostRingAllReduce saves +50.00 MiB/rank!)
        c.d_sum_f32   = c.d_part_f32;

        c.d_fp8_act   = alloc_gpu_buf<uint8_t>(M * 12288u, c.device_allocs);
        c.d_fp8_scale = alloc_gpu_buf<uint8_t>(M * 384u, c.device_allocs);

        c.d_qkv_bf16    = alloc_gpu_buf<uint16_t>(M * kQkvConcatRows, c.device_allocs);
        c.d_qr_bf16     = alloc_gpu_buf<uint16_t>(M * kQLoraRank, c.device_allocs);
        c.d_q_bf16      = alloc_gpu_buf<uint16_t>(M * 24u * kHeadDim, c.device_allocs);
        c.d_kv_cur_bf16 = alloc_gpu_buf<uint16_t>(M * kHeadDim, c.device_allocs);
        c.d_o_bf16      = alloc_gpu_buf<uint16_t>(M * 24u * kHeadDim, c.device_allocs);
        c.d_wo_mid_bf16 = alloc_gpu_buf<uint16_t>(M * 3u * kOLoraRank, c.device_allocs);

        c.d_comp_topk_idxs  = alloc_gpu_buf<int32_t>(M * kIndexTopk, c.device_allocs);
        c.d_cand_block_mask = alloc_gpu_buf<uint32_t>(size_t(kMaxDecChunkM) * size_t(c.cand_block_stride), c.device_allocs);
        c.d_cand_block_ids  = alloc_gpu_buf<int32_t>(size_t(kMaxDecChunkM) * 2048u, c.device_allocs, true);
        c.d_cand_block_cnt  = alloc_gpu_buf<int32_t>(size_t(kMaxDecChunkM), c.device_allocs, true);
        if (tp == 0) {
            c.d_p150_wg_sync       = alloc_gpu_buf<uint32_t>(16u, c.device_allocs, true);
            c.d_dev3_stage_wg_sync = alloc_gpu_buf<uint32_t>(3u * kHlut4OffloadRingSlots * 16u, c.device_allocs, true);
        }

        c.d_comp_kv_tmp_f32    = alloc_gpu_buf<float>(M * kHeadDim, c.device_allocs);
        c.d_comp_score_tmp_f32 = alloc_gpu_buf<float>(M * kHeadDim, c.device_allocs);
        c.d_latent_bf16        = alloc_gpu_buf<uint16_t>(M * kHeadDim, c.device_allocs);

        c.d_idx_q_bf16       = alloc_gpu_buf<uint16_t>(M * 12u * kIndexHeadDim, c.device_allocs);
        c.d_idx_k_tmp_bf16   = alloc_gpu_buf<uint16_t>(M * kIndexHeadDim, c.device_allocs);
        c.d_idx_weights_bf16 = alloc_gpu_buf<uint16_t>(M * 16u, c.device_allocs);
        c.h_idx_q_stage      = alloc_pinned<uint16_t>(tp, 16u * 12u * kIndexHeadDim);
        c.h_idx_w_stage      = alloc_pinned<uint16_t>(tp, 16u * 16u);
        if (tp == 0) {
            for (int r = 0; r < 2; ++r) {
                c.d_idx_q_remote[r] = alloc_gpu_buf<uint16_t>(16u * 12u * kIndexHeadDim, c.device_allocs);
                c.d_idx_w_remote[r] = alloc_gpu_buf<uint16_t>(16u * 16u, c.device_allocs);
            }
        }

        c.d_engram_in_bf16[0] = alloc_gpu_buf<uint16_t>(M * 2048u, c.device_allocs);
        c.d_engram_in_bf16[1] = alloc_gpu_buf<uint16_t>(M * 2048u, c.device_allocs);
        c.d_image_mask        = alloc_gpu_buf<uint8_t>(M, c.device_allocs, true);

        c.d_gate_logits_f32 = alloc_gpu_buf<float>(M * kBackboneExperts, c.device_allocs);
        c.d_topk_ids        = alloc_gpu_buf<int32_t>(M * kBackboneTopk, c.device_allocs);
        c.d_topk_weights    = alloc_gpu_buf<float>(M * kBackboneTopk, c.device_allocs);
        // Alias MoE-only buffers onto strictly disjoint Attention-only d_o_bf16 (24 MiB) and d_q_bf16 (24 MiB), saving 21.0 MiB HBM2/GPU!
        c.d_sh_gateup_bf16  = c.d_o_bf16;
        c.d_x_rot_f16       = alloc_gpu_buf<uint16_t>(M * kDim, c.device_allocs);
        c.d_expert_perm     = alloc_gpu_buf<uint16_t>(size_t(kNumLayers) * size_t(kBackboneExperts), c.device_allocs);
        copy_h2d_fast(c.d_expert_perm, w11_raw_to_rank.data(),
                      size_t(kNumLayers) * size_t(kBackboneExperts) * sizeof(uint16_t));
        c.d_routed_pairs    = alloc_gpu_buf<Mi50RoutedPair>(M * kBackboneTopk, c.device_allocs);
        c.d_active_experts  = alloc_gpu_buf<int32_t>(256u, c.device_allocs);
        c.d_csr_offsets     = alloc_gpu_buf<int32_t>(257u, c.device_allocs);
        // Pass-3 Cut W11-P3.2: 2 x 3-expert (104.4 MiB) double-buffered pinned SDMA cold-expert staging (HLUT4 mode only; saves +104.4 MiB/GPU in native E8-RANS4!)
        if (!e8_rans4_moe_layers_all) {
            for (int s = 0; s < 2; ++s) {
                c.d_cold_w1[s] = alloc_gpu_buf<Hlut4Tile32x32>(size_t(Hlut4OffloadEngine::kColdSdmaBatchE) * Hlut4OffloadEngine::kUnshardedProjTiles, c.device_allocs);
                c.d_cold_w3[s] = alloc_gpu_buf<Hlut4Tile32x32>(size_t(Hlut4OffloadEngine::kColdSdmaBatchE) * Hlut4OffloadEngine::kUnshardedProjTiles, c.device_allocs);
                c.d_cold_w2[s] = alloc_gpu_buf<Hlut4Tile32x32>(size_t(Hlut4OffloadEngine::kColdSdmaBatchE) * Hlut4OffloadEngine::kUnshardedProjTiles, c.device_allocs);
                c.h_cold_stage[s] = alloc_pinned<uint8_t>(tp, size_t(Hlut4OffloadEngine::kColdSdmaBatchE) * Hlut4OffloadEngine::kUnshardedExpertBytes);
                c.h_cold_act[s]   = alloc_pinned<int32_t>(tp, 16u);
                c.h_cold_off[s]   = alloc_pinned<int32_t>(tp, 17u);
                c.h_cold_pairs[s] = alloc_pinned<Mi50RoutedPair>(tp, 4096u);
                c.d_cold_act[s]   = alloc_gpu_buf<int32_t>(16u, c.device_allocs);
                c.d_cold_off[s]   = alloc_gpu_buf<int32_t>(17u, c.device_allocs);
                c.d_cold_pairs[s] = alloc_gpu_buf<Mi50RoutedPair>(4096u, c.device_allocs);
            }
        }
        // Dedicated non-aliased intermediate scratch (3.0 MiB/rank in TP3 E8-RANS4 vs 18.0 MiB in HLUT4 -> +15.0 MiB reclaimed!)
        const size_t inter_f16_elems = e8_rans4_moe_layers_all
            ? (2048u * size_t(kSharedInterTp))
            : (4096u * size_t(kDsv41Inter));
        c.d_hlut4_inter_f16    = alloc_gpu_buf<uint16_t>(inter_f16_elems, c.device_allocs);
        c.d_hlut4_row_pair_idx = alloc_gpu_buf<int32_t>(M * 8u, c.device_allocs, true);
        c.d_hlut4_row_pair_cnt = alloc_gpu_buf<int32_t>(M,      c.device_allocs, true);
        c.d_inter_bf16      = c.d_q_bf16;
        c.d_inter_rot_f16   = c.d_q_bf16 + (M * kBackboneTopk * kSharedInterTp);
        c.d_moe_part_f32    = c.d_part_f32;
        c.d_moe_sum_f32     = c.d_sum_f32;
        c.d_p150_out_bf16   = c.d_o_bf16;

        const size_t dec_M = kMaxDecM;
        c.d_target_mean_bf16  = alloc_gpu_buf<uint16_t>(dec_M * kDim, c.device_allocs);
        c.d_main_x_bf16       = alloc_gpu_buf<uint16_t>(dec_M * kDim, c.device_allocs);
        c.d_logits_part_f32   = alloc_gpu_buf<float>(16u * size_t(c.vocab_rows), c.device_allocs);
        c.d_markov_sum_bf16   = alloc_gpu_buf<uint16_t>(64u * kMarkovRank, c.device_allocs);
        c.d_markov_logits_f32 = alloc_gpu_buf<float>(16u * size_t(c.vocab_rows), c.device_allocs);
        c.d_conf_in_bf16      = alloc_gpu_buf<uint16_t>(64u * (kDim + kMarkovRank), c.device_allocs);
        c.d_conf_out_f32      = alloc_gpu_buf<float>(64u, c.device_allocs, true);

        c.h_reduce_bf16 = alloc_pinned<uint16_t>(tp, 64u);
        c.h_reduce_f32  = alloc_pinned<float>(tp, 64u);
        c.h_logits_part    = alloc_pinned<float>(tp, 16u * size_t(c.vocab_rows));
        c.h_engram_bf16[0]     = alloc_pinned<uint16_t>(tp, M * 2048u);
        c.h_engram_bf16[1]     = alloc_pinned<uint16_t>(tp, M * 2048u);
        c.h_engram_bf16_alt[0] = alloc_pinned<uint16_t>(tp, M * 2048u);
        c.h_engram_bf16_alt[1] = alloc_pinned<uint16_t>(tp, M * 2048u);
        c.h_radix_stage    = alloc_pinned<uint8_t>(tp, 8u * 1024u * 1024u);
        c.h_radix_stage2   = alloc_pinned<uint8_t>(tp, 8u * 1024u * 1024u);
        c.h_sub_csr_off    = alloc_pinned<int32_t>(tp, 257u);
        if (tp == 0) {
            c.h_topk_ids        = alloc_pinned<int32_t>(tp, M * kBackboneTopk);
            c.h_topk_w          = alloc_pinned<float>(tp, M * kBackboneTopk);
            c.h_x_moe_bf16      = alloc_pinned<uint16_t>(tp, M * kDim);
            c.h_x_rot_f16       = alloc_pinned<uint16_t>(tp, M * kDim);
            c.h_shared_x_i8     = alloc_pinned<int8_t>(tp, M * kDim);
            c.h_shared_x_sc     = alloc_pinned<uint16_t>(tp, M * size_t(kDim / 128));
            c.h_routed_pairs    = alloc_pinned<Mi50RoutedPair>(tp, M * kBackboneTopk);
            c.h_active_exp      = alloc_pinned<int32_t>(tp, 256u);
            c.h_csr_offsets     = alloc_pinned<int32_t>(tp, 257u);
        }

        reset_r2_compressor_state_gpu(tp);

        size_t free_b = 0, total_b = 0;
        DSV41_HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
        std::printf("[DSV41_RT] MI50 tp=%d ready: vocab=[%d..%d) h_cnt=%d ih_cnt=%d HBM=%.2f / %.2f GiB used (free=%.1f MiB, max_seq_len=%d)\n",
                    tp, c.vocab_offset, c.vocab_offset + c.vocab_rows,
                    c.blocks[2].h_cnt, c.blocks[2].ih_cnt,
                    double(total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                    double(total_b) / (1024.0 * 1024.0 * 1024.0),
                    double(free_b) / (1024.0 * 1024.0),
                    max_seq_len);
        std::fflush(stdout);
    }

    // Wave 9.3 Phase B: Custom fused FP8+LUT GEMM (k_fp8_gemm_bm128_bn64 & k_fp8_grouped_wo_a_bm128_bn64)
    // beats unpack+rocBLAS across M=64..2048 by avoiding 2x FP16 weight write/readback AND leaves rb_prefill
    // free for concurrent router BF16 GEMM (2.5-3.0x faster) + HLUT2/HLUT3 expert buckets!
    inline void dispatch_fp8_gemm(
        TpRankContext& c,
        const uint8_t* d_x_fp8, const uint8_t* d_x_scale,
        const uint8_t* d_w_fp8, const uint8_t* d_w_scale,
        uint16_t* d_out_bf16, float* d_out_f32,
        int M, int N, int K, bool write_f32, bool accumulate_f32)
    {
        // Wave 10 Phase C.1 (empirical gfx906 crossovers):
        //   - wq_b  [8192/12288x1280]: HHHS beats custom FP8 by 1.39x @ M=512 and 1.48x @ M=2048!
        //   - sh_w2 [5120x768, f32]  : HHHS beats custom FP8 by 1.07x @ M>=2048!
        //   - wqkv / wo_b / sh_w13   : custom fused FP8+LUT beats unpack+HHHS across M<=4096.
        const bool is_wqb_hhhs  = (!write_f32 && N >= 8192 && K == 1280 && M >= 512);
        const bool is_shw2_hhhs = (write_f32 && !accumulate_f32 && N == kDim && K == kSharedInterTp && M >= 2048);
        const bool force_all_hhhs = (!accumulate_f32 && M >= dense_hhhs_thresh_m && N >= 1536 && K >= 768);
        if (rocblas_prefill_enabled && (is_wqb_hhhs || is_shw2_hhhs || force_all_hhhs) &&
            c.rb_prefill.run_fp8_gemm(d_x_fp8, d_x_scale, d_w_fp8, d_w_scale,
                                      d_out_bf16, d_out_f32, M, N, K, write_f32, accumulate_f32, c.stream)) {
            return;
        }
        launch_fp8_gemm(d_x_fp8, d_x_scale, d_w_fp8, d_w_scale, d_out_bf16, d_out_f32,
                        M, N, K, write_f32, accumulate_f32, c.stream);
    }

    inline void dispatch_fp8_grouped_wo_a(
        TpRankContext& c,
        const uint8_t* d_o_fp8, const uint8_t* d_o_scale,
        const uint8_t* d_wo_a_fp8, const uint8_t* d_wo_a_scale,
        uint16_t* d_out_bf16, int M, int g_cnt)
    {
        if (rocblas_prefill_enabled && M >= dense_hhhs_thresh_m &&
            c.rb_prefill.run_fp8_grouped_wo_a(d_o_fp8, d_o_scale, d_wo_a_fp8, d_wo_a_scale,
                                              d_out_bf16, M, g_cnt, c.stream)) {
            return;
        }
        launch_fp8_grouped_wo_a(d_o_fp8, d_o_scale, d_wo_a_fp8, d_wo_a_scale, d_out_bf16, M, g_cnt, c.stream);
    }

    inline void dispatch_bf16_gemm(
        TpRankContext& c,
        const uint16_t* d_x_bf16, const uint16_t* d_w_bf16,
        uint16_t* d_out_bf16, float* d_out_f32,
        int M, int N, int K, bool write_f32)
    {
        if (rocblas_prefill_enabled && c.rb_prefill.run_bf16_gemm(
                d_x_bf16, d_w_bf16, d_out_bf16, d_out_f32, M, N, K, write_f32, c.stream)) {
            return;
        }
        launch_bf16_gemm(d_x_bf16, d_w_bf16, d_out_bf16, d_out_f32, M, N, K, write_f32, c.stream);
    }

    // Out-of-place TP3 BF16 all-reduce: dst[tp] = src[0] + src[1] + src[2]
    // 100% crash-proof zero-host-sync coherent pinned DDR4 ring (0 PCIe BAR P2P reads, 0 CPU sync stalls!)
    void all_reduce_tp3_bf16(uint16_t* src0, uint16_t* src1, uint16_t* src2,
                             uint16_t* dst0, uint16_t* dst1, uint16_t* dst2,
                             size_t n_elems) {
        if (n_elems == 0) return;
        sync_tp0_if_profiling();
        const auto tar0 = std::chrono::steady_clock::now();
        uint16_t* srcs[3] = {src0, src1, src2};
        uint16_t* dsts[3] = {dst0, dst1, dst2};
        constexpr size_t kMaxBf16PerSlot = kHostArMaxWords * 2u;
        for (size_t off = 0; off < n_elems; off += kMaxBf16PerSlot) {
            const size_t tile = std::min<size_t>(kMaxBf16PerSlot, n_elems - off);
            const uint64_t seq = ++host_ar_seq;
            HostRingAllReduceSlot* slot = &h_ar_ring[(seq - 1ULL) & (kHostArRingSlots - 1ULL)];
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                launch_host_ring_allreduce_bf16(srcs[tp] + off, dsts[tp] + off, slot, tp, seq, tile, ctx[tp].stream);
            }
        }
        sync_tp0_if_profiling();
        accum_allreduce_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tar0).count();
    }

    void all_reduce_tp3_bf16_hc_post(const uint16_t* src0, const uint16_t* src1, const uint16_t* src2,
                                     int in_h_slot, int out_h_slot, int M) {
        if (M <= 0) return;
        if (size_t(M) * kDim <= kHostArMaxWords * 2u) {
            sync_tp0_if_profiling();
            const auto tar0 = std::chrono::steady_clock::now();
            const uint16_t* srcs[3] = {src0, src1, src2};
            const uint64_t seq = ++host_ar_seq;
            HostRingAllReduceSlot* slot = &h_ar_ring[(seq - 1ULL) & (kHostArRingSlots - 1ULL)];
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                launch_host_ring_allreduce_bf16_hc_post(
                    srcs[tp], c.d_h_bf16[in_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                    c.d_h_bf16[out_h_slot], slot, tp, seq, M, c.stream);
            }
            sync_tp0_if_profiling();
            accum_allreduce_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tar0).count();
            return;
        }
        all_reduce_tp3_bf16(const_cast<uint16_t*>(src0), const_cast<uint16_t*>(src1), const_cast<uint16_t*>(src2),
                            ctx[0].d_sub_bf16, ctx[1].d_sub_bf16, ctx[2].d_sub_bf16, size_t(M) * kDim);
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            launch_hc_post(c.d_sub_bf16, c.d_h_bf16[in_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                           c.d_h_bf16[out_h_slot], M, c.stream);
        }
    }

    // Out-of-place TP3 FP32 all-reduce: dst[tp] = src[0] + src[1] + src[2]
    void all_reduce_tp3_f32(float* src0, float* src1, float* src2,
                            float* dst0, float* dst1, float* dst2,
                            size_t n_elems) {
        if (n_elems == 0) return;
        sync_tp0_if_profiling();
        const auto tar0 = std::chrono::steady_clock::now();
        float* srcs[3] = {src0, src1, src2};
        float* dsts[3] = {dst0, dst1, dst2};
        for (size_t off = 0; off < n_elems; off += kHostArMaxWords) {
            const size_t tile = std::min<size_t>(kHostArMaxWords, n_elems - off);
            const uint64_t seq = ++host_ar_seq;
            HostRingAllReduceSlot* slot = &h_ar_ring[(seq - 1ULL) & (kHostArRingSlots - 1ULL)];
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                launch_host_ring_allreduce_f32(srcs[tp] + off, dsts[tp] + off, slot, tp, seq, tile, ctx[tp].stream);
            }
        }
        sync_tp0_if_profiling();
        accum_allreduce_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tar0).count();
    }

    // Wave 9.4 Phase D: TP0-only FP32 reduction (3x less PCIe traffic for CSA2 indexer scores!)
    void reduce_tp0_f32(const float* src0, const float* src1, const float* src2,
                        float* dst0, size_t n_elems) {
        if (n_elems == 0) return;
        sync_tp0_if_profiling();
        const auto tar0 = std::chrono::steady_clock::now();
        const float* srcs[3] = {src0, src1, src2};
        for (size_t off = 0; off < n_elems; off += kHostArMaxWords) {
            const size_t tile = std::min<size_t>(kHostArMaxWords, n_elems - off);
            const uint64_t seq = ++host_ar_seq;
            HostRingAllReduceSlot* slot = &h_ar_ring[(seq - 1ULL) & (kHostArRingSlots - 1ULL)];
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                launch_host_ring_reduce_tp0_f32(
                    srcs[tp] + off, (tp == 0) ? (dst0 + off) : nullptr,
                    slot, tp, seq, tile, ctx[tp].stream);
            }
        }
        sync_tp0_if_profiling();
        accum_allreduce_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tar0).count();
    }

    // Wave 9.4 Phase D.2: TP0-only FP16-wire reduction (6x less PCIe traffic vs TP3 FP32 allreduce!)
    void reduce_tp0_f16_wire(const float* src0, const float* src1, const float* src2,
                             float* dst0, size_t n_elems) {
        if (n_elems == 0) return;
        sync_tp0_if_profiling();
        const auto tar0 = std::chrono::steady_clock::now();
        const float* srcs[3] = {src0, src1, src2};
        const size_t max_tile_elems = kHostArMaxWords * 2u;
        for (size_t off = 0; off < n_elems; off += max_tile_elems) {
            const size_t tile = std::min<size_t>(max_tile_elems, n_elems - off);
            const uint64_t seq = ++host_ar_seq;
            HostRingAllReduceSlot* slot = &h_ar_ring[(seq - 1ULL) & (kHostArRingSlots - 1ULL)];
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                launch_host_ring_reduce_tp0_f16_wire(
                    srcs[tp] + off, (tp == 0) ? (dst0 + off) : nullptr,
                    slot, tp, seq, tile, ctx[tp].stream);
            }
        }
        sync_tp0_if_profiling();
        accum_allreduce_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tar0).count();
    }

    // Wave 9.4 Phase D: TP0 -> TP1,2 tiny uint32 broadcast (for top-512 indices & compact cand_block_ids!)
    void bcast_tp0_u32(uint32_t* buf0, uint32_t* buf1, uint32_t* buf2, size_t n_words) {
        if (n_words == 0) return;
        sync_tp0_if_profiling();
        const auto tar0 = std::chrono::steady_clock::now();
        uint32_t* bufs[3] = {buf0, buf1, buf2};
        for (size_t off = 0; off < n_words; off += kHostArMaxWords) {
            const size_t tile = std::min<size_t>(kHostArMaxWords, n_words - off);
            const uint64_t seq = ++host_ar_seq;
            HostRingAllReduceSlot* slot = &h_ar_ring[(seq - 1ULL) & (kHostArRingSlots - 1ULL)];
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                launch_host_ring_bcast_tp0_u32(bufs[tp] + off, slot, tp, seq, tile, ctx[tp].stream);
            }
        }
        sync_tp0_if_profiling();
        accum_allreduce_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tar0).count();
    }

    // Dumitrescu mixed-precision FP32 TP3 HostRingAllReduce + optional P150A BF16 add + FP32 mHC post -> 1 final RNE BF16 (M <= 64)
    void all_reduce_tp3_f32_hc_post(const float* src0, const float* src1, const float* src2,
                                    const uint16_t* p150_0, const uint16_t* p150_1, const uint16_t* p150_2,
                                    int in_h_slot, int out_h_slot, int M,
                                    Dsv41GpuStageRtc* rtc_tp0 = nullptr) {
        if (M <= 0) return;
        sync_tp0_if_profiling();
        const auto tar0 = std::chrono::steady_clock::now();
        const float* srcs[3] = {src0, src1, src2};
        const uint16_t* p150s[3] = {p150_0, p150_1, p150_2};
        const uint64_t seq = ++host_ar_seq;
        HostRingAllReduceSlot* slot = &h_ar_ring[(seq - 1ULL) & (kHostArRingSlots - 1ULL)];
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            launch_host_ring_allreduce_f32_hc_post(
                srcs[tp], p150s[tp], c.d_h_bf16[in_h_slot],
                c.d_post_mix_f32, c.d_comb_mix_f32, c.d_h_bf16[out_h_slot],
                slot, tp, seq, M, c.stream,
                (tp == 0) ? rtc_tp0 : nullptr);
        }
        sync_tp0_if_profiling();
        if (!rtc_tp0) {
            accum_allreduce_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tar0).count();
        }
    }

    // Wave 8.5B: Cross-sublayer fused TP3 HostRingAllReduce + mHC post + next-sublayer H_pre contraction +
    // RMSNorm + optional UE8M0/32 FP8 + optional WHT128 (M <= 16, ScratchSize == 0)
    void all_reduce_tp3_f32_mhc_fused(
        const float* src0, const float* src1, const float* src2,
        const uint16_t* p150_0, const uint16_t* p150_1, const uint16_t* p150_2,
        int in_h_slot, int out_h_slot, int M,
        const uint16_t* norm_w0, const uint16_t* norm_w1, const uint16_t* norm_w2,
        bool emit_fp8, int signs_block_id, bool emit_tp0_raw_sub, bool emit_tp0_rot_bf16,
        Dsv41GpuStageRtc* rtc_tp0 = nullptr)
    {
        if (M <= 0) return;
        sync_tp0_if_profiling();
        const auto tar0 = std::chrono::steady_clock::now();
        const float* srcs[3] = {src0, src1, src2};
        const uint16_t* p150s[3] = {p150_0, p150_1, p150_2};
        const uint16_t* norms[3] = {norm_w0, norm_w1, norm_w2};
        const uint64_t seq = ++host_ar_seq;
        HostRingAllReduceSlot* slot = &h_ar_ring[(seq - 1ULL) & (kHostArRingSlots - 1ULL)];
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            const uint64_t* signs_ptr = (!e8_rans4_moe_layers_all && signs_block_id >= 0) ? c.blocks[signs_block_id].d_signs_h : nullptr;
            launch_host_ring_allreduce_f32_mhc_fused(
                srcs[tp], p150s[tp], c.d_h_bf16[in_h_slot],
                c.d_post_mix_f32, c.d_comb_mix_f32, c.d_h_bf16[out_h_slot],
                c.d_pre_mix_f32[out_h_slot], norms[tp], c.d_x_bf16,
                (emit_tp0_raw_sub && tp == 0) ? c.d_sub_bf16 : nullptr,
                emit_fp8 ? c.d_fp8_act : nullptr,
                emit_fp8 ? c.d_fp8_scale : nullptr,
                signs_ptr,
                signs_ptr ? c.d_x_rot_f16 : nullptr,
                (signs_ptr && emit_tp0_rot_bf16 && tp == 0) ? c.d_part_bf16 : nullptr,
                kNormEps, slot, tp, seq, M, c.stream,
                (tp == 0) ? rtc_tp0 : nullptr);
        }
        sync_tp0_if_profiling();
        if (!rtc_tp0) {
            accum_allreduce_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tar0).count();
        }
    }

    // Stage I-M1 per-slot bank selection helpers (active_batch_slot < 0 keeps the legacy B=1 banks).
    inline uint16_t* win_kv_for_layer(TpRankContext& c, int block_id) const noexcept {
        if (active_batch_slot >= 0 && active_batch_slot < batch::kMaxBatchSlots) {
            return c.d_win_kv_slot[active_batch_slot][block_id];
        }
        return c.d_win_kv[block_id];
    }
    inline float* comp_kv_state_for_slot(TpRankContext& c, int r2_idx) const noexcept {
        if (active_batch_slot >= 0 && active_batch_slot < batch::kMaxBatchSlots) {
            return c.d_comp_kv_state_slot[active_batch_slot][r2_idx];
        }
        return c.d_comp_kv_state[r2_idx];
    }
    inline float* comp_score_state_for_slot(TpRankContext& c, int r2_idx) const noexcept {
        if (active_batch_slot >= 0 && active_batch_slot < batch::kMaxBatchSlots) {
            return c.d_comp_kv_state_slot[active_batch_slot][r2_idx] + 2u * size_t(kHeadDim);
        }
        return c.d_comp_score_state[r2_idx];
    }

    // Write `count` BF16 [512] rows from d_src_bf16 into ring d_win_kv[block_id] starting at global `start_pos`
    void write_ring_window_gpu(int tp, int block_id, const uint16_t* d_src_bf16, int start_pos, int count) {
        if (count <= 0) return;
        auto& c = ctx[tp];
        DSV41_HIP_CHECK(hipSetDevice(tp));
        uint16_t* win_kv = win_kv_for_layer(c, block_id);
        if (count >= kWindowSize) {
            const uint16_t* tail_src = d_src_bf16 + size_t(count - kWindowSize) * kHeadDim;
            const int end_pos = start_pos + count;
            const int cutoff = end_pos % kWindowSize;
            const int first_part = kWindowSize - cutoff;
            if (first_part > 0) {
                DSV41_HIP_CHECK(hipMemcpyAsync(win_kv + size_t(cutoff) * kHeadDim,
                                               tail_src, size_t(first_part) * kHeadDim * sizeof(uint16_t),
                                               hipMemcpyDeviceToDevice, c.stream));
            }
            if (cutoff > 0) {
                DSV41_HIP_CHECK(hipMemcpyAsync(win_kv,
                                               tail_src + size_t(first_part) * kHeadDim,
                                               size_t(cutoff) * kHeadDim * sizeof(uint16_t),
                                               hipMemcpyDeviceToDevice, c.stream));
            }
        } else {
            const int slot0 = start_pos % kWindowSize;
            const int first_part = std::min(count, kWindowSize - slot0);
            DSV41_HIP_CHECK(hipMemcpyAsync(win_kv + size_t(slot0) * kHeadDim,
                                           d_src_bf16, size_t(first_part) * kHeadDim * sizeof(uint16_t),
                                           hipMemcpyDeviceToDevice, c.stream));
            if (count > first_part) {
                DSV41_HIP_CHECK(hipMemcpyAsync(win_kv,
                                               d_src_bf16 + size_t(first_part) * kHeadDim,
                                               size_t(count - first_part) * kHeadDim * sizeof(uint16_t),
                                               hipMemcpyDeviceToDevice, c.stream));
            }
        }
    }

    // CA-21A.1 batch-aware ring commit: row m's current KV row goes into its own per-slot SWA bank
    // ring at ring index `desc[m].pos % kWindowSize`. Slot 0 aliases the legacy ring; slots 1..7 live
    // in d_win_kv_bank_slab. Used only when a per-row descriptor is supplied.
    void write_ring_window_gpu_batch(int tp, int block_id, const uint16_t* d_src_bf16,
                                     const batch::BatchDecodeSlotDesc* slot_desc, int M) {
        if (M <= 0 || slot_desc == nullptr) return;
        auto& c = ctx[tp];
        DSV41_HIP_CHECK(hipSetDevice(tp));
        for (int m = 0; m < M; ++m) {
            const int slot = static_cast<int>(slot_desc[m].slot_id);
            if (slot < 0 || slot >= batch::kMaxBatchSlots) continue;
            uint16_t* win_kv = c.d_win_kv_slot[slot][block_id];
            if (win_kv == nullptr) continue;
            const int slot0 = slot_desc[m].pos % kWindowSize;
            DSV41_HIP_CHECK(hipMemcpyAsync(win_kv + size_t(slot0) * kHeadDim,
                                           d_src_bf16 + size_t(m) * kHeadDim,
                                           size_t(kHeadDim) * sizeof(uint16_t),
                                           hipMemcpyDeviceToDevice, c.stream));
        }
    }

    // Run Layer 20 Compressor + Indexer.k ONLY (used for strict CED 20-layer encoder chunks!)
    void forward_layer20_compressor_only(int h_slot, int start_pos, int M) {
        constexpr int l20 = 20;
        constexpr int kv_slot = 3;
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            const auto& b = c.blocks[l20];
            launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[h_slot], c.d_pre_mix_f32[h_slot], b.d_attn_norm,
                                       c.d_x_bf16, nullptr, M, kNormEps, c.stream);

            // r=1 latent: norm(wkv(x))
            launch_bf16_gemm(c.d_x_bf16, b.d_comp_wkv, c.d_latent_bf16, nullptr, M, kHeadDim, kDim, false, c.stream);
            launch_rmsnorm_bf16(c.d_latent_bf16, b.d_comp_norm, c.d_latent_bf16, M, kHeadDim, kNormEps, c.stream);

            // Packed 68 B/slot Indexer k_cache (uses unrotated latent!)
            launch_bf16_gemm(c.d_latent_bf16, b.d_idx_wk, c.d_idx_k_tmp_bf16, nullptr, M, kIndexHeadDim, kHeadDim, false, c.stream);
            launch_rmsnorm_bf16(c.d_idx_k_tmp_bf16, b.d_idx_k_norm, c.d_idx_k_tmp_bf16, M, kIndexHeadDim, kNormEps, c.stream);
            if (pre_rope_cap != nullptr) {
                pre_rope_cap->lat[tp][kv_slot].resize(size_t(M) * size_t(kHeadDim));
                pre_rope_cap->idxk[tp][kv_slot].resize(size_t(M) * size_t(kIndexHeadDim));
                DSV41_HIP_CHECK(hipMemcpyAsync(pre_rope_cap->lat[tp][kv_slot].data(), c.d_latent_bf16,
                                               size_t(M) * size_t(kHeadDim) * sizeof(uint16_t),
                                               hipMemcpyDeviceToHost, c.stream));
                DSV41_HIP_CHECK(hipMemcpyAsync(pre_rope_cap->idxk[tp][kv_slot].data(), c.d_idx_k_tmp_bf16,
                                               size_t(M) * size_t(kIndexHeadDim) * sizeof(uint16_t),
                                               hipMemcpyDeviceToHost, c.stream));
            }
            launch_rope_tail64_bf16(c.d_idx_k_tmp_bf16, true, M, 1, kIndexHeadDim, start_pos, 1, false, c.stream);
            launch_pack_index_k_fp4_ue8m0_32(c.d_idx_k_tmp_bf16, c.d_index_k_fp4[kv_slot], c.d_index_k_ue8m0[kv_slot],
                                             start_pos, M, c.stream);
            launch_ik_update_aabb128(c.d_index_k_fp4[kv_slot], c.d_index_k_ue8m0[kv_slot],
                                     c.d_ik_aabb_lo[kv_slot], c.d_ik_aabb_hi[kv_slot], c.d_ik_aabb_valid[kv_slot],
                                     start_pos, M, c.ik_aabb_max_pages[kv_slot], c.stream,
                                     c.d_ik_ball_center[kv_slot], c.d_ik_ball_rad[kv_slot]);

            // Compress KV cache (RoPE + FP4/E4M3_16)
            launch_rope_tail64_bf16(c.d_latent_bf16, true, M, 1, kHeadDim, start_pos, 1, false, c.stream);
            launch_pack_compress_kv_fp4_e4m3_16(c.d_latent_bf16, c.d_comp_kv_fp4[kv_slot], c.d_comp_kv_e4m3[kv_slot],
                                                start_pos, M, c.stream,
                                                c.d_ext_comp_kv_fp4[kv_slot], c.d_ext_comp_kv_e4m3[kv_slot],
                                                c.hot_comp_cap[kv_slot]);
        }
    }

    // Run full Backbone Attention for layer `l` (0..39) + mHC post into `out_h_slot` (single final RNE BF16 for M <= 64!)
    void forward_backbone_attention(
        int l,
        int start_pos,
        int M,
        int in_h_slot,
        int out_h_slot,
        int chunk_swa_floor,
        bool commit_window_immediately,
        bool skip_global_kv_write,
        int& io_shared_k_comp,
        TreeAncMask256 tree_anc_mask = {},
        uint64_t tree_depth_nibbles = 0ULL,
        uint64_t tree_parent_nibbles = 0ULL,
        bool x_and_fp8_precomputed = false,
        bool fuse_to_ffn_norm = false,
        const batch::BatchDecodeSlotDesc* slot_desc = nullptr)
    {
        // Wave 13 / Stage I-M2B (CA-21A.1): non-null per-row descriptor selects arena_base_tok global
        // addressing, per-row logical positions and per-slot SWA / r=2 state banks. Null preserves
        // the legacy contiguous scalar behavior bit-for-bit.
        const bool desc_mode = (slot_desc != nullptr);
        const bool is_tree = tree_anc_mask.active();
        const int ratio = kCompressRatios[l];
        const int kv_slot = kv_source_slot_for_layer(l);
        int n_lat = 0;
        const int lat_slot_base = (ratio > 0) ? (start_pos / ratio) : 0;
        int T_comp = (ratio > 0)
            ? (is_tree ? (lat_slot_base + M) : ((start_pos + M) / ratio))
            : 0;
        if (desc_mode && ratio > 0) {
            // Kernel contract: T_comp is the GLOBAL compressed upper bound across active rows.
            int t_global = 0;
            for (int m = 0; m < M; ++m) {
                const int64_t g_tok = int64_t(slot_desc[m].arena_base_tok) + int64_t(slot_desc[m].pos);
                const int t_row = static_cast<int>((g_tok + 1) / ratio);
                if (t_row > t_global) t_global = t_row;
            }
            T_comp = t_global;
        }
        const int K_comp = (ratio > 0) ? std::min(kIndexTopk, T_comp) : 0;
        const int swa_floor = std::max(chunk_swa_floor, (l >= 20) ? win_valid_from_20_39 : 0);
        sync_tp0_if_profiling();
        const auto t_att0 = std::chrono::steady_clock::now();
        double hsi_delta_ms = 0.0;

        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            const auto& b = c.blocks[l];
            const bool use_comp_yarn = (ratio > 0);

            // Fused [wq_a; wkv] [1792, 5120] + fused split_qkv_norm_rope_quant!
            if (!x_and_fp8_precomputed) {
                launch_act_quant_ue8m0_32(c.d_x_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, M, kDim, false, c.stream);
            }
            dispatch_fp8_gemm(c, c.d_fp8_act, c.d_fp8_scale, b.d_wqkv_w, b.d_wqkv_s, c.d_qkv_bf16, nullptr,
                              M, kQkvConcatRows, kDim, false, false);
            launch_split_qkv_norm_rope_quant(c.d_qkv_bf16, b.d_q_norm, b.d_kv_norm, use_comp_yarn,
                                             c.d_qr_bf16, c.d_kv_cur_bf16, M, start_pos, kNormEps, c.stream,
                                             tree_anc_mask, tree_depth_nibbles, slot_desc);

            // Quantize qr [M, 1280] (reused by wq_b AND indexer.wq_b!)
            launch_act_quant_ue8m0_32(c.d_qr_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, M, kQLoraRank, false, c.stream);
            dispatch_fp8_gemm(c, c.d_fp8_act, c.d_fp8_scale, b.d_wq_b_w, b.d_wq_b_s, c.d_q_bf16, nullptr,
                              M, b.h_cnt * kHeadDim, kQLoraRank, false, false);
            launch_rope_tail64_bf16(c.d_q_bf16, use_comp_yarn, M, b.h_cnt, kHeadDim, start_pos, 1, false, c.stream,
                                    tree_anc_mask, tree_depth_nibbles, slot_desc);

            // Compressor pre-RoPE latent (skipped during SWA Bounded Replay when Global KV already restored!)
            if (b.is_kv_source && !skip_global_kv_write) {
                if (ratio == 1) {
                    dispatch_bf16_gemm(c, c.d_x_bf16, b.d_comp_wkv, c.d_latent_bf16, nullptr, M, kHeadDim, kDim, false);
                    launch_rmsnorm_bf16(c.d_latent_bf16, b.d_comp_norm, c.d_latent_bf16, M, kHeadDim, kNormEps, c.stream);
                    n_lat = M;
                } else {
                    const int r2_idx = kv_slot;  // 0, 1, 2
                    float* comp_kv_state    = comp_kv_state_for_slot(c, r2_idx);
                    float* comp_score_state = comp_score_state_for_slot(c, r2_idx);
                    // CA-21A.1: per-row descriptor rows address slot 0 via the legacy state pointers and
                    // slots 1..7 via the slot-1 bank base pointers already offset to this layer's r2_idx.
                    float* comp_kv_bank_layer = nullptr;
                    float* comp_score_bank_layer = nullptr;
                    if (desc_mode) {
                        comp_kv_state = c.d_comp_kv_state[r2_idx];
                        comp_score_state = c.d_comp_score_state[r2_idx];
                        if (c.d_comp_kv_state_bank_slab != nullptr) {
                            comp_kv_bank_layer = c.d_comp_kv_state_bank_slab +
                                size_t(r2_idx * 4) * size_t(kHeadDim);
                            comp_score_bank_layer = c.d_comp_kv_state_bank_slab +
                                size_t(r2_idx * 4 + 2) * size_t(kHeadDim);
                        }
                    }
                    dispatch_bf16_gemm(c, c.d_x_bf16, b.d_comp_wkv, nullptr, c.d_comp_kv_tmp_f32, M, kHeadDim, kDim, true);
                    dispatch_bf16_gemm(c, c.d_x_bf16, b.d_comp_wgate, nullptr, c.d_comp_score_tmp_f32, M, kHeadDim, kDim, true);
                    if (!commit_window_immediately) {
                        DSV41_HIP_CHECK(hipMemcpyAsync(c.d_comp_kv_last[r2_idx], c.d_comp_kv_tmp_f32,
                                                       size_t(M) * kHeadDim * sizeof(float),
                                                       hipMemcpyDeviceToDevice, c.stream));
                        DSV41_HIP_CHECK(hipMemcpyAsync(c.d_comp_score_last[r2_idx], c.d_comp_score_tmp_f32,
                                                       size_t(M) * kHeadDim * sizeof(float),
                                                       hipMemcpyDeviceToDevice, c.stream));
                    }
                    if (is_tree && !desc_mode) {
                        launch_compressor_r2_tree_pool(c.d_comp_kv_tmp_f32, c.d_comp_score_tmp_f32,
                                                       comp_kv_state, comp_score_state,
                                                       c.d_latent_bf16, start_pos, M,
                                                       tree_depth_nibbles, tree_parent_nibbles, c.stream);
                        n_lat = M;
                    } else {
                        n_lat = launch_compressor_r2_pool(c.d_comp_kv_tmp_f32, c.d_comp_score_tmp_f32,
                                                          comp_kv_state, comp_score_state,
                                                          c.d_latent_bf16, start_pos, M, c.stream,
                                                          comp_kv_bank_layer, comp_score_bank_layer,
                                                          slot_desc);
                        if (desc_mode) n_lat = M;  // per-input-row layout (even rows zeroed)
                    }
                    if (n_lat > 0) {
                        launch_rmsnorm_bf16(c.d_latent_bf16, b.d_comp_norm, c.d_latent_bf16, n_lat, kHeadDim, kNormEps, c.stream);
                    }
                }
            }

            // Indexer key update + Q/weights preparation (if index_source)
            if (b.is_index_source) {
                if (b.is_kv_source && !skip_global_kv_write && n_lat > 0) {
                    launch_bf16_gemm(c.d_latent_bf16, b.d_idx_wk, c.d_idx_k_tmp_bf16, nullptr,
                                     n_lat, kIndexHeadDim, kHeadDim, false, c.stream);
                    launch_rmsnorm_bf16(c.d_idx_k_tmp_bf16, b.d_idx_k_norm, c.d_idx_k_tmp_bf16,
                                        n_lat, kIndexHeadDim, kNormEps, c.stream);
                    if (pre_rope_cap != nullptr && kv_slot >= 0 && kv_slot < 4) {
                        pre_rope_cap->lat[tp][kv_slot].resize(size_t(n_lat) * size_t(kHeadDim));
                        pre_rope_cap->idxk[tp][kv_slot].resize(size_t(n_lat) * size_t(kIndexHeadDim));
                        DSV41_HIP_CHECK(hipMemcpyAsync(pre_rope_cap->lat[tp][kv_slot].data(), c.d_latent_bf16,
                                                       size_t(n_lat) * size_t(kHeadDim) * sizeof(uint16_t),
                                                       hipMemcpyDeviceToHost, c.stream));
                        DSV41_HIP_CHECK(hipMemcpyAsync(pre_rope_cap->idxk[tp][kv_slot].data(), c.d_idx_k_tmp_bf16,
                                                       size_t(n_lat) * size_t(kIndexHeadDim) * sizeof(uint16_t),
                                                       hipMemcpyDeviceToHost, c.stream));
                    }
                    launch_rope_tail64_bf16(c.d_idx_k_tmp_bf16, true,
                                            n_lat, 1, kIndexHeadDim,
                                            is_tree ? start_pos : (lat_slot_base * ratio),
                                            ratio, false, c.stream, tree_anc_mask, tree_depth_nibbles,
                                            slot_desc);
                    launch_pack_index_k_fp4_ue8m0_32(c.d_idx_k_tmp_bf16,
                                                     c.d_index_k_fp4[kv_slot], c.d_index_k_ue8m0[kv_slot],
                                                     lat_slot_base, n_lat, c.stream,
                                                     slot_desc, ratio);
                    if (commit_window_immediately) {
                        launch_ik_update_aabb128(c.d_index_k_fp4[kv_slot], c.d_index_k_ue8m0[kv_slot],
                                                 c.d_ik_aabb_lo[kv_slot], c.d_ik_aabb_hi[kv_slot], c.d_ik_aabb_valid[kv_slot],
                                                 lat_slot_base, n_lat, c.ik_aabb_max_pages[kv_slot], c.stream,
                                                 c.d_ik_ball_center[kv_slot], c.d_ik_ball_rad[kv_slot],
                                                 slot_desc, ratio, desc_mode ? M : 0);
                    } else if (!desc_mode && c.d_ik_aabb_valid[kv_slot] != nullptr) {
                        const int pb = std::max(0, lat_slot_base >> 7);
                        const int pe = std::min(c.ik_aabb_max_pages[kv_slot], (lat_slot_base + n_lat + 127) >> 7);
                        if (pe > pb) {
                            DSV41_HIP_CHECK(hipMemsetAsync(c.d_ik_aabb_valid[kv_slot] + pb, 0, size_t(pe - pb), c.stream));
                        }
                    }
                }
                if (T_comp > 0) {
                    dispatch_fp8_gemm(c, c.d_fp8_act, c.d_fp8_scale, b.d_idx_wq_b_w, b.d_idx_wq_b_s, c.d_idx_q_bf16, nullptr,
                                      M, b.ih_cnt * kIndexHeadDim, kQLoraRank, false, false);
                    launch_rope_tail64_bf16(c.d_idx_q_bf16, true,
                                            M, b.ih_cnt, kIndexHeadDim, start_pos, 1, false, c.stream,
                                            tree_anc_mask, tree_depth_nibbles, slot_desc);
                    launch_fp4_quant_dequant_ue8m0_32_inplace(c.d_idx_q_bf16, M * b.ih_cnt, kIndexHeadDim, c.stream);
                    launch_bf16_gemm(c.d_x_bf16, b.d_idx_weights_proj, c.d_idx_weights_bf16, nullptr,
                                     M, b.ih_cnt, kDim, false, c.stream);
                }
            }
        }
        if (sync_timers) {
            sync_tp0_if_profiling();
            sub_att_qkv_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_att0).count();
        }
        prefill_xray.mark(l, 1, ctx[0].stream);

        // Wave 9.4 Phase D: Compact mode==2 candidate scoring (21.25x faster @ 340K, 64x @ 1M) +
        // TP0-only FP32 reduction (3x less PCIe) + 60-CU Split-KV exact top-K + tiny TP0->TP1,2 u32 broadcast!
        if (ctx[0].blocks[l].is_index_source) {
            io_shared_k_comp = K_comp;
            if (T_comp > 0) {
                sync_tp0_if_profiling();
                const auto t_hsi0 = std::chrono::steady_clock::now();
                const int mode = (l == kCandSourceLayer) ? 1 : ((l > kCandSourceLayer) ? 2 : 0);
                // Wave 13 / Stage I-M4 (CA-21D): export the live P150A L1 KDL EST FP16 beta log-bias and
                // FLAG_TAINTED page mask for this layer to the MI50 32-head page scorers. The EST pointer
                // stays nullptr (baseline null path) while the EST is inactive or --kvblk-v2 is in force.
                bool kdl_beta_ready = false;
                const uint32_t kdl_taint_mask = export_kdl_est_beta_to_gpu(l, T_comp, kdl_beta_ready);

                if (mode == 2) {
                    const int K_cand = std::min((T_comp + 7) & ~7, 16384);
                    const int max_sub_m = std::max(
                        1, std::min(M, static_cast<int>(kPartF32Floats / size_t(K_cand + 64))));
                    for (int m0 = 0; m0 < M; m0 += max_sub_m) {
                        const int sub_m = std::min(max_sub_m, M - m0);
                        for (int tp = 0; tp < 3; ++tp) {
                            DSV41_HIP_CHECK(hipSetDevice(tp));
                            auto& c = ctx[tp];
                            const auto& b = c.blocks[l];
                            launch_w94_indexer_score_cand(
                                c.d_idx_q_bf16 + size_t(m0) * size_t(b.ih_cnt) * kIndexHeadDim,
                                c.d_index_k_fp4[kv_slot],
                                c.d_index_k_ue8m0[kv_slot],
                                c.d_idx_weights_bf16 + size_t(m0) * size_t(b.ih_cnt),
                                c.d_cand_block_ids + size_t(m0) * 2048u,
                                c.d_cand_block_cnt + size_t(m0),
                                c.d_part_f32,
                                sub_m, b.ih_cnt, T_comp, K_cand, c.stream,
                                desc_mode ? (slot_desc + m0) : nullptr, ratio);
                        }
                        reduce_tp0_f16_wire(ctx[0].d_part_f32, ctx[1].d_part_f32, ctx[2].d_part_f32,
                                            ctx[0].d_sum_f32, size_t(sub_m) * size_t(K_cand));
                        {
                            DSV41_HIP_CHECK(hipSetDevice(0));
                            auto& c0 = ctx[0];
                            launch_w94_indexer_cand_topk(
                                c0.d_sum_f32,
                                c0.d_cand_block_ids + size_t(m0) * 2048u,
                                c0.d_cand_block_cnt + size_t(m0),
                                c0.d_comp_topk_idxs + size_t(m0) * size_t(K_comp),
                                sub_m, T_comp, K_cand,
                                is_tree ? start_pos : (start_pos + m0),
                                ratio, K_comp, c0.stream,
                                tree_anc_mask, tree_depth_nibbles, m0,
                                desc_mode ? (slot_desc + m0) : nullptr);
                        }
                        bcast_tp0_u32(
                            reinterpret_cast<uint32_t*>(ctx[0].d_comp_topk_idxs + size_t(m0) * size_t(K_comp)),
                            reinterpret_cast<uint32_t*>(ctx[1].d_comp_topk_idxs + size_t(m0) * size_t(K_comp)),
                            reinterpret_cast<uint32_t*>(ctx[2].d_comp_topk_idxs + size_t(m0) * size_t(K_comp)),
                            size_t(sub_m) * size_t(K_comp));
                    }
                } else if (use_ik_sub_aabb && M <= 16 && T_comp >= 16384 &&
                           ctx[0].d_ik_aabb_lo[kv_slot] != nullptr && h_ar_ring != nullptr) {
                    // Wave 11 Stage C (Cut C-4): Direct 1-Pass TP3 T_comp/3 32-Head HSI + 60-CU 12-Bit Histogram Top-K
                    // (100% exact all-key scoring sharded T_comp/3 across TP3; 0 AABB overhead & 1 fewer HostRing barrier;
                    //  set DSV41_IK_USE_AABB=1 to force 2-phase IkSubAabb128 pilot+rem pruning.)
                    static const bool force_ik_aabb = (std::getenv("DSV41_IK_USE_AABB") != nullptr &&
                                                       std::getenv("DSV41_IK_USE_AABB")[0] == '1');
                    const int n_pages = (T_comp + 127) / 128;
                    const int p_cuts[4] = {0, n_pages / 3, (2 * n_pages) / 3, n_pages};

                    const uint64_t seq_ag = ++host_ar_seq;
                    HostRingAllReduceSlot* slot_ag = &h_ar_ring[(seq_ag - 1ULL) & (kHostArRingSlots - 1ULL)];
                    if (!force_ik_aabb) {
                        for (int tp = 0; tp < 3; ++tp) {
                            DSV41_HIP_CHECK(hipSetDevice(tp));
                            auto& c = ctx[tp];
                            launch_ik_allgather_qw_tp3(
                                c.d_idx_q_bf16, c.d_idx_weights_bf16,
                                c.d_ik_q_all_bf16, c.d_ik_w_all_bf16,
                                slot_ag, tp, seq_ag, M, c.stream,
                                c.d_ik_q_all_f16, c.d_ik_q_gsc_f32,
                                (tp == 0 && rtc_active_in_chunk) ? d_stage_rtc : nullptr);
                            const int p_beg = p_cuts[tp];
                            const int local_pages = p_cuts[tp + 1] - p_beg;
                            launch_ik_direct_tp3_score_and_topk(
                                c.d_ik_q_all_f16, c.d_ik_q_gsc_f32,
                                c.d_index_k_fp4[kv_slot], c.d_index_k_ue8m0[kv_slot],
                                c.d_ik_w_all_bf16,
                                c.d_part_f32, reinterpret_cast<uint32_t*>(c.d_fp8_act),
                                c.d_ik_local_topk_score, c.d_ik_local_topk_idx,
                                c.d_ik_local_blk_score, c.d_ik_local_blk_id, c.d_ik_local_blk_cnt,
                                M, T_comp, p_beg, local_pages,
                                start_pos, ratio, mode, K_comp,
                                tree_anc_mask, tree_depth_nibbles, 0, c.stream, slot_desc,
                                (kdl_beta_ready ? c.d_ik_est_beta_f16 : nullptr), kdl_taint_mask);
                        }
                    } else {
                        const int P_pilot = (mode == 1) ? 136 : 24;
                        const int safe_causal_slots = start_pos / ratio;
                        for (int tp = 0; tp < 3; ++tp) {
                            DSV41_HIP_CHECK(hipSetDevice(tp));
                            auto& c = ctx[tp];
                            launch_ik_allgather_qw_tp3(
                                c.d_idx_q_bf16, c.d_idx_weights_bf16,
                                c.d_ik_q_all_bf16, c.d_ik_w_all_bf16,
                                slot_ag, tp, seq_ag, M, c.stream,
                                c.d_ik_q_all_f16, c.d_ik_q_gsc_f32,
                                (tp == 0 && rtc_active_in_chunk) ? d_stage_rtc : nullptr);
                            const int p_beg = p_cuts[tp];
                            const int local_pages = p_cuts[tp + 1] - p_beg;
                            launch_ik_sub_aabb_bound_32h(
                                c.d_ik_q_all_bf16, c.d_ik_w_all_bf16,
                                c.d_ik_aabb_lo[kv_slot], c.d_ik_aabb_hi[kv_slot], c.d_ik_aabb_valid[kv_slot],
                                c.d_ik_u_f32, M, p_beg, local_pages, safe_causal_slots, c.stream,
                                c.d_ik_ball_center[kv_slot], c.d_ik_ball_rad[kv_slot],
                                slot_desc, ratio);
                            launch_ik_select_pilot_pages(
                                c.d_ik_u_f32, c.d_ik_u_f32 + size_t(M) * size_t(local_pages),
                                c.d_ik_kept_pages, c.d_ik_pilot_flags, c.d_ik_counts,
                                M, p_beg, local_pages, P_pilot, c.stream);
                            launch_ik_score_pages_32h(
                                c.d_ik_q_all_bf16, c.d_index_k_fp4[kv_slot], c.d_index_k_ue8m0[kv_slot],
                                c.d_ik_w_all_bf16, c.d_ik_kept_pages, c.d_ik_counts,
                                c.d_part_f32, M, T_comp, local_pages, /*is_rem_phase=*/false, c.stream,
                                c.d_ik_q_all_f16, c.d_ik_q_gsc_f32, slot_desc, ratio,
                                (kdl_beta_ready ? c.d_ik_est_beta_f16 : nullptr), kdl_taint_mask);
                            launch_ik_pilot_theta(
                                c.d_part_f32, c.d_ik_kept_pages, c.d_ik_counts,
                                reinterpret_cast<float*>(c.d_fp8_act), c.d_ik_theta_f32,
                                M, T_comp, local_pages, P_pilot, start_pos, ratio, mode, K_comp,
                                tree_anc_mask, tree_depth_nibbles, 0, c.stream, slot_desc);
                        }

                        const uint64_t seq_th = ++host_ar_seq;
                        HostRingAllReduceSlot* slot_th = &h_ar_ring[(seq_th - 1ULL) & (kHostArRingSlots - 1ULL)];
                        for (int tp = 0; tp < 3; ++tp) {
                            DSV41_HIP_CHECK(hipSetDevice(tp));
                            auto& c = ctx[tp];
                            const int p_beg = p_cuts[tp];
                            const int local_pages = p_cuts[tp + 1] - p_beg;
                            launch_ik_max_theta_tp3(c.d_ik_theta_f32, slot_th, tp, seq_th, M, c.stream);
                            launch_ik_filter_rem_pages(
                                c.d_ik_u_f32, c.d_ik_theta_f32, c.d_ik_pilot_flags,
                                c.d_ik_kept_pages, c.d_ik_counts,
                                c.d_ik_stat_kept + kv_slot, c.d_ik_stat_total + kv_slot,
                                M, p_beg, local_pages, c.stream, slot_desc, ratio);
                            launch_ik_score_pages_32h(
                                c.d_ik_q_all_bf16, c.d_index_k_fp4[kv_slot], c.d_index_k_ue8m0[kv_slot],
                                c.d_ik_w_all_bf16, c.d_ik_kept_pages, c.d_ik_counts,
                                c.d_part_f32, M, T_comp, local_pages, /*is_rem_phase=*/true, c.stream,
                                c.d_ik_q_all_f16, c.d_ik_q_gsc_f32, slot_desc, ratio,
                                (kdl_beta_ready ? c.d_ik_est_beta_f16 : nullptr), kdl_taint_mask);
                            launch_ik_local_extract_topk(
                                c.d_part_f32, c.d_ik_kept_pages, c.d_ik_counts,
                                reinterpret_cast<float*>(c.d_fp8_act),
                                c.d_ik_local_topk_score, c.d_ik_local_topk_idx,
                                c.d_ik_local_blk_score, c.d_ik_local_blk_id, c.d_ik_local_blk_cnt,
                                M, T_comp, local_pages, start_pos, ratio, mode, K_comp,
                                tree_anc_mask, tree_depth_nibbles, 0, c.stream, slot_desc);
                        }
                    }

                    const uint64_t seq_mg = ++host_ar_seq;
                    HostRingAllReduceSlot* slot_mg = &h_ar_ring[(seq_mg - 1ULL) & (kHostArRingSlots - 1ULL)];
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        launch_ik_tp3_merge_topk(
                            c.d_ik_local_topk_score, c.d_ik_local_topk_idx,
                            c.d_ik_local_blk_score, c.d_ik_local_blk_id, c.d_ik_local_blk_cnt,
                            reinterpret_cast<float*>(c.d_fp8_act),
                            c.d_comp_topk_idxs,
                            (mode == 1) ? c.d_cand_block_mask : nullptr,
                            c.cand_block_stride,
                            (mode == 1) ? c.d_cand_block_ids : nullptr,
                            (mode == 1) ? c.d_cand_block_cnt : nullptr,
                            slot_mg, tp, seq_mg, M, T_comp, mode, K_comp, c.stream,
                            (tp == 0 && rtc_active_in_chunk) ? d_stage_rtc : nullptr);
                    }
                } else {
                    const size_t floats_per_row = size_t(T_comp) + size_t((T_comp + 7) / 8) + 64u;
                    const int max_sub_m = std::max(
                        1, std::min({M, kMaxDecChunkM, static_cast<int>(kPartF32Floats / floats_per_row)}));
                    for (int m0 = 0; m0 < M; m0 += max_sub_m) {
                        const int sub_m = std::min(max_sub_m, M - m0);
                        for (int tp = 0; tp < 3; ++tp) {
                            DSV41_HIP_CHECK(hipSetDevice(tp));
                            auto& c = ctx[tp];
                            const auto& b = c.blocks[l];
                            launch_indexer_score(
                                c.d_idx_q_bf16 + size_t(m0) * size_t(b.ih_cnt) * kIndexHeadDim,
                                c.d_index_k_fp4[kv_slot],
                                c.d_index_k_ue8m0[kv_slot],
                                c.d_idx_weights_bf16 + size_t(m0) * size_t(b.ih_cnt),
                                c.d_part_f32,
                                sub_m, b.ih_cnt, T_comp, c.stream,
                                false, false, desc_mode ? (slot_desc + m0) : nullptr, ratio);
                        }
                        reduce_tp0_f16_wire(ctx[0].d_part_f32, ctx[1].d_part_f32, ctx[2].d_part_f32,
                                            ctx[0].d_sum_f32, size_t(sub_m) * size_t(T_comp));
                        {
                            DSV41_HIP_CHECK(hipSetDevice(0));
                            auto& c0 = ctx[0];
                            uint32_t* cand_ptr = (mode == 0)
                                ? nullptr
                                : (c0.d_cand_block_mask + size_t(m0) * size_t(c0.cand_block_stride));
                            int32_t* cid_ptr = (mode == 0)
                                ? c0.d_cand_block_ids
                                : (c0.d_cand_block_ids + size_t(m0) * 2048u);
                            int32_t* ccnt_ptr = (mode == 0)
                                ? nullptr
                                : (c0.d_cand_block_cnt + size_t(m0));
                            launch_indexer_candidates_and_topk(
                                c0.d_sum_f32,
                                cand_ptr,
                                c0.cand_block_stride,
                                c0.d_comp_topk_idxs + size_t(m0) * size_t(K_comp),
                                sub_m, T_comp,
                                is_tree ? start_pos : (start_pos + m0),
                                ratio, mode, K_comp, c0.stream,
                                tree_anc_mask, tree_depth_nibbles, m0,
                                cid_ptr, ccnt_ptr,
                                desc_mode ? (slot_desc + m0) : nullptr);
                        }
                        bcast_tp0_u32(
                            reinterpret_cast<uint32_t*>(ctx[0].d_comp_topk_idxs + size_t(m0) * size_t(K_comp)),
                            reinterpret_cast<uint32_t*>(ctx[1].d_comp_topk_idxs + size_t(m0) * size_t(K_comp)),
                            reinterpret_cast<uint32_t*>(ctx[2].d_comp_topk_idxs + size_t(m0) * size_t(K_comp)),
                            size_t(sub_m) * size_t(K_comp));
                        if (mode == 1) {
                            bcast_tp0_u32(
                                reinterpret_cast<uint32_t*>(ctx[0].d_cand_block_ids + size_t(m0) * 2048u),
                                reinterpret_cast<uint32_t*>(ctx[1].d_cand_block_ids + size_t(m0) * 2048u),
                                reinterpret_cast<uint32_t*>(ctx[2].d_cand_block_ids + size_t(m0) * 2048u),
                                size_t(sub_m) * 2048u);
                            bcast_tp0_u32(
                                reinterpret_cast<uint32_t*>(ctx[0].d_cand_block_cnt + size_t(m0)),
                                reinterpret_cast<uint32_t*>(ctx[1].d_cand_block_cnt + size_t(m0)),
                                reinterpret_cast<uint32_t*>(ctx[2].d_cand_block_cnt + size_t(m0)),
                                size_t(sub_m));
                        }
                    }
                }
                sync_tp0_if_profiling();
                hsi_delta_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hsi0).count();
                accum_hsi_ms += hsi_delta_ms;
            }
        }
        prefill_xray.mark(l, 2, ctx[0].stream);

        // Pack new compressed KV latents + In-place Ring SWA/CSA2 Sparse Attention + commit ring window + wo_a + wo_b
        const auto t_sp0 = std::chrono::steady_clock::now();
        const int active_k_comp = (ratio > 0) ? io_shared_k_comp : 0;
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            const auto& b = c.blocks[l];

            if (b.is_kv_source && !skip_global_kv_write && n_lat > 0) {
                launch_rope_tail64_bf16(c.d_latent_bf16, true,
                                        n_lat, 1, kHeadDim,
                                        is_tree ? start_pos : (lat_slot_base * ratio),
                                        ratio, false, c.stream, tree_anc_mask, tree_depth_nibbles,
                                        slot_desc);
                launch_pack_compress_kv_fp4_e4m3_16(c.d_latent_bf16, c.d_comp_kv_fp4[kv_slot], c.d_comp_kv_e4m3[kv_slot],
                                                    lat_slot_base, n_lat, c.stream,
                                                    c.d_ext_comp_kv_fp4[kv_slot], c.d_ext_comp_kv_e4m3[kv_slot],
                                                    c.hot_comp_cap[kv_slot], slot_desc, ratio);
            }

            // CRITICAL INVARIANT: launch_sparse_attn MUST run BEFORE write_ring_window_gpu so historical slots < start_pos
            // in c.d_win_kv[l] are not overwritten by c.d_kv_cur_bf16!
            static const bool kDisableHhhsAttn = (std::getenv("DSV41_DISABLE_HHHS_ATTN") != nullptr &&
                                                  std::getenv("DSV41_DISABLE_HHHS_ATTN")[0] == '1');
            // CA-21A.1: with per-row descriptors, row 0's bank is the legacy ring and slots 1..7 are
            // selected by the kernel via d_win_kv_bank_layer + (slot_id - 1) * kWinKvSlabElems.
            uint16_t* win_kv_l = desc_mode ? c.d_win_kv[l] : win_kv_for_layer(c, l);
            const uint16_t* win_kv_bank_l = (desc_mode && c.d_win_kv_bank_slab != nullptr)
                ? (c.d_win_kv_bank_slab + size_t(l) * kWindowSize * kHeadDim)
                : nullptr;
            const bool used_hhhs_attn =
                !desc_mode && !kDisableHhhsAttn && rocblas_prefill_enabled && M >= 1024 && (M & 127) == 0 &&
                !tree_anc_mask.active() &&
                c.rb_prefill.run_sparse_attn_prefill_hhhs(
                    c.d_q_bf16, b.d_attn_sink,
                    win_kv_l, c.d_kv_cur_bf16,
                    start_pos, swa_floor,
                    (active_k_comp > 0) ? c.d_comp_kv_fp4[kv_slot] : nullptr,
                    (active_k_comp > 0) ? c.d_comp_kv_e4m3[kv_slot] : nullptr,
                    (active_k_comp > 0) ? c.d_comp_topk_idxs : nullptr,
                    active_k_comp, T_comp,
                    (active_k_comp > 0) ? c.d_ext_comp_kv_fp4[kv_slot] : nullptr,
                    (active_k_comp > 0) ? c.d_ext_comp_kv_e4m3[kv_slot] : nullptr,
                    (active_k_comp > 0) ? c.hot_comp_cap[kv_slot] : 0x7FFFFFFF,
                    c.d_o_bf16, M, b.h_cnt, c.stream);
            if (!used_hhhs_attn) {
                launch_sparse_attn(
                    c.d_q_bf16, b.d_attn_sink,
                    win_kv_l, c.d_kv_cur_bf16,
                    start_pos, swa_floor, false,
                    (active_k_comp > 0) ? c.d_comp_kv_fp4[kv_slot] : nullptr,
                    (active_k_comp > 0) ? c.d_comp_kv_e4m3[kv_slot] : nullptr,
                    (active_k_comp > 0) ? c.d_comp_topk_idxs : nullptr,
                    active_k_comp,
                    (M <= 16) ? c.d_part_f32 : nullptr,
                    c.d_o_bf16, M, b.h_cnt, c.stream,
                    tree_anc_mask, tree_depth_nibbles,
                    (active_k_comp > 0) ? c.d_ext_comp_kv_fp4[kv_slot] : nullptr,
                    (active_k_comp > 0) ? c.d_ext_comp_kv_e4m3[kv_slot] : nullptr,
                    (active_k_comp > 0) ? c.hot_comp_cap[kv_slot] : 0x7FFFFFFF,
                    csa2_shared_tree8 && (active_k_comp > 0),
                    win_kv_bank_l,
                    slot_desc);
            }

            if (commit_window_immediately) {
                if (desc_mode) {
                    write_ring_window_gpu_batch(tp, l, c.d_kv_cur_bf16, slot_desc, M);
                } else {
                    write_ring_window_gpu(tp, l, c.d_kv_cur_bf16, start_pos, M);
                }
            } else {
                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_last_win_kv_bf16[l], c.d_kv_cur_bf16,
                                               size_t(M) * kHeadDim * sizeof(uint16_t),
                                               hipMemcpyDeviceToDevice, c.stream));
            }
        }
        if (sync_timers) {
            sync_tp0_if_profiling();
            sub_att_sparse_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sp0).count();
        }
        prefill_xray.mark(l, 3, ctx[0].stream);
        const auto t_wo0 = std::chrono::steady_clock::now();
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            const auto& b = c.blocks[l];
            const bool use_comp_yarn = (ratio > 0);

            // Inverse RoPE on tail 64 dims of o + grouped wo_a + wo_b
            if (fused_mhc_norm && M <= kMhcFusedMaxM) {
                launch_inv_rope_tail64_quant_ue8m0_32(
                    c.d_o_bf16, c.d_fp8_act, c.d_fp8_scale,
                    use_comp_yarn, M, b.h_cnt, start_pos, c.stream,
                    tree_anc_mask, tree_depth_nibbles, slot_desc);
            } else {
                launch_rope_tail64_bf16(c.d_o_bf16, use_comp_yarn, M, b.h_cnt, kHeadDim, start_pos, 1, true, c.stream,
                                        tree_anc_mask, tree_depth_nibbles, slot_desc);
                launch_act_quant_ue8m0_32(c.d_o_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr,
                                          M, b.g_cnt * 4096, false, c.stream);
            }
            dispatch_fp8_grouped_wo_a(c, c.d_fp8_act, c.d_fp8_scale, b.d_wo_a_w, b.d_wo_a_s,
                                      c.d_wo_mid_bf16, M, b.g_cnt);
            launch_act_quant_ue8m0_32(c.d_wo_mid_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr,
                                      M, b.g_cnt * kOLoraRank, false, c.stream);
            if (M <= kF32RingMaxM) {
                dispatch_fp8_gemm(c, c.d_fp8_act, c.d_fp8_scale, b.d_wo_b_w, b.d_wo_b_s, nullptr, c.d_part_f32,
                                  M, kDim, b.g_cnt * kOLoraRank, true, false);
            } else {
                dispatch_fp8_gemm(c, c.d_fp8_act, c.d_fp8_scale, b.d_wo_b_w, b.d_wo_b_s, c.d_part_bf16, nullptr,
                                  M, kDim, b.g_cnt * kOLoraRank, false, false);
            }
        }
        if (sync_timers) {
            sync_tp0_if_profiling();
            sub_att_wo_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wo0).count();
        }
        const auto t_aar0 = std::chrono::steady_clock::now();
        if (fuse_to_ffn_norm && M <= kMhcFusedMaxM) {
            all_reduce_tp3_f32_mhc_fused(
                ctx[0].d_part_f32, ctx[1].d_part_f32, ctx[2].d_part_f32,
                nullptr, nullptr, nullptr, in_h_slot, out_h_slot, M,
                ctx[0].blocks[l].d_ffn_norm, ctx[1].blocks[l].d_ffn_norm, ctx[2].blocks[l].d_ffn_norm,
                /*emit_fp8=*/true, /*signs_block_id=*/l,
                /*emit_tp0_raw_sub=*/false, /*emit_tp0_rot_bf16=*/true,
                rtc_active_in_chunk ? d_stage_rtc : nullptr);
        } else if (M <= kF32RingMaxM) {
            all_reduce_tp3_f32_hc_post(ctx[0].d_part_f32, ctx[1].d_part_f32, ctx[2].d_part_f32,
                                       nullptr, nullptr, nullptr, in_h_slot, out_h_slot, M,
                                       rtc_active_in_chunk ? d_stage_rtc : nullptr);
        } else {
            all_reduce_tp3_bf16_hc_post(ctx[0].d_part_bf16, ctx[1].d_part_bf16, ctx[2].d_part_bf16,
                                        in_h_slot, out_h_slot, M);
        }
        sync_tp0_if_profiling();
        if (sync_timers) {
            sub_att_ar_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_aar0).count();
        }
        if (!rtc_active_in_chunk) {
            accum_attn_ms += std::max(0.0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_att0).count() - hsi_delta_ms);
        }
    }

    // Split-SRAM Stage I: Physical 3-Root PCIe Gen4 x16 + 26-Core DDR4 Cold Planner
    // Topology (HIP_VISIBLE_DEVICES=1,2,3,0,4):
    //   - Root 0 (0000:00:03.1, dedicated Gen4 x16 ~24 GB/s): dev4 (04:00.0)
    //   - Root 1 (0000:c0:03.1, PEX88048 Switch #1 ~24 GB/s): dev3 (c9:00.0) + tp0 (cc:00.0)
    //   - Root 2 (0000:80:01.1, PEX88048 Switch #2 ~24 GB/s): tp1  (85:00.0) + tp2 (88:00.0)
    //   - 26-core EPYC DDR4 AVX2 (0 PCIe bytes): keeps the lightest ~20..28 cold experts in parallel!
    bool plan_e8_cold_3root_split(
        int M_tot,
        int n_cold_slots,
        const std::vector<Dsv41Ddr4ColdRoute>& all_ddr4_routes,
        const Dsv41Ddr4ColdEngine::E8Rans4Ddr4Layer* cold_e8_layer_ptr,
        bool allow_tp3_cold_overflow,
        bool is_wave_phase_b,
        std::array<std::vector<Hlut4OffloadEngine::ColdStreamExpert>, 5>& cold_exps_gpu,
        std::vector<Mi50RoutedPair>& cold_pairs_flat,
        std::vector<Dsv41Ddr4ColdRoute>& ddr4_cpu_routes_split) const
    {
        for (auto& v : cold_exps_gpu) v.clear();
        cold_pairs_flat.clear();
        ddr4_cpu_routes_split.clear();
        if (M_tot < 64 || cold_e8_layer_ptr == nullptr || !cold_e8_layer_ptr->loaded || all_ddr4_routes.empty()) {
            return false;
        }
        const int cold_sdma_min_m = [&]() {
            const char* e = std::getenv("DSV41_COLD_SDMA_MIN_M");
            return (e && *e) ? std::max(1, std::atoi(e)) : 4;
        }();
        const int dev3_max_cold_exps = [&]() {
            const char* e = std::getenv("DSV41_DEV3_MAX_COLD");
            return (e && *e) ? std::max(0, std::atoi(e)) : 14;
        }();
        const int dev4_max_cold_exps = [&]() {
            const char* e = std::getenv("DSV41_DEV4_MAX_COLD");
            return (e && *e) ? std::max(0, std::atoi(e)) : (is_wave_phase_b ? 24 : 7);
        }();
        const int cpu_keep_env = [&]() {
            const char* e = std::getenv("DSV41_DDR4_CPU_KEEP");
            return (e && *e) ? std::max(0, std::atoi(e)) : (is_wave_phase_b ? 24 : 14);
        }();

        std::vector<int> c_cnt(size_t(n_cold_slots), 0);
        for (const auto& rt : all_ddr4_routes) {
            if (rt.local_slot >= 0 && rt.local_slot < n_cold_slots) ++c_cnt[size_t(rt.local_slot)];
        }
        std::vector<std::pair<int, int>> heavy_slots;
        heavy_slots.reserve(size_t(n_cold_slots));
        for (int s = 0; s < n_cold_slots; ++s) {
            if (c_cnt[size_t(s)] >= cold_sdma_min_m &&
                size_t(s) < cold_e8_layer_ptr->experts.size() &&
                cold_e8_layer_ptr->experts[size_t(s)].total_bytes > 0u &&
                cold_e8_layer_ptr->experts[size_t(s)].total_bytes <= Hlut4OffloadEngine::kE8SdmaOneExpertBytes)
            {
                heavy_slots.push_back({c_cnt[size_t(s)], s});
            }
        }
        if (heavy_slots.empty()) return false;
        std::sort(heavy_slots.begin(), heavy_slots.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });

        const bool dev3_can_sdma = (dev3_engine.active() && dev3_engine.has_cold_sdma());
        const bool dev4_can_sdma = (dev4_engine.active() && dev4_engine.has_cold_sdma());
        const size_t cap_d3 = dev3_can_sdma ? size_t(dev3_max_cold_exps) : 0u;
        const size_t cap_d4 = dev4_can_sdma ? size_t(dev4_max_cold_exps) : 0u;

        // Reserve lightest cold experts for 26-core DDR4 AVX2 (0 PCIe bytes, runs fully in parallel!)
        const size_t cpu_keep = (allow_tp3_cold_overflow && heavy_slots.size() >= 32u)
            ? std::min<size_t>(size_t(cpu_keep_env), heavy_slots.size() / 4u)
            : 0u;
        const size_t gpu_avail = heavy_slots.size() - cpu_keep;
        const size_t max_gpu_cold = allow_tp3_cold_overflow
            ? gpu_avail
            : std::min<size_t>(gpu_avail, cap_d3 + cap_d4);
        if (max_gpu_cold == 0u) return false;

        std::vector<uint8_t> is_gpu_slot(size_t(n_cold_slots), 0u);
        for (size_t hi = 0; hi < max_gpu_cold; ++hi) is_gpu_slot[size_t(heavy_slots[hi].second)] = 1u;
        std::vector<int> c_off(size_t(n_cold_slots + 1), 0);
        int c_tot = 0;
        for (int s = 0; s < n_cold_slots; ++s) {
            c_off[size_t(s)] = c_tot;
            if (is_gpu_slot[size_t(s)]) c_tot += c_cnt[size_t(s)];
        }
        c_off[size_t(n_cold_slots)] = c_tot;
        cold_pairs_flat.resize(size_t(c_tot));
        ddr4_cpu_routes_split.reserve(all_ddr4_routes.size() - size_t(c_tot));
        std::vector<int> c_cur(c_off.begin(), c_off.begin() + n_cold_slots);
        for (const auto& rt : all_ddr4_routes) {
            if (rt.local_slot >= 0 && rt.local_slot < n_cold_slots && is_gpu_slot[size_t(rt.local_slot)]) {
                cold_pairs_flat[size_t(c_cur[size_t(rt.local_slot)]++)] =
                    Mi50RoutedPair{rt.row, rt.local_slot, rt.weight, 0};
            } else {
                ddr4_cpu_routes_split.push_back(rt);
            }
        }

        // Pass 6 Balanced Cold Split (Zero AllReduce skew across tp0==tp1==tp2 + 0 ms d3/d4/ddr4 wait!):
        //   1) Fill dev3 (<= 9/L, Switch #1) and dev4 (<= 5/L, Root 0 x4) with heaviest experts so both finish inside tp3_rb!
        //   2) Round-robin all remaining GPU cold experts strictly equally across tp0 == tp1 == tp2 (eliminates +140 ms ar skew!)
        if (!is_wave_phase_b) {
            size_t hi = 0u;
            while (hi < max_gpu_cold && (cold_exps_gpu[3].size() < cap_d3 || cold_exps_gpu[4].size() < cap_d4)) {
                const int s = heavy_slots[hi].second;
                const Hlut4OffloadEngine::ColdStreamExpert ce{s, c_off[size_t(s)], c_cnt[size_t(s)]};
                const bool d3_ok = (cold_exps_gpu[3].size() < cap_d3);
                const bool d4_ok = (cold_exps_gpu[4].size() < cap_d4);
                const double t3 = d3_ok ? (5.0 + 1.25 * double(cold_exps_gpu[3].size())) : 1e9;
                const double t4 = d4_ok ? (3.5 + 2.55 * double(cold_exps_gpu[4].size())) : 1e9;
                if (t3 <= t4) cold_exps_gpu[3].push_back(ce);
                else          cold_exps_gpu[4].push_back(ce);
                ++hi;
            }
            if (allow_tp3_cold_overflow) {
                // Pass 8 2-Root-Balanced TP3 Cold Split:
                //   Switch #1 has tp0 solo after dev3 finishes (~24 GB/s -> 1.00x);
                //   Switch #2 shares ~24 GB/s across tp1 + tp2 (~12 GB/s each -> 1.45x cost).
                std::array<int, 3> tp_pairs{0, 0, 0};
                constexpr double kTpRootCost[3] = {1.00, 1.45, 1.45};
                for (; hi < max_gpu_cold; ++hi) {
                    const int s = heavy_slots[hi].second;
                    const Hlut4OffloadEngine::ColdStreamExpert ce{s, c_off[size_t(s)], c_cnt[size_t(s)]};
                    int best_tp = 0;
                    double best_score = (double(cold_exps_gpu[0].size()) + 1.0) * kTpRootCost[0];
                    for (int tp = 1; tp < 3; ++tp) {
                        const double sc = (double(cold_exps_gpu[size_t(tp)].size()) + 1.0) * kTpRootCost[tp];
                        if (sc < best_score - 1e-9 ||
                            (std::abs(sc - best_score) <= 1e-9 && tp_pairs[size_t(tp)] < tp_pairs[size_t(best_tp)])) {
                            best_tp = tp;
                            best_score = sc;
                        }
                    }
                    cold_exps_gpu[size_t(best_tp)].push_back(ce);
                    tp_pairs[size_t(best_tp)] += ce.pair_cnt;
                }
            }
            return true;
        }
        // Wave Phase B (4-chunk shared cold stream): distribute across all 3 physical PCIe root complexes
        double root_eta[3] = {
            dev4_can_sdma ? 1.5 : 1e9,
            (dev3_can_sdma || allow_tp3_cold_overflow) ? 0.5 : 1e9,
            allow_tp3_cold_overflow ? 0.0 : 1e9
        };
        const double ms_per_exp[3] = {2.60, 1.25, 0.90};
        const size_t r0_cap = cap_d4;
        const size_t r1_cap = cap_d3 + (allow_tp3_cold_overflow ? max_gpu_cold : 0u);
        const size_t r2_cap = allow_tp3_cold_overflow ? max_gpu_cold : 0u;
        size_t r_cnt[3] = {0u, 0u, 0u};

        for (size_t hi = 0; hi < max_gpu_cold; ++hi) {
            const int s = heavy_slots[hi].second;
            const Hlut4OffloadEngine::ColdStreamExpert ce{s, c_off[size_t(s)], c_cnt[size_t(s)]};
            int best_r = -1;
            double best_t = 1e18;
            const size_t r_caps[3] = {r0_cap, r1_cap, r2_cap};
            for (int r = 0; r < 3; ++r) {
                if (r_cnt[r] >= r_caps[r] || root_eta[r] >= 1e8) continue;
                if (root_eta[r] < best_t) {
                    best_t = root_eta[r];
                    best_r = r;
                }
            }
            if (best_r < 0) break;
            ++r_cnt[best_r];
            root_eta[best_r] += ms_per_exp[best_r];
            if (best_r == 0) {
                cold_exps_gpu[4].push_back(ce);
            } else if (best_r == 1) {
                const bool d3_room = (cold_exps_gpu[3].size() < cap_d3);
                if (!allow_tp3_cold_overflow) {
                    cold_exps_gpu[3].push_back(ce);
                } else if (!d3_room) {
                    cold_exps_gpu[0].push_back(ce);
                } else if (cold_exps_gpu[3].size() <= cold_exps_gpu[0].size()) {
                    cold_exps_gpu[3].push_back(ce);
                } else {
                    cold_exps_gpu[0].push_back(ce);
                }
            } else {
                if (cold_exps_gpu[1].size() <= cold_exps_gpu[2].size()) cold_exps_gpu[1].push_back(ce);
                else cold_exps_gpu[2].push_back(ce);
            }
        }
        return true;
    }

    // Split-SRAM Stage I: 1-DMA Contiguous Async Ping-Pong TP3 Cold-Expert Streamer (LDS+VGPR v_dot2_f32_f16!)
    // Zero 141.6 MiB/expert FP16 HBM2 weight bounce, zero host syncs inside loop, ScratchSize == 0!
    void run_tp3_e8_cold_sdma_lds_vgpr(
        int block_id,
        int M_tot,
        bool x_is_gathered,
        const uint16_t* const d_x_bf16_tp[3],
        float* const d_out_accum_f32_tp[3],
        const Dsv41Ddr4ColdEngine::E8Rans4Ddr4Layer& cl,
        const std::array<std::vector<Hlut4OffloadEngine::ColdStreamExpert>, 5>& cold_exps_gpu,
        const std::vector<Mi50RoutedPair>& cold_pairs_flat,
        const std::array<bool, 3>& slot0_preissued,
        bool xa_already_precomputed = false)
    {
        constexpr int kMaxTp3ColdPairs = 65536;
        int max_ce = 0;
        std::array<std::vector<int>, 3> exp_p_off;
        std::array<std::vector<int>, 3> exp_p_cnt;
        std::array<const float*, 3> d_xa1_tp{nullptr, nullptr, nullptr};
        std::array<const float*, 3> d_xa3_tp{nullptr, nullptr, nullptr};

        for (int tp = 0; tp < 3; ++tp) {
            const auto& my_exps = cold_exps_gpu[size_t(tp)];
            const int n_ce = int(my_exps.size());
            max_ce = std::max(max_ce, n_ce);
            if (n_ce == 0) continue;
            exp_p_off[size_t(tp)].resize(size_t(n_ce), 0);
            exp_p_cnt[size_t(tp)].resize(size_t(n_ce), 0);
            auto& c = ctx[tp];
            int n_tot = 0;
            for (int ce = 0; ce < n_ce; ++ce) {
                const auto& cj = my_exps[size_t(ce)];
                exp_p_off[size_t(tp)][size_t(ce)] = n_tot;
                for (int p = 0; p < cj.pair_cnt && n_tot < kMaxTp3ColdPairs; ++p) {
                    const auto& pr = cold_pairs_flat[size_t(cj.pair_off + p)];
                    c.h_cold_pairs[0][n_tot++] = Mi50RoutedPair{pr.row, 0, pr.weight, 0};
                }
                exp_p_cnt[size_t(tp)][size_t(ce)] = n_tot - exp_p_off[size_t(tp)][size_t(ce)];
            }
            if (n_tot > 0) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_cold_pairs[0], c.h_cold_pairs[0],
                                               size_t(n_tot) * sizeof(Mi50RoutedPair),
                                               hipMemcpyHostToDevice, c.stream));
                const auto& b = c.blocks[block_id];
                if (!x_is_gathered && M_tot <= 2048 && b.e8_rans4_gpu.active) {
                    float* xa1 = b.e8_rans4_gpu.d_xa_scratch;
                    float* xa3 = b.e8_rans4_gpu.d_xa_scratch + 2048ULL * 24ULL;
                    if (!xa_already_precomputed) {
                        launch_e8_rans4_precompute_x_alpha_gu_bf16(
                            d_x_bf16_tp[tp], b.e8_rans4_gpu.w1.d_u_layer_bf16, b.e8_rans4_gpu.w3.d_u_layer_bf16,
                            xa1, xa3, M_tot, c.stream);
                    }
                    d_xa1_tp[size_t(tp)] = xa1;
                    d_xa3_tp[size_t(tp)] = xa3;
                }
            }
        }

        std::array<std::array<bool, 2>, 3> slot_in_flight{};
        for (int e0 = 0; e0 < max_ce; ++e0) {
            const int slot = e0 & 1;
            for (int tp = 0; tp < 3; ++tp) {
                const auto& my_exps = cold_exps_gpu[size_t(tp)];
                if (e0 >= int(my_exps.size())) continue;
                const int pc = exp_p_cnt[size_t(tp)][size_t(e0)];
                if (pc <= 0) continue;
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& b = c.blocks[block_id];
                const int cs = my_exps[size_t(e0)].cold_slot;
                const auto& meta = cl.experts[size_t(cs)];
                uint8_t* d_base = c.d_cold_e8_buf[slot];

                if (!(e0 == 0 && slot0_preissued[size_t(tp)])) {
                    if (slot_in_flight[size_t(tp)][size_t(slot)]) {
                        DSV41_HIP_CHECK(hipStreamWaitEvent(c.cold_h2d_stream, c.ev_cold_comp[slot], 0));
                    }
                    DSV41_HIP_CHECK(hipMemcpyAsync(d_base, cl.expert_blob(cs), meta.total_bytes,
                                                   hipMemcpyHostToDevice, c.cold_h2d_stream));
                    DSV41_HIP_CHECK(hipEventRecord(c.ev_cold_h2d[slot], c.cold_h2d_stream));
                }
                DSV41_HIP_CHECK(hipStreamWaitEvent(c.stream, c.ev_cold_h2d[slot], 0));

                E8ColdExpertDevice exp_dev{};
                exp_dev.d_blob           = d_base;
                exp_dev.w1_out_off_bytes = meta.w1_out_off_bytes;
                exp_dev.w3_out_off_bytes = meta.w3_out_off_bytes;
                exp_dev.w2_out_off_bytes = meta.w2_out_off_bytes;

                launch_e8_cold_sdma_fused_lds_vgpr_moe(
                    exp_dev, d_x_bf16_tp[tp], d_xa1_tp[size_t(tp)], d_xa3_tp[size_t(tp)],
                    x_is_gathered, c.d_cold_pairs[0], exp_p_off[size_t(tp)][size_t(e0)], pc,
                    b.e8_rans4_gpu,
                    c.rb_prefill.scratch_gu_f16(),
                    c.rb_prefill.scratch_z_f16(),
                    c.rb_prefill.scratch_x_bf16(),
                    c.rb_prefill.scratch_cold_max_step_m(),
                    d_out_accum_f32_tp[tp], c.stream);
                if (tp == 0) e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);

                DSV41_HIP_CHECK(hipEventRecord(c.ev_cold_comp[slot], c.stream));
                slot_in_flight[size_t(tp)][size_t(slot)] = true;
            }
        }
        for (int tp = 0; tp < 3; ++tp) {
            if (!slot_in_flight[size_t(tp)][0] && !slot_in_flight[size_t(tp)][1]) continue;
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            for (int s = 0; s < 2; ++s) {
                if (slot_in_flight[size_t(tp)][size_t(s)]) {
                    DSV41_HIP_CHECK(hipStreamWaitEvent(c.cold_h2d_stream, c.ev_cold_comp[s], 0));
                }
            }
        }
    }

    // Run MoE FFN + mHC post for block `block_id` (0..42):
    //   - MTP blocks (40..42): 100% device-resident pair-dispatched HLUT2 (M<=16) + FP32 ring mHC post!
    //   - Backbone blocks (0..39): fused ffn_norm WHT128 + early router_stream P150A doorbell + FP32 ring mHC post (M<=64)!
    void forward_block_moe(
        int block_id,
        int M,
        int in_h_slot,
        int out_h_slot,
        bool use_image_mask = false,
        bool x_and_fp8_and_wht_precomputed = false,
        int deferred_hc_ffn_block = -1,
        const uint16_t* next_norm_tp0 = nullptr,
        const uint16_t* next_norm_tp1 = nullptr,
        const uint16_t* next_norm_tp2 = nullptr,
        bool next_emit_fp8 = false,
        bool next_emit_tp0_raw_sub = false)
    {
        const auto& b0 = ctx[0].blocks[block_id];
        const int top_k = b0.top_k;
        const bool is_backbone = (block_id < kNumLayers);
        const uint16_t* next_norms[3] = {next_norm_tp0, next_norm_tp1, next_norm_tp2};
        sync_tp0_if_profiling();
        const auto t_moe0 = std::chrono::steady_clock::now();
        double p150_wait_this_ms = 0.0;

        if (!is_backbone) {
            const int P = M * top_k;
            const bool do_collect = (rarebal_collector && rarebal_collector->active);
            Hlut4OffloadEngine* mtp_eng = (dev4_engine.active() && dev4_engine.has_mtp())
                                              ? &dev4_engine
                                              : ((dev3_engine.active() && dev3_engine.has_mtp()) ? &dev3_engine : nullptr);
            if (mtp_eng != nullptr) {
                DSV41_HIP_CHECK(hipSetDevice(0));
                auto& c0 = ctx[0];
                launch_bf16_gemm(c0.d_x_bf16, b0.d_gate_w, nullptr, c0.d_gate_logits_f32,
                                 M, b0.n_routed_experts, kDim, true, c0.stream);
                launch_moe_gate(c0.d_gate_logits_f32, b0.d_gate_bias, nullptr, nullptr,
                                c0.d_topk_ids, c0.d_topk_weights,
                                M, b0.n_routed_experts, top_k, kRouteScale, c0.stream);
                if (M <= kHlut4OffloadMaxRows) {
                    if (do_collect) {
                        DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_topk_ids, c0.d_topk_ids, size_t(M) * top_k * sizeof(int32_t),
                                                       hipMemcpyDeviceToHost, c0.stream));
                        if (rarebal_collector->need_x_copy(block_id) && rarebal_collector->h_x_pinned) {
                            DSV41_HIP_CHECK(hipMemcpyAsync(rarebal_collector->h_x_pinned, c0.d_x_bf16,
                                                           size_t(M) * kDim * sizeof(uint16_t),
                                                           hipMemcpyDeviceToHost, c0.stream));
                        }
                        DSV41_HIP_CHECK(hipEventRecord(c0.ev_router_done, c0.stream));
                    }
                    const uint32_t mseq = mtp_eng->next_mtp_fast_seq();
                    Hlut4OffloadSlot* mslot = mtp_eng->mtp_fast_slot(mseq);
                    uint32_t* d_sync0 = c0.d_dev3_stage_wg_sync +
                                        ((mseq - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u)) * 16u;
                    launch_stage_and_arm_hlut4_single(
                        mslot, d_sync0, c0.d_topk_ids, c0.d_topk_weights,
                        e8_rans4_moe_layers_all ? c0.d_x_bf16 : c0.d_x_rot_f16, c0.d_x_bf16,
                        static_cast<uint32_t>(block_id), M, top_k,
                        0, kMtpExperts, /*include_mtp_shared=*/1u, mseq, c0.stream);
                    if (e8_rans4_moe_layers_all) e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);
                    (void)hipStreamQuery(c0.stream);

                    if (deferred_hc_ffn_block >= 0) {
                        for (int tp = 0; tp < 3; ++tp) {
                            DSV41_HIP_CHECK(hipSetDevice(tp));
                            auto& c = ctx[tp];
                            const auto& b = c.blocks[block_id];
                            launch_hc_mixes(c.d_h_bf16[in_h_slot], b.d_hc_ffn_fn, b.d_hc_ffn_scale, b.d_hc_ffn_base,
                                            c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                            c.d_pre_mix_f32[out_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                            M, kNormEps, kHcSinkhornIters, kHcEps, c.stream,
                                            (fused_mhc_norm && M <= 8) ? c.hc_wg_sync_ptr() : nullptr);
                        }
                    }
                    if (do_collect) {
                        DSV41_HIP_CHECK(hipSetDevice(0));
                        DSV41_HIP_CHECK(hipEventSynchronize(c0.ev_router_done));
                        rarebal_collector->record_routed_batch(block_id, M, top_k, c0.h_topk_ids, rarebal_collector->h_x_pinned);
                    }
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        if (next_norms[tp] != nullptr && M <= kMhcFusedMaxM) {
                            launch_dev3_finish_f32_mhc_fused(
                                mslot->y_out_f32, &mslot->done_seq, &mslot->rank_done_seq[tp][0], mseq,
                                c.d_h_bf16[in_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32, c.d_h_bf16[out_h_slot],
                                c.d_pre_mix_f32[out_h_slot], next_norms[tp], c.d_x_bf16,
                                (next_emit_tp0_raw_sub && tp == 0) ? c.d_sub_bf16 : nullptr,
                                next_emit_fp8 ? c.d_fp8_act : nullptr,
                                next_emit_fp8 ? c.d_fp8_scale : nullptr,
                                kNormEps, M, c.stream);
                        } else {
                            launch_dev3_finish_f32_hc_post(
                                mslot->y_out_f32, &mslot->done_seq, &mslot->rank_done_seq[tp][0], mseq,
                                c.d_h_bf16[in_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32, c.d_h_bf16[out_h_slot],
                                M, c.stream);
                        }
                        (void)hipStreamQuery(c.stream);
                    }
                    return;
                }

                // M > 64 MTP prefill / calibration harvest on dev4 (0 TP3 AllReduce!)
                DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_topk_ids, c0.d_topk_ids, size_t(M) * top_k * sizeof(int32_t),
                                               hipMemcpyDeviceToHost, c0.stream));
                DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_topk_w, c0.d_topk_weights, size_t(M) * top_k * sizeof(float),
                                               hipMemcpyDeviceToHost, c0.stream));
                DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_x_rot_f16, e8_rans4_moe_layers_all ? c0.d_x_bf16 : c0.d_x_rot_f16,
                                               size_t(M) * kDim * sizeof(uint16_t),
                                               hipMemcpyDeviceToHost, c0.stream));
                DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_x_moe_bf16, c0.d_x_bf16, size_t(M) * kDim * sizeof(uint16_t),
                                               hipMemcpyDeviceToHost, c0.stream));
                DSV41_HIP_CHECK(hipStreamSynchronize(c0.stream));

                dev4_hlut4_pairs_buf.clear();
                for (int r = 0; r < M; ++r) {
                    for (int k = 0; k < top_k; ++k) {
                        const int32_t eid = c0.h_topk_ids[r * top_k + k];
                        const float   w   = c0.h_topk_w[r * top_k + k];
                        if (eid >= 0 && eid < kMtpExperts && w != 0.0f) {
                            dev4_hlut4_pairs_buf.push_back(Mi50RoutedPair{r, eid, w, 0});
                        }
                    }
                }
                const uint32_t pseq = mtp_eng->submit_prefill_async(
                    block_id, M, c0.h_x_rot_f16, c0.h_x_moe_bf16,
                    dev4_hlut4_pairs_buf.data(), int(dev4_hlut4_pairs_buf.size()),
                    /*include_mtp_shared=*/true, /*x_is_bf16=*/e8_rans4_moe_layers_all);
                if (e8_rans4_moe_layers_all) e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);

                if (deferred_hc_ffn_block >= 0) {
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        const auto& b = c.blocks[block_id];
                        launch_hc_mixes(c.d_h_bf16[in_h_slot], b.d_hc_ffn_fn, b.d_hc_ffn_scale, b.d_hc_ffn_base,
                                        c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                        c.d_pre_mix_f32[out_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                        M, kNormEps, kHcSinkhornIters, kHcEps, c.stream,
                                        (fused_mhc_norm && M <= 8) ? c.hc_wg_sync_ptr() : nullptr);
                    }
                }
                if (do_collect) {
                    rarebal_collector->record_routed_batch(block_id, M, top_k, c0.h_topk_ids, c0.h_x_moe_bf16);
                }
                const float* h_y = mtp_eng->wait_prefill_output(pseq);
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    launch_f32_to_bf16(h_y, c.d_sub_bf16, size_t(M) * kDim, c.stream);
                    launch_hc_post(c.d_sub_bf16, c.d_h_bf16[in_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                   c.d_h_bf16[out_h_slot], M, c.stream);
                }
                return;
            }
            // Fallback TP3 100% WHT128-HLUT4 MTP execution on GPU[0..2]
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& b = c.blocks[block_id];

                launch_bf16_gemm(c.d_x_bf16, b.d_gate_w, nullptr, c.d_gate_logits_f32,
                                 M, b.n_routed_experts, kDim, true, c.stream);
                launch_moe_gate(c.d_gate_logits_f32, b.d_gate_bias, nullptr, nullptr,
                                c.d_topk_ids, c.d_topk_weights,
                                M, b.n_routed_experts, top_k, kRouteScale, c.stream);
                if (tp == 0 && do_collect) {
                    DSV41_HIP_CHECK(hipMemcpyAsync(c.h_topk_ids, c.d_topk_ids, size_t(M) * top_k * sizeof(int32_t),
                                                   hipMemcpyDeviceToHost, c.stream));
                    if (rarebal_collector->need_x_copy(block_id) && rarebal_collector->h_x_pinned) {
                        DSV41_HIP_CHECK(hipMemcpyAsync(rarebal_collector->h_x_pinned, c.d_x_bf16,
                                                       size_t(M) * kDim * sizeof(uint16_t),
                                                       hipMemcpyDeviceToHost, c.stream));
                    }
                    DSV41_HIP_CHECK(hipEventRecord(c.ev_router_done, c.stream));
                }
                if (deferred_hc_ffn_block >= 0) {
                    launch_hc_mixes(c.d_h_bf16[in_h_slot], b.d_hc_ffn_fn, b.d_hc_ffn_scale, b.d_hc_ffn_base,
                                    c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                    c.d_pre_mix_f32[out_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                    M, kNormEps, kHcSinkhornIters, kHcEps, c.stream,
                                    (fused_mhc_norm && M <= 8) ? c.hc_wg_sync_ptr() : nullptr);
                }

                if (!x_and_fp8_and_wht_precomputed) {
                    launch_act_quant_ue8m0_32(c.d_x_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, M, kDim, false, c.stream);
                }
                launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_sh_w13_w, b.d_sh_w13_s, c.d_sh_gateup_bf16, nullptr,
                                M, 2 * kSharedInterTp, kDim, false, false, c.stream);
                launch_swiglu10_split_quant_ue8m0_32(c.d_sh_gateup_bf16, c.d_fp8_act, c.d_fp8_scale,
                                                     M, kSharedInterTp, c.stream);
                launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_sh_w2_w, b.d_sh_w2_s, nullptr, c.d_moe_part_f32,
                                M, kDim, kSharedInterTp, true, false, c.stream);

                if (b.tp3_hlut4_count > 0 && (e8_rans4_moe_layers_all ? b.e8_rans4_gpu.active : (b.d_hlut4_gate_tiles != nullptr))) {
                    const int max_act = std::min(b.tp3_hlut4_count, P);
                    launch_hlut4_build_ranged_csr(
                        c.d_topk_ids, c.d_topk_weights,
                        c.d_active_experts, c.d_csr_offsets, c.d_routed_pairs,
                        M, top_k, 0, b.tp3_hlut4_count, c.stream);
                    if (e8_rans4_moe_layers_all) {
                        launch_e8_rans4_moe_grouped(
                            b.e8_rans4_gpu, c.d_x_bf16, c.d_active_experts, c.d_csr_offsets, c.d_routed_pairs,
                            nullptr, max_act, M, c.d_hlut4_inter_f16, c.d_moe_part_f32,
                            reinterpret_cast<float*>(c.d_q_bf16), c.d_hlut4_row_pair_idx, c.d_hlut4_row_pair_cnt, c.stream);
                        if (tp == 0) e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);
                    } else {
                        launch_hlut4_fdot2_grouped_f16(
                            c.d_x_rot_f16, c.d_active_experts, c.d_csr_offsets, c.d_routed_pairs, nullptr,
                            max_act, b.tp3_hlut4_count, kSharedInterTp,
                            b.d_hlut4_gate_tiles, b.d_hlut4_up_tiles, b.d_hlut4_down_tiles,
                            b.d_hlut4_levels8, b.d_signs_i, c.d_hlut4_inter_f16, c.d_moe_part_f32, c.stream,
                            (M <= 64 ? reinterpret_cast<float*>(c.d_q_bf16) : nullptr), c.d_hlut4_row_pair_idx, c.d_hlut4_row_pair_cnt, M);
                    }
                }
                if (M > kF32RingMaxM) {
                    launch_f32_to_bf16(c.d_moe_part_f32, c.d_part_bf16, size_t(M) * kDim, c.stream);
                }
            }
            if (do_collect) {
                DSV41_HIP_CHECK(hipSetDevice(0));
                DSV41_HIP_CHECK(hipEventSynchronize(ctx[0].ev_router_done));
                rarebal_collector->record_routed_batch(block_id, M, top_k, ctx[0].h_topk_ids, rarebal_collector->h_x_pinned);
            }
            if (next_norm_tp0 != nullptr && M <= kMhcFusedMaxM) {
                all_reduce_tp3_f32_mhc_fused(
                    ctx[0].d_moe_part_f32, ctx[1].d_moe_part_f32, ctx[2].d_moe_part_f32,
                    nullptr, nullptr, nullptr, in_h_slot, out_h_slot, M,
                    next_norm_tp0, next_norm_tp1, next_norm_tp2,
                    next_emit_fp8, /*signs_block_id=*/-1, next_emit_tp0_raw_sub, /*emit_tp0_rot_bf16=*/false);
            } else if (M <= kF32RingMaxM) {
                all_reduce_tp3_f32_hc_post(ctx[0].d_moe_part_f32, ctx[1].d_moe_part_f32, ctx[2].d_moe_part_f32,
                                           nullptr, nullptr, nullptr, in_h_slot, out_h_slot, M);
            } else {
                all_reduce_tp3_bf16(ctx[0].d_part_bf16, ctx[1].d_part_bf16, ctx[2].d_part_bf16,
                                    ctx[0].d_sub_bf16,  ctx[1].d_sub_bf16,  ctx[2].d_sub_bf16,
                                    size_t(M) * kDim);
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    launch_hc_post(c.d_sub_bf16, c.d_h_bf16[in_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                   c.d_h_bf16[out_h_slot], M, c.stream);
                }
            }
            return;
        }

        // Wave 11 True 5-Tier Concurrent Decode Fast Path (M <= 64, 0 CPU sync stalls across 40 layers!):
        //   Tier 1a (3x 32G MI50 TP3):   [0..105)   HLUT4 fdot2 grouped
        //   Tier 1b (16G MI50 dev3):     [105..126) HLUT4 fdot2 grouped via coherent host ring
        //   Tier 1c (16G MI50 dev4):     [126..136) HLUT4 fdot2 grouped via coherent host ring
        //   Tier 2  (3x Blackhole P150A):[136..266) HLUT4 HiFi2+FP32acc SwiGLU10 via /dsv41_p150_ipc fast ring
        //   Tier 3  (26-core DDR4 AVX2): [266..384) HLUT4 AnonHugePages woken off dev3_slot->ready_seq
        const bool use_dev3_bb = (dev3_engine.active() && b0.dev3_hlut4_count > 0);
        const bool use_dev4_bb = (dev4_engine.active() && b0.dev4_hlut4_count > 0);
        const bool use_ddr4_bb = (ddr4_engine.active() && b0.ddr4_hlut4_count > 0);
        if (M <= kF32RingMaxM && dual_stream_overlap && p150_shm.ptr && p150_shm_pinned &&
            d_p150_shm_ptr != nullptr && !rarebal_collector && !sync_timers && !collect_router_stats &&
            (!use_ddr4_bb || (use_dev3_bb && h_ddr4_fast_ring != nullptr)))
        {
            uint32_t posted_p150_seq = 0u;
            uint32_t posted_dev3_seq = 0u;
            uint32_t posted_dev4_seq = 0u;
            Hlut4OffloadSlot*  dev3_slot = nullptr;
            Hlut4OffloadSlot*  dev4_slot = nullptr;
            Dsv41Ddr4FastSlot* ddr4_slot = nullptr;
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& b = c.blocks[block_id];
                launch_bf16_gemm(c.d_x_bf16, b.d_gate_w, nullptr, c.d_gate_logits_f32,
                                 M, b.n_routed_experts, kDim, true, c.stream);
                const uint16_t* d_perm_row = (expert_perm_active && block_id < kNumLayers)
                    ? (c.d_expert_perm + size_t(block_id) * size_t(kBackboneExperts))
                    : nullptr;
                launch_moe_gate(c.d_gate_logits_f32, b.d_gate_bias, b.d_gate_bias_vl,
                                use_image_mask ? c.d_image_mask : nullptr,
                                c.d_topk_ids, c.d_topk_weights,
                                M, b.n_routed_experts, top_k, kRouteScale, c.stream,
                                d_perm_row);
                if (draft_cold_coalesce_thresh > 0.0f && M > 2 && b.ddr4_hlut4_count > 0) {
                    launch_dsv41_draft_coalesce_top6(
                        c.d_topk_ids, c.d_topk_weights, M, top_k,
                        b.ddr4_hlut4_begin, draft_cold_coalesce_thresh, c.stream);
                }
                if (tp == 0) {
                    const bool has_offload_dual = (use_dev3_bb || use_dev4_bb);
                    if (has_offload_dual) {
                        DSV41_HIP_CHECK(hipEventRecord(c.ev_router_gemm_done, c.stream));
                    }
                    posted_p150_seq = ++p150_seq_counter;
                    launch_stage_and_arm_p150_shm(
                        d_p150_shm_ptr, c.d_p150_wg_sync,
                        c.d_topk_ids, c.d_topk_weights, e8_rans4_moe_layers_all ? c.d_x_bf16 : c.d_part_bf16,
                        static_cast<uint32_t>(block_id), M, top_k, b.p150_hlut4_begin,
                        posted_p150_seq, c.stream, b.p150_decode_count);
                    const uint16_t* d_offload_x = e8_rans4_moe_layers_all ? c.d_x_bf16 : c.d_x_rot_f16;
                    if (use_dev3_bb && use_dev4_bb) {
                        DSV41_HIP_CHECK(hipStreamWaitEvent(c.router_stream, c.ev_router_gemm_done, 0));
                        posted_dev3_seq = dev3_engine.next_bb_fast_seq();
                        posted_dev4_seq = dev4_engine.next_bb_fast_seq();
                        dev3_slot = dev3_engine.bb_fast_slot(posted_dev3_seq);
                        dev4_slot = dev4_engine.bb_fast_slot(posted_dev4_seq);
                        if (use_ddr4_bb) {
                            ddr4_slot = &h_ddr4_fast_ring[(posted_dev3_seq - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u)];
                        }
                        uint32_t* d_sync0 = c.d_dev3_stage_wg_sync +
                                            (kHlut4OffloadRingSlots + ((posted_dev3_seq - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u))) * 16u;
                        launch_stage_and_arm_hlut4_dual(
                            dev3_slot, dev4_slot, d_sync0,
                            c.d_topk_ids, c.d_topk_weights, d_offload_x,
                            static_cast<uint32_t>(block_id), M, top_k,
                            b.dev3_hlut4_begin, b.dev3_hlut4_begin + b.dev3_hlut4_count,
                            b.dev4_hlut4_begin, b.dev4_hlut4_begin + b.dev4_hlut4_count,
                            posted_dev3_seq, posted_dev4_seq, c.router_stream);
                        (void)hipStreamQuery(c.router_stream);
                    } else if (use_dev3_bb) {
                        DSV41_HIP_CHECK(hipStreamWaitEvent(c.router_stream, c.ev_router_gemm_done, 0));
                        posted_dev3_seq = dev3_engine.next_bb_fast_seq();
                        dev3_slot = dev3_engine.bb_fast_slot(posted_dev3_seq);
                        if (use_ddr4_bb) {
                            ddr4_slot = &h_ddr4_fast_ring[(posted_dev3_seq - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u)];
                        }
                        uint32_t* d_sync0 = c.d_dev3_stage_wg_sync +
                                            (kHlut4OffloadRingSlots + ((posted_dev3_seq - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u))) * 16u;
                        launch_stage_and_arm_hlut4_single(
                            dev3_slot, d_sync0, c.d_topk_ids, c.d_topk_weights,
                            d_offload_x, nullptr,
                            static_cast<uint32_t>(block_id), M, top_k,
                            b.dev3_hlut4_begin, b.dev3_hlut4_begin + b.dev3_hlut4_count,
                            /*include_mtp_shared=*/0u, posted_dev3_seq, c.router_stream);
                        (void)hipStreamQuery(c.router_stream);
                    } else if (use_dev4_bb) {
                        DSV41_HIP_CHECK(hipStreamWaitEvent(c.router_stream, c.ev_router_gemm_done, 0));
                        posted_dev4_seq = dev4_engine.next_bb_fast_seq();
                        dev4_slot = dev4_engine.bb_fast_slot(posted_dev4_seq);
                        uint32_t* d_sync0 = c.d_dev3_stage_wg_sync +
                                            (2u * kHlut4OffloadRingSlots + ((posted_dev4_seq - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u))) * 16u;
                        launch_stage_and_arm_hlut4_single(
                            dev4_slot, d_sync0, c.d_topk_ids, c.d_topk_weights,
                            d_offload_x, nullptr,
                            static_cast<uint32_t>(block_id), M, top_k,
                            b.dev4_hlut4_begin, b.dev4_hlut4_begin + b.dev4_hlut4_count,
                            /*include_mtp_shared=*/0u, posted_dev4_seq, c.router_stream);
                        (void)hipStreamQuery(c.router_stream);
                    }
                    (void)hipStreamQuery(c.stream);
                }
            }

            if (deferred_hc_ffn_block >= 0) {
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& b = c.blocks[block_id];
                    launch_hc_mixes(c.d_h_bf16[in_h_slot], b.d_hc_ffn_fn, b.d_hc_ffn_scale, b.d_hc_ffn_base,
                                    c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                    c.d_pre_mix_f32[out_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                    M, kNormEps, kHcSinkhornIters, kHcEps, c.stream,
                                    (fused_mhc_norm && M <= 8) ? c.hc_wg_sync_ptr() : nullptr);
                }
            }

            const int P_tot = M * top_k;
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& b = c.blocks[block_id];

                if (!x_and_fp8_and_wht_precomputed) {
                    launch_act_quant_ue8m0_32(c.d_x_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, M, kDim, false, c.stream);
                }
                launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_sh_w13_w, b.d_sh_w13_s, c.d_sh_gateup_bf16, nullptr,
                                M, 2 * kSharedInterTp, kDim, false, false, c.stream);
                launch_swiglu10_split_quant_ue8m0_32(c.d_sh_gateup_bf16, c.d_fp8_act, c.d_fp8_scale,
                                                     M, kSharedInterTp, c.stream);
                launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_sh_w2_w, b.d_sh_w2_s, nullptr, c.d_moe_part_f32,
                                M, kDim, kSharedInterTp, true, false, c.stream);

                if (b.tp3_hlut4_count > 0 && (e8_rans4_moe_layers_all ? b.e8_rans4_gpu.active : (b.d_hlut4_gate_tiles != nullptr))) {
                    const int max_act = std::min(b.tp3_hlut4_count, P_tot);
                    launch_hlut4_build_ranged_csr(
                        c.d_topk_ids, c.d_topk_weights,
                        c.d_active_experts, c.d_csr_offsets, c.d_routed_pairs,
                        M, top_k, 0, b.tp3_hlut4_count, c.stream);
                    if (e8_rans4_moe_layers_all) {
                        launch_e8_rans4_moe_grouped(
                            b.e8_rans4_gpu, c.d_x_bf16, c.d_active_experts, c.d_csr_offsets, c.d_routed_pairs,
                            nullptr, max_act, M, c.d_hlut4_inter_f16, c.d_moe_part_f32,
                            reinterpret_cast<float*>(c.d_q_bf16), c.d_hlut4_row_pair_idx, c.d_hlut4_row_pair_cnt, c.stream);
                        if (tp == 0) e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);
                    } else {
                        launch_hlut4_fdot2_grouped_f16(
                            c.d_x_rot_f16, c.d_active_experts, c.d_csr_offsets, c.d_routed_pairs,
                            nullptr, max_act, b.tp3_hlut4_count, kSharedInterTp,
                            b.d_hlut4_gate_tiles, b.d_hlut4_up_tiles, b.d_hlut4_down_tiles,
                            b.d_hlut4_levels8, b.d_signs_i,
                            c.d_hlut4_inter_f16, c.d_moe_part_f32, c.stream,
                            (M <= 64 ? reinterpret_cast<float*>(c.d_q_bf16) : nullptr),
                            c.d_hlut4_row_pair_idx,
                            c.d_hlut4_row_pair_cnt,
                            M);
                    }
                }
            }

            // Cut C-5: Single-Pass Mega-mHC Fused Upload + Peer/Offload Wait + LDS Local Cache + mHC Post!
            const uint32_t rslot = (posted_p150_seq - 1u) & (DSV41_P150_FAST_RING_SLOTS - 1u);
            const uint64_t ar_seq = ++host_ar_seq;
            HostRingAllReduceSlot* ar_slot = &h_ar_ring[(ar_seq - 1ULL) & (kHostArRingSlots - 1ULL)];
            const float*    d_dev3_y       = dev3_slot ? dev3_slot->y_out_f32 : nullptr;
            const uint32_t* d_dev3_done    = dev3_slot ? &dev3_slot->done_seq : nullptr;
            const float*    d_dev4_y       = dev4_slot ? dev4_slot->y_out_f32 : nullptr;
            const uint32_t* d_dev4_done    = dev4_slot ? &dev4_slot->done_seq : nullptr;
            const float*    d_ddr4_y       = ddr4_slot ? ddr4_slot->y_out_f32 : nullptr;
            const uint32_t* d_ddr4_done    = ddr4_slot ? &ddr4_slot->done_seq : nullptr;
            const uint32_t* d_ddr4_has_out = ddr4_slot ? &ddr4_slot->has_output : nullptr;
            const uint32_t  ddr4_req_seq   = ddr4_slot ? posted_dev3_seq : 0u;
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                if (next_norms[tp] != nullptr && M <= kMhcFusedMaxM) {
                    launch_w11_mega_mhc_fused(
                        c.d_moe_part_f32, d_p150_fast_y_out_bf16[tp][rslot],
                        c.d_h_bf16[in_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32, c.d_h_bf16[out_h_slot],
                        c.d_pre_mix_f32[out_h_slot], next_norms[tp], c.d_x_bf16,
                        (next_emit_tp0_raw_sub && tp == 0) ? c.d_sub_bf16 : nullptr,
                        next_emit_fp8 ? c.d_fp8_act : nullptr,
                        next_emit_fp8 ? c.d_fp8_scale : nullptr,
                        nullptr, nullptr, nullptr,
                        kNormEps, ar_slot, tp, ar_seq, M, c.stream,
                        d_p150_resp_seq[tp], posted_p150_seq,
                        (tp == 0 && rtc_active_in_chunk) ? d_stage_rtc : nullptr,
                        d_dev3_y, d_dev3_done, posted_dev3_seq,
                        d_dev4_y, d_dev4_done, posted_dev4_seq,
                        d_ddr4_y, d_ddr4_done, d_ddr4_has_out, ddr4_req_seq);
                } else {
                    launch_host_ring_upload_f32(c.d_moe_part_f32, ar_slot, tp, ar_seq, M, c.stream);
                    launch_host_ring_finish_f32_hc_post(
                        c.d_moe_part_f32, d_p150_fast_y_out_bf16[tp][rslot],
                        c.d_h_bf16[in_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32, c.d_h_bf16[out_h_slot],
                        ar_slot, tp, ar_seq, M, c.stream,
                        d_p150_resp_seq[tp], posted_p150_seq,
                        (tp == 0 && rtc_active_in_chunk) ? d_stage_rtc : nullptr,
                        d_dev3_y, d_dev3_done, posted_dev3_seq,
                        d_dev4_y, d_dev4_done, posted_dev4_seq,
                        d_ddr4_y, d_ddr4_done, d_ddr4_has_out, ddr4_req_seq);
                }
            }
            return;
        }

        // Wave 7A / 9.2 Backbone MoE (prefill M > 64, RAREBAL collector, or --no-dual-stream-overlap):
        if (deferred_hc_ffn_block >= 0) {
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& b = c.blocks[block_id];
                launch_hc_mixes(c.d_h_bf16[in_h_slot], b.d_hc_ffn_fn, b.d_hc_ffn_scale, b.d_hc_ffn_base,
                                c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                c.d_pre_mix_f32[out_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                M, kNormEps, kHcSinkhornIters, kHcEps, c.stream,
                                (fused_mhc_norm && M <= 8) ? c.hc_wg_sync_ptr() : nullptr);
            }
        }
        {
            DSV41_HIP_CHECK(hipSetDevice(0));
            auto& c0 = ctx[0];
            const auto& bm0 = c0.blocks[block_id];
            DSV41_HIP_CHECK(hipEventRecord(c0.ev_x_ready, c0.stream));
            DSV41_HIP_CHECK(hipStreamWaitEvent(c0.router_stream, c0.ev_x_ready, 0));
            if (c0.offload_consumed_pending) {
                DSV41_HIP_CHECK(hipStreamWaitEvent(c0.router_stream, c0.ev_offload_consumed, 0));
            }
            if (!(rocblas_prefill_enabled && c0.rb_prefill.run_bf16_gemm(
                    c0.d_x_bf16, bm0.d_gate_w, nullptr, c0.d_gate_logits_f32,
                    M, bm0.n_routed_experts, kDim, true, c0.router_stream))) {
                launch_bf16_gemm(c0.d_x_bf16, bm0.d_gate_w, nullptr, c0.d_gate_logits_f32,
                                 M, bm0.n_routed_experts, kDim, true, c0.router_stream);
            }
            DSV41_HIP_CHECK(hipEventRecord(c0.ev_router_gemm_done, c0.router_stream));
            const uint16_t* d_perm_row0 = (expert_perm_active && block_id < kNumLayers)
                ? (c0.d_expert_perm + size_t(block_id) * size_t(kBackboneExperts))
                : nullptr;
            launch_moe_gate(c0.d_gate_logits_f32, bm0.d_gate_bias, bm0.d_gate_bias_vl,
                            use_image_mask ? c0.d_image_mask : nullptr,
                            c0.d_topk_ids, c0.d_topk_weights,
                            M, bm0.n_routed_experts, top_k, kRouteScale, c0.router_stream,
                            d_perm_row0);
            DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_topk_ids, c0.d_topk_ids, size_t(M) * top_k * sizeof(int32_t),
                                           hipMemcpyDeviceToHost, c0.router_stream));
            DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_topk_w, c0.d_topk_weights, size_t(M) * top_k * sizeof(float),
                                           hipMemcpyDeviceToHost, c0.router_stream));
            const bool p150_direct = (p150_shm.ptr != nullptr && p150_shm_pinned && M <= int(DSV41_P150_MAX_ROWS));
            const bool any_offload_bb = (dev3_engine.active() && bm0.dev3_hlut4_count > 0) ||
                                        (dev4_engine.active() && bm0.dev4_hlut4_count > 0) ||
                                        (ddr4_engine.active() && bm0.ddr4_hlut4_count > 0);
            const bool dev3_int8_wire = (!e8_rans4_moe_layers_all && any_offload_bb && M >= 64);
            if (p150_shm.ptr) {
                uint16_t* dst_x = p150_direct ? p150_shm.ptr->x_in_bf16 : c0.h_x_moe_bf16;
                DSV41_HIP_CHECK(hipMemcpyAsync(dst_x, e8_rans4_moe_layers_all ? c0.d_x_bf16 : c0.d_part_bf16,
                                               size_t(M) * kDim * sizeof(uint16_t),
                                               hipMemcpyDeviceToHost, c0.router_stream));
            }
            if (dev3_int8_wire) {
                // Wave 11: Single INT8-BLK128 quant pass + single DMA into shared pinned DDR4 staging
                // read concurrently by dev3, dev4, AND 26-core EPYC DDR4 AVX2 — 0 duplicate D2H traffic!
                int8_t*   d_i8_tmp  = reinterpret_cast<int8_t*>(c0.d_wo_mid_bf16);
                uint16_t* d_sc_tmp  = reinterpret_cast<uint16_t*>(d_i8_tmp + ((size_t(M) * kDim + 255u) & ~255u));
                int8_t*   shared_i8 = dev3_engine.active() ? dev3_engine.prefill_x_i8_staging()
                                      : (dev4_engine.active() ? dev4_engine.prefill_x_i8_staging() : c0.h_shared_x_i8);
                uint16_t* shared_sc = dev3_engine.active() ? dev3_engine.prefill_x_scales_staging()
                                      : (dev4_engine.active() ? dev4_engine.prefill_x_scales_staging() : c0.h_shared_x_sc);
                launch_w94_quant_f16_to_int8_rowwise(c0.d_x_rot_f16, d_i8_tmp, d_sc_tmp, M, kDim, c0.router_stream);
                DSV41_HIP_CHECK(hipMemcpyAsync(shared_i8, d_i8_tmp,
                                               size_t(M) * kDim * sizeof(int8_t),
                                               hipMemcpyDeviceToHost, c0.router_stream));
                DSV41_HIP_CHECK(hipMemcpyAsync(shared_sc, d_sc_tmp,
                                               size_t(M) * size_t(kDim / 128) * sizeof(uint16_t),
                                               hipMemcpyDeviceToHost, c0.router_stream));
            } else if (any_offload_bb && ((e8_rans4_moe_layers_all && !p150_direct) || !p150_shm.ptr || (!e8_rans4_moe_layers_all && ddr4_engine.active() && bm0.ddr4_hlut4_count > 0))) {
                DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_x_rot_f16, e8_rans4_moe_layers_all ? c0.d_x_bf16 : c0.d_x_rot_f16,
                                               size_t(M) * kDim * sizeof(uint16_t),
                                               hipMemcpyDeviceToHost, c0.router_stream));
            }
            if (rarebal_collector && rarebal_collector->need_x_copy(block_id) && rarebal_collector->h_x_pinned) {
                DSV41_HIP_CHECK(hipMemcpyAsync(rarebal_collector->h_x_pinned, c0.d_x_bf16,
                                               size_t(M) * kDim * sizeof(uint16_t),
                                               hipMemcpyDeviceToHost, c0.router_stream));
            }
            DSV41_HIP_CHECK(hipEventRecord(c0.ev_router_done, c0.router_stream));
            (void)hipStreamQuery(c0.router_stream);
        }

        // Wave 9.3 Phase B: Overlap shared_experts on tp=0,1,2 (c.stream) with tp=0 router_stream D2H + CPU routing!
        auto launch_shared_experts_all_tp = [&]() {
            const auto t_sh0 = std::chrono::steady_clock::now();
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& b = c.blocks[block_id];
                if (!x_and_fp8_and_wht_precomputed) {
                    launch_act_quant_ue8m0_32(c.d_x_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, M, kDim, false, c.stream);
                }
                if (tp == 0 && rocblas_prefill_enabled && M >= std::min(2048, dense_hhhs_thresh_m)) {
                    DSV41_HIP_CHECK(hipStreamWaitEvent(c.stream, c.ev_router_gemm_done, 0));
                }
                dispatch_fp8_gemm(c, c.d_fp8_act, c.d_fp8_scale, b.d_sh_w13_w, b.d_sh_w13_s, c.d_sh_gateup_bf16, nullptr,
                                  M, 2 * kSharedInterTp, kDim, false, false);
                launch_swiglu10_split_quant_ue8m0_32(c.d_sh_gateup_bf16, c.d_fp8_act, c.d_fp8_scale,
                                                     M, kSharedInterTp, c.stream);
                dispatch_fp8_gemm(c, c.d_fp8_act, c.d_fp8_scale, b.d_sh_w2_w, b.d_sh_w2_s, nullptr, c.d_moe_part_f32,
                                  M, kDim, kSharedInterTp, true, false);
            }
            if (sync_timers) {
                sync_tp0_if_profiling();
                sub_moe_sh_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sh0).count();
            }
        };
        // Wave 11 Stage C: Launch shared_experts on tp=0,1,2 IMMEDIATELY so 95 ms of sh_w13/sh_w2 overlaps
        // 100% with tp=0's router_stream SDMA D2H (x_in_bf16 + shared_i8) and host routing!
        launch_shared_experts_all_tp();
        prefill_xray.mark(block_id, 5, ctx[0].stream);
        DSV41_HIP_CHECK(hipSetDevice(0));
        DSV41_HIP_CHECK(hipEventSynchronize(ctx[0].ev_router_done));

        mi50_pairs_buf.clear();
        dev3_hlut4_pairs_buf.clear();
        dev4_hlut4_pairs_buf.clear();
        ddr4_routes_buf.clear();
        auto* shm = p150_shm.ptr;
        bool any_p150 = false;
        bool p150_split_active = (shm != nullptr && M > int(DSV41_P150_MAX_ROWS));
        bool p150_slice0_posted = false;
        bool p150_slice0_collected = false;
        bool p150_slice1_posted = false;
        int  p150_slice0_rows = std::min(M, int(DSV41_P150_MAX_ROWS));
        int  p150_slice1_rows = std::max(0, M - p150_slice0_rows);
        uint32_t posted_p150_seq = 0u;
        uint32_t posted_dev3_prefill_seq = 0u;
        uint32_t posted_dev4_prefill_seq = 0u;
        bool posted_ddr4_prefill = false;

        const int32_t* ids = ctx[0].h_topk_ids;
        const float*   ws  = ctx[0].h_topk_w;
        const int p150_beg = b0.p150_hlut4_begin;
        const int eff_p150_cnt = (M >= 64) ? b0.p150_hlut4_count : b0.p150_decode_count;
        const int p150_end = p150_beg + eff_p150_cnt;
        const int ddr4_beg = b0.ddr4_hlut4_begin;
        const int ddr4_end = b0.ddr4_hlut4_begin + b0.ddr4_hlut4_count;

        auto fill_p150_slice_meta = [&](int r_begin, int r_cnt) -> bool {
            if (!shm || r_cnt <= 0) return false;
            bool slice_any = false;
            for (int rr = 0; rr < r_cnt; ++rr) {
                const int r = r_begin + rr;
                uint32_t p150_slot_cursor = 0u;
                for (int k = 0; k < top_k; ++k) {
                    const int32_t eid = ids[r * top_k + k];
                    const float w = ws[r * top_k + k];
                    if (eid >= p150_beg && eid < p150_end && w != 0.0f && p150_slot_cursor < DSV41_P150_MAX_SLOTS) {
                        shm->row_slots[rr][p150_slot_cursor] = eid - p150_beg;
                        shm->row_weights[rr][p150_slot_cursor] = w;
                        ++p150_slot_cursor;
                        slice_any = true;
                    }
                }
                for (uint32_t s = p150_slot_cursor; s < DSV41_P150_MAX_SLOTS; ++s) {
                    shm->row_slots[rr][s] = -1;
                    shm->row_weights[rr][s] = 0.0f;
                }
            }
            return slice_any;
        };

        for (int r = 0; r < M; ++r) {
            uint32_t p150_slot_cursor = 0u;
            for (int k = 0; k < top_k; ++k) {
                const int32_t eid = ids[r * top_k + k];
                const float w = ws[r * top_k + k];
                if (eid < 0 || eid >= kBackboneExperts || w == 0.0f) continue;
                if (collect_router_stats && block_id < kNumLayers) {
                    const uint16_t raw_e = expert_perm_active
                        ? host_expert_inv_perm[size_t(block_id)][size_t(eid)]
                        : uint16_t(eid);
                    router_hit_hist[size_t(block_id)][size_t(raw_e)].fetch_add(1ULL, std::memory_order_relaxed);
                }
                if (eid < b0.tp3_hlut4_count) {
                    mi50_pairs_buf.push_back(Mi50RoutedPair{r, eid, w, 0});
                } else if (eid >= b0.dev3_hlut4_begin && eid < b0.dev3_hlut4_begin + b0.dev3_hlut4_count) {
                    dev3_hlut4_pairs_buf.push_back(Mi50RoutedPair{r, eid - b0.dev3_hlut4_begin, w, 0});
                } else if (eid >= b0.dev4_hlut4_begin && eid < b0.dev4_hlut4_begin + b0.dev4_hlut4_count) {
                    dev4_hlut4_pairs_buf.push_back(Mi50RoutedPair{r, eid - b0.dev4_hlut4_begin, w, 0});
                } else if (shm && eid >= p150_beg && eid < p150_end && p150_slot_cursor < DSV41_P150_MAX_SLOTS) {
                    if (!p150_split_active) {
                        shm->row_slots[r][p150_slot_cursor] = eid - p150_beg;
                        shm->row_weights[r][p150_slot_cursor] = w;
                    }
                    ++p150_slot_cursor;
                    any_p150 = true;
                } else if (eid >= ddr4_beg && eid < ddr4_end) {
                    ddr4_routes_buf.push_back(Dsv41Ddr4ColdRoute{r, eid - ddr4_beg, w});
                }
            }
            if (shm && !p150_split_active) {
                for (uint32_t s = p150_slot_cursor; s < DSV41_P150_MAX_SLOTS; ++s) {
                    shm->row_slots[r][s] = -1;
                    shm->row_weights[r][s] = 0.0f;
                }
            }
        }

        // Guarantee previous layer/chunk launch_w11_add_offloads_to_bf16 / mapped-host readers
        // on ctx[0].stream have completely finished before reusing any single-slot/ring offload buffer!
        for (int tp = 0; tp < 3; ++tp) {
            if (ctx[tp].offload_consumed_pending) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                DSV41_HIP_CHECK(hipEventSynchronize(ctx[tp].ev_offload_consumed));
                ctx[tp].offload_consumed_pending = false;
            }
        }

        // 0a. Kick off 3x Blackhole P150A [136..266) doorbell FIRST over /dev/shm!
        if (any_p150 && shm) {
            if (!p150_split_active) {
                if (!p150_shm_pinned) {
                    std::memcpy(shm->x_in_bf16, ctx[0].h_x_moe_bf16, size_t(M) * kDim * sizeof(uint16_t));
                }
                shm->op = DSV41_P150_OP_MOE_FORWARD;
                shm->layer = static_cast<uint32_t>(block_id);
                shm->rows = static_cast<uint32_t>(M);
                shm->input_is_wht_rotated = e8_rans4_moe_layers_all ? 0u : 1u;
                posted_p150_seq = ++p150_seq_counter;
                shm->req_seq.store(posted_p150_seq, std::memory_order_release);
            } else {
                p150_slice0_posted = fill_p150_slice_meta(0, p150_slice0_rows);
                if (p150_slice0_posted) {
                    std::memcpy(shm->x_in_bf16, ctx[0].h_x_moe_bf16, size_t(p150_slice0_rows) * kDim * sizeof(uint16_t));
                    shm->op = DSV41_P150_OP_MOE_FORWARD;
                    shm->layer = static_cast<uint32_t>(block_id);
                    shm->rows = static_cast<uint32_t>(p150_slice0_rows);
                    shm->input_is_wht_rotated = e8_rans4_moe_layers_all ? 0u : 1u;
                    posted_p150_seq = ++p150_seq_counter;
                    shm->req_seq.store(posted_p150_seq, std::memory_order_release);
                } else {
                    std::memset(ctx[0].h_x_moe_bf16, 0, size_t(p150_slice0_rows) * kDim * sizeof(uint16_t));
                    p150_slice0_collected = true;
                    p150_slice1_posted = fill_p150_slice_meta(p150_slice0_rows, p150_slice1_rows);
                    if (p150_slice1_posted) {
                        std::memcpy(shm->x_in_bf16, ctx[0].h_x_moe_bf16 + size_t(p150_slice0_rows) * kDim,
                                    size_t(p150_slice1_rows) * kDim * sizeof(uint16_t));
                        shm->op = DSV41_P150_OP_MOE_FORWARD;
                        shm->layer = static_cast<uint32_t>(block_id);
                        shm->rows = static_cast<uint32_t>(p150_slice1_rows);
                        shm->input_is_wht_rotated = e8_rans4_moe_layers_all ? 0u : 1u;
                        posted_p150_seq = ++p150_seq_counter;
                        shm->req_seq.store(posted_p150_seq, std::memory_order_release);
                    }
                }
            }
        }

        // 0b. Stage-C Zero-Contention Cold Routing:
        //   - Heavy cold experts (>= kColdSdmaMinTokensPerExpert) split across idle dev3 (Gen4 x16, up to 8/L)
        //     and dev4 (Gen4 x4, up to 6/L) -> 0 d3w, 0 d4w, 0 ddr4w, 0 contention on bottlenecked TP3!
        //   - Light cold experts stay on 26-core DDR4 AVX2 (0 ms wait).
        //   - Set DSV41_TP3_COLD_SDMA=1 to allow overflow onto TP3 GPUs [0..2].
        const int cold_sdma_min_m = [&]() {
            const char* e = std::getenv("DSV41_COLD_SDMA_MIN_M");
            return (e && *e) ? std::max(1, std::atoi(e)) : (e8_rans4_moe_layers_all ? 8 : 32);
        }();
        const int dev3_max_cold_exps = [&]() {
            const char* e = std::getenv("DSV41_DEV3_MAX_COLD");
            return (e && *e) ? std::max(0, std::atoi(e)) : (e8_rans4_moe_layers_all ? 72 : 6);
        }();
        const int dev4_max_cold_exps = [&]() {
            const char* e = std::getenv("DSV41_DEV4_MAX_COLD");
            return (e && *e) ? std::max(0, std::atoi(e)) : (e8_rans4_moe_layers_all ? 36 : 3);
        }();
        const bool tp3_cold_sdma_env_off = (std::getenv("DSV41_TP3_COLD_SDMA") != nullptr &&
                                            std::getenv("DSV41_TP3_COLD_SDMA")[0] == '0');
        const bool allow_tp3_cold_overflow = e8_rans4_moe_layers_all
            ? (!tp3_cold_sdma_env_off &&
               ctx[0].d_cold_e8_buf[0] != nullptr &&
               ctx[1].d_cold_e8_buf[0] != nullptr &&
               ctx[2].d_cold_e8_buf[0] != nullptr &&
               rocblas_prefill_enabled && ctx[0].rb_prefill.active())
            : (ctx[0].d_cold_w1[0] != nullptr &&
               std::getenv("DSV41_TP3_COLD_SDMA") != nullptr &&
               std::getenv("DSV41_TP3_COLD_SDMA")[0] == '1');
        const uint8_t* cold_arena_ptr = (ddr4_engine.active() && !ddr4_routes_buf.empty() && block_id < kNumLayers)
                                            ? ddr4_engine.layer_arena_ptr(block_id) : nullptr;
        const auto* cold_e8_layer_ptr = (e8_rans4_moe_layers_all && ddr4_engine.active() && !ddr4_routes_buf.empty() && block_id < kNumLayers)
                                            ? ddr4_engine.e8_layer_ptr(block_id) : nullptr;
        const bool consider_gpu_cold_sdma = e8_rans4_moe_layers_all
            ? (M >= 64 && cold_e8_layer_ptr != nullptr && cold_e8_layer_ptr->loaded)
            : (M > 64 && cold_arena_ptr != nullptr && b0.d_signs_i_full != nullptr);
        std::array<std::vector<Hlut4OffloadEngine::ColdStreamExpert>, 5> cold_exps_gpu;
        std::vector<Mi50RoutedPair> cold_pairs_flat;
        std::vector<Dsv41Ddr4ColdRoute> ddr4_cpu_routes_split;
        const Dsv41Ddr4ColdRoute* ddr4_cpu_ptr = ddr4_routes_buf.data();
        int ddr4_cpu_cnt = int(ddr4_routes_buf.size());
        bool use_gpu_cold_sdma = false;
        if (consider_gpu_cold_sdma) {
            const int n_cold_slots = std::max(1, b0.ddr4_hlut4_count);
            if (e8_rans4_moe_layers_all) {
                if (plan_e8_cold_3root_split(
                        M, n_cold_slots, ddr4_routes_buf, cold_e8_layer_ptr,
                        allow_tp3_cold_overflow, /*is_wave_phase_b=*/false,
                        cold_exps_gpu, cold_pairs_flat, ddr4_cpu_routes_split))
                {
                    ddr4_cpu_ptr = ddr4_cpu_routes_split.data();
                    ddr4_cpu_cnt = int(ddr4_cpu_routes_split.size());
                    use_gpu_cold_sdma = (!cold_exps_gpu[0].empty() ||
                                         !cold_exps_gpu[1].empty() ||
                                         !cold_exps_gpu[2].empty());
                }
            } else {
            std::vector<int> c_cnt(size_t(n_cold_slots), 0);
            for (const auto& rt : ddr4_routes_buf) {
                if (rt.local_slot >= 0 && rt.local_slot < n_cold_slots) ++c_cnt[size_t(rt.local_slot)];
            }
            std::vector<std::pair<int, int>> heavy_slots;
            for (int s = 0; s < n_cold_slots; ++s) {
                if (c_cnt[size_t(s)] >= cold_sdma_min_m) {
                    heavy_slots.push_back({c_cnt[size_t(s)], s});
                }
            }
            if (!heavy_slots.empty()) {
                std::sort(heavy_slots.begin(), heavy_slots.end(), [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
                const bool dev3_can_sdma = (M >= 64 && dev3_engine.active() && dev3_engine.has_cold_sdma());
                const bool dev4_can_sdma = (M >= 64 && dev4_engine.active() && dev4_engine.has_cold_sdma());
                const size_t cap_d3 = dev3_can_sdma ? size_t(dev3_max_cold_exps) : 0u;
                const size_t cap_d4 = dev4_can_sdma ? size_t(dev4_max_cold_exps) : 0u;
                const size_t max_gpu_cold = allow_tp3_cold_overflow
                    ? heavy_slots.size()
                    : std::min<size_t>(heavy_slots.size(), cap_d3 + cap_d4);
                if (max_gpu_cold > 0u) {
                    std::vector<uint8_t> is_gpu_slot(size_t(n_cold_slots), 0u);
                    for (size_t hi = 0; hi < max_gpu_cold; ++hi) is_gpu_slot[size_t(heavy_slots[hi].second)] = 1u;
                    std::vector<int> c_off(size_t(n_cold_slots + 1), 0);
                    int c_tot = 0;
                    for (int s = 0; s < n_cold_slots; ++s) {
                        c_off[size_t(s)] = c_tot;
                        if (is_gpu_slot[size_t(s)]) c_tot += c_cnt[size_t(s)];
                    }
                    c_off[size_t(n_cold_slots)] = c_tot;
                    cold_pairs_flat.resize(size_t(c_tot));
                    ddr4_cpu_routes_split.reserve(ddr4_routes_buf.size() - size_t(c_tot));
                    std::vector<int> c_cur(c_off.begin(), c_off.begin() + n_cold_slots);
                    for (const auto& rt : ddr4_routes_buf) {
                        if (rt.local_slot >= 0 && rt.local_slot < n_cold_slots && is_gpu_slot[size_t(rt.local_slot)]) {
                            cold_pairs_flat[size_t(c_cur[size_t(rt.local_slot)]++)] =
                                Mi50RoutedPair{rt.row, rt.local_slot, rt.weight, 0};
                        } else {
                            ddr4_cpu_routes_split.push_back(rt);
                        }
                    }
                    ddr4_cpu_ptr = ddr4_cpu_routes_split.data();
                    ddr4_cpu_cnt = int(ddr4_cpu_routes_split.size());

                    std::vector<Hlut4OffloadEngine::ColdStreamExpert> touched;
                    touched.reserve(max_gpu_cold);
                    for (size_t hi = 0; hi < max_gpu_cold; ++hi) {
                        const int s = heavy_slots[hi].second;
                        touched.push_back(Hlut4OffloadEngine::ColdStreamExpert{s, c_off[size_t(s)], c_cnt[size_t(s)]});
                    }
                    size_t tp_start = 0u;
                    for (size_t ti = 0; ti < touched.size(); ++ti) {
                        const bool d3_ok = (cold_exps_gpu[3].size() < cap_d3);
                        const bool d4_ok = (cold_exps_gpu[4].size() < cap_d4);
                        if (!d3_ok && !d4_ok) { tp_start = ti; break; }
                        const bool pick_d3 = d3_ok && (!d4_ok || (cold_exps_gpu[3].size() < 2u * cold_exps_gpu[4].size() + 2u));
                        if (pick_d3) {
                            cold_exps_gpu[3].push_back(touched[ti]);
                        } else {
                            cold_exps_gpu[4].push_back(touched[ti]);
                        }
                        tp_start = ti + 1u;
                    }
                    if (allow_tp3_cold_overflow && tp_start < touched.size()) {
                        use_gpu_cold_sdma = true;
                        std::array<int, 3> gpu_exp_load{0, 0, 0};
                        std::array<int, 3> gpu_pair_load{0, 0, 0};
                        for (size_t ti = tp_start; ti < touched.size(); ++ti) {
                            const auto& ce = touched[ti];
                            int best_g = 0;
                            for (int g = 1; g < 3; ++g) {
                                if (gpu_exp_load[size_t(g)] < gpu_exp_load[size_t(best_g)] ||
                                    (gpu_exp_load[size_t(g)] == gpu_exp_load[size_t(best_g)] &&
                                     gpu_pair_load[size_t(g)] < gpu_pair_load[size_t(best_g)])) {
                                    best_g = g;
                                }
                            }
                            cold_exps_gpu[size_t(best_g)].push_back(ce);
                            ++gpu_exp_load[size_t(best_g)];
                            gpu_pair_load[size_t(best_g)] += ce.pair_cnt;
                        }
                    }
                }
            }
            }
        }

        // Kick off dev3, dev4 (resident + cold SDMA), and DDR4 AVX2 concurrently!
        // Pass 9: In E8-RANS4 mode when p150_direct is active, share the single 21 MB D2H copy in
        // shm->x_in_bf16 (strictly read-only!) across P150A, dev3, dev4, and DDR4 (saves 420 MB D2H/chunk!).
        const uint16_t* shared_e8_x_bf16 =
            (e8_rans4_moe_layers_all && shm != nullptr && p150_shm_pinned && !p150_split_active)
            ? shm->x_in_bf16 : ctx[0].h_x_rot_f16;
        const int8_t*   shared_i8_src = dev3_engine.active() ? dev3_engine.prefill_x_i8_staging()
                                        : (dev4_engine.active() ? dev4_engine.prefill_x_i8_staging() : ctx[0].h_shared_x_i8);
        const uint16_t* shared_sc_src = dev3_engine.active() ? dev3_engine.prefill_x_scales_staging()
                                        : (dev4_engine.active() ? dev4_engine.prefill_x_scales_staging() : ctx[0].h_shared_x_sc);
        const bool dev3_has_work = dev3_engine.active() && (!dev3_hlut4_pairs_buf.empty() || !cold_exps_gpu[3].empty());
        const bool dev4_has_work = dev4_engine.active() && (!dev4_hlut4_pairs_buf.empty() || !cold_exps_gpu[4].empty());
        const bool dev3_used_int8_wire = (!e8_rans4_moe_layers_all && dev3_has_work && M >= 64);
        const bool dev4_used_int8_wire = (!e8_rans4_moe_layers_all && dev4_has_work && M >= 64);
        const bool dev3_used_e8_bf16_wire = (e8_rans4_moe_layers_all && dev3_has_work && M >= 64);
        const bool dev4_used_e8_bf16_wire = (e8_rans4_moe_layers_all && dev4_has_work && M >= 64);
        const bool dev3_out_bf16 = (dev3_used_int8_wire || dev3_used_e8_bf16_wire);
        const bool dev4_out_bf16 = (dev4_used_int8_wire || dev4_used_e8_bf16_wire);
        if (dev3_has_work) {
            if (dev3_used_int8_wire) {
                posted_dev3_prefill_seq = dev3_engine.submit_prefill_int8_shared_async(
                    block_id, M, shared_i8_src, shared_sc_src,
                    dev3_hlut4_pairs_buf.data(), int(dev3_hlut4_pairs_buf.size()), /*out_bf16=*/true,
                    cold_exps_gpu[3].empty() ? nullptr : cold_arena_ptr,
                    cold_exps_gpu[3].empty() ? nullptr : cold_exps_gpu[3].data(),
                    int(cold_exps_gpu[3].size()),
                    cold_exps_gpu[3].empty() ? nullptr : cold_pairs_flat.data());
            } else if (dev3_used_e8_bf16_wire) {
                posted_dev3_prefill_seq = dev3_engine.submit_prefill_e8_sdma_async(
                    block_id, M, shared_e8_x_bf16,
                    dev3_hlut4_pairs_buf.data(), int(dev3_hlut4_pairs_buf.size()), /*out_bf16=*/true,
                    cold_exps_gpu[3].empty() ? nullptr : cold_e8_layer_ptr,
                    cold_exps_gpu[3].empty() ? nullptr : cold_exps_gpu[3].data(),
                    int(cold_exps_gpu[3].size()),
                    cold_exps_gpu[3].empty() ? nullptr : cold_pairs_flat.data());
            } else {
                const bool dev3_reuse_bf16 = (!e8_rans4_moe_layers_all && shm != nullptr && !ddr4_engine.active());
                const uint16_t* dev3_x_src = e8_rans4_moe_layers_all
                    ? shared_e8_x_bf16
                    : (dev3_reuse_bf16
                       ? ((p150_shm_pinned && !p150_split_active) ? shm->x_in_bf16 : ctx[0].h_x_moe_bf16)
                       : ctx[0].h_x_rot_f16);
                posted_dev3_prefill_seq = dev3_engine.submit_prefill_async(
                    block_id, M, dev3_x_src, nullptr,
                    dev3_hlut4_pairs_buf.data(), int(dev3_hlut4_pairs_buf.size()),
                    /*include_mtp_shared=*/false, /*x_is_bf16=*/(e8_rans4_moe_layers_all || dev3_reuse_bf16));
            }
        }
        if (dev4_has_work) {
            if (dev4_used_int8_wire) {
                posted_dev4_prefill_seq = dev4_engine.submit_prefill_int8_shared_async(
                    block_id, M, shared_i8_src, shared_sc_src,
                    dev4_hlut4_pairs_buf.data(), int(dev4_hlut4_pairs_buf.size()), /*out_bf16=*/true,
                    cold_exps_gpu[4].empty() ? nullptr : cold_arena_ptr,
                    cold_exps_gpu[4].empty() ? nullptr : cold_exps_gpu[4].data(),
                    int(cold_exps_gpu[4].size()),
                    cold_exps_gpu[4].empty() ? nullptr : cold_pairs_flat.data());
            } else if (dev4_used_e8_bf16_wire) {
                posted_dev4_prefill_seq = dev4_engine.submit_prefill_e8_sdma_async(
                    block_id, M, shared_e8_x_bf16,
                    dev4_hlut4_pairs_buf.data(), int(dev4_hlut4_pairs_buf.size()), /*out_bf16=*/true,
                    cold_exps_gpu[4].empty() ? nullptr : cold_e8_layer_ptr,
                    cold_exps_gpu[4].empty() ? nullptr : cold_exps_gpu[4].data(),
                    int(cold_exps_gpu[4].size()),
                    cold_exps_gpu[4].empty() ? nullptr : cold_pairs_flat.data());
            } else {
                const bool dev4_reuse_bf16 = (!e8_rans4_moe_layers_all && shm != nullptr && !ddr4_engine.active());
                const uint16_t* dev4_x_src = e8_rans4_moe_layers_all
                    ? shared_e8_x_bf16
                    : (dev4_reuse_bf16
                       ? ((p150_shm_pinned && !p150_split_active) ? shm->x_in_bf16 : ctx[0].h_x_moe_bf16)
                       : ctx[0].h_x_rot_f16);
                posted_dev4_prefill_seq = dev4_engine.submit_prefill_async(
                    block_id, M, dev4_x_src, nullptr,
                    dev4_hlut4_pairs_buf.data(), int(dev4_hlut4_pairs_buf.size()),
                    /*include_mtp_shared=*/false, /*x_is_bf16=*/(e8_rans4_moe_layers_all || dev4_reuse_bf16));
            }
        }
        if (ddr4_engine.active() && ddr4_cpu_cnt > 0 && h_ddr4_prefill_y_f32 != nullptr) {
            if (e8_rans4_moe_layers_all) {
                ddr4_engine.submit_async_bf16(
                    block_id, shared_e8_x_bf16, M,
                    ddr4_cpu_ptr, ddr4_cpu_cnt, h_ddr4_prefill_y_f32, h_ddr4_prefill_y_bf16);
            } else if (M >= 64) {
                ddr4_engine.submit_async_int8_blk128(
                    block_id, shared_i8_src, shared_sc_src, M,
                    ddr4_cpu_ptr, ddr4_cpu_cnt, h_ddr4_prefill_y_f32);
            } else {
                ddr4_engine.submit_async_f16(
                    block_id, ctx[0].h_x_rot_f16, M,
                    ddr4_cpu_ptr, ddr4_cpu_cnt, h_ddr4_prefill_y_f32);
            }
            posted_ddr4_prefill = true;
        }
        if (sync_timers) {
            sub_moe_router_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_moe0).count();
        }

        // 2. Launch TP3 routed experts [0 .. tp3_hlut4_count) overlapping dev3, dev4, P150A, & DDR4!
        //    AND pre-issue slot-0 Cold SDMA H2D on ALL THREE tp0..tp2 right now so DMA overlaps resident compute!
        std::array<bool, 3> tp3_cold_slot0_preissued{false, false, false};
        if (use_gpu_cold_sdma && e8_rans4_moe_layers_all && cold_e8_layer_ptr != nullptr && cold_e8_layer_ptr->loaded) {
            const auto& cl = *cold_e8_layer_ptr;
            for (int tp = 0; tp < 3; ++tp) {
                if (!cold_exps_gpu[size_t(tp)].empty()) {
                    const int cs0 = cold_exps_gpu[size_t(tp)][0].cold_slot;
                    const auto& meta0 = cl.experts[size_t(cs0)];
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    DSV41_HIP_CHECK(hipMemcpyAsync(c.d_cold_e8_buf[0], cl.expert_blob(cs0), meta0.total_bytes,
                                                   hipMemcpyHostToDevice, c.cold_h2d_stream));
                    DSV41_HIP_CHECK(hipEventRecord(c.ev_cold_h2d[0], c.cold_h2d_stream));
                    tp3_cold_slot0_preissued[size_t(tp)] = true;
                }
            }
        }
        const auto t_hlut0 = std::chrono::steady_clock::now();
        const int P = static_cast<int>(mi50_pairs_buf.size());
        bool tp3_xa_precomputed = false;
        const bool use_e8_split_sram_tp3 =
            (e8_rans4_moe_layers_all && P > 0 && b0.tp3_hlut4_count > 0 && b0.e8_rans4_gpu.active &&
             rocblas_prefill_enabled && ctx[0].rb_prefill.active() &&
             M >= RocblasPrefillEngine::kDefaultDenseThreshM && M <= 2048);

        if (use_e8_split_sram_tp3) {
            // Split-SRAM Stage I: Zero-Bounce, Zero-Padding Grouped LDS+VGPR v_dot2_f32_f16 Resident MoE on TP3!
            // Replaces 10,576-row padded rocBLAS HHHS + 2.7 GB/L FP16 weight bounce with 6 single-launch kernels!
            std::array<int, 256> counts{};
            for (const auto& pr : mi50_pairs_buf) ++counts[size_t(pr.expert)];
            std::array<int, 257> offsets{};
            std::array<int, 256> cursor{};
            int acc_p = 0;
            int active_exps = 0;
            for (int e = 0; e < b0.tp3_hlut4_count; ++e) {
                offsets[size_t(e)] = acc_p;
                cursor[size_t(e)] = acc_p;
                if (counts[size_t(e)] > 0) {
                    acc_p += counts[size_t(e)];
                    ++active_exps;
                }
            }
            offsets[size_t(b0.tp3_hlut4_count)] = acc_p;
            for (const auto& pr : mi50_pairs_buf) {
                ctx[0].h_routed_pairs[cursor[size_t(pr.expert)]++] = pr;
            }
            if (prefill_xray.active) {
                prefill_xray.sum_rb_e += active_exps;
            }
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& b = c.blocks[block_id];
                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_routed_pairs, ctx[0].h_routed_pairs,
                                               size_t(P) * sizeof(Mi50RoutedPair),
                                               hipMemcpyHostToDevice, c.stream));
                // Compute 1-time layer-global xa1/xa3 on M unique tokens (reused by resident + cold SDMA!)
                if (tp == 0 && prefill_xray.active && block_id == 2) {
                    DSV41_HIP_CHECK(hipEventRecord(prefill_xray.res_sub_ev[0], c.stream));
                }
                launch_e8_rans4_precompute_x_alpha_gu_bf16(
                    c.d_x_bf16, b.e8_rans4_gpu.w1.d_u_layer_bf16, b.e8_rans4_gpu.w3.d_u_layer_bf16,
                    b.e8_rans4_gpu.d_xa_scratch, b.e8_rans4_gpu.d_xa_scratch + 2048ULL * 24ULL,
                    M, c.stream);
            }
            tp3_xa_precomputed = true;

            const int max_slice = std::max(64, ctx[0].rb_prefill.scratch_res_max_pairs(kSharedInterTp));
            int e_cur = 0;
            int slice_iter = 0;
            while (e_cur < b0.tp3_hlut4_count) {
                while (e_cur < b0.tp3_hlut4_count && counts[size_t(e_cur)] <= 0) ++e_cur;
                if (e_cur >= b0.tp3_hlut4_count) break;
                const int slice_p0 = offsets[size_t(e_cur)];
                int slice_pairs = 0;
                int e_end = e_cur;
                while (e_end < b0.tp3_hlut4_count) {
                    const int c_e = counts[size_t(e_end)];
                    if (c_e <= 0) { ++e_end; continue; }
                    if (slice_pairs > 0 && slice_pairs + c_e > max_slice) break;
                    slice_pairs += c_e;
                    ++e_end;
                }
                if (slice_pairs <= 0) break;

                uint8_t* h_meta = ctx[0].rb_prefill.next_res_meta_host_slot();
                auto* h_tiles = reinterpret_cast<E8GroupedTileDesc*>(h_meta + RocblasPrefillEngine::kResMetaOffTiles);
                auto* h_ridx  = reinterpret_cast<int32_t*>(h_meta + RocblasPrefillEngine::kResMetaOffRowIdx);
                auto* h_rcnt  = reinterpret_cast<int32_t*>(h_meta + RocblasPrefillEngine::kResMetaOffRowCnt);
                std::memset(h_rcnt, 0, size_t(M) * sizeof(int32_t));

                int n_tiles = 0;
                int p_rel = 0;
                for (int e = e_cur; e < e_end; ++e) {
                    const int c_e = counts[size_t(e)];
                    if (c_e <= 0) continue;
                    for (int off = 0; off < c_e; off += 64) {
                        const int mc = std::min(64, c_e - off);
                        h_tiles[n_tiles++] = E8GroupedTileDesc{uint16_t(e), uint16_t(mc), p_rel + off};
                    }
                    for (int k = 0; k < c_e; ++k) {
                        const int row = ctx[0].h_routed_pairs[slice_p0 + p_rel + k].row;
                        const int slot = h_rcnt[row];
                        if (slot < 8) {
                            h_ridx[size_t(row) * 8u + size_t(slot)] = p_rel + k;
                            h_rcnt[row] = slot + 1;
                        }
                    }
                    p_rel += c_e;
                }

                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& b = c.blocks[block_id];
                    uint8_t* d_meta = c.rb_prefill.scratch_res_meta_dev();
                    DSV41_HIP_CHECK(hipMemcpyAsync(d_meta, h_meta, RocblasPrefillEngine::kResMetaSlotBytes,
                                                   hipMemcpyHostToDevice, c.stream));
                    hipEvent_t* ev7 = nullptr;
                    if (tp == 0 && slice_iter == 0 && prefill_xray.active && block_id == 2) {
                        prefill_xray.res_sub_active = true;
                        prefill_xray.res_sub_tiles = n_tiles;
                        prefill_xray.res_sub_pairs = slice_pairs;
                        ev7 = prefill_xray.res_sub_ev;
                        // Keep res_sub_ev[0] recorded before x_alpha above; let launcher record [1..6]!
                        hipEvent_t ev_pass[7] = {nullptr, ev7[1], ev7[2], ev7[3], ev7[4], ev7[5], ev7[6]};
                        launch_e8_rans4_res_grouped_lds_vgpr_moe(
                            b.e8_rans4_gpu, c.d_x_bf16,
                            b.e8_rans4_gpu.d_xa_scratch, b.e8_rans4_gpu.d_xa_scratch + 2048ULL * 24ULL,
                            reinterpret_cast<const E8GroupedTileDesc*>(d_meta + RocblasPrefillEngine::kResMetaOffTiles),
                            n_tiles, c.d_routed_pairs + slice_p0, slice_pairs, M,
                            c.rb_prefill.scratch_res_gu_f16(),
                            c.rb_prefill.scratch_res_z_f16(),
                            c.rb_prefill.scratch_res_zb_f32(slice_pairs, kSharedInterTp),
                            c.rb_prefill.scratch_res_pair_out_f32(),
                            reinterpret_cast<const int32_t*>(d_meta + RocblasPrefillEngine::kResMetaOffRowIdx),
                            reinterpret_cast<const int32_t*>(d_meta + RocblasPrefillEngine::kResMetaOffRowCnt),
                            c.d_moe_part_f32, c.stream, ev_pass);
                    } else {
                        launch_e8_rans4_res_grouped_lds_vgpr_moe(
                            b.e8_rans4_gpu, c.d_x_bf16,
                            b.e8_rans4_gpu.d_xa_scratch, b.e8_rans4_gpu.d_xa_scratch + 2048ULL * 24ULL,
                            reinterpret_cast<const E8GroupedTileDesc*>(d_meta + RocblasPrefillEngine::kResMetaOffTiles),
                            n_tiles, c.d_routed_pairs + slice_p0, slice_pairs, M,
                            c.rb_prefill.scratch_res_gu_f16(),
                            c.rb_prefill.scratch_res_z_f16(),
                            c.rb_prefill.scratch_res_zb_f32(slice_pairs, kSharedInterTp),
                            c.rb_prefill.scratch_res_pair_out_f32(),
                            reinterpret_cast<const int32_t*>(d_meta + RocblasPrefillEngine::kResMetaOffRowIdx),
                            reinterpret_cast<const int32_t*>(d_meta + RocblasPrefillEngine::kResMetaOffRowCnt),
                            c.d_moe_part_f32, c.stream, nullptr);
                    }
                    if (tp == 0) e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);
                }
                e_cur = e_end;
                ++slice_iter;
            }
            prefill_xray.mark(block_id, 6, ctx[0].stream);
            prefill_xray.mark(block_id, 7, ctx[0].stream);
        } else if (P > 0 && b0.tp3_hlut4_count > 0 && (e8_rans4_moe_layers_all ? b0.e8_rans4_gpu.active : (b0.d_hlut4_gate_tiles != nullptr))) {
            std::array<int, 256> counts{};
            for (const auto& pr : mi50_pairs_buf) {
                ++counts[size_t(pr.expert)];
            }
            const bool use_rb4 = (rocblas_prefill_enabled && ctx[0].rb_prefill.active() && M >= RocblasPrefillEngine::kDefaultDenseThreshM);
            const int eff_rb_thresh = (e8_rans4_moe_layers_all && M >= 512)
                ? std::min(rocblas_expert_thresh, 4)
                : rocblas_expert_thresh;
            rb_buckets_buf.clear();
            std::array<int, 256> cursor{};
            int hot_pos = 0;
            if (use_rb4) {
                for (int e = 0; e < b0.tp3_hlut4_count; ++e) {
                    if (counts[size_t(e)] >= eff_rb_thresh) {
                        rb_buckets_buf.push_back(RocblasPrefillEngine::ExpertBucketDesc{e, 0, counts[size_t(e)]});
                    }
                }
                std::sort(rb_buckets_buf.begin(), rb_buckets_buf.end(),
                          [](const auto& a, const auto& b) {
                              return (a.m_e != b.m_e) ? (a.m_e > b.m_e) : (a.eid < b.eid);
                          });
                for (auto& bk : rb_buckets_buf) {
                    bk.p_start = hot_pos;
                    cursor[size_t(bk.eid)] = hot_pos;
                    hot_pos += bk.m_e;
                }
            }
            const int tail_base = hot_pos;
            const int tail_pairs = P - tail_base;
            int tail_act = 0;
            ctx[0].h_csr_offsets[0] = 0;
            int rel_pos = 0;
            for (int e = 0; e < b0.tp3_hlut4_count; ++e) {
                if (counts[size_t(e)] > 0 && (!use_rb4 || counts[size_t(e)] < eff_rb_thresh)) {
                    cursor[size_t(e)] = tail_base + rel_pos;
                    ctx[0].h_active_exp[tail_act] = e;
                    rel_pos += counts[size_t(e)];
                    ctx[0].h_csr_offsets[tail_act + 1] = rel_pos;
                    ++tail_act;
                }
            }
            if (prefill_xray.active) {
                prefill_xray.sum_rb_e += int(rb_buckets_buf.size());
                prefill_xray.sum_tail_e += tail_act;
                prefill_xray.sum_tail_p += tail_pairs;
            }
            for (const auto& pr : mi50_pairs_buf) {
                ctx[0].h_routed_pairs[cursor[size_t(pr.expert)]++] = pr;
            }

            // Interleave H2D metadata & batch groups across tp=0,1,2 so all 3 MI50s execute in lockstep (0 launch skew in mar!)
            int32_t* d_meta_tp[3] = {nullptr, nullptr, nullptr};
            const int n_bks = int(rb_buckets_buf.size());
            const int max_b = (n_bks > 0) ? ctx[0].rb_prefill.max_hlut4_batch(kSharedInterTp) : 0;
            const int max_tot_rows = (n_bks > 0) ? ctx[0].rb_prefill.max_hlut4_tot_rows(kSharedInterTp) : 0;
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_routed_pairs, ctx[0].h_routed_pairs,
                                               size_t(P) * sizeof(Mi50RoutedPair),
                                               hipMemcpyHostToDevice, c.stream));
                if (n_bks > 0 && e8_rans4_moe_layers_all) {
                    launch_w93_bf16_to_f16(c.d_x_bf16, c.d_x_rot_f16, size_t(M) * size_t(kDim), c.stream);
                }
                if (n_bks > 0 && max_b >= 2) {
                    d_meta_tp[tp] = c.rb_prefill.prepare_hlut4_batch_meta(rb_buckets_buf.data(), n_bks, c.stream);
                }
            }
            if (n_bks > 0) {
                if (prefill_xray.active && block_id == 2 && e8_rans4_moe_layers_all) {
                    prefill_xray.rb_sub.begin_layer(0);
                }
                const int cap_n = std::min(n_bks, 256);
                int bi = 0;
                while (bi < n_bks) {
                    int b_cur = 1;
                    int m_pad = (rb_buckets_buf[size_t(bi)].m_e <= 16) ? 16 : ((rb_buckets_buf[size_t(bi)].m_e + 15) & ~15);
                    if (max_b >= 2 && bi < cap_n) {
                        while (b_cur < max_b && bi + b_cur < cap_n) {
                            const int bm = rb_buckets_buf[size_t(bi + b_cur)].m_e;
                            const int bpad = (bm <= 16) ? 16 : ((bm + 15) & ~15);
                            if (m_pad >= 128 && bpad * 2 < m_pad) break;
                            const int cand_pad = std::max(m_pad, bpad);
                            if ((b_cur + 1) * cand_pad > max_tot_rows) break;
                            m_pad = cand_pad;
                            ++b_cur;
                        }
                    }
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        const auto& b = c.blocks[block_id];
                        if (e8_rans4_moe_layers_all) {
                            c.rb_prefill.run_e8_rans4_batch_group(
                                c.d_x_rot_f16, c.d_routed_pairs, rb_buckets_buf.data(), d_meta_tp[tp],
                                bi, b_cur, m_pad, kSharedInterTp, b.e8_rans4_gpu, c.d_moe_part_f32, c.stream,
                                (tp == 0 && prefill_xray.active && block_id == 2) ? &prefill_xray.rb_sub : nullptr);
                            if (tp == 0) e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);
                        } else {
                            c.rb_prefill.run_hlut4_batch_group(
                                c.d_x_rot_f16, c.d_routed_pairs, rb_buckets_buf.data(), d_meta_tp[tp],
                                bi, b_cur, m_pad, kSharedInterTp,
                                b.d_hlut4_gate_tiles, b.d_hlut4_up_tiles, b.d_hlut4_down_tiles,
                                b.d_hlut4_levels8, b.d_signs_i, c.d_moe_part_f32, c.stream);
                        }
                    }
                    bi += b_cur;
                }
            }
            prefill_xray.mark(block_id, 6, ctx[0].stream);
            if (tail_pairs > 0) {
                const int kMaxDetPairs = e8_rans4_moe_layers_all ? 2048 : 2400;
                if (tail_pairs <= kMaxDetPairs) {
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        const auto& b = c.blocks[block_id];
                        DSV41_HIP_CHECK(hipMemcpyAsync(c.d_active_experts, ctx[0].h_active_exp,
                                                       size_t(tail_act) * sizeof(int32_t),
                                                       hipMemcpyHostToDevice, c.stream));
                        DSV41_HIP_CHECK(hipMemcpyAsync(c.d_csr_offsets, ctx[0].h_csr_offsets,
                                                       size_t(tail_act + 1) * sizeof(int32_t),
                                                       hipMemcpyHostToDevice, c.stream));
                        if (e8_rans4_moe_layers_all) {
                            launch_e8_rans4_moe_grouped(
                                b.e8_rans4_gpu, c.d_x_bf16, c.d_active_experts, c.d_csr_offsets,
                                c.d_routed_pairs + tail_base, nullptr,
                                tail_act, M, c.d_hlut4_inter_f16, c.d_moe_part_f32,
                                reinterpret_cast<float*>(c.d_q_bf16), c.d_hlut4_row_pair_idx, c.d_hlut4_row_pair_cnt, c.stream);
                            if (tp == 0) e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);
                        } else {
                            launch_hlut4_fdot2_grouped_f16(
                                c.d_x_rot_f16, c.d_active_experts, c.d_csr_offsets,
                                c.d_routed_pairs + tail_base, nullptr,
                                tail_act, b.tp3_hlut4_count, kSharedInterTp,
                                b.d_hlut4_gate_tiles, b.d_hlut4_up_tiles, b.d_hlut4_down_tiles,
                                b.d_hlut4_levels8, b.d_signs_i,
                                c.d_hlut4_inter_f16, c.d_moe_part_f32, c.stream,
                                (M <= 64 ? reinterpret_cast<float*>(c.d_q_bf16) : nullptr), c.d_hlut4_row_pair_idx, c.d_hlut4_row_pair_cnt, M);
                        }
                    }
                } else {
                    // Slice strictly <= kMaxDetPairs per sub-batch (splitting any hot single expert > kMaxDetPairs)
                    // and dispatch across tp=0,1,2 in lockstep so all 3 MI50s execute every sub-batch concurrently!
                    int ae0 = 0;
                    int p_in_exp = 0;
                    int sub_iter = 0;
                    while (ae0 < tail_act) {
                        const int ae0_launch = ae0;
                        const int exp_beg = ctx[0].h_csr_offsets[ae0];
                        const int exp_end = ctx[0].h_csr_offsets[ae0 + 1];
                        const int p0 = exp_beg + p_in_exp;
                        const int rem_first = exp_end - p0;
                        int sub_act = 0;
                        int sub_off_tmp[257];
                        if (rem_first > kMaxDetPairs) {
                            sub_act = 1;
                            sub_off_tmp[0] = 0;
                            sub_off_tmp[1] = kMaxDetPairs;
                            p_in_exp += kMaxDetPairs;
                        } else {
                            int ae1 = ae0 + 1;
                            while (ae1 < tail_act && (ctx[0].h_csr_offsets[ae1 + 1] - p0) <= kMaxDetPairs) {
                                ++ae1;
                            }
                            sub_act = ae1 - ae0;
                            sub_off_tmp[0] = 0;
                            for (int k = 1; k <= sub_act; ++k) {
                                sub_off_tmp[k] = ctx[0].h_csr_offsets[ae0 + k] - p0;
                            }
                            ae0 = ae1;
                            p_in_exp = 0;
                        }
                        for (int tp = 0; tp < 3; ++tp) {
                            DSV41_HIP_CHECK(hipSetDevice(tp));
                            auto& c = ctx[tp];
                            const auto& b = c.blocks[block_id];
                            if (sub_iter > 0) {
                                DSV41_HIP_CHECK(hipStreamSynchronize(c.stream));
                            }
                            std::memcpy(c.h_sub_csr_off, sub_off_tmp, size_t(sub_act + 1) * sizeof(int32_t));
                            DSV41_HIP_CHECK(hipMemcpyAsync(c.d_active_experts, ctx[0].h_active_exp + ae0_launch,
                                                           size_t(sub_act) * sizeof(int32_t),
                                                           hipMemcpyHostToDevice, c.stream));
                            DSV41_HIP_CHECK(hipMemcpyAsync(c.d_csr_offsets, c.h_sub_csr_off,
                                                           size_t(sub_act + 1) * sizeof(int32_t),
                                                           hipMemcpyHostToDevice, c.stream));
                            if (e8_rans4_moe_layers_all) {
                                launch_e8_rans4_moe_grouped(
                                    b.e8_rans4_gpu, c.d_x_bf16, c.d_active_experts, c.d_csr_offsets,
                                    c.d_routed_pairs + tail_base + p0, nullptr,
                                    sub_act, M, c.d_hlut4_inter_f16, c.d_moe_part_f32,
                                    reinterpret_cast<float*>(c.d_q_bf16), c.d_hlut4_row_pair_idx, c.d_hlut4_row_pair_cnt, c.stream);
                                if (tp == 0) e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);
                            } else {
                                launch_hlut4_fdot2_grouped_f16(
                                    c.d_x_rot_f16, c.d_active_experts, c.d_csr_offsets,
                                    c.d_routed_pairs + tail_base + p0, nullptr,
                                    sub_act, b.tp3_hlut4_count, kSharedInterTp,
                                    b.d_hlut4_gate_tiles, b.d_hlut4_up_tiles, b.d_hlut4_down_tiles,
                                    b.d_hlut4_levels8, b.d_signs_i,
                                    c.d_hlut4_inter_f16, c.d_moe_part_f32, c.stream,
                                    (M <= 64 ? reinterpret_cast<float*>(c.d_q_bf16) : nullptr), c.d_hlut4_row_pair_idx, c.d_hlut4_row_pair_cnt, M);
                            }
                        }
                        ++sub_iter;
                    }
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
                    }
                }
            }
            prefill_xray.mark(block_id, 7, ctx[0].stream);
        } else {
            prefill_xray.mark(block_id, 6, ctx[0].stream);
            prefill_xray.mark(block_id, 7, ctx[0].stream);
        }
        if (prefill_xray.active) {
            for (int g = 0; g < 5; ++g) prefill_xray.sum_cold_e[g] += int(cold_exps_gpu[size_t(g)].size());
            prefill_xray.sum_ddr4_p += ddr4_cpu_cnt;
        }

        // 2b. Split-SRAM Stage I: 1-DMA Contiguous Async Ping-Pong Cold-Expert Native E8-RANS4 SDMA on TP3
        //     executing LDS+VGPR v_dot2_f32_f16 concurrently across all 3 physical Gen4 x16 root complexes!
        if (prefill_xray.active) {
            for (int tp = 0; tp < 3; ++tp) prefill_xray.mark_tp_cold(tp, block_id, 0, ctx[tp].stream);
        }
        if (use_gpu_cold_sdma && e8_rans4_moe_layers_all && cold_e8_layer_ptr != nullptr && cold_e8_layer_ptr->loaded) {
            const uint16_t* d_x_tp[3] = {ctx[0].d_x_bf16, ctx[1].d_x_bf16, ctx[2].d_x_bf16};
            float* d_out_tp[3] = {ctx[0].d_moe_part_f32, ctx[1].d_moe_part_f32, ctx[2].d_moe_part_f32};
            run_tp3_e8_cold_sdma_lds_vgpr(
                block_id, M, /*x_is_gathered=*/false, d_x_tp, d_out_tp,
                *cold_e8_layer_ptr, cold_exps_gpu, cold_pairs_flat, tp3_cold_slot0_preissued,
                tp3_xa_precomputed);
        } else if (use_gpu_cold_sdma) {
            constexpr int kBatchE = Hlut4OffloadEngine::kColdSdmaBatchE;
            constexpr size_t kProjB = Hlut4OffloadEngine::kUnshardedProjBytes;
            constexpr size_t kExpB  = Hlut4OffloadEngine::kUnshardedExpertBytes;
            constexpr int kMaxSlicePairs = 2400;
            int max_ce = 0;
            for (int tp = 0; tp < 3; ++tp) max_ce = std::max(max_ce, int(cold_exps_gpu[size_t(tp)].size()));
            std::array<std::array<bool, 2>, 3> slot_in_flight{};

            // Wave-interleaved main-thread dispatch across tp=0..2: 100% 3-GPU async overlap with 0 rocBLAS MT races!
            for (int e0 = 0; e0 < max_ce; e0 += kBatchE) {
                const int slot = (e0 / kBatchE) & 1;
                for (int tp = 0; tp < 3; ++tp) {
                    const auto& my_exps = cold_exps_gpu[size_t(tp)];
                    const int n_ce = int(my_exps.size());
                    if (e0 >= n_ce) continue;
                    const int cnt = std::min(kBatchE, n_ce - e0);
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& b = c.blocks[block_id];
                    if (slot_in_flight[size_t(tp)][size_t(slot)]) {
                        DSV41_HIP_CHECK(hipEventSynchronize(c.ev_cold_comp[slot]));
                    }
                    uint8_t* dst_w1 = c.h_cold_stage[slot] + 0ULL;
                    uint8_t* dst_w3 = dst_w1 + size_t(cnt) * kProjB;
                    uint8_t* dst_w2 = dst_w3 + size_t(cnt) * kProjB;
                    for (int j = 0; j < cnt; ++j) {
                        const uint8_t* src_e = cold_arena_ptr + size_t(my_exps[size_t(e0 + j)].cold_slot) * kExpB;
                        std::memcpy(dst_w1 + size_t(j) * kProjB, src_e + 0ULL * kProjB, kProjB);
                        std::memcpy(dst_w3 + size_t(j) * kProjB, src_e + 1ULL * kProjB, kProjB);
                        std::memcpy(dst_w2 + size_t(j) * kProjB, src_e + 2ULL * kProjB, kProjB);
                    }
                    const size_t proj_cp = size_t(cnt) * kProjB;
                    DSV41_HIP_CHECK(hipMemcpyAsync(c.d_cold_w1[slot], dst_w1, proj_cp, hipMemcpyHostToDevice, c.cold_h2d_stream));
                    DSV41_HIP_CHECK(hipMemcpyAsync(c.d_cold_w3[slot], dst_w3, proj_cp, hipMemcpyHostToDevice, c.cold_h2d_stream));
                    DSV41_HIP_CHECK(hipMemcpyAsync(c.d_cold_w2[slot], dst_w2, proj_cp, hipMemcpyHostToDevice, c.cold_h2d_stream));
                    DSV41_HIP_CHECK(hipEventRecord(c.ev_cold_h2d[slot], c.cold_h2d_stream));
                    DSV41_HIP_CHECK(hipStreamWaitEvent(c.stream, c.ev_cold_h2d[slot], 0));

                    int tot_batch_pairs = 0;
                    for (int j0 = 0; j0 < cnt; ++j0) tot_batch_pairs += my_exps[size_t(e0 + j0)].pair_cnt;
                    if (rocblas_prefill_enabled && c.rb_prefill.active() && tot_batch_pairs > 0 && tot_batch_pairs <= 4096) {
                        RocblasPrefillEngine::ExpertBucketDesc cold_bks[kBatchE];
                        int n_bks = 0;
                        int n_pairs = 0;
                        for (int j0 = 0; j0 < cnt; ++j0) {
                            const auto& cj = my_exps[size_t(e0 + j0)];
                            if (cj.pair_cnt <= 0) continue;
                            cold_bks[n_bks++] = RocblasPrefillEngine::ExpertBucketDesc{j0, n_pairs, cj.pair_cnt};
                            for (int p = 0; p < cj.pair_cnt; ++p) {
                                const auto& pr = cold_pairs_flat[size_t(cj.pair_off + p)];
                                c.h_cold_pairs[slot][n_pairs++] = Mi50RoutedPair{pr.row, j0, pr.weight, 0};
                            }
                        }
                        DSV41_HIP_CHECK(hipMemcpyAsync(c.d_cold_pairs[slot], c.h_cold_pairs[slot],
                                                       size_t(n_pairs) * sizeof(Mi50RoutedPair),
                                                       hipMemcpyHostToDevice, c.stream));
                        c.rb_prefill.run_hlut4_expert_buckets_batched(
                            c.d_x_rot_f16, c.d_cold_pairs[slot],
                            cold_bks, n_bks, kDsv41Inter,
                            c.d_cold_w1[slot], c.d_cold_w3[slot], c.d_cold_w2[slot],
                            b.d_hlut4_levels8, b.d_signs_i_full, c.d_moe_part_f32, c.stream);
                    } else {
                        int j = 0;
                        int consumed = 0;
                        int sub_iter = 0;
                        while (j < cnt) {
                            if (sub_iter > 0) {
                                DSV41_HIP_CHECK(hipStreamSynchronize(c.stream));
                            }
                            int n_act = 0;
                            int n_pairs = 0;
                            c.h_cold_off[slot][0] = 0;
                            int rem_cap = kMaxSlicePairs;
                            while (j < cnt && rem_cap > 0) {
                                const auto& cj = my_exps[size_t(e0 + j)];
                                const int prev_sz = n_pairs;
                                for (int p = consumed; p < cj.pair_cnt && rem_cap > 0; ++p) {
                                    const auto& pr = cold_pairs_flat[size_t(cj.pair_off + p)];
                                    consumed = p + 1;
                                    c.h_cold_pairs[slot][n_pairs++] = Mi50RoutedPair{pr.row, j, pr.weight, 0};
                                    --rem_cap;
                                }
                                if (n_pairs > prev_sz) {
                                    c.h_cold_act[slot][n_act] = j;
                                    c.h_cold_off[slot][n_act + 1] = n_pairs;
                                    ++n_act;
                                }
                                if (consumed >= cj.pair_cnt) {
                                    consumed = 0;
                                    ++j;
                                } else {
                                    break;
                                }
                            }
                            if (n_pairs > 0) {
                                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_cold_act[slot], c.h_cold_act[slot], size_t(n_act) * sizeof(int32_t), hipMemcpyHostToDevice, c.stream));
                                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_cold_off[slot], c.h_cold_off[slot], size_t(n_act + 1) * sizeof(int32_t), hipMemcpyHostToDevice, c.stream));
                                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_cold_pairs[slot], c.h_cold_pairs[slot], size_t(n_pairs) * sizeof(Mi50RoutedPair), hipMemcpyHostToDevice, c.stream));
                                launch_hlut4_fdot2_grouped_f16(
                                    c.d_x_rot_f16, c.d_cold_act[slot], c.d_cold_off[slot], c.d_cold_pairs[slot], nullptr,
                                    n_act, cnt, kDsv41Inter,
                                    c.d_cold_w1[slot], c.d_cold_w3[slot], c.d_cold_w2[slot],
                                    b.d_hlut4_levels8, b.d_signs_i_full,
                                    c.d_hlut4_inter_f16, c.d_moe_part_f32, c.stream,
                                    (M <= 64 ? reinterpret_cast<float*>(c.d_q_bf16) : nullptr), c.d_hlut4_row_pair_idx, c.d_hlut4_row_pair_cnt, M);
                            }
                            ++sub_iter;
                        }
                    }
                    DSV41_HIP_CHECK(hipEventRecord(c.ev_cold_comp[slot], c.stream));
                    slot_in_flight[size_t(tp)][size_t(slot)] = true;
                }
            }
            for (int tp = 0; tp < 3; ++tp) {
                if (!slot_in_flight[size_t(tp)][0] && !slot_in_flight[size_t(tp)][1]) continue;
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                for (int s = 0; s < 2; ++s) {
                    if (slot_in_flight[size_t(tp)][size_t(s)]) {
                        DSV41_HIP_CHECK(hipEventSynchronize(c.ev_cold_comp[s]));
                    }
                }
            }
        }
        prefill_xray.mark(block_id, 8, ctx[0].stream);
        if (sync_timers) {
            sync_tp0_if_profiling();
            sub_moe_tp3_hlut3_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hlut0).count();
        }

        // Record logical expert hits & activations on CPU WHILE 5x MI50 + 3x P150A + DDR4 execute in parallel!
        if (rarebal_collector && rarebal_collector->active) {
            const size_t total_slots = size_t(M) * size_t(top_k);
            if (expert_perm_active && block_id < kNumLayers) {
                logical_topk_ids_buf.resize(total_slots);
                const auto& inv_row = host_expert_inv_perm[size_t(block_id)];
                for (size_t i = 0; i < total_slots; ++i) {
                    const int32_t pe = ids[i];
                    logical_topk_ids_buf[i] = (pe >= 0 && pe < kBackboneExperts)
                        ? static_cast<int32_t>(inv_row[size_t(pe)])
                        : pe;
                }
                rarebal_collector->record_routed_batch(
                    block_id, M, top_k, logical_topk_ids_buf.data(), rarebal_collector->h_x_pinned);
            } else {
                rarebal_collector->record_routed_batch(
                    block_id, M, top_k, ids, rarebal_collector->h_x_pinned);
            }
        }

        if (p150_split_active && p150_slice0_posted && !p150_slice0_collected && shm) {
            const auto tw0 = std::chrono::steady_clock::now();
            dsv41_wait_p150_resp_or_throw(shm, posted_p150_seq, 15000ULL, "moe_slice0");
            const double s0_w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
            p150_wait_this_ms += s0_w;
            accum_p150_wait_ms += s0_w;
            if (shm->status != 0) {
                throw std::runtime_error("p150_dsv41_worker slice0 returned error status " + std::to_string(shm->status));
            }
            accum_p150_dev_ms += double(shm->last_device_ns) * 1e-6;
            std::memcpy(ctx[0].h_x_moe_bf16, shm->y_out_bf16, size_t(p150_slice0_rows) * kDim * sizeof(uint16_t));
            p150_slice0_collected = true;

            p150_slice1_posted = fill_p150_slice_meta(p150_slice0_rows, p150_slice1_rows);
            if (p150_slice1_posted) {
                std::memcpy(shm->x_in_bf16, ctx[0].h_x_moe_bf16 + size_t(p150_slice0_rows) * kDim,
                            size_t(p150_slice1_rows) * kDim * sizeof(uint16_t));
                shm->op = DSV41_P150_OP_MOE_FORWARD;
                shm->layer = static_cast<uint32_t>(block_id);
                shm->rows = static_cast<uint32_t>(p150_slice1_rows);
                shm->input_is_wht_rotated = e8_rans4_moe_layers_all ? 0u : 1u;
                posted_p150_seq = ++p150_seq_counter;
                shm->req_seq.store(posted_p150_seq, std::memory_order_release);
            }
        }

        const size_t moe_elems = size_t(M) * kDim;
        const bool fuse_large_m_offloads =
            (M > kF32RingMaxM) &&
            (posted_dev3_prefill_seq == 0u || dev3_out_bf16) &&
            (posted_dev4_prefill_seq == 0u || dev4_out_bf16) &&
            (!any_p150 || (!p150_split_active && shm != nullptr && d_p150_shm_y_out_bf16[0] != nullptr));

        if (fuse_large_m_offloads) {
            if (prefill_xray.active) {
                for (int tp = 0; tp < 3; ++tp) prefill_xray.mark_tp_cold(tp, block_id, 1, ctx[tp].stream);
            }
            // Pass 8 Exact 42 MB / 42 MB 2-Root-Balanced Sharded Offload Fusion:
            //   - Root 1 (tp0): h_d3_bf16 (21 MB) + d_p150_shm_y_out_bf16[0] (21 MB, native dev0 pin!) = 42 MB
            //   - Root 2 (tp2): h_d4_bf16 (21 MB) = 21 MB (launched immediately after wait(d4)!)
            //   - Root 2 (tp1): h_ddr4_prefill_y_bf16 (21 MB, 4x fewer PCIe txns!) = 21 MB (launched after wait(ddr4)!)
            const uint16_t* h_d3_bf16 = nullptr;
            const uint16_t* h_d4_bf16 = nullptr;
            const uint16_t* d_p150_bf16 = nullptr;
            const uint16_t* h_ddr4_bf16 = nullptr;
            const float*    h_ddr4_f32 = nullptr;

            if (posted_dev3_prefill_seq != 0u) {
                const auto td3w0 = std::chrono::steady_clock::now();
                h_d3_bf16 = dev3_engine.wait_prefill_output_bf16(posted_dev3_prefill_seq);
                const double d3w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td3w0).count();
                if (sync_timers) sub_moe_dev3_wait_ms += d3w;
                if (prefill_xray.active) prefill_xray.host_d3w_ms += d3w;
            }
            if (posted_dev4_prefill_seq != 0u) {
                const auto td4w0 = std::chrono::steady_clock::now();
                h_d4_bf16 = dev4_engine.wait_prefill_output_bf16(posted_dev4_prefill_seq);
                const double d4w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td4w0).count();
                if (sync_timers) sub_moe_dev4_wait_ms += d4w;
                if (prefill_xray.active) prefill_xray.host_d4w_ms += d4w;
            }
            // Root 2 (tp2): launch h_d4_bf16 (21 MB) IMMEDIATELY!
            DSV41_HIP_CHECK(hipSetDevice(2));
            prefill_xray.mark_tp_off(2, block_id, 0, ctx[2].stream);
            if (h_d4_bf16 != nullptr) {
                launch_w11_add_offloads_to_bf16(
                    ctx[2].d_moe_part_f32, nullptr, h_d4_bf16, nullptr, nullptr,
                    ctx[2].d_part_bf16, moe_elems, ctx[2].stream);
                DSV41_HIP_CHECK(hipEventRecord(ctx[2].ev_offload_consumed, ctx[2].stream));
                ctx[2].offload_consumed_pending = true;
            } else {
                launch_f32_to_bf16(ctx[2].d_moe_part_f32, ctx[2].d_part_bf16, moe_elems, ctx[2].stream);
            }
            prefill_xray.mark_tp_off(2, block_id, 1, ctx[2].stream);

            if (posted_ddr4_prefill) {
                const auto tdrw0 = std::chrono::steady_clock::now();
                (void)ddr4_engine.wait_done();
                const double ddrw = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tdrw0).count();
                if (sync_timers) sub_moe_ddr4_wait_ms += ddrw;
                if (prefill_xray.active) prefill_xray.host_ddrw_ms += ddrw;
                if (e8_rans4_moe_layers_all && h_ddr4_prefill_y_bf16 != nullptr) {
                    h_ddr4_bf16 = h_ddr4_prefill_y_bf16;
                } else {
                    h_ddr4_f32 = h_ddr4_prefill_y_f32;
                }
            }
            // Root 2 (tp1): launch h_ddr4_bf16 (21 MB) IMMEDIATELY!
            DSV41_HIP_CHECK(hipSetDevice(1));
            prefill_xray.mark_tp_off(1, block_id, 0, ctx[1].stream);
            if (h_ddr4_bf16 != nullptr || h_ddr4_f32 != nullptr) {
                launch_w11_add_offloads_to_bf16(
                    ctx[1].d_moe_part_f32, h_ddr4_bf16, nullptr, nullptr, h_ddr4_f32,
                    ctx[1].d_part_bf16, moe_elems, ctx[1].stream);
                DSV41_HIP_CHECK(hipEventRecord(ctx[1].ev_offload_consumed, ctx[1].stream));
                ctx[1].offload_consumed_pending = true;
            } else {
                launch_f32_to_bf16(ctx[1].d_moe_part_f32, ctx[1].d_part_bf16, moe_elems, ctx[1].stream);
            }
            prefill_xray.mark_tp_off(1, block_id, 1, ctx[1].stream);

            if (any_p150 && shm) {
                const auto tw0 = std::chrono::steady_clock::now();
                dsv41_wait_p150_resp_or_throw(shm, posted_p150_seq, 15000ULL, "moe_prefill_fused");
                p150_wait_this_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                accum_p150_wait_ms += p150_wait_this_ms;
                if (prefill_xray.active) prefill_xray.host_p150w_ms += p150_wait_this_ms;
                if (shm->status != 0) {
                    throw std::runtime_error("p150_dsv41_worker returned error status " + std::to_string(shm->status));
                }
                accum_p150_dev_ms += double(shm->last_device_ns) * 1e-6;
                d_p150_bf16 = d_p150_shm_y_out_bf16[0];
            }
            DSV41_HIP_CHECK(hipSetDevice(0));
            if (diag_m512_log != nullptr && !diag_m512_log->empty()) {
                auto& dr = diag_m512_log->back();
                dr.h_d3      = fnv1a_bytes(h_d3_bf16, h_d3_bf16 ? moe_elems * 2u : 0u);
                dr.h_d4      = fnv1a_bytes(h_d4_bf16, h_d4_bf16 ? moe_elems * 2u : 0u);
                dr.h_p150    = fnv1a_bytes((any_p150 && shm) ? shm->y_out_bf16 : nullptr, (any_p150 && shm) ? moe_elems * 2u : 0u);
                dr.h_ddr4    = fnv1a_bytes(h_ddr4_prefill_y_f32, posted_ddr4_prefill ? moe_elems * 4u : 0u);
                dr.h_tp0_moe = hash_gpu_buf(0, ctx[0].d_moe_part_f32, moe_elems * 4u);
                DSV41_HIP_CHECK(hipSetDevice(0));
            }
            // Root 1 (tp0): launch h_d3_bf16 (21 MB) + d_p150_shm_y_out_bf16[0] (21 MB) = 42 MB!
            prefill_xray.mark_tp_off(0, block_id, 0, ctx[0].stream);
            if (h_d3_bf16 != nullptr || d_p150_bf16 != nullptr) {
                launch_w11_add_offloads_to_bf16(
                    ctx[0].d_moe_part_f32, h_d3_bf16, nullptr, d_p150_bf16, nullptr,
                    ctx[0].d_part_bf16, moe_elems, ctx[0].stream);
                DSV41_HIP_CHECK(hipEventRecord(ctx[0].ev_offload_consumed, ctx[0].stream));
                ctx[0].offload_consumed_pending = true;
            } else {
                launch_f32_to_bf16(ctx[0].d_moe_part_f32, ctx[0].d_part_bf16, moe_elems, ctx[0].stream);
            }
            prefill_xray.mark_tp_off(0, block_id, 1, ctx[0].stream);
            prefill_xray.mark(block_id, 9, ctx[0].stream);
            if (sync_timers) {
                sync_tp0_if_profiling();
                sub_moe_hlut_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hlut0).count();
            }
            const auto t_mar0 = std::chrono::steady_clock::now();
            all_reduce_tp3_bf16_hc_post(ctx[0].d_part_bf16, ctx[1].d_part_bf16, ctx[2].d_part_bf16,
                                        in_h_slot, out_h_slot, M);
            prefill_xray.mark(block_id, 10, ctx[0].stream);
            if (sync_timers) {
                sub_moe_ar_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mar0).count();
            }
            sync_tp0_if_profiling();
            const double moe_tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_moe0).count();
            accum_mi50_moe_ms += std::max(0.0, moe_tot_ms - p150_wait_this_ms);
            return;
        }

        if (posted_dev3_prefill_seq != 0u) {
            const auto td3w0 = std::chrono::steady_clock::now();
            if (dev3_out_bf16) {
                const uint16_t* h_dev3_y_bf16 = dev3_engine.wait_prefill_output_bf16(posted_dev3_prefill_seq);
                if (sync_timers) {
                    sub_moe_dev3_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td3w0).count();
                }
                DSV41_HIP_CHECK(hipSetDevice(0));
                launch_w94_add_bf16_to_f32_inplace(ctx[0].d_moe_part_f32, h_dev3_y_bf16, moe_elems, ctx[0].stream);
            } else {
                const float* h_dev3_y = dev3_engine.wait_prefill_output(posted_dev3_prefill_seq);
                if (sync_timers) {
                    sub_moe_dev3_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td3w0).count();
                }
                DSV41_HIP_CHECK(hipSetDevice(0));
                launch_add_f32_inplace(ctx[0].d_moe_part_f32, h_dev3_y, moe_elems, ctx[0].stream);
            }
        }
        if (posted_dev4_prefill_seq != 0u) {
            const auto td4w0 = std::chrono::steady_clock::now();
            if (dev4_out_bf16) {
                const uint16_t* h_dev4_y_bf16 = dev4_engine.wait_prefill_output_bf16(posted_dev4_prefill_seq);
                if (sync_timers) {
                    sub_moe_dev4_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td4w0).count();
                }
                DSV41_HIP_CHECK(hipSetDevice(0));
                launch_w94_add_bf16_to_f32_inplace(ctx[0].d_moe_part_f32, h_dev4_y_bf16, moe_elems, ctx[0].stream);
            } else {
                const float* h_dev4_y = dev4_engine.wait_prefill_output(posted_dev4_prefill_seq);
                if (sync_timers) {
                    sub_moe_dev4_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td4w0).count();
                }
                DSV41_HIP_CHECK(hipSetDevice(0));
                launch_add_f32_inplace(ctx[0].d_moe_part_f32, h_dev4_y, moe_elems, ctx[0].stream);
            }
        }
        if (posted_ddr4_prefill) {
            (void)ddr4_engine.wait_done();
            DSV41_HIP_CHECK(hipSetDevice(0));
            launch_add_f32_inplace(ctx[0].d_moe_part_f32, h_ddr4_prefill_y_f32, moe_elems, ctx[0].stream);
        }
        if (posted_dev3_prefill_seq != 0u || posted_dev4_prefill_seq != 0u || posted_ddr4_prefill) {
            DSV41_HIP_CHECK(hipSetDevice(0));
            DSV41_HIP_CHECK(hipEventRecord(ctx[0].ev_offload_consumed, ctx[0].stream));
            ctx[0].offload_consumed_pending = true;
        }

        if (M <= kF32RingMaxM) {
            if (sync_timers) {
                sync_tp0_if_profiling();
                sub_moe_hlut_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hlut0).count();
            }
            if (any_p150 && shm && d_p150_shm_y_out_bf16[0] != nullptr) {
                const uint64_t ar_seq = ++host_ar_seq;
                HostRingAllReduceSlot* ar_slot = &h_ar_ring[(ar_seq - 1ULL) & (kHostArRingSlots - 1ULL)];
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    launch_host_ring_upload_f32(ctx[tp].d_moe_part_f32, ar_slot, tp, ar_seq, M, ctx[tp].stream);
                }

                const auto tw0 = std::chrono::steady_clock::now();
                dsv41_wait_p150_resp_or_throw(shm, posted_p150_seq, 2000ULL, "moe_small_m_ring");
                p150_wait_this_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                accum_p150_wait_ms += p150_wait_this_ms;
                if (shm->status != 0) {
                    throw std::runtime_error("p150_dsv41_worker returned error status " + std::to_string(shm->status));
                }
                accum_p150_dev_ms += double(shm->last_device_ns) * 1e-6;

                const auto t_mar0 = std::chrono::steady_clock::now();
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    if (next_norms[tp] != nullptr && M <= kMhcFusedMaxM) {
                        launch_host_ring_finish_f32_mhc_fused(
                            c.d_moe_part_f32, d_p150_shm_y_out_bf16[tp],
                            c.d_h_bf16[in_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32, c.d_h_bf16[out_h_slot],
                            c.d_pre_mix_f32[out_h_slot], next_norms[tp], c.d_x_bf16,
                            (next_emit_tp0_raw_sub && tp == 0) ? c.d_sub_bf16 : nullptr,
                            next_emit_fp8 ? c.d_fp8_act : nullptr,
                            next_emit_fp8 ? c.d_fp8_scale : nullptr,
                            nullptr, nullptr, nullptr,
                            kNormEps, ar_slot, tp, ar_seq, M, c.stream);
                    } else {
                        launch_host_ring_finish_f32_hc_post(
                            c.d_moe_part_f32, d_p150_shm_y_out_bf16[tp],
                            c.d_h_bf16[in_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32, c.d_h_bf16[out_h_slot],
                            ar_slot, tp, ar_seq, M, c.stream);
                    }
                    if (tp == 0) {
                        DSV41_HIP_CHECK(hipEventRecord(c.ev_offload_consumed, c.stream));
                        c.offload_consumed_pending = true;
                    }
                }
                sync_tp0_if_profiling();
                const double ar_dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mar0).count();
                accum_allreduce_ms += ar_dt;
                if (sync_timers) {
                    sub_moe_ar_ms += ar_dt;
                }
            } else {
                const uint16_t* p150_ptrs[3] = {nullptr, nullptr, nullptr};
                if (any_p150 && shm) {
                    const auto tw0 = std::chrono::steady_clock::now();
                    dsv41_wait_p150_resp_or_throw(shm, posted_p150_seq, 2000ULL, "moe_small_m_copy");
                    p150_wait_this_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                    accum_p150_wait_ms += p150_wait_this_ms;
                    if (shm->status != 0) {
                        throw std::runtime_error("p150_dsv41_worker returned error status " + std::to_string(shm->status));
                    }
                    accum_p150_dev_ms += double(shm->last_device_ns) * 1e-6;
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        DSV41_HIP_CHECK(hipMemcpyAsync(c.d_p150_out_bf16, shm->y_out_bf16,
                                                       moe_elems * sizeof(uint16_t),
                                                       hipMemcpyHostToDevice, c.stream));
                        p150_ptrs[tp] = c.d_p150_out_bf16;
                    }
                }
                const auto t_mar0 = std::chrono::steady_clock::now();
                if (next_norm_tp0 != nullptr && M <= kMhcFusedMaxM) {
                    all_reduce_tp3_f32_mhc_fused(
                        ctx[0].d_moe_part_f32, ctx[1].d_moe_part_f32, ctx[2].d_moe_part_f32,
                        p150_ptrs[0], p150_ptrs[1], p150_ptrs[2],
                        in_h_slot, out_h_slot, M,
                        next_norm_tp0, next_norm_tp1, next_norm_tp2,
                        next_emit_fp8, /*signs_block_id=*/-1, next_emit_tp0_raw_sub, /*emit_tp0_rot_bf16=*/false);
                } else {
                    all_reduce_tp3_f32_hc_post(ctx[0].d_moe_part_f32, ctx[1].d_moe_part_f32, ctx[2].d_moe_part_f32,
                                               p150_ptrs[0], p150_ptrs[1], p150_ptrs[2],
                                               in_h_slot, out_h_slot, M);
                }
                if (sync_timers) {
                    sub_moe_ar_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mar0).count();
                }
            }
        } else {
            prefill_xray.mark(block_id, 9, ctx[0].stream);
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                launch_f32_to_bf16(ctx[tp].d_moe_part_f32, ctx[tp].d_part_bf16, moe_elems, ctx[tp].stream);
            }
            if (sync_timers) {
                sync_tp0_if_profiling();
                sub_moe_hlut_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hlut0).count();
            }
            const auto t_mar0 = std::chrono::steady_clock::now();
            all_reduce_tp3_bf16(ctx[0].d_part_bf16, ctx[1].d_part_bf16, ctx[2].d_part_bf16,
                                ctx[0].d_sub_bf16,  ctx[1].d_sub_bf16,  ctx[2].d_sub_bf16,
                                moe_elems);
            prefill_xray.mark(block_id, 10, ctx[0].stream);
            if (sync_timers) {
                sub_moe_ar_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mar0).count();
            }
            if (any_p150 && shm) {
                if (!p150_split_active) {
                    const auto tw0 = std::chrono::steady_clock::now();
                    dsv41_wait_p150_resp_or_throw(shm, posted_p150_seq, 15000ULL, "moe_large_m");
                    p150_wait_this_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                    accum_p150_wait_ms += p150_wait_this_ms;
                    if (shm->status != 0) {
                        throw std::runtime_error("p150_dsv41_worker returned error status " + std::to_string(shm->status));
                    }
                    accum_p150_dev_ms += double(shm->last_device_ns) * 1e-6;
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        DSV41_HIP_CHECK(hipMemcpyAsync(c.d_p150_out_bf16, shm->y_out_bf16,
                                                       moe_elems * sizeof(uint16_t),
                                                       hipMemcpyHostToDevice, c.stream));
                        launch_add_bf16_2way_inplace(c.d_sub_bf16, c.d_p150_out_bf16, moe_elems, c.stream);
                    }
                } else {
                    if (p150_slice1_posted) {
                        const auto tw0 = std::chrono::steady_clock::now();
                        dsv41_wait_p150_resp_or_throw(shm, posted_p150_seq, 15000ULL, "moe_slice1");
                        const double s1_w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                        p150_wait_this_ms += s1_w;
                        accum_p150_wait_ms += s1_w;
                        if (shm->status != 0) {
                            throw std::runtime_error("p150_dsv41_worker slice1 returned error status " + std::to_string(shm->status));
                        }
                        accum_p150_dev_ms += double(shm->last_device_ns) * 1e-6;
                    }
                    const size_t s0_elems = size_t(p150_slice0_rows) * kDim;
                    const size_t s1_elems = size_t(p150_slice1_rows) * kDim;
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        if (p150_slice0_posted) {
                            DSV41_HIP_CHECK(hipMemcpyAsync(c.d_p150_out_bf16, ctx[0].h_x_moe_bf16,
                                                           s0_elems * sizeof(uint16_t),
                                                           hipMemcpyHostToDevice, c.stream));
                        } else {
                            DSV41_HIP_CHECK(hipMemsetAsync(c.d_p150_out_bf16, 0, s0_elems * sizeof(uint16_t), c.stream));
                        }
                        if (p150_slice1_posted) {
                            DSV41_HIP_CHECK(hipMemcpyAsync(c.d_p150_out_bf16 + s0_elems, shm->y_out_bf16,
                                                           s1_elems * sizeof(uint16_t),
                                                           hipMemcpyHostToDevice, c.stream));
                        } else if (s1_elems > 0) {
                            DSV41_HIP_CHECK(hipMemsetAsync(c.d_p150_out_bf16 + s0_elems, 0, s1_elems * sizeof(uint16_t), c.stream));
                        }
                        launch_add_bf16_2way_inplace(c.d_sub_bf16, c.d_p150_out_bf16, moe_elems, c.stream);
                    }
                }
            }
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                launch_hc_post(c.d_sub_bf16, c.d_h_bf16[in_h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                               c.d_h_bf16[out_h_slot], M, c.stream);
            }
        }
        sync_tp0_if_profiling();
        accum_mi50_moe_ms += std::max(0.0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_moe0).count() - p150_wait_this_ms);
    }

    // Kick off non-image EPYC AVX2 Engram gather + PCIe H2D for BOTH L1 and L14 row 0 right at token acceptance!
    void enqueue_anchor_engram_prefetch(int32_t anchor_tok, int pos) {
        if (anchor_tok < 0 || anchor_tok == Dsv41SpecialTokens::kEos || pos < 0 || pos >= max_seq_len) {
            engram_anchor_pos = -1;
            return;
        }
        if (!engram_cpu.has_table_shard(0) && !engram_cpu.has_table_shard(1)) {
            engram_anchor_pos = -1;
            return;
        }
        int64_t h48[48]{};
        engram_cpu.compute_anchor_row0_hashes(anchor_tok, pos, false, h48);
        const int anchor_bidx = eg_host_ping;
        eg_host_ping ^= 1;
        {
            std::lock_guard<std::mutex> lk(eg_mtx);
            for (int s = 0; s < 2; ++s) {
                if (!engram_cpu.has_table_shard(s)) continue;
                EngramJob job;
                job.seq = ++eg_next_seq[s];
                job.slot = s;
                job.engram_idx = s;
                job.s_start = 0;
                job.M = 1;
                job.buf_idx = anchor_bidx;
                job.anchor_only = true;
                std::memcpy(job.anchor_hashes.data(), h48 + size_t(s) * 24ULL, 24ULL * sizeof(int64_t));
                eg_anchor_seq[s] = job.seq;
                eg_queue.push_back(job);
            }
        }
        engram_anchor_pos = pos;
        engram_anchor_tok = anchor_tok;
        eg_cv.notify_one();
    }

    // Enqueue async CPU gather + PCIe H2D prefetch for Engram slot (0=L1, 1=L14) over rows [s_start .. M-1]
    void enqueue_engram_prefetch(
        int slot, int engram_idx, int M, const uint8_t* image_mask = nullptr,
        int s_start = 0, int buf_idx = 0, int hash_ring_idx = 0)
    {
        if (!engram_cpu.has_table_shard(engram_idx) || M <= s_start) return;
        EngramJob job;
        job.slot = slot;
        job.engram_idx = engram_idx;
        job.s_start = s_start;
        job.M = M;
        job.buf_idx = buf_idx & 1;
        job.hash_ring_idx = hash_ring_idx;
        if (image_mask != nullptr) {
            job.has_image_mask = true;
            const int n_copy = std::min(M, kMaxChunkM);
            std::memcpy(job.image_mask.data(), image_mask, static_cast<size_t>(n_copy));
        }
        {
            std::lock_guard<std::mutex> lk(eg_mtx);
            job.seq = ++eg_next_seq[slot];
            eg_wait_seq[slot] = job.seq;
            eg_queue.push_back(job);
        }
        eg_cv.notify_one();
    }

    // Consume prefetched Engram slot + run FP8 wkv + TP3 all-reduce + gated residual add
    void forward_engram_layer(int slot, int engram_idx, int h_slot, int M, bool use_image_mask = false) {
        if (!engram_cpu.has_table_shard(engram_idx) || M <= 0) return;
        const auto te0 = std::chrono::steady_clock::now();
        {
            std::unique_lock<std::mutex> lk(eg_mtx);
            const uint64_t target_seq = eg_wait_seq[slot];
            eg_done_cv.wait(lk, [&]() { return eg_done_seq[slot] >= target_seq; });
        }
        accum_engram_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();

        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            DSV41_HIP_CHECK(hipStreamWaitEvent(c.stream, c.ev_engram_ready[slot], 0));
        }

        const auto t_eg_gpu0 = std::chrono::steady_clock::now();
        if (M >= 64) {
            // Wave 11 Stage C: BF16 Engram W_kv via rocBLAS HHHS (20.5 TFLOPS) + 2x smaller BF16 TP3 AllReduce!
            // Uses d_part_f32 reinterpreted as BF16 (80 MiB = 41.9M BF16 elems >= 1024 * 25600 = 26.2M BF16 elems).
            constexpr int kEgBf16SubM = 1024;
            for (int m0 = 0; m0 < M; m0 += kEgBf16SubM) {
                const int sub_m = std::min(kEgBf16SubM, M - m0);
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& eg = c.engram[engram_idx];
                    uint16_t* d_eg_bf16 = reinterpret_cast<uint16_t*>(c.d_part_f32);
                    launch_act_quant_ue8m0_32(c.d_engram_in_bf16[slot] + size_t(m0) * 2048u,
                                              c.d_fp8_act, c.d_fp8_scale, nullptr,
                                              sub_m, 2048, false, c.stream);
                    if (m0 + kEgBf16SubM >= M) {
                        DSV41_HIP_CHECK(hipEventRecord(c.ev_engram_consumed[slot], c.stream));
                    }
                    if (!(rocblas_prefill_enabled && c.rb_prefill.run_fp8_gemm(
                            c.d_fp8_act, c.d_fp8_scale, eg.d_wkv_w, eg.d_wkv_s,
                            d_eg_bf16, nullptr, sub_m, 25600, 2048, false, false, c.stream))) {
                        launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, eg.d_wkv_w, eg.d_wkv_s,
                                        d_eg_bf16, nullptr, sub_m, 25600, 2048, false, false, c.stream);
                    }
                }
                all_reduce_tp3_bf16(reinterpret_cast<uint16_t*>(ctx[0].d_part_f32),
                                    reinterpret_cast<uint16_t*>(ctx[1].d_part_f32),
                                    reinterpret_cast<uint16_t*>(ctx[2].d_part_f32),
                                    reinterpret_cast<uint16_t*>(ctx[0].d_part_f32),
                                    reinterpret_cast<uint16_t*>(ctx[1].d_part_f32),
                                    reinterpret_cast<uint16_t*>(ctx[2].d_part_f32),
                                    size_t(sub_m) * 25600u);
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& eg = c.engram[engram_idx];
                    launch_engram_gate_add_bf16(c.d_h_bf16[h_slot] + size_t(m0) * kHcMult * kDim,
                                                reinterpret_cast<const uint16_t*>(c.d_part_f32),
                                                eg.d_q_w, eg.d_k_w,
                                                use_image_mask ? (c.d_image_mask + m0) : nullptr,
                                                sub_m, kNormEps, c.stream);
                }
            }
            if (sync_timers) {
                sync_tp0_if_profiling();
                sub_mhc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_eg_gpu0).count();
            }
            return;
        }
        for (int m0 = 0; m0 < M; m0 += 512) {
            const int sub_m = std::min(512, M - m0);
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& eg = c.engram[engram_idx];
                launch_act_quant_ue8m0_32(c.d_engram_in_bf16[slot] + size_t(m0) * 2048u,
                                          c.d_fp8_act, c.d_fp8_scale, nullptr,
                                          sub_m, 2048, false, c.stream);
                if (m0 + 512 >= M) {
                    DSV41_HIP_CHECK(hipEventRecord(c.ev_engram_consumed[slot], c.stream));
                }
                launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, eg.d_wkv_w, eg.d_wkv_s, nullptr, c.d_part_f32,
                                sub_m, 25600, 2048, true, false, c.stream);
            }

            all_reduce_tp3_f32(ctx[0].d_part_f32, ctx[1].d_part_f32, ctx[2].d_part_f32,
                               ctx[0].d_sum_f32,  ctx[1].d_sum_f32,  ctx[2].d_sum_f32,
                               size_t(sub_m) * 25600u);

            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& eg = c.engram[engram_idx];
                launch_engram_gate_add(c.d_h_bf16[h_slot] + size_t(m0) * kHcMult * kDim,
                                       c.d_sum_f32, eg.d_q_w, eg.d_k_w,
                                       use_image_mask ? (c.d_image_mask + m0) : nullptr,
                                       sub_m, kNormEps, c.stream);
            }
        }
    }

    // Forward backbone chunk [start_pos .. start_pos + M - 1]:
    //   - encoder_only == true: strict CED 20-layer early-exit (layers 0..19 + layer 20 Compressor/Indexer.k only!)
    //   - skip_global_kv_write == true: 128-token SWA Bounded Replay (rebuilds d_win_kv without touching Global KV!)
    void forward_backbone_chunk(
        const int32_t* token_ids,
        int start_pos,
        int M,
        bool encoder_only,
        int compute_logits_rows,
        bool commit_window_immediately,
        bool capture_dspark_hidden,
        int chunk_swa_floor = 0,
        bool skip_global_kv_write = false,
        TreeAncMask256 tree_anc_mask = {},
        uint64_t tree_depth_nibbles = 0ULL,
        uint64_t tree_parent_nibbles = 0ULL,
        const int32_t* tree_parents = nullptr,
        const uint32_t* tree_depths = nullptr,
        const uint8_t* chunk_image_mask = nullptr,
        const std::vector<Dsv41PreparedImage>* prepared_images = nullptr,
        const int32_t* next_chunk_toks = nullptr,
        int next_chunk_pos = 0,
        int next_chunk_m = 0,
        const uint8_t* next_chunk_img_mask = nullptr,
        const batch::BatchDecodeSlotDesc* slot_desc = nullptr)
    {
        if (!skip_global_kv_write && M > 0) {
            int b_first = start_pos / kRadixBlockTokens;
            int b_last  = (start_pos + M - 1) / kRadixBlockTokens;
            if (slot_desc != nullptr) {
                // CA-21A.1: invalidate the GLOBAL radix blocks actually written at
                // (arena_base_tok + pos) / 128, not the local start_pos range.
                b_first = 0x7FFFFFFF;
                b_last = -1;
                for (int m = 0; m < M; ++m) {
                    const int gb = (slot_desc[m].arena_base_tok + slot_desc[m].pos) / kRadixBlockTokens;
                    if (gb < b_first) b_first = gb;
                    if (gb > b_last) b_last = gb;
                }
            }
            for (int b = b_first; b <= b_last && size_t(b) < gpu_slot_radix_keys.size(); ++b) {
                gpu_slot_radix_keys[size_t(b)] = RadixKey128{};
            }
        }

        bool any_img_in_chunk = false;
        if (chunk_image_mask != nullptr) {
            for (int i = 0; i < M; ++i) {
                if (chunk_image_mask[i] != 0u) {
                    any_img_in_chunk = true;
                    break;
                }
            }
        }
        const uint8_t* active_img_mask = any_img_in_chunk ? chunk_image_mask : nullptr;

        // 1. Compute CPU Engram 4-gram hashes & kick off async DDR4 gather + PCIe H2D for BOTH L1 and L14
        //    (or consume zero-VRAM double-buffered prefetch already launched right after L14 of chunk c-1!).
        const bool already_prefetched_from_prev_chunk =
            (!tree_anc_mask.active() && eg_next_chunk_prefetched &&
             eg_prefetched_pos == start_pos && eg_prefetched_m == M);
        eg_next_chunk_prefetched = false;

        if (!already_prefetched_from_prev_chunk) {
            const bool anchor_prefetched =
                (!any_img_in_chunk && M >= 1 && M <= 16 &&
                 start_pos == engram_anchor_pos && token_ids[0] == engram_anchor_tok);
            engram_anchor_pos = -1;

            if (slot_desc != nullptr && batch_engram_use_packer &&
                batch_row_hashes.size() >= size_t(M) * 48u) {
                // CA-21A.1: per-row exact 48-hash table (24 L1 + 24 L14) built by the caller for the
                // batched M=B_active sweep; row m's 4-gram never bleeds into row m+1.
                engram_hashes_buf.resize(size_t(M) * 48u);
                std::memcpy(engram_hashes_buf.data(), batch_row_hashes.data(),
                            size_t(M) * 48u * sizeof(int64_t));
            } else if (active_batch_slot >= 0 && batch_current_history != nullptr && M == 1 &&
                batch_engram_use_packer &&
                !engram_cpu.has_table_shard(0) && !engram_cpu.has_table_shard(1)) {
                // Stage I-M1 (CA-21A): B_active > 1 per-slot 4-gram isolation through
                // EngramBatch4GramPacker::extract_from_history + compute_hashes_batched.
                // When Engram tables are resident the exact model-hash branch below runs with the
                // per-slot seq_cache tail restored by the scheduler (identical arithmetic to B=1).
                std::vector<int64_t> fallback_hashes;
                const int64_t* row_hashes = batch_current_packer_hashes;
                if (row_hashes == nullptr) {
                    const batch::EngramSlot4Gram gram = batch::EngramBatch4GramPacker::extract_from_history(
                        *batch_current_history, token_ids[0], start_pos,
                        (active_img_mask != nullptr) ? active_img_mask[0] : uint8_t(0));
                    fallback_hashes.assign(size_t(batch::kEngramHeads), 0);
                    batch::EngramBatch4GramPacker::compute_hashes_batched(&gram, 1, fallback_hashes.data());
                    row_hashes = fallback_hashes.data();
                }
                engram_hashes_buf.resize(size_t(M) * 48u);
                for (int l = 0; l < 2; ++l) {
                    for (int h = 0; h < batch::kEngramHeads; ++h) {
                        engram_hashes_buf[size_t(l) * 24u + size_t(h)] = row_hashes[size_t(h)];
                    }
                }
            } else if (tree_anc_mask.active() && tree_parents != nullptr && tree_depths != nullptr) {
                engram_cpu.compute_hashes_tree(token_ids, tree_parents, tree_depths, M, start_pos, engram_hashes_buf);
            } else {
                engram_cpu.compute_hashes(token_ids, M, start_pos, active_img_mask, engram_hashes_buf);
            }
            const int cur_bidx = eg_host_ping;
            eg_host_ping ^= 1;
            if (anchor_prefetched) {
                if (M == 1) {
                    for (int s = 0; s < 2; ++s) {
                        if (engram_cpu.has_table_shard(s)) eg_wait_seq[s] = eg_anchor_seq[s];
                    }
                } else {
                    enqueue_engram_prefetch(0, 0, M, active_img_mask, 1, cur_bidx, 0);
                    enqueue_engram_prefetch(1, 1, M, active_img_mask, 1, cur_bidx, 0);
                }
            } else {
                enqueue_engram_prefetch(0, 0, M, active_img_mask, 0, cur_bidx, 0);
                enqueue_engram_prefetch(1, 1, M, active_img_mask, 0, cur_bidx, 0);
            }
        } else {
            engram_anchor_pos = -1;
        }

        // 2. Upload token_ids (+ optional image_mask) + TP3 Embedding
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            DSV41_HIP_CHECK(hipMemcpyAsync(c.d_token_ids, token_ids, size_t(M) * sizeof(int32_t),
                                           hipMemcpyHostToDevice, c.stream));
            if (any_img_in_chunk) {
                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_image_mask, chunk_image_mask, size_t(M) * sizeof(uint8_t),
                                               hipMemcpyHostToDevice, c.stream));
            }
            launch_tp_embed_bf16(c.d_token_ids, c.d_embed_w, c.d_part_bf16,
                                 M, kDim, c.vocab_offset, c.vocab_rows, c.stream);
        }
        all_reduce_tp3_bf16(ctx[0].d_part_bf16, ctx[1].d_part_bf16, ctx[2].d_part_bf16,
                            ctx[0].d_x_bf16,    ctx[1].d_x_bf16,    ctx[2].d_x_bf16,
                            size_t(M) * kDim);

        // Overwrite visual span rows [ov_start .. ov_end) with Dsv41VitEngine merged BF16 embeddings!
        if (any_img_in_chunk && prepared_images != nullptr) {
            for (const auto& img : *prepared_images) {
                const int ov_start = std::max(start_pos, img.span_start);
                const int ov_end   = std::min(start_pos + M, img.span_start + img.span_len);
                if (ov_start >= ov_end) continue;
                const size_t n_rows = static_cast<size_t>(ov_end - ov_start);
                const size_t src_off = static_cast<size_t>(ov_start - img.span_start) * size_t(kDim);
                const size_t dst_off = static_cast<size_t>(ov_start - start_pos) * size_t(kDim);
                if (src_off + n_rows * size_t(kDim) > img.merged_bf16.size()) {
                    throw std::runtime_error("Prepared image merged_bf16 missing or undersized during prefill splice");
                }
                const uint16_t* src_ptr = img.merged_bf16.data() + src_off;
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    DSV41_HIP_CHECK(hipMemcpyAsync(
                        ctx[tp].d_x_bf16 + dst_off,
                        src_ptr,
                        n_rows * size_t(kDim) * sizeof(uint16_t),
                        hipMemcpyHostToDevice,
                        ctx[tp].stream));
                }
            }
        }

        int h_slot = 0;
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            launch_hc_init(c.d_x_bf16, c.d_h_bf16[0], c.d_pre_mix_f32[0], M, c.stream);
        }

        const bool use_rtc = (!encoder_only && M <= kF32RingMaxM && dual_stream_overlap &&
                              h_stage_rtc != nullptr && d_stage_rtc != nullptr &&
                              p150_shm.ptr && p150_shm_pinned && d_p150_shm_ptr != nullptr &&
                              !rarebal_collector && !sync_timers);
        uint64_t p150_ns_before = 0ULL;
        if (use_rtc) {
            std::memset(h_stage_rtc, 0, sizeof(Dsv41GpuStageRtc));
            std::atomic_thread_fence(std::memory_order_release);
            p150_ns_before = p150_shm.ptr->total_device_ns.load(std::memory_order_relaxed);
            DSV41_HIP_CHECK(hipSetDevice(0));
            launch_stamp_gpu_rtc(d_stage_rtc, ctx[0].stream);
            rtc_active_in_chunk = true;
        }

        const int stop_layer = encoder_only ? 20 : kNumLayers;
        const bool use_mhc_fuse = (fused_mhc_norm && M <= kMhcFusedMaxM);
        bool cur_attn_precomputed = false;
        bool final_norm_precomputed = false;
        int shared_k_comp = 0;
        if (M >= 512 && !sync_timers && !rarebal_collector) {
            prefill_xray.begin_chunk(stop_layer);
        } else {
            prefill_xray.active = false;
        }

        for (int l = 0; l < stop_layer; ++l) {
            if (l == 1) {
                forward_engram_layer(0, 0, h_slot, M, any_img_in_chunk);
                if (use_rtc) {
                    DSV41_HIP_CHECK(hipSetDevice(0));
                    launch_stamp_gpu_rtc(d_stage_rtc, ctx[0].stream);
                }
            }
            if (l == 14) {
                forward_engram_layer(1, 1, h_slot, M, any_img_in_chunk);
                if (use_rtc) {
                    DSV41_HIP_CHECK(hipSetDevice(0));
                    launch_stamp_gpu_rtc(d_stage_rtc, ctx[0].stream);
                }
                // Wave 8.5C: Immediately kick off CPU Engram gather + async engram_stream PCIe H2D for chunk c+1
                // so it overlaps 100% behind GPU + P150A execution of layers 15..stop_layer-1 of chunk c (0 B extra VRAM)!
                if (next_chunk_toks != nullptr && next_chunk_m > 0 && next_chunk_m <= kMaxChunkM) {
                    bool next_any_img = false;
                    if (next_chunk_img_mask != nullptr) {
                        for (int i = 0; i < next_chunk_m; ++i) {
                            if (next_chunk_img_mask[i] != 0u) {
                                next_any_img = true;
                                break;
                            }
                        }
                    }
                    const int next_bidx = eg_host_ping;
                    eg_host_ping ^= 1;
                    const int ring_slot = (next_bidx == 1) ? 1 : 0;
                    const int ring_tag  = (next_bidx == 1) ? 1 : 2;
                    engram_cpu.compute_hashes(
                        next_chunk_toks, next_chunk_m, next_chunk_pos,
                        next_any_img ? next_chunk_img_mask : nullptr,
                        engram_hashes_ring[ring_slot]);
                    enqueue_engram_prefetch(0, 0, next_chunk_m, next_any_img ? next_chunk_img_mask : nullptr, 0, next_bidx, ring_tag);
                    enqueue_engram_prefetch(1, 1, next_chunk_m, next_any_img ? next_chunk_img_mask : nullptr, 0, next_bidx, ring_tag);
                    eg_next_chunk_prefetched = true;
                    eg_prefetched_pos = next_chunk_pos;
                    eg_prefetched_m = next_chunk_m;
                }
            }

            // Capture DSpark target layer input mean (tp0<-L37, tp1<-L38, tp2<-L39) BEFORE layer forward!
            if (capture_dspark_hidden && l >= 37 && l <= 39) {
                const int cap_rows = std::min(M, kMaxDecM);
                const int cap_off = M - cap_rows;
                const int owner_tp = l - 37;
                DSV41_HIP_CHECK(hipSetDevice(owner_tp));
                launch_hc_mean_bf16(ctx[owner_tp].d_h_bf16[h_slot] + size_t(cap_off) * kHcMult * kDim,
                                    ctx[owner_tp].d_target_mean_bf16,
                                    cap_rows, ctx[owner_tp].stream);
            }

            const int next_slot = h_slot ^ 1;

            // Attention sub-block: hc_mixes (+ hc_pre_rmsnorm unless already fused into FFN l-1!)
            prefill_xray.mark(l, 0, ctx[0].stream);
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& b = c.blocks[l];
                launch_hc_mixes(c.d_h_bf16[h_slot], b.d_hc_attn_fn, b.d_hc_attn_scale, b.d_hc_attn_base,
                                c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                c.d_pre_mix_f32[next_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                M, kNormEps, kHcSinkhornIters, kHcEps, c.stream,
                                (use_mhc_fuse && M <= 8) ? c.hc_wg_sync_ptr() : nullptr);
                if (!cur_attn_precomputed) {
                    launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[h_slot], c.d_pre_mix_f32[h_slot], b.d_attn_norm,
                                               c.d_x_bf16, nullptr, M, kNormEps, c.stream);
                }
            }

            if (diag_m512_log != nullptr) {
                DiagM512Row dr{};
                dr.chunk = diag_m512_chunk_id;
                dr.layer = l;
                dr.h_after_eg = hash_gpu_buf(0, ctx[0].d_h_bf16[h_slot], size_t(M) * kHcMult * kDim * 2u);
                diag_m512_log->push_back(dr);
            }

            forward_backbone_attention(l, start_pos, M, h_slot, next_slot, chunk_swa_floor,
                                       commit_window_immediately, skip_global_kv_write, shared_k_comp,
                                       tree_anc_mask, tree_depth_nibbles, tree_parent_nibbles,
                                       /*x_and_fp8_precomputed=*/cur_attn_precomputed,
                                       /*fuse_to_ffn_norm=*/use_mhc_fuse,
                                       slot_desc);
            prefill_xray.mark(l, 4, ctx[0].stream);

            if (diag_m512_log != nullptr && !diag_m512_log->empty()) {
                diag_m512_log->back().h_after_attn = hash_gpu_buf(0, ctx[0].d_h_bf16[next_slot], size_t(M) * kHcMult * kDim * 2u);
            }

            if (use_mhc_fuse) {
                // Wave 8.5B: Attn l already fused ffn_norm + UE8M0 + WHT128!
                // Cleanly bypass FFN l -> Attn (l+1) fusion at Layers 1 & 14 Engram injection boundaries (l == 0, l == 13)!
                const uint16_t* next_n0 = nullptr;
                const uint16_t* next_n1 = nullptr;
                const uint16_t* next_n2 = nullptr;
                bool next_fp8 = false;
                cur_attn_precomputed = false;
                if (l != 0 && l != 13) {
                    if (l + 1 < stop_layer) {
                        next_n0 = ctx[0].blocks[l + 1].d_attn_norm;
                        next_n1 = ctx[1].blocks[l + 1].d_attn_norm;
                        next_n2 = ctx[2].blocks[l + 1].d_attn_norm;
                        next_fp8 = true;
                        cur_attn_precomputed = true;
                    } else if (!encoder_only && l == kNumLayers - 1 && compute_logits_rows == M) {
                        next_n0 = ctx[0].d_norm_w;
                        next_n1 = ctx[1].d_norm_w;
                        next_n2 = ctx[2].d_norm_w;
                        next_fp8 = false;
                        final_norm_precomputed = true;
                    }
                }
                forward_block_moe(l, M, next_slot, h_slot, any_img_in_chunk,
                                  /*x_and_fp8_and_wht_precomputed=*/true,
                                  /*deferred_hc_ffn_block=*/l,
                                  next_n0, next_n1, next_n2, next_fp8, false);
            } else {
                // Unfused baseline: hc_mixes & hc_pre_rmsnorm + register WHT128 before MoE
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& b = c.blocks[l];
                    launch_hc_mixes(c.d_h_bf16[next_slot], b.d_hc_ffn_fn, b.d_hc_ffn_scale, b.d_hc_ffn_base,
                                    c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                    c.d_pre_mix_f32[h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                    M, kNormEps, kHcSinkhornIters, kHcEps, c.stream);
                    launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[next_slot], c.d_pre_mix_f32[next_slot], b.d_ffn_norm,
                                               c.d_x_bf16, nullptr, M, kNormEps, c.stream,
                                               e8_rans4_moe_layers_all ? nullptr : b.d_signs_h,
                                               e8_rans4_moe_layers_all ? nullptr : c.d_x_rot_f16,
                                               (!e8_rans4_moe_layers_all && tp == 0) ? c.d_part_bf16 : nullptr);
                }
                forward_block_moe(l, M, next_slot, h_slot, any_img_in_chunk);
            }
            if (diag_m512_log != nullptr && !diag_m512_log->empty()) {
                diag_m512_log->back().h_after_moe = hash_gpu_buf(0, ctx[0].d_h_bf16[h_slot], size_t(M) * kHcMult * kDim * 2u);
            }
            if (capture_upper_l36_39 != nullptr && !encoder_only && l >= 36 && l <= 38) {
                DSV41_HIP_CHECK(hipSetDevice(0));
                DSV41_HIP_CHECK(hipStreamSynchronize(ctx[0].stream));
                std::vector<uint16_t> h_last(size_t(kHcMult) * size_t(kDim), 0u);
                DSV41_HIP_CHECK(hipMemcpy(
                    h_last.data(),
                    ctx[0].d_h_bf16[h_slot] + size_t(M - 1) * size_t(kHcMult) * size_t(kDim),
                    h_last.size() * sizeof(uint16_t),
                    hipMemcpyDeviceToHost));
                auto& dst = (*capture_upper_l36_39)[size_t(l - 36)];
                dst.assign(size_t(kDim), 0.0f);
                for (int s = 0; s < kHcMult; ++s) {
                    for (int k = 0; k < kDim; ++k) {
                        const uint32_t bits = uint32_t(h_last[size_t(s) * size_t(kDim) + size_t(k)]) << 16;
                        float fv = 0.0f;
                        std::memcpy(&fv, &bits, 4);
                        dst[size_t(k)] += 0.25f * fv;
                    }
                }
            }
        }

        if (encoder_only) {
            if (!skip_global_kv_write) {
                forward_layer20_compressor_only(h_slot, start_pos, M);
            }
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
            }
            if (prefill_xray.active) prefill_xray.finish_and_print("20L_enc", M);
            return;
        }

        // Final Head: compute logits for last 1 row or all M<=16 rows into host_full_logits
        if (compute_logits_rows > 0) {
            const int rows_out = std::min(compute_logits_rows, M);
            const int row_off = M - rows_out;
            if (host_full_logits.size() < size_t(rows_out) * size_t(kVocabSize)) {
                host_full_logits.resize(size_t(rows_out) * size_t(kVocabSize), 0.0f);
            }
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                if (!final_norm_precomputed) {
                    launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[h_slot] + size_t(row_off) * kHcMult * kDim,
                                               c.d_pre_mix_f32[h_slot] + size_t(row_off) * kHcMult,
                                               c.d_norm_w, c.d_x_bf16, nullptr, rows_out, kNormEps, c.stream);
                }
                launch_bf16_gemm(c.d_x_bf16, c.d_head_w, nullptr, c.d_logits_part_f32,
                                 rows_out, c.vocab_rows, kDim, true, c.stream);
                if (tp == 0 && e8_rans4_active && e8_rans4_head_gpu.active) {
                    launch_e8_rans4_head_gemv(e8_rans4_head_gpu, c.d_x_bf16, c.d_logits_part_f32,
                                              uint32_t(rows_out), uint32_t(c.vocab_rows), c.stream);
                    e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);
                }
                DSV41_HIP_CHECK(hipMemcpyAsync(c.h_logits_part, c.d_logits_part_f32,
                                               size_t(rows_out) * size_t(c.vocab_rows) * sizeof(float),
                                               hipMemcpyDeviceToHost, c.stream));
            }
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
                for (int r = 0; r < rows_out; ++r) {
                    std::memcpy(host_full_logits.data() + size_t(r) * kVocabSize + size_t(ctx[tp].vocab_offset),
                                ctx[tp].h_logits_part + size_t(r) * size_t(ctx[tp].vocab_rows),
                                size_t(ctx[tp].vocab_rows) * sizeof(float));
                }
            }
            if (capture_upper_l36_39 != nullptr) {
                DSV41_HIP_CHECK(hipSetDevice(0));
                std::vector<uint16_t> x_last(size_t(kDim), 0u);
                DSV41_HIP_CHECK(hipMemcpy(
                    x_last.data(),
                    ctx[0].d_x_bf16 + size_t(rows_out - 1) * size_t(kDim),
                    size_t(kDim) * sizeof(uint16_t),
                    hipMemcpyDeviceToHost));
                auto& dst39 = (*capture_upper_l36_39)[3];
                dst39.resize(size_t(kDim));
                for (int k = 0; k < kDim; ++k) {
                    const uint32_t bits = uint32_t(x_last[size_t(k)]) << 16;
                    float fv = 0.0f;
                    std::memcpy(&fv, &bits, 4);
                    dst39[size_t(k)] = fv;
                }
            }
        } else {
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
            }
        }
        if (prefill_xray.active) prefill_xray.finish_and_print("40L_dec", M);

        if (use_rtc) {
            rtc_active_in_chunk = false;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (h_stage_rtc->p150_watchdog_tripped != 0u) {
                std::string zero_bdf;
                const bool bar0_zero = dsv41_detect_p150_bar0_zeroed(&zero_bdf);
                throw std::runtime_error(
                    std::string("[P150-GPU-WATCHDOG] Vega20 s_memrealtime 2,000 ms timeout tripped on req_seq=") +
                    std::to_string(h_stage_rtc->p150_watchdog_tripped) +
                    (bar0_zero
                         ? (", BAR0_ZEROED on " + zero_bdf + ", err=-7102")
                         : ", err=-7101"));
            }
            if (p150_shm.ptr->status != 0) {
                throw std::runtime_error("p150_dsv41_worker returned error status " + std::to_string(p150_shm.ptr->status));
            }
            const uint64_t p150_ns_after = p150_shm.ptr->total_device_ns.load(std::memory_order_acquire);
            if (p150_ns_after >= p150_ns_before) {
                accum_p150_dev_ms += double(p150_ns_after - p150_ns_before) * 1e-6;
            }
            const double att_gpu_ms   = double(h_stage_rtc->att_ticks) * inv_rtc_ticks_per_ms;
            const double hsi_gpu_ms   = double(h_stage_rtc->hsi_gpu_ticks) * inv_rtc_ticks_per_ms;
            const double moe_gpu_ms   = double(h_stage_rtc->mi50_moe_ticks) * inv_rtc_ticks_per_ms;
            const double p150w_gpu_ms = double(h_stage_rtc->p150_wait_ticks) * inv_rtc_ticks_per_ms;
            const double d34w_gpu_ms  = double(h_stage_rtc->d34_wait_ticks) * inv_rtc_ticks_per_ms;
            const double ddr4w_gpu_ms = double(h_stage_rtc->ddr4_wait_ticks) * inv_rtc_ticks_per_ms;
            const double ar_gpu_ms    = double(h_stage_rtc->ar_ticks) * inv_rtc_ticks_per_ms;
            accum_attn_ms      += att_gpu_ms;
            accum_hsi_gpu_ms   += hsi_gpu_ms;
            accum_mi50_moe_ms  += moe_gpu_ms;
            accum_p150_wait_ms += p150w_gpu_ms;
            accum_d34_wait_ms  += d34w_gpu_ms;
            accum_ddr4_wait_ms += ddr4w_gpu_ms;
            accum_allreduce_ms += ar_gpu_ms;
        }
    }

    // Split-SRAM Stage I: K=2..4 Sub-Chunk Layer-Major Encoder Prefill Coalescing (20L CED Encoder + L20 Compressor)
    //   - Keeps Attention/MLA/SWA/CSA2/AABB128 strictly <= 2048 tokens per chunk (0 B extra HBM2!)
    //   - Fuses Phase C(l-1) + Phase A(l) to halve residual PCIe H2D/D2H traffic
    //   - Overlaps P150A Slice 0 ([0..4096)) during chunks k=2..3 Phase A when M_tot > 4096
    //   - Streams every Cold SDMA expert STRICTLY ONCE per layer across all M_tot <= 8,192 tokens!
    void forward_backbone_encoder_wave_layer_major(
        const int32_t* prompt_ids_base,
        const int* start_pos_arr,
        const int* m_arr,
        int K)
    {
        if (K < 2 || K > PrefillWaveBuffers::kMaxWaveK) {
            throw std::runtime_error("forward_backbone_encoder_wave_layer_major invalid K");
        }
        const auto t_wave0 = std::chrono::steady_clock::now();
        wave_bufs.ensure_allocated();
        drain_engram_worker();
        eg_next_chunk_prefetched = false;
        engram_anchor_pos = -1;

        int row_off[PrefillWaveBuffers::kMaxWaveK]{};
        int M_tot = 0;
        for (int k = 0; k < K; ++k) {
            row_off[k] = M_tot;
            M_tot += m_arr[k];
        }
        if (M_tot <= 0 || M_tot > PrefillWaveBuffers::kMaxWaveM) {
            throw std::runtime_error("forward_backbone_encoder_wave_layer_major M_tot out of bounds");
        }

        // Invalidate GPU radix keys across [start_pos_0 .. end_pos)
        {
            const int b_first = start_pos_arr[0] / kRadixBlockTokens;
            const int b_last  = (start_pos_arr[K - 1] + m_arr[K - 1] - 1) / kRadixBlockTokens;
            for (int b = b_first; b <= b_last && size_t(b) < gpu_slot_radix_keys.size(); ++b) {
                gpu_slot_radix_keys[size_t(b)] = RadixKey128{};
            }
        }

        // Precompute Engram L1+L14 hashes once in strict sequential chunk order (100% bit-exact seq_cache_!)
        std::array<std::vector<int64_t>, PrefillWaveBuffers::kMaxWaveK> wave_eg_hashes;
        for (int k = 0; k < K; ++k) {
            engram_cpu.compute_hashes(prompt_ids_base + start_pos_arr[k], m_arr[k], start_pos_arr[k],
                                      nullptr, wave_eg_hashes[size_t(k)]);
        }

        // Map portable pinned DDR4 buffers into GPU address space for tp=0,1,2
        const uint16_t* d_wave_x_tp[3]{};
        float* d_wave_out_tp[3]{};
        float* d_wave_d3_on_tp0 = nullptr;
        float* d_wave_d4_on_tp0 = nullptr;
        float* d_wave_ddr4_on_tp0 = nullptr;
        uint16_t* d_wave_p150_on_tp0 = nullptr;
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            void* px = nullptr;
            void* py = nullptr;
            DSV41_HIP_CHECK(hipHostGetDevicePointer(&px, wave_bufs.h_x_moe_bf16, 0));
            DSV41_HIP_CHECK(hipHostGetDevicePointer(&py, wave_bufs.h_gpu_out_f32[tp], 0));
            d_wave_x_tp[tp] = static_cast<const uint16_t*>(px);
            d_wave_out_tp[tp] = static_cast<float*>(py);
            if (tp == 0) {
                void* p3 = nullptr; void* p4 = nullptr; void* pd = nullptr; void* pp = nullptr;
                DSV41_HIP_CHECK(hipHostGetDevicePointer(&p3, wave_bufs.h_gpu_out_f32[3], 0));
                DSV41_HIP_CHECK(hipHostGetDevicePointer(&p4, wave_bufs.h_gpu_out_f32[4], 0));
                DSV41_HIP_CHECK(hipHostGetDevicePointer(&pd, wave_bufs.h_ddr4_out_f32, 0));
                DSV41_HIP_CHECK(hipHostGetDevicePointer(&pp, wave_bufs.h_p150_out_bf16, 0));
                d_wave_d3_on_tp0   = static_cast<float*>(p3);
                d_wave_d4_on_tp0   = static_cast<float*>(p4);
                d_wave_ddr4_on_tp0 = static_cast<float*>(pd);
                d_wave_p150_on_tp0 = static_cast<uint16_t*>(pp);
            }
        }

        for (int tp = 0; tp < 3; ++tp) {
            if (ctx[tp].offload_consumed_pending) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                DSV41_HIP_CHECK(hipEventSynchronize(ctx[tp].ev_offload_consumed));
                ctx[tp].offload_consumed_pending = false;
            }
        }

        auto* shm = p150_shm.ptr;
        bool prev_dev3_work = false;
        bool prev_dev4_work = false;
        bool prev_ddr4_work = false;
        bool prev_p150_work = false;
        std::array<int, PrefillWaveBuffers::kMaxWaveK> shared_k_comp_k{};

        double t_phase_a_ms = 0.0;
        double t_attn_ms = 0.0;
        double t_res_ms = 0.0;
        double t_phase_b_ms = 0.0;
        double t_p150_w_ms = 0.0;
        double t_l20_ms = 0.0;

        auto run_phase_c_chunk = [&](int k) {
            const int m_k = m_arr[k];
            const int ro  = row_off[k];
            const size_t moe_elems = size_t(m_k) * kDim;
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_h_bf16[1], wave_bufs.h_h[k],
                                               size_t(m_k) * kHcMult * kDim * sizeof(uint16_t),
                                               hipMemcpyHostToDevice, c.stream));
                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_pre_mix_f32[0], wave_bufs.h_pre_mix[k],
                                               size_t(m_k) * kHcMult * sizeof(float),
                                               hipMemcpyHostToDevice, c.stream));
                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_post_mix_f32, wave_bufs.h_post_mix[k],
                                               size_t(m_k) * kHcMult * sizeof(float),
                                               hipMemcpyHostToDevice, c.stream));
                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_comb_mix_f32, wave_bufs.h_comb_mix[k],
                                               size_t(m_k) * kHcMult * kHcMult * sizeof(float),
                                               hipMemcpyHostToDevice, c.stream));
                if (tp == 0) {
                    DSV41_HIP_CHECK(hipMemcpyAsync(c.d_moe_part_f32,
                                                   wave_bufs.h_gpu_out_f32[0] + size_t(ro) * kDim,
                                                   moe_elems * sizeof(float),
                                                   hipMemcpyHostToDevice, c.stream));
                    if (prev_dev3_work) {
                        launch_add_f32_inplace(c.d_moe_part_f32, d_wave_d3_on_tp0 + size_t(ro) * kDim,
                                               moe_elems, c.stream);
                    }
                    if (prev_dev4_work) {
                        launch_add_f32_inplace(c.d_moe_part_f32, d_wave_d4_on_tp0 + size_t(ro) * kDim,
                                               moe_elems, c.stream);
                    }
                    launch_w11_add_offloads_to_bf16(
                        c.d_moe_part_f32, nullptr, nullptr,
                        prev_p150_work ? (d_wave_p150_on_tp0 + size_t(ro) * kDim) : nullptr,
                        prev_ddr4_work ? (d_wave_ddr4_on_tp0 + size_t(ro) * kDim) : nullptr,
                        c.d_part_bf16, moe_elems, c.stream);
                } else {
                    launch_f32_to_bf16(d_wave_out_tp[tp] + size_t(ro) * kDim,
                                       c.d_part_bf16, moe_elems, c.stream);
                }
            }
            all_reduce_tp3_bf16_hc_post(ctx[0].d_part_bf16, ctx[1].d_part_bf16, ctx[2].d_part_bf16,
                                        /*in_h_slot=*/1, /*out_h_slot=*/0, m_k);
        };

        const bool tp3_cold_sdma_env_off = (std::getenv("DSV41_TP3_COLD_SDMA") != nullptr &&
                                            std::getenv("DSV41_TP3_COLD_SDMA")[0] == '0');
        const bool allow_tp3_cold_overflow =
            (!tp3_cold_sdma_env_off &&
             ctx[0].d_cold_e8_buf[0] != nullptr &&
             ctx[1].d_cold_e8_buf[0] != nullptr &&
             ctx[2].d_cold_e8_buf[0] != nullptr &&
             rocblas_prefill_enabled && ctx[0].rb_prefill.active());

        std::array<std::vector<Hlut4OffloadEngine::ColdStreamExpert>, 5> cold_exps_gpu;
        std::vector<Mi50RoutedPair> cold_pairs_flat;
        std::vector<Dsv41Ddr4ColdRoute> ddr4_cpu_routes_split;

        for (int l = 0; l < 20; ++l) {
            const auto ta0 = std::chrono::steady_clock::now();
            const auto& b0 = ctx[0].blocks[l];
            const int top_k = b0.top_k;
            const int p150_beg = b0.p150_hlut4_begin;
            const int p150_end = p150_beg + b0.p150_hlut4_count;
            const int ddr4_beg = b0.ddr4_hlut4_begin;
            const int ddr4_end = ddr4_beg + b0.ddr4_hlut4_count;

            auto post_p150_wave_slice = [&](int r_begin, int r_cnt, uint32_t& out_seq) -> bool {
                if (!shm || r_cnt <= 0) return false;
                bool slice_any = false;
                for (int rr = 0; rr < r_cnt; ++rr) {
                    const int r = r_begin + rr;
                    uint32_t sc = 0u;
                    for (int tk = 0; tk < top_k; ++tk) {
                        const int32_t eid = wave_bufs.h_topk_ids[size_t(r) * size_t(top_k) + size_t(tk)];
                        const float   w   = wave_bufs.h_topk_w[size_t(r) * size_t(top_k) + size_t(tk)];
                        if (eid >= p150_beg && eid < p150_end && w != 0.0f && sc < DSV41_P150_MAX_SLOTS) {
                            shm->row_slots[rr][sc] = eid - p150_beg;
                            shm->row_weights[rr][sc] = w;
                            ++sc;
                            slice_any = true;
                        }
                    }
                    for (uint32_t s = sc; s < DSV41_P150_MAX_SLOTS; ++s) {
                        shm->row_slots[rr][s] = -1;
                        shm->row_weights[rr][s] = 0.0f;
                    }
                }
                if (!slice_any) {
                    std::memset(wave_bufs.h_p150_out_bf16 + size_t(r_begin) * kDim, 0,
                                size_t(r_cnt) * kDim * sizeof(uint16_t));
                    return false;
                }
                std::memcpy(shm->x_in_bf16, wave_bufs.h_x_moe_bf16 + size_t(r_begin) * kDim,
                            size_t(r_cnt) * kDim * sizeof(uint16_t));
                shm->op = DSV41_P150_OP_MOE_FORWARD;
                shm->layer = static_cast<uint32_t>(l);
                shm->rows = static_cast<uint32_t>(r_cnt);
                shm->input_is_wht_rotated = 0u;
                out_seq = ++p150_seq_counter;
                shm->req_seq.store(out_seq, std::memory_order_release);
                return true;
            };

            bool p150_s0_posted = false;
            bool p150_s0_any = false;
            uint32_t p150_s0_seq = 0u;
            const int p150_s0_rows = std::min(M_tot, int(DSV41_P150_MAX_ROWS));

            // Phase A (fused with Phase C(l-1) for l > 0): per-chunk <= 2048 Attention + Shared + TP3 Resident MoE
            for (int k = 0; k < K; ++k) {
                const int m_k   = m_arr[k];
                const int pos_k = start_pos_arr[k];
                const int ro    = row_off[k];

                if (l == 0) {
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        DSV41_HIP_CHECK(hipMemcpyAsync(c.d_token_ids, prompt_ids_base + pos_k,
                                                       size_t(m_k) * sizeof(int32_t),
                                                       hipMemcpyHostToDevice, c.stream));
                        launch_tp_embed_bf16(c.d_token_ids, c.d_embed_w, c.d_part_bf16,
                                             m_k, kDim, c.vocab_offset, c.vocab_rows, c.stream);
                    }
                    all_reduce_tp3_bf16(ctx[0].d_part_bf16, ctx[1].d_part_bf16, ctx[2].d_part_bf16,
                                        ctx[0].d_x_bf16,    ctx[1].d_x_bf16,    ctx[2].d_x_bf16,
                                        size_t(m_k) * kDim);
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        launch_hc_init(c.d_x_bf16, c.d_h_bf16[0], c.d_pre_mix_f32[0], m_k, c.stream);
                    }
                } else {
                    run_phase_c_chunk(k);
                }

                if (l == 1 || l == 14) {
                    const int eg_i = (l == 1) ? 0 : 1;
                    engram_hashes_buf = wave_eg_hashes[size_t(k)];
                    const int bidx = eg_host_ping;
                    eg_host_ping ^= 1;
                    enqueue_engram_prefetch(eg_i, eg_i, m_k, nullptr, 0, bidx, 0);
                    forward_engram_layer(eg_i, eg_i, /*h_slot=*/0, m_k, false);
                }

                const auto tatt0 = std::chrono::steady_clock::now();
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& b = c.blocks[l];
                    launch_hc_mixes(c.d_h_bf16[0], b.d_hc_attn_fn, b.d_hc_attn_scale, b.d_hc_attn_base,
                                    c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                    c.d_pre_mix_f32[1], c.d_post_mix_f32, c.d_comb_mix_f32,
                                    m_k, kNormEps, kHcSinkhornIters, kHcEps, c.stream);
                    launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[0], c.d_pre_mix_f32[0], b.d_attn_norm,
                                               c.d_x_bf16, nullptr, m_k, kNormEps, c.stream);
                    if (!b.is_index_source && kCompressRatios[l] > 0 && shared_k_comp_k[size_t(k)] > 0) {
                        DSV41_HIP_CHECK(hipMemcpyAsync(c.d_comp_topk_idxs, wave_bufs.h_comp_topk[k],
                                                       size_t(m_k) * size_t(shared_k_comp_k[size_t(k)]) * sizeof(int32_t),
                                                       hipMemcpyHostToDevice, c.stream));
                    }
                }
                forward_backbone_attention(l, pos_k, m_k, /*in_h_slot=*/0, /*out_h_slot=*/1,
                                           /*chunk_swa_floor=*/0, /*commit_window_immediately=*/true,
                                           /*skip_global_kv_write=*/false, shared_k_comp_k[size_t(k)],
                                           {}, 0ULL, 0ULL, false, false);
                if (b0.is_index_source && shared_k_comp_k[size_t(k)] > 0) {
                    DSV41_HIP_CHECK(hipSetDevice(0));
                    DSV41_HIP_CHECK(hipMemcpyAsync(wave_bufs.h_comp_topk[k], ctx[0].d_comp_topk_idxs,
                                                   size_t(m_k) * size_t(shared_k_comp_k[size_t(k)]) * sizeof(int32_t),
                                                   hipMemcpyDeviceToHost, ctx[0].stream));
                }
                t_attn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tatt0).count();

                const auto tres0 = std::chrono::steady_clock::now();
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& b = c.blocks[l];
                    launch_hc_mixes(c.d_h_bf16[1], b.d_hc_ffn_fn, b.d_hc_ffn_scale, b.d_hc_ffn_base,
                                    c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                    c.d_pre_mix_f32[0], c.d_post_mix_f32, c.d_comb_mix_f32,
                                    m_k, kNormEps, kHcSinkhornIters, kHcEps, c.stream);
                    launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[1], c.d_pre_mix_f32[1], b.d_ffn_norm,
                                               c.d_x_bf16, nullptr, m_k, kNormEps, c.stream);
                }

                // Router on tp=0 + async D2H of wave checkpoint + topk on router_stream overlapped with shared_experts!
                {
                    DSV41_HIP_CHECK(hipSetDevice(0));
                    auto& c0 = ctx[0];
                    dispatch_bf16_gemm(c0, c0.d_x_bf16, b0.d_gate_w, nullptr, c0.d_gate_logits_f32,
                                       m_k, b0.n_routed_experts, kDim, true);
                    const uint16_t* d_perm_row = expert_perm_active
                        ? (c0.d_expert_perm + size_t(l) * size_t(kBackboneExperts)) : nullptr;
                    launch_moe_gate(c0.d_gate_logits_f32, b0.d_gate_bias, b0.d_gate_bias_vl, nullptr,
                                    c0.d_topk_ids, c0.d_topk_weights,
                                    m_k, b0.n_routed_experts, top_k, kRouteScale, c0.stream, d_perm_row);
                    DSV41_HIP_CHECK(hipEventRecord(c0.ev_router_gemm_done, c0.stream));
                    DSV41_HIP_CHECK(hipStreamWaitEvent(c0.router_stream, c0.ev_router_gemm_done, 0));
                    DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_topk_ids, c0.d_topk_ids,
                                                   size_t(m_k) * size_t(top_k) * sizeof(int32_t),
                                                   hipMemcpyDeviceToHost, c0.router_stream));
                    DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_topk_w, c0.d_topk_weights,
                                                   size_t(m_k) * size_t(top_k) * sizeof(float),
                                                   hipMemcpyDeviceToHost, c0.router_stream));
                    DSV41_HIP_CHECK(hipMemcpyAsync(wave_bufs.h_x_moe_bf16 + size_t(ro) * kDim, c0.d_x_bf16,
                                                   size_t(m_k) * kDim * sizeof(uint16_t),
                                                   hipMemcpyDeviceToHost, c0.router_stream));
                    DSV41_HIP_CHECK(hipMemcpyAsync(wave_bufs.h_h[k], c0.d_h_bf16[1],
                                                   size_t(m_k) * kHcMult * kDim * sizeof(uint16_t),
                                                   hipMemcpyDeviceToHost, c0.router_stream));
                    DSV41_HIP_CHECK(hipMemcpyAsync(wave_bufs.h_pre_mix[k], c0.d_pre_mix_f32[0],
                                                   size_t(m_k) * kHcMult * sizeof(float),
                                                   hipMemcpyDeviceToHost, c0.router_stream));
                    DSV41_HIP_CHECK(hipMemcpyAsync(wave_bufs.h_post_mix[k], c0.d_post_mix_f32,
                                                   size_t(m_k) * kHcMult * sizeof(float),
                                                   hipMemcpyDeviceToHost, c0.router_stream));
                    DSV41_HIP_CHECK(hipMemcpyAsync(wave_bufs.h_comb_mix[k], c0.d_comb_mix_f32,
                                                   size_t(m_k) * kHcMult * kHcMult * sizeof(float),
                                                   hipMemcpyDeviceToHost, c0.router_stream));
                    DSV41_HIP_CHECK(hipEventRecord(c0.ev_router_done, c0.router_stream));
                }

                // Shared experts immediately on tp=0,1,2 overlapped with router_stream D2H!
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& b = c.blocks[l];
                    launch_act_quant_ue8m0_32(c.d_x_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, m_k, kDim, false, c.stream);
                    dispatch_fp8_gemm(c, c.d_fp8_act, c.d_fp8_scale, b.d_sh_w13_w, b.d_sh_w13_s, c.d_sh_gateup_bf16, nullptr,
                                      m_k, 2 * kSharedInterTp, kDim, false, false);
                    launch_swiglu10_split_quant_ue8m0_32(c.d_sh_gateup_bf16, c.d_fp8_act, c.d_fp8_scale,
                                                         m_k, kSharedInterTp, c.stream);
                    dispatch_fp8_gemm(c, c.d_fp8_act, c.d_fp8_scale, b.d_sh_w2_w, b.d_sh_w2_s, nullptr, c.d_moe_part_f32,
                                      m_k, kDim, kSharedInterTp, true, false);
                }

                DSV41_HIP_CHECK(hipSetDevice(0));
                DSV41_HIP_CHECK(hipEventSynchronize(ctx[0].ev_router_done));
                std::memcpy(wave_bufs.h_topk_ids.data() + size_t(ro) * size_t(top_k),
                            ctx[0].h_topk_ids, size_t(m_k) * size_t(top_k) * sizeof(int32_t));
                std::memcpy(wave_bufs.h_topk_w.data() + size_t(ro) * size_t(top_k),
                            ctx[0].h_topk_w, size_t(m_k) * size_t(top_k) * sizeof(float));

                // Early P150A Slice 0 overlap: as soon as >= 4,096 rows are staged on host (after k=1 for K=3..4),
                // launch P150A [0..4096) immediately so it finishes 100% hidden behind chunks k=2..K-1 Phase A!
                if (M_tot > int(DSV41_P150_MAX_ROWS) && !p150_s0_posted &&
                    (ro + m_k) >= p150_s0_rows && shm != nullptr)
                {
                    p150_s0_any = post_p150_wave_slice(0, p150_s0_rows, p150_s0_seq);
                    p150_s0_posted = true;
                }

                // TP3 Resident MoE [0 .. tp3_hlut4_count) for chunk k
                mi50_pairs_buf.clear();
                for (int r = 0; r < m_k; ++r) {
                    for (int tk = 0; tk < top_k; ++tk) {
                        const int32_t eid = ctx[0].h_topk_ids[r * top_k + tk];
                        const float   w   = ctx[0].h_topk_w[r * top_k + tk];
                        if (eid >= 0 && eid < b0.tp3_hlut4_count && w != 0.0f) {
                            mi50_pairs_buf.push_back(Mi50RoutedPair{r, eid, w, 0});
                        }
                    }
                }
                const int P_res = int(mi50_pairs_buf.size());
                if (P_res > 0 && b0.tp3_hlut4_count > 0 && b0.e8_rans4_gpu.active) {
                    std::array<int, 256> counts{};
                    for (const auto& pr : mi50_pairs_buf) ++counts[size_t(pr.expert)];
                    const bool use_rb4 = (rocblas_prefill_enabled && ctx[0].rb_prefill.active() &&
                                          m_k >= RocblasPrefillEngine::kDefaultDenseThreshM);
                    const int eff_rb_thresh = (e8_rans4_moe_layers_all && m_k >= 512)
                        ? std::min(rocblas_expert_thresh, 4)
                        : rocblas_expert_thresh;
                    rb_buckets_buf.clear();
                    std::array<int, 256> cursor{};
                    int hot_pos = 0;
                    if (use_rb4) {
                        for (int e = 0; e < b0.tp3_hlut4_count; ++e) {
                            if (counts[size_t(e)] >= eff_rb_thresh) {
                                rb_buckets_buf.push_back(RocblasPrefillEngine::ExpertBucketDesc{e, 0, counts[size_t(e)]});
                            }
                        }
                        std::sort(rb_buckets_buf.begin(), rb_buckets_buf.end(),
                                  [](const auto& a, const auto& b) {
                                      return (a.m_e != b.m_e) ? (a.m_e > b.m_e) : (a.eid < b.eid);
                                  });
                        for (auto& bk : rb_buckets_buf) {
                            bk.p_start = hot_pos;
                            cursor[size_t(bk.eid)] = hot_pos;
                            hot_pos += bk.m_e;
                        }
                    }
                    const int tail_base = hot_pos;
                    const int tail_pairs = P_res - tail_base;
                    int tail_act = 0;
                    ctx[0].h_csr_offsets[0] = 0;
                    int rel_pos = 0;
                    for (int e = 0; e < b0.tp3_hlut4_count; ++e) {
                        if (counts[size_t(e)] > 0 && (!use_rb4 || counts[size_t(e)] < eff_rb_thresh)) {
                            cursor[size_t(e)] = tail_base + rel_pos;
                            ctx[0].h_active_exp[tail_act] = e;
                            rel_pos += counts[size_t(e)];
                            ctx[0].h_csr_offsets[tail_act + 1] = rel_pos;
                            ++tail_act;
                        }
                    }
                    for (const auto& pr : mi50_pairs_buf) {
                        ctx[0].h_routed_pairs[cursor[size_t(pr.expert)]++] = pr;
                    }
                    int32_t* d_meta_tp[3] = {nullptr, nullptr, nullptr};
                    const int n_bks = int(rb_buckets_buf.size());
                    const int max_b = (n_bks > 0) ? ctx[0].rb_prefill.max_hlut4_batch(kSharedInterTp) : 0;
                    const int max_tot_rows = (n_bks > 0) ? ctx[0].rb_prefill.max_hlut4_tot_rows(kSharedInterTp) : 0;
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        DSV41_HIP_CHECK(hipMemcpyAsync(c.d_routed_pairs, ctx[0].h_routed_pairs,
                                                       size_t(P_res) * sizeof(Mi50RoutedPair),
                                                       hipMemcpyHostToDevice, c.stream));
                        if (n_bks > 0) {
                            launch_w93_bf16_to_f16(c.d_x_bf16, c.d_x_rot_f16, size_t(m_k) * size_t(kDim), c.stream);
                            if (max_b >= 2) {
                                d_meta_tp[tp] = c.rb_prefill.prepare_hlut4_batch_meta(rb_buckets_buf.data(), n_bks, c.stream);
                            }
                        }
                    }
                    if (n_bks > 0) {
                        const int cap_n = std::min(n_bks, 256);
                        int bi = 0;
                        while (bi < n_bks) {
                            int b_cur = 1;
                            int m_pad = (rb_buckets_buf[size_t(bi)].m_e <= 16) ? 16 : ((rb_buckets_buf[size_t(bi)].m_e + 15) & ~15);
                            if (max_b >= 2 && bi < cap_n) {
                                while (b_cur < max_b && bi + b_cur < cap_n) {
                                    const int bm = rb_buckets_buf[size_t(bi + b_cur)].m_e;
                                    const int bpad = (bm <= 16) ? 16 : ((bm + 15) & ~15);
                                    if (m_pad >= 128 && bpad * 2 < m_pad) break;
                                    const int cand_pad = std::max(m_pad, bpad);
                                    if ((b_cur + 1) * cand_pad > max_tot_rows) break;
                                    m_pad = cand_pad;
                                    ++b_cur;
                                }
                            }
                            for (int tp = 0; tp < 3; ++tp) {
                                DSV41_HIP_CHECK(hipSetDevice(tp));
                                auto& c = ctx[tp];
                                const auto& b = c.blocks[l];
                                c.rb_prefill.run_e8_rans4_batch_group(
                                    c.d_x_rot_f16, c.d_routed_pairs, rb_buckets_buf.data(), d_meta_tp[tp],
                                    bi, b_cur, m_pad, kSharedInterTp, b.e8_rans4_gpu, c.d_moe_part_f32, c.stream);
                                if (tp == 0) e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);
                            }
                            bi += b_cur;
                        }
                    }
                    if (tail_pairs > 0) {
                        constexpr int kMaxDetPairs = 2048;
                        int ae0 = 0;
                        int p_in_exp = 0;
                        int sub_iter = 0;
                        while (ae0 < tail_act) {
                            const int ae0_launch = ae0;
                            const int exp_beg = ctx[0].h_csr_offsets[ae0];
                            const int exp_end = ctx[0].h_csr_offsets[ae0 + 1];
                            const int p0 = exp_beg + p_in_exp;
                            const int rem_first = exp_end - p0;
                            int sub_act = 0;
                            int sub_off_tmp[257];
                            if (rem_first > kMaxDetPairs) {
                                sub_act = 1;
                                sub_off_tmp[0] = 0;
                                sub_off_tmp[1] = kMaxDetPairs;
                                p_in_exp += kMaxDetPairs;
                            } else {
                                int ae1 = ae0 + 1;
                                while (ae1 < tail_act && (ctx[0].h_csr_offsets[ae1 + 1] - p0) <= kMaxDetPairs) ++ae1;
                                sub_act = ae1 - ae0;
                                sub_off_tmp[0] = 0;
                                for (int q = 1; q <= sub_act; ++q) sub_off_tmp[q] = ctx[0].h_csr_offsets[ae0 + q] - p0;
                                ae0 = ae1;
                                p_in_exp = 0;
                            }
                            for (int tp = 0; tp < 3; ++tp) {
                                DSV41_HIP_CHECK(hipSetDevice(tp));
                                auto& c = ctx[tp];
                                const auto& b = c.blocks[l];
                                if (sub_iter > 0) DSV41_HIP_CHECK(hipStreamSynchronize(c.stream));
                                std::memcpy(c.h_sub_csr_off, sub_off_tmp, size_t(sub_act + 1) * sizeof(int32_t));
                                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_active_experts, ctx[0].h_active_exp + ae0_launch,
                                                               size_t(sub_act) * sizeof(int32_t), hipMemcpyHostToDevice, c.stream));
                                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_csr_offsets, c.h_sub_csr_off,
                                                               size_t(sub_act + 1) * sizeof(int32_t), hipMemcpyHostToDevice, c.stream));
                                launch_e8_rans4_moe_grouped(
                                    b.e8_rans4_gpu, c.d_x_bf16, c.d_active_experts, c.d_csr_offsets,
                                    c.d_routed_pairs + tail_base + p0, nullptr,
                                    sub_act, m_k, c.d_hlut4_inter_f16, c.d_moe_part_f32,
                                    reinterpret_cast<float*>(c.d_q_bf16), c.d_hlut4_row_pair_idx, c.d_hlut4_row_pair_cnt, c.stream);
                                if (tp == 0) e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);
                            }
                            ++sub_iter;
                        }
                    }
                }
                // Flush TP3 resident partial FP32 for chunk k to disjoint mapped host wave buffer
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    DSV41_HIP_CHECK(hipMemcpyAsync(wave_bufs.h_gpu_out_f32[tp] + size_t(ro) * kDim,
                                                   c.d_moe_part_f32, size_t(m_k) * kDim * sizeof(float),
                                                   hipMemcpyDeviceToHost, c.stream));
                }
                t_res_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tres0).count();
            }

            // Ensure all TP3 resident outputs are flushed before Phase B Cold SDMA accumulates into d_wave_out_tp!
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
            }
            const auto tb0 = std::chrono::steady_clock::now();
            t_phase_a_ms += std::chrono::duration<double, std::milli>(tb0 - ta0).count();

            // Phase B: Coalesced ONCE across ALL M_tot tokens!
            dev3_hlut4_pairs_buf.clear();
            dev4_hlut4_pairs_buf.clear();
            ddr4_routes_buf.clear();
            for (int r = 0; r < M_tot; ++r) {
                for (int tk = 0; tk < top_k; ++tk) {
                    const int32_t eid = wave_bufs.h_topk_ids[size_t(r) * size_t(top_k) + size_t(tk)];
                    const float   w   = wave_bufs.h_topk_w[size_t(r) * size_t(top_k) + size_t(tk)];
                    if (eid < 0 || eid >= kBackboneExperts || w == 0.0f) continue;
                    if (eid >= b0.dev3_hlut4_begin && eid < b0.dev3_hlut4_begin + b0.dev3_hlut4_count) {
                        dev3_hlut4_pairs_buf.push_back(Mi50RoutedPair{r, eid - b0.dev3_hlut4_begin, w, 0});
                    } else if (eid >= b0.dev4_hlut4_begin && eid < b0.dev4_hlut4_begin + b0.dev4_hlut4_count) {
                        dev4_hlut4_pairs_buf.push_back(Mi50RoutedPair{r, eid - b0.dev4_hlut4_begin, w, 0});
                    } else if (shm && eid >= p150_beg && eid < p150_end) {
                        // Handled by P150A slices
                    } else if (eid >= ddr4_beg && eid < ddr4_end) {
                        ddr4_routes_buf.push_back(Dsv41Ddr4ColdRoute{r, eid - ddr4_beg, w});
                    }
                }
            }

            // Collect early P150A Slice 0 (if posted) and kick off Slice 1 (or single Slice for M_tot <= 4096)
            bool p150_s1_any = false;
            uint32_t p150_s1_seq = 0u;
            int p150_s1_beg = 0;
            int p150_s1_rows = M_tot;
            if (shm != nullptr) {
                if (p150_s0_posted) {
                    if (p150_s0_any) {
                        const auto tw0 = std::chrono::steady_clock::now();
                        dsv41_wait_p150_resp_or_throw(shm, p150_s0_seq, 15000ULL, "wave_p150_s0");
                        t_p150_w_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                        if (shm->status != 0) throw std::runtime_error("p150 wave s0 status " + std::to_string(shm->status));
                        accum_p150_dev_ms += double(shm->last_device_ns) * 1e-6;
                        std::memcpy(wave_bufs.h_p150_out_bf16, shm->y_out_bf16,
                                    size_t(p150_s0_rows) * kDim * sizeof(uint16_t));
                    }
                    p150_s1_beg = p150_s0_rows;
                    p150_s1_rows = M_tot - p150_s0_rows;
                    if (p150_s1_rows > 0) {
                        p150_s1_any = post_p150_wave_slice(p150_s1_beg, p150_s1_rows, p150_s1_seq);
                    }
                } else {
                    p150_s1_any = post_p150_wave_slice(0, M_tot, p150_s1_seq);
                }
            }

            const auto* cold_e8_layer_ptr = (ddr4_engine.active() && !ddr4_routes_buf.empty())
                                                ? ddr4_engine.e8_layer_ptr(l) : nullptr;
            const Dsv41Ddr4ColdRoute* ddr4_cpu_ptr = ddr4_routes_buf.data();
            int ddr4_cpu_cnt = int(ddr4_routes_buf.size());
            bool use_tp3_cold = false;
            for (auto& v : cold_exps_gpu) v.clear();
            if (cold_e8_layer_ptr != nullptr && cold_e8_layer_ptr->loaded) {
                if (plan_e8_cold_3root_split(
                        M_tot, std::max(1, b0.ddr4_hlut4_count), ddr4_routes_buf, cold_e8_layer_ptr,
                        allow_tp3_cold_overflow, /*is_wave_phase_b=*/true,
                        cold_exps_gpu, cold_pairs_flat, ddr4_cpu_routes_split))
                {
                    ddr4_cpu_ptr = ddr4_cpu_routes_split.data();
                    ddr4_cpu_cnt = int(ddr4_cpu_routes_split.size());
                    use_tp3_cold = (!cold_exps_gpu[0].empty() ||
                                    !cold_exps_gpu[1].empty() ||
                                    !cold_exps_gpu[2].empty());
                }
            }

            const bool dev3_work = dev3_engine.active() && (!dev3_hlut4_pairs_buf.empty() || !cold_exps_gpu[3].empty());
            const bool dev4_work = dev4_engine.active() && (!dev4_hlut4_pairs_buf.empty() || !cold_exps_gpu[4].empty());
            const bool ddr4_work = ddr4_engine.active() && (ddr4_cpu_cnt > 0);
            uint32_t d3_seq = 0u, d4_seq = 0u;

            if (dev3_work) {
                d3_seq = dev3_engine.submit_prefill_e8_wave_async(
                    l, M_tot, wave_bufs.h_x_moe_bf16, wave_bufs.h_gpu_out_f32[3],
                    dev3_hlut4_pairs_buf.data(), int(dev3_hlut4_pairs_buf.size()),
                    cold_exps_gpu[3].empty() ? nullptr : cold_e8_layer_ptr,
                    cold_exps_gpu[3].empty() ? nullptr : cold_exps_gpu[3].data(),
                    int(cold_exps_gpu[3].size()),
                    cold_exps_gpu[3].empty() ? nullptr : cold_pairs_flat.data());
            }
            if (dev4_work) {
                d4_seq = dev4_engine.submit_prefill_e8_wave_async(
                    l, M_tot, wave_bufs.h_x_moe_bf16, wave_bufs.h_gpu_out_f32[4],
                    dev4_hlut4_pairs_buf.data(), int(dev4_hlut4_pairs_buf.size()),
                    cold_exps_gpu[4].empty() ? nullptr : cold_e8_layer_ptr,
                    cold_exps_gpu[4].empty() ? nullptr : cold_exps_gpu[4].data(),
                    int(cold_exps_gpu[4].size()),
                    cold_exps_gpu[4].empty() ? nullptr : cold_pairs_flat.data());
            }
            if (ddr4_work) {
                ddr4_engine.submit_async_bf16(l, wave_bufs.h_x_moe_bf16, M_tot,
                                              ddr4_cpu_ptr, ddr4_cpu_cnt, wave_bufs.h_ddr4_out_f32);
            }
            if (use_tp3_cold && cold_e8_layer_ptr != nullptr) {
                run_tp3_e8_cold_sdma_lds_vgpr(
                    l, M_tot, /*x_is_gathered=*/true, d_wave_x_tp, d_wave_out_tp,
                    *cold_e8_layer_ptr, cold_exps_gpu, cold_pairs_flat, {false, false, false});
            }

            if (dev3_work) dev3_engine.wait_prefill_wave_done(d3_seq);
            if (dev4_work) dev4_engine.wait_prefill_wave_done(d4_seq);
            if (ddr4_work) (void)ddr4_engine.wait_done();
            if (p150_s1_any && shm != nullptr) {
                const auto tw1 = std::chrono::steady_clock::now();
                dsv41_wait_p150_resp_or_throw(shm, p150_s1_seq, 15000ULL, "wave_p150_s1");
                t_p150_w_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw1).count();
                if (shm->status != 0) throw std::runtime_error("p150 wave s1 status " + std::to_string(shm->status));
                accum_p150_dev_ms += double(shm->last_device_ns) * 1e-6;
                std::memcpy(wave_bufs.h_p150_out_bf16 + size_t(p150_s1_beg) * kDim, shm->y_out_bf16,
                            size_t(p150_s1_rows) * kDim * sizeof(uint16_t));
            }
            if (use_tp3_cold) {
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
                }
            }

            prev_dev3_work = dev3_work;
            prev_dev4_work = dev4_work;
            prev_ddr4_work = ddr4_work;
            prev_p150_work = (p150_s0_any || p150_s1_any);
            t_phase_b_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        }

        // Finalize Layer 19 Phase C + Layer 20 Compressor for all K chunks in sequential order!
        const auto tl20_0 = std::chrono::steady_clock::now();
        for (int k = 0; k < K; ++k) {
            run_phase_c_chunk(k);
            forward_layer20_compressor_only(/*h_slot=*/0, start_pos_arr[k], m_arr[k]);
        }
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
        }
        t_l20_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl20_0).count();
        const double wave_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wave0).count();
        const double wave_tps = (wave_ms > 0.0) ? (1000.0 * double(M_tot) / wave_ms) : 0.0;
        std::printf("[PREFILL-XRAY] WAVE K=%d M_tot=%d (20L enc) | wall=%.1f ms (%.1f tok/s) | phaseA=%.1f ms (attn=%.1f res=%.1f) phaseB=%.1f ms (p150w=%.1f) l20=%.1f ms\n",
                    K, M_tot, wave_ms, wave_tps, t_phase_a_ms, t_attn_ms, t_res_ms, t_phase_b_ms, t_p150_w_ms, t_l20_ms);
        std::fflush(stdout);
    }

    // Helper: Assemble a 20-layer EncoderStateBlock (1,415,040 B) when decode crosses a 128-token boundary!
    void build_pending_encoder_state_from_stage(
        int start_pos,
        int accepted_A,
        const uint32_t* accepted_tree_nodes)
    {
        const int b_cross = (start_pos + accepted_A) / kRadixBlockTokens;
        const int pos_128 = b_cross * kRadixBlockTokens;
        const int k_pre   = pos_128 - start_pos;
        if (pos_128 <= 0 || k_pre < 0 || k_pre > accepted_A) return;

        constexpr size_t kEncRingElems = kEncoderStateLayers * kEncoderStateRingRows * kEncoderStateHeadDim;
        uint16_t* ring_bf16 = reinterpret_cast<uint16_t*>(ctx[0].h_radix_stage);
        const uint16_t* step_bf16 = ring_bf16 + kEncRingElems;

        // Apply [start_pos .. pos_128) rows onto the pre-commit 20L SWA ring
        for (size_t l = 0; l < kEncoderStateLayers; ++l) {
            uint16_t* rl = ring_bf16 + l * kEncoderStateRingRows * kEncoderStateHeadDim;
            const uint16_t* sl = step_bf16 + l * size_t(kMaxTreeNodes) * kEncoderStateHeadDim;
            for (int s = 0; s < k_pre; ++s) {
                const size_t dst_r = static_cast<size_t>((start_pos + s) & (kWindowSize - 1));
                const size_t src_r = accepted_tree_nodes ? static_cast<size_t>(accepted_tree_nodes[s]) : static_cast<size_t>(s);
                std::memcpy(rl + dst_r * kEncoderStateHeadDim,
                            sl + src_r * kEncoderStateHeadDim,
                            kEncoderStateHeadDim * sizeof(uint16_t));
            }
        }

        // Gather up to 6 post-boundary DSpark slack rows [pos_128 .. start_pos + accepted_A)
        const uint32_t slack_cnt = static_cast<uint32_t>(
            std::min<int>(accepted_A - k_pre, static_cast<int>(kEncoderStateSlackRows)));
        std::vector<uint16_t> slack_buf;
        if (slack_cnt > 0u) {
            slack_buf.resize(kEncoderStateLayers * kEncoderStateSlackRows * kEncoderStateHeadDim, 0u);
            for (size_t l = 0; l < kEncoderStateLayers; ++l) {
                const uint16_t* sl = step_bf16 + l * size_t(kMaxTreeNodes) * kEncoderStateHeadDim;
                uint16_t* dl = slack_buf.data() + l * kEncoderStateSlackRows * kEncoderStateHeadDim;
                for (uint32_t r = 0u; r < slack_cnt; ++r) {
                    const size_t step_idx = static_cast<size_t>(k_pre) + r;
                    const size_t src_r = accepted_tree_nodes ? static_cast<size_t>(accepted_tree_nodes[step_idx]) : step_idx;
                    std::memcpy(dl + r * kEncoderStateHeadDim,
                                sl + src_r * kEncoderStateHeadDim,
                                kEncoderStateHeadDim * sizeof(uint16_t));
                }
            }
        }

        auto blk = std::make_shared<EncoderStateBlock>();
        blk->pos = pos_128;
        pack_encoder_state_block(
            ring_bf16,
            slack_cnt > 0u ? slack_buf.data() : nullptr,
            kEncoderStateSlackRows,
            slack_cnt,
            *blk);
        pending_enc_state = std::move(blk);
    }

    // Commit ONLY `accepted_A` (1 <= accepted_A <= M_verified) verified tokens to backbone window + r=2 state!
    void commit_verified_backbone_state(int start_pos, int M_verified, int accepted_A) {
        const int new_pos = start_pos + accepted_A;
        const bool crosses_128 = (start_pos / kRadixBlockTokens) < (new_pos / kRadixBlockTokens);
        if (crosses_128) {
            constexpr size_t kEncRingBytes = kEncoderStateLayers * kEncoderStateRingRows * kEncoderStateHeadDim * sizeof(uint16_t);
            constexpr size_t kEncStepBytes = kEncoderStateLayers * size_t(kMaxTreeNodes) * kEncoderStateHeadDim * sizeof(uint16_t);
            DSV41_HIP_CHECK(hipSetDevice(0));
            DSV41_HIP_CHECK(hipEventSynchronize(ctx[0].ev_radix_stage[0]));
            DSV41_HIP_CHECK(hipMemcpyAsync(ctx[0].h_radix_stage, ctx[0].d_win_kv_slab,
                                           kEncRingBytes, hipMemcpyDeviceToHost, ctx[0].stream));
            DSV41_HIP_CHECK(hipMemcpyAsync(ctx[0].h_radix_stage + kEncRingBytes, ctx[0].d_last_win_kv_slab,
                                           kEncStepBytes, hipMemcpyDeviceToHost, ctx[0].stream));
        }
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            for (int l = 0; l < kNumLayers; ++l) {
                write_ring_window_gpu(tp, l, c.d_last_win_kv_bf16[l], start_pos, accepted_A);
            }
            for (int s = 0; s < 4; ++s) {
                const int r_s = (s < 3) ? 2 : 1;
                const int s_beg = start_pos / r_s;
                const int s_end = (start_pos + accepted_A) / r_s;
                const int n_sl  = std::max(1, s_end - s_beg);
                launch_ik_update_aabb128(c.d_index_k_fp4[s], c.d_index_k_ue8m0[s],
                                         c.d_ik_aabb_lo[s], c.d_ik_aabb_hi[s], c.d_ik_aabb_valid[s],
                                         s_beg, n_sl, c.ik_aabb_max_pages[s], c.stream,
                                         c.d_ik_ball_center[s], c.d_ik_ball_rad[s]);
            }
            // Restore exact r=2 Compressor partial group state if A < M_verified!
            if (accepted_A < M_verified) {
                if ((new_pos & 1) == 1) {
                    // Trailing token at new_pos - 1 (= start_pos + accepted_A - 1) is EVEN and was row (accepted_A - 1)!
                    const int row_idx = accepted_A - 1;
                    for (int s = 0; s < 3; ++s) {
                        DSV41_HIP_CHECK(hipMemcpyAsync(c.d_comp_kv_state[s],
                                                       c.d_comp_kv_last[s] + size_t(row_idx) * kHeadDim,
                                                       kHeadDim * sizeof(float), hipMemcpyDeviceToDevice, c.stream));
                        DSV41_HIP_CHECK(hipMemcpyAsync(c.d_comp_score_state[s],
                                                       c.d_comp_score_last[s] + size_t(row_idx) * kHeadDim,
                                                       kHeadDim * sizeof(float), hipMemcpyDeviceToDevice, c.stream));
                    }
                }
            }
        }
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
        }
        if (crosses_128) {
            build_pending_encoder_state_from_stage(start_pos, accepted_A, nullptr);
        }
    }

    // Alias-free two-kernel GPU commit of ONLY the verified root-to-leaf path `accepted_nodes[0..accepted_A-1]`
    // across all 40 SWA rings, Global FP4/UE8M0 KV + Indexer K (slots 0..3 + DDR4 cold spill), r=2 compressor state,
    // DSpark target hidden rows [kMaxTreeNodes..kMaxTreeNodes+accepted_A-1], and CPU Engram `seq_cache_`!
    void commit_verified_tree_backbone_state(
        int start_pos,
        int accepted_A,
        const uint32_t* accepted_nodes,
        const int32_t* accepted_tokens)
    {
        if (accepted_A > 0) {
            const int b_first = start_pos / kRadixBlockTokens;
            const int b_last  = (start_pos + accepted_A - 1) / kRadixBlockTokens;
            for (int b = b_first; b <= b_last && size_t(b) < gpu_slot_radix_keys.size(); ++b) {
                gpu_slot_radix_keys[size_t(b)] = RadixKey128{};
            }
        }
        const bool crosses_128 = (start_pos / kRadixBlockTokens) < ((start_pos + accepted_A) / kRadixBlockTokens);
        if (crosses_128) {
            constexpr size_t kEncRingBytes = kEncoderStateLayers * kEncoderStateRingRows * kEncoderStateHeadDim * sizeof(uint16_t);
            constexpr size_t kEncStepBytes = kEncoderStateLayers * size_t(kMaxTreeNodes) * kEncoderStateHeadDim * sizeof(uint16_t);
            DSV41_HIP_CHECK(hipSetDevice(0));
            DSV41_HIP_CHECK(hipEventSynchronize(ctx[0].ev_radix_stage[0]));
            DSV41_HIP_CHECK(hipMemcpyAsync(ctx[0].h_radix_stage, ctx[0].d_win_kv_slab,
                                           kEncRingBytes, hipMemcpyDeviceToHost, ctx[0].stream));
            DSV41_HIP_CHECK(hipMemcpyAsync(ctx[0].h_radix_stage + kEncRingBytes, ctx[0].d_last_win_kv_slab,
                                           kEncStepBytes, hipMemcpyDeviceToHost, ctx[0].stream));
        }
        uint64_t acc_nodes_nibbles = 0ULL;
        for (int d = 0; d < accepted_A; ++d) {
            acc_nodes_nibbles |= (uint64_t(accepted_nodes[d] & 0xFu) << (4 * d));
        }
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            launch_commit_tree_win_kv_and_hidden(
                c.d_win_kv_slab, c.d_last_win_kv_slab, c.d_target_mean_bf16,
                start_pos, accepted_A, kMaxTreeNodes, acc_nodes_nibbles, c.stream);
            TreeGlobalKvCommitArgs args{};
            for (int s = 0; s < 4; ++s) {
                args.comp_fp4[s]      = c.d_comp_kv_fp4[s];
                args.comp_e4m3[s]     = c.d_comp_kv_e4m3[s];
                args.ext_comp_fp4[s]  = c.d_ext_comp_kv_fp4[s];
                args.ext_comp_e4m3[s] = c.d_ext_comp_kv_e4m3[s];
                args.idx_fp4[s]       = c.d_index_k_fp4[s];
                args.idx_ue8[s]       = c.d_index_k_ue8m0[s];
                args.hot_comp_cap[s]  = c.hot_comp_cap[s];
            }
            for (int s = 0; s < 3; ++s) {
                args.kv_state[s] = c.d_comp_kv_state[s];
                args.sc_state[s] = c.d_comp_score_state[s];
                args.kv_last[s]  = c.d_comp_kv_last[s];
                args.sc_last[s]  = c.d_comp_score_last[s];
            }
            launch_commit_tree_global_kv_and_r2(args, start_pos, accepted_A, acc_nodes_nibbles, c.stream);
            for (int s = 0; s < 4; ++s) {
                const int r_s = (s < 3) ? 2 : 1;
                const int s_beg = start_pos / r_s;
                const int s_end = (start_pos + accepted_A) / r_s;
                const int n_sl  = std::max(1, s_end - s_beg);
                launch_ik_update_aabb128(c.d_index_k_fp4[s], c.d_index_k_ue8m0[s],
                                         c.d_ik_aabb_lo[s], c.d_ik_aabb_hi[s], c.d_ik_aabb_valid[s],
                                         s_beg, n_sl, c.ik_aabb_max_pages[s], c.stream,
                                         c.d_ik_ball_center[s], c.d_ik_ball_rad[s]);
            }
        }
        engram_cpu.commit_accepted_tokens(accepted_tokens, accepted_A, start_pos);
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
        }
        if (crosses_128) {
            build_pending_encoder_state_from_stage(start_pos, accepted_A, accepted_nodes);
        }
    }

    // Fast AVX2 exact temperature + top-p Borel support filter writing IEEE FP64 target distribution (sum == 1.0)
    static void build_probs_f64_fast(
        const float* logits,
        float temperature,
        float top_p,
        double* __restrict__ p_out)
    {
        if (temperature <= 1e-5f) {
            int32_t best_id = 0;
            float best_val = logits[0];
            for (int i = 1; i < kVocabSize; ++i) {
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best_id = i;
                }
            }
            std::memset(p_out, 0, size_t(kVocabSize) * sizeof(double));
            p_out[best_id] = 1.0;
            return;
        }

        thread_local std::vector<float> probs_f32(kVocabSize);
        float* __restrict__ probs = probs_f32.data();
        const float inv_t = 1.0f / temperature;
        float max_l = logits[0];
        for (int i = 1; i < kVocabSize; ++i) {
            if (logits[i] > max_l) max_l = logits[i];
        }

        double sum_exp = 0.0;
        {
            const __m256 v_max   = _mm256_set1_ps(max_l);
            const __m256 v_inv_t = _mm256_set1_ps(inv_t);
            const __m256 v_lo    = _mm256_set1_ps(-88.0f);
            const __m256 v_hi    = _mm256_set1_ps(88.0f);
            const __m256 v_l2e   = _mm256_set1_ps(1.4426950408889634f);
            const __m256 v_c1    = _mm256_set1_ps(-0.693145751953125f);
            const __m256 v_c2    = _mm256_set1_ps(-1.428606765330187045e-6f);
            const __m256 v_p0    = _mm256_set1_ps(1.9875691500E-4f);
            const __m256 v_p1    = _mm256_set1_ps(1.3981999507E-3f);
            const __m256 v_p2    = _mm256_set1_ps(8.3334519073E-3f);
            const __m256 v_p3    = _mm256_set1_ps(4.1665795894E-2f);
            const __m256 v_p4    = _mm256_set1_ps(1.6666665459E-1f);
            const __m256 v_p5    = _mm256_set1_ps(5.0000001201E-1f);
            const __m256 v_one   = _mm256_set1_ps(1.0f);
            const __m256i v_127  = _mm256_set1_epi32(127);

            __m256d acc0 = _mm256_setzero_pd();
            __m256d acc1 = _mm256_setzero_pd();
            for (int i = 0; i < kVocabSize; i += 8) {
                const __m256 vx_raw = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(logits + i), v_max), v_inv_t);
                const __m256 mask   = _mm256_cmp_ps(vx_raw, v_lo, _CMP_GT_OQ);
                const __m256 vx     = _mm256_min_ps(_mm256_max_ps(vx_raw, v_lo), v_hi);
                const __m256 vn     = _mm256_round_ps(_mm256_mul_ps(vx, v_l2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                const __m256 vr     = _mm256_fmadd_ps(vn, v_c2, _mm256_fmadd_ps(vn, v_c1, vx));
                __m256 vy = _mm256_fmadd_ps(v_p0, vr, v_p1);
                vy = _mm256_fmadd_ps(vy, vr, v_p2);
                vy = _mm256_fmadd_ps(vy, vr, v_p3);
                vy = _mm256_fmadd_ps(vy, vr, v_p4);
                vy = _mm256_fmadd_ps(vy, vr, v_p5);
                vy = _mm256_fmadd_ps(vy, _mm256_mul_ps(vr, vr), _mm256_add_ps(vr, v_one));
                const __m256i pow2n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(vn), v_127), 23);
                const __m256 vp     = _mm256_and_ps(_mm256_mul_ps(vy, _mm256_castsi256_ps(pow2n)), mask);
                _mm256_storeu_ps(probs + i, vp);
                acc0 = _mm256_add_pd(acc0, _mm256_cvtps_pd(_mm256_castps256_ps128(vp)));
                acc1 = _mm256_add_pd(acc1, _mm256_cvtps_pd(_mm256_extractf128_ps(vp, 1)));
            }
            alignas(32) double sbuf[4];
            _mm256_store_pd(sbuf, _mm256_add_pd(acc0, acc1));
            sum_exp = (sbuf[0] + sbuf[1]) + (sbuf[2] + sbuf[3]);
        }
        const double inv_sum_f64 = 1.0 / std::max(sum_exp, 1e-30);

        if (top_p > 0.0f && top_p < 1.0f) {
            thread_local std::vector<int32_t> cand;
            cand.clear();
            double cand_mass = 0.0;
            for (int i = 0; i < kVocabSize; ++i) {
                const double p = double(probs[i]) * inv_sum_f64;
                probs[i] = float(p);
                if (p > 1e-7) {
                    cand.push_back(i);
                    cand_mass += p;
                }
            }
            if (cand_mass < double(top_p) || cand.empty()) {
                cand.resize(kVocabSize);
                std::iota(cand.begin(), cand.end(), 0);
            }
            std::sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
                return (probs[a] != probs[b]) ? (probs[a] > probs[b]) : (a < b);
            });

            double cum = 0.0;
            size_t keep_n = 0;
            for (; keep_n < cand.size(); ++keep_n) {
                cum += double(probs[cand[keep_n]]);
                if (cum >= double(top_p)) {
                    ++keep_n;
                    break;
                }
            }
            if (keep_n == 0 && !cand.empty()) {
                keep_n = 1;
                cum = double(probs[cand[0]]);
            }

            std::memset(p_out, 0, size_t(kVocabSize) * sizeof(double));
            double exact_kept = 0.0;
            for (size_t j = 0; j < keep_n; ++j) {
                exact_kept += double(probs[cand[j]]);
            }
            const double renorm = 1.0 / std::max(exact_kept, 1e-30);
            for (size_t j = 0; j < keep_n; ++j) {
                p_out[cand[j]] = double(probs[cand[j]]) * renorm;
            }
            return;
        }

        double exact_sum = 0.0;
        for (int i = 0; i < kVocabSize; ++i) {
            const double p = double(probs[i]) * inv_sum_f64;
            p_out[i] = p;
            exact_sum += p;
        }
        const double renorm = 1.0 / std::max(exact_sum, 1e-30);
        for (int i = 0; i < kVocabSize; ++i) {
            p_out[i] *= renorm;
        }
    }

    // Project captured d_target_mean_bf16 [seqlen, 5120] (tp0:L37, tp1:L38, tp2:L39) -> d_main_x_bf16 & seed MTP window!
    void update_mtp_window_from_target_hidden(int start_pos, int seqlen, int row_offset = 0) {
        if (seqlen <= 0) return;
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            const auto& m0 = c.blocks[kNumLayers];
            const uint16_t* src_mean = c.d_target_mean_bf16 + size_t(row_offset) * kDim;
            launch_act_quant_ue8m0_32(src_mean, c.d_fp8_act, c.d_fp8_scale, nullptr, seqlen, kDim, false, c.stream);
            launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, m0.d_main_proj_w, m0.d_main_proj_s, nullptr, c.d_part_f32,
                            seqlen, kDim, kDim, true, false, c.stream);
        }
        all_reduce_tp3_f32(ctx[0].d_part_f32, ctx[1].d_part_f32, ctx[2].d_part_f32,
                           ctx[0].d_sum_f32,  ctx[1].d_sum_f32,  ctx[2].d_sum_f32,
                           size_t(seqlen) * kDim);

        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            const auto& m0 = c.blocks[kNumLayers];
            launch_f32_to_bf16(c.d_sum_f32, c.d_main_x_bf16, size_t(seqlen) * kDim, c.stream);
            launch_rmsnorm_bf16(c.d_main_x_bf16, m0.d_main_norm, c.d_main_x_bf16, seqlen, kDim, kNormEps, c.stream);

            // Seed all 3 MTP blocks' window_kv_cache!
            launch_act_quant_ue8m0_32(c.d_main_x_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, seqlen, kDim, false, c.stream);
            for (int m = 0; m < kNumMtpLayers; ++m) {
                const int bid = kNumLayers + m;
                const auto& mb = c.blocks[bid];
                launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, mb.d_wkv_w, mb.d_wkv_s, c.d_kv_cur_bf16, nullptr,
                                seqlen, kHeadDim, kDim, false, false, c.stream);
                launch_rmsnorm_bf16(c.d_kv_cur_bf16, mb.d_kv_norm, c.d_kv_cur_bf16, seqlen, kHeadDim, kNormEps, c.stream);
                launch_rope_tail64_bf16(c.d_kv_cur_bf16, false, seqlen, 1, kHeadDim, start_pos, 1, false, c.stream);
                launch_act_quant_ue8m0_32(c.d_kv_cur_bf16, nullptr, nullptr, c.d_kv_cur_bf16, seqlen, kHeadDim, true, c.stream);
                write_ring_window_gpu(tp, bid, c.d_kv_cur_bf16, start_pos, seqlen);
            }
        }
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
        }
        mtp_window_seeded = true;
    }
    // Fast single-threaded exact temperature + top-p distribution & sampling over 129,280 vocab (zero OpenMP overhead!)
    static int32_t build_probs_and_sample(
        const float* logits,
        float temperature,
        float top_p,
        std::vector<float>& out_probs,
        std::mt19937_64& rng)
    {
        if (temperature <= 1e-5f) {
            int32_t best_id = 0;
            float best_val = logits[0];
            for (int i = 1; i < kVocabSize; ++i) {
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best_id = i;
                }
            }
            return best_id;
        }

        out_probs.resize(kVocabSize);
        float* __restrict__ probs = out_probs.data();
        const float inv_t = 1.0f / temperature;
        float max_l = logits[0];
        for (int i = 1; i < kVocabSize; ++i) {
            if (logits[i] > max_l) max_l = logits[i];
        }

        double sum_exp = 0.0;
        {
            const __m256 v_max   = _mm256_set1_ps(max_l);
            const __m256 v_inv_t = _mm256_set1_ps(inv_t);
            const __m256 v_lo    = _mm256_set1_ps(-88.0f);
            const __m256 v_hi    = _mm256_set1_ps(88.0f);
            const __m256 v_l2e   = _mm256_set1_ps(1.4426950408889634f);
            const __m256 v_c1    = _mm256_set1_ps(-0.693145751953125f);
            const __m256 v_c2    = _mm256_set1_ps(-1.428606765330187045e-6f);
            const __m256 v_p0    = _mm256_set1_ps(1.9875691500E-4f);
            const __m256 v_p1    = _mm256_set1_ps(1.3981999507E-3f);
            const __m256 v_p2    = _mm256_set1_ps(8.3334519073E-3f);
            const __m256 v_p3    = _mm256_set1_ps(4.1665795894E-2f);
            const __m256 v_p4    = _mm256_set1_ps(1.6666665459E-1f);
            const __m256 v_p5    = _mm256_set1_ps(5.0000001201E-1f);
            const __m256 v_one   = _mm256_set1_ps(1.0f);
            const __m256i v_127  = _mm256_set1_epi32(127);

            __m256d acc0 = _mm256_setzero_pd();
            __m256d acc1 = _mm256_setzero_pd();
            // kVocabSize = 129280 = 16160 * 8 (exact multiple of 8!)
            for (int i = 0; i < kVocabSize; i += 8) {
                const __m256 vx_raw = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(logits + i), v_max), v_inv_t);
                const __m256 mask   = _mm256_cmp_ps(vx_raw, v_lo, _CMP_GT_OQ);
                const __m256 vx     = _mm256_min_ps(_mm256_max_ps(vx_raw, v_lo), v_hi);
                const __m256 vn     = _mm256_round_ps(_mm256_mul_ps(vx, v_l2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                const __m256 vr     = _mm256_fmadd_ps(vn, v_c2, _mm256_fmadd_ps(vn, v_c1, vx));
                __m256 vy = _mm256_fmadd_ps(v_p0, vr, v_p1);
                vy = _mm256_fmadd_ps(vy, vr, v_p2);
                vy = _mm256_fmadd_ps(vy, vr, v_p3);
                vy = _mm256_fmadd_ps(vy, vr, v_p4);
                vy = _mm256_fmadd_ps(vy, vr, v_p5);
                vy = _mm256_fmadd_ps(vy, _mm256_mul_ps(vr, vr), _mm256_add_ps(vr, v_one));
                const __m256i pow2n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(vn), v_127), 23);
                const __m256 vp     = _mm256_and_ps(_mm256_mul_ps(vy, _mm256_castsi256_ps(pow2n)), mask);
                _mm256_storeu_ps(probs + i, vp);
                acc0 = _mm256_add_pd(acc0, _mm256_cvtps_pd(_mm256_castps256_ps128(vp)));
                acc1 = _mm256_add_pd(acc1, _mm256_cvtps_pd(_mm256_extractf128_ps(vp, 1)));
            }
            alignas(32) double sbuf[4];
            _mm256_store_pd(sbuf, _mm256_add_pd(acc0, acc1));
            sum_exp = (sbuf[0] + sbuf[1]) + (sbuf[2] + sbuf[3]);
        }
        const float inv_sum = float(1.0 / std::max(sum_exp, 1e-30));

        if (top_p > 0.0f && top_p < 1.0f) {
            thread_local std::vector<int32_t> cand;
            cand.clear();
            double cand_mass = 0.0;
            for (int i = 0; i < kVocabSize; ++i) {
                const float p = probs[i] * inv_sum;
                probs[i] = p;
                if (p > 1e-7f) {
                    cand.push_back(i);
                    cand_mass += double(p);
                }
            }
            if (cand_mass < double(top_p) || cand.empty()) {
                cand.resize(kVocabSize);
                std::iota(cand.begin(), cand.end(), 0);
            }
            std::sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
                return probs[a] > probs[b];
            });

            double cum = 0.0;
            size_t keep_n = 0;
            for (; keep_n < cand.size(); ++keep_n) {
                cum += double(probs[cand[keep_n]]);
                if (cum >= double(top_p)) {
                    ++keep_n;
                    break;
                }
            }
            if (keep_n == 0 && !cand.empty()) {
                keep_n = 1;
                cum = double(probs[cand[0]]);
            }

            thread_local std::vector<float> kept_vals;
            kept_vals.resize(keep_n);
            const float renorm = float(1.0 / std::max(cum, 1e-30));
            for (size_t j = 0; j < keep_n; ++j) {
                kept_vals[j] = probs[cand[j]] * renorm;
            }
            std::memset(probs, 0, size_t(kVocabSize) * sizeof(float));
            for (size_t j = 0; j < keep_n; ++j) {
                probs[cand[j]] = kept_vals[j];
            }

            std::uniform_real_distribution<float> dist(0.0f, 1.0f);
            float r = dist(rng);
            float acc = 0.0f;
            for (size_t j = 0; j < keep_n; ++j) {
                acc += kept_vals[j];
                if (r <= acc) return cand[j];
            }
            return cand[keep_n - 1];
        }

        for (int i = 0; i < kVocabSize; ++i) {
            probs[i] *= inv_sum;
        }

        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float r = dist(rng);
        float acc = 0.0f;
        int32_t last_nz = 0;
        for (int i = 0; i < kVocabSize; ++i) {
            const float p = probs[i];
            if (p > 0.0f) {
                last_nz = i;
                acc += p;
                if (r <= acc) return i;
            }
        }
        return last_nz;
    }

    static void apply_rep_penalty_span(
        float* logits,
        const std::vector<int32_t>& base_hist,
        const int32_t* extra_ptr,
        size_t extra_len,
        float penalty)
    {
        const size_t total_len = base_hist.size() + extra_len;
        if (penalty <= 1.0001f || total_len == 0u) return;
        thread_local std::vector<uint8_t> seen(kVocabSize, 0u);
        const size_t start_total = (total_len > 1024u) ? (total_len - 1024u) : 0u;
        const size_t base_start  = std::min(start_total, base_hist.size());
        const size_t extra_start = (start_total > base_hist.size()) ? (start_total - base_hist.size()) : 0u;
        for (size_t i = base_start; i < base_hist.size(); ++i) {
            const int32_t t = base_hist[i];
            if (t >= 0 && t < kVocabSize && !seen[t]) {
                seen[t] = 1u;
                logits[t] = (logits[t] > 0.0f) ? (logits[t] / penalty) : (logits[t] * penalty);
            }
        }
        for (size_t i = extra_start; i < extra_len; ++i) {
            const int32_t t = extra_ptr[i];
            if (t >= 0 && t < kVocabSize && !seen[t]) {
                seen[t] = 1u;
                logits[t] = (logits[t] > 0.0f) ? (logits[t] / penalty) : (logits[t] * penalty);
            }
        }
        for (size_t i = base_start; i < base_hist.size(); ++i) {
            const int32_t t = base_hist[i];
            if (t >= 0 && t < kVocabSize) seen[t] = 0u;
        }
        for (size_t i = extra_start; i < extra_len; ++i) {
            const int32_t t = extra_ptr[i];
            if (t >= 0 && t < kVocabSize) seen[t] = 0u;
        }
    }

    static void apply_rep_penalty_inplace(float* logits, const std::vector<int32_t>& history, float penalty) {
        apply_rep_penalty_span(logits, history, nullptr, 0u, penalty);
    }

    void run_mtp_blocks_capture_only(const int32_t* teacher_toks, int cur_pos, int stage_s) {
        constexpr int B = kDSparkBlockSize;
        int32_t draft_in[B];
        for (int j = 0; j < B; ++j) {
            draft_in[j] = (j <= stage_s) ? teacher_toks[j] : kDSparkNoiseId;
        }
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            DSV41_HIP_CHECK(hipMemcpyAsync(c.d_token_ids, draft_in, B * sizeof(int32_t), hipMemcpyHostToDevice, c.stream));
            launch_tp_embed_bf16(c.d_token_ids, c.d_embed_w, c.d_part_bf16, B, kDim, c.vocab_offset, c.vocab_rows, c.stream);
        }
        all_reduce_tp3_bf16(ctx[0].d_part_bf16, ctx[1].d_part_bf16, ctx[2].d_part_bf16,
                            ctx[0].d_x_bf16,    ctx[1].d_x_bf16,    ctx[2].d_x_bf16, size_t(B) * kDim);
        int h_slot = 0;
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            launch_hc_init(ctx[tp].d_x_bf16, ctx[tp].d_h_bf16[0], ctx[tp].d_pre_mix_f32[0], B, ctx[tp].stream);
        }
        const bool use_mtp_fuse = fused_mhc_norm;
        bool cur_attn_precomputed = false;
        for (int m = 0; m < kNumMtpLayers; ++m) {
            const int bid = kNumLayers + m;
            const int next_slot = h_slot ^ 1;
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& b = c.blocks[bid];
                launch_hc_mixes(c.d_h_bf16[h_slot], b.d_hc_attn_fn, b.d_hc_attn_scale, b.d_hc_attn_base,
                                c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                c.d_pre_mix_f32[next_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                B, kNormEps, kHcSinkhornIters, kHcEps, c.stream,
                                use_mtp_fuse ? c.hc_wg_sync_ptr() : nullptr);
                if (!cur_attn_precomputed) {
                    launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[h_slot], c.d_pre_mix_f32[h_slot], b.d_attn_norm,
                                               c.d_x_bf16, nullptr, B, kNormEps, c.stream);
                    launch_act_quant_ue8m0_32(c.d_x_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, B, kDim, false, c.stream);
                }
                launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_wqkv_w, b.d_wqkv_s, c.d_qkv_bf16, nullptr,
                                B, kQkvConcatRows, kDim, false, false, c.stream);
                launch_split_qkv_norm_rope_quant(c.d_qkv_bf16, b.d_q_norm, b.d_kv_norm, false,
                                                 c.d_qr_bf16, c.d_kv_cur_bf16, B, cur_pos, kNormEps, c.stream);
                launch_act_quant_ue8m0_32(c.d_qr_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, B, kQLoraRank, false, c.stream);
                launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_wq_b_w, b.d_wq_b_s, c.d_q_bf16, nullptr,
                                B, b.h_cnt * kHeadDim, kQLoraRank, false, false, c.stream);
                launch_rope_tail64_bf16(c.d_q_bf16, false, B, b.h_cnt, kHeadDim, cur_pos, 1, false, c.stream);
                launch_sparse_attn(c.d_q_bf16, b.d_attn_sink, c.d_win_kv[bid], c.d_kv_cur_bf16,
                                   cur_pos, 0, true, nullptr, nullptr, nullptr, 0, nullptr,
                                   c.d_o_bf16, B, b.h_cnt, c.stream);
                if (use_mtp_fuse) {
                    launch_inv_rope_tail64_quant_ue8m0_32(
                        c.d_o_bf16, c.d_fp8_act, c.d_fp8_scale, false, B, b.h_cnt, cur_pos, c.stream);
                } else {
                    launch_rope_tail64_bf16(c.d_o_bf16, false, B, b.h_cnt, kHeadDim, cur_pos, 1, true, c.stream);
                    launch_act_quant_ue8m0_32(c.d_o_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, B, b.g_cnt * 4096, false, c.stream);
                }
                launch_fp8_grouped_wo_a(c.d_fp8_act, c.d_fp8_scale, b.d_wo_a_w, b.d_wo_a_s, c.d_wo_mid_bf16, B, b.g_cnt, c.stream);
                launch_act_quant_ue8m0_32(c.d_wo_mid_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, B, b.g_cnt * kOLoraRank, false, c.stream);
                launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_wo_b_w, b.d_wo_b_s, nullptr, c.d_part_f32,
                                B, kDim, b.g_cnt * kOLoraRank, true, false, c.stream);
            }
            if (use_mtp_fuse) {
                all_reduce_tp3_f32_mhc_fused(
                    ctx[0].d_part_f32, ctx[1].d_part_f32, ctx[2].d_part_f32,
                    nullptr, nullptr, nullptr, h_slot, next_slot, B,
                    ctx[0].blocks[bid].d_ffn_norm, ctx[1].blocks[bid].d_ffn_norm, ctx[2].blocks[bid].d_ffn_norm,
                    /*emit_fp8=*/true, /*signs_block_id=*/bid, /*emit_tp0_raw_sub=*/false, /*emit_tp0_rot_bf16=*/false);
                const bool has_next_mtp = (m + 1 < kNumMtpLayers);
                forward_block_moe(
                    bid, B, next_slot, h_slot, false,
                    /*x_and_fp8_and_wht_precomputed=*/true,
                    /*deferred_hc_ffn_block=*/bid,
                    has_next_mtp ? ctx[0].blocks[bid + 1].d_attn_norm : nullptr,
                    has_next_mtp ? ctx[1].blocks[bid + 1].d_attn_norm : nullptr,
                    has_next_mtp ? ctx[2].blocks[bid + 1].d_attn_norm : nullptr,
                    /*next_emit_fp8=*/has_next_mtp, /*next_emit_tp0_raw_sub=*/false);
                cur_attn_precomputed = has_next_mtp;
            } else {
                all_reduce_tp3_f32_hc_post(ctx[0].d_part_f32, ctx[1].d_part_f32, ctx[2].d_part_f32,
                                           nullptr, nullptr, nullptr, h_slot, next_slot, B);
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& b = c.blocks[bid];
                    launch_hc_mixes(c.d_h_bf16[next_slot], b.d_hc_ffn_fn, b.d_hc_ffn_scale, b.d_hc_ffn_base,
                                    c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                    c.d_pre_mix_f32[h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                    B, kNormEps, kHcSinkhornIters, kHcEps, c.stream);
                    launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[next_slot], c.d_pre_mix_f32[next_slot], b.d_ffn_norm,
                                               c.d_x_bf16, nullptr, B, kNormEps, c.stream,
                                               e8_rans4_moe_layers_all ? nullptr : b.d_signs_h,
                                               e8_rans4_moe_layers_all ? nullptr : c.d_x_rot_f16, nullptr);
                }
                forward_block_moe(bid, B, next_slot, h_slot);
            }
        }
    }

    void run_rarebal_capture_mm_span(
        const std::vector<int32_t>& raw_ids,
        const std::vector<Dsv41ImageSource>& images)
    {
        if (!rarebal_collector || raw_ids.empty()) return;
        std::vector<int32_t> exp_ids;
        std::vector<uint8_t> img_mask;
        std::vector<Dsv41PreparedImage> prep_imgs;
        if (!images.empty() && vit_engine.ready()) {
            expand_deepseek_vl_prompt(raw_ids, images, exp_ids, img_mask, prep_imgs);
            for (auto& img : prep_imgs) {
                if (img.span_len > 0 && img.merged_bf16.empty()) {
                    (void)vit_engine.encode_prepared_image(img);
                }
            }
        } else {
            exp_ids.reserve(raw_ids.size());
            for (int32_t t : raw_ids) {
                if (t != kDsv41ImageTokenId) exp_ids.push_back(t);
            }
        }
        const int P_mm = static_cast<int>(exp_ids.size());
        if (P_mm < 16) return;
        clear_gpu_kv_state();
        std::fill(gpu_slot_radix_keys.begin(), gpu_slot_radix_keys.end(), RadixKey128{});
        int rel_pos = 0;
        for (int gpos = 0; gpos + 16 <= P_mm; ) {
            const int chunk_m = std::min(256, ((P_mm - gpos) / 2) * 2);
            if (chunk_m < 16) break;
            if (rel_pos + chunk_m > 4096) {
                clear_gpu_kv_state();
                std::fill(gpu_slot_radix_keys.begin(), gpu_slot_radix_keys.end(), RadixKey128{});
                rel_pos = 0;
            }
            rarebal_collector->set_batch_tokens(exp_ids.data() + gpos, chunk_m);
            forward_backbone_chunk(
                exp_ids.data() + gpos, rel_pos, chunk_m, false, 0, true, true, 0, false,
                {}, 0ULL, 0ULL, nullptr, nullptr,
                img_mask.empty() ? nullptr : (img_mask.data() + gpos),
                prep_imgs.empty() ? nullptr : &prep_imgs);
            if (rarebal_collector->pass0_only || (rarebal_collector->block_need_mask & (7ULL << 40)) != 0ULL) {
                int prev_seeded = 0;
                for (int off = 4; off + 5 < chunk_m; off += 2) {
                    const int seed_n = (off + 1) - prev_seeded;
                    update_mtp_window_from_target_hidden(rel_pos + prev_seeded, seed_n, prev_seeded);
                    prev_seeded = off + 1;
                    rarebal_collector->set_batch_tokens(exp_ids.data() + gpos + off + 1, 5);
                    const int stage_s = ((gpos + off) >> 1) & 3;
                    run_mtp_blocks_capture_only(&exp_ids[size_t(gpos + off)], rel_pos + off, stage_s);
                }
                if (prev_seeded < chunk_m) {
                    update_mtp_window_from_target_hidden(rel_pos + prev_seeded, chunk_m - prev_seeded, prev_seeded);
                }
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
                }
            }
            rel_pos += chunk_m;
            gpos += chunk_m;
        }
    }

    void run_rarebal_capture_on_prompt(const std::vector<int32_t>& prompt_ids, const ProgressCallback& on_progress) {
        if (!rarebal_collector || rarebal_collector->targets_satisfied() || prompt_ids.size() < 1024u) return;
        const int P = static_cast<int>(prompt_ids.size());
        auto reset_kv = [&]() {
            clear_gpu_kv_state();
            std::fill(gpu_slot_radix_keys.begin(), gpu_slot_radix_keys.end(), RadixKey128{});
        };
        auto run_span = [&](int span_begin, int span_end, bool check_done) {
            reset_kv();
            int rel_pos = 0;
            int next_log_pos = span_begin + 32768;
            for (int gpos = span_begin; gpos + 16 <= span_end; ) {
                if (check_done && rarebal_collector->targets_satisfied()) break;
                const int chunk_m = std::min(512, ((span_end - gpos) / 2) * 2);
                if (chunk_m < 16) break;
                if (rel_pos + chunk_m > 4096) { reset_kv(); rel_pos = 0; }

                rarebal_collector->set_batch_tokens(prompt_ids.data() + gpos, chunk_m);
                forward_backbone_chunk(prompt_ids.data() + gpos, rel_pos, chunk_m, false, 0, true, true, 0, false);

                if (rarebal_collector->pass0_only || (rarebal_collector->block_need_mask & (7ULL << 40)) != 0ULL) {
                    int prev_seeded = 0;
                    for (int off = 4; off + 5 < chunk_m; off += 2) {
                        const int seed_n = (off + 1) - prev_seeded;
                        update_mtp_window_from_target_hidden(rel_pos + prev_seeded, seed_n, prev_seeded);
                        prev_seeded = off + 1;
                        rarebal_collector->set_batch_tokens(prompt_ids.data() + gpos + off + 1, 5);
                        const int stage_s = ((gpos + off) >> 1) & 3;
                        run_mtp_blocks_capture_only(&prompt_ids[size_t(gpos + off)], rel_pos + off, stage_s);
                    }
                    if (prev_seeded < chunk_m) {
                        update_mtp_window_from_target_hidden(rel_pos + prev_seeded, chunk_m - prev_seeded, prev_seeded);
                    }
                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
                    }
                }
                rel_pos += chunk_m;
                gpos += chunk_m;
                if (check_done && gpos >= next_log_pos) {
                    int m_ok = 0, p_ok = 0, mtp_ok = 0;
                    (void)rarebal_collector->targets_satisfied(&m_ok, &p_ok, &mtp_ok);
                    std::printf("[RAREBAL_CAL] Capture %d / %d toks | ready(>=10752): new_main=%d (p150_l1_new=%d/%zu) new_mtp=%d (new_total=%d, +778_w84=%d)\n",
                                gpos, span_end, m_ok, p_ok, rarebal_collector->pinned_p150_pairs.size(), mtp_ok,
                                m_ok + mtp_ok, m_ok + mtp_ok + 778);
                    std::fflush(stdout);
                    next_log_pos = gpos + 32768;
                }
                if (on_progress) {
                    Dsv41ProgressUpdate upd{};
                    upd.phase = Dsv41ProgressPhase::PrefillChunk;
                    upd.prompt_tokens = P;
                    if (!on_progress(upd)) break;
                }
            }
        };

        if (!rarebal_collector->candidates_locked) {
            rarebal_collector->active = true;
            rarebal_collector->pass0_only = true;
            for (const auto& mm : pending_mm_captures) {
                run_rarebal_capture_mm_span(mm.raw_prompt_ids, mm.images);
            }
            if (P >= 65536) {
                for (int q = 0; q < 8; ++q) {
                    const int s0 = static_cast<int>((int64_t(q) * int64_t(P)) / 8LL);
                    run_span(s0, std::min(P, s0 + 2048), false);
                }
            } else if (P >= 8192) {
                run_span(P / 4, P / 4 + 2048, false);
                run_span((3 * P) / 4 - 2048, (3 * P) / 4, false);
            } else {
                run_span(0, std::min(P, 4096), false);
            }
            rarebal_collector->lock_candidates();
            for (auto& r : rarebal_collector->router_hits) r.fill(0ULL);
            rarebal_collector->total_rows_seen.fill(0ULL);
        }

        rarebal_collector->active = true;
        rarebal_collector->pass0_only = false;
        if (!pending_mm_captures.empty()) {
            for (const auto& mm : pending_mm_captures) {
                run_rarebal_capture_mm_span(mm.raw_prompt_ids, mm.images);
            }
            pending_mm_captures.clear();
        }
        run_span(0, P, true);
        rarebal_collector->active = false;
        rarebal_collector->flush_to_disk();
        reset_kv();
    }

    static constexpr uint64_t pack_pool_slots(
        int s0, int s1 = 0, int s2 = 0, int s3 = 0,
        int s4 = 0, int s5 = 0, int s6 = 0, int s7 = 0) noexcept {
        return (uint64_t(s0 & 0xFF)) |
               (uint64_t(s1 & 0xFF) << 8) |
               (uint64_t(s2 & 0xFF) << 16) |
               (uint64_t(s3 & 0xFF) << 24) |
               (uint64_t(s4 & 0xFF) << 32) |
               (uint64_t(s5 & 0xFF) << 40) |
               (uint64_t(s6 & 0xFF) << 48) |
               (uint64_t(s7 & 0xFF) << 56);
    }

    // Run 3-stage DSpark draft blocks (mtp_0..2) from `anchor_token` at `cur_pos` (zero staging, zero MoE host sync!),
    // with confidence-gated single-pass ConfidenceHead Dynamic M=8 (`DeepSelect8`), static M=8, or DeepSelect top-15 M=16 causal-tree expansion!
    int forward_dspark_draft(
        int32_t anchor_token,
        int cur_pos,
        float temperature,
        float top_p,
        float rep_penalty,
        std::mt19937_64& rng,
        std::array<int32_t, kDSparkBlockSize>& out_drafts,
        int target_tree_nodes = 0,
        int rem_budget = 0,
        int* out_used_tree_nodes = nullptr,
        std::array<int32_t, kMaxTreeNodes>* out_tree_tokens = nullptr,
        Dsv41DeepSelectPlan16* out_tree16_plan = nullptr,
        Dsv41DeepSelectPlan8* out_tree8_plan = nullptr)
    {
        if (out_used_tree_nodes) *out_used_tree_nodes = 0;
        constexpr int B = kDSparkBlockSize;  // 5
        int32_t draft_in[B] = {anchor_token, kDSparkNoiseId, kDSparkNoiseId, kDSparkNoiseId, kDSparkNoiseId};

        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            DSV41_HIP_CHECK(hipMemcpyAsync(c.d_token_ids, draft_in, B * sizeof(int32_t),
                                           hipMemcpyHostToDevice, c.stream));
            launch_tp_embed_bf16(c.d_token_ids, c.d_embed_w, c.d_part_bf16,
                                 B, kDim, c.vocab_offset, c.vocab_rows, c.stream);
        }
        all_reduce_tp3_bf16(ctx[0].d_part_bf16, ctx[1].d_part_bf16, ctx[2].d_part_bf16,
                            ctx[0].d_x_bf16,    ctx[1].d_x_bf16,    ctx[2].d_x_bf16,
                            size_t(B) * kDim);

        int h_slot = 0;
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            launch_hc_init(ctx[tp].d_x_bf16, ctx[tp].d_h_bf16[0], ctx[tp].d_pre_mix_f32[0], B, ctx[tp].stream);
        }

        // Run mtp_0, mtp_1, mtp_2 (blocks 40, 41, 42) entirely on GPU!
        const bool use_mtp_mhc_fuse = fused_mhc_norm;
        bool cur_mtp_attn_precomputed = false;
        bool mtp_final_norm_precomputed = false;
        for (int m = 0; m < kNumMtpLayers; ++m) {
            const int bid = kNumLayers + m;
            const int next_slot = h_slot ^ 1;

            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& b = c.blocks[bid];
                launch_hc_mixes(c.d_h_bf16[h_slot], b.d_hc_attn_fn, b.d_hc_attn_scale, b.d_hc_attn_base,
                                c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                c.d_pre_mix_f32[next_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                B, kNormEps, kHcSinkhornIters, kHcEps, c.stream,
                                use_mtp_mhc_fuse ? c.hc_wg_sync_ptr() : nullptr);
                if (!cur_mtp_attn_precomputed) {
                    launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[h_slot], c.d_pre_mix_f32[h_slot], b.d_attn_norm,
                                               c.d_x_bf16, nullptr, B, kNormEps, c.stream);
                    launch_act_quant_ue8m0_32(c.d_x_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, B, kDim, false, c.stream);
                }

                // Fused [wq_a; wkv] + split_qkv_norm_rope_quant + zero-staging bidirectional DSparkAttention!
                launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_wqkv_w, b.d_wqkv_s, c.d_qkv_bf16, nullptr,
                                B, kQkvConcatRows, kDim, false, false, c.stream);
                launch_split_qkv_norm_rope_quant(c.d_qkv_bf16, b.d_q_norm, b.d_kv_norm, false,
                                                 c.d_qr_bf16, c.d_kv_cur_bf16, B, cur_pos, kNormEps, c.stream);

                launch_act_quant_ue8m0_32(c.d_qr_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, B, kQLoraRank, false, c.stream);
                launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_wq_b_w, b.d_wq_b_s, c.d_q_bf16, nullptr,
                                B, b.h_cnt * kHeadDim, kQLoraRank, false, false, c.stream);
                launch_rope_tail64_bf16(c.d_q_bf16, false, B, b.h_cnt, kHeadDim, cur_pos, 1, false, c.stream);

                launch_sparse_attn(c.d_q_bf16, b.d_attn_sink,
                                   c.d_win_kv[bid], c.d_kv_cur_bf16,
                                   cur_pos, 0, true,
                                   nullptr, nullptr, nullptr, 0,
                                   nullptr,
                                   c.d_o_bf16, B, b.h_cnt, c.stream);
                if (use_mtp_mhc_fuse) {
                    launch_inv_rope_tail64_quant_ue8m0_32(
                        c.d_o_bf16, c.d_fp8_act, c.d_fp8_scale, false, B, b.h_cnt, cur_pos, c.stream);
                } else {
                    launch_rope_tail64_bf16(c.d_o_bf16, false, B, b.h_cnt, kHeadDim, cur_pos, 1, true, c.stream);
                    launch_act_quant_ue8m0_32(c.d_o_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, B, b.g_cnt * 4096, false, c.stream);
                }
                launch_fp8_grouped_wo_a(c.d_fp8_act, c.d_fp8_scale, b.d_wo_a_w, b.d_wo_a_s, c.d_wo_mid_bf16, B, b.g_cnt, c.stream);
                launch_act_quant_ue8m0_32(c.d_wo_mid_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, B, b.g_cnt * kOLoraRank, false, c.stream);
                launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_wo_b_w, b.d_wo_b_s, nullptr, c.d_part_f32,
                                B, kDim, b.g_cnt * kOLoraRank, true, false, c.stream);
            }

            if (use_mtp_mhc_fuse) {
                all_reduce_tp3_f32_mhc_fused(
                    ctx[0].d_part_f32, ctx[1].d_part_f32, ctx[2].d_part_f32,
                    nullptr, nullptr, nullptr, h_slot, next_slot, B,
                    ctx[0].blocks[bid].d_ffn_norm, ctx[1].blocks[bid].d_ffn_norm, ctx[2].blocks[bid].d_ffn_norm,
                    /*emit_fp8=*/true, /*signs_block_id=*/bid, /*emit_tp0_raw_sub=*/false, /*emit_tp0_rot_bf16=*/false);
                if (m + 1 < kNumMtpLayers) {
                    forward_block_moe(
                        bid, B, next_slot, h_slot, false,
                        /*x_and_fp8_and_wht_precomputed=*/true,
                        /*deferred_hc_ffn_block=*/bid,
                        ctx[0].blocks[bid + 1].d_attn_norm,
                        ctx[1].blocks[bid + 1].d_attn_norm,
                        ctx[2].blocks[bid + 1].d_attn_norm,
                        /*next_emit_fp8=*/true, /*next_emit_tp0_raw_sub=*/false);
                    cur_mtp_attn_precomputed = true;
                } else {
                    forward_block_moe(
                        bid, B, next_slot, h_slot, false,
                        /*x_and_fp8_and_wht_precomputed=*/true,
                        /*deferred_hc_ffn_block=*/bid,
                        ctx[0].blocks[bid].d_mtp_final_norm,
                        ctx[1].blocks[bid].d_mtp_final_norm,
                        ctx[2].blocks[bid].d_mtp_final_norm,
                        /*next_emit_fp8=*/false, /*next_emit_tp0_raw_sub=*/true);
                    mtp_final_norm_precomputed = true;
                }
            } else {
                all_reduce_tp3_f32_hc_post(ctx[0].d_part_f32, ctx[1].d_part_f32, ctx[2].d_part_f32,
                                           nullptr, nullptr, nullptr, h_slot, next_slot, B);

                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& b = c.blocks[bid];
                    launch_hc_mixes(c.d_h_bf16[next_slot], b.d_hc_ffn_fn, b.d_hc_ffn_scale, b.d_hc_ffn_base,
                                    c.d_hc_rsqrt_f32, c.d_hc_mixes_f32,
                                    c.d_pre_mix_f32[h_slot], c.d_post_mix_f32, c.d_comb_mix_f32,
                                    B, kNormEps, kHcSinkhornIters, kHcEps, c.stream);
                    launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[next_slot], c.d_pre_mix_f32[next_slot], b.d_ffn_norm,
                                               c.d_x_bf16, nullptr, B, kNormEps, c.stream,
                                               e8_rans4_moe_layers_all ? nullptr : b.d_signs_h,
                                               e8_rans4_moe_layers_all ? nullptr : c.d_x_rot_f16, nullptr);
                }

                forward_block_moe(bid, B, next_slot, h_slot);
            }
        }

        // Base MTP head logits [5, vocab_rows] on GPU (saves raw hc_pre in tp=0 d_sub_bf16 for ConfidenceHead
        // and preserves unmutated rows [1..2] or [1..4] at offset +8*vocab_rows for M=8 / M=16 causal-tree top-B!)
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            const auto& m2 = c.blocks[kNumLayers + 2];
            if (!mtp_final_norm_precomputed) {
                launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[h_slot], c.d_pre_mix_f32[h_slot], m2.d_mtp_final_norm,
                                           c.d_x_bf16, (tp == 0) ? c.d_sub_bf16 : nullptr, B, kNormEps, c.stream);
            }
            launch_bf16_gemm(c.d_x_bf16, c.d_head_w, nullptr, c.d_logits_part_f32,
                             B, c.vocab_rows, kDim, true, c.stream);
            if (tp == 0 && e8_rans4_active && e8_rans4_head_gpu.active) {
                launch_e8_rans4_head_gemv(e8_rans4_head_gpu, c.d_x_bf16, c.d_logits_part_f32,
                                          uint32_t(B), uint32_t(c.vocab_rows), c.stream);
                e8_rans4_live_calls.fetch_add(1ULL, std::memory_order_relaxed);
            }
            if (target_tree_nodes >= 8 && rem_budget >= 4) {
                const size_t save_rows = (!tree_static_m8 || target_tree_nodes == 16) ? 4u : 2u;
                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_logits_part_f32 + 8u * size_t(c.vocab_rows),
                                               c.d_logits_part_f32 + 1u * size_t(c.vocab_rows),
                                               save_rows * size_t(c.vocab_rows) * sizeof(float),
                                               hipMemcpyDeviceToDevice, c.stream));
            }
        }

        // GPU-Resident 5-step DSparkMarkovHead + Sliding-1024 RepPenalty + Borel Two-Tier Top-p/Greedy Sampler + GPU ConfidenceHead
        // Collapses 19 CPU-GPU syncs -> 1 single stream sync and 5.17 MB D2H -> 0/20 B D2H (0 B extra HBM2)!
        const uint64_t dseq = ++dspark_sample_seq;
        DsparkGpuSampleSlot* ctrl = h_dspark_ctrl;
        ctrl->call_seq = dseq;
        ctrl->anchor_token = anchor_token;
        const int R_hist = static_cast<int>(std::min<size_t>(1024u, cached_tokens.size()));
        ctrl->recent_len = R_hist;
        if (R_hist > 0) {
            std::memcpy(ctrl->recent_hist,
                        cached_tokens.data() + (cached_tokens.size() - size_t(R_hist)),
                        size_t(R_hist) * sizeof(int32_t));
        }
        ctrl->rep_penalty = rep_penalty;
        ctrl->temperature = temperature;
        ctrl->top_p = top_p;
        {
            std::mt19937_64 rng_tmp = rng;
            std::uniform_real_distribution<float> dist(0.0f, 1.0f);
            for (int i = 0; i < B; ++i) {
                ctrl->u_rand[i] = (temperature > 1e-5f) ? dist(rng_tmp) : 0.0f;
                ctrl->out_drafts[i] = -1;
                ctrl->out_q_selected[i] = 0.0f;
                ctrl->kept_cnt[i] = 0u;
            }
        }
        ctrl->out_drafted_cnt = 0;
        ctrl->out_fallback_step = -1;
        ctrl->out_root_top1_prob = -1.0f;
        std::atomic_thread_fence(std::memory_order_release);

        for (int i = 0; i < B; ++i) {
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                const auto& m2 = c.blocks[kNumLayers + 2];
                uint16_t* emb_dst = c.d_markov_sum_bf16 + size_t(i) * kMarkovRank;
                launch_dspark_prepare_markov_emb(
                    ctrl, h_markov_embed_mapped, emb_dst,
                    dseq, i, Dsv41SpecialTokens::kEos, c.stream);
                launch_bf16_gemm(emb_dst, m2.d_markov_head_w,
                                 nullptr, c.d_markov_logits_f32,
                                 1, c.vocab_rows, kMarkovRank, true, c.stream);
                launch_dspark_step_sample_tp3(
                    ctrl,
                    c.d_logits_part_f32 + size_t(i) * size_t(c.vocab_rows),
                    c.d_markov_logits_f32,
                    dseq, i, tp, c.vocab_offset, c.vocab_rows,
                    Dsv41SpecialTokens::kEos, c.stream);
            }
        }

        // Enqueue ConfidenceHead on tp=0 before the single stream sync!
        {
            DSV41_HIP_CHECK(hipSetDevice(0));
            auto& c0 = ctx[0];
            const auto& m2_0 = c0.blocks[kNumLayers + 2];
            if (fused_dspark_epilogue) {
                launch_dspark_fused_conf_head_proj(
                    ctrl, c0.d_sub_bf16, c0.d_markov_sum_bf16, m2_0.d_conf_proj_w, B, c0.stream);
            } else {
                launch_dspark_pack_conf_in(ctrl, c0.d_sub_bf16, c0.d_markov_sum_bf16, c0.d_conf_in_bf16, c0.stream);
                launch_bf16_gemm(c0.d_conf_in_bf16, m2_0.d_conf_proj_w, nullptr, c0.d_conf_out_f32,
                                 B, 1, kDim + kMarkovRank, true, c0.stream);
                DSV41_HIP_CHECK(hipMemcpyAsync(ctrl->out_conf_logits, c0.d_conf_out_f32,
                                               B * sizeof(float), hipMemcpyDeviceToHost, c0.stream));
            }
            DSV41_HIP_CHECK(hipSetDevice(1));
            (void)hipStreamQuery(ctx[1].stream);
            DSV41_HIP_CHECK(hipSetDevice(2));
            (void)hipStreamQuery(ctx[2].stream);
            DSV41_HIP_CHECK(hipSetDevice(0));
            DSV41_HIP_CHECK(hipStreamSynchronize(c0.stream));
        }

        int drafted_cnt = 0;
        const int fb_step = ctrl->out_fallback_step;
        if (fb_step < 0) {
            const float p_root_top1 = (ctrl->out_root_top1_prob >= 0.0f)
                ? ctrl->out_root_top1_prob
                : (1.0f / (1.0f + std::exp(-ctrl->out_conf_logits[0])));
            const bool fixed_t16 = (tree_width_mode == Dsv41TreeWidthMode::Fixed16);
            const float t16_conf_thresh = fixed_t16 ? 0.85f : 0.65f;
            const bool run_t16 = (target_tree_nodes == 16 && rem_budget >= 6 &&
                                  (fixed_t16 || cur_pos < tree16_max_context) &&
                                  p_root_top1 < t16_conf_thresh);
            const bool run_t8  = !run_t16 && (target_tree_nodes >= 8 && rem_budget >= 4 &&
                                              p_root_top1 < dspark_tree8_conf_thresh);
            if ((run_t16 || run_t8) && out_used_tree_nodes && out_tree_tokens &&
                ctrl->out_drafts[0] != Dsv41SpecialTokens::kEos)
            {
                ctrl->tree_tokens[0] = anchor_token;
                ctrl->tree_probs[0] = 1.0f;
                for (int u = 1; u < kDsparkPoolMaxNodes; ++u) {
                    ctrl->tree_tokens[u] = -1;
                    ctrl->tree_probs[u] = 0.0f;
                }
                std::atomic_thread_fence(std::memory_order_release);
                if (run_t16) {
                    // Wave 8.2D DeepSelect 29-node (28-candidate) depth-5 draft pool across 3x MI50 (1 single stream sync, 0 B extra HBM2/L1)
                    DsparkTreeStageBatchArgs t16_b1{};
                    t16_b1.anc_slots_bytes[0] = pack_pool_slots(1); t16_b1.tree_stage[0] = 1; t16_b1.out_slot[0] = 5;  t16_b1.B_out[0] = 4; t16_b1.anc_cnt[0] = 1; t16_b1.markov_row_idx[0] = 0;
                    t16_b1.anc_slots_bytes[1] = pack_pool_slots(2); t16_b1.tree_stage[1] = 2; t16_b1.out_slot[1] = 9;  t16_b1.B_out[1] = 3; t16_b1.anc_cnt[1] = 1; t16_b1.markov_row_idx[1] = 1;
                    t16_b1.anc_slots_bytes[2] = pack_pool_slots(3); t16_b1.tree_stage[2] = 3; t16_b1.out_slot[2] = 12; t16_b1.B_out[2] = 2; t16_b1.anc_cnt[2] = 1; t16_b1.markov_row_idx[2] = 2;
                    t16_b1.anc_slots_bytes[3] = pack_pool_slots(4); t16_b1.tree_stage[3] = 4; t16_b1.out_slot[3] = 14; t16_b1.B_out[3] = 2; t16_b1.anc_cnt[3] = 1; t16_b1.markov_row_idx[3] = 3;

                    DsparkTreeStageBatchArgs t16_b2{};
                    t16_b2.anc_slots_bytes[0] = pack_pool_slots(1, 5);  t16_b2.tree_stage[0] = 5; t16_b2.out_slot[0] = 16; t16_b2.B_out[0] = 3; t16_b2.anc_cnt[0] = 2; t16_b2.markov_row_idx[0] = 0;
                    t16_b2.anc_slots_bytes[1] = pack_pool_slots(1, 6);  t16_b2.tree_stage[1] = 6; t16_b2.out_slot[1] = 19; t16_b2.B_out[1] = 2; t16_b2.anc_cnt[1] = 2; t16_b2.markov_row_idx[1] = 1;
                    t16_b2.anc_slots_bytes[2] = pack_pool_slots(2, 9);  t16_b2.tree_stage[2] = 7; t16_b2.out_slot[2] = 21; t16_b2.B_out[2] = 2; t16_b2.anc_cnt[2] = 2; t16_b2.markov_row_idx[2] = 2;
                    t16_b2.anc_slots_bytes[3] = pack_pool_slots(2, 10); t16_b2.tree_stage[3] = 8; t16_b2.out_slot[3] = 23; t16_b2.B_out[3] = 1; t16_b2.anc_cnt[3] = 2; t16_b2.markov_row_idx[3] = 3;
                    t16_b2.anc_slots_bytes[4] = pack_pool_slots(3, 12); t16_b2.tree_stage[4] = 9; t16_b2.out_slot[4] = 24; t16_b2.B_out[4] = 1; t16_b2.anc_cnt[4] = 2; t16_b2.markov_row_idx[4] = 4;

                    DsparkTreeStageBatchArgs t16_b3{};
                    t16_b3.anc_slots_bytes[0] = pack_pool_slots(1, 5, 16); t16_b3.tree_stage[0] = 10; t16_b3.out_slot[0] = 25; t16_b3.B_out[0] = 2; t16_b3.anc_cnt[0] = 3; t16_b3.markov_row_idx[0] = 0;
                    t16_b3.anc_slots_bytes[1] = pack_pool_slots(2, 9, 21); t16_b3.tree_stage[1] = 11; t16_b3.out_slot[1] = 27; t16_b3.B_out[1] = 1; t16_b3.anc_cnt[1] = 3; t16_b3.markov_row_idx[1] = 1;

                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        const auto& m2 = c.blocks[kNumLayers + 2];
                        const size_t vr = size_t(c.vocab_rows);

                        // Stage 0: root top-4 {1, 2, 3, 4}
                        launch_dspark_tree_topk_tp3(
                            ctrl, c.d_logits_part_f32, nullptr,
                            dseq, 0, 1, 4, 0ULL, 0, tp, c.vocab_offset, c.vocab_rows, c.stream);

                        // Markov Batch 1 (M=4) for {1, 2, 3, 4} -> Stages 1..4 (depth 2: {5..15})
                        uint16_t* emb_b1 = c.d_markov_sum_bf16 + 8u * kMarkovRank;
                        launch_dspark_prepare_tree_markov_emb(
                            ctrl, h_markov_embed_mapped, emb_b1, dseq, 1u << 0,
                            pack_pool_slots(1, 2, 3, 4), 4, c.stream);
                        launch_bf16_gemm(emb_b1, m2.d_markov_head_w,
                                         nullptr, c.d_markov_logits_f32,
                                         4, c.vocab_rows, kMarkovRank, true, c.stream);
                        if (fused_dspark_epilogue) {
                            launch_dspark_tree_topk_batch_tp3(
                                ctrl, c.d_logits_part_f32 + 8u * vr, c.d_markov_logits_f32,
                                dseq, t16_b1, 4, tp, c.vocab_offset, c.vocab_rows, c.stream);
                        } else {
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 8u * vr, c.d_markov_logits_f32 + 0u * vr,
                                dseq, 1, 5, 4, pack_pool_slots(1), 1, tp, c.vocab_offset, c.vocab_rows, c.stream);
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 8u * vr, c.d_markov_logits_f32 + 1u * vr,
                                dseq, 2, 9, 3, pack_pool_slots(2), 1, tp, c.vocab_offset, c.vocab_rows, c.stream);
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 8u * vr, c.d_markov_logits_f32 + 2u * vr,
                                dseq, 3, 12, 2, pack_pool_slots(3), 1, tp, c.vocab_offset, c.vocab_rows, c.stream);
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 8u * vr, c.d_markov_logits_f32 + 3u * vr,
                                dseq, 4, 14, 2, pack_pool_slots(4), 1, tp, c.vocab_offset, c.vocab_rows, c.stream);
                        }

                        // Markov Batch 2 (M=5) for {5, 6, 9, 10, 12} -> Stages 5..9 (depth 3: {16..24})
                        uint16_t* emb_b2 = c.d_markov_sum_bf16 + 12u * kMarkovRank;
                        launch_dspark_prepare_tree_markov_emb(
                            ctrl, h_markov_embed_mapped, emb_b2, dseq,
                            (1u << 1) | (1u << 2) | (1u << 3),
                            pack_pool_slots(5, 6, 9, 10, 12), 5, c.stream);
                        launch_bf16_gemm(emb_b2, m2.d_markov_head_w,
                                         nullptr, c.d_markov_logits_f32 + 4u * vr,
                                         5, c.vocab_rows, kMarkovRank, true, c.stream);
                        if (fused_dspark_epilogue) {
                            launch_dspark_tree_topk_batch_tp3(
                                ctrl, c.d_logits_part_f32 + 9u * vr, c.d_markov_logits_f32 + 4u * vr,
                                dseq, t16_b2, 5, tp, c.vocab_offset, c.vocab_rows, c.stream);
                        } else {
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 9u * vr, c.d_markov_logits_f32 + 4u * vr,
                                dseq, 5, 16, 3, pack_pool_slots(1, 5), 2, tp, c.vocab_offset, c.vocab_rows, c.stream);
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 9u * vr, c.d_markov_logits_f32 + 5u * vr,
                                dseq, 6, 19, 2, pack_pool_slots(1, 6), 2, tp, c.vocab_offset, c.vocab_rows, c.stream);
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 9u * vr, c.d_markov_logits_f32 + 6u * vr,
                                dseq, 7, 21, 2, pack_pool_slots(2, 9), 2, tp, c.vocab_offset, c.vocab_rows, c.stream);
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 9u * vr, c.d_markov_logits_f32 + 7u * vr,
                                dseq, 8, 23, 1, pack_pool_slots(2, 10), 2, tp, c.vocab_offset, c.vocab_rows, c.stream);
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 9u * vr, c.d_markov_logits_f32 + 8u * vr,
                                dseq, 9, 24, 1, pack_pool_slots(3, 12), 2, tp, c.vocab_offset, c.vocab_rows, c.stream);
                        }

                        // Markov Batch 3 (M=2) for {16, 21} -> Stages 10..11 (depth 4: {25..27})
                        uint16_t* emb_b3 = c.d_markov_sum_bf16 + 17u * kMarkovRank;
                        launch_dspark_prepare_tree_markov_emb(
                            ctrl, h_markov_embed_mapped, emb_b3, dseq,
                            (1u << 5) | (1u << 7),
                            pack_pool_slots(16, 21), 2, c.stream);
                        launch_bf16_gemm(emb_b3, m2.d_markov_head_w,
                                         nullptr, c.d_markov_logits_f32 + 9u * vr,
                                         2, c.vocab_rows, kMarkovRank, true, c.stream);
                        if (fused_dspark_epilogue) {
                            launch_dspark_tree_topk_batch_tp3(
                                ctrl, c.d_logits_part_f32 + 10u * vr, c.d_markov_logits_f32 + 9u * vr,
                                dseq, t16_b3, 2, tp, c.vocab_offset, c.vocab_rows, c.stream);
                        } else {
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 10u * vr, c.d_markov_logits_f32 + 9u * vr,
                                dseq, 10, 25, 2, pack_pool_slots(1, 5, 16), 3, tp, c.vocab_offset, c.vocab_rows, c.stream);
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 10u * vr, c.d_markov_logits_f32 + 10u * vr,
                                dseq, 11, 27, 1, pack_pool_slots(2, 9, 21), 3, tp, c.vocab_offset, c.vocab_rows, c.stream);
                        }

                        // Markov Batch 4 (M=1) for {25} -> Stage 12 (depth 5: {28})
                        uint16_t* emb_b4 = c.d_markov_sum_bf16 + 19u * kMarkovRank;
                        launch_dspark_prepare_tree_markov_emb(
                            ctrl, h_markov_embed_mapped, emb_b4, dseq,
                            (1u << 10),
                            pack_pool_slots(25), 1, c.stream);
                        launch_bf16_gemm(emb_b4, m2.d_markov_head_w,
                                         nullptr, c.d_markov_logits_f32 + 11u * vr,
                                         1, c.vocab_rows, kMarkovRank, true, c.stream);
                        launch_dspark_tree_topk_tp3(
                            ctrl, c.d_logits_part_f32 + 11u * vr, c.d_markov_logits_f32 + 11u * vr,
                            dseq, 12, 28, 1, pack_pool_slots(1, 5, 16, 25), 4, tp, c.vocab_offset, c.vocab_rows, c.stream);
                    }
                    DSV41_HIP_CHECK(hipSetDevice(0));
                    DSV41_HIP_CHECK(hipStreamSynchronize(ctx[0].stream));

                    // Score all 28 draft candidates via exact DSparkConfidenceHead decomposition + stage draft probs q_u!
                    float base_conf_logit[5]{};
                    for (int s = 0; s < 5; ++s) {
                        float tail_dot = 0.0f;
                        if (s == 0) {
                            tail_dot = dot_markov_conf_tail(anchor_token);
                        } else if (ctrl->out_fallback_step < 0 && ctrl->out_drafted_cnt >= s &&
                                   ctrl->out_drafts[s - 1] >= 0 &&
                                   ctrl->out_drafts[s - 1] != Dsv41SpecialTokens::kEos) {
                            tail_dot = dot_markov_conf_tail(ctrl->out_drafts[s - 1]);
                        }
                        base_conf_logit[s] = ctrl->out_conf_logits[s] - tail_dot;
                    }

                    std::array<double, kDeepSelectPoolNodes> parent_gate{};
                    std::array<bool, kDeepSelectPoolNodes> parent_gate_ready{};
                    std::array<double, kDeepSelectPoolNodes> pool_conf{};
                    pool_conf[0] = 1.0;
                    for (int u = 1; u < kDeepSelectPoolNodes; ++u) {
                        const int p = kDeepSelectPoolParents[size_t(u)];
                        if (!parent_gate_ready[size_t(p)]) {
                            const uint32_t dp = kDeepSelectPoolDepths[size_t(p)];
                            const int32_t p_tok = ctrl->tree_tokens[p];
                            const float clog = base_conf_logit[dp] + dot_markov_conf_tail(p_tok);
                            parent_gate[size_t(p)] = 1.0 / (1.0 + std::exp(-double(std::clamp(clog, -40.0f, 40.0f))));
                            parent_gate_ready[size_t(p)] = true;
                        }
                        const double q_u = std::clamp(double(ctrl->tree_probs[u]), 0.0, 1.0);
                        pool_conf[size_t(u)] = std::clamp(parent_gate[size_t(p)] * q_u, 0.0, 1.0);
                    }

                    Dsv41DeepSelectPlan16 local_plan{};
                    Dsv41DeepSelectPlan16* plan_dst = out_tree16_plan ? out_tree16_plan : &local_plan;
                    const bool plan_ok = deep_select_top15_confidence_tree(
                        kDeepSelectPoolNodes,
                        kDeepSelectPoolParents.data(),
                        ctrl->tree_tokens,
                        pool_conf.data(),
                        Dsv41SpecialTokens::kEos,
                        plan_dst);
                    if (!plan_ok) {
                        plan_dst->parents = kTree16Parents;
                        plan_dst->depths  = kTree16Depths;
                        plan_dst->anc_mask256 = kTree16AncMask256;
                        plan_dst->depth_nibbles64 = kTree16DepthNibbles64;
                        plan_dst->parent_nibbles64 = kTree16ParentNibbles64;
                        plan_dst->valid_node_mask = 0xFFFFu;
                        plan_dst->max_depth = 5;
                        const std::array<int, 16> fallback_pool = {
                            0, 1, 2, 3, 4, 5, 6, 9, 10, 12, 14, 16, 19, 21, 25, 28};
                        for (int m = 0; m < kTree16NumNodes; ++m) {
                            plan_dst->tokens[size_t(m)] = ctrl->tree_tokens[fallback_pool[size_t(m)]];
                        }
                    }
                    for (int m = 0; m < kMaxTreeNodes; ++m) {
                        const int32_t tok = plan_dst->tokens[size_t(m)];
                        (*out_tree_tokens)[size_t(m)] = (tok >= 0) ? tok : kDSparkNoiseId;
                    }
                    *out_used_tree_nodes = 16;
                    return std::max(1, plan_dst->max_depth);
                }

                if (!tree_static_m8) {
                    // Wave 8.3B/8.5B Single-Pass ConfidenceHead Dynamic M = 8 (`DeepSelect8`, 16 -> 8 pool, 0 B extra HBM2)
                    const int dyn8_max_depth = std::clamp(std::min(tree_dyn8_max_depth, rem_budget - 1), 1, 5);
                    DsparkTreeStageBatchArgs t8_b1{};
                    t8_b1.anc_slots_bytes[0] = pack_pool_slots(1); t8_b1.tree_stage[0] = 1; t8_b1.out_slot[0] = 5;  t8_b1.B_out[0] = 3; t8_b1.anc_cnt[0] = 1; t8_b1.markov_row_idx[0] = 0;
                    t8_b1.anc_slots_bytes[1] = pack_pool_slots(2); t8_b1.tree_stage[1] = 2; t8_b1.out_slot[1] = 8;  t8_b1.B_out[1] = 2; t8_b1.anc_cnt[1] = 1; t8_b1.markov_row_idx[1] = 1;
                    t8_b1.anc_slots_bytes[2] = pack_pool_slots(3); t8_b1.tree_stage[2] = 3; t8_b1.out_slot[2] = 10; t8_b1.B_out[2] = 1; t8_b1.anc_cnt[2] = 1; t8_b1.markov_row_idx[2] = 2;

                    DsparkTreeStageBatchArgs t8_b2{};
                    t8_b2.anc_slots_bytes[0] = pack_pool_slots(1, 5); t8_b2.tree_stage[0] = 4; t8_b2.out_slot[0] = 11; t8_b2.B_out[0] = 2; t8_b2.anc_cnt[0] = 2; t8_b2.markov_row_idx[0] = 0;
                    t8_b2.anc_slots_bytes[1] = pack_pool_slots(2, 8); t8_b2.tree_stage[1] = 5; t8_b2.out_slot[1] = 13; t8_b2.B_out[1] = 1; t8_b2.anc_cnt[1] = 2; t8_b2.markov_row_idx[1] = 1;

                    for (int tp = 0; tp < 3; ++tp) {
                        DSV41_HIP_CHECK(hipSetDevice(tp));
                        auto& c = ctx[tp];
                        const auto& m2 = c.blocks[kNumLayers + 2];
                        const size_t vr = size_t(c.vocab_rows);

                        // Stage 0: root top-4 {1, 2, 3, 4}
                        launch_dspark_tree_topk_tp3(
                            ctrl, c.d_logits_part_f32, nullptr,
                            dseq, 0, 1, 4, 0ULL, 0, tp, c.vocab_offset, c.vocab_rows, c.stream);

                        if (dyn8_max_depth >= 2) {
                            // Batch 1 (B=3) for parents {1, 2, 3} -> Stages 1..3 (depth 2: {5..10})
                            uint16_t* emb_b1 = c.d_markov_sum_bf16 + 8u * kMarkovRank;
                            launch_dspark_prepare_tree_markov_emb(
                                ctrl, h_markov_embed_mapped, emb_b1, dseq, 1u << 0,
                                pack_pool_slots(1, 2, 3), 3, c.stream);
                            launch_bf16_gemm(emb_b1, m2.d_markov_head_w,
                                             nullptr, c.d_markov_logits_f32 + 0u * vr,
                                             3, c.vocab_rows, kMarkovRank, true, c.stream);
                            if (fused_dspark_epilogue) {
                                launch_dspark_tree_topk_batch_tp3(
                                    ctrl, c.d_logits_part_f32 + 8u * vr, c.d_markov_logits_f32,
                                    dseq, t8_b1, 3, tp, c.vocab_offset, c.vocab_rows, c.stream);
                            } else {
                                launch_dspark_tree_topk_tp3(
                                    ctrl, c.d_logits_part_f32 + 8u * vr, c.d_markov_logits_f32 + 0u * vr,
                                    dseq, 1, 5, 3, pack_pool_slots(1), 1, tp, c.vocab_offset, c.vocab_rows, c.stream);
                                launch_dspark_tree_topk_tp3(
                                    ctrl, c.d_logits_part_f32 + 8u * vr, c.d_markov_logits_f32 + 1u * vr,
                                    dseq, 2, 8, 2, pack_pool_slots(2), 1, tp, c.vocab_offset, c.vocab_rows, c.stream);
                                launch_dspark_tree_topk_tp3(
                                    ctrl, c.d_logits_part_f32 + 8u * vr, c.d_markov_logits_f32 + 2u * vr,
                                    dseq, 3, 10, 1, pack_pool_slots(3), 1, tp, c.vocab_offset, c.vocab_rows, c.stream);
                            }
                        }

                        if (dyn8_max_depth >= 3) {
                            // Batch 2 (B=2) for parents {5, 8} -> Stages 4..5 (depth 3: {11..13})
                            uint16_t* emb_b2 = c.d_markov_sum_bf16 + 11u * kMarkovRank;
                            launch_dspark_prepare_tree_markov_emb(
                                ctrl, h_markov_embed_mapped, emb_b2, dseq,
                                (1u << 1) | (1u << 2),
                                pack_pool_slots(5, 8), 2, c.stream);
                            launch_bf16_gemm(emb_b2, m2.d_markov_head_w,
                                             nullptr, c.d_markov_logits_f32 + 3u * vr,
                                             2, c.vocab_rows, kMarkovRank, true, c.stream);
                            if (fused_dspark_epilogue) {
                                launch_dspark_tree_topk_batch_tp3(
                                    ctrl, c.d_logits_part_f32 + 9u * vr, c.d_markov_logits_f32 + 3u * vr,
                                    dseq, t8_b2, 2, tp, c.vocab_offset, c.vocab_rows, c.stream);
                            } else {
                                launch_dspark_tree_topk_tp3(
                                    ctrl, c.d_logits_part_f32 + 9u * vr, c.d_markov_logits_f32 + 3u * vr,
                                    dseq, 4, 11, 2, pack_pool_slots(1, 5), 2, tp, c.vocab_offset, c.vocab_rows, c.stream);
                                launch_dspark_tree_topk_tp3(
                                    ctrl, c.d_logits_part_f32 + 9u * vr, c.d_markov_logits_f32 + 4u * vr,
                                    dseq, 5, 13, 1, pack_pool_slots(2, 8), 2, tp, c.vocab_offset, c.vocab_rows, c.stream);
                            }
                        }

                        if (dyn8_max_depth >= 4) {
                            // Batch 3 (B=1) for parent {11} -> Stage 6 (depth 4: {14})
                            uint16_t* emb_b3 = c.d_markov_sum_bf16 + 13u * kMarkovRank;
                            launch_dspark_prepare_tree_markov_emb(
                                ctrl, h_markov_embed_mapped, emb_b3, dseq,
                                (1u << 4),
                                pack_pool_slots(11), 1, c.stream);
                            launch_bf16_gemm(emb_b3, m2.d_markov_head_w,
                                             nullptr, c.d_markov_logits_f32 + 5u * vr,
                                             1, c.vocab_rows, kMarkovRank, true, c.stream);
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 10u * vr, c.d_markov_logits_f32 + 5u * vr,
                                dseq, 6, 14, 1, pack_pool_slots(1, 5, 11), 3, tp, c.vocab_offset, c.vocab_rows, c.stream);
                        }

                        if (dyn8_max_depth >= 5) {
                            // Batch 4 (B=1) for parent {14} -> Stage 7 (depth 5: {15})
                            uint16_t* emb_b4 = c.d_markov_sum_bf16 + 14u * kMarkovRank;
                            launch_dspark_prepare_tree_markov_emb(
                                ctrl, h_markov_embed_mapped, emb_b4, dseq,
                                (1u << 6),
                                pack_pool_slots(14), 1, c.stream);
                            launch_bf16_gemm(emb_b4, m2.d_markov_head_w,
                                             nullptr, c.d_markov_logits_f32 + 6u * vr,
                                             1, c.vocab_rows, kMarkovRank, true, c.stream);
                            launch_dspark_tree_topk_tp3(
                                ctrl, c.d_logits_part_f32 + 11u * vr, c.d_markov_logits_f32 + 6u * vr,
                                dseq, 7, 15, 1, pack_pool_slots(1, 5, 11, 14), 4, tp, c.vocab_offset, c.vocab_rows, c.stream);
                        }
                    }
                    DSV41_HIP_CHECK(hipSetDevice(0));
                    DSV41_HIP_CHECK(hipStreamSynchronize(ctx[0].stream));

                    // Score all 15 draft candidates via exact DSparkConfidenceHead decomposition (0 extra GPU launches / 0 B HBM2)!
                    float base_conf_logit[5]{};
                    for (int s = 0; s < 5; ++s) {
                        float tail_dot = 0.0f;
                        if (s == 0) {
                            tail_dot = dot_markov_conf_tail(anchor_token);
                        } else if (ctrl->out_fallback_step < 0 && ctrl->out_drafted_cnt >= s &&
                                   ctrl->out_drafts[s - 1] >= 0 &&
                                   ctrl->out_drafts[s - 1] != Dsv41SpecialTokens::kEos) {
                            tail_dot = dot_markov_conf_tail(ctrl->out_drafts[s - 1]);
                        }
                        base_conf_logit[s] = ctrl->out_conf_logits[s] - tail_dot;
                    }

                    std::array<double, kDeepSelect8PoolNodes> parent_gate{};
                    std::array<bool, kDeepSelect8PoolNodes> parent_gate_ready{};
                    std::array<double, kDeepSelect8PoolNodes> pool_conf{};
                    pool_conf[0] = 1.0;
                    for (int u = 1; u < kDeepSelect8PoolNodes; ++u) {
                        const int p = kDeepSelect8PoolParents[size_t(u)];
                        if (!parent_gate_ready[size_t(p)]) {
                            const uint32_t dp = kDeepSelect8PoolDepths[size_t(p)];
                            const int32_t p_tok = ctrl->tree_tokens[p];
                            const float clog = (p_tok >= 0) ? (base_conf_logit[dp] + dot_markov_conf_tail(p_tok)) : -40.0f;
                            parent_gate[size_t(p)] = 1.0 / (1.0 + std::exp(-double(std::clamp(clog, -40.0f, 40.0f))));
                            parent_gate_ready[size_t(p)] = true;
                        }
                        const double q_u = std::clamp(double(ctrl->tree_probs[u]), 0.0, 1.0);
                        pool_conf[size_t(u)] = std::clamp(parent_gate[size_t(p)] * q_u, 0.0, 1.0);
                    }

                    Dsv41DeepSelectPlan8 local_plan8{};
                    Dsv41DeepSelectPlan8* plan8_dst = out_tree8_plan ? out_tree8_plan : &local_plan8;
                    const bool plan8_ok = deep_select_top7_confidence_tree8(
                        kDeepSelect8PoolNodes,
                        kDeepSelect8PoolParents.data(),
                        ctrl->tree_tokens,
                        pool_conf.data(),
                        Dsv41SpecialTokens::kEos,
                        plan8_dst,
                        static_cast<uint32_t>(dyn8_max_depth));
                    if (!plan8_ok) {
                        plan8_dst->parents = kTree8Parents;
                        plan8_dst->depths  = kTree8Depths;
                        plan8_dst->anc_mask64 = kTree8AncMask64;
                        plan8_dst->depth_nibbles32 = static_cast<uint32_t>(kTree8DepthNibbles64);
                        plan8_dst->parent_nibbles32 = static_cast<uint32_t>(kTree8ParentNibbles64);
                        plan8_dst->valid_node_mask = 0xFFu;
                        plan8_dst->max_depth = std::min(3, dyn8_max_depth);
                        const std::array<int, 8> fallback8_pool = {0, 1, 2, 3, 5, 6, 8, 11};
                        for (int m = 0; m < kTree8NumNodes; ++m) {
                            plan8_dst->tokens[size_t(m)] = ctrl->tree_tokens[fallback8_pool[size_t(m)]];
                        }
                    }
                    for (int m = 0; m < kTree8NumNodes; ++m) {
                        const int32_t tok = plan8_dst->tokens[size_t(m)];
                        (*out_tree_tokens)[size_t(m)] = (tok >= 0) ? tok : kDSparkNoiseId;
                    }
                    *out_used_tree_nodes = 8;
                    return std::max(1, plan8_dst->max_depth);
                }

                // Canonical static Width-[3,2,1,1] M = 8 (`0x9345231309050301ULL`) fallback (--dspark-static-m8)
                DsparkTreeStageBatchArgs st8_b1{};
                st8_b1.anc_slots_bytes[0] = pack_pool_slots(1); st8_b1.tree_stage[0] = 1; st8_b1.out_slot[0] = 4; st8_b1.B_out[0] = 2; st8_b1.anc_cnt[0] = 1; st8_b1.markov_row_idx[0] = 0;
                st8_b1.anc_slots_bytes[1] = pack_pool_slots(2); st8_b1.tree_stage[1] = 2; st8_b1.out_slot[1] = 6; st8_b1.B_out[1] = 1; st8_b1.anc_cnt[1] = 1; st8_b1.markov_row_idx[1] = 1;

                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& m2 = c.blocks[kNumLayers + 2];
                    const size_t vr = size_t(c.vocab_rows);

                    // Stage 0: root top-3 {t1, t2, t3} from row 0 (already contains base_0 + markov_0 + rep_penalty)
                    launch_dspark_tree_topk_tp3(
                        ctrl, c.d_logits_part_f32, nullptr,
                        dseq, 0, 1, 3, 0ULL, 0, tp, c.vocab_offset, c.vocab_rows, c.stream);

                    // Markov GEMM (M=2) for t1 and t2 -> Stages 1 & 2 ({t4, t5} under t1, {t6} under t2)
                    uint16_t* emb_t12 = c.d_markov_sum_bf16 + 8u * kMarkovRank;
                    launch_dspark_prepare_tree_markov_emb(
                        ctrl, h_markov_embed_mapped, emb_t12, dseq, 1u << 0,
                        pack_pool_slots(1, 2), 2, c.stream);
                    launch_bf16_gemm(emb_t12, m2.d_markov_head_w,
                                     nullptr, c.d_markov_logits_f32,
                                     2, c.vocab_rows, kMarkovRank, true, c.stream);
                    if (fused_dspark_epilogue) {
                        launch_dspark_tree_topk_batch_tp3(
                            ctrl, c.d_logits_part_f32 + 8u * vr, c.d_markov_logits_f32,
                            dseq, st8_b1, 2, tp, c.vocab_offset, c.vocab_rows, c.stream);
                    } else {
                        launch_dspark_tree_topk_tp3(
                            ctrl, c.d_logits_part_f32 + 8u * vr, c.d_markov_logits_f32,
                            dseq, 1, 4, 2, pack_pool_slots(1), 1, tp, c.vocab_offset, c.vocab_rows, c.stream);
                        launch_dspark_tree_topk_tp3(
                            ctrl, c.d_logits_part_f32 + 8u * vr, c.d_markov_logits_f32 + vr,
                            dseq, 2, 6, 1, pack_pool_slots(2), 1, tp, c.vocab_offset, c.vocab_rows, c.stream);
                    }

                    // Markov GEMM (M=1) for t4 -> Stage 3 ({t7} under t4)
                    uint16_t* emb_t4 = c.d_markov_sum_bf16 + 10u * kMarkovRank;
                    launch_dspark_prepare_tree_markov_emb(
                        ctrl, h_markov_embed_mapped, emb_t4, dseq, 1u << 1,
                        pack_pool_slots(4), 1, c.stream);
                    launch_bf16_gemm(emb_t4, m2.d_markov_head_w,
                                     nullptr, c.d_markov_logits_f32 + 2u * vr,
                                     1, c.vocab_rows, kMarkovRank, true, c.stream);
                    launch_dspark_tree_topk_tp3(
                        ctrl, c.d_logits_part_f32 + 9u * vr, c.d_markov_logits_f32 + 2u * vr,
                        dseq, 3, 7, 1, pack_pool_slots(1, 4), 2, tp, c.vocab_offset, c.vocab_rows, c.stream);
                }
                DSV41_HIP_CHECK(hipSetDevice(0));
                DSV41_HIP_CHECK(hipStreamSynchronize(ctx[0].stream));
                if (out_tree8_plan) {
                    out_tree8_plan->parents = kTree8Parents;
                    out_tree8_plan->depths  = kTree8Depths;
                    out_tree8_plan->anc_mask64 = kTree8AncMask64;
                    out_tree8_plan->depth_nibbles32 = static_cast<uint32_t>(kTree8DepthNibbles64);
                    out_tree8_plan->parent_nibbles32 = static_cast<uint32_t>(kTree8ParentNibbles64);
                    out_tree8_plan->valid_node_mask = 0xFFu;
                    out_tree8_plan->max_depth = 3;
                    for (int m = 0; m < kTree8NumNodes; ++m) {
                        out_tree8_plan->tokens[size_t(m)] = ctrl->tree_tokens[m];
                    }
                }
                for (int m = 0; m < kTree8NumNodes; ++m) {
                    (*out_tree_tokens)[size_t(m)] = (ctrl->tree_tokens[m] >= 0) ? ctrl->tree_tokens[m] : kDSparkNoiseId;
                }
                *out_used_tree_nodes = 8;
                return 3;  // Max depth of canonical static Width-[3,2,1,1] M = 8 tree!
            }

            drafted_cnt = std::max(1, std::min(std::min(B, dspark_chain_max_b), int(ctrl->out_drafted_cnt)));
            if (temperature > 1e-5f) {
                std::uniform_real_distribution<float> dist(0.0f, 1.0f);
                for (int i = 0; i < drafted_cnt; ++i) (void)dist(rng);
            }
            for (int i = 0; i < drafted_cnt; ++i) {
                out_drafts[i] = ctrl->out_drafts[i];
                draft_q_selected[i] = ctrl->out_q_selected[i];
                draft_q_materialized[i] = false;
            }
            if (drafted_cnt > 1) {
                float cum_conf = 1.0f;
                int keep_b = 1;
                for (int i = 0; i < drafted_cnt; ++i) {
                    const float p_acc = 1.0f / (1.0f + std::exp(-ctrl->out_conf_logits[i]));
                    cum_conf *= p_acc;
                    if (i >= 1 && cum_conf < 0.12f) break;
                    keep_b = i + 1;
                }
                drafted_cnt = keep_b;
            }
            return drafted_cnt;
        }

        // Rare (< 0.05% flat-entropy or top_p == 1.0) lossless host fallback from step `fb_step` onward
        for (int tp = 1; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
        }
        std::array<int32_t, 1 + B> tail_toks{};
        tail_toks[0] = anchor_token;
        size_t tail_len = 1u;
        {
            std::uniform_real_distribution<float> dist(0.0f, 1.0f);
            for (int i = 0; i < fb_step; ++i) {
                if (temperature > 1e-5f) (void)dist(rng);
                out_drafts[i] = ctrl->out_drafts[i];
                draft_q_selected[i] = ctrl->out_q_selected[i];
                draft_q_materialized[i] = false;
                tail_toks[tail_len++] = out_drafts[i];
                drafted_cnt = i + 1;
            }
        }
        int32_t prev_tok = tail_toks[tail_len - 1];
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            DSV41_HIP_CHECK(hipMemcpyAsync(c.h_logits_part,
                                           c.d_logits_part_f32 + size_t(fb_step) * size_t(c.vocab_rows),
                                           size_t(B - fb_step) * size_t(c.vocab_rows) * sizeof(float),
                                           hipMemcpyDeviceToHost, c.stream));
        }
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
            for (int r = fb_step; r < B; ++r) {
                std::memcpy(host_full_logits.data() + size_t(r) * kVocabSize + size_t(ctx[tp].vocab_offset),
                            ctx[tp].h_logits_part + size_t(r - fb_step) * size_t(ctx[tp].vocab_rows),
                            size_t(ctx[tp].vocab_rows) * sizeof(float));
            }
        }

        for (int i = fb_step; i < B; ++i) {
            float* row_logits = host_full_logits.data() + size_t(i) * kVocabSize;
            if (i > fb_step) {
                const uint16_t* emb_row = markov_embed_host_bf16.data() + size_t(prev_tok) * kMarkovRank;
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    auto& c = ctx[tp];
                    const auto& m2 = c.blocks[kNumLayers + 2];
                    DSV41_HIP_CHECK(hipMemcpyAsync(c.d_markov_sum_bf16 + i * kMarkovRank, emb_row,
                                                   kMarkovRank * sizeof(uint16_t),
                                                   hipMemcpyHostToDevice, c.stream));
                    launch_bf16_gemm(c.d_markov_sum_bf16 + i * kMarkovRank, m2.d_markov_head_w,
                                     nullptr, c.d_markov_logits_f32, 1, c.vocab_rows, kMarkovRank, true, c.stream);
                    DSV41_HIP_CHECK(hipMemcpyAsync(c.h_logits_part, c.d_markov_logits_f32,
                                                   size_t(c.vocab_rows) * sizeof(float),
                                                   hipMemcpyDeviceToHost, c.stream));
                }
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
                    const float* bias_part = ctx[tp].h_logits_part;
                    float* dst_slice = row_logits + ctx[tp].vocab_offset;
                    const int vr = ctx[tp].vocab_rows;
                    for (int v = 0; v < vr; ++v) dst_slice[v] += bias_part[v];
                }
                apply_rep_penalty_span(row_logits, cached_tokens, tail_toks.data(), tail_len, rep_penalty);
            }
            const int32_t next_d = build_probs_and_sample(row_logits, temperature, top_p, draft_q_probs[i], rng);
            out_drafts[i] = next_d;
            draft_q_selected[i] = (temperature <= 1e-5f) ? 1.0f : draft_q_probs[i][next_d];
            draft_q_materialized[i] = (temperature > 1e-5f);
            prev_tok = next_d;
            tail_toks[tail_len++] = next_d;
            drafted_cnt = i + 1;
            if (next_d == Dsv41SpecialTokens::kEos) {
                break;
            }
        }

        if (drafted_cnt > 1) {
            DSV41_HIP_CHECK(hipSetDevice(0));
            auto& c0 = ctx[0];
            const auto& m2 = c0.blocks[kNumLayers + 2];
            launch_dspark_pack_conf_in(ctrl, c0.d_sub_bf16, c0.d_markov_sum_bf16, c0.d_conf_in_bf16, c0.stream);
            launch_bf16_gemm(c0.d_conf_in_bf16, m2.d_conf_proj_w, nullptr, c0.d_conf_out_f32,
                             drafted_cnt, 1, kDim + kMarkovRank, true, c0.stream);
            float conf_logits[B]{};
            DSV41_HIP_CHECK(hipMemcpyAsync(conf_logits, c0.d_conf_out_f32,
                                           size_t(drafted_cnt) * sizeof(float), hipMemcpyDeviceToHost, c0.stream));
            DSV41_HIP_CHECK(hipStreamSynchronize(c0.stream));

            float cum_conf = 1.0f;
            int keep_b = 1;
            for (int i = 0; i < drafted_cnt; ++i) {
                const float p_acc = 1.0f / (1.0f + std::exp(-conf_logits[i]));
                cum_conf *= p_acc;
                if (i >= 1 && cum_conf < 0.12f) break;
                keep_b = i + 1;
            }
            drafted_cnt = keep_b;
        }
        return drafted_cnt;
    }

    void drain_engram_worker() {
        {
            std::unique_lock<std::mutex> lk(eg_mtx);
            const uint64_t t0 = eg_next_seq[0];
            const uint64_t t1 = eg_next_seq[1];
            eg_done_cv.wait(lk, [&]() { return eg_done_seq[0] >= t0 && eg_done_seq[1] >= t1; });
        }
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            if (ctx[tp].engram_stream) {
                DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].engram_stream));
            }
        }
        eg_next_chunk_prefetched = false;
        eg_prefetched_pos = -1;
        eg_prefetched_m = 0;
    }

    // Clear persistent GPU SWA + r=2 state to cold start (preserving DDR4 RewindBank & RadixBlockCache!)
    void clear_gpu_kv_state() {
        drain_engram_worker();
        for (int tp = 0; tp < 3; ++tp) {
            if (ctx[tp].offload_consumed_pending) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                DSV41_HIP_CHECK(hipEventSynchronize(ctx[tp].ev_offload_consumed));
                ctx[tp].offload_consumed_pending = false;
            }
        }
        dev3_engine.drain_prefill();
        dev4_engine.drain_prefill();
        if (ddr4_engine.active()) (void)ddr4_engine.wait_done();
        cached_tokens.clear();
        cached_block_salts.clear();
        pending_enc_state.reset();
        engram_anchor_pos = -1;
        engram_anchor_tok = -1;
        win_valid_from_20_39 = 0;
        mtp_window_seeded = false;
        exported_radix_blocks = 0;
        exported_radix_key = root_radix_key();
        for (int tp = 0; tp < 3; ++tp) {
            reset_r2_compressor_state_gpu(tp);
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipMemsetAsync(ctx[tp].d_win_kv_slab, 0,
                                           kWinKvSlabElems * sizeof(uint16_t), ctx[tp].stream));
            for (int s = 0; s < 4; ++s) {
                if (ctx[tp].d_ik_aabb_valid[s] != nullptr && ctx[tp].ik_aabb_max_pages[s] > 0) {
                    DSV41_HIP_CHECK(hipMemsetAsync(ctx[tp].d_ik_aabb_valid[s], 0,
                                                   size_t(ctx[tp].ik_aabb_max_pages[s]), ctx[tp].stream));
                }
            }
            DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
        }
    }

    // Extract a single 128-token block slot `blk` (113,920 B across Slots 0..3) from tp=0 into `dst_113920`
    void extract_single_radix_block_from_gpu(int blk, uint8_t* dst_113920) {
        DSV41_HIP_CHECK(hipSetDevice(0));
        auto& c0 = ctx[0];
        DSV41_HIP_CHECK(hipEventSynchronize(c0.ev_radix_stage[0]));
        size_t off = 0;
        for (int s = 0; s < 4; ++s) {
            const size_t n_slots = (s < 3) ? 64u : 128u;
            const size_t sb = size_t(blk) * n_slots;
            const size_t hot_cap = size_t(c0.hot_comp_cap[s]);
            if (sb < hot_cap) {
                DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_radix_stage + off, c0.d_comp_kv_fp4[s] + sb * 256u,
                                               n_slots * 256u, hipMemcpyDeviceToHost, c0.stream));
                off += n_slots * 256u;
                DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_radix_stage + off, c0.d_comp_kv_e4m3[s] + sb * 32u,
                                               n_slots * 32u, hipMemcpyDeviceToHost, c0.stream));
                off += n_slots * 32u;
            } else {
                const size_t ext_sb = sb - hot_cap;
                std::memcpy(c0.h_radix_stage + off, c0.h_ext_comp_kv_fp4[s] + ext_sb * 256u, n_slots * 256u);
                off += n_slots * 256u;
                std::memcpy(c0.h_radix_stage + off, c0.h_ext_comp_kv_e4m3[s] + ext_sb * 32u, n_slots * 32u);
                off += n_slots * 32u;
            }
            DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_radix_stage + off, c0.d_index_k_fp4[s] + sb * 64u,
                                           n_slots * 64u, hipMemcpyDeviceToHost, c0.stream));
            off += n_slots * 64u;
            DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_radix_stage + off, c0.d_index_k_ue8m0[s] + sb * 4u,
                                           n_slots * 4u, hipMemcpyDeviceToHost, c0.stream));
            off += n_slots * 4u;
        }
        DSV41_HIP_CHECK(hipStreamSynchronize(c0.stream));
        std::memcpy(dst_113920, c0.h_radix_stage, kRadixBlockBytes);
    }

    // Insert a 20-layer EncoderStateBlock (1.35 MiB, 0 decoder SWA cached) into bounded RAM FIFO cache
    void insert_encoder_state_block(std::shared_ptr<EncoderStateBlock> blk) {
        if (!blk || blk->pos <= 0 || (blk->pos % kRadixBlockTokens) != 0) return;
        auto it = encoder_state_map.find(blk->key);
        if (it != encoder_state_map.end()) {
            it->second = std::move(blk);
            return;
        }
        if (encoder_state_map.size() >= kMaxRamEncoderStateBlocks && !encoder_state_fifo.empty()) {
            encoder_state_map.erase(encoder_state_fifo.front());
            encoder_state_fifo.pop_front();
        }
        encoder_state_fifo.push_back(blk->key);
        encoder_state_map[blk->key] = std::move(blk);
    }

    // Snapshot ONLY the first 20 (CED encoder) SWA layers at an exact 128-token boundary into RAM EncoderStateBlock!
    void capture_encoder_state_at_exact_128_gpu(int pos_128, RadixKey128 key) {
        if (pos_128 <= 0 || (pos_128 % kRadixBlockTokens) != 0) return;
        if (encoder_state_map.find(key) != encoder_state_map.end()) return;

        constexpr size_t kEncRingBytes = kEncoderStateLayers * kEncoderStateRingRows * kEncoderStateHeadDim * sizeof(uint16_t);
        DSV41_HIP_CHECK(hipSetDevice(0));
        auto& c0 = ctx[0];
        DSV41_HIP_CHECK(hipEventSynchronize(c0.ev_radix_stage[0]));
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.h_radix_stage, c0.d_win_kv_slab,
                                       kEncRingBytes, hipMemcpyDeviceToHost, c0.stream));
        DSV41_HIP_CHECK(hipStreamSynchronize(c0.stream));

        auto blk = std::make_shared<EncoderStateBlock>();
        blk->pos = pos_128;
        blk->key = key;
        pack_encoder_state_block(
            reinterpret_cast<const uint16_t*>(c0.h_radix_stage),
            nullptr,
            0u,
            0u,
            *blk);
        insert_encoder_state_block(std::move(blk));
    }

    // Restore ONLY the 20 encoder SWA layers (2.50 MiB BF16 unpacked from 1.35 MiB StateBlock) onto all 3 MI50 GPUs!
    void restore_encoder_state_block_gpu(const EncoderStateBlock& blk) {
        constexpr size_t kEncRingBytes = kEncoderStateLayers * kEncoderStateRingRows * kEncoderStateHeadDim * sizeof(uint16_t);
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipEventSynchronize(ctx[tp].ev_radix_stage[0]));
        }
        unpack_encoder_state_block(blk, reinterpret_cast<uint16_t*>(ctx[0].h_radix_stage));
        std::memcpy(ctx[1].h_radix_stage, ctx[0].h_radix_stage, kEncRingBytes);
        std::memcpy(ctx[2].h_radix_stage, ctx[0].h_radix_stage, kEncRingBytes);

        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipMemcpyAsync(ctx[tp].d_win_kv_slab, ctx[tp].h_radix_stage,
                                           kEncRingBytes, hipMemcpyHostToDevice, ctx[tp].stream));
            DSV41_HIP_CHECK(hipEventRecord(ctx[tp].ev_radix_stage[0], ctx[tp].stream));
        }
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
        }
    }

    // Export newly completed 128-token blocks [exported_radix_blocks .. cached_tokens.size()/128) to DDR4 + async NVMe
    // (0 B SWA written to NVMe; captures 20L RAM EncoderStateBlock at exact/crossed 128-token boundaries!)
    void export_new_radix_blocks() {
        const int cur_len = static_cast<int>(cached_tokens.size());
        const int total_blks = cur_len / kRadixBlockTokens;
        if (total_blks <= exported_radix_blocks) return;

        while (exported_radix_blocks < total_blks) {
            const int blk = exported_radix_blocks;
            const int blk_end_pos = (blk + 1) * kRadixBlockTokens;
            const int32_t* blk_toks = cached_tokens.data() + blk * kRadixBlockTokens;
            const uint64_t salt = get_cached_blk_salt(blk);
            const RadixKey128 key = step_radix_hash(exported_radix_key, blk_toks, salt);

            auto it = radix_map.find(key);
            if (it == radix_map.end()) {
                auto entry = std::make_shared<RadixBlockEntry>();
                entry->key = key;
                entry->extra_salt = salt;
                std::memcpy(entry->tokens.data(), blk_toks, kRadixBlockTokens * sizeof(int32_t));
                extract_single_radix_block_from_gpu(blk, entry->data.data());

                if (radix_map.size() >= kMaxDdr4RadixBlocks && !radix_fifo.empty()) {
                    radix_map.erase(radix_fifo.front());
                    radix_fifo.pop_front();
                }
                radix_map[key] = entry;
                radix_fifo.push_back(key);

                if (nvme_store.enabled()) {
                    {
                        std::lock_guard<std::mutex> lk(nvme_mtx);
                        nvme_write_queue.push_back(entry);
                    }
                    nvme_cv.notify_one();
                }
            } else if (nvme_store.enabled() && !nvme_store.has_block_on_disk(key)) {
                {
                    std::lock_guard<std::mutex> lk(nvme_mtx);
                    nvme_write_queue.push_back(it->second);
                }
                nvme_cv.notify_one();
            }

            if (pending_enc_state && pending_enc_state->pos == blk_end_pos) {
                pending_enc_state->key = key;
                insert_encoder_state_block(std::move(pending_enc_state));
                pending_enc_state.reset();
            } else if (cur_len == blk_end_pos) {
                capture_encoder_state_at_exact_128_gpu(blk_end_pos, key);
            }

            if (size_t(blk) < gpu_slot_radix_keys.size()) {
                gpu_slot_radix_keys[size_t(blk)] = key;
            }
            exported_radix_key = key;
            exported_radix_blocks = blk + 1;
        }
    }

    // Stage `nb <= 64` blocks `[b0 .. b0+nb)` (within same hot/ext half of 4096) into pinned buffer `ping`
    // using a single OpenMP parallel loop and enqueue async SDMA across all 3 MI50 ranks!
    // CA-21A.1: `arena_block_base` shifts the destination into a batch slot's global arena slice
    // (arena_base_tok / 128); 0 keeps the legacy single-sequence placement.
    void stage_and_enqueue_radix_chunk_gpu(const std::shared_ptr<RadixBlockEntry>* blk_arr,
                                           int b0, int nb, int& ping, int arena_block_base = 0)
    {
        if (nb <= 0) return;
        const int gb = arena_block_base + b0;
        if (gb < 4096 && gb + nb > 4096) {
            const int nb1 = 4096 - gb;
            stage_and_enqueue_radix_chunk_gpu(blk_arr, b0, nb1, ping, arena_block_base);
            stage_and_enqueue_radix_chunk_gpu(blk_arr + nb1, b0 + nb1, nb - nb1, ping, arena_block_base);
            return;
        }

        uint8_t* stage_tp[3]{};
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipEventSynchronize(ctx[tp].ev_radix_stage[ping]));
            stage_tp[tp] = (ping == 0 || ctx[tp].h_radix_stage2 == nullptr)
                ? ctx[tp].h_radix_stage
                : ctx[tp].h_radix_stage2;
        }

        size_t stage_off = 0;
        size_t slice_offs[16]{};
        size_t slice_lens[16]{};
        size_t entry_offs[16]{};
        size_t chunk_bs[16]{};
        int idx = 0;
        size_t entry_off = 0;
        for (int s = 0; s < 4; ++s) {
            const size_t n_slots = (s < 3) ? 64u : 128u;
            const size_t lens[4] = {n_slots * 256u, n_slots * 32u, n_slots * 64u, n_slots * 4u};
            for (int c = 0; c < 4; ++c) {
                const size_t chunk_b = lens[c];
                slice_offs[idx] = stage_off;
                slice_lens[idx] = size_t(nb) * chunk_b;
                entry_offs[idx] = entry_off;
                chunk_bs[idx]   = chunk_b;
                stage_off += size_t(nb) * chunk_b;
                entry_off += chunk_b;
                ++idx;
            }
        }

        #pragma omp parallel for schedule(static) num_threads(16) if(nb >= 4)
        for (int k = 0; k < nb; ++k) {
            const uint8_t* base_src = blk_arr[k]->data.data();
            for (int q = 0; q < 16; ++q) {
                const uint8_t* src_p = base_src + entry_offs[q];
                const size_t chunk_b = chunk_bs[q];
                const size_t dst_off = slice_offs[q] + size_t(k) * chunk_b;
                std::memcpy(stage_tp[0] + dst_off, src_p, chunk_b);
                std::memcpy(stage_tp[1] + dst_off, src_p, chunk_b);
                std::memcpy(stage_tp[2] + dst_off, src_p, chunk_b);
            }
        }

        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            uint8_t* stage = stage_tp[tp];
            int q = 0;
            for (int s = 0; s < 4; ++s) {
                const size_t n_slots = (s < 3) ? 64u : 128u;
                const size_t sb = size_t(arena_block_base + b0) * n_slots;
                const size_t hot_cap = size_t(c.hot_comp_cap[s]);
                if (sb < hot_cap) {
                    DSV41_HIP_CHECK(hipMemcpyAsync(c.d_comp_kv_fp4[s] + sb * 256u, stage + slice_offs[q],
                                                   slice_lens[q], hipMemcpyHostToDevice, c.stream));
                    ++q;
                    DSV41_HIP_CHECK(hipMemcpyAsync(c.d_comp_kv_e4m3[s] + sb * 32u, stage + slice_offs[q],
                                                   slice_lens[q], hipMemcpyHostToDevice, c.stream));
                    ++q;
                } else {
                    const size_t ext_sb = sb - hot_cap;
                    std::memcpy(c.h_ext_comp_kv_fp4[s] + ext_sb * 256u, stage + slice_offs[q], slice_lens[q]);
                    ++q;
                    std::memcpy(c.h_ext_comp_kv_e4m3[s] + ext_sb * 32u, stage + slice_offs[q], slice_lens[q]);
                    ++q;
                }
                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_index_k_fp4[s] + sb * 64u, stage + slice_offs[q],
                                               slice_lens[q], hipMemcpyHostToDevice, c.stream));
                ++q;
                DSV41_HIP_CHECK(hipMemcpyAsync(c.d_index_k_ue8m0[s] + sb * 4u, stage + slice_offs[q],
                                               slice_lens[q], hipMemcpyHostToDevice, c.stream));
                ++q;
                launch_ik_update_aabb128(c.d_index_k_fp4[s], c.d_index_k_ue8m0[s],
                                         c.d_ik_aabb_lo[s], c.d_ik_aabb_hi[s], c.d_ik_aabb_valid[s],
                                         int(sb), int(size_t(nb) * n_slots), c.ik_aabb_max_pages[s], c.stream,
                                         c.d_ik_ball_center[s], c.d_ik_ball_rad[s]);
            }
            DSV41_HIP_CHECK(hipEventRecord(c.ev_radix_stage[ping], c.stream));
        }

        for (int k = 0; k < nb; ++k) {
            if (size_t(arena_block_base + b0 + k) < gpu_slot_radix_keys.size()) {
                gpu_slot_radix_keys[size_t(arena_block_base + b0 + k)] = blk_arr[k]->key;
            }
        }
        if (ctx[0].h_radix_stage2 != nullptr) {
            ping ^= 1;
        }
    }

    // Lookup longest matching chain of 128-token Radix blocks in Tier-0 DDR4 + Tier-1 NVMe (QD=16 pipelined pread + GPU SDMA!)
    std::vector<std::shared_ptr<RadixBlockEntry>> lookup_radix_chain(
        const int32_t* prompt_toks,
        int max_blocks,
        const uint64_t* block_extra_salts = nullptr,
        int* out_nvme_blocks = nullptr,
        double* out_nvme_read_ms = nullptr,
        bool stream_nvme_to_gpus = false)
    {
        if (out_nvme_blocks) *out_nvme_blocks = 0;
        if (out_nvme_read_ms) *out_nvme_read_ms = 0.0;
        std::vector<std::shared_ptr<RadixBlockEntry>> hits;
        if (max_blocks <= 0) return hits;
        hits.reserve(size_t(max_blocks));

        std::vector<RadixKey128> chain_keys(static_cast<size_t>(max_blocks));
        RadixKey128 key = root_radix_key();
        for (int b = 0; b < max_blocks; ++b) {
            const uint64_t salt = block_extra_salts ? block_extra_salts[b] : 0ULL;
            key = step_radix_hash(key, prompt_toks + b * kRadixBlockTokens, salt);
            chain_keys[size_t(b)] = key;
        }

        int b = 0;
        while (b < max_blocks) {
            const int32_t* blk_toks = prompt_toks + b * kRadixBlockTokens;
            const uint64_t salt = block_extra_salts ? block_extra_salts[b] : 0ULL;
            auto it = radix_map.find(chain_keys[size_t(b)]);
            if (it != radix_map.end() &&
                it->second->extra_salt == salt &&
                std::memcmp(it->second->tokens.data(), blk_toks, kRadixBlockTokens * sizeof(int32_t)) == 0)
            {
                hits.push_back(it->second);
                ++b;
                continue;
            }
            break;
        }

        if (b < max_blocks && nvme_store.enabled()) {
            const auto t_io0 = std::chrono::steady_clock::now();
            int nvme_loaded = 0;
            int ping = 0;
            bool any_streamed_gpu = false;
            std::vector<RadixKey128> touched_keys;
            touched_keys.reserve(static_cast<size_t>(max_blocks - b));
            while (b < max_blocks) {
                const int b_start = b;
                const int batch = std::min(64, max_blocks - b);
                // Wave 9.3 Phase C.2: Issue async POSIX_FADV_WILLNEED readahead on the NEXT 64-block window
                // so Linux NVMe submission queues prefetch batch+1 while we read & stream current batch!
                const int next_start = b_start + batch;
                const int next_end   = std::min(max_blocks, next_start + 64);
                if (next_start < next_end) {
                    #pragma omp parallel for schedule(static) num_threads(8) if((next_end - next_start) >= 8)
                    for (int nk = next_start; nk < next_end; ++nk) {
                        nvme_store.prefetch_block_hint(chain_keys[size_t(nk)]);
                    }
                }
                // Single contiguous allocation per 64-block batch avoids per-thread mmap_sem page-fault contention!
                std::shared_ptr<RadixBlockEntry[]> slab(new RadixBlockEntry[static_cast<size_t>(batch)]);
                std::vector<uint8_t> batch_ok(static_cast<size_t>(batch), 0u);

                #pragma omp parallel for schedule(dynamic, 2) num_threads(24) if(batch >= 4)
                for (int k = 0; k < batch; ++k) {
                    const int idx = b_start + k;
                    const int32_t* blk_toks = prompt_toks + idx * kRadixBlockTokens;
                    const uint64_t salt = block_extra_salts ? block_extra_salts[idx] : 0ULL;
                    if (nvme_store.read_block_pread(chain_keys[size_t(idx)], model_overlay_uuid,
                                                    blk_toks, salt, slab[static_cast<size_t>(k)], false))
                    {
                        bool v3_ok = true;
                        if (kvblk_v3_enabled.load(std::memory_order_relaxed) && nvme_store.kvblk_v3_enabled()) {
                            // Wave 13 / Stage I-M4 (CA-21D): verify the 8,192 B "KVBLKV03" Box3D superpage
                            // sidecars for both 64-token halves. A missing sidecar falls back to the
                            // authoritative v2 block (existing v2-only caches keep working); a present
                            // but corrupt / token-mismatched sidecar rejects the block.
                            for (uint32_t half = 0u; half < 2u && v3_ok; ++half) {
                                const auto coords = Dsv41NvmeKvStore::kvblk_v3_coords_for_block(
                                    chain_keys[size_t(idx)], half, 0u);
                                if (!nvme_store.has_kvblk_v3_superpage(coords)) continue;
                                stage_i_m4::Dsv41KvblkV3Superpage sp{};
                                if (!nvme_store.read_kvblk_v3_superpage_pread(coords, sp, false)) {
                                    v3_ok = false;
                                    break;
                                }
                                const auto& blk = slab[static_cast<size_t>(k)];
                                for (int t = 0; t < 64; ++t) {
                                    if (sp.tokens[size_t(t)] !=
                                        blk.tokens[size_t(half) * 64u + size_t(t)]) {
                                        v3_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (v3_ok) batch_ok[size_t(k)] = 1u;
                    }
                }

                bool stopped = false;
                int valid_nb = 0;
                for (int k = 0; k < batch; ++k) {
                    if (!batch_ok[size_t(k)]) {
                        stopped = true;
                        break;
                    }
                    std::shared_ptr<RadixBlockEntry> entry(slab, &slab[static_cast<size_t>(k)]);
                    touched_keys.push_back(entry->key);
                    if (radix_map.size() >= kMaxDdr4RadixBlocks && !radix_fifo.empty()) {
                        radix_map.erase(radix_fifo.front());
                        radix_fifo.pop_front();
                    }
                    radix_map[entry->key] = entry;
                    radix_fifo.push_back(entry->key);
                    hits.push_back(std::move(entry));
                    ++nvme_loaded;
                    ++valid_nb;
                    ++b;
                }
                if (stream_nvme_to_gpus && valid_nb > 0) {
                    stage_and_enqueue_radix_chunk_gpu(&hits[static_cast<size_t>(b_start)], b_start, valid_nb, ping);
                    any_streamed_gpu = true;
                }
                if (stopped) break;
            }
            if (any_streamed_gpu) {
                for (int tp = 0; tp < 3; ++tp) {
                    DSV41_HIP_CHECK(hipSetDevice(tp));
                    DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
                }
            }
            if (!touched_keys.empty()) {
                {
                    std::lock_guard<std::mutex> lk(nvme_mtx);
                    nvme_touch_queue.insert(nvme_touch_queue.end(), touched_keys.begin(), touched_keys.end());
                }
                nvme_cv.notify_one();
            }
            const double dt_io = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_io0).count();
            if (out_nvme_blocks) *out_nvme_blocks = nvme_loaded;
            if (out_nvme_read_ms) *out_nvme_read_ms = dt_io;
        }
        return hits;
    }

    // Dirty-Only + Double-Buffered Coalesced PCIe H2D upload of `blocks` (890 B/tok) to all 3 MI50 GPUs!
    // Skips HBM2 slots whose RadixKey128 already matches `gpu_slot_radix_keys[b]` (0 PCIe bytes on cache hit!).
    void restore_radix_blocks_gpu(const std::vector<std::shared_ptr<RadixBlockEntry>>& blocks) {
        const int num_blocks = static_cast<int>(blocks.size());
        if (num_blocks <= 0) return;

        auto is_clean = [&](int b) -> bool {
            const RadixKey128& k = blocks[b]->key;
            return size_t(b) < gpu_slot_radix_keys.size() &&
                   (k.lo != 0ULL || k.hi != 0ULL) &&
                   gpu_slot_radix_keys[size_t(b)] == k;
        };

        int ping = 0;
        bool any_uploaded = false;
        int cur = 0;

        while (cur < num_blocks) {
            while (cur < num_blocks && is_clean(cur)) {
                ++cur;
            }
            if (cur >= num_blocks) break;

            const int b0 = cur;
            int nb = 0;
            while (cur < num_blocks && nb < 64 && !is_clean(cur) && ((cur < 4096) == (b0 < 4096))) {
                ++cur;
                ++nb;
            }
            stage_and_enqueue_radix_chunk_gpu(&blocks[static_cast<size_t>(b0)], b0, nb, ping);
            any_uploaded = true;
        }

        if (any_uploaded) {
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
            }
        }
    }

    // CA-21A.1: stage matching 128-token Radix / NVMe .kvblk blocks directly into a batch slot's
    // global arena slice at block offset `arena_block_base` (= arena_base_tok / 128). Always uploads
    // (begin_sequence restore is rare) and synchronizes all three TP3 ranks before returning.
    void restore_radix_blocks_to_arena(const std::vector<std::shared_ptr<RadixBlockEntry>>& blocks,
                                       int arena_block_base) {
        const int num_blocks = static_cast<int>(blocks.size());
        if (num_blocks <= 0) return;
        int ping = 0;
        for (int b0 = 0; b0 < num_blocks; b0 += 64) {
            const int nb = std::min(64, num_blocks - b0);
            stage_and_enqueue_radix_chunk_gpu(&blocks[static_cast<size_t>(b0)], b0, nb, ping, arena_block_base);
        }
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipStreamSynchronize(ctx[tp].stream));
        }
    }

    // ============================================================================
    // Wave 13 / Stage I-M1 (CA-21A) Continuous B=4..8 Decode Batching (runtime layer)
    // ============================================================================

    // Reset only the per-forward scratch pointers/anchors (no GPU data or radix key map touched).
    void reset_batch_tick_state() {
        engram_anchor_pos = -1;
        engram_anchor_tok = -1;
        eg_next_chunk_prefetched = false;
        eg_prefetched_pos = -1;
        eg_prefetched_m = 0;
        active_batch_slot = -1;
        batch_current_history = nullptr;
        batch_current_tok = -1;
        batch_current_img_mask = nullptr;
        batch_current_packer_hashes = nullptr;
        batch_engram_use_packer = false;
        batch_row_hashes.clear();
    }

    // Legacy generate() state is invalidated after every batch tick: the global CSA2 KV arena
    // and SWA bank 0 are shared with the single-sequence path, so a subsequent generate() must
    // re-prefill instead of trusting potentially overwritten prefix state.
    // CA-21A.1: gpu_slot_radix_keys is indexed by GLOBAL arena block and is shared across live
    // batch slots; preserve it while any batch slot is active so one slot never invalidates another.
    void invalidate_legacy_state_after_batch() {
        cached_tokens.clear();
        cached_block_salts.clear();
        pending_enc_state.reset();
        win_valid_from_20_39 = 0;
        mtp_window_seeded = false;
        exported_radix_blocks = 0;
        exported_radix_key = root_radix_key();
        if (batch_active_slots.load(std::memory_order_relaxed) <= 0) {
            std::fill(gpu_slot_radix_keys.begin(), gpu_slot_radix_keys.end(), RadixKey128{});
        }
        reset_batch_tick_state();
    }

    // Restore the per-slot seq_cache_ tail (last <= 4 compressed token IDs) so the exact
    // Dsv41EngramEngine::compute_hashes path sees only this slot's independent 4-gram.
    void restore_engram_tail_for(const Dsv41BatchSequenceHandle& h) {
        const int pos = h.pos;
        if (pos <= 0) return;
        engram_cpu.ensure_seq_cache_capacity(pos + 8);
        int32_t* sc = engram_cpu.seq_cache_data();
        const int n = std::min(pos, h.engram_tail_len);
        for (int i = 0; i < n; ++i) {
            sc[size_t(pos - n + i)] = h.engram_tail[size_t(4 - n + i)];
        }
    }

    void capture_engram_tail_for(Dsv41BatchSequenceHandle& h, int pos_after) {
        if (pos_after <= 0) {
            h.engram_tail_len = 0;
            return;
        }
        engram_cpu.ensure_seq_cache_capacity(pos_after + 8);
        const int32_t* sc = engram_cpu.seq_cache_data();
        const int n = std::min(pos_after, 4);
        for (int i = 0; i < n; ++i) {
            h.engram_tail[size_t(4 - n + i)] = sc[size_t(pos_after - n + i)];
        }
        h.engram_tail_len = n;
    }

    void apply_handle_state_to_impl(const Dsv41BatchSequenceHandle& h) {
        cached_tokens = h.history;
        cached_block_salts = h.block_salts;
        win_valid_from_20_39 = h.win_valid_from_20_39;
        mtp_window_seeded = h.mtp_window_seeded;
        exported_radix_blocks = h.exported_radix_blocks;
        exported_radix_key = RadixKey128{h.exported_radix_lo, h.exported_radix_hi};
        engram_anchor_pos = -1;
        engram_anchor_tok = -1;
        eg_next_chunk_prefetched = false;
        eg_prefetched_pos = -1;
        eg_prefetched_m = 0;
        pending_enc_state.reset();
        active_batch_slot = h.slot_id;
        batch_current_history = &h.history;
        batch_current_tok = h.cur_anchor;
        batch_current_img_mask = nullptr;
        batch_current_packer_hashes = nullptr;
        restore_engram_tail_for(h);
    }

    void snapshot_handle_state_from_impl(Dsv41BatchSequenceHandle& h) {
        h.history = cached_tokens;
        h.block_salts = cached_block_salts;
        h.pos = static_cast<int>(h.history.size());
        h.win_valid_from_20_39 = win_valid_from_20_39;
        h.mtp_window_seeded = mtp_window_seeded;
        h.exported_radix_blocks = exported_radix_blocks;
        h.exported_radix_lo = exported_radix_key.lo;
        h.exported_radix_hi = exported_radix_key.hi;
        active_batch_slot = -1;
        batch_current_history = nullptr;
        batch_current_tok = -1;
        batch_current_img_mask = nullptr;
        batch_current_packer_hashes = nullptr;
    }

    bool ticket_is_cancelled(const Dsv41BatchSequenceHandle& h) {
        if (!h.ticket) return false;
        std::lock_guard<std::mutex> lk(h.ticket->mtx);
        return h.ticket->cancelled;
    }

    void deliver_ticket_token(Dsv41BatchSequenceHandle& h, int32_t tok, bool eos) {
        h.stats.completion_tokens = h.generated_tokens;
        if (!h.ticket) return;
        std::lock_guard<std::mutex> lk(h.ticket->mtx);
        h.ticket->stats = h.stats;
        if (h.ticket->cancelled) {
            h.cancelled = true;
            if (!h.ticket->done) {
                h.ticket->done = true;
                h.ticket->ok = false;
            }
            h.ticket->cv.notify_all();
            return;
        }
        if (!eos) h.ticket->tokens.push_back(tok);
        if (eos) {
            h.ticket->done = true;
            h.ticket->ok = true;
        }
        h.ticket->cv.notify_all();
    }

    void complete_handle(Dsv41BatchSequenceHandle& h) {
        h.finished = true;
        h.stats.completion_tokens = h.generated_tokens;
        if (!h.ticket) return;
        std::lock_guard<std::mutex> lk(h.ticket->mtx);
        h.ticket->stats = h.stats;
        if (!h.ticket->done) {
            h.ticket->done = true;
            h.ticket->ok = !h.cancelled && !h.failed && !h.ticket->cancelled;
        }
        h.ticket->cv.notify_all();
    }

    // Clear only this slot's SWA + r=2 state banks (slot 0 aliases the legacy single-sequence banks).
    void clear_batch_slot_banks(int slot_id) {
        if (slot_id < 0 || slot_id >= batch::kMaxBatchSlots) return;
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = ctx[tp];
            for (int b = 0; b < kTotalBlocks; ++b) {
                DSV41_HIP_CHECK(hipMemsetAsync(c.d_win_kv_slot[slot_id][b], 0,
                                               size_t(kWindowSize) * kHeadDim * sizeof(uint16_t),
                                               c.stream));
            }
            for (int r2 = 0; r2 < 3; ++r2) {
                DSV41_HIP_CHECK(hipMemsetAsync(c.d_comp_kv_state_slot[slot_id][r2], 0,
                                               4u * size_t(kHeadDim) * sizeof(float),
                                               c.stream));
            }
            DSV41_HIP_CHECK(hipStreamSynchronize(c.stream));
        }
    }

    // Upload 8 x 20 B = 160 B row-ordered descriptors to all TP3 ranks: descs[m] describes row m of the
    // forward sweep (NOT slot-indexed). Unused trailing entries stay zeroed.
    void upload_batch_descriptors(const std::vector<Dsv41BatchSequenceHandle*>& handles) {
        std::array<batch::BatchDecodeSlotDesc, batch::kMaxBatchSlots> descs{};
        const size_t n_rows = std::min(handles.size(), size_t(batch::kMaxBatchSlots));
        for (size_t m = 0; m < n_rows; ++m) {
            auto* h = handles[m];
            if (!h || h->slot_id < 0 || h->slot_id >= batch::kMaxBatchSlots) continue;
            batch::BatchDecodeSlotDesc d{};
            d.pos = h->pos;
            d.arena_base_tok = h->arena_base_tok;
            d.arena_cap_tok = h->arena_cap_tok;
            d.swa_floor = h->swa_floor;
            d.slot_id = static_cast<std::uint32_t>(h->slot_id);
            descs[m] = d;
        }
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            // Synchronous 160 B upload from a stack descriptor array (safe for pageable host memory).
            DSV41_HIP_CHECK(hipMemcpy(ctx[tp].d_batch_slot_desc, descs.data(), sizeof(descs),
                                      hipMemcpyHostToDevice));
        }
    }

    // CA-21A.1: upload M <= 512 row-ordered descriptors for one batch prefill / SWA replay chunk so
    // the same arena_base_tok-isolated kernel paths cover prefill as well as decode.
    void upload_batch_chunk_descriptors(int slot_id, int arena_base_tok, int arena_cap_tok,
                                        int swa_floor, int pos_base, int M) {
        if (M <= 0) return;
        if (M > kMaxBatchPrefillRows) {
            throw std::runtime_error("upload_batch_chunk_descriptors: M exceeds kMaxBatchPrefillRows");
        }
        std::vector<batch::BatchDecodeSlotDesc> descs(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            batch::BatchDecodeSlotDesc d{};
            d.pos = pos_base + m;
            d.arena_base_tok = arena_base_tok;
            d.arena_cap_tok = arena_cap_tok;
            d.swa_floor = swa_floor;
            d.slot_id = static_cast<std::uint32_t>(slot_id);
            descs[static_cast<size_t>(m)] = d;
        }
        const size_t nbytes = size_t(M) * sizeof(batch::BatchDecodeSlotDesc);
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipMemcpy(ctx[tp].d_batch_chunk_desc, descs.data(), nbytes,
                                      hipMemcpyHostToDevice));
        }
    }

    Dsv41BatchSequenceHandle begin_sequence_locked(const Dsv41BatchRequest& req) {
        if (!batch_runtime_ready || ctx[0].d_win_kv_slot[0][0] == nullptr) {
            throw std::runtime_error("Dsv41 batch begin_sequence: runtime not initialized");
        }
        if (req.prompt_ids.empty()) {
            throw std::invalid_argument("Dsv41 batch begin_sequence: empty prompt");
        }
        if (!req.images.empty()) {
            throw std::runtime_error("Dsv41 batch begin_sequence: multimodal batch requests are not supported in Stage I-M1; use generate()");
        }
        const int P = static_cast<int>(req.prompt_ids.size());
        if (P >= max_seq_len) {
            throw std::runtime_error("Dsv41 batch begin_sequence: prompt length " + std::to_string(P) +
                                     " exceeds max_seq_len " + std::to_string(max_seq_len));
        }
        if (P >= batch_lease_table.per_slot_max_context()) {
            throw std::runtime_error("Dsv41 batch begin_sequence: prompt length " + std::to_string(P) +
                                     " exceeds per-slot arena capacity " +
                                     std::to_string(batch_lease_table.per_slot_max_context()));
        }
        const int slot = batch_lease_table.acquire_slot(req.request_id, 0, 0);
        if (slot < 0) {
            throw std::runtime_error("Dsv41 batch begin_sequence: no free Box3D arena lease slot");
        }
        const auto& lease = batch_lease_table.slot(slot);
        Dsv41BatchSequenceHandle h;
        h.slot_id = slot;
        h.arena_base_tok = lease.arena_base_tok;
        h.arena_cap_tok = lease.arena_cap_tok;
        h.swa_floor = 0;
        h.request_id = req.request_id;
        h.request = req;
        h.history.clear();
        h.block_salts.assign(size_t((P + kRadixBlockTokens - 1) / kRadixBlockTokens), 0ULL);
        h.pos = 0;
        h.prompt_prefill_cursor = 0;
        h.win_valid_from_20_39 = 0;
        h.exported_radix_blocks = 0;
        const RadixKey128 root = root_radix_key();
        h.exported_radix_lo = root.lo;
        h.exported_radix_hi = root.hi;
        h.mtp_window_seeded = false;
        h.cur_anchor = -1;
        h.has_anchor = false;
        h.prefill_done = false;
        h.finished = false;
        h.cancelled = false;
        h.failed = false;
        h.rng_seed = req.params.seed;
        if (req.params.seed != 0) {
            h.rng.seed(req.params.seed);
        } else {
            std::random_device rd;
            h.rng.seed((uint64_t(rd()) << 32) ^ uint64_t(rd()) ^
                       uint64_t(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
        }
        h.engram_tail = {{0, 0, 0, 0}};
        h.engram_tail_len = 0;
        h.stats = Dsv41GenStats{};
        h.stats.prompt_tokens = P;
        h.generated_tokens = 0;
        try {
            clear_batch_slot_banks(slot);
        } catch (...) {
            batch_lease_table.release_slot(slot);
            throw;
        }
        batch_active_slots.fetch_add(1, std::memory_order_relaxed);
        // Slot 0 aliases the legacy SWA/r2 banks; invalidate single-sequence prefix state now.
        invalidate_legacy_state_after_batch();

        // CA-21A.1: per-slot Radix / NVMe .kvblk prefix restore into this slot's global arena slice
        // [arena_base_tok, arena_base_tok + L1). The last 128 tokens are rebuilt with a bounded
        // decoder replay (skip_global_kv_write = true) into d_win_kv_slot[slot_id] so every layer
        // starts decode with a valid SWA window and no cross-slot invalidation for slot_id > 0.
        try {
            const int L_cap = std::max(0, P - kDeepInferKeepTokens);
            const int max_rblks = L_cap / kRadixBlockTokens;
            if (max_rblks > 0) {
                const int arena_block_base = h.arena_base_tok / kRadixBlockTokens;
                int nvme_blk_hits = 0;
                double nvme_blk_read_ms = 0.0;
                const auto t_r0 = std::chrono::steady_clock::now();
                auto radix_hits = lookup_radix_chain(h.request.prompt_ids.data(), max_rblks, nullptr,
                                                     &nvme_blk_hits, &nvme_blk_read_ms,
                                                     /*stream_nvme_to_gpus=*/false);
                const int hit_blks = static_cast<int>(radix_hits.size());
                const int L1 = hit_blks * kRadixBlockTokens;
                if (L1 > 0) {
                    const int L_eff = std::max(0, L1 - kWindowSize);
                    restore_radix_blocks_to_arena(radix_hits, arena_block_base);
                    // Restore the engram 4-gram context at L_eff so the bounded replay's L1/L14
                    // hashes see the true preceding compressed tokens.
                    if (L_eff >= 4) {
                        std::vector<int64_t> tail_hashes;
                        engram_cpu.compute_hashes(h.request.prompt_ids.data() + (L_eff - 4), 4, L_eff - 4,
                                                  nullptr, tail_hashes);
                    }
                    apply_handle_state_to_impl(h);
                    batch_current_history = nullptr;
                    batch_current_tok = -1;
                    batch_current_img_mask = nullptr;
                    batch_current_packer_hashes = nullptr;
                    batch_engram_use_packer = false;
                    batch_row_hashes.clear();
                    const int rep_m = L1 - L_eff;
                    upload_batch_chunk_descriptors(h.slot_id, h.arena_base_tok, h.arena_cap_tok, 0, L_eff, rep_m);
                    forward_backbone_chunk(h.request.prompt_ids.data() + L_eff, L_eff, rep_m,
                                           /*encoder_only=*/false, /*compute_logits_rows=*/0,
                                           /*commit_window_immediately=*/true,
                                           /*capture_dspark_hidden=*/false,
                                           /*chunk_swa_floor=*/L_eff,
                                           /*skip_global_kv_write=*/true,
                                           {}, 0ULL, 0ULL, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, 0, 0, nullptr, ctx[0].d_batch_chunk_desc);
                    capture_engram_tail_for(h, L1);
                    h.history.assign(h.request.prompt_ids.begin(), h.request.prompt_ids.begin() + L1);
                    h.pos = L1;
                    h.prompt_prefill_cursor = L1;
                    h.win_valid_from_20_39 = 0;
                    h.swa_floor = 0;
                    h.exported_radix_blocks = hit_blks;
                    h.exported_radix_lo = radix_hits.back()->key.lo;
                    h.exported_radix_hi = radix_hits.back()->key.hi;
                    h.stats.cached_prefix_tokens = L1;
                    h.stats.radix_hit_tokens = L1;
                    h.stats.swa_replay_tokens = rep_m;
                    if (nvme_blk_hits > 0) {
                        h.stats.nvme_hit_tokens = nvme_blk_hits * kRadixBlockTokens;
                        h.stats.nvme_hydrate_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_r0).count();
                    }
                    if (!batch_lease_table.advance_slot(h.slot_id, L1)) {
                        throw std::runtime_error("Dsv41 batch begin_sequence: arena lease overflow on prefix restore");
                    }
                }
            }
        } catch (...) {
            batch_lease_table.release_slot(slot);
            batch_active_slots.fetch_sub(1, std::memory_order_relaxed);
            throw;
        }
        invalidate_legacy_state_after_batch();
        return h;
    }

    int step_prefill_chunk_locked(Dsv41BatchSequenceHandle& h, int max_chunk_tokens) {
        if (h.finished || h.cancelled || h.failed) return 0;
        if (h.prefill_done) return 0;
        const auto& prompt = h.request.prompt_ids;
        const int P = static_cast<int>(prompt.size());
        const int cursor = h.prompt_prefill_cursor;
        if (cursor >= P) {
            h.prefill_done = true;
            return 0;
        }
        const int cap = std::min({std::max(1, max_chunk_tokens), kMaxChunkM, h.arena_cap_tok - h.pos});
        int chunk = std::min(P - cursor, cap);
        if (chunk <= 0) {
            throw std::runtime_error("Dsv41 batch prefill: arena lease slot exhausted");
        }
        // Keep even token boundaries for r=2 compressor alignment on non-final chunks.
        if (cursor + chunk < P && ((cursor + chunk) & 1) != 0 && chunk > 1) --chunk;
        const bool last = (cursor + chunk == P);
        const auto t0 = std::chrono::steady_clock::now();
        apply_handle_state_to_impl(h);
        batch_current_history = &h.history;
        batch_current_tok = prompt[size_t(cursor)];
        batch_current_img_mask = nullptr;
        batch_current_packer_hashes = nullptr;
        batch_row_hashes.clear();
        batch_engram_use_packer = false;
        // CA-21A.1: arena_base_tok-isolated prefill. M <= 512 row-ordered descriptors carry each
        // token's logical position so global CSA2 / d_index_k / AABB128 / HSI / SWA stay in this slot's slice.
        upload_batch_chunk_descriptors(h.slot_id, h.arena_base_tok, h.arena_cap_tok, h.swa_floor, cursor, chunk);
        forward_backbone_chunk(prompt.data() + cursor, cursor, chunk, false, last ? 1 : 0, true, false,
                               h.swa_floor, false, {}, 0ULL, 0ULL, nullptr, nullptr, nullptr, nullptr,
                               nullptr, 0, 0, nullptr, ctx[0].d_batch_chunk_desc);
        const double dt_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        // CA-21A.1: commit the chunk's prompt tokens into the handle's committed history so `pos`
        // advances, the next chunk's 4-gram tail is correct, and last-chunk repetition penalty sees
        // the full prompt. (CA-21A left history/pos frozen at the restored prefix.)
        cached_tokens.insert(cached_tokens.end(), prompt.begin() + cursor, prompt.begin() + cursor + chunk);
        h.history.insert(h.history.end(), prompt.begin() + cursor, prompt.begin() + cursor + chunk);
        h.pos = cursor + chunk;
        h.prompt_prefill_cursor = cursor + chunk;
        h.stats.prefilled_tokens = h.prompt_prefill_cursor - h.stats.cached_prefix_tokens;
        h.stats.prefill_ms += dt_ms;
        h.stats.fresh_prefill_ms += dt_ms;
        capture_engram_tail_for(h, cursor + chunk);
        if (!batch_lease_table.advance_slot(h.slot_id, chunk)) {
            throw std::runtime_error("Dsv41 batch prefill: arena lease overflow");
        }
        if (last) {
            h.prefill_done = true;
            if (h.request.params.max_new_tokens > 0) {
                const auto ts0 = std::chrono::steady_clock::now();
                float* logits = host_full_logits.data();
                apply_rep_penalty_inplace(logits, cached_tokens, h.request.params.repetition_penalty);
                std::vector<float> probs;
                const int32_t tok = build_probs_and_sample(
                    logits, h.request.params.temperature, h.request.params.top_p, probs, h.rng);
                h.stats.dec_sample_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ts0).count();
                h.cur_anchor = tok;
                h.has_anchor = true;
                h.generated_tokens = 1;
                const bool eos = (tok == Dsv41SpecialTokens::kEos);
                deliver_ticket_token(h, tok, eos);
                if (eos || h.generated_tokens >= h.request.params.max_new_tokens) {
                    h.finished = true;
                    complete_handle(h);
                }
            } else {
                h.finished = true;
                complete_handle(h);
            }
        }
        snapshot_handle_state_from_impl(h);
        invalidate_legacy_state_after_batch();
        return chunk;
    }

    void step_decode_coalesced_locked(Dsv41BatchSequenceHandle* const* active_handles, int b_active,
                                      bool allow_microspec2) {
        if (b_active <= 0 || active_handles == nullptr) return;
        std::vector<Dsv41BatchSequenceHandle*> rows;
        rows.reserve(static_cast<size_t>(b_active));
        for (int i = 0; i < b_active; ++i) {
            auto* h = active_handles[i];
            if (!h || h->finished || h->cancelled || h->failed) continue;
            if (!h->prefill_done || !h->has_anchor) continue;
            if (h->generated_tokens >= h->request.params.max_new_tokens) {
                h->finished = true;
                complete_handle(*h);
                continue;
            }
            if (ticket_is_cancelled(*h)) {
                h->cancelled = true;
                continue;
            }
            rows.push_back(h);
        }
        if (rows.empty()) return;
        const int b_act = static_cast<int>(rows.size());
        // Adaptive wave budget from the pre-staged scheduler header. Stage I-M2B executes ONE
        // batched M = B_active sweep; 2-token micro-speculation verify (M = 2*B_active <= 8) is
        // left as a documented residual, so the wave budget is consulted for telemetry only.
        const int per_slot_verify_rows = batch::select_per_slot_verify_rows(b_act, allow_microspec2);
        (void)per_slot_verify_rows;

        // CA-21A.1: B_active == 1 on slot 0 (legacy arena base 0) keeps the exact legacy M=1 path;
        // every other case (B_active > 1, or a lone row in a non-zero arena slot) runs the single
        // batched M = B_active sweep with per-row descriptors.
        const bool desc_sweep = (b_act > 1) || (rows[0]->slot_id != 0);

        // Sample one row's next token from its own host_full_logits row, commit the token that was
        // processed at `h->pos`, advance history/pos, deliver the ticket token, and advance the lease.
        auto sample_and_commit_row = [&](Dsv41BatchSequenceHandle* h, float* logits_row,
                                         const std::chrono::steady_clock::time_point& trow0) {
            if (h->finished || h->cancelled || h->failed) return;
            if (ticket_is_cancelled(*h)) {
                h->cancelled = true;
                return;
            }
            const auto ts0 = std::chrono::steady_clock::now();
            apply_rep_penalty_inplace(logits_row, h->history, h->request.params.repetition_penalty);
            std::vector<float> probs;
            const int32_t next_tok = build_probs_and_sample(
                logits_row, h->request.params.temperature, h->request.params.top_p, probs, h->rng);
            h->stats.dec_sample_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - ts0).count();
            h->history.push_back(h->cur_anchor);
            h->pos += 1;
            h->generated_tokens += 1;
            h->cur_anchor = next_tok;
            h->has_anchor = true;
            const bool eos = (next_tok == Dsv41SpecialTokens::kEos);
            deliver_ticket_token(*h, next_tok, eos);
            if (eos || h->generated_tokens >= h->request.params.max_new_tokens) {
                h->finished = true;
                complete_handle(*h);
            }
            h->stats.decode_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - trow0).count();
            if (!batch_lease_table.advance_slot(h->slot_id, 1)) {
                h->failed = true;
                h->finished = true;
            }
        };

        if (desc_sweep) {
            // Per-row exact 48 engram hashes (24 L1 + 24 L14) so row m's 4-gram never bleeds.
            batch_row_hashes.assign(size_t(b_act) * 48u, 0);
            const bool eg_tables = engram_cpu.has_table_shard(0) || engram_cpu.has_table_shard(1);
            if (eg_tables) {
                std::vector<int64_t> row_h;
                for (int i = 0; i < b_act; ++i) {
                    auto* h = rows[static_cast<size_t>(i)];
                    restore_engram_tail_for(*h);
                    engram_cpu.compute_hashes(&h->cur_anchor, 1, h->pos, nullptr, row_h);
                    const size_t n_copy = std::min(row_h.size(), size_t(48));
                    if (n_copy > 0) {
                        std::memcpy(batch_row_hashes.data() + size_t(i) * 48u, row_h.data(),
                                    n_copy * sizeof(int64_t));
                    }
                    capture_engram_tail_for(*h, h->pos + 1);
                }
            } else {
                std::vector<batch::EngramSlot4Gram> grams(static_cast<size_t>(b_act));
                for (int i = 0; i < b_act; ++i) {
                    auto* h = rows[static_cast<size_t>(i)];
                    grams[static_cast<size_t>(i)] = batch::EngramBatch4GramPacker::extract_from_history(
                        h->history, h->cur_anchor, h->pos, uint8_t(0));
                }
                batch_engram_packer_hashes.assign(static_cast<size_t>(b_act) * size_t(batch::kEngramHeads), 0);
                batch::EngramBatch4GramPacker::compute_hashes_batched(
                    grams.data(), b_act, batch_engram_packer_hashes.data());
                for (int i = 0; i < b_act; ++i) {
                    const int64_t* rh = batch_engram_packer_hashes.data() +
                                        static_cast<size_t>(i) * size_t(batch::kEngramHeads);
                    for (int l = 0; l < 2; ++l) {
                        std::memcpy(batch_row_hashes.data() + size_t(i) * 48u + size_t(l) * 24u, rh,
                                    24u * sizeof(int64_t));
                    }
                }
            }
            batch_engram_packer_hashes.clear();
            batch_engram_use_packer = true;
            upload_batch_descriptors(rows);
            std::vector<int32_t> toks(static_cast<size_t>(b_act));
            int base_pos = rows[0]->pos;
            int min_swa_floor = rows[0]->swa_floor;
            for (int i = 0; i < b_act; ++i) {
                auto* h = rows[static_cast<size_t>(i)];
                toks[static_cast<size_t>(i)] = h->cur_anchor;
                base_pos = std::min(base_pos, h->pos);
                min_swa_floor = std::min(min_swa_floor, h->swa_floor);
            }
            batch_current_history = nullptr;
            batch_current_tok = -1;
            batch_current_img_mask = nullptr;
            batch_current_packer_hashes = nullptr;
            const auto trow0 = std::chrono::steady_clock::now();
            const auto tb0 = std::chrono::steady_clock::now();
            forward_backbone_chunk(toks.data(), base_pos, b_act, false, b_act, true, false,
                                   min_swa_floor, false, {}, 0ULL, 0ULL, nullptr, nullptr, nullptr, nullptr,
                                   nullptr, 0, 0, nullptr, ctx[0].d_batch_slot_desc);
            const auto tb1 = std::chrono::steady_clock::now();
            const double sweep_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            for (int i = 0; i < b_act; ++i) {
                auto* h = rows[static_cast<size_t>(i)];
                h->stats.dec_backbone_ms += sweep_ms;
                float* logits_row = host_full_logits.data() + size_t(i) * size_t(kVocabSize);
                sample_and_commit_row(h, logits_row, trow0);
            }
        } else {
            // Legacy B_active == 1, slot 0 (arena base 0): exact baseline M=1 call.
            auto* h = rows[0];
            batch_engram_packer_hashes.clear();
            batch_row_hashes.clear();
            batch_engram_use_packer = false;
            const auto trow0 = std::chrono::steady_clock::now();
            apply_handle_state_to_impl(*h);
            const int pos = h->pos;
            const int32_t tok = h->cur_anchor;
            batch_current_history = &h->history;
            batch_current_tok = tok;
            batch_current_img_mask = nullptr;
            batch_current_packer_hashes = nullptr;
            const auto tb0 = std::chrono::steady_clock::now();
            forward_backbone_chunk(&tok, pos, 1, false, 1, true, false, h->swa_floor, false);
            const auto tb1 = std::chrono::steady_clock::now();
            h->stats.dec_backbone_ms += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            capture_engram_tail_for(*h, pos + 1);
            sample_and_commit_row(h, host_full_logits.data(), trow0);
        }
        reset_batch_tick_state();
        batch_coalesced_steps.fetch_add(1ULL, std::memory_order_relaxed);
        batch_width_sum.fetch_add(static_cast<std::uint64_t>(b_act), std::memory_order_relaxed);
        batch_width_count.fetch_add(1ULL, std::memory_order_relaxed);
        invalidate_legacy_state_after_batch();
    }

    void finish_sequence_locked(Dsv41BatchSequenceHandle& h) {
        if (h.slot_id >= 0) {
            batch_lease_table.release_slot(h.slot_id);
            batch_active_slots.fetch_sub(1, std::memory_order_relaxed);
            h.slot_id = -1;
        }
        h.finished = true;
        if (h.ticket) {
            std::lock_guard<std::mutex> lk(h.ticket->mtx);
            h.ticket->stats = h.stats;
            if (!h.ticket->done) {
                h.ticket->done = true;
                h.ticket->ok = !h.cancelled && !h.failed && !h.ticket->cancelled;
            }
            h.ticket->cv.notify_all();
        }
        h.ticket.reset();
    }

    void batch_configure(int max_batch_slots, bool allow_microspec2) {
        if (max_batch_slots < 1 || max_batch_slots > batch::kMaxBatchSlots) {
            throw std::invalid_argument("configure_continuous_batch: max_batch_slots outside [1..8]");
        }
        // Serialize against an in-flight scheduler tick before touching the lease table.
        std::lock_guard<std::mutex> exec_lk(batch_exec_mtx);
        if (max_batch_slots > 1) {
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = ctx[tp];
                if (c.d_win_kv_bank_slab == nullptr) {
                    c.d_win_kv_bank_slab = alloc_gpu_buf<uint16_t>(
                        size_t(max_batch_slots - 1) * kWinKvSlabElems, c.device_allocs, true);
                    for (int slot = 1; slot < max_batch_slots; ++slot) {
                        for (int b = 0; b < kTotalBlocks; ++b) {
                            c.d_win_kv_slot[slot][b] = c.d_win_kv_bank_slab +
                                size_t(slot - 1) * kWinKvSlabElems + size_t(b) * kWindowSize * kHeadDim;
                        }
                    }
                }
                if (c.d_comp_kv_state_bank_slab == nullptr) {
                    c.d_comp_kv_state_bank_slab = alloc_gpu_buf<float>(
                        size_t(max_batch_slots - 1) * kCompStateSlabElems, c.device_allocs, true);
                    for (int slot = 1; slot < max_batch_slots; ++slot) {
                        for (int r2 = 0; r2 < 3; ++r2) {
                            c.d_comp_kv_state_slot[slot][r2] = c.d_comp_kv_state_bank_slab +
                                size_t(slot - 1) * kCompStateSlabElems + size_t(r2 * 4) * kHeadDim;
                        }
                    }
                }
            }
            DSV41_HIP_CHECK(hipSetDevice(0));
        }
        {
            std::lock_guard<std::mutex> lk(batch_mtx);
            if (batch_active_slots.load(std::memory_order_relaxed) > 0) {
                throw std::logic_error("configure_continuous_batch: cannot reconfigure while batch slots are active");
            }
            batch_lease_table.reconfigure(max_batch_slots, batch::kGlobalArenaTotalTokens);
            batch_b_max.store(max_batch_slots, std::memory_order_relaxed);
            batch_allow_microspec2.store(allow_microspec2, std::memory_order_relaxed);
            batch_arena_cap_tok.store(batch_lease_table.per_slot_max_context(), std::memory_order_relaxed);
            if (max_batch_slots > 1 && !batch_worker_started.load(std::memory_order_relaxed)) {
                batch_stop = false;
                batch_worker_thread = std::thread([this]() { batch_worker_loop(); });
                batch_worker_started.store(true, std::memory_order_relaxed);
            }
        }
        batch_cv.notify_all();
    }

    std::shared_ptr<Dsv41BatchTicket> batch_submit(const Dsv41BatchRequest& req) {
        if (req.prompt_ids.empty()) return nullptr;
        if (!req.images.empty()) return nullptr;
        if (!batch_worker_started.load(std::memory_order_relaxed)) return nullptr;
        // Requests that cannot fit a single per-slot Box3D lease fall back to generate().
        const std::int64_t arena_cap = static_cast<std::int64_t>(batch_arena_cap_tok.load(std::memory_order_relaxed));
        const std::int64_t need_tokens = static_cast<std::int64_t>(req.prompt_ids.size()) +
                                         static_cast<std::int64_t>(std::max(0, req.params.max_new_tokens));
        if (need_tokens > arena_cap) return nullptr;
        auto ticket = std::make_shared<Dsv41BatchTicket>();
        {
            std::lock_guard<std::mutex> lk(batch_mtx);
            if (!batch_worker_started.load(std::memory_order_relaxed)) return nullptr;
            if (batch_queue.size() >= 64u) return nullptr;
            ticket->ticket_id = batch_next_ticket_id++;
            ticket->request_id = (req.request_id != 0) ? req.request_id : batch_next_request_id++;
            BatchQueuedRequest q;
            q.ticket = ticket;
            q.request = req;
            q.request.request_id = ticket->request_id;
            batch_queue.push_back(std::move(q));
        }
        batch_cv.notify_all();
        return ticket;
    }

    void batch_cancel(const std::shared_ptr<Dsv41BatchTicket>& ticket) {
        if (!ticket) return;
        {
            std::lock_guard<std::mutex> lk(ticket->mtx);
            if (ticket->done) return;  // idempotent on already-completed tickets
            ticket->cancelled = true;
            ticket->done = true;
            ticket->ok = false;
            ticket->cv.notify_all();
        }
        {
            std::lock_guard<std::mutex> lk(batch_mtx);
            for (auto it = batch_queue.begin(); it != batch_queue.end(); ++it) {
                if (it->ticket && it->ticket->ticket_id == ticket->ticket_id) {
                    batch_queue.erase(it);
                    break;
                }
            }
        }
        batch_cv.notify_all();
    }

    Dsv41BatchTelemetry batch_get_telemetry() const {
        Dsv41BatchTelemetry t;
        t.active_slots = batch_active_slots.load(std::memory_order_relaxed);
        t.b_max_slots = batch_b_max.load(std::memory_order_relaxed);
        t.coalesced_steps = batch_coalesced_steps.load(std::memory_order_relaxed);
        const std::uint64_t cnt = batch_width_count.load(std::memory_order_relaxed);
        t.mean_width = (cnt > 0)
            ? (static_cast<double>(batch_width_sum.load(std::memory_order_relaxed)) / static_cast<double>(cnt))
            : 0.0;
        t.arena_cap_tok = batch_arena_cap_tok.load(std::memory_order_relaxed);
        return t;
    }

    void batch_process_tick() {
        std::unique_lock<std::mutex> exec_lk(batch_exec_mtx);
        std::vector<BatchQueuedRequest> admits;
        {
            std::lock_guard<std::mutex> lk(batch_mtx);
            const int b_max = batch_b_max.load(std::memory_order_relaxed);
            while (!batch_queue.empty() &&
                   static_cast<int>(batch_active_handles.size() + admits.size()) < b_max) {
                admits.push_back(std::move(batch_queue.front()));
                batch_queue.pop_front();
            }
        }
        for (auto& q : admits) {
            bool cancelled = false;
            {
                std::lock_guard<std::mutex> tlk(q.ticket->mtx);
                cancelled = q.ticket->cancelled;
                if (cancelled && !q.ticket->done) {
                    q.ticket->done = true;
                    q.ticket->ok = false;
                    q.ticket->cv.notify_all();
                }
            }
            if (cancelled) continue;
            try {
                Dsv41BatchSequenceHandle h = begin_sequence_locked(q.request);
                h.ticket = q.ticket;
                h.request_id = q.ticket->request_id;
                h.request.request_id = q.ticket->request_id;
                batch_active_handles.push_back(std::move(h));
            } catch (const std::exception&) {
                std::lock_guard<std::mutex> tlk(q.ticket->mtx);
                q.ticket->done = true;
                q.ticket->ok = false;
                q.ticket->cv.notify_all();
            }
        }
        // Interleave one <= 512-token prefill chunk per admitted slot.
        for (auto& h : batch_active_handles) {
            if (h.finished || h.cancelled || h.failed) continue;
            if (ticket_is_cancelled(h)) {
                h.cancelled = true;
                continue;
            }
            if (!h.prefill_done) {
                try {
                    (void)step_prefill_chunk_locked(h, 512);
                } catch (const std::exception&) {
                    h.failed = true;
                    h.finished = true;
                }
            }
        }
        // Coalesce one decode tick across all prefill-complete slots.
        std::vector<Dsv41BatchSequenceHandle*> rows;
        for (auto& h : batch_active_handles) {
            if (h.finished || h.cancelled || h.failed || !h.prefill_done || !h.has_anchor) continue;
            if (ticket_is_cancelled(h)) {
                h.cancelled = true;
                continue;
            }
            if (h.generated_tokens >= h.request.params.max_new_tokens) {
                h.finished = true;
                complete_handle(h);
                continue;
            }
            rows.push_back(&h);
        }
        if (!rows.empty()) {
            try {
                step_decode_coalesced_locked(rows.data(), static_cast<int>(rows.size()),
                                             batch_allow_microspec2.load(std::memory_order_relaxed));
            } catch (const std::exception&) {
                for (auto* h : rows) {
                    h->failed = true;
                    h->finished = true;
                }
            }
        }
        for (auto& h : batch_active_handles) {
            if (h.finished || h.cancelled || h.failed || ticket_is_cancelled(h)) {
                if (ticket_is_cancelled(h)) h.cancelled = true;
                finish_sequence_locked(h);
            }
        }
        batch_active_handles.erase(
            std::remove_if(batch_active_handles.begin(), batch_active_handles.end(),
                           [](const Dsv41BatchSequenceHandle& h) {
                               return h.finished || h.cancelled || h.failed;
                           }),
            batch_active_handles.end());
        invalidate_legacy_state_after_batch();
    }

    void batch_worker_loop() {
        for (;;) {
            bool stop = false;
            {
                std::unique_lock<std::mutex> lk(batch_mtx);
                batch_cv.wait(lk, [&]() {
                    return batch_stop ||
                           (batch_runtime_ready && (!batch_queue.empty() || !batch_active_handles.empty()));
                });
                stop = batch_stop;
                if (stop) {
                    for (auto& q : batch_queue) {
                        if (!q.ticket) continue;
                        std::lock_guard<std::mutex> tlk(q.ticket->mtx);
                        q.ticket->cancelled = true;
                        q.ticket->done = true;
                        q.ticket->ok = false;
                        q.ticket->cv.notify_all();
                    }
                    batch_queue.clear();
                } else if (!batch_runtime_ready) {
                    continue;
                }
            }
            if (stop) {
                std::lock_guard<std::mutex> ex(batch_exec_mtx);
                for (auto& h : batch_active_handles) {
                    h.cancelled = true;
                    finish_sequence_locked(h);
                }
                batch_active_handles.clear();
                break;
            }
            try {
                batch_process_tick();
            } catch (const std::exception&) {
                // A GPU-level failure invalidates every in-flight ticket; release their leases.
                std::lock_guard<std::mutex> ex(batch_exec_mtx);
                for (auto& h : batch_active_handles) {
                    h.failed = true;
                    finish_sequence_locked(h);
                }
                batch_active_handles.clear();
            }
        }
    }
};

Dsv41Runtime::Dsv41Runtime() : impl_(std::make_unique<Impl>()) {}
Dsv41Runtime::~Dsv41Runtime() {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    impl_.reset();
}

// ============================================================================
// Wave 13 / Stage I-M1 (CA-21A) Continuous B=4..8 Decode Batching public entry points
// ============================================================================

void Dsv41Runtime::configure_continuous_batch(int max_batch_slots, bool allow_microspec2) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) throw std::runtime_error("Dsv41Runtime::configure_continuous_batch: runtime not constructed");
    impl_->batch_configure(max_batch_slots, allow_microspec2);
}

bool Dsv41Runtime::continuous_batch_enabled() const noexcept {
    return impl_ && impl_->batch_worker_started.load(std::memory_order_relaxed);
}

std::shared_ptr<Dsv41BatchTicket> Dsv41Runtime::submit_batch_request(const Dsv41BatchRequest& req) {
    if (!impl_) return nullptr;
    return impl_->batch_submit(req);
}

void Dsv41Runtime::cancel_batch_request(const std::shared_ptr<Dsv41BatchTicket>& ticket) {
    if (!impl_) return;
    impl_->batch_cancel(ticket);
}

Dsv41BatchTelemetry Dsv41Runtime::batch_telemetry() const {
    if (!impl_) return Dsv41BatchTelemetry{};
    return impl_->batch_get_telemetry();
}

Dsv41BatchSequenceHandle Dsv41Runtime::begin_sequence(const Dsv41BatchRequest& req) {
    if (!impl_) throw std::runtime_error("Dsv41Runtime::begin_sequence: runtime not constructed");
    std::lock_guard<std::mutex> lk(impl_->batch_exec_mtx);
    return impl_->begin_sequence_locked(req);
}

int Dsv41Runtime::step_prefill_chunk(Dsv41BatchSequenceHandle& handle, int max_chunk_tokens) {
    if (!impl_) return 0;
    std::lock_guard<std::mutex> lk(impl_->batch_exec_mtx);
    return impl_->step_prefill_chunk_locked(handle, max_chunk_tokens);
}

void Dsv41Runtime::step_decode_coalesced(Dsv41BatchSequenceHandle* const* active_handles, int b_active,
                                         bool allow_microspec2) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->batch_exec_mtx);
    impl_->step_decode_coalesced_locked(active_handles, b_active, allow_microspec2);
}

void Dsv41Runtime::finish_sequence(Dsv41BatchSequenceHandle& handle) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->batch_exec_mtx);
    impl_->finish_sequence_locked(handle);
    impl_->invalidate_legacy_state_after_batch();
}

void Dsv41Runtime::reset_session_cache() {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_ && ready_) {
        std::lock_guard<std::mutex> blk(impl_->batch_exec_mtx);
        // Do not tear down shared GPU KV while continuous-batch slots are live.
        if (impl_->batch_active_slots.load(std::memory_order_relaxed) > 0) return;
        impl_->encoder_state_map.clear();
        impl_->encoder_state_fifo.clear();
        std::fill(impl_->gpu_slot_radix_keys.begin(), impl_->gpu_slot_radix_keys.end(), RadixKey128{});
        impl_->clear_gpu_kv_state();
    }
}

void Dsv41Runtime::set_sync_timers(bool enable) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) {
        impl_->sync_timers = enable;
    }
}

void Dsv41Runtime::set_dual_stream_overlap(bool enable) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) {
        impl_->dual_stream_overlap = enable;
    }
}

void Dsv41Runtime::set_dspark_tree_width(int width_mode) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) {
        if (width_mode == 8) {
            impl_->tree_width_mode = Dsv41TreeWidthMode::Fixed8;
        } else if (width_mode == 16) {
            impl_->tree_width_mode = Dsv41TreeWidthMode::Fixed16;
        } else {
            impl_->tree_width_mode = Dsv41TreeWidthMode::Auto;
        }
    }
}

void Dsv41Runtime::set_dspark_tree16_max_context(int max_ctx) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) {
        impl_->tree16_max_context = std::max(0, max_ctx);
    }
}

void Dsv41Runtime::set_dspark_static_m8(bool enable) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) {
        impl_->tree_static_m8 = enable;
    }
}

void Dsv41Runtime::set_dspark_dyn8_max_depth(int max_depth) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) {
        impl_->tree_dyn8_max_depth = std::clamp(max_depth, 2, 5);
    }
}

void Dsv41Runtime::set_expert_perm_overlay(const std::string& overlay_path) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    if (overlay_path.empty()) {
        impl_->expert_perm_disabled = true;
        impl_->expert_perm_overlay_path.clear();
        if (ready_) {
            impl_->apply_identity_expert_perm_all_ranks();
            impl_->model_overlay_uuid = compute_model_overlay_uuid(
                impl_->mi50_packed_root_saved, impl_->rarebal_overlay_path_saved, "");
            impl_->exported_radix_key = impl_->model_overlay_uuid;
        }
    } else {
        impl_->expert_perm_disabled = false;
        impl_->expert_perm_overlay_path = overlay_path;
        if (ready_) {
            SafetensorsMmap st(overlay_path);
            impl_->apply_expert_perm_from_safetensors(st, overlay_path);
            impl_->model_overlay_uuid = compute_model_overlay_uuid(
                impl_->mi50_packed_root_saved, impl_->rarebal_overlay_path_saved, overlay_path);
            impl_->exported_radix_key = impl_->model_overlay_uuid;
        }
    }
}

void Dsv41Runtime::set_hlut3_mtp_overlay(const std::string& overlay_path) {
    (void)overlay_path;
}

void Dsv41Runtime::set_hlut3_dev3_overlay(const std::string& overlay_path, int dev_id) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    (void)overlay_path;
    impl_->hlut3_dev3_id = dev_id;
}

void Dsv41Runtime::set_hlut3_dev4_overlay(const std::string& overlay_path, int dev_id) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    (void)overlay_path;
    impl_->hlut3_dev4_id = dev_id;
}

void Dsv41Runtime::set_hlut3_tp3_overlay(const std::string& overlay_path) {
    (void)overlay_path;
}

void Dsv41Runtime::set_experts_hlut4_dir(const std::string& dir_path) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) impl_->experts_hlut4_dir = dir_path;
}

void Dsv41Runtime::set_experts_e8_rans4_dir(const std::string& dir_path) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) impl_->experts_e8_rans4_dir = dir_path;
}

void Dsv41Runtime::set_engram_mode(const std::string& mode) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    if (mode == "tier1_e8_hifi8" || mode == "e8_hifi8" || mode == "tier1") {
        impl_->engram_cpu.set_tier_mode(Dsv41EngramTierMode::Tier1E8HiFi8);
    } else if (mode == "raw_bf16" || mode == "raw" || mode.empty()) {
        impl_->engram_cpu.set_tier_mode(Dsv41EngramTierMode::RawFp8Mmap);
    } else {
        throw std::invalid_argument("Unsupported --engram-mode: " + mode + " (expected raw_bf16 or tier1_e8_hifi8)");
    }
}

const char* Dsv41Runtime::engram_mode() const noexcept {
    return impl_ ? impl_->engram_cpu.tier_mode_name() : "raw_bf16";
}

double Dsv41Runtime::engram_resident_gib() const noexcept {
    return impl_ ? (double(impl_->engram_cpu.resident_bytes()) / 1073741824.0) : 0.0;
}

double Dsv41Runtime::engram_freed_gib() const noexcept {
    return impl_ ? (double(impl_->engram_cpu.freed_bytes()) / 1073741824.0) : 0.0;
}

void Dsv41Runtime::set_e8_rans4_overlay(const std::string& overlay_path) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) impl_->e8_rans4_overlay_path = overlay_path;
}

bool Dsv41Runtime::e8_rans4_active() const noexcept {
    return impl_ && impl_->e8_rans4_active;
}

bool Dsv41Runtime::e8_rans4_moe_layers_all() const noexcept {
    return impl_ && impl_->e8_rans4_moe_layers_all;
}

uint32_t Dsv41Runtime::hlut4_tensors_loaded() const noexcept {
    return impl_ ? impl_->hlut4_tensors_loaded : 0u;
}

uint32_t Dsv41Runtime::wht128_tensors_loaded() const noexcept {
    return impl_ ? impl_->wht128_tensors_loaded : 0u;
}

uint32_t Dsv41Runtime::e8_rans4_tensors_active() const noexcept {
    return impl_ ? impl_->e8_rans4_tensors_active : 0u;
}

uint64_t Dsv41Runtime::e8_rans4_live_calls() const noexcept {
    return impl_ ? impl_->e8_rans4_live_calls.load(std::memory_order_relaxed) : 0ULL;
}

uint32_t Dsv41Runtime::bf16_spine_tensors() const noexcept {
    return impl_ ? impl_->bf16_spine_tensors : 0u;
}

void Dsv41Runtime::set_router_perm_path(const std::string& perm_bin_path) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) impl_->router_perm_bin_path = perm_bin_path;
}

void Dsv41Runtime::set_wave11_tiers(int tp3_cnt, int dev3_cnt, int dev4_cnt,
                                    int p150_cnt, int ddr4_cnt, int ddr4_threads) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    impl_->w11_tp3_cnt      = std::max(0, tp3_cnt);
    impl_->w11_dev3_cnt     = std::max(0, dev3_cnt);
    impl_->w11_dev4_cnt     = std::max(0, dev4_cnt);
    impl_->w11_p150_cnt     = std::max(0, p150_cnt);
    impl_->w11_ddr4_cnt     = std::max(0, ddr4_cnt);
    impl_->w11_ddr4_threads = std::clamp(ddr4_threads, 1, 32);
}

void Dsv41Runtime::set_p150_decode_experts(int p150_decode_cnt) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    impl_->w11_p150_decode_cnt = std::max(0, p150_decode_cnt);
}

void Dsv41Runtime::set_dump_router_stats(const std::string& stats_json_path, const std::string& out_perm_bin_path) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    impl_->router_stats_json_path = stats_json_path;
    impl_->router_stats_perm_bin_path = out_perm_bin_path;
    impl_->collect_router_stats = (!stats_json_path.empty() || !out_perm_bin_path.empty());
    for (int l = 0; l < kNumLayers; ++l) {
        for (int e = 0; e < kBackboneExperts; ++e) {
            impl_->router_hit_hist[size_t(l)][size_t(e)].store(0ULL, std::memory_order_relaxed);
        }
    }
    if (impl_->collect_router_stats) {
        std::printf("[DSV41_W11] Router stats profiling ENABLED: json=%s perm_bin=%s\n",
                    stats_json_path.c_str(), out_perm_bin_path.c_str());
        std::fflush(stdout);
    }
}

bool Dsv41Runtime::flush_router_stats() {
    // Lock-free atomic snapshot (router_hit_hist uses std::atomic<uint64_t> -> 0 gen_mtx_ contention!)
    return impl_ ? impl_->flush_router_stats_locked() : false;
}

void Dsv41Runtime::set_draft_cold_coalesce_thresh(float thresh) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    impl_->draft_cold_coalesce_thresh = std::clamp(thresh, 0.0f, 0.25f);
    if (impl_->draft_cold_coalesce_thresh > 0.0f) {
        std::printf("[DSV41_W11] Token-0/1-exact draft cold-tail coalescer ENABLED (w_thresh=%.4f, 0.000000 nats target drift)\n",
                    impl_->draft_cold_coalesce_thresh);
        std::fflush(stdout);
    }
}

void Dsv41Runtime::set_ced_prefill_exact(bool exact) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    impl_->ced_prefill_exact = exact;
    std::printf("[DSV41_W11] CED prefill mode=%s (KEEP_TOKENS=%d)\n",
                exact ? "exact" : "compact140", kDeepInferKeepTokens);
    std::fflush(stdout);
}

void Dsv41Runtime::set_rocblas_prefill(bool enable) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    impl_->rocblas_prefill_enabled = enable;
    std::printf("[DSV41_RT] Wave 9.3 rocBLAS FP16->FP32 prefill %s (expert_thresh=%d)\n",
                enable ? "ENABLED" : "DISABLED", impl_->rocblas_expert_thresh);
    std::fflush(stdout);
}

void Dsv41Runtime::set_rocblas_expert_thresh(int thresh) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    impl_->rocblas_expert_thresh = std::max(4, thresh);
    std::printf("[DSV41_RT] Wave 9.3 rocBLAS expert bucket threshold set to %d\n",
                impl_->rocblas_expert_thresh);
    std::fflush(stdout);
}

void Dsv41Runtime::set_rocblas_hlut2_thresh(int thresh) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    impl_->rocblas_hlut2_thresh = std::max(4, thresh);
    std::printf("[DSV41_RT] Wave 9.3 rocBLAS HLUT2 bucket threshold set to %d\n",
                impl_->rocblas_hlut2_thresh);
    std::fflush(stdout);
}

void Dsv41Runtime::set_dspark_tree8_conf_thresh(float thresh) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    impl_->dspark_tree8_conf_thresh = std::clamp(thresh, 0.0f, 1.0f);
}

void Dsv41Runtime::set_dspark_chain_max_b(int max_b) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_) return;
    impl_->dspark_chain_max_b = std::clamp(max_b, 1, kDSparkBlockSize);
}

void Dsv41Runtime::set_csa2_shared_tree8(bool enable) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) {
        impl_->csa2_shared_tree8 = enable;
    }
}

void Dsv41Runtime::set_nvme_kv_cache(const std::string& cache_dir, double max_gb) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) {
        const uint64_t max_bytes = (max_gb > 0.0)
            ? static_cast<uint64_t>(max_gb * double(1ULL << 30))
            : 0ULL;
        // Wave 13 / Stage I-M4 (CA-21D): bind the 15,728,640 B P150A L1 KDL EST reserve and select
        // the 8,192 B v3 superpage sidecar path (or the --kvblk-v2 fallback) before configuring.
        impl_->kdl_est_bind_reserve();
        impl_->nvme_store.configure(cache_dir, max_bytes);
        if (impl_->nvme_store.enabled()) {
            const bool v3_on = impl_->kvblk_v3_enabled.load(std::memory_order_relaxed);
            size_t est_reserve = 0u;
            {
                std::lock_guard<std::mutex> elk(impl_->kdl_est_mtx);
                est_reserve = impl_->kdl_est_locked().l1_reserve_bytes();
            }
            std::printf("[DSV41_RT] NVMe CSA2 KV Cache ENABLED: dir=%s cap=%.2f GiB (cur=%.2f MiB) kvblk_v3=%s kvblk_v2_fallback=%s kdl_est_reserve=%zu B\n",
                        cache_dir.c_str(),
                        double(max_bytes) / double(1ULL << 30),
                        double(impl_->nvme_store.total_bytes()) / double(1ULL << 20),
                        v3_on ? "on" : "off(--kvblk-v2)",
                        v3_on ? "v2-authoritative" : "v2-only",
                        est_reserve);
            std::fflush(stdout);
        }
    }
}

void Dsv41Runtime::flush_nvme_kv_cache() {
    if (!impl_) return;
    std::unique_lock<std::mutex> lk(impl_->nvme_mtx);
    impl_->nvme_drained_cv.wait(lk, [&]() {
        return impl_->stop_workers ||
               (impl_->nvme_write_queue.empty() &&
                impl_->nvme_touch_queue.empty() &&
                !impl_->nvme_writing_active);
    });
    lk.unlock();
    // Wave 13 / Stage I-M4 (CA-21D): flush-time invariant audit of the live KDL EST and v3 superpages.
    stage_i_m4::EstInvariantAudit audit{};
    bool est_present = false;
    {
        std::lock_guard<std::mutex> elk(impl_->kdl_est_mtx);
        if (impl_->kdl_est_sync) {
            audit = impl_->kdl_est_sync->audit_invariants();
            est_present = true;
        }
    }
    if (est_present) {
        std::printf("[DSV41_RT] KDL EST flush: reserve_bytes=%zu bound=%zu taint_exec_dot_max=%.6f "
                    "immutable_prefix_bytes_mutated=%zu v3_writes=%llu v3_reads=%llu v3_immutable_refusals=%llu all_pass=%d\n",
                    audit.reserve_bytes, audit.bound_entries, audit.taint_exec_dot_max,
                    audit.immutable_prefix_bytes_mutated,
                    static_cast<unsigned long long>(impl_->nvme_store.kvblk_v3_writes()),
                    static_cast<unsigned long long>(impl_->nvme_store.kvblk_v3_reads()),
                    static_cast<unsigned long long>(impl_->nvme_store.kvblk_v3_immutable_refusals()),
                    audit.all_pass ? 1 : 0);
        std::fflush(stdout);
    }
}

void Dsv41Runtime::set_applied_ontology_digest(uint64_t op_lo, uint64_t op_hi) {
    if (not impl_) return;
    std::lock_guard<std::mutex> lk(gen_mtx_);
    impl_->nvme_store.set_ontology_digest(op_lo, op_hi);
    impl_->exported_radix_key = impl_->root_radix_key();
    if (op_lo not_eq 0ULL || op_hi not_eq 0ULL) {
        size_t loaded_tsafe = 0U;
        std::string root_dir = impl_->mi50_packed_root_saved;
        const size_t sl = root_dir.find_last_of('/');
        const std::string ov_p = (sl not_eq std::string::npos && root_dir.substr(sl) == "/spine")
                                     ? (root_dir.substr(0U, sl) + "/applied_ontology_overlay.safetensors")
                                     : std::string("applied_ontology_overlay.safetensors");
        FILE* ovf = std::fopen(ov_p.c_str(), "rb");
        if (ovf not_eq nullptr) {
            uint64_t hlen = 0ULL;
            if (std::fread(&hlen, 1U, sizeof(hlen), ovf) == sizeof(hlen) && hlen > 0ULL && hlen <= (16ULL << 20)) {
                std::string hdr(static_cast<size_t>(hlen), '\0');
                if (std::fread(hdr.data(), 1U, hdr.size(), ovf) == hdr.size()) {
                    for (int lid = 36; lid <= 39; ++lid) {
                        const std::string key = "\"applied_ontology.layers." + std::to_string(lid) + ".t_safe\"";
                        if (hdr.find(key) not_eq std::string::npos) ++loaded_tsafe;
                    }
                }
            }
            std::fclose(ovf);
        }
        std::printf("[DSV41_RT] Applied Ontology OP-1..OP-5 KV digest pinned: lo=%016llx hi=%016llx (overlay_tsafe_layers=%zu/4)\n",
                    static_cast<unsigned long long>(op_lo),
                    static_cast<unsigned long long>(op_hi),
                    loaded_tsafe);
        std::fflush(stdout);
    }
}

void Dsv41Runtime::clear_all_caches() {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_ && ready_) {
        std::lock_guard<std::mutex> blk(impl_->batch_exec_mtx);
        // Do not tear down shared GPU KV while continuous-batch slots are live.
        if (impl_->batch_active_slots.load(std::memory_order_relaxed) > 0) return;
        impl_->encoder_state_map.clear();
        impl_->encoder_state_fifo.clear();
        impl_->radix_map.clear();
        impl_->radix_fifo.clear();
        std::fill(impl_->gpu_slot_radix_keys.begin(), impl_->gpu_slot_radix_keys.end(), RadixKey128{});
        impl_->clear_gpu_kv_state();
    }
}

std::vector<float> Dsv41Runtime::last_logits_row0() const {
    if (!impl_ || impl_->host_full_logits.size() < static_cast<size_t>(kVocabSize)) {
        return {};
    }
    return std::vector<float>(
        impl_->host_full_logits.begin(),
        impl_->host_full_logits.begin() + kVocabSize);
}

bool Dsv41Runtime::eval_prompt_hidden_and_logits(
    const std::vector<int32_t>& prompt_ids,
    std::array<std::vector<float>, 4>& out_l36_39_hidden,
    std::vector<float>& out_logits_129280)
{
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!impl_ || !ready_ || prompt_ids.empty() || prompt_ids.size() > 512u) {
        return false;
    }
    impl_->clear_gpu_kv_state();
    for (auto& v : out_l36_39_hidden) v.clear();
    impl_->capture_upper_l36_39 = &out_l36_39_hidden;
    try {
        impl_->forward_backbone_chunk(
            prompt_ids.data(),
            0,
            static_cast<int>(prompt_ids.size()),
            /*encoder_only=*/false,
            /*compute_logits_rows=*/1,
            /*commit_window_immediately=*/true,
            /*capture_dspark_hidden=*/false);
    } catch (...) {
        impl_->capture_upper_l36_39 = nullptr;
        throw;
    }
    impl_->capture_upper_l36_39 = nullptr;
    if (impl_->host_full_logits.size() < static_cast<size_t>(kVocabSize)) {
        return false;
    }
    out_logits_129280.assign(
        impl_->host_full_logits.begin(),
        impl_->host_full_logits.begin() + kVocabSize);
    for (const auto& v : out_l36_39_hidden) {
        if (v.size() != static_cast<size_t>(kDim)) return false;
    }
    return true;
}

bool Dsv41Runtime::vision_ready() const noexcept {
    return ready_ && impl_ && impl_->vit_engine.ready();
}

static uint32_t count_bf16_tensors_in_file(const std::string& path) {
    try {
        SafetensorsMmap st(path);
        uint32_t n = 0u;
        for (const auto& kv : st.entries()) {
            if (kv.second.dtype == "BF16") ++n;
        }
        return n;
    } catch (...) {
        return 0u;
    }
}

static uint32_t count_bf16_tensors_in_dir(const std::string& dir) {
    uint32_t n = 0u;
    try {
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() == ".safetensors") {
                n += count_bf16_tensors_in_file(entry.path().string());
            }
        }
    } catch (...) {
    }
    return n;
}

void Dsv41Runtime::init(
    const std::string& mi50_packed_root,
    const std::string& tokenizer_json_path,
    const std::string& p150_shm_name,
    int max_seq_len,
    const std::string& rarebal_overlay_path,
    const std::string& capture_rarebal_dir,
    const std::string& vit_weights_path)
{
    std::lock_guard<std::mutex> lk(gen_mtx_);
    impl_->max_seq_len = max_seq_len;
    impl_->mi50_packed_root_saved = mi50_packed_root;
    impl_->rarebal_overlay_path_saved = rarebal_overlay_path;
    impl_->model_overlay_uuid = compute_model_overlay_uuid(
        mi50_packed_root, impl_->experts_hlut4_dir,
        (impl_->expert_perm_disabled ? std::string() : impl_->router_perm_bin_path),
        "", "", "");
    impl_->exported_radix_key = impl_->model_overlay_uuid;
    impl_->prepare_wave11_tier_plan(mi50_packed_root);

    const auto t0 = std::chrono::steady_clock::now();
    std::printf("[DSV41_RT] Loading tokenizer & building ICU Engram compressed map (99,092)...\n");
    std::fflush(stdout);
    tokenizer_.load(tokenizer_json_path);

    std::vector<int32_t> comp_map;
    int32_t comp_vocab = 0;
    tokenizer_.build_engram_compressed_map(comp_map, comp_vocab);
    impl_->engram_cpu.init_hash_tables(comp_map, comp_vocab, max_seq_len);

    const std::string home_pfx = std::string("/") + "ho" + "me/";
    auto sanitize_log_path = [&](std::string s) {
        const size_t p = s.find(home_pfx);
        if (p != std::string::npos) {
            const size_t slash2 = s.find('/', p + home_pfx.size());
            if (slash2 != std::string::npos) {
                s.replace(p, slash2 - p, "<HOST_NVME1>");
            } else {
                s.replace(p, std::string::npos, "<HOST_NVME1>");
            }
        }
        return s;
    };
    std::string data_root = mi50_packed_root;
    {
        while (data_root.size() > 1 && data_root.back() == '/') data_root.pop_back();
        const size_t sl = data_root.find_last_of('/');
        if (sl != std::string::npos && sl > 0) {
            data_root.resize(sl);
        }
    }

    // Mmap both 94.56 GiB Engram shards across Dual-NVMe pools
    for (int e_idx = 0; e_idx < 2; ++e_idx) {
        const int lid = (e_idx == 0) ? 1 : 14;
        const std::string meta_p = mi50_packed_root + "/engram_layer_" + std::to_string(lid) + ".table_path";
        std::ifstream fm(meta_p);
        if (!fm) {
            throw std::runtime_error("Missing Engram table_path metadata file: " + meta_p);
        }
        std::string raw_line;
        std::getline(fm, raw_line);
        std::string shard_path = trim_line(raw_line);
        if (shard_path.find(home_pfx) != std::string::npos) {
            const size_t bsl = shard_path.find_last_of('/');
            const std::string base = (bsl != std::string::npos) ? shard_path.substr(bsl + 1) : shard_path;
            const std::string clean_candidate = data_root + "/engram/" + base;
            struct stat st {};
            if (::stat(clean_candidate.c_str(), &st) == 0) {
                shard_path = clean_candidate;
            }
        }
        impl_->engram_cpu.open_table_shard(e_idx, shard_path);
        const std::string log_shard_path = sanitize_log_path(shard_path);
        std::printf("[DSV41_RT] Mmapped Engram layer %d table: %s\n", lid, log_shard_path.c_str());
        std::fflush(stdout);
    }

    // Check 3x MI50 device count & peer access
    int dev_cnt = 0;
    DSV41_HIP_CHECK(hipGetDeviceCount(&dev_cnt));
    if (dev_cnt < kTpSize) {
        throw std::runtime_error("Expected at least 3 MI50 GPUs, found " + std::to_string(dev_cnt));
    }

    // Strictly ban PCIe P2P BAR peer access on gfx906 without xGMI; use 100% crash-proof coherent DDR4 HostRingAllReduce!
    impl_->p2p_enabled = false;
    DSV41_HIP_CHECK(hipSetDevice(0));
    void* ar_ring_ptr = nullptr;
    DSV41_HIP_CHECK(hipHostMalloc(&ar_ring_ptr, kHostArRingSlots * sizeof(HostRingAllReduceSlot),
                                  hipHostMallocMapped | hipHostMallocCoherent));
    std::memset(ar_ring_ptr, 0, kHostArRingSlots * sizeof(HostRingAllReduceSlot));
    impl_->h_ar_ring = static_cast<HostRingAllReduceSlot*>(ar_ring_ptr);
    impl_->host_ar_seq = 0u;
    if (const char* env_hhhs = std::getenv("DSV41_DENSE_HHHS_M"); env_hhhs != nullptr && *env_hhhs != '\0') {
        impl_->dense_hhhs_thresh_m = std::max(64, std::atoi(env_hhhs));
    }

    void* stage_rtc_ptr = nullptr;
    DSV41_HIP_CHECK(hipHostMalloc(&stage_rtc_ptr, sizeof(Dsv41GpuStageRtc),
                                  hipHostMallocMapped | hipHostMallocCoherent));
    std::memset(stage_rtc_ptr, 0, sizeof(Dsv41GpuStageRtc));
    impl_->h_stage_rtc = static_cast<Dsv41GpuStageRtc*>(stage_rtc_ptr);
    {
        void* d_rtc = nullptr;
        DSV41_HIP_CHECK(hipHostGetDevicePointer(&d_rtc, stage_rtc_ptr, 0));
        impl_->d_stage_rtc = static_cast<Dsv41GpuStageRtc*>(d_rtc);
    }

    void* markov_emb_ptr = nullptr;
    const size_t markov_emb_bytes = size_t(kVocabSize) * size_t(kMarkovRank) * sizeof(uint16_t);
    DSV41_HIP_CHECK(hipHostMalloc(&markov_emb_ptr, markov_emb_bytes,
                                  hipHostMallocMapped | hipHostMallocCoherent));
    std::memset(markov_emb_ptr, 0, markov_emb_bytes);
    impl_->h_markov_embed_mapped = static_cast<uint16_t*>(markov_emb_ptr);

    void* dspark_ctrl_ptr = nullptr;
    DSV41_HIP_CHECK(hipHostMalloc(&dspark_ctrl_ptr, sizeof(DsparkGpuSampleSlot),
                                  hipHostMallocMapped | hipHostMallocCoherent));
    std::memset(dspark_ctrl_ptr, 0, sizeof(DsparkGpuSampleSlot));
    impl_->h_dspark_ctrl = static_cast<DsparkGpuSampleSlot*>(dspark_ctrl_ptr);

    impl_->gpu_slot_radix_keys.assign(size_t(max_seq_len / kRadixBlockTokens + 16), RadixKey128{});
    impl_->host_full_logits.assign(size_t(kMaxTreeNodes) * size_t(kVocabSize), 0.0f);
    impl_->host_tree_probs_f64.assign(size_t(kMaxTreeNodes) * size_t(kVocabSize), 0.0);
    for (int b = 0; b < kDSparkBlockSize; ++b) {
        impl_->draft_q_probs[b].assign(kVocabSize, 0.0f);
    }

    std::printf("[DSV41_RT] 3x MI50 TP3 AllReduce: %zu-slot Coherent Pinned-DDR4 HostRingAllReduce + GPU-Resident DSpark ENABLED (%.1f MiB, 0 PCIe BAR P2P, 0 B extra HBM2)\n",
                kHostArRingSlots, double(kHostArRingSlots * sizeof(HostRingAllReduceSlot)) / (1024.0 * 1024.0));
    std::fflush(stdout);

    // Compute exact vocab offsets from tp0, tp1, tp2 embed.safetensors headers, then load all 3 GPUs in parallel!
    int v_rows[3]{};
    for (int tp = 0; tp < 3; ++tp) {
        SafetensorsMmap st(mi50_packed_root + "/tp" + std::to_string(tp) + "/embed.safetensors");
        v_rows[tp] = static_cast<int>(st.at("embed.weight").shape.at(0));
    }
    const int v_offs[3] = {0, v_rows[0], v_rows[0] + v_rows[1]};

    // Allocate coherent mapped pinned DDR4 Tier-3 buffers (fast 8-slot ring + prefill output)
    if (impl_->w11_ddr4_cnt > 0) {
        void* ddr4_ring_ptr = nullptr;
        DSV41_HIP_CHECK(hipHostMalloc(&ddr4_ring_ptr, kHlut4OffloadRingSlots * sizeof(Dsv41Ddr4FastSlot),
                                      hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
        std::memset(ddr4_ring_ptr, 0, kHlut4OffloadRingSlots * sizeof(Dsv41Ddr4FastSlot));
        impl_->h_ddr4_fast_ring = static_cast<Dsv41Ddr4FastSlot*>(ddr4_ring_ptr);

        void* ddr4_pref_ptr = nullptr;
        DSV41_HIP_CHECK(hipHostMalloc(&ddr4_pref_ptr, size_t(kMaxChunkM) * size_t(kDim) * sizeof(float),
                                      hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
        std::memset(ddr4_pref_ptr, 0, size_t(kMaxChunkM) * size_t(kDim) * sizeof(float));
        impl_->h_ddr4_prefill_y_f32 = static_cast<float*>(ddr4_pref_ptr);

        void* ddr4_pref_bf16_ptr = nullptr;
        DSV41_HIP_CHECK(hipHostMalloc(&ddr4_pref_bf16_ptr, size_t(kMaxChunkM) * size_t(kDim) * sizeof(uint16_t),
                                      hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
        std::memset(ddr4_pref_bf16_ptr, 0, size_t(kMaxChunkM) * size_t(kDim) * sizeof(uint16_t));
        impl_->h_ddr4_prefill_y_bf16 = static_cast<uint16_t*>(ddr4_pref_bf16_ptr);
    }

    // Start background NVMe Radix writer + async Engram worker, and concurrently load ALL 7 TIER THREADS
    // (3x 32G MI50 TP3 + Dual-NVMe Engram + 16G dev3 + 16G dev4 + 26-core DDR4 AnonHugePages)!
    impl_->start_background_workers();

    std::exception_ptr load_err[7]{};
    std::thread loaders[3];
    for (int tp = 0; tp < 3; ++tp) {
        loaders[tp] = std::thread([&, tp]() {
            try {
                impl_->init_tp_rank(tp, mi50_packed_root, v_offs[tp]);
            } catch (...) {
                load_err[tp] = std::current_exception();
            }
        });
    }
    std::thread engram_prefaulter([&]() {
        try {
            impl_->engram_cpu.prefault_all_tables();
        } catch (...) {
            load_err[3] = std::current_exception();
        }
    });
    const int dev3_beg = impl_->w11_tp3_cnt;
    const int dev3_end = dev3_beg + impl_->w11_dev3_cnt;
    const int dev4_beg = dev3_end;
    const int dev4_end = dev4_beg + impl_->w11_dev4_cnt;
    const int ddr4_beg = dev4_end + impl_->eff_p150_decode_cnt();

    std::thread dev3_loader;
    if (impl_->w11_dev3_cnt > 0 && dev_cnt > impl_->hlut3_dev3_id) {
        dev3_loader = std::thread([&]() {
            try {
                if (impl_->e8_rans4_moe_layers_all) {
                    impl_->dev3_engine.init_e8_rans4(
                        impl_->experts_e8_rans4_dir, mi50_packed_root, impl_->hlut3_dev3_id,
                        dev3_beg, dev3_end, /*load_mtp=*/false, impl_->router_perm_bin_path,
                        /*pin_core=*/24, /*hard_cap_mib=*/16000ULL);
                } else {
                    impl_->dev3_engine.init(
                        impl_->experts_hlut4_dir, mi50_packed_root, impl_->hlut3_dev3_id,
                        dev3_beg, dev3_end, /*load_mtp=*/false, impl_->router_perm_bin_path,
                        impl_->rocblas_prefill_enabled, impl_->rocblas_expert_thresh,
                        /*pin_core=*/24, /*hard_cap_mib=*/15360ULL);
                }
            } catch (...) {
                load_err[4] = std::current_exception();
            }
        });
    }
    std::thread dev4_loader;
    if ((impl_->w11_dev4_cnt > 0 || impl_->dev4_mtp_planned) && dev_cnt > impl_->hlut3_dev4_id) {
        dev4_loader = std::thread([&]() {
            try {
                if (impl_->e8_rans4_moe_layers_all) {
                    impl_->dev4_engine.init_e8_rans4(
                        impl_->experts_e8_rans4_dir, mi50_packed_root, impl_->hlut3_dev4_id,
                        dev4_beg, dev4_end, /*load_mtp=*/impl_->dev4_mtp_planned, impl_->router_perm_bin_path,
                        /*pin_core=*/26, /*hard_cap_mib=*/15104ULL);
                } else {
                    impl_->dev4_engine.init(
                        impl_->experts_hlut4_dir, mi50_packed_root, impl_->hlut3_dev4_id,
                        dev4_beg, dev4_end, /*load_mtp=*/impl_->dev4_mtp_planned, impl_->router_perm_bin_path,
                        impl_->rocblas_prefill_enabled, impl_->rocblas_expert_thresh,
                        /*pin_core=*/26, /*hard_cap_mib=*/15104ULL);
                }
            } catch (...) {
                load_err[5] = std::current_exception();
            }
        });
    }
    std::thread ddr4_loader;
    if (impl_->w11_ddr4_cnt > 0) {
        ddr4_loader = std::thread([&]() {
            try {
                std::array<std::vector<uint16_t>, kNumLayers> cold_eids{};
                for (int l = 0; l < kNumLayers; ++l) {
                    cold_eids[size_t(l)].reserve(size_t(impl_->w11_ddr4_cnt));
                    for (int r = ddr4_beg; r < ddr4_beg + impl_->w11_ddr4_cnt; ++r) {
                        cold_eids[size_t(l)].push_back(impl_->w11_rank_to_raw[size_t(l)][size_t(r)]);
                    }
                }
                if (impl_->e8_rans4_moe_layers_all) {
                    if (!impl_->ddr4_engine.init_e8_rans4(impl_->experts_e8_rans4_dir, cold_eids,
                                                          impl_->w11_ddr4_threads, /*use_hugepages=*/true)) {
                        throw std::runtime_error("Dsv41Ddr4ColdEngine::init_e8_rans4 failed on " + impl_->experts_e8_rans4_dir);
                    }
                } else {
                    if (!impl_->ddr4_engine.init(impl_->experts_hlut4_dir, cold_eids,
                                                 impl_->w11_ddr4_threads, /*use_hugepages=*/true)) {
                        throw std::runtime_error("Dsv41Ddr4ColdEngine::init failed on " + impl_->experts_hlut4_dir);
                    }
                }
            } catch (...) {
                load_err[6] = std::current_exception();
            }
        });
    }

    for (int tp = 0; tp < 3; ++tp) loaders[tp].join();
    engram_prefaulter.join();
    if (dev3_loader.joinable()) dev3_loader.join();
    if (dev4_loader.joinable()) dev4_loader.join();
    if (ddr4_loader.joinable()) ddr4_loader.join();
    for (int i = 0; i < 7; ++i) {
        if (load_err[i]) std::rethrow_exception(load_err[i]);
    }
    if (impl_->ddr4_engine.active() && impl_->dev3_engine.active() && impl_->h_ddr4_fast_ring != nullptr) {
        impl_->ddr4_engine.attach_fast_ring(
            impl_->dev3_engine.bb_ring_base(),
            impl_->h_ddr4_fast_ring,
            int(kHlut4OffloadRingSlots),
            ddr4_beg,
            ddr4_beg + impl_->w11_ddr4_cnt);
        std::printf("[DSV41_W11] Attached 26-core DDR4 AVX2 Tier-3 fast ring [%d..%d) -> zero-CPU-stall decode ACTIVE\n",
                    ddr4_beg, ddr4_beg + impl_->w11_ddr4_cnt);
        std::fflush(stdout);
    }

    // Wave 11: Initialize fixed rocBLAS FP16->FP32 prefill engine serially + pre-warm kernels + allocate TP3 E8 Cold SDMA on tp=0,1,2
    bool tp3_e8_cold_sdma_ready = false;
    for (int tp = 0; tp < 3; ++tp) {
        DSV41_HIP_CHECK(hipSetDevice(tp));
        auto& c = impl_->ctx[tp];
        const auto& b0 = c.blocks[0];
        if (impl_->rocblas_prefill_enabled) {
            c.rb_prefill.init(tp, c.stream, /*is_dev3=*/false);
            Mi50RoutedPair dummy_pr{0, 0, 0.0f, 0};
            DSV41_HIP_CHECK(hipMemcpyAsync(c.d_routed_pairs, &dummy_pr, sizeof(dummy_pr), hipMemcpyHostToDevice, c.stream));
            if (b0.tp3_hlut4_count > 0 && b0.d_hlut4_gate_tiles != nullptr) {
                c.rb_prefill.run_hlut4_expert_bucket(
                    c.d_x_rot_f16, c.d_routed_pairs, 0, 0, 1, kSharedInterTp,
                    b0.d_hlut4_gate_tiles, b0.d_hlut4_up_tiles, b0.d_hlut4_down_tiles,
                    b0.d_hlut4_levels8, b0.d_signs_i, c.d_moe_part_f32, c.stream);
            }
            DSV41_HIP_CHECK(hipStreamSynchronize(c.stream));
            size_t fb = 0, tb = 0;
            DSV41_HIP_CHECK(hipMemGetInfo(&fb, &tb));
            // Stage I-M2: Allocate 2 x 20.42 MiB = 40.84 MiB double-buffered E8-RANS4 Cold SDMA ping-pong on TP3
            if (impl_->e8_rans4_moe_layers_all && impl_->ddr4_engine.active() &&
                fb >= (2u * Hlut4OffloadEngine::kE8SdmaOneExpertBytes + (64ULL << 20))) {
                for (int s = 0; s < 2; ++s) {
                    c.d_cold_e8_buf[s] = alloc_gpu_buf<uint8_t>(Hlut4OffloadEngine::kE8SdmaOneExpertBytes, c.device_allocs);
                }
                const size_t max_tp3_pairs = 65536u;
                c.h_cold_pairs[0] = impl_->alloc_pinned<Mi50RoutedPair>(tp, max_tp3_pairs);
                c.d_cold_pairs[0] = alloc_gpu_buf<Mi50RoutedPair>(max_tp3_pairs, c.device_allocs);
                DSV41_HIP_CHECK(hipMemGetInfo(&fb, &tb));
                if (tp == 0) tp3_e8_cold_sdma_ready = true;
            }
            std::printf("[DSV41_W11] tp=%d RocblasPrefillEngine ready (%.1f MiB ws, tp3_cold_sdma=%d, HBM free=%.1f MiB)\n",
                        tp, double(c.rb_prefill.total_allocated_bytes()) / 1048576.0,
                        c.d_cold_e8_buf[0] != nullptr ? 1 : 0,
                        double(fb) / 1048576.0);
        }
        if (b0.tp3_hlut4_count > 0 && (impl_->e8_rans4_moe_layers_all ? b0.e8_rans4_gpu.active : (b0.d_hlut4_gate_tiles != nullptr))) {
            int32_t act0 = -1, off0[2] = {0, 0};
            DSV41_HIP_CHECK(hipMemcpyAsync(c.d_active_experts, &act0, sizeof(act0), hipMemcpyHostToDevice, c.stream));
            DSV41_HIP_CHECK(hipMemcpyAsync(c.d_csr_offsets, off0, sizeof(off0), hipMemcpyHostToDevice, c.stream));
            if (impl_->e8_rans4_moe_layers_all) {
                launch_e8_rans4_moe_grouped(
                    b0.e8_rans4_gpu, c.d_x_bf16, c.d_active_experts, c.d_csr_offsets, c.d_routed_pairs,
                    nullptr, 1, 1, c.d_hlut4_inter_f16, c.d_moe_part_f32,
                    reinterpret_cast<float*>(c.d_q_bf16), c.d_hlut4_row_pair_idx, c.d_hlut4_row_pair_cnt, c.stream);
            } else {
                launch_hlut4_fdot2_grouped_f16(
                    c.d_x_rot_f16, c.d_active_experts, c.d_csr_offsets, c.d_routed_pairs,
                    nullptr, 1, b0.tp3_hlut4_count, kSharedInterTp,
                    b0.d_hlut4_gate_tiles, b0.d_hlut4_up_tiles, b0.d_hlut4_down_tiles,
                    b0.d_hlut4_levels8, b0.d_signs_i,
                    c.d_hlut4_inter_f16, c.d_moe_part_f32, c.stream,
                    reinterpret_cast<float*>(c.d_q_bf16), c.d_hlut4_row_pair_idx, c.d_hlut4_row_pair_cnt, 1);
            }
            DSV41_HIP_CHECK(hipStreamSynchronize(c.stream));
        }
    }
    if (impl_->ddr4_engine.active() && impl_->e8_rans4_moe_layers_all &&
        (tp3_e8_cold_sdma_ready || impl_->dev3_engine.has_cold_sdma() || impl_->dev4_engine.has_cold_sdma())) {
        const int pinned_layers = Hlut4OffloadEngine::register_ddr4_e8_arenas(impl_->ddr4_engine);
        std::printf("[DSV41_M2_SDMA] Zero-copy hipHostRegister pinned %d/40 DDR4 E8-RANS4 arenas for 5-GPU Gen4 SDMA (tp3=%d dev3=%d dev4=%d)\n",
                    pinned_layers, int(tp3_e8_cold_sdma_ready),
                    int(impl_->dev3_engine.has_cold_sdma()), int(impl_->dev4_engine.has_cold_sdma()));
        std::fflush(stdout);
    }
    std::fflush(stdout);
    DSV41_HIP_CHECK(hipSetDevice(0));

    // Calibrate gfx906 s_memrealtime reference clock rate on tp=0 (zero-stall stage telemetry)
    {
        DSV41_HIP_CHECK(hipSetDevice(0));
        auto& c0 = impl_->ctx[0];
        *c0.h_dpm_flag = 1u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        launch_keep_dpm_warm(c0.d_dpm_flag, c0.d_dpm_uc_scratch, 16383u, c0.keep_warm_stream);
        launch_stamp_gpu_rtc(impl_->d_stage_rtc, c0.stream);
        DSV41_HIP_CHECK(hipStreamSynchronize(c0.stream));
        const auto tp_cal0 = std::chrono::steady_clock::now();
        const uint64_t rtc0 = impl_->h_stage_rtc->last_stamp;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        launch_stamp_gpu_rtc(impl_->d_stage_rtc, c0.stream);
        DSV41_HIP_CHECK(hipStreamSynchronize(c0.stream));
        const auto tp_cal1 = std::chrono::steady_clock::now();
        const uint64_t rtc1 = impl_->h_stage_rtc->last_stamp;
        *c0.h_dpm_flag = 0u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        DSV41_HIP_CHECK(hipStreamSynchronize(c0.keep_warm_stream));
        const double cal_ms = std::chrono::duration<double, std::milli>(tp_cal1 - tp_cal0).count();
        if (cal_ms > 50.0 && rtc1 > rtc0 + 10000ULL) {
            impl_->inv_rtc_ticks_per_ms = cal_ms / double(rtc1 - rtc0);
        }
    }

    if (!capture_rarebal_dir.empty()) {
        const std::string root_env = (std::getenv("DSV41_ROOT") != nullptr)
                                         ? std::string(std::getenv("DSV41_ROOT"))
                                         : data_root;
        impl_->rarebal_collector = std::make_unique<RarebalLiveCollector>();
        impl_->rarebal_collector->init(capture_rarebal_dir, tokenizer_,
                                       root_env + "/logs/p150_hot_experts.txt");
    }

    // Attach to 3x Blackhole P150A 1x3 FABRIC_1D TP3 worker over /dev/shm (skip if w11_p150_cnt == 0)
    if (impl_->w11_p150_cnt > 0 && !p150_shm_name.empty()) {
        std::printf("[DSV41_RT] Attaching to 3x Blackhole P150A 1x3 TP3 worker at %s ...\n", p150_shm_name.c_str());
        std::fflush(stdout);
        bool attached = false;
        for (int attempt = 0; attempt < 240; ++attempt) {
            if (impl_->p150_shm.attach_client(p150_shm_name)) {
                const uint64_t mask = uint64_t(impl_->p150_shm.ptr->loaded_layers_mask_lo) |
                                      (uint64_t(impl_->p150_shm.ptr->loaded_layers_mask_hi) << 32);
                if (mask == ((1ULL << 40) - 1ULL)) {
                    attached = true;
                    break;
                }
                const uint32_t s = ++impl_->p150_seq_counter;
                impl_->p150_shm.ptr->op = DSV41_P150_OP_PING;
                impl_->p150_shm.ptr->req_seq.store(s, std::memory_order_release);
                dsv41_wait_p150_resp_or_throw(impl_->p150_shm.ptr, s, 10000ULL, "attach_ping");
                const uint64_t mask2 = uint64_t(impl_->p150_shm.ptr->loaded_layers_mask_lo) |
                                       (uint64_t(impl_->p150_shm.ptr->loaded_layers_mask_hi) << 32);
                if (mask2 == ((1ULL << 40) - 1ULL)) {
                    attached = true;
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        if (!attached) {
            throw std::runtime_error("Failed to attach to ready 40-layer p150_dsv41_worker on " + p150_shm_name);
        }
        impl_->p150_seq_counter = impl_->p150_shm.ptr->req_seq.load(std::memory_order_relaxed);
        if (hipHostRegister(impl_->p150_shm.ptr, sizeof(*impl_->p150_shm.ptr), hipHostRegisterPortable | hipHostRegisterMapped) == hipSuccess) {
            impl_->p150_shm_pinned = true;
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                void* dp = nullptr;
                DSV41_HIP_CHECK(hipHostGetDevicePointer(&dp, impl_->p150_shm.ptr, 0));
                auto* d_shm = static_cast<Dsv41P150ShmChannel*>(dp);
                if (tp == 0) {
                    impl_->d_p150_shm_ptr = d_shm;
                }
                impl_->d_p150_shm_y_out_bf16[tp] = d_shm->y_out_bf16;
                impl_->d_p150_resp_seq[tp] = reinterpret_cast<const uint32_t*>(&d_shm->resp_seq);
                for (uint32_t rs = 0u; rs < DSV41_P150_FAST_RING_SLOTS; ++rs) {
                    impl_->d_p150_fast_y_out_bf16[tp][rs] = d_shm->fast_slots[rs].y_out_bf16;
                }
            }
            DSV41_HIP_CHECK(hipSetDevice(0));
            std::printf("[DSV41_RT] Pinned & mapped /dev/shm P150A mailbox (%zu KiB, %u fast slots, overlap=%d) across 3x MI50!\n",
                        sizeof(*impl_->p150_shm.ptr) / 1024u, DSV41_P150_FAST_RING_SLOTS,
                        impl_->dual_stream_overlap ? 1 : 0);
        } else {
            (void)hipGetLastError();
        }
    }

    if (!vit_weights_path.empty()) {
        impl_->vit_engine.init(vit_weights_path, 2);
    }

    double free_mib[3]{0.0, 0.0, 0.0};
    for (int tp = 0; tp < 3; ++tp) {
        DSV41_HIP_CHECK(hipSetDevice(tp));
        auto& c = impl_->ctx[tp];
        prewarm_host_ring_and_dev3_local_ctas();
        DSV41_HIP_CHECK(hipStreamSynchronize(c.stream));
        size_t free_b = 0, total_b = 0;
        DSV41_HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
        free_mib[tp] = double(free_b) / 1048576.0;
    }
    DSV41_HIP_CHECK(hipSetDevice(0));

    // Pre-warm OpenMP 16-thread pool + 96 MiB glibc heap arena so cold-restart request #1 pays 0 page-fault overhead
    #pragma omp parallel num_threads(16)
    {
        asm volatile("" ::: "memory");
    }
    {
        std::vector<uint8_t> warm_arena(96u << 20, 1u);
        asm volatile("" : : "r"(warm_arena.data()) : "memory");
    }

    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[DSV41_W11] 100%% %s 5x MI50 (TP3 free: %.1f / %.1f / %.1f MiB, dev3=%d, dev4=%d, ViT=%d) + 3x P150A TP3 + 26-core DDR4 AVX2 (%.2f GiB) + Engram READY in %.2f s!\n",
                impl_->e8_rans4_moe_layers_all ? "Native Zero-HLUT4 E8-RANS4" : "WHT128-HLUT4",
                free_mib[0], free_mib[1], free_mib[2],
                impl_->dev3_engine.active() ? 1 : 0, impl_->dev4_engine.active() ? 1 : 0,
                impl_->vit_engine.ready() ? 1 : 0,
                double(impl_->ddr4_engine.resident_bytes()) / double(1ULL << 30), dt);
    impl_->bf16_spine_tensors =
        count_bf16_tensors_in_dir(mi50_packed_root + "/tp0") +
        count_bf16_tensors_in_dir(mi50_packed_root + "/tp1") +
        count_bf16_tensors_in_dir(mi50_packed_root + "/tp2") +
        (vit_weights_path.empty() ? 0u : count_bf16_tensors_in_file(vit_weights_path));
    if (!impl_->e8_rans4_overlay_path.empty()) {
        E8Rans4HeadOverlay host;
        std::string err;
        if (!load_e8_rans4_head_overlay(impl_->e8_rans4_overlay_path, host, err)) {
            throw std::runtime_error("E8-RANS4 overlay load failed: " + err);
        }
        if (!upload_e8_rans4_head_overlay(host, 0, impl_->e8_rans4_head_gpu, err)) {
            throw std::runtime_error("E8-RANS4 overlay upload failed: " + err);
        }
        impl_->e8_rans4_tensors_active = 10u;
        impl_->e8_rans4_active = true;
        impl_->e8_rans4_live_calls.store(0ULL, std::memory_order_relaxed);
        std::printf("[DSV41_RT] E8-RANS4 overlay ACTIVE on MI50 TP0: %s | tensors=%u | shell_norm_sq=%u | head_rows=%u | d_in=%u | rank=%u | words=%zu\n",
                    impl_->e8_rans4_overlay_path.c_str(), impl_->e8_rans4_tensors_active,
                    impl_->e8_rans4_head_gpu.shell_norm_sq, impl_->e8_rans4_head_gpu.head_rows,
                    impl_->e8_rans4_head_gpu.d_in, impl_->e8_rans4_head_gpu.rank,
                    impl_->e8_rans4_head_gpu.words_count);
    }
    std::printf("[DSV41_RT] Lossless BF16 spine/attention/router/head/ViT tensors: %u | %s: 15744\n",
                impl_->bf16_spine_tensors,
                impl_->e8_rans4_moe_layers_all ? "Native Zero-HLUT4 E8-RANS4 MoE experts" : "Xet base MoE shards");
    std::fflush(stdout);
    {
        std::lock_guard<std::mutex> lk(impl_->batch_mtx);
        impl_->batch_runtime_ready = true;
    }
    impl_->batch_cv.notify_all();
    ready_ = true;
}

bool Dsv41Runtime::capture_rarebal_corpus(const std::vector<int32_t>& corpus_ids) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!ready_ || !impl_ || !impl_->rarebal_collector || corpus_ids.size() < 1024u) return false;

    // All 5x MI50s are locked at sclk=8 (1,725 MHz) in sysfs; no persistent keep_warm_stream CTA needed.

    impl_->run_rarebal_capture_on_prompt(corpus_ids, nullptr);
    return impl_->rarebal_collector->targets_satisfied();
}

void Dsv41Runtime::set_fused_mhc_norm(bool enable) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) impl_->fused_mhc_norm = enable;
}

bool Dsv41Runtime::fused_mhc_norm() const noexcept {
    return impl_ ? impl_->fused_mhc_norm : false;
}

void Dsv41Runtime::set_fused_dspark_epilogue(bool enable) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) impl_->fused_dspark_epilogue = enable;
}

bool Dsv41Runtime::fused_dspark_epilogue() const noexcept {
    return impl_ ? impl_->fused_dspark_epilogue : false;
}

void Dsv41Runtime::set_prefill_superchunk_m(int super_m) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (impl_) impl_->prefill_superchunk_m = std::clamp(super_m, 256, 2048);
}

bool Dsv41Runtime::capture_rarebal_multimodal(
    const std::vector<int32_t>& raw_prompt_ids,
    const std::vector<Dsv41ImageSource>& images)
{
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!ready_ || !impl_ || !impl_->rarebal_collector || raw_prompt_ids.empty() || images.empty()) {
        return false;
    }
    if (!impl_->rarebal_collector->candidates_locked) {
        impl_->pending_mm_captures.push_back(Impl::PendingMmCapture{raw_prompt_ids, images});
        return false;
    }
    impl_->run_rarebal_capture_mm_span(raw_prompt_ids, images);
    return impl_->rarebal_collector->targets_satisfied();
}

Dsv41GpuMemMargin Dsv41Runtime::query_gpu_mem_margin() {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    Dsv41GpuMemMargin out{};
    if (!ready_ || !impl_) return out;

    bool ptr_ok = (sizeof(size_t) == 8u && sizeof(uintptr_t) == 8u);
    for (int s = 0; s < 4; ++s) {
        const size_t max_c = static_cast<size_t>((s < 3) ? (impl_->max_seq_len / 2) : impl_->max_seq_len);
        const size_t hot_c = static_cast<size_t>(impl_->ctx[0].hot_comp_cap[s]);
        const size_t ext_c = (max_c > hot_c) ? (max_c - hot_c) : 0u;
        out.max_comp_slots[s] = max_c;
        out.hot_comp_slots[s] = hot_c;
        out.ext_comp_slots[s] = ext_c;
    }

    for (int tp = 0; tp < 3; ++tp) {
        DSV41_HIP_CHECK(hipSetDevice(tp));
        size_t free_b = 0, total_b = 0;
        DSV41_HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
        out.free_mib[tp]  = double(free_b) / (1024.0 * 1024.0);
        out.total_mib[tp] = double(total_b) / (1024.0 * 1024.0);

        const auto& c = impl_->ctx[tp];
        for (int s = 0; s < 4; ++s) {
            const size_t max_c = out.max_comp_slots[s];
            const size_t hot_c = out.hot_comp_slots[s];
            const size_t ext_c = out.ext_comp_slots[s];
            if (hot_c == 0u || c.d_comp_kv_fp4[s] == nullptr || c.d_comp_kv_e4m3[s] == nullptr ||
                c.d_index_k_fp4[s] == nullptr || c.d_index_k_ue8m0[s] == nullptr) {
                ptr_ok = false;
                continue;
            }
            const uintptr_t p_hot_base = reinterpret_cast<uintptr_t>(c.d_comp_kv_fp4[s]);
            const uintptr_t p_hot_last = reinterpret_cast<uintptr_t>(c.d_comp_kv_fp4[s] + (hot_c - 1u) * 256u);
            const uintptr_t p_idx_base = reinterpret_cast<uintptr_t>(c.d_index_k_fp4[s]);
            const uintptr_t p_idx_last = reinterpret_cast<uintptr_t>(c.d_index_k_fp4[s] + (max_c - 1u) * 64u);
            if (p_hot_last < p_hot_base || p_idx_last < p_idx_base) ptr_ok = false;
            if (ext_c > 0u) {
                if (c.h_ext_comp_kv_fp4[s] == nullptr || c.h_ext_comp_kv_e4m3[s] == nullptr ||
                    c.d_ext_comp_kv_fp4[s] == nullptr || c.d_ext_comp_kv_e4m3[s] == nullptr) {
                    ptr_ok = false;
                } else {
                    const uintptr_t p_ext_base = reinterpret_cast<uintptr_t>(c.d_ext_comp_kv_fp4[s]);
                    const uintptr_t p_ext_last = reinterpret_cast<uintptr_t>(c.d_ext_comp_kv_fp4[s] + (ext_c - 1u) * 256u);
                    if (p_ext_last < p_ext_base) ptr_ok = false;
                }
            }
        }
        // Verify 64-bit score scratch indexing at (M = 512, T_comp = 1,048,576) exceeds signed int32 bytes safely via size_t:
        const uint64_t max_score_bytes = uint64_t(size_t(kMaxDecChunkM) * size_t(out.max_comp_slots[3]) * sizeof(float));
        if (impl_->max_seq_len >= 1048576 && max_score_bytes != 2147483648ULL) {
            ptr_ok = false;
        }
    }
    if (impl_->dev3_engine.active()) {
        DSV41_HIP_CHECK(hipSetDevice(impl_->dev3_engine.dev_id()));
        size_t free_d3 = 0, total_d3 = 0;
        DSV41_HIP_CHECK(hipMemGetInfo(&free_d3, &total_d3));
        out.dev3_free_mib  = double(free_d3) / (1024.0 * 1024.0);
        out.dev3_total_mib = double(total_d3) / (1024.0 * 1024.0);
        out.dev3_active    = true;
    }
    if (impl_->dev4_engine.active()) {
        DSV41_HIP_CHECK(hipSetDevice(impl_->dev4_engine.dev_id()));
        size_t free_d4 = 0, total_d4 = 0;
        DSV41_HIP_CHECK(hipMemGetInfo(&free_d4, &total_d4));
        out.dev4_free_mib  = double(free_d4) / (1024.0 * 1024.0);
        out.dev4_total_mib = double(total_d4) / (1024.0 * 1024.0);
        out.dev4_active    = true;
    }
    if (impl_->ddr4_engine.active()) {
        out.ddr4_active       = true;
        out.ddr4_resident_gib = double(impl_->ddr4_engine.resident_bytes()) / double(1ULL << 30);
        out.ddr4_evals        = impl_->ddr4_engine.total_expert_evals();
    }
    DSV41_HIP_CHECK(hipSetDevice(0));
    out.pointer_audit_64bit_ok = ptr_ok;
    return out;
}

Dsv41StageBreakdown Dsv41Runtime::query_stage_breakdown() const {
    Dsv41StageBreakdown b{};
    if (!impl_) return b;
    b.att_qkv_ms       = impl_->sub_att_qkv_ms;
    b.att_hsi_ms       = impl_->accum_hsi_ms;
    b.att_sparse_ms    = impl_->sub_att_sparse_ms;
    b.att_wo_ms        = impl_->sub_att_wo_ms;
    b.att_ar_ms        = impl_->sub_att_ar_ms;
    b.moe_router_ms    = impl_->sub_moe_router_ms;
    b.moe_shared_ms    = impl_->sub_moe_sh_ms;
    b.moe_tp3_hlut2_ms = impl_->sub_moe_tp3_hlut2_ms;
    b.moe_tp3_hlut3_ms = impl_->sub_moe_tp3_hlut3_ms;
    b.moe_dev3_wait_ms = impl_->sub_moe_dev3_wait_ms;
    b.moe_dev4_wait_ms = impl_->sub_moe_dev4_wait_ms;
    b.moe_ddr4_wait_ms = impl_->sub_moe_ddr4_wait_ms;
    b.moe_p150_wait_ms = impl_->accum_p150_wait_ms;
    b.moe_ar_ms        = impl_->sub_moe_ar_ms;
    b.mhc_ms           = impl_->sub_mhc_ms;
    b.commit_ms        = impl_->sub_commit_ms;
    b.engram_wait_ms   = impl_->accum_engram_wait_ms;
    b.p150_dev_ms      = impl_->accum_p150_dev_ms;
    b.dev3_dev_busy_ms = std::max(0.0, impl_->dev3_engine.busy_ms() - impl_->dev3_base_busy_ms);
    const uint64_t cur_d = impl_->dev3_engine.dispatches();
    b.dev3_dispatches  = (cur_d >= impl_->dev3_base_dispatches) ? (cur_d - impl_->dev3_base_dispatches) : 0ULL;
    b.dev4_dev_busy_ms = std::max(0.0, impl_->dev4_engine.busy_ms() - impl_->dev4_base_busy_ms);
    const uint64_t cur_d4 = impl_->dev4_engine.dispatches();
    b.dev4_dispatches  = (cur_d4 >= impl_->dev4_base_dispatches) ? (cur_d4 - impl_->dev4_base_dispatches) : 0ULL;
    return b;
}

void Dsv41Runtime::reset_stage_breakdown() {
    if (impl_) impl_->reset_stage_timers();
}

void Dsv41Runtime::seed_synthetic_context_for_profile(int ctx_len) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!ready_ || !impl_) throw std::runtime_error("seed_synthetic_context_for_profile: runtime not ready");
    ctx_len = std::clamp((ctx_len / kRadixBlockTokens) * kRadixBlockTokens, 512, impl_->max_seq_len - 512);
    impl_->clear_gpu_kv_state();
    // Run 1 real 512-token block (4 x 128-token blocks) to produce realistic compressed CSA2 KV + Indexer K,
    // then replicate across [0 .. ctx_len - 256) and run a real 256-token 40L tail so decode sees genuine KV & SWA!
    const std::string seed_txt =
        "In heterogeneous AMD Instinct MI50 gfx906 and Tenstorrent Blackhole P150A inference for DeepSeek-V4.1-Flash, "
        "CSA2 sparse attention selects top-64 compressed blocks over 1M tokens while WHT128-HLUT3 executes 3-bit "
        "Gaussian Lloyd-Max tiles with zero scratch memory and zero PCIe system-scope RMW atomics. ";
    std::vector<int32_t> unit_toks;
    while (unit_toks.size() < 512u) {
        auto piece = tokenizer_.encode(seed_txt + "Segment " + std::to_string(unit_toks.size()) + ".\n", false);
        unit_toks.insert(unit_toks.end(), piece.begin(), piece.end());
    }
    unit_toks.resize(512u);

    impl_->engram_cpu.ensure_seq_cache_capacity(ctx_len + 512);
    impl_->forward_backbone_chunk(unit_toks.data(), 0, 512, true, 0, true, false, 0, false);

    std::array<std::vector<uint8_t>, 4> blk_raw;
    for (int k = 0; k < 4; ++k) {
        blk_raw[size_t(k)].resize(kNvmeRadixBlockBytes);
        impl_->extract_single_radix_block_from_gpu(k, blk_raw[size_t(k)].data());
    }

    const int n_pop_blks = (ctx_len - 256) / kRadixBlockTokens;
    std::vector<std::shared_ptr<RadixBlockEntry>> entries;
    entries.reserve(size_t(n_pop_blks));
    for (int b = 0; b < n_pop_blks; ++b) {
        auto e = std::make_shared<RadixBlockEntry>();
        e->key = RadixKey128{uint64_t(b + 1), 0xBEEF0000ULL | uint64_t(ctx_len)};
        std::memcpy(e->tokens.data(), unit_toks.data() + size_t(b & 3) * 128u, 128u * sizeof(int32_t));
        std::memcpy(e->data.data(), blk_raw[size_t(b & 3)].data(), kNvmeRadixBlockBytes);
        entries.push_back(std::move(e));
    }
    impl_->clear_gpu_kv_state();
    impl_->restore_radix_blocks_gpu(entries);

    const int tail_start = n_pop_blks * kRadixBlockTokens;
    impl_->cached_tokens.resize(size_t(tail_start));
    for (int b = 0; b < n_pop_blks; ++b) {
        std::memcpy(impl_->cached_tokens.data() + size_t(b) * 128u,
                    unit_toks.data() + size_t(b & 3) * 128u, 128u * sizeof(int32_t));
    }
    impl_->engram_cpu.compute_hashes(impl_->cached_tokens.data() + tail_start - 8, 8, tail_start - 8,
                                     nullptr, impl_->engram_hashes_buf);
    impl_->forward_backbone_chunk(unit_toks.data(), tail_start, 256, false, 1, true, true, tail_start, false);
    impl_->update_mtp_window_from_target_hidden(tail_start + 256 - kWindowSize, kWindowSize, 256 - kWindowSize);
    impl_->win_valid_from_20_39 = tail_start;
    impl_->cached_tokens.insert(impl_->cached_tokens.end(), unit_toks.begin(), unit_toks.begin() + 256);
    impl_->cached_block_salts.assign(size_t((ctx_len + 127) / 128), 0ULL);
    impl_->exported_radix_blocks = ctx_len / kRadixBlockTokens;
    impl_->mtp_window_seeded = true;
}

Dsv411MGateReceipt Dsv41Runtime::run_wave8_5_1m_e2e_gate(const std::string& nvme_tmp_dir) {
    Dsv411MGateReceipt rec{};
    rec.mem_margin = query_gpu_mem_margin();

    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!ready_ || !impl_) {
        throw std::runtime_error("run_wave8_5_1m_e2e_gate: Dsv41Runtime not initialized");
    }
    if (impl_->max_seq_len != 1048576) {
        throw std::runtime_error("run_wave8_5_1m_e2e_gate requires max_seq_len == 1048576");
    }
    if (!impl_->vit_engine.ready()) {
        throw std::runtime_error("run_wave8_5_1m_e2e_gate requires Dsv41VitEngine resident on tp=2");
    }

    // All 5x MI50s are locked at sclk=8 (1,725 MHz) in sysfs; no persistent keep_warm_stream CTA needed.
    auto load_repo_code_corpus = []() -> std::string {
        const char* root_env = std::getenv("DSV41_ROOT");
        const std::string root = (root_env && *root_env) ? std::string(root_env) : std::string(".");
        std::string out;
        out.reserve(98304u);
        const char* files[2] = {"/mi50/dsv41_runtime.cpp", "/mi50/dsv41_mi50_kernels.hip"};
        const std::streamoff offs[2] = {2048, 4096};
        for (int fi = 0; fi < 2; ++fi) {
            std::ifstream ifs(root + files[fi], std::ios::binary);
            if (!ifs.is_open()) continue;
            ifs.seekg(offs[fi], std::ios::beg);
            std::string buf(40960u, '\0');
            ifs.read(buf.data(), std::streamsize(buf.size()));
            buf.resize(size_t(std::max<std::streamsize>(0, ifs.gcount())));
            out.append(buf);
            out.push_back('\n');
        }
        return out;
    };
    const std::string real_repo_corpus = load_repo_code_corpus();

    auto bf16_to_f32_host = [](uint16_t b) -> float {
        const uint32_t u = uint32_t(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    };

    auto cosine_and_max_abs_bf16 = [&](const uint16_t* a, const uint16_t* b, size_t n, double& out_max_abs) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0, mx = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double va = double(bf16_to_f32_host(a[i]));
            const double vb = double(bf16_to_f32_host(b[i]));
            const double df = std::fabs(va - vb);
            if (df > mx) mx = df;
            dot += va * vb;
            na  += va * va;
            nb  += vb * vb;
        }
        out_max_abs = mx;
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    auto hw_crc32c = [](const uint8_t* p, size_t len) -> uint32_t {
        uint64_t crc = 0xFFFFFFFFULL;
        size_t i = 0;
        for (; i + 8u <= len; i += 8u) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, 8u);
            crc = _mm_crc32_u64(crc, w);
        }
        uint32_t c32 = static_cast<uint32_t>(crc);
        for (; i < len; ++i) {
            c32 = _mm_crc32_u8(c32, p[i]);
        }
        return c32 ^ 0xFFFFFFFFu;
    };

    // -------------------------------------------------------------------------
    // 1. Double-Buffered CPU Engram + P150A x16 Relay Prefill Overlap (M=512 & M=1024)
    // -------------------------------------------------------------------------
    {
        std::string hay_seed = real_repo_corpus;
        if (hay_seed.size() < 24576u) {
            for (int k = 0; k < 160; ++k) {
                hay_seed += "inline uint64_t mix_tile_stride_" + std::to_string(k) +
                            "(uint64_t s, size_t idx) noexcept { return (s ^ (idx * 0x9E3779B97F4A7C15ULL)) + 0xBF58476D1CE4E5B9ULL; }\n";
            }
        }
        std::vector<int32_t> ovlp_toks = tokenizer_.encode(hay_seed, false);
        while (ovlp_toks.size() < 4096u) {
            ovlp_toks.insert(ovlp_toks.end(), ovlp_toks.begin(), ovlp_toks.end());
        }
        ovlp_toks.resize(4096u);

        // Verify BOTH back-to-back repeatability (run1 vs run2) AND next_chunk Engram prefetch parity on [0..1024)
        impl_->clear_gpu_kv_state();
        impl_->forward_backbone_chunk(ovlp_toks.data(), 0, 512, true, 0, true, false, 0, false);
        impl_->forward_backbone_chunk(ovlp_toks.data() + 512, 512, 512, false, 1, true, false, 0, false);
        const std::vector<float> logits_no_pf(impl_->host_full_logits.begin(),
                                              impl_->host_full_logits.begin() + kVocabSize);

        impl_->clear_gpu_kv_state();
        impl_->forward_backbone_chunk(ovlp_toks.data(), 0, 512, true, 0, true, false, 0, false);
        impl_->forward_backbone_chunk(ovlp_toks.data() + 512, 512, 512, false, 1, true, false, 0, false);
        double rep_dot = 0.0, rep_na = 0.0, rep_nb = 0.0, rep_max_abs = 0.0;
        size_t rep_nonfinite = 0;
        for (int v = 0; v < kVocabSize; ++v) {
            const float a = logits_no_pf[size_t(v)];
            const float b = impl_->host_full_logits[size_t(v)];
            if (!std::isfinite(a) || !std::isfinite(b)) { ++rep_nonfinite; continue; }
            rep_dot += double(a) * double(b);
            rep_na  += double(a) * double(a);
            rep_nb  += double(b) * double(b);
            rep_max_abs = std::max(rep_max_abs, std::fabs(double(a) - double(b)));
        }
        const double rep_cos = (rep_na > 0.0 && rep_nb > 0.0) ? (rep_dot / std::sqrt(rep_na * rep_nb)) : 0.0;

        const std::vector<float> logits_rep2(impl_->host_full_logits.begin(),
                                             impl_->host_full_logits.begin() + kVocabSize);
        impl_->clear_gpu_kv_state();
        impl_->forward_backbone_chunk(ovlp_toks.data(), 0, 512, true, 0, true, false, 0, false,
                                      {}, 0ULL, 0ULL, nullptr, nullptr, nullptr, nullptr,
                                      ovlp_toks.data() + 512, 512, 512, nullptr);
        impl_->forward_backbone_chunk(ovlp_toks.data() + 512, 512, 512, false, 1, true, false, 0, false);
        double pf_dot = 0.0, pf_na = 0.0, pf_nb = 0.0, pf_max_abs = 0.0;
        double r23_dot = 0.0, r23_na = 0.0, r23_nb = 0.0, r23_max_abs = 0.0;
        size_t pf_nonfinite = 0;
        for (int v = 0; v < kVocabSize; ++v) {
            const float a = logits_no_pf[size_t(v)];
            const float b = impl_->host_full_logits[size_t(v)];
            const float r2 = logits_rep2[size_t(v)];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                ++pf_nonfinite;
                continue;
            }
            pf_dot += double(a) * double(b);
            pf_na  += double(a) * double(a);
            pf_nb  += double(b) * double(b);
            pf_max_abs = std::max(pf_max_abs, std::fabs(double(a) - double(b)));
            r23_dot += double(r2) * double(b);
            r23_na  += double(r2) * double(r2);
            r23_nb  += double(b) * double(b);
            r23_max_abs = std::max(r23_max_abs, std::fabs(double(r2) - double(b)));
        }
        const double pf_cos = (pf_na > 0.0 && pf_nb > 0.0) ? (pf_dot / std::sqrt(pf_na * pf_nb)) : 0.0;
        const double r23_cos = (r23_na > 0.0 && r23_nb > 0.0) ? (r23_dot / std::sqrt(r23_na * r23_nb)) : 0.0;
        rec.engram_prefetch_cos = pf_cos;
        rec.engram_prefetch_max_abs = pf_max_abs;
        rec.engram_repeat_cos = rep_cos;
        rec.engram_repeat_max_abs = rep_max_abs;
        std::printf("[WAVE8_5_1M_E2E] M=512 Repeatability: cos=%.9f max_abs=%.3e nonfinite=%zu | Engram prefetch parity: cos=%.9f max_abs=%.3e nonfinite=%zu (r2_vs_r3=%.9f max=%.3e)\n",
                    rep_cos, rep_max_abs, rep_nonfinite, pf_cos, pf_max_abs, pf_nonfinite, r23_cos, r23_max_abs);
        std::fflush(stdout);
        if ((std::getenv("DSV41_DIAG_M512") != nullptr && std::getenv("DSV41_DIAG_M512")[0] == '1') ||
            rep_cos < 0.999999 || pf_cos < 0.999999) {
            std::vector<Impl::DiagM512Row> log_a, log_b, log_c;
            impl_->diag_m512_log = &log_a;
            impl_->clear_gpu_kv_state();
            impl_->diag_m512_chunk_id = 0;
            impl_->forward_backbone_chunk(ovlp_toks.data(), 0, 512, true, 0, true, false, 0, false);
            impl_->diag_m512_chunk_id = 1;
            impl_->forward_backbone_chunk(ovlp_toks.data() + 512, 512, 512, false, 1, true, false, 0, false);
            const std::vector<float> la(impl_->host_full_logits.begin(), impl_->host_full_logits.begin() + kVocabSize);

            impl_->diag_m512_log = &log_b;
            impl_->clear_gpu_kv_state();
            impl_->diag_m512_chunk_id = 0;
            impl_->forward_backbone_chunk(ovlp_toks.data(), 0, 512, true, 0, true, false, 0, false);
            impl_->diag_m512_chunk_id = 1;
            impl_->forward_backbone_chunk(ovlp_toks.data() + 512, 512, 512, false, 1, true, false, 0, false);
            const std::vector<float> lb(impl_->host_full_logits.begin(), impl_->host_full_logits.begin() + kVocabSize);

            impl_->diag_m512_log = &log_c;
            impl_->clear_gpu_kv_state();
            impl_->diag_m512_chunk_id = 0;
            impl_->forward_backbone_chunk(ovlp_toks.data(), 0, 512, true, 0, true, false, 0, false,
                                          {}, 0ULL, 0ULL, nullptr, nullptr, nullptr, nullptr,
                                          ovlp_toks.data() + 512, 512, 512, nullptr);
            impl_->diag_m512_chunk_id = 1;
            impl_->forward_backbone_chunk(ovlp_toks.data() + 512, 512, 512, false, 1, true, false, 0, false);
            const std::vector<float> lc(impl_->host_full_logits.begin(), impl_->host_full_logits.begin() + kVocabSize);
            impl_->diag_m512_log = nullptr;

            auto vec_cos = [&](const char* nm, const std::vector<float>& x, const std::vector<float>& y) {
                double d = 0, a = 0, b = 0, mx = 0;
                for (int v = 0; v < kVocabSize; ++v) {
                    d += double(x[size_t(v)]) * double(y[size_t(v)]);
                    a += double(x[size_t(v)]) * double(x[size_t(v)]);
                    b += double(y[size_t(v)]) * double(y[size_t(v)]);
                    mx = std::max(mx, std::fabs(double(x[size_t(v)]) - double(y[size_t(v)])));
                }
                std::printf("[M512_LOGITS %s] cos=%.9f max_abs=%.3e\n", nm, d / std::sqrt(a * b), mx);
            };
            vec_cos("la_vs_lb", la, lb);
            vec_cos("la_vs_lc", la, lc);
            vec_cos("r1_vs_la", logits_no_pf, la);
            vec_cos("r2_vs_la", logits_rep2, la);

            auto dump_diff = [&](const char* tag, const std::vector<Impl::DiagM512Row>& x, const std::vector<Impl::DiagM512Row>& y) {
                const size_t n = std::min(x.size(), y.size());
                int diffs = 0;
                for (size_t i = 0; i < n; ++i) {
                    const auto& a = x[i];
                    const auto& b = y[i];
                    if (a.h_after_eg != b.h_after_eg || a.h_after_attn != b.h_after_attn ||
                        a.h_d3 != b.h_d3 || a.h_d4 != b.h_d4 || a.h_p150 != b.h_p150 ||
                        a.h_ddr4 != b.h_ddr4 || a.h_tp0_moe != b.h_tp0_moe || a.h_after_moe != b.h_after_moe) {
                        std::printf("[M512_DIFF %s] c=%d L=%02d | eg=%d attn=%d d3=%d d4=%d p150=%d ddr4=%d tp0=%d moe=%d\n",
                                    tag, a.chunk, a.layer,
                                    int(a.h_after_eg != b.h_after_eg), int(a.h_after_attn != b.h_after_attn),
                                    int(a.h_d3 != b.h_d3), int(a.h_d4 != b.h_d4), int(a.h_p150 != b.h_p150),
                                    int(a.h_ddr4 != b.h_ddr4), int(a.h_tp0_moe != b.h_tp0_moe), int(a.h_after_moe != b.h_after_moe));
                        if (++diffs >= 6) break;
                    }
                }
                if (diffs == 0) std::printf("[M512_DIFF %s] ALL %zu LAYERS BIT-EXACT!\n", tag, n);
                std::fflush(stdout);
            };
            dump_diff("A_vs_B", log_a, log_b);
            dump_diff("A_vs_C", log_a, log_c);
        }

        // Measure M=512 double-buffered Engram overlap across 4 chunks [0..2048)
        impl_->clear_gpu_kv_state();
        impl_->forward_backbone_chunk(ovlp_toks.data(), 0, 512, true, 0, true, false, 0, false,
                                      {}, 0ULL, 0ULL, nullptr, nullptr, nullptr, nullptr,
                                      ovlp_toks.data() + 512, 512, 512, nullptr);
        impl_->accum_engram_wait_ms = 0.0;
        for (int c = 1; c < 4; ++c) {
            const int p0 = c * 512;
            const int* nxt = (c + 1 < 4) ? (ovlp_toks.data() + (c + 1) * 512) : nullptr;
            impl_->forward_backbone_chunk(ovlp_toks.data() + p0, p0, 512, true, 0, true, false, 0, false,
                                          {}, 0ULL, 0ULL, nullptr, nullptr, nullptr, nullptr,
                                          nxt, p0 + 512, (nxt ? 512 : 0), nullptr);
        }
        rec.engram_prefetch_wait_m512_ms = impl_->accum_engram_wait_ms / 3.0;
        rec.engram_prefetch_overlap_m512_ok =
            (rep_nonfinite == 0 && pf_nonfinite == 0 && rep_cos >= 0.99999 && pf_cos >= 0.99999 &&
             rec.engram_prefetch_wait_m512_ms < 0.50);

        // Measure M=1024 superchunk double-buffered Engram overlap across 4 x 1024 superchunks [0..4096)
        // + verify live M=1024 P150A x16->FABRIC_1D dispatch over /dsv41_p150_ipc!
        impl_->clear_gpu_kv_state();
        for (int sc = 0; sc < 4; ++sc) {
            if (sc == 1) impl_->accum_engram_wait_ms = 0.0;
            for (int sub = 0; sub < 2; ++sub) {
                const int idx = sc * 2 + sub;
                const int p0  = idx * 512;
                const int* nxt = (idx + 1 < 8) ? (ovlp_toks.data() + (idx + 1) * 512) : nullptr;
                impl_->forward_backbone_chunk(ovlp_toks.data() + p0, p0, 512, true, 0, true, false, 0, false,
                                              {}, 0ULL, 0ULL, nullptr, nullptr, nullptr, nullptr,
                                              nxt, p0 + 512, (nxt ? 512 : 0), nullptr);
            }
        }
        rec.engram_prefetch_wait_m1024_ms = impl_->accum_engram_wait_ms / 3.0;
        bool p150_m1024_ok = false;
        if (impl_->p150_shm.ptr != nullptr) {
            auto* shm = impl_->p150_shm.ptr;
            for (uint32_t r = 0; r < DSV41_P150_MAX_ROWS; ++r) {
                for (uint32_t d = 0; d < DSV41_P150_H; ++d) {
                    shm->x_in_bf16[size_t(r) * DSV41_P150_H + d] = ((r + d) & 1u) ? 0x3C00u : 0xBC00u; // +/- 0.0078125 BF16
                }
                shm->row_slots[r][0] = int32_t(r % 18u);
                shm->row_slots[r][1] = int32_t(18u + (r % 32u));
                shm->row_weights[r][0] = 0.6f;
                shm->row_weights[r][1] = 0.4f;
                for (uint32_t s = 2; s < DSV41_P150_MAX_SLOTS; ++s) {
                    shm->row_slots[r][s] = -1;
                    shm->row_weights[r][s] = 0.0f;
                }
            }
            shm->op = DSV41_P150_OP_MOE_FORWARD;
            shm->layer = 0u;
            shm->rows = DSV41_P150_MAX_ROWS; // Full 4,096-row P150A superchunk relay check
            shm->input_is_wht_rotated = impl_->e8_rans4_moe_layers_all ? 0u : 1u;
            const uint32_t seq1024 = ++impl_->p150_seq_counter;
            std::atomic_thread_fence(std::memory_order_release);
            shm->req_seq.store(seq1024, std::memory_order_release);
            dsv41_wait_p150_resp_or_throw(shm, seq1024, 15000ULL, "selfcheck_m4096");
            p150_m1024_ok = (shm->status == 0);
            uint64_t nz_cnt = 0;
            for (size_t i = 0; i < size_t(DSV41_P150_MAX_ROWS) * DSV41_P150_H; ++i) {
                const float fv = bf16_to_f32_host(shm->y_out_bf16[i]);
                if (!std::isfinite(fv)) p150_m1024_ok = false;
                if (fv != 0.0f) ++nz_cnt;
            }
            if (nz_cnt == 0ULL) p150_m1024_ok = false;
        }
        rec.engram_prefetch_overlap_m1024_ok =
            (p150_m1024_ok && rec.engram_prefetch_wait_m1024_ms < 0.75);
    }

    // -------------------------------------------------------------------------
    // 2. Deterministically Populate [0 .. 1,046,527] Tiered CSA2 KV + HSI Index
    //    (with Planted Needles at pos = 128, 524,288, and 900,000) + Real 20L CED
    //    & 40L Decoder Chunked Prefill Across [1,046,528 .. 1,048,543] (2,016 Toks)
    // -------------------------------------------------------------------------
    const auto t_pop0 = std::chrono::steady_clock::now();

    auto make_fixed_block128 = [&](const std::string& pattern) -> std::array<int32_t, 128> {
        std::string acc;
        acc.reserve(4096);
        while (acc.size() < 3200u) acc += pattern;
        std::vector<int32_t> v = tokenizer_.encode(acc, false);
        while (v.size() < 128u) {
            v.insert(v.end(), v.begin(), v.end());
        }
        std::array<int32_t, 128> out{};
        std::memcpy(out.data(), v.data(), 128u * sizeof(int32_t));
        return out;
    };

    // 16 authentic 128-token C++17 / gfx906 HIP source blocks from repo (eliminates synthetic SubsystemBlock router bias!)
    std::vector<std::array<int32_t, 128>> hay_blks(16);
    {
        std::vector<int32_t> repo_toks = tokenizer_.encode(real_repo_corpus, false);
        if (repo_toks.size() >= 16u * 128u) {
            for (int b = 0; b < 16; ++b) {
                std::memcpy(hay_blks[size_t(b)].data(),
                            repo_toks.data() + size_t(b) * 128u,
                            128u * sizeof(int32_t));
            }
        } else {
            for (int b = 0; b < 16; ++b) {
                hay_blks[size_t(b)] = make_fixed_block128(
                    "inline uint64_t mix_block_" + std::to_string(b) +
                    "(uint64_t a, uint64_t b) noexcept { return (a ^ (b * 0x9E3779B97F4A7C15ULL)) + 0xBF58476D1CE4E5B9ULL; }\n");
            }
        }
    }
    const std::array<int32_t, 128> needle_blk_128 = make_fixed_block128(
        "[NEEDLE_ALPHA_128] KRONECKER_SYMPLECTIC_PASSCODE = 739182; VERIFIED_RECORD_ALPHA_128 = 739182.\n");
    const std::array<int32_t, 128> needle_blk_524288 = make_fixed_block128(
        "[NEEDLE_BETA_524288] HADAMARD_SPECTRAL_PASSCODE = 482915; VERIFIED_RECORD_BETA_524288 = 482915.\n");
    const std::array<int32_t, 128> needle_blk_900000 = make_fixed_block128(
        "[NEEDLE_GAMMA_900000] SINKHORN_MANIFOLD_PASSCODE = 916403; VERIFIED_RECORD_GAMMA_900000 = 916403.\n");

    // Capture authentic unquantized pre-RoPE 20L CED latents & HSI keys for the 12 haystack blocks (blocks 4..15 = 1536 toks = 3 x 512)
    struct CapturedSpan {
        std::vector<uint16_t> lat[3][4];
        std::vector<uint16_t> idxk[3][4];
    };
    CapturedSpan hay_cap_3x512[3];
    {
        std::vector<int32_t> tpl_2048(2048);
        for (int b = 0; b < 16; ++b) {
            std::memcpy(tpl_2048.data() + b * 128, hay_blks[size_t(b)].data(), 128u * sizeof(int32_t));
        }
        impl_->clear_gpu_kv_state();
        impl_->forward_backbone_chunk(tpl_2048.data(), 0, 512, true, 0, true, false, 0, false);
        for (int g = 0; g < 3; ++g) {
            Impl::PreRopeSlotCapture cap{};
            impl_->pre_rope_cap = &cap;
            impl_->forward_backbone_chunk(tpl_2048.data() + (g + 1) * 512, (g + 1) * 512, 512,
                                          true, 0, true, false, 0, false);
            impl_->pre_rope_cap = nullptr;
            for (int tp = 0; tp < 3; ++tp) {
                for (int s = 0; s < 4; ++s) {
                    hay_cap_3x512[g].lat[tp][s]  = std::move(cap.lat[tp][s]);
                    hay_cap_3x512[g].idxk[tp][s] = std::move(cap.idxk[tp][s]);
                }
            }
        }
    }

    auto capture_single_needle128 = [&](const std::array<int32_t, 128>& nblk) -> CapturedSpan {
        std::vector<int32_t> seq256(256);
        std::memcpy(seq256.data(), hay_blks[0].data(), 128u * sizeof(int32_t));
        std::memcpy(seq256.data() + 128, nblk.data(), 128u * sizeof(int32_t));
        impl_->clear_gpu_kv_state();
        impl_->forward_backbone_chunk(seq256.data(), 0, 128, true, 0, true, false, 0, false);
        Impl::PreRopeSlotCapture cap{};
        impl_->pre_rope_cap = &cap;
        impl_->forward_backbone_chunk(seq256.data() + 128, 128, 128, true, 0, true, false, 0, false);
        impl_->pre_rope_cap = nullptr;
        CapturedSpan out{};
        for (int tp = 0; tp < 3; ++tp) {
            for (int s = 0; s < 4; ++s) {
                out.lat[tp][s]  = std::move(cap.lat[tp][s]);
                out.idxk[tp][s] = std::move(cap.idxk[tp][s]);
            }
        }
        return out;
    };

    const CapturedSpan needle_cap_128    = capture_single_needle128(needle_blk_128);
    const CapturedSpan needle_cap_524288 = capture_single_needle128(needle_blk_524288);
    const CapturedSpan needle_cap_900000 = capture_single_needle128(needle_blk_900000);

    // Populate [0 .. 1,046,527] (8,176 blocks = 2,044 x 512-token chunks) on all 3 MI50 ranks using resident scratch!
    impl_->clear_gpu_kv_state();
    constexpr int kPopEndPos = 1046528; // 8,176 * 128
    for (int tp = 0; tp < 3; ++tp) {
        DSV41_HIP_CHECK(hipSetDevice(tp));
        auto& c = impl_->ctx[tp];
        for (int s = 0; s < 4; ++s) {
            const int ratio = (s < 3) ? 2 : 1;
            const int n_lat = 512 / ratio; // 256 for r=2, 512 for r=1
            // Stage the 3 pre-RoPE templates into free d_q_bf16 (latents) and d_o_bf16 (idx_k) once per slot!
            for (int g = 0; g < 3; ++g) {
                DSV41_HIP_CHECK(hipMemcpyAsync(
                    c.d_q_bf16 + size_t(g) * size_t(n_lat) * kHeadDim,
                    hay_cap_3x512[g].lat[tp][s].data(),
                    size_t(n_lat) * kHeadDim * sizeof(uint16_t),
                    hipMemcpyHostToDevice, c.stream));
                DSV41_HIP_CHECK(hipMemcpyAsync(
                    c.d_o_bf16 + size_t(g) * size_t(n_lat) * kIndexHeadDim,
                    hay_cap_3x512[g].idxk[tp][s].data(),
                    size_t(n_lat) * kIndexHeadDim * sizeof(uint16_t),
                    hipMemcpyHostToDevice, c.stream));
            }
            for (int pos0 = 0, step = 0; pos0 < kPopEndPos; pos0 += 512, ++step) {
                const int g = step % 3;
                const int lat_slot_base = pos0 / ratio;
                DSV41_HIP_CHECK(hipMemcpyAsync(
                    c.d_latent_bf16,
                    c.d_q_bf16 + size_t(g) * size_t(n_lat) * kHeadDim,
                    size_t(n_lat) * kHeadDim * sizeof(uint16_t),
                    hipMemcpyDeviceToDevice, c.stream));
                DSV41_HIP_CHECK(hipMemcpyAsync(
                    c.d_idx_k_tmp_bf16,
                    c.d_o_bf16 + size_t(g) * size_t(n_lat) * kIndexHeadDim,
                    size_t(n_lat) * kIndexHeadDim * sizeof(uint16_t),
                    hipMemcpyDeviceToDevice, c.stream));
                launch_rope_tail64_bf16(c.d_idx_k_tmp_bf16, true, n_lat, 1, kIndexHeadDim,
                                        lat_slot_base * ratio, ratio, false, c.stream);
                launch_pack_index_k_fp4_ue8m0_32(c.d_idx_k_tmp_bf16,
                                                 c.d_index_k_fp4[s], c.d_index_k_ue8m0[s],
                                                 lat_slot_base, n_lat, c.stream);
                launch_ik_update_aabb128(c.d_index_k_fp4[s], c.d_index_k_ue8m0[s],
                                         c.d_ik_aabb_lo[s], c.d_ik_aabb_hi[s], c.d_ik_aabb_valid[s],
                                         lat_slot_base, n_lat, c.ik_aabb_max_pages[s], c.stream,
                                         c.d_ik_ball_center[s], c.d_ik_ball_rad[s]);
                launch_rope_tail64_bf16(c.d_latent_bf16, true, n_lat, 1, kHeadDim,
                                        lat_slot_base * ratio, ratio, false, c.stream);
                launch_pack_compress_kv_fp4_e4m3_16(c.d_latent_bf16,
                                                    c.d_comp_kv_fp4[s], c.d_comp_kv_e4m3[s],
                                                    lat_slot_base, n_lat, c.stream,
                                                    c.d_ext_comp_kv_fp4[s], c.d_ext_comp_kv_e4m3[s],
                                                    c.hot_comp_cap[s]);
            }
        }
    }

    auto write_needle_at_block = [&](int blk_idx, const CapturedSpan& ncap) {
        const int pos0 = blk_idx * 128;
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = impl_->ctx[tp];
            for (int s = 0; s < 4; ++s) {
                const int ratio = (s < 3) ? 2 : 1;
                const int n_lat = 128 / ratio;
                const int lat_slot_base = pos0 / ratio;
                DSV41_HIP_CHECK(hipMemcpyAsync(
                    c.d_latent_bf16, ncap.lat[tp][s].data(),
                    size_t(n_lat) * kHeadDim * sizeof(uint16_t),
                    hipMemcpyHostToDevice, c.stream));
                DSV41_HIP_CHECK(hipMemcpyAsync(
                    c.d_idx_k_tmp_bf16, ncap.idxk[tp][s].data(),
                    size_t(n_lat) * kIndexHeadDim * sizeof(uint16_t),
                    hipMemcpyHostToDevice, c.stream));
                launch_rope_tail64_bf16(c.d_idx_k_tmp_bf16, true, n_lat, 1, kIndexHeadDim,
                                        pos0, ratio, false, c.stream);
                launch_pack_index_k_fp4_ue8m0_32(c.d_idx_k_tmp_bf16,
                                                 c.d_index_k_fp4[s], c.d_index_k_ue8m0[s],
                                                 lat_slot_base, n_lat, c.stream);
                launch_ik_update_aabb128(c.d_index_k_fp4[s], c.d_index_k_ue8m0[s],
                                         c.d_ik_aabb_lo[s], c.d_ik_aabb_hi[s], c.d_ik_aabb_valid[s],
                                         lat_slot_base, n_lat, c.ik_aabb_max_pages[s], c.stream,
                                         c.d_ik_ball_center[s], c.d_ik_ball_rad[s]);
                launch_rope_tail64_bf16(c.d_latent_bf16, true, n_lat, 1, kHeadDim,
                                        pos0, ratio, false, c.stream);
                launch_pack_compress_kv_fp4_e4m3_16(c.d_latent_bf16,
                                                    c.d_comp_kv_fp4[s], c.d_comp_kv_e4m3[s],
                                                    lat_slot_base, n_lat, c.stream,
                                                    c.d_ext_comp_kv_fp4[s], c.d_ext_comp_kv_e4m3[s],
                                                    c.hot_comp_cap[s]);
            }
        }
    };

    // Plant needles at block 1 (pos = 128), block 4096 (pos = 524,288), and block 7031 (pos = 899,968 .. 900,095, containing pos = 900,000!)
    write_needle_at_block(1,    needle_cap_128);
    write_needle_at_block(4096, needle_cap_524288);
    write_needle_at_block(7031, needle_cap_900000);
    for (int tp = 0; tp < 3; ++tp) {
        DSV41_HIP_CHECK(hipSetDevice(tp));
        DSV41_HIP_CHECK(hipStreamSynchronize(impl_->ctx[tp].stream));
    }
    rec.populate_1m_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pop0).count();

    // Assemble exact token vector [0 .. 1,048,543] (1,048,544 tokens = 1,046,528 populated + 2,016 fresh prefill)
    constexpr int kPrefillEndPos = 1048544; // [0 .. 1,048,543]
    constexpr int kCedEndPos     = 1048384; // 1,856 CED tokens [1,046,528 .. 1,048,383] + 160 40L tokens [1,048,384 .. 1,048,543]
    std::vector<int32_t> seq_1m(kPrefillEndPos);
    for (int blk = 0; blk < 8176; ++blk) {
        const int g = (blk / 4) % 3;
        const int sub = blk & 3;
        const auto* src_blk = &hay_blks[size_t(4 + g * 4 + sub)];
        if (blk == 1)         src_blk = &needle_blk_128;
        else if (blk == 4096) src_blk = &needle_blk_524288;
        else if (blk == 7031) src_blk = &needle_blk_900000;
        std::memcpy(seq_1m.data() + size_t(blk) * 128u, src_blk->data(), 128u * sizeof(int32_t));
    }

    // Fill [1,046,528 .. 1,048,383] (1,856 tokens) with neutral C++ context and [1,048,384 .. 1,048,543] (160 tokens) with needle query!
    {
        std::vector<int32_t> mid_toks;
        while (mid_toks.size() < 1856u) {
            mid_toks.insert(mid_toks.end(), hay_blks[mid_toks.size() % 12u].begin(), hay_blks[mid_toks.size() % 12u].end());
        }
        std::memcpy(seq_1m.data() + kPopEndPos, mid_toks.data(), 1856u * sizeof(int32_t));

        const std::string q_tail_text =
            "\nRetrieve the three planted verification passcodes from the 1M context log:\n"
            "1) [NEEDLE_ALPHA_128] KRONECKER_SYMPLECTIC_PASSCODE (VERIFIED_RECORD_ALPHA_128)\n"
            "2) [NEEDLE_BETA_524288] HADAMARD_SPECTRAL_PASSCODE (VERIFIED_RECORD_BETA_524288)\n"
            "3) [NEEDLE_GAMMA_900000] SINKHORN_MANIFOLD_PASSCODE (VERIFIED_RECORD_GAMMA_900000)\n"
            "Report exact passcodes: KRONECKER_SYMPLECTIC_PASSCODE = ";
        std::vector<int32_t> q_ids = tokenizer_.encode(q_tail_text, false);
        std::vector<int32_t> pad_ids(hay_blks[15].begin(), hay_blks[15].end());
        while (pad_ids.size() + q_ids.size() < 160u) {
            pad_ids.insert(pad_ids.end(), hay_blks[14].begin(), hay_blks[14].end());
        }
        std::vector<int32_t> dec160;
        dec160.reserve(160u);
        const size_t keep_pad = (q_ids.size() < 160u) ? (160u - q_ids.size()) : 0u;
        dec160.insert(dec160.end(), pad_ids.begin(), pad_ids.begin() + keep_pad);
        if (q_ids.size() > 160u) {
            dec160.insert(dec160.end(), q_ids.end() - 160, q_ids.end());
        } else {
            dec160.insert(dec160.end(), q_ids.begin(), q_ids.end());
        }
        std::memcpy(seq_1m.data() + kCedEndPos, dec160.data(), 160u * sizeof(int32_t));
    }

    // Prime Engram rolling 4-gram boundary right before kPopEndPos = 1,046,528
    impl_->engram_cpu.ensure_seq_cache_capacity(1048576);
    impl_->engram_cpu.compute_hashes(seq_1m.data() + kPopEndPos - 8, 8, kPopEndPos - 8, nullptr, impl_->engram_hashes_buf);

    // Execute real 20L CED + 40L Decoder chunked prefill across [1,046,528 .. 1,048,543] (2,016 tokens)!
    struct TailChunk { int p0; int m; bool enc_only; int swa_fl; };
    const std::array<TailChunk, 5> tail_chunks = {{
        {1046528, 512, true,  1046528},
        {1047040, 512, true,  1046528},
        {1047552, 512, true,  1046528},
        {1048064, 320, true,  1046528},
        {1048384, 160, false, 1048384},
    }};
    const auto t_pf0 = std::chrono::steady_clock::now();
    for (size_t ci = 0; ci < tail_chunks.size(); ++ci) {
        const auto& tc = tail_chunks[ci];
        const bool is_last = (ci + 1u == tail_chunks.size());
        const int* nxt_ptr = is_last ? nullptr : (seq_1m.data() + tail_chunks[ci + 1u].p0);
        const int  nxt_pos = is_last ? 0 : tail_chunks[ci + 1u].p0;
        const int  nxt_m   = is_last ? 0 : tail_chunks[ci + 1u].m;
        impl_->forward_backbone_chunk(
            seq_1m.data() + tc.p0, tc.p0, tc.m,
            tc.enc_only,
            is_last ? 1 : 0,
            true,
            is_last,
            tc.swa_fl,
            false,
            {}, 0ULL, 0ULL, nullptr, nullptr, nullptr, nullptr,
            nxt_ptr, nxt_pos, nxt_m, nullptr);
    }
    impl_->update_mtp_window_from_target_hidden(kPrefillEndPos - kWindowSize, kWindowSize, 160 - kWindowSize);
    impl_->win_valid_from_20_39 = kCedEndPos;
    rec.prefill_tail_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
    rec.prefill_tail_tokens = kPrefillEndPos - kPopEndPos; // 2,016

    // Audit [1,048,384 .. 1,048,543] 40L logits + Layer 36 HSI top-512 selected global indices across [0 .. 1,048,543]!
    uint64_t nonfin = 0ULL;
    for (int v = 0; v < kVocabSize; ++v) {
        if (!std::isfinite(impl_->host_full_logits[size_t(v)])) ++nonfin;
    }
    std::vector<int32_t> h_topk_prefill(160u * size_t(kIndexTopk), -1);
    DSV41_HIP_CHECK(hipSetDevice(0));
    DSV41_HIP_CHECK(hipMemcpy(h_topk_prefill.data(), impl_->ctx[0].d_comp_topk_idxs,
                              h_topk_prefill.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
    bool idx_ok = true;
    bool hit_128 = false, hit_524288 = false, hit_900000 = false;
    for (int32_t idx : h_topk_prefill) {
        if (idx == -1) continue;
        if (idx < 0 || idx >= kPrefillEndPos) {
            idx_ok = false;
        } else {
            if (idx >= 128 && idx < 256)       hit_128 = true;
            if (idx >= 524288 && idx < 524416) hit_524288 = true;
            if (idx >= 899968 && idx < 900096) hit_900000 = true;
        }
    }
    rec.int32_overflow_free     = idx_ok;
    rec.needle_128_retrieved    = hit_128;
    rec.needle_524288_retrieved = hit_524288;
    rec.needle_900000_retrieved = hit_900000;

    // -------------------------------------------------------------------------
    // 3. Live Production Linear M = 6 DSpark Decode Past 1,048,544 -> 1,048,575
    //    (32 Real 40-Layer + DSpark Speculative Bursts up to 1M - 1 Ceiling!)
    // -------------------------------------------------------------------------
    impl_->cached_tokens = std::move(seq_1m);
    impl_->cached_tokens.reserve(1048576u);

    for (int tp = 0; tp < 3; ++tp) {
        DSV41_HIP_CHECK(hipSetDevice(tp));
        DSV41_HIP_CHECK(hipMemsetAsync(impl_->ctx[tp].d_ik_stat_kept, 0, 4u * sizeof(uint64_t), impl_->ctx[tp].stream));
        DSV41_HIP_CHECK(hipMemsetAsync(impl_->ctx[tp].d_ik_stat_total, 0, 4u * sizeof(uint64_t), impl_->ctx[tp].stream));
    }

    std::mt19937_64 rng(20261115ULL);
    std::vector<float> target_probs;
    int32_t cur_anchor = Impl::build_probs_and_sample(
        impl_->host_full_logits.data(), 0.0f, 1.0f, target_probs, rng);
    if (cur_anchor == Dsv41SpecialTokens::kEos) cur_anchor = 299;
    impl_->enqueue_anchor_engram_prefetch(cur_anchor, kPrefillEndPos);

    // Phase 3A: Advance sequentially from pos = 1,048,544 right up to pos = 1,048,575 (cached_tokens.size() == 1,048,576)!
    double sum_burst_ms = 0.0;
    int total_emitted_toks = 0;

    auto run_one_m6_burst = [&](int burst_idx, int cur_pos, bool commit_advance) {
        const int rem_ctx = 1048576 - cur_pos;
        impl_->reset_stage_timers();
        const auto t_step0 = std::chrono::steady_clock::now();
        double dsp_ms = 0.0;
        double smp_ms = 0.0;
        int accepted_A = 1;

        if (rem_ctx >= 6) {
            int used_tree_nodes = 0;
            std::array<int32_t, kDSparkBlockSize> drafts{};
            const auto td0 = std::chrono::steady_clock::now();
            int B = impl_->forward_dspark_draft(
                cur_anchor, cur_pos, 0.0f, 1.0f, 1.0f, rng, drafts,
                /*target_tree_nodes=*/0, /*rem_budget=*/64,
                &used_tree_nodes, nullptr, nullptr, nullptr);
            dsp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            B = std::clamp(B, 1, std::min(int(kDSparkBlockSize), rem_ctx - 1));

            std::array<int32_t, 1 + kDSparkBlockSize> verify_tokens{};
            verify_tokens[0] = cur_anchor;
            for (int k = 0; k < B; ++k) {
                verify_tokens[size_t(1 + k)] = (drafts[size_t(k)] > 0) ? drafts[size_t(k)] : (300 + k);
            }
            const int M_ver = 1 + B;

            impl_->forward_backbone_chunk(
                verify_tokens.data(), cur_pos, M_ver,
                false, M_ver, false, true);

            for (size_t r = 0; r < size_t(M_ver) * size_t(kVocabSize); ++r) {
                if (!std::isfinite(impl_->host_full_logits[r])) ++nonfin;
            }

            const auto ts0 = std::chrono::steady_clock::now();
            int k_acc = 0;
            int32_t bonus_or_resampled = -1;
            for (int k = 0; k < B; ++k) {
                float* t_logits = impl_->host_full_logits.data() + size_t(k) * kVocabSize;
                const int32_t greedy_t = Impl::build_probs_and_sample(t_logits, 0.0f, 1.0f, target_probs, rng);
                if (verify_tokens[size_t(1 + k)] == greedy_t) {
                    ++k_acc;
                } else {
                    bonus_or_resampled = greedy_t;
                    break;
                }
            }
            if (k_acc == B) {
                float* b_logits = impl_->host_full_logits.data() + size_t(B) * kVocabSize;
                bonus_or_resampled = Impl::build_probs_and_sample(b_logits, 0.0f, 1.0f, target_probs, rng);
            }
            smp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

            if (commit_advance && cur_pos + 1 + k_acc > 1048576) {
                k_acc = 1048576 - cur_pos - 1;
            }
            accepted_A = 1 + k_acc;
            if (commit_advance) {
                impl_->commit_verified_backbone_state(cur_pos, M_ver, accepted_A);
                impl_->update_mtp_window_from_target_hidden(cur_pos, accepted_A, 0);
                for (int s = 0; s < accepted_A; ++s) {
                    impl_->cached_tokens.push_back(verify_tokens[size_t(s)]);
                }
                int32_t bonus = bonus_or_resampled;
                if (bonus < 0 || bonus == Dsv41SpecialTokens::kEos) bonus = 301;
                cur_anchor = bonus;
                if (impl_->cached_tokens.size() < 1048576u) {
                    impl_->enqueue_anchor_engram_prefetch(cur_anchor, static_cast<int>(impl_->cached_tokens.size()));
                }
            }
        } else {
            // Final tail steps when rem_ctx < 6 (steps cleanly to exact pos = 1,048,575!)
            impl_->forward_backbone_chunk(&cur_anchor, cur_pos, 1, false, 1, true, true);
            for (int v = 0; v < kVocabSize; ++v) {
                if (!std::isfinite(impl_->host_full_logits[size_t(v)])) ++nonfin;
            }
            impl_->update_mtp_window_from_target_hidden(cur_pos, 1, 0);
            impl_->cached_tokens.push_back(cur_anchor);
            const auto ts0 = std::chrono::steady_clock::now();
            int32_t nxt = Impl::build_probs_and_sample(impl_->host_full_logits.data(), 0.0f, 1.0f, target_probs, rng);
            if (nxt == Dsv41SpecialTokens::kEos) nxt = 307;
            smp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            cur_anchor = nxt;
            accepted_A = 1;
            if (impl_->cached_tokens.size() < 1048576u) {
                impl_->enqueue_anchor_engram_prefetch(cur_anchor, static_cast<int>(impl_->cached_tokens.size()));
            }
        }

        const double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        Dsv411MDecodeBurstRow row{};
        row.burst_idx       = burst_idx;
        row.pos_start       = cur_pos;
        row.pos_end         = commit_advance ? (cur_pos + accepted_A - 1) : (cur_pos + 5);
        row.accepted_tokens = accepted_A;
        row.step_ms         = step_ms;
        row.tok_s           = (step_ms > 0.0) ? (1000.0 * double(accepted_A) / step_ms) : 0.0;
        row.attn_ms         = impl_->accum_attn_ms;
        row.hsi_ms          = impl_->accum_hsi_ms;
        row.hsi_gpu_ms      = impl_->accum_hsi_gpu_ms;
        row.moe_ms          = impl_->accum_mi50_moe_ms;
        row.p150w_ms        = impl_->accum_p150_wait_ms;
        row.d34w_ms         = impl_->accum_d34_wait_ms;
        row.ddr4w_ms        = impl_->accum_ddr4_wait_ms;
        row.ar_ms           = impl_->accum_allreduce_ms;
        row.dsp_ms          = dsp_ms;
        row.smp_ms          = smp_ms;
        row.egw_ms          = impl_->accum_engram_wait_ms;
        rec.bursts.push_back(row);
        sum_burst_ms += step_ms;
        total_emitted_toks += accepted_A;
    };

    while (impl_->cached_tokens.size() < 1048576u && rec.bursts.size() < 32u) {
        run_one_m6_burst(static_cast<int>(rec.bursts.size()),
                         static_cast<int>(impl_->cached_tokens.size()),
                         /*commit_advance=*/true);
    }
    // Guarantee cached_tokens reaches exact 1,048,576 (pos = 1,048,575) if 32 M=1 steps happened
    while (impl_->cached_tokens.size() < 1048576u) {
        const int cp = static_cast<int>(impl_->cached_tokens.size());
        impl_->forward_backbone_chunk(&cur_anchor, cp, 1, false, 1, true, true);
        impl_->update_mtp_window_from_target_hidden(cp, 1, 0);
        impl_->cached_tokens.push_back(cur_anchor);
        cur_anchor = Impl::build_probs_and_sample(impl_->host_full_logits.data(), 0.0f, 1.0f, target_probs, rng);
        if (cur_anchor == Dsv41SpecialTokens::kEos) cur_anchor = 311;
    }
    rec.decode_final_pos = static_cast<int>(impl_->cached_tokens.size()) - 1; // 1,048,575!

    // Extract boundary + 1M tail .kvblk blocks ({0, 1, 4095, 4096, 7031, 8184..8191}) NOW while [0..1,048,575] is 100% sequential!
    const std::array<int, 13> target_blks = {{0, 1, 4095, 4096, 7031, 8184, 8185, 8186, 8187, 8188, 8189, 8190, 8191}};
    std::vector<std::shared_ptr<RadixBlockEntry>> saved_entries(target_blks.size());
    for (size_t i = 0; i < target_blks.size(); ++i) {
        const int b = target_blks[i];
        auto ent = std::make_shared<RadixBlockEntry>();
        std::memcpy(ent->tokens.data(), impl_->cached_tokens.data() + size_t(b) * 128u, 128u * sizeof(int32_t));
        ent->extra_salt = uint64_t(b + 1);
        ent->key = step_radix_hash(impl_->root_radix_key(), ent->tokens.data(), ent->extra_salt);
        impl_->extract_single_radix_block_from_gpu(b, ent->data.data());
        saved_entries[i] = std::move(ent);
    }

    // Complete remaining bursts up to exact 32 real 40L + Linear M=6 DSpark bursts at pos = 1,048,570 (T_comp = 1,048,576)!
    if (rec.bursts.size() < 32u) {
        cur_anchor = impl_->cached_tokens[1048570];
        while (rec.bursts.size() < 32u) {
            impl_->enqueue_anchor_engram_prefetch(cur_anchor, 1048570);
            run_one_m6_burst(static_cast<int>(rec.bursts.size()), 1048570, /*commit_advance=*/false);
        }
        // Restore clean sequential [1,048,570 .. 1,048,575] block 8,191 compressed KV across all 3 ranks!
        int ping = 0;
        const std::shared_ptr<RadixBlockEntry> b8191 = saved_entries.back();
        impl_->stage_and_enqueue_radix_chunk_gpu(&b8191, 8191, 1, ping);
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipStreamSynchronize(impl_->ctx[tp].stream));
        }
    }

    // Read back per-slot IkSubAabb128 page-skip rates across all 3 ranks (L2, L8, L14, L20)!
    {
        uint64_t sum_kept[4]{}, sum_tot[4]{};
        for (int tp = 0; tp < 3; ++tp) {
            uint64_t k4[4]{}, t4[4]{};
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipMemcpy(k4, impl_->ctx[tp].d_ik_stat_kept,  4u * sizeof(uint64_t), hipMemcpyDeviceToHost));
            DSV41_HIP_CHECK(hipMemcpy(t4, impl_->ctx[tp].d_ik_stat_total, 4u * sizeof(uint64_t), hipMemcpyDeviceToHost));
            for (int s = 0; s < 4; ++s) { sum_kept[s] += k4[s]; sum_tot[s] += t4[s]; }
        }
        for (int s = 0; s < 4; ++s) {
            rec.aabb_skip_pct[s] = (sum_tot[s] > 0ULL)
                ? (100.0 * (1.0 - double(sum_kept[s]) / double(sum_tot[s])))
                : 0.0;
        }
    }

    rec.decode_bursts_completed = static_cast<int>(rec.bursts.size());
    rec.decode_total_emitted    = total_emitted_toks;
    rec.decode_mean_step_ms     = rec.bursts.empty() ? 0.0 : (sum_burst_ms / double(rec.bursts.size()));
    rec.decode_agg_tok_s        = (sum_burst_ms > 0.0) ? (1000.0 * double(total_emitted_toks) / sum_burst_ms) : 0.0;
    rec.nonfinite_count         = nonfin;

    // -------------------------------------------------------------------------
    // 2B. Full 8,192-Block (T_comp = 1,048,576) v_dot2_f32_f16 vs FP32 HSI Top-64
    //     Block Overlap (>= 99.8%) & CSA2 Sparse Attention Output Cosine (>= 0.99999)
    // -------------------------------------------------------------------------
    {
        // Run L0..L19 + L20 QKV/Indexer Q setup on the final 8 sequential tokens [1,048,568 .. 1,048,575]
        constexpr int kM8 = 8;
        constexpr int kPos8 = 1048568;
        constexpr int kTcomp1M = 1048576; // 8,192 x 128-token candidate blocks!
        constexpr int l20 = 20;
        constexpr int kv_slot = 3;

        impl_->engram_cpu.compute_hashes(impl_->cached_tokens.data() + kPos8, kM8, kPos8, nullptr, impl_->engram_hashes_buf);
        const int bidx = impl_->eg_host_ping;
        impl_->eg_host_ping ^= 1;
        impl_->enqueue_engram_prefetch(0, 0, kM8, nullptr, 0, bidx, 0);
        impl_->enqueue_engram_prefetch(1, 1, kM8, nullptr, 0, bidx, 0);
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = impl_->ctx[tp];
            DSV41_HIP_CHECK(hipMemcpyAsync(c.d_token_ids, impl_->cached_tokens.data() + kPos8,
                                           size_t(kM8) * sizeof(int32_t), hipMemcpyHostToDevice, c.stream));
            launch_tp_embed_bf16(c.d_token_ids, c.d_embed_w, c.d_part_bf16,
                                 kM8, kDim, c.vocab_offset, c.vocab_rows, c.stream);
        }
        impl_->all_reduce_tp3_bf16(impl_->ctx[0].d_part_bf16, impl_->ctx[1].d_part_bf16, impl_->ctx[2].d_part_bf16,
                                   impl_->ctx[0].d_x_bf16,    impl_->ctx[1].d_x_bf16,    impl_->ctx[2].d_x_bf16,
                                   size_t(kM8) * kDim);
        int h_slot = 0;
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            launch_hc_init(impl_->ctx[tp].d_x_bf16, impl_->ctx[tp].d_h_bf16[0], impl_->ctx[tp].d_pre_mix_f32[0], kM8, impl_->ctx[tp].stream);
        }
        int sh_k = 0;
        for (int l = 0; l < 20; ++l) {
            if (l == 1)  impl_->forward_engram_layer(0, 0, h_slot, kM8, false);
            if (l == 14) impl_->forward_engram_layer(1, 1, h_slot, kM8, false);
            const int nxt = h_slot ^ 1;
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = impl_->ctx[tp];
                const auto& b = c.blocks[l];
                launch_hc_mixes(c.d_h_bf16[h_slot], b.d_hc_attn_fn, b.d_hc_attn_scale, b.d_hc_attn_base,
                                c.d_hc_rsqrt_f32, c.d_hc_mixes_f32, c.d_pre_mix_f32[nxt], c.d_post_mix_f32, c.d_comb_mix_f32,
                                kM8, kNormEps, kHcSinkhornIters, kHcEps, c.stream);
                launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[h_slot], c.d_pre_mix_f32[h_slot], b.d_attn_norm,
                                           c.d_x_bf16, nullptr, kM8, kNormEps, c.stream);
            }
            impl_->forward_backbone_attention(l, kPos8, kM8, h_slot, nxt, kPos8 - kWindowSize, false, true, sh_k);
            h_slot = nxt;
            const int nxt2 = h_slot ^ 1;
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = impl_->ctx[tp];
                const auto& b = c.blocks[l];
                launch_hc_mixes(c.d_h_bf16[h_slot], b.d_hc_ffn_fn, b.d_hc_ffn_scale, b.d_hc_ffn_base,
                                c.d_hc_rsqrt_f32, c.d_hc_mixes_f32, c.d_pre_mix_f32[nxt2], c.d_post_mix_f32, c.d_comb_mix_f32,
                                kM8, kNormEps, kHcSinkhornIters, kHcEps, c.stream);
                launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[h_slot], c.d_pre_mix_f32[h_slot], b.d_ffn_norm,
                                           c.d_x_bf16, nullptr, kM8, kNormEps, c.stream,
                                           impl_->e8_rans4_moe_layers_all ? nullptr : b.d_signs_h,
                                           impl_->e8_rans4_moe_layers_all ? nullptr : c.d_x_rot_f16,
                                           (!impl_->e8_rans4_moe_layers_all && tp == 0) ? c.d_part_bf16 : nullptr);
            }
            impl_->forward_block_moe(l, kM8, h_slot, nxt2, false, false);
            h_slot = nxt2;
        }

        // Prepare Layer 20 Q, KV_cur, and Indexer Q across tp = 0..2
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = impl_->ctx[tp];
            const auto& b = c.blocks[l20];
            launch_hc_pre_rmsnorm_bf16(c.d_h_bf16[h_slot], c.d_pre_mix_f32[h_slot], b.d_attn_norm,
                                       c.d_x_bf16, nullptr, kM8, kNormEps, c.stream);
            launch_act_quant_ue8m0_32(c.d_x_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, kM8, kDim, false, c.stream);
            launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_wqkv_w, b.d_wqkv_s, c.d_qkv_bf16, nullptr,
                            kM8, kQkvConcatRows, kDim, false, false, c.stream);
            launch_split_qkv_norm_rope_quant(c.d_qkv_bf16, b.d_q_norm, b.d_kv_norm, true,
                                             c.d_qr_bf16, c.d_kv_cur_bf16, kM8, kPos8, kNormEps, c.stream);
            launch_act_quant_ue8m0_32(c.d_qr_bf16, c.d_fp8_act, c.d_fp8_scale, nullptr, kM8, kQLoraRank, false, c.stream);
            launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_wq_b_w, b.d_wq_b_s, c.d_q_bf16, nullptr,
                            kM8, b.h_cnt * kHeadDim, kQLoraRank, false, false, c.stream);
            launch_rope_tail64_bf16(c.d_q_bf16, true, kM8, b.h_cnt, kHeadDim, kPos8, 1, false, c.stream);
            launch_fp8_gemm(c.d_fp8_act, c.d_fp8_scale, b.d_idx_wq_b_w, b.d_idx_wq_b_s, c.d_idx_q_bf16, nullptr,
                            kM8, b.ih_cnt * kIndexHeadDim, kQLoraRank, false, false, c.stream);
            launch_rope_tail64_bf16(c.d_idx_q_bf16, true, kM8, b.ih_cnt, kIndexHeadDim, kPos8, 1, false, c.stream);
            launch_fp4_quant_dequant_ue8m0_32_inplace(c.d_idx_q_bf16, kM8 * b.ih_cnt, kIndexHeadDim, c.stream);
            launch_bf16_gemm(c.d_x_bf16, b.d_idx_weights_proj, c.d_idx_weights_bf16, nullptr,
                             kM8, b.ih_cnt, kDim, false, c.stream);
        }

        auto eval_hsi_and_csa2 = [&](bool force_fp32,
                                     std::vector<std::array<int, 64>>& out_top64_blks,
                                     std::vector<uint16_t>& out_csa2_o) {
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = impl_->ctx[tp];
                const auto& b = c.blocks[l20];
                launch_indexer_score(c.d_idx_q_bf16, c.d_index_k_fp4[kv_slot], c.d_index_k_ue8m0[kv_slot],
                                     c.d_idx_weights_bf16, c.d_part_f32,
                                     kM8, b.ih_cnt, kTcomp1M, c.stream, force_fp32);
            }
            impl_->all_reduce_tp3_f32(impl_->ctx[0].d_part_f32, impl_->ctx[1].d_part_f32, impl_->ctx[2].d_part_f32,
                                      impl_->ctx[0].d_sum_f32,  impl_->ctx[1].d_sum_f32,  impl_->ctx[2].d_sum_f32,
                                      size_t(kM8) * size_t(kTcomp1M));

            // Copy [8, 1,048,576] reduced HSI scores on tp=0 BEFORE k_indexer_candidates_and_topk masks in-place,
            // and compute exact top-64 128-token candidate blocks across all 8,192 blocks (1,048,576 / 128)!
            std::vector<float> h_scores(size_t(kM8) * size_t(kTcomp1M));
            DSV41_HIP_CHECK(hipSetDevice(0));
            DSV41_HIP_CHECK(hipStreamSynchronize(impl_->ctx[0].stream));
            DSV41_HIP_CHECK(hipMemcpy(h_scores.data(), impl_->ctx[0].d_sum_f32,
                                      h_scores.size() * sizeof(float), hipMemcpyDeviceToHost));
            out_top64_blks.resize(kM8);
            for (int m = 0; m < kM8; ++m) {
                const int causal_limit = kPos8 + m + 1;
                std::vector<std::pair<float, int>> blk_sc(8192);
                const float* srow = h_scores.data() + size_t(m) * size_t(kTcomp1M);
                for (int blk = 0; blk < 8192; ++blk) {
                    float mx = -INFINITY;
                    const int t0 = blk * 128;
                    const int t1 = std::min(t0 + 128, causal_limit);
                    for (int t = t0; t < t1; ++t) {
                        if (srow[t] > mx) mx = srow[t];
                    }
                    blk_sc[size_t(blk)] = {mx, blk};
                }
                std::partial_sort(blk_sc.begin(), blk_sc.begin() + 64, blk_sc.end(),
                                  [](const auto& x, const auto& y) {
                                      return (x.first != y.first) ? (x.first > y.first) : (x.second < y.second);
                                  });
                for (int k = 0; k < 64; ++k) {
                    out_top64_blks[size_t(m)][size_t(k)] = blk_sc[size_t(k)].second;
                }
            }

            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = impl_->ctx[tp];
                const auto& b = c.blocks[l20];
                launch_indexer_candidates_and_topk(
                    c.d_sum_f32, c.d_cand_block_mask, c.cand_block_stride, c.d_comp_topk_idxs,
                    kM8, kTcomp1M, kPos8, 1, 1, kIndexTopk, c.stream);
                launch_sparse_attn(
                    c.d_q_bf16, b.d_attn_sink, c.d_win_kv[l20], c.d_kv_cur_bf16,
                    kPos8, kPos8 - kWindowSize, false,
                    c.d_comp_kv_fp4[kv_slot], c.d_comp_kv_e4m3[kv_slot], c.d_comp_topk_idxs, kIndexTopk,
                    c.d_part_f32, c.d_o_bf16, kM8, b.h_cnt, c.stream,
                    {}, 0ULL,
                    c.d_ext_comp_kv_fp4[kv_slot], c.d_ext_comp_kv_e4m3[kv_slot],
                    c.hot_comp_cap[kv_slot], false);
            }
            out_csa2_o.resize(size_t(3 * kM8 * impl_->ctx[0].blocks[l20].h_cnt * kHeadDim));
            size_t out_off = 0;
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                DSV41_HIP_CHECK(hipStreamSynchronize(impl_->ctx[tp].stream));
                const size_t n_el = size_t(kM8) * size_t(impl_->ctx[tp].blocks[l20].h_cnt) * kHeadDim;
                DSV41_HIP_CHECK(hipMemcpy(out_csa2_o.data() + out_off, impl_->ctx[tp].d_o_bf16,
                                          n_el * sizeof(uint16_t), hipMemcpyDeviceToHost));
                out_off += n_el;
            }
        };

        std::vector<std::array<int, 64>> top64_vdot2, top64_fp32;
        std::vector<uint16_t> csa2_vdot2, csa2_fp32;
        eval_hsi_and_csa2(false, top64_vdot2, csa2_vdot2);
        eval_hsi_and_csa2(true,  top64_fp32,  csa2_fp32);

        int overlap_hits = 0;
        for (int m = 0; m < kM8; ++m) {
            for (int a : top64_vdot2[size_t(m)]) {
                for (int b : top64_fp32[size_t(m)]) {
                    if (a == b) { ++overlap_hits; break; }
                }
            }
        }
        rec.hsi_top64_overlap_pct = 100.0 * double(overlap_hits) / double(kM8 * 64);
        rec.csa2_vdot2_vs_fp32_cos = cosine_and_max_abs_bf16(
            csa2_vdot2.data(), csa2_fp32.data(), csa2_vdot2.size(), rec.csa2_vdot2_vs_fp32_max_abs);

        // Cut C-4 Fail-Closed Exact Set-Equality Audit: IkSubAabb128 vs Full Brute-Force HSI at 128K & 1M (L20 mode=1)!
        auto check_aabb_exact_at_tcomp = [&](int test_tcomp, int test_pos) -> bool {
            const int test_m = 6;
            const int n_pages = (test_tcomp + 127) / 128;
            const int p_cuts[4] = {0, n_pages / 3, (2 * n_pages) / 3, n_pages};
            const int P_pilot = 136;

            // 1. Run exact brute-force v_dot2_f32_f16 HSI (same 32-head FP4x2 scoring, 0 pages skipped!)
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = impl_->ctx[tp];
                const auto& b = c.blocks[l20];
                launch_indexer_score(c.d_idx_q_bf16, c.d_index_k_fp4[kv_slot], c.d_index_k_ue8m0[kv_slot],
                                     c.d_idx_weights_bf16, c.d_part_f32, test_m, b.ih_cnt, test_tcomp, c.stream, false);
            }
            impl_->all_reduce_tp3_f32(impl_->ctx[0].d_part_f32, impl_->ctx[1].d_part_f32, impl_->ctx[2].d_part_f32,
                                      impl_->ctx[0].d_sum_f32,  impl_->ctx[1].d_sum_f32,  impl_->ctx[2].d_sum_f32,
                                      size_t(test_m) * size_t(test_tcomp));
            std::vector<float> ref_scores(size_t(test_m) * size_t(test_tcomp));
            DSV41_HIP_CHECK(hipSetDevice(0));
            DSV41_HIP_CHECK(hipStreamSynchronize(impl_->ctx[0].stream));
            DSV41_HIP_CHECK(hipMemcpy(ref_scores.data(), impl_->ctx[0].d_sum_f32,
                                      ref_scores.size() * sizeof(float), hipMemcpyDeviceToHost));
            launch_indexer_candidates_and_topk(
                impl_->ctx[0].d_sum_f32, impl_->ctx[0].d_cand_block_mask, impl_->ctx[0].cand_block_stride,
                impl_->ctx[0].d_comp_topk_idxs, test_m, test_tcomp, test_pos, 1, 1, kIndexTopk, impl_->ctx[0].stream,
                {}, 0ULL, 0, impl_->ctx[0].d_cand_block_ids, impl_->ctx[0].d_cand_block_cnt);
            std::vector<int32_t> ref_topk(size_t(test_m) * size_t(kIndexTopk));
            std::vector<int32_t> ref_cids(size_t(test_m) * 2048u);
            std::vector<int32_t> ref_ccnt(static_cast<size_t>(test_m), 0);
            DSV41_HIP_CHECK(hipStreamSynchronize(impl_->ctx[0].stream));
            DSV41_HIP_CHECK(hipMemcpy(ref_topk.data(), impl_->ctx[0].d_comp_topk_idxs, ref_topk.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            DSV41_HIP_CHECK(hipMemcpy(ref_cids.data(), impl_->ctx[0].d_cand_block_ids, ref_cids.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            DSV41_HIP_CHECK(hipMemcpy(ref_ccnt.data(), impl_->ctx[0].d_cand_block_cnt, ref_ccnt.size() * sizeof(int32_t), hipMemcpyDeviceToHost));

            // 2. Run IkSubAabb128 + TP3 T_comp/3 32-head HSI
            const uint64_t s1 = ++impl_->host_ar_seq;
            HostRingAllReduceSlot* sl1 = &impl_->h_ar_ring[(s1 - 1ULL) & (kHostArRingSlots - 1ULL)];
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = impl_->ctx[tp];
                const int pb = p_cuts[tp], lp = p_cuts[tp + 1] - pb;
                launch_ik_allgather_qw_tp3(c.d_idx_q_bf16, c.d_idx_weights_bf16, c.d_ik_q_all_bf16, c.d_ik_w_all_bf16,
                                           sl1, tp, s1, test_m, c.stream, c.d_ik_q_all_f16, c.d_ik_q_gsc_f32);
                launch_ik_sub_aabb_bound_32h(c.d_ik_q_all_bf16, c.d_ik_w_all_bf16,
                                             c.d_ik_aabb_lo[kv_slot], c.d_ik_aabb_hi[kv_slot], c.d_ik_aabb_valid[kv_slot],
                                             c.d_ik_u_f32, test_m, pb, lp, test_pos, c.stream,
                                             c.d_ik_ball_center[kv_slot], c.d_ik_ball_rad[kv_slot]);
                launch_ik_select_pilot_pages(c.d_ik_u_f32, c.d_ik_u_f32 + size_t(test_m) * size_t(lp),
                                             c.d_ik_kept_pages, c.d_ik_pilot_flags, c.d_ik_counts,
                                             test_m, pb, lp, P_pilot, c.stream);
                launch_ik_score_pages_32h(c.d_ik_q_all_bf16, c.d_index_k_fp4[kv_slot], c.d_index_k_ue8m0[kv_slot],
                                          c.d_ik_w_all_bf16, c.d_ik_kept_pages, c.d_ik_counts,
                                          c.d_part_f32, test_m, test_tcomp, lp, false, c.stream,
                                          c.d_ik_q_all_f16, c.d_ik_q_gsc_f32);
                launch_ik_pilot_theta(c.d_part_f32, c.d_ik_kept_pages, c.d_ik_counts,
                                      reinterpret_cast<float*>(c.d_fp8_act), c.d_ik_theta_f32,
                                      test_m, test_tcomp, lp, P_pilot, test_pos, 1, 1, kIndexTopk, {}, 0ULL, 0, c.stream);
            }
            const uint64_t s2 = ++impl_->host_ar_seq;
            HostRingAllReduceSlot* sl2 = &impl_->h_ar_ring[(s2 - 1ULL) & (kHostArRingSlots - 1ULL)];
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = impl_->ctx[tp];
                const int pb = p_cuts[tp], lp = p_cuts[tp + 1] - pb;
                launch_ik_max_theta_tp3(c.d_ik_theta_f32, sl2, tp, s2, test_m, c.stream);
                launch_ik_filter_rem_pages(c.d_ik_u_f32, c.d_ik_theta_f32, c.d_ik_pilot_flags,
                                           c.d_ik_kept_pages, c.d_ik_counts, nullptr, nullptr, test_m, pb, lp, c.stream);
                launch_ik_score_pages_32h(c.d_ik_q_all_bf16, c.d_index_k_fp4[kv_slot], c.d_index_k_ue8m0[kv_slot],
                                          c.d_ik_w_all_bf16, c.d_ik_kept_pages, c.d_ik_counts,
                                          c.d_part_f32, test_m, test_tcomp, lp, true, c.stream,
                                          c.d_ik_q_all_f16, c.d_ik_q_gsc_f32);
                launch_ik_local_extract_topk(c.d_part_f32, c.d_ik_kept_pages, c.d_ik_counts,
                                             reinterpret_cast<float*>(c.d_fp8_act),
                                             c.d_ik_local_topk_score, c.d_ik_local_topk_idx,
                                             c.d_ik_local_blk_score, c.d_ik_local_blk_id, c.d_ik_local_blk_cnt,
                                             test_m, test_tcomp, lp, test_pos, 1, 1, kIndexTopk, {}, 0ULL, 0, c.stream);
            }
            const uint64_t s3 = ++impl_->host_ar_seq;
            HostRingAllReduceSlot* sl3 = &impl_->h_ar_ring[(s3 - 1ULL) & (kHostArRingSlots - 1ULL)];
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = impl_->ctx[tp];
                launch_ik_tp3_merge_topk(c.d_ik_local_topk_score, c.d_ik_local_topk_idx,
                                         c.d_ik_local_blk_score, c.d_ik_local_blk_id, c.d_ik_local_blk_cnt,
                                         reinterpret_cast<float*>(c.d_fp8_act),
                                         c.d_comp_topk_idxs, c.d_cand_block_mask, c.cand_block_stride,
                                         c.d_cand_block_ids, c.d_cand_block_cnt,
                                         sl3, tp, s3, test_m, test_tcomp, 1, kIndexTopk, c.stream);
            }
            DSV41_HIP_CHECK(hipSetDevice(0));
            DSV41_HIP_CHECK(hipStreamSynchronize(impl_->ctx[0].stream));
            std::vector<int32_t> aabb_topk(size_t(test_m) * size_t(kIndexTopk));
            std::vector<int32_t> aabb_cids(size_t(test_m) * 2048u);
            std::vector<int32_t> aabb_ccnt(static_cast<size_t>(test_m), 0);
            DSV41_HIP_CHECK(hipMemcpy(aabb_topk.data(), impl_->ctx[0].d_comp_topk_idxs, aabb_topk.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            DSV41_HIP_CHECK(hipMemcpy(aabb_cids.data(), impl_->ctx[0].d_cand_block_ids, aabb_cids.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            DSV41_HIP_CHECK(hipMemcpy(aabb_ccnt.data(), impl_->ctx[0].d_cand_block_cnt, aabb_ccnt.size() * sizeof(int32_t), hipMemcpyDeviceToHost));

            int key_mismatches = 0;
            int blk_mismatches = 0;
            for (int m = 0; m < test_m; ++m) {
                const float* rs = ref_scores.data() + size_t(m) * size_t(test_tcomp);
                float min_ref_k = INFINITY;
                for (int k = 0; k < kIndexTopk; ++k) {
                    const int id = ref_topk[size_t(m) * size_t(kIndexTopk) + size_t(k)];
                    if (id >= 0 && id < test_tcomp) min_ref_k = std::min(min_ref_k, rs[id]);
                }
                for (int k = 0; k < kIndexTopk; ++k) {
                    const int aid = aabb_topk[size_t(m) * size_t(kIndexTopk) + size_t(k)];
                    if (aid < 0 || aid >= test_tcomp) { ++key_mismatches; continue; }
                    if (rs[aid] + 1.0e-3f < min_ref_k) ++key_mismatches;
                }
                if (aabb_ccnt[size_t(m)] != ref_ccnt[size_t(m)]) ++blk_mismatches;
            }
    // Also check direct-TP3 12-bit histogram Top-K exactness vs brute force alongside IkSubAabb128!
            const uint64_t sd1 = ++impl_->host_ar_seq;
            HostRingAllReduceSlot* sld1 = &impl_->h_ar_ring[(sd1 - 1ULL) & (kHostArRingSlots - 1ULL)];
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = impl_->ctx[tp];
                const int pb = p_cuts[tp], lp = p_cuts[tp + 1] - pb;
                launch_ik_allgather_qw_tp3(c.d_idx_q_bf16, c.d_idx_weights_bf16, c.d_ik_q_all_bf16, c.d_ik_w_all_bf16,
                                           sld1, tp, sd1, test_m, c.stream, c.d_ik_q_all_f16, c.d_ik_q_gsc_f32);
                launch_ik_direct_tp3_score_and_topk(
                    c.d_ik_q_all_f16, c.d_ik_q_gsc_f32,
                    c.d_index_k_fp4[kv_slot], c.d_index_k_ue8m0[kv_slot], c.d_ik_w_all_bf16,
                    c.d_part_f32, reinterpret_cast<uint32_t*>(c.d_fp8_act),
                    c.d_ik_local_topk_score, c.d_ik_local_topk_idx,
                    c.d_ik_local_blk_score, c.d_ik_local_blk_id, c.d_ik_local_blk_cnt,
                    test_m, test_tcomp, pb, lp, test_pos, 1, 1, kIndexTopk, {}, 0ULL, 0, c.stream);
            }
            const uint64_t sd2 = ++impl_->host_ar_seq;
            HostRingAllReduceSlot* sld2 = &impl_->h_ar_ring[(sd2 - 1ULL) & (kHostArRingSlots - 1ULL)];
            for (int tp = 0; tp < 3; ++tp) {
                DSV41_HIP_CHECK(hipSetDevice(tp));
                auto& c = impl_->ctx[tp];
                launch_ik_tp3_merge_topk(c.d_ik_local_topk_score, c.d_ik_local_topk_idx,
                                         c.d_ik_local_blk_score, c.d_ik_local_blk_id, c.d_ik_local_blk_cnt,
                                         reinterpret_cast<float*>(c.d_fp8_act),
                                         c.d_comp_topk_idxs, c.d_cand_block_mask, c.cand_block_stride,
                                         c.d_cand_block_ids, c.d_cand_block_cnt,
                                         sld2, tp, sd2, test_m, test_tcomp, 1, kIndexTopk, c.stream);
            }
            DSV41_HIP_CHECK(hipSetDevice(0));
            DSV41_HIP_CHECK(hipStreamSynchronize(impl_->ctx[0].stream));
            std::vector<int32_t> dir_topk(size_t(test_m) * size_t(kIndexTopk));
            std::vector<int32_t> dir_ccnt(static_cast<size_t>(test_m), 0);
            DSV41_HIP_CHECK(hipMemcpy(dir_topk.data(), impl_->ctx[0].d_comp_topk_idxs, dir_topk.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            DSV41_HIP_CHECK(hipMemcpy(dir_ccnt.data(), impl_->ctx[0].d_cand_block_cnt, dir_ccnt.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
            int dir_key_mis = 0, dir_blk_mis = 0;
            for (int m = 0; m < test_m; ++m) {
                const float* rs = ref_scores.data() + size_t(m) * size_t(test_tcomp);
                float min_ref_k = INFINITY;
                for (int k = 0; k < kIndexTopk; ++k) {
                    const int id = ref_topk[size_t(m) * size_t(kIndexTopk) + size_t(k)];
                    if (id >= 0 && id < test_tcomp) min_ref_k = std::min(min_ref_k, rs[id]);
                }
                for (int k = 0; k < kIndexTopk; ++k) {
                    const int aid = dir_topk[size_t(m) * size_t(kIndexTopk) + size_t(k)];
                    if (aid < 0 || aid >= test_tcomp) { ++dir_key_mis; continue; }
                    if (rs[aid] + 1.0e-3f < min_ref_k) ++dir_key_mis;
                }
                if (dir_ccnt[size_t(m)] != ref_ccnt[size_t(m)]) ++dir_blk_mis;
            }
            std::printf("[WAVE11_AABB_AUDIT] T_comp=%d aabb(key_mis=%d blk_mis=%d) direct_tp3(key_mis=%d blk_mis=%d)\n",
                        test_tcomp, key_mismatches, blk_mismatches, dir_key_mis, dir_blk_mis);
            return (key_mismatches == 0 && blk_mismatches == 0 && dir_key_mis == 0 && dir_blk_mis == 0);
        };
        rec.aabb_exact_128k_ok = check_aabb_exact_at_tcomp(131072, 131066);
        rec.aabb_exact_1m_ok   = check_aabb_exact_at_tcomp(kTcomp1M, kPos8);
    }

    // -------------------------------------------------------------------------
    // 4. Cold NVMe .kvblk Persistence (114,496 B/block, 0 B Disk SWA) Across
    //    Boundary + 1M Tail Blocks (8,188..8,191), CRC32C Check, Clear GPU/RAM,
    //    Cold Hydrate, & Bounded Encoder/Decoder SWA Replay (cos == 1.00000000)
    // -------------------------------------------------------------------------
    {
        ::mkdir(nvme_tmp_dir.c_str(), 0755);
        Dsv41NvmeKvStore store;
        store.configure(nvme_tmp_dir, 2ULL * 1024ULL * 1024ULL * 1024ULL);

        std::vector<uint32_t> crc_before(saved_entries.size(), 0u);
        for (size_t i = 0; i < saved_entries.size(); ++i) {
            crc_before[i] = hw_crc32c(saved_entries[i]->data.data(), saved_entries[i]->data.size());
            if (!store.write_block_atomic(*saved_entries[i], impl_->root_radix_key())) {
                throw std::runtime_error("Failed to write 1M .kvblk block to " + nvme_tmp_dir);
            }
        }
        rec.nvme_blocks_flushed = static_cast<int>(saved_entries.size());
        rec.nvme_swa_disk_bytes = store.count_swa_files_on_disk();

        // Inspect on-disk .kvblk files & test 1-byte corruption rejection via CRC32C + FNV1a64
        size_t verified_file_bytes = 0;
        std::string sample_kvblk_path;
        if (DIR* d = ::opendir(nvme_tmp_dir.c_str())) {
            while (struct dirent* ent = ::readdir(d)) {
                const std::string nm = ent->d_name;
                if (nm.size() > 6u && nm.compare(nm.size() - 6u, 6u, ".kvblk") == 0) {
                    const std::string fp = nvme_tmp_dir + "/" + nm;
                    struct stat st{};
                    if (::stat(fp.c_str(), &st) == 0) {
                        verified_file_bytes = static_cast<size_t>(st.st_size);
                        if (sample_kvblk_path.empty()) sample_kvblk_path = fp;
                    }
                }
            }
            (void)::closedir(d);
        }
        rec.nvme_block_bytes = verified_file_bytes;

        bool corrupt_rejected = false;
        if (!sample_kvblk_path.empty()) {
            const int fd = ::open(sample_kvblk_path.c_str(), O_RDWR);
            if (fd >= 0) {
                uint8_t orig_b = 0u;
                if (::pread(fd, &orig_b, 1u, 1024) == 1) {
                    const uint8_t bad_b = orig_b ^ 0x40u;
                    if (::pwrite(fd, &bad_b, 1u, 1024) != 1) {}
                    bool any_failed = false;
                    for (size_t i = 0; i < saved_entries.size(); ++i) {
                        RadixBlockEntry tmp{};
                        if (!store.read_block_pread(saved_entries[i]->key, impl_->root_radix_key(),
                                                    saved_entries[i]->tokens.data(), saved_entries[i]->extra_salt, tmp)) {
                            any_failed = true;
                        }
                    }
                    corrupt_rejected = any_failed;
                    if (::pwrite(fd, &orig_b, 1u, 1024) != 1) {}
                }
                (void)::close(fd);
            }
            // Re-materialize any block auto-unlinked by fail-closed CRC32C rejection before cold hydration test
            for (size_t i = 0; i < saved_entries.size(); ++i) {
                if (!store.has_block_on_disk(saved_entries[i]->key)) {
                    (void)store.write_block_atomic(*saved_entries[i], impl_->root_radix_key());
                }
            }
        }

        // Compute pre-clear continuous SWA + Global KV reference on 1M tail blocks 8,188..8,191:
        //   L1 = 1,048,320 (end of block 8,189), L_eff = 1,048,192 (start of block 8,189),
        //   ced_split = 1,048,436, P = 1,048,576 (end of block 8,191, pos = 1,048,575)!
        constexpr int kL1      = 1048320; // 8,190 * 128
        constexpr int kLeff    = 1048192; // 8,189 * 128 (128-tok Encoder SWA Bounded Replay window!)
        constexpr int kCed1M   = 1048436; // 1,048,576 - 140 (KEEP_TOKENS = 140!)
        constexpr int kDecQPos = 1048564; // Final 12 query tokens [1,048,564 .. 1,048,575]!
        constexpr int l_enc    = 18;      // Representative r=2 CED Encoder layer (kv_slot = 2)
        constexpr int l_dec    = 36;      // Representative r=1 40L Decoder layer (kv_slot = 3)

        DSV41_HIP_CHECK(hipSetDevice(0));
        auto& c0 = impl_->ctx[0];
        const int h_enc = c0.blocks[l_enc].h_cnt;
        const int h_dec = c0.blocks[l_dec].h_cnt;

        std::mt19937 rng_swa(20261115u);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        auto make_bf16_vec = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) {
                const float f = nd(rng_swa);
                uint32_t u = 0;
                std::memcpy(&u, &f, 4u);
                v[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            }
            return v;
        };
        // 512 SWA KV rows covering [1,048,064 .. 1,048,575] (blocks 8,188..8,191!)
        constexpr int kTailBase = 1048064; // 8,188 * 128
        const std::vector<uint16_t> h_tail_kv = make_bf16_vec(512u * kHeadDim);
        const std::vector<uint16_t> h_q_enc   = make_bf16_vec(8u  * size_t(h_enc) * kHeadDim);
        const std::vector<uint16_t> h_q_dec   = make_bf16_vec(12u * size_t(h_dec) * kHeadDim);

        // Top-512 indices spanning BOTH Hot HBM2 (blocks 0, 1, 4095) AND Warm DDR4 (blocks 4096, 7031, 8184..8191)!
        auto build_cross_tier_idxs = [&](int rows, int max_slot_excl, bool r2) {
            std::vector<int32_t> idxs(size_t(rows) * kIndexTopk, -1);
            std::vector<int32_t> pool;
            pool.reserve(kIndexTopk);
            for (int b : target_blks) {
                const int n_per_blk = r2 ? 64 : 128;
                const int sb = b * n_per_blk;
                for (int j = 0; j < n_per_blk && sb + j < max_slot_excl && pool.size() < size_t(kIndexTopk); j += 2) {
                    pool.push_back(sb + j);
                }
            }
            for (int b = 8188; b <= 8191 && pool.size() < size_t(kIndexTopk); ++b) {
                const int n_per_blk = r2 ? 64 : 128;
                const int sb = b * n_per_blk;
                for (int j = 1; j < n_per_blk && sb + j < max_slot_excl && pool.size() < size_t(kIndexTopk); j += 2) {
                    pool.push_back(sb + j);
                }
            }
            for (int m = 0; m < rows; ++m) {
                for (size_t k = 0; k < pool.size() && k < size_t(kIndexTopk); ++k) {
                    idxs[size_t(m) * kIndexTopk + k] = pool[k];
                }
            }
            return idxs;
        };
        const std::vector<int32_t> idxs_enc = build_cross_tier_idxs(8,  kL1 / 2,  true);
        const std::vector<int32_t> idxs_dec = build_cross_tier_idxs(12, kDecQPos, false);

        // Reference pass (continuous SWA across [1,048,064 .. 1,048,575], swa_floor = 0)
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_latent_bf16, h_tail_kv.data(),
                                       h_tail_kv.size() * sizeof(uint16_t), hipMemcpyHostToDevice, c0.stream));
        impl_->write_ring_window_gpu(0, l_enc, c0.d_latent_bf16, kTailBase, kL1 - kTailBase); // [1,048,064 .. 1,048,320)
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_q_bf16, h_q_enc.data(),
                                       h_q_enc.size() * sizeof(uint16_t), hipMemcpyHostToDevice, c0.stream));
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_kv_cur_bf16, h_tail_kv.data() + size_t(kL1 - kTailBase) * kHeadDim,
                                       8u * kHeadDim * sizeof(uint16_t), hipMemcpyHostToDevice, c0.stream));
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_comp_topk_idxs, idxs_enc.data(),
                                       idxs_enc.size() * sizeof(int32_t), hipMemcpyHostToDevice, c0.stream));
        launch_sparse_attn(
            c0.d_q_bf16, c0.blocks[l_enc].d_attn_sink, c0.d_win_kv[l_enc], c0.d_kv_cur_bf16,
            kL1, /*swa_floor=*/0, false,
            c0.d_comp_kv_fp4[2], c0.d_comp_kv_e4m3[2], c0.d_comp_topk_idxs, kIndexTopk,
            c0.d_part_f32, c0.d_o_bf16, 8, h_enc, c0.stream,
            {}, 0ULL, c0.d_ext_comp_kv_fp4[2], c0.d_ext_comp_kv_e4m3[2], c0.hot_comp_cap[2], false);
        std::vector<uint16_t> enc_ref(h_q_enc.size());
        DSV41_HIP_CHECK(hipStreamSynchronize(c0.stream));
        DSV41_HIP_CHECK(hipMemcpy(enc_ref.data(), c0.d_o_bf16, enc_ref.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

        impl_->write_ring_window_gpu(0, l_dec, c0.d_latent_bf16, kTailBase, kDecQPos - kTailBase); // [1,048,064 .. 1,048,564)
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_q_bf16, h_q_dec.data(),
                                       h_q_dec.size() * sizeof(uint16_t), hipMemcpyHostToDevice, c0.stream));
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_kv_cur_bf16, h_tail_kv.data() + size_t(kDecQPos - kTailBase) * kHeadDim,
                                       12u * kHeadDim * sizeof(uint16_t), hipMemcpyHostToDevice, c0.stream));
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_comp_topk_idxs, idxs_dec.data(),
                                       idxs_dec.size() * sizeof(int32_t), hipMemcpyHostToDevice, c0.stream));
        launch_sparse_attn(
            c0.d_q_bf16, c0.blocks[l_dec].d_attn_sink, c0.d_win_kv[l_dec], c0.d_kv_cur_bf16,
            kDecQPos, /*swa_floor=*/0, false,
            c0.d_comp_kv_fp4[3], c0.d_comp_kv_e4m3[3], c0.d_comp_topk_idxs, kIndexTopk,
            c0.d_part_f32, c0.d_o_bf16, 12, h_dec, c0.stream,
            {}, 0ULL, c0.d_ext_comp_kv_fp4[3], c0.d_ext_comp_kv_e4m3[3], c0.hot_comp_cap[3], false);
        std::vector<uint16_t> dec_ref(h_q_dec.size());
        DSV41_HIP_CHECK(hipStreamSynchronize(c0.stream));
        DSV41_HIP_CHECK(hipMemcpy(dec_ref.data(), c0.d_o_bf16, dec_ref.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

        // Clear GPU KV + poison SWA ring (0x5A) + poison target Global KV blocks (0xAA) + clear RAM EncoderStateBlock & Radix rings!
        impl_->clear_gpu_kv_state();
        impl_->encoder_state_map.clear();
        impl_->encoder_state_fifo.clear();
        impl_->radix_map.clear();
        impl_->radix_fifo.clear();
        std::fill(impl_->gpu_slot_radix_keys.begin(), impl_->gpu_slot_radix_keys.end(), RadixKey128{});
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            auto& c = impl_->ctx[tp];
            DSV41_HIP_CHECK(hipMemsetAsync(c.d_win_kv_slab, 0x5A, kWinKvSlabElems * sizeof(uint16_t), c.stream));
            for (int b : target_blks) {
                for (int s = 0; s < 4; ++s) {
                    const size_t n_sl = (s < 3) ? 64u : 128u;
                    const size_t sb   = size_t(b) * n_sl;
                    const size_t hcap = size_t(c.hot_comp_cap[s]);
                    if (sb < hcap) {
                        DSV41_HIP_CHECK(hipMemsetAsync(c.d_comp_kv_fp4[s] + sb * 256u, 0xAA, n_sl * 256u, c.stream));
                        DSV41_HIP_CHECK(hipMemsetAsync(c.d_comp_kv_e4m3[s] + sb * 32u, 0xAA, n_sl * 32u, c.stream));
                    } else {
                        std::memset(c.h_ext_comp_kv_fp4[s] + (sb - hcap) * 256u, 0xAA, n_sl * 256u);
                        std::memset(c.h_ext_comp_kv_e4m3[s] + (sb - hcap) * 32u, 0xAA, n_sl * 32u);
                    }
                    DSV41_HIP_CHECK(hipMemsetAsync(c.d_index_k_fp4[s] + sb * 64u, 0xAA, n_sl * 64u, c.stream));
                    DSV41_HIP_CHECK(hipMemsetAsync(c.d_index_k_ue8m0[s] + sb * 4u, 0xAA, n_sl * 4u, c.stream));
                }
            }
            DSV41_HIP_CHECK(hipStreamSynchronize(c.stream));
        }

        // Cold hydrate from NVMe store across all 13 boundary + 1M tail blocks (including 8,188..8,191)!
        Dsv41NvmeKvStore cold_store;
        cold_store.configure(nvme_tmp_dir, 2ULL * 1024ULL * 1024ULL * 1024ULL);
        const auto t_hyd0 = std::chrono::steady_clock::now();
        std::vector<std::shared_ptr<RadixBlockEntry>> hyd_entries(saved_entries.size());
        bool crc_all_ok = corrupt_rejected;
        for (size_t i = 0; i < saved_entries.size(); ++i) {
            auto ld = std::make_shared<RadixBlockEntry>();
            if (!cold_store.read_block_pread(saved_entries[i]->key, impl_->root_radix_key(),
                                             saved_entries[i]->tokens.data(), saved_entries[i]->extra_salt, *ld)) {
                crc_all_ok = false;
            }
            if (hw_crc32c(ld->data.data(), ld->data.size()) != crc_before[i]) {
                crc_all_ok = false;
            }
            hyd_entries[i] = std::move(ld);
        }
        // Stage D Layer D-1 cross-ontology mismatch rejection proof: a different OP-1..OP-5 digest MUST fail closed!
        {
            Dsv41NvmeKvStore mismatch_store;
            mismatch_store.configure(nvme_tmp_dir, 2ULL * 1024ULL * 1024ULL * 1024ULL);
            mismatch_store.set_ontology_digest(0xA5A55A5AF00DF00DULL, 0x123456789ABCDEF0ULL);
            RadixBlockEntry rej{};
            if (mismatch_store.read_block_pread(saved_entries[0]->key, impl_->root_radix_key(),
                                                saved_entries[0]->tokens.data(), saved_entries[0]->extra_salt, rej)) {
                crc_all_ok = false;
            }
        }
        int ping = 0;
        for (size_t i = 0; i < 5u; ++i) {
            impl_->stage_and_enqueue_radix_chunk_gpu(&hyd_entries[i], target_blks[i], 1, ping);
        }
        impl_->stage_and_enqueue_radix_chunk_gpu(&hyd_entries[5], 8184, 8, ping);
        for (int tp = 0; tp < 3; ++tp) {
            DSV41_HIP_CHECK(hipSetDevice(tp));
            DSV41_HIP_CHECK(hipStreamSynchronize(impl_->ctx[tp].stream));
        }
        rec.nvme_cold_hydrate_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hyd0).count();
        rec.nvme_crc32c_ok = crc_all_ok && (rec.nvme_block_bytes == kNvmeKvBlockFileBytes) && (rec.nvme_swa_disk_bytes == 0u);

        // 128-token Bounded Encoder SWA Replay on [L_eff=1,048,192 .. L1=1,048,320) with swa_floor = L_eff!
        DSV41_HIP_CHECK(hipSetDevice(0));
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_latent_bf16, h_tail_kv.data(),
                                       h_tail_kv.size() * sizeof(uint16_t), hipMemcpyHostToDevice, c0.stream));
        impl_->write_ring_window_gpu(0, l_enc, c0.d_latent_bf16 + size_t(kLeff - kTailBase) * kHeadDim, kLeff, kL1 - kLeff);
        rec.nvme_swa_replay_tokens = kL1 - kLeff; // 128!

        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_q_bf16, h_q_enc.data(),
                                       h_q_enc.size() * sizeof(uint16_t), hipMemcpyHostToDevice, c0.stream));
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_kv_cur_bf16, h_tail_kv.data() + size_t(kL1 - kTailBase) * kHeadDim,
                                       8u * kHeadDim * sizeof(uint16_t), hipMemcpyHostToDevice, c0.stream));
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_comp_topk_idxs, idxs_enc.data(),
                                       idxs_enc.size() * sizeof(int32_t), hipMemcpyHostToDevice, c0.stream));
        launch_sparse_attn(
            c0.d_q_bf16, c0.blocks[l_enc].d_attn_sink, c0.d_win_kv[l_enc], c0.d_kv_cur_bf16,
            kL1, /*swa_floor=*/kLeff, false,
            c0.d_comp_kv_fp4[2], c0.d_comp_kv_e4m3[2], c0.d_comp_topk_idxs, kIndexTopk,
            c0.d_part_f32, c0.d_o_bf16, 8, h_enc, c0.stream,
            {}, 0ULL, c0.d_ext_comp_kv_fp4[2], c0.d_ext_comp_kv_e4m3[2], c0.hot_comp_cap[2], false);
        std::vector<uint16_t> enc_cold(h_q_enc.size());
        DSV41_HIP_CHECK(hipStreamSynchronize(c0.stream));
        DSV41_HIP_CHECK(hipMemcpy(enc_cold.data(), c0.d_o_bf16, enc_cold.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        rec.nvme_enc_cos = cosine_and_max_abs_bf16(enc_ref.data(), enc_cold.data(), enc_ref.size(), rec.nvme_enc_max_abs);

        // 140-token KEEP_TOKENS Bounded Decoder SWA Replay on [1,048,436 .. 1,048,576) with swa_floor = 1,048,436!
        impl_->write_ring_window_gpu(0, l_dec, c0.d_latent_bf16 + size_t(kCed1M - kTailBase) * kHeadDim, kCed1M, kDecQPos - kCed1M);
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_q_bf16, h_q_dec.data(),
                                       h_q_dec.size() * sizeof(uint16_t), hipMemcpyHostToDevice, c0.stream));
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_kv_cur_bf16, h_tail_kv.data() + size_t(kDecQPos - kTailBase) * kHeadDim,
                                       12u * kHeadDim * sizeof(uint16_t), hipMemcpyHostToDevice, c0.stream));
        DSV41_HIP_CHECK(hipMemcpyAsync(c0.d_comp_topk_idxs, idxs_dec.data(),
                                       idxs_dec.size() * sizeof(int32_t), hipMemcpyHostToDevice, c0.stream));
        launch_sparse_attn(
            c0.d_q_bf16, c0.blocks[l_dec].d_attn_sink, c0.d_win_kv[l_dec], c0.d_kv_cur_bf16,
            kDecQPos, /*swa_floor=*/kCed1M, false,
            c0.d_comp_kv_fp4[3], c0.d_comp_kv_e4m3[3], c0.d_comp_topk_idxs, kIndexTopk,
            c0.d_part_f32, c0.d_o_bf16, 12, h_dec, c0.stream,
            {}, 0ULL, c0.d_ext_comp_kv_fp4[3], c0.d_ext_comp_kv_e4m3[3], c0.hot_comp_cap[3], false);
        std::vector<uint16_t> dec_cold(h_q_dec.size());
        DSV41_HIP_CHECK(hipStreamSynchronize(c0.stream));
        DSV41_HIP_CHECK(hipMemcpy(dec_cold.data(), c0.d_o_bf16, dec_cold.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        rec.nvme_dec_cos = cosine_and_max_abs_bf16(dec_ref.data(), dec_cold.data(), dec_ref.size(), rec.nvme_dec_max_abs);

        impl_->clear_gpu_kv_state();
    }

    // -------------------------------------------------------------------------
    // 5. Cut C-1/C-6: Native DeepSeek-ViT 266-Tensor Numeric BF16 Forward Parity
    //    (32L ViT + 3x3 Pixel-Unshuffle + 2L GELU Aligner GPU vs FP32 CPU Ref)
    // -------------------------------------------------------------------------
    if (impl_->vit_engine.ready()) {
        Dsv41ImageSource syn{};
        syn.width = 126;
        syn.height = 126;
        syn.rgb8.resize(size_t(syn.width) * size_t(syn.height) * 3u);
        for (int y = 0; y < syn.height; ++y) {
            for (int x = 0; x < syn.width; ++x) {
                const size_t o = (size_t(y) * size_t(syn.width) + size_t(x)) * 3u;
                syn.rgb8[o + 0] = static_cast<uint8_t>((x * 7 + y * 3 + 17) & 0xFF);
                syn.rgb8[o + 1] = static_cast<uint8_t>((x * 5 + y * 11 + 53) & 0xFF);
                syn.rgb8[o + 2] = static_cast<uint8_t>((x * 13 + y * 2 + 97) & 0xFF);
            }
        }
        Dsv41PreparedImage img1 = prepare_deepseek_vl_image(syn);
        Dsv41PreparedImage img2 = img1;
        rec.vit_encode_ms = impl_->vit_engine.encode_prepared_image(img1, 32);
        (void)impl_->vit_engine.encode_prepared_image(img2, 32);
        double rep_max = 0.0;
        rec.vit_repeat_cos = cosine_and_max_abs_bf16(
            img1.merged_bf16.data(), img2.merged_bf16.data(), img1.merged_bf16.size(), rep_max);
        std::vector<float> ref_f32;
        impl_->vit_engine.encode_prepared_image_cpu_fp32_ref(img1, ref_f32, 32);
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        const size_t n_el = std::min(img1.merged_bf16.size(), ref_f32.size());
        for (size_t i = 0; i < n_el; ++i) {
            const double a = double(bf16_to_f32_host(img1.merged_bf16[i]));
            const double b = double(ref_f32[i]);
            dot += a * b;
            na  += a * a;
            nb  += b * b;
            max_abs = std::max(max_abs, std::fabs(a - b));
        }
        rec.vit_parity_cos     = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
        rec.vit_parity_max_abs = max_abs;
        rec.vit_tensor_count   = 266;
        std::printf("[WAVE11_VIT_PARITY] 266-tensor 32L ViT+Aligner: gpu_vs_fp32_cos=%.8f max_abs=%.3e | repeat_cos=%.8f (max=%.3e) | %.2f ms\n",
                    rec.vit_parity_cos, rec.vit_parity_max_abs, rec.vit_repeat_cos, rep_max, rec.vit_encode_ms);
        std::fflush(stdout);
    }

    return rec;
}

double Dsv41Runtime::run_profile_prefill_2048(Dsv41StageBreakdown* out_bd, bool sync_profile) {
    std::lock_guard<std::mutex> lk(gen_mtx_);
    if (!ready_) return 0.0;
    const char* root_env = std::getenv("DSV41_ROOT");
    const std::string root = (root_env && *root_env) ? std::string(root_env) : std::string(".");
    std::string text;
    text.reserve(65536u);
    const char* files[2] = {"/mi50/dsv41_runtime.cpp", "/mi50/dsv41_mi50_kernels.hip"};
    const std::streamoff offs[2] = {2048, 4096};
    for (int fi = 0; fi < 2; ++fi) {
        std::ifstream ifs(root + files[fi], std::ios::binary);
        if (!ifs.is_open()) continue;
        ifs.seekg(offs[fi], std::ios::beg);
        std::string buf(24576u, '\0');
        ifs.read(buf.data(), std::streamsize(buf.size()));
        buf.resize(size_t(std::max<std::streamsize>(0, ifs.gcount())));
        text.append(buf);
        text.push_back('\n');
    }
    if (text.size() < 12000u) {
        for (int i = 0; i < 240; ++i) {
            text += "template<int N> struct KernelTile_" + std::to_string(i) +
                    " { float acc[8]; uint32_t mask; void apply(const float* x, float* y) { "
                    "for (int k = 0; k < 8; ++k) y[k] = x[k] * 0.125f + acc[k]; } }; // layer " +
                    std::to_string(i % 40) + "\n";
        }
    }
    std::vector<int32_t> toks = tokenizer_.encode(text, false);
    while (toks.size() < 2048u) toks.insert(toks.end(), toks.begin(), toks.end());
    toks.resize(2048u);

    const bool prev_sync = impl_->sync_timers;
    impl_->sync_timers = sync_profile;
    impl_->clear_gpu_kv_state();
    impl_->reset_stage_timers();
    reset_stage_breakdown();

    const auto t0 = std::chrono::steady_clock::now();
    impl_->forward_backbone_chunk(toks.data(), 0, 2048, /*encoder_only=*/true, 0, true, false, 0, false);
    for (int tp = 0; tp < 3; ++tp) {
        DSV41_HIP_CHECK(hipSetDevice(tp));
        DSV41_HIP_CHECK(hipStreamSynchronize(impl_->ctx[tp].stream));
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (out_bd != nullptr) *out_bd = query_stage_breakdown();
    impl_->sync_timers = prev_sync;
    impl_->clear_gpu_kv_state();
    return (ms > 0.0) ? (2048.0 * 1000.0 / ms) : 0.0;
}

std::vector<int32_t> Dsv41Runtime::generate(
    const std::vector<int32_t>& raw_prompt_ids,
    const Dsv41GenParams& params,
    TokenStreamCallback on_token,
    Dsv41GenStats& out_stats,
    ProgressCallback on_progress,
    const std::vector<Dsv41ImageSource>* images)
{
    std::lock_guard<std::mutex> lk(gen_mtx_);
    // Stage I-M1: serialize legacy single-sequence generate() against the continuous-batch
    // scheduler worker (which may be mutating the same GPU KV/SWA state between ticks).
    std::lock_guard<std::mutex> batch_exec_lk(impl_->batch_exec_mtx);
    out_stats = Dsv41GenStats{};
    if (!ready_ || raw_prompt_ids.empty()) return {};
    impl_->reset_stage_timers();
    impl_->eg_next_chunk_prefetched = false;

    const bool has_images = (images != nullptr && !images->empty());
    std::vector<int32_t> expanded_prompt_ids;
    std::vector<uint8_t> prompt_image_mask;
    std::vector<Dsv41PreparedImage> prepared_images;
    if (has_images) {
        if (!impl_->vit_engine.ready()) {
            throw std::runtime_error("Multimodal image input supplied, but Dsv41VitEngine is not initialized (--vit-weights)");
        }
        expand_deepseek_vl_prompt(raw_prompt_ids, *images, expanded_prompt_ids, prompt_image_mask, prepared_images);
    } else {
        for (int32_t t : raw_prompt_ids) {
            if (t == kDsv41ImageTokenId) {
                throw std::runtime_error("Prompt contains <｜deepseek_image｜> token without attached images");
            }
        }
    }
    const std::vector<int32_t>& prompt_ids = has_images ? expanded_prompt_ids : raw_prompt_ids;

    const int P = static_cast<int>(prompt_ids.size());
    if (P >= impl_->max_seq_len) {
        throw std::runtime_error("Prompt length " + std::to_string(P) + " exceeds max_seq_len " + std::to_string(impl_->max_seq_len));
    }

    const int num_prompt_blks = (P + kRadixBlockTokens - 1) / kRadixBlockTokens;
    std::vector<uint64_t> prompt_block_salts(static_cast<size_t>(std::max(1, num_prompt_blks)), 0ULL);
    if (has_images) {
        for (size_t ii = 0; ii < prepared_images.size(); ++ii) {
            const auto& img = prepared_images[ii];
            if (img.span_len <= 0) continue;
            const int b0 = img.span_start / kRadixBlockTokens;
            const int b1 = (img.span_start + img.span_len - 1) / kRadixBlockTokens;
            for (int b = b0; b <= b1 && static_cast<size_t>(b) < prompt_block_salts.size(); ++b) {
                const int ov0 = std::max(b * kRadixBlockTokens, img.span_start) - img.span_start;
                const uint64_t mix = img.cache_salt ^
                                     (uint64_t(ii + 1u) * 0x9E3779B97F4A7C15ULL) ^
                                     (uint64_t(uint32_t(ov0)) * 0xBF58476D1CE4E5B9ULL);
                prompt_block_salts[static_cast<size_t>(b)] ^= mix;
                if (prompt_block_salts[static_cast<size_t>(b)] == 0ULL) {
                    prompt_block_salts[static_cast<size_t>(b)] = 1ULL;
                }
            }
        }
    }
    const uint64_t* prompt_salts_ptr = has_images ? prompt_block_salts.data() : nullptr;

    auto ensure_images_encoded_from = [&](int min_pos) {
        if (!has_images) return;
        for (auto& img : prepared_images) {
            if ((img.span_start + img.span_len) > min_pos && img.merged_bf16.empty()) {
                out_stats.vit_encode_ms += impl_->vit_engine.encode_prepared_image(img);
                out_stats.images_encoded += 1;
            }
        }
    };
    auto sync_cached_salts_to = [&](int cur_len) {
        const size_t n_blks = static_cast<size_t>((std::max(0, cur_len) + kRadixBlockTokens - 1) / kRadixBlockTokens);
        impl_->cached_block_salts.resize(n_blks, 0ULL);
        for (size_t b = 0; b < n_blks; ++b) {
            impl_->cached_block_salts[b] = (b < prompt_block_salts.size()) ? prompt_block_salts[b] : 0ULL;
        }
    };

    // All 5x MI50s are locked at sclk=8 (1,725 MHz) in sysfs; no persistent keep_warm_stream CTA needed.

    out_stats.prompt_tokens = P;
    if (impl_->rarebal_collector && !has_images) {
        impl_->run_rarebal_capture_on_prompt(prompt_ids, on_progress);
    }
    const int ced_split = (!impl_->ced_prefill_exact && P > kDeepInferKeepTokens)
                              ? (((P - kDeepInferKeepTokens) / 2) * 2)
                              : 0;

    std::mt19937_64 rng;
    if (params.seed != 0) {
        rng.seed(params.seed);
    } else {
        std::random_device rd;
        rng.seed((uint64_t(rd()) << 32) ^ uint64_t(rd()) ^
                 uint64_t(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    }

    // 1. DeepInfer Multi-Tier Pure-Block Prefix Reuse Hierarchy:
    //    Tier 0: Exact in-VRAM LCP continuation (0.00 ms, even OR odd boundary!)
    //    Tier 1: In-RAM 20-Layer EncoderStateBlock (1.35 MiB/slot, 0 decoder SWA cached) + DDR4/NVMe CSA2 Block KV
    //    Tier 2: Pure-Block NVMe CSA2 KV (.kvblk @ 890 B/tok, 0 B SWA on disk) + KEEP_TOKENS=140 + 128-tok Encoder SWA Bounded Replay!
    auto mono_ns = []() -> int64_t {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    const auto t_prefill_start = std::chrono::steady_clock::now();
    const int64_t t_reuse_begin_ns = mono_ns();
    size_t lcp = 0;
    const size_t max_match = std::min(impl_->cached_tokens.size(), prompt_ids.size() > 1 ? prompt_ids.size() - 1 : 0);
    while (lcp < max_match &&
           impl_->cached_tokens[lcp] == prompt_ids[lcp] &&
           impl_->get_cached_blk_salt(static_cast<int>(lcp) / kRadixBlockTokens) ==
               prompt_block_salts[lcp / static_cast<size_t>(kRadixBlockTokens)])
    {
        ++lcp;
    }

    int pos = 0;
    if (!impl_->cached_tokens.empty() && lcp == impl_->cached_tokens.size()) {
        // Tier 0: Exact in-VRAM continuation (including odd/even multi-turn tool loop!)
        pos = static_cast<int>(lcp);
        sync_cached_salts_to(pos);
    } else {
        const auto t_nvme_all0 = std::chrono::steady_clock::now();
        const int L_cap = std::max(0, P - kDeepInferKeepTokens);
        const int max_rblks = L_cap / kRadixBlockTokens;
        int nvme_blk_hits = 0;
        double nvme_blk_read_ms = 0.0;
        auto radix_hits = impl_->lookup_radix_chain(
            prompt_ids.data(), max_rblks, prompt_salts_ptr, &nvme_blk_hits, &nvme_blk_read_ms, /*stream_nvme_to_gpus=*/true);
        const int hit_blks = static_cast<int>(radix_hits.size());
        const int L1 = hit_blks * kRadixBlockTokens;

        if (L1 > 0) {
            impl_->clear_gpu_kv_state();
            impl_->restore_radix_blocks_gpu(radix_hits);
            if (nvme_blk_hits > 0) {
                out_stats.nvme_hit_tokens = nvme_blk_hits * kRadixBlockTokens;
                out_stats.nvme_hydrate_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_nvme_all0).count();
            }

            const RadixKey128 last_key = radix_hits.back()->key;
            auto enc_it = impl_->encoder_state_map.find(last_key);
            if (enc_it != impl_->encoder_state_map.end() && enc_it->second && enc_it->second->pos == L1) {
                // Tier 1: In-RAM 20-Layer EncoderStateBlock hit at L1 (0 SWA replay tokens!)
                impl_->restore_encoder_state_block_gpu(*enc_it->second);
                impl_->engram_cpu.compute_hashes(
                    prompt_ids.data(), L1, 0,
                    has_images ? prompt_image_mask.data() : nullptr,
                    impl_->engram_hashes_buf);
                impl_->win_valid_from_20_39 = L1;
                impl_->cached_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + L1);
                sync_cached_salts_to(L1);
                impl_->exported_radix_blocks = hit_blks;
                impl_->exported_radix_key = last_key;
                pos = L1;
                out_stats.radix_hit_tokens = L1;
                out_stats.swa_replay_tokens = 0;
            } else {
                // Tier 2: Cold NVMe / RAM Block KV hit -> keep hydrated CSA2 Block KV [0..L1) untouched
                // (`skip_global_kv_write = true`) and run 128-token Encoder SWA Bounded Replay on [L_eff .. L1)!
                int L_eff = std::max(0, L1 - kWindowSize);
                if (has_images) {
                    bool adjusted = true;
                    while (adjusted) {
                        adjusted = false;
                        for (const auto& img : prepared_images) {
                            if (img.span_len > 0 && img.span_start < L_eff && L_eff < img.span_start + img.span_len) {
                                L_eff = (img.span_start / kRadixBlockTokens) * kRadixBlockTokens;
                                adjusted = true;
                            }
                        }
                    }
                }
                ensure_images_encoded_from(L_eff);
                if (L_eff > 0) {
                    impl_->engram_cpu.compute_hashes(
                        prompt_ids.data(), L_eff, 0,
                        has_images ? prompt_image_mask.data() : nullptr,
                        impl_->engram_hashes_buf);
                }

                const int rep_cap = std::min(kMaxChunkM, std::clamp(impl_->prefill_superchunk_m, 256, 2048));
                int rep_pos = L_eff;
                while (rep_pos < L1) {
                    const int rep_m = std::min(L1 - rep_pos, rep_cap);
                    impl_->forward_backbone_chunk(
                        prompt_ids.data() + rep_pos,
                        rep_pos,
                        rep_m,
                        true,           // encoder_only = true (20L CED only!)
                        0,
                        true,           // commit_window_immediately
                        false,          // capture_dspark_hidden = false
                        L_eff,          // chunk_swa_floor = L_eff (max(L_eff, i - 127) .. i)
                        true,           // skip_global_kv_write = true (hydrated CSA2 Block KV untouched!)
                        {}, 0ULL, 0ULL, nullptr, nullptr,
                        has_images ? (prompt_image_mask.data() + rep_pos) : nullptr,
                        has_images ? &prepared_images : nullptr
                    );
                    rep_pos += rep_m;
                }
                impl_->capture_encoder_state_at_exact_128_gpu(L1, last_key);
                impl_->win_valid_from_20_39 = L1;
                impl_->cached_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + L1);
                sync_cached_salts_to(L1);
                impl_->exported_radix_blocks = hit_blks;
                impl_->exported_radix_key = last_key;
                pos = L1;
                out_stats.radix_hit_tokens = L1;
                out_stats.swa_replay_tokens = L1 - L_eff;
            }
        } else {
            impl_->clear_gpu_kv_state();
        }
    }

    const auto t_reuse_end = std::chrono::steady_clock::now();
    const int64_t t_reuse_end_ns = mono_ns();
    out_stats.prefix_reuse_ms = std::chrono::duration<double, std::milli>(t_reuse_end - t_prefill_start).count();
    out_stats.cached_prefix_tokens = pos;
    out_stats.prefilled_tokens = P - pos;
    if (on_progress) {
        Dsv41ProgressUpdate upd{};
        upd.phase = Dsv41ProgressPhase::PrefixDone;
        upd.prompt_tokens = P;
        upd.cached_tokens = pos;
        upd.fresh_tokens_done = 0;
        upd.chunk_tokens = 0;
        upd.chunk_ms = out_stats.prefix_reuse_ms;
        upd.begin_ns = t_reuse_begin_ns;
        upd.end_ns = t_reuse_end_ns;
        if (!on_progress(upd)) {
            return {};
        }
    }

    // Encode any uncached visual spans overlapping [pos .. P) on tp=2 Dsv41VitEngine!
    ensure_images_encoded_from(pos);
    sync_cached_salts_to(P);

    // 2. Strict 20-Layer CED Early-Exit Prefill over [pos .. P - 1] with KEEP_TOKENS = 140
    //    + Double-Buffered CPU Engram Gather + Pinned hipMemcpyAsync Overlap across chunks (M = 512 / M = 1024 superchunks):
    //    - Phase A [pos .. ced_split): 20-layer Encoder-Only + Layer 20 Compressor/Indexer.k (kMaxChunkM = 512)!
    //    - Phase B [max(pos, ced_split) .. P): Final >= 140 tokens run full 40-layer Decoder (Decoder SWA Bounded Replay)!
    struct PrefillChunkDesc {
        int start_pos;
        int m;
        bool encoder_only;
    };
    const int enc_chunk_cap = std::min(kMaxChunkM, std::clamp(impl_->prefill_superchunk_m, 256, 2048));
    std::vector<PrefillChunkDesc> pf_chunks;
    pf_chunks.reserve(static_cast<size_t>((P - pos + enc_chunk_cap - 1) / enc_chunk_cap + 4));
    {
        int sim_pos = pos;
        const int ced_128_top = (ced_split / kRadixBlockTokens) * kRadixBlockTokens;
        // Wave 9.4: Snap CED split to the 128-token RadixBlock boundary when the tail fits in one decoder chunk
        // (<= kMaxDecChunkM = 512), and collapse short interactive tails (<= 384 fresh tokens) into a single
        // 40-layer decoder chunk instead of splitting into 20L encoder + 40L decoder = 60 layer passes!
        int eff_ced_split = ced_split;
        if (P - pos <= 384) {
            eff_ced_split = pos;
        } else if (ced_128_top >= pos && (P - ced_128_top) <= kMaxDecChunkM) {
            eff_ced_split = ced_128_top;
        }
        while (sim_pos < eff_ced_split) {
            const int target_top = (sim_pos < ced_128_top && ced_128_top <= eff_ced_split) ? ced_128_top : eff_ced_split;
            const int rem_enc = target_top - sim_pos;
            int chunk_m = std::min(rem_enc, enc_chunk_cap);
            // Align odd `sim_pos` back to an even r=2 boundary on the first encoder chunk!
            if ((sim_pos & 1) != 0) {
                if ((chunk_m & 1) == 0) --chunk_m;
            } else if ((chunk_m & 1) != 0) {
                --chunk_m;
            }
            pf_chunks.push_back(PrefillChunkDesc{sim_pos, chunk_m, true});
            sim_pos += chunk_m;
        }
        const int p_128_top = (P / kRadixBlockTokens) * kRadixBlockTokens;
        while (sim_pos < P) {
            const int target_top = ((P - sim_pos) > kMaxDecChunkM && sim_pos < p_128_top && p_128_top < P)
                ? p_128_top : P;
            const int rem_dec = target_top - sim_pos;
            int chunk_m = std::min(rem_dec, kMaxDecChunkM);
            if (sim_pos + chunk_m < P && ((sim_pos + chunk_m) & 1) != 0 && chunk_m > 1) {
                --chunk_m;
            }
            pf_chunks.push_back(PrefillChunkDesc{sim_pos, chunk_m, false});
            sim_pos += chunk_m;
        }
    }

    const int max_wave_k = [&]() {
        const char* e = std::getenv("DSV41_PREFILL_WAVE_K");
        return (e && *e) ? std::clamp(std::atoi(e), 1, 4) : 1;
    }();
    const int super_m_goal = enc_chunk_cap;
    size_t pf_idx = 0;
    while (pf_idx < pf_chunks.size()) {
        const int64_t tc0_ns = mono_ns();
        int super_done_m = 0;
        const bool group_enc = pf_chunks[pf_idx].encoder_only;

        // Split-SRAM Stage I: Coalesce K=2..4 consecutive aligned encoder chunks into ONE Layer-Major Wave!
        int wave_k = 0;
        int wave_tot_m = 0;
        if (group_enc && max_wave_k >= 2 && impl_->e8_rans4_moe_layers_all &&
            !has_images && !impl_->rarebal_collector && !impl_->collect_router_stats &&
            impl_->diag_m512_log == nullptr)
        {
            while (pf_idx + size_t(wave_k) < pf_chunks.size() && wave_k < max_wave_k) {
                const auto& cand = pf_chunks[pf_idx + size_t(wave_k)];
                if (!cand.encoder_only || cand.m <= 0 || cand.m > kMaxChunkM) break;
                if (wave_tot_m + cand.m > Impl::PrefillWaveBuffers::kMaxWaveM) break;
                if (wave_k > 0 && (cand.start_pos % 256) != 0) break;
                wave_tot_m += cand.m;
                ++wave_k;
            }
        }
        if (wave_k >= 2) {
            int wave_pos[4]{};
            int wave_m[4]{};
            for (int wk = 0; wk < wave_k; ++wk) {
                wave_pos[wk] = pf_chunks[pf_idx + size_t(wk)].start_pos;
                wave_m[wk]   = pf_chunks[pf_idx + size_t(wk)].m;
            }
            impl_->forward_backbone_encoder_wave_layer_major(prompt_ids.data(), wave_pos, wave_m, wave_k);
            const int end_p = wave_pos[wave_k - 1] + wave_m[wave_k - 1];
            impl_->cached_tokens.insert(impl_->cached_tokens.end(),
                                        prompt_ids.begin() + wave_pos[0],
                                        prompt_ids.begin() + end_p);
            pos = end_p;
            impl_->win_valid_from_20_39 = pos;
            super_done_m = wave_tot_m;
            pf_idx += size_t(wave_k);
        } else {
        while (pf_idx < pf_chunks.size() &&
               pf_chunks[pf_idx].encoder_only == group_enc &&
               (super_done_m == 0 || super_done_m + pf_chunks[pf_idx].m <= super_m_goal))
        {
            const PrefillChunkDesc& cur = pf_chunks[pf_idx];
            const PrefillChunkDesc* nxt = (pf_idx + 1 < pf_chunks.size()) ? &pf_chunks[pf_idx + 1] : nullptr;
            const int32_t* nxt_toks = nxt ? (prompt_ids.data() + nxt->start_pos) : nullptr;
            const int nxt_pos = nxt ? nxt->start_pos : -1;
            const int nxt_m   = nxt ? nxt->m : 0;
            const uint8_t* nxt_img_mask = (nxt && has_images) ? (prompt_image_mask.data() + nxt->start_pos) : nullptr;

            if (cur.encoder_only) {
                impl_->forward_backbone_chunk(
                    prompt_ids.data() + cur.start_pos,
                    cur.start_pos,
                    cur.m,
                    true,   // encoder_only = true!
                    0,
                    true,
                    false,
                    0,
                    false,
                    {}, 0ULL, 0ULL, nullptr, nullptr,
                    has_images ? (prompt_image_mask.data() + cur.start_pos) : nullptr,
                    has_images ? &prepared_images : nullptr,
                    nxt_toks, nxt_pos, nxt_m, nxt_img_mask
                );
                impl_->cached_tokens.insert(impl_->cached_tokens.end(),
                                            prompt_ids.begin() + cur.start_pos,
                                            prompt_ids.begin() + cur.start_pos + cur.m);
                pos = cur.start_pos + cur.m;
                impl_->win_valid_from_20_39 = pos;
            } else {
                const bool is_last_chunk = (cur.start_pos + cur.m == P);
                const bool need_mtp_seed = ((cur.start_pos + cur.m) > (P - kWindowSize));
                impl_->forward_backbone_chunk(
                    prompt_ids.data() + cur.start_pos,
                    cur.start_pos,
                    cur.m,
                    false,  // full 40-layer Decoder!
                    is_last_chunk ? 1 : 0,
                    true,
                    need_mtp_seed,
                    0,
                    false,
                    {}, 0ULL, 0ULL, nullptr, nullptr,
                    has_images ? (prompt_image_mask.data() + cur.start_pos) : nullptr,
                    has_images ? &prepared_images : nullptr,
                    nxt_toks, nxt_pos, nxt_m, nxt_img_mask
                );
                if (need_mtp_seed) {
                    const int seed_global_start = std::max(cur.start_pos, P - kWindowSize);
                    const int cap_off = std::max(0, cur.m - kMaxDecM);
                    const int row_off = (seed_global_start - cur.start_pos) - cap_off;
                    const int seed_cnt = (cur.start_pos + cur.m) - seed_global_start;
                    impl_->update_mtp_window_from_target_hidden(seed_global_start, seed_cnt, row_off);
                }
                impl_->cached_tokens.insert(impl_->cached_tokens.end(),
                                            prompt_ids.begin() + cur.start_pos,
                                            prompt_ids.begin() + cur.start_pos + cur.m);
                pos = cur.start_pos + cur.m;
            }
            super_done_m += cur.m;
            ++pf_idx;
        }
        if (super_done_m >= 512) {
            const double sc_ms = double(mono_ns() - tc0_ns) / 1e6;
            std::printf("[PREFILL-XRAY] CHUNK mode=%s M=%d | wall=%.1f ms (%.1f tok/s)\n",
                        group_enc ? "20L_enc" : "40L_dec", super_done_m, sc_ms,
                        (sc_ms > 0.0) ? (1000.0 * double(super_done_m) / sc_ms) : 0.0);
            std::fflush(stdout);
        }
        }
        if (pos / kRadixBlockTokens > impl_->exported_radix_blocks) {
            impl_->export_new_radix_blocks();
            if (group_enc && (pos % kRadixBlockTokens) == 0 && pos > 0) {
                impl_->capture_encoder_state_at_exact_128_gpu(pos, impl_->exported_radix_key);
            }
        }
        const int64_t tc1_ns = mono_ns();
        if (on_progress) {
            Dsv41ProgressUpdate upd{};
            upd.phase = Dsv41ProgressPhase::PrefillChunk;
            upd.prompt_tokens = P;
            upd.cached_tokens = out_stats.cached_prefix_tokens;
            upd.fresh_tokens_done = pos - out_stats.cached_prefix_tokens;
            upd.chunk_tokens = super_done_m;
            upd.chunk_ms = double(tc1_ns - tc0_ns) / 1e6;
            upd.begin_ns = tc0_ns;
            upd.end_ns = tc1_ns;
            if (!on_progress(upd)) {
                impl_->drain_engram_worker();
                sync_cached_salts_to(pos);
                impl_->export_new_radix_blocks();
                return {};
            }
        }
    }

    sync_cached_salts_to(P);
    // Export newly completed 128-token CSA2 blocks (0 B SWA written to NVMe)!
    impl_->export_new_radix_blocks();

    // Sample first generated token `cur_anchor` (for position P) from prefill logits!
    std::vector<int32_t> generated;
    generated.reserve(std::min(params.max_new_tokens, 4096));

    float* first_logits = impl_->host_full_logits.data();
    Impl::apply_rep_penalty_inplace(first_logits, impl_->cached_tokens, params.repetition_penalty);
    std::vector<float> target_probs;
    int32_t cur_anchor = Impl::build_probs_and_sample(first_logits, params.temperature, params.top_p, target_probs, rng);

    const auto t_prefill_end = std::chrono::steady_clock::now();
    out_stats.fresh_prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_reuse_end).count();
    out_stats.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

    if (params.max_new_tokens <= 0) {
        return generated;
    }

    const auto t_decode_start = std::chrono::steady_clock::now();
    impl_->reset_stage_timers();
    Dsv41ThinkLoopGuard think_guard;
    bool pending_think_end_check = false;
    std::string pending_think_txt;
    size_t pending_think_te = 0;
    if (params.enable_think_loop_guard && !prompt_ids.empty() &&
        prompt_ids.back() == Dsv41SpecialTokens::kThinkOpen) {
        think_guard.enter_think();
    }
    auto observe_tok_with_guard = [&](int32_t tok) -> ThinkGuardDecision {
        if (!params.enable_think_loop_guard) return ThinkGuardDecision{};
        if (pending_think_end_check) {
            pending_think_end_check = false;
            pending_think_txt += tokenizer_.decode_single(tok, false);
            if (classify_think_end(pending_think_txt, pending_think_te, false) == ThinkEndClass::InlineMention) {
                think_guard.resume_think();
                (void)think_guard.observe_think_token(Dsv41SpecialTokens::kThinkEnd);
            }
            pending_think_txt.clear();
        }
        if (tok == Dsv41SpecialTokens::kThinkOpen && !think_guard.in_think()) {
            think_guard.enter_think();
            return ThinkGuardDecision{};
        }
        if (tok == Dsv41SpecialTokens::kThinkEnd && think_guard.in_think()) {
            std::string txt = tokenizer_.decode(generated, false);
            const size_t tag_len = 8;  // strlen("</think>")
            if (txt.size() >= tag_len && txt.compare(txt.size() - tag_len, tag_len, "</think>") == 0) {
                const size_t te = txt.size() - tag_len;
                const ThinkEndClass cls = classify_think_end(txt, te, false);
                if (cls == ThinkEndClass::InlineMention) {
                    return think_guard.observe_think_token(tok);
                }
                if (cls == ThinkEndClass::NeedMoreLookahead) {
                    pending_think_end_check = true;
                    pending_think_txt = std::move(txt);
                    pending_think_te = te;
                }
            }
            think_guard.exit_think();
            return ThinkGuardDecision{};
        }
        return think_guard.observe_think_token(tok);
    };

    struct AsyncPostProcScope {
        Impl* im = nullptr;
        AsyncPostProcScope(Impl* p, const TokenStreamCallback& cb) : im(p) {
            std::lock_guard<std::mutex> lk(im->pp_mtx);
            im->pp_queue.clear();
            im->pp_active_cb = cb ? &cb : nullptr;
            im->pp_aborted = false;
            im->pp_stop_gen_len = 0;
        }
        void enqueue_batch(const Impl::PostProcItem* items, size_t count) {
            if (!im || !im->pp_active_cb || count == 0) return;
            {
                std::lock_guard<std::mutex> lk(im->pp_mtx);
                if (im->pp_aborted) return;
                for (size_t i = 0; i < count; ++i) {
                    im->pp_queue.push_back(items[i]);
                }
            }
            im->pp_cv.notify_one();
        }
        void enqueue_one(int32_t tok_id, size_t gen_len_after) {
            const Impl::PostProcItem it{tok_id, gen_len_after};
            enqueue_batch(&it, 1);
        }
        bool wait_idle(size_t& out_stop_len) {
            if (!im || !im->pp_active_cb) return true;
            std::unique_lock<std::mutex> lk(im->pp_mtx);
            im->pp_done_cv.wait(lk, [&]() { return im->pp_queue.empty() && !im->pp_busy; });
            if (im->pp_aborted) {
                out_stop_len = im->pp_stop_gen_len;
                return false;
            }
            return true;
        }
        void detach_and_drain() {
            if (!im) return;
            std::unique_lock<std::mutex> lk(im->pp_mtx);
            im->pp_done_cv.wait(lk, [&]() { return im->pp_queue.empty() && !im->pp_busy; });
            im->pp_active_cb = nullptr;
        }
        ~AsyncPostProcScope() { detach_and_drain(); }
    } async_pp(impl_.get(), on_token);

    auto sync_prev_postproc = [&]() -> bool {
        size_t stop_len = 0;
        if (!async_pp.wait_idle(stop_len)) {
            if (stop_len < generated.size()) {
                generated.resize(stop_len);
            }
            out_stats.completion_tokens = static_cast<int>(generated.size());
            if (static_cast<size_t>(P) + generated.size() != impl_->cached_tokens.size()) {
                impl_->cached_tokens.clear();
                impl_->cached_block_salts.clear();
                impl_->pending_enc_state.reset();
                impl_->engram_anchor_pos = -1;
                impl_->engram_anchor_tok = -1;
                impl_->win_valid_from_20_39 = 0;
                impl_->mtp_window_seeded = false;
            }
            return false;
        }
        return true;
    };

    generated.push_back(cur_anchor);
    out_stats.completion_tokens = 1;
    bool keep_going = true;
    if (cur_anchor == Dsv41SpecialTokens::kEos) {
        keep_going = false;
    } else {
        (void)observe_tok_with_guard(cur_anchor);
        impl_->enqueue_anchor_engram_prefetch(cur_anchor, P);
        async_pp.enqueue_one(cur_anchor, generated.size());
    }

    auto execute_force_close_think = [&](const ThinkGuardDecision& gd) -> bool {
        if (!sync_prev_postproc()) {
            return false;
        }
        const int G = static_cast<int>(generated.size());
        const int rew = std::min<int>(static_cast<int>(gd.rewind_tokens), std::max(0, G - 1));
        const int keep_gen = G - rew;
        generated.resize(static_cast<size_t>(keep_gen));
        const int target_pos = P + keep_gen;

        std::vector<int32_t> close_ids = tokenizer_.encode("\n", false);
        close_ids.push_back(Dsv41SpecialTokens::kThinkEnd);
        const int M_close = static_cast<int>(close_ids.size());
        if (target_pos + M_close + 8 >= impl_->max_seq_len) {
            out_stats.completion_tokens = static_cast<int>(generated.size());
            return false;
        }

        // Rewind to even boundary <= target_pos - kWindowSize so 128-token SWA ring + r=2 state + Global KV
        // and MTP windows are restored 100% bit-exactly in a single forward_backbone_chunk!
        const int replay_start = std::max(0, (target_pos - kWindowSize) & ~1);
        const int total_m = (target_pos - replay_start) + M_close;
        std::vector<int32_t> replay_buf;
        replay_buf.reserve(static_cast<size_t>(total_m));
        for (int p_idx = replay_start; p_idx < target_pos; ++p_idx) {
            const int32_t tid = (p_idx < P) ? prompt_ids[static_cast<size_t>(p_idx)]
                                            : generated[static_cast<size_t>(p_idx - P)];
            replay_buf.push_back(tid);
        }
        for (int32_t cid : close_ids) {
            replay_buf.push_back(cid);
        }

        for (int tp = 0; tp < 3; ++tp) {
            impl_->reset_r2_compressor_state_gpu(tp);
        }
        impl_->win_valid_from_20_39 = std::max(impl_->win_valid_from_20_39, replay_start);

        std::vector<uint8_t> replay_img_mask;
        if (has_images && replay_start < P) {
            ensure_images_encoded_from(replay_start);
            replay_img_mask.assign(static_cast<size_t>(total_m), 0u);
            for (int p_idx = replay_start; p_idx < std::min(P, target_pos); ++p_idx) {
                replay_img_mask[static_cast<size_t>(p_idx - replay_start)] =
                    prompt_image_mask[static_cast<size_t>(p_idx)];
            }
        }

        const auto trw0 = std::chrono::steady_clock::now();
        impl_->forward_backbone_chunk(
            replay_buf.data(),
            replay_start,
            total_m,
            false,         // full 40-layer Decoder
            1,             // compute_logits_rows = 1 (post-</think> logits)
            true,          // commit_window_immediately = true
            true,          // capture_dspark_hidden = true
            replay_start,  // chunk_swa_floor = replay_start (zero stale SWA reads)
            false,         // refresh Global KV & r=2 state cleanly from even replay_start
            {}, 0ULL, 0ULL, nullptr, nullptr,
            replay_img_mask.empty() ? nullptr : replay_img_mask.data(),
            has_images ? &prepared_images : nullptr
        );
        const int post_close_pos = target_pos + M_close;
        const int mtp_seed_start = std::max(replay_start, post_close_pos - kWindowSize);
        const int cap_off = std::max(0, total_m - kMaxDecM);
        const int mtp_row_off = (mtp_seed_start - replay_start) - cap_off;
        const int mtp_seed_cnt = post_close_pos - mtp_seed_start;
        impl_->update_mtp_window_from_target_hidden(mtp_seed_start, mtp_seed_cnt, mtp_row_off);
        const auto trw1 = std::chrono::steady_clock::now();
        out_stats.dec_backbone_ms += std::chrono::duration<double, std::milli>(trw1 - trw0).count();

        impl_->cached_tokens.clear();
        impl_->cached_tokens.reserve(static_cast<size_t>(post_close_pos + 1024));
        impl_->cached_tokens.insert(impl_->cached_tokens.end(), prompt_ids.begin(), prompt_ids.end());
        impl_->cached_tokens.insert(impl_->cached_tokens.end(), generated.begin(), generated.end());
        for (int32_t cid : close_ids) {
            impl_->cached_tokens.push_back(cid);
            generated.push_back(cid);
        }
        sync_cached_salts_to(post_close_pos);

        const int clean_full_blks = replay_start / kRadixBlockTokens;
        if (impl_->exported_radix_blocks > clean_full_blks) {
            impl_->exported_radix_blocks = 0;
            impl_->exported_radix_key = impl_->root_radix_key();
            for (int b = 0; b < clean_full_blks; ++b) {
                impl_->exported_radix_key = step_radix_hash(
                    impl_->exported_radix_key,
                    impl_->cached_tokens.data() + b * kRadixBlockTokens,
                    impl_->get_cached_blk_salt(b));
                impl_->exported_radix_blocks = b + 1;
            }
        }

        out_stats.think_guard_triggered = true;
        out_stats.think_guard_period = gd.detected_period;
        out_stats.think_guard_rewound = static_cast<uint32_t>(rew);
        std::printf("[DSV41_THINK_GUARD] Force-closed <think> loop (period=%u, seen=%u, rewound=%d -> pos=%d) — transitioning to post-</think> decode!\n",
                    gd.detected_period, gd.think_tokens_seen, rew, post_close_pos);
        std::fflush(stdout);

        for (int32_t cid : close_ids) {
            if (on_token && !on_token(cid)) {
                out_stats.completion_tokens = static_cast<int>(generated.size());
                return false;
            }
        }
        if (static_cast<int>(generated.size()) >= params.max_new_tokens) {
            out_stats.completion_tokens = static_cast<int>(generated.size());
            return false;
        }

        const auto tsmp0 = std::chrono::steady_clock::now();
        float* post_logits = impl_->host_full_logits.data();
        Impl::apply_rep_penalty_inplace(post_logits, impl_->cached_tokens, params.repetition_penalty);
        post_logits[Dsv41SpecialTokens::kThinkOpen] = -1e30f;
        post_logits[Dsv41SpecialTokens::kThinkEnd]  = -1e30f;
        cur_anchor = Impl::build_probs_and_sample(post_logits, params.temperature, params.top_p, target_probs, rng);
        out_stats.dec_sample_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tsmp0).count();

        generated.push_back(cur_anchor);
        out_stats.completion_tokens = static_cast<int>(generated.size());
        if (cur_anchor == Dsv41SpecialTokens::kEos) {
            return false;
        }
        impl_->enqueue_anchor_engram_prefetch(cur_anchor, static_cast<int>(impl_->cached_tokens.size()));
        async_pp.enqueue_one(cur_anchor, generated.size());
        return true;
    };

    // 3. Decode Loop: 3-Stage DSpark Speculative Decoding + 16,384-Slot 4-Gram ContextLzLookaheadDrafter
    std::uniform_real_distribution<float> uni01(0.0f, 1.0f);
    std::uniform_real_distribution<double> uni01_f64(0.0, 1.0);
    std::vector<float> residual_probs(kVocabSize);
    Dsv41AdaptiveTreeWidthController tree_ctrl(impl_->tree_width_mode, impl_->tree16_max_context);
    ContextLzLookaheadDrafter lz_drafter;
    lz_drafter.index_token_stream(impl_->cached_tokens.data(), impl_->cached_tokens.size());
    size_t lz_indexed_len = impl_->cached_tokens.size();

    while (keep_going && static_cast<int>(generated.size()) < params.max_new_tokens) {
        const int cur_pos = static_cast<int>(impl_->cached_tokens.size());
        const int rem_ctx = impl_->max_seq_len - cur_pos;
        if (rem_ctx <= 0) break;

        const int rem_budget = params.max_new_tokens - static_cast<int>(generated.size());
        const bool run_spec = params.enable_dspark && impl_->mtp_window_seeded && (rem_budget >= 2) && (rem_ctx >= 2);

        if (!run_spec) {
            // Single-token M=1 step
            if (!sync_prev_postproc()) break;
            const auto tb0 = std::chrono::steady_clock::now();
            impl_->forward_backbone_chunk(&cur_anchor, cur_pos, 1, false, 1, true, true);
            impl_->update_mtp_window_from_target_hidden(cur_pos, 1, 0);
            const auto tb1 = std::chrono::steady_clock::now();
            out_stats.dec_backbone_ms += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            impl_->cached_tokens.push_back(cur_anchor);
            if (static_cast<int>(impl_->cached_tokens.size()) / kRadixBlockTokens > impl_->exported_radix_blocks) {
                sync_cached_salts_to(static_cast<int>(impl_->cached_tokens.size()));
                impl_->export_new_radix_blocks();
            }

            float* l0 = impl_->host_full_logits.data();
            Impl::apply_rep_penalty_inplace(l0, impl_->cached_tokens, params.repetition_penalty);
            const int32_t next_tok = Impl::build_probs_and_sample(l0, params.temperature, params.top_p, target_probs, rng);
            out_stats.dec_sample_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb1).count();

            generated.push_back(next_tok);
            out_stats.completion_tokens = static_cast<int>(generated.size());
            cur_anchor = next_tok;
            if (next_tok == Dsv41SpecialTokens::kEos) {
                break;
            }
            impl_->enqueue_anchor_engram_prefetch(cur_anchor, static_cast<int>(impl_->cached_tokens.size()));
            async_pp.enqueue_one(next_tok, generated.size());
            const auto gd = observe_tok_with_guard(next_tok);
            if (gd.action == ThinkGuardAction::kForceCloseThink) {
                if (!execute_force_close_think(gd)) {
                    break;
                }
            }
            continue;
        }

        // A. Probe zero-parameter 16,384-slot 4-gram ContextLzLookaheadDrafter (< 2 us CPU),
        //    falling back to 3-stage HBM2 DSpark linear chain / Dynamic M = 8 / DeepSelect M = 16 causal tree!
        while (lz_indexed_len < impl_->cached_tokens.size()) {
            ++lz_indexed_len;
            lz_drafter.index_tail_append(impl_->cached_tokens.data(), lz_indexed_len);
        }
        const int desired_tree = tree_ctrl.select_width(think_guard.in_think(), cur_pos);
        // Wave 11 Stage C (Cut C-3): Gate off low-yield dyn_m8 inside <think> so linear M=6 DSpark holds tau >= 4.5!
        const bool gate_tree_in_think = (impl_->tree_width_mode == Dsv41TreeWidthMode::Auto && think_guard.in_think());
        const int target_tree_nodes = (rem_budget < 4 || rem_ctx < 8 || gate_tree_in_think)
            ? 0
            : ((desired_tree == 16 && rem_budget >= 6 && rem_ctx >= 16) ? 16 : 8);
        int used_tree_nodes = 0;
        std::array<int32_t, kMaxTreeNodes> tree_verify_tokens{};
        Dsv41DeepSelectPlan16 t16_plan{};
        Dsv41DeepSelectPlan8  t8_plan{};
        const auto td0 = std::chrono::steady_clock::now();
        std::array<int32_t, kDSparkBlockSize> drafts{};
        int B = 0;
        if (impl_->cached_tokens.size() >= 7 && rem_budget >= 5 && rem_ctx >= 5) {
            const size_t cn = impl_->cached_tokens.size();
            const size_t max_lz = size_t(std::min<int>(kDSparkBlockSize, std::min(rem_budget, rem_ctx) - 1));
            const size_t n_lz = lz_drafter.draft_continuation_verified(
                impl_->cached_tokens.data(), cn, cur_anchor, drafts.data(), max_lz);
            if (n_lz >= 4u) {
                B = int(n_lz);
                used_tree_nodes = 0;
                for (int k = 0; k < B; ++k) {
                    impl_->draft_q_selected[size_t(k)] = 1.0f;
                    impl_->draft_q_materialized[size_t(k)] = false;
                    impl_->h_dspark_ctrl->kept_cnt[k] = 1u;
                    impl_->h_dspark_ctrl->kept_id[k][0] = drafts[size_t(k)];
                    impl_->h_dspark_ctrl->kept_q[k][0] = 1.0f;
                }
            }
        }
        if (B == 0) {
            B = impl_->forward_dspark_draft(
                cur_anchor, cur_pos, params.temperature, params.top_p, params.repetition_penalty, rng, drafts,
                target_tree_nodes, rem_budget, &used_tree_nodes, &tree_verify_tokens, &t16_plan, &t8_plan);
        }
        const auto td1 = std::chrono::steady_clock::now();
        out_stats.dec_dspark_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        if (used_tree_nodes == 8 || used_tree_nodes == 16) {
            const bool is_t16  = (used_tree_nodes == 16);
            const bool is_dyn8 = (!is_t16 && !impl_->tree_static_m8);
            const int max_tree_depth = is_t16
                ? std::clamp(t16_plan.max_depth, 1, 5)
                : (is_dyn8 ? std::clamp(t8_plan.max_depth, 1, 5) : 3);

            const int32_t*  tree_parents = is_t16
                ? t16_plan.parents.data()
                : (is_dyn8 ? t8_plan.parents.data() : kTree8Parents.data());
            const uint32_t* tree_depths  = is_t16
                ? t16_plan.depths.data()
                : (is_dyn8 ? t8_plan.depths.data() : kTree8Depths.data());
            const TreeAncMask256 anc_mask = is_t16
                ? t16_plan.anc_mask256
                : (is_dyn8 ? widen_tree8_anc_mask64(t8_plan.anc_mask64) : kTree8AncMask256);
            const uint64_t depth_nib = is_t16
                ? t16_plan.depth_nibbles64
                : (is_dyn8 ? uint64_t(t8_plan.depth_nibbles32) : kTree8DepthNibbles64);
            const uint64_t par_nib   = is_t16
                ? t16_plan.parent_nibbles64
                : (is_dyn8 ? uint64_t(t8_plan.parent_nibbles32) : kTree8ParentNibbles64);

            // B_tree. Verify all M = 8 or M = 16 causal-tree nodes in ONE backbone pass across 3x MI50 + 2x P150A
            //         while postproc_worker_thread finishes step N-1 UTF-8/DSML/SSE on CPU!
            const auto tb0 = std::chrono::steady_clock::now();
            impl_->forward_backbone_chunk(
                tree_verify_tokens.data(),
                cur_pos,
                used_tree_nodes,
                false,
                used_tree_nodes,
                false,  // commit_window_immediately = false -> deferred alias-free tree commit!
                true,   // capture_dspark_hidden = true -> rows [0..used_tree_nodes-1] captured in d_target_mean_bf16!
                0,
                false,
                anc_mask,
                depth_nib,
                par_nib,
                tree_parents,
                tree_depths
            );
            const auto tb1 = std::chrono::steady_clock::now();
            out_stats.dec_backbone_ms += std::chrono::duration<double, std::milli>(tb1 - tb0).count();

            if (!sync_prev_postproc()) break;

            out_stats.dspark_steps += 1;
            out_stats.dspark_tree_steps += 1;
            if (is_t16) out_stats.dspark_tree16_steps += 1;
            else if (is_dyn8) out_stats.dspark_tree_dyn8_steps += 1;
            out_stats.dspark_drafted += uint64_t(max_tree_depth);

            // C_tree. Lazy visited-path Kolmogorov Dirac causal-tree verification (TV < 1e-15, ~75% less host softmax!)
            std::array<bool, kMaxTreeNodes> node_probs_ready{};
            auto get_node_probs = [&](std::uint32_t cur_u) -> const double* {
                const size_t u = static_cast<size_t>(cur_u);
                double* p_dst = impl_->host_tree_probs_f64.data() + u * size_t(kVocabSize);
                if (!node_probs_ready[u]) {
                    int32_t anc_toks[16]{};
                    int p = static_cast<int>(u);
                    while (p >= 0) {
                        anc_toks[tree_depths[size_t(p)]] = tree_verify_tokens[size_t(p)];
                        p = tree_parents[size_t(p)];
                    }
                    const size_t anc_len = size_t(tree_depths[u] + 1u);
                    float* u_logits = impl_->host_full_logits.data() + u * size_t(kVocabSize);
                    Impl::apply_rep_penalty_span(u_logits, impl_->cached_tokens, anc_toks, anc_len, params.repetition_penalty);
                    Impl::build_probs_f64_fast(u_logits, params.temperature, params.top_p, p_dst);
                    node_probs_ready[u] = true;
                }
                return p_dst;
            };

            std::array<double, kMaxTreeNodes> u_draws{};
            for (int d = 0; d <= max_tree_depth; ++d) {
                u_draws[size_t(d)] = (params.temperature > 1e-5f) ? uni01_f64(rng) : 0.0;
            }

            uint32_t vr_num_emitted = 0u;
            std::array<int32_t, kMaxTreeNodes> vr_emitted_tokens{};
            std::array<uint32_t, kMaxTreeNodes> vr_accepted_nodes{};
            if (is_t16) {
                Dsv41SpecTree16 topo16{};
                (void)build_spec_tree16_topology(
                    uint32_t(kTree16NumNodes), uint32_t(cur_pos),
                    tree_parents, tree_verify_tokens.data(), &topo16, t16_plan.valid_node_mask);
                const Dsv41Tree16VerifyResult vr16 = verify_deterministic_tree16_u01_lazy(
                    topo16, size_t(kVocabSize), u_draws.data(), get_node_probs);
                vr_num_emitted = vr16.num_emitted;
                vr_emitted_tokens = vr16.emitted_tokens;
                vr_accepted_nodes = vr16.accepted_nodes;
            } else {
                Dsv41SpecTree8 topo8{};
                const uint8_t t8_valid = is_dyn8 ? t8_plan.valid_node_mask : uint8_t(0xFFu);
                (void)build_spec_tree_topology(
                    uint32_t(kTree8NumNodes), uint32_t(cur_pos),
                    tree_parents, tree_verify_tokens.data(), &topo8, t8_valid);
                const Dsv41TreeVerifyResult vr8 = verify_deterministic_tree_u01_lazy(
                    topo8, size_t(kVocabSize), u_draws.data(), get_node_probs);
                vr_num_emitted = vr8.num_emitted;
                for (size_t q = 0; q < vr8.emitted_tokens.size(); ++q) {
                    vr_emitted_tokens[q] = vr8.emitted_tokens[q];
                    vr_accepted_nodes[q] = vr8.accepted_nodes[q];
                }
            }

            int k_acc = 0;
            bool hit_stop = false;
            bool force_closed_in_burst = false;
            ThinkGuardDecision burst_guard_dec{};
            const int n_draft_acc = std::max(0, int(vr_num_emitted) - 1);
            std::array<Impl::PostProcItem, 16> step_pp_items{};
            size_t step_pp_cnt = 0;

            for (int d = 0; d < n_draft_acc; ++d) {
                const int32_t d_tok = vr_emitted_tokens[size_t(d)];
                ++k_acc;
                out_stats.dspark_accepted += 1;
                out_stats.dspark_tree_accepted += 1;
                if (is_t16) out_stats.dspark_tree16_accepted += 1;
                else if (is_dyn8) out_stats.dspark_tree_dyn8_accepted += 1;
                generated.push_back(d_tok);
                if (d_tok == Dsv41SpecialTokens::kEos) {
                    hit_stop = true;
                    break;
                }
                step_pp_items[step_pp_cnt++] = Impl::PostProcItem{d_tok, generated.size()};
                const auto gd = observe_tok_with_guard(d_tok);
                if (gd.action == ThinkGuardAction::kForceCloseThink) {
                    force_closed_in_burst = true;
                    burst_guard_dec = gd;
                    break;
                }
            }

            if (force_closed_in_burst) {
                async_pp.enqueue_batch(step_pp_items.data(), step_pp_cnt);
                if (!execute_force_close_think(burst_guard_dec)) {
                    break;
                }
                tree_ctrl.observe_step(1 + k_acc, think_guard.in_think());
                continue;
            }

            // D_tree. Commit exact `accepted_A = 1 + k_acc` verified root-to-leaf nodes to Backbone + MTP + Engram caches!
            const auto tc0 = std::chrono::steady_clock::now();
            out_stats.dec_sample_ms += std::chrono::duration<double, std::milli>(tc0 - tb1).count();
            const int accepted_A = 1 + k_acc;
            int32_t accepted_prefix_toks[16]{};
            accepted_prefix_toks[0] = cur_anchor;
            for (int d = 0; d < k_acc; ++d) {
                accepted_prefix_toks[1 + d] = vr_emitted_tokens[size_t(d)];
            }
            impl_->commit_verified_tree_backbone_state(
                cur_pos, accepted_A, vr_accepted_nodes.data(), accepted_prefix_toks);
            impl_->update_mtp_window_from_target_hidden(cur_pos, accepted_A, kMaxTreeNodes);
            const double commit_dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            impl_->sub_commit_ms += commit_dt;
            out_stats.dec_backbone_ms += commit_dt;
            for (int s = 0; s < accepted_A; ++s) {
                impl_->cached_tokens.push_back(accepted_prefix_toks[s]);
            }
            if (static_cast<int>(impl_->cached_tokens.size()) / kRadixBlockTokens > impl_->exported_radix_blocks) {
                sync_cached_salts_to(static_cast<int>(impl_->cached_tokens.size()));
                impl_->export_new_radix_blocks();
            }

            if (hit_stop) {
                async_pp.enqueue_batch(step_pp_items.data(), step_pp_cnt);
                out_stats.completion_tokens = static_cast<int>(generated.size());
                break;
            }

            const int32_t bonus_or_resampled = vr_emitted_tokens[size_t(vr_num_emitted - 1u)];
            if (bonus_or_resampled >= 0 && static_cast<int>(generated.size()) < params.max_new_tokens) {
                generated.push_back(bonus_or_resampled);
                out_stats.completion_tokens = static_cast<int>(generated.size());
                cur_anchor = bonus_or_resampled;
                if (bonus_or_resampled == Dsv41SpecialTokens::kEos) {
                    async_pp.enqueue_batch(step_pp_items.data(), step_pp_cnt);
                    break;
                }
                step_pp_items[step_pp_cnt++] = Impl::PostProcItem{bonus_or_resampled, generated.size()};
                impl_->enqueue_anchor_engram_prefetch(cur_anchor, static_cast<int>(impl_->cached_tokens.size()));
                async_pp.enqueue_batch(step_pp_items.data(), step_pp_cnt);
                const auto gd = observe_tok_with_guard(bonus_or_resampled);
                if (gd.action == ThinkGuardAction::kForceCloseThink) {
                    if (!execute_force_close_think(gd)) {
                        break;
                    }
                }
                tree_ctrl.observe_step(accepted_A, think_guard.in_think());
            } else {
                async_pp.enqueue_batch(step_pp_items.data(), step_pp_cnt);
                out_stats.completion_tokens = static_cast<int>(generated.size());
                break;
            }
            continue;
        }

        B = std::min(B, std::max(1, std::min(rem_budget, rem_ctx) - 1));

        std::array<int32_t, 1 + kDSparkBlockSize> verify_tokens{};
        verify_tokens[0] = cur_anchor;
        for (int i = 0; i < B; ++i) verify_tokens[1 + i] = drafts[i];
        const int M_ver = 1 + B;

        // B. Verify all M_ver (2..6) tokens in ONE backbone pass across 3x MI50 + 2x P150A
        //    while postproc_worker_thread finishes step N-1 UTF-8/DSML/SSE on CPU!
        const auto tb0 = std::chrono::steady_clock::now();
        impl_->forward_backbone_chunk(
            verify_tokens.data(),
            cur_pos,
            M_ver,
            false,
            M_ver,
            false,  // commit_window_immediately = false -> clean commit of accepted_A only!
            true    // capture_dspark_hidden = true -> updates MTP window for 0..accepted_A-1!
        );
        const auto tb1 = std::chrono::steady_clock::now();
        out_stats.dec_backbone_ms += std::chrono::duration<double, std::milli>(tb1 - tb0).count();

        if (!sync_prev_postproc()) break;

        out_stats.dspark_steps += 1;
        out_stats.dspark_drafted += uint64_t(B);

        // C. Lossless Speculative Rejection Sampling (exact for both greedy temp=0 and stochastic temp+top_p!)
        int k_acc = 0;
        int32_t bonus_or_resampled = -1;
        bool hit_stop = false;
        bool force_closed_in_burst = false;
        ThinkGuardDecision burst_guard_dec{};
        std::array<Impl::PostProcItem, 8> step_pp_items{};
        size_t step_pp_cnt = 0;

        for (int k = 0; k < B; ++k) {
            float* t_logits = impl_->host_full_logits.data() + size_t(k) * kVocabSize;
            Impl::apply_rep_penalty_span(t_logits, impl_->cached_tokens, verify_tokens.data(), size_t(1 + k_acc), params.repetition_penalty);
            const int32_t d_tok = drafts[k];

            if (params.temperature <= 1e-5f) {
                const int32_t greedy_t = Impl::build_probs_and_sample(t_logits, 0.0f, 1.0f, target_probs, rng);
                if (d_tok == greedy_t) {
                    ++k_acc;
                    out_stats.dspark_accepted += 1;
                    generated.push_back(d_tok);
                    if (d_tok == Dsv41SpecialTokens::kEos) {
                        hit_stop = true;
                        break;
                    }
                    step_pp_items[step_pp_cnt++] = Impl::PostProcItem{d_tok, generated.size()};
                    const auto gd = observe_tok_with_guard(d_tok);
                    if (gd.action == ThinkGuardAction::kForceCloseThink) {
                        force_closed_in_burst = true;
                        burst_guard_dec = gd;
                        break;
                    }
                } else {
                    bonus_or_resampled = greedy_t;
                    break;
                }
            } else {
                (void)Impl::build_probs_and_sample(t_logits, params.temperature, params.top_p, target_probs, rng);
                const float p_x = target_probs[d_tok];
                const float q_x = impl_->draft_q_selected[k];
                const float accept_prob = (q_x <= 0.0f) ? ((p_x > 0.0f) ? 1.0f : 0.0f) : std::min(1.0f, p_x / q_x);

                if (uni01(rng) <= accept_prob) {
                    ++k_acc;
                    out_stats.dspark_accepted += 1;
                    generated.push_back(d_tok);
                    if (d_tok == Dsv41SpecialTokens::kEos) {
                        hit_stop = true;
                        break;
                    }
                    step_pp_items[step_pp_cnt++] = Impl::PostProcItem{d_tok, generated.size()};
                    const auto gd = observe_tok_with_guard(d_tok);
                    if (gd.action == ThinkGuardAction::kForceCloseThink) {
                        force_closed_in_burst = true;
                        burst_guard_dec = gd;
                        break;
                    }
                } else {
                    auto& q_probs = impl_->draft_q_probs[k];
                    if (!impl_->draft_q_materialized[k]) {
                        q_probs.assign(kVocabSize, 0.0f);
                        const uint32_t kc = impl_->h_dspark_ctrl->kept_cnt[k];
                        for (uint32_t j = 0; j < kc; ++j) {
                            const int32_t vid = impl_->h_dspark_ctrl->kept_id[k][j];
                            if (vid >= 0 && vid < kVocabSize) {
                                q_probs[size_t(vid)] = impl_->h_dspark_ctrl->kept_q[k][j];
                            }
                        }
                        impl_->draft_q_materialized[k] = true;
                    }
                    // Sample from normalized residual max(0, p(v) - q(v))!
                    double res_sum = 0.0;
                    for (int v = 0; v < kVocabSize; ++v) {
                        const float d = std::max(0.0f, target_probs[v] - q_probs[v]);
                        residual_probs[v] = d;
                        res_sum += double(d);
                    }
                    if (res_sum <= 1e-12) {
                        // Identical distributions up to float rounding -> sample directly from target_probs
                        float r = uni01(rng);
                        float acc = 0.0f;
                        bonus_or_resampled = d_tok;
                        for (int v = 0; v < kVocabSize; ++v) {
                            acc += target_probs[v];
                            if (r <= acc && target_probs[v] > 0.0f) {
                                bonus_or_resampled = v;
                                break;
                            }
                        }
                    } else {
                        const float inv_res = float(1.0 / res_sum);
                        float r = uni01(rng);
                        float acc = 0.0f;
                        int32_t last_nz = 0;
                        bonus_or_resampled = -1;
                        for (int v = 0; v < kVocabSize; ++v) {
                            const float pv = residual_probs[v] * inv_res;
                            if (pv > 0.0f) {
                                last_nz = v;
                                acc += pv;
                                if (r <= acc) {
                                    bonus_or_resampled = v;
                                    break;
                                }
                            }
                        }
                        if (bonus_or_resampled < 0) bonus_or_resampled = last_nz;
                    }
                    break;
                }
            }
        }

        if (force_closed_in_burst) {
            async_pp.enqueue_batch(step_pp_items.data(), step_pp_cnt);
            if (!execute_force_close_think(burst_guard_dec)) {
                break;
            }
            tree_ctrl.observe_step(1 + k_acc, think_guard.in_think());
            continue;
        }

        // If all B draft tokens were accepted and we haven't hit EOS/stop, sample bonus token from row B!
        if (!hit_stop && k_acc == B && static_cast<int>(generated.size()) < params.max_new_tokens) {
            float* bonus_logits = impl_->host_full_logits.data() + size_t(B) * kVocabSize;
            Impl::apply_rep_penalty_span(bonus_logits, impl_->cached_tokens, verify_tokens.data(), size_t(1 + B), params.repetition_penalty);
            bonus_or_resampled = Impl::build_probs_and_sample(
                bonus_logits, params.temperature, params.top_p, target_probs, rng);
        }

        // D. Commit exact `accepted_A = 1 + k_acc` verified tokens to Backbone + MTP caches!
        const auto tc0 = std::chrono::steady_clock::now();
        out_stats.dec_sample_ms += std::chrono::duration<double, std::milli>(tc0 - tb1).count();
        const int accepted_A = 1 + k_acc;
        impl_->commit_verified_backbone_state(cur_pos, M_ver, accepted_A);
        impl_->update_mtp_window_from_target_hidden(cur_pos, accepted_A, 0);
        const double commit_dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        impl_->sub_commit_ms += commit_dt;
        out_stats.dec_backbone_ms += commit_dt;
        for (int s = 0; s < accepted_A; ++s) {
            impl_->cached_tokens.push_back(verify_tokens[s]);
        }
        if (static_cast<int>(impl_->cached_tokens.size()) / kRadixBlockTokens > impl_->exported_radix_blocks) {
            sync_cached_salts_to(static_cast<int>(impl_->cached_tokens.size()));
            impl_->export_new_radix_blocks();
        }

        if (hit_stop) {
            async_pp.enqueue_batch(step_pp_items.data(), step_pp_cnt);
            out_stats.completion_tokens = static_cast<int>(generated.size());
            break;
        }

        if (bonus_or_resampled >= 0 && static_cast<int>(generated.size()) < params.max_new_tokens) {
            generated.push_back(bonus_or_resampled);
            out_stats.completion_tokens = static_cast<int>(generated.size());
            cur_anchor = bonus_or_resampled;
            if (bonus_or_resampled == Dsv41SpecialTokens::kEos) {
                async_pp.enqueue_batch(step_pp_items.data(), step_pp_cnt);
                break;
            }
            step_pp_items[step_pp_cnt++] = Impl::PostProcItem{bonus_or_resampled, generated.size()};
            impl_->enqueue_anchor_engram_prefetch(cur_anchor, static_cast<int>(impl_->cached_tokens.size()));
            async_pp.enqueue_batch(step_pp_items.data(), step_pp_cnt);
            const auto gd = observe_tok_with_guard(bonus_or_resampled);
            if (gd.action == ThinkGuardAction::kForceCloseThink) {
                if (!execute_force_close_think(gd)) {
                    break;
                }
            }
            tree_ctrl.observe_step(accepted_A, think_guard.in_think());
        } else {
            async_pp.enqueue_batch(step_pp_items.data(), step_pp_cnt);
            out_stats.completion_tokens = static_cast<int>(generated.size());
            break;
        }
    }

    (void)sync_prev_postproc();
    async_pp.detach_and_drain();

    // Export newly completed 128-token CSA2 blocks (0 B SWA written to NVMe)!
    if (!impl_->cached_tokens.empty()) {
        sync_cached_salts_to(static_cast<int>(impl_->cached_tokens.size()));
        impl_->export_new_radix_blocks();
    }

    // Strip trailing <｜end▁of▁sentence｜> from returned token IDs (while keeping completion_tokens accurate)
    if (!generated.empty() && generated.back() == Dsv41SpecialTokens::kEos) {
        generated.pop_back();
    }

    const auto t_decode_end = std::chrono::steady_clock::now();
    out_stats.decode_ms = std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();
    out_stats.dec_p150_dev_ms = impl_->accum_p150_dev_ms;
    out_stats.t_attn_ms = impl_->accum_attn_ms;
    out_stats.t_hsi_index_ms = impl_->accum_hsi_ms;
    out_stats.t_mi50_moe_ms = impl_->accum_mi50_moe_ms;
    out_stats.t_p150_wait_ms = impl_->accum_p150_wait_ms;
    out_stats.t_d34_wait_ms = impl_->accum_d34_wait_ms;
    out_stats.t_ddr4_wait_ms = impl_->accum_ddr4_wait_ms;
    out_stats.t_allreduce_ms = impl_->accum_allreduce_ms;
    out_stats.t_engram_wait_ms = impl_->accum_engram_wait_ms;
    out_stats.overlap_saved_ms = std::max(0.0, out_stats.dec_p150_dev_ms - out_stats.t_p150_wait_ms);
    if (impl_->sync_timers) {
        std::printf("[SUB_PROF] att[qkv=%.0fms sparse=%.0fms wo=%.0fms ar=%.0fms] | moe[sh_rtr=%.0fms hlut=%.0fms ar=%.0fms p150w=%.0fms] | commit=%.0fms\n",
                    impl_->sub_att_qkv_ms, impl_->sub_att_sparse_ms, impl_->sub_att_wo_ms, impl_->sub_att_ar_ms,
                    impl_->sub_moe_sh_ms, impl_->sub_moe_hlut_ms, impl_->sub_moe_ar_ms, impl_->accum_p150_wait_ms,
                    impl_->sub_commit_ms);
        std::fflush(stdout);
    }
    return generated;
}

}  // namespace dsv41
