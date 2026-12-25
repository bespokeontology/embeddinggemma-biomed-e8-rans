// SPDX-License-Identifier: Apache-2.0
// Pure C++20 3x Tenstorrent Blackhole P150A Unified 1x3 FABRIC_1D_RING TP3 WHT128-HLUT4 MoE Engine
// for DeepSeek-V4.1-Flash-1214 (H=5120, I_shard=768, 0.00% zero-padding, 130 experts/layer = 5,200 experts).
// Features:
//   - Direct streaming load from single uniform experts_hlut4/layer_XX_hlut4.safetensors (+ optional router_perm.safetensors)
//   - 1x3 FABRIC_1D_RING TP3 full K_3 triangle (6x 800G QSFP-DD = 4.8 Tbps aggregate, 1.6 Tbps/edge 1-hop Topology::Ring all_reduce & broadcast)
//   - MathFidelity::HiFi2 + FP32 accumulation + 16-level SFPLUTFP32 Lloyd-Max HLUT4 + exact Clamped SwiGLU10 (clamped_silu_glu_tile)
//   - 96 active Tensix cores/card (288 cores aggregate, k_splits_up=16, k_splits_down=2, num_sb<=3)
//   - 17..18 hot L1 TP3 shards/card (~98.6..104.4 MiB/card = 295.8..313.2 MiB aggregate L1)

#include "p150_dsv41_engine.hpp"
#include "dsv41_e8_bfp8_pack.hpp"
#include "dsv41_e8_int4_pack.hpp"
#include "../src/dsv41_e8_rans4_file.hpp"
#include "../src/dsv41_hlut4_file.hpp"
#include "../src/dsv41_hlut4_pack.hpp"
#include "../src/dsv41_router_perm.hpp"

#include <ttnn/device.hpp>
#include <ttnn/cluster.hpp>
#include <ttnn/config.hpp>
#include <ttnn/distributed/api.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/operations/generic/generic_op.hpp>
#include <ttnn/operations/ccl/all_reduce/all_reduce.hpp>
#include <ttnn/operations/ccl/broadcast/broadcast.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <tuple>
#include <vector>

namespace dsv41 {

using namespace tt::tt_metal;

namespace {

struct TraceStorageContextGuard {
    TraceStorageContextGuard()  { tt::tt_metal::push_allocation_context("trace_storage"); }
    ~TraceStorageContextGuard() { tt::tt_metal::pop_allocation_context(); }
    TraceStorageContextGuard(const TraceStorageContextGuard&) = delete;
    TraceStorageContextGuard& operator=(const TraceStorageContextGuard&) = delete;
};

static constexpr uint32_t kBatchSlots      = 24u;
static constexpr uint32_t kMaxCompactSlots = 640u;
static constexpr uint32_t kSlotIdsBytes    = 1344u;  // [0..1279]=640 uint16_t slot_ids, [1280..1343]=64B ldesc
static constexpr uint32_t kTpCards         = 3u;
static constexpr uint32_t kNt4Gu           = kP150Tp3Nt4Gu;    // 6
static constexpr uint32_t kNtTilesGu       = kNt4Gu * 4u;      // 24 (I_shard = 768)
static constexpr uint32_t kSbPerProj       = kP150Tp3SbPerProj;// 240
static constexpr uint32_t kPageBytes       = kP150Hlut4PageBytes; // 8448
static constexpr uint32_t kPageWords       = kP150Hlut4PageWords; // 2112

struct P150ChipSysfsInfo {
    int chip_id = -1;
    int dev_node = -1;
    std::string bdf = "unknown";
    std::string link_speed = "unknown";
    int link_width = 0;
    std::vector<int> eth_neighbors;
};

std::string read_sysfs_line_trimmed(const std::string& p) {
    std::ifstream ifs(p);
    std::string s;
    if (!ifs || !std::getline(ifs, s)) return {};
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t')) ++b;
    return s.substr(b);
}

std::map<int, P150ChipSysfsInfo> discover_p150_sysfs_topology() {
    std::map<int, P150ChipSysfsInfo> info;
    std::map<int, std::set<int>> eth_adj;
    try {
        const std::string desc_path = ttnn::cluster::serialize_cluster_descriptor();
        std::ifstream ifs(desc_path);
        std::string line;
        enum class Sec { None, Mmio, Eth };
        Sec sec = Sec::None;
        int pending_eth_chip = -1;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line[0] != ' ' && line[0] != '\t' && line[0] != '-') {
                if (line.rfind("chips_with_mmio:", 0) == 0) sec = Sec::Mmio;
                else if (line.rfind("ethernet_connections:", 0) == 0) { sec = Sec::Eth; pending_eth_chip = -1; }
                else sec = Sec::None;
                continue;
            }
            if (sec == Sec::Mmio) {
                const size_t dash = line.find('-');
                const size_t col = line.find(':', dash == std::string::npos ? 0u : dash + 1u);
                if (col != std::string::npos) {
                    const size_t a0 = (dash == std::string::npos) ? 0u : (dash + 1u);
                    const std::string s_chip = line.substr(a0, col - a0);
                    const std::string s_dev  = line.substr(col + 1u);
                    char* e1 = nullptr; char* e2 = nullptr;
                    const long cid = std::strtol(s_chip.c_str(), &e1, 10);
                    const long dev = std::strtol(s_dev.c_str(),  &e2, 10);
                    if (e1 != s_chip.c_str() && e2 != s_dev.c_str() && cid >= 0 && dev >= 0) {
                        auto& entry = info[int(cid)];
                        entry.chip_id = int(cid);
                        entry.dev_node = int(dev);
                    }
                }
            } else if (sec == Sec::Eth) {
                size_t pos = 0u;
                while ((pos = line.find("chip:", pos)) != std::string::npos) {
                    pos += 5u;
                    char* ep = nullptr;
                    const long cid = std::strtol(line.c_str() + pos, &ep, 10);
                    if (ep != line.c_str() + pos && cid >= 0) {
                        if (pending_eth_chip < 0) {
                            pending_eth_chip = int(cid);
                        } else {
                            if (pending_eth_chip != int(cid)) {
                                eth_adj[pending_eth_chip].insert(int(cid));
                                eth_adj[int(cid)].insert(pending_eth_chip);
                            }
                            pending_eth_chip = -1;
                        }
                    }
                }
            }
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[P150_DSV41] Warning: cluster descriptor discovery failed (%s)\n", ex.what());
    }

    namespace fs = std::filesystem;
    for (auto& [cid, entry] : info) {
        if (entry.dev_node >= 0) {
            std::error_code ec;
            const fs::path dev_link = fs::path("/sys/class/tenstorrent") / ("tenstorrent!" + std::to_string(entry.dev_node)) / "device";
            const fs::path canon = fs::canonical(dev_link, ec);
            if (!ec) {
                entry.bdf = canon.filename().string();
                const std::string spd = read_sysfs_line_trimmed((canon / "current_link_speed").string());
                const std::string wid = read_sysfs_line_trimmed((canon / "current_link_width").string());
                if (!spd.empty()) entry.link_speed = spd;
                if (!wid.empty()) entry.link_width = std::atoi(wid.c_str());
            }
        }
        auto it = eth_adj.find(cid);
        if (it != eth_adj.end()) {
            entry.eth_neighbors.assign(it->second.begin(), it->second.end());
        }
        std::printf("[P150_DSV41] Sysfs topology: chip_id=%d dev=/dev/tenstorrent/%d bdf=%s link=%s x%d eth_deg=%zu\n",
                    entry.chip_id, entry.dev_node, entry.bdf.c_str(),
                    entry.link_speed.c_str(), entry.link_width, entry.eth_neighbors.size());
    }
    std::fflush(stdout);
    return info;
}

uint32_t detect_x16_mesh_col(
    const std::vector<int>& col_device_ids,
    const std::map<int, P150ChipSysfsInfo>& sysfs_map) noexcept
{
    uint32_t best_col = 0u;
    int best_width = -1;
    int best_deg = -1;
    for (uint32_t col = 0u; col < uint32_t(col_device_ids.size()); ++col) {
        auto it = sysfs_map.find(col_device_ids[col]);
        if (it == sysfs_map.end()) continue;
        const int w = it->second.link_width;
        const int deg = int(it->second.eth_neighbors.size());
        // Select widest PCIe link (x16) and break ties by max ETH degree (01:00.0 center 800G hub at {0,1}!)
        if (w > best_width || (w == best_width && deg > best_deg)) {
            best_width = w;
            best_deg = deg;
            best_col = col;
        }
    }
    return best_col;
}

void check_no_existing_p150_owner() {
    namespace fs = std::filesystem;
    const std::string self_pid = std::to_string(::getpid());
    for (const auto& proc : fs::directory_iterator("/proc")) {
        const auto pid = proc.path().filename().string();
        if (pid.empty() || pid.find_first_not_of("0123456789") != std::string::npos || pid == self_pid) continue;
        std::error_code ec;
        fs::directory_iterator fd_it(proc.path() / "fd", fs::directory_options::skip_permission_denied, ec);
        if (ec) continue;
        for (const auto& entry : fd_it) {
            const auto link = fs::read_symlink(entry.path(), ec);
            if (ec) { ec.clear(); continue; }
            if (link.string().rfind("/dev/tenstorrent/", 0) == 0) {
                throw std::runtime_error("Blackhole P150A already owned by PID " + pid);
            }
        }
    }
}

struct LockedBuffer {
    void* ptr = nullptr;
    size_t size = 0;
    explicit LockedBuffer(size_t nbytes) : size((nbytes + 4095ULL) & ~4095ULL) {
        if (::posix_memalign(&ptr, 4096, size) != 0) throw std::bad_alloc();
        (void)::mlock(ptr, size);
        std::memset(ptr, 0, size);
    }
    ~LockedBuffer() {
        if (ptr) {
            (void)::munlock(ptr, size);
            ::free(ptr);
        }
    }
    LockedBuffer(const LockedBuffer&) = delete;
    LockedBuffer& operator=(const LockedBuffer&) = delete;
};

class HostAvxPool {
public:
    static constexpr uint32_t kWorkers = 3u;  // + caller thread = 4 parallel AVX2 streams (stays inside CCD 6)

    HostAvxPool() {
        for (uint32_t i = 0; i < kWorkers; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i + 1u); });
        }
    }
    ~HostAvxPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    template <typename Fn>
    void parallel_rows(uint32_t total_rows, Fn&& fn) {
        if (total_rows <= 2u) {
            fn(0u, total_rows);
            return;
        }
        fn_ = [&](uint32_t tid) {
            const uint32_t n = kWorkers + 1u;
            const uint32_t r0 = (total_rows * tid) / n;
            const uint32_t r1 = (total_rows * (tid + 1u)) / n;
            if (r0 < r1) fn(r0, r1);
        };
        pending_.store(kWorkers, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++gen_;
        }
        cv_.notify_all();
        fn_(0u);
        while (pending_.load(std::memory_order_acquire) != 0u) dsv41_cpu_relax();
    }

private:
    void worker_loop(uint32_t tid) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
            }
            fn_(tid);
            pending_.fetch_sub(1u, std::memory_order_acq_rel);
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    std::atomic<uint32_t> pending_{0};
    std::function<void(uint32_t)> fn_;
    std::vector<std::thread> workers_;
};

CoreRangeSet make_core_set(const std::vector<CoreCoord>& coords) {
    std::set<CoreRange> ranges;
    for (const auto& c : coords) ranges.emplace(c, c);
    return CoreRangeSet(ranges);
}

CBDescriptor make_cb(uint32_t id, uint32_t pages, uint32_t page_bytes, tt::DataFormat fmt, const CoreRangeSet& cores) {
    CBDescriptor cb;
    cb.total_size = pages * page_bytes;
    cb.core_ranges = cores;
    cb.format_descriptors.push_back(CBFormatDescriptor{static_cast<uint8_t>(id), fmt, page_bytes, {}, {}});
    return cb;
}

std::vector<uint32_t> make_accessor_args(
    std::initializer_list<const ttnn::Tensor*> tensors,
    std::initializer_list<uint32_t> prefix_ct_args = {})
{
    std::vector<uint32_t> out(prefix_ct_args.begin(), prefix_ct_args.end());
    for (const auto* t : tensors) {
        const auto a = TensorAccessorArgs(t->buffer()).get_compile_time_args();
        out.insert(out.end(), a.begin(), a.end());
    }
    return out;
}

KernelDescriptor make_kernel(
    const std::string& path,
    const CoreRangeSet& cores,
    KernelDescriptor::ConfigDescriptor config,
    std::vector<uint32_t> ct_args = {})
{
    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("Missing P150 kernel file: " + path);
    }
    KernelDescriptor kd;
    kd.kernel_source = path;
    kd.source_type = KernelDescriptor::SourceType::FILE_PATH;
    kd.core_ranges = cores;
    kd.config = std::move(config);
    kd.compile_time_args = std::move(ct_args);
    return kd;
}

ttnn::Tensor run_generic_preserving_topology(
    const std::vector<ttnn::Tensor>& tensors,
    const ProgramDescriptor& program)
{
    if (tensors.empty()) throw std::invalid_argument("run_generic_preserving_topology: empty tensor list");
    const auto topo = tensors.back().tensor_topology();
    auto res = ttnn::generic_op(tensors, program);
    if (res.buffer() != tensors.back().buffer()) {
        throw std::runtime_error("ttnn::generic_op replaced caller-owned output buffer");
    }
    res.update_tensor_topology(topo);
    return res;
}

ttnn::Tensor alloc_l1(
    distributed::MeshDevice& mesh,
    const Shape& shape,
    DataType dtype,
    Layout layout,
    bool sharded_axis0)
{
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::L1_MEMORY_CONFIG)),
        &mesh,
        sharded_axis0
            ? TensorTopology::create_sharded_tensor_topology(mesh.shape(), 0)
            : TensorTopology::create_fully_replicated_tensor_topology(mesh.shape()));
}

ttnn::Tensor alloc_dram_sharded0(
    distributed::MeshDevice& mesh,
    const Shape& shape,
    DataType dtype,
    Layout layout)
{
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::DRAM_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_sharded_tensor_topology(mesh.shape(), 0));
}

ttnn::Tensor alloc_dram_replicated(
    distributed::MeshDevice& mesh,
    const Shape& shape,
    DataType dtype,
    Layout layout)
{
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::DRAM_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_fully_replicated_tensor_topology(mesh.shape()));
}

void write_sharded_triple_blocking(
    distributed::MeshDevice& mesh,
    ttnn::Tensor& dst,
    const void* tp0_data,
    const void* tp1_data,
    const void* tp2_data)
{
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&dst.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_write_shards(
        borrowed,
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(const_cast<void*>(tp0_data)),
         distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(const_cast<void*>(tp1_data)),
         distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 2}}.host_data(const_cast<void*>(tp2_data))},
        true);
}

const std::array<std::array<uint16_t, 32>, 32>& tile_offset_lut() {
    static const auto lut = []() {
        std::array<std::array<uint16_t, 32>, 32> t{};
        for (int r = 0; r < 32; ++r) {
            for (int c = 0; c < 32; ++c) {
                t[size_t(r)][size_t(c)] = static_cast<uint16_t>(tensix_tile_offset(r, c));
            }
        }
        return t;
    }();
    return lut;
}

// Exact Blackhole P150A 8,448 B WHT128-HLUT4 Superblock Swizzler:
// Maps 4x4 Hlut4Tile32x32 subtiles -> [4096 B nib0 | 4096 B nib1 | 256 B scales_f16] matching dsv41_hlut4_{writer_b,compute}.cpp!
void swizzle_hlut4_superblock_4x4(const Hlut4Tile32x32* tp16[4][4], uint8_t* pg) noexcept {
    const auto& t_lut = tile_offset_lut();
    uint32_t* w_nib0 = reinterpret_cast<uint32_t*>(pg + 0u);
    uint32_t* w_nib1 = reinterpret_cast<uint32_t*>(pg + 4096u);
    uint16_t* sc_dst = reinterpret_cast<uint16_t*>(pg + 8192u);
    for (int ks = 0; ks < 4; ++ks) {
        for (int ns = 0; ns < 4; ++ns) {
            std::memcpy(sc_dst + (ks * 4 + ns) * 8, tp16[ks][ns]->scales_f16, 16u);
        }
    }
    for (int rk = 0; rk < 32; ++rk) {
        const auto& roff = t_lut[size_t(rk)];
        const int wi_k = rk >> 3;
        const int sh_k = 4 * (rk & 7);
        for (int cn = 0; cn < 32; ++cn) {
            const int w_idx = cn * 4 + wi_k;
            uint32_t nib0 = 0u, nib1 = 0u;
            for (int ks = 0; ks < 2; ++ks) {
                for (int ns = 0; ns < 4; ++ns) {
                    const uint32_t nb0 = (tp16[ks][ns]->q_nib4[w_idx] >> sh_k) & 0xFu;
                    const uint32_t nb1 = (tp16[ks + 2][ns]->q_nib4[w_idx] >> sh_k) & 0xFu;
                    nib0 |= (nb0 << (4u * uint32_t(ks * 4 + ns)));
                    nib1 |= (nb1 << (4u * uint32_t(ks * 4 + ns)));
                }
            }
            const uint32_t tidx = roff[size_t(cn)];
            w_nib0[tidx] = nib0;
            w_nib1[tidx] = nib1;
        }
    }
}

// Zero-pad exact TP3 sharding (I_shard = 768 = 6 superblocks/card, 0.00% padding) from full Hlut4Tile32x32!
void pack_hlut4_expert_tp3_zero_pad(
    const Hlut4Tile32x32* tiles,
    bool is_down,
    uint8_t* tp_dst[3]) noexcept
{
    const int kt_full = is_down ? 72 : 160;
    const int nt4 = is_down ? 40 : 6;
    const int kt4 = is_down ? 6  : 40;
    for (int tp = 0; tp < 3; ++tp) {
        uint8_t* dst = tp_dst[tp];
        for (int nb4 = 0; nb4 < nt4; ++nb4) {
            for (int kb4 = 0; kb4 < kt4; ++kb4) {
                const int nt_base = (is_down ? nb4 : (tp * 6 + nb4)) * 4;
                const int kt_base = (is_down ? (tp * 6 + kb4) : kb4) * 4;
                const Hlut4Tile32x32* tp16[4][4];
                for (int ks = 0; ks < 4; ++ks) {
                    for (int ns = 0; ns < 4; ++ns) {
                        tp16[ks][ns] = &tiles[size_t(nt_base + ns) * size_t(kt_full) + size_t(kt_base + ks)];
                    }
                }
                swizzle_hlut4_superblock_4x4(tp16, dst + size_t(nb4 * kt4 + kb4) * kPageBytes);
            }
        }
    }
}

inline void bf16_row_to_f32_avx2(const uint16_t* src_bf16, float* dst_f32) {
    for (uint32_t j = 0; j < DSV41_P150_H; j += 8u) {
        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_bf16 + j));
        const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
        _mm256_store_ps(dst_f32 + j, _mm256_castsi256_ps(u32));
    }
}

inline void f32_row_to_bf16_avx2(const float* src_f32, uint16_t* dst_bf16) {
    const __m256i v_7fff = _mm256_set1_epi32(0x00007FFFu);
    const __m256i v_one  = _mm256_set1_epi32(1);
    for (uint32_t j = 0; j < DSV41_P150_H; j += 16u) {
        const __m256i u0 = _mm256_castps_si256(_mm256_load_ps(src_f32 + j));
        const __m256i u1 = _mm256_castps_si256(_mm256_load_ps(src_f32 + j + 8u));
        const __m256i r0 = _mm256_srli_epi32(_mm256_add_epi32(u0, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u0, 16), v_one))), 16);
        const __m256i r1 = _mm256_srli_epi32(_mm256_add_epi32(u1, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u1, 16), v_one))), 16);
        const __m256i pk = _mm256_packus_epi32(r0, r1);
        const __m256i ord = _mm256_permute4x64_epi64(pk, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + j), ord);
    }
}

inline void rotate_row_avx2_to_bf16(
    const uint16_t* src_row,
    const uint64_t* signs_h,
    uint16_t* dst_bf16_row)
{
    alignas(32) float local_rot[DSV41_P150_H];
    bf16_row_to_f32_avx2(src_row, local_rot);
    for (int b = 0; b < 40; ++b) {
        avx2_wht128_block(local_rot + b * 128, &signs_h[b * 2]);
    }
    f32_row_to_bf16_avx2(local_rot, dst_bf16_row);
}

struct ResidentLayerBank {
    uint32_t layer = 0;
    std::string st_path;
    std::vector<uint64_t> signs_h;  // [80] uint64_t
    std::vector<uint64_t> signs_i;  // [36] uint64_t (12/card for I_shard = 768)
    std::array<uint16_t, DSV41_P150_NUM_EXPERTS> raw_eids{}; // local slot -> raw eid in layer_XX_hlut4.safetensors
    ttnn::Tensor gate_pages;        // DRAM sharded [3, 130*240, 2112] UINT32 (8,448 B/page)
    ttnn::Tensor up_pages;          // DRAM sharded [3, 130*240, 2112] UINT32
    ttnn::Tensor down_pages;        // DRAM sharded [3, N*240, page_words] UINT32
    ttnn::Tensor wht_q_i;           // DRAM sharded [3, 6, 128, 128] BFLOAT16 TILE (HLUT4 mode only)
    ttnn::Tensor u_layer_gu;        // DRAM replicated [1, 2, 5120, 32] BFLOAT16 TILE (E8-Int4 rank-24 w1/w3)
    ttnn::Tensor c_gu_tp;           // DRAM sharded    [3, N*2, 32, 768] BFLOAT16 TILE (E8-Int4 rank-24 w1/w3)
    ttnn::Tensor u_layer_down;      // DRAM replicated [1, 1, 32, 5120] BFLOAT16 TILE (E8-Int4 rank-24 w2)
    ttnn::Tensor c_down_tp;         // DRAM sharded    [3, N, 768, 32] BFLOAT16 TILE (E8-Int4 rank-24 w2)

    std::array<uint16_t, DSV41_P150_NUM_EXPERTS> hot_slot_for_eid = []() {
        std::array<uint16_t, DSV41_P150_NUM_EXPERTS> a{};
        a.fill(0xFFFFu);
        return a;
    }();
};

struct CoreWorkspace1 {
    static constexpr uint32_t kDecodeFastWeightSlots   = 64u;
    static constexpr uint32_t kDecodeL1PartialsMaxSlots = kP150DecodeL1PartialsMaxSlots;
    uint32_t m_tiles_ws    = kBatchSlots;
    uint32_t k_splits_up   = 18u;
    uint32_t k_splits_down = 2u;

    // Permanent fixed-address L1 decode control/activation/partials/output tensors (0 dynamic reallocs!)
    ttnn::Tensor x_tilized;             // DRAM replicated [1, 24, 32, 5120] BF16 TILE
    ttnn::Tensor x_decode_src;          // L1 replicated   [1, 1, 32, 5120] BF16 TILE (single-root x16 hub staging)
    ttnn::Tensor x_decode;              // L1 replicated   [1, 1, 32, 5120] BF16 TILE
    ttnn::Tensor slot_ids;              // L1 replicated   [1, 1, 1, 672] UINT16 ROW_MAJOR
    ttnn::Tensor weights_decode64;      // L1 replicated   [1, 64, 32, 32] FP32 TILE
    ttnn::Tensor weights_tiled;         // DRAM replicated [1, 640, 32, 32] FP32 TILE
    ttnn::Tensor gate_partials;         // DRAM sharded    [3, 18, 24*32, 768] FP32 TILE (prefill & slots > 12)
    ttnn::Tensor up_partials;           // DRAM sharded    [3, 18, 24*32, 768] FP32 TILE
    ttnn::Tensor gate_partials_l1;      // L1 sharded      [3, 18, 12*32, 768] FP32 TILE (zero-GDDR6 decode slots <= 12!)
    ttnn::Tensor up_partials_l1;        // L1 sharded      [3, 18, 12*32, 768] FP32 TILE
    ttnn::Tensor z_rot_bf16;            // L1 sharded      [3, 1, 24*32, 768] BF16 TILE
    ttnn::Tensor down_partials;         // aliases gate_partials!
    ttnn::Tensor down_partials_l1;      // aliases gate_partials_l1!
    ttnn::Tensor combined_f32;          // L1 sharded      [3, 1, 32, 5120] FP32 TILE (multi-batch >24 slots accum)
    ttnn::Tensor combined_bf16;         // L1 sharded      [3, 1, 32, 5120] BF16 TILE (fused final combine -> 0 typecast!)
    std::array<ttnn::Tensor, 1> finish_decode;
    std::shared_ptr<distributed::MeshBuffer> borrowed_finish_decode0;

    CoreWorkspace1(distributed::MeshDevice& mesh, uint32_t k_up, uint32_t k_dn, bool e8_mode)
        : k_splits_up(k_up),
          k_splits_down(k_dn),
          x_tilized(alloc_dram_replicated(mesh, Shape({1, kBatchSlots, 32u, 5120u}), DataType::BFLOAT16, Layout::TILE)),
          x_decode_src(alloc_l1(mesh, Shape({1, 1u, 32u, 5120u}), DataType::BFLOAT16, Layout::TILE, false)),
          x_decode(alloc_l1(mesh, Shape({1, 1u, 32u, 5120u}), DataType::BFLOAT16, Layout::TILE, false)),
          slot_ids(alloc_l1(mesh, Shape({1, 1, 1, kSlotIdsBytes / 2u}), DataType::UINT16, Layout::ROW_MAJOR, false)),
          weights_decode64(alloc_l1(mesh, Shape({1, kDecodeFastWeightSlots, 32u, 32u}), DataType::FLOAT32, Layout::TILE, false)),
          weights_tiled(alloc_dram_replicated(mesh, Shape({1, kMaxCompactSlots, 32u, 32u}), DataType::FLOAT32, Layout::TILE)),
          gate_partials(alloc_dram_sharded0(
              mesh,
              Shape({1, std::max<uint32_t>(e8_mode ? (k_up + 1u) : k_up,
                                           ((e8_mode ? (k_dn + 1u) : k_dn) * 160u + kNtTilesGu - 1u) / kNtTilesGu),
                     kBatchSlots * 32u, kP150Tp3InterShard}),
              DataType::FLOAT32, Layout::TILE)),
          up_partials(alloc_dram_sharded0(
              mesh,
              Shape({1, e8_mode ? (k_up + 1u) : k_up, kBatchSlots * 32u, kP150Tp3InterShard}),
              DataType::FLOAT32, Layout::TILE)),
          gate_partials_l1(alloc_l1(
              mesh,
              Shape({1, std::max<uint32_t>(e8_mode ? (k_up + 1u) : k_up,
                                           ((e8_mode ? (k_dn + 1u) : k_dn) * 160u + kNtTilesGu - 1u) / kNtTilesGu),
                     kDecodeL1PartialsMaxSlots * 32u, kP150Tp3InterShard}),
              DataType::FLOAT32, Layout::TILE, true)),
          up_partials_l1(alloc_l1(
              mesh,
              Shape({1, e8_mode ? (k_up + 1u) : k_up, kDecodeL1PartialsMaxSlots * 32u, kP150Tp3InterShard}),
              DataType::FLOAT32, Layout::TILE, true)),
          z_rot_bf16(alloc_l1(mesh, Shape({1, 1, kBatchSlots * 32u, kP150Tp3InterShard}), DataType::BFLOAT16, Layout::TILE, true)),
          down_partials(gate_partials),
          down_partials_l1(gate_partials_l1),
          combined_f32(alloc_l1(mesh, Shape({1, 1, 32u, 5120u}), DataType::FLOAT32, Layout::TILE, true)),
          combined_bf16(alloc_l1(mesh, Shape({1, 1, 32u, 5120u}), DataType::BFLOAT16, Layout::TILE, true))
    {
        const uint32_t k_up_req = e8_mode ? (k_up + 1u) : k_up;
        const uint32_t k_dn_req = e8_mode ? (k_dn + 1u) : k_dn;
        if (gate_partials.buffer()->size() < size_t(k_dn_req) * kBatchSlots * 160u * 4096ULL ||
            gate_partials.buffer()->size() < size_t(k_up_req) * kBatchSlots * kNtTilesGu * 4096ULL ||
            gate_partials_l1.buffer()->size() < size_t(k_dn_req) * kDecodeL1PartialsMaxSlots * 160u * 4096ULL) {
            throw std::runtime_error("gate_partials smaller than gate/down partials requirement");
        }
    }

    size_t l1_bytes_per_card() const {
        size_t bytes = combined_f32.buffer()->size() + combined_bf16.buffer()->size();
        if (x_decode_src.is_allocated() && x_decode_src.buffer() && x_decode_src.buffer()->is_l1()) bytes += x_decode_src.buffer()->size();
        if (x_decode.is_allocated() && x_decode.buffer() && x_decode.buffer()->is_l1()) bytes += x_decode.buffer()->size();
        if (slot_ids.is_allocated() && slot_ids.buffer() && slot_ids.buffer()->is_l1()) bytes += slot_ids.buffer()->size();
        if (weights_decode64.is_allocated() && weights_decode64.buffer() && weights_decode64.buffer()->is_l1()) bytes += weights_decode64.buffer()->size();
        if (gate_partials_l1.is_allocated() && gate_partials_l1.buffer() && gate_partials_l1.buffer()->is_l1()) bytes += gate_partials_l1.buffer()->size();
        if (up_partials_l1.is_allocated() && up_partials_l1.buffer() && up_partials_l1.buffer()->is_l1()) bytes += up_partials_l1.buffer()->size();
        if (z_rot_bf16.is_allocated() && z_rot_bf16.buffer() && z_rot_bf16.buffer()->is_l1()) bytes += z_rot_bf16.buffer()->size();
        for (const auto& t : finish_decode) {
            if (t.is_allocated() && t.buffer() && t.buffer()->is_l1()) bytes += t.buffer()->size();
        }
        return bytes;
    }
};

struct CompactPrefillArena {
    uint32_t max_rows = 512;
    ttnn::Tensor y_accum_f32;
    std::array<ttnn::Tensor, 2> finish_tensors;

    CompactPrefillArena(distributed::MeshDevice& mesh, uint32_t mrows)
        : max_rows(mrows),
          y_accum_f32(alloc_dram_sharded0(mesh, Shape({1, 1, mrows, 5120u}), DataType::FLOAT32, Layout::TILE))
    {}
};

// Exact 1:1 buckets for active counts 1..24 (zero wasted dummy slots on M=1/6/8 decode!),
// then tight coarse buckets up to 64 (all pre-captured at startup -> 0 mid-decode JIT stalls!).
static constexpr uint32_t kDecBuckets[] = {
    1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u,
    13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 24u,
    26u, 28u, 30u, 32u, 36u, 40u, 48u, 64u
};

uint32_t choose_decode_slot_bucket(uint32_t active) {
    for (uint32_t b : kDecBuckets) {
        if (active <= b) return b;
    }
    return std::min<uint32_t>(((active + kBatchSlots - 1u) / kBatchSlots) * kBatchSlots, kMaxCompactSlots);
}

uint32_t choose_compact_slot_bucket(uint32_t active, uint32_t mode) {
    if (mode == 1u) {
        static constexpr uint32_t kBuckets128[] = {24u, 48u, 72u, 96u, 120u, 144u, 192u, 240u};
        for (uint32_t b : kBuckets128) {
            if (active <= b) return b;
        }
    }
    const uint32_t step = (active <= 240u) ? 24u : 48u;
    const uint32_t rounded = ((active + step - 1u) / step) * step;
    return std::min<uint32_t>(std::max<uint32_t>(24u, rounded), kMaxCompactSlots);
}

}  // namespace

struct P150Dsv41Engine::Impl {
    std::string experts_hlut4_dir;
    std::string kernels_dir;
    std::string router_perm_path;
    bool enable_trace = true;
    bool x16_relay = true;
    bool use_ring_fabric = true;
    bool e8_rans4_mode = false;
    uint32_t expert_base = DSV41_P150_EXPERT_BASE;
    uint32_t num_experts = DSV41_P150_NUM_EXPERTS;
    bool decode_x_bcast = false;
    uint32_t bcast_decode_expected_addr = 0u;

    uint32_t page_bytes() const noexcept { return e8_rans4_mode ? kP150E8Int4PageBytes : kPageBytes; }
    uint32_t page_words() const noexcept { return e8_rans4_mode ? kP150E8Int4PageWords : kPageWords; }
    size_t expert_proj_bytes() const noexcept { return size_t(kSbPerProj) * size_t(page_bytes()); }
    uint64_t hot_shard_bytes() const noexcept { return e8_rans4_mode ? kP150E8HotShardBytes : kP150HotShardBytes; }
    uint32_t k_splits_up_eff() const noexcept { return e8_rans4_mode ? (ws1->k_splits_up + 1u) : ws1->k_splits_up; }
    uint32_t k_splits_down_eff() const noexcept { return e8_rans4_mode ? (ws1->k_splits_down + 1u) : ws1->k_splits_down; }

    // Optional router permutation [40, 384]: rank_to_raw[layer][canonical_rank] = raw_eid
    std::array<std::array<uint16_t, 384>, DSV41_P150_NUM_LAYERS> rank_to_raw{};

    std::shared_ptr<distributed::MeshDevice> mesh;
    distributed::MeshCoordinate x16_coord{0, 1};
    CoreCoord grid{0, 0};
    uint32_t total_cores = 0;
    uint32_t k_splits_up = 18u;
    uint32_t k_splits_down = 2u;
    uint32_t requested_hot_shards = kP150DefaultHotShards;

    std::unique_ptr<CoreWorkspace1> ws1;
    std::optional<ttnn::Tensor> x_rm_src;
    std::optional<ttnn::Tensor> x_rm_2048_src;
    std::optional<ttnn::Tensor> x_rm_4096_src;
    std::optional<ttnn::Tensor> x_rm_dst;
    std::optional<ttnn::Tensor> x_rm_2048;
    std::optional<ttnn::Tensor> x_rm_4096;
    std::optional<ttnn::Tensor> slot_meta_dst;
    std::optional<ttnn::Tensor> l1_slot_lut;
    std::optional<ttnn::Tensor> dummy_hot_l1;
    std::unique_ptr<CompactPrefillArena> arena128;
    std::unique_ptr<CompactPrefillArena> arena512;
    std::unique_ptr<CompactPrefillArena> arena2048;
    std::unique_ptr<CompactPrefillArena> arena4096;
    std::array<uint32_t, 3> bcast_expected_addrs{};
    uint32_t dirty_slot_u16 = kMaxCompactSlots;
    uint32_t dprof_calls = 0u;
    uint32_t dprof_prints = 0u;
    uint32_t dprof_slots = 0u;
    uint32_t dprof_sched = 0u;
    uint32_t dprof_traced = 0u;
    double   dprof_h2d_ms = 0.0;
    double   dprof_dev_ms = 0.0;
    double   dprof_wall_ms = 0.0;

    HostAvxPool avx_pool;
    LockedBuffer host_x_tilized{160u * 2048u};
    LockedBuffer host_x_rm{DSV41_P150_MAX_ROWS * 5120u * sizeof(uint16_t)};
    LockedBuffer host_slot_ids{kSlotIdsBytes};
    LockedBuffer host_slot_lut{DSV41_P150_NUM_LAYERS * 256u * sizeof(uint16_t)};
    LockedBuffer host_slot_meta{kMaxCompactSlots * 128u};
    LockedBuffer host_weights{kMaxCompactSlots * 4096u};
    LockedBuffer host_out_rm{DSV41_P150_MAX_ROWS * 5120u * sizeof(uint16_t)};

    std::array<std::optional<ResidentLayerBank>, DSV41_P150_NUM_LAYERS> layers;
    uint64_t loaded_mask = 0ULL;
    size_t pinned_hot_l1_bytes = 0;

    uint32_t num_hot_shards = 0;
    std::optional<ttnn::Tensor> hot_gate_l1;
    std::optional<ttnn::Tensor> hot_up_l1;
    std::optional<ttnn::Tensor> hot_down_l1;

    struct HotAssignment {
        uint16_t layer;
        uint16_t eid;
        bool operator==(const HotAssignment& o) const noexcept { return layer == o.layer && eid == o.eid; }
    };
    std::vector<HotAssignment> current_hot_assignments;
    std::array<std::array<uint64_t, DSV41_P150_NUM_EXPERTS>, DSV41_P150_NUM_LAYERS> decode_expert_hits{};
    std::array<std::array<uint64_t, DSV41_P150_NUM_EXPERTS>, DSV41_P150_NUM_LAYERS> prefill_expert_hits{};
    uint64_t decode_layer_calls = 0;
    uint64_t decode_total_p150_slots = 0;
    uint64_t decode_hot_l1_hits = 0;

    struct TraceSlot {
        std::optional<distributed::MeshTraceId> id;
        bool warmed = false;
        bool skipped = false;
    };
    std::map<std::pair<uint32_t, uint32_t>, TraceSlot> op_traces;
    std::array<TraceSlot, 5> reduce_traces;
    std::array<TraceSlot, 5> bcast_traces;
    uint32_t trace_region_bytes = 0;
    uint32_t dirty_mt0 = 0;
    bool programs_prewarmed = false;

    void load_router_perm() {
        for (uint32_t l = 0; l < DSV41_P150_NUM_LAYERS; ++l) {
            for (uint32_t r = 0; r < 384u; ++r) rank_to_raw[l][r] = uint16_t(r);
        }
        if (router_perm_path.empty()) return;
        std::string err;
        if (!load_router_perm_table(router_perm_path, rank_to_raw, &err)) {
            throw std::runtime_error("[P150_DSV41] " + err);
        }
        std::printf("[P150_DSV41] Loaded & bijection-verified router permutation: %s (40 x 384)\n",
                    router_perm_path.c_str());
        std::fflush(stdout);
    }

    tt::tt_fabric::Topology ccl_topology() const noexcept {
        return use_ring_fabric ? tt::tt_fabric::Topology::Ring : tt::tt_fabric::Topology::Linear;
    }

    void run_bcast_prefill_untraced() {
        auto k0 = x_rm_dst; (void)k0;
        x_rm_dst = ttnn::broadcast(*x_rm_src, x16_coord, std::nullopt,
                                   ttnn::DRAM_MEMORY_CONFIG, ccl_topology(), 1);
    }

    void run_bcast_prefill2048_untraced() {
        auto k0 = x_rm_2048; (void)k0;
        x_rm_2048 = ttnn::broadcast(*x_rm_2048_src, x16_coord, std::nullopt,
                                    ttnn::DRAM_MEMORY_CONFIG, ccl_topology(), 1);
    }

    void run_bcast_prefill4096_untraced() {
        auto k0 = x_rm_4096; (void)k0;
        x_rm_4096 = ttnn::broadcast(*x_rm_4096_src, x16_coord, std::nullopt,
                                    ttnn::DRAM_MEMORY_CONFIG, ccl_topology(), 1);
    }

    Impl(const std::string& exp_dir, const std::string& kdir, bool trace, const std::string& rperm,
         uint32_t hot_l1_shards, bool enable_x16_relay, bool enable_ring_fabric,
         bool enable_e8_rans4, uint32_t exp_base, uint32_t exp_cnt)
        : experts_hlut4_dir(exp_dir), kernels_dir(kdir), router_perm_path(rperm),
          enable_trace(trace), x16_relay(enable_x16_relay), use_ring_fabric(enable_ring_fabric),
          e8_rans4_mode(enable_e8_rans4), expert_base(exp_base),
          num_experts(std::clamp<uint32_t>(exp_cnt, 1u, DSV41_P150_NUM_EXPERTS))
    {
        decode_x_bcast = (std::getenv("DSV41_P150_X_BCAST") != nullptr &&
                          std::getenv("DSV41_P150_X_BCAST")[0] == '1');
        // Blackhole P150A ttnn-0.80.0rc6 idle_erisc IRAM (0x2a80 B) cannot hold cq_prefetch (0x41b8 B);
        // default to WORKER col dispatch (110 cores/card = 330 total) and gate ETH dispatch behind opt-in env.
        const bool enable_eth_dispatch =
            (std::getenv("DSV41_P150_ETH_DISPATCH") != nullptr &&
             std::getenv("DSV41_P150_ETH_DISPATCH")[0] == '1');
        if (e8_rans4_mode) {
            requested_hot_shards = std::clamp<uint32_t>(hot_l1_shards, kP150MinHotShards, kP150E8MaxHotL1Shards);
            if (!enable_eth_dispatch && !p150_e8_hot_shards_fit(requested_hot_shards)) {
                throw std::runtime_error("P150 E8-Int4 hot-shard request exceeds exact per-Tensix L1 byte budget");
            }
        } else {
            requested_hot_shards = std::clamp<uint32_t>(hot_l1_shards, kP150MinHotShards, kP150MaxHotL1Shards);
            if (!enable_eth_dispatch && !p150_hot_shards_fit(requested_hot_shards)) {
                throw std::runtime_error("P150 hot-shard request exceeds exact per-Tensix L1 byte budget");
            }
        }
        load_router_perm();
        check_no_existing_p150_owner();

        // Ensure TT_MESH_GRAPH_DESC_PATH points to the matching 1x3 mesh descriptor (RING vs LINEAR)
        if (std::getenv("TT_MESH_GRAPH_DESC_PATH") == nullptr) {
            const std::filesystem::path kd(kernels_dir);
            const char* desc_name = use_ring_fabric
                ? "p150_x3_mesh_graph_descriptor.textproto"
                : "p150_x3_mesh_graph_descriptor_linear.textproto";
            const auto desc = kd.parent_path().parent_path() / "config" / desc_name;
            if (std::filesystem::is_regular_file(desc)) {
                ::setenv("TT_MESH_GRAPH_DESC_PATH", desc.c_str(), 0);
            }
        }

        const auto sysfs_map = discover_p150_sysfs_topology();
        ttnn::CONFIG.set<"throw_exception_on_fallback">(true);
        tt::tt_fabric::SetFabricConfig(use_ring_fabric
            ? tt::tt_fabric::FabricConfig::FABRIC_1D_RING
            : tt::tt_fabric::FabricConfig::FABRIC_1D);
        const auto dispatch = enable_eth_dispatch
            ? tt::tt_metal::DispatchCoreConfig{tt::tt_metal::DispatchCoreType::ETH}
            : ttnn::device::create_cluster_aware_dispatch_config();
        trace_region_bytes = enable_trace ? (e8_rans4_mode ? (256u << 20) : (1536u << 20)) : 0u;
        // Pass empty device_ids so SystemMesh binds physical linear ETH order [42:00.0 <-> 01:00.0 <-> 41:00.0]
        mesh = ttnn::distributed::open_mesh_device(
            ttnn::MeshShape{1, 3}, kP150L1SmallSizeBytes, trace_region_bytes, 1, dispatch, std::nullopt, {});

        std::vector<int> actual_col_ids;
        for (uint32_t col = 0u; col < kTpCards; ++col) {
            actual_col_ids.push_back(int(mesh->get_device(0u, col)->id()));
        }
        const uint32_t best_col = detect_x16_mesh_col(actual_col_ids, sysfs_map);
        x16_coord = distributed::MeshCoordinate{0, best_col};
        std::printf("[P150_DSV41] 1x3 Mesh columns chip_ids=[%d,%d,%d] -> single-root x16_coord={0,%u} (chip=%d, dispatch=%s)\n",
                    actual_col_ids[0], actual_col_ids[1], actual_col_ids[2],
                    best_col, actual_col_ids[best_col], enable_eth_dispatch ? "ETH" : "WORKER");

        grid = mesh->compute_with_storage_grid_size();
        total_cores = uint32_t(grid.x * grid.y);
        if (enable_eth_dispatch && total_cores < 120u) {
            throw std::runtime_error("Blackhole P150A ETH dispatch compute grid < 120 cores/card: " + std::to_string(total_cores));
        }
        if (total_cores < 96u) {
            throw std::runtime_error("Blackhole P150A compute grid too small for 1x3 TP3: " + std::to_string(total_cores));
        }
        k_splits_up   = (total_cores >= 120u) ? 20u : ((total_cores >= 108u) ? 18u : 16u);
        k_splits_down = (total_cores >= 120u) ? 3u : 2u;

        ws1 = std::make_unique<CoreWorkspace1>(*mesh, k_splits_up, k_splits_down, e8_rans4_mode);
        x_rm_src      = alloc_dram_replicated(*mesh, Shape({1, 1, 512u, 5120u}), DataType::BFLOAT16, Layout::TILE);
        x_rm_2048_src = alloc_dram_replicated(*mesh, Shape({1, 1, 2048u, 5120u}), DataType::BFLOAT16, Layout::TILE);
        x_rm_4096_src = alloc_dram_replicated(*mesh, Shape({1, 1, 4096u, 5120u}), DataType::BFLOAT16, Layout::TILE);
        slot_meta_dst = alloc_dram_replicated(*mesh, Shape({1, 1, kMaxCompactSlots, 32u}), DataType::UINT32, Layout::ROW_MAJOR);
        l1_slot_lut   = alloc_l1(*mesh, Shape({1, DSV41_P150_NUM_LAYERS, 256u}), DataType::UINT16, Layout::ROW_MAJOR, false);
        dummy_hot_l1  = alloc_dram_sharded0(*mesh, Shape({1, 1u, page_words()}), DataType::UINT32, Layout::ROW_MAJOR);

        arena128  = std::make_unique<CompactPrefillArena>(*mesh, 128u);
        arena512  = std::make_unique<CompactPrefillArena>(*mesh, 512u);
        arena2048 = std::make_unique<CompactPrefillArena>(*mesh, 2048u);
        arena4096 = std::make_unique<CompactPrefillArena>(*mesh, 4096u);

        // Allocate static L1 Hot-Expert Shard Arena while guaranteeing full CB headroom!
        // On 120-core ETH dispatch, uniform num_sb=2 cuts peak E8 CBs from 301 KiB -> 235 KiB (256 KiB guard).
        const uint32_t guard_kb = e8_rans4_mode ? ((total_cores >= 120u) ? 256u : 304u) : 288u;
        for (uint32_t k_try = requested_hot_shards; k_try >= 1u; --k_try) {
            const uint32_t guard_pages = (total_cores * guard_kb * 1024u) / 4096u;
            try {
                auto hg = alloc_l1(*mesh, Shape({1, k_try * kSbPerProj, page_words()}), DataType::UINT32, Layout::ROW_MAJOR, true);
                auto hu = alloc_l1(*mesh, Shape({1, k_try * kSbPerProj, page_words()}), DataType::UINT32, Layout::ROW_MAJOR, true);
                auto hd = alloc_l1(*mesh, Shape({1, k_try * kSbPerProj, page_words()}), DataType::UINT32, Layout::ROW_MAJOR, true);
                auto cb_guard = alloc_l1(*mesh, Shape({1, guard_pages, 1024u}), DataType::UINT32, Layout::ROW_MAJOR, true);
                (void)cb_guard;
                hot_gate_l1 = std::move(hg);
                hot_up_l1   = std::move(hu);
                hot_down_l1 = std::move(hd);
                num_hot_shards = k_try;
                pinned_hot_l1_bytes = hot_gate_l1->buffer()->size() +
                                      hot_up_l1->buffer()->size() +
                                      hot_down_l1->buffer()->size();
                break;
            } catch (...) {
                hot_gate_l1.reset();
                hot_up_l1.reset();
                hot_down_l1.reset();
            }
        }

        std::memset(host_slot_lut.ptr, 0xFF, host_slot_lut.size);
        const distributed::MeshCoordinateRange init_devs(mesh->shape());
        auto& cq = mesh->mesh_command_queue();
        cq.enqueue_write_shard_to_sub_grid(
            l1_slot_lut->mesh_buffer(), host_slot_lut.ptr, init_devs, false, BufferRegion(0, host_slot_lut.size));

        auto run_red_decode = [&]() {
            auto keep = ws1->finish_decode; (void)keep;
            ws1->finish_decode[0] = ttnn::all_reduce(
                ws1->combined_bf16, 1, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ccl_topology());
        };
        auto run_red_arena = [&](CompactPrefillArena& ar) {
            auto keep = ar.finish_tensors; (void)keep;
            const auto& mem_cfg = (ar.max_rows <= 128u) ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
            ar.finish_tensors[0] = ttnn::typecast(ar.y_accum_f32, DataType::BFLOAT16, mem_cfg);
            ar.finish_tensors[1] = ttnn::all_reduce(
                ar.finish_tensors[0], 1, std::nullopt, mem_cfg, std::nullopt, ccl_topology());
        };

        if (decode_x_bcast) {
            ws1->x_decode = ttnn::broadcast(ws1->x_decode_src, x16_coord, std::nullopt,
                                            ttnn::L1_MEMORY_CONFIG, ccl_topology(), 1);
            bcast_decode_expected_addr = ws1->x_decode.buffer()->address();
        }
        run_bcast_prefill_untraced();
        run_bcast_prefill2048_untraced();
        run_bcast_prefill4096_untraced();
        bcast_expected_addrs = {
            x_rm_dst->buffer()->address(),
            x_rm_2048->buffer()->address(),
            x_rm_4096->buffer()->address()
        };

        run_red_decode();
        ws1->borrowed_finish_decode0 = std::shared_ptr<distributed::MeshBuffer>(
            const_cast<distributed::MeshBuffer*>(&ws1->finish_decode[0].mesh_buffer()), [](auto*) {});
        run_red_arena(*arena128);
        run_red_arena(*arena512);
        run_red_arena(*arena2048);
        run_red_arena(*arena4096);
        cq.finish();

        p150_l1_geometry_report(e8_rans4_mode);
        std::printf("[P150_DSV41] Opened 1x3 Blackhole P150A Mesh (dispatch=%s, grid=%ux%u=%u cores [%u total], "
                    "k_up=%u [%u cores], k_dn=%u [%u cores], %s TP3 %s+FP32acc, "
                    "hot_shards=%u/card [%.2f MiB/card, %.2f MiB agg L1], x16_coord={0,%u}, total_L1/card=%.2f MiB, trace=%d)\n",
                    enable_eth_dispatch ? "ETH" : "WORKER",
                    unsigned(grid.x), unsigned(grid.y), total_cores, total_cores * kTpCards,
                    k_splits_up, k_splits_up * kNt4Gu,
                    k_splits_down, k_splits_down * 40u,
                    use_ring_fabric ? "FABRIC_1D_RING" : "FABRIC_1D",
                    e8_rans4_mode ? "E8-Int4+Rank24 HiFi3" : "HLUT4 HiFi2",
                    num_hot_shards,
                    double(pinned_hot_l1_bytes) / 1048576.0,
                    double(pinned_hot_l1_bytes * kTpCards) / 1048576.0,
                    unsigned(x16_coord[1]),
                    double(workspace_l1_bytes_per_card()) / 1048576.0,
                    int(enable_trace));
        std::fflush(stdout);
    }

    ~Impl() {
        if (mesh) {
            mesh->mesh_command_queue().finish();
            for (auto& [k, tr] : op_traces) if (tr.id) mesh->release_mesh_trace(*tr.id);
            for (auto& tr : reduce_traces)  if (tr.id) mesh->release_mesh_trace(*tr.id);
            for (auto& tr : bcast_traces)   if (tr.id) mesh->release_mesh_trace(*tr.id);
            hot_down_l1.reset();
            hot_up_l1.reset();
            hot_gate_l1.reset();
            arena4096.reset();
            arena2048.reset();
            arena512.reset();
            arena128.reset();
            dummy_hot_l1.reset();
            l1_slot_lut.reset();
            slot_meta_dst.reset();
            x_rm_4096.reset();
            x_rm_4096_src.reset();
            x_rm_2048.reset();
            x_rm_2048_src.reset();
            x_rm_dst.reset();
            x_rm_src.reset();
            ws1.reset();
            for (auto& l : layers) l.reset();
            mesh->mesh_command_queue().finish();
            ttnn::distributed::close_mesh_device(mesh);
        }
    }

    size_t workspace_l1_bytes_per_card() const {
        return ws1->l1_bytes_per_card() + l1_slot_lut->buffer()->size() + pinned_hot_l1_bytes;
    }

    CoreCoord core_at(uint32_t idx) const {
        return CoreCoord{idx % grid.x, idx / grid.x};
    }

    bool is_hot_expert(const ResidentLayerBank& bank, uint16_t eid) const noexcept {
        return eid < num_experts && bank.hot_slot_for_eid[eid] != 0xFFFFu;
    }

    void write_layer_desc_to_slot_ids(const ResidentLayerBank& bank) {
        auto* ldesc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(host_slot_ids.ptr) + (kSlotIdsBytes - 64u));
        ldesc[0] = bank.gate_pages.buffer()->address();
        ldesc[1] = bank.up_pages.buffer()->address();
        ldesc[2] = bank.down_pages.buffer()->address();
        ldesc[3] = 0u;
        ldesc[4] = (!e8_rans4_mode && bank.wht_q_i.is_allocated()) ? bank.wht_q_i.buffer()->address() : 0u;
        ldesc[5] = hot_gate_l1.has_value() ? hot_gate_l1->buffer()->address() : dummy_hot_l1->buffer()->address();
        ldesc[6] = hot_up_l1.has_value()   ? hot_up_l1->buffer()->address()   : dummy_hot_l1->buffer()->address();
        ldesc[7] = hot_down_l1.has_value() ? hot_down_l1->buffer()->address() : dummy_hot_l1->buffer()->address();
        ldesc[8] = l1_slot_lut->buffer()->address();
        ldesc[9] = bank.layer;
        if (e8_rans4_mode) {
            ldesc[10] = bank.u_layer_gu.is_allocated()   ? bank.u_layer_gu.buffer()->address()   : 0u;
            ldesc[11] = bank.c_gu_tp.is_allocated()      ? bank.c_gu_tp.buffer()->address()      : 0u;
            ldesc[12] = bank.u_layer_down.is_allocated() ? bank.u_layer_down.buffer()->address() : 0u;
            ldesc[13] = bank.c_down_tp.is_allocated()    ? bank.c_down_tp.buffer()->address()    : 0u;
            ldesc[14] = 0u;
            ldesc[15] = 0u;
        } else {
            for (uint32_t k = 10u; k < 16u; ++k) ldesc[k] = 0u;
        }
    }

    void apply_hot_assignments(const std::vector<HotAssignment>& requested) {
        if (num_hot_shards == 0u || !hot_gate_l1.has_value() || !l1_slot_lut.has_value()) return;

        std::vector<HotAssignment> valid;
        valid.reserve(num_hot_shards);
        for (const auto& a : requested) {
            if (valid.size() >= num_hot_shards) break;
            if (a.layer >= DSV41_P150_NUM_LAYERS || a.eid >= num_experts) continue;
            if (!layers[a.layer].has_value()) continue;
            bool dup = false;
            for (const auto& v : valid) if (v == a) { dup = true; break; }
            if (!dup) valid.push_back(a);
        }
        if (valid.empty() || valid == current_hot_assignments) return;

        const size_t ep_bytes = expert_proj_bytes();
        const size_t arena_bytes = size_t(num_hot_shards) * ep_bytes;
        std::array<std::vector<uint8_t>, 3> stage_g, stage_u, stage_d;
        for (int tp = 0; tp < 3; ++tp) {
            stage_g[size_t(tp)].assign(arena_bytes, 0u);
            stage_u[size_t(tp)].assign(arena_bytes, 0u);
            stage_d[size_t(tp)].assign(arena_bytes, 0u);
        }

        // Swizzle strictly the selected hot experts straight from their layer safetensors files!
        std::map<uint16_t, std::unique_ptr<SafetensorsMmap>> open_files;
        if (e8_rans4_mode) {
            std::map<uint16_t, std::array<E8Rans4ProjView, 3>> e8_views;
            const auto& t_lut = tile_offset_lut();
            E8Int4Scratch sc;
            for (size_t k = 0; k < valid.size(); ++k) {
                const uint16_t l = valid[k].layer;
                const auto& bank = *layers[l];
                auto& st_ptr = open_files[l];
                if (!st_ptr) {
                    st_ptr = std::make_unique<SafetensorsMmap>(bank.st_path);
                    e8_views[l] = {open_e8_proj_view(*st_ptr, "w1"),
                                   open_e8_proj_view(*st_ptr, "w3"),
                                   open_e8_proj_view(*st_ptr, "w2")};
                }
                const uint32_t raw_eid = bank.raw_eids[valid[k].eid];
                uint8_t* dst_g[3] = {stage_g[0].data() + k * ep_bytes, stage_g[1].data() + k * ep_bytes, stage_g[2].data() + k * ep_bytes};
                uint8_t* dst_u[3] = {stage_u[0].data() + k * ep_bytes, stage_u[1].data() + k * ep_bytes, stage_u[2].data() + k * ep_bytes};
                uint8_t* dst_d[3] = {stage_d[0].data() + k * ep_bytes, stage_d[1].data() + k * ep_bytes, stage_d[2].data() + k * ep_bytes};
                pack_e8_expert_tp3_int4(e8_views[l][0], raw_eid, false, dst_g, t_lut, sc);
                pack_e8_expert_tp3_int4(e8_views[l][1], raw_eid, false, dst_u, t_lut, sc);
                pack_e8_expert_tp3_int4(e8_views[l][2], raw_eid, true,  dst_d, t_lut, sc);
            }
        } else {
            for (size_t k = 0; k < valid.size(); ++k) {
                const uint16_t l = valid[k].layer;
                const auto& bank = *layers[l];
                auto& st_ptr = open_files[l];
                if (!st_ptr) st_ptr = std::make_unique<SafetensorsMmap>(bank.st_path);
                const uint64_t raw_eid = bank.raw_eids[valid[k].eid];
                const auto hl = inspect_hlut4_layer(*st_ptr, int(l), false);
                const auto* w1_all = reinterpret_cast<const Hlut4Tile32x32*>(hl.w1_ptr);
                const auto* w3_all = reinterpret_cast<const Hlut4Tile32x32*>(hl.w3_ptr);
                const auto* w2_all = reinterpret_cast<const Hlut4Tile32x32*>(hl.w2_ptr);
                uint8_t* dst_g[3] = {stage_g[0].data() + k * ep_bytes, stage_g[1].data() + k * ep_bytes, stage_g[2].data() + k * ep_bytes};
                uint8_t* dst_u[3] = {stage_u[0].data() + k * ep_bytes, stage_u[1].data() + k * ep_bytes, stage_u[2].data() + k * ep_bytes};
                uint8_t* dst_d[3] = {stage_d[0].data() + k * ep_bytes, stage_d[1].data() + k * ep_bytes, stage_d[2].data() + k * ep_bytes};
                pack_hlut4_expert_tp3_zero_pad(w1_all + raw_eid * kDsv41Hlut4TilesPerProjFull, false, dst_g);
                pack_hlut4_expert_tp3_zero_pad(w3_all + raw_eid * kDsv41Hlut4TilesPerProjFull, false, dst_u);
                pack_hlut4_expert_tp3_zero_pad(w2_all + raw_eid * kDsv41Hlut4TilesPerProjFull, true,  dst_d);
            }
        }

        mesh->mesh_command_queue().finish();
        write_sharded_triple_blocking(*mesh, *hot_gate_l1, stage_g[0].data(), stage_g[1].data(), stage_g[2].data());
        write_sharded_triple_blocking(*mesh, *hot_up_l1,   stage_u[0].data(), stage_u[1].data(), stage_u[2].data());
        write_sharded_triple_blocking(*mesh, *hot_down_l1, stage_d[0].data(), stage_d[1].data(), stage_d[2].data());

        for (auto& l_opt : layers) if (l_opt.has_value()) l_opt->hot_slot_for_eid.fill(0xFFFFu);
        std::memset(host_slot_lut.ptr, 0xFF, host_slot_lut.size);
        auto* lut_u16 = static_cast<uint16_t*>(host_slot_lut.ptr);
        for (size_t k = 0; k < valid.size(); ++k) {
            const uint16_t l = valid[k].layer;
            const uint16_t e = valid[k].eid;
            layers[l]->hot_slot_for_eid[e] = static_cast<uint16_t>(k);
            lut_u16[size_t(l) * 256u + size_t(e)] = static_cast<uint16_t>(k);
        }
        const distributed::MeshCoordinateRange all_devs(mesh->shape());
        mesh->mesh_command_queue().enqueue_write_shard_to_sub_grid(
            l1_slot_lut->mesh_buffer(), host_slot_lut.ptr, all_devs, true, BufferRegion(0, host_slot_lut.size));
        current_hot_assignments = valid;

        std::printf("[P150_HOT_L1] Pinned %zu/%u hot TP3 %s shards/card (%.2f MiB agg L1)\n",
                    valid.size(), num_hot_shards,
                    e8_rans4_mode ? "E8-Int4+Rank24" : "WHT128-HLUT4",
                    double(valid.size() * hot_shard_bytes() * kTpCards) / 1048576.0);
        std::fflush(stdout);
    }

    void seed_initial_hot_experts() {
        if (num_hot_shards == 0u) return;
        std::vector<HotAssignment> seed;
        for (uint32_t l = 20u; l < DSV41_P150_NUM_LAYERS && seed.size() < num_hot_shards; ++l) {
            if (layers[l].has_value()) seed.push_back(HotAssignment{uint16_t(l), 0u});
        }
        for (uint32_t l = 0u; l < 20u && seed.size() < num_hot_shards; ++l) {
            if (layers[l].has_value()) seed.push_back(HotAssignment{uint16_t(l), 0u});
        }
        apply_hot_assignments(seed);
    }

    void capture_reduce_traces_once() {
        if (!enable_trace || reduce_traces[0].id.has_value()) return;
        TraceStorageContextGuard trace_alloc_guard;
        auto& cq = mesh->mesh_command_queue();
        cq.finish();
        {
            x_rm_dst = std::nullopt;
            cq.finish();
            const auto tid = mesh->begin_mesh_trace(cq);
            x_rm_dst = ttnn::broadcast(*x_rm_src, x16_coord, std::nullopt,
                                       ttnn::DRAM_MEMORY_CONFIG, ccl_topology(), 1);
            mesh->end_mesh_trace(cq, tid);
            bcast_traces[2].id = tid; bcast_traces[2].warmed = true;
        }
        {
            x_rm_2048 = std::nullopt;
            cq.finish();
            const auto tid = mesh->begin_mesh_trace(cq);
            x_rm_2048 = ttnn::broadcast(*x_rm_2048_src, x16_coord, std::nullopt,
                                        ttnn::DRAM_MEMORY_CONFIG, ccl_topology(), 1);
            mesh->end_mesh_trace(cq, tid);
            bcast_traces[3].id = tid; bcast_traces[3].warmed = true;
        }
        {
            x_rm_4096 = std::nullopt;
            cq.finish();
            const auto tid = mesh->begin_mesh_trace(cq);
            x_rm_4096 = ttnn::broadcast(*x_rm_4096_src, x16_coord, std::nullopt,
                                        ttnn::DRAM_MEMORY_CONFIG, ccl_topology(), 1);
            mesh->end_mesh_trace(cq, tid);
            bcast_traces[4].id = tid; bcast_traces[4].warmed = true;
        }
        const std::array<uint32_t, 3> cur_addrs = {
            x_rm_dst->buffer()->address(),
            x_rm_2048->buffer()->address(),
            x_rm_4096->buffer()->address()
        };
        if (cur_addrs != bcast_expected_addrs) {
            throw std::runtime_error("P150 bcast_traces buffer address drift detected during trace capture!");
        }
        if (decode_x_bcast) {
            ws1->x_decode = ttnn::Tensor();
            cq.finish();
            const auto tid = mesh->begin_mesh_trace(cq);
            ws1->x_decode = ttnn::broadcast(ws1->x_decode_src, x16_coord, std::nullopt,
                                            ttnn::L1_MEMORY_CONFIG, ccl_topology(), 1);
            mesh->end_mesh_trace(cq, tid);
            bcast_traces[0].id = tid; bcast_traces[0].warmed = true;
            if (ws1->x_decode.buffer()->address() != bcast_decode_expected_addr) {
                throw std::runtime_error("P150 x_decode L1 broadcast address drift detected!");
            }
        }
        {
            for (auto& t : ws1->finish_decode) t = ttnn::Tensor();
            cq.finish();
            const auto tid = mesh->begin_mesh_trace(cq);
            ws1->finish_decode[0] = ttnn::all_reduce(
                ws1->combined_bf16, 1, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ccl_topology());
            mesh->end_mesh_trace(cq, tid);
            reduce_traces[0].id = tid; reduce_traces[0].warmed = true;
            ws1->borrowed_finish_decode0 = std::shared_ptr<distributed::MeshBuffer>(
                const_cast<distributed::MeshBuffer*>(&ws1->finish_decode[0].mesh_buffer()), [](auto*) {});
        }
        auto cap_arena = [&](CompactPrefillArena& ar, TraceSlot& slot) {
            for (auto& t : ar.finish_tensors) t = ttnn::Tensor();
            cq.finish();
            const auto& mem_cfg = (ar.max_rows <= 128u) ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
            const auto tid = mesh->begin_mesh_trace(cq);
            ar.finish_tensors[0] = ttnn::typecast(ar.y_accum_f32, DataType::BFLOAT16, mem_cfg);
            ar.finish_tensors[1] = ttnn::all_reduce(
                ar.finish_tensors[0], 1, std::nullopt, mem_cfg, std::nullopt, ccl_topology());
            mesh->end_mesh_trace(cq, tid);
            slot.id = tid; slot.warmed = true;
        };
        cap_arena(*arena128, reduce_traces[1]);
        cap_arena(*arena512, reduce_traces[2]);
        cap_arena(*arena2048, reduce_traces[3]);
        cap_arena(*arena4096, reduce_traces[4]);

        // Pre-capture ALL 1:1 decode slot MeshTrace buckets (1..24, 26..64) at startup before any prefill
        // so live decode hits 100% pre-captured MeshTrace replay with 0 mid-decode JIT/trace stalls!
        // Buckets <= 12 run 100% in Tensix L1 SRAM partials (zero GDDR6 activation/partial roundtrips!)
        // and final combine batch packs directly to BF16 combined_bf16 (0 typecast, 0 untilize!).
        const ResidentLayerBank* ref_bank = nullptr;
        for (const auto& l_opt : layers) {
            if (l_opt.has_value()) { ref_bank = &(*l_opt); break; }
        }
        if (ref_bank != nullptr) {
            uint32_t dec_captured = 0u;
            for (uint32_t bkt : kDecBuckets) {
                const uint64_t est_b = uint64_t((bkt + kBatchSlots - 1u) / kBatchSlots) * 131072ULL + (2ULL << 20);
                if (uint64_t(mesh->get_trace_buffers_size()) + est_b + (16ULL << 20) > uint64_t(trace_region_bytes)) break;
                const bool use_l1_p = (bkt <= CoreWorkspace1::kDecodeL1PartialsMaxSlots);
                auto run_bkt = [&]() {
                    for (uint32_t s = 0u; s < bkt; s += kBatchSlots) {
                        const uint32_t bcnt = std::min<uint32_t>(kBatchSlots, bkt - s);
                        const bool out_bf16 = (s + bcnt >= bkt);
                        enqueue_hlut4_projection(*ref_bank, ws1->x_decode, ref_bank->gate_pages,
                                                 use_l1_p ? ws1->up_partials_l1 : ws1->up_partials,
                                                 s, bcnt, 0u, 3u, use_l1_p);
                        if (e8_rans4_mode) enqueue_e8_lowrank_gu(*ref_bank, ws1->x_decode, s, bcnt, 0u, use_l1_p);
                        enqueue_swiglu_wht128(*ref_bank, bcnt, use_l1_p);
                        enqueue_hlut4_projection(*ref_bank, ws1->z_rot_bf16, ref_bank->down_pages,
                                                 use_l1_p ? ws1->down_partials_l1 : ws1->down_partials,
                                                 s, bcnt, kNtTilesGu, 2u, use_l1_p);
                        if (e8_rans4_mode) enqueue_e8_lowrank_down(*ref_bank, s, bcnt, use_l1_p);
                        enqueue_ksplit_combine_decode(s, bcnt, true, out_bf16, use_l1_p);
                    }
                };
                run_bkt();
                cq.finish();
                const auto tid = mesh->begin_mesh_trace(cq);
                run_bkt();
                mesh->end_mesh_trace(cq, tid);
                auto& slot = op_traces[std::make_pair(0u, bkt)];
                slot.warmed = true;
                slot.id = tid;
                ++dec_captured;
            }
            std::printf("[P150_DSV41] Pre-captured %u/%u decode MeshTraces (L1-partials<=%u, fused-BF16, x_bcast=%d, trace_used=%.1f/%.1f MiB)\n",
                        dec_captured, unsigned(sizeof(kDecBuckets) / sizeof(kDecBuckets[0])),
                        CoreWorkspace1::kDecodeL1PartialsMaxSlots, int(decode_x_bcast),
                        double(mesh->get_trace_buffers_size()) / 1048576.0,
                        double(trace_region_bytes) / 1048576.0);
            std::fflush(stdout);
        }
        cq.finish();
    }

    void prewarm_all_kernels_untraced(const ResidentLayerBank& bank) {
        if (programs_prewarmed) return;
        programs_prewarmed = true;

        auto* slot_u16 = static_cast<uint16_t*>(host_slot_ids.ptr);
        for (uint32_t i = 0; i < kMaxCompactSlots; ++i) slot_u16[i] = (i == 0u) ? 0u : 0xFFFFu;
        write_layer_desc_to_slot_ids(bank);
        dirty_slot_u16 = 1u;
        std::memset(host_slot_meta.ptr, 0, kMaxCompactSlots * 128u);
        std::memset(host_weights.ptr, 0, kBatchSlots * 4096u);
        std::memset(host_x_tilized.ptr, 0, 160u * 2048u);

        auto& cq = mesh->mesh_command_queue();
        const distributed::MeshCoordinateRange all_devs(mesh->shape());
        cq.enqueue_write_shard_to_sub_grid(ws1->slot_ids.mesh_buffer(), host_slot_ids.ptr, all_devs, false, BufferRegion(0, kSlotIdsBytes));
        cq.enqueue_write_shard_to_sub_grid(slot_meta_dst->mesh_buffer(), host_slot_meta.ptr, all_devs, false, BufferRegion(0, kBatchSlots * 128u));
        cq.enqueue_write_shard_to_sub_grid(ws1->weights_decode64.mesh_buffer(), host_weights.ptr, all_devs, false, BufferRegion(0, kBatchSlots * 4096u));
        cq.enqueue_write_shard_to_sub_grid(ws1->weights_tiled.mesh_buffer(), host_weights.ptr, all_devs, false, BufferRegion(0, kBatchSlots * 4096u));
        cq.enqueue_write_shard_to_sub_grid(ws1->x_decode_src.mesh_buffer(), host_x_tilized.ptr, all_devs, false, BufferRegion(0, 160u * 2048u));
        cq.enqueue_write_shard_to_sub_grid(ws1->x_decode.mesh_buffer(), host_x_tilized.ptr, all_devs, false, BufferRegion(0, 160u * 2048u));
        cq.enqueue_write_shard_to_sub_grid(ws1->x_tilized.mesh_buffer(), host_x_tilized.ptr, all_devs, false, BufferRegion(0, 160u * 2048u));

        // Prewarm core TRISC programs once across L1-partials decode, DRAM-partials decode, and compact prefill
        enqueue_hlut4_projection(bank, ws1->x_decode, bank.gate_pages, ws1->up_partials_l1, 0u, 2u, 0u, 3u, true);
        if (e8_rans4_mode) enqueue_e8_lowrank_gu(bank, ws1->x_decode, 0u, 2u, 0u, true);
        enqueue_swiglu_wht128(bank, 2u, true);
        enqueue_hlut4_projection(bank, ws1->z_rot_bf16, bank.down_pages, ws1->down_partials_l1, 0u, 2u, kNtTilesGu, 2u, true);
        if (e8_rans4_mode) enqueue_e8_lowrank_down(bank, 0u, 2u, true);
        enqueue_ksplit_combine_decode(0u, 2u, true, true, true);
        enqueue_hlut4_projection(bank, ws1->x_decode, bank.gate_pages, ws1->up_partials, 0u, 2u, 0u, 3u, false);
        if (e8_rans4_mode) enqueue_e8_lowrank_gu(bank, ws1->x_decode, 0u, 2u, 0u, false);
        enqueue_swiglu_wht128(bank, 2u, false);
        enqueue_hlut4_projection(bank, ws1->z_rot_bf16, bank.down_pages, ws1->down_partials, 0u, 2u, kNtTilesGu, 2u, false);
        if (e8_rans4_mode) enqueue_e8_lowrank_down(bank, 0u, 2u, false);
        enqueue_ksplit_combine_decode(0u, 2u, true, false, false);
        enqueue_ksplit_combine_decode(0u, 2u, true, true, false);
        enqueue_zero_pages(arena128->y_accum_f32, 128u * 5u);
        enqueue_compact_gather_tilize(*x_rm_dst, 0u, kBatchSlots);
        enqueue_hlut4_projection(bank, ws1->x_tilized, bank.gate_pages, ws1->up_partials, 0u, kBatchSlots, 160u, 3u, false);
        if (e8_rans4_mode) enqueue_e8_lowrank_gu(bank, ws1->x_tilized, 0u, kBatchSlots, 160u, false);
        enqueue_swiglu_wht128(bank, kBatchSlots, false);
        enqueue_hlut4_projection(bank, ws1->z_rot_bf16, bank.down_pages, ws1->down_partials, 0u, kBatchSlots, kNtTilesGu, 2u, false);
        if (e8_rans4_mode) enqueue_e8_lowrank_down(bank, 0u, kBatchSlots, false);
        enqueue_compact_scatter_combine(arena128->y_accum_f32, 0u, kBatchSlots);
        cq.finish();
    }

    bool ensure_layer_loaded(uint32_t layer) {
        if (layer >= DSV41_P150_NUM_LAYERS) return false;
        if (layers[layer].has_value()) return true;

        const auto t0 = std::chrono::steady_clock::now();
        ResidentLayerBank bank;
        bank.layer = layer;
        for (uint32_t e = 0; e < num_experts; ++e) {
            bank.raw_eids[e] = rank_to_raw[layer][expert_base + e];
        }

        const uint32_t num_pages_per_card = num_experts * kSbPerProj;
        const size_t ep_bytes = expert_proj_bytes();
        const size_t card_proj_bytes = size_t(num_pages_per_card) * size_t(page_bytes());

        if (e8_rans4_mode) {
            const std::string st_path = resolve_e8_rans4_layer_path(experts_hlut4_dir, int(layer), false);
            if (!std::filesystem::is_regular_file(st_path)) return false;
            bank.st_path = st_path;
            SafetensorsMmap st(st_path);
            const std::array<E8Rans4ProjView, 3> views = {
                open_e8_proj_view(st, "w1"),
                open_e8_proj_view(st, "w3"),
                open_e8_proj_view(st, "w2")
            };

            bank.gate_pages   = alloc_dram_sharded0(*mesh, Shape({1, num_pages_per_card, page_words()}), DataType::UINT32, Layout::ROW_MAJOR);
            bank.up_pages     = alloc_dram_sharded0(*mesh, Shape({1, num_pages_per_card, page_words()}), DataType::UINT32, Layout::ROW_MAJOR);
            bank.down_pages   = alloc_dram_sharded0(*mesh, Shape({1, num_pages_per_card, page_words()}), DataType::UINT32, Layout::ROW_MAJOR);
            bank.u_layer_gu   = alloc_dram_replicated(*mesh, Shape({1, 2u, 5120u, 32u}), DataType::BFLOAT16, Layout::TILE);
            bank.u_layer_down = alloc_dram_replicated(*mesh, Shape({1, 1u, 32u, 5120u}), DataType::BFLOAT16, Layout::TILE);
            bank.c_gu_tp      = alloc_dram_sharded0(*mesh, Shape({1, num_experts * 2u, 32u, kP150Tp3InterShard}), DataType::BFLOAT16, Layout::TILE);
            bank.c_down_tp    = alloc_dram_sharded0(*mesh, Shape({1, num_experts, kP150Tp3InterShard, 32u}), DataType::BFLOAT16, Layout::TILE);

            const auto& t_lut = tile_offset_lut();
            std::array<std::vector<uint8_t>, 3> stage;
            for (int tp = 0; tp < 3; ++tp) stage[size_t(tp)].resize(card_proj_bytes);

            for (int proj = 0; proj < 3; ++proj) {
                const bool is_down = (proj == 2);
                avx_pool.parallel_rows(num_experts, [&](uint32_t e0, uint32_t e1) {
                    E8Int4Scratch sc;
                    for (uint32_t e = e0; e < e1; ++e) {
                        uint8_t* dst[3] = {
                            stage[0].data() + size_t(e) * ep_bytes,
                            stage[1].data() + size_t(e) * ep_bytes,
                            stage[2].data() + size_t(e) * ep_bytes
                        };
                        pack_e8_expert_tp3_int4(views[size_t(proj)], bank.raw_eids[e], is_down, dst, t_lut, sc);
                    }
                });
                ttnn::Tensor& dst_t = (proj == 0) ? bank.gate_pages : ((proj == 1) ? bank.up_pages : bank.down_pages);
                write_sharded_triple_blocking(*mesh, dst_t, stage[0].data(), stage[1].data(), stage[2].data());
            }

            // Pack and upload exact BF16 activation-side rank-24 matrices (U_layer + per-expert C_tp)
            std::vector<uint16_t> u_gu_host(320ULL * 1024ULL, 0u);
            pack_e8_u_layer_gu_tiles(views[0], t_lut, u_gu_host.data());
            pack_e8_u_layer_gu_tiles(views[1], t_lut, u_gu_host.data() + 160ULL * 1024ULL);
            std::vector<uint16_t> u_dn_host(160ULL * 1024ULL, 0u);
            pack_e8_u_layer_down_tiles(views[2], t_lut, u_dn_host.data());

            const distributed::MeshCoordinateRange all_devs(mesh->shape());
            mesh->mesh_command_queue().enqueue_write_shard_to_sub_grid(
                bank.u_layer_gu.mesh_buffer(), u_gu_host.data(), all_devs, true,
                BufferRegion(0, u_gu_host.size() * sizeof(uint16_t)));
            mesh->mesh_command_queue().enqueue_write_shard_to_sub_grid(
                bank.u_layer_down.mesh_buffer(), u_dn_host.data(), all_devs, true,
                BufferRegion(0, u_dn_host.size() * sizeof(uint16_t)));

            const size_t c_gu_elems = size_t(num_experts) * 2ULL * 24ULL * 1024ULL;
            const size_t c_dn_elems = size_t(num_experts) * 24ULL * 1024ULL;
            std::array<std::vector<uint16_t>, 3> c_gu_stage, c_dn_stage;
            for (int tp = 0; tp < 3; ++tp) {
                c_gu_stage[size_t(tp)].resize(c_gu_elems);
                c_dn_stage[size_t(tp)].resize(c_dn_elems);
            }
            for (uint32_t e = 0u; e < num_experts; ++e) {
                uint16_t* g_dst[3] = {
                    c_gu_stage[0].data() + size_t(e * 2u + 0u) * 24ULL * 1024ULL,
                    c_gu_stage[1].data() + size_t(e * 2u + 0u) * 24ULL * 1024ULL,
                    c_gu_stage[2].data() + size_t(e * 2u + 0u) * 24ULL * 1024ULL
                };
                uint16_t* u_dst[3] = {
                    c_gu_stage[0].data() + size_t(e * 2u + 1u) * 24ULL * 1024ULL,
                    c_gu_stage[1].data() + size_t(e * 2u + 1u) * 24ULL * 1024ULL,
                    c_gu_stage[2].data() + size_t(e * 2u + 1u) * 24ULL * 1024ULL
                };
                uint16_t* d_dst[3] = {
                    c_dn_stage[0].data() + size_t(e) * 24ULL * 1024ULL,
                    c_dn_stage[1].data() + size_t(e) * 24ULL * 1024ULL,
                    c_dn_stage[2].data() + size_t(e) * 24ULL * 1024ULL
                };
                pack_e8_c_gu_tp3_tiles(views[0], bank.raw_eids[e], t_lut, g_dst);
                pack_e8_c_gu_tp3_tiles(views[1], bank.raw_eids[e], t_lut, u_dst);
                pack_e8_c_down_tp3_tiles(views[2], bank.raw_eids[e], t_lut, d_dst);
            }
            write_sharded_triple_blocking(*mesh, bank.c_gu_tp, c_gu_stage[0].data(), c_gu_stage[1].data(), c_gu_stage[2].data());
            write_sharded_triple_blocking(*mesh, bank.c_down_tp, c_dn_stage[0].data(), c_dn_stage[1].data(), c_dn_stage[2].data());

            const size_t lr_bytes_card =
                (u_gu_host.size() + u_dn_host.size() + c_gu_elems + c_dn_elems) * sizeof(uint16_t);
            layers[layer].emplace(std::move(bank));
            loaded_mask |= (1ULL << layer);
            prewarm_all_kernels_untraced(*layers[layer]);

            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[P150_DSV41] Loaded layer_%02u (%u Native 4-Bit E8-Int4+Rank24 experts@base=%u x 3x TP3 = %.2f MiB/card GDDR6 [lr=%.2f MiB], hlut4=0, wht128=0) in %.2fs\n",
                        layer, num_experts, expert_base,
                        double(3ULL * card_proj_bytes + lr_bytes_card) / 1048576.0,
                        double(lr_bytes_card) / 1048576.0, sec);
            std::fflush(stdout);
            return true;
        }

        const std::string st_path = resolve_hlut4_layer_path(experts_hlut4_dir, int(layer), false);
        if (!std::filesystem::is_regular_file(st_path)) return false;

        SafetensorsMmap st(st_path);
        const auto hl = inspect_hlut4_layer(st, int(layer), false);
        const auto* w1_all = reinterpret_cast<const Hlut4Tile32x32*>(hl.w1_ptr);
        const auto* w3_all = reinterpret_cast<const Hlut4Tile32x32*>(hl.w3_ptr);
        const auto* w2_all = reinterpret_cast<const Hlut4Tile32x32*>(hl.w2_ptr);
        const auto* sh_ptr = hl.signs_h_ptr;
        const auto* si_ptr = hl.signs_i_ptr;

        bank.st_path = st_path;
        bank.signs_h.assign(sh_ptr, sh_ptr + 80);
        bank.signs_i.assign(si_ptr, si_ptr + 36);

        bank.gate_pages = alloc_dram_sharded0(*mesh, Shape({1, num_pages_per_card, kPageWords}), DataType::UINT32, Layout::ROW_MAJOR);
        bank.up_pages   = alloc_dram_sharded0(*mesh, Shape({1, num_pages_per_card, kPageWords}), DataType::UINT32, Layout::ROW_MAJOR);
        bank.down_pages = alloc_dram_sharded0(*mesh, Shape({1, num_pages_per_card, kPageWords}), DataType::UINT32, Layout::ROW_MAJOR);

        // Swizzle each projection in parallel across CPU threads (reuses 3 staging buffers -> < 750 MiB peak RAM!)
        std::array<std::vector<uint8_t>, 3> stage;
        for (int tp = 0; tp < 3; ++tp) stage[size_t(tp)].resize(card_proj_bytes);

        for (int proj = 0; proj < 3; ++proj) {
            const Hlut4Tile32x32* src_all = (proj == 0) ? w1_all : ((proj == 1) ? w3_all : w2_all);
            const bool is_down = (proj == 2);
            avx_pool.parallel_rows(num_experts, [&](uint32_t e0, uint32_t e1) {
                for (uint32_t e = e0; e < e1; ++e) {
                    const uint64_t raw_eid = bank.raw_eids[e];
                    uint8_t* dst[3] = {
                        stage[0].data() + size_t(e) * ep_bytes,
                        stage[1].data() + size_t(e) * ep_bytes,
                        stage[2].data() + size_t(e) * ep_bytes
                    };
                    pack_hlut4_expert_tp3_zero_pad(src_all + raw_eid * kDsv41Hlut4TilesPerProjFull, is_down, dst);
                }
            });
            ttnn::Tensor& dst_t = (proj == 0) ? bank.gate_pages : ((proj == 1) ? bank.up_pages : bank.down_pages);
            write_sharded_triple_blocking(*mesh, dst_t, stage[0].data(), stage[1].data(), stage[2].data());
        }

        // Build per-card tilized WHT128 Q_i [1, 6, 128, 128] BFLOAT16 TILE (exact 6 x 128 = 768 per TP3 card!)
        std::array<std::vector<uint16_t>, 3> wht_tiles;
        for (int tp = 0; tp < 3; ++tp) {
            const std::vector<uint64_t> si_sub(bank.signs_i.begin() + tp * 12, bank.signs_i.begin() + (tp + 1) * 12);
            wht_tiles[size_t(tp)].assign(kNt4Gu * 16u * 1024u, 0u);
            float q_mat[128][128];
            for (int nb4 = 0; nb4 < int(kNt4Gu); ++nb4) {
                build_wht128_block_matrix(nb4, si_sub, q_mat);
                for (int kt = 0; kt < 4; ++kt) {
                    for (int nt = 0; nt < 4; ++nt) {
                        uint16_t* dst_tile = wht_tiles[size_t(tp)].data() + ((nb4 * 16) + kt * 4 + nt) * 1024;
                        for (int r = 0; r < 32; ++r) {
                            for (int c = 0; c < 32; ++c) {
                                dst_tile[tensix_tile_offset(r, c)] = f32_to_bf16_rne(q_mat[kt * 32 + r][nt * 32 + c]);
                            }
                        }
                    }
                }
            }
        }
        bank.wht_q_i = alloc_dram_sharded0(*mesh, Shape({1, kNt4Gu, 128, 128}), DataType::BFLOAT16, Layout::TILE);
        write_sharded_triple_blocking(*mesh, bank.wht_q_i, wht_tiles[0].data(), wht_tiles[1].data(), wht_tiles[2].data());

        layers[layer].emplace(std::move(bank));
        loaded_mask |= (1ULL << layer);
        prewarm_all_kernels_untraced(*layers[layer]);

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[P150_DSV41] Loaded layer_%02u (%u HLUT4 experts x 3x TP3 = %.2f MiB/card GDDR6) in %.2fs\n",
                    layer, num_experts, double(3ULL * card_proj_bytes) / 1048576.0, sec);
        std::fflush(stdout);
        return true;
    }

    void enqueue_hlut4_projection(
        const ResidentLayerBank& bank,
        const ttnn::Tensor& act_l1,
        const ttnn::Tensor& pages_dram,
        ttnn::Tensor& partials_l1,
        uint32_t slot_start,
        uint32_t batch_cnt,
        uint32_t act_slot_stride,
        uint32_t proj_idx,
        bool use_l1_partials = false)
    {
        const bool is_down      = (proj_idx == 2u);
        const bool is_fused_gu  = (proj_idx == 3u);
        const uint32_t num_proj = is_fused_gu ? 2u : 1u;
        const uint32_t keep_act = (act_slot_stride == 0u) ? 1u : 0u;
        const uint32_t nt4      = is_down ? 40u : kNt4Gu;
        const uint32_t kt4      = is_down ? kNt4Gu : 40u;
        const uint32_t k_splits = is_down ? ws1->k_splits_down : ws1->k_splits_up;
        const uint32_t nt_total = nt4 * 4u;
        const uint32_t kt_total = kt4 * 4u;
        const uint32_t m_tiles_p = use_l1_partials ? CoreWorkspace1::kDecodeL1PartialsMaxSlots : ws1->m_tiles_ws;
        const ttnn::Tensor& hot_t = is_down
            ? (hot_down_l1.has_value() ? *hot_down_l1 : *dummy_hot_l1)
            : (hot_gate_l1.has_value() ? *hot_gate_l1 : *dummy_hot_l1);
        const ttnn::Tensor& partials0 = is_fused_gu
            ? (use_l1_partials ? ws1->gate_partials_l1 : ws1->gate_partials)
            : partials_l1;

        struct CoreJob { CoreCoord coord; uint32_t nb4, ks, kb4_start, num_sb; };
        std::vector<CoreJob> jobs;
        jobs.reserve(nt4 * k_splits);
        std::map<uint32_t, std::vector<CoreCoord>> sb_groups;
        std::vector<CoreCoord> all_coords;
        all_coords.reserve(nt4 * k_splits);

        uint32_t c_idx = 0;
        for (uint32_t nb4 = 0; nb4 < nt4; ++nb4) {
            uint32_t kb4_cur = 0;
            for (uint32_t ks = 0; ks < k_splits; ++ks) {
                const uint32_t sb_cnt = (kt4 / k_splits) + (ks < (kt4 % k_splits) ? 1u : 0u);
                const CoreCoord c = core_at(c_idx++);
                jobs.push_back(CoreJob{c, nb4, ks, kb4_cur, sb_cnt});
                all_coords.push_back(c);
                sb_groups[sb_cnt].push_back(c);
                kb4_cur += sb_cnt;
            }
        }

        const CoreRangeSet all_cores = make_core_set(all_coords);
        auto reader = make_kernel(
            kernels_dir + "/dsv41_hlut4_reader_a.cpp",
            all_cores, ReaderConfigDescriptor{}, make_accessor_args({&act_l1}));
        auto writer = make_kernel(
            kernels_dir + (e8_rans4_mode ? "/dsv41_e8_int4_writer_b.cpp" : "/dsv41_hlut4_writer_b.cpp"),
            all_cores, WriterConfigDescriptor{},
            make_accessor_args({&pages_dram, &ws1->slot_ids, &partials0, &hot_t, &(*l1_slot_lut)}, {kSbPerProj}));

        for (const auto& j : jobs) {
            reader.runtime_args.emplace_back(
                j.coord,
                std::vector<uint32_t>{
                    act_l1.buffer()->address(), kt_total, j.kb4_start * 4u, j.num_sb * 4u,
                    batch_cnt, act_slot_stride, slot_start, num_proj});
            writer.runtime_args.emplace_back(
                j.coord,
                std::vector<uint32_t>{
                    ws1->slot_ids.buffer()->address(), partials0.buffer()->address(),
                    slot_start, proj_idx, j.nb4, kt4, j.kb4_start, j.num_sb, j.ks,
                    nt_total, m_tiles_p, kSlotIdsBytes, batch_cnt,
                    partials_l1.buffer()->address()});
        }

        ProgramDescriptor prog;
        prog.kernels = {std::move(reader), std::move(writer)};

        for (const auto& [sb_cnt, coords] : sb_groups) {
            const CoreRangeSet grp_cores = make_core_set(coords);
            ComputeConfigDescriptor cfg;
            cfg.math_fidelity = e8_rans4_mode ? MathFidelity::HiFi3 : MathFidelity::HiFi2;
            cfg.math_approx_mode = false;
            cfg.fp32_dest_acc_en = true;
            cfg.dst_full_sync_en = true;
            cfg.unpack_to_dest_mode.resize(64, UnpackToDestMode::Default);
            if (e8_rans4_mode) {
                cfg.unpack_to_dest_mode[2] = UnpackToDestMode::UnpackToDestFp32;
                cfg.unpack_to_dest_mode[3] = UnpackToDestMode::UnpackToDestFp32;
                cfg.unpack_to_dest_mode[4] = UnpackToDestMode::UnpackToDestFp32;
                cfg.unpack_to_dest_mode[5] = UnpackToDestMode::UnpackToDestFp32;
            } else {
                cfg.unpack_to_dest_mode[4] = UnpackToDestMode::UnpackToDestFp32;
                cfg.unpack_to_dest_mode[5] = UnpackToDestMode::UnpackToDestFp32;
            }

            auto compute = make_kernel(
                kernels_dir + (e8_rans4_mode ? "/dsv41_e8_int4_compute.cpp" : "/dsv41_hlut4_compute.cpp"),
                grp_cores, cfg);
            for (const auto& c : coords) {
                compute.runtime_args.emplace_back(c, std::vector<uint32_t>{sb_cnt, batch_cnt, num_proj, keep_act, slot_start});
            }
            prog.kernels.push_back(std::move(compute));

            const uint32_t cb0_pages = (keep_act != 0u || is_down) ? (sb_cnt * 4u) : (2u * sb_cnt * 4u);
            prog.cbs.push_back(make_cb(0, cb0_pages, 2048u, tt::DataFormat::Float16_b, grp_cores));
            if (e8_rans4_mode) {
                prog.cbs.push_back(make_cb(1,  sb_cnt * 16u, 2048u, tt::DataFormat::Float16_b, grp_cores));
                prog.cbs.push_back(make_cb(2,  8u,           4096u, tt::DataFormat::UInt32,    grp_cores));
                prog.cbs.push_back(make_cb(3,  4u,           4096u, tt::DataFormat::UInt32,    grp_cores));
                prog.cbs.push_back(make_cb(4,  4u * sb_cnt,  4096u, tt::DataFormat::UInt32,    grp_cores));
                prog.cbs.push_back(make_cb(5,  4u,           4096u, tt::DataFormat::UInt32,    grp_cores));
                prog.cbs.push_back(make_cb(6,  1u,           7168u, tt::DataFormat::UInt32,    grp_cores));
                prog.cbs.push_back(make_cb(7,  2u * sb_cnt,  1024u, tt::DataFormat::UInt32,    grp_cores));
                prog.cbs.push_back(make_cb(16, 8u,           4096u, tt::DataFormat::Float32,   grp_cores));
            } else {
                prog.cbs.push_back(make_cb(1,  sb_cnt * 16u, 2048u, tt::DataFormat::Float16_b, grp_cores));
                prog.cbs.push_back(make_cb(4,  4u * sb_cnt,  4096u, tt::DataFormat::UInt32,    grp_cores));
                prog.cbs.push_back(make_cb(5,  4u * sb_cnt,  4096u, tt::DataFormat::UInt32,    grp_cores));
                prog.cbs.push_back(make_cb(6,  1u,           4608u, tt::DataFormat::UInt32,    grp_cores));
                prog.cbs.push_back(make_cb(16, 8u,           4096u, tt::DataFormat::Float32,   grp_cores));
            }
        }

        if (is_fused_gu) {
            const ttnn::Tensor& hot_up = hot_up_l1.has_value() ? *hot_up_l1 : *dummy_hot_l1;
            run_generic_preserving_topology(
                {act_l1, ws1->slot_ids, pages_dram, bank.up_pages, hot_t, hot_up, *l1_slot_lut, partials0, partials_l1}, prog);
        } else {
            run_generic_preserving_topology(
                {act_l1, ws1->slot_ids, pages_dram, hot_t, *l1_slot_lut, partials_l1}, prog);
        }
    }

    void enqueue_e8_lowrank_gu(
        const ResidentLayerBank& bank,
        const ttnn::Tensor& act_l1,
        uint32_t slot_start,
        uint32_t batch_cnt,
        uint32_t act_slot_stride,
        bool use_l1_partials = false)
    {
        const uint32_t m_tiles_p = use_l1_partials ? CoreWorkspace1::kDecodeL1PartialsMaxSlots : ws1->m_tiles_ws;
        const ttnn::Tensor& gp   = use_l1_partials ? ws1->gate_partials_l1 : ws1->gate_partials;
        const ttnn::Tensor& up   = use_l1_partials ? ws1->up_partials_l1   : ws1->up_partials;

        std::vector<CoreCoord> coords;
        coords.reserve(batch_cnt);
        for (uint32_t b = 0u; b < batch_cnt; ++b) coords.push_back(core_at(b));
        const CoreRangeSet cores = make_core_set(coords);

        auto reader = make_kernel(
            kernels_dir + "/dsv41_e8_lowrank_gu_reader.cpp", cores, ReaderConfigDescriptor{},
            make_accessor_args({&act_l1, &ws1->slot_ids, &bank.u_layer_gu, &bank.c_gu_tp}));
        auto writer = make_kernel(
            kernels_dir + "/dsv41_e8_lowrank_gu_writer.cpp", cores, WriterConfigDescriptor{},
            make_accessor_args({&gp}));

        ComputeConfigDescriptor cfg;
        cfg.math_fidelity = MathFidelity::HiFi3;
        cfg.math_approx_mode = false;
        cfg.fp32_dest_acc_en = true;
        cfg.dst_full_sync_en = false;
        auto compute = make_kernel(kernels_dir + "/dsv41_e8_lowrank_gu_compute.cpp", cores, cfg);

        for (uint32_t b = 0u; b < batch_cnt; ++b) {
            reader.runtime_args.emplace_back(
                coords[b], std::vector<uint32_t>{
                    act_l1.buffer()->address(), ws1->slot_ids.buffer()->address(),
                    kSlotIdsBytes, slot_start + b, b, act_slot_stride});
            writer.runtime_args.emplace_back(
                coords[b], std::vector<uint32_t>{
                    gp.buffer()->address(), up.buffer()->address(),
                    slot_start + b, b, ws1->k_splits_up, m_tiles_p});
            compute.runtime_args.emplace_back(coords[b], std::vector<uint32_t>{slot_start + b});
        }

        ProgramDescriptor prog;
        prog.kernels = {std::move(reader), std::move(writer), std::move(compute)};
        prog.cbs = {
            make_cb(0,  8u, 2048u, tt::DataFormat::Float16_b, cores),
            make_cb(1,  8u, 2048u, tt::DataFormat::Float16_b, cores),
            make_cb(2,  2u, 2048u, tt::DataFormat::Float16_b, cores),
            make_cb(3,  8u, 2048u, tt::DataFormat::Float16_b, cores),
            make_cb(6,  1u, 2048u, tt::DataFormat::UInt32,    cores),
            make_cb(16, 8u, 4096u, tt::DataFormat::Float32,   cores),
        };
        run_generic_preserving_topology({act_l1, ws1->slot_ids, bank.u_layer_gu, bank.c_gu_tp, gp, up}, prog);
    }

    void enqueue_e8_lowrank_down(
        const ResidentLayerBank& bank,
        uint32_t slot_start,
        uint32_t batch_cnt,
        bool use_l1_partials = false)
    {
        const uint32_t m_tiles_p = use_l1_partials ? CoreWorkspace1::kDecodeL1PartialsMaxSlots : ws1->m_tiles_ws;
        const ttnn::Tensor& dp   = use_l1_partials ? ws1->down_partials_l1 : ws1->down_partials;

        std::vector<CoreCoord> coords;
        coords.reserve(batch_cnt);
        for (uint32_t b = 0u; b < batch_cnt; ++b) coords.push_back(core_at(b));
        const CoreRangeSet cores = make_core_set(coords);

        auto reader = make_kernel(
            kernels_dir + "/dsv41_e8_lowrank_down_reader.cpp", cores, ReaderConfigDescriptor{},
            make_accessor_args({&ws1->z_rot_bf16, &ws1->slot_ids, &bank.u_layer_down, &bank.c_down_tp}));
        auto writer = make_kernel(
            kernels_dir + "/dsv41_e8_lowrank_down_writer.cpp", cores, WriterConfigDescriptor{},
            make_accessor_args({&dp}));

        ComputeConfigDescriptor cfg;
        cfg.math_fidelity = MathFidelity::HiFi3;
        cfg.math_approx_mode = false;
        cfg.fp32_dest_acc_en = true;
        cfg.dst_full_sync_en = false;
        auto compute = make_kernel(kernels_dir + "/dsv41_e8_lowrank_down_compute.cpp", cores, cfg);

        for (uint32_t b = 0u; b < batch_cnt; ++b) {
            reader.runtime_args.emplace_back(
                coords[b], std::vector<uint32_t>{
                    ws1->z_rot_bf16.buffer()->address(), ws1->slot_ids.buffer()->address(),
                    kSlotIdsBytes, slot_start + b, b});
            writer.runtime_args.emplace_back(
                coords[b], std::vector<uint32_t>{
                    dp.buffer()->address(), slot_start + b, b, ws1->k_splits_down, m_tiles_p});
            compute.runtime_args.emplace_back(coords[b], std::vector<uint32_t>{slot_start + b});
        }

        ProgramDescriptor prog;
        prog.kernels = {std::move(reader), std::move(writer), std::move(compute)};
        prog.cbs = {
            make_cb(0,  8u, 2048u, tt::DataFormat::Float16_b, cores),
            make_cb(1,  8u, 2048u, tt::DataFormat::Float16_b, cores),
            make_cb(2,  2u, 2048u, tt::DataFormat::Float16_b, cores),
            make_cb(3,  8u, 2048u, tt::DataFormat::Float16_b, cores),
            make_cb(6,  1u, 2048u, tt::DataFormat::UInt32,    cores),
            make_cb(16, 8u, 4096u, tt::DataFormat::Float32,   cores),
        };
        run_generic_preserving_topology({ws1->z_rot_bf16, ws1->slot_ids, bank.u_layer_down, bank.c_down_tp, dp}, prog);
    }

    void enqueue_swiglu_wht128(const ResidentLayerBank& bank, uint32_t batch_cnt, bool use_l1_partials = false) {
        const uint32_t max_groups = total_cores / kNt4Gu;
        const uint32_t m_per_grp  = (batch_cnt + max_groups - 1u) / max_groups;
        const uint32_t ngroups    = (batch_cnt + m_per_grp - 1u) / m_per_grp;
        const uint32_t ncores     = kNt4Gu * ngroups;
        const uint32_t m_tiles_p  = use_l1_partials ? CoreWorkspace1::kDecodeL1PartialsMaxSlots : ws1->m_tiles_ws;
        const ttnn::Tensor& gp    = use_l1_partials ? ws1->gate_partials_l1 : ws1->gate_partials;
        const ttnn::Tensor& up    = use_l1_partials ? ws1->up_partials_l1   : ws1->up_partials;
        std::vector<CoreCoord> coords;
        coords.reserve(ncores);
        for (uint32_t idx = 0; idx < ncores; ++idx) coords.push_back(core_at(idx));
        const CoreRangeSet cores = make_core_set(coords);

        if (e8_rans4_mode) {
            auto reader = make_kernel(
                kernels_dir + "/dsv41_swiglu_e8_reader.cpp", cores, ReaderConfigDescriptor{},
                make_accessor_args({&gp, &up}));
            auto writer = make_kernel(
                kernels_dir + "/dsv41_swiglu_wht128_writer.cpp", cores, WriterConfigDescriptor{},
                make_accessor_args({&ws1->z_rot_bf16}));

            ComputeConfigDescriptor cfg;
            cfg.math_fidelity = e8_rans4_mode ? MathFidelity::HiFi3 : MathFidelity::HiFi2;
            cfg.math_approx_mode = false;
            cfg.fp32_dest_acc_en = true;
            cfg.dst_full_sync_en = false;
            cfg.unpack_to_dest_mode.resize(64, UnpackToDestMode::Default);
            cfg.unpack_to_dest_mode[0] = UnpackToDestMode::UnpackToDestFp32;
            cfg.unpack_to_dest_mode[1] = UnpackToDestMode::UnpackToDestFp32;
            auto compute = make_kernel(kernels_dir + "/dsv41_swiglu_e8_compute.cpp", cores, cfg);

            const uint32_t k_up_eff = k_splits_up_eff();
            for (uint32_t g = 0; g < ngroups; ++g) {
                const uint32_t m_start = g * m_per_grp;
                const uint32_t m_cnt   = std::min<uint32_t>(m_per_grp, batch_cnt - m_start);
                for (uint32_t nb4 = 0; nb4 < kNt4Gu; ++nb4) {
                    const CoreCoord& c = coords[g * kNt4Gu + nb4];
                    reader.runtime_args.emplace_back(
                        c, std::vector<uint32_t>{
                            gp.buffer()->address(), up.buffer()->address(),
                            nb4, k_up_eff, m_tiles_p, m_start, m_cnt});
                    writer.runtime_args.emplace_back(
                        c, std::vector<uint32_t>{ws1->z_rot_bf16.buffer()->address(), nb4, m_start, m_cnt});
                    compute.runtime_args.emplace_back(c, std::vector<uint32_t>{k_up_eff, m_cnt});
                }
            }

            ProgramDescriptor prog;
            prog.kernels = {std::move(reader), std::move(writer), std::move(compute)};
            prog.cbs = {
                make_cb(0, k_up_eff, 4096u, tt::DataFormat::Float32,   cores),
                make_cb(1, k_up_eff, 4096u, tt::DataFormat::Float32,   cores),
                make_cb(16, 8u,      2048u, tt::DataFormat::Float16_b, cores),
            };
            run_generic_preserving_topology({gp, up, ws1->z_rot_bf16}, prog);
            return;
        }

        auto reader = make_kernel(
            kernels_dir + "/dsv41_swiglu_wht128_reader.cpp", cores, ReaderConfigDescriptor{},
            make_accessor_args({&gp, &up, &bank.wht_q_i, &ws1->slot_ids}));
        auto writer = make_kernel(
            kernels_dir + "/dsv41_swiglu_wht128_writer.cpp", cores, WriterConfigDescriptor{},
            make_accessor_args({&ws1->z_rot_bf16}));

        ComputeConfigDescriptor cfg;
        cfg.math_fidelity = MathFidelity::HiFi2;
        cfg.math_approx_mode = false;
        cfg.fp32_dest_acc_en = true;
        cfg.dst_full_sync_en = false;
        cfg.unpack_to_dest_mode.resize(64, UnpackToDestMode::Default);
        cfg.unpack_to_dest_mode[0] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[1] = UnpackToDestMode::UnpackToDestFp32;
        auto compute = make_kernel(kernels_dir + "/dsv41_swiglu_wht128_compute.cpp", cores, cfg);

        for (uint32_t g = 0; g < ngroups; ++g) {
            const uint32_t m_start = g * m_per_grp;
            const uint32_t m_cnt   = std::min<uint32_t>(m_per_grp, batch_cnt - m_start);
            for (uint32_t nb4 = 0; nb4 < kNt4Gu; ++nb4) {
                const CoreCoord& c = coords[g * kNt4Gu + nb4];
                reader.runtime_args.emplace_back(
                    c, std::vector<uint32_t>{
                        gp.buffer()->address(), up.buffer()->address(),
                        ws1->slot_ids.buffer()->address(), nb4, ws1->k_splits_up, m_tiles_p,
                        m_start, m_cnt, kSlotIdsBytes});
                writer.runtime_args.emplace_back(
                    c, std::vector<uint32_t>{ws1->z_rot_bf16.buffer()->address(), nb4, m_start, m_cnt});
                compute.runtime_args.emplace_back(c, std::vector<uint32_t>{ws1->k_splits_up, m_cnt});
            }
        }

        ProgramDescriptor prog;
        prog.kernels = {std::move(reader), std::move(writer), std::move(compute)};
        prog.cbs = {
            make_cb(0, ws1->k_splits_up, 4096u, tt::DataFormat::Float32,   cores),
            make_cb(1, ws1->k_splits_up, 4096u, tt::DataFormat::Float32,   cores),
            make_cb(2, 16u,              2048u, tt::DataFormat::Float16_b, cores),
            make_cb(24, 4u,              2048u, tt::DataFormat::Float16_b, cores),
            make_cb(16, 8u,              2048u, tt::DataFormat::Float16_b, cores),
        };
        run_generic_preserving_topology({gp, up, bank.wht_q_i, ws1->slot_ids, ws1->z_rot_bf16}, prog);
    }

    void enqueue_ksplit_combine_decode(uint32_t slot_start, uint32_t batch_cnt, bool use_weights64, bool out_bf16, bool use_l1_partials = false) {
        constexpr uint32_t total_out_tiles = 160u;
        const uint32_t ncores = std::min(total_out_tiles, total_cores);
        const uint32_t acc_prev = (slot_start > 0u) ? 1u : 0u;
        const uint32_t m_tiles_p = use_l1_partials ? CoreWorkspace1::kDecodeL1PartialsMaxSlots : ws1->m_tiles_ws;
        const ttnn::Tensor& dp = use_l1_partials ? ws1->down_partials_l1 : ws1->down_partials;
        const ttnn::Tensor& w_tensor = use_weights64 ? ws1->weights_decode64 : ws1->weights_tiled;
        const ttnn::Tensor& out_tensor = out_bf16 ? ws1->combined_bf16 : ws1->combined_f32;

        std::vector<CoreCoord> coords;
        coords.reserve(ncores);
        for (uint32_t i = 0; i < ncores; ++i) coords.push_back(core_at(i));
        const CoreRangeSet cores = make_core_set(coords);

        auto reader = make_kernel(
            kernels_dir + "/dsv41_ksplit_combine_reader.cpp", cores, ReaderConfigDescriptor{},
            make_accessor_args({&dp, &w_tensor, &ws1->combined_f32}));
        auto writer = make_kernel(
            kernels_dir + (out_bf16 ? "/dsv41_ksplit_combine_writer_bf16.cpp" : "/dsv41_ksplit_combine_writer.cpp"),
            cores, WriterConfigDescriptor{},
            make_accessor_args({&out_tensor}));

        ComputeConfigDescriptor cfg;
        cfg.math_fidelity = MathFidelity::HiFi2;
        cfg.math_approx_mode = false;
        cfg.fp32_dest_acc_en = true;
        cfg.dst_full_sync_en = false;
        cfg.unpack_to_dest_mode.resize(64, UnpackToDestMode::Default);
        cfg.unpack_to_dest_mode[0] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[1] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[2] = UnpackToDestMode::UnpackToDestFp32;
        auto compute = make_kernel(kernels_dir + "/dsv41_ksplit_combine_compute.cpp", cores, cfg);

        const uint32_t k_dn_eff = k_splits_down_eff();
        uint32_t first_tile = 0;
        for (uint32_t i = 0; i < ncores; ++i) {
            const uint32_t cnt = (total_out_tiles / ncores) + (i < (total_out_tiles % ncores) ? 1u : 0u);
            reader.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{
                    dp.buffer()->address(), w_tensor.buffer()->address(),
                    ws1->combined_f32.buffer()->address(), slot_start, k_dn_eff,
                    m_tiles_p, first_tile, cnt, acc_prev, batch_cnt});
            writer.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{out_tensor.buffer()->address(), first_tile, cnt});
            compute.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{k_dn_eff, cnt, acc_prev, batch_cnt});
            first_tile += cnt;
        }

        ProgramDescriptor prog;
        prog.kernels = {std::move(reader), std::move(writer), std::move(compute)};
        prog.cbs = {
            make_cb(0, 2u * k_dn_eff, 4096u, tt::DataFormat::Float32, cores),
            make_cb(1, 2u, 4096u, tt::DataFormat::Float32, cores),
            make_cb(2, 2u, 4096u, tt::DataFormat::Float32, cores),
            make_cb(16, 2u, out_bf16 ? 2048u : 4096u, out_bf16 ? tt::DataFormat::Float16_b : tt::DataFormat::Float32, cores),
        };
        if (out_bf16) {
            run_generic_preserving_topology({dp, w_tensor, ws1->combined_f32, ws1->combined_bf16}, prog);
        } else {
            run_generic_preserving_topology({dp, w_tensor, ws1->combined_f32}, prog);
        }
    }

    void enqueue_zero_pages(ttnn::Tensor& y_accum, uint32_t total_pages) {
        const uint32_t ncores = total_cores;
        std::vector<CoreCoord> coords;
        coords.reserve(ncores);
        for (uint32_t i = 0; i < ncores; ++i) coords.push_back(core_at(i));
        const CoreRangeSet cores = make_core_set(coords);

        auto writer = make_kernel(
            kernels_dir + "/dsv41_zero_pages_writer.cpp", cores, WriterConfigDescriptor{},
            make_accessor_args({&y_accum}));
        uint32_t cur = 0;
        for (uint32_t i = 0; i < ncores; ++i) {
            const uint32_t cnt = (total_pages / ncores) + (i < (total_pages % ncores) ? 1u : 0u);
            writer.runtime_args.emplace_back(coords[i], std::vector<uint32_t>{y_accum.buffer()->address(), cur, cnt});
            cur += cnt;
        }

        ProgramDescriptor prog;
        prog.kernels = {std::move(writer)};
        prog.cbs = {make_cb(0, 1u, 4096u, tt::DataFormat::UInt32, cores)};
        run_generic_preserving_topology({*dummy_hot_l1, y_accum}, prog);
    }

    void enqueue_compact_gather_tilize(ttnn::Tensor& x_rm_buf, uint32_t slot_start, uint32_t batch_cnt) {
        constexpr uint32_t ncores = 80u;
        std::vector<CoreCoord> coords;
        coords.reserve(ncores);
        for (uint32_t i = 0; i < ncores; ++i) coords.push_back(core_at(i));
        const CoreRangeSet cores = make_core_set(coords);

        auto writer = make_kernel(
            kernels_dir + "/dsv41_compact_gather_tilize.cpp", cores, WriterConfigDescriptor{},
            make_accessor_args({&x_rm_buf, &(*slot_meta_dst), &ws1->x_tilized}));
        for (uint32_t i = 0; i < ncores; ++i) {
            writer.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{
                    x_rm_buf.buffer()->address(), slot_meta_dst->buffer()->address(),
                    ws1->x_tilized.buffer()->address(), slot_start, i, batch_cnt});
        }

        ProgramDescriptor prog;
        prog.kernels = {std::move(writer)};
        prog.cbs = {make_cb(0, 1u, 10240u, tt::DataFormat::UInt32, cores)};
        run_generic_preserving_topology({x_rm_buf, *slot_meta_dst, ws1->x_tilized}, prog);
    }

    void enqueue_compact_scatter_combine(ttnn::Tensor& y_accum, uint32_t slot_start, uint32_t batch_cnt) {
        constexpr uint32_t ncores = 80u;
        std::vector<CoreCoord> coords;
        coords.reserve(ncores);
        for (uint32_t i = 0; i < ncores; ++i) coords.push_back(core_at(i));
        const CoreRangeSet cores = make_core_set(coords);

        auto reader = make_kernel(
            kernels_dir + "/dsv41_compact_scatter_reader.cpp", cores, ReaderConfigDescriptor{},
            make_accessor_args({&ws1->down_partials, &ws1->weights_tiled, &y_accum, &(*slot_meta_dst)}));
        auto writer = make_kernel(
            kernels_dir + "/dsv41_compact_scatter_writer.cpp", cores, WriterConfigDescriptor{},
            make_accessor_args({&y_accum, &(*slot_meta_dst)}));

        ComputeConfigDescriptor cfg;
        cfg.math_fidelity = MathFidelity::HiFi2;
        cfg.math_approx_mode = false;
        cfg.fp32_dest_acc_en = true;
        cfg.dst_full_sync_en = false;
        cfg.unpack_to_dest_mode.resize(64, UnpackToDestMode::Default);
        cfg.unpack_to_dest_mode[0] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[1] = UnpackToDestMode::UnpackToDestFp32;
        cfg.unpack_to_dest_mode[2] = UnpackToDestMode::UnpackToDestFp32;
        auto compute = make_kernel(kernels_dir + "/dsv41_ksplit_combine_compute.cpp", cores, cfg);

        const uint32_t k_dn_eff = k_splits_down_eff();
        for (uint32_t i = 0; i < ncores; ++i) {
            reader.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{
                    ws1->down_partials.buffer()->address(), ws1->weights_tiled.buffer()->address(),
                    y_accum.buffer()->address(), slot_meta_dst->buffer()->address(),
                    slot_start, k_dn_eff, i, ws1->m_tiles_ws, batch_cnt});
            writer.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{
                    y_accum.buffer()->address(), slot_meta_dst->buffer()->address(),
                    slot_start, i, batch_cnt});
            compute.runtime_args.emplace_back(
                coords[i], std::vector<uint32_t>{k_dn_eff, 2u * batch_cnt, 1u, 1u});
        }

        ProgramDescriptor prog;
        prog.kernels = {std::move(reader), std::move(writer), std::move(compute)};
        prog.cbs = {
            make_cb(0, 2u * k_dn_eff, 4096u, tt::DataFormat::Float32, cores),
            make_cb(1, 2u, 4096u, tt::DataFormat::Float32, cores),
            make_cb(2, 2u, 4096u, tt::DataFormat::Float32, cores),
            make_cb(5, 1u, 8448u, tt::DataFormat::UInt32, cores),
            make_cb(6, 1u, 8448u, tt::DataFormat::UInt32, cores),
            make_cb(7, kBatchSlots, 64u, tt::DataFormat::UInt32, cores),
            make_cb(16, 2u, 4096u, tt::DataFormat::Float32, cores),
        };
        run_generic_preserving_topology({ws1->down_partials, ws1->weights_tiled, *slot_meta_dst, y_accum}, prog);
    }

    template <typename ExecFn, typename PrepReduceFn, typename ReduceFn>
    void run_with_optional_trace(
        uint32_t mode,
        uint32_t scheduled_slots,
        uint64_t est_trace_bytes,
        ExecFn&& exec_fn,
        PrepReduceFn&& prep_reduce_fn,
        ReduceFn&& reduce_fn)
    {
        auto& cq = mesh->mesh_command_queue();
        TraceSlot* op_tr = nullptr;
        if (enable_trace && mode <= 4u) {
            const auto key = std::make_pair(mode, scheduled_slots);
            auto it = op_traces.find(key);
            if (it != op_traces.end()) op_tr = &it->second;
            else if (op_traces.size() < 256u) op_tr = &op_traces[key];
        }
        TraceSlot* red_tr = enable_trace ? &reduce_traces[mode] : nullptr;

        // Zero-overhead hot replay path when both op and reduce MeshTraces are pre-captured (100% of live decode!)
        if (enable_trace && op_tr && op_tr->id.has_value() && red_tr && red_tr->id.has_value()) {
            mesh->replay_mesh_trace(cq, *op_tr->id, false);
            mesh->replay_mesh_trace(cq, *red_tr->id, false);
            return;
        }

        TraceStorageContextGuard trace_alloc_guard;
        const bool red_ready = (!red_tr) || red_tr->id.has_value() || red_tr->skipped;
        if (op_tr && red_ready && op_tr->warmed && !op_tr->skipped) {
            if (!op_tr->id) {
                if (uint64_t(mesh->get_trace_buffers_size()) + est_trace_bytes + (16ULL << 20) <= uint64_t(trace_region_bytes)) {
                    cq.finish();
                    const auto tid = mesh->begin_mesh_trace(cq);
                    try {
                        exec_fn();
                        mesh->end_mesh_trace(cq, tid);
                    } catch (...) {
                        try { mesh->end_mesh_trace(cq, tid); } catch (...) {}
                        try { mesh->release_mesh_trace(tid); } catch (...) {}
                        throw;
                    }
                    op_tr->id = tid;
                } else {
                    op_tr->skipped = true;
                }
            }
            if (op_tr->id) mesh->replay_mesh_trace(cq, *op_tr->id, false);
            else           exec_fn();
        } else {
            exec_fn();
            if (op_tr && red_ready) op_tr->warmed = true;
        }

        if (red_tr && red_tr->warmed && !red_tr->skipped) {
            if (!red_tr->id) {
                if (uint64_t(mesh->get_trace_buffers_size()) + (8ULL << 20) <= uint64_t(trace_region_bytes)) {
                    cq.finish();
                    prep_reduce_fn();
                    cq.finish();
                    const auto tid = mesh->begin_mesh_trace(cq);
                    try {
                        reduce_fn();
                        mesh->end_mesh_trace(cq, tid);
                    } catch (...) {
                        try { mesh->end_mesh_trace(cq, tid); } catch (...) {}
                        try { mesh->release_mesh_trace(tid); } catch (...) {}
                        throw;
                    }
                    red_tr->id = tid;
                } else {
                    red_tr->skipped = true;
                }
            }
            if (red_tr->id) mesh->replay_mesh_trace(cq, *red_tr->id, false);
            else { prep_reduce_fn(); reduce_fn(); }
        } else {
            prep_reduce_fn();
            reduce_fn();
            if (red_tr) red_tr->warmed = true;
        }
    }

    void run_decode_small(
        const ResidentLayerBank& bank,
        uint32_t chunk_rows,
        bool input_is_wht_rotated,
        const int32_t row_slots[][DSV41_P150_MAX_SLOTS],
        const float row_weights[][DSV41_P150_MAX_SLOTS],
        const uint16_t* x_chunk_bf16,
        uint16_t* y_chunk_bf16)
    {
        const auto t_wall0 = std::chrono::steady_clock::now();
        struct SmallPair { uint16_t row; float weight; };
        std::array<SmallPair, 32> exp_pairs[DSV41_P150_NUM_EXPERTS];
        std::array<uint8_t, DSV41_P150_NUM_EXPERTS> exp_cnt{};
        std::array<uint16_t, DSV41_P150_NUM_EXPERTS> active_experts{};
        uint32_t p150_count = 0u;

        for (uint32_t r = 0; r < chunk_rows; ++r) {
            for (uint32_t s = 0; s < DSV41_P150_MAX_SLOTS; ++s) {
                const int32_t eid = row_slots[r][s];
                const float w = row_weights[r][s];
                if (eid >= 0 && uint32_t(eid) < num_experts && w != 0.0f) {
                    uint8_t& c = exp_cnt[uint32_t(eid)];
                    if (c == 0u) {
                        active_experts[p150_count++] = uint16_t(eid);
                        ++decode_expert_hits[bank.layer][uint32_t(eid)];
                    }
                    if (c < 32u) exp_pairs[uint32_t(eid)][c++] = SmallPair{uint16_t(r), w};
                }
            }
        }
        ++decode_layer_calls;

        if (p150_count == 0u) {
            std::memset(y_chunk_bf16, 0, size_t(chunk_rows) * DSV41_P150_H * sizeof(uint16_t));
            return;
        }
        // Canonical ascending expert order guarantees 100% bit-exact row0 invariance between M=1 and M=6/8!
        std::sort(active_experts.begin(), active_experts.begin() + p150_count);

        decode_total_p150_slots += p150_count;
        for (uint32_t i = 0; i < p150_count; ++i) if (is_hot_expert(bank, active_experts[i])) ++decode_hot_l1_hits;

        auto* x_tiles = static_cast<uint16_t*>(host_x_tilized.ptr);
        const auto& t_lut = tile_offset_lut();
        const uint32_t prev_dirty = dirty_mt0;
        dirty_mt0 = chunk_rows;

        if (e8_rans4_mode || input_is_wht_rotated) {
            // Sequential r-outer reads from hipHostRegister'd /dev/shm x_chunk_bf16 (full 64B cache-line bursts!)
            for (uint32_t r = 0u; r < chunk_rows; ++r) {
                const auto& row_off = t_lut[r];
                const uint32_t off0 = row_off[0];
                const uint32_t off16 = row_off[16];
                const uint16_t* sb_base = x_chunk_bf16 + size_t(r) * DSV41_P150_H;
                for (uint32_t kt = 0u; kt < 160u; ++kt) {
                    uint16_t* dst_tile = x_tiles + size_t(kt) * 1024u;
                    const uint16_t* sb = sb_base + size_t(kt) * 32u;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_tile + off0),
                                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_tile + off16),
                                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 16)));
                }
            }
            if (prev_dirty > chunk_rows) {
                const __m256i vzero = _mm256_setzero_si256();
                for (uint32_t r = chunk_rows; r < prev_dirty; ++r) {
                    const auto& row_off = t_lut[r];
                    const uint32_t off0 = row_off[0];
                    const uint32_t off16 = row_off[16];
                    for (uint32_t kt = 0u; kt < 160u; ++kt) {
                        uint16_t* dst_tile = x_tiles + size_t(kt) * 1024u;
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_tile + off0), vzero);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_tile + off16), vzero);
                    }
                }
            }
        } else {
            if (prev_dirty > chunk_rows) {
                const __m256i vzero = _mm256_setzero_si256();
                for (uint32_t kt = 0u; kt < 160u; ++kt) {
                    uint16_t* dst_tile = x_tiles + size_t(kt) * 1024u;
                    for (uint32_t r = chunk_rows; r < prev_dirty; ++r) {
                        const auto& row_off = t_lut[r];
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_tile + row_off[0]), vzero);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_tile + row_off[16]), vzero);
                    }
                }
            }
            avx_pool.parallel_rows(chunk_rows, [&](uint32_t r0, uint32_t r1) {
                alignas(32) uint16_t bf16_row[DSV41_P150_H];
                for (uint32_t r = r0; r < r1; ++r) {
                    const auto& row_off = t_lut[r];
                    rotate_row_avx2_to_bf16(x_chunk_bf16 + size_t(r) * DSV41_P150_H, bank.signs_h.data(), bf16_row);
                    const uint32_t off0 = row_off[0];
                    const uint32_t off16 = row_off[16];
                    for (uint32_t kt = 0; kt < 160u; ++kt) {
                        uint16_t* dst_tile = x_tiles + kt * 1024u;
                        const uint16_t* sb = bf16_row + kt * 32u;
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_tile + off0),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb)));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_tile + off16),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 16)));
                    }
                }
            });
        }

        const uint32_t scheduled_slots = choose_decode_slot_bucket(p150_count);
        auto* slot_u16 = static_cast<uint16_t*>(host_slot_ids.ptr);
        const uint32_t clear_end = std::min<uint32_t>(kMaxCompactSlots, std::max<uint32_t>(scheduled_slots, dirty_slot_u16));
        for (uint32_t i = p150_count; i < clear_end; ++i) slot_u16[i] = 0xFFFFu;
        for (uint32_t i = 0; i < p150_count; ++i) slot_u16[i] = active_experts[i];
        dirty_slot_u16 = p150_count;
        write_layer_desc_to_slot_ids(bank);

        const size_t weights_bytes = size_t(scheduled_slots) * 4096ULL;
        auto* w_f32 = static_cast<float*>(host_weights.ptr);
        std::memset(w_f32, 0, weights_bytes);
        for (uint32_t i = 0; i < p150_count; ++i) {
            const uint16_t eid = active_experts[i];
            const uint8_t cnt = exp_cnt[eid];
            float* dst_tile = w_f32 + size_t(i) * 1024u;
            for (uint8_t k = 0; k < cnt; ++k) {
                const auto& row_off = t_lut[exp_pairs[eid][k].row];
                const uint32_t o0 = row_off[0];
                const uint32_t o16 = row_off[16];
                const __m256 vw = _mm256_set1_ps(exp_pairs[eid][k].weight);
                _mm256_storeu_ps(dst_tile + o0,       _mm256_add_ps(_mm256_loadu_ps(dst_tile + o0),       vw));
                _mm256_storeu_ps(dst_tile + o0 + 8u,  _mm256_add_ps(_mm256_loadu_ps(dst_tile + o0 + 8u),  vw));
                _mm256_storeu_ps(dst_tile + o16,      _mm256_add_ps(_mm256_loadu_ps(dst_tile + o16),      vw));
                _mm256_storeu_ps(dst_tile + o16 + 8u, _mm256_add_ps(_mm256_loadu_ps(dst_tile + o16 + 8u), vw));
            }
        }

        const auto t_dp0 = std::chrono::steady_clock::now();
        const bool use_weights64 = (scheduled_slots <= CoreWorkspace1::kDecodeFastWeightSlots);
        const bool use_l1_p = (scheduled_slots <= CoreWorkspace1::kDecodeL1PartialsMaxSlots);
        auto& cq = mesh->mesh_command_queue();
        {
            const distributed::MeshCoordinateRange all_devs(mesh->shape());
            if (decode_x_bcast && bcast_traces[0].id.has_value()) {
                const distributed::MeshCoordinateRange hub_only(x16_coord, x16_coord);
                cq.enqueue_write_shard_to_sub_grid(ws1->x_decode_src.mesh_buffer(), host_x_tilized.ptr, hub_only, false, BufferRegion(0, 160u * 2048u));
                cq.enqueue_write_shard_to_sub_grid(ws1->slot_ids.mesh_buffer(), host_slot_ids.ptr, all_devs, false, BufferRegion(0, kSlotIdsBytes));
                auto& wt = use_weights64 ? ws1->weights_decode64 : ws1->weights_tiled;
                cq.enqueue_write_shard_to_sub_grid(wt.mesh_buffer(), host_weights.ptr, all_devs, false, BufferRegion(0, weights_bytes));
                mesh->replay_mesh_trace(cq, *bcast_traces[0].id, false);
            } else {
                cq.enqueue_write_shard_to_sub_grid(ws1->x_decode.mesh_buffer(), host_x_tilized.ptr, all_devs, false, BufferRegion(0, 160u * 2048u));
                cq.enqueue_write_shard_to_sub_grid(ws1->slot_ids.mesh_buffer(), host_slot_ids.ptr, all_devs, false, BufferRegion(0, kSlotIdsBytes));
                auto& wt = use_weights64 ? ws1->weights_decode64 : ws1->weights_tiled;
                cq.enqueue_write_shard_to_sub_grid(wt.mesh_buffer(), host_weights.ptr, all_devs, false, BufferRegion(0, weights_bytes));
            }
        }
        const auto t_dh1 = std::chrono::steady_clock::now();
        auto dtr_it = op_traces.find(std::make_pair(0u, scheduled_slots));
        const uint32_t dec_was_traced = (dtr_it != op_traces.end() && dtr_it->second.id.has_value()) ? 1u : 0u;

        run_with_optional_trace(
            0u, scheduled_slots,
            uint64_t((scheduled_slots + kBatchSlots - 1u) / kBatchSlots) * 98304ULL + (2ULL << 20),
            [&]() {
                for (uint32_t s = 0; s < scheduled_slots; s += kBatchSlots) {
                    const uint32_t bcnt = std::min<uint32_t>(kBatchSlots, scheduled_slots - s);
                    const bool out_bf16 = (s + bcnt >= scheduled_slots);
                    enqueue_hlut4_projection(bank, ws1->x_decode, bank.gate_pages,
                                             use_l1_p ? ws1->up_partials_l1 : ws1->up_partials,
                                             s, bcnt, 0u, 3u, use_l1_p);
                    if (e8_rans4_mode) enqueue_e8_lowrank_gu(bank, ws1->x_decode, s, bcnt, 0u, use_l1_p);
                    enqueue_swiglu_wht128(bank, bcnt, use_l1_p);
                    enqueue_hlut4_projection(bank, ws1->z_rot_bf16, bank.down_pages,
                                             use_l1_p ? ws1->down_partials_l1 : ws1->down_partials,
                                             s, bcnt, kNtTilesGu, 2u, use_l1_p);
                    if (e8_rans4_mode) enqueue_e8_lowrank_down(bank, s, bcnt, use_l1_p);
                    enqueue_ksplit_combine_decode(s, bcnt, use_weights64, out_bf16, use_l1_p);
                }
            },
            [&]() { for (auto& t : ws1->finish_decode) t = ttnn::Tensor(); },
            [&]() {
                ws1->finish_decode[0] = ttnn::all_reduce(
                    ws1->combined_bf16, 1, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ccl_topology());
            });

        const auto& out_tile = ws1->finish_decode[0];
        if (!ws1->borrowed_finish_decode0 || ws1->borrowed_finish_decode0.get() != &out_tile.mesh_buffer()) {
            ws1->borrowed_finish_decode0 = std::shared_ptr<distributed::MeshBuffer>(
                const_cast<distributed::MeshBuffer*>(&out_tile.mesh_buffer()), [](auto*) {});
        }
        cq.enqueue_read_shards(
            {distributed::ShardDataTransfer{x16_coord}
                 .host_data(host_out_rm.ptr)
                 .region(BufferRegion(0, 160u * 2048u))},
            ws1->borrowed_finish_decode0, true);
        const auto t_dr1 = std::chrono::steady_clock::now();
        // Sequential r-outer host AVX2 untilize into hipHostRegister'd /dev/shm y_chunk_bf16 (full 64B write-combining bursts!)
        const auto* src_tiles = static_cast<const uint16_t*>(host_out_rm.ptr);
        for (uint32_t r = 0u; r < chunk_rows; ++r) {
            const auto& row_off = t_lut[r];
            const uint32_t o0 = row_off[0];
            const uint32_t o16 = row_off[16];
            uint16_t* dst_row = y_chunk_bf16 + size_t(r) * DSV41_P150_H;
            for (uint32_t kt = 0u; kt < 160u; ++kt) {
                const uint16_t* st = src_tiles + size_t(kt) * 1024u;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_row + size_t(kt) * 32u),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + o0)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_row + size_t(kt) * 32u + 16u),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + o16)));
            }
        }
        const auto t_wall1 = std::chrono::steady_clock::now();

        ++dprof_calls;
        dprof_slots += p150_count;
        dprof_sched += scheduled_slots;
        dprof_traced += dec_was_traced;
        dprof_h2d_ms += std::chrono::duration<double, std::milli>(t_dh1 - t_dp0).count();
        dprof_dev_ms += std::chrono::duration<double, std::milli>(t_dr1 - t_dh1).count();
        dprof_wall_ms += std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
        const uint32_t report_stride = (dprof_prints < 3u) ? 40u : 400u;
        if (dprof_calls >= report_stride) {
            const double inv = 1.0 / double(dprof_calls);
            std::printf("[P150-DECODE-XRAY] %u calls (rows=%u) | avg ms/L: h2d=%.2f dev+red+d2h=%.2f wall=%.2f | slots=%.1f/%.1f traced=%u/%u trace_mib=%.1f\n",
                        dprof_calls, chunk_rows, dprof_h2d_ms * inv, dprof_dev_ms * inv,
                        dprof_wall_ms * inv,
                        double(dprof_slots) * inv, double(dprof_sched) * inv, dprof_traced, dprof_calls,
                        double(mesh->get_trace_buffers_size()) / 1048576.0);
            std::fflush(stdout);
            ++dprof_prints;
            dprof_calls = 0u; dprof_slots = 0u; dprof_sched = 0u; dprof_traced = 0u;
            dprof_h2d_ms = 0.0; dprof_dev_ms = 0.0; dprof_wall_ms = 0.0;
        }
    }

    void run_prefill_compact(
        const ResidentLayerBank& bank,
        uint32_t chunk_rows,
        bool input_is_wht_rotated,
        const int32_t row_slots[][DSV41_P150_MAX_SLOTS],
        const float row_weights[][DSV41_P150_MAX_SLOTS],
        const uint16_t* x_chunk_bf16,
        uint16_t* y_chunk_bf16)
    {
        struct RoutePair { uint16_t row; float weight; };
        std::array<std::vector<RoutePair>, DSV41_P150_NUM_EXPERTS> buckets;
        uint32_t total_pairs = 0;

        for (uint32_t r = 0; r < chunk_rows; ++r) {
            for (uint32_t s = 0; s < DSV41_P150_MAX_SLOTS; ++s) {
                const int32_t eid = row_slots[r][s];
                const float w = row_weights[r][s];
                if (eid >= 0 && uint32_t(eid) < num_experts && w != 0.0f) {
                    buckets[uint32_t(eid)].push_back(RoutePair{uint16_t(r), w});
                    ++total_pairs;
                }
            }
        }
        if (total_pairs == 0u) {
            std::memset(y_chunk_bf16, 0, size_t(chunk_rows) * DSV41_P150_H * sizeof(uint16_t));
            return;
        }

        const uint32_t mode = (chunk_rows <= 128u) ? 1u
                            : (chunk_rows <= 512u) ? 2u
                            : (chunk_rows <= 2048u) ? 3u : 4u;
        const uint32_t zero_rows = (mode == 1u) ? 128u : (mode == 2u ? 512u : (mode == 3u ? 2048u : 4096u));

        auto* dst_rm = static_cast<uint16_t*>(host_x_rm.ptr);
        const size_t x_rm_bytes = size_t(chunk_rows) * DSV41_P150_H * sizeof(uint16_t);
        if (e8_rans4_mode || input_is_wht_rotated) {
            std::memcpy(dst_rm, x_chunk_bf16, x_rm_bytes);
        } else {
            avx_pool.parallel_rows(chunk_rows, [&](uint32_t r0, uint32_t r1) {
                for (uint32_t r = r0; r < r1; ++r) {
                    rotate_row_avx2_to_bf16(
                        x_chunk_bf16 + size_t(r) * DSV41_P150_H, bank.signs_h.data(),
                        dst_rm + size_t(r) * DSV41_P150_H);
                }
            });
        }

        struct ExpertRun { uint16_t eid, next_off, rem_tiles; };
        std::vector<ExpertRun> runs;
        runs.reserve(num_experts);
        uint32_t total_compact_slots = 0u;
        for (uint32_t eid = 0; eid < num_experts; ++eid) {
            const size_t n = buckets[eid].size();
            if (n == 0u) continue;
            const uint16_t nt = uint16_t((n + 31u) / 32u);
            total_compact_slots += nt;
            prefill_expert_hits[bank.layer][eid] += nt;
            runs.push_back(ExpertRun{uint16_t(eid), 0u, nt});
        }
        std::sort(runs.begin(), runs.end(), [](const ExpertRun& a, const ExpertRun& b) {
            if (a.rem_tiles != b.rem_tiles) return a.rem_tiles > b.rem_tiles;
            return a.eid < b.eid;
        });

        struct PlacedTile { uint16_t eid, off, cnt; };
        std::vector<PlacedTile> placed;
        placed.reserve(total_compact_slots);
        uint32_t left_tiles = total_compact_slots;
        while (left_tiles > 0u) {
            uint32_t batch_rem = kBatchSlots;
            while (batch_rem > 0u && left_tiles > 0u) {
                int32_t best = -1;
                for (size_t idx = 0; idx < runs.size(); ++idx) {
                    if (runs[idx].rem_tiles > 0u && runs[idx].rem_tiles <= batch_rem) { best = int32_t(idx); break; }
                }
                if (best < 0) {
                    uint16_t mx = 0u;
                    for (size_t idx = 0; idx < runs.size(); ++idx) {
                        if (runs[idx].rem_tiles > mx) { mx = runs[idx].rem_tiles; best = int32_t(idx); }
                    }
                }
                if (best < 0) break;
                auto& er = runs[uint32_t(best)];
                const uint32_t take = std::min<uint32_t>(batch_rem, er.rem_tiles);
                const size_t tot_n = buckets[er.eid].size();
                for (uint32_t t = 0u; t < take; ++t) {
                    const uint16_t cnt = uint16_t(std::min<size_t>(32u, tot_n - er.next_off));
                    placed.push_back(PlacedTile{er.eid, er.next_off, cnt});
                    er.next_off = uint16_t(er.next_off + cnt);
                }
                er.rem_tiles = uint16_t(er.rem_tiles - take);
                batch_rem -= take;
                left_tiles -= take;
            }
        }

        // Split into <= kMaxCompactSlots waves if needed (rare >4096-row stress)
        if (placed.size() > kMaxCompactSlots) {
            const uint32_t half = chunk_rows / 2u;
            run_prefill_compact(bank, half, true, row_slots, row_weights, dst_rm, y_chunk_bf16);
            run_prefill_compact(bank, chunk_rows - half, true, row_slots + half, row_weights + half,
                                dst_rm + size_t(half) * DSV41_P150_H, y_chunk_bf16 + size_t(half) * DSV41_P150_H);
            return;
        }

        auto* slot_u16   = static_cast<uint16_t*>(host_slot_ids.ptr);
        auto* meta_bytes = static_cast<uint8_t*>(host_slot_meta.ptr);
        auto* w_f32      = static_cast<float*>(host_weights.ptr);
        for (uint32_t i = 0; i < kMaxCompactSlots; ++i) slot_u16[i] = 0xFFFFu;
        write_layer_desc_to_slot_ids(bank);

        const auto& t_lut = tile_offset_lut();
        const uint32_t active_slots = uint32_t(placed.size());
        const uint32_t mask_words = (chunk_rows + 63u) >> 6;
        std::array<uint64_t, 64> inflight_row_mask{}, tile_mask{};

        for (uint32_t s = 0; s < active_slots; ++s) {
            if ((s % kBatchSlots) == 0u) {
                for (uint32_t w = 0u; w < mask_words; ++w) inflight_row_mask[w] = 0ULL;
            }
            const auto& pt = placed[s];
            const auto& vec = buckets[pt.eid];
            for (uint32_t w = 0u; w < mask_words; ++w) tile_mask[w] = 0ULL;
            uint64_t overlap = 0ULL;
            for (uint32_t k = 0u; k < pt.cnt; ++k) {
                const uint16_t r = vec[pt.off + k].row;
                const uint32_t wi = r >> 6;
                const uint64_t bit = 1ULL << (r & 63u);
                tile_mask[wi] |= bit;
                overlap |= (inflight_row_mask[wi] & bit);
            }
            const uint32_t wait_barrier = ((s % kBatchSlots) > 0u && overlap != 0ULL) ? 1u : 0u;
            if (wait_barrier != 0u) {
                for (uint32_t w = 0u; w < mask_words; ++w) inflight_row_mask[w] = tile_mask[w];
            } else {
                for (uint32_t w = 0u; w < mask_words; ++w) inflight_row_mask[w] |= tile_mask[w];
            }

            slot_u16[s] = pt.eid;
            uint8_t* mptr = meta_bytes + size_t(s) * 128ULL;
            std::memset(mptr, 0, 128u);
            reinterpret_cast<uint32_t*>(mptr)[0] = pt.cnt;
            reinterpret_cast<uint32_t*>(mptr)[1] = wait_barrier;
            uint16_t* rptr = reinterpret_cast<uint16_t*>(mptr + 8u);

            float* wtile = w_f32 + size_t(s) * 1024ULL;
            std::memset(wtile, 0, 4096u);
            for (uint32_t k = 0; k < pt.cnt; ++k) {
                rptr[k] = vec[pt.off + k].row;
                const float wk = vec[pt.off + k].weight;
                const auto& row_off = t_lut[k];
                for (int c = 0; c < 32; ++c) wtile[row_off[c]] = wk;
            }
        }

        CompactPrefillArena& arena = (mode == 1u) ? *arena128 : (mode == 2u ? *arena512 : (mode == 3u ? *arena2048 : *arena4096));
        ttnn::Tensor& x_rm_src_cur = (mode <= 2u) ? *x_rm_src : (mode == 3u ? *x_rm_2048_src : *x_rm_4096_src);
        ttnn::Tensor& x_rm_dst_cur = (mode <= 2u) ? *x_rm_dst : (mode == 3u ? *x_rm_2048 : *x_rm_4096);
        const uint32_t x_bcast_idx = (mode <= 2u) ? 2u : (mode == 3u ? 3u : 4u);

        const uint32_t scheduled_slots = choose_compact_slot_bucket(active_slots, mode);
        if (scheduled_slots > active_slots) {
            std::memset(meta_bytes + size_t(active_slots) * 128ULL, 0, size_t(scheduled_slots - active_slots) * 128ULL);
            std::memset(w_f32 + size_t(active_slots) * 1024ULL, 0, size_t(scheduled_slots - active_slots) * 4096ULL);
        }

        auto& cq = mesh->mesh_command_queue();
        const distributed::MeshCoordinateRange all_devs(mesh->shape());
        dirty_slot_u16 = std::min<uint32_t>(kMaxCompactSlots, active_slots);
        if (x16_relay) {
            const distributed::MeshCoordinateRange hub_only(x16_coord, x16_coord);
            cq.enqueue_write_shard_to_sub_grid(x_rm_src_cur.mesh_buffer(), host_x_rm.ptr, hub_only, false, BufferRegion(0, x_rm_bytes));
            cq.enqueue_write_shard_to_sub_grid(ws1->slot_ids.mesh_buffer(), host_slot_ids.ptr, all_devs, false, BufferRegion(0, kSlotIdsBytes));
            cq.enqueue_write_shard_to_sub_grid(slot_meta_dst->mesh_buffer(), host_slot_meta.ptr, all_devs, false, BufferRegion(0, size_t(scheduled_slots) * 128ULL));
            cq.enqueue_write_shard_to_sub_grid(ws1->weights_tiled.mesh_buffer(), host_weights.ptr, all_devs, false, BufferRegion(0, size_t(scheduled_slots) * 4096ULL));
            if (bcast_traces[x_bcast_idx].id.has_value()) {
                mesh->replay_mesh_trace(cq, *bcast_traces[x_bcast_idx].id, false);
            } else {
                TraceStorageContextGuard trace_alloc_guard;
                if (x_bcast_idx == 2u)      run_bcast_prefill_untraced();
                else if (x_bcast_idx == 3u) run_bcast_prefill2048_untraced();
                else                        run_bcast_prefill4096_untraced();
            }
        } else {
            cq.enqueue_write_shard_to_sub_grid(x_rm_dst_cur.mesh_buffer(), host_x_rm.ptr, all_devs, false, BufferRegion(0, x_rm_bytes));
            cq.enqueue_write_shard_to_sub_grid(ws1->slot_ids.mesh_buffer(), host_slot_ids.ptr, all_devs, false, BufferRegion(0, kSlotIdsBytes));
            cq.enqueue_write_shard_to_sub_grid(slot_meta_dst->mesh_buffer(), host_slot_meta.ptr, all_devs, false, BufferRegion(0, size_t(scheduled_slots) * 128ULL));
            cq.enqueue_write_shard_to_sub_grid(ws1->weights_tiled.mesh_buffer(), host_weights.ptr, all_devs, false, BufferRegion(0, size_t(scheduled_slots) * 4096ULL));
        }

        run_with_optional_trace(
            mode, scheduled_slots,
            uint64_t((scheduled_slots + kBatchSlots - 1u) / kBatchSlots) * 114688ULL + (4ULL << 20),
            [&]() {
                enqueue_zero_pages(arena.y_accum_f32, zero_rows * 5u);
                for (uint32_t s = 0; s < scheduled_slots; s += kBatchSlots) {
                    const uint32_t bcnt = std::min<uint32_t>(kBatchSlots, scheduled_slots - s);
                    enqueue_compact_gather_tilize(x_rm_dst_cur, s, bcnt);
                    enqueue_hlut4_projection(bank, ws1->x_tilized, bank.gate_pages, ws1->up_partials, s, bcnt, 160u, 3u);
                    if (e8_rans4_mode) enqueue_e8_lowrank_gu(bank, ws1->x_tilized, s, bcnt, 160u, false);
                    enqueue_swiglu_wht128(bank, bcnt);
                    enqueue_hlut4_projection(bank, ws1->z_rot_bf16, bank.down_pages, ws1->down_partials, s, bcnt, kNtTilesGu, 2u);
                    if (e8_rans4_mode) enqueue_e8_lowrank_down(bank, s, bcnt, false);
                    enqueue_compact_scatter_combine(arena.y_accum_f32, s, bcnt);
                }
            },
            [&]() { for (auto& t : arena.finish_tensors) t = ttnn::Tensor(); },
            [&]() {
                const auto& mem_cfg = (arena.max_rows <= 128u) ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
                arena.finish_tensors[0] = ttnn::typecast(arena.y_accum_f32, DataType::BFLOAT16, mem_cfg);
                arena.finish_tensors[1] = ttnn::all_reduce(
                    arena.finish_tensors[0], 1, std::nullopt, mem_cfg, std::nullopt, ccl_topology());
            });

        const auto& out_rm = arena.finish_tensors[1];
        auto borrowed_out = std::shared_ptr<distributed::MeshBuffer>(
            const_cast<distributed::MeshBuffer*>(&out_rm.mesh_buffer()), [](auto*) {});
        cq.enqueue_read_shards(
            {distributed::ShardDataTransfer{x16_coord}
                 .host_data(host_out_rm.ptr)
                 .region(BufferRegion(0, x_rm_bytes))},
            borrowed_out, true);
        std::memcpy(y_chunk_bf16, host_out_rm.ptr, x_rm_bytes);
    }
};

P150Dsv41Engine::P150Dsv41Engine(
    const std::string& experts_dir,
    const std::string& kernels_dir,
    bool enable_trace,
    const std::string& router_perm_path,
    uint32_t hot_l1_shards,
    bool x16_relay,
    bool use_ring_fabric,
    bool e8_rans4_mode,
    uint32_t expert_base,
    uint32_t num_experts)
    : impl_(std::make_unique<Impl>(experts_dir, kernels_dir, enable_trace, router_perm_path, hot_l1_shards,
                                   x16_relay, use_ring_fabric, e8_rans4_mode, expert_base, num_experts))
{}

P150Dsv41Engine::~P150Dsv41Engine() = default;

void P150Dsv41Engine::set_x16_relay(bool enabled) noexcept { impl_->x16_relay = enabled; }
bool P150Dsv41Engine::x16_relay_enabled() const noexcept { return impl_->x16_relay; }
uint32_t P150Dsv41Engine::active_hot_l1_shards() const noexcept { return impl_->num_hot_shards; }
bool P150Dsv41Engine::ensure_layer_loaded(uint32_t layer) { return impl_->ensure_layer_loaded(layer); }

uint32_t P150Dsv41Engine::load_available_layers(uint32_t max_layers) {
    uint32_t cnt = 0;
    const uint32_t lim = std::min<uint32_t>(max_layers, DSV41_P150_NUM_LAYERS);
    for (uint32_t l = 0; l < lim; ++l) {
        if (impl_->ensure_layer_loaded(l)) ++cnt;
    }
    if (impl_->current_hot_assignments.empty() && cnt > 0u) impl_->seed_initial_hot_experts();
    if (cnt > 0u) impl_->capture_reduce_traces_once();
    return cnt;
}

uint64_t P150Dsv41Engine::loaded_layers_mask() const noexcept { return impl_->loaded_mask; }
size_t P150Dsv41Engine::persistent_l1_bytes_per_card() const noexcept { return impl_->workspace_l1_bytes_per_card(); }

uint64_t P150Dsv41Engine::forward_moe(
    uint32_t layer,
    uint32_t rows,
    bool input_is_wht_rotated,
    const int32_t row_slots[][DSV41_P150_MAX_SLOTS],
    const float row_weights[][DSV41_P150_MAX_SLOTS],
    const uint16_t* x_in_bf16,
    uint16_t* y_out_bf16)
{
    if (rows == 0u || rows > DSV41_P150_MAX_ROWS) {
        throw std::invalid_argument("forward_moe: invalid rows=" + std::to_string(rows));
    }
    if (!impl_->ensure_layer_loaded(layer)) {
        throw std::runtime_error("forward_moe: layer not available on disk: " + std::to_string(layer));
    }
    const auto& bank = *impl_->layers[layer];
    const auto t0 = std::chrono::steady_clock::now();
    if (rows <= 32u) {
        impl_->run_decode_small(bank, rows, input_is_wht_rotated, row_slots, row_weights, x_in_bf16, y_out_bf16);
    } else {
        impl_->run_prefill_compact(bank, rows, input_is_wht_rotated, row_slots, row_weights, x_in_bf16, y_out_bf16);
    }
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
}

namespace {

void cpu_ref_hlut4_expert_f64(
    const Hlut4Tile32x32* w1,
    const Hlut4Tile32x32* w3,
    const Hlut4Tile32x32* w2,
    const float lv[8],
    const std::vector<uint64_t>& signs_i,
    const float* x_rot,
    float weight,
    std::vector<double>& y_acc)
{
    auto matvec = [&](const Hlut4Tile32x32* tiles, int N, int K, const float* x, std::vector<float>& out) {
        out.assign(size_t(N), 0.0f);
        const int nt_cnt = N / 32, kt_cnt = K / 32;
        for (int nt = 0; nt < nt_cnt; ++nt) {
            for (int r = 0; r < 32; ++r) {
                double s = 0.0;
                for (int kt = 0; kt < kt_cnt; ++kt) {
                    const auto& t = tiles[size_t(nt) * size_t(kt_cnt) + size_t(kt)];
                    for (int c = 0; c < 32; ++c) {
                        s += double(hlut4_dequant_elem(t, r, c, lv)) * double(x[kt * 32 + c]);
                    }
                }
                out[size_t(nt * 32 + r)] = float(s);
            }
        }
    };
    std::vector<float> g, u;
    matvec(w1, kDsv41Inter, kDsv41Hidden, x_rot, g);
    matvec(w3, kDsv41Inter, kDsv41Hidden, x_rot, u);
    std::vector<float> z(kDsv41Inter);
    for (int i = 0; i < kDsv41Inter; ++i) z[size_t(i)] = dsv41_swiglu_scalar(g[size_t(i)], u[size_t(i)]);
    for (int b = 0; b < kDsv41Inter / 128; ++b) wht128_block(z.data() + size_t(b) * 128u, &signs_i[size_t(b) * 2u]);
    std::vector<float> d;
    matvec(w2, kDsv41Hidden, kDsv41Inter, z.data(), d);
    for (int h = 0; h < kDsv41Hidden; ++h) y_acc[size_t(h)] += double(weight) * double(d[size_t(h)]);
}

}  // namespace

bool P150Dsv41Engine::selfcheck_layer(uint32_t layer) {
    if (!ensure_layer_loaded(layer)) {
        std::fprintf(stderr, "[P150_SELFCHECK] Layer %u not found in %s\n", layer, impl_->experts_hlut4_dir.c_str());
        return false;
    }
    impl_->capture_reduce_traces_once();
    const auto saved_hot = impl_->current_hot_assignments;
    const bool saved_relay = impl_->x16_relay;
    const auto& bank = *impl_->layers[layer];

    SafetensorsMmap st(bank.st_path);
    const bool is_e8 = impl_->e8_rans4_mode;
    const uint32_t nexp = impl_->num_experts;
    const Hlut4Tile32x32* w1_all = nullptr;
    const Hlut4Tile32x32* w3_all = nullptr;
    const Hlut4Tile32x32* w2_all = nullptr;
    const auto lv = hlut4_levels_f32();
    std::optional<std::array<E8Rans4ProjView, 3>> e8_views;
    if (is_e8) {
        e8_views.emplace(std::array<E8Rans4ProjView, 3>{
            open_e8_proj_view(st, "w1"),
            open_e8_proj_view(st, "w3"),
            open_e8_proj_view(st, "w2")
        });
    } else {
        w1_all = reinterpret_cast<const Hlut4Tile32x32*>(st.tensor_bytes("hlut4.w1_tiles"));
        w3_all = reinterpret_cast<const Hlut4Tile32x32*>(st.tensor_bytes("hlut4.w3_tiles"));
        w2_all = reinterpret_cast<const Hlut4Tile32x32*>(st.tensor_bytes("hlut4.w2_tiles"));
    }

    // Deterministic row 0 shared across M in {1, 6, 8, 256} for exact row0 parity check!
    std::vector<uint16_t> x0_bf16(DSV41_P150_H), x0_rot_bf16(DSV41_P150_H);
    {
        uint64_t rng0 = 0x9E3779B97F4A7C15ULL;
        auto nf = [&]() {
            rng0 ^= rng0 >> 12; rng0 ^= rng0 << 25; rng0 ^= rng0 >> 27;
            const uint64_t u = rng0 * 0x2545F4914F6CDD1DULL;
            return (float(int32_t(u >> 40)) / float(1 << 23)) - 0.5f;
        };
        for (uint32_t j = 0; j < DSV41_P150_H; ++j) x0_bf16[j] = f32_to_bf16_rne(nf());
        if (is_e8) x0_rot_bf16 = x0_bf16;
        else       rotate_row_avx2_to_bf16(x0_bf16.data(), bank.signs_h.data(), x0_rot_bf16.data());
    }
    std::vector<uint16_t> y_m1_row0(DSV41_P150_H, 0u);

    const uint32_t test_batches[] = {1u, 6u, 8u, 256u};
    bool all_ok = true;
    uint32_t stale_reads = 0u;

    for (uint32_t M : test_batches) {
        std::vector<uint16_t> x_bf16(size_t(M) * DSV41_P150_H);
        std::vector<uint16_t> x_rot_bf16(size_t(M) * DSV41_P150_H);
        std::vector<uint16_t> x_neg_rot_bf16(size_t(M) * DSV41_P150_H);
        std::vector<uint16_t> y_base(size_t(M) * DSV41_P150_H, 0);
        std::vector<uint16_t> y_bf16(size_t(M) * DSV41_P150_H, 0);
        std::vector<uint16_t> y_neg_bf16(size_t(M) * DSV41_P150_H, 0);
        std::vector<std::array<int32_t, DSV41_P150_MAX_SLOTS>> slots_v(M);
        std::vector<std::array<float, DSV41_P150_MAX_SLOTS>> weights_v(M);

        uint64_t rng = 0x123456789ABCDEF0ULL ^ M;
        auto next_f = [&]() {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const uint64_t u = rng * 0x2545F4914F6CDD1DULL;
            return (float(int32_t(u >> 40)) / float(1 << 23)) - 0.5f;
        };

        for (uint32_t r = 0; r < M; ++r) {
            if (r == 0u) {
                std::memcpy(x_bf16.data(), x0_bf16.data(), DSV41_P150_H * sizeof(uint16_t));
                std::memcpy(x_rot_bf16.data(), x0_rot_bf16.data(), DSV41_P150_H * sizeof(uint16_t));
            } else {
                for (uint32_t j = 0; j < DSV41_P150_H; ++j) {
                    x_bf16[size_t(r) * DSV41_P150_H + j] = f32_to_bf16_rne(next_f());
                }
                if (is_e8) {
                    std::memcpy(x_rot_bf16.data() + size_t(r) * DSV41_P150_H,
                                x_bf16.data() + size_t(r) * DSV41_P150_H, DSV41_P150_H * sizeof(uint16_t));
                } else {
                    rotate_row_avx2_to_bf16(
                        x_bf16.data() + size_t(r) * DSV41_P150_H,
                        bank.signs_h.data(),
                        x_rot_bf16.data() + size_t(r) * DSV41_P150_H);
                }
            }
            for (uint32_t j = 0; j < DSV41_P150_H; ++j) {
                const uint16_t b = x_rot_bf16[size_t(r) * DSV41_P150_H + j];
                x_neg_rot_bf16[size_t(r) * DSV41_P150_H + j] = uint16_t(b ^ 0x8000u);
            }
            slots_v[r].fill(-1);
            weights_v[r].fill(0.0f);
            slots_v[r][0] = int32_t((r * 7u + 0u) % nexp);
            slots_v[r][1] = int32_t((r * 7u + (41u % nexp)) % nexp);
            slots_v[r][2] = int32_t((r * 7u + (97u % nexp)) % nexp);
            weights_v[r][0] = 0.55f;
            weights_v[r][1] = 0.30f;
            weights_v[r][2] = 0.15f;
        }

        const auto* slots_ptr   = reinterpret_cast<const int32_t(*)[DSV41_P150_MAX_SLOTS]>(slots_v.data());
        const auto* weights_ptr = reinterpret_cast<const float(*)[DSV41_P150_MAX_SLOTS]>(weights_v.data());

        // 1. Baseline GDDR6 + all_devs write
        impl_->x16_relay = false;
        impl_->apply_hot_assignments({{uint16_t(layer), uint16_t(nexp - 1u)}});
        (void)forward_moe(layer, M, false, slots_ptr, weights_ptr, x_bf16.data(), y_base.data());

        // 2. Active x16_relay ({0,1} 01:00.0 hub) + hot L1 pinned + MeshTrace + stale-read guard
        impl_->x16_relay = saved_relay;
        impl_->apply_hot_assignments({{uint16_t(layer), 0u}, {uint16_t(layer), uint16_t(41u % nexp)}, {uint16_t(layer), uint16_t(97u % nexp)}});
        (void)forward_moe(layer, M, true, slots_ptr, weights_ptr, x_rot_bf16.data(), y_bf16.data());
        (void)forward_moe(layer, M, true, slots_ptr, weights_ptr, x_neg_rot_bf16.data(), y_neg_bf16.data());
        const uint64_t lat_ns = forward_moe(layer, M, true, slots_ptr, weights_ptr, x_rot_bf16.data(), y_bf16.data());

        if (y_neg_bf16 == y_bf16) ++stale_reads;

        if (M == 1u) {
            std::memcpy(y_m1_row0.data(), y_bf16.data(), DSV41_P150_H * sizeof(uint16_t));
        }
        const bool row0_bit_exact = (std::memcmp(y_m1_row0.data(), y_bf16.data(), DSV41_P150_H * sizeof(uint16_t)) == 0);

        uint32_t nonfinite = 0;
        double pdot = 0.0, pna = 0.0, pnb = 0.0;
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t j = 0; j < DSV41_P150_H; ++j) {
                const float v  = bf16_to_f32(y_bf16[size_t(r) * DSV41_P150_H + j]);
                const float vb = bf16_to_f32(y_base[size_t(r) * DSV41_P150_H + j]);
                if (!std::isfinite(v)) ++nonfinite;
                pdot += double(v) * double(vb);
                pna  += double(v) * double(v);
                pnb  += double(vb) * double(vb);
            }
        }
        const double cos_parity = (pna > 0.0 && pnb > 0.0) ? (pdot / (std::sqrt(pna) * std::sqrt(pnb))) : 1.0;

        // Exact FP64 WHT128-HLUT4 SwiGLU10 reference on boundary & interior rows!
        std::vector<uint32_t> check_rows;
        if (M <= 8u) {
            for (uint32_t r = 0; r < M; ++r) check_rows.push_back(r);
        } else {
            check_rows = {0u, 1u, 31u, 32u, M / 2u, M - 1u};
        }

        double min_row_cos = 1.0;
        for (uint32_t r : check_rows) {
            std::vector<float> xr(DSV41_P150_H);
            for (uint32_t j = 0; j < DSV41_P150_H; ++j) xr[j] = bf16_to_f32(x_rot_bf16[size_t(r) * DSV41_P150_H + j]);
            std::vector<double> y_ref(DSV41_P150_H, 0.0);
            for (uint32_t s = 0; s < 3u; ++s) {
                const uint32_t raw_eid = bank.raw_eids[uint32_t(slots_v[r][s])];
                if (is_e8) {
                    cpu_ref_e8_expert_f64((*e8_views)[0], (*e8_views)[1], (*e8_views)[2],
                                          raw_eid, xr.data(), weights_v[r][s], y_ref);
                } else {
                    cpu_ref_hlut4_expert_f64(
                        w1_all + uint64_t(raw_eid) * kDsv41Hlut4TilesPerProjFull,
                        w3_all + uint64_t(raw_eid) * kDsv41Hlut4TilesPerProjFull,
                        w2_all + uint64_t(raw_eid) * kDsv41Hlut4TilesPerProjFull,
                        lv.data(), bank.signs_i, xr.data(), weights_v[r][s], y_ref);
                }
            }
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (uint32_t j = 0; j < DSV41_P150_H; ++j) {
                const double a = y_ref[j];
                const double b = double(bf16_to_f32(y_bf16[size_t(r) * DSV41_P150_H + j]));
                dot += a * b; na += a * a; nb += b * b;
            }
            const double c = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
            min_row_cos = std::min(min_row_cos, c);
        }

        // row0 bit-exact applies strictly across decode path (M in {1,6,8}); compact prefill M=256 accumulates in FP32 via scatter
        // Native E8-RANS4->BFP8_B matches exact FP64 Bfp8_b math to 3 ppm (~0.9999223 vs 0.9999256 CPU Bfp8_b floor; 38.1 dB vs 21.19 dB E8 grid)
        const double cos_gate = is_e8 ? 0.99990 : 0.99995;
        const bool row0_ok = (M <= 32u) ? row0_bit_exact : (min_row_cos >= cos_gate);
        const bool pass = (nonfinite == 0u) && (stale_reads == 0u) && (cos_parity >= 0.99999) &&
                          (min_row_cos >= cos_gate) && row0_ok;
        std::printf("[P150_SELFCHECK] layer=%u M=%3u | nonfinite=%u stale=%u l1_vs_dram_cos=%.7f min_cos_vs_fp64=%.7f row0_exact=%d lat=%.3f ms/L -> %s\n",
                    layer, M, nonfinite, stale_reads, cos_parity, min_row_cos, int(row0_bit_exact), double(lat_ns) * 1e-6, pass ? "PASS" : "FAIL");
        std::fflush(stdout);
        all_ok = all_ok && pass;
    }

    impl_->x16_relay = saved_relay;
    for (auto& row : impl_->decode_expert_hits) row.fill(0ULL);
    for (auto& row : impl_->prefill_expert_hits) row.fill(0ULL);
    impl_->decode_layer_calls = 0ULL;
    impl_->decode_total_p150_slots = 0ULL;
    impl_->decode_hot_l1_hits = 0ULL;
    if (!saved_hot.empty()) impl_->apply_hot_assignments(saved_hot);
    return all_ok;
}

bool P150Dsv41Engine::bench_ring_delta(uint32_t layer, const std::string& dump_bf16_path, const std::string& json_out_path) {
    if (!ensure_layer_loaded(layer)) {
        std::fprintf(stderr, "[P150_RING_BENCH] Layer %u not found in %s\n", layer, impl_->experts_hlut4_dir.c_str());
        return false;
    }
    impl_->capture_reduce_traces_once();
    const auto saved_hot = impl_->current_hot_assignments;
    const auto& bank = *impl_->layers[layer];

    SafetensorsMmap st(bank.st_path);
    const bool is_e8 = impl_->e8_rans4_mode;
    const uint32_t nexp = impl_->num_experts;
    const Hlut4Tile32x32* w1_all = nullptr;
    const Hlut4Tile32x32* w3_all = nullptr;
    const Hlut4Tile32x32* w2_all = nullptr;
    const auto lv = hlut4_levels_f32();
    std::optional<std::array<E8Rans4ProjView, 3>> e8_views;
    if (is_e8) {
        e8_views.emplace(std::array<E8Rans4ProjView, 3>{
            open_e8_proj_view(st, "w1"),
            open_e8_proj_view(st, "w3"),
            open_e8_proj_view(st, "w2")
        });
    } else {
        w1_all = reinterpret_cast<const Hlut4Tile32x32*>(st.tensor_bytes("hlut4.w1_tiles"));
        w3_all = reinterpret_cast<const Hlut4Tile32x32*>(st.tensor_bytes("hlut4.w3_tiles"));
        w2_all = reinterpret_cast<const Hlut4Tile32x32*>(st.tensor_bytes("hlut4.w2_tiles"));
    }

    // Deterministic row 0 shared across all batches for exact row0 parity check
    std::vector<uint16_t> x0_bf16(DSV41_P150_H), x0_rot_bf16(DSV41_P150_H);
    {
        uint64_t rng0 = 0x9E3779B97F4A7C15ULL;
        auto nf = [&]() {
            rng0 ^= rng0 >> 12; rng0 ^= rng0 << 25; rng0 ^= rng0 >> 27;
            const uint64_t u = rng0 * 0x2545F4914F6CDD1DULL;
            return (float(int32_t(u >> 40)) / float(1 << 23)) - 0.5f;
        };
        for (uint32_t j = 0; j < DSV41_P150_H; ++j) x0_bf16[j] = f32_to_bf16_rne(nf());
        if (is_e8) x0_rot_bf16 = x0_bf16;
        else       rotate_row_avx2_to_bf16(x0_bf16.data(), bank.signs_h.data(), x0_rot_bf16.data());
    }
    std::vector<uint16_t> y_m1_row0(DSV41_P150_H, 0u);

    std::ofstream dump_ofs;
    if (!dump_bf16_path.empty()) {
        dump_ofs.open(dump_bf16_path, std::ios::binary | std::ios::trunc);
        if (!dump_ofs) {
            std::fprintf(stderr, "[P150_RING_BENCH] Cannot open dump file: %s\n", dump_bf16_path.c_str());
            return false;
        }
    }

    impl_->apply_hot_assignments({{uint16_t(layer), 0u}, {uint16_t(layer), uint16_t(41u % nexp)}, {uint16_t(layer), uint16_t(97u % nexp)}});

    struct BatchResult {
        uint32_t M = 0;
        double median_ms = 0.0;
        double min_ms = 0.0;
        double min_cos_vs_fp64 = 1.0;
        bool row0_bit_exact_m1 = false;
        uint32_t nonfinite = 0;
        bool pass = false;
    };
    const uint32_t batches[] = {1u, 6u, 8u, 64u, 256u, 2048u};
    std::vector<BatchResult> results;
    bool all_ok = true;

    for (uint32_t M : batches) {
        std::vector<uint16_t> x_bf16(size_t(M) * DSV41_P150_H);
        std::vector<uint16_t> x_rot_bf16(size_t(M) * DSV41_P150_H);
        std::vector<uint16_t> y_bf16(size_t(M) * DSV41_P150_H, 0u);
        std::vector<std::array<int32_t, DSV41_P150_MAX_SLOTS>> slots_v(M);
        std::vector<std::array<float, DSV41_P150_MAX_SLOTS>> weights_v(M);

        uint64_t rng = 0x123456789ABCDEF0ULL ^ M;
        auto next_f = [&]() {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const uint64_t u = rng * 0x2545F4914F6CDD1DULL;
            return (float(int32_t(u >> 40)) / float(1 << 23)) - 0.5f;
        };

        for (uint32_t r = 0; r < M; ++r) {
            if (r == 0u) {
                std::memcpy(x_bf16.data(), x0_bf16.data(), DSV41_P150_H * sizeof(uint16_t));
                std::memcpy(x_rot_bf16.data(), x0_rot_bf16.data(), DSV41_P150_H * sizeof(uint16_t));
            } else {
                for (uint32_t j = 0; j < DSV41_P150_H; ++j) {
                    x_bf16[size_t(r) * DSV41_P150_H + j] = f32_to_bf16_rne(next_f());
                }
                if (is_e8) {
                    std::memcpy(x_rot_bf16.data() + size_t(r) * DSV41_P150_H,
                                x_bf16.data() + size_t(r) * DSV41_P150_H, DSV41_P150_H * sizeof(uint16_t));
                } else {
                    rotate_row_avx2_to_bf16(
                        x_bf16.data() + size_t(r) * DSV41_P150_H,
                        bank.signs_h.data(),
                        x_rot_bf16.data() + size_t(r) * DSV41_P150_H);
                }
            }
            slots_v[r].fill(-1);
            weights_v[r].fill(0.0f);
            slots_v[r][0] = int32_t((r * 7u + 0u) % nexp);
            slots_v[r][1] = int32_t((r * 7u + (41u % nexp)) % nexp);
            slots_v[r][2] = int32_t((r * 7u + (97u % nexp)) % nexp);
            weights_v[r][0] = 0.55f;
            weights_v[r][1] = 0.30f;
            weights_v[r][2] = 0.15f;
        }

        const auto* slots_ptr   = reinterpret_cast<const int32_t(*)[DSV41_P150_MAX_SLOTS]>(slots_v.data());
        const auto* weights_ptr = reinterpret_cast<const float(*)[DSV41_P150_MAX_SLOTS]>(weights_v.data());

        // 2 warmup calls (triggers MeshTrace capture on first prefill bucket, replays on second)
        (void)forward_moe(layer, M, true, slots_ptr, weights_ptr, x_rot_bf16.data(), y_bf16.data());
        (void)forward_moe(layer, M, true, slots_ptr, weights_ptr, x_rot_bf16.data(), y_bf16.data());

        const int iters = (M >= 2048u) ? 5 : 9;
        std::vector<double> times_ms;
        times_ms.reserve(size_t(iters));
        for (int it = 0; it < iters; ++it) {
            const uint64_t ns = forward_moe(layer, M, true, slots_ptr, weights_ptr, x_rot_bf16.data(), y_bf16.data());
            times_ms.push_back(double(ns) * 1e-6);
        }
        std::sort(times_ms.begin(), times_ms.end());
        const double med_ms = times_ms[times_ms.size() / 2u];
        const double min_ms = times_ms.front();

        if (M == 1u) {
            std::memcpy(y_m1_row0.data(), y_bf16.data(), DSV41_P150_H * sizeof(uint16_t));
        }
        const bool row0_exact = (std::memcmp(y_m1_row0.data(), y_bf16.data(), DSV41_P150_H * sizeof(uint16_t)) == 0);

        uint32_t nonfinite = 0u;
        for (uint16_t v : y_bf16) {
            if (!std::isfinite(bf16_to_f32(v))) ++nonfinite;
        }

        std::vector<uint32_t> check_rows;
        if (M <= 8u) {
            for (uint32_t r = 0; r < M; ++r) check_rows.push_back(r);
        } else {
            check_rows = {0u, 1u, 31u, 32u, M / 2u, M - 1u};
        }
        double min_row_cos = 1.0;
        for (uint32_t r : check_rows) {
            std::vector<float> xr(DSV41_P150_H);
            for (uint32_t j = 0; j < DSV41_P150_H; ++j) xr[j] = bf16_to_f32(x_rot_bf16[size_t(r) * DSV41_P150_H + j]);
            std::vector<double> y_ref(DSV41_P150_H, 0.0);
            for (uint32_t s = 0; s < 3u; ++s) {
                const uint32_t raw_eid = bank.raw_eids[uint32_t(slots_v[r][s])];
                if (is_e8) {
                    cpu_ref_e8_expert_f64((*e8_views)[0], (*e8_views)[1], (*e8_views)[2],
                                          raw_eid, xr.data(), weights_v[r][s], y_ref);
                } else {
                    cpu_ref_hlut4_expert_f64(
                        w1_all + uint64_t(raw_eid) * kDsv41Hlut4TilesPerProjFull,
                        w3_all + uint64_t(raw_eid) * kDsv41Hlut4TilesPerProjFull,
                        w2_all + uint64_t(raw_eid) * kDsv41Hlut4TilesPerProjFull,
                        lv.data(), bank.signs_i, xr.data(), weights_v[r][s], y_ref);
                }
            }
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (uint32_t j = 0; j < DSV41_P150_H; ++j) {
                const double a = y_ref[j];
                const double b = double(bf16_to_f32(y_bf16[size_t(r) * DSV41_P150_H + j]));
                dot += a * b; na += a * a; nb += b * b;
            }
            const double c = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
            min_row_cos = std::min(min_row_cos, c);
        }

        if (dump_ofs.is_open()) {
            const uint32_t hdr[2] = {M, DSV41_P150_H};
            dump_ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            dump_ofs.write(reinterpret_cast<const char*>(y_bf16.data()),
                           std::streamsize(y_bf16.size() * sizeof(uint16_t)));
        }

        const double cos_gate = is_e8 ? 0.99990 : 0.99995;
        const bool row0_ok = (M <= 32u) ? row0_exact : true;
        const bool pass = (nonfinite == 0u) && (min_row_cos >= cos_gate) && row0_ok;
        all_ok = all_ok && pass;
        results.push_back(BatchResult{M, med_ms, min_ms, min_row_cos, row0_exact, nonfinite, pass});
        std::printf("[P150_RING_BENCH] fabric=%s layer=%u M=%4u | med=%.3f ms/L min=%.3f ms/L | min_cos_vs_fp64=%.7f row0_exact=%d nf=%u -> %s\n",
                    impl_->use_ring_fabric ? "FABRIC_1D_RING" : "FABRIC_1D",
                    layer, M, med_ms, min_ms, min_row_cos, int(row0_exact), nonfinite, pass ? "PASS" : "FAIL");
        std::fflush(stdout);
    }

    if (!json_out_path.empty()) {
        std::ofstream jf(json_out_path, std::ios::trunc);
        if (!jf) {
            std::fprintf(stderr, "[P150_RING_BENCH] Cannot open JSON output: %s\n", json_out_path.c_str());
            return false;
        }
        jf << "{\n"
           << "  \"fabric_config\": \"" << (impl_->use_ring_fabric ? "FabricConfig::FABRIC_1D_RING" : "FabricConfig::FABRIC_1D") << "\",\n"
           << "  \"ccl_topology\": \"" << (impl_->use_ring_fabric ? "Topology::Ring" : "Topology::Linear") << "\",\n"
           << "  \"layer\": " << layer << ",\n"
           << "  \"hot_l1_shards_per_card\": " << impl_->num_hot_shards << ",\n"
           << "  \"trace_used_mib\": " << (double(impl_->mesh->get_trace_buffers_size()) / 1048576.0) << ",\n"
           << "  \"trace_region_mib\": " << (double(impl_->trace_region_bytes) / 1048576.0) << ",\n"
           << "  \"all_pass\": " << (all_ok ? "true" : "false") << ",\n"
           << "  \"batches\": [\n";
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            char line[384];
            std::snprintf(line, sizeof(line),
                "    {\"M\": %u, \"median_ms_per_layer\": %.4f, \"min_ms_per_layer\": %.4f, \"min_cos_vs_fp64\": %.8f, \"row0_bit_exact_m1\": %s, \"nonfinite\": %u, \"pass\": %s}%s\n",
                r.M, r.median_ms, r.min_ms, r.min_cos_vs_fp64,
                r.row0_bit_exact_m1 ? "true" : "false", r.nonfinite,
                r.pass ? "true" : "false", (i + 1 < results.size()) ? "," : "");
            jf << line;
        }
        jf << "  ]\n}\n";
    }

    if (!saved_hot.empty()) impl_->apply_hot_assignments(saved_hot);
    return all_ok;
}

}  // namespace dsv41
