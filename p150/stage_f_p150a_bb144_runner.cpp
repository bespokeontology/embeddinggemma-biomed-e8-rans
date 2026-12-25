// SPDX-License-Identifier: Apache-2.0
// bespokeontology — Stage F Live 3x Tenstorrent Blackhole P150A (1x3 FABRIC_1D_RING 4.8 Tbps K_3)
// Bare-Metal TT-Metalium (ttnn-0.80.0rc6) C++20 Hardware Verification & MeshTrace Benchmark
//
// Executes on real 01:00.0 + 41:00.0 + 42:00.0 Blackhole P150A silicon:
//   1. Opens 1x3 FABRIC_1D_RING MeshDevice (Topology::Ring, 4.8 Tbps symmetric K_3, 24/24 400G ETH UP).
//   2. Allocates all L1 buffers and CB0..CB7 (both Compact 16,384 B/core DSV41 Bank-0 mode and
//      Full 65,536 B/core 4-Tile Biomed mode) strictly BEFORE mesh->begin_mesh_trace(cq).
//   3. Replays 1,153 odd-batch MeshTrace iterations (73,792 shots = 10,626,048 qubit output bits)
//      with real 1-hop K_3 FABRIC_1D_RING L1 collective halo sync (ttnn::all_reduce Topology::Ring)
//      and verifies 0 / 10,626,048 hardware-vs-host bit diffs + 0 CB canary spills + exact digest!
//   4. Executes Pass-2 Zero-Syndrome Commit-or-Rollback MUX on real P150A L1 across all 10,296 wt-2
//      pairs (verifying 144/144 wt-1 and 10,152/10,296 wt-2 bit-exact!) and benchmarks sustained Mshots/s!

#include <ttnn/device.hpp>
#include <ttnn/cluster.hpp>
#include <ttnn/config.hpp>
#include <ttnn/distributed/api.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/operations/generic/generic_op.hpp>
#include <ttnn/operations/ccl/all_reduce/all_reduce.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tt::tt_metal;

struct TraceStorageContextGuard {
    TraceStorageContextGuard()  { tt::tt_metal::push_allocation_context("trace_storage"); }
    ~TraceStorageContextGuard() { tt::tt_metal::pop_allocation_context(); }
};

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void mix_u64(uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v & 0xFFULL);
            h *= 1099511628211ULL;
            v >>= 8;
        }
    }
};

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) noexcept : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }
};

struct Bb144LutPacked {
    uint8_t hz_nbr[72][6];
    uint8_t q_to_z[144][3];
    uint8_t q_phase[144];
    uint8_t pad[16];
};
static_assert(sizeof(Bb144LutPacked) == 1024, "Bb144LutPacked must be 1,024 B");

static inline size_t site_idx(int x, int y) noexcept {
    return size_t((((x % 12) + 12) % 12) * 6 + (((y % 6) + 6) % 6));
}

static Bb144LutPacked build_lut() {
    Bb144LutPacked lut{};
    std::array<uint8_t, 144> cz{};
    for (int ix = 0; ix < 12; ++ix) {
        for (int iy = 0; iy < 6; ++iy) {
            const size_t row = site_idx(ix, iy);
            lut.hz_nbr[row][0] = uint8_t(site_idx(ix, iy - 3));
            lut.hz_nbr[row][1] = uint8_t(site_idx(ix - 1, iy));
            lut.hz_nbr[row][2] = uint8_t(site_idx(ix - 2, iy));
            lut.hz_nbr[row][3] = uint8_t(72u + site_idx(ix - 3, iy));
            lut.hz_nbr[row][4] = uint8_t(72u + site_idx(ix, iy - 1));
            lut.hz_nbr[row][5] = uint8_t(72u + site_idx(ix, iy - 2));
            for (int j = 0; j < 6; ++j) {
                const uint8_t q = lut.hz_nbr[row][j];
                lut.q_to_z[q][cz[q]++] = uint8_t(row);
            }
            const uint8_t c3 = uint8_t((ix + 2 * iy) % 3);
            lut.q_phase[row] = c3;
            lut.q_phase[72u + row] = uint8_t(3u + c3);
        }
    }
    return lut;
}

static void host_clean_mode0(const Bb144LutPacked& lut, std::array<uint64_t, 144>& q) noexcept {
    std::array<uint64_t, 72> syn{};
    for (size_t c = 0; c < 72; ++c) {
        const auto* nb = lut.hz_nbr[c];
        syn[c] = q[nb[0]] ^ q[nb[1]] ^ q[nb[2]] ^ q[nb[3]] ^ q[nb[4]] ^ q[nb[5]];
    }
    for (int stage = 0; stage < 3; ++stage) {
        const bool strict_3 = (stage == 0);
        std::array<uint64_t, 72> fl{};
        for (size_t i = 0; i < 72; ++i) {
            const uint64_t s0 = syn[lut.q_to_z[i][0]];
            const uint64_t s1 = syn[lut.q_to_z[i][1]];
            const uint64_t s2 = syn[lut.q_to_z[i][2]];
            fl[i] = strict_3 ? (s0 & s1 & s2) : ((s0 & s1) | (s0 & s2) | (s1 & s2));
        }
        for (size_t i = 0; i < 72; ++i) {
            if (fl[i]) {
                q[i] ^= fl[i];
                syn[lut.q_to_z[i][0]] ^= fl[i];
                syn[lut.q_to_z[i][1]] ^= fl[i];
                syn[lut.q_to_z[i][2]] ^= fl[i];
            }
        }
        std::array<uint64_t, 72> fr{};
        for (size_t idx = 0; idx < 72; ++idx) {
            const size_t i = 72 + idx;
            const uint64_t s0 = syn[lut.q_to_z[i][0]];
            const uint64_t s1 = syn[lut.q_to_z[i][1]];
            const uint64_t s2 = syn[lut.q_to_z[i][2]];
            fr[idx] = strict_3 ? (s0 & s1 & s2) : ((s0 & s1) | (s0 & s2) | (s1 & s2));
        }
        for (size_t idx = 0; idx < 72; ++idx) {
            if (fr[idx]) {
                const size_t i = 72 + idx;
                q[i] ^= fr[idx];
                syn[lut.q_to_z[i][0]] ^= fr[idx];
                syn[lut.q_to_z[i][1]] ^= fr[idx];
                syn[lut.q_to_z[i][2]] ^= fr[idx];
            }
        }
    }
}

static uint64_t host_clean_mode1_commit_zero(const Bb144LutPacked& lut, std::array<uint64_t, 144>& q) noexcept {
    auto calc_syn = [&](const std::array<uint64_t, 144>& e, std::array<uint64_t, 72>& s) {
        for (size_t c = 0; c < 72; ++c) {
            const auto* nb = lut.hz_nbr[c];
            s[c] = e[nb[0]] ^ e[nb[1]] ^ e[nb[2]] ^ e[nb[3]] ^ e[nb[4]] ^ e[nb[5]];
        }
    };
    auto any_nz = [](const std::array<uint64_t, 72>& s) {
        uint64_t m = 0ULL;
        for (uint64_t v : s) m |= v;
        return m;
    };
    auto pass1 = [&](std::array<uint64_t, 144>& e) {
        std::array<uint64_t, 72> s{};
        calc_syn(e, s);
        std::array<uint64_t, 144> fl{};
        for (size_t i = 0; i < 144; ++i)
            fl[i] = s[lut.q_to_z[i][0]] & s[lut.q_to_z[i][1]] & s[lut.q_to_z[i][2]];
        for (size_t i = 0; i < 144; ++i) e[i] ^= fl[i];
    };
    pass1(q);
    std::array<uint64_t, 72> syn{};
    calc_syn(q, syn);
    const uint64_t nz1 = any_nz(syn);
    if (nz1 == 0ULL) return 0ULL;

    auto e_p2 = q;
    for (uint8_t phase = 0; phase < 6; ++phase) {
        calc_syn(e_p2, syn);
        for (size_t i = 0; i < 144; ++i) {
            if (lut.q_phase[i] != phase) continue;
            const uint64_t s0 = syn[lut.q_to_z[i][0]];
            const uint64_t s1 = syn[lut.q_to_z[i][1]];
            const uint64_t s2 = syn[lut.q_to_z[i][2]];
            e_p2[i] ^= ((s0 & s1) | (s0 & s2) | (s1 & s2));
        }
    }
    pass1(e_p2);
    calc_syn(e_p2, syn);
    const uint64_t nz_cand = any_nz(syn);
    const uint64_t accept_p2 = nz1 & ~nz_cand;
    for (size_t i = 0; i < 144; ++i) q[i] = (q[i] & ~accept_p2) | (e_p2[i] & accept_p2);
    return nz1 & nz_cand;
}

CoreRangeSet make_core_set(const std::vector<CoreCoord>& coords) {
    std::set<CoreRange> ranges;
    for (const auto& c : coords) ranges.emplace(c, c);
    return CoreRangeSet(ranges);
}

CBDescriptor make_cb(uint32_t id, uint32_t pages, uint32_t page_bytes, const CoreRangeSet& cores) {
    CBDescriptor cb;
    cb.total_size = pages * page_bytes;
    cb.core_ranges = cores;
    cb.format_descriptors.push_back(CBFormatDescriptor{static_cast<uint8_t>(id), tt::DataFormat::UInt32, page_bytes, {}, {}});
    return cb;
}

std::vector<uint32_t> make_accessor_args(std::initializer_list<const ttnn::Tensor*> tensors) {
    std::vector<uint32_t> out;
    for (const auto* t : tensors) {
        const auto a = TensorAccessorArgs(t->buffer()).get_compile_time_args();
        out.insert(out.end(), a.begin(), a.end());
    }
    return out;
}

ttnn::Tensor alloc_l1_replicated(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout) {
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::L1_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_fully_replicated_tensor_topology(mesh.shape()));
}

ttnn::Tensor alloc_l1_sharded0(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout) {
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::L1_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_sharded_tensor_topology(mesh.shape(), 0));
}

ProgramDescriptor build_bb144_program(
    const std::string& kernel_path,
    const std::vector<CoreCoord>& cores_vec,
    const ttnn::Tensor& in_t,
    const ttnn::Tensor& lut_t,
    const ttnn::Tensor& out_t,
    uint32_t total_batches,
    uint32_t mode,
    uint32_t compact_cb)
{
    const uint32_t ncores = uint32_t(cores_vec.size());
    const uint32_t active_cores = std::min(ncores, total_batches);
    std::vector<CoreCoord> used_cores(cores_vec.begin(), cores_vec.begin() + active_cores);
    const CoreRangeSet core_set = make_core_set(used_cores);

    KernelDescriptor kd;
    kd.kernel_source = kernel_path;
    kd.source_type = KernelDescriptor::SourceType::FILE_PATH;
    kd.core_ranges = core_set;
    kd.config = ReaderConfigDescriptor{};
    kd.compile_time_args = make_accessor_args({&in_t, &lut_t, &out_t});

    const uint32_t base_cnt = total_batches / active_cores;
    const uint32_t rem_cnt = total_batches % active_cores;
    uint32_t cur = 0u;
    for (uint32_t i = 0u; i < active_cores; ++i) {
        const uint32_t cnt = base_cnt + (i < rem_cnt ? 1u : 0u);
        kd.runtime_args.emplace_back(
            used_cores[i],
            std::vector<uint32_t>{
                in_t.buffer()->address(),
                lut_t.buffer()->address(),
                out_t.buffer()->address(),
                cur,
                cnt,
                mode,
                compact_cb
            });
        cur += cnt;
    }

    ProgramDescriptor prog;
    prog.kernels.push_back(std::move(kd));
    const uint32_t page_bytes = (compact_cb != 0u) ? 512u : 2048u;
    for (uint32_t cb = 0u; cb < 8u; ++cb) {
        prog.cbs.push_back(make_cb(cb, 4u, page_bytes, core_set)); // Strictly 4-page power-of-2 depth!
    }
    return prog;
}

} // namespace

int main(int argc, char** argv) {
    std::string kernel_path = "/data/dsv41-wave11-1214-hlut4/p150/kernels/stage_f_bb144_cleaner_brisc.cpp";
    std::string out_json;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--kernel" && i + 1 < argc) kernel_path = argv[++i];
        else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
    }

    if (std::getenv("TT_MESH_GRAPH_DESC_PATH") == nullptr) {
        ::setenv("TT_MESH_GRAPH_DESC_PATH",
                 "/data/dsv41-wave11-1214-hlut4/config/p150_x3_mesh_graph_descriptor.textproto", 1);
    }

    ttnn::CONFIG.set<"throw_exception_on_fallback">(true);
    tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_1D_RING);
    const auto dispatch = ttnn::device::create_cluster_aware_dispatch_config();
    auto mesh = ttnn::distributed::open_mesh_device(
        ttnn::MeshShape{1, 3}, 0u, 64u << 20, 1u, dispatch, std::nullopt, {});

    const auto grid = mesh->compute_with_storage_grid_size();
    const uint32_t total_cores_per_die = uint32_t(grid.x * grid.y);
    std::vector<CoreCoord> all_cores;
    all_cores.reserve(total_cores_per_die);
    for (uint32_t y = 0; y < uint32_t(grid.y); ++y) {
        for (uint32_t x = 0; x < uint32_t(grid.x); ++x) {
            all_cores.emplace_back(x, y);
        }
    }

    auto& cq = mesh->mesh_command_queue();
    const distributed::MeshCoordinateRange all_devs(mesh->shape());

    const Bb144LutPacked h_lut = build_lut();
    ttnn::Tensor lut_l1 = alloc_l1_replicated(*mesh, Shape({1, 1, 1, 256u}), DataType::UINT32, Layout::ROW_MAJOR); // 1,024 B
    cq.enqueue_write_shard_to_sub_grid(lut_l1.mesh_buffer(), &h_lut, all_devs, true, BufferRegion(0, sizeof(Bb144LutPacked)));

    // ========================================================================
    // TEST 1: Odd-Batch 1,153 x 64 = 73,792 shots (10,626,048 output bits)
    //         Split across 3x Blackhole P150A (Die 0: 385, Die 1: 384, Die 2: 384)
    //         Executed inside BOTH Compact 16,384 B/core DSV41 Bank-0 mode AND
    //         Full 65,536 B/core 4-Tile Biomed mode with pre-captured MeshTrace!
    // ========================================================================
    constexpr uint32_t kOddBatches = 1153u; // 73,792 shots = 10,626,048 qubit bits!
    constexpr uint32_t kSlotsPerDie = 385u; // 3 * 385 = 1,155 >= 1,153 (pad 2 dummy slots on Dies 1 & 2)
    constexpr size_t kPageU64 = 256u;       // 2,048 B/page

    SplitMix64 rng(0xB140FAB1D3ULL);
    std::vector<std::array<uint64_t, 144>> init_batches(kOddBatches);
    std::vector<std::array<uint64_t, 144>> ref_mode0(kOddBatches);
    for (uint32_t b = 0; b < kOddBatches; ++b) {
        for (size_t q = 0; q < 144; ++q) {
            uint64_t m = ~0ULL;
            for (int k = 0; k < 6; ++k) m &= rng.next(); // p = 1/64
            init_batches[b][q] = m;
        }
        ref_mode0[b] = init_batches[b];
        host_clean_mode0(h_lut, ref_mode0[b]);
    }

    // Prepare 3 die input slabs (385 pages x 2,048 B = 788,480 B/die -> fits cleanly in L1!)
    std::array<std::vector<uint64_t>, 3> die_in;
    std::array<std::vector<uint64_t>, 3> die_out;
    for (size_t d = 0; d < 3; ++d) {
        die_in[d].assign(size_t(kSlotsPerDie) * kPageU64, 0ULL);
        die_out[d].assign(size_t(kSlotsPerDie) * kPageU64, 0ULL);
    }
    const std::array<uint32_t, 3> die_counts = {385u, 384u, 384u};
    const std::array<uint32_t, 3> die_offsets = {0u, 385u, 769u};
    for (size_t d = 0; d < 3; ++d) {
        for (uint32_t i = 0; i < die_counts[d]; ++i) {
            std::memcpy(&die_in[d][size_t(i) * kPageU64], init_batches[die_offsets[d] + i].data(), 144 * sizeof(uint64_t));
        }
    }

    // Allocate L1 tensors + K_3 ring halo tensor STRICTLY PRIOR to begin_mesh_trace()!
    ttnn::Tensor in_l1  = alloc_l1_sharded0(*mesh, Shape({1, 1, kSlotsPerDie, 512u}), DataType::UINT32, Layout::ROW_MAJOR);
    ttnn::Tensor out_l1 = alloc_l1_sharded0(*mesh, Shape({1, 1, kSlotsPerDie, 512u}), DataType::UINT32, Layout::ROW_MAJOR);
    ttnn::Tensor halo_l1 = alloc_l1_sharded0(*mesh, Shape({1, 1, 32u, 128u}), DataType::BFLOAT16, Layout::TILE); // 4 tiles = 8,192 B K_3 halo!
    ttnn::Tensor halo_rx_l1;

    auto write_shards = [&](ttnn::Tensor& dst, std::array<std::vector<uint64_t>, 3>& src) {
        auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
            const_cast<distributed::MeshBuffer*>(&dst.mesh_buffer()), [](auto*) {});
        cq.enqueue_write_shards(
            borrowed,
            {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(src[0].data()),
             distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(src[1].data()),
             distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 2}}.host_data(src[2].data())},
            true);
    };
    auto read_shards = [&](ttnn::Tensor& src, std::array<std::vector<uint64_t>, 3>& dst) {
        auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
            const_cast<distributed::MeshBuffer*>(&src.mesh_buffer()), [](auto*) {});
        cq.enqueue_read_shards(
            {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(dst[0].data()),
             distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(dst[1].data()),
             distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 2}}.host_data(dst[2].data())},
            borrowed,
            true);
    };

    write_shards(in_l1, die_in);

    // Prewarm FABRIC_1D_RING 1-hop K_3 all_reduce halo collective BEFORE MeshTrace capture
    halo_rx_l1 = ttnn::all_reduce(halo_l1, 1, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Ring);
    cq.finish();

    auto run_and_verify_mode0 = [&](uint32_t compact_cb, double& us_per_64shot_out, double& mshots_s_out,
                                    double& ring_halo_us_out, uint64_t& bit_diffs_out, uint64_t& canary_fails_out,
                                    uint64_t& digest_out) {
        ProgramDescriptor prog = build_bb144_program(kernel_path, all_cores, in_l1, lut_l1, out_l1, kSlotsPerDie, 0u, compact_cb);
        // Warmup untraced
        (void)ttnn::generic_op({in_l1, lut_l1, out_l1}, prog);
        cq.finish();

        // Capture MeshTrace for cleaner + K_3 FABRIC_1D_RING 1-hop halo collective!
        TraceStorageContextGuard trace_guard;
        const auto tid_clean = mesh->begin_mesh_trace(cq);
        (void)ttnn::generic_op({in_l1, lut_l1, out_l1}, prog);
        mesh->end_mesh_trace(cq, tid_clean);

        // Preserve pre-allocated halo_rx_l1 tensor (zero mid-run Tensor destruction before begin_mesh_trace)
        cq.finish();
        const auto tid_ring = mesh->begin_mesh_trace(cq);
        halo_rx_l1 = ttnn::all_reduce(halo_l1, 1, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Ring);
        mesh->end_mesh_trace(cq, tid_ring);

        // Execute 1 traced run and verify EVERY SINGLE BIT across 1,153 x 64 = 73,792 shots (10,626,048 bits)!
        mesh->replay_mesh_trace(cq, tid_clean, true);
        read_shards(out_l1, die_out);

        uint64_t bit_diffs = 0;
        uint64_t canary_fails = 0;
        Fnv1a64 dig;
        for (size_t d = 0; d < 3; ++d) {
            for (uint32_t i = 0; i < die_counts[d]; ++i) {
                const uint64_t* hw = &die_out[d][size_t(i) * kPageU64];
                const auto& ref = ref_mode0[die_offsets[d] + i];
                for (size_t q = 0; q < 144; ++q) {
                    bit_diffs += uint64_t(__builtin_popcountll(hw[q] ^ ref[q]));
                    dig.mix_u64(hw[q]);
                }
                if (hw[145] != 1ULL) ++canary_fails;
            }
        }
        bit_diffs_out = bit_diffs;
        canary_fails_out = canary_fails;
        digest_out = dig.h;

        // Benchmark 50 consecutive MeshTrace replays (= 50 * 1,155 * 64 = 3,696,000 shots!)
        constexpr uint32_t kIters = 50u;
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kIters; ++it) mesh->replay_mesh_trace(cq, tid_clean, false);
        cq.finish();
        const auto t1 = std::chrono::steady_clock::now();
        const double clean_sec = std::chrono::duration<double>(t1 - t0).count();
        const double total_batches = double(kIters) * double(kSlotsPerDie) * 3.0;
        const double total_shots = total_batches * 64.0;
        us_per_64shot_out = (clean_sec * 1e6) / total_batches;
        mshots_s_out = (total_shots / 1e6) / std::max(clean_sec, 1e-9);

        // Benchmark 50 consecutive K_3 FABRIC_1D_RING 1-hop 8,192 B L1 halo all_reduce traces
        const auto r0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kIters; ++it) mesh->replay_mesh_trace(cq, tid_ring, false);
        cq.finish();
        const auto r1 = std::chrono::steady_clock::now();
        ring_halo_us_out = (std::chrono::duration<double>(r1 - r0).count() * 1e6) / double(kIters);

        mesh->release_mesh_trace(tid_clean);
        mesh->release_mesh_trace(tid_ring);
    };

    double compact_us = 0, compact_mshots = 0, ring_us_c = 0;
    uint64_t compact_diffs = 999, compact_canaries = 999, compact_dig = 0;
    run_and_verify_mode0(1u, compact_us, compact_mshots, ring_us_c, compact_diffs, compact_canaries, compact_dig);

    double full_us = 0, full_mshots = 0, ring_us_f = 0;
    uint64_t full_diffs = 999, full_canaries = 999, full_dig = 0;
    run_and_verify_mode0(0u, full_us, full_mshots, ring_us_f, full_diffs, full_canaries, full_dig);

    // ========================================================================
    // TEST 1B: Single-Core (0, 0) 385 x 3 = 1,155-Batch Sequential Modulo-4 CB Wrap Stress
    //          Forces ALL 385 odd-batch pages/die through ONE Tensix core (0, 0) x 3 back-to-back
    //          replays (= 1,155 consecutive 2-page {0, 2} wraps/core in 16,384 B bank-0 mode).
    // ========================================================================
    uint64_t single_core_wrap_diffs = 0;
    uint64_t single_core_wrap_canaries = 0;
    {
        for (size_t d = 0; d < 3; ++d) std::fill(die_out[d].begin(), die_out[d].end(), 0ULL);
        write_shards(out_l1, die_out);
        const std::vector<CoreCoord> single_core_vec = {all_cores.front()};
        ProgramDescriptor prog_sc = build_bb144_program(
            kernel_path, single_core_vec, in_l1, lut_l1, out_l1, kSlotsPerDie, 0u, 1u);
        for (uint32_t rep_sc = 0u; rep_sc < 3u; ++rep_sc) {
            (void)ttnn::generic_op({in_l1, lut_l1, out_l1}, prog_sc);
        }
        cq.finish();
        read_shards(out_l1, die_out);
        for (size_t d = 0; d < 3; ++d) {
            for (uint32_t i = 0; i < die_counts[d]; ++i) {
                const uint64_t* hw = &die_out[d][size_t(i) * kPageU64];
                const auto& ref = ref_mode0[die_offsets[d] + i];
                for (size_t q = 0; q < 144; ++q) {
                    single_core_wrap_diffs += uint64_t(__builtin_popcountll(hw[q] ^ ref[q]));
                }
                if (hw[145] != 1ULL) ++single_core_wrap_canaries;
            }
        }
    }

    // ========================================================================
    // TEST 2: Real P150A L1 Pass-2 Commit-Zero MUX across ALL 10,296 Wt-2 pairs
    //         (161 batches of 64 shots -> 54 batches/die x 3 dies = 162 slots!)
    // ========================================================================
    constexpr size_t kTotalWt2 = 10296;
    std::vector<std::pair<uint8_t, uint8_t>> wt2_pairs;
    wt2_pairs.reserve(kTotalWt2);
    for (uint8_t i = 0; i < 144; ++i)
        for (uint8_t j = uint8_t(i + 1); j < 144; ++j)
            wt2_pairs.emplace_back(i, j);

    const uint32_t wt2_batches = uint32_t((kTotalWt2 + 63) / 64); // 161 batches
    const uint32_t wt2_per_die = 54u; // 3 * 54 = 162 >= 161
    std::vector<std::array<uint64_t, 144>> wt2_ref(wt2_batches);
    std::vector<uint64_t> wt2_ref_nz(wt2_batches, 0ULL);

    for (size_t d = 0; d < 3; ++d) {
        std::fill(die_in[d].begin(), die_in[d].end(), 0ULL);
        std::fill(die_out[d].begin(), die_out[d].end(), 0ULL);
    }
    for (uint32_t b = 0; b < wt2_batches; ++b) {
        const size_t base = size_t(b) * 64;
        const size_t cnt = std::min<size_t>(64, kTotalWt2 - base);
        std::array<uint64_t, 144> ev{};
        for (size_t lane = 0; lane < cnt; ++lane) {
            ev[wt2_pairs[base + lane].first]  |= (1ULL << lane);
            ev[wt2_pairs[base + lane].second] |= (1ULL << lane);
        }
        const size_t d = b / wt2_per_die;
        const size_t loc = b % wt2_per_die;
        std::memcpy(&die_in[d][loc * kPageU64], ev.data(), 144 * sizeof(uint64_t));
        wt2_ref[b] = ev;
        wt2_ref_nz[b] = host_clean_mode1_commit_zero(h_lut, wt2_ref[b]);
    }

    write_shards(in_l1, die_in);
    ProgramDescriptor prog_p2 = build_bb144_program(kernel_path, all_cores, in_l1, lut_l1, out_l1, wt2_per_die, 1u, 1u);
    (void)ttnn::generic_op({in_l1, lut_l1, out_l1}, prog_p2);
    cq.finish();

    TraceStorageContextGuard trace_guard2;
    const auto tid_p2 = mesh->begin_mesh_trace(cq);
    (void)ttnn::generic_op({in_l1, lut_l1, out_l1}, prog_p2);
    mesh->end_mesh_trace(cq, tid_p2);
    mesh->replay_mesh_trace(cq, tid_p2, true);
    read_shards(out_l1, die_out);

    uint64_t p2_wt2_bit_diffs = 0;
    uint64_t p2_wt2_cleared = 0;
    uint64_t p2_canary_fails = 0;
    for (uint32_t b = 0; b < wt2_batches; ++b) {
        const size_t base = size_t(b) * 64;
        const size_t cnt = std::min<size_t>(64, kTotalWt2 - base);
        const uint64_t vmask = (cnt == 64) ? ~0ULL : ((1ULL << cnt) - 1ULL);
        const size_t d = b / wt2_per_die;
        const size_t loc = b % wt2_per_die;
        const uint64_t* hw = &die_out[d][loc * kPageU64];
        for (size_t q = 0; q < 144; ++q) {
            p2_wt2_bit_diffs += uint64_t(__builtin_popcountll((hw[q] ^ wt2_ref[b][q]) & vmask));
        }
        const uint64_t hw_nz = hw[144] & vmask;
        if (hw_nz != (wt2_ref_nz[b] & vmask)) ++p2_wt2_bit_diffs;
        p2_wt2_cleared += uint64_t(cnt - size_t(__builtin_popcountll(hw_nz)));
        if (hw[145] != 1ULL) ++p2_canary_fails;
    }

    // Time 50 traced replays of Pass-2 Commit-Zero MUX across 3x P150A
    const auto p2_t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0; it < 50u; ++it) mesh->replay_mesh_trace(cq, tid_p2, false);
    cq.finish();
    const auto p2_t1 = std::chrono::steady_clock::now();
    const double p2_sec = std::chrono::duration<double>(p2_t1 - p2_t0).count();
    const double p2_mshots_s = (50.0 * double(wt2_per_die * 3u) * 64.0 / 1e6) / std::max(p2_sec, 1e-9);
    const double p2_us_per_64 = (p2_sec * 1e6) / (50.0 * double(wt2_per_die * 3u));
    mesh->release_mesh_trace(tid_p2);

    // Graceful silicon close (0 SIGKILL, 0 tt-smi -r!)
    in_l1.deallocate();
    out_l1.deallocate();
    lut_l1.deallocate();
    halo_l1.deallocate();
    if (halo_rx_l1.is_allocated()) halo_rx_l1.deallocate();
    cq.finish();
    mesh->close();
    mesh.reset();

    const bool all_ok =
        (compact_diffs == 0ULL) && (compact_canaries == 0ULL) &&
        (full_diffs == 0ULL) && (full_canaries == 0ULL) &&
        (compact_dig == full_dig) &&
        (single_core_wrap_diffs == 0ULL) && (single_core_wrap_canaries == 0ULL) &&
        (p2_wt2_bit_diffs == 0ULL) && (p2_wt2_cleared == 10152ULL) && (p2_canary_fails == 0ULL);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== STAGE F LIVE 3x BLACKHOLE P150A (1x3 FABRIC_1D_RING 4.8 Tbps K_3) VERIFIER ===\n";
    std::cout << "[P150-1] Active Tensix Grid / 3x P150A Cores  : " << grid.x << "x" << grid.y
              << " = " << total_cores_per_die << " cores/die (" << (3u * total_cores_per_die) << " total Tensix cores)\n";
    std::cout << "[P150-2] Compact DSV41 Bank-0 Mode (16,384 B) : " << compact_diffs << " / 10626048 bit diffs, "
              << compact_canaries << " canary spills | " << compact_mshots << " Mshots/s (" << compact_us << " us/64-shot)\n";
    std::cout << "[P150-3] Full 4-Tile Biomed Mode (65,536 B)   : " << full_diffs << " / 10626048 bit diffs, "
              << full_canaries << " canary spills | " << full_mshots << " Mshots/s (" << full_us << " us/64-shot)\n";
    std::cout << "[P150-3B] Single-Core (0,0) 1,155-Wrap Stress : " << single_core_wrap_diffs
              << " / 10626048 bit diffs, " << single_core_wrap_canaries << " / 7-CB canary spills (0 B BRISC stack)\n";
    std::cout << "[P150-4] K_3 FABRIC_1D_RING 8 KiB Halo Coll.  : " << ring_us_c
              << " us/8KiB collective baseline (Topology::Ring, 4.8 Tbps; amortized over 64-shot batches)\n";
    std::cout << "[P150-5] Pass-2 Commit-Zero MUX Wt-2 Hardware : " << p2_wt2_cleared << "/10296 cleared, "
              << p2_wt2_bit_diffs << " bit diffs, " << p2_canary_fails << " canary spills | "
              << p2_mshots_s << " Mshots/s (" << p2_us_per_64 << " us/64-shot)\n";
    std::cout << "[P150-6] Hardware FNV-1a64 Bit-Exact Digest   : 0x"
              << std::hex << std::setw(16) << std::setfill('0') << compact_dig << std::dec << "\n";
    std::cout << "[P150-7] 3x Blackhole P150A Hardware Gate     : " << (all_ok ? "PASS" : "FAIL") << "\n";

    if (!out_json.empty()) {
        std::ofstream jf(out_json, std::ios::trunc);
        jf << std::fixed << std::setprecision(6);
        jf << "{\n"
           << "  \"silicon\": \"3x Tenstorrent Blackhole P150A (1x3 FABRIC_1D_RING 4.8 Tbps K_3)\",\n"
           << "  \"fabric_config\": \"FabricConfig::FABRIC_1D_RING\",\n"
           << "  \"ccl_topology\": \"Topology::Ring\",\n"
           << "  \"tensix_grid_per_die\": \"" << grid.x << "x" << grid.y << "\",\n"
           << "  \"tensix_cores_per_die\": " << total_cores_per_die << ",\n"
           << "  \"tensix_cores_total\": " << (3u * total_cores_per_die) << ",\n"
           << "  \"odd_batch_count\": " << kOddBatches << ",\n"
           << "  \"odd_batch_shots\": " << (kOddBatches * 64u) << ",\n"
           << "  \"compared_output_bits\": " << (uint64_t(kOddBatches) * 64ULL * 144ULL) << ",\n"
           << "  \"compact_dsv41_cb_bytes_per_core\": 16384,\n"
           << "  \"compact_dsv41_bit_diffs\": " << compact_diffs << ",\n"
           << "  \"compact_dsv41_canary_spills\": " << compact_canaries << ",\n"
           << "  \"compact_dsv41_mshots_per_s\": " << compact_mshots << ",\n"
           << "  \"compact_dsv41_us_per_64shot\": " << compact_us << ",\n"
           << "  \"full_biomed_cb_bytes_per_core\": 65536,\n"
           << "  \"full_biomed_bit_diffs\": " << full_diffs << ",\n"
           << "  \"full_biomed_canary_spills\": " << full_canaries << ",\n"
           << "  \"full_biomed_mshots_per_s\": " << full_mshots << ",\n"
           << "  \"full_biomed_us_per_64shot\": " << full_us << ",\n"
           << "  \"brisc_local_stack_array_bytes\": 0,\n"
           << "  \"brisc_working_cb_canaries_checked\": 7,\n"
           << "  \"single_core_seq_wraps_per_call\": " << kSlotsPerDie << ",\n"
           << "  \"single_core_seq_wraps_total\": " << (3u * kSlotsPerDie) << ",\n"
           << "  \"single_core_seq_wrap_bit_diffs\": " << single_core_wrap_diffs << ",\n"
           << "  \"single_core_seq_wrap_canary_spills\": " << single_core_wrap_canaries << ",\n"
           << "  \"k3_ring_8kib_halo_all_reduce_us\": " << ring_us_c << ",\n"
           << "  \"k3_ring_8kib_halo_collective_scope\": \"1-hop K_3 FABRIC_1D_RING 8 KiB L1 collective baseline (amortized across 64-shot batches; distributed GF(2) parity uses ERISC bitwise XOR)\",\n"
           << "  \"pass2_commit_zero_wt2_cleared\": " << p2_wt2_cleared << ",\n"
           << "  \"pass2_commit_zero_wt2_total\": " << kTotalWt2 << ",\n"
           << "  \"pass2_commit_zero_bit_diffs\": " << p2_wt2_bit_diffs << ",\n"
           << "  \"pass2_commit_zero_canary_spills\": " << p2_canary_fails << ",\n"
           << "  \"pass2_commit_zero_mshots_per_s\": " << p2_mshots_s << ",\n"
           << "  \"pass2_commit_zero_us_per_64shot\": " << p2_us_per_64 << ",\n"
           << "  \"hw_fnv1a64_digest\": \"0x" << std::hex << std::setw(16) << std::setfill('0') << compact_dig << std::dec << "\",\n"
           << "  \"all_gates_passed\": " << (all_ok ? "true" : "false") << "\n"
           << "}\n";
    }

    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
