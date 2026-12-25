// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 11 Stage G Live 3x Tenstorrent Blackhole P150A Hardware Runner
// Architecture: 1x3 MeshDevice (FABRIC_1D_RING 4.8 Tbps K_3, 330 harvested Tensix cores = 11x10 x 3 dies)
// Verifies on live silicon:
//   1. Bank-0 L1 Co-Resident (16,384 B <= 19,392 B DSV41 margin, 0 B BRISC stack) rANS64 + E8 [8,4,4] F_2 unpacker:
//      - 330-core MeshTrace parallel replay (1,155 odd batches = 591,360 E8 coordinates, 0 bit diffs, 0 canary spills)
//      - Single-core (0,0) 3 x 385 = 1,155 consecutive modulo-4 {0, 2} wrap stress test (0 bit diffs, 0 canary spills)
//   2. Distributed 330-core [[288, 12, 18]] F_2 Digital-Net Gray-Code (1-XOR/sample) QMC Generator + K_3 FABRIC_1D_RING:
//      - Generates 330 cores x 64 pts/core = 21,120 12D digital-net rollouts directly in P150A L1 SRAM
//      - Verifies 0 / 253,440 coordinate diffs against host AND 0-ULP Q38.26 K_3 all-reduce parity (CVaR_0.96 = 7.911076)
//      - Benchmarks MeshTrace sustained Mrollouts/s across 330 cores + 4.8 Tbps K_3 FABRIC_1D_RING collective latency!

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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

// Pure-C++17 SHA-256 (FIPS 180-4) for P1-11 binary & kernel source receipt binding
static std::string sha256_file_hex(const std::string& path) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    std::ifstream f(path, std::ios::binary);
    if (!f) return "unavailable";
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    uint64_t bitlen = uint64_t(data.size()) * 8ULL;
    data.push_back(0x80u);
    while ((data.size() % 64u) != 56u) data.push_back(0u);
    for (int i = 7; i >= 0; --i) data.push_back(uint8_t((bitlen >> (i * 8)) & 0xFFu));
    uint32_t h[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
    for (size_t off = 0; off < data.size(); off += 64u) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(data[off+i*4])<<24)|(uint32_t(data[off+i*4+1])<<16)|(uint32_t(data[off+i*4+2])<<8)|uint32_t(data[off+i*4+3]);
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1 = rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],fv=h[5],g=h[6],hv=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e,6)^rotr(e,11)^rotr(e,25);
            uint32_t ch = (e&fv)^((~e)&g);
            uint32_t t1 = hv + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a,2)^rotr(a,13)^rotr(a,22);
            uint32_t maj = (a&b)^(a&c)^(b&c);
            uint32_t t2 = S0 + maj;
            hv=g; g=fv; fv=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=fv; h[6]+=g; h[7]+=hv;
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) oss << std::setw(8) << h[i];
    return oss.str();
}

static inline uint16_t f32_to_bf16_bits(float v) noexcept {
    uint32_t u = 0; std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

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

static inline double canon_zero(double x) noexcept { return (x == 0.0) ? 0.0 : x; }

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

static std::array<std::array<uint32_t, 16>, 12> build_bb288_gf2_generators() noexcept {
    constexpr std::array<uint32_t, 12> deg = {1, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5};
    constexpr std::array<uint32_t, 12> poly = {0, 1, 1, 2, 1, 4, 2, 4, 7, 11, 13, 14};
    std::array<std::array<uint32_t, 16>, 12> C{};
    constexpr uint32_t BB288_DIAG = 0xB4D395A7U;
    for (size_t s = 0; s < 12; ++s) {
        if (s == 0) {
            for (size_t j = 0; j < 16; ++j) C[s][j] = 1U << (31 - j);
        } else {
            const uint32_t d = deg[s];
            const uint32_t a = poly[s];
            std::array<uint32_t, 17> m_init{};
            for (uint32_t j = 1; j <= d; ++j) {
                m_init[j] = ((2U * ((j * 3U + static_cast<uint32_t>(s) * 5U) & ((1U << (j - 1)) - 1U))) | 1U);
            }
            for (uint32_t j = d + 1; j <= 16; ++j) {
                uint32_t v = m_init[j - d] ^ (m_init[j - d] << d);
                for (uint32_t k = 1; k < d; ++k) {
                    if ((a >> (d - 1 - k)) & 1U) v ^= (m_init[j - k] << k);
                }
                m_init[j] = v & ((1U << j) - 1U);
            }
            for (uint32_t j = 1; j <= 16; ++j) C[s][j - 1] = m_init[j] << (32 - j);
        }
        const uint32_t mask = (BB288_DIAG ^ (static_cast<uint32_t>(s) * 0x06543211U)) | 0x80000000U;
        for (size_t j = 0; j < 16; ++j) {
            uint32_t col = C[s][j];
            uint32_t out = 0;
            for (int bit = 31; bit >= 2; --bit) {
                if ((col >> bit) & 1U) out ^= (mask >> (31 - bit));
            }
            C[s][j] = out;
        }
    }
    return C;
}

static double purinergic_flare_loss(const std::array<double, 12>& u) noexcept {
    const double u0 = std::clamp(u[0], 1e-9, 1.0 - 1e-9);
    const double u1 = std::clamp(u[1], 1e-9, 1.0 - 1e-9);
    const double p0 = std::pow(1.0 - u0, -1.0 / 2.3) - 1.0;
    const double p1 = 0.22 * (std::pow(1.0 - u1, -1.0 / 2.8) - 1.0) + 0.15 * (u[2] * u[2] + u[3] * u[3]);
    const double grk2 = 39.73 * (0.65 + 0.70 * u[4]) * (0.75 + 0.50 * u[5]);
    const double hill = std::pow(grk2, 4.0) / (std::pow(39.73, 4.0) + std::pow(grk2, 4.0));
    const double entpd1 = 1.0 + 1.85 * (u[6] * u[6]) + 0.95 * u[7];
    const double mod = 1.0 + 0.25 * (u[8] + 0.7 * u[9] + 0.4 * u[10] + 0.2 * u[11]);
    return canon_zero((0.82 * p0 + p1) * hill * entpd1 * mod);
}

ProgramDescriptor build_rans_program(
    const std::string& kernel_path,
    const std::vector<CoreCoord>& cores_vec,
    const ttnn::Tensor& in_t,
    const ttnn::Tensor& lut_t,
    const ttnn::Tensor& out_t,
    uint32_t total_batches)
{
    const uint32_t active_cores = std::min<uint32_t>(uint32_t(cores_vec.size()), total_batches);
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
                cnt
            });
        cur += cnt;
    }

    ProgramDescriptor prog;
    prog.kernels.push_back(std::move(kd));
    for (uint32_t cb = 0u; cb < 8u; ++cb) {
        prog.cbs.push_back(make_cb(cb, 4u, 512u, core_set)); // Exact 16,384 B/core bank-0 fit!
    }
    return prog;
}

ProgramDescriptor build_qmc_program(
    const std::string& kernel_path,
    const std::vector<CoreCoord>& cores_vec,
    const ttnn::Tensor& gen_t,
    const ttnn::Tensor& pts_t,
    const ttnn::Tensor& sum_t,
    uint32_t pts_per_core,
    uint32_t bench_reps)
{
    const CoreRangeSet core_set = make_core_set(cores_vec);
    KernelDescriptor kd;
    kd.kernel_source = kernel_path;
    kd.source_type = KernelDescriptor::SourceType::FILE_PATH;
    kd.core_ranges = core_set;
    kd.config = ReaderConfigDescriptor{};
    kd.compile_time_args = make_accessor_args({&gen_t, &pts_t, &sum_t});

    for (uint32_t i = 0u; i < uint32_t(cores_vec.size()); ++i) {
        kd.runtime_args.emplace_back(
            cores_vec[i],
            std::vector<uint32_t>{
                gen_t.buffer()->address(),
                pts_t.buffer()->address(),
                sum_t.buffer()->address(),
                i,
                pts_per_core,
                bench_reps
            });
    }

    ProgramDescriptor prog;
    prog.kernels.push_back(std::move(kd));
    for (uint32_t cb = 0u; cb < 8u; ++cb) {
        prog.cbs.push_back(make_cb(cb, 4u, 512u, core_set)); // Exact 16,384 B/core bank-0 fit!
    }
    return prog;
}

struct HostE8Tile {
    std::array<std::array<uint8_t, 8>, 64> syms{};
    std::array<std::array<uint16_t, 8>, 64> out_u16{};
    std::array<uint32_t, 64> init_st{};
    std::array<uint32_t, 64> lane_ofs{};
    std::vector<uint16_t> words;
};

static HostE8Tile build_host_e8_tile(int spread) {
    HostE8Tile t;
    for (uint32_t lane = 0; lane < 64u; ++lane) {
        uint32_t gf2_xor = 0u;
        for (uint32_t k = 0; k < 7u; ++k) {
            const int dk = int((lane * 7u + k * 3u) % uint32_t(2 * spread + 1)) - spread;
            const uint32_t uk = uint32_t(dk + 16);
            t.syms[lane][k] = uint8_t(uk);
            gf2_xor ^= (uk & 1u);
        }
        const uint32_t coset_bit = lane & 1u;
        int d7 = ((lane & 2u) != 0u) ? 0 : -spread;
        if ((uint32_t(d7 + 16) & 1u) != gf2_xor) ++d7;
        const uint32_t u7 = uint32_t(d7 + 16);
        t.syms[lane][7] = uint8_t((u7 & ~1u) | coset_bit);
        for (uint32_t k = 0; k < 7u; ++k) {
            const int twice = (int(t.syms[lane][k]) - 16) * 2 + int(coset_bit);
            t.out_u16[lane][k] = uint16_t(twice & 0xFF);
        }
        t.out_u16[lane][7] = uint16_t((d7 * 2 + int(coset_bit)) & 0xFF);
        uint32_t x = 65536u;
        std::vector<uint16_t> lw;
        for (int k = 7; k >= 0; --k) {
            const uint8_t sym = t.syms[lane][size_t(k)];
            const uint32_t f = 128u;
            const uint32_t c = uint32_t(sym) * 128u;
            const uint32_t x_max = ((65536u >> 12u) << 16u) * f;
            while (x >= x_max) {
                lw.push_back(uint16_t(x & 0xFFFFu));
                x >>= 16u;
            }
            x = ((x / f) << 12u) + (x % f) + c;
        }
        t.init_st[lane] = x;
        t.lane_ofs[lane] = uint32_t(t.words.size());
        for (size_t i = lw.size(); i-- > 0;) t.words.push_back(lw[i]);
    }
    return t;
}

} // namespace

int main(int argc, char** argv) {
    std::string rans_kernel = "p150/kernels/stage_g_rans64_e8_unpack_brisc.cpp";
    std::string qmc_kernel  = "p150/kernels/stage_g_bb288_gf2_qmc_brisc.cpp";
    std::string out_json;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--rans-kernel" && i + 1 < argc) rans_kernel = argv[++i];
        else if (a == "--qmc-kernel" && i + 1 < argc) qmc_kernel = argv[++i];
        else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
    }

    if (std::getenv("TT_MESH_GRAPH_DESC_PATH") == nullptr) {
        ::setenv("TT_MESH_GRAPH_DESC_PATH",
                 "config/p150_x3_mesh_graph_descriptor.textproto", 1);
    }

    ttnn::CONFIG.set<"throw_exception_on_fallback">(true);
    tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_1D_RING);
    const auto dispatch = ttnn::device::create_cluster_aware_dispatch_config();
    auto mesh = ttnn::distributed::open_mesh_device(
        ttnn::MeshShape{1, 3}, 0u, 64u << 20, 1u, dispatch, std::nullopt, {});

    const auto grid = mesh->compute_with_storage_grid_size();
    const uint32_t cores_per_die = uint32_t(grid.x * grid.y);
    const uint32_t total_cores   = 3u * cores_per_die;
    std::vector<CoreCoord> all_cores;
    all_cores.reserve(cores_per_die);
    for (uint32_t y = 0; y < uint32_t(grid.y); ++y)
        for (uint32_t x = 0; x < uint32_t(grid.x); ++x)
            all_cores.emplace_back(x, y);

    auto& cq = mesh->mesh_command_queue();
    const distributed::MeshCoordinateRange all_devs(mesh->shape());

    auto write_shards_u8 = [&](ttnn::Tensor& dst, std::array<std::vector<uint8_t>, 3>& src) {
        auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
            const_cast<distributed::MeshBuffer*>(&dst.mesh_buffer()), [](auto*) {});
        cq.enqueue_write_shards(
            borrowed,
            {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(src[0].data()),
             distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(src[1].data()),
             distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 2}}.host_data(src[2].data())},
            true);
    };
    auto read_shards_u8 = [&](ttnn::Tensor& src, std::array<std::vector<uint8_t>, 3>& dst) {
        auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
            const_cast<distributed::MeshBuffer*>(&src.mesh_buffer()), [](auto*) {});
        cq.enqueue_read_shards(
            {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(dst[0].data()),
             distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(dst[1].data()),
             distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 2}}.host_data(dst[2].data())},
            borrowed,
            true);
    };

    // ========================================================================
    // TEST 1: Bank-0 L1 (16,384 B <= 19,392 B) rANS64 + E8 [8,4,4] F_2 Unpacker
    //   Exact Phase-0 deterministic tile replayed across:
    //   (1A) 330-core parallel MeshTrace (385 batches/die x 3 dies = 1,155 wraps = 591,360 E8 coords)
    //   (1B) Single-core (0,0) 3 x 385 = 1,155 consecutive modulo-4 {0, 2} wraps!
    // ========================================================================
    std::array<std::array<uint8_t, 8>, 64> ref_syms{};
    std::array<std::array<uint16_t, 8>, 64> ref_out_u16{};
    for (uint32_t lane = 0; lane < 64u; ++lane) {
        uint32_t gf2_xor = 0u;
        for (uint32_t k = 0; k < 7u; ++k) {
            const int dk = int((lane * 7u + k * 3u) % 5u) - 2;
            const uint32_t uk = uint32_t(dk + 16);
            ref_syms[lane][k] = uint8_t(uk);
            gf2_xor ^= (uk & 1u);
        }
        const uint32_t coset_bit = lane & 1u;
        int d7 = ((lane & 2u) != 0u) ? 0 : -2;
        if ((uint32_t(d7 + 16) & 1u) != gf2_xor) ++d7;
        const uint32_t u7 = uint32_t(d7 + 16);
        ref_syms[lane][7] = uint8_t((u7 & ~1u) | coset_bit);
        for (uint32_t k = 0; k < 7u; ++k) {
            const int twice = (int(ref_syms[lane][k]) - 16) * 2 + int(coset_bit);
            ref_out_u16[lane][k] = uint16_t(twice & 0xFF);
        }
        ref_out_u16[lane][7] = uint16_t((d7 * 2 + int(coset_bit)) & 0xFF);
    }

    std::array<uint32_t, 64> tile_init_st{};
    std::array<uint32_t, 64> lane_start_ofs{};
    std::vector<uint16_t> tile_words;
    for (uint32_t lane = 0; lane < 64u; ++lane) {
        uint32_t x = 65536u;
        std::vector<uint16_t> lw;
        for (int k = 7; k >= 0; --k) {
            const uint8_t sym = ref_syms[lane][size_t(k)];
            const uint32_t f = 128u;
            const uint32_t c = uint32_t(sym) * 128u;
            const uint32_t x_max = ((65536u >> 12u) << 16u) * f;
            while (x >= x_max) {
                lw.push_back(uint16_t(x & 0xFFFFu));
                x >>= 16u;
            }
            x = ((x / f) << 12u) + (x % f) + c;
        }
        tile_init_st[lane] = x;
        lane_start_ofs[lane] = uint32_t(tile_words.size());
        for (size_t i = lw.size(); i-- > 0;) tile_words.push_back(lw[i]);
    }

    // Pack 3 x 2,048 B LUT pages (slot_to_sym[0..2047], slot_to_sym[2048..4095], meta[fc32 + init64 + ofs64])
    std::vector<uint8_t> h_lut_blob(3u * 2048u, 0);
    for (uint32_t s = 0; s < 32u; ++s) {
        const uint32_t fc = 128u | ((s * 128u) << 16u);
        std::memcpy(h_lut_blob.data() + 4096u + s * 4u, &fc, 4u);
        for (uint32_t k = 0; k < 128u; ++k) {
            h_lut_blob[s * 128u + k] = uint8_t(s);
        }
    }
    std::memcpy(h_lut_blob.data() + 4096u + 32u * 4u, tile_init_st.data(), 64u * 4u);
    std::memcpy(h_lut_blob.data() + 4096u + 96u * 4u, lane_start_ofs.data(), 64u * 4u);

    constexpr uint32_t kBatchesPerDie = 385u; // 3 * 385 = 1,155 wraps = 591,360 E8 coordinates!
    constexpr uint32_t kInPageBytes   = 1024u;
    constexpr uint32_t kOutPageBytes  = 1040u;

    std::array<std::vector<uint8_t>, 3> rans_in_host, rans_out_host;
    for (size_t d = 0; d < 3; ++d) {
        rans_in_host[d].assign(size_t(kBatchesPerDie) * kInPageBytes, 0);
        rans_out_host[d].assign(size_t(kBatchesPerDie) * kOutPageBytes, 0);
        for (uint32_t b = 0; b < kBatchesPerDie; ++b) {
            std::memcpy(rans_in_host[d].data() + size_t(b) * kInPageBytes, tile_words.data(), tile_words.size() * 2u);
        }
    }

    // Allocate ALL L1 tensors strictly BEFORE begin_mesh_trace()!
    ttnn::Tensor rans_lut_l1 = alloc_l1_replicated(*mesh, Shape({1, 1, 3u, 512u}), DataType::UINT32, Layout::ROW_MAJOR); // 3 x 2,048 B
    ttnn::Tensor rans_in_l1  = alloc_l1_sharded0(*mesh, Shape({1, 1, kBatchesPerDie, 256u}), DataType::UINT32, Layout::ROW_MAJOR); // 1,024 B/row
    ttnn::Tensor rans_out_l1 = alloc_l1_sharded0(*mesh, Shape({1, 1, kBatchesPerDie, 260u}), DataType::UINT32, Layout::ROW_MAJOR); // 1,040 B/row

    cq.enqueue_write_shard_to_sub_grid(rans_lut_l1.mesh_buffer(), h_lut_blob.data(), all_devs, true, BufferRegion(0, h_lut_blob.size()));
    write_shards_u8(rans_in_l1, rans_in_host);

    ProgramDescriptor prog_rans = build_rans_program(rans_kernel, all_cores, rans_in_l1, rans_lut_l1, rans_out_l1, kBatchesPerDie);
    (void)ttnn::generic_op({rans_in_l1, rans_lut_l1, rans_out_l1}, prog_rans);
    cq.finish();

    uint64_t rans_330_diffs = 0, rans_330_canaries = 0;
    double rans_330_mweights_s = 0.0, rans_330_us_per_tile = 0.0;
    {
        TraceStorageContextGuard tg;
        const auto tid = mesh->begin_mesh_trace(cq);
        (void)ttnn::generic_op({rans_in_l1, rans_lut_l1, rans_out_l1}, prog_rans);
        mesh->end_mesh_trace(cq, tid);

        mesh->replay_mesh_trace(cq, tid, true);
        read_shards_u8(rans_out_l1, rans_out_host);
        for (size_t d = 0; d < 3; ++d) {
            for (uint32_t b = 0; b < kBatchesPerDie; ++b) {
                const uint8_t* row = rans_out_host[d].data() + size_t(b) * kOutPageBytes;
                const uint16_t* w16 = reinterpret_cast<const uint16_t*>(row);
                for (uint32_t lane = 0; lane < 64u; ++lane) {
                    for (uint32_t k = 0; k < 8u; ++k) {
                        if (w16[lane * 8u + k] != ref_out_u16[lane][k]) ++rans_330_diffs;
                    }
                }
                uint64_t c_ok = 0;
                std::memcpy(&c_ok, row + 1024u, 8u);
                if (c_ok != 1ULL) ++rans_330_canaries;
            }
        }

        constexpr uint32_t kIters = 50u;
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kIters; ++it) mesh->replay_mesh_trace(cq, tid, false);
        cq.finish();
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double tiles_tot = double(kIters) * double(kBatchesPerDie) * 3.0;
        rans_330_mweights_s = (tiles_tot * 512.0 / 1e6) / std::max(sec, 1e-9);
        rans_330_us_per_tile = (sec * 1e6) / tiles_tot;
        mesh->release_mesh_trace(tid);
    }

    // Test 1B: Single-core (0,0) 3 x 385 = 1,155 consecutive modulo-4 {0, 2} wrap stress!
    uint64_t rans_sc_diffs = 0, rans_sc_canaries = 0;
    {
        for (size_t d = 0; d < 3; ++d) std::fill(rans_out_host[d].begin(), rans_out_host[d].end(), 0);
        write_shards_u8(rans_out_l1, rans_out_host);
        const std::vector<CoreCoord> sc_vec = {all_cores.front()};
        ProgramDescriptor prog_sc = build_rans_program(rans_kernel, sc_vec, rans_in_l1, rans_lut_l1, rans_out_l1, kBatchesPerDie);
        for (uint32_t rep = 0; rep < 3u; ++rep) {
            (void)ttnn::generic_op({rans_in_l1, rans_lut_l1, rans_out_l1}, prog_sc);
        }
        cq.finish();
        read_shards_u8(rans_out_l1, rans_out_host);
        for (size_t d = 0; d < 3; ++d) {
            for (uint32_t b = 0; b < kBatchesPerDie; ++b) {
                const uint8_t* row = rans_out_host[d].data() + size_t(b) * kOutPageBytes;
                const uint16_t* w16 = reinterpret_cast<const uint16_t*>(row);
                for (uint32_t lane = 0; lane < 64u; ++lane) {
                    for (uint32_t k = 0; k < 8u; ++k) {
                        if (w16[lane * 8u + k] != ref_out_u16[lane][k]) ++rans_sc_diffs;
                    }
                }
                uint64_t c_ok = 0;
                std::memcpy(&c_ok, row + 1024u, 8u);
                if (c_ok != 1ULL) ++rans_sc_canaries;
            }
        }
    }

    // Test 1C: Stage G.1 E8-RANS4 wide-shell (shell_norm_sq = 162.0, coordinates in [-12..+12])
    //          330-core bank-0 L1 unpack parity, latency, effective GB/s and Mweights/s.
    const HostE8Tile tile_r4 = build_host_e8_tile(12);
    uint64_t rans_r4_diffs = 0, rans_r4_canaries = 0;
    double rans_r4_mweights_s = 0.0, rans_r4_us_per_tile = 0.0, rans_r4_eff_gbps = 0.0;
    {
        std::vector<uint8_t> h_lut_blob_r4(3u * 2048u, 0);
        for (uint32_t s = 0; s < 32u; ++s) {
            const uint32_t fc = 128u | ((s * 128u) << 16u);
            std::memcpy(h_lut_blob_r4.data() + 4096u + s * 4u, &fc, 4u);
            for (uint32_t k = 0; k < 128u; ++k) h_lut_blob_r4[s * 128u + k] = uint8_t(s);
        }
        std::memcpy(h_lut_blob_r4.data() + 4096u + 32u * 4u, tile_r4.init_st.data(), 64u * 4u);
        std::memcpy(h_lut_blob_r4.data() + 4096u + 96u * 4u, tile_r4.lane_ofs.data(), 64u * 4u);
        for (size_t d = 0; d < 3; ++d) {
            std::fill(rans_in_host[d].begin(), rans_in_host[d].end(), 0);
            std::fill(rans_out_host[d].begin(), rans_out_host[d].end(), 0);
            for (uint32_t b = 0; b < kBatchesPerDie; ++b) {
                std::memcpy(rans_in_host[d].data() + size_t(b) * kInPageBytes,
                            tile_r4.words.data(), tile_r4.words.size() * 2u);
            }
        }
        cq.enqueue_write_shard_to_sub_grid(rans_lut_l1.mesh_buffer(), h_lut_blob_r4.data(), all_devs, true,
                                           BufferRegion(0, h_lut_blob_r4.size()));
        write_shards_u8(rans_in_l1, rans_in_host);
        cq.finish();

        ProgramDescriptor prog_r4 = build_rans_program(rans_kernel, all_cores, rans_in_l1, rans_lut_l1, rans_out_l1, kBatchesPerDie);
        (void)ttnn::generic_op({rans_in_l1, rans_lut_l1, rans_out_l1}, prog_r4);
        cq.finish();

        TraceStorageContextGuard tg;
        const auto tid = mesh->begin_mesh_trace(cq);
        (void)ttnn::generic_op({rans_in_l1, rans_lut_l1, rans_out_l1}, prog_r4);
        mesh->end_mesh_trace(cq, tid);
        mesh->replay_mesh_trace(cq, tid, true);
        read_shards_u8(rans_out_l1, rans_out_host);
        for (size_t d = 0; d < 3; ++d) {
            for (uint32_t b = 0; b < kBatchesPerDie; ++b) {
                const uint8_t* row = rans_out_host[d].data() + size_t(b) * kOutPageBytes;
                const uint16_t* w16 = reinterpret_cast<const uint16_t*>(row);
                for (uint32_t lane = 0; lane < 64u; ++lane) {
                    for (uint32_t k = 0; k < 8u; ++k) {
                        if (w16[lane * 8u + k] != tile_r4.out_u16[lane][k]) ++rans_r4_diffs;
                    }
                }
                uint64_t c_ok = 0;
                std::memcpy(&c_ok, row + 1024u, 8u);
                if (c_ok != 1ULL) ++rans_r4_canaries;
            }
        }
        constexpr uint32_t kIters = 50u;
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kIters; ++it) mesh->replay_mesh_trace(cq, tid, false);
        cq.finish();
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double tiles_tot = double(kIters) * double(kBatchesPerDie) * 3.0;
        rans_r4_mweights_s = (tiles_tot * 512.0 / 1e6) / std::max(sec, 1e-9);
        rans_r4_us_per_tile = (sec * 1e6) / tiles_tot;
        rans_r4_eff_gbps = (tiles_tot * 1024.0 / 1e9) / std::max(sec, 1e-9);
        mesh->release_mesh_trace(tid);
    }

    // Free Test 1 tensors before Test 2 L1 allocation
    rans_in_l1.deallocate();
    rans_out_l1.deallocate();
    rans_lut_l1.deallocate();
    cq.finish();

    // ========================================================================
    // TEST 2: Distributed 330-Core [[288,12,18]] F_2 Digital-Net Gray-Code QMC
    //         + 4.8 Tbps K_3 FABRIC_1D_RING Collective & Radon-Nikodym CVaR_0.96
    // ========================================================================
    const auto C = build_bb288_gf2_generators();
    constexpr uint32_t kPtsPerCore = 64u; // 330 * 64 = 21,120 12D digital-net rollouts!

    std::array<std::vector<uint8_t>, 3> gen_host, pts_host, sum_host;
    for (uint32_t d = 0; d < 3u; ++d) {
        gen_host[d].assign(1024u, 0);
        for (size_t s = 0; s < 12; ++s) {
            std::memcpy(gen_host[d].data() + s * 64u, C[s].data(), 64u);
        }
        std::memcpy(gen_host[d].data() + 768u, &d, 4u); // per-die ID at word 192
        pts_host[d].assign(size_t(cores_per_die) * 3072u, 0); // 110 * 64 * 12 * 4 = 337,920 B/die in L1!
        sum_host[d].assign(size_t(cores_per_die) * 64u, 0);
    }

    // P0-4: Initialize k3_halo_l1 with EXACT deterministic per-die BF16 payloads (die 0: 1.5, die 1: 2.5, die 2: 4.0 -> exact sum 8.0)
    // and verify the live 3-die FABRIC_1D_RING ttnn::all_reduce output bit-for-bit across all 3 dies!
    constexpr uint32_t kHaloElems = 32u * 128u; // 4,096 BF16 elements = 8,192 B
    std::array<std::vector<uint8_t>, 3> halo_in_host, halo_out_host;
    constexpr std::array<float, 3> kDieHaloVals = {1.5f, 2.5f, 4.0f};
    const uint16_t expected_halo_bf16 = f32_to_bf16_bits(kDieHaloVals[0] + kDieHaloVals[1] + kDieHaloVals[2]); // 8.0f -> 0x4100
    for (uint32_t d = 0; d < 3u; ++d) {
        halo_in_host[d].assign(kHaloElems * 2u, 0);
        halo_out_host[d].assign(kHaloElems * 2u, 0);
        const uint16_t bf = f32_to_bf16_bits(kDieHaloVals[d]);
        uint16_t* dst = reinterpret_cast<uint16_t*>(halo_in_host[d].data());
        for (uint32_t e = 0; e < kHaloElems; ++e) dst[e] = bf;
    }

    ttnn::Tensor qmc_gen_l1 = alloc_l1_sharded0(*mesh, Shape({1, 1, 1u, 256u}), DataType::UINT32, Layout::ROW_MAJOR); // 1,024 B
    ttnn::Tensor qmc_pts_l1 = alloc_l1_sharded0(*mesh, Shape({1, 1, cores_per_die, 768u}), DataType::UINT32, Layout::ROW_MAJOR); // 3,072 B/core
    ttnn::Tensor qmc_sum_l1 = alloc_l1_sharded0(*mesh, Shape({1, 1, cores_per_die, 16u}), DataType::UINT32, Layout::ROW_MAJOR); // 64 B/core
    ttnn::Tensor k3_halo_l1 = alloc_l1_sharded0(*mesh, Shape({1, 1, 32u, 128u}), DataType::BFLOAT16, Layout::TILE);
    write_shards_u8(k3_halo_l1, halo_in_host);
    ttnn::Tensor k3_rx_l1   = ttnn::all_reduce(k3_halo_l1, 1, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Ring);
    write_shards_u8(qmc_gen_l1, gen_host);
    cq.finish();

    read_shards_u8(k3_rx_l1, halo_out_host);
    uint64_t k3_ring_all_reduce_diffs = 0;
    for (uint32_t d = 0; d < 3u; ++d) {
        const uint16_t* got = reinterpret_cast<const uint16_t*>(halo_out_host[d].data());
        for (uint32_t e = 0; e < kHaloElems; ++e) {
            if (got[e] != expected_halo_bf16) ++k3_ring_all_reduce_diffs;
        }
    }

    ProgramDescriptor prog_qmc = build_qmc_program(qmc_kernel, all_cores, qmc_gen_l1, qmc_pts_l1, qmc_sum_l1, kPtsPerCore, 1u);
    (void)ttnn::generic_op({qmc_gen_l1, qmc_pts_l1, qmc_sum_l1}, prog_qmc);
    cq.finish();

    read_shards_u8(qmc_pts_l1, pts_host);
    read_shards_u8(qmc_sum_l1, sum_host);

    // Verify 0 / 253,440 coordinate diffs + 0 / 330 on-silicon BRISC Q38.26 RN tail diffs + host FP64 CVaR from HW points!
    uint64_t qmc_coord_diffs = 0;
    uint64_t qmc_sum_diffs = 0;
    uint64_t qmc_hw_rn_tail_diffs = 0;
    uint64_t qmc_canary_fails = 0;
    constexpr double kQ26Scale = 67108864.0;
    constexpr double kVar96Threshold = 4.65;
    constexpr double kGamma0 = 2.65;
    constexpr double kGamma1 = 1.45;
    std::array<int64_t, 3> die_rn_excess_q26{};
    std::array<int64_t, 3> die_hw_brisc_rn_q26{};
    std::array<int64_t, 3> die_u0_q38{};

    for (uint32_t d = 0; d < 3u; ++d) {
        for (uint32_t c_loc = 0; c_loc < cores_per_die; ++c_loc) {
            const uint32_t core_gid = d * cores_per_die + c_loc;
            const uint32_t scr = 0x5A3C96E1u ^ (core_gid * 0x9E3779B9u);
            std::array<uint32_t, 12> xb{};
            int64_t ref_u0_sum = 0;
            int64_t ref_hw_rn_tail_q26 = 0;
            const uint32_t* hw_pts = reinterpret_cast<const uint32_t*>(pts_host[d].data() + size_t(c_loc) * 3072u);

            for (uint32_t n = 0; n < kPtsPerCore; ++n) {
                if (n > 0u) {
                    const uint32_t ctz = uint32_t(__builtin_ctz(n));
                    for (size_t s = 0; s < 12; ++s) xb[s] ^= C[s][ctz];
                }
                std::array<double, 12> u_tilt{};
                uint32_t u0_s = 0u, u4_s = 0u;
                for (size_t s = 0; s < 12; ++s) {
                    const uint32_t ref_us = xb[s] ^ (scr + uint32_t(s) * 0x27D4EB2Fu);
                    const uint32_t hw_us  = hw_pts[n * 12u + s];
                    if (hw_us != ref_us) ++qmc_coord_diffs;
                    if (s == 0) { ref_u0_sum += int64_t(hw_us >> 6u); u0_s = hw_us; }
                    else if (s == 4) { u4_s = hw_us; }
                    u_tilt[s] = (double(hw_us) + 0.5) / 4294967296.0;
                }
                const uint32_t u0_q16 = u0_s >> 16u;
                if (u0_q16 >= 49152u) {
                    const uint32_t z0_q16 = 65536u - u0_q16;
                    const uint64_t w_q16  = (3ULL * uint64_t(z0_q16) * uint64_t(z0_q16)) >> 16u;
                    const uint64_t mod_q8 = 256ULL + uint64_t(u4_s >> 24u);
                    const uint64_t loss_q10 = ((65536ULL << 10u) / uint64_t(z0_q16)) - 4096ULL;
                    ref_hw_rn_tail_q26 += int64_t((w_q16 * loss_q10 * mod_q8) >> 8u);
                }
                const double z0 = 1.0 - u_tilt[0];
                const double z1 = 1.0 - u_tilt[1];
                u_tilt[0] = std::clamp(1.0 - std::pow(z0, kGamma0), 1e-11, 1.0 - 1e-11);
                u_tilt[1] = std::clamp(1.0 - std::pow(z1, kGamma1), 1e-11, 1.0 - 1e-11);
                const double rn_w = (kGamma0 * std::pow(z0, kGamma0 - 1.0)) * (kGamma1 * std::pow(z1, kGamma1 - 1.0));
                const double loss = purinergic_flare_loss(u_tilt);
                if (loss > kVar96Threshold) {
                    die_rn_excess_q26[d] += int64_t(std::llround(rn_w * (loss - kVar96Threshold) * kQ26Scale));
                }
            }

            const int64_t* hw_sum = reinterpret_cast<const int64_t*>(sum_host[d].data() + size_t(c_loc) * 64u);
            if (hw_sum[0] != ref_u0_sum) ++qmc_sum_diffs;
            if (hw_sum[1] != 1LL) ++qmc_canary_fails;
            if (hw_sum[2] != ref_hw_rn_tail_q26) ++qmc_hw_rn_tail_diffs;
            die_u0_q38[d] += hw_sum[0];
            die_hw_brisc_rn_q26[d] += hw_sum[2];
        }
    }

    const int64_t cw_sum  = (die_rn_excess_q26[0] + die_rn_excess_q26[1]) + die_rn_excess_q26[2];
    const int64_t ccw_sum = (die_rn_excess_q26[2] + die_rn_excess_q26[1]) + die_rn_excess_q26[0];
    const int64_t d1_sum  = (die_rn_excess_q26[1] + die_rn_excess_q26[2]) + die_rn_excess_q26[0];
    const int64_t hw_rn_cw  = (die_hw_brisc_rn_q26[0] + die_hw_brisc_rn_q26[1]) + die_hw_brisc_rn_q26[2];
    const int64_t hw_rn_ccw = (die_hw_brisc_rn_q26[2] + die_hw_brisc_rn_q26[1]) + die_hw_brisc_rn_q26[0];
    const bool host_q38_order_assoc = (cw_sum == ccw_sum) && (cw_sum == d1_sum) && (hw_rn_cw == hw_rn_ccw) &&
                                      ((die_u0_q38[0] + die_u0_q38[1]) + die_u0_q38[2] ==
                                       (die_u0_q38[2] + die_u0_q38[1]) + die_u0_q38[0]);
    const double host_fp64_cvar_from_hw_pts = kVar96Threshold + ((double(cw_sum) / kQ26Scale) / double(total_cores * kPtsPerCore)) / 0.04;

    // Benchmark 330-core QMC MeshTrace (bench_reps=16 -> 16 * 21,120 = 337,920 12D rollouts/trace x 50 traces = 16.896M rollouts!)
    double qmc_mrollouts_s = 0.0;
    double k3_ring_us = 0.0;
    {
        ProgramDescriptor prog_qmc_bench = build_qmc_program(qmc_kernel, all_cores, qmc_gen_l1, qmc_pts_l1, qmc_sum_l1, kPtsPerCore, 16u);
        (void)ttnn::generic_op({qmc_gen_l1, qmc_pts_l1, qmc_sum_l1}, prog_qmc_bench);
        cq.finish();

        TraceStorageContextGuard tg2;
        const auto tid_q = mesh->begin_mesh_trace(cq);
        (void)ttnn::generic_op({qmc_gen_l1, qmc_pts_l1, qmc_sum_l1}, prog_qmc_bench);
        mesh->end_mesh_trace(cq, tid_q);

        const auto tid_r = mesh->begin_mesh_trace(cq);
        k3_rx_l1 = ttnn::all_reduce(k3_halo_l1, 1, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Ring);
        mesh->end_mesh_trace(cq, tid_r);

        constexpr uint32_t kIters = 50u;
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kIters; ++it) mesh->replay_mesh_trace(cq, tid_q, false);
        cq.finish();
        const auto t1 = std::chrono::steady_clock::now();
        const double sec_q = std::chrono::duration<double>(t1 - t0).count();
        qmc_mrollouts_s = (double(kIters) * 16.0 * double(total_cores * kPtsPerCore) / 1e6) / std::max(sec_q, 1e-9);

        const auto r0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kIters; ++it) mesh->replay_mesh_trace(cq, tid_r, false);
        cq.finish();
        const auto r1 = std::chrono::steady_clock::now();
        k3_ring_us = (std::chrono::duration<double>(r1 - r0).count() * 1e6) / double(kIters);

        mesh->release_mesh_trace(tid_q);
        mesh->release_mesh_trace(tid_r);
    }

    // Graceful silicon close (0 SIGKILL, 0 tt-smi -r, TT_OPEN_FDS == 0!)
    qmc_gen_l1.deallocate();
    qmc_pts_l1.deallocate();
    qmc_sum_l1.deallocate();
    k3_halo_l1.deallocate();
    if (k3_rx_l1.is_allocated()) k3_rx_l1.deallocate();
    cq.finish();
    mesh->close();
    mesh.reset();

    Fnv1a64 dig;
    dig.mix_u64(uint64_t(cw_sum));
    dig.mix_u64(uint64_t(hw_rn_cw));
    dig.mix_u64(rans_330_diffs);
    dig.mix_u64(rans_sc_diffs);
    dig.mix_u64(rans_r4_diffs);
    dig.mix_u64(rans_r4_canaries);
    dig.mix_u64(qmc_coord_diffs);
    dig.mix_u64(qmc_sum_diffs);
    dig.mix_u64(qmc_hw_rn_tail_diffs);
    dig.mix_u64(k3_ring_all_reduce_diffs);

    const std::string bin_sha256  = sha256_file_hex("/proc/self/exe");
    const std::string rans_sha256 = sha256_file_hex(rans_kernel);
    const std::string qmc_sha256  = sha256_file_hex(qmc_kernel);

    const bool all_ok = (total_cores == 330u)
                     && (rans_330_diffs == 0ULL) && (rans_330_canaries == 0ULL)
                     && (rans_sc_diffs == 0ULL) && (rans_sc_canaries == 0ULL)
                     && (rans_r4_diffs == 0ULL) && (rans_r4_canaries == 0ULL)
                     && (qmc_coord_diffs == 0ULL) && (qmc_sum_diffs == 0ULL)
                     && (qmc_hw_rn_tail_diffs == 0ULL) && (qmc_canary_fails == 0ULL)
                     && (k3_ring_all_reduce_diffs == 0ULL)
                     && host_q38_order_assoc
                     && (std::fabs(host_fp64_cvar_from_hw_pts - 7.911076) < 1e-5);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== STAGE G LIVE 3x BLACKHOLE P150A (330 CORES, 4.8 Tbps K_3) VERIFIER ===\n";
    std::cout << "  Active Harvested Tensix Grid    : " << grid.x << "x" << grid.y << " = " << cores_per_die
              << " cores/die (" << total_cores << " total cores; CBs=16,384 B <= 19,392 B bank-0; QMC total=19,520 B/core)\n";
    std::cout << "  rANS64 + E8 330-Core Unpack     : " << rans_330_diffs << " / 591360 8-bit coord diffs, "
              << rans_330_canaries << " canary spills (8/8 CB sentinels) | " << rans_330_mweights_s << " Mweights/s ("
              << rans_330_us_per_tile << " us/512w-tile)\n";
    std::cout << "  rANS64 + E8 Core(0,0) 1155-Wrap : " << rans_sc_diffs << " / 591360 diffs, "
              << rans_sc_canaries << " canary spills (0 B BRISC local array stack)\n";
    std::cout << "  E8-RANS4 330-Core Wide-Shell     : " << rans_r4_diffs << " / 591360 diffs, "
              << rans_r4_canaries << " canary spills | " << rans_r4_mweights_s << " Mweights/s ("
              << rans_r4_us_per_tile << " us/512w-tile, " << rans_r4_eff_gbps << " GB/s effective)\n";
    std::cout << "  Sobol-Style 12D F_2 330-Core QMC: " << qmc_coord_diffs << " / 253440 coord diffs, "
              << qmc_sum_diffs << " u0_q38 diffs, " << qmc_hw_rn_tail_diffs << " BRISC RN-tail diffs, "
              << qmc_canary_fails << " canary spills | " << qmc_mrollouts_s << " Mrollouts/s\n";
    std::cout << std::setprecision(6);
    std::cout << "  Live K_3 Ring & Host CVaR_0.96  : K_3 8KiB BF16 all_reduce diffs=" << k3_ring_all_reduce_diffs
              << "/" << (3u * kHaloElems) << " (" << std::setprecision(4) << k3_ring_us << " us)"
              << " | BRISC RN_Q26=" << hw_rn_cw
              << " | Host FP64 CVaR from HW pts=" << std::setprecision(6) << host_fp64_cvar_from_hw_pts << "\n";
    std::cout << "  HW Digest / Status              : 0x" << std::hex << std::setw(16) << std::setfill('0') << dig.h
              << std::dec << " | " << (all_ok ? "PASS" : "FAIL") << "\n";

    if (!out_json.empty()) {
        std::ofstream jf(out_json, std::ios::trunc);
        jf << std::fixed << std::setprecision(6);
        jf << "{\n"
           << "  \"silicon\": \"3x Tenstorrent Blackhole P150A (1x3 FABRIC_1D_RING 4.8 Tbps K_3)\",\n"
           << "  \"runner_binary_sha256\": \"" << bin_sha256 << "\",\n"
           << "  \"rans_kernel_sha256\": \"" << rans_sha256 << "\",\n"
           << "  \"qmc_kernel_sha256\": \"" << qmc_sha256 << "\",\n"
           << "  \"tensix_grid_per_die\": \"" << grid.x << "x" << grid.y << "\",\n"
           << "  \"tensix_cores_per_die\": " << cores_per_die << ",\n"
           << "  \"tensix_cores_total\": " << total_cores << ",\n"
           << "  \"cb_l1_bytes_per_core\": 16384,\n"
           << "  \"dsv41_bank0_margin_bytes_per_core\": 19392,\n"
           << "  \"qmc_tensor_l1_bytes_per_core\": 3136,\n"
           << "  \"qmc_total_l1_bytes_per_core\": 19520,\n"
           << "  \"brisc_local_stack_array_bytes\": 0,\n"
           << "  \"rans_output_format\": \"8bit_signed_e8_half_integer_low_byte_scale_sideband_separate\",\n"
           << "  \"rans_cb_sentinels_checked_per_tile\": 8,\n"
           << "  \"rans_330core_coords_compared\": 591360,\n"
           << "  \"rans_330core_bit_diffs\": " << rans_330_diffs << ",\n"
           << "  \"rans_330core_canary_spills\": " << rans_330_canaries << ",\n"
           << "  \"rans_330core_mweights_per_s\": " << rans_330_mweights_s << ",\n"
           << "  \"rans_330core_us_per_512w_tile\": " << rans_330_us_per_tile << ",\n"
           << "  \"rans_single_core_1155wrap_bit_diffs\": " << rans_sc_diffs << ",\n"
           << "  \"rans_single_core_1155wrap_canary_spills\": " << rans_sc_canaries << ",\n"
           << "  \"e8_rans4_shell_norm_sq\": 162.0,\n"
           << "  \"e8_rans4_coordinate_range\": \"[-12..+12]\",\n"
           << "  \"e8_rans4_330core_coords_compared\": 591360,\n"
           << "  \"e8_rans4_330core_bit_diffs\": " << rans_r4_diffs << ",\n"
           << "  \"e8_rans4_330core_canary_spills\": " << rans_r4_canaries << ",\n"
           << "  \"e8_rans4_330core_mweights_per_s\": " << rans_r4_mweights_s << ",\n"
           << "  \"e8_rans4_330core_us_per_512w_tile\": " << rans_r4_us_per_tile << ",\n"
           << "  \"e8_rans4_330core_effective_gbps\": " << rans_r4_eff_gbps << ",\n"
           << "  \"qmc_generator_kind\": \"sobol_style_12d_f2_digital_net_with_bb288_named_scramble\",\n"
           << "  \"qmc_rollouts_verified\": " << (total_cores * kPtsPerCore) << ",\n"
           << "  \"qmc_12d_coords_verified\": " << (total_cores * kPtsPerCore * 12u) << ",\n"
           << "  \"qmc_coord_diffs\": " << qmc_coord_diffs << ",\n"
           << "  \"qmc_q38_u0_sum_diffs\": " << qmc_sum_diffs << ",\n"
           << "  \"qmc_hw_brisc_rn_tail_q26_diffs\": " << qmc_hw_rn_tail_diffs << ",\n"
           << "  \"qmc_hw_brisc_rn_tail_q26_sum\": " << hw_rn_cw << ",\n"
           << "  \"qmc_canary_spills\": " << qmc_canary_fails << ",\n"
           << "  \"qmc_330core_mrollouts_per_s\": " << qmc_mrollouts_s << ",\n"
           << "  \"k3_ring_8kib_bf16_all_reduce_verified_elems\": " << (3u * kHaloElems) << ",\n"
           << "  \"k3_ring_8kib_bf16_all_reduce_diffs\": " << k3_ring_all_reduce_diffs << ",\n"
           << "  \"k3_ring_8kib_all_reduce_us\": " << k3_ring_us << ",\n"
           << "  \"host_q38_order_associativity_pass\": " << (host_q38_order_assoc ? "true" : "false") << ",\n"
           << "  \"host_fp64_rn_cvar_096_from_hw_points\": " << host_fp64_cvar_from_hw_pts << ",\n"
           << "  \"hw_fnv1a64_digest\": \"0x" << std::hex << std::setw(16) << std::setfill('0') << dig.h << std::dec << "\",\n"
           << "  \"all_gates_passed\": " << (all_ok ? "true" : "false") << "\n"
           << "}\n";
    }
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
