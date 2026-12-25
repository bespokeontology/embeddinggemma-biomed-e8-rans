// SPDX-License-Identifier: Apache-2.0
// Pure C++20 3x Blackhole P150A Unified 1x3 FABRIC_1D_RING TP3 Lock-Free /dev/shm Worker Daemon
// for DeepSeek-V4.1-Flash-1214 (100% Uniform WHT128-HLUT4, 130 experts/layer = 5,200 experts).
// Zero Python anywhere. Serves M=1 decode, M=6/8 DSpark verify, and M=64..4096 prefill over /dsv41_p150_ipc.

#include "p150_dsv41_engine.hpp"
#include "dsv41_p150_l1.hpp"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <thread>

namespace {
volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }
}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string root_env = (std::getenv("DSV41_ROOT") != nullptr)
                                         ? std::string(std::getenv("DSV41_ROOT"))
                                         : std::string(".");
        std::string experts_dir = (std::getenv("DSV41_EXPERTS_HLUT4_DIR") != nullptr)
                                      ? std::string(std::getenv("DSV41_EXPERTS_HLUT4_DIR"))
                                      : (root_env + "/experts_hlut4");
        std::string kernels_dir = root_env + "/p150/kernels";
        std::string shm_name    = "/dsv41_p150_ipc";
        std::string router_perm;
        bool selfcheck_only     = false;
        uint32_t selfcheck_layer = 0u;
        bool enable_trace       = true;
        bool reuse_shm          = false;
        bool x16_relay          = true;
        bool use_ring_fabric    = true;
        std::string bench_ring_json;
        std::string dump_bf16_path;
        uint32_t max_layers     = 40u;
        uint32_t hot_shards     = dsv41::kP150DefaultHotShards;
        bool hot_shards_explicit = false;
        bool e8_rans4_mode      = false;
        uint32_t expert_base    = dsv41::DSV41_P150_EXPERT_BASE;
        uint32_t num_experts    = dsv41::DSV41_P150_NUM_EXPERTS;
        bool expert_base_explicit = false;
        bool num_experts_explicit = false;
        bool kdl_est_selftest   = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--link-check") {
                dsv41::p150_l1_geometry_report();
                if (!dsv41::p150_hot_shards_fit(hot_shards)) {
                    std::fprintf(stderr, "[P150_DSV41] Hot-shard geometry check FAILED for %u\n", unsigned(hot_shards));
                    return 2;
                }
                std::cout << "[P150_DSV41] Link check OK (no devices opened, hot_shards=" << hot_shards
                          << ", x16_relay=" << int(x16_relay) << ")\n";
                return 0;
            } else if (arg == "--model-dir" && i + 1 < argc) {
                const std::string md = argv[++i];
                experts_dir = md + "/experts_hlut4";
                kernels_dir = md + "/p150/kernels";
            } else if (arg == "--self-test" || arg == "--selfcheck-layer0") {
                selfcheck_only = true;
                selfcheck_layer = 0u;
            } else if (arg == "--selfcheck-layer" && i + 1 < argc) {
                selfcheck_only = true;
                selfcheck_layer = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if ((arg == "--experts-dir" || arg == "--packed-root") && i + 1 < argc) {
                experts_dir = argv[++i];
            } else if (arg == "--experts-e8-rans4-dir" && i + 1 < argc) {
                experts_dir = argv[++i];
                e8_rans4_mode = true;
            } else if (arg == "--p150-expert-base" && i + 1 < argc) {
                expert_base = static_cast<uint32_t>(std::stoul(argv[++i]));
                expert_base_explicit = true;
            } else if (arg == "--p150-experts" && i + 1 < argc) {
                num_experts = static_cast<uint32_t>(std::stoul(argv[++i]));
                num_experts_explicit = true;
            } else if (arg == "--kernels-dir" && i + 1 < argc) {
                kernels_dir = argv[++i];
            } else if (arg == "--shm" && i + 1 < argc) {
                shm_name = argv[++i];
            } else if (arg == "--max-layers" && i + 1 < argc) {
                max_layers = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--no-trace") {
                enable_trace = false;
            } else if (arg == "--reuse-shm") {
                reuse_shm = true;
            } else if ((arg == "--hot-shards" || arg == "--p150-l1-shards") && i + 1 < argc) {
                hot_shards = static_cast<uint32_t>(std::stoul(argv[++i]));
                hot_shards_explicit = true;
            } else if (arg == "--p150-x16-relay") {
                x16_relay = true;
            } else if (arg == "--no-p150-x16-relay") {
                x16_relay = false;
            } else if (arg == "--fabric-ring") {
                use_ring_fabric = true;
            } else if (arg == "--fabric-linear") {
                use_ring_fabric = false;
            } else if (arg == "--bench-ring-delta" && i + 1 < argc) {
                bench_ring_json = argv[++i];
            } else if (arg == "--dump-bf16" && i + 1 < argc) {
                dump_bf16_path = argv[++i];
            } else if ((arg == "--router-perm" || arg == "--expert-perm") && i + 1 < argc) {
                router_perm = argv[++i];
            } else if (arg == "--kdl-est-selftest") {
                kdl_est_selftest = true;
            }
        }

        if (e8_rans4_mode) {
            if (!expert_base_explicit) expert_base = dsv41::kP150E8DefaultExpertBase;
            if (!num_experts_explicit) num_experts = dsv41::kP150E8DefaultNumExperts;
            if (!hot_shards_explicit)  hot_shards  = dsv41::kP150E8DefaultHotShards;
            hot_shards = std::clamp<uint32_t>(hot_shards, dsv41::kP150MinHotShards, dsv41::kP150E8MaxHotL1Shards);
        } else {
            hot_shards = std::clamp<uint32_t>(hot_shards, dsv41::kP150MinHotShards, dsv41::kP150MaxHotL1Shards);
        }

        if (kdl_est_selftest) {
            // Wave 13 / Stage I-M4 (CA-21D): pure-C++ KDL EST sync self-test. Exercises the live
            // KdlEstEntry table bound to the CA-21C 15,728,640 B reserve, the read-only 0444
            // superpage sync (0 B prefix mutation), and the P_exec * P_taint == 0 taint isolation
            // without opening any TT-Metalium device or touching /dsv41_p150_ipc.
            using namespace dsv41::stage_i_m4;
            auto est = std::make_unique<KdlEstSync>();
            Dsv41KvblkV3Superpage anchor{};
            anchor.hdr.coords_box3d = Box3DCoords{16u, 12u, 2u, kBox3dFlagAnchor | kBox3dFlagImmutable0444};
            anchor.hdr.voronoi_syndrome64 = 0xE87D5120CA21D003ULL;
            anchor.hdr.kolmogorov_innov_f32 = 3.875f;
            seal_kvblk_v3_superpage(anchor);
            const auto r_anchor = est->sync_from_superpage(anchor, 5.0f);
            Dsv41KvblkV3Superpage tainted{};
            tainted.hdr.coords_box3d = Box3DCoords{32u, 7u, 1u, kBox3dFlagTainted | kBox3dFlagImmutable0444};
            tainted.hdr.voronoi_syndrome64 = 0x123456789ABCDEF0ULL;
            tainted.hdr.kolmogorov_innov_f32 = 0.5f;
            seal_kvblk_v3_superpage(tainted);
            const auto r_tainted = est->sync_from_superpage(tainted, 2.5f);
            Dsv41KvblkV3Superpage thermal{};
            thermal.hdr.coords_box3d = Box3DCoords{48u, 9u, 3u, 0u};
            thermal.hdr.voronoi_syndrome64 = 0xCAFEBABE12345678ULL;
            thermal.hdr.kolmogorov_innov_f32 = 1.25f;
            seal_kvblk_v3_superpage(thermal);
            const auto r_thermal = est->sync_from_superpage(thermal, 3.0f);
            const std::size_t n_cooled = est->cooling_step_all(1.0f, 2.0f);
            double in512[kMlaLatentDim], out512[kMlaLatentDim];
            for (std::size_t i = 0u; i < kMlaLatentDim; ++i) in512[i] = 1.0 + 0.01 * static_cast<double>(i);
            const double leak = est->taint_project(est->entry_at(tainted.hdr.coords_box3d), in512, out512);
            const auto audit = est->audit_invariants();
            std::printf("[P150_DSV41] KDL EST selftest: reserve=%zu bound=%zu anchor_beta=%.3f tainted_beta=%.3f "
                        "thermal_beta=%.3f cooled=%zu prefix_mutated=%zu taint_exec_dot_max=%.6f all_pass=%d\n",
                        audit.reserve_bytes, audit.bound_entries, r_anchor.beta_kdl, r_tainted.beta_kdl,
                        r_thermal.beta_kdl, n_cooled,
                        audit.immutable_prefix_bytes_mutated, audit.taint_exec_dot_max,
                        audit.all_pass ? 1 : 0);
            const bool ok = audit.all_pass && (leak == 0.0) &&
                            (r_anchor.prefix_bytes_mutated == 0u) &&
                            (r_tainted.prefix_bytes_mutated == 0u) &&
                            (r_anchor.beta_kdl == 0.0f) && (r_tainted.beta_kdl == 0.0f) &&
                            (r_thermal.beta_kdl < -5.9f) && (n_cooled == 1u);
            return ok ? 0 : 2;
        }

        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);

        // CA-21C Zero-SMT Process Affinity: pin worker + all TT-Metal CQ threads strictly to
        // physical EPYC 7542 cores {0, 1, 2, 25} (0 Zen 2 SMT siblings {32, 33, 34, 57}) before
        // opening the 1x3 Blackhole mesh so CFS never collides with AVX2 workers.
        {
            cpu_set_t p150_cs;
            CPU_ZERO(&p150_cs);
            CPU_SET(0, &p150_cs);
            CPU_SET(1, &p150_cs);
            CPU_SET(2, &p150_cs);
            CPU_SET(25, &p150_cs);
            (void)::sched_setaffinity(0, sizeof(p150_cs), &p150_cs);
        }

        dsv41::P150Dsv41Engine engine(
            experts_dir, kernels_dir, enable_trace, router_perm, hot_shards, x16_relay, use_ring_fabric,
            e8_rans4_mode, expert_base, num_experts);

        if (!bench_ring_json.empty()) {
            const bool ok = engine.bench_ring_delta(selfcheck_layer, dump_bf16_path, bench_ring_json);
            return ok ? 0 : 2;
        }

        if (selfcheck_only) {
            const bool ok = engine.selfcheck_layer(selfcheck_layer);
            return ok ? 0 : 2;
        }

        dsv41::Dsv41P150ShmMapping shm;
        if (!(reuse_shm ? shm.reuse_or_create_server(shm_name) : shm.create_server(shm_name))) {
            throw std::runtime_error("Failed to create /dev/shm channel: " + shm_name);
        }

        auto publish_mask = [&]() {
            const uint64_t m = engine.loaded_layers_mask();
            shm.ptr->loaded_layers_mask_lo = static_cast<uint32_t>(m & 0xFFFFFFFFULL);
            shm.ptr->loaded_layers_mask_hi = static_cast<uint32_t>(m >> 32);
        };

        const uint32_t initial_cnt = engine.load_available_layers(max_layers);
        if (initial_cnt > 0u && !engine.selfcheck_layer(0u)) {
            throw std::runtime_error("Startup P150 Wave 11 selfcheck_layer(0) failed min_cos >= 0.99995 gate!");
        }
        publish_mask();
        std::atomic_thread_fence(std::memory_order_release);
        shm.ptr->ready = 1u;

        std::printf("[P150_DSV41] Serving %s (pid=%d, 3x P150A 1x3 %s TP3 %s, experts=%u@base=%u, initial_layers=%u/%u, L1/card=%.2f MiB, reuse_shm=%d)\n",
                    shm_name.c_str(), int(::getpid()), use_ring_fabric ? "FABRIC_1D_RING" : "FABRIC_1D",
                    e8_rans4_mode ? "Native_E8-Int4+Rank24(hlut4=0,wht128=0)" : "HLUT4",
                    num_experts, expert_base,
                    initial_cnt, max_layers,
                    double(engine.persistent_l1_bytes_per_card()) / 1048576.0, int(reuse_shm));
        std::fflush(stdout);

        // Pin P150A /dev/shm doorbell poller to dedicated physical EPYC core 25 (CCD 6)
        {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(25, &cs);
            (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cs), &cs);
        }

        uint32_t last_seq = shm.ptr->resp_seq.load(std::memory_order_acquire);
        uint64_t idle_spins = 0ULL;
        auto last_scan = std::chrono::steady_clock::now();

        while (!g_stop) {
            const uint32_t seq = shm.ptr->req_seq.load(std::memory_order_acquire);
            if (seq == last_seq) {
                dsv41::dsv41_cpu_relax();
                if ((++idle_spins & 0x3FFFFFFULL) == 0ULL) {
                    const auto now = std::chrono::steady_clock::now();
                    if (engine.loaded_layers_mask() != ((max_layers >= 64u) ? ~0ULL : ((1ULL << max_layers) - 1ULL)) &&
                        std::chrono::duration_cast<std::chrono::seconds>(now - last_scan).count() >= 5) {
                        engine.load_available_layers(max_layers);
                        publish_mask();
                        last_scan = now;
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                continue;
            }
            idle_spins = 0ULL;
            last_seq = seq;

            const uint32_t op = shm.ptr->op;
            if (op == dsv41::DSV41_P150_OP_SHUTDOWN) {
                shm.ptr->status = 0;
                shm.ptr->resp_seq.store(seq, std::memory_order_release);
                break;
            } else if (op == dsv41::DSV41_P150_OP_PING) {
                publish_mask();
                shm.ptr->status = 0;
                shm.ptr->last_device_ns = 0;
                shm.ptr->resp_seq.store(seq, std::memory_order_release);
                continue;
            } else if (op == dsv41::DSV41_P150_OP_MOE_RING_SLOT) {
                const uint32_t rslot = shm.ptr->ring_slot & (dsv41::DSV41_P150_FAST_RING_SLOTS - 1u);
                auto& rs = shm.ptr->fast_slots[rslot];
                if (rs.layer >= dsv41::DSV41_P150_NUM_LAYERS || rs.rows > dsv41::DSV41_P150_FAST_MAX_ROWS) {
                    std::fprintf(stderr, "[P150_DSV41] invalid fast ring slot: layer=%u rows=%u\n", rs.layer, rs.rows);
                    rs.zero_output = 1u;
                    rs.device_ns   = 0ULL;
                    rs.status      = -3;
                    shm.ptr->last_device_ns = 0ULL;
                    shm.ptr->status = -3;
                    shm.ptr->resp_seq.store(seq, std::memory_order_release);
                    continue;
                }
                if (rs.active_pairs == 0u || rs.rows == 0u) {
                    if (rs.rows > 0u) {
                        std::memset(rs.y_out_bf16, 0, size_t(rs.rows) * dsv41::DSV41_P150_H * sizeof(uint16_t));
                    }
                    rs.zero_output = 1u;
                    rs.device_ns   = 0ULL;
                    rs.status      = 0;
                    shm.ptr->last_device_ns = 0ULL;
                    shm.ptr->status = 0;
                    shm.ptr->resp_seq.store(seq, std::memory_order_release);
                    continue;
                }
                try {
                    const auto tw0 = std::chrono::steady_clock::now();
                    (void)engine.forward_moe(
                        rs.layer, rs.rows, rs.input_is_wht_rotated != 0u,
                        rs.row_slots, rs.row_weights, rs.x_in_bf16, rs.y_out_bf16);
                    const uint64_t wall_ns = uint64_t(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - tw0).count());
                    if (engine.loaded_layers_mask() != ((max_layers >= 64u) ? ~0ULL : ((1ULL << max_layers) - 1ULL))) {
                        publish_mask();
                    }
                    rs.zero_output = 0u;
                    rs.device_ns   = wall_ns;
                    rs.status      = 0;
                    shm.ptr->last_device_ns = wall_ns;
                    shm.ptr->total_device_ns.fetch_add(wall_ns, std::memory_order_relaxed);
                    shm.ptr->status = 0;
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[P150_DSV41] forward_moe ring error: %s\n", ex.what());
                    rs.status = -1;
                    shm.ptr->status = -1;
                }
                shm.ptr->resp_seq.store(seq, std::memory_order_release);
            } else if (op == dsv41::DSV41_P150_OP_MOE_FORWARD) {
                try {
                    const uint64_t ns = engine.forward_moe(
                        shm.ptr->layer, shm.ptr->rows, shm.ptr->input_is_wht_rotated != 0u,
                        shm.ptr->row_slots, shm.ptr->row_weights, shm.ptr->x_in_bf16, shm.ptr->y_out_bf16);
                    publish_mask();
                    shm.ptr->last_device_ns = ns;
                    shm.ptr->total_device_ns.fetch_add(ns, std::memory_order_relaxed);
                    shm.ptr->status = 0;
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[P150_DSV41] forward_moe error: %s\n", ex.what());
                    shm.ptr->status = -1;
                }
                shm.ptr->resp_seq.store(seq, std::memory_order_release);
            } else {
                shm.ptr->status = -2;
                shm.ptr->resp_seq.store(seq, std::memory_order_release);
            }
        }

        std::printf("[P150_DSV41] Worker exiting cleanly.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[P150_DSV41] Fatal error: %s\n", e.what());
        return 1;
    }
}
