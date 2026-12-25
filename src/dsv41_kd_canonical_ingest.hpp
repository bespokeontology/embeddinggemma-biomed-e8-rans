// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_KD_CANONICAL_INGEST_HPP_INCLUDED
#define DSV41_KD_CANONICAL_INGEST_HPP_INCLUDED

// Pure-C++17 Kolmogorov (1974) + Dumitrescu-Popeea-Jora (1998) Canonical File Ingestor
// wrapper for DeepSeek-V4.1-Flash-1214 (:8042 dsv41_fe).
// Provides zero-copy POSIX mmap (`MADV_SEQUENTIAL`) file ingestion, L00 `.kvblk` 16 KiB
// cylinder digest skip, two-pass Kahan MGS2 (`kappa_2(Q_r) = 1 + O(u)`) WHT128
// Sufficient-Partition Skeleton folding, and JSON telemetry for `POST /v1/ingest/mmap`.

#include "dsv41_json.hpp"
#include "dsv41_kd_canonical_file_ingest.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits.h>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace dsv41 {
namespace kd_ingest {

inline constexpr double      kDefaultEpsMirsky   = 0.62;
inline constexpr double      kDefaultMaximalEnv  = 1.35;
inline constexpr double      kMinEpsMirsky       = 0.05;
inline constexpr double      kMaxEpsMirsky       = 0.95;
inline constexpr double      kMinMaximalEnv      = 0.10;
inline constexpr double      kMaxMaximalEnv      = 8.00;
inline constexpr std::size_t kMaxRequestBytes    = 512U * 1024U * 1024U;
inline constexpr std::size_t kArenaSlackBytes    = 64U * 1024U;

[[nodiscard]] inline double clamp_eps(double d) noexcept {
    if (!(d == d)) return kDefaultEpsMirsky;
    if (d < kMinEpsMirsky) return kMinEpsMirsky;
    if (d > kMaxEpsMirsky) return kMaxEpsMirsky;
    return d;
}

[[nodiscard]] inline double clamp_maximal(double d) noexcept {
    if (!(d == d)) return kDefaultMaximalEnv;
    if (d < kMinMaximalEnv) return kMinMaximalEnv;
    if (d > kMaxMaximalEnv) return kMaxMaximalEnv;
    return d;
}

struct KdIngestTelemetry {
    std::size_t input_bytes                  = 0U;
    std::size_t output_bytes                 = 0U;
    std::size_t slabs_probed                 = 0U;
    std::size_t kvblk_slab_hits              = 0U;
    std::size_t lines_dropped_l0             = 0U;
    std::size_t snap_newline                 = 0U;
    std::size_t snap_utf8                    = 0U;
    std::size_t windows_total                = 0U;
    std::size_t windows_verbatim_rank        = 0U;
    std::size_t windows_verbatim_maximal     = 0U;
    std::size_t windows_skeleton_folded      = 0U;
    std::size_t anchor_lines_preserved       = 0U;
    std::size_t numerical_rank_r             = 0U;
    double      eps_mirsky                   = kDefaultEpsMirsky;
    double      maximal_envelope             = kDefaultMaximalEnv;
    double      subspace_cond_kappa2         = 1.0;
    double      qr_orthogonality_backward_err = 0.0;
    double      glivenko_mean_abs_innovation = 0.0;
    double      maximal_partial_sum_sup      = 0.0;
    double      maximal_envelope_bound       = 0.0;
    double      max_folded_residual          = 0.0;
    double      elapsed_ms                   = 0.0;
    double      scan_mb_s                    = 0.0;
    double      prune_pct                    = 0.0;
    bool        utf8_valid                   = true;
    std::uint64_t requests                   = 0U;
    std::uint64_t cum_input_bytes            = 0U;
    std::uint64_t cum_output_bytes           = 0U;
    std::uint64_t cum_slab_hits              = 0U;
};

[[nodiscard]] inline JsonValue telemetry_to_json(const KdIngestTelemetry& t) {
    JsonValue o = JsonValue::make_object();
    o.set("engine",                         JsonValue::make_string("kd_canonical"));
    o.set("eps_mirsky",                     JsonValue::make_double(t.eps_mirsky));
    o.set("maximal_envelope",               JsonValue::make_double(t.maximal_envelope));
    o.set("input_bytes",                    JsonValue::make_int(int64_t(t.input_bytes)));
    o.set("output_bytes",                   JsonValue::make_int(int64_t(t.output_bytes)));
    o.set("prune_pct",                      JsonValue::make_double(t.prune_pct));
    o.set("slabs_probed",                   JsonValue::make_int(int64_t(t.slabs_probed)));
    o.set("kvblk_slab_hits",                JsonValue::make_int(int64_t(t.kvblk_slab_hits)));
    o.set("lines_dropped_l0",               JsonValue::make_int(int64_t(t.lines_dropped_l0)));
    o.set("snap_newline",                   JsonValue::make_int(int64_t(t.snap_newline)));
    o.set("snap_utf8",                      JsonValue::make_int(int64_t(t.snap_utf8)));
    o.set("elapsed_ms",                     JsonValue::make_double(t.elapsed_ms));
    o.set("scan_mb_s",                      JsonValue::make_double(t.scan_mb_s));
    o.set("utf8_valid",                     JsonValue::make_bool(t.utf8_valid));
    o.set("windows_total",                  JsonValue::make_int(int64_t(t.windows_total)));
    o.set("windows_verbatim_rank",          JsonValue::make_int(int64_t(t.windows_verbatim_rank)));
    o.set("windows_verbatim_maximal",       JsonValue::make_int(int64_t(t.windows_verbatim_maximal)));
    o.set("windows_skeleton_folded",        JsonValue::make_int(int64_t(t.windows_skeleton_folded)));
    o.set("anchor_lines_preserved",         JsonValue::make_int(int64_t(t.anchor_lines_preserved)));
    o.set("numerical_rank_r",               JsonValue::make_int(int64_t(t.numerical_rank_r)));
    o.set("subspace_cond_kappa2",           JsonValue::make_double(t.subspace_cond_kappa2));
    o.set("qr_orthogonality_backward_err",  JsonValue::make_double(t.qr_orthogonality_backward_err));
    o.set("glivenko_mean_abs_innovation",   JsonValue::make_double(t.glivenko_mean_abs_innovation));
    o.set("maximal_partial_sum_sup",        JsonValue::make_double(t.maximal_partial_sum_sup));
    o.set("maximal_envelope_bound",         JsonValue::make_double(t.maximal_envelope_bound));
    o.set("max_folded_residual",            JsonValue::make_double(t.max_folded_residual));
    o.set("requests",                       JsonValue::make_int(int64_t(t.requests)));
    o.set("cum_input_bytes",                JsonValue::make_int(int64_t(t.cum_input_bytes)));
    o.set("cum_output_bytes",               JsonValue::make_int(int64_t(t.cum_output_bytes)));
    o.set("cum_slab_hits",                  JsonValue::make_int(int64_t(t.cum_slab_hits)));
    return o;
}

class KdCanonicalService {
public:
    KdCanonicalService() = default;
    KdCanonicalService(const KdCanonicalService&) = delete;
    KdCanonicalService& operator=(const KdCanonicalService&) = delete;

    void reset() {
        std::lock_guard<std::mutex> lk(mtx_);
        kd_.reset_all();
        last_ = KdIngestTelemetry{};
    }

    void register_warm_slab_bytes(const char* p, std::size_t n) {
        if (!p || n == 0U) return;
        std::lock_guard<std::mutex> lk(mtx_);
        kd_.register_warm_kvblk_prefix(p, n);
    }

    bool process_buffer(
        const char* data,
        std::size_t len,
        double eps_mirsky,
        double maximal_envelope,
        bool reset_subspace,
        std::string& out,
        KdIngestTelemetry& tel)
    {
        std::lock_guard<std::mutex> lk(mtx_);
        tel = KdIngestTelemetry{};
        const double eps = clamp_eps(eps_mirsky);
        const double env = clamp_maximal(maximal_envelope);
        tel.eps_mirsky = eps;
        tel.maximal_envelope = env;
        if (!data || len == 0U) {
            out.clear();
            last_ = tel;
            return true;
        }
        if (len > kMaxRequestBytes) return false;
        if (!ensure_arena(len + (len / 8U) + kArenaSlackBytes)) return false;
        if (reset_subspace) kd_.reset_session_subspace();

        stage1_kd_canonical::KdCanonicalTelemetry raw{};
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = kd_.ingest_buffer(data, len, arena_.get(), arena_cap_, eps, env, raw);
        const auto t1 = std::chrono::steady_clock::now();
        if (!ok) return false;

        fill_telemetry(raw, len, std::chrono::duration<double, std::milli>(t1 - t0).count(), tel);
        out.assign(arena_.get(), tel.output_bytes);
        accumulate(tel);
        last_ = tel;
        return true;
    }

    bool process_file_mmap(
        const std::string& path,
        const std::string& allowed_root,
        double eps_mirsky,
        double maximal_envelope,
        bool reset_subspace,
        std::string& out,
        KdIngestTelemetry& tel,
        std::string& err_msg)
    {
        std::string abs;
        if (!resolve_allowed_path(path, allowed_root, abs, err_msg)) {
            return false;
        }
        struct stat st{};
        if (::stat(abs.c_str(), &st) != 0 || st.st_size <= 0) {
            err_msg = "stat_failed_or_empty_file";
            return false;
        }
        const std::size_t sz = static_cast<std::size_t>(st.st_size);
        if (sz > kMaxRequestBytes) {
            err_msg = "file_exceeds_512mib_limit";
            return false;
        }
        std::lock_guard<std::mutex> lk(mtx_);
        tel = KdIngestTelemetry{};
        const double eps = clamp_eps(eps_mirsky);
        const double env = clamp_maximal(maximal_envelope);
        tel.eps_mirsky = eps;
        tel.maximal_envelope = env;
        if (!ensure_arena(sz + (sz / 8U) + kArenaSlackBytes)) {
            err_msg = "arena_alloc_failed";
            return false;
        }
        if (reset_subspace) kd_.reset_session_subspace();

        stage1_kd_canonical::KdCanonicalTelemetry raw{};
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = kd_.ingest_file_mmap(abs.c_str(), arena_.get(), arena_cap_, eps, env, raw);
        const auto t1 = std::chrono::steady_clock::now();
        if (!ok) {
            err_msg = "kd_ingest_mmap_failed";
            return false;
        }
        fill_telemetry(raw, sz, std::chrono::duration<double, std::milli>(t1 - t0).count(), tel);
        out.assign(arena_.get(), tel.output_bytes);
        accumulate(tel);
        last_ = tel;
        return true;
    }

    [[nodiscard]] KdIngestTelemetry last() const {
        std::lock_guard<std::mutex> lk(mtx_);
        KdIngestTelemetry t = last_;
        t.requests = requests_;
        t.cum_input_bytes = cum_input_bytes_;
        t.cum_output_bytes = cum_output_bytes_;
        t.cum_slab_hits = cum_slab_hits_;
        return t;
    }

private:
    static void fill_telemetry(
        const stage1_kd_canonical::KdCanonicalTelemetry& raw,
        std::size_t in_bytes,
        double elapsed_ms,
        KdIngestTelemetry& tel) noexcept
    {
        tel.input_bytes                   = in_bytes;
        tel.output_bytes                  = raw.output_bytes;
        tel.slabs_probed                  = raw.slabs_probed;
        tel.kvblk_slab_hits               = raw.kvblk_slab_hits;
        tel.lines_dropped_l0              = raw.lines_dropped_l0;
        tel.snap_newline                  = raw.snap_newline;
        tel.snap_utf8                     = raw.snap_utf8;
        tel.windows_total                 = raw.windows_total;
        tel.windows_verbatim_rank         = raw.windows_verbatim_rank;
        tel.windows_verbatim_maximal      = raw.windows_verbatim_maximal;
        tel.windows_skeleton_folded       = raw.windows_skeleton_folded;
        tel.anchor_lines_preserved        = raw.anchor_lines_preserved;
        tel.numerical_rank_r              = raw.numerical_rank_r;
        tel.subspace_cond_kappa2          = raw.subspace_cond_kappa2;
        tel.qr_orthogonality_backward_err = raw.qr_orthogonality_backward_err;
        tel.glivenko_mean_abs_innovation  = raw.glivenko_mean_abs_innovation;
        tel.maximal_partial_sum_sup       = raw.maximal_partial_sum_sup;
        tel.maximal_envelope_bound        = raw.maximal_envelope_bound;
        tel.max_folded_residual           = raw.max_folded_residual;
        tel.utf8_valid                    = raw.utf8_valid;
        tel.elapsed_ms                    = elapsed_ms;
        tel.scan_mb_s                     = (elapsed_ms > 0.0)
            ? ((double(in_bytes) / (1024.0 * 1024.0)) / (elapsed_ms * 1.0e-3))
            : 0.0;
        tel.prune_pct                     = (in_bytes > 0U)
            ? 100.0 * (1.0 - double(raw.output_bytes) / double(in_bytes))
            : 0.0;
    }

    void accumulate(KdIngestTelemetry& t) noexcept {
        ++requests_;
        t.requests = requests_;
        cum_input_bytes_ += static_cast<std::uint64_t>(t.input_bytes);
        cum_output_bytes_ += static_cast<std::uint64_t>(t.output_bytes);
        cum_slab_hits_ += static_cast<std::uint64_t>(t.kvblk_slab_hits);
        t.cum_input_bytes = cum_input_bytes_;
        t.cum_output_bytes = cum_output_bytes_;
        t.cum_slab_hits = cum_slab_hits_;
    }

    bool ensure_arena(std::size_t need) {
        if (arena_ && arena_cap_ >= need) return true;
        std::size_t cap = (arena_cap_ == 0U) ? (need + kArenaSlackBytes) : arena_cap_;
        while (cap < need) cap += cap / 2U + kArenaSlackBytes;
        char* p = static_cast<char*>(std::realloc(arena_.release(), cap));
        if (!p) return false;
        arena_.reset(p);
        arena_cap_ = cap;
        return true;
    }

    static bool resolve_allowed_path(
        const std::string& in,
        const std::string& allowed_root,
        std::string& out_abs,
        std::string& err)
    {
        if (in.empty() || in.find('\0') != std::string::npos) {
            err = "empty_or_nul_path";
            return false;
        }
        if (in.find("..") != std::string::npos) {
            err = "parent_traversal_rejected";
            return false;
        }
        char root_buf[PATH_MAX];
        const char* r_in = allowed_root.empty() ? "." : allowed_root.c_str();
        if (::realpath(r_in, root_buf) == nullptr) {
            err = "root_realpath_failed";
            return false;
        }
        const std::string root(root_buf);
        const std::string candidate = (in.front() == '/') ? in : (root + "/" + in);
        char path_buf[PATH_MAX];
        if (::realpath(candidate.c_str(), path_buf) == nullptr) {
            err = "target_realpath_failed";
            return false;
        }
        const std::string abs(path_buf);
        if (abs != root && abs.compare(0, root.size() + 1U, root + "/") != 0) {
            err = "outside_workspace_root_rejected";
            return false;
        }
        struct stat st{};
        if (::stat(abs.c_str(), &st) != 0 || (st.st_mode & S_IFREG) == 0) {
            err = "not_a_regular_file";
            return false;
        }
        out_abs = abs;
        return true;
    }

    mutable std::mutex mtx_;
    stage1_kd_canonical::CanonicalKolmogorovDumitrescuIngestor kd_{};
    std::unique_ptr<char[]> arena_;
    std::size_t arena_cap_ = 0U;
    KdIngestTelemetry last_{};
    std::uint64_t requests_ = 0U;
    std::uint64_t cum_input_bytes_ = 0U;
    std::uint64_t cum_output_bytes_ = 0U;
    std::uint64_t cum_slab_hits_ = 0U;
};

[[nodiscard]] inline KdCanonicalService& instance() {
    static KdCanonicalService svc;
    return svc;
}

}  // namespace kd_ingest
}  // namespace dsv41

#endif  // DSV41_KD_CANONICAL_INGEST_HPP_INCLUDED
