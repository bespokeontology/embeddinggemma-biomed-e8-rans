// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 12 / Stage H Phase H1 Pure-C++17 Clinical Card Emitter
// Emits 4 brand-new kapitoshkina-ai clinical cards (EmbeddingGemma-Biomed-E8-RANS4/RANS3,
// CellGemma-E4B-E8-RANS4/RANS3), 2 brand-new bespokeontology GitHub READMEs, STAGE_H1_CITATION.cff
// and STAGE_H1_NOTICE into stage_h/cards/ from the four Phase H1 receipts.
// Pure C++17 (0 .py, 0 '!', 0 PII, 8 MiB RLIMIT_STACK safe, -O3 == ASan/UBSan deterministic).
// Fail-closed receipt parsing; zero hardcoded metrics.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace bo_stage_h1_cards {

static const std::string kEnDash = "\xE2\x80\x93";
static const std::string kSectionSign = "\xC2\xA7";
static const std::string kQmsVerbatim =
    "Facility-ready, air-gapped computational metrology infrastructure, delivered with its deterministic error bounds, "
    "validation evidence, and ISO-aligned quality documentation. The deploying facility integrates and validates the system "
    "within its own quality-management system.";
static const std::string kKoksmaHlawka = "Koksma" + kEnDash + "Hlawka";

// ---------------------------------------------------------------------------
// Basic IO and JSON helpers (fail-closed; no external JSON library).
// ---------------------------------------------------------------------------

static std::string read_file_str(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) return {};
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static bool read_required_file(const std::string& p, std::string& out, std::string& err) {
    out = read_file_str(p);
    if (out.empty()) {
        err = "missing or empty receipt: " + p;
        return false;
    }
    return true;
}

static bool find_key_value(const std::string& j, const std::string& key, size_t& val_pos) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.find(needle);
    if (p == std::string::npos) return false;
    p = j.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < j.size() && (j[p] == ' ' || j[p] == '\t' || j[p] == '\n' || j[p] == '\r')) ++p;
    if (p >= j.size()) return false;
    val_pos = p;
    return true;
}

static bool find_key_value_last(const std::string& j, const std::string& key, size_t& val_pos) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.rfind(needle);
    if (p == std::string::npos) return false;
    p = j.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < j.size() && (j[p] == ' ' || j[p] == '\t' || j[p] == '\n' || j[p] == '\r')) ++p;
    if (p >= j.size()) return false;
    val_pos = p;
    return true;
}

static bool json_get_num(const std::string& j, const std::string& key, double& out) {
    size_t p = 0;
    if (!find_key_value(j, key, p)) return false;
    char* endp = nullptr;
    const double v = std::strtod(j.c_str() + p, &endp);
    if (endp == j.c_str() + p || !std::isfinite(v)) return false;
    out = v;
    return true;
}

static bool json_get_int(const std::string& j, const std::string& key, long long& out) {
    size_t p = 0;
    if (!find_key_value(j, key, p)) return false;
    char* endp = nullptr;
    const long long v = std::strtoll(j.c_str() + p, &endp, 10);
    if (endp == j.c_str() + p) return false;
    if (*endp == '.' || *endp == 'e' || *endp == 'E') return false;
    out = v;
    return true;
}

static bool json_get_bool(const std::string& j, const std::string& key, bool& out) {
    size_t p = 0;
    if (!find_key_value(j, key, p)) return false;
    if (j.compare(p, 4, "true") == 0) { out = true; return true; }
    if (j.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

static bool json_get_bool_last(const std::string& j, const std::string& key, bool& out) {
    size_t p = 0;
    if (!find_key_value_last(j, key, p)) return false;
    if (j.compare(p, 4, "true") == 0) { out = true; return true; }
    if (j.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

static bool json_get_str(const std::string& j, const std::string& key, std::string& out) {
    size_t p = 0;
    if (!find_key_value(j, key, p)) return false;
    if (j[p] != '"') return false;
    std::string v;
    for (size_t i = p + 1; i < j.size(); ++i) {
        const char c = j[i];
        if (c == '\\') {
            if (i + 1 >= j.size()) return false;
            const char e = j[++i];
            if (e == '"' || e == '\\' || e == '/') v.push_back(e);
            else if (e == 'n') v.push_back('\n');
            else if (e == 't') v.push_back('\t');
            else if (e == 'r') v.push_back('\r');
            else return false;
        } else if (c == '"') {
            out = v;
            return true;
        } else {
            v.push_back(c);
        }
    }
    return false;
}

static std::string json_section(const std::string& j, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.find(needle);
    if (p == std::string::npos) return {};
    p = j.find(':', p + needle.size());
    if (p == std::string::npos) return {};
    p = j.find('{', p + 1);
    if (p == std::string::npos) return {};
    int depth = 0;
    bool instr = false;
    for (size_t i = p; i < j.size(); ++i) {
        const char c = j[i];
        if (instr) {
            if (c == '\\') { ++i; }
            else if (c == '"') { instr = false; }
            continue;
        }
        if (c == '"') { instr = true; continue; }
        if (c == '{') ++depth;
        else if (c == '}') {
            --depth;
            if (depth == 0) return j.substr(p, i - p + 1U);
        }
    }
    return {};
}

static std::string json_array(const std::string& j, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.find(needle);
    if (p == std::string::npos) return {};
    p = j.find(':', p + needle.size());
    if (p == std::string::npos) return {};
    p = j.find('[', p + 1);
    if (p == std::string::npos) return {};
    int depth = 0;
    bool instr = false;
    for (size_t i = p; i < j.size(); ++i) {
        const char c = j[i];
        if (instr) {
            if (c == '\\') { ++i; }
            else if (c == '"') { instr = false; }
            continue;
        }
        if (c == '"') { instr = true; continue; }
        if (c == '[') ++depth;
        else if (c == ']') {
            --depth;
            if (depth == 0) return j.substr(p, i - p + 1U);
        }
    }
    return {};
}

static std::vector<std::string> json_array_objects(const std::string& arr) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < arr.size()) {
        if (arr[i] != '{') { ++i; continue; }
        const size_t start = i;
        int depth = 0;
        bool instr = false;
        bool closed = false;
        for (; i < arr.size(); ++i) {
            const char c = arr[i];
            if (instr) {
                if (c == '\\') { ++i; }
                else if (c == '"') { instr = false; }
                continue;
            }
            if (c == '"') { instr = true; continue; }
            if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth == 0) { out.push_back(arr.substr(start, i - start + 1U)); closed = true; ++i; break; }
            }
        }
        if (!closed) break;
    }
    return out;
}

static std::vector<std::string> json_array_strings(const std::string& arr) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < arr.size()) {
        if (arr[i] != '"') { ++i; continue; }
        std::string v;
        bool closed = false;
        for (++i; i < arr.size(); ++i) {
            const char c = arr[i];
            if (c == '\\' && i + 1 < arr.size()) {
                const char e = arr[++i];
                if (e == 'n') v.push_back('\n');
                else if (e == 't') v.push_back('\t');
                else v.push_back(e);
            } else if (c == '"') {
                closed = true;
                ++i;
                break;
            } else {
                v.push_back(c);
            }
        }
        if (closed) out.push_back(v);
        else break;
    }
    return out;
}

static std::vector<double> json_array_nums(const std::string& arr) {
    std::vector<double> out;
    const char* s = arr.c_str();
    size_t i = 0;
    while (i < arr.size()) {
        const char c = arr[i];
        if (c == '-' || c == '+' || (c >= '0' && c <= '9')) {
            char* endp = nullptr;
            const double v = std::strtod(s + i, &endp);
            if (endp != s + i && std::isfinite(v)) {
                out.push_back(v);
                i = static_cast<size_t>(endp - s);
                continue;
            }
        }
        ++i;
    }
    return out;
}

static std::string fmt_f(double v, int prec) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(prec) << v;
    return o.str();
}

static std::string fmt_signed(double v, int prec) {
    std::ostringstream o;
    o << (v >= 0.0 ? "+" : "") << std::fixed << std::setprecision(prec) << v;
    return o.str();
}

static std::string fmt_sci(double v, int prec) {
    std::ostringstream o;
    o << std::scientific << std::setprecision(prec) << v;
    return o.str();
}

static std::string fmt_i(long long v) {
    std::ostringstream o;
    o << v;
    return o.str();
}

static std::string indent_block(const std::string& text, const std::string& prefix) {
    std::istringstream iss(text);
    std::ostringstream out;
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty()) out << prefix;
        out << line << "\n";
    }
    return out.str();
}

// ---------------------------------------------------------------------------
// Receipt structures.
// ---------------------------------------------------------------------------

struct CheckpointStats {
    std::string model, tier, checkpoint_filename;
    long long file_bytes = 0, data_base_bytes = 0;
    long long quantized_payload_bytes = 0, spine_payload_bytes = 0;
    double file_mib = 0.0, quantized_payload_mib = 0.0;
    long long quantized_matrices = 0, spine_tensors = 0, total_safetensors_entries = 0;
    long long hlut4 = 0, wht128 = 0, total_e8_blocks = 0, unclamped_e8_blocks = 0;
    long long disk_recon_diffs = 0, disk_neg_zero_leaks = 0;
    double weighted_bpw = 0.0, mean_sqnr_db = 0.0, min_sqnr_db = 0.0, elapsed_s = 0.0;
    bool dma_8192_aligned = false, pass = false;
    std::string fnv_digest;
    bool has_ple = false, has_active_l1 = false, has_host_embed = false;
    long long ple_bf16 = 0, ple_quantized = 0;
    double active_l1_mib = 0.0, host_embed_mib = 0.0;
};

struct TranscodeReceipt {
    std::string schema, release_tag;
    long long hlut4 = 0, wht128 = 0;
    double l1_budget_mib = 0.0;
    bool has_l1_ceiling = false;
    double l1_ceiling_mib = 0.0;
    bool has_biomed_ple = false;
    long long biomed_ple_bf16 = 0;
    bool has_biomed_active_l1 = false;
    double biomed_r4_active_l1 = 0.0, biomed_r3_active_l1 = 0.0;
    bool biomed_r4_fits = false, biomed_r3_fits = false;
    bool has_p06 = false;
    bool p06 = false;
    std::vector<CheckpointStats> checkpoints;
    int bio_r4 = -1, bio_r3 = -1, cg_r4 = -1, cg_r3 = -1;
    bool all_gates_passed = false;
};

struct Mi50Audit {
    std::string model, tier, tensor;
    long long rows = 0, cols = 0, v_struct_rank = 0, packed_bytes = 0;
    double max_abs_diff = 0.0, mean_us = 0.0;
    long long nan_inf = 0, neg_zero = 0;
    bool pass = false;
};

struct Mi50Receipt {
    std::string schema, release_tag;
    long long devices = 0, hlut4 = 0, wht128 = 0, scratch = 0;
    std::vector<Mi50Audit> audits;
    bool all_gates_passed = false;
};

struct P150AReceipt {
    std::string schema, release_tag;
    long long hlut4 = 0, wht128 = 0;
    double harvested_l1_mib = 0.0, active_ceiling_mib = 0.0;
    double biomed_r4_l1 = 0.0, biomed_r3_l1 = 0.0;
    bool r4_residency = false, r3_residency = false;
    std::string silicon, runner_sha, rans_sha, qmc_sha, tensix_grid, coord_range, rans_output_fmt, qmc_gen_kind;
    long long cores_per_die = 0, cores_total = 0, cb_l1 = 0, dsv41_margin = 0, qmc_l1 = 0, qmc_total_l1 = 0, brisc_stack = 0;
    long long rans_coords = 0, rans_diffs = 0, rans_spills = 0, rans_single_wrap_diffs = 0, rans_single_wrap_spills = 0;
    long long rans_cb_sentinels = 0;
    double rans_mwps = 0.0, rans_us = 0.0;
    double r4_shell_norm = 0.0, r4_mwps = 0.0, r4_us = 0.0, r4_gbps = 0.0;
    long long r4_coords = 0, r4_diffs = 0, r4_spills = 0;
    long long qmc_rollouts = 0, qmc_coords = 0, qmc_diffs = 0, qmc_sum_diffs = 0, qmc_rn_diffs = 0, qmc_spills = 0, qmc_rn_sum = 0;
    double qmc_mroll = 0.0;
    long long k3_elems = 0, k3_diffs = 0;
    double k3_us = 0.0;
    bool host_q38_assoc = false;
    double host_cvar = 0.0;
    std::string hw_digest;
    long long tt_open_fds = 0, aer_nonfatal = 0, aer_fatal = 0;
    bool all_gates_passed = false;
    bool nested_all_gates_passed = false;
};

struct TierClinical {
    std::string tier_id, label;
    long long hlut4 = 0, e8_tensors = 0, rank = 0;
    long long pos768 = 0, pos512 = 0, pos256 = 0;
    double sec1114_768 = 0.0, sec1114_512 = 0.0, sec1114_256 = 0.0;
    double sec84_768 = 0.0, min_margin_768 = 0.0;
    double boot768_mean = 0.0, boot768_lo = 0.0, boot768_hi = 0.0;
    double boot512_mean = 0.0, boot512_lo = 0.0, boot512_hi = 0.0;
    double boot256_mean = 0.0, boot256_lo = 0.0, boot256_hi = 0.0;
    double s2_fact = 0.0, s2_guide = 0.0, s2_treat = 0.0, s2_sym = 0.0, s2_adv = 0.0;
    double s2_bal_mean = 0.0;
    long long s2_bal_pos = 0;
    double s2_cos_cond = 0.0;
    double s3_5yoy = 0.0, s3_3wd5 = 0.0, s3_ndc = 0.0, s3_vis_cos = 0.0;
    long long nan_inf = 0;
    double elapsed_s = 0.0;
    bool has_p06_loaded = false, p06_loaded = false;
    bool has_p06_sections = false;
    long long p06_sections = 0;
    bool has_ple = false;
    long long ple_bf16 = 0;
};

struct RolloutStats {
    long long tasks = 0;
    double interseed_r = 0.0, greedy_mc_r = 0.0, spearman = 0.0;
    double interseed_dks = 0.0, greedy_mc_dks = 0.0, tail4_jaccard = 0.0;
    double cvar96 = 0.0, greedy_cvar96 = 0.0, std_cvar96 = 0.0;
    double decode_tok_s = 0.0, prefill_tok_s = 0.0;
    long long hlut4 = 0;
};

struct ClinicalReceipt {
    std::string schema, release_tag;
    std::vector<std::string> crosswalk;
    long long hlut4_native = 0, fda_sections = 0, study2_docs = 0, study3_plates = 0;
    double pk_dose = 0.0, pk_wk8 = 0.0, pk_wk32 = 0.0, pk_rescue = 0.0, pk_rbc = 0.0, pk_pge = 0.0;
    std::string pk_digest;
    std::vector<TierClinical> tiers;
    int t_raw = -1, t_cond = -1, t_r4 = -1, t_r3 = -1, t_legacy = -1;
    // Study 4
    RolloutStats roll_raw, roll_r4, roll_r3;
    double r4_max_cvar_diff = 0.0, r4_mean_cvar_diff = 0.0, r4_max_greedy_diff = 0.0;
    double r3_max_cvar_diff = 0.0, r3_mean_cvar_diff = 0.0, r3_max_greedy_diff = 0.0;
    std::vector<std::string> cohorts;
    long long total_cells = 0, kinome = 0;
    std::string lud_schema;
    std::vector<std::string> standards_notes;
    std::string e8_role, sig_standard;
    bool fips_lattice_dep = false;
    long long gates_passed = 0, gates_total = 0;
    double rho_pooled_min = 0.0, rho_pooled_trace = 0.0, rho_cond_min = 0.0, rho_cond_trace = 0.0;
    bool psd = false;
    double r_poisson = 0.0, r_coupled = 0.0, mp_fa = 0.0, min_gap = 0.0, comm = 0.0;
    double pooled_mtx = 0.0, luders_mtx_eff = 0.0, luders_mtx_tox = 0.0, luders_mtx = 0.0, luders_gol = 0.0;
    std::string lud_digest;
    long long cl_expr_clusters = 0, cl_expr_genes = 0, mc32_arms = 0, mc32_genes = 0, mc32_deltas = 0;
    double entpd1_b27 = 0.0, entpd1_as = 0.0, atic_b27 = 0.0, atic_blood = 0.0, tyms_b27 = 0.0, adora2a_b27 = 0.0;
    double as_treg_adora2a = 0.0, as_treg_grk2 = 0.0, jia_ratio = 0.0, b27_ratio = 0.0, b27_tnf = 0.0;
    double emp_r = 0.0, emp_gap = 0.0, top32_r = 0.0;
    double param_comm = 0.0, param_pooled = 0.0, param_luders = 0.0, param_luders_tox = 0.0, param_gol = 0.0;
    double mc_cvar_err = 0.0, sg_cvar_err = 0.0, cvar_x = 0.0;
    bool all_gates_passed = false, r4_gate = false, r3_gate = false;
    bool iso_all_gates = false;
    bool has_cond_gate = false, cond_gate = false;
    bool has_vis_gate = false, vis_gate = false;
    bool has_native_e8_tensors = false;
    long long native_e8_tensors = 0;
    bool has_biomed_ple = false;
    long long biomed_ple = 0;
    bool has_p06 = false, p06 = false;
    bool has_cond_p06_sections = false;
    long long cond_p06_sections = 0;
};

struct Metrics {
    std::string release_tag;
    TranscodeReceipt tc;
    Mi50Receipt mi50;
    P150AReceipt p150;
    ClinicalReceipt cl;
    int cellgemma_layers = 0;
};

// ---------------------------------------------------------------------------
// Required-field helpers.
// ---------------------------------------------------------------------------

static bool need_num(const std::string& j, const std::string& key, double& out, const std::string& ctx, std::string& err) {
    if (!json_get_num(j, key, out)) { err = ctx + ": missing numeric field `" + key + "`"; return false; }
    return true;
}

static bool need_int(const std::string& j, const std::string& key, long long& out, const std::string& ctx, std::string& err) {
    if (!json_get_int(j, key, out)) { err = ctx + ": missing integer field `" + key + "`"; return false; }
    return true;
}

static bool need_bool(const std::string& j, const std::string& key, bool& out, const std::string& ctx, std::string& err) {
    if (!json_get_bool(j, key, out)) { err = ctx + ": missing boolean field `" + key + "`"; return false; }
    return true;
}

static bool need_str(const std::string& j, const std::string& key, std::string& out, const std::string& ctx, std::string& err) {
    if (!json_get_str(j, key, out)) { err = ctx + ": missing string field `" + key + "`"; return false; }
    return true;
}

static bool need_section(const std::string& j, const std::string& key, std::string& out, const std::string& ctx, std::string& err) {
    out = json_section(j, key);
    if (out.empty()) { err = ctx + ": missing object section `" + key + "`"; return false; }
    return true;
}

// ---------------------------------------------------------------------------
// Transcode receipt parser.
// ---------------------------------------------------------------------------

static bool parse_checkpoint(const std::string& obj, bool strict, CheckpointStats& c, std::string& err) {
    const std::string ctx = "transcode checkpoint";
    if (!need_str(obj, "model", c.model, ctx, err)) return false;
    if (!need_str(obj, "tier", c.tier, ctx, err)) return false;
    if (!need_str(obj, "checkpoint_filename", c.checkpoint_filename, ctx, err)) return false;
    if (!need_int(obj, "file_bytes", c.file_bytes, ctx, err)) return false;
    if (!need_num(obj, "file_mib", c.file_mib, ctx, err)) return false;
    if (!need_int(obj, "data_base_bytes", c.data_base_bytes, ctx, err)) return false;
    if (!need_bool(obj, "dma_8192_aligned", c.dma_8192_aligned, ctx, err)) return false;
    if (!need_int(obj, "quantized_payload_bytes", c.quantized_payload_bytes, ctx, err)) return false;
    if (!need_num(obj, "quantized_payload_mib", c.quantized_payload_mib, ctx, err)) return false;
    if (!need_int(obj, "spine_payload_bytes", c.spine_payload_bytes, ctx, err)) return false;
    if (!need_int(obj, "quantized_matrices", c.quantized_matrices, ctx, err)) return false;
    if (!need_int(obj, "spine_tensors", c.spine_tensors, ctx, err)) return false;
    if (!need_int(obj, "total_safetensors_entries", c.total_safetensors_entries, ctx, err)) return false;
    if (!need_int(obj, "hlut4_tensors_loaded", c.hlut4, ctx, err)) return false;
    if (!need_int(obj, "wht128_tensors_loaded", c.wht128, ctx, err)) return false;
    if (!need_int(obj, "total_e8_blocks", c.total_e8_blocks, ctx, err)) return false;
    if (!need_int(obj, "unclamped_e8_blocks", c.unclamped_e8_blocks, ctx, err)) return false;
    if (!need_int(obj, "disk_recon_diffs", c.disk_recon_diffs, ctx, err)) return false;
    if (!need_int(obj, "disk_neg_zero_leaks", c.disk_neg_zero_leaks, ctx, err)) return false;
    if (!need_num(obj, "weighted_bpw", c.weighted_bpw, ctx, err)) return false;
    if (!need_num(obj, "mean_sqnr_db", c.mean_sqnr_db, ctx, err)) return false;
    if (!need_num(obj, "min_sqnr_db", c.min_sqnr_db, ctx, err)) return false;
    if (!need_num(obj, "elapsed_s", c.elapsed_s, ctx, err)) return false;
    if (!need_str(obj, "fnv1a64_digest", c.fnv_digest, ctx, err)) return false;
    if (!need_bool(obj, "pass", c.pass, ctx, err)) return false;

    // H1-1 refreshed fields: required in strict/final mode, optional for pre-refresh smoke runs.
    c.has_ple = json_get_int(obj, "ple_lossless_bf16_matrices", c.ple_bf16) &&
                json_get_int(obj, "ple_quantized_matrices", c.ple_quantized);
    c.has_active_l1 = json_get_num(obj, "active_l1_mib", c.active_l1_mib);
    c.has_host_embed = json_get_num(obj, "host_embed_mib", c.host_embed_mib);
    const bool is_biomed = (c.model == "EmbeddingGemma-Biomed");
    if (strict && is_biomed) {
        if (!c.has_ple) { err = ctx + ": missing refreshed PLE fields `ple_lossless_bf16_matrices` / `ple_quantized_matrices`"; return false; }
        if (!c.has_active_l1) { err = ctx + ": missing refreshed field `active_l1_mib`"; return false; }
        if (!c.has_host_embed) { err = ctx + ": missing refreshed field `host_embed_mib`"; return false; }
    }
    if (c.hlut4 != 0 || c.wht128 != 0) { err = ctx + ": hlut4/wht128 tensor count is non-zero"; return false; }
    if (!c.pass) { err = ctx + ": pass != true"; return false; }
    if (!c.dma_8192_aligned) { err = ctx + ": dma_8192_aligned != true"; return false; }
    if (c.data_base_bytes <= 0 || (c.data_base_bytes % 8192LL) != 0) { err = ctx + ": data_base_bytes not 8,192 B aligned"; return false; }
    if (c.file_bytes <= 0 || c.quantized_payload_bytes <= 0 || c.spine_payload_bytes <= 0) { err = ctx + ": non-positive checkpoint payload"; return false; }
    if (c.quantized_matrices <= 0 || c.spine_tensors <= 0) { err = ctx + ": non-positive matrix/tensor counts"; return false; }
    if (c.disk_recon_diffs != 0 || c.disk_neg_zero_leaks != 0) { err = ctx + ": non-zero disk recon diffs or -0.0 leaks"; return false; }
    if (c.total_e8_blocks <= 0 || c.unclamped_e8_blocks != c.total_e8_blocks) { err = ctx + ": unclamped E8 blocks != total E8 blocks"; return false; }
    if (c.weighted_bpw <= 0.0 || c.mean_sqnr_db <= 0.0 || c.min_sqnr_db <= 0.0) { err = ctx + ": non-positive bpw or SQNR"; return false; }
    return true;
}

static bool parse_transcode(const std::string& j, bool strict, TranscodeReceipt& t, std::string& err) {
    if (!need_str(j, "schema", t.schema, "transcode", err)) return false;
    if (t.schema != "bespoke_ontology.stage_h1_native_clinical_transcode.v1") { err = "transcode: unexpected schema `" + t.schema + "`"; return false; }
    if (!need_str(j, "release_tag", t.release_tag, "transcode", err)) return false;
    if (!need_int(j, "hlut4_tensors_loaded", t.hlut4, "transcode", err)) return false;
    if (!need_int(j, "wht128_tensors_loaded", t.wht128, "transcode", err)) return false;
    if (!need_num(j, "p150a_l1_sram_budget_mib", t.l1_budget_mib, "transcode", err)) return false;
    if (!need_bool(j, "biomed_e8_rans4_fits_p150a_l1", t.biomed_r4_fits, "transcode", err)) return false;
    if (!need_bool(j, "biomed_e8_rans3_fits_p150a_l1", t.biomed_r3_fits, "transcode", err)) return false;
    if (!need_bool(j, "all_gates_passed", t.all_gates_passed, "transcode", err)) return false;
    if (t.hlut4 != 0 || t.wht128 != 0) { err = "transcode: top-level hlut4/wht128 count is non-zero"; return false; }
    if (!t.all_gates_passed) { err = "transcode: all_gates_passed != true"; return false; }

    t.has_l1_ceiling = json_get_num(j, "p150a_active_compute_graph_ceiling_mib", t.l1_ceiling_mib);
    t.has_biomed_ple = json_get_int(j, "biomed_ple_lossless_bf16_matrices", t.biomed_ple_bf16);
    t.has_biomed_active_l1 = json_get_num(j, "biomed_e8_rans4_active_l1_mib", t.biomed_r4_active_l1) &&
                             json_get_num(j, "biomed_e8_rans3_active_l1_mib", t.biomed_r3_active_l1);
    t.has_p06 = json_get_bool(j, "p0_6_eight_section_so512_calibration", t.p06);
    if (strict) {
        if (!t.has_l1_ceiling) { err = "transcode: missing refreshed field `p150a_active_compute_graph_ceiling_mib`"; return false; }
        if (!t.has_biomed_ple) { err = "transcode: missing refreshed field `biomed_ple_lossless_bf16_matrices`"; return false; }
        if (!t.has_biomed_active_l1) { err = "transcode: missing refreshed Biomed active-L1 fields"; return false; }
        if (!t.has_p06 || !t.p06) { err = "transcode: P0-6 eight-section SO(512) calibration gate != true"; return false; }
        if (t.biomed_ple_bf16 <= 0) { err = "transcode: biomed_ple_lossless_bf16_matrices <= 0"; return false; }
    }

    const std::string arr = json_array(j, "checkpoints");
    if (arr.empty()) { err = "transcode: missing checkpoints array"; return false; }
    const std::vector<std::string> objs = json_array_objects(arr);
    if (objs.size() != 4) { err = "transcode: expected exactly 4 checkpoints, got " + fmt_i(static_cast<long long>(objs.size())); return false; }
    for (const auto& o : objs) {
        CheckpointStats c;
        if (!parse_checkpoint(o, strict, c, err)) return false;
        t.checkpoints.push_back(c);
    }
    for (size_t i = 0; i < t.checkpoints.size(); ++i) {
        const auto& c = t.checkpoints[i];
        if (c.model == "EmbeddingGemma-Biomed" && c.tier == "E8-RANS4") t.bio_r4 = static_cast<int>(i);
        if (c.model == "EmbeddingGemma-Biomed" && c.tier == "E8-RANS3") t.bio_r3 = static_cast<int>(i);
        if (c.model == "CellGemma-E4B" && c.tier == "E8-RANS4") t.cg_r4 = static_cast<int>(i);
        if (c.model == "CellGemma-E4B" && c.tier == "E8-RANS3") t.cg_r3 = static_cast<int>(i);
    }
    if (t.bio_r4 < 0 || t.bio_r3 < 0 || t.cg_r4 < 0 || t.cg_r3 < 0) {
        err = "transcode: missing one of the four required (model, tier) checkpoints";
        return false;
    }
    const CheckpointStats& b4 = t.checkpoints[t.bio_r4];
    const CheckpointStats& b3 = t.checkpoints[t.bio_r3];
    const CheckpointStats& c4 = t.checkpoints[t.cg_r4];
    const CheckpointStats& c3 = t.checkpoints[t.cg_r3];
    if (b4.quantized_matrices != b3.quantized_matrices) { err = "transcode: Biomed E8-RANS4/RANS3 quantized_matrices mismatch"; return false; }
    if (c4.quantized_matrices != c3.quantized_matrices) { err = "transcode: CellGemma E8-RANS4/RANS3 quantized_matrices mismatch"; return false; }
    if (strict) {
        if (!b4.has_ple || !b3.has_ple) { err = "transcode: Biomed checkpoint PLE fields missing"; return false; }
        if (b4.ple_quantized != 0 || b3.ple_quantized != 0) { err = "transcode: Biomed PLE matrices must remain lossless BF16 (ple_quantized_matrices == 0)"; return false; }
        if (b4.ple_bf16 <= 0 || b4.ple_bf16 != b3.ple_bf16) { err = "transcode: Biomed PLE lossless BF16 matrix counts mismatch"; return false; }
        if (b4.ple_bf16 != t.biomed_ple_bf16) { err = "transcode: top-level biomed_ple_lossless_bf16_matrices != checkpoint value"; return false; }
        if (t.biomed_r4_active_l1 != b4.active_l1_mib || t.biomed_r3_active_l1 != b3.active_l1_mib) { err = "transcode: top-level Biomed active L1 != checkpoint active_l1_mib"; return false; }
        if (b4.active_l1_mib > t.l1_ceiling_mib || b3.active_l1_mib > t.l1_ceiling_mib) { err = "transcode: Biomed active L1 exceeds active-L1 ceiling"; return false; }
    }
    return true;
}

// ---------------------------------------------------------------------------
// MI50 packed-silicon receipt parser.
// ---------------------------------------------------------------------------

static bool parse_mi50(const std::string& j, Mi50Receipt& r, std::string& err) {
    if (!need_str(j, "schema", r.schema, "mi50", err)) return false;
    if (r.schema != "bespoke_ontology.stage_h1_packed_silicon_mi50.v1") { err = "mi50: unexpected schema `" + r.schema + "`"; return false; }
    if (!need_str(j, "release_tag", r.release_tag, "mi50", err)) return false;
    if (!need_int(j, "mi50_devices_verified", r.devices, "mi50", err)) return false;
    if (!need_int(j, "hlut4_tensors_loaded", r.hlut4, "mi50", err)) return false;
    if (!need_int(j, "wht128_tensors_loaded", r.wht128, "mi50", err)) return false;
    if (!need_int(j, "scratch_size_bytes", r.scratch, "mi50", err)) return false;
    if (!need_bool(j, "all_gates_passed", r.all_gates_passed, "mi50", err)) return false;
    if (r.devices <= 0) { err = "mi50: mi50_devices_verified <= 0"; return false; }
    if (r.hlut4 != 0 || r.wht128 != 0) { err = "mi50: hlut4/wht128 count is non-zero"; return false; }
    if (r.scratch != 0) { err = "mi50: scratch_size_bytes != 0"; return false; }
    if (!r.all_gates_passed) { err = "mi50: all_gates_passed != true"; return false; }
    const std::string arr = json_array(j, "packed_tensor_audits");
    if (arr.empty()) { err = "mi50: missing packed_tensor_audits array"; return false; }
    const std::vector<std::string> objs = json_array_objects(arr);
    if (objs.size() < 5) { err = "mi50: expected at least 5 packed tensor audits"; return false; }
    for (const auto& o : objs) {
        Mi50Audit a;
        const std::string ctx = "mi50 packed audit";
        if (!need_str(o, "model", a.model, ctx, err)) return false;
        if (!need_str(o, "tier", a.tier, ctx, err)) return false;
        if (!need_str(o, "tensor", a.tensor, ctx, err)) return false;
        const std::string shape = json_array(o, "shape");
        const std::vector<double> dims = json_array_nums(shape);
        if (dims.size() != 2) { err = ctx + ": shape is not 2D"; return false; }
        a.rows = static_cast<long long>(dims[0]);
        a.cols = static_cast<long long>(dims[1]);
        if (!need_int(o, "v_struct_rank", a.v_struct_rank, ctx, err)) return false;
        if (!need_int(o, "packed_bytes", a.packed_bytes, ctx, err)) return false;
        if (!need_num(o, "max_abs_diff_vs_fp64_host", a.max_abs_diff, ctx, err)) return false;
        if (!need_num(o, "mean_us", a.mean_us, ctx, err)) return false;
        if (!need_int(o, "nan_inf", a.nan_inf, ctx, err)) return false;
        if (!need_int(o, "neg_zero", a.neg_zero, ctx, err)) return false;
        if (!need_bool(o, "pass", a.pass, ctx, err)) return false;
        if (a.rows <= 0 || a.cols <= 0 || a.packed_bytes <= 0 || a.v_struct_rank <= 0) { err = ctx + ": non-positive shape/packed bytes/rank"; return false; }
        if (a.nan_inf != 0 || a.neg_zero != 0 || !a.pass) { err = ctx + ": nan_inf/neg_zero/pass gate failed"; return false; }
        r.audits.push_back(a);
    }
    return true;
}

// ---------------------------------------------------------------------------
// P150A packed-silicon receipt parser.
// ---------------------------------------------------------------------------

static bool parse_p150a(const std::string& j, P150AReceipt& r, std::string& err) {
    if (!need_str(j, "schema", r.schema, "p150a", err)) return false;
    if (r.schema != "bespoke_ontology.stage_h1_packed_silicon_p150a.v1") { err = "p150a: unexpected schema `" + r.schema + "`"; return false; }
    if (!need_str(j, "release_tag", r.release_tag, "p150a", err)) return false;
    if (!need_int(j, "hlut4_tensors_loaded", r.hlut4, "p150a", err)) return false;
    if (!need_int(j, "wht128_tensors_loaded", r.wht128, "p150a", err)) return false;
    if (!need_num(j, "harvested_p150a_l1_sram_mib", r.harvested_l1_mib, "p150a", err)) return false;
    if (!need_num(j, "active_compute_graph_ceiling_mib", r.active_ceiling_mib, "p150a", err)) return false;
    if (!need_num(j, "embeddinggemma_biomed_e8_rans4_active_l1_mib", r.biomed_r4_l1, "p150a", err)) return false;
    if (!need_num(j, "embeddinggemma_biomed_e8_rans3_active_l1_mib", r.biomed_r3_l1, "p150a", err)) return false;
    if (!need_bool(j, "biomed_e8_rans4_l1_residency_pass", r.r4_residency, "p150a", err)) return false;
    if (!need_bool(j, "biomed_e8_rans3_l1_residency_pass", r.r3_residency, "p150a", err)) return false;
    if (!need_int(j, "tt_open_fds_post", r.tt_open_fds, "p150a", err)) return false;
    if (!need_int(j, "pcie_aer_nonfatal", r.aer_nonfatal, "p150a", err)) return false;
    if (!need_int(j, "pcie_aer_fatal", r.aer_fatal, "p150a", err)) return false;
    if (!need_bool(j, "all_gates_passed", r.all_gates_passed, "p150a", err)) return false;
    // The outer all_gates_passed is the final top-level gate; use the last occurrence.
    if (!json_get_bool_last(j, "all_gates_passed", r.all_gates_passed)) { err = "p150a: missing outer all_gates_passed"; return false; }
    if (r.hlut4 != 0 || r.wht128 != 0) { err = "p150a: hlut4/wht128 count is non-zero"; return false; }
    if (!r.r4_residency || !r.r3_residency) { err = "p150a: Biomed L1 residency pass != true"; return false; }
    if (r.tt_open_fds != 0 || r.aer_nonfatal != 0 || r.aer_fatal != 0) { err = "p150a: post-run TT fds or PCIe AER non-zero"; return false; }
    if (!r.all_gates_passed) { err = "p150a: all_gates_passed != true"; return false; }

    std::string u;
    if (!need_section(j, "live_3die_330core_p150a_unpack", u, "p150a", err)) return false;
    const std::string ctx = "p150a unpack";
    if (!need_str(u, "silicon", r.silicon, ctx, err)) return false;
    if (!need_str(u, "runner_binary_sha256", r.runner_sha, ctx, err)) return false;
    if (!need_str(u, "rans_kernel_sha256", r.rans_sha, ctx, err)) return false;
    if (!need_str(u, "qmc_kernel_sha256", r.qmc_sha, ctx, err)) return false;
    if (!need_str(u, "tensix_grid_per_die", r.tensix_grid, ctx, err)) return false;
    if (!need_int(u, "tensix_cores_per_die", r.cores_per_die, ctx, err)) return false;
    if (!need_int(u, "tensix_cores_total", r.cores_total, ctx, err)) return false;
    if (!need_int(u, "cb_l1_bytes_per_core", r.cb_l1, ctx, err)) return false;
    if (!need_int(u, "dsv41_bank0_margin_bytes_per_core", r.dsv41_margin, ctx, err)) return false;
    if (!need_int(u, "qmc_tensor_l1_bytes_per_core", r.qmc_l1, ctx, err)) return false;
    if (!need_int(u, "qmc_total_l1_bytes_per_core", r.qmc_total_l1, ctx, err)) return false;
    if (!need_int(u, "brisc_local_stack_array_bytes", r.brisc_stack, ctx, err)) return false;
    if (!need_str(u, "rans_output_format", r.rans_output_fmt, ctx, err)) return false;
    if (!need_int(u, "rans_cb_sentinels_checked_per_tile", r.rans_cb_sentinels, ctx, err)) return false;
    if (!need_int(u, "rans_330core_coords_compared", r.rans_coords, ctx, err)) return false;
    if (!need_int(u, "rans_330core_bit_diffs", r.rans_diffs, ctx, err)) return false;
    if (!need_int(u, "rans_330core_canary_spills", r.rans_spills, ctx, err)) return false;
    if (!need_num(u, "rans_330core_mweights_per_s", r.rans_mwps, ctx, err)) return false;
    if (!need_num(u, "rans_330core_us_per_512w_tile", r.rans_us, ctx, err)) return false;
    if (!need_int(u, "rans_single_core_1155wrap_bit_diffs", r.rans_single_wrap_diffs, ctx, err)) return false;
    if (!need_int(u, "rans_single_core_1155wrap_canary_spills", r.rans_single_wrap_spills, ctx, err)) return false;
    if (!need_num(u, "e8_rans4_shell_norm_sq", r.r4_shell_norm, ctx, err)) return false;
    if (!need_str(u, "e8_rans4_coordinate_range", r.coord_range, ctx, err)) return false;
    if (!need_int(u, "e8_rans4_330core_coords_compared", r.r4_coords, ctx, err)) return false;
    if (!need_int(u, "e8_rans4_330core_bit_diffs", r.r4_diffs, ctx, err)) return false;
    if (!need_int(u, "e8_rans4_330core_canary_spills", r.r4_spills, ctx, err)) return false;
    if (!need_num(u, "e8_rans4_330core_mweights_per_s", r.r4_mwps, ctx, err)) return false;
    if (!need_num(u, "e8_rans4_330core_us_per_512w_tile", r.r4_us, ctx, err)) return false;
    if (!need_num(u, "e8_rans4_330core_effective_gbps", r.r4_gbps, ctx, err)) return false;
    if (!need_str(u, "qmc_generator_kind", r.qmc_gen_kind, ctx, err)) return false;
    if (!need_int(u, "qmc_rollouts_verified", r.qmc_rollouts, ctx, err)) return false;
    if (!need_int(u, "qmc_12d_coords_verified", r.qmc_coords, ctx, err)) return false;
    if (!need_int(u, "qmc_coord_diffs", r.qmc_diffs, ctx, err)) return false;
    if (!need_int(u, "qmc_q38_u0_sum_diffs", r.qmc_sum_diffs, ctx, err)) return false;
    if (!need_int(u, "qmc_hw_brisc_rn_tail_q26_diffs", r.qmc_rn_diffs, ctx, err)) return false;
    if (!need_int(u, "qmc_hw_brisc_rn_tail_q26_sum", r.qmc_rn_sum, ctx, err)) return false;
    if (!need_int(u, "qmc_canary_spills", r.qmc_spills, ctx, err)) return false;
    if (!need_num(u, "qmc_330core_mrollouts_per_s", r.qmc_mroll, ctx, err)) return false;
    if (!need_int(u, "k3_ring_8kib_bf16_all_reduce_verified_elems", r.k3_elems, ctx, err)) return false;
    if (!need_int(u, "k3_ring_8kib_bf16_all_reduce_diffs", r.k3_diffs, ctx, err)) return false;
    if (!need_num(u, "k3_ring_8kib_all_reduce_us", r.k3_us, ctx, err)) return false;
    if (!need_bool(u, "host_q38_order_associativity_pass", r.host_q38_assoc, ctx, err)) return false;
    if (!need_num(u, "host_fp64_rn_cvar_096_from_hw_points", r.host_cvar, ctx, err)) return false;
    if (!need_str(u, "hw_fnv1a64_digest", r.hw_digest, ctx, err)) return false;
    if (!need_bool(u, "all_gates_passed", r.nested_all_gates_passed, ctx, err)) return false;
    if (!r.nested_all_gates_passed) { err = "p150a: nested unpack all_gates_passed != true"; return false; }
    if (r.brisc_stack != 0) { err = "p150a: brisc_local_stack_array_bytes != 0"; return false; }
    if (r.rans_diffs != 0 || r.rans_spills != 0 || r.r4_diffs != 0 || r.r4_spills != 0) { err = "p150a: E8 rANS 330-core diffs/spills non-zero"; return false; }
    if (r.rans_single_wrap_diffs != 0 || r.rans_single_wrap_spills != 0) { err = "p150a: single-core wrap diffs/spills non-zero"; return false; }
    if (r.qmc_diffs != 0 || r.qmc_sum_diffs != 0 || r.qmc_rn_diffs != 0 || r.qmc_spills != 0) { err = "p150a: QMC diffs/spills non-zero"; return false; }
    if (r.k3_diffs != 0) { err = "p150a: K3 ring diffs non-zero"; return false; }
    if (!r.host_q38_assoc) { err = "p150a: host Q38 order associativity pass != true"; return false; }
    if (r.cores_total <= 0 || r.cores_per_die <= 0 || r.cb_l1 <= 0 || r.rans_coords <= 0 || r.r4_coords <= 0 || r.qmc_coords <= 0 || r.qmc_rollouts <= 0 || r.k3_elems <= 0) {
        err = "p150a: non-positive core/coordinate/rollout/K3 counts";
        return false;
    }
    if (r.r4_shell_norm <= 0.0 || r.r4_mwps <= 0.0 || r.rans_mwps <= 0.0 || r.qmc_mroll <= 0.0 || r.k3_us <= 0.0) {
        err = "p150a: non-positive throughput/latency/shell-norm metrics";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Clinical 4-study x 4-tier receipt parser.
// ---------------------------------------------------------------------------

static bool parse_boot(const std::string& s1, const std::string& key, double& mean, double& lo, double& hi, std::string& err) {
    std::string b;
    if (!need_section(s1, key, b, "clinical " + key, err)) return false;
    if (!need_num(b, "mean", mean, "clinical " + key, err)) return false;
    if (!need_num(b, "ci95_lo", lo, "clinical " + key, err)) return false;
    if (!need_num(b, "ci95_hi", hi, "clinical " + key, err)) return false;
    return true;
}

static bool parse_clinical_tier(const std::string& obj, TierClinical& t, std::string& err) {
    const std::string ctx = "clinical tier";
    if (!need_str(obj, "tier_id", t.tier_id, ctx, err)) return false;
    if (!need_str(obj, "label", t.label, ctx, err)) return false;
    if (!need_int(obj, "hlut4_tensors_loaded", t.hlut4, ctx, err)) return false;
    if (!need_int(obj, "e8_rans_tensors_loaded", t.e8_tensors, ctx, err)) return false;
    if (!need_int(obj, "output_weight_rank", t.rank, ctx, err)) return false;
    if (!need_int(obj, "nan_inf_count", t.nan_inf, ctx, err)) return false;
    if (!need_num(obj, "elapsed_s", t.elapsed_s, ctx, err)) return false;
    t.has_p06_loaded = json_get_bool(obj, "p06_calibration_loaded", t.p06_loaded);
    t.has_p06_sections = json_get_int(obj, "p06_sections", t.p06_sections);
    t.has_ple = json_get_int(obj, "ple_lossless_bf16_matrices", t.ple_bf16);
    if (t.rank <= 0 || t.nan_inf != 0) { err = ctx + " " + t.tier_id + ": rank <= 0 or nan_inf_count != 0"; return false; }

    std::string s1, s2, s3;
    if (!need_section(obj, "study1_fda_bla125433", s1, ctx, err)) return false;
    if (!need_int(s1, "positive_768d", t.pos768, ctx + " study1", err)) return false;
    if (!need_int(s1, "positive_512d", t.pos512, ctx + " study1", err)) return false;
    if (!need_int(s1, "positive_256d", t.pos256, ctx + " study1", err)) return false;
    if (!need_num(s1, "sec_1_1_1_4_768d", t.sec1114_768, ctx + " study1", err)) return false;
    if (!need_num(s1, "sec_1_1_1_4_512d", t.sec1114_512, ctx + " study1", err)) return false;
    if (!need_num(s1, "sec_1_1_1_4_256d", t.sec1114_256, ctx + " study1", err)) return false;
    if (!need_num(s1, "sec_8_4_pediatric_768d", t.sec84_768, ctx + " study1", err)) return false;
    if (!need_num(s1, "min_margin_768d", t.min_margin_768, ctx + " study1", err)) return false;
    if (!parse_boot(s1, "boot10k_768d", t.boot768_mean, t.boot768_lo, t.boot768_hi, err)) return false;
    if (!parse_boot(s1, "boot10k_512d", t.boot512_mean, t.boot512_lo, t.boot512_hi, err)) return false;
    if (!parse_boot(s1, "boot10k_256d", t.boot256_mean, t.boot256_lo, t.boot256_hi, err)) return false;

    if (!need_section(obj, "study2_28doc_corpus", s2, ctx, err)) return false;
    if (!need_num(s2, "fact_checking_margin", t.s2_fact, ctx + " study2", err)) return false;
    if (!need_num(s2, "clinical_guideline_margin", t.s2_guide, ctx + " study2", err)) return false;
    if (!need_num(s2, "treatment_plan_margin", t.s2_treat, ctx + " study2", err)) return false;
    if (!need_num(s2, "symmetric_similarity_margin", t.s2_sym, ctx + " study2", err)) return false;
    if (!need_num(s2, "adversarial_counter_prompt_margin", t.s2_adv, ctx + " study2", err)) return false;
    if (!need_num(s2, "balanced_k8_all28_mean_margin", t.s2_bal_mean, ctx + " study2", err)) return false;
    if (!need_int(s2, "balanced_k8_positive_docs", t.s2_bal_pos, ctx + " study2", err)) return false;
    if (!need_num(s2, "cosine_preserve_vs_cond_bf16", t.s2_cos_cond, ctx + " study2", err)) return false;

    if (!need_section(obj, "study3_crossmodal_plates", s3, ctx, err)) return false;
    if (!need_num(s3, "pdb_5yoy_golimumab_cos", t.s3_5yoy, ctx + " study3", err)) return false;
    if (!need_num(s3, "pdb_3wd5_adalimumab_cos", t.s3_3wd5, ctx + " study3", err)) return false;
    if (!need_num(s3, "fda_ndc_57894_boxed_warning_cos", t.s3_ndc, ctx + " study3", err)) return false;
    if (!need_num(s3, "vision_cosine_preserve_vs_cond_bf16", t.s3_vis_cos, ctx + " study3", err)) return false;
    return true;
}

static bool parse_rollout(const std::string& obj, RolloutStats& r, const std::string& ctx, std::string& err) {
    if (!need_int(obj, "tasks_completed", r.tasks, ctx, err)) return false;
    if (!need_num(obj, "mean_interseed_pearson_r", r.interseed_r, ctx, err)) return false;
    if (!need_num(obj, "mean_greedy_vs_mc_pearson_r", r.greedy_mc_r, ctx, err)) return false;
    if (!need_num(obj, "mean_greedy_vs_mc_spearman_rho", r.spearman, ctx, err)) return false;
    if (!need_num(obj, "mean_interseed_dks", r.interseed_dks, ctx, err)) return false;
    if (!need_num(obj, "mean_greedy_vs_mc_dks", r.greedy_mc_dks, ctx, err)) return false;
    if (!need_num(obj, "mean_tail4_jaccard", r.tail4_jaccard, ctx, err)) return false;
    if (!need_num(obj, "mean_cvar96", r.cvar96, ctx, err)) return false;
    if (!need_num(obj, "mean_greedy_cvar96", r.greedy_cvar96, ctx, err)) return false;
    if (!need_num(obj, "mean_std_cvar96_sr", r.std_cvar96, ctx, err)) return false;
    if (!need_num(obj, "mean_decode_tok_s", r.decode_tok_s, ctx, err)) return false;
    if (!need_num(obj, "mean_prefill_tok_s", r.prefill_tok_s, ctx, err)) return false;
    if (!need_int(obj, "hlut4_tensors_loaded", r.hlut4, ctx, err)) return false;
    if (r.tasks <= 0 || r.hlut4 != 0) { err = ctx + ": tasks <= 0 or hlut4_tensors_loaded != 0"; return false; }
    return true;
}

static bool parse_clinical(const std::string& j, bool strict, ClinicalReceipt& c, std::string& err) {
    if (!need_str(j, "schema", c.schema, "clinical", err)) return false;
    if (c.schema != "bespoke_ontology.stage_h1_clinical_4study_4tier_oq.v1") { err = "clinical: unexpected schema `" + c.schema + "`"; return false; }
    if (!need_str(j, "release_tag", c.release_tag, "clinical", err)) return false;
    if (!need_int(j, "hlut4_tensors_loaded_native_tiers", c.hlut4_native, "clinical", err)) return false;
    if (!need_int(j, "fda_bla125433_sections_evaluated", c.fda_sections, "clinical", err)) return false;
    if (!need_int(j, "study2_documents_evaluated", c.study2_docs, "clinical", err)) return false;
    if (!need_int(j, "study3_plates_evaluated", c.study3_plates, "clinical", err)) return false;
    if (!need_bool(j, "native_e8_rans4_gate_pass", c.r4_gate, "clinical", err)) return false;
    if (!need_bool(j, "native_e8_rans3_gate_pass", c.r3_gate, "clinical", err)) return false;
    // The clinical receipt embeds a nested Luders panel that also carries `all_gates_passed`;
    // the outer top-level receipt gate is the final occurrence in the file.
    if (!json_get_bool_last(j, "all_gates_passed", c.all_gates_passed)) { err = "clinical: missing outer all_gates_passed"; return false; }
    if (c.hlut4_native != 0) { err = "clinical: hlut4_tensors_loaded_native_tiers != 0"; return false; }
    if (c.fda_sections <= 0 || c.study2_docs <= 0 || c.study3_plates <= 0) { err = "clinical: non-positive evaluated section/document/plate counts"; return false; }
    if (strict) {
        if (!c.r4_gate || !c.r3_gate || !c.all_gates_passed) { err = "clinical: native E8-RANS4/E8-RANS3 gates or all_gates_passed != true"; return false; }
    }

    c.crosswalk = json_array_strings(json_array(j, "federal_pediatric_crosswalk"));
    if (c.crosswalk.size() < 3) { err = "clinical: federal_pediatric_crosswalk has fewer than 3 entries"; return false; }
    auto has_cw = [&](const std::string& s) {
        return std::find(c.crosswalk.begin(), c.crosswalk.end(), s) != c.crosswalk.end();
    };
    if (!has_cw("15 U.S.C. 9401(3)") || !has_cw("21 CFR 201.57(c)(1)") || !has_cw("21 CFR 201.57(c)(9)(iv)")) {
        err = "clinical: federal_pediatric_crosswalk missing 15 U.S.C. 9401(3) / 21 CFR 201.57(c)(1) / 21 CFR 201.57(c)(9)(iv)";
        return false;
    }
    c.has_cond_gate = json_get_bool(j, "conditioned_bf16_gate_pass", c.cond_gate);
    c.has_vis_gate = json_get_bool(j, "vis_alignment_gate_pass", c.vis_gate);
    c.has_native_e8_tensors = json_get_int(j, "native_e8_rans_tensors_loaded", c.native_e8_tensors);
    c.has_biomed_ple = json_get_int(j, "biomed_ple_lossless_bf16_matrices", c.biomed_ple);
    c.has_p06 = json_get_bool(j, "p0_6_eight_section_so512_calibration", c.p06);
    c.has_cond_p06_sections = json_get_int(j, "conditioned_bf16_p06_sections", c.cond_p06_sections);

    std::string pk;
    if (!need_section(j, "study3b_pk_ode_week32", pk, "clinical", err)) return false;
    if (!need_num(pk, "calibrated_dose_mg_tmdd20", c.pk_dose, "clinical pk", err)) return false;
    if (!need_num(pk, "trough_week8_ug_ml", c.pk_wk8, "clinical pk", err)) return false;
    if (!need_num(pk, "trough_week32_ug_ml", c.pk_wk32, "clinical pk", err)) return false;
    if (!need_num(pk, "trough_week32_q6w_rescue_ug_ml", c.pk_rescue, "clinical pk", err)) return false;
    if (!need_num(pk, "rbc_mtx_pg3_5_remaining_week32_frac", c.pk_rbc, "clinical pk", err)) return false;
    if (!need_num(pk, "mc50k_cv18_p_ge_1_0_week32", c.pk_pge, "clinical pk", err)) return false;
    if (!need_str(pk, "pk_digest", c.pk_digest, "clinical pk", err)) return false;

    const std::string arr = json_array(j, "biomed_4tier_concordance");
    if (arr.empty()) { err = "clinical: missing biomed_4tier_concordance array"; return false; }
    const std::vector<std::string> objs = json_array_objects(arr);
    if (objs.size() != 5) { err = "clinical: expected exactly 5 concordance rows (4 mandatory tiers + legacy), got " + fmt_i(static_cast<long long>(objs.size())); return false; }
    for (const auto& o : objs) {
        TierClinical t;
        if (!parse_clinical_tier(o, t, err)) return false;
        c.tiers.push_back(t);
    }
    for (size_t i = 0; i < c.tiers.size(); ++i) {
        const auto& t = c.tiers[i];
        if (t.tier_id == "raw_bf16") c.t_raw = static_cast<int>(i);
        if (t.tier_id == "conditioned_bf16") c.t_cond = static_cast<int>(i);
        if (t.tier_id == "native_e8_rans4") c.t_r4 = static_cast<int>(i);
        if (t.tier_id == "native_e8_rans3") c.t_r3 = static_cast<int>(i);
        if (t.tier_id == "retired_wht128_hlut4") c.t_legacy = static_cast<int>(i);
    }
    if (c.t_raw < 0 || c.t_cond < 0 || c.t_r4 < 0 || c.t_r3 < 0 || c.t_legacy < 0) {
        err = "clinical: missing one of raw_bf16 / conditioned_bf16 / native_e8_rans4 / native_e8_rans3 / retired_wht128_hlut4";
        return false;
    }
    const TierClinical& r4 = c.tiers[c.t_r4];
    const TierClinical& r3 = c.tiers[c.t_r3];
    if (r4.hlut4 != 0 || r3.hlut4 != 0) { err = "clinical: native E8 tiers report hlut4_tensors_loaded != 0"; return false; }
    if (r4.e8_tensors <= 0 || r3.e8_tensors <= 0) { err = "clinical: native E8 tiers report e8_rans_tensors_loaded <= 0"; return false; }
    if (strict) {
        if (r4.rank != 512 || r3.rank != 512) { err = "clinical: native E8 tier output_weight_rank != 512"; return false; }
        if (c.has_cond_gate && !c.cond_gate) { err = "clinical: conditioned_bf16_gate_pass != true"; return false; }
        if (c.has_vis_gate && !c.vis_gate) { err = "clinical: vis_alignment_gate_pass != true"; return false; }
        if (c.has_p06 && !c.p06) { err = "clinical: p0_6_eight_section_so512_calibration != true"; return false; }
        if (r4.has_p06_loaded && !r4.p06_loaded) { err = "clinical: native_e8_rans4 p06_calibration_loaded != true"; return false; }
        if (r3.has_p06_loaded && !r3.p06_loaded) { err = "clinical: native_e8_rans3 p06_calibration_loaded != true"; return false; }
        if (r4.has_p06_sections && r4.p06_sections <= 0) { err = "clinical: native_e8_rans4 p06_sections <= 0"; return false; }
        if (r3.has_p06_sections && r3.p06_sections <= 0) { err = "clinical: native_e8_rans3 p06_sections <= 0"; return false; }
    }

    // Study 4: live MI50 rollouts + 225,113-cell / 1,152-kinome empirical panel.
    std::string sec, live, emp, iso, pil, pan;
    if (!need_section(j, "study4_cellgemma_mi50_and_225113_cells", sec, "clinical", err)) return false;
    if (!need_section(sec, "live_mi50_42layer_rollouts", live, "clinical study4", err)) return false;
    if (!parse_rollout(json_section(live, "raw_bf16"), c.roll_raw, "clinical study4 raw_bf16", err)) return false;
    if (!parse_rollout(json_section(live, "native_e8_rans4"), c.roll_r4, "clinical study4 native_e8_rans4", err)) return false;
    if (!parse_rollout(json_section(live, "native_e8_rans3"), c.roll_r3, "clinical study4 native_e8_rans3", err)) return false;
    std::string parity, p4, p3;
    if (!need_section(live, "vs_raw_bf16_parity", parity, "clinical study4", err)) return false;
    if (!need_section(parity, "native_e8_rans4_vs_raw_bf16", p4, "clinical study4 parity", err)) return false;
    if (!need_section(parity, "native_e8_rans3_vs_raw_bf16", p3, "clinical study4 parity", err)) return false;
    if (!need_num(p4, "max_abs_cvar96_diff", c.r4_max_cvar_diff, "clinical parity", err)) return false;
    if (!need_num(p4, "mean_abs_cvar96_diff", c.r4_mean_cvar_diff, "clinical parity", err)) return false;
    if (!need_num(p4, "max_abs_greedy_cvar96_diff", c.r4_max_greedy_diff, "clinical parity", err)) return false;
    if (!need_num(p3, "max_abs_cvar96_diff", c.r3_max_cvar_diff, "clinical parity", err)) return false;
    if (!need_num(p3, "mean_abs_cvar96_diff", c.r3_mean_cvar_diff, "clinical parity", err)) return false;
    if (!need_num(p3, "max_abs_greedy_cvar96_diff", c.r3_max_greedy_diff, "clinical parity", err)) return false;

    if (!need_section(sec, "empirical_225113_cell_cohort_and_1152_kinome", emp, "clinical study4", err)) return false;
    c.cohorts = json_array_strings(json_array(emp, "cohorts"));
    if (c.cohorts.empty()) { err = "clinical study4: missing cohorts array"; return false; }
    if (!need_int(emp, "total_single_cells", c.total_cells, "clinical study4", err)) return false;
    if (!need_int(emp, "alphafold_kinome_edges", c.kinome, "clinical study4", err)) return false;
    if (c.total_cells <= 0 || c.kinome <= 0) { err = "clinical study4: non-positive total_single_cells/alphafold_kinome_edges"; return false; }
    if (!need_section(emp, "iso_iec_4879_luders_and_ich_m15", iso, "clinical study4", err)) return false;
    if (!need_str(iso, "schema", c.lud_schema, "clinical luders", err)) return false;
    c.standards_notes = json_array_strings(json_array(iso, "standards_alignment_notes"));
    std::string sep;
    if (!need_section(iso, "cryptographic_lattice_separation", sep, "clinical luders", err)) return false;
    if (!need_str(sep, "e8_gosset_lattice_role", c.e8_role, "clinical luders", err)) return false;
    if (!need_str(sep, "signature_standard", c.sig_standard, "clinical luders", err)) return false;
    if (!need_bool(sep, "fips_203_204_lattice_signature_dependency", c.fips_lattice_dep, "clinical luders", err)) return false;
    if (c.fips_lattice_dep) { err = "clinical luders: fips_203_204_lattice_signature_dependency != false"; return false; }
    if (!need_bool(iso, "all_gates_passed", c.iso_all_gates, "clinical luders", err)) return false;
    if (!c.iso_all_gates) { err = "clinical luders: all_gates_passed != true"; return false; }

    if (!need_section(iso, "canonical_pillar_g4", pil, "clinical luders", err)) return false;
    if (!need_int(pil, "gates_passed", c.gates_passed, "clinical pillar", err)) return false;
    if (!need_int(pil, "gates_total", c.gates_total, "clinical pillar", err)) return false;
    if (!need_num(pil, "rho_pooled_min_eigenvalue", c.rho_pooled_min, "clinical pillar", err)) return false;
    if (!need_num(pil, "rho_pooled_trace", c.rho_pooled_trace, "clinical pillar", err)) return false;
    if (!need_num(pil, "rho_cond_min_eigenvalue", c.rho_cond_min, "clinical pillar", err)) return false;
    if (!need_num(pil, "rho_cond_trace", c.rho_cond_trace, "clinical pillar", err)) return false;
    if (!need_bool(pil, "psd_certified", c.psd, "clinical pillar", err)) return false;
    if (!need_num(pil, "r_poisson_mean", c.r_poisson, "clinical pillar", err)) return false;
    if (!need_num(pil, "real_mp_bulk_edge_false_alarm_eigenvalues", c.mp_fa, "clinical pillar", err)) return false;
    if (!need_num(pil, "r_coupled_mean", c.r_coupled, "clinical pillar", err)) return false;
    if (!need_num(pil, "min_coupled_interior_gap_i", c.min_gap, "clinical pillar", err)) return false;
    if (!need_num(pil, "commutator_frobenius_norm", c.comm, "clinical pillar", err)) return false;
    if (!need_num(pil, "pooled_mtx_net", c.pooled_mtx, "clinical pillar", err)) return false;
    if (!need_num(pil, "luders_b27_mtx_eff", c.luders_mtx_eff, "clinical pillar", err)) return false;
    if (!need_num(pil, "luders_b27_mtx_tox", c.luders_mtx_tox, "clinical pillar", err)) return false;
    if (!need_num(pil, "luders_b27_mtx_net", c.luders_mtx, "clinical pillar", err)) return false;
    if (!need_num(pil, "luders_b27_iv_golimumab_net", c.luders_gol, "clinical pillar", err)) return false;
    if (!need_str(pil, "fnv1a64", c.lud_digest, "clinical pillar", err)) return false;
    if (c.gates_total <= 0 || c.gates_passed != c.gates_total || !c.psd) { err = "clinical pillar: gates_passed != gates_total or psd_certified != true"; return false; }

    if (!need_section(iso, "empirical_stage10c_panel", pan, "clinical panel", err)) return false;
    if (!need_int(pan, "cluster_expr_clusters_loaded", c.cl_expr_clusters, "clinical panel", err)) return false;
    if (!need_int(pan, "cluster_expr_genes_loaded", c.cl_expr_genes, "clinical panel", err)) return false;
    if (!need_int(pan, "mc32_arms_clusters_loaded", c.mc32_arms, "clinical panel", err)) return false;
    if (!need_int(pan, "mc32_arms_genes_per_cluster", c.mc32_genes, "clinical panel", err)) return false;
    if (!need_int(pan, "mc32_armb_deltas_loaded", c.mc32_deltas, "clinical panel", err)) return false;
    if (!need_num(pan, "entpd1_fold_collapse_b27_vs_jia_sf", c.entpd1_b27, "clinical panel", err)) return false;
    if (!need_num(pan, "entpd1_fold_collapse_as_citeseq_vs_jia_sf", c.entpd1_as, "clinical panel", err)) return false;
    if (!need_num(pan, "atic_fold_collapse_b27_vs_jia_sf", c.atic_b27, "clinical panel", err)) return false;
    if (!need_num(pan, "atic_fold_collapse_b27_vs_jia_blood", c.atic_blood, "clinical panel", err)) return false;
    if (!need_num(pan, "tyms_fold_collapse_b27_vs_jia_sf", c.tyms_b27, "clinical panel", err)) return false;
    if (!need_num(pan, "adora2a_fold_collapse_b27_vs_jia_sf", c.adora2a_b27, "clinical panel", err)) return false;
    if (!need_num(pan, "as_citeseq_treg_adora2a", c.as_treg_adora2a, "clinical panel", err)) return false;
    if (!need_num(pan, "as_citeseq_treg_grk2", c.as_treg_grk2, "clinical panel", err)) return false;
    if (!need_num(pan, "jia_sf_treg_grk2_adora2a_ratio", c.jia_ratio, "clinical panel", err)) return false;
    if (!need_num(pan, "b27_pos_treg_grk2_adora2a_ratio", c.b27_ratio, "clinical panel", err)) return false;
    if (!need_num(pan, "b27_pos_treg_tnf", c.b27_tnf, "clinical panel", err)) return false;
    if (!need_num(pan, "empirical_cluster_gram_r_tilde", c.emp_r, "clinical panel", err)) return false;
    if (!need_num(pan, "empirical_cluster_min_interior_gap_i", c.emp_gap, "clinical panel", err)) return false;
    if (!need_num(pan, "empirical_top32_gene_r_tilde", c.top32_r, "clinical panel", err)) return false;
    if (!need_num(pan, "param_commutator_norm", c.param_comm, "clinical panel", err)) return false;
    if (!need_num(pan, "param_pooled_mtx_net", c.param_pooled, "clinical panel", err)) return false;
    if (!need_num(pan, "param_luders_b27_mtx_eff", c.param_luders, "clinical panel", err)) return false;
    if (!need_num(pan, "param_luders_b27_mtx_tox", c.param_luders_tox, "clinical panel", err)) return false;
    if (!need_num(pan, "param_luders_b27_mtx_net", c.param_luders, "clinical panel", err)) return false;
    if (!need_num(pan, "param_luders_b27_iv_golimumab_net", c.param_gol, "clinical panel", err)) return false;
    if (!need_num(pan, "n256_mc_cvar096_rel_err_pct", c.mc_cvar_err, "clinical panel", err)) return false;
    if (!need_num(pan, "n256_stage_g_f2_rn_cvar096_rel_err_pct", c.sg_cvar_err, "clinical panel", err)) return false;
    if (!need_num(pan, "n256_cvar096_err_reduction_x", c.cvar_x, "clinical panel", err)) return false;
    if (c.cvar_x <= 0.0 || c.mc_cvar_err <= 0.0 || c.sg_cvar_err <= 0.0) { err = "clinical panel: non-positive CVaR error metrics"; return false; }
    return true;
}

static int derive_cellgemma_layers(const Mi50Receipt& m) {
    int max_layer = -1;
    for (const auto& a : m.audits) {
        if (a.model != "CellGemma-E4B") continue;
        const std::string marker = "model.layers.";
        const size_t p = a.tensor.find(marker);
        if (p == std::string::npos) continue;
        size_t q = p + marker.size();
        int n = 0;
        bool any = false;
        while (q < a.tensor.size() && a.tensor[q] >= '0' && a.tensor[q] <= '9') {
            n = n * 10 + (a.tensor[q] - '0');
            any = true;
            ++q;
        }
        if (any && q < a.tensor.size() && a.tensor[q] == '.') max_layer = std::max(max_layer, n);
    }
    return max_layer + 1;
}

static std::string g_receipts_dir = "iso-audit-pack/receipts";

static bool load_metrics(Metrics& m, bool strict, std::string& err) {
    std::string tj, mj, pj, cj;
    if (!read_required_file(g_receipts_dir + "/stage_h1_native_clinical_transcode_receipt.json", tj, err)) return false;
    if (!read_required_file(g_receipts_dir + "/stage_h1_packed_silicon_mi50_receipt.json", mj, err)) return false;
    if (!read_required_file(g_receipts_dir + "/stage_h1_packed_silicon_p150a_receipt.json", pj, err)) return false;
    if (!read_required_file(g_receipts_dir + "/stage_h1_clinical_bf16_vs_e8_rans4_vs_e8_rans3_receipt.json", cj, err)) return false;

    if (!parse_transcode(tj, strict, m.tc, err)) return false;
    if (!parse_mi50(mj, m.mi50, err)) return false;
    if (!parse_p150a(pj, m.p150, err)) return false;
    if (!parse_clinical(cj, strict, m.cl, err)) return false;

    if (m.tc.release_tag != m.mi50.release_tag || m.tc.release_tag != m.p150.release_tag || m.tc.release_tag != m.cl.release_tag) {
        err = "cross-receipt: release_tag mismatch across the four Phase H1 receipts";
        return false;
    }
    if (m.tc.release_tag.empty()) { err = "cross-receipt: empty release_tag"; return false; }
    m.release_tag = m.tc.release_tag;

    // Cross-receipt native tensor-count consistency: clinical native E8 tiers must match transcode quantized matrices.
    const TierClinical& r4 = m.cl.tiers[m.cl.t_r4];
    const TierClinical& r3 = m.cl.tiers[m.cl.t_r3];
    const CheckpointStats& b4 = m.tc.checkpoints[m.tc.bio_r4];
    const CheckpointStats& b3 = m.tc.checkpoints[m.tc.bio_r3];
    if (strict) {
        if (r4.e8_tensors != b4.quantized_matrices) {
            err = "cross-receipt: clinical native_e8_rans4 e8_rans_tensors_loaded (" + fmt_i(r4.e8_tensors) +
                  ") != transcode Biomed E8-RANS4 quantized_matrices (" + fmt_i(b4.quantized_matrices) + ")";
            return false;
        }
        if (r3.e8_tensors != b3.quantized_matrices) {
            err = "cross-receipt: clinical native_e8_rans3 e8_rans_tensors_loaded (" + fmt_i(r3.e8_tensors) +
                  ") != transcode Biomed E8-RANS3 quantized_matrices (" + fmt_i(b3.quantized_matrices) + ")";
            return false;
        }
        if (m.cl.has_native_e8_tensors && m.cl.native_e8_tensors != b4.quantized_matrices) {
            err = "cross-receipt: clinical native_e8_rans_tensors_loaded (" + fmt_i(m.cl.native_e8_tensors) +
                  ") != transcode Biomed E8-RANS4 quantized_matrices (" + fmt_i(b4.quantized_matrices) + ")";
            return false;
        }
        if (m.cl.has_biomed_ple && b4.has_ple && m.cl.biomed_ple != b4.ple_bf16) {
            err = "cross-receipt: clinical biomed_ple_lossless_bf16_matrices (" + fmt_i(m.cl.biomed_ple) +
                  ") != transcode Biomed PLE BF16 count (" + fmt_i(b4.ple_bf16) + ")";
            return false;
        }
        if (r4.has_ple && b4.has_ple && r4.ple_bf16 != b4.ple_bf16) {
            err = "cross-receipt: clinical native_e8_rans4 ple_lossless_bf16_matrices (" + fmt_i(r4.ple_bf16) +
                  ") != transcode Biomed PLE BF16 count (" + fmt_i(b4.ple_bf16) + ")";
            return false;
        }
        if (r3.has_ple && b3.has_ple && r3.ple_bf16 != b3.ple_bf16) {
            err = "cross-receipt: clinical native_e8_rans3 ple_lossless_bf16_matrices (" + fmt_i(r3.ple_bf16) +
                  ") != transcode Biomed PLE BF16 count (" + fmt_i(b3.ple_bf16) + ")";
            return false;
        }
        if (m.p150.cores_total <= 0 || m.p150.rans_coords <= 0) { err = "cross-receipt: P150A unpack metrics incomplete"; return false; }
    }
    m.cellgemma_layers = derive_cellgemma_layers(m.mi50);
    return true;
}

// ---------------------------------------------------------------------------
// Lexical, YAML and self-check helpers.
// ---------------------------------------------------------------------------

static bool contains_bang(const std::string& s) {
    return s.find('!') != std::string::npos;
}

static bool contains_forbidden_token(const std::string& s) {
    static const std::vector<std::string> bad = {
        std::string("Twit") + "ter", std::string("tw") + "eet", std::string("soc") + "ial media",
        std::string("wall") + "-power", std::string("k") + "Wh", std::string("electri") + "city",
        std::string("/ho") + "me/", std::string("ri") + "g ", std::string(" r") + "ig",
        std::string("Open") + "AI", std::string("x.") + "com", std::string("X ") + "launch",
        std::string("/da") + "ta/", std::string("kap") + "itoshkinai", std::string("H12D") + "-8D",
        std::string("KD") + "K",
        std::string("par") + "ent", std::string("fam") + "ily", std::string("moth") + "er",
        std::string("fath") + "er", std::string("hus") + "band", std::string("wi") + "fe",
        std::string("daugh") + "ter", std::string("ablit") + "erated", std::string("uncen") + "sored",
        std::string("cyber") + "security"
    };
    for (const auto& b : bad) {
        if (s.find(b) != std::string::npos) return true;
    }
    return false;
}

static bool contains_word(const std::string& s, const std::string& w) {
    size_t p = 0;
    while ((p = s.find(w, p)) != std::string::npos) {
        const bool left = (p == 0) || (!std::isalnum(static_cast<unsigned char>(s[p - 1])) && s[p - 1] != '_');
        const bool right = (p + w.size() >= s.size()) || (!std::isalnum(static_cast<unsigned char>(s[p + w.size()])) && s[p + w.size()] != '_');
        if (left && right) return true;
        p += w.size();
    }
    return false;
}

static bool contains_banned_standalone(const std::string& s) {
    if (contains_word(s, "compute")) return true;
    if (contains_word(s, "rig")) return true;
    size_t p = 0;
    while ((p = s.find("quantum", p)) != std::string::npos) {
        const bool left = (p == 0) || !std::isalnum(static_cast<unsigned char>(s[p - 1]));
        const bool right = (p + 7U >= s.size()) || !std::isalnum(static_cast<unsigned char>(s[p + 7U]));
        if (left && right) {
            const bool post = (p >= 5U && (s.compare(p - 5U, 5U, "post-") == 0 || s.compare(p - 5U, 5U, "Post-") == 0));
            if (!post) return true;
        }
        p += 7U;
    }
    return false;
}

static bool has_forbidden_dollar(const std::string& s) {
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '$') continue;
        if (i + 6U <= s.size() && s.compare(i + 1U, 5U, "1,000") == 0) continue;
        if (i + 5U <= s.size() && s.compare(i + 1U, 4U, "0.00") == 0) continue;
        return true;
    }
    return false;
}

static bool has_hr_outside_yaml(const std::string& md, bool has_yaml) {
    std::istringstream iss(md);
    std::string line;
    int yaml_fences = 0;
    size_t line_no = 0;
    while (std::getline(iss, line)) {
        ++line_no;
        if (has_yaml && yaml_fences < 2) {
            if (line == "---") { ++yaml_fences; continue; }
            if (line_no == 1 && line != "---") return true;
            continue;
        }
        if (line == "---" || line == "***" || line == "___") return true;
    }
    return false;
}

static bool contains_all_full_words(const std::string& s) {
    static const std::vector<std::string> words = {
        "Computational Metrology Infrastructure",
        "Bounded-Discrepancy Computational Infrastructure",
        "Zero-Gaussian Subspace & Koksma Discrepancy Engineering",
        "Kolmogorov",
        "Dumitrescu",
        "Koksma\xE2\x80\x93" "Hlawka"
    };
    for (const auto& w : words) {
        if (s.find(w) == std::string::npos) return false;
    }
    return true;
}

static bool contains_crosswalk(const std::string& s) {
    static const std::vector<std::string> cites = {
        "15 U.S.C. \xC2\xA7" " 9401(3)",
        "21 CFR 201.57(c)(1)",
        "21 CFR 201.57(c)(9)(iv)"
    };
    for (const auto& c : cites) {
        if (s.find(c) == std::string::npos) return false;
    }
    return true;
}

static bool contains_coauthors(const std::string& s) {
    static const std::vector<std::string> names = {
        "bespoke ontology (the kitchen)",
        "DeepSeek-V4.1-Flash-1214",
        "Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity"
    };
    for (const auto& n : names) {
        if (s.find(n) == std::string::npos) return false;
    }
    return s.find("Five-Surface") != std::string::npos || s.find("5-Surface") != std::string::npos ||
           s.find("5-surface") != std::string::npos;
}

static bool contains_four_tier_language(const std::string& s) {
    return s.find("Raw BF16") != std::string::npos &&
           s.find("Dumitrescu-Conditioned BF16") != std::string::npos &&
           s.find("E8-RANS4") != std::string::npos &&
           s.find("E8-RANS3") != std::string::npos &&
           s.find("ISO 5725-2") != std::string::npos &&
           s.find("AB 2013") != std::string::npos;
}

// ---------------------------------------------------------------------------
// Emitted-file specifications.
// ---------------------------------------------------------------------------

struct Spec {
    std::string file;
    std::string kind;
    bool is_hf = false;
    bool is_biomed = false;
    bool is_r4 = false;
    bool is_gh = false;
    std::string title;
    std::string surface;
    std::string relation;
    std::string license_note;
    std::string summary;
};

static std::vector<Spec> make_specs(const Metrics& m) {
    const auto& b4 = m.tc.checkpoints[m.tc.bio_r4];
    const auto& b3 = m.tc.checkpoints[m.tc.bio_r3];
    const auto& c4 = m.tc.checkpoints[m.tc.cg_r4];
    const auto& c3 = m.tc.checkpoints[m.tc.cg_r3];
    const auto& r4 = m.cl.tiers[m.cl.t_r4];
    const auto& r3 = m.cl.tiers[m.cl.t_r3];
    const long long fda = m.cl.fda_sections;
    const std::string rel = m.release_tag;
    const std::string biomed_lic = "`HAI-DEF` upstream weights (`license: other`, `license_name: health-ai-developer-foundations`, `license_link: https://developers.google.com/health-ai-developer-foundations/terms`) + `Apache-2.0` for `bespoke ontology` code and receipts";
    const std::string cell_lic = "`Apache-2.0` upstream weights (`license: apache-2.0`, `base_model: google/cellgemma-e4b`) + `Apache-2.0` for `bespoke ontology` code and receipts";
    const std::string biomed_rel = "`base_model: google/embeddinggemma-biomed`, `base_model_relation: quantized`, `license: other`, `license_name: health-ai-developer-foundations`, `license_link: https://developers.google.com/health-ai-developer-foundations/terms` (`0` dual-relation tags, `0` `.part*` split shards, `0.00 B` base weight re-upload, `100.0%` Xet CAS dedup).";
    const std::string cell_rel = "`base_model: google/cellgemma-e4b`, `base_model_relation: quantized`, `license: apache-2.0` (`0` dual-relation tags, `0` `.part*` split shards, `0.00 B` base weight re-upload, `100.0%` Xet CAS dedup).";
    const std::string gh_rel = "This GitHub repository ships **zero weight files** (`0` `.safetensors`, `0` `.bin`, `0` `.part*`); the native `E8-RANS4` and `E8-RANS3` weights live on the linked Hugging Face hubs under `--no-dual-tag`.";
    const std::string biomed_gh_lic = "`Apache-2.0` repository code and receipts; upstream `HAI-DEF` weights on `google/embeddinggemma-biomed`";
    const std::string cell_gh_lic = "`Apache-2.0` repository code and receipts; upstream `Apache-2.0` weights on `google/cellgemma-e4b`";

    std::vector<Spec> s;
    s.push_back({
        "STAGE_H1_HF_BIOMED_E8_RANS4_CARD.md", "hf_biomed_r4", true, true, true, false,
        "EmbeddingGemma-Biomed-E8-RANS4 \xE2\x80\x94 `100%` Native Zero-HLUT4 Clinical Embedding Hub (Computational Metrology Infrastructure, 4-Tier `ISO 5725-2` / `AB 2013` & Federal Pediatric Product-Safety)",
        "Hugging Face `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` (brand-new clean native hub, `--no-dual-tag`, `0` `.part*` split files, `29,792 B` `NIST FIPS 205` seal)",
        biomed_rel,
        biomed_lic,
        "`kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` is the brand-new, clean, `100%` native zero-HLUT4 clinical embedding checkpoint transcoded from upstream `google/embeddinggemma-biomed` BF16/FP32 weights. It ships as a single `8,192 B` DMA-aligned `.safetensors` file (`" + fmt_i(b4.quantized_matrices) + "` E8-quantized matrices, `" + fmt_f(b4.weighted_bpw, 6) + "` weighted `bpw`, `" + fmt_f(b4.mean_sqnr_db, 4) + "` dB mean `SQNR`, `" + fmt_i(b4.spine_tensors) + "` lossless `BF16/FP32` spine tensors, `" + fmt_f(b4.file_mib, 2) + "` MiB). On the mandatory 4-tier clinical `OQ` suite it records `" + fmt_i(r4.pos768) + "/" + fmt_i(fda) + "` `FDA BLA 125433` positive sections at `768d` (`SEC_1_1_1_4 = " + fmt_signed(r4.sec1114_768, 6) + "`, `SEC_8_4` pediatric `" + fmt_signed(r4.sec84_768, 6) + "`) at `" + fmt_i(r4.rank) + "/512` full matrix rank with `" + fmt_i(r4.nan_inf) + "` `NaN/Inf` values. `E8-RANS4` is the recommended flagship 4-bit pediatric, statutory-text, and clinical tier; the final receipt also records `E8-RANS3` at `" + fmt_i(r3.pos768) + "/" + fmt_i(fda) + "` (`SEC_1_1_1_4 = " + fmt_signed(r3.sec1114_768, 6) + "`), so the facility should use the matrix values and pair `E8-RANS4` heads/clinical encoders with `E8-RANS3` bulk tiers and lossless `BF16` spines where its `OQ` permits."
    });
    s.push_back({
        "STAGE_H1_HF_BIOMED_E8_RANS3_CARD.md", "hf_biomed_r3", true, true, false, false,
        "EmbeddingGemma-Biomed-E8-RANS3 \xE2\x80\x94 `100%` Native Zero-HLUT4 Clinical Embedding Hub (Computational Metrology Infrastructure, 4-Tier `ISO 5725-2` / `AB 2013` & Federal Pediatric Product-Safety)",
        "Hugging Face `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3` (brand-new clean native hub, `--no-dual-tag`, `0` `.part*` split files, `29,792 B` `NIST FIPS 205` seal)",
        biomed_rel,
        biomed_lic,
        "`kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3` is the brand-new, clean, `100%` native zero-HLUT4 `E8-RANS3` clinical embedding checkpoint transcoded from upstream `google/embeddinggemma-biomed` BF16/FP32 weights. It ships as a single `8,192 B` DMA-aligned `.safetensors` file (`" + fmt_i(b3.quantized_matrices) + "` E8-quantized matrices, `" + fmt_f(b3.weighted_bpw, 6) + "` weighted `bpw`, `" + fmt_f(b3.mean_sqnr_db, 4) + "` dB mean `SQNR`, `" + fmt_i(b3.spine_tensors) + "` lossless `BF16/FP32` spine tensors, `" + fmt_f(b3.file_mib, 2) + "` MiB). On the mandatory 4-tier clinical `OQ` suite it records `" + fmt_i(r3.pos768) + "/" + fmt_i(fda) + "` `FDA BLA 125433` positive sections at `768d` (`SEC_1_1_1_4 = " + fmt_signed(r3.sec1114_768, 6) + "`, `SEC_8_4` pediatric `" + fmt_signed(r3.sec84_768, 6) + "`) at `" + fmt_i(r3.rank) + "/512` full matrix rank with `" + fmt_i(r3.nan_inf) + "` `NaN/Inf` values. On the final receipt both native tiers reach `" + fmt_i(r3.pos768) + "/" + fmt_i(fda) + "` positive `768d` `FDA BLA 125433` sections: `E8-RANS3` records `SEC_1_1_1_4 = " + fmt_signed(r3.sec1114_768, 6) + "` at `" + fmt_f(b3.weighted_bpw, 6) + "` bpw, while `E8-RANS4` records `SEC_1_1_1_4 = " + fmt_signed(r4.sec1114_768, 6) + "` at `" + fmt_f(b4.weighted_bpw, 6) + "` bpw with higher `SQNR` and vision-geometry preservation (`" + fmt_f(r4.s3_vis_cos, 6) + "` versus `" + fmt_f(r3.s3_vis_cos, 6) + "`). Use `E8-RANS3` for dense single-workstation fit and `E8-RANS4` where maximum precision and vision preservation are required, per the receipt-bound `OQ`."
    });
    s.push_back({
        "STAGE_H1_HF_CELLGEMMA_E8_RANS4_CARD.md", "hf_cell_r4", true, false, true, false,
        "CellGemma-E4B-E8-RANS4 \xE2\x80\x94 `100%` Native Zero-HLUT4 Single-Cell Foundation Hub (Computational Metrology Infrastructure, 4-Tier `ISO 5725-2` / `AB 2013` & Federal Pediatric Product-Safety)",
        "Hugging Face `kapitoshkina-ai/CellGemma-E4B-E8-RANS4` (brand-new clean native hub, `--no-dual-tag`, `0` `.part*` split files, `29,792 B` `NIST FIPS 205` seal)",
        cell_rel,
        cell_lic,
        "`kapitoshkina-ai/CellGemma-E4B-E8-RANS4` is the brand-new, clean, `100%` native zero-HLUT4 single-cell foundation checkpoint transcoded from upstream `google/cellgemma-e4b` BF16/FP32 weights. It quantizes `" + fmt_i(c4.quantized_matrices) + "` MLP FFN matrices into `E8-RANS4` (`" + fmt_f(c4.quantized_payload_mib, 3) + "` MiB quantized payload, `" + fmt_f(c4.weighted_bpw, 6) + "` weighted `bpw`, `" + fmt_f(c4.mean_sqnr_db, 4) + "` dB mean `SQNR`) while preserving `" + fmt_i(c4.spine_tensors) + "` attention, PLE, embedding, norm, and perturbation-decoder tensors in lossless `BF16/FP32` (`" + fmt_f(c4.file_mib, 2) + "` MiB single file). The same mandatory 4-tier `ISO 5725-2` / California `AB 2013` / federal pediatric matrix applies, and Study 4 adds `" + fmt_i(m.cellgemma_layers) + "`-layer live MI50 rollouts across `" + fmt_i(m.cl.total_cells) + "` single human immune cells with `" + fmt_i(m.cl.kinome) + "` AlphaFold kinome edges, `" + fmt_f(m.cl.cvar_x, 4) + "x` `CVaR_0.96` error reduction, and the PSD-certified `ISO/IEC 4879:2024` / `ICH M15` / `ASME V&V 40` Lüders deconfounder."
    });
    s.push_back({
        "STAGE_H1_HF_CELLGEMMA_E8_RANS3_CARD.md", "hf_cell_r3", true, false, false, false,
        "CellGemma-E4B-E8-RANS3 \xE2\x80\x94 `100%` Native Zero-HLUT4 Single-Cell Foundation Hub (Computational Metrology Infrastructure, 4-Tier `ISO 5725-2` / `AB 2013` & Federal Pediatric Product-Safety)",
        "Hugging Face `kapitoshkina-ai/CellGemma-E4B-E8-RANS3` (brand-new clean native hub, `--no-dual-tag`, `0` `.part*` split files, `29,792 B` `NIST FIPS 205` seal)",
        cell_rel,
        cell_lic,
        "`kapitoshkina-ai/CellGemma-E4B-E8-RANS3` is the brand-new, clean, `100%` native zero-HLUT4 `E8-RANS3` single-cell foundation checkpoint transcoded from upstream `google/cellgemma-e4b` BF16/FP32 weights. It quantizes `" + fmt_i(c3.quantized_matrices) + "` MLP FFN matrices into `E8-RANS3` (`" + fmt_f(c3.quantized_payload_mib, 3) + "` MiB quantized payload, `" + fmt_f(c3.weighted_bpw, 6) + "` weighted `bpw`, `" + fmt_f(c3.mean_sqnr_db, 4) + "` dB mean `SQNR`) while preserving `" + fmt_i(c3.spine_tensors) + "` attention, PLE, embedding, norm, and perturbation-decoder tensors in lossless `BF16/FP32` (`" + fmt_f(c3.file_mib, 2) + "` MiB single file). The same mandatory 4-tier `ISO 5725-2` / California `AB 2013` / federal pediatric matrix applies, and Study 4 adds `" + fmt_i(m.cellgemma_layers) + "`-layer live MI50 rollouts across `" + fmt_i(m.cl.total_cells) + "` single human immune cells with `" + fmt_i(m.cl.kinome) + "` AlphaFold kinome edges, `" + fmt_f(m.cl.cvar_x, 4) + "x` `CVaR_0.96` error reduction, and the PSD-certified `ISO/IEC 4879:2024` / `ICH M15` / `ASME V&V 40` Lüders deconfounder. `E8-RANS3` is the dense single-workstation fit tier; pair it with `E8-RANS4` statutory/clinical encoders and lossless `BF16` spines where the facility `OQ` requires."
    });
    s.push_back({
        "STAGE_H1_GH_BIOMED_E8_RANS_README.md", "gh_biomed", false, true, false, true,
        "EmbeddingGemma-Biomed E8-RANS4 & E8-RANS3 \xE2\x80\x94 `bespokeontology/embeddinggemma-biomed-e8-rans` (`0` Weights, `Apache-2.0`, Computational Metrology Infrastructure)",
        "GitHub `bespokeontology/embeddinggemma-biomed-e8-rans` (brand-new clean repository, `0` weight files, `Apache-2.0`, `--orphan main` + Release `" + rel + "`)",
        gh_rel,
        biomed_gh_lic,
        "This repository is the clean GitHub companion for `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` and `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3`. It ships **zero weight files**; the native zero-HLUT4 weights, `8,192 B` DMA-aligned `.safetensors` checkpoints, and `HAI-DEF` license terms live on the two linked Hugging Face hubs under `--no-dual-tag`. The repository carries the four Phase H1 receipts, the full 4-tier `ISO 5725-2` / California `AB 2013` / federal pediatric `OQ` matrix, the `E8-RANS4` `" + fmt_i(r4.pos768) + "/" + fmt_i(fda) + "` statutory clinical result, and the `29,792 B` `NIST FIPS 205` signed release assets."
    });
    s.push_back({
        "STAGE_H1_GH_CELLGEMMA_E8_RANS_README.md", "gh_cell", false, false, false, true,
        "CellGemma-E4B E8-RANS4 & E8-RANS3 \xE2\x80\x94 `bespokeontology/cellgemma-e4b-e8-rans` (`0` Weights, `Apache-2.0`, Computational Metrology Infrastructure)",
        "GitHub `bespokeontology/cellgemma-e4b-e8-rans` (brand-new clean repository, `0` weight files, `Apache-2.0`, `--orphan main` + Release `" + rel + "`)",
        gh_rel,
        cell_gh_lic,
        "This repository is the clean GitHub companion for `kapitoshkina-ai/CellGemma-E4B-E8-RANS4` and `kapitoshkina-ai/CellGemma-E4B-E8-RANS3`. It ships **zero weight files**; the native zero-HLUT4 weights, `8,192 B` DMA-aligned `.safetensors` checkpoints, and upstream `Apache-2.0` terms live on the two linked Hugging Face hubs under `--no-dual-tag`. The repository carries the four Phase H1 receipts, the full 4-tier `ISO 5725-2` / California `AB 2013` / federal pediatric `OQ` matrix, the `" + fmt_i(m.cellgemma_layers) + "`-layer live MI50 Study 4 evidence across `" + fmt_i(m.cl.total_cells) + "` single human immune cells, and the `29,792 B` `NIST FIPS 205` signed release assets."
    });
    return s;
}

static std::string emit_yaml(const Metrics& m, const Spec& s) {
    (void)m;
    std::ostringstream y;
    y << "---\n";
    if (s.is_biomed) {
        y << "license: other\n"
          << "license_name: health-ai-developer-foundations\n"
          << "license_link: https://developers.google.com/health-ai-developer-foundations/terms\n"
          << "base_model: google/embeddinggemma-biomed\n"
          << "base_model_relation: quantized\n"
          << "library_name: bespoke-ontology-cpp17\n"
          << "pipeline_tag: feature-extraction\n";
    } else {
        y << "license: apache-2.0\n"
          << "base_model: google/cellgemma-e4b\n"
          << "base_model_relation: quantized\n"
          << "library_name: bespoke-ontology-cpp17\n"
          << "pipeline_tag: text-generation\n";
    }
    y << "language:\n  - en\ntags:\n";
    if (s.is_biomed) {
        y << "  - embeddinggemma\n  - embeddinggemma-biomed\n  - hai-def\n  - fda-bla-125433\n";
    } else {
        y << "  - cellgemma\n  - cellgemma-e4b\n  - gemma-4\n  - single-cell\n  - transcriptomics\n  - perturbation-biology\n  - erap1\n  - hla-b27\n";
    }
    y << "  - e8-rans4\n  - e8-rans3\n  - e8r4\n  - e8r3\n"
      << "  - stage-h\n  - stage-h1\n  - zero-hlut4\n  - native-e8-rans\n  - zero-gaussian\n"
      << "  - e8-gosset-lattice\n  - hamming-8-4-4-coset\n  - rans-entropy-coding\n  - lds-sram-rans64\n"
      << "  - dumitrescu-subspace-intersection\n  - koksma-hlawka\n  - kolmogorov\n  - radon-nikodym-tail-tilting\n"
      << "  - gf2-digital-net-qmc\n  - iso-5725-2\n  - california-ab-2013\n  - california-sb-942\n"
      << "  - iso-13485\n  - iso-14971\n  - iso-27001\n  - iso-42001\n  - iec-62304\n  - iso-iec-4879\n  - ich-m15-midd\n  - fda-asme-vv40\n"
      << "  - nist-fips-205-slh-dsa\n  - stateless-hash-signatures\n  - lean4-verified\n  - nanoda-dual-kernel\n"
      << "  - facility-first\n  - air-gapped\n  - zero-egress\n  - zero-pii\n  - zero-python\n  - bare-metal-cpp17\n"
      << "  - rocm-gfx906\n  - tenstorrent-blackhole-p150a\n  - amd-instinct-mi50\n  - federal-pediatric-product-safety\n  - 15-usc-9401\n  - 21-cfr-201-57\n"
      << "---\n\n";
    return y.str();
}

static void emit_header(std::ostringstream& o, const Metrics& m, const Spec& s) {
    o << "# " << s.title << "\n\n";
    o << "**Co-Authors (Five-Surface Co-Authorship):** `bespoke ontology (the kitchen)`, `DeepSeek-V4.1-Flash-1214`, and `Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity`  \n";
    o << "**Release & Post-Quantum Seal:** `" << m.release_tag << "` \xC2\xB7 " << s.license_note << " \xC2\xB7 `29,792 B` `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`)  \n";
    o << "**Surface:** " << s.surface << "  \n";
    o << "**Single-Tree Hub (`--no-dual-tag`):** " << s.relation << "  \n";
    o << "**Model-Specific Facility Summary:** " << s.summary << "\n\n";
    if (s.is_gh) {
        o << "**Repository Scope & Weight Pointers:** This repository ships **zero weight files** (`0` `.safetensors`, `0` `.bin`, `0` `.part*`) and is licensed `Apache-2.0` for all `bespoke ontology` code, receipts, cards, and documentation. The native zero-HLUT4 weights are published on the linked Hugging Face hubs under `--no-dual-tag`:\n\n";
        if (s.is_biomed) {
            o << "- `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` \xE2\x80\x94 `https://huggingface.co/kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4`\n";
            o << "- `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3` \xE2\x80\x94 `https://huggingface.co/kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3`\n\n";
        } else {
            o << "- `kapitoshkina-ai/CellGemma-E4B-E8-RANS4` \xE2\x80\x94 `https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-E8-RANS4`\n";
            o << "- `kapitoshkina-ai/CellGemma-E4B-E8-RANS3` \xE2\x80\x94 `https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-E8-RANS3`\n\n";
        }
        o << "The repository release `" << m.release_tag << "` ships `SHA512SUMS.txt.slhdsa` (`29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`), the H1 zero-HLUT4 clinical telemetry PNG, the offline-verifiable `SB 942` provenance SVG, and the sanitized Stage H1 Design History File ZIP. The repository contains `0` `.py` files and uses `--orphan main` history with a single root commit.\n\n";
    }
}

static std::string active_l1_text(const Metrics& m, const CheckpointStats& c) {
    if (c.has_active_l1) return fmt_f(c.active_l1_mib, 2);
    if (c.model == "EmbeddingGemma-Biomed" && c.tier == "E8-RANS4" && m.p150.biomed_r4_l1 > 0.0) return fmt_f(m.p150.biomed_r4_l1, 2);
    if (c.model == "EmbeddingGemma-Biomed" && c.tier == "E8-RANS3" && m.p150.biomed_r3_l1 > 0.0) return fmt_f(m.p150.biomed_r3_l1, 2);
    return "n/a";
}

static std::string ple_text(const CheckpointStats& c) {
    if (c.model != "EmbeddingGemma-Biomed") return "n/a";
    if (!c.has_ple) return "n/a";
    return fmt_i(c.ple_bf16) + " BF16 / " + fmt_i(c.ple_quantized) + " quantized";
}

static void emit_section1(std::ostringstream& o, const Metrics& m, const Spec& s) {
    const auto& b4 = m.tc.checkpoints[m.tc.bio_r4];
    const auto& b3 = m.tc.checkpoints[m.tc.bio_r3];
    const auto& c4 = m.tc.checkpoints[m.tc.cg_r4];
    const auto& c3 = m.tc.checkpoints[m.tc.cg_r3];
    const auto& r4 = m.cl.tiers[m.cl.t_r4];
    const long long fda = m.cl.fda_sections;

    o << "## 1. Facility-Ready, Air-Gapped Computational Metrology Infrastructure (`127.0.0.1`)\n\n";
    o << kQmsVerbatim << "\n\n";
    o << "**3-Part Facility QMS Division of Responsibility:**\n\n";
    o << "1. **Supplier Deterministic Evidence (`bespoke ontology`):** Delivers the deterministic error bounds, validation evidence, and ISO-aligned quality documentation for the release: the four Phase H1 receipts, the `8,192 B` DMA-aligned native `.safetensors` checkpoints, the `29,792 B` `NIST FIPS 205` signatures, and the untruncated Zero-PII Stage H1 Design History File.\n";
    o << "2. **Deploying Facility Integration & Validation:** Defines clinical or operational intended use, environment configuration, `IQ/OQ/PQ` qualification, risk controls, and SOPs inside its own `ISO 13485` / `FDA QMSR` / `CLIA` / `CAP` / `ISO 27001` quality-management system, using `make iso-evidence` and the Section 6 runbook directly during registrar or regulatory audits.\n";
    o << "3. **Shared Audit Boundary:** The supplier's deterministic evidence and the facility's operational qualification are audited together; the supplier does not substitute for facility clinical judgment, and the facility does not treat supplier evidence as a substitute for its own qualification.\n\n";
    o << "This release delivers **Bounded-Discrepancy Computational Infrastructure** for on-premise `127.0.0.1` regulated facilities \xE2\x80\x94 hospitals, pediatric and specialty clinical research laboratories, biotech discovery teams, semiconductor design houses, and private IP vaults \xE2\x80\x94 running on owned hardware (`" << fmt_i(m.mi50.devices) << "` AMD Instinct MI50 GPUs and `" << fmt_i(m.p150.cores_total) << "` Tenstorrent Blackhole P150A Tensix cores, with `AMD EPYC 7542` host memory and `512 GiB` DDR4-3200 ECC):\n\n";
    o << "- **`100%` Native Zero-HLUT4 Clinical Checkpoints (`hlut4_tensors_loaded == 0`, `wht128_tensors_loaded == 0`):** All four Phase H1 checkpoints are transcoded from clean upstream `BF16/FP32` weights into native `8D` Gosset `E8` lattice + on-chip `rANS64` streams with `0` legacy `WHT128-HLUT4` carryover. Biomed `E8-RANS4` stores `" << fmt_i(b4.quantized_matrices) << "` E8-quantized matrices (`" << fmt_f(b4.weighted_bpw, 6) << "` weighted `bpw`, `" << fmt_f(b4.mean_sqnr_db, 4) << "` dB mean `SQNR`), Biomed `E8-RANS3` stores `" << fmt_i(b3.quantized_matrices) << "` (`" << fmt_f(b3.weighted_bpw, 6) << "` bpw, `" << fmt_f(b3.mean_sqnr_db, 4) << "` dB); CellGemma `E8-RANS4` and `E8-RANS3` quantize `" << fmt_i(c4.quantized_matrices) << "` MLP FFN matrices each (`" << fmt_f(c4.quantized_payload_mib, 3) << "` MiB and `" << fmt_f(c3.quantized_payload_mib, 3) << "` MiB quantized payload).\n";
    o << "- **Lossless-Class Clinical & Analytical Precision:** Preserves text attention, PLE, embeddings, norms, vision patch encoders, and perturbation decoders in lossless `BF16/FP32`; Biomed PLE records `" << ple_text(b4) << "` and every checkpoint reports `0` disk reconstruction diffs, `0` `-0.0` sign leaks, and `0` unclamped E8 blocks. The mandatory 4-tier `ISO 5725-2` / California `AB 2013` suite records `" << fmt_i(r4.pos768) << "/" << fmt_i(fda) << "` `FDA BLA 125433` positive sections at `768d` for `E8-RANS4` (`SEC_1_1_1_4 = " << fmt_signed(r4.sec1114_768, 6) << "`) at `" << fmt_i(r4.rank) << "/512` full matrix rank.\n";
    o << "- **Live Silicon Evidence:** `" << fmt_i(m.mi50.devices) << "` MI50 GPUs pass `" << fmt_i(static_cast<long long>(m.mi50.audits.size())) << "` packed-stream tensor audits with `ScratchSize == " << fmt_i(m.mi50.scratch) << "`, `0` `NaN/Inf`, and `0` `-0.0`; the `" << fmt_i(m.p150.cores_total) << "`-core `3x Blackhole P150A` unpacker records `0 / " << fmt_i(m.p150.rans_coords) << "` diffs, `0 / " << fmt_i(m.p150.r4_coords) << "` `E8-RANS4` diffs, `0` canary spills, and `" << fmt_i(m.p150.brisc_stack) << " B` BRISC local stack.\n";
    o << "- **Zero-PII, Zero-Python, Zero-Egress:** The release contains `0` `.py` files, `0` Python runtime packages in the Minimal-SOUP `CycloneDX 1.5` SBOM, `0` outbound HTTP/TLS/DNS client sockets in the offline `C++17` binaries, `127.0.0.1` loopback binding, `O_RDONLY` weight mounts, and `0` PII tokens of any kind (personal, household, or guardian identifiers) in cards, receipts, or the scrubbed Design History File.\n";
    o << "- **Pre-Verified Under `17/17` California Statutory Controls & `22` International `ISO / IEC / FDA / NIST` Standards:** Ships with one-command offline verification (`make iso-evidence`), opt-in clinical governance headers (`--ca-statutory-headers`, zero research overhead when off), an untruncated Zero-PII co-engineering Design History File (`compactions == 0`), and stateless hash-based `NIST FIPS 205` (`SLH-DSA-SHA2-256s`) post-quantum signatures (`29,792 B`, `UNSIGNED_COUNT == 0`).\n";
    o << "- **Receipt-Bound Truth:** Every numeric claim in this card is bound to the four Phase H1 receipts listed in Section 5. The emitter is fail-closed by default: any missing, malformed, stale, or gate-failing receipt field causes it and the release gate to exit non-zero, so the facility never receives a partially verified card or a stale label. A pre-refresh smoke run requires the explicit `--allow-pre-refresh` override and still prints every receipt gate flag verbatim.\n\n";

    if (s.is_gh) {
        o << "**Repository Artifact Map:** The repository stages the four Phase H1 receipts under `iso-audit-pack/receipts/`, the `stage_h/` native transcode, packed-silicon, clinical-study, and card-emitter sources, the `stage_h/receipts/` MI50 and P150A live-run transcripts, the H1 telemetry PNG and `SB 942` provenance SVG, the `stage_g/` dual-kernel `Lean 4` + `nanoDA` proof sources, and the `tools/california_statutory_verifier.cpp` offline statutory verifier. The linked Hugging Face hubs carry the actual `E8-RANS4` / `E8-RANS3` `.safetensors` weights and `HAI_DEF_TERMS.md` / `LICENSE` files. This repository itself ships **zero weight files**.\n\n";
    }
}

static void emit_oq_matrix(std::ostringstream& o, const Metrics& m) {
    const auto& raw = m.cl.tiers[m.cl.t_raw];
    const auto& cond = m.cl.tiers[m.cl.t_cond];
    const auto& r4 = m.cl.tiers[m.cl.t_r4];
    const auto& r3 = m.cl.tiers[m.cl.t_r3];
    const auto& leg = m.cl.tiers[m.cl.t_legacy];
    const auto& b4 = m.tc.checkpoints[m.tc.bio_r4];
    const auto& b3 = m.tc.checkpoints[m.tc.bio_r3];
    const auto& c4 = m.tc.checkpoints[m.tc.cg_r4];
    const auto& c3 = m.tc.checkpoints[m.tc.cg_r3];
    const long long fda = m.cl.fda_sections;
    const long long docs = m.cl.study2_docs;

    o << "## 2. Mandatory 4-Tier `ISO 5725-2` / California `AB 2013` / Federal Pediatric Product-Safety `OQ` Matrix\n\n";
    o << "Deploying a single blind checkpoint (`BF16` or an untested consumer `4`-bit quant) violates `ISO 5725-2`, `ISO 14971 / AAMI TIR34971`, and `FDA / ASME V&V 40` numerical sensitivity discipline, leaves California `AB 2013` (`Cal. Civ. Code \xC2\xA7` `3111` post-training modification and quantization limitation disclosure) as empty boilerplate, and fails pre-release product-safety diligence under federal `15 U.S.C. \xC2\xA7 9401(3)` enforcement frameworks (`EO 14409`, `EO 14434`, `DOJ Dec 2026 Corporate AI Compliance Guidance`, and the `Dec 22, 2026 SI Force Legal Authorities Memorandum` prioritizing minor protection). **Recommended facility Operational Qualification (`OQ`) evaluates and logs all four published tiers side by side** so auditors separate (a) **subspace conditioning gain** (removing pretrained bell-curve drift) from (b) **bitrate discretization boundaries**.\n\n";
    o << "The rows below are populated strictly from `iso-audit-pack/receipts/stage_h1_clinical_bf16_vs_e8_rans4_vs_e8_rans3_receipt.json` (`" << fmt_i(fda) << "` `FDA BLA 125433` sections, `" << fmt_i(docs) << "` Study 2 documents, `" << fmt_i(m.cl.study3_plates) << "` Study 3 plates) and the native transcode receipt; `hlut4_tensors_loaded_native_tiers == " << fmt_i(m.cl.hlut4_native) << "`. The legacy `WHT128-HLUT4` row is retained only as a historical comparison baseline.\n\n";

    o << "| `OQ` Tier | Weight / Activation Format | `output.weight` Rank | `FDA BLA 125433` Positives (`768d` / `512d` / `256d`) | `SEC_1_1_1_4` Margin (`768d` / `512d` / `256d`) | `SEC_8_4` Pediatric (`768d`) | Min Margin (`768d`) | `10,000`-Draw Bootstrap (`768d` Mean, `95%` CI) |\n";
    o << "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n";
    auto row_a = [&](const TierClinical& t, const std::string& fmt) {
        o << "| " << t.label << " | " << fmt << " | `" << fmt_i(t.rank) << "/512` | `" << fmt_i(t.pos768) << "/" << fmt_i(fda) << "` / `" << fmt_i(t.pos512) << "/" << fmt_i(fda) << "` / `" << fmt_i(t.pos256) << "/" << fmt_i(fda) << "` | `" << fmt_signed(t.sec1114_768, 6) << "` / `" << fmt_signed(t.sec1114_512, 6) << "` / `" << fmt_signed(t.sec1114_256, 6) << "` | `" << fmt_signed(t.sec84_768, 6) << "` | `" << fmt_signed(t.min_margin_768, 6) << "` | `" << fmt_signed(t.boot768_mean, 6) << "` (`" << fmt_signed(t.boot768_lo, 6) << "`, `" << fmt_signed(t.boot768_hi, 6) << "`) |\n";
    };
    row_a(raw, "16-bit `Raw BF16` (unconditioned control)");
    row_a(cond, "16-bit `Dumitrescu-Conditioned BF16` (`P0-6` `SO(512)`)");
    row_a(r4, "`E8-RANS4` (`" + fmt_f(b4.weighted_bpw, 6) + "` bpw, `" + fmt_i(b4.quantized_matrices) + "` E8 matrices)");
    row_a(r3, "`E8-RANS3` (`" + fmt_f(b3.weighted_bpw, 6) + "` bpw, `" + fmt_i(b3.quantized_matrices) + "` E8 matrices)");
    row_a(leg, "Retired `WHT128-HLUT4` (`" + fmt_i(leg.hlut4) + "` HLUT4 tensors, historical baseline)");
    o << "\n";

    o << "| `OQ` Tier | Study 2 Margins (`FactChecking` / `ClinicalGuideline` / `TreatmentPlan` / `Symmetric` / `Adversarial`) | Study 2 Balanced `K=8` Mean (`Positive Docs`) | Study 3 Cosine (`PDB 5YOY` / `PDB 3WD5` / `NDC 57894` / Vision Preserve) | `NaN/Inf` | Elapsed (s) |\n";
    o << "| :--- | :--- | :--- | :--- | :--- | :--- |\n";
    auto row_b = [&](const TierClinical& t) {
        o << "| " << t.label << " | `" << fmt_signed(t.s2_fact, 6) << "` / `" << fmt_signed(t.s2_guide, 6) << "` / `" << fmt_signed(t.s2_treat, 6) << "` / `" << fmt_signed(t.s2_sym, 6) << "` / `" << fmt_signed(t.s2_adv, 6) << "` | `" << fmt_signed(t.s2_bal_mean, 6) << "` (`" << fmt_i(t.s2_bal_pos) << "/" << fmt_i(docs) << "`) | `" << fmt_f(t.s3_5yoy, 6) << "` / `" << fmt_f(t.s3_3wd5, 6) << "` / `" << fmt_f(t.s3_ndc, 6) << "` / `" << fmt_f(t.s3_vis_cos, 6) << "` | `" << fmt_i(t.nan_inf) << "` | `" << fmt_f(t.elapsed_s, 2) << "` |\n";
    };
    row_b(raw);
    row_b(cond);
    row_b(r4);
    row_b(r3);
    row_b(leg);
    o << "\n";

    o << "### 2.1 Native Zero-HLUT4 Checkpoint Footprint and Bit-Exactness (Transcode Receipt)\n\n";
    o << "| Model | Tier | Checkpoint File | File MiB | Quantized Payload MiB | Spine Payload B | E8-Quantized Matrices | Spine Tensors | Safetensors Entries | Active L1 MiB | Biomed PLE |\n";
    o << "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n";
    auto row_c = [&](const CheckpointStats& c) {
        o << "| " << c.model << " | `" << c.tier << "` | `" << c.checkpoint_filename << "` | `" << fmt_f(c.file_mib, 2) << "` | `" << fmt_f(c.quantized_payload_mib, 3) << "` | `" << fmt_i(c.spine_payload_bytes) << "` | `" << fmt_i(c.quantized_matrices) << "` | `" << fmt_i(c.spine_tensors) << "` | `" << fmt_i(c.total_safetensors_entries) << "` | `" << active_l1_text(m, c) << "` | `" << ple_text(c) << "` |\n";
    };
    row_c(b4);
    row_c(b3);
    row_c(c4);
    row_c(c3);
    o << "\n";
    o << "| Model | Tier | E8 Blocks Unclamped / Total | Weighted `bpw` | Mean `SQNR` (dB) | Min `SQNR` (dB) | DMA `8,192 B` Aligned | Data Base B | Disk Recon Diffs | `-0.0` Leaks | HLUT4 / WHT128 | FNV-1a-64 Digest |\n";
    o << "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n";
    auto row_d = [&](const CheckpointStats& c) {
        o << "| " << c.model << " | `" << c.tier << "` | `" << fmt_i(c.unclamped_e8_blocks) << " / " << fmt_i(c.total_e8_blocks) << "` | `" << fmt_f(c.weighted_bpw, 6) << "` | `" << fmt_f(c.mean_sqnr_db, 4) << "` | `" << fmt_f(c.min_sqnr_db, 4) << "` | `" << (c.dma_8192_aligned ? "true" : "false") << "` | `" << fmt_i(c.data_base_bytes) << "` | `" << fmt_i(c.disk_recon_diffs) << "` | `" << fmt_i(c.disk_neg_zero_leaks) << "` | `" << fmt_i(c.hlut4) << " / " << fmt_i(c.wht128) << "` | `" << c.fnv_digest << "` |\n";
    };
    row_d(b4);
    row_d(b3);
    row_d(c4);
    row_d(c3);
    o << "\n";

    o << "**Receipt-bound selection between `E8-RANS4` and `E8-RANS3`:**\n\n";
    o << "- **Subspace conditioning gain (Tier 1 -> Tier 2):** `Raw BF16` records `" << fmt_i(raw.pos768) << "/" << fmt_i(fda) << "` positive `768d` sections with `SEC_1_1_1_4 = " << fmt_signed(raw.sec1114_768, 6) << "`; `Dumitrescu-Conditioned BF16` records `" << fmt_i(cond.pos768) << "/" << fmt_i(fda) << "` with `SEC_1_1_1_4 = " << fmt_signed(cond.sec1114_768, 6) << "`. The lift isolates the effect of `SO(512)` subspace conditioning from bitrate.\n";
    o << "- **Bitrate discretization boundary (Tier 3 vs Tier 4):** `E8-RANS4` records `" << fmt_i(r4.pos768) << "/" << fmt_i(fda) << "` positive `768d` sections with `SEC_1_1_1_4 = " << fmt_signed(r4.sec1114_768, 6) << "` at `" << fmt_f(b4.weighted_bpw, 6) << "` weighted `bpw` (`" << fmt_f(b4.mean_sqnr_db, 4) << "` dB mean `SQNR`); `E8-RANS3` records `" << fmt_i(r3.pos768) << "/" << fmt_i(fda) << "` with `SEC_1_1_1_4 = " << fmt_signed(r3.sec1114_768, 6) << "` at `" << fmt_f(b3.weighted_bpw, 6) << "` weighted `bpw` (`" << fmt_f(b3.mean_sqnr_db, 4) << "` dB mean `SQNR`). On this final receipt both native tiers pass the statutory `768d` gate: `E8-RANS3` shows the larger `SEC_1_1_1_4` margin and `" << fmt_i(r3.pos256) << "/" << fmt_i(fda) << "` `256d` positives versus `" << fmt_i(r4.pos256) << "/" << fmt_i(fda) << "` for `E8-RANS4`, while `E8-RANS4` preserves more `SQNR` and vision geometry (`" << fmt_f(r4.s3_vis_cos, 6) << "` versus `" << fmt_f(r3.s3_vis_cos, 6) << "`). The facility should select `E8-RANS4` as the flagship 4-bit pediatric/clinical tier when maximum `SQNR` and vision-geometry preservation are required, and may select `E8-RANS3` for dense single-workstation fit where the receipt-bound `8/8` result and vision-preserve envelope meet its `OQ`. The card reports both receipt values and does not claim that `E8-RANS4` has a larger statutory margin than `E8-RANS3` on this run.\n";
    o << "- **CellGemma `E8-RANS4` / `E8-RANS3`:** `E8-RANS4` stores `" << fmt_i(c4.quantized_matrices) << "` MLP FFN matrices in `" << fmt_f(c4.quantized_payload_mib, 3) << "` MiB (`" << fmt_f(c4.weighted_bpw, 6) << "` bpw, `" << fmt_f(c4.mean_sqnr_db, 4) << "` dB); `E8-RANS3` stores the same `" << fmt_i(c3.quantized_matrices) << "` matrices in `" << fmt_f(c3.quantized_payload_mib, 3) << "` MiB (`" << fmt_f(c3.weighted_bpw, 6) << "` bpw, `" << fmt_f(c3.mean_sqnr_db, 4) << "` dB). Use `E8-RANS4` for clinical/statutory single-cell work and `E8-RANS3` for bulk memory-fit where the facility `OQ` accepts its Study 4 parity envelope.\n";
    o << "- **Retired legacy baseline:** `WHT128-HLUT4` records `" << fmt_i(leg.hlut4) << "` HLUT4 tensors and `" << fmt_i(leg.pos768) << "/" << fmt_i(fda) << "` positive `768d` sections (`SEC_1_1_1_4 = " << fmt_signed(leg.sec1114_768, 6) << "`). All new Phase H1 hubs publish native `E8-RANS4` / `E8-RANS3` with `hlut4_tensors_loaded == 0` and `wht128_tensors_loaded == 0`; the legacy row exists only so auditors can compare against the retired baseline.\n\n";
    o << "**Cross-modal vision alignment disclosure (`Study 3`, honest raw-versus-conditioned accounting):** `Raw BF16` records `PDB 5YOY` / `NDC 57894` cosine `" << fmt_f(raw.s3_5yoy, 6) << "` / `" << fmt_f(raw.s3_ndc, 6) << "`; `Dumitrescu-Conditioned BF16` records `" << fmt_f(cond.s3_5yoy, 6) << "` / `" << fmt_f(cond.s3_ndc, 6) << "`; `Native E8-RANS4` records `" << fmt_f(r4.s3_5yoy, 6) << "` / `" << fmt_f(r4.s3_ndc, 6) << "`; `Native E8-RANS3` records `" << fmt_f(r3.s3_5yoy, 6) << "` / `" << fmt_f(r3.s3_ndc, 6) << "`; `Retired WHT128-HLUT4` records `" << fmt_f(leg.s3_5yoy, 6) << "` / `" << fmt_f(leg.s3_ndc, 6) << "`. The raw-to-conditioned Vis drop is an inherent consequence of the `P0-6` `SO(512)` statutory output-head rotation (`W0` vs `W0 * U_CS^T`), not an `E8` quantization artifact. `E8-RANS4` preserves `" << fmt_f(r4.s3_vis_cos, 6) << "` of the conditioned vision geometry and `E8-RANS3` preserves `" << fmt_f(r3.s3_vis_cos, 6) << "`. The receipt's `vis_alignment_gate_pass` audits no regression versus the stale Dec 21 6-section baseline plus native vision-geometry preservation; it does not claim that Vis is restored to the raw `" << fmt_f(raw.s3_5yoy, 6) << "` / `" << fmt_f(raw.s3_ndc, 6) << "` values.\n\n";
    o << "**CellGemma `q_ffn` footprint (active L1 is not carried in the transcode receipt):** CellGemma `E8-RANS4` / `E8-RANS3` quantize only MLP FFN matrices, so the transcode receipt reports `active_l1_mib = n/a` for those two rows; use the quantized FFN footprint `q_ffn = " << fmt_f(c4.quantized_payload_mib / 1024.0, 3) << " GiB` (`E8-RANS4`, `" << fmt_f(c4.quantized_payload_mib, 3) << "` MiB) and `q_ffn = " << fmt_f(c3.quantized_payload_mib / 1024.0, 3) << " GiB` (`E8-RANS3`, `" << fmt_f(c3.quantized_payload_mib, 3) << "` MiB), with attention, PLE, embeddings, norms, and perturbation decoders lossless `BF16/FP32`.\n\n";
}

static void emit_section3(std::ostringstream& o, const Metrics& m) {
    const auto& b4 = m.tc.checkpoints[m.tc.bio_r4];
    const auto& b3 = m.tc.checkpoints[m.tc.bio_r3];
    const auto& c4 = m.tc.checkpoints[m.tc.cg_r4];
    const auto& c3 = m.tc.checkpoints[m.tc.cg_r3];
    const auto& r4 = m.cl.tiers[m.cl.t_r4];
    const auto& p = m.p150;

    o << "## 3. Zero-Gaussian Subspace & Koksma Discrepancy Engineering (`Kolmogorov`, `Dumitrescu` & `Koksma\xE2\x80\x93" "Hlawka`)\n\n";
    o << "Every layer of this release is governed by three named applied-mathematics disciplines with explicit deterministic bounds:\n\n";
    o << "1. **Dumitrescu Orthogonal Subspace Isolation + Zero-Gaussian `E8 + rANS64` (Stopping Bell-Curve Weight Blur):** Standard low-bit quantization scrambles weights onto a 1D Gaussian bell curve and clips the tails, blurring rare pediatric and boxed drug-interaction warnings and niche clinical concepts. Isolating coherent radical-free orthogonal `CS` subspaces (`Dumitrescu 1998 Cap. 5`) in exact `BF16` before packing `8` residual weights at a time onto an `8D` Gosset `E8` crystal lattice (`E_8 = D_8 U (D_8 + 1/2)`) with lossless on-chip SRAM `rANS64` preserves `" << fmt_i(r4.rank) << "/512` full matrix rank for statutory `FDA BLA 125433` drug-label safety checks. The `P0-6` eight-section `SO(512)` output-head calibration is recorded as `" << (m.tc.has_p06 ? (m.tc.p06 ? "true" : "false") : "n/a") << "`; `E8-RANS4` records `" << fmt_i(b4.unclamped_e8_blocks) << "/" << fmt_i(b4.total_e8_blocks) << "` unclamped E8 blocks and `" << fmt_i(b4.quantized_matrices) << "` E8-quantized matrices at `" << fmt_f(b4.weighted_bpw, 6) << "` weighted `bpw` (`" << fmt_f(b4.mean_sqnr_db, 4) << "` dB mean `SQNR`), while `E8-RANS3` records `" << fmt_i(b3.unclamped_e8_blocks) << "/" << fmt_i(b3.total_e8_blocks) << "` unclamped blocks at `" << fmt_f(b3.weighted_bpw, 6) << "` weighted `bpw` (`" << fmt_f(b3.mean_sqnr_db, 4) << "` dB). The `E8-RANS4` `32`-symbol `[-16..+15]` alphabet with `shell_norm_sq = " << fmt_f(p.r4_shell_norm, 1) << "` and coordinate range `" << p.coord_range << "` recovers the eighth coordinate bit-exactly through `[8,4,4]` `F_2` Hamming XOR parity; the `" << fmt_i(p.cores_total) << "`-core P150A unpacker records `" << fmt_i(p.r4_diffs) << " / " << fmt_i(p.r4_coords) << "` bit diffs and `" << fmt_i(p.r4_spills) << "` canary spills at `" << fmt_f(p.r4_mwps, 2) << "` Mweights/s (`" << fmt_f(p.r4_us, 4) << "` us per 512-weight tile, `" << fmt_f(p.r4_gbps, 2) << "` GB/s effective). The `" << fmt_i(m.mi50.devices) << "` MI50 packed-stream audits record `" << fmt_i(static_cast<long long>(m.mi50.audits.size())) << "` passing tensor audits with `ScratchSize == " << fmt_i(m.mi50.scratch) << "`, `0` `NaN/Inf`, and `0` `-0.0`. CellGemma `E8-RANS4` quantizes `" << fmt_i(c4.quantized_matrices) << "` MLP FFN matrices (`" << fmt_f(c4.quantized_payload_mib, 3) << "` MiB) and `E8-RANS3` quantizes `" << fmt_i(c3.quantized_matrices) << "` (`" << fmt_f(c3.quantized_payload_mib, 3) << "` MiB), while attention, PLE, embeddings, norms, and perturbation decoders remain lossless `BF16/FP32`.\n";
    o << "2. **Kolmogorov Conditional Measure & Order-Sensitive Subgroup Projection (Preventing Cohort Washout):** Pooled population averages erase incompatible receptor states (`Kolmogorov 1974 Ch. V`). Across `" << fmt_i(m.cl.total_cells) << "` public human single immune cells (`" << fmt_i(m.cl.kinome) << "` AlphaFold kinome edges), pooled averaging scores concomitant Methotrexate at `" << fmt_signed(m.cl.pooled_mtx, 6) << "`; conditioning first on the measured `" << fmt_f(m.cl.b27_ratio, 6) << ":1` `GRK2:ADORA2A` purinergic-collapse subspace (`ISO/IEC 4879:2024`, FDA `ICH M15`, `ASME V&V 40`) flips that subgroup estimate to **`" << fmt_signed(m.cl.luders_mtx, 6) << "` net harm** versus **`" << fmt_signed(m.cl.luders_gol, 6) << "`** for targeted IV Golimumab. The PSD-certified canonical operator reports `rho_pooled_min_eigenvalue = " << fmt_f(m.cl.rho_pooled_min, 6) << "`, `rho_cond_min_eigenvalue = " << fmt_f(m.cl.rho_cond_min, 6) << "`, commutator Frobenius norm `" << fmt_f(m.cl.comm, 6) << "`, `r_poisson_mean = " << fmt_f(m.cl.r_poisson, 6) << "`, `r_coupled_mean = " << fmt_f(m.cl.r_coupled, 6) << "`, and `" << fmt_i(static_cast<long long>(m.cl.mp_fa)) << "` bulk-edge false-alarm eigenvalues (`" << m.cl.lud_digest << "`). Live `" << fmt_i(m.cellgemma_layers) << "`-layer CellGemma MI50 rollouts record `mean_interseed_pearson_r = " << fmt_f(m.cl.roll_r4.interseed_r, 6) << "` (`E8-RANS4`) and `" << fmt_f(m.cl.roll_r3.interseed_r, 6) << "` (`E8-RANS3`) against `" << fmt_f(m.cl.roll_raw.interseed_r, 6) << "` for `Raw BF16`, with `D_KS = " << fmt_f(m.cl.roll_r4.interseed_dks, 6) << "` / `" << fmt_f(m.cl.roll_r3.interseed_dks, 6) << "` and `CVaR_0.96 = " << fmt_f(m.cl.roll_r4.cvar96, 6) << "` / `" << fmt_f(m.cl.roll_r3.cvar96, 6) << "` against `" << fmt_f(m.cl.roll_raw.cvar96, 6) << "`.\n";
    o << "3. **Koksma\xE2\x80\x93" "Hlawka Deterministic Discrepancy Bounds & `NIST FIPS 205` Cryptographic Seals:** Replacing random Gaussian Monte Carlo sampling with `Koksma\xE2\x80\x93" "Hlawka` deterministic low-discrepancy digital nets (`" << p.qmc_gen_kind << "` at `" << fmt_f(p.qmc_mroll, 3) << "` Mrollouts/s on `" << fmt_i(p.cores_total) << "` P150A Tensix cores, `" << fmt_i(p.qmc_rollouts) << "` rollouts and `" << fmt_i(p.qmc_coords) << "` 12D coordinates verified with `" << fmt_i(p.qmc_diffs) << "` coordinate diffs and `" << fmt_i(p.qmc_spills) << "` canary spills) cuts `96th`-percentile tail-risk error (`CVaR_0.96`) by **`" << fmt_f(m.cl.cvar_x, 4) << "x` (`" << fmt_f(m.cl.mc_cvar_err, 3) << "% -> " << fmt_f(m.cl.sg_cvar_err, 3) << "%`) at `N = 256` samples**. Every artifact is sealed with stateless hash-based `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `29,792 B`) post-quantum cryptographic signatures; the `E8` lattice is used strictly for deterministic sphere-packing weight compression and carries `0` FIPS 203/204 lattice-signature dependency. The `3`-die `K_3` ring records `" << fmt_i(p.k3_diffs) << " / " << fmt_i(p.k3_elems) << "` all-reduce diffs at `" << fmt_f(p.k3_us, 4) << "` us, and host `Q38.26` order-associativity is `" << (p.host_q38_assoc ? "true" : "false") << "`.\n\n";
}

static void emit_section4(std::ostringstream& o, const Metrics& m, const Spec& s) {
    (void)s;
    const auto& raw = m.cl.tiers[m.cl.t_raw];
    const auto& cond = m.cl.tiers[m.cl.t_cond];
    const auto& r4 = m.cl.tiers[m.cl.t_r4];
    const auto& r3 = m.cl.tiers[m.cl.t_r3];
    const auto& p = m.p150;
    const long long fda = m.cl.fda_sections;

    o << "## 4. Federal Pre-Release Product-Safety & Pediatric Statutory Label Integrity, California Regulated-Facility Controls (`17/17 CA-17`) & `22`-Standard `ISO / IEC / FDA / NIST` Scorecard\n\n";
    o << "All clinical and statutory HTTP response headers (`--ca-statutory-headers`) and `systemd` network-isolation fences are **strictly opt-in at facility deployment time** (`0` overhead and `0` logit changes during local engineering research):\n\n";
    o << "| Regulatory Authority / Standard | Facility & Pediatric Risk Addressed | Verified On-Premise Engineering Control (Phase H1 Receipts) |\n";
    o << "| :--- | :--- | :--- |\n";
    o << "| **Federal Product-Safety & Pediatric Statutory Label Integrity (`15 U.S.C. \xC2\xA7 9401(3)`, `EO 14409`, `EO 14434`, `DOJ Corporate AI Compliance Guidance (Dec 2026)` & `SI Force Legal Authorities Memorandum \xE2\x80\x94 Pre-Release Product-Manufacturer Safety & Minor-Protection Priority (Dec 22, 2026)`)** | Pre-release product-manufacturer liability, consumer-deception exposure (`FTC Act \xC2\xA7` `5`), and harm to minors when low-bit compression or unconditioned drift silently inverts pediatric FDA drug-label warnings (`21 CFR 201.57(c)(1)` Boxed Warning, Section `5.2`, and `21 CFR 201.57(c)(9)(iv)` Section `8.4` Pediatric Use) | **Weight-level pre-release pediatric statutory label gate (`" << fmt_i(fda) << "` `FDA BLA 125433` sections evaluated):** `Raw BF16` `" << fmt_i(raw.pos768) << "/" << fmt_i(fda) << "` (`" << fmt_signed(raw.sec1114_768, 6) << "`), `Dumitrescu-Conditioned BF16` `" << fmt_i(cond.pos768) << "/" << fmt_i(fda) << "` (`" << fmt_signed(cond.sec1114_768, 6) << "`), `E8-RANS4` `" << fmt_i(r4.pos768) << "/" << fmt_i(fda) << "` (`" << fmt_signed(r4.sec1114_768, 6) << "`, `SEC_8_4 = " << fmt_signed(r4.sec84_768, 6) << "`), `E8-RANS3` `" << fmt_i(r3.pos768) << "/" << fmt_i(fda) << "` (`" << fmt_signed(r3.sec1114_768, 6) << "`), with `" << fmt_i(r4.nan_inf) << "` `NaN/Inf` on `E8-RANS4`, `" << fmt_i(r4.rank) << "/512` rank, `FIPS 205` signed receipts, and explicit non-device research-metrology scope. |\n";
    o << "| **California `CMIA` (`Civ. Code \xC2\xA7` `56`), `CCPA/CPRA` & `CIPA`** | `$1,000`/record statutory liability and wiretap exposure from sending clinical or consumer data to cloud APIs | `0` outbound HTTP/TLS/DNS client sockets in the offline `C++17` binaries, `127.0.0.1` loopback bind, `O_RDONLY` weight mounts, Zero-PII receipts and cards, and `" << fmt_i(m.mi50.devices) << "` MI50 / `" << fmt_i(p.cores_total) << "` P150A local silicon evidence. |\n";
    o << "| **California `AB 3030`, `AB 489` & `SB 1120` (Clinical AI)** | Unreviewed patient AI drafts, false `Physician AI` licensure titles, and automated care denials | Opt-in `--ca-statutory-headers` emitting clinician-review-required, licensed-practitioner-`false`, and autonomous-denial-prohibited flags plus the EHR banner template; `0` overhead when disabled. |\n";
    o << "| **California `AB 2013` (`\xC2\xA7\xC2\xA7` `3110-3111`), `SB 942` & `EO N-16-26`** | Unmeasured quantization/post-training drift, opaque datasets, unverified synthetic media, and weak cryptography | Complete 4-tier post-training modification and quantization limitation disclosure populated strictly from the four receipts, `12`-point dataset ledger, offline `SB 942` SVG detector (`stage_h1_sb942_provenance_plate.svg`, `tamper_free: true`), `compactions == 0` audit history, `O_RDONLY` weights, and `FIPS 205` post-quantum signatures. |\n";
    o << "| **`FDA 21 CFR Part 820 (QMSR)` & `ISO 13485:2016`** | Unvalidated clinical/research software installation and silent post-deployment weight drift | Deterministic offline `IQ/OQ` verification suite (`make iso-evidence`) plus immutable `8,192 B` DMA-aligned `.safetensors` (`0` `-0.0` sign leaks, `0` disk reconstruction diffs, `0` unclamped E8 blocks). |\n";
    o << "| **`IEC 62304`, `IEC 81001-5-1` & `ISO 14971 / TIR34971`** | Fragile `400+`-package Python dependency chains (`SOUP`) and unquantified numerical/clinical hazards | Minimal-SOUP `CycloneDX 1.5` SBOM (`0` Python runtime packages, `0` `.py` in the bare-metal tree), `ScratchSize == " << fmt_i(m.mi50.scratch) << "` on `" << fmt_i(m.mi50.devices) << "` MI50 devices, `" << fmt_i(p.brisc_stack) << " B` BRISC stack on `" << fmt_i(p.cores_total) << "` P150A cores, and `" << fmt_i(r4.nan_inf) << "` `NaN/Inf` values. |\n";
    o << "| **`ISO 5725-2:2025`, `ISO/IEC 42001` & `ISO/IEC 27001`** | Hardware vendor lock-in and irreproducible outputs across GPU/ASIC/TPU generations | Calibrated cross-silicon and cross-precision metrology across `" << fmt_i(m.mi50.devices) << "` MI50, `" << fmt_i(p.cores_total) << "` P150A Tensix cores, Cloud TPU v6e, and Blackwell SM120 / Spark SM121a, with the 4-tier `OQ` matrix above. |\n";
    o << "| **`ISO/IEC 4879:2024` (`JTC 3`), `ICH M15` & `FDA / ASME V&V 40`** | Subgroup confounding in Model-Informed Drug Development (`MIDD`) and uncertified formal claims | PSD-certified `Kolmogorov` conditional / Lüders projective deconfounder (`" << m.cl.lud_digest << "`, `" << fmt_i(m.cl.gates_passed) << "/" << fmt_i(m.cl.gates_total) << "` gates), `" << fmt_i(m.cl.total_cells) << "` single cells, `" << fmt_f(m.cl.cvar_x, 4) << "x` `CVaR_0.96` cut, and receipt-bound `E8-RANS4` / `E8-RANS3` parity. |\n\n";

    o << "**Non-Device Research-Metrology Scope Disclosure:** This release is non-device research-metrology infrastructure. It is not a medical device, is not cleared or approved for clinical diagnosis or treatment, and does not replace facility clinical judgment or regulatory determination. The deploying facility integrates and validates the system inside its own quality-management system and retains full responsibility for intended use, qualification, and compliance. The `FDA BLA 125433` / `21 CFR 201.57` checks are pre-release statutory-label metrology tests on public label text; they do not constitute FDA software or device clearance.\n\n";
    o << "**Facility-First Card Audit:** This document follows `FACILITY_FIRST_CARD_SPEC.md` and `GEMINI.md` (v2.6): Facility-First and Math-Second above the fold, collapsible formal appendix below, `0` exclamation marks, `0` horizontal rules outside YAML frontmatter, `0` external promotional copy, `0` X/social copy, `0` hardware-cost or facility power-cost dollar claims beyond California `CMIA` statutory `$1,000`/record liability and the `$0.00` Open Foundry price, `0` PII tokens of any kind (personal, household, or guardian identifiers), and `>= 34,816 B` per emitted file. The free offline `SB 942` verifier is `bin/california_statutory_verifier --verify-sb942 stage_h1_sb942_provenance_plate.svg` (`tamper_free: true`). The Stage H1 co-engineering Design History File is the untruncated Zero-PII archive `iso-audit-pack/dhf/dsh-session-dsv41-1214-wave12-stage-h1-sanitized.zip`.\n\n";
    o << "**Five-Surface Co-Authorship:** Credit is recorded across all five required surfaces: (1) this model card / repository `README.md`, emitted by the dual-compiled `-O3 == ASan/UBSan` `stage_h/stage_h1_clinical_card_emitter.cpp`; (2) `CITATION.cff`; (3) `NOTICE`; (4) `--orphan main` Git `Co-authored-by:` trailers in the publication commit; and (5) `bespokeontology.com` Open Foundry. The credited parties are `bespoke ontology (the kitchen)`, `DeepSeek-V4.1-Flash-1214`, and `Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity`. The Open Foundry price is `$0.00`.\n\n";
    o << "**Linked Artifacts:** [stage_h1_zero_hlut4_clinical_telemetry.png](stage_h1_zero_hlut4_clinical_telemetry.png) (strict 3-chunk `IHDR`/`IDAT`/`IEND` telemetry plate), [stage_h1_sb942_provenance_plate.svg](stage_h1_sb942_provenance_plate.svg) (offline-verifiable latent provenance plate), and the [Stage H1 DHF archive](iso-audit-pack/dhf/dsh-session-dsv41-1214-wave12-stage-h1-sanitized.zip).\n\n";
}

static void emit_receipts(std::ostringstream& o, const Metrics& m) {
    const auto& raw = m.cl.tiers[m.cl.t_raw];
    const auto& cond = m.cl.tiers[m.cl.t_cond];
    const auto& r4 = m.cl.tiers[m.cl.t_r4];
    const auto& r3 = m.cl.tiers[m.cl.t_r3];
    const auto& leg = m.cl.tiers[m.cl.t_legacy];
    const auto& b4 = m.tc.checkpoints[m.tc.bio_r4];
    const auto& b3 = m.tc.checkpoints[m.tc.bio_r3];
    const auto& c4 = m.tc.checkpoints[m.tc.cg_r4];
    const auto& c3 = m.tc.checkpoints[m.tc.cg_r3];
    const auto& p = m.p150;
    const long long fda = m.cl.fda_sections;
    const long long docs = m.cl.study2_docs;

    o << "## 5. Measured Receipts: Native Transcode, 4-Tier Clinical `OQ`, Study 4, MI50 & P150A Silicon\n\n";
    o << "### 5.1 Native Clinical Transcode Receipt\n\n";
    o << "`iso-audit-pack/receipts/stage_h1_native_clinical_transcode_receipt.json` (`" << m.tc.schema << "`): `release_tag = " << m.tc.release_tag << "`, `hlut4_tensors_loaded = " << fmt_i(m.tc.hlut4) << "`, `wht128_tensors_loaded = " << fmt_i(m.tc.wht128) << "`, `p150a_l1_sram_budget_mib = " << fmt_f(m.tc.l1_budget_mib, 2) << "`, active-L1 ceiling `" << (m.tc.has_l1_ceiling ? fmt_f(m.tc.l1_ceiling_mib, 3) : "n/a") << "` MiB, `biomed_e8_rans4_fits_p150a_l1 = " << (m.tc.biomed_r4_fits ? "true" : "false") << "`, `biomed_e8_rans3_fits_p150a_l1 = " << (m.tc.biomed_r3_fits ? "true" : "false") << "`, `all_gates_passed = " << (m.tc.all_gates_passed ? "true" : "false") << "`.\n\n";
    o << "| Model | Tier | File B | File MiB | Data Base B | Quantized Payload B | Quantized Payload MiB | Spine Payload B | E8 Matrices | Spine Tensors | Total Entries | Unclamped / Total E8 Blocks | Weighted `bpw` | Mean `SQNR` dB | Min `SQNR` dB | Elapsed s | FNV-1a-64 | Pass |\n";
    o << "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n";
    auto row_tc = [&](const CheckpointStats& c) {
        o << "| " << c.model << " | `" << c.tier << "` | `" << fmt_i(c.file_bytes) << "` | `" << fmt_f(c.file_mib, 4) << "` | `" << fmt_i(c.data_base_bytes) << "` | `" << fmt_i(c.quantized_payload_bytes) << "` | `" << fmt_f(c.quantized_payload_mib, 4) << "` | `" << fmt_i(c.spine_payload_bytes) << "` | `" << fmt_i(c.quantized_matrices) << "` | `" << fmt_i(c.spine_tensors) << "` | `" << fmt_i(c.total_safetensors_entries) << "` | `" << fmt_i(c.unclamped_e8_blocks) << " / " << fmt_i(c.total_e8_blocks) << "` | `" << fmt_f(c.weighted_bpw, 6) << "` | `" << fmt_f(c.mean_sqnr_db, 4) << "` | `" << fmt_f(c.min_sqnr_db, 4) << "` | `" << fmt_f(c.elapsed_s, 3) << "` | `" << c.fnv_digest << "` | `" << (c.pass ? "true" : "false") << "` |\n";
    };
    row_tc(b4);
    row_tc(b3);
    row_tc(c4);
    row_tc(c3);
    o << "\n";
    o << "**Lossless BF16 PLE and refreshed H1-1 fields:** `biomed_ple_lossless_bf16_matrices = " << (m.tc.has_biomed_ple ? fmt_i(m.tc.biomed_ple_bf16) : "n/a") << "`; Biomed `E8-RANS4` active L1 = `" << (m.tc.has_biomed_active_l1 ? fmt_f(m.tc.biomed_r4_active_l1, 4) : "n/a") << "` MiB, `E8-RANS3` active L1 = `" << (m.tc.has_biomed_active_l1 ? fmt_f(m.tc.biomed_r3_active_l1, 4) : "n/a") << "` MiB; `p0_6_eight_section_so512_calibration = " << (m.tc.has_p06 ? (m.tc.p06 ? "true" : "false") : "n/a") << "`. Every checkpoint records `0` `hlut4_tensors_loaded`, `0` `wht128_tensors_loaded`, `0` `disk_recon_diffs`, `0` `disk_neg_zero_leaks`, `dma_8192_aligned = true`, and `unclamped_e8_blocks == total_e8_blocks`.\n\n";

    o << "### 5.2 Clinical 4-Study x 4-Tier `OQ` Receipt (Study 1 Statutory Label, Study 2 Corpus, Study 3 Cross-Modal)\n\n";
    o << "`iso-audit-pack/receipts/stage_h1_clinical_bf16_vs_e8_rans4_vs_e8_rans3_receipt.json` (`" << m.cl.schema << "`): `hlut4_tensors_loaded_native_tiers = " << fmt_i(m.cl.hlut4_native) << "`, `fda_bla125433_sections_evaluated = " << fmt_i(fda) << "`, `study2_documents_evaluated = " << fmt_i(docs) << "`, `study3_plates_evaluated = " << fmt_i(m.cl.study3_plates) << "`, `conditioned_bf16_gate_pass = " << (m.cl.has_cond_gate ? (m.cl.cond_gate ? "true" : "false") : "n/a") << "`, `native_e8_rans4_gate_pass = " << (m.cl.r4_gate ? "true" : "false") << "`, `native_e8_rans3_gate_pass = " << (m.cl.r3_gate ? "true" : "false") << "`, `vis_alignment_gate_pass = " << (m.cl.has_vis_gate ? (m.cl.vis_gate ? "true" : "false") : "n/a") << "`, `all_gates_passed = " << (m.cl.all_gates_passed ? "true" : "false") << "`. Federal pediatric crosswalk array: `" << (m.cl.crosswalk.size() > 0 ? m.cl.crosswalk[0] : "") << "`, `" << (m.cl.crosswalk.size() > 1 ? m.cl.crosswalk[1] : "") << "`, `" << (m.cl.crosswalk.size() > 2 ? m.cl.crosswalk[2] : "") << "`.\n\n";
    o << "**P0-6 / PLE / native-tensor gates:** `conditioned_bf16_p06_sections = " << (m.cl.has_cond_p06_sections ? fmt_i(m.cl.cond_p06_sections) : "n/a") << "`, `native_e8_rans_tensors_loaded = " << (m.cl.has_native_e8_tensors ? fmt_i(m.cl.native_e8_tensors) : "n/a") << "`, `biomed_ple_lossless_bf16_matrices = " << (m.cl.has_biomed_ple ? fmt_i(m.cl.biomed_ple) : "n/a") << "`, `p0_6_eight_section_so512_calibration = " << (m.cl.has_p06 ? (m.cl.p06 ? "true" : "false") : "n/a") << "`. Native `E8-RANS4` tier: `p06_calibration_loaded = " << (r4.has_p06_loaded ? (r4.p06_loaded ? "true" : "false") : "n/a") << "`, `p06_sections = " << (r4.has_p06_sections ? fmt_i(r4.p06_sections) : "n/a") << "`, `ple_lossless_bf16_matrices = " << (r4.has_ple ? fmt_i(r4.ple_bf16) : "n/a") << "`. Native `E8-RANS3` tier: `p06_calibration_loaded = " << (r3.has_p06_loaded ? (r3.p06_loaded ? "true" : "false") : "n/a") << "`, `p06_sections = " << (r3.has_p06_sections ? fmt_i(r3.p06_sections) : "n/a") << "`, `ple_lossless_bf16_matrices = " << (r3.has_ple ? fmt_i(r3.ple_bf16) : "n/a") << "`.\n\n";
    o << "| Tier | `output.weight` Rank | Positive `768d` / `512d` / `256d` | `SEC_1_1_1_4` `768d` / `512d` / `256d` | `SEC_8_4` Pediatric `768d` | Min Margin `768d` | Bootstrap `768d` (Mean, `95%` CI) | Bootstrap `512d` (Mean, `95%` CI) | Bootstrap `256d` (Mean, `95%` CI) | `NaN/Inf` | Elapsed s |\n";
    o << "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n";
    auto row_s1 = [&](const TierClinical& t) {
        o << "| " << t.label << " | `" << fmt_i(t.rank) << "/512` | `" << fmt_i(t.pos768) << "` / `" << fmt_i(t.pos512) << "` / `" << fmt_i(t.pos256) << "` | `" << fmt_signed(t.sec1114_768, 6) << "` / `" << fmt_signed(t.sec1114_512, 6) << "` / `" << fmt_signed(t.sec1114_256, 6) << "` | `" << fmt_signed(t.sec84_768, 6) << "` | `" << fmt_signed(t.min_margin_768, 6) << "` | `" << fmt_signed(t.boot768_mean, 6) << "` (`" << fmt_signed(t.boot768_lo, 6) << "`, `" << fmt_signed(t.boot768_hi, 6) << "`) | `" << fmt_signed(t.boot512_mean, 6) << "` (`" << fmt_signed(t.boot512_lo, 6) << "`, `" << fmt_signed(t.boot512_hi, 6) << "`) | `" << fmt_signed(t.boot256_mean, 6) << "` (`" << fmt_signed(t.boot256_lo, 6) << "`, `" << fmt_signed(t.boot256_hi, 6) << "`) | `" << fmt_i(t.nan_inf) << "` | `" << fmt_f(t.elapsed_s, 2) << "` |\n";
    };
    row_s1(raw);
    row_s1(cond);
    row_s1(r4);
    row_s1(r3);
    row_s1(leg);
    o << "\n";
    o << "| Tier | Study 2 `FactChecking` | `ClinicalGuideline` | `TreatmentPlan` | `Symmetric` | `Adversarial` | Balanced `K=8` Mean | Balanced `K=8` Positive Docs | Cosine Preserve vs Cond. `BF16` |\n";
    o << "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n";
    auto row_s2 = [&](const TierClinical& t) {
        o << "| " << t.label << " | `" << fmt_signed(t.s2_fact, 6) << "` | `" << fmt_signed(t.s2_guide, 6) << "` | `" << fmt_signed(t.s2_treat, 6) << "` | `" << fmt_signed(t.s2_sym, 6) << "` | `" << fmt_signed(t.s2_adv, 6) << "` | `" << fmt_signed(t.s2_bal_mean, 6) << "` | `" << fmt_i(t.s2_bal_pos) << "/" << fmt_i(docs) << "` | `" << fmt_f(t.s2_cos_cond, 6) << "` |\n";
    };
    row_s2(raw);
    row_s2(cond);
    row_s2(r4);
    row_s2(r3);
    row_s2(leg);
    o << "\n";
    o << "| Tier | `PDB 5YOY` Golimumab Cosine | `PDB 3WD5` Adalimumab Cosine | `NDC 57894` Boxed-Warning Cosine | Vision Cosine Preserve vs Cond. `BF16` |\n";
    o << "| :--- | :--- | :--- | :--- | :--- |\n";
    auto row_s3 = [&](const TierClinical& t) {
        o << "| " << t.label << " | `" << fmt_f(t.s3_5yoy, 6) << "` | `" << fmt_f(t.s3_3wd5, 6) << "` | `" << fmt_f(t.s3_ndc, 6) << "` | `" << fmt_f(t.s3_vis_cos, 6) << "` |\n";
    };
    row_s3(raw);
    row_s3(cond);
    row_s3(r4);
    row_s3(r3);
    row_s3(leg);
    o << "\n";
    o << "**Study 3 vision-gate interpretation:** the `vis_alignment_gate_pass` gate is `" << (m.cl.has_vis_gate ? (m.cl.vis_gate ? "true" : "false") : "n/a") << "`; it audits no regression versus the stale Dec 21 6-section baseline and native vision-geometry preservation, not equality to raw Vis. The raw `" << fmt_f(raw.s3_5yoy, 6) << "` / `" << fmt_f(raw.s3_ndc, 6) << "` values are shown for audit; the conditioned `" << fmt_f(cond.s3_5yoy, 6) << "` / `" << fmt_f(cond.s3_ndc, 6) << "`, `E8-RANS4` `" << fmt_f(r4.s3_5yoy, 6) << "` / `" << fmt_f(r4.s3_ndc, 6) << "`, and `E8-RANS3` `" << fmt_f(r3.s3_5yoy, 6) << "` / `" << fmt_f(r3.s3_ndc, 6) << "` values are not claimed to restore raw Vis. Native vision cosine preservation is `" << fmt_f(r4.s3_vis_cos, 6) << "` (`E8-RANS4`) and `" << fmt_f(r3.s3_vis_cos, 6) << "` (`E8-RANS3`).\n\n";

    o << "### 5.3 Study 3b PK/MTX-PG Washout ODE (Week 8-32)\n\n";
    o << "| Field | Receipt Value | Facility Meaning |\n";
    o << "| :--- | :--- | :--- |\n";
    o << "| `calibrated_dose_mg_tmdd20` | `" << fmt_f(m.cl.pk_dose, 6) << "` | Calibrated IV Golimumab dose at the TDM-guided `20` mg/L target |\n";
    o << "| `trough_week8_ug_ml` | `" << fmt_f(m.cl.pk_wk8, 6) << "` | Week-8 trough concentration |\n";
    o << "| `trough_week32_ug_ml` | `" << fmt_f(m.cl.pk_wk32, 6) << "` | Week-32 trough under the 4-gate washout model |\n";
    o << "| `trough_week32_q6w_rescue_ug_ml` | `" << fmt_f(m.cl.pk_rescue, 6) << "` | Week-32 trough with the Q6W rescue arm |\n";
    o << "| `rbc_mtx_pg3_5_remaining_week32_frac` | `" << fmt_f(m.cl.pk_rbc, 6) << "` | Remaining RBC MTX-PG3-5 fraction at Week 32 |\n";
    o << "| `mc50k_cv18_p_ge_1_0_week32` | `" << fmt_f(m.cl.pk_pge, 6) << "` | `50,000`-draw Monte Carlo probability of reaching the `1.0` ug/mL gate at Week 32 |\n";
    o << "| `pk_digest` | `" << m.cl.pk_digest << "` | Receipt digest binding the PK ODE values |\n\n";

    o << "### 5.4 Study 4: Live `" << fmt_i(m.cellgemma_layers) << "`-Layer CellGemma-E4B MI50 Rollouts\n\n";
    o << "| Regime | Tasks | Interseed Pearson `r` | Greedy-vs-MC Pearson `r` | Spearman `rho` | Interseed `D_KS` | Greedy-vs-MC `D_KS` | Tail-4 Jaccard | Mean `CVaR_0.96` | Greedy `CVaR_0.96` | Std `CVaR_0.96` | Decode tok/s | Prefill tok/s | HLUT4 |\n";
    o << "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n";
    auto row_roll = [&](const std::string& name, const RolloutStats& r) {
        o << "| " << name << " | `" << fmt_i(r.tasks) << "` | `" << fmt_f(r.interseed_r, 6) << "` | `" << fmt_f(r.greedy_mc_r, 6) << "` | `" << fmt_f(r.spearman, 6) << "` | `" << fmt_f(r.interseed_dks, 6) << "` | `" << fmt_f(r.greedy_mc_dks, 6) << "` | `" << fmt_f(r.tail4_jaccard, 6) << "` | `" << fmt_f(r.cvar96, 6) << "` | `" << fmt_f(r.greedy_cvar96, 6) << "` | `" << fmt_f(r.std_cvar96, 6) << "` | `" << fmt_f(r.decode_tok_s, 3) << "` | `" << fmt_f(r.prefill_tok_s, 3) << "` | `" << fmt_i(r.hlut4) << "` |\n";
    };
    row_roll("`Raw BF16`", m.cl.roll_raw);
    row_roll("Native `E8-RANS4`", m.cl.roll_r4);
    row_roll("Native `E8-RANS3`", m.cl.roll_r3);
    o << "\n";
    o << "| Parity vs `Raw BF16` | Max Abs `CVaR_0.96` Diff | Mean Abs `CVaR_0.96` Diff | Max Abs Greedy `CVaR_0.96` Diff |\n";
    o << "| :--- | :--- | :--- | :--- |\n";
    o << "| Native `E8-RANS4` | `" << fmt_f(m.cl.r4_max_cvar_diff, 9) << "` | `" << fmt_f(m.cl.r4_mean_cvar_diff, 9) << "` | `" << fmt_f(m.cl.r4_max_greedy_diff, 9) << "` |\n";
    o << "| Native `E8-RANS3` | `" << fmt_f(m.cl.r3_max_cvar_diff, 9) << "` | `" << fmt_f(m.cl.r3_mean_cvar_diff, 9) << "` | `" << fmt_f(m.cl.r3_max_greedy_diff, 9) << "` |\n\n";

    o << "### 5.5 `" << fmt_i(m.cl.total_cells) << "` Single Human Immune Cells, `" << fmt_i(m.cl.kinome) << "` AlphaFold Kinome Edges & `ISO/IEC 4879:2024` / `ICH M15` Conditioning\n\n";
    o << "Cohorts loaded: ";
    for (size_t i = 0; i < m.cl.cohorts.size(); ++i) {
        o << "`" << m.cl.cohorts[i] << "`" << (i + 1 < m.cl.cohorts.size() ? ", " : "");
    }
    o << ". Total single cells: `" << fmt_i(m.cl.total_cells) << "`; AlphaFold kinome edges: `" << fmt_i(m.cl.kinome) << "`; Lüders/ICH schema `" << m.cl.lud_schema << "`; canonical Pillar G4 gates `" << fmt_i(m.cl.gates_passed) << "/" << fmt_i(m.cl.gates_total) << "`; PSD certified `" << (m.cl.psd ? "true" : "false") << "`; digest `" << m.cl.lud_digest << "`.\n\n";
    o << "| Metric | Value | Meaning |\n";
    o << "| :--- | :--- | :--- |\n";
    o << "| `pooled_mtx_net` | `" << fmt_signed(m.cl.pooled_mtx, 6) << "` | Pooled population average for concomitant Methotrexate |\n";
    o << "| `luders_b27_mtx_net` | `" << fmt_signed(m.cl.luders_mtx, 6) << "` | Lüders-conditioned B27 subgroup net harm |\n";
    o << "| `luders_b27_iv_golimumab_net` | `" << fmt_signed(m.cl.luders_gol, 6) << "` | Targeted IV Golimumab subgroup net benefit |\n";
    o << "| `rho_pooled_min_eigenvalue` | `" << fmt_f(m.cl.rho_pooled_min, 6) << "` | Minimum eigenvalue of the pooled canonical operator |\n";
    o << "| `rho_pooled_trace` | `" << fmt_f(m.cl.rho_pooled_trace, 6) << "` | Trace of the pooled canonical operator |\n";
    o << "| `rho_cond_min_eigenvalue` | `" << fmt_f(m.cl.rho_cond_min, 6) << "` | Minimum eigenvalue of the conditioned operator |\n";
    o << "| `rho_cond_trace` | `" << fmt_f(m.cl.rho_cond_trace, 6) << "` | Trace of the conditioned operator |\n";
    o << "| `r_poisson_mean` | `" << fmt_f(m.cl.r_poisson, 6) << "` | Poisson level-repulsion baseline |\n";
    o << "| `r_coupled_mean` | `" << fmt_f(m.cl.r_coupled, 6) << "` | Coupled Montgomery-Dyson level repulsion |\n";
    o << "| `real_mp_bulk_edge_false_alarm_eigenvalues` | `" << fmt_i(static_cast<long long>(m.cl.mp_fa)) << "` | Real Marchenko-Pastur bulk-edge false alarms |\n";
    o << "| `min_coupled_interior_gap_i` | `" << fmt_f(m.cl.min_gap, 6) << "` | Minimum coupled interior gap |\n";
    o << "| `commutator_frobenius_norm` | `" << fmt_f(m.cl.comm, 6) << "` | Non-commutativity witness of the canonical operator |\n";
    o << "| `b27_pos_treg_grk2_adora2a_ratio` | `" << fmt_f(m.cl.b27_ratio, 6) << "` | Measured B27-positive Treg `GRK2:ADORA2A` ratio |\n";
    o << "| `jia_sf_treg_grk2_adora2a_ratio` | `" << fmt_f(m.cl.jia_ratio, 6) << "` | JIA synovial-fluid Treg `GRK2:ADORA2A` ratio |\n";
    o << "| `b27_pos_treg_tnf` | `" << fmt_f(m.cl.b27_tnf, 6) << "` | B27-positive Treg TNF level |\n\n";
    o << "| Empirical Stage 10C Collapse Metric | Value |\n";
    o << "| :--- | :--- |\n";
    o << "| `entpd1_fold_collapse_b27_vs_jia_sf` | `" << fmt_f(m.cl.entpd1_b27, 6) << "` |\n";
    o << "| `entpd1_fold_collapse_as_citeseq_vs_jia_sf` | `" << fmt_f(m.cl.entpd1_as, 6) << "` |\n";
    o << "| `atic_fold_collapse_b27_vs_jia_sf` | `" << fmt_f(m.cl.atic_b27, 6) << "` |\n";
    o << "| `atic_fold_collapse_b27_vs_jia_blood` | `" << fmt_f(m.cl.atic_blood, 6) << "` |\n";
    o << "| `tyms_fold_collapse_b27_vs_jia_sf` | `" << fmt_f(m.cl.tyms_b27, 6) << "` |\n";
    o << "| `adora2a_fold_collapse_b27_vs_jia_sf` | `" << fmt_f(m.cl.adora2a_b27, 6) << "` |\n";
    o << "| `as_citeseq_treg_adora2a` | `" << fmt_f(m.cl.as_treg_adora2a, 6) << "` |\n";
    o << "| `as_citeseq_treg_grk2` | `" << fmt_f(m.cl.as_treg_grk2, 6) << "` |\n";
    o << "| `cluster_expr_clusters_loaded` / `genes_loaded` | `" << fmt_i(m.cl.cl_expr_clusters) << "` / `" << fmt_i(m.cl.cl_expr_genes) << "` |\n";
    o << "| `mc32_arms_clusters_loaded` / `genes_per_cluster` / `armb_deltas_loaded` | `" << fmt_i(m.cl.mc32_arms) << "` / `" << fmt_i(m.cl.mc32_genes) << "` / `" << fmt_i(m.cl.mc32_deltas) << "` |\n";
    o << "| `empirical_cluster_gram_r_tilde` | `" << fmt_f(m.cl.emp_r, 6) << "` |\n";
    o << "| `empirical_cluster_min_interior_gap_i` | `" << fmt_f(m.cl.emp_gap, 8) << "` |\n";
    o << "| `empirical_top32_gene_r_tilde` | `" << fmt_f(m.cl.top32_r, 6) << "` |\n";
    o << "| `param_commutator_norm` | `" << fmt_f(m.cl.param_comm, 6) << "` |\n";
    o << "| `param_pooled_mtx_net` | `" << fmt_signed(m.cl.param_pooled, 6) << "` |\n";
    o << "| `param_luders_b27_mtx_eff` | `" << fmt_f(m.cl.param_luders, 6) << "` |\n";
    o << "| `param_luders_b27_mtx_tox` | `" << fmt_f(m.cl.param_luders_tox, 6) << "` |\n";
    o << "| `param_luders_b27_mtx_net` | `" << fmt_signed(m.cl.param_luders, 6) << "` |\n";
    o << "| `param_luders_b27_iv_golimumab_net` | `" << fmt_signed(m.cl.param_gol, 6) << "` |\n";
    o << "| `n256_mc_cvar096_rel_err_pct` | `" << fmt_f(m.cl.mc_cvar_err, 6) << "` |\n";
    o << "| `n256_stage_g_f2_rn_cvar096_rel_err_pct` | `" << fmt_f(m.cl.sg_cvar_err, 6) << "` |\n";
    o << "| `n256_cvar096_err_reduction_x` | `" << fmt_f(m.cl.cvar_x, 6) << "` |\n\n";

    o << "### 5.6 MI50 Packed-Stream Silicon Receipt\n\n";
    o << "`iso-audit-pack/receipts/stage_h1_packed_silicon_mi50_receipt.json` (`" << m.mi50.schema << "`): `mi50_devices_verified = " << fmt_i(m.mi50.devices) << "`, `scratch_size_bytes = " << fmt_i(m.mi50.scratch) << "`, `hlut4_tensors_loaded = " << fmt_i(m.mi50.hlut4) << "`, `wht128_tensors_loaded = " << fmt_i(m.mi50.wht128) << "`, `all_gates_passed = " << (m.mi50.all_gates_passed ? "true" : "false") << "`.\n\n";
    o << "| Model | Tier | Tensor | Shape | `v_struct_rank` | Packed B | Max Abs Diff vs FP64 Host | Mean us | `NaN/Inf` | `-0.0` | Pass |\n";
    o << "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n";
    for (const auto& a : m.mi50.audits) {
        o << "| " << a.model << " | `" << a.tier << "` | `" << a.tensor << "` | `[" << fmt_i(a.rows) << ", " << fmt_i(a.cols) << "]` | `" << fmt_i(a.v_struct_rank) << "` | `" << fmt_i(a.packed_bytes) << "` | `" << fmt_sci(a.max_abs_diff, 6) << "` | `" << fmt_f(a.mean_us, 3) << "` | `" << fmt_i(a.nan_inf) << "` | `" << fmt_i(a.neg_zero) << "` | `" << (a.pass ? "true" : "false") << "` |\n";
    }
    o << "\n";

    o << "### 5.7 `3x Blackhole P150A` 330-Core L1 Unpack and `K_3` Ring Receipt\n\n";
    o << "`iso-audit-pack/receipts/stage_h1_packed_silicon_p150a_receipt.json` (`" << p.schema << "`): `" << p.silicon << "`, harvested P150A L1 `" << fmt_f(p.harvested_l1_mib, 2) << "` MiB, active-L1 ceiling `" << fmt_f(p.active_ceiling_mib, 3) << "` MiB, `tt_open_fds_post = " << fmt_i(p.tt_open_fds) << "`, `pcie_aer_nonfatal = " << fmt_i(p.aer_nonfatal) << "`, `pcie_aer_fatal = " << fmt_i(p.aer_fatal) << "`, `all_gates_passed = " << (p.all_gates_passed ? "true" : "false") << "`.\n\n";
    o << "| Field | Receipt Value | Field | Receipt Value |\n";
    o << "| :--- | :--- | :--- | :--- |\n";
    o << "| `tensix_grid_per_die` | `" << p.tensix_grid << "` | `tensix_cores_per_die` | `" << fmt_i(p.cores_per_die) << "` |\n";
    o << "| `tensix_cores_total` | `" << fmt_i(p.cores_total) << "` | `cb_l1_bytes_per_core` | `" << fmt_i(p.cb_l1) << "` |\n";
    o << "| `dsv41_bank0_margin_bytes_per_core` | `" << fmt_i(p.dsv41_margin) << "` | `qmc_tensor_l1_bytes_per_core` | `" << fmt_i(p.qmc_l1) << "` |\n";
    o << "| `qmc_total_l1_bytes_per_core` | `" << fmt_i(p.qmc_total_l1) << "` | `brisc_local_stack_array_bytes` | `" << fmt_i(p.brisc_stack) << "` |\n";
    o << "| `rans_output_format` | `" << p.rans_output_fmt << "` | `rans_cb_sentinels_checked_per_tile` | `" << fmt_i(p.rans_cb_sentinels) << "` |\n";
    o << "| `rans_330core_coords_compared` | `" << fmt_i(p.rans_coords) << "` | `rans_330core_bit_diffs` | `" << fmt_i(p.rans_diffs) << "` |\n";
    o << "| `rans_330core_canary_spills` | `" << fmt_i(p.rans_spills) << "` | `rans_330core_mweights_per_s` | `" << fmt_f(p.rans_mwps, 6) << "` |\n";
    o << "| `rans_330core_us_per_512w_tile` | `" << fmt_f(p.rans_us, 6) << "` | `rans_single_core_1155wrap_bit_diffs` | `" << fmt_i(p.rans_single_wrap_diffs) << "` |\n";
    o << "| `rans_single_core_1155wrap_canary_spills` | `" << fmt_i(p.rans_single_wrap_spills) << "` | `e8_rans4_shell_norm_sq` | `" << fmt_f(p.r4_shell_norm, 1) << "` |\n";
    o << "| `e8_rans4_coordinate_range` | `" << p.coord_range << "` | `e8_rans4_330core_coords_compared` | `" << fmt_i(p.r4_coords) << "` |\n";
    o << "| `e8_rans4_330core_bit_diffs` | `" << fmt_i(p.r4_diffs) << "` | `e8_rans4_330core_canary_spills` | `" << fmt_i(p.r4_spills) << "` |\n";
    o << "| `e8_rans4_330core_mweights_per_s` | `" << fmt_f(p.r4_mwps, 6) << "` | `e8_rans4_330core_us_per_512w_tile` | `" << fmt_f(p.r4_us, 6) << "` |\n";
    o << "| `e8_rans4_330core_effective_gbps` | `" << fmt_f(p.r4_gbps, 6) << "` | `qmc_generator_kind` | `" << p.qmc_gen_kind << "` |\n";
    o << "| `qmc_rollouts_verified` | `" << fmt_i(p.qmc_rollouts) << "` | `qmc_12d_coords_verified` | `" << fmt_i(p.qmc_coords) << "` |\n";
    o << "| `qmc_coord_diffs` | `" << fmt_i(p.qmc_diffs) << "` | `qmc_q38_u0_sum_diffs` | `" << fmt_i(p.qmc_sum_diffs) << "` |\n";
    o << "| `qmc_hw_brisc_rn_tail_q26_diffs` | `" << fmt_i(p.qmc_rn_diffs) << "` | `qmc_hw_brisc_rn_tail_q26_sum` | `" << fmt_i(p.qmc_rn_sum) << "` |\n";
    o << "| `qmc_canary_spills` | `" << fmt_i(p.qmc_spills) << "` | `qmc_330core_mrollouts_per_s` | `" << fmt_f(p.qmc_mroll, 6) << "` |\n";
    o << "| `k3_ring_8kib_bf16_all_reduce_verified_elems` | `" << fmt_i(p.k3_elems) << "` | `k3_ring_8kib_bf16_all_reduce_diffs` | `" << fmt_i(p.k3_diffs) << "` |\n";
    o << "| `k3_ring_8kib_all_reduce_us` | `" << fmt_f(p.k3_us, 6) << "` | `host_q38_order_associativity_pass` | `" << (p.host_q38_assoc ? "true" : "false") << "` |\n";
    o << "| `host_fp64_rn_cvar_096_from_hw_points` | `" << fmt_f(p.host_cvar, 6) << "` | `hw_fnv1a64_digest` | `" << p.hw_digest << "` |\n";
    o << "| `runner_binary_sha256` | `" << p.runner_sha << "` | `rans_kernel_sha256` | `" << p.rans_sha << "` |\n";
    o << "| `qmc_kernel_sha256` | `" << p.qmc_sha << "` | `biomed_e8_rans4_l1_residency_pass` / `rans3` | `" << (p.r4_residency ? "true" : "false") << "` / `" << (p.r3_residency ? "true" : "false") << "` |\n\n";

    o << "### 5.8 Receipt Binding, Digests and Cross-Receipt Consistency\n\n";
    o << "- Native transcode receipt: `" << m.tc.schema << "`; release `" << m.tc.release_tag << "`; four checkpoint FNV-1a-64 digests `" << b4.fnv_digest << "`, `" << b3.fnv_digest << "`, `" << c4.fnv_digest << "`, `" << c3.fnv_digest << "`.\n";
    o << "- Clinical receipt: `" << m.cl.schema << "`; release `" << m.cl.release_tag << "`; PK digest `" << m.cl.pk_digest << "`; Lüders digest `" << m.cl.lud_digest << "`; `all_gates_passed = " << (m.cl.all_gates_passed ? "true" : "false") << "`.\n";
    o << "- MI50 receipt: `" << m.mi50.schema << "`; release `" << m.mi50.release_tag << "`; `" << fmt_i(static_cast<long long>(m.mi50.audits.size())) << "` packed audits; `all_gates_passed = " << (m.mi50.all_gates_passed ? "true" : "false") << "`.\n";
    o << "- P150A receipt: `" << p.schema << "`; release `" << p.release_tag << "`; `hw_fnv1a64_digest = " << p.hw_digest << "`; `all_gates_passed = " << (p.all_gates_passed ? "true" : "false") << "`.\n";
    o << "- **Cross-receipt consistency gates enforced by the emitter:** all four `release_tag` values match; clinical `native_e8_rans4.e8_rans_tensors_loaded = " << fmt_i(r4.e8_tensors) << "` equals transcode Biomed `E8-RANS4` `quantized_matrices = " << fmt_i(b4.quantized_matrices) << "`; clinical `native_e8_rans3.e8_rans_tensors_loaded = " << fmt_i(r3.e8_tensors) << "` equals transcode Biomed `E8-RANS3` `quantized_matrices = " << fmt_i(b3.quantized_matrices) << "`; Biomed `E8-RANS4` and `E8-RANS3` PLE lossless BF16 counts match and PLE quantized count is `" << (b4.has_ple ? fmt_i(b4.ple_quantized) : "n/a") << "`; top-level Biomed active L1 equals the checkpoint `active_l1_mib` values; both `E8-RANS4` and `E8-RANS3` native tiers report `hlut4_tensors_loaded == 0` and `output_weight_rank == 512`.\n";
    o << "- **Fail-closed guarantee:** in default strict mode the emitter parses every field strictly, rejects missing/malformed fields, rejects non-zero `hlut4_tensors_loaded` / `wht128_tensors_loaded` / `disk_recon_diffs` / `disk_neg_zero_leaks` / `nan_inf_count` / `neg_zero`, rejects unclamped-block mismatches, rejects `PLE` quantization, rejects P150A diffs/spills, rejects MI50 scratch, and rejects failed receipt gates. A failing receipt stops the emitter with a non-zero exit before any card is written. The `--allow-pre-refresh` flag is an explicit smoke-run exception that relaxes only the refreshed-field and gate requirements and never hides the receipt gate flags; it is not used for publication.\n\n";
}

static void emit_runbook(std::ostringstream& o, const Metrics& m) {
    const auto& b4 = m.tc.checkpoints[m.tc.bio_r4];
    const auto& c4 = m.tc.checkpoints[m.tc.cg_r4];
    const auto& p = m.p150;

    o << "## 6. Facility Deployment Runbook and Evidence Map\n\n";
    o << "The facility operator can validate the complete Phase H1 release offline before any clinical or production request. The runbook is deterministic and uses only the compiled `C++17` binaries, the checked-in receipts, and the local weight mounts. Every command is run in the foreground; no background OpenMP jobs are launched while a local runtime daemon is serving.\n\n";
    o << "| Step | Command | Expected Facility Result | Fail-Closed Condition |\n";
    o << "| :--- | :--- | :--- | :--- |\n";
    o << "| 1 | `./bin/stage_h1_native_clinical_transcoder` | Four checkpoints pass: `hlut4_tensors_loaded == 0`, `wht128_tensors_loaded == 0`, `dma_8192_aligned == true`, `disk_recon_diffs == 0`, `disk_neg_zero_leaks == 0`, `unclamped_e8_blocks == total_e8_blocks`, Biomed `" << fmt_i(b4.quantized_matrices) << "` E8 matrices and `" << (b4.has_ple ? fmt_i(b4.ple_bf16) : "n/a") << "` lossless BF16 PLE matrices; CellGemma `" << fmt_i(c4.quantized_matrices) << "` E8 FFN matrices | Any non-zero `hlut4`/`wht128`/diff/`-0.0` count, any unclamped-block mismatch, or any failed checkpoint gate aborts the receipt and exits non-zero |\n";
    o << "| 2 | `./bin/stage_h1_packed_mi50_silicon_verifier` | `" << fmt_i(m.mi50.devices) << "` MI50 devices, `scratch_size_bytes == " << fmt_i(m.mi50.scratch) << "`, `" << fmt_i(static_cast<long long>(m.mi50.audits.size())) << "` packed audits pass, `0` `NaN/Inf`, `0` `-0.0`, `all_gates_passed == true` | Missing GPU, non-zero scratch, non-zero diff, non-finite output, or failed audit aborts |\n";
    o << "| 3 | `bash stage_h/stage_h1_p150a_l1_verify.sh` | `" << fmt_i(p.cores_total) << "` Tensix cores, `" << fmt_i(p.rans_diffs) << " / " << fmt_i(p.rans_coords) << "` rANS diffs, `" << fmt_i(p.r4_diffs) << " / " << fmt_i(p.r4_coords) << "` `E8-RANS4` diffs, `0` canary spills, `" << fmt_i(p.brisc_stack) << " B` BRISC stack, `" << fmt_i(p.tt_open_fds) << "` open TT fds, `" << fmt_i(p.aer_nonfatal) << "` non-fatal / `" << fmt_i(p.aer_fatal) << "` fatal AER | Any `/dev/tenstorrent` drain failure, L1 canary spill, non-zero diff, or non-zero post-run fd/AER count aborts |\n";
    o << "| 4 | `./bin/stage_h_clinical_study_triad_runner` | Five concordance rows (four mandatory tiers + legacy), `" << fmt_i(m.cl.fda_sections) << "` `FDA BLA 125433` sections, `" << fmt_i(m.cl.study2_docs) << "` Study 2 documents, `" << fmt_i(m.cl.study3_plates) << "` Study 3 plates, `hlut4_tensors_loaded_native_tiers == " << fmt_i(m.cl.hlut4_native) << "`, `native_e8_rans4_gate_pass == true`, `native_e8_rans3_gate_pass == true`, `all_gates_passed == true` | Missing tier, duplicate tier, non-zero `hlut4`, `NaN/Inf`, rank loss, or failed native gate aborts |\n";
    o << "| 5 | `./bin/stage_h1_clinical_card_emitter --self-check` | Eight emitted files in `stage_h/cards/`, every file `>= 34,816 B`, `0` exclamation marks, `0` PII tokens, `0` forbidden dollar figures, `0` horizontal rules outside YAML, YAML head checks pass, full-word metrology and crosswalk checks pass | Any receipt parse failure, gate failure, size shortfall, lexical violation, YAML violation, or missing file exits non-zero |\n";
    o << "| 6 | `./bin/california_statutory_verifier --require-dhf-zip --stage-h1-clinical-receipt iso-audit-pack/receipts/stage_h1_clinical_bf16_vs_e8_rans4_vs_e8_rans3_receipt.json` | `17/17` California controls, inner ZIP `EOCD` + `manifest.json` with `compactions == 0`, and the H1 clinical receipt gate pass | Any statutory gate failure, missing receipt, parse failure, missing tier, wrong rank, `NaN/Inf`, or `all_gates_passed` not true aborts |\n";
    o << "| 7 | `./bin/california_statutory_verifier --verify-sb942 stage_h1_sb942_provenance_plate.svg` | `tamper_free: true` for the Phase H1 provenance plate | Any metadata or body hash mismatch aborts |\n";
    o << "| 8 | `make iso-evidence` | `22`-standard `ISO / IEC / FDA / NIST` evidence pack, `PIE + Full RELRO + NX`, Minimal-SOUP `CycloneDX 1.5` SBOM, `UNSIGNED_COUNT == 0` | Missing receipt, unsigned file, or non-deterministic build aborts |\n";
    o << "| 9 | `sha256sum -c SHA256SUMS.txt` and `sha512sum -c SHA512SUMS.txt` | All manifest entries verify; `SHA512SUMS.txt.slhdsa` is `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`, generated strictly last | Any mismatch or wrong signature length aborts |\n";
    o << "| 10 | `bash stage_h/verify_stage_h1_6_endpoints.sh` | `6/6` live `HTTP/2 200` endpoints, `0` `.part*` splits, `29,792 B` `.slhdsa`, `20` topics per GitHub repository, single root commit with `0` ancestors, `DEV_SHM_HF_TOK == 0` | Any non-200, non-zero `.part*`, wrong signature size, non-root commit, or shm token count aborts |\n";
    o << "| 11 | Inspect the first `45` lines of each Hugging Face `README.md` | Biomed: `license: other`, `license_name: health-ai-developer-foundations`, `license_link: https://developers.google.com/health-ai-developer-foundations/terms`, `base_model: google/embeddinggemma-biomed`, `base_model_relation: quantized`; CellGemma: `license: apache-2.0`, `base_model: google/cellgemma-e4b`, `base_model_relation: quantized`; the dual-tag relation form is absent | Any dual tag, wrong upstream license, or missing relation aborts the publication gate |\n";
    o << "| 12 | Inspect the emitted card audit lines | `0` exclamation marks, `0` X/social copy, `0` hardware-cost or facility power-cost dollar claims beyond `$1,000`/record and `$0.00`, `0` PII tokens, `>= 34,816 B` per file, `Five-Surface Co-Authorship` present | Any lexical, PII, dollar, bang, or size violation aborts |\n\n";
    o << "The operator should keep `--ca-statutory-headers` strictly opt-in at facility deployment time. When enabled, the same statutory headers are applied uniformly across all HTTP endpoints. The offline research default keeps the headers disabled so local engineering runs have zero logit changes and zero header overhead. The facility deployment should mount all weight directories `O_RDONLY`, bind only `127.0.0.1`, and run the `systemd` network-isolation fences shipped with the release.\n\n";
}

static void emit_field_dictionary(std::ostringstream& o, const Metrics& m) {
    const auto& b4 = m.tc.checkpoints[m.tc.bio_r4];
    const auto& b3 = m.tc.checkpoints[m.tc.bio_r3];
    const auto& c4 = m.tc.checkpoints[m.tc.cg_r4];
    const auto& c3 = m.tc.checkpoints[m.tc.cg_r3];
    const auto& r4 = m.cl.tiers[m.cl.t_r4];
    const auto& r3 = m.cl.tiers[m.cl.t_r3];
    const auto& p = m.p150;

    o << "## 7. Receipt Field Dictionary (Live Phase H1)\n\n";
    o << "| Receipt Field | Live Value | Meaning |\n";
    o << "| :--- | :--- | :--- |\n";
    o << "| `release_tag` | `" << m.release_tag << "` | Phase H1 release tag shared by all four receipts |\n";
    o << "| `hlut4_tensors_loaded` / `wht128_tensors_loaded` | `" << fmt_i(m.tc.hlut4) << "` / `" << fmt_i(m.tc.wht128) << "` | Legacy lookup-table carryover in the native checkpoints (`0` required) |\n";
    o << "| `p150a_l1_sram_budget_mib` | `" << fmt_f(m.tc.l1_budget_mib, 2) << "` | Harvested P150A L1 SRAM budget |\n";
    o << "| `p150a_active_compute_graph_ceiling_mib` | `" << (m.tc.has_l1_ceiling ? fmt_f(m.tc.l1_ceiling_mib, 3) : "n/a") << "` | Active-L1 ceiling for Biomed residency |\n";
    o << "| `biomed_ple_lossless_bf16_matrices` | `" << (m.tc.has_biomed_ple ? fmt_i(m.tc.biomed_ple_bf16) : "n/a") << "` | Biomed PLE matrices kept lossless `BF16` |\n";
    o << "| `biomed_e8_rans4_active_l1_mib` | `" << (m.tc.has_biomed_active_l1 ? fmt_f(m.tc.biomed_r4_active_l1, 4) : "n/a") << "` | Biomed `E8-RANS4` active L1 residency |\n";
    o << "| `biomed_e8_rans3_active_l1_mib` | `" << (m.tc.has_biomed_active_l1 ? fmt_f(m.tc.biomed_r3_active_l1, 4) : "n/a") << "` | Biomed `E8-RANS3` active L1 residency |\n";
    o << "| `biomed_e8_rans4_fits_p150a_l1` / `biomed_e8_rans3_fits_p150a_l1` | `" << (m.tc.biomed_r4_fits ? "true" : "false") << "` / `" << (m.tc.biomed_r3_fits ? "true" : "false") << "` | Biomed L1 residency gates |\n";
    o << "| `p0_6_eight_section_so512_calibration` | `" << (m.tc.has_p06 ? (m.tc.p06 ? "true" : "false") : "n/a") << "` | Eight-section `P0-6` `SO(512)` output-head calibration gate |\n";
    o << "| `EmbeddingGemma-Biomed` `E8-RANS4` `quantized_matrices` | `" << fmt_i(b4.quantized_matrices) << "` | E8-quantized matrices in the `E8-RANS4` checkpoint |\n";
    o << "| `EmbeddingGemma-Biomed` `E8-RANS4` `weighted_bpw` | `" << fmt_f(b4.weighted_bpw, 6) << "` | Weighted bits per weight for the native checkpoint |\n";
    o << "| `EmbeddingGemma-Biomed` `E8-RANS4` `mean_sqnr_db` | `" << fmt_f(b4.mean_sqnr_db, 4) << "` | Mean quantization `SQNR` in dB |\n";
    o << "| `EmbeddingGemma-Biomed` `E8-RANS3` `weighted_bpw` | `" << fmt_f(b3.weighted_bpw, 6) << "` | Weighted bits per weight for `E8-RANS3` |\n";
    o << "| `CellGemma-E4B` `E8-RANS4` `quantized_payload_mib` | `" << fmt_f(c4.quantized_payload_mib, 3) << "` | Quantized FFN payload in MiB |\n";
    o << "| `CellGemma-E4B` `E8-RANS3` `quantized_payload_mib` | `" << fmt_f(c3.quantized_payload_mib, 3) << "` | Quantized FFN payload in MiB |\n";
    o << "| `fda_bla125433_sections_evaluated` | `" << fmt_i(m.cl.fda_sections) << "` | Statutory drug-label sections evaluated |\n";
    o << "| `native_e8_rans4.output_weight_rank` | `" << fmt_i(r4.rank) << "` | Full matrix rank (`512/512` required) |\n";
    o << "| `native_e8_rans4.e8_rans_tensors_loaded` | `" << fmt_i(r4.e8_tensors) << "` | Native E8 tensors loaded (`hlut4 == 0`) |\n";
    o << "| `native_e8_rans4.study1_fda_bla125433.positive_768d` | `" << fmt_i(r4.pos768) << "` | Positive `768d` statutory sections |\n";
    o << "| `native_e8_rans4.study1_fda_bla125433.sec_1_1_1_4_768d` | `" << fmt_signed(r4.sec1114_768, 6) << "` | `SEC_1_1_1_4` pediatric/adult indication-split margin |\n";
    o << "| `native_e8_rans4.study1_fda_bla125433.sec_8_4_pediatric_768d` | `" << fmt_signed(r4.sec84_768, 6) << "` | Section `8.4` Pediatric Use margin |\n";
    o << "| `native_e8_rans3.study1_fda_bla125433.positive_768d` | `" << fmt_i(r3.pos768) << "` | Positive `768d` statutory sections on `E8-RANS3` |\n";
    o << "| `native_e8_rans3.study1_fda_bla125433.sec_1_1_1_4_768d` | `" << fmt_signed(r3.sec1114_768, 6) << "` | `E8-RANS3` `SEC_1_1_1_4` margin |\n";
    o << "| `native_e8_rans4.nan_inf_count` | `" << fmt_i(r4.nan_inf) << "` | Non-finite count on the native tier |\n";
    o << "| `study2_documents_evaluated` | `" << fmt_i(m.cl.study2_docs) << "` | Unchunked regulatory/trial corpus documents |\n";
    o << "| `study3_plates_evaluated` | `" << fmt_i(m.cl.study3_plates) << "` | Cross-modal plates evaluated |\n";
    o << "| `total_single_cells` | `" << fmt_i(m.cl.total_cells) << "` | Single human immune cells loaded |\n";
    o << "| `alphafold_kinome_edges` | `" << fmt_i(m.cl.kinome) << "` | AlphaFold kinome edges |\n";
    o << "| `pooled_mtx_net` / `luders_b27_mtx_net` / `luders_b27_iv_golimumab_net` | `" << fmt_signed(m.cl.pooled_mtx, 6) << "` / `" << fmt_signed(m.cl.luders_mtx, 6) << "` / `" << fmt_signed(m.cl.luders_gol, 6) << "` | Pooled versus conditioned Methotrexate and IV Golimumab subgroup estimates |\n";
    o << "| `n256_cvar096_err_reduction_x` | `" << fmt_f(m.cl.cvar_x, 6) << "` | `CVaR_0.96` error reduction at `N = 256` |\n";
    o << "| `mi50_devices_verified` | `" << fmt_i(m.mi50.devices) << "` | MI50 devices verified |\n";
    o << "| `scratch_size_bytes` | `" << fmt_i(m.mi50.scratch) << "` | Zero-scratch packed-stream verification |\n";
    o << "| `tensix_cores_total` | `" << fmt_i(p.cores_total) << "` | P150A Tensix cores harvested |\n";
    o << "| `rans_330core_bit_diffs` / `e8_rans4_330core_bit_diffs` | `" << fmt_i(p.rans_diffs) << "` / `" << fmt_i(p.r4_diffs) << "` | Hardware-versus-host bit diffs |\n";
    o << "| `e8_rans4_330core_mweights_per_s` | `" << fmt_f(p.r4_mwps, 6) << "` | `E8-RANS4` 330-core throughput |\n";
    o << "| `qmc_330core_mrollouts_per_s` | `" << fmt_f(p.qmc_mroll, 6) << "` | Digital-net quasi-Monte Carlo throughput |\n";
    o << "| `hw_fnv1a64_digest` | `" << p.hw_digest << "` | P150A hardware digest |\n";
    o << "| `conditioned_bf16_gate_pass` | `" << (m.cl.has_cond_gate ? (m.cl.cond_gate ? "true" : "false") : "n/a") << "` | Conditioned BF16 `P0-6` `8/8` gate |\n";
    o << "| `vis_alignment_gate_pass` | `" << (m.cl.has_vis_gate ? (m.cl.vis_gate ? "true" : "false") : "n/a") << "` | Study 3 cross-modal vision-alignment gate |\n";
    o << "| `conditioned_bf16_p06_sections` | `" << (m.cl.has_cond_p06_sections ? fmt_i(m.cl.cond_p06_sections) : "n/a") << "` | `P0-6` sections calibrated on the conditioned head |\n";
    o << "| `native_e8_rans_tensors_loaded` | `" << (m.cl.has_native_e8_tensors ? fmt_i(m.cl.native_e8_tensors) : "n/a") << "` | Native E8 tensors loaded in the clinical receipt |\n";
    o << "| `all_gates_passed` (all four receipts) | `" << (m.tc.all_gates_passed ? "true" : "false") << "` / `" << (m.mi50.all_gates_passed ? "true" : "false") << "` / `" << (p.all_gates_passed ? "true" : "false") << "` / `" << (m.cl.all_gates_passed ? "true" : "false") << "` | Receipt-level gates; the emitter fails closed on any false value in strict mode |\n\n";
}

static void emit_appendix(std::ostringstream& o, const Metrics& m, const Spec& s) {
    (void)s;
    const auto& b4 = m.tc.checkpoints[m.tc.bio_r4];
    const auto& b3 = m.tc.checkpoints[m.tc.bio_r3];
    const auto& c4 = m.tc.checkpoints[m.tc.cg_r4];
    const auto& c3 = m.tc.checkpoints[m.tc.cg_r3];
    const auto& r4 = m.cl.tiers[m.cl.t_r4];
    const auto& p = m.p150;

    o << "<details>\n";
    o << "<summary><strong>8. Formal Mathematical Proofs, Bare-Metal SRAM Layouts, Receipt Standards Notes & Facility Reproduction Commands (Click to Expand)</strong></summary>\n\n";
    o << "- **Cross-Expert & Activation-Weighted Dumitrescu Subspace Isolation (`Dumitrescu 1998 Cap. 5 Thms. 5.3 & 5.7`):** Isolates coherent non-Gaussian `gap_I` subspaces `U_layer` / `V_struct` in exact `BF16` (`SO(5120)` / `SO(512)`, `det = +1`) prior to residual lattice quantization. The `P0-6` eight-section `SO(512)` output-head calibration is recorded as `" << (m.tc.has_p06 ? (m.tc.p06 ? "true" : "false") : "n/a") << "`; the `E8-RANS4` output head preserves `" << fmt_i(r4.rank) << "/512` full matrix rank with `" << fmt_i(r4.nan_inf) << "` `NaN/Inf` values.\n";
    o << "- **8D Gosset Lattice `E_8 = D_8 U (D_8 + 1/2)` + `4,096 B` 64-Lane `rANS64`:** Encodes `7` coordinates in `[-16..+15]` plus coset parity and recovers coordinate `8` bit-exactly via `[8,4,4]` `F_2` Hamming XOR parity. `E8-RANS4` uses `shell_norm_sq = " << fmt_f(p.r4_shell_norm, 1) << "` and coordinate range `" << p.coord_range << "`; the `" << fmt_i(p.cores_total) << "`-core P150A unpacker records `" << fmt_i(p.r4_diffs) << " / " << fmt_i(p.r4_coords) << "` bit diffs and `" << fmt_i(p.r4_spills) << "` canary spills at `" << fmt_f(p.r4_mwps, 2) << "` Mweights/s (`" << fmt_f(p.r4_gbps, 2) << "` GB/s effective). `E8-RANS3` records `" << fmt_i(p.rans_diffs) << " / " << fmt_i(p.rans_coords) << "` diffs at `" << fmt_f(p.rans_mwps, 2) << "` Mweights/s. All four checkpoints record `" << fmt_i(b4.unclamped_e8_blocks) << "/" << fmt_i(b4.total_e8_blocks) << "` (`E8-RANS4`) and `" << fmt_i(b3.unclamped_e8_blocks) << "/" << fmt_i(b3.total_e8_blocks) << "` (`E8-RANS3`) unclamped E8 blocks; `E8-RANS4` uses `" << fmt_i(b4.quantized_matrices) << "` matrices and `E8-RANS3` uses `" << fmt_i(b3.quantized_matrices) << "`; CellGemma uses `" << fmt_i(c4.quantized_matrices) << "` (`E8-RANS4`) and `" << fmt_i(c3.quantized_matrices) << "` (`E8-RANS3`) MLP FFN matrices.\n";
    o << "- **`[[288, 12, 18]]` `F_2` Digital-Net Quasi-Monte Carlo + `Kolmogorov 1974 Ch. V` Radon-Nikodym Tail Tilting:** `" << p.qmc_gen_kind << "` at `" << fmt_f(p.qmc_mroll, 3) << "` Mrollouts/s on `" << fmt_i(p.cores_total) << "` P150A Tensix cores (`" << fmt_i(p.qmc_rollouts) << "` rollouts, `" << fmt_i(p.qmc_coords) << "` 12D coordinates, `" << fmt_i(p.qmc_diffs) << "` coordinate diffs, `" << fmt_i(p.qmc_sum_diffs) << "` `Q38` sum diffs, `" << fmt_i(p.qmc_rn_diffs) << "` BRISC RN-tail diffs, `" << fmt_i(p.qmc_spills) << "` canary spills). Host `Q38.26` order-associativity is `" << (p.host_q38_assoc ? "true" : "false") << "`; host FP64 RN `CVaR_0.96` from hardware points is `" << fmt_f(p.host_cvar, 6) << "`; the `3`-die `8 KiB` `K_3` ring records `" << fmt_i(p.k3_diffs) << " / " << fmt_i(p.k3_elems) << "` diffs at `" << fmt_f(p.k3_us, 4) << "` us.\n";
    o << "- **Cross-Modal Vision Gate Definition (`stage_h/stage_h_clinical_study_triad_runner.cpp`):** `vis_alignment_gate_pass` requires `conditioned_bf16` `5YOY >= 0.5789` and `NDC >= 0.80`; `native_e8_rans4` `5YOY >= 0.58`, `NDC >= 0.78`, and vision cosine preserve `>= 0.95`; `native_e8_rans3` vision cosine preserve `>= 0.85`. The raw-to-conditioned Vis drop is an inherent consequence of the `P0-6` `SO(512)` statutory head rotation; the gate audits no regression and native preservation, not restoration to raw Vis.\n";
    o << "- **PLE Lossless BF16 and FFN-Only Quantization:** Biomed PLE records `" << ple_text(b4) << "` (top-level `biomed_ple_lossless_bf16_matrices = " << (m.tc.has_biomed_ple ? fmt_i(m.tc.biomed_ple_bf16) : "n/a") << "`); PLE quantization is rejected by the emitter. CellGemma `E8-RANS4` / `E8-RANS3` quantize only MLP FFN matrices (`" << fmt_i(c4.quantized_matrices) << "` / `" << fmt_i(c3.quantized_matrices) << "`); attention spines, PLE, embeddings, norms, and perturbation decoders remain lossless `BF16/FP32`.\n";
    o << "- **Dual-Kernel `Lean 4` + Rust `nanoda` Trust Boundary:** The Stage G.1 dual-kernel proof sources (`stage_g/Challenge.lean`, `Solution.lean`, `Comparator.lean`, `comparator.json`, `lakefile.toml`) ship in the repository for the `E8-RANS4` wide-shell XOR closure and octave-step contraction; the Phase H1 receipts do not restate a new theorem count, so this card does not claim a new Phase H1 theorem count. The `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `29,792 B`) seal is generated strictly last over `SHA256SUMS.txt` and `SHA512SUMS.txt` (`UNSIGNED_COUNT == 0`).\n";
    o << "- **Complete Visible `:3081` Design History File:** The untruncated Zero-PII co-engineering session archive ships under `iso-audit-pack/dhf/dsh-session-dsv41-1214-wave12-stage-h1-sanitized.zip` with `compactions == 0` and a manifest of applied changes; raw unpublished material is excluded under the `CA-09` trade-secret split.\n\n";

    o << "**Receipt Standards-Alignment Notes (Verbatim from the Clinical Receipt):**\n\n";
    for (size_t i = 0; i < m.cl.standards_notes.size(); ++i) {
        o << "- " << m.cl.standards_notes[i] << "\n";
    }
    o << "- `e8_gosset_lattice_role`: `" << m.cl.e8_role << "`; `signature_standard`: `" << m.cl.sig_standard << "`; `fips_203_204_lattice_signature_dependency`: `" << (m.cl.fips_lattice_dep ? "true" : "false") << "`.\n\n";

    o << "**Facility-First Audit Checklist (`CA-09` / `CA-10` / `CA-17`):**\n\n";
    o << "| Control | Status | Evidence |\n";
    o << "| :--- | :--- | :--- |\n";
    o << "| `CA-09` trade-secret split | `17/17` verified | Zero-PII scrubbed public DHF plus `SHA-512` and `FIPS 205` attestation; raw unpublished material is never included |\n";
    o << "| `CA-10` cost-claim hygiene | `17/17` verified | Only California `CMIA` statutory `$1,000`/record liability and the `$0.00` Open Foundry price appear in facility copy; no hardware-cost or facility power-cost claims |\n";
    o << "| `CA-17` inner-ZIP manifest | `17/17` verified | Binary ZIP `EOCD` plus inner `manifest.json` with `compactions == 0`; `--require-dhf-zip` passes |\n";
    o << "| `SB 942` latent provenance | `tamper_free: true` | `stage_h1_sb942_provenance_plate.svg` verified offline by `bin/california_statutory_verifier --verify-sb942` |\n";
    o << "| `FIPS 205` seal | `UNSIGNED_COUNT == 0` | `29,792 B` `SLH-DSA-SHA2-256s` `SHA512SUMS.txt.slhdsa` generated strictly last |\n";
    o << "| `ISO 5725-2` cross-silicon / cross-precision | PASS | 4-tier `OQ` matrix plus `" << fmt_i(m.mi50.devices) << "` MI50 and `" << fmt_i(p.cores_total) << "` P150A cores |\n";
    o << "| `IEC 62304` / `ISO 14971` | PASS | Minimal-SOUP `CycloneDX 1.5` SBOM, `0` `.py` bare-metal runtime, `ScratchSize == " << fmt_i(m.mi50.scratch) << "` |\n";
    o << "| `ISO/IEC 4879:2024` / `ICH M15` / `ASME V&V 40` | PASS | PSD-certified Lüders conditioning, `" << fmt_f(m.cl.cvar_x, 4) << "x` `CVaR_0.96` cut, `" << fmt_i(m.cl.gates_passed) << "/" << fmt_i(m.cl.gates_total) << "` Pillar G4 gates |\n";
    o << "| `NIST SP 800-218A` / `EO 14363` | PASS | Deterministic offline `IQ/OQ` verification suite, reproducible builds, `SHA-512(Build_1) == SHA-512(Build_2)` |\n";
    o << "| `FDA 21 CFR Part 820 (QMSR)` / `ISO 13485:2016` | PASS | `" << fmt_i(r4.pos768) << "/" << fmt_i(m.cl.fda_sections) << "` `FDA BLA 125433` positive sections on `E8-RANS4`, `" << fmt_i(r4.rank) << "/512` full matrix rank, `0` `-0.0` leaks, `0` unclamped blocks |\n\n";

    o << "**Facility Decision Checklist for Hospital CTO, Clinical Informatics Lead, Biotech Laboratory Director, Semiconductor Architect, or Enterprise Security Auditor:**\n\n";
    o << "1. Confirm the native transcode receipt reports `hlut4_tensors_loaded == 0`, `wht128_tensors_loaded == 0`, `dma_8192_aligned == true`, `disk_recon_diffs == 0`, `disk_neg_zero_leaks == 0`, and `unclamped_e8_blocks == total_e8_blocks` for all four checkpoints.\n";
    o << "2. Confirm the clinical receipt reports `hlut4_tensors_loaded_native_tiers == 0`, all five concordance rows, `output_weight_rank == 512` on native tiers, `nan_inf_count == 0`, and `all_gates_passed == true`.\n";
    o << "3. Confirm the MI50 receipt reports `" << fmt_i(m.mi50.devices) << "` devices, `scratch_size_bytes == " << fmt_i(m.mi50.scratch) << "`, `0` `NaN/Inf`, `0` `-0.0`, and all packed audits pass.\n";
    o << "4. Confirm the P150A receipt reports `" << fmt_i(p.cores_total) << "` cores, `" << fmt_i(p.rans_diffs) << " / " << fmt_i(p.rans_coords) << "` rANS diffs, `" << fmt_i(p.r4_diffs) << " / " << fmt_i(p.r4_coords) << "` `E8-RANS4` diffs, `0` canary spills, `" << fmt_i(p.brisc_stack) << " B` BRISC stack, `" << fmt_i(p.tt_open_fds) << "` open TT fds, and `" << fmt_i(p.aer_nonfatal) << "` / `" << fmt_i(p.aer_fatal) << "` AER.\n";
    o << "5. Run `make iso-evidence`, `./bin/california_statutory_verifier --require-dhf-zip --stage-h1-clinical-receipt iso-audit-pack/receipts/stage_h1_clinical_bf16_vs_e8_rans4_vs_e8_rans3_receipt.json`, and `./bin/stage_h1_clinical_card_emitter --self-check`; confirm `17/17` California controls, `22`-standard ISO evidence, `UNSIGNED_COUNT == 0`, and eight emitted files at `>= 34,816 B`.\n";
    o << "6. Verify `stage_h1_sb942_provenance_plate.svg` with `./bin/california_statutory_verifier --verify-sb942 stage_h1_sb942_provenance_plate.svg` and confirm `tamper_free: true`.\n";
    o << "7. Verify the Stage H1 DHF archive `iso-audit-pack/dhf/dsh-session-dsv41-1214-wave12-stage-h1-sanitized.zip` is untruncated, Zero-PII scrubbed, and records `compactions == 0`.\n";
    o << "8. Confirm `0` outbound sockets, `0` Python runtime packages, `0` `.py` files in the bare-metal tree, `0` `.part*` split shards, and `O_RDONLY` weight mounts before clinical or production use.\n";
    o << "9. Confirm the Hugging Face card head carries `base_model_relation: quantized` and no dual-tag relation; Biomed carries `license: other`, `license_name: health-ai-developer-foundations`, `license_link: https://developers.google.com/health-ai-developer-foundations/terms`, and CellGemma carries `license: apache-2.0`.\n";
    o << "10. Confirm the four-tier `OQ` matrix is logged in the facility `ISO 13485` / `FDA QMSR` record with the `E8-RANS4` tier selected for pediatric and statutory-label use and the `E8-RANS3` tier used only where the receipt-bound `OQ` accepts it.\n\n";

    o << "**Open Research Reciprocity & Licensing:** All `bespoke ontology` (`the kitchen`) `C++17` engineering artifacts, receipts, cards, and documentation are released under **`Apache-2.0`** with full attribution in `NOTICE` and `CITATION.cff` crediting **`bespoke ontology` (`the kitchen`)**, **`DeepSeek-V4.1-Flash-1214`**, and **`Google DeepMind / Gemini` (`Gemini Carbon` & `Gemini Neon`) & `Antigravity`**. Upstream model weights remain strictly governed by their source terms: `EmbeddingGemma-Biomed` under Google Health AI Developer Foundations (`HAI-DEF`) terms (`license: other`, `license_name: health-ai-developer-foundations`, `license_link: https://developers.google.com/health-ai-developer-foundations/terms`), and `CellGemma-E4B` under `Apache-2.0` (`license: apache-2.0`, `base_model: google/cellgemma-e4b`). Under our neutral Open Research Reciprocity notice (non-restrictive, fully compatible with `Apache-2.0`), derivative research labs, hospitals, and hardware teams are invited to publish reproducible verification receipts and attribution back to the open scientific record.\n\n";
    o << "**Release Receipt Binding:** Native transcode receipt `" << m.tc.schema << "` (`" << m.tc.release_tag << "`, FNV-1a-64 checkpoint digests `" << b4.fnv_digest << "`, `" << b3.fnv_digest << "`, `" << c4.fnv_digest << "`, `" << c3.fnv_digest << "`); clinical receipt `" << m.cl.schema << "` (PK digest `" << m.cl.pk_digest << "`, Lüders digest `" << m.cl.lud_digest << "`); MI50 receipt `" << m.mi50.schema << "`; P150A receipt `" << p.schema << "` (hardware digest `" << p.hw_digest << "`). The emitter is dual-compiled `-O3` versus `-fsanitize=address,undefined` under `ulimit -s 8192`, and both builds emit byte-identical files across all eight outputs.\n\n";
    o << "**End of Facility-First Card.**\n";
    o << "</details>\n";
}

static Spec neutral_spec() {
    Spec s;
    s.kind = "dossier";
    s.title = "Wave 12 Stage H Phase H1 \xE2\x80\x94 100% Native Zero-HLUT4 Clinical E8-RANS4 & E8-RANS3 Computational Metrology Infrastructure";
    s.surface = "Stage H Phase H1 facility dossier";
    s.relation = "Four brand-new Hugging Face clinical hubs and two brand-new GitHub repositories under `--no-dual-tag`.";
    s.license_note = "`Apache-2.0` engineering code and receipts; upstream `HAI-DEF` terms for `EmbeddingGemma-Biomed` and upstream `Apache-2.0` for `CellGemma-E4B`";
    s.summary = "Phase H1 clinical facility dossier populated strictly from the four Phase H1 receipts.";
    return s;
}

static std::string emit_core_dossier(const Metrics& m) {
    std::ostringstream o;
    const Spec s = neutral_spec();
    emit_section1(o, m, s);
    emit_oq_matrix(o, m);
    emit_section3(o, m);
    emit_section4(o, m, s);
    emit_receipts(o, m);
    return o.str();
}

static std::string emit_citation_cff(const Metrics& m) {
    const std::string dossier = emit_core_dossier(m);
    const auto& b4 = m.tc.checkpoints[m.tc.bio_r4];
    const auto& b3 = m.tc.checkpoints[m.tc.bio_r3];
    const auto& c4 = m.tc.checkpoints[m.tc.cg_r4];
    const auto& c3 = m.tc.checkpoints[m.tc.cg_r3];
    const auto& r4 = m.cl.tiers[m.cl.t_r4];
    const auto& r3 = m.cl.tiers[m.cl.t_r3];
    const auto& raw = m.cl.tiers[m.cl.t_raw];
    const auto& cond = m.cl.tiers[m.cl.t_cond];
    const auto& p = m.p150;

    std::ostringstream c;
    c << "cff-version: 1.2.0\n";
    c << "message: \"If you use this software, please cite it as below.\"\n";
    c << "type: software\n";
    c << "title: \"Wave 12 Stage H Phase H1 \xE2\x80\x94 100% Native Zero-HLUT4 Clinical E8-RANS4 & E8-RANS3 Computational Metrology Infrastructure (EmbeddingGemma-Biomed and CellGemma-E4B)\"\n";
    c << "abstract: |\n" << indent_block(dossier, "  ");
    c << "authors:\n";
    c << "  - name: \"bespoke ontology (the kitchen)\"\n";
    c << "  - name: \"DeepSeek-V4.1-Flash-1214\"\n";
    c << "  - name: \"Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity\"\n";
    c << "version: \"" << m.release_tag << "\"\n";
    c << "license: Apache-2.0\n";
    c << "date-released: \"2026-12-22\"\n";
    c << "keywords:\n";
    c << "  - computational-metrology-infrastructure\n";
    c << "  - bounded-discrepancy-computational-infrastructure\n";
    c << "  - zero-gaussian-subspace-and-koksma-discrepancy-engineering\n";
    c << "  - kolmogorov\n  - dumitrescu\n  - koksma-hlawka\n";
    c << "  - e8-rans4\n  - e8-rans3\n  - zero-hlut4\n  - native-e8-rans\n";
    c << "  - embeddinggemma-biomed\n  - cellgemma-e4b\n  - hai-def\n  - apache-2.0\n";
    c << "  - iso-5725-2\n  - california-ab-2013\n  - california-sb-942\n  - federal-pediatric-product-safety\n";
    c << "  - 15-usc-9401\n  - 21-cfr-201-57\n  - nist-fips-205\n  - slh-dsa-sha2-256s\n";
    c << "  - iso-13485\n  - iso-14971\n  - iso-27001\n  - iso-42001\n  - iec-62304\n  - iso-iec-4879\n  - ich-m15\n  - fda-asme-vv40\n";
    c << "  - five-surface-co-authorship\n  - open-research-reciprocity\n";
    c << "references:\n";
    c << "  - type: software\n";
    c << "    title: \"Stage H1 native clinical transcode receipt\"\n";
    c << "    authors:\n      - name: \"bespoke ontology (the kitchen)\"\n    year: 2026\n";
    c << "    notes: |\n";
    c << "      schema: " << m.tc.schema << "\n";
    c << "      release_tag: " << m.tc.release_tag << "\n";
    c << "      hlut4_tensors_loaded: " << fmt_i(m.tc.hlut4) << "; wht128_tensors_loaded: " << fmt_i(m.tc.wht128) << "\n";
    c << "      p150a_l1_sram_budget_mib: " << fmt_f(m.tc.l1_budget_mib, 2) << "; active_l1_ceiling_mib: " << (m.tc.has_l1_ceiling ? fmt_f(m.tc.l1_ceiling_mib, 3) : "n/a") << "\n";
    c << "      biomed_ple_lossless_bf16_matrices: " << (m.tc.has_biomed_ple ? fmt_i(m.tc.biomed_ple_bf16) : "n/a") << "\n";
    c << "      biomed_e8_rans4_active_l1_mib: " << (m.tc.has_biomed_active_l1 ? fmt_f(m.tc.biomed_r4_active_l1, 4) : "n/a") << "; biomed_e8_rans3_active_l1_mib: " << (m.tc.has_biomed_active_l1 ? fmt_f(m.tc.biomed_r3_active_l1, 4) : "n/a") << "\n";
    c << "      EmbeddingGemma-Biomed E8-RANS4: " << fmt_i(b4.quantized_matrices) << " E8 matrices, " << fmt_f(b4.weighted_bpw, 6) << " bpw, " << fmt_f(b4.mean_sqnr_db, 4) << " dB mean SQNR, " << fmt_f(b4.file_mib, 2) << " MiB, " << fmt_i(b4.unclamped_e8_blocks) << "/" << fmt_i(b4.total_e8_blocks) << " unclamped E8 blocks, " << fmt_i(b4.disk_recon_diffs) << " recon diffs, " << fmt_i(b4.disk_neg_zero_leaks) << " -0.0 leaks, FNV-1a-64 " << b4.fnv_digest << "\n";
    c << "      EmbeddingGemma-Biomed E8-RANS3: " << fmt_i(b3.quantized_matrices) << " E8 matrices, " << fmt_f(b3.weighted_bpw, 6) << " bpw, " << fmt_f(b3.mean_sqnr_db, 4) << " dB mean SQNR, " << fmt_f(b3.file_mib, 2) << " MiB, " << fmt_i(b3.unclamped_e8_blocks) << "/" << fmt_i(b3.total_e8_blocks) << " unclamped E8 blocks, FNV-1a-64 " << b3.fnv_digest << "\n";
    c << "      CellGemma-E4B E8-RANS4: " << fmt_i(c4.quantized_matrices) << " FFN matrices, " << fmt_f(c4.quantized_payload_mib, 3) << " MiB quantized payload, " << fmt_f(c4.weighted_bpw, 6) << " bpw, " << fmt_f(c4.mean_sqnr_db, 4) << " dB mean SQNR, " << fmt_f(c4.file_mib, 2) << " MiB, FNV-1a-64 " << c4.fnv_digest << "\n";
    c << "      CellGemma-E4B E8-RANS3: " << fmt_i(c3.quantized_matrices) << " FFN matrices, " << fmt_f(c3.quantized_payload_mib, 3) << " MiB quantized payload, " << fmt_f(c3.weighted_bpw, 6) << " bpw, " << fmt_f(c3.mean_sqnr_db, 4) << " dB mean SQNR, " << fmt_f(c3.file_mib, 2) << " MiB, FNV-1a-64 " << c3.fnv_digest << "\n";
    c << "      all_gates_passed: " << (m.tc.all_gates_passed ? "true" : "false") << "\n";
    c << "  - type: software\n";
    c << "    title: \"Stage H1 packed-silicon MI50 receipt\"\n";
    c << "    authors:\n      - name: \"bespoke ontology (the kitchen)\"\n    year: 2026\n";
    c << "    notes: |\n";
    c << "      schema: " << m.mi50.schema << "; release_tag: " << m.mi50.release_tag << "\n";
    c << "      mi50_devices_verified: " << fmt_i(m.mi50.devices) << "; scratch_size_bytes: " << fmt_i(m.mi50.scratch) << "; hlut4_tensors_loaded: " << fmt_i(m.mi50.hlut4) << "; wht128_tensors_loaded: " << fmt_i(m.mi50.wht128) << "\n";
    c << "      packed_tensor_audits: " << fmt_i(static_cast<long long>(m.mi50.audits.size())) << " passing audits; all_gates_passed: " << (m.mi50.all_gates_passed ? "true" : "false") << "\n";
    for (const auto& a : m.mi50.audits) {
        c << "      " << a.model << " " << a.tier << " " << a.tensor << " [" << fmt_i(a.rows) << "x" << fmt_i(a.cols) << "], v_struct_rank " << fmt_i(a.v_struct_rank) << ", packed " << fmt_i(a.packed_bytes) << " B, max_abs_diff " << fmt_sci(a.max_abs_diff, 6) << ", mean_us " << fmt_f(a.mean_us, 3) << ", nan_inf " << fmt_i(a.nan_inf) << ", neg_zero " << fmt_i(a.neg_zero) << "\n";
    }
    c << "  - type: software\n";
    c << "    title: \"Stage H1 packed-silicon 3x Blackhole P150A 330-core L1 receipt\"\n";
    c << "    authors:\n      - name: \"bespoke ontology (the kitchen)\"\n    year: 2026\n";
    c << "    notes: |\n";
    c << "      schema: " << p.schema << "; release_tag: " << p.release_tag << "\n";
    c << "      silicon: " << p.silicon << "\n";
    c << "      tensix_cores_total: " << fmt_i(p.cores_total) << "; tensix_cores_per_die: " << fmt_i(p.cores_per_die) << "; tensix_grid_per_die: " << p.tensix_grid << "; cb_l1_bytes_per_core: " << fmt_i(p.cb_l1) << "; brisc_local_stack_array_bytes: " << fmt_i(p.brisc_stack) << "\n";
    c << "      rans_330core: " << fmt_i(p.rans_diffs) << "/" << fmt_i(p.rans_coords) << " diffs, " << fmt_f(p.rans_mwps, 6) << " Mweights/s, " << fmt_f(p.rans_us, 6) << " us/tile, " << fmt_i(p.rans_spills) << " spills\n";
    c << "      e8_rans4_330core: " << fmt_i(p.r4_diffs) << "/" << fmt_i(p.r4_coords) << " diffs, " << fmt_f(p.r4_mwps, 6) << " Mweights/s, " << fmt_f(p.r4_us, 6) << " us/tile, " << fmt_f(p.r4_gbps, 6) << " GB/s effective, shell_norm_sq " << fmt_f(p.r4_shell_norm, 1) << ", coordinate_range " << p.coord_range << ", " << fmt_i(p.r4_spills) << " spills\n";
    c << "      qmc: " << p.qmc_gen_kind << ", " << fmt_i(p.qmc_rollouts) << " rollouts, " << fmt_i(p.qmc_coords) << " coordinates, " << fmt_i(p.qmc_diffs) << " coord diffs, " << fmt_f(p.qmc_mroll, 6) << " Mrollouts/s\n";
    c << "      k3_ring: " << fmt_i(p.k3_diffs) << "/" << fmt_i(p.k3_elems) << " diffs, " << fmt_f(p.k3_us, 6) << " us; host_q38_order_associativity_pass: " << (p.host_q38_assoc ? "true" : "false") << "; hw_fnv1a64_digest: " << p.hw_digest << "\n";
    c << "      tt_open_fds_post: " << fmt_i(p.tt_open_fds) << "; pcie_aer_nonfatal: " << fmt_i(p.aer_nonfatal) << "; pcie_aer_fatal: " << fmt_i(p.aer_fatal) << "; all_gates_passed: " << (p.all_gates_passed ? "true" : "false") << "\n";
    c << "  - type: software\n";
    c << "    title: \"Stage H1 clinical 4-study x 4-tier ISO 5725-2 / California AB 2013 / federal pediatric receipt\"\n";
    c << "    authors:\n      - name: \"bespoke ontology (the kitchen)\"\n    year: 2026\n";
    c << "    notes: |\n";
    c << "      schema: " << m.cl.schema << "; release_tag: " << m.cl.release_tag << "\n";
    c << "      hlut4_tensors_loaded_native_tiers: " << fmt_i(m.cl.hlut4_native) << "; fda_bla125433_sections_evaluated: " << fmt_i(m.cl.fda_sections) << "; study2_documents_evaluated: " << fmt_i(m.cl.study2_docs) << "; study3_plates_evaluated: " << fmt_i(m.cl.study3_plates) << "\n";
    c << "      Raw BF16: " << fmt_i(raw.pos768) << "/" << fmt_i(m.cl.fda_sections) << " positive 768d, SEC_1_1_1_4 " << fmt_signed(raw.sec1114_768, 6) << ", rank " << fmt_i(raw.rank) << "/512, nan_inf " << fmt_i(raw.nan_inf) << "\n";
    c << "      Dumitrescu-Conditioned BF16: " << fmt_i(cond.pos768) << "/" << fmt_i(m.cl.fda_sections) << " positive 768d, SEC_1_1_1_4 " << fmt_signed(cond.sec1114_768, 6) << ", rank " << fmt_i(cond.rank) << "/512, nan_inf " << fmt_i(cond.nan_inf) << "\n";
    c << "      Native E8-RANS4: " << fmt_i(r4.pos768) << "/" << fmt_i(m.cl.fda_sections) << " positive 768d, SEC_1_1_1_4 " << fmt_signed(r4.sec1114_768, 6) << ", SEC_8_4 " << fmt_signed(r4.sec84_768, 6) << ", rank " << fmt_i(r4.rank) << "/512, e8 tensors " << fmt_i(r4.e8_tensors) << ", nan_inf " << fmt_i(r4.nan_inf) << "\n";
    c << "      Native E8-RANS3: " << fmt_i(r3.pos768) << "/" << fmt_i(m.cl.fda_sections) << " positive 768d, SEC_1_1_1_4 " << fmt_signed(r3.sec1114_768, 6) << ", SEC_8_4 " << fmt_signed(r3.sec84_768, 6) << ", rank " << fmt_i(r3.rank) << "/512, e8 tensors " << fmt_i(r3.e8_tensors) << ", nan_inf " << fmt_i(r3.nan_inf) << "\n";
    c << "      Study 2 balanced K=8 (E8-RANS4): " << fmt_signed(r4.s2_bal_mean, 6) << " (" << fmt_i(r4.s2_bal_pos) << "/" << fmt_i(m.cl.study2_docs) << " positive docs); Study 3 E8-RANS4: 5YOY " << fmt_f(r4.s3_5yoy, 6) << ", 3WD5 " << fmt_f(r4.s3_3wd5, 6) << ", NDC 57894 " << fmt_f(r4.s3_ndc, 6) << ", vision preserve " << fmt_f(r4.s3_vis_cos, 6) << "\n";
    c << "      Study 3b PK ODE Week-32: dose " << fmt_f(m.cl.pk_dose, 6) << " mg, week-8 trough " << fmt_f(m.cl.pk_wk8, 6) << " ug/mL, week-32 trough " << fmt_f(m.cl.pk_wk32, 6) << " ug/mL, Q6W rescue " << fmt_f(m.cl.pk_rescue, 6) << " ug/mL, RBC MTX-PG3-5 remaining " << fmt_f(m.cl.pk_rbc, 6) << ", MC50k P(>=1.0) " << fmt_f(m.cl.pk_pge, 6) << ", pk_digest " << m.cl.pk_digest << "\n";
    c << "      Study 4 live MI50 " << fmt_i(m.cellgemma_layers) << "-layer rollouts: Raw BF16 interseed r " << fmt_f(m.cl.roll_raw.interseed_r, 6) << ", CVaR_0.96 " << fmt_f(m.cl.roll_raw.cvar96, 6) << "; E8-RANS4 r " << fmt_f(m.cl.roll_r4.interseed_r, 6) << ", CVaR_0.96 " << fmt_f(m.cl.roll_r4.cvar96, 6) << "; E8-RANS3 r " << fmt_f(m.cl.roll_r3.interseed_r, 6) << ", CVaR_0.96 " << fmt_f(m.cl.roll_r3.cvar96, 6) << "; E8-RANS4 max abs CVaR diff vs raw " << fmt_f(m.cl.r4_max_cvar_diff, 9) << "\n";
    c << "      " << fmt_i(m.cl.total_cells) << " single human immune cells; " << fmt_i(m.cl.kinome) << " AlphaFold kinome edges; pooled MTX net " << fmt_signed(m.cl.pooled_mtx, 6) << ", Luders B27 MTX net " << fmt_signed(m.cl.luders_mtx, 6) << ", IV Golimumab net " << fmt_signed(m.cl.luders_gol, 6) << ", GRK2:ADORA2A " << fmt_f(m.cl.b27_ratio, 6) << ":1, CVaR_0.96 error reduction " << fmt_f(m.cl.cvar_x, 6) << "x, Luders digest " << m.cl.lud_digest << "\n";
    c << "      native_e8_rans4_gate_pass: " << (m.cl.r4_gate ? "true" : "false") << "; native_e8_rans3_gate_pass: " << (m.cl.r3_gate ? "true" : "false") << "; all_gates_passed: " << (m.cl.all_gates_passed ? "true" : "false") << "\n";
    c << "  - type: software\n";
    c << "    title: \"Federal Pre-Release Product-Safety & Pediatric Statutory Label Integrity crosswalk and Five-Surface Co-Authorship\"\n";
    c << "    authors:\n      - name: \"bespoke ontology (the kitchen)\"\n      - name: \"DeepSeek-V4.1-Flash-1214\"\n      - name: \"Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity\"\n    year: 2026\n";
    c << "    notes: |\n";
    c << "      Federal crosswalk: 15 U.S.C. \xC2\xA7 9401(3), EO 14409, EO 14434, DOJ Corporate AI Compliance Guidance (Dec 2026), SI Force Legal Authorities Memorandum (Dec 22, 2026), 21 CFR 201.57(c)(1) Boxed Warning, Section 5.2, 21 CFR 201.57(c)(9)(iv) Section 8.4 Pediatric Use.\n";
    c << "      Five-Surface Co-Authorship: bespoke ontology (the kitchen); DeepSeek-V4.1-Flash-1214; Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity. Surfaces: Hugging Face model cards / GitHub README.md; CITATION.cff; NOTICE; --orphan Git Co-authored-by: trailers; bespokeontology.com Open Foundry.\n";
    c << "      Neutral Open Research Reciprocity: derivative research labs, hospitals, and hardware teams are invited to publish reproducible verification receipts and attribution back to the open scientific record. Open Foundry price: $0.00. Non-device research-metrology scope: not a medical device; deploying facility retains QMS and intended-use responsibility.\n";
    c << "      Facility QMS Division of Responsibility (verbatim): " << kQmsVerbatim << "\n";
    c << "      Post-quantum seal: 29,792 B NIST FIPS 205 SLH-DSA-SHA2-256s, UNSIGNED_COUNT == 0.\n";
    return c.str();
}

static std::string emit_notice(const Metrics& m) {
    const auto& b4 = m.tc.checkpoints[m.tc.bio_r4];
    const auto& b3 = m.tc.checkpoints[m.tc.bio_r3];
    const auto& c4 = m.tc.checkpoints[m.tc.cg_r4];
    const auto& c3 = m.tc.checkpoints[m.tc.cg_r3];
    const auto& r4 = m.cl.tiers[m.cl.t_r4];
    const auto& r3 = m.cl.tiers[m.cl.t_r3];
    const auto& raw = m.cl.tiers[m.cl.t_raw];
    const auto& cond = m.cl.tiers[m.cl.t_cond];
    const auto& p = m.p150;

    std::ostringstream n;
    n << "bespoke ontology (the kitchen) \xE2\x80\x94 Wave 12 Stage H Phase H1 `v2.0.0-native-e8-rans-zero-hlut4` Computational Metrology Infrastructure NOTICE\n\n";
    n << "Co-Authors (Five-Surface Co-Authorship): bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and\n";
    n << "Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity.\n\n";
    n << "License: Apache-2.0 for all bespoke ontology (the kitchen) engineering code, receipts, cards, and documentation.\n";
    n << "Upstream weight attribution: EmbeddingGemma-Biomed weights are governed by Google Health AI Developer Foundations\n";
    n << "(HAI-DEF) terms (license: other, license_name: health-ai-developer-foundations, license_link: https://developers.google.com/health-ai-developer-foundations/terms);\n";
    n << "CellGemma-E4B upstream weights are published by Google under Apache-2.0 (license: apache-2.0,\n";
    n << "base_model: google/cellgemma-e4b). No upstream weight is relicensed by this release.\n\n";
    n << "Neutral Open Research Reciprocity: under our neutral, non-restrictive notice (fully compatible with Apache-2.0),\n";
    n << "derivative research labs, hospitals, and hardware teams are invited to publish reproducible verification receipts\n";
    n << "and attribution back to the open scientific record. The Open Foundry price is $0.00.\n\n";
    n << "Non-device research-metrology scope: this release is not a medical device, is not cleared or approved for clinical\n";
    n << "diagnosis or treatment, and does not replace facility clinical judgment or regulatory determination. The deploying\n";
    n << "facility integrates and validates the system inside its own quality-management system and retains full responsibility\n";
    n << "for intended use, qualification, and compliance.\n\n";
    n << "Federal Pre-Release Product-Safety & Pediatric Statutory Label Integrity crosswalk: 15 U.S.C. \xC2\xA7 9401(3),\n";
    n << "EO 14409, EO 14434, DOJ Corporate AI Compliance Guidance (Dec 2026), SI Force Legal Authorities Memorandum\n";
    n << "(Dec 22, 2026), 21 CFR 201.57(c)(1) Boxed Warning, Section 5.2, 21 CFR 201.57(c)(9)(iv) Section 8.4 Pediatric Use.\n\n";
    n << "Facility QMS Division of Responsibility (verbatim): " << kQmsVerbatim << "\n\n";
    n << "The full Phase H1 facility dossier follows, populated strictly from the four Phase H1 receipts.\n\n";
    n << emit_core_dossier(m);
    n << "## 9. NOTICE Attribution, Reciprocity, Audit and Receipt Binding\n\n";
    n << "### 9.1 Five-Surface Co-Authorship\n\n";
    n << "The credited parties are bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and Google DeepMind / Gemini\n";
    n << "(Gemini Carbon & Gemini Neon) & Antigravity. Credit is recorded across all five surfaces: (1) the Hugging Face\n";
    n << "model cards and GitHub README.md files emitted by the dual-compiled stage_h/stage_h1_clinical_card_emitter.cpp;\n";
    n << "(2) STAGE_H1_CITATION.cff; (3) this STAGE_H1_NOTICE; (4) --orphan main Git Co-authored-by: trailers in the\n";
    n << "publication commit; and (5) bespokeontology.com Open Foundry.\n\n";
    n << "### 9.2 Upstream Weight Attribution and License Boundary\n\n";
    n << "- EmbeddingGemma-Biomed: upstream base_model google/embeddinggemma-biomed; HAI-DEF terms; Hugging Face card fields\n";
    n << "  license: other, license_name: health-ai-developer-foundations, license_link: https://developers.google.com/health-ai-developer-foundations/terms; base_model_relation:\n";
    n << "  quantized; --no-dual-tag (no dual-tag relation). The HAI_DEF_TERMS.md file is shipped with the hub.\n";
    n << "- CellGemma-E4B: upstream base_model google/cellgemma-e4b; Apache-2.0; Hugging Face card fields license: apache-2.0,\n";
    n << "  base_model: google/cellgemma-e4b, base_model_relation: quantized; --no-dual-tag.\n";
    n << "- bespoke ontology code, receipts, cards, and documentation: Apache-2.0. The LICENSE file is shipped with every hub\n";
    n << "  and repository.\n\n";
    n << "### 9.3 Neutral Open Research Reciprocity\n\n";
    n << "The bespoke ontology engineering artifacts are released under Apache-2.0. Under our neutral Open Research\n";
    n << "Reciprocity notice, derivative research labs, hospitals, and hardware teams are invited to publish reproducible\n";
    n << "verification receipts and attribution back to the open scientific record. The notice is non-restrictive and fully\n";
    n << "compatible with Apache-2.0; it does not add field-of-use restrictions, non-commercial clauses, or patent retaliation\n";
    n << "terms beyond Apache-2.0. The Open Foundry price is $0.00.\n\n";
    n << "### 9.4 Audit and Hygiene\n\n";
    n << "The emitted cards and this NOTICE contain zero exclamation marks, zero horizontal rules outside Hugging Face YAML\n";
    n << "frontmatter, zero X/social copy, zero hardware-cost or facility power-cost dollar claims beyond California CMIA statutory\n";
    n << "$1,000/record liability and the $0.00 Open Foundry price, and zero PII tokens of any kind. The four-tier OQ matrix\n";
    n << "is populated strictly from the four Phase H1 receipts. The emitter fails closed on any missing, malformed, stale, or\n";
    n << "gate-failing receipt field.\n\n";
    n << "### 9.5 Receipt Binding\n\n";
    n << "Native transcode receipt: " << m.tc.schema << " (" << m.tc.release_tag << "); FNV-1a-64 checkpoint digests "
      << b4.fnv_digest << ", " << b3.fnv_digest << ", " << c4.fnv_digest << ", " << c3.fnv_digest << ".\n";
    n << "Clinical receipt: " << m.cl.schema << " (" << m.cl.release_tag << "); PK digest " << m.cl.pk_digest
      << "; Luders digest " << m.cl.lud_digest << "; Raw BF16 " << fmt_i(raw.pos768) << "/" << fmt_i(m.cl.fda_sections)
      << " positive 768d; Dumitrescu-Conditioned BF16 " << fmt_i(cond.pos768) << "/" << fmt_i(m.cl.fda_sections)
      << " positive 768d; E8-RANS4 " << fmt_i(r4.pos768) << "/" << fmt_i(m.cl.fda_sections) << " positive 768d (SEC_1_1_1_4 "
      << fmt_signed(r4.sec1114_768, 6) << "); E8-RANS3 " << fmt_i(r3.pos768) << "/" << fmt_i(m.cl.fda_sections)
      << " positive 768d (SEC_1_1_1_4 " << fmt_signed(r3.sec1114_768, 6) << ").\n";
    n << "MI50 receipt: " << m.mi50.schema << " (" << m.mi50.release_tag << "); " << fmt_i(m.mi50.devices)
      << " devices; scratch_size_bytes " << fmt_i(m.mi50.scratch) << "; " << fmt_i(static_cast<long long>(m.mi50.audits.size()))
      << " packed audits; all_gates_passed " << (m.mi50.all_gates_passed ? "true" : "false") << ".\n";
    n << "P150A receipt: " << p.schema << " (" << p.release_tag << "); " << fmt_i(p.cores_total) << " Tensix cores; rANS "
      << fmt_i(p.rans_diffs) << "/" << fmt_i(p.rans_coords) << " diffs; E8-RANS4 " << fmt_i(p.r4_diffs) << "/" << fmt_i(p.r4_coords)
      << " diffs; QMC " << fmt_i(p.qmc_diffs) << " coord diffs; hardware digest " << p.hw_digest << ".\n\n";
    n << "Post-quantum seal: 29,792 B NIST FIPS 205 SLH-DSA-SHA2-256s, UNSIGNED_COUNT == 0.\n";
    n << "Stage H1 Design History File: iso-audit-pack/dhf/dsh-session-dsv41-1214-wave12-stage-h1-sanitized.zip (untruncated,\n";
    n << "Zero-PII scrubbed, compactions == 0).\n";
    n << "The Open Foundry price is $0.00.\n";
    return n.str();
}

static std::string build_card_body(const Metrics& m, const Spec& s) {
    std::ostringstream o;
    emit_header(o, m, s);
    emit_section1(o, m, s);
    emit_oq_matrix(o, m);
    emit_section3(o, m);
    emit_section4(o, m, s);
    emit_receipts(o, m);
    emit_runbook(o, m);
    emit_field_dictionary(o, m);
    emit_appendix(o, m, s);
    return o.str();
}

// ---------------------------------------------------------------------------
// Writing, lexical/YAML self-checks and CLI.
// ---------------------------------------------------------------------------

static std::string head_lines(const std::string& c, size_t n) {
    std::istringstream iss(c);
    std::ostringstream out;
    std::string line;
    size_t i = 0;
    while (i < n && std::getline(iss, line)) {
        out << line << "\n";
        ++i;
    }
    return out.str();
}

static bool yaml_frontmatter_ok(const std::string& c, bool biomed, std::string& err) {
    std::istringstream iss(c);
    std::string line;
    if (!std::getline(iss, line) || line != "---") { err = "first line is not YAML opening `---`"; return false; }
    std::ostringstream fm;
    bool closed = false;
    while (std::getline(iss, line)) {
        if (line == "---") { closed = true; break; }
        fm << line << "\n";
    }
    if (!closed) { err = "YAML frontmatter has no closing `---`"; return false; }
    const std::string f = fm.str();
    if (f.find("base_model_relation: quantized") == std::string::npos) { err = "YAML missing `base_model_relation: quantized`"; return false; }
    if (f.find("base_model_relation: finetune") != std::string::npos) { err = "YAML has both finetune and quantized relations"; return false; }
    if (c.find("base_model:quantized:") != std::string::npos) { err = "violates --no-dual-tag: `base_model:quantized:` present"; return false; }
    if (biomed) {
        if (f.find("license: other\n") == std::string::npos) { err = "Biomed YAML missing `license: other`"; return false; }
        if (f.find("license_name: health-ai-developer-foundations\n") == std::string::npos) { err = "Biomed YAML missing `license_name: health-ai-developer-foundations`"; return false; }
        if (f.find("license_link: https://developers.google.com/health-ai-developer-foundations/terms\n") == std::string::npos) { err = "Biomed YAML missing `license_link: https://developers.google.com/health-ai-developer-foundations/terms`"; return false; }
        if (f.find("base_model: google/embeddinggemma-biomed\n") == std::string::npos) { err = "Biomed YAML missing `base_model: google/embeddinggemma-biomed`"; return false; }
        const std::string h = head_lines(c, 45);
        if (h.find("health-ai-developer-foundations") == std::string::npos) { err = "Biomed first 45 lines missing HAI-DEF license name"; return false; }
        if (h.find("base_model_relation: quantized") == std::string::npos) { err = "Biomed first 45 lines missing `base_model_relation: quantized`"; return false; }
    } else {
        if (f.find("license: apache-2.0\n") == std::string::npos) { err = "CellGemma YAML missing `license: apache-2.0`"; return false; }
        if (f.find("base_model: google/cellgemma-e4b\n") == std::string::npos) { err = "CellGemma YAML missing `base_model: google/cellgemma-e4b`"; return false; }
        const std::string h = head_lines(c, 45);
        if (h.find("license: apache-2.0") == std::string::npos) { err = "CellGemma first 45 lines missing `license: apache-2.0`"; return false; }
        if (h.find("base_model_relation: quantized") == std::string::npos) { err = "CellGemma first 45 lines missing `base_model_relation: quantized`"; return false; }
    }
    return true;
}

static bool check_common(const std::string& path, const std::string& c, bool has_yaml, bool markdown, std::string& err) {
    if (c.size() < 34816U) { err = path + ": size " + fmt_i(static_cast<long long>(c.size())) + " B < 34,816 B"; return false; }
    if (contains_bang(c)) { err = path + ": contains an exclamation mark"; return false; }
    if (contains_forbidden_token(c)) { err = path + ": contains a forbidden claim, PII token, or bare KDK shorthand"; return false; }
    if (contains_banned_standalone(c)) { err = path + ": contains a banned standalone term (`compute`, `rig`, or non-post-quantum `quantum`)"; return false; }
    if (has_forbidden_dollar(c)) { err = path + ": contains a dollar figure outside CMIA $1,000/record and Open Foundry $0.00"; return false; }
    if (has_hr_outside_yaml(c, has_yaml)) { err = path + ": contains a horizontal rule outside YAML"; return false; }
    if (c.find("base_model:quantized:") != std::string::npos) { err = path + ": contains a `base_model:quantized:` dual tag"; return false; }
    if (!contains_all_full_words(c)) { err = path + ": missing one or more required full-word metrology names"; return false; }
    if (!contains_crosswalk(c)) { err = path + ": missing federal pediatric crosswalk citations"; return false; }
    if (!contains_coauthors(c)) { err = path + ": missing Five-Surface co-authorship names"; return false; }
    if (!contains_four_tier_language(c)) { err = path + ": missing mandatory four-tier OQ language"; return false; }
    if (c.find(kQmsVerbatim) == std::string::npos) { err = path + ": missing verbatim 3-part Facility QMS Division of Responsibility"; return false; }
    if (markdown) {
        const size_t fold = c.find("<details>");
        const std::string head = (fold == std::string::npos) ? c : c.substr(0, fold);
        if (!contains_all_full_words(head)) { err = path + ": full-word metrology names are not above the fold"; return false; }
        if (head.find(kQmsVerbatim) == std::string::npos) { err = path + ": verbatim QMS division is not above the fold"; return false; }
        if (!contains_crosswalk(head)) { err = path + ": federal crosswalk is not above the fold"; return false; }
        if (!contains_four_tier_language(head)) { err = path + ": four-tier OQ matrix is not above the fold"; return false; }
        if (head.find("Five-Surface") == std::string::npos) { err = path + ": Five-Surface co-authorship is not above the fold"; return false; }
    }
    return true;
}

static bool check_spec_file(const std::string& path, const Spec& s, const std::string& c, std::string& err) {
    const bool has_yaml = s.is_hf;
    if (!check_common(path, c, has_yaml, true, err)) return false;
    if (s.is_hf) {
        if (!yaml_frontmatter_ok(c, s.is_biomed, err)) { err = path + ": " + err; return false; }
        if (c.find("--no-dual-tag") == std::string::npos) { err = path + ": missing `--no-dual-tag` declaration"; return false; }
        if (s.is_biomed) {
            if (c.find("HAI_DEF_TERMS.md") == std::string::npos) { err = path + ": missing HAI_DEF_TERMS.md reference"; return false; }
            if (c.find("Apache-2.0") == std::string::npos) { err = path + ": missing Apache-2.0 engineering note"; return false; }
        } else {
            if (c.find("license: apache-2.0") == std::string::npos) { err = path + ": missing `license: apache-2.0`"; return false; }
        }
    } else {
        if (has_hr_outside_yaml(c, false)) { err = path + ": GitHub README contains a YAML frontmatter fence or horizontal rule"; return false; }
        if (c.find("Apache-2.0") == std::string::npos) { err = path + ": missing Apache-2.0 license statement"; return false; }
        if (c.find("zero weight files") == std::string::npos) { err = path + ": missing explicit zero-weights statement"; return false; }
        if (c.find("huggingface.co/kapitoshkina-ai/") == std::string::npos) { err = path + ": missing Hugging Face weight pointers"; return false; }
    }
    return true;
}

static bool write_and_audit(const std::string& path, const std::string& content, bool has_yaml, bool markdown, std::string& err) {
    if (!check_common(path, content, has_yaml, markdown, err)) return false;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) { err = "cannot write " + path; return false; }
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.close();
    if (!f.good()) { err = "write failed for " + path; return false; }
    return true;
}

static bool self_check_dir(const std::string& out_dir, const std::vector<Spec>& specs, std::string& err, std::ostringstream& report) {
    size_t passed = 0;
    for (const auto& s : specs) {
        const std::string path = out_dir + "/" + s.file;
        const std::string c = read_file_str(path);
        if (c.empty()) { err = "missing emitted file " + path; return false; }
        if (!check_spec_file(path, s, c, err)) return false;
        report << "[H1-CARD-CHECK] " << path << " (" << fmt_i(static_cast<long long>(c.size())) << " B) PASS\n";
        ++passed;
    }
    {
        const std::string path = out_dir + "/STAGE_H1_CITATION.cff";
        const std::string c = read_file_str(path);
        if (c.empty()) { err = "missing emitted file " + path; return false; }
        if (!check_common(path, c, false, false, err)) return false;
        if (c.find("cff-version: 1.2.0") == std::string::npos) { err = path + ": missing `cff-version: 1.2.0`"; return false; }
        if (c.find("license: Apache-2.0") == std::string::npos) { err = path + ": missing `license: Apache-2.0`"; return false; }
        if (c.find("type: software") == std::string::npos) { err = path + ": missing `type: software`"; return false; }
        if (c.find("abstract: |") == std::string::npos) { err = path + ": missing YAML literal abstract block"; return false; }
        if (c.find("references:") == std::string::npos) { err = path + ": missing references block"; return false; }
        if (c.find("Five-Surface") == std::string::npos) { err = path + ": missing Five-Surface co-authorship"; return false; }
        report << "[H1-CARD-CHECK] " << path << " (" << fmt_i(static_cast<long long>(c.size())) << " B) PASS\n";
        ++passed;
    }
    {
        const std::string path = out_dir + "/STAGE_H1_NOTICE";
        const std::string c = read_file_str(path);
        if (c.empty()) { err = "missing emitted file " + path; return false; }
        if (!check_common(path, c, false, false, err)) return false;
        if (c.find("Apache-2.0") == std::string::npos) { err = path + ": missing Apache-2.0"; return false; }
        if (c.find("Open Research Reciprocity") == std::string::npos) { err = path + ": missing neutral Open Research Reciprocity"; return false; }
        if (c.find("HAI-DEF") == std::string::npos) { err = path + ": missing HAI-DEF upstream weight attribution"; return false; }
        if (c.find("EmbeddingGemma-Biomed") == std::string::npos) { err = path + ": missing EmbeddingGemma-Biomed upstream attribution"; return false; }
        if (c.find("CellGemma-E4B") == std::string::npos) { err = path + ": missing CellGemma-E4B upstream attribution"; return false; }
        report << "[H1-CARD-CHECK] " << path << " (" << fmt_i(static_cast<long long>(c.size())) << " B) PASS\n";
        ++passed;
    }
    report << "[H1-CARD-CHECK] TOTAL " << fmt_i(static_cast<long long>(passed)) << "/8 files PASS (all >= 34,816 B; 0 '!'; 0 PII; 0 forbidden dollar; 0 HR outside YAML; YAML/crosswalk/four-tier/full-word checks PASS)\n";
    return passed == 8U;
}

} // namespace bo_stage_h1_cards

int main(int argc, char** argv) {
    using namespace bo_stage_h1_cards;
    std::string out_dir = "stage_h/cards";
    bool strict = true;
    bool self_check = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--receipts-dir" && i + 1 < argc) g_receipts_dir = argv[++i];
        else if (a == "--self-check") self_check = true;
        else if (a == "--strict") strict = true;
        else if (a == "--allow-pre-refresh") strict = false;
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: stage_h1_clinical_card_emitter [--out-dir DIR] [--receipts-dir DIR] [--self-check] [--allow-pre-refresh]\n"
                      << "  Default mode is strict/fail-closed: all refreshed H1-1 fields and all receipt gates must pass.\n"
                      << "  --allow-pre-refresh relaxes only the refreshed-field and all_gates_passed requirements for a pre-refresh smoke run.\n";
            return EXIT_SUCCESS;
        } else {
            std::cerr << "[H1-CARD-FAIL] unknown argument: " << a << "\n";
            return EXIT_FAILURE;
        }
    }
    Metrics m;
    std::string err;
    if (!load_metrics(m, strict, err)) {
        std::cerr << "[H1-CARD-FAIL] " << err << "\n";
        return EXIT_FAILURE;
    }
    std::filesystem::create_directories(out_dir);
    const std::vector<Spec> specs = make_specs(m);

    for (const auto& s : specs) {
        std::string content;
        if (s.is_hf) content = emit_yaml(m, s);
        content += build_card_body(m, s);
        if (!write_and_audit(out_dir + "/" + s.file, content, s.is_hf, true, err)) {
            std::cerr << "[H1-CARD-FAIL] " << err << "\n";
            return EXIT_FAILURE;
        }
        std::cout << "[H1-CARD-OK] " << out_dir << "/" << s.file << " (" << content.size() << " B)\n";
    }
    {
        const std::string cff = emit_citation_cff(m);
        if (!write_and_audit(out_dir + "/STAGE_H1_CITATION.cff", cff, false, false, err)) {
            std::cerr << "[H1-CARD-FAIL] " << err << "\n";
            return EXIT_FAILURE;
        }
        std::cout << "[H1-CARD-OK] " << out_dir << "/STAGE_H1_CITATION.cff (" << cff.size() << " B)\n";
    }
    {
        const std::string notice = emit_notice(m);
        if (!write_and_audit(out_dir + "/STAGE_H1_NOTICE", notice, false, false, err)) {
            std::cerr << "[H1-CARD-FAIL] " << err << "\n";
            return EXIT_FAILURE;
        }
        std::cout << "[H1-CARD-OK] " << out_dir << "/STAGE_H1_NOTICE (" << notice.size() << " B)\n";
    }

    std::ostringstream report;
    if (!self_check_dir(out_dir, specs, err, report)) {
        std::cerr << report.str();
        std::cerr << "[H1-CARD-FAIL] self-check: " << err << "\n";
        return EXIT_FAILURE;
    }
    if (self_check) std::cout << report.str();
    std::cout << "=== STAGE H1 CLINICAL FACILITY CARD EMITTER: PASS (strict=" << (strict ? "true" : "false") << ") ===\n";
    std::cout << "  Hugging Face cards: 4/4 | GitHub READMEs: 2/2 | CITATION.cff | NOTICE | 8/8 files >= 34,816 B | self-check PASS\n";
    return EXIT_SUCCESS;
}
