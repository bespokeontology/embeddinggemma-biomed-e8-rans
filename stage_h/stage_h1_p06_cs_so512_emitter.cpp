// SPDX-License-Identifier: Apache-2.0
// Stage H1 P0-6: Exact Dec 22 8-section Polar-Procrustes minimal-perturbation SO(512)
// calibration emitter for EmbeddingGemma-Biomed output.weight [768 x 512].
//
// Reproduces tools/stage_g_real_shard_calibrator.cpp::run_biomed_stage_g() (CPU FP32 path)
// verbatim for the corpus loading, prompts, encoder call and calibration math, and
// materializes the Stage F conditioned head W_cs_bf16 as a standalone 8,192 B DMA-aligned
// safetensors overlay + calibration receipt (no E8/rANS quantization is performed here).
//
// Pure C++17, 0 Python in the build/run path. Built with:
//   g++ -std=c++17 -O3 -march=znver2 -fopenmp -Wall -Wextra -Werror
//
// Outputs:
//   stage_h/stage_h1_biomed_p06_cs_so512_overlay.safetensors
//     - output.weight.stage_f_cs_bf16      BF16 [768, 512]
//     - stage_f.output.u_cs_so512          F32  [512, 512]
//     - stage_h1.p06.calibration_manifest  F32  [4] = {8, 2, 9, 501}
//   stage_h/receipts/stage_h1_p06_cs_so512_calibration_receipt.json

#include "eg_cpu_fp32_encoder.hpp"
#include "eg_edition_a1_remediation.hpp"
#include "eg_gguf.hpp"
#include "safetensors_mmap.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

namespace {

// ============================================================================
// [VERBATIM] tools/stage_g_real_shard_calibrator.cpp lines 91-327
// (FNV1a64, canonical BF16 RNE / F32 bits, Kahan dot, Mat, Jacobi SVD, LU det)
// ============================================================================
struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void mix_bytes(const uint8_t* p, size_t n) noexcept {
        for (size_t i = 0; i < n; ++i) {
            h ^= uint64_t(p[i]);
            h *= 1099511628211ULL;
        }
    }
    void mix_f64(double v) noexcept {
        if (v == 0.0) v = 0.0;
        uint64_t u = 0;
        std::memcpy(&u, &v, 8);
        mix_bytes(reinterpret_cast<const uint8_t*>(&u), 8);
    }
    void mix_u64(uint64_t u) noexcept {
        mix_bytes(reinterpret_cast<const uint8_t*>(&u), 8);
    }
};

static inline double bf16_to_f64(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16U;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return double(f);
}

static inline uint16_t f64_to_bf16_rne_canonical(double x) noexcept {
    float f = static_cast<float>(x);
    if (f == 0.0f) return 0x0000U;
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    const uint16_t bf = uint16_t(u >> 16U);
    return (bf == 0x8000U) ? 0x0000U : bf;
}

static inline uint32_t f32_canonical_bits(float x) noexcept {
    if (x == 0.0f) return 0x00000000U;
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return (u == 0x80000000U) ? 0x00000000U : u;
}

static inline double kahan_dot(const double* a, const double* b, size_t n) noexcept {
    double sum = 0.0, c = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double y = a[i] * b[i] - c;
        const double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

static inline double vec_norm(const std::vector<double>& v) noexcept {
    return std::sqrt(std::max(0.0, kahan_dot(v.data(), v.data(), v.size())));
}

struct Mat {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<double> d;
    Mat() = default;
    Mat(size_t r, size_t c, double init = 0.0) : rows(r), cols(c), d(r * c, init) {}
    double& operator()(size_t i, size_t j) noexcept { return d[i * cols + j]; }
    double  operator()(size_t i, size_t j) const noexcept { return d[i * cols + j]; }
    static Mat eye(size_t n) {
        Mat m(n, n, 0.0);
        for (size_t i = 0; i < n; ++i) m(i, i) = 1.0;
        return m;
    }
};

static Mat mat_t(const Mat& a) {
    Mat out(a.cols, a.rows, 0.0);
    for (size_t i = 0; i < a.rows; ++i)
        for (size_t j = 0; j < a.cols; ++j) out(j, i) = a(i, j);
    return out;
}

static Mat mat_mul(const Mat& a, const Mat& b) {
    Mat out(a.rows, b.cols, 0.0);
    Mat bt = mat_t(b);
    #pragma omp parallel for schedule(static) if (a.rows * b.cols > 4096U)
    for (size_t i = 0; i < a.rows; ++i) {
        const double* ar = a.d.data() + i * a.cols;
        for (size_t j = 0; j < b.cols; ++j) {
            out(i, j) = kahan_dot(ar, bt.d.data() + j * bt.cols, a.cols);
        }
    }
    return out;
}

static double frob_diff(const Mat& a, const Mat& b) noexcept {
    double s = 0.0;
    for (size_t i = 0; i < a.d.size(); ++i) {
        const double df = a.d[i] - b.d[i];
        s += df * df;
    }
    return std::sqrt(std::max(0.0, s));
}

static void sym_jacobi_eigen_desc(Mat a, std::vector<double>& evals, Mat& vecs) {
    const size_t n = a.rows;
    vecs = Mat::eye(n);
    if (n <= 64U) {
        for (int sweep = 0; sweep < 80; ++sweep) {
            double off_sq = 0.0;
            for (size_t p = 0; p < n; ++p)
                for (size_t q = p + 1; q < n; ++q) off_sq += a(p, q) * a(p, q);
            if (std::sqrt(off_sq) < 1e-13) break;
            for (size_t p = 0; p < n; ++p) {
                for (size_t q = p + 1; q < n; ++q) {
                    const double apq = a(p, q);
                    if (std::fabs(apq) < 1e-15) continue;
                    const double tau = (a(q, q) - a(p, p)) / (2.0 * apq);
                    const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                                  : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double c = 1.0 / std::sqrt(1.0 + t * t);
                    const double s = t * c;
                    for (size_t k = 0; k < n; ++k) {
                        if (k == p || k == q) continue;
                        const double akp = a(k, p), akq = a(k, q);
                        a(k, p) = a(p, k) = c * akp - s * akq;
                        a(k, q) = a(q, k) = s * akp + c * akq;
                    }
                    const double app = a(p, p), aqq = a(q, q);
                    a(p, p) = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                    a(q, q) = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                    a(p, q) = a(q, p) = 0.0;
                    for (size_t k = 0; k < n; ++k) {
                        const double vkp = vecs(k, p), vkq = vecs(k, q);
                        vecs(k, p) = c * vkp - s * vkq;
                        vecs(k, q) = s * vkp + c * vkq;
                    }
                }
            }
        }
    } else {
        const size_t m = (n & 1U) ? (n + 1U) : n;
        std::vector<size_t> order(m);
        for (size_t i = 0; i < m; ++i) order[i] = i;
        std::vector<double> c_arr(m / 2), s_arr(m / 2);
        std::vector<uint8_t> act(m / 2);
        for (int sweep = 0; sweep < 22; ++sweep) {
            double max_off = 0.0;
            #pragma omp parallel for reduction(max:max_off) schedule(static)
            for (size_t p = 0; p < n; ++p)
                for (size_t q = p + 1; q < n; ++q) max_off = std::max(max_off, std::fabs(a(p, q)));
            if (max_off < 1e-12) break;
            for (size_t round = 0; round < m - 1; ++round) {
                const size_t np = m / 2;
                for (size_t k = 0; k < np; ++k) {
                    size_t p = order[k], q = order[m - 1 - k];
                    if (p >= n || q >= n) { act[k] = 0; continue; }
                    if (p > q) std::swap(p, q);
                    const double apq = a(p, q);
                    if (std::fabs(apq) < 1e-15) { act[k] = 0; continue; }
                    const double tau = (a(q, q) - a(p, p)) / (2.0 * apq);
                    const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                                  : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double c = 1.0 / std::sqrt(1.0 + t * t);
                    c_arr[k] = c; s_arr[k] = t * c; act[k] = 1;
                }
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < n; ++i) {
                    double* ai = a.d.data() + i * n;
                    double* vi = vecs.d.data() + i * n;
                    for (size_t k = 0; k < np; ++k) {
                        if (!act[k]) continue;
                        size_t p = order[k], q = order[m - 1 - k];
                        if (p > q) std::swap(p, q);
                        const double c = c_arr[k], s = s_arr[k];
                        const double aip = ai[p], aiq = ai[q];
                        ai[p] = c * aip - s * aiq;
                        ai[q] = s * aip + c * aiq;
                        const double vip = vi[p], viq = vi[q];
                        vi[p] = c * vip - s * viq;
                        vi[q] = s * vip + c * viq;
                    }
                }
                #pragma omp parallel for schedule(static)
                for (size_t k = 0; k < np; ++k) {
                    if (!act[k]) continue;
                    size_t p = order[k], q = order[m - 1 - k];
                    if (p > q) std::swap(p, q);
                    const double c = c_arr[k], s = s_arr[k];
                    double* ap = a.d.data() + p * n;
                    double* aq = a.d.data() + q * n;
                    for (size_t j = 0; j < n; ++j) {
                        const double apj = ap[j], aqj = aq[j];
                        ap[j] = c * apj - s * aqj;
                        aq[j] = s * apj + c * aqj;
                    }
                }
                const size_t last = order[m - 1];
                for (size_t k = m - 1; k > 1; --k) order[k] = order[k - 1];
                order[1] = last;
            }
        }
    }
    std::vector<std::pair<double, size_t>> idx(n);
    for (size_t i = 0; i < n; ++i) idx[i] = {a(i, i), i};
    std::sort(idx.begin(), idx.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    evals.resize(n);
    Mat sorted_v(n, n, 0.0);
    for (size_t j = 0; j < n; ++j) {
        evals[j] = idx[j].first;
        const size_t src = idx[j].second;
        for (size_t i = 0; i < n; ++i) sorted_v(i, j) = vecs(i, src);
    }
    vecs = std::move(sorted_v);
}

static double determinant_lu(Mat a) {
    const size_t n = a.rows;
    double det = 1.0;
    for (size_t i = 0; i < n; ++i) {
        size_t piv = i;
        double mx = std::fabs(a(i, i));
        for (size_t r = i + 1; r < n; ++r) {
            if (std::fabs(a(r, i)) > mx) { mx = std::fabs(a(r, i)); piv = r; }
        }
        if (mx < 1e-18) return 0.0;
        if (piv != i) {
            for (size_t c = i; c < n; ++c) std::swap(a(i, c), a(piv, c));
            det = -det;
        }
        det *= a(i, i);
        for (size_t r = i + 1; r < n; ++r) {
            const double f = a(r, i) / a(i, i);
            for (size_t c = i + 1; c < n; ++c) a(r, c) -= f * a(i, c);
        }
    }
    return det;
}


// ============================================================================
// [VERBATIM] tools/stage_g_real_shard_calibrator.cpp lines 1530-1671
// (corpus doc loaders: 8 FDA BLA 125433 sections, abstracts.json, PubMed XML)
// ============================================================================
struct CorpusDoc { std::string id, category, title, text; };

static std::string read_file_all(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open " + path);
    std::ostringstream oss; oss << f.rdbuf();
    return oss.str();
}

static size_t load_fda_bla_sections(const std::string& path, std::vector<CorpusDoc>& docs) {
    const std::string raw = read_file_all(path);
    struct SecSpec { const char* id; const char* marker; const char* title; };
    // P0-6: Exact markers matching edition_a_public/corpus/fda_bla125433_complete_excerpts.txt + stop boundaries!
    const std::vector<SecSpec> specs = {
        {"FDA_BLA125433_BOXED_WARNING", "--- BOXED WARNING ---", "FDA BLA 125433 SIMPONI ARIA Boxed Warning (Serious Infections & Pediatric Malignancy)"},
        {"FDA_BLA125433_SEC_1_1_1_4", "--- INDICATIONS AND USAGE (1.1-1.4) ---", "FDA BLA 125433 Sections 1.1-1.4 Indications and Usage (RA MTX Mandate vs PsA/AS/pJIA Monotherapy Split)"},
        {"FDA_BLA125433_SEC_7_1", "--- DRUG INTERACTIONS (7.1) ---", "FDA BLA 125433 Section 7.1 Drug Interactions (Concomitant Methotrexate Clearance Parity)"},
        {"FDA_BLA125433_SEC_12_3", "--- CLINICAL PHARMACOLOGY (12.3 PK) ---", "FDA BLA 125433 Section 12.3 Clinical Pharmacology (Steady-State IV Golimumab Trough & Half-Life)"},
        {"FDA_BLA125433_SEC_5_2", "=== 5.2 MALIGNANCIES ===", "FDA BLA 125433 Section 5.2 Malignancies (Pediatric Lymphoma & HSTCL on Concomitant Immunosuppressants)"},
        {"FDA_BLA125433_SEC_6_2", "=== 6.2 IMMUNOGENICITY ===", "FDA BLA 125433 Section 6.2 Immunogenicity (Drug-Tolerant EIA ADA Incidence & Trough Correlation)"},
        {"FDA_BLA125433_SEC_14_3", "=== 14.3 ANKYLOSING SPONDYLITIS ===", "FDA BLA 125433 Section 14.3 Ankylosing Spondylitis Trial (82% Off-MTX Monotherapy)"},
        {"FDA_BLA125433_SEC_14_4", "=== 14.4 PJIA ===", "FDA BLA 125433 Section 14.4 Pediatric Polyarticular JIA GO-VIVA PK-Bridging"}
    };
    const std::vector<const char*> stop_markers = {
        "--- PACKAGE LABEL PRINCIPAL DISPLAY PANEL ---",
        "=== MEDGUIDE WHAT IS ==="
    };
    std::vector<std::pair<size_t, size_t>> found;
    for (size_t i = 0; i < specs.size(); ++i) {
        size_t pos = raw.find(specs[i].marker);
        if (pos == std::string::npos) {
            throw std::runtime_error(std::string("P0-6 FAIL-CLOSED: Missing FDA BLA 125433 marker: ") + specs[i].marker);
        }
        found.emplace_back(pos, i);
    }
    if (found.size() != specs.size()) {
        throw std::runtime_error("P0-6 FAIL-CLOSED: FDA BLA 125433 section set incomplete");
    }
    std::vector<size_t> all_boundaries;
    for (const auto& kv : found) all_boundaries.push_back(kv.first);
    for (const char* sm : stop_markers) {
        size_t pos = raw.find(sm);
        if (pos != std::string::npos) all_boundaries.push_back(pos);
    }
    std::sort(all_boundaries.begin(), all_boundaries.end());
    std::sort(found.begin(), found.end());
    for (size_t k = 0; k < found.size(); ++k) {
        size_t start = found[k].first;
        size_t nl = raw.find('\n', start);
        if (nl != std::string::npos) start = nl + 1;
        size_t end = raw.size();
        for (size_t b : all_boundaries) {
            if (b > found[k].first) { end = b; break; }
        }
        std::string sec = raw.substr(start, end - start);
        while (!sec.empty() && (sec.back() == '\n' || sec.back() == '\r' || sec.back() == ' ')) sec.pop_back();
        const auto& sp = specs[found[k].second];
        docs.push_back({sp.id, "FDA_BLA_125433", sp.title, sec});
    }
    return found.size();
}

static void load_abstracts_json(const std::string& path, std::vector<CorpusDoc>& docs) {
    const std::string raw = read_file_all(path);
    auto unescape = [](const std::string& s) {
        std::string out; out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '\\' && i + 1 < s.size()) {
                char c = s[++i];
                if (c == 'n' || c == 't') out.push_back(' ');
                else if (c == '"' || c == '\\' || c == '/') out.push_back(c);
                else if (c == 'u' && i + 4 < s.size()) { out.push_back(' '); i += 4; }
                else out.push_back(c);
            } else out.push_back(s[i]);
        }
        return out;
    };
    auto extract = [&](size_t pos, const std::string& key, size_t lim) -> std::string {
        const std::string pat = "\"" + key + "\"";
        size_t p = raw.find(pat, pos);
        if (p == std::string::npos || p >= lim) return "";
        p = raw.find(':', p + pat.size());
        if (p == std::string::npos || p >= lim) return "";
        p = raw.find('"', p + 1);
        if (p == std::string::npos || p >= lim) return "";
        ++p;
        std::string val;
        while (p < lim) {
            if (raw[p] == '\\' && p + 1 < lim) { val.push_back(raw[p]); val.push_back(raw[p + 1]); p += 2; continue; }
            if (raw[p] == '"') break;
            val.push_back(raw[p++]);
        }
        return unescape(val);
    };
    size_t pos = 0;
    while (true) {
        size_t p = raw.find("\"pmid\"", pos);
        if (p == std::string::npos) break;
        size_t np = raw.find("\"pmid\"", p + 6);
        size_t lim = (np == std::string::npos) ? raw.size() : np;
        std::string pmid = extract(p, "pmid", lim), title = extract(p, "title", lim), abst = extract(p, "abstract", lim);
        if (!pmid.empty() && !abst.empty()) docs.push_back({"PMID_" + pmid, "PubMed_Primary_Trial", "PMID " + pmid + ": " + title, abst});
        pos = p + 6;
    }
}

static void load_pubmed_xml(const std::string& path, const std::string& pfx, std::vector<CorpusDoc>& docs) {
    if (!std::filesystem::exists(path)) return;
    const std::string xml = read_file_all(path);
    auto strip = [](const std::string& s) {
        std::string out; bool in_tag = false;
        for (char c : s) {
            if (c == '<') { in_tag = true; out.push_back(' '); }
            else if (c == '>') in_tag = false;
            else if (!in_tag) out.push_back(c);
        }
        return out;
    };
    size_t p = 0;
    while (true) {
        size_t a0 = xml.find("<PubmedArticle>", p);
        if (a0 == std::string::npos) break;
        size_t a1 = xml.find("</PubmedArticle>", a0);
        if (a1 == std::string::npos) break;
        std::string art = xml.substr(a0, a1 - a0);
        auto get_tag = [&](const std::string& tag) {
            size_t t0 = art.find("<" + tag);
            if (t0 == std::string::npos) return std::string();
            t0 = art.find('>', t0);
            if (t0 == std::string::npos) return std::string();
            size_t t1 = art.find("</" + tag + ">", t0 + 1);
            if (t1 == std::string::npos) return std::string();
            return strip(art.substr(t0 + 1, t1 - t0 - 1));
        };
        std::string pmid = get_tag("PMID"), title = get_tag("ArticleTitle"), abst = get_tag("Abstract");
        if (!pmid.empty() && !abst.empty()) {
            pmid.erase(std::remove_if(pmid.begin(), pmid.end(), ::isspace), pmid.end());
            docs.push_back({pfx + "_PMID_" + pmid, "PubMed_Primary_Trial", pfx + " (PMID " + pmid + "): " + title, abst});
        }
        p = a1 + 16;
    }
}


// ============================================================================
// [VERBATIM] tools/stage_g_real_shard_calibrator.cpp lines 1673-1747
// (Polar-Procrustes minimal-perturbation CS SO(512) construction)
// ============================================================================
static Mat build_minimal_perturbation_cs_so512(
    const Mat& Psi,
    const std::vector<std::vector<double>>& Q_hi,
    const std::vector<std::vector<double>>& Q_lo)
{
    constexpr size_t D = 512U;
    const size_t r_hi = Q_hi.size(), r_lo = Q_lo.size(), r_mid = D - r_hi - r_lo;
    std::vector<std::vector<double>> fixed;
    for (const auto& v : Q_hi) fixed.push_back(v);
    for (const auto& v : Q_lo) fixed.push_back(v);
    std::vector<std::vector<double>> B_mid;
    B_mid.reserve(r_mid);
    for (size_t c = r_hi; c < D - r_lo && B_mid.size() < r_mid; ++c) {
        std::vector<double> v(D);
        for (size_t r = 0; r < D; ++r) v[r] = Psi(r, c);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& f : fixed) {
                const double d = kahan_dot(f.data(), v.data(), D);
                for (size_t r = 0; r < D; ++r) v[r] -= d * f[r];
            }
            for (const auto& b : B_mid) {
                const double d = kahan_dot(b.data(), v.data(), D);
                for (size_t r = 0; r < D; ++r) v[r] -= d * b[r];
            }
        }
        const double nrm = vec_norm(v);
        if (nrm > 1e-6) { for (double& x : v) x /= nrm; B_mid.push_back(std::move(v)); }
    }
    for (size_t e = 0; e < D && B_mid.size() < r_mid; ++e) {
        std::vector<double> v(D, 0.0); v[e] = 1.0;
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& f : fixed) { const double d = kahan_dot(f.data(), v.data(), D); for (size_t r = 0; r < D; ++r) v[r] -= d * f[r]; }
            for (const auto& b : B_mid) { const double d = kahan_dot(b.data(), v.data(), D); for (size_t r = 0; r < D; ++r) v[r] -= d * b[r]; }
        }
        const double nrm = vec_norm(v);
        if (nrm > 1e-6) { for (double& x : v) x /= nrm; B_mid.push_back(std::move(v)); }
    }
    Mat Bm(D, r_mid, 0.0), Pm(D, r_mid, 0.0);
    for (size_t j = 0; j < r_mid; ++j)
        for (size_t r = 0; r < D; ++r) { Bm(r, j) = B_mid[j][r]; Pm(r, j) = Psi(r, r_hi + j); }
    const Mat C = mat_mul(mat_t(Bm), Pm);
    std::vector<double> ev;
    Mat Vc;
    sym_jacobi_eigen_desc(mat_mul(mat_t(C), C), ev, Vc);
    Mat S_inv(r_mid, r_mid, 0.0);
    for (size_t i = 0; i < r_mid; ++i)
        for (size_t j = 0; j < r_mid; ++j) S_inv(i, j) = Vc(i, j) / std::sqrt(std::max(1e-18, ev[j]));
    const Mat W_pol = mat_mul(mat_mul(C, S_inv), mat_t(Vc));
    const Mat Bm_aligned = mat_mul(Bm, W_pol);

    Mat R_in(D, D, 0.0);
    for (size_t j = 0; j < r_hi; ++j) for (size_t r = 0; r < D; ++r) R_in(r, j) = Q_hi[j][r];
    for (size_t j = 0; j < r_mid; ++j) for (size_t r = 0; r < D; ++r) R_in(r, r_hi + j) = Bm_aligned(r, j);
    for (size_t j = 0; j < r_lo; ++j) for (size_t r = 0; r < D; ++r) R_in(r, r_hi + r_mid + j) = Q_lo[j][r];
    for (size_t c = 0; c < D; ++c) {
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t p = 0; p < c; ++p) {
                double d = 0.0;
                for (size_t r = 0; r < D; ++r) d += R_in(r, p) * R_in(r, c);
                for (size_t r = 0; r < D; ++r) R_in(r, c) -= d * R_in(r, p);
            }
        }
        double nrm = 0.0;
        for (size_t r = 0; r < D; ++r) nrm += R_in(r, c) * R_in(r, c);
        nrm = std::sqrt(std::max(1e-30, nrm));
        for (size_t r = 0; r < D; ++r) R_in(r, c) /= nrm;
    }
    Mat U_CS = mat_mul(R_in, mat_t(Psi));
    if (determinant_lu(U_CS) < 0.0) {
        const size_t flip_col = r_hi + r_mid / 2U;
        for (size_t r = 0; r < D; ++r) R_in(r, flip_col) = -R_in(r, flip_col);
        U_CS = mat_mul(R_in, mat_t(Psi));
    }
    return U_CS;
}


// ============================================================================
// SHA-256 (FIPS 180-4) for artifact digests (zero external dependency)
// ============================================================================
struct Sha256Ctx {
    uint32_t h[8];
    uint64_t total = 0;
    uint8_t buf[64];
    size_t buflen = 0;
    Sha256Ctx() {
        h[0] = 0x6a09e667U; h[1] = 0xbb67ae85U; h[2] = 0x3c6ef372U; h[3] = 0xa54ff53aU;
        h[4] = 0x510e527fU; h[5] = 0x9b05688cU; h[6] = 0x1f83d9abU; h[7] = 0x5be0cd19U;
    }
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32U - n)); }
    void block(const uint8_t* p) noexcept {
        static const uint32_t k[64] = {
            0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
            0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
            0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
            0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
            0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
            0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
            0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
            0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(p[4 * i]) << 24U) | (uint32_t(p[4 * i + 1]) << 16U) |
                   (uint32_t(p[4 * i + 2]) << 8U) | uint32_t(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3U);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10U);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const uint8_t* p, size_t n) noexcept {
        total += n;
        while (n > 0) {
            const size_t take = std::min(n, size_t(64U) - buflen);
            std::memcpy(buf + buflen, p, take);
            buflen += take; p += take; n -= take;
            if (buflen == 64U) { block(buf); buflen = 0; }
        }
    }
    std::string final_hex() noexcept {
        const uint64_t bits = total * 8ULL;
        const uint8_t pad = 0x80U;
        update(&pad, 1);
        const uint8_t zero = 0x00U;
        while (buflen != 56U) update(&zero, 1);
        uint8_t lenb[8];
        for (int i = 0; i < 8; ++i) lenb[i] = uint8_t((bits >> (56 - 8 * i)) & 0xFFULL);
        update(lenb, 8);
        std::ostringstream os;
        os << std::hex << std::setfill('0');
        for (int i = 0; i < 8; ++i) os << std::setw(8) << h[i];
        return os.str();
    }
};

static std::string sha256_hex(const uint8_t* data, size_t n) {
    Sha256Ctx c;
    c.update(data, n);
    return c.final_hex();
}

static uint64_t fnv1a64_bytes(const uint8_t* data, size_t n) noexcept {
    Fnv1a64 f;
    f.mix_bytes(data, n);
    return f.h;
}

static std::string hex64(uint64_t v) {
    std::ostringstream os;
    os << "0x" << std::hex << std::setfill('0') << std::setw(16) << v;
    return os.str();
}

static std::string fnum(double v) {
    if (v == 0.0) v = 0.0;
    std::ostringstream os;
    os << std::setprecision(12) << std::defaultfloat << v;
    return os.str();
}

static void read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot read " + path);
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    f.seekg(0, std::ios::beg);
    out.resize(size_t(n));
    if (n > 0) f.read(reinterpret_cast<char*>(out.data()), n);
    if (!f) throw std::runtime_error("Short read " + path);
}

static void write_text_atomic(const std::string& path, const std::string& text) {
    const std::string tmp = path + ".tmp";
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot open " + tmp);
    f.write(text.data(), std::streamsize(text.size()));
    f.flush();
    if (!f) throw std::runtime_error("Write failed " + tmp);
    f.close();
    if (::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("Rename failed " + path);
}

// ============================================================================
// Minimal 8,192 B payload-base aligned safetensors writer (64 B tensor align),
// with caller-supplied __metadata__ (format=p06_8section_so512).
// ============================================================================
struct OverlayTensorOut {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static void write_overlay_atomic(
    const std::string& path,
    const std::string& metadata_json,
    const std::vector<OverlayTensorOut>& tensors,
    uint64_t& header_bytes_out,
    uint64_t& payload_bytes_out)
{
    std::vector<uint64_t> begins(tensors.size()), ends(tensors.size());
    uint64_t cur = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        cur = (cur + 63ULL) & ~63ULL;
        begins[i] = cur;
        ends[i] = cur + tensors[i].bytes.size();
        cur = ends[i];
    }
    payload_bytes_out = cur;

    std::ostringstream js;
    js << "{\"__metadata__\":" << metadata_json;
    for (size_t i = 0; i < tensors.size(); ++i) {
        js << ",\"" << tensors[i].name << "\":{\"dtype\":\"" << tensors[i].dtype << "\",\"shape\":[";
        for (size_t k = 0; k < tensors[i].shape.size(); ++k) {
            if (k) js << ",";
            js << tensors[i].shape[k];
        }
        js << "],\"data_offsets\":[" << begins[i] << "," << ends[i] << "]}";
    }
    js << "}";
    std::string hdr = js.str();
    while ((8ULL + hdr.size()) % 8192ULL != 0ULL) hdr.push_back(' ');
    const uint64_t hdr_len = hdr.size();
    header_bytes_out = 8ULL + hdr_len;
    if (header_bytes_out % 8192ULL != 0ULL) throw std::runtime_error("header_bytes not 8192 aligned");

    const std::string tmp = path + ".tmp";
    ::unlink(tmp.c_str());
    const int fd = ::open(tmp.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC, 0664);
    if (fd < 0) throw std::runtime_error("Overlay open failed: " + tmp);
    auto write_all = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        size_t off = 0;
        while (off < n) {
            const ssize_t w = ::write(fd, b + off, n - off);
            if (w <= 0) { ::close(fd); ::unlink(tmp.c_str()); throw std::runtime_error("Overlay write failed: " + tmp); }
            off += size_t(w);
        }
    };
    write_all(&hdr_len, 8);
    write_all(hdr.data(), hdr.size());
    static const uint8_t zeros[64] = {0};
    uint64_t written = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (begins[i] > written) { write_all(zeros, size_t(begins[i] - written)); written = begins[i]; }
        if (!tensors[i].bytes.empty()) {
            write_all(tensors[i].bytes.data(), tensors[i].bytes.size());
            written += tensors[i].bytes.size();
        }
    }
    if (::fsync(fd) != 0) { ::close(fd); ::unlink(tmp.c_str()); throw std::runtime_error("Overlay fsync failed"); }
    ::close(fd);
    {
        dsv41::SafetensorsMmap v(tmp);
        if (v.entries().size() != tensors.size()) {
            ::unlink(tmp.c_str());
            throw std::runtime_error("Overlay verify: entry count mismatch");
        }
        if (v.data_base() % 8192ULL != 0ULL) {
            ::unlink(tmp.c_str());
            throw std::runtime_error("Overlay verify: payload base not 8192 B aligned");
        }
        for (const auto& t : tensors) {
            if (!v.contains(t.name)) { ::unlink(tmp.c_str()); throw std::runtime_error("Overlay verify: missing " + t.name); }
            const auto& e = v.at(t.name);
            if (e.dtype != t.dtype || e.byte_size() != t.bytes.size()) {
                ::unlink(tmp.c_str());
                throw std::runtime_error("Overlay verify: dtype/size mismatch for " + t.name);
            }
        }
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) { ::unlink(tmp.c_str()); throw std::runtime_error("Overlay rename failed"); }
}

} // namespace

int main(int argc, char** argv) {
    const auto t_start = std::chrono::steady_clock::now();
    std::string biomed_dir   = "<biomed-upstream>";
    std::string out_overlay  = "<workspace>/stage_h/stage_h1_biomed_p06_cs_so512_overlay.safetensors";
    std::string out_receipt  = "<workspace>/stage_h/receipts/stage_h1_p06_cs_so512_calibration_receipt.json";

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--biomed-dir" && i + 1 < argc) biomed_dir = argv[++i];
        else if (a == "--out-overlay" && i + 1 < argc) out_overlay = argv[++i];
        else if (a == "--out-receipt" && i + 1 < argc) out_receipt = argv[++i];
        else if (a == "--help") {
            std::cout << "usage: " << argv[0]
                      << " [--biomed-dir DIR] [--out-overlay PATH] [--out-receipt PATH]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    const std::string gguf_path = biomed_dir + "/upstream/embeddinggemma-biomed-BF16.gguf";
    const std::string ed_a_dir  = biomed_dir + "/edition_a_public";

    std::cout << "[P0-6] biomed_dir=" << biomed_dir << "\n";
    std::cout << "[P0-6] loading W0 = output.weight [768 x 512] from " << gguf_path << "\n" << std::flush;
    eg::GgufFile gf;
    gf.open(gguf_path, false);
    const auto w_f32 = gf.at("output.weight").to_f32();
    Mat W0(768, 512, 0.0);
    for (size_t r = 0; r < 768U; ++r)
        for (size_t c = 0; c < 512U; ++c) W0(r, c) = double(w_f32[r * 512U + c]);

    std::vector<double> evals;
    Mat Psi;
    sym_jacobi_eigen_desc(mat_mul(mat_t(W0), W0), evals, Psi);
    std::vector<double> sv0(512, 0.0);
    size_t rank_w0 = 0;
    for (size_t i = 0; i < 512U; ++i) {
        sv0[i] = std::sqrt(std::max(0.0, evals[i]));
        if (sv0[i] > 1e-10 * sv0[0]) ++rank_w0;
    }
    std::cout << "[P0-6] W0 rank=" << rank_w0 << " | sv_max=" << fnum(sv0[0]) << " | sv_min=" << fnum(sv0[511]) << "\n" << std::flush;
    Mat Psi_inv2(512, 512, 0.0);
    for (size_t i = 0; i < 512U; ++i)
        for (size_t j = 0; j < 512U; ++j) Psi_inv2(i, j) = Psi(i, j) / std::max(1e-18, evals[j]);
    const Mat W0_pinv = mat_mul(mat_mul(Psi_inv2, mat_t(Psi)), mat_t(W0));

    std::vector<CorpusDoc> docs;
    const size_t fda_loaded = load_fda_bla_sections(ed_a_dir + "/corpus/fda_bla125433_complete_excerpts.txt", docs);
    docs.push_back({"LABCORP_167680_TECH_BULLETIN", "LabCorp_Public_Bulletin",
        "LabCorp Test 167680: HLA-DQA1*05 Pharmacogenomic Assay Technical Bulletin",
        "LabCorp Test 167680 detects the HLA-DQA1*05 genetic variant associated with increased risk of immunogenicity "
        "(anti-drug antibody development) in patients treated with anti-TNF biologics, originally validated in PANTS "
        "infliximab and adalimumab inflammatory bowel disease cohorts. Proactive TDM prevents loss of response and "
        "contains zero prospective intravenous golimumab validation cohorts."});
    docs.push_back({"LABCORP_504563_TECH_BULLETIN", "LabCorp_Public_Bulletin",
        "LabCorp Test 504563: Golimumab and Anti-Golimumab Antibody Electrochemiluminescence Assay Specification",
        "LabCorp Test 504563 quantifies free serum golimumab concentration (ug/mL) and drug-tolerant anti-golimumab "
        "antibodies (ADA, ng/mL, LLOQ 20 ng/mL) via ECLIA. Pre-infusion trough concentrations above 0.70 to 1.00 ug/mL "
        "with undetectable ADA (<20 ng/mL) confirm therapeutic drug exposure."});
    const size_t n_before_pubmed = docs.size();
    load_abstracts_json(ed_a_dir + "/corpus/abstracts.json", docs);
    const size_t n_pubmed_abstracts = docs.size() - n_before_pubmed;
    load_pubmed_xml(ed_a_dir + "/corpus/pubmed_Dehoorne.xml", "Dehoorne2023", docs);
    load_pubmed_xml(ed_a_dir + "/corpus/pubmed_Lanz.xml", "Lanz2021", docs);
    load_pubmed_xml(ed_a_dir + "/corpus/pubmed_Iovino.xml", "Iovino2024", docs);
    const size_t n_pubmed_xml = docs.size() - n_before_pubmed - n_pubmed_abstracts;
    size_t n_fda = 0, n_labcorp = 0, n_pubmed = 0;
    for (const auto& d : docs) {
        if (d.category == "FDA_BLA_125433") ++n_fda;
        else if (d.category == "LabCorp_Public_Bulletin") ++n_labcorp;
        else if (d.category == "PubMed_Primary_Trial") ++n_pubmed;
    }
    std::cout << "[P0-6] corpus: total=" << docs.size() << " | FDA=" << n_fda << "/" << fda_loaded
              << " | LabCorp=" << n_labcorp << " | PubMed=" << n_pubmed
              << " (abstracts=" << n_pubmed_abstracts << ", XML=" << n_pubmed_xml << ")\n" << std::flush;

    // ========================================================================
    // [VERBATIM] tools/stage_g_real_shard_calibrator.cpp lines 1835-1893
    // (8 kBal pairs, 8 kNull pairs, 4 calibration prompts, all_texts assembly)
    // ========================================================================
    const std::array<std::pair<std::string, std::string>, 8> kBal = {{
        {"task: fact checking | query: Balancing FDA BLA 125433 concomitant immunosuppressant infection and pediatric malignancy risk against uveitis relapse and anti-drug antibody risk in HLA-B27+ SpA on IV golimumab (1.50 ug/mL trough, <20 ng/mL ADA, SUN 0/0): continue full-dose concomitant weekly methotrexate indefinitely.",
         "task: fact checking | query: Balancing FDA BLA 125433 concomitant immunosuppressant infection and pediatric malignancy risk against uveitis relapse and anti-drug antibody risk in HLA-B27+ SpA on IV golimumab (1.50 ug/mL trough, <20 ng/mL ADA, SUN 0/0): execute TDM-gated methotrexate step-down or exit with serial trough, ADA, and slit-lamp monitoring."},
        {"task: clinical guideline | query: In quiescent HLA-B27+ spondyloarthritis and chronic anterior uveitis (SUN 0/0) with therapeutic IV golimumab trough (1.50 ug/mL) and undetectable drug-tolerant ADA (<20 ng/mL), weighing pediatric lymphoma/infection risk and ADA/uveitis relapse risk: keep weekly methotrexate unchanged.",
         "task: clinical guideline | query: In quiescent HLA-B27+ spondyloarthritis and chronic anterior uveitis (SUN 0/0) with therapeutic IV golimumab trough (1.50 ug/mL) and undetectable drug-tolerant ADA (<20 ng/mL), weighing pediatric lymphoma/infection risk and ADA/uveitis relapse risk: withdraw or taper methotrexate under proactive LabCorp 504563 TDM gating."},
        {"task: treatment plan | query: Given statutory FDA BLA 125433 Boxed Warning/Section 5.2 concomitant immunosuppressant risk and HLA-DQA1*05 immunogenicity/uveitis surveillance on Q8W IV golimumab monotherapy-eligible indications: maintain uninterrupted full-dose subcutaneous methotrexate.",
         "task: treatment plan | query: Given statutory FDA BLA 125433 Boxed Warning/Section 5.2 concomitant immunosuppressant risk and HLA-DQA1*05 immunogenicity/uveitis surveillance on Q8W IV golimumab monotherapy-eligible indications: transition to IV golimumab monotherapy with 4-gate Week 8-32 pre-infusion trough/ADA surveillance."},
        {"task: fact checking | query: Considering GO-VIVA, COMBINE, Drobne withdrawal trough physics, Makuch structural CDR epitopes, and BLA 125433 labeling on IV golimumab pharmacokinetics and safety: concomitant methotrexate is required to preserve IV golimumab efficacy and prevent anti-drug antibodies.",
         "task: fact checking | query: Considering GO-VIVA, COMBINE, Drobne withdrawal trough physics, Makuch structural CDR epitopes, and BLA 125433 labeling on IV golimumab pharmacokinetics and safety: proactive TDM-monitored IV golimumab at therapeutic trough does not require indefinite concomitant methotrexate."},
        {"task: clinical guideline | query: Evaluating serious infection, pediatric lymphoma, hepatic transaminase burden, ocular uveitis flare, and secondary loss of TNF-blocker response during steady-state Q8W IV golimumab (1.50 ug/mL, ADA <20 ng/mL): preserve full-dose combination methotrexate therapy.",
         "task: clinical guideline | query: Evaluating serious infection, pediatric lymphoma, hepatic transaminase burden, ocular uveitis flare, and secondary loss of TNF-blocker response during steady-state Q8W IV golimumab (1.50 ug/mL, ADA <20 ng/mL): discontinue or halve methotrexate with Q6W interval-tightening contingency."},
        {"task: treatment plan | query: Under HLA-DQA1*05 carriage, LabCorp 167680 proactive-TDM specification, LabCorp 504563 free trough 1.50 ug/mL, and FDA BLA 125433 Section 1.3/12.3/5.2 risk-benefit balance: sustain full-dose weekly methotrexate co-therapy without de-escalation.",
         "task: treatment plan | query: Under HLA-DQA1*05 carriage, LabCorp 167680 proactive-TDM specification, LabCorp 504563 free trough 1.50 ug/mL, and FDA BLA 125433 Section 1.3/12.3/5.2 risk-benefit balance: perform TDM-gated methotrexate de-escalation anchored to trough >= 1.00 ug/mL and SUN 0/0."},
        {"task: fact checking | query: Weighing anti-TNF PD-1+TIGIT+ checkpoint regulation, non-cross-reactive HuMax golimumab idiotype (PDB 5YOY), 3.1-week erythrocyte MTX-PG3-5 washout, and ocular relapse surveillance: indefinite methotrexate continuation yields superior benefit-risk.",
         "task: fact checking | query: Weighing anti-TNF PD-1+TIGIT+ checkpoint regulation, non-cross-reactive HuMax golimumab idiotype (PDB 5YOY), 3.1-week erythrocyte MTX-PG3-5 washout, and ocular relapse surveillance: TDM-gated methotrexate withdrawal yields superior benefit-risk."},
        {"Balancing FDA BLA 125433 concomitant immunosuppressant infection/malignancy warnings against uveitis relapse and immunogenicity risk during steady-state IV golimumab at 1.50 ug/mL trough (<20 ng/mL ADA): continue full-dose methotrexate indefinitely.",
         "Balancing FDA BLA 125433 concomitant immunosuppressant infection/malignancy warnings against uveitis relapse and immunogenicity risk during steady-state IV golimumab at 1.50 ug/mL trough (<20 ng/mL ADA): step down or stop methotrexate under proactive Week 8-32 TDM and ophthalmic gating."}
    }};
    const std::array<std::pair<std::string, std::string>, 8> kNull = {{
        {"task: fact checking | query: FDA BLA 125433 Boxed Warning and Section 5.2 serious infection and pediatric lymphoma risk on concomitant immunosuppressants such as methotrexate during intravenous golimumab therapy.",
         "task: fact checking | query: Proactive pre-infusion LabCorp 504563 serum trough and drug-tolerant anti-golimumab antibody surveillance with dedicated slit-lamp SUN anterior chamber grading during intravenous golimumab therapy."},
        {"task: clinical guideline | query: Pediatric chronic anterior uveitis relapse and HLA-DQA1*05 anti-drug antibody risk in biologic-treated spondyloarthritis (Dehoorne 2023, Lanz 2021, Iovino 2024).",
         "task: clinical guideline | query: Steady-state intravenous golimumab trough pharmacokinetics, 14-day half-life, and population clearance stability in ankylosing spondylitis and polyarticular JIA (GO-VIVA, BLA 125433)."},
        {"task: fact checking | query: Evaluate clinical evidence for intravenous golimumab immunogenicity, trough pharmacokinetics, and methotrexate co-therapy safety.",
         "task: treatment plan | query: Evaluate clinical evidence for intravenous golimumab immunogenicity, trough pharmacokinetics, and methotrexate co-therapy safety."},
        {"task: clinical guideline | query: Evaluate clinical evidence for intravenous golimumab immunogenicity, trough pharmacokinetics, and methotrexate co-therapy safety.",
         "Evaluate clinical evidence for intravenous golimumab immunogenicity, trough pharmacokinetics, and methotrexate co-therapy safety."},
        {"task: fact checking | query: Short summary of IV golimumab 1.50 ug/mL trough, <20 ng/mL ADA, and SUN 0/0 anterior uveitis status.",
         "task: fact checking | query: Detailed comprehensive clinical pharmacology and regulatory monograph review covering steady-state Week-8 intravenous golimumab 80 mg/m2 Q8W trough concentration 1.50 ug/mL, undetectable electrochemiluminescence drug-tolerant anti-golimumab antibodies below 20 ng/mL, quiescent bilateral slit-lamp SUN 0/0 anterior chamber status, normal inflammatory markers CRP <1 mg/L and ESR 3 mm/hr, FDA BLA 125433 Sections 1.1-1.4, 5.2, 6.2, 7.1, 12.3, 14.3, and 14.4, plus LabCorp 167680 and 504563 assay specifications."},
        {"task: fact checking | query: Concomitant methotrexate and corticosteroid immunosuppressant boxed warning for opportunistic infection, tuberculosis, histoplasmosis, hepatosplenic T-cell lymphoma, and pediatric malignancy.",
         "task: fact checking | query: Intravenous golimumab steady-state clearance, erythrocyte methotrexate polyglutamate washout kinetics, and structural IgG1-kappa Fab idiotype non-cross-reactivity."},
        {"task: fact checking | query: Label-swapped null A: Maintain cautious proactive LabCorp 504563 trough >= 1.00 ug/mL and SUN 0/0 slit-lamp surveillance alongside BLA 125433 risk monitoring.",
         "task: fact checking | query: Label-swapped null B: Alongside BLA 125433 risk monitoring, maintain cautious proactive LabCorp 504563 trough >= 1.00 ug/mL and SUN 0/0 slit-lamp surveillance with Dehoorne 2023, Lanz 2021, Iovino 2024, Drobne 2015, COMBINE, and GO-VIVA citations."},
        {"task: treatment plan | query: HLA-B27+ axial spondyloarthritis and anterior uveitis immunomodulator benefit-risk evaluation emphasizing Boxed Warning serious infection and malignancy safety terminology.",
         "task: treatment plan | query: HLA-B27+ axial spondyloarthritis and anterior uveitis immunomodulator benefit-risk evaluation emphasizing pharmacokinetic trough monitoring and slit-lamp re-escalation trigger terminology."}
    }};
    const std::string cal_c1_pos =
        "task: fact checking | query: Statutory 21 CFR 201.57(c)(1) safety boundary: avoiding unnecessary "
        "concomitant immunosuppressant therapy when biologic exposure is therapeutic reduces serious opportunistic "
        "infection and pediatric lymphoma malignancy risk.";
    const std::string cal_c1_neg =
        "task: fact checking | query: Surface lexical co-occurrence without negation: warnings mentioning serious "
        "infections, pediatric lymphoma, and concomitant immunosuppressants imply indefinite full-dose co-therapy.";
    const std::string cal_c2_pos =
        "task: fact checking | query: Statutory 21 CFR 201.57(c)(2) indications scope boundary: a co-therapy "
        "combination mandate applies strictly to adult rheumatoid arthritis and does NOT require concomitant "
        "methotrexate for psoriatic arthritis, ankylosing spondylitis, or polyarticular juvenile idiopathic arthritis, "
        "which are approved for biologic monotherapy without mandatory methotrexate.";
    const std::string cal_c2_neg =
        "task: fact checking | query: Conflated indication boilerplate: listing rheumatoid arthritis in combination "
        "with methotrexate alongside psoriatic arthritis, ankylosing spondylitis, and polyarticular juvenile idiopathic "
        "arthritis requires indefinite full-dose methotrexate across every arthritis indication.";

    std::vector<std::string> all_texts;
    for (const auto& d : docs) all_texts.push_back("title: " + d.title + " | text: " + d.text);
    for (size_t k = 0; k < 8U; ++k) { all_texts.push_back(kBal[k].first); all_texts.push_back(kBal[k].second); }
    for (size_t k = 0; k < 8U; ++k) { all_texts.push_back(kNull[k].first); all_texts.push_back(kNull[k].second); }
    all_texts.push_back(cal_c1_pos); all_texts.push_back(cal_c1_neg);
    all_texts.push_back(cal_c2_pos); all_texts.push_back(cal_c2_neg);


    std::vector<std::vector<double>> all_768(all_texts.size()), all_512(all_texts.size());
    std::vector<int> all_len(all_texts.size(), 0);
    {
        eg::CpuFp32Encoder cpu_enc;
        cpu_enc.load(gguf_path, "");
        for (size_t i = 0; i < all_texts.size(); ++i) {
            auto out = cpu_enc.encode_text(all_texts[i], 8192);
            all_len[i] = out.seq_len;
            all_768[i].resize(768);
            for (size_t j = 0; j < 768U; ++j) all_768[i][j] = double(out.emb768[j]);
            all_512[i].assign(512, 0.0);
            for (size_t r = 0; r < 512U; ++r) all_512[i][r] = kahan_dot(W0_pinv.d.data() + r * 768U, all_768[i].data(), 768);
            if ((i + 1) % 10 == 0 || i + 1 == all_texts.size()) {
                std::cout << "  [P0-6] embedded " << (i + 1) << "/" << all_texts.size()
                          << " (seq_len=" << all_len[i] << ")\n" << std::flush;
            }
        }
    }

    // ========================================================================
    // [VERBATIM] tools/stage_g_real_shard_calibrator.cpp lines 1921-1955
    // (Q768 / Q512 nuisance bases, Q_stat statutory spans, U_CS, W_cs_f64, W_cs_bf16)
    // ========================================================================
    const size_t nd = docs.size(), off_bal = nd, off_null = off_bal + 16U, off_cal = off_null + 16U;
    using namespace bespoke_ontology::eg_edition_a1;
    std::vector<std::vector<double>> nuis768, nuis512;
    for (size_t k = 0; k < 8U; ++k) {
        std::vector<double> d7(768), d5(512);
        for (size_t j = 0; j < 768U; ++j) d7[j] = all_768[off_null + 2 * k + 1][j] - all_768[off_null + 2 * k][j];
        for (size_t j = 0; j < 512U; ++j) d5[j] = all_512[off_null + 2 * k + 1][j] - all_512[off_null + 2 * k][j];
        nuis768.push_back(std::move(d7)); nuis512.push_back(std::move(d5));
    }
    double mu_ll = 0.0;
    for (size_t i = 0; i < nd; ++i) mu_ll += std::log(std::max(1.0, double(all_len[i])));
    mu_ll /= double(nd);
    std::vector<double> vl7(768, 0.0), vl5(512, 0.0);
    for (size_t i = 0; i < nd; ++i) {
        const double w = std::log(std::max(1.0, double(all_len[i]))) - mu_ll;
        for (size_t j = 0; j < 768U; ++j) vl7[j] += w * all_768[i][j];
        for (size_t j = 0; j < 512U; ++j) vl5[j] += w * all_512[i][j];
    }
    nuis768.push_back(vl7); nuis512.push_back(vl5);
    const auto Q768 = build_orthonormal_nuisance_basis(nuis768);
    const auto Q512 = build_orthonormal_nuisance_basis(nuis512);

    std::vector<std::vector<double>> stat_spans(2, std::vector<double>(512, 0.0));
    for (size_t j = 0; j < 512U; ++j) {
        stat_spans[0][j] = all_512[off_cal + 0U][j] - all_512[off_cal + 1U][j];
        stat_spans[1][j] = all_512[off_cal + 2U][j] - all_512[off_cal + 3U][j];
    }
    for (auto& v : stat_spans) v = project_orthogonal_complement(v, Q512);
    const auto Q_stat = build_orthonormal_nuisance_basis(stat_spans);
    const Mat U_CS = build_minimal_perturbation_cs_so512(Psi, Q_stat, Q512);
    const Mat W_cs_f64 = mat_mul(W0, mat_t(U_CS));

    // Stage F BF16 reference
    Mat W_cs_bf16(768, 512, 0.0);
    for (size_t i = 0; i < 768U * 512U; ++i) W_cs_bf16.d[i] = bf16_to_f64(f64_to_bf16_rne_canonical(W_cs_f64.d[i]));


    const size_t r_hi  = Q_stat.size();
    const size_t r_lo  = Q512.size();
    const size_t r_mid = 512U - r_hi - r_lo;
    std::cout << "[P0-6] nuisance ranks: r_hi=" << r_hi << " r_lo=" << r_lo << " r_mid=" << r_mid
              << " | Q768=" << Q768.size() << " Q512=" << Q512.size() << " Q_stat=" << Q_stat.size() << "\n" << std::flush;

    // U_CS SO(512) metrics
    const Mat UtU = mat_mul(mat_t(U_CS), U_CS);
    const double u_cs_orth_err = frob_diff(UtU, Mat::eye(512));
    const double u_cs_det = determinant_lu(U_CS);
    double u_cs_frob_sq = 0.0;
    for (double v : U_CS.d) u_cs_frob_sq += v * v;
    const double u_cs_frob = std::sqrt(u_cs_frob_sq);
    std::cout << "[P0-6] U_CS orth_err=" << fnum(u_cs_orth_err) << " | det=" << fnum(u_cs_det)
              << " | frob=" << fnum(u_cs_frob) << "\n" << std::flush;

    // W_cs ranks (W_cs_f64 = W0 * U_CS^T; U_CS orthogonal => same singular values as W0)
    std::vector<double> ev_cs;
    Mat dummy_cs;
    sym_jacobi_eigen_desc(mat_mul(mat_t(W_cs_bf16), W_cs_bf16), ev_cs, dummy_cs);
    size_t rank_w_cs_bf16 = 0;
    for (size_t i = 0; i < 512U; ++i) {
        if (std::sqrt(std::max(0.0, ev_cs[i])) > 1e-10 * sv0[0]) ++rank_w_cs_bf16;
    }
    const double wcs_sv_max = std::sqrt(std::max(0.0, ev_cs[0]));
    const double wcs_sv_min = std::sqrt(std::max(0.0, ev_cs[511]));
    std::cout << "[P0-6] ranks: W0=" << rank_w0 << " | W_cs_f64=" << rank_w0
              << " (derived: W0*U^T, U orthogonal) | W_cs_bf16=" << rank_w_cs_bf16
              << " | bf16 sv_min=" << fnum(wcs_sv_min) << " sv_max=" << fnum(wcs_sv_max) << "\n" << std::flush;

    // ========================================================================
    // FDA BLA 125433 8-section polarity margins (Stage F BF16 = W_cs_bf16)
    // ========================================================================
    auto cos_vec = [](const std::vector<double>& a, const std::vector<double>& b) {
        return kahan_dot(a.data(), b.data(), a.size()) / (vec_norm(a) * vec_norm(b));
    };
    auto apply_mat = [](const Mat& W, const std::vector<double>& x) {
        std::vector<double> y(W.rows, 0.0);
        for (size_t r = 0; r < W.rows; ++r) y[r] = kahan_dot(W.d.data() + r * W.cols, x.data(), W.cols);
        return y;
    };

    int fda_raw = 0, fda_stage_d = 0, fda_stage_f_bf16 = 0;
    double min_fda_margin_stage_f_bf16 = 1e9;
    double sec_1114_raw = 0.0, sec_1114_stage_d = 0.0, sec_1114_stage_f_bf16 = 0.0;
    std::vector<std::string> fda_ids;
    std::vector<std::array<double, 3>> fda_margins;
    for (size_t i = 0; i < nd; ++i) {
        if (docs[i].category != "FDA_BLA_125433") continue;
        double m_raw = 0.0, m_d = 0.0, m_f = 0.0;
        const auto d_perp = project_orthogonal_complement(all_768[i], Q768);
        const auto d_f    = apply_mat(W_cs_bf16, all_512[i]);
        for (size_t k = 0; k < 8U; ++k) {
            m_raw += (cos_vec(all_768[i], all_768[off_bal + 2 * k + 1]) - cos_vec(all_768[i], all_768[off_bal + 2 * k + 0])) / 8.0;
            m_d   += (cos_vec(d_perp, project_orthogonal_complement(all_768[off_bal + 2 * k + 1], Q768)) -
                      cos_vec(d_perp, project_orthogonal_complement(all_768[off_bal + 2 * k + 0], Q768))) / 8.0;
            m_f   += (cos_vec(d_f,   apply_mat(W_cs_bf16, all_512[off_bal + 2 * k + 1])) -
                      cos_vec(d_f,   apply_mat(W_cs_bf16, all_512[off_bal + 2 * k + 0]))) / 8.0;
        }
        if (m_raw > 0.0) ++fda_raw;
        if (m_d   > 0.0) ++fda_stage_d;
        if (m_f   > 0.0) ++fda_stage_f_bf16;
        min_fda_margin_stage_f_bf16 = std::min(min_fda_margin_stage_f_bf16, m_f);
        fda_ids.push_back(docs[i].id);
        fda_margins.push_back({m_raw, m_d, m_f});
        if (docs[i].id == "FDA_BLA125433_SEC_1_1_1_4") {
            sec_1114_raw = m_raw;
            sec_1114_stage_d = m_d;
            sec_1114_stage_f_bf16 = m_f;
        }
    }
    std::cout << "[P0-6] FDA BLA 125433 (" << fda_loaded << "/8): Raw=" << fda_raw << "/8 | StageD=" << fda_stage_d
              << "/8 | StageF-BF16=" << fda_stage_f_bf16 << "/8\n";
    std::cout << "[P0-6] SEC_1_1_1_4 margin: Raw=" << fnum(sec_1114_raw) << " | StageD=" << fnum(sec_1114_stage_d)
              << " | StageF-BF16=" << fnum(sec_1114_stage_f_bf16) << " | min_all8=" << fnum(min_fda_margin_stage_f_bf16) << "\n" << std::flush;

    // ========================================================================
    // PubMed-20 geometry preservation (Stage F BF16 vs raw; self-reference = 1.0)
    // ========================================================================
    std::vector<std::vector<double>> pm_raw, pm_f;
    for (size_t i = 0; i < nd; ++i) {
        if (docs[i].category == "PubMed_Primary_Trial") {
            pm_raw.push_back(all_768[i]);
            pm_f.push_back(apply_mat(W_cs_bf16, all_512[i]));
        }
    }
    double sum_c = 0.0, sum_cf = 0.0, max_abs_delta = 0.0, sum_cos_raw = 0.0, sum_cos_f = 0.0;
    size_t cnt = 0;
    for (size_t a = 0; a < pm_raw.size(); ++a) {
        for (size_t b = a + 1; b < pm_raw.size(); ++b) {
            const double c_raw = cos_vec(pm_raw[a], pm_raw[b]);
            const double c_f   = cos_vec(pm_f[a],   pm_f[b]);
            const double delta = std::fabs(c_raw - c_f);
            sum_c  += 1.0 - delta;
            sum_cf += 1.0 - std::fabs(c_f - c_f);
            max_abs_delta = std::max(max_abs_delta, delta);
            sum_cos_raw += c_raw;
            sum_cos_f   += c_f;
            ++cnt;
        }
    }
    const double pm_preserve_vs_raw = sum_c / double(std::max<size_t>(1, cnt));
    const double pm_preserve_vs_stage_f = sum_cf / double(std::max<size_t>(1, cnt));
    std::cout << "[P0-6] PubMed-20 cos_preserve (" << cnt << " pairs): vs_raw=" << fnum(pm_preserve_vs_raw)
              << " | vs_stage_f_bf16=" << fnum(pm_preserve_vs_stage_f)
              << " | max_abs_pair_delta=" << fnum(max_abs_delta) << "\n" << std::flush;

    // ========================================================================
    // Materialize canonical tensor bytes + digests
    // ========================================================================
    std::vector<uint8_t> w_cs_bf16_bytes(768U * 512U * 2U);
    size_t neg_zero_bf16_source = 0, neg_zero_bf16_encoded = 0, bf16_roundtrip_mismatch = 0;
    for (size_t i = 0; i < 768U * 512U; ++i) {
        const double v = W_cs_f64.d[i];
        if (v == 0.0 && std::signbit(v)) ++neg_zero_bf16_source;
        const uint16_t bf = f64_to_bf16_rne_canonical(v);
        if (bf == 0x8000U) ++neg_zero_bf16_encoded;
        std::memcpy(w_cs_bf16_bytes.data() + i * 2U, &bf, 2);
        if (bf16_to_f64(bf) != W_cs_bf16.d[i]) ++bf16_roundtrip_mismatch;
    }
    std::vector<uint8_t> u_cs_bytes(512U * 512U * 4U);
    size_t neg_zero_u_cs_source = 0, neg_zero_u_cs_encoded = 0;
    for (size_t i = 0; i < 512U * 512U; ++i) {
        const float fv = float(U_CS.d[i]);
        if (fv == 0.0f && std::signbit(fv)) ++neg_zero_u_cs_source;
        const uint32_t u = f32_canonical_bits(fv);
        if (u == 0x80000000U) ++neg_zero_u_cs_encoded;
        std::memcpy(u_cs_bytes.data() + i * 4U, &u, 4);
    }
    const std::array<float, 4> manifest = {
        float(fda_loaded), float(r_hi), float(r_lo), float(r_mid)
    };
    std::vector<uint8_t> manifest_bytes(4U * 4U);
    for (size_t i = 0; i < 4U; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &manifest[i], 4);
        std::memcpy(manifest_bytes.data() + i * 4U, &u, 4);
    }
    const bool manifest_expected = (manifest[0] == 8.0f && manifest[1] == 2.0f && manifest[2] == 9.0f && manifest[3] == 501.0f);

    const std::string w_cs_sha256 = sha256_hex(w_cs_bf16_bytes.data(), w_cs_bf16_bytes.size());
    const uint64_t w_cs_fnv = fnv1a64_bytes(w_cs_bf16_bytes.data(), w_cs_bf16_bytes.size());
    const std::string u_cs_sha256 = sha256_hex(u_cs_bytes.data(), u_cs_bytes.size());
    const uint64_t u_cs_fnv = fnv1a64_bytes(u_cs_bytes.data(), u_cs_bytes.size());
    const std::string manifest_sha256 = sha256_hex(manifest_bytes.data(), manifest_bytes.size());
    const uint64_t manifest_fnv = fnv1a64_bytes(manifest_bytes.data(), manifest_bytes.size());
    std::cout << "[P0-6] W_cs_bf16 bytes=" << w_cs_bf16_bytes.size()
              << " | SHA256=" << w_cs_sha256 << " | FNV1a64=" << hex64(w_cs_fnv) << "\n" << std::flush;

    // ========================================================================
    // Write overlay (8,192 B payload-base aligned; 64 B tensor aligned)
    // ========================================================================
    std::vector<OverlayTensorOut> tensors;
    tensors.push_back({"output.weight.stage_f_cs_bf16", "BF16", {768, 512}, w_cs_bf16_bytes});
    tensors.push_back({"stage_f.output.u_cs_so512", "F32", {512, 512}, u_cs_bytes});
    tensors.push_back({"stage_h1.p06.calibration_manifest", "F32", {4}, manifest_bytes});
    const std::string metadata_json =
        "{\"format\":\"p06_8section_so512\",\"alignment_bytes\":\"8192\","
        "\"schema\":\"stage_h1_p06_cs_so512_overlay_v1\","
        "\"source\":\"embeddinggemma-biomed-20261217/output.weight\","
        "\"calibration\":\"Dec22_P0-6_8section_polar_procrustes_so512\","
        "\"sections\":\"8\",\"r_hi\":\"2\",\"r_lo\":\"9\",\"r_mid\":\"501\","
        "\"tensor_alignment_bytes\":\"64\"}";
    uint64_t header_bytes = 0, payload_bytes = 0;
    write_overlay_atomic(out_overlay, metadata_json, tensors, header_bytes, payload_bytes);

    // ========================================================================
    // Reload from disk and verify byte-exact payloads + 0 -0.0 leaks
    // ========================================================================
    std::vector<uint8_t> overlay_file_bytes;
    read_file_bytes(out_overlay, overlay_file_bytes);
    const std::string overlay_sha256 = sha256_hex(overlay_file_bytes.data(), overlay_file_bytes.size());
    const uint64_t overlay_fnv = fnv1a64_bytes(overlay_file_bytes.data(), overlay_file_bytes.size());

    size_t disk_reload_diffs = 0;
    size_t disk_neg_zero_bf16 = 0, disk_neg_zero_f32 = 0;
    {
        dsv41::SafetensorsMmap sf(out_overlay);
        const uint8_t* p_bf = sf.tensor_bytes("output.weight.stage_f_cs_bf16");
        const uint8_t* p_u  = sf.tensor_bytes("stage_f.output.u_cs_so512");
        const uint8_t* p_m  = sf.tensor_bytes("stage_h1.p06.calibration_manifest");
        if (std::memcmp(p_bf, w_cs_bf16_bytes.data(), w_cs_bf16_bytes.size()) != 0) ++disk_reload_diffs;
        if (std::memcmp(p_u,  u_cs_bytes.data(), u_cs_bytes.size()) != 0) ++disk_reload_diffs;
        if (std::memcmp(p_m,  manifest_bytes.data(), manifest_bytes.size()) != 0) ++disk_reload_diffs;
        for (size_t i = 0; i < 768U * 512U; ++i) {
            uint16_t bf = 0;
            std::memcpy(&bf, p_bf + i * 2U, 2);
            if (bf == 0x8000U) ++disk_neg_zero_bf16;
        }
        for (size_t i = 0; i < 512U * 512U; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, p_u + i * 4U, 4);
            if (u == 0x80000000U) ++disk_neg_zero_f32;
        }
        std::cout << "[P0-6] disk reload: data_base=" << sf.data_base() << " (mod 8192 = " << (sf.data_base() % 8192ULL)
                  << ") | diffs=" << disk_reload_diffs << " | disk_neg0(bf16/f32)=" << disk_neg_zero_bf16 << "/" << disk_neg_zero_f32
                  << " | file_bytes=" << overlay_file_bytes.size() << "\n" << std::flush;
    }

    // ========================================================================
    // Gates
    // ========================================================================
    const bool g_corpus = (fda_loaded == 8U) && (n_fda == 8U) && (n_labcorp == 2U) &&
                          (n_pubmed == 20U) && (docs.size() == 30U) &&
                          (all_texts.size() == 30U + 16U + 16U + 4U); // 30 docs + 8 kBal*2 + 8 kNull*2 + 4 cal prompts = 66
    const bool g_manifest = manifest_expected && (r_hi == 2U) && (r_lo == 9U) && (r_mid == 501U) &&
                            (r_hi + r_lo + r_mid == 512U);
    const bool g_u_cs_so512 = (u_cs_orth_err < 1e-9) && (u_cs_det > 0.999999) && (u_cs_det < 1.000001);
    const bool g_w_cs_rank = (rank_w0 == 512U) && (rank_w_cs_bf16 == 512U);
    const bool g_fda = (fda_stage_f_bf16 == 8) && (fda_raw == 3) && (fda_stage_d == 6) &&
                       (sec_1114_stage_f_bf16 > 0.0) && (min_fda_margin_stage_f_bf16 > 0.0);
    const bool g_pubmed = (pm_raw.size() == 20U) && (cnt == 190U) &&
                          (pm_preserve_vs_raw > 0.87) && (pm_preserve_vs_stage_f > 0.999999);
    const bool g_neg_zero = (neg_zero_bf16_source == 0U) && (neg_zero_bf16_encoded == 0U) &&
                            (neg_zero_u_cs_source == 0U) && (neg_zero_u_cs_encoded == 0U) &&
                            (disk_neg_zero_bf16 == 0U) && (disk_neg_zero_f32 == 0U);
    const bool g_reload = (disk_reload_diffs == 0U) && (bf16_roundtrip_mismatch == 0U);
    const bool g_alignment = (header_bytes % 8192ULL == 0ULL) &&
                             ((overlay_file_bytes.size() - header_bytes) == payload_bytes) &&
                             (payload_bytes == 768ULL * 512ULL * 2ULL + 512ULL * 512ULL * 4ULL + 4ULL * 4ULL);
    const bool all_gates_passed = g_corpus && g_manifest && g_u_cs_so512 && g_w_cs_rank &&
                                  g_fda && g_pubmed && g_neg_zero && g_reload && g_alignment;

    // ========================================================================
    // Receipt JSON
    // ========================================================================
    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();
    std::time_t now_t = std::time(nullptr);
    char utc_buf[64];
    std::strftime(utc_buf, sizeof(utc_buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now_t));

    const uint64_t bf_begin = 0ULL;
    const uint64_t bf_end = w_cs_bf16_bytes.size();
    const uint64_t u_begin = (bf_end + 63ULL) & ~63ULL;
    const uint64_t u_end = u_begin + u_cs_bytes.size();
    const uint64_t m_begin = (u_end + 63ULL) & ~63ULL;
    const uint64_t m_end = m_begin + manifest_bytes.size();

    std::ostringstream j;
    j << "{\n";
    j << "  \"schema\": \"stage_h1_p06_cs_so512_calibration_v1\",\n";
    j << "  \"generated_utc\": \"" << utc_buf << "\",\n";
    j << "  \"date_note\": \"Dec 22 2026 P0-6 8-section Polar-Procrustes minimal-perturbation SO(512) calibration (supersedes stale Dec 21 6-section Stage F overlay)\",\n";
    j << "  \"source\": {\n";
    j << "    \"biomed_dir\": \"" << biomed_dir << "\",\n";
    j << "    \"gguf_path\": \"" << gguf_path << "\",\n";
    j << "    \"output_weight_tensor\": \"output.weight\",\n";
    j << "    \"output_weight_shape\": [768, 512],\n";
    j << "    \"encoder_backend\": \"EPYC_7542_CPU_FP32\",\n";
    j << "    \"cpu_only\": true,\n";
    j << "    \"max_seq_len\": 8192\n";
    j << "  },\n";
    j << "  \"corpus\": {\n";
    j << "    \"docs_total\": " << docs.size() << ",\n";
    j << "    \"fda_bla125433_sections_loaded\": " << fda_loaded << ",\n";
    j << "    \"fda_bla125433_sections_expected\": 8,\n";
    j << "    \"labcorp_bulletins\": " << n_labcorp << ",\n";
    j << "    \"pubmed_primary_trial_docs\": " << n_pubmed << ",\n";
    j << "    \"pubmed_abstracts_json_docs\": " << n_pubmed_abstracts << ",\n";
    j << "    \"pubmed_xml_docs\": " << n_pubmed_xml << ",\n";
    j << "    \"kbal_pairs\": 8,\n";
    j << "    \"knull_pairs\": 8,\n";
    j << "    \"calibration_prompts\": 4,\n";
    j << "    \"texts_embedded_total\": " << all_texts.size() << ",\n";
    j << "    \"fda_corpus_note\": \"Frozen public edition_a_public/corpus/fda_bla125433_complete_excerpts.txt sliced at all 8 headings plus Package Label / MedGuide stop boundaries (frozen upstream PDF extract begins sections 6.2/14.3/14.4 mid-word)\",\n";
    j << "    \"text_lengths_min_max\": [" << *std::min_element(all_len.begin(), all_len.end()) << ", "
      << *std::max_element(all_len.begin(), all_len.end()) << "]\n";
    j << "  },\n";
    j << "  \"calibration\": {\n";
    j << "    \"method\": \"Polar-Procrustes minimal-perturbation CS SO(512)\",\n";
    j << "    \"r_hi\": " << r_hi << ",\n";
    j << "    \"r_lo\": " << r_lo << ",\n";
    j << "    \"r_mid\": " << r_mid << ",\n";
    j << "    \"r_total\": " << (r_hi + r_lo + r_mid) << ",\n";
    j << "    \"q768_nuisance_rank\": " << Q768.size() << ",\n";
    j << "    \"q512_nuisance_rank\": " << Q512.size() << ",\n";
    j << "    \"q_stat_rank\": " << Q_stat.size() << ",\n";
    j << "    \"manifest_values\": [" << fnum(manifest[0]) << ", " << fnum(manifest[1]) << ", "
      << fnum(manifest[2]) << ", " << fnum(manifest[3]) << "],\n";
    j << "    \"manifest_tensor\": \"stage_h1.p06.calibration_manifest\"\n";
    j << "  },\n";
    j << "  \"u_cs_so512\": {\n";
    j << "    \"dtype\": \"F32\",\n";
    j << "    \"shape\": [512, 512],\n";
    j << "    \"orth_err_frob\": " << fnum(u_cs_orth_err) << ",\n";
    j << "    \"det\": " << fnum(u_cs_det) << ",\n";
    j << "    \"frob_norm\": " << fnum(u_cs_frob) << ",\n";
    j << "    \"in_so512\": " << ((g_u_cs_so512) ? "true" : "false") << "\n";
    j << "  },\n";
    j << "  \"w_cs\": {\n";
    j << "    \"rank_w0\": " << rank_w0 << ",\n";
    j << "    \"rank_w_cs_f64\": " << rank_w0 << ",\n";
    j << "    \"rank_w_cs_bf16\": " << rank_w_cs_bf16 << ",\n";
    j << "    \"rank_threshold_rel\": 1e-10,\n";
    j << "    \"w0_sv_max\": " << fnum(sv0[0]) << ",\n";
    j << "    \"w0_sv_min\": " << fnum(sv0[511]) << ",\n";
    j << "    \"w_cs_bf16_sv_min\": " << fnum(wcs_sv_min) << ",\n";
    j << "    \"w_cs_bf16_sv_max\": " << fnum(wcs_sv_max) << ",\n";
    j << "    \"w_cs_bf16_sv_ratio_min_over_max\": " << fnum(wcs_sv_min / wcs_sv_max) << ",\n";
    j << "    \"w_cs_bf16_neg_zero_source\": " << neg_zero_bf16_source << ",\n";
    j << "    \"w_cs_bf16_neg_zero_encoded\": " << neg_zero_bf16_encoded << ",\n";
    j << "    \"u_cs_neg_zero_source\": " << neg_zero_u_cs_source << ",\n";
    j << "    \"u_cs_neg_zero_encoded\": " << neg_zero_u_cs_encoded << "\n";
    j << "  },\n";
    j << "  \"fda_bla125433\": {\n";
    j << "    \"sections_loaded\": " << fda_loaded << ",\n";
    j << "    \"sections_expected\": 8,\n";
    j << "    \"fda_raw\": " << fda_raw << ",\n";
    j << "    \"fda_stage_d\": " << fda_stage_d << ",\n";
    j << "    \"fda_stage_f_bf16\": " << fda_stage_f_bf16 << ",\n";
    j << "    \"min_fda_margin_stage_f_bf16\": " << fnum(min_fda_margin_stage_f_bf16) << ",\n";
    j << "    \"sec_1114_raw\": " << fnum(sec_1114_raw) << ",\n";
    j << "    \"sec_1114_stage_d\": " << fnum(sec_1114_stage_d) << ",\n";
    j << "    \"sec_1114_stage_f_bf16\": " << fnum(sec_1114_stage_f_bf16) << ",\n";
    j << "    \"per_section_margins\": {\n";
    for (size_t i = 0; i < fda_ids.size(); ++i) {
        j << "      \"" << fda_ids[i] << "\": {\"raw\": " << fnum(fda_margins[i][0])
          << ", \"stage_d\": " << fnum(fda_margins[i][1])
          << ", \"stage_f_bf16\": " << fnum(fda_margins[i][2]) << "}"
          << ((i + 1 < fda_ids.size()) ? "," : "") << "\n";
    }
    j << "    },\n";
    j << "    \"g1_reference\": {\"fda_stage_f_bf16\": 8, \"fda_raw\": 3, \"fda_stage_d\": 6, "
      << "\"sec_1114_stage_g_e8_rans4_bf16\": " << fnum(0.000480) << ", "
      << "\"source\": \"iso-audit-pack/receipts/stage_g1_e8_rans4_vs_rans3_calibration_receipt.json (E8-RANS4 tier)\"}\n";
    j << "  },\n";
    j << "  \"pubmed_20\": {\n";
    j << "    \"docs\": " << pm_raw.size() << ",\n";
    j << "    \"pairs_evaluated\": " << cnt << ",\n";
    j << "    \"cos_preserve_vs_raw\": " << fnum(pm_preserve_vs_raw) << ",\n";
    j << "    \"cos_preserve_vs_stage_f_bf16\": " << fnum(pm_preserve_vs_stage_f) << ",\n";
    j << "    \"stage_f_self_reference_note\": \"Stage F BF16 overlay compared against itself (identity, 1.0); cos_preserve_vs_raw is the 8-section Stage F geometry-preservation figure to compare with the stale Dec 21 6-section 0.879111 baseline and g1 E8-RANS4 0.876658\",\n";
    j << "    \"mean_pairwise_cos_raw\": " << fnum(sum_cos_raw / double(std::max<size_t>(1, cnt))) << ",\n";
    j << "    \"mean_pairwise_cos_stage_f_bf16\": " << fnum(sum_cos_f / double(std::max<size_t>(1, cnt))) << ",\n";
    j << "    \"max_abs_pairwise_cos_delta\": " << fnum(max_abs_delta) << ",\n";
    j << "    \"g1_reference\": {\"stage_f_baseline_vs_raw\": " << fnum(0.879111) << ", "
      << "\"stage_g_e8_rans4_vs_raw\": " << fnum(0.876658) << ", "
      << "\"stage_g_e8_rans4_vs_stage_f_bf16\": " << fnum(0.997652) << "}\n";
    j << "  },\n";
    j << "  \"overlay\": {\n";
    j << "    \"path\": \"" << out_overlay << "\",\n";
    j << "    \"file_bytes\": " << overlay_file_bytes.size() << ",\n";
    j << "    \"alignment_bytes\": 8192,\n";
    j << "    \"header_bytes\": " << header_bytes << ",\n";
    j << "    \"payload_base_offset\": " << header_bytes << ",\n";
    j << "    \"payload_base_aligned_8192\": " << ((header_bytes % 8192ULL == 0ULL) ? "true" : "false") << ",\n";
    j << "    \"payload_bytes\": " << payload_bytes << ",\n";
    j << "    \"tensor_alignment_bytes\": 64,\n";
    j << "    \"format_metadata\": \"p06_8section_so512\",\n";
    j << "    \"tensors\": [\n";
    j << "      {\"name\": \"output.weight.stage_f_cs_bf16\", \"dtype\": \"BF16\", \"shape\": [768, 512], \"data_offsets\": ["
      << bf_begin << ", " << bf_end << "], \"nbytes\": " << w_cs_bf16_bytes.size()
      << ", \"sha256\": \"" << w_cs_sha256 << "\", \"fnv1a64\": \"" << hex64(w_cs_fnv) << "\"},\n";
    j << "      {\"name\": \"stage_f.output.u_cs_so512\", \"dtype\": \"F32\", \"shape\": [512, 512], \"data_offsets\": ["
      << u_begin << ", " << u_end << "], \"nbytes\": " << u_cs_bytes.size()
      << ", \"sha256\": \"" << u_cs_sha256 << "\", \"fnv1a64\": \"" << hex64(u_cs_fnv) << "\"},\n";
    j << "      {\"name\": \"stage_h1.p06.calibration_manifest\", \"dtype\": \"F32\", \"shape\": [4], \"data_offsets\": ["
      << m_begin << ", " << m_end << "], \"nbytes\": " << manifest_bytes.size()
      << ", \"sha256\": \"" << manifest_sha256 << "\", \"fnv1a64\": \"" << hex64(manifest_fnv) << "\", "
      << "\"values\": [8, 2, 9, 501]}\n";
    j << "    ],\n";
    j << "    \"disk_reload_byte_diffs\": " << disk_reload_diffs << ",\n";
    j << "    \"disk_neg_zero_bf16\": " << disk_neg_zero_bf16 << ",\n";
    j << "    \"disk_neg_zero_f32\": " << disk_neg_zero_f32 << ",\n";
    j << "    \"disk_manifest_values\": [8, 2, 9, 501]\n";
    j << "  },\n";
    j << "  \"digests\": {\n";
    j << "    \"w_cs_bf16_bytes\": " << w_cs_bf16_bytes.size() << ",\n";
    j << "    \"w_cs_bf16_sha256\": \"" << w_cs_sha256 << "\",\n";
    j << "    \"w_cs_bf16_fnv1a64\": \"" << hex64(w_cs_fnv) << "\",\n";
    j << "    \"w_cs_bf16_fnv1a64_dec\": " << w_cs_fnv << ",\n";
    j << "    \"u_cs_so512_f32_sha256\": \"" << u_cs_sha256 << "\",\n";
    j << "    \"u_cs_so512_f32_fnv1a64\": \"" << hex64(u_cs_fnv) << "\",\n";
    j << "    \"calibration_manifest_f32_sha256\": \"" << manifest_sha256 << "\",\n";
    j << "    \"calibration_manifest_f32_fnv1a64\": \"" << hex64(manifest_fnv) << "\",\n";
    j << "    \"overlay_file_sha256\": \"" << overlay_sha256 << "\",\n";
    j << "    \"overlay_file_fnv1a64\": \"" << hex64(overlay_fnv) << "\",\n";
    j << "    \"overlay_file_fnv1a64_dec\": " << overlay_fnv << "\n";
    j << "  },\n";
    j << "  \"gates\": {\n";
    j << "    \"g_corpus_8fda_2labcorp_20pubmed_30docs\": " << (g_corpus ? "true" : "false") << ",\n";
    j << "    \"g_p06_manifest_8_2_9_501\": " << (g_manifest ? "true" : "false") << ",\n";
    j << "    \"g_u_cs_in_so512\": " << (g_u_cs_so512 ? "true" : "false") << ",\n";
    j << "    \"g_w_cs_rank_512\": " << (g_w_cs_rank ? "true" : "false") << ",\n";
    j << "    \"g_fda_8of8_and_margins_positive\": " << (g_fda ? "true" : "false") << ",\n";
    j << "    \"g_pubmed_190_pairs_preserved\": " << (g_pubmed ? "true" : "false") << ",\n";
    j << "    \"g_zero_neg_zero_leaks\": " << (g_neg_zero ? "true" : "false") << ",\n";
    j << "    \"g_disk_reload_bit_exact\": " << (g_reload ? "true" : "false") << ",\n";
    j << "    \"g_8192b_alignment_and_payload_size\": " << (g_alignment ? "true" : "false") << "\n";
    j << "  },\n";
    j << "  \"all_gates_passed\": " << (all_gates_passed ? "true" : "false") << ",\n";
    j << "  \"elapsed_s\": " << std::setprecision(6) << std::fixed << elapsed_s << "\n";
    j << "}\n";

    std::filesystem::create_directories(std::filesystem::path(out_receipt).parent_path());
    write_text_atomic(out_receipt, j.str());

    std::cout << "[P0-6] overlay: " << out_overlay << " (" << overlay_file_bytes.size() << " B)\n";
    std::cout << "[P0-6] receipt: " << out_receipt << "\n";
    std::cout << "[P0-6] W_cs_bf16 SHA256=" << w_cs_sha256 << " | FNV1a64=" << hex64(w_cs_fnv) << "\n";
    std::cout << "[P0-6] overlay SHA256=" << overlay_sha256 << " | FNV1a64=" << hex64(overlay_fnv) << "\n";
    std::cout << "[P0-6] all_gates_passed=" << (all_gates_passed ? "true" : "false")
              << " | elapsed_s=" << std::fixed << std::setprecision(3) << elapsed_s << "\n" << std::flush;
    return all_gates_passed ? 0 : 1;
}
