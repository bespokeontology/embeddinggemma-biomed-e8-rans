// SPDX-License-Identifier: Apache-2.0
// Wave 12 / Stage H2 (`v2.0.0-native-e8-rans-zero-hlut4`) stream receipt aggregator.
//
// Pure C++17, zero external dependencies. Reads the 43-line Stage H2 stream receipt
// (`stage_h/receipts/stage_h2_stream_receipts.jsonl`, 15,744 native E8-RANS experts),
// the Stage H2 MI50/P150A/Track 2/Track 3 receipts, and a read-only
// `GET http://127.0.0.1:8042/health` snapshot, then emits the EXACT 25-key flat
// receipt specified in `stage_h/STAGE_H2_TARGET_CONTRACT.md`:
//
//   iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json
//
// Fail-closed: every invariant is audited; on any violation the aggregator prints
// `[AGGREGATOR] FAIL: ...` diagnostics to stderr, writes NO receipt, and exits 2.
// On success the JSON receipt is written to `--out` and echoed verbatim on stdout
// (stdout is byte-identical to the on-disk JSON), with diagnostics on stderr.
//
// Definitions used for the aggregate keys:
//   * e8_rans4_effective_bpw / e8_rans3_effective_bpw:
//       whole-corpus effective bits per upstream weight =
//       total compressed bytes * 8 / total upstream (MXFP4_E2M1_UE8M0_BLK32) bits,
//       where each shard's upstream bits = bytes * 8 / effective_bpw. Because the
//       43 shards carry unequal expert counts (40 x 384 MoE + 3 x 128 MTP), this is
//       the byte-weighted harmonic aggregate, not the unweighted mean of per-shard
//       effective_bpw values.
//   * e8_rans4_mean_sqnr_db / e8_rans3_mean_sqnr_db:
//       arithmetic mean of the per-shard SQNR (dB) across the 43 shards.
//   * e8_rans4_min_swiglu_cos / e8_rans3_min_swiglu_cos:
//       minimum per-shard SwiGLU cosine across the 43 shards.
//   * total_bit_diffs / total_neg0_leaks:
//       sums across both tiers and all 43 shards.
//   * unclamped_pct_min:
//       minimum unclamped percentage across both tiers and all 43 shards.
//   * e8_rans4_live_calls:
//       the live `e8_rans4_live_calls` counter from the read-only `/health`
//       snapshot (monotonic; may grow between independent runs).
//
// Read-only rule: this tool only ever issues `GET /health`; it never calls
// `/v1/chat/completions` or any mutating endpoint.

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

namespace {

constexpr const char* kReceiptId = "stage_h2_dsv41_native_e8_rans_v2_0_0";
constexpr const char* kReleaseTag = "v2.0.0-native-e8-rans-zero-hlut4";
constexpr const char* kModelId = "DeepSeek-V4.1-Flash-1214-E8-RANS4";
constexpr const char* kUpstreamDtype = "MXFP4_E2M1_UE8M0_BLK32";
constexpr const char* kExpectedCudaKernel = "stage_h/stage_h_cuda_warp32_e8_rans_moe.cu";
constexpr long long kExpectedShards = 43;
constexpr long long kExpectedExperts = 15744;
constexpr long long kExpectedMoeLayers = 40;
constexpr long long kExpectedMtpShards = 3;
constexpr long long kExpectedMi50Kernels = 220;
constexpr long long kExpectedP150aExpertsPerLayer = 100;
constexpr long long kExpectedP150aTotalExperts = 4000;

// ---------------------------------------------------------------------------
// Minimal strict JSON DOM + parser (duplicate keys are rejected).
// ---------------------------------------------------------------------------

struct JVal {
    enum class Type { Null, Bool, Num, Str, Arr, Obj };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string raw;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* find(const std::string& key) const {
        if (type != Type::Obj) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

class JParser {
public:
    explicit JParser(const std::string& src) : s_(src) {}

    bool parse(JVal& out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        if (p_ != s_.size()) return fail("trailing characters after JSON value");
        return true;
    }

    const std::string& error() const { return err_; }

private:
    const std::string& s_;
    size_t p_ = 0;
    std::string err_;

    bool fail(const std::string& msg) {
        if (err_.empty()) err_ = msg + " at byte offset " + std::to_string(p_);
        return false;
    }

    void skip_ws() {
        while (p_ < s_.size()) {
            const char c = s_[p_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++p_;
            } else {
                break;
            }
        }
    }

    bool parse_value(JVal& out) {
        skip_ws();
        if (p_ >= s_.size()) return fail("unexpected end of input");
        const char c = s_[p_];
        switch (c) {
            case '{': return parse_object(out);
            case '[': return parse_array(out);
            case '"': {
                out = JVal();
                out.type = JVal::Type::Str;
                return parse_string(out.str);
            }
            case 't': return parse_literal("true", JVal::Type::Bool, true, out);
            case 'f': return parse_literal("false", JVal::Type::Bool, false, out);
            case 'n': return parse_literal("null", JVal::Type::Null, false, out);
            default: return parse_number(out);
        }
    }

    bool parse_literal(const char* lit, JVal::Type type, bool bval, JVal& out) {
        const size_t n = std::strlen(lit);
        if (s_.compare(p_, n, lit) != 0) {
            return fail(std::string("invalid literal, expected '") + lit + "'");
        }
        p_ += n;
        out = JVal();
        out.type = type;
        out.b = bval;
        return true;
    }

    bool parse_number(JVal& out) {
        const size_t start = p_;
        if (p_ < s_.size() && s_[p_] == '-') ++p_;
        if (p_ >= s_.size()) return fail("invalid number");
        if (s_[p_] == '0') {
            ++p_;
        } else if (s_[p_] >= '1' && s_[p_] <= '9') {
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        } else {
            return fail("invalid number");
        }
        if (p_ < s_.size() && s_[p_] == '.') {
            ++p_;
            if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') {
                return fail("invalid number fraction");
            }
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        }
        if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
            ++p_;
            if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
            if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') {
                return fail("invalid number exponent");
            }
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        }
        const std::string raw = s_.substr(start, p_ - start);
        char* endp = nullptr;
        errno = 0;
        const double v = std::strtod(raw.c_str(), &endp);
        if (endp != raw.c_str() + raw.size() || errno == ERANGE || !std::isfinite(v)) {
            return fail("number out of range");
        }
        out = JVal();
        out.type = JVal::Type::Num;
        out.num = v;
        out.raw = raw;
        return true;
    }

    static bool hex4(const std::string& s, size_t pos, unsigned& out) {
        if (pos + 4 > s.size()) return false;
        unsigned v = 0;
        for (size_t i = 0; i < 4; ++i) {
            const char c = s[pos + i];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<unsigned>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<unsigned>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<unsigned>(c - 'A' + 10);
            } else {
                return false;
            }
        }
        out = v;
        return true;
    }

    static void append_utf8(std::string& out, unsigned cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_string(std::string& out) {
        if (p_ >= s_.size() || s_[p_] != '"') return fail("expected string");
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[p_]);
            if (c == '"') {
                ++p_;
                return true;
            }
            if (c < 0x20u) return fail("unescaped control character in string");
            if (c == '\\') {
                ++p_;
                if (p_ >= s_.size()) return fail("unterminated escape");
                const char e = s_[p_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        unsigned cp = 0;
                        if (!hex4(s_, p_, cp)) return fail("invalid \\u escape");
                        p_ += 4;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (p_ + 2 > s_.size() || s_[p_] != '\\' || s_[p_ + 1] != 'u') {
                                return fail("missing low surrogate");
                            }
                            p_ += 2;
                            unsigned lo = 0;
                            if (!hex4(s_, p_, lo)) return fail("invalid low surrogate");
                            p_ += 4;
                            if (lo < 0xDC00u || lo > 0xDFFFu) return fail("invalid low surrogate value");
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            return fail("unexpected low surrogate");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return fail("invalid escape character");
                }
            } else {
                out.push_back(static_cast<char>(c));
                ++p_;
            }
        }
        return fail("unterminated string");
    }

    bool parse_object(JVal& out) {
        ++p_;  // consume '{'
        out = JVal();
        out.type = JVal::Type::Obj;
        skip_ws();
        if (p_ < s_.size() && s_[p_] == '}') {
            ++p_;
            return true;
        }
        for (;;) {
            skip_ws();
            if (p_ >= s_.size() || s_[p_] != '"') return fail("expected object key string");
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (p_ >= s_.size() || s_[p_] != ':') return fail("expected ':' after object key");
            ++p_;
            JVal val;
            if (!parse_value(val)) return false;
            for (const auto& kv : out.obj) {
                if (kv.first == key) return fail("duplicate object key '" + key + "'");
            }
            out.obj.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (p_ >= s_.size()) return fail("unterminated object");
            if (s_[p_] == ',') {
                ++p_;
                continue;
            }
            if (s_[p_] == '}') {
                ++p_;
                return true;
            }
            return fail("expected ',' or '}' in object");
        }
    }

    bool parse_array(JVal& out) {
        ++p_;  // consume '['
        out = JVal();
        out.type = JVal::Type::Arr;
        skip_ws();
        if (p_ < s_.size() && s_[p_] == ']') {
            ++p_;
            return true;
        }
        for (;;) {
            JVal val;
            if (!parse_value(val)) return false;
            out.arr.push_back(std::move(val));
            skip_ws();
            if (p_ >= s_.size()) return fail("unterminated array");
            if (s_[p_] == ',') {
                ++p_;
                continue;
            }
            if (s_[p_] == ']') {
                ++p_;
                return true;
            }
            return fail("expected ',' or ']' in array");
        }
    }
};

// ---------------------------------------------------------------------------
// Fail-closed audit helpers.
// ---------------------------------------------------------------------------

struct Audit {
    std::vector<std::string> errors;
    void fail(const std::string& msg) { errors.push_back(msg); }
    bool ok() const { return errors.empty(); }
};

struct ObjRef {
    const JVal* v = nullptr;
    std::string ctx;
    Audit* a = nullptr;

    const JVal* req(const char* k) const {
        if (v == nullptr || v->type != JVal::Type::Obj) {
            a->fail(ctx + ": expected JSON object");
            return nullptr;
        }
        const JVal* m = v->find(k);
        if (m == nullptr) a->fail(ctx + ": missing key '" + std::string(k) + "'");
        return m;
    }

    bool boolean(const char* k, bool& out) const {
        const JVal* m = req(k);
        if (m == nullptr) return false;
        if (m->type != JVal::Type::Bool) {
            a->fail(ctx + "." + k + ": expected bool");
            return false;
        }
        out = m->b;
        return true;
    }

    bool integer(const char* k, long long& out) const {
        const JVal* m = req(k);
        if (m == nullptr) return false;
        if (m->type != JVal::Type::Num) {
            a->fail(ctx + "." + k + ": expected number");
            return false;
        }
        if (!std::isfinite(m->num) || m->num != std::floor(m->num) ||
            m->num < -9.0e18 || m->num > 9.0e18) {
            a->fail(ctx + "." + k + ": expected integer");
            return false;
        }
        out = static_cast<long long>(m->num);
        return true;
    }

    bool number(const char* k, double& out) const {
        const JVal* m = req(k);
        if (m == nullptr) return false;
        if (m->type != JVal::Type::Num || !std::isfinite(m->num)) {
            a->fail(ctx + "." + k + ": expected finite number");
            return false;
        }
        out = m->num;
        return true;
    }

    bool string(const char* k, std::string& out) const {
        const JVal* m = req(k);
        if (m == nullptr) return false;
        if (m->type != JVal::Type::Str) {
            a->fail(ctx + "." + k + ": expected string");
            return false;
        }
        out = m->str;
        return true;
    }

    bool obj(const char* k, ObjRef& out) const {
        const JVal* m = req(k);
        if (m == nullptr) return false;
        if (m->type != JVal::Type::Obj) {
            a->fail(ctx + "." + k + ": expected object");
            return false;
        }
        out = ObjRef{m, ctx + "." + k, a};
        return true;
    }

    bool array(const char* k, const JVal*& out) const {
        const JVal* m = req(k);
        if (m == nullptr) return false;
        if (m->type != JVal::Type::Arr) {
            a->fail(ctx + "." + k + ": expected array");
            return false;
        }
        out = m;
        return true;
    }
};

bool load_text_file(const std::string& path, std::string& out, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    if (!in.good() && !in.eof()) {
        err = "read error on " + path;
        return false;
    }
    out = ss.str();
    return true;
}

bool load_json_file(const std::string& path, JVal& out, std::string& err) {
    std::string text;
    if (!load_text_file(path, text, err)) return false;
    JParser p(text);
    if (!p.parse(out)) {
        err = path + ": " + p.error();
        return false;
    }
    return true;
}

bool write_text_file(const std::string& path, const std::string& text, std::string& err) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        err = "cannot open output " + path;
        return false;
    }
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.flush();
    if (!out.good()) {
        err = "write error on " + path;
        return false;
    }
    return true;
}

bool is_sha256_hex(const std::string& s) {
    if (s.size() != 64) return false;
    for (const char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!ok) return false;
    }
    return true;
}

std::string fmt_fixed(double v, int prec) {
    char buf[96];
    const int n = std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(buf)) return "0";
    return std::string(buf, static_cast<size_t>(n));
}

// ---------------------------------------------------------------------------
// Read-only HTTP/1.0 GET against loopback. Never used for anything but /health.
// ---------------------------------------------------------------------------

bool http_get_loopback(const std::string& host, const std::string& port,
                       const std::string& path, std::string& body, std::string& err) {
    struct addrinfo hints;
    std::memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo* res = nullptr;
    const int rc = getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
    if (rc != 0) {
        err = std::string("getaddrinfo: ") + gai_strerror(rc);
        return false;
    }

    int fd = -1;
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv;
        std::memset(&tv, 0, sizeof(tv));
        tv.tv_sec = 5;
        tv.tv_usec = 0;
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) {
        err = "connect to " + host + ":" + port + " failed";
        return false;
    }

    const std::string req = "GET " + path + " HTTP/1.0\r\nHost: " + host + ":" + port +
                            "\r\nAccept: application/json\r\nConnection: close\r\n\r\n";
    size_t off = 0;
    while (off < req.size()) {
        const ssize_t n = send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
        if (n <= 0) {
            err = "send failed";
            close(fd);
            return false;
        }
        off += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[4096];
    for (;;) {
        const ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            raw.append(buf, static_cast<size_t>(n));
            if (raw.size() > 4u * 1024u * 1024u) {
                err = "HTTP response too large";
                close(fd);
                return false;
            }
        } else if (n == 0) {
            break;
        } else {
            if (errno == EINTR) continue;
            err = std::string("recv: ") + std::strerror(errno);
            close(fd);
            return false;
        }
    }
    close(fd);

    const size_t sep = raw.find("\r\n\r\n");
    if (sep == std::string::npos) {
        err = "malformed HTTP response (no header terminator)";
        return false;
    }
    const std::string head = raw.substr(0, sep);
    const size_t eol = head.find("\r\n");
    const std::string status = head.substr(0, eol == std::string::npos ? head.size() : eol);
    std::istringstream hs(status);
    std::string proto;
    int code = 0;
    hs >> proto >> code;
    if (code != 200) {
        err = "HTTP status " + std::to_string(code);
        return false;
    }
    body = raw.substr(sep + 4);
    return true;
}

// ---------------------------------------------------------------------------
// Aggregated result.
// ---------------------------------------------------------------------------

struct Receipt {
    long long shards_verified = 0;
    long long experts_transcoded = 0;
    long long layers_moe = 0;
    long long mtp_shards = 0;
    double e8_rans4_effective_bpw = 0.0;
    double e8_rans3_effective_bpw = 0.0;
    double e8_rans4_mean_sqnr_db = 0.0;
    double e8_rans3_mean_sqnr_db = 0.0;
    double e8_rans4_min_swiglu_cos = 0.0;
    double e8_rans3_min_swiglu_cos = 0.0;
    long long total_bit_diffs = 0;
    long long total_neg0_leaks = 0;
    long long hlut4_tensors = 0;
    long long wht128_tensors = 0;
    double unclamped_pct_min = 100.0;
    long long mi50_zero_scratch_kernels = 0;
    long long p150a_experts_per_layer = 0;
    double p150a_m1_ms = 0.0;
    double p150a_m1_cos = 0.0;
    long long e8_rans4_live_calls = 0;
    bool track2_tpu_all_pass = false;
    bool track3_cuda_all_pass = false;
};

// ---------------------------------------------------------------------------
// 43-line stream receipt audit + aggregation.
// ---------------------------------------------------------------------------

void audit_stream(const std::string& path, Receipt& r, Audit& a) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        a.fail("cannot open stream receipt: " + path);
        return;
    }

    std::string line;
    long long line_no = 0;
    long long n_rows = 0;
    std::set<std::string> tags;
    std::set<long long> shard_ids;
    std::set<std::string> layer_prefixes;

    double total_bytes4 = 0.0;
    double total_bytes3 = 0.0;
    double total_upstream_bits4 = 0.0;
    double total_upstream_bits3 = 0.0;
    double sum_sqnr4 = 0.0;
    double sum_sqnr3 = 0.0;
    long long n_sqnr = 0;
    double min_cos4 = 2.0;
    double min_cos3 = 2.0;

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        bool blank = true;
        for (const char c : line) {
            if (c != ' ' && c != '\t') {
                blank = false;
                break;
            }
        }
        if (blank) continue;
        ++line_no;

        JVal j;
        {
            JParser p(line);
            if (!p.parse(j)) {
                a.fail(path + " line " + std::to_string(line_no) + ": " + p.error());
                continue;
            }
        }
        ++n_rows;
        const size_t err_before = a.errors.size();
        const std::string ctx = "stream[" + std::to_string(line_no) + "]";
        ObjRef row{&j, ctx, &a};
        auto check = [&](bool cond, const std::string& msg) {
            if (!cond) a.fail(ctx + ": " + msg);
        };

        long long shard_idx = -1;
        long long experts = 0;
        long long hlut4 = 0;
        long long wht128 = 0;
        long long http_r4 = 0;
        long long http_r3 = 0;
        bool is_mtp = false;
        std::string tag;
        std::string layer_prefix;
        std::string dtype;
        std::string sha4;
        std::string sha3;
        double elapsed_s = 0.0;
        row.integer("shard_idx", shard_idx);
        row.string("tag", tag);
        row.string("layer_prefix", layer_prefix);
        row.boolean("is_mtp", is_mtp);
        row.integer("experts", experts);
        row.string("upstream_dtype", dtype);
        row.integer("hlut4_tensors", hlut4);
        row.integer("wht128_tensors", wht128);
        row.number("elapsed_s", elapsed_s);
        row.string("sha256_r4", sha4);
        row.string("sha256_r3", sha3);
        row.integer("http_r4", http_r4);
        row.integer("http_r3", http_r3);

        ObjRef r4;
        ObjRef r3;
        row.obj("e8_rans4", r4);
        row.obj("e8_rans3", r3);
        long long b4 = 0;
        long long bd4 = 0;
        long long nz4 = 0;
        double bpw4 = 0.0;
        double sq4 = 0.0;
        double unc4 = 0.0;
        double cos4 = 0.0;
        r4.integer("bytes", b4);
        r4.number("effective_bpw", bpw4);
        r4.number("sqnr_db", sq4);
        r4.number("unclamped_pct", unc4);
        r4.number("swiglu_cos", cos4);
        r4.integer("bit_diffs", bd4);
        r4.integer("neg0_leaks", nz4);

        long long b3 = 0;
        long long bd3 = 0;
        long long nz3 = 0;
        double bpw3 = 0.0;
        double sq3 = 0.0;
        double unc3 = 0.0;
        double cos3 = 0.0;
        r3.integer("bytes", b3);
        r3.number("effective_bpw", bpw3);
        r3.number("sqnr_db", sq3);
        r3.number("unclamped_pct", unc3);
        r3.number("swiglu_cos", cos3);
        r3.integer("bit_diffs", bd3);
        r3.integer("neg0_leaks", nz3);

        check(hlut4 == 0, "hlut4_tensors must be 0");
        check(wht128 == 0, "wht128_tensors must be 0");
        check(http_r4 == 200, "http_r4 must be 200");
        check(http_r3 == 200, "http_r3 must be 200");
        check(is_sha256_hex(sha4), "sha256_r4 must be 64 hex chars");
        check(is_sha256_hex(sha3), "sha256_r3 must be 64 hex chars");
        check(dtype == kUpstreamDtype, "upstream_dtype must be " + std::string(kUpstreamDtype));
        check(elapsed_s > 0.0 && elapsed_s < 1.0e6, "elapsed_s out of range");
        check(!tag.empty() && tags.insert(tag).second, "empty or duplicate tag");
        check(shard_idx >= 0 && shard_ids.insert(shard_idx).second, "negative or duplicate shard_idx");
        check(is_mtp ? (experts == 128) : (experts == 384), "experts must be 128 (MTP) or 384 (MoE)");
        check(is_mtp == (tag.rfind("dspark_mtp_", 0) == 0), "is_mtp/tag mismatch");
        check(!layer_prefix.empty() && layer_prefixes.insert(layer_prefix).second,
              "empty or duplicate layer_prefix");
        check(layer_prefix.rfind(is_mtp ? "mtp." : "layers.", 0) == 0,
              "layer_prefix must start with 'mtp.' (MTP) or 'layers.' (MoE)");
        check(b4 > 0 && bpw4 > 0.0 && bpw4 < 8.0, "e8_rans4 bytes/effective_bpw out of range");
        check(b3 > 0 && bpw3 > 0.0 && bpw3 < 8.0, "e8_rans3 bytes/effective_bpw out of range");
        check(sq4 > 0.0 && sq3 > 0.0, "sqnr_db must be positive");
        check(unc4 == 100.0 && unc3 == 100.0, "unclamped_pct must be 100.0");
        check(cos4 > 0.0 && cos4 <= 1.0 && cos3 > 0.0 && cos3 <= 1.0, "swiglu_cos out of range");
        check(bd4 == 0 && bd3 == 0, "bit_diffs must be 0");
        check(nz4 == 0 && nz3 == 0, "neg0_leaks must be 0");

        const bool row_ok = (a.errors.size() == err_before);
        if (!row_ok) continue;

        ++r.shards_verified;
        r.experts_transcoded += experts;
        if (is_mtp) {
            ++r.mtp_shards;
        } else {
            ++r.layers_moe;
        }
        r.total_bit_diffs += bd4 + bd3;
        r.total_neg0_leaks += nz4 + nz3;
        r.hlut4_tensors += hlut4;
        r.wht128_tensors += wht128;
        r.unclamped_pct_min = std::min(r.unclamped_pct_min, std::min(unc4, unc3));
        total_bytes4 += static_cast<double>(b4);
        total_bytes3 += static_cast<double>(b3);
        total_upstream_bits4 += static_cast<double>(b4) * 8.0 / bpw4;
        total_upstream_bits3 += static_cast<double>(b3) * 8.0 / bpw3;
        sum_sqnr4 += sq4;
        sum_sqnr3 += sq3;
        ++n_sqnr;
        min_cos4 = std::min(min_cos4, cos4);
        min_cos3 = std::min(min_cos3, cos3);
    }

    if (n_rows != kExpectedShards) {
        a.fail("stream: expected " + std::to_string(kExpectedShards) + " shard rows, got " +
               std::to_string(n_rows));
    }
    if (n_sqnr != n_rows) {
        a.fail("stream: not every shard contributed SQNR/cos aggregates");
    }
    if (total_upstream_bits4 > 0.0) {
        r.e8_rans4_effective_bpw = total_bytes4 * 8.0 / total_upstream_bits4;
    }
    if (total_upstream_bits3 > 0.0) {
        r.e8_rans3_effective_bpw = total_bytes3 * 8.0 / total_upstream_bits3;
    }
    if (n_sqnr > 0) {
        r.e8_rans4_mean_sqnr_db = sum_sqnr4 / static_cast<double>(n_sqnr);
        r.e8_rans3_mean_sqnr_db = sum_sqnr3 / static_cast<double>(n_sqnr);
    }
    r.e8_rans4_min_swiglu_cos = min_cos4;
    r.e8_rans3_min_swiglu_cos = min_cos3;

    if (r.shards_verified != kExpectedShards) {
        a.fail("stream: shards_verified=" + std::to_string(r.shards_verified) + " != " +
               std::to_string(kExpectedShards));
    }
    if (r.experts_transcoded != kExpectedExperts) {
        a.fail("stream: experts_transcoded=" + std::to_string(r.experts_transcoded) + " != " +
               std::to_string(kExpectedExperts));
    }
    if (r.layers_moe != kExpectedMoeLayers) {
        a.fail("stream: layers_moe=" + std::to_string(r.layers_moe) + " != " +
               std::to_string(kExpectedMoeLayers));
    }
    if (r.mtp_shards != kExpectedMtpShards) {
        a.fail("stream: mtp_shards=" + std::to_string(r.mtp_shards) + " != " +
               std::to_string(kExpectedMtpShards));
    }
    if (r.total_bit_diffs != 0) a.fail("stream: total_bit_diffs != 0");
    if (r.total_neg0_leaks != 0) a.fail("stream: total_neg0_leaks != 0");
    if (r.unclamped_pct_min != 100.0) a.fail("stream: unclamped_pct_min != 100.0");
    if (!(r.e8_rans4_effective_bpw > 4.0 && r.e8_rans4_effective_bpw < 5.0)) {
        a.fail("stream: e8_rans4_effective_bpw out of plausible range (4,5)");
    }
    if (!(r.e8_rans3_effective_bpw > 2.5 && r.e8_rans3_effective_bpw < 4.0)) {
        a.fail("stream: e8_rans3_effective_bpw out of plausible range (2.5,4)");
    }
    if (!(r.e8_rans4_effective_bpw > r.e8_rans3_effective_bpw)) {
        a.fail("stream: e8_rans4_effective_bpw must exceed e8_rans3_effective_bpw");
    }
    if (!(r.e8_rans4_mean_sqnr_db > r.e8_rans3_mean_sqnr_db && r.e8_rans3_mean_sqnr_db > 0.0)) {
        a.fail("stream: E8-RANS4 mean SQNR must exceed E8-RANS3 mean SQNR");
    }
    if (!(r.e8_rans4_min_swiglu_cos >= 0.98 && r.e8_rans4_min_swiglu_cos <= 1.0)) {
        a.fail("stream: e8_rans4_min_swiglu_cos below 0.98");
    }
    if (!(r.e8_rans3_min_swiglu_cos >= 0.94 && r.e8_rans3_min_swiglu_cos <= 1.0)) {
        a.fail("stream: e8_rans3_min_swiglu_cos below 0.94");
    }
    if (!(r.e8_rans4_min_swiglu_cos > r.e8_rans3_min_swiglu_cos)) {
        a.fail("stream: E8-RANS4 min SwiGLU cosine must exceed E8-RANS3 min SwiGLU cosine");
    }
}

// ---------------------------------------------------------------------------
// MI50 + DDR4 receipt audit.
// ---------------------------------------------------------------------------

void audit_mi50(const std::string& path, Receipt& r, Audit& a) {
    JVal j;
    std::string err;
    if (!load_json_file(path, j, err)) {
        a.fail("mi50: " + err);
        return;
    }
    ObjRef root{&j, "mi50", &a};
    auto chk = [&](bool cond, const std::string& msg) {
        if (!cond) a.fail("mi50: " + msg);
    };

    std::string rel;
    root.string("release_tag", rel);
    chk(rel == kReleaseTag, "release_tag mismatch");

    long long h4 = 0;
    long long w4 = 0;
    bool all_pass = false;
    root.integer("hlut4_tensors_loaded", h4);
    root.integer("wht128_tensors_loaded", w4);
    root.boolean("all_pass", all_pass);
    chk(h4 == 0, "hlut4_tensors_loaded != 0");
    chk(w4 == 0, "wht128_tensors_loaded != 0");
    chk(all_pass, "all_pass != true");
    r.hlut4_tensors += h4;
    r.wht128_tensors += w4;

    {
        ObjRef isa;
        root.obj("gfx906_isa_audit", isa);
        long long total_kernels = 0;
        long long e8_moe_kernels = 0;
        long long nonzero_scratch = 0;
        long long scratch_insns = 0;
        long long pcie_rmw = 0;
        bool isa_pass = false;
        isa.integer("total_kernels", total_kernels);
        isa.integer("e8_rans4_moe_kernels", e8_moe_kernels);
        isa.integer("nonzero_scratch", nonzero_scratch);
        isa.integer("scratch_insns", scratch_insns);
        isa.integer("pcie_rmw_atomics", pcie_rmw);
        isa.boolean("pass", isa_pass);
        chk(total_kernels >= kExpectedMi50Kernels, "total_kernels < 220");
        chk(e8_moe_kernels >= 1, "e8_rans4_moe_kernels < 1");
        chk(nonzero_scratch == 0, "nonzero_scratch != 0");
        chk(scratch_insns == 0, "scratch_insns != 0");
        chk(pcie_rmw == 0, "pcie_rmw_atomics != 0");
        chk(isa_pass, "gfx906_isa_audit.pass != true");
        if (nonzero_scratch == 0 && scratch_insns == 0 && pcie_rmw == 0 &&
            total_kernels >= kExpectedMi50Kernels) {
            r.mi50_zero_scratch_kernels = total_kernels;
        }
    }

    {
        ObjRef sp;
        root.obj("tier_split_384_backbone_plus_384_mtp", sp);
        long long tp3 = 0;
        long long dev3 = 0;
        long long dev4 = 0;
        long long mtp = 0;
        long long p150 = 0;
        long long ddr4 = 0;
        long long covered = 0;
        sp.integer("tp3_3x32g_mi50", tp3);
        sp.integer("dev3_16g_mi50", dev3);
        sp.integer("dev4_16g_mi50", dev4);
        sp.integer("dev4_mtp_experts", mtp);
        sp.integer("p150a_3x32g_gddr6_e8_int4_rank24", p150);
        sp.integer("ddr4_26core_avx2", ddr4);
        sp.integer("total_routed_experts_covered", covered);
        chk(tp3 == 101, "tp3_3x32g_mi50 != 101");
        chk(dev3 == 19, "dev3_16g_mi50 != 19");
        chk(dev4 == 9, "dev4_16g_mi50 != 9");
        chk(mtp == 384, "dev4_mtp_experts != 384");
        chk(p150 == 100, "p150a_3x32g_gddr6_e8_int4_rank24 != 100");
        chk(ddr4 == 155, "ddr4_26core_avx2 != 155");
        chk(tp3 + dev3 + dev4 + p150 + ddr4 == 384, "backbone split does not sum to 384");
        chk(covered == kExpectedExperts, "total_routed_experts_covered != 15744");
    }

    {
        ObjRef sd;
        root.obj("mi50_zero_copy_gen4_sdma_cold_prefill", sd);
        long long pinned_layers = 0;
        double pinned_gib = 0.0;
        double dev3_gbps = 0.0;
        double dev4_gbps = 0.0;
        double dev3_cos = 0.0;
        double dev4_cos = 0.0;
        long long nans = 0;
        long long neg0 = 0;
        bool pass = false;
        sd.integer("ddr4_arenas_pinned_layers", pinned_layers);
        sd.number("ddr4_arenas_pinned_gib", pinned_gib);
        sd.number("dev3_h2d_gbps", dev3_gbps);
        sd.number("dev4_h2d_gbps", dev4_gbps);
        sd.number("dev3_cos_vs_ref_f32", dev3_cos);
        sd.number("dev4_cos_vs_ref_bf16", dev4_cos);
        sd.integer("nans", nans);
        sd.integer("neg0_leaks", neg0);
        sd.boolean("pass", pass);
        chk(pinned_layers == 40, "DDR4 pinned layers != 40");
        chk(pinned_gib == 100.0, "DDR4 pinned GiB != 100.0");
        chk(dev3_gbps > 0.0 && dev4_gbps > 0.0, "SDMA GB/s must be positive");
        chk(dev3_cos >= 0.9999 && dev4_cos >= 0.9999, "zero-copy SDMA cosine below 0.9999");
        chk(nans == 0 && neg0 == 0, "SDMA nans/neg0_leaks must be 0");
        chk(pass, "SDMA pass != true");
    }

    {
        ObjRef tp;
        root.obj("mi50_tp3_sum_m8_4exp", tp);
        double cos = 0.0;
        long long repeat_diffs = 0;
        long long nans = 0;
        long long neg0 = 0;
        bool pass = false;
        tp.number("cos_vs_fp64", cos);
        tp.integer("repeat_diffs", repeat_diffs);
        tp.integer("nans", nans);
        tp.integer("neg0_leaks", neg0);
        tp.boolean("pass", pass);
        chk(cos >= 0.9999, "MI50 TP3 cos_vs_fp64 below 0.9999");
        chk(repeat_diffs == 0, "MI50 TP3 repeat_diffs != 0");
        chk(nans == 0 && neg0 == 0, "MI50 TP3 nans/neg0_leaks != 0");
        chk(pass, "MI50 TP3 pass != true");
    }

    {
        ObjRef g3;
        root.obj("mi50_gpu3_unsharded_m8_4exp", g3);
        double cos = 0.0;
        long long repeat_diffs = 0;
        long long nans = 0;
        long long neg0 = 0;
        bool pass = false;
        g3.number("cos_vs_fp64", cos);
        g3.integer("repeat_diffs", repeat_diffs);
        g3.integer("nans", nans);
        g3.integer("neg0_leaks", neg0);
        g3.boolean("pass", pass);
        chk(cos >= 0.9999, "MI50 GPU3 cos_vs_fp64 below 0.9999");
        chk(repeat_diffs == 0, "MI50 GPU3 repeat_diffs != 0");
        chk(nans == 0 && neg0 == 0, "MI50 GPU3 nans/neg0_leaks != 0");
        chk(pass, "MI50 GPU3 pass != true");
    }

    {
        ObjRef dp;
        root.obj("ddr4_avx2_vs_mi50_gpu3_parity", dp);
        double cos = 0.0;
        bool lut = false;
        long long nans = 0;
        long long neg0 = 0;
        bool pass = false;
        dp.number("cos_vs_mi50_gpu3", cos);
        dp.boolean("branchless_coset_lut16", lut);
        dp.integer("nans", nans);
        dp.integer("neg0_leaks", neg0);
        dp.boolean("pass", pass);
        chk(cos >= 0.9999, "DDR4 AVX2 cos_vs_mi50_gpu3 below 0.9999");
        chk(lut, "branchless_coset_lut16 != true");
        chk(nans == 0 && neg0 == 0, "DDR4 AVX2 nans/neg0_leaks != 0");
        chk(pass, "DDR4 AVX2 pass != true");
    }
}

// ---------------------------------------------------------------------------
// P150A E8-Int4 + Rank-24 self-check receipt audit.
// ---------------------------------------------------------------------------

void audit_p150a(const std::string& path, Receipt& r, Audit& a) {
    JVal j;
    std::string err;
    if (!load_json_file(path, j, err)) {
        a.fail("p150a: " + err);
        return;
    }
    ObjRef root{&j, "p150a", &a};
    auto chk = [&](bool cond, const std::string& msg) {
        if (!cond) a.fail("p150a: " + msg);
    };

    std::string rel;
    root.string("release_tag", rel);
    chk(rel == kReleaseTag, "release_tag mismatch");

    long long h4 = 0;
    long long w4 = 0;
    bool all_pass = false;
    root.integer("hlut4_tensors_loaded", h4);
    root.integer("wht128_tensors_loaded", w4);
    root.boolean("all_pass", all_pass);
    chk(h4 == 0, "hlut4_tensors_loaded != 0");
    chk(w4 == 0, "wht128_tensors_loaded != 0");
    chk(all_pass, "all_pass != true");
    r.hlut4_tensors += h4;
    r.wht128_tensors += w4;

    long long experts_per_layer = 0;
    long long total_experts = 0;
    long long hot_l1_shards = 0;
    double hot_l1_agg_mib = 0.0;
    double gddr6_gib = 0.0;
    long long bank0 = 0;
    long long bank0_limit = 0;
    root.integer("experts_per_layer", experts_per_layer);
    root.integer("total_experts_40l", total_experts);
    root.integer("hot_l1_shards_per_card", hot_l1_shards);
    root.number("hot_l1_aggregate_mib", hot_l1_agg_mib);
    root.number("gddr6_per_card_gib", gddr6_gib);
    root.integer("bank0_l1_bytes", bank0);
    root.integer("bank0_l1_limit_bytes", bank0_limit);
    chk(experts_per_layer == kExpectedP150aExpertsPerLayer, "experts_per_layer != 100");
    chk(total_experts == kExpectedP150aTotalExperts, "total_experts_40l != 4000");
    chk(hot_l1_shards == 8, "hot_l1_shards_per_card != 8");
    chk(hot_l1_agg_mib > 177.0 && hot_l1_agg_mib < 178.0, "hot_l1_aggregate_mib out of range");
    chk(gddr6_gib >= 29.0 && gddr6_gib <= 31.0, "gddr6_per_card_gib out of range");
    chk(bank0 > 0 && bank0 < bank0_limit, "bank0_l1_bytes must fit under bank0_l1_limit_bytes");

    const JVal* batches = nullptr;
    root.array("batches", batches);
    bool found_m1 = false;
    double m1_ms = 0.0;
    double m1_cos = 0.0;
    if (batches != nullptr) {
        if (batches->arr.empty()) a.fail("p150a: batches array is empty");
        for (size_t i = 0; i < batches->arr.size(); ++i) {
            const std::string bctx = "p150a.batches[" + std::to_string(i) + "]";
            ObjRef b{&batches->arr[i], bctx, &a};
            long long M = 0;
            long long nonfinite = 0;
            long long stale = 0;
            double l1_cos = 0.0;
            double min_cos = 0.0;
            bool row0 = false;
            double lat = 0.0;
            bool pass = false;
            b.integer("M", M);
            b.integer("nonfinite", nonfinite);
            b.integer("stale", stale);
            b.number("l1_vs_dram_cos", l1_cos);
            b.number("min_cos_vs_fp64", min_cos);
            b.boolean("row0_bit_exact_m1", row0);
            b.number("lat_ms_per_layer", lat);
            b.boolean("pass", pass);
            if (nonfinite != 0) a.fail(bctx + ": nonfinite != 0");
            if (stale != 0) a.fail(bctx + ": stale != 0");
            if (l1_cos != 1.0) a.fail(bctx + ": l1_vs_dram_cos != 1.0");
            if (!row0) a.fail(bctx + ": row0_bit_exact_m1 != true");
            if (!pass) a.fail(bctx + ": pass != true");
            if (!(min_cos >= 0.98 && min_cos <= 1.0)) a.fail(bctx + ": min_cos_vs_fp64 below 0.98");
            if (!(lat > 0.0 && lat < 1000.0)) a.fail(bctx + ": lat_ms_per_layer out of range");
            if (M == 1) {
                found_m1 = true;
                m1_ms = lat;
                m1_cos = min_cos;
            }
        }
    }
    chk(found_m1, "batches missing M=1 entry");
    chk(m1_ms > 0.0 && m1_ms <= 5.0, "p150a M=1 lat_ms_per_layer out of range");
    chk(m1_cos >= 0.99990 && m1_cos <= 1.0, "p150a M=1 min_cos_vs_fp64 below 0.99990");
    r.p150a_experts_per_layer = experts_per_layer;
    r.p150a_m1_ms = m1_ms;
    r.p150a_m1_cos = m1_cos;
}

// ---------------------------------------------------------------------------
// Track 3 NVIDIA CUDA 13.0 warp32 receipt audit.
// ---------------------------------------------------------------------------

void audit_track3(const std::string& path, Receipt& r, Audit& a) {
    JVal j;
    std::string err;
    if (!load_json_file(path, j, err)) {
        a.fail("track3: " + err);
        return;
    }
    ObjRef root{&j, "track3", &a};
    auto chk = [&](bool cond, const std::string& msg) {
        if (!cond) a.fail("track3: " + msg);
    };

    std::string rel;
    root.string("release_tag", rel);
    chk(rel == kReleaseTag, "release_tag mismatch");

    long long h4 = 0;
    long long w4 = 0;
    long long py = 0;
    bool all_pass = false;
    bool dsv41_r4 = false;
    bool dsv41_r3 = false;
    bool biomed_r4 = false;
    bool biomed_r3 = false;
    std::string stack;
    std::string kernel_src;
    root.integer("hlut4_tensors_loaded", h4);
    root.integer("wht128_tensors_loaded", w4);
    root.integer("python_files", py);
    root.boolean("all_pass", all_pass);
    root.boolean("dsv41_e8_rans4_pass", dsv41_r4);
    root.boolean("dsv41_e8_rans3_pass", dsv41_r3);
    root.boolean("biomed_d512_e8_rans4_pass", biomed_r4);
    root.boolean("biomed_d768_e8_rans3_pass", biomed_r3);
    root.string("stack_frame_contract", stack);
    root.string("kernel_source", kernel_src);
    chk(h4 == 0, "hlut4_tensors_loaded != 0");
    chk(w4 == 0, "wht128_tensors_loaded != 0");
    chk(py == 0, "python_files != 0");
    chk(stack == "STACK:0 LOCAL:0", "stack_frame_contract != STACK:0 LOCAL:0");
    chk(kernel_src == kExpectedCudaKernel, "kernel_source mismatch");
    chk(dsv41_r4 && dsv41_r3, "DSV41 E8-RANS4/RANS3 CUDA parity failed");
    chk(biomed_r4 && biomed_r3, "Biomed E8-RANS4/RANS3 CUDA parity failed");
    chk(all_pass, "all_pass != true");
    r.hlut4_tensors += h4;
    r.wht128_tensors += w4;
    r.track3_cuda_all_pass = all_pass && h4 == 0 && w4 == 0 && py == 0 &&
                              stack == "STACK:0 LOCAL:0" && kernel_src == kExpectedCudaKernel &&
                              dsv41_r4 && dsv41_r3 && biomed_r4 && biomed_r3;
}

// ---------------------------------------------------------------------------
// Track 2 Cloud TPU Trillium v6e Pallas receipts audit (3 studies).
// ---------------------------------------------------------------------------

void audit_track2(const std::string& dir, Receipt& r, Audit& a) {
    long long local_h4 = 0;
    long long local_w4 = 0;
    bool all_ok = true;
    auto chk = [&](bool cond, const std::string& msg) {
        if (!cond) {
            a.fail("track2: " + msg);
            all_ok = false;
        }
    };
    auto common = [&](const std::string& path, const char* label, ObjRef& root, JVal& storage) -> bool {
        std::string err;
        if (!load_json_file(path, storage, err)) {
            a.fail(std::string("track2: ") + label + ": " + err);
            all_ok = false;
            return false;
        }
        root = ObjRef{&storage, std::string("track2.") + label, &a};
        std::string rel;
        std::string status;
        long long h4 = 0;
        long long w4 = 0;
        root.string("release_tag", rel);
        root.string("status", status);
        root.integer("hlut4_tensors_loaded", h4);
        root.integer("wht128_tensors_loaded", w4);
        chk(rel == kReleaseTag, std::string(label) + ": release_tag mismatch");
        chk(status == "PASS", std::string(label) + ": status != PASS");
        chk(h4 == 0, std::string(label) + ": hlut4_tensors_loaded != 0");
        chk(w4 == 0, std::string(label) + ": wht128_tensors_loaded != 0");
        local_h4 += h4;
        local_w4 += w4;
        return true;
    };

    // Track 2 / DSV41
    {
        JVal j;
        ObjRef root;
        if (common(dir + "/stage_h_track2_dsv41_tpu_pallas_receipt.json", "dsv41", root, j)) {
            double swiglu_cos = 0.0;
            root.number("swiglu10_cosine_vs_fp64", swiglu_cos);
            chk(swiglu_cos == 1.0, "dsv41: swiglu10_cosine_vs_fp64 != 1.0");
            ObjRef live;
            root.obj("live_shard_audit", live);
            std::string lstatus;
            long long lh4 = 0;
            long long lw4 = 0;
            live.string("status", lstatus);
            live.integer("hlut4_tensors", lh4);
            live.integer("wht128_tensors", lw4);
            chk(lstatus == "PASS", "dsv41: live_shard_audit.status != PASS");
            chk(lh4 == 0, "dsv41: live_shard_audit.hlut4_tensors != 0");
            chk(lw4 == 0, "dsv41: live_shard_audit.wht128_tensors != 0");
            local_h4 += lh4;
            local_w4 += lw4;
        }
    }
    // Track 2 / Biomed
    {
        JVal j;
        ObjRef root;
        if (common(dir + "/stage_h_track2_biomed_tpu_pallas_receipt.json", "biomed", root, j)) {
            bool mrl_fail_closed = false;
            root.boolean("mrl_128_fail_closed", mrl_fail_closed);
            chk(mrl_fail_closed, "biomed: mrl_128_fail_closed != true");
            ObjRef live;
            root.obj("live_checkpoint_audit", live);
            std::string lstatus;
            long long lh4 = 0;
            long long lw4 = 0;
            live.string("status", lstatus);
            live.integer("hlut4_tensors_loaded", lh4);
            live.integer("wht128_tensors_loaded", lw4);
            chk(lstatus == "PASS", "biomed: live_checkpoint_audit.status != PASS");
            chk(lh4 == 0, "biomed: live_checkpoint_audit.hlut4_tensors_loaded != 0");
            chk(lw4 == 0, "biomed: live_checkpoint_audit.wht128_tensors_loaded != 0");
            local_h4 += lh4;
            local_w4 += lw4;
        }
    }
    // Track 2 / CellGemma
    {
        JVal j;
        ObjRef root;
        if (common(dir + "/stage_h_track2_cellgemma_tpu_pallas_receipt.json", "cellgemma", root, j)) {
            ObjRef live;
            root.obj("live_checkpoint_audit", live);
            std::string lstatus;
            long long lh4 = 0;
            long long lw4 = 0;
            double file_gib = 0.0;
            bool fits = false;
            live.string("status", lstatus);
            live.integer("hlut4_tensors_loaded", lh4);
            live.integer("wht128_tensors_loaded", lw4);
            live.number("file_gib", file_gib);
            live.boolean("fits_free_colab_v5e1_16gib", fits);
            chk(lstatus == "PASS", "cellgemma: live_checkpoint_audit.status != PASS");
            chk(lh4 == 0, "cellgemma: live_checkpoint_audit.hlut4_tensors_loaded != 0");
            chk(lw4 == 0, "cellgemma: live_checkpoint_audit.wht128_tensors_loaded != 0");
            chk(fits, "cellgemma: fits_free_colab_v5e1_16gib != true");
            chk(file_gib > 0.0 && file_gib < 10.5, "cellgemma: file_gib not All-HBM < 10.5 GiB");
            local_h4 += lh4;
            local_w4 += lw4;
        }
    }
    r.hlut4_tensors += local_h4;
    r.wht128_tensors += local_w4;
    r.track2_tpu_all_pass = all_ok && local_h4 == 0 && local_w4 == 0;
}

// ---------------------------------------------------------------------------
// Live (read-only) :8042 /health audit.
// ---------------------------------------------------------------------------

void audit_health(const JVal& j, Receipt& r, Audit& a) {
    ObjRef root{&j, "health", &a};
    auto chk = [&](bool cond, const std::string& msg) {
        if (!cond) a.fail("health: " + msg);
    };
    std::string status;
    std::string model;
    bool ready = false;
    bool moe_all = false;
    long long h4 = 0;
    long long w4 = 0;
    long long active = 0;
    long long shards = 0;
    long long live_calls = 0;
    root.string("status", status);
    root.boolean("ready", ready);
    root.string("model", model);
    root.boolean("e8_rans4_moe_layers_all", moe_all);
    root.integer("hlut4_tensors_loaded", h4);
    root.integer("wht128_tensors_loaded", w4);
    root.integer("e8_rans4_tensors_active", active);
    root.integer("xet_base_moe_shards", shards);
    root.integer("e8_rans4_live_calls", live_calls);
    chk(status == "ok", "status != ok");
    chk(ready, "ready != true");
    chk(model == kModelId, "model != " + std::string(kModelId));
    chk(moe_all, "e8_rans4_moe_layers_all != true");
    chk(h4 == 0, "hlut4_tensors_loaded != 0");
    chk(w4 == 0, "wht128_tensors_loaded != 0");
    chk(active == kExpectedExperts, "e8_rans4_tensors_active != 15744");
    chk(shards == kExpectedExperts, "xet_base_moe_shards != 15744");
    chk(live_calls >= 1, "e8_rans4_live_calls < 1");
    r.e8_rans4_live_calls = live_calls;
    r.hlut4_tensors += h4;
    r.wht128_tensors += w4;
}

// ---------------------------------------------------------------------------
// Exact 25-key flat JSON receipt.
// ---------------------------------------------------------------------------

std::string build_receipt_json(const Receipt& r) {
    std::ostringstream o;
    o << "{\n";
    o << "  \"receipt_id\": \"" << kReceiptId << "\",\n";
    o << "  \"release_tag\": \"" << kReleaseTag << "\",\n";
    o << "  \"shards_verified\": " << r.shards_verified << ",\n";
    o << "  \"experts_transcoded\": " << r.experts_transcoded << ",\n";
    o << "  \"layers_moe\": " << r.layers_moe << ",\n";
    o << "  \"mtp_shards\": " << r.mtp_shards << ",\n";
    o << "  \"e8_rans4_effective_bpw\": " << fmt_fixed(r.e8_rans4_effective_bpw, 6) << ",\n";
    o << "  \"e8_rans3_effective_bpw\": " << fmt_fixed(r.e8_rans3_effective_bpw, 6) << ",\n";
    o << "  \"e8_rans4_mean_sqnr_db\": " << fmt_fixed(r.e8_rans4_mean_sqnr_db, 4) << ",\n";
    o << "  \"e8_rans3_mean_sqnr_db\": " << fmt_fixed(r.e8_rans3_mean_sqnr_db, 4) << ",\n";
    o << "  \"e8_rans4_min_swiglu_cos\": " << fmt_fixed(r.e8_rans4_min_swiglu_cos, 6) << ",\n";
    o << "  \"e8_rans3_min_swiglu_cos\": " << fmt_fixed(r.e8_rans3_min_swiglu_cos, 6) << ",\n";
    o << "  \"total_bit_diffs\": " << r.total_bit_diffs << ",\n";
    o << "  \"total_neg0_leaks\": " << r.total_neg0_leaks << ",\n";
    o << "  \"hlut4_tensors\": " << r.hlut4_tensors << ",\n";
    o << "  \"wht128_tensors\": " << r.wht128_tensors << ",\n";
    o << "  \"unclamped_pct_min\": " << fmt_fixed(r.unclamped_pct_min, 1) << ",\n";
    o << "  \"mi50_zero_scratch_kernels\": " << r.mi50_zero_scratch_kernels << ",\n";
    o << "  \"p150a_experts_per_layer\": " << r.p150a_experts_per_layer << ",\n";
    o << "  \"p150a_m1_ms\": " << fmt_fixed(r.p150a_m1_ms, 3) << ",\n";
    o << "  \"p150a_m1_cos\": " << fmt_fixed(r.p150a_m1_cos, 7) << ",\n";
    o << "  \"e8_rans4_live_calls\": " << r.e8_rans4_live_calls << ",\n";
    o << "  \"track2_tpu_all_pass\": " << (r.track2_tpu_all_pass ? "true" : "false") << ",\n";
    o << "  \"track3_cuda_all_pass\": " << (r.track3_cuda_all_pass ? "true" : "false") << ",\n";
    o << "  \"all_pass\": true\n";
    o << "}\n";
    return o.str();
}

void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0 << " [options]\n"
        << "  --stream <path>        43-line stream receipt JSONL (default: stage_h/receipts/stage_h2_stream_receipts.jsonl)\n"
        << "  --receipts-dir <dir>   directory holding Stage H2/Track 2/Track 3 receipts (default: iso-audit-pack/receipts)\n"
        << "  --out <path>           output receipt JSON (default: <receipts-dir>/stage_h2_dsv41_native_e8_rans_receipt.json)\n"
        << "  --health-json <path>   read a saved /health snapshot instead of live GET (for deterministic re-runs)\n"
        << "  --save-health <path>   write the raw /health JSON body used for this receipt\n"
        << "  --health-host <host>   loopback host (default: 127.0.0.1)\n"
        << "  --health-port <port>   loopback port (default: 8042)\n"
        << "  --help                 show this help\n"
        << "\n"
        << "Read-only: only GET /health is ever issued; /v1/chat/completions is never called.\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string stream_path = "stage_h/receipts/stage_h2_stream_receipts.jsonl";
    std::string receipts_dir = "iso-audit-pack/receipts";
    std::string out_path;
    std::string health_json_path;
    std::string save_health_path;
    std::string health_host = "127.0.0.1";
    std::string health_port = "8042";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const std::string& name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "[AGGREGATOR] FAIL: missing value for " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--stream") {
            const char* v = need_value(arg);
            if (v == nullptr) return 2;
            stream_path = v;
        } else if (arg == "--receipts-dir") {
            const char* v = need_value(arg);
            if (v == nullptr) return 2;
            receipts_dir = v;
        } else if (arg == "--out") {
            const char* v = need_value(arg);
            if (v == nullptr) return 2;
            out_path = v;
        } else if (arg == "--health-json") {
            const char* v = need_value(arg);
            if (v == nullptr) return 2;
            health_json_path = v;
        } else if (arg == "--save-health") {
            const char* v = need_value(arg);
            if (v == nullptr) return 2;
            save_health_path = v;
        } else if (arg == "--health-host") {
            const char* v = need_value(arg);
            if (v == nullptr) return 2;
            health_host = v;
        } else if (arg == "--health-port") {
            const char* v = need_value(arg);
            if (v == nullptr) return 2;
            health_port = v;
        } else {
            std::cerr << "[AGGREGATOR] FAIL: unknown argument '" << arg << "'\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (out_path.empty()) {
        out_path = receipts_dir + "/stage_h2_dsv41_native_e8_rans_receipt.json";
    }

    Audit audit;
    Receipt r;

    // 1) Stream receipt: 43 shards / 15,744 experts.
    audit_stream(stream_path, r, audit);

    // 2) Hardware-track receipts.
    audit_mi50(receipts_dir + "/stage_h2_mi50_ddr4_e8_parity_receipt.json", r, audit);
    audit_p150a(receipts_dir + "/stage_h2_p150a_e8_bfp8_selfcheck_receipt.json", r, audit);
    audit_track3(receipts_dir + "/stage_h_track3_cuda_warp32_parity_receipt.json", r, audit);
    audit_track2(receipts_dir, r, audit);

    // 3) Read-only live /health snapshot (or a saved snapshot for deterministic re-runs).
    std::string health_raw;
    std::string health_err;
    bool health_loaded = false;
    if (!health_json_path.empty()) {
        if (load_text_file(health_json_path, health_raw, health_err)) {
            health_loaded = true;
        } else {
            audit.fail("health snapshot: " + health_err);
        }
    } else {
        if (http_get_loopback(health_host, health_port, "/health", health_raw, health_err)) {
            health_loaded = true;
        } else {
            audit.fail("health GET: " + health_err);
        }
    }
    if (health_loaded) {
        if (!save_health_path.empty()) {
            std::string werr;
            if (!write_text_file(save_health_path, health_raw, werr)) {
                audit.fail("save-health: " + werr);
            }
        }
        JVal hj;
        JParser hp(health_raw);
        if (!hp.parse(hj)) {
            audit.fail("health: " + hp.error());
        } else {
            audit_health(hj, r, audit);
        }
    }

    // 4) Cross-receipt invariants (fail-closed).
    if (r.hlut4_tensors != 0) {
        audit.fail("cross: aggregate hlut4_tensors=" + std::to_string(r.hlut4_tensors) + " != 0");
    }
    if (r.wht128_tensors != 0) {
        audit.fail("cross: aggregate wht128_tensors=" + std::to_string(r.wht128_tensors) + " != 0");
    }
    if (r.mi50_zero_scratch_kernels < kExpectedMi50Kernels) {
        audit.fail("cross: mi50_zero_scratch_kernels < 220");
    }
    if (r.p150a_experts_per_layer < kExpectedP150aExpertsPerLayer) {
        audit.fail("cross: p150a_experts_per_layer < 100");
    }
    if (!(r.p150a_m1_cos >= 0.99990)) {
        audit.fail("cross: p150a_m1_cos < 0.99990");
    }
    if (r.e8_rans4_live_calls < 1) {
        audit.fail("cross: e8_rans4_live_calls < 1");
    }
    if (!r.track2_tpu_all_pass) audit.fail("cross: track2_tpu_all_pass != true");
    if (!r.track3_cuda_all_pass) audit.fail("cross: track3_cuda_all_pass != true");

    if (!audit.ok()) {
        for (const auto& e : audit.errors) {
            std::cerr << "[AGGREGATOR] FAIL: " << e << "\n";
        }
        std::cerr << "[AGGREGATOR] FAIL: " << audit.errors.size()
                  << " invariant(s) violated; receipt NOT written\n";
        return 2;
    }

    const std::string json = build_receipt_json(r);
    std::string werr;
    if (!write_text_file(out_path, json, werr)) {
        std::cerr << "[AGGREGATOR] FAIL: " << werr << "\n";
        return 2;
    }
    std::cout << json;
    std::cout.flush();

    std::cerr << "[AGGREGATOR] PASS: wrote " << out_path << " (" << json.size() << " bytes)\n"
              << "[AGGREGATOR] PASS: shards=" << r.shards_verified
              << " experts=" << r.experts_transcoded
              << " layers_moe=" << r.layers_moe
              << " mtp_shards=" << r.mtp_shards
              << " hlut4=" << r.hlut4_tensors
              << " wht128=" << r.wht128_tensors
              << " bit_diffs=" << r.total_bit_diffs
              << " neg0=" << r.total_neg0_leaks
              << " unclamped_min=" << fmt_fixed(r.unclamped_pct_min, 1) << "\n"
              << "[AGGREGATOR] PASS: e8_rans4_bpw=" << fmt_fixed(r.e8_rans4_effective_bpw, 6)
              << " e8_rans3_bpw=" << fmt_fixed(r.e8_rans3_effective_bpw, 6)
              << " e8_rans4_sqnr=" << fmt_fixed(r.e8_rans4_mean_sqnr_db, 4)
              << " e8_rans3_sqnr=" << fmt_fixed(r.e8_rans3_mean_sqnr_db, 4)
              << " e8_rans4_min_cos=" << fmt_fixed(r.e8_rans4_min_swiglu_cos, 6)
              << " e8_rans3_min_cos=" << fmt_fixed(r.e8_rans3_min_swiglu_cos, 6) << "\n"
              << "[AGGREGATOR] PASS: mi50_kernels=" << r.mi50_zero_scratch_kernels
              << " p150a_experts_per_layer=" << r.p150a_experts_per_layer
              << " p150a_m1_ms=" << fmt_fixed(r.p150a_m1_ms, 3)
              << " p150a_m1_cos=" << fmt_fixed(r.p150a_m1_cos, 7)
              << " live_calls=" << r.e8_rans4_live_calls
              << " track2=" << (r.track2_tpu_all_pass ? "PASS" : "FAIL")
              << " track3=" << (r.track3_cuda_all_pass ? "PASS" : "FAIL")
              << " all_pass=true\n";
    return 0;
}
