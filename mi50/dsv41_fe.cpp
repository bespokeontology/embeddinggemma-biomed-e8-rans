// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 OpenAI + Anthropic Compatible HTTP + SSE Server for DeepSeek-V4.1-Flash-1214 (Wave 11)
// Drives Dsv41Runtime (5x MI50 128 GiB + 3x Blackhole P150A 96 GiB + 26-core AVX2 DDR4 + Lossless Engram +
// DeepSeek-ViT + 100% HBM2 DSpark + ContextLzLookaheadDrafter).
// Zero Python anywhere. Supports /health, /v1/models, /v1/tokenize, /v1/shutdown, /v1/admin/dump_router_stats,
// and /v1/chat/completions + /anthropic/v1/messages with streaming reasoning_content, content, parallel tool_calls.

#include "../src/dsv41_applied_ontology.hpp"
#include "../src/dsv41_sub_isa_invariant_gate.hpp"
#include "dsv41_anthropic_messages.hpp"
#include "dsv41_kd_canonical_ingest.hpp"
#include "dsv41_live_progress.hpp"
#include "dsv41_runtime.hpp"
#include "dsv41_e8_rans4_kernels.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

volatile std::sig_atomic_t g_stop_server = 0;
int g_wake_pipe[2] = {-1, -1};

void on_sig(int) {
    g_stop_server = 1;
    const int wfd = g_wake_pipe[1];
    if (wfd >= 0) {
        const char b = 'q';
        const ssize_t r = ::write(wfd, &b, 1);
        (void)r;
    }
}

struct ActiveConnTracker {
    std::mutex mtx;
    std::condition_variable cv;
    size_t active = 0;

    void enter() {
        std::lock_guard<std::mutex> lk(mtx);
        ++active;
    }
    void leave() {
        std::lock_guard<std::mutex> lk(mtx);
        if (active > 0) --active;
        if (active == 0) cv.notify_all();
    }
    void wait_all_drained(int timeout_ms = 15000) {
        std::unique_lock<std::mutex> lk(mtx);
        (void)cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return active == 0; });
    }
};

struct ActiveConnGuard {
    ActiveConnTracker* tracker;
    ~ActiveConnGuard() {
        if (tracker) tracker->leave();
    }
};

bool send_all(int fd, const char* buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::send(fd, buf + off, len - off, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

bool client_disconnected(int fd) {
    char c = 0;
    ssize_t r = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) return true;  // Clean FIN from peer
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

enum class HttpReadStatus {
    Ok = 0,
    Closed = 1,
    BadRequest = 2,
    PayloadTooLarge = 3
};

bool parse_strict_uint64_dec(const std::string& s, size_t& out) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
    if (a >= b) return false;
    uint64_t v = 0;
    for (size_t i = a; i < b; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return false;
        v = v * 10ULL + d;
    }
    out = static_cast<size_t>(v);
    return true;
}

bool parse_strict_chunk_hex(const std::string& s, size_t& out) {
    size_t end = s.find(';');
    if (end == std::string::npos) end = s.size();
    size_t a = 0;
    while (a < end && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (end > a && (s[end - 1] == ' ' || s[end - 1] == '\t')) --end;
    if (a >= end) return false;
    uint64_t v = 0;
    for (size_t i = a; i < end; ++i) {
        const char ch = s[i];
        uint64_t d = 0;
        if (ch >= '0' && ch <= '9') d = uint64_t(ch - '0');
        else if (ch >= 'a' && ch <= 'f') d = uint64_t(10 + ch - 'a');
        else if (ch >= 'A' && ch <= 'F') d = uint64_t(10 + ch - 'A');
        else return false;
        if (v > (UINT64_MAX >> 4)) return false;
        v = (v << 4) | d;
    }
    out = static_cast<size_t>(v);
    return true;
}

HttpReadStatus read_http_request(int fd, HttpRequest& req, size_t max_chat_body_bytes, size_t max_ingest_body_bytes) {
    constexpr size_t kMaxHeaderBytes = 128ULL * 1024ULL;
    std::string raw;
    raw.reserve(8192);
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return HttpReadStatus::Closed;
        }
        raw.append(tmp, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if ((hdr_end == std::string::npos && raw.size() > kMaxHeaderBytes) ||
            (hdr_end not_eq std::string::npos && hdr_end > kMaxHeaderBytes)) {
            return HttpReadStatus::PayloadTooLarge;
        }
    }

    const std::string hdr_block = raw.substr(0, hdr_end);
    const size_t line_end = hdr_block.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        iss >> req.method >> req.path;
    }
    if (req.method.empty() || req.path.empty()) return HttpReadStatus::BadRequest;
    const size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);

    const size_t max_body_bytes =
        (req.path == "/v1/ingest/mmap") ? max_ingest_body_bytes : max_chat_body_bytes;

    size_t content_len = 0;
    bool has_content_len = false;
    bool chunked = false;
    {
        std::istringstream hs(hdr_block);
        std::string line;
        std::getline(hs, line);
        while (std::getline(hs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string k = line.substr(0, colon);
            for (char& ch : k) {
                if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
            }
            std::string v = line.substr(colon + 1);
            size_t a = 0;
            while (a < v.size() && (v[a] == ' ' || v[a] == '\t')) ++a;
            v = v.substr(a);
            if (k == "content-length") {
                size_t parsed_len = 0;
                if (!parse_strict_uint64_dec(v, parsed_len)) {
                    return HttpReadStatus::BadRequest;
                }
                if (has_content_len && parsed_len != content_len) {
                    return HttpReadStatus::BadRequest;
                }
                content_len = parsed_len;
                has_content_len = true;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& ch : vl) {
                    if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
                }
                size_t pos_te = 0U;
                while (pos_te < vl.size()) {
                    size_t comma = vl.find(',', pos_te);
                    if (comma == std::string::npos) comma = vl.size();
                    size_t b0 = pos_te, b1 = comma;
                    while (b0 < b1 && (vl[b0] == ' ' || vl[b0] == '\t')) ++b0;
                    while (b1 > b0 && (vl[b1 - 1U] == ' ' || vl[b1 - 1U] == '\t' || vl[b1 - 1U] == '\r')) --b1;
                    if (vl.substr(b0, b1 - b0) == "chunked") chunked = true;
                    else if (b1 > b0) return HttpReadStatus::BadRequest;
                    pos_te = comma + 1U;
                }
            }
        }
    }
    if (chunked && has_content_len) {
        return HttpReadStatus::BadRequest;
    }

    const size_t body_start = hdr_end + 4;
    if (!chunked) {
        if (content_len > max_body_bytes) {
            return HttpReadStatus::PayloadTooLarge;
        }
        req.body = raw.substr(body_start);
        if (req.body.size() > max_body_bytes) {
            return HttpReadStatus::PayloadTooLarge;
        }
        while (req.body.size() < content_len) {
            const size_t want = std::min(sizeof(tmp), content_len - req.body.size());
            ssize_t n = ::recv(fd, tmp, want, 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                return HttpReadStatus::Closed;
            }
            req.body.append(tmp, static_cast<size_t>(n));
        }
        if (req.body.size() > content_len) req.body.resize(content_len);
    } else {
        std::string buf = raw.substr(body_start);
        req.body.clear();
        while (true) {
            size_t crlf = buf.find("\r\n");
            while (crlf == std::string::npos) {
                if (buf.size() > 4096u) return HttpReadStatus::BadRequest;
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) continue;
                    return HttpReadStatus::Closed;
                }
                buf.append(tmp, static_cast<size_t>(n));
                crlf = buf.find("\r\n");
            }
            size_t chunk_sz = 0;
            if (!parse_strict_chunk_hex(buf.substr(0, crlf), chunk_sz)) {
                return HttpReadStatus::BadRequest;
            }
            buf.erase(0, crlf + 2);
            if (chunk_sz == 0) {
                while (buf.size() < 2U) {
                    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (n <= 0) {
                        if (n < 0 && errno == EINTR) continue;
                        return HttpReadStatus::Closed;
                    }
                    buf.append(tmp, static_cast<size_t>(n));
                }
                if (buf[0] not_eq '\r' || buf[1] not_eq '\n') {
                    if (buf.find("\r\n\r\n") == std::string::npos) return HttpReadStatus::BadRequest;
                }
                break;
            }
            if (chunk_sz > max_body_bytes || req.body.size() > max_body_bytes - chunk_sz) {
                return HttpReadStatus::PayloadTooLarge;
            }
            while (buf.size() < chunk_sz + 2) {
                const size_t need = (chunk_sz + 2) - buf.size();
                ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), need), 0);
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) continue;
                    return HttpReadStatus::Closed;
                }
                buf.append(tmp, static_cast<size_t>(n));
            }
            if (buf[chunk_sz] != '\r' || buf[chunk_sz + 1] != '\n') {
                return HttpReadStatus::BadRequest;
            }
            req.body.append(buf.data(), chunk_sz);
            buf.erase(0, chunk_sz + 2);
        }
    }
    return HttpReadStatus::Ok;
}

void send_json_response(int fd, int status, const std::string& status_text, const std::string& json_body,
                        bool ca_statutory_headers = false) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    if (ca_statutory_headers) {
        oss << "X-CA-NonHuman-Automated-System: true\r\n"
            << "X-CA-AB489-Licensed-Practitioner: false\r\n"
            << "X-CA-AB3030-Human-Review-Required: true\r\n"
            << "X-CA-SB1120-Autonomous-Denial-Prohibited: true\r\n";
    }
    oss << "Connection: close\r\n"
        << "Content-Length: " << json_body.size() << "\r\n\r\n"
        << json_body;
    (void)send_str(fd, oss.str());
}

std::atomic<uint64_t> g_req_counter{1};

const std::string& boot_nonce_hex() {
    static const std::string kNonce = []() {
        std::random_device rd;
        const uint64_t v = (uint64_t(rd()) << 32) ^ uint64_t(rd()) ^
                           uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
        char buf[20];
        std::snprintf(buf, sizeof(buf), "%012llx", static_cast<unsigned long long>(v & 0xFFFFFFFFFFFFULL));
        return std::string(buf);
    }();
    return kNonce;
}

uint64_t boot_call_seed() {
    static const uint64_t kSeed = []() {
        std::random_device rd;
        const uint64_t r = (uint64_t(rd()) % 900000ULL) + 100000ULL;
        return r * 100000ULL;
    }();
    return kSeed;
}

dsv41::JsonValue make_usage_json(int64_t prompt_toks, int64_t completion_toks, int64_t cached_toks) {
    const int64_t clamped_cached = std::clamp<int64_t>(cached_toks, 0, std::max<int64_t>(0, prompt_toks));
    const int64_t miss_toks = std::max<int64_t>(0, prompt_toks - clamped_cached);

    dsv41::JsonValue details = dsv41::JsonValue::make_object();
    details.set_key("cached_tokens", dsv41::JsonValue::make_int(clamped_cached));

    dsv41::JsonValue u = dsv41::JsonValue::make_object();
    u.set_key("prompt_tokens", dsv41::JsonValue::make_int(prompt_toks));
    u.set_key("completion_tokens", dsv41::JsonValue::make_int(completion_toks));
    u.set_key("total_tokens", dsv41::JsonValue::make_int(prompt_toks + completion_toks));
    u.set_key("prompt_tokens_details", std::move(details));
    u.set_key("prompt_cache_hit_tokens", dsv41::JsonValue::make_int(clamped_cached));
    u.set_key("prompt_cache_miss_tokens", dsv41::JsonValue::make_int(miss_toks));
    return u;
}

struct FeServerConfig {
    std::string default_model_id = "DeepSeek-V4.1-Flash-1214-WHT128-HLUT4";
    std::string search_url;
    int max_seq_len = 1048576;
    int default_reasoning_effort = dsv41::kDsv41DefaultReasoningEffort; // 100 (Max)
    int default_max_tokens = dsv41::kDsv41DefaultMaxTokens;             // 262144
    int max_output_tokens = dsv41::kDsv41ArchMaxOutputTokens;           // 393216
    int min_thinking_max_tokens = 0;
    // Stage I-M1 continuous decode batching (CA-21A):
    //   --max-batch-size 4 (default) sizes 4 x 262,144-tok per-stream arenas for the :3081 Agent Teamwork fleet;
    //   --max-batch-size 8 is opt-in for 8 x 131,072-tok arenas; --max-batch-size 1 keeps the legacy B=1 path.
    int max_batch_size = 4;
    int batch_microspec2 = 1;
    bool ca_statutory_headers = false;
    bool lossless_bf16_kv = false;
    bool applied_ontology_mode = false;
    std::string op_manifest_sha512;
    size_t max_chat_body_bytes = 8ULL * 1024ULL * 1024ULL;
    size_t max_ingest_body_bytes = 512ULL * 1024ULL * 1024ULL;
    std::string workspace_root = ".";
};

void inject_applied_ontology_prefix(dsv41::JsonValue& messages, const std::string& op_prefix) {
    if (op_prefix.empty() || !messages.is_array()) return;
    if (!messages.arr_val.empty() && messages.arr_val[0].is_object() &&
        messages.arr_val[0].get("role").as_str() == "system")
    {
        auto& sys_msg = messages.arr_val[0];
        if (sys_msg.has("content") && sys_msg.get("content").is_string()) {
            const std::string& cur = sys_msg.get("content").as_str();
            if (cur.rfind(op_prefix, 0) != 0) {
                sys_msg.set_key("content", op_prefix + "\n\n" + cur);
            }
            return;
        }
        if (sys_msg.has("content") && sys_msg.get("content").is_array()) {
            dsv41::JsonValue tb = dsv41::JsonValue::make_object();
            tb.set_key("type", "text");
            tb.set_key("text", op_prefix);
            for (auto& kv : sys_msg.obj_val) {
                if (kv.first == "content") {
                    auto& arr = kv.second.arr_val;
                    if (arr.empty() || !arr[0].is_object() || arr[0].get("text").as_str() != op_prefix) {
                        arr.insert(arr.begin(), std::move(tb));
                    }
                    break;
                }
            }
            return;
        }
    }
    dsv41::JsonValue sys_msg = dsv41::JsonValue::make_object();
    sys_msg.set_key("role", "system");
    sys_msg.set_key("content", op_prefix);
    messages.arr_val.insert(messages.arr_val.begin(), std::move(sys_msg));
}

std::string build_sse_headers(bool ca_statutory_headers) {
    std::string sse_hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    if (ca_statutory_headers) {
        sse_hdr +=
            "X-CA-NonHuman-Automated-System: true\r\n"
            "X-CA-AB489-Licensed-Practitioner: false\r\n"
            "X-CA-AB3030-Human-Review-Required: true\r\n"
            "X-CA-SB1120-Autonomous-Denial-Prohibited: true\r\n";
    }
    sse_hdr += "\r\n";
    return sse_hdr;
}

void log_fe_turn_telemetry(
    uint64_t req_num,
    const char* tag,
    const dsv41::Dsv41GenStats& stats,
    size_t tool_count,
    bool thinking_enabled,
    int reasoning_effort,
    int max_new_tokens,
    int server_search_reqs,
    const dsv41::Dsv41BatchTelemetry& batch_tel)
{
    const double reuse_tps = (stats.cached_prefix_tokens > 0)
                                 ? (1000.0 * stats.cached_prefix_tokens / std::max(stats.prefix_reuse_ms, 0.01))
                                 : 0.0;
    const double fresh_tps = (stats.fresh_prefill_ms > 0.0 && stats.prefilled_tokens > 0)
                                 ? (1000.0 * stats.prefilled_tokens / stats.fresh_prefill_ms)
                                 : 0.0;
    const double dec_tps = (stats.decode_ms > 0.0) ? (1000.0 * stats.completion_tokens / stats.decode_ms) : 0.0;
    const double acc_pct = (stats.dspark_drafted > 0)
                               ? (100.0 * double(stats.dspark_accepted) / double(stats.dspark_drafted))
                               : 0.0;
    const double tau = (stats.dspark_steps > 0)
                           ? (1.0 + double(stats.dspark_accepted) / double(stats.dspark_steps))
                           : 1.0;
    const uint64_t tree_m16 = stats.dspark_tree16_steps;
    const uint64_t tree_m8 = (stats.dspark_tree_steps >= tree_m16)
                                 ? (stats.dspark_tree_steps - tree_m16)
                                 : 0ULL;
    const uint64_t tree_dyn8 = stats.dspark_tree_dyn8_steps;
    char effort_buf[16];
    if (thinking_enabled && reasoning_effort > 0) {
        std::snprintf(effort_buf, sizeof(effort_buf), "%d", reasoning_effort);
    } else {
        std::snprintf(effort_buf, sizeof(effort_buf), "off");
    }
    char extra_note[224] = "";
    int off = 0;
    if (stats.images_encoded > 0 && size_t(off) < sizeof(extra_note)) {
        off += std::snprintf(extra_note + off, sizeof(extra_note) - size_t(off),
                             " | img=%d(%.1fms)", stats.images_encoded, stats.vit_encode_ms);
    }
    if (server_search_reqs > 0 && size_t(off) < sizeof(extra_note)) {
        off += std::snprintf(extra_note + off, sizeof(extra_note) - size_t(off), " | srv_search=%d", server_search_reqs);
    }
    if (stats.think_guard_triggered && size_t(off) < sizeof(extra_note)) {
        std::snprintf(extra_note + off, sizeof(extra_note) - size_t(off), " | ThinkGuard(rew=%u,p=%u)",
                      stats.think_guard_rewound, stats.think_guard_period);
    }
    std::printf("[DSV41_FE] #%llu %s OK | effort=%s max_new=%d tree_m8=%llu(dyn=%llu) tree_m16=%llu | "
                "prompt=%d (reuse=%d [radix=%d nvme_hit=%d (%.2fms) swa_rep=%d] in %.2fms=%.0f tok/s | fresh=%d in %.1fms=%.1f tok/s) | "
                "gen=%d in %.1fms=%.2f tok/s [bb=%.0fms p150=%.0fms dsp=%.0fms smp=%.0fms steps=%llu tau=%.2f] | "
                "stages[attn=%.0fms hsi=%.0fms moe=%.0fms p150w=%.0fms d34w=%.0fms ddr4w=%.0fms ovlp=%.0fms ar=%.0fms egw=%.1fms] | "
                "DSpark acc=%llu/%llu (%.1f%%, tree=%llu/%llu, dyn8=%llu/%llu, tree16=%llu/%llu) | tools=%zu | "
                "batch_slots=%d batch_width=%.2f batch_steps=%llu b_max_slots=%d%s\n",
                static_cast<unsigned long long>(req_num), tag,
                effort_buf, max_new_tokens,
                static_cast<unsigned long long>(tree_m8),
                static_cast<unsigned long long>(tree_dyn8),
                static_cast<unsigned long long>(tree_m16),
                stats.prompt_tokens,
                stats.cached_prefix_tokens, stats.radix_hit_tokens,
                stats.nvme_hit_tokens, stats.nvme_hydrate_ms, stats.swa_replay_tokens,
                stats.prefix_reuse_ms, reuse_tps,
                stats.prefilled_tokens, stats.fresh_prefill_ms, fresh_tps,
                stats.completion_tokens, stats.decode_ms, dec_tps,
                stats.dec_backbone_ms, stats.dec_p150_dev_ms, stats.dec_dspark_ms, stats.dec_sample_ms,
                static_cast<unsigned long long>(stats.dspark_steps), tau,
                stats.t_attn_ms, stats.t_hsi_index_ms, stats.t_mi50_moe_ms, stats.t_p150_wait_ms,
                stats.t_d34_wait_ms, stats.t_ddr4_wait_ms,
                stats.overlap_saved_ms, stats.t_allreduce_ms, stats.t_engram_wait_ms,
                static_cast<unsigned long long>(stats.dspark_accepted),
                static_cast<unsigned long long>(stats.dspark_drafted),
                acc_pct,
                static_cast<unsigned long long>(stats.dspark_tree_accepted),
                static_cast<unsigned long long>(stats.dspark_tree_steps),
                static_cast<unsigned long long>(stats.dspark_tree_dyn8_accepted),
                static_cast<unsigned long long>(stats.dspark_tree_dyn8_steps),
                static_cast<unsigned long long>(stats.dspark_tree16_accepted),
                static_cast<unsigned long long>(stats.dspark_tree16_steps),
                tool_count,
                batch_tel.active_slots, batch_tel.mean_width,
                static_cast<unsigned long long>(batch_tel.coalesced_steps),
                (batch_tel.b_max_slots > 0 ? batch_tel.b_max_slots : 1), extra_note);
    std::fflush(stdout);
}

// Stage I-M1 continuous-batch adapter (CA-21A). When the runtime scheduler is enabled and the
// request is text-only, the HTTP worker enqueues a ticket and waits on its condition variable
// instead of holding Dsv41Runtime::gen_mtx_ for the request lifetime. The runtime scheduler
// thread owns the coalesced decode steps and releases the arena slot on cancel.
std::atomic<uint64_t> g_batch_req_counter{1};

struct BatchRequestCancelGuard {
    dsv41::Dsv41Runtime* rt = nullptr;
    std::shared_ptr<dsv41::Dsv41BatchTicket> ticket;
    ~BatchRequestCancelGuard() {
        if (rt != nullptr && ticket) {
            rt->cancel_batch_request(ticket);
        }
    }
    BatchRequestCancelGuard(const BatchRequestCancelGuard&) = delete;
    BatchRequestCancelGuard& operator=(const BatchRequestCancelGuard&) = delete;
};

bool run_batched_or_legacy_generate(
    dsv41::Dsv41Runtime* rt,
    const std::vector<int32_t>& prompt_ids,
    const dsv41::Dsv41GenParams& params,
    dsv41::TokenStreamCallback on_tok,
    dsv41::Dsv41GenStats& out_stats,
    const std::vector<dsv41::Dsv41ImageSource>* images,
    dsv41::ProgressCallback on_progress,
    const std::function<bool()>& abort_requested,
    std::vector<int32_t>& out_tokens)
{
    out_tokens.clear();
    if (rt == nullptr) return false;
    if (!rt->continuous_batch_enabled() || images != nullptr) {
        out_tokens = rt->generate(prompt_ids, params, std::move(on_tok), out_stats,
                                  std::move(on_progress), images);
        return true;
    }

    dsv41::Dsv41BatchRequest breq;
    breq.request_id = g_batch_req_counter.fetch_add(1, std::memory_order_relaxed);
    breq.prompt_ids = prompt_ids;
    breq.params = params;
    std::shared_ptr<dsv41::Dsv41BatchTicket> ticket = rt->submit_batch_request(breq);
    if (!ticket) {
        out_tokens = rt->generate(prompt_ids, params, std::move(on_tok), out_stats,
                                  std::move(on_progress), images);
        return true;
    }

    BatchRequestCancelGuard cancel_guard{rt, ticket};
    for (;;) {
        std::deque<int32_t> ready;
        bool done = false;
        bool ok = false;
        bool cancelled = false;
        {
            std::unique_lock<std::mutex> lk(ticket->mtx);
            (void)ticket->cv.wait_for(lk, std::chrono::milliseconds(25), [&]() {
                return ticket->done || ticket->cancelled || !ticket->tokens.empty();
            });
            ready.swap(ticket->tokens);
            done = ticket->done;
            ok = ticket->ok;
            cancelled = ticket->cancelled;
        }
        while (!ready.empty()) {
            const int32_t tok_id = ready.front();
            ready.pop_front();
            out_tokens.push_back(tok_id);
            if (!on_tok(tok_id)) {
                std::lock_guard<std::mutex> lk(ticket->mtx);
                out_stats = ticket->stats;
                return false;
            }
        }
        if (done || cancelled) {
            {
                std::lock_guard<std::mutex> lk(ticket->mtx);
                out_stats = ticket->stats;
            }
            if (cancelled || !ok) {
                if (cancelled || (abort_requested && abort_requested())) return false;
                throw std::runtime_error("continuous batch request failed in runtime scheduler");
            }
            return true;
        }
        if (abort_requested && abort_requested()) {
            std::lock_guard<std::mutex> lk(ticket->mtx);
            out_stats = ticket->stats;
            return false;
        }
    }
}

void handle_connection(int fd, dsv41::Dsv41Runtime* rt, const FeServerConfig& cfg, ActiveConnTracker* tracker) {
    ActiveConnGuard conn_guard{tracker};
    const std::string& default_model_id = cfg.default_model_id;
    const std::string& search_url = cfg.search_url;
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    timeval sock_tv{};
    sock_tv.tv_sec = 300;
    sock_tv.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &sock_tv, sizeof(sock_tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &sock_tv, sizeof(sock_tv));

    HttpRequest req;
    const HttpReadStatus rstat = read_http_request(fd, req, cfg.max_chat_body_bytes, cfg.max_ingest_body_bytes);
    if (rstat != HttpReadStatus::Ok) {
        if (rstat == HttpReadStatus::PayloadTooLarge) {
            send_json_response(fd, 413, "Payload Too Large",
                               "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"payload_too_large\",\"message\":\"Request body exceeds server limit\"}}",
                               cfg.ca_statutory_headers);
        } else if (rstat == HttpReadStatus::BadRequest) {
            send_json_response(fd, 400, "Bad Request",
                               "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"bad_request\",\"message\":\"Malformed HTTP framing or Content-Length\"}}",
                               cfg.ca_statutory_headers);
        }
        ::close(fd);
        return;
    }

    if (req.method == "OPTIONS") {
        send_json_response(fd, 200, "OK", "{}", cfg.ca_statutory_headers);
        ::close(fd);
        return;
    }

    if (req.path == "/health" || req.path == "/v1/health") {
        dsv41::JsonValue obj = dsv41::JsonValue::make_object();
        obj.set_key("status", rt->ready() ? "ok" : "loading");
        obj.set_key("ready", rt->ready());
        obj.set_key("vision", rt->vision_ready());
        obj.set_key("model", default_model_id);
        obj.set_key("model_id", default_model_id);
        const bool e8r4_active = rt->e8_rans4_active();
        const bool e8r4_all = rt->e8_rans4_moe_layers_all();
        obj.set_key("active_quant_tier", std::string(e8r4_all ? "E8-RANS4_native_all_layers" : (e8r4_active ? "E8-RANS4_overlay+Xet_base" : "WHT128-HLUT4_legacy")));
        obj.set_key("e8_rans4_moe_layers_all", e8r4_all);
        obj.set_key("hlut4_tensors_loaded", dsv41::JsonValue::make_int(int64_t(rt->hlut4_tensors_loaded())));
        obj.set_key("wht128_tensors_loaded", dsv41::JsonValue::make_int(int64_t(rt->wht128_tensors_loaded())));
        obj.set_key("e8_rans4_tensors_active", dsv41::JsonValue::make_int(int64_t(rt->e8_rans4_tensors_active())));
        obj.set_key("xet_base_moe_shards", dsv41::JsonValue::make_int(15744));
        obj.set_key("bf16_spine_tensors", dsv41::JsonValue::make_int(int64_t(rt->bf16_spine_tensors())));
        obj.set_key("e8_rans4_live_calls", dsv41::JsonValue::make_int(int64_t(rt->e8_rans4_live_calls())));
        obj.set_key("engram_mode", rt->engram_mode());
        obj.set_key("engram_resident_gib", dsv41::JsonValue::make_double(rt->engram_resident_gib()));
        obj.set_key("engram_freed_gib", dsv41::JsonValue::make_double(rt->engram_freed_gib()));
        const dsv41::Dsv41BatchTelemetry batch_tel = rt->batch_telemetry();
        obj.set_key("batch_active_slots", dsv41::JsonValue::make_int(int64_t(std::max(0, batch_tel.active_slots))));
        obj.set_key("batch_coalesced_steps", dsv41::JsonValue::make_int(int64_t(batch_tel.coalesced_steps)));
        obj.set_key("batch_mean_width", dsv41::JsonValue::make_double(batch_tel.mean_width));
        obj.set_key("batch_arena_cap_tok", dsv41::JsonValue::make_int(int64_t(std::max(0, batch_tel.arena_cap_tok))));
        obj.set_key("b_max_slots", dsv41::JsonValue::make_int(int64_t(batch_tel.b_max_slots > 0 ? batch_tel.b_max_slots : 1)));
        obj.set_key("applied_ontology_mode", cfg.applied_ontology_mode);
        if (cfg.applied_ontology_mode && !cfg.op_manifest_sha512.empty()) {
            obj.set_key("op_manifest_sha512", cfg.op_manifest_sha512);
        }
        send_json_response(fd, rt->ready() ? 200 : 503, rt->ready() ? "OK" : "Service Unavailable",
                           obj.dumps_compact(), cfg.ca_statutory_headers);
        ::close(fd);
        return;
    }

    if (req.path == "/v1/models" || req.path == "/models") {
        const int64_t now_ts = static_cast<int64_t>(std::time(nullptr));
        dsv41::JsonValue data = dsv41::JsonValue::make_array();
        const bool e8r4_active = rt->e8_rans4_active();
        std::vector<const char*> model_ids;
        model_ids.push_back(default_model_id.c_str());
        if (!e8r4_active) {
            model_ids.push_back("dsv41-1214-hlut4");
            model_ids.push_back("DeepSeek-V4.1-Flash-1214-WHT128-HLUT4");
        }
        for (const char* mid : model_ids) {
            bool dup = false;
            for (const auto& existing : data.arr_val) {
                if (existing.at("id").as_str() == mid) dup = true;
            }
            if (dup) continue;
            dsv41::JsonValue m = dsv41::JsonValue::make_object();
            m.set_key("id", std::string(mid));
            m.set_key("object", "model");
            m.set_key("created", now_ts);
            m.set_key("owned_by", std::string(e8r4_active ? "bespoke-ontology-e8-rans4" : "bespoke-ontology-wht128-hlut4"));
            data.push_back(std::move(m));
        }
        dsv41::JsonValue root = dsv41::JsonValue::make_object();
        root.set_key("object", "list");
        root.set_key("data", std::move(data));
        send_json_response(fd, 200, "OK", root.dumps_compact(), cfg.ca_statutory_headers);
        ::close(fd);
        return;
    }

    if (req.path == "/v1/shutdown" && req.method == "POST") {
        send_json_response(fd, 200, "OK", "{\"status\":\"shutting_down\"}", cfg.ca_statutory_headers);
        ::close(fd);
        on_sig(SIGTERM);
        return;
    }

    if (req.path == "/v1/admin/dump_router_stats" && req.method == "POST") {
        const bool flushed = rt->flush_router_stats();
        send_json_response(fd, 200, "OK", flushed ? "{\"status\":\"flushed\"}" : "{\"status\":\"not_configured\"}",
                           cfg.ca_statutory_headers);
        ::close(fd);
        return;
    }

    if (req.path == "/v1/reset_cache" && req.method == "POST") {
        rt->reset_session_cache();
        send_json_response(fd, 200, "OK", "{\"status\":\"gpu_and_rewind_cleared_radix_preserved\"}",
                           cfg.ca_statutory_headers);
        ::close(fd);
        return;
    }

    if (req.path == "/v1/clear_all_caches" && req.method == "POST") {
        rt->clear_all_caches();
        send_json_response(fd, 200, "OK", "{\"status\":\"all_ram_and_gpu_caches_cleared\"}",
                           cfg.ca_statutory_headers);
        ::close(fd);
        return;
    }

    if (req.path == "/v1/profile_sync" && req.method == "POST") {
        const bool en = (req.body.find("true") != std::string::npos || req.body.find("1") != std::string::npos);
        rt->set_sync_timers(en);
        send_json_response(fd, 200, "OK", en ? "{\"sync_timers\":true}" : "{\"sync_timers\":false}",
                           cfg.ca_statutory_headers);
        ::close(fd);
        return;
    }

    if (req.path == "/v1/ingest/status" && req.method == "GET") {
        const auto tel = dsv41::kd_ingest::instance().last();
        send_json_response(fd, 200, "OK", dsv41::kd_ingest::telemetry_to_json(tel).dumps_compact(),
                           cfg.ca_statutory_headers);
        ::close(fd);
        return;
    }

    if (req.path == "/v1/ingest/mmap" && req.method == "POST") {
        try {
            dsv41::JsonValue j = dsv41::parse_json(req.body);
            const double eps_mirsky = j.contains("eps_mirsky") ? j.at("eps_mirsky").as_double(dsv41::kd_ingest::kDefaultEpsMirsky)
                                                               : dsv41::kd_ingest::kDefaultEpsMirsky;
            const double max_env = j.contains("maximal_envelope") ? j.at("maximal_envelope").as_double(dsv41::kd_ingest::kDefaultMaximalEnv)
                                                                  : dsv41::kd_ingest::kDefaultMaximalEnv;
            const bool reset_subspace = j.contains("reset_subspace") ? j.at("reset_subspace").as_bool(true) : true;
            const bool return_text = j.contains("return_text") ? j.at("return_text").as_bool(false) : false;
            const bool tokenize_out = j.contains("tokenize") ? j.at("tokenize").as_bool(true) : true;

            std::string compacted;
            dsv41::kd_ingest::KdIngestTelemetry tel{};
            std::string err_msg;
            bool ok = false;
            std::string raw_for_bpe;

            if (j.contains("path") && j.at("path").is_string()) {
                const std::string path = j.at("path").as_str();
                ok = dsv41::kd_ingest::instance().process_file_mmap(
                    path, cfg.workspace_root, eps_mirsky, max_env, reset_subspace, compacted, tel, err_msg);
            } else if (j.contains("text") && j.at("text").is_string()) {
                raw_for_bpe = j.at("text").as_str();
                ok = dsv41::kd_ingest::instance().process_buffer(
                    raw_for_bpe.data(), raw_for_bpe.size(), eps_mirsky, max_env, reset_subspace, compacted, tel);
                if (!ok) err_msg = "kd_ingest_buffer_failed";
            } else {
                throw std::runtime_error("Missing 'path' or 'text' in /v1/ingest/mmap request");
            }
            if (!ok) {
                dsv41::JsonValue err = dsv41::JsonValue::make_object();
                err.set_key("error", err_msg.empty() ? std::string("ingest_failed") : err_msg);
                send_json_response(fd, 400, "Bad Request", err.dumps_compact(), cfg.ca_statutory_headers);
                ::close(fd);
                return;
            }

            dsv41::JsonValue resp = dsv41::kd_ingest::telemetry_to_json(tel);
            if (tokenize_out) {
                const auto tb0 = std::chrono::steady_clock::now();
                const std::vector<int32_t> comp_ids = rt->tokenizer().encode(compacted, /*parse_special=*/false);
                const double bpe_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tb0).count();
                const double est_raw_toks = (tel.output_bytes > 0u && tel.input_bytes > 0u)
                    ? (double(comp_ids.size()) * (double(tel.input_bytes) / double(tel.output_bytes)))
                    : double(comp_ids.size());
                const double total_s = std::max((tel.elapsed_ms + bpe_ms) * 1.0e-3, 1.0e-6);
                resp.set_key("compacted_tokens", int64_t(comp_ids.size()));
                resp.set_key("estimated_raw_tokens", int64_t(est_raw_toks));
                resp.set_key("bpe_ms", bpe_ms);
                resp.set_key("ingest_plus_bpe_tok_s", est_raw_toks / total_s);
            }
            if (return_text) {
                resp.set_key("compacted_text", std::move(compacted));
            }
            send_json_response(fd, 200, "OK", resp.dumps_compact(), cfg.ca_statutory_headers);
        } catch (const std::exception& e) {
            dsv41::JsonValue err = dsv41::JsonValue::make_object();
            err.set_key("error", std::string(e.what()));
            send_json_response(fd, 400, "Bad Request", err.dumps_compact(), cfg.ca_statutory_headers);
        }
        ::close(fd);
        return;
    }

    if (req.path == "/v1/tokenize" && req.method == "POST") {
        try {
            dsv41::JsonValue j = dsv41::parse_json(req.body);
            std::string text;
            std::vector<dsv41::Dsv41ImageSource> tok_images;
            std::vector<int32_t> ids;
            if (j.contains("messages") && j.at("messages").is_array()) {
                auto oreq = dsv41::translate_openai_to_dsv41(
                    j, default_model_id, cfg.default_reasoning_effort,
                    cfg.max_output_tokens, cfg.default_max_tokens, cfg.min_thinking_max_tokens);
                if (cfg.applied_ontology_mode) {
                    inject_applied_ontology_prefix(oreq.messages, dsv41::applied_ontology::conditioning_system_prefix());
                }
                std::string tmode;
                int budget = oreq.reasoning_effort;
                const std::vector<dsv41::PromptSegment> segs =
                    dsv41::build_dsv41_openai_prompt_segments(oreq, tmode, budget, &tok_images);
                ids = rt->tokenizer().encode_segments(segs);
            } else {
                if (j.contains("prompt") && j.at("prompt").is_string()) {
                    text = j.at("prompt").as_str();
                } else if (j.contains("text") && j.at("text").is_string()) {
                    text = j.at("text").as_str();
                }
                const bool parse_special = j.contains("parse_special") ? j.at("parse_special").as_bool(false) : false;
                ids = rt->tokenizer().encode(text, parse_special);
            }
            if (!tok_images.empty()) {
                std::vector<int32_t> exp_ids;
                std::vector<uint8_t> img_mask;
                std::vector<dsv41::Dsv41PreparedImage> prep;
                dsv41::expand_deepseek_vl_prompt(ids, tok_images, exp_ids, img_mask, prep);
                ids = std::move(exp_ids);
            }
            dsv41::JsonValue tok_arr = dsv41::JsonValue::make_array();
            for (int32_t id : ids) tok_arr.push_back(int64_t(id));
            dsv41::JsonValue resp = dsv41::JsonValue::make_object();
            resp.set_key("count", int64_t(ids.size()));
            resp.set_key("tokens", std::move(tok_arr));
            send_json_response(fd, 200, "OK", resp.dumps_compact(), cfg.ca_statutory_headers);
        } catch (const std::exception& e) {
            dsv41::JsonValue err = dsv41::JsonValue::make_object();
            err.set_key("error", std::string(e.what()));
            send_json_response(fd, 400, "Bad Request", err.dumps_compact(), cfg.ca_statutory_headers);
        }
        ::close(fd);
        return;
    }

    if ((req.path == "/v1/chat/completions" || req.path == "/chat/completions") && req.method == "POST") {
        bool sse_started = false;
        try {
            const uint64_t req_num = g_req_counter.fetch_add(1);
            const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
            const std::string cmpl_id = "chatcmpl-dsv41-" + boot_nonce_hex() + "-" +
                                        std::to_string(int(::getpid())) + "-" + std::to_string(req_num);
            const uint64_t call_seed = boot_call_seed() + req_num * 100ULL + 1ULL;

            const dsv41::JsonValue body = dsv41::parse_json(req.body);
            if (!body.contains("messages") || !body.at("messages").is_array()) {
                dsv41::JsonValue err_inner = dsv41::JsonValue::make_object();
                err_inner.set_key("message", "Missing 'messages' array in chat/completions request");
                err_inner.set_key("type", "invalid_request_error");
                dsv41::JsonValue err = dsv41::JsonValue::make_object();
                err.set_key("error", std::move(err_inner));
                send_json_response(fd, 400, "Bad Request", err.dumps_compact(), cfg.ca_statutory_headers);
                ::close(fd);
                return;
            }

            dsv41::OpenAiTranslatedRequest oreq = dsv41::translate_openai_to_dsv41(
                body, default_model_id,
                cfg.default_reasoning_effort,
                cfg.max_output_tokens,
                cfg.default_max_tokens,
                cfg.min_thinking_max_tokens);
            if (cfg.applied_ontology_mode) {
                inject_applied_ontology_prefix(oreq.messages, dsv41::applied_ontology::conditioning_system_prefix());
            }

            // Pre-SSE context-window guard (fail closed with HTTP 400 JSON before writing 200 OK SSE headers)
            {
                std::string pre_tmode = oreq.thinking_mode;
                int pre_budget = oreq.reasoning_effort;
                std::vector<dsv41::Dsv41ImageSource> pre_imgs;
                const auto pre_segs = dsv41::build_dsv41_openai_prompt_segments(oreq, pre_tmode, pre_budget, &pre_imgs);
                std::vector<int32_t> pre_ids = rt->tokenizer().encode_segments(pre_segs);
                if (!pre_imgs.empty()) {
                    std::vector<int32_t> exp_ids;
                    std::vector<uint8_t> img_mask;
                    std::vector<dsv41::Dsv41PreparedImage> prep;
                    dsv41::expand_deepseek_vl_prompt(pre_ids, pre_imgs, exp_ids, img_mask, prep);
                    pre_ids = std::move(exp_ids);
                }
                const int pre_allowed = dsv41::validate_context_max_new_tokens(
                    oreq.max_tokens, int(pre_ids.size()), cfg.max_seq_len, cfg.max_output_tokens);
                if (pre_allowed <= 0) {
                    dsv41::JsonValue err_inner = dsv41::JsonValue::make_object();
                    err_inner.set_key("type", "invalid_request_error");
                    err_inner.set_key("code", "context_length_exceeded");
                    err_inner.set_key("message",
                        "Prompt tokens (" + std::to_string(pre_ids.size()) +
                        ") exceed maximum context window (" + std::to_string(cfg.max_seq_len) + ").");
                    dsv41::JsonValue err = dsv41::JsonValue::make_object();
                    err.set_key("error", std::move(err_inner));
                    send_json_response(fd, 400, "Bad Request", err.dumps_compact(), cfg.ca_statutory_headers);
                    ::close(fd);
                    return;
                }
            }

            int effective_max_new = oreq.max_tokens;
            std::string sync_json;
            dsv41::Dsv41GenStats agg_stats{};
            int srv_search_reqs = 0;
            size_t total_tools = 0;

            if (oreq.stream) {
                const std::string sse_hdr = build_sse_headers(cfg.ca_statutory_headers);
                if (!send_str(fd, sse_hdr)) {
                    ::close(fd);
                    return;
                }
                sse_started = true;

                std::mutex sse_mtx;
                std::atomic<bool> turn_done{false};
                std::atomic<bool> aborted{false};

                auto sse_write = [&](const std::string& payload) -> bool {
                    std::lock_guard<std::mutex> lk(sse_mtx);
                    if (aborted.load(std::memory_order_relaxed)) return false;
                    if (!send_str(fd, payload)) {
                        aborted.store(true, std::memory_order_release);
                        return false;
                    }
                    return true;
                };

                auto make_chunk_envelope = [&](dsv41::JsonValue delta, const char* finish_reason) {
                    dsv41::JsonValue choice = dsv41::JsonValue::make_object();
                    choice.set_key("index", int64_t(0));
                    choice.set_key("delta", std::move(delta));
                    if (finish_reason) choice.set_key("finish_reason", std::string(finish_reason));
                    else choice.set_key("finish_reason", dsv41::JsonValue());

                    dsv41::JsonValue choices = dsv41::JsonValue::make_array();
                    choices.push_back(std::move(choice));

                    dsv41::JsonValue env = dsv41::JsonValue::make_object();
                    env.set_key("id", cmpl_id);
                    env.set_key("object", "chat.completion.chunk");
                    env.set_key("created", created_ts);
                    env.set_key("model", oreq.model);
                    env.set_key("choices", std::move(choices));
                    return "data: " + env.dumps_compact() + "\n\n";
                };

                // Initial empty role delta (preserves true client TTFT until first real token delta)
                dsv41::JsonValue role_delta = dsv41::JsonValue::make_object();
                role_delta.set_key("role", "assistant");
                role_delta.set_key("content", "");
                if (!sse_write(make_chunk_envelope(std::move(role_delta), nullptr))) {
                    ::close(fd);
                    return;
                }

                dsv41::Dsv41LiveProgress live_progress(true);
                std::mutex prog_emit_mtx;
                uint64_t last_emit_serviced = UINT64_MAX;
                uint64_t last_emit_cached   = UINT64_MAX;
                uint64_t last_emit_gen      = UINT64_MAX;
                uint64_t last_emit_work_seq = UINT64_MAX;
                auto emit_progress = [&](bool is_final) -> bool {
                    if (aborted.load(std::memory_order_acquire)) return false;
                    std::lock_guard<std::mutex> plk(prog_emit_mtx);
                    if (!is_final) {
                        uint64_t cur_serviced = 0, cur_cached = 0, cur_gen = 0, cur_wseq = 0;
                        if (!live_progress.snapshot_ready(cur_serviced, cur_cached, cur_gen, cur_wseq)) {
                            return true;
                        }
                        if (cur_serviced == last_emit_serviced &&
                            cur_cached   == last_emit_cached &&
                            cur_gen      == last_emit_gen &&
                            cur_wseq     == last_emit_work_seq) {
                            return true;
                        }
                        last_emit_serviced = cur_serviced;
                        last_emit_cached   = cur_cached;
                        last_emit_gen      = cur_gen;
                        last_emit_work_seq = cur_wseq;
                    }
                    uint64_t serviced = 0, total = 0, cached = 0, gen = 0;
                    dsv41::JsonValue prog = live_progress.sample(cmpl_id, is_final, &serviced, &total, &cached, &gen);
                    if (is_final) {
                        last_emit_serviced = serviced;
                        last_emit_cached   = cached;
                        last_emit_gen      = gen;
                    }

                    dsv41::JsonValue env = dsv41::JsonValue::make_object();
                    env.set_key("id", cmpl_id);
                    env.set_key("object", "chat.completion.chunk");
                    env.set_key("created", created_ts);
                    env.set_key("model", oreq.model);
                    env.set_key("choices", dsv41::JsonValue::make_array());
                    env.set_key("x_flash_progress", std::move(prog));
                    if (oreq.include_usage && total > 0 && (is_final || serviced >= total)) {
                        env.set_key("usage", make_usage_json(int64_t(total), int64_t(gen), int64_t(cached)));
                    }
                    return sse_write("data: " + env.dumps_compact() + "\n\n");
                };

                std::thread hb([&]() {
                    int ticks = 0;
                    while (!turn_done.load(std::memory_order_acquire) && !aborted.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(200));
                        if (turn_done.load(std::memory_order_acquire) || aborted.load(std::memory_order_acquire)) break;
                        if (!emit_progress(false)) break;
                        if (++ticks >= 75) {
                            ticks = 0;
                            if (!sse_write(": keepalive\n\n")) break;
                        }
                    }
                });
                struct HbJoinGuard {
                    std::atomic<bool>& done;
                    std::thread& th;
                    void stop_and_join() {
                        done.store(true, std::memory_order_release);
                        if (th.joinable()) th.join();
                    }
                    ~HbJoinGuard() { stop_and_join(); }
                } hb_guard{turn_done, hb};

                std::atomic<uint64_t> gen_tok_cnt{0};
                int sub_step_idx = 0;
                const bool ok = dsv41::run_openai_chat_completions_turn(
                    oreq,
                    rt->tokenizer(),
                    search_url,
                    cmpl_id,
                    created_ts,
                    call_seed,
                    [&](const std::vector<int32_t>& prompt_ids,
                        int max_new_tokens,
                        dsv41::TokenStreamCallback on_tok,
                        dsv41::Dsv41GenStats& out_stats,
                        const std::vector<dsv41::Dsv41ImageSource>* images) -> std::vector<int32_t> {
                        const int validated = dsv41::validate_context_max_new_tokens(
                            max_new_tokens, int(prompt_ids.size()), cfg.max_seq_len, cfg.max_output_tokens);
                        if (validated <= 0) {
                            throw std::runtime_error("context_length_exceeded: prompt tokens exceed max_seq_len");
                        }
                        const int clamped = std::min(
                            validated,
                            dsv41::clamp_max_new_tokens_to_context(
                                max_new_tokens, int(prompt_ids.size()), cfg.max_seq_len, cfg.max_output_tokens));
                        if (sub_step_idx == 0) effective_max_new = clamped;
                        ++sub_step_idx;

                        dsv41::Dsv41GenParams params;
                        params.max_new_tokens = clamped;
                        params.temperature = oreq.temperature;
                        params.top_p = oreq.top_p;
                        params.repetition_penalty = oreq.repetition_penalty;
                        params.seed = oreq.seed;
                        params.enable_dspark = oreq.enable_dspark;
                        params.enable_think_loop_guard = oreq.enable_think_loop_guard;

                        std::vector<int32_t> generated;
                        (void)run_batched_or_legacy_generate(
                            rt,
                            prompt_ids,
                            params,
                            [&](int32_t tok_id) -> bool {
                                const uint64_t tc = gen_tok_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                                live_progress.observe_token(tc);
                                return on_tok(tok_id);
                            },
                            out_stats,
                            images,
                            [&](const dsv41::Dsv41ProgressUpdate& upd) -> bool {
                                if (aborted.load(std::memory_order_relaxed) || client_disconnected(fd)) {
                                    aborted.store(true, std::memory_order_release);
                                    return false;
                                }
                                if (upd.phase == dsv41::Dsv41ProgressPhase::PrefixDone) {
                                    live_progress.on_prefix_done(
                                        uint64_t(std::max(0, upd.prompt_tokens)),
                                        uint64_t(std::max(0, upd.cached_tokens)),
                                        upd.begin_ns,
                                        upd.end_ns);
                                } else {
                                    live_progress.on_prefill_chunk(
                                        uint64_t(std::max(0, upd.chunk_tokens)),
                                        upd.chunk_ms,
                                        upd.begin_ns,
                                        upd.end_ns);
                                }
                                return emit_progress(false);
                            },
                            [&]() -> bool {
                                if (aborted.load(std::memory_order_relaxed) || client_disconnected(fd)) {
                                    aborted.store(true, std::memory_order_release);
                                    return true;
                                }
                                return false;
                            },
                            generated);
                        return generated;
                    },
                    [&]() -> bool {
                        if (aborted.load(std::memory_order_relaxed) || client_disconnected(fd)) {
                            aborted.store(true, std::memory_order_release);
                            return true;
                        }
                        return false;
                    },
                    sse_write,
                    sync_json,
                    agg_stats,
                    srv_search_reqs,
                    total_tools,
                    [&]() {
                        live_progress.finish();
                        hb_guard.stop_and_join();
                        if (!aborted.load(std::memory_order_acquire)) {
                            (void)emit_progress(true);
                        }
                    });

                live_progress.finish();
                hb_guard.stop_and_join();

                if (ok && !aborted.load(std::memory_order_acquire)) {
                    log_fe_turn_telemetry(
                        req_num, "stream", agg_stats, total_tools,
                        oreq.thinking_enabled, oreq.reasoning_effort, effective_max_new, srv_search_reqs,
                        rt->batch_telemetry());
                } else {
                    std::printf("[DSV41_FE] #%llu stream aborted by client disconnect after %d tokens\n",
                                static_cast<unsigned long long>(req_num), agg_stats.completion_tokens);
                    std::fflush(stdout);
                }
            } else {
                int sub_step_idx = 0;
                const bool ok = dsv41::run_openai_chat_completions_turn(
                    oreq,
                    rt->tokenizer(),
                    search_url,
                    cmpl_id,
                    created_ts,
                    call_seed,
                    [&](const std::vector<int32_t>& prompt_ids,
                        int max_new_tokens,
                        dsv41::TokenStreamCallback on_tok,
                        dsv41::Dsv41GenStats& out_stats,
                        const std::vector<dsv41::Dsv41ImageSource>* images) -> std::vector<int32_t> {
                        const int validated = dsv41::validate_context_max_new_tokens(
                            max_new_tokens, int(prompt_ids.size()), cfg.max_seq_len, cfg.max_output_tokens);
                        if (validated <= 0) {
                            throw std::runtime_error("context_length_exceeded: prompt tokens exceed max_seq_len");
                        }
                        const int clamped = std::min(
                            validated,
                            dsv41::clamp_max_new_tokens_to_context(
                                max_new_tokens, int(prompt_ids.size()), cfg.max_seq_len, cfg.max_output_tokens));
                        if (sub_step_idx == 0) effective_max_new = clamped;
                        ++sub_step_idx;

                        dsv41::Dsv41GenParams params;
                        params.max_new_tokens = clamped;
                        params.temperature = oreq.temperature;
                        params.top_p = oreq.top_p;
                        params.repetition_penalty = oreq.repetition_penalty;
                        params.seed = oreq.seed;
                        params.enable_dspark = oreq.enable_dspark;
                        params.enable_think_loop_guard = oreq.enable_think_loop_guard;
                        std::vector<int32_t> generated;
                        (void)run_batched_or_legacy_generate(
                            rt,
                            prompt_ids,
                            params,
                            std::move(on_tok),
                            out_stats,
                            images,
                            nullptr,
                            [&]() -> bool { return client_disconnected(fd); },
                            generated);
                        return generated;
                    },
                    [&]() -> bool { return client_disconnected(fd); },
                    [](const std::string&) -> bool { return true; },
                    sync_json,
                    agg_stats,
                    srv_search_reqs,
                    total_tools);

                if (ok) {
                    send_json_response(fd, 200, "OK", sync_json, cfg.ca_statutory_headers);
                    log_fe_turn_telemetry(
                        req_num, "sync", agg_stats, total_tools,
                        oreq.thinking_enabled, oreq.reasoning_effort, effective_max_new, srv_search_reqs,
                        rt->batch_telemetry());
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[DSV41_FE] Request error: %s\n", e.what());
            dsv41::JsonValue err_inner = dsv41::JsonValue::make_object();
            err_inner.set_key("message", std::string(e.what()));
            err_inner.set_key("type", "server_error");
            dsv41::JsonValue err = dsv41::JsonValue::make_object();
            err.set_key("error", std::move(err_inner));
            if (sse_started) {
                (void)send_str(fd, "event: error\ndata: " + err.dumps_compact() + "\n\ndata: [DONE]\n\n");
            } else {
                send_json_response(fd, 500, "Internal Server Error", err.dumps_compact(), cfg.ca_statutory_headers);
            }
        }
        ::close(fd);
        return;
    }

    if ((req.path == "/anthropic/v1/messages" || req.path == "/v1/messages" || req.path == "/messages") &&
        req.method == "POST")
    {
        bool sse_started = false;
        try {
            const uint64_t req_num = g_req_counter.fetch_add(1);
            const std::string msg_id = "msg_dsv41_" + boot_nonce_hex() + "_" + std::to_string(req_num);
            const uint64_t call_seed = boot_call_seed() + req_num * 100ULL + 1ULL;

            const dsv41::JsonValue body = dsv41::parse_json(req.body);
            if (!body.contains("messages") || !body.at("messages").is_array()) {
                throw std::runtime_error("Missing 'messages' array in Anthropic messages request");
            }
            dsv41::AnthropicTranslatedRequest treq = dsv41::translate_anthropic_to_dsv41(
                body, default_model_id,
                cfg.default_reasoning_effort,
                cfg.max_output_tokens,
                cfg.default_max_tokens,
                cfg.min_thinking_max_tokens);
            if (cfg.applied_ontology_mode) {
                inject_applied_ontology_prefix(treq.openai_messages, dsv41::applied_ontology::conditioning_system_prefix());
            }

            // Pre-SSE context-window guard on Anthropic messages endpoint
            {
                std::string pre_tmode = treq.thinking_mode;
                int pre_budget = treq.reasoning_effort;
                std::vector<dsv41::Dsv41ImageSource> pre_imgs;
                const auto pre_segs = dsv41::build_dsv41_prompt_segments(treq, pre_tmode, pre_budget, &pre_imgs);
                std::vector<int32_t> pre_ids = rt->tokenizer().encode_segments(pre_segs);
                if (!pre_imgs.empty()) {
                    std::vector<int32_t> exp_ids;
                    std::vector<uint8_t> img_mask;
                    std::vector<dsv41::Dsv41PreparedImage> prep;
                    dsv41::expand_deepseek_vl_prompt(pre_ids, pre_imgs, exp_ids, img_mask, prep);
                    pre_ids = std::move(exp_ids);
                }
                const int pre_allowed = dsv41::validate_context_max_new_tokens(
                    treq.max_tokens, int(pre_ids.size()), cfg.max_seq_len, cfg.max_output_tokens);
                if (pre_allowed <= 0) {
                    dsv41::JsonValue err_inner = dsv41::JsonValue::make_object();
                    err_inner.set_key("type", "invalid_request_error");
                    err_inner.set_key("message",
                        "Prompt tokens (" + std::to_string(pre_ids.size()) +
                        ") exceed maximum context window (" + std::to_string(cfg.max_seq_len) + ").");
                    dsv41::JsonValue err = dsv41::JsonValue::make_object();
                    err.set_key("type", "error");
                    err.set_key("error", std::move(err_inner));
                    send_json_response(fd, 400, "Bad Request", err.dumps_compact(), cfg.ca_statutory_headers);
                    ::close(fd);
                    return;
                }
            }

            if (treq.stream) {
                const std::string sse_hdr = build_sse_headers(cfg.ca_statutory_headers);
                if (!send_str(fd, sse_hdr)) {
                    ::close(fd);
                    return;
                }
                sse_started = true;
            }

            std::mutex sse_mtx;
            std::atomic<bool> aborted{false};
            auto sse_send = [&](const std::string& payload) -> bool {
                std::lock_guard<std::mutex> lk(sse_mtx);
                if (aborted.load(std::memory_order_relaxed)) return false;
                if (!send_str(fd, payload)) {
                    aborted.store(true, std::memory_order_release);
                    return false;
                }
                return true;
            };

            std::string sync_json;
            dsv41::Dsv41GenStats agg_stats{};
            int srv_search_reqs = 0;
            size_t total_tools = 0;
            int effective_max_new = treq.max_tokens;
            int sub_step_idx = 0;

            const bool ok = dsv41::run_anthropic_messages_turn(
                treq,
                rt->tokenizer(),
                search_url,
                msg_id,
                call_seed,
                [&](const std::vector<int32_t>& prompt_ids,
                    int max_new_tokens,
                    dsv41::TokenStreamCallback on_tok,
                    dsv41::Dsv41GenStats& out_stats,
                    const std::vector<dsv41::Dsv41ImageSource>* images) -> std::vector<int32_t> {
                    const int validated = dsv41::validate_context_max_new_tokens(
                        max_new_tokens, int(prompt_ids.size()), cfg.max_seq_len, cfg.max_output_tokens);
                    if (validated <= 0) {
                        throw std::runtime_error("context_length_exceeded: prompt tokens exceed max_seq_len");
                    }
                    const int clamped = std::min(
                        validated,
                        dsv41::clamp_max_new_tokens_to_context(
                            max_new_tokens, int(prompt_ids.size()), cfg.max_seq_len, cfg.max_output_tokens));
                    if (sub_step_idx == 0) effective_max_new = clamped;
                    ++sub_step_idx;

                    dsv41::Dsv41GenParams params;
                    params.max_new_tokens = clamped;
                    params.temperature = treq.has_explicit_temperature ? std::max(0.0f, treq.temperature) : 1.0f;
                    params.top_p = std::clamp(treq.top_p, 0.01f, 1.0f);
                    params.seed = treq.seed;
                    params.enable_dspark = true;
                    std::vector<int32_t> generated;
                    (void)run_batched_or_legacy_generate(
                        rt,
                        prompt_ids,
                        params,
                        std::move(on_tok),
                        out_stats,
                        images,
                        nullptr,
                        [&]() -> bool {
                            if (aborted.load(std::memory_order_relaxed) || client_disconnected(fd)) {
                                aborted.store(true, std::memory_order_release);
                                return true;
                            }
                            return false;
                        },
                        generated);
                    return generated;
                },
                [&]() -> bool {
                    if (aborted.load(std::memory_order_relaxed) || client_disconnected(fd)) {
                        aborted.store(true, std::memory_order_release);
                        return true;
                    }
                    return false;
                },
                sse_send,
                sync_json,
                agg_stats,
                srv_search_reqs,
                total_tools);

            if (ok && !aborted.load(std::memory_order_acquire)) {
                if (!treq.stream) {
                    send_json_response(fd, 200, "OK", sync_json, cfg.ca_statutory_headers);
                }
                log_fe_turn_telemetry(
                    req_num, treq.stream ? "anthropic-stream" : "anthropic-sync",
                    agg_stats, total_tools,
                    treq.thinking_enabled, treq.reasoning_effort, effective_max_new, srv_search_reqs,
                    rt->batch_telemetry());
            } else {
                std::printf("[DSV41_FE] #%llu anthropic turn aborted after %d tokens\n",
                            static_cast<unsigned long long>(req_num), agg_stats.completion_tokens);
                std::fflush(stdout);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[DSV41_FE] Anthropic request error: %s\n", e.what());
            dsv41::JsonValue err_inner = dsv41::JsonValue::make_object();
            err_inner.set_key("type", sse_started ? "api_error" : "invalid_request_error");
            err_inner.set_key("message", std::string(e.what()));
            dsv41::JsonValue err = dsv41::JsonValue::make_object();
            err.set_key("type", "error");
            err.set_key("error", std::move(err_inner));
            if (sse_started) {
                (void)send_str(fd, "event: error\ndata: " + err.dumps_compact() + "\n\n");
            } else {
                send_json_response(fd, 400, "Bad Request", err.dumps_compact(), cfg.ca_statutory_headers);
            }
        }
        ::close(fd);
        return;
    }

    send_json_response(fd, 404, "Not Found", "{\"error\":\"not found\"}", cfg.ca_statutory_headers);
    ::close(fd);
}

}  // namespace

int main(int argc, char** argv) {
    ::setenv("OMP_WAIT_POLICY", "PASSIVE", 1);
    ::setenv("GPU_MAX_HW_QUEUES", "8", 0);
    try {
        const std::string root_env = (std::getenv("DSV41_ROOT") != nullptr)
                                         ? std::string(std::getenv("DSV41_ROOT"))
                                         : std::string(".");
        std::string host = "127.0.0.1";
        int port = (std::getenv("DSV41_PORT") != nullptr) ? std::stoi(std::getenv("DSV41_PORT")) : 8042;
        std::string mi50_root         = root_env + "/spine";
        std::string experts_hlut4_dir = root_env + "/experts_hlut4";
        std::string experts_e8_rans4_dir;
        std::string engram_mode = (std::getenv("DSV41_ENGRAM_MODE") != nullptr)
                                      ? std::string(std::getenv("DSV41_ENGRAM_MODE"))
                                      : std::string("raw_bf16");
        std::string tok_path          = root_env + "/hf_meta/tokenizer.json";
        std::string p150_shm          = "/dsv41_p150_ipc";
        std::string router_perm_path;
        std::string dump_router_stats_json;
        std::string dump_router_perm_bin;
        std::string rarebal_overlay;
        std::string expert_perm_overlay;
        std::string e8_rans4_overlay;
        std::string e8_rans4_selftest;
        int w11_tp3_experts  = 105;
        int w11_dev3_experts = 21;
        int w11_dev4_experts = 10;
        int w11_p150_experts = 130;
        int w11_p150_decode_experts = 0;
        int w11_ddr4_experts = 118;
        int w11_ddr4_threads = 26;
        int hlut3_dev3_id = 3;
        int hlut3_dev4_id = 4;
        bool disable_expert_perm = false;
        std::string capture_rarebal_dir;
        std::string vit_weights;
        bool vit_explicit = false;
        {
            const std::string def_vit = root_env + "/packed_vit/dsv41_vit_bf16.safetensors";
            std::ifstream vf(def_vit, std::ios::binary);
            if (vf.good()) vit_weights = def_vit;
        }
        std::string nvme_kv_cache_dir = root_env + "/nvme_kv_cache";
        double nvme_kv_cache_gb = 32.0;
        bool dual_overlap        = true;
        int dspark_tree_width    = 0;  // 0 = auto, 8 = fixed M=8, 16 = fixed M=16
        int dspark_tree16_max_ctx = 0; // Wave 8.3A: default 0 (disables under-48K 4-batch M=16 drag)
        bool dspark_static_m8    = false;
        int dspark_dyn8_max_depth = 5;
        bool csa2_shared_tree8   = true;
        bool fused_mhc_norm      = true;
        bool fused_dspark_epilogue = true;
        bool rocblas_prefill     = true;
        int rocblas_expert_thresh = 8;
        int rocblas_hlut2_thresh  = 24;
        int prefill_superchunk_m  = 2048;
        float tree8_conf_thresh   = 0.72f;
        int chain_max_b           = 5;
        float draft_cold_coalesce_thresh = 0.0f;
        bool ced_prefill_exact    = false;
        bool run_sub_isa_selftest = true;
        bool sub_isa_only         = false;

        FeServerConfig srv_cfg;
        for (const char* env_k : {"SEARCH_URL", "DSV41_SEARCH_URL", "DSV41_SEARXNG_URL"}) {
            if (const char* env_s = std::getenv(env_k)) {
                if (*env_s != '\0') {
                    srv_cfg.search_url = env_s;
                    break;
                }
            }
        }

        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--link-check") {
                std::cout << "[DSV41_FE] Link check OK\n";
                return 0;
            } else if (arg == "--model-dir" && i + 1 < argc) {
                const std::string md = argv[++i];
                mi50_root         = md + "/spine";
                experts_hlut4_dir = md + "/experts_hlut4";
                tok_path          = md + "/hf_meta/tokenizer.json";
                nvme_kv_cache_dir = md + "/nvme_kv_cache";
                if (!vit_explicit) {
                    const std::string cand_vit = md + "/packed_vit/dsv41_vit_bf16.safetensors";
                    std::ifstream vf(cand_vit, std::ios::binary);
                    vit_weights = vf.good() ? cand_vit : std::string();
                }
            } else if (arg == "--experts-hlut4-dir" && i + 1 < argc) {
                experts_hlut4_dir = argv[++i];
            } else if (arg == "--experts-e8-rans4-dir" && i + 1 < argc) {
                experts_e8_rans4_dir = argv[++i];
            } else if (arg == "--engram-mode" && i + 1 < argc) {
                engram_mode = argv[++i];
            } else if (arg == "--router-perm" && i + 1 < argc) {
                router_perm_path = argv[++i];
            } else if (arg == "--dump-router-stats" && i + 1 < argc) {
                dump_router_stats_json = argv[++i];
            } else if (arg == "--dump-router-perm" && i + 1 < argc) {
                dump_router_perm_bin = argv[++i];
            } else if (arg == "--tp3-experts" && i + 1 < argc) {
                w11_tp3_experts = std::stoi(argv[++i]);
            } else if (arg == "--dev3-experts" && i + 1 < argc) {
                w11_dev3_experts = std::stoi(argv[++i]);
            } else if (arg == "--dev4-experts" && i + 1 < argc) {
                w11_dev4_experts = std::stoi(argv[++i]);
            } else if (arg == "--p150-experts" && i + 1 < argc) {
                w11_p150_experts = std::stoi(argv[++i]);
            } else if (arg == "--p150-decode-experts" && i + 1 < argc) {
                w11_p150_decode_experts = std::stoi(argv[++i]);
            } else if (arg == "--ddr4-experts" && i + 1 < argc) {
                w11_ddr4_experts = std::stoi(argv[++i]);
            } else if (arg == "--ddr4-threads" && i + 1 < argc) {
                w11_ddr4_threads = std::stoi(argv[++i]);
            } else if (arg == "--allow-non-loopback") {
                setenv("DSV41_ALLOW_NON_LOOPBACK", "1", 1);
            } else if (arg == "--host" && i + 1 < argc) {
                host = argv[++i];
            } else if (arg == "--port" && i + 1 < argc) {
                port = std::stoi(argv[++i]);
            } else if (arg == "--mi50-root" && i + 1 < argc) {
                mi50_root = argv[++i];
            } else if (arg == "--tokenizer" && i + 1 < argc) {
                tok_path = argv[++i];
            } else if (arg == "--p150-shm" && i + 1 < argc) {
                p150_shm = argv[++i];
            } else if (arg == "--model-id" && i + 1 < argc) {
                srv_cfg.default_model_id = argv[++i];
            } else if ((arg == "--max-seq-len" || arg == "--max-kv") && i + 1 < argc) {
                srv_cfg.max_seq_len = std::stoi(argv[++i]);
            } else if (arg == "--lossless-bf16-kv") {
                srv_cfg.lossless_bf16_kv = true;
            } else if (arg == "--ca-statutory-headers") {
                srv_cfg.ca_statutory_headers = true;
            } else if (arg == "--applied-ontology-mode") {
                srv_cfg.applied_ontology_mode = true;
            } else if (arg == "--self-test-sub-isa") {
                run_sub_isa_selftest = true;
            } else if (arg == "--self-test-sub-isa-only") {
                run_sub_isa_selftest = true;
                sub_isa_only = true;
            } else if (arg == "--max-chat-body-mb" && i + 1 < argc) {
                const int mb = std::clamp(std::stoi(argv[++i]), 1, 512);
                srv_cfg.max_chat_body_bytes = size_t(mb) * 1024ULL * 1024ULL;
            } else if (arg == "--default-reasoning-effort" && i + 1 < argc) {
                srv_cfg.default_reasoning_effort = dsv41::parse_reasoning_effort_cli(argv[++i]);
            } else if (arg == "--default-max-tokens" && i + 1 < argc) {
                srv_cfg.default_max_tokens = std::clamp(std::stoi(argv[++i]), 1, dsv41::kDsv41ArchMaxOutputTokens);
            } else if (arg == "--max-output-tokens" && i + 1 < argc) {
                srv_cfg.max_output_tokens = std::clamp(std::stoi(argv[++i]), 1, dsv41::kDsv41ArchMaxOutputTokens);
            } else if (arg == "--min-thinking-max-tokens" && i + 1 < argc) {
                srv_cfg.min_thinking_max_tokens = std::max(0, std::stoi(argv[++i]));
            } else if (arg == "--rarebal-overlay" && i + 1 < argc) {
                rarebal_overlay = argv[++i];
            } else if (arg == "--no-rarebal-overlay") {
                rarebal_overlay.clear();
            } else if (arg == "--expert-perm-overlay" && i + 1 < argc) {
                expert_perm_overlay = argv[++i];
                disable_expert_perm = false;
            } else if (arg == "--no-expert-perm-overlay") {
                expert_perm_overlay.clear();
                disable_expert_perm = true;
            } else if (arg == "--e8-rans4-overlay" && i + 1 < argc) {
                e8_rans4_overlay = argv[++i];
            } else if (arg == "--e8-rans4-selftest" && i + 1 < argc) {
                e8_rans4_selftest = argv[++i];
            } else if (arg == "--dev3-id" && i + 1 < argc) {
                hlut3_dev3_id = std::stoi(argv[++i]);
            } else if (arg == "--dev4-id" && i + 1 < argc) {
                hlut3_dev4_id = std::stoi(argv[++i]);
            } else if (arg == "--rocblas-prefill") {
                rocblas_prefill = true;
            } else if (arg == "--no-rocblas-prefill") {
                rocblas_prefill = false;
            } else if (arg == "--rocblas-expert-thresh" && i + 1 < argc) {
                rocblas_expert_thresh = std::stoi(argv[++i]);
            } else if (arg == "--rocblas-hlut2-thresh" && i + 1 < argc) {
                rocblas_hlut2_thresh = std::stoi(argv[++i]);
            } else if ((arg == "--prefill-superchunk-m" || arg == "--prefill-chunk") && i + 1 < argc) {
                prefill_superchunk_m = std::stoi(argv[++i]);
            } else if (arg == "--draft-cold-coalesce-thresh" && i + 1 < argc) {
                draft_cold_coalesce_thresh = std::stof(argv[++i]);
            } else if (arg == "--ced-prefill-mode" && i + 1 < argc) {
                const std::string cm(argv[++i]);
                ced_prefill_exact = (cm == "exact");
            } else if (arg.rfind("--ced-prefill-mode=", 0) == 0) {
                ced_prefill_exact = (arg.substr(19) == "exact");
            } else if (arg == "--tree8-conf-thresh" && i + 1 < argc) {
                tree8_conf_thresh = std::stof(argv[++i]);
            } else if (arg == "--chain-max-b" && i + 1 < argc) {
                chain_max_b = std::stoi(argv[++i]);
            } else if (arg == "--csa2-shared-tree8") {
                csa2_shared_tree8 = true;
            } else if (arg == "--no-csa2-shared-tree8") {
                csa2_shared_tree8 = false;
            } else if (arg == "--fused-mhc-norm") {
                fused_mhc_norm = true;
            } else if (arg == "--no-fused-mhc-norm") {
                fused_mhc_norm = false;
            } else if (arg == "--fused-dspark-epilogue") {
                fused_dspark_epilogue = true;
            } else if (arg == "--no-fused-dspark-epilogue") {
                fused_dspark_epilogue = false;
            } else if (arg == "--capture-rarebal" && i + 1 < argc) {
                capture_rarebal_dir = argv[++i];
            } else if (arg == "--vit-weights" && i + 1 < argc) {
                vit_weights = argv[++i];
                vit_explicit = true;
            } else if (arg == "--no-vit") {
                vit_weights.clear();
                vit_explicit = true;
            } else if (arg == "--nvme-kv-cache-dir" && i + 1 < argc) {
                nvme_kv_cache_dir = argv[++i];
            } else if (arg == "--nvme-kv-cache-gb" && i + 1 < argc) {
                nvme_kv_cache_gb = std::stod(argv[++i]);
            } else if (arg == "--no-nvme-kv-cache") {
                nvme_kv_cache_dir.clear();
                nvme_kv_cache_gb = 0.0;
            } else if (arg == "--dual-stream-overlap") {
                dual_overlap = true;
            } else if (arg == "--no-dual-stream-overlap") {
                dual_overlap = false;
            } else if (arg == "--dspark-tree-width" && i + 1 < argc) {
                const std::string w(argv[++i]);
                if (w == "8") dspark_tree_width = 8;
                else if (w == "16") dspark_tree_width = 16;
                else dspark_tree_width = 0;
            } else if (arg == "--dspark-tree16-max-ctx" && i + 1 < argc) {
                dspark_tree16_max_ctx = std::max(0, std::stoi(argv[++i]));
            } else if (arg == "--dspark-static-m8") {
                dspark_static_m8 = true;
            } else if (arg == "--dspark-dynamic-m8") {
                dspark_static_m8 = false;
            } else if (arg == "--dspark-dyn8-max-depth" && i + 1 < argc) {
                dspark_dyn8_max_depth = std::clamp(std::stoi(argv[++i]), 2, 5);
            } else if (arg == "--max-batch-size") {
                if (i + 1 >= argc) {
                    throw std::runtime_error("--max-batch-size requires an integer in [1..8]");
                }
                const std::string v(argv[++i]);
                bool digits_ok = !v.empty();
                for (char ch : v) {
                    if (ch < '0' || ch > '9') {
                        digits_ok = false;
                        break;
                    }
                }
                int parsed = 0;
                if (digits_ok) {
                    try {
                        parsed = std::stoi(v);
                    } catch (const std::exception&) {
                        digits_ok = false;
                    }
                }
                if (!digits_ok || parsed < 1 || parsed > 8) {
                    throw std::runtime_error("--max-batch-size must be an integer in [1..8] (got '" + v + "')");
                }
                srv_cfg.max_batch_size = parsed;
            } else if (arg == "--batch-microspec2") {
                if (i + 1 >= argc) {
                    throw std::runtime_error("--batch-microspec2 requires 0 or 1");
                }
                const std::string v(argv[++i]);
                if (v == "0") {
                    srv_cfg.batch_microspec2 = 0;
                } else if (v == "1") {
                    srv_cfg.batch_microspec2 = 1;
                } else {
                    throw std::runtime_error("--batch-microspec2 must be 0 or 1 (got '" + v + "')");
                }
            } else if (arg == "--search-url" && i + 1 < argc) {
                srv_cfg.search_url = argv[++i];
            }
        }
        srv_cfg.default_max_tokens = std::min(srv_cfg.default_max_tokens, srv_cfg.max_output_tokens);

        if (!e8_rans4_selftest.empty()) {
            std::string msg;
            const bool ok = dsv41::run_e8_rans4_selftest(e8_rans4_selftest, msg);
            std::cout << msg << "\n";
            std::fflush(stdout);
            return ok ? 0 : 1;
        }

        if (run_sub_isa_selftest) {
            const auto sub_rep = dsv41::sub_isa::run_startup_self_test();
            if (!sub_rep.pass || sub_rep.canaries_caught != 9) {
                throw std::runtime_error(
                    "SUB_ISA_INVARIANT_TRAP: startup 9/9 fault-injection canary failed (caught=" +
                    std::to_string(sub_rep.canaries_caught) + "/9 trap=" +
                    std::to_string(static_cast<int>(sub_rep.trap)) + ")");
            }
            std::printf("[DSV41_FE] Sub-ISA Algebraic Invariant Gate PASS (S1_range=%s S2_int=%lld parseval=%.2e S3_idem=%.2e S4_circle=%.2e S5_dmin=%.2e S6_eta=%.2e S7_rank=%d/%d S8_prefix=%zuB S9_nan=%zu fault_injection=%d/9)\n",
                        sub_rep.s1.range_ok ? "ok" : "bad",
                        static_cast<long long>(sub_rep.s2.int_involution_max_err),
                        sub_rep.s2.fp64_parseval_rel_err,
                        sub_rep.s3.max_idempotence_rel_err,
                        sub_rep.s4.max_circle_err,
                        sub_rep.s5.min_diag_d,
                        sub_rep.s6.backward_eta,
                        sub_rep.s7.rank_a,
                        sub_rep.s7.rank_ae,
                        sub_rep.s8.prefix_memcmp_bytes,
                        sub_rep.s9.nan_count,
                        sub_rep.canaries_caught);
            std::fflush(stdout);
            if (sub_isa_only) return 0;
        }

        if (::pipe2(g_wake_pipe, O_NONBLOCK | O_CLOEXEC) != 0) {
            throw std::runtime_error("pipe2(g_wake_pipe) failed");
        }
        std::signal(SIGINT, on_sig);
        std::signal(SIGTERM, on_sig);
        std::signal(SIGPIPE, SIG_IGN);

        dsv41::Dsv41Runtime runtime;
        runtime.set_nvme_kv_cache(nvme_kv_cache_dir, nvme_kv_cache_gb);
        if (disable_expert_perm) {
            runtime.set_expert_perm_overlay("");
        } else if (!expert_perm_overlay.empty()) {
            runtime.set_expert_perm_overlay(expert_perm_overlay);
        }
        runtime.set_csa2_shared_tree8(csa2_shared_tree8);
        runtime.set_fused_mhc_norm(fused_mhc_norm);
        runtime.set_fused_dspark_epilogue(fused_dspark_epilogue);
        runtime.set_experts_hlut4_dir(experts_hlut4_dir);
        if (!experts_e8_rans4_dir.empty()) {
            runtime.set_experts_e8_rans4_dir(experts_e8_rans4_dir);
        }
        runtime.set_engram_mode(engram_mode);
        if (!e8_rans4_overlay.empty()) {
            runtime.set_e8_rans4_overlay(e8_rans4_overlay);
        }
        if (!router_perm_path.empty()) {
            runtime.set_router_perm_path(router_perm_path);
        }
        runtime.set_wave11_tiers(w11_tp3_experts, w11_dev3_experts, w11_dev4_experts,
                                 w11_p150_experts, w11_ddr4_experts, w11_ddr4_threads);
        if (w11_p150_decode_experts > 0) {
            runtime.set_p150_decode_experts(w11_p150_decode_experts);
        }
        if (!dump_router_stats_json.empty() || !dump_router_perm_bin.empty()) {
            runtime.set_dump_router_stats(dump_router_stats_json, dump_router_perm_bin);
        }
        runtime.set_hlut3_dev3_overlay("", hlut3_dev3_id);
        srv_cfg.workspace_root = root_env;
        runtime.set_hlut3_dev4_overlay("", hlut3_dev4_id);
        runtime.set_rocblas_prefill(rocblas_prefill);
        runtime.set_rocblas_expert_thresh(rocblas_expert_thresh);
        runtime.set_rocblas_hlut2_thresh(rocblas_hlut2_thresh);
        runtime.set_dspark_tree8_conf_thresh(tree8_conf_thresh);
        runtime.set_dspark_chain_max_b(chain_max_b);
        runtime.init(mi50_root, tok_path, p150_shm, srv_cfg.max_seq_len, rarebal_overlay, capture_rarebal_dir, vit_weights);
        if (runtime.ready() && srv_cfg.max_batch_size > 1) {
            runtime.configure_continuous_batch(srv_cfg.max_batch_size, srv_cfg.batch_microspec2 != 0);
            std::printf("[DSV41_FE] Continuous batch scheduler configured: b_max_slots=%d microspec2=%d\n",
                        srv_cfg.max_batch_size, srv_cfg.batch_microspec2);
            std::fflush(stdout);
        }
        std::printf("[DSV41_FE] Active quant tier: %s | e8_rans4_moe_layers_all=%d | hlut4_tensors_loaded=%u | wht128_tensors_loaded=%u | e8_rans4_tensors_active=%u | bf16_spine_tensors=%u | e8_rans4_live_calls=%llu\n",
                    runtime.e8_rans4_moe_layers_all() ? "E8-RANS4_native_all_layers" : (runtime.e8_rans4_active() ? "E8-RANS4_overlay+Xet_base" : "WHT128-HLUT4_legacy"),
                    runtime.e8_rans4_moe_layers_all() ? 1 : 0,
                    runtime.hlut4_tensors_loaded(), runtime.wht128_tensors_loaded(),
                    runtime.e8_rans4_tensors_active(), runtime.bf16_spine_tensors(),
                    static_cast<unsigned long long>(runtime.e8_rans4_live_calls()));
        std::fflush(stdout);
        const bool allow_non_lb = (std::getenv("DSV41_ALLOW_NON_LOOPBACK") not_eq nullptr &&
                                   std::string(std::getenv("DSV41_ALLOW_NON_LOOPBACK")) == "1");
        if (not allow_non_lb && host not_eq "127.0.0.1" && host not_eq "localhost") {
            throw std::runtime_error("Refusing non-loopback --host " + host + " without --allow-non-loopback");
        }
        if (srv_cfg.applied_ontology_mode) {
            const auto& op_dig = dsv41::applied_ontology::canonical_op_digest();
            srv_cfg.op_manifest_sha512 = op_dig.hex;
            runtime.set_applied_ontology_digest(op_dig.lo64, op_dig.hi64);
            const std::string ao_ov_path = root_env + "/applied_ontology_overlay.safetensors";
            std::ifstream ao_in(ao_ov_path, std::ios::binary);
            if (ao_in.good()) {
                uint64_t ao_hlen = 0ULL;
                ao_in.read(reinterpret_cast<char*>(&ao_hlen), sizeof(ao_hlen));
                if (not ao_in.good() || ((8ULL + ao_hlen) % 8192ULL) not_eq 0ULL) {
                    throw std::runtime_error("applied_ontology_overlay.safetensors failed 8,192 B DMA header check");
                }
                std::printf("[DSV41_FE] Verified 8,192 B DMA-aligned %s (data_start=%llu)\n",
                            ao_ov_path.c_str(), static_cast<unsigned long long>(8ULL + ao_hlen));
            }
        }
        runtime.set_prefill_superchunk_m(prefill_superchunk_m);
        runtime.set_draft_cold_coalesce_thresh(draft_cold_coalesce_thresh);
        runtime.set_ced_prefill_exact(ced_prefill_exact);
        runtime.set_dual_stream_overlap(dual_overlap);
        runtime.set_dspark_tree_width(dspark_tree_width);
        runtime.set_dspark_tree16_max_context(dspark_tree16_max_ctx);
        runtime.set_dspark_static_m8(dspark_static_m8);
        runtime.set_dspark_dyn8_max_depth(dspark_dyn8_max_depth);
        runtime.set_fused_mhc_norm(fused_mhc_norm);
        runtime.set_fused_dspark_epilogue(fused_dspark_epilogue);

        const int srv_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (srv_fd < 0) throw std::runtime_error("socket() failed");

        int reuse = 1;
        (void)::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            ::close(srv_fd);
            throw std::runtime_error("Invalid bind address: " + host);
        }
        if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(srv_fd);
            throw std::runtime_error("bind() failed on " + host + ":" + std::to_string(port));
        }
        if (::listen(srv_fd, 64) != 0) {
            ::close(srv_fd);
            throw std::runtime_error("listen() failed");
        }

        std::printf("[DSV41_FE] OpenAI + Anthropic HTTP/SSE server listening on http://%s:%d (/v1 + /anthropic/v1/messages, model=%s, max_seq_len=%d, effort=%d, max_out=%d/%d, dual_ovlp=%d, tree_w=%s, dyn_m8=%d[d<=%d,t16_ctx=%d], csa2_sh8=%d, mhc_fuse=%d, dsp_ep=%d, vit=%s, nvme_kv=%s(%.1fG), search=%s, applied_ontology=%d, chat_cap_mib=%zu, batch_b_max=%d, batch_microspec2=%d, batch_enabled=%d)\n",
                    host.c_str(), port, srv_cfg.default_model_id.c_str(), srv_cfg.max_seq_len,
                    srv_cfg.default_reasoning_effort, srv_cfg.default_max_tokens, srv_cfg.max_output_tokens,
                    int(dual_overlap),
                    (dspark_tree_width == 8 ? "8" : (dspark_tree_width == 16 ? "16" : "auto")),
                    dspark_static_m8 ? 0 : 1, dspark_dyn8_max_depth, dspark_tree16_max_ctx,
                    int(csa2_shared_tree8),
                    int(fused_mhc_norm),
                    int(fused_dspark_epilogue),
                    runtime.vision_ready() ? "ready" : "off",
                    nvme_kv_cache_dir.empty() ? "off" : nvme_kv_cache_dir.c_str(),
                    nvme_kv_cache_gb,
                    srv_cfg.search_url.empty() ? "off" : srv_cfg.search_url.c_str(),
                    int(srv_cfg.applied_ontology_mode),
                    static_cast<size_t>(srv_cfg.max_chat_body_bytes / (1024ULL * 1024ULL)),
                    srv_cfg.max_batch_size, srv_cfg.batch_microspec2,
                    runtime.continuous_batch_enabled() ? 1 : 0);
        std::fflush(stdout);

        ActiveConnTracker conn_tracker;
        struct pollfd pfds[2]{};
        pfds[0].fd = srv_fd;
        pfds[0].events = POLLIN;
        pfds[1].fd = g_wake_pipe[0];
        pfds[1].events = POLLIN;

        while (!g_stop_server) {
            const int prc = ::poll(pfds, 2, -1);
            if (prc < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (pfds[1].revents & POLLIN) {
                char drain[64];
                while (::read(g_wake_pipe[0], drain, sizeof(drain)) > 0) {}
                if (g_stop_server) break;
            }
            if (pfds[0].revents & POLLIN) {
                while (!g_stop_server) {
                    sockaddr_in cli{};
                    socklen_t clen = sizeof(cli);
                    const int cfd = ::accept4(srv_fd, reinterpret_cast<sockaddr*>(&cli), &clen, SOCK_CLOEXEC);
                    if (cfd < 0) {
                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                        if (errno == EINTR) continue;
                        break;
                    }
                    conn_tracker.enter();
                    try {
                        std::thread(handle_connection, cfd, &runtime, srv_cfg, &conn_tracker).detach();
                    } catch (...) {
                        conn_tracker.leave();
                        ::close(cfd);
                    }
                }
            }
        }

        ::close(srv_fd);
        conn_tracker.wait_all_drained();
        std::printf("[DSV41_FE] Active connections drained cleanly.\n");
        std::fflush(stdout);
        (void)runtime.flush_router_stats();
        runtime.flush_nvme_kv_cache();
        if (g_wake_pipe[0] >= 0) { ::close(g_wake_pipe[0]); g_wake_pipe[0] = -1; }
        if (g_wake_pipe[1] >= 0) { ::close(g_wake_pipe[1]); g_wake_pipe[1] = -1; }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[DSV41_FE] Fatal error: %s\n", e.what());
        return 1;
    }
}
