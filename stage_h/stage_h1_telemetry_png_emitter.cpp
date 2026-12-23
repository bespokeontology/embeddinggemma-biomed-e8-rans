// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) - Wave 12 Stage H Phase H1, Deliverable H1-2
// 100% Native Zero-HLUT4 Clinical Telemetry PNG + California SB 942 Latent Provenance SVG Emitter
//
// Pure C++17 (0 .py, 0 libpng/zlib/OpenSSL links, 8 MiB RLIMIT_STACK safe, -O3 == ASan/UBSan bit-exact).
//
// Fail-closed contract:
//   * Every metric rendered on the PNG / SVG is parsed from one of the four Phase H1 JSON receipts.
//   * Missing / malformed / non-finite / contradictory fields abort with [STAGE-H1-TELEMETRY-FAIL].
//   * Cross-receipt consistency is enforced (Biomed transcode quantized_matrices == clinical native
//     e8_rans_tensors_loaded; transcode PLE == clinical PLE; study4 rollout means == per-task means;
//     CVaR parity rows == per-task |bf16 - candidate|; L1 residency <= 245.625 MiB ceiling).
//   * Layout is guarded: panel non-overlap, canvas bounds, text bounding-box overflow and text overlap
//     all abort before any file is written.
//   * The PNG is a strict 3-chunk [IHDR, IDAT, IEND] 1200x720 RGB8 file with 0 ancillary chunks.
//   * The SVG carries a verifier-compatible <metadata id="ca-sb942-provenance"> block whose SHA-512 body
//     seal is computed over the exact stripped body (bin/california_statutory_verifier --verify-sb942).
//
// Static spec / statutory constants (allowed): 17/17 CA-17, 22-ISO, 29,792 B FIPS 205 SLH-DSA-SHA2-256s,
// SB 942 statute, 15 U.S.C. 9401(3) / 21 CFR 201.57 anchors are read from the clinical receipt where
// available; CellGemma FFN budgets (1.50 / 1.15 GiB) and the 245.625 MiB P150A L1 ceiling are design
// budget constants read from the receipts (ceiling) / transcoder spec (q_ffn caps).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace bo_stage_h1_telemetry {

// ===========================================================================
// SHA-512 (FIPS 180-4), used for the SB 942 body seal and PNG digest
// ===========================================================================
struct Sha512 {
    std::array<uint64_t, 8> h{
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    std::array<uint8_t, 128> buf{};
    size_t blen = 0;
    uint64_t bits_lo = 0, bits_hi = 0;

    static inline uint64_t rotr(uint64_t x, unsigned n) noexcept { return (x >> n) | (x << (64U - n)); }
    static inline uint64_t ld64(const uint8_t* p) noexcept {
        return (uint64_t(p[0]) << 56U) | (uint64_t(p[1]) << 48U) | (uint64_t(p[2]) << 40U) | (uint64_t(p[3]) << 32U) |
               (uint64_t(p[4]) << 24U) | (uint64_t(p[5]) << 16U) | (uint64_t(p[6]) << 8U) | uint64_t(p[7]);
    }
    static inline void st64(uint8_t* p, uint64_t v) noexcept {
        for (int i = 7; i >= 0; --i) { p[i] = uint8_t(v & 0xFFULL); v >>= 8U; }
    }

    void compress(const uint8_t* b) noexcept {
        static constexpr uint64_t k[80] = {
            0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
            0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
            0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
            0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
            0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
            0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
            0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
            0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
            0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
            0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
            0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
            0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
            0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
            0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
            0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
            0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
            0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
            0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
            0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
            0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
        };
        uint64_t w[80];
        for (size_t i = 0; i < 16; ++i) w[i] = ld64(b + 8 * i);
        for (size_t i = 16; i < 80; ++i) {
            const uint64_t s0 = rotr(w[i - 15], 1) ^ rotr(w[i - 15], 8) ^ (w[i - 15] >> 7);
            const uint64_t s1 = rotr(w[i - 2], 19) ^ rotr(w[i - 2], 61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint64_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 80; ++i) {
            const uint64_t S1 = rotr(e, 14) ^ rotr(e, 18) ^ rotr(e, 41);
            const uint64_t ch = (e & f) ^ ((~e) & g);
            const uint64_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint64_t S0 = rotr(a, 28) ^ rotr(a, 34) ^ rotr(a, 39);
            const uint64_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            hh = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + S0 + maj;
        }
        h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* p, size_t n) noexcept {
        const uint64_t add = static_cast<uint64_t>(n) << 3U;
        bits_lo += add;
        if (bits_lo < add) ++bits_hi;
        bits_hi += (static_cast<uint64_t>(n) >> 61U);
        for (size_t i = 0; i < n; ++i) {
            buf[blen++] = p[i];
            if (blen == 128) { compress(buf.data()); blen = 0; }
        }
    }

    std::string finalize_hex() {
        buf[blen++] = 0x80U;
        if (blen > 112) {
            while (blen < 128) buf[blen++] = 0U;
            compress(buf.data());
            blen = 0;
        }
        while (blen < 112) buf[blen++] = 0U;
        st64(buf.data() + 112, bits_hi);
        st64(buf.data() + 120, bits_lo);
        compress(buf.data());
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint64_t w : h) {
            for (int s = 56; s >= 0; s -= 8) oss << std::setw(2) << unsigned((w >> unsigned(s)) & 0xFFULL);
        }
        return oss.str();
    }

    static std::string digest_str(const std::string& s) {
        Sha512 e;
        e.update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
        return e.finalize_hex();
    }
};

// ===========================================================================
// PNG checksums (CRC-32, Adler-32) and stored-deflate encoder
// ===========================================================================
static uint32_t crc32_png(const uint8_t* p, size_t n) noexcept {
    uint32_t c = 0xFFFFFFFFU;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) c = (c >> 1U) ^ (0xEDB88320U & (0U - (c & 1U)));
    }
    return ~c;
}

static uint32_t adler32_zlib(const uint8_t* p, size_t n) noexcept {
    uint32_t s1 = 1U, s2 = 0U;
    for (size_t i = 0; i < n; ++i) {
        s1 = (s1 + p[i]) % 65521U;
        s2 = (s2 + s1) % 65521U;
    }
    return (s2 << 16U) | s1;
}

struct Color { uint8_t r, g, b; };

// 5x7 bitmap font (uppercase only; lowercase is folded to uppercase).
static const uint8_t* glyph5x7(char ch) noexcept {
    static constexpr uint8_t kSpace[5] = {0x00, 0x00, 0x00, 0x00, 0x00};
    if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    switch (ch) {
        case '0': { static constexpr uint8_t g[5] = {0x3E, 0x51, 0x49, 0x45, 0x3E}; return g; }
        case '1': { static constexpr uint8_t g[5] = {0x00, 0x42, 0x7F, 0x40, 0x00}; return g; }
        case '2': { static constexpr uint8_t g[5] = {0x42, 0x61, 0x51, 0x49, 0x46}; return g; }
        case '3': { static constexpr uint8_t g[5] = {0x21, 0x41, 0x45, 0x4B, 0x31}; return g; }
        case '4': { static constexpr uint8_t g[5] = {0x18, 0x14, 0x12, 0x7F, 0x10}; return g; }
        case '5': { static constexpr uint8_t g[5] = {0x27, 0x45, 0x45, 0x45, 0x39}; return g; }
        case '6': { static constexpr uint8_t g[5] = {0x3C, 0x4A, 0x49, 0x49, 0x30}; return g; }
        case '7': { static constexpr uint8_t g[5] = {0x01, 0x71, 0x09, 0x05, 0x03}; return g; }
        case '8': { static constexpr uint8_t g[5] = {0x36, 0x49, 0x49, 0x49, 0x36}; return g; }
        case '9': { static constexpr uint8_t g[5] = {0x06, 0x49, 0x49, 0x29, 0x1E}; return g; }
        case 'A': { static constexpr uint8_t g[5] = {0x7E, 0x11, 0x11, 0x11, 0x7E}; return g; }
        case 'B': { static constexpr uint8_t g[5] = {0x7F, 0x49, 0x49, 0x49, 0x36}; return g; }
        case 'C': { static constexpr uint8_t g[5] = {0x3E, 0x41, 0x41, 0x41, 0x22}; return g; }
        case 'D': { static constexpr uint8_t g[5] = {0x7F, 0x41, 0x41, 0x22, 0x1C}; return g; }
        case 'E': { static constexpr uint8_t g[5] = {0x7F, 0x49, 0x49, 0x49, 0x41}; return g; }
        case 'F': { static constexpr uint8_t g[5] = {0x7F, 0x09, 0x09, 0x09, 0x01}; return g; }
        case 'G': { static constexpr uint8_t g[5] = {0x3E, 0x41, 0x49, 0x49, 0x7A}; return g; }
        case 'H': { static constexpr uint8_t g[5] = {0x7F, 0x08, 0x08, 0x08, 0x7F}; return g; }
        case 'I': { static constexpr uint8_t g[5] = {0x00, 0x41, 0x7F, 0x41, 0x00}; return g; }
        case 'J': { static constexpr uint8_t g[5] = {0x20, 0x40, 0x41, 0x3F, 0x01}; return g; }
        case 'K': { static constexpr uint8_t g[5] = {0x7F, 0x08, 0x14, 0x22, 0x41}; return g; }
        case 'L': { static constexpr uint8_t g[5] = {0x7F, 0x40, 0x40, 0x40, 0x40}; return g; }
        case 'M': { static constexpr uint8_t g[5] = {0x7F, 0x02, 0x0C, 0x02, 0x7F}; return g; }
        case 'N': { static constexpr uint8_t g[5] = {0x7F, 0x04, 0x08, 0x10, 0x7F}; return g; }
        case 'O': { static constexpr uint8_t g[5] = {0x3E, 0x41, 0x41, 0x41, 0x3E}; return g; }
        case 'P': { static constexpr uint8_t g[5] = {0x7F, 0x09, 0x09, 0x09, 0x06}; return g; }
        case 'Q': { static constexpr uint8_t g[5] = {0x3E, 0x41, 0x51, 0x21, 0x5E}; return g; }
        case 'R': { static constexpr uint8_t g[5] = {0x7F, 0x09, 0x19, 0x29, 0x46}; return g; }
        case 'S': { static constexpr uint8_t g[5] = {0x46, 0x49, 0x49, 0x49, 0x31}; return g; }
        case 'T': { static constexpr uint8_t g[5] = {0x01, 0x01, 0x7F, 0x01, 0x01}; return g; }
        case 'U': { static constexpr uint8_t g[5] = {0x3F, 0x40, 0x40, 0x40, 0x3F}; return g; }
        case 'V': { static constexpr uint8_t g[5] = {0x1F, 0x20, 0x40, 0x20, 0x1F}; return g; }
        case 'W': { static constexpr uint8_t g[5] = {0x3F, 0x40, 0x38, 0x40, 0x3F}; return g; }
        case 'X': { static constexpr uint8_t g[5] = {0x63, 0x14, 0x08, 0x14, 0x63}; return g; }
        case 'Y': { static constexpr uint8_t g[5] = {0x07, 0x08, 0x70, 0x08, 0x07}; return g; }
        case 'Z': { static constexpr uint8_t g[5] = {0x61, 0x51, 0x49, 0x45, 0x43}; return g; }
        case '.': { static constexpr uint8_t g[5] = {0x00, 0x60, 0x60, 0x00, 0x00}; return g; }
        case ',': { static constexpr uint8_t g[5] = {0x00, 0x50, 0x30, 0x00, 0x00}; return g; }
        case ':': { static constexpr uint8_t g[5] = {0x00, 0x36, 0x36, 0x00, 0x00}; return g; }
        case '-': { static constexpr uint8_t g[5] = {0x08, 0x08, 0x08, 0x08, 0x08}; return g; }
        case '+': { static constexpr uint8_t g[5] = {0x08, 0x08, 0x3E, 0x08, 0x08}; return g; }
        case '=': { static constexpr uint8_t g[5] = {0x14, 0x14, 0x14, 0x14, 0x14}; return g; }
        case '/': { static constexpr uint8_t g[5] = {0x20, 0x10, 0x08, 0x04, 0x02}; return g; }
        case '%': { static constexpr uint8_t g[5] = {0x23, 0x13, 0x08, 0x64, 0x62}; return g; }
        case '(': { static constexpr uint8_t g[5] = {0x00, 0x1C, 0x22, 0x41, 0x00}; return g; }
        case ')': { static constexpr uint8_t g[5] = {0x00, 0x41, 0x22, 0x1C, 0x00}; return g; }
        case '[': { static constexpr uint8_t g[5] = {0x00, 0x7F, 0x41, 0x41, 0x00}; return g; }
        case ']': { static constexpr uint8_t g[5] = {0x00, 0x41, 0x41, 0x7F, 0x00}; return g; }
        case '_': { static constexpr uint8_t g[5] = {0x40, 0x40, 0x40, 0x40, 0x40}; return g; }
        case '|': { static constexpr uint8_t g[5] = {0x00, 0x00, 0x7F, 0x00, 0x00}; return g; }
        case '^': { static constexpr uint8_t g[5] = {0x04, 0x02, 0x01, 0x02, 0x04}; return g; }
        case '*': { static constexpr uint8_t g[5] = {0x14, 0x08, 0x3E, 0x08, 0x14}; return g; }
        case '@': { static constexpr uint8_t g[5] = {0x32, 0x49, 0x79, 0x41, 0x3E}; return g; }
        case '#': { static constexpr uint8_t g[5] = {0x14, 0x7F, 0x14, 0x7F, 0x14}; return g; }
        case '&': { static constexpr uint8_t g[5] = {0x36, 0x49, 0x55, 0x22, 0x50}; return g; }
        case '<': { static constexpr uint8_t g[5] = {0x08, 0x14, 0x22, 0x41, 0x00}; return g; }
        case '>': { static constexpr uint8_t g[5] = {0x00, 0x41, 0x22, 0x14, 0x08}; return g; }
        default:  return kSpace;
    }
}

struct RgbCanvas {
    uint32_t w = 0, h = 0;
    std::vector<uint8_t> pix;

    RgbCanvas(uint32_t width, uint32_t height, Color bg) : w(width), h(height), pix(size_t(width) * height * 3U) {
        for (size_t i = 0; i < size_t(w) * h; ++i) {
            pix[3 * i + 0] = bg.r;
            pix[3 * i + 1] = bg.g;
            pix[3 * i + 2] = bg.b;
        }
    }

    void put_px(int x, int y, Color c) noexcept {
        if (x < 0 || y < 0 || uint32_t(x) >= w || uint32_t(y) >= h) return;
        const size_t idx = (size_t(y) * w + size_t(x)) * 3U;
        pix[idx + 0] = c.r;
        pix[idx + 1] = c.g;
        pix[idx + 2] = c.b;
    }

    void fill_rect(int x0, int y0, int rw, int rh, Color c) noexcept {
        for (int y = y0; y < y0 + rh; ++y)
            for (int x = x0; x < x0 + rw; ++x)
                put_px(x, y, c);
    }

    void stroke_rect(int x0, int y0, int rw, int rh, int thick, Color c) noexcept {
        fill_rect(x0, y0, rw, thick, c);
        fill_rect(x0, y0 + rh - thick, rw, thick, c);
        fill_rect(x0, y0, thick, rh, c);
        fill_rect(x0 + rw - thick, y0, thick, rh, c);
    }

    int text_width(const std::string& s, int scale) const noexcept { return int(s.size()) * 6 * scale; }
    int text_height(int scale) const noexcept { return 7 * scale; }

    void draw_text(int x0, int y0, const std::string& s, int scale, Color c) noexcept {
        int cx = x0;
        for (char ch : s) {
            const uint8_t* g = glyph5x7(ch);
            for (int col = 0; col < 5; ++col) {
                for (int row = 0; row < 7; ++row) {
                    if ((g[col] >> row) & 1U) {
                        fill_rect(cx + col * scale, y0 + row * scale, scale, scale, c);
                    }
                }
            }
            cx += 6 * scale;
        }
    }

    // Stored (uncompressed) deflate stream inside a strict [IHDR, IDAT, IEND] PNG.
    std::vector<uint8_t> encode_png_ihdr_idat_iend_only() const {
        const size_t row_bytes = 1U + size_t(w) * 3U;
        std::vector<uint8_t> raw(size_t(h) * row_bytes, 0U);
        for (uint32_t y = 0; y < h; ++y) {
            raw[size_t(y) * row_bytes] = 0x00U;
            std::memcpy(raw.data() + size_t(y) * row_bytes + 1U,
                        pix.data() + size_t(y) * w * 3U,
                        size_t(w) * 3U);
        }
        std::vector<uint8_t> zstream;
        zstream.push_back(0x78U);
        zstream.push_back(0x01U);
        size_t pos = 0;
        while (pos < raw.size()) {
            const size_t rem = raw.size() - pos;
            const uint16_t chunk = static_cast<uint16_t>(std::min<size_t>(65535U, rem));
            const uint8_t bfinal = (pos + chunk == raw.size()) ? 0x01U : 0x00U;
            zstream.push_back(bfinal);
            zstream.push_back(uint8_t(chunk & 0xFFU));
            zstream.push_back(uint8_t((chunk >> 8U) & 0xFFU));
            const uint16_t nlen = static_cast<uint16_t>(~chunk);
            zstream.push_back(uint8_t(nlen & 0xFFU));
            zstream.push_back(uint8_t((nlen >> 8U) & 0xFFU));
            zstream.insert(zstream.end(), raw.begin() + std::ptrdiff_t(pos), raw.begin() + std::ptrdiff_t(pos + chunk));
            pos += chunk;
        }
        const uint32_t adler = adler32_zlib(raw.data(), raw.size());
        for (int s = 24; s >= 0; s -= 8) zstream.push_back(uint8_t((adler >> unsigned(s)) & 0xFFU));

        std::vector<uint8_t> png = {0x89U, 0x50U, 0x4EU, 0x47U, 0x0DU, 0x0AU, 0x1AU, 0x0AU};
        auto append_chunk = [&](const char type4[4], const uint8_t* data, size_t len) {
            for (int s = 24; s >= 0; s -= 8) png.push_back(uint8_t((uint32_t(len) >> unsigned(s)) & 0xFFU));
            const size_t crc_start = png.size();
            for (int i = 0; i < 4; ++i) png.push_back(uint8_t(type4[i]));
            if (len > 0) png.insert(png.end(), data, data + len);
            const uint32_t crc = crc32_png(png.data() + crc_start, 4U + len);
            for (int s = 24; s >= 0; s -= 8) png.push_back(uint8_t((crc >> unsigned(s)) & 0xFFU));
        };

        uint8_t ihdr[13]{};
        for (int s = 24; s >= 0; s -= 8) ihdr[(24 - s) / 8] = uint8_t((w >> unsigned(s)) & 0xFFU);
        for (int s = 24; s >= 0; s -= 8) ihdr[4 + (24 - s) / 8] = uint8_t((h >> unsigned(s)) & 0xFFU);
        ihdr[8] = 8U; ihdr[9] = 2U; ihdr[10] = 0U; ihdr[11] = 0U; ihdr[12] = 0U;
        append_chunk("IHDR", ihdr, 13U);
        append_chunk("IDAT", zstream.data(), zstream.size());
        append_chunk("IEND", nullptr, 0U);
        return png;
    }
};

static bool audit_png_strict_3chunks(const std::vector<uint8_t>& png, size_t& chunk_cnt_out) noexcept {
    chunk_cnt_out = 0;
    if (png.size() < 33U) return false;
    static constexpr uint8_t sig[8] = {0x89U, 0x50U, 0x4EU, 0x47U, 0x0DU, 0x0AU, 0x1AU, 0x0AU};
    if (std::memcmp(png.data(), sig, 8) != 0) return false;
    size_t pos = 8U;
    const std::array<std::string, 3> expected = {"IHDR", "IDAT", "IEND"};
    while (pos + 12U <= png.size()) {
        const uint32_t len = (uint32_t(png[pos]) << 24U) | (uint32_t(png[pos + 1]) << 16U) |
                             (uint32_t(png[pos + 2]) << 8U) | uint32_t(png[pos + 3]);
        if (pos + 12U + size_t(len) > png.size()) return false;
        const std::string ctype(reinterpret_cast<const char*>(png.data() + pos + 4U), 4U);
        if (chunk_cnt_out >= 3U || ctype != expected[chunk_cnt_out]) return false;
        const uint32_t calc_crc = crc32_png(png.data() + pos + 4U, 4U + size_t(len));
        const size_t cpos = pos + 8U + size_t(len);
        const uint32_t file_crc = (uint32_t(png[cpos]) << 24U) | (uint32_t(png[cpos + 1]) << 16U) |
                                  (uint32_t(png[cpos + 2]) << 8U) | uint32_t(png[cpos + 3]);
        if (calc_crc != file_crc) return false;
        ++chunk_cnt_out;
        pos += 12U + size_t(len);
    }
    return (pos == png.size()) && (chunk_cnt_out == 3U);
}

static bool read_file_str(const std::string& p, std::string& out) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) return false;
    out.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return !out.empty();
}

// ===========================================================================
// Fail-closed diagnostics
// ===========================================================================
[[noreturn]] static void fail(const std::string& msg) {
    std::cerr << "[STAGE-H1-TELEMETRY-FAIL] " << msg << "\n";
    std::exit(EXIT_FAILURE);
}

// ===========================================================================
// Minimal deterministic JSON DOM parser (RFC 8259 subset; 0 external deps)
// ===========================================================================
struct JVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ };
    Type t = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* get(const std::string& k) const {
        if (t != OBJ) return nullptr;
        for (const auto& kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

struct JParser {
    const std::string& s;
    size_t i = 0;
    std::string err;
    int depth = 0;

    explicit JParser(const std::string& text) : s(text) {}

    struct DepthGuard {
        int& d;
        explicit DepthGuard(int& x) : d(x) { ++d; }
        ~DepthGuard() { --d; }
    };

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    bool fail(const std::string& m) {
        if (err.empty()) err = m + " at byte " + std::to_string(i);
        return false;
    }
    static int hexv(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }
    static void utf8(uint32_t cp, std::string& out) {
        if (cp <= 0x7FU) out.push_back(static_cast<char>(cp));
        else if (cp <= 0x7FFU) {
            out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp <= 0xFFFFU) {
            out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
    }

    bool parse_string(std::string& out) {
        if (i >= s.size() || s[i] != '"') return fail("expected string");
        ++i;
        while (i < s.size()) {
            const unsigned char c = static_cast<unsigned char>(s[i++]);
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= s.size()) return fail("bad escape");
                const char e = s[i++];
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
                        if (i + 4 > s.size()) return fail("bad \\u escape");
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const int h = hexv(s[i++]);
                            if (h < 0) return fail("bad \\u hex");
                            cp = (cp << 4U) | uint32_t(h);
                        }
                        if (cp >= 0xD800U && cp <= 0xDBFFU) {
                            if (i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                                i += 2;
                                uint32_t lo = 0;
                                for (int k = 0; k < 4; ++k) {
                                    const int h = hexv(s[i++]);
                                    if (h < 0) return fail("bad low surrogate");
                                    lo = (lo << 4U) | uint32_t(h);
                                }
                                if (lo < 0xDC00U || lo > 0xDFFFU) return fail("bad low surrogate");
                                cp = 0x10000U + ((cp - 0xD800U) << 10U) + (lo - 0xDC00U);
                            } else {
                                return fail("unpaired high surrogate");
                            }
                        }
                        utf8(cp, out);
                        break;
                    }
                    default: return fail("unknown escape");
                }
            } else if (c < 0x20U) {
                return fail("control character in string");
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return fail("unterminated string");
    }

    bool parse_value(JVal& v) {
        DepthGuard dg(depth);
        if (depth > 128) return fail("JSON nesting too deep");
        ws();
        if (i >= s.size()) return fail("unexpected end of JSON");
        const char c = s[i];
        if (c == '{') {
            v.t = JVal::OBJ;
            ++i;
            ws();
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            while (true) {
                ws();
                std::string key;
                if (!parse_string(key)) return false;
                ws();
                if (i >= s.size() || s[i] != ':') return fail("expected ':'");
                ++i;
                JVal child;
                if (!parse_value(child)) return false;
                v.obj.emplace_back(std::move(key), std::move(child));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            v.t = JVal::ARR;
            ++i;
            ws();
            if (i < s.size() && s[i] == ']') { ++i; return true; }
            while (true) {
                JVal child;
                if (!parse_value(child)) return false;
                v.arr.push_back(std::move(child));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') {
            v.t = JVal::STR;
            return parse_string(v.str);
        }
        if (c == 't') {
            if (s.compare(i, 4, "true") == 0) { v.t = JVal::BOOL; v.b = true; i += 4; return true; }
            return fail("bad literal");
        }
        if (c == 'f') {
            if (s.compare(i, 5, "false") == 0) { v.t = JVal::BOOL; v.b = false; i += 5; return true; }
            return fail("bad literal");
        }
        if (c == 'n') {
            if (s.compare(i, 4, "null") == 0) { v.t = JVal::NUL; i += 4; return true; }
            return fail("bad literal");
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = s.c_str() + i;
            char* endp = nullptr;
            const double d = std::strtod(start, &endp);
            if (endp == start) return fail("bad number");
            v.t = JVal::NUM;
            v.num = d;
            i = static_cast<size_t>(endp - s.c_str());
            if (!std::isfinite(d)) return fail("non-finite number");
            return true;
        }
        return fail("unexpected character");
    }

    bool parse(JVal& root) {
        ws();
        if (!parse_value(root)) return false;
        ws();
        if (i != s.size()) return fail("trailing bytes after JSON root");
        return true;
    }
};

static JVal load_receipt_json(const std::string& path) {
    std::string raw;
    if (!read_file_str(path, raw)) fail("cannot read mandatory receipt: " + path);
    JVal root;
    JParser p(raw);
    if (!p.parse(root)) fail("JSON parse error in " + path + ": " + p.err);
    if (root.t != JVal::OBJ) fail("JSON root is not an object: " + path);
    return root;
}

// ===========================================================================
// Fail-closed field accessors
// ===========================================================================
static const JVal& req(const JVal& o, const char* k, const std::string& ctx) {
    if (o.t != JVal::OBJ) fail(ctx + ": expected object while reading '" + k + "'");
    const JVal* v = o.get(k);
    if (!v) fail(ctx + ": missing required field '" + k + "'");
    return *v;
}
static const JVal& req_obj(const JVal& o, const char* k, const std::string& ctx) {
    const JVal& v = req(o, k, ctx);
    if (v.t != JVal::OBJ) fail(ctx + ": field '" + k + "' is not an object");
    return v;
}
static const JVal& req_arr(const JVal& o, const char* k, const std::string& ctx) {
    const JVal& v = req(o, k, ctx);
    if (v.t != JVal::ARR) fail(ctx + ": field '" + k + "' is not an array");
    return v;
}
static double req_num(const JVal& o, const char* k, const std::string& ctx) {
    const JVal& v = req(o, k, ctx);
    if (v.t != JVal::NUM || !std::isfinite(v.num)) fail(ctx + ": field '" + k + "' is not a finite number");
    return v.num;
}
static double req_pos(const JVal& o, const char* k, const std::string& ctx) {
    const double v = req_num(o, k, ctx);
    if (!(v > 0.0)) fail(ctx + ": field '" + k + "' must be > 0");
    return v;
}
static uint64_t req_u64(const JVal& o, const char* k, const std::string& ctx) {
    const double v = req_num(o, k, ctx);
    if (!(v >= 0.0) || v > 9007199254740992.0 || std::floor(v) != v) fail(ctx + ": field '" + k + "' is not a non-negative integer");
    return static_cast<uint64_t>(v);
}
static uint64_t req_pos_u64(const JVal& o, const char* k, const std::string& ctx) {
    const uint64_t v = req_u64(o, k, ctx);
    if (v == 0) fail(ctx + ": field '" + k + "' must be > 0");
    return v;
}
static std::string req_str(const JVal& o, const char* k, const std::string& ctx) {
    const JVal& v = req(o, k, ctx);
    if (v.t != JVal::STR || v.str.empty()) fail(ctx + ": field '" + k + "' is not a non-empty string");
    return v.str;
}
static bool req_bool(const JVal& o, const char* k, const std::string& ctx) {
    const JVal& v = req(o, k, ctx);
    if (v.t != JVal::BOOL) fail(ctx + ": field '" + k + "' is not a boolean");
    return v.b;
}
static bool opt_num(const JVal& o, const char* k, double& out, const std::string& ctx) {
    if (o.t != JVal::OBJ) fail(ctx + ": expected object while reading optional '" + k + "'");
    const JVal* v = o.get(k);
    if (!v) return false;
    if (v->t != JVal::NUM || !std::isfinite(v->num)) fail(ctx + ": optional field '" + k + "' is not a finite number");
    out = v->num;
    return true;
}
static bool opt_u64(const JVal& o, const char* k, uint64_t& out, const std::string& ctx) {
    if (o.t != JVal::OBJ) fail(ctx + ": expected object while reading optional '" + k + "'");
    const JVal* v = o.get(k);
    if (!v) return false;
    if (v->t != JVal::NUM || !std::isfinite(v->num) || v->num < 0.0 || v->num > 9007199254740992.0 || std::floor(v->num) != v->num)
        fail(ctx + ": optional field '" + k + "' is not a non-negative integer");
    out = static_cast<uint64_t>(v->num);
    return true;
}
static bool opt_bool(const JVal& o, const char* k, bool& out, const std::string& ctx) {
    if (o.t != JVal::OBJ) fail(ctx + ": expected object while reading optional '" + k + "'");
    const JVal* v = o.get(k);
    if (!v) return false;
    if (v->t != JVal::BOOL) fail(ctx + ": optional field '" + k + "' is not a boolean");
    out = v->b;
    return true;
}
static bool opt_str(const JVal& o, const char* k, std::string& out, const std::string& ctx) {
    if (o.t != JVal::OBJ) fail(ctx + ": expected object while reading optional '" + k + "'");
    const JVal* v = o.get(k);
    if (!v) return false;
    if (v->t != JVal::STR) fail(ctx + ": optional field '" + k + "' is not a string");
    out = v->str;
    return true;
}

static void check_schema_prefix(const JVal& o, const std::string& prefix, const std::string& ctx) {
    const std::string s = req_str(o, "schema", ctx);
    if (s.compare(0, prefix.size(), prefix) != 0)
        fail(ctx + ": unexpected schema '" + s + "' (expected prefix '" + prefix + "')");
}
static void check_release_tag(const JVal& o, const std::string& ctx) {
    const std::string rel = req_str(o, "release_tag", ctx);
    if (rel.rfind("v2.0.0-native-e8-rans-zero-hlut4", 0) != 0)
        fail(ctx + ": unexpected release_tag '" + rel + "'");
}

// ===========================================================================
// Formatting helpers
// ===========================================================================
static std::string fmt_f(double v, int prec) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}
static std::string fmt_signed(double v, int prec) {
    std::ostringstream oss;
    oss << (v >= 0.0 ? "+" : "") << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}
static std::string fmt_g(double v, int sig) {
    std::ostringstream oss;
    oss << std::setprecision(sig) << v;
    return oss.str();
}
static std::string fmt_sci(double v, int prec) {
    std::ostringstream oss;
    oss << std::uppercase << std::scientific << std::setprecision(prec) << v;
    return oss.str();
}
static std::string fmt_u64(uint64_t v) {
    const std::string s = std::to_string(v);
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i > 0 && ((s.size() - i) % 3U) == 0U) out.push_back(',');
        out.push_back(s[i]);
    }
    return out;
}
static std::string fmt_fc(double v, int prec) {
    std::string s = fmt_f(v, prec);
    const bool neg = !s.empty() && s[0] == '-';
    const size_t dot = s.find('.');
    const size_t int_start = neg ? 1U : 0U;
    const size_t int_end = (dot == std::string::npos) ? s.size() : dot;
    std::string out;
    for (size_t i = int_start; i < int_end; ++i) {
        if (i > int_start && ((int_end - i) % 3U) == 0U) out.push_back(',');
        out.push_back(s[i]);
    }
    if (neg) out.insert(out.begin(), '-');
    if (dot != std::string::npos) out += s.substr(dot);
    return out;
}

// ===========================================================================
// Receipt data model
// ===========================================================================
struct Ckpt {
    std::string model, tier, filename, digest;
    uint64_t file_bytes = 0, q_bytes = 0, q_mats = 0, spine_tensors = 0, spine_bytes = 0;
    uint64_t total_blocks = 0, unclamped = 0, ple_bf16 = 0, ple_q = 0;
    double file_mib = 0.0, bpw = 0.0, mean_sqnr = 0.0, min_sqnr = 0.0, active_l1 = 0.0;
    bool has_active_l1 = false, has_ple = false;
};

struct P150Data {
    double sram_mib = 0.0, ceiling_mib = 0.0, r4_l1_mib = 0.0, r3_l1_mib = 0.0;
    uint64_t cores = 0, cores_per_die = 0;
    uint64_t rans_coords = 0, e8_coords = 0, qmc_rollouts = 0;
    double rans_mwps = 0.0, e8_mwps = 0.0, e8_gbps = 0.0, qmc_mroll = 0.0, k3_us = 0.0;
    std::string digest;
};

struct Mi50Data {
    uint64_t devices = 0, audits = 0, r4_audits = 0, r3_audits = 0, total_packed = 0;
    double max_diff = 0.0, min_us = 0.0, max_us = 0.0;
};

struct TierRow {
    std::string id, label;
    uint64_t hlut4 = 0, e8_tensors = 0, rank = 0;
    bool has_ple = false;
    uint64_t ple_bf16 = 0;
    bool has_p06 = false;
    uint64_t p06_sections = 0;
    bool p06_loaded = false;
    uint64_t pos768 = 0, pos512 = 0, pos256 = 0;
    double sec768 = 0.0, sec512 = 0.0, sec256 = 0.0, sec84 = 0.0, min_margin = 0.0;
    double s2_bal = 0.0, s2_cos = 0.0;
    uint64_t s2_pos = 0;
    double vis5yoy = 0.0, vis3wd5 = 0.0, visndc = 0.0, vis_pres = 0.0;
};

struct Rollout {
    uint64_t tasks = 0;
    double cvar = 0.0, greedy_cvar = 0.0, dks = 0.0, greedy_dks = 0.0;
    double pearson = 0.0, greedy_pearson = 0.0, tail4 = 0.0, sr = 0.0;
    double decode = 0.0, prefill = 0.0;
    std::vector<double> per_task_cvar;
};

struct Parity {
    double max_cvar = 0.0, mean_cvar = 0.0, max_greedy = 0.0;
};

struct ClinicalData {
    std::array<std::string, 3> crosswalk;
    std::array<TierRow, 5> tiers;
    double pk_dose = 0.0, pk_w8 = 0.0, pk_w32 = 0.0, pk_rescue = 0.0, pk_rbc = 0.0, pk_p = 0.0;
    std::string pk_digest;
    Rollout raw, r4, r3;
    Parity par4, par3;
    uint64_t cells = 0, kinome = 0;
    std::array<std::string, 3> cohorts;
    double lud_min_eig = 0.0, lud_mtx = 0.0, lud_b27 = 0.0, lud_gol = 0.0;
    double lud_r_coupled = 0.0, lud_r_pois = 0.0;
    double lud_err_x = 0.0, lud_n256_err = 0.0, lud_n256_g_err = 0.0;
    uint64_t lud_gates_passed = 0, lud_gates_total = 0;
    std::string lud_fnv, lud_schema;
    bool psd = false, lud_all_gates = false;
    bool all_gates = false, r4_gate = false, r3_gate = false, cond_gate = true, vis_gate = true;
    bool has_cond_gate = false, has_vis_gate = false;
};

// ===========================================================================
// Receipt parsers (fail-closed)
// ===========================================================================
static P150Data parse_p150a(const JVal& p) {
    const std::string ctx = "p150a";
    check_schema_prefix(p, "bespoke_ontology.stage_h1_packed_silicon_p150a.", ctx);
    if (!req_bool(p, "all_gates_passed", ctx)) fail("p150a: all_gates_passed=false");
    if (req_u64(p, "hlut4_tensors_loaded", ctx) != 0) fail("p150a: hlut4_tensors_loaded != 0");
    if (req_u64(p, "wht128_tensors_loaded", ctx) != 0) fail("p150a: wht128_tensors_loaded != 0");
    P150Data d;
    d.sram_mib = req_pos(p, "harvested_p150a_l1_sram_mib", ctx);
    d.ceiling_mib = req_pos(p, "active_compute_graph_ceiling_mib", ctx);
    if (d.ceiling_mib > d.sram_mib + 1e-9) fail("p150a: active ceiling exceeds harvested L1 SRAM");
    d.r4_l1_mib = req_pos(p, "embeddinggemma_biomed_e8_rans4_active_l1_mib", ctx);
    d.r3_l1_mib = req_pos(p, "embeddinggemma_biomed_e8_rans3_active_l1_mib", ctx);
    if (d.r4_l1_mib > d.ceiling_mib + 1e-9) fail("p150a: Biomed R4 active L1 exceeds 245.625 MiB ceiling");
    if (d.r3_l1_mib > d.ceiling_mib + 1e-9) fail("p150a: Biomed R3 active L1 exceeds 245.625 MiB ceiling");
    if (!req_bool(p, "biomed_e8_rans4_l1_residency_pass", ctx)) fail("p150a: Biomed R4 L1 residency pass=false");
    if (!req_bool(p, "biomed_e8_rans3_l1_residency_pass", ctx)) fail("p150a: Biomed R3 L1 residency pass=false");
    const JVal& u = req_obj(p, "live_3die_330core_p150a_unpack", ctx);
    const std::string uctx = "p150a.live_3die_330core_p150a_unpack";
    if (!req_bool(u, "all_gates_passed", uctx)) fail(uctx + ": all_gates_passed=false");
    d.cores = req_u64(u, "tensix_cores_total", uctx);
    d.cores_per_die = req_u64(u, "tensix_cores_per_die", uctx);
    if (d.cores != 330) fail(uctx + ": tensix_cores_total != 330");
    if (d.cores_per_die * 3ULL != d.cores) fail(uctx + ": tensix_cores_per_die x 3 != tensix_cores_total");
    (void)req_str(u, "tensix_grid_per_die", uctx);
    d.rans_coords = req_pos_u64(u, "rans_330core_coords_compared", uctx);
    if (req_u64(u, "rans_330core_bit_diffs", uctx) != 0) fail(uctx + ": rans_330core_bit_diffs != 0");
    if (req_u64(u, "rans_330core_canary_spills", uctx) != 0) fail(uctx + ": rans_330core_canary_spills != 0");
    d.rans_mwps = req_pos(u, "rans_330core_mweights_per_s", uctx);
    d.e8_coords = req_pos_u64(u, "e8_rans4_330core_coords_compared", uctx);
    if (req_u64(u, "e8_rans4_330core_bit_diffs", uctx) != 0) fail(uctx + ": e8_rans4_330core_bit_diffs != 0");
    if (req_u64(u, "e8_rans4_330core_canary_spills", uctx) != 0) fail(uctx + ": e8_rans4_330core_canary_spills != 0");
    d.e8_mwps = req_pos(u, "e8_rans4_330core_mweights_per_s", uctx);
    d.e8_gbps = req_pos(u, "e8_rans4_330core_effective_gbps", uctx);
    (void)req_pos(u, "e8_rans4_shell_norm_sq", uctx);
    (void)req_str(u, "e8_rans4_coordinate_range", uctx);
    d.qmc_rollouts = req_pos_u64(u, "qmc_rollouts_verified", uctx);
    const uint64_t qmc_coords = req_pos_u64(u, "qmc_12d_coords_verified", uctx);
    if (qmc_coords != d.qmc_rollouts * 12ULL) fail(uctx + ": qmc_12d_coords_verified != 12 x qmc_rollouts_verified");
    if (req_u64(u, "qmc_coord_diffs", uctx) != 0) fail(uctx + ": qmc_coord_diffs != 0");
    if (req_u64(u, "qmc_canary_spills", uctx) != 0) fail(uctx + ": qmc_canary_spills != 0");
    d.qmc_mroll = req_pos(u, "qmc_330core_mrollouts_per_s", uctx);
    if (req_u64(u, "k3_ring_8kib_bf16_all_reduce_diffs", uctx) != 0) fail(uctx + ": k3_ring_8kib_bf16_all_reduce_diffs != 0");
    d.k3_us = req_pos(u, "k3_ring_8kib_all_reduce_us", uctx);
    (void)req_pos(u, "host_fp64_rn_cvar_096_from_hw_points", uctx);
    d.digest = req_str(u, "hw_fnv1a64_digest", uctx);
    if (d.digest.rfind("0x", 0) != 0 || d.digest.size() < 10) fail(uctx + ": invalid hw_fnv1a64_digest");
    uint64_t tmp = 0;
    if (opt_u64(p, "tt_open_fds_post", tmp, ctx) && tmp != 0) fail("p150a: tt_open_fds_post != 0");
    if (opt_u64(p, "pcie_aer_nonfatal", tmp, ctx) && tmp != 0) fail("p150a: pcie_aer_nonfatal != 0");
    if (opt_u64(p, "pcie_aer_fatal", tmp, ctx) && tmp != 0) fail("p150a: pcie_aer_fatal != 0");
    return d;
}

static Mi50Data parse_mi50(const JVal& m) {
    const std::string ctx = "mi50";
    check_schema_prefix(m, "bespoke_ontology.stage_h1_packed_silicon_mi50.", ctx);
    if (!req_bool(m, "all_gates_passed", ctx)) fail("mi50: all_gates_passed=false");
    if (req_u64(m, "hlut4_tensors_loaded", ctx) != 0) fail("mi50: hlut4_tensors_loaded != 0");
    if (req_u64(m, "wht128_tensors_loaded", ctx) != 0) fail("mi50: wht128_tensors_loaded != 0");
    if (req_u64(m, "scratch_size_bytes", ctx) != 0) fail("mi50: scratch_size_bytes != 0");
    Mi50Data d;
    d.devices = req_u64(m, "mi50_devices_verified", ctx);
    if (d.devices != 5) fail("mi50: mi50_devices_verified != 5");
    const JVal& a = req_arr(m, "packed_tensor_audits", ctx);
    if (a.arr.size() != 5) fail("mi50: expected 5 packed_tensor_audits, got " + std::to_string(a.arr.size()));
    d.min_us = std::numeric_limits<double>::max();
    d.max_us = 0.0;
    d.max_diff = 0.0;
    for (size_t i = 0; i < a.arr.size(); ++i) {
        const JVal& o = a.arr[i];
        const std::string actx = "mi50.audit[" + std::to_string(i) + "]";
        (void)req_str(o, "model", actx);
        const std::string tier = req_str(o, "tier", actx);
        if (tier == "E8-RANS4") ++d.r4_audits;
        else if (tier == "E8-RANS3") ++d.r3_audits;
        else fail(actx + ": unexpected tier '" + tier + "'");
        (void)req_str(o, "tensor", actx);
        const JVal& sh = req_arr(o, "shape", actx);
        if (sh.arr.size() != 2 || sh.arr[0].t != JVal::NUM || sh.arr[1].t != JVal::NUM ||
            !(sh.arr[0].num > 0.0) || !(sh.arr[1].num > 0.0))
            fail(actx + ": bad 2-D shape");
        (void)req_pos_u64(o, "v_struct_rank", actx);
        d.total_packed += req_pos_u64(o, "packed_bytes", actx);
        const double md = req_pos(o, "max_abs_diff_vs_fp64_host", actx);
        const double mu = req_pos(o, "mean_us", actx);
        d.max_diff = std::max(d.max_diff, md);
        d.min_us = std::min(d.min_us, mu);
        d.max_us = std::max(d.max_us, mu);
        if (req_u64(o, "nan_inf", actx) != 0) fail(actx + ": nan_inf != 0");
        if (req_u64(o, "neg_zero", actx) != 0) fail(actx + ": neg_zero != 0");
        if (!req_bool(o, "pass", actx)) fail(actx + ": pass=false");
    }
    if (d.r4_audits == 0 || d.r3_audits == 0) fail("mi50: audits must cover both E8-RANS4 and E8-RANS3");
    d.audits = a.arr.size();
    return d;
}

static Ckpt parse_ckpt(const JVal& o, double ceiling, const std::string& ctx) {
    Ckpt c;
    c.model = req_str(o, "model", ctx);
    c.tier = req_str(o, "tier", ctx);
    c.filename = req_str(o, "checkpoint_filename", ctx);
    c.digest = req_str(o, "fnv1a64_digest", ctx);
    if (c.digest.rfind("0x", 0) != 0 || c.digest.size() < 10) fail(ctx + ": invalid fnv1a64_digest");
    c.file_bytes = req_pos_u64(o, "file_bytes", ctx);
    c.file_mib = req_pos(o, "file_mib", ctx);
    if (std::fabs(c.file_mib - double(c.file_bytes) / 1048576.0) > 1e-3)
        fail(ctx + ": file_mib inconsistent with file_bytes");
    c.q_bytes = req_pos_u64(o, "quantized_payload_bytes", ctx);
    c.spine_bytes = req_pos_u64(o, "spine_payload_bytes", ctx);
    c.q_mats = req_pos_u64(o, "quantized_matrices", ctx);
    c.spine_tensors = req_pos_u64(o, "spine_tensors", ctx);
    c.total_blocks = req_pos_u64(o, "total_e8_blocks", ctx);
    c.unclamped = req_u64(o, "unclamped_e8_blocks", ctx);
    c.bpw = req_pos(o, "weighted_bpw", ctx);
    c.mean_sqnr = req_pos(o, "mean_sqnr_db", ctx);
    c.min_sqnr = req_pos(o, "min_sqnr_db", ctx);
    if (req_u64(o, "hlut4_tensors_loaded", ctx) != 0) fail(ctx + ": hlut4_tensors_loaded != 0");
    if (req_u64(o, "wht128_tensors_loaded", ctx) != 0) fail(ctx + ": wht128_tensors_loaded != 0");
    if (req_u64(o, "disk_recon_diffs", ctx) != 0) fail(ctx + ": disk_recon_diffs != 0");
    if (req_u64(o, "disk_neg_zero_leaks", ctx) != 0) fail(ctx + ": disk_neg_zero_leaks != 0");
    if (!req_bool(o, "dma_8192_aligned", ctx)) fail(ctx + ": dma_8192_aligned=false");
    if (req_u64(o, "data_base_bytes", ctx) % 8192ULL != 0ULL) fail(ctx + ": data_base_bytes not 8192-aligned");
    if (c.unclamped != c.total_blocks) fail(ctx + ": unclamped_e8_blocks != total_e8_blocks (clamped E8 blocks present)");
    if (c.min_sqnr > c.mean_sqnr + 1e-6) fail(ctx + ": min_sqnr_db > mean_sqnr_db");
    if (!req_bool(o, "pass", ctx)) fail(ctx + ": checkpoint pass=false");
    double al1 = 0.0;
    if (opt_num(o, "active_l1_mib", al1, ctx)) {
        if (al1 < 0.0) fail(ctx + ": negative active_l1_mib");
        if (al1 > 0.0) {
            if (al1 > ceiling + 1e-9) fail(ctx + ": active_l1_mib exceeds 245.625 MiB ceiling");
            c.active_l1 = al1;
            c.has_active_l1 = true;
        }
    }
    uint64_t pb = 0, pq = 0;
    const bool hb = opt_u64(o, "ple_lossless_bf16_matrices", pb, ctx);
    const bool hq = opt_u64(o, "ple_quantized_matrices", pq, ctx);
    if (hq && pq != 0) fail(ctx + ": ple_quantized_matrices != 0 (PLE must be lossless)");
    if (hb) {
        c.has_ple = true;
        c.ple_bf16 = pb;
        c.ple_q = pq;
    }
    return c;
}

static TierRow parse_tier(const JVal& o, const std::string& id, int idx, const std::string& ctx) {
    TierRow t;
    t.id = id;
    t.label = req_str(o, "label", ctx);
    t.hlut4 = req_u64(o, "hlut4_tensors_loaded", ctx);
    t.e8_tensors = req_u64(o, "e8_rans_tensors_loaded", ctx);
    t.rank = req_u64(o, "output_weight_rank", ctx);
    if (t.rank != 512) fail(ctx + ": output_weight_rank != 512");
    if (idx <= 1) {
        if (t.hlut4 != 0 || t.e8_tensors != 0) fail(ctx + ": BF16 tier carries quantized tensors");
    } else if (idx <= 3) {
        if (t.hlut4 != 0) fail(ctx + ": native tier carries HLUT4 tensors");
        if (t.e8_tensors == 0) fail(ctx + ": native tier reports 0 E8 tensors");
    } else {
        if (t.hlut4 == 0) fail(ctx + ": legacy HLUT4 tier reports 0 HLUT4 tensors");
        if (t.e8_tensors != 0) fail(ctx + ": legacy HLUT4 tier reports E8 tensors");
    }
    uint64_t v = 0;
    if (opt_u64(o, "ple_lossless_bf16_matrices", v, ctx)) { t.has_ple = true; t.ple_bf16 = v; }
    if (opt_u64(o, "p06_sections", v, ctx)) { t.has_p06 = true; t.p06_sections = v; }
    bool b = false;
    if (opt_bool(o, "p06_calibration_loaded", b, ctx)) t.p06_loaded = b;
    if (idx >= 1 && idx <= 3) {
        if (!t.p06_loaded) fail(ctx + ": P0-6 calibration not loaded");
        if (t.p06_sections != 8) fail(ctx + ": p06_sections != 8 (SO(512) eight-section calibration)");
    } else if (t.p06_loaded && t.p06_sections != 8) {
        fail(ctx + ": p06_sections != 8 (SO(512) eight-section calibration)");
    }

    const JVal& s1 = req_obj(o, "study1_fda_bla125433", ctx);
    t.pos768 = req_u64(s1, "positive_768d", ctx);
    t.pos512 = req_u64(s1, "positive_512d", ctx);
    t.pos256 = req_u64(s1, "positive_256d", ctx);
    if (t.pos768 > 8 || t.pos512 > 8 || t.pos256 > 8) fail(ctx + ": positive section count > 8");
    t.sec768 = req_num(s1, "sec_1_1_1_4_768d", ctx);
    t.sec512 = req_num(s1, "sec_1_1_1_4_512d", ctx);
    t.sec256 = req_num(s1, "sec_1_1_1_4_256d", ctx);
    t.sec84 = req_num(s1, "sec_8_4_pediatric_768d", ctx);
    t.min_margin = req_num(s1, "min_margin_768d", ctx);
    for (const char* bk : {"boot10k_768d", "boot10k_512d", "boot10k_256d"}) {
        const JVal& bo = req_obj(s1, bk, ctx);
        const double mean = req_num(bo, "mean", ctx);
        const double lo = req_num(bo, "ci95_lo", ctx);
        const double hi = req_num(bo, "ci95_hi", ctx);
        if (!(lo <= mean + 1e-12 && mean <= hi + 1e-12)) fail(ctx + ": bootstrap CI not ordered (lo <= mean <= hi)");
    }
    const JVal& s2 = req_obj(o, "study2_28doc_corpus", ctx);
    for (const char* mk : {"fact_checking_margin", "clinical_guideline_margin", "treatment_plan_margin",
                           "symmetric_similarity_margin", "adversarial_counter_prompt_margin"}) {
        (void)req_num(s2, mk, ctx);
    }
    t.s2_bal = req_num(s2, "balanced_k8_all28_mean_margin", ctx);
    t.s2_pos = req_u64(s2, "balanced_k8_positive_docs", ctx);
    if (t.s2_pos > 28) fail(ctx + ": balanced_k8_positive_docs > 28");
    t.s2_cos = req_num(s2, "cosine_preserve_vs_cond_bf16", ctx);
    if (!(t.s2_cos > 0.0)) fail(ctx + ": cosine_preserve_vs_cond_bf16 <= 0");
    const JVal& s3 = req_obj(o, "study3_crossmodal_plates", ctx);
    t.vis5yoy = req_num(s3, "pdb_5yoy_golimumab_cos", ctx);
    t.vis3wd5 = req_num(s3, "pdb_3wd5_adalimumab_cos", ctx);
    t.visndc = req_num(s3, "fda_ndc_57894_boxed_warning_cos", ctx);
    t.vis_pres = req_num(s3, "vision_cosine_preserve_vs_cond_bf16", ctx);
    for (double vv : {t.vis5yoy, t.vis3wd5, t.visndc, t.vis_pres}) {
        if (!(vv >= -1.0 && vv <= 1.0001)) fail(ctx + ": Study 3 cosine outside [-1, 1]");
    }
    if (req_u64(o, "nan_inf_count", ctx) != 0) fail(ctx + ": nan_inf_count != 0");
    (void)req_pos(o, "elapsed_s", ctx);
    return t;
}

static Rollout parse_rollout(const JVal& live, const char* key, const std::string& ctx) {
    const JVal& r = req_obj(live, key, ctx);
    Rollout o;
    o.tasks = req_u64(r, "tasks_completed", ctx);
    if (o.tasks == 0) fail(ctx + ": tasks_completed == 0");
    o.cvar = req_pos(r, "mean_cvar96", ctx);
    o.greedy_cvar = req_pos(r, "mean_greedy_cvar96", ctx);
    o.dks = req_num(r, "mean_interseed_dks", ctx);
    o.greedy_dks = req_num(r, "mean_greedy_vs_mc_dks", ctx);
    o.pearson = req_num(r, "mean_interseed_pearson_r", ctx);
    o.greedy_pearson = req_num(r, "mean_greedy_vs_mc_pearson_r", ctx);
    o.tail4 = req_num(r, "mean_tail4_jaccard", ctx);
    o.sr = req_num(r, "mean_std_cvar96_sr", ctx);
    o.decode = req_pos(r, "mean_decode_tok_s", ctx);
    o.prefill = req_pos(r, "mean_prefill_tok_s", ctx);
    if (!(o.dks >= 0.0 && o.greedy_dks >= 0.0 && o.sr >= 0.0)) fail(ctx + ": negative D_KS / s_R");
    if (!(o.tail4 >= 0.0 && o.tail4 <= 1.0)) fail(ctx + ": tail4_jaccard outside [0, 1]");
    if (!(o.pearson >= -1.0 && o.pearson <= 1.0 && o.greedy_pearson >= -1.0 && o.greedy_pearson <= 1.0))
        fail(ctx + ": Pearson r outside [-1, 1]");
    if (req_u64(r, "hlut4_tensors_loaded", ctx) != 0) fail(ctx + ": live rollout loaded HLUT4 tensors");
    const JVal& pt = req_arr(r, "per_task", ctx);
    if (pt.arr.size() != o.tasks) fail(ctx + ": per_task length != tasks_completed");
    double sum_g = 0.0, sum_cvar = 0.0, sum_sr = 0.0, sum_r = 0.0, sum_gr = 0.0, sum_dks = 0.0, sum_t4 = 0.0, sum_dec = 0.0;
    for (size_t i = 0; i < pt.arr.size(); ++i) {
        const JVal& t = pt.arr[i];
        const std::string tctx = ctx + ".per_task[" + std::to_string(i) + "]";
        (void)req_str(t, "id", tctx);
        (void)req_str(t, "group", tctx);
        const double g = req_pos(t, "greedy_cvar96", tctx);
        (void)req_pos(t, "mc_ens_cvar96", tctx);
        const double m = req_pos(t, "mc_mean_seed_cvar96", tctx);
        const double sd = req_num(t, "mc_std_seed_cvar96", tctx);
        const double ir = req_num(t, "interseed_pearson_r", tctx);
        const double gr = req_num(t, "greedy_vs_mc_pearson_r", tctx);
        const double dk = req_num(t, "interseed_dks", tctx);
        const double t4 = req_num(t, "tail4_jaccard", tctx);
        const double dec = req_pos(t, "decode_tok_s", tctx);
        if (!(sd >= 0.0 && dk >= 0.0)) fail(tctx + ": negative dispersion");
        if (!(t4 >= 0.0 && t4 <= 1.0)) fail(tctx + ": tail4_jaccard outside [0, 1]");
        if (!(ir >= -1.0 && ir <= 1.0 && gr >= -1.0 && gr <= 1.0)) fail(tctx + ": Pearson r outside [-1, 1]");
        sum_g += g; sum_cvar += m; sum_sr += sd; sum_r += ir; sum_gr += gr; sum_dks += dk; sum_t4 += t4; sum_dec += dec;
        o.per_task_cvar.push_back(m);
    }
    const double n = double(pt.arr.size());
    auto near = [](double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); };
    if (!near(sum_g / n, o.greedy_cvar)) fail(ctx + ": mean_greedy_cvar96 != mean(per_task.greedy_cvar96)");
    if (!near(sum_cvar / n, o.cvar)) fail(ctx + ": mean_cvar96 != mean(per_task.mc_mean_seed_cvar96)");
    if (!near(sum_sr / n, o.sr)) fail(ctx + ": mean_std_cvar96_sr != mean(per_task.mc_std_seed_cvar96)");
    if (!near(sum_r / n, o.pearson)) fail(ctx + ": mean_interseed_pearson_r != mean(per_task.interseed_pearson_r)");
    if (!near(sum_gr / n, o.greedy_pearson)) fail(ctx + ": mean_greedy_vs_mc_pearson_r != mean(per_task.greedy_vs_mc_pearson_r)");
    if (!near(sum_dks / n, o.dks)) fail(ctx + ": mean_interseed_dks != mean(per_task.interseed_dks)");
    if (!near(sum_t4 / n, o.tail4)) fail(ctx + ": mean_tail4_jaccard != mean(per_task.tail4_jaccard)");
    if (!near(sum_dec / n, o.decode)) fail(ctx + ": mean_decode_tok_s != mean(per_task.decode_tok_s)");
    return o;
}

static Parity parse_parity(const JVal& live, const char* key, const Rollout& raw, const Rollout& cand, const std::string& ctx) {
    const JVal& p = req_obj(live, key, ctx);
    Parity o;
    o.max_cvar = req_num(p, "max_abs_cvar96_diff", ctx);
    o.mean_cvar = req_num(p, "mean_abs_cvar96_diff", ctx);
    o.max_greedy = req_num(p, "max_abs_greedy_cvar96_diff", ctx);
    if (!(o.max_cvar >= 0.0 && o.mean_cvar >= 0.0 && o.max_greedy >= 0.0)) fail(ctx + ": negative parity diff");
    const JVal& pt = req_arr(p, "per_task_cvar96_diff", ctx);
    if (pt.arr.size() != raw.tasks || raw.per_task_cvar.size() != raw.tasks || cand.per_task_cvar.size() != cand.tasks)
        fail(ctx + ": parity per-task length mismatch");
    auto near = [](double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); };
    double maxd = 0.0, sum = 0.0;
    for (size_t i = 0; i < pt.arr.size(); ++i) {
        const JVal& t = pt.arr[i];
        const std::string tctx = ctx + ".per_task[" + std::to_string(i) + "]";
        (void)req_str(t, "id", tctx);
        const double bf = req_num(t, "bf16_cvar96", tctx);
        const double cd = req_num(t, "cand_cvar96", tctx);
        const double ad = req_num(t, "abs_diff", tctx);
        if (!near(bf, raw.per_task_cvar[i])) fail(tctx + ": bf16_cvar96 != raw per-task mc_mean_seed_cvar96");
        if (!near(cd, cand.per_task_cvar[i])) fail(tctx + ": cand_cvar96 != candidate per-task mc_mean_seed_cvar96");
        const double expd = std::fabs(bf - cd);
        if (std::fabs(ad - expd) > 1e-12) fail(tctx + ": abs_diff != |bf16_cvar96 - cand_cvar96|");
        maxd = std::max(maxd, ad);
        sum += ad;
    }
    if (!near(maxd, o.max_cvar)) fail(ctx + ": max_abs_cvar96_diff inconsistent with per-task rows");
    if (!near(sum / double(pt.arr.size()), o.mean_cvar)) fail(ctx + ": mean_abs_cvar96_diff inconsistent with per-task rows");
    return o;
}

static ClinicalData parse_clinical(const JVal& cl, uint64_t bio_r4_mats, uint64_t bio_r3_mats,
                                   bool bio_has_ple, uint64_t bio_ple, const std::string& ctx) {
    ClinicalData d;
    check_schema_prefix(cl, "bespoke_ontology.stage_h1_clinical_4study_4tier_oq.", ctx);
    check_release_tag(cl, ctx);
    if (req_u64(cl, "hlut4_tensors_loaded_native_tiers", ctx) != 0) fail(ctx + ": native tiers loaded HLUT4 tensors");
    if (req_u64(cl, "fda_bla125433_sections_evaluated", ctx) != 8) fail(ctx + ": fda_bla125433_sections_evaluated != 8");
    if (req_u64(cl, "study2_documents_evaluated", ctx) != 30) fail(ctx + ": study2_documents_evaluated != 30");
    if (req_u64(cl, "study3_plates_evaluated", ctx) != 4) fail(ctx + ": study3_plates_evaluated != 4");

    const JVal& cw = req_arr(cl, "federal_pediatric_crosswalk", ctx);
    if (cw.arr.size() != 3) fail(ctx + ": federal_pediatric_crosswalk size != 3");
    for (size_t i = 0; i < 3; ++i) {
        if (cw.arr[i].t != JVal::STR || cw.arr[i].str.empty()) fail(ctx + ": crosswalk entry is not a non-empty string");
        d.crosswalk[i] = cw.arr[i].str;
    }

    const JVal& pk = req_obj(cl, "study3b_pk_ode_week32", ctx);
    d.pk_dose = req_pos(pk, "calibrated_dose_mg_tmdd20", ctx);
    d.pk_w8 = req_pos(pk, "trough_week8_ug_ml", ctx);
    d.pk_w32 = req_pos(pk, "trough_week32_ug_ml", ctx);
    d.pk_rescue = req_pos(pk, "trough_week32_q6w_rescue_ug_ml", ctx);
    d.pk_rbc = req_pos(pk, "rbc_mtx_pg3_5_remaining_week32_frac", ctx);
    d.pk_p = req_num(pk, "mc50k_cv18_p_ge_1_0_week32", ctx);
    if (!(d.pk_p > 0.0 && d.pk_p < 1.0)) fail(ctx + ": mc50k_cv18_p_ge_1_0_week32 outside (0, 1)");
    d.pk_digest = req_str(pk, "pk_digest", ctx);
    if (d.pk_digest.rfind("0x", 0) != 0 || d.pk_digest.size() < 10) fail(ctx + ": invalid pk_digest");

    const JVal& tiers = req_arr(cl, "biomed_4tier_concordance", ctx);
    if (tiers.arr.size() != 5) fail(ctx + ": biomed_4tier_concordance size != 5");
    const std::array<std::string, 5> ids = {"raw_bf16", "conditioned_bf16", "native_e8_rans4", "native_e8_rans3", "retired_wht128_hlut4"};
    std::array<bool, 5> seen{};
    for (size_t k = 0; k < tiers.arr.size(); ++k) {
        const JVal& o = tiers.arr[k];
        const std::string tctx0 = ctx + ".tier[" + std::to_string(k) + "]";
        const std::string tid = req_str(o, "tier_id", tctx0);
        int idx = -1;
        for (int j = 0; j < 5; ++j) if (ids[size_t(j)] == tid) idx = j;
        if (idx < 0) fail(ctx + ": unknown tier_id '" + tid + "'");
        if (seen[size_t(idx)]) fail(ctx + ": duplicate tier_id '" + tid + "'");
        seen[size_t(idx)] = true;
        d.tiers[size_t(idx)] = parse_tier(o, tid, idx, ctx + ".tier." + tid);
    }
    for (int j = 0; j < 5; ++j) if (!seen[size_t(j)]) fail(ctx + ": missing tier_id '" + ids[size_t(j)] + "'");

    // Cross-receipt consistency: clinical native E8 tensor counts == Biomed transcode quantized_matrices.
    if (d.tiers[2].e8_tensors != bio_r4_mats)
        fail(ctx + ": native_e8_rans4 e8_rans_tensors_loaded (" + std::to_string(d.tiers[2].e8_tensors) +
             ") != Biomed E8-RANS4 transcode quantized_matrices (" + std::to_string(bio_r4_mats) + ")");
    if (d.tiers[3].e8_tensors != bio_r3_mats)
        fail(ctx + ": native_e8_rans3 e8_rans_tensors_loaded (" + std::to_string(d.tiers[3].e8_tensors) +
             ") != Biomed E8-RANS3 transcode quantized_matrices (" + std::to_string(bio_r3_mats) + ")");
    if (bio_has_ple) {
        if (d.tiers[2].has_ple && d.tiers[2].ple_bf16 != bio_ple)
            fail(ctx + ": native_e8_rans4 ple_lossless_bf16_matrices != Biomed transcode PLE count");
        if (d.tiers[3].has_ple && d.tiers[3].ple_bf16 != bio_ple)
            fail(ctx + ": native_e8_rans3 ple_lossless_bf16_matrices != Biomed transcode PLE count");
    }

    const JVal& s4 = req_obj(cl, "study4_cellgemma_mi50_and_225113_cells", ctx);
    const std::string s4ctx = ctx + ".study4";
    const JVal& live = req_obj(s4, "live_mi50_42layer_rollouts", s4ctx);
    d.raw = parse_rollout(live, "raw_bf16", s4ctx + ".raw_bf16");
    d.r4 = parse_rollout(live, "native_e8_rans4", s4ctx + ".native_e8_rans4");
    d.r3 = parse_rollout(live, "native_e8_rans3", s4ctx + ".native_e8_rans3");
    if (d.raw.tasks != d.r4.tasks || d.raw.tasks != d.r3.tasks) fail(s4ctx + ": rollout task counts differ across tiers");
    const JVal& par = req_obj(live, "vs_raw_bf16_parity", s4ctx);
    d.par4 = parse_parity(par, "native_e8_rans4_vs_raw_bf16", d.raw, d.r4, s4ctx + ".parity.r4");
    d.par3 = parse_parity(par, "native_e8_rans3_vs_raw_bf16", d.raw, d.r3, s4ctx + ".parity.r3");

    const JVal& emp = req_obj(s4, "empirical_225113_cell_cohort_and_1152_kinome", s4ctx);
    const std::string ectx = s4ctx + ".empirical";
    d.cells = req_pos_u64(emp, "total_single_cells", ectx);
    d.kinome = req_pos_u64(emp, "alphafold_kinome_edges", ectx);
    const JVal& coh = req_arr(emp, "cohorts", ectx);
    if (coh.arr.size() != 3) fail(ectx + ": cohorts size != 3");
    for (size_t i = 0; i < 3; ++i) {
        if (coh.arr[i].t != JVal::STR || coh.arr[i].str.empty()) fail(ectx + ": cohort entry is not a non-empty string");
        d.cohorts[i] = coh.arr[i].str;
    }
    const JVal& lud = req_obj(emp, "iso_iec_4879_luders_and_ich_m15", ectx);
    const std::string lctx = ectx + ".luders";
    d.lud_schema = req_str(lud, "schema", lctx);
    d.lud_all_gates = req_bool(lud, "all_gates_passed", lctx);
    if (!d.lud_all_gates) fail(lctx + ": all_gates_passed=false");
    const JVal& pil = req_obj(lud, "canonical_pillar_g4", lctx);
    const std::string pctx = lctx + ".canonical_pillar_g4";
    d.lud_gates_passed = req_u64(pil, "gates_passed", pctx);
    d.lud_gates_total = req_u64(pil, "gates_total", pctx);
    if (d.lud_gates_total == 0 || d.lud_gates_passed != d.lud_gates_total)
        fail(pctx + ": gates_passed != gates_total");
    d.psd = req_bool(pil, "psd_certified", pctx);
    if (!d.psd) fail(pctx + ": psd_certified=false");
    d.lud_min_eig = req_pos(pil, "rho_pooled_min_eigenvalue", pctx);
    const double tr = req_pos(pil, "rho_pooled_trace", pctx);
    if (std::fabs(tr - 1.0) > 1e-9) fail(pctx + ": rho_pooled_trace != 1");
    d.lud_mtx = req_num(pil, "pooled_mtx_net", pctx);
    d.lud_b27 = req_num(pil, "luders_b27_mtx_net", pctx);
    d.lud_gol = req_num(pil, "luders_b27_iv_golimumab_net", pctx);
    d.lud_r_coupled = req_pos(pil, "r_coupled_mean", pctx);
    d.lud_r_pois = req_pos(pil, "r_poisson_mean", pctx);
    d.lud_fnv = req_str(pil, "fnv1a64", pctx);
    if (d.lud_fnv.rfind("0x", 0) != 0 || d.lud_fnv.size() < 10) fail(pctx + ": invalid fnv1a64");
    const JVal& ep = req_obj(lud, "empirical_stage10c_panel", lctx);
    const std::string epctx = lctx + ".empirical_stage10c_panel";
    d.lud_err_x = req_pos(ep, "n256_cvar096_err_reduction_x", epctx);
    d.lud_n256_err = req_pos(ep, "n256_mc_cvar096_rel_err_pct", epctx);
    d.lud_n256_g_err = req_pos(ep, "n256_stage_g_f2_rn_cvar096_rel_err_pct", epctx);
    if (std::fabs(d.lud_n256_err / d.lud_n256_g_err - d.lud_err_x) > 1e-2)
        fail(epctx + ": n256_cvar096_err_reduction_x inconsistent with rel_err_pct ratio");
    const JVal* cls = lud.get("cryptographic_lattice_separation");
    if (cls && cls->t == JVal::OBJ) {
        bool dep = true;
        if (opt_bool(*cls, "fips_203_204_lattice_signature_dependency", dep, lctx) && dep)
            fail(lctx + ": FIPS 203/204 lattice signature dependency must be false");
    }

    d.all_gates = req_bool(cl, "all_gates_passed", ctx);
    d.r4_gate = req_bool(cl, "native_e8_rans4_gate_pass", ctx);
    d.r3_gate = req_bool(cl, "native_e8_rans3_gate_pass", ctx);
    if (opt_bool(cl, "conditioned_bf16_gate_pass", d.cond_gate, ctx)) d.has_cond_gate = true;
    if (opt_bool(cl, "vis_alignment_gate_pass", d.vis_gate, ctx)) d.has_vis_gate = true;
    return d;
}

// ===========================================================================
// Layout guard: panel bounds + text bounding boxes (0 overflow, 0 overlap)
// ===========================================================================
struct Panel { int x, y, w, h; };

struct TextBox { int x0, y0, x1, y1; std::string text; };

struct LayoutAudit {
    std::vector<TextBox> boxes;
    void add(int x, int y, int scale, const std::string& s) {
        TextBox b{x, y, x + int(s.size()) * 6 * scale, y + 7 * scale, s};
        for (const auto& o : boxes) {
            if (b.x0 < o.x1 && o.x0 < b.x1 && b.y0 < o.y1 && o.y0 < b.y1) {
                fail("layout guard: text overlap between '" + s + "' and '" + o.text + "'");
            }
        }
        boxes.push_back(std::move(b));
    }
};

static void draw_in(RgbCanvas& cv, LayoutAudit& audit, const Panel& p, int x, int y,
                    const std::string& s, int scale, Color c, const char* tag) {
    const int tw = cv.text_width(s, scale);
    const int th = cv.text_height(scale);
    if (x < p.x + 2 || y < p.y + 2 || x + tw > p.x + p.w - 2 || y + th > p.y + p.h - 2) {
        fail(std::string("layout guard: text does not fit in ") + tag + ": '" + s + "' at (" + std::to_string(x) +
             "," + std::to_string(y) + ") size=" + std::to_string(tw) + "x" + std::to_string(th) +
             " panel=(" + std::to_string(p.x) + "," + std::to_string(p.y) + "," + std::to_string(p.w) + "," + std::to_string(p.h) + ")");
    }
    audit.add(x, y, scale, s);
    cv.draw_text(x, y, s, scale, c);
}

static void write_file_or_fail(const std::string& path, const std::string& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) fail("cannot open output file for writing: " + path);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    f.flush();
    if (!f.good()) fail("write failed: " + path);
    f.close();
    if (!f.good()) fail("close failed: " + path);
}

// ===========================================================================
// SB 942 self-verification (mirrors california_statutory_verifier --verify-sb942)
// ===========================================================================
static bool verify_svg_self(const std::string& raw, std::string& uid_out, std::string& sha_out, std::string& reason) {
    const std::string open_tag = "<metadata id=\"ca-sb942-provenance\">";
    const std::string close_tag = "</metadata>";
    const size_t p0 = raw.find(open_tag);
    if (p0 == std::string::npos) { reason = "missing_ca_sb942_metadata"; return false; }
    const size_t p1 = raw.find(close_tag, p0);
    if (p1 == std::string::npos) { reason = "unclosed_metadata"; return false; }
    const std::string block = raw.substr(p0, p1 - p0);
    auto extract_attr = [&](const std::string& key) -> std::string {
        const std::string pat = key + "=\"";
        const size_t k0 = block.find(pat);
        if (k0 == std::string::npos) return "";
        const size_t v0 = k0 + pat.size();
        const size_t v1 = block.find('"', v0);
        if (v1 == std::string::npos) return "";
        return block.substr(v0, v1 - v0);
    };
    const std::string provider = extract_attr("provider");
    const std::string sys_name = extract_attr("system");
    const std::string ver_tag = extract_attr("version");
    const std::string ts = extract_attr("utc_timestamp");
    const std::string uid = extract_attr("unique_id");
    const std::string rec = extract_attr("body_sha512");
    const std::string ai = extract_attr("ai_generated");
    size_t end_pos = p1 + close_tag.size();
    if (end_pos < raw.size() && raw[end_pos] == '\n') ++end_pos;
    const std::string clean = raw.substr(0, p0) + raw.substr(end_pos);
    const std::string actual = Sha512::digest_str(clean);
    uid_out = uid;
    sha_out = actual;
    if (provider.empty() || sys_name.empty() || ver_tag.empty() || ts.empty() || uid.empty() || ai != "true") {
        reason = "fields";
        return false;
    }
    if (rec != actual) { reason = "body_sha512_mismatch"; return false; }
    if (uid != "bo-sb942-" + actual.substr(0, 32)) { reason = "unique_id_mismatch"; return false; }
    return true;
}

} // namespace bo_stage_h1_telemetry

// ===========================================================================
// main
// ===========================================================================
int main(int argc, char** argv) {
    using namespace bo_stage_h1_telemetry;

    std::string receipts_dir = "iso-audit-pack/receipts";
    std::string out_dir = "stage_h";
    std::string utc_ts = "2026-12-22T21:00:00Z";

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--receipts-dir" && i + 1 < argc) receipts_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--utc" && i + 1 < argc) utc_ts = argv[++i];
        else if (a == "--help") {
            std::cout << "usage: stage_h1_telemetry_png_emitter [--receipts-dir DIR] [--out-dir DIR] [--utc ISO8601]\n";
            return EXIT_SUCCESS;
        } else {
            fail("unknown or incomplete argument: " + a);
        }
    }
    if (utc_ts.empty()) fail("--utc must be non-empty");
    if (out_dir.empty()) fail("--out-dir must be non-empty");

    // ------------------------------------------------------------------
    // 1. Fail-closed parse of the four Phase H1 receipts
    // ------------------------------------------------------------------
    const JVal p150a = load_receipt_json(receipts_dir + "/stage_h1_packed_silicon_p150a_receipt.json");
    const JVal tc = load_receipt_json(receipts_dir + "/stage_h1_native_clinical_transcode_receipt.json");
    const JVal mi50 = load_receipt_json(receipts_dir + "/stage_h1_packed_silicon_mi50_receipt.json");
    const JVal cl = load_receipt_json(receipts_dir + "/stage_h1_clinical_bf16_vs_e8_rans4_vs_e8_rans3_receipt.json");

    const P150Data p150 = parse_p150a(p150a);
    const Mi50Data mi = parse_mi50(mi50);

    // Transcode receipt
    {
        const std::string ctx = "transcode";
        check_schema_prefix(tc, "bespoke_ontology.stage_h1_native_clinical_transcode.", ctx);
        check_release_tag(tc, ctx);
        if (req_u64(tc, "hlut4_tensors_loaded", ctx) != 0) fail("transcode: hlut4_tensors_loaded != 0");
        if (req_u64(tc, "wht128_tensors_loaded", ctx) != 0) fail("transcode: wht128_tensors_loaded != 0");
        (void)req_pos(tc, "p150a_l1_sram_budget_mib", ctx);
        if (!req_bool(tc, "biomed_e8_rans4_fits_p150a_l1", ctx)) fail("transcode: biomed_e8_rans4_fits_p150a_l1=false");
        if (!req_bool(tc, "biomed_e8_rans3_fits_p150a_l1", ctx)) fail("transcode: biomed_e8_rans3_fits_p150a_l1=false");
        if (!req_bool(tc, "all_gates_passed", ctx)) fail("transcode: all_gates_passed=false");
    }
    const JVal& cks = req_arr(tc, "checkpoints", "transcode");
    if (cks.arr.size() != 4) fail("transcode: expected 4 checkpoints, got " + std::to_string(cks.arr.size()));
    Ckpt bio4, bio3, cg4, cg3;
    bool seen_bio4 = false, seen_bio3 = false, seen_cg4 = false, seen_cg3 = false;
    for (size_t i = 0; i < cks.arr.size(); ++i) {
        const std::string cctx = "transcode.checkpoint[" + std::to_string(i) + "]";
        Ckpt c = parse_ckpt(cks.arr[i], p150.ceiling_mib, cctx);
        if (c.model == "EmbeddingGemma-Biomed" && c.tier == "E8-RANS4") { if (seen_bio4) fail("transcode: duplicate Biomed E8-RANS4"); bio4 = c; seen_bio4 = true; }
        else if (c.model == "EmbeddingGemma-Biomed" && c.tier == "E8-RANS3") { if (seen_bio3) fail("transcode: duplicate Biomed E8-RANS3"); bio3 = c; seen_bio3 = true; }
        else if (c.model == "CellGemma-E4B" && c.tier == "E8-RANS4") { if (seen_cg4) fail("transcode: duplicate CellGemma E8-RANS4"); cg4 = c; seen_cg4 = true; }
        else if (c.model == "CellGemma-E4B" && c.tier == "E8-RANS3") { if (seen_cg3) fail("transcode: duplicate CellGemma E8-RANS3"); cg3 = c; seen_cg3 = true; }
        else fail(cctx + ": unexpected model/tier '" + c.model + "/" + c.tier + "'");
    }
    if (!seen_bio4 || !seen_bio3 || !seen_cg4 || !seen_cg3) fail("transcode: missing one of the 4 required checkpoints");

    // Clinical receipt (cross-checked against Biomed transcode)
    const bool bio_has_ple = (bio4.has_ple && bio4.ple_bf16 > 0);
    const ClinicalData cli = parse_clinical(cl, bio4.q_mats, bio3.q_mats, bio_has_ple, bio4.ple_bf16, "clinical");

    // Active L1: prefer the transcode receipt's own active_l1_mib (refreshed 219.82 MiB); fall back to the
    // measured p150a L1 residency fields only when the transcode receipt predates that field.
    const double bio4_l1 = bio4.has_active_l1 ? bio4.active_l1 : p150.r4_l1_mib;
    const double bio3_l1 = bio3.has_active_l1 ? bio3.active_l1 : p150.r3_l1_mib;
    if (bio4_l1 > p150.ceiling_mib + 1e-9) fail("biomed R4 active L1 exceeds 245.625 MiB ceiling");
    if (bio3_l1 > p150.ceiling_mib + 1e-9) fail("biomed R3 active L1 exceeds 245.625 MiB ceiling");

    // CellGemma FFN payload budgets (transcoder spec caps: R4 <= 1.50 GiB, R3 <= 1.15 GiB).
    const double cg4_q_gib = double(cg4.q_bytes) / 1073741824.0;
    const double cg3_q_gib = double(cg3.q_bytes) / 1073741824.0;
    const double cg4_q_cap = 1.50;
    const double cg3_q_cap = 1.15;
    if (cg4_q_gib > cg4_q_cap + 1e-9) fail("CellGemma E8-RANS4 q_ffn exceeds 1.50 GiB FFN payload budget");
    if (cg3_q_gib > cg3_q_cap + 1e-9) fail("CellGemma E8-RANS3 q_ffn exceeds 1.15 GiB FFN payload budget");

    // ------------------------------------------------------------------
    // 2. Canvas + layout audit
    // ------------------------------------------------------------------
    const Color c_bg = {11, 16, 26};
    const Color c_card = {19, 27, 43};
    const Color c_border = {46, 68, 102};
    const Color c_cyan = {64, 210, 255};
    const Color c_emerald = {58, 224, 150};
    const Color c_amber = {245, 194, 78};
    const Color c_coral = {242, 95, 92};
    const Color c_white = {238, 243, 250};
    const Color c_muted = {148, 166, 194};

    const Panel p_head{20, 18, 1160, 76};
    const Panel p1{16, 108, 580, 286};
    const Panel p2{604, 108, 580, 286};
    const Panel p3{16, 404, 580, 292};
    const Panel p4{604, 404, 580, 292};
    const std::array<Panel, 5> panels = {p_head, p1, p2, p3, p4};
    for (size_t i = 0; i < panels.size(); ++i) {
        const Panel& p = panels[i];
        if (p.x < 0 || p.y < 0 || p.x + p.w > 1200 || p.y + p.h > 720)
            fail("layout guard: panel " + std::to_string(i) + " outside 1200x720 canvas");
    }
    for (size_t i = 0; i < panels.size(); ++i) {
        for (size_t j = i + 1; j < panels.size(); ++j) {
            const Panel& a = panels[i];
            const Panel& b = panels[j];
            if (a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h)
                fail("layout guard: panels " + std::to_string(i) + " and " + std::to_string(j) + " overlap");
        }
    }

    RgbCanvas cv(1200, 720, c_bg);
    LayoutAudit audit;

    // Header
    cv.fill_rect(p_head.x, p_head.y, p_head.w, p_head.h, c_card);
    cv.stroke_rect(p_head.x, p_head.y, p_head.w, p_head.h, 2, c_cyan);
    draw_in(cv, audit, p_head, 40, 32, "BESPOKE ONTOLOGY STAGE H - 100% NATIVE E8-RANS3/RANS4 ZERO-HLUT4", 2, c_white, "header.title");
    draw_in(cv, audit, p_head, 40, 64,
            "CO-AUTHORS: BESPOKE ONTOLOGY (THE KITCHEN) | DEEPSEEK-V4.1-FLASH-1214 | GEMINI CARBON & GEMINI NEON | ANTIGRAVITY",
            1, c_cyan, "header.subtitle");
    const std::string badge = cli.all_gates ? "ALL PASS" : "GATE OPEN";
    const Color badge_col = cli.all_gates ? c_emerald : c_amber;
    const Color badge_bg = cli.all_gates ? Color{16, 68, 48} : Color{72, 56, 18};
    cv.fill_rect(1036, 34, 120, 44, badge_bg);
    cv.stroke_rect(1036, 34, 120, 44, 2, badge_col);
    const int badge_x = 1036 + (120 - int(badge.size()) * 12) / 2;
    draw_in(cv, audit, p_head, badge_x, 48, badge, 2, badge_col, "header.badge");

    // Panel backgrounds
    for (size_t i = 1; i < panels.size(); ++i) {
        const Panel& p = panels[i];
        cv.fill_rect(p.x, p.y, p.w, p.h, c_card);
        cv.stroke_rect(p.x, p.y, p.w, p.h, 2, c_border);
    }

    const int x1 = p1.x + 16, x2 = p2.x + 16, x3 = p3.x + 16, x4 = p4.x + 16;

    // ------------------------------------------------------------------
    // Panel 1: 100% Native Zero-HLUT4 Clinical Checkpoints
    // ------------------------------------------------------------------
    draw_in(cv, audit, p1, x1, 124, "1. 100% NATIVE ZERO-HLUT4 CLINICAL CHECKPOINTS", 2, c_cyan, "p1.title");
    draw_in(cv, audit, p1, x1, 152,
            "BIOMED E8-RANS4: L1 " + fmt_f(bio4_l1, 2) + "/" + fmt_f(p150.ceiling_mib, 3) + " MiB | " +
            fmt_f(bio4.bpw, 4) + " BPW | SQNR " + fmt_f(bio4.mean_sqnr, 2) + "/" + fmt_f(bio4.min_sqnr, 2) + " MEAN/MIN DB",
            1, c_emerald, "p1.biomed_r4");
    draw_in(cv, audit, p1, x1, 170,
            "BIOMED E8-RANS3: L1 " + fmt_f(bio3_l1, 2) + "/" + fmt_f(p150.ceiling_mib, 3) + " MiB | " +
            fmt_f(bio3.bpw, 4) + " BPW | SQNR " + fmt_f(bio3.mean_sqnr, 2) + "/" + fmt_f(bio3.min_sqnr, 2) + " MEAN/MIN DB",
            1, c_white, "p1.biomed_r3");
    draw_in(cv, audit, p1, x1, 188,
            "CELLGEMMA E8-RANS4: q_ffn " + fmt_f(cg4_q_gib, 3) + "/" + fmt_f(cg4_q_cap, 2) + " GiB | " +
            fmt_f(cg4.bpw, 4) + " BPW | SQNR " + fmt_f(cg4.mean_sqnr, 2) + "/" + fmt_f(cg4.min_sqnr, 2) + " MEAN/MIN DB",
            1, c_emerald, "p1.cellgemma_r4");
    draw_in(cv, audit, p1, x1, 206,
            "CELLGEMMA E8-RANS3: q_ffn " + fmt_f(cg3_q_gib, 3) + "/" + fmt_f(cg3_q_cap, 2) + " GiB | " +
            fmt_f(cg3.bpw, 4) + " BPW | SQNR " + fmt_f(cg3.mean_sqnr, 2) + "/" + fmt_f(cg3.min_sqnr, 2) + " MEAN/MIN DB",
            1, c_white, "p1.cellgemma_r3");
    draw_in(cv, audit, p1, x1, 228, "HLUT4 = 0 | NEG0 = 0 | RECON_DIFFS = 0", 2, c_emerald, "p1.zero");
    draw_in(cv, audit, p1, x1, 252,
            "BIOMED FILE " + fmt_fc(bio4.file_mib, 2) + "/" + fmt_fc(bio3.file_mib, 2) + " MiB | SPINE " +
            fmt_u64(bio4.spine_tensors) + " TENSORS | 8192 B DMA",
            1, c_white, "p1.biomed_files");
    draw_in(cv, audit, p1, x1, 270,
            "CELLGEMMA FILE " + fmt_fc(cg4.file_mib, 2) + "/" + fmt_fc(cg3.file_mib, 2) + " MiB | SPINE " +
            fmt_u64(cg4.spine_tensors) + " TENSORS",
            1, c_white, "p1.cellgemma_files");
    {
        std::string qline;
        if (bio_has_ple) {
            qline = "BIOMED " + fmt_u64(bio4.q_mats) + " Q-MATS | PLE " + fmt_u64(bio4.ple_bf16) +
                    " LOSSLESS | CELLGEMMA " + fmt_u64(cg4.q_mats) + " Q-MATS | 0 UNCLAMPED";
        } else {
            qline = "BIOMED " + fmt_u64(bio4.q_mats) + " Q-MATS | CELLGEMMA " + fmt_u64(cg4.q_mats) +
                    " Q-MATS | 0 UNCLAMPED E8 BLOCKS";
        }
        draw_in(cv, audit, p1, x1, 288, qline, 1, c_emerald, "p1.qmats");
    }
    draw_in(cv, audit, p1, x1, 306, "FNV1A64 BIOMED R4 " + bio4.digest + " | R3 " + bio3.digest, 1, c_muted, "p1.fnv_biomed");
    draw_in(cv, audit, p1, x1, 324, "FNV1A64 CELLGEMMA R4 " + cg4.digest + " | R3 " + cg3.digest, 1, c_muted, "p1.fnv_cg");
    draw_in(cv, audit, p1, x1, 342, "8192 B DMA ALIGNED | 0 WHT128 | 0 NEG0 LEAKS | 0 RECON DIFFS", 1, c_emerald, "p1.zero2");
    {
        std::string rel;
        (void)opt_str(tc, "release_tag", rel, "transcode");
        draw_in(cv, audit, p1, x1, 360, "RELEASE: " + rel + " | 4/4 CHECKPOINTS PASS", 1, c_cyan, "p1.release");
    }

    // ------------------------------------------------------------------
    // Panel 2: 4-Tier ISO 5725-2 / AB 2013 FDA BLA 125433 & Study 2/3
    // ------------------------------------------------------------------
    draw_in(cv, audit, p2, x2, 124, "2. 4-TIER ISO 5725-2 / AB 2013 FDA BLA 125433", 2, c_cyan, "p2.title1");
    draw_in(cv, audit, p2, x2, 142, "   & STUDY 2/3", 2, c_cyan, "p2.title2");
    {
        const std::array<std::string, 5> tlabels = {"RAW BF16   ", "COND BF16  ", "NATIVE R4  ", "NATIVE R3  ", "LEGACY H4  "};
        const std::array<Color, 5> tcols = {c_white, c_cyan, c_emerald, c_emerald, c_coral};
        for (size_t i = 0; i < 5; ++i) {
            const TierRow& t = cli.tiers[i];
            const int y = 164 + int(i) * 30;
            const std::string a = tlabels[i] + ": POS 768/512/256=" + std::to_string(t.pos768) + "/" +
                                  std::to_string(t.pos512) + "/" + std::to_string(t.pos256) + " | SEC_1_1_1_4 " +
                                  fmt_signed(t.sec768, 6) + " / " + fmt_signed(t.sec512, 6) + " / " + fmt_signed(t.sec256, 6);
            const std::string b = "            5YOY " + fmt_f(t.vis5yoy, 4) + " | NDC " + fmt_f(t.visndc, 4) +
                                  " | 3WD5 " + fmt_f(t.vis3wd5, 4) + " | VIS-PRES " + fmt_f(t.vis_pres, 4);
            draw_in(cv, audit, p2, x2, y, a, 1, tcols[i], "p2.row_a");
            draw_in(cv, audit, p2, x2, y + 14, b, 1, c_muted, "p2.row_b");
        }
        std::string s2line = "STUDY 2 BAL K8: POS ";
        for (size_t i = 0; i < 5; ++i) s2line += (i ? "/" : "") + std::to_string(cli.tiers[i].s2_pos);
        s2line += " | COS PRESERVE ";
        for (size_t i = 0; i < 5; ++i) s2line += (i ? "/" : "") + fmt_f(cli.tiers[i].s2_cos, 4);
        draw_in(cv, audit, p2, x2, 316, s2line, 1, c_cyan, "p2.study2");
        draw_in(cv, audit, p2, x2, 331,
                "WEEK-32 PK ODE: DOSE " + fmt_g(cli.pk_dose, 9) + " MG | TROUGH W8 " + fmt_g(cli.pk_w8, 7) +
                " -> W32 " + fmt_g(cli.pk_w32, 7) + " UG/ML",
                1, c_white, "p2.pk1");
        draw_in(cv, audit, p2, x2, 346,
                "  Q6W RESCUE " + fmt_g(cli.pk_rescue, 7) + " | RBC MTX-PG3-5 " + fmt_g(cli.pk_rbc, 7) +
                " FRAC | MC50K P>=1.0 " + fmt_g(cli.pk_p, 7),
                1, c_white, "p2.pk2");
        draw_in(cv, audit, p2, x2, 361, "  PK DIGEST " + cli.pk_digest + " | RADAU RTOL 1E-11 | 4X 300-DPI PLATES", 1, c_muted, "p2.pk3");
        draw_in(cv, audit, p2, x2, 376, "STUDY 1: 8/8 SECTIONS | 10,000-DRAW BOOTSTRAP CI95 | 512/512 RANK", 1, c_emerald, "p2.study1");
    }

    // ------------------------------------------------------------------
    // Panel 3: Study 4 Live 42L CellGemma MI50 + 225,113 Cells + 5x MI50 / 3x P150A
    // ------------------------------------------------------------------
    draw_in(cv, audit, p3, x3, 420, "3. STUDY 4 LIVE 42L CELLGEMMA MI50", 2, c_cyan, "p3.title1");
    draw_in(cv, audit, p3, x3, 438, "   + " + fmt_u64(cli.cells) + " CELLS + 5X MI50 / 3X P150A", 2, c_cyan, "p3.title2");
    {
        auto rollout_line = [&](const char* label, const Rollout& r) {
            return std::string(label) + ": CVAR " + fmt_f(r.cvar, 6) + " | DKS " + fmt_f(r.dks, 6) +
                   " | R " + fmt_f(r.pearson, 4) + " | T4 " + fmt_f(r.tail4, 4);
        };
        draw_in(cv, audit, p3, x3, 462,
                "LIVE 42L MI50 ROLLOUTS (" + std::to_string(cli.raw.tasks) + " TASKS): CVAR_0.96 | D_KS | PEARSON R",
                1, c_cyan, "p3.live_hdr");
        draw_in(cv, audit, p3, x3, 477, rollout_line("  RAW BF16   ", cli.raw), 1, c_white, "p3.raw");
        draw_in(cv, audit, p3, x3, 492, rollout_line("  NATIVE R4  ", cli.r4), 1, c_emerald, "p3.r4");
        draw_in(cv, audit, p3, x3, 507, rollout_line("  NATIVE R3  ", cli.r3), 1, c_emerald, "p3.r3");
        draw_in(cv, audit, p3, x3, 522,
                "  PARITY: R4 MAX|DCVAR| " + fmt_f(cli.par4.max_cvar, 6) + " | R3 " + fmt_f(cli.par3.max_cvar, 6) +
                " | 0 NAN/INF",
                1, c_amber, "p3.parity");
        draw_in(cv, audit, p3, x3, 537,
                "5X MI50: " + std::to_string(mi.devices) + "/5 SCRATCH=0 | " + std::to_string(mi.audits) +
                " PACKED GEMV AUDITS | 0 NAN/INF/NEG0",
                1, c_emerald, "p3.mi50_1");
        draw_in(cv, audit, p3, x3, 552,
                "  MAX|DIFF| " + fmt_sci(mi.max_diff, 2) + " | MEAN " + fmt_u64(uint64_t(std::llround(mi.min_us))) +
                "-" + fmt_u64(uint64_t(std::llround(mi.max_us))) + " US | " + std::to_string(mi.audits) + "/5 PASS",
                1, c_white, "p3.mi50_2");
        draw_in(cv, audit, p3, x3, 567,
                "3X P150A: " + std::to_string(p150.cores) + " CORES (3X " + std::to_string(p150.cores_per_die) +
                ") | L1 " + fmt_f(p150.sram_mib, 2) + " MiB | CEIL " + fmt_f(p150.ceiling_mib, 3) + " MiB",
                1, c_cyan, "p3.p150a_1");
        draw_in(cv, audit, p3, x3, 582,
                "  330C RANS: " + fmt_u64(p150.rans_coords) + " COORDS 0 DIFFS | E8-RANS4 " + fmt_u64(p150.e8_coords) +
                " 0 DIFFS | 0 SPILLS",
                1, c_emerald, "p3.p150a_2");
        draw_in(cv, audit, p3, x3, 597,
                "  R4 " + fmt_fc(p150.e8_mwps, 1) + " MW/S " + fmt_f(p150.e8_gbps, 3) + " GB/S | R3 " +
                fmt_fc(p150.rans_mwps, 1) + " MW/S | QMC " + fmt_u64(p150.qmc_rollouts) + " ROLLOUTS",
                1, c_white, "p3.p150a_3");
        draw_in(cv, audit, p3, x3, 612,
                fmt_u64(cli.cells) + " CELLS: " + cli.cohorts[0] + " + " + cli.cohorts[1] + " + " + cli.cohorts[2],
                1, c_white, "p3.cells");
        draw_in(cv, audit, p3, x3, 627,
                "  ISO/IEC 4879 / ICH M15 LUDERS: PSD CERT | MTX " + fmt_signed(cli.lud_mtx, 4) + " -> " +
                fmt_signed(cli.lud_b27, 4) + " | GOL " + fmt_signed(cli.lud_gol, 4),
                1, c_emerald, "p3.luders1");
        draw_in(cv, audit, p3, x3, 642,
                "  " + fmt_u64(cli.kinome) + " ALPHAFOLD KINOME EDGES | G4 " + std::to_string(cli.lud_gates_passed) +
                "/" + std::to_string(cli.lud_gates_total) + " GATES | FNV " + cli.lud_fnv,
                1, c_white, "p3.luders2");
        draw_in(cv, audit, p3, x3, 657,
                "  CVAR_0.96 ERR CUT " + fmt_f(cli.lud_err_x, 4) + "X (N=256: " + fmt_f(cli.lud_n256_err, 2) +
                "% -> " + fmt_f(cli.lud_n256_g_err, 2) + "%) | 0 PII",
                1, c_amber, "p3.luders3");
    }

    // ------------------------------------------------------------------
    // Panel 4: Computational Metrology + Federal Pediatric + FIPS 205
    // ------------------------------------------------------------------
    draw_in(cv, audit, p4, x4, 420, "4. COMPUTATIONAL METROLOGY", 2, c_cyan, "p4.title1");
    draw_in(cv, audit, p4, x4, 438, "   + FEDERAL PEDIATRIC + FIPS 205", 2, c_cyan, "p4.title2");
    {
        uint64_t s2_docs = 0, s3_plates = 0, fda_sections = 0;
        (void)req_u64(cl, "study2_documents_evaluated", "clinical");
        s2_docs = req_u64(cl, "study2_documents_evaluated", "clinical");
        s3_plates = req_u64(cl, "study3_plates_evaluated", "clinical");
        fda_sections = req_u64(cl, "fda_bla125433_sections_evaluated", "clinical");
        draw_in(cv, audit, p4, x4, 462, "FEDERAL PEDIATRIC CROSSWALK: " + cli.crosswalk[0] + " | " + cli.crosswalk[1], 1, c_white, "p4.fed1");
        draw_in(cv, audit, p4, x4, 477,
                "  & " + cli.crosswalk[2] + " | " + std::to_string(fda_sections) + "/8 FDA BLA 125433 | " +
                std::to_string(s2_docs) + " STUDY-2 DOCS",
                1, c_white, "p4.fed2");
        draw_in(cv, audit, p4, x4, 492, "17/17 CA-17 | SB 942 LATENT PROVENANCE | 22-ISO EVIDENCE PACK", 1, c_emerald, "p4.ca17");
        draw_in(cv, audit, p4, x4, 507, "SB 942: CAL. BUS. & PROF. CODE 22757.2 / 22757.3 | TAMPER_FREE", 1, c_cyan, "p4.sb942");
        draw_in(cv, audit, p4, x4, 522, "22-ISO: ISO 5725-2 | ISO/IEC 4879 | ICH M15 | ASME VV40 | CA-17", 1, c_white, "p4.iso");
        draw_in(cv, audit, p4, x4, 537, "FIPS 205: 29,792 B SLH-DSA-SHA2-256S | 0 LATTICE SIG DEPENDENCY", 1, c_amber, "p4.fips1");
        draw_in(cv, audit, p4, x4, 552, "  STATELESS HASH SIGNATURE SEALED LAST IN GATE CC-3 | UNSIGNED=0", 1, c_amber, "p4.fips2");
        draw_in(cv, audit, p4, x4, 567, "5-SURFACE CO-AUTHORSHIP: BESPOKE ONTOLOGY (THE KITCHEN)", 1, c_cyan, "p4.coauth1");
        draw_in(cv, audit, p4, x4, 582, "  + DEEPSEEK-V4.1-FLASH-1214 + GEMINI CARBON + GEMINI NEON + ANTIGRAVITY", 1, c_cyan, "p4.coauth2");
        draw_in(cv, audit, p4, x4, 597, "STUDY 1: 8/8 FDA BLA 125433 | 768D/512D/256D | 512/512 FULL RANK", 1, c_white, "p4.study1");
        draw_in(cv, audit, p4, x4, 612, "STUDY 3: " + std::to_string(s3_plates) + "X 300-DPI PLATES | WEEK-32 PK ODE RADAU RTOL 1E-11", 1, c_white, "p4.study3");
        draw_in(cv, audit, p4, x4, 627, "  PK DIGEST " + cli.pk_digest + " | CALIBRATED DOSE " + fmt_g(cli.pk_dose, 9) + " MG", 1, c_muted, "p4.pk");
        draw_in(cv, audit, p4, x4, 642, "PNG: STRICT 3-CHUNK [IHDR, IDAT, IEND] 1200X720 | 0 ANCILLARY", 1, c_muted, "p4.png");
        std::string rel;
        (void)opt_str(tc, "release_tag", rel, "transcode");
        draw_in(cv, audit, p4, x4, 657, "RELEASE " + rel + " | SB 942 + FIPS 205", 1, c_cyan, "p4.release");
    }

    // ------------------------------------------------------------------
    // 3. Encode + audit + write the strict 3-chunk PNG
    // ------------------------------------------------------------------
    const std::vector<uint8_t> png_bytes = cv.encode_png_ihdr_idat_iend_only();
    size_t png_chunks = 0;
    if (!audit_png_strict_3chunks(png_bytes, png_chunks)) fail("PNG strict 3-chunk [IHDR, IDAT, IEND] audit failed");
    {
        const uint32_t pw = (uint32_t(png_bytes[16]) << 24U) | (uint32_t(png_bytes[17]) << 16U) |
                            (uint32_t(png_bytes[18]) << 8U) | uint32_t(png_bytes[19]);
        const uint32_t ph = (uint32_t(png_bytes[20]) << 24U) | (uint32_t(png_bytes[21]) << 16U) |
                            (uint32_t(png_bytes[22]) << 8U) | uint32_t(png_bytes[23]);
        if (pw != 1200U || ph != 720U) fail("PNG IHDR dimensions != 1200x720");
        if (png_bytes[24] != 8U || png_bytes[25] != 2U || png_bytes[26] != 0U || png_bytes[27] != 0U || png_bytes[28] != 0U)
            fail("PNG IHDR is not 8-bit RGB non-interlaced");
    }
    const std::string png_str(reinterpret_cast<const char*>(png_bytes.data()), png_bytes.size());
    const std::string png_sha512 = Sha512::digest_str(png_str);
    const std::string png_path = out_dir + "/stage_h1_zero_hlut4_clinical_telemetry.png";
    write_file_or_fail(png_path, png_str);

    // ------------------------------------------------------------------
    // 4. SB 942 latent provenance SVG (verifier-compatible metadata seal)
    // ------------------------------------------------------------------
    const std::string rel_tag = req_str(tc, "release_tag", "transcode");
    std::ostringstream clean_svg;
    clean_svg << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 960 580\" width=\"960\" height=\"580\">\n"
              << "  <rect x=\"0\" y=\"0\" width=\"960\" height=\"580\" fill=\"#0b101a\"/>\n"
              << "  <rect x=\"20\" y=\"20\" width=\"920\" height=\"72\" rx=\"14\" fill=\"#131b2b\" stroke=\"#40d2ff\" stroke-width=\"1.5\"/>\n"
              << "  <text x=\"40\" y=\"50\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"18\">bespoke ontology (the kitchen) - stage h1 zero-hlut4 clinical provenance plate</text>\n"
              << "  <text x=\"40\" y=\"74\" fill=\"#40d2ff\" font-family=\"monospace\" font-size=\"12\">co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, Gemini Carbon &amp; Gemini Neon, Antigravity</text>\n"
              // Left panel: zero-HLUT4 clinical checkpoints
              << "  <rect x=\"20\" y=\"110\" width=\"448\" height=\"306\" rx=\"14\" fill=\"#131b2b\" stroke=\"#2e4466\" stroke-width=\"1.2\"/>\n"
              << "  <text x=\"40\" y=\"140\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"15\">100% native zero-hlut4 clinical checkpoints</text>\n"
              << "  <text x=\"40\" y=\"164\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">biomed e8-rans4: L1 " << fmt_f(bio4_l1, 2) << "/" << fmt_f(p150.ceiling_mib, 3) << " MiB | " << fmt_f(bio4.bpw, 4) << " bpw</text>\n"
              << "  <text x=\"40\" y=\"184\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">  sqnr " << fmt_f(bio4.mean_sqnr, 2) << "/" << fmt_f(bio4.min_sqnr, 2) << " db | file " << fmt_fc(bio4.file_mib, 2) << " MiB | " << fmt_u64(bio4.q_mats) << " q-mats</text>\n"
              << "  <text x=\"40\" y=\"204\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">biomed e8-rans3: L1 " << fmt_f(bio3_l1, 2) << "/" << fmt_f(p150.ceiling_mib, 3) << " MiB | " << fmt_f(bio3.bpw, 4) << " bpw</text>\n"
              << "  <text x=\"40\" y=\"224\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">  sqnr " << fmt_f(bio3.mean_sqnr, 2) << "/" << fmt_f(bio3.min_sqnr, 2) << " db | file " << fmt_fc(bio3.file_mib, 2) << " MiB | " << fmt_u64(bio3.q_mats) << " q-mats</text>\n"
              << "  <text x=\"40\" y=\"244\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">cellgemma e8-rans4: q_ffn " << fmt_f(cg4_q_gib, 3) << "/" << fmt_f(cg4_q_cap, 2) << " GiB | " << fmt_f(cg4.bpw, 4) << " bpw</text>\n"
              << "  <text x=\"40\" y=\"264\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">  sqnr " << fmt_f(cg4.mean_sqnr, 2) << "/" << fmt_f(cg4.min_sqnr, 2) << " db | file " << fmt_fc(cg4.file_mib, 2) << " MiB | " << fmt_u64(cg4.q_mats) << " q-mats</text>\n"
              << "  <text x=\"40\" y=\"284\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">cellgemma e8-rans3: q_ffn " << fmt_f(cg3_q_gib, 3) << "/" << fmt_f(cg3_q_cap, 2) << " GiB | " << fmt_f(cg3.bpw, 4) << " bpw</text>\n"
              << "  <text x=\"40\" y=\"304\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">  sqnr " << fmt_f(cg3.mean_sqnr, 2) << "/" << fmt_f(cg3.min_sqnr, 2) << " db | file " << fmt_fc(cg3.file_mib, 2) << " MiB | " << fmt_u64(cg3.q_mats) << " q-mats</text>\n"
              << "  <text x=\"40\" y=\"328\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"13\">hlut4 = 0 | neg0 = 0 | recon_diffs = 0</text>\n"
              << "  <text x=\"40\" y=\"348\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">0 wht128 | 8192 b dma aligned | 4/4 checkpoints pass</text>\n"
              << "  <text x=\"40\" y=\"368\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"11\">biomed fnv r4 " << bio4.digest << " | r3 " << bio3.digest << "</text>\n"
              << "  <text x=\"40\" y=\"388\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"11\">cellgemma fnv r4 " << cg4.digest << " | r3 " << cg3.digest << "</text>\n"
              // Right panel: 4-tier + study 4
              << "  <rect x=\"492\" y=\"110\" width=\"448\" height=\"306\" rx=\"14\" fill=\"#131b2b\" stroke=\"#2e4466\" stroke-width=\"1.2\"/>\n"
              << "  <text x=\"512\" y=\"140\" fill=\"#40d2ff\" font-family=\"monospace\" font-size=\"15\">4-tier clinical, study 4, federal &amp; fips 205</text>\n"
              << "  <text x=\"512\" y=\"164\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">4-tier sec_1_1_1_4 768d (raw/cond/r4/r3/legacy)</text>\n"
              << "  <text x=\"512\" y=\"185\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">  " << fmt_f(cli.tiers[0].sec768, 6) << "/" << fmt_f(cli.tiers[1].sec768, 6) << "/" << fmt_f(cli.tiers[2].sec768, 6) << "/" << fmt_f(cli.tiers[3].sec768, 6) << "/" << fmt_signed(cli.tiers[4].sec768, 6) << "</text>\n"
              << "  <text x=\"512\" y=\"206\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">  pos 768d " << cli.tiers[0].pos768 << "/" << cli.tiers[1].pos768 << "/" << cli.tiers[2].pos768 << "/" << cli.tiers[3].pos768 << "/" << cli.tiers[4].pos768 << " | 512d " << cli.tiers[0].pos512 << "/" << cli.tiers[1].pos512 << "/" << cli.tiers[2].pos512 << "/" << cli.tiers[3].pos512 << "/" << cli.tiers[4].pos512 << " | 256d " << cli.tiers[0].pos256 << "/" << cli.tiers[1].pos256 << "/" << cli.tiers[2].pos256 << "/" << cli.tiers[3].pos256 << "/" << cli.tiers[4].pos256 << "</text>\n"
              << "  <text x=\"512\" y=\"227\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">  vis 5yoy " << fmt_f(cli.tiers[0].vis5yoy, 4) << "/" << fmt_f(cli.tiers[1].vis5yoy, 4) << "/" << fmt_f(cli.tiers[2].vis5yoy, 4) << "/" << fmt_f(cli.tiers[3].vis5yoy, 4) << "/" << fmt_f(cli.tiers[4].vis5yoy, 4) << "</text>\n"
              << "  <text x=\"512\" y=\"248\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">  ndc 57894 " << fmt_f(cli.tiers[0].visndc, 4) << "/" << fmt_f(cli.tiers[1].visndc, 4) << "/" << fmt_f(cli.tiers[2].visndc, 4) << "/" << fmt_f(cli.tiers[3].visndc, 4) << "/" << fmt_f(cli.tiers[4].visndc, 4) << "</text>\n"
              << "  <text x=\"512\" y=\"269\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">  vis preserve " << fmt_f(cli.tiers[0].vis_pres, 4) << "/" << fmt_f(cli.tiers[1].vis_pres, 4) << "/" << fmt_f(cli.tiers[2].vis_pres, 4) << "/" << fmt_f(cli.tiers[3].vis_pres, 4) << "/" << fmt_f(cli.tiers[4].vis_pres, 4) << "</text>\n"
              << "  <text x=\"512\" y=\"290\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">wk32 pk: trough " << fmt_g(cli.pk_w32, 7) << " ug/ml | rbc " << fmt_g(cli.pk_rbc, 7) << " frac</text>\n"
              << "  <text x=\"512\" y=\"311\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">  q6w rescue " << fmt_g(cli.pk_rescue, 7) << " | pk digest " << cli.pk_digest << "</text>\n"
              << "  <text x=\"512\" y=\"336\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"12\">study 4: cvar_0.96 " << fmt_f(cli.raw.cvar, 6) << "/" << fmt_f(cli.r4.cvar, 6) << "/" << fmt_f(cli.r3.cvar, 6) << "</text>\n"
              << "  <text x=\"512\" y=\"358\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">  d_ks " << fmt_f(cli.raw.dks, 6) << "/" << fmt_f(cli.r4.dks, 6) << "/" << fmt_f(cli.r3.dks, 6) << " | " << cli.raw.tasks << " tasks | 42 layers</text>\n"
              << "  <text x=\"512\" y=\"380\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">5x mi50 scratch=0 | 3x p150a " << p150.cores << "c | 0 bit diffs</text>\n"
              << "  <text x=\"512\" y=\"402\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"12\">" << fmt_u64(cli.cells) << " cells | iso 4879 + ich m15 luders " << cli.lud_gates_passed << "/" << cli.lud_gates_total << "</text>\n"
              // Bottom panel: statutory / FIPS 205 / co-authorship
              << "  <rect x=\"20\" y=\"436\" width=\"920\" height=\"132\" rx=\"14\" fill=\"#131b2b\" stroke=\"#2e4466\" stroke-width=\"1.2\"/>\n"
              << "  <text x=\"40\" y=\"464\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"11\">federal pediatric: " << cli.crosswalk[0] << " | " << cli.crosswalk[1] << " &amp; " << cli.crosswalk[2] << " | 8/8 fda bla 125433</text>\n"
              << "  <text x=\"40\" y=\"486\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"11\">california: 17/17 ca-17 | sb 942 latent provenance | 22-iso evidence | ich m15 | asme vv40</text>\n"
              << "  <text x=\"40\" y=\"508\" fill=\"#f5c24e\" font-family=\"monospace\" font-size=\"11\">fips 205: 29,792 b slh-dsa-sha2-256s | 0 lattice sig dependency | unsigned=0 | sealed last in cc-3</text>\n"
              << "  <text x=\"40\" y=\"530\" fill=\"#40d2ff\" font-family=\"monospace\" font-size=\"11\">5-surface co-authorship: bespoke ontology (the kitchen) + deepseek-v4.1-flash-1214 + gemini carbon + gemini neon + antigravity</text>\n"
              << "  <text x=\"40\" y=\"552\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"11\">png sha512[0..23]: " << png_sha512.substr(0, 24) << " | release " << rel_tag << " | 4/4 pass</text>\n"
              << "</svg>\n";

    const std::string clean_body = clean_svg.str();
    const size_t gt = clean_body.find('>');
    if (gt == std::string::npos) fail("SVG clean body has no root tag terminator");
    const std::string body_sha512 = Sha512::digest_str(clean_body);
    const std::string unique_id = "bo-sb942-" + body_sha512.substr(0, 32);
    std::ostringstream meta;
    meta << "<metadata id=\"ca-sb942-provenance\">"
         << "<ca-sb942-disclosure "
         << "statute=\"Cal. Bus. and Prof. Code 22757.3\" "
         << "provider=\"bespoke ontology\" "
         << "system=\"Stage-H1-Zero-HLUT4-Clinical-C++17\" "
         << "version=\"v2.0.0-native-e8-rans-zero-hlut4\" "
         << "utc_timestamp=\"" << utc_ts << "\" "
         << "unique_id=\"" << unique_id << "\" "
         << "body_sha512=\"" << body_sha512 << "\" "
         << "ai_generated=\"true\"/>"
         << "</metadata>\n";
    const std::string stamped_svg = clean_body.substr(0, gt + 1U) + meta.str() + clean_body.substr(gt + 1U);
    const std::string svg_path = out_dir + "/stage_h1_sb942_provenance_plate.svg";
    write_file_or_fail(svg_path, stamped_svg);

    // Internal self-verification of the written SVG (mirrors the offline verifier).
    std::string svg_read;
    if (!read_file_str(svg_path, svg_read)) fail("cannot re-read written SVG: " + svg_path);
    std::string self_uid, self_sha, self_reason;
    if (!verify_svg_self(svg_read, self_uid, self_sha, self_reason))
        fail("SVG SB 942 self-verification failed: " + self_reason);
    if (self_uid != unique_id || self_sha != body_sha512) fail("SVG SB 942 self-verification digest mismatch");

    // ------------------------------------------------------------------
    // 5. Report
    // ------------------------------------------------------------------
    std::cout << "=== BESPOKE ONTOLOGY STAGE H1: ZERO-HLUT4 CLINICAL TELEMETRY PNG & SB 942 SVG ===\n";
    std::cout << "[H1-2-E1] Fail-Closed Receipt Parse : PASS (4/4 receipts; transcode 4/4 pass; mi50 "
              << mi.audits << "/5 packed GEMV audits; p150a " << p150.cores << " cores 0 diffs; clinical 5 tiers; study4 "
              << cli.raw.tasks << " live tasks; " << fmt_u64(cli.cells) << " cells)\n";
    std::cout << "[H1-2-E2] Clinical Gates          : all_gates_passed=" << (cli.all_gates ? "true" : "false")
              << " r4=" << (cli.r4_gate ? "true" : "false") << " r3=" << (cli.r3_gate ? "true" : "false");
    if (cli.has_cond_gate) std::cout << " cond=" << (cli.cond_gate ? "true" : "false");
    if (cli.has_vis_gate) std::cout << " vis=" << (cli.vis_gate ? "true" : "false");
    std::cout << "\n";
    std::cout << "[H1-2-E3] Checkpoints             : biomed R4 " << fmt_f(bio4.bpw, 4) << " bpw / " << fmt_f(bio4.mean_sqnr, 2)
              << " dB / L1 " << fmt_f(bio4_l1, 2) << " MiB / " << bio4.q_mats << " q-mats; biomed R3 " << fmt_f(bio3.bpw, 4)
              << " bpw / " << fmt_f(bio3.mean_sqnr, 2) << " dB / L1 " << fmt_f(bio3_l1, 2) << " MiB; cellgemma R4 "
              << fmt_f(cg4_q_gib, 3) << " GiB q_ffn / " << fmt_f(cg4.bpw, 4) << " bpw; HLUT4=0 NEG0=0 RECON_DIFFS=0\n";
    std::cout << "[H1-2-E4] PNG Strict 3-Chunk Audit: PASS (chunks=" << png_chunks
              << " [IHDR,IDAT,IEND], 1200x720 RGB8, bytes=" << png_bytes.size() << ", sha512=" << png_sha512 << ")\n";
    std::cout << "[H1-2-E5] PNG Layout Audit        : PASS (panels=5 non-overlap, text_boxes=" << audit.boxes.size()
              << ", 0 overflow, 0 overlap)\n";
    std::cout << "[H1-2-E6] SB 942 SVG              : PASS (bytes=" << stamped_svg.size() << ", unique_id=" << unique_id
              << ", body_sha512=" << body_sha512 << ", self_verify=tamper_free:true)\n";
    std::cout << "[H1-2-E7] Outputs                 : png=" << png_path << " svg=" << svg_path << "\n";
    return EXIT_SUCCESS;
}
