#include "nnue.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "endgame.h"
#include "tables_generated.h"

namespace {

constexpr char NNUE_MAGIC[8] = {'C', 'N', 'N', 'N', 'U', 'E', '0', '1'};
constexpr size_t NNUE_ACC_TOTAL_ELEMS = size_t(MAX_PLY + 4) * 2 * size_t(MAX_NNUE_HL);

inline uint32_t read_le32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline int16_t read_le16(const uint8_t* p) {
    return int16_t(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}

inline uint32_t read_be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = read_be32(block + i * 4);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

void expand_layout32(const std::array<uint8_t, 32>& layout32, std::array<uint8_t, 64>& kb_map64) {
    for (int sq = 0; sq < 64; ++sq) {
        const int f = sq & 7;
        const int hm_file = f < 4 ? f : (7 - f);
        kb_map64[size_t(sq)] = layout32[size_t((sq >> 3) * 4 + hm_file)];
    }
}

bool compute_l1w_fits_madd16(const int16_t* l1w, size_t n_l1w, int qa) {
    if (qa <= 0 || qa > 255) return false;
    for (size_t i = 0; i < n_l1w; ++i) {
        if (std::abs(int32_t(l1w[i])) > 128) return false;
    }
    return true;
}

std::string basename_of(const std::string& p) {
    if (p.empty()) return "";
    const size_t pos = p.find_last_of("/\\");
    return (pos == std::string::npos) ? p : p.substr(pos + 1);
}

bool file_readable(const std::string& path) {
    if (path.empty()) return false;
    std::ifstream in(path, std::ios::binary);
    return in.good();
}

std::string trim_str(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// ---- SIMD / Scalar Kernels (all buffers 64B-aligned, hl % 16 == 0) ----

inline void copy_i16(int16_t* __restrict dst, const int16_t* __restrict src, int hl) {
#if defined(__AVX2__)
    for (int i = 0; i < hl; i += 16) {
        const __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    std::memcpy(dst, src, size_t(hl) * sizeof(int16_t));
#endif
}

[[maybe_unused]] inline void add_i16(int16_t* __restrict dst, const int16_t* __restrict row, int hl) {
#if defined(__AVX2__)
    for (int i = 0; i < hl; i += 16) {
        const __m256i d = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i r = _mm256_load_si256(reinterpret_cast<const __m256i*>(row + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(d, r));
    }
#else
    for (int i = 0; i < hl; ++i) {
        dst[i] = int16_t(uint16_t(dst[i]) + uint16_t(row[i]));
    }
#endif
}

inline void sub1_add1_i16(int16_t* __restrict dst, const int16_t* __restrict src,
                          const int16_t* __restrict r0, const int16_t* __restrict a0, int hl) {
#if defined(__AVX2__)
    for (int i = 0; i < hl; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i)));
        v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < hl; ++i) {
        dst[i] = int16_t(uint16_t(src[i]) - uint16_t(r0[i]) + uint16_t(a0[i]));
    }
#endif
}

inline void sub2_add1_i16(int16_t* __restrict dst, const int16_t* __restrict src,
                          const int16_t* __restrict r0, const int16_t* __restrict r1,
                          const int16_t* __restrict a0, int hl) {
#if defined(__AVX2__)
    for (int i = 0; i < hl; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i)));
        v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i)));
        v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < hl; ++i) {
        dst[i] = int16_t(uint16_t(src[i]) - uint16_t(r0[i]) - uint16_t(r1[i]) + uint16_t(a0[i]));
    }
#endif
}

inline void sub2_add2_i16(int16_t* __restrict dst, const int16_t* __restrict src,
                          const int16_t* __restrict r0, const int16_t* __restrict r1,
                          const int16_t* __restrict a0, const int16_t* __restrict a1, int hl) {
#if defined(__AVX2__)
    for (int i = 0; i < hl; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i)));
        v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i)));
        v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
        v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < hl; ++i) {
        dst[i] = int16_t(uint16_t(src[i]) - uint16_t(r0[i]) - uint16_t(r1[i]) +
                         uint16_t(a0[i]) + uint16_t(a1[i]));
    }
#endif
}

#if defined(__AVX2__)
inline int64_t hsum_epi32_to_i64(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    const __m256i lo64 = _mm256_cvtepi32_epi64(lo);
    const __m256i hi64 = _mm256_cvtepi32_epi64(hi);
    const __m256i s64 = _mm256_add_epi64(lo64, hi64);
    const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(s64), _mm256_extracti128_si256(s64, 1));
    alignas(16) int64_t tmp[2];
    _mm_store_si128(reinterpret_cast<__m128i*>(tmp), s2);
    return tmp[0] + tmp[1];
}
#endif

inline int64_t screlu_dot_i16(const int16_t* __restrict stm, const int16_t* __restrict ntm,
                              const int16_t* __restrict w_stm, const int16_t* __restrict w_ntm,
                              int hl, int qa, bool fits_madd16) {
#if defined(__AVX2__)
    if (__builtin_expect(fits_madd16, 1)) {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i qa_v = _mm256_set1_epi16(int16_t(qa));
        __m256i sum_stm = _mm256_setzero_si256();
        __m256i sum_ntm = _mm256_setzero_si256();
        for (int i = 0; i < hl; i += 16) {
            const __m256i a_s = _mm256_load_si256(reinterpret_cast<const __m256i*>(stm + i));
            const __m256i w_s = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_stm + i));
            const __m256i c_s = _mm256_min_epi16(_mm256_max_epi16(a_s, zero), qa_v);
            const __m256i cw_s = _mm256_mullo_epi16(c_s, w_s);
            sum_stm = _mm256_add_epi32(sum_stm, _mm256_madd_epi16(cw_s, c_s));

            const __m256i a_n = _mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i));
            const __m256i w_n = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ntm + i));
            const __m256i c_n = _mm256_min_epi16(_mm256_max_epi16(a_n, zero), qa_v);
            const __m256i cw_n = _mm256_mullo_epi16(c_n, w_n);
            sum_ntm = _mm256_add_epi32(sum_ntm, _mm256_madd_epi16(cw_n, c_n));
        }
        return hsum_epi32_to_i64(sum_stm) + hsum_epi32_to_i64(sum_ntm);
    }
#else
    (void)fits_madd16;
#endif
    int64_t total = 0;
    const int64_t qa64 = int64_t(qa);
    for (int i = 0; i < hl; ++i) {
        int64_t cs = int64_t(stm[i]);
        if (cs < 0) cs = 0;
        else if (cs > qa64) cs = qa64;
        total += cs * int64_t(w_stm[i]) * cs;

        int64_t cn = int64_t(ntm[i]);
        if (cn < 0) cn = 0;
        else if (cn > qa64) cn = qa64;
        total += cn * int64_t(w_ntm[i]) * cn;
    }
    return total;
}

inline int nnue_feature_idx(int persp, int raw_feat, int flip_h, int kb_off) {
    const int p_idx = raw_feat >> 6;
    const int sq = raw_feat & 63;
    const int pt = p_idx < 6 ? p_idx : (p_idx - 6);
    const int is_opp = (persp == 0) ? (p_idx >= 6 ? 1 : 0) : (p_idx < 6 ? 1 : 0);
    const int sq_o = (persp == 0) ? sq : (sq ^ 56);
    return kb_off + is_opp * 384 + pt * 64 + (sq_o ^ flip_h);
}

inline void nnue_persp_setup(const Position& pos, int persp, const NnueNetwork& net,
                             int& flip_h, int& kb_off) {
    const Bitboard kbb = pos.pieces[persp == 0 ? 5 : 11];
    const int ksq = kbb ? lsb(kbb) : 0;
    const int ksq_o = (persp == 0) ? ksq : (ksq ^ 56);
    flip_h = ((net.flags & NNUE_FLAG_HORIZONTAL_MIRROR) && (ksq_o & 7) > 3) ? 7 : 0;
    kb_off = int(net.kb_map64[size_t(ksq_o)]) * 768;
}

}  // namespace

void sha256_bytes(const uint8_t* data, size_t len, uint8_t out[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    size_t offset = 0;
    while (offset + 64 <= len) {
        sha256_transform(state, data + offset);
        offset += 64;
    }

    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t rem = len - offset;
    if (rem > 0) std::memcpy(tail, data + offset, rem);
    tail[rem] = 0x80u;
    const size_t total_tail = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bit_len = uint64_t(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[total_tail - 8 + size_t(i)] = uint8_t((bit_len >> (56 - 8 * i)) & 0xFFu);
    }
    sha256_transform(state, tail);
    if (total_tail == 128) {
        sha256_transform(state, tail + 64);
    }

    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = uint8_t((state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = uint8_t((state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = uint8_t((state[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = uint8_t(state[i] & 0xFFu);
    }
}

std::string NnueNetwork::sha256_hex() const {
    static constexpr char HEX[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2] = HEX[(sha256[i] >> 4) & 0xFu];
        out[i * 2 + 1] = HEX[sha256[i] & 0xFu];
    }
    return out;
}

std::string NnueNetwork::summary() const {
    const char* hm = (flags & NNUE_FLAG_HORIZONTAL_MIRROR) ? "hm" : "plain";
    const std::string kind = is_fallback ? "fallback" : (source_path.empty() ? "memory" : basename_of(source_path));
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "SCReLU(%dx768->%d)x2->%d [%s, QA=%d, QB=%d, SCALE=%d, src=%s]",
                  input_buckets, hidden_size, output_buckets, hm, qa, qb, scale, kind.c_str());
    return std::string(buf);
}

const char* nnue_simd_mode() {
#if defined(__AVX2__)
    return "AVX2";
#else
    return "Scalar";
#endif
}

std::shared_ptr<NnueNetwork> load_nnue_network(const std::string& path, std::string& err_out) {
    err_out.clear();
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        err_out = "cannot open file: " + path;
        return nullptr;
    }
    const std::streamoff fsize = in.tellg();
    if (fsize < std::streamoff(NNUE_HEADER_SIZE)) {
        err_out = "file too small (" + std::to_string(fsize) + " < 128 bytes): " + path;
        return nullptr;
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(fsize));
    if (!in.read(reinterpret_cast<char*>(raw.data()), fsize)) {
        err_out = "failed reading file: " + path;
        return nullptr;
    }

    const uint8_t* hdr = raw.data();
    if (std::memcmp(hdr, NNUE_MAGIC, 8) != 0) {
        err_out = "bad magic (expected CNNNUE01): " + path;
        return nullptr;
    }
    const uint32_t version = read_le32(hdr + 8);
    const uint32_t kb = read_le32(hdr + 12);
    const uint32_t hl = read_le32(hdr + 16);
    const uint32_t ob = read_le32(hdr + 20);
    const uint32_t qa = read_le32(hdr + 24);
    const uint32_t qb = read_le32(hdr + 28);
    const uint32_t scale = read_le32(hdr + 32);
    const uint32_t flags = read_le32(hdr + 36);

    if (version != NNUE_FORMAT_VERSION) {
        err_out = "unsupported format version " + std::to_string(version);
        return nullptr;
    }
    if (kb < 1 || kb > 64) {
        err_out = "invalid input_buckets=" + std::to_string(kb);
        return nullptr;
    }
    if (hl < 16 || hl > uint32_t(MAX_NNUE_HL) || (hl % 16) != 0) {
        err_out = "invalid hidden_size=" + std::to_string(hl);
        return nullptr;
    }
    if (ob < 1 || ob > 32) {
        err_out = "invalid output_buckets=" + std::to_string(ob);
        return nullptr;
    }
    if (qa == 0 || qb == 0 || scale == 0) {
        err_out = "invalid quantization params (qa/qb/scale must be > 0)";
        return nullptr;
    }

    std::array<uint8_t, 32> layout32{};
    std::memcpy(layout32.data(), hdr + 40, 32);
    for (int i = 0; i < 32; ++i) {
        if (uint32_t(layout32[size_t(i)]) >= kb) {
            err_out = "layout32 bucket out of range (>= input_buckets)";
            return nullptr;
        }
    }

    const size_t n_l0w = size_t(kb) * 768 * size_t(hl);
    const size_t n_l0b = size_t(hl);
    const size_t n_l1w = size_t(ob) * 2 * size_t(hl);
    const size_t n_l1b = size_t(ob);
    const size_t expected_payload_bytes = (n_l0w + n_l0b + n_l1w + n_l1b) * 2;
    const size_t actual_payload_bytes = raw.size() - NNUE_HEADER_SIZE;
    if (actual_payload_bytes != expected_payload_bytes) {
        err_out = "payload size mismatch (" + std::to_string(actual_payload_bytes) +
                  " != expected " + std::to_string(expected_payload_bytes) + ")";
        return nullptr;
    }

    const uint8_t* payload = raw.data() + NNUE_HEADER_SIZE;
    uint8_t actual_sha[32];
    sha256_bytes(payload, actual_payload_bytes, actual_sha);
    if (std::memcmp(actual_sha, hdr + 72, 32) != 0) {
        err_out = "payload SHA-256 mismatch (corrupted or tampered file)";
        return nullptr;
    }

    auto net = std::make_shared<NnueNetwork>();
    net->version = version;
    net->input_buckets = int(kb);
    net->hidden_size = int(hl);
    net->output_buckets = int(ob);
    net->qa = int(qa);
    net->qb = int(qb);
    net->scale = int(scale);
    net->flags = flags;
    net->layout32 = layout32;
    expand_layout32(net->layout32, net->kb_map64);
    std::memcpy(net->sha256.data(), actual_sha, 32);
    net->source_path = path;
    net->is_fallback = false;

    net->l0w = make_nnue_aligned_array<int16_t>(n_l0w);
    net->l0b = make_nnue_aligned_array<int16_t>(n_l0b);
    net->l1w = make_nnue_aligned_array<int16_t>(n_l1w);
    net->l1b = make_nnue_aligned_array<int16_t>(n_l1b);

    size_t byte_off = 0;
    for (size_t i = 0; i < n_l0w; ++i, byte_off += 2) net->l0w[i] = read_le16(payload + byte_off);
    for (size_t i = 0; i < n_l0b; ++i, byte_off += 2) net->l0b[i] = read_le16(payload + byte_off);
    for (size_t i = 0; i < n_l1w; ++i, byte_off += 2) net->l1w[i] = read_le16(payload + byte_off);
    for (size_t i = 0; i < n_l1b; ++i, byte_off += 2) net->l1b[i] = read_le16(payload + byte_off);

    net->l1w_fits_madd16 = compute_l1w_fits_madd16(net->l1w.get(), n_l1w, net->qa);
    return net;
}

std::shared_ptr<NnueNetwork> create_fallback_network(int hidden_size, int output_buckets) {
    auto net = std::make_shared<NnueNetwork>();
    net->version = NNUE_FORMAT_VERSION;
    net->input_buckets = 1;
    net->hidden_size = hidden_size;
    net->output_buckets = output_buckets;
    net->qa = DEFAULT_NNUE_QA;
    net->qb = DEFAULT_NNUE_QB;
    net->scale = DEFAULT_NNUE_SCALE;
    net->flags = 0;
    net->layout32.fill(0);
    net->kb_map64.fill(0);
    net->is_fallback = true;
    net->source_path.clear();

    const size_t n_l0w = size_t(768) * size_t(hidden_size);
    const size_t n_l0b = size_t(hidden_size);
    const size_t n_l1w = size_t(output_buckets) * 2 * size_t(hidden_size);
    const size_t n_l1b = size_t(output_buckets);

    net->l0w = make_nnue_aligned_array<int16_t>(n_l0w);
    net->l0b = make_nnue_aligned_array<int16_t>(n_l0b);
    net->l1w = make_nnue_aligned_array<int16_t>(n_l1w);
    net->l1b = make_nnue_aligned_array<int16_t>(n_l1b);

    std::memset(net->l0w.get(), 0, n_l0w * sizeof(int16_t));
    std::memset(net->l0b.get(), 0, n_l0b * sizeof(int16_t));
    std::memset(net->l1w.get(), 0, n_l1w * sizeof(int16_t));
    std::memset(net->l1b.get(), 0, n_l1b * sizeof(int16_t));

    static constexpr int16_t MAT_VALS[6] = {3, 10, 10, 15, 27, 0};
    for (int n = 0; n < 5; ++n) {
        net->l0b[size_t(n)] = 128;
        for (int pt = 0; pt < 6; ++pt) {
            if (MAT_VALS[pt] != 0) {
                for (int sq = 0; sq < 64; ++sq) {
                    net->l0w[size_t(pt * 64 + sq) * size_t(hidden_size) + size_t(n)] = MAT_VALS[pt];
                    net->l0w[size_t(384 + pt * 64 + sq) * size_t(hidden_size) + size_t(n)] = int16_t(-MAT_VALS[pt]);
                }
            }
        }
        for (int b = 0; b < output_buckets; ++b) {
            net->l1w[size_t(b) * size_t(2 * hidden_size) + size_t(n)] = 127;
            net->l1w[size_t(b) * size_t(2 * hidden_size) + size_t(hidden_size + n)] = -127;
        }
    }

    net->l0b[5] = 128;
    for (int sq = 0; sq < 64; ++sq) {
        const int r = sq >> 3;
        const int f = sq & 7;
        const int dist_center = std::abs(2 * r - 7) + std::abs(2 * f - 7);
        const int16_t bonus = int16_t(std::max(0, (14 - dist_center) / 4));
        for (int pt = 0; pt < 3; ++pt) {
            net->l0w[size_t(pt * 64 + sq) * size_t(hidden_size) + 5] = bonus;
            net->l0w[size_t(384 + pt * 64 + sq) * size_t(hidden_size) + 5] = int16_t(-bonus);
        }
    }
    for (int b = 0; b < output_buckets; ++b) {
        net->l1w[size_t(b) * size_t(2 * hidden_size) + 5] = 24;
        net->l1w[size_t(b) * size_t(2 * hidden_size) + size_t(hidden_size + 5)] = -24;
    }

    // Compute payload SHA-256 matching Python _compute_payload_bytes (little-endian int16).
    std::vector<uint8_t> payload((n_l0w + n_l0b + n_l1w + n_l1b) * 2);
    size_t off = 0;
    auto push_i16 = [&](const int16_t* src, size_t cnt) {
        for (size_t i = 0; i < cnt; ++i) {
            const uint16_t u = uint16_t(src[i]);
            payload[off++] = uint8_t(u & 0xFFu);
            payload[off++] = uint8_t((u >> 8) & 0xFFu);
        }
    };
    push_i16(net->l0w.get(), n_l0w);
    push_i16(net->l0b.get(), n_l0b);
    push_i16(net->l1w.get(), n_l1w);
    push_i16(net->l1b.get(), n_l1b);
    sha256_bytes(payload.data(), payload.size(), net->sha256.data());

    net->l1w_fits_madd16 = compute_l1w_fits_madd16(net->l1w.get(), n_l1w, net->qa);
    return net;
}

std::string resolve_default_nnue_path() {
    if (const char* env_p = std::getenv("CHESS_NNUE_EVAL_FILE")) {
        const std::string cand = trim_str(env_p);
        if (file_readable(cand)) return cand;
    }
    static constexpr const char* CANDIDATES[] = {
        "./net.nnue",
        "chess_engine/nnue/weights/net.nnue",
        "../chess_engine/nnue/weights/net.nnue",
        "../chess_numba/chess_engine/nnue/weights/net.nnue",
    };
    for (const char* c : CANDIDATES) {
        if (file_readable(c)) return std::string(c);
    }
    return "";
}

NnueState::NnueState(std::shared_ptr<const NnueNetwork> network)
    : net(std::move(network)),
      acc(make_nnue_aligned_array<int16_t>(NNUE_ACC_TOTAL_ELEMS)) {
    std::memset(acc.get(), 0, NNUE_ACC_TOTAL_ELEMS * sizeof(int16_t));
    invalidate_all();
}

void NnueState::set_network(std::shared_ptr<const NnueNetwork> network) {
    net = std::move(network);
    invalidate_all();
}

void NnueState::invalidate_all() {
    std::memset(valid, 0, sizeof(valid));
}

void NnueState::record_move_dirty(const Position& pos, Move m, MoveResult mr, int ply) {
    const int side_before = pos.side ^ 1;
    const int opp_side = pos.side;
    const int from_sq = move_from(m);
    const int to_sq = move_to(m);
    const int flag = move_flag(m);
    const int mpt = mr.moving_pt;
    const int cpt = mr.captured_pt;

    NnueDirtyEntry& d = dirty[ply + 1];
    int16_t n_rem = 1;
    int16_t n_add = 1;
    int16_t rem0 = int16_t((side_before * 6 + mpt) * 64 + from_sq);
    int16_t rem1 = 0;
    int16_t add0 = int16_t((side_before * 6 + mpt) * 64 + to_sq);
    int16_t add1 = 0;

    if (__builtin_expect(flag == FLAG_NORMAL, 1)) {
        if (cpt != -1) {
            n_rem = 2;
            rem1 = int16_t((opp_side * 6 + cpt) * 64 + to_sq);
        }
    } else if (flag == FLAG_PROMOTION) {
        const int promo_pt = move_promo(m) + 1;
        rem0 = int16_t((side_before * 6) * 64 + from_sq);
        add0 = int16_t((side_before * 6 + promo_pt) * 64 + to_sq);
        if (cpt != -1) {
            n_rem = 2;
            rem1 = int16_t((opp_side * 6 + cpt) * 64 + to_sq);
        }
    } else if (flag == FLAG_EN_PASSANT) {
        const int cap_pawn_sq = to_sq + (side_before == BLACK ? 8 : -8);
        n_rem = 2;
        rem1 = int16_t((opp_side * 6) * 64 + cap_pawn_sq);
    } else {  // FLAG_CASTLING
        const bool ks = to_sq > from_sq;
        const int r_from = (side_before == WHITE) ? (ks ? 7 : 0) : (ks ? 63 : 56);
        const int r_to = (side_before == WHITE) ? (ks ? 5 : 3) : (ks ? 61 : 59);
        n_rem = 2;
        n_add = 2;
        rem1 = int16_t((side_before * 6 + ROOK) * 64 + r_from);
        add1 = int16_t((side_before * 6 + ROOK) * 64 + r_to);
    }

    d.n_rem = n_rem;
    d.n_add = n_add;
    d.rem0 = rem0;
    d.rem1 = rem1;
    d.add0 = add0;
    d.add1 = add1;
    d.kflags = int16_t(mpt == KING ? (side_before == WHITE ? 1 : 2) : 0);
    d.pad = 0;
    valid[ply + 1] = 0;
}

void NnueState::refresh_perspective(const Position& pos, int ply, int persp) {
    const NnueNetwork& nw = *net;
    const int hl = nw.hidden_size;
    const int16_t* l0w = nw.l0w.get();
    const int16_t* l0b = nw.l0b.get();
    int16_t* dst = acc.get() + size_t(ply * 2 + persp) * size_t(hl);

    int flip_h = 0, kb_off = 0;
    nnue_persp_setup(pos, persp, nw, flip_h, kb_off);

    const int16_t* feat_rows[64];
    int n_feats = 0;
    for (int p_idx = 0; p_idx < 12; ++p_idx) {
        for (Bitboard bb = pos.pieces[p_idx]; bb; bb &= bb - 1) {
            const int sq = lsb(bb);
            const int feat = nnue_feature_idx(persp, p_idx * 64 + sq, flip_h, kb_off);
            feat_rows[n_feats++] = l0w + size_t(feat) * size_t(hl);
        }
    }

#if defined(__AVX2__)
    int i = 0;
    for (; i + 128 <= hl; i += 128) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l0b + i));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l0b + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l0b + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l0b + i + 48));
        __m256i v4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l0b + i + 64));
        __m256i v5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l0b + i + 80));
        __m256i v6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l0b + i + 96));
        __m256i v7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l0b + i + 112));
        for (int f = 0; f < n_feats; ++f) {
            const int16_t* row = feat_rows[f] + i;
            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(row)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 48)));
            v4 = _mm256_add_epi16(v4, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 64)));
            v5 = _mm256_add_epi16(v5, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 80)));
            v6 = _mm256_add_epi16(v6, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 96)));
            v7 = _mm256_add_epi16(v7, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 112)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 64), v4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 80), v5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 96), v6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 112), v7);
    }
    for (; i < hl; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(l0b + i));
        for (int f = 0; f < n_feats; ++f) {
            v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(feat_rows[f] + i)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    copy_i16(dst, l0b, hl);
    for (int f = 0; f < n_feats; ++f) {
        add_i16(dst, feat_rows[f], hl);
    }
#endif

    valid[ply] = uint8_t(valid[ply] | uint8_t(1u << persp));
}

void NnueState::init_root(const Position& pos) {
    valid[0] = 0;
    refresh_perspective(pos, 0, 0);
    refresh_perspective(pos, 0, 1);
}

void NnueState::ensure_accumulators(const Position& pos, int ply) {
    const uint8_t v_cur = valid[ply];
    if (v_cur == 3) return;

    const NnueNetwork& nw = *net;
    const int hl = nw.hidden_size;
    const int16_t* l0w = nw.l0w.get();
    int16_t* acc_base = acc.get();
    const bool needs_king_refresh = (nw.input_buckets > 1) || ((nw.flags & NNUE_FLAG_HORIZONTAL_MIRROR) != 0);

    for (int persp = 0; persp < 2; ++persp) {
        const uint8_t mask = uint8_t(1u << persp);
        if ((v_cur & mask) != 0) continue;

        int clean = ply - 1;
        bool must_refresh = false;
        while (clean >= 0 && (valid[clean] & mask) == 0) {
            if (needs_king_refresh && (dirty[clean].kflags & mask) != 0) {
                must_refresh = true;
                break;
            }
            --clean;
        }
        if (!must_refresh && needs_king_refresh && clean >= 0) {
            if ((dirty[ply].kflags & mask) != 0) must_refresh = true;
        }
        if (must_refresh || clean < 0) {
            refresh_perspective(pos, ply, persp);
            continue;
        }

        int flip_h = 0, kb_off = 0;
        nnue_persp_setup(pos, persp, nw, flip_h, kb_off);
        for (int p = clean + 1; p <= ply; ++p) {
            const NnueDirtyEntry& d = dirty[p];
            const int16_t* src = acc_base + size_t((p - 1) * 2 + persp) * size_t(hl);
            int16_t* dst = acc_base + size_t(p * 2 + persp) * size_t(hl);
            if ((d.kflags & NNUE_DIRTY_NULL_FLAG) != 0) {
                copy_i16(dst, src, hl);
            } else {
                const int16_t* r0 = l0w + size_t(nnue_feature_idx(persp, d.rem0, flip_h, kb_off)) * size_t(hl);
                const int16_t* a0 = l0w + size_t(nnue_feature_idx(persp, d.add0, flip_h, kb_off)) * size_t(hl);
                if (d.n_rem == 1 && d.n_add == 1) {
                    sub1_add1_i16(dst, src, r0, a0, hl);
                } else if (d.n_rem == 2 && d.n_add == 1) {
                    const int16_t* r1 = l0w + size_t(nnue_feature_idx(persp, d.rem1, flip_h, kb_off)) * size_t(hl);
                    sub2_add1_i16(dst, src, r0, r1, a0, hl);
                } else if (d.n_rem == 2 && d.n_add == 2) {
                    const int16_t* r1 = l0w + size_t(nnue_feature_idx(persp, d.rem1, flip_h, kb_off)) * size_t(hl);
                    const int16_t* a1 = l0w + size_t(nnue_feature_idx(persp, d.add1, flip_h, kb_off)) * size_t(hl);
                    sub2_add2_i16(dst, src, r0, r1, a0, a1, hl);
                } else {
                    refresh_perspective(pos, ply, persp);
                    break;
                }
            }
            valid[p] = uint8_t(valid[p] | mask);
        }
    }
}

int32_t nnue_forward(const Position& pos, int ply, NnueState& state) {
    state.ensure_accumulators(pos, ply);
    const NnueNetwork& nw = *state.net;
    const int stm = pos.side;
    const int ntm = stm ^ 1;
    const int hl = nw.hidden_size;
    const int ob = nw.output_buckets;

    const int piece_count = popcount(pos.occ[2]);
    const int divisor = (32 + ob - 1) / ob;
    int bucket = piece_count > 2 ? (piece_count - 2) / divisor : 0;
    if (bucket >= ob) bucket = ob - 1;

    const int16_t* acc_base = state.acc.get();
    const int16_t* stm_acc = acc_base + size_t(ply * 2 + stm) * size_t(hl);
    const int16_t* ntm_acc = acc_base + size_t(ply * 2 + ntm) * size_t(hl);
    const int16_t* w_stm = nw.l1w.get() + size_t(bucket) * size_t(2 * hl);
    const int16_t* w_ntm = w_stm + hl;

    const int64_t dot64 = screlu_dot_i16(stm_acc, ntm_acc, w_stm, w_ntm, hl, nw.qa, nw.l1w_fits_madd16);
    const int64_t qa = nw.qa;
    const int64_t qb = nw.qb;
    const int64_t scale = nw.scale;
    const int64_t raw = (dot64 / qa) + int64_t(nw.l1b[size_t(bucket)]);
    return int32_t((raw * scale) / (qa * qb));
}

EvalResult evaluate_nnue(const Position& pos, int ply, const EvalContext& eval_ctx, NnueState& state) {
    const Bitboard wk_bb = pos.pieces[5];
    const Bitboard bk_bb = pos.pieces[11];
    const Bitboard w_nk = pos.occ[0] ^ wk_bb;
    const Bitboard b_nk = pos.occ[1] ^ bk_bb;
    if (!more_than_one(w_nk) || !more_than_one(b_nk)) {
        const int32_t* ew = eval_ctx.ew;
        int32_t sp_sc = 0;
        if (evaluate_special_endgame(pos,
                                     gen::MG_MATERIAL_VALUES[0], ew[EW_MAT_N_MG], ew[EW_MAT_B_MG],
                                     ew[EW_MAT_R_MG], ew[EW_MAT_Q_MG],
                                     gen::EG_MATERIAL_VALUES[0], ew[EW_MAT_N_EG], ew[EW_MAT_B_EG],
                                     ew[EW_MAT_R_EG], ew[EW_MAT_Q_EG], sp_sc)) {
            return {pos.side == WHITE ? sp_sc : -sp_sc,
                    gen::PINNED_UNCOMPUTED_SENTINEL, gen::PINNED_UNCOMPUTED_SENTINEL};
        }
    }

    int32_t val = nnue_forward(pos, ply, state);
    if (pos.halfmove > 0) {
        val -= int32_t((int64_t(val) * pos.halfmove) / gen::EVAL_RULE50_DAMPING_DIV);
    }
    if (val >= gen::VALUE_KNOWN_WIN) val = gen::VALUE_KNOWN_WIN - 1;
    else if (val <= -gen::VALUE_KNOWN_WIN) val = -gen::VALUE_KNOWN_WIN + 1;
    return {val, gen::PINNED_UNCOMPUTED_SENTINEL, gen::PINNED_UNCOMPUTED_SENTINEL};
}
