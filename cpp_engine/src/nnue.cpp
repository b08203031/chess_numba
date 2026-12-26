#include "nnue.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "endgame.h"
#include "tables_generated.h"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#define NNUE_USE_AVX512 1
#endif

namespace {

constexpr char NNUE_MAGIC[8] = {'C', 'N', 'N', 'N', 'U', 'E', '0', '1'};
constexpr int MAX_CHAIN_STEPS = 16;

// Compile-time exact truncating dividers (guarantee 0 `idiv` even in cold PGO blocks!).
// (raw * 400) / (255 * 64) == (raw * 5) / 204 since gcd(400, 16320) == 80 (exact for all |raw| < 10^15).
constexpr NnueFastDiv NNUE_DIV_QA255 = NnueFastDiv::make(DEFAULT_NNUE_QA);
constexpr NnueFastDiv NNUE_DIV_204 = NnueFastDiv::make((DEFAULT_NNUE_QA * DEFAULT_NNUE_QB) / 80);
constexpr NnueFastDiv NNUE_DIV_RULE50 = NnueFastDiv::make(gen::EVAL_RULE50_DAMPING_DIV);

struct DecodedDirty {
    int rem0;
    int rem1;
    int add0;
    int add1;
    int n_rem;
    int n_add;
};

[[gnu::always_inline]] inline DecodedDirty decode_dirty_entry(const NnueDirtyEntry& d) {
    const Move m = d.move;
    const int from_sq = move_from(m);
    const int to_sq = move_to(m);
    const int flag = move_flag(m);
    const int base = int(d.piece12) << 6;
    const int side_before = (d.piece12 >= 6) ? 1 : 0;
    const int opp_base0 = side_before ? 0 : 384;
    DecodedDirty out;
    out.rem0 = base + from_sq;
    out.add0 = base + to_sq;
    out.rem1 = 0;
    out.add1 = 0;
    out.n_rem = 1;
    out.n_add = 1;
    if (__builtin_expect(flag == FLAG_NORMAL, 1)) {
        if (d.captured_pt >= 0) {
            out.n_rem = 2;
            out.rem1 = opp_base0 + (int(d.captured_pt) << 6) + to_sq;
        }
        return out;
    }
    if (flag == FLAG_PROMOTION) {
        const int promo_pt = move_promo(m) + 1;
        const int own_base0 = side_before ? 384 : 0;
        out.rem0 = own_base0 + from_sq;
        out.add0 = own_base0 + (promo_pt << 6) + to_sq;
        if (d.captured_pt >= 0) {
            out.n_rem = 2;
            out.rem1 = opp_base0 + (int(d.captured_pt) << 6) + to_sq;
        }
    } else if (flag == FLAG_EN_PASSANT) {
        const int cap_pawn_sq = to_sq + (side_before ? 8 : -8);
        out.n_rem = 2;
        out.rem1 = opp_base0 + cap_pawn_sq;
    } else {  // FLAG_CASTLING
        const bool ks = to_sq > from_sq;
        const int r_from = side_before ? (ks ? 63 : 56) : (ks ? 7 : 0);
        const int r_to = side_before ? (ks ? 61 : 59) : (ks ? 5 : 3);
        const int r_base = (side_before ? 384 : 0) + (ROOK << 6);
        out.n_rem = 2;
        out.n_add = 2;
        out.rem1 = r_base + r_from;
        out.add1 = r_base + r_to;
    }
    return out;
}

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

void populate_network_derived(NnueNetwork& net) {
    const bool hm = (net.flags & NNUE_FLAG_HORIZONTAL_MIRROR) != 0;
    net.needs_king_refresh = (net.input_buckets > 1) || hm;
    net.finny_slots_per_persp = net.needs_king_refresh ? (net.input_buckets * (hm ? 2 : 1)) : 0;
    const size_t hl = size_t(net.hidden_size);
    const int16_t* base_l0w = net.l0w.get();
    for (int sq = 0; sq < 64; ++sq) {
        const uint8_t kb = net.kb_map64[size_t(sq)];
        if (hm) {
            const uint8_t flip = ((sq & 7) > 3) ? 1u : 0u;
            net.kb_hm_map64[size_t(sq)] = uint8_t((kb << 1) | flip);
        } else {
            net.kb_hm_map64[size_t(sq)] = kb;
        }
        // Precomputed per-perspective direct l0w row base & sq_xor indexed by raw king square.
        const int flip_w = (hm && (sq & 7) > 3) ? 7 : 0;
        net.l0w_persp_base[0][size_t(sq)] = base_l0w + size_t(kb) * 768 * hl;
        net.sq_xor_persp[0][size_t(sq)] = uint8_t(flip_w);

        const int sq_b = sq ^ 56;
        const uint8_t kb_b = net.kb_map64[size_t(sq_b)];
        const int flip_b = (hm && (sq_b & 7) > 3) ? 7 : 0;
        net.l0w_persp_base[1][size_t(sq)] = base_l0w + size_t(kb_b) * 768 * hl;
        net.sq_xor_persp[1][size_t(sq)] = uint8_t(56 ^ flip_b);
    }
    const int ob = net.output_buckets;
    const int divisor = (32 + ob - 1) / ob;
    for (int pc = 0; pc <= 64; ++pc) {
        int b = pc > 2 ? (pc - 2) / divisor : 0;
        if (b >= ob) b = ob - 1;
        net.out_bucket_lut[size_t(pc)] = uint8_t(b);
    }
    net.is_standard_quant = (net.qa == DEFAULT_NNUE_QA &&
                             net.qb == DEFAULT_NNUE_QB &&
                             net.scale == DEFAULT_NNUE_SCALE);
    net.div_qa = NnueFastDiv::make(int64_t(net.qa));
    net.div_qa_qb = NnueFastDiv::make(int64_t(net.qa) * int64_t(net.qb));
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

template <int HL>
inline int resolve_hl(int runtime_hl) {
    if constexpr (HL > 0) return HL;
    else return runtime_hl;
}

inline void prefetch_l0w_row_2(const int16_t* row) {
#if defined(__AVX2__) || defined(__AVX512F__)
    __builtin_prefetch(row, 0, 3);
    __builtin_prefetch(row + 32, 0, 3);
#else
    (void)row;
#endif
}

// Compile-time perspective setup (zero runtime persp branches, direct LUT lookup).
template <int PERSP>
inline void persp_setup_c(const Position& pos, const NnueState& st,
                          const int16_t*& l0w_kb_out, int& sq_xor_out) {
    if (!st.needs_king_refresh) {
        l0w_kb_out = st.l0w;
        sq_xor_out = (PERSP == 0) ? 0 : 56;
        return;
    }
    const Bitboard kbb = pos.pieces[PERSP == 0 ? 5 : 11];
    const int ksq = kbb ? lsb(kbb) : 0;
    if constexpr (PERSP == 0) {
        l0w_kb_out = st.l0w_wk[ksq];
        sq_xor_out = int(st.xor_wk[ksq]);
    } else {
        l0w_kb_out = st.l0w_bk[ksq];
        sq_xor_out = int(st.xor_bk[ksq]);
    }
}

template <int HL, int PERSP>
inline const int16_t* feat_row_c(const int16_t* l0w_kb, int raw_feat, int sq_xor, int runtime_hl) {
    const int hl = resolve_hl<HL>(runtime_hl);
    if constexpr (PERSP == 0) {
        return l0w_kb + size_t(raw_feat ^ sq_xor) * size_t(hl);
    } else {
        const int swapped = raw_feat < 384 ? (raw_feat + 384) : (raw_feat - 384);
        return l0w_kb + size_t(swapped ^ sq_xor) * size_t(hl);
    }
}

// Runtime perspective helpers (for ensure_perspective_impl / refresh_perspective).
inline void persp_setup_rt(const Position& pos, int persp, const NnueState& st,
                           const int16_t*& l0w_kb_out, int& sq_xor_out) {
    if (persp == 0) persp_setup_c<0>(pos, st, l0w_kb_out, sq_xor_out);
    else persp_setup_c<1>(pos, st, l0w_kb_out, sq_xor_out);
}

template <int HL>
inline const int16_t* feat_row_rt(const int16_t* l0w_kb, int persp, int raw_feat, int sq_xor, int runtime_hl) {
    return (persp == 0) ? feat_row_c<HL, 0>(l0w_kb, raw_feat, sq_xor, runtime_hl)
                        : feat_row_c<HL, 1>(l0w_kb, raw_feat, sq_xor, runtime_hl);
}

// ---- SIMD / Scalar Kernels (all buffers 64B-aligned, hl % 16 == 0) ----

template <int HL>
inline void copy_i16(int16_t* __restrict dst, const int16_t* __restrict src, int runtime_hl) {
    const int hl = resolve_hl<HL>(runtime_hl);
#if defined(NNUE_USE_AVX512)
    int i = 0;
    if constexpr (HL == 256 || HL == 512) {
#pragma GCC unroll 1
        for (; i < hl; i += 128) {
            _mm512_store_si512(dst + i, _mm512_load_si512(src + i));
            _mm512_store_si512(dst + i + 32, _mm512_load_si512(src + i + 32));
            _mm512_store_si512(dst + i + 64, _mm512_load_si512(src + i + 64));
            _mm512_store_si512(dst + i + 96, _mm512_load_si512(src + i + 96));
        }
        return;
    }
    for (; i + 32 <= hl; i += 32) {
        _mm512_storeu_si512(dst + i, _mm512_loadu_si512(src + i));
    }
    for (; i < hl; i += 16) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i),
                           _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)));
    }
#elif defined(__AVX2__)
    int i = 0;
#pragma GCC unroll 1
    for (; i + 64 <= hl; i += 64) {
        const __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        const __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        const __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), v3);
    }
    if constexpr (HL == 0) {
        for (; i < hl; i += 16) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i),
                               _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)));
        }
    }
#else
    std::memcpy(dst, src, size_t(hl) * sizeof(int16_t));
#endif
}

template <int HL, int N_REM, int N_ADD>
inline void apply_1ply_i16(int16_t* __restrict dst, const int16_t* __restrict src,
                           const int16_t* __restrict r0, const int16_t* __restrict r1,
                           const int16_t* __restrict a0, const int16_t* __restrict a1,
                           int runtime_hl) {
    const int hl = resolve_hl<HL>(runtime_hl);
#if defined(NNUE_USE_AVX512)
    int i = 0;
    if constexpr (HL == 256 || HL == 512) {
#pragma GCC unroll 1
        for (; i < hl; i += 128) {
            auto step = [&](int off) {
                __m512i v = _mm512_sub_epi16(_mm512_load_si512(src + i + off), _mm512_load_si512(r0 + i + off));
                if constexpr (N_REM == 2) v = _mm512_sub_epi16(v, _mm512_load_si512(r1 + i + off));
                v = _mm512_add_epi16(v, _mm512_load_si512(a0 + i + off));
                if constexpr (N_ADD == 2) v = _mm512_add_epi16(v, _mm512_load_si512(a1 + i + off));
                _mm512_store_si512(dst + i + off, v);
            };
            step(0);
            step(32);
            step(64);
            step(96);
        }
        return;
    }
    for (; i + 32 <= hl; i += 32) {
        __m512i v = _mm512_sub_epi16(_mm512_loadu_si512(src + i), _mm512_loadu_si512(r0 + i));
        if constexpr (N_REM == 2) v = _mm512_sub_epi16(v, _mm512_loadu_si512(r1 + i));
        v = _mm512_add_epi16(v, _mm512_loadu_si512(a0 + i));
        if constexpr (N_ADD == 2) v = _mm512_add_epi16(v, _mm512_loadu_si512(a1 + i));
        _mm512_storeu_si512(dst + i, v);
    }
    for (; i < hl; i += 16) {
        __m256i v = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)),
                                     _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i)));
        if constexpr (N_REM == 2) v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i)));
        v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
        if constexpr (N_ADD == 2) v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#elif defined(__AVX2__)
    int i = 0;
#pragma GCC unroll 1
    for (; i + 64 <= hl; i += 64) {
        auto step = [&](int off) {
            __m256i v = _mm256_sub_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + off)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i + off)));
            if constexpr (N_REM == 2)
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i + off)));
            v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + off)));
            if constexpr (N_ADD == 2)
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i + off)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + off), v);
        };
        step(0);
        step(16);
        step(32);
        step(48);
    }
    if constexpr (HL == 0) {
        for (; i < hl; i += 16) {
            __m256i v = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)),
                                         _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i)));
            if constexpr (N_REM == 2) v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i)));
            v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
            if constexpr (N_ADD == 2) v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
    }
#else
    for (int i = 0; i < hl; ++i) {
        uint16_t v = uint16_t(src[i]) - uint16_t(r0[i]);
        if constexpr (N_REM == 2) v = uint16_t(v - uint16_t(r1[i]));
        v = uint16_t(v + uint16_t(a0[i]));
        if constexpr (N_ADD == 2) v = uint16_t(v + uint16_t(a1[i]));
        dst[i] = int16_t(v);
    }
#endif
    (void)r1;
    (void)a1;
}

template <int HL, bool WRITE_SECOND>
inline void apply_diff_rows_i16(int16_t* __restrict dst, int16_t* dst2,
                                const int16_t* base_in,
                                const int16_t* const* rem_rows, int n_rem,
                                const int16_t* const* add_rows, int n_add,
                                int runtime_hl) {
    const int hl = resolve_hl<HL>(runtime_hl);
#if defined(NNUE_USE_AVX512)
    int i = 0;
    if constexpr (HL == 256 || HL == 512) {
#pragma GCC unroll 1
        for (; i < hl; i += 256) {
            __m512i v0 = _mm512_load_si512(base_in + i);
            __m512i v1 = _mm512_load_si512(base_in + i + 32);
            __m512i v2 = _mm512_load_si512(base_in + i + 64);
            __m512i v3 = _mm512_load_si512(base_in + i + 96);
            __m512i v4 = _mm512_load_si512(base_in + i + 128);
            __m512i v5 = _mm512_load_si512(base_in + i + 160);
            __m512i v6 = _mm512_load_si512(base_in + i + 192);
            __m512i v7 = _mm512_load_si512(base_in + i + 224);
            for (int f = 0; f < n_rem; ++f) {
                const int16_t* row = rem_rows[f] + i;
                v0 = _mm512_sub_epi16(v0, _mm512_load_si512(row));
                v1 = _mm512_sub_epi16(v1, _mm512_load_si512(row + 32));
                v2 = _mm512_sub_epi16(v2, _mm512_load_si512(row + 64));
                v3 = _mm512_sub_epi16(v3, _mm512_load_si512(row + 96));
                v4 = _mm512_sub_epi16(v4, _mm512_load_si512(row + 128));
                v5 = _mm512_sub_epi16(v5, _mm512_load_si512(row + 160));
                v6 = _mm512_sub_epi16(v6, _mm512_load_si512(row + 192));
                v7 = _mm512_sub_epi16(v7, _mm512_load_si512(row + 224));
            }
            for (int f = 0; f < n_add; ++f) {
                const int16_t* row = add_rows[f] + i;
                v0 = _mm512_add_epi16(v0, _mm512_load_si512(row));
                v1 = _mm512_add_epi16(v1, _mm512_load_si512(row + 32));
                v2 = _mm512_add_epi16(v2, _mm512_load_si512(row + 64));
                v3 = _mm512_add_epi16(v3, _mm512_load_si512(row + 96));
                v4 = _mm512_add_epi16(v4, _mm512_load_si512(row + 128));
                v5 = _mm512_add_epi16(v5, _mm512_load_si512(row + 160));
                v6 = _mm512_add_epi16(v6, _mm512_load_si512(row + 192));
                v7 = _mm512_add_epi16(v7, _mm512_load_si512(row + 224));
            }
            _mm512_store_si512(dst + i, v0);
            _mm512_store_si512(dst + i + 32, v1);
            _mm512_store_si512(dst + i + 64, v2);
            _mm512_store_si512(dst + i + 96, v3);
            _mm512_store_si512(dst + i + 128, v4);
            _mm512_store_si512(dst + i + 160, v5);
            _mm512_store_si512(dst + i + 192, v6);
            _mm512_store_si512(dst + i + 224, v7);
            if constexpr (WRITE_SECOND) {
                _mm512_store_si512(dst2 + i, v0);
                _mm512_store_si512(dst2 + i + 32, v1);
                _mm512_store_si512(dst2 + i + 64, v2);
                _mm512_store_si512(dst2 + i + 96, v3);
                _mm512_store_si512(dst2 + i + 128, v4);
                _mm512_store_si512(dst2 + i + 160, v5);
                _mm512_store_si512(dst2 + i + 192, v6);
                _mm512_store_si512(dst2 + i + 224, v7);
            }
        }
        return;
    }
    for (; i + 128 <= hl; i += 128) {
        __m512i v0 = _mm512_loadu_si512(base_in + i);
        __m512i v1 = _mm512_loadu_si512(base_in + i + 32);
        __m512i v2 = _mm512_loadu_si512(base_in + i + 64);
        __m512i v3 = _mm512_loadu_si512(base_in + i + 96);
        for (int f = 0; f < n_rem; ++f) {
            const int16_t* row = rem_rows[f] + i;
            v0 = _mm512_sub_epi16(v0, _mm512_loadu_si512(row));
            v1 = _mm512_sub_epi16(v1, _mm512_loadu_si512(row + 32));
            v2 = _mm512_sub_epi16(v2, _mm512_loadu_si512(row + 64));
            v3 = _mm512_sub_epi16(v3, _mm512_loadu_si512(row + 96));
        }
        for (int f = 0; f < n_add; ++f) {
            const int16_t* row = add_rows[f] + i;
            v0 = _mm512_add_epi16(v0, _mm512_loadu_si512(row));
            v1 = _mm512_add_epi16(v1, _mm512_loadu_si512(row + 32));
            v2 = _mm512_add_epi16(v2, _mm512_loadu_si512(row + 64));
            v3 = _mm512_add_epi16(v3, _mm512_loadu_si512(row + 96));
        }
        _mm512_storeu_si512(dst + i, v0);
        _mm512_storeu_si512(dst + i + 32, v1);
        _mm512_storeu_si512(dst + i + 64, v2);
        _mm512_storeu_si512(dst + i + 96, v3);
        if constexpr (WRITE_SECOND) {
            _mm512_storeu_si512(dst2 + i, v0);
            _mm512_storeu_si512(dst2 + i + 32, v1);
            _mm512_storeu_si512(dst2 + i + 64, v2);
            _mm512_storeu_si512(dst2 + i + 96, v3);
        }
    }
    for (; i < hl; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i));
        for (int f = 0; f < n_rem; ++f)
            v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(rem_rows[f] + i)));
        for (int f = 0; f < n_add; ++f)
            v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_rows[f] + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
        if constexpr (WRITE_SECOND) _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i), v);
    }
#elif defined(__AVX2__)
    int i = 0;
#pragma GCC unroll 1
    for (; i + 128 <= hl; i += 128) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 48));
        __m256i v4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 64));
        __m256i v5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 80));
        __m256i v6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 96));
        __m256i v7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 112));
        for (int f = 0; f < n_rem; ++f) {
            const int16_t* row = rem_rows[f] + i;
            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(row)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 48)));
            v4 = _mm256_sub_epi16(v4, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 64)));
            v5 = _mm256_sub_epi16(v5, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 80)));
            v6 = _mm256_sub_epi16(v6, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 96)));
            v7 = _mm256_sub_epi16(v7, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 112)));
        }
        for (int f = 0; f < n_add; ++f) {
            const int16_t* row = add_rows[f] + i;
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
        if constexpr (WRITE_SECOND) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i), v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 48), v3);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 64), v4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 80), v5);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 96), v6);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 112), v7);
        }
    }
    if constexpr (HL == 0) {
        for (; i < hl; i += 16) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i));
            for (int f = 0; f < n_rem; ++f)
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(rem_rows[f] + i)));
            for (int f = 0; f < n_add; ++f)
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_rows[f] + i)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
            if constexpr (WRITE_SECOND) _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i), v);
        }
    }
#else
    for (int i = 0; i < hl; ++i) {
        uint16_t v = uint16_t(base_in[i]);
        for (int f = 0; f < n_rem; ++f) v = uint16_t(v - uint16_t(rem_rows[f][i]));
        for (int f = 0; f < n_add; ++f) v = uint16_t(v + uint16_t(add_rows[f][i]));
        dst[i] = int16_t(v);
        if constexpr (WRITE_SECOND) dst2[i] = int16_t(v);
    }
#endif
    (void)dst2;
}

#if defined(__AVX2__)
[[gnu::always_inline]] inline __m256i madd_acc_i16_256(__m256i sum, __m256i a, __m256i b) {
#if defined(__AVXVNNI__)
#if defined(__GNUC__) && !defined(__clang__)
    // Inline asm prevents GCC 12.2 LRA tied-operand bug that emits 8 bogus YMM copies/iter.
    asm("%{vex%} vpdpwssd %2, %1, %0" : "+x"(sum) : "x"(a), "x"(b));
    return sum;
#else
    return _mm256_dpwssd_avx_epi32(sum, a, b);
#endif
#else
    return _mm256_add_epi32(sum, _mm256_madd_epi16(a, b));
#endif
}

[[gnu::always_inline]] inline int64_t hsum_epi32_to_i64_256(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    const __m256i lo64 = _mm256_cvtepi32_epi64(lo);
    const __m256i hi64 = _mm256_cvtepi32_epi64(hi);
    const __m256i s64 = _mm256_add_epi64(lo64, hi64);
    const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(s64), _mm256_extracti128_si256(s64, 1));
    return _mm_cvtsi128_si64(s2) + _mm_extract_epi64(s2, 1);
}

// Clamps (a0, a1) to [0, 255] via Port 5 (VPACKUSWB + VPUNPCKLBW/HBW) when QA255=true,
// freeing Ports 0/1 exclusively for VPMULLW + VPDPWSSD!
template <bool QA255>
[[gnu::always_inline]] inline void clamp_pair_256(__m256i a0, __m256i a1, __m256i zero, __m256i qa_v,
                                                  __m256i& c0, __m256i& c1) {
    if constexpr (QA255) {
        const __m256i p = _mm256_packus_epi16(a0, a1);
        c0 = _mm256_unpacklo_epi8(p, zero);
        c1 = _mm256_unpackhi_epi8(p, zero);
        (void)qa_v;
    } else {
        c0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), qa_v);
        c1 = _mm256_min_epi16(_mm256_max_epi16(a1, zero), qa_v);
    }
}

// Port-0/1 clamp pair (VPMAXSW + VPMINSW) for 3:1 hybrid Port-5/Port-01 balancing under AVX-VNNI.
[[gnu::always_inline]] inline void clamp_pair_p01_256(__m256i a0, __m256i a1, __m256i zero, __m256i qa_v,
                                                      __m256i& c0, __m256i& c1) {
    c0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), qa_v);
    c1 = _mm256_min_epi16(_mm256_max_epi16(a1, zero), qa_v);
}
#endif

#if defined(NNUE_USE_AVX512)
[[gnu::always_inline]] inline __m512i madd_acc_i16_512(__m512i sum, __m512i a, __m512i b) {
#if defined(__AVX512VNNI__)
    return _mm512_dpwssd_epi32(sum, a, b);
#else
    return _mm512_add_epi32(sum, _mm512_madd_epi16(a, b));
#endif
}

[[gnu::always_inline]] inline int64_t hsum_epi32_to_i64_512(__m512i v) {
    const __m256i lo = _mm512_castsi512_si256(v);
    const __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    return hsum_epi32_to_i64_256(lo) + hsum_epi32_to_i64_256(hi);
}

template <bool QA255>
[[gnu::always_inline]] inline void clamp_pair_512(__m512i a0, __m512i a1, __m512i zero, __m512i qa_v,
                                                  __m512i& c0, __m512i& c1) {
    if constexpr (QA255) {
        const __m512i p = _mm512_packus_epi16(a0, a1);
        c0 = _mm512_unpacklo_epi8(p, zero);
        c1 = _mm512_unpackhi_epi8(p, zero);
        (void)qa_v;
    } else {
        c0 = _mm512_min_epi16(_mm512_max_epi16(a0, zero), qa_v);
        c1 = _mm512_min_epi16(_mm512_max_epi16(a1, zero), qa_v);
    }
}

template <int HL, bool QA255>
[[gnu::always_inline]] inline void screlu_dot_half_512(const int16_t* __restrict acc, const int16_t* __restrict w,
                                                       int runtime_hl, __m512i zero, __m512i qa_v,
                                                       __m512i& s0, __m512i& s1, __m512i& s2, __m512i& s3) {
    const int hl = resolve_hl<HL>(runtime_hl);
    int i = 0;
    if constexpr (HL == 256 || HL == 512) {
#pragma GCC unroll 1
        for (; i < hl; i += 128) {
            __m512i c0, c1;
            clamp_pair_512<QA255>(_mm512_load_si512(acc + i), _mm512_load_si512(acc + i + 32), zero, qa_v, c0, c1);
            s0 = madd_acc_i16_512(s0, _mm512_mullo_epi16(c0, _mm512_load_si512(w + i)), c0);
            s1 = madd_acc_i16_512(s1, _mm512_mullo_epi16(c1, _mm512_load_si512(w + i + 32)), c1);
            clamp_pair_512<QA255>(_mm512_load_si512(acc + i + 64), _mm512_load_si512(acc + i + 96), zero, qa_v, c0, c1);
            s2 = madd_acc_i16_512(s2, _mm512_mullo_epi16(c0, _mm512_load_si512(w + i + 64)), c0);
            s3 = madd_acc_i16_512(s3, _mm512_mullo_epi16(c1, _mm512_load_si512(w + i + 96)), c1);
        }
        return;
    }
#pragma GCC unroll 1
    for (; i + 128 <= hl; i += 128) {
        __m512i c0, c1;
        clamp_pair_512<QA255>(_mm512_loadu_si512(acc + i), _mm512_loadu_si512(acc + i + 32), zero, qa_v, c0, c1);
        s0 = madd_acc_i16_512(s0, _mm512_mullo_epi16(c0, _mm512_loadu_si512(w + i)), c0);
        s1 = madd_acc_i16_512(s1, _mm512_mullo_epi16(c1, _mm512_loadu_si512(w + i + 32)), c1);
        clamp_pair_512<QA255>(_mm512_loadu_si512(acc + i + 64), _mm512_loadu_si512(acc + i + 96), zero, qa_v, c0, c1);
        s2 = madd_acc_i16_512(s2, _mm512_mullo_epi16(c0, _mm512_loadu_si512(w + i + 64)), c0);
        s3 = madd_acc_i16_512(s3, _mm512_mullo_epi16(c1, _mm512_loadu_si512(w + i + 96)), c1);
    }
    for (; i + 32 <= hl; i += 32) {
        const __m512i c = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(acc + i), zero), qa_v);
        s0 = madd_acc_i16_512(s0, _mm512_mullo_epi16(c, _mm512_loadu_si512(w + i)), c);
    }
    if (i < hl) {
        const __m256i z2 = _mm256_setzero_si256();
        const __m256i q2 = _mm512_castsi512_si256(qa_v);
        const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        const __m256i c0 = _mm256_min_epi16(_mm256_max_epi16(a0, z2), q2);
        const __m256i cw0 = _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i)));
        s0 = _mm512_add_epi32(s0, _mm512_zextsi256_si512(_mm256_madd_epi16(cw0, c0)));
    }
}

// Single-loop interleaved dual-perspective SCReLU dot (AVX-512).
template <int HL, bool QA255>
[[gnu::hot, gnu::noinline]] int64_t screlu_dot_both_512(
    const int16_t* __restrict stm, const int16_t* __restrict ntm,
    const int16_t* __restrict w_stm, const int16_t* __restrict w_ntm,
    int runtime_hl, int qa) {
    const int hl = resolve_hl<HL>(runtime_hl);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qa_v = _mm512_set1_epi16(int16_t(qa));
    __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512();
    __m512i s2 = _mm512_setzero_si512(), s3 = _mm512_setzero_si512();
    int i = 0;
    if constexpr (HL == 256 || HL == 512) {
#pragma GCC unroll 1
        for (; i < hl; i += 64) {
            __m512i c0, c1;
            clamp_pair_512<QA255>(_mm512_load_si512(stm + i), _mm512_load_si512(stm + i + 32), zero, qa_v, c0, c1);
            s0 = madd_acc_i16_512(s0, _mm512_mullo_epi16(c0, _mm512_load_si512(w_stm + i)), c0);
            s1 = madd_acc_i16_512(s1, _mm512_mullo_epi16(c1, _mm512_load_si512(w_stm + i + 32)), c1);
            clamp_pair_512<QA255>(_mm512_load_si512(ntm + i), _mm512_load_si512(ntm + i + 32), zero, qa_v, c0, c1);
            s2 = madd_acc_i16_512(s2, _mm512_mullo_epi16(c0, _mm512_load_si512(w_ntm + i)), c0);
            s3 = madd_acc_i16_512(s3, _mm512_mullo_epi16(c1, _mm512_load_si512(w_ntm + i + 32)), c1);
        }
        return hsum_epi32_to_i64_512(_mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3)));
    }
    screlu_dot_half_512<HL, QA255>(stm, w_stm, hl, zero, qa_v, s0, s1, s2, s3);
    screlu_dot_half_512<HL, QA255>(ntm, w_ntm, hl, zero, qa_v, s0, s1, s2, s3);
    return hsum_epi32_to_i64_512(_mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3)));
}

template <int HL, int N_REM, int N_ADD, bool QA255>
[[gnu::always_inline]] inline void fused_update_screlu_half_512(
    int16_t* __restrict dst, const int16_t* __restrict src,
    const int16_t* __restrict r0, const int16_t* __restrict r1,
    const int16_t* __restrict a0, const int16_t* __restrict a1,
    const int16_t* __restrict w, int runtime_hl,
    __m512i zero, __m512i qa_v,
    __m512i& s0, __m512i& s1, __m512i& s2, __m512i& s3) {
    const int hl = resolve_hl<HL>(runtime_hl);
    if constexpr (HL == 256 || HL == 512) {
#pragma GCC unroll 1
        for (int i = 0; i < hl; i += 128) {
            auto load_upd = [&](int off) -> __m512i {
                __m512i v = _mm512_sub_epi16(_mm512_load_si512(src + i + off), _mm512_load_si512(r0 + i + off));
                if constexpr (N_REM == 2) v = _mm512_sub_epi16(v, _mm512_load_si512(r1 + i + off));
                v = _mm512_add_epi16(v, _mm512_load_si512(a0 + i + off));
                if constexpr (N_ADD == 2) v = _mm512_add_epi16(v, _mm512_load_si512(a1 + i + off));
                _mm512_store_si512(dst + i + off, v);
                return v;
            };
            __m512i c0, c1;
            const __m512i v0 = load_upd(0);
            const __m512i v1 = load_upd(32);
            clamp_pair_512<QA255>(v0, v1, zero, qa_v, c0, c1);
            s0 = madd_acc_i16_512(s0, _mm512_mullo_epi16(c0, _mm512_load_si512(w + i)), c0);
            s1 = madd_acc_i16_512(s1, _mm512_mullo_epi16(c1, _mm512_load_si512(w + i + 32)), c1);

            const __m512i v2 = load_upd(64);
            const __m512i v3 = load_upd(96);
            clamp_pair_512<QA255>(v2, v3, zero, qa_v, c0, c1);
            s2 = madd_acc_i16_512(s2, _mm512_mullo_epi16(c0, _mm512_load_si512(w + i + 64)), c0);
            s3 = madd_acc_i16_512(s3, _mm512_mullo_epi16(c1, _mm512_load_si512(w + i + 96)), c1);
        }
        return;
    }
    apply_1ply_i16<HL, N_REM, N_ADD>(dst, src, r0, r1, a0, a1, hl);
    screlu_dot_half_512<HL, QA255>(dst, w, hl, zero, qa_v, s0, s1, s2, s3);
    (void)r1;
    (void)a1;
}
#endif  // NNUE_USE_AVX512

#if defined(__AVX2__)
// Single-perspective SCReLU dot using 3:1 hybrid Port-5/Port-01 clamp under AVX-VNNI
// (balances p5=9 uops vs p01=20/2=10 cyc per 8 vectors = 1.25 cyc/vec floor).
template <int HL, bool QA255>
[[gnu::always_inline]] inline void screlu_dot_half_256(const int16_t* __restrict acc, const int16_t* __restrict w,
                                                       int runtime_hl, __m256i zero, __m256i qa_v,
                                                       __m256i& s0, __m256i& s1, __m256i& s2, __m256i& s3) {
    const int hl = resolve_hl<HL>(runtime_hl);
    int i = 0;
#pragma GCC unroll 1
    for (; i + 128 <= hl; i += 128) {
        __m256i c0, c1;
        clamp_pair_256<QA255>(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i)),
                              _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16)),
                              zero, qa_v, c0, c1);
        s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))), c0);
        s1 = madd_acc_i16_256(s1, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16))), c1);

        clamp_pair_256<QA255>(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 32)),
                              _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 48)),
                              zero, qa_v, c0, c1);
        s2 = madd_acc_i16_256(s2, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32))), c0);
        s3 = madd_acc_i16_256(s3, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48))), c1);

        clamp_pair_256<QA255>(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 64)),
                              _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 80)),
                              zero, qa_v, c0, c1);
        s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 64))), c0);
        s1 = madd_acc_i16_256(s1, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 80))), c1);

#if defined(__AVXVNNI__)
        clamp_pair_p01_256(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 96)),
                           _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 112)),
                           zero, qa_v, c0, c1);
#else
        clamp_pair_256<QA255>(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 96)),
                              _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 112)),
                              zero, qa_v, c0, c1);
#endif
        s2 = madd_acc_i16_256(s2, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 96))), c0);
        s3 = madd_acc_i16_256(s3, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 112))), c1);
    }
    if constexpr (HL == 0) {
        for (; i + 64 <= hl; i += 64) {
            __m256i c0, c1;
            clamp_pair_256<QA255>(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i)),
                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16)),
                                  zero, qa_v, c0, c1);
            s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))), c0);
            s1 = madd_acc_i16_256(s1, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16))), c1);

            clamp_pair_256<QA255>(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 32)),
                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 48)),
                                  zero, qa_v, c0, c1);
            s2 = madd_acc_i16_256(s2, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32))), c0);
            s3 = madd_acc_i16_256(s3, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48))), c1);
        }
        for (; i < hl; i += 16) {
            const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
            const __m256i c0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), qa_v);
            s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))), c0);
        }
    }
}

// Shared out-of-line single-perspective SCReLU dot (deduplicates ensure_and_screlu_persp_256 & Finny exact hit).
template <int HL, bool QA255>
[[gnu::noinline]] int64_t screlu_dot_half_256_call(const int16_t* __restrict acc, const int16_t* __restrict w,
                                                   int runtime_hl, int qa) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa_v = _mm256_set1_epi16(int16_t(qa));
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
    screlu_dot_half_256<HL, QA255>(acc, w, runtime_hl, zero, qa_v, s0, s1, s2, s3);
    return hsum_epi32_to_i64_256(_mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)));
}

// Single-loop interleaved dual-perspective SCReLU dot (8-vector 3:1 hybrid clamp under AVX-VNNI).
template <int HL, bool QA255>
[[gnu::hot, gnu::noinline]] int64_t screlu_dot_both_256(
    const int16_t* __restrict stm, const int16_t* __restrict ntm,
    const int16_t* __restrict w_stm, const int16_t* __restrict w_ntm,
    int runtime_hl, int qa) {
    const int hl = resolve_hl<HL>(runtime_hl);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa_v = _mm256_set1_epi16(int16_t(qa));
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
    int i = 0;
#pragma GCC unroll 1
    for (; i + 64 <= hl; i += 64) {
        __m256i c0, c1;
        clamp_pair_256<QA255>(_mm256_load_si256(reinterpret_cast<const __m256i*>(stm + i)),
                              _mm256_load_si256(reinterpret_cast<const __m256i*>(stm + i + 16)),
                              zero, qa_v, c0, c1);
        s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_stm + i))), c0);
        s1 = madd_acc_i16_256(s1, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_stm + i + 16))), c1);

        clamp_pair_256<QA255>(_mm256_load_si256(reinterpret_cast<const __m256i*>(stm + i + 32)),
                              _mm256_load_si256(reinterpret_cast<const __m256i*>(stm + i + 48)),
                              zero, qa_v, c0, c1);
        s2 = madd_acc_i16_256(s2, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_stm + i + 32))), c0);
        s3 = madd_acc_i16_256(s3, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_stm + i + 48))), c1);

        clamp_pair_256<QA255>(_mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i)),
                              _mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i + 16)),
                              zero, qa_v, c0, c1);
        s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ntm + i))), c0);
        s1 = madd_acc_i16_256(s1, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ntm + i + 16))), c1);

#if defined(__AVXVNNI__)
        clamp_pair_p01_256(_mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i + 32)),
                           _mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i + 48)),
                           zero, qa_v, c0, c1);
#else
        clamp_pair_256<QA255>(_mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i + 32)),
                              _mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i + 48)),
                              zero, qa_v, c0, c1);
#endif
        s2 = madd_acc_i16_256(s2, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ntm + i + 32))), c0);
        s3 = madd_acc_i16_256(s3, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ntm + i + 48))), c1);
    }
    if constexpr (HL == 0) {
        for (; i < hl; i += 16) {
            const __m256i cs = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(stm + i)), zero), qa_v);
            s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(cs, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_stm + i))), cs);
            const __m256i cn = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ntm + i)), zero), qa_v);
            s2 = madd_acc_i16_256(s2, _mm256_mullo_epi16(cn, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ntm + i))), cn);
        }
    }
    return hsum_epi32_to_i64_256(_mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)));
}

// Compact 4-accumulator fused 1-ply update + store + Port-5 VPACKUSWB SCReLU dot.
template <int HL, int N_REM, int N_ADD, bool QA255>
[[gnu::always_inline]] inline void fused_update_screlu_half_256(
    int16_t* __restrict dst, const int16_t* __restrict src,
    const int16_t* __restrict r0, const int16_t* __restrict r1,
    const int16_t* __restrict a0, const int16_t* __restrict a1,
    const int16_t* __restrict w, int runtime_hl,
    __m256i zero, __m256i qa_v,
    __m256i& s0, __m256i& s1, __m256i& s2, __m256i& s3) {
    const int hl = resolve_hl<HL>(runtime_hl);
    int i = 0;
#pragma GCC unroll 1
    for (; i + 64 <= hl; i += 64) {
        auto load_upd = [&](int off) -> __m256i {
            __m256i v = _mm256_sub_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + off)),
                _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i + off)));
            if constexpr (N_REM == 2)
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i + off)));
            v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + off)));
            if constexpr (N_ADD == 2)
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i + off)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + off), v);
            return v;
        };
        __m256i c0, c1;
        const __m256i v0 = load_upd(0);
        const __m256i v1 = load_upd(16);
        clamp_pair_256<QA255>(v0, v1, zero, qa_v, c0, c1);
        s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))), c0);
        s1 = madd_acc_i16_256(s1, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16))), c1);

        const __m256i v2 = load_upd(32);
        const __m256i v3 = load_upd(48);
        clamp_pair_256<QA255>(v2, v3, zero, qa_v, c0, c1);
        s2 = madd_acc_i16_256(s2, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32))), c0);
        s3 = madd_acc_i16_256(s3, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48))), c1);
    }
    if constexpr (HL == 0) {
        for (; i < hl; i += 16) {
            __m256i v = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)),
                                         _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i)));
            if constexpr (N_REM == 2) v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + i)));
            v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
            if constexpr (N_ADD == 2) v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
            const __m256i c0 = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa_v);
            s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))), c0);
        }
    }
    (void)r1;
    (void)a1;
}

// Fused Finny/l0b diff refresh + dual-store + SCReLU dot in a single 4-YMM tiled pass (0 reload!).
template <int HL, bool WRITE_SECOND, bool QA255>
[[gnu::noinline]] int64_t apply_diff_rows_and_screlu_256(
    int16_t* __restrict dst, int16_t* dst2,
    const int16_t* base_in,
    const int16_t* const* rem_rows, int n_rem,
    const int16_t* const* add_rows, int n_add,
    const int16_t* __restrict w, int runtime_hl, int qa) {
    const int hl = resolve_hl<HL>(runtime_hl);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa_v = _mm256_set1_epi16(int16_t(qa));
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
    int i = 0;
    // Fast register-direct path for single-feature swap (common king-bucket toggle!).
    if (n_rem == 1 && n_add == 1) {
        const int16_t* r0 = rem_rows[0];
        const int16_t* a0 = add_rows[0];
#pragma GCC unroll 1
        for (; i + 64 <= hl; i += 64) {
            auto step = [&](int off) -> __m256i {
                __m256i v = _mm256_sub_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + off)),
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i + off)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i + off)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + off), v);
                if constexpr (WRITE_SECOND) _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + off), v);
                return v;
            };
            __m256i c0, c1;
            const __m256i v0 = step(0);
            const __m256i v1 = step(16);
            clamp_pair_256<QA255>(v0, v1, zero, qa_v, c0, c1);
            s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))), c0);
            s1 = madd_acc_i16_256(s1, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16))), c1);
            const __m256i v2 = step(32);
            const __m256i v3 = step(48);
            clamp_pair_256<QA255>(v2, v3, zero, qa_v, c0, c1);
            s2 = madd_acc_i16_256(s2, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32))), c0);
            s3 = madd_acc_i16_256(s3, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48))), c1);
        }
        if constexpr (HL == 0) {
            for (; i < hl; i += 16) {
                __m256i v = _mm256_sub_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i)),
                                             _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
                if constexpr (WRITE_SECOND) _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i), v);
                const __m256i c0 = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa_v);
                s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))), c0);
            }
        }
        return hsum_epi32_to_i64_256(_mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)));
    }

#pragma GCC unroll 1
    for (; i + 128 <= hl; i += 128) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 48));
        __m256i v4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 64));
        __m256i v5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 80));
        __m256i v6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 96));
        __m256i v7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i + 112));
        for (int f = 0; f < n_rem; ++f) {
            const int16_t* row = rem_rows[f] + i;
            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(row)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 48)));
            v4 = _mm256_sub_epi16(v4, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 64)));
            v5 = _mm256_sub_epi16(v5, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 80)));
            v6 = _mm256_sub_epi16(v6, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 96)));
            v7 = _mm256_sub_epi16(v7, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 112)));
        }
        for (int f = 0; f < n_add; ++f) {
            const int16_t* row = add_rows[f] + i;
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
        if constexpr (WRITE_SECOND) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i), v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 48), v3);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 64), v4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 80), v5);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 96), v6);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i + 112), v7);
        }
        __m256i c0, c1;
        clamp_pair_256<QA255>(v0, v1, zero, qa_v, c0, c1);
        s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))), c0);
        s1 = madd_acc_i16_256(s1, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16))), c1);
        clamp_pair_256<QA255>(v2, v3, zero, qa_v, c0, c1);
        s2 = madd_acc_i16_256(s2, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32))), c0);
        s3 = madd_acc_i16_256(s3, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48))), c1);
        clamp_pair_256<QA255>(v4, v5, zero, qa_v, c0, c1);
        s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 64))), c0);
        s1 = madd_acc_i16_256(s1, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 80))), c1);
        clamp_pair_256<QA255>(v6, v7, zero, qa_v, c0, c1);
        s2 = madd_acc_i16_256(s2, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 96))), c0);
        s3 = madd_acc_i16_256(s3, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 112))), c1);
    }
    if constexpr (HL == 0) {
        for (; i < hl; i += 16) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(base_in + i));
            for (int f = 0; f < n_rem; ++f)
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(rem_rows[f] + i)));
            for (int f = 0; f < n_add; ++f)
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(add_rows[f] + i)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
            if constexpr (WRITE_SECOND) _mm256_store_si256(reinterpret_cast<__m256i*>(dst2 + i), v);
            const __m256i c0 = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa_v);
            s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))), c0);
        }
    }
    (void)dst2;
    return hsum_epi32_to_i64_256(_mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)));
}
#endif  // __AVX2__

[[gnu::noinline]] int64_t screlu_dot_scalar_i16(const int16_t* __restrict stm, const int16_t* __restrict ntm,
                                                const int16_t* __restrict w_stm, const int16_t* __restrict w_ntm,
                                                int hl, int qa) {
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

struct MultiPlyStep {
    int16_t* dst;
    const int16_t* r0;
    const int16_t* r1;
    const int16_t* a0;
    const int16_t* a1;
    int8_t n_rem;
    int8_t n_add;
};

template <int HL>
[[gnu::noinline]] void apply_multiplying_chain_i16(const int16_t* __restrict src0,
                                                   const MultiPlyStep* steps, int n_steps,
                                                   int runtime_hl) {
    const int hl = resolve_hl<HL>(runtime_hl);
#if defined(__AVX2__)
    int i = 0;
#pragma GCC unroll 1
    for (; i + 128 <= hl; i += 128) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i + 48));
        __m256i v4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i + 64));
        __m256i v5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i + 80));
        __m256i v6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i + 96));
        __m256i v7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i + 112));
        for (int s = 0; s < n_steps; ++s) {
            const MultiPlyStep& stp = steps[s];
            const int16_t* r0 = stp.r0 + i;
            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + 48)));
            v4 = _mm256_sub_epi16(v4, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + 64)));
            v5 = _mm256_sub_epi16(v5, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + 80)));
            v6 = _mm256_sub_epi16(v6, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + 96)));
            v7 = _mm256_sub_epi16(v7, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + 112)));
            if (stp.n_rem == 2) {
                const int16_t* r1 = stp.r1 + i;
                v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1)));
                v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + 16)));
                v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + 32)));
                v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + 48)));
                v4 = _mm256_sub_epi16(v4, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + 64)));
                v5 = _mm256_sub_epi16(v5, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + 80)));
                v6 = _mm256_sub_epi16(v6, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + 96)));
                v7 = _mm256_sub_epi16(v7, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + 112)));
            }
            const int16_t* a0 = stp.a0 + i;
            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + 48)));
            v4 = _mm256_add_epi16(v4, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + 64)));
            v5 = _mm256_add_epi16(v5, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + 80)));
            v6 = _mm256_add_epi16(v6, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + 96)));
            v7 = _mm256_add_epi16(v7, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + 112)));
            if (stp.n_add == 2) {
                const int16_t* a1 = stp.a1 + i;
                v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1)));
                v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + 16)));
                v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + 32)));
                v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + 48)));
                v4 = _mm256_add_epi16(v4, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + 64)));
                v5 = _mm256_add_epi16(v5, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + 80)));
                v6 = _mm256_add_epi16(v6, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + 96)));
                v7 = _mm256_add_epi16(v7, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + 112)));
            }
            int16_t* dst = stp.dst + i;
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst), v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 48), v3);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 64), v4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 80), v5);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 96), v6);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 112), v7);
        }
    }
    if constexpr (HL == 0) {
        for (; i < hl; i += 16) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i));
            for (int s = 0; s < n_steps; ++s) {
                const MultiPlyStep& stp = steps[s];
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(stp.r0 + i)));
                if (stp.n_rem == 2) v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(stp.r1 + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(stp.a0 + i)));
                if (stp.n_add == 2) v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(stp.a1 + i)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(stp.dst + i), v);
            }
        }
    }
#else
    for (int i = 0; i < hl; ++i) {
        uint16_t v = uint16_t(src0[i]);
        for (int s = 0; s < n_steps; ++s) {
            const MultiPlyStep& stp = steps[s];
            v = uint16_t(v - uint16_t(stp.r0[i]));
            if (stp.n_rem == 2) v = uint16_t(v - uint16_t(stp.r1[i]));
            v = uint16_t(v + uint16_t(stp.a0[i]));
            if (stp.n_add == 2) v = uint16_t(v + uint16_t(stp.a1[i]));
            stp.dst[i] = int16_t(v);
        }
    }
#endif
}

#if defined(__AVX2__)
// Fused multi-ply chain + SCReLU dot in a single 4-YMM (64 int16) tiled pass (0 YMM spills,
// writes every intermediate ply for sibling reuse AND feeds live registers straight into SCReLU!).
template <int HL, bool QA255>
[[gnu::noinline]] int64_t apply_multiply_chain_and_screlu_256(
    const int16_t* __restrict src0, const MultiPlyStep* steps, int n_steps,
    const int16_t* __restrict w, int runtime_hl, int qa) {
    const int hl = resolve_hl<HL>(runtime_hl);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa_v = _mm256_set1_epi16(int16_t(qa));
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
    int i = 0;
#pragma GCC unroll 1
    for (; i + 64 <= hl; i += 64) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i + 16));
        __m256i v2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i + 32));
        __m256i v3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i + 48));
        for (int s = 0; s < n_steps; ++s) {
            const MultiPlyStep& stp = steps[s];
            const int16_t* r0 = stp.r0 + i;
            v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0)));
            v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + 16)));
            v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + 32)));
            v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(r0 + 48)));
            if (stp.n_rem == 2) {
                const int16_t* r1 = stp.r1 + i;
                v0 = _mm256_sub_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1)));
                v1 = _mm256_sub_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + 16)));
                v2 = _mm256_sub_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + 32)));
                v3 = _mm256_sub_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(r1 + 48)));
            }
            const int16_t* a0 = stp.a0 + i;
            v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0)));
            v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + 16)));
            v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + 32)));
            v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + 48)));
            if (stp.n_add == 2) {
                const int16_t* a1 = stp.a1 + i;
                v0 = _mm256_add_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1)));
                v1 = _mm256_add_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + 16)));
                v2 = _mm256_add_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + 32)));
                v3 = _mm256_add_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + 48)));
            }
            int16_t* dst = stp.dst + i;
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst), v0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 16), v1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32), v2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 48), v3);
        }
        __m256i c0, c1;
        clamp_pair_256<QA255>(v0, v1, zero, qa_v, c0, c1);
        s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))), c0);
        s1 = madd_acc_i16_256(s1, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16))), c1);
        clamp_pair_256<QA255>(v2, v3, zero, qa_v, c0, c1);
        s2 = madd_acc_i16_256(s2, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32))), c0);
        s3 = madd_acc_i16_256(s3, _mm256_mullo_epi16(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48))), c1);
    }
    if constexpr (HL == 0) {
        for (; i < hl; i += 16) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src0 + i));
            for (int s = 0; s < n_steps; ++s) {
                const MultiPlyStep& stp = steps[s];
                v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(stp.r0 + i)));
                if (stp.n_rem == 2) v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(stp.r1 + i)));
                v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(stp.a0 + i)));
                if (stp.n_add == 2) v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(stp.a1 + i)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(stp.dst + i), v);
            }
            const __m256i c0 = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa_v);
            s0 = madd_acc_i16_256(s0, _mm256_mullo_epi16(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))), c0);
        }
    }
    return hsum_epi32_to_i64_256(_mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)));
}
#endif

// Helper: backward-update plies [eff_ply - 1 down to stop_ply] so siblings hit fast 1-ply incremental.
template <int HL>
[[gnu::noinline]] void backward_update_range(const Position& pos, int eff_ply, int stop_ply, int persp, NnueState& st) {
    if (eff_ply <= stop_ply || (eff_ply - stop_ply) > 4) return;
    const int hl = resolve_hl<HL>(st.hl);
    const uint8_t mask = uint8_t(1u << persp);
    const int16_t* l0w_kb = nullptr;
    int sq_xor = 0;
    persp_setup_rt(pos, persp, st, l0w_kb, sq_xor);
    for (int p = eff_ply - 1; p >= stop_ply; --p) {
        const NnueDirtyEntry& d = st.dirty[p + 1];
        const int16_t* src = st.acc_ptr + size_t(int(st.acc_slot[p + 1][persp]) * 2 + persp) * size_t(hl);
        int16_t* dst = st.acc_ptr + size_t(p * 2 + persp) * size_t(hl);
        if ((d.kflags & NNUE_DIRTY_NULL_FLAG) != 0) {
            copy_i16<HL>(dst, src, hl);
        } else {
            const DecodedDirty dec = decode_dirty_entry(d);
            const int16_t* a0 = feat_row_rt<HL>(l0w_kb, persp, dec.add0, sq_xor, hl);
            const int16_t* r0 = feat_row_rt<HL>(l0w_kb, persp, dec.rem0, sq_xor, hl);
            if (dec.n_rem == 1 && dec.n_add == 1) {
                apply_1ply_i16<HL, 1, 1>(dst, src, a0, nullptr, r0, nullptr, hl);
            } else if (dec.n_rem == 2 && dec.n_add == 1) {
                const int16_t* r1 = feat_row_rt<HL>(l0w_kb, persp, dec.rem1, sq_xor, hl);
                apply_1ply_i16<HL, 1, 2>(dst, src, a0, nullptr, r0, r1, hl);
            } else if (dec.n_rem == 2 && dec.n_add == 2) {
                const int16_t* a1 = feat_row_rt<HL>(l0w_kb, persp, dec.add1, sq_xor, hl);
                const int16_t* r1 = feat_row_rt<HL>(l0w_kb, persp, dec.rem1, sq_xor, hl);
                apply_1ply_i16<HL, 2, 2>(dst, src, a0, a1, r0, r1, hl);
            } else {
                break;
            }
        }
        st.acc_slot[p][persp] = uint8_t(p);
        st.valid[p] = uint8_t(st.valid[p] | mask);
    }
}

template <int HL>
[[gnu::cold, gnu::noinline]] void refresh_perspective_large(const Position& pos, int ply, int persp,
                                                            int16_t* dst, int16_t* f_acc, Bitboard* f_pcs,
                                                            const int16_t* l0w_kb, int sq_xor, NnueState& st) {
    const int hl = resolve_hl<HL>(st.hl);
    const int16_t* add_rows[64];
    int n_add = 0;
    for (int p_idx = 0; p_idx < 12; ++p_idx) {
        Bitboard bb = pos.pieces[p_idx];
        if (!bb) continue;
        const int p_chan = (persp == 0) ? p_idx : (p_idx < 6 ? p_idx + 6 : p_idx - 6);
        const int p_base = p_chan * 64;
        for (; bb; bb &= bb - 1) {
            add_rows[n_add++] = l0w_kb + size_t(p_base + (lsb(bb) ^ sq_xor)) * size_t(hl);
        }
    }
    if (f_acc) {
        apply_diff_rows_i16<HL, true>(dst, f_acc, st.l0b, nullptr, 0, add_rows, n_add, hl);
        std::memcpy(f_pcs, pos.pieces, 12 * sizeof(Bitboard));
    } else {
        apply_diff_rows_i16<HL, false>(dst, nullptr, st.l0b, nullptr, 0, add_rows, n_add, hl);
    }
    st.acc_slot[ply][persp] = uint8_t(ply);
    st.valid[ply] = uint8_t(st.valid[ply] | uint8_t(1u << persp));
}

template <int HL>
[[gnu::noinline]] void refresh_perspective_impl(const Position& pos, int ply, int persp, NnueState& st) {
    const int hl = resolve_hl<HL>(st.hl);
    const int n_active = popcount(pos.occ[2]);
    int16_t* dst = st.acc_ptr + size_t(ply * 2 + persp) * size_t(hl);

    if (!st.needs_king_refresh) {
        const int16_t* l0w = st.l0w;
        const int sq_xor = (persp == 0) ? 0 : 56;
        if (__builtin_expect(n_active > 32, 0)) {
            refresh_perspective_large<HL>(pos, ply, persp, dst, nullptr, nullptr, l0w, sq_xor, st);
            return;
        }
        const int16_t* add_rows[32];
        int n_add = 0;
        for (int p_idx = 0; p_idx < 12; ++p_idx) {
            Bitboard bb = pos.pieces[p_idx];
            if (!bb) continue;
            const int p_chan = (persp == 0) ? p_idx : (p_idx < 6 ? p_idx + 6 : p_idx - 6);
            const int p_base = p_chan * 64;
            for (; bb; bb &= bb - 1) {
                add_rows[n_add++] = l0w + size_t(p_base + (lsb(bb) ^ sq_xor)) * size_t(hl);
            }
        }
        apply_diff_rows_i16<HL, false>(dst, nullptr, st.l0b, nullptr, 0, add_rows, n_add, hl);
        st.acc_slot[ply][persp] = uint8_t(ply);
        st.valid[ply] = uint8_t(st.valid[ply] | uint8_t(1u << persp));
        return;
    }

    const Bitboard kbb = pos.pieces[persp == 0 ? 5 : 11];
    const int ksq = kbb ? lsb(kbb) : 0;
    const int ksq_o = (persp == 0) ? ksq : (ksq ^ 56);
    const int slot = persp * st.finny_slots_per_persp + int(st.kb_hm_map64[size_t(ksq_o)]);
    int16_t* f_acc = st.finny_acc_ptr + size_t(slot) * size_t(hl);
    Bitboard* f_pcs = st.finny_pieces_ptr + size_t(slot) * 12;

    const int16_t* l0w_kb = (persp == 0) ? st.l0w_wk[ksq] : st.l0w_bk[ksq];
    const int sq_xor = (persp == 0) ? int(st.xor_wk[ksq]) : int(st.xor_bk[ksq]);

    if (__builtin_expect(n_active > 32, 0)) {
        refresh_perspective_large<HL>(pos, ply, persp, dst, f_acc, f_pcs, l0w_kb, sq_xor, st);
        return;
    }

    const int16_t* rem_rows[32];
    const int16_t* add_rows[32];
    int n_rem = 0, n_add = 0;
    bool rebuild = false;

    for (int p_idx = 0; p_idx < 12; ++p_idx) {
        const Bitboard old_bb = f_pcs[p_idx];
        const Bitboard new_bb = pos.pieces[p_idx];
        const Bitboard diff = old_bb ^ new_bb;
        if (!diff) continue;
        if (n_rem + n_add + popcount(diff) >= n_active) {
            rebuild = true;
            break;
        }
        const int p_chan = (persp == 0) ? p_idx : (p_idx < 6 ? p_idx + 6 : p_idx - 6);
        const int p_base = p_chan * 64;
        for (Bitboard r = diff & old_bb; r; r &= r - 1) {
            const int16_t* row = l0w_kb + size_t(p_base + (lsb(r) ^ sq_xor)) * size_t(hl);
            prefetch_l0w_row_2(row);
            rem_rows[n_rem++] = row;
        }
        for (Bitboard a = diff & new_bb; a; a &= a - 1) {
            const int16_t* row = l0w_kb + size_t(p_base + (lsb(a) ^ sq_xor)) * size_t(hl);
            prefetch_l0w_row_2(row);
            add_rows[n_add++] = row;
        }
    }

    if (!rebuild && n_rem == 0 && n_add == 0) {
        copy_i16<HL>(dst, f_acc, hl);
    } else {
        if (rebuild) {
            n_add = 0;
            for (int p_idx = 0; p_idx < 12; ++p_idx) {
                Bitboard bb = pos.pieces[p_idx];
                if (!bb) continue;
                const int p_chan = (persp == 0) ? p_idx : (p_idx < 6 ? p_idx + 6 : p_idx - 6);
                const int p_base = p_chan * 64;
                for (; bb; bb &= bb - 1) {
                    add_rows[n_add++] = l0w_kb + size_t(p_base + (lsb(bb) ^ sq_xor)) * size_t(hl);
                }
            }
            apply_diff_rows_i16<HL, true>(dst, f_acc, st.l0b, nullptr, 0, add_rows, n_add, hl);
        } else {
            apply_diff_rows_i16<HL, true>(dst, f_acc, f_acc, rem_rows, n_rem, add_rows, n_add, hl);
        }
        std::memcpy(f_pcs, pos.pieces, 12 * sizeof(Bitboard));
    }

    st.acc_slot[ply][persp] = uint8_t(ply);
    st.valid[ply] = uint8_t(st.valid[ply] | uint8_t(1u << persp));
}

#if defined(__AVX2__)
template <int HL, bool QA255>
[[gnu::cold, gnu::noinline]] int64_t refresh_and_screlu_large_256(
    const Position& pos, int ply, int persp, int16_t* dst, int16_t* f_acc, Bitboard* f_pcs,
    const int16_t* l0w_kb, int sq_xor, const int16_t* __restrict w, NnueState& st) {
    const int hl = resolve_hl<HL>(st.hl);
    const int16_t* add_rows[64];
    int n_add = 0;
    for (int p_idx = 0; p_idx < 12; ++p_idx) {
        Bitboard bb = pos.pieces[p_idx];
        if (!bb) continue;
        const int p_chan = (persp == 0) ? p_idx : (p_idx < 6 ? p_idx + 6 : p_idx - 6);
        const int p_base = p_chan * 64;
        for (; bb; bb &= bb - 1) {
            add_rows[n_add++] = l0w_kb + size_t(p_base + (lsb(bb) ^ sq_xor)) * size_t(hl);
        }
    }
    int64_t dot;
    if (f_acc) {
        dot = apply_diff_rows_and_screlu_256<HL, true, QA255>(
            dst, f_acc, st.l0b, nullptr, 0, add_rows, n_add, w, hl, st.qa);
        std::memcpy(f_pcs, pos.pieces, 12 * sizeof(Bitboard));
    } else {
        dot = apply_diff_rows_and_screlu_256<HL, false, QA255>(
            dst, nullptr, st.l0b, nullptr, 0, add_rows, n_add, w, hl, st.qa);
    }
    st.acc_slot[ply][persp] = uint8_t(ply);
    st.valid[ply] = uint8_t(st.valid[ply] | uint8_t(1u << persp));
    return dot;
}

// Fused Finny/l0b refresh + SCReLU dot (compact [32] stack arrays + early-exit XOR diff).
template <int HL, bool QA255>
[[gnu::noinline]] int64_t refresh_and_screlu_256(
    const Position& pos, int ply, int persp, const int16_t* __restrict w, NnueState& st) {
    const int hl = resolve_hl<HL>(st.hl);
    const int n_active = popcount(pos.occ[2]);
    int16_t* dst = st.acc_ptr + size_t(ply * 2 + persp) * size_t(hl);

    if (!st.needs_king_refresh) {
        const int16_t* l0w = st.l0w;
        const int sq_xor = (persp == 0) ? 0 : 56;
        if (__builtin_expect(n_active > 32, 0)) {
            return refresh_and_screlu_large_256<HL, QA255>(pos, ply, persp, dst, nullptr, nullptr, l0w, sq_xor, w, st);
        }
        const int16_t* add_rows[32];
        int n_add = 0;
        for (int p_idx = 0; p_idx < 12; ++p_idx) {
            Bitboard bb = pos.pieces[p_idx];
            if (!bb) continue;
            const int p_chan = (persp == 0) ? p_idx : (p_idx < 6 ? p_idx + 6 : p_idx - 6);
            const int p_base = p_chan * 64;
            for (; bb; bb &= bb - 1) {
                add_rows[n_add++] = l0w + size_t(p_base + (lsb(bb) ^ sq_xor)) * size_t(hl);
            }
        }
        const int64_t dot = apply_diff_rows_and_screlu_256<HL, false, QA255>(
            dst, nullptr, st.l0b, nullptr, 0, add_rows, n_add, w, hl, st.qa);
        st.acc_slot[ply][persp] = uint8_t(ply);
        st.valid[ply] = uint8_t(st.valid[ply] | uint8_t(1u << persp));
        return dot;
    }

    const Bitboard kbb = pos.pieces[persp == 0 ? 5 : 11];
    const int ksq = kbb ? lsb(kbb) : 0;
    const int ksq_o = (persp == 0) ? ksq : (ksq ^ 56);
    const int slot = persp * st.finny_slots_per_persp + int(st.kb_hm_map64[size_t(ksq_o)]);
    int16_t* f_acc = st.finny_acc_ptr + size_t(slot) * size_t(hl);
    Bitboard* f_pcs = st.finny_pieces_ptr + size_t(slot) * 12;

    const int16_t* l0w_kb = (persp == 0) ? st.l0w_wk[ksq] : st.l0w_bk[ksq];
    const int sq_xor = (persp == 0) ? int(st.xor_wk[ksq]) : int(st.xor_bk[ksq]);

    if (__builtin_expect(n_active > 32, 0)) {
        return refresh_and_screlu_large_256<HL, QA255>(pos, ply, persp, dst, f_acc, f_pcs, l0w_kb, sq_xor, w, st);
    }

    const int16_t* rem_rows[32];
    const int16_t* add_rows[32];
    int n_rem = 0, n_add = 0;
    bool rebuild = false;

    for (int p_idx = 0; p_idx < 12; ++p_idx) {
        const Bitboard old_bb = f_pcs[p_idx];
        const Bitboard new_bb = pos.pieces[p_idx];
        const Bitboard diff = old_bb ^ new_bb;
        if (!diff) continue;
        if (n_rem + n_add + popcount(diff) >= n_active) {
            rebuild = true;
            break;
        }
        const int p_chan = (persp == 0) ? p_idx : (p_idx < 6 ? p_idx + 6 : p_idx - 6);
        const int p_base = p_chan * 64;
        for (Bitboard r = diff & old_bb; r; r &= r - 1) {
            const int16_t* row = l0w_kb + size_t(p_base + (lsb(r) ^ sq_xor)) * size_t(hl);
            prefetch_l0w_row_2(row);
            rem_rows[n_rem++] = row;
        }
        for (Bitboard a = diff & new_bb; a; a &= a - 1) {
            const int16_t* row = l0w_kb + size_t(p_base + (lsb(a) ^ sq_xor)) * size_t(hl);
            prefetch_l0w_row_2(row);
            add_rows[n_add++] = row;
        }
    }

    int64_t dot = 0;
    if (!rebuild && n_rem == 0 && n_add == 0) {
        copy_i16<HL>(dst, f_acc, hl);
        dot = screlu_dot_half_256_call<HL, QA255>(f_acc, w, hl, st.qa);
    } else {
        if (rebuild) {
            n_add = 0;
            for (int p_idx = 0; p_idx < 12; ++p_idx) {
                Bitboard bb = pos.pieces[p_idx];
                if (!bb) continue;
                const int p_chan = (persp == 0) ? p_idx : (p_idx < 6 ? p_idx + 6 : p_idx - 6);
                const int p_base = p_chan * 64;
                for (; bb; bb &= bb - 1) {
                    add_rows[n_add++] = l0w_kb + size_t(p_base + (lsb(bb) ^ sq_xor)) * size_t(hl);
                }
            }
            dot = apply_diff_rows_and_screlu_256<HL, true, QA255>(
                dst, f_acc, st.l0b, nullptr, 0, add_rows, n_add, w, hl, st.qa);
        } else {
            dot = apply_diff_rows_and_screlu_256<HL, true, QA255>(
                dst, f_acc, f_acc, rem_rows, n_rem, add_rows, n_add, w, hl, st.qa);
        }
        std::memcpy(f_pcs, pos.pieces, 12 * sizeof(Bitboard));
    }

    st.acc_slot[ply][persp] = uint8_t(ply);
    st.valid[ply] = uint8_t(st.valid[ply] | uint8_t(1u << persp));
    return dot;
}
#endif

template <int HL>
[[gnu::noinline]] void ensure_perspective_impl(const Position& pos, int ply, int persp, NnueState& st) {
    const uint8_t mask = uint8_t(1u << persp);
    if ((st.valid[ply] & mask) != 0) return;

    const int hl = resolve_hl<HL>(st.hl);
    if (ply == 0 || (st.dirty[ply].kflags & mask) != 0) {
        refresh_perspective_impl<HL>(pos, ply, persp, st);
        return;
    }

    int clean = ply - 1;
    int refresh_stop = -1;
    while (clean >= 0 && (st.valid[clean] & mask) == 0) {
        if ((st.dirty[clean].kflags & mask) != 0) {
            refresh_stop = clean;
            break;
        }
        --clean;
    }

    if (refresh_stop >= 0 || clean < 0) {
        if (refresh_stop < 0) {
            refresh_perspective_impl<HL>(pos, ply, persp, st);
            return;
        }
        int eff_ply = ply;
        while (eff_ply > refresh_stop && (st.dirty[eff_ply].kflags & NNUE_DIRTY_NULL_FLAG) != 0) {
            --eff_ply;
        }
        refresh_perspective_impl<HL>(pos, eff_ply, persp, st);
        for (int q = eff_ply + 1; q <= ply; ++q) {
            st.acc_slot[q][persp] = uint8_t(eff_ply);
            st.valid[q] = uint8_t(st.valid[q] | mask);
        }
        backward_update_range<HL>(pos, eff_ply, refresh_stop, persp, st);
        return;
    }

    const int steps = ply - clean;
    if (__builtin_expect(steps == 1, 1)) {
        const NnueDirtyEntry& d = st.dirty[ply];
        if ((d.kflags & NNUE_DIRTY_NULL_FLAG) != 0) {
            st.acc_slot[ply][persp] = st.acc_slot[clean][persp];
            st.valid[ply] = uint8_t(st.valid[ply] | mask);
            return;
        }
        const DecodedDirty dec = decode_dirty_entry(d);
        const int16_t* l0w_kb = nullptr;
        int sq_xor = 0;
        persp_setup_rt(pos, persp, st, l0w_kb, sq_xor);
        const int16_t* src = st.acc_ptr + size_t(int(st.acc_slot[clean][persp]) * 2 + persp) * size_t(hl);
        int16_t* dst = st.acc_ptr + size_t(ply * 2 + persp) * size_t(hl);
        const int16_t* r0 = feat_row_rt<HL>(l0w_kb, persp, dec.rem0, sq_xor, hl);
        const int16_t* a0 = feat_row_rt<HL>(l0w_kb, persp, dec.add0, sq_xor, hl);
        if (dec.n_rem == 1 && dec.n_add == 1) {
            apply_1ply_i16<HL, 1, 1>(dst, src, r0, nullptr, a0, nullptr, hl);
        } else if (dec.n_rem == 2 && dec.n_add == 1) {
            const int16_t* r1 = feat_row_rt<HL>(l0w_kb, persp, dec.rem1, sq_xor, hl);
            apply_1ply_i16<HL, 2, 1>(dst, src, r0, r1, a0, nullptr, hl);
        } else if (dec.n_rem == 2 && dec.n_add == 2) {
            const int16_t* r1 = feat_row_rt<HL>(l0w_kb, persp, dec.rem1, sq_xor, hl);
            const int16_t* a1 = feat_row_rt<HL>(l0w_kb, persp, dec.add1, sq_xor, hl);
            apply_1ply_i16<HL, 2, 2>(dst, src, r0, r1, a0, a1, hl);
        } else {
            refresh_perspective_impl<HL>(pos, ply, persp, st);
            return;
        }
        st.acc_slot[ply][persp] = uint8_t(ply);
        st.valid[ply] = uint8_t(st.valid[ply] | mask);
        return;
    }

    if (steps > MAX_CHAIN_STEPS) {
        int eff_ply = ply;
        while (eff_ply > clean && (st.dirty[eff_ply].kflags & NNUE_DIRTY_NULL_FLAG) != 0) --eff_ply;
        refresh_perspective_impl<HL>(pos, eff_ply, persp, st);
        for (int q = eff_ply + 1; q <= ply; ++q) {
            st.acc_slot[q][persp] = uint8_t(eff_ply);
            st.valid[q] = uint8_t(st.valid[q] | mask);
        }
        const int bwd_stop = std::max(clean + 1, eff_ply - 4);
        backward_update_range<HL>(pos, eff_ply, bwd_stop, persp, st);
        return;
    }

    const int16_t* l0w_kb = nullptr;
    int sq_xor = 0;
    persp_setup_rt(pos, persp, st, l0w_kb, sq_xor);

    MultiPlyStep chain[MAX_CHAIN_STEPS];
    int n_chain = 0;
    for (int p = clean + 1; p <= ply; ++p) {
        const NnueDirtyEntry& d = st.dirty[p];
        if ((d.kflags & NNUE_DIRTY_NULL_FLAG) != 0) {
            st.acc_slot[p][persp] = st.acc_slot[p - 1][persp];
            st.valid[p] = uint8_t(st.valid[p] | mask);
            continue;
        }
        const DecodedDirty dec = decode_dirty_entry(d);
        if (!((dec.n_rem == 1 && dec.n_add == 1) || (dec.n_rem == 2 && (dec.n_add == 1 || dec.n_add == 2)))) {
            refresh_perspective_impl<HL>(pos, ply, persp, st);
            return;
        }
        MultiPlyStep& s = chain[n_chain++];
        s.dst = st.acc_ptr + size_t(p * 2 + persp) * size_t(hl);
        s.r0 = feat_row_rt<HL>(l0w_kb, persp, dec.rem0, sq_xor, hl);
        s.a0 = feat_row_rt<HL>(l0w_kb, persp, dec.add0, sq_xor, hl);
        s.r1 = (dec.n_rem == 2) ? feat_row_rt<HL>(l0w_kb, persp, dec.rem1, sq_xor, hl) : nullptr;
        s.a1 = (dec.n_add == 2) ? feat_row_rt<HL>(l0w_kb, persp, dec.add1, sq_xor, hl) : nullptr;
        s.n_rem = int8_t(dec.n_rem);
        s.n_add = int8_t(dec.n_add);
        st.acc_slot[p][persp] = uint8_t(p);
        st.valid[p] = uint8_t(st.valid[p] | mask);
    }

    if (n_chain > 0) {
        const int16_t* src0 = st.acc_ptr + size_t(int(st.acc_slot[clean][persp]) * 2 + persp) * size_t(hl);
        apply_multiplying_chain_i16<HL>(src0, chain, n_chain, hl);
    }
}

#if defined(__AVX2__)
// Outlined multi-ply chain builder + fused SCReLU (keeps 768B chain[] off ensure_and_screlu_persp_256's stack!).
template <int HL>
[[gnu::noinline]] int64_t ensure_multip_and_screlu_256(
    const Position& pos, int ply, int clean, int persp, const int16_t* __restrict w, NnueState& st) {
    const int hl = resolve_hl<HL>(st.hl);
    const uint8_t mask = uint8_t(1u << persp);
    const int16_t* l0w_kb = nullptr;
    int sq_xor = 0;
    persp_setup_rt(pos, persp, st, l0w_kb, sq_xor);

    MultiPlyStep chain[MAX_CHAIN_STEPS];
    int n_chain = 0;
    for (int p = clean + 1; p <= ply; ++p) {
        const NnueDirtyEntry& d = st.dirty[p];
        if ((d.kflags & NNUE_DIRTY_NULL_FLAG) != 0) {
            st.acc_slot[p][persp] = st.acc_slot[p - 1][persp];
            st.valid[p] = uint8_t(st.valid[p] | mask);
            continue;
        }
        const DecodedDirty dec = decode_dirty_entry(d);
        if (!((dec.n_rem == 1 && dec.n_add == 1) || (dec.n_rem == 2 && (dec.n_add == 1 || dec.n_add == 2)))) {
            return refresh_and_screlu_256<HL, true>(pos, ply, persp, w, st);
        }
        MultiPlyStep& s = chain[n_chain++];
        s.dst = st.acc_ptr + size_t(p * 2 + persp) * size_t(hl);
        s.r0 = feat_row_rt<HL>(l0w_kb, persp, dec.rem0, sq_xor, hl);
        s.a0 = feat_row_rt<HL>(l0w_kb, persp, dec.add0, sq_xor, hl);
        s.r1 = (dec.n_rem == 2) ? feat_row_rt<HL>(l0w_kb, persp, dec.rem1, sq_xor, hl) : nullptr;
        s.a1 = (dec.n_add == 2) ? feat_row_rt<HL>(l0w_kb, persp, dec.add1, sq_xor, hl) : nullptr;
        s.n_rem = int8_t(dec.n_rem);
        s.n_add = int8_t(dec.n_add);
        st.acc_slot[p][persp] = uint8_t(p);
        st.valid[p] = uint8_t(st.valid[p] | mask);
    }

    if (n_chain == 0) {
        const int16_t* acc = st.acc_ptr + size_t(int(st.acc_slot[ply][persp]) * 2 + persp) * size_t(hl);
        return screlu_dot_half_256_call<HL, true>(acc, w, hl, DEFAULT_NNUE_QA);
    }
    const int16_t* src0 = st.acc_ptr + size_t(int(st.acc_slot[clean][persp]) * 2 + persp) * size_t(hl);
    return apply_multiply_chain_and_screlu_256<HL, true>(src0, chain, n_chain, w, hl, DEFAULT_NNUE_QA);
}

// Unified fused catch-up/Finny/multi-ply + SCReLU per perspective (compact L1i & tiny stack frame!).
template <int HL>
[[gnu::noinline]] int64_t ensure_and_screlu_persp_256(
    const Position& pos, int ply, int persp, const int16_t* __restrict w, NnueState& st) {
    const int hl = resolve_hl<HL>(st.hl);
    const uint8_t mask = uint8_t(1u << persp);

    if ((st.valid[ply] & mask) != 0) {
        const int16_t* acc = st.acc_ptr + size_t(int(st.acc_slot[ply][persp]) * 2 + persp) * size_t(hl);
        return screlu_dot_half_256_call<HL, true>(acc, w, hl, DEFAULT_NNUE_QA);
    }

    if (ply == 0 || (st.dirty[ply].kflags & mask) != 0) {
        return refresh_and_screlu_256<HL, true>(pos, ply, persp, w, st);
    }

    int clean = ply - 1;
    int refresh_stop = -1;
    while (clean >= 0 && (st.valid[clean] & mask) == 0) {
        if ((st.dirty[clean].kflags & mask) != 0) {
            refresh_stop = clean;
            break;
        }
        --clean;
    }

    if (refresh_stop >= 0 || clean < 0) {
        if (refresh_stop < 0) {
            return refresh_and_screlu_256<HL, true>(pos, ply, persp, w, st);
        }
        int eff_ply = ply;
        while (eff_ply > refresh_stop && (st.dirty[eff_ply].kflags & NNUE_DIRTY_NULL_FLAG) != 0) {
            --eff_ply;
        }
        const int64_t dot = refresh_and_screlu_256<HL, true>(pos, eff_ply, persp, w, st);
        for (int q = eff_ply + 1; q <= ply; ++q) {
            st.acc_slot[q][persp] = uint8_t(eff_ply);
            st.valid[q] = uint8_t(st.valid[q] | mask);
        }
        backward_update_range<HL>(pos, eff_ply, refresh_stop, persp, st);
        return dot;
    }

    const int steps = ply - clean;
    if (steps == 1) {
        const NnueDirtyEntry& d = st.dirty[ply];
        if ((d.kflags & NNUE_DIRTY_NULL_FLAG) != 0) {
            st.acc_slot[ply][persp] = st.acc_slot[clean][persp];
            st.valid[ply] = uint8_t(st.valid[ply] | mask);
            const int16_t* acc = st.acc_ptr + size_t(int(st.acc_slot[ply][persp]) * 2 + persp) * size_t(hl);
            return screlu_dot_half_256_call<HL, true>(acc, w, hl, DEFAULT_NNUE_QA);
        }
        const DecodedDirty dec = decode_dirty_entry(d);
        const int16_t* l0w_kb = nullptr;
        int sq_xor = 0;
        persp_setup_rt(pos, persp, st, l0w_kb, sq_xor);
        const int16_t* src = st.acc_ptr + size_t(int(st.acc_slot[clean][persp]) * 2 + persp) * size_t(hl);
        int16_t* dst = st.acc_ptr + size_t(ply * 2 + persp) * size_t(hl);
        const int16_t* r0 = feat_row_rt<HL>(l0w_kb, persp, dec.rem0, sq_xor, hl);
        const int16_t* a0 = feat_row_rt<HL>(l0w_kb, persp, dec.add0, sq_xor, hl);
        const __m256i zero = _mm256_setzero_si256();
        const __m256i qa_v = _mm256_set1_epi16(int16_t(DEFAULT_NNUE_QA));
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
        if (dec.n_rem == 1 && dec.n_add == 1) {
            fused_update_screlu_half_256<HL, 1, 1, true>(dst, src, r0, nullptr, a0, nullptr, w, hl, zero, qa_v, s0, s1, s2, s3);
        } else if (dec.n_rem == 2 && dec.n_add == 1) {
            const int16_t* r1 = feat_row_rt<HL>(l0w_kb, persp, dec.rem1, sq_xor, hl);
            fused_update_screlu_half_256<HL, 2, 1, true>(dst, src, r0, r1, a0, nullptr, w, hl, zero, qa_v, s0, s1, s2, s3);
        } else {
            // Rare castling (2,2) handled by compact outlined multi-ply helper (keeps L1i small!).
            return ensure_multip_and_screlu_256<HL>(pos, ply, clean, persp, w, st);
        }
        st.acc_slot[ply][persp] = uint8_t(ply);
        st.valid[ply] = uint8_t(st.valid[ply] | mask);
        return hsum_epi32_to_i64_256(_mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)));
    }

    if (steps > MAX_CHAIN_STEPS) {
        int eff_ply = ply;
        while (eff_ply > clean && (st.dirty[eff_ply].kflags & NNUE_DIRTY_NULL_FLAG) != 0) --eff_ply;
        const int64_t dot = refresh_and_screlu_256<HL, true>(pos, eff_ply, persp, w, st);
        for (int q = eff_ply + 1; q <= ply; ++q) {
            st.acc_slot[q][persp] = uint8_t(eff_ply);
            st.valid[q] = uint8_t(st.valid[q] | mask);
        }
        const int bwd_stop = std::max(clean + 1, eff_ply - 4);
        backward_update_range<HL>(pos, eff_ply, bwd_stop, persp, st);
        return dot;
    }

    return ensure_multip_and_screlu_256<HL>(pos, ply, clean, persp, w, st);
}
#endif

[[gnu::always_inline]] inline int32_t nnue_quantize_standard(int64_t dot64, int bucket, const NnueState& st) {
    // Explicit constexpr NnueFastDiv guarantees 0 `idiv` even in cold PGO basic blocks!
    const int64_t raw = NNUE_DIV_QA255.apply(dot64) + int64_t(st.l1b[size_t(bucket)]);
    return int32_t(NNUE_DIV_204.apply(raw * 5));
}

[[gnu::cold, gnu::noinline]] int32_t nnue_quantize_nonstandard(int64_t dot64, int bucket, const NnueState& st) {
    const int64_t q1 = st.div_qa.valid() ? st.div_qa.apply(dot64) : (dot64 / int64_t(st.qa));
    const int64_t raw = q1 + int64_t(st.l1b[size_t(bucket)]);
    const int64_t num = raw * int64_t(st.scale);
    return int32_t(st.div_qa_qb.valid() ? st.div_qa_qb.apply(num)
                                        : (num / (int64_t(st.qa) * int64_t(st.qb))));
}

template <int HL>
[[gnu::noinline]] int32_t nnue_forward_slow(const Position& pos, int ply, NnueState& st,
                                            int bucket, const int16_t* w_stm, const int16_t* w_ntm) {
    const int hl = resolve_hl<HL>(st.hl);
    const int stm = pos.side;
    const int ntm = stm ^ 1;

    if (__builtin_expect(!st.l1w_fits_madd16 || !st.is_standard_quant, 0)) {
        ensure_perspective_impl<HL>(pos, ply, 0, st);
        ensure_perspective_impl<HL>(pos, ply, 1, st);
        const int16_t* stm_acc = st.acc_ptr + size_t(int(st.acc_slot[ply][stm]) * 2 + stm) * size_t(hl);
        const int16_t* ntm_acc = st.acc_ptr + size_t(int(st.acc_slot[ply][ntm]) * 2 + ntm) * size_t(hl);
        int64_t dot64;
#if defined(__AVX2__)
        if (st.l1w_fits_madd16) {
            dot64 = screlu_dot_both_256<HL, false>(stm_acc, ntm_acc, w_stm, w_ntm, hl, st.qa);
        } else {
            dot64 = screlu_dot_scalar_i16(stm_acc, ntm_acc, w_stm, w_ntm, hl, st.qa);
        }
#else
        dot64 = screlu_dot_scalar_i16(stm_acc, ntm_acc, w_stm, w_ntm, hl, st.qa);
#endif
        return st.is_standard_quant ? nnue_quantize_standard(dot64, bucket, st)
                                    : nnue_quantize_nonstandard(dot64, bucket, st);
    }

#if defined(__AVX2__)
    const int16_t* w_w = (stm == WHITE) ? w_stm : w_ntm;
    const int16_t* w_b = (stm == WHITE) ? w_ntm : w_stm;
    const int64_t dot64 = ensure_and_screlu_persp_256<HL>(pos, ply, 0, w_w, st) +
                          ensure_and_screlu_persp_256<HL>(pos, ply, 1, w_b, st);
    return nnue_quantize_standard(dot64, bucket, st);
#else
    ensure_perspective_impl<HL>(pos, ply, 0, st);
    ensure_perspective_impl<HL>(pos, ply, 1, st);
    const int16_t* stm_acc = st.acc_ptr + size_t(int(st.acc_slot[ply][stm]) * 2 + stm) * size_t(hl);
    const int16_t* ntm_acc = st.acc_ptr + size_t(int(st.acc_slot[ply][ntm]) * 2 + ntm) * size_t(hl);
    const int64_t dot64 = screlu_dot_scalar_i16(stm_acc, ntm_acc, w_stm, w_ntm, hl, st.qa);
    return nnue_quantize_standard(dot64, bucket, st);
#endif
}

// Core hot forward body (0 idivs, inline-asm vpdpwssd, deferred 1-shift decode, early W+B prefetch).
template <int HL>
[[gnu::always_inline]] inline int32_t nnue_forward_core(const Position& pos, int ply, NnueState& st) {
    const int hl = resolve_hl<HL>(st.hl);
    const int bucket = int(st.out_bucket_lut[size_t(popcount(pos.occ[2]))]);
    const int16_t* w_stm = st.l1w + size_t(bucket) * size_t(2 * hl);
    const int16_t* w_ntm = w_stm + hl;

#if defined(NNUE_USE_AVX512) || defined(__AVX2__)
    if (__builtin_expect(!st.is_standard_quant || !st.l1w_fits_madd16, 0)) {
        return nnue_forward_slow<HL>(pos, ply, st, bucket, w_stm, w_ntm);
    }
    const int stm = pos.side;

    uint8_t v_cur = st.valid[ply];
    if (__builtin_expect(ply > 0 && v_cur == 0 && st.valid[ply - 1] == 3, 1)) {
        const NnueDirtyEntry& d = st.dirty[ply];
        if (__builtin_expect(d.fast_tag == 0, 1)) {
            const int base = int(d.piece12) << 6;
            const int from_sq = move_from(d.move);
            const int to_sq = move_to(d.move);
            const int rem0 = base + from_sq;
            const int add0 = base + to_sq;

            const int16_t* l0w_w = nullptr;
            int xor_w = 0;
            persp_setup_c<0>(pos, st, l0w_w, xor_w);
            const int16_t* r0_w = feat_row_c<HL, 0>(l0w_w, rem0, xor_w, hl);
            const int16_t* a0_w = feat_row_c<HL, 0>(l0w_w, add0, xor_w, hl);
            if constexpr (HL >= 512) {
                prefetch_l0w_row_2(r0_w);
                prefetch_l0w_row_2(a0_w);
            }

            const int16_t* l0w_b = nullptr;
            int xor_b = 0;
            persp_setup_c<1>(pos, st, l0w_b, xor_b);
            const int16_t* r0_b = feat_row_c<HL, 1>(l0w_b, rem0, xor_b, hl);
            const int16_t* a0_b = feat_row_c<HL, 1>(l0w_b, add0, xor_b, hl);
            if constexpr (HL >= 512) {
                prefetch_l0w_row_2(r0_b);
                prefetch_l0w_row_2(a0_b);
            }

            const int16_t* src_w = st.acc_ptr + size_t(int(st.acc_slot[ply - 1][0]) * 2) * size_t(hl);
            const int16_t* src_b = st.acc_ptr + size_t(int(st.acc_slot[ply - 1][1]) * 2 + 1) * size_t(hl);
            int16_t* dst_w = st.acc_ptr + size_t(ply * 2) * size_t(hl);
            int16_t* dst_b = dst_w + hl;

            const int16_t* w_w = (stm == WHITE) ? w_stm : w_ntm;
            const int16_t* w_b = (stm == WHITE) ? w_ntm : w_stm;

#if defined(NNUE_USE_AVX512)
            const __m512i zero = _mm512_setzero_si512();
            const __m512i qa_v = _mm512_set1_epi16(int16_t(DEFAULT_NNUE_QA));
            __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512();
            __m512i s2 = _mm512_setzero_si512(), s3 = _mm512_setzero_si512();
            if (d.captured_pt < 0) {
                fused_update_screlu_half_512<HL, 1, 1, true>(dst_w, src_w, r0_w, nullptr, a0_w, nullptr, w_w, hl, zero, qa_v, s0, s1, s2, s3);
                fused_update_screlu_half_512<HL, 1, 1, true>(dst_b, src_b, r0_b, nullptr, a0_b, nullptr, w_b, hl, zero, qa_v, s0, s1, s2, s3);
            } else {
                const int rem1 = (d.piece12 < 6 ? 384 : 0) + (int(d.captured_pt) << 6) + to_sq;
                const int16_t* r1_w = feat_row_c<HL, 0>(l0w_w, rem1, xor_w, hl);
                if constexpr (HL >= 512) prefetch_l0w_row_2(r1_w);
                const int16_t* r1_b = feat_row_c<HL, 1>(l0w_b, rem1, xor_b, hl);
                if constexpr (HL >= 512) prefetch_l0w_row_2(r1_b);
                fused_update_screlu_half_512<HL, 2, 1, true>(dst_w, src_w, r0_w, r1_w, a0_w, nullptr, w_w, hl, zero, qa_v, s0, s1, s2, s3);
                fused_update_screlu_half_512<HL, 2, 1, true>(dst_b, src_b, r0_b, r1_b, a0_b, nullptr, w_b, hl, zero, qa_v, s0, s1, s2, s3);
            }
            st.acc_slot[ply][0] = uint8_t(ply);
            st.acc_slot[ply][1] = uint8_t(ply);
            st.valid[ply] = 3;
            const int64_t dot64 = hsum_epi32_to_i64_512(_mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3)));
            return nnue_quantize_standard(dot64, bucket, st);
#else
            const __m256i zero = _mm256_setzero_si256();
            const __m256i qa_v = _mm256_set1_epi16(int16_t(DEFAULT_NNUE_QA));
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
            if (d.captured_pt < 0) {
                fused_update_screlu_half_256<HL, 1, 1, true>(dst_w, src_w, r0_w, nullptr, a0_w, nullptr, w_w, hl, zero, qa_v, s0, s1, s2, s3);
                fused_update_screlu_half_256<HL, 1, 1, true>(dst_b, src_b, r0_b, nullptr, a0_b, nullptr, w_b, hl, zero, qa_v, s0, s1, s2, s3);
            } else {
                const int rem1 = (d.piece12 < 6 ? 384 : 0) + (int(d.captured_pt) << 6) + to_sq;
                const int16_t* r1_w = feat_row_c<HL, 0>(l0w_w, rem1, xor_w, hl);
                if constexpr (HL >= 512) prefetch_l0w_row_2(r1_w);
                const int16_t* r1_b = feat_row_c<HL, 1>(l0w_b, rem1, xor_b, hl);
                if constexpr (HL >= 512) prefetch_l0w_row_2(r1_b);
                fused_update_screlu_half_256<HL, 2, 1, true>(dst_w, src_w, r0_w, r1_w, a0_w, nullptr, w_w, hl, zero, qa_v, s0, s1, s2, s3);
                fused_update_screlu_half_256<HL, 2, 1, true>(dst_b, src_b, r0_b, r1_b, a0_b, nullptr, w_b, hl, zero, qa_v, s0, s1, s2, s3);
            }
            st.acc_slot[ply][0] = uint8_t(ply);
            st.acc_slot[ply][1] = uint8_t(ply);
            st.valid[ply] = 3;
            const int64_t dot64 = hsum_epi32_to_i64_256(_mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)));
            return nnue_quantize_standard(dot64, bucket, st);
#endif
        }
        if (d.fast_tag == uint8_t(NNUE_DIRTY_NULL_FLAG)) {
            st.acc_slot[ply][0] = st.acc_slot[ply - 1][0];
            st.acc_slot[ply][1] = st.acc_slot[ply - 1][1];
            st.valid[ply] = 3;
            v_cur = 3;
        }
    }

    if (v_cur == 3) {
        const int ntm = stm ^ 1;
        const int16_t* stm_acc = st.acc_ptr + size_t(int(st.acc_slot[ply][stm]) * 2 + stm) * size_t(hl);
        const int16_t* ntm_acc = st.acc_ptr + size_t(int(st.acc_slot[ply][ntm]) * 2 + ntm) * size_t(hl);
#if defined(NNUE_USE_AVX512)
        const int64_t dot64 = screlu_dot_both_512<HL, true>(stm_acc, ntm_acc, w_stm, w_ntm, hl, DEFAULT_NNUE_QA);
#else
        const int64_t dot64 = screlu_dot_both_256<HL, true>(stm_acc, ntm_acc, w_stm, w_ntm, hl, DEFAULT_NNUE_QA);
#endif
        return nnue_quantize_standard(dot64, bucket, st);
    }
#endif

    return nnue_forward_slow<HL>(pos, ply, st, bucket, w_stm, w_ntm);
}

template <int HL>
[[gnu::noinline]] int32_t nnue_forward_impl(const Position& pos, int ply, NnueState& st) {
    return nnue_forward_core<HL>(pos, ply, st);
}

[[gnu::noinline]] bool evaluate_nnue_endgame_slow(const Position& pos, const EvalContext& eval_ctx,
                                                  int32_t& out_score) {
    const int32_t* ew = eval_ctx.ew;
    int32_t sp_sc = 0;
    if (evaluate_special_endgame(pos,
                                 gen::MG_MATERIAL_VALUES[0], ew[EW_MAT_N_MG], ew[EW_MAT_B_MG],
                                 ew[EW_MAT_R_MG], ew[EW_MAT_Q_MG],
                                 gen::EG_MATERIAL_VALUES[0], ew[EW_MAT_N_EG], ew[EW_MAT_B_EG],
                                 ew[EW_MAT_R_EG], ew[EW_MAT_Q_EG], sp_sc)) {
        out_score = (pos.side == WHITE) ? sp_sc : -sp_sc;
        return true;
    }
    return false;
}

// Unified full-eval implementation (tail-jumped directly from evaluate_nnue_score — 1 fewer call/ret!).
template <int HL>
[[gnu::noinline]] int32_t evaluate_nnue_score_impl(const Position& pos, int ply,
                                                   const EvalContext& eval_ctx, NnueState& st) {
    const Bitboard w_nk = pos.occ[0] ^ pos.pieces[5];
    const Bitboard b_nk = pos.occ[1] ^ pos.pieces[11];
    if (__builtin_expect(!more_than_one(w_nk) || !more_than_one(b_nk), 0)) {
        int32_t sp_out = 0;
        if (evaluate_nnue_endgame_slow(pos, eval_ctx, sp_out)) return sp_out;
    }

    int32_t val = nnue_forward_core<HL>(pos, ply, st);
    if (pos.halfmove > 0) {
        val -= int32_t(NNUE_DIV_RULE50.apply(int64_t(val) * int64_t(pos.halfmove)));
    }
    if (val >= gen::VALUE_KNOWN_WIN) val = gen::VALUE_KNOWN_WIN - 1;
    else if (val <= -gen::VALUE_KNOWN_WIN) val = -gen::VALUE_KNOWN_WIN + 1;
    return val;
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
#if defined(NNUE_USE_AVX512) && defined(__AVX512VNNI__)
    return "AVX-512-VNNI";
#elif defined(NNUE_USE_AVX512)
    return "AVX-512";
#elif defined(__AVX2__) && defined(__AVXVNNI__)
    return "AVX2-VNNI";
#elif defined(__AVX2__)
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
    populate_network_derived(*net);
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
    populate_network_derived(*net);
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

NnueState::NnueState(std::shared_ptr<const NnueNetwork> network) {
    set_network(std::move(network));
}

void NnueState::set_network(std::shared_ptr<const NnueNetwork> network) {
    if (!network) {
        net.reset();
        l0w = l0b = l1w = l1b = nullptr;
        l0w_wk = l0w_bk = nullptr;
        xor_wk = xor_bk = nullptr;
        kb_hm_map64 = out_bucket_lut = nullptr;
        hl = ob = finny_slots_per_persp = 0;
        flags = 0;
        qa = qb = scale = 0;
        needs_king_refresh = l1w_fits_madd16 = is_standard_quant = false;
        invalidate_all();
        return;
    }

    const bool same_net = (net.get() == network.get());
    net = std::move(network);
    const NnueNetwork& nw = *net;

    l0w = nw.l0w.get();
    l0b = nw.l0b.get();
    l1w = nw.l1w.get();
    l1b = nw.l1b.get();
    l0w_wk = nw.l0w_persp_base[0].data();
    l0w_bk = nw.l0w_persp_base[1].data();
    xor_wk = nw.sq_xor_persp[0].data();
    xor_bk = nw.sq_xor_persp[1].data();
    kb_hm_map64 = nw.kb_hm_map64.data();
    out_bucket_lut = nw.out_bucket_lut.data();
    hl = nw.hidden_size;
    ob = nw.output_buckets;
    finny_slots_per_persp = nw.finny_slots_per_persp;
    flags = nw.flags;
    qa = nw.qa;
    qb = nw.qb;
    scale = nw.scale;
    needs_king_refresh = nw.needs_king_refresh;
    l1w_fits_madd16 = nw.l1w_fits_madd16;
    is_standard_quant = nw.is_standard_quant;
    div_qa = nw.div_qa;
    div_qa_qb = nw.div_qa_qb;

    const size_t needed_acc = size_t(MAX_PLY + 4) * 2 * size_t(hl);
    if (acc_cap_elems != needed_acc) {
        acc = make_nnue_aligned_array<int16_t>(needed_acc);
        std::memset(acc.get(), 0, needed_acc * sizeof(int16_t));
        acc_cap_elems = needed_acc;
        acc_ptr = acc.get();
    }

    const size_t needed_finny = needs_king_refresh ? (size_t(2) * size_t(finny_slots_per_persp)) : 0;
    if (needed_finny == 0) {
        finny_acc.reset();
        finny_pieces.reset();
        finny_acc_ptr = nullptr;
        finny_pieces_ptr = nullptr;
        finny_total_slots = 0;
    } else if (!same_net || finny_total_slots != needed_finny) {
        finny_acc = make_nnue_aligned_array<int16_t>(needed_finny * size_t(hl));
        finny_pieces = make_nnue_aligned_array<Bitboard>(needed_finny * 12);
        finny_acc_ptr = finny_acc.get();
        finny_pieces_ptr = finny_pieces.get();
        finny_total_slots = needed_finny;
        std::memset(finny_pieces_ptr, 0, needed_finny * 12 * sizeof(Bitboard));
        for (size_t s = 0; s < needed_finny; ++s) {
            std::memcpy(finny_acc_ptr + s * size_t(hl), l0b, size_t(hl) * sizeof(int16_t));
        }
    }

    invalidate_all();
}

void NnueState::invalidate_all() {
    std::memset(valid, 0, sizeof(valid));
}

void NnueState::refresh_perspective(const Position& pos, int ply, int persp) {
    if (hl == 512) refresh_perspective_impl<512>(pos, ply, persp, *this);
    else if (hl == 256) refresh_perspective_impl<256>(pos, ply, persp, *this);
    else refresh_perspective_impl<0>(pos, ply, persp, *this);
}

void NnueState::init_root(const Position& pos) {
    valid[0] = 0;
    if (hl == 512) {
        refresh_perspective_impl<512>(pos, 0, 0, *this);
        refresh_perspective_impl<512>(pos, 0, 1, *this);
    } else if (hl == 256) {
        refresh_perspective_impl<256>(pos, 0, 0, *this);
        refresh_perspective_impl<256>(pos, 0, 1, *this);
    } else {
        refresh_perspective_impl<0>(pos, 0, 0, *this);
        refresh_perspective_impl<0>(pos, 0, 1, *this);
    }
}

void NnueState::ensure_accumulators(const Position& pos, int ply) {
    if (valid[ply] == 3) return;
    if (hl == 512) {
        ensure_perspective_impl<512>(pos, ply, 0, *this);
        ensure_perspective_impl<512>(pos, ply, 1, *this);
    } else if (hl == 256) {
        ensure_perspective_impl<256>(pos, ply, 0, *this);
        ensure_perspective_impl<256>(pos, ply, 1, *this);
    } else {
        ensure_perspective_impl<0>(pos, ply, 0, *this);
        ensure_perspective_impl<0>(pos, ply, 1, *this);
    }
}

int32_t nnue_forward(const Position& pos, int ply, NnueState& state) {
    if (__builtin_expect(state.hl == 512, 1)) return nnue_forward_impl<512>(pos, ply, state);
    if (state.hl == 256) return nnue_forward_impl<256>(pos, ply, state);
    return nnue_forward_impl<0>(pos, ply, state);
}

int32_t evaluate_nnue_score(const Position& pos, int ply, const EvalContext& eval_ctx, NnueState& state) {
    if (__builtin_expect(state.hl == 512, 1)) return evaluate_nnue_score_impl<512>(pos, ply, eval_ctx, state);
    if (state.hl == 256) return evaluate_nnue_score_impl<256>(pos, ply, eval_ctx, state);
    return evaluate_nnue_score_impl<0>(pos, ply, eval_ctx, state);
}
