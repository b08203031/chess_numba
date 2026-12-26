// Native C++17 AVX-512/AVX2-VNNI/AVX2/Scalar SCReLU NNUE loader, Finny-cached lazy accumulator,
// and fused forward pass (0-cp bit-exact port of chess_engine/nnue/nnue_net.py & evaluation.py).
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string>

#include "eval.h"
#include "move.h"
#include "position.h"
#include "types.h"

constexpr uint32_t NNUE_FORMAT_VERSION = 1;
constexpr size_t NNUE_HEADER_SIZE = 128;
constexpr uint32_t NNUE_FLAG_HORIZONTAL_MIRROR = 1;
constexpr int MAX_NNUE_HL = 1024;
constexpr int DEFAULT_NNUE_HL = 256;
constexpr int DEFAULT_NNUE_OB = 8;
constexpr int DEFAULT_NNUE_QA = 255;
constexpr int DEFAULT_NNUE_QB = 64;
constexpr int DEFAULT_NNUE_SCALE = 400;

constexpr int16_t NNUE_DIRTY_NULL_FLAG = 4;

// Self-contained exact truncating-toward-0 signed 64-bit divider for d in [2, INT32_MAX].
struct NnueFastDiv {
    uint64_t mult = 0;
    uint32_t shift = 0xFFFFFFFFu;
    uint32_t pad = 0;

    static constexpr NnueFastDiv make(int64_t d) noexcept {
        NnueFastDiv fd{};
        if (d >= 2 && d <= 2147483647LL) {
            const uint64_t du = uint64_t(d);
            const uint32_t l = uint32_t(64 - __builtin_clzll(du - 1ULL));
            const __uint128_t one = __uint128_t(1) << (63 + l);
            fd.mult = uint64_t((one + du - 1ULL) / du);
            fd.shift = l - 1u;
        }
        return fd;
    }

    inline bool valid() const noexcept { return shift != 0xFFFFFFFFu; }

    inline int64_t apply(int64_t n) const noexcept {
        const uint64_t s = n < 0 ? ~uint64_t(0) : uint64_t(0);
        const uint64_t u = (uint64_t(n) ^ s) - s;
        const uint64_t q = uint64_t((__uint128_t(u) * mult) >> 64) >> shift;
        return int64_t((q ^ s) - s);
    }
};
static_assert(sizeof(NnueFastDiv) == 16, "NnueFastDiv must be 16 bytes");

template <typename T>
struct NnueAlignedDeleter {
    void operator()(T* p) const noexcept {
        if (p) ::operator delete(p, std::align_val_t{64});
    }
};

template <typename T>
inline std::unique_ptr<T[], NnueAlignedDeleter<T>> make_nnue_aligned_array(size_t count) {
    void* mem = ::operator new(count * sizeof(T), std::align_val_t{64});
    return std::unique_ptr<T[], NnueAlignedDeleter<T>>(static_cast<T*>(mem));
}

struct NnueNetwork {
    uint32_t version = NNUE_FORMAT_VERSION;
    int input_buckets = 1;
    int hidden_size = DEFAULT_NNUE_HL;
    int output_buckets = DEFAULT_NNUE_OB;
    int qa = DEFAULT_NNUE_QA;
    int qb = DEFAULT_NNUE_QB;
    int scale = DEFAULT_NNUE_SCALE;
    uint32_t flags = 0;
    std::array<uint8_t, 32> layout32{};
    std::array<uint8_t, 64> kb_map64{};
    std::array<uint8_t, 64> kb_hm_map64{};
    std::array<uint8_t, 65> out_bucket_lut{};
    std::array<const int16_t*, 64> l0w_persp_base[2]{};
    std::array<uint8_t, 64> sq_xor_persp[2]{};
    std::array<uint8_t, 32> sha256{};
    std::unique_ptr<int16_t[], NnueAlignedDeleter<int16_t>> l0w;
    std::unique_ptr<int16_t[], NnueAlignedDeleter<int16_t>> l0b;
    std::unique_ptr<int16_t[], NnueAlignedDeleter<int16_t>> l1w;
    std::unique_ptr<int16_t[], NnueAlignedDeleter<int16_t>> l1b;
    int finny_slots_per_persp = 0;
    bool needs_king_refresh = false;
    bool l1w_fits_madd16 = false;
    bool is_standard_quant = false;
    bool is_fallback = false;
    NnueFastDiv div_qa{};
    NnueFastDiv div_qa_qb{};
    std::string source_path;

    std::string summary() const;
    std::string sha256_hex() const;
};

struct NnueDirtyEntry {
    uint16_t move = 0;        // Raw 16-bit Move (from, to, promo, flag)
    uint8_t piece12 = 0;      // side_before * 6 + moving_pt (0..11)
    int8_t captured_pt = -1;  // -1 if quiet/EP-deferred, else 0..5
    uint8_t kflags = 0;       // bit0=W king refresh, bit1=B king refresh, bit2=NULL_FLAG
    uint8_t fast_tag = 0;     // kflags | (move_flag(m) << 4); 0 iff kflags==0 && FLAG_NORMAL
    uint16_t pad = 0;
};
static_assert(sizeof(NnueDirtyEntry) == 8, "NnueDirtyEntry must be 8 bytes");

struct alignas(64) NnueState {
    // Hot cached pointers & scalars (packed into 2 cache lines — zero net-> indirections)
    const int16_t* l0w = nullptr;
    const int16_t* l1w = nullptr;
    const int16_t* l1b = nullptr;
    int16_t* acc_ptr = nullptr;
    const int16_t* const* l0w_wk = nullptr;
    const int16_t* const* l0w_bk = nullptr;
    const uint8_t* xor_wk = nullptr;
    const uint8_t* xor_bk = nullptr;
    // Cache line 2
    const uint8_t* out_bucket_lut = nullptr;
    const uint8_t* kb_hm_map64 = nullptr;
    const int16_t* l0b = nullptr;
    int16_t* finny_acc_ptr = nullptr;
    Bitboard* finny_pieces_ptr = nullptr;
    int hl = 0;
    int finny_slots_per_persp = 0;
    int qa = 0;
    bool needs_king_refresh = false;
    bool l1w_fits_madd16 = false;
    bool is_standard_quant = false;
    bool pad_b = false;
    uint32_t flags = 0;

    // Hot per-ply state
    uint8_t valid[MAX_PLY + 4] = {};
    uint8_t acc_slot[MAX_PLY + 4][2] = {};
    NnueDirtyEntry dirty[MAX_PLY + 4] = {};

    // Cold metadata & owning storage (only touched on network load or non-standard quant)
    int ob = 0;
    int qb = 0;
    int scale = 0;
    NnueFastDiv div_qa{};
    NnueFastDiv div_qa_qb{};
    std::shared_ptr<const NnueNetwork> net;
    std::unique_ptr<int16_t[], NnueAlignedDeleter<int16_t>> acc;
    size_t acc_cap_elems = 0;
    std::unique_ptr<int16_t[], NnueAlignedDeleter<int16_t>> finny_acc;
    std::unique_ptr<Bitboard[], NnueAlignedDeleter<Bitboard>> finny_pieces;
    size_t finny_total_slots = 0;

    explicit NnueState(std::shared_ptr<const NnueNetwork> network = nullptr);

    void set_network(std::shared_ptr<const NnueNetwork> network);
    void invalidate_all();

    void init_root(const Position& pos);
    void refresh_perspective(const Position& pos, int ply, int persp);
    void ensure_accumulators(const Position& pos, int ply);

    inline void record_move_dirty(const Position& pos, Move m, MoveResult mr, int ply) {
        const int side_before = pos.side ^ 1;
        const int mpt = mr.moving_pt;
        uint8_t kf = 0;
        if (__builtin_expect(mpt == KING && needs_king_refresh, 0)) {
            const int from_sq = move_from(m);
            const int to_sq = move_to(m);
            const int f_o = (side_before == WHITE) ? from_sq : (from_sq ^ 56);
            const int t_o = (side_before == WHITE) ? to_sq : (to_sq ^ 56);
            if (kb_hm_map64[size_t(f_o)] != kb_hm_map64[size_t(t_o)]) {
                kf = uint8_t(side_before == WHITE ? 1 : 2);
            }
        }
        NnueDirtyEntry& d = dirty[ply + 1];
        d.move = m;
        d.piece12 = uint8_t(side_before * 6 + mpt);
        d.captured_pt = int8_t(mr.captured_pt);
        d.kflags = kf;
        d.fast_tag = uint8_t(kf | (move_flag(m) << 4));
        d.pad = 0;
        valid[ply + 1] = 0;
    }

    inline void record_null_dirty(int ply) {
        NnueDirtyEntry& d = dirty[ply + 1];
        d.move = 0;
        d.piece12 = 0;
        d.captured_pt = -1;
        d.kflags = uint8_t(NNUE_DIRTY_NULL_FLAG);
        d.fast_tag = uint8_t(NNUE_DIRTY_NULL_FLAG);
        d.pad = 0;
        valid[ply + 1] = 0;
    }

    // Optional early prefetch of White 1-ply l0w rows (e.g. right after TT miss before eval).
    inline void prefetch_1ply_l0w(const Position& pos, int ply) const {
#if defined(__AVX2__) || defined(__AVX512F__)
        if (hl >= 512 && ply > 0 && valid[ply] == 0 && valid[ply - 1] == 3) {
            const NnueDirtyEntry& d = dirty[ply];
            if (d.fast_tag == 0) {
                const int base = int(d.piece12) << 6;
                const int rem0 = base + move_from(d.move);
                const int add0 = base + move_to(d.move);
                const int16_t* l0w_w = l0w;
                int xor_w = 0;
                if (needs_king_refresh) {
                    const Bitboard kbb = pos.pieces[5];
                    const int ksq = kbb ? lsb(kbb) : 0;
                    l0w_w = l0w_wk[ksq];
                    xor_w = int(xor_wk[ksq]);
                }
                const int16_t* r0 = l0w_w + size_t(rem0 ^ xor_w) * size_t(hl);
                const int16_t* a0 = l0w_w + size_t(add0 ^ xor_w) * size_t(hl);
                __builtin_prefetch(r0, 0, 3);
                __builtin_prefetch(r0 + 32, 0, 3);
                __builtin_prefetch(a0, 0, 3);
                __builtin_prefetch(a0 + 32, 0, 3);
            }
        }
#else
        (void)pos;
        (void)ply;
#endif
    }
};

// Built-in self-contained FIPS 180-4 SHA-256.
void sha256_bytes(const uint8_t* data, size_t len, uint8_t out[32]);

// Load & validate CNNNUE01 binary file, create built-in fallback, or resolve default path.
std::shared_ptr<NnueNetwork> load_nnue_network(const std::string& path, std::string& err_out);
std::shared_ptr<NnueNetwork> create_fallback_network(int hidden_size = DEFAULT_NNUE_HL,
                                                     int output_buckets = DEFAULT_NNUE_OB);
std::string resolve_default_nnue_path();

// Compile-time SIMD backend name.
const char* nnue_simd_mode();

// Raw quantized SCReLU forward (before specialized endgame & rule50 damping), stm-relative cp.
int32_t nnue_forward(const Position& pos, int ply, NnueState& state);

// Scalar full NNUE evaluation: specialized endgame short-circuit + nnue_forward + rule50 + clamp.
[[gnu::noinline]] int32_t evaluate_nnue_score(const Position& pos, int ply,
                                              const EvalContext& eval_ctx, NnueState& state);

// EvalResult wrapper preserving full source compatibility.
inline EvalResult evaluate_nnue(const Position& pos, int ply,
                                const EvalContext& eval_ctx, NnueState& state) {
    return {evaluate_nnue_score(pos, ply, eval_ctx, state),
            gen::PINNED_UNCOMPUTED_SENTINEL, gen::PINNED_UNCOMPUTED_SENTINEL};
}
