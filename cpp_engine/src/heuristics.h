// Move ordering, gravity histories, LMR helpers, and repetition/Cuckoo detection
// (port of chess_engine/classical/search_heuristics.py).
#pragma once
#include "search_context.h"

// Exact truncating-toward-zero signed division by compile-time constant D in [2, 32768]
// for all int32_t |n| <= 2^31 - 1 (immune to GCC PGO -Os idiv emission).
template <int32_t D>
inline constexpr int32_t trunc_div_i32_const(int32_t n) {
    static_assert(D >= 2 && D <= 32768, "divisor out of range");
    if constexpr ((D & (D - 1)) == 0) {
        constexpr int K = __builtin_ctz(static_cast<unsigned int>(D));
        return (n + ((n >> 31) & (D - 1))) >> K;
    } else {
        constexpr uint32_t du = static_cast<uint32_t>(D);
        constexpr uint32_t l = 32u - static_cast<uint32_t>(__builtin_clz(du - 1u));
        constexpr uint64_t mult = ((1ULL << (31u + l)) + du - 1ULL) / du;
        constexpr uint32_t shift = 31u + l;
        const uint32_t s = static_cast<uint32_t>(n >> 31);
        const uint32_t u = (static_cast<uint32_t>(n) ^ s) - s;
        const uint32_t q = static_cast<uint32_t>((uint64_t(u) * mult) >> shift);
        return static_cast<int32_t>((q ^ s) - s);
    }
}

template <int32_t LIMIT>
inline int32_t apply_gravity_const(int32_t cur, int32_t bonus) {
    const int32_t cb = std::min(std::max(bonus, -LIMIT), LIMIT);
    if constexpr (LIMIT >= 2 && LIMIT <= 32768) {
        const int32_t ab = cb < 0 ? -cb : cb;
        return cur + cb - trunc_div_i32_const<LIMIT>(cur * ab);
    } else {
        return cur + cb - int32_t((int64_t(cur) * std::abs(cb)) / LIMIT);
    }
}

inline int32_t apply_gravity(int32_t cur, int32_t bonus, int32_t limit) {
    const int32_t cb = std::min(std::max(bonus, -limit), limit);
    return cur + cb - int32_t((int64_t(cur) * std::abs(cb)) / limit);
}

inline int capture_victim_index(int victim_type) {
    if (victim_type < 0) return -1;
    return victim_type >= 6 ? victim_type - 6 : victim_type;
}

inline size_t cont_idx(int slot, int pp, int pto, int pt, int to_sq) {
    return size_t(slot) * 589824ULL + size_t((pp << 6) | pto) * 768ULL + size_t((pt << 6) | to_sq);
}

template <bool SMP>
inline int32_t read_pawn_history(const SearchContext& ctx, uint64_t pawn_key_idx, int pt, int to_sq) {
    if (!hload<SMP>(&ctx.pawn_dirty[pawn_key_idx])) return ctx.pawn_bg;
    const int16_t raw = hload<SMP>(&ctx.pawn_hist[size_t(pawn_key_idx) * 768ULL + size_t((pt << 6) | to_sq)]);
    return raw == PAWN_HIST_UNINIT ? ctx.pawn_bg : int32_t(raw);
}

template <bool SMP>
void update_pawn_history(SearchContext& ctx, uint64_t pawn_key_idx, int pt, int to_sq, int32_t bonus);
template <bool SMP>
void update_continuation_histories_all(SearchContext& ctx, int target_ply, Move move, int pt, int32_t bonus);
void update_low_ply_history(SearchContext& ctx, int ply, Move move, int32_t raw_bonus);
template <bool SMP>
void update_quiet_stats_on_tt_hit(SearchContext& ctx, Move tt_move, int tt_agg, int tt_to,
                                   uint64_t pawn_key_idx, int32_t tt_bonus, int ply);

template <bool SMP>
int32_t get_quiet_stat_score(const SearchContext& ctx, int ply, int from_sq, int to_sq,
                             int agg, uint64_t pawn_key_idx, int32_t cont1_floor = -1000000000);
template <bool SMP>
int32_t get_lmr_stat_score(const SearchContext& ctx, int ply, int to_sq, int agg);
int32_t compute_lmr_reduction_1024(int depth, int move_count, bool improving,
                                   int table_scale_pct, int not_imp_num);

void score_captures_lazy(const Position& pos, ExtMove* moves,
                         int start_idx, int end_idx, const SearchContext& ctx);
template <bool SMP>
void score_captures_with_tt_lazy(const Position& pos, ExtMove* moves,
                                 int move_count, Move tt_move, const SearchContext& ctx, int ply);
void score_qs_captures_only(const Position& pos, ExtMove* moves,
                            int move_count, Move tt_move, const SearchContext& ctx);
template <bool SMP>
int score_quiets(const Position& pos, ExtMove* moves, int start_idx, int end_idx,
                 const SearchContext& ctx, int ply, Move killer_1, Move killer_2, Move counter_move,
                 Move tt_move, Move excluded_move,
                 uint64_t pawn_key_idx, Bitboard pinned_w, Bitboard pinned_b,
                 Bitboard cs_n, Bitboard cs_b, Bitboard cs_r, Bitboard cs_q, Bitboard cs_p,
                 int& good_playable_end_out);

int partial_insertion_sort_moves(ExtMove* moves, int start_idx, int end_idx, int32_t limit);
void insertion_sort_moves(ExtMove* moves, int start_idx, int end_idx);

bool is_repetition(uint64_t key, int halfmove, int ply, const SearchContext& ctx);
inline bool fast_is_repetition(uint64_t key, int halfmove, int ply, const SearchContext& ctx) {
    const int min_ply = std::max(0, ply - halfmove);
    for (int i = ply - 2; i >= min_ply; i -= 2)
        if (ctx.ply_hashes[i] == key) return is_repetition(key, halfmove, ply, ctx);
    if (halfmove > ply && ctx.game_history_count >= 2) return is_repetition(key, halfmove, ply, ctx);
    return false;
}
bool has_upcoming_repetition(const Position& pos, uint64_t key, int halfmove, int ply,
                             const SearchContext& ctx);
