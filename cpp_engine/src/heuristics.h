// Move ordering, gravity histories, LMR helpers, and repetition/Cuckoo detection
// (port of chess_engine/classical/search_heuristics.py).
#pragma once
#include "search_context.h"

template <int32_t LIMIT>
inline int32_t apply_gravity_const(int32_t cur, int32_t bonus) {
    const int32_t cb = std::min(std::max(bonus, -LIMIT), LIMIT);
    if constexpr (LIMIT <= 32768) {
        const int32_t ab = cb < 0 ? -cb : cb;
        return cur + cb - (cur * ab) / LIMIT;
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

inline int32_t read_pawn_history(const SearchContext& ctx, uint64_t pawn_key_idx, int pt, int to_sq) {
    if (!rload(ctx.pawn_dirty[pawn_key_idx])) return ctx.pawn_bg;
    const int16_t raw = rload(ctx.pawn_hist[size_t(pawn_key_idx) * 768ULL + size_t((pt << 6) | to_sq)]);
    return raw == PAWN_HIST_UNINIT ? ctx.pawn_bg : int32_t(raw);
}

void update_pawn_history(SearchContext& ctx, uint64_t pawn_key_idx, int pt, int to_sq, int32_t bonus);
void update_continuation_histories_all(SearchContext& ctx, int target_ply, Move move, int pt, int32_t bonus);
void update_low_ply_history(SearchContext& ctx, int ply, Move move, int32_t raw_bonus);
void update_quiet_stats_on_tt_hit(SearchContext& ctx, Move tt_move, int tt_agg, int tt_to,
                                   uint64_t pawn_key_idx, int32_t tt_bonus, int ply);

int32_t get_quiet_stat_score(const SearchContext& ctx, int ply, int from_sq, int to_sq,
                             int agg, uint64_t pawn_key_idx, int32_t cont1_floor = -1000000000);
int32_t get_lmr_stat_score(const SearchContext& ctx, int ply, int to_sq, int agg);
int32_t compute_lmr_reduction_1024(int depth, int move_count, bool improving,
                                   int table_scale_pct, int not_imp_num);

void score_captures_lazy(const Position& pos, ExtMove* moves,
                         int start_idx, int end_idx, const SearchContext& ctx);
void score_captures_with_tt_lazy(const Position& pos, ExtMove* moves,
                                 int move_count, Move tt_move, const SearchContext& ctx, int ply);
void score_qs_captures_only(const Position& pos, ExtMove* moves,
                            int move_count, Move tt_move, const SearchContext& ctx);
extern const std::atomic<int16_t> ZERO_CONT_ROW[12 * 64];

inline void ensure_hist_ptrs(const SearchContext& ctx, NodeState& ns, int ply) {
    if (!ns.hist_ptrs_ready) {
        static constexpr int BACKS[5] = {1, 2, 3, 4, 6};
        for (int slot = 0; slot < 5; ++slot) {
            const int back = BACKS[slot];
            const std::atomic<int16_t>* ptr = ZERO_CONT_ROW;
            if (ply >= back) {
                const auto& e = ctx.search_stack[ply - back];
                if (e.move != 0 && e.piece != -1) {
                    const size_t off = size_t(slot) * 589824ULL +
                                       size_t((e.piece << 6) | move_to(e.move)) * 768ULL;
                    ptr = ctx.cont_hist + off;
                }
            }
            ns.ch[slot] = ptr;
        }
        ns.ph_row = ctx.pawn_hist + size_t(ns.pawn_key_idx) * 768ULL;
        ns.ph_dirty = rload(ctx.pawn_dirty[ns.pawn_key_idx]) != 0;
        ns.hist_ptrs_ready = true;
    } else if (!ns.ph_dirty) {
        ns.ph_dirty = rload(ctx.pawn_dirty[ns.pawn_key_idx]) != 0;
    }
}

void score_quiets(const Position& pos, ExtMove* moves, int start_idx, int end_idx,
                  const SearchContext& ctx, NodeState& ns, int ply,
                  Move killer_1, Move killer_2, Move counter_move,
                  Bitboard pinned_w, Bitboard pinned_b,
                  Bitboard cs_n, Bitboard cs_b, Bitboard cs_r, Bitboard cs_q, Bitboard cs_p);

int partial_insertion_sort_moves(ExtMove* moves, int start_idx, int end_idx, int32_t limit);

bool is_repetition(uint64_t key, int halfmove, int ply, const SearchContext& ctx);
inline bool fast_is_repetition(uint64_t key, int halfmove, int ply, const SearchContext& ctx) {
    const int min_ply = std::max(0, ply - halfmove);
    for (int i = ply - 2; i >= min_ply; i -= 2)
        if (ctx.ply_hashes[i] == key) return is_repetition(key, halfmove, ply, ctx);
    if (halfmove > ply && ctx.game_history_count > 0) return is_repetition(key, halfmove, ply, ctx);
    return false;
}
bool has_upcoming_repetition(const Position& pos, uint64_t key, int halfmove, int ply,
                             const SearchContext& ctx);
