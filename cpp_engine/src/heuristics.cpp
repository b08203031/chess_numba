#include "heuristics.h"

#include <algorithm>
#include <cstdlib>

#include "bitboard.h"
#include "profiler.h"
#include "search_tune.h"
#include "see.h"
#include "tables_generated.h"

namespace {

inline int32_t mvv_lva_base(const Position& pos, Move move, int to_sq, int from_sq, int flag,
                            int& agg_out, int& vrel_out, bool& is_promo_out) {
    int victim = pos.mailbox[to_sq];
    agg_out = pos.mailbox[from_sq];
    if (victim == -1 && flag == FLAG_EN_PASSANT) victim = 0;
    vrel_out = capture_victim_index(victim);
    int32_t mvv = 0;
    if (vrel_out != -1) {
        const int agg_rel = agg_out >= 6 ? agg_out - 6 : agg_out;
        mvv = gen::CAPTURE_ORDER_VICTIM_MULT * gen::MG_MATERIAL_VALUES[vrel_out] -
              gen::CAPTURE_ORDER_AGGRESSOR_MULT * gen::MG_MATERIAL_VALUES[agg_rel];
    }
    is_promo_out = (flag == FLAG_PROMOTION);
    if (is_promo_out)
        mvv += gen::CAPTURE_ORDER_VICTIM_MULT *
               (gen::MG_MATERIAL_VALUES[move_promo(move) + 1] - gen::MG_MATERIAL_VALUES[PAWN]);
    return mvv;
}

inline void compute_threat_by_lesser(const Position& pos, Bitboard& t_pawn, Bitboard& t_rook, Bitboard& t_queen) {
    const int stm = pos.side;
    const int stm_off = stm == WHITE ? 0 : 6;
    const int enemy = stm ^ 1, e_off = 6 - stm_off;
    const Bitboard all_occ = pos.occ[2];
    t_pawn = t_rook = t_queen = 0;
    if (!(pos.pieces[stm_off + KNIGHT] | pos.pieces[stm_off + BISHOP] |
          pos.pieces[stm_off + ROOK] | pos.pieces[stm_off + QUEEN]))
        return;
    const Bitboard ep = pos.pieces[e_off + PAWN];
    if (ep) {
        t_pawn = enemy == WHITE ? (((ep & NOT_A_FILE) << 7) | ((ep & NOT_H_FILE) << 9))
                                : (((ep & NOT_H_FILE) >> 7) | ((ep & NOT_A_FILE) >> 9));
    }
    t_rook = t_pawn;
    if (pos.pieces[stm_off + ROOK] | pos.pieces[stm_off + QUEEN]) {
        for (Bitboard bb = pos.pieces[e_off + KNIGHT]; bb; bb &= bb - 1) t_rook |= KNIGHT_ATTACKS[lsb(bb)];
        for (Bitboard bb = pos.pieces[e_off + BISHOP]; bb; bb &= bb - 1) t_rook |= bishop_attacks(lsb(bb), all_occ);
        t_queen = t_rook;
        if (pos.pieces[stm_off + QUEEN]) {
            for (Bitboard bb = pos.pieces[e_off + ROOK]; bb; bb &= bb - 1) t_queen |= rook_attacks(lsb(bb), all_occ);
        }
    }
}

inline const int16_t* cont_ptr_at(const SearchContext& ctx, int ply, int back, int slot,
                                  const int16_t* zero_cont) {
    if (ply >= back) {
        const auto& e = ctx.search_stack[ply - back];
        if (e.move != 0 && e.piece != -1) {
            const size_t off = size_t(slot) * 589824ULL + size_t((e.piece << 6) | move_to(e.move)) * 768ULL;
            return ctx.cont_hist + off;
        }
    }
    return zero_cont;
}

template <bool SMP, bool IN_LPH, bool PH_DIRTY, bool HAS_THREAT>
void score_quiets_loop(const Position& pos, ExtMove* moves, int start_idx, int end_idx,
                       const SearchContext& ctx, int ply, Move killer_1, Move killer_2, Move counter_move,
                       Bitboard pinned_w, Bitboard pinned_b,
                       const Bitboard cs_for_pt[6], Bitboard cs_all,
                       const Bitboard threat_for_pt[6],
                       const int16_t* ch0, const int16_t* ch1,
                       const int16_t* ch2, const int16_t* ch3,
                       const int16_t* ch4,
                       const int16_t* ph_row, int32_t ph_bg,
                       const int16_t* lph_row, int32_t k1_bonus, int32_t k2_bonus,
                       int32_t cm_bonus, int32_t chk_see_thr) {
    for (int i = start_idx; i < end_idx; ++i) {
        const Move m = moves[i].move;
        const int to_sq = move_to(m), from_sq = move_from(m);
        const int agg = pos.mailbox[from_sq];
        const int rel_pt = agg >= 6 ? agg - 6 : agg;
        const int agg_to = (agg << 6) | to_sq;
        int32_t ph_val = ph_bg;
        if constexpr (PH_DIRTY) {
            const int16_t ph_raw = hload<SMP>(&ph_row[agg_to]);
            if (ph_raw != PAWN_HIST_UNINIT) ph_val = int32_t(ph_raw);
        }
        int32_t lph_t = 0;
        if constexpr (IN_LPH) {
            const int64_t num = int64_t(gen::LPH_ORDER_SCALE) * lph_row[m & gen::LOW_PLY_HISTORY_MASK];
            switch (ply) {
                case 0: lph_t = int32_t(num); break;
                case 1: lph_t = int32_t(floor_div_const<2>(num)); break;
                case 2: lph_t = int32_t(floor_div_const<3>(num)); break;
                case 3: lph_t = int32_t(floor_div_const<4>(num)); break;
                default: lph_t = int32_t(floor_div_const<5>(num)); break;
            }
        }

        int32_t score =
            ctx.history_table[agg][to_sq] * gen::ORDERING_WEIGHT_MAIN +
            ph_val * gen::ORDERING_WEIGHT_PAWN +
            ctx.butterfly_history[from_sq][to_sq] * gen::ORDERING_WEIGHT_BUTTERFLY +
            int32_t(hload<SMP>(&ch0[agg_to])) * gen::ORDERING_WEIGHT_CONT_1 +
            int32_t(hload<SMP>(&ch1[agg_to])) * gen::ORDERING_WEIGHT_CONT_2 +
            int32_t(hload<SMP>(&ch2[agg_to])) * gen::ORDERING_WEIGHT_CONT_3 +
            int32_t(hload<SMP>(&ch3[agg_to])) * gen::ORDERING_WEIGHT_CONT_4 +
            int32_t(hload<SMP>(&ch4[agg_to])) * gen::ORDERING_WEIGHT_CONT_5 +
            lph_t;

        const Bitboard to_bb = sq_bb(to_sq);
        if (m == killer_1) {
            score += k1_bonus;
        } else if (m == killer_2) {
            score += k2_bonus;
        } else if (m == counter_move) {
            score += cm_bonus;
        } else if ((cs_all & to_bb) && (cs_for_pt[rel_pt] & to_bb)) {
            if (!gen::ENABLE_CHECK_SEE_GATE ||
                see_ge(pos, from_sq, to_sq, chk_see_thr, pinned_w, pinned_b, agg, -2, QUEEN))
                score += gen::CHECK_BONUS;
        }

        if constexpr (HAS_THREAT) {
            const Bitboard threat_bb = threat_for_pt[rel_pt];
            if (threat_bb) {
                const Bitboard from_bb = sq_bb(from_sq);
                const int from_t = (threat_bb & from_bb) ? 1 : 0;
                const int to_t = (threat_bb & to_bb) ? 1 : 0;
                if (from_t != to_t)
                    score += gen::MG_MATERIAL_VALUES[rel_pt] * gen::QUIET_THREAT_BY_LESSER_MULT * (from_t - to_t);
            }
        }
        moves[i].score = score;
    }
}

}  // namespace

template <bool SMP>
void update_pawn_history(SearchContext& ctx, uint64_t pawn_key_idx, int pt, int to_sq, int32_t bonus) {
    const int32_t num = bonus > gen::HISTORY_PAWN_MALUS_THRESHOLD ? gen::HISTORY_PAWN_BONUS_NUM
                                                                  : gen::HISTORY_PAWN_MALUS_NUM;
    static_assert(gen::HISTORY_PAWN_SCALE_DEN == 1024, "expected 1024");
    const int32_t scaled = int32_t(trunc_div_pow2_const<10>(int64_t(bonus) * num));
    const size_t idx = size_t(pawn_key_idx) * 768ULL + size_t((pt << 6) | to_sq);
    const int16_t raw = hload<SMP>(&ctx.pawn_hist[idx]);
    const int32_t cur = raw == PAWN_HIST_UNINIT ? ctx.pawn_bg : int32_t(raw);
    hstore<SMP>(&ctx.pawn_hist[idx], int16_t(apply_gravity_const<gen::HISTORY_MAX_PAWN>(cur, scaled)));
    hstore<SMP>(&ctx.pawn_dirty[pawn_key_idx], uint8_t(1));
}

template <bool SMP>
void update_continuation_histories_all(SearchContext& ctx, int target_ply, Move move, int pt, int32_t bonus) {
    static constexpr int BACKS[5] = {1, 2, 3, 4, 6};
    const int curr_to = move_to(move);
    for (int slot = 0; slot < 5; ++slot) {
        const int back = BACKS[slot];
        if (target_ply >= back) {
            const auto& e = ctx.search_stack[target_ply - back];
            if (e.move != 0 && e.piece != -1) {
                const size_t idx = cont_idx(slot, e.piece, move_to(e.move), pt, curr_to);
                const int32_t cur = hload<SMP>(&ctx.cont_hist[idx]);
                hstore<SMP>(&ctx.cont_hist[idx], int16_t(apply_gravity_const<gen::HISTORY_MAX_CONTINUATION>(cur, bonus)));
            }
        }
    }
}

void update_low_ply_history(SearchContext& ctx, int ply, Move move, int32_t raw_bonus) {
    if (ply < 0 || ply >= gen::LOW_PLY_HISTORY_SIZE) return;
    const size_t idx = size_t(ply) * gen::LOW_PLY_HISTORY_MOVE_SLOTS + size_t(move & gen::LOW_PLY_HISTORY_MASK);
    static_assert(gen::HISTORY_LPH_SCALE_DEN == 1024, "expected 1024");
    const int32_t scaled = int32_t(trunc_div_pow2_const<10>(int64_t(raw_bonus) * gen::HISTORY_LPH_SCALE_NUM));
    const int32_t clamped = std::min(std::max(scaled, -gen::LOW_PLY_HISTORY_MAX), gen::LOW_PLY_HISTORY_MAX);
    const int32_t curr = ctx.low_ply_history[idx];
    const int32_t ac = clamped < 0 ? -clamped : clamped;
    ctx.low_ply_history[idx] = int16_t(curr + clamped - (curr * ac) / gen::LOW_PLY_HISTORY_MAX);
}

template <bool SMP>
void update_quiet_stats_on_tt_hit(SearchContext& ctx, Move tt_move, int tt_agg, int tt_to,
                                   uint64_t pawn_key_idx, int32_t tt_bonus, int ply) {
    ctx.history_table[tt_agg][tt_to] = apply_gravity_const<gen::HISTORY_MAX_MAIN>(ctx.history_table[tt_agg][tt_to], tt_bonus);
    const int tt_from = move_from(tt_move);
    ctx.butterfly_history[tt_from][tt_to] = apply_gravity_const<gen::HISTORY_MAX_BUTTERFLY>(ctx.butterfly_history[tt_from][tt_to], tt_bonus);
    update_pawn_history<SMP>(ctx, pawn_key_idx, tt_agg, tt_to, tt_bonus);
    if (ply < gen::LOW_PLY_HISTORY_SIZE) update_low_ply_history(ctx, ply, tt_move, tt_bonus);
    update_continuation_histories_all<SMP>(ctx, ply, tt_move, tt_agg, tt_bonus);
}

template <bool SMP>
int32_t get_quiet_stat_score(const SearchContext& ctx, int ply, int from_sq, int to_sq,
                             int agg, uint64_t pawn_key_idx, int32_t cont1_floor) {
    const int32_t ph_val = read_pawn_history<SMP>(ctx, pawn_key_idx, agg, to_sq);
    int32_t s = ctx.history_table[agg][to_sq] * gen::HISTORY_WEIGHT_MAIN + ph_val * 2 +
                ctx.butterfly_history[from_sq][to_sq];
    if (ply > 0) {
        const auto& e = ctx.search_stack[ply - 1];
        if (e.move != 0 && e.piece != -1) {
            const int32_t c1 = int32_t(hload<SMP>(&ctx.cont_hist[cont_idx(0, e.piece, move_to(e.move), agg, to_sq)])) * gen::HISTORY_WEIGHT_CONT_1;
            s += c1 < cont1_floor ? cont1_floor : c1;
        }
    }
    static constexpr int W[4] = {gen::HISTORY_WEIGHT_CONT_2, gen::HISTORY_WEIGHT_CONT_3,
                                 gen::HISTORY_WEIGHT_CONT_4, gen::HISTORY_WEIGHT_CONT_5};
    static constexpr int MIN_P[4] = {1, 2, 3, 5};
    static constexpr int BACKS[4] = {2, 3, 4, 6};
    for (int k = 0; k < 4; ++k) {
        if (ply > MIN_P[k]) {
            const auto& e = ctx.search_stack[ply - BACKS[k]];
            if (e.move != 0 && e.piece != -1)
                s += int32_t(hload<SMP>(&ctx.cont_hist[cont_idx(k + 1, e.piece, move_to(e.move), agg, to_sq)])) * W[k];
        }
    }
    return s;
}

template <bool SMP>
int32_t get_lmr_stat_score(const SearchContext& ctx, int ply, int to_sq, int agg) {
    int32_t score = ctx.history_table[agg][to_sq] * 2;
    for (int slot = 0; slot < 2; ++slot) {
        if (ply > slot) {
            const auto& e = ctx.search_stack[ply - slot - 1];
            if (e.move != 0 && e.piece != -1)
                score += int32_t(hload<SMP>(&ctx.cont_hist[cont_idx(slot, e.piece, move_to(e.move), agg, to_sq)]));
        }
    }
    return score;
}

int32_t compute_lmr_reduction_1024(int depth, int move_count, bool improving,
                                   int table_scale_pct, int not_imp_num) {
    const int d = std::min(depth, 255), mc = std::min(move_count, 255);
    if (d < 1 || mc < 1) return 0;
    int64_t r_scale = int64_t(gen::REDUCTIONS[d]) * int64_t(gen::REDUCTIONS[mc]);
    if (table_scale_pct != 100) r_scale = floor_div_const<100>(r_scale * table_scale_pct);
    int64_t r = r_scale + gen::LMR_REDUCTION_BASE_ADD;
    if (!improving) r += floor_div_const<gen::LMR_NOT_IMP_DEN>(r_scale * not_imp_num);
    return int32_t(r);
}

void score_captures_lazy(const Position& pos, ExtMove* moves,
                         int start_idx, int end_idx, const SearchContext& ctx) {
    PROF_SCOPE(PROF_SCORE_CAPS);
    for (int i = start_idx; i < end_idx; ++i) {
        const Move m = moves[i].move;
        int agg = -1, vrel = -1;
        bool is_promo = false;
        const int32_t mvv = mvv_lva_base(pos, m, move_to(m), move_from(m), move_flag(m), agg, vrel, is_promo);
        moves[i].score = vrel != -1 ? mvv + ctx.capture_history[agg][move_to(m)][vrel] : mvv;
    }
}

template <bool SMP>
void score_captures_with_tt_lazy(const Position& pos, ExtMove* moves,
                                 int move_count, Move tt_move, const SearchContext& ctx, int ply) {
    const uint64_t pawn_key_idx = pos.pawn_key & uint64_t(ACTIVE_PAWN_HISTORY_MASK);
    for (int i = 0; i < move_count; ++i) {
        const Move m = moves[i].move;
        if (m == tt_move) {
            moves[i].score = gen::SCORE_TT_MOVE;
            continue;
        }
        int agg = -1, vrel = -1;
        bool is_promo = false;
        const int to_sq = move_to(m), from_sq = move_from(m);
        int32_t sc = mvv_lva_base(pos, m, to_sq, from_sq, move_flag(m), agg, vrel, is_promo);
        if (vrel != -1) {
            sc += gen::QS_EVASION_CAPTURE_BUCKET + ctx.capture_history[agg][to_sq][vrel];
        } else if (is_promo) {
            sc += gen::QS_EVASION_CAPTURE_BUCKET;
        } else if (agg >= 0) {
            sc = get_quiet_stat_score<SMP>(ctx, ply, from_sq, to_sq, agg, pawn_key_idx);
            sc = std::max(-gen::QS_EVASION_QUIET_CLAMP, std::min(gen::QS_EVASION_QUIET_CLAMP, sc));
        }
        moves[i].score = sc;
    }
}

void score_qs_captures_only(const Position& pos, ExtMove* moves,
                            int move_count, Move tt_move, const SearchContext& ctx) {
    for (int i = 0; i < move_count; ++i) {
        const Move m = moves[i].move;
        if (m == tt_move) {
            moves[i].score = gen::SCORE_TT_MOVE;
            continue;
        }
        int agg = -1, vrel = -1;
        bool is_promo = false;
        const int to_sq = move_to(m);
        int32_t sc = mvv_lva_base(pos, m, to_sq, move_from(m), move_flag(m), agg, vrel, is_promo);
        if (vrel != -1) sc += gen::QS_EVASION_CAPTURE_BUCKET + ctx.capture_history[agg][to_sq][vrel];
        else if (is_promo) sc += gen::QS_EVASION_CAPTURE_BUCKET;
        moves[i].score = sc;
    }
}

template <bool SMP>
[[gnu::noinline]] void score_quiets(const Position& pos, ExtMove* moves, int start_idx, int end_idx,
                  const SearchContext& ctx, int ply, Move killer_1, Move killer_2, Move counter_move,
                  uint64_t pawn_key_idx, Bitboard pinned_w, Bitboard pinned_b,
                  Bitboard cs_n, Bitboard cs_b, Bitboard cs_r, Bitboard cs_q, Bitboard cs_p) {
    if (start_idx >= end_idx) return;
    PROF_SCOPE(PROF_SCORE_QUIETS);
    static const int16_t ZERO_CONT[12 * 64] = {};

    const int16_t* ch0 = cont_ptr_at(ctx, ply, 1, 0, ZERO_CONT);
    const int16_t* ch1 = cont_ptr_at(ctx, ply, 2, 1, ZERO_CONT);
    const int16_t* ch2 = cont_ptr_at(ctx, ply, 3, 2, ZERO_CONT);
    const int16_t* ch3 = cont_ptr_at(ctx, ply, 4, 3, ZERO_CONT);
    const int16_t* ch4 = cont_ptr_at(ctx, ply, 6, 4, ZERO_CONT);
    const int16_t* ph_row = ctx.pawn_hist + size_t(pawn_key_idx) * 768ULL;
    const bool ph_dirty = hload<SMP>(&ctx.pawn_dirty[pawn_key_idx]) != 0;

    const size_t stm_row = size_t(pos.side == WHITE ? 0 : 6) << 6;
    __builtin_prefetch(ch0 + stm_row, 0, 1);
    __builtin_prefetch(ch1 + stm_row, 0, 1);
    __builtin_prefetch(ch2 + stm_row, 0, 1);
    if (ph_dirty) __builtin_prefetch(ph_row + stm_row, 0, 1);

    Bitboard cs_all = cs_n | cs_b | cs_r | cs_q | cs_p;
    if (!cs_all) {
        const int ek_sq = lsb(pos.pieces[pos.side == WHITE ? 11 : 5]);
        cs_n = KNIGHT_ATTACKS[ek_sq];
        cs_b = bishop_attacks(ek_sq, pos.occ[2]);
        cs_r = rook_attacks(ek_sq, pos.occ[2]);
        cs_q = cs_b | cs_r;
        cs_p = PAWN_ATTACKS[pos.side][ek_sq];
        cs_all = cs_n | cs_b | cs_r | cs_q | cs_p;
    }
    const Bitboard cs_for_pt[6] = {cs_p, cs_n, cs_b, cs_r, cs_q, 0ULL};

    Bitboard t_pawn = 0, t_rook = 0, t_queen = 0;
    compute_threat_by_lesser(pos, t_pawn, t_rook, t_queen);
    const bool has_threat = (t_pawn | t_rook | t_queen) != 0;
    const Bitboard threat_for_pt[6] = {0ULL, t_pawn, t_pawn, t_rook, t_queen, 0ULL};

    const int32_t ph_bg = ctx.pawn_bg;
    const bool in_lph = ply >= 0 && ply < gen::LOW_PLY_HISTORY_SIZE;
    const int16_t* lph_row = in_lph ? (ctx.low_ply_history.data() + size_t(ply) * gen::LOW_PLY_HISTORY_MOVE_SLOTS) : nullptr;
    const int32_t k1_bonus = ctx.tune[TUNE_ORDER_KILLER_1];
    const int32_t cm_bonus = ctx.tune[TUNE_ORDER_COUNTER];
    const int32_t k2_bonus = int32_t(floor_div_const<2>(int64_t(k1_bonus) + cm_bonus));
    const int32_t chk_see_thr = ctx.tune[TUNE_CHECK_SEE_THR];

    const int mode = (in_lph ? 4 : 0) | (ph_dirty ? 2 : 0) | (has_threat ? 1 : 0);
    switch (mode) {
        case 0: score_quiets_loop<SMP, false, false, false>(pos, moves, start_idx, end_idx, ctx, ply, killer_1, killer_2, counter_move, pinned_w, pinned_b, cs_for_pt, cs_all, threat_for_pt, ch0, ch1, ch2, ch3, ch4, ph_row, ph_bg, lph_row, k1_bonus, k2_bonus, cm_bonus, chk_see_thr); break;
        case 1: score_quiets_loop<SMP, false, false, true>(pos, moves, start_idx, end_idx, ctx, ply, killer_1, killer_2, counter_move, pinned_w, pinned_b, cs_for_pt, cs_all, threat_for_pt, ch0, ch1, ch2, ch3, ch4, ph_row, ph_bg, lph_row, k1_bonus, k2_bonus, cm_bonus, chk_see_thr); break;
        case 2: score_quiets_loop<SMP, false, true, false>(pos, moves, start_idx, end_idx, ctx, ply, killer_1, killer_2, counter_move, pinned_w, pinned_b, cs_for_pt, cs_all, threat_for_pt, ch0, ch1, ch2, ch3, ch4, ph_row, ph_bg, lph_row, k1_bonus, k2_bonus, cm_bonus, chk_see_thr); break;
        case 3: score_quiets_loop<SMP, false, true, true>(pos, moves, start_idx, end_idx, ctx, ply, killer_1, killer_2, counter_move, pinned_w, pinned_b, cs_for_pt, cs_all, threat_for_pt, ch0, ch1, ch2, ch3, ch4, ph_row, ph_bg, lph_row, k1_bonus, k2_bonus, cm_bonus, chk_see_thr); break;
        case 4: score_quiets_loop<SMP, true, false, false>(pos, moves, start_idx, end_idx, ctx, ply, killer_1, killer_2, counter_move, pinned_w, pinned_b, cs_for_pt, cs_all, threat_for_pt, ch0, ch1, ch2, ch3, ch4, ph_row, ph_bg, lph_row, k1_bonus, k2_bonus, cm_bonus, chk_see_thr); break;
        case 5: score_quiets_loop<SMP, true, false, true>(pos, moves, start_idx, end_idx, ctx, ply, killer_1, killer_2, counter_move, pinned_w, pinned_b, cs_for_pt, cs_all, threat_for_pt, ch0, ch1, ch2, ch3, ch4, ph_row, ph_bg, lph_row, k1_bonus, k2_bonus, cm_bonus, chk_see_thr); break;
        case 6: score_quiets_loop<SMP, true, true, false>(pos, moves, start_idx, end_idx, ctx, ply, killer_1, killer_2, counter_move, pinned_w, pinned_b, cs_for_pt, cs_all, threat_for_pt, ch0, ch1, ch2, ch3, ch4, ph_row, ph_bg, lph_row, k1_bonus, k2_bonus, cm_bonus, chk_see_thr); break;
        default: score_quiets_loop<SMP, true, true, true>(pos, moves, start_idx, end_idx, ctx, ply, killer_1, killer_2, counter_move, pinned_w, pinned_b, cs_for_pt, cs_all, threat_for_pt, ch0, ch1, ch2, ch3, ch4, ph_row, ph_bg, lph_row, k1_bonus, k2_bonus, cm_bonus, chk_see_thr); break;
    }
}

int partial_insertion_sort_moves(ExtMove* moves, int start_idx, int end_idx, int32_t limit) {
    int sorted_end = start_idx - 1;
    for (int p = start_idx; p < end_idx; ++p) {
        if (moves[p].score >= limit) {
            const ExtMove tmp = moves[p];
            ++sorted_end;
            if (p != sorted_end) moves[p] = moves[sorted_end];
            int q = sorted_end;
            while (q > start_idx && moves[q - 1].score < tmp.score) {
                moves[q] = moves[q - 1];
                --q;
            }
            moves[q] = tmp;
        }
    }
    return sorted_end + 1;
}

void insertion_sort_moves(ExtMove* moves, int start_idx, int end_idx) {
    for (int p = start_idx + 1; p < end_idx; ++p) {
        const ExtMove tmp = moves[p];
        int q = p;
        while (q > start_idx && moves[q - 1].score < tmp.score) {
            moves[q] = moves[q - 1];
            --q;
        }
        moves[q] = tmp;
    }
}

[[gnu::noinline]] bool is_repetition(uint64_t key, int halfmove, int ply, const SearchContext& ctx) {
    if (halfmove < 2) return false;
    const int min_ply = std::max(0, ply - halfmove);
    int root_hit = 0;
    for (int i = ply - 2; i >= min_ply; i -= 2) {
        if (ctx.search_stack[i + 1].move == 0 || ctx.search_stack[i].move == 0) return false;
        if (ctx.search_stack[i].ply_hash == key) {
            if (i > 0) return true;
            ++root_hit;
        }
    }
    const int hist_to_check = halfmove - ply;
    if (hist_to_check < 1 || ((ply & 1) && ctx.search_stack[0].move == 0)) return false;
    int prior_hits = root_hit;
    const int count = ctx.game_history_count;
    const int start_idx = count - ((ply & 1) ? 2 : 3);
    const int end_idx = std::max(0, count - hist_to_check - 1);
    for (int j = start_idx; j >= end_idx; j -= 2) {
        if (ctx.game_history[j] == key) {
            ++prior_hits;
            if (prior_hits >= 2) return true;
        }
    }
    return false;
}

[[gnu::noinline]] bool has_upcoming_repetition(const Position& pos, uint64_t key, int halfmove, int ply,
                             const SearchContext& ctx) {
    PROF_SCOPE(PROF_REP_CHECK);
    if (halfmove < 3 || ply <= 0) return false;
    const int count = std::min(ctx.game_history_count, 1024);
    const int max_dist = count > 1 ? ply + (count - 1) : ply;
    const int end = std::min(halfmove, max_dist);
    if (end < 3) return false;

    if (ctx.search_stack[ply - 1].move == 0) return false;
    uint64_t other = key ^ ctx.search_stack[ply - 1].ply_hash ^ gen::SIDE_TO_MOVE_KEY;
    const Bitboard all_occ = pos.occ[0] | pos.occ[1];
    const Bitboard our_occ = pos.occ[pos.side];

    for (int i = 3; i <= end; i += 2) {
        const int d1 = i - 1;
        uint64_t k1, k2;
        if (d1 <= ply) {
            if (ctx.search_stack[ply - d1].move == 0) return false;
            k1 = ctx.search_stack[ply - d1].ply_hash;
        } else {
            k1 = ctx.game_history[count - 1 - (d1 - ply)];
        }
        if (i <= ply) {
            if (ctx.search_stack[ply - i].move == 0) return false;
            k2 = ctx.search_stack[ply - i].ply_hash;
        } else {
            k2 = ctx.game_history[count - 1 - (i - ply)];
        }

        other ^= k1 ^ k2 ^ gen::SIDE_TO_MOVE_KEY;
        if (other != 0) continue;

        const uint64_t move_key = key ^ k2;
        size_t j = size_t(move_key & CUCKOO_TABLE_MASK);
        if (CUCKOO_KEYS[j] != move_key) j = size_t((move_key >> 16) & CUCKOO_TABLE_MASK);
        if (CUCKOO_KEYS[j] == move_key) {
            const Move mv = CUCKOO_MOVES[j];
            const int s1 = move_from(mv), s2 = move_to(mv);
            if (!(SQUARES_BETWEEN[s1][s2] & all_occ) && (our_occ & (sq_bb(s1) | sq_bb(s2)))) {
                if (ply > i) return true;
                if (count > 0) {
                    const int start_k = ((i - ply) & 1) == 0 ? (count - 1) : (count - 2);
                    const int min_k = std::max(0, count - 1 - (halfmove - ply));
                    int hits = 0;
                    for (int k = start_k; k >= min_k; k -= 2) {
                        if (ctx.game_history[k] == k2) {
                            ++hits;
                            if (hits >= 2) return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

template void update_pawn_history<false>(SearchContext&, uint64_t, int, int, int32_t);
template void update_pawn_history<true>(SearchContext&, uint64_t, int, int, int32_t);
template void update_continuation_histories_all<false>(SearchContext&, int, Move, int, int32_t);
template void update_continuation_histories_all<true>(SearchContext&, int, Move, int, int32_t);
template void update_quiet_stats_on_tt_hit<false>(SearchContext&, Move, int, int, uint64_t, int32_t, int);
template void update_quiet_stats_on_tt_hit<true>(SearchContext&, Move, int, int, uint64_t, int32_t, int);
template int32_t get_quiet_stat_score<false>(const SearchContext&, int, int, int, int, uint64_t, int32_t);
template int32_t get_quiet_stat_score<true>(const SearchContext&, int, int, int, int, uint64_t, int32_t);
template int32_t get_lmr_stat_score<false>(const SearchContext&, int, int, int);
template int32_t get_lmr_stat_score<true>(const SearchContext&, int, int, int);
template void score_captures_with_tt_lazy<false>(const Position&, ExtMove*, int, Move, const SearchContext&, int);
template void score_captures_with_tt_lazy<true>(const Position&, ExtMove*, int, Move, const SearchContext&, int);
template void score_quiets<false>(const Position&, ExtMove*, int, int, const SearchContext&, int, Move, Move, Move, uint64_t, Bitboard, Bitboard, Bitboard, Bitboard, Bitboard, Bitboard, Bitboard);
template void score_quiets<true>(const Position&, ExtMove*, int, int, const SearchContext&, int, Move, Move, Move, uint64_t, Bitboard, Bitboard, Bitboard, Bitboard, Bitboard, Bitboard, Bitboard);
