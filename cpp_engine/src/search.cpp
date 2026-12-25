#include "search.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <tuple>
#include <utility>

#include "bitboard.h"
#include "heuristics.h"
#include "movegen.h"
#include "profiler.h"
#include "see.h"

namespace {

inline bool is_win(int32_t v) { return v >= gen::VALUE_KNOWN_WIN; }
inline bool is_loss(int32_t v) { return v <= -gen::VALUE_KNOWN_WIN; }
inline bool is_decisive(int32_t v) { return std::abs(v) >= gen::MATE_IN_MAX_PLY; }

inline int64_t now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

inline int32_t trunc_div_pow2_i32(int64_t x, int k) {
    const int64_t mask = (1LL << k) - 1LL;
    return int32_t((x + ((x >> 63) & mask)) >> k);
}

struct SearchFastDivTables {
    FastDiv64 allnode[MAX_PLY];
    FastDiv64 failhigh[MAX_PLY];

    SearchFastDivTables() {
        for (int d = 0; d < MAX_PLY; ++d) {
            allnode[d] = FastDiv64::make(int64_t(gen::LMR_ALLNODE_SCALE_DENOM_BASE) * d +
                                         gen::LMR_ALLNODE_SCALE_DENOM_OFFSET);
            failhigh[d] = FastDiv64::make(int64_t(d) + 1);
        }
    }
};

const SearchFastDivTables& search_fast_divs() {
    static const SearchFastDivTables t;
    return t;
}

inline int32_t fast_lmr_dyn_div(const SearchContext& ctx, int depth, int64_t num) {
    if (__builtin_expect(depth >= 0 && depth < MAX_PLY, 1)) {
        const FastDiv64& fd = ctx.lmr_dyn_div[depth];
        if (__builtin_expect(fd.valid(), 1)) return int32_t(fd.apply(num));
    }
    const int64_t dyn_div = gen::LMR_STAT_SCORE_DIV +
                            std::max(0, depth - gen::LMR_DIVISOR_MIN_DEPTH) * int64_t(ctx.tune[TUNE_LMR_DIV_STEP]);
    return int32_t(num / dyn_div);
}

inline int32_t fast_allnode_div(int depth, int64_t num) {
    if (__builtin_expect(depth >= 0 && depth < MAX_PLY, 1)) {
        const FastDiv64& fd = search_fast_divs().allnode[depth];
        if (__builtin_expect(fd.valid(), 1)) return int32_t(fd.apply(num));
    }
    return int32_t(num / (int64_t(gen::LMR_ALLNODE_SCALE_DENOM_BASE) * depth + gen::LMR_ALLNODE_SCALE_DENOM_OFFSET));
}

inline int32_t fast_failhigh_div(int depth, int64_t num) {
    if (__builtin_expect(depth >= 1 && depth < MAX_PLY, 1)) {
        const FastDiv64& fd = search_fast_divs().failhigh[depth];
        if (__builtin_expect(fd.valid(), 1)) return int32_t(fd.apply(num));
    }
    return int32_t(num / (depth + 1));
}

inline bool is_stalemate_last_piece_sac(int32_t alpha, int32_t side_non_pawn_count, int pt) {
    if (alpha >= 0 || side_non_pawn_count != 1 || pt < 0) return false;
    const int rel = pt >= 6 ? pt - 6 : pt;
    return rel >= KNIGHT && rel <= QUEEN;
}

template <bool SMP>
inline void check_stop(SearchContext& ctx) {
    if ((ctx.nodes_searched & uint64_t(gen::STOP_CHECK_MASK)) != 0) return;
    if constexpr (SMP) {
        const uint64_t total_local = ctx.main_committed_nodes + ctx.nodes_searched;
        ctx.published_nodes.store(total_local, std::memory_order_relaxed);
        if (ctx.node_limit > 0) {
            if (ctx.helper_published_count == 0) {
                if (ctx.nodes_searched >= ctx.node_limit)
                    ctx.stop_flag->store(true, std::memory_order_relaxed);
            } else {
                uint64_t combined = total_local;
                for (int i = 0; i < ctx.helper_published_count; ++i)
                    combined += ctx.helper_published[i]->load(std::memory_order_relaxed);
                if (combined >= ctx.node_limit)
                    ctx.stop_flag->store(true, std::memory_order_relaxed);
            }
        } else if (ctx.use_time_limit && now_ns() >= ctx.end_time_ns) {
            ctx.stop_flag->store(true, std::memory_order_relaxed);
        }
    } else {
        if (ctx.node_limit > 0) {
            if (ctx.nodes_searched >= ctx.node_limit)
                ctx.stop_flag->store(true, std::memory_order_relaxed);
        } else if (ctx.use_time_limit && now_ns() >= ctx.end_time_ns) {
            ctx.stop_flag->store(true, std::memory_order_relaxed);
        }
    }
}

inline bool stopped(const SearchContext& ctx) {
    return ctx.stop_flag->load(std::memory_order_relaxed);
}

inline int32_t value_from_tt(int32_t raw_score, int ply, int halfmove) {
    const int32_t score = std::min(std::max(raw_score, -gen::MATE_SCORE), gen::MATE_SCORE);
    if (score > gen::MATE_IN_MAX_PLY)
        return (gen::MATE_SCORE - score) > (gen::FIFTY_MOVE_RULE_LIMIT - halfmove)
                   ? gen::VALUE_KNOWN_WIN
                   : (score - ply);
    if (score < -gen::MATE_IN_MAX_PLY)
        return (gen::MATE_SCORE + score) > (gen::FIFTY_MOVE_RULE_LIMIT - halfmove)
                   ? -gen::VALUE_KNOWN_WIN
                   : (score + ply);
    return score;
}

inline int32_t score_to_tt(int32_t score, int ply) {
    if (score > gen::MATE_IN_MAX_PLY) return score + ply;
    if (score < -gen::MATE_IN_MAX_PLY) return score - ply;
    return score;
}

template <bool SMP>
int32_t apply_correction_history(const Position& pos, const SearchContext& ctx, int32_t raw_eval, int ply) {
    if (is_win(raw_eval) || is_loss(raw_eval) || is_decisive(raw_eval)) return raw_eval;
    const uint64_t side = uint64_t(pos.side);
    const uint64_t color_off = side << gen::CORRECTION_COLOR_SHIFT;
    const int64_t pawn_corr = hload<SMP>(&ctx.pawn_corr[(pos.pawn_key & uint64_t(gen::CORRECTION_COLOR_MASK)) | color_off]);
    const int64_t minor_corr = hload<SMP>(&ctx.minor_corr[(pos.minor_key & uint64_t(gen::CORRECTION_COLOR_MASK)) | color_off]);
    const uint64_t np_idx = pos.np_key[pos.side] & uint64_t(gen::CORRECTION_HISTORY_MASK);
    const int64_t np_corr = pos.side == WHITE ? hload<SMP>(&ctx.np_corr_w[np_idx]) : hload<SMP>(&ctx.np_corr_b[np_idx]);

    int64_t corr_sum = pawn_corr * gen::CORRECTION_HISTORY_PAWN_WEIGHT +
                       minor_corr * gen::CORRECTION_HISTORY_MINOR_WEIGHT +
                       np_corr * gen::CORRECTION_HISTORY_NON_PAWN_WEIGHT;

    int64_t cntcv = gen::CORRECTION_HISTORY_CNTCV_FALLBACK;
    if (ply > 0) {
        const auto& s1 = ctx.search_stack[ply - 1];
        if (s1.move != 0 && s1.piece != -1) {
            const size_t p_prev = size_t((s1.piece << 6) | move_to(s1.move));
            int64_t val2 = 0, val4 = 0;
            if (ply >= 2) {
                const auto& s2 = ctx.search_stack[ply - 2];
                if (s2.move != 0 && s2.piece != -1)
                    val2 = ctx.cont_corr[size_t((s2.piece << 6) | move_to(s2.move)) * 768ULL + p_prev];
            }
            if (ply >= 4) {
                const auto& s4 = ctx.search_stack[ply - 4];
                if (s4.move != 0 && s4.piece != -1)
                    val4 = ctx.cont_corr[size_t((s4.piece << 6) | move_to(s4.move)) * 768ULL + p_prev];
            }
            cntcv = int64_t(gen::CORRECTION_CNTCV_WEIGHT) * (val2 + val4);
        }
    }
    corr_sum += cntcv;
    int32_t corrected = raw_eval + int32_t(corr_sum / gen::CORRECTION_HISTORY_DIVISOR);
    if (corrected >= gen::VALUE_KNOWN_WIN) corrected = gen::VALUE_KNOWN_WIN - 1;
    else if (corrected <= -gen::VALUE_KNOWN_WIN) corrected = -gen::VALUE_KNOWN_WIN + 1;
    return std::min(std::max(corrected, gen::SCORE_MIN), gen::SCORE_MAX);
}

inline int32_t update_corr_entry(int32_t curr, int32_t bonus) {
    static_assert(gen::CORRECTION_HISTORY_LIMIT == 1024, "expected 1024");
    return curr + bonus - int32_t(trunc_div_pow2_const<10>(int64_t(curr) * std::abs(bonus)));
}

inline void copy_pv_row(SearchContext& ctx, int row, Move move) {
    ctx.pv_table[row][row] = move;
    int i = row + 1;
    while (i < MAX_PLY && ctx.pv_table[row + 1][i] != 0) {
        ctx.pv_table[row][i] = ctx.pv_table[row + 1][i];
        ++i;
    }
    if (i < MAX_PLY) ctx.pv_table[row][i] = 0;
}

inline bool qsearch_ordinary_gives_check(const Position& pos, Move move, Bitboard their_king_bb,
                                         const Bitboard cs[5], Bitboard blockers_for_their_king, int moved_piece) {
    const int from = move_from(move), to = move_to(move);
    if (moved_piece < 0) {
        moved_piece = pos.mailbox[from];
        if (moved_piece < 0) return false;
    }
    const Bitboard to_bb = sq_bb(to);
    const int base = moved_piece >= 6 ? moved_piece - 6 : moved_piece;
    if (base <= QUEEN && (cs[base] & to_bb)) return true;
    if ((blockers_for_their_king & sq_bb(from)) && !(LINE_BB[from][to] & their_king_bb)) return true;
    return false;
}

[[gnu::noinline]] bool is_qs_stalemate(const Position& pos, int side) {
    const int off = side == WHITE ? 0 : 6;
    if (pos.pieces[off + KNIGHT] | pos.pieces[off + BISHOP] |
        pos.pieces[off + ROOK] | pos.pieces[off + QUEEN])
        return false;
    const Bitboard all_occ = pos.occ[2];
    const Bitboard pawns = pos.pieces[off + PAWN];
    const Bitboard pushed = side == WHITE ? (pawns << 8) : (pawns >> 8);
    if (pushed & ~all_occ) return false;
    const Bitboard king_bb = pos.pieces[off + KING];
    if (!king_bb) return false;
    const int ksq = lsb(king_bb), opp = side ^ 1;
    const Bitboard occ_no_k = all_occ ^ king_bb;
    for (Bitboard targets = KING_ATTACKS[ksq] & ~all_occ; targets; targets &= targets - 1) {
        if (!is_square_attacked_occ(pos, lsb(targets), occ_no_k, opp)) return false;
    }
    return true;
}

[[gnu::noinline]] void compute_in_check_evasion_info(const Position& pos, int our_ksq, int opp,
                                   int& checker_cnt, Bitboard& evasion_targets) {
    const int o_off = opp == BLACK ? 6 : 0;
    const Bitboard all_occ = pos.occ[2];
    Bitboard checkers = (pos.pieces[o_off + PAWN] & PAWN_ATTACKS[opp][our_ksq]) |
                        (pos.pieces[o_off + KNIGHT] & KNIGHT_ATTACKS[our_ksq]) |
                        (pos.pieces[o_off + KING] & KING_ATTACKS[our_ksq]);
    const Bitboard diag = pos.pieces[o_off + BISHOP] | pos.pieces[o_off + QUEEN];
    if (diag & BISHOP_RAYS[our_ksq]) checkers |= bishop_attacks(our_ksq, all_occ) & diag;
    const Bitboard orth = pos.pieces[o_off + ROOK] | pos.pieces[o_off + QUEEN];
    if (orth & ROOK_RAYS[our_ksq]) checkers |= rook_attacks(our_ksq, all_occ) & orth;
    checker_cnt = popcount(checkers);
    evasion_targets = 0;
    if (checker_cnt == 1) evasion_targets = checkers | SQUARES_BETWEEN[our_ksq][lsb(checkers)];
}

inline void ensure_their_pin(const Position& pos, NodeState& ns) {
    if (!ns.their_pin_ready) {
        PROF_SCOPE(PROF_ENSURE_PIN_CHK);
        if (ns.side == WHITE) ns.pinned_b = pinned_pieces(pos, BLACK);
        else ns.pinned_w = pinned_pieces(pos, WHITE);
        ns.their_pin_ready = true;
    }
}

inline void ensure_their_check(const Position& pos, NodeState& ns) {
    if (!ns.their_check_ready) {
        PROF_SCOPE(PROF_ENSURE_PIN_CHK);
        const int opp = ns.side ^ 1;
        ns.their_king_bb = pos.pieces[ns.side == WHITE ? 11 : 5];
        ns.their_king_sq = ns.their_king_bb ? lsb(ns.their_king_bb) : 0;
        const Bitboard all_occ = pos.occ[2];
        ns.check_sq[PAWN] = PAWN_ATTACKS[ns.side][ns.their_king_sq];
        ns.check_sq[KNIGHT] = KNIGHT_ATTACKS[ns.their_king_sq];
        ns.check_sq[BISHOP] = bishop_attacks(ns.their_king_sq, all_occ);
        ns.check_sq[ROOK] = rook_attacks(ns.their_king_sq, all_occ);
        ns.check_sq[QUEEN] = ns.check_sq[BISHOP] | ns.check_sq[ROOK];
        Bitboard pinners_dummy = 0;
        ns.blockers_for_their_king = blockers_for_king(pos, opp, pinners_dummy);
        ns.their_check_ready = true;
    }
}

inline bool is_special_move_legal(const Position& pos, int from_sq, int to_sq, int flag,
                                  int our_ksq, Bitboard our_kbb, int opp) {
    const Bitboard all_occ = pos.occ[2];
    if (from_sq == our_ksq && flag != FLAG_CASTLING)
        return !is_square_attacked_occ(pos, to_sq, all_occ ^ our_kbb, opp);
    if (flag == FLAG_EN_PASSANT) {
        const int ep_cap_sq = (from_sq & 56) | (to_sq & 7);
        const Bitboard occ_ep = (all_occ ^ sq_bb(from_sq) ^ sq_bb(ep_cap_sq)) | sq_bb(to_sq);
        return !is_square_attacked_occ(pos, our_ksq, occ_ep, opp);
    }
    if (flag == FLAG_CASTLING)
        return !is_square_attacked_occ(pos, (from_sq + to_sq) >> 1, all_occ, opp) &&
               !is_square_attacked_occ(pos, to_sq, all_occ, opp);
    return true;
}

inline bool qs_see_ge_fast(const Position& pos, int from_sq, int to_sq, Move move, int32_t thr,
                           bool allow_fast, int att_type, int vic_type,
                           Bitboard& pinned_w, Bitboard& pinned_b, bool& pin_us_ready, bool& pin_them_ready) {
    if (allow_fast && to_sq >= 8 && to_sq < 56 && vic_type != -1 && att_type >= 0) {
        const int vic_rel = vic_type == -2 ? PAWN : (vic_type >= 6 ? vic_type - 6 : vic_type);
        const int att_rel = att_type >= 6 ? att_type - 6 : att_type;
        const int32_t v_see = gen::SEE_PIECE_VALUES[vic_rel];
        const int32_t a_see = gen::SEE_PIECE_VALUES[att_rel];
        if (v_see < thr) return false;
        if (v_see - a_see >= thr) return true;
    }
    if (!pin_us_ready) {
        if (pos.side == WHITE) pinned_w = pinned_pieces(pos, WHITE);
        else pinned_b = pinned_pieces(pos, BLACK);
        pin_us_ready = true;
    }
    if (!pin_them_ready) {
        if (pos.side == WHITE) pinned_b = pinned_pieces(pos, BLACK);
        else pinned_w = pinned_pieces(pos, WHITE);
        pin_them_ready = true;
    }
    return see_ge(pos, from_sq, to_sq, thr, pinned_w, pinned_b, att_type, vic_type, move_promo(move) + 1);
}

// Forward declarations
struct NodeResult {
    int32_t score;
    Move best_move;
    uint64_t nodes;
    uint64_t q_nodes;
    uint64_t tt_hits;
};

struct QsResult {
    int32_t score;
    uint64_t q_nodes;
};

struct TriedMoves {
    Move quiet_moves[64];
    Move cap_moves[64];
    int8_t quiet_pieces[64];
    int8_t cap_agg[64];
    int8_t cap_vic[64];
    int8_t cap_tosq[64];
};
static_assert(sizeof(TriedMoves) == 512, "TriedMoves must be 512 bytes");

template <bool SMP>
QsResult quiescence_search(Position& pos, int32_t alpha, int32_t beta, int ply,
                           SearchContext& ctx, int q_ply, bool is_pv, ExtMove* moves_row);

template <bool SMP>
NodeResult search_node(Position& pos, int depth, int32_t alpha, int32_t beta,
                       SearchContext& ctx, int ply, Move excluded_move, bool is_pv, bool cut_node,
                       ExtMove* moves_row);

inline EvalResult evaluate_for_search(const Position& pos, int ply, SearchContext& ctx,
                                      bool lazy = false, bool use_cache = true) {
    if (__builtin_expect(ctx.nnue_active(), 0)) {
        return evaluate_nnue(pos, ply, ctx.eval_ctx, *ctx.nnue_state);
    }
    return evaluate(pos, ctx.eval_ctx, lazy, use_cache);
}

template <bool SMP>
[[gnu::noinline]] QsResult qs_in_check(Position& pos, int32_t alpha, int32_t beta, int ply, SearchContext& ctx,
                     int q_ply, bool is_pv, uint64_t tt_key, uint8_t qs_tt_flag,
                     bool qs_tt_is_pv, Move qs_tt_best_move, ExtMove* moves_row) {
    uint64_t q_nodes = 1;
    if (q_ply >= gen::MAX_QUIESCENCE_DEPTH * 2)
        return {evaluate_for_search(pos, ply, ctx).score, q_nodes};
    ExtMove* moves = moves_row;
    const int move_count = generate_evasions(pos, moves);
    if (move_count == 0) return {-gen::MATE_SCORE + ply, q_nodes};
    const Move qs_tt_move = qs_tt_flag != TT_FLAG_NONE ? qs_tt_best_move : 0;
    if (move_count > 1)
        score_captures_with_tt_lazy<SMP>(pos, moves, move_count, qs_tt_move, ctx, ply);

    const int stm = pos.side, opp = stm ^ 1;
    const Bitboard our_kbb = pos.pieces[stm == WHITE ? 5 : 11];
    const int our_ksq = our_kbb ? lsb(our_kbb) : 0;
    Bitboard pinned_w = 0, pinned_b = 0;
    bool pin_us_ready = true, pin_them_ready = false;
    if (stm == WHITE) pinned_w = pinned_pieces(pos, WHITE);
    else pinned_b = pinned_pieces(pos, BLACK);
    Bitboard pinned_us = stm == WHITE ? pinned_w : pinned_b;
    int checker_cnt = 0;
    Bitboard evasion_targets = 0;
    compute_in_check_evasion_info(pos, our_ksq, opp, checker_cnt, evasion_targets);

    Move best_move = 0;
    int32_t best_eval = -32767;
    int legal_seen = 0;
    UndoEntry& u = ctx.undo_stack[ply];
    SearchStackEntry& ss = ctx.search_stack[ply];

    for (int i = 0; i < move_count; ++i) {
        if (i + 1 < move_count && moves[i].score < gen::SCORE_TT_MOVE) {
            int best_idx = i;
            int32_t best_sc = moves[i].score;
            for (int j = i + 1; j < move_count; ++j) {
                if (moves[j].score > best_sc) {
                    best_sc = moves[j].score;
                    best_idx = j;
                    if (best_sc >= gen::SCORE_TT_MOVE) break;
                }
            }
            if (best_idx != i) std::swap(moves[i], moves[best_idx]);
        }
        const Move move = moves[i].move;
        const int from_sq = move_from(move), to_sq = move_to(move), flag = move_flag(move);
        if (from_sq == our_ksq) {
            if (flag == FLAG_CASTLING || is_square_attacked_occ(pos, to_sq, pos.occ[2] ^ our_kbb, opp))
                continue;
        } else if (flag != FLAG_EN_PASSANT && checker_cnt > 0) {
            if (checker_cnt > 1 || !(evasion_targets & sq_bb(to_sq))) continue;
            if ((pinned_us & sq_bb(from_sq)) && !(LINE_BB[from_sq][to_sq] & our_kbb)) continue;
        } else {
            pos.make_move(move, u);
            const Bitboard ep_kbb = pos.pieces[(pos.side ^ 1) == WHITE ? 5 : 11];
            const bool illegal = is_square_attacked_occ(pos, ep_kbb ? lsb(ep_kbb) : 0, pos.occ[2], pos.side);
            pos.unmake_move(move, u);
            if (illegal) continue;
        }
        ++legal_seen;
        int att_type = -1;
        const bool is_promo = flag == FLAG_PROMOTION;
        const int vic_type = flag == FLAG_EN_PASSANT ? -2 : int(pos.mailbox[to_sq]);
        const bool is_cap = flag == FLAG_EN_PASSANT || vic_type != -1;
        if (!is_loss(best_eval)) {
            if (!is_cap && !is_promo) continue;
            if (gen::ENABLE_SEE_IN_QUIESCENCE && move != qs_tt_move) {
                att_type = pos.mailbox[from_sq];
                const bool ok = qs_see_ge_fast(pos, from_sq, to_sq, move, ctx.tune[TUNE_QS_SEE], !is_promo,
                                               att_type, vic_type, pinned_w, pinned_b, pin_us_ready, pin_them_ready);
                pinned_us = stm == WHITE ? pinned_w : pinned_b;
                if (!ok) continue;
            }
        }
        const MoveResult mr = pos.make_move(move, u);
        if (__builtin_expect(ctx.nnue_active(), 0))
            ctx.nnue_state->record_move_dirty(pos, move, mr, ply);
        ctx.tt->prefetch(get_tt_key(pos.key, pos.halfmove));
        ctx.eval_ctx.prefetch(pos.key, pos.pawn_key);
        const Move sv_m = ss.move;
        const int8_t sv_p = ss.piece;
        ss.move = move;
        ss.piece = int8_t(mr.moving_pt != -1 ? mr.moving_pt + (stm == BLACK ? 6 : 0) : -1);
        const QsResult child = quiescence_search<SMP>(pos, -beta, -alpha, ply + 1, ctx, q_ply + 1, is_pv, moves_row + move_count);
        ss.move = sv_m;
        ss.piece = sv_p;
        pos.unmake_move(move, u);
        q_nodes += child.q_nodes;
        if (stopped(ctx)) return {0, q_nodes};
        const int32_t sc = -child.score;
        if (sc > best_eval) {
            best_eval = sc;
            if (sc > alpha) {
                best_move = move;
                if (sc >= beta) break;
                alpha = sc;
            }
        }
    }
    if (legal_seen == 0) return {-gen::MATE_SCORE + ply, q_nodes};
    const int flag_out = best_eval >= beta ? TT_FLAG_BETA : TT_FLAG_ALPHA;
    ctx.tt->store<SMP>(tt_key, 0, score_to_tt(best_eval, ply), TT_EVAL_NONE, flag_out, best_move,
                          ctx.tt_generation, qs_tt_is_pv);
    return {best_eval, q_nodes};
}

template <bool SMP>
QsResult quiescence_search(Position& pos, int32_t alpha, int32_t beta, int ply,
                           SearchContext& ctx, int q_ply, bool is_pv, ExtMove* moves_row) {
    uint64_t q_nodes = 1;
    ++ctx.nodes_searched;
    check_stop<SMP>(ctx);
    if (stopped(ctx)) return {0, q_nodes};
    if (ply >= MAX_PLY) return {evaluate_for_search(pos, ply, ctx).score, q_nodes};

    SearchStackEntry& ss = ctx.search_stack[ply];
    ss.ply_hash = pos.key;
    ctx.ply_hashes[ply] = pos.key;
    const int hm = pos.halfmove;
    if (ply > 0 && hm >= 2 && fast_is_repetition(pos.key, hm, ply, ctx)) return {0, q_nodes};
    if (hm >= gen::FIFTY_MOVE_RULE_LIMIT || !has_sufficient_material(pos)) {
        if (!in_check(pos)) return {0, q_nodes};
    }
    if (ply > 0 && alpha < 0 && hm >= 3 && has_upcoming_repetition(pos, pos.key, hm, ply, ctx)) {
        alpha = 0;
        if (alpha >= beta) return {0, q_nodes};
    }

    const uint64_t tt_key = get_tt_key(pos.key, hm);
    uint8_t tt_flag = TT_FLAG_NONE;
    int32_t tt_depth = 0, tt_score_raw = 0;
    int16_t tt_se = TT_EVAL_NONE;
    bool tt_is_pv = false;
    Move tt_bm = 0;
    ctx.tt->probe<SMP>(tt_key, tt_flag, tt_depth, tt_score_raw, tt_se, tt_is_pv, tt_bm);
    (void)tt_depth;

    int32_t tt_score = 0;
    if (tt_flag != TT_FLAG_NONE) {
        tt_score = value_from_tt(tt_score_raw, ply, hm);
        if (!is_pv && (tt_flag == TT_FLAG_EXACT ||
                       (tt_flag == TT_FLAG_ALPHA && tt_score <= alpha) ||
                       (tt_flag == TT_FLAG_BETA && tt_score >= beta)))
            return {tt_score, q_nodes};
    }
    if (in_check(pos))
        return qs_in_check<SMP>(pos, alpha, beta, ply, ctx, q_ply, is_pv, tt_key, tt_flag, tt_is_pv, tt_bm, moves_row);
    if (q_ply >= gen::MAX_QUIESCENCE_DEPTH)
        return {evaluate_for_search(pos, ply, ctx).score, q_nodes};

    Bitboard pinned_w = 0, pinned_b = 0;
    bool pin_us_ready = false, pin_them_ready = false, chk_info_ready = false;
    Bitboard their_kbb = 0, cs[5] = {}, blk_their = 0;

    int32_t stand_pat = TT_EVAL_NONE;
    if (tt_flag != TT_FLAG_NONE && tt_se != TT_EVAL_NONE) {
        stand_pat = tt_se;
    } else {
        const EvalResult er = evaluate_for_search(pos, ply, ctx);
        stand_pat = er.score;
        if (er.pinned_w != gen::PINNED_UNCOMPUTED_SENTINEL) {
            pinned_w = er.pinned_w;
            pinned_b = er.pinned_b;
            pin_us_ready = pin_them_ready = true;
        }
    }

    const int32_t futility_base = stand_pat + ctx.tune[TUNE_DELTA_MARGIN];
    int32_t best_eval = stand_pat;
    if (tt_flag != TT_FLAG_NONE && !is_win(tt_score) && !is_loss(tt_score)) {
        if (tt_flag == TT_FLAG_EXACT ||
            (tt_flag == TT_FLAG_BETA && tt_score > best_eval) ||
            (tt_flag == TT_FLAG_ALPHA && tt_score < best_eval))
            best_eval = tt_score;
    }
    if (best_eval >= beta) {
        int32_t val = best_eval;
        if (std::abs(val) < gen::MATE_IN_MAX_PLY && std::abs(beta) < gen::MATE_IN_MAX_PLY) {
            static_assert(gen::QS_SMOOTH_DIV == 1024, "expected 1024");
            val = int32_t(trunc_div_pow2_const<10>(int64_t(gen::QS_STANDPAT_SMOOTH_A) * val +
                                                   int64_t(gen::QS_STANDPAT_SMOOTH_B) * beta));
        }
        if (tt_flag == TT_FLAG_NONE)
            ctx.tt->store<SMP>(tt_key, 0, score_to_tt(val, ply), int16_t(stand_pat), TT_FLAG_BETA, 0,
                                  ctx.tt_generation, tt_is_pv);
        return {val, q_nodes};
    }
    alpha = std::max(alpha, best_eval);

    ExtMove* moves = moves_row;
    const int move_count = generate_captures(pos, moves);
    const int stm = pos.side, opp = stm ^ 1;
    if (move_count == 0) {
        if (is_qs_stalemate(pos, stm)) best_eval = 0;
        ctx.tt->store<SMP>(tt_key, 0, score_to_tt(best_eval, ply), int16_t(stand_pat), TT_FLAG_ALPHA, 0,
                              ctx.tt_generation, tt_is_pv);
        return {best_eval, q_nodes};
    }
    const Move qs_tt_move = tt_flag != TT_FLAG_NONE ? tt_bm : 0;
    if (move_count > 1) score_qs_captures_only(pos, moves, move_count, qs_tt_move, ctx);

    const Bitboard our_kbb = pos.pieces[stm == WHITE ? 5 : 11];
    const int our_ksq = our_kbb ? lsb(our_kbb) : 0;
    const int prev_sq = (ply > 0 && ctx.search_stack[ply - 1].move != 0)
                            ? move_to(ctx.search_stack[ply - 1].move)
                            : -1;
    Move best_move = 0;
    int legal_seen = 0;
    UndoEntry& u = ctx.undo_stack[ply];

    for (int i = 0; i < move_count; ++i) {
        if (i + 1 < move_count && moves[i].score < gen::SCORE_TT_MOVE) {
            int best_idx = i;
            int32_t best_sc = moves[i].score;
            for (int j = i + 1; j < move_count; ++j) {
                if (moves[j].score > best_sc) {
                    best_sc = moves[j].score;
                    best_idx = j;
                    if (best_sc >= gen::SCORE_TT_MOVE) break;
                }
            }
            if (best_idx != i) std::swap(moves[i], moves[best_idx]);
        }
        const Move move = moves[i].move;
        const int from_sq = move_from(move), to_sq = move_to(move), flag = move_flag(move);
        if (from_sq != our_ksq && flag != FLAG_EN_PASSANT) {
            if (!pin_us_ready) {
                if (stm == WHITE) pinned_w = pinned_pieces(pos, WHITE);
                else pinned_b = pinned_pieces(pos, BLACK);
                pin_us_ready = true;
            }
            const Bitboard pinned_us = stm == WHITE ? pinned_w : pinned_b;
            if ((pinned_us & sq_bb(from_sq)) && !(LINE_BB[from_sq][to_sq] & our_kbb)) continue;
        } else if (from_sq == our_ksq) {
            if (is_square_attacked_occ(pos, to_sq, pos.occ[2] ^ our_kbb, opp)) continue;
        } else {
            const int ep_cap_sq = (from_sq & 56) | (to_sq & 7);
            const Bitboard occ_ep = (pos.occ[2] ^ sq_bb(from_sq) ^ sq_bb(ep_cap_sq)) | sq_bb(to_sq);
            if (is_square_attacked_occ(pos, our_ksq, occ_ep, opp)) continue;
        }
        ++legal_seen;
        int att_type = -1;
        const bool is_promo = flag == FLAG_PROMOTION;
        int vic_type;
        int32_t vic_val;
        bool is_cap;
        if (flag == FLAG_EN_PASSANT) {
            vic_type = -2;
            vic_val = gen::MG_MATERIAL_VALUES[PAWN];
            is_cap = true;
        } else {
            vic_type = pos.mailbox[to_sq];
            if (vic_type != -1) {
                vic_val = gen::MG_MATERIAL_VALUES[vic_type >= 6 ? vic_type - 6 : vic_type];
                is_cap = true;
            } else {
                vic_val = 0;
                is_cap = false;
            }
        }
        if (!is_loss(best_eval)) {
            bool need_delta = false;
            int32_t failsoft = -gen::INFINITY_SCORE;
            if (gen::ENABLE_DELTA_PRUNING && !is_loss(futility_base) && to_sq != prev_sq && !is_promo) {
                if (legal_seen > gen::QS_MOVE_COUNT_LIMIT) {
                    need_delta = true;
                } else {
                    const int32_t fv = futility_base + vic_val;
                    if (fv <= alpha) {
                        need_delta = true;
                        failsoft = fv;
                    } else {
                        const int32_t see_thr = alpha - futility_base;
                        if (see_thr > ctx.tune[TUNE_QS_SEE]) {
                            att_type = pos.mailbox[from_sq];
                            if (!qs_see_ge_fast(pos, from_sq, to_sq, move, see_thr, true, att_type, vic_type,
                                                pinned_w, pinned_b, pin_us_ready, pin_them_ready)) {
                                need_delta = true;
                                failsoft = std::min(alpha, futility_base);
                            }
                        }
                    }
                }
            }
            if (need_delta) {
                bool gives_check = false;
                if (flag == FLAG_EN_PASSANT || flag == FLAG_PROMOTION) {
                    pos.make_move(move, u);
                    const Bitboard tk = pos.pieces[pos.side == WHITE ? 5 : 11];
                    gives_check = is_square_attacked_occ(pos, tk ? lsb(tk) : 0, pos.occ[2], stm);
                    pos.unmake_move(move, u);
                } else {
                    if (!chk_info_ready) {
                        their_kbb = pos.pieces[stm == WHITE ? 11 : 5];
                        const int tk_sq = their_kbb ? lsb(their_kbb) : 0;
                        cs[PAWN] = PAWN_ATTACKS[stm][tk_sq];
                        cs[KNIGHT] = KNIGHT_ATTACKS[tk_sq];
                        cs[BISHOP] = bishop_attacks(tk_sq, pos.occ[2]);
                        cs[ROOK] = rook_attacks(tk_sq, pos.occ[2]);
                        cs[QUEEN] = cs[BISHOP] | cs[ROOK];
                        Bitboard dummy = 0;
                        blk_their = blockers_for_king(pos, opp, dummy);
                        chk_info_ready = true;
                    }
                    if (att_type < 0) att_type = pos.mailbox[from_sq];
                    gives_check = qsearch_ordinary_gives_check(pos, move, their_kbb, cs, blk_their, att_type);
                }
                if (!gives_check) {
                    if (failsoft > best_eval) best_eval = failsoft;
                    continue;
                }
            }
            if (!is_cap && !is_promo) continue;
            if (gen::ENABLE_SEE_IN_QUIESCENCE && move != qs_tt_move) {
                if (att_type < 0) att_type = pos.mailbox[from_sq];
                if (!qs_see_ge_fast(pos, from_sq, to_sq, move, ctx.tune[TUNE_QS_SEE], !is_promo, att_type, vic_type,
                                    pinned_w, pinned_b, pin_us_ready, pin_them_ready))
                    continue;
            }
        }
        const MoveResult mr = pos.make_move(move, u);
        if (__builtin_expect(ctx.nnue_active(), 0))
            ctx.nnue_state->record_move_dirty(pos, move, mr, ply);
        ctx.tt->prefetch(get_tt_key(pos.key, pos.halfmove));
        ctx.eval_ctx.prefetch(pos.key, pos.pawn_key);
        const Move sv_m = ss.move;
        const int8_t sv_p = ss.piece;
        ss.move = move;
        ss.piece = int8_t(mr.moving_pt != -1 ? mr.moving_pt + (stm == BLACK ? 6 : 0) : -1);
        const QsResult child = quiescence_search<SMP>(pos, -beta, -alpha, ply + 1, ctx, q_ply + 1, is_pv, moves_row + move_count);
        ss.move = sv_m;
        ss.piece = sv_p;
        pos.unmake_move(move, u);
        q_nodes += child.q_nodes;
        if (stopped(ctx)) return {0, q_nodes};
        const int32_t sc = -child.score;
        if (sc > best_eval) {
            best_eval = sc;
            if (sc > alpha) {
                best_move = move;
                if (sc >= beta) break;
                alpha = sc;
            }
        }
    }

    if (legal_seen == 0 && is_qs_stalemate(pos, pos.side)) best_eval = 0;
    if (best_eval > beta && std::abs(best_eval) < gen::MATE_IN_MAX_PLY && std::abs(beta) < gen::MATE_IN_MAX_PLY) {
        static_assert(gen::QS_SMOOTH_DIV == 1024, "expected 1024");
        best_eval = int32_t(trunc_div_pow2_const<10>(int64_t(gen::QS_FAILHIGH_SMOOTH_A) * best_eval +
                                                     int64_t(gen::QS_FAILHIGH_SMOOTH_B) * beta));
    }
    const int flag_out = best_eval >= beta ? TT_FLAG_BETA : TT_FLAG_ALPHA;
    ctx.tt->store<SMP>(tt_key, 0, score_to_tt(best_eval, ply), int16_t(stand_pat), flag_out, best_move,
                          ctx.tt_generation, tt_is_pv);
    return {best_eval, q_nodes};
}

template <bool SMP>
Move get_next_move(const Position& pos, SearchContext& ctx, NodeState& ns, int ply, ExtMove* moves_row) {
    SearchStackEntry& ss = ctx.search_stack[ply];
    ExtMove* moves = moves_row;

    while (ss.mp_stage < gen::STAGE_DONE) {
        if (ss.mp_stage == gen::STAGE_TT_MOVE) {
            Move mv = 0;
            if (ns.tt_move != 0 && ns.tt_move != ns.excluded_move && is_pseudo_legal(pos, ns.tt_move))
                mv = ns.tt_move;
            ss.mp_stage = gen::STAGE_GEN_CAPTURES;
            if (mv != 0) return mv;
        } else if (ss.mp_stage == gen::STAGE_GEN_CAPTURES) {
            if (ns.in_check) {
                PROF_SCOPE(PROF_GEN_EVASIONS);
                ss.mp_captures_end = generate_evasion_captures(pos, moves, ns.checker_cnt, ns.evasion_targets);
            } else {
                PROF_SCOPE(PROF_GEN_CAPS);
                ss.mp_captures_end = generate_captures(pos, moves);
            }
            if (ss.mp_captures_end == 0) {
                ss.mp_current_idx = 0;
                ss.mp_stage = gen::STAGE_GEN_QUIETS;
            } else {
                score_captures_lazy(pos, moves, 0, ss.mp_captures_end, ctx);
                if (ss.mp_captures_end >= 2) {
                    static_assert(gen::CAPTURE_ORDER_AGGRESSOR_MULT == 0 && gen::HISTORY_MAX_CAPTURE <= 1000000,
                                  "captures always exceed partial sort limit");
                    insertion_sort_moves(moves, 0, ss.mp_captures_end);
                }
                ss.mp_current_idx = 0;
                ss.mp_stage = gen::STAGE_GOOD_CAPTURES;
            }
        } else if (ss.mp_stage == gen::STAGE_GOOD_CAPTURES) {
            if (ss.mp_current_idx < ss.mp_captures_end) {
                const Move cand = moves[ss.mp_current_idx].move;
                const int32_t cand_sc = moves[ss.mp_current_idx].score;
                ++ss.mp_current_idx;
                if (cand == ns.tt_move || cand == ns.excluded_move) continue;
                const int c_from = move_from(cand), c_to = move_to(cand), sp = move_flag(cand);
                const int att_type = pos.mailbox[c_from];
                const int vic_type = sp == FLAG_EN_PASSANT ? -2 : int(pos.mailbox[c_to]);
                const int32_t see_thr = -(cand_sc / gen::CAPTURE_GOOD_SEE_DIV);
                bool is_good;
                if (see_thr <= 0 && sp != FLAG_PROMOTION && att_type != -1 && vic_type >= 0 &&
                    gen::SEE_PIECE_VALUES[vic_type >= 6 ? vic_type - 6 : vic_type] >=
                        gen::SEE_PIECE_VALUES[att_type >= 6 ? att_type - 6 : att_type]) {
                    is_good = true;
                } else {
                    ensure_their_pin(pos, ns);
                    is_good = see_ge(pos, c_from, c_to, see_thr, ns.pinned_w, ns.pinned_b,
                                     att_type, vic_type, move_promo(cand) + 1);
                }
                if (is_good) return cand;
                // Safe in-place: mp_bad_captures_count < mp_current_idx <= mp_captures_end.
                moves[ss.mp_bad_captures_count++].move = cand;
            } else {
                ss.mp_stage = gen::STAGE_GEN_QUIETS;
            }
        }
        if (ss.mp_stage == gen::STAGE_GEN_QUIETS) {
            const int c_end = ss.mp_captures_end;
            if (ns.in_check) {
                PROF_SCOPE(PROF_GEN_EVASIONS);
                ss.mp_quiets_end = generate_evasion_quiets(pos, moves, c_end, ns.checker_cnt, ns.evasion_targets);
            } else {
                PROF_SCOPE(PROF_GEN_QUIETS);
                ss.mp_quiets_end = generate_quiets(pos, moves, c_end);
            }
            const int q_cnt = ss.mp_quiets_end - c_end;
            if (q_cnt == 0) {
                ss.mp_current_idx = c_end;
                ss.mp_stage = gen::STAGE_BAD_CAPTURES;
            } else {
                ensure_their_pin(pos, ns);
                ensure_their_check(pos, ns);
                score_quiets<SMP>(pos, moves, c_end, ss.mp_quiets_end, ctx, ply,
                                  ns.killer_1, ns.killer_2, ns.counter_move, ns.pawn_key_idx,
                                  ns.pinned_w, ns.pinned_b,
                                  ns.check_sq[KNIGHT], ns.check_sq[BISHOP], ns.check_sq[ROOK],
                                  ns.check_sq[QUEEN], ns.check_sq[PAWN]);
                if (q_cnt >= 2)
                    partial_insertion_sort_moves(moves, c_end, ss.mp_quiets_end, gen::GOOD_QUIET_THRESHOLD);
                ss.mp_current_idx = c_end;
                ss.mp_stage = gen::STAGE_GOOD_QUIETS;
            }
        } else if (ss.mp_stage == gen::STAGE_GOOD_QUIETS) {
            if (ss.mp_current_idx < ss.mp_quiets_end && moves[ss.mp_current_idx].score >= gen::GOOD_QUIET_THRESHOLD) {
                const Move cand = moves[ss.mp_current_idx++].move;
                if (cand != ns.tt_move && cand != ns.excluded_move) return cand;
            } else {
                ss.mp_stage = gen::STAGE_BAD_CAPTURES;
            }
        } else if (ss.mp_stage == gen::STAGE_BAD_CAPTURES) {
            if (ss.mp_bad_captures_idx < ss.mp_bad_captures_count)
                return moves[ss.mp_bad_captures_idx++].move;
            ss.mp_stage = gen::STAGE_BAD_QUIETS;
        } else if (ss.mp_stage == gen::STAGE_BAD_QUIETS) {
            if (ss.mp_current_idx < ss.mp_quiets_end) {
                const Move cand = moves[ss.mp_current_idx++].move;
                if (cand != ns.tt_move && cand != ns.excluded_move) return cand;
            } else {
                ss.mp_stage = gen::STAGE_DONE;
            }
        }
    }
    return 0;
}

template <bool SMP>
[[gnu::noinline]] void update_tt_fail_high_history(const Position& pos, SearchContext& ctx, Move tt_move,
                                 int depth, int ply, uint64_t pawn_key_idx) {
    const int tt_from = move_from(tt_move), tt_to = move_to(tt_move), flag = move_flag(tt_move);
    const int us = pos.side;
    const Bitboard to_bb = sq_bb(tt_to);
    const bool tt_is_cap = (pos.occ[us ^ 1] & to_bb) || flag == FLAG_EN_PASSANT;
    if (!tt_is_cap && flag != FLAG_PROMOTION) {
        const int pc = pos.mailbox[tt_from];
        const int off = us == WHITE ? 0 : 6;
        if (pc >= off && pc < off + 6 && !(pos.occ[us] & to_bb)) {
            const int32_t bonus = std::min(ctx.tune[TUNE_HIST_BONUS_SCALE] * depth, ctx.tune[TUNE_HIST_BONUS_CAP]);
            update_quiet_stats_on_tt_hit<SMP>(ctx, tt_move, pc, tt_to, pawn_key_idx, bonus, ply);
        }
    }
    if (ply > 0) {
        const auto& prev = ctx.search_stack[ply - 1];
        if (prev.move != 0 && prev.piece != -1 && prev.move_count < gen::TT_CUT_PRIOR_QUIET_MAX_MC &&
            !prev.move_is_capture && move_flag(prev.move) != FLAG_PROMOTION)
            update_continuation_histories_all<SMP>(ctx, ply - 1, prev.move, prev.piece, -gen::TT_CUT_PRIOR_QUIET_MALUS);
    }
}

template <bool SMP>
[[gnu::noinline]] void update_post_search_heuristics(const Position& pos, SearchContext& ctx, const NodeState& ns, int ply, Move best_move,
                                   int final_flag, bool best_is_capture, int best_moved_piece,
                                   int best_victim_type, const TriedMoves& tried, int quiet_cnt, int cap_cnt,
                                   int legal_tried, int32_t max_eval,
                                   int32_t& raw_static_eval, bool& static_full) {
    PROF_SCOPE(PROF_UPDATE_HIST);
    int32_t static_score = ns.static_score;
    const int depth = ns.depth;
    const int32_t h_scale = ctx.tune[TUNE_HIST_BONUS_SCALE];
    const int32_t h_bcap = ctx.tune[TUNE_HIST_BONUS_CAP];

    if (final_flag != TT_FLAG_ALPHA && best_move != 0 && !ns.is_exclusion) {
        int32_t bonus = std::min(h_scale * depth, h_bcap);
        const int32_t malus = std::min(h_scale * depth, ctx.tune[TUNE_HIST_MALUS_CAP]);
        if (!ns.is_pv)
            bonus += int32_t(floor_div_const<gen::HISTORY_NODE_WIDTH_DIV>(int64_t(bonus) * (quiet_cnt + cap_cnt)));
        if (ply > 0) {
            const auto& p = ctx.search_stack[ply - 1];
            if (p.move != 0 && p.piece != -1 && !p.move_is_capture &&
                move_flag(p.move) != FLAG_PROMOTION && p.move_count == 1 + (p.tt_hit ? 1 : 0))
                update_continuation_histories_all<SMP>(ctx, ply - 1, p.move, p.piece, -malus);
        }
        if ((best_is_capture && best_moved_piece != -1 && best_victim_type != -1) || cap_cnt > 0) {
            if (best_is_capture && best_moved_piece != -1 && best_victim_type != -1) {
                const int vr = capture_victim_index(best_victim_type);
                int32_t& slot = ctx.capture_history[best_moved_piece][move_to(best_move)][vr];
                slot = apply_gravity_const<gen::HISTORY_MAX_CAPTURE>(slot, bonus);
            }
            if (cap_cnt > 0) {
                const int32_t cap_malus = int32_t(floor_div_const<gen::CAPTURE_MALUS_SCALE_DEN>(int64_t(malus) * gen::CAPTURE_MALUS_SCALE_NUM));
                for (int i = 0; i < cap_cnt; ++i) {
                    if (tried.cap_moves[i] != best_move) {
                        const int agg = tried.cap_agg[i];
                        const int to_sq = tried.cap_tosq[i];
                        const int vr = capture_victim_index(tried.cap_vic[i]);
                        int32_t& slot = ctx.capture_history[agg][to_sq][vr];
                        slot = apply_gravity_const<gen::HISTORY_MAX_CAPTURE>(slot, -cap_malus);
                    }
                }
            }
        }
        if (!best_is_capture && move_flag(best_move) != FLAG_PROMOTION && best_moved_piece != -1) {
            const int best_to = move_to(best_move), best_from = move_from(best_move);
            ctx.history_table[best_moved_piece][best_to] =
                apply_gravity_const<gen::HISTORY_MAX_MAIN>(ctx.history_table[best_moved_piece][best_to], bonus);
            ctx.butterfly_history[best_from][best_to] =
                apply_gravity_const<gen::HISTORY_MAX_BUTTERFLY>(ctx.butterfly_history[best_from][best_to], bonus);
            update_pawn_history<SMP>(ctx, ns.pawn_key_idx, best_moved_piece, best_to, bonus);
            update_continuation_histories_all<SMP>(ctx, ply, best_move, best_moved_piece, bonus);
            if (ply < gen::LOW_PLY_HISTORY_SIZE) update_low_ply_history(ctx, ply, best_move, bonus);
            if (ply > 0 && ctx.search_stack[ply - 1].move != 0 && ctx.search_stack[ply - 1].piece != -1)
                ctx.counter_moves[ctx.search_stack[ply - 1].piece][move_to(ctx.search_stack[ply - 1].move)] = best_move;
            if (quiet_cnt > 0) {
                int32_t actual_malus = int32_t(floor_div_const<gen::HISTORY_QUIET_MALUS_SCALE_DEN>(int64_t(malus) * ctx.tune[TUNE_HIST_MALUS_SCALE]));
                const int32_t decay = ctx.tune[TUNE_HIST_MALUS_DECAY];
                const bool in_lph = ply < gen::LOW_PLY_HISTORY_SIZE;
                for (int i = 0; i < quiet_cnt; ++i) {
                    const Move bm = tried.quiet_moves[i];
                    const int bagg = tried.quiet_pieces[i];
                    if (bm == best_move || bagg == -1) continue;
                    const int bf = move_from(bm), bt = move_to(bm);
                    ctx.history_table[bagg][bt] =
                        apply_gravity_const<gen::HISTORY_MAX_MAIN>(ctx.history_table[bagg][bt], -actual_malus);
                    ctx.butterfly_history[bf][bt] =
                        apply_gravity_const<gen::HISTORY_MAX_BUTTERFLY>(ctx.butterfly_history[bf][bt], -actual_malus);
                    update_pawn_history<SMP>(ctx, ns.pawn_key_idx, bagg, bt, -actual_malus);
                    update_continuation_histories_all<SMP>(ctx, ply, bm, bagg, -actual_malus);
                    if (in_lph) update_low_ply_history(ctx, ply, bm, -actual_malus);
                    actual_malus = int32_t(floor_div_const<gen::HISTORY_QUIET_MALUS_DECAY_DEN>(int64_t(actual_malus) * decay));
                }
            }
        }
    } else if (final_flag == TT_FLAG_ALPHA && !ns.is_exclusion && ply > 0 &&
               legal_tried > gen::FAIL_LOW_MIN_LEGAL_MOVES) {
        const auto& prev = ctx.search_stack[ply - 1];
        if (prev.move != 0 && prev.piece != -1) {
            const int prev_to = move_to(prev.move);
            if (!prev.move_is_capture && move_flag(prev.move) != FLAG_PROMOTION) {
                const int32_t sub_bonus = int32_t(floor_div_const<4>(std::min(h_scale * depth, h_bcap)));
                const int rel = prev.piece >= 6 ? prev.piece - 6 : prev.piece;
                if (rel != PAWN)
                    update_pawn_history<SMP>(ctx, pos.pawn_key & uint64_t(ACTIVE_PAWN_HISTORY_MASK),
                                             prev.piece, prev_to, sub_bonus);
                ctx.history_table[prev.piece][prev_to] =
                    apply_gravity_const<gen::HISTORY_MAX_MAIN>(ctx.history_table[prev.piece][prev_to], sub_bonus);
                ctx.butterfly_history[move_from(prev.move)][prev_to] =
                    apply_gravity_const<gen::HISTORY_MAX_BUTTERFLY>(ctx.butterfly_history[move_from(prev.move)][prev_to], sub_bonus);
                update_continuation_histories_all<SMP>(ctx, ply - 1, prev.move, prev.piece, sub_bonus);
            } else if (prev.move_is_capture && prev.captured_piece >= 0) {
                int32_t& slot = ctx.capture_history[prev.piece][prev_to][capture_victim_index(prev.captured_piece)];
                slot = apply_gravity_const<gen::HISTORY_MAX_CAPTURE>(slot, gen::PRIOR_CAPTURE_FAIL_LOW_BONUS);
            }
        }
    }

    if (!ns.is_exclusion && depth >= gen::CORRECTION_HISTORY_UPDATE_DEPTH && !ns.in_check &&
        std::abs(max_eval) < gen::MATE_IN_MAX_PLY && raw_static_eval != -gen::INFINITY_SCORE) {
        const bool has_bm = final_flag != TT_FLAG_ALPHA && best_move != 0;
        bool is_cap_or_promo = false;
        if (has_bm) {
            const int to_sq = move_to(best_move), mf = move_flag(best_move);
            is_cap_or_promo = (pos.occ[pos.side ^ 1] & sq_bb(to_sq)) || mf == FLAG_EN_PASSANT || mf == FLAG_PROMOTION;
        }
        if (!is_cap_or_promo && !static_full) {
            raw_static_eval = evaluate_for_search(pos, ply, ctx).score;
            static_score = apply_correction_history<SMP>(pos, ctx, raw_static_eval, ply);
            static_full = true;
        }
        if (!is_cap_or_promo && ((max_eval > static_score) == has_bm)) {
            const int32_t diff = max_eval - static_score;
            if (diff != 0) {
                const int64_t num_corr = int64_t(diff) * depth;
                int32_t bonus = int32_t(has_bm ? (num_corr / gen::CORRECTION_BONUS_HAS_MOVE_DIV)
                                               : (num_corr / gen::CORRECTION_BONUS_NO_MOVE_DIV));
                const int32_t cap = gen::CORRECTION_HISTORY_LIMIT / 4;
                bonus = std::min(std::max(bonus, -cap), cap);
                bonus = int32_t(trunc_div_pow2_const<10>(int64_t(bonus) * gen::CORRECTION_HISTORY_OUTER_SCALE));

                const uint64_t color_off = uint64_t(pos.side) << gen::CORRECTION_COLOR_SHIFT;
                const size_t idx_p = (pos.pawn_key & uint64_t(gen::CORRECTION_COLOR_MASK)) | color_off;
                hstore<SMP>(&ctx.pawn_corr[idx_p], int16_t(update_corr_entry(hload<SMP>(&ctx.pawn_corr[idx_p]), bonus)));
                const size_t idx_m = (pos.minor_key & uint64_t(gen::CORRECTION_COLOR_MASK)) | color_off;
                static_assert(gen::CORRECTION_MINOR_SCALE_DEN == 128, "expected 128");
                const int32_t b_m = int32_t(trunc_div_pow2_const<7>(int64_t(bonus) * gen::CORRECTION_MINOR_SCALE_NUM));
                hstore<SMP>(&ctx.minor_corr[idx_m], int16_t(update_corr_entry(hload<SMP>(&ctx.minor_corr[idx_m]), b_m)));

                static_assert(gen::CORRECTION_NP_SCALE_DEN == 128, "expected 128");
                const int32_t b_np = int32_t(trunc_div_pow2_const<7>(int64_t(bonus) * gen::CORRECTION_NP_SCALE_NUM));
                const size_t idx_np = pos.np_key[pos.side] & uint64_t(gen::CORRECTION_HISTORY_MASK);
                if (pos.side == WHITE) hstore<SMP>(&ctx.np_corr_w[idx_np], int16_t(update_corr_entry(hload<SMP>(&ctx.np_corr_w[idx_np]), b_np)));
                else hstore<SMP>(&ctx.np_corr_b[idx_np], int16_t(update_corr_entry(hload<SMP>(&ctx.np_corr_b[idx_np]), b_np)));

                if (ply > 0) {
                    const auto& s1 = ctx.search_stack[ply - 1];
                    if (s1.move != 0 && s1.piece != -1) {
                        const size_t p_prev = size_t((s1.piece << 6) | move_to(s1.move));
                        if (ply >= 2) {
                            const auto& s2 = ctx.search_stack[ply - 2];
                            if (s2.move != 0 && s2.piece != -1) {
                                static_assert(gen::CORRECTION_CONT_SCALE_DEN == 128, "expected 128");
                                const int32_t b2 = int32_t(trunc_div_pow2_const<7>(int64_t(bonus) * gen::CORRECTION_CONT_2PLY_NUM));
                                int16_t& slot = ctx.cont_corr[size_t((s2.piece << 6) | move_to(s2.move)) * 768ULL + p_prev];
                                slot = int16_t(update_corr_entry(slot, b2));
                            }
                        }
                        if (ply >= 4) {
                            const auto& s4 = ctx.search_stack[ply - 4];
                            if (s4.move != 0 && s4.piece != -1) {
                                const int32_t b4 = int32_t(trunc_div_pow2_const<7>(int64_t(bonus) * gen::CORRECTION_CONT_4PLY_NUM));
                                int16_t& slot = ctx.cont_corr[size_t((s4.piece << 6) | move_to(s4.move)) * 768ULL + p_prev];
                                slot = int16_t(update_corr_entry(slot, b4));
                            }
                        }
                    }
                }
            }
        }
    }
}

bool prune_shallow_capture(const Position& pos, SearchContext& ctx, const NodeState& ns, Move move,
                           int from_sq, int to_sq, int flag, int searched_legal) {
    const int cap_piece = pos.mailbox[from_sq];
    int cap_victim;
    if (flag == FLAG_EN_PASSANT) cap_victim = PAWN;
    else {
        const int v = pos.mailbox[to_sq];
        cap_victim = v >= 0 ? (v >= 6 ? v - 6 : v) : -1;
    }
    const int32_t cap_hist = (cap_piece >= 0 && cap_victim >= 0) ? ctx.capture_history[cap_piece][to_sq][cap_victim] : 0;
    if (gen::ENABLE_CAPTURE_FUTILITY && ns.tt_refined_eval != -gen::INFINITY_SCORE &&
        cap_piece >= 0 && cap_victim >= 0) {
        bool gives_check = flag == FLAG_CASTLING || flag == FLAG_EN_PASSANT || flag == FLAG_PROMOTION;
        if (!gives_check)
            gives_check = qsearch_ordinary_gives_check(pos, move, ns.their_king_bb, ns.check_sq,
                                                       ns.blockers_for_their_king, cap_piece);
        if (!gives_check) {
            const int32_t lmr_r = compute_lmr_reduction_1024(ns.depth, searched_legal + 1, ns.improving,
                                                             ctx.tune[TUNE_LMR_TABLE_SCALE], ctx.tune[TUNE_LMR_NOT_IMP]) +
                                  (ns.tt_pv ? ctx.tune[TUNE_STEP15_TTPV_RED] : 0);
            const int32_t cap_lmr_d = std::max(0, (ns.depth - 1) - int32_t(floor_div_const<1024>(lmr_r)));
            if (cap_lmr_d < gen::CAP_FP_MAX_LMR_DEPTH &&
                (ns.tt_refined_eval + gen::CAP_FP_BASE + gen::CAP_FP_LMR_MULT * cap_lmr_d +
                 gen::MG_MATERIAL_VALUES[cap_victim] +
                 int32_t(floor_div_const<gen::CAP_FP_CAPTHIST_DEN>(int64_t(cap_hist) * gen::CAP_FP_CAPTHIST_NUM))) <= ns.alpha)
                return true;
        }
    }
    if (!is_stalemate_last_piece_sac(ns.alpha, ns.side_non_pawn_count, cap_piece)) {
        const int32_t thr = ctx.tune[TUNE_SEE_CAP_MARGIN] * ns.depth -
                            ((gen::ENABLE_CAPTURE_FUTILITY && cap_piece >= 0 && cap_victim >= 0)
                                 ? int32_t(floor_div_const<gen::CAP_SEE_CAPTHIST_DEN>(int64_t(cap_hist) * ctx.tune[TUNE_CAP_SEE_HIST_NUM]))
                                 : 0);
        const int vic_see = flag == FLAG_EN_PASSANT ? -2 : cap_victim;
        return !see_ge(pos, from_sq, to_sq, thr, ns.pinned_w, ns.pinned_b, cap_piece, vic_see, move_promo(move) + 1);
    }
    return false;
}

template <bool SMP>
[[gnu::noinline]] bool prune_shallow_quiet_noncheck(const Position& pos, const SearchContext& ctx, const NodeState& ns, int ply,
                                  int from_sq, int to_sq, int flag, int see_piece, int quiet_cnt,
                                  bool& lmr_stat_valid_out, int32_t& lmr_stat_out) {
    // Caller search_node already enforces quiet_cnt < lmp_limit.
    const int depth = ns.depth;
    int32_t hist_val = 0, c1_raw = 0, c2_raw = 0;
    if (see_piece != -1) {
        hist_val = ctx.history_table[see_piece][to_sq];
        const int32_t ph_val = read_pawn_history<SMP>(ctx, ns.pawn_key_idx, see_piece, to_sq);
        if (ply > 0) {
            const auto& e = ctx.search_stack[ply - 1];
            if (e.move != 0 && e.piece != -1)
                c1_raw = hload<SMP>(&ctx.cont_hist[cont_idx(0, e.piece, move_to(e.move), see_piece, to_sq)]);
        }
        if (ply > 1) {
            const auto& e = ctx.search_stack[ply - 2];
            if (e.move != 0 && e.piece != -1)
                c2_raw = hload<SMP>(&ctx.cont_hist[cont_idx(1, e.piece, move_to(e.move), see_piece, to_sq)]);
        }
        if (gen::ENABLE_HISTORY_PRUNING) {
            if (gen::ENABLE_CONTINUATION_HISTORY_PRUNING &&
                (ph_val + c1_raw + c2_raw) < ctx.tune[TUNE_CONT_PRUNE_THR] * depth)
                return true;
            const int32_t c1_w = c1_raw * gen::HISTORY_WEIGHT_CONT_1;
            int32_t w_sum = (c1_w < gen::HISTORY_PRUNE_CONT1_FLOOR ? gen::HISTORY_PRUNE_CONT1_FLOOR : c1_w) +
                            c2_raw * gen::HISTORY_WEIGHT_CONT_2;
            static constexpr int SLOTS[3] = {2, 3, 4};
            static constexpr int BACKS[3] = {3, 4, 6};
            static constexpr int W[3] = {gen::HISTORY_WEIGHT_CONT_3, gen::HISTORY_WEIGHT_CONT_4, gen::HISTORY_WEIGHT_CONT_5};
            for (int k = 0; k < 3; ++k) {
                if (ply > BACKS[k] - 1) {
                    const auto& e = ctx.search_stack[ply - BACKS[k]];
                    if (e.move != 0 && e.piece != -1)
                        w_sum += int32_t(hload<SMP>(&ctx.cont_hist[cont_idx(SLOTS[k], e.piece, move_to(e.move), see_piece, to_sq)])) * W[k];
                }
            }
            const int32_t h_sc = hist_val * gen::HISTORY_WEIGHT_MAIN + ph_val * 2 +
                                 ctx.butterfly_history[from_sq][to_sq] + w_sum;
            if (h_sc < ctx.tune[TUNE_HIST_PRUNE_THR] * depth && hist_val < 0) return true;
        }
        lmr_stat_valid_out = true;
        lmr_stat_out = hist_val * 2 + c1_raw + c2_raw;
    }

    int32_t lmr_d = depth > 0 ? depth : 0;
    if (gen::ENABLE_HIST_LMR_DEPTH_PRUNING && depth >= 1 && see_piece >= 0) {
        const int mc = std::max(1, quiet_cnt);
        const int32_t r = compute_lmr_reduction_1024(depth, mc, ns.improving,
                                                     ctx.tune[TUNE_LMR_TABLE_SCALE], ctx.tune[TUNE_LMR_NOT_IMP]) +
                          ctx.tune[TUNE_LMR_BASE_OFFSET] +
                          (ns.tt_pv ? ctx.tune[TUNE_STEP15_TTPV_RED] : 0);
        const int64_t num = (int64_t(hist_val) * 2 + c1_raw + c2_raw) * ctx.tune[TUNE_LMR_HIST_SCALE];
        const int32_t r_dyn = r - fast_lmr_dyn_div(ctx, depth, num);
        lmr_d = (depth - 1) - trunc_div_pow2_i32(r_dyn, 10);
    }
    if (lmr_d < gen::FP_MAX_LMR_DEPTH && ns.tt_refined_eval != -gen::INFINITY_SCORE) {
        const int32_t margin = ctx.tune[TUNE_FP_BASE] + ctx.tune[TUNE_FP_MULT] * lmr_d +
                               (ns.dissonance > gen::FP_DISSONANCE_THRESHOLD ? int32_t(floor_div_const<2>(ns.dissonance)) : 0);
        if (ns.tt_refined_eval + margin < ns.alpha) return true;
    }
    const int32_t lmr_d_see = lmr_d > 0 ? lmr_d : 0;
    const int32_t thr = ctx.tune[TUNE_SEE_QUIET_MARGIN] * lmr_d_see * lmr_d_see;
    return flag != FLAG_CASTLING &&
           !see_ge(pos, from_sq, to_sq, thr, ns.pinned_w, ns.pinned_b, see_piece, -2, QUEEN);
}

template <bool SMP>
[[gnu::noinline]] int32_t compute_lmr_reduction(const Position& pos, const SearchContext& ctx, const NodeState& ns, int ply, Move move,
                              int lmr_flags, int moved_pt, int cap_raw, int search_depth,
                              int searched_legal, bool lmr_stat_valid, int32_t cached_lmr_stat,
                              bool known_no_check, bool& gives_check_out) {
    const bool is_quiet = (lmr_flags & 1) != 0;
    const bool is_cap = (lmr_flags & 2) != 0;
    const bool is_bad_cap = (lmr_flags & 4) != 0;
    const bool is_promo = (lmr_flags & 8) != 0;
    const bool is_pv = (lmr_flags & 16) != 0;
    const bool cut_node = (lmr_flags & 32) != 0;
    const bool improving = (lmr_flags & 64) != 0;
    const bool tt_pv = (lmr_flags & 128) != 0;
    const bool tt_hit = (lmr_flags & 256) != 0;
    const bool tt_cap = (lmr_flags & 512) != 0;
    const bool is_kc = (lmr_flags & 1024) != 0;

    const int from_sq = move_from(move), to_sq = move_to(move), flag = move_flag(move);
    const int depth = ns.depth;

    int32_t r = compute_lmr_reduction_1024(depth, searched_legal, improving,
                                           ctx.tune[TUNE_LMR_TABLE_SCALE], ctx.tune[TUNE_LMR_NOT_IMP]);
    if (tt_pv) {
        r += gen::LMR_TTPV_INCREASE - ctx.tune[TUNE_LMR_TTPV_DEC_BASE];
        if (is_pv) r -= ctx.tune[TUNE_LMR_TTPV_PV_BONUS];
        if (tt_hit) {
            const int32_t tt_sc = value_from_tt(ns.tt_score_raw, ply, ns.halfmove);
            if (tt_sc > ns.alpha) r -= gen::LMR_TT_SCORE_GT_ALPHA;
            if (ns.tt_depth >= depth) r -= gen::LMR_TT_DEPTH_GE + (cut_node ? gen::LMR_TT_DEPTH_GE_CUT : 0);
        }
    }
    r += ctx.tune[TUNE_LMR_BASE_OFFSET] - searched_legal * ctx.tune[TUNE_LMR_MC_FACTOR];
    r -= int32_t(floor_div_const<gen::LMR_CORRECTION_DIVISOR>(int64_t(std::abs(ns.static_score - ns.raw_static_eval)) * gen::CORRECTION_HISTORY_DIVISOR));
    if (cut_node) r += ctx.tune[TUNE_LMR_CUTNODE] + (ns.tt_move == 0 ? ctx.tune[TUNE_LMR_NO_TTMOVE] : 0);
    if (tt_cap) r += ctx.tune[TUNE_LMR_TTCAP];
    if (is_cap) r += is_bad_cap ? ctx.tune[TUNE_BAD_CAP_BONUS] : -ctx.tune[TUNE_GOOD_CAP_RELIEF];
    const int base_pt = moved_pt >= 0 ? (moved_pt >= 6 ? moved_pt - 6 : moved_pt) : -1;
    if (base_pt == PAWN) {
        const int to_rank = to_sq >> 3;
        if ((ns.side == WHITE && to_rank >= gen::LMR_ADVANCED_PAWN_WHITE_RANK) ||
            (ns.side == BLACK && to_rank <= gen::LMR_ADVANCED_PAWN_BLACK_RANK))
            r -= gen::LMR_ADVANCED_PAWN_RELIEF;
    }
    if (is_kc) r -= ctx.tune[TUNE_KILLER_RELIEF];
    const int32_t child_cc = ctx.search_stack[ply + 1].cutoff_cnt;
    if (child_cc > 1) {
        r += gen::LMR_CUTOFF_CNT_BASE + (child_cc > 2 ? gen::LMR_CUTOFF_CNT_EXTRA : 0);
        if (!is_pv && !cut_node) r += gen::LMR_ALLNODE_EXTRA;
    }

    int32_t lmr_stat;
    if (is_quiet) {
        lmr_stat = lmr_stat_valid ? cached_lmr_stat : get_lmr_stat_score<SMP>(ctx, ply, to_sq, moved_pt);
    } else {
        const int v_idx = cap_raw >= 0 ? (cap_raw >= 6 ? cap_raw - 6 : cap_raw) : 0;
        const int32_t cap_hist = cap_raw >= 0 ? ctx.capture_history[moved_pt][to_sq][v_idx] : 0;
        lmr_stat = int32_t(floor_div_const<gen::LMR_CAPTURE_VICTIM_DIV>(int64_t(gen::LMR_CAPTURE_VICTIM_SCALE) * gen::MG_MATERIAL_VALUES[v_idx])) +
                   cap_hist;
    }
    r -= fast_lmr_dyn_div(ctx, depth, int64_t(lmr_stat) * ctx.tune[TUNE_LMR_HIST_SCALE]);
    if (!is_pv && !cut_node)
        r += fast_allnode_div(depth, int64_t(r) * gen::LMR_ALLNODE_SCALE_NUM);

    const int32_t d = std::max(1, std::min(search_depth - trunc_div_pow2_i32(r, 10),
                                           search_depth + gen::LMR_D_MAX_EXTRA));
    const int32_t lmr = search_depth - d;
    bool gives_check = false;
    if (lmr > 0 && !known_no_check) {
        const Bitboard to_bb = sq_bb(to_sq), from_bb = sq_bb(from_sq);
        const Bitboard their_kbb = sq_bb(ns.their_king_sq);
        if (base_pt == PAWN) {
            if (is_promo) gives_check = move_promo(move) == PROMO_KNIGHT && (ns.check_sq[KNIGHT] & to_bb);
            else if (ns.check_sq[PAWN] & to_bb) gives_check = true;
        } else if (base_pt >= KNIGHT && base_pt <= QUEEN && (ns.check_sq[base_pt] & to_bb)) {
            gives_check = true;
        }
        if (!gives_check && (ns.blockers_for_their_king & from_bb) && !(LINE_BB[from_sq][to_sq] & their_kbb))
            gives_check = true;
        if (!gives_check && ((is_promo && move_promo(move) != PROMO_KNIGHT) || flag == FLAG_EN_PASSANT || flag == FLAG_CASTLING))
            gives_check = is_square_attacked_occ(pos, ns.their_king_sq, pos.occ[2], ns.side);
    }
    gives_check_out = gives_check;
    return lmr;
}

template <bool SMP>
[[gnu::noinline]] bool tt_deep_verify(Position& pos, SearchContext& ctx, Move tt_move, int ply, int32_t beta, bool tt_ge_beta) {
    if (!is_pseudo_legal(pos, tt_move)) return true;
    UndoEntry& u = ctx.undo_stack[ply];
    pos.make_move(tt_move, u);
    const Bitboard kbb = pos.pieces[(pos.side ^ 1) == WHITE ? 5 : 11];
    bool run_cutoff = true;
    if (!is_square_attacked_occ(pos, kbb ? lsb(kbb) : 0, pos.occ[2], pos.side)) {
        uint8_t cf = TT_FLAG_NONE;
        int32_t cd = 0, craw = 0;
        int16_t cse = TT_EVAL_NONE;
        bool cpv = false;
        Move cbm = 0;
        const int chmc = pos.halfmove;
        ctx.tt->probe<SMP>(get_tt_key(pos.key, chmc), cf, cd, craw, cse, cpv, cbm);
        pos.unmake_move(tt_move, u);
        if (cf != TT_FLAG_NONE && tt_ge_beta != (-value_from_tt(craw, ply + 1, chmc) >= beta))
            run_cutoff = false;
    } else {
        pos.unmake_move(tt_move, u);
    }
    return run_cutoff;
}

template <bool SMP>
[[gnu::noinline]] bool try_nmp(Position& pos, SearchContext& ctx, int depth, int32_t beta, int ply,
             int32_t static_score, bool cut_node, ExtMove* moves_row, int32_t& val_out,
             uint64_t& add_n, uint64_t& add_qn, uint64_t& add_th) {
    SearchStackEntry& ss = ctx.search_stack[ply];
    UndoEntry& u = ctx.undo_stack[ply];
    ss.move = 0;
    ss.piece = -1;
    ss.captured_piece = -1;
    pos.make_null(u);
    if (__builtin_expect(ctx.nnue_active(), 0))
        ctx.nnue_state->record_null_dirty(ply);
    ctx.tt->prefetch(get_tt_key(pos.key, pos.halfmove));
    const int nmp_r = ctx.tune[TUNE_NMP_R_BASE] +
                      depth / ctx.tune[TUNE_NMP_R_DIV] +
                      std::min(gen::NMP_EVAL_MARGIN_MAX,
                               std::max(0, (static_score - beta) / ctx.tune[TUNE_NMP_EVAL_DIV]));
    ctx.search_stack[ply + 1].reduction = 0;
    const NodeResult r_nm = search_node<SMP>(pos, std::max(0, depth - nmp_r), -beta, -beta + 1,
                                                ctx, ply + 1, 0, false, !cut_node, moves_row);
    int32_t null_sc = -r_nm.score;
    add_n = r_nm.nodes;
    add_qn = r_nm.q_nodes;
    add_th = r_nm.tt_hits;
    pos.unmake_null(u);
    if (stopped(ctx)) {
        val_out = 0;
        return true;
    }
    if (null_sc >= beta && !is_win(null_sc)) {
        if (ctx.nmp_min_ply == 0 && depth >= ctx.tune[TUNE_NMP_VERIFY_DEPTH]) {
            const SearchStackEntry sv0 = ctx.search_stack[ply];
            const int32_t sv_cc1 = ply + 1 < MAX_PLY ? ctx.search_stack[ply + 1].cutoff_cnt : 0;
            const int32_t sv_cc2 = ply + 2 < MAX_PLY ? ctx.search_stack[ply + 2].cutoff_cnt : 0;
            ctx.nmp_min_ply = std::max(1, ply + (3 * std::max(1, depth - nmp_r)) / 4);
            ctx.search_stack[ply].reduction = 0;
            const NodeResult rv = search_node<SMP>(pos, std::max(1, depth - nmp_r), beta - 1, beta,
                                                      ctx, ply, 0, false, false, moves_row);
            ctx.nmp_min_ply = 0;
            ctx.search_stack[ply].reduction = sv0.reduction;
            ctx.search_stack[ply].cutoff_cnt = sv0.cutoff_cnt;
            ctx.search_stack[ply].static_eval = sv0.static_eval;
            ctx.search_stack[ply].tt_hit = sv0.tt_hit;
            ctx.search_stack[ply].tt_pv = sv0.tt_pv;
            if (ply + 1 < MAX_PLY) ctx.search_stack[ply + 1].cutoff_cnt = sv_cc1;
            if (ply + 2 < MAX_PLY) ctx.search_stack[ply + 2].cutoff_cnt = sv_cc2;
            ctx.pv_table[ply][ply] = 0;
            add_n += rv.nodes;
            add_qn += rv.q_nodes;
            add_th += rv.tt_hits;
            if (stopped(ctx)) {
                val_out = 0;
                return true;
            }
            if (rv.score < beta) null_sc = rv.score;
        }
        if (null_sc >= beta) {
            ctx.pv_table[ply][ply] = 0;
            val_out = null_sc;
            return true;
        }
    }
    return false;
}

[[gnu::noinline]] int probcut_prepare_captures(const Position& pos, SearchContext& ctx, Move excluded_move,
                             int32_t probcut_beta, int32_t static_score,
                             Bitboard& cached_pw, Bitboard& cached_pb, ExtMove* moves_row) {
    const int32_t see_thr = static_score != -gen::INFINITY_SCORE ? (probcut_beta - static_score) : 0;
    const int stm = pos.side, opp = stm ^ 1;
    const int o_off = stm == WHITE ? 6 : 0;
    const int own_off = 6 - o_off;
    const int32_t pawn_see = gen::SEE_PIECE_VALUES[PAWN];
    Bitboard valid_targets = 0;
    if (see_thr <= pawn_see) {
        valid_targets = pos.occ[opp];
    } else {
        if (see_thr <= gen::SEE_PIECE_VALUES[KNIGHT]) valid_targets |= pos.pieces[o_off + KNIGHT];
        if (see_thr <= gen::SEE_PIECE_VALUES[BISHOP]) valid_targets |= pos.pieces[o_off + BISHOP];
        if (see_thr <= gen::SEE_PIECE_VALUES[ROOK]) valid_targets |= pos.pieces[o_off + ROOK];
        if (see_thr <= gen::SEE_PIECE_VALUES[QUEEN]) valid_targets |= pos.pieces[o_off + QUEEN];
    }
    const Bitboard promo_pawns = pos.pieces[own_off + PAWN] & (stm == WHITE ? RANK_7 : RANK_2);
    const int32_t max_promo_see = gen::SEE_PIECE_VALUES[QUEEN] + gen::SEE_PIECE_VALUES[QUEEN] - pawn_see;
    if (!valid_targets && (!promo_pawns || see_thr > max_promo_see)) return 0;

    ExtMove* moves = moves_row;
    const int cnt = generate_captures(pos, moves);
    if (cnt <= 0) return 0;

    bool any_possible = false;
    for (int i = 0; i < cnt; ++i) {
        const Move m = moves[i].move;
        if (m == excluded_move) continue;
        const int mf = move_flag(m);
        if (mf == FLAG_NORMAL) {
            if (!(valid_targets & sq_bb(move_to(m)))) continue;
        } else if (mf == FLAG_EN_PASSANT) {
            if (see_thr > pawn_see) continue;
        } else if (see_thr > max_promo_see) {
            continue;
        }
        any_possible = true;
        break;
    }
    if (!any_possible) return 0;

    if (cached_pw == gen::PINNED_UNCOMPUTED_SENTINEL) {
        cached_pw = pinned_pieces(pos, WHITE);
        cached_pb = pinned_pieces(pos, BLACK);
    }
    if (cnt == 1) {
        const Move m = moves[0].move;
        return see_ge(pos, move_from(m), move_to(m), see_thr, cached_pw, cached_pb, -1, -1, move_promo(m) + 1) ? 1 : 0;
    }
    score_captures_lazy(pos, moves, 0, cnt, ctx);
    int out_idx = 0;
    for (int i = 0; i < cnt; ++i) {
        int best_idx = i;
        for (int j = i + 1; j < cnt; ++j)
            if (moves[j].score > moves[best_idx].score) best_idx = j;
        std::swap(moves[i], moves[best_idx]);
        const Move m = moves[i].move;
        if (m == excluded_move) continue;
        const int mf = move_flag(m);
        if (mf == FLAG_NORMAL) {
            if (!(valid_targets & sq_bb(move_to(m)))) continue;
        } else if (mf == FLAG_EN_PASSANT) {
            if (see_thr > pawn_see) continue;
        } else if (see_thr > max_promo_see) {
            continue;
        }
        if (see_ge(pos, move_from(m), move_to(m), see_thr, cached_pw, cached_pb, -1, -1, move_promo(m) + 1))
            moves[out_idx++].move = m;
    }
    return out_idx;
}

template <bool SMP>
[[gnu::noinline]] bool try_probcut(Position& pos, SearchContext& ctx, int depth, int32_t beta, int ply,
                 Move excluded_move, int probcut_r, int32_t probcut_beta, int32_t static_score,
                 bool cut_node, bool tt_pv, uint64_t tt_key,
                 Bitboard& cached_pw, Bitboard& cached_pb, ExtMove* moves_row,
                 int32_t& val_out, Move& mv_out, uint64_t& add_n, uint64_t& add_qn, uint64_t& add_th) {
    const int pc_cnt = probcut_prepare_captures(pos, ctx, excluded_move, probcut_beta,
                                                static_score, cached_pw, cached_pb, moves_row);
    ExtMove* pc_moves = moves_row;
    ExtMove* child_moves = moves_row + pc_cnt;
    UndoEntry& u = ctx.undo_stack[ply];
    SearchStackEntry& ss = ctx.search_stack[ply];
    for (int i = 0; i < pc_cnt; ++i) {
        const Move pc_m = pc_moves[i].move;
        const int orig_side = pos.side;
        const MoveResult mr = pos.make_move(pc_m, u);
        const Bitboard kbb = pos.pieces[(pos.side ^ 1) == WHITE ? 5 : 11];
        int32_t pc_sc = -gen::INFINITY_SCORE;
        bool ran_search = false;
        if (!is_square_attacked_occ(pos, kbb ? lsb(kbb) : 0, pos.occ[2], pos.side)) {
            if (__builtin_expect(ctx.nnue_active(), 0))
                ctx.nnue_state->record_move_dirty(pos, pc_m, mr, ply);
            const QsResult qr = quiescence_search<SMP>(pos, -probcut_beta, -probcut_beta + 1, ply + 1, ctx, 0, false, child_moves);
            add_qn += qr.q_nodes;
            if (!stopped(ctx) && (-qr.score) >= probcut_beta) {
                const Move sv_m = ss.move;
                const int8_t sv_p = ss.piece;
                ss.move = pc_m;
                ss.piece = int8_t(mr.moving_pt != -1 ? mr.moving_pt + (orig_side == BLACK ? 6 : 0) : -1);
                ctx.search_stack[ply + 1].reduction = 0;
                const NodeResult nr = search_node<SMP>(pos, depth - probcut_r, -probcut_beta, -probcut_beta + 1,
                                                          ctx, ply + 1, 0, false, !cut_node, child_moves);
                ss.move = sv_m;
                ss.piece = sv_p;
                pc_sc = -nr.score;
                ran_search = true;
                add_n += nr.nodes;
                add_qn += nr.q_nodes;
                add_th += nr.tt_hits;
            }
        }
        pos.unmake_move(pc_m, u);
        if (stopped(ctx)) {
            val_out = 0;
            mv_out = 0;
            return true;
        }
        if (ran_search && pc_sc >= probcut_beta) {
            int32_t ret = pc_sc - (probcut_beta - beta);
            if (is_win(ret) || is_decisive(ret)) ret = beta;
            ctx.tt->store<SMP>(tt_key, std::max(1, depth - probcut_r + 1), score_to_tt(ret, ply),
                                  TT_EVAL_NONE, TT_FLAG_BETA, pc_m, ctx.tt_generation, tt_pv);
            val_out = ret;
            mv_out = pc_m;
            return true;
        }
    }
    return false;
}

template <bool SMP>
[[gnu::noinline]] bool try_singular_ext(Position& pos, SearchContext& ctx, int depth, int32_t beta, int ply,
                      Move tt_move, int32_t se_tt_score, bool is_pv, bool tt_pv, bool cut_node,
                      ExtMove* moves_row, int32_t& val_out, int& ext_out,
                      uint64_t& add_n, uint64_t& add_qn, uint64_t& add_th) {
    const int32_t margin_num = ctx.tune[TUNE_SINGULAR_MARGIN_BASE] +
                               ((tt_pv && !is_pv) ? ctx.tune[TUNE_SINGULAR_TTPV_BONUS] : 0);
    const int32_t ex_beta = se_tt_score - int32_t(floor_div_const<gen::SINGULAR_MARGIN_DIV>(int64_t(margin_num) * depth));

    const SearchStackEntry sv_ss = ctx.search_stack[ply];
    const int32_t sv_cc1 = ply + 1 < MAX_PLY ? ctx.search_stack[ply + 1].cutoff_cnt : 0;
    const int32_t sv_cc2 = ply + 2 < MAX_PLY ? ctx.search_stack[ply + 2].cutoff_cnt : 0;
    ctx.search_stack[ply].reduction = 0;

    const NodeResult ex = search_node<SMP>(pos, (depth - 1) / 2, ex_beta - 1, ex_beta,
                                              ctx, ply, tt_move, false, cut_node, moves_row);
    ctx.search_stack[ply].mp_stage = sv_ss.mp_stage;
    ctx.search_stack[ply].mp_current_idx = sv_ss.mp_current_idx;
    ctx.search_stack[ply].mp_captures_end = sv_ss.mp_captures_end;
    ctx.search_stack[ply].mp_quiets_end = sv_ss.mp_quiets_end;
    ctx.search_stack[ply].mp_bad_captures_count = sv_ss.mp_bad_captures_count;
    ctx.search_stack[ply].mp_bad_captures_idx = sv_ss.mp_bad_captures_idx;
    ctx.search_stack[ply].static_eval = sv_ss.static_eval;
    ctx.search_stack[ply].tt_hit = sv_ss.tt_hit;
    ctx.search_stack[ply].tt_pv = sv_ss.tt_pv;
    ctx.search_stack[ply].reduction = sv_ss.reduction;
    ctx.search_stack[ply].cutoff_cnt = sv_ss.cutoff_cnt;
    if (ply + 1 < MAX_PLY) ctx.search_stack[ply + 1].cutoff_cnt = sv_cc1;
    if (ply + 2 < MAX_PLY) ctx.search_stack[ply + 2].cutoff_cnt = sv_cc2;
    ctx.pv_table[ply][ply] = 0;

    add_n += ex.nodes;
    add_qn += ex.q_nodes;
    add_th += ex.tt_hits;
    if (stopped(ctx)) {
        val_out = 0;
        ext_out = 0;
        return true;
    }
    if (ex.score >= beta && !is_win(ex.score) && !is_decisive(ex.score)) {
        val_out = ex.score;
        ext_out = 0;
        return true;
    }
    ext_out = 0;
    if (ex.score < ex_beta) {
        ext_out = (!is_pv && depth >= gen::SINGULAR_DOUBLE_EXT_MIN_DEPTH &&
                   ex.score < ex_beta - gen::SINGULAR_DOUBLE_EXT_MULTIPLIER * depth)
                      ? 2
                      : 1;
    } else if (!is_pv && (se_tt_score >= beta || cut_node || se_tt_score <= ex.score)) {
        ext_out = -1;
    }
    return false;
}

template <bool SMP>
inline NodeResult call_child_or_qs(Position& pos, int child_depth, int32_t a, int32_t b,
                                   SearchContext& ctx, int child_ply, bool is_pv, bool cut_node,
                                   ExtMove* child_moves) {
    if (child_depth <= 0) {
        if (child_ply < MAX_PLY) ctx.pv_table[child_ply][child_ply] = 0;
        const QsResult qr = quiescence_search<SMP>(pos, a, b, child_ply, ctx, 0, is_pv, child_moves);
        return {qr.score, 0, 0, qr.q_nodes, 0};
    }
    return search_node<SMP>(pos, child_depth, a, b, ctx, child_ply, 0, is_pv, cut_node, child_moves);
}

template <bool SMP>
NodeResult search_node(Position& pos, int depth, int32_t alpha, int32_t beta,
                       SearchContext& ctx, int ply, Move excluded_move, bool is_pv, bool cut_node,
                       ExtMove* moves_row) {
    if (depth <= 0 && ply > 0) {
        if (ply < MAX_PLY) ctx.pv_table[ply][ply] = 0;
        const QsResult qr = quiescence_search<SMP>(pos, alpha, beta, ply, ctx, 0, is_pv, moves_row);
        return {qr.score, 0, 0, qr.q_nodes, 0};
    }

    uint64_t nodes_searched = 1, q_nodes = 0, tt_hits = 0;
    ++ctx.nodes_searched;
    const bool is_exclusion = excluded_move != 0;
    if (ply >= MAX_PLY - 1) return {evaluate_for_search(pos, ply, ctx).score, 0, nodes_searched, 0, 0};
    if (ply == 0) {
        ctx.search_stack[0].cutoff_cnt = 0;
        ctx.search_stack[1].cutoff_cnt = 0;
    }
    if (ply + 2 < MAX_PLY) ctx.search_stack[ply + 2].cutoff_cnt = 0;
    if (ply == 0 && stopped(ctx)) return {0, 0, nodes_searched, 0, 0};
    check_stop<SMP>(ctx);
    if (stopped(ctx)) return {0, 0, nodes_searched, 0, 0};

    ctx.pv_table[ply][ply] = 0;
    if (gen::ENABLE_MATE_DISTANCE_PRUNING && ply > 0) {
        alpha = std::max(alpha, -gen::MATE_SCORE + ply);
        beta = std::min(beta, gen::MATE_SCORE - ply - 1);
        if (alpha >= beta) return {alpha, 0, nodes_searched, 0, 0};
    }

    SearchStackEntry& ss = ctx.search_stack[ply];
    const uint64_t zobrist_key = pos.key;
    const int hm = pos.halfmove;
    ss.ply_hash = zobrist_key;
    ctx.ply_hashes[ply] = zobrist_key;
    if (ply > 0) {
        if (hm >= 2 && fast_is_repetition(zobrist_key, hm, ply, ctx)) return {0, 0, nodes_searched, 0, 0};
        if (hm >= gen::FIFTY_MOVE_RULE_LIMIT || !has_sufficient_material(pos)) {
            if (!in_check(pos)) return {0, 0, nodes_searched, 0, 0};
        }
        if (!is_exclusion && alpha < 0 && hm >= 3 && has_upcoming_repetition(pos, zobrist_key, hm, ply, ctx)) {
            alpha = 0;
            if (alpha >= beta) return {0, 0, nodes_searched, 0, 0};
        }
    }

    const int32_t original_alpha = alpha;
    const uint64_t pawn_key_idx = pos.pawn_key & uint64_t(ACTIVE_PAWN_HISTORY_MASK);
    const uint64_t tt_key = get_tt_key(zobrist_key, hm);
    uint8_t tt_flag = TT_FLAG_NONE;
    int32_t tt_depth = 0, tt_score_raw = 0;
    int16_t tt_se_raw = TT_EVAL_NONE;
    bool tt_is_pv = false;
    Move tt_move_raw = 0;
    const bool tt_hit = ctx.tt->probe<SMP>(tt_key, tt_flag, tt_depth, tt_score_raw, tt_se_raw, tt_is_pv, tt_move_raw);
    tt_score_raw = std::min(std::max(tt_score_raw, -gen::MATE_SCORE), gen::MATE_SCORE);
    tt_is_pv = tt_hit ? tt_is_pv : false;
    Move tt_move = tt_hit ? tt_move_raw : 0;
    const bool is_root_partial = (ply == 0 && ctx.root_excluded_count > 0);
    if (__builtin_expect(is_root_partial, 0) && tt_move != 0 && ctx.is_root_excluded(tt_move))
        tt_move = 0;
    if (ply == 0 && tt_move == 0 && ctx.last_iteration_pv_len > 0) {
        const Move lipv0 = ctx.last_iteration_pv[0];
        if (!is_root_partial || !ctx.is_root_excluded(lipv0))
            tt_move = lipv0;
    }
    ss.tt_hit = tt_hit;
    bool tt_pv = is_exclusion ? ss.tt_pv : (is_pv || (tt_hit && tt_is_pv));
    ss.tt_pv = tt_pv;
    const bool tt_capture = tt_hit && tt_move != 0 &&
                            ((pos.occ[pos.side ^ 1] & sq_bb(move_to(tt_move))) ||
                             move_flag(tt_move) == FLAG_EN_PASSANT);

    if (tt_hit && ply > 0 && !is_pv && !is_exclusion && hm < gen::TT_CUTOFF_HALFMOVE_MAX) {
        const int32_t tt_sc = value_from_tt(tt_score_raw, ply, hm);
        if (tt_depth >= depth + (tt_sc <= beta ? 0 : 1)) {
            const bool tt_ge_beta = tt_sc >= beta;
            if (cut_node == tt_ge_beta || depth > gen::TT_CONSISTENCY_MIN_DEPTH) {
                if (tt_flag == TT_FLAG_EXACT ||
                    (tt_flag == TT_FLAG_ALPHA && tt_sc <= alpha) ||
                    (tt_flag == TT_FLAG_BETA && tt_sc >= beta)) {
                    bool run_cut = true;
                    if (depth >= gen::TT_DEEP_VERIFY_DEPTH && tt_move != 0 && std::abs(tt_sc) < gen::MATE_IN_MAX_PLY)
                        run_cut = tt_deep_verify<SMP>(pos, ctx, tt_move, ply, beta, tt_ge_beta);
                    if (run_cut) {
                        ++tt_hits;
                        if (tt_flag == TT_FLAG_BETA && tt_sc >= beta && tt_move != 0)
                            update_tt_fail_high_history<SMP>(pos, ctx, tt_move, depth, ply, pawn_key_idx);
                        return {tt_sc, tt_move, nodes_searched, q_nodes, tt_hits};
                    }
                }
            }
            if (depth > gen::TT_PENALIZE_MIN_DEPTH &&
                tt_flag == (tt_sc >= beta ? TT_FLAG_ALPHA : TT_FLAG_BETA))
                ctx.tt->penalize<SMP>(tt_key, 1);
        }
    }

    bool is_in_check = false;
    {
        PROF_SCOPE(PROF_IN_CHECK);
        is_in_check = in_check(pos);
    }
    int32_t static_score = -gen::INFINITY_SCORE, tt_refined = -gen::INFINITY_SCORE, raw_static = -gen::INFINITY_SCORE;
    bool improving = false, static_full = false;
    Bitboard cached_pw = gen::PINNED_UNCOMPUTED_SENTINEL, cached_pb = gen::PINNED_UNCOMPUTED_SENTINEL;
    if (!is_in_check) {
        if (tt_hit && tt_se_raw != TT_EVAL_NONE) {
            raw_static = tt_se_raw;
            static_full = true;
        } else {
            const EvalResult er = evaluate_for_search(pos, ply, ctx);
            raw_static = er.score;
            cached_pw = er.pinned_w;
            cached_pb = er.pinned_b;
            static_full = true;
        }
        static_score = tt_refined = apply_correction_history<SMP>(pos, ctx, raw_static, ply);
        if (tt_hit && !is_exclusion) {
            const int32_t tt_adj = value_from_tt(tt_score_raw, ply, hm);
            if (tt_depth >= std::max(1, depth - 2) && std::abs(tt_adj) < gen::MATE_IN_MAX_PLY) {
                if ((tt_flag == TT_FLAG_BETA && tt_adj > tt_refined) ||
                    (tt_flag == TT_FLAG_ALPHA && tt_adj < tt_refined) ||
                    (tt_flag == TT_FLAG_EXACT && tt_depth >= depth))
                    tt_refined = tt_adj;
            }
        }
        ss.static_eval = static_score;
        if (ply >= 2) {
            int32_t ref_eval = ctx.search_stack[ply - 2].static_eval;
            if (ref_eval == -gen::INFINITY_SCORE && ply >= 4) ref_eval = ctx.search_stack[ply - 4].static_eval;
            if (ref_eval != -gen::INFINITY_SCORE && static_score > ref_eval) improving = true;
        }
    } else {
        ss.static_eval = -gen::INFINITY_SCORE;
    }

    if (!is_in_check && ply > 0) {
        const int32_t parent_eval = ctx.search_stack[ply - 1].static_eval;
        if (static_score != -gen::INFINITY_SCORE && parent_eval != -gen::INFINITY_SCORE) {
            const int32_t prior_red = ss.reduction;
            if (prior_red >= gen::HINDSIGHT_REDUCE_MIN_PRIOR && !(static_score > -parent_eval)) ++depth;
            if (prior_red >= gen::HINDSIGHT_INCREASE_MIN_PRIOR && depth >= 2 &&
                static_score + parent_eval > gen::HINDSIGHT_EVAL_SUM_MARGIN)
                --depth;
        }
    }

    int32_t dissonance = 0;
    if (tt_hit && !is_in_check && static_score != -gen::INFINITY_SCORE &&
        tt_depth >= depth - gen::DISSONANCE_TT_DEPTH_SLACK) {
        const int32_t tt_d = value_from_tt(tt_score_raw, ply, hm);
        if (std::abs(tt_d) < gen::MATE_IN_MAX_PLY && std::abs(static_score) < gen::MATE_IN_MAX_PLY)
            dissonance = std::abs(tt_d - static_score);
    }

    int32_t side_non_pawn = 0;
    if (!is_in_check) {
        const int off = pos.side == WHITE ? 0 : 6;
        side_non_pawn = popcount(pos.pieces[off + KNIGHT] | pos.pieces[off + BISHOP] |
                                 pos.pieces[off + ROOK] | pos.pieces[off + QUEEN]);
    }

    if (!is_in_check && !is_pv && !is_exclusion) {
        if (depth <= gen::RAZORING_MAX_DEPTH && !is_win(tt_refined) && !is_loss(alpha) &&
            std::abs(alpha) < gen::VALUE_KNOWN_WIN &&
            tt_refined < alpha - ctx.tune[TUNE_RAZOR_COEFF] * depth * depth) {
            ctx.pv_table[ply][ply] = 0;
            const QsResult qr = quiescence_search<SMP>(pos, alpha, beta, ply, ctx, 0, false, moves_row);
            return {qr.score, 0, nodes_searched, q_nodes + qr.q_nodes, tt_hits};
        }
        if (depth <= ctx.tune[TUNE_RFP_MAX_DEPTH] && !tt_pv && (tt_move == 0 || tt_capture) &&
            !is_win(tt_refined) && !is_loss(beta)) {
            const int32_t rfp_margin = (ctx.tune[TUNE_RFP_MULT] + (!tt_hit ? ctx.tune[TUNE_RFP_NO_TT_PENALTY] : 0)) *
                                       std::max(0, depth - (improving ? 1 : 0));
            if (tt_refined - rfp_margin >= beta) {
                const int64_t wb = ctx.tune[TUNE_RFP_BLEND_BETA];
                const int32_t rfp_val = int32_t(trunc_div_pow2_const<10>(wb * beta + (1024 - wb) * tt_refined));
                return {rfp_val, 0, nodes_searched, q_nodes, tt_hits};
            }
        }
    }

    if (cut_node && !is_exclusion && depth >= gen::NMP_MIN_DEPTH && !is_in_check &&
        !(ply > 0 && ctx.search_stack[ply - 1].move == 0) &&
        side_non_pawn >= gen::NMP_MIN_SIDE_NON_PAWNS &&
        ply >= ctx.nmp_min_ply && beta >= gen::NMP_BETA_FLOOR) {
        const int32_t nmp_thr = beta - ctx.tune[TUNE_NMP_DEPTH_COEF] * depth -
                                ctx.tune[TUNE_NMP_IMP_COEF] * (improving ? 1 : 0) + ctx.tune[TUNE_NMP_BASE];
        if (static_score >= nmp_thr && !is_win(static_score)) {
            int32_t nmp_val = 0;
            uint64_t an = 0, aqn = 0, ath = 0;
            const bool hit = try_nmp<SMP>(pos, ctx, depth, beta, ply, static_score, cut_node, moves_row, nmp_val, an, aqn, ath);
            nodes_searched += an;
            q_nodes += aqn;
            tt_hits += ath;
            if (hit) return {nmp_val, 0, nodes_searched, q_nodes, tt_hits};
        }
    }

    if (!is_in_check && static_score != -gen::INFINITY_SCORE && static_score >= beta) improving = true;
    if (tt_move == 0 && gen::ENABLE_IIR && !is_exclusion && !is_root_partial && !is_in_check && depth >= gen::IIR_MIN_DEPTH) --depth;

    const int probcut_r = improving ? gen::PROBCUT_R_IMPROVING : gen::PROBCUT_R_NOT_IMPROVING;
    if (!is_pv && ply > 0 && !is_exclusion && depth >= probcut_r + 1 &&
        std::abs(beta) < gen::MATE_IN_MAX_PLY && std::abs(beta) < gen::VALUE_KNOWN_WIN &&
        !is_in_check && !is_win(static_score) && !is_loss(beta)) {
        if (gen::ENABLE_PROBCUT_TT_SHORTCUT && tt_hit) {
            const int32_t pc_beta_s12 = beta + gen::PROBCUT_TT_SHORTCUT_MARGIN;
            if ((tt_flag == TT_FLAG_BETA || tt_flag == TT_FLAG_EXACT) && tt_depth >= depth - probcut_r) {
                const int32_t tt_s12 = value_from_tt(tt_score_raw, ply, hm);
                if (tt_s12 >= pc_beta_s12 && !is_decisive(tt_s12) && !is_win(tt_s12)) {
                    ctx.pv_table[ply][ply] = 0;
                    return {pc_beta_s12, tt_move, nodes_searched, q_nodes, tt_hits + 1};
                }
            }
        }
        const int32_t pc_beta = beta + ctx.tune[TUNE_PROBCUT_MARGIN];
        bool skip_pc = false;
        if (tt_hit && (tt_flag == TT_FLAG_ALPHA || tt_flag == TT_FLAG_EXACT) && tt_depth >= depth - probcut_r) {
            if (value_from_tt(tt_score_raw, ply, hm) < pc_beta) skip_pc = true;
        }
        if (!skip_pc) {
            int32_t pc_val = 0;
            Move pc_mv = 0;
            uint64_t an = 0, aqn = 0, ath = 0;
            const bool hit = try_probcut<SMP>(pos, ctx, depth, beta, ply, excluded_move, probcut_r, pc_beta,
                                                 static_score, cut_node, tt_pv, tt_key, cached_pw, cached_pb,
                                                 moves_row, pc_val, pc_mv, an, aqn, ath);
            nodes_searched += an;
            q_nodes += aqn;
            tt_hits += ath;
            if (hit) return {pc_val, pc_mv, nodes_searched, q_nodes, tt_hits};
        }
    }

    const Move counter_move = (ply > 0 && ctx.search_stack[ply - 1].move != 0 && ctx.search_stack[ply - 1].piece != -1)
                                  ? ctx.counter_moves[ctx.search_stack[ply - 1].piece][move_to(ctx.search_stack[ply - 1].move)]
                                  : 0;
    const int safe_ply = std::min(ply, MAX_PLY - 1);
    const Move killer_1 = ctx.killer_moves[safe_ply][0];
    const Move killer_2 = ctx.killer_moves[safe_ply][1];
    const int stm = pos.side, opp = stm ^ 1;
    Bitboard pinned_w, pinned_b;
    bool their_pin_ready;
    if (cached_pw != gen::PINNED_UNCOMPUTED_SENTINEL) {
        pinned_w = cached_pw;
        pinned_b = cached_pb;
        their_pin_ready = true;
    } else {
        if (stm == WHITE) { pinned_w = pinned_pieces(pos, WHITE); pinned_b = 0; }
        else { pinned_w = 0; pinned_b = pinned_pieces(pos, BLACK); }
        their_pin_ready = false;
    }
    const Bitboard our_kbb = pos.pieces[stm == WHITE ? 5 : 11];
    const int our_ksq = our_kbb ? lsb(our_kbb) : 0;
    int checker_cnt = 0;
    Bitboard evasion_targets = 0;
    if (is_in_check) compute_in_check_evasion_info(pos, our_ksq, opp, checker_cnt, evasion_targets);

    NodeState ns;
    ns.pinned_w = pinned_w;
    ns.pinned_b = pinned_b;
    ns.pawn_key_idx = pawn_key_idx;
    ns.evasion_targets = evasion_targets;
    ns.tt_key = tt_key;
    ns.tt_move = tt_move;
    ns.excluded_move = excluded_move;
    ns.killer_1 = killer_1;
    ns.killer_2 = killer_2;
    ns.counter_move = counter_move;
    ns.side = stm;
    ns.their_king_sq = 0;
    ns.checker_cnt = checker_cnt;
    ns.in_check = is_in_check;
    ns.is_pv = is_pv;
    ns.cut_node = cut_node;
    ns.tt_hit = tt_hit;
    ns.tt_pv = tt_pv;
    ns.tt_capture = tt_capture;
    ns.improving = improving;
    ns.static_full = static_full;
    ns.is_exclusion = is_exclusion;
    ns.their_pin_ready = their_pin_ready;
    ns.their_check_ready = false;
    ns.tt_score_raw = tt_score_raw;
    ns.tt_depth = tt_depth;
    ns.tt_flag = tt_flag;
    ns.halfmove = hm;
    ns.static_score = static_score;
    ns.raw_static_eval = raw_static;
    ns.tt_refined_eval = tt_refined;
    ns.dissonance = dissonance;
    ns.side_non_pawn_count = side_non_pawn;
    ns.depth = depth;
    ns.orig_alpha = original_alpha;
    ns.alpha = alpha;
    ns.beta = beta;

    const Bitboard pinned_us = stm == WHITE ? pinned_w : pinned_b;
    const Bitboard all_occ = pos.occ[2];
    const Bitboard opp_occ = pos.occ[opp];
    Move best_move = 0;
    int32_t max_eval = -gen::INFINITY_SCORE;
    bool root_cand_valid = false;
    Move root_cand_move = 0;
    int32_t root_cand_score = -gen::INFINITY_SCORE;
    int best_moved_piece = -1, best_victim_type = -1;
    bool best_is_capture = false;
    int quiet_cnt = 0, legal_tried = 0, searched_legal = 0, pruned_moves = 0;
    int quiet_tried_cnt = 0, cap_tried_cnt = 0;

    TriedMoves tried;
    ss.mp_stage = gen::STAGE_TT_MOVE;
    ss.mp_current_idx = ss.mp_captures_end = ss.mp_quiets_end = ss.mp_bad_captures_count = ss.mp_bad_captures_idx = 0;
    const int32_t lmp_raw = gen::LMP_MOVE_COUNT[std::min(depth, MAX_PLY - 1)];
    const int32_t lmp_base = improving ? lmp_raw : (lmp_raw >> 1);
    const int32_t lmp_limit = std::max(int32_t(floor_div_const<100>(int64_t(lmp_base) * ctx.tune[TUNE_LMP_SCALE])),
                                       gen::LMP_MIN_LIMIT);
    bool skip_quiets = false;
    UndoEntry& u = ctx.undo_stack[ply];

    while (true) {
        Move move = 0;
        int mp_st = ss.mp_stage;
        if (mp_st == gen::STAGE_TT_MOVE) {
            if (tt_move != 0 && tt_move != excluded_move && is_pseudo_legal(pos, tt_move)) move = tt_move;
            ss.mp_stage = gen::STAGE_GEN_CAPTURES;
        } else if (mp_st >= gen::STAGE_GOOD_QUIETS) {
            if (mp_st == gen::STAGE_GOOD_QUIETS) {
                if (!skip_quiets) {
                    int cur = ss.mp_current_idx;
                    const int end_q = ss.mp_quiets_end;
                    while (cur < end_q && moves_row[cur].score >= gen::GOOD_QUIET_THRESHOLD) {
                        const Move c = moves_row[cur++].move;
                        if (c != tt_move && c != excluded_move) {
                            move = c;
                            break;
                        }
                    }
                    ss.mp_current_idx = cur;
                }
                if (move == 0) {
                    mp_st = gen::STAGE_BAD_CAPTURES;
                    ss.mp_stage = mp_st;
                }
            }
            if (move == 0 && mp_st == gen::STAGE_BAD_CAPTURES) {
                if (ss.mp_bad_captures_idx < ss.mp_bad_captures_count) {
                    move = moves_row[ss.mp_bad_captures_idx++].move;
                } else {
                    mp_st = gen::STAGE_BAD_QUIETS;
                    ss.mp_stage = mp_st;
                }
            }
            if (move == 0 && mp_st == gen::STAGE_BAD_QUIETS) {
                if (skip_quiets) {
                    ss.mp_stage = gen::STAGE_DONE;
                    break;
                }
                int cur = ss.mp_current_idx;
                const int end_q = ss.mp_quiets_end;
                while (cur < end_q) {
                    const Move c = moves_row[cur++].move;
                    if (c != tt_move && c != excluded_move) {
                        move = c;
                        break;
                    }
                }
                ss.mp_current_idx = cur;
                if (move == 0) {
                    ss.mp_stage = gen::STAGE_DONE;
                    break;
                }
            }
        }
        if (move == 0) {
            move = get_next_move<SMP>(pos, ctx, ns, ply, moves_row);
        }
        if (move == 0) break;
        if (__builtin_expect(is_root_partial, 0) && ctx.is_root_excluded(move))
            continue;
        ExtMove* child_moves = moves_row + (ss.mp_quiets_end ? ss.mp_quiets_end : ss.mp_captures_end);

        const int from_sq = move_from(move), to_sq = move_to(move), flag = move_flag(move);
        const Bitboard to_bb = sq_bb(to_sq), from_bb = sq_bb(from_sq);
        const bool is_cap = (opp_occ & to_bb) || flag == FLAG_EN_PASSANT;
        const bool is_promo = flag == FLAG_PROMOTION;
        const bool is_pseudo_quiet = !is_cap && !is_promo;
        bool is_bad_cap = false, skip_post_legal = false, quiet_counted = false;
        bool lmr_stat_valid = false, known_no_check = false;
        int32_t cached_lmr_stat = 0;
        int singular_ext = 0;

        if (!is_in_check) {
            if (from_sq != our_ksq && flag != FLAG_EN_PASSANT) {
                if ((pinned_us & from_bb) && !(LINE_BB[from_sq][to_sq] & our_kbb)) continue;
                skip_post_legal = true;
            } else {
                if (!is_special_move_legal(pos, from_sq, to_sq, flag, our_ksq, our_kbb, opp)) continue;
                skip_post_legal = true;
            }
        }

        if (ply > 0 && move != tt_move && side_non_pawn > 0 && !is_loss(max_eval) && !is_in_check && !is_pv) {
            ensure_their_pin(pos, ns);
            ensure_their_check(pos, ns);
            if (is_cap) {
                if (prune_shallow_capture(pos, ctx, ns, move, from_sq, to_sq, flag, searched_legal)) {
                    ++pruned_moves;
                    continue;
                }
            } else if (is_pseudo_quiet) {
                const int see_piece = pos.mailbox[from_sq];
                bool gives_check;
                if (flag == FLAG_CASTLING) {
                    const int r_to = (from_sq + to_sq) >> 1;
                    gives_check = (ROOK_RAYS[ns.their_king_sq] & sq_bb(r_to)) &&
                                  (rook_attacks(r_to, (all_occ ^ from_bb) | to_bb) & ns.their_king_bb);
                } else {
                    gives_check = qsearch_ordinary_gives_check(pos, move, ns.their_king_bb, ns.check_sq,
                                                               ns.blockers_for_their_king, see_piece);
                }
                if (gives_check) {
                    if (!is_stalemate_last_piece_sac(alpha, side_non_pawn, see_piece)) {
                        const int32_t thr = ctx.tune[TUNE_SEE_CAP_MARGIN] * depth;
                        if (flag != FLAG_CASTLING &&
                            !see_ge(pos, from_sq, to_sq, thr, ns.pinned_w, ns.pinned_b, see_piece, -2, QUEEN)) {
                            ++pruned_moves;
                            continue;
                        }
                    }
                } else {
                    ++quiet_cnt;
                    quiet_counted = true;
                    if (quiet_cnt >= lmp_limit) {
                        skip_quiets = true;
                        ++pruned_moves;
                        continue;
                    }
                    if (prune_shallow_quiet_noncheck<SMP>(pos, ctx, ns, ply, from_sq, to_sq, flag, see_piece, quiet_cnt,
                                                          lmr_stat_valid, cached_lmr_stat)) {
                        ++pruned_moves;
                        continue;
                    }
                    if (flag == FLAG_NORMAL) known_no_check = true;
                }
            }
        }

        if (is_cap && depth >= gen::LMR_MIN_DEPTH && searched_legal >= 1) {
            if (move == tt_move) {
                ensure_their_pin(pos, ns);
                is_bad_cap = !see_ge(pos, from_sq, to_sq, 0, ns.pinned_w, ns.pinned_b, -1, -1, move_promo(move) + 1);
            } else {
                is_bad_cap = ss.mp_stage == gen::STAGE_BAD_CAPTURES;
            }
        }

        if (gen::ENABLE_SINGULAR_EXTENSIONS && ply > 0 && excluded_move == 0 && move == tt_move &&
            depth >= gen::MIN_SINGULAR_DEPTH && !is_in_check && skip_post_legal &&
            (tt_flag == TT_FLAG_BETA || tt_flag == TT_FLAG_EXACT) &&
            tt_depth >= depth - gen::SINGULAR_TT_DEPTH_SLACK) {
            const int32_t se_tt_sc = value_from_tt(tt_score_raw, ply, hm);
            if (std::abs(se_tt_sc) < gen::VALUE_KNOWN_WIN) {
                int32_t se_val = 0;
                const bool stop_se = try_singular_ext<SMP>(pos, ctx, depth, beta, ply, tt_move, se_tt_sc,
                                                              is_pv, tt_pv, cut_node, child_moves, se_val, singular_ext,
                                                              nodes_searched, q_nodes, tt_hits);
                if (stop_se) return {se_val, 0, nodes_searched, q_nodes, tt_hits};
            }
        }

        if (depth >= gen::LMR_MIN_DEPTH && searched_legal >= 1 && !ns.their_check_ready &&
            ((is_pseudo_quiet && (quiet_cnt + (quiet_counted ? 0 : 1)) >= gen::LMR_MIN_QUIET_MOVE_INDEX) || is_cap)) {
            ensure_their_check(pos, ns);
        }

        MoveResult mr;
        {
            PROF_SCOPE(PROF_MAKE_MOVE);
            mr = pos.make_move(move, u);
        }
        ctx.tt->prefetch(get_tt_key(pos.key, pos.halfmove));
        ctx.eval_ctx.prefetch(pos.key, pos.pawn_key);
        const int moved_pt = mr.moving_pt != -1 ? mr.moving_pt + (stm == BLACK ? 6 : 0) : -1;
        if (!skip_post_legal) {
            const Bitboard post_kbb = pos.pieces[(pos.side ^ 1) == WHITE ? 5 : 11];
            if (is_square_attacked_occ(pos, post_kbb ? lsb(post_kbb) : 0, pos.occ[2], pos.side)) {
                pos.unmake_move(move, u);
                continue;
            }
        }
        if (__builtin_expect(ctx.nnue_active(), 0))
            ctx.nnue_state->record_move_dirty(pos, move, mr, ply);

        ++legal_tried;
        ss.move = move;
        ss.piece = int8_t(moved_pt);
        ss.captured_piece = int8_t((is_cap && mr.captured_pt >= 0) ? (mr.captured_pt >= 6 ? mr.captured_pt - 6 : mr.captured_pt) : -1);
        const bool is_quiet = is_pseudo_quiet;
        if (is_quiet && !quiet_counted) ++quiet_cnt;
        const int search_depth = std::max(0, depth - 1 + singular_ext);
        ++searched_legal;
        ss.move_count = searched_legal;
        ss.move_is_capture = is_cap;

        if (is_quiet) {
            if (quiet_tried_cnt < 64) {
                tried.quiet_moves[quiet_tried_cnt] = move;
                tried.quiet_pieces[quiet_tried_cnt] = int8_t(moved_pt);
                ++quiet_tried_cnt;
            }
        } else if (is_cap && moved_pt != -1 && mr.captured_pt != -1 && cap_tried_cnt < 64) {
            tried.cap_moves[cap_tried_cnt] = move;
            tried.cap_agg[cap_tried_cnt] = int8_t(moved_pt);
            tried.cap_vic[cap_tried_cnt] = int8_t(mr.captured_pt >= 6 ? mr.captured_pt - 6 : mr.captured_pt);
            tried.cap_tosq[cap_tried_cnt] = int8_t(to_sq);
            ++cap_tried_cnt;
        }

        int32_t evaluation = 0;
        uint64_t child_n = 0, child_qn = 0, child_th = 0;
        if (searched_legal == 1) {
            ctx.search_stack[ply + 1].reduction = 0;
            const NodeResult res = call_child_or_qs<SMP>(pos, search_depth, -beta, -alpha, ctx, ply + 1, is_pv, false, child_moves);
            evaluation = -res.score;
            child_n = res.nodes;
            child_qn = res.q_nodes;
            child_th = res.tt_hits;
        } else {
            int lmr = 0;
            if (depth >= gen::LMR_MIN_DEPTH) {
                const bool elig = (is_quiet && quiet_cnt >= gen::LMR_MIN_QUIET_MOVE_INDEX && moved_pt != -1) || is_cap;
                if (elig) {
                    const int lmr_flags = (is_quiet ? 1 : 0) | (is_cap ? 2 : 0) | (is_bad_cap ? 4 : 0) |
                                          (is_promo ? 8 : 0) | (is_pv ? 16 : 0) | (cut_node ? 32 : 0) |
                                          (improving ? 64 : 0) | (tt_pv ? 128 : 0) | (tt_hit ? 256 : 0) |
                                          (tt_capture ? 512 : 0) |
                                          ((move == killer_1 || move == killer_2 || move == counter_move) ? 1024 : 0);
                    bool gives_chk = false;
                    lmr = compute_lmr_reduction<SMP>(pos, ctx, ns, ply, move, lmr_flags, moved_pt, mr.captured_pt,
                                                     search_depth, searched_legal, lmr_stat_valid, cached_lmr_stat,
                                                     known_no_check, gives_chk);
                    if (gives_chk) lmr = std::max(0, lmr - 1);
                    lmr = std::max(0, std::min(lmr, search_depth - 1));
                }
            }
            ctx.search_stack[ply + 1].reduction = lmr;
            const NodeResult res = call_child_or_qs<SMP>(pos, search_depth - lmr, -alpha - 1, -alpha,
                                                            ctx, ply + 1, false, lmr > 0 ? true : !cut_node, child_moves);
            evaluation = -res.score;
            child_n = res.nodes;
            child_qn = res.q_nodes;
            child_th = res.tt_hits;

            if (!stopped(ctx) && evaluation > alpha && (lmr > 0 || (is_pv && evaluation < beta))) {
                bool do_full_pv = is_pv && evaluation < beta;
                int adj_depth = search_depth;
                if (lmr > 0) {
                    const int lmr_depth = search_depth - lmr;
                    const bool do_deeper = lmr_depth < search_depth && evaluation > max_eval + gen::LMR_RESEARCH_DEEPER_MARGIN;
                    const bool do_shallower = evaluation < max_eval + gen::LMR_RESEARCH_SHALLOWER_MARGIN;
                    adj_depth = std::max(1, std::min(search_depth + (do_deeper ? 1 : 0) - (do_shallower ? 1 : 0),
                                                     search_depth + 1));
                    if (adj_depth > lmr_depth) {
                        ctx.search_stack[ply + 1].reduction = 0;
                        const NodeResult rs = search_node<SMP>(pos, adj_depth, -alpha - 1, -alpha,
                                                                  ctx, ply + 1, 0, false, !cut_node, child_moves);
                        evaluation = -rs.score;
                        child_n += rs.nodes;
                        child_qn += rs.q_nodes;
                        child_th += rs.tt_hits;
                    }
                    do_full_pv = is_pv && evaluation > alpha && evaluation < beta;
                }
                if (!stopped(ctx) && do_full_pv) {
                    ctx.search_stack[ply + 1].reduction = 0;
                    const NodeResult rs = call_child_or_qs<SMP>(pos, adj_depth, -beta, -alpha, ctx, ply + 1, is_pv, false, child_moves);
                    evaluation = -rs.score;
                    child_n += rs.nodes;
                    child_qn += rs.q_nodes;
                    child_th += rs.tt_hits;
                }
            }
        }

        {
            PROF_SCOPE(PROF_UNMAKE_MOVE);
            pos.unmake_move(move, u);
        }
        nodes_searched += child_n;
        q_nodes += child_qn;
        tt_hits += child_th;

        if (stopped(ctx)) {
            if (ply == 0 && root_cand_valid)
                return {root_cand_score, root_cand_move, nodes_searched, q_nodes, tt_hits};
            return {0, 0, nodes_searched, q_nodes, tt_hits};
        }

        if (ply == 0) {
            if (searched_legal == 1 || evaluation > alpha) {
                root_cand_valid = true;
                root_cand_move = move;
                root_cand_score = evaluation;
                copy_pv_row(ctx, 0, move);
            }
            if (evaluation > max_eval) {
                max_eval = evaluation;
                if (searched_legal == 1 || evaluation > alpha) {
                    best_move = move;
                    best_moved_piece = moved_pt;
                    best_is_capture = is_cap;
                    best_victim_type = (is_cap && mr.captured_pt != -1) ? (mr.captured_pt >= 6 ? mr.captured_pt - 6 : mr.captured_pt) : -1;
                }
            }
        } else if (evaluation > max_eval) {
            max_eval = evaluation;
            best_move = move;
            best_moved_piece = moved_pt;
            best_is_capture = is_cap;
            best_victim_type = (is_cap && mr.captured_pt != -1) ? (mr.captured_pt >= 6 ? mr.captured_pt - 6 : mr.captured_pt) : -1;
            if (is_pv) copy_pv_row(ctx, ply, move);
        }

        if (evaluation > alpha) {
            alpha = evaluation;
            ns.alpha = alpha;
        }
        if (alpha >= beta) {
            ++ss.cutoff_cnt;
            if (is_quiet && !is_exclusion && move != ctx.killer_moves[ply][0]) {
                ctx.killer_moves[ply][1] = ctx.killer_moves[ply][0];
                ctx.killer_moves[ply][0] = move;
            }
            break;
        }
    }

    // Finalize node
    if (legal_tried == 0 && pruned_moves == 0) {
        if (is_exclusion || is_root_partial) return {ns.orig_alpha, 0, nodes_searched, q_nodes, tt_hits};
        if (is_in_check) return {-gen::MATE_SCORE + ply, 0, nodes_searched, q_nodes, tt_hits};
        return {0, 0, nodes_searched, q_nodes, tt_hits};
    }
    if (max_eval == -gen::INFINITY_SCORE) max_eval = ns.orig_alpha;
    if (max_eval >= beta && std::abs(max_eval) < gen::MATE_IN_MAX_PLY && std::abs(alpha) < gen::MATE_IN_MAX_PLY)
        max_eval = fast_failhigh_div(depth, int64_t(max_eval) * depth + beta);

    const int final_flag = max_eval <= ns.orig_alpha ? TT_FLAG_ALPHA : (max_eval >= beta ? TT_FLAG_BETA : TT_FLAG_EXACT);
    if (!is_exclusion && !is_root_partial &&
        ((final_flag != TT_FLAG_ALPHA && best_move != 0) ||
         (final_flag == TT_FLAG_ALPHA && ply > 0 && legal_tried > gen::FAIL_LOW_MIN_LEGAL_MOVES) ||
         (depth >= gen::CORRECTION_HISTORY_UPDATE_DEPTH && !is_in_check &&
          std::abs(max_eval) < gen::MATE_IN_MAX_PLY && raw_static != -gen::INFINITY_SCORE))) {
        update_post_search_heuristics<SMP>(pos, ctx, ns, ply, best_move, final_flag, best_is_capture,
                                      best_moved_piece, best_victim_type, tried, quiet_tried_cnt, cap_tried_cnt,
                                      legal_tried, max_eval, raw_static, static_full);
    }
    const int16_t tt_se_store = (static_full && raw_static != -gen::INFINITY_SCORE &&
                                 std::abs(raw_static) < gen::MATE_IN_MAX_PLY)
                                    ? int16_t(raw_static)
                                    : TT_EVAL_NONE;
    if (final_flag == TT_FLAG_ALPHA && ply > 0) {
        tt_pv = tt_pv || ctx.search_stack[ply - 1].tt_pv;
        ss.tt_pv = tt_pv;
    }
    if (!is_exclusion && !is_root_partial)
        ctx.tt->store<SMP>(tt_key, depth, score_to_tt(max_eval, ply), tt_se_store, final_flag, best_move,
                              ctx.tt_generation, tt_pv);
    const Move ret_bm = (ply == 0 && root_cand_valid) ? root_cand_move : best_move;
    return {max_eval, ret_bm, nodes_searched, q_nodes, tt_hits};
}

inline void update_aspiration_average_score(int32_t score, int32_t& avg_score, int64_t& avg_effort,
                                            bool& has_avg, int64_t step_nodes) {
    const int64_t n_eff = std::max<int64_t>(1, step_nodes);
    const int64_t sc64 = score;
    if (!has_avg || std::abs(sc64) >= gen::VALUE_KNOWN_WIN ||
        std::abs(int64_t(avg_score)) >= gen::VALUE_KNOWN_WIN) {
        avg_score = int32_t(sc64);
        avg_effort = n_eff;
        has_avg = true;
        return;
    }
    const int64_t prev_e = std::max<int64_t>(1, avg_effort);
    const int64_t w = std::max<int64_t>(
        gen::ASPIRATION_EMA_MIN_WEIGHT,
        std::min<int64_t>(
            gen::ASPIRATION_EMA_MAX_WEIGHT,
            (int64_t(gen::ASPIRATION_EMA_SCALE) * n_eff * gen::ASPIRATION_EMA_CHI_DEN) /
                (n_eff * gen::ASPIRATION_EMA_CHI_DEN + int64_t(gen::ASPIRATION_EMA_CHI_NUM) * prev_e)));
    const int64_t num = sc64 * w + int64_t(avg_score) * (gen::ASPIRATION_EMA_SCALE - w);
    avg_score = int32_t(num / gen::ASPIRATION_EMA_SCALE);
    avg_effort = prev_e + n_eff;
    has_avg = true;
}

void print_uci_info(int depth, int32_t score, const char* bound_suffix, uint64_t nodes,
                    double elapsed_ms, const TranspositionTable& tt, uint8_t tt_gen,
                    const std::vector<Move>& pv, int multipv_idx = 0) {
    const uint64_t nps = elapsed_ms > 0.0 ? uint64_t(double(nodes) / (elapsed_ms / 1000.0)) : 0;
    const int hf = tt.hashfull(tt_gen);
    if (multipv_idx > 0) {
        std::printf("info depth %d multipv %d score %s%s nodes %llu nps %llu hashfull %d time %lld pv",
                    depth, multipv_idx, format_score_uci(score).c_str(), bound_suffix,
                    (unsigned long long)nodes, (unsigned long long)nps, hf, (long long)elapsed_ms);
    } else {
        std::printf("info depth %d score %s%s nodes %llu nps %llu hashfull %d time %lld pv",
                    depth, format_score_uci(score).c_str(), bound_suffix,
                    (unsigned long long)nodes, (unsigned long long)nps, hf, (long long)elapsed_ms);
    }
    for (Move m : pv) std::printf(" %s", move_to_uci(m).c_str());
    std::printf("\n");
    std::fflush(stdout);
}

struct MoveAspState {
    Move move = 0;
    int32_t avg_score = 0;
    int64_t avg_effort = 0;
    bool has_avg = false;
};

MoveAspState& find_or_add_asp(std::vector<MoveAspState>& table, Move m) {
    for (auto& st : table)
        if (st.move == m) return st;
    table.push_back(MoveAspState{m, 0, 0, false});
    return table.back();
}

struct HelperOutcome {
    RootThreadResult result;
    uint64_t search_nodes = 0;
    uint64_t q_nodes = 0;
    uint64_t tt_hits = 0;
};

HelperOutcome run_helper_loop(Position pos, int max_depth, SearchContext& ctx, int thread_idx,
                              const std::vector<uint64_t>& game_history, uint8_t tt_gen,
                              bool use_time_limit, int64_t end_time_ns, uint64_t node_limit,
                              int multi_pv = 1) {
    ctx.age_private_histories();
    if (ctx.shared) ctx.pawn_bg = ctx.shared->pawn_bg;

    const int gh_count = int(game_history.size());
    const int limit_gh = std::min(gh_count, 1024);
    const int gh_off = gh_count - limit_gh;
    for (int i = 0; i < limit_gh; ++i) ctx.game_history[i] = game_history[gh_off + i];
    ctx.game_history_count = limit_gh;
    ctx.tt_generation = tt_gen;
    ctx.nmp_min_ply = 0;
    ctx.last_iteration_pv_len = 0;
    ctx.root_excluded_count = 0;
    ctx.nodes_searched = 0;
    ctx.main_committed_nodes = 0;
    ctx.published_nodes.store(0, std::memory_order_relaxed);
    ctx.helper_published_count = 0;
    ctx.use_time_limit = use_time_limit;
    ctx.end_time_ns = end_time_ns;
    ctx.node_limit = node_limit;
    for (auto& e : ctx.search_stack) {
        e.move = 0;
        e.piece = -1;
    }
    if (ctx.nnue_active()) ctx.nnue_state->init_root(pos);

    int32_t last_score = 0, average_score = 0, cand_score = -gen::INFINITY_SCORE, cand_uci_score = -gen::INFINITY_SCORE;
    int32_t last_best_score = -gen::INFINITY_SCORE;
    int64_t avg_effort = 0;
    int last_completed_depth = 0, cand_depth = 0, last_best_depth = 0;
    Move cand_move = 0, last_best_move = 0;
    bool has_average_score = false, cand_valid = false, cand_il = false, cand_iu = false, last_best_valid = false;
    std::vector<Move> cand_pv, last_best_pv;
    uint64_t total_search_nodes = 0, total_q_nodes = 0, total_tt_hits = 0;
    const int32_t asp_base = gen::ASPIRATION_WINDOW_BASE + (thread_idx & 7);

    if (multi_pv > 1) {
        Move root_legal[MAX_MOVES];
        const int n_legal = generate_legal(pos, root_legal);
        const int eff_mpv = std::min(multi_pv, n_legal);
        std::vector<PvLine> prev_lines;
        std::vector<MoveAspState> asp_table;
        asp_table.reserve(size_t(std::max(1, n_legal)));

        for (int current_depth = 1; current_depth <= max_depth && eff_mpv > 0; ++current_depth) {
            if (stopped(ctx)) break;
            std::vector<PvLine> cur_lines;
            cur_lines.reserve(size_t(eff_mpv));
            ctx.root_excluded_count = 0;
            bool aborted = false;

            for (int pv_idx = 0; pv_idx < eff_mpv; ++pv_idx) {
                if (stopped(ctx)) {
                    aborted = true;
                    break;
                }
                const PvLine* hint = nullptr;
                for (const auto& pl : prev_lines) {
                    if (!ctx.is_root_excluded(pl.move)) {
                        hint = &pl;
                        break;
                    }
                }
                if (hint != nullptr) {
                    const int lpv_len = std::min(int(hint->pv.size()), MAX_PLY);
                    for (int k = 0; k < lpv_len; ++k) ctx.last_iteration_pv[k] = hint->pv[k];
                    ctx.last_iteration_pv_len = lpv_len;
                } else {
                    ctx.last_iteration_pv_len = 0;
                }

                int32_t alpha = -gen::INFINITY_SCORE, beta = gen::INFINITY_SCORE;
                int32_t delta = gen::ASPIRATION_WINDOW_MIN;
                if (current_depth > 1 && hint != nullptr) {
                    const MoveAspState& st = find_or_add_asp(asp_table, hint->move);
                    const int32_t center_score = st.has_avg ? st.avg_score : hint->score;
                    delta = std::max(gen::ASPIRATION_WINDOW_MIN,
                                     asp_base + std::abs(center_score) / gen::ASPIRATION_WINDOW_SCALE_DIV);
                    alpha = std::max(-gen::INFINITY_SCORE, center_score - delta);
                    beta = std::min(gen::INFINITY_SCORE, center_score + delta);
                }

                int failed_high_cnt = 0;
                int32_t pv_sc = 0;
                Move pv_mv = 0;
                std::vector<Move> pv_seq;
                int64_t step_nodes = 0;
                while (true) {
                    if (stopped(ctx)) {
                        aborted = true;
                        break;
                    }
                    ctx.search_stack[0].reduction = 0;
                    const NodeResult res = search_node<true>(pos, std::max(1, current_depth - failed_high_cnt),
                                                             alpha, beta, ctx, 0, 0, true, false, ctx.moves_stack.get());
                    pv_sc = res.score;
                    step_nodes = int64_t(res.nodes) + int64_t(res.q_nodes);
                    total_search_nodes += res.nodes;
                    total_q_nodes += res.q_nodes;
                    total_tt_hits += res.tt_hits;
                    ctx.published_nodes.store(total_search_nodes + total_q_nodes, std::memory_order_relaxed);
                    if (res.best_move != 0 && !ctx.is_root_excluded(res.best_move)) {
                        pv_mv = res.best_move;
                        pv_seq.clear();
                        for (int k = 0; k < MAX_PLY && ctx.pv_table[0][k] != 0; ++k)
                            pv_seq.push_back(ctx.pv_table[0][k]);
                        if (pv_seq.empty()) pv_seq.push_back(pv_mv);
                    }
                    if (stopped(ctx)) {
                        aborted = true;
                        break;
                    }
                    if (pv_sc <= alpha) {
                        beta = alpha;
                        alpha = std::max(-gen::INFINITY_SCORE, pv_sc - delta);
                        failed_high_cnt = 0;
                        delta = std::min(2 * gen::INFINITY_SCORE,
                                         delta + std::max(1, int32_t((int64_t(gen::ASPIRATION_WINDOW_GROW_NUM) * delta) / 128)));
                    } else if (pv_sc >= beta) {
                        alpha = std::max(beta - delta, alpha);
                        beta = std::min(gen::INFINITY_SCORE, pv_sc + delta);
                        ++failed_high_cnt;
                        delta = std::min(2 * gen::INFINITY_SCORE,
                                         delta + std::max(1, int32_t((int64_t(gen::ASPIRATION_WINDOW_GROW_NUM) * delta) / 128)));
                    } else {
                        break;
                    }
                }
                if (aborted) break;
                if (pv_mv == 0) {
                    for (int k = 0; k < n_legal; ++k) {
                        if (!ctx.is_root_excluded(root_legal[k])) {
                            pv_mv = root_legal[k];
                            pv_seq = {pv_mv};
                            break;
                        }
                    }
                }
                if (pv_mv != 0) {
                    MoveAspState& st = find_or_add_asp(asp_table, pv_mv);
                    update_aspiration_average_score(pv_sc, st.avg_score, st.avg_effort, st.has_avg, step_nodes);
                    cur_lines.push_back(PvLine{pv_mv, pv_sc, pv_sc, current_depth, pv_seq, false, false});
                    ctx.root_excluded_moves[ctx.root_excluded_count++] = pv_mv;
                }
            }
            ctx.root_excluded_count = 0;
            if (aborted) break;
            std::stable_sort(cur_lines.begin(), cur_lines.end(),
                             [](const PvLine& a, const PvLine& b) { return a.score > b.score; });
            prev_lines = std::move(cur_lines);
            last_completed_depth = current_depth;
            if (!prev_lines.empty()) {
                cand_valid = true;
                cand_move = prev_lines[0].move;
                cand_score = cand_uci_score = prev_lines[0].score;
                cand_depth = current_depth;
                cand_il = cand_iu = false;
                cand_pv = prev_lines[0].pv;
            }
        }
        ctx.root_excluded_count = 0;
        ctx.node_limit = 0;
        ctx.use_time_limit = false;
        ctx.published_nodes.store(total_search_nodes + total_q_nodes, std::memory_order_relaxed);
        HelperOutcome out;
        out.result.thread_id = thread_idx;
        out.result.move = cand_valid ? cand_move : 0;
        out.result.score = cand_valid ? cand_score : -gen::INFINITY_SCORE;
        out.result.uci_score = cand_valid ? cand_uci_score : -gen::INFINITY_SCORE;
        out.result.depth = cand_valid ? cand_depth : last_completed_depth;
        out.result.pv = cand_valid ? cand_pv : std::vector<Move>{};
        out.result.inexact_lower = false;
        out.result.inexact_upper = false;
        out.search_nodes = total_search_nodes;
        out.q_nodes = total_q_nodes;
        out.tt_hits = total_tt_hits;
        return out;
    }

    for (int current_depth = 1; current_depth <= max_depth; ++current_depth) {
        if (stopped(ctx)) break;

        int32_t alpha = -gen::INFINITY_SCORE, beta = gen::INFINITY_SCORE;
        int32_t delta = gen::ASPIRATION_WINDOW_MIN;
        if (current_depth > 1 && last_completed_depth > 0) {
            const int32_t center_score = has_average_score ? average_score : last_score;
            delta = std::max(gen::ASPIRATION_WINDOW_MIN,
                             asp_base + std::abs(center_score) / gen::ASPIRATION_WINDOW_SCALE_DIV);
            alpha = std::max(-gen::INFINITY_SCORE, center_score - delta);
            beta = std::min(gen::INFINITY_SCORE, center_score + delta);
        }

        int failed_high_cnt = 0;
        int32_t score = 0;
        int64_t last_step_nodes = 0;
        bool stopped_in_iter = false;
        while (true) {
            if (stopped(ctx)) {
                stopped_in_iter = true;
                break;
            }
            ctx.search_stack[0].reduction = 0;
            const NodeResult res = search_node<true>(pos, std::max(1, current_depth - failed_high_cnt),
                                                     alpha, beta, ctx, 0, 0, true, false, ctx.moves_stack.get());
            score = res.score;
            last_step_nodes = int64_t(res.nodes) + int64_t(res.q_nodes);
            total_search_nodes += res.nodes;
            total_q_nodes += res.q_nodes;
            total_tt_hits += res.tt_hits;
            ctx.published_nodes.store(total_search_nodes + total_q_nodes, std::memory_order_relaxed);
            const bool iter_stopped = stopped(ctx);

            if (res.best_move != 0) {
                cand_valid = true;
                cand_move = res.best_move;
                cand_score = score;
                cand_depth = current_depth;
                if (score >= beta) { cand_il = true; cand_iu = false; cand_uci_score = beta; }
                else if (score <= alpha) { cand_il = false; cand_iu = true; cand_uci_score = alpha; }
                else { cand_il = false; cand_iu = false; cand_uci_score = score; }
                cand_pv.clear();
                for (int i = 0; i < MAX_PLY && ctx.pv_table[0][i] != 0; ++i)
                    cand_pv.push_back(ctx.pv_table[0][i]);
                if (cand_pv.empty()) cand_pv.push_back(res.best_move);
            } else if (!iter_stopped) {
                cand_valid = false;
                cand_move = 0;
                cand_score = cand_uci_score = score;
                cand_depth = current_depth;
                cand_il = cand_iu = false;
                cand_pv.clear();
            }
            if (iter_stopped) {
                stopped_in_iter = true;
                break;
            }
            if (score <= alpha) {
                beta = alpha;
                alpha = std::max(-gen::INFINITY_SCORE, score - delta);
                failed_high_cnt = 0;
                delta = std::min(2 * gen::INFINITY_SCORE,
                                 delta + std::max(1, int32_t((int64_t(gen::ASPIRATION_WINDOW_GROW_NUM) * delta) / 128)));
            } else if (score >= beta) {
                alpha = std::max(beta - delta, alpha);
                beta = std::min(gen::INFINITY_SCORE, score + delta);
                ++failed_high_cnt;
                delta = std::min(2 * gen::INFINITY_SCORE,
                                 delta + std::max(1, int32_t((int64_t(gen::ASPIRATION_WINDOW_GROW_NUM) * delta) / 128)));
            } else {
                break;
            }
        }

        const bool forgotten_mate = last_best_valid && std::abs(last_best_score) >= gen::MATE_IN_MAX_PLY &&
                                    (!cand_valid || std::abs(cand_score) < std::abs(last_best_score) || cand_il || cand_iu);
        if (!stopped_in_iter && cand_valid && !forgotten_mate) {
            last_best_valid = true;
            last_best_move = cand_move;
            last_best_score = cand_score;
            last_best_depth = current_depth;
            last_best_pv = cand_pv;
        }
        const bool aborted_loss = stopped_in_iter && cand_valid && cand_score <= -gen::VALUE_KNOWN_WIN && !cand_il && !cand_iu;
        if (aborted_loss || (cand_valid && forgotten_mate)) {
            if (last_best_valid) {
                cand_move = last_best_move;
                cand_score = cand_uci_score = last_best_score;
                cand_depth = stopped_in_iter ? last_best_depth : current_depth;
                cand_il = cand_iu = false;
                cand_pv = last_best_pv;
            } else if (aborted_loss) {
                cand_il = true;
            }
        }
        if (stopped_in_iter) break;
        last_completed_depth = current_depth;
        last_score = cand_valid ? cand_score : score;
        update_aspiration_average_score(last_score, average_score, avg_effort, has_average_score, last_step_nodes);
        const int lpv_len = std::min(int(cand_pv.size()), MAX_PLY);
        for (int i = 0; i < lpv_len; ++i) ctx.last_iteration_pv[i] = cand_pv[i];
        ctx.last_iteration_pv_len = lpv_len;
    }

    ctx.node_limit = 0;
    ctx.use_time_limit = false;
    ctx.published_nodes.store(total_search_nodes + total_q_nodes, std::memory_order_relaxed);

    HelperOutcome out;
    out.result.thread_id = thread_idx;
    out.result.move = cand_valid ? cand_move : 0;
    out.result.score = cand_valid ? cand_score : -gen::INFINITY_SCORE;
    out.result.uci_score = cand_valid ? cand_uci_score : -gen::INFINITY_SCORE;
    out.result.depth = cand_valid ? cand_depth : last_completed_depth;
    out.result.pv = cand_valid ? cand_pv : std::vector<Move>{};
    out.result.inexact_lower = cand_valid && cand_il;
    out.result.inexact_upper = cand_valid && cand_iu;
    out.search_nodes = total_search_nodes;
    out.q_nodes = total_q_nodes;
    out.tt_hits = total_tt_hits;
    return out;
}

}  // namespace

int select_best_thread_index(const std::vector<RootThreadResult>& results) {
    if (results.empty()) return -1;
    std::vector<int> valid_indices;
    int32_t min_score = gen::INFINITY_SCORE;
    for (int i = 0; i < int(results.size()); ++i) {
        if (results[i].is_valid()) {
            valid_indices.push_back(i);
            if (results[i].score < min_score) min_score = results[i].score;
        }
    }
    if (valid_indices.empty()) return 0;

    std::vector<std::pair<Move, int64_t>> votes;
    auto add_vote = [&](Move m, int64_t w) {
        for (auto& kv : votes) {
            if (kv.first == m) { kv.second += w; return; }
        }
        votes.push_back({m, w});
    };
    auto get_vote = [&](Move m) -> int64_t {
        for (const auto& kv : votes)
            if (kv.first == m) return kv.second;
        return 0;
    };

    for (int idx : valid_indices)
        add_vote(results[idx].move, int64_t(results[idx].score) - int64_t(min_score) + 14);

    int best_idx = valid_indices[0];
    for (size_t k = 1; k < valid_indices.size(); ++k) {
        const int idx = valid_indices[k];
        const RootThreadResult& th = results[idx];
        const RootThreadResult& bt = results[best_idx];
        const auto tie_tuple = [&](const RootThreadResult& r) {
            return std::tuple<int64_t, size_t, int32_t, int>{get_vote(r.move), r.pv.size(), r.score, r.depth};
        };
        const bool tie_win = tie_tuple(th) > tie_tuple(bt);
        if (bt.is_exact_decisive()) {
            if (th.is_exact_decisive() &&
                ((th.is_win() && bt.is_loss()) ||
                 (!(bt.is_win() && th.is_loss()) &&
                  (std::abs(th.score) > std::abs(bt.score) ||
                   (std::abs(th.score) == std::abs(bt.score) && tie_win)))))
                best_idx = idx;
        } else if (th.is_exact_decisive() ||
                   (bt.is_loss() && !th.is_loss()) ||
                   ((!th.is_loss() || bt.is_loss()) && tie_win)) {
            best_idx = idx;
        }
    }
    return best_idx;
}

std::string format_score_uci(int32_t score) {
    if (std::abs(score) >= gen::MATE_IN_MAX_PLY) {
        if (score > 0) return "mate " + std::to_string((gen::MATE_SCORE - score + 1) / 2);
        return "mate " + std::to_string(-(gen::MATE_SCORE + score + 1) / 2);
    }
    return "cp " + std::to_string(score);
}

struct SearchPool::HelperWorker {
    struct Job {
        Position pos;
        int max_depth = 1;
        int thread_idx = 1;
        std::vector<uint64_t> history;
        uint8_t tt_gen = 1;
        bool use_time_limit = false;
        int64_t end_time_ns = 0;
        uint64_t node_limit = 0;
        int multi_pv = 1;
    };

    std::unique_ptr<SearchContext> ctx;
    std::mutex mtx;
    std::condition_variable cv;
    Job job;
    HelperOutcome outcome;
    bool has_job = false;
    bool busy = false;
    bool exit_flag = false;
    std::thread th;

    explicit HelperWorker(SharedSearchState* shared)
        : ctx(std::make_unique<SearchContext>(shared)),
          th(&HelperWorker::loop, this) {}

    ~HelperWorker() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            exit_flag = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }

    void loop() {
        while (true) {
            Job local_job;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&] { return has_job || exit_flag; });
                if (exit_flag) return;
                local_job = std::move(job);
                has_job = false;
            }
            HelperOutcome res = run_helper_loop(local_job.pos, local_job.max_depth, *ctx,
                                                local_job.thread_idx, local_job.history,
                                                local_job.tt_gen, local_job.use_time_limit,
                                                local_job.end_time_ns, local_job.node_limit,
                                                local_job.multi_pv);
            {
                std::lock_guard<std::mutex> lk(mtx);
                outcome = std::move(res);
                busy = false;
            }
            cv.notify_all();
        }
    }

    void submit(const Position& pos, int max_depth, int thread_idx,
                const std::vector<uint64_t>& history, uint8_t tt_gen,
                bool use_time_limit, int64_t end_time_ns, uint64_t node_limit,
                int multi_pv = 1) {
        std::lock_guard<std::mutex> lk(mtx);
        job.pos = pos;
        job.max_depth = max_depth;
        job.thread_idx = thread_idx;
        job.history = history;
        job.tt_gen = tt_gen;
        job.use_time_limit = use_time_limit;
        job.end_time_ns = end_time_ns;
        job.node_limit = node_limit;
        job.multi_pv = multi_pv;
        ctx->published_nodes.store(0, std::memory_order_relaxed);
        has_job = true;
        busy = true;
        cv.notify_one();
    }

    HelperOutcome wait() {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [&] { return !busy; });
        return std::move(outcome);
    }
};

SearchPool::SearchPool(int tt_mb, int threads)
    : tt_(tt_mb) {
    std::memcpy(active_ew_, gen::DEFAULT_EVAL_WEIGHTS, sizeof(active_ew_));
    std::memcpy(active_tune_, gen::DEFAULT_SEARCH_TUNE, sizeof(active_tune_));
    shared_.tt = &tt_;
    main_ctx_ = std::make_unique<SearchContext>(&shared_);
    main_ctx_->eval_ctx.set_eval_weights(active_ew_);
    std::memcpy(main_ctx_->tune, active_tune_, sizeof(active_tune_));
    set_threads(threads);
}

SearchPool::~SearchPool() {
    stop();
    workers_.clear();
}

void SearchPool::resize_tt(int mb) {
    tt_.resize(mb);
}

void SearchPool::clear_tt() {
    tt_.clear();
}

void SearchPool::set_threads(int n) {
    num_threads_ = std::max(1, std::min(64, n));
    if (num_threads_ > 1) tt_.mark_mt_dirty();
    const size_t needed_helpers = size_t(num_threads_ - 1);
    while (workers_.size() < needed_helpers) {
        auto w = std::make_unique<HelperWorker>(&shared_);
        w->ctx->eval_ctx.set_eval_weights(active_ew_);
        std::memcpy(w->ctx->tune, active_tune_, sizeof(active_tune_));
        w->ctx->rebuild_fast_divs();
        if (use_nnue_ && nnue_net_) {
            w->ctx->set_nnue(nnue_net_, true);
        }
        workers_.push_back(std::move(w));
    }
    if (workers_.size() > needed_helpers)
        workers_.resize(needed_helpers);
}

void SearchPool::set_eval_weights(const int32_t ew[EW_SIZE]) {
    std::memcpy(active_ew_, ew, sizeof(active_ew_));
    main_ctx_->eval_ctx.set_eval_weights(active_ew_);
    for (auto& w : workers_) w->ctx->eval_ctx.set_eval_weights(active_ew_);
}

void SearchPool::reset_eval_weights() {
    set_eval_weights(gen::DEFAULT_EVAL_WEIGHTS);
}

void SearchPool::set_search_tune(const int32_t tune[TUNE_SIZE]) {
    std::memcpy(active_tune_, tune, sizeof(active_tune_));
    std::memcpy(main_ctx_->tune, active_tune_, sizeof(active_tune_));
    main_ctx_->rebuild_fast_divs();
    for (auto& w : workers_) {
        std::memcpy(w->ctx->tune, active_tune_, sizeof(active_tune_));
        w->ctx->rebuild_fast_divs();
    }
}

void SearchPool::reset_search_tune() {
    set_search_tune(gen::DEFAULT_SEARCH_TUNE);
}

void SearchPool::sync_nnue_contexts() {
    const bool active = use_nnue_ && nnue_net_ != nullptr;
    main_ctx_->set_nnue(active ? nnue_net_ : nullptr, active);
    for (auto& w : workers_) {
        w->ctx->set_nnue(active ? nnue_net_ : nullptr, active);
    }
}

bool SearchPool::load_nnue(const std::string& path, std::string& err_out, bool enable) {
    err_out.clear();
    std::string low = path;
    for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
    std::shared_ptr<NnueNetwork> loaded;
    if (low == "fallback") {
        loaded = create_fallback_network();
    } else {
        loaded = load_nnue_network(path, err_out);
        if (!loaded) return false;
    }
    set_nnue_network(std::move(loaded), enable);
    return true;
}

void SearchPool::set_nnue_network(std::shared_ptr<const NnueNetwork> net, bool enable) {
    const bool prev_active = nnue_enabled();
    const NnueNetwork* prev_ptr = nnue_net_.get();
    nnue_net_ = std::move(net);
    use_nnue_ = enable && (nnue_net_ != nullptr);
    sync_nnue_contexts();
    if (prev_active != nnue_enabled() || prev_ptr != nnue_net_.get()) {
        tt_.clear();
        shared_.reset();
    }
}

bool SearchPool::set_use_nnue(bool enable, std::string& err_out) {
    err_out.clear();
    if (!enable) {
        const bool was_enabled = nnue_enabled();
        use_nnue_ = false;
        sync_nnue_contexts();
        if (was_enabled) {
            tt_.clear();
            shared_.reset();
        }
        return true;
    }
    if (!nnue_net_) {
        const std::string def_path = resolve_default_nnue_path();
        if (def_path.empty()) {
            err_out = "no NNUE network loaded and default net.nnue not found (set EvalFile <path> or fallback)";
            return false;
        }
        auto loaded = load_nnue_network(def_path, err_out);
        if (!loaded) return false;
        nnue_net_ = std::move(loaded);
    }
    const bool was_enabled = nnue_enabled();
    use_nnue_ = true;
    sync_nnue_contexts();
    if (!was_enabled) {
        tt_.clear();
        shared_.reset();
    }
    return true;
}

std::string SearchPool::nnue_summary() const {
    if (nnue_enabled()) return nnue_net_->summary();
    if (nnue_net_) return "disabled (" + nnue_net_->summary() + ")";
    return "off (HCE)";
}

void SearchPool::reset() {
    tt_.clear();
    shared_.reset();
    main_ctx_->reset(false);
    for (auto& w : workers_) w->ctx->reset(false);
}

namespace {

template <bool SMP>
SearchResult run_main_search_multipv(Position& pos, const SearchLimits& limits, SearchContext& ctx,
                                     const std::vector<uint64_t>& game_history, uint8_t tt_gen,
                                     bool verbose, const std::function<void(int, int64_t, uint64_t)>& start_helpers,
                                     const std::function<std::vector<HelperOutcome>()>& wait_helpers,
                                     int active_helper_count) {
    const int64_t start_ns = now_ns();
    ctx.age_histories();

    const int gh_count = int(game_history.size());
    const int limit_gh = std::min(gh_count, 1024);
    const int gh_off = gh_count - limit_gh;
    for (int i = 0; i < limit_gh; ++i) ctx.game_history[i] = game_history[gh_off + i];
    ctx.game_history_count = limit_gh;
    ctx.tt_generation = tt_gen;

    ctx.use_time_limit = limits.maximum_time_ms > 0;
    ctx.end_time_ns = ctx.use_time_limit ? (start_ns + int64_t(limits.maximum_time_ms) * 1000000LL) : 0;
    ctx.stop_flag->store(false, std::memory_order_relaxed);
    ctx.last_iteration_pv_len = 0;
    ctx.root_excluded_count = 0;
    ctx.nmp_min_ply = 0;
    ctx.main_committed_nodes = 0;
    ctx.published_nodes.store(0, std::memory_order_relaxed);
    ctx.helper_published_count = 0;
    for (auto& e : ctx.search_stack) {
        e.move = 0;
        e.piece = -1;
    }
    if (ctx.nnue_active()) ctx.nnue_state->init_root(pos);

    Move root_legal[MAX_MOVES];
    const int n_legal = generate_legal(pos, root_legal);
    if (n_legal == 0) {
        const int32_t term_sc = in_check(pos) ? -gen::MATE_SCORE : 0;
        return {0, term_sc, 0, 0, 0, 0, {}, {}};
    }

    const int eff_multipv = std::max(1, std::min(limits.multi_pv, n_legal));
    const int max_depth = std::min(limits.max_depth, MAX_PLY - 1);

    uint64_t total_nodes = 0, total_search_nodes = 0, total_q_nodes = 0, total_tt_hits = 0;
    int last_completed_depth = 0;
    bool last_best_valid = false, helpers_started = false;
    Move last_best_move = 0;
    int32_t last_best_score = -gen::INFINITY_SCORE;
    int last_best_depth = 0;
    std::vector<Move> last_best_pv;
    std::vector<PvLine> committed_lines;
    std::vector<MoveAspState> asp_table;
    asp_table.reserve(size_t(n_legal));

    auto helper_nodes_now = [&]() -> uint64_t {
        if (!helpers_started) return 0;
        uint64_t s = 0;
        for (int i = 0; i < ctx.helper_published_count; ++i)
            s += ctx.helper_published[i]->load(std::memory_order_relaxed);
        return s;
    };

    auto apply_forgotten_mate = [&](std::vector<PvLine>& lines, int depth_tag, bool stopped_now) {
        if (!last_best_valid || std::abs(last_best_score) < gen::MATE_IN_MAX_PLY) return;
        const bool lost_mate = lines.empty() || std::abs(lines[0].score) < std::abs(last_best_score) ||
                               lines[0].inexact_lower || lines[0].inexact_upper;
        if (!lost_mate) return;
        PvLine restored;
        restored.move = last_best_move;
        restored.score = restored.uci_score = last_best_score;
        restored.depth = stopped_now ? last_best_depth : depth_tag;
        restored.pv = last_best_pv;
        restored.inexact_lower = restored.inexact_upper = false;
        auto it = std::find_if(lines.begin(), lines.end(),
                               [&](const PvLine& ln) { return ln.move == last_best_move; });
        if (it != lines.end()) lines.erase(it);
        lines.insert(lines.begin(), std::move(restored));
        if (int(lines.size()) > eff_multipv) lines.resize(size_t(eff_multipv));
    };

    auto emit_lines = [&](const std::vector<PvLine>& lines, uint64_t node_count) {
        if (!verbose || lines.empty()) return;
        const double elapsed_ms = double(now_ns() - start_ns) / 1e6;
        for (size_t idx = 0; idx < lines.size(); ++idx) {
            const PvLine& ln = lines[idx];
            const char* bs = ln.inexact_lower ? " lowerbound" : (ln.inexact_upper ? " upperbound" : "");
            std::vector<Move> pv_out = ln.pv;
            if (pv_out.empty() && ln.move != 0) pv_out.push_back(ln.move);
            print_uci_info(std::max(1, ln.depth), ln.uci_score, bs, node_count, elapsed_ms,
                           *ctx.tt, ctx.tt_generation, pv_out, int(idx) + 1);
        }
    };

    for (int current_depth = 1; current_depth <= max_depth; ++current_depth) {
        if (stopped(ctx)) break;

        std::vector<PvLine> cur_lines;
        cur_lines.reserve(size_t(eff_multipv));
        ctx.root_excluded_count = 0;
        bool depth_aborted = false;

        for (int pv_idx = 0; pv_idx < eff_multipv; ++pv_idx) {
            if (stopped(ctx)) {
                depth_aborted = true;
                break;
            }

            ctx.nodes_searched = 0;
            ctx.main_committed_nodes = total_nodes;
            if (limits.nodes_limit > 0) {
                const bool have_any = !committed_lines.empty() || !cur_lines.empty() || last_completed_depth > 0;
                if (helpers_started) {
                    if (total_nodes + helper_nodes_now() >= limits.nodes_limit && have_any) {
                        ctx.stop_flag->store(true, std::memory_order_relaxed);
                        depth_aborted = true;
                        break;
                    }
                    ctx.node_limit = limits.nodes_limit;
                } else {
                    const int64_t rem = int64_t(limits.nodes_limit) - int64_t(total_nodes);
                    if (rem <= 0 && have_any) {
                        ctx.stop_flag->store(true, std::memory_order_relaxed);
                        depth_aborted = true;
                        break;
                    }
                    ctx.node_limit = uint64_t(std::max<int64_t>(1, rem));
                }
            } else {
                ctx.node_limit = 0;
            }

            const PvLine* hint = nullptr;
            for (const auto& pl : committed_lines) {
                if (!ctx.is_root_excluded(pl.move)) {
                    hint = &pl;
                    break;
                }
            }
            if (hint != nullptr) {
                const int lpv_len = std::min(int(hint->pv.size()), MAX_PLY);
                for (int k = 0; k < lpv_len; ++k) ctx.last_iteration_pv[k] = hint->pv[k];
                ctx.last_iteration_pv_len = lpv_len;
            } else {
                ctx.last_iteration_pv_len = 0;
            }

            int32_t alpha = -gen::INFINITY_SCORE, beta = gen::INFINITY_SCORE;
            int32_t delta = gen::ASPIRATION_WINDOW_MIN;
            if (current_depth > 1 && hint != nullptr) {
                const MoveAspState& st = find_or_add_asp(asp_table, hint->move);
                const int32_t center_score = st.has_avg ? st.avg_score : hint->score;
                delta = std::max(gen::ASPIRATION_WINDOW_MIN,
                                 gen::ASPIRATION_WINDOW_BASE + std::abs(center_score) / gen::ASPIRATION_WINDOW_SCALE_DIV);
                alpha = std::max(-gen::INFINITY_SCORE, center_score - delta);
                beta = std::min(gen::INFINITY_SCORE, center_score + delta);
            }

            int failed_high_cnt = 0;
            int32_t score = 0;
            int64_t last_step_nodes = 0;
            bool pv_cand_valid = false, pv_cand_il = false, pv_cand_iu = false;
            Move pv_cand_move = 0;
            int32_t pv_cand_score = -gen::INFINITY_SCORE, pv_cand_uci_score = -gen::INFINITY_SCORE;
            std::vector<Move> pv_cand_pv;

            while (true) {
                if (stopped(ctx)) {
                    depth_aborted = true;
                    break;
                }
                ctx.search_stack[0].reduction = 0;
                const NodeResult res = search_node<SMP>(pos, std::max(1, current_depth - failed_high_cnt),
                                                        alpha, beta, ctx, 0, 0, true, false, ctx.moves_stack.get());
                score = res.score;
                last_step_nodes = int64_t(res.nodes) + int64_t(res.q_nodes);
                total_search_nodes += res.nodes;
                total_q_nodes += res.q_nodes;
                total_tt_hits += res.tt_hits;
                const bool iter_stopped = stopped(ctx);

                if (res.best_move != 0 && !ctx.is_root_excluded(res.best_move)) {
                    pv_cand_valid = true;
                    pv_cand_move = res.best_move;
                    pv_cand_score = score;
                    if (score >= beta) { pv_cand_il = true; pv_cand_iu = false; pv_cand_uci_score = beta; }
                    else if (score <= alpha) { pv_cand_il = false; pv_cand_iu = true; pv_cand_uci_score = alpha; }
                    else { pv_cand_il = false; pv_cand_iu = false; pv_cand_uci_score = score; }
                    pv_cand_pv.clear();
                    for (int k = 0; k < MAX_PLY && ctx.pv_table[0][k] != 0; ++k)
                        pv_cand_pv.push_back(ctx.pv_table[0][k]);
                    if (pv_cand_pv.empty()) pv_cand_pv.push_back(pv_cand_move);
                }

                if (iter_stopped) {
                    depth_aborted = true;
                    break;
                }
                if (score <= alpha) {
                    beta = alpha;
                    alpha = std::max(-gen::INFINITY_SCORE, score - delta);
                    failed_high_cnt = 0;
                    delta = std::min(2 * gen::INFINITY_SCORE,
                                     delta + std::max(1, int32_t((int64_t(gen::ASPIRATION_WINDOW_GROW_NUM) * delta) / 128)));
                } else if (score >= beta) {
                    alpha = std::max(beta - delta, alpha);
                    beta = std::min(gen::INFINITY_SCORE, score + delta);
                    ++failed_high_cnt;
                    delta = std::min(2 * gen::INFINITY_SCORE,
                                     delta + std::max(1, int32_t((int64_t(gen::ASPIRATION_WINDOW_GROW_NUM) * delta) / 128)));
                } else {
                    break;
                }
            }

            total_nodes += ctx.nodes_searched;
            ctx.nodes_searched = 0;
            ctx.main_committed_nodes = total_nodes;
            ctx.published_nodes.store(total_nodes, std::memory_order_relaxed);

            if (depth_aborted) {
                if (current_depth == 1 && cur_lines.empty() && pv_cand_valid) {
                    const bool ab_loss = pv_cand_score <= -gen::VALUE_KNOWN_WIN && !pv_cand_il && !pv_cand_iu;
                    cur_lines.push_back(PvLine{pv_cand_move, pv_cand_score, pv_cand_uci_score, current_depth,
                                               pv_cand_pv, pv_cand_il || ab_loss, pv_cand_iu});
                }
                break;
            }

            if (!pv_cand_valid || pv_cand_move == 0) {
                for (int k = 0; k < n_legal; ++k) {
                    if (!ctx.is_root_excluded(root_legal[k])) {
                        pv_cand_move = root_legal[k];
                        pv_cand_score = pv_cand_uci_score = score;
                        pv_cand_pv = {pv_cand_move};
                        pv_cand_valid = true;
                        break;
                    }
                }
            }

            if (pv_cand_valid && pv_cand_move != 0) {
                MoveAspState& st = find_or_add_asp(asp_table, pv_cand_move);
                update_aspiration_average_score(pv_cand_score, st.avg_score, st.avg_effort, st.has_avg, last_step_nodes);
                cur_lines.push_back(PvLine{pv_cand_move, pv_cand_score, pv_cand_uci_score, current_depth,
                                           pv_cand_pv, false, false});
                ctx.root_excluded_moves[ctx.root_excluded_count++] = pv_cand_move;
            }
        }

        ctx.root_excluded_count = 0;
        const uint64_t hn_now = helper_nodes_now();

        if (!depth_aborted) {
            std::stable_sort(cur_lines.begin(), cur_lines.end(),
                             [](const PvLine& a, const PvLine& b) { return a.score > b.score; });
            apply_forgotten_mate(cur_lines, current_depth, false);
            if (!cur_lines.empty()) {
                const bool lost_mate = last_best_valid && std::abs(last_best_score) >= gen::MATE_IN_MAX_PLY &&
                                       (std::abs(cur_lines[0].score) < std::abs(last_best_score) ||
                                        cur_lines[0].inexact_lower || cur_lines[0].inexact_upper);
                if (!lost_mate) {
                    last_best_valid = true;
                    last_best_move = cur_lines[0].move;
                    last_best_score = cur_lines[0].score;
                    last_best_depth = current_depth;
                    last_best_pv = cur_lines[0].pv;
                }
            }
            committed_lines = cur_lines;
            last_completed_depth = current_depth;
            emit_lines(committed_lines, total_nodes + hn_now);
        } else {
            if (!cur_lines.empty()) {
                std::stable_sort(cur_lines.begin(), cur_lines.end(),
                                 [](const PvLine& a, const PvLine& b) { return a.score > b.score; });
                apply_forgotten_mate(cur_lines, current_depth, true);
                std::vector<PvLine> merged = cur_lines;
                for (const auto& prev_ln : committed_lines) {
                    if (int(merged.size()) >= eff_multipv) break;
                    bool dup = false;
                    for (const auto& ml : merged)
                        if (ml.move == prev_ln.move) { dup = true; break; }
                    if (!dup) merged.push_back(prev_ln);
                }
                committed_lines = std::move(merged);
                emit_lines(committed_lines, total_nodes + hn_now);
            }
            break;
        }

        if (limits.nodes_limit > 0 && (total_nodes + hn_now) >= limits.nodes_limit) {
            ctx.stop_flag->store(true, std::memory_order_relaxed);
            break;
        }
        if (limits.maximum_time_ms > 0) {
            const double elapsed_ms = double(now_ns() - start_ns) / 1e6;
            const bool is_fixed_mt = limits.optimum_time_ms <= 0 || limits.optimum_time_ms >= limits.maximum_time_ms;
            if (limits.optimum_time_ms > 0 && elapsed_ms > limits.optimum_time_ms) break;
            if (!is_fixed_mt && elapsed_ms * 2.0 > limits.maximum_time_ms) break;
            if (elapsed_ms >= limits.maximum_time_ms) break;
        }

        if (!helpers_started && active_helper_count > 0 && current_depth < max_depth && !stopped(ctx)) {
            helpers_started = true;
            start_helpers(max_depth, ctx.end_time_ns, limits.nodes_limit);
        }
    }

    ctx.stop_flag->store(true, std::memory_order_relaxed);
    std::vector<HelperOutcome> helper_outcomes;
    if (helpers_started) helper_outcomes = wait_helpers();

    ctx.root_excluded_count = 0;
    ctx.node_limit = 0;
    ctx.use_time_limit = false;
    ctx.helper_published_count = 0;

    for (const auto& ho : helper_outcomes) {
        total_search_nodes += ho.search_nodes;
        total_q_nodes += ho.q_nodes;
        total_tt_hits += ho.tt_hits;
    }

    if (committed_lines.empty()) {
        Move fallback_mv = root_legal[0];
        committed_lines.push_back(PvLine{fallback_mv, 0, 0, std::max(1, last_completed_depth), {fallback_mv}, false, false});
        emit_lines(committed_lines, total_search_nodes + total_q_nodes);
    }

    const PvLine& best_ln = committed_lines[0];
    Move final_bm = best_ln.move;
    bool legal_ok = false;
    for (int k = 0; k < n_legal; ++k)
        if (root_legal[k] == final_bm) { legal_ok = true; break; }
    if (!legal_ok) final_bm = root_legal[0];

    std::vector<Move> final_pv = best_ln.pv;
    if (final_pv.empty() && final_bm != 0) final_pv.push_back(final_bm);

    return {final_bm, best_ln.score, total_search_nodes, total_q_nodes, total_tt_hits,
            std::max(last_completed_depth, best_ln.depth), final_pv, std::move(committed_lines)};
}

template <bool SMP>
SearchResult run_main_search(Position& pos, const SearchLimits& limits, SearchContext& ctx,
                             const std::vector<uint64_t>& game_history, uint8_t tt_gen,
                             bool verbose, const std::function<void(int, int64_t, uint64_t)>& start_helpers,
                             const std::function<std::vector<HelperOutcome>()>& wait_helpers,
                             int active_helper_count) {
    if (limits.multi_pv > 1) {
        return run_main_search_multipv<SMP>(pos, limits, ctx, game_history, tt_gen, verbose,
                                            start_helpers, wait_helpers, active_helper_count);
    }
    const int64_t start_ns = now_ns();
    ctx.age_histories();
    ctx.root_excluded_count = 0;

    const int gh_count = int(game_history.size());
    const int limit_gh = std::min(gh_count, 1024);
    const int gh_off = gh_count - limit_gh;
    for (int i = 0; i < limit_gh; ++i) ctx.game_history[i] = game_history[gh_off + i];
    ctx.game_history_count = limit_gh;
    ctx.tt_generation = tt_gen;

    ctx.use_time_limit = limits.maximum_time_ms > 0;
    ctx.end_time_ns = ctx.use_time_limit ? (start_ns + int64_t(limits.maximum_time_ms) * 1000000LL) : 0;
    ctx.stop_flag->store(false, std::memory_order_relaxed);
    ctx.last_iteration_pv_len = 0;
    ctx.nmp_min_ply = 0;
    ctx.main_committed_nodes = 0;
    ctx.published_nodes.store(0, std::memory_order_relaxed);
    ctx.helper_published_count = 0;
    for (auto& e : ctx.search_stack) {
        e.move = 0;
        e.piece = -1;
    }
    if (ctx.nnue_active()) ctx.nnue_state->init_root(pos);

    uint64_t total_nodes = 0, total_search_nodes = 0, total_q_nodes = 0, total_tt_hits = 0;
    int32_t last_score = 0, average_score = 0, cand_score = -gen::INFINITY_SCORE, cand_uci_score = -gen::INFINITY_SCORE;
    int32_t last_best_score = -gen::INFINITY_SCORE;
    int64_t avg_effort = 0;
    int last_completed_depth = 0, cand_depth = 0, last_best_depth = 0;
    Move cand_move = 0, last_best_move = 0, best_move_from_last_depth = 0;
    bool has_average_score = false, cand_valid = false, cand_il = false, cand_iu = false, last_best_valid = false, uci_pv_sent = false;
    bool helpers_started = false;
    std::vector<Move> cand_pv, last_best_pv;

    const int max_depth = std::min(limits.max_depth, MAX_PLY - 1);

    auto helper_nodes_now = [&]() -> uint64_t {
        if (!helpers_started) return 0;
        uint64_t s = 0;
        for (int i = 0; i < ctx.helper_published_count; ++i)
            s += ctx.helper_published[i]->load(std::memory_order_relaxed);
        return s;
    };

    for (int current_depth = 1; current_depth <= max_depth; ++current_depth) {
        if (stopped(ctx)) break;
        uci_pv_sent = false;

        int32_t alpha = -gen::INFINITY_SCORE, beta = gen::INFINITY_SCORE;
        int32_t delta = gen::ASPIRATION_WINDOW_MIN;
        if (current_depth > 1) {
            const int32_t center_score = has_average_score ? average_score : last_score;
            delta = std::max(gen::ASPIRATION_WINDOW_MIN,
                             gen::ASPIRATION_WINDOW_BASE + std::abs(center_score) / gen::ASPIRATION_WINDOW_SCALE_DIV);
            alpha = std::max(-gen::INFINITY_SCORE, center_score - delta);
            beta = std::min(gen::INFINITY_SCORE, center_score + delta);
        }

        ctx.nodes_searched = 0;
        ctx.main_committed_nodes = total_nodes;
        if (limits.nodes_limit > 0) {
            if (helpers_started) {
                if (total_nodes + helper_nodes_now() >= limits.nodes_limit && (cand_valid || last_completed_depth > 0)) {
                    ctx.stop_flag->store(true, std::memory_order_relaxed);
                    break;
                }
                ctx.node_limit = limits.nodes_limit;
            } else {
                const int64_t rem = int64_t(limits.nodes_limit) - int64_t(total_nodes);
                if (rem <= 0 && (cand_valid || last_completed_depth > 0)) {
                    ctx.stop_flag->store(true, std::memory_order_relaxed);
                    break;
                }
                ctx.node_limit = uint64_t(std::max<int64_t>(1, rem));
            }
        } else {
            ctx.node_limit = 0;
        }

        int failed_high_cnt = 0;
        int32_t score = 0;
        int64_t last_step_nodes = 0;
        bool stopped_in_iter = false;
        while (true) {
            if (stopped(ctx)) {
                stopped_in_iter = true;
                break;
            }
            ctx.search_stack[0].reduction = 0;
            const NodeResult res = search_node<SMP>(pos, std::max(1, current_depth - failed_high_cnt),
                                                       alpha, beta, ctx, 0, 0, true, false, ctx.moves_stack.get());
            score = res.score;
            last_step_nodes = int64_t(res.nodes) + int64_t(res.q_nodes);
            total_search_nodes += res.nodes;
            total_q_nodes += res.q_nodes;
            total_tt_hits += res.tt_hits;
            const bool iter_stopped = stopped(ctx);

            if (res.best_move != 0) {
                cand_valid = true;
                cand_move = res.best_move;
                cand_score = score;
                cand_depth = current_depth;
                if (score >= beta) { cand_il = true; cand_iu = false; cand_uci_score = beta; }
                else if (score <= alpha) { cand_il = false; cand_iu = true; cand_uci_score = alpha; }
                else { cand_il = false; cand_iu = false; cand_uci_score = score; }
                cand_pv.clear();
                for (int i = 0; i < MAX_PLY && ctx.pv_table[0][i] != 0; ++i)
                    cand_pv.push_back(ctx.pv_table[0][i]);
                if (cand_pv.empty()) cand_pv.push_back(res.best_move);
            } else if (!iter_stopped) {
                cand_valid = false;
                cand_move = 0;
                cand_score = cand_uci_score = score;
                cand_depth = current_depth;
                cand_il = cand_iu = false;
                cand_pv.clear();
            }

            if (iter_stopped) {
                stopped_in_iter = true;
                break;
            }
            if (score <= alpha) {
                beta = alpha;
                alpha = std::max(-gen::INFINITY_SCORE, score - delta);
                failed_high_cnt = 0;
                delta = std::min(2 * gen::INFINITY_SCORE,
                                 delta + std::max(1, int32_t((int64_t(gen::ASPIRATION_WINDOW_GROW_NUM) * delta) / 128)));
            } else if (score >= beta) {
                alpha = std::max(beta - delta, alpha);
                beta = std::min(gen::INFINITY_SCORE, score + delta);
                ++failed_high_cnt;
                delta = std::min(2 * gen::INFINITY_SCORE,
                                 delta + std::max(1, int32_t((int64_t(gen::ASPIRATION_WINDOW_GROW_NUM) * delta) / 128)));
            } else {
                break;
            }
        }

        total_nodes += ctx.nodes_searched;
        ctx.main_committed_nodes = total_nodes;
        ctx.published_nodes.store(total_nodes, std::memory_order_relaxed);
        const uint64_t hn_now = helper_nodes_now();

        if (!stopped_in_iter && cand_move == 0) {
            uint8_t tf = TT_FLAG_NONE;
            Move tbm = 0;
            ctx.tt->probe_best_move(get_tt_key(pos.key, pos.halfmove), tf, tbm);
            if (tf != TT_FLAG_NONE && tbm != 0) {
                cand_move = tbm;
                cand_valid = true;
                cand_pv = {tbm};
            } else if (ctx.pv_table[0][0] != 0) {
                cand_move = ctx.pv_table[0][0];
                cand_valid = true;
                cand_pv = {cand_move};
            }
        }

        const bool forgotten_mate = last_best_valid && std::abs(last_best_score) >= gen::MATE_IN_MAX_PLY &&
                                    (!cand_valid || std::abs(cand_score) < std::abs(last_best_score) || cand_il || cand_iu);
        if (!stopped_in_iter && cand_valid && !forgotten_mate) {
            last_best_valid = true;
            last_best_move = cand_move;
            last_best_score = cand_score;
            last_best_depth = current_depth;
            last_best_pv = cand_pv;
        }
        const bool aborted_loss = stopped_in_iter && cand_valid && cand_score <= -gen::VALUE_KNOWN_WIN && !cand_il && !cand_iu;
        bool rolled_back = false;
        if (aborted_loss || (cand_valid && forgotten_mate)) {
            if (last_best_valid) {
                cand_move = last_best_move;
                cand_score = cand_uci_score = last_best_score;
                cand_depth = stopped_in_iter ? last_best_depth : current_depth;
                cand_il = cand_iu = false;
                cand_pv = last_best_pv;
                rolled_back = true;
            } else if (aborted_loss) {
                cand_il = true;
            }
        }
        if (rolled_back) {
            uci_pv_sent = false;
        }
        if (stopped_in_iter) break;

        last_completed_depth = current_depth;
        last_score = cand_valid ? cand_score : score;
        update_aspiration_average_score(last_score, average_score, avg_effort, has_average_score, last_step_nodes);
        best_move_from_last_depth = cand_move;
        const int lpv_len = std::min(int(cand_pv.size()), MAX_PLY);
        for (int i = 0; i < lpv_len; ++i) ctx.last_iteration_pv[i] = cand_pv[i];
        ctx.last_iteration_pv_len = lpv_len;

        const double elapsed_ms = double(now_ns() - start_ns) / 1e6;
        if (verbose) {
            print_uci_info(current_depth, cand_valid ? cand_uci_score : score, "",
                           total_nodes + hn_now, elapsed_ms, *ctx.tt, ctx.tt_generation, cand_pv);
            uci_pv_sent = true;
        }
        if (limits.nodes_limit > 0 && (total_nodes + hn_now) >= limits.nodes_limit) {
            ctx.stop_flag->store(true, std::memory_order_relaxed);
            break;
        }
        if (limits.maximum_time_ms > 0) {
            const bool is_fixed_mt = limits.optimum_time_ms <= 0 || limits.optimum_time_ms >= limits.maximum_time_ms;
            if (limits.optimum_time_ms > 0 && elapsed_ms > limits.optimum_time_ms) break;
            if (!is_fixed_mt && elapsed_ms * 2.0 > limits.maximum_time_ms) break;
            if (elapsed_ms >= limits.maximum_time_ms) break;
        }

        if (!helpers_started && active_helper_count > 0 && current_depth < max_depth && !stopped(ctx)) {
            helpers_started = true;
            start_helpers(max_depth, ctx.end_time_ns, limits.nodes_limit);
        }
    }

    ctx.stop_flag->store(true, std::memory_order_relaxed);
    std::vector<HelperOutcome> helper_outcomes;
    if (helpers_started) helper_outcomes = wait_helpers();

    ctx.node_limit = 0;
    ctx.use_time_limit = false;
    ctx.helper_published_count = 0;

    for (const auto& ho : helper_outcomes) {
        total_search_nodes += ho.search_nodes;
        total_q_nodes += ho.q_nodes;
        total_tt_hits += ho.tt_hits;
    }

    RootThreadResult t0_res;
    t0_res.thread_id = 0;
    t0_res.move = cand_valid ? cand_move : 0;
    t0_res.score = cand_valid ? cand_score : -gen::INFINITY_SCORE;
    t0_res.uci_score = cand_valid ? cand_uci_score : -gen::INFINITY_SCORE;
    t0_res.depth = cand_valid ? cand_depth : last_completed_depth;
    t0_res.pv = cand_valid ? cand_pv : std::vector<Move>{};
    t0_res.inexact_lower = cand_valid && cand_il;
    t0_res.inexact_upper = cand_valid && cand_iu;

    const bool is_fixed_depth = limits.max_depth < MAX_PLY && limits.maximum_time_ms <= 0 &&
                                limits.optimum_time_ms <= 0 && limits.nodes_limit == 0;

    RootThreadResult best_res = t0_res;
    if (!helper_outcomes.empty() && !(is_fixed_depth && t0_res.is_valid())) {
        std::vector<RootThreadResult> all;
        all.reserve(1 + helper_outcomes.size());
        all.push_back(t0_res);
        for (const auto& ho : helper_outcomes) all.push_back(ho.result);
        const int best_idx = select_best_thread_index(all);
        if (best_idx >= 0) best_res = all[best_idx];
    }

    Move final_bm = best_res.is_valid() ? best_res.move : best_move_from_last_depth;
    int32_t final_sc = best_res.is_valid() ? best_res.score : (cand_depth > 0 ? cand_score : last_score);
    int final_depth = best_res.is_valid() ? best_res.depth : last_completed_depth;
    std::vector<Move> final_pv = best_res.is_valid() ? best_res.pv : cand_pv;
    if (final_pv.empty() && final_bm != 0) final_pv.push_back(final_bm);

    if (verbose && final_bm != 0 && (best_res.thread_id != 0 || !uci_pv_sent)) {
        const char* bs = best_res.inexact_lower ? " lowerbound" : (best_res.inexact_upper ? " upperbound" : "");
        const double elapsed_ms = double(now_ns() - start_ns) / 1e6;
        print_uci_info(std::max(1, final_depth), best_res.is_valid() ? best_res.uci_score : final_sc, bs,
                       total_search_nodes + total_q_nodes, elapsed_ms, *ctx.tt, ctx.tt_generation, final_pv);
    }

    if (limits.max_depth >= 1) {
        Move legal[MAX_MOVES];
        const int n = generate_legal(pos, legal);
        if (n > 0) {
            bool found = false;
            for (int i = 0; i < n; ++i)
                if (legal[i] == final_bm) { found = true; break; }
            if (!found) final_bm = legal[0];
        }
    }
    return {final_bm, final_sc, total_search_nodes, total_q_nodes, total_tt_hits, final_depth, final_pv, {}};
}

}  // namespace

SearchResult iterative_deepening_search(Position& pos, const SearchLimits& limits, SearchContext& ctx,
                                        const std::vector<uint64_t>& game_history, uint8_t tt_gen,
                                        bool verbose) {
    const bool tt_smp = ctx.tt ? ctx.tt->is_mt_dirty() : true;
    auto no_start = [](int, int64_t, uint64_t) {};
    auto no_wait = []() { return std::vector<HelperOutcome>{}; };
    if (tt_smp)
        return run_main_search<true>(pos, limits, ctx, game_history, tt_gen, verbose, no_start, no_wait, 0);
    return run_main_search<false>(pos, limits, ctx, game_history, tt_gen, verbose, no_start, no_wait, 0);
}

SearchResult SearchPool::search(Position& pos, const SearchLimits& limits,
                                const std::vector<uint64_t>& game_history, uint8_t tt_gen,
                                bool verbose) {
    const int active_helpers = (num_threads_ > 1 && limits.max_depth >= 2) ? int(workers_.size()) : 0;
    if (active_helpers > 0) tt_.mark_mt_dirty();
    auto start_helpers = [&](int max_depth, int64_t end_time_ns, uint64_t node_limit) {
        main_ctx_->helper_published_count = active_helpers;
        for (int i = 0; i < active_helpers; ++i) {
            main_ctx_->helper_published[i] = &workers_[i]->ctx->published_nodes;
            workers_[i]->submit(pos, max_depth, i + 1, game_history, tt_gen,
                                limits.maximum_time_ms > 0, end_time_ns, node_limit,
                                std::max(1, limits.multi_pv));
        }
    };
    auto wait_helpers = [&]() {
        std::vector<HelperOutcome> out;
        out.reserve(size_t(active_helpers));
        for (int i = 0; i < active_helpers; ++i) out.push_back(workers_[i]->wait());
        return out;
    };
    if (active_helpers > 0 || tt_.is_mt_dirty())
        return run_main_search<true>(pos, limits, *main_ctx_, game_history, tt_gen, verbose,
                                     start_helpers, wait_helpers, active_helpers);
    return run_main_search<false>(pos, limits, *main_ctx_, game_history, tt_gen, verbose,
                                  start_helpers, wait_helpers, active_helpers);
}
