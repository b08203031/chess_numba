#include "pawns.h"

#include <algorithm>
#include <cstdlib>

#include "bitboard.h"
#include "eval_weights.h"
#include "tables_generated.h"

int32_t MANHATTAN_DIST[64][64];
int32_t CHEBYSHEV_DIST[64][64];
Bitboard ADJACENT_FILES[8];
Bitboard WHITE_FORWARD_RANKS[64];
Bitboard BLACK_FORWARD_RANKS[64];
Bitboard WHITE_PASSED_MASKS[64];
Bitboard BLACK_PASSED_MASKS[64];
Bitboard WHITE_FORWARD_FILE[64];
Bitboard BLACK_FORWARD_FILE[64];
Bitboard PHALANX_MASK[64];
Bitboard WHITE_SUPPORT_MASK[64];
Bitboard BLACK_SUPPORT_MASK[64];
Bitboard WHITE_BWD_MASK[64];
Bitboard BLACK_BWD_MASK[64];

namespace {

void evaluate_shelter(const Position& pos, int king_sq, int color, const int32_t* ew, int32_t& mg_out,
                      int32_t& eg_out) {
    int32_t mg = ew[EW_SHELTER_BASE_MG];
    int32_t eg = ew[EW_SHELTER_BASE_EG];
    const int32_t blocked_mg = ew[EW_BLOCKED_STORM];
    const int32_t blocked_eg = ew[EW_BLOCKED_STORM_EG];
    const Bitboard rank_mask =
        (color == 0 ? WHITE_FORWARD_RANKS[king_sq] : BLACK_FORWARD_RANKS[king_sq]) | RANK_MASKS[king_sq >> 3];
    const Bitboard friendly_pawns = (color == 0 ? pos.pieces[0] : pos.pieces[6]) & rank_mask;
    const Bitboard enemy_pawns = (color == 0 ? pos.pieces[6] : pos.pieces[0]) & rank_mask;
    const int center_file = std::max(1, std::min(6, king_sq & 7));

    for (int f = center_file - 1; f <= center_file + 1; ++f) {
        const Bitboard fm = FILE_MASKS[f];
        const Bitboard ours = friendly_pawns & fm;
        const Bitboard theirs = enemy_pawns & fm;
        int our_rank = 0;
        if (ours) {
            const int sq = color == 0 ? lsb(ours) : msb(ours);
            our_rank = color == 0 ? (sq >> 3) : (7 - (sq >> 3));
        }
        int their_rank = 0;
        if (theirs) {
            const int sq = color == 0 ? lsb(theirs) : msb(theirs);
            their_rank = color == 0 ? (sq >> 3) : (7 - (sq >> 3));
        }
        const int d = f < 4 ? f : 7 - f;
        mg += gen::SHELTER_STRENGTH[d][our_rank];
        if (our_rank > 0 && our_rank == their_rank - 1) {
            if (their_rank == 2) {
                mg += blocked_mg;
                eg += blocked_eg;
            }
        } else {
            mg += gen::UNBLOCKED_STORM[d][their_rank];
        }
    }
    mg_out = mg;
    eg_out = eg;
}

inline void evaluate_side_shield(const Position& pos, int king_sq, int color, int cr, int ks_flag, int qs_flag,
                                 int ks_sq, int qs_sq, const int32_t* ew, int32_t& mg_out, int32_t& eg_out) {
    evaluate_shelter(pos, king_sq, color, ew, mg_out, eg_out);
    if (cr & ks_flag) {
        int32_t mg = 0, eg = 0;
        evaluate_shelter(pos, ks_sq, color, ew, mg, eg);
        if (mg > mg_out) {
            mg_out = mg;
            eg_out = eg;
        }
    }
    if (cr & qs_flag) {
        int32_t mg = 0, eg = 0;
        evaluate_shelter(pos, qs_sq, color, ew, mg, eg);
        if (mg > mg_out) {
            mg_out = mg;
            eg_out = eg;
        }
    }
}

void evaluate_side_pawns(Bitboard friendly_pawns, Bitboard enemy_pawns, Bitboard enemy_double_attacks,
                         bool is_white, int32_t& mg_score, int32_t& eg_score,
                         Bitboard& passed, Bitboard& attacks_span) {
    mg_score = 0;
    eg_score = 0;
    passed = 0;
    attacks_span = 0;
    const int enemy_side = is_white ? 1 : 0;

    for (Bitboard temp = friendly_pawns; temp; temp &= temp - 1) {
        const int sq = lsb(temp);
        const int rank = sq >> 3, file_idx = sq & 7;
        const int rel_rank = is_white ? rank : (7 - rank);
        const int fwd_sq = is_white ? (sq + 8) : (sq - 8);
        const int back_sq = is_white ? (sq - 8) : (sq + 8);

        const Bitboard lever = enemy_pawns & PAWN_ATTACKS[enemy_side][sq];
        const Bitboard lever_push = enemy_pawns & PAWN_ATTACKS[enemy_side][fwd_sq];
        const Bitboard blocked = enemy_pawns & sq_bb(fwd_sq);
        const Bitboard phalanx = friendly_pawns & PHALANX_MASK[sq];
        const Bitboard support = friendly_pawns & (is_white ? WHITE_SUPPORT_MASK[sq] : BLACK_SUPPORT_MASK[sq]);
        const bool doubled = (friendly_pawns & sq_bb(back_sq)) != 0;
        const Bitboard bwd_mask = is_white ? WHITE_BWD_MASK[sq] : BLACK_BWD_MASK[sq];
        const bool backward = !(friendly_pawns & bwd_mask) && (lever_push | blocked);

        if (!backward && !blocked) {
            const Bitboard fwd_ranks = is_white ? WHITE_FORWARD_RANKS[sq] : BLACK_FORWARD_RANKS[sq];
            attacks_span |= fwd_ranks & ADJACENT_FILES[file_idx];
        }

        const Bitboard fwd_file = is_white ? WHITE_FORWARD_FILE[sq] : BLACK_FORWARD_FILE[sq];
        const bool opposed = (enemy_pawns & fwd_file) != 0;
        const Bitboard passed_mask = is_white ? WHITE_PASSED_MASKS[sq] : BLACK_PASSED_MASKS[sq];
        const Bitboard stoppers = enemy_pawns & passed_mask;
        const bool cond_a = (stoppers ^ lever) == 0;
        const bool cond_b = ((stoppers ^ lever_push) == 0) && (popcount(phalanx) >= popcount(lever_push));
        bool cond_c = false;
        if (stoppers == blocked && rel_rank >= 4) {
            const Bitboard shifted_sup = is_white ? (support << 8) : (support >> 8);
            cond_c = (shifted_sup & ~(enemy_pawns | enemy_double_attacks)) != 0;
        }
        if (cond_a || cond_b || cond_c) passed |= sq_bb(sq);

        if (support || phalanx) {
            const int32_t mult = 2 + (phalanx ? 1 : 0) - (opposed ? 1 : 0);
            const int32_t sup_cnt = popcount(support);
            mg_score += gen::CONNECTED_BONUS[rel_rank] * mult + gen::CONNECTED_SUPPORT_WEIGHT * sup_cnt;
            const int32_t v_eg = gen::CONNECTED_BONUS_EG[rel_rank] * mult + gen::CONNECTED_SUPPORT_WEIGHT_EG * sup_cnt;
            eg_score += int32_t((int64_t(v_eg) * (rel_rank - 2)) / 4);
        } else if (!(friendly_pawns & ADJACENT_FILES[file_idx])) {
            mg_score += gen::ISOLATED_PAWN_PENALTY[0];
            eg_score += gen::ISOLATED_PAWN_PENALTY[1];
            if (!opposed) {
                mg_score += gen::WEAK_UNOPPOSED_PENALTY[0];
                eg_score += gen::WEAK_UNOPPOSED_PENALTY[1];
            }
        } else if (backward) {
            mg_score += gen::BACKWARD_PAWN_PENALTY[0];
            eg_score += gen::BACKWARD_PAWN_PENALTY[1];
            if (!opposed) {
                mg_score += gen::WEAK_UNOPPOSED_PENALTY[0];
                eg_score += gen::WEAK_UNOPPOSED_PENALTY[1];
            }
        }

        if (!support) {
            if (doubled) {
                mg_score += gen::DOUBLED_PAWN_PENALTY[0];
                eg_score += gen::DOUBLED_PAWN_PENALTY[1];
            }
            if (popcount(lever) > 1) {
                mg_score += gen::WEAK_LEVER_PENALTY[0];
                eg_score += gen::WEAK_LEVER_PENALTY[1];
            }
        }
    }
}

PawnEvalResult evaluate_pawn_structure_core(const Position& pos, int w_ksq, int b_ksq, const int32_t* ew) {
    const Bitboard wp = pos.pieces[0], bp = pos.pieces[6];
    const Bitboard w_att = ((wp & NOT_A_FILE) << 7) | ((wp & NOT_H_FILE) << 9);
    const Bitboard b_att = ((bp & NOT_H_FILE) >> 7) | ((bp & NOT_A_FILE) >> 9);
    const Bitboard w_datt = ((wp & NOT_A_FILE) << 7) & ((wp & NOT_H_FILE) << 9);
    const Bitboard b_datt = ((bp & NOT_A_FILE) >> 9) & ((bp & NOT_H_FILE) >> 7);

    int32_t w_mg = 0, w_eg = 0, b_mg = 0, b_eg = 0;
    Bitboard w_passed = 0, b_passed = 0, w_proj = 0, b_proj = 0;
    evaluate_side_pawns(wp, bp, b_datt, true, w_mg, w_eg, w_passed, w_proj);
    evaluate_side_pawns(bp, wp, w_datt, false, b_mg, b_eg, b_passed, b_proj);

    PawnEvalResult res{};
    res.mg = w_mg - b_mg;
    res.eg = w_eg - b_eg;
    evaluate_side_shield(pos, w_ksq, 0, pos.castling, 1, 2, 6, 2, ew, res.w_sh_mg, res.w_sh_eg);
    evaluate_side_shield(pos, b_ksq, 1, pos.castling, 4, 8, 62, 58, ew, res.b_sh_mg, res.b_sh_eg);
    res.w_passed = w_passed;
    res.b_passed = b_passed;
    res.w_span = w_att | w_proj;
    res.b_span = b_att | b_proj;
    return res;
}

}  // namespace

void pawns_init() {
    static bool done = false;
    if (done) return;
    done = true;

    for (int s1 = 0; s1 < 64; ++s1) {
        const int r1 = s1 >> 3, f1 = s1 & 7;
        for (int s2 = 0; s2 < 64; ++s2) {
            const int dr = std::abs(r1 - (s2 >> 3));
            const int df = std::abs(f1 - (s2 & 7));
            MANHATTAN_DIST[s1][s2] = dr + df;
            CHEBYSHEV_DIST[s1][s2] = std::max(dr, df);
        }
    }

    for (int f = 0; f < 8; ++f)
        ADJACENT_FILES[f] = (f > 0 ? FILE_MASKS[f - 1] : 0ULL) | (f < 7 ? FILE_MASKS[f + 1] : 0ULL);

    for (int sq = 0; sq < 64; ++sq) {
        const int r = sq >> 3, f = sq & 7;
        Bitboard wm = 0, bm = 0;
        for (int rr = r + 1; rr < 8; ++rr) wm |= RANK_MASKS[rr];
        for (int rr = 0; rr < r; ++rr) bm |= RANK_MASKS[rr];
        WHITE_FORWARD_RANKS[sq] = wm;
        BLACK_FORWARD_RANKS[sq] = bm;
        const Bitboard span_files = FILE_MASKS[f] | ADJACENT_FILES[f];
        WHITE_PASSED_MASKS[sq] = span_files & wm;
        BLACK_PASSED_MASKS[sq] = span_files & bm;
        WHITE_FORWARD_FILE[sq] = wm & FILE_MASKS[f];
        BLACK_FORWARD_FILE[sq] = bm & FILE_MASKS[f];
        PHALANX_MASK[sq] = ADJACENT_FILES[f] & RANK_MASKS[r];
        WHITE_SUPPORT_MASK[sq] = r > 0 ? (ADJACENT_FILES[f] & RANK_MASKS[r - 1]) : 0ULL;
        BLACK_SUPPORT_MASK[sq] = r < 7 ? (ADJACENT_FILES[f] & RANK_MASKS[r + 1]) : 0ULL;
    }
    for (int sq = 0; sq < 64; ++sq) {
        const int f = sq & 7;
        WHITE_BWD_MASK[sq] = sq < 56 ? (ADJACENT_FILES[f] & BLACK_FORWARD_RANKS[sq + 8]) : 0ULL;
        BLACK_BWD_MASK[sq] = sq >= 8 ? (ADJACENT_FILES[f] & WHITE_FORWARD_RANKS[sq - 8]) : 0ULL;
    }
}

PawnEvalResult evaluate_pawn_structure_kings(const Position& pos, int w_ksq, int b_ksq, PawnTable& pt,
                                             const int32_t* ew) {
    const uint64_t idx = pos.pawn_key & PAWN_TABLE_MASK;
    PawnEntry& e = pt.entries[idx];
    const uint8_t cr = uint8_t(pos.castling);
    if (e.key == pos.pawn_key && e.w_king_sq == w_ksq && e.b_king_sq == b_ksq && e.castling_rights == cr) {
        return {e.mg, e.eg, e.w_shield_mg, e.w_shield_eg, e.b_shield_mg, e.b_shield_eg,
                e.w_passed, e.b_passed, e.w_attacks_span, e.b_attacks_span};
    }

    if (e.key == pos.pawn_key && e.w_king_sq >= 0 && e.b_king_sq >= 0) {
        int32_t w_mgs, w_egs, b_mgs, b_egs;
        if (e.w_king_sq == w_ksq && (e.castling_rights & 3) == (cr & 3)) {
            w_mgs = e.w_shield_mg;
            w_egs = e.w_shield_eg;
        } else {
            evaluate_side_shield(pos, w_ksq, 0, cr, 1, 2, 6, 2, ew, w_mgs, w_egs);
            e.w_king_sq = int8_t(w_ksq);
            e.w_shield_mg = int16_t(w_mgs);
            e.w_shield_eg = int16_t(w_egs);
        }
        if (e.b_king_sq == b_ksq && (e.castling_rights & 12) == (cr & 12)) {
            b_mgs = e.b_shield_mg;
            b_egs = e.b_shield_eg;
        } else {
            evaluate_side_shield(pos, b_ksq, 1, cr, 4, 8, 62, 58, ew, b_mgs, b_egs);
            e.b_king_sq = int8_t(b_ksq);
            e.b_shield_mg = int16_t(b_mgs);
            e.b_shield_eg = int16_t(b_egs);
        }
        e.castling_rights = cr;
        return {e.mg, e.eg, w_mgs, w_egs, b_mgs, b_egs, e.w_passed, e.b_passed, e.w_attacks_span, e.b_attacks_span};
    }

    const PawnEvalResult res = evaluate_pawn_structure_core(pos, w_ksq, b_ksq, ew);
    e.key = pos.pawn_key;
    e.w_king_sq = int8_t(w_ksq);
    e.b_king_sq = int8_t(b_ksq);
    e.castling_rights = cr;
    e.mg = res.mg;
    e.eg = res.eg;
    e.w_shield_mg = int16_t(res.w_sh_mg);
    e.w_shield_eg = int16_t(res.w_sh_eg);
    e.b_shield_mg = int16_t(res.b_sh_mg);
    e.b_shield_eg = int16_t(res.b_sh_eg);
    e.w_passed = res.w_passed;
    e.b_passed = res.b_passed;
    e.w_attacks_span = res.w_span;
    e.b_attacks_span = res.b_span;
    return res;
}

void evaluate_piece_coordination(const Position& pos, const int32_t counts[12], const int32_t* ew,
                                 int32_t& mg_out, int32_t& eg_out) {
    int32_t mg = 0, eg = 0;
    const Bitboard wp = pos.pieces[0], bp = pos.pieces[6];
    const int64_t openness = 16 - (counts[0] + counts[6]);
    const int32_t bp_mg = ew[EW_BISHOP_PAIR_BONUS_MG], bp_eg = ew[EW_BISHOP_PAIR_BONUS_EG];
    const int32_t bp_smg = ew[EW_BISHOP_PAIR_PAWN_SCALE_MG], bp_seg = ew[EW_BISHOP_PAIR_PAWN_SCALE_EG];
    const int32_t r_open_mg = ew[EW_ROOK_ON_OPEN_MG], r_open_eg = ew[EW_ROOK_ON_OPEN_EG];
    const int32_t r_semi_mg = ew[EW_ROOK_ON_SEMI_OPEN_MG], r_semi_eg = ew[EW_ROOK_ON_SEMI_OPEN_EG];

    for (int side = 0; side < 2; ++side) {
        const bool is_w = (side == 0);
        const int32_t sign = is_w ? 1 : -1;
        const int32_t b_cnt = is_w ? counts[2] : counts[8];
        const Bitboard rooks = is_w ? pos.pieces[3] : pos.pieces[9];
        const Bitboard ours = is_w ? wp : bp;
        const Bitboard theirs = is_w ? bp : wp;
        if (b_cnt >= 2) {
            mg += sign * (bp_mg + int32_t(floor_div_const<16>(openness * bp_smg)));
            eg += sign * (bp_eg + int32_t(floor_div_const<16>(openness * bp_seg)));
        }
        for (Bitboard r_tmp = rooks; r_tmp; r_tmp &= r_tmp - 1) {
            const Bitboard fm = FILE_MASKS[lsb(r_tmp) & 7];
            if (!(ours & fm)) {
                if (!(theirs & fm)) {
                    mg += sign * r_open_mg;
                    eg += sign * r_open_eg;
                } else {
                    mg += sign * r_semi_mg;
                    eg += sign * r_semi_eg;
                }
            }
        }
    }
    mg_out = mg;
    eg_out = eg;
}
