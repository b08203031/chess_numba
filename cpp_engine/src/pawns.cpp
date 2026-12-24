#include "pawns.h"

#include <algorithm>
#include <cstdlib>

#include "bitboard.h"
#include "eval_weights.h"
#include "tables_generated.h"

uint8_t MANHATTAN_DIST[64][64];
uint8_t CHEBYSHEV_DIST[64][64];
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

template <int COLOR>
inline void evaluate_shelter(const Position& pos, int king_sq, const int32_t* ew, int32_t& mg_out,
                             int32_t& eg_out) {
    int32_t mg = ew[EW_SHELTER_BASE_MG];
    int32_t eg = ew[EW_SHELTER_BASE_EG];
    const int32_t blocked_mg = ew[EW_BLOCKED_STORM];
    const int32_t blocked_eg = ew[EW_BLOCKED_STORM_EG];
    const Bitboard rank_mask =
        (COLOR == 0 ? WHITE_FORWARD_RANKS[king_sq] : BLACK_FORWARD_RANKS[king_sq]) | RANK_MASKS[king_sq >> 3];
    const Bitboard friendly_pawns = pos.pieces[COLOR == 0 ? 0 : 6] & rank_mask;
    const Bitboard enemy_pawns = pos.pieces[COLOR == 0 ? 6 : 0] & rank_mask;
    const int center_file = std::max(1, std::min(6, king_sq & 7));

    for (int f = center_file - 1; f <= center_file + 1; ++f) {
        const Bitboard fm = FILE_MASKS[f];
        const Bitboard ours = friendly_pawns & fm;
        const Bitboard theirs = enemy_pawns & fm;
        int our_rank = 0;
        if (ours) {
            if constexpr (COLOR == 0) our_rank = lsb(ours) >> 3;
            else our_rank = 7 - (msb(ours) >> 3);
        }
        int their_rank = 0;
        if (theirs) {
            if constexpr (COLOR == 0) their_rank = lsb(theirs) >> 3;
            else their_rank = 7 - (msb(theirs) >> 3);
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

template <int COLOR>
inline void evaluate_side_shield(const Position& pos, int king_sq, uint32_t cr, int ks_flag, int qs_flag,
                                 int ks_sq, int qs_sq, const int32_t* ew, int32_t& mg_out, int32_t& eg_out) {
    evaluate_shelter<COLOR>(pos, king_sq, ew, mg_out, eg_out);
    if (cr & uint32_t(ks_flag)) {
        int32_t mg = 0, eg = 0;
        evaluate_shelter<COLOR>(pos, ks_sq, ew, mg, eg);
        if (mg > mg_out) {
            mg_out = mg;
            eg_out = eg;
        }
    }
    if (cr & uint32_t(qs_flag)) {
        int32_t mg = 0, eg = 0;
        evaluate_shelter<COLOR>(pos, qs_sq, ew, mg, eg);
        if (mg > mg_out) {
            mg_out = mg;
            eg_out = eg;
        }
    }
}

template <bool IS_W>
inline void evaluate_side_pawns(Bitboard friendly_pawns, Bitboard enemy_pawns, Bitboard enemy_double_attacks,
                                int32_t& mg_score, int32_t& eg_score,
                                Bitboard& passed, Bitboard& attacks_span) {
    mg_score = 0;
    eg_score = 0;
    passed = 0;
    attacks_span = 0;
    constexpr int ENEMY_SIDE = IS_W ? 1 : 0;

    for (Bitboard temp = friendly_pawns; temp; temp &= temp - 1) {
        const int sq = lsb(temp);
        const int rank = sq >> 3, file_idx = sq & 7;
        const int rel_rank = IS_W ? rank : (7 - rank);
        const int fwd_sq = IS_W ? (sq + 8) : (sq - 8);
        const int back_sq = IS_W ? (sq - 8) : (sq + 8);

        const Bitboard lever = enemy_pawns & PAWN_ATTACKS[ENEMY_SIDE][sq];
        const Bitboard lever_push = enemy_pawns & PAWN_ATTACKS[ENEMY_SIDE][fwd_sq];
        const Bitboard blocked = enemy_pawns & sq_bb(fwd_sq);
        const Bitboard phalanx = friendly_pawns & PHALANX_MASK[sq];
        const Bitboard support = friendly_pawns & (IS_W ? WHITE_SUPPORT_MASK[sq] : BLACK_SUPPORT_MASK[sq]);
        const bool doubled = (friendly_pawns & sq_bb(back_sq)) != 0;
        const Bitboard bwd_mask = IS_W ? WHITE_BWD_MASK[sq] : BLACK_BWD_MASK[sq];
        const bool backward = !(friendly_pawns & bwd_mask) && (lever_push | blocked);

        if (!backward && !blocked) {
            const Bitboard fwd_ranks = IS_W ? WHITE_FORWARD_RANKS[sq] : BLACK_FORWARD_RANKS[sq];
            attacks_span |= fwd_ranks & ADJACENT_FILES[file_idx];
        }

        const Bitboard fwd_file = IS_W ? WHITE_FORWARD_FILE[sq] : BLACK_FORWARD_FILE[sq];
        const bool opposed = (enemy_pawns & fwd_file) != 0;
        const Bitboard passed_mask = IS_W ? WHITE_PASSED_MASKS[sq] : BLACK_PASSED_MASKS[sq];
        const Bitboard stoppers = enemy_pawns & passed_mask;
        const bool cond_a = (stoppers ^ lever) == 0;
        const bool cond_b = ((stoppers ^ lever_push) == 0) && (popcount(phalanx) >= popcount(lever_push));
        bool cond_c = false;
        if (stoppers == blocked && rel_rank >= 4) {
            const Bitboard shifted_sup = IS_W ? (support << 8) : (support >> 8);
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
    evaluate_side_pawns<true>(wp, bp, b_datt, w_mg, w_eg, w_passed, w_proj);
    evaluate_side_pawns<false>(bp, wp, w_datt, b_mg, b_eg, b_passed, b_proj);

    PawnEvalResult res{};
    res.mg = w_mg - b_mg;
    res.eg = w_eg - b_eg;
    evaluate_side_shield<0>(pos, w_ksq, uint32_t(pos.castling), 1, 2, 6, 2, ew, res.w_sh_mg, res.w_sh_eg);
    evaluate_side_shield<1>(pos, b_ksq, uint32_t(pos.castling), 4, 8, 62, 58, ew, res.b_sh_mg, res.b_sh_eg);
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
            MANHATTAN_DIST[s1][s2] = uint8_t(dr + df);
            CHEBYSHEV_DIST[s1][s2] = uint8_t(std::max(dr, df));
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
    const uint32_t cr = uint32_t(pos.castling);
    const uint32_t meta = pack_pawn_meta(w_ksq, b_ksq, cr);
    if (e.key == pos.pawn_key && e.meta == meta) {
        return {e.mg, e.eg, e.w_shield_mg, e.w_shield_eg, e.b_shield_mg, e.b_shield_eg,
                e.w_passed, e.b_passed, e.w_attacks_span, e.b_attacks_span};
    }

    if (e.key == pos.pawn_key && e.meta != PAWN_META_INVALID) {
        int32_t w_mgs, w_egs, b_mgs, b_egs;
        if ((e.meta & 0x0300FFu) == (meta & 0x0300FFu)) {
            w_mgs = e.w_shield_mg;
            w_egs = e.w_shield_eg;
        } else {
            evaluate_side_shield<0>(pos, w_ksq, cr, 1, 2, 6, 2, ew, w_mgs, w_egs);
            e.w_shield_mg = int16_t(w_mgs);
            e.w_shield_eg = int16_t(w_egs);
        }
        if ((e.meta & 0x0CFF00u) == (meta & 0x0CFF00u)) {
            b_mgs = e.b_shield_mg;
            b_egs = e.b_shield_eg;
        } else {
            evaluate_side_shield<1>(pos, b_ksq, cr, 4, 8, 62, 58, ew, b_mgs, b_egs);
            e.b_shield_mg = int16_t(b_mgs);
            e.b_shield_eg = int16_t(b_egs);
        }
        e.meta = meta;
        return {e.mg, e.eg, w_mgs, w_egs, b_mgs, b_egs, e.w_passed, e.b_passed, e.w_attacks_span, e.b_attacks_span};
    }

    const PawnEvalResult res = evaluate_pawn_structure_core(pos, w_ksq, b_ksq, ew);
    e.key = pos.pawn_key;
    e.meta = meta;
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

    const int32_t bp_diff = (counts[2] >= 2 ? 1 : 0) - (counts[8] >= 2 ? 1 : 0);
    if (bp_diff != 0) {
        mg += bp_diff * (bp_mg + int32_t(floor_div_const<16>(openness * bp_smg)));
        eg += bp_diff * (bp_eg + int32_t(floor_div_const<16>(openness * bp_seg)));
    }
    const Bitboard wr = pos.pieces[3], br = pos.pieces[9];
    if (wr | br) {
        auto file_mask = [](Bitboard p) -> uint8_t {
            p |= p >> 32;
            p |= p >> 16;
            p |= p >> 8;
            return uint8_t(p);
        };
        const uint8_t wf = file_mask(wp);
        const uint8_t bf = file_mask(bp);
        const Bitboard open_bb = uint64_t(uint8_t(~(wf | bf))) * 0x0101010101010101ULL;
        const Bitboard w_semi_bb = uint64_t(uint8_t(~wf & bf)) * 0x0101010101010101ULL;
        const Bitboard b_semi_bb = uint64_t(uint8_t(~bf & wf)) * 0x0101010101010101ULL;
        const int32_t open_diff = popcount(wr & open_bb) - popcount(br & open_bb);
        const int32_t semi_diff = popcount(wr & w_semi_bb) - popcount(br & b_semi_bb);
        mg += open_diff * r_open_mg + semi_diff * r_semi_mg;
        eg += open_diff * r_open_eg + semi_diff * r_semi_eg;
    }
    mg_out = mg;
    eg_out = eg;
}
