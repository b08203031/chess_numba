// Original Classical HCE algorithmic evaluation upgrades (-DUSE_HCE_REDESIGN).
// Self-contained under cpp_engine/src/; default build (without -DUSE_HCE_REDESIGN)
// never includes this file and keeps 100% bit-exact parity with Python/Numba.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "bitboard.h"
#include "endgame.h"
#include "pawns.h"
#include "position.h"
#include "tables_generated.h"

namespace hce_redesign {

// Clean, validated original algorithmic features (pruned noisy/redundant candidates).
enum ExtraFeatureId : int {
    EF_UNSTOPPABLE_PASSER = 0,       // EG: Rule-of-square unstoppable passer when enemy_npm == 0
    EF_UNSTOPPABLE_SPEED = 1,        // EG: (7 - steps) race tiebreaker for unstoppable passers
    EF_PROTECTED_PASSER_NO_NPM = 2,  // EG: pawn-supported passed pawn when enemy_npm == 0
    EF_ROOK_BEHIND_PASSER_OWN = 3,   // MG+EG: Tarrasch rook behind own passed pawn (even blocked)
    EF_ROOK_BEHIND_PASSER_ENEMY = 4, // MG+EG: enemy rook behind own passed pawn (even blocked)
    EF_PASSER_BLOCKED_MINOR = 5,     // EG: passed pawn directly blocked by enemy N/B
    EF_PASSER_BLOCKED_MAJOR = 6,     // MG: passed pawn directly blocked by enemy R/Q (heavy tied down)
    EF_OUTSIDE_PASSER = 7,           // EG: flank passed pawn vs enemy pawns on opposite wing
    EF_KING_ENEMY_PAWN_PROX = 8,     // EG: king distance to closest enemy pawn
    EF_MULTI_SAFE_CHECK = 9,         // MG: >=2 distinct safe check squares against enemy king
    EF_HEAVY_ON_KING_OPEN_FILE = 10, // MG: enemy R/Q on open/semi-open file in king flank
    EF_BROKEN_FIANCHETTO = 11,       // MG: castled fianchetto shell missing fianchetto bishop
    EF_KING_OPEN_OWN_FILE = 12,      // MG: no friendly pawn on king's own file vs enemy heavy
    EF_OPP_CASTLE_ATTACK = 13,       // MG: flank attack boost in opposite-side castling
    EF_KING_TROPISM_Q = 14,          // MG: Queen proximity (7 - chebyshev) to enemy king
    EF_KING_TROPISM_R = 15,          // MG: Rook proximity to enemy king
    EF_KING_TROPISM_N = 16,          // MG: Knight proximity to enemy king
    EF_KING_TROPISM_B = 17,          // MG: Bishop proximity to enemy king
    EF_KING_ESCAPE_CRAMP = 18,       // MG: safe adjacent king escape squares (capped at 4, vs Q)
    EF_RIM_OUTPOST = 19,             // MG+EG: minor piece on a/h-file outpost (corrects rim inflation)
    EF_ROOK_ON_7TH_ACTIVE = 20,      // MG+EG: rook on 7th rank w/ enemy king on 8th or pawns on 7th
    EF_DOUBLED_ROOKS_OPEN = 21,      // MG+EG: two friendly rooks on same open/semi-open file
    EF_TRAPPED_BISHOP = 22,          // MG+EG: bishop trapped on a7/h7/a6/h6 behind enemy pawns
    EF_BLOCKED_CENTER_BISHOP = 23,   // MG: d2/e2 pawn blocked while Bc1/Bf1 unmoved
    EF_LOCKED_PAWNS_KNIGHT = 24,     // MG: locked pawn pairs * knight count
    EF_WEAK_PAWN_ATTACKED = 25,      // MG+EG: unsupported enemy pawn attacked by pieces
    EF_CENTER_CONTROL = 26,          // MG: safe attacks on central 4 squares (d4/e4/d5/e5)
    EF_UNCASTLED_CENTER_KING = 27,   // MG: king on d/e file back 2 ranks, no castling rights, vs Q
    EF_BAD_BISHOP_LOCKED = 28,       // MG+EG: blocked friendly pawns on same color as own bishop
    EF_PAWN_STORM_ENEMY_WING = 29,   // MG: own pawns on ranks 4-6 on enemy king's 3-file flank
    EF_COUNT = 30,
};

struct ExtraFeatureVec {
    int32_t v[EF_COUNT] = {};
};

struct ExtraSideInput {
    Bitboard own_att;
    Bitboard own_att2;
    Bitboard n_att;
    Bitboard b_att;
    Bitboard r_att;
    Bitboard q_att;
    Bitboard own_out;
    Bitboard own_pa;
    Bitboard own_passed;
    int32_t flank_att_against_me;
    Bitboard safe_checks_against_me;
};

inline int32_t closest_pawn_dist(Bitboard pawns_bb, int king_sq) {
    if (!pawns_bb) return 0;
    if (pawns_bb & KING_ATTACKS[king_sq]) return 1;
    for (int d = 2; d <= 7; ++d) {
        if (pawns_bb & KING_RING_MASKS[king_sq][d]) return d;
    }
    return 0;
}

template <bool IS_W>
inline void eval_extra_side(const Position& pos, int own_ksq, int e_ksq,
                            const ExtraSideInput& own_in, const ExtraSideInput& ene_in,
                            int32_t e_npm, int32_t locked_pawns,
                            int32_t out[EF_COUNT]) {
    constexpr int OFF = IS_W ? 0 : 6;
    constexpr int E_OFF = IS_W ? 6 : 0;
    constexpr int OWN_SIDE = IS_W ? 0 : 1;
    constexpr int CR_MASK = IS_W ? 3 : 12;

    const Bitboard* pb = pos.pieces;
    const Bitboard f_p = pb[OFF + PAWN], f_n = pb[OFF + KNIGHT], f_b = pb[OFF + BISHOP];
    const Bitboard f_r = pb[OFF + ROOK], f_q = pb[OFF + QUEEN], f_k = pb[OFF + KING];
    const Bitboard e_p = pb[E_OFF + PAWN], e_n = pb[E_OFF + KNIGHT], e_b = pb[E_OFF + BISHOP];
    const Bitboard e_r = pb[E_OFF + ROOK], e_q = pb[E_OFF + QUEEN];
    const Bitboard all_occ = pos.occ[2];
    const Bitboard f_occ = pos.occ[IS_W ? 0 : 1];
    const Bitboard e_minor = e_n | e_b;
    const Bitboard e_major = e_r | e_q;
    const Bitboard f_passed = own_in.own_passed;

    // 1. Passed-pawn algorithmic features (A1 + A2)
    if (f_passed) {
        bool has_flank_a = false, has_flank_h = false;
        const Bitboard other_occ = all_occ ^ f_k;
        for (Bitboard t = f_passed; t; t &= t - 1) {
            const int sq = lsb(t);
            const int f = sq & 7;
            const int rr = IS_W ? (sq >> 3) : (7 - (sq >> 3));
            if (f <= 1) has_flank_a = true;
            if (f >= 6) has_flank_h = true;

            const int block_sq = IS_W ? (sq + 8) : (sq - 8);
            const Bitboard block_bb = sq_bb(block_sq);
            const Bitboard fwd_file = IS_W ? WHITE_FORWARD_FILE[sq] : BLACK_FORWARD_FILE[sq];
            const Bitboard behind_file = IS_W ? BLACK_FORWARD_FILE[sq] : WHITE_FORWARD_FILE[sq];
            const int32_t rw = std::max(0, rr - 1);

            if (e_npm == 0 && !(fwd_file & f_p)) {
                int steps = 7 - rr;
                if (rr == 1) {
                    const int sq2 = IS_W ? (sq + 16) : (sq - 16);
                    if (!(other_occ & (block_bb | sq_bb(sq2)))) steps = 5;
                }
                if (fwd_file & f_k) steps += 1;
                const int promo_sq = IS_W ? (56 + f) : f;
                const int kdist = CHEBYSHEV_DIST[e_ksq][promo_sq];
                const int adj_steps = steps + (pos.side != OWN_SIDE ? 1 : 0);
                if (kdist > adj_steps) {
                    out[EF_UNSTOPPABLE_PASSER] += 1;
                    out[EF_UNSTOPPABLE_SPEED] += std::max(0, 7 - adj_steps);
                }
                const Bitboard sup_mask = IS_W ? WHITE_SUPPORT_MASK[sq] : BLACK_SUPPORT_MASK[sq];
                if (f_p & sup_mask) out[EF_PROTECTED_PASSER_NO_NPM] += 1;
            }

            if (rw > 0) {
                if (f_r & behind_file) out[EF_ROOK_BEHIND_PASSER_OWN] += rw;
                if (e_r & behind_file) out[EF_ROOK_BEHIND_PASSER_ENEMY] += rw;
                if (all_occ & block_bb) {
                    if (e_minor & block_bb) out[EF_PASSER_BLOCKED_MINOR] += rw;
                    else if (e_major & block_bb) out[EF_PASSER_BLOCKED_MAJOR] += rw;
                }
            }
        }
        if ((has_flank_a && e_p && !(e_p & 0x0707070707070707ULL)) ||
            (has_flank_h && e_p && !(e_p & 0xE0E0E0E0E0E0E0E0ULL))) {
            out[EF_OUTSIDE_PASSER] += 1;
        }
    }

    // 2. Endgame king proximity to closest enemy pawn
    out[EF_KING_ENEMY_PAWN_PROX] += closest_pawn_dist(e_p, own_ksq);

    // 3. King safety & attack geometry (A4)
    if (more_than_one(ene_in.safe_checks_against_me)) {
        out[EF_MULTI_SAFE_CHECK] += 1;
    }

    const int e_kf = e_ksq & 7;
    const int e_kr = IS_W ? (7 - (e_ksq >> 3)) : (e_ksq >> 3);
    const int ef_lo = std::max(0, e_kf - 1);
    const int ef_hi = std::min(7, e_kf + 1);
    if (f_r | f_q) {
        int32_t heavy_files = 0;
        for (int f = ef_lo; f <= ef_hi; ++f) {
            const Bitboard fm = FILE_MASKS[f];
            if (!(e_p & fm) && ((f_r | f_q) & fm)) ++heavy_files;
        }
        out[EF_HEAVY_ON_KING_OPEN_FILE] += heavy_files;
        if (e_kr <= 1 && !(e_p & FILE_MASKS[e_kf])) {
            out[EF_KING_OPEN_OWN_FILE] += 1;
        }
    }

    // Broken fianchetto on enemy king
    if (e_kr <= 1) {
        if constexpr (IS_W) {
            if (e_kf >= 5 && (e_p & sq_bb(46)) && !(e_p & sq_bb(54))) {
                const Bitboard fc = (sq_bb(54) & gen::DARK_SQUARES) ? gen::DARK_SQUARES : gen::LIGHT_SQUARES;
                if (!(e_b & fc) && (f_q || (f_b & fc))) out[EF_BROKEN_FIANCHETTO] += 1;
            } else if (e_kf <= 2 && (e_p & sq_bb(41)) && !(e_p & sq_bb(49))) {
                const Bitboard fc = (sq_bb(49) & gen::DARK_SQUARES) ? gen::DARK_SQUARES : gen::LIGHT_SQUARES;
                if (!(e_b & fc) && (f_q || (f_b & fc))) out[EF_BROKEN_FIANCHETTO] += 1;
            }
        } else {
            if (e_kf >= 5 && (e_p & sq_bb(22)) && !(e_p & sq_bb(14))) {
                const Bitboard fc = (sq_bb(14) & gen::DARK_SQUARES) ? gen::DARK_SQUARES : gen::LIGHT_SQUARES;
                if (!(e_b & fc) && (f_q || (f_b & fc))) out[EF_BROKEN_FIANCHETTO] += 1;
            } else if (e_kf <= 2 && (e_p & sq_bb(17)) && !(e_p & sq_bb(9))) {
                const Bitboard fc = (sq_bb(9) & gen::DARK_SQUARES) ? gen::DARK_SQUARES : gen::LIGHT_SQUARES;
                if (!(e_b & fc) && (f_q || (f_b & fc))) out[EF_BROKEN_FIANCHETTO] += 1;
            }
        }
    }

    const int own_kf = own_ksq & 7;
    if (f_q && std::abs(own_kf - e_kf) >= 3) {
        out[EF_OPP_CASTLE_ATTACK] += ene_in.flank_att_against_me;
    }

    // Pawn storm on enemy king's 3-file flank (rel ranks 4..6)
    constexpr Bitboard STORM_RANKS = IS_W ? 0x0000FFFFFF000000ULL : 0x000000FFFFFF0000ULL;
    if (e_kr <= 1 && (f_r | f_q)) {
        const Bitboard e_flank = gen::KING_FLANKS[e_kf];
        out[EF_PAWN_STORM_ENEMY_WING] += popcount(f_p & e_flank & STORM_RANKS);
    }

    // Piece-to-enemy-king MG tropism (7 - chebyshev_dist)
    for (Bitboard t = f_n; t; t &= t - 1) out[EF_KING_TROPISM_N] += 7 - CHEBYSHEV_DIST[lsb(t)][e_ksq];
    for (Bitboard t = f_b; t; t &= t - 1) out[EF_KING_TROPISM_B] += 7 - CHEBYSHEV_DIST[lsb(t)][e_ksq];
    for (Bitboard t = f_r; t; t &= t - 1) out[EF_KING_TROPISM_R] += 7 - CHEBYSHEV_DIST[lsb(t)][e_ksq];
    for (Bitboard t = f_q; t; t &= t - 1) out[EF_KING_TROPISM_Q] += 7 - CHEBYSHEV_DIST[lsb(t)][e_ksq];

    if (e_q) {
        const Bitboard safe_esc = KING_ATTACKS[own_ksq] & ~f_occ & ~ene_in.own_att;
        out[EF_KING_ESCAPE_CRAMP] += std::min(4, popcount(safe_esc));
    }

    const int own_kr = IS_W ? (own_ksq >> 3) : (7 - (own_ksq >> 3));
    if (e_q && own_kr <= 1 && (own_kf == 3 || own_kf == 4) && !(pos.castling & CR_MASK)) {
        out[EF_UNCASTLED_CENTER_KING] += 1;
    }

    // 4. Piece coordination, outpost geometry, structure (A5)
    constexpr Bitboard RIM_FILES = 0x8181818181818181ULL;
    out[EF_RIM_OUTPOST] += popcount((f_n | f_b) & own_in.own_out & RIM_FILES);

    constexpr Bitboard RANK_7_REL = IS_W ? RANK_7 : RANK_2;
    const Bitboard r_on_7 = f_r & RANK_7_REL;
    if (r_on_7 && (e_kr == 0 || (e_p & RANK_7_REL))) {
        out[EF_ROOK_ON_7TH_ACTIVE] += popcount(r_on_7);
    }

    if (more_than_one(f_r)) {
        const int sq1 = lsb(f_r);
        const int sq2 = lsb(f_r & (f_r - 1));
        if ((sq1 & 7) == (sq2 & 7) && !(f_p & FILE_MASKS[sq1 & 7])) {
            out[EF_DOUBLED_ROOKS_OPEN] += 1;
        }
    }

    if (f_b) {
        if constexpr (IS_W) {
            if ((f_b & sq_bb(48)) && (e_p & sq_bb(41)) && (e_p & sq_bb(50))) out[EF_TRAPPED_BISHOP] += 1;
            if ((f_b & sq_bb(55)) && (e_p & sq_bb(46)) && (e_p & sq_bb(53))) out[EF_TRAPPED_BISHOP] += 1;
            if ((f_b & sq_bb(40)) && (e_p & sq_bb(33)) && (e_p & sq_bb(42))) out[EF_TRAPPED_BISHOP] += 1;
            if ((f_b & sq_bb(47)) && (e_p & sq_bb(38)) && (e_p & sq_bb(45))) out[EF_TRAPPED_BISHOP] += 1;
            if ((f_b & sq_bb(2)) && (f_p & sq_bb(11)) && (all_occ & sq_bb(19))) out[EF_BLOCKED_CENTER_BISHOP] += 1;
            if ((f_b & sq_bb(5)) && (f_p & sq_bb(12)) && (all_occ & sq_bb(20))) out[EF_BLOCKED_CENTER_BISHOP] += 1;
        } else {
            if ((f_b & sq_bb(8)) && (e_p & sq_bb(17)) && (e_p & sq_bb(10))) out[EF_TRAPPED_BISHOP] += 1;
            if ((f_b & sq_bb(15)) && (e_p & sq_bb(22)) && (e_p & sq_bb(13))) out[EF_TRAPPED_BISHOP] += 1;
            if ((f_b & sq_bb(16)) && (e_p & sq_bb(25)) && (e_p & sq_bb(18))) out[EF_TRAPPED_BISHOP] += 1;
            if ((f_b & sq_bb(23)) && (e_p & sq_bb(30)) && (e_p & sq_bb(21))) out[EF_TRAPPED_BISHOP] += 1;
            if ((f_b & sq_bb(58)) && (f_p & sq_bb(51)) && (all_occ & sq_bb(43))) out[EF_BLOCKED_CENTER_BISHOP] += 1;
            if ((f_b & sq_bb(61)) && (f_p & sq_bb(52)) && (all_occ & sq_bb(44))) out[EF_BLOCKED_CENTER_BISHOP] += 1;
        }
        const Bitboard blocked_own_p = IS_W ? (f_p & (e_p >> 8)) : (f_p & (e_p << 8));
        if (blocked_own_p) {
            const int32_t dark_bp = popcount(blocked_own_p & gen::DARK_SQUARES);
            const int32_t light_bp = popcount(blocked_own_p & gen::LIGHT_SQUARES);
            for (Bitboard t = f_b; t; t &= t - 1) {
                const Bitboard sq_b = t & (~t + 1ULL);
                out[EF_BAD_BISHOP_LOCKED] += (sq_b & gen::DARK_SQUARES) ? dark_bp : light_bp;
            }
        }
    }

    out[EF_LOCKED_PAWNS_KNIGHT] += locked_pawns * popcount(f_n);

    const Bitboard e_unsupported = e_p & ~ene_in.own_pa;
    const Bitboard e_weak_att = e_unsupported & (own_in.n_att | own_in.b_att | own_in.r_att | own_in.q_att);
    if (e_weak_att) out[EF_WEAK_PAWN_ATTACKED] += popcount(e_weak_att);

    constexpr Bitboard CENTER4 = 0x0000001818000000ULL;
    out[EF_CENTER_CONTROL] += popcount(CENTER4 & own_in.own_att & ~ene_in.own_pa);
}

inline void compute_extra_features(const Position& pos, int w_ksq, int b_ksq,
                                   const ExtraSideInput& w_in, const ExtraSideInput& b_in,
                                   int32_t w_npm, int32_t b_npm,
                                   ExtraFeatureVec& diff_out) {
    int32_t wv[EF_COUNT] = {}, bv[EF_COUNT] = {};
    const Bitboard wp = pos.pieces[0], bp = pos.pieces[6];
    const int32_t locked_pawns = popcount(wp & (bp >> 8));
    eval_extra_side<true>(pos, w_ksq, b_ksq, w_in, b_in, b_npm, locked_pawns, wv);
    eval_extra_side<false>(pos, b_ksq, w_ksq, b_in, w_in, w_npm, locked_pawns, bv);
    for (int i = 0; i < EF_COUNT; ++i) diff_out.v[i] = wv[i] - bv[i];
}

// Upgraded Endgame Scale Factor (A3)
inline int32_t get_redesign_scale_factor(const Position& pos, int32_t eg_score,
                                         int32_t wp, int32_t wn, int32_t wb, int32_t wr, int32_t wq,
                                         int32_t bp, int32_t bn, int32_t bb, int32_t br, int32_t bq,
                                         int wk_sq, int bk_sq) {
    const int32_t w_mm = wn + wb + wr + wq;
    const int32_t b_mm = bn + bb + br + bq;
    const int strong_side = eg_score > 0 ? 0 : 1;
    const int32_t pawn_cnt_strong = strong_side == 0 ? wp : bp;

    const int32_t base_sf = get_endgame_scale_factor(pos, eg_score, wp, wn, wb, wr, wq,
                                                     bp, bn, bb, br, bq, wk_sq, bk_sq);
    if (base_sf <= 14) return base_sf;

    const bool is_ocb = (wb == 1 && bb == 1) &&
                        ((((lsb(pos.pieces[2]) & 7) + (lsb(pos.pieces[2]) >> 3)) & 1) !=
                         (((lsb(pos.pieces[8]) & 7) + (lsb(pos.pieces[8]) >> 3)) & 1));

    int32_t sf = base_sf;
    bool overridden = false;

    if (w_mm == 0 && b_mm == 0 && pawn_cnt_strong > 0) {
        sf = gen::SCALE_FACTOR_NORMAL;
        overridden = true;
    } else if (is_ocb) {
        const Bitboard sp = pos.pieces[strong_side == 0 ? 0 : 6];
        const Bitboard ep = pos.pieces[strong_side == 0 ? 6 : 0];
        int32_t passed_cnt = 0;
        int min_f = 8, max_f = -1;
        for (Bitboard t = sp; t; t &= t - 1) {
            const int sq = lsb(t);
            const Bitboard pmask = strong_side == 0 ? WHITE_PASSED_MASKS[sq] : BLACK_PASSED_MASKS[sq];
            if (!(pmask & ep)) {
                ++passed_cnt;
                const int f = sq & 7;
                if (f < min_f) min_f = f;
                if (f > max_f) max_f = f;
            }
        }
        const bool split = (passed_cnt >= 2 && (max_f - min_f >= 2));
        if (!wn && !bn && !wr && !br && !wq && !bq) {
            sf = std::min(56, 16 + 8 * passed_cnt + (split ? 10 : 0));
        } else {
            const int32_t s_np = strong_side == 0 ? w_mm : b_mm;
            sf = std::min(int32_t(gen::SCALE_FACTOR_NORMAL), 24 + 5 * s_np + 5 * passed_cnt);
        }
        overridden = true;
    } else if (pawn_cnt_strong > 0) {
        const int32_t w_npm_approx = wn * 3 + wb * 3 + wr * 5 + wq * 9;
        const int32_t b_npm_approx = bn * 3 + bb * 3 + br * 5 + bq * 9;
        const int32_t s_adv = strong_side == 0 ? (w_npm_approx - b_npm_approx) : (b_npm_approx - w_npm_approx);
        if (s_adv >= 2) {
            const int32_t boosted = std::min(int32_t(gen::SCALE_FACTOR_NORMAL), 52 + 6 * pawn_cnt_strong);
            const int32_t base_unhm = pos.halfmove > 12 ? (base_sf + (pos.halfmove - 12) / 4) : base_sf;
            if (boosted > base_unhm) {
                sf = boosted;
                overridden = true;
            }
        } else if (w_mm == 1 && b_mm == 1 && !wq && !bq && std::abs(wp - bp) <= 1) {
            const Bitboard all_p = pos.pieces[0] | pos.pieces[6];
            const bool one_wing = !(all_p & 0xF0F0F0F0F0F0F0F0ULL) || !(all_p & 0x0F0F0F0F0F0F0F0FULL);
            if (one_wing) {
                const int32_t base_unhm = pos.halfmove > 12 ? (base_sf + (pos.halfmove - 12) / 4) : base_sf;
                if (44 < base_unhm) {
                    sf = 44;
                    overridden = true;
                }
            }
        }
    }

    if (overridden && pos.halfmove > 12) {
        sf = std::max(0, sf - (pos.halfmove - 12) / 4);
    }

    const int32_t total_p = wp + bp;
    if (!wq && !bq && w_mm <= 2 && b_mm <= 2 && total_p >= 6 && std::abs(w_mm - b_mm) <= 1) {
        const Bitboard wp_bb = pos.pieces[0], bp_bb = pos.pieces[6];
        const int32_t locked = popcount(wp_bb & (bp_bb >> 8));
        if (locked * 2 >= total_p - 1) {
            bool any_passed = false;
            for (Bitboard t = wp_bb; t && !any_passed; t &= t - 1)
                if (!(WHITE_PASSED_MASKS[lsb(t)] & bp_bb)) any_passed = true;
            for (Bitboard t = bp_bb; t && !any_passed; t &= t - 1)
                if (!(BLACK_PASSED_MASKS[lsb(t)] & wp_bb)) any_passed = true;
            if (!any_passed) {
                sf = (sf * 3) / 4;
            }
        }
    }
    return sf;
}

}  // namespace hce_redesign
