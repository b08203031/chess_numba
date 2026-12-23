#include "endgame.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

#include "bitboard.h"
#include "movegen.h"
#include "pawns.h"
#include "tables_generated.h"

namespace {

constexpr int32_t PUSH_TO_EDGES[64] = {
    100, 90, 80, 70, 70, 80, 90, 100,
    90,  70, 60, 50, 50, 60, 70, 90,
    80,  60, 40, 30, 30, 40, 60, 80,
    70,  50, 30, 20, 20, 30, 50, 70,
    70,  50, 30, 20, 20, 30, 50, 70,
    80,  60, 40, 30, 30, 40, 60, 80,
    90,  70, 60, 50, 50, 60, 70, 90,
    100, 90, 80, 70, 70, 80, 90, 100,
};

constexpr int32_t PUSH_CLOSE[8] = {0, 0, 100, 80, 60, 40, 20, 10};
constexpr int32_t PUSH_AWAY[8] = {0, 5, 20, 40, 60, 80, 90, 100};

constexpr int32_t PUSH_TO_CORNERS[64] = {
    6400, 6080, 5760, 5440, 5120, 4800, 4480, 4160,
    6080, 5760, 5440, 5120, 4800, 4480, 4160, 4480,
    5760, 5440, 4960, 4480, 4480, 4000, 4480, 4800,
    5440, 5120, 4480, 3840, 3520, 4480, 4800, 5120,
    5120, 4800, 4480, 3520, 3840, 4480, 5120, 5440,
    4800, 4480, 4000, 4480, 4480, 4960, 5440, 5760,
    4480, 4160, 4480, 4800, 5120, 5440, 5760, 6080,
    4160, 4480, 4800, 5120, 5440, 5760, 6080, 6400,
};

constexpr Bitboard ACFH_FILES = 0xA5A5A5A5A5A5A5A5ULL;
constexpr int32_t KRPPKRP_SCALE[8] = {0, 9, 10, 14, 21, 44, 0, 0};

constexpr int KPK_MAX_INDEX = 2 * 24 * 64 * 64;
constexpr uint8_t KPK_INVALID = 0, KPK_UNKNOWN = 1, KPK_DRAW = 2, KPK_WIN = 4;
uint32_t KPK_BITBASE[KPK_MAX_INDEX / 32];

inline int kpk_index(int us, int bksq, int wksq, int psq) {
    return wksq | (bksq << 6) | (us << 12) | ((psq & 7) << 13) | ((6 - (psq / 8)) << 15);
}

inline Bitboard kpk_white_pawn_attacks(int psq) {
    Bitboard bb = 0;
    const int f = psq & 7, r = psq / 8;
    if (r < 7) {
        if (f > 0) bb |= sq_bb((r + 1) * 8 + (f - 1));
        if (f < 7) bb |= sq_bb((r + 1) * 8 + (f + 1));
    }
    return bb;
}

inline bool opposite_colors(int sq1, int sq2) {
    return (((sq1 & 7) + (sq1 >> 3)) & 1) != (((sq2 & 7) + (sq2 >> 3)) & 1);
}

inline int normalize_square(int sq, int strong_side, int p_sq) {
    if ((p_sq & 7) >= 4) sq ^= 7;
    return strong_side == 1 ? (sq ^ 56) : sq;
}

inline int relative_square(int side, int sq) {
    return side == 1 ? (sq ^ 56) : sq;
}

inline bool is_pawn_passed_otf(int sq, int side, Bitboard enemy_pawns) {
    return ((side == 0 ? WHITE_PASSED_MASKS[sq] : BLACK_PASSED_MASKS[sq]) & enemy_pawns) == 0;
}

int32_t mate_kbnk(int sk_sq, int wk_sq, int bishop_sq, int knight_sq, Bitboard occ_all, bool weak_to_move) {
    const Bitboard wk_bb = sq_bb(wk_sq), sk_bb = sq_bb(sk_sq);
    const Bitboard strong_att = bishop_attacks(bishop_sq, occ_all ^ wk_bb) | KNIGHT_ATTACKS[knight_sq] | KING_ATTACKS[sk_sq];
    const Bitboard weak_adj = KING_ATTACKS[wk_sq];
    const int32_t safe_cnt = popcount(weak_adj & ~strong_att & ~sk_bb);
    if (weak_to_move && safe_cnt == 0) {
        return (strong_att & wk_bb) ? (gen::MATE_IN_MAX_PLY - 1) : 0;
    }
    const bool is_opp = opposite_colors(bishop_sq, 0);
    const int idx = is_opp ? (wk_sq ^ 56) : wk_sq;
    const int c1 = is_opp ? 56 : 0, c2 = is_opp ? 7 : 63;
    const int w1 = is_opp ? 0 : 56, w2 = is_opp ? 63 : 7;
    const Bitboard opp_mask = is_opp ? gen::DARK_SQUARES : gen::LIGHT_SQUARES;

    const int32_t score =
        gen::VALUE_KNOWN_WIN +
        PUSH_CLOSE[CHEBYSHEV_DIST[sk_sq][wk_sq]] +
        PUSH_TO_CORNERS[idx] +
        (14 - std::min(MANHATTAN_DIST[wk_sq][c1], MANHATTAN_DIST[wk_sq][c2])) * 35 +
        std::min(MANHATTAN_DIST[wk_sq][w1], MANHATTAN_DIST[wk_sq][w2]) * 25 +
        (8 - CHEBYSHEV_DIST[knight_sq][wk_sq]) * 20 +
        (8 - CHEBYSHEV_DIST[bishop_sq][wk_sq]) * 10 +
        (8 - safe_cnt) * 25 +
        popcount(weak_adj & opp_mask & (KNIGHT_ATTACKS[knight_sq] | KING_ATTACKS[sk_sq])) * 20;
    const int32_t cap = gen::MATE_IN_MAX_PLY - 1;
    return score < cap ? score : cap;
}

int32_t eval_kxk(int strong_side, const Position& pos, int32_t pawn_eg, int32_t knight_eg,
                 int32_t bishop_eg, int32_t rook_eg, int32_t queen_eg) {
    const int s_off = strong_side == 0 ? 0 : 6;
    const int w_off = strong_side == 0 ? 6 : 0;
    const Bitboard wk_bb = pos.pieces[w_off + 5];
    const int wk = lsb(wk_bb);
    if (pos.side != strong_side) {
        const Bitboard occ_no_wk = pos.occ[2] ^ wk_bb;
        bool has_flight = false;
        for (Bitboard adj = KING_ATTACKS[wk]; adj; adj &= adj - 1) {
            if (!is_square_attacked_occ(pos, lsb(adj), occ_no_wk, strong_side)) {
                has_flight = true;
                break;
            }
        }
        if (!has_flight && !is_square_attacked_occ(pos, wk, occ_no_wk, strong_side)) return 0;
    }
    const int sk = lsb(pos.pieces[s_off + 5]);
    const int32_t p = popcount(pos.pieces[s_off]);
    const int32_t n = popcount(pos.pieces[s_off + 1]);
    const int32_t b = popcount(pos.pieces[s_off + 2]);
    const int32_t r = popcount(pos.pieces[s_off + 3]);
    const int32_t q = popcount(pos.pieces[s_off + 4]);
    const int32_t npm = n * knight_eg + b * bishop_eg + r * rook_eg + q * queen_eg;
    int32_t result = npm + p * pawn_eg + PUSH_TO_EDGES[wk] + PUSH_CLOSE[CHEBYSHEV_DIST[sk][wk]];
    const Bitboard bishops = pos.pieces[s_off + 2];
    if (q > 0 || r > 0 || (b > 0 && n > 0) ||
        ((bishops & gen::DARK_SQUARES) && (bishops & gen::LIGHT_SQUARES))) {
        const int32_t cap = gen::MATE_IN_MAX_PLY - 1;
        const int32_t known = result + gen::VALUE_KNOWN_WIN;
        result = known < cap ? known : cap;
    }
    return strong_side == 0 ? result : -result;
}

int32_t eval_kpk(int strong_side, const Position& pos, int32_t pawn_eg) {
    const int s_off = strong_side == 0 ? 0 : 6, w_off = strong_side == 0 ? 6 : 0;
    const int sk = lsb(pos.pieces[s_off + 5]), wk = lsb(pos.pieces[w_off + 5]), psq = lsb(pos.pieces[s_off]);
    const int wksq = normalize_square(sk, strong_side, psq);
    const int bksq = normalize_square(wk, strong_side, psq);
    const int npsq = normalize_square(psq, strong_side, psq);
    if (!kpk_bitbase_probe(wksq, npsq, bksq, pos.side == strong_side ? 0 : 1)) return 0;
    const int32_t result = gen::VALUE_KNOWN_WIN + pawn_eg + (npsq >> 3);
    return strong_side == 0 ? result : -result;
}

int32_t eval_krkp(int strong_side, const Position& pos, int32_t rook_eg) {
    const int s_off = strong_side == 0 ? 0 : 6, w_off = strong_side == 0 ? 6 : 0;
    const int wksq = relative_square(strong_side, lsb(pos.pieces[s_off + 5]));
    const int bksq = relative_square(strong_side, lsb(pos.pieces[w_off + 5]));
    const int rsq = relative_square(strong_side, lsb(pos.pieces[s_off + 3]));
    const int psq = relative_square(strong_side, lsb(pos.pieces[w_off]));
    const bool strong_stm = pos.side == strong_side;
    const bool weak_stm = !strong_stm;

    const int dist_wk_p = CHEBYSHEV_DIST[wksq][psq];
    const int dist_bk_p = CHEBYSHEV_DIST[bksq][psq];
    const int dist_bk_r = CHEBYSHEV_DIST[bksq][rsq];
    const bool king_in_front = (wksq & 7) == (psq & 7) && (wksq >> 3) < (psq >> 3);
    int32_t result;
    if (king_in_front || (dist_bk_p >= 3 + (weak_stm ? 1 : 0) && dist_bk_r >= 3)) {
        result = rook_eg - dist_wk_p;
    } else if ((bksq >> 3) <= 2 && dist_bk_p == 1 && (wksq >> 3) >= 3 && dist_wk_p > 2 + (strong_stm ? 1 : 0)) {
        result = 80 - 8 * dist_wk_p;
    } else {
        const int psq_south = psq >= 8 ? psq - 8 : psq;
        result = 200 - 8 * (CHEBYSHEV_DIST[wksq][psq_south] - CHEBYSHEV_DIST[bksq][psq_south] -
                            CHEBYSHEV_DIST[psq][psq & 7]);
    }
    return strong_side == 0 ? result : -result;
}

int32_t eval_kqkp(int strong_side, const Position& pos, int32_t pawn_eg, int32_t queen_eg) {
    const int s_off = strong_side == 0 ? 0 : 6, w_off = strong_side == 0 ? 6 : 0;
    const int weak_side = strong_side ^ 1;
    const int sk = lsb(pos.pieces[s_off + 5]), wk = lsb(pos.pieces[w_off + 5]), psq = lsb(pos.pieces[w_off]);
    int32_t result = PUSH_CLOSE[CHEBYSHEV_DIST[sk][wk]];
    const int rel_rank = weak_side == 0 ? (psq >> 3) : (7 - (psq >> 3));
    if (!(rel_rank == 6 && CHEBYSHEV_DIST[wk][psq] == 1 && (sq_bb(psq) & ACFH_FILES)))
        result += queen_eg - pawn_eg;
    return strong_side == 0 ? result : -result;
}

int32_t eval_krkb(int strong_side, const Position& pos) {
    const int weak_k = lsb(pos.pieces[strong_side == 0 ? 11 : 5]);
    return strong_side == 0 ? PUSH_TO_EDGES[weak_k] : -PUSH_TO_EDGES[weak_k];
}

int32_t eval_krkn(int strong_side, const Position& pos) {
    const int w_off = strong_side == 0 ? 6 : 0;
    const int wk = lsb(pos.pieces[w_off + 5]), wn = lsb(pos.pieces[w_off + 1]);
    const int32_t res = PUSH_TO_EDGES[wk] + PUSH_AWAY[CHEBYSHEV_DIST[wk][wn]];
    return strong_side == 0 ? res : -res;
}

int32_t eval_kqkr(int strong_side, const Position& pos, int32_t rook_eg, int32_t queen_eg) {
    const int s_off = strong_side == 0 ? 0 : 6, w_off = strong_side == 0 ? 6 : 0;
    const int sk = lsb(pos.pieces[s_off + 5]), wk = lsb(pos.pieces[w_off + 5]);
    const int32_t res = queen_eg - rook_eg + PUSH_TO_EDGES[wk] + PUSH_CLOSE[CHEBYSHEV_DIST[sk][wk]];
    return strong_side == 0 ? res : -res;
}

int32_t eval_knnkp(int strong_side, const Position& pos, int32_t pawn_eg, int32_t knight_eg) {
    const int weak_k = lsb(pos.pieces[strong_side == 0 ? 11 : 5]);
    const int32_t res = 2 * knight_eg - pawn_eg + PUSH_TO_EDGES[weak_k];
    return strong_side == 0 ? res : -res;
}

int32_t specialized_scale_factor(const Position& pos, int strong_side,
                                 int32_t wp, int32_t wn, int32_t wb, int32_t wr, int32_t wq,
                                 int32_t bp, int32_t bn, int32_t bb, int32_t br, int32_t bq,
                                 int32_t w_mm, int32_t b_mm, int wk_sq, int bk_sq) {
    const int weak_side = 1 - strong_side;
    int s_off, w_off, sk_sq, ek_sq;
    int32_t sp, sn, sb, sr, s_q, s_mm, ep, en, eb, er, ew_mm;
    if (strong_side == 0) {
        s_off = 0, w_off = 6, sk_sq = wk_sq, ek_sq = bk_sq;
        sp = wp, sn = wn, sb = wb, sr = wr, s_q = wq, s_mm = w_mm;
        ep = bp, en = bn, eb = bb, er = br, ew_mm = b_mm;
    } else {
        s_off = 6, w_off = 0, sk_sq = bk_sq, ek_sq = wk_sq;
        sp = bp, sn = bn, sb = bb, sr = br, s_q = bq, s_mm = b_mm;
        ep = wp, en = wn, eb = wb, er = wr, ew_mm = w_mm;
    }
    const Bitboard sp_bb = pos.pieces[s_off], ep_bb = pos.pieces[w_off];
    const int rel_sk = relative_square(strong_side, sk_sq);
    const int rel_ek = relative_square(strong_side, ek_sq);

    if (s_mm == 1 && sb == 1 && ew_mm == 0 && sp > 0) {  // KBPsK
        const int sb_sq = lsb(pos.pieces[s_off + 2]);
        const int rel_sb = relative_square(strong_side, sb_sq);
        const int sb_color = ((rel_sb & 7) + (rel_sb >> 3)) & 1;
        const bool all_on_a = !(sp_bb & ~FILE_MASKS[0]);
        const bool all_on_h = !(sp_bb & ~FILE_MASKS[7]);
        const int wrong_corner = (all_on_a && sb_color == 0) ? 56 : ((all_on_h && sb_color == 1) ? 63 : -1);
        if (wrong_corner != -1) {
            if (CHEBYSHEV_DIST[rel_ek][wrong_corner] <= 1) return gen::SCALE_FACTOR_DRAW;
            if (ep == 0) {
                int front_sp_rank = -1;
                for (Bitboard t = sp_bb; t; t &= t - 1)
                    front_sp_rank = std::max(front_sp_rank, relative_square(strong_side, lsb(t)) >> 3);
                const int steps_to_6 = front_sp_rank == 1 ? 3 : (5 - front_sp_rank);
                const int weak_tempo = pos.side == weak_side ? 1 : 0;
                const int dist_weak = CHEBYSHEV_DIST[rel_ek][wrong_corner] - weak_tempo;
                const int dist_strong = CHEBYSHEV_DIST[rel_sk][wrong_corner] - (1 - weak_tempo);
                const bool weak_file_ok = wrong_corner == 56 ? ((rel_ek & 7) <= 1) : ((rel_ek & 7) >= 6);
                if (!(weak_file_ok && (rel_ek >> 3) <= front_sp_rank) &&
                    dist_weak <= steps_to_6 && dist_weak < dist_strong - 1)
                    return gen::SCALE_FACTOR_DRAW;
            }
        }
        const Bitboard all_pawns = sp_bb | ep_bb;
        if ((!(all_pawns & ~FILE_MASKS[1]) || !(all_pawns & ~FILE_MASKS[6])) && ep >= 1) {
            int front_rank = -1, front_sq = 0;
            for (Bitboard t = ep_bb; t; t &= t - 1) {
                const int sq = lsb(t);
                const int r_rk = relative_square(strong_side, sq) >> 3;
                if (r_rk > front_rank) front_rank = r_rk, front_sq = sq;
            }
            if (front_rank == 6) {
                const int block_sq = strong_side == 0 ? front_sq - 8 : front_sq + 8;
                if ((sp_bb & sq_bb(block_sq)) && (opposite_colors(sb_sq, front_sq) || sp == 1)) {
                    if ((rel_ek >> 3) >= 6 && CHEBYSHEV_DIST[front_sq][ek_sq] <= 2 &&
                        CHEBYSHEV_DIST[front_sq][ek_sq] <= CHEBYSHEV_DIST[front_sq][sk_sq])
                        return gen::SCALE_FACTOR_DRAW;
                }
            }
        }
    }

    if (s_mm == 1 && sb == 1 && sp == 1 && ew_mm == 1 && eb == 1 && ep == 0) {  // KBPKB
        const int sb_sq = lsb(pos.pieces[s_off + 2]), eb_sq = lsb(pos.pieces[w_off + 2]);
        const int rel_p = relative_square(strong_side, lsb(sp_bb));
        if ((rel_ek & 7) == (rel_p & 7) && (rel_p >> 3) < (rel_ek >> 3) &&
            (opposite_colors(ek_sq, sb_sq) || (rel_ek >> 3) <= 5))
            return gen::SCALE_FACTOR_DRAW;
        if (opposite_colors(sb_sq, eb_sq)) return gen::SCALE_FACTOR_DRAW;
    }

    if (s_mm == 0 && sp >= 2 && ew_mm == 0 && ep == 0) {  // KPsK
        const bool all_on_a = !(sp_bb & ~FILE_MASKS[0]);
        if (all_on_a || !(sp_bb & ~FILE_MASKS[7])) {
            if (std::abs((rel_ek & 7) - (all_on_a ? 0 : 7)) <= 1) {
                bool ok = true;
                const int ek_rk = rel_ek >> 3;
                for (Bitboard t = sp_bb; t; t &= t - 1) {
                    if ((relative_square(strong_side, lsb(t)) >> 3) >= ek_rk) {
                        ok = false;
                        break;
                    }
                }
                if (ok) return gen::SCALE_FACTOR_DRAW;
            }
        }
    }

    if (w_mm == 0 && b_mm == 0 && wp == 1 && bp == 1) {  // KPKP
        const int psq = lsb(sp_bb);
        const int wksq = normalize_square(sk_sq, strong_side, psq);
        const int bksq = normalize_square(ek_sq, strong_side, psq);
        const int npsq = normalize_square(psq, strong_side, psq);
        const int us = pos.side == strong_side ? 0 : 1;
        if ((npsq >> 3) >= 4 && (npsq & 7) != 0) return -1;
        return kpk_bitbase_probe(wksq, npsq, bksq, us) ? -1 : gen::SCALE_FACTOR_DRAW;
    }

    if (s_mm == 1 && sn == 1 && sp == 1 && ew_mm == 1 && eb == 1 && ep == 0) {  // KNPKB
        const int p_sq = lsb(sp_bb), b_sq = lsb(pos.pieces[w_off + 2]);
        const int p_file = p_sq & 7, p_rank = p_sq >> 3;
        const Bitboard fwd_mask = FILE_MASKS[p_file] &
                                  (strong_side == 0 ? ~((1ULL << ((p_rank + 1) * 8)) - 1ULL)
                                                    : ((1ULL << (p_rank * 8)) - 1ULL));
        if (bishop_attacks(b_sq, pos.occ[2]) & fwd_mask) return CHEBYSHEV_DIST[ek_sq][p_sq];
    }

    if (s_mm == 1 && sb == 1 && sp == 2 && ew_mm == 1 && eb == 1 && ep == 0) {  // KBPPKB
        const int sb_sq = lsb(pos.pieces[s_off + 2]), eb_sq = lsb(pos.pieces[w_off + 2]);
        if (opposite_colors(sb_sq, eb_sq)) {
            Bitboard t = sp_bb;
            const int psq1 = relative_square(strong_side, lsb(t));
            t &= t - 1;
            const int psq2 = relative_square(strong_side, lsb(t));
            int rblock1, rblock2;
            if ((psq1 >> 3) > (psq2 >> 3)) {
                rblock1 = psq1 + 8;
                rblock2 = (psq2 & 7) + (psq1 >> 3) * 8;
            } else {
                rblock1 = psq2 + 8;
                rblock2 = (psq1 & 7) + (psq2 >> 3) * 8;
            }
            const int rel_eb = relative_square(strong_side, eb_sq);
            const int file_dist = std::abs((psq1 & 7) - (psq2 & 7));
            if (file_dist == 0) {
                if ((rel_ek & 7) == (rblock1 & 7) && (rel_ek >> 3) >= (rblock1 >> 3) &&
                    opposite_colors(rel_ek, sb_sq ^ (strong_side == 1 ? 56 : 0)))
                    return gen::SCALE_FACTOR_DRAW;
            } else if (file_dist == 1 && opposite_colors(ek_sq, sb_sq)) {
                const Bitboard eb_att = bishop_attacks(eb_sq, pos.occ[2]);
                const int block1_sq = relative_square(strong_side, rblock1);
                const int block2_sq = relative_square(strong_side, rblock2);
                if (rel_ek == rblock1 && (rel_eb == rblock2 || (eb_att & sq_bb(block2_sq)) ||
                                          std::abs((psq1 >> 3) - (psq2 >> 3)) >= 2))
                    return gen::SCALE_FACTOR_DRAW;
                if (rel_ek == rblock2 && (rel_eb == rblock1 || (eb_att & sq_bb(block1_sq))))
                    return gen::SCALE_FACTOR_DRAW;
            }
        }
    }

    if (s_mm == 1 && sr == 1 && sp == 2 && ew_mm == 1 && er == 1 && ep == 1) {  // KRPPKRP
        Bitboard t = sp_bb;
        const int psq1 = lsb(t);
        t &= t - 1;
        const int psq2 = lsb(t);
        if (!is_pawn_passed_otf(psq1, strong_side, ep_bb) && !is_pawn_passed_otf(psq2, strong_side, ep_bb)) {
            const int r = std::max(relative_square(strong_side, psq1) >> 3,
                                   relative_square(strong_side, psq2) >> 3);
            if (std::abs((ek_sq & 7) - (psq1 & 7)) <= 1 && std::abs((ek_sq & 7) - (psq2 & 7)) <= 1 &&
                (rel_ek >> 3) > r && r > 0 && r < 6)
                return KRPPKRP_SCALE[r];
        }
    }

    if (s_mm == 1 && sb == 1 && sp == 1 && ew_mm == 1 && en == 1 && ep == 0) {  // KBPKN
        const int sb_sq = lsb(pos.pieces[s_off + 2]);
        const int rel_p = relative_square(strong_side, lsb(sp_bb));
        if ((rel_ek & 7) == (rel_p & 7) && (rel_p >> 3) < (rel_ek >> 3) &&
            (opposite_colors(ek_sq, sb_sq) || (rel_ek >> 3) <= 5))
            return gen::SCALE_FACTOR_DRAW;
    }

    if (s_mm == 1 && sn == 1 && sp == 1 && ew_mm == 0 && ep == 0) {  // KNPK
        const int sp_sq = lsb(sp_bb);
        if (normalize_square(sp_sq, strong_side, sp_sq) == 48 &&
            CHEBYSHEV_DIST[56][normalize_square(ek_sq, strong_side, sp_sq)] <= 1)
            return gen::SCALE_FACTOR_DRAW;
    }

    if (s_mm == 1 && sr == 1 && sp == 1 && ew_mm == 1 && eb == 1 && ep == 0) {  // KRPKB
        const int eb_orig = lsb(pos.pieces[w_off + 2]), sp_orig = lsb(sp_bb);
        if ((sp_orig & 7) == 0 || (sp_orig & 7) == 7) {
            const int wksq = normalize_square(sk_sq, strong_side, sp_orig);
            const int ksq = normalize_square(ek_sq, strong_side, sp_orig);
            const int bsq = normalize_square(eb_orig, strong_side, sp_orig);
            const int psq = normalize_square(sp_orig, strong_side, sp_orig);
            const int rk = psq >> 3;
            if (rk == 4 && !opposite_colors(bsq, psq)) {
                const int d = CHEBYSHEV_DIST[psq + 24][ksq];
                return (d <= 2 && !(d == 0 && ksq == wksq + 16)) ? 24 : 48;
            }
            if (rk == 5 && CHEBYSHEV_DIST[psq + 16][ksq] <= 1 &&
                std::abs((bsq >> 3) - ((psq + 8) >> 3)) == std::abs((bsq & 7) - ((psq + 8) & 7)) &&
                std::abs((bsq & 7) - (psq & 7)) >= 2)
                return 8;
        }
    }

    if (s_mm == 1 && sr == 1 && sp == 1 && ew_mm == 1 && er == 1 && ep == 0) {  // KRPKR
        const int sp_orig = lsb(sp_bb);
        const int wksq = normalize_square(sk_sq, strong_side, sp_orig);
        const int bksq = normalize_square(ek_sq, strong_side, sp_orig);
        const int wrsq = normalize_square(lsb(pos.pieces[s_off + 3]), strong_side, sp_orig);
        const int wpsq = normalize_square(sp_orig, strong_side, sp_orig);
        const int brsq = normalize_square(lsb(pos.pieces[w_off + 3]), strong_side, sp_orig);
        const int f = wpsq & 7, r = wpsq >> 3, qsq = f + 56;
        const int tempo = pos.side == strong_side ? 1 : 0;

        if (r <= 4 && CHEBYSHEV_DIST[bksq][qsq] <= 1 && wksq <= 39 &&
            ((brsq >> 3) == 5 || (r <= 2 && (wrsq >> 3) != 5)))
            return gen::SCALE_FACTOR_DRAW;
        if (r == 5 && CHEBYSHEV_DIST[bksq][qsq] <= 1 && (wksq >> 3) + tempo <= 5 &&
            ((brsq >> 3) == 0 || (tempo == 0 && std::abs((brsq & 7) - f) >= 3)))
            return gen::SCALE_FACTOR_DRAW;
        if (r >= 5 && bksq == qsq && (brsq >> 3) == 0 && (tempo == 0 || CHEBYSHEV_DIST[wksq][wpsq] >= 2))
            return gen::SCALE_FACTOR_DRAW;
        if (wpsq == 48 && wrsq == 56 && (bksq == 55 || bksq == 54) && (brsq & 7) == 0 &&
            ((brsq >> 3) <= 2 || (wksq & 7) >= 3 || (wksq >> 3) <= 4))
            return gen::SCALE_FACTOR_DRAW;
        if (r <= 4 && bksq == wpsq + 8 && CHEBYSHEV_DIST[wksq][wpsq] - tempo >= 2 &&
            CHEBYSHEV_DIST[wksq][brsq] - tempo >= 2)
            return gen::SCALE_FACTOR_DRAW;
        if (r == 6 && f != 0 && (wrsq & 7) == f && wrsq != qsq &&
            CHEBYSHEV_DIST[wksq][qsq] < CHEBYSHEV_DIST[bksq][qsq] - 2 + tempo &&
            CHEBYSHEV_DIST[wksq][qsq] < CHEBYSHEV_DIST[bksq][wrsq] + tempo)
            return std::max(0, 128 - 2 * CHEBYSHEV_DIST[wksq][qsq]);
        if (f != 0 && (wrsq & 7) == f && wrsq < wpsq &&
            CHEBYSHEV_DIST[wksq][qsq] < CHEBYSHEV_DIST[bksq][qsq] - 2 + tempo &&
            CHEBYSHEV_DIST[wksq][wpsq + 8] < CHEBYSHEV_DIST[bksq][wpsq + 8] - 2 + tempo &&
            (CHEBYSHEV_DIST[bksq][wrsq] + tempo >= 3 ||
             (CHEBYSHEV_DIST[wksq][qsq] < CHEBYSHEV_DIST[bksq][wrsq] + tempo &&
              CHEBYSHEV_DIST[wksq][wpsq + 8] < CHEBYSHEV_DIST[bksq][wrsq] + tempo)))
            return std::max(0, 128 - 8 * CHEBYSHEV_DIST[wpsq][qsq] - 2 * CHEBYSHEV_DIST[wksq][qsq]);
        if (r <= 3 && bksq > wpsq) {
            if ((bksq & 7) == f) return 10;
            if (std::abs((bksq & 7) - f) == 1 && CHEBYSHEV_DIST[wksq][bksq] > 2)
                return std::max(0, 24 - 2 * CHEBYSHEV_DIST[wksq][bksq]);
        }
    }

    if (s_mm == 1 && s_q == 1 && sp == 0 && ew_mm == 1 && er == 1 && ep >= 1) {  // KQKRPs
        const int er_sq = lsb(pos.pieces[w_off + 3]);
        if ((rel_ek >> 3) >= 6 && (rel_sk >> 3) <= 4 && (relative_square(strong_side, er_sq) >> 3) == 5) {
            if (ep_bb & KING_ATTACKS[ek_sq] & PAWN_ATTACKS[weak_side][er_sq]) return gen::SCALE_FACTOR_DRAW;
        }
    }

    return -1;
}

}  // namespace

void endgame_init() {
    static bool done = false;
    if (done) return;
    done = true;

    std::vector<uint8_t> db(KPK_MAX_INDEX, KPK_UNKNOWN);
    for (int idx = 0; idx < KPK_MAX_INDEX; ++idx) {
        const int wksq = idx & 0x3F, bksq = (idx >> 6) & 0x3F, us = (idx >> 12) & 1;
        const int pfile = (idx >> 13) & 3, prank = 6 - ((idx >> 15) & 7);
        if (prank < 1 || prank > 6) {
            db[idx] = KPK_INVALID;
            continue;
        }
        const int psq = prank * 8 + pfile;
        if ((std::abs((wksq >> 3) - (bksq >> 3)) <= 1 && std::abs((wksq & 7) - (bksq & 7)) <= 1) ||
            wksq == psq || bksq == psq || (us == 0 && (kpk_white_pawn_attacks(psq) & sq_bb(bksq)))) {
            db[idx] = KPK_INVALID;
            continue;
        }
        if (us == 0 && prank == 6) {
            const int promo = psq + 8;
            if (wksq != promo && (std::abs((bksq >> 3) - (promo >> 3)) > 1 ||
                                  std::abs((bksq & 7) - (promo & 7)) > 1 ||
                                  (KING_ATTACKS[wksq] & sq_bb(promo))))
                db[idx] = KPK_WIN;
        } else if (us == 1) {
            const Bitboard safe = KING_ATTACKS[bksq] & ~(KING_ATTACKS[wksq] | kpk_white_pawn_attacks(psq));
            const Bitboard psq_bit = sq_bb(psq);
            if (!safe || ((KING_ATTACKS[bksq] & psq_bit) && !(KING_ATTACKS[wksq] & psq_bit)))
                db[idx] = KPK_DRAW;
        }
    }

    bool changed = true;
    while (changed) {
        changed = false;
        for (int idx = 0; idx < KPK_MAX_INDEX; ++idx) {
            if (db[idx] != KPK_UNKNOWN) continue;
            const int wksq = idx & 0x3F, bksq = (idx >> 6) & 0x3F, us = (idx >> 12) & 1;
            const int prank = 6 - ((idx >> 15) & 7);
            const int psq = prank * 8 + ((idx >> 13) & 3);
            int r = KPK_INVALID;
            int good, bad;
            if (us == 0) {
                good = KPK_WIN, bad = KPK_DRAW;
                for (Bitboard b = KING_ATTACKS[wksq]; b; b &= b - 1) r |= db[kpk_index(1, bksq, lsb(b), psq)];
                if (prank < 6) r |= db[kpk_index(1, bksq, wksq, psq + 8)];
                if (prank == 1 && (psq + 8) != wksq && (psq + 8) != bksq)
                    r |= db[kpk_index(1, bksq, wksq, psq + 16)];
            } else {
                good = KPK_DRAW, bad = KPK_WIN;
                for (Bitboard b = KING_ATTACKS[bksq]; b; b &= b - 1) r |= db[kpk_index(0, lsb(b), wksq, psq)];
            }
            if (r & good) {
                db[idx] = uint8_t(good);
                changed = true;
            } else if (!(r & KPK_UNKNOWN)) {
                db[idx] = uint8_t(bad);
                changed = true;
            }
        }
    }

    for (auto& w : KPK_BITBASE) w = 0;
    for (int idx = 0; idx < KPK_MAX_INDEX; ++idx)
        if (db[idx] == KPK_WIN) KPK_BITBASE[idx >> 5] |= 1u << (idx & 31);
}

bool kpk_bitbase_probe(int wksq, int psq, int bksq, int us) {
    const int idx = wksq | (bksq << 6) | (us << 12) | ((psq & 7) << 13) | ((6 - (psq >> 3)) << 15);
    return (KPK_BITBASE[idx >> 5] & (1u << (idx & 31))) != 0;
}

bool evaluate_special_endgame(const Position& pos,
                              int32_t pawn_mg, int32_t knight_mg, int32_t bishop_mg,
                              int32_t rook_mg, int32_t queen_mg,
                              int32_t pawn_eg, int32_t knight_eg, int32_t bishop_eg,
                              int32_t rook_eg, int32_t queen_eg,
                              int32_t& score_out) {
    (void)pawn_mg;
    const Bitboard* pb = pos.pieces;
    const Bitboard w_nk = pb[0] | pb[1] | pb[2] | pb[3] | pb[4];
    const Bitboard b_nk = pb[6] | pb[7] | pb[8] | pb[9] | pb[10];
    if (more_than_one(w_nk) && more_than_one(b_nk)) {
        score_out = 0;
        return false;
    }

    const int32_t wp = popcount(pb[0]), wn = popcount(pb[1]), wb = popcount(pb[2]);
    const int32_t wr = popcount(pb[3]), wq = popcount(pb[4]);
    const int32_t bp = popcount(pb[6]), bn = popcount(pb[7]), bb = popcount(pb[8]);
    const int32_t br = popcount(pb[9]), bq = popcount(pb[10]);
    const int32_t w_npm = wn * knight_mg + wb * bishop_mg + wr * rook_mg + wq * queen_mg;
    const int32_t b_npm = bn * knight_mg + bb * bishop_mg + br * rook_mg + bq * queen_mg;
    const int wk_sq = lsb(pb[5]), bk_sq = lsb(pb[11]);

    if (wp == 0 && bp == 0) {
        if ((wn == 2 && !wb && !wr && !wq && !bn && !bb && !br && !bq) ||
            (bn == 2 && !bb && !br && !bq && !wn && !wb && !wr && !wq)) {
            score_out = 0;
            return true;
        }
        if (wn == 1 && wb == 1 && !wr && !wq && !bn && !bb && !br && !bq) {
            score_out = mate_kbnk(wk_sq, bk_sq, lsb(pb[2]), lsb(pb[1]), pos.occ[2], pos.side == 1);
            return true;
        }
        if (bn == 1 && bb == 1 && !br && !bq && !wn && !wb && !wr && !wq) {
            score_out = -mate_kbnk(bk_sq, wk_sq, lsb(pb[8]), lsb(pb[7]), pos.occ[2], pos.side == 0);
            return true;
        }
    }

    if (w_npm == 0 && b_npm == 0) {
        if (wp == 1 && bp == 0) {
            score_out = eval_kpk(0, pos, pawn_eg);
            return true;
        }
        if (bp == 1 && wp == 0) {
            score_out = eval_kpk(1, pos, pawn_eg);
            return true;
        }
    }

    const int32_t sides[2][11] = {
        {0, wp, wn, wb, wr, wq, bp, bn, bb, br, bq},
        {1, bp, bn, bb, br, bq, wp, wn, wb, wr, wq},
    };
    for (const auto& s : sides) {
        const int strong = s[0];
        const int32_t ap = s[1], an = s[2], ab = s[3], ar = s[4], aq = s[5];
        const int32_t op = s[6], on = s[7], ob = s[8], or_ = s[9], oq = s[10];
        if (!ap && !an && !ab && ar == 1 && !aq && !oq && !or_) {
            if (!on && !ob && op == 1) {
                score_out = eval_krkp(strong, pos, rook_eg);
                return true;
            }
            if (!op && !on && ob == 1) {
                score_out = eval_krkb(strong, pos);
                return true;
            }
            if (!op && !ob && on == 1) {
                score_out = eval_krkn(strong, pos);
                return true;
            }
        }
        if (!ap && !an && !ab && !ar && aq == 1 && !oq && !on && !ob) {
            if (!or_ && op == 1) {
                score_out = eval_kqkp(strong, pos, pawn_eg, queen_eg);
                return true;
            }
            if (or_ == 1 && !op) {
                score_out = eval_kqkr(strong, pos, rook_eg, queen_eg);
                return true;
            }
        }
        if (!ap && an == 2 && !ab && !ar && !aq && !on && !ob && !or_ && !oq && op == 1) {
            score_out = eval_knnkp(strong, pos, pawn_eg, knight_eg);
            return true;
        }
    }

    if (b_npm == 0 && bp == 0 && w_npm >= rook_mg) {
        score_out = eval_kxk(0, pos, pawn_eg, knight_eg, bishop_eg, rook_eg, queen_eg);
        return true;
    }
    if (w_npm == 0 && wp == 0 && b_npm >= rook_mg) {
        score_out = eval_kxk(1, pos, pawn_eg, knight_eg, bishop_eg, rook_eg, queen_eg);
        return true;
    }
    score_out = 0;
    return false;
}

int32_t get_endgame_scale_factor(const Position& pos, int32_t eg_score,
                                 int32_t wp, int32_t wn, int32_t wb, int32_t wr, int32_t wq,
                                 int32_t bp, int32_t bn, int32_t bb, int32_t br, int32_t bq,
                                 int wk_sq, int bk_sq) {
    const int32_t w_mm = wn + wb + wr + wq, b_mm = bn + bb + br + bq;
    const int strong_side = eg_score > 0 ? 0 : 1;
    const int32_t pawn_cnt_strong = strong_side == 0 ? wp : bp;

    if (w_mm <= 1 && b_mm <= 1) {
        const int32_t spec = specialized_scale_factor(pos, strong_side, wp, wn, wb, wr, wq,
                                                      bp, bn, bb, br, bq, w_mm, b_mm, wk_sq, bk_sq);
        if (spec >= 0) return spec;
    }

    if (pawn_cnt_strong == 0) {
        const int32_t npm_w = wn * 310 + wb * 340 + wr * 530 + wq * 950;
        const int32_t npm_b = bn * 310 + bb * 340 + br * 530 + bq * 950;
        const int32_t npm_strong = strong_side == 0 ? npm_w : npm_b;
        const int32_t npm_weak = strong_side == 0 ? npm_b : npm_w;
        if (npm_strong - npm_weak <= 340) {
            if (npm_strong < 530) return gen::SCALE_FACTOR_DRAW;
            return npm_weak <= 340 ? 4 : 14;
        }
    }

    const bool is_ocb = wb == 1 && bb == 1 && opposite_colors(lsb(pos.pieces[2]), lsb(pos.pieces[8]));
    const int32_t sf = (is_ocb && !wn && !bn && !wr && !br && !wq && !bq)
                           ? 22
                           : std::min(gen::SCALE_FACTOR_NORMAL, 36 + (is_ocb ? 2 : 7) * pawn_cnt_strong);
    return pos.halfmove > 12 ? std::max(0, sf - (pos.halfmove - 12) / 4) : sf;
}
