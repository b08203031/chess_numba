// HCE v8 Structural Architecture Upgrades (enabled when HAS_HCE_V8_STRUCTURAL is defined).
// Two orthogonal structural tiers layered cleanly on top of official v5b:
//   Tier 1: King-Relative Horizontally-Mirrored Piece-Square Tables (Mini-HalfKP in L1 SWAR):
//     - OWN_KPST_P[2][48]   : own pawns mirrored to own king side (center vs wing king bucket)
//     - ENE_KPST_P[2][48]   : own pawns mirrored to enemy king side (center vs wing king bucket)
//     - OWN_KPST_NP[4][64]  : own N/B/R/Q mirrored to own king side
//     - ENE_KPST_NP[4][64]  : own N/B/R/Q mirrored to enemy king side
//     - KING_REL_K[64]      : own king mirrored to enemy king side (same/opp castling & EG race)
//   Tier 2: 45 Original Non-Linear & Structural Chess Features (king virtual mobility & attacker
//     product, queen contact check, king defenders, bishop king x-ray, OCB middlegame attack,
//     rank-indexed free/attacked/blocked passers, connected passers, rook king cutoff, uncontested
//     & central outposts, connected rooks, uncontested open file, RQ battery, rook on weak pawn,
//     loose pieces, pinned+attacked, multi-hanging, continuous enemy-half control, development lag,
//     early queen sortie, pawn islands, doubled-isolated, wing majority, phase-separated N/R pawn
//     scaling, bishop pair vs no bishop).
// Self-contained under cpp_engine/src/; never active in official v5b or legacy builds.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#include "bitboard.h"
#include "pawns.h"
#include "position.h"
#include "tables_generated.h"

namespace hce_v8 {

enum V8StructId : int {
    // Group 1: Non-Linear King Safety & Attack Geometry
    V8_KING_VIRTUAL_MOB_Q = 0,
    V8_KING_VIRTUAL_MOB_R = 1,
    V8_KING_EXPOSURE_X_ATT = 2,
    V8_QUEEN_CONTACT_CHECK = 3,
    V8_KING_DEFENDERS_MINOR = 4,
    V8_KING_DEFENDERS_MAJOR = 5,
    V8_MULTI_ATT_SYNERGY = 6,
    V8_BISHOP_KING_XRAY = 7,
    V8_OCB_MG_ATTACK = 8,

    // Group 2: Deep Passed-Pawn Structure
    V8_PASS_FREE_SAFE_R3 = 9,
    V8_PASS_FREE_SAFE_R4 = 10,
    V8_PASS_FREE_SAFE_R5 = 11,
    V8_PASS_FREE_SAFE_R6 = 12,
    V8_PASS_FREE_ATT_R3 = 13,
    V8_PASS_FREE_ATT_R4 = 14,
    V8_PASS_FREE_ATT_R5 = 15,
    V8_PASS_FREE_ATT_R6 = 16,
    V8_PASS_BLOCKED_R3 = 17,
    V8_PASS_BLOCKED_R4 = 18,
    V8_PASS_BLOCKED_R5 = 19,
    V8_PASS_BLOCKED_R6 = 20,
    V8_CONNECTED_PASSERS = 21,
    V8_ROOK_CUTOFF_KING = 22,

    // Group 3: Piece Activity, Outposts & Tactical Liabilities
    V8_UNCONTESTED_OUTPOST_N = 23,
    V8_UNCONTESTED_OUTPOST_B = 24,
    V8_CENTRAL_OUTPOST_N = 25,
    V8_CENTRAL_OUTPOST_B = 26,
    V8_CONNECTED_ROOKS = 27,
    V8_ROOK_OPEN_UNCONTESTED = 28,
    V8_RQ_BATTERY_OPEN = 29,
    V8_ROOK_ON_WEAK_PAWN = 30,
    V8_LOOSE_MINOR = 31,
    V8_LOOSE_MAJOR = 32,
    V8_PINNED_ATTACKED = 33,
    V8_MULTI_HANGING = 34,
    V8_ENEMY_HALF_CONTROL = 35,

    // Group 4: Pawn Structure, Development & Phase-Separated Material Synergy
    V8_UNDEVELOPED_MINORS = 36,
    V8_EARLY_QUEEN_OUT = 37,
    V8_PAWN_ISLANDS = 38,
    V8_DOUBLED_ISOLATED = 39,
    V8_WING_MAJORITY = 40,
    V8_CENTER_PAWN_SAFE = 41,
    V8_KNIGHT_PAWN_SCALE = 42,
    V8_ROOK_PAWN_SCALE = 43,
    V8_BISHOP_PAIR_VS_NO_B = 44,

    V8_COUNT = 45,
};

struct V8StructVec {
    int32_t v[V8_COUNT] = {};
};

struct V8SideInput {
    Bitboard own_att;
    Bitboard own_att2;
    Bitboard n_att;
    Bitboard b_att;
    Bitboard r_att;
    Bitboard q_att;
    Bitboard own_out;
    Bitboard own_pa;
    Bitboard own_passed;
    Bitboard own_pin;
    Bitboard own_weak;         // own pieces attacked by enemy & not strongly defended
    Bitboard own_non_p;        // own N|B|R|Q
    Bitboard q_sc_against_me;  // enemy safe queen check squares against own king
    int32_t att_cnt_against_me;
    int32_t flank_att_against_me;
};

inline uint8_t pawn_file_mask_u8(Bitboard p) {
    p |= p >> 32;
    p |= p >> 16;
    p |= p >> 8;
    return uint8_t(p);
}

template <bool IS_W>
inline void eval_v8_struct_side(const Position& pos, int own_ksq, int e_ksq,
                                const V8SideInput& own_in, const V8SideInput& ene_in,
                                bool is_ocb, int32_t total_pawns,
                                int32_t out[V8_COUNT]) {
    constexpr int OFF = IS_W ? 0 : 6;
    constexpr int E_OFF = IS_W ? 6 : 0;

    const Bitboard* pb = pos.pieces;
    const Bitboard f_p = pb[OFF + PAWN], f_n = pb[OFF + KNIGHT], f_b = pb[OFF + BISHOP];
    const Bitboard f_r = pb[OFF + ROOK], f_q = pb[OFF + QUEEN];
    const Bitboard e_p = pb[E_OFF + PAWN], e_n = pb[E_OFF + KNIGHT], e_b = pb[E_OFF + BISHOP];
    const Bitboard e_r = pb[E_OFF + ROOK], e_q = pb[E_OFF + QUEEN];
    const Bitboard all_occ = pos.occ[2];
    const Bitboard all_pawns = f_p | e_p;

    // -------------------------------------------------------------------------
    // Group 1: Non-Linear King Safety & Attack Geometry
    // -------------------------------------------------------------------------
    if (e_q | e_r) {
        const Bitboard kmob_bb = rook_attacks(own_ksq, all_pawns) | bishop_attacks(own_ksq, all_pawns);
        const int32_t kmob = popcount(kmob_bb);
        if (e_q) {
            out[V8_KING_VIRTUAL_MOB_Q] += kmob;
            if (own_in.att_cnt_against_me >= 2) {
                out[V8_KING_EXPOSURE_X_ATT] += (own_in.att_cnt_against_me * std::min<int32_t>(12, kmob)) >> 2;
            }
            constexpr Bitboard OWN_HOME_3 = IS_W ? 0x0000000000FFFFFFULL : 0xFFFFFF0000000000ULL;
            const Bitboard own_kflank_home = gen::KING_FLANKS[own_ksq & 7] & OWN_HOME_3;
            const Bitboard own_kadj = KING_ATTACKS[own_ksq];
            const Bitboard own_kz = KING_ZONES[own_ksq];
            int32_t min_def = popcount((f_n | f_b) & own_kflank_home);
            if (own_in.b_att & own_kadj) ++min_def;
            out[V8_KING_DEFENDERS_MINOR] += min_def;
            out[V8_KING_DEFENDERS_MAJOR] += popcount((f_r | f_q) & own_kz) +
                                            ((own_in.q_att & own_kadj) ? 1 : 0);
        } else {
            out[V8_KING_VIRTUAL_MOB_R] += kmob;
        }
    }

    // Queen contact safe check against enemy king (supported by own_att2)
    if (ene_in.q_sc_against_me) {
        const Bitboard q_contact = ene_in.q_sc_against_me & KING_ATTACKS[e_ksq] & own_in.own_att2;
        if (q_contact) out[V8_QUEEN_CONTACT_CHECK] += popcount(q_contact);
    }

    // Non-linear multi-attacker burst against enemy king when we have a Queen
    if (f_q && ene_in.att_cnt_against_me >= 3) {
        out[V8_MULTI_ATT_SYNERGY] += ene_in.att_cnt_against_me - 2;
    }

    // Bishop X-ray diagonal aiming at enemy king (<=1 pawn between)
    const Bitboard b_on_kdiag = f_b & BISHOP_RAYS[e_ksq];
    if (b_on_kdiag) {
        for (Bitboard t = b_on_kdiag; t; t &= t - 1) {
            const int sq = lsb(t);
            const Bitboard between_p = SQUARES_BETWEEN[sq][e_ksq] & all_pawns;
            if (!more_than_one(between_p)) out[V8_BISHOP_KING_XRAY] += 1;
        }
    }

    // Opposite-Colored Bishops Middlegame Attack Boost
    if (is_ocb && (f_q | f_r)) {
        out[V8_OCB_MG_ATTACK] += ene_in.flank_att_against_me;
    }

    // -------------------------------------------------------------------------
    // Group 2: Deep Passed-Pawn Structure
    // -------------------------------------------------------------------------
    const Bitboard f_passed = own_in.own_passed;
    if (f_passed) {
        const bool rook_eg = (f_r != 0) && !(f_q | e_q);
        const int e_kf = e_ksq & 7;
        const int e_kr_rel = IS_W ? (7 - (e_ksq >> 3)) : (e_ksq >> 3);  // 0 = enemy back rank
        for (Bitboard t = f_passed; t; t &= t - 1) {
            const int sq = lsb(t);
            const int rr = IS_W ? (sq >> 3) : (7 - (sq >> 3));
            if (rr >= 3 && rr <= 6) {
                const int idx = rr - 3;
                const int block_sq = IS_W ? (sq + 8) : (sq - 8);
                const Bitboard block_bb = sq_bb(block_sq);
                if (all_occ & block_bb) {
                    out[V8_PASS_BLOCKED_R3 + idx] += 1;
                } else if (ene_in.own_att & block_bb) {
                    out[V8_PASS_FREE_ATT_R3 + idx] += 1;
                } else {
                    out[V8_PASS_FREE_SAFE_R3 + idx] += 1;
                }
            }
            if (rr >= 2) {
                const Bitboard sup_mask = IS_W ? WHITE_SUPPORT_MASK[sq] : BLACK_SUPPORT_MASK[sq];
                if (f_passed & (PHALANX_MASK[sq] | sup_mask)) {
                    out[V8_CONNECTED_PASSERS] += (rr - 1);
                }
            }
            if (rook_eg && rr >= 3) {
                const int pf = sq & 7;
                bool cut = false;
                for (Bitboard tr = f_r; tr && !cut; tr &= tr - 1) {
                    const int rsq = lsb(tr);
                    const int rf = rsq & 7;
                    const int rr_rk = IS_W ? (rsq >> 3) : (7 - (rsq >> 3));
                    if ((rf > pf && rf < e_kf) || (rf < pf && rf > e_kf)) {
                        cut = true;
                    } else if (e_kr_rel <= 1 && rr_rk == 6) {
                        cut = true;
                    }
                }
                if (cut) out[V8_ROOK_CUTOFF_KING] += 1;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Group 3: Piece Activity, Outposts & Tactical Liabilities
    // -------------------------------------------------------------------------
    constexpr Bitboard NON_RIM_FILES = 0x7E7E7E7E7E7E7E7EULL;
    constexpr Bitboard OUTPOST_RANKS_456 = IS_W ? 0x0000FFFFFF000000ULL : 0x000000FFFFFF0000ULL;
    const Bitboard good_out = own_in.own_out & NON_RIM_FILES & OUTPOST_RANKS_456;
    if (good_out) {
        const Bitboard n_out = f_n & good_out;
        const Bitboard b_out = f_b & good_out;
        if (n_out) {
            out[V8_CENTRAL_OUTPOST_N] += popcount(n_out & CENTER_FILES);
            if (!e_n) {
                for (Bitboard t = n_out; t; t &= t - 1) {
                    const Bitboard sq_b = t & (~t + 1ULL);
                    const Bitboard sq_col = (sq_b & gen::DARK_SQUARES) ? gen::DARK_SQUARES : gen::LIGHT_SQUARES;
                    if (!(e_b & sq_col)) out[V8_UNCONTESTED_OUTPOST_N] += 1;
                }
            }
        }
        if (b_out) {
            out[V8_CENTRAL_OUTPOST_B] += popcount(b_out & CENTER_FILES);
            if (!e_n) {
                for (Bitboard t = b_out; t; t &= t - 1) {
                    const Bitboard sq_b = t & (~t + 1ULL);
                    const Bitboard sq_col = (sq_b & gen::DARK_SQUARES) ? gen::DARK_SQUARES : gen::LIGHT_SQUARES;
                    if (!(e_b & sq_col)) out[V8_UNCONTESTED_OUTPOST_B] += 1;
                }
            }
        }
    }

    // Rook coordination & file targets
    const uint8_t f_fm = pawn_file_mask_u8(f_p);
    const uint8_t e_fm = pawn_file_mask_u8(e_p);
    if (f_r) {
        if (more_than_one(f_r)) {
            const int r1 = lsb(f_r);
            const int r2 = lsb(f_r & (f_r - 1));
            if (rook_attacks(r1, all_occ) & sq_bb(r2)) out[V8_CONNECTED_ROOKS] += 1;
        }
        const uint8_t open_u8 = uint8_t(~(f_fm | e_fm));
        const uint8_t semi_u8 = uint8_t(~f_fm & e_fm);
        const Bitboard e_unsup = e_p & ~ene_in.own_pa;
        for (Bitboard t = f_r; t; t &= t - 1) {
            const int rf = lsb(t) & 7;
            const uint8_t fbit = uint8_t(1u << rf);
            const Bitboard fm = FILE_MASKS[rf];
            if (open_u8 & fbit) {
                if (!(e_r & fm)) out[V8_ROOK_OPEN_UNCONTESTED] += 1;
                if (f_q & fm) out[V8_RQ_BATTERY_OPEN] += 1;
            } else if (semi_u8 & fbit) {
                if (f_q & fm) out[V8_RQ_BATTERY_OPEN] += 1;
                if (e_unsup & fm) out[V8_ROOK_ON_WEAK_PAWN] += 1;
            }
        }
    }

    // Loose / undefended pieces ("LPDO")
    const Bitboard loose = own_in.own_non_p & ~own_in.own_att;
    if (loose) {
        out[V8_LOOSE_MINOR] += popcount(loose & (f_n | f_b));
        out[V8_LOOSE_MAJOR] += popcount(loose & (f_r | f_q));
    }

    // Pinned friendly piece attacked by enemy
    if (own_in.own_pin & ene_in.own_att) {
        out[V8_PINNED_ATTACKED] += popcount(own_in.own_pin & ene_in.own_att);
    }

    // Multiple enemy hanging / weak pieces (fork / overload pressure)
    const Bitboard e_hang = ene_in.own_weak & (~ene_in.own_att | (ene_in.own_non_p & own_in.own_att2));
    if (more_than_one(e_hang)) {
        out[V8_MULTI_HANGING] += 1;
    }

    // Smooth safe control of enemy half (active across ALL phases, unlike hard-threshold space)
    constexpr Bitboard ENEMY_HALF_MASK = IS_W ? 0x0000FFFF00000000ULL : 0x00000000FFFF0000ULL;
    const Bitboard safe_eh = ENEMY_HALF_MASK & own_in.own_att & ~ene_in.own_pa & (~ene_in.own_att | own_in.own_att2);
    out[V8_ENEMY_HALF_CONTROL] += popcount(safe_eh);

    // -------------------------------------------------------------------------
    // Group 4: Pawn Structure, Development & Phase-Separated Material Synergy
    // -------------------------------------------------------------------------
    constexpr Bitboard HOME_MINORS_N = IS_W ? (sq_bb(1) | sq_bb(6)) : (sq_bb(57) | sq_bb(62));
    constexpr Bitboard HOME_MINORS_B = IS_W ? (sq_bb(2) | sq_bb(5)) : (sq_bb(58) | sq_bb(61));
    const int32_t undev = popcount(f_n & HOME_MINORS_N) + popcount(f_b & HOME_MINORS_B);
    out[V8_UNDEVELOPED_MINORS] += undev;
    if (undev >= 2 && f_q) {
        constexpr Bitboard HOME_Q_RANKS = IS_W ? 0x000000000000FFFFULL : 0xFFFF000000000000ULL;
        if (f_q & ~HOME_Q_RANKS) out[V8_EARLY_QUEEN_OUT] += 1;
    }

    // Pawn islands & doubled-isolated (zero loops!)
    if (f_p) {
        const uint8_t isl_starts = uint8_t(f_fm & uint8_t(~(f_fm << 1)));
        out[V8_PAWN_ISLANDS] += popcount(uint64_t(isl_starts));
        const uint8_t iso_u8 = uint8_t(f_fm & uint8_t(~(f_fm << 1)) & uint8_t(~(f_fm >> 1)));
        if (iso_u8) {
            const Bitboard iso_bb = uint64_t(iso_u8) * 0x0101010101010101ULL;
            out[V8_DOUBLED_ISOLATED] += popcount(f_p & iso_bb) - popcount(uint64_t(iso_u8));
        }
    }

    // Wing pawn majority (strictly more pawns on a contested wing with no opposing passer there)
    {
        const int32_t f_qs = popcount(f_p & gen::QUEEN_SIDE_BB);
        const int32_t e_qs = popcount(e_p & gen::QUEEN_SIDE_BB);
        if (e_qs > 0 && f_qs > e_qs && !(ene_in.own_passed & gen::QUEEN_SIDE_BB)) out[V8_WING_MAJORITY] += 1;
        const int32_t f_ks = popcount(f_p & gen::KING_SIDE_BB);
        const int32_t e_ks = popcount(e_p & gen::KING_SIDE_BB);
        if (e_ks > 0 && f_ks > e_ks && !(ene_in.own_passed & gen::KING_SIDE_BB)) out[V8_WING_MAJORITY] += 1;
    }

    // Safe central pawns on d4/e4/d5/e5 defended by a friendly pawn
    constexpr Bitboard CENTER4 = 0x0000001818000000ULL;
    out[V8_CENTER_PAWN_SAFE] += popcount(f_p & CENTER4 & own_in.own_pa);

    // Phase-separated openness scaling (MG & EG independent!)
    out[V8_KNIGHT_PAWN_SCALE] += popcount(f_n) * (total_pawns - 8);
    out[V8_ROOK_PAWN_SCALE] += popcount(f_r) * (8 - total_pawns);
    if (more_than_one(f_b) && !e_b) {
        out[V8_BISHOP_PAIR_VS_NO_B] += 1;
    }
}

inline void compute_v8_struct_features(const Position& pos, int w_ksq, int b_ksq,
                                       const V8SideInput& w_in, const V8SideInput& b_in,
                                       int32_t total_pawns, V8StructVec& diff_out) {
    const Bitboard wb = pos.pieces[2], bb = pos.pieces[8];
    const bool is_ocb = (wb != 0 && bb != 0 && !more_than_one(wb) && !more_than_one(bb)) &&
                        ((((lsb(wb) & 7) + (lsb(wb) >> 3)) & 1) !=
                         (((lsb(bb) & 7) + (lsb(bb) >> 3)) & 1));
    int32_t wv[V8_COUNT] = {}, bv[V8_COUNT] = {};
    eval_v8_struct_side<true>(pos, w_ksq, b_ksq, w_in, b_in, is_ocb, total_pawns, wv);
    eval_v8_struct_side<false>(pos, b_ksq, w_ksq, b_in, w_in, is_ocb, total_pawns, bv);
    for (int i = 0; i < V8_COUNT; ++i) diff_out.v[i] = wv[i] - bv[i];
}

#ifdef HAS_HCE_V8_STRUCTURAL
// v11 4-bucket King geometry (vertical-perspective rel_ksq + horizontal-mirrored file):
//   0: castled back-rank wing (rank 1-2, file g/h or a/b)
//   1: center / uncastled back-rank (rank 1-2, file c/d/e/f)
//   2: mid-active king (rank 3-4)
//   3: deep endgame king (rank 5-8)
inline constexpr int v11_king_bucket(int rel_ksq, int flip) {
    const int kr = rel_ksq >> 3;
    const int kf_m = (rel_ksq & 7) ^ flip;
    if (kr <= 1) return (kf_m >= 6) ? 0 : 1;
    return (kr <= 3) ? 2 : 3;
}

// Tier 1: Ultra-fast L1 SWAR evaluation of King-Relative Mirrored Piece-Square Tables.
template <bool IS_W>
inline uint64_t eval_v8_kpst_side(const Position& pos, int own_ksq, int e_ksq) {
    constexpr int OFF = IS_W ? 0 : 6;
    const int own_kf = own_ksq & 7;
    const int e_kf = e_ksq & 7;
    const int own_flip = (own_kf >= 4) ? 0 : 7;
    const int ene_flip = (e_kf >= 4) ? 0 : 7;

    uint64_t acc = 0;
#ifdef HAS_HCE_V11_KING_BUCKETS
    const int own_rel_ksq = IS_W ? own_ksq : (own_ksq ^ 56);
    const int ene_rel_ksq = IS_W ? (e_ksq ^ 56) : e_ksq;
    const int own_kb = v11_king_bucket(own_rel_ksq, own_flip);
    const int ene_kb = v11_king_bucket(ene_rel_ksq, ene_flip);
    // Pawns (relative ranks 1..6 -> index 0..47)
    const uint64_t* own_pt = gen::V11_OWN_KPST_P_SWAR[own_kb];
    const uint64_t* ene_pt = gen::V11_ENE_KPST_P_SWAR[ene_kb];
    for (Bitboard t = pos.pieces[OFF + PAWN]; t; t &= t - 1) {
        const int rsq = IS_W ? lsb(t) : (lsb(t) ^ 56);
        acc += own_pt[(rsq ^ own_flip) - 8];
        acc += ene_pt[(rsq ^ ene_flip) - 8];
    }
    // Non-pawn pieces N, B, R, Q (pt_idx 0..3)
    for (int pt = 0; pt < 4; ++pt) {
        const uint64_t* own_nt = gen::V11_OWN_KPST_NP_SWAR[own_kb][pt];
        const uint64_t* ene_nt = gen::V11_ENE_KPST_NP_SWAR[ene_kb][pt];
        for (Bitboard t = pos.pieces[OFF + 1 + pt]; t; t &= t - 1) {
            const int rsq = IS_W ? lsb(t) : (lsb(t) ^ 56);
            acc += own_nt[rsq ^ own_flip];
            acc += ene_nt[rsq ^ ene_flip];
        }
    }
    // King-to-enemy-king mirrored square (4 enemy-king buckets)
    acc += gen::V11_KING_REL_K_SWAR[ene_kb][own_rel_ksq ^ ene_flip];
#else
    const int own_kb = ((own_kf ^ own_flip) >= 5) ? 1 : 0;
    const int ene_kb = ((e_kf ^ ene_flip) >= 5) ? 1 : 0;

    // Pawns (relative ranks 1..6 -> index 0..47)
    const uint64_t* own_pt = gen::V8_OWN_KPST_P_SWAR[own_kb];
    const uint64_t* ene_pt = gen::V8_ENE_KPST_P_SWAR[ene_kb];
    for (Bitboard t = pos.pieces[OFF + PAWN]; t; t &= t - 1) {
        const int rsq = IS_W ? lsb(t) : (lsb(t) ^ 56);
        acc += own_pt[(rsq ^ own_flip) - 8];
        acc += ene_pt[(rsq ^ ene_flip) - 8];
    }
    // Non-pawn pieces N, B, R, Q (pt_idx 0..3)
    for (int pt = 0; pt < 4; ++pt) {
        const uint64_t* own_nt = gen::V8_OWN_KPST_NP_SWAR[pt];
        const uint64_t* ene_nt = gen::V8_ENE_KPST_NP_SWAR[pt];
        for (Bitboard t = pos.pieces[OFF + 1 + pt]; t; t &= t - 1) {
            const int rsq = IS_W ? lsb(t) : (lsb(t) ^ 56);
            acc += own_nt[rsq ^ own_flip];
            acc += ene_nt[rsq ^ ene_flip];
        }
    }
    // King-to-enemy-king mirrored square (same/opp-side castling & EG race)
    const int own_k_rsq = IS_W ? own_ksq : (own_ksq ^ 56);
    acc += gen::V8_KING_REL_K_SWAR[own_k_rsq ^ ene_flip];
#endif
    return acc;
}

inline void eval_v8_add_scores(const Position& pos, int w_ksq, int b_ksq,
                               const V8SideInput& w_in, const V8SideInput& b_in,
                               int32_t total_pawns, int32_t& mg_score, int32_t& eg_score) {
    // Tier 1: King-Relative Mirrored Piece-Square Tables (pure L1 SWAR lookups, ~12 ns)
    const uint64_t w_kpst = eval_v8_kpst_side<true>(pos, w_ksq, b_ksq);
    const uint64_t b_kpst = eval_v8_kpst_side<false>(pos, b_ksq, w_ksq);
    int32_t w_mg = 0, w_eg = 0, b_mg = 0, b_eg = 0;
    unpack_swar(w_kpst, w_mg, w_eg);
    unpack_swar(b_kpst, b_mg, b_eg);
    mg_score += w_mg - b_mg;
    eg_score += w_eg - b_eg;

    // Tier 2: Compile-time fast path — only evaluates active nonzero structural features (~3 ns)
    constexpr bool ANY_HEAVY_KS =
        (gen::V8_STRUCT_MG[V8_KING_VIRTUAL_MOB_Q] != 0) || (gen::V8_STRUCT_MG[V8_KING_VIRTUAL_MOB_R] != 0) ||
        (gen::V8_STRUCT_MG[V8_KING_EXPOSURE_X_ATT] != 0) || (gen::V8_STRUCT_MG[V8_QUEEN_CONTACT_CHECK] != 0) ||
        (gen::V8_STRUCT_MG[V8_KING_DEFENDERS_MINOR] != 0) || (gen::V8_STRUCT_MG[V8_KING_DEFENDERS_MAJOR] != 0) ||
        (gen::V8_STRUCT_MG[V8_MULTI_ATT_SYNERGY] != 0) || (gen::V8_STRUCT_MG[V8_BISHOP_KING_XRAY] != 0) ||
        (gen::V8_STRUCT_MG[V8_OCB_MG_ATTACK] != 0) || (gen::V8_STRUCT_MG[V8_CONNECTED_ROOKS] != 0) ||
        (gen::V8_STRUCT_EG[V8_CONNECTED_ROOKS] != 0) || (gen::V8_STRUCT_EG[V8_ROOK_CUTOFF_KING] != 0);

    if constexpr (ANY_HEAVY_KS) {
        V8StructVec v8{};
        compute_v8_struct_features(pos, w_ksq, b_ksq, w_in, b_in, total_pawns, v8);
        for (int i = 0; i < V8_COUNT; ++i) {
            if (gen::V8_STRUCT_MG[i] != 0) mg_score += v8.v[i] * gen::V8_STRUCT_MG[i];
            if (gen::V8_STRUCT_EG[i] != 0) eg_score += v8.v[i] * gen::V8_STRUCT_EG[i];
        }
    } else {
        auto eval_lean = [&](auto is_w_tag, const V8SideInput& own_in, const V8SideInput& ene_in,
                             int32_t& smg, int32_t& seg) {
            constexpr bool IS_W = decltype(is_w_tag)::value;
            constexpr int OFF = IS_W ? 0 : 6;
            constexpr int E_OFF = IS_W ? 6 : 0;
            const Bitboard* pb = pos.pieces;
            const Bitboard f_p = pb[OFF + PAWN], f_n = pb[OFF + KNIGHT], f_b = pb[OFF + BISHOP];
            const Bitboard f_r = pb[OFF + ROOK], f_q = pb[OFF + QUEEN];
            const Bitboard e_p = pb[E_OFF + PAWN], e_n = pb[E_OFF + KNIGHT], e_b = pb[E_OFF + BISHOP];
            const Bitboard all_occ = pos.occ[2];

            // 7th-rank passed pawn free-safe vs blocked
            constexpr Bitboard R6_MASK = IS_W ? RANK_7 : RANK_2;
            Bitboard p6 = own_in.own_passed & R6_MASK;
            if (p6) {
                for (; p6; p6 &= p6 - 1) {
                    const int sq = lsb(p6);
                    const Bitboard block_bb = sq_bb(IS_W ? (sq + 8) : (sq - 8));
                    if (all_occ & block_bb) {
                        smg += gen::V8_STRUCT_MG[V8_PASS_BLOCKED_R6];
                        seg += gen::V8_STRUCT_EG[V8_PASS_BLOCKED_R6];
                    } else if (!(ene_in.own_att & block_bb)) {
                        smg += gen::V8_STRUCT_MG[V8_PASS_FREE_SAFE_R6];
                        seg += gen::V8_STRUCT_EG[V8_PASS_FREE_SAFE_R6];
                    }
                }
            }

            // Uncontested knight outpost & central bishop outpost
            constexpr Bitboard NON_RIM = 0x7E7E7E7E7E7E7E7EULL;
            constexpr Bitboard OUT_R456 = IS_W ? 0x0000FFFFFF000000ULL : 0x000000FFFFFF0000ULL;
            const Bitboard good_out = own_in.own_out & NON_RIM & OUT_R456;
            if (good_out) {
                if (!e_n) {
                    for (Bitboard t = f_n & good_out; t; t &= t - 1) {
                        const Bitboard sq_b = t & (~t + 1ULL);
                        const Bitboard col = (sq_b & gen::DARK_SQUARES) ? gen::DARK_SQUARES : gen::LIGHT_SQUARES;
                        if (!(e_b & col)) {
                            smg += gen::V8_STRUCT_MG[V8_UNCONTESTED_OUTPOST_N];
                            seg += gen::V8_STRUCT_EG[V8_UNCONTESTED_OUTPOST_N];
                        }
                    }
                }
                const int32_t cb = popcount(f_b & good_out & CENTER_FILES);
                if (cb) {
                    smg += cb * gen::V8_STRUCT_MG[V8_CENTRAL_OUTPOST_B];
                    seg += cb * gen::V8_STRUCT_EG[V8_CENTRAL_OUTPOST_B];
                }
            }

            // Pawn file mask shared by Rook-on-weak-pawn & Doubled-isolated
            const uint8_t f_fm = pawn_file_mask_u8(f_p);
            if (f_r) {
                const uint8_t e_fm = pawn_file_mask_u8(e_p);
                const uint8_t semi_u8 = uint8_t(~f_fm & e_fm);
                if (semi_u8) {
                    const Bitboard e_unsup = e_p & ~ene_in.own_pa;
                    for (Bitboard t = f_r; t; t &= t - 1) {
                        const int rf = lsb(t) & 7;
                        if ((semi_u8 & uint8_t(1u << rf)) && (e_unsup & FILE_MASKS[rf])) {
                            smg += gen::V8_STRUCT_MG[V8_ROOK_ON_WEAK_PAWN];
                            seg += gen::V8_STRUCT_EG[V8_ROOK_ON_WEAK_PAWN];
                        }
                    }
                }
            }
            if (f_p) {
                const uint8_t iso_u8 = uint8_t(f_fm & uint8_t(~(f_fm << 1)) & uint8_t(~(f_fm >> 1)));
                if (iso_u8) {
                    const int32_t di = popcount(f_p & (uint64_t(iso_u8) * 0x0101010101010101ULL)) -
                                       popcount(uint64_t(iso_u8));
                    if (di) {
                        smg += di * gen::V8_STRUCT_MG[V8_DOUBLED_ISOLATED];
                        seg += di * gen::V8_STRUCT_EG[V8_DOUBLED_ISOLATED];
                    }
                }
            }

            // Early Queen sortie
            if (f_q) {
                constexpr Bitboard HOME_Q = IS_W ? 0x000000000000FFFFULL : 0xFFFF000000000000ULL;
                if (f_q & ~HOME_Q) {
                    constexpr Bitboard HN = IS_W ? (sq_bb(1) | sq_bb(6)) : (sq_bb(57) | sq_bb(62));
                    constexpr Bitboard HB = IS_W ? (sq_bb(2) | sq_bb(5)) : (sq_bb(58) | sq_bb(61));
                    if (popcount(f_n & HN) + popcount(f_b & HB) >= 2) {
                        smg += gen::V8_STRUCT_MG[V8_EARLY_QUEEN_OUT];
                    }
                }
            }

            // Bishop pair vs zero enemy bishops
            if (more_than_one(f_b) && !e_b) {
                smg += gen::V8_STRUCT_MG[V8_BISHOP_PAIR_VS_NO_B];
                seg += gen::V8_STRUCT_EG[V8_BISHOP_PAIR_VS_NO_B];
            }
        };
        int32_t tw_mg = 0, tw_eg = 0, tb_mg = 0, tb_eg = 0;
        eval_lean(std::true_type{}, w_in, b_in, tw_mg, tw_eg);
        eval_lean(std::false_type{}, b_in, w_in, tb_mg, tb_eg);
        mg_score += tw_mg - tb_mg;
        eg_score += tw_eg - tb_eg;
    }
}
#endif  // HAS_HCE_V8_STRUCTURAL

}  // namespace hce_v8
