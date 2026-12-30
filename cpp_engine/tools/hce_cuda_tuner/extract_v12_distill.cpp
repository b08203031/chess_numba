// Multi-threaded streaming C++ AVX2 unified feature extractor for HCE v10 Final Offline Tuning.
// Extracts 2,671 exact linear static features on top of official v5b in compact 4-byte/nnz CSR
// (uint16_t idx + int16_t round(val * 256)) using 500k-row streaming chunks (<600 MB RAM):
//   [0..1078]    Core v5b static features (1,079 cols: Material, 736 asymmetric PST, Mobility,
//                Pawn, Outpost, Passed, Pieces/Coord EW, Shelter/Storm, Extra A1-A5)
//   [1079..1084] 6 static EW (PAWNLESS_FLANK_{MG,EG}, INIT_{OFF_MG,OFF_EG,PASS_EG,PAWN_EG})
//   [1085..1118] 34 THREAT_* linear weights (DEFAULT_EVAL_WEIGHTS[64..97])
//   [1119..2654] 1,536 Tier-1 King-Relative Mirrored Mini-HalfKP PSTs (v8b)
//   [2655..2670] 16 Tier-2 8 Pruned Lean Structural features (v8b MG+EG)
// Strictly freezes KING_DANGER, IMBALANCE_QUADRATIC, PASSED_PATH, SPACE, and TEMPO for SPSA.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "bitboard.h"
#include "endgame.h"
#include "eval.h"
#include "hce_redesign_eval.h"
#ifdef HAS_HCE_V8_STRUCTURAL
#include "hce_v8_structural.h"
#endif
#include "material.h"
#include "movegen.h"
#include "pawns.h"
#include "position.h"
#include "tables_generated.h"

namespace {

#pragma pack(push, 1)
struct BinPos {
    uint64_t pb[12];
    uint64_t occ[3];
    uint64_t gs[6];
    float wdl;
};
#pragma pack(pop)
static_assert(sizeof(BinPos) == 172, "BinPos must be 172 bytes");

#pragma pack(push, 1)
struct BinPosLabeled {
    uint64_t pb[12];
    uint64_t occ[3];
    uint64_t gs[6];
    float wdl;
    int32_t nnue_srch_w;
    int32_t nnue_stat_w;
    uint16_t nnue_depth;
    uint16_t label_flags;
};
#pragma pack(pop)
static_assert(sizeof(BinPosLabeled) == 184, "BinPosLabeled must be 184 bytes");

struct V11Meta {
    float wdl;
    int32_t base_hce;
    int32_t nnue_srch_w;
    int32_t nnue_stat_w;
    int16_t phase;
    int8_t sf;
    uint8_t flags;       // bit0=is_kp, bit1=has_castling, bit2=valid_nnue, bit3=quiet_best, bit4=is_mate
    uint16_t nnz;
    uint16_t nnue_depth;
};
static_assert(sizeof(V11Meta) == 24, "V11Meta must be 24 bytes");

constexpr int COL_MAT_MG = 0;         // 5
constexpr int COL_MAT_EG = 5;         // 5
constexpr int COL_PST_P_MG = 10;      // 48
constexpr int COL_PST_P_EG = 58;      // 48
constexpr int COL_PST_NP_MG = 106;    // 320
constexpr int COL_PST_NP_EG = 426;    // 320
constexpr int COL_MOB_MG = 746;       // 66
constexpr int COL_MOB_EG = 812;       // 66
constexpr int COL_PAWN_MG = 878;      // 12
constexpr int COL_PAWN_EG = 890;      // 12
constexpr int COL_OUT_MG = 902;       // 6
constexpr int COL_OUT_EG = 908;       // 6
constexpr int COL_PASS_MG = 914;      // 7
constexpr int COL_PASS_EG = 921;      // 7
constexpr int COL_PASS_SHARED = 928;  // 10
constexpr int COL_PC_MG = 938;        // 12
constexpr int COL_PC_EG = 950;        // 13
constexpr int COL_SHELTER_MG = 963;   // 28
constexpr int COL_STORM_MG = 991;     // 28
constexpr int COL_EXTRA_MG = 1019;    // 30
constexpr int COL_EXTRA_EG = 1049;    // 30
constexpr int COL_EW_STATIC = 1079;   // 6
constexpr int COL_THR_MG = 1085;      // 17
constexpr int COL_THR_EG = 1102;      // 17
constexpr int COL_OWN_P_MG = 1119;    // 4*48 = 192
constexpr int COL_OWN_P_EG = 1311;    // 192
constexpr int COL_ENE_P_MG = 1503;    // 192
constexpr int COL_ENE_P_EG = 1695;    // 192
constexpr int COL_OWN_NP_MG = 1887;   // 4*4*64 = 1024
constexpr int COL_OWN_NP_EG = 2911;   // 1024
constexpr int COL_ENE_NP_MG = 3935;   // 1024
constexpr int COL_ENE_NP_EG = 4959;   // 1024
constexpr int COL_KREL_MG = 5983;     // 4*64 = 256
constexpr int COL_KREL_EG = 6239;     // 256
constexpr int COL_V8T2_MG = 6495;     // 8
constexpr int COL_V8T2_EG = 6503;     // 8
constexpr int V11_NUM_COLS = 6511;

inline constexpr int v11_king_bucket(int rel_ksq, int flip) {
    const int kr = rel_ksq >> 3;
    const int kf_m = (rel_ksq & 7) ^ flip;
    if (kr <= 1) return (kf_m >= 6) ? 0 : 1;
    return (kr <= 3) ? 2 : 3;
}

inline uint8_t pawn_file_mask_u8(Bitboard p) {
    p |= p >> 32;
    p |= p >> 16;
    p |= p >> 8;
    return uint8_t(p);
}

inline void load_bin_pos(const BinPos& bp, Position& pos) {
    std::memcpy(pos.pieces, bp.pb, sizeof(pos.pieces));
    std::memcpy(pos.occ, bp.occ, sizeof(pos.occ));
    pos.side = int8_t(bp.gs[0]);
    pos.castling = uint8_t(bp.gs[1] & 15ULL);
    pos.ep = (bp.gs[2] < 64ULL) ? uint8_t(bp.gs[2]) : uint8_t(NO_SQ);
    pos.halfmove = int16_t(std::min<uint64_t>(255ULL, bp.gs[3]));
    std::memset(pos.mailbox, -1, 64);
    uint64_t psqt = 0, pkey = 0;
    for (int p = 0; p < 12; ++p) {
        for (Bitboard b = pos.pieces[p]; b; b &= b - 1) {
            const int sq = lsb(b);
            pos.mailbox[sq] = int8_t(p);
            psqt += gen::PST_PACKED[p][sq];
            if (p == 0 || p == 6) pkey ^= gen::PIECE_SQUARE_KEYS[p][sq];
        }
    }
    pos.psqt = psqt;
    pos.pawn_key = pkey;
    pos.key = pkey;
#ifdef HAS_HCE_V8_STRUCTURAL
    pos.kpst = pos.compute_kpst();
#endif
}

inline Bitboard king_blockers_local(Bitboard king_bb, int ksq, Bitboard all_occ,
                                    Bitboard e_bi, Bitboard e_rk, Bitboard e_q) {
    if (!king_bb) return 0;
    Bitboard snipers = (ROOK_RAYS[ksq] & (e_rk | e_q)) | (BISHOP_RAYS[ksq] & (e_bi | e_q));
    if (!snipers) return 0;
    Bitboard blockers = 0;
    const Bitboard occ_no_snipers = all_occ ^ snipers;
    for (; snipers; snipers &= snipers - 1) {
        const Bitboard b = SQUARES_BETWEEN[ksq][lsb(snipers)] & occ_no_snipers;
        if (b && !more_than_one(b)) blockers |= b;
    }
    return blockers;
}

inline int32_t side_king_pawn_prox_local(Bitboard pawns_bb, int ksq) {
    if (!pawns_bb) return 0;
    if (pawns_bb & KING_ATTACKS[ksq]) return 1;
    for (int d = 2; d <= 7; ++d)
        if (pawns_bb & KING_RING_MASKS[ksq][d]) return d;
    return 0;
}

template <int COLOR>
inline int32_t eval_shelter_mg_only(const Position& pos, int ksq, const int32_t* ew) {
    int32_t mg = ew[EW_SHELTER_BASE_MG];
    const int32_t blocked_mg = ew[EW_BLOCKED_STORM];
    const Bitboard rank_mask =
        (COLOR == 0 ? WHITE_FORWARD_RANKS[ksq] : BLACK_FORWARD_RANKS[ksq]) | RANK_MASKS[ksq >> 3];
    const Bitboard fp = pos.pieces[COLOR == 0 ? 0 : 6] & rank_mask;
    const Bitboard ep = pos.pieces[COLOR == 0 ? 6 : 0] & rank_mask;
    const int cf = std::max(1, std::min(6, ksq & 7));
    for (int f = cf - 1; f <= cf + 1; ++f) {
        const Bitboard fm = FILE_MASKS[f];
        const Bitboard ours = fp & fm, theirs = ep & fm;
        const int our_r = ours ? (COLOR == 0 ? (lsb(ours) >> 3) : (7 - (msb(ours) >> 3))) : 0;
        const int their_r = theirs ? (COLOR == 0 ? (lsb(theirs) >> 3) : (7 - (msb(theirs) >> 3))) : 0;
        const int d = f < 4 ? f : 7 - f;
        mg += gen::SHELTER_STRENGTH[d][our_r];
        if (our_r > 0 && our_r == their_r - 1) {
            if (their_r == 2) mg += blocked_mg;
        } else {
            mg += gen::UNBLOCKED_STORM[d][their_r];
        }
    }
    return mg;
}

template <int COLOR>
inline void add_shelter_features(const Position& pos, int ksq, uint32_t cr, int ks_f, int qs_f,
                                 int ks_sq, int qs_sq, const int32_t* ew, float sgn,
                                 float fv[V11_NUM_COLS]) {
    int best_sq = ksq;
    int32_t best_mg = eval_shelter_mg_only<COLOR>(pos, ksq, ew);
    if (cr & uint32_t(ks_f)) {
        const int32_t mg = eval_shelter_mg_only<COLOR>(pos, ks_sq, ew);
        if (mg > best_mg) { best_mg = mg; best_sq = ks_sq; }
    }
    if (cr & uint32_t(qs_f)) {
        const int32_t mg = eval_shelter_mg_only<COLOR>(pos, qs_sq, ew);
        if (mg > best_mg) { best_mg = mg; best_sq = qs_sq; }
    }
    const Bitboard rank_mask =
        (COLOR == 0 ? WHITE_FORWARD_RANKS[best_sq] : BLACK_FORWARD_RANKS[best_sq]) | RANK_MASKS[best_sq >> 3];
    const Bitboard fp = pos.pieces[COLOR == 0 ? 0 : 6] & rank_mask;
    const Bitboard ep = pos.pieces[COLOR == 0 ? 6 : 0] & rank_mask;
    const int cf = std::max(1, std::min(6, best_sq & 7));
    for (int f = cf - 1; f <= cf + 1; ++f) {
        const Bitboard fm = FILE_MASKS[f];
        const Bitboard ours = fp & fm, theirs = ep & fm;
        const int our_r = ours ? (COLOR == 0 ? (lsb(ours) >> 3) : (7 - (msb(ours) >> 3))) : 0;
        const int their_r = theirs ? (COLOR == 0 ? (lsb(theirs) >> 3) : (7 - (msb(theirs) >> 3))) : 0;
        const int d = f < 4 ? f : 7 - f;
        if (our_r <= 6) fv[COL_SHELTER_MG + d * 7 + our_r] += sgn;
        if (!(our_r > 0 && our_r == their_r - 1) && their_r <= 6) {
            fv[COL_STORM_MG + d * 7 + their_r] += sgn;
        }
    }
}

template <bool IS_W>
inline void count_pawn_features(Bitboard fp, Bitboard ep, int32_t mg_c[12], int32_t eg_c[12]) {
    constexpr int ENEMY_SIDE = IS_W ? 1 : 0;
    for (Bitboard t = fp; t; t &= t - 1) {
        const int sq = lsb(t), r = sq >> 3, f = sq & 7;
        const int rr = IS_W ? r : (7 - r);
        const int fwd_sq = IS_W ? (sq + 8) : (sq - 8);
        const int back_sq = IS_W ? (sq - 8) : (sq + 8);
        const Bitboard lever = ep & PAWN_ATTACKS[ENEMY_SIDE][sq];
        const Bitboard lever_push = ep & PAWN_ATTACKS[ENEMY_SIDE][fwd_sq];
        const Bitboard blocked = ep & sq_bb(fwd_sq);
        const Bitboard phalanx = fp & PHALANX_MASK[sq];
        const Bitboard support = fp & (IS_W ? WHITE_SUPPORT_MASK[sq] : BLACK_SUPPORT_MASK[sq]);
        const bool doubled = (fp & sq_bb(back_sq)) != 0;
        const Bitboard bwd_mask = IS_W ? WHITE_BWD_MASK[sq] : BLACK_BWD_MASK[sq];
        const bool backward = !(fp & bwd_mask) && (lever_push | blocked);
        const Bitboard fwd_file = IS_W ? WHITE_FORWARD_FILE[sq] : BLACK_FORWARD_FILE[sq];
        const bool opposed = (ep & fwd_file) != 0;

        if (support || phalanx) {
            const int32_t mult = 2 + (phalanx ? 1 : 0) - (opposed ? 1 : 0);
            const int32_t sc = popcount(support);
            if (rr >= 1 && rr <= 6) {
                mg_c[5 + (rr - 1)] += mult;
                eg_c[5 + (rr - 1)] += mult * (rr - 2);
            }
            mg_c[11] += sc;
            eg_c[11] += sc * (rr - 2);
        } else if (!(fp & ADJACENT_FILES[f])) {
            mg_c[0] += 1; eg_c[0] += 1;
            if (!opposed) { mg_c[3] += 1; eg_c[3] += 1; }
        } else if (backward) {
            mg_c[4] += 1; eg_c[4] += 1;
            if (!opposed) { mg_c[3] += 1; eg_c[3] += 1; }
        }
        if (!support) {
            if (doubled) { mg_c[1] += 1; eg_c[1] += 1; }
            if (popcount(lever) > 1) { mg_c[2] += 1; eg_c[2] += 1; }
        }
    }
}

struct SOut {
    Bitboard att, att2, n_att, b_att, r_att, q_att;
    int32_t en_cnt, en_wt, en_k_cnt;
    int32_t mob_mg, mob_eg, mob_mg_pure, out_mg, out_eg;
};

template <bool IS_W>
void eval_side_mob_feat(const Position& pos, const EvalContext& ctx, const int32_t* ew,
                        int own_ksq, Bitboard e_kz, Bitboard e_kadj, Bitboard own_pin, Bitboard own_ma,
                        Bitboard own_out, Bitboard own_pa, Bitboard own_dpa, Bitboard own_k_adj,
                        Bitboard all_occ, Bitboard all_pawns, Bitboard bishop_xray_occ, Bitboard rk_xray,
                        Bitboard q_all, int32_t blk_c, int32_t own_pawn_cnt, float fv[V11_NUM_COLS], SOut& out) {
    constexpr int OFF = IS_W ? 0 : 6;
    constexpr int E_OFF = IS_W ? 6 : 0;
    constexpr int CR_MASK = IS_W ? 3 : 12;
    constexpr float SGN = IS_W ? 1.0f : -1.0f;

    const Bitboard* pb = pos.pieces;
    const Bitboard own_pawns = pb[OFF + PAWN], kn_bb = pb[OFF + KNIGHT], bi_bb = pb[OFF + BISHOP];
    const Bitboard rk_bb = pb[OFF + ROOK], qn_bb = pb[OFF + QUEEN];
    const Bitboard e_r_bb = pb[E_OFF + ROOK], e_b_bb = pb[E_OFF + BISHOP];
    const Bitboard own_occ = pos.occ[IS_W ? 0 : 1];
    const PieceSwar& ps = ctx.ps;

    Bitboard own_att = own_pa | own_k_adj;
    Bitboard own_att2 = own_dpa | (own_k_adj & own_pa);
    Bitboard kn_att = 0, bi_att = 0, rk_att = 0, qn_att = 0;
    int32_t mob_mg = 0, mob_eg = 0, out_mg = 0, out_eg = 0;
    uint64_t oth_acc = 0, out_acc = 0;
    int32_t en_cnt = 0, en_wt = 0, en_k_cnt = 0;
    const Bitboard behind_pawns = IS_W ? (all_pawns >> 8) : (all_pawns << 8);
    const Bitboard own_out_empty = own_out & ~own_occ;

    for (Bitboard t = kn_bb; t; t &= t - 1) {
        const int sq = lsb(t);
        const Bitboard sq_b = t & (~t + 1ULL);
        const Bitboard att = (own_pin & sq_b) ? 0ULL : KNIGHT_ATTACKS[sq];
        own_att2 |= own_att & att; own_att |= att; kn_att |= att;
        const int mc = popcount(att & own_ma);
        mob_mg += gen::KNIGHT_MOBILITY_BONUS[mc][0];
        mob_eg += gen::KNIGHT_MOBILITY_BONUS[mc][1];
        fv[COL_MOB_MG + mc] += SGN;
        fv[COL_MOB_EG + mc] += SGN;
        const int kd = CHEBYSHEV_DIST[sq][own_ksq];
        oth_acc -= ps.kp * uint64_t(kd);
        fv[COL_PC_MG + 0] -= SGN * float(kd);
        fv[COL_PC_EG + 0] -= SGN * float(kd);
        if (behind_pawns & sq_b) { oth_acc += ps.mbp; fv[COL_PC_MG + 1] += SGN; fv[COL_PC_EG + 1] += SGN; }
        if (att & e_kz) { ++en_cnt; en_wt += ew[EW_KING_ATTACK_WEIGHT_N]; en_k_cnt += popcount(att & e_kadj); }
        if (sq_b & own_out) {
            const int rr = IS_W ? (sq >> 3) : (7 - (sq >> 3));
            out_mg += gen::OUTPOST_BONUS_KNIGHT[rr][0];
            out_eg += gen::OUTPOST_BONUS_KNIGHT[rr][1];
            if (rr >= 3 && rr <= 5) { fv[COL_OUT_MG + rr - 3] += SGN; fv[COL_OUT_EG + rr - 3] += SGN; }
        } else if (att & own_out_empty) {
            out_acc += ps.ro;
            fv[COL_PC_MG + 2] += SGN; fv[COL_PC_EG + 2] += SGN;
        }
    }

    constexpr Bitboard CENTER_SQ = 0x0000001818000000ULL;
    constexpr Bitboard LONG_DIAG = 0x8142240000244281ULL;
    if (bi_bb) {
        const int32_t dark_pawns = popcount(own_pawns & gen::DARK_SQUARES);
        const int32_t light_pawns = own_pawn_cnt - dark_pawns;
        const int32_t bp_mult = 1 + gen::BISHOP_PAWNS_CENTER_BLOCKED_FACTOR * blk_c;
        for (Bitboard t = bi_bb; t; t &= t - 1) {
            const int sq = lsb(t);
            const Bitboard sq_b = t & (~t + 1ULL);
            Bitboard att = bishop_attacks(sq, bishop_xray_occ);
            if (own_pin & sq_b) att &= LINE_BB[own_ksq][sq];
            own_att2 |= own_att & att; own_att |= att; bi_att |= att;
            const int mc = popcount(att & own_ma);
            mob_mg += gen::BISHOP_MOBILITY_BONUS[mc][0];
            mob_eg += gen::BISHOP_MOBILITY_BONUS[mc][1];
            fv[COL_MOB_MG + 9 + mc] += SGN;
            fv[COL_MOB_EG + 9 + mc] += SGN;
            const int kd = CHEBYSHEV_DIST[sq][own_ksq];
            oth_acc -= ps.kp * uint64_t(kd);
            fv[COL_PC_MG + 0] -= SGN * float(kd);
            fv[COL_PC_EG + 0] -= SGN * float(kd);
            if (behind_pawns & sq_b) { oth_acc += ps.mbp; fv[COL_PC_MG + 1] += SGN; fv[COL_PC_EG + 1] += SGN; }
            const int32_t same_c = (sq_b & gen::DARK_SQUARES) ? dark_pawns : light_pawns;
            oth_acc -= ps.bp * uint64_t(same_c * bp_mult);
            fv[COL_PC_MG + 3] -= SGN * float(same_c * bp_mult);
            fv[COL_PC_EG + 3] -= SGN * float(same_c * bp_mult);
            if (att & e_kz) { ++en_cnt; en_wt += ew[EW_KING_ATTACK_WEIGHT_B]; en_k_cnt += popcount(att & e_kadj); }
            if (sq_b & own_out) {
                const int rr = IS_W ? (sq >> 3) : (7 - (sq >> 3));
                out_mg += gen::OUTPOST_BONUS_BISHOP[rr][0];
                out_eg += gen::OUTPOST_BONUS_BISHOP[rr][1];
                if (rr >= 3 && rr <= 5) { fv[COL_OUT_MG + 3 + rr - 3] += SGN; fv[COL_OUT_EG + 3 + rr - 3] += SGN; }
            }
            if (sq_b & LONG_DIAG) {
                if (more_than_one(bishop_attacks(sq, all_pawns) & CENTER_SQ)) {
                    oth_acc += ps.ldb;
                    fv[COL_PC_MG + 4] += SGN; fv[COL_PC_EG + 4] += SGN;
                }
            }
        }
    }

    const int kf = own_ksq & 7;
    const float tr_mult = (pos.castling & CR_MASK) ? 1.0f : 2.0f;
    const uint64_t castled_rook_pen = (pos.castling & CR_MASK) ? ps.tr : (ps.tr * 2ULL);
    for (Bitboard t = rk_bb; t; t &= t - 1) {
        const int sq = lsb(t);
        const Bitboard sq_b = t & (~t + 1ULL);
        Bitboard att = rook_attacks(sq, rk_xray);
        if (own_pin & sq_b) att &= LINE_BB[own_ksq][sq];
        own_att2 |= own_att & att; own_att |= att; rk_att |= att;
        const int32_t moves = popcount(att & own_ma);
        mob_mg += gen::ROOK_MOBILITY_BONUS[moves][0];
        mob_eg += gen::ROOK_MOBILITY_BONUS[moves][1];
        fv[COL_MOB_MG + 23 + moves] += SGN;
        fv[COL_MOB_EG + 23 + moves] += SGN;
        const int rf = sq & 7;
        if (moves <= 3 && (own_pawns & FILE_MASKS[rf]) && ((kf < 4) == (rf < kf))) {
            oth_acc -= castled_rook_pen;
            fv[COL_PC_MG + 5] -= SGN * tr_mult; fv[COL_PC_EG + 5] -= SGN * tr_mult;
        }
        if (q_all & FILE_MASKS[rf]) { oth_acc += ps.rqf; fv[COL_PC_MG + 6] += SGN; fv[COL_PC_EG + 6] += SGN; }
        if (att & e_kz) { ++en_cnt; en_wt += ew[EW_KING_ATTACK_WEIGHT_R]; en_k_cnt += popcount(att & e_kadj); }
    }

    for (Bitboard t = qn_bb; t; t &= t - 1) {
        const int sq = lsb(t);
        const Bitboard sq_b = t & (~t + 1ULL);
        Bitboard att = queen_attacks(sq, all_occ);
        if (own_pin & sq_b) att &= LINE_BB[own_ksq][sq];
        own_att2 |= own_att & att; own_att |= att; qn_att |= att;
        const int mc = popcount(att & own_ma);
        mob_mg += gen::QUEEN_MOBILITY_BONUS[mc][0];
        mob_eg += gen::QUEEN_MOBILITY_BONUS[mc][1];
        fv[COL_MOB_MG + 38 + mc] += SGN;
        fv[COL_MOB_EG + 38 + mc] += SGN;
        if (att & e_kz) { ++en_cnt; en_wt += ew[EW_KING_ATTACK_WEIGHT_Q]; en_k_cnt += popcount(att & e_kadj); }
        const Bitboard snipers = (ROOK_RAYS[sq] & e_r_bb) | (BISHOP_RAYS[sq] & e_b_bb);
        if (snipers) {
            const Bitboard occ_sn = all_occ ^ snipers;
            bool is_weak = false;
            for (Bitboard ts = snipers; ts && !is_weak; ts &= ts - 1) {
                const Bitboard blk_b = SQUARES_BETWEEN[sq][lsb(ts)] & occ_sn;
                if (blk_b && !more_than_one(blk_b)) is_weak = true;
            }
            if (is_weak) { oth_acc -= ps.wq; fv[COL_PC_MG + 7] -= SGN; fv[COL_PC_EG + 7] -= SGN; }
        }
    }

    int32_t oth_mg = 0, oth_eg = 0, ro_mg = 0, ro_eg = 0;
    unpack_swar(oth_acc, oth_mg, oth_eg);
    unpack_swar(out_acc, ro_mg, ro_eg);
    out = {own_att, own_att2, kn_att, bi_att, rk_att, qn_att,
           en_cnt, en_wt, en_k_cnt, mob_mg + oth_mg, mob_eg + oth_eg, mob_mg, out_mg + ro_mg, out_eg + ro_eg};
}

template <bool IS_W>
inline void add_v8_kpst_and_t2(const Position& pos, int own_ksq, int e_ksq,
                               Bitboard own_passed, Bitboard own_out, Bitboard ene_att, Bitboard ene_pa,
                               float fv[V11_NUM_COLS]) {
    constexpr int OFF = IS_W ? 0 : 6;
    constexpr int E_OFF = IS_W ? 6 : 0;
    constexpr float SGN = IS_W ? 1.0f : -1.0f;

    const int own_kf = own_ksq & 7, e_kf = e_ksq & 7;
    const int own_flip = (own_kf >= 4) ? 0 : 7;
    const int ene_flip = (e_kf >= 4) ? 0 : 7;
    const int own_rel_ksq = IS_W ? own_ksq : (own_ksq ^ 56);
    const int ene_rel_ksq = IS_W ? (e_ksq ^ 56) : e_ksq;
    const int own_kb = v11_king_bucket(own_rel_ksq, own_flip);
    const int ene_kb = v11_king_bucket(ene_rel_ksq, ene_flip);

    // Tier 1: 4-Bucket King-Relative Mirrored PST (matching HAS_HCE_V11_KING_BUCKETS!)
    for (Bitboard t = pos.pieces[OFF + PAWN]; t; t &= t - 1) {
        const int rsq = IS_W ? lsb(t) : (lsb(t) ^ 56);
        const int oi = own_kb * 48 + ((rsq ^ own_flip) - 8);
        const int ei = ene_kb * 48 + ((rsq ^ ene_flip) - 8);
        fv[COL_OWN_P_MG + oi] += SGN; fv[COL_OWN_P_EG + oi] += SGN;
        fv[COL_ENE_P_MG + ei] += SGN; fv[COL_ENE_P_EG + ei] += SGN;
    }
    for (int pt = 0; pt < 4; ++pt) {
        for (Bitboard t = pos.pieces[OFF + 1 + pt]; t; t &= t - 1) {
            const int rsq = IS_W ? lsb(t) : (lsb(t) ^ 56);
            const int oi = (own_kb * 4 + pt) * 64 + (rsq ^ own_flip);
            const int ei = (ene_kb * 4 + pt) * 64 + (rsq ^ ene_flip);
            fv[COL_OWN_NP_MG + oi] += SGN; fv[COL_OWN_NP_EG + oi] += SGN;
            fv[COL_ENE_NP_MG + ei] += SGN; fv[COL_ENE_NP_EG + ei] += SGN;
        }
    }
    const int ki = ene_kb * 64 + (own_rel_ksq ^ ene_flip);
    fv[COL_KREL_MG + ki] += SGN; fv[COL_KREL_EG + ki] += SGN;

    // Tier 2: 8 Pruned Lean Structural features (matching eval_lean in hce_v8_structural.h!)
    const Bitboard* pb = pos.pieces;
    const Bitboard f_p = pb[OFF + PAWN], f_n = pb[OFF + KNIGHT], f_b = pb[OFF + BISHOP];
    const Bitboard f_r = pb[OFF + ROOK], f_q = pb[OFF + QUEEN];
    const Bitboard e_p = pb[E_OFF + PAWN], e_n = pb[E_OFF + KNIGHT], e_b = pb[E_OFF + BISHOP];
    const Bitboard all_occ = pos.occ[2];

    constexpr Bitboard R6_MASK = IS_W ? RANK_7 : RANK_2;
    for (Bitboard p6 = own_passed & R6_MASK; p6; p6 &= p6 - 1) {
        const int sq = lsb(p6);
        const Bitboard b_bb = sq_bb(IS_W ? (sq + 8) : (sq - 8));
        if (all_occ & b_bb) { fv[COL_V8T2_MG + 1] += SGN; fv[COL_V8T2_EG + 1] += SGN; }
        else if (!(ene_att & b_bb)) { fv[COL_V8T2_MG + 0] += SGN; fv[COL_V8T2_EG + 0] += SGN; }
    }

    constexpr Bitboard NON_RIM = 0x7E7E7E7E7E7E7E7EULL;
    constexpr Bitboard OUT_R456 = IS_W ? 0x0000FFFFFF000000ULL : 0x000000FFFFFF0000ULL;
    const Bitboard good_out = own_out & NON_RIM & OUT_R456;
    if (good_out) {
        if (!e_n) {
            for (Bitboard t = f_n & good_out; t; t &= t - 1) {
                const Bitboard sq_b = t & (~t + 1ULL);
                const Bitboard col = (sq_b & gen::DARK_SQUARES) ? gen::DARK_SQUARES : gen::LIGHT_SQUARES;
                if (!(e_b & col)) { fv[COL_V8T2_MG + 2] += SGN; fv[COL_V8T2_EG + 2] += SGN; }
            }
        }
        const int32_t cb = popcount(f_b & good_out & CENTER_FILES);
        if (cb) { fv[COL_V8T2_MG + 3] += SGN * float(cb); fv[COL_V8T2_EG + 3] += SGN * float(cb); }
    }

    const uint8_t f_fm = pawn_file_mask_u8(f_p);
    if (f_r) {
        const uint8_t semi_u8 = uint8_t(~f_fm & pawn_file_mask_u8(e_p));
        if (semi_u8) {
            const Bitboard e_unsup = e_p & ~ene_pa;
            for (Bitboard t = f_r; t; t &= t - 1) {
                const int rf = lsb(t) & 7;
                if ((semi_u8 & uint8_t(1u << rf)) && (e_unsup & FILE_MASKS[rf])) {
                    fv[COL_V8T2_MG + 4] += SGN; fv[COL_V8T2_EG + 4] += SGN;
                }
            }
        }
    }
    if (f_q) {
        constexpr Bitboard HOME_Q = IS_W ? 0x000000000000FFFFULL : 0xFFFF000000000000ULL;
        if (f_q & ~HOME_Q) {
            constexpr Bitboard HN = IS_W ? (sq_bb(1) | sq_bb(6)) : (sq_bb(57) | sq_bb(62));
            constexpr Bitboard HB = IS_W ? (sq_bb(2) | sq_bb(5)) : (sq_bb(58) | sq_bb(61));
            if (popcount(f_n & HN) + popcount(f_b & HB) >= 2) {
                fv[COL_V8T2_MG + 5] += SGN;
            }
        }
    }
    if (f_p) {
        const uint8_t iso_u8 = uint8_t(f_fm & uint8_t(~(f_fm << 1)) & uint8_t(~(f_fm >> 1)));
        if (iso_u8) {
            const int32_t di = popcount(f_p & (uint64_t(iso_u8) * 0x0101010101010101ULL)) - popcount(uint64_t(iso_u8));
            if (di) { fv[COL_V8T2_MG + 6] += SGN * float(di); fv[COL_V8T2_EG + 6] += SGN * float(di); }
        }
    }
    if (more_than_one(f_b) && !e_b) {
        fv[COL_V8T2_MG + 7] += SGN; fv[COL_V8T2_EG + 7] += SGN;
    }
}

bool extract_one_v10(const BinPos& bp, EvalContext& ctx, V11Meta& meta_out,
                     std::vector<uint16_t>& idx_out, std::vector<int16_t>& valq_out,
                     int32_t* max_q_abs_out = nullptr) {
    Position pos{};
    load_bin_pos(bp, pos);

    const int32_t* ew = ctx.ew;
    const Bitboard* pb = pos.pieces;
    const Bitboard wp = pb[0], wn = pb[1], wb = pb[2], wr = pb[3], wq = pb[4], wk_bb = pb[5];
    const Bitboard bp_bb = pb[6], bn = pb[7], bb = pb[8], br = pb[9], bq = pb[10], bk_bb = pb[11];
    const Bitboard w_nk = pos.occ[0] ^ wk_bb, b_nk = pos.occ[1] ^ bk_bb;

    if (!more_than_one(w_nk) || !more_than_one(b_nk)) {
        int32_t sp_sc = 0;
        if (evaluate_special_endgame(pos,
                                     gen::MG_MATERIAL_VALUES[0], ew[EW_MAT_N_MG], ew[EW_MAT_B_MG],
                                     ew[EW_MAT_R_MG], ew[EW_MAT_Q_MG],
                                     gen::EG_MATERIAL_VALUES[0], ew[EW_MAT_N_EG], ew[EW_MAT_B_EG],
                                     ew[EW_MAT_R_EG], ew[EW_MAT_Q_EG], sp_sc)) {
            return false;
        }
    }

    const int w_ksq = wk_bb ? lsb(wk_bb) : 0;
    const int b_ksq = bk_bb ? lsb(bk_bb) : 0;
    const int32_t c0 = popcount(wp), c1 = popcount(wn), c2 = popcount(wb), c3 = popcount(wr), c4 = popcount(wq);
    const int32_t c6 = popcount(bp_bb), c7 = popcount(bn), c8 = popcount(bb), c9 = popcount(br), c10 = popcount(bq);
    const int32_t counts[12] = {c0, c1, c2, c3, c4, 1, c6, c7, c8, c9, c10, 1};

    int32_t psqt_mg = 0, psqt_eg = 0;
    unpack_swar(pos.psqt, psqt_mg, psqt_eg);
    const MaterialResult mat = probe_material_table_sig(c0, c1, c2, c3, c4, c6, c7, c8, c9, c10,
                                                        ew, ctx.ew_sig, ctx.material_table);
    const PawnEvalResult pr = evaluate_pawn_structure_kings(pos, w_ksq, b_ksq, ctx.pawn_table, ew);
    const int32_t mg_pre = psqt_mg + mat.mg_val + pr.mg;
    const int32_t eg_pre = psqt_eg + mat.eg_val + pr.eg;
    if (std::abs((mg_pre + eg_pre) / 2) > gen::LAZY_EVAL_THRESHOLD + int32_t(floor_div_const<64>(mat.npm))) {
        return false;
    }

    float fv[V11_NUM_COLS] = {};

    const Bitboard w_occ = pos.occ[0], b_occ = pos.occ[1], all_occ = pos.occ[2];
    const Bitboard w_pa_l = (wp & NOT_A_FILE) << 7, w_pa_r = (wp & NOT_H_FILE) << 9;
    const Bitboard b_pa_l = (bp_bb & NOT_H_FILE) >> 7, b_pa_r = (bp_bb & NOT_A_FILE) >> 9;
    const Bitboard w_pa = w_pa_l | w_pa_r, b_pa = b_pa_l | b_pa_r;
    const Bitboard w_dpa = w_pa_l & w_pa_r, b_dpa = b_pa_l & b_pa_r;
    const Bitboard all_pawns = wp | bp_bb;
    const Bitboard all_shr8 = all_occ >> 8, all_shl8 = all_occ << 8;
    const Bitboard w_blk_low = wp & (all_shr8 | 0x0000000000FFFF00ULL);
    const Bitboard b_blk_low = bp_bb & (all_shl8 | 0x00FFFF0000000000ULL);
    const Bitboard w_raw_kz = KING_ZONES[w_ksq], b_raw_kz = KING_ZONES[b_ksq];
    const Bitboard w_kz = w_raw_kz & ~w_dpa, b_kz = b_raw_kz & ~b_dpa;
    const Bitboard w_k_adj = KING_ATTACKS[w_ksq], b_k_adj = KING_ATTACKS[b_ksq];
    const Bitboard w_blk = king_blockers_local(wk_bb, w_ksq, all_occ, bb, br, bq);
    const Bitboard b_blk = king_blockers_local(bk_bb, b_ksq, all_occ, wb, wr, wq);
    const Bitboard w_pin = w_blk & w_occ, b_pin = b_blk & b_occ;
    const Bitboard w_ma = ~(b_pa | w_blk_low | wq | wk_bb | w_blk);
    const Bitboard b_ma = ~(w_pa | b_blk_low | bq | bk_bb | b_blk);
    const Bitboard w_out = 0x0000FFFFFF000000ULL & w_pa & ~pr.b_span;
    const Bitboard b_out = 0x000000FFFFFF0000ULL & b_pa & ~pr.w_span;
    const Bitboard bishop_xray_occ = all_occ ^ wq ^ bq;
    const Bitboard w_rk_xray = bishop_xray_occ ^ wr;
    const Bitboard b_rk_xray = bishop_xray_occ ^ br;
    const Bitboard q_all = wq | bq;
    const int32_t w_blk_c = wb ? popcount(wp & all_shr8 & CENTER_FILES) : 0;
    const int32_t b_blk_c = bb ? popcount(bp_bb & all_shl8 & CENTER_FILES) : 0;

    SOut wm{}, bm{};
    eval_side_mob_feat<true>(pos, ctx, ew, w_ksq, b_kz, b_k_adj, w_pin, w_ma, w_out, w_pa, w_dpa, w_k_adj,
                             all_occ, all_pawns, bishop_xray_occ, w_rk_xray, q_all, w_blk_c, c0, fv, wm);
    eval_side_mob_feat<false>(pos, ctx, ew, b_ksq, w_kz, w_k_adj, b_pin, b_ma, b_out, b_pa, b_dpa, b_k_adj,
                              all_occ, all_pawns, bishop_xray_occ, b_rk_xray, q_all, b_blk_c, c6, fv, bm);

    const int32_t mg_mob = wm.mob_mg - bm.mob_mg, eg_mob = wm.mob_eg - bm.mob_eg;
    const int32_t mg_out = wm.out_mg - bm.out_mg, eg_out = wm.out_eg - bm.out_eg;
    const int32_t mg_mob_p = wm.mob_mg_pure - bm.mob_mg_pure;
    const int32_t w_att_cnt = popcount(w_raw_kz & b_pa) + bm.en_cnt;
    const int32_t b_att_cnt = popcount(b_raw_kz & w_pa) + wm.en_cnt;

    // Threats (exact linear features for EW[64..97])
    const Bitboard w_non_p = w_nk ^ wp, b_non_p = b_nk ^ bp_bb;
    const Bitboard w_str = w_pa | (wm.att2 & ~bm.att2), b_str = b_pa | (bm.att2 & ~wm.att2);
    const Bitboard w_wk = (wp | w_non_p) & bm.att & ~w_str;
    const Bitboard b_wk = (bp_bb | b_non_p) & wm.att & ~b_str;
    const Bitboard w_safe = ~bm.att | wm.att, b_safe = ~wm.att | bm.att;
    int32_t w_tc[17] = {}, b_tc[17] = {};
    auto run_thr = [&](bool is_w, int32_t tc[17], int32_t& mgt, int32_t& egt) {
        const int off = is_w ? 0 : 6, eoff = is_w ? 6 : 0;
        const Bitboard own_p = pb[off];
        const int own_ksq = is_w ? w_ksq : b_ksq;
        const SOut& own_m = is_w ? wm : bm;
        const SOut& em = is_w ? bm : wm;
        const Bitboard own_ma = is_w ? w_ma : b_ma;
        const Bitboard own_s = is_w ? w_safe : b_safe;
        const Bitboard e_pa = is_w ? b_pa : w_pa;
        const Bitboard e_np = is_w ? b_non_p : w_non_p;
        const Bitboard e_str = is_w ? b_str : w_str;
        const Bitboard e_wk = is_w ? b_wk : w_wk;
        int32_t mg = 0, eg = 0;

        const Bitboard safe_p = own_p & own_s;
        const Bitboard safe_pa = is_w ? (((safe_p & NOT_A_FILE) << 7) | ((safe_p & NOT_H_FILE) << 9))
                                      : (((safe_p & NOT_H_FILE) >> 7) | ((safe_p & NOT_A_FILE) >> 9));
        tc[0] = popcount(safe_pa & e_np);
        mg += ew[EW_THREAT_SAFE_PAWN_MG] * tc[0]; eg += ew[EW_THREAT_SAFE_PAWN_EG] * tc[0];

        const Bitboard mthr = (own_m.n_att | own_m.b_att) & ((e_np & e_str) | e_wk);
        if (mthr) {
            for (int pt = 0; pt < 5; ++pt) {
                tc[3 + pt] = popcount(mthr & pb[eoff + pt]);
                mg += ew[EW_THREAT_BY_MINOR_BASE + 2 * pt] * tc[3 + pt];
                eg += ew[EW_THREAT_BY_MINOR_BASE + 2 * pt + 1] * tc[3 + pt];
            }
        }
        const Bitboard rthr = own_m.r_att & e_wk;
        if (rthr) {
            for (int pt = 0; pt < 5; ++pt) {
                tc[8 + pt] = popcount(rthr & pb[eoff + pt]);
                mg += ew[EW_THREAT_BY_ROOK_BASE + 2 * pt] * tc[8 + pt];
                eg += ew[EW_THREAT_BY_ROOK_BASE + 2 * pt + 1] * tc[8 + pt];
            }
        }
        if (KING_ATTACKS[own_ksq] & e_wk) { tc[13] = 1; mg += ew[EW_THREAT_BY_KING_MG]; eg += ew[EW_THREAT_BY_KING_EG]; }
        tc[14] = popcount(e_wk & (~em.att | (e_np & own_m.att2)));
        mg += ew[EW_THREAT_HANGING_MG] * tc[14]; eg += ew[EW_THREAT_HANGING_EG] * tc[14];
        tc[15] = popcount(em.att & ~e_str & own_m.att);
        mg += ew[EW_THREAT_RESTRICTED_PIECE_MG] * tc[15]; eg += ew[EW_THREAT_RESTRICTED_PIECE_EG] * tc[15];

        Bitboard pa;
        if (is_w) {
            const Bitboard p1 = (own_p << 8) & ~all_occ & ~RANK_8;
            const Bitboard p2 = ((p1 & RANK_3) << 8) & ~all_occ;
            const Bitboard land = (p1 | p2) & ~e_pa & own_s;
            pa = ((land & NOT_A_FILE) << 7) | ((land & NOT_H_FILE) << 9);
        } else {
            const Bitboard p1 = (own_p >> 8) & ~all_occ & ~RANK_1;
            const Bitboard p2 = ((p1 & RANK_6) >> 8) & ~all_occ;
            const Bitboard land = (p1 | p2) & ~e_pa & own_s;
            pa = ((land & NOT_H_FILE) >> 7) | ((land & NOT_A_FILE) >> 9);
        }
        tc[16] = popcount(pa & e_np);
        mg += ew[EW_THREAT_PAWN_PUSH_MG] * tc[16]; eg += ew[EW_THREAT_PAWN_PUSH_EG] * tc[16];

        const Bitboard eq = pb[eoff + 4];
        if (eq && !more_than_one(eq)) {
            const int eq_sq = lsb(eq);
            const Bitboard safe_qt = own_ma & ~e_str;
            tc[1] = popcount(own_m.n_att & KNIGHT_ATTACKS[eq_sq] & safe_qt);
            mg += ew[EW_THREAT_KNIGHT_ON_QUEEN_MG] * tc[1]; eg += ew[EW_THREAT_KNIGHT_ON_QUEEN_EG] * tc[1];
            const Bitboard soq_c = safe_qt & own_m.att2;
            Bitboard soq = 0;
            if (own_m.b_att & BISHOP_RAYS[eq_sq] & soq_c) soq |= own_m.b_att & bishop_attacks(eq_sq, all_occ) & soq_c;
            if (own_m.r_att & ROOK_RAYS[eq_sq] & soq_c) soq |= own_m.r_att & rook_attacks(eq_sq, all_occ) & soq_c;
            tc[2] = popcount(soq);
            mg += ew[EW_THREAT_SLIDER_ON_QUEEN_MG] * tc[2]; eg += ew[EW_THREAT_SLIDER_ON_QUEEN_EG] * tc[2];
        }
        mgt = mg; egt = eg;
    };
    int32_t w_mgt = 0, w_egt = 0, b_mgt = 0, b_egt = 0;
    run_thr(true, w_tc, w_mgt, w_egt); run_thr(false, b_tc, b_mgt, b_egt);
    const int32_t mg_thr = w_mgt - b_mgt, eg_thr = w_egt - b_egt;
    for (int k = 0; k < 17; ++k) {
        const float d = float(w_tc[k] - b_tc[k]);
        fv[COL_THR_MG + k] = d;
        fv[COL_THR_EG + k] = d;
    }

    // King safety (frozen baseline; only shelter/storm + pawnless_flank + king_pawn_dist extracted)
    const Bitboard w_flank = gen::KING_FLANKS[w_ksq & 7], b_flank = gen::KING_FLANKS[b_ksq & 7];
    const Bitboard w_b1 = bm.att & (w_flank & 0x000000FFFFFFFFFFULL);
    const Bitboard b_b1 = wm.att & (b_flank & 0xFFFFFFFFFF000000ULL);
    const int32_t w_fatt = popcount(w_b1) + popcount(w_b1 & bm.att2);
    const int32_t w_fdef = popcount(wm.att & (w_flank & 0x000000FFFFFFFFFFULL));
    const int32_t b_fatt = popcount(b_b1) + popcount(b_b1 & wm.att2);
    const int32_t b_fdef = popcount(bm.att & (b_flank & 0xFFFFFFFFFF000000ULL));
    const bool w_ndef = (wm.n_att & w_k_adj) != 0, b_ndef = (bm.n_att & b_k_adj) != 0;
    const int32_t w_pin_c = popcount(w_blk), b_pin_c = popcount(b_blk);

    Bitboard w_all_sc = 0, b_all_sc = 0, w_q_sc = 0, b_q_sc = 0;
    auto run_ks = [&](bool is_w, int32_t att_c, int32_t p_cnt, int32_t fa, int32_t fd,
                      int32_t mg_md, int32_t mg_sh, bool ndef, Bitboard& out_sc, Bitboard& out_q_sc) -> int32_t {
        const int ksq = is_w ? w_ksq : b_ksq;
        const Bitboard kzone = is_w ? w_kz : b_kz;
        const SOut& fm = is_w ? wm : bm;
        const SOut& em = is_w ? bm : wm;
        const Bitboard fq = is_w ? wq : bq, eq = is_w ? bq : wq, er = is_w ? br : wr;
        const Bitboard e_occ = pos.occ[is_w ? 1 : 0];
        const Bitboard occ_xray = all_occ ^ fq;
        const Bitboard r_rays = (ROOK_RAYS[ksq] & (em.r_att | em.q_att)) ? rook_attacks(ksq, occ_xray) : 0ULL;
        const Bitboard b_rays = (BISHOP_RAYS[ksq] & (em.b_att | em.q_att)) ? bishop_attacks(ksq, occ_xray) : 0ULL;
        const Bitboard weak = em.att & ~fm.att2 & (~fm.att | KING_ATTACKS[ksq] | fm.q_att);
        const Bitboard safe = ~e_occ & (~fm.att | (weak & em.att2));
        int32_t sc_units = 0; Bitboard unsafe_chk = 0;
        const Bitboard r_sc = r_rays & safe & em.r_att;
        if (r_sc) sc_units += ew[EW_SAFE_CHECK_ROOK]; else unsafe_chk |= r_rays & em.r_att;
        const Bitboard q_sc = (r_rays | b_rays) & safe & em.q_att & ~fm.q_att & ~r_sc;
        if (q_sc) sc_units += ew[EW_SAFE_CHECK_QUEEN];
        const Bitboard b_sc = b_rays & safe & em.b_att & ~q_sc;
        if (b_sc) sc_units += ew[EW_SAFE_CHECK_BISHOP]; else unsafe_chk |= b_rays & em.b_att;
        const Bitboard n_chk = KNIGHT_ATTACKS[ksq] & em.n_att;
        const Bitboard n_sc = n_chk & safe;
        if (n_sc) sc_units += ew[EW_SAFE_CHECK_KNIGHT]; else unsafe_chk |= n_chk;
        out_sc = r_sc | q_sc | b_sc | n_sc;
        out_q_sc = q_sc;
        const int32_t flank_t = int32_t(floor_div_const<128>(floor_div_const<gen::KING_FLANK_ATTACK_DEN>(int64_t(ew[EW_KING_FLANK_ATTACK_NUM]) * fa * fa) * 100));
        const int32_t flank_dt = int32_t(floor_div_const<128>(int64_t(ew[EW_KING_FLANK_DEFENSE_MULT]) * fd * 100));
        int32_t kd = att_c * em.en_wt + sc_units + ew[EW_KING_DANGER_WEAK_SQ] * popcount(kzone & weak) +
                     ew[EW_KING_DANGER_UNSAFE_CHECK] * popcount(unsafe_chk) + ew[EW_KING_DANGER_ATTACK_ON_KING_SQ] * em.en_k_cnt +
                     ew[EW_KING_DANGER_BLOCKERS] * p_cnt + flank_t + mg_md -
                     int32_t((int64_t(ew[EW_KING_SHELTER_FEEDBACK_NUM]) * mg_sh) / gen::KING_SHELTER_FEEDBACK_DEN) -
                     flank_dt + ew[EW_KING_DANGER_OFFSET];
        if (ndef) kd -= ew[EW_KING_DANGER_KNIGHT_DEF];
        if (!eq) kd -= er ? ew[EW_KING_DANGER_NO_QUEEN] : ew[EW_KING_DANGER_NO_QUEEN_ROOKLESS];
        return kd;
    };
    const int32_t w_danger = run_ks(true, w_att_cnt, w_pin_c, w_fatt, w_fdef, -mg_mob_p, pr.w_sh_mg, w_ndef, w_all_sc, w_q_sc);
    const int32_t b_danger = run_ks(false, b_att_cnt, b_pin_c, b_fatt, b_fdef, mg_mob_p, pr.b_sh_mg, b_ndef, b_all_sc, b_q_sc);
    const int32_t kd_thr = ew[EW_KING_DANGER_THRESHOLD];
    int32_t w_pen_mg = 0, w_pen_eg = 0, b_pen_mg = 0, b_pen_eg = 0;
    if (w_danger > kd_thr) {
        w_pen_mg = int32_t(floor_div_const<gen::KING_DANGER_OUT_MG_DEN>(int64_t(w_danger) * w_danger * ew[EW_KING_DANGER_OUT_MG_NUM]));
        w_pen_eg = int32_t(floor_div_const<gen::KING_DANGER_OUT_EG_DEN>(int64_t(w_danger) * ew[EW_KING_DANGER_OUT_EG_NUM]));
    }
    if (b_danger > kd_thr) {
        b_pen_mg = int32_t(floor_div_const<gen::KING_DANGER_OUT_MG_DEN>(int64_t(b_danger) * b_danger * ew[EW_KING_DANGER_OUT_MG_NUM]));
        b_pen_eg = int32_t(floor_div_const<gen::KING_DANGER_OUT_EG_DEN>(int64_t(b_danger) * ew[EW_KING_DANGER_OUT_EG_NUM]));
    }
    const int32_t w_plf = !(all_pawns & w_flank) ? 1 : 0;
    const int32_t b_plf = !(all_pawns & b_flank) ? 1 : 0;
    const int32_t mg_ks = (pr.w_sh_mg + ew[EW_FLANK_ATTACKS_MG] * w_fatt + (w_plf ? ew[EW_PAWNLESS_FLANK_MG] : 0) - w_pen_mg) -
                          (pr.b_sh_mg + ew[EW_FLANK_ATTACKS_MG] * b_fatt + (b_plf ? ew[EW_PAWNLESS_FLANK_MG] : 0) - b_pen_mg);
    int32_t eg_ks = int32_t((int64_t((pr.w_sh_eg + ew[EW_FLANK_ATTACKS_EG] * w_fatt + (w_plf ? ew[EW_PAWNLESS_FLANK_EG] : 0) - w_pen_eg) -
                                     (pr.b_sh_eg + ew[EW_FLANK_ATTACKS_EG] * b_fatt + (b_plf ? ew[EW_PAWNLESS_FLANK_EG] : 0) - b_pen_eg)) *
                             ew[EW_EG_SAFETY_SCALE]) / 100);
    const int32_t w_kpd = side_king_pawn_prox_local(wp, w_ksq), b_kpd = side_king_pawn_prox_local(bp_bb, b_ksq);
    eg_ks += (w_kpd - b_kpd) * ew[EW_KING_PAWN_DIST_PENALTY_EG];
    fv[COL_PC_EG + 12] = float(w_kpd - b_kpd);
    add_shelter_features<0>(pos, w_ksq, uint32_t(pos.castling), 1, 2, 6, 2, ew, 1.0f, fv);
    add_shelter_features<1>(pos, b_ksq, uint32_t(pos.castling), 4, 8, 62, 58, ew, -1.0f, fv);

    // Passed pawns
    int32_t mg_pass = 0, eg_pass = 0;
    const int32_t passed_cnt = popcount(pr.w_passed) + popcount(pr.b_passed);
    auto run_passed = [&](bool is_w, Bitboard passed_bb, int32_t& mgo, int32_t& ego) {
        const float sgn = is_w ? 1.0f : -1.0f;
        const Bitboard f_p = is_w ? wp : bp_bb, e_p = is_w ? bp_bb : wp;
        const Bitboard f_rq = is_w ? (wr | wq) : (br | bq), e_rq = is_w ? (br | bq) : (wr | wq);
        const Bitboard f_att = is_w ? wm.att : bm.att, e_att = is_w ? bm.att : wm.att;
        const int f_ksq = is_w ? w_ksq : b_ksq, e_ksq = is_w ? b_ksq : w_ksq;
        int32_t mg = 0, eg = 0;
        for (Bitboard t = passed_bb; t; t &= t - 1) {
            const int sq = lsb(t), rr = is_w ? (sq >> 3) : (7 - (sq >> 3));
            int32_t p_mg = (rr >= 3 && rr <= 6) ? ew[EW_PASS_R3_MG + 2 * (rr - 3)] : gen::PASSED_PAWN_BONUS[rr][0];
            int32_t p_eg = (rr >= 3 && rr <= 6) ? ew[EW_PASS_R3_EG + 2 * (rr - 3)] : gen::PASSED_PAWN_BONUS[rr][1];
            const int bsq = is_w ? (sq + 8) : (sq - 8);
            const Bitboard bmask = sq_bb(bsq);
            bool halved = false;
            if (rr < 7) {
                const Bitboard nmask = is_w ? WHITE_PASSED_MASKS[bsq] : BLACK_PASSED_MASKS[bsq];
                if ((e_p & nmask) || (all_pawns & bmask)) halved = true;
            }
            const float mult = halved ? 0.5f : 1.0f;
            if (rr >= 1 && rr <= 6) { fv[COL_PASS_MG + rr - 1] += sgn * mult; fv[COL_PASS_EG + rr - 1] += sgn * mult; }
            if (rr > 2) {
                const int32_t w = ew[EW_PASSED_DYNAMICS_MULT] * rr + ew[EW_PASSED_DYNAMICS_OFFSET];
                const int32_t d_f = std::min(int32_t(CHEBYSHEV_DIST[f_ksq][bsq]), gen::KING_PROXIMITY_MAX_DIST);
                const int32_t d_e = std::min(int32_t(CHEBYSHEV_DIST[e_ksq][bsq]), gen::KING_PROXIMITY_MAX_DIST);
                int32_t prox = (int32_t(floor_div_const<gen::KING_PROX_ENEMY_DIV>(int64_t(d_e) * ew[EW_KING_PROX_ENEMY_MULT])) - d_f * ew[EW_KING_PROX_FRIENDLY_MULT]) * w;
                if ((bsq >> 3) != (is_w ? 7 : 0)) {
                    const int bs2 = is_w ? (bsq + 8) : (bsq - 8);
                    prox -= std::min(int32_t(CHEBYSHEV_DIST[f_ksq][bs2]), gen::KING_PROXIMITY_MAX_DIST) * w;
                }
                p_eg += std::max(gen::KING_PROX_MIN_BONUS, std::min(gen::KING_PROX_MAX_BONUS, prox));
                if (!(all_occ & bmask)) {
                    const Bitboard behind = is_w ? BLACK_FORWARD_FILE[sq] : WHITE_FORWARD_FILE[sq];
                    Bitboard unsafe = is_w ? WHITE_PASSED_MASKS[sq] : BLACK_PASSED_MASKS[sq];
                    if (!(e_rq & behind)) unsafe &= e_att;
                    const Bitboard to_q = is_w ? WHITE_FORWARD_FILE[sq] : BLACK_FORWARD_FILE[sq];
                    int32_t k = !unsafe ? ew[EW_PASSED_PATH_SAFE_NONE]
                              : (!(unsafe & to_q) ? ew[EW_PASSED_PATH_SAFE_EDGE]
                              : (!(unsafe & bmask) ? ew[EW_PASSED_PATH_SAFE_BLOCK] : 0));
                    if ((f_rq & behind) || (f_att & bmask)) k += ew[EW_PASSED_PATH_SUPPORT];
                    p_mg += k * w; p_eg += k * w;
                }
            }
            const Bitboard sup_mask = is_w ? WHITE_SUPPORT_MASK[sq] : BLACK_SUPPORT_MASK[sq];
            if (f_p & PHALANX_MASK[sq]) {
                p_mg += gen::PASSED_PHALANX_BONUS[rr]; p_eg += gen::PASSED_PHALANX_BONUS[rr];
                if (rr >= 2 && rr <= 6) fv[COL_PASS_SHARED + rr - 2] += sgn * mult;
            } else if (f_p & sup_mask) {
                p_mg += gen::PASSED_CONNECTED_BONUS[rr]; p_eg += gen::PASSED_CONNECTED_BONUS[rr];
                if (rr >= 2 && rr <= 6) fv[COL_PASS_SHARED + 5 + rr - 2] += sgn * mult;
            }
            if (halved) { p_mg /= 2; p_eg /= 2; }
            const int32_t ed = std::min(sq & 7, 7 - (sq & 7));
            mg += p_mg - ew[EW_PASSED_FILE_BONUS_MG] * ed;
            eg += p_eg - ew[EW_PASSED_FILE_BONUS_EG] * ed;
            fv[COL_PASS_MG + 6] -= sgn * ed; fv[COL_PASS_EG + 6] -= sgn * ed;
        }
        mgo = mg; ego = eg;
    };
    if (pr.w_passed | pr.b_passed) {
        int32_t wm_p = 0, we_p = 0, bm_p = 0, be_p = 0;
        if (pr.w_passed) run_passed(true, pr.w_passed, wm_p, we_p);
        if (pr.b_passed) run_passed(false, pr.b_passed, bm_p, be_p);
        mg_pass = wm_p - bm_p; eg_pass = we_p - be_p;
    }

    // Coordination
    int32_t mg_coord = 0, eg_coord = 0;
    evaluate_piece_coordination(pos, counts, ew, mg_coord, eg_coord);
    {
        const int32_t openness = 16 - (c0 + c6);
        const int32_t bp_diff = (c2 >= 2 ? 1 : 0) - (c8 >= 2 ? 1 : 0);
        fv[COL_PC_MG + 8] = float(bp_diff); fv[COL_PC_EG + 8] = float(bp_diff);
        fv[COL_PC_MG + 9] = float(bp_diff) * (openness / 16.0f);
        fv[COL_PC_EG + 9] = float(bp_diff) * (openness / 16.0f);
        const uint8_t wf = pawn_file_mask_u8(wp), bf = pawn_file_mask_u8(bp_bb);
        const Bitboard open_bb = uint64_t(uint8_t(~(wf | bf))) * 0x0101010101010101ULL;
        const Bitboard ws_bb = uint64_t(uint8_t(~wf & bf)) * 0x0101010101010101ULL;
        const Bitboard bs_bb = uint64_t(uint8_t(~bf & wf)) * 0x0101010101010101ULL;
        const int32_t od = popcount(wr & open_bb) - popcount(br & open_bb);
        const int32_t sd = popcount(wr & ws_bb) - popcount(br & bs_bb);
        fv[COL_PC_MG + 10] = float(od); fv[COL_PC_EG + 10] = float(od);
        fv[COL_PC_MG + 11] = float(sd); fv[COL_PC_EG + 11] = float(sd);
    }

    // Space (frozen)
    int32_t space_mg = 0;
    if (mat.npm >= ctx.space_threshold) {
        const Bitboard ws = 0x000000003C3C3C00ULL & ~wp & ~b_pa;
        const Bitboard bs = 0x003C3C3C00000000ULL & ~bp_bb & ~w_pa;
        Bitboard wb_b = wp | (wp >> 8); wb_b |= wb_b >> 16;
        Bitboard bb_b = bp_bb | (bp_bb << 8); bb_b |= bb_b << 16;
        const int32_t w_b = popcount(ws) + popcount(wb_b & ws & ~bm.att);
        const int32_t b_b = popcount(bs) + popcount(bb_b & bs & ~wm.att);
        const int32_t w_w = c0 + c1 + c2 + c3 + c4, b_w = c6 + c7 + c8 + c9 + c10;
        space_mg = int32_t((uint64_t(w_b) * uint64_t(w_w) * uint64_t(w_w) * ctx.space_recip) >> 40) -
                   int32_t((uint64_t(b_b) * uint64_t(b_w) * uint64_t(b_w) * ctx.space_recip) >> 40);
    }

    int32_t mg_score = mg_pre + mg_pass + mg_mob + mg_out + mg_thr + mg_ks + mg_coord + space_mg;
    int32_t eg_score = eg_pre + eg_pass + eg_mob + eg_out + eg_thr + eg_ks + eg_coord;

    // Extra A1..A5 (v5b)
    const int32_t w_npm = c1 * ew[EW_MAT_N_MG] + c2 * ew[EW_MAT_B_MG] + c3 * ew[EW_MAT_R_MG] + c4 * ew[EW_MAT_Q_MG];
    const int32_t b_npm = c7 * ew[EW_MAT_N_MG] + c8 * ew[EW_MAT_B_MG] + c9 * ew[EW_MAT_R_MG] + c10 * ew[EW_MAT_Q_MG];
    hce_redesign::ExtraSideInput w_in{wm.att, wm.att2, wm.n_att, wm.b_att, wm.r_att, wm.q_att, w_out, w_pa, pr.w_passed, w_fatt, w_all_sc};
    hce_redesign::ExtraSideInput b_in{bm.att, bm.att2, bm.n_att, bm.b_att, bm.r_att, bm.q_att, b_out, b_pa, pr.b_passed, b_fatt, b_all_sc};
    hce_redesign::ExtraFeatureVec ef{};
    hce_redesign::compute_extra_features(pos, w_ksq, b_ksq, w_in, b_in, w_npm, b_npm, ef);
    for (int k = 0; k < hce_redesign::EF_COUNT; ++k) {
        if (gen::EXTRA_MG_WEIGHTS[k] != 0) mg_score += ef.v[k] * gen::EXTRA_MG_WEIGHTS[k];
        if (gen::EXTRA_EG_WEIGHTS[k] != 0) eg_score += ef.v[k] * gen::EXTRA_EG_WEIGHTS[k];
        fv[COL_EXTRA_MG + k] = float(ef.v[k]);
        fv[COL_EXTRA_EG + k] = float(ef.v[k]);
    }

#ifdef HAS_HCE_V8_STRUCTURAL
    {
        const hce_v8::V8SideInput w_v8{
            wm.att, wm.att2, wm.n_att, wm.b_att, wm.r_att, wm.q_att,
            w_out, w_pa, pr.w_passed, w_pin, w_wk, w_non_p, w_q_sc, w_att_cnt, w_fatt};
        const hce_v8::V8SideInput b_v8{
            bm.att, bm.att2, bm.n_att, bm.b_att, bm.r_att, bm.q_att,
            b_out, b_pa, pr.b_passed, b_pin, b_wk, b_non_p, b_q_sc, b_att_cnt, b_fatt};
        hce_v8::eval_v8_add_scores(pos, w_ksq, b_ksq, w_v8, b_v8, c0 + c6, mg_score, eg_score);
    }
#endif

    // Initiative
    int32_t init_mg_act = 0, init_eg_act = 0;
    {
        const int wf = w_ksq & 7, bf = b_ksq & 7, wr_k = w_ksq >> 3, br_k = b_ksq >> 3;
        const int32_t outflank = std::abs(wf - bf) - std::abs(wr_k - br_k);
        const int32_t inf_v = (wr_k > 3 || br_k < 4) ? 1 : 0;
        const bool both_fl = (all_pawns & gen::QUEEN_SIDE_BB) && (all_pawns & gen::KING_SIDE_BB);
        const int32_t both_v = both_fl ? 1 : 0;
        const int32_t unwin_v = (passed_cnt == 0 && outflank < 0 && !both_fl) ? 1 : 0;
        const int32_t mg_c = gen::INITIATIVE_PASSED_WEIGHT_MG * passed_cnt + gen::INITIATIVE_PAWN_WEIGHT_MG * (c0 + c6) +
                             gen::INITIATIVE_OUTFLANKING_WEIGHT_MG * outflank + gen::INITIATIVE_INFILTRATION_WEIGHT_MG * inf_v +
                             gen::INITIATIVE_BOTH_FLANKS_WEIGHT_MG * both_v - gen::INITIATIVE_ALMOST_UNWIN_WEIGHT_MG * unwin_v + ctx.init_mg_base;
        const int32_t eg_c = ew[EW_INITIATIVE_PASSED_WEIGHT_EG] * passed_cnt + ew[EW_INITIATIVE_PAWN_WEIGHT_EG] * (c0 + c6) +
                             gen::INITIATIVE_OUTFLANKING_WEIGHT_EG * outflank + gen::INITIATIVE_INFILTRATION_WEIGHT_EG * inf_v +
                             gen::INITIATIVE_BOTH_FLANKS_WEIGHT_EG * both_v + gen::INITIATIVE_NO_NPM_WEIGHT_EG * (mat.npm == 0 ? 1 : 0) -
                             gen::INITIATIVE_ALMOST_UNWIN_WEIGHT_EG * unwin_v + ew[EW_INITIATIVE_OFFSET_EG];
        const int32_t mg_s = mg_score > 0 ? 1 : (mg_score < 0 ? -1 : 0);
        const int32_t eg_s = eg_score > 0 ? 1 : (eg_score < 0 ? -1 : 0);
        if (mg_s != 0 && mg_c < 0 && mg_c > -std::abs(mg_score)) init_mg_act = mg_s;
        if (eg_s != 0 && eg_c > -std::abs(eg_score)) init_eg_act = eg_s;
        mg_score += mg_s * std::max(std::min(mg_c, 0), -std::abs(mg_score));
        eg_score += eg_s * std::max(eg_c, -std::abs(eg_score));
    }

    const int32_t w_mm = c1 + c2 + c3 + c4, b_mm = c7 + c8 + c9 + c10;
    const int32_t p_strong = eg_score > 0 ? c0 : c6;
    int32_t sf = gen::SCALE_FACTOR_NORMAL;
    if (!((w_mm > 2 || b_mm > 2) && p_strong >= 4 && pos.halfmove <= 12 && (c2 != 1 || c8 != 1))) {
        sf = hce_redesign::get_redesign_scale_factor(pos, eg_score, c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, w_ksq, b_ksq);
    }
    const int32_t eg_t = sf != 64 ? int32_t((int64_t(eg_score) * sf) / 64) : eg_score;
    const int32_t final_sc = int32_t(
        (int64_t(mg_score) * mat.phase * gen::MG_TAPER_SCALE +
         int64_t(eg_t) * (128 - mat.phase) * gen::EG_TAPER_SCALE) / (128 * 100));
    int32_t val_stm = (pos.side == WHITE ? final_sc : -final_sc) + ew[EW_TEMPO_BONUS];
    if (pos.halfmove > 0) val_stm = int32_t(int64_t(val_stm) - (int64_t(val_stm) * pos.halfmove) / gen::EVAL_RULE50_DAMPING_DIV);
    val_stm = std::max(-gen::VALUE_KNOWN_WIN + 1, std::min(gen::VALUE_KNOWN_WIN - 1, val_stm));
    const int32_t base_hce_w = (pos.side == WHITE) ? val_stm : -val_stm;

    // Material + 736 asymmetric PST + Pawn structure
    const int32_t mdiff[5] = {c0 - c6, c1 - c7, c2 - c8, c3 - c9, c4 - c10};
    for (int pt = 0; pt < 5; ++pt) { fv[COL_MAT_MG + pt] = float(mdiff[pt]); fv[COL_MAT_EG + pt] = float(mdiff[pt]); }
    for (Bitboard t = wp; t; t &= t - 1) { const int sq = lsb(t); if (sq >= 8 && sq < 56) { fv[COL_PST_P_MG + sq - 8] += 1.0f; fv[COL_PST_P_EG + sq - 8] += 1.0f; } }
    for (Bitboard t = bp_bb; t; t &= t - 1) { const int sq = lsb(t) ^ 56; if (sq >= 8 && sq < 56) { fv[COL_PST_P_MG + sq - 8] -= 1.0f; fv[COL_PST_P_EG + sq - 8] -= 1.0f; } }
    for (int pt = 1; pt < 6; ++pt) {
        const int base_idx = (pt - 1) * 64;
        for (Bitboard t = pb[pt]; t; t &= t - 1) { const int sq = lsb(t); fv[COL_PST_NP_MG + base_idx + sq] += 1.0f; fv[COL_PST_NP_EG + base_idx + sq] += 1.0f; }
        for (Bitboard t = pb[pt + 6]; t; t &= t - 1) { const int sq = lsb(t) ^ 56; fv[COL_PST_NP_MG + base_idx + sq] -= 1.0f; fv[COL_PST_NP_EG + base_idx + sq] -= 1.0f; }
    }
    int32_t pw_mg[12] = {}, pw_eg[12] = {}, pb_mg[12] = {}, pb_eg[12] = {};
    count_pawn_features<true>(wp, bp_bb, pw_mg, pw_eg);
    count_pawn_features<false>(bp_bb, wp, pb_mg, pb_eg);
    for (int k = 0; k < 12; ++k) {
        fv[COL_PAWN_MG + k] = float(pw_mg[k] - pb_mg[k]);
        fv[COL_PAWN_EG + k] = (k >= 5) ? float(pw_eg[k] - pb_eg[k]) * 0.25f : float(pw_eg[k] - pb_eg[k]);
    }

    // Verified v8b Tier-1 Mini-HalfKP + 8 Pruned Lean Tier-2 features
    add_v8_kpst_and_t2<true>(pos, w_ksq, b_ksq, pr.w_passed, w_out, bm.att, b_pa, fv);
    add_v8_kpst_and_t2<false>(pos, b_ksq, w_ksq, pr.b_passed, b_out, wm.att, w_pa, fv);

    // Exact phase/taper/sf/rule50 scaling
    const float r50_mul = 1.0f - float(pos.halfmove) / float(gen::EVAL_RULE50_DAMPING_DIV);
    const float c_mg = r50_mul * (float(mat.phase) / 128.0f) * (float(gen::MG_TAPER_SCALE) / 100.0f);
    const float c_eg = r50_mul * (float(128 - mat.phase) / 128.0f) * (float(sf) / 64.0f) * (float(gen::EG_TAPER_SCALE) / 100.0f);
    const float eg_ks_mul = c_eg * (float(ew[EW_EG_SAFETY_SCALE]) / 100.0f);

    fv[COL_EW_STATIC + 0] = float(w_plf - b_plf) * c_mg;
    fv[COL_EW_STATIC + 1] = float(w_plf - b_plf) * eg_ks_mul;
    fv[COL_EW_STATIC + 2] = float(init_mg_act) * c_mg;
    fv[COL_EW_STATIC + 3] = float(init_eg_act) * c_eg;
    fv[COL_EW_STATIC + 4] = float(init_eg_act * passed_cnt) * c_eg;
    fv[COL_EW_STATIC + 5] = float(init_eg_act * (c0 + c6)) * c_eg;

    auto scale_r = [&](int lo, int hi, float sc) { for (int c = lo; c < hi; ++c) fv[c] *= sc; };
    scale_r(COL_MAT_MG, COL_MAT_EG, c_mg);
    scale_r(COL_MAT_EG, COL_PST_P_MG, c_eg);
    scale_r(COL_PST_P_MG, COL_PST_P_EG, c_mg);
    scale_r(COL_PST_P_EG, COL_PST_NP_MG, c_eg);
    scale_r(COL_PST_NP_MG, COL_PST_NP_EG, c_mg);
    scale_r(COL_PST_NP_EG, COL_MOB_MG, c_eg);
    scale_r(COL_MOB_MG, COL_MOB_EG, c_mg);
    scale_r(COL_MOB_EG, COL_PAWN_MG, c_eg);
    scale_r(COL_PAWN_MG, COL_PAWN_EG, c_mg);
    scale_r(COL_PAWN_EG, COL_OUT_MG, c_eg);
    scale_r(COL_OUT_MG, COL_OUT_EG, c_mg);
    scale_r(COL_OUT_EG, COL_PASS_MG, c_eg);
    scale_r(COL_PASS_MG, COL_PASS_EG, c_mg);
    scale_r(COL_PASS_EG, COL_PASS_SHARED, c_eg);
    scale_r(COL_PASS_SHARED, COL_PC_MG, c_mg + c_eg);
    scale_r(COL_PC_MG, COL_PC_EG, c_mg);
    scale_r(COL_PC_EG, COL_SHELTER_MG, c_eg);
    scale_r(COL_SHELTER_MG, COL_EXTRA_MG, c_mg);
    scale_r(COL_EXTRA_MG, COL_EXTRA_EG, c_mg);
    scale_r(COL_EXTRA_EG, COL_EW_STATIC, c_eg);
    scale_r(COL_THR_MG, COL_THR_EG, c_mg);
    scale_r(COL_THR_EG, COL_OWN_P_MG, c_eg);
    scale_r(COL_OWN_P_MG, COL_OWN_P_EG, c_mg);
    scale_r(COL_OWN_P_EG, COL_ENE_P_MG, c_eg);
    scale_r(COL_ENE_P_MG, COL_ENE_P_EG, c_mg);
    scale_r(COL_ENE_P_EG, COL_OWN_NP_MG, c_eg);
    scale_r(COL_OWN_NP_MG, COL_OWN_NP_EG, c_mg);
    scale_r(COL_OWN_NP_EG, COL_ENE_NP_MG, c_eg);
    scale_r(COL_ENE_NP_MG, COL_ENE_NP_EG, c_mg);
    scale_r(COL_ENE_NP_EG, COL_KREL_MG, c_eg);
    scale_r(COL_KREL_MG, COL_KREL_EG, c_mg);
    scale_r(COL_KREL_EG, COL_V8T2_MG, c_eg);
    scale_r(COL_V8T2_MG, COL_V8T2_EG, c_mg);
    scale_r(COL_V8T2_EG, V11_NUM_COLS, c_eg);

    uint16_t nnz = 0;
    for (int c = 0; c < V11_NUM_COLS; ++c) {
        const float qf = fv[c] * 256.0f;
        const int32_t qi = int32_t(std::llround(qf));
        if (qi != 0) {
            const int32_t cl = std::max(-32767, std::min(32767, qi));
            if (max_q_abs_out && std::abs(qi) > *max_q_abs_out) *max_q_abs_out = std::abs(qi);
            idx_out.push_back(uint16_t(c));
            valq_out.push_back(int16_t(cl));
            ++nnz;
        }
    }

    meta_out.wdl = bp.wdl;
    meta_out.base_hce = base_hce_w;
    meta_out.nnue_srch_w = 0;
    meta_out.nnue_stat_w = 0;
    meta_out.phase = int16_t(mat.phase);
    meta_out.sf = int8_t(sf);
    meta_out.flags = uint8_t(((w_mm == 0 && b_mm == 0) ? 1 : 0) | ((pos.castling != 0) ? 2 : 0) | ((uint8_t(bp.gs[5] & 3ULL)) << 5));
    meta_out.nnz = nnz;
    meta_out.nnue_depth = 0;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bitboards_init();
    pawns_init();
    endgame_init();
    zobrist_init();

    if (argc < 3) {
        std::fprintf(stderr, "Usage:\n  %s --self-check <in.bin>\n  %s <in.bin> <out_prefix> <threads>\n", argv[0], argv[0]);
        return 1;
    }

    if (std::string(argv[1]) == "--self-check") {
        std::ifstream fin(argv[2], std::ios::binary);
        if (!fin) { std::fprintf(stderr, "Cannot open %s\n", argv[2]); return 1; }
        std::vector<BinPos> rows(2000);
        fin.read(reinterpret_cast<char*>(rows.data()), std::streamsize(rows.size() * sizeof(BinPos)));
        const size_t n = size_t(fin.gcount()) / sizeof(BinPos);
        EvalContext ctx;
        ctx.ensure_tables();
        int checked = 0, mismatch = 0, max_diff = 0;
        int32_t max_q_abs = 0;
        std::vector<uint16_t> idxs;
        std::vector<int16_t> valqs;
        for (size_t i = 0; i < n; ++i) {
            idxs.clear(); valqs.clear();
            V11Meta m{};
            if (!extract_one_v10(rows[i], ctx, m, idxs, valqs, &max_q_abs)) continue;
            Position pos{};
            load_bin_pos(rows[i], pos);
            const EvalResult er = evaluate(pos, ctx, false, false);
            const int32_t ref_w = (pos.side == WHITE) ? er.score : -er.score;
            const int d = std::abs(ref_w - m.base_hce);
            if (d > max_diff) max_diff = d;
            if (d != 0) ++mismatch;
            ++checked;
        }
        std::printf("[self-check] checked=%d base_mismatch=%d max_base_diff=%d max_q_abs=%d (limit=32767)\n",
                    checked, mismatch, max_diff, max_q_abs);
        return (mismatch == 0 && max_q_abs < 32767) ? 0 : 2;
    }

    if (argc < 4) { std::fprintf(stderr, "Need <in.bin> <out_prefix> <threads> [--labeled]\n"); return 1; }
    const std::string in_path = argv[1];
    const std::string out_prefix = argv[2];
    const int n_threads = std::max(1, std::atoi(argv[3]));
    const bool is_labeled = (argc >= 5 && std::string(argv[4]) == "--labeled");

    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin) { std::fprintf(stderr, "Cannot open %s\n", in_path.c_str()); return 1; }
    const size_t rec_sz = is_labeled ? sizeof(BinPosLabeled) : sizeof(BinPos);
    const size_t total_rows = size_t(fin.tellg()) / rec_sz;
    fin.seekg(0);

    std::ofstream fm(out_prefix + "_meta.bin", std::ios::binary);
    std::ofstream fi(out_prefix + "_idx.bin", std::ios::binary);
    std::ofstream fv(out_prefix + "_valq.bin", std::ios::binary);

    constexpr size_t CHUNK_ROWS = 500000;
    std::vector<uint8_t> raw_chunk(std::min(CHUNK_ROWS, total_rows) * rec_sz);
    struct ThreadOut {
        std::vector<V11Meta> metas;
        std::vector<uint16_t> idxs;
        std::vector<int16_t> valqs;
    };
    std::vector<ThreadOut> touts(n_threads);

    size_t processed = 0, kept_total = 0, nnz_total = 0;
    while (processed < total_rows) {
        const size_t cur = std::min(CHUNK_ROWS, total_rows - processed);
        fin.read(reinterpret_cast<char*>(raw_chunk.data()), std::streamsize(cur * rec_sz));

        std::vector<std::thread> threads;
        for (int t = 0; t < n_threads; ++t) {
            const size_t s = (cur * size_t(t)) / size_t(n_threads);
            const size_t e = (cur * size_t(t + 1)) / size_t(n_threads);
            threads.emplace_back([&, t, s, e]() {
                EvalContext ctx;
                ctx.ensure_tables();
                auto& o = touts[t];
                o.metas.clear(); o.idxs.clear(); o.valqs.clear();
                o.metas.reserve(e - s);
                o.idxs.reserve((e - s) * 125);
                o.valqs.reserve((e - s) * 125);
                for (size_t i = s; i < e; ++i) {
                    V11Meta m{};
                    BinPos bp{};
                    const uint8_t* ptr = raw_chunk.data() + i * rec_sz;
                    std::memcpy(&bp, ptr, sizeof(BinPos));
                    if (extract_one_v10(bp, ctx, m, o.idxs, o.valqs)) {
                        if (is_labeled) {
                            BinPosLabeled lbl{};
                            std::memcpy(&lbl, ptr, sizeof(BinPosLabeled));
                            m.nnue_srch_w = lbl.nnue_srch_w;
                            m.nnue_stat_w = lbl.nnue_stat_w;
                            m.nnue_depth = lbl.nnue_depth;
                            if (lbl.label_flags & 1) m.flags |= 4;
                            if (lbl.label_flags & 2) m.flags |= 8;
                            if (lbl.label_flags & 8) m.flags |= 16;
                        }
                        o.metas.push_back(m);
                    }
                }
            });
        }
        for (auto& th : threads) th.join();

        for (int t = 0; t < n_threads; ++t) {
            const auto& o = touts[t];
            kept_total += o.metas.size();
            nnz_total += o.idxs.size();
            if (!o.metas.empty()) fm.write(reinterpret_cast<const char*>(o.metas.data()), std::streamsize(o.metas.size() * sizeof(V11Meta)));
            if (!o.idxs.empty()) fi.write(reinterpret_cast<const char*>(o.idxs.data()), std::streamsize(o.idxs.size() * sizeof(uint16_t)));
            if (!o.valqs.empty()) fv.write(reinterpret_cast<const char*>(o.valqs.data()), std::streamsize(o.valqs.size() * sizeof(int16_t)));
        }
        processed += cur;
        if (total_rows > 1000000 && (processed % 1000000 == 0 || processed == total_rows)) {
            std::printf("  [v11] %zu / %zu rows (kept=%zu, avg_nnz=%.1f)\n",
                        processed, total_rows, kept_total, kept_total ? double(nnz_total) / double(kept_total) : 0.0);
            std::fflush(stdout);
        }
    }
    std::printf("Extracted %s -> %zu / %zu rows, nnz=%zu (avg %.1f/row)\n",
                in_path.c_str(), kept_total, total_rows, nnz_total,
                kept_total ? double(nnz_total) / double(kept_total) : 0.0);
    return 0;
}
