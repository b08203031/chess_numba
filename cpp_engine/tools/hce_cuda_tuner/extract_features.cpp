// Multi-threaded C++ AVX2-VNNI exact feature extractor for official C++ HCE (v5b+).
// Extracts 1,123 exact linear features:
//   - 1,052 core v5b linear features (full 736 asymmetric PST, Material, Mobility, Pawn, Outpost,
//     Passed, Shelter/Storm, Extra A1-A5)
//   - 36 mathematically independent IMBALANCE_QUADRATIC lower-triangle terms (21 OURS + 15 THEIRS)
//   - 35 pure static linear DEFAULT_EVAL_WEIGHTS terms (Pieces/Coord, PassedFile, KingPawnDist,
//     PawnlessFlank, BlockedStorm, Initiative)
// Includes built-in `--self-check` verifying exact 0-cp baseline parity with evaluate() and
// finite-difference linearity of every Phase-1 DEFAULT_EVAL_WEIGHTS feature.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "bitboard.h"
#include "endgame.h"
#include "eval.h"
#include "hce_redesign_eval.h"
#include "material.h"
#include "movegen.h"
#include "nnue.h"
#include "pawns.h"
#include "position.h"
#include "search.h"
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

struct OutMeta {
    float wdl;
    int32_t base_hce;  // Official C++ HCE (v5b) exact white-perspective score
    int32_t nnue;      // Optional net.nnue white-perspective score
    int16_t phase;
    int8_t sf;
    uint8_t flags;     // bit0=is_kp (w_mm==0 && b_mm==0), bit1=has_castling
    uint8_t rule50;
    uint8_t pad0;
    uint16_t nnz;
    float mg_part;     // c_mg * mg_score (already includes MG_TAPER_SCALE/100)
    float eg_part;     // c_eg * eg_score (already includes sf/64 & EG_TAPER_SCALE/100)
    float tempo_part;
};
static_assert(sizeof(OutMeta) == 32, "OutMeta must be 32 bytes");

constexpr int COL_MAT_MG = 0;         // 5
constexpr int COL_MAT_EG = 5;         // 5
constexpr int COL_PST_P_MG = 10;      // 48 (sq 8..55)
constexpr int COL_PST_P_EG = 58;      // 48
constexpr int COL_PST_NP_MG = 106;    // 5*64 = 320 (full 64-sq asymmetric N,B,R,Q,K)
constexpr int COL_PST_NP_EG = 426;    // 320
constexpr int COL_MOB_MG = 746;       // 9+14+15+28 = 66
constexpr int COL_MOB_EG = 812;       // 66
constexpr int COL_PAWN_MG = 878;      // 12
constexpr int COL_PAWN_EG = 890;      // 12
constexpr int COL_OUT_MG = 902;       // 6: N[3..5], B[3..5]
constexpr int COL_OUT_EG = 908;       // 6
constexpr int COL_PASS_MG = 914;      // 7: r[1..6], EW_PASSED_FILE_BONUS_MG (34)
constexpr int COL_PASS_EG = 921;      // 7: r[1..6], EW_PASSED_FILE_BONUS_EG (35)
constexpr int COL_PASS_SHARED = 928;  // 10: phalanx[2..6], conn[2..6]
constexpr int COL_PC_MG = 938;        // 12: EW pieces/coord MG
constexpr int COL_PC_EG = 950;        // 13: EW pieces/coord EG + EW_KING_PAWN_DIST_PENALTY_EG (123)
constexpr int COL_SHELTER_MG = 963;   // 28: 4*7
constexpr int COL_STORM_MG = 991;     // 28: 4*7
constexpr int COL_EXTRA_MG = 1019;    // 30: EXTRA_MG_WEIGHTS[0..29]
constexpr int COL_EXTRA_EG = 1049;    // 30: EXTRA_EG_WEIGHTS[0..29]
constexpr int COL_IMB_OURS = 1079;    // 21: IMBALANCE_QUADRATIC_OURS lower triangle (pt2 <= pt1)
constexpr int COL_IMB_THEIRS = 1100;  // 15: IMBALANCE_QUADRATIC_THEIRS strict lower triangle (pt2 < pt1)
constexpr int COL_EW_STATIC = 1115;   // 8: PAWNLESS_FLANK_{MG,EG}, BLOCKED_STORM{,_EG}, INIT_{OFF_MG,OFF_EG,PASS_EG,PAWN_EG}
constexpr int NUM_COLS = 1123;

inline void load_bin_pos(const BinPos& bp, Position& pos, bool full_keys = false) {
    std::memcpy(pos.pieces, bp.pb, sizeof(pos.pieces));
    std::memcpy(pos.occ, bp.occ, sizeof(pos.occ));
    pos.side = int8_t(bp.gs[0]);
    pos.castling = uint8_t(bp.gs[1] & 15ULL);
    pos.ep = (bp.gs[2] < 64ULL) ? uint8_t(bp.gs[2]) : uint8_t(NO_SQ);
    pos.halfmove = int16_t(std::min<uint64_t>(255ULL, bp.gs[3]));
    std::memset(pos.mailbox, -1, 64);
    uint64_t psqt = 0;
    uint64_t pkey = 0, mkey = 0;
    uint64_t npk[2] = {0, 0};
    for (int p = 0; p < 12; ++p) {
        const int pt = p % 6, color = p < 6 ? WHITE : BLACK;
        for (Bitboard b = pos.pieces[p]; b; b &= b - 1) {
            const int sq = lsb(b);
            pos.mailbox[sq] = int8_t(p);
            psqt += gen::PST_PACKED[p][sq];
            if (full_keys) {
                const uint64_t diff = gen::PIECE_SQUARE_KEYS[p][sq];
                const uint64_t is_p = uint64_t(pt == PAWN);
                const uint64_t is_m = uint64_t(uint32_t(pt - 1) <= 1u);
                pkey ^= diff & (uint64_t(0) - is_p);
                mkey ^= diff & (uint64_t(0) - is_m);
                npk[color] ^= diff & (is_p - 1ULL);
            } else if (p == 0 || p == 6) {
                pkey ^= gen::PIECE_SQUARE_KEYS[p][sq];
            }
        }
    }
    pos.psqt = psqt;
    pos.pawn_key = pkey;
    pos.minor_key = mkey;
    pos.np_key[0] = npk[0];
    pos.np_key[1] = npk[1];
    if (full_keys) {
        // Sanitize castling & EP so full alpha-beta search never hits an invalid board state.
        static const int REQ[4][5] = {{1, 5, 4, 3, 7}, {2, 5, 4, 3, 0}, {4, 11, 60, 9, 63}, {8, 11, 60, 9, 56}};
        uint8_t clean_c = 0;
        for (const auto& r : REQ) {
            if ((pos.castling & r[0]) && ((pos.pieces[r[1]] >> r[2]) & 1ULL) && ((pos.pieces[r[3]] >> r[4]) & 1ULL))
                clean_c |= uint8_t(r[0]);
        }
        pos.castling = clean_c;
        if (pos.ep != NO_SQ) {
            const int r = pos.ep >> 3;
            const int exp_r = (pos.side == WHITE) ? 5 : 2;
            const int pawn_sq = pos.ep + (pos.side == WHITE ? -8 : 8);
            const int pushed_p = (pos.side == WHITE) ? 6 : 0;
            if (r != exp_r || !((pos.pieces[pushed_p] >> pawn_sq) & 1ULL) || ((pos.occ[2] >> pos.ep) & 1ULL))
                pos.ep = NO_SQ;
        }
        pos.key = pos.compute_hash();
    } else {
        pos.key = 0;
    }
}

inline Bitboard king_blockers_local(Bitboard king_bb, int king_sq, Bitboard all_occ,
                                    Bitboard e_bi, Bitboard e_rk, Bitboard e_q) {
    if (!king_bb) return 0;
    Bitboard snipers = (ROOK_RAYS[king_sq] & (e_rk | e_q)) | (BISHOP_RAYS[king_sq] & (e_bi | e_q));
    if (!snipers) return 0;
    Bitboard blockers = 0;
    const Bitboard occ_no_snipers = all_occ ^ snipers;
    for (; snipers; snipers &= snipers - 1) {
        const Bitboard b = SQUARES_BETWEEN[king_sq][lsb(snipers)] & occ_no_snipers;
        if (b && !more_than_one(b)) blockers |= b;
    }
    return blockers;
}

inline int32_t side_king_pawn_prox_local(Bitboard pawns_bb, int king_sq) {
    if (!pawns_bb) return 0;
    if (pawns_bb & KING_ATTACKS[king_sq]) return 1;
    for (int d = 2; d <= 7; ++d)
        if (pawns_bb & KING_RING_MASKS[king_sq][d]) return d;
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
        int our_r = ours ? (COLOR == 0 ? (lsb(ours) >> 3) : (7 - (msb(ours) >> 3))) : 0;
        int their_r = theirs ? (COLOR == 0 ? (lsb(theirs) >> 3) : (7 - (msb(theirs) >> 3))) : 0;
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
                                 float fv[NUM_COLS], int32_t& blocked_storm_cnt) {
    int best_sq = ksq;
    int32_t best_mg = eval_shelter_mg_only<COLOR>(pos, ksq, ew);
    if (cr & uint32_t(ks_f)) {
        int32_t mg = eval_shelter_mg_only<COLOR>(pos, ks_sq, ew);
        if (mg > best_mg) { best_mg = mg; best_sq = ks_sq; }
    }
    if (cr & uint32_t(qs_f)) {
        int32_t mg = eval_shelter_mg_only<COLOR>(pos, qs_sq, ew);
        if (mg > best_mg) { best_mg = mg; best_sq = qs_sq; }
    }
    const Bitboard rank_mask =
        (COLOR == 0 ? WHITE_FORWARD_RANKS[best_sq] : BLACK_FORWARD_RANKS[best_sq]) | RANK_MASKS[best_sq >> 3];
    const Bitboard fp = pos.pieces[COLOR == 0 ? 0 : 6] & rank_mask;
    const Bitboard ep = pos.pieces[COLOR == 0 ? 6 : 0] & rank_mask;
    const int cf = std::max(1, std::min(6, best_sq & 7));
    int32_t blk = 0;
    for (int f = cf - 1; f <= cf + 1; ++f) {
        const Bitboard fm = FILE_MASKS[f];
        const Bitboard ours = fp & fm, theirs = ep & fm;
        int our_r = ours ? (COLOR == 0 ? (lsb(ours) >> 3) : (7 - (msb(ours) >> 3))) : 0;
        int their_r = theirs ? (COLOR == 0 ? (lsb(theirs) >> 3) : (7 - (msb(theirs) >> 3))) : 0;
        const int d = f < 4 ? f : 7 - f;
        if (our_r <= 6) fv[COL_SHELTER_MG + d * 7 + our_r] += sgn;
        if (our_r > 0 && our_r == their_r - 1) {
            if (their_r == 2) ++blk;
        } else {
            if (their_r <= 6) fv[COL_STORM_MG + d * 7 + their_r] += sgn;
        }
    }
    blocked_storm_cnt = blk;
}

template <bool IS_W>
inline void count_pawn_features(Bitboard fp, Bitboard ep, int32_t mg_c[12], int32_t eg_c[12]) {
    constexpr int ENEMY_SIDE = IS_W ? 1 : 0;
    for (Bitboard t = fp; t; t &= t - 1) {
        const int sq = lsb(t);
        const int r = sq >> 3, f = sq & 7;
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

bool extract_one(const BinPos& bp, EvalContext& ectx, NnueState* nnue,
                 SearchPool* srch_pool, uint64_t search_nodes, uint8_t& tt_gen,
                 Position& pos, float fv[NUM_COLS], OutMeta& om) {
    if (!bp.pb[5] || !bp.pb[11]) return false;
    const bool do_srch = (srch_pool != nullptr && search_nodes > 0);
    load_bin_pos(bp, pos, do_srch);

    const int32_t* ew = ectx.ew;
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

    const int w_ksq = lsb(wk_bb), b_ksq = lsb(bk_bb);
    const int32_t c0 = popcount(wp), c1 = popcount(wn), c2 = popcount(wb), c3 = popcount(wr), c4 = popcount(wq);
    const int32_t c6 = popcount(bp_bb), c7 = popcount(bn), c8 = popcount(bb), c9 = popcount(br), c10 = popcount(bq);
    const int32_t counts[12] = {c0, c1, c2, c3, c4, 1, c6, c7, c8, c9, c10, 1};

    int32_t psqt_mg = 0, psqt_eg = 0;
    unpack_swar(pos.psqt, psqt_mg, psqt_eg);
    const MaterialResult mat = probe_material_table_sig(c0, c1, c2, c3, c4, c6, c7, c8, c9, c10,
                                                        ew, ectx.ew_sig, ectx.material_table);
    const PawnEvalResult pr = evaluate_pawn_structure_kings(pos, w_ksq, b_ksq, ectx.pawn_table, ew);

    const int32_t mg_pre = psqt_mg + mat.mg_val + pr.mg;
    const int32_t eg_pre = psqt_eg + mat.eg_val + pr.eg;
    if (std::abs((mg_pre + eg_pre) / 2) > gen::LAZY_EVAL_THRESHOLD + int32_t(floor_div_const<64>(mat.npm))) {
        return false;
    }

    std::memset(fv, 0, NUM_COLS * sizeof(float));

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
    const Bitboard bishop_xray_occ = all_occ ^ wq ^ bq;
    const Bitboard w_rk_xray = bishop_xray_occ ^ wr;
    const Bitboard b_rk_xray = bishop_xray_occ ^ br;
    const Bitboard q_all = wq | bq;
    const Bitboard w_out = 0x0000FFFFFF000000ULL & w_pa & ~pr.b_span;
    const Bitboard b_out = 0x000000FFFFFF0000ULL & b_pa & ~pr.w_span;
    const Bitboard w_blk = king_blockers_local(wk_bb, w_ksq, all_occ, bb, br, bq);
    const Bitboard b_blk = king_blockers_local(bk_bb, b_ksq, all_occ, wb, wr, wq);
    const Bitboard w_pin = w_blk & w_occ, b_pin = b_blk & b_occ;
    const Bitboard w_ma = ~(b_pa | w_blk_low | wq | wk_bb | w_blk);
    const Bitboard b_ma = ~(w_pa | b_blk_low | bq | bk_bb | b_blk);
    const Bitboard w_k_adj = KING_ATTACKS[w_ksq], b_k_adj = KING_ATTACKS[b_ksq];
    const Bitboard w_kz = w_raw_kz & ~w_dpa, b_kz = b_raw_kz & ~b_dpa;
    const int32_t w_blk_c = wb ? popcount(wp & all_shr8 & CENTER_FILES) : 0;
    const int32_t b_blk_c = bb ? popcount(bp_bb & all_shl8 & CENTER_FILES) : 0;

    struct SOut {
        Bitboard att, att2, n_att, b_att, r_att, q_att;
        int32_t en_cnt, en_wt, en_k_cnt;
        int32_t mob_mg, mob_eg, mob_mg_pure, out_mg, out_eg;
    };
    auto run_side_mob = [&](bool is_w, SOut& so) {
        const float sgn = is_w ? 1.0f : -1.0f;
        const int off = is_w ? 0 : 6, eoff = is_w ? 6 : 0;
        const int cr_mask = is_w ? 3 : 12;
        const Bitboard own_p = pb[off], kn_bb = pb[off + 1], bi_bb = pb[off + 2], rk_bb = pb[off + 3], qn_bb = pb[off + 4];
        const Bitboard e_r_bb = pb[eoff + 3], e_b_bb = pb[eoff + 2];
        const Bitboard own_occ = pos.occ[is_w ? 0 : 1];
        const Bitboard rk_xray = is_w ? w_rk_xray : b_rk_xray;
        const int own_ksq = is_w ? w_ksq : b_ksq;
        const Bitboard e_kzone = is_w ? b_kz : w_kz;
        const Bitboard e_kadj = is_w ? b_k_adj : w_k_adj;
        const Bitboard own_pin = is_w ? w_pin : b_pin;
        const Bitboard own_mob_a = is_w ? w_ma : b_ma;
        const Bitboard own_out = is_w ? w_out : b_out;
        const Bitboard own_pa = is_w ? w_pa : b_pa;
        const Bitboard own_dpa = is_w ? w_dpa : b_dpa;
        const Bitboard own_k_adj = is_w ? w_k_adj : b_k_adj;
        const int32_t blk_c = is_w ? w_blk_c : b_blk_c;
        Bitboard own_att = own_pa | own_k_adj;
        Bitboard own_att2 = own_dpa | (own_k_adj & own_pa);
        Bitboard kn_att = 0, bi_att = 0, rk_att = 0, qn_att = 0;
        int32_t mob_mg = 0, mob_eg = 0, oth_mg = 0, oth_eg = 0, out_mg = 0, out_eg = 0;
        int32_t en_cnt = 0, en_wt = 0, en_k_cnt = 0;
        const Bitboard behind_pawns = is_w ? (all_pawns >> 8) : (all_pawns << 8);
        const Bitboard own_out_empty = own_out & ~own_occ;

        for (Bitboard t = kn_bb; t; t &= t - 1) {
            const int sq = lsb(t); const Bitboard sq_b = sq_bb(sq);
            const Bitboard att = (own_pin & sq_b) ? 0ULL : KNIGHT_ATTACKS[sq];
            own_att2 |= own_att & att; own_att |= att; kn_att |= att;
            const int m = popcount(att & own_mob_a);
            mob_mg += gen::KNIGHT_MOBILITY_BONUS[m][0]; mob_eg += gen::KNIGHT_MOBILITY_BONUS[m][1];
            fv[COL_MOB_MG + m] += sgn; fv[COL_MOB_EG + m] += sgn;
            const int32_t kd = CHEBYSHEV_DIST[sq][own_ksq];
            oth_mg -= ew[EW_KING_PROTECTOR_MG] * kd; oth_eg -= ew[EW_KING_PROTECTOR_EG] * kd;
            fv[COL_PC_MG + 0] -= sgn * kd; fv[COL_PC_EG + 0] -= sgn * kd;
            if (behind_pawns & sq_b) {
                oth_mg += ew[EW_MINOR_BEHIND_PAWN_MG]; oth_eg += ew[EW_MINOR_BEHIND_PAWN_EG];
                fv[COL_PC_MG + 1] += sgn; fv[COL_PC_EG + 1] += sgn;
            }
            if (att & e_kzone) { ++en_cnt; en_wt += ew[EW_KING_ATTACK_WEIGHT_N]; en_k_cnt += popcount(att & e_kadj); }
            if (sq_b & own_out) {
                const int rr = is_w ? (sq >> 3) : (7 - (sq >> 3));
                out_mg += gen::OUTPOST_BONUS_KNIGHT[rr][0]; out_eg += gen::OUTPOST_BONUS_KNIGHT[rr][1];
                if (rr >= 3 && rr <= 5) { fv[COL_OUT_MG + (rr - 3)] += sgn; fv[COL_OUT_EG + (rr - 3)] += sgn; }
            } else if (att & own_out_empty) {
                out_mg += ew[EW_REACHABLE_OUTPOST_MG]; out_eg += ew[EW_REACHABLE_OUTPOST_EG];
                fv[COL_PC_MG + 2] += sgn; fv[COL_PC_EG + 2] += sgn;
            }
        }
        constexpr Bitboard CENTER_SQ = 0x0000001818000000ULL;
        constexpr Bitboard LONG_DIAG = 0x8142240000244281ULL;
        if (bi_bb) {
            const int32_t opc = is_w ? c0 : c6;
            const int32_t dp = popcount(own_p & gen::DARK_SQUARES), lp = opc - dp;
            const int32_t bp_mult = 1 + gen::BISHOP_PAWNS_CENTER_BLOCKED_FACTOR * blk_c;
            for (Bitboard t = bi_bb; t; t &= t - 1) {
                const int sq = lsb(t); const Bitboard sq_b = sq_bb(sq);
                Bitboard att = bishop_attacks(sq, bishop_xray_occ);
                if (own_pin & sq_b) att &= LINE_BB[own_ksq][sq];
                own_att2 |= own_att & att; own_att |= att; bi_att |= att;
                const int m = popcount(att & own_mob_a);
                mob_mg += gen::BISHOP_MOBILITY_BONUS[m][0]; mob_eg += gen::BISHOP_MOBILITY_BONUS[m][1];
                fv[COL_MOB_MG + 9 + m] += sgn; fv[COL_MOB_EG + 9 + m] += sgn;
                const int32_t kd = CHEBYSHEV_DIST[sq][own_ksq];
                oth_mg -= ew[EW_KING_PROTECTOR_MG] * kd; oth_eg -= ew[EW_KING_PROTECTOR_EG] * kd;
                fv[COL_PC_MG + 0] -= sgn * kd; fv[COL_PC_EG + 0] -= sgn * kd;
                if (behind_pawns & sq_b) {
                    oth_mg += ew[EW_MINOR_BEHIND_PAWN_MG]; oth_eg += ew[EW_MINOR_BEHIND_PAWN_EG];
                    fv[COL_PC_MG + 1] += sgn; fv[COL_PC_EG + 1] += sgn;
                }
                const int32_t sc = ((sq_b & gen::DARK_SQUARES) ? dp : lp) * bp_mult;
                oth_mg -= ew[EW_BISHOP_PAWNS_PENALTY_MG] * sc; oth_eg -= ew[EW_BISHOP_PAWNS_PENALTY_EG] * sc;
                fv[COL_PC_MG + 3] -= sgn * sc; fv[COL_PC_EG + 3] -= sgn * sc;
                if (att & e_kzone) { ++en_cnt; en_wt += ew[EW_KING_ATTACK_WEIGHT_B]; en_k_cnt += popcount(att & e_kadj); }
                if (sq_b & own_out) {
                    const int rr = is_w ? (sq >> 3) : (7 - (sq >> 3));
                    out_mg += gen::OUTPOST_BONUS_BISHOP[rr][0]; out_eg += gen::OUTPOST_BONUS_BISHOP[rr][1];
                    if (rr >= 3 && rr <= 5) { fv[COL_OUT_MG + 3 + (rr - 3)] += sgn; fv[COL_OUT_EG + 3 + (rr - 3)] += sgn; }
                }
                if (sq_b & LONG_DIAG) {
                    if (more_than_one(bishop_attacks(sq, all_pawns) & CENTER_SQ)) {
                        oth_mg += ew[EW_LONG_DIAGONAL_BISHOP_MG]; oth_eg += ew[EW_LONG_DIAGONAL_BISHOP_EG];
                        fv[COL_PC_MG + 4] += sgn; fv[COL_PC_EG + 4] += sgn;
                    }
                }
            }
        }
        const int kf = own_ksq & 7;
        const int32_t tr_mult = (pos.castling & cr_mask) ? 1 : 2;
        for (Bitboard t = rk_bb; t; t &= t - 1) {
            const int sq = lsb(t); const Bitboard sq_b = sq_bb(sq);
            Bitboard att = rook_attacks(sq, rk_xray);
            if (own_pin & sq_b) att &= LINE_BB[own_ksq][sq];
            own_att2 |= own_att & att; own_att |= att; rk_att |= att;
            const int m = popcount(att & own_mob_a);
            mob_mg += gen::ROOK_MOBILITY_BONUS[m][0]; mob_eg += gen::ROOK_MOBILITY_BONUS[m][1];
            fv[COL_MOB_MG + 23 + m] += sgn; fv[COL_MOB_EG + 23 + m] += sgn;
            const int rf = sq & 7;
            if (m <= 3 && (own_p & FILE_MASKS[rf]) && ((kf < 4) == (rf < kf))) {
                oth_mg -= ew[EW_TRAPPED_ROOK_MG] * tr_mult; oth_eg -= ew[EW_TRAPPED_ROOK_EG] * tr_mult;
                fv[COL_PC_MG + 5] -= sgn * tr_mult; fv[COL_PC_EG + 5] -= sgn * tr_mult;
            }
            if (q_all & FILE_MASKS[rf]) {
                oth_mg += ew[EW_ROOK_ON_QUEEN_FILE_MG]; oth_eg += ew[EW_ROOK_ON_QUEEN_FILE_EG];
                fv[COL_PC_MG + 6] += sgn; fv[COL_PC_EG + 6] += sgn;
            }
            if (att & e_kzone) { ++en_cnt; en_wt += ew[EW_KING_ATTACK_WEIGHT_R]; en_k_cnt += popcount(att & e_kadj); }
        }
        for (Bitboard t = qn_bb; t; t &= t - 1) {
            const int sq = lsb(t); const Bitboard sq_b = sq_bb(sq);
            Bitboard att = queen_attacks(sq, all_occ);
            if (own_pin & sq_b) att &= LINE_BB[own_ksq][sq];
            own_att2 |= own_att & att; own_att |= att; qn_att |= att;
            const int m = popcount(att & own_mob_a);
            mob_mg += gen::QUEEN_MOBILITY_BONUS[m][0]; mob_eg += gen::QUEEN_MOBILITY_BONUS[m][1];
            fv[COL_MOB_MG + 38 + m] += sgn; fv[COL_MOB_EG + 38 + m] += sgn;
            if (att & e_kzone) { ++en_cnt; en_wt += ew[EW_KING_ATTACK_WEIGHT_Q]; en_k_cnt += popcount(att & e_kadj); }
            const Bitboard snipers = (ROOK_RAYS[sq] & e_r_bb) | (BISHOP_RAYS[sq] & e_b_bb);
            if (snipers) {
                const Bitboard occ_sn = all_occ ^ snipers;
                bool is_weak = false;
                for (Bitboard ts = snipers; ts && !is_weak; ts &= ts - 1) {
                    const Bitboard blk_b = SQUARES_BETWEEN[sq][lsb(ts)] & occ_sn;
                    if (blk_b && !more_than_one(blk_b)) is_weak = true;
                }
                if (is_weak) {
                    oth_mg -= ew[EW_WEAK_QUEEN_MG]; oth_eg -= ew[EW_WEAK_QUEEN_EG];
                    fv[COL_PC_MG + 7] -= sgn; fv[COL_PC_EG + 7] -= sgn;
                }
            }
        }
        so = {own_att, own_att2, kn_att, bi_att, rk_att, qn_att, en_cnt, en_wt, en_k_cnt,
              mob_mg + oth_mg, mob_eg + oth_eg, mob_mg, out_mg, out_eg};
    };

    SOut wm{}, bm{};
    run_side_mob(true, wm);
    run_side_mob(false, bm);
    const int32_t mg_mob = wm.mob_mg - bm.mob_mg, eg_mob = wm.mob_eg - bm.mob_eg;
    const int32_t mg_out = wm.out_mg - bm.out_mg, eg_out = wm.out_eg - bm.out_eg;
    const int32_t mg_mob_p = wm.mob_mg_pure - bm.mob_mg_pure;
    const int32_t w_att_cnt = popcount(w_raw_kz & b_pa) + bm.en_cnt;
    const int32_t b_att_cnt = popcount(b_raw_kz & w_pa) + wm.en_cnt;

    // Threats (frozen non-static baseline term)
    const Bitboard w_non_p = w_nk ^ wp, b_non_p = b_nk ^ bp_bb;
    const Bitboard w_str = w_pa | (wm.att2 & ~bm.att2), b_str = b_pa | (bm.att2 & ~wm.att2);
    const Bitboard w_wk = (wp | w_non_p) & bm.att & ~w_str;
    const Bitboard b_wk = (bp_bb | b_non_p) & wm.att & ~b_str;
    const Bitboard w_safe = ~bm.att | wm.att, b_safe = ~wm.att | bm.att;
    auto run_threats = [&](bool is_w, int32_t& mgt, int32_t& egt) {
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
        const int32_t sp_c = popcount(safe_pa & e_np);
        if (sp_c) { mg += ew[EW_THREAT_SAFE_PAWN_MG] * sp_c; eg += ew[EW_THREAT_SAFE_PAWN_EG] * sp_c; }
        const Bitboard mthr = (own_m.n_att | own_m.b_att) & ((e_np & e_str) | e_wk);
        if (mthr) for (int pt = 0; pt < 5; ++pt) { const int32_t k = popcount(mthr & pb[eoff + pt]); if (k) { mg += ew[EW_THREAT_BY_MINOR_BASE + 2 * pt] * k; eg += ew[EW_THREAT_BY_MINOR_BASE + 2 * pt + 1] * k; } }
        const Bitboard rthr = own_m.r_att & e_wk;
        if (rthr) for (int pt = 0; pt < 5; ++pt) { const int32_t k = popcount(rthr & pb[eoff + pt]); if (k) { mg += ew[EW_THREAT_BY_ROOK_BASE + 2 * pt] * k; eg += ew[EW_THREAT_BY_ROOK_BASE + 2 * pt + 1] * k; } }
        if (KING_ATTACKS[own_ksq] & e_wk) { mg += ew[EW_THREAT_BY_KING_MG]; eg += ew[EW_THREAT_BY_KING_EG]; }
        const int32_t hc = popcount(e_wk & (~em.att | (e_np & own_m.att2)));
        if (hc) { mg += ew[EW_THREAT_HANGING_MG] * hc; eg += ew[EW_THREAT_HANGING_EG] * hc; }
        const int32_t rc = popcount(em.att & ~e_str & own_m.att);
        if (rc) { mg += ew[EW_THREAT_RESTRICTED_PIECE_MG] * rc; eg += ew[EW_THREAT_RESTRICTED_PIECE_EG] * rc; }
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
        const int32_t pc = popcount(pa & e_np);
        if (pc) { mg += ew[EW_THREAT_PAWN_PUSH_MG] * pc; eg += ew[EW_THREAT_PAWN_PUSH_EG] * pc; }
        const Bitboard eq = pb[eoff + 4];
        if (eq && !more_than_one(eq)) {
            const int eq_sq = lsb(eq);
            const Bitboard safe_qt = own_ma & ~e_str;
            const int32_t koqc = popcount(own_m.n_att & KNIGHT_ATTACKS[eq_sq] & safe_qt);
            if (koqc) { mg += ew[EW_THREAT_KNIGHT_ON_QUEEN_MG] * koqc; eg += ew[EW_THREAT_KNIGHT_ON_QUEEN_EG] * koqc; }
            const Bitboard soq_c = safe_qt & own_m.att2;
            Bitboard soq = 0;
            if (own_m.b_att & BISHOP_RAYS[eq_sq] & soq_c) soq |= own_m.b_att & bishop_attacks(eq_sq, all_occ) & soq_c;
            if (own_m.r_att & ROOK_RAYS[eq_sq] & soq_c) soq |= own_m.r_att & rook_attacks(eq_sq, all_occ) & soq_c;
            const int32_t soqc = popcount(soq);
            if (soqc) { mg += ew[EW_THREAT_SLIDER_ON_QUEEN_MG] * soqc; eg += ew[EW_THREAT_SLIDER_ON_QUEEN_EG] * soqc; }
        }
        mgt = mg; egt = eg;
    };
    int32_t w_mgt = 0, w_egt = 0, b_mgt = 0, b_egt = 0;
    run_threats(true, w_mgt, w_egt); run_threats(false, b_mgt, b_egt);
    const int32_t mg_thr = w_mgt - b_mgt, eg_thr = w_egt - b_egt;

    // King safety
    const Bitboard w_flank = gen::KING_FLANKS[w_ksq & 7], b_flank = gen::KING_FLANKS[b_ksq & 7];
    const Bitboard w_fa_mask = w_flank & 0x000000FFFFFFFFFFULL;
    const Bitboard b_fa_mask = b_flank & 0xFFFFFFFFFF000000ULL;
    const Bitboard w_b1 = bm.att & w_fa_mask, b_b1 = wm.att & b_fa_mask;
    const int32_t w_fatt = popcount(w_b1) + popcount(w_b1 & bm.att2);
    const int32_t w_fdef = popcount(wm.att & w_fa_mask);
    const int32_t b_fatt = popcount(b_b1) + popcount(b_b1 & wm.att2);
    const int32_t b_fdef = popcount(bm.att & b_fa_mask);
    const bool w_ndef = (wm.n_att & w_k_adj) != 0, b_ndef = (bm.n_att & b_k_adj) != 0;
    const int32_t w_pin_c = popcount(w_blk), b_pin_c = popcount(b_blk);

    Bitboard w_all_sc = 0, b_all_sc = 0;
    auto run_ks = [&](bool is_w, int32_t att_c, int32_t p_cnt, int32_t fa, int32_t fd, int32_t mg_md, int32_t mg_sh, bool ndef,
                      Bitboard& out_all_sc) -> int32_t {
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
        out_all_sc = r_sc | q_sc | b_sc | n_sc;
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
    const int32_t w_danger = run_ks(true, w_att_cnt, w_pin_c, w_fatt, w_fdef, -mg_mob_p, pr.w_sh_mg, w_ndef, w_all_sc);
    const int32_t b_danger = run_ks(false, b_att_cnt, b_pin_c, b_fatt, b_fdef, mg_mob_p, pr.b_sh_mg, b_ndef, b_all_sc);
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
    const int32_t w_ext_mg = ew[EW_FLANK_ATTACKS_MG] * w_fatt + (w_plf ? ew[EW_PAWNLESS_FLANK_MG] : 0);
    const int32_t w_ext_eg = ew[EW_FLANK_ATTACKS_EG] * w_fatt + (w_plf ? ew[EW_PAWNLESS_FLANK_EG] : 0);
    const int32_t b_ext_mg = ew[EW_FLANK_ATTACKS_MG] * b_fatt + (b_plf ? ew[EW_PAWNLESS_FLANK_MG] : 0);
    const int32_t b_ext_eg = ew[EW_FLANK_ATTACKS_EG] * b_fatt + (b_plf ? ew[EW_PAWNLESS_FLANK_EG] : 0);
    const int32_t mg_ks = (pr.w_sh_mg + w_ext_mg - w_pen_mg) - (pr.b_sh_mg + b_ext_mg - b_pen_mg);
    int32_t eg_ks = int32_t((int64_t((pr.w_sh_eg + w_ext_eg - w_pen_eg) - (pr.b_sh_eg + b_ext_eg - b_pen_eg)) * ew[EW_EG_SAFETY_SCALE]) / 100);
    const int32_t w_kpd = side_king_pawn_prox_local(wp, w_ksq), b_kpd = side_king_pawn_prox_local(bp_bb, b_ksq);
    eg_ks += (w_kpd - b_kpd) * ew[EW_KING_PAWN_DIST_PENALTY_EG];
    fv[COL_PC_EG + 12] = float(w_kpd - b_kpd);

    int32_t w_bst = 0, b_bst = 0;
    add_shelter_features<0>(pos, w_ksq, uint32_t(pos.castling), 1, 2, 6, 2, ew, 1.0f, fv, w_bst);
    add_shelter_features<1>(pos, b_ksq, uint32_t(pos.castling), 4, 8, 62, 58, ew, -1.0f, fv, b_bst);

    // Passed pawns
    int32_t mg_pass = 0, eg_pass = 0;
    const int32_t passed_cnt = popcount(pr.w_passed) + popcount(pr.b_passed);
    auto run_passed = [&](bool is_w, Bitboard passed_bb, int32_t& mgo, int32_t& ego) {
        const float sgn = is_w ? 1.0f : -1.0f;
        const Bitboard f_p = is_w ? wp : bp_bb, e_p = is_w ? bp_bb : wp;
        const Bitboard f_rq = is_w ? (wr | wq) : (br | bq);
        const Bitboard e_rq = is_w ? (br | bq) : (wr | wq);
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
        auto fm = [](Bitboard p) -> uint8_t { p |= p >> 32; p |= p >> 16; p |= p >> 8; return uint8_t(p); };
        const uint8_t wf = fm(wp), bf = fm(bp_bb);
        const Bitboard open_bb = uint64_t(uint8_t(~(wf | bf))) * 0x0101010101010101ULL;
        const Bitboard ws_bb = uint64_t(uint8_t(~wf & bf)) * 0x0101010101010101ULL;
        const Bitboard bs_bb = uint64_t(uint8_t(~bf & wf)) * 0x0101010101010101ULL;
        const int32_t od = popcount(wr & open_bb) - popcount(br & open_bb);
        const int32_t sd = popcount(wr & ws_bb) - popcount(br & bs_bb);
        fv[COL_PC_MG + 10] = float(od); fv[COL_PC_EG + 10] = float(od);
        fv[COL_PC_MG + 11] = float(sd); fv[COL_PC_EG + 11] = float(sd);
    }

    // Space
    int32_t space_mg = 0;
    if (mat.npm >= ectx.space_threshold) {
        const Bitboard ws = 0x000000003C3C3C00ULL & ~wp & ~b_pa;
        const Bitboard bs = 0x003C3C3C00000000ULL & ~bp_bb & ~w_pa;
        Bitboard wb_b = wp | (wp >> 8); wb_b |= wb_b >> 16;
        Bitboard bb_b = bp_bb | (bp_bb << 8); bb_b |= bb_b << 16;
        const int32_t w_b = popcount(ws) + popcount(wb_b & ws & ~bm.att);
        const int32_t b_b = popcount(bs) + popcount(bb_b & bs & ~wm.att);
        const int32_t w_w = c0 + c1 + c2 + c3 + c4, b_w = c6 + c7 + c8 + c9 + c10;
        space_mg = int32_t((uint64_t(w_b) * uint64_t(w_w) * uint64_t(w_w) * ectx.space_recip) >> 40) -
                   int32_t((uint64_t(b_b) * uint64_t(b_w) * uint64_t(b_w) * ectx.space_recip) >> 40);
    }

    int32_t mg_score = mg_pre + mg_pass + mg_mob + mg_out + mg_thr + mg_ks + mg_coord + space_mg;
    int32_t eg_score = eg_pre + eg_pass + eg_mob + eg_out + eg_thr + eg_ks + eg_coord;

    // Extra A1..A5 features (included in official C++ HCE v5b)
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

    // Initiative + exact active-region indicator for EW_INITIATIVE_* (124..127)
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
                             gen::INITIATIVE_BOTH_FLANKS_WEIGHT_MG * both_v - gen::INITIATIVE_ALMOST_UNWIN_WEIGHT_MG * unwin_v + ectx.init_mg_base;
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

    int32_t nnue_w = 0;
    uint8_t srch_flags = 0;
    if (do_srch && nnue) {
        nnue->valid[0] = 0;
        const int32_t ns = evaluate_nnue_score(pos, 0, ectx, *nnue);
        const int32_t static_w = (pos.side == WHITE) ? ns : -ns;
        SearchLimits lim{};
        lim.nodes_limit = search_nodes;
        lim.max_depth = 20;
        static const std::vector<uint64_t> empty_hist;
        Position spos = pos;
        if (++tt_gen == 0) {
            srch_pool->clear_tt();
            tt_gen = 1;
        }
        const SearchResult sr = srch_pool->search(spos, lim, empty_hist, tt_gen, false);
        const int32_t srch_w = (pos.side == WHITE) ? sr.score : -sr.score;
        nnue_w = srch_w;
        srch_flags = 4;  // bit2 = has_search_label
        if (std::abs(srch_w) <= 1000 && std::abs(srch_w - static_w) <= 180) {
            srch_flags |= 8;  // bit3 = is_quiet_search (exact tuner/README.md protocol!)
        }
    } else if (nnue && !srch_pool) {
        nnue->valid[0] = 0;
        const int32_t ns = evaluate_nnue_score(pos, 0, ectx, *nnue);
        nnue_w = (pos.side == WHITE) ? ns : -ns;
    }

    // Material + FULL 736 ASYMMETRIC PST + Pawn structure
    const int32_t mdiff[5] = {c0 - c6, c1 - c7, c2 - c8, c3 - c9, c4 - c10};
    for (int pt = 0; pt < 5; ++pt) { fv[COL_MAT_MG + pt] = float(mdiff[pt]); fv[COL_MAT_EG + pt] = float(mdiff[pt]); }
    for (Bitboard t = wp; t; t &= t - 1) { const int sq = lsb(t); if (sq >= 8 && sq < 56) { fv[COL_PST_P_MG + sq - 8] += 1.0f; fv[COL_PST_P_EG + sq - 8] += 1.0f; } }
    for (Bitboard t = bp_bb; t; t &= t - 1) { const int sq = lsb(t) ^ 56; if (sq >= 8 && sq < 56) { fv[COL_PST_P_MG + sq - 8] -= 1.0f; fv[COL_PST_P_EG + sq - 8] -= 1.0f; } }
    for (int pt = 1; pt < 6; ++pt) {
        const int base_idx = (pt - 1) * 64;
        for (Bitboard t = pb[pt]; t; t &= t - 1) {
            const int sq = lsb(t);
            fv[COL_PST_NP_MG + base_idx + sq] += 1.0f;
            fv[COL_PST_NP_EG + base_idx + sq] += 1.0f;
        }
        for (Bitboard t = pb[pt + 6]; t; t &= t - 1) {
            const int sq = lsb(t) ^ 56;
            fv[COL_PST_NP_MG + base_idx + sq] -= 1.0f;
            fv[COL_PST_NP_EG + base_idx + sq] -= 1.0f;
        }
    }
    int32_t pw_mg[12] = {}, pw_eg[12] = {}, pb_mg[12] = {}, pb_eg[12] = {};
    count_pawn_features<true>(wp, bp_bb, pw_mg, pw_eg);
    count_pawn_features<false>(bp_bb, wp, pb_mg, pb_eg);
    for (int k = 0; k < 12; ++k) {
        fv[COL_PAWN_MG + k] = float(pw_mg[k] - pb_mg[k]);
        fv[COL_PAWN_EG + k] = (k >= 5) ? float(pw_eg[k] - pb_eg[k]) * 0.25f : float(pw_eg[k] - pb_eg[k]);
    }

    // Exact phase/taper/sf/rule50 scaling factors (including official MG/EG_TAPER_SCALE!)
    const float r50_mul = 1.0f - float(pos.halfmove) / float(gen::EVAL_RULE50_DAMPING_DIV);
    const float c_mg = r50_mul * (float(mat.phase) / 128.0f) * (float(gen::MG_TAPER_SCALE) / 100.0f);
    const float c_eg = r50_mul * (float(128 - mat.phase) / 128.0f) * (float(sf) / 64.0f) * (float(gen::EG_TAPER_SCALE) / 100.0f);
    const float eg_ks_mul = c_eg * (float(ew[EW_EG_SAFETY_SCALE]) / 100.0f);

    // Phase-1: IMBALANCE_QUADRATIC_OURS (21) + IMBALANCE_QUADRATIC_THEIRS (15)
    if (!(c0 == c6 && c1 == c7 && c2 == c8 && c3 == c9 && c4 == c10)) {
        const float imb_div = float(std::max(1, ew[EW_IMBALANCE_DIVISOR]));
        const float imb_scale = (c_mg * (float(ew[EW_IMBALANCE_SCALE_MG]) / 100.0f) +
                                 c_eg * (float(ew[EW_IMBALANCE_SCALE_EG]) / 100.0f)) / imb_div;
        const int32_t wv[6] = {c2 > 1 ? 1 : 0, c0, c1, c2, c3, c4};
        const int32_t bv[6] = {c8 > 1 ? 1 : 0, c6, c7, c8, c9, c10};
        int idx_o = 0, idx_t = 0;
        for (int pt1 = 0; pt1 < 6; ++pt1) {
            for (int pt2 = 0; pt2 <= pt1; ++pt2) {
                const int32_t diff_o = wv[pt1] * wv[pt2] - bv[pt1] * bv[pt2];
                fv[COL_IMB_OURS + idx_o++] = float(diff_o) * imb_scale;
                if (pt2 < pt1) {
                    const int32_t diff_t = wv[pt1] * bv[pt2] - bv[pt1] * wv[pt2];
                    fv[COL_IMB_THEIRS + idx_t++] = float(diff_t) * imb_scale;
                }
            }
        }
    }

    // Phase-1: 8 remaining pure static linear DEFAULT_EVAL_WEIGHTS
    fv[COL_EW_STATIC + 0] = float(w_plf - b_plf) * c_mg;
    fv[COL_EW_STATIC + 1] = float(w_plf - b_plf) * eg_ks_mul;
    fv[COL_EW_STATIC + 2] = float(w_bst - b_bst) * c_mg;
    fv[COL_EW_STATIC + 3] = float(w_bst - b_bst) * eg_ks_mul;
    fv[COL_EW_STATIC + 4] = float(init_mg_act) * c_mg;
    fv[COL_EW_STATIC + 5] = float(init_eg_act) * c_eg;
    fv[COL_EW_STATIC + 6] = float(init_eg_act * passed_cnt) * c_eg;
    fv[COL_EW_STATIC + 7] = float(init_eg_act * (c0 + c6)) * c_eg;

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
    scale_r(COL_EXTRA_EG, COL_IMB_OURS, c_eg);

    const uint8_t flags = uint8_t(((w_mm == 0 && b_mm == 0) ? 1 : 0) | (pos.castling != 0 ? 2 : 0) | srch_flags);
    om = OutMeta{};
    om.wdl = bp.wdl;
    om.base_hce = base_hce_w;
    om.nnue = nnue_w;
    om.phase = int16_t(mat.phase);
    om.sf = int8_t(sf);
    om.flags = flags;
    om.rule50 = uint8_t(std::min<int16_t>(100, std::max<int16_t>(0, pos.halfmove)));
    om.nnz = 0;
    om.mg_part = c_mg * float(mg_score);
    om.eg_part = c_eg * float(eg_score);
    om.tempo_part = r50_mul * (pos.side == WHITE ? float(ew[EW_TEMPO_BONUS]) : -float(ew[EW_TEMPO_BONUS]));
    return true;
}

struct ThreadChunkOut {
    std::vector<OutMeta> metas;
    std::vector<uint16_t> idxs;
    std::vector<float> vals;
    size_t skipped = 0;
    size_t srch_total = 0;
    size_t srch_quiet = 0;
};

void process_range(const BinPos* data, size_t start, size_t end,
                   std::shared_ptr<NnueNetwork> net, bool do_nnue,
                   uint64_t search_nodes, size_t search_stride,
                   std::atomic<size_t>& progress,
                   ThreadChunkOut& out) {
    EvalContext ectx;
    ectx.ensure_tables();
    std::unique_ptr<NnueState> nnue;
    std::unique_ptr<SearchPool> srch_pool;
    if (do_nnue && net) {
        nnue = std::make_unique<NnueState>(net);
        if (search_nodes > 0) {
            srch_pool = std::make_unique<SearchPool>(1, 1);
            srch_pool->set_nnue_network(net, true);
        }
    }

    out.metas.reserve(end - start);
    out.idxs.reserve((end - start) * 80);
    out.vals.reserve((end - start) * 80);

    Position pos;
    float fv[NUM_COLS];
    OutMeta om{};
    uint8_t tt_gen = 1;

    for (size_t i = start; i < end; ++i) {
        const bool run_srch = (srch_pool != nullptr && (i % search_stride) == 0);
        if (!extract_one(data[i], ectx, run_srch ? nnue.get() : (srch_pool ? nullptr : nnue.get()),
                         run_srch ? srch_pool.get() : nullptr, run_srch ? search_nodes : 0ULL,
                         tt_gen, pos, fv, om)) {
            ++out.skipped;
            continue;
        }
        if (om.flags & 4) ++out.srch_total;
        if (om.flags & 8) ++out.srch_quiet;
        uint16_t nnz = 0;
        for (int c = 0; c < NUM_COLS; ++c) {
            if (fv[c] != 0.0f) {
                out.idxs.push_back(uint16_t(c));
                out.vals.push_back(fv[c]);
                ++nnz;
            }
        }
        om.nnz = nnz;
        out.metas.push_back(om);
        if (((i - start) & 65535ULL) == 65535ULL) {
            const size_t done = progress.fetch_add(65536, std::memory_order_relaxed) + 65536;
            if ((done % 524288) == 0) {
                std::fprintf(stderr, "  progress: %zu rows processed...\n", done);
            }
        }
    }
}

int run_self_check(const std::string& in_path) {
    std::ifstream in(in_path, std::ios::binary | std::ios::ate);
    if (!in) { std::fprintf(stderr, "Cannot open %s\n", in_path.c_str()); return 2; }
    const size_t n_all = size_t(in.tellg()) / sizeof(BinPos);
    const size_t n_test = std::min<size_t>(n_all, 2000);
    in.seekg(0);
    std::vector<BinPos> data(n_test);
    in.read(reinterpret_cast<char*>(data.data()), std::streamsize(n_test * sizeof(BinPos)));

    EvalContext ectx, pctx;
    ectx.ensure_tables();
    pctx.ensure_tables();
    Position pos;
    float fv[NUM_COLS];
    OutMeta om{};

    int checked = 0, base_mismatch = 0, max_base_diff = 0;
    struct EwProbe { int col; int ew_idx; const char* name; };
    const EwProbe probes[] = {
        {COL_PASS_MG + 6, EW_PASSED_FILE_BONUS_MG, "PASSED_FILE_MG"},
        {COL_PASS_EG + 6, EW_PASSED_FILE_BONUS_EG, "PASSED_FILE_EG"},
        {COL_PC_MG + 0, EW_KING_PROTECTOR_MG, "KING_PROT_MG"},
        {COL_PC_EG + 0, EW_KING_PROTECTOR_EG, "KING_PROT_EG"},
        {COL_PC_MG + 1, EW_MINOR_BEHIND_PAWN_MG, "MINOR_BEH_MG"},
        {COL_PC_EG + 1, EW_MINOR_BEHIND_PAWN_EG, "MINOR_BEH_EG"},
        {COL_PC_MG + 2, EW_REACHABLE_OUTPOST_MG, "REACH_OUT_MG"},
        {COL_PC_EG + 2, EW_REACHABLE_OUTPOST_EG, "REACH_OUT_EG"},
        {COL_PC_MG + 3, EW_BISHOP_PAWNS_PENALTY_MG, "BISH_PAWNS_MG"},
        {COL_PC_EG + 3, EW_BISHOP_PAWNS_PENALTY_EG, "BISH_PAWNS_EG"},
        {COL_PC_MG + 4, EW_LONG_DIAGONAL_BISHOP_MG, "LONG_DIAG_MG"},
        {COL_PC_EG + 4, EW_LONG_DIAGONAL_BISHOP_EG, "LONG_DIAG_EG"},
        {COL_PC_MG + 5, EW_TRAPPED_ROOK_MG, "TRAP_ROOK_MG"},
        {COL_PC_EG + 5, EW_TRAPPED_ROOK_EG, "TRAP_ROOK_EG"},
        {COL_PC_MG + 6, EW_ROOK_ON_QUEEN_FILE_MG, "ROOK_QFILE_MG"},
        {COL_PC_EG + 6, EW_ROOK_ON_QUEEN_FILE_EG, "ROOK_QFILE_EG"},
        {COL_PC_MG + 7, EW_WEAK_QUEEN_MG, "WEAK_QUEEN_MG"},
        {COL_PC_EG + 7, EW_WEAK_QUEEN_EG, "WEAK_QUEEN_EG"},
        {COL_PC_MG + 8, EW_BISHOP_PAIR_BONUS_MG, "BISH_PAIR_MG"},
        {COL_PC_EG + 8, EW_BISHOP_PAIR_BONUS_EG, "BISH_PAIR_EG"},
        {COL_PC_MG + 9, EW_BISHOP_PAIR_PAWN_SCALE_MG, "BP_SCALE_MG"},
        {COL_PC_EG + 9, EW_BISHOP_PAIR_PAWN_SCALE_EG, "BP_SCALE_EG"},
        {COL_PC_MG + 10, EW_ROOK_ON_OPEN_MG, "ROOK_OPEN_MG"},
        {COL_PC_EG + 10, EW_ROOK_ON_OPEN_EG, "ROOK_OPEN_EG"},
        {COL_PC_MG + 11, EW_ROOK_ON_SEMI_OPEN_MG, "ROOK_SEMI_MG"},
        {COL_PC_EG + 11, EW_ROOK_ON_SEMI_OPEN_EG, "ROOK_SEMI_EG"},
        {COL_PC_EG + 12, EW_KING_PAWN_DIST_PENALTY_EG, "KP_DIST_EG"},
        {COL_EW_STATIC + 0, EW_PAWNLESS_FLANK_MG, "PAWNLESS_MG"},
        {COL_EW_STATIC + 1, EW_PAWNLESS_FLANK_EG, "PAWNLESS_EG"},
        {COL_EW_STATIC + 2, EW_BLOCKED_STORM, "BLK_STORM_MG"},
        {COL_EW_STATIC + 3, EW_BLOCKED_STORM_EG, "BLK_STORM_EG"},
        {COL_EW_STATIC + 4, EW_INITIATIVE_OFFSET_MG, "INIT_OFF_MG"},
        {COL_EW_STATIC + 5, EW_INITIATIVE_OFFSET_EG, "INIT_OFF_EG"},
        {COL_EW_STATIC + 6, EW_INITIATIVE_PASSED_WEIGHT_EG, "INIT_PASS_EG"},
        {COL_EW_STATIC + 7, EW_INITIATIVE_PAWN_WEIGHT_EG, "INIT_PAWN_EG"},
    };
    constexpr int NP = int(sizeof(probes) / sizeof(probes[0]));
    std::vector<double> sum_abs_err(NP, 0.0), max_abs_err(NP, 0.0);
    std::vector<int> active_cnt(NP, 0);

    uint8_t dummy_gen = 1;
    for (size_t i = 0; i < n_test; ++i) {
        if (!extract_one(data[i], ectx, nullptr, nullptr, 0ULL, dummy_gen, pos, fv, om)) continue;
        ++checked;
        const int32_t ev_stm = evaluate(pos, ectx, false, false).score;
        const int32_t ev_w = (pos.side == WHITE) ? ev_stm : -ev_stm;
        const int diff = std::abs(ev_w - om.base_hce);
        if (diff > max_base_diff) max_base_diff = diff;
        if (diff != 0) {
            if (base_mismatch < 5) {
                std::printf("  MISMATCH #%d: ev_w=%d om.base_hce=%d diff=%d side=%d hm=%d fen=%s\n",
                            base_mismatch, ev_w, om.base_hce, ev_w - om.base_hce, int(pos.side), int(pos.halfmove), pos.fen().c_str());
            }
            ++base_mismatch;
        }

        if (checked <= 300) {
            constexpr int32_t DELTA = 4;
            for (int p = 0; p < NP; ++p) {
                if (fv[probes[p].col] == 0.0f) continue;
                int32_t ew2[EW_SIZE];
                std::memcpy(ew2, gen::DEFAULT_EVAL_WEIGHTS, sizeof(ew2));
                ew2[probes[p].ew_idx] += DELTA;
                pctx.set_eval_weights(ew2);
                const int32_t ev2_stm = evaluate(pos, pctx, false, false).score;
                const int32_t ev2_w = (pos.side == WHITE) ? ev2_stm : -ev2_stm;
                const double actual_d = double(ev2_w - ev_w);
                const double pred_d = double(fv[probes[p].col]) * double(DELTA);
                const double err = std::abs(actual_d - pred_d);
                sum_abs_err[p] += err;
                if (err > max_abs_err[p]) max_abs_err[p] = err;
                ++active_cnt[p];
            }
        }
    }

    std::printf("[self-check] checked=%d base_mismatch=%d max_base_diff=%d\n",
                checked, base_mismatch, max_base_diff);
    int bad_probes = 0;
    for (int p = 0; p < NP; ++p) {
        const double mae = active_cnt[p] ? sum_abs_err[p] / active_cnt[p] : 0.0;
        if (mae > 1.5) ++bad_probes;
        std::printf("  %-15s (col=%4d ew=%3d): active=%3d mae=%.3f max=%.2f\n",
                    probes[p].name, probes[p].col, probes[p].ew_idx, active_cnt[p], mae, max_abs_err[p]);
    }
    return (base_mismatch == 0 && bad_probes == 0) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    bitboards_init();
    zobrist_init();
    pawns_init();
    endgame_init();

    if (argc >= 3 && std::string(argv[1]) == "--self-check") {
        return run_self_check(argv[2]);
    }
    if (argc < 5) {
        std::fprintf(stderr,
                     "Usage:\n"
                     "  extract_features --self-check <in.bin>\n"
                     "  extract_features <in.bin> <out_prefix> <threads> <nnue_path_or_none> [search_nodes=0] [search_stride=1]\n");
        return 1;
    }

    const std::string in_path = argv[1];
    const std::string out_prefix = argv[2];
    const int n_threads = std::max(1, std::stoi(argv[3]));
    const std::string nnue_path = argv[4];
    const bool do_nnue = (nnue_path != "none");
    const uint64_t search_nodes = (argc >= 6) ? std::stoull(argv[5]) : 0ULL;
    const size_t search_stride = (argc >= 7) ? std::max<size_t>(1, std::stoull(argv[6])) : 1ULL;

    std::shared_ptr<NnueNetwork> net;
    if (do_nnue) {
        std::string err;
        net = load_nnue_network(nnue_path, err);
        if (!net) {
            std::fprintf(stderr, "Failed to load NNUE: %s\n", err.c_str());
            return 2;
        }
    }

    std::ifstream in(in_path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::fprintf(stderr, "Cannot open input: %s\n", in_path.c_str());
        return 3;
    }
    const size_t fsize = size_t(in.tellg());
    in.seekg(0);
    const size_t n_pos = fsize / sizeof(BinPos);
    std::vector<BinPos> data(n_pos);
    in.read(reinterpret_cast<char*>(data.data()), std::streamsize(n_pos * sizeof(BinPos)));
    in.close();

    std::atomic<size_t> progress{0};
    std::vector<ThreadChunkOut> chunks(static_cast<size_t>(n_threads));
    std::vector<std::thread> workers;
    for (int t = 0; t < n_threads; ++t) {
        const size_t s = (n_pos * size_t(t)) / size_t(n_threads);
        const size_t e = (n_pos * size_t(t + 1)) / size_t(n_threads);
        workers.emplace_back(process_range, data.data(), s, e, net, do_nnue,
                             search_nodes, search_stride, std::ref(progress), std::ref(chunks[size_t(t)]));
    }
    for (auto& th : workers) th.join();

    std::ofstream f_meta(out_prefix + "_meta.bin", std::ios::binary);
    std::ofstream f_idx(out_prefix + "_idx.bin", std::ios::binary);
    std::ofstream f_val(out_prefix + "_val.bin", std::ios::binary);
    size_t tot_kept = 0, tot_skip = 0, tot_nnz = 0, tot_srch = 0, tot_quiet = 0;
    for (const auto& ch : chunks) {
        f_meta.write(reinterpret_cast<const char*>(ch.metas.data()), std::streamsize(ch.metas.size() * sizeof(OutMeta)));
        f_idx.write(reinterpret_cast<const char*>(ch.idxs.data()), std::streamsize(ch.idxs.size() * sizeof(uint16_t)));
        f_val.write(reinterpret_cast<const char*>(ch.vals.data()), std::streamsize(ch.vals.size() * sizeof(float)));
        tot_kept += ch.metas.size();
        tot_skip += ch.skipped;
        tot_nnz += ch.idxs.size();
        tot_srch += ch.srch_total;
        tot_quiet += ch.srch_quiet;
    }
    std::fprintf(stderr, "[%s] kept=%zu skipped=%zu nnz=%zu (%.1f/pos) srch=%zu quiet=%zu\n",
                 out_prefix.c_str(), tot_kept, tot_skip, tot_nnz,
                 tot_kept ? double(tot_nnz) / double(tot_kept) : 0.0, tot_srch, tot_quiet);
    return 0;
}
