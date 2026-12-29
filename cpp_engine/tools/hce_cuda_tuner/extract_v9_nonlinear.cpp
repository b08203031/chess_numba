// Multi-threaded C++ AVX2-VNNI extractor for v9 Differentiable Non-Linear HCE Tuning.
// Captures the EXACT intermediate inputs to all 4 non-linear / search-coupled modules
// in eval.cpp so PyTorch CUDA can backpropagate exact analytical gradients through:
//   1. KING_DANGER_* (25 params, exact quadratic ReLU(d - thr)^2 per side)
//   2. THREAT_*      (34 params, exact 17 MG/EG linear counts)
//   3. SPACE_*       (3 params, exact space numerator diff + npm threshold)
//   4. PASSED_PATH_* (8 params, exact bilinear w * k and clamp(w * prox, -500, 500))
//
// Modes:
//   self-check <in.bin> [count]
//   leaves     <in.bin> <out.bin> <threads> <nnue_path|none> <srch_nodes> <use_qleaf:0|1>
//   ranking    <in.bin> <out.bin> <threads> <nnue_path> <nodes_per_pos>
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
#include "see.h"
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

struct V9Record {
    float wdl;
    int32_t base_hce;
    int32_t nnue_srch;
    int32_t group_id;
    int16_t phase;
    int8_t sf;
    int8_t side;
    uint8_t flags;     // bit0=is_kp, bit1=has_castling, bit2=has_nnue_srch, bit3=is_qleaf
    uint8_t rule50;
    int16_t pad0;

    int32_t npm;
    float fixed_mg;
    float fixed_eg;
    float mg_init_delta;
    float eg_init_delta;
    float c_mg;
    float c_eg;

    // King Safety per-side inputs [2][20]
    // [0]=att_c, [1]=en_n, [2]=en_b, [3]=en_r, [4]=en_q,
    // [5]=sc_q, [6]=sc_r, [7]=sc_b, [8]=sc_n,
    // [9]=weak_cnt, [10]=unsafe_cnt, [11]=en_k_cnt, [12]=pin_cnt,
    // [13]=fa, [14]=fd, [15]=mg_md, [16]=mg_sh,
    // [17]=ndef, [18]=no_q_has_r, [19]=no_q_no_r
    int16_t ks[2][20];
    int16_t w_sh_eg_plf;
    int16_t b_sh_eg_plf;
    int16_t w_sh_mg_plf;
    int16_t b_sh_mg_plf;

    // Threats diff [17]
    // [0]=safe_pawn, [1]=koq, [2]=soq,
    // [3..7]=by_minor[P..Q], [8..12]=by_rook[P..Q],
    // [13]=by_king, [14]=hanging, [15]=restricted, [16]=pawn_push
    int16_t thr[17];
    int16_t pad_thr;

    // Space numerators
    int32_t space_w_num;
    int32_t space_b_num;

    // Up to 4 passed pawns with rel_rank > 2:
    // [0]=sgn_mult (+2=W full, +1=W halved, -2=B full, -1=B halved, 0=empty)
    // [1]=rel_rank (3..6), [2]=d_e, [3]=d_f, [4]=d_f2,
    // [5]=path_code (0=blocked, 1=none, 2=edge, 3=block, 4=unsafe),
    // [6]=has_sup (0/1), [7]=0
    int8_t pass_p[4][8];
};
static_assert(sizeof(V9Record) == 216, "V9Record must be 216 bytes");

inline void load_bin_pos(const BinPos& bp, Position& pos, bool full_keys = false) {
    std::memcpy(pos.pieces, bp.pb, sizeof(pos.pieces));
    std::memcpy(pos.occ, bp.occ, sizeof(pos.occ));
    pos.side = int8_t(bp.gs[0]);
    pos.castling = uint8_t(bp.gs[1] & 15ULL);
    pos.ep = (bp.gs[2] < 64ULL) ? uint8_t(bp.gs[2]) : uint8_t(NO_SQ);
    pos.halfmove = int16_t(std::min<uint64_t>(255ULL, bp.gs[3]));
    std::memset(pos.mailbox, -1, 64);
    uint64_t psqt = 0, pkey = 0, mkey = 0;
    uint64_t npk[2] = {0, 0};
    for (int p = 0; p < 12; ++p) {
        const int pt = p % 6, col = p < 6 ? WHITE : BLACK;
        for (Bitboard b = pos.pieces[p]; b; b &= b - 1) {
            const int sq = lsb(b);
            pos.mailbox[sq] = int8_t(p);
            psqt += gen::PST_PACKED[p][sq];
            const uint64_t k = gen::PIECE_SQUARE_KEYS[p][sq];
            if (full_keys) {
                const uint64_t is_p = uint64_t(pt == PAWN);
                const uint64_t is_m = uint64_t(uint32_t(pt - 1) <= 1u);
                pkey ^= k & (uint64_t(0) - is_p);
                mkey ^= k & (uint64_t(0) - is_m);
                npk[col] ^= k & (is_p - 1ULL);
            } else if (pt == PAWN) {
                pkey ^= k;
            }
        }
    }
    pos.psqt = psqt;
    pos.pawn_key = pkey;
    pos.minor_key = mkey;
    pos.np_key[0] = npk[0];
    pos.np_key[1] = npk[1];
    pos.key = full_keys ? pos.compute_hash() : pkey;
}

// Fast capture-only minimax QSearch to walk to a true quiet leaf position (depth <= 6).
int32_t qsearch_pv(Position& pos, EvalContext& ctx, int32_t alpha, int32_t beta, int depth,
                   Move pv_out[8], int& pv_len) {
    pv_len = 0;
    if (in_check(pos)) {
        // Don't evaluate in-check positions as standpat; stop walking here
        return -gen::INFINITY_SCORE;
    }
    const int32_t stand = evaluate(pos, ctx, false, false).score;
    if (stand >= beta) return stand;
    if (stand > alpha) alpha = stand;
    if (depth <= 0) return stand;

    ExtMove moves[MAX_MOVES];
    const int n = generate_captures(pos, moves);
    // Score by MVV-LVA
    for (int i = 0; i < n; ++i) {
        const Move m = moves[i].move;
        const int to = move_to(m), from = move_from(m);
        const int vic = pos.mailbox[to] >= 0 ? (pos.mailbox[to] % 6) : 0;
        const int att = pos.mailbox[from] >= 0 ? (pos.mailbox[from] % 6) : 0;
        moves[i].score = vic * 16 - att + ((move_flag(m) == FLAG_PROMOTION) ? 100 : 0);
    }
    std::sort(moves, moves + n, [](const ExtMove& a, const ExtMove& b) { return a.score > b.score; });

    int32_t best = stand;
    UndoEntry u{};
    for (int i = 0; i < n; ++i) {
        const Move m = moves[i].move;
        if (move_flag(m) != FLAG_PROMOTION && !see_ge(pos, move_from(m), move_to(m), 0,
                                        gen::PINNED_UNCOMPUTED_SENTINEL, gen::PINNED_UNCOMPUTED_SENTINEL)) continue;
        pos.make_move(m, u);
        if (is_square_attacked(pos, lsb(pos.pieces[(pos.side ^ 1) * 6 + KING]), pos.side)) {
            pos.unmake_move(m, u);
            continue;
        }
        Move child_pv[8] = {};
        int child_len = 0;
        const int32_t sc = -qsearch_pv(pos, ctx, -beta, -alpha, depth - 1, child_pv, child_len);
        pos.unmake_move(m, u);
        if (sc == gen::INFINITY_SCORE) continue;  // child was in check
        if (sc > best) {
            best = sc;
            if (sc > alpha) {
                alpha = sc;
                pv_out[0] = m;
                for (int k = 0; k < child_len && k < 7; ++k) pv_out[k + 1] = child_pv[k];
                pv_len = std::min(7, child_len + 1);
                if (alpha >= beta) break;
            }
        }
    }
    return best;
}

bool walk_to_quiet_leaf(Position& pos, EvalContext& ctx) {
    if (in_check(pos)) return false;
    Move pv[8];
    int pv_len = 0;
    qsearch_pv(pos, ctx, -20000, 20000, 6, pv, pv_len);
    UndoEntry u{};
    for (int i = 0; i < pv_len; ++i) {
        pos.make_move(pv[i], u);
    }
    return !in_check(pos);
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

inline int32_t side_king_pawn_prox_local(Bitboard pawns_bb, int king_sq, int32_t dist_pen_eg) {
    if (!pawns_bb) return 0;
    if (pawns_bb & KING_ATTACKS[king_sq]) return dist_pen_eg;
    for (int d = 2; d <= 7; ++d)
        if (pawns_bb & KING_RING_MASKS[king_sq][d]) return dist_pen_eg * d;
    return 0;
}

struct MobOut {
    Bitboard att, att2, n_att, b_att, r_att, q_att;
    int32_t en_cnt, en_wt, en_k_cnt;
    int32_t en_n, en_b, en_r, en_q;
    int32_t mob_mg, mob_eg, mob_mg_pure, out_mg, out_eg;
};

template <bool IS_W>
void run_mob_att(const Position& pos, const EvalContext& ctx, const int32_t* ew,
                 int own_ksq, Bitboard e_kz, Bitboard e_kadj, Bitboard own_pin, Bitboard own_ma,
                 Bitboard own_out, Bitboard own_pa, Bitboard own_dpa, Bitboard own_k_adj,
                 Bitboard all_occ, Bitboard all_pawns, Bitboard bishop_xray_occ, Bitboard rk_xray,
                 Bitboard q_all, int32_t blk_c, int32_t own_pawn_cnt, MobOut& out) {
    constexpr int OFF = IS_W ? 0 : 6;
    constexpr int E_OFF = IS_W ? 6 : 0;
    constexpr int CR_MASK = IS_W ? 3 : 12;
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
    int32_t en_n = 0, en_b = 0, en_r = 0, en_q = 0;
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
        oth_acc -= ps.kp * uint64_t(CHEBYSHEV_DIST[sq][own_ksq]);
        if (behind_pawns & sq_b) oth_acc += ps.mbp;
        if (att & e_kz) { ++en_cnt; ++en_n; en_wt += ew[EW_KING_ATTACK_WEIGHT_N]; en_k_cnt += popcount(att & e_kadj); }
        if (sq_b & own_out) {
            const int rr = IS_W ? (sq >> 3) : (7 - (sq >> 3));
            out_mg += gen::OUTPOST_BONUS_KNIGHT[rr][0];
            out_eg += gen::OUTPOST_BONUS_KNIGHT[rr][1];
        } else if (att & own_out_empty) {
            out_acc += ps.ro;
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
            oth_acc -= ps.kp * uint64_t(CHEBYSHEV_DIST[sq][own_ksq]);
            if (behind_pawns & sq_b) oth_acc += ps.mbp;
            const int32_t same_c = (sq_b & gen::DARK_SQUARES) ? dark_pawns : light_pawns;
            oth_acc -= ps.bp * uint64_t(same_c * bp_mult);
            if (att & e_kz) { ++en_cnt; ++en_b; en_wt += ew[EW_KING_ATTACK_WEIGHT_B]; en_k_cnt += popcount(att & e_kadj); }
            if (sq_b & own_out) {
                const int rr = IS_W ? (sq >> 3) : (7 - (sq >> 3));
                out_mg += gen::OUTPOST_BONUS_BISHOP[rr][0];
                out_eg += gen::OUTPOST_BONUS_BISHOP[rr][1];
            }
            if (sq_b & LONG_DIAG) {
                if (more_than_one(bishop_attacks(sq, all_pawns) & CENTER_SQ)) oth_acc += ps.ldb;
            }
        }
    }

    const int kf = own_ksq & 7;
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
        const int rf = sq & 7;
        if (moves <= 3 && (own_pawns & FILE_MASKS[rf]) && ((kf < 4) == (rf < kf)))
            oth_acc -= castled_rook_pen;
        if (q_all & FILE_MASKS[rf]) oth_acc += ps.rqf;
        if (att & e_kz) { ++en_cnt; ++en_r; en_wt += ew[EW_KING_ATTACK_WEIGHT_R]; en_k_cnt += popcount(att & e_kadj); }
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
        if (att & e_kz) { ++en_cnt; ++en_q; en_wt += ew[EW_KING_ATTACK_WEIGHT_Q]; en_k_cnt += popcount(att & e_kadj); }
        const Bitboard snipers = (ROOK_RAYS[sq] & e_r_bb) | (BISHOP_RAYS[sq] & e_b_bb);
        if (snipers) {
            const Bitboard occ_sn = all_occ ^ snipers;
            bool is_weak = false;
            for (Bitboard ts = snipers; ts && !is_weak; ts &= ts - 1) {
                const Bitboard blk_b = SQUARES_BETWEEN[sq][lsb(ts)] & occ_sn;
                if (blk_b && !more_than_one(blk_b)) is_weak = true;
            }
            if (is_weak) oth_acc -= ps.wq;
        }
    }

    int32_t oth_mg = 0, oth_eg = 0, ro_mg = 0, ro_eg = 0;
    unpack_swar(oth_acc, oth_mg, oth_eg);
    unpack_swar(out_acc, ro_mg, ro_eg);
    out = {own_att, own_att2, kn_att, bi_att, rk_att, qn_att,
           en_cnt, en_wt, en_k_cnt, en_n, en_b, en_r, en_q,
           mob_mg + oth_mg, mob_eg + oth_eg, mob_mg, out_mg + ro_mg, out_eg + ro_eg};
}

bool extract_record(const Position& pos, float wdl, int32_t nnue_srch, int32_t group_id,
                    bool has_srch, bool is_qleaf, EvalContext& ctx, V9Record& rec) {
    std::memset(&rec, 0, sizeof(rec));
    const int32_t* ew = ctx.ew;
    const Bitboard* pb = pos.pieces;
    const Bitboard wp = pb[0], wn = pb[1], wb = pb[2], wr = pb[3], wq = pb[4], wk_bb = pb[5];
    const Bitboard bp = pb[6], bn = pb[7], bb = pb[8], br = pb[9], bq = pb[10], bk_bb = pb[11];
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
    const int32_t c6 = popcount(bp), c7 = popcount(bn), c8 = popcount(bb), c9 = popcount(br), c10 = popcount(bq);
    const int32_t counts[12] = {c0, c1, c2, c3, c4, 1, c6, c7, c8, c9, c10, 1};

    int32_t psqt_mg = 0, psqt_eg = 0;
    unpack_swar(pos.psqt, psqt_mg, psqt_eg);
    const MaterialResult mat = probe_material_table_sig(c0, c1, c2, c3, c4, c6, c7, c8, c9, c10,
                                                        ew, ctx.ew_sig, ctx.material_table);
    const PawnEvalResult pr = evaluate_pawn_structure_kings(pos, w_ksq, b_ksq, ctx.pawn_table, ew);
    int32_t mg_score = psqt_mg + mat.mg_val + pr.mg;
    int32_t eg_score = psqt_eg + mat.eg_val + pr.eg;
    if (std::abs((mg_score + eg_score) / 2) > gen::LAZY_EVAL_THRESHOLD + int32_t(floor_div_const<64>(mat.npm))) {
        return false;
    }

    const Bitboard w_occ = pos.occ[0], b_occ = pos.occ[1], all_occ = pos.occ[2];
    const Bitboard w_pa_l = (wp & NOT_A_FILE) << 7, w_pa_r = (wp & NOT_H_FILE) << 9;
    const Bitboard b_pa_l = (bp & NOT_H_FILE) >> 7, b_pa_r = (bp & NOT_A_FILE) >> 9;
    const Bitboard w_pa = w_pa_l | w_pa_r, b_pa = b_pa_l | b_pa_r;
    const Bitboard w_dpa = w_pa_l & w_pa_r, b_dpa = b_pa_l & b_pa_r;
    const Bitboard all_pawns = wp | bp;
    const Bitboard all_shr8 = all_occ >> 8, all_shl8 = all_occ << 8;
    const Bitboard w_blk_low = wp & (all_shr8 | 0x0000000000FFFF00ULL);
    const Bitboard b_blk_low = bp & (all_shl8 | 0x00FFFF0000000000ULL);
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
    const int32_t b_blk_c = bb ? popcount(bp & all_shl8 & CENTER_FILES) : 0;

    MobOut wm{}, bm{};
    run_mob_att<true>(pos, ctx, ew, w_ksq, b_kz, b_k_adj, w_pin, w_ma, w_out, w_pa, w_dpa, w_k_adj,
                      all_occ, all_pawns, bishop_xray_occ, w_rk_xray, q_all, w_blk_c, c0, wm);
    run_mob_att<false>(pos, ctx, ew, b_ksq, w_kz, w_k_adj, b_pin, b_ma, b_out, b_pa, b_dpa, b_k_adj,
                       all_occ, all_pawns, bishop_xray_occ, b_rk_xray, q_all, b_blk_c, c6, bm);

    const int32_t mg_mob = wm.mob_mg - bm.mob_mg, eg_mob = wm.mob_eg - bm.mob_eg;
    const int32_t mg_out = wm.out_mg - bm.out_mg, eg_out = wm.out_eg - bm.out_eg;
    const int32_t mg_mob_p = wm.mob_mg_pure - bm.mob_mg_pure;
    const int32_t w_att_cnt = popcount(w_raw_kz & b_pa) + bm.en_cnt;
    const int32_t b_att_cnt = popcount(b_raw_kz & w_pa) + wm.en_cnt;

    // --- Block 2: Threats exact counts ---
    const Bitboard w_non_p = w_nk ^ wp, b_non_p = b_nk ^ bp;
    const Bitboard w_str = w_pa | (wm.att2 & ~bm.att2), b_str = b_pa | (bm.att2 & ~wm.att2);
    const Bitboard w_wk = (wp | w_non_p) & bm.att & ~w_str;
    const Bitboard b_wk = (bp | b_non_p) & wm.att & ~b_str;
    const Bitboard w_safe = ~bm.att | wm.att, b_safe = ~wm.att | bm.att;

    int32_t w_tc[17] = {}, b_tc[17] = {};
    auto count_threats = [&](bool is_w, int32_t tc[17], int32_t& mgt, int32_t& egt) {
        const int off = is_w ? 0 : 6, eoff = is_w ? 6 : 0;
        const Bitboard own_p = pb[off];
        const int own_ksq = is_w ? w_ksq : b_ksq;
        const MobOut& own_m = is_w ? wm : bm;
        const MobOut& em = is_w ? bm : wm;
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
        if (KING_ATTACKS[own_ksq] & e_wk) {
            tc[13] = 1;
            mg += ew[EW_THREAT_BY_KING_MG]; eg += ew[EW_THREAT_BY_KING_EG];
        }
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
    count_threats(true, w_tc, w_mgt, w_egt);
    count_threats(false, b_tc, b_mgt, b_egt);
    for (int i = 0; i < 17; ++i) rec.thr[i] = int16_t(w_tc[i] - b_tc[i]);
    const int32_t mg_thr = w_mgt - b_mgt, eg_thr = w_egt - b_egt;

    // --- Block 1: King Safety exact inputs ---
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
    auto extract_ks_side = [&](int s_idx, bool is_w, int32_t att_c, int32_t p_cnt, int32_t fa, int32_t fd,
                               int32_t mg_md, int32_t mg_sh, bool ndef, Bitboard& out_all_sc) -> int32_t {
        const int ksq = is_w ? w_ksq : b_ksq;
        const Bitboard kzone = is_w ? w_kz : b_kz;
        const MobOut& fm = is_w ? wm : bm;
        const MobOut& em = is_w ? bm : wm;
        const Bitboard fq = is_w ? wq : bq, eq = is_w ? bq : wq, er = is_w ? br : wr;
        const Bitboard e_occ = pos.occ[is_w ? 1 : 0];
        const Bitboard occ_xray = all_occ ^ fq;
        const Bitboard r_rays = (ROOK_RAYS[ksq] & (em.r_att | em.q_att)) ? rook_attacks(ksq, occ_xray) : 0ULL;
        const Bitboard b_rays = (BISHOP_RAYS[ksq] & (em.b_att | em.q_att)) ? bishop_attacks(ksq, occ_xray) : 0ULL;
        const Bitboard weak = em.att & ~fm.att2 & (~fm.att | KING_ATTACKS[ksq] | fm.q_att);
        const Bitboard safe = ~e_occ & (~fm.att | (weak & em.att2));
        int32_t sc_units = 0;
        Bitboard unsafe_chk = 0;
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

        const int32_t weak_cnt = popcount(kzone & weak);
        const int32_t unsafe_cnt = popcount(unsafe_chk);
        rec.ks[s_idx][0] = int16_t(att_c);
        rec.ks[s_idx][1] = int16_t(em.en_n);
        rec.ks[s_idx][2] = int16_t(em.en_b);
        rec.ks[s_idx][3] = int16_t(em.en_r);
        rec.ks[s_idx][4] = int16_t(em.en_q);
        rec.ks[s_idx][5] = int16_t(q_sc ? 1 : 0);
        rec.ks[s_idx][6] = int16_t(r_sc ? 1 : 0);
        rec.ks[s_idx][7] = int16_t(b_sc ? 1 : 0);
        rec.ks[s_idx][8] = int16_t(n_sc ? 1 : 0);
        rec.ks[s_idx][9] = int16_t(weak_cnt);
        rec.ks[s_idx][10] = int16_t(unsafe_cnt);
        rec.ks[s_idx][11] = int16_t(em.en_k_cnt);
        rec.ks[s_idx][12] = int16_t(p_cnt);
        rec.ks[s_idx][13] = int16_t(fa);
        rec.ks[s_idx][14] = int16_t(fd);
        rec.ks[s_idx][15] = int16_t(mg_md);
        rec.ks[s_idx][16] = int16_t(mg_sh);
        rec.ks[s_idx][17] = int16_t(ndef ? 1 : 0);
        rec.ks[s_idx][18] = int16_t((!eq && er) ? 1 : 0);
        rec.ks[s_idx][19] = int16_t((!eq && !er) ? 1 : 0);

        const int32_t flank_t = int32_t(floor_div_const<128>(
            floor_div_const<gen::KING_FLANK_ATTACK_DEN>(int64_t(ew[EW_KING_FLANK_ATTACK_NUM]) * fa * fa) * 100));
        const int32_t flank_dt = int32_t(floor_div_const<128>(int64_t(ew[EW_KING_FLANK_DEFENSE_MULT]) * fd * 100));
        int32_t kd = att_c * em.en_wt + sc_units + ew[EW_KING_DANGER_WEAK_SQ] * weak_cnt +
                     ew[EW_KING_DANGER_UNSAFE_CHECK] * unsafe_cnt +
                     ew[EW_KING_DANGER_ATTACK_ON_KING_SQ] * em.en_k_cnt +
                     ew[EW_KING_DANGER_BLOCKERS] * p_cnt + flank_t + mg_md -
                     int32_t((int64_t(ew[EW_KING_SHELTER_FEEDBACK_NUM]) * mg_sh) / gen::KING_SHELTER_FEEDBACK_DEN) -
                     flank_dt + ew[EW_KING_DANGER_OFFSET];
        if (ndef) kd -= ew[EW_KING_DANGER_KNIGHT_DEF];
        if (!eq) kd -= er ? ew[EW_KING_DANGER_NO_QUEEN] : ew[EW_KING_DANGER_NO_QUEEN_ROOKLESS];
        return kd;
    };

    const int32_t w_danger = extract_ks_side(0, true, w_att_cnt, w_pin_c, w_fatt, w_fdef, -mg_mob_p, pr.w_sh_mg, w_ndef, w_all_sc);
    const int32_t b_danger = extract_ks_side(1, false, b_att_cnt, b_pin_c, b_fatt, b_fdef, mg_mob_p, pr.b_sh_mg, b_ndef, b_all_sc);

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
    const int32_t w_plf_mg = !(all_pawns & w_flank) ? ew[EW_PAWNLESS_FLANK_MG] : 0;
    const int32_t w_plf_eg = !(all_pawns & w_flank) ? ew[EW_PAWNLESS_FLANK_EG] : 0;
    const int32_t b_plf_mg = !(all_pawns & b_flank) ? ew[EW_PAWNLESS_FLANK_MG] : 0;
    const int32_t b_plf_eg = !(all_pawns & b_flank) ? ew[EW_PAWNLESS_FLANK_EG] : 0;
    rec.w_sh_mg_plf = int16_t(pr.w_sh_mg + w_plf_mg);
    rec.b_sh_mg_plf = int16_t(pr.b_sh_mg + b_plf_mg);
    rec.w_sh_eg_plf = int16_t(pr.w_sh_eg + w_plf_eg);
    rec.b_sh_eg_plf = int16_t(pr.b_sh_eg + b_plf_eg);

    const int32_t mg_ks_dyn = (rec.w_sh_mg_plf + ew[EW_FLANK_ATTACKS_MG] * w_fatt - w_pen_mg) -
                              (rec.b_sh_mg_plf + ew[EW_FLANK_ATTACKS_MG] * b_fatt - b_pen_mg);
    const int32_t eg_ks_dyn = int32_t((int64_t((rec.w_sh_eg_plf + ew[EW_FLANK_ATTACKS_EG] * w_fatt - w_pen_eg) -
                                               (rec.b_sh_eg_plf + ew[EW_FLANK_ATTACKS_EG] * b_fatt - b_pen_eg)) *
                                       ew[EW_EG_SAFETY_SCALE]) / 100);
    const int32_t eg_kpd = side_king_pawn_prox_local(wp, w_ksq, ew[EW_KING_PAWN_DIST_PENALTY_EG]) -
                           side_king_pawn_prox_local(bp, b_ksq, ew[EW_KING_PAWN_DIST_PENALTY_EG]);

    // --- Block 4: Passed-pawn dynamic entries ---
    int32_t mg_pass_total = 0, eg_pass_total = 0;
    int32_t mg_pass_dyn = 0, eg_pass_dyn = 0;
    int pass_slot = 0;
    const int32_t passed_cnt = popcount(pr.w_passed) + popcount(pr.b_passed);
    auto extract_passed = [&](bool is_w, Bitboard passed_bb) {
        const int32_t sgn = is_w ? 1 : -1;
        const Bitboard f_p = is_w ? wp : bp, e_p = is_w ? bp : wp;
        const Bitboard f_rq = is_w ? (wr | wq) : (br | bq);
        const Bitboard e_rq = is_w ? (br | bq) : (wr | wq);
        const Bitboard f_att = is_w ? wm.att : bm.att, e_att = is_w ? bm.att : wm.att;
        const int f_ksq = is_w ? w_ksq : b_ksq, e_ksq = is_w ? b_ksq : w_ksq;

        for (Bitboard t = passed_bb; t; t &= t - 1) {
            const int sq = lsb(t);
            const int rr = is_w ? (sq >> 3) : (7 - (sq >> 3));
            int32_t p_mg = (rr >= 3 && rr <= 6) ? ew[EW_PASS_R3_MG + 2 * (rr - 3)] : gen::PASSED_PAWN_BONUS[rr][0];
            int32_t p_eg = (rr >= 3 && rr <= 6) ? ew[EW_PASS_R3_EG + 2 * (rr - 3)] : gen::PASSED_PAWN_BONUS[rr][1];
            const int block_sq = is_w ? (sq + 8) : (sq - 8);
            const Bitboard block_mask = sq_bb(block_sq);

            int32_t dyn_mg_i = 0, dyn_eg_i = 0;
            int8_t d_e_v = 0, d_f_v = 0, d_f2_v = 0, path_code = 0, has_sup = 0;
            if (rr > 2) {
                const int32_t w = ew[EW_PASSED_DYNAMICS_MULT] * rr + ew[EW_PASSED_DYNAMICS_OFFSET];
                const int32_t d_f = std::min(int32_t(CHEBYSHEV_DIST[f_ksq][block_sq]), gen::KING_PROXIMITY_MAX_DIST);
                const int32_t d_e = std::min(int32_t(CHEBYSHEV_DIST[e_ksq][block_sq]), gen::KING_PROXIMITY_MAX_DIST);
                d_e_v = int8_t(d_e);
                d_f_v = int8_t(d_f);
                int32_t prox = (int32_t(floor_div_const<gen::KING_PROX_ENEMY_DIV>(int64_t(d_e) * ew[EW_KING_PROX_ENEMY_MULT])) -
                                d_f * ew[EW_KING_PROX_FRIENDLY_MULT]) * w;
                if ((block_sq >> 3) != (is_w ? 7 : 0)) {
                    const int bs2 = is_w ? (block_sq + 8) : (block_sq - 8);
                    const int32_t df2 = std::min(int32_t(CHEBYSHEV_DIST[f_ksq][bs2]), gen::KING_PROXIMITY_MAX_DIST);
                    d_f2_v = int8_t(df2);
                    prox -= df2 * w;
                }
                const int32_t prox_c = std::max(gen::KING_PROX_MIN_BONUS, std::min(gen::KING_PROX_MAX_BONUS, prox));
                p_eg += prox_c;
                dyn_eg_i += prox_c;

                if (!(all_occ & block_mask)) {
                    const Bitboard behind_mask = is_w ? BLACK_FORWARD_FILE[sq] : WHITE_FORWARD_FILE[sq];
                    Bitboard unsafe = is_w ? WHITE_PASSED_MASKS[sq] : BLACK_PASSED_MASKS[sq];
                    if (!(e_rq & behind_mask)) unsafe &= e_att;
                    const Bitboard to_queen = is_w ? WHITE_FORWARD_FILE[sq] : BLACK_FORWARD_FILE[sq];
                    int32_t k = 0;
                    if (!unsafe) { k = ew[EW_PASSED_PATH_SAFE_NONE]; path_code = 1; }
                    else if (!(unsafe & to_queen)) { k = ew[EW_PASSED_PATH_SAFE_EDGE]; path_code = 2; }
                    else if (!(unsafe & block_mask)) { k = ew[EW_PASSED_PATH_SAFE_BLOCK]; path_code = 3; }
                    else { k = 0; path_code = 4; }
                    if ((f_rq & behind_mask) || (f_att & block_mask)) { k += ew[EW_PASSED_PATH_SUPPORT]; has_sup = 1; }
                    const int32_t dyn = k * w;
                    p_mg += dyn; p_eg += dyn;
                    dyn_mg_i += dyn; dyn_eg_i += dyn;
                }
            }

            const Bitboard sup_mask = is_w ? WHITE_SUPPORT_MASK[sq] : BLACK_SUPPORT_MASK[sq];
            if (f_p & PHALANX_MASK[sq]) {
                p_mg += gen::PASSED_PHALANX_BONUS[rr];
                p_eg += gen::PASSED_PHALANX_BONUS[rr];
            } else if (f_p & sup_mask) {
                p_mg += gen::PASSED_CONNECTED_BONUS[rr];
                p_eg += gen::PASSED_CONNECTED_BONUS[rr];
            }

            bool halved = false;
            if (rr < 7) {
                const Bitboard n_mask = is_w ? WHITE_PASSED_MASKS[block_sq] : BLACK_PASSED_MASKS[block_sq];
                if ((e_p & n_mask) || (all_pawns & block_mask)) {
                    halved = true;
                    p_mg /= gen::CANDIDATE_PASSER_DIVISOR;
                    p_eg /= gen::CANDIDATE_PASSER_DIVISOR;
                    dyn_mg_i /= gen::CANDIDATE_PASSER_DIVISOR;
                    dyn_eg_i /= gen::CANDIDATE_PASSER_DIVISOR;
                }
            }
            const int32_t edge_d = std::min(sq & 7, 7 - (sq & 7));
            mg_pass_total += sgn * (p_mg - ew[EW_PASSED_FILE_BONUS_MG] * edge_d);
            eg_pass_total += sgn * (p_eg - ew[EW_PASSED_FILE_BONUS_EG] * edge_d);
            if (rr > 2 && pass_slot < 4) {
                mg_pass_dyn += sgn * dyn_mg_i;
                eg_pass_dyn += sgn * dyn_eg_i;
                rec.pass_p[pass_slot][0] = int8_t(sgn * (halved ? 1 : 2));
                rec.pass_p[pass_slot][1] = int8_t(rr);
                rec.pass_p[pass_slot][2] = d_e_v;
                rec.pass_p[pass_slot][3] = d_f_v;
                rec.pass_p[pass_slot][4] = d_f2_v;
                rec.pass_p[pass_slot][5] = path_code;
                rec.pass_p[pass_slot][6] = has_sup;
                rec.pass_p[pass_slot][7] = 0;
                ++pass_slot;
            }
        }
    };
    if (pr.w_passed) extract_passed(true, pr.w_passed);
    if (pr.b_passed) extract_passed(false, pr.b_passed);

    // --- Block 3: Space exact raw numerators ---
    {
        const Bitboard w_safe_sp = 0x000000003C3C3C00ULL & ~wp & ~b_pa;
        const Bitboard b_safe_sp = 0x003C3C3C00000000ULL & ~bp & ~w_pa;
        Bitboard w_behind = wp | (wp >> 8); w_behind |= w_behind >> 16;
        Bitboard b_behind = bp | (bp << 8); b_behind |= b_behind << 16;
        const int32_t w_b = popcount(w_safe_sp) + popcount(w_behind & w_safe_sp & ~bm.att);
        const int32_t b_b = popcount(b_safe_sp) + popcount(b_behind & b_safe_sp & ~wm.att);
        const int32_t w_w = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
        const int32_t b_w = counts[6] + counts[7] + counts[8] + counts[9] + counts[10];
        rec.space_w_num = w_b * w_w * w_w;
        rec.space_b_num = b_b * b_w * b_w;
    }
    const int32_t sdiv = std::max(1, ew[EW_SPACE_BONUS_DIVISOR] * ew[EW_SPACE_SCALE_DIVISOR]);
    const int32_t mg_space = (mat.npm >= ew[EW_SPACE_THRESHOLD])
                                 ? (rec.space_w_num / sdiv - rec.space_b_num / sdiv)
                                 : 0;

    // Coord + Extra v5b
    int32_t mg_coord = 0, eg_coord = 0;
    evaluate_piece_coordination(pos, counts, ew, mg_coord, eg_coord);

    int32_t mg_extra = 0, eg_extra = 0;
    {
        const int32_t w_npm = c1 * ew[EW_MAT_N_MG] + c2 * ew[EW_MAT_B_MG] + c3 * ew[EW_MAT_R_MG] + c4 * ew[EW_MAT_Q_MG];
        const int32_t b_npm = c7 * ew[EW_MAT_N_MG] + c8 * ew[EW_MAT_B_MG] + c9 * ew[EW_MAT_R_MG] + c10 * ew[EW_MAT_Q_MG];
        const hce_redesign::ExtraSideInput w_in{
            wm.att, wm.att2, wm.n_att, wm.b_att, wm.r_att, wm.q_att,
            w_out, w_pa, pr.w_passed, w_fatt, w_all_sc};
        const hce_redesign::ExtraSideInput b_in{
            bm.att, bm.att2, bm.n_att, bm.b_att, bm.r_att, bm.q_att,
            b_out, b_pa, pr.b_passed, b_fatt, b_all_sc};
        hce_redesign::ExtraFeatureVec ef{};
        hce_redesign::compute_extra_features(pos, w_ksq, b_ksq, w_in, b_in, w_npm, b_npm, ef);
        for (int i = 0; i < hce_redesign::EF_COUNT; ++i) {
            if (gen::EXTRA_MG_WEIGHTS[i] != 0) mg_extra += ef.v[i] * gen::EXTRA_MG_WEIGHTS[i];
            if (gen::EXTRA_EG_WEIGHTS[i] != 0) eg_extra += ef.v[i] * gen::EXTRA_EG_WEIGHTS[i];
        }
    }

    const int32_t mg_pre_init = mg_score + mg_mob + mg_out + mg_thr + mg_ks_dyn + mg_coord + mg_pass_total + mg_space + mg_extra;
    const int32_t eg_pre_init = eg_score + eg_mob + eg_out + eg_thr + eg_ks_dyn + eg_kpd + eg_coord + eg_pass_total + eg_extra;

    // Initiative (exact copy of eval.cpp)
    int32_t mg_init = 0, eg_init = 0;
    {
        const int wf = w_ksq & 7, bf = b_ksq & 7, wr_r = w_ksq >> 3, br_r = b_ksq >> 3;
        const int32_t outflank = std::abs(wf - bf) - std::abs(wr_r - br_r);
        const int32_t inf_v = (wr_r > 3 || br_r < 4) ? 1 : 0;
        const bool both_fl = (all_pawns & gen::QUEEN_SIDE_BB) && (all_pawns & gen::KING_SIDE_BB);
        const int32_t both_v = both_fl ? 1 : 0;
        const int32_t unwin_v = (passed_cnt == 0 && outflank < 0 && !both_fl) ? 1 : 0;
        const int32_t mg_c = gen::INITIATIVE_PASSED_WEIGHT_MG * passed_cnt +
                             gen::INITIATIVE_PAWN_WEIGHT_MG * (c0 + c6) +
                             gen::INITIATIVE_OUTFLANKING_WEIGHT_MG * outflank +
                             gen::INITIATIVE_INFILTRATION_WEIGHT_MG * inf_v +
                             gen::INITIATIVE_BOTH_FLANKS_WEIGHT_MG * both_v -
                             gen::INITIATIVE_ALMOST_UNWIN_WEIGHT_MG * unwin_v +
                             ctx.init_mg_base;
        const int32_t eg_c = ew[EW_INITIATIVE_PASSED_WEIGHT_EG] * passed_cnt +
                             ew[EW_INITIATIVE_PAWN_WEIGHT_EG] * (c0 + c6) +
                             gen::INITIATIVE_OUTFLANKING_WEIGHT_EG * outflank +
                             gen::INITIATIVE_INFILTRATION_WEIGHT_EG * inf_v +
                             gen::INITIATIVE_BOTH_FLANKS_WEIGHT_EG * both_v +
                             gen::INITIATIVE_NO_NPM_WEIGHT_EG * (mat.npm == 0 ? 1 : 0) -
                             gen::INITIATIVE_ALMOST_UNWIN_WEIGHT_EG * unwin_v +
                             ew[EW_INITIATIVE_OFFSET_EG];
        const int32_t mg_s = mg_pre_init > 0 ? 1 : (mg_pre_init < 0 ? -1 : 0);
        const int32_t eg_s = eg_pre_init > 0 ? 1 : (eg_pre_init < 0 ? -1 : 0);
        mg_init = mg_s * std::max(std::min(mg_c, 0), -std::abs(mg_pre_init));
        eg_init = eg_s * std::max(eg_c, -std::abs(eg_pre_init));
    }

    const int32_t eg_final = eg_pre_init + eg_init;

    // Exact scale factor (matching eval.cpp finish_tapered_eval)
    const int32_t w_mm = c1 + c2 + c3 + c4, b_mm = c7 + c8 + c9 + c10;
    const int32_t p_strong = eg_final > 0 ? c0 : c6;
    int32_t sf = gen::SCALE_FACTOR_NORMAL;
    if (!((w_mm > 2 || b_mm > 2) && p_strong >= 4 && pos.halfmove <= 12 && (c2 != 1 || c8 != 1))) {
        sf = hce_redesign::get_redesign_scale_factor(
            pos, eg_final, c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, w_ksq, b_ksq);
    }

    const EvalResult er = evaluate(pos, ctx, false, false);
    const int32_t base_white = (pos.side == WHITE) ? er.score : -er.score;
    const float damp = (pos.halfmove > 0) ? (1.0f - float(pos.halfmove) / float(gen::EVAL_RULE50_DAMPING_DIV)) : 1.0f;

    rec.wdl = wdl;
    rec.base_hce = base_white;
    rec.nnue_srch = nnue_srch;
    rec.group_id = group_id;
    rec.phase = int16_t(mat.phase);
    rec.sf = int8_t(sf);
    rec.side = int8_t(pos.side);
    rec.flags = uint8_t(((w_mm == 0 && b_mm == 0) ? 1 : 0) | ((pos.castling != 0) ? 2 : 0) |
                        (has_srch ? 4 : 0) | (is_qleaf ? 8 : 0));
    rec.rule50 = uint8_t(pos.halfmove);
    rec.npm = mat.npm;
    rec.fixed_mg = float(mg_pre_init - mg_ks_dyn - mg_thr - mg_space - mg_pass_dyn);
    rec.fixed_eg = float(eg_pre_init - eg_ks_dyn - eg_thr - eg_pass_dyn);
    rec.mg_init_delta = float(mg_init);
    rec.eg_init_delta = float(eg_init);
    rec.c_mg = (float(mat.phase) / 128.0f) * (float(gen::MG_TAPER_SCALE) / 100.0f) * damp;
    rec.c_eg = (float(128 - mat.phase) / 128.0f) * (float(sf) / 64.0f) * (float(gen::EG_TAPER_SCALE) / 100.0f) * damp;
    return true;
}

int32_t reconstruct_white_score(const V9Record& r, const int32_t* ew) {
    // Exact mirror of eval.cpp non-linear equations
    auto ks_side = [&](int s) -> std::pair<double, double> {
        const double att_c = r.ks[s][0];
        const double en_wt = r.ks[s][1] * double(ew[EW_KING_ATTACK_WEIGHT_N]) +
                             r.ks[s][2] * double(ew[EW_KING_ATTACK_WEIGHT_B]) +
                             r.ks[s][3] * double(ew[EW_KING_ATTACK_WEIGHT_R]) +
                             r.ks[s][4] * double(ew[EW_KING_ATTACK_WEIGHT_Q]);
        const double sc = r.ks[s][5] * double(ew[EW_SAFE_CHECK_QUEEN]) +
                          r.ks[s][6] * double(ew[EW_SAFE_CHECK_ROOK]) +
                          r.ks[s][7] * double(ew[EW_SAFE_CHECK_BISHOP]) +
                          r.ks[s][8] * double(ew[EW_SAFE_CHECK_KNIGHT]);
        const double fa = r.ks[s][13], fd = r.ks[s][14];
        const double kd = att_c * en_wt + sc +
                          double(ew[EW_KING_DANGER_WEAK_SQ]) * r.ks[s][9] +
                          double(ew[EW_KING_DANGER_UNSAFE_CHECK]) * r.ks[s][10] +
                          double(ew[EW_KING_DANGER_ATTACK_ON_KING_SQ]) * r.ks[s][11] +
                          double(ew[EW_KING_DANGER_BLOCKERS]) * r.ks[s][12] +
                          (double(ew[EW_KING_FLANK_ATTACK_NUM]) * fa * fa / 8.0) * 100.0 / 128.0 +
                          double(r.ks[s][15]) -
                          (double(ew[EW_KING_SHELTER_FEEDBACK_NUM]) * r.ks[s][16]) / 8.0 -
                          (double(ew[EW_KING_FLANK_DEFENSE_MULT]) * fd * 100.0) / 128.0 +
                          double(ew[EW_KING_DANGER_OFFSET]) -
                          double(r.ks[s][17]) * ew[EW_KING_DANGER_KNIGHT_DEF] -
                          double(r.ks[s][18]) * ew[EW_KING_DANGER_NO_QUEEN] -
                          double(r.ks[s][19]) * ew[EW_KING_DANGER_NO_QUEEN_ROOKLESS];
        if (kd > ew[EW_KING_DANGER_THRESHOLD]) {
            return {(kd * kd * ew[EW_KING_DANGER_OUT_MG_NUM]) / 409600.0,
                    (kd * ew[EW_KING_DANGER_OUT_EG_NUM]) / 340800.0};
        }
        return {0.0, 0.0};
    };
    auto [wp_mg, wp_eg] = ks_side(0);
    auto [bp_mg, bp_eg] = ks_side(1);
    const double mg_ks = (r.w_sh_mg_plf + ew[EW_FLANK_ATTACKS_MG] * r.ks[0][13] - wp_mg) -
                         (r.b_sh_mg_plf + ew[EW_FLANK_ATTACKS_MG] * r.ks[1][13] - bp_mg);
    const double eg_ks = ((r.w_sh_eg_plf + ew[EW_FLANK_ATTACKS_EG] * r.ks[0][13] - wp_eg) -
                          (r.b_sh_eg_plf + ew[EW_FLANK_ATTACKS_EG] * r.ks[1][13] - bp_eg)) *
                         ew[EW_EG_SAFETY_SCALE] / 100.0;

    static const int THR_EW_MG[17] = {64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96};
    double mg_thr = 0.0, eg_thr = 0.0;
    for (int i = 0; i < 17; ++i) {
        mg_thr += r.thr[i] * double(ew[THR_EW_MG[i]]);
        eg_thr += r.thr[i] * double(ew[THR_EW_MG[i] + 1]);
    }

    const double sdiv = std::max(1, ew[EW_SPACE_BONUS_DIVISOR] * ew[EW_SPACE_SCALE_DIVISOR]);
    const double mg_space = (r.npm >= ew[EW_SPACE_THRESHOLD]) ? ((r.space_w_num - r.space_b_num) / sdiv) : 0.0;

    double mg_pd = 0.0, eg_pd = 0.0;
    for (int i = 0; i < 4; ++i) {
        const int sm = r.pass_p[i][0];
        if (sm == 0) continue;
        const double mult = (sm == 2) ? 1.0 : ((sm == 1) ? 0.5 : ((sm == -2) ? -1.0 : -0.5));
        const double rr = r.pass_p[i][1];
        const double w = ew[EW_PASSED_DYNAMICS_MULT] * rr + ew[EW_PASSED_DYNAMICS_OFFSET];
        const double prox = ((r.pass_p[i][2] * double(ew[EW_KING_PROX_ENEMY_MULT])) / 3.0 -
                             r.pass_p[i][3] * double(ew[EW_KING_PROX_FRIENDLY_MULT]) - r.pass_p[i][4]) * w;
        eg_pd += mult * std::max(-500.0, std::min(500.0, prox));
        const int pc = r.pass_p[i][5];
        if (pc > 0) {
            double k = (pc == 1) ? ew[EW_PASSED_PATH_SAFE_NONE]
                     : (pc == 2) ? ew[EW_PASSED_PATH_SAFE_EDGE]
                     : (pc == 3) ? ew[EW_PASSED_PATH_SAFE_BLOCK] : 0.0;
            if (r.pass_p[i][6]) k += ew[EW_PASSED_PATH_SUPPORT];
            mg_pd += mult * k * w;
            eg_pd += mult * k * w;
        }
    }

    const double mg = r.fixed_mg + mg_ks + mg_thr + mg_space + mg_pd + r.mg_init_delta;
    const double eg = r.fixed_eg + eg_ks + eg_thr + eg_pd + r.eg_init_delta;
    const double damp = (r.rule50 > 0) ? (1.0 - double(r.rule50) / double(gen::EVAL_RULE50_DAMPING_DIV)) : 1.0;
    const double tempo = (r.side == WHITE ? 1.0 : -1.0) * ew[EW_TEMPO_BONUS] * damp;
    return int32_t(std::llround(mg * r.c_mg + eg * r.c_eg + tempo));
}

}  // namespace

int main(int argc, char** argv) {
    bitboards_init();
    pawns_init();
    endgame_init();
    zobrist_init();

    if (argc < 3) {
        std::fprintf(stderr, "Usage:\n"
                             "  %s self-check <in.bin> [count]\n"
                             "  %s leaves <in.bin> <out.bin> <threads> <nnue|none> <srch_nodes> <use_qleaf:0|1>\n"
                             "  %s ranking <in.bin> <out.bin> <threads> <nnue_path> <nodes_per_pos>\n",
                     argv[0], argv[0], argv[0]);
        return 1;
    }

    const std::string mode = argv[1];
    const std::string in_path = argv[2];
    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin) { std::fprintf(stderr, "Cannot open %s\n", in_path.c_str()); return 1; }
    const size_t total_rows = size_t(fin.tellg()) / sizeof(BinPos);
    fin.seekg(0);

    if (mode == "self-check") {
        const size_t lim = (argc >= 4) ? std::min<size_t>(total_rows, size_t(std::atoi(argv[3]))) : std::min<size_t>(total_rows, 2000);
        std::vector<BinPos> rows(lim);
        fin.read(reinterpret_cast<char*>(rows.data()), std::streamsize(lim * sizeof(BinPos)));
        EvalContext ctx;
        ctx.ensure_tables();
        int checked = 0, gt1 = 0, gt2 = 0, max_diff = 0;
        double sum_abs = 0.0;
        for (size_t i = 0; i < lim; ++i) {
            Position pos{};
            load_bin_pos(rows[i], pos);
            V9Record rec{};
            if (!extract_record(pos, rows[i].wdl, 0, -1, false, false, ctx, rec)) continue;
            const int32_t recon = reconstruct_white_score(rec, ctx.ew);
            const int d = std::abs(recon - rec.base_hce);
            if (d > max_diff) max_diff = d;
            if (d > 1) ++gt1;
            if (d > 2) {
                ++gt2;
                if (gt2 <= 5) {
                    std::printf("  mismatch #%d: recon=%d base=%d diff=%d phase=%d sf=%d side=%d\n",
                                gt2, recon, rec.base_hce, recon - rec.base_hce, rec.phase, rec.sf, rec.side);
                }
            }
            sum_abs += d;
            ++checked;
        }
        std::printf("[self-check] checked=%d mae=%.3f cp max_diff=%d gt1=%d gt2=%d\n",
                    checked, checked ? sum_abs / checked : 0.0, max_diff, gt1, gt2);
        return (gt2 > checked / 50) ? 2 : 0;
    }

    std::vector<BinPos> rows(total_rows);
    fin.read(reinterpret_cast<char*>(rows.data()), std::streamsize(total_rows * sizeof(BinPos)));
    fin.close();

    if (mode == "leaves") {
        if (argc < 8) { std::fprintf(stderr, "Need 7 args for leaves mode\n"); return 1; }
        const std::string out_path = argv[3];
        const int n_threads = std::max(1, std::atoi(argv[4]));
        const std::string nnue_path = argv[5];
        const uint64_t srch_nodes = uint64_t(std::strtoull(argv[6], nullptr, 10));
        const bool use_qleaf = std::atoi(argv[7]) != 0;

        std::shared_ptr<const NnueNetwork> shared_net;
        if (srch_nodes > 0 && nnue_path != "none") {
            std::string err;
            auto net = load_nnue_network(nnue_path, err);
            if (!net) {
                std::fprintf(stderr, "NNUE load failed: %s\n", err.c_str());
                return 1;
            }
            shared_net = net;
            std::printf("Loaded NNUE: %s (srch_nodes=%llu, qleaf=%d, threads=%d)\n",
                        net->summary().c_str(), (unsigned long long)srch_nodes, int(use_qleaf), n_threads);
        }

        std::vector<std::vector<V9Record>> touts(n_threads);
        std::atomic<size_t> done_cnt{0};
        std::vector<std::thread> threads;

        for (int t = 0; t < n_threads; ++t) {
            const size_t s = (total_rows * size_t(t)) / size_t(n_threads);
            const size_t e = (total_rows * size_t(t + 1)) / size_t(n_threads);
            threads.emplace_back([&, t, s, e]() {
                EvalContext ctx;
                ctx.ensure_tables();
                std::unique_ptr<SearchPool> pool;
                if (shared_net && srch_nodes > 0) {
                    pool = std::make_unique<SearchPool>(1, 1);
                    pool->set_nnue_network(shared_net, true);
                }
                auto& out = touts[t];
                out.reserve(e - s);
                uint8_t tt_gen = 1;
                const std::vector<uint64_t> empty_hist;
                for (size_t i = s; i < e; ++i) {
                    Position pos{};
                    load_bin_pos(rows[i], pos, pool != nullptr);
                    if (use_qleaf) {
                        if (!walk_to_quiet_leaf(pos, ctx)) continue;
                    }
                    int32_t nn_sc = 0;
                    bool has_s = false;
                    if (pool) {
                        SearchLimits lim{};
                        lim.max_depth = 20;
                        lim.nodes_limit = srch_nodes;
                        lim.multi_pv = 1;
                        if (tt_gen == 0) { pool->clear_tt(); tt_gen = 1; }
                        const SearchResult sr = pool->search(pos, lim, empty_hist, tt_gen++, false);
                        if (std::abs(sr.score) < gen::VALUE_KNOWN_WIN) {
                            nn_sc = (pos.side == WHITE) ? sr.score : -sr.score;
                            has_s = true;
                        }
                    }
                    V9Record rec{};
                    if (extract_record(pos, rows[i].wdl, nn_sc, -1, has_s, use_qleaf, ctx, rec)) {
                        out.push_back(rec);
                    }
                    const size_t d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (srch_nodes > 0 && (d % 50000 == 0)) {
                        std::printf("  [leaves] %zu / %zu ...\n", d, total_rows);
                        std::fflush(stdout);
                    }
                }
            });
        }
        for (auto& th : threads) th.join();

        std::ofstream fout(out_path, std::ios::binary);
        size_t kept = 0, srch_ok = 0;
        for (int t = 0; t < n_threads; ++t) {
            kept += touts[t].size();
            for (const auto& r : touts[t]) if (r.flags & 4) ++srch_ok;
            if (!touts[t].empty()) {
                fout.write(reinterpret_cast<const char*>(touts[t].data()),
                           std::streamsize(touts[t].size() * sizeof(V9Record)));
            }
        }
        std::printf("Extracted leaves %s -> %zu / %zu rows (nnue_srch=%zu) -> %s\n",
                    in_path.c_str(), kept, total_rows, srch_ok, out_path.c_str());
        return 0;
    }

    if (mode == "ranking") {
        if (argc < 7) { std::fprintf(stderr, "Need 6 args for ranking mode\n"); return 1; }
        const std::string out_path = argv[3];
        const int n_threads = std::max(1, std::atoi(argv[4]));
        const std::string nnue_path = argv[5];
        const uint64_t nodes_per_pos = uint64_t(std::strtoull(argv[6], nullptr, 10));

        std::string err;
        auto net = load_nnue_network(nnue_path, err);
        if (!net) {
            std::fprintf(stderr, "NNUE load failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("Ranking mode: %s | MultiPV=4 @ %llu nodes/pos | threads=%d\n",
                    net->summary().c_str(), (unsigned long long)nodes_per_pos, n_threads);

        std::vector<std::vector<V9Record>> touts(n_threads);
        std::atomic<size_t> done_cnt{0};
        std::atomic<int32_t> next_gid{0};
        std::vector<std::thread> threads;

        for (int t = 0; t < n_threads; ++t) {
            const size_t s = (total_rows * size_t(t)) / size_t(n_threads);
            const size_t e = (total_rows * size_t(t + 1)) / size_t(n_threads);
            threads.emplace_back([&, t, s, e]() {
                EvalContext ctx;
                ctx.ensure_tables();
                SearchPool pool(1, 1);
                pool.set_nnue_network(net, true);
                auto& out = touts[t];
                out.reserve((e - s) * 4);
                uint8_t tt_gen = 1;
                const std::vector<uint64_t> empty_hist;

                for (size_t i = s; i < e; ++i) {
                    Position root{};
                    load_bin_pos(rows[i], root, true);
                    if (in_check(root)) continue;

                    SearchLimits lim{};
                    lim.max_depth = 16;
                    lim.nodes_limit = nodes_per_pos;
                    lim.multi_pv = 4;
                    if (tt_gen == 0) { pool.clear_tt(); tt_gen = 1; }
                    const SearchResult sr = pool.search(root, lim, empty_hist, tt_gen++, false);

                    if (sr.multi_pvs.size() >= 2 && std::abs(sr.multi_pvs[0].score) <= 900) {
                        const int32_t spread = sr.multi_pvs[0].score - sr.multi_pvs.back().score;
                        if (spread >= 15) {
                            std::vector<V9Record> grp;
                            grp.reserve(4);
                            const int32_t gid = next_gid.fetch_add(1, std::memory_order_relaxed);
                            const int root_side = root.side;
                            for (const auto& line : sr.multi_pvs) {
                                if (!line.move || std::abs(line.score) > 1500) continue;
                                Position leaf = root;
                                UndoEntry u{};
                                leaf.make_move(line.move, u);
                                if (!walk_to_quiet_leaf(leaf, ctx)) continue;
                                // Store root-side-to-move score as white-perspective score!
                                const int32_t white_sc = (root_side == WHITE) ? line.score : -line.score;
                                V9Record rec{};
                                if (extract_record(leaf, rows[i].wdl, white_sc, gid, true, true, ctx, rec)) {
                                    // Record root_side in pad0 so ranking knows which side maximizes!
                                    rec.pad0 = int16_t(root_side);
                                    grp.push_back(rec);
                                }
                            }
                            if (grp.size() >= 2) {
                                for (const auto& r : grp) out.push_back(r);
                            }
                        }
                    }
                    const size_t d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (d % 5000 == 0) {
                        std::printf("  [ranking] %zu / %zu ...\n", d, total_rows);
                        std::fflush(stdout);
                    }
                }
            });
        }
        for (auto& th : threads) th.join();

        std::ofstream fout(out_path, std::ios::binary);
        size_t kept = 0;
        for (int t = 0; t < n_threads; ++t) {
            kept += touts[t].size();
            if (!touts[t].empty()) {
                fout.write(reinterpret_cast<const char*>(touts[t].data()),
                           std::streamsize(touts[t].size() * sizeof(V9Record)));
            }
        }
        std::printf("Extracted ranking %s -> %zu leaf records (%d groups) -> %s\n",
                    in_path.c_str(), kept, int(next_gid.load()), out_path.c_str());
        return 0;
    }

    std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
