#include "eval.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>

#include "bitboard.h"
#include "endgame.h"
#include "profiler.h"
#include "tables_generated.h"
#ifdef USE_HCE_REDESIGN
#include "hce_redesign_eval.h"
#endif
#ifdef HAS_HCE_V8_STRUCTURAL
#include "hce_v8_structural.h"
#endif

EvalContext::EvalContext() {
    reset_ew_defaults();
}

void EvalContext::reset_ew_defaults() {
    std::memcpy(ew, gen::DEFAULT_EVAL_WEIGHTS, sizeof(ew));
    refresh_from_ew();
}

void EvalContext::set_eval_weights(const int32_t new_ew[EW_SIZE]) {
    std::memcpy(ew, new_ew, sizeof(ew));
    refresh_from_ew();
}

void EvalContext::refresh_from_ew() {
    ew_sig = compute_ew_sig(ew);
    ps = PieceSwar{
        pack_swar(ew[EW_KING_PROTECTOR_MG], ew[EW_KING_PROTECTOR_EG]),
        pack_swar(ew[EW_MINOR_BEHIND_PAWN_MG], ew[EW_MINOR_BEHIND_PAWN_EG]),
        pack_swar(ew[EW_REACHABLE_OUTPOST_MG], ew[EW_REACHABLE_OUTPOST_EG]),
        pack_swar(ew[EW_BISHOP_PAWNS_PENALTY_MG], ew[EW_BISHOP_PAWNS_PENALTY_EG]),
        pack_swar(ew[EW_LONG_DIAGONAL_BISHOP_MG], ew[EW_LONG_DIAGONAL_BISHOP_EG]),
        pack_swar(ew[EW_TRAPPED_ROOK_MG], ew[EW_TRAPPED_ROOK_EG]),
        pack_swar(ew[EW_ROOK_ON_QUEEN_FILE_MG], ew[EW_ROOK_ON_QUEEN_FILE_EG]),
        pack_swar(ew[EW_WEAK_QUEEN_MG], ew[EW_WEAK_QUEEN_EG]),
    };
    ts.safe_pawn = pack_swar(ew[EW_THREAT_SAFE_PAWN_MG], ew[EW_THREAT_SAFE_PAWN_EG]);
    for (int pt = 0; pt < 5; ++pt) {
        ts.minor_thr[pt] = pack_swar(ew[EW_THREAT_BY_MINOR_BASE + pt * 2],
                                     ew[EW_THREAT_BY_MINOR_BASE + pt * 2 + 1]);
        ts.rook_thr[pt] = pack_swar(ew[EW_THREAT_BY_ROOK_BASE + pt * 2],
                                    ew[EW_THREAT_BY_ROOK_BASE + pt * 2 + 1]);
    }
    ts.king_thr = pack_swar(ew[EW_THREAT_BY_KING_MG], ew[EW_THREAT_BY_KING_EG]);
    ts.hanging = pack_swar(ew[EW_THREAT_HANGING_MG], ew[EW_THREAT_HANGING_EG]);
    ts.restricted = pack_swar(ew[EW_THREAT_RESTRICTED_PIECE_MG], ew[EW_THREAT_RESTRICTED_PIECE_EG]);
    ts.pawn_push = pack_swar(ew[EW_THREAT_PAWN_PUSH_MG], ew[EW_THREAT_PAWN_PUSH_EG]);
    ts.koq = pack_swar(ew[EW_THREAT_KNIGHT_ON_QUEEN_MG], ew[EW_THREAT_KNIGHT_ON_QUEEN_EG]);
    ts.soq = pack_swar(ew[EW_THREAT_SLIDER_ON_QUEEN_MG], ew[EW_THREAT_SLIDER_ON_QUEEN_EG]);
    ts.has_restricted = (ew[EW_THREAT_RESTRICTED_PIECE_MG] != 0 || ew[EW_THREAT_RESTRICTED_PIECE_EG] != 0);
    space_threshold = ew[EW_SPACE_THRESHOLD];
    const int32_t sdiv = std::max(1, ew[EW_SPACE_BONUS_DIVISOR] * ew[EW_SPACE_SCALE_DIVISOR]);
    // Exact for 0 <= n <= 24*64*64 = 98304: n*recip < 2^57 < 2^64, n*(sdiv-1) < 2^40.
    space_recip = sdiv > 98304 ? 0ULL : (((1ULL << 40) + uint64_t(sdiv) - 1ULL) / uint64_t(sdiv));
    init_mg_base = ew[EW_INITIATIVE_OFFSET_MG] + gen::INITIATIVE_MG_OFFSET;
    clear_tables();
}

namespace {

template <size_t N>
constexpr std::array<uint64_t, N> make_swar_table(const int32_t (&tbl)[N][2]) {
    std::array<uint64_t, N> out{};
    for (size_t i = 0; i < N; ++i) out[i] = pack_swar(tbl[i][0], tbl[i][1]);
    return out;
}

constexpr auto KNIGHT_MOB_SWAR = make_swar_table(gen::KNIGHT_MOBILITY_BONUS);
constexpr auto BISHOP_MOB_SWAR = make_swar_table(gen::BISHOP_MOBILITY_BONUS);
constexpr auto ROOK_MOB_SWAR = make_swar_table(gen::ROOK_MOBILITY_BONUS);
constexpr auto QUEEN_MOB_SWAR = make_swar_table(gen::QUEEN_MOBILITY_BONUS);
constexpr auto OUTPOST_KN_SWAR = make_swar_table(gen::OUTPOST_BONUS_KNIGHT);
constexpr auto OUTPOST_BI_SWAR = make_swar_table(gen::OUTPOST_BONUS_BISHOP);

inline EvalResult store_and_return(const Position& pos, EvalContext& ctx, bool save,
                                   int32_t score, Bitboard pw, Bitboard pb) {
    if (save) {
        EvalCacheEntry& ce = ctx.eval_cache.entries[pos.key & EVAL_CACHE_MASK];
        ce.key = pos.key;
        ce.pinned_w = pw;
        ce.pinned_b = pb;
        ce.score = score;
        ce.halfmove = uint8_t(pos.halfmove);
        ce.valid = 1;
    }
    return {score, pw, pb};
}

inline void passed_rank_bonus(int rel_rank, const int32_t* ew, int32_t& mg, int32_t& eg) {
    if (rel_rank == 3) { mg = ew[EW_PASS_R3_MG]; eg = ew[EW_PASS_R3_EG]; return; }
    if (rel_rank == 4) { mg = ew[EW_PASS_R4_MG]; eg = ew[EW_PASS_R4_EG]; return; }
    if (rel_rank == 5) { mg = ew[EW_PASS_R5_MG]; eg = ew[EW_PASS_R5_EG]; return; }
    if (rel_rank == 6) { mg = ew[EW_PASS_R6_MG]; eg = ew[EW_PASS_R6_EG]; return; }
    mg = gen::PASSED_PAWN_BONUS[rel_rank][0];
    eg = gen::PASSED_PAWN_BONUS[rel_rank][1];
}

struct SideMobOut {
    Bitboard att, att2, n_att, b_att, r_att, q_att;
    int32_t en_cnt, en_wt, en_k_cnt;
    int32_t mob_mg, mob_eg, mob_mg_pure, out_mg, out_eg;
};

struct EvalWork {
    const Position& pos;
    const EvalContext& ctx;
    const int32_t* ew;
    EvalWork(const Position& p, const EvalContext& c, const int32_t* e) : pos(p), ctx(c), ew(e) {}
    Bitboard all_occ, all_pawns, bishop_xray_occ, q_all;
    Bitboard w_pa, b_pa, w_dpa, b_dpa;
    Bitboard w_ma, b_ma, w_out, b_out;
    Bitboard w_pin, b_pin, w_blk, b_blk;
    Bitboard w_k_adj, b_k_adj, w_kz, b_kz;
    Bitboard w_rk_xray, b_rk_xray;
    Bitboard w_non_p, b_non_p;
    Bitboard w_str, b_str, w_wk, b_wk;
    Bitboard w_safe, b_safe;
    int w_ksq, b_ksq;
    int32_t w_blk_c, b_blk_c;
    int32_t w_pawn_cnt, b_pawn_cnt;
    int32_t kaw_n, kaw_b, kaw_r, kaw_q;
    SideMobOut wm, bm;
};

template <bool IS_W>
inline void eval_side_passed_pawns(const EvalWork& wk, Bitboard passed_bb,
                                   int32_t& mg_out, int32_t& eg_out) {
    const int32_t* ew = wk.ew;
    const int32_t path_none = ew[EW_PASSED_PATH_SAFE_NONE];
    const int32_t path_edge = ew[EW_PASSED_PATH_SAFE_EDGE];
    const int32_t path_block = ew[EW_PASSED_PATH_SAFE_BLOCK];
    const int32_t path_sup = ew[EW_PASSED_PATH_SUPPORT];
    const int32_t dyn_mult = ew[EW_PASSED_DYNAMICS_MULT];
    const int32_t dyn_off = ew[EW_PASSED_DYNAMICS_OFFSET];
    const int32_t prox_en = ew[EW_KING_PROX_ENEMY_MULT];
    const int32_t prox_fr = ew[EW_KING_PROX_FRIENDLY_MULT];
    const int32_t file_mg = ew[EW_PASSED_FILE_BONUS_MG];
    const int32_t file_eg = ew[EW_PASSED_FILE_BONUS_EG];

    const Bitboard all_pieces = wk.all_occ;
    const Bitboard all_pawns = wk.all_pawns;
    const Bitboard f_pawns = wk.pos.pieces[IS_W ? 0 : 6];
    const Bitboard e_pawns = wk.pos.pieces[IS_W ? 6 : 0];
    const Bitboard f_rq = wk.pos.pieces[IS_W ? 3 : 9] | wk.pos.pieces[IS_W ? 4 : 10];
    const Bitboard e_rq = wk.pos.pieces[IS_W ? 9 : 3] | wk.pos.pieces[IS_W ? 10 : 4];
    const Bitboard f_att = IS_W ? wk.wm.att : wk.bm.att;
    const Bitboard e_att = IS_W ? wk.bm.att : wk.wm.att;
    const int f_ksq = IS_W ? wk.w_ksq : wk.b_ksq;
    const int e_ksq = IS_W ? wk.b_ksq : wk.w_ksq;

    int32_t mg = 0, eg = 0;
    for (Bitboard temp = passed_bb; temp; temp &= temp - 1) {
        const int sq = lsb(temp);
        const int rel_rank = IS_W ? (sq >> 3) : (7 - (sq >> 3));
        int32_t p_mg = 0, p_eg = 0;
        passed_rank_bonus(rel_rank, ew, p_mg, p_eg);
        const int block_sq = IS_W ? (sq + 8) : (sq - 8);
        const Bitboard block_mask = sq_bb(block_sq);

        if (rel_rank > 2) {
            const int32_t w = dyn_mult * rel_rank + dyn_off;
            const int32_t d_f = std::min(int32_t(CHEBYSHEV_DIST[f_ksq][block_sq]), gen::KING_PROXIMITY_MAX_DIST);
            const int32_t d_e = std::min(int32_t(CHEBYSHEV_DIST[e_ksq][block_sq]), gen::KING_PROXIMITY_MAX_DIST);
            int32_t prox = (int32_t(floor_div_const<gen::KING_PROX_ENEMY_DIV>(int64_t(d_e) * prox_en)) - d_f * prox_fr) * w;
            if ((block_sq >> 3) != (IS_W ? 7 : 0)) {
                const int bs2 = IS_W ? (block_sq + 8) : (block_sq - 8);
                prox -= std::min(int32_t(CHEBYSHEV_DIST[f_ksq][bs2]), gen::KING_PROXIMITY_MAX_DIST) * w;
            }
            p_eg += std::max(gen::KING_PROX_MIN_BONUS, std::min(gen::KING_PROX_MAX_BONUS, prox));

            if (!(all_pieces & block_mask)) {
                const Bitboard behind_mask = IS_W ? BLACK_FORWARD_FILE[sq] : WHITE_FORWARD_FILE[sq];
                Bitboard unsafe = IS_W ? WHITE_PASSED_MASKS[sq] : BLACK_PASSED_MASKS[sq];
                if (!(e_rq & behind_mask)) unsafe &= e_att;
                const Bitboard to_queen = IS_W ? WHITE_FORWARD_FILE[sq] : BLACK_FORWARD_FILE[sq];
                int32_t k;
                if (!unsafe) k = path_none;
                else if (!(unsafe & to_queen)) k = path_edge;
                else if (!(unsafe & block_mask)) k = path_block;
                else k = 0;
                if ((f_rq & behind_mask) || (f_att & block_mask)) k += path_sup;
                const int32_t dyn = k * w;
                p_mg += dyn;
                p_eg += dyn;
            }
        }

        const Bitboard sup_mask = IS_W ? WHITE_SUPPORT_MASK[sq] : BLACK_SUPPORT_MASK[sq];
        if (f_pawns & PHALANX_MASK[sq]) {
            p_mg += gen::PASSED_PHALANX_BONUS[rel_rank];
            p_eg += gen::PASSED_PHALANX_BONUS[rel_rank];
        } else if (f_pawns & sup_mask) {
            p_mg += gen::PASSED_CONNECTED_BONUS[rel_rank];
            p_eg += gen::PASSED_CONNECTED_BONUS[rel_rank];
        }

        if (rel_rank < 7) {
            const Bitboard n_mask = IS_W ? WHITE_PASSED_MASKS[block_sq] : BLACK_PASSED_MASKS[block_sq];
            if ((e_pawns & n_mask) || (all_pawns & block_mask)) {
                p_mg /= gen::CANDIDATE_PASSER_DIVISOR;
                p_eg /= gen::CANDIDATE_PASSER_DIVISOR;
            }
        }

        const int32_t edge_d = std::min(sq & 7, 7 - (sq & 7));
        mg += p_mg - file_mg * edge_d;
        eg += p_eg - file_eg * edge_d;
    }
    mg_out = mg;
    eg_out = eg;
}

[[gnu::noinline]] void evaluate_passed_pawns(const EvalWork& wk, Bitboard w_passed, Bitboard b_passed,
                                  int32_t& mg_out, int32_t& eg_out, int32_t& passed_cnt) {
    passed_cnt = popcount(w_passed) + popcount(b_passed);
    int32_t w_mg = 0, w_eg = 0, b_mg = 0, b_eg = 0;
    if (w_passed) eval_side_passed_pawns<true>(wk, w_passed, w_mg, w_eg);
    if (b_passed) eval_side_passed_pawns<false>(wk, b_passed, b_mg, b_eg);
    mg_out = w_mg - b_mg;
    eg_out = w_eg - b_eg;
}

inline int32_t side_king_pawn_prox(Bitboard pawns_bb, int king_sq, int32_t dist_pen_eg) {
    if (!pawns_bb) return 0;
    if (pawns_bb & KING_ATTACKS[king_sq]) return dist_pen_eg;
    for (int d = 2; d <= 7; ++d)
        if (pawns_bb & KING_RING_MASKS[king_sq][d]) return dist_pen_eg * d;
    return 0;
}

inline Bitboard king_blockers_inline(Bitboard king_bb, int king_sq, Bitboard all_occ,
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

template <bool IS_W>
void eval_side_mob_att(const EvalWork& wk, SideMobOut& out) {
    const Bitboard* pb = wk.pos.pieces;
    constexpr int OFF = IS_W ? 0 : 6;
    constexpr int E_OFF = IS_W ? 6 : 0;
    constexpr int CR_MASK = IS_W ? 3 : 12;

    const Bitboard own_pawns = pb[OFF + PAWN];
    const Bitboard kn_bb = pb[OFF + KNIGHT];
    const Bitboard bi_bb = pb[OFF + BISHOP];
    const Bitboard rk_bb = pb[OFF + ROOK];
    const Bitboard qn_bb = pb[OFF + QUEEN];
    const Bitboard e_r_bb = pb[E_OFF + ROOK];
    const Bitboard e_b_bb = pb[E_OFF + BISHOP];
    const Bitboard own_occ = wk.pos.occ[IS_W ? 0 : 1];
    const Bitboard all_occ = wk.all_occ;
    const Bitboard all_pawns = wk.all_pawns;
    const Bitboard bishop_xray_occ = wk.bishop_xray_occ;
    const Bitboard rk_xray = IS_W ? wk.w_rk_xray : wk.b_rk_xray;
    const Bitboard q_all_bb = wk.q_all;
    const int own_ksq = IS_W ? wk.w_ksq : wk.b_ksq;
    const Bitboard e_kzone = IS_W ? wk.b_kz : wk.w_kz;
    const Bitboard e_kadj = IS_W ? wk.b_k_adj : wk.w_k_adj;
    const Bitboard own_pin = IS_W ? wk.w_pin : wk.b_pin;
    const Bitboard own_mob_a = IS_W ? wk.w_ma : wk.b_ma;
    const Bitboard own_out = IS_W ? wk.w_out : wk.b_out;
    const Bitboard own_pa = IS_W ? wk.w_pa : wk.b_pa;
    const Bitboard own_dpa = IS_W ? wk.w_dpa : wk.b_dpa;
    const Bitboard own_k_adj = IS_W ? wk.w_k_adj : wk.b_k_adj;
    Bitboard own_att = own_pa | own_k_adj;
    Bitboard own_att2 = own_dpa | (own_k_adj & own_pa);
    const int32_t blk_c = IS_W ? wk.w_blk_c : wk.b_blk_c;
    const int castling = wk.pos.castling;
    const PieceSwar& ps = wk.ctx.ps;

    Bitboard kn_att = 0, bi_att = 0, rk_att = 0, qn_att = 0;
    uint64_t mob_acc = 0, oth_acc = 0, out_acc = 0;
    int32_t en_cnt = 0, en_wt = 0, en_k_cnt = 0;
    const Bitboard behind_pawns = IS_W ? (all_pawns >> 8) : (all_pawns << 8);
    const Bitboard own_out_empty = own_out & ~own_occ;

    for (Bitboard t = kn_bb; t; t &= t - 1) {
        const int sq = lsb(t);
        const Bitboard sq_b = t & (~t + 1ULL);
        const Bitboard att = (own_pin & sq_b) ? 0ULL : KNIGHT_ATTACKS[sq];
        own_att2 |= own_att & att;
        own_att |= att;
        kn_att |= att;
        mob_acc += KNIGHT_MOB_SWAR[popcount(att & own_mob_a)];
        oth_acc -= ps.kp * uint64_t(CHEBYSHEV_DIST[sq][own_ksq]);
        if (behind_pawns & sq_b) oth_acc += ps.mbp;
        if (att & e_kzone) {
            ++en_cnt;
            en_wt += wk.kaw_n;
            en_k_cnt += popcount(att & e_kadj);
        }
        if (sq_b & own_out) {
            const int rr = IS_W ? (sq >> 3) : (7 - (sq >> 3));
            out_acc += OUTPOST_KN_SWAR[rr];
        } else if (att & own_out_empty) {
            out_acc += ps.ro;
        }
    }

    constexpr Bitboard CENTER_SQ = 0x0000001818000000ULL;
    constexpr Bitboard LONG_DIAG = 0x8142240000244281ULL;
    if (bi_bb) {
        const int32_t own_pawn_cnt = IS_W ? wk.w_pawn_cnt : wk.b_pawn_cnt;
        const int32_t dark_pawns = popcount(own_pawns & gen::DARK_SQUARES);
        const int32_t light_pawns = own_pawn_cnt - dark_pawns;
        const int32_t bp_mult = 1 + gen::BISHOP_PAWNS_CENTER_BLOCKED_FACTOR * blk_c;
        for (Bitboard t = bi_bb; t; t &= t - 1) {
            const int sq = lsb(t);
            const Bitboard sq_b = t & (~t + 1ULL);
            Bitboard att = bishop_attacks(sq, bishop_xray_occ);
            if (own_pin & sq_b) att &= LINE_BB[own_ksq][sq];
            own_att2 |= own_att & att;
            own_att |= att;
            bi_att |= att;
            mob_acc += BISHOP_MOB_SWAR[popcount(att & own_mob_a)];
            oth_acc -= ps.kp * uint64_t(CHEBYSHEV_DIST[sq][own_ksq]);
            if (behind_pawns & sq_b) oth_acc += ps.mbp;
            const int32_t same_c = (sq_b & gen::DARK_SQUARES) ? dark_pawns : light_pawns;
            oth_acc -= ps.bp * uint64_t(same_c * bp_mult);
            if (att & e_kzone) {
                ++en_cnt;
                en_wt += wk.kaw_b;
                en_k_cnt += popcount(att & e_kadj);
            }
            if (sq_b & own_out) {
                const int rr = IS_W ? (sq >> 3) : (7 - (sq >> 3));
                out_acc += OUTPOST_BI_SWAR[rr];
            }
            if (sq_b & LONG_DIAG) {
                const Bitboard bc_att = bishop_attacks(sq, all_pawns) & CENTER_SQ;
                if (more_than_one(bc_att)) oth_acc += ps.ldb;
            }
        }
    }

    const int kf = own_ksq & 7;
    const uint64_t castled_rook_pen = (castling & CR_MASK) ? ps.tr : (ps.tr * 2ULL);
    for (Bitboard t = rk_bb; t; t &= t - 1) {
        const int sq = lsb(t);
        const Bitboard sq_b = t & (~t + 1ULL);
        Bitboard att = rook_attacks(sq, rk_xray);
        if (own_pin & sq_b) att &= LINE_BB[own_ksq][sq];
        own_att2 |= own_att & att;
        own_att |= att;
        rk_att |= att;
        const int32_t moves = popcount(att & own_mob_a);
        mob_acc += ROOK_MOB_SWAR[moves];
        const int rf = sq & 7;
        if (moves <= 3 && (own_pawns & FILE_MASKS[rf]) && ((kf < 4) == (rf < kf)))
            oth_acc -= castled_rook_pen;
        if (q_all_bb & FILE_MASKS[rf]) oth_acc += ps.rqf;
        if (att & e_kzone) {
            ++en_cnt;
            en_wt += wk.kaw_r;
            en_k_cnt += popcount(att & e_kadj);
        }
    }

    for (Bitboard t = qn_bb; t; t &= t - 1) {
        const int sq = lsb(t);
        const Bitboard sq_b = t & (~t + 1ULL);
        Bitboard att = queen_attacks(sq, all_occ);
        if (own_pin & sq_b) att &= LINE_BB[own_ksq][sq];
        own_att2 |= own_att & att;
        own_att |= att;
        qn_att |= att;
        mob_acc += QUEEN_MOB_SWAR[popcount(att & own_mob_a)];
        if (att & e_kzone) {
            ++en_cnt;
            en_wt += wk.kaw_q;
            en_k_cnt += popcount(att & e_kadj);
        }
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

    int32_t mob_mg = 0, mob_eg = 0, oth_mg = 0, oth_eg = 0, mg_o = 0, eg_o = 0;
    unpack_swar(mob_acc, mob_mg, mob_eg);
    unpack_swar(oth_acc, oth_mg, oth_eg);
    unpack_swar(out_acc, mg_o, eg_o);
    out.att = own_att;
    out.att2 = own_att2;
    out.n_att = kn_att;
    out.b_att = bi_att;
    out.r_att = rk_att;
    out.q_att = qn_att;
    out.en_cnt = en_cnt;
    out.en_wt = en_wt;
    out.en_k_cnt = en_k_cnt;
    out.mob_mg = mob_mg + oth_mg;
    out.mob_eg = mob_eg + oth_eg;
    out.mob_mg_pure = mob_mg;
    out.out_mg = mg_o;
    out.out_eg = eg_o;
}

template <bool IS_W>
void eval_side_threats(const EvalWork& wk, int32_t& mg_t, int32_t& eg_t) {
    const Bitboard* pb = wk.pos.pieces;
    const ThreatSwar& ts = wk.ctx.ts;
    constexpr int OFF = IS_W ? 0 : 6;
    constexpr int E_OFF = IS_W ? 6 : 0;

    const Bitboard own_p = pb[OFF + PAWN];
    const int own_ksq = IS_W ? wk.w_ksq : wk.b_ksq;
    const SideMobOut& own_m = IS_W ? wk.wm : wk.bm;
    const SideMobOut& ene_m = IS_W ? wk.bm : wk.wm;
    const Bitboard own_kn = own_m.n_att;
    const Bitboard own_bi = own_m.b_att;
    const Bitboard own_rk = own_m.r_att;
    const Bitboard own_mob_a = IS_W ? wk.w_ma : wk.b_ma;
    const Bitboard own_s = IS_W ? wk.w_safe : wk.b_safe;
    const Bitboard e_pa = IS_W ? wk.b_pa : wk.w_pa;
    const Bitboard e_np = IS_W ? wk.b_non_p : wk.w_non_p;
    const Bitboard e_str = IS_W ? wk.b_str : wk.w_str;
    const Bitboard e_wk = IS_W ? wk.b_wk : wk.w_wk;
    const Bitboard all_occ = wk.all_occ;

    uint64_t thr_acc = 0;

    const Bitboard safe_p = own_p & own_s;
    const Bitboard safe_pa = IS_W ? (((safe_p & NOT_A_FILE) << 7) | ((safe_p & NOT_H_FILE) << 9))
                                  : (((safe_p & NOT_H_FILE) >> 7) | ((safe_p & NOT_A_FILE) >> 9));
    const Bitboard sp_sq = safe_pa & e_np;
    if (sp_sq) thr_acc += ts.safe_pawn * uint64_t(popcount(sp_sq));

    const Bitboard minor_thr = (own_m.n_att | own_m.b_att) & ((e_np & e_str) | e_wk);
    if (minor_thr) {
        for (int pt = 0; pt < 5; ++pt)
            thr_acc += ts.minor_thr[pt] * uint64_t(popcount(minor_thr & pb[E_OFF + pt]));
    }
    const Bitboard rook_thr = own_m.r_att & e_wk;
    if (rook_thr) {
        for (int pt = 0; pt < 5; ++pt)
            thr_acc += ts.rook_thr[pt] * uint64_t(popcount(rook_thr & pb[E_OFF + pt]));
    }

    if (KING_ATTACKS[own_ksq] & e_wk) thr_acc += ts.king_thr;

    const Bitboard hanging = e_wk & (~ene_m.att | (e_np & own_m.att2));
    if (hanging) thr_acc += ts.hanging * uint64_t(popcount(hanging));

    if (ts.has_restricted) {
        const Bitboard restr = ene_m.att & ~e_str & own_m.att;
        if (restr) thr_acc += ts.restricted * uint64_t(popcount(restr));
    }

    Bitboard pa;
    if constexpr (IS_W) {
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
    const Bitboard push_thr = pa & e_np;
    if (push_thr) thr_acc += ts.pawn_push * uint64_t(popcount(push_thr));

    const Bitboard e_q = pb[E_OFF + QUEEN];
    if (e_q && !more_than_one(e_q)) {
        const int eq_sq = lsb(e_q);
        const Bitboard safe_qt = own_mob_a & ~e_str;
        const Bitboard koq = own_kn & KNIGHT_ATTACKS[eq_sq] & safe_qt;
        if (koq) thr_acc += ts.koq * uint64_t(popcount(koq));
        const Bitboard soq_c = safe_qt & own_m.att2;
        Bitboard soq = 0;
        if (own_bi & BISHOP_RAYS[eq_sq] & soq_c) soq |= own_bi & bishop_attacks(eq_sq, all_occ) & soq_c;
        if (own_rk & ROOK_RAYS[eq_sq] & soq_c) soq |= own_rk & rook_attacks(eq_sq, all_occ) & soq_c;
        if (soq) thr_acc += ts.soq * uint64_t(popcount(soq));
    }

    unpack_swar(thr_acc, mg_t, eg_t);
}

template <bool IS_W>
int32_t eval_side_ks_danger(const EvalWork& wk, int32_t att_c, int32_t p_cnt,
                            int32_t fa, int32_t fd, int32_t mg_md, int32_t mg_sh, bool k_ndef
#ifdef USE_HCE_REDESIGN
                            , Bitboard& out_all_sc
#endif
#ifdef HAS_HCE_V8_STRUCTURAL
                            , Bitboard& out_q_sc
#endif
                            ) {
    const Bitboard* pb = wk.pos.pieces;
    const int32_t* ew = wk.ew;
    constexpr int OFF = IS_W ? 0 : 6;
    constexpr int E_OFF = IS_W ? 6 : 0;

    const int ksq = IS_W ? wk.w_ksq : wk.b_ksq;
    const Bitboard kzone = IS_W ? wk.w_kz : wk.b_kz;
    const SideMobOut& f_m = IS_W ? wk.wm : wk.bm;
    const SideMobOut& e_m = IS_W ? wk.bm : wk.wm;
    const Bitboard f_q = pb[OFF + QUEEN];
    const Bitboard e_q = pb[E_OFF + QUEEN];
    const Bitboard e_r = pb[E_OFF + ROOK];
    const Bitboard e_occ = wk.pos.occ[IS_W ? 1 : 0];
    const Bitboard all_occ = wk.all_occ;

    const Bitboard occ_xray = all_occ ^ f_q;
    const Bitboard r_rays = (ROOK_RAYS[ksq] & (e_m.r_att | e_m.q_att)) ? rook_attacks(ksq, occ_xray) : 0ULL;
    const Bitboard b_rays = (BISHOP_RAYS[ksq] & (e_m.b_att | e_m.q_att)) ? bishop_attacks(ksq, occ_xray) : 0ULL;

    const Bitboard weak = e_m.att & ~f_m.att2 & (~f_m.att | KING_ATTACKS[ksq] | f_m.q_att);
    const Bitboard safe = ~e_occ & (~f_m.att | (weak & e_m.att2));
    int32_t sc_units = 0;
    Bitboard unsafe_chk = 0;

    const Bitboard r_sc = r_rays & safe & e_m.r_att;
    if (r_sc) sc_units += ew[EW_SAFE_CHECK_ROOK];
    else unsafe_chk |= r_rays & e_m.r_att;
    const Bitboard q_sc = (r_rays | b_rays) & safe & e_m.q_att & ~f_m.q_att & ~r_sc;
    if (q_sc) sc_units += ew[EW_SAFE_CHECK_QUEEN];
    const Bitboard b_sc = b_rays & safe & e_m.b_att & ~q_sc;
    if (b_sc) sc_units += ew[EW_SAFE_CHECK_BISHOP];
    else unsafe_chk |= b_rays & e_m.b_att;
    const Bitboard n_chk = KNIGHT_ATTACKS[ksq] & e_m.n_att;
    if (n_chk & safe) sc_units += ew[EW_SAFE_CHECK_KNIGHT];
    else unsafe_chk |= n_chk;
#ifdef USE_HCE_REDESIGN
    out_all_sc = r_sc | q_sc | b_sc | (n_chk & safe);
#endif
#ifdef HAS_HCE_V8_STRUCTURAL
    out_q_sc = q_sc;
#endif

    const int32_t flank_t = int32_t(floor_div_const<128>(
        floor_div_const<gen::KING_FLANK_ATTACK_DEN>(int64_t(ew[EW_KING_FLANK_ATTACK_NUM]) * fa * fa) * 100));
    const int32_t flank_dt = int32_t(floor_div_const<128>(int64_t(ew[EW_KING_FLANK_DEFENSE_MULT]) * fd * 100));
    int32_t kd = att_c * e_m.en_wt + sc_units +
                 ew[EW_KING_DANGER_WEAK_SQ] * popcount(kzone & weak) +
                 ew[EW_KING_DANGER_UNSAFE_CHECK] * popcount(unsafe_chk) +
                 ew[EW_KING_DANGER_ATTACK_ON_KING_SQ] * e_m.en_k_cnt +
                 ew[EW_KING_DANGER_BLOCKERS] * p_cnt +
                 flank_t + mg_md -
                 int32_t((int64_t(ew[EW_KING_SHELTER_FEEDBACK_NUM]) * mg_sh) / gen::KING_SHELTER_FEEDBACK_DEN) -
                 flank_dt + ew[EW_KING_DANGER_OFFSET];
    if (k_ndef) kd -= ew[EW_KING_DANGER_KNIGHT_DEF];
    if (!e_q) kd -= e_r ? ew[EW_KING_DANGER_NO_QUEEN] : ew[EW_KING_DANGER_NO_QUEEN_ROOKLESS];
    return kd;
}

inline int32_t evaluate_space(const Position& pos, Bitboard w_att, Bitboard b_att,
                              Bitboard w_pa, Bitboard b_pa, const int32_t counts[12],
                              int32_t npm, const EvalContext& ctx) {
    if (npm < ctx.space_threshold) return 0;
    const Bitboard wp = pos.pieces[0], bp = pos.pieces[6];
    const Bitboard w_safe = 0x000000003C3C3C00ULL & ~wp & ~b_pa;
    const Bitboard b_safe = 0x003C3C3C00000000ULL & ~bp & ~w_pa;
    Bitboard w_behind = wp | (wp >> 8);
    w_behind |= w_behind >> 16;
    Bitboard b_behind = bp | (bp << 8);
    b_behind |= b_behind << 16;
    const int32_t w_b = popcount(w_safe) + popcount(w_behind & w_safe & ~b_att);
    const int32_t b_b = popcount(b_safe) + popcount(b_behind & b_safe & ~w_att);
    const int32_t w_w = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
    const int32_t b_w = counts[6] + counts[7] + counts[8] + counts[9] + counts[10];
    const uint64_t sr = ctx.space_recip;
    const uint64_t w_num = uint64_t(w_b) * uint64_t(w_w) * uint64_t(w_w);
    const uint64_t b_num = uint64_t(b_b) * uint64_t(b_w) * uint64_t(b_w);
    return int32_t((w_num * sr) >> 40) - int32_t((b_num * sr) >> 40);
}

inline void compute_initiative(int32_t mg, int32_t eg, const Position& pos, int32_t passed_cnt,
                               int32_t pawn_cnt, int w_ksq, int b_ksq, const EvalContext& ctx,
                               int32_t npm, int32_t& mg_out, int32_t& eg_out) {
    const int32_t* ew = ctx.ew;
    const int wf = w_ksq & 7, bf = b_ksq & 7, wr = w_ksq >> 3, br = b_ksq >> 3;
    const int32_t outflank = std::abs(wf - bf) - std::abs(wr - br);
    const int32_t inf_v = (wr > 3 || br < 4) ? 1 : 0;
    const Bitboard pawns = pos.pieces[0] | pos.pieces[6];
    const bool both_fl = (pawns & gen::QUEEN_SIDE_BB) && (pawns & gen::KING_SIDE_BB);
    const int32_t both_v = both_fl ? 1 : 0;
    const int32_t unwin_v = (passed_cnt == 0 && outflank < 0 && !both_fl) ? 1 : 0;

    const int32_t mg_c = gen::INITIATIVE_PASSED_WEIGHT_MG * passed_cnt +
                         gen::INITIATIVE_PAWN_WEIGHT_MG * pawn_cnt +
                         gen::INITIATIVE_OUTFLANKING_WEIGHT_MG * outflank +
                         gen::INITIATIVE_INFILTRATION_WEIGHT_MG * inf_v +
                         gen::INITIATIVE_BOTH_FLANKS_WEIGHT_MG * both_v -
                         gen::INITIATIVE_ALMOST_UNWIN_WEIGHT_MG * unwin_v +
                         ctx.init_mg_base;
    const int32_t no_npm_v = npm == 0 ? 1 : 0;
    const int32_t eg_c = ew[EW_INITIATIVE_PASSED_WEIGHT_EG] * passed_cnt +
                         ew[EW_INITIATIVE_PAWN_WEIGHT_EG] * pawn_cnt +
                         gen::INITIATIVE_OUTFLANKING_WEIGHT_EG * outflank +
                         gen::INITIATIVE_INFILTRATION_WEIGHT_EG * inf_v +
                         gen::INITIATIVE_BOTH_FLANKS_WEIGHT_EG * both_v +
                         gen::INITIATIVE_NO_NPM_WEIGHT_EG * no_npm_v -
                         gen::INITIATIVE_ALMOST_UNWIN_WEIGHT_EG * unwin_v +
                         ew[EW_INITIATIVE_OFFSET_EG];
    const int32_t mg_s = mg > 0 ? 1 : (mg < 0 ? -1 : 0);
    const int32_t eg_s = eg > 0 ? 1 : (eg < 0 ? -1 : 0);
    mg_out = mg_s * std::max(std::min(mg_c, 0), -std::abs(mg));
    eg_out = eg_s * std::max(eg_c, -std::abs(eg));
}

inline int32_t apply_rule50_damping(int32_t value, int32_t rule50) {
    if (rule50 <= 0) return value;
    const int64_t v = value;
    return int32_t(v - (v * rule50) / gen::EVAL_RULE50_DAMPING_DIV);
}

inline int32_t finish_tapered_eval(const Position& pos, int32_t phase, int32_t mg_score, int32_t eg_score,
                                   int32_t c0, int32_t c1, int32_t c2, int32_t c3, int32_t c4,
                                   int32_t c6, int32_t c7, int32_t c8, int32_t c9, int32_t c10,
                                   int w_ksq, int b_ksq, int32_t tempo) {
    const int32_t rule50 = pos.halfmove;
    const int32_t w_mm = c1 + c2 + c3 + c4, b_mm = c7 + c8 + c9 + c10;
    const int32_t p_strong = eg_score > 0 ? c0 : c6;
    int32_t eg_t;
#ifdef USE_HCE_REDESIGN
    if ((w_mm > 2 || b_mm > 2) && p_strong >= 4 && rule50 <= 12 && (c2 != 1 || c8 != 1)) {
        eg_t = eg_score;
    } else {
        const int32_t sf = hce_redesign::get_redesign_scale_factor(
            pos, eg_score, c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, w_ksq, b_ksq);
        eg_t = sf != gen::SCALE_FACTOR_NORMAL ? int32_t((int64_t(eg_score) * sf) / 64) : eg_score;
    }
    const int32_t final_sc = int32_t(
        (int64_t(mg_score) * phase * gen::MG_TAPER_SCALE +
         int64_t(eg_t) * (gen::MAX_PHASE - phase) * gen::EG_TAPER_SCALE) / (128 * 100));
#else
    if ((w_mm > 1 || b_mm > 1) && p_strong >= 4 && rule50 <= 12 && (c2 != 1 || c8 != 1)) {
        eg_t = eg_score;
    } else {
        const int32_t sf = get_endgame_scale_factor(pos, eg_score, c0, c1, c2, c3, c4,
                                                    c6, c7, c8, c9, c10, w_ksq, b_ksq);
        eg_t = sf != gen::SCALE_FACTOR_NORMAL ? int32_t((int64_t(eg_score) * sf) / 64) : eg_score;
    }
    const int32_t final_sc = int32_t((int64_t(mg_score) * phase + int64_t(eg_t) * (gen::MAX_PHASE - phase)) / 128);
#endif
    int32_t val = (pos.side == WHITE ? final_sc : -final_sc) + tempo;
    val = apply_rule50_damping(val, rule50);
    if (val >= gen::VALUE_KNOWN_WIN) return gen::VALUE_KNOWN_WIN - 1;
    if (val <= -gen::VALUE_KNOWN_WIN) return -gen::VALUE_KNOWN_WIN + 1;
    return val;
}

EvalResult evaluate_core(const Position& pos, EvalContext& ctx, bool lazy, bool use_cache,
                         int32_t lazy_thr, bool lazy_tempo, bool return_blockers) {
    PROF_SCOPE(PROF_EVAL_TOTAL);
    if (__builtin_expect(!ctx.eval_cache.entries, 0)) ctx.ensure_tables();
    const bool do_cache = (!lazy && use_cache);
    if (do_cache) {
        const EvalCacheEntry& ce = ctx.eval_cache.entries[pos.key & EVAL_CACHE_MASK];
        if (ce.valid && ce.key == pos.key && ce.halfmove == uint8_t(pos.halfmove)) {
            PROF_COUNT_HIT(PROF_EVAL_CACHE_HIT);
            if (return_blockers || ce.pinned_w == gen::PINNED_UNCOMPUTED_SENTINEL)
                return {ce.score, ce.pinned_w, ce.pinned_b};
            return {ce.score, ce.pinned_w & pos.occ[0], ce.pinned_b & pos.occ[1]};
        }
        PROF_COUNT_HIT(PROF_EVAL_CACHE_MISS);
    }

    const int32_t* ew = ctx.ew;
    const Bitboard* pb = pos.pieces;
    const Bitboard wp = pb[0], wn = pb[1], wb = pb[2], wr = pb[3], wq = pb[4], wk_bb = pb[5];
    const Bitboard bp = pb[6], bn = pb[7], bb = pb[8], br = pb[9], bq = pb[10], bk_bb = pb[11];
    const Bitboard w_nk = pos.occ[0] ^ wk_bb;
    const Bitboard b_nk = pos.occ[1] ^ bk_bb;

    if (!more_than_one(w_nk) || !more_than_one(b_nk)) {
        int32_t sp_sc = 0;
        if (evaluate_special_endgame(pos,
                                     gen::MG_MATERIAL_VALUES[0], ew[EW_MAT_N_MG], ew[EW_MAT_B_MG],
                                     ew[EW_MAT_R_MG], ew[EW_MAT_Q_MG],
                                     gen::EG_MATERIAL_VALUES[0], ew[EW_MAT_N_EG], ew[EW_MAT_B_EG],
                                     ew[EW_MAT_R_EG], ew[EW_MAT_Q_EG], sp_sc)) {
            return store_and_return(pos, ctx, do_cache, pos.side == WHITE ? sp_sc : -sp_sc,
                                    gen::PINNED_UNCOMPUTED_SENTINEL, gen::PINNED_UNCOMPUTED_SENTINEL);
        }
    }

    const int w_ksq = wk_bb ? lsb(wk_bb) : 0;
    const int b_ksq = bk_bb ? lsb(bk_bb) : 0;
    const int32_t c0 = popcount(wp), c1 = popcount(wn), c2 = popcount(wb), c3 = popcount(wr), c4 = popcount(wq);
    const int32_t c6 = popcount(bp), c7 = popcount(bn), c8 = popcount(bb), c9 = popcount(br), c10 = popcount(bq);
    const int32_t counts[12] = {c0, c1, c2, c3, c4, 1, c6, c7, c8, c9, c10, 1};

    int32_t psqt_mg = 0, psqt_eg = 0;
    unpack_swar(pos.psqt, psqt_mg, psqt_eg);
    MaterialResult mat;
    {
        PROF_SCOPE(PROF_EVAL_MAT);
        mat = probe_material_table_sig(c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, ew, ctx.ew_sig, ctx.material_table);
    }
    int32_t mg_score = psqt_mg + mat.mg_val;
    int32_t eg_score = psqt_eg + mat.eg_val;
    if (__builtin_expect(ctx.contempt_mg != 0 || ctx.contempt_eg != 0, 0)) {
        mg_score += ctx.contempt_mg;
        eg_score += ctx.contempt_eg;
    }

    if (lazy) {
        return {finish_tapered_eval(pos, mat.phase, mg_score, eg_score, c0, c1, c2, c3, c4,
                                    c6, c7, c8, c9, c10, w_ksq, b_ksq, 0),
                gen::PINNED_UNCOMPUTED_SENTINEL, gen::PINNED_UNCOMPUTED_SENTINEL};
    }

    PawnEvalResult pr;
    {
        PROF_SCOPE(PROF_EVAL_PAWN);
        pr = evaluate_pawn_structure_kings(pos, w_ksq, b_ksq, ctx.pawn_table, ew);
    }
    mg_score += pr.mg;
    eg_score += pr.eg;

    if (std::abs((mg_score + eg_score) / 2) > lazy_thr + int32_t(floor_div_const<64>(mat.npm))) {
        return store_and_return(pos, ctx, do_cache,
                                finish_tapered_eval(pos, mat.phase, mg_score, eg_score, c0, c1, c2, c3, c4,
                                                    c6, c7, c8, c9, c10, w_ksq, b_ksq,
                                                    lazy_tempo ? ew[EW_TEMPO_BONUS] : 0),
                                gen::PINNED_UNCOMPUTED_SENTINEL, gen::PINNED_UNCOMPUTED_SENTINEL);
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

    EvalWork wk{pos, ctx, ew};
    wk.all_occ = all_occ;
    wk.all_pawns = all_pawns;
    wk.bishop_xray_occ = all_occ ^ wq ^ bq;
    wk.w_rk_xray = wk.bishop_xray_occ ^ wr;
    wk.b_rk_xray = wk.bishop_xray_occ ^ br;
    wk.q_all = wq | bq;
    wk.w_pa = w_pa;
    wk.b_pa = b_pa;
    wk.w_dpa = w_dpa;
    wk.b_dpa = b_dpa;
    wk.w_out = 0x0000FFFFFF000000ULL & w_pa & ~pr.b_span;
    wk.b_out = 0x000000FFFFFF0000ULL & b_pa & ~pr.w_span;
    wk.w_blk = king_blockers_inline(wk_bb, w_ksq, all_occ, bb, br, bq);
    wk.b_blk = king_blockers_inline(bk_bb, b_ksq, all_occ, wb, wr, wq);
    wk.w_pin = wk.w_blk & w_occ;
    wk.b_pin = wk.b_blk & b_occ;
    wk.w_ma = ~(b_pa | w_blk_low | wq | wk_bb | wk.w_blk);
    wk.b_ma = ~(w_pa | b_blk_low | bq | bk_bb | wk.b_blk);
    wk.w_k_adj = KING_ATTACKS[w_ksq];
    wk.b_k_adj = KING_ATTACKS[b_ksq];
    wk.w_kz = w_raw_kz & ~w_dpa;
    wk.b_kz = b_raw_kz & ~b_dpa;
    wk.w_ksq = w_ksq;
    wk.b_ksq = b_ksq;
    wk.w_blk_c = wb ? popcount(wp & all_shr8 & CENTER_FILES) : 0;
    wk.b_blk_c = bb ? popcount(bp & all_shl8 & CENTER_FILES) : 0;
    wk.w_pawn_cnt = c0;
    wk.b_pawn_cnt = c6;
    wk.kaw_n = ew[EW_KING_ATTACK_WEIGHT_N];
    wk.kaw_b = ew[EW_KING_ATTACK_WEIGHT_B];
    wk.kaw_r = ew[EW_KING_ATTACK_WEIGHT_R];
    wk.kaw_q = ew[EW_KING_ATTACK_WEIGHT_Q];

    {
        PROF_SCOPE(PROF_EVAL_MOB);
        eval_side_mob_att<true>(wk, wk.wm);
        eval_side_mob_att<false>(wk, wk.bm);
    }

    const int32_t mg_mob = wk.wm.mob_mg - wk.bm.mob_mg, eg_mob = wk.wm.mob_eg - wk.bm.mob_eg;
    const int32_t mg_out = wk.wm.out_mg - wk.bm.out_mg, eg_out = wk.wm.out_eg - wk.bm.out_eg;
    const int32_t mg_mob_p = wk.wm.mob_mg_pure - wk.bm.mob_mg_pure;
    const int32_t w_att_cnt = popcount(w_raw_kz & b_pa) + wk.bm.en_cnt;
    const int32_t b_att_cnt = popcount(b_raw_kz & w_pa) + wk.wm.en_cnt;

    wk.w_non_p = w_nk ^ wp;
    wk.b_non_p = b_nk ^ bp;
    wk.w_str = w_pa | (wk.wm.att2 & ~wk.bm.att2);
    wk.b_str = b_pa | (wk.bm.att2 & ~wk.wm.att2);
    wk.w_wk = (wp | wk.w_non_p) & wk.bm.att & ~wk.w_str;
    wk.b_wk = (bp | wk.b_non_p) & wk.wm.att & ~wk.b_str;
    wk.w_safe = ~wk.bm.att | wk.wm.att;
    wk.b_safe = ~wk.wm.att | wk.bm.att;

    int32_t w_mg_t = 0, w_eg_t = 0, b_mg_t = 0, b_eg_t = 0;
    {
        PROF_SCOPE(PROF_EVAL_THREATS);
        eval_side_threats<true>(wk, w_mg_t, w_eg_t);
        eval_side_threats<false>(wk, b_mg_t, b_eg_t);
    }
    const int32_t mg_thr = w_mg_t - b_mg_t, eg_thr = w_eg_t - b_eg_t;

    const Bitboard w_flank = gen::KING_FLANKS[w_ksq & 7], b_flank = gen::KING_FLANKS[b_ksq & 7];
    const Bitboard w_fa_mask = w_flank & 0x000000FFFFFFFFFFULL;
    const Bitboard b_fa_mask = b_flank & 0xFFFFFFFFFF000000ULL;
    const Bitboard w_b1 = wk.bm.att & w_fa_mask, b_b1 = wk.wm.att & b_fa_mask;
    const int32_t w_fatt = popcount(w_b1) + popcount(w_b1 & wk.bm.att2);
    const int32_t w_fdef = popcount(wk.wm.att & w_fa_mask);
    const int32_t b_fatt = popcount(b_b1) + popcount(b_b1 & wk.wm.att2);
    const int32_t b_fdef = popcount(wk.bm.att & b_fa_mask);
    const bool w_ndef = (wk.wm.n_att & wk.w_k_adj) != 0, b_ndef = (wk.bm.n_att & wk.b_k_adj) != 0;
    const int32_t w_pin_c = popcount(wk.w_blk), b_pin_c = popcount(wk.b_blk);

    int32_t w_danger = 0, b_danger = 0;
#ifdef USE_HCE_REDESIGN
    Bitboard w_all_sc = 0, b_all_sc = 0;
#ifdef HAS_HCE_V8_STRUCTURAL
    Bitboard w_q_sc = 0, b_q_sc = 0;
#endif
    {
        PROF_SCOPE(PROF_EVAL_KS);
#ifdef HAS_HCE_V8_STRUCTURAL
        w_danger = eval_side_ks_danger<true>(wk, w_att_cnt, w_pin_c, w_fatt, w_fdef, -mg_mob_p, pr.w_sh_mg, w_ndef, w_all_sc, w_q_sc);
        b_danger = eval_side_ks_danger<false>(wk, b_att_cnt, b_pin_c, b_fatt, b_fdef, mg_mob_p, pr.b_sh_mg, b_ndef, b_all_sc, b_q_sc);
#else
        w_danger = eval_side_ks_danger<true>(wk, w_att_cnt, w_pin_c, w_fatt, w_fdef, -mg_mob_p, pr.w_sh_mg, w_ndef, w_all_sc);
        b_danger = eval_side_ks_danger<false>(wk, b_att_cnt, b_pin_c, b_fatt, b_fdef, mg_mob_p, pr.b_sh_mg, b_ndef, b_all_sc);
#endif
    }
#else
    {
        PROF_SCOPE(PROF_EVAL_KS);
        w_danger = eval_side_ks_danger<true>(wk, w_att_cnt, w_pin_c, w_fatt, w_fdef, -mg_mob_p, pr.w_sh_mg, w_ndef);
        b_danger = eval_side_ks_danger<false>(wk, b_att_cnt, b_pin_c, b_fatt, b_fdef, mg_mob_p, pr.b_sh_mg, b_ndef);
    }
#endif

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

    const int32_t pawnless_mg = ew[EW_PAWNLESS_FLANK_MG], pawnless_eg = ew[EW_PAWNLESS_FLANK_EG];
    const int32_t fatt_mg = ew[EW_FLANK_ATTACKS_MG], fatt_eg = ew[EW_FLANK_ATTACKS_EG];
    const int32_t w_ext_mg = fatt_mg * w_fatt + (!(all_pawns & w_flank) ? pawnless_mg : 0);
    const int32_t w_ext_eg = fatt_eg * w_fatt + (!(all_pawns & w_flank) ? pawnless_eg : 0);
    const int32_t b_ext_mg = fatt_mg * b_fatt + (!(all_pawns & b_flank) ? pawnless_mg : 0);
    const int32_t b_ext_eg = fatt_eg * b_fatt + (!(all_pawns & b_flank) ? pawnless_eg : 0);

    const int32_t mg_ks = (pr.w_sh_mg + w_ext_mg - w_pen_mg) - (pr.b_sh_mg + b_ext_mg - b_pen_mg);
    int32_t eg_ks = int32_t((int64_t((pr.w_sh_eg + w_ext_eg - w_pen_eg) - (pr.b_sh_eg + b_ext_eg - b_pen_eg)) *
                             ew[EW_EG_SAFETY_SCALE]) / 100);
    const int32_t kp_dist_eg = ew[EW_KING_PAWN_DIST_PENALTY_EG];
    eg_ks += side_king_pawn_prox(wp, w_ksq, kp_dist_eg) - side_king_pawn_prox(bp, b_ksq, kp_dist_eg);

    int32_t passed_cnt = 0;
    if (pr.w_passed | pr.b_passed) {
        PROF_SCOPE(PROF_EVAL_PASSED);
        int32_t mg_pass = 0, eg_pass = 0;
        evaluate_passed_pawns(wk, pr.w_passed, pr.b_passed, mg_pass, eg_pass, passed_cnt);
        mg_score += mg_pass;
        eg_score += eg_pass;
    }

    int32_t mg_coord = 0, eg_coord = 0;
    {
        PROF_SCOPE(PROF_EVAL_COORD);
        evaluate_piece_coordination(pos, counts, ew, mg_coord, eg_coord);
    }
    mg_score += mg_mob + mg_out + mg_thr + mg_ks + mg_coord;
    eg_score += eg_mob + eg_out + eg_thr + eg_ks + eg_coord;
    mg_score += evaluate_space(pos, wk.wm.att, wk.bm.att, w_pa, b_pa, counts, mat.npm, ctx);
#ifdef USE_HCE_REDESIGN
    {
        const int32_t w_npm = c1 * ew[EW_MAT_N_MG] + c2 * ew[EW_MAT_B_MG] + c3 * ew[EW_MAT_R_MG] + c4 * ew[EW_MAT_Q_MG];
        const int32_t b_npm = c7 * ew[EW_MAT_N_MG] + c8 * ew[EW_MAT_B_MG] + c9 * ew[EW_MAT_R_MG] + c10 * ew[EW_MAT_Q_MG];
        const hce_redesign::ExtraSideInput w_in{
            wk.wm.att, wk.wm.att2, wk.wm.n_att, wk.wm.b_att, wk.wm.r_att, wk.wm.q_att,
            wk.w_out, w_pa, pr.w_passed, w_fatt, w_all_sc};
        const hce_redesign::ExtraSideInput b_in{
            wk.bm.att, wk.bm.att2, wk.bm.n_att, wk.bm.b_att, wk.bm.r_att, wk.bm.q_att,
            wk.b_out, b_pa, pr.b_passed, b_fatt, b_all_sc};
        hce_redesign::ExtraFeatureVec ef{};
        hce_redesign::compute_extra_features(pos, w_ksq, b_ksq, w_in, b_in, w_npm, b_npm, ef);
        for (int i = 0; i < hce_redesign::EF_COUNT; ++i) {
            if (gen::EXTRA_MG_WEIGHTS[i] != 0) mg_score += ef.v[i] * gen::EXTRA_MG_WEIGHTS[i];
            if (gen::EXTRA_EG_WEIGHTS[i] != 0) eg_score += ef.v[i] * gen::EXTRA_EG_WEIGHTS[i];
        }
#ifdef HAS_HCE_V8_STRUCTURAL
        const hce_v8::V8SideInput w_v8{
            wk.wm.att, wk.wm.att2, wk.wm.n_att, wk.wm.b_att, wk.wm.r_att, wk.wm.q_att,
            wk.w_out, w_pa, pr.w_passed, wk.w_pin, wk.w_wk, wk.w_non_p, w_q_sc, w_att_cnt, w_fatt};
        const hce_v8::V8SideInput b_v8{
            wk.bm.att, wk.bm.att2, wk.bm.n_att, wk.bm.b_att, wk.bm.r_att, wk.bm.q_att,
            wk.b_out, b_pa, pr.b_passed, wk.b_pin, wk.b_wk, wk.b_non_p, b_q_sc, b_att_cnt, b_fatt};
        hce_v8::eval_v8_add_scores(pos, w_ksq, b_ksq, w_v8, b_v8, c0 + c6, mg_score, eg_score);
#endif
    }
#endif

    int32_t mg_init = 0, eg_init = 0;
    compute_initiative(mg_score, eg_score, pos, passed_cnt, c0 + c6, w_ksq, b_ksq, ctx, mat.npm, mg_init, eg_init);
    mg_score += mg_init;
    eg_score += eg_init;

    const int32_t final_score = finish_tapered_eval(pos, mat.phase, mg_score, eg_score,
                                                    c0, c1, c2, c3, c4, c6, c7, c8, c9, c10,
                                                    w_ksq, b_ksq, ew[EW_TEMPO_BONUS]);
    const EvalResult stored = store_and_return(pos, ctx, do_cache, final_score, wk.w_blk, wk.b_blk);
    if (return_blockers) return stored;
    return {final_score, wk.w_pin, wk.b_pin};
}

}  // namespace

EvalResult evaluate(const Position& pos, EvalContext& ctx, bool lazy, bool use_cache) {
    return evaluate_core(pos, ctx, lazy, use_cache, gen::LAZY_EVAL_THRESHOLD, false, false);
}

EvalResult evaluate_for_search(const Position& pos, EvalContext& ctx) {
    return evaluate_core(pos, ctx, false, true, 700, true, true);
}
