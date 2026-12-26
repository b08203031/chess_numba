#include "see.h"

#include <algorithm>
#include <cstdlib>

#include "bitboard.h"
#include "profiler.h"
#include "tables_generated.h"

namespace {

inline Bitboard sliding_attacks(int sq, Bitboard occ, bool is_diag) {
    return is_diag ? bishop_attacks(sq, occ) : rook_attacks(sq, occ);
}

inline Bitboard all_attackers_for_see(int sq, Bitboard occ, const Bitboard* pb, Bitboard sliders_diag,
                                      Bitboard sliders_orth) {
    Bitboard attackers = (PAWN_ATTACKS[WHITE][sq] & pb[PAWN]) | (PAWN_ATTACKS[BLACK][sq] & pb[6 + PAWN]) |
                         (KNIGHT_ATTACKS[sq] & (pb[KNIGHT] | pb[6 + KNIGHT])) |
                         (KING_ATTACKS[sq] & (pb[KING] | pb[6 + KING]));
    if (sliders_diag & BISHOP_RAYS[sq]) attackers |= bishop_attacks(sq, occ) & sliders_diag;
    if (sliders_orth & ROOK_RAYS[sq]) attackers |= rook_attacks(sq, occ) & sliders_orth;
    return attackers;
}

inline int lva_and_remove(Bitboard attackers, const Bitboard* pb, int side, int32_t& val, Bitboard& bb_out) {
    const int off = side == WHITE ? 0 : 6;
    for (int pt = 0; pt < 6; ++pt) {
        const Bitboard subset = attackers & pb[pt + off];
        if (subset) {
            val = gen::SEE_PIECE_VALUES[pt];
            bb_out = subset & (~subset + 1ULL);
            return pt;
        }
    }
    val = 0;
    bb_out = 0;
    return -1;
}

[[gnu::noinline]] Bitboard filter_pinned_attackers_slow(Bitboard stm_attackers, Bitboard pinned_mask, Bitboard king_bb, int to_sq,
                                                      Bitboard occupied, Bitboard initial_occ, const Bitboard* occ_bbs,
                                                      int current_side, Bitboard sliders_diag, Bitboard sliders_orth) {
    if (!king_bb) return stm_attackers & ~pinned_mask;
    const int king_sq = lsb(king_bb);
    Bitboard off_ray = stm_attackers & pinned_mask & ~LINE_BB[king_sq][to_sq];
    if (!off_ray) return stm_attackers;

    const Bitboard removed_occ = initial_occ ^ occupied;
    const Bitboard opp_occ = occ_bbs[1 - current_side] & occupied;
    for (; off_ray; off_ray &= off_ray - 1) {
        const int p_sq = lsb(off_ray);
        const Bitboard bb_p = sq_bb(p_sq);
        const Bitboard pin_line = LINE_BB[king_sq][p_sq];
        if (!(removed_occ & pin_line)) {
            stm_attackers ^= bb_p;
        } else {
            const bool is_diag = (BISHOP_RAYS[king_sq] & bb_p) != 0;
            const Bitboard enemy_sliders = (is_diag ? sliders_diag : sliders_orth) & opp_occ & pin_line;
            if (enemy_sliders && (sliding_attacks(p_sq, occupied, is_diag) & enemy_sliders))
                stm_attackers ^= bb_p;
        }
    }
    return stm_attackers;
}

inline Bitboard filter_pinned_attackers(Bitboard stm_attackers, Bitboard pinned_mask, Bitboard king_bb, int to_sq,
                                        Bitboard occupied, Bitboard initial_occ, const Bitboard* occ_bbs,
                                        int current_side, Bitboard sliders_diag, Bitboard sliders_orth) {
    if (__builtin_expect(!(stm_attackers & pinned_mask), 1)) return stm_attackers;
    return filter_pinned_attackers_slow(stm_attackers, pinned_mask, king_bb, to_sq, occupied, initial_occ, occ_bbs,
                                        current_side, sliders_diag, sliders_orth);
}

inline int find_pt_side(const Position& pos, int sq, int side) {
    const int pc = pos.mailbox[sq];
    if (pc < 0) return -1;
    const int off = side == WHITE ? 0 : 6;
    return (pc >= off && pc < off + 6) ? pc : -1;
}

inline void see_init_capture(const Position& pos, int from_sq, int to_sq, int attacker_type, int victim_type,
                             int promo_type, int32_t& value, int32_t& attacker_val, bool& is_promo_rank,
                             Bitboard& occupied, Bitboard& initial_occ) {
    initial_occ = pos.occ[2];
    is_promo_rank = (to_sq >= 56 || to_sq < 8);
    bool is_ep = false;
    if (!(initial_occ & sq_bb(to_sq))) {
        if (attacker_type == PAWN && !is_promo_rank && std::abs((from_sq & 7) - (to_sq & 7)) == 1) {
            value = gen::SEE_PIECE_VALUES[PAWN];
            is_ep = true;
        } else {
            value = 0;
        }
    } else if (victim_type == -2) {
        value = 0;
    } else {
        if (victim_type == -1) victim_type = find_pt_side(pos, to_sq, 1 - pos.side);
        if (victim_type >= 0) {
            const int vpt = victim_type >= 6 ? victim_type - 6 : victim_type;
            value = gen::SEE_PIECE_VALUES[vpt];
        } else {
            value = 0;
        }
    }

    attacker_val = gen::SEE_PIECE_VALUES[attacker_type];
    if (attacker_type == PAWN && is_promo_rank) {
        const int p_type = (promo_type >= KNIGHT && promo_type <= QUEEN) ? promo_type : QUEEN;
        const int32_t promo_val = gen::SEE_PIECE_VALUES[p_type];
        value += promo_val - gen::SEE_PIECE_VALUES[PAWN];
        attacker_val = promo_val;
    }

    occupied = initial_occ ^ sq_bb(from_sq);
    if (is_ep) occupied ^= sq_bb((from_sq & 56) | (to_sq & 7));
}

inline Bitboard see_discover_xray(int type_idx, int to_sq, Bitboard occupied, Bitboard attackers,
                                  Bitboard sliders_diag, Bitboard sliders_orth) {
    const uint32_t tbit = 1u << type_idx;
    if ((tbit & 0x15u) && (sliders_diag & BISHOP_RAYS[to_sq]))
        attackers |= bishop_attacks(to_sq, occupied) & sliders_diag;
    if ((tbit & 0x18u) && (sliders_orth & ROOK_RAYS[to_sq]))
        attackers |= rook_attacks(to_sq, occupied) & sliders_orth;
    return attackers;
}

}  // namespace

int32_t see(const Position& pos, int from_sq, int to_sq, Bitboard pinned_w, Bitboard pinned_b,
            int attacker_type, int victim_type, int promo_type) {
    const Bitboard* pb = pos.pieces;
    if (attacker_type == -1) attacker_type = find_pt_side(pos, from_sq, pos.side);
    if (attacker_type == -1) return 0;
    if (attacker_type >= 6) attacker_type -= 6;

    int32_t value = 0, current_attacker_val = 0;
    bool is_promo_rank = false;
    Bitboard occupied = 0, initial_occ = 0;
    see_init_capture(pos, from_sq, to_sq, attacker_type, victim_type, promo_type, value, current_attacker_val,
                     is_promo_rank, occupied, initial_occ);

    int32_t scores[32] = {};
    scores[0] = value;

    const Bitboard sliders_diag = pb[BISHOP] | pb[QUEEN] | pb[BISHOP + 6] | pb[QUEEN + 6];
    const Bitboard sliders_orth = pb[ROOK] | pb[QUEEN] | pb[ROOK + 6] | pb[QUEEN + 6];
    Bitboard attackers = all_attackers_for_see(to_sq, occupied, pb, sliders_diag, sliders_orth);
    int current_side = pos.side;
    int depth = 1;

    while (true) {
        current_side = 1 - current_side;
        attackers &= occupied;
        scores[depth] = current_attacker_val - scores[depth - 1];

        Bitboard stm_attackers = attackers & pos.occ[current_side];
        const Bitboard king_bb = pb[current_side == WHITE ? KING : KING + 6];
        const Bitboard pinned_mask = current_side == WHITE ? pinned_w : pinned_b;
        stm_attackers = filter_pinned_attackers(stm_attackers, pinned_mask, king_bb, to_sq, occupied, initial_occ,
                                                pos.occ, current_side, sliders_diag, sliders_orth);
        if (!stm_attackers) break;

        int32_t val = 0;
        Bitboard bb = 0;
        const int type_idx = lva_and_remove(stm_attackers, pb, current_side, val, bb);
        if (type_idx == PAWN && is_promo_rank) {
            scores[depth] += gen::SEE_PIECE_VALUES[QUEEN] - gen::SEE_PIECE_VALUES[PAWN];
            val = gen::SEE_PIECE_VALUES[QUEEN];
        }
        if (type_idx == KING) {
            if (attackers & pos.occ[1 - current_side]) break;
            val = 0;
        }

        occupied ^= bb;
        attackers = see_discover_xray(type_idx, to_sq, occupied, attackers, sliders_diag, sliders_orth);
        current_attacker_val = val;
        ++depth;
        if (depth >= 32) break;
    }

    while (depth > 1) {
        --depth;
        scores[depth - 1] = -std::max(-scores[depth - 1], scores[depth]);
    }
    return scores[0];
}

[[gnu::noinline]] bool see_ge_promo_slow(const Position& pos, int from_sq, int to_sq, int threshold, Bitboard pinned_w,
                                          Bitboard pinned_b, int attacker_type, int victim_type, int promo_type) {
    const Bitboard* pb = pos.pieces;
    int32_t value = 0, attacker_val = 0;
    bool is_promo_rank = false;
    Bitboard occupied = 0, initial_occ = 0;
    see_init_capture(pos, from_sq, to_sq, attacker_type, victim_type, promo_type, value, attacker_val,
                     is_promo_rank, occupied, initial_occ);

    int32_t swap = value - threshold;
    if (swap < 0) return false;
    swap = attacker_val - swap;
    const int32_t promo_gain = gen::SEE_PIECE_VALUES[QUEEN] - gen::SEE_PIECE_VALUES[PAWN];
    bool has_promo_pawn = false;
    if (is_promo_rank) {
        if (to_sq >= 56)
            has_promo_pawn = (pb[PAWN] & ~sq_bb(from_sq) & PAWN_ATTACKS[WHITE][to_sq]) != 0;
        else
            has_promo_pawn = (pb[6 + PAWN] & ~sq_bb(from_sq) & PAWN_ATTACKS[BLACK][to_sq]) != 0;
    }
    if (swap <= 0 && (!has_promo_pawn || swap + promo_gain <= 0)) return true;

    const int opp = pos.side ^ 1;
    const int o_off = opp * 6;
    const Bitboard opp_pawns = PAWN_ATTACKS[opp][to_sq] & pb[o_off + PAWN] & occupied;
    const Bitboard b_rays = BISHOP_RAYS[to_sq];
    const Bitboard r_rays = ROOK_RAYS[to_sq];
    const Bitboard queens = pb[QUEEN] | pb[6 + QUEEN];
    const Bitboard sliders_diag = queens | pb[BISHOP] | pb[BISHOP + 6];
    const Bitboard sliders_orth = queens | pb[ROOK] | pb[ROOK + 6];
    const Bitboard n_att = KNIGHT_ATTACKS[to_sq] & (pb[KNIGHT] | pb[6 + KNIGHT]);
    const Bitboard k_att = KING_ATTACKS[to_sq] & (pb[KING] | pb[6 + KING]);
    const Bitboard opp_occ_now = pos.occ[opp] & occupied;
    if (!((opp_pawns | ((n_att | k_att | (sliders_diag & b_rays) | (sliders_orth & r_rays)) & opp_occ_now))))
        return true;

    const int us = pos.side;
    Bitboard attackers = opp_pawns | (PAWN_ATTACKS[us][to_sq] & pb[us * 6 + PAWN]) | n_att | k_att;
    if (sliders_diag & b_rays) attackers |= bishop_attacks(to_sq, occupied) & sliders_diag;
    if (sliders_orth & r_rays) attackers |= rook_attacks(to_sq, occupied) & sliders_orth;
    int current_side = us;
    int res = 1;

    while (true) {
        current_side = 1 - current_side;
        attackers &= occupied;
        Bitboard stm_attackers = attackers & pos.occ[current_side];
        const Bitboard pinned_mask = current_side == WHITE ? pinned_w : pinned_b;
        if (__builtin_expect((stm_attackers & pinned_mask) != 0, 0)) {
            const Bitboard king_bb = pb[current_side == WHITE ? KING : KING + 6];
            stm_attackers = filter_pinned_attackers_slow(stm_attackers, pinned_mask, king_bb, to_sq, occupied,
                                                         initial_occ, pos.occ, current_side, sliders_diag, sliders_orth);
        }
        if (!stm_attackers) break;

        res ^= 1;
        int32_t val = 0;
        Bitboard bb = 0;
        const int type_idx = lva_and_remove(stm_attackers, pb, current_side, val, bb);
        if (has_promo_pawn) {
            if (type_idx == PAWN) {
                swap += promo_gain;
                val = gen::SEE_PIECE_VALUES[QUEEN];
            }
            if (swap < (res ^ 1)) return (res ^ 1) != 0;
        }
        if (type_idx == KING) return (attackers & pos.occ[1 - current_side]) ? ((res ^ 1) != 0) : (res != 0);

        swap = val - swap;
        if (swap < res && (!has_promo_pawn || swap + promo_gain < res)) break;

        occupied ^= bb;
        attackers = see_discover_xray(type_idx, to_sq, occupied, attackers, sliders_diag, sliders_orth);
    }

    return res != 0;
}

bool see_ge(const Position& pos, int from_sq, int to_sq, int threshold, Bitboard pinned_w, Bitboard pinned_b,
            int attacker_type, int victim_type, int promo_type) {
    PROF_SCOPE(PROF_SEE_GE);
    const Bitboard* pb = pos.pieces;
    if (__builtin_expect(attacker_type == -1, 0)) attacker_type = find_pt_side(pos, from_sq, pos.side);
    if (__builtin_expect(attacker_type == -1, 0)) return false;
    if (attacker_type >= 6) attacker_type -= 6;

    const bool is_promo_rank = (to_sq >= 56 || to_sq < 8);
    if (__builtin_expect(is_promo_rank, 0)) {
        return see_ge_promo_slow(pos, from_sq, to_sq, threshold, pinned_w, pinned_b,
                                 attacker_type, victim_type, promo_type);
    }

    const Bitboard initial_occ = pos.occ[2];
    const Bitboard to_bb = sq_bb(to_sq);
    int32_t value = 0;
    bool is_ep = false;
    if (__builtin_expect((initial_occ & to_bb) != 0, 1)) {
        if (__builtin_expect(victim_type >= 0, 1)) {
            value = gen::SEE_PIECE_VALUES[victim_type >= 6 ? victim_type - 6 : victim_type];
        } else if (victim_type == -1) {
            const int v = find_pt_side(pos, to_sq, pos.side ^ 1);
            if (v >= 0) value = gen::SEE_PIECE_VALUES[v >= 6 ? v - 6 : v];
        }
    } else if (attacker_type == PAWN && std::abs((from_sq & 7) - (to_sq & 7)) == 1) {
        value = gen::SEE_PIECE_VALUES[PAWN];
        is_ep = true;
    }

    const int32_t attacker_val = gen::SEE_PIECE_VALUES[attacker_type];
    int32_t swap = value - threshold;
    if (swap < 0) return false;
    swap = attacker_val - swap;
    if (swap <= 0) return true;

    Bitboard occupied = initial_occ ^ sq_bb(from_sq);
    if (__builtin_expect(is_ep, 0)) occupied ^= sq_bb((from_sq & 56) | (to_sq & 7));

    const int us = pos.side;
    const int opp = us ^ 1;
    const int o_off = opp * 6;
    const Bitboard opp_pinned = opp == WHITE ? pinned_w : pinned_b;
    const Bitboard opp_pawns = PAWN_ATTACKS[opp][to_sq] & pb[o_off + PAWN] & occupied;
    if (swap > gen::SEE_PIECE_VALUES[PAWN] && (opp_pawns & ~opp_pinned)) return false;

    const Bitboard opp_occ_now = pos.occ[opp] & occupied;
    const Bitboard n_att = KNIGHT_ATTACKS[to_sq] & (pb[KNIGHT] | pb[6 + KNIGHT]);
    if (swap > gen::SEE_PIECE_VALUES[KNIGHT] && (n_att & pb[o_off + KNIGHT] & opp_occ_now & ~opp_pinned))
        return false;

    const Bitboard b_rays = BISHOP_RAYS[to_sq];
    const Bitboard r_rays = ROOK_RAYS[to_sq];
    const Bitboard queens = pb[QUEEN] | pb[6 + QUEEN];
    const Bitboard sliders_diag = queens | pb[BISHOP] | pb[6 + BISHOP];
    const Bitboard sliders_orth = queens | pb[ROOK] | pb[6 + ROOK];
    const Bitboard diag_on_ray = sliders_diag & b_rays;
    const Bitboard orth_on_ray = sliders_orth & r_rays;
    const Bitboard k_att = KING_ATTACKS[to_sq] & (pb[KING] | pb[6 + KING]);
    if (!((opp_pawns | ((n_att | k_att | diag_on_ray | orth_on_ray) & opp_occ_now))))
        return true;

    Bitboard attackers = opp_pawns | (PAWN_ATTACKS[us][to_sq] & pb[us * 6 + PAWN]) | n_att | k_att;
    const bool diag_present = diag_on_ray != 0;
    const bool orth_present = orth_on_ray != 0;
    if (diag_present) attackers |= bishop_attacks(to_sq, occupied) & diag_on_ray;
    if (orth_present) attackers |= rook_attacks(to_sq, occupied) & orth_on_ray;

    const Bitboard pinned_both = pinned_w | pinned_b;
    int current_side = us;
    int res = 1;

    while (true) {
        current_side ^= 1;
        attackers &= occupied;
        Bitboard stm_attackers = attackers & pos.occ[current_side];
        if (__builtin_expect((stm_attackers & pinned_both) != 0, 0)) {
            const Bitboard pinned_mask = current_side == WHITE ? pinned_w : pinned_b;
            if (stm_attackers & pinned_mask) {
                const Bitboard king_bb = pb[current_side == WHITE ? KING : KING + 6];
                stm_attackers = filter_pinned_attackers_slow(stm_attackers, pinned_mask, king_bb, to_sq, occupied,
                                                             initial_occ, pos.occ, current_side, sliders_diag, sliders_orth);
            }
        }
        if (!stm_attackers) break;

        res ^= 1;
        const int off = current_side * 6;
        Bitboard bb;
        if ((bb = stm_attackers & pb[off + PAWN])) {
            swap = gen::SEE_PIECE_VALUES[PAWN] - swap;
            if (swap < res) break;
            occupied ^= bb & (~bb + 1ULL);
            if (diag_present) attackers |= bishop_attacks(to_sq, occupied) & diag_on_ray;
        } else if ((bb = stm_attackers & pb[off + KNIGHT])) {
            swap = gen::SEE_PIECE_VALUES[KNIGHT] - swap;
            if (swap < res) break;
            occupied ^= bb & (~bb + 1ULL);
        } else if ((bb = stm_attackers & pb[off + BISHOP])) {
            swap = gen::SEE_PIECE_VALUES[BISHOP] - swap;
            if (swap < res) break;
            occupied ^= bb & (~bb + 1ULL);
            if (diag_present) attackers |= bishop_attacks(to_sq, occupied) & diag_on_ray;
        } else if ((bb = stm_attackers & pb[off + ROOK])) {
            swap = gen::SEE_PIECE_VALUES[ROOK] - swap;
            if (swap < res) break;
            occupied ^= bb & (~bb + 1ULL);
            if (orth_present) attackers |= rook_attacks(to_sq, occupied) & orth_on_ray;
        } else if ((bb = stm_attackers & pb[off + QUEEN])) {
            swap = gen::SEE_PIECE_VALUES[QUEEN] - swap;
            if (swap < res) break;
            const Bitboard rem = bb & (~bb + 1ULL);
            occupied ^= rem;
            if (diag_present && (b_rays & rem)) attackers |= bishop_attacks(to_sq, occupied) & diag_on_ray;
            if (orth_present && (r_rays & rem)) attackers |= rook_attacks(to_sq, occupied) & orth_on_ray;
        } else {
            return (attackers & pos.occ[current_side ^ 1]) ? ((res ^ 1) != 0) : (res != 0);
        }
    }

    return res != 0;
}
