#include "movegen.h"

#include "bitboard.h"

namespace {

inline void put_move(Move* list, int& n, Move m) { list[n++] = m; }
inline void put_move(ExtMove* list, int& n, Move m) { list[n++].move = m; }

template <typename ListT>
inline int emit_pawn_normal(Bitboard bb, int offset, ListT* list, int n) {
    for (; bb; bb &= bb - 1) {
        int to = lsb(bb);
        put_move(list, n, encode_move(to + offset, to, 0, FLAG_NORMAL));
    }
    return n;
}

template <typename ListT>
inline int emit_pawn_promos(Bitboard bb, int offset, ListT* list, int n) {
    for (; bb; bb &= bb - 1) {
        int to = lsb(bb), from = to + offset;
        put_move(list, n, encode_move(from, to, PROMO_QUEEN, FLAG_PROMOTION));
        put_move(list, n, encode_move(from, to, PROMO_ROOK, FLAG_PROMOTION));
        put_move(list, n, encode_move(from, to, PROMO_BISHOP, FLAG_PROMOTION));
        put_move(list, n, encode_move(from, to, PROMO_KNIGHT, FLAG_PROMOTION));
    }
    return n;
}

template <typename ListT>
inline int emit_pawn_queen_promos(Bitboard bb, int offset, ListT* list, int n) {
    for (; bb; bb &= bb - 1) {
        int to = lsb(bb);
        put_move(list, n, encode_move(to + offset, to, PROMO_QUEEN, FLAG_PROMOTION));
    }
    return n;
}

template <typename ListT>
inline int emit_pawn_underpromos(Bitboard bb, int offset, ListT* list, int n) {
    for (; bb; bb &= bb - 1) {
        int to = lsb(bb), from = to + offset;
        put_move(list, n, encode_move(from, to, PROMO_ROOK, FLAG_PROMOTION));
        put_move(list, n, encode_move(from, to, PROMO_BISHOP, FLAG_PROMOTION));
        put_move(list, n, encode_move(from, to, PROMO_KNIGHT, FLAG_PROMOTION));
    }
    return n;
}

template <typename ListT>
inline int emit_pawn_maybe_promo(Bitboard bb, int offset, Bitboard promo_rank, ListT* list, int n) {
    for (; bb; bb &= bb - 1) {
        int to = lsb(bb), from = to + offset;
        if (sq_bb(to) & promo_rank) {
            put_move(list, n, encode_move(from, to, PROMO_QUEEN, FLAG_PROMOTION));
            put_move(list, n, encode_move(from, to, PROMO_ROOK, FLAG_PROMOTION));
            put_move(list, n, encode_move(from, to, PROMO_BISHOP, FLAG_PROMOTION));
            put_move(list, n, encode_move(from, to, PROMO_KNIGHT, FLAG_PROMOTION));
        } else {
            put_move(list, n, encode_move(from, to, 0, FLAG_NORMAL));
        }
    }
    return n;
}

template <bool W, typename ListT>
inline int emit_pawn_ep(int ep_sq, Bitboard pawns, ListT* list, int n) {
    const Bitboard target = sq_bb(ep_sq);
    if constexpr (W) {
        if (((pawns & NOT_A_FILE) << 7) & target) put_move(list, n, encode_move(ep_sq - 7, ep_sq, 0, FLAG_EN_PASSANT));
        if (((pawns & NOT_H_FILE) << 9) & target) put_move(list, n, encode_move(ep_sq - 9, ep_sq, 0, FLAG_EN_PASSANT));
    } else {
        if (((pawns & NOT_H_FILE) >> 7) & target) put_move(list, n, encode_move(ep_sq + 7, ep_sq, 0, FLAG_EN_PASSANT));
        if (((pawns & NOT_A_FILE) >> 9) & target) put_move(list, n, encode_move(ep_sq + 9, ep_sq, 0, FLAG_EN_PASSANT));
    }
    return n;
}

template <bool W, typename ListT>
inline int emit_castling(int rights, Bitboard all, ListT* list, int n) {
    constexpr int ksq = W ? 4 : 60;
    constexpr int k_r = W ? WK_CASTLE : BK_CASTLE;
    constexpr int q_r = W ? WQ_CASTLE : BQ_CASTLE;
    constexpr Bitboard k_occ = W ? 0x60ULL : 0x6000000000000000ULL;
    constexpr Bitboard q_occ = W ? 0xEULL : 0xE00000000000000ULL;
    if ((rights & k_r) && !(all & k_occ)) put_move(list, n, encode_move(ksq, ksq + 2, 0, FLAG_CASTLING));
    if ((rights & q_r) && !(all & q_occ)) put_move(list, n, encode_move(ksq, ksq - 2, 0, FLAG_CASTLING));
    return n;
}

template <typename ListT>
inline int emit_targets(int from, Bitboard targets, ListT* list, int n) {
    const uint32_t from_u = uint32_t(from);
    for (; targets; targets &= targets - 1) put_move(list, n, Move(from_u | (uint32_t(lsb(targets)) << 6)));
    return n;
}

template <typename ListT>
inline int emit_king_moves(Bitboard k_bb, Bitboard target_mask, ListT* list, int n) {
    if (k_bb) {
        int from = lsb(k_bb);
        n = emit_targets(from, KING_ATTACKS[from] & target_mask, list, n);
    }
    return n;
}

template <int OFF, bool FILTER_RAYS, typename ListT>
inline int emit_piece_moves(const Position& pos, Bitboard all, Bitboard target_mask, ListT* list, int n) {
    for (Bitboard bb = pos.pieces[OFF + KNIGHT]; bb; bb &= bb - 1) {
        int from = lsb(bb);
        n = emit_targets(from, KNIGHT_ATTACKS[from] & target_mask, list, n);
    }
    for (Bitboard bb = pos.pieces[OFF + BISHOP]; bb; bb &= bb - 1) {
        int from = lsb(bb);
        if (!FILTER_RAYS || (BISHOP_RAYS[from] & target_mask))
            n = emit_targets(from, bishop_attacks(from, all) & target_mask, list, n);
    }
    for (Bitboard bb = pos.pieces[OFF + ROOK]; bb; bb &= bb - 1) {
        int from = lsb(bb);
        if (!FILTER_RAYS || (ROOK_RAYS[from] & target_mask))
            n = emit_targets(from, rook_attacks(from, all) & target_mask, list, n);
    }
    for (Bitboard bb = pos.pieces[OFF + QUEEN]; bb; bb &= bb - 1) {
        int from = lsb(bb);
        Bitboard targets;
        if constexpr (!FILTER_RAYS) {
            targets = queen_attacks(from, all);
        } else {
            targets = 0;
            if (BISHOP_RAYS[from] & target_mask) targets |= bishop_attacks(from, all);
            if (ROOK_RAYS[from] & target_mask) targets |= rook_attacks(from, all);
        }
        n = emit_targets(from, targets & target_mask, list, n);
    }
    return n;
}

template <bool W>
inline Bitboard single_checker_slider_mask(const Position& pos, int king_sq, Bitboard capture_target) {
    constexpr int opp_off = W ? 6 : 0;
    const Bitboard sliders = pos.pieces[opp_off + BISHOP] | pos.pieces[opp_off + ROOK] | pos.pieces[opp_off + QUEEN];
    if (capture_target & sliders) return LINE_BB[king_sq][lsb(capture_target)] & ~capture_target;
    return 0;
}

template <bool CHECK_KING = true>
inline bool sq_attacked_core(const Position& pos, int sq, Bitboard occ, int attacker) {
    const Bitboard* pb = pos.pieces;
    const int off = attacker == WHITE ? 0 : 6;
    Bitboard leapers = (PAWN_ATTACKS[attacker][sq] & pb[off + PAWN]) |
                       (KNIGHT_ATTACKS[sq] & pb[off + KNIGHT]);
    if constexpr (CHECK_KING) {
        leapers |= KING_ATTACKS[sq] & pb[off + KING];
    }
    if (leapers) return true;
    const Bitboard q = pb[off + QUEEN];
    const Bitboard diag = pb[off + BISHOP] | q;
    const Bitboard orth = pb[off + ROOK] | q;
    const Bitboard d_ray = diag & BISHOP_RAYS[sq];
    const Bitboard o_ray = orth & ROOK_RAYS[sq];
    if (!(d_ray | o_ray)) return false;
    if (d_ray && (bishop_attacks(sq, occ) & diag)) return true;
    if (o_ray && (rook_attacks(sq, occ) & orth)) return true;
    return false;
}

template <bool W, typename ListT>
int generate_evasions_t(const Position& pos, ListT* list) {
    int n = 0;
    constexpr int off = W ? 0 : 6;
    constexpr int opp_off = W ? 6 : 0;
    constexpr int enemy = W ? BLACK : WHITE;
    constexpr Bitboard promo_rank = W ? RANK_8 : RANK_1;
    constexpr int s_off = W ? -8 : 8, d_off = W ? -16 : 16, w_off = W ? -7 : 7, e_off = W ? -9 : 9;

    const int ep = pos.ep;
    const Bitboard own = pos.occ[W ? 0 : 1], all = pos.occ[2], empty = ~all;
    const Bitboard king_bb = pos.pieces[off + KING];
    if (!king_bb) return 0;
    const int ksq = lsb(king_bb);

    const Bitboard eq = pos.pieces[opp_off + QUEEN];
    const Bitboard diag = pos.pieces[opp_off + BISHOP] | eq, orth = pos.pieces[opp_off + ROOK] | eq;
    Bitboard checkers = (pos.pieces[opp_off + PAWN] & PAWN_ATTACKS[enemy][ksq]) |
                        (pos.pieces[opp_off + KNIGHT] & KNIGHT_ATTACKS[ksq]) |
                        (pos.pieces[opp_off + KING] & KING_ATTACKS[ksq]);
    if (diag & BISHOP_RAYS[ksq]) checkers |= bishop_attacks(ksq, all) & diag;
    if (orth & ROOK_RAYS[ksq]) checkers |= rook_attacks(ksq, all) & orth;

    Bitboard slider_attacks = 0;
    for (Bitboard s = checkers & (diag | orth); s; s &= s - 1) {
        const int s_sq = lsb(s);
        slider_attacks |= LINE_BB[ksq][s_sq] & ~sq_bb(s_sq);
    }

    if (checkers && !more_than_one(checkers)) {
        const Bitboard capture_target = checkers;
        const Bitboard block_targets = SQUARES_BETWEEN[ksq][lsb(checkers)];
        const Bitboard evasion_targets = capture_target | block_targets;
        const Bitboard p = pos.pieces[off + PAWN];
        const Bitboard all_single = W ? ((p << 8) & empty) : ((p >> 8) & empty);
        const Bitboard dbl = W ? (((all_single & RANK_3) << 8) & empty & block_targets)
                               : (((all_single & RANK_6) >> 8) & empty & block_targets);
        const Bitboard cap_w = W ? (((p & NOT_A_FILE) << 7) & capture_target)
                                 : (((p & NOT_H_FILE) >> 7) & capture_target);
        const Bitboard cap_e = W ? (((p & NOT_H_FILE) << 9) & capture_target)
                                 : (((p & NOT_A_FILE) >> 9) & capture_target);
        n = emit_pawn_maybe_promo(all_single & block_targets, s_off, promo_rank, list, n);
        n = emit_pawn_normal(dbl, d_off, list, n);
        n = emit_pawn_maybe_promo(cap_w, w_off, promo_rank, list, n);
        n = emit_pawn_maybe_promo(cap_e, e_off, promo_rank, list, n);
        if (ep != NO_SQ && ((sq_bb(ep) & block_targets) | (sq_bb(ep + s_off) & capture_target)))
            n = emit_pawn_ep<W>(ep, p, list, n);
        n = emit_piece_moves<off, true>(pos, all, evasion_targets, list, n);
    }
    return emit_king_moves(king_bb, ~own & ~slider_attacks, list, n);
}

template <bool W>
int generate_evasion_captures_t(const Position& pos, ExtMove* list, int checker_count, Bitboard evasion_targets) {
    int n = 0;
    constexpr int off = W ? 0 : 6;
    constexpr Bitboard promo_rank = W ? RANK_8 : RANK_1;
    constexpr int s_off = W ? -8 : 8, w_off = W ? -7 : 7, e_off = W ? -9 : 9;

    const int ep = pos.ep;
    const Bitboard opp = pos.occ[W ? 1 : 0], all = pos.occ[2], empty = ~all;
    const Bitboard king_bb = pos.pieces[off + KING];
    if (!king_bb) return 0;
    const int ksq = lsb(king_bb);

    Bitboard slider_attacks = 0;
    if (checker_count == 1) {
        const Bitboard capture_target = evasion_targets & opp;
        const Bitboard block_targets = evasion_targets & empty;
        slider_attacks = single_checker_slider_mask<W>(pos, ksq, capture_target);
        const Bitboard p = pos.pieces[off + PAWN];
        const Bitboard promo_pushes = (W ? ((p << 8) & empty & block_targets) : ((p >> 8) & empty & block_targets)) & promo_rank;
        const Bitboard cap_w = W ? (((p & NOT_A_FILE) << 7) & capture_target) : (((p & NOT_H_FILE) >> 7) & capture_target);
        const Bitboard cap_e = W ? (((p & NOT_H_FILE) << 9) & capture_target) : (((p & NOT_A_FILE) >> 9) & capture_target);
        n = emit_pawn_queen_promos(promo_pushes, s_off, list, n);
        n = emit_pawn_promos(cap_w & promo_rank, w_off, list, n);
        n = emit_pawn_promos(cap_e & promo_rank, e_off, list, n);
        n = emit_pawn_normal(cap_w & ~promo_rank, w_off, list, n);
        n = emit_pawn_normal(cap_e & ~promo_rank, e_off, list, n);
        if (ep != NO_SQ && ((sq_bb(ep) & block_targets) | (sq_bb(ep + s_off) & capture_target)))
            n = emit_pawn_ep<W>(ep, p, list, n);
        n = emit_piece_moves<off, true>(pos, all, capture_target, list, n);
    }
    return emit_king_moves(king_bb, opp & ~slider_attacks, list, n);
}

template <bool W>
int generate_evasion_quiets_t(const Position& pos, ExtMove* list, int start_idx, int checker_count,
                              Bitboard evasion_targets) {
    int n = start_idx;
    constexpr int off = W ? 0 : 6;
    constexpr Bitboard promo_rank = W ? RANK_8 : RANK_1;
    constexpr int s_off = W ? -8 : 8, d_off = W ? -16 : 16;

    const Bitboard opp = pos.occ[W ? 1 : 0], all = pos.occ[2], empty = ~all;
    const Bitboard king_bb = pos.pieces[off + KING];
    if (!king_bb) return n;
    const int ksq = lsb(king_bb);

    Bitboard slider_attacks = 0;
    if (checker_count == 1) {
        const Bitboard capture_target = evasion_targets & opp;
        const Bitboard block_targets = evasion_targets & empty;
        slider_attacks = single_checker_slider_mask<W>(pos, ksq, capture_target);
        if (block_targets) {
            const Bitboard p = pos.pieces[off + PAWN];
            const Bitboard all_single = W ? ((p << 8) & empty) : ((p >> 8) & empty);
            const Bitboard dbl = W ? (((all_single & RANK_3) << 8) & empty & block_targets)
                                   : (((all_single & RANK_6) >> 8) & empty & block_targets);
            const Bitboard single = all_single & block_targets;
            n = emit_pawn_normal(single & ~promo_rank, s_off, list, n);
            n = emit_pawn_underpromos(single & promo_rank, s_off, list, n);
            n = emit_pawn_normal(dbl, d_off, list, n);
            n = emit_piece_moves<off, true>(pos, all, block_targets, list, n);
        }
    }
    return emit_king_moves(king_bb, empty & ~slider_attacks, list, n);
}

template <bool W>
int generate_quiets_t(const Position& pos, ExtMove* list, int start_idx) {
    int n = start_idx;
    constexpr int off = W ? 0 : 6;
    constexpr Bitboard promo_rank = W ? RANK_8 : RANK_1;
    constexpr int s_off = W ? -8 : 8, d_off = W ? -16 : 16;

    const Bitboard all = pos.occ[2], empty = ~all, p = pos.pieces[off + PAWN];
    const Bitboard single = W ? ((p << 8) & empty) : ((p >> 8) & empty);
    const Bitboard dbl = W ? (((single & RANK_3) << 8) & empty) : (((single & RANK_6) >> 8) & empty);
    n = emit_pawn_normal(single & ~promo_rank, s_off, list, n);
    if (single & promo_rank) n = emit_pawn_underpromos(single & promo_rank, s_off, list, n);
    n = emit_pawn_normal(dbl, d_off, list, n);
    if (pos.castling) n = emit_castling<W>(pos.castling, all, list, n);
    n = emit_piece_moves<off, false>(pos, all, empty, list, n);
    return emit_king_moves(pos.pieces[off + KING], empty, list, n);
}

template <bool W>
int generate_captures_t(const Position& pos, ExtMove* list) {
    int n = 0;
    constexpr int off = W ? 0 : 6;
    constexpr Bitboard promo_rank = W ? RANK_8 : RANK_1;
    constexpr Bitboard promo_src = W ? RANK_7 : RANK_2;
    constexpr int s_off = W ? -8 : 8, w_off = W ? -7 : 7, e_off = W ? -9 : 9;

    const Bitboard opp = pos.occ[W ? 1 : 0], all = pos.occ[2], p = pos.pieces[off + PAWN];
    const Bitboard cap_w = W ? (((p & NOT_A_FILE) << 7) & opp) : (((p & NOT_H_FILE) >> 7) & opp);
    const Bitboard cap_e = W ? (((p & NOT_H_FILE) << 9) & opp) : (((p & NOT_A_FILE) >> 9) & opp);
    if (p & promo_src) {
        const Bitboard push_promos = (W ? ((p & promo_src) << 8) : ((p & promo_src) >> 8)) & ~all;
        if (push_promos) n = emit_pawn_queen_promos(push_promos, s_off, list, n);
        n = emit_pawn_promos(cap_w & promo_rank, w_off, list, n);
        n = emit_pawn_promos(cap_e & promo_rank, e_off, list, n);
    }
    n = emit_pawn_normal(cap_w & ~promo_rank, w_off, list, n);
    n = emit_pawn_normal(cap_e & ~promo_rank, e_off, list, n);
    if (pos.ep != NO_SQ) n = emit_pawn_ep<W>(pos.ep, p, list, n);
    n = emit_piece_moves<off, true>(pos, all, opp, list, n);
    return emit_king_moves(pos.pieces[off + KING], opp, list, n);
}

}  // namespace

bool is_square_attacked(const Position& pos, int sq, int attacker) {
    return sq_attacked_core(pos, sq, pos.occ[2], attacker);
}

bool is_square_attacked_occ(const Position& pos, int sq, Bitboard occ, int attacker) {
    return sq_attacked_core(pos, sq, occ, attacker);
}

bool in_check(const Position& pos) {
    const Bitboard king_bb = pos.pieces[pos.side == WHITE ? 5 : 11];
    if (!king_bb) return false;
    // Enemy king can never legally give check.
    return sq_attacked_core<false>(pos, lsb(king_bb), pos.occ[2], pos.side ^ 1);
}

Bitboard pinned_pieces(const Position& pos, int side) {
    const Bitboard king_bb = pos.pieces[side == WHITE ? KING : KING + 6];
    if (!king_bb) return 0;
    const int ksq = lsb(king_bb);
    const int eo = side == WHITE ? 6 : 0;
    const Bitboard eq = pos.pieces[QUEEN + eo];
    Bitboard pinners = (ROOK_RAYS[ksq] & (pos.pieces[ROOK + eo] | eq)) | (BISHOP_RAYS[ksq] & (pos.pieces[BISHOP + eo] | eq));
    if (!pinners) return 0;
    const Bitboard all_occ = pos.occ[2];
    const Bitboard own_occ = pos.occ[side];
    Bitboard pinned = 0;
    for (; pinners; pinners &= pinners - 1) {
        const Bitboard blockers = SQUARES_BETWEEN[ksq][lsb(pinners)] & all_occ;
        if ((blockers & own_occ) && !more_than_one(blockers)) pinned |= blockers;
    }
    return pinned;
}

Bitboard blockers_for_king(const Position& pos, int king_side, Bitboard& pinners) {
    pinners = 0;
    const Bitboard king_bb = pos.pieces[king_side == WHITE ? KING : KING + 6];
    if (!king_bb) return 0;
    const int ksq = lsb(king_bb);
    const int eo = king_side == WHITE ? 6 : 0;
    const Bitboard eq = pos.pieces[QUEEN + eo];
    Bitboard snipers = (ROOK_RAYS[ksq] & (pos.pieces[ROOK + eo] | eq)) | (BISHOP_RAYS[ksq] & (pos.pieces[BISHOP + eo] | eq));
    if (!snipers) return 0;
    const Bitboard occ_no_snipers = pos.occ[2] ^ snipers;
    Bitboard blockers = 0;
    for (; snipers; snipers &= snipers - 1) {
        const int s = lsb(snipers);
        const Bitboard b = SQUARES_BETWEEN[ksq][s] & occ_no_snipers;
        if (b && !more_than_one(b)) {
            blockers |= b;
            if (b & pos.occ[king_side]) pinners |= sq_bb(s);
        }
    }
    return blockers;
}

void pinned_and_blockers_for_king(const Position& pos, int king_side, Bitboard& pinned_out, Bitboard& blockers_out) {
    pinned_out = 0;
    blockers_out = 0;
    const Bitboard king_bb = pos.pieces[king_side == WHITE ? KING : KING + 6];
    if (!king_bb) return;
    const int ksq = lsb(king_bb);
    const int eo = king_side == WHITE ? 6 : 0;
    const Bitboard eq = pos.pieces[QUEEN + eo];
    Bitboard snipers = (ROOK_RAYS[ksq] & (pos.pieces[ROOK + eo] | eq)) |
                       (BISHOP_RAYS[ksq] & (pos.pieces[BISHOP + eo] | eq));
    if (!snipers) return;
    const Bitboard all_occ = pos.occ[2];
    const Bitboard occ_no_snipers = all_occ ^ snipers;
    const Bitboard own_occ = pos.occ[king_side];
    for (; snipers; snipers &= snipers - 1) {
        const Bitboard between = SQUARES_BETWEEN[ksq][lsb(snipers)];
        const Bitboard b_pin = between & all_occ;
        if ((b_pin & own_occ) && !more_than_one(b_pin)) pinned_out |= b_pin;
        const Bitboard b_blk = between & occ_no_snipers;
        if (b_blk && !more_than_one(b_blk)) blockers_out |= b_blk;
    }
}

bool is_pseudo_legal(const Position& pos, Move m) {
    if (m == 0) return false;
    const int from = move_from(m), to = move_to(m), flag = move_flag(m);
    if (flag != FLAG_PROMOTION && move_promo(m) != 0) return false;
    const int stm = pos.side;
    const Bitboard all = pos.occ[2];
    const Bitboard own = pos.occ[stm], opp = pos.occ[stm ^ 1];
    const Bitboard from_bb = sq_bb(from), to_bb = sq_bb(to);
    if (!(from_bb & own) || (to_bb & own)) return false;

    const int pc = pos.mailbox[from];
    const int off = stm == WHITE ? 0 : 6;
    if (pc < off || pc >= off + 6) return false;
    const int pt = pc - off;

    if (flag == FLAG_CASTLING) {
        if (pt != KING) return false;
        const bool w = stm == WHITE;
        const int ksq = w ? 4 : 60, k_to = w ? 6 : 62, q_to = w ? 2 : 58;
        const int k_r = w ? 1 : 4, q_r = w ? 2 : 8;
        const Bitboard k_occ = w ? 0x60ULL : 0x6000000000000000ULL;
        const Bitboard q_occ = w ? 0xEULL : 0xE00000000000000ULL;
        const int them = w ? BLACK : WHITE;
        if (from != ksq || (to != k_to && to != q_to)) return false;
        const int req_r = to == k_to ? k_r : q_r;
        const Bitboard empty_mask = to == k_to ? k_occ : q_occ;
        if (!(pos.castling & req_r) || (all & empty_mask)) return false;
        const int mid = (ksq + to) >> 1;
        return !(sq_attacked_core(pos, ksq, all, them) || sq_attacked_core(pos, mid, all, them) ||
                 sq_attacked_core(pos, to, all, them));
    }

    if (pt == PAWN) {
        const bool w = stm == WHITE;
        const int d = w ? 8 : -8, start_rank = w ? 1 : 6, promo_rank = w ? 7 : 0;
        const Bitboard attacks = PAWN_ATTACKS[w ? WHITE : BLACK][to];
        const bool is_promo = (to >> 3) == promo_rank;
        if (is_promo != (flag == FLAG_PROMOTION)) return false;
        if (flag == FLAG_EN_PASSANT) {
            if (pos.ep >= 64 || to != pos.ep || (to_bb & all)) return false;
            const int ep_cap_sq = (from & 56) | (to & 7);
            if (!(pos.pieces[w ? 6 : 0] & sq_bb(ep_cap_sq))) return false;
            return (attacks & from_bb) != 0;
        }
        if (from + d == to) return !(to_bb & all);
        if ((from >> 3) == start_rank && from + 2 * d == to) return !((sq_bb(from + d) | to_bb) & all);
        return (attacks & from_bb) && (to_bb & opp);
    }

    if (flag == FLAG_EN_PASSANT || flag == FLAG_PROMOTION) return false;
    switch (pt) {
        case KNIGHT: return (KNIGHT_ATTACKS[from] & to_bb) != 0;
        case KING: return (KING_ATTACKS[from] & to_bb) != 0;
        case BISHOP: return (bishop_attacks(from, all) & to_bb) != 0;
        case ROOK: return (rook_attacks(from, all) & to_bb) != 0;
        case QUEEN: return (queen_attacks(from, all) & to_bb) != 0;
        default: return false;
    }
}

[[gnu::noinline]] bool has_sufficient_material_slow(const Position& pos) {
    const Bitboard* pb = pos.pieces;
    const int wb = popcount(pb[2]), bb = popcount(pb[8]);
    const int w_minors = popcount(pb[1]) + wb, b_minors = popcount(pb[7]) + bb;
    if (w_minors > 1 || b_minors > 1) return true;
    if (w_minors == 1 && b_minors == 1) {
        if (wb == 1 && bb == 1) {
            const Bitboard light = 0x55AA55AA55AA55AAULL;
            return ((pb[2] & light) != 0) != ((pb[8] & light) != 0);
        }
        return true;
    }
    return false;
}

int generate_pseudo_legal(const Position& pos, Move* list) {
    int n = 0;
    const bool w = pos.side == WHITE;
    const Bitboard all = pos.occ[2], own = pos.occ[w ? 0 : 1], opp = pos.occ[w ? 1 : 0];
    const Bitboard empty = ~all;
    if (w) {
        const Bitboard p = pos.pieces[0];
        const Bitboard single = (p << 8) & empty;
        const Bitboard dbl = ((single & RANK_3) << 8) & empty;
        const Bitboard cap_w = ((p & NOT_A_FILE) << 7) & opp;
        const Bitboard cap_e = ((p & NOT_H_FILE) << 9) & opp;
        n = emit_pawn_maybe_promo(single, -8, RANK_8, list, n);
        n = emit_pawn_normal(dbl, -16, list, n);
        n = emit_pawn_maybe_promo(cap_w, -7, RANK_8, list, n);
        n = emit_pawn_maybe_promo(cap_e, -9, RANK_8, list, n);
        if (pos.ep != NO_SQ) n = emit_pawn_ep<true>(pos.ep, p, list, n);
        n = emit_castling<true>(pos.castling, all, list, n);
        n = emit_piece_moves<0, false>(pos, all, ~own, list, n);
        return emit_king_moves(pos.pieces[KING], ~own, list, n);
    } else {
        const Bitboard p = pos.pieces[6];
        const Bitboard single = (p >> 8) & empty;
        const Bitboard dbl = ((single & RANK_6) >> 8) & empty;
        const Bitboard cap_w = ((p & NOT_H_FILE) >> 7) & opp;
        const Bitboard cap_e = ((p & NOT_A_FILE) >> 9) & opp;
        n = emit_pawn_maybe_promo(single, 8, RANK_1, list, n);
        n = emit_pawn_normal(dbl, 16, list, n);
        n = emit_pawn_maybe_promo(cap_w, 7, RANK_1, list, n);
        n = emit_pawn_maybe_promo(cap_e, 9, RANK_1, list, n);
        if (pos.ep != NO_SQ) n = emit_pawn_ep<false>(pos.ep, p, list, n);
        n = emit_castling<false>(pos.castling, all, list, n);
        n = emit_piece_moves<6, false>(pos, all, ~own, list, n);
        return emit_king_moves(pos.pieces[6 + KING], ~own, list, n);
    }
}

int generate_evasions(const Position& pos, Move* list) {
    return pos.side == WHITE ? generate_evasions_t<true>(pos, list) : generate_evasions_t<false>(pos, list);
}

int generate_evasions(const Position& pos, ExtMove* list) {
    return pos.side == WHITE ? generate_evasions_t<true>(pos, list) : generate_evasions_t<false>(pos, list);
}

int generate_evasion_captures(const Position& pos, ExtMove* list, int checker_count, Bitboard evasion_targets) {
    return pos.side == WHITE ? generate_evasion_captures_t<true>(pos, list, checker_count, evasion_targets)
                             : generate_evasion_captures_t<false>(pos, list, checker_count, evasion_targets);
}

int generate_evasion_quiets(const Position& pos, ExtMove* list, int start_idx, int checker_count,
                            Bitboard evasion_targets) {
    return pos.side == WHITE ? generate_evasion_quiets_t<true>(pos, list, start_idx, checker_count, evasion_targets)
                             : generate_evasion_quiets_t<false>(pos, list, start_idx, checker_count, evasion_targets);
}

int generate_quiets(const Position& pos, ExtMove* list, int start_idx) {
    return pos.side == WHITE ? generate_quiets_t<true>(pos, list, start_idx)
                             : generate_quiets_t<false>(pos, list, start_idx);
}

int generate_captures(const Position& pos, ExtMove* list) {
    return pos.side == WHITE ? generate_captures_t<true>(pos, list) : generate_captures_t<false>(pos, list);
}

int generate_legal(Position& pos, Move* list) {
    const int stm = pos.side, opp = stm ^ 1;
    const Bitboard king_bb = pos.pieces[stm == WHITE ? 5 : 11];
    int ksq = -1;
    bool check = false;
    if (king_bb) {
        ksq = lsb(king_bb);
        check = sq_attacked_core<false>(pos, ksq, pos.occ[2], opp);
    }
    const int count = check ? generate_evasions(pos, list) : generate_pseudo_legal(pos, list);

    const Bitboard pinned = pinned_pieces(pos, stm);
    const Bitboard all = pos.occ[2];
    const Bitboard occ_wo_king = all ^ king_bb;
    int legal = 0;
    for (int i = 0; i < count; ++i) {
        const Move m = list[i];
        const int from = move_from(m), to = move_to(m), flag = move_flag(m);
        bool ok;
        if (check) {
            if (from == ksq) {
                ok = !sq_attacked_core(pos, to, occ_wo_king, opp);
            } else if (flag != FLAG_EN_PASSANT) {
                ok = !(pinned & sq_bb(from));
            } else {
                UndoEntry u;
                pos.make_move(m, u);
                ok = !sq_attacked_core<false>(pos, ksq, pos.occ[2], pos.side);
                pos.unmake_move(m, u);
            }
        } else {
            if (from != ksq && flag != FLAG_EN_PASSANT) {
                ok = !(pinned & sq_bb(from)) || (LINE_BB[from][to] & king_bb);
            } else if (from == ksq && flag != FLAG_CASTLING) {
                ok = !sq_attacked_core(pos, to, occ_wo_king, opp);
            } else if (flag == FLAG_CASTLING) {
                const int mid = (from + to) >> 1;
                ok = !sq_attacked_core(pos, mid, all, opp) && !sq_attacked_core(pos, to, all, opp);
            } else {
                const int ep_cap_sq = (from & 56) | (to & 7);
                const Bitboard occ_ep = (all ^ sq_bb(from) ^ sq_bb(ep_cap_sq)) | sq_bb(to);
                ok = !sq_attacked_core<false>(pos, ksq, occ_ep, opp);
            }
        }
        if (ok) list[legal++] = m;
    }
    return legal;
}
