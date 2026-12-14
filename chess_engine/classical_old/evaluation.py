"""Tapered Hand-Crafted Evaluation (SF11-aligned) with runtime SPSA weight table."""
import numba
import numpy as np

import chess_engine.classical_old.constants as _classical_constants
from chess_engine.classical_old.constants import *
from chess_engine.classical_old.engine_types import (
    create_default_search_context, search_context_type, piece_bbs_signature, occupancy_bbs_signature,
    game_state_signature, _pb, _ob, _gs, _ptrs, int_to_ptr, array_data_ptr, as_ctx_ptr, njit_sig,
    RP_PAWN_TBL, RP_MAT_TBL, RP_EW,
    FN_EVAL, FN_EVAL_AMT_KS, FN_EVAL_PASSED, _fn_addr, register_shared_table, make_sym_loader_1d,
    make_indirect_caller, make_direct_sym_caller, _ld_bb_sq, _ld_king_flank, _ld_mg_mat,
    _ld_eg_mat, _ld_pst_packed,
)
from tune_eval_match.eval_weights import default_eval_weights
from chess_engine.classical_old.endgame import (
    _get_endgame_scale_factor_core, get_endgame_scale_factor_with_counts,
    evaluate_special_endgame_with_material_ptr, _call_eval_special_eg_sym, _call_endgame_sf_sym,
)
from chess_engine.classical_old.bitboard_utils import (
    get_lsb_index, count_bits, WHITE_KING_ZONES, BLACK_KING_ZONES, FILE_MASKS, SQUARES_BETWEEN,
    ROOK_RAYS, BISHOP_RAYS, LINE_BB, _ld_king_zone, _ld_king_ring, _ld_file_mask, _ld_sq_between,
    _ld_rook_ray, _ld_bishop_ray, _ld_line_bb,
)
from chess_engine.classical_old.move_generator import (
    get_bishop_attacks, get_rook_attacks, get_queen_attacks, KNIGHT_ATTACKS, KING_ATTACKS,
    get_pinned_pieces_ptr, _ld_knight_att, _ld_king_att, _call_get_pinned_sym,
)
from chess_engine.classical_old.pawns import (
    NOT_A_FILE, NOT_H_FILE, CENTER_FILES, CHEBYSHEV_DISTANCE, MANHATTAN_DISTANCE,
    WHITE_PASSED_PAWN_MASKS, BLACK_PASSED_PAWN_MASKS, WHITE_FORWARD_FILE_MASKS, BLACK_FORWARD_FILE_MASKS,
    PHALANX_MASK, WHITE_SUPPORT_MASK, BLACK_SUPPORT_MASK, evaluate_pawn_structure_ptr,
    evaluate_pawn_structure_kings_ptr, evaluate_piece_coordination_ptr, _ld_cheb, _ld_manhattan,
    _ld_w_passed_mask, _ld_b_passed_mask, _ld_w_fwd_file, _ld_b_fwd_file, _ld_phalanx,
    _ld_w_sup, _ld_b_sup,
)
from chess_engine.classical_old.material import _probe_material_table_ptr, _trunc_div, _trunc_div_pow2

# Runtime HCE weight indices (must match tune_eval_match.eval_weights)
_EW_TEMPO, _EW_SC_Q, _EW_SC_R, _EW_SC_B, _EW_SC_N = 0, 1, 2, 3, 4
_EW_KD_WEAK, _EW_KD_UNSAFE, _EW_KD_BLOCK, _EW_KD_ATT, _EW_KD_NOQ, _EW_KD_NDEF, _EW_KD_OFF, _EW_KD_THR = 5, 6, 7, 8, 9, 10, 11, 12
_EW_FLANK_ATT_NUM, _EW_FLANK_DEF_MULT, _EW_SHELTER_FB_NUM = 13, 14, 15
_EW_PAWNLESS_MG, _EW_PAWNLESS_EG, _EW_FLANK_ATT_MG, _EW_OUT_MG_NUM, _EW_OUT_EG_NUM, _EW_EG_SAFE_SCALE = 16, 17, 18, 19, 20, 21
_EW_PASS_SAFE_NONE, _EW_PASS_SAFE_EDGE, _EW_PASS_SAFE_BLOCK, _EW_PASS_SUPPORT = 26, 27, 28, 29
_EW_PASS_DYN_MULT, _EW_PASS_DYN_OFF, _EW_PASS_PROX_ENEMY, _EW_PASS_PROX_FRIEND = 30, 31, 32, 33
_EW_PASS_FILE_MG, _EW_PASS_FILE_EG = 34, 35
_EW_MAT_N_MG, _EW_MAT_N_EG, _EW_MAT_B_MG, _EW_MAT_B_EG = 36, 37, 38, 39
_EW_MAT_R_MG, _EW_MAT_R_EG, _EW_MAT_Q_MG, _EW_MAT_Q_EG = 40, 41, 42, 43
_EW_PASS_R3_MG, _EW_PASS_R3_EG, _EW_PASS_R4_MG, _EW_PASS_R4_EG = 46, 47, 48, 49
_EW_PASS_R5_MG, _EW_PASS_R5_EG, _EW_PASS_R6_MG, _EW_PASS_R6_EG = 50, 51, 52, 53
_EW_KAW_N, _EW_KAW_B, _EW_KAW_R, _EW_KAW_Q, _EW_KD_NOQ_ROOKLESS, _EW_FLANK_ATT_EG = 54, 55, 56, 57, 58, 59
_EW_SPACE_THR, _EW_SPACE_BONUS_DIV, _EW_SPACE_SCALE_DIV = 60, 61, 62
_EW_THREAT_SAFE_PAWN_MG, _EW_THREAT_SAFE_PAWN_EG, _EW_THREAT_KOQ_MG, _EW_THREAT_KOQ_EG = 64, 65, 66, 67
_EW_THREAT_SOQ_MG, _EW_THREAT_SOQ_EG, _EW_THREAT_BY_MINOR_BASE, _EW_THREAT_BY_ROOK_BASE = 68, 69, 70, 80
_EW_THREAT_BY_KING_MG, _EW_THREAT_BY_KING_EG, _EW_THREAT_HANGING_MG, _EW_THREAT_HANGING_EG = 90, 91, 92, 93
_EW_THREAT_RESTRICTED_MG, _EW_THREAT_RESTRICTED_EG, _EW_THREAT_PAWN_PUSH_MG, _EW_THREAT_PAWN_PUSH_EG = 94, 95, 96, 97
_EW_UNSTOPPABLE_PAWN = 98
_EW_KING_PROT_MG, _EW_KING_PROT_EG = 99, 100
_EW_MINOR_BEHIND_MG, _EW_MINOR_BEHIND_EG = 101, 102
_EW_BISHOP_PAWNS_MG, _EW_BISHOP_PAWNS_EG = 103, 104
_EW_LONG_DIAG_MG, _EW_LONG_DIAG_EG = 105, 106
_EW_TRAPPED_ROOK_MG, _EW_TRAPPED_ROOK_EG = 107, 108
_EW_ROOK_QFILE_MG, _EW_ROOK_QFILE_EG = 109, 110
_EW_WEAK_QUEEN_MG, _EW_WEAK_QUEEN_EG = 111, 112
_EW_REACH_OUT_MG, _EW_REACH_OUT_EG = 113, 114
_EW_KING_PAWN_DIST_EG = 123
_EW_INIT_OFF_MG, _EW_INIT_OFF_EG = 124, 125
_EW_INIT_PASS_EG, _EW_INIT_PAWN_EG = 126, 127

DEFAULT_EVAL_WEIGHTS = np.ascontiguousarray(default_eval_weights(_classical_constants), dtype=np.int32)
_DEFAULT_EVAL_CTX = None


def _pack_swar(vals):
    """Pack [mg, eg] or (N, 2) int table into uint64 SWAR words matching PST_PACKED."""
    arr = np.asarray(vals, dtype=np.int64)
    if arr.ndim == 1:
        return np.uint64((arr[1] << 32) + arr[0])
    return np.ascontiguousarray(((arr[:, 1] << 32) + arr[:, 0]).astype(np.uint64))


KNIGHT_MOB_P = register_shared_table("chess_old_knight_mob_p", _pack_swar(KNIGHT_MOBILITY_BONUS))
BISHOP_MOB_P = register_shared_table("chess_old_bishop_mob_p", _pack_swar(BISHOP_MOBILITY_BONUS))
ROOK_MOB_P = register_shared_table("chess_old_rook_mob_p", _pack_swar(ROOK_MOBILITY_BONUS))
QUEEN_MOB_P = register_shared_table("chess_old_queen_mob_p", _pack_swar(QUEEN_MOBILITY_BONUS))
OUTPOST_KN_P = register_shared_table("chess_old_outpost_kn_p", _pack_swar(OUTPOST_BONUS_KNIGHT))
OUTPOST_BI_P = register_shared_table("chess_old_outpost_bi_p", _pack_swar(OUTPOST_BONUS_BISHOP))
PASSED_P = register_shared_table("chess_old_passed_p", _pack_swar(PASSED_PAWN_BONUS))
_ld_knight_mob_p = make_sym_loader_1d("chess_old_knight_mob_p", numba.uint64)
_ld_bishop_mob_p = make_sym_loader_1d("chess_old_bishop_mob_p", numba.uint64)
_ld_rook_mob_p = make_sym_loader_1d("chess_old_rook_mob_p", numba.uint64)
_ld_queen_mob_p = make_sym_loader_1d("chess_old_queen_mob_p", numba.uint64)
_ld_outpost_kn_p = make_sym_loader_1d("chess_old_outpost_kn_p", numba.uint64)
_ld_outpost_bi_p = make_sym_loader_1d("chess_old_outpost_bi_p", numba.uint64)
_ld_passed_p = make_sym_loader_1d("chess_old_passed_p", numba.uint64)
_KING_PROT_P = _pack_swar(KING_PROTECTOR)
_MINOR_BEHIND_PAWN_P = _pack_swar(MINOR_BEHIND_PAWN)
_REACH_OUT_P = _pack_swar(REACHABLE_OUTPOST_BONUS)
_BISHOP_PAWNS_P = _pack_swar(BISHOP_PAWNS_PENALTY)
_LONG_DIAG_BISHOP_P = _pack_swar(LONG_DIAGONAL_BISHOP)
_TRAPPED_ROOK_P = _pack_swar(TRAPPED_ROOK)
_ROOK_ON_Q_FILE_P = _pack_swar(ROOK_ON_QUEEN_FILE)
_WEAK_QUEEN_P = _pack_swar(WEAK_QUEEN)
_HAS_KING_PROTECTOR = bool((KING_PROTECTOR[0] != 0) or (KING_PROTECTOR[1] != 0))


@numba.njit(cache=True, inline="always")
def _pack_swar_i32(mg, eg):
    """Pack runtime (mg, eg) int32 weights into a uint64 SWAR lane word."""
    return np.uint64((np.int64(eg) << np.int64(32)) + np.int64(mg))


@numba.njit(cache=True, inline="always")
def _unpack_swar(s):
    """Unpack signed (mg, eg) int32 pair from a summed uint64 SWAR accumulator."""
    return np.int32(np.uint32(s)), np.int32(np.uint32((s + np.uint64(0x80000000)) >> np.uint64(32)))


@numba.njit(cache=True, inline="always")
def _phase_limits_from_material(mat_n_mg, mat_b_mg, mat_r_mg, mat_q_mg):
    """Derive SF11 npm taper limits from active MG material scale."""
    mid = np.int32(2 * (2 * mat_n_mg + 2 * mat_b_mg + 2 * mat_r_mg + mat_q_mg))
    end = np.int32((mid * PHASE_ENDGAME_RATIO_NUM + PHASE_ENDGAME_RATIO_DEN // 2) // PHASE_ENDGAME_RATIO_DEN)
    return mid, end


@numba.njit(cache=True, inline="always")
def _passed_rank_bonus(rel_rank, ew):
    """MG/EG base bonus for relative rank; ranks 3-6 runtime-tunable."""
    if rel_rank == 3: return ew[_EW_PASS_R3_MG], ew[_EW_PASS_R3_EG]
    if rel_rank == 4: return ew[_EW_PASS_R4_MG], ew[_EW_PASS_R4_EG]
    if rel_rank == 5: return ew[_EW_PASS_R5_MG], ew[_EW_PASS_R5_EG]
    if rel_rank == 6: return ew[_EW_PASS_R6_MG], ew[_EW_PASS_R6_EG]
    return _unpack_swar(_ld_passed_p(rel_rank))


_PASSED_RET_SIG = numba.types.Tuple([numba.int32, numba.int32, numba.int32])
_PASSED_ARG_TYS = (numba.int64, numba.int64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.int64, numba.int64, numba.int64)
_call_eval_passed_sym = make_direct_sym_caller("chess_old_fn_eval_passed", _PASSED_RET_SIG, _PASSED_ARG_TYS)


@njit_sig(_PASSED_RET_SIG(*_PASSED_ARG_TYS), fn_slot=FN_EVAL_PASSED, fn_sym="chess_old_fn_eval_passed", cache=True, boundscheck=False, fastmath=True, inline='never')
def evaluate_passed_pawns_ptr(pb_ptr, ob_ptr, white_attacks, black_attacks, w_passed, b_passed, white_king_sq, black_king_sq, ew_ptr):
    """Zero-NRT passed pawns and candidate passers evaluation using ew pointer."""
    piece_bbs, occupancy_bbs, ew = _pb(pb_ptr), _ob(ob_ptr), int_to_ptr(ew_ptr, np.int32)
    passed_count = np.int32(count_bits(w_passed) + count_bits(b_passed))
    path_none, path_edge, path_block, path_sup = ew[_EW_PASS_SAFE_NONE], ew[_EW_PASS_SAFE_EDGE], ew[_EW_PASS_SAFE_BLOCK], ew[_EW_PASS_SUPPORT]
    dyn_mult, dyn_off, prox_en, prox_fr = ew[_EW_PASS_DYN_MULT], ew[_EW_PASS_DYN_OFF], ew[_EW_PASS_PROX_ENEMY], ew[_EW_PASS_PROX_FRIEND]
    file_mg, file_eg = ew[_EW_PASS_FILE_MG], ew[_EW_PASS_FILE_EG]

    all_pieces = occupancy_bbs[2]
    white_pawns, black_pawns = piece_bbs[0], piece_bbs[6]
    all_pawns = white_pawns | black_pawns
    white_rq, black_rq = piece_bbs[3] | piece_bbs[4], piece_bbs[9] | piece_bbs[10]
    w_mg = w_eg = b_mg = b_eg = np.int32(0)

    for side in range(2):
        is_w = side == 0
        passed_bb = w_passed if is_w else b_passed
        friendly_pawns = white_pawns if is_w else black_pawns
        enemy_pawns = black_pawns if is_w else white_pawns
        friendly_rq = white_rq if is_w else black_rq
        enemy_rq = black_rq if is_w else white_rq
        friendly_att = white_attacks if is_w else black_attacks
        enemy_att = black_attacks if is_w else white_attacks
        f_ksq = white_king_sq if is_w else black_king_sq
        e_ksq = black_king_sq if is_w else white_king_sq

        mg = eg = np.int32(0)
        temp = passed_bb
        while temp:
            sq = get_lsb_index(temp)
            rel_rank = (sq >> 3) if is_w else (7 - (sq >> 3))
            p_mg, p_eg = _passed_rank_bonus(rel_rank, ew)
            block_sq = (sq + 8) if is_w else (sq - 8)
            block_mask = np.uint64(1) << np.uint64(block_sq)

            if rel_rank > 2:
                w = np.int32(dyn_mult * rel_rank + dyn_off)
                d_f = min(_ld_cheb(f_ksq, block_sq), KING_PROXIMITY_MAX_DIST)
                d_e = min(_ld_cheb(e_ksq, block_sq), KING_PROXIMITY_MAX_DIST)
                prox = ((d_e * prox_en) // KING_PROX_ENEMY_DIV - d_f * prox_fr) * w
                if (block_sq >> 3) != (7 if is_w else 0):
                    bs2 = (block_sq + 8) if is_w else (block_sq - 8)
                    prox -= min(_ld_cheb(f_ksq, bs2), KING_PROXIMITY_MAX_DIST) * w
                p_eg += max(KING_PROX_MIN_BONUS, min(KING_PROX_MAX_BONUS, prox))

                if (all_pieces & block_mask) == 0:
                    behind_mask = _ld_b_fwd_file(sq) if is_w else _ld_w_fwd_file(sq)
                    unsafe = _ld_w_passed_mask(sq) if is_w else _ld_b_passed_mask(sq)
                    if (enemy_rq & behind_mask) == 0:
                        unsafe &= enemy_att
                    to_queen = _ld_w_fwd_file(sq) if is_w else _ld_b_fwd_file(sq)
                    if unsafe == np.uint64(0):
                        k = path_none
                    elif (unsafe & to_queen) == np.uint64(0):
                        k = path_edge
                    elif (unsafe & block_mask) == np.uint64(0):
                        k = path_block
                    else:
                        k = np.int32(0)
                    if (friendly_rq & behind_mask) != 0 or (friendly_att & block_mask) != 0:
                        k += path_sup
                    dyn = k * w
                    p_mg += dyn
                    p_eg += dyn

            sup_mask = _ld_w_sup(sq) if is_w else _ld_b_sup(sq)
            if (friendly_pawns & _ld_phalanx(sq)) != np.uint64(0):
                p_mg += PASSED_PHALANX_BONUS[rel_rank]
                p_eg += PASSED_PHALANX_BONUS[rel_rank]
            elif (friendly_pawns & sup_mask) != np.uint64(0):
                p_mg += PASSED_CONNECTED_BONUS[rel_rank]
                p_eg += PASSED_CONNECTED_BONUS[rel_rank]

            if rel_rank < 7:
                n_mask = _ld_w_passed_mask(block_sq) if is_w else _ld_b_passed_mask(block_sq)
                if (enemy_pawns & n_mask) != np.uint64(0) or (all_pawns & block_mask) != np.uint64(0):
                    p_mg = _trunc_div(p_mg, CANDIDATE_PASSER_DIVISOR)
                    p_eg = _trunc_div(p_eg, CANDIDATE_PASSER_DIVISOR)

            edge_d = np.int32(min(sq & 7, 7 - (sq & 7)))
            mg += p_mg - file_mg * edge_d
            eg += p_eg - file_eg * edge_d
            temp &= temp - np.uint64(1)

        if is_w:
            w_mg, w_eg = mg, eg
        else:
            b_mg, b_eg = mg, eg

    return np.int32(w_mg - b_mg), np.int32(w_eg - b_eg), passed_count


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def evaluate_passed_pawns(piece_bbs, occupancy_bbs, white_attacks, black_attacks, w_passed, b_passed, white_king_sq, black_king_sq, ew):
    """Compatibility wrapper forwarding arrays to zero-NRT evaluate_passed_pawns_ptr."""
    return _call_eval_passed_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), np.uint64(white_attacks), np.uint64(black_attacks), np.uint64(w_passed), np.uint64(b_passed), np.int64(white_king_sq), np.int64(black_king_sq), array_data_ptr(ew))


@numba.njit(cache=True, inline="always")
def _side_king_pawn_prox(pawns_bb, king_sq, dist_pen_eg):
    """Nearest-pawn Chebyshev distance penalty using precomputed king-ring masks."""
    if pawns_bb == 0:
        return np.int32(0)
    if (pawns_bb & _ld_king_att(king_sq)) != np.uint64(0):
        return np.int32(dist_pen_eg)
    for d in numba.literal_unroll((2, 3, 4, 5, 6, 7)):
        if (pawns_bb & _ld_king_ring(king_sq, d)) != np.uint64(0):
            return np.int32(dist_pen_eg * d)
    return np.int32(0)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _pinned_inline(king_bb, king_sq, own_occ, all_occ, e_bi, e_rk, e_q):
    """Compute pinned pieces for one king inline using already-loaded bitboards."""
    if not king_bb:
        return np.uint64(0)
    pinned = np.uint64(0)
    pinners = (_ld_rook_ray(king_sq) & (e_rk | e_q)) | (_ld_bishop_ray(king_sq) & (e_bi | e_q))
    while pinners:
        pinner_sq = get_lsb_index(pinners)
        blockers = _ld_sq_between(king_sq, pinner_sq) & all_occ
        if (blockers & own_occ) and (blockers & (blockers - np.uint64(1))) == np.uint64(0):
            pinned |= blockers
        pinners &= pinners - np.uint64(1)
    return pinned


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _eval_side_mob_att_core(
    is_w, kn_bb, bi_bb, rk_bb, qn_bb, own_pawns, own_occ, all_occ, all_pawns,
    bishop_xray_occ, rk_xray, q_all_bb, own_ksq, e_kzone, e_kadj, own_pin, own_mob_a,
    own_out, own_att, own_att2, e_r_bb, e_b_bb, blk_c, castling_rights, has_kp,
    kaws, piece_swar,
):
    """Single-side mobility, outposts, and piece-attack evaluation (keeps live set small)."""
    kaw_n, kaw_b, kaw_r, kaw_q = kaws
    kp_p, mbp_p, ro_p, bp_p, ldb_p, tr_p, rqf_p, wq_p = piece_swar
    cr_mask = np.uint8(3) if is_w else np.uint8(12)
    kn_att = bi_att = rk_att = qn_att = np.uint64(0)
    mob_acc = oth_acc = out_acc = np.uint64(0)
    en_cnt = en_wt = en_k_cnt = np.int32(0)
    behind_pawns = (all_pawns >> np.uint64(8)) if is_w else (all_pawns << np.uint64(8))
    own_out_empty = own_out & ~own_occ

    t = kn_bb
    while t:
        sq = get_lsb_index(t)
        sq_bb = t & (~t + np.uint64(1))
        att = np.uint64(0) if (own_pin & sq_bb) else _ld_knight_att(sq)
        own_att2 |= own_att & att
        own_att |= att
        kn_att |= att
        mob_acc += _ld_knight_mob_p(count_bits(att & own_mob_a))
        if has_kp:
            oth_acc -= kp_p * np.uint64(_ld_cheb(sq, own_ksq))
        if (behind_pawns & sq_bb) != np.uint64(0):
            oth_acc += mbp_p
        if att & e_kzone:
            en_cnt += 1
            en_wt += kaw_n
            en_k_cnt += count_bits(att & e_kadj)
        if (sq_bb & own_out) != np.uint64(0):
            rr = (sq >> 3) if is_w else (7 - (sq >> 3))
            out_acc += _ld_outpost_kn_p(rr)
        elif (att & own_out_empty) != np.uint64(0):
            out_acc += ro_p
        t &= t - np.uint64(1)

    CENTER_SQ, LONG_DIAG = np.uint64(0x0000001818000000), np.uint64(0x8142240000244281)
    if bi_bb:
        bp_mult = np.int32(1) + BISHOP_PAWNS_CENTER_BLOCKED_FACTOR * blk_c
        t = bi_bb
        while t:
            sq = get_lsb_index(t)
            sq_bb = t & (~t + np.uint64(1))
            att = get_bishop_attacks(sq, bishop_xray_occ)
            if own_pin & sq_bb:
                att &= _ld_line_bb(own_ksq, sq)
            own_att2 |= own_att & att
            own_att |= att
            bi_att |= att
            mob_acc += _ld_bishop_mob_p(count_bits(att & own_mob_a))
            if has_kp:
                oth_acc -= kp_p * np.uint64(_ld_cheb(sq, own_ksq))
            if (behind_pawns & sq_bb) != np.uint64(0):
                oth_acc += mbp_p
            same_c = count_bits(own_pawns & (DARK_SQUARES if (sq_bb & DARK_SQUARES) != np.uint64(0) else LIGHT_SQUARES))
            oth_acc -= bp_p * np.uint64(same_c * bp_mult)
            if att & e_kzone:
                en_cnt += 1
                en_wt += kaw_b
                en_k_cnt += count_bits(att & e_kadj)
            if (sq_bb & own_out) != np.uint64(0):
                rr = (sq >> 3) if is_w else (7 - (sq >> 3))
                out_acc += _ld_outpost_bi_p(rr)
            if (sq_bb & LONG_DIAG) != np.uint64(0):
                bc_att = get_bishop_attacks(sq, all_pawns) & CENTER_SQ
                if (bc_att & (bc_att - np.uint64(1))) != np.uint64(0):
                    oth_acc += ldb_p
            t &= t - np.uint64(1)

    t = rk_bb
    kf = own_ksq & 7
    while t:
        sq = get_lsb_index(t)
        sq_bb = t & (~t + np.uint64(1))
        att = get_rook_attacks(sq, rk_xray)
        if own_pin & sq_bb:
            att &= _ld_line_bb(own_ksq, sq)
        own_att2 |= own_att & att
        own_att |= att
        rk_att |= att
        moves = count_bits(att & own_mob_a)
        mob_acc += _ld_rook_mob_p(moves)
        rf = sq & 7
        if moves <= 3 and (own_pawns & _ld_file_mask(rf)) != np.uint64(0) and (kf < 4) == (rf < kf):
            tf = np.int32(1) if (castling_rights & cr_mask) != np.uint8(0) else np.int32(2)
            oth_acc -= tr_p * np.uint64(tf)
        if q_all_bb & _ld_file_mask(rf):
            oth_acc += rqf_p
        if att & e_kzone:
            en_cnt += 1
            en_wt += kaw_r
            en_k_cnt += count_bits(att & e_kadj)
        t &= t - np.uint64(1)

    t = qn_bb
    while t:
        sq = get_lsb_index(t)
        sq_bb = t & (~t + np.uint64(1))
        att = get_queen_attacks(sq, all_occ)
        if own_pin & sq_bb:
            att &= _ld_line_bb(own_ksq, sq)
        own_att2 |= own_att & att
        own_att |= att
        qn_att |= att
        mob_acc += _ld_queen_mob_p(count_bits(att & own_mob_a))
        if att & e_kzone:
            en_cnt += 1
            en_wt += kaw_q
            en_k_cnt += count_bits(att & e_kadj)
        snipers = (_ld_rook_ray(sq) & e_r_bb) | (_ld_bishop_ray(sq) & e_b_bb)
        if snipers:
            occ_sn, ts, is_weak = all_occ ^ snipers, snipers, False
            while ts and not is_weak:
                blk_b = _ld_sq_between(sq, get_lsb_index(ts)) & occ_sn
                if blk_b != np.uint64(0) and (blk_b & (blk_b - np.uint64(1))) == np.uint64(0):
                    is_weak = True
                ts &= ts - np.uint64(1)
            if is_weak:
                oth_acc -= wq_p
        t &= t - np.uint64(1)

    mob_mg, mob_eg = _unpack_swar(mob_acc)
    oth_mg, oth_eg = _unpack_swar(oth_acc)
    mg_o, eg_o = _unpack_swar(out_acc)
    return (
        own_att, own_att2, kn_att, bi_att, rk_att, qn_att,
        en_cnt, en_wt, en_k_cnt,
        np.int32(mob_mg + oth_mg), np.int32(mob_eg + oth_eg), mob_mg, mg_o, eg_o,
    )


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _eval_mob_att_core_ptr(pb_ptr, ob_ptr, white_king_sq, black_king_sq, white_pawn_attacks_span, black_pawn_attacks_span, castling_rights, ew_ptr):
    """Shared sequential mobility & attack map core for AMT and compatibility callers."""
    piece_bbs, occupancy_bbs, ew = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(ew_ptr, np.int32)
    kaw_n, kaw_b, kaw_r, kaw_q = ew[_EW_KAW_N], ew[_EW_KAW_B], ew[_EW_KAW_R], ew[_EW_KAW_Q]
    wp_bb, wn_bb, wb_bb, wr_bb, wq_bb, wk_bb = piece_bbs[0], piece_bbs[1], piece_bbs[2], piece_bbs[3], piece_bbs[4], piece_bbs[5]
    bp_bb, bn_bb, bb_bb, br_bb, bq_bb, bk_bb = piece_bbs[6], piece_bbs[7], piece_bbs[8], piece_bbs[9], piece_bbs[10], piece_bbs[11]
    w_occ, b_occ, all_occ = occupancy_bbs[0], occupancy_bbs[1], occupancy_bbs[2]

    w_pa_l, w_pa_r = (wp_bb & NOT_A_FILE) << np.uint64(7), (wp_bb & NOT_H_FILE) << np.uint64(9)
    b_pa_l, b_pa_r = (bp_bb & NOT_H_FILE) >> np.uint64(7), (bp_bb & NOT_A_FILE) >> np.uint64(9)
    white_pawn_attacks, black_pawn_attacks = w_pa_l | w_pa_r, b_pa_l | b_pa_r
    white_double_pawn, black_double_pawn = w_pa_l & w_pa_r, b_pa_l & b_pa_r

    white_outposts = np.uint64(0x0000FFFFFF000000) & white_pawn_attacks & ~black_pawn_attacks_span
    black_outposts = np.uint64(0x000000FFFFFF0000) & black_pawn_attacks & ~white_pawn_attacks_span
    bishop_xray_occ = all_occ ^ wq_bb ^ bq_bb
    w_rk_xray, b_rk_xray = bishop_xray_occ ^ wr_bb, bishop_xray_occ ^ br_bb
    q_all_bb, all_pawns = wq_bb | bq_bb, wp_bb | bp_bb

    w_k_adj, b_k_adj = _ld_king_att(white_king_sq), _ld_king_att(black_king_sq)
    w_att_init, b_att_init = white_pawn_attacks | w_k_adj, black_pawn_attacks | b_k_adj
    w_att2_init = white_double_pawn | (w_k_adj & white_pawn_attacks)
    b_att2_init = black_double_pawn | (b_k_adj & black_pawn_attacks)

    all_shr8, all_shl8 = all_occ >> np.uint64(8), all_occ << np.uint64(8)
    w_blk_low = wp_bb & (all_shr8 | np.uint64(0x0000000000FFFF00))
    b_blk_low = bp_bb & (all_shl8 | np.uint64(0x00FFFF0000000000))

    pinned_white = _pinned_inline(wk_bb, white_king_sq, w_occ, all_occ, bb_bb, br_bb, bq_bb)
    pinned_black = _pinned_inline(bk_bb, black_king_sq, b_occ, all_occ, wb_bb, wr_bb, wq_bb)
    w_mob_area = ~(black_pawn_attacks | w_blk_low | wq_bb | wk_bb | pinned_white)
    b_mob_area = ~(white_pawn_attacks | b_blk_low | bq_bb | bk_bb | pinned_black)

    w_raw_kz = _ld_king_zone(white_king_sq)
    b_raw_kz = _ld_king_zone(black_king_sq)
    white_king_zone = w_raw_kz & ~white_double_pawn
    black_king_zone = b_raw_kz & ~black_double_pawn
    kp_mg, kp_eg = ew[_EW_KING_PROT_MG], ew[_EW_KING_PROT_EG]
    has_kp = (kp_mg != 0) or (kp_eg != 0)
    kp_p = _pack_swar_i32(kp_mg, kp_eg)
    mbp_p = _pack_swar_i32(ew[_EW_MINOR_BEHIND_MG], ew[_EW_MINOR_BEHIND_EG])
    ro_p = _pack_swar_i32(ew[_EW_REACH_OUT_MG], ew[_EW_REACH_OUT_EG])
    bp_p = _pack_swar_i32(ew[_EW_BISHOP_PAWNS_MG], ew[_EW_BISHOP_PAWNS_EG])
    ldb_p = _pack_swar_i32(ew[_EW_LONG_DIAG_MG], ew[_EW_LONG_DIAG_EG])
    tr_p = _pack_swar_i32(ew[_EW_TRAPPED_ROOK_MG], ew[_EW_TRAPPED_ROOK_EG])
    rqf_p = _pack_swar_i32(ew[_EW_ROOK_QFILE_MG], ew[_EW_ROOK_QFILE_EG])
    wq_p = _pack_swar_i32(ew[_EW_WEAK_QUEEN_MG], ew[_EW_WEAK_QUEEN_EG])
    kaws = (kaw_n, kaw_b, kaw_r, kaw_q)
    piece_swar = (kp_p, mbp_p, ro_p, bp_p, ldb_p, tr_p, rqf_p, wq_p)
    w_blk_c = count_bits(wp_bb & all_shr8 & CENTER_FILES) if wb_bb else 0
    b_blk_c = count_bits(bp_bb & all_shl8 & CENTER_FILES) if bb_bb else 0

    (white_attacks, white_attacks2, w_n_att, w_b_att, w_r_att, w_q_att,
     b_cnt_d, b_att_wt, b_k_att_c, w_mg_m, w_eg_m, w_mg_mp, w_mg_o, w_eg_o) = _eval_side_mob_att_core(
        True, wn_bb, wb_bb, wr_bb, wq_bb, wp_bb, w_occ, all_occ, all_pawns,
        bishop_xray_occ, w_rk_xray, q_all_bb, white_king_sq, black_king_zone, b_k_adj,
        pinned_white, w_mob_area, white_outposts, w_att_init, w_att2_init, br_bb, bb_bb,
        w_blk_c, castling_rights, has_kp, kaws, piece_swar,
    )
    (black_attacks, black_attacks2, b_n_att, b_b_att, b_r_att, b_q_att,
     w_cnt_d, w_att_wt, w_k_att_c, b_mg_m, b_eg_m, b_mg_mp, b_mg_o, b_eg_o) = _eval_side_mob_att_core(
        False, bn_bb, bb_bb, br_bb, bq_bb, bp_bb, b_occ, all_occ, all_pawns,
        bishop_xray_occ, b_rk_xray, q_all_bb, black_king_sq, white_king_zone, w_k_adj,
        pinned_black, b_mob_area, black_outposts, b_att_init, b_att2_init, wr_bb, wb_bb,
        b_blk_c, castling_rights, has_kp, kaws, piece_swar,
    )

    w_att_cnt = np.int32(count_bits(w_raw_kz & black_pawn_attacks)) + np.int32(w_cnt_d)
    b_att_cnt = np.int32(count_bits(b_raw_kz & white_pawn_attacks)) + np.int32(b_cnt_d)
    return (
        white_attacks, black_attacks, white_pawn_attacks, black_pawn_attacks,
        white_attacks2, black_attacks2, pinned_white, pinned_black,
        np.int32(w_mg_m - b_mg_m), np.int32(w_eg_m - b_eg_m),
        np.int32(w_mg_o - b_mg_o), np.int32(w_eg_o - b_eg_o),
        w_n_att, w_b_att, w_r_att, w_q_att, b_n_att, b_b_att, b_r_att, b_q_att,
        w_att_wt, w_att_cnt, w_k_att_c, b_att_wt, b_att_cnt, b_k_att_c,
        white_king_zone, black_king_zone, np.int32(w_mg_mp - b_mg_mp),
        w_mob_area, b_mob_area,
    )


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _eval_side_threats_core(
    is_w, own_p, own_ksq, own_att, own_att2, own_kn, own_bi, own_rk, own_mob_a, own_s,
    e_att, e_pa, e_np, e_str, e_wk, e_p, e_n, e_b, e_r, e_q, all_occ, restr_mg, restr_eg, ew,
):
    """Single-side threats evaluation executed sequentially for White then Black."""
    mg_t = eg_t = np.int32(0)
    safe_p = own_p & own_s
    safe_pa = (((safe_p & NOT_A_FILE) << np.uint64(7)) | ((safe_p & NOT_H_FILE) << np.uint64(9))) if is_w else (((safe_p & NOT_H_FILE) >> np.uint64(7)) | ((safe_p & NOT_A_FILE) >> np.uint64(9)))
    sp_sq = safe_pa & e_np
    if sp_sq:
        c = count_bits(sp_sq)
        mg_t += ew[_EW_THREAT_SAFE_PAWN_MG] * c
        eg_t += ew[_EW_THREAT_SAFE_PAWN_EG] * c

    minor_thr = (own_kn | own_bi) & ((e_np & e_str) | e_wk)
    if minor_thr:
        e_bbs = (e_p, e_n, e_b, e_r, e_q)
        for pt in numba.literal_unroll((0, 1, 2, 3, 4)):
            c = count_bits(minor_thr & e_bbs[pt])
            mg_t += ew[_EW_THREAT_BY_MINOR_BASE + pt * 2] * c
            eg_t += ew[_EW_THREAT_BY_MINOR_BASE + pt * 2 + 1] * c

    rook_thr = own_rk & e_wk
    if rook_thr:
        e_bbs = (e_p, e_n, e_b, e_r, e_q)
        for pt in numba.literal_unroll((0, 1, 2, 3, 4)):
            c = count_bits(rook_thr & e_bbs[pt])
            mg_t += ew[_EW_THREAT_BY_ROOK_BASE + pt * 2] * c
            eg_t += ew[_EW_THREAT_BY_ROOK_BASE + pt * 2 + 1] * c

    if (_ld_king_att(own_ksq) & e_wk) != np.uint64(0):
        mg_t += ew[_EW_THREAT_BY_KING_MG]
        eg_t += ew[_EW_THREAT_BY_KING_EG]

    hanging = e_wk & (~e_att | (e_np & own_att2))
    if hanging:
        c = count_bits(hanging)
        mg_t += ew[_EW_THREAT_HANGING_MG] * c
        eg_t += ew[_EW_THREAT_HANGING_EG] * c

    if restr_mg != 0 or restr_eg != 0:
        restr = e_att & ~e_str & own_att
        if restr:
            c = count_bits(restr)
            mg_t += restr_mg * c
            eg_t += restr_eg * c

    if is_w:
        p1 = (own_p << np.uint64(8)) & ~all_occ & ~np.uint64(0xFF00000000000000)
        p2 = ((p1 & np.uint64(0xFF0000)) << np.uint64(8)) & ~all_occ
        land = (p1 | p2) & ~e_pa & own_s
        pa = ((land & NOT_A_FILE) << np.uint64(7)) | ((land & NOT_H_FILE) << np.uint64(9))
    else:
        p1 = (own_p >> np.uint64(8)) & ~all_occ & ~np.uint64(0xFF)
        p2 = ((p1 & np.uint64(0xFF0000000000)) >> np.uint64(8)) & ~all_occ
        land = (p1 | p2) & ~e_pa & own_s
        pa = ((land & NOT_H_FILE) >> np.uint64(7)) | ((land & NOT_A_FILE) >> np.uint64(9))
    push_thr = pa & e_np
    if push_thr:
        c = count_bits(push_thr)
        mg_t += ew[_EW_THREAT_PAWN_PUSH_MG] * c
        eg_t += ew[_EW_THREAT_PAWN_PUSH_EG] * c

    if e_q != np.uint64(0) and (e_q & (e_q - np.uint64(1))) == np.uint64(0):
        eq_sq = get_lsb_index(e_q)
        safe_qt = own_mob_a & ~e_str
        koq = own_kn & _ld_knight_att(eq_sq) & safe_qt
        if koq != np.uint64(0):
            c = count_bits(koq)
            mg_t += ew[_EW_THREAT_KOQ_MG] * c
            eg_t += ew[_EW_THREAT_KOQ_EG] * c
        soq_c, soq = safe_qt & own_att2, np.uint64(0)
        if (own_bi & _ld_bishop_ray(eq_sq) & soq_c) != np.uint64(0):
            soq |= own_bi & get_bishop_attacks(eq_sq, all_occ) & soq_c
        if (own_rk & _ld_rook_ray(eq_sq) & soq_c) != np.uint64(0):
            soq |= own_rk & get_rook_attacks(eq_sq, all_occ) & soq_c
        if soq != np.uint64(0):
            c = count_bits(soq)
            mg_t += ew[_EW_THREAT_SOQ_MG] * c
            eg_t += ew[_EW_THREAT_SOQ_EG] * c
    return mg_t, eg_t


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _eval_threats_core_ptr(
    pb_ptr, ob_ptr, white_king_sq, black_king_sq, ew_ptr,
    white_attacks, black_attacks, white_pawn_attacks, black_pawn_attacks,
    white_attacks2, black_attacks2, w_n_att, w_b_att, w_r_att, b_n_att, b_b_att, b_r_att,
    w_mob_area, b_mob_area,
):
    """Sequential White-then-Black threats evaluation returning net (mg, eg)."""
    piece_bbs, occupancy_bbs, ew = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(ew_ptr, np.int32)
    wp_bb, wn_bb, wb_bb, wr_bb, wq_bb = piece_bbs[0], piece_bbs[1], piece_bbs[2], piece_bbs[3], piece_bbs[4]
    bp_bb, bn_bb, bb_bb, br_bb, bq_bb = piece_bbs[6], piece_bbs[7], piece_bbs[8], piece_bbs[9], piece_bbs[10]
    all_occ = occupancy_bbs[2]
    w_non_p, b_non_p = wn_bb | wb_bb | wr_bb | wq_bb, bn_bb | bb_bb | br_bb | bq_bb
    w_strong = white_pawn_attacks | (white_attacks2 & ~black_attacks2)
    b_strong = black_pawn_attacks | (black_attacks2 & ~white_attacks2)
    w_weak = (wp_bb | w_non_p) & black_attacks & ~w_strong
    b_weak = (bp_bb | b_non_p) & white_attacks & ~b_strong
    w_safe, b_safe = ~black_attacks | white_attacks, ~white_attacks | black_attacks
    restr_mg, restr_eg = ew[_EW_THREAT_RESTRICTED_MG], ew[_EW_THREAT_RESTRICTED_EG]

    w_mg_t, w_eg_t = _eval_side_threats_core(
        True, wp_bb, white_king_sq, white_attacks, white_attacks2, w_n_att, w_b_att, w_r_att, w_mob_area, w_safe,
        black_attacks, black_pawn_attacks, b_non_p, b_strong, b_weak, bp_bb, bn_bb, bb_bb, br_bb, bq_bb, all_occ, restr_mg, restr_eg, ew,
    )
    b_mg_t, b_eg_t = _eval_side_threats_core(
        False, bp_bb, black_king_sq, black_attacks, black_attacks2, b_n_att, b_b_att, b_r_att, b_mob_area, b_safe,
        white_attacks, white_pawn_attacks, w_non_p, w_strong, w_weak, wp_bb, wn_bb, wb_bb, wr_bb, wq_bb, all_occ, restr_mg, restr_eg, ew,
    )
    return np.int32(w_mg_t - b_mg_t), np.int32(w_eg_t - b_eg_t)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _evaluate_attacks_mobility_threats_ew_ptr(pb_ptr, ob_ptr, white_king_sq, black_king_sq, white_pawn_attacks_span, black_pawn_attacks_span, castling_rights, ew_ptr):
    """Compatibility AMT aggregator sharing _eval_mob_att_core_ptr and _eval_threats_core_ptr."""
    (w_att, b_att, w_pa, b_pa, w_att2, b_att2, pin_w, pin_b,
     mg_mob, eg_mob, mg_out, eg_out,
     w_na, w_ba, w_ra, w_qa, b_na, b_ba, b_ra, b_qa,
     w_wt, w_cnt, w_kac, b_wt, b_cnt, b_kac,
     w_kz, b_kz, mg_mob_p, w_ma, b_ma) = _eval_mob_att_core_ptr(pb_ptr, ob_ptr, white_king_sq, black_king_sq, white_pawn_attacks_span, black_pawn_attacks_span, castling_rights, ew_ptr)
    mg_thr, eg_thr = _eval_threats_core_ptr(
        pb_ptr, ob_ptr, white_king_sq, black_king_sq, ew_ptr,
        w_att, b_att, w_pa, b_pa, w_att2, b_att2, w_na, w_ba, w_ra, b_na, b_ba, b_ra, w_ma, b_ma,
    )
    return (
        w_att, b_att, w_pa, b_pa, w_att2, b_att2, pin_w, pin_b,
        mg_mob, eg_mob, mg_thr, eg_thr, mg_out, eg_out,
        w_na, w_ba, w_ra, w_qa, b_na, b_ba, b_ra, b_qa,
        w_wt, w_cnt, w_kac, b_wt, b_cnt, b_kac, w_kz, b_kz, mg_mob_p,
    )


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _evaluate_attacks_mobility_threats_ew(piece_bbs, occupancy_bbs, white_king_sq, black_king_sq, white_pawn_attacks_span, black_pawn_attacks_span, castling_rights, ew):
    """Compatibility wrapper forwarding arrays to _evaluate_attacks_mobility_threats_ew_ptr."""
    return _evaluate_attacks_mobility_threats_ew_ptr(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), np.int64(white_king_sq), np.int64(black_king_sq), np.uint64(white_pawn_attacks_span), np.uint64(black_pawn_attacks_span), np.uint8(castling_rights), array_data_ptr(ew))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _eval_side_ks_danger(
    ksq, e_att_bb, f_att_bb, kzone, att_wt, att_c, k_ac,
    en_n, en_b, en_r, en_q, f_att2, e_att2, f_qa,
    p_cnt, fa, fd, mg_md, mg_sh, k_ndef,
    f_q, e_q, e_r, f_occ, all_occ, ew,
):
    """Single-side king danger scalar (sequential evaluation cuts register spills)."""
    occ_xray = all_occ ^ f_q
    r_rays = get_rook_attacks(ksq, occ_xray) if ((_ld_rook_ray(ksq) & (en_r | en_q)) != np.uint64(0)) else np.uint64(0)
    b_rays = get_bishop_attacks(ksq, occ_xray) if ((_ld_bishop_ray(ksq) & (en_b | en_q)) != np.uint64(0)) else np.uint64(0)

    weak = e_att_bb & ~f_att2 & (~f_att_bb | _ld_king_att(ksq) | f_qa)
    safe = ~f_occ & (~f_att_bb | (weak & e_att2))
    sc_units, unsafe_chk = np.int32(0), np.uint64(0)

    r_sc = r_rays & safe & en_r
    if r_sc != np.uint64(0): sc_units += ew[_EW_SC_R]
    else: unsafe_chk |= r_rays & en_r
    q_sc = (r_rays | b_rays) & safe & en_q & ~f_qa & ~r_sc
    if q_sc != np.uint64(0): sc_units += ew[_EW_SC_Q]
    b_sc = b_rays & safe & en_b & ~q_sc
    if b_sc != np.uint64(0): sc_units += ew[_EW_SC_B]
    else: unsafe_chk |= b_rays & en_b
    n_chk = _ld_knight_att(ksq) & en_n
    if (n_chk & safe) != np.uint64(0): sc_units += ew[_EW_SC_N]
    else: unsafe_chk |= n_chk

    flank_t = (((ew[_EW_FLANK_ATT_NUM] * fa * fa) // KING_FLANK_ATTACK_DEN) * np.int32(100)) // np.int32(128)
    flank_dt = (ew[_EW_FLANK_DEF_MULT] * fd * np.int32(100)) // np.int32(128)
    kd = (att_c * att_wt + sc_units + ew[_EW_KD_WEAK] * count_bits(kzone & weak) + ew[_EW_KD_UNSAFE] * count_bits(unsafe_chk) + ew[_EW_KD_ATT] * k_ac + ew[_EW_KD_BLOCK] * p_cnt + flank_t + mg_md - _trunc_div(ew[_EW_SHELTER_FB_NUM] * mg_sh, KING_SHELTER_FEEDBACK_DEN) - flank_dt + ew[_EW_KD_OFF])
    if k_ndef:
        kd -= ew[_EW_KD_NDEF]
    if not e_q:
        kd -= ew[_EW_KD_NOQ] if e_r else ew[_EW_KD_NOQ_ROOKLESS]
    return kd


_AMT_KS_RET_SIG = numba.types.Tuple([
    numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.int32, numba.int32,
])
_AMT_KS_ARG_TYS = (
    numba.int64, numba.int64, numba.int64, numba.int64,
    numba.uint64, numba.uint64, numba.uint8,
    numba.int32, numba.int32, numba.int32, numba.int32, numba.int64,
)
_call_eval_amt_ks_sym = make_direct_sym_caller("chess_old_fn_eval_amt_ks", _AMT_KS_RET_SIG, _AMT_KS_ARG_TYS)


@njit_sig(_AMT_KS_RET_SIG(*_AMT_KS_ARG_TYS), fn_slot=FN_EVAL_AMT_KS, fn_sym="chess_old_fn_eval_amt_ks", cache=True, boundscheck=False, fastmath=True, inline='never')
def _evaluate_amt_ks_ptr(pb_ptr, ob_ptr, white_king_sq, black_king_sq, w_pspan, b_pspan, castling_rights, w_mg_sh, b_mg_sh, w_eg_sh, b_eg_sh, ew_ptr):
    """Fused zero-spill AMT + king-safety bundle returning compact 8-tuple."""
    piece_bbs, occupancy_bbs, ew = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(ew_ptr, np.int32)
    (w_att, b_att, w_pa, b_pa, w_att2, b_att2, pin_w, pin_b,
     mg_mob, eg_mob, mg_out, eg_out,
     w_na, w_ba, w_ra, w_qa, b_na, b_ba, b_ra, b_qa,
     w_wt, w_cnt, w_kac, b_wt, b_cnt, b_kac,
     w_kz, b_kz, mg_mob_p, w_ma, b_ma) = _eval_mob_att_core_ptr(pb_ptr, ob_ptr, white_king_sq, black_king_sq, w_pspan, b_pspan, castling_rights, ew_ptr)
    mg_thr, eg_thr = _eval_threats_core_ptr(
        pb_ptr, ob_ptr, white_king_sq, black_king_sq, ew_ptr,
        w_att, b_att, w_pa, b_pa, w_att2, b_att2, w_na, w_ba, w_ra, b_na, b_ba, b_ra, w_ma, b_ma,
    )

    wp_bb, wr_bb, wq_bb = piece_bbs[0], piece_bbs[3], piece_bbs[4]
    bp_bb, br_bb, bq_bb = piece_bbs[6], piece_bbs[9], piece_bbs[10]
    w_occ, b_occ, all_occ = occupancy_bbs[0], occupancy_bbs[1], occupancy_bbs[2]
    all_pawns = wp_bb | bp_bb
    w_flank, b_flank = _ld_king_flank(white_king_sq & 7), _ld_king_flank(black_king_sq & 7)
    w_fa_mask, b_fa_mask = w_flank & np.uint64(0x000000FFFFFFFFFF), b_flank & np.uint64(0xFFFFFFFFFF000000)
    w_b1, b_b1 = b_att & w_fa_mask, w_att & b_fa_mask
    w_fatt, w_fdef = count_bits(w_b1) + count_bits(w_b1 & b_att2), count_bits(w_att & w_fa_mask)
    b_fatt, b_fdef = count_bits(b_b1) + count_bits(b_b1 & w_att2), count_bits(b_att & b_fa_mask)
    w_ndef = (w_na & _ld_king_att(white_king_sq)) != np.uint64(0)
    b_ndef = (b_na & _ld_king_att(black_king_sq)) != np.uint64(0)
    w_pin_c, b_pin_c = np.int32(count_bits(pin_w)), np.int32(count_bits(pin_b))

    w_danger = _eval_side_ks_danger(
        white_king_sq, b_att, w_att, w_kz, w_wt, w_cnt, w_kac,
        b_na, b_ba, b_ra, b_qa, w_att2, b_att2, w_qa,
        w_pin_c, np.int32(w_fatt), np.int32(w_fdef), np.int32(-mg_mob_p), np.int32(w_mg_sh), w_ndef,
        wq_bb, bq_bb, br_bb, b_occ, all_occ, ew,
    )
    b_danger = _eval_side_ks_danger(
        black_king_sq, w_att, b_att, b_kz, b_wt, b_cnt, b_kac,
        w_na, w_ba, w_ra, w_qa, b_att2, w_att2, b_qa,
        b_pin_c, np.int32(b_fatt), np.int32(b_fdef), np.int32(mg_mob_p), np.int32(b_mg_sh), b_ndef,
        bq_bb, wq_bb, wr_bb, w_occ, all_occ, ew,
    )

    kd_thr = ew[_EW_KD_THR]
    if w_danger > kd_thr:
        w_pen_mg, w_pen_eg = (w_danger * w_danger * ew[_EW_OUT_MG_NUM]) // KING_DANGER_OUT_MG_DEN, (w_danger * ew[_EW_OUT_EG_NUM]) // KING_DANGER_OUT_EG_DEN
    else:
        w_pen_mg = w_pen_eg = np.int32(0)
    if b_danger > kd_thr:
        b_pen_mg, b_pen_eg = (b_danger * b_danger * ew[_EW_OUT_MG_NUM]) // KING_DANGER_OUT_MG_DEN, (b_danger * ew[_EW_OUT_EG_NUM]) // KING_DANGER_OUT_EG_DEN
    else:
        b_pen_mg = b_pen_eg = np.int32(0)

    pawnless_mg, pawnless_eg, fatt_mg, fatt_eg = ew[_EW_PAWNLESS_MG], ew[_EW_PAWNLESS_EG], ew[_EW_FLANK_ATT_MG], ew[_EW_FLANK_ATT_EG]
    w_ext_mg = fatt_mg * w_fatt + (pawnless_mg if (all_pawns & w_flank) == np.uint64(0) else np.int32(0))
    w_ext_eg = fatt_eg * w_fatt + (pawnless_eg if (all_pawns & w_flank) == np.uint64(0) else np.int32(0))
    b_ext_mg = fatt_mg * b_fatt + (pawnless_mg if (all_pawns & b_flank) == np.uint64(0) else np.int32(0))
    b_ext_eg = fatt_eg * b_fatt + (pawnless_eg if (all_pawns & b_flank) == np.uint64(0) else np.int32(0))

    mg_ks = (np.int32(w_mg_sh) + w_ext_mg - w_pen_mg) - (np.int32(b_mg_sh) + b_ext_mg - b_pen_mg)
    eg_ks = _trunc_div(((np.int32(w_eg_sh) + w_ext_eg - w_pen_eg) - (np.int32(b_eg_sh) + b_ext_eg - b_pen_eg)) * ew[_EW_EG_SAFE_SCALE], np.int32(100))
    kp_dist_eg = ew[_EW_KING_PAWN_DIST_EG]
    eg_ks += _side_king_pawn_prox(wp_bb, white_king_sq, kp_dist_eg) - _side_king_pawn_prox(bp_bb, black_king_sq, kp_dist_eg)
    return w_att, b_att, w_pa, b_pa, pin_w, pin_b, np.int32(mg_mob + mg_out + mg_thr + mg_ks), np.int32(eg_mob + eg_out + eg_thr + eg_ks)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def evaluate_attacks_mobility_threats(piece_bbs, occupancy_bbs, white_king_sq, black_king_sq, white_pawn_attacks_span, black_pawn_attacks_span, castling_rights):
    """Default-weight wrapper around _evaluate_attacks_mobility_threats_ew."""
    return _evaluate_attacks_mobility_threats_ew(piece_bbs, occupancy_bbs, white_king_sq, black_king_sq, white_pawn_attacks_span, black_pawn_attacks_span, castling_rights, DEFAULT_EVAL_WEIGHTS)


@numba.njit(cache=True, inline="always")
def _eval_kp_side_pawns(is_white, own_pawns, enemy_pawns, own_king_bb, enemy_king_sq, other_occ, side_to_move, unstoppable_bonus):
    score, cnt, temp = np.int32(0), 0, own_pawns
    pawn_eg = _ld_eg_mat(0)
    while temp:
        sq = get_lsb_index(temp)
        cnt += 1
        _, pst_eg = _unpack_swar(_ld_pst_packed(0, sq if is_white else (sq ^ 56)))
        score += pawn_eg + pst_eg
        fwd_mask = _ld_w_fwd_file(sq) if is_white else _ld_b_fwd_file(sq)
        pass_mask = _ld_w_passed_mask(sq) if is_white else _ld_b_passed_mask(sq)
        if not (pass_mask & enemy_pawns) and not (fwd_mask & own_pawns):
            rel_rank = (sq >> 3) if is_white else (7 - (sq >> 3))
            steps = 7 - rel_rank
            if rel_rank == 1:
                s1, s2 = ((sq + 8, sq + 16) if is_white else (sq - 8, sq - 16))
                if not (other_occ & ((np.uint64(1) << np.uint64(s1)) | (np.uint64(1) << np.uint64(s2)))):
                    steps = 5
            if fwd_mask & own_king_bb:
                steps += 1
            prom_sq = ((sq & 7) + 56) if is_white else (sq & 7)
            adj = steps + (1 if side_to_move == (1 if is_white else 0) else 0)
            if _ld_cheb(enemy_king_sq, prom_sq) > adj:
                score += unstoppable_bonus
        temp &= temp - np.uint64(1)
    return score, cnt


_KP_EG_RET_SIG = numba.types.Tuple([numba.int32, numba.int64, numba.int64, numba.int64, numba.int64])
_KP_EG_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.uint8, numba.int64)
_call_eval_kp_eg_sym = make_direct_sym_caller("chess_old_fn_eval_kp_eg", _KP_EG_RET_SIG, _KP_EG_ARG_TYS)


@njit_sig(_KP_EG_RET_SIG(*_KP_EG_ARG_TYS), fn_sym="chess_old_fn_eval_kp_eg", cache=True, boundscheck=False, fastmath=True, inline='never')
def _evaluate_king_pawn_endgame_ptr(pb_ptr, ob_ptr, gs_ptr, castling_rights, ctx_ptr):
    """Out-of-line zero-NRT King+Pawn endgame evaluation including square-of-the-pawn rule."""
    piece_bbs, occupancy_bbs, game_state = _pb(pb_ptr), _ob(ob_ptr), _gs(gs_ptr)
    ptrs = _ptrs(ctx_ptr)
    ew_ptr = ptrs[RP_EW]
    ew = int_to_ptr(ew_ptr, np.int32)
    side_to_move = game_state[0]
    white_pawns, black_pawns = piece_bbs[0], piece_bbs[6]
    w_ksq, b_ksq, all_occ, unstop = get_lsb_index(piece_bbs[5]), get_lsb_index(piece_bbs[11]), occupancy_bbs[2], ew[_EW_UNSTOPPABLE_PAWN]
    w_sc, wp_cnt = _eval_kp_side_pawns(True, white_pawns, black_pawns, piece_bbs[5], b_ksq, all_occ ^ piece_bbs[5], side_to_move, unstop)
    b_sc, bp_cnt = _eval_kp_side_pawns(False, black_pawns, white_pawns, piece_bbs[11], w_ksq, all_occ ^ piece_bbs[11], side_to_move, unstop)
    _, w_keg = _unpack_swar(_ld_pst_packed(5, w_ksq))
    _, b_keg = _unpack_swar(_ld_pst_packed(5, b_ksq ^ 56))
    score = np.int32(w_sc - b_sc + w_keg - b_keg)

    res = evaluate_pawn_structure_kings_ptr(pb_ptr, game_state[PAWN_KEY_INDEX], castling_rights, w_ksq, b_ksq, ptrs[RP_PAWN_TBL], ew_ptr)
    score += res[1]
    w_att = (((white_pawns & NOT_A_FILE) << np.uint64(7)) | ((white_pawns & NOT_H_FILE) << np.uint64(9))) | _ld_king_att(w_ksq)
    b_att = (((black_pawns & NOT_H_FILE) >> np.uint64(7)) | ((black_pawns & NOT_A_FILE) >> np.uint64(9))) | _ld_king_att(b_ksq)
    _, eg_passed, _ = _call_eval_passed_sym(pb_ptr, ob_ptr, np.uint64(w_att), np.uint64(b_att), np.uint64(res[6]), np.uint64(res[7]), np.int64(w_ksq), np.int64(b_ksq), ew_ptr)
    score += eg_passed

    temp_pawns = white_pawns | black_pawns
    while temp_pawns:
        sq = get_lsb_index(temp_pawns)
        score += (_ld_manhattan(b_ksq, sq) - _ld_manhattan(w_ksq, sq)) * KING_PAWN_PROXIMITY_FACTOR
        temp_pawns &= temp_pawns - np.uint64(1)
    return np.int32(score), np.int64(wp_cnt), np.int64(bp_cnt), np.int64(w_ksq), np.int64(b_ksq)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _evaluate_king_pawn_endgame(piece_bbs, occupancy_bbs, game_state, castling_rights, search_context, eval_weights=None):
    return _call_eval_kp_eg_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), np.uint8(castling_rights), as_ctx_ptr(search_context))


@numba.njit(cache=True, inline="always")
def _material_mg_eg(piece_type, ew):
    """MG/EG unit value; pawn/king from constants; N/B/R/Q runtime-tunable."""
    if piece_type == 1: return ew[_EW_MAT_N_MG], ew[_EW_MAT_N_EG]
    if piece_type == 2: return ew[_EW_MAT_B_MG], ew[_EW_MAT_B_EG]
    if piece_type == 3: return ew[_EW_MAT_R_MG], ew[_EW_MAT_R_EG]
    if piece_type == 4: return ew[_EW_MAT_Q_MG], ew[_EW_MAT_Q_EG]
    return _ld_mg_mat(piece_type), _ld_eg_mat(piece_type)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _evaluate_space_ew(piece_bbs, white_attacks, black_attacks, white_pawn_attacks, black_pawn_attacks, piece_counts, npm, ew):
    """Evaluate space control advantage (midgame only)."""
    if npm < ew[_EW_SPACE_THR]: return np.int32(0)
    wp, bp = piece_bbs[0], piece_bbs[6]
    w_safe = np.uint64(0x000000003C3C3C00) & ~wp & ~black_pawn_attacks
    b_safe = np.uint64(0x003C3C3C00000000) & ~bp & ~white_pawn_attacks
    w_behind = wp | (wp >> np.uint64(8))
    w_behind |= w_behind >> np.uint64(16)
    b_behind = bp | (bp << np.uint64(8))
    b_behind |= b_behind << np.uint64(16)
    w_b = count_bits(w_safe) + count_bits(w_behind & w_safe & ~black_attacks)
    b_b = count_bits(b_safe) + count_bits(b_behind & b_safe & ~white_attacks)
    w_w = piece_counts[0] + piece_counts[1] + piece_counts[2] + piece_counts[3] + piece_counts[4]
    b_w = piece_counts[6] + piece_counts[7] + piece_counts[8] + piece_counts[9] + piece_counts[10]
    sdiv = max(np.int32(1), ew[_EW_SPACE_BONUS_DIV] * ew[_EW_SPACE_SCALE_DIV])
    return np.int32((w_b * w_w * w_w) // sdiv - (b_b * b_w * b_w) // sdiv)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _compute_initiative(mg, eg, piece_bbs, passed_count, white_king_sq, black_king_sq):
    """Compute SF11-style initiative complexity adjustment."""
    wf, bf, wr, br = white_king_sq & 7, black_king_sq & 7, white_king_sq >> 3, black_king_sq >> 3
    outflank = abs(wf - bf) - abs(wr - br)
    inf_v = np.int32(1) if ((wr > 3) or (br < 4)) else np.int32(0)
    pawns = piece_bbs[0] | piece_bbs[6]
    both_fl = ((pawns & QUEEN_SIDE_BB) != np.uint64(0)) and ((pawns & KING_SIDE_BB) != np.uint64(0))
    both_v = np.int32(1) if both_fl else np.int32(0)
    unwin_v = np.int32(1) if ((passed_count == 0) and (outflank < 0) and not both_fl) else np.int32(0)
    pcnt = count_bits(pawns)

    mg_c = (INITIATIVE_PASSED_WEIGHT_MG * passed_count + INITIATIVE_PAWN_WEIGHT_MG * pcnt + INITIATIVE_OUTFLANKING_WEIGHT_MG * outflank + INITIATIVE_INFILTRATION_WEIGHT_MG * inf_v + INITIATIVE_BOTH_FLANKS_WEIGHT_MG * both_v - INITIATIVE_ALMOST_UNWIN_WEIGHT_MG * unwin_v + INITIATIVE_OFFSET_MG)
    eg_c = (INITIATIVE_PASSED_WEIGHT_EG * passed_count + INITIATIVE_PAWN_WEIGHT_EG * pcnt + INITIATIVE_OUTFLANKING_WEIGHT_EG * outflank + INITIATIVE_INFILTRATION_WEIGHT_EG * inf_v + INITIATIVE_BOTH_FLANKS_WEIGHT_EG * both_v - INITIATIVE_ALMOST_UNWIN_WEIGHT_EG * unwin_v + INITIATIVE_OFFSET_EG)
    mg_s = np.int32(1) if mg > 0 else (np.int32(-1) if mg < 0 else np.int32(0))
    eg_s = np.int32(1) if eg > 0 else (np.int32(-1) if eg < 0 else np.int32(0))
    return mg_s * max(min(mg_c + INITIATIVE_MG_OFFSET, np.int32(0)), -abs(mg)), eg_s * max(eg_c, -abs(eg))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _compute_initiative_ew(mg, eg, piece_bbs, passed_count, white_king_sq, black_king_sq, ew):
    """Compute SF11-style initiative complexity adjustment with runtime ew overrides."""
    wf, bf, wr, br = white_king_sq & 7, black_king_sq & 7, white_king_sq >> 3, black_king_sq >> 3
    outflank = abs(wf - bf) - abs(wr - br)
    inf_v = np.int32(1) if ((wr > 3) or (br < 4)) else np.int32(0)
    pawns = piece_bbs[0] | piece_bbs[6]
    both_fl = ((pawns & QUEEN_SIDE_BB) != np.uint64(0)) and ((pawns & KING_SIDE_BB) != np.uint64(0))
    both_v = np.int32(1) if both_fl else np.int32(0)
    unwin_v = np.int32(1) if ((passed_count == 0) and (outflank < 0) and not both_fl) else np.int32(0)
    pcnt = count_bits(pawns)

    mg_c = (INITIATIVE_PASSED_WEIGHT_MG * passed_count + INITIATIVE_PAWN_WEIGHT_MG * pcnt + INITIATIVE_OUTFLANKING_WEIGHT_MG * outflank + INITIATIVE_INFILTRATION_WEIGHT_MG * inf_v + INITIATIVE_BOTH_FLANKS_WEIGHT_MG * both_v - INITIATIVE_ALMOST_UNWIN_WEIGHT_MG * unwin_v + ew[_EW_INIT_OFF_MG])
    eg_c = (ew[_EW_INIT_PASS_EG] * passed_count + ew[_EW_INIT_PAWN_EG] * pcnt + INITIATIVE_OUTFLANKING_WEIGHT_EG * outflank + INITIATIVE_INFILTRATION_WEIGHT_EG * inf_v + INITIATIVE_BOTH_FLANKS_WEIGHT_EG * both_v - INITIATIVE_ALMOST_UNWIN_WEIGHT_EG * unwin_v + ew[_EW_INIT_OFF_EG])
    mg_s = np.int32(1) if mg > 0 else (np.int32(-1) if mg < 0 else np.int32(0))
    eg_s = np.int32(1) if eg > 0 else (np.int32(-1) if eg < 0 else np.int32(0))
    return mg_s * max(min(mg_c + INITIATIVE_MG_OFFSET, np.int32(0)), -abs(mg)), eg_s * max(eg_c, -abs(eg))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _apply_rule50_damping(value, rule50):
    r50 = np.int64(rule50)
    v = np.int64(value)
    return np.int32(v) if r50 <= 0 else np.int32(v - _trunc_div(v * r50, np.int64(EVAL_RULE50_DAMPING_DIV)))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _finish_tapered_eval(pb_ptr, ob_ptr, gs_ptr, phase, mg_score, eg_score, c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, w_ksq, b_ksq, tempo, side_to_move):
    """Zero-NRT endgame scaling, phase taper, tempo, rule50 damping, and VALUE_KNOWN_WIN clamp."""
    rule50 = np.int32(int_to_ptr(gs_ptr, np.uint64)[3])
    w_mm, b_mm = c1 + c2 + c3 + c4, c7 + c8 + c9 + c10
    p_strong = c0 if eg_score > 0 else c6
    if (w_mm > 1 or b_mm > 1) and p_strong >= 4 and rule50 <= 12 and (c2 != 1 or c8 != 1):
        eg_t = eg_score
    else:
        sf = _call_endgame_sf_sym(pb_ptr, ob_ptr, np.int32(side_to_move), rule50, np.int32(eg_score), c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, w_ksq, b_ksq)
        eg_t = _trunc_div_pow2(eg_score * sf, 6) if sf != SCALE_FACTOR_NORMAL else eg_score
    final_sc = _trunc_div_pow2(mg_score * phase + eg_t * (MAX_PHASE - phase), 7)
    val = (final_sc + tempo) if side_to_move == 0 else (-final_sc + tempo)
    val = _apply_rule50_damping(val, rule50)
    if val >= VALUE_KNOWN_WIN: return np.int32(VALUE_KNOWN_WIN - 1)
    if val <= -VALUE_KNOWN_WIN: return np.int32(-VALUE_KNOWN_WIN + 1)
    return np.int32(val)


eval_return_type = numba.types.Tuple([numba.int32, numba.uint64, numba.uint64])
_EVAL_POS_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.boolean, numba.int64)
_call_eval_pos = make_indirect_caller(eval_return_type, _EVAL_POS_ARG_TYS)
_call_eval_pos_sym = make_direct_sym_caller("chess_old_fn_eval_pos", eval_return_type, _EVAL_POS_ARG_TYS)


@njit_sig(eval_return_type(*_EVAL_POS_ARG_TYS), fn_slot=FN_EVAL, fn_sym="chess_old_fn_eval_pos", cache=True, boundscheck=False, fastmath=True, inline='never')
def _evaluate_position_raw(pb_ptr, ob_ptr, gs_ptr, lazy, ctx_ptr):
    """Zero-NRT tapered HCE evaluation operating on raw int64 pointers (1-overload JIT)."""
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    ptrs = _ptrs(ctx_ptr)
    ew_ptr = ptrs[RP_EW]
    side_to_move, ew = game_state[0], int_to_ptr(ew_ptr, np.int32)
    r50 = game_state[3]

    wp, wn, wb, wr, wq, wk = piece_bbs[0], piece_bbs[1], piece_bbs[2], piece_bbs[3], piece_bbs[4], piece_bbs[5]
    bp, bn, bb, br, bq, bk = piece_bbs[6], piece_bbs[7], piece_bbs[8], piece_bbs[9], piece_bbs[10], piece_bbs[11]
    w_np, b_np = wn | wb | wr | wq, bn | bb | br | bq
    w_nk, b_nk = wp | w_np, bp | b_np
    if (w_nk & (w_nk - np.uint64(1))) == np.uint64(0) or (b_nk & (b_nk - np.uint64(1))) == np.uint64(0):
        m1_m, m1_e = _material_mg_eg(1, ew)
        m2_m, m2_e = _material_mg_eg(2, ew)
        m3_m, m3_e = _material_mg_eg(3, ew)
        m4_m, m4_e = _material_mg_eg(4, ew)
        hit, sp_sc = _call_eval_special_eg_sym(pb_ptr, ob_ptr, gs_ptr, np.int32(0), _ld_mg_mat(0), m1_m, m2_m, m3_m, m4_m, _ld_eg_mat(0), m1_e, m2_e, m3_e, m4_e)
        if hit:
            return np.int32(sp_sc if side_to_move == 0 else -sp_sc), PINNED_UNCOMPUTED_SENTINEL, PINNED_UNCOMPUTED_SENTINEL

    if (w_np | b_np) == 0:
        score, wp_c, bp_c, wksq, bksq = _call_eval_kp_eg_sym(pb_ptr, ob_ptr, gs_ptr, np.uint8(game_state[1]), ctx_ptr)
        sf = _call_endgame_sf_sym(pb_ptr, ob_ptr, np.int32(side_to_move), np.int32(r50), np.int32(score), np.int32(wp_c), np.int32(0), np.int32(0), np.int32(0), np.int32(0), np.int32(bp_c), np.int32(0), np.int32(0), np.int32(0), np.int32(0), np.int64(wksq), np.int64(bksq))
        if sf == SCALE_FACTOR_DRAW:
            return np.int32(0), PINNED_UNCOMPUTED_SENTINEL, PINNED_UNCOMPUTED_SENTINEL
        if sf != SCALE_FACTOR_NORMAL:
            score = _trunc_div_pow2(score * sf, 6)
        tempo = ew[_EW_TEMPO]
        f_sc = np.int32(score + tempo) if side_to_move == 0 else np.int32(-score + tempo)
        return _apply_rule50_damping(f_sc, r50), PINNED_UNCOMPUTED_SENTINEL, PINNED_UNCOMPUTED_SENTINEL

    white_king_sq = get_lsb_index(wk) if wk else np.int8(0)
    black_king_sq = get_lsb_index(bk) if bk else np.int8(0)
    c0, c1, c2, c3, c4 = (np.int32(count_bits(wp)), np.int32(count_bits(wn)), np.int32(count_bits(wb)), np.int32(count_bits(wr)), np.int32(count_bits(wq)))
    c6, c7, c8, c9, c10 = (np.int32(count_bits(bp)), np.int32(count_bits(bn)), np.int32(count_bits(bb)), np.int32(count_bits(br)), np.int32(count_bits(bq)))
    piece_counts = (c0, c1, c2, c3, c4, np.int32(1), c6, c7, c8, c9, c10, np.int32(1))

    psqt_p = game_state[PSQT_SCORE_INDEX]
    psqt_mg, psqt_eg = np.int32(np.uint32(psqt_p)), np.int32(np.uint32((psqt_p + np.uint64(0x80000000)) >> np.uint64(32)))
    mat_mg, mat_eg, npm, phase = _probe_material_table_ptr(c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, ew_ptr, ptrs[RP_MAT_TBL])
    mg_score, eg_score = np.int32(psqt_mg + mat_mg), np.int32(psqt_eg + mat_eg)

    if lazy:
        return _finish_tapered_eval(pb_ptr, ob_ptr, gs_ptr, phase, mg_score, eg_score, c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, np.int64(white_king_sq), np.int64(black_king_sq), np.int32(0), side_to_move), PINNED_UNCOMPUTED_SENTINEL, PINNED_UNCOMPUTED_SENTINEL

    castling_rights = np.uint8(game_state[1])
    (mg_pawn, eg_pawn, w_mg_sh, w_eg_sh, b_mg_sh, b_eg_sh, w_passed, b_passed, w_pspan, b_pspan) = evaluate_pawn_structure_kings_ptr(pb_ptr, game_state[PAWN_KEY_INDEX], castling_rights, white_king_sq, black_king_sq, ptrs[RP_PAWN_TBL], ew_ptr)
    mg_score += mg_pawn
    eg_score += eg_pawn

    if abs(_trunc_div_pow2(mg_score + eg_score, 1)) > LAZY_EVAL_THRESHOLD + npm // 64:
        res_sc = _finish_tapered_eval(pb_ptr, ob_ptr, gs_ptr, phase, mg_score, eg_score, c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, np.int64(white_king_sq), np.int64(black_king_sq), np.int32(0), side_to_move)
        return res_sc, PINNED_UNCOMPUTED_SENTINEL, PINNED_UNCOMPUTED_SENTINEL

    w_att, b_att, w_pa, b_pa, pin_w, pin_b, mg_amt_ks, eg_amt_ks = _call_eval_amt_ks_sym(
        pb_ptr, ob_ptr, np.int64(white_king_sq), np.int64(black_king_sq),
        np.uint64(w_pspan), np.uint64(b_pspan), np.uint8(castling_rights),
        np.int32(w_mg_sh), np.int32(b_mg_sh), np.int32(w_eg_sh), np.int32(b_eg_sh), ew_ptr,
    )
    if (w_passed | b_passed) != np.uint64(0):
        mg_pass, eg_pass, passed_cnt = _call_eval_passed_sym(pb_ptr, ob_ptr, np.uint64(w_att), np.uint64(b_att), np.uint64(w_passed), np.uint64(b_passed), np.int64(white_king_sq), np.int64(black_king_sq), ew_ptr)
        mg_score += mg_pass
        eg_score += eg_pass
    else:
        passed_cnt = np.int32(0)

    mg_coord, eg_coord = evaluate_piece_coordination_ptr(pb_ptr, piece_counts, ew_ptr)
    mg_score += mg_amt_ks + mg_coord
    eg_score += eg_amt_ks + eg_coord
    mg_score += _evaluate_space_ew(piece_bbs, w_att, b_att, w_pa, b_pa, piece_counts, npm, ew)
    mg_init, eg_init = _compute_initiative_ew(mg_score, eg_score, piece_bbs, passed_cnt, white_king_sq, black_king_sq, ew)
    mg_score += mg_init
    eg_score += eg_init

    res_score = _finish_tapered_eval(pb_ptr, ob_ptr, gs_ptr, phase, mg_score, eg_score, c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, np.int64(white_king_sq), np.int64(black_king_sq), ew[_EW_TEMPO], side_to_move)
    return res_score, pin_w, pin_b


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, lazy, search_context):
    """Compatibility wrapper forwarding arrays & SearchContext/ptr to zero-NRT _evaluate_position_raw."""
    ctx_p = as_ctx_ptr(search_context)
    return _call_eval_pos_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), bool(lazy), ctx_p)


def evaluate_position(piece_bbs, occupancy_bbs, game_state, lazy: bool = False):
    """Pure-Python convenience wrapper backed lazily by a default SearchContext."""
    global _DEFAULT_EVAL_CTX
    if _DEFAULT_EVAL_CTX is None:
        _DEFAULT_EVAL_CTX = create_default_search_context(tt_mb=1)
    pawn_key = np.uint64(game_state[PAWN_KEY_INDEX])
    pawn_keys = _DEFAULT_EVAL_CTX.pawn_table_keys
    pawn_keys[int(pawn_key) & (len(pawn_keys) - 1)] = pawn_key ^ np.uint64(1)
    return _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, bool(lazy), _DEFAULT_EVAL_CTX)
