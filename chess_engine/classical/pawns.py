"""Pawn structure evaluation, passed-pawn/shield tables, pawn hash table, and coordination."""
import numba
from numba import types
import numpy as np

from chess_engine.classical import constants as _classical_constants
from chess_engine.classical.constants import *
from tune_eval_match.eval_weights import default_eval_weights
from chess_engine.classical.bitboard_utils import (
    get_lsb_index, get_msb_index, count_bits, FILE_MASKS, _ld_file_mask,
)
from chess_engine.classical.material import _trunc_div
from chess_engine.classical.move_generator import PAWN_ATTACKS, _ld_pawn_att
from chess_engine.classical.engine_types import (
    piece_bbs_signature, piece_counts_signature, _pb, int_to_ptr, carray_from_addr,
    array_data_ptr, numba_pawn_table_entry_type, njit_sig,
    register_shared_table, make_sym_loader_1d, make_sym_loader_2d, make_direct_sym_caller,
    _ld_bb_sq, _ld_rank_mask,
)

CENTER_FILES = np.uint64(0x3C3C3C3C3C3C3C3C)


def _init_pawn_tables():
    """Precompute distance matrices and bitboard geometry masks for pawn structure eval."""
    man = np.zeros((64, 64), dtype=np.int32)
    cheb = np.zeros((64, 64), dtype=np.int32)
    for s1 in range(64):
        r1, f1 = s1 >> 3, s1 & 7
        for s2 in range(64):
            dr, df = abs(r1 - (s2 >> 3)), abs(f1 - (s2 & 7))
            man[s1, s2] = dr + df
            cheb[s1, s2] = max(dr, df)

    adj = np.array([(FILE_MASKS[f - 1] if f > 0 else np.uint64(0)) | (FILE_MASKS[f + 1] if f < 7 else np.uint64(0)) for f in range(8)], dtype=np.uint64)

    w_fwd, b_fwd = np.zeros(64, dtype=np.uint64), np.zeros(64, dtype=np.uint64)
    w_pass, b_pass = np.zeros(64, dtype=np.uint64), np.zeros(64, dtype=np.uint64)
    w_fwd_f, b_fwd_f = np.zeros(64, dtype=np.uint64), np.zeros(64, dtype=np.uint64)
    phalanx, w_sup, b_sup = np.zeros(64, dtype=np.uint64), np.zeros(64, dtype=np.uint64), np.zeros(64, dtype=np.uint64)
    w_bwd, b_bwd = np.zeros(64, dtype=np.uint64), np.zeros(64, dtype=np.uint64)

    for sq in range(64):
        r, f = sq >> 3, sq & 7
        wm = np.uint64(0)
        for rr in range(r + 1, 8):
            wm |= RANK_MASKS[rr]
        bm = np.uint64(0)
        for rr in range(r):
            bm |= RANK_MASKS[rr]
        w_fwd[sq], b_fwd[sq] = wm, bm
        span_files = FILE_MASKS[f] | adj[f]
        w_pass[sq], b_pass[sq] = span_files & wm, span_files & bm
        w_fwd_f[sq], b_fwd_f[sq] = wm & FILE_MASKS[f], bm & FILE_MASKS[f]
        phalanx[sq] = adj[f] & RANK_MASKS[r]
        if r > 0:
            w_sup[sq] = adj[f] & RANK_MASKS[r - 1]
        if r < 7:
            b_sup[sq] = adj[f] & RANK_MASKS[r + 1]
    for sq in range(64):
        f = sq & 7
        if sq < 56:
            w_bwd[sq] = adj[f] & b_fwd[sq + 8]
        if sq >= 8:
            b_bwd[sq] = adj[f] & w_fwd[sq - 8]
    return man, cheb, adj, w_fwd, b_fwd, w_pass, b_pass, w_fwd_f, b_fwd_f, phalanx, w_sup, b_sup, w_bwd, b_bwd


(MANHATTAN_DISTANCE, CHEBYSHEV_DISTANCE, ADJACENT_FILES_MASKS, WHITE_FORWARD_RANKS, BLACK_FORWARD_RANKS, WHITE_PASSED_PAWN_MASKS, BLACK_PASSED_PAWN_MASKS, WHITE_FORWARD_FILE_MASKS, BLACK_FORWARD_FILE_MASKS, PHALANX_MASK, WHITE_SUPPORT_MASK, BLACK_SUPPORT_MASK, WHITE_BACKWARD_TEST_MASK, BLACK_BACKWARD_TEST_MASK) = _init_pawn_tables()

register_shared_table("chess_manhattan_dist", MANHATTAN_DISTANCE)
register_shared_table("chess_chebyshev_dist", CHEBYSHEV_DISTANCE)
register_shared_table("chess_adj_files", ADJACENT_FILES_MASKS)
register_shared_table("chess_w_fwd_ranks", WHITE_FORWARD_RANKS)
register_shared_table("chess_b_fwd_ranks", BLACK_FORWARD_RANKS)
register_shared_table("chess_w_passed_masks", WHITE_PASSED_PAWN_MASKS)
register_shared_table("chess_b_passed_masks", BLACK_PASSED_PAWN_MASKS)
register_shared_table("chess_w_fwd_file", WHITE_FORWARD_FILE_MASKS)
register_shared_table("chess_b_fwd_file", BLACK_FORWARD_FILE_MASKS)
register_shared_table("chess_phalanx_mask", PHALANX_MASK)
register_shared_table("chess_w_support_mask", WHITE_SUPPORT_MASK)
register_shared_table("chess_b_support_mask", BLACK_SUPPORT_MASK)
register_shared_table("chess_w_bwd_mask", WHITE_BACKWARD_TEST_MASK)
register_shared_table("chess_b_bwd_mask", BLACK_BACKWARD_TEST_MASK)

_ld_manhattan = make_sym_loader_2d("chess_manhattan_dist", 64, types.int32)
_ld_cheb = make_sym_loader_2d("chess_chebyshev_dist", 64, types.int32)
_ld_adj_files = make_sym_loader_1d("chess_adj_files", types.uint64)
_ld_w_fwd_ranks = make_sym_loader_1d("chess_w_fwd_ranks", types.uint64)
_ld_b_fwd_ranks = make_sym_loader_1d("chess_b_fwd_ranks", types.uint64)
_ld_w_passed_mask = make_sym_loader_1d("chess_w_passed_masks", types.uint64)
_ld_b_passed_mask = make_sym_loader_1d("chess_b_passed_masks", types.uint64)
_ld_w_fwd_file = make_sym_loader_1d("chess_w_fwd_file", types.uint64)
_ld_b_fwd_file = make_sym_loader_1d("chess_b_fwd_file", types.uint64)
_ld_phalanx = make_sym_loader_1d("chess_phalanx_mask", types.uint64)
_ld_w_sup = make_sym_loader_1d("chess_w_support_mask", types.uint64)
_ld_b_sup = make_sym_loader_1d("chess_b_support_mask", types.uint64)
_ld_w_bwd = make_sym_loader_1d("chess_w_bwd_mask", types.uint64)
_ld_b_bwd = make_sym_loader_1d("chess_b_bwd_mask", types.uint64)

_EW_SHELTER_BASE_MG, _EW_SHELTER_BASE_EG, _EW_BLOCKED_STORM, _EW_BLOCKED_STORM_EG = 22, 23, 24, 25
_EW_BP_BONUS_MG, _EW_BP_BONUS_EG = 115, 116
_EW_BP_SCALE_MG, _EW_BP_SCALE_EG = 117, 118
_EW_ROOK_SEMI_MG, _EW_ROOK_SEMI_EG = 119, 120
_EW_ROOK_OPEN_MG, _EW_ROOK_OPEN_EG = 121, 122
_EW_PAWN_PST_R_BASE = 128
_DEFAULT_COORD_EW = np.ascontiguousarray(default_eval_weights(_classical_constants), dtype=np.int32)


@numba.njit(numba.types.UniTuple(numba.int32, 2)(numba.int64, numba.int64, numba.int64, numba.int64), cache=True, boundscheck=False, fastmath=True)
def evaluate_shelter_ptr(pb_ptr, king_sq, color, ew_ptr):
    """Zero-NRT friendly pawn shelter and enemy pawn storm around king_sq."""
    piece_bbs, ew = _pb(pb_ptr), int_to_ptr(ew_ptr, np.int32)
    mg_score, eg_score = ew[_EW_SHELTER_BASE_MG], ew[_EW_SHELTER_BASE_EG]
    blocked_mg, blocked_eg = ew[_EW_BLOCKED_STORM], ew[_EW_BLOCKED_STORM_EG]
    rank_mask = (_ld_w_fwd_ranks(king_sq) if color == 0 else _ld_b_fwd_ranks(king_sq)) | _ld_rank_mask(king_sq >> 3)
    friendly_pawns = (piece_bbs[0] if color == 0 else piece_bbs[6]) & rank_mask
    enemy_pawns = (piece_bbs[6] if color == 0 else piece_bbs[0]) & rank_mask
    center_file = max(1, min(6, king_sq & 7))

    for f in range(center_file - 1, center_file + 2):
        fm = _ld_file_mask(f)
        ours, theirs = friendly_pawns & fm, enemy_pawns & fm
        our_rank = 0
        if ours:
            sq = get_lsb_index(ours) if color == 0 else get_msb_index(ours)
            our_rank = (sq >> 3) if color == 0 else (7 - (sq >> 3))
        their_rank = 0
        if theirs:
            sq = get_lsb_index(theirs) if color == 0 else get_msb_index(theirs)
            their_rank = (sq >> 3) if color == 0 else (7 - (sq >> 3))
        d = f if f < 4 else 7 - f
        mg_score += SHELTER_STRENGTH[d, our_rank]
        if our_rank > 0 and our_rank == their_rank - 1:
            if their_rank == 2:
                mg_score += blocked_mg
                eg_score += blocked_eg
        else:
            mg_score += UNBLOCKED_STORM[d, their_rank]
    return np.int32(mg_score), np.int32(eg_score)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline="always")
def _evaluate_side_shield_ptr(pb_ptr, king_sq, color, cr_int, ks_flag, qs_flag, ks_sq, qs_sq, ew_ptr):
    """Evaluate max king shelter across current square and castling targets."""
    mg_raw, eg_raw = evaluate_shelter_ptr(pb_ptr, np.int64(king_sq), np.int64(color), ew_ptr)
    if (cr_int & ks_flag) != 0:
        mg, eg = evaluate_shelter_ptr(pb_ptr, np.int64(ks_sq), np.int64(color), ew_ptr)
        if mg > mg_raw:
            mg_raw, eg_raw = mg, eg
    if (cr_int & qs_flag) != 0:
        mg, eg = evaluate_shelter_ptr(pb_ptr, np.int64(qs_sq), np.int64(color), ew_ptr)
        if mg > mg_raw:
            mg_raw, eg_raw = mg, eg
    return np.int32(mg_raw), np.int32(eg_raw)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _evaluate_side_pawns(friendly_pawns, enemy_pawns, enemy_double_attacks, is_white, ew_ptr):
    """Evaluate pawn structure terms, passed-pawn mask, and attack span for one color."""
    ew = int_to_ptr(ew_ptr, np.int32)
    mg_score = eg_score = np.int32(0)
    passed = attacks_span = np.uint64(0)
    enemy_side = 1 if is_white else 0

    temp = friendly_pawns
    while temp:
        sq = get_lsb_index(temp)
        rank, file_idx = sq >> 3, sq & 7
        rel_rank = rank if is_white else (7 - rank)
        if rel_rank >= 2 and rel_rank <= 6:
            pr_idx = _EW_PAWN_PST_R_BASE + (rel_rank - 2) * 2
            mg_score += ew[pr_idx]
            eg_score += ew[pr_idx + 1]
        fwd_sq = (sq + 8) if is_white else (sq - 8)
        back_sq = (sq - 8) if is_white else (sq + 8)

        lever = enemy_pawns & _ld_pawn_att(enemy_side, sq)
        lever_push = enemy_pawns & _ld_pawn_att(enemy_side, fwd_sq)
        blocked = enemy_pawns & _ld_bb_sq(fwd_sq)
        phalanx = friendly_pawns & _ld_phalanx(sq)
        support = friendly_pawns & (_ld_w_sup(sq) if is_white else _ld_b_sup(sq))
        doubled = (friendly_pawns & _ld_bb_sq(back_sq)) != 0
        bwd_mask = _ld_w_bwd(sq) if is_white else _ld_b_bwd(sq)
        backward = not (friendly_pawns & bwd_mask) and (lever_push | blocked)

        if not backward and not blocked:
            fwd_ranks = _ld_w_fwd_ranks(sq) if is_white else _ld_b_fwd_ranks(sq)
            attacks_span |= fwd_ranks & _ld_adj_files(file_idx)

        fwd_file = _ld_w_fwd_file(sq) if is_white else _ld_b_fwd_file(sq)
        opposed = (enemy_pawns & fwd_file) != 0
        passed_mask = _ld_w_passed_mask(sq) if is_white else _ld_b_passed_mask(sq)
        stoppers = enemy_pawns & passed_mask
        cond_a = (stoppers ^ lever) == 0
        cond_b = ((stoppers ^ lever_push) == 0) and (count_bits(phalanx) >= count_bits(lever_push))
        cond_c = False
        if stoppers == blocked and rel_rank >= 4:
            shifted_sup = (support << np.uint64(8)) if is_white else (support >> np.uint64(8))
            cond_c = (shifted_sup & ~(enemy_pawns | enemy_double_attacks)) != 0
        if cond_a or cond_b or cond_c:
            passed |= _ld_bb_sq(sq)

        if support or phalanx:
            mult = 2 + (1 if phalanx else 0) - (1 if opposed else 0)
            mg_score += CONNECTED_BONUS[rel_rank] * mult + CONNECTED_SUPPORT_WEIGHT * count_bits(support)
            v_eg = CONNECTED_BONUS_EG[rel_rank] * mult + CONNECTED_SUPPORT_WEIGHT_EG * count_bits(support)
            eg_score += _trunc_div(v_eg * (rel_rank - 2), 4)
        elif not (friendly_pawns & _ld_adj_files(file_idx)):
            mg_score += ISOLATED_PAWN_PENALTY[0]
            eg_score += ISOLATED_PAWN_PENALTY[1]
            if not opposed:
                mg_score += WEAK_UNOPPOSED_PENALTY[0]
                eg_score += WEAK_UNOPPOSED_PENALTY[1]
        elif backward:
            mg_score += BACKWARD_PAWN_PENALTY[0]
            eg_score += BACKWARD_PAWN_PENALTY[1]
            if not opposed:
                mg_score += WEAK_UNOPPOSED_PENALTY[0]
                eg_score += WEAK_UNOPPOSED_PENALTY[1]

        if not support:
            if doubled:
                mg_score += DOUBLED_PAWN_PENALTY[0]
                eg_score += DOUBLED_PAWN_PENALTY[1]
            if count_bits(lever) > 1:
                mg_score += WEAK_LEVER_PENALTY[0]
                eg_score += WEAK_LEVER_PENALTY[1]
        temp &= temp - np.uint64(1)
    return mg_score, eg_score, passed, attacks_span


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline="always")
def _evaluate_pawn_structure_core_ptr(pb_ptr, castling_rights, ew_ptr):
    """Zero-NRT pawn structure + shield evaluation from White's view."""
    piece_bbs = _pb(pb_ptr)
    white_pawns, black_pawns = piece_bbs[0], piece_bbs[6]
    w_ksq = get_lsb_index(piece_bbs[5]) if piece_bbs[5] else np.int8(0)
    b_ksq = get_lsb_index(piece_bbs[11]) if piece_bbs[11] else np.int8(0)
    w_att = ((white_pawns & NOT_A_FILE) << np.uint64(7)) | ((white_pawns & NOT_H_FILE) << np.uint64(9))
    b_att = ((black_pawns & NOT_H_FILE) >> np.uint64(7)) | ((black_pawns & NOT_A_FILE) >> np.uint64(9))
    w_datt = ((white_pawns & NOT_A_FILE) << np.uint64(7)) & ((white_pawns & NOT_H_FILE) << np.uint64(9))
    b_datt = ((black_pawns & NOT_A_FILE) >> np.uint64(9)) & ((black_pawns & NOT_H_FILE) >> np.uint64(7))

    w_mg, w_eg, w_passed, w_proj = _evaluate_side_pawns(white_pawns, black_pawns, b_datt, True, ew_ptr)
    b_mg, b_eg, b_passed, b_proj = _evaluate_side_pawns(black_pawns, white_pawns, w_datt, False, ew_ptr)

    cr_int = int(castling_rights)
    w_mgs, w_egs = _evaluate_side_shield_ptr(pb_ptr, w_ksq, 0, cr_int, 1, 2, 6, 2, ew_ptr)
    b_mgs, b_egs = _evaluate_side_shield_ptr(pb_ptr, b_ksq, 1, cr_int, 4, 8, 62, 58, ew_ptr)
    return (np.int32(w_mg - b_mg), np.int32(w_eg - b_eg), w_mgs, w_egs, b_mgs, b_egs, w_passed, b_passed, w_att | w_proj, b_att | b_proj)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline="always")
def evaluate_pawn_structure(piece_bbs, castling_rights, ew):
    """Evaluate pawns, shields, passed bitboards, and attack spans from White's view."""
    return _evaluate_pawn_structure_core_ptr(array_data_ptr(piece_bbs), castling_rights, array_data_ptr(ew))


_PAWN_RET_SIG = numba.types.Tuple([numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.uint64, numba.uint64, numba.uint64, numba.uint64])
_PAWN_MISS_ARGS = (numba.int64, numba.uint64, numba.uint8, numba.int64, numba.int64)
_call_pawn_miss_sym = make_direct_sym_caller("chess_fn_pawn_miss", _PAWN_RET_SIG, _PAWN_MISS_ARGS)


@njit_sig(_PAWN_RET_SIG(*_PAWN_MISS_ARGS), fn_sym="chess_fn_pawn_miss", cache=True, boundscheck=False, fastmath=True, inline='never')
def _evaluate_pawn_structure_miss_ptr(pb_ptr, pawn_key, castling_rights, pt_ptr, ew_ptr):
    """Out-of-line pawn structure miss & partial shield update path."""
    piece_bbs = _pb(pb_ptr)
    pt = carray_from_addr(pt_ptr, (262144,), numba_pawn_table_entry_type)
    idx = int(pawn_key & np.uint64(0x3FFFF))
    w_ksq = get_lsb_index(piece_bbs[5]) if piece_bbs[5] else np.int8(0)
    b_ksq = get_lsb_index(piece_bbs[11]) if piece_bbs[11] else np.int8(0)
    cr_int = int(castling_rights)

    e = pt[idx]
    if e['keys'] == pawn_key and e['w_king_sq'] >= 0 and e['b_king_sq'] >= 0:
        old_wk, old_bk, old_cr = int(e['w_king_sq']), int(e['b_king_sq']), int(e['castling_rights'])
        e_mg, e_eg, e_wp, e_bp, e_wa, e_ba = e['mg'], e['eg'], e['w_passed'], e['b_passed'], e['w_attacks_span'], e['b_attacks_span']
        if old_wk == w_ksq and (old_cr & 3) == (cr_int & 3):
            w_mgs, w_egs = np.int32(e['w_shield_mg']), np.int32(e['w_shield_eg'])
        else:
            w_mgs, w_egs = _evaluate_side_shield_ptr(pb_ptr, w_ksq, 0, cr_int, 1, 2, 6, 2, ew_ptr)
            pt[idx]['w_king_sq'], pt[idx]['w_shield_mg'], pt[idx]['w_shield_eg'] = np.int8(w_ksq), np.int16(w_mgs), np.int16(w_egs)
        if old_bk == b_ksq and (old_cr & 12) == (cr_int & 12):
            b_mgs, b_egs = np.int32(e['b_shield_mg']), np.int32(e['b_shield_eg'])
        else:
            b_mgs, b_egs = _evaluate_side_shield_ptr(pb_ptr, b_ksq, 1, cr_int, 4, 8, 62, 58, ew_ptr)
            pt[idx]['b_king_sq'], pt[idx]['b_shield_mg'], pt[idx]['b_shield_eg'] = np.int8(b_ksq), np.int16(b_mgs), np.int16(b_egs)
        pt[idx]['castling_rights'] = castling_rights
        return e_mg, e_eg, w_mgs, w_egs, b_mgs, b_egs, e_wp, e_bp, e_wa, e_ba

    res = _evaluate_pawn_structure_core_ptr(pb_ptr, castling_rights, ew_ptr)
    pt[idx]['keys'], pt[idx]['w_king_sq'], pt[idx]['b_king_sq'], pt[idx]['castling_rights'] = (pawn_key, np.int8(w_ksq), np.int8(b_ksq), castling_rights)
    pt[idx]['mg'], pt[idx]['eg'] = res[0], res[1]
    pt[idx]['w_shield_mg'], pt[idx]['w_shield_eg'] = np.int16(res[2]), np.int16(res[3])
    pt[idx]['b_shield_mg'], pt[idx]['b_shield_eg'] = np.int16(res[4]), np.int16(res[5])
    pt[idx]['w_passed'], pt[idx]['b_passed'] = res[6], res[7]
    pt[idx]['w_attacks_span'], pt[idx]['b_attacks_span'] = res[8], res[9]
    return res


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def evaluate_pawn_structure_kings_ptr(pb_ptr, pawn_key, castling_rights, w_ksq, b_ksq, pt_ptr, ew_ptr):
    """Inline exact-hit pawn hash probe using caller-provided king squares."""
    pt = carray_from_addr(pt_ptr, (262144,), numba_pawn_table_entry_type)
    idx = int(pawn_key & np.uint64(0x3FFFF))
    e = pt[idx]
    if e['keys'] == pawn_key and e['w_king_sq'] == w_ksq and e['b_king_sq'] == b_ksq and e['castling_rights'] == castling_rights:
        return (e['mg'], e['eg'], np.int32(e['w_shield_mg']), np.int32(e['w_shield_eg']), np.int32(e['b_shield_mg']), np.int32(e['b_shield_eg']), e['w_passed'], e['b_passed'], e['w_attacks_span'], e['b_attacks_span'])
    return _call_pawn_miss_sym(pb_ptr, pawn_key, castling_rights, pt_ptr, ew_ptr)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def evaluate_pawn_structure_ptr(pb_ptr, pawn_key, castling_rights, pt_ptr, ew_ptr):
    """Inline exact-hit pawn hash probe delegating misses to _evaluate_pawn_structure_miss_ptr."""
    piece_bbs = _pb(pb_ptr)
    w_ksq = get_lsb_index(piece_bbs[5]) if piece_bbs[5] else np.int8(0)
    b_ksq = get_lsb_index(piece_bbs[11]) if piece_bbs[11] else np.int8(0)
    return evaluate_pawn_structure_kings_ptr(pb_ptr, pawn_key, castling_rights, w_ksq, b_ksq, pt_ptr, ew_ptr)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline="always")
def evaluate_pawn_structure_raw(piece_bbs, pawn_key, castling_rights, pt, ew):
    """Compatibility wrapper forwarding arrays to zero-NRT evaluate_pawn_structure_ptr."""
    return evaluate_pawn_structure_ptr(array_data_ptr(piece_bbs), pawn_key, castling_rights, array_data_ptr(pt), array_data_ptr(ew))


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def evaluate_pawn_structure_cached(piece_bbs, pawn_key, castling_rights, search_context):
    """Wrapper preserving SearchContext argument for evaluate_pawn_structure_raw."""
    return evaluate_pawn_structure_raw(piece_bbs, pawn_key, castling_rights, search_context.pawn_table, search_context.eval_weights)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline="always")
def evaluate_piece_coordination_ptr(pb_ptr, piece_counts, ew_ptr):
    """Zero-NRT bishop pair and rook open/semi-open file bonuses (SF11 style)."""
    piece_bbs, ew = _pb(pb_ptr), int_to_ptr(ew_ptr, np.int32)
    mg_score = eg_score = np.int32(0)
    white_pawns, black_pawns = piece_bbs[0], piece_bbs[6]
    openness = np.int32(16 - (piece_counts[0] + piece_counts[6]))
    bp_mg, bp_eg = ew[_EW_BP_BONUS_MG], ew[_EW_BP_BONUS_EG]
    bp_smg, bp_seg = ew[_EW_BP_SCALE_MG], ew[_EW_BP_SCALE_EG]
    r_open_mg, r_open_eg = ew[_EW_ROOK_OPEN_MG], ew[_EW_ROOK_OPEN_EG]
    r_semi_mg, r_semi_eg = ew[_EW_ROOK_SEMI_MG], ew[_EW_ROOK_SEMI_EG]

    for is_w in numba.literal_unroll((True, False)):
        sign = 1 if is_w else -1
        b_cnt = piece_counts[2] if is_w else piece_counts[8]
        rooks = piece_bbs[3] if is_w else piece_bbs[9]
        ours, theirs = (white_pawns, black_pawns) if is_w else (black_pawns, white_pawns)
        if b_cnt >= 2:
            mg_score += sign * (bp_mg + (openness * bp_smg) // np.int32(16))
            eg_score += sign * (bp_eg + (openness * bp_seg) // np.int32(16))
        r_tmp = rooks
        while r_tmp:
            fm = _ld_file_mask(get_lsb_index(r_tmp) & 7)
            if (ours & fm) == np.uint64(0):
                if (theirs & fm) == np.uint64(0):
                    mg_score += sign * r_open_mg
                    eg_score += sign * r_open_eg
                else:
                    mg_score += sign * r_semi_mg
                    eg_score += sign * r_semi_eg
            r_tmp &= r_tmp - np.uint64(1)

    return mg_score, eg_score


@numba.njit(numba.types.UniTuple(numba.int32, 2)(piece_bbs_signature, piece_counts_signature), cache=True, boundscheck=False, fastmath=True)
def evaluate_piece_coordination(piece_bbs, piece_counts):
    """Compatibility wrapper forwarding piece_bbs to zero-NRT evaluate_piece_coordination_ptr."""
    return evaluate_piece_coordination_ptr(array_data_ptr(piece_bbs), piece_counts, array_data_ptr(_DEFAULT_COORD_EW))
