"""Static Exchange Evaluation (SEE) and SEE >= threshold swap evaluators."""
import numba
import numpy as np
from chess_engine.classical.constants import (BB_SQUARES, WHITE, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, MG_MATERIAL_VALUES)
from chess_engine.classical.engine_types import _pb, _ob, array_data_ptr, int_to_ptr, njit_sig
from chess_engine.classical.bitboard_utils import (find_piece_type_on_square_side, ROOK_RAYS, BISHOP_RAYS, LINE_BB, get_lsb_index)
from chess_engine.classical.move_generator import (get_bishop_attacks, get_rook_attacks, PAWN_ATTACKS, KNIGHT_ATTACKS, KING_ATTACKS)

# King=20000 ensures SEE never treats King as a sacrificial swap piece.
SEE_PIECE_VALUES = np.array([MG_MATERIAL_VALUES[PAWN], MG_MATERIAL_VALUES[KNIGHT], MG_MATERIAL_VALUES[BISHOP], MG_MATERIAL_VALUES[ROOK], MG_MATERIAL_VALUES[QUEEN], 20000,], dtype=np.int32)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def get_sliding_attacks(square, occupied, is_diagonal):
    """Return bishop or rook magic-bitboard attacks from square."""
    return get_bishop_attacks(square, occupied) if is_diagonal else get_rook_attacks(square, occupied)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def get_all_attackers_for_see(square, occupied, piece_bbs, sliders_diag, sliders_orth):
    """Return bitboard of both sides' pieces attacking square."""
    attackers = ((PAWN_ATTACKS[WHITE, square] & piece_bbs[PAWN]) | (PAWN_ATTACKS[1, square] & piece_bbs[6 + PAWN]) | (KNIGHT_ATTACKS[square] & (piece_bbs[KNIGHT] | piece_bbs[6 + KNIGHT])) | (KING_ATTACKS[square] & (piece_bbs[KING] | piece_bbs[6 + KING])))
    if sliders_diag & BISHOP_RAYS[square]:
        attackers |= get_bishop_attacks(square, occupied) & sliders_diag
    if sliders_orth & ROOK_RAYS[square]:
        attackers |= get_rook_attacks(square, occupied) & sliders_orth
    return attackers


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def get_lva_and_remove(attackers, piece_bbs, side_mask):
    """Find least valuable attacker: return (value, lsb_bitboard, piece_type)."""
    offset = 0 if side_mask == WHITE else 6
    for i in numba.literal_unroll((0, 1, 2, 3, 4, 5)):
        subset = attackers & piece_bbs[i + offset]
        if subset: return SEE_PIECE_VALUES[i], np.uint64(subset & -subset), i
    return 0, np.uint64(0), -1


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def filter_pinned_attackers(stm_attackers, pinned_mask, king_bb, to_sq, occupied, initial_occ, occupancy_bbs, current_side, sliders_diag, sliders_orth):
    """Filter pinned attackers that cannot legally capture on to_sq (dynamic unpinning)."""
    if not (stm_attackers & pinned_mask): return stm_attackers
    if not king_bb: return stm_attackers & ~pinned_mask
    king_sq = get_lsb_index(king_bb)
    off_ray = stm_attackers & pinned_mask & ~LINE_BB[king_sq, to_sq]
    if not off_ray: return stm_attackers

    removed_occ = initial_occ ^ occupied
    opp_occ = occupancy_bbs[1 - current_side] & occupied
    cand = off_ray
    while cand:
        p_sq = get_lsb_index(cand)
        bb_p = BB_SQUARES[p_sq]
        pin_line = LINE_BB[king_sq, p_sq]
        if (removed_occ & pin_line) == 0:
            stm_attackers ^= bb_p
        else:
            is_diag = (BISHOP_RAYS[king_sq] & bb_p) != 0
            enemy_sliders = (sliders_diag if is_diag else sliders_orth) & opp_occ & pin_line
            if enemy_sliders and (get_sliding_attacks(p_sq, occupied, is_diag) & enemy_sliders):
                stm_attackers ^= bb_p
        cand &= cand - np.uint64(1)
    return stm_attackers


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _find_pt_ptr(piece_bbs, square, side):
    """Return bitboard index (0-11) on square for side using CPointer, or -1."""
    bb_sq = BB_SQUARES[square]
    start = 0 if side == 0 else 6
    for pt in numba.literal_unroll((0, 1, 2, 3, 4, 5)):
        if piece_bbs[start + pt] & bb_sq: return np.int8(start + pt)
    return np.int8(-1)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _see_init_capture(piece_bbs, occupancy_bbs, side_to_move, from_sq, to_sq, attacker_type, victim_type, promo_type):
    """Shared SEE initial swap value, attacker cost, EP/promotion flags, and initial occupied mask."""
    initial_occ = occupancy_bbs[2]
    is_promo_rank = to_sq >= 56 or to_sq < 8
    is_ep = False
    if (initial_occ & (np.uint64(1) << np.uint64(to_sq))) == 0:
        if attacker_type == PAWN and not is_promo_rank and abs((from_sq & 7) - (to_sq & 7)) == 1:
            value, is_ep = SEE_PIECE_VALUES[PAWN], True
        else:
            value = 0
    elif victim_type == -2:
        value = 0
    else:
        if victim_type == -1:
            victim_type = int(_find_pt_ptr(piece_bbs, to_sq, 1 - side_to_move))
        value = SEE_PIECE_VALUES[victim_type - 6 if victim_type >= 6 else victim_type] if victim_type >= 0 else 0

    attacker_val = SEE_PIECE_VALUES[attacker_type]
    if attacker_type == PAWN and is_promo_rank:
        p_type = promo_type if (KNIGHT <= promo_type <= QUEEN) else QUEEN
        promo_val = SEE_PIECE_VALUES[p_type]
        value += promo_val - SEE_PIECE_VALUES[PAWN]
        attacker_val = promo_val

    occupied = initial_occ ^ (np.uint64(1) << np.uint64(from_sq))
    if is_ep:
        occupied ^= np.uint64(1) << np.uint64((from_sq & 56) | (to_sq & 7))
    return value, attacker_val, is_promo_rank, occupied, initial_occ


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _see_discover_xray(type_idx, to_sq, occupied, attackers, sliders_diag, sliders_orth):
    """Discover x-ray sliders revealed after removing piece type_idx."""
    if type_idx == PAWN or type_idx == BISHOP or type_idx == QUEEN:
        if sliders_diag & BISHOP_RAYS[to_sq]:
            attackers |= get_sliding_attacks(to_sq, occupied, True) & sliders_diag
    if type_idx == ROOK or type_idx == QUEEN:
        if sliders_orth & ROOK_RAYS[to_sq]:
            attackers |= get_sliding_attacks(to_sq, occupied, False) & sliders_orth
    return attackers


@njit_sig(numba.int32(numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.uint64, numba.uint64, numba.int64, numba.int64, numba.int64), cache=True, boundscheck=False, fastmath=True)
def _see_core_raw(pb_ptr, ob_ptr, side_to_move, from_sq, to_sq, pinned_white, pinned_black, attacker_type, victim_type, promo_type):
    """Zero-NRT Full Static Exchange Evaluation returning exact centipawn gain/loss."""
    piece_bbs, occupancy_bbs = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64)
    if attacker_type == -1:
        attacker_type = int(_find_pt_ptr(piece_bbs, from_sq, side_to_move))
    if attacker_type == -1: return 0
    if attacker_type >= 6: attacker_type -= 6

    value, current_attacker_val, is_promo_rank, occupied, initial_occ = _see_init_capture(piece_bbs, occupancy_bbs, side_to_move, from_sq, to_sq, attacker_type, victim_type, promo_type)
    scores = np.zeros(32, dtype=np.int32)
    scores[0] = value

    sliders_diag = piece_bbs[BISHOP] | piece_bbs[QUEEN] | piece_bbs[BISHOP + 6] | piece_bbs[QUEEN + 6]
    sliders_orth = piece_bbs[ROOK] | piece_bbs[QUEEN] | piece_bbs[ROOK + 6] | piece_bbs[QUEEN + 6]
    attackers = get_all_attackers_for_see(to_sq, occupied, piece_bbs, sliders_diag, sliders_orth)
    current_side = numba.int32(side_to_move)
    depth = 1

    while True:
        current_side = numba.int32(1 - current_side)
        attackers &= occupied
        scores[depth] = current_attacker_val - scores[depth - 1]

        stm_attackers = attackers & (occupancy_bbs[0] if current_side == WHITE else occupancy_bbs[1])
        king_bb = piece_bbs[KING] if current_side == WHITE else piece_bbs[6 + KING]
        pinned_mask = np.uint64(pinned_white if current_side == WHITE else pinned_black)
        stm_attackers = filter_pinned_attackers(stm_attackers, pinned_mask, king_bb, to_sq, occupied, initial_occ, occupancy_bbs, current_side, sliders_diag, sliders_orth)
        if stm_attackers == 0: break

        val, bb, type_idx = get_lva_and_remove(stm_attackers, piece_bbs, current_side)
        if type_idx == PAWN and is_promo_rank:
            scores[depth] += SEE_PIECE_VALUES[QUEEN] - SEE_PIECE_VALUES[PAWN]
            val = SEE_PIECE_VALUES[QUEEN]
        if type_idx == KING:
            if attackers & occupancy_bbs[1 - current_side]: break
            val = 0

        occupied ^= bb
        attackers = _see_discover_xray(type_idx, to_sq, occupied, attackers, sliders_diag, sliders_orth)
        current_attacker_val = val
        depth += 1
        if depth >= 32: break

    while depth > 1:
        depth -= 1
        scores[depth - 1] = -max(-scores[depth - 1], scores[depth])
    return scores[0]


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _see_jit(piece_bbs, occupancy_bbs, side_to_move, from_sq, to_sq, pinned_white, pinned_black, attacker_type=-1, victim_type=-1, promo_type=QUEEN):
    """Inline 1-overload coercion wrapper for _see_core_raw."""
    return _see_core_raw(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), np.int64(side_to_move), np.int64(from_sq), np.int64(to_sq), np.uint64(pinned_white), np.uint64(pinned_black), np.int64(attacker_type), np.int64(victim_type), np.int64(promo_type))


@njit_sig(numba.boolean(numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.uint64, numba.uint64, numba.int64, numba.int64, numba.int64), cache=True, boundscheck=False, fastmath=True)
def _see_ge_core_raw(pb_ptr, ob_ptr, side_to_move, from_sq, to_sq, threshold, pinned_white, pinned_black, attacker_type, victim_type, promo_type):
    """Zero-NRT Stockfish-style boolean SEE >= threshold with early fail-high/fail-low exit."""
    piece_bbs, occupancy_bbs = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64)
    if attacker_type == -1:
        attacker_type = int(_find_pt_ptr(piece_bbs, from_sq, side_to_move))
    if attacker_type == -1: return False
    if attacker_type >= 6: attacker_type -= 6

    value, attacker_val, is_promo_rank, occupied, initial_occ = _see_init_capture(piece_bbs, occupancy_bbs, side_to_move, from_sq, to_sq, attacker_type, victim_type, promo_type)
    promo_gain = SEE_PIECE_VALUES[QUEEN] - SEE_PIECE_VALUES[PAWN]
    has_promo_pawn = False
    if is_promo_rank:
        if to_sq >= 56:
            has_promo_pawn = (piece_bbs[PAWN] & ~(np.uint64(1) << np.uint64(from_sq)) & PAWN_ATTACKS[WHITE, to_sq]) != 0
        else:
            has_promo_pawn = (piece_bbs[6 + PAWN] & ~(np.uint64(1) << np.uint64(from_sq)) & PAWN_ATTACKS[1, to_sq]) != 0

    swap = value - threshold
    if swap < 0: return False
    swap = attacker_val - swap
    if swap <= 0 and (not has_promo_pawn or swap + promo_gain <= 0): return True

    sliders_diag = piece_bbs[BISHOP] | piece_bbs[QUEEN] | piece_bbs[BISHOP + 6] | piece_bbs[QUEEN + 6]
    sliders_orth = piece_bbs[ROOK] | piece_bbs[QUEEN] | piece_bbs[ROOK + 6] | piece_bbs[QUEEN + 6]
    attackers = get_all_attackers_for_see(to_sq, occupied, piece_bbs, sliders_diag, sliders_orth)
    current_side = side_to_move
    res = 1

    while True:
        current_side = numba.int32(1 - current_side)
        attackers &= occupied
        stm_attackers = attackers & (occupancy_bbs[0] if current_side == WHITE else occupancy_bbs[1])
        king_bb = piece_bbs[KING] if current_side == WHITE else piece_bbs[6 + KING]
        pinned_mask = np.uint64(pinned_white if current_side == WHITE else pinned_black)
        stm_attackers = filter_pinned_attackers(stm_attackers, pinned_mask, king_bb, to_sq, occupied, initial_occ, occupancy_bbs, current_side, sliders_diag, sliders_orth)
        if stm_attackers == 0: break

        res ^= 1
        val, bb, type_idx = get_lva_and_remove(stm_attackers, piece_bbs, current_side)
        if has_promo_pawn:
            if type_idx == PAWN:
                swap += promo_gain
                val = SEE_PIECE_VALUES[QUEEN]
            if swap < (res ^ 1): return bool(res ^ 1)
        if type_idx == KING: return bool(res ^ 1) if (attackers & occupancy_bbs[1 - current_side]) else bool(res)

        swap = val - swap
        if swap < res and (not has_promo_pawn or swap + promo_gain < res): break

        occupied ^= bb
        attackers = _see_discover_xray(type_idx, to_sq, occupied, attackers, sliders_diag, sliders_orth)

    return bool(res)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _see_ge_jit(piece_bbs, occupancy_bbs, side_to_move, from_sq, to_sq, threshold, pinned_white, pinned_black, attacker_type=-1, victim_type=-1, promo_type=QUEEN):
    """Inline 1-overload coercion wrapper for _see_ge_core_raw."""
    return _see_ge_core_raw(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), np.int64(side_to_move), np.int64(from_sq), np.int64(to_sq), np.int64(threshold), np.uint64(pinned_white), np.uint64(pinned_black), np.int64(attacker_type), np.int64(victim_type), np.int64(promo_type))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _see_ge_ptr(pb_ptr, ob_ptr, side_to_move, from_sq, to_sq, threshold, pinned_white, pinned_black, attacker_type=-1, victim_type=-1, promo_type=QUEEN):
    """Direct raw-pointer SEE >= threshold wrapper."""
    return _see_ge_core_raw(pb_ptr, ob_ptr, np.int64(side_to_move), np.int64(from_sq), np.int64(to_sq), np.int64(threshold), np.uint64(pinned_white), np.uint64(pinned_black), np.int64(attacker_type), np.int64(victim_type), np.int64(promo_type))


def see(piece_bbs, occupancy_bbs, side_to_move, from_sq, to_sq, pinned_white, pinned_black, attacker_type=-1, victim_type=-1, promo_type=QUEEN):
    """Python entry point for Static Exchange Evaluation."""
    return _see_jit(piece_bbs, occupancy_bbs, side_to_move, from_sq, to_sq, pinned_white, pinned_black, attacker_type, victim_type, promo_type)


def see_ge(piece_bbs, occupancy_bbs, side_to_move, from_sq, to_sq, threshold, pinned_white, pinned_black, attacker_type=-1, victim_type=-1, promo_type=QUEEN):
    """Python entry point for SEE >= threshold test."""
    return _see_ge_jit(piece_bbs, occupancy_bbs, side_to_move, from_sq, to_sq, threshold, pinned_white, pinned_black, attacker_type, victim_type, promo_type)
