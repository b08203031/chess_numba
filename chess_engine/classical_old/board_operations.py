"""Board make/unmake, null-move toggle, Zobrist/PSQT/mailbox incremental updates."""
import numpy as np
import numba
from numba import types
from chess_engine.classical_old.move import (
    get_from_square,
    get_to_square,
    get_special_move_flag,
    get_promotion_piece,
    SPECIAL_MOVE_FLAG_PROMOTION,
    SPECIAL_MOVE_FLAG_EN_PASSANT,
    SPECIAL_MOVE_FLAG_CASTLING,
)
from chess_engine.classical_old.zobrist import (
    PIECE_SQUARE_KEYS,
    SIDE_TO_MOVE_KEY,
    EN_PASSANT_FILE_KEYS,
    CASTLING_RIGHTS_KEYS,
    _ld_psq_key,
    _ld_castle_key,
    _ld_ep_key,
)
from chess_engine.classical_old.engine_types import (
    piece_bbs_signature,
    occupancy_bbs_signature,
    game_state_signature,
    unmake_info_signature,
    undo_entry_dtype,
    undo_stack_signature,
    _pb,
    _ob,
    _gs,
    _ld_pst_packed,
    array_data_ptr,
    int_to_ptr,
    njit_sig,
    register_shared_table,
    make_sym_loader_1d,
    make_direct_sym_caller,
)
from chess_engine.classical_old.bitboard_utils import mb_get_ptr, mb_set_ptr
from chess_engine.classical_old.constants import (
    PAWN_KEY_INDEX,
    MINOR_KEY_INDEX,
    NON_PAWN_KEY_WHITE_INDEX,
    NON_PAWN_KEY_BLACK_INDEX,
    PSQT_SCORE_INDEX,
    BB_SQUARES,
)

PAWN, ROOK, KING = 0, 3, 5
WHITE, BLACK = 0, 1
WK_CASTLE, WQ_CASTLE, BK_CASTLE, BQ_CASTLE = 1, 2, 4, 8
ALL_CASTLING_RIGHTS = 15

CASTLING_UPDATE_MASK = np.full(64, ALL_CASTLING_RIGHTS, dtype=np.uint64)
for _sq, _loss in ((0, WQ_CASTLE), (4, WK_CASTLE | WQ_CASTLE), (7, WK_CASTLE), (56, BQ_CASTLE), (60, BK_CASTLE | BQ_CASTLE), (63, BK_CASTLE)):
    CASTLING_UPDATE_MASK[_sq] -= _loss

_ADJACENT_SQ_MASK = np.zeros(64, dtype=np.uint64)
for _sq in range(64):
    if (_sq & 7) > 0:
        _ADJACENT_SQ_MASK[_sq] |= np.uint64(1) << np.uint64(_sq - 1)
    if (_sq & 7) < 7:
        _ADJACENT_SQ_MASK[_sq] |= np.uint64(1) << np.uint64(_sq + 1)

register_shared_table("chess_old_castling_update_mask", CASTLING_UPDATE_MASK)
register_shared_table("chess_old_adjacent_sq_mask", _ADJACENT_SQ_MASK)
_ld_castle_update = make_sym_loader_1d("chess_old_castling_update_mask", types.uint64)
_ld_adj_sq_mask = make_sym_loader_1d("chess_old_adjacent_sq_mask", types.uint64)

make_undo_return_signature = numba.types.UniTuple(numba.int8, 2)


@numba.njit(cache=True, inline='always')
def _sq_bit(sq):
    return np.uint64(1) << np.uint64(sq)


@numba.jit(numba.int8(piece_bbs_signature, numba.uint8, numba.uint8), nopython=True, cache=True, inline='always')
def find_piece_type_for_square(piece_bbs: np.ndarray, square: int, color: int) -> int:
    """Bitboard fallback piece lookup (0-5 or -1) for callers without mailbox."""
    bit = BB_SQUARES[square]
    start_index = color * 6
    for i in range(6):
        if piece_bbs[start_index + i] & bit: return i
    return -1


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _xor_hash_keys(side, pt, diff_key, pawn_key, minor_key, np_w_key, np_b_key):
    """Apply Zobrist key delta to pawn/minor/non-pawn hash accumulators."""
    if pt == PAWN: return pawn_key ^ diff_key, minor_key, np_w_key, np_b_key
    if pt == 1 or pt == 2: minor_key ^= diff_key
    if side == WHITE: np_w_key ^= diff_key
    else: np_b_key ^= diff_key
    return pawn_key, minor_key, np_w_key, np_b_key


_MAKE_SPECIAL_RET = numba.types.Tuple([
    numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.boolean, numba.int8,
])
_MAKE_SPECIAL_ARGS = (
    numba.int64, numba.int64, numba.int64, numba.uint16,
    numba.int64, numba.int64, numba.int64, numba.uint64, numba.uint64,
    numba.int64, numba.uint64,
    numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64,
    numba.boolean, numba.int8,
)
_call_make_special_sym = make_direct_sym_caller("chess_old_fn_make_special", _MAKE_SPECIAL_RET, _MAKE_SPECIAL_ARGS)


@njit_sig(_MAKE_SPECIAL_RET(*_MAKE_SPECIAL_ARGS), fn_sym="chess_old_fn_make_special", cache=True, boundscheck=False, fastmath=True, inline='never')
def _make_special_move_raw(
    pb_ptr, ob_ptr, gs_ptr, move,
    from_sq, to_sq, flag, side, opp_side,
    moving_bb_idx, to_bit,
    key, psqt, pawn_key, minor_key, np_w_key, np_b_key,
    is_capture, captured_pt,
):
    """Out-of-line promotion, en-passant, and castling handler for make_move_undo_raw."""
    piece_bbs, occupancy_bbs = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64)
    if flag == SPECIAL_MOVE_FLAG_PROMOTION:
        promo_pt = get_promotion_piece(move) + 1
        promo_bb_idx = side * 6 + promo_pt
        piece_bbs[moving_bb_idx] ^= to_bit
        piece_bbs[promo_bb_idx] |= to_bit
        mb_set_ptr(gs_ptr, to_sq, np.int8(promo_bb_idx))
        from_k = _ld_psq_key(moving_bb_idx, to_sq)
        promo_k = _ld_psq_key(promo_bb_idx, to_sq)
        key ^= from_k ^ promo_k
        psqt = np.uint64(psqt - _ld_pst_packed(moving_bb_idx, to_sq) + _ld_pst_packed(promo_bb_idx, to_sq))
        pawn_key ^= from_k
        pawn_key, minor_key, np_w_key, np_b_key = _xor_hash_keys(side, promo_pt, promo_k, pawn_key, minor_key, np_w_key, np_b_key)
    elif flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
        is_capture = True
        captured_pt = np.int8(PAWN)
        cap_pawn_idx = opp_side * 6 + PAWN
        cap_pawn_sq = to_sq + (8 if side == BLACK else -8)
        cap_mask = _sq_bit(cap_pawn_sq)
        piece_bbs[cap_pawn_idx] &= ~cap_mask
        occupancy_bbs[opp_side] &= ~cap_mask
        occupancy_bbs[2] ^= cap_mask
        mb_set_ptr(gs_ptr, cap_pawn_sq, np.int8(-1))
        ep_k = _ld_psq_key(cap_pawn_idx, cap_pawn_sq)
        key ^= ep_k
        pawn_key ^= ep_k
        psqt = np.uint64(psqt - _ld_pst_packed(cap_pawn_idx, cap_pawn_sq))
    elif flag == SPECIAL_MOVE_FLAG_CASTLING:
        ks = to_sq > from_sq
        r_from, r_to = ((7, 5) if ks else (0, 3)) if side == WHITE else ((63, 61) if ks else (56, 59))
        r_idx = side * 6 + ROOK
        r_mask = _sq_bit(r_from) | _sq_bit(r_to)
        r_zdiff = _ld_psq_key(r_idx, r_from) ^ _ld_psq_key(r_idx, r_to)
        piece_bbs[r_idx] ^= r_mask
        occupancy_bbs[side] ^= r_mask
        occupancy_bbs[2] ^= r_mask
        mb_set_ptr(gs_ptr, r_from, np.int8(-1))
        mb_set_ptr(gs_ptr, r_to, np.int8(r_idx))
        key ^= r_zdiff
        psqt = np.uint64(psqt - _ld_pst_packed(r_idx, r_from) + _ld_pst_packed(r_idx, r_to))
        pawn_key, minor_key, np_w_key, np_b_key = _xor_hash_keys(side, ROOK, r_zdiff, pawn_key, minor_key, np_w_key, np_b_key)
    return key, psqt, pawn_key, minor_key, np_w_key, np_b_key, is_capture, captured_pt


_UNMAKE_SPECIAL_ARGS = (
    numba.int64, numba.int64, numba.int64, numba.uint16,
    numba.int64, numba.int64, numba.int64, numba.uint64, numba.uint64,
    numba.int64, numba.int64, numba.uint64, numba.uint64, numba.uint64,
)
_call_unmake_special_sym = make_direct_sym_caller("chess_old_fn_unmake_special", numba.void, _UNMAKE_SPECIAL_ARGS)


@njit_sig(numba.void(*_UNMAKE_SPECIAL_ARGS), fn_sym="chess_old_fn_unmake_special", cache=True, boundscheck=False, fastmath=True, inline='never')
def _unmake_special_move_raw(
    pb_ptr, ob_ptr, gs_ptr, move,
    from_sq, to_sq, flag, side, opp_side,
    moving_pt, captured_pt, from_bit, to_bit, move_mask,
):
    """Out-of-line promotion, en-passant, and castling undo handler."""
    piece_bbs, occupancy_bbs = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64)
    if flag == SPECIAL_MOVE_FLAG_PROMOTION:
        moving_pt = PAWN
    moving_bb_idx = side * 6 + moving_pt
    if flag != SPECIAL_MOVE_FLAG_PROMOTION:
        piece_bbs[moving_bb_idx] ^= move_mask
        occupancy_bbs[side] ^= move_mask
        occupancy_bbs[2] ^= move_mask
        mb_set_ptr(gs_ptr, from_sq, np.int8(moving_bb_idx))
        mb_set_ptr(gs_ptr, to_sq, np.int8(-1))
    else:
        promo_bb_idx = side * 6 + get_promotion_piece(move) + 1
        piece_bbs[promo_bb_idx] &= ~to_bit
        piece_bbs[moving_bb_idx] |= from_bit
        occupancy_bbs[side] &= ~to_bit
        occupancy_bbs[side] |= from_bit
        mb_set_ptr(gs_ptr, from_sq, np.int8(moving_bb_idx))
        mb_set_ptr(gs_ptr, to_sq, np.int8(-1))
        occupancy_bbs[2] ^= from_bit if captured_pt != -1 else move_mask

    if flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
        cap_pawn_idx = opp_side * 6 + PAWN
        cap_pawn_sq = to_sq + (8 if side == BLACK else -8)
        cap_mask = _sq_bit(cap_pawn_sq)
        piece_bbs[cap_pawn_idx] |= cap_mask
        occupancy_bbs[opp_side] |= cap_mask
        occupancy_bbs[2] ^= cap_mask
        mb_set_ptr(gs_ptr, cap_pawn_sq, np.int8(cap_pawn_idx))
    elif flag == SPECIAL_MOVE_FLAG_CASTLING:
        ks = to_sq > from_sq
        r_from, r_to = ((7, 5) if ks else (0, 3)) if side == WHITE else ((63, 61) if ks else (56, 59))
        r_idx = side * 6 + ROOK
        r_mask = _sq_bit(r_from) | _sq_bit(r_to)
        piece_bbs[r_idx] ^= r_mask
        occupancy_bbs[side] ^= r_mask
        occupancy_bbs[2] ^= r_mask
        mb_set_ptr(gs_ptr, r_to, np.int8(-1))
        mb_set_ptr(gs_ptr, r_from, np.int8(r_idx))

    if captured_pt != -1 and flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
        cap_bb_idx = opp_side * 6 + captured_pt
        piece_bbs[cap_bb_idx] |= to_bit
        occupancy_bbs[opp_side] |= to_bit
        mb_set_ptr(gs_ptr, to_sq, np.int8(cap_bb_idx))
        if flag != SPECIAL_MOVE_FLAG_PROMOTION:
            occupancy_bbs[2] ^= to_bit


_MAKE_UNDO_ARGS = (numba.int64, numba.int64, numba.int64, numba.uint16, numba.int64, numba.int64)
_UNMAKE_UNDO_ARGS = (numba.int64, numba.int64, numba.int64, numba.uint16, numba.int64, numba.int64)
_call_make_move_undo_sym = make_direct_sym_caller("chess_old_fn_make_move_undo", make_undo_return_signature, _MAKE_UNDO_ARGS)
_call_unmake_move_undo_sym = make_direct_sym_caller("chess_old_fn_unmake_move_undo", numba.void, _UNMAKE_UNDO_ARGS)


@njit_sig(make_undo_return_signature(*_MAKE_UNDO_ARGS), fn_sym="chess_old_fn_make_move_undo", cache=True, boundscheck=False, fastmath=True, inline='never')
def make_move_undo_raw(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr, ply):
    """Zero-NRT make_move_undo operating directly on int64 pointers."""
    piece_bbs = int_to_ptr(pb_ptr, np.uint64)
    occupancy_bbs = int_to_ptr(ob_ptr, np.uint64)
    game_state = int_to_ptr(gs_ptr, np.uint64)
    u64 = int_to_ptr(undo_ptr + np.int64(ply) * np.int64(64), np.uint64)

    side = game_state[0]
    opp_side = 1 - side
    cur_castle = game_state[1]
    cur_ep = game_state[2]
    cur_hm = game_state[3]
    key = game_state[4]
    pawn_key = game_state[PAWN_KEY_INDEX]
    minor_key = game_state[MINOR_KEY_INDEX]
    np_w_key = game_state[NON_PAWN_KEY_WHITE_INDEX]
    np_b_key = game_state[NON_PAWN_KEY_BLACK_INDEX]
    psqt = game_state[PSQT_SCORE_INDEX]

    u64[0] = key
    u64[1] = pawn_key
    u64[2] = minor_key
    u64[3] = np_w_key
    u64[4] = np_b_key
    u64[5] = psqt

    from_sq = get_from_square(move)
    to_sq = get_to_square(move)
    flag = get_special_move_flag(move)

    moving_bb_idx = int(mb_get_ptr(gs_ptr, from_sq))
    if moving_bb_idx < 0:
        moving_pt = find_piece_type_for_square(_pb(pb_ptr), from_sq, side)
        moving_bb_idx = side * 6 + moving_pt
    else:
        moving_pt = moving_bb_idx - (6 if side == BLACK else 0)

    captured_pt = np.int8(-1)
    cap_bb_idx = int(mb_get_ptr(gs_ptr, to_sq))

    from_bit = _sq_bit(from_sq)
    to_bit = _sq_bit(to_sq)
    move_mask = from_bit | to_bit
    move_zdiff = _ld_psq_key(moving_bb_idx, from_sq) ^ _ld_psq_key(moving_bb_idx, to_sq)
    key ^= move_zdiff
    piece_bbs[moving_bb_idx] ^= move_mask
    occupancy_bbs[side] ^= move_mask
    occupancy_bbs[2] ^= move_mask
    mb_set_ptr(gs_ptr, from_sq, np.int8(-1))
    mb_set_ptr(gs_ptr, to_sq, np.int8(moving_bb_idx))

    psqt = np.uint64(psqt - _ld_pst_packed(moving_bb_idx, from_sq) + _ld_pst_packed(moving_bb_idx, to_sq))
    pawn_key, minor_key, np_w_key, np_b_key = _xor_hash_keys(side, moving_pt, move_zdiff, pawn_key, minor_key, np_w_key, np_b_key)

    is_capture = False
    if cap_bb_idx >= 0:
        is_capture = True
        captured_pt = np.int8(cap_bb_idx - (6 if opp_side == BLACK else 0))
        cap_zkey = _ld_psq_key(cap_bb_idx, to_sq)
        piece_bbs[cap_bb_idx] &= ~to_bit
        occupancy_bbs[opp_side] &= ~to_bit
        occupancy_bbs[2] ^= to_bit
        key ^= cap_zkey
        psqt = np.uint64(psqt - _ld_pst_packed(cap_bb_idx, to_sq))
        pawn_key, minor_key, np_w_key, np_b_key = _xor_hash_keys(opp_side, captured_pt, cap_zkey, pawn_key, minor_key, np_w_key, np_b_key)

    if flag != 0:
        key, psqt, pawn_key, minor_key, np_w_key, np_b_key, is_capture, captured_pt = _call_make_special_sym(
            pb_ptr, ob_ptr, gs_ptr, np.uint16(move),
            np.int64(from_sq), np.int64(to_sq), np.int64(flag), side, opp_side,
            np.int64(moving_bb_idx), to_bit,
            key, psqt, pawn_key, minor_key, np_w_key, np_b_key,
            is_capture, captured_pt,
        )

    new_castle = cur_castle
    if cur_castle != 0:
        new_castle = cur_castle & _ld_castle_update(from_sq) & _ld_castle_update(to_sq)
        if new_castle != cur_castle:
            key ^= _ld_castle_key(cur_castle) ^ _ld_castle_key(new_castle)

    new_ep = np.uint64(64)
    if moving_pt == PAWN:
        if side == WHITE and (to_sq - from_sq) == 16 and (piece_bbs[6] & _ld_adj_sq_mask(to_sq)) != np.uint64(0):
            new_ep = np.uint64(from_sq + 8)
        elif side == BLACK and (from_sq - to_sq) == 16 and (piece_bbs[0] & _ld_adj_sq_mask(to_sq)) != np.uint64(0):
            new_ep = np.uint64(from_sq - 8)
    if cur_ep != new_ep:
        if cur_ep != 64:
            key ^= _ld_ep_key(cur_ep & np.uint64(7))
        if new_ep != 64:
            key ^= _ld_ep_key(new_ep & np.uint64(7))

    key ^= SIDE_TO_MOVE_KEY
    game_state[0] = opp_side
    game_state[1] = new_castle
    game_state[2] = new_ep
    game_state[3] = np.uint64(0) if (moving_pt == PAWN or is_capture) else cur_hm + 1
    game_state[4] = key
    game_state[PAWN_KEY_INDEX] = pawn_key
    game_state[MINOR_KEY_INDEX] = minor_key
    game_state[NON_PAWN_KEY_WHITE_INDEX] = np_w_key
    game_state[NON_PAWN_KEY_BLACK_INDEX] = np_b_key
    game_state[PSQT_SCORE_INDEX] = psqt

    u64[6] = (
        np.uint64(np.uint16(cur_hm))
        | (np.uint64(np.uint8(np.int8(moving_pt))) << np.uint64(16))
        | (np.uint64(np.uint8(captured_pt)) << np.uint64(24))
        | (np.uint64(np.uint8(cur_castle)) << np.uint64(32))
        | (np.uint64(np.uint8(cur_ep)) << np.uint64(40))
    )
    return np.int8(moving_pt), captured_pt


@njit_sig(numba.void(*_UNMAKE_UNDO_ARGS), fn_sym="chess_old_fn_unmake_move_undo", cache=True, boundscheck=False, fastmath=True, inline='never')
def unmake_move_undo_raw(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr, ply):
    """Zero-NRT unmake_move_undo operating directly on int64 pointers."""
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    u64 = int_to_ptr(undo_ptr + np.int64(ply) * np.int64(64), np.uint64)
    w6 = u64[6]
    moving_pt = int(np.int8(np.uint8((w6 >> np.uint64(16)) & np.uint64(0xFF))))
    captured_pt = int(np.int8(np.uint8((w6 >> np.uint64(24)) & np.uint64(0xFF))))
    side = 1 - game_state[0]
    opp_side = 1 - side
    from_sq, to_sq, flag = get_from_square(move), get_to_square(move), get_special_move_flag(move)
    from_bit, to_bit = _sq_bit(from_sq), _sq_bit(to_sq)
    move_mask = from_bit | to_bit

    if flag == 0:
        moving_bb_idx = side * 6 + moving_pt
        piece_bbs[moving_bb_idx] ^= move_mask
        occupancy_bbs[side] ^= move_mask
        occupancy_bbs[2] ^= move_mask
        mb_set_ptr(gs_ptr, from_sq, np.int8(moving_bb_idx))
        if captured_pt != -1:
            cap_bb_idx = opp_side * 6 + captured_pt
            piece_bbs[cap_bb_idx] |= to_bit
            occupancy_bbs[opp_side] |= to_bit
            occupancy_bbs[2] ^= to_bit
            mb_set_ptr(gs_ptr, to_sq, np.int8(cap_bb_idx))
        else:
            mb_set_ptr(gs_ptr, to_sq, np.int8(-1))
    else:
        _call_unmake_special_sym(
            pb_ptr, ob_ptr, gs_ptr, np.uint16(move),
            np.int64(from_sq), np.int64(to_sq), np.int64(flag), side, opp_side,
            np.int64(moving_pt), np.int64(captured_pt), from_bit, to_bit, move_mask,
        )

    game_state[0] = side
    game_state[1] = (w6 >> np.uint64(32)) & np.uint64(0xFF)
    game_state[2] = (w6 >> np.uint64(40)) & np.uint64(0xFF)
    game_state[3] = w6 & np.uint64(0xFFFF)
    game_state[4] = u64[0]
    game_state[PAWN_KEY_INDEX] = u64[1]
    game_state[MINOR_KEY_INDEX] = u64[2]
    game_state[NON_PAWN_KEY_WHITE_INDEX] = u64[3]
    game_state[NON_PAWN_KEY_BLACK_INDEX] = u64[4]
    game_state[PSQT_SCORE_INDEX] = u64[5]


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def make_move_undo(piece_bbs, occupancy_bbs, game_state, move, undo_stack, ply):
    """Execute move in-place, record undo_stack[ply], return (moved_pt, cap_pt)."""
    return make_move_undo_raw(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), np.uint16(move), array_data_ptr(undo_stack), np.int64(ply))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def unmake_move_undo(piece_bbs, occupancy_bbs, game_state, move, undo_stack, ply):
    """Undo move in-place from undo_stack[ply], restoring bitboards, mailbox[64], and game_state."""
    unmake_move_undo_raw(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), np.uint16(move), array_data_ptr(undo_stack), np.int64(ply))


@njit_sig(unmake_info_signature(piece_bbs_signature, occupancy_bbs_signature, game_state_signature, numba.uint16), cache=True, boundscheck=False, fastmath=True)
def make_move(piece_bbs: np.ndarray, occupancy_bbs: np.ndarray, game_state: np.ndarray, move: np.uint16):
    """Legacy tuple-returning wrapper delegating to make_move_undo."""
    buf = np.empty(1, dtype=undo_entry_dtype)
    make_move_undo(piece_bbs, occupancy_bbs, game_state, move, buf, 0)
    u = buf[0]
    return (u['moving_piece'], u['captured_piece'], u['castling_rights'], u['ep_square'], u['halfmove_clock'], u['zobrist_key'], u['pawn_key'], u['minor_key'], u['np_white_key'], u['np_black_key'], u['psqt_score'])


@njit_sig(numba.void(piece_bbs_signature, occupancy_bbs_signature, game_state_signature, numba.uint16, unmake_info_signature), cache=True, boundscheck=False, fastmath=True)
def unmake_move(piece_bbs: np.ndarray, occupancy_bbs: np.ndarray, game_state: np.ndarray, move: np.uint16, unmake_info: tuple):
    """Legacy tuple-accepting wrapper delegating to unmake_move_undo."""
    buf = np.empty(1, dtype=undo_entry_dtype)
    u = buf[0]
    (u['moving_piece'], u['captured_piece'], u['castling_rights'], u['ep_square'], u['halfmove_clock'], u['zobrist_key'], u['pawn_key'], u['minor_key'], u['np_white_key'], u['np_black_key'], u['psqt_score']) = unmake_info
    unmake_move_undo(piece_bbs, occupancy_bbs, game_state, move, buf, 0)


@numba.njit(numba.void(numba.int64), cache=True, boundscheck=False, fastmath=True, inline='always')
def make_null_move_raw(gs_ptr):
    """Execute null move in-place via raw pointer (0 NRT)."""
    game_state = _gs(gs_ptr)
    ep = game_state[2]
    key = game_state[4] ^ SIDE_TO_MOVE_KEY
    if ep != 64:
        key ^= _ld_ep_key(ep & np.uint64(7))
    game_state[0] = 1 - game_state[0]
    game_state[2] = 64
    game_state[4] = key


@numba.jit(numba.void(game_state_signature), nopython=True, cache=True, boundscheck=False, fastmath=True)
def make_null_move(game_state: np.ndarray):
    """Execute null move in-place (toggle side, clear EP, preserve halfmove clock)."""
    make_null_move_raw(array_data_ptr(game_state))
