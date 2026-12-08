"""Board make/unmake, null-move toggle, Zobrist/PSQT/mailbox incremental updates."""
import numpy as np
import numba
from chess_engine.classical.move import (get_from_square, get_to_square, get_special_move_flag, get_promotion_piece, SPECIAL_MOVE_FLAG_PROMOTION, SPECIAL_MOVE_FLAG_EN_PASSANT, SPECIAL_MOVE_FLAG_CASTLING)
from chess_engine.classical.zobrist import (PIECE_SQUARE_KEYS, SIDE_TO_MOVE_KEY, EN_PASSANT_FILE_KEYS, CASTLING_RIGHTS_KEYS)
from chess_engine.classical.engine_types import (piece_bbs_signature, occupancy_bbs_signature, game_state_signature, unmake_info_signature, undo_entry_dtype, undo_stack_signature, _pb, _ob, _gs, carray_from_addr, array_data_ptr, int_to_ptr, numba_undo_entry_type, njit_sig)
from chess_engine.classical.bitboard_utils import mb_get_ptr, mb_set_ptr
from chess_engine.classical.constants import (MAX_PLY, PAWN_KEY_INDEX, MINOR_KEY_INDEX, NON_PAWN_KEY_WHITE_INDEX, NON_PAWN_KEY_BLACK_INDEX, PSQT_SCORE_INDEX, PST_PACKED, BB_SQUARES)

PAWN, ROOK, KING = 0, 3, 5
WHITE, BLACK = 0, 1
WK_CASTLE, WQ_CASTLE, BK_CASTLE, BQ_CASTLE = 1, 2, 4, 8
ALL_CASTLING_RIGHTS = 15

CASTLING_UPDATE_MASK = np.full(64, ALL_CASTLING_RIGHTS, dtype=np.uint64)
for _sq, _loss in ((0, WQ_CASTLE), (4, WK_CASTLE | WQ_CASTLE), (7, WK_CASTLE), (56, BQ_CASTLE), (60, BK_CASTLE | BQ_CASTLE), (63, BK_CASTLE)): CASTLING_UPDATE_MASK[_sq] -= _loss

_ADJACENT_SQ_MASK = np.zeros(64, dtype=np.uint64)
for _sq in range(64):
    if (_sq & 7) > 0: _ADJACENT_SQ_MASK[_sq] |= np.uint64(1) << np.uint64(_sq - 1)
    if (_sq & 7) < 7: _ADJACENT_SQ_MASK[_sq] |= np.uint64(1) << np.uint64(_sq + 1)

make_undo_return_signature = numba.types.UniTuple(numba.int8, 2)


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


@njit_sig(make_undo_return_signature(numba.int64, numba.int64, numba.int64, numba.uint16, numba.int64, numba.int64), cache=True, boundscheck=False, fastmath=True, inline='never')
def make_move_undo_raw(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr, ply):
    """Zero-NRT make_move_undo operating directly on int64 pointers."""
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    side = game_state[0]
    opp_side = 1 - side
    cur_castle = game_state[1]
    cur_ep = game_state[2]
    cur_hm = game_state[3]
    orig_key = key = game_state[4]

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

    move_mask = BB_SQUARES[from_sq] | BB_SQUARES[to_sq]
    move_zdiff = PIECE_SQUARE_KEYS[moving_bb_idx, from_sq] ^ PIECE_SQUARE_KEYS[moving_bb_idx, to_sq]
    key ^= move_zdiff
    piece_bbs[moving_bb_idx] ^= move_mask
    occupancy_bbs[side] ^= move_mask
    occupancy_bbs[2] ^= move_mask
    mb_set_ptr(gs_ptr, from_sq, np.int8(-1))
    mb_set_ptr(gs_ptr, to_sq, np.int8(moving_bb_idx))

    old_pk = pawn_key = game_state[PAWN_KEY_INDEX]
    old_mk = minor_key = game_state[MINOR_KEY_INDEX]
    old_npw = np_w_key = game_state[NON_PAWN_KEY_WHITE_INDEX]
    old_npb = np_b_key = game_state[NON_PAWN_KEY_BLACK_INDEX]
    old_psqt = psqt = game_state[PSQT_SCORE_INDEX]

    psqt = np.uint64(psqt - PST_PACKED[moving_bb_idx, from_sq] + PST_PACKED[moving_bb_idx, to_sq])
    pawn_key, minor_key, np_w_key, np_b_key = _xor_hash_keys(side, moving_pt, move_zdiff, pawn_key, minor_key, np_w_key, np_b_key)

    is_capture = False
    if cap_bb_idx >= 0:
        is_capture = True
        captured_pt = np.int8(cap_bb_idx - (6 if opp_side == BLACK else 0))
        cap_mask = BB_SQUARES[to_sq]
        cap_zkey = PIECE_SQUARE_KEYS[cap_bb_idx, to_sq]
        piece_bbs[cap_bb_idx] &= ~cap_mask
        occupancy_bbs[opp_side] &= ~cap_mask
        occupancy_bbs[2] ^= cap_mask
        key ^= cap_zkey
        psqt = np.uint64(psqt - PST_PACKED[cap_bb_idx, to_sq])
        pawn_key, minor_key, np_w_key, np_b_key = _xor_hash_keys(opp_side, captured_pt, cap_zkey, pawn_key, minor_key, np_w_key, np_b_key)

    if flag != 0:
        if flag == SPECIAL_MOVE_FLAG_PROMOTION:
            promo_pt = get_promotion_piece(move) + 1
            promo_bb_idx = side * 6 + promo_pt
            piece_bbs[moving_bb_idx] ^= BB_SQUARES[to_sq]
            piece_bbs[promo_bb_idx] |= BB_SQUARES[to_sq]
            mb_set_ptr(gs_ptr, to_sq, np.int8(promo_bb_idx))
            from_k, promo_k = PIECE_SQUARE_KEYS[moving_bb_idx, to_sq], PIECE_SQUARE_KEYS[promo_bb_idx, to_sq]
            key ^= from_k ^ promo_k
            psqt = np.uint64(psqt - PST_PACKED[moving_bb_idx, to_sq] + PST_PACKED[promo_bb_idx, to_sq])
            pawn_key ^= from_k
            pawn_key, minor_key, np_w_key, np_b_key = _xor_hash_keys(side, promo_pt, promo_k, pawn_key, minor_key, np_w_key, np_b_key)
        elif flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
            is_capture = True
            captured_pt = np.int8(PAWN)
            cap_pawn_idx = opp_side * 6 + PAWN
            cap_pawn_sq = to_sq + (8 if side == BLACK else -8)
            cap_mask = BB_SQUARES[cap_pawn_sq]
            piece_bbs[cap_pawn_idx] &= ~cap_mask
            occupancy_bbs[opp_side] &= ~cap_mask
            occupancy_bbs[2] ^= cap_mask
            mb_set_ptr(gs_ptr, cap_pawn_sq, np.int8(-1))
            ep_k = PIECE_SQUARE_KEYS[cap_pawn_idx, cap_pawn_sq]
            key ^= ep_k
            pawn_key ^= ep_k
            psqt = np.uint64(psqt - PST_PACKED[cap_pawn_idx, cap_pawn_sq])
        elif flag == SPECIAL_MOVE_FLAG_CASTLING:
            ks = to_sq > from_sq
            r_from, r_to = ((7, 5) if ks else (0, 3)) if side == WHITE else ((63, 61) if ks else (56, 59))
            r_idx = side * 6 + ROOK
            r_mask = BB_SQUARES[r_from] | BB_SQUARES[r_to]
            r_zdiff = PIECE_SQUARE_KEYS[r_idx, r_from] ^ PIECE_SQUARE_KEYS[r_idx, r_to]
            piece_bbs[r_idx] ^= r_mask
            occupancy_bbs[side] ^= r_mask
            occupancy_bbs[2] ^= r_mask
            mb_set_ptr(gs_ptr, r_from, np.int8(-1))
            mb_set_ptr(gs_ptr, r_to, np.int8(r_idx))
            key ^= r_zdiff
            psqt = np.uint64(psqt - PST_PACKED[r_idx, r_from] + PST_PACKED[r_idx, r_to])
            pawn_key, minor_key, np_w_key, np_b_key = _xor_hash_keys(side, ROOK, r_zdiff, pawn_key, minor_key, np_w_key, np_b_key)

    new_castle = cur_castle
    if cur_castle != 0:
        new_castle = cur_castle & CASTLING_UPDATE_MASK[from_sq] & CASTLING_UPDATE_MASK[to_sq]
        if new_castle != cur_castle:
            key ^= CASTLING_RIGHTS_KEYS[cur_castle] ^ CASTLING_RIGHTS_KEYS[new_castle]

    new_ep = np.uint64(64)
    if moving_pt == PAWN:
        if side == WHITE and (to_sq - from_sq) == 16 and (piece_bbs[6] & _ADJACENT_SQ_MASK[to_sq]) != np.uint64(0):
            new_ep = np.uint64(from_sq + 8)
        elif side == BLACK and (from_sq - to_sq) == 16 and (piece_bbs[0] & _ADJACENT_SQ_MASK[to_sq]) != np.uint64(0):
            new_ep = np.uint64(from_sq - 8)
    if cur_ep != new_ep:
        if cur_ep != 64: key ^= EN_PASSANT_FILE_KEYS[cur_ep & np.uint64(7)]
        if new_ep != 64: key ^= EN_PASSANT_FILE_KEYS[new_ep & np.uint64(7)]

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

    u64 = int_to_ptr(undo_ptr + np.int64(ply) * np.int64(64), np.uint64)
    u64[0], u64[1], u64[2], u64[3], u64[4], u64[5] = orig_key, old_pk, old_mk, old_npw, old_npb, old_psqt
    u64[6] = np.uint64(np.uint16(cur_hm)) | (np.uint64(np.uint8(np.int8(moving_pt))) << np.uint64(16)) | (np.uint64(np.uint8(captured_pt)) << np.uint64(24)) | (np.uint64(np.uint8(cur_castle)) << np.uint64(32)) | (np.uint64(np.uint8(cur_ep)) << np.uint64(40))
    return np.int8(moving_pt), captured_pt


@njit_sig(numba.void(numba.int64, numba.int64, numba.int64, numba.uint16, numba.int64, numba.int64), cache=True, boundscheck=False, fastmath=True, inline='never')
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
    move_mask = BB_SQUARES[from_sq] | BB_SQUARES[to_sq]

    if flag == 0:
        moving_bb_idx = side * 6 + moving_pt
        piece_bbs[moving_bb_idx] ^= move_mask
        occupancy_bbs[side] ^= move_mask
        occupancy_bbs[2] ^= move_mask
        mb_set_ptr(gs_ptr, from_sq, np.int8(moving_bb_idx))
        if captured_pt != -1:
            cap_bb_idx = opp_side * 6 + captured_pt
            cap_mask = BB_SQUARES[to_sq]
            piece_bbs[cap_bb_idx] |= cap_mask
            occupancy_bbs[opp_side] |= cap_mask
            occupancy_bbs[2] ^= cap_mask
            mb_set_ptr(gs_ptr, to_sq, np.int8(cap_bb_idx))
        else:
            mb_set_ptr(gs_ptr, to_sq, np.int8(-1))
    else:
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
            promo_mask, pawn_mask = BB_SQUARES[to_sq], BB_SQUARES[from_sq]
            piece_bbs[promo_bb_idx] &= ~promo_mask
            piece_bbs[moving_bb_idx] |= pawn_mask
            occupancy_bbs[side] &= ~promo_mask
            occupancy_bbs[side] |= pawn_mask
            mb_set_ptr(gs_ptr, from_sq, np.int8(moving_bb_idx))
            mb_set_ptr(gs_ptr, to_sq, np.int8(-1))
            occupancy_bbs[2] ^= pawn_mask if captured_pt != -1 else move_mask

        if flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
            cap_pawn_idx = opp_side * 6 + PAWN
            cap_pawn_sq = to_sq + (8 if side == BLACK else -8)
            cap_mask = BB_SQUARES[cap_pawn_sq]
            piece_bbs[cap_pawn_idx] |= cap_mask
            occupancy_bbs[opp_side] |= cap_mask
            occupancy_bbs[2] ^= cap_mask
            mb_set_ptr(gs_ptr, cap_pawn_sq, np.int8(cap_pawn_idx))
        elif flag == SPECIAL_MOVE_FLAG_CASTLING:
            ks = to_sq > from_sq
            r_from, r_to = ((7, 5) if ks else (0, 3)) if side == WHITE else ((63, 61) if ks else (56, 59))
            r_idx = side * 6 + ROOK
            r_mask = BB_SQUARES[r_from] | BB_SQUARES[r_to]
            piece_bbs[r_idx] ^= r_mask
            occupancy_bbs[side] ^= r_mask
            occupancy_bbs[2] ^= r_mask
            mb_set_ptr(gs_ptr, r_to, np.int8(-1))
            mb_set_ptr(gs_ptr, r_from, np.int8(r_idx))

        if captured_pt != -1 and flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
            cap_bb_idx = opp_side * 6 + captured_pt
            cap_mask = BB_SQUARES[to_sq]
            piece_bbs[cap_bb_idx] |= cap_mask
            occupancy_bbs[opp_side] |= cap_mask
            mb_set_ptr(gs_ptr, to_sq, np.int8(cap_bb_idx))
            if flag != SPECIAL_MOVE_FLAG_PROMOTION:
                occupancy_bbs[2] ^= cap_mask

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


@numba.jit(unmake_info_signature(piece_bbs_signature, occupancy_bbs_signature, game_state_signature, numba.uint16), nopython=True, cache=True, boundscheck=False, fastmath=True)
def make_move(piece_bbs: np.ndarray, occupancy_bbs: np.ndarray, game_state: np.ndarray, move: np.uint16):
    """Legacy tuple-returning wrapper delegating to make_move_undo."""
    buf = np.empty(1, dtype=undo_entry_dtype)
    make_move_undo(piece_bbs, occupancy_bbs, game_state, move, buf, 0)
    u = buf[0]
    return (u['moving_piece'], u['captured_piece'], u['castling_rights'], u['ep_square'], u['halfmove_clock'], u['zobrist_key'], u['pawn_key'], u['minor_key'], u['np_white_key'], u['np_black_key'], u['psqt_score'])


@numba.jit(numba.void(piece_bbs_signature, occupancy_bbs_signature, game_state_signature, numba.uint16, unmake_info_signature), nopython=True, cache=True, boundscheck=False, fastmath=True)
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
        key ^= EN_PASSANT_FILE_KEYS[ep & np.uint64(7)]
    game_state[0] = 1 - game_state[0]
    game_state[2] = 64
    game_state[4] = key


@numba.jit(numba.void(game_state_signature), nopython=True, cache=True, boundscheck=False, fastmath=True)
def make_null_move(game_state: np.ndarray):
    """Execute null move in-place (toggle side, clear EP, preserve halfmove clock)."""
    make_null_move_raw(array_data_ptr(game_state))
