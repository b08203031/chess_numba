# chess_engine/classical/board_operations.py

import numpy as np
import numba
from chess_engine.classical.move import (
    get_from_square, get_to_square, get_special_move_flag, get_promotion_piece,
    SPECIAL_MOVE_FLAG_PROMOTION, SPECIAL_MOVE_FLAG_EN_PASSANT, SPECIAL_MOVE_FLAG_CASTLING
)
from chess_engine.classical.zobrist import (
    PIECE_SQUARE_KEYS, SIDE_TO_MOVE_KEY, EN_PASSANT_FILE_KEYS, CASTLING_RIGHTS_KEYS
)
from chess_engine.classical.engine_types import (
    piece_bbs_signature, occupancy_bbs_signature, game_state_signature,
    unmake_info_signature, undo_entry_dtype, undo_stack_signature,
)
from chess_engine.classical.bitboard_utils import mb_get, mb_set
from chess_engine.classical.constants import (
    PAWN_KEY_INDEX, MINOR_KEY_INDEX, NON_PAWN_KEY_WHITE_INDEX, NON_PAWN_KEY_BLACK_INDEX,
    PSQT_SCORE_INDEX, PST_PACKED, BB_SQUARES,
)

# --- Piece Type Constants / 棋子類型常量 ---
PAWN, ROOK, KING = 0, 3, 5
WHITE, BLACK = 0, 1

# --- Castling Rights Constants / 王車易位權限常量 ---
WK_CASTLE, WQ_CASTLE, BK_CASTLE, BQ_CASTLE = 1, 2, 4, 8
ALL_CASTLING_RIGHTS = 15

# --- Pre-computed Castling Update Masks ---
CASTLING_UPDATE_MASK = np.full(64, ALL_CASTLING_RIGHTS, dtype=np.uint64)
CASTLING_UPDATE_MASK[0] -= WQ_CASTLE
CASTLING_UPDATE_MASK[4] -= (WK_CASTLE | WQ_CASTLE)
CASTLING_UPDATE_MASK[7] -= WK_CASTLE
CASTLING_UPDATE_MASK[56] -= BQ_CASTLE
CASTLING_UPDATE_MASK[60] -= (BK_CASTLE | BQ_CASTLE)
CASTLING_UPDATE_MASK[63] -= BK_CASTLE

# --- Pre-computed Horizontal Neighbor Masks for Conditional EP ---
_ADJACENT_SQ_MASK = np.zeros(64, dtype=np.uint64)
for _sq in range(64):
    _f = _sq & 7
    if _f > 0:
        _ADJACENT_SQ_MASK[_sq] |= np.uint64(1) << np.uint64(_sq - 1)
    if _f < 7:
        _ADJACENT_SQ_MASK[_sq] |= np.uint64(1) << np.uint64(_sq + 1)

make_undo_return_signature = numba.types.UniTuple(numba.int8, 2)


@numba.jit(numba.int8(piece_bbs_signature, numba.uint8, numba.uint8), nopython=True, cache=True, inline='always')
def find_piece_type_for_square(piece_bbs: np.ndarray, square: int, color: int) -> int:
    """Bitboard fallback piece lookup (0-5 or -1) for callers without mailbox."""
    bit = BB_SQUARES[square]
    start_index = color * 6
    for i in range(6):
        if piece_bbs[start_index + i] & bit:
            return i
    return -1


@numba.njit(
    make_undo_return_signature(
        piece_bbs_signature, occupancy_bbs_signature, game_state_signature,
        numba.uint16, undo_stack_signature, numba.int64
    ),
    cache=True, boundscheck=False, fastmath=True,
)
def make_move_undo(piece_bbs, occupancy_bbs, game_state, move, undo_stack, ply):
    """Execute move in-place (bitboards + mailbox[64]), record undo_stack[ply], return (moved_pt, cap_pt)."""
    side = game_state[0]
    current_castling_rights = game_state[1]
    current_ep_square = game_state[2]
    current_halfmove_clock = game_state[3]
    zobrist_key = game_state[4]

    original_zobrist_key = zobrist_key
    key = zobrist_key

    from_sq = get_from_square(move)
    to_sq = get_to_square(move)
    flag = get_special_move_flag(move)

    moving_piece_bb_idx = int(mb_get(game_state, from_sq))
    if moving_piece_bb_idx < 0:
        moving_piece_type = find_piece_type_for_square(piece_bbs, from_sq, side)
        moving_piece_bb_idx = side * 6 + moving_piece_type
    else:
        moving_piece_type = moving_piece_bb_idx - (6 if side == BLACK else 0)

    captured_piece_type = np.int8(-1)

    # Read destination occupant before updating mailbox
    cap_bb_idx = int(mb_get(game_state, to_sq))

    # --- Piece Movement ---
    move_mask = BB_SQUARES[from_sq] | BB_SQUARES[to_sq]
    key ^= PIECE_SQUARE_KEYS[moving_piece_bb_idx, from_sq]
    key ^= PIECE_SQUARE_KEYS[moving_piece_bb_idx, to_sq]
    piece_bbs[moving_piece_bb_idx] ^= move_mask
    occupancy_bbs[side] ^= move_mask
    occupancy_bbs[2] ^= move_mask
    mb_set(game_state, from_sq, np.int8(-1))
    mb_set(game_state, to_sq, np.int8(moving_piece_bb_idx))

    pawn_key = game_state[PAWN_KEY_INDEX]
    minor_key = game_state[MINOR_KEY_INDEX]
    np_white_key = game_state[NON_PAWN_KEY_WHITE_INDEX]
    np_black_key = game_state[NON_PAWN_KEY_BLACK_INDEX]
    psqt_score = game_state[PSQT_SCORE_INDEX]

    old_pawn_key = pawn_key
    old_minor_key = minor_key
    old_np_white_key = np_white_key
    old_np_black_key = np_black_key
    old_psqt_score = psqt_score

    psqt_score = np.uint64(psqt_score - PST_PACKED[moving_piece_bb_idx, from_sq] + PST_PACKED[moving_piece_bb_idx, to_sq])

    if moving_piece_type == PAWN:
        pawn_key ^= PIECE_SQUARE_KEYS[moving_piece_bb_idx, from_sq]
        pawn_key ^= PIECE_SQUARE_KEYS[moving_piece_bb_idx, to_sq]
    else:
        if moving_piece_type == 1 or moving_piece_type == 2:
            minor_key ^= PIECE_SQUARE_KEYS[moving_piece_bb_idx, from_sq]
            minor_key ^= PIECE_SQUARE_KEYS[moving_piece_bb_idx, to_sq]
        if side == WHITE:
            np_white_key ^= PIECE_SQUARE_KEYS[moving_piece_bb_idx, from_sq]
            np_white_key ^= PIECE_SQUARE_KEYS[moving_piece_bb_idx, to_sq]
        else:
            np_black_key ^= PIECE_SQUARE_KEYS[moving_piece_bb_idx, from_sq]
            np_black_key ^= PIECE_SQUARE_KEYS[moving_piece_bb_idx, to_sq]

    is_capture = False
    # --- Standard Capture ---
    if cap_bb_idx >= 0:
        is_capture = True
        opponent_color = 1 - side
        captured_piece_type = np.int8(cap_bb_idx - (6 if opponent_color == BLACK else 0))

        capture_mask = BB_SQUARES[to_sq]
        piece_bbs[cap_bb_idx] &= ~capture_mask
        occupancy_bbs[opponent_color] &= ~capture_mask
        key ^= PIECE_SQUARE_KEYS[cap_bb_idx, to_sq]
        occupancy_bbs[2] ^= capture_mask
        psqt_score = np.uint64(psqt_score - PST_PACKED[cap_bb_idx, to_sq])

        if captured_piece_type == PAWN:
            pawn_key ^= PIECE_SQUARE_KEYS[cap_bb_idx, to_sq]
        else:
            if captured_piece_type == 1 or captured_piece_type == 2:
                minor_key ^= PIECE_SQUARE_KEYS[cap_bb_idx, to_sq]
            if opponent_color == WHITE:
                np_white_key ^= PIECE_SQUARE_KEYS[cap_bb_idx, to_sq]
            else:
                np_black_key ^= PIECE_SQUARE_KEYS[cap_bb_idx, to_sq]

    # --- Handle Special Moves ---
    if flag == SPECIAL_MOVE_FLAG_PROMOTION:
        promo_piece_type = get_promotion_piece(move) + 1
        promo_piece_bb_idx = side * 6 + promo_piece_type

        piece_bbs[moving_piece_bb_idx] ^= BB_SQUARES[to_sq]
        piece_bbs[promo_piece_bb_idx] |= BB_SQUARES[to_sq]
        mb_set(game_state, to_sq, np.int8(promo_piece_bb_idx))

        key ^= PIECE_SQUARE_KEYS[moving_piece_bb_idx, to_sq]
        key ^= PIECE_SQUARE_KEYS[promo_piece_bb_idx, to_sq]
        psqt_score = np.uint64(psqt_score - PST_PACKED[moving_piece_bb_idx, to_sq] + PST_PACKED[promo_piece_bb_idx, to_sq])

        pawn_key ^= PIECE_SQUARE_KEYS[moving_piece_bb_idx, to_sq]
        if promo_piece_type == 1 or promo_piece_type == 2:
            minor_key ^= PIECE_SQUARE_KEYS[promo_piece_bb_idx, to_sq]
        if side == WHITE:
            np_white_key ^= PIECE_SQUARE_KEYS[promo_piece_bb_idx, to_sq]
        else:
            np_black_key ^= PIECE_SQUARE_KEYS[promo_piece_bb_idx, to_sq]

    elif flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
        is_capture = True
        captured_piece_type = np.int8(PAWN)
        opponent_color = 1 - side
        captured_pawn_bb_idx = opponent_color * 6 + PAWN
        captured_pawn_sq = to_sq + (8 if side == BLACK else -8)
        capture_mask = BB_SQUARES[captured_pawn_sq]

        piece_bbs[captured_pawn_bb_idx] &= ~capture_mask
        occupancy_bbs[opponent_color] &= ~capture_mask
        occupancy_bbs[2] ^= capture_mask
        mb_set(game_state, captured_pawn_sq, np.int8(-1))
        key ^= PIECE_SQUARE_KEYS[captured_pawn_bb_idx, captured_pawn_sq]
        pawn_key ^= PIECE_SQUARE_KEYS[captured_pawn_bb_idx, captured_pawn_sq]
        psqt_score = np.uint64(psqt_score - PST_PACKED[captured_pawn_bb_idx, captured_pawn_sq])

    elif flag == SPECIAL_MOVE_FLAG_CASTLING:
        king_side_castle = to_sq > from_sq
        rook_from_sq, rook_to_sq = ((7, 5) if king_side_castle else (0, 3)) if side == WHITE else ((63, 61) if king_side_castle else (56, 59))
        rook_bb_idx = side * 6 + ROOK
        rook_move_mask = BB_SQUARES[rook_from_sq] | BB_SQUARES[rook_to_sq]

        piece_bbs[rook_bb_idx] ^= rook_move_mask
        occupancy_bbs[side] ^= rook_move_mask
        occupancy_bbs[2] ^= rook_move_mask
        mb_set(game_state, rook_from_sq, np.int8(-1))
        mb_set(game_state, rook_to_sq, np.int8(rook_bb_idx))
        key ^= PIECE_SQUARE_KEYS[rook_bb_idx, rook_from_sq]
        key ^= PIECE_SQUARE_KEYS[rook_bb_idx, rook_to_sq]
        psqt_score = np.uint64(psqt_score - PST_PACKED[rook_bb_idx, rook_from_sq] + PST_PACKED[rook_bb_idx, rook_to_sq])

        if side == WHITE:
            np_white_key ^= PIECE_SQUARE_KEYS[rook_bb_idx, rook_from_sq]
            np_white_key ^= PIECE_SQUARE_KEYS[rook_bb_idx, rook_to_sq]
        else:
            np_black_key ^= PIECE_SQUARE_KEYS[rook_bb_idx, rook_from_sq]
            np_black_key ^= PIECE_SQUARE_KEYS[rook_bb_idx, rook_to_sq]

    # --- Update Game State ---
    new_castling_rights = current_castling_rights & CASTLING_UPDATE_MASK[from_sq] & CASTLING_UPDATE_MASK[to_sq]
    if new_castling_rights != current_castling_rights:
        key ^= CASTLING_RIGHTS_KEYS[current_castling_rights]
        key ^= CASTLING_RIGHTS_KEYS[new_castling_rights]

    new_ep_square = np.uint64(64)
    if moving_piece_type == PAWN:
        if side == WHITE and (to_sq - from_sq) == 16:
            if (piece_bbs[6] & _ADJACENT_SQ_MASK[to_sq]) != np.uint64(0):
                new_ep_square = np.uint64(from_sq + 8)
        elif side == BLACK and (from_sq - to_sq) == 16:
            if (piece_bbs[0] & _ADJACENT_SQ_MASK[to_sq]) != np.uint64(0):
                new_ep_square = np.uint64(from_sq - 8)

    if new_ep_square != current_ep_square:
        if current_ep_square != 64:
            key ^= EN_PASSANT_FILE_KEYS[np.uint64(current_ep_square) % 8]
        if new_ep_square != 64:
            key ^= EN_PASSANT_FILE_KEYS[new_ep_square % 8]

    key ^= SIDE_TO_MOVE_KEY
    new_halfmove_clock = np.uint64(0) if (moving_piece_type == PAWN or is_capture) else current_halfmove_clock + 1

    game_state[0] = 1 - side
    game_state[1] = new_castling_rights
    game_state[2] = new_ep_square
    game_state[3] = new_halfmove_clock
    game_state[4] = key
    game_state[PAWN_KEY_INDEX] = pawn_key
    game_state[MINOR_KEY_INDEX] = minor_key
    game_state[NON_PAWN_KEY_WHITE_INDEX] = np_white_key
    game_state[NON_PAWN_KEY_BLACK_INDEX] = np_black_key
    game_state[PSQT_SCORE_INDEX] = psqt_score

    u = undo_stack[ply]
    u['zobrist_key'] = original_zobrist_key
    u['pawn_key'] = old_pawn_key
    u['minor_key'] = old_minor_key
    u['np_white_key'] = old_np_white_key
    u['np_black_key'] = old_np_black_key
    u['psqt_score'] = old_psqt_score
    u['halfmove_clock'] = np.uint16(current_halfmove_clock)
    u['moving_piece'] = np.int8(moving_piece_type)
    u['captured_piece'] = captured_piece_type
    u['castling_rights'] = np.uint8(current_castling_rights)
    u['ep_square'] = np.uint8(current_ep_square)

    return np.int8(moving_piece_type), captured_piece_type


@numba.njit(
    numba.void(
        piece_bbs_signature, occupancy_bbs_signature, game_state_signature,
        numba.uint16, undo_stack_signature, numba.int64
    ),
    cache=True, boundscheck=False, fastmath=True,
)
def unmake_move_undo(piece_bbs, occupancy_bbs, game_state, move, undo_stack, ply):
    """Undo move in-place from undo_stack[ply], restoring bitboards, mailbox[64], and game_state."""
    u = undo_stack[ply]
    moving_piece_type = int(u['moving_piece'])
    captured_piece_type = int(u['captured_piece'])

    side = 1 - game_state[0]
    from_sq = get_from_square(move)
    to_sq = get_to_square(move)
    flag = get_special_move_flag(move)

    if flag == SPECIAL_MOVE_FLAG_PROMOTION:
        moving_piece_type = PAWN

    moving_piece_bb_idx = side * 6 + moving_piece_type

    # --- Restore Piece Movement ---
    move_mask = BB_SQUARES[from_sq] | BB_SQUARES[to_sq]
    if flag != SPECIAL_MOVE_FLAG_PROMOTION:
        piece_bbs[moving_piece_bb_idx] ^= move_mask
        occupancy_bbs[side] ^= move_mask
        occupancy_bbs[2] ^= move_mask
        mb_set(game_state, from_sq, np.int8(moving_piece_bb_idx))
        mb_set(game_state, to_sq, np.int8(-1))
    else:
        promo_piece_type = get_promotion_piece(move) + 1
        promo_piece_bb_idx = side * 6 + promo_piece_type
        promo_mask = BB_SQUARES[to_sq]
        pawn_mask = BB_SQUARES[from_sq]

        piece_bbs[promo_piece_bb_idx] &= ~promo_mask
        piece_bbs[moving_piece_bb_idx] |= pawn_mask
        occupancy_bbs[side] &= ~promo_mask
        occupancy_bbs[side] |= pawn_mask
        mb_set(game_state, from_sq, np.int8(moving_piece_bb_idx))
        mb_set(game_state, to_sq, np.int8(-1))

        if captured_piece_type != -1:
            occupancy_bbs[2] ^= pawn_mask
        else:
            occupancy_bbs[2] ^= move_mask

    # --- Restore Special Moves (EP / Castling) ---
    if flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
        opponent_color = 1 - side
        captured_pawn_bb_idx = opponent_color * 6 + PAWN
        captured_pawn_sq = to_sq + (8 if side == BLACK else -8)
        capture_mask = BB_SQUARES[captured_pawn_sq]

        piece_bbs[captured_pawn_bb_idx] |= capture_mask
        occupancy_bbs[opponent_color] |= capture_mask
        occupancy_bbs[2] ^= capture_mask
        mb_set(game_state, captured_pawn_sq, np.int8(captured_pawn_bb_idx))

    elif flag == SPECIAL_MOVE_FLAG_CASTLING:
        king_side_castle = to_sq > from_sq
        rook_from_sq, rook_to_sq = ((7, 5) if king_side_castle else (0, 3)) if side == WHITE else ((63, 61) if king_side_castle else (56, 59))
        rook_bb_idx = side * 6 + ROOK
        rook_move_mask = BB_SQUARES[rook_from_sq] | BB_SQUARES[rook_to_sq]

        piece_bbs[rook_bb_idx] ^= rook_move_mask
        occupancy_bbs[side] ^= rook_move_mask
        occupancy_bbs[2] ^= rook_move_mask
        mb_set(game_state, rook_to_sq, np.int8(-1))
        mb_set(game_state, rook_from_sq, np.int8(rook_bb_idx))

    # --- Restore Captured Piece ---
    if captured_piece_type != -1 and flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
        opponent_color = 1 - side
        captured_piece_bb_idx = opponent_color * 6 + captured_piece_type
        capture_mask = BB_SQUARES[to_sq]

        piece_bbs[captured_piece_bb_idx] |= capture_mask
        occupancy_bbs[opponent_color] |= capture_mask
        mb_set(game_state, to_sq, np.int8(captured_piece_bb_idx))
        if flag != SPECIAL_MOVE_FLAG_PROMOTION:
            occupancy_bbs[2] ^= capture_mask

    # --- Restore Game State ---
    game_state[0] = side
    game_state[1] = u['castling_rights']
    game_state[2] = u['ep_square']
    game_state[3] = u['halfmove_clock']
    game_state[4] = u['zobrist_key']
    game_state[PAWN_KEY_INDEX] = u['pawn_key']
    game_state[MINOR_KEY_INDEX] = u['minor_key']
    game_state[NON_PAWN_KEY_WHITE_INDEX] = u['np_white_key']
    game_state[NON_PAWN_KEY_BLACK_INDEX] = u['np_black_key']
    game_state[PSQT_SCORE_INDEX] = u['psqt_score']


@numba.jit(unmake_info_signature(piece_bbs_signature, occupancy_bbs_signature, game_state_signature, numba.uint16), nopython=True, cache=True, boundscheck=False, fastmath=True)
def make_move(piece_bbs: np.ndarray, occupancy_bbs: np.ndarray, game_state: np.ndarray, move: np.uint16):
    """Legacy tuple-returning wrapper delegating to make_move_undo (kept for existing tests/helpers)."""
    buf = np.empty(1, dtype=undo_entry_dtype)
    make_move_undo(piece_bbs, occupancy_bbs, game_state, move, buf, 0)
    u = buf[0]
    return (
        u['moving_piece'],
        u['captured_piece'],
        u['castling_rights'],
        u['ep_square'],
        u['halfmove_clock'],
        u['zobrist_key'],
        u['pawn_key'],
        u['minor_key'],
        u['np_white_key'],
        u['np_black_key'],
        u['psqt_score'],
    )


@numba.jit(numba.void(
    piece_bbs_signature, occupancy_bbs_signature, game_state_signature, numba.uint16, unmake_info_signature
), nopython=True, cache=True, boundscheck=False, fastmath=True)
def unmake_move(piece_bbs: np.ndarray, occupancy_bbs: np.ndarray, game_state: np.ndarray, move: np.uint16, unmake_info: tuple):
    """Legacy tuple-accepting wrapper delegating to unmake_move_undo."""
    moving_piece_type, captured_piece_type, old_castling_rights, old_ep_square, old_halfmove_clock, old_zobrist_key, old_pawn_key, old_minor_key, old_np_white_key, old_np_black_key, old_psqt_score = unmake_info
    buf = np.empty(1, dtype=undo_entry_dtype)
    u = buf[0]
    u['moving_piece'] = moving_piece_type
    u['captured_piece'] = captured_piece_type
    u['castling_rights'] = old_castling_rights
    u['ep_square'] = old_ep_square
    u['halfmove_clock'] = old_halfmove_clock
    u['zobrist_key'] = old_zobrist_key
    u['pawn_key'] = old_pawn_key
    u['minor_key'] = old_minor_key
    u['np_white_key'] = old_np_white_key
    u['np_black_key'] = old_np_black_key
    u['psqt_score'] = old_psqt_score
    unmake_move_undo(piece_bbs, occupancy_bbs, game_state, move, buf, 0)


@numba.jit(numba.void(game_state_signature), nopython=True, cache=True, boundscheck=False, fastmath=True)
def make_null_move(game_state: np.ndarray):
    """Execute null move in-place (toggle side, clear EP, preserve halfmove clock)."""
    side_to_move = game_state[0]
    en_passant_square = game_state[2]
    zobrist_key = game_state[4]

    new_key = zobrist_key ^ SIDE_TO_MOVE_KEY
    if en_passant_square != 64:
        new_key ^= EN_PASSANT_FILE_KEYS[en_passant_square % 8]

    game_state[0] = 1 - side_to_move
    game_state[2] = 64
    game_state[4] = new_key
