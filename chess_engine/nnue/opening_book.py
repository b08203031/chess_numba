"""Polyglot binary opening book reader and move converter."""
import os
import sys
import numpy as np

from .move import (
    encode_move, SPECIAL_MOVE_FLAG_NORMAL, SPECIAL_MOVE_FLAG_PROMOTION,
    SPECIAL_MOVE_FLAG_EN_PASSANT, SPECIAL_MOVE_FLAG_CASTLING,
    PROMO_KNIGHT, PROMO_BISHOP, PROMO_ROOK, PROMO_QUEEN,
)

POLYGLOT_DTYPE = np.dtype([
    ('key', '>u8'),
    ('move', '>u2'),
    ('weight', '>u2'),
    ('learn', '>u4'),
])

# Polyglot encodes castling as king-takes-own-rook; map to engine king-destination encoding.
_POLYGLOT_CASTLING_MAP = {(4, 7): 6, (4, 0): 2, (60, 63): 62, (60, 56): 58}


class OpeningBook:
    """Reader and Zobrist lookup wrapper for sorted Polyglot .bin opening books."""

    def __init__(self, book_path):
        """Load Polyglot entries from book_path if it exists."""
        self.book = None
        if os.path.exists(book_path):
            try:
                self.book = np.fromfile(book_path, dtype=POLYGLOT_DTYPE)
            except IOError as e:
                print(f"info string Error opening or reading book file: {e}", file=sys.stderr)

    def lookup(self, zobrist_key, board_state):
        """Return all (engine_move, weight) entries matching zobrist_key."""
        if self.book is None:
            return []
        first_match_idx = np.searchsorted(self.book['key'], zobrist_key)
        moves = []
        for i in range(first_match_idx, len(self.book)):
            entry = self.book[i]
            if entry['key'] != zobrist_key:
                break
            moves.append((_convert_polyglot_move_to_engine_move(entry['move'], board_state), entry['weight']))
        return moves


def _piece_bit(board_state, piece_index, sq) -> bool:
    return bool((int(board_state[0][piece_index]) >> sq) & 1)


def _convert_polyglot_move_to_engine_move(poly_move: np.uint16, board_state) -> np.uint16:
    """Decode a 16-bit Polyglot move and infer castling/en-passant flags from board_state."""
    to_file = poly_move & 0b111
    to_rank = (poly_move >> 3) & 0b111
    from_file = (poly_move >> 6) & 0b111
    from_rank = (poly_move >> 9) & 0b111
    promo_poly = (poly_move >> 12) & 0b111

    from_sq = from_rank * 8 + from_file
    to_sq = to_rank * 8 + to_file
    promotion_piece = 0
    special_flag = SPECIAL_MOVE_FLAG_NORMAL

    if promo_poly > 0:
        special_flag = SPECIAL_MOVE_FLAG_PROMOTION
        promotion_piece = int(promo_poly) - 1  # Polyglot 1..4 -> PROMO_KNIGHT..PROMO_QUEEN
    elif board_state is not None:
        from_sq_i, to_sq_i = int(from_sq), int(to_sq)
        castle_to = _POLYGLOT_CASTLING_MAP.get((from_sq_i, to_sq_i))
        if castle_to is not None and (_piece_bit(board_state, 5, from_sq_i) or _piece_bit(board_state, 11, from_sq_i)):
            to_sq = castle_to
            special_flag = SPECIAL_MOVE_FLAG_CASTLING
        elif (
            (_piece_bit(board_state, 0, from_sq_i) or _piece_bit(board_state, 6, from_sq_i))
            and from_file != to_file
            and ((int(board_state[1][2]) >> to_sq_i) & 1) == 0
        ):
            special_flag = SPECIAL_MOVE_FLAG_EN_PASSANT

    return encode_move(int(from_sq), int(to_sq), promotion_piece, special_flag)
