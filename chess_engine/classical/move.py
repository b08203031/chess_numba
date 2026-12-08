"""16-bit move encoding/decoding helpers and UCI conversion."""
import numpy as np
import numba

FROM_SQUARE_MASK = np.uint16(0x003F)
TO_SQUARE_MASK = np.uint16(0x0FC0)
PROMOTION_PIECE_MASK = np.uint16(0x3000)
SPECIAL_MOVE_MASK = np.uint16(0xC000)

TO_SQUARE_SHIFT = 6
PROMOTION_PIECE_SHIFT = 12
SPECIAL_MOVE_SHIFT = 14

SPECIAL_MOVE_FLAG_NORMAL = np.uint16(0)
SPECIAL_MOVE_FLAG_PROMOTION = np.uint16(1)
SPECIAL_MOVE_FLAG_EN_PASSANT = np.uint16(2)
SPECIAL_MOVE_FLAG_CASTLING = np.uint16(3)

PROMO_KNIGHT, PROMO_BISHOP, PROMO_ROOK, PROMO_QUEEN = 0, 1, 2, 3


@numba.jit(nopython=True, cache=True, inline='always')
def encode_move(from_square: int, to_square: int, promotion_piece: int, special_flag: int) -> np.uint16:
    """Encode (from, to, promotion, special_flag) into a 16-bit uint16 move."""
    return (
        np.uint16(from_square)
        | np.uint16(to_square << TO_SQUARE_SHIFT)
        | np.uint16(promotion_piece << PROMOTION_PIECE_SHIFT)
        | np.uint16(special_flag << SPECIAL_MOVE_SHIFT)
    )


@numba.jit(nopython=True, cache=True, inline='always')
def get_from_square(move: np.uint16) -> int:
    """Return origin square (0-63) from an encoded move."""
    return int(move & FROM_SQUARE_MASK)


@numba.jit(nopython=True, cache=True, inline='always')
def get_to_square(move: np.uint16) -> int:
    """Return destination square (0-63) from an encoded move."""
    return int((move & TO_SQUARE_MASK) >> TO_SQUARE_SHIFT)


@numba.jit(nopython=True, cache=True, inline='always')
def get_promotion_piece(move: np.uint16) -> int:
    """Return promotion piece index (0-3: N/B/R/Q) from an encoded move."""
    return int((move & PROMOTION_PIECE_MASK) >> PROMOTION_PIECE_SHIFT)


@numba.jit(nopython=True, cache=True, inline='always')
def get_special_move_flag(move: np.uint16) -> int:
    """Return special move flag (0-3) from an encoded move."""
    return int((move & SPECIAL_MOVE_MASK) >> SPECIAL_MOVE_SHIFT)


def move_to_uci(move: np.uint16) -> str:
    """Convert an encoded move to its UCI string (or '0000' for NO_MOVE)."""
    from .core import SQUARE_TO_ALGEBRAIC

    if int(move) == 0:
        return "0000"
    uci = SQUARE_TO_ALGEBRAIC[get_from_square(move)] + SQUARE_TO_ALGEBRAIC[get_to_square(move)]
    if get_special_move_flag(move) == SPECIAL_MOVE_FLAG_PROMOTION:
        uci += "nbrq"[get_promotion_piece(move)]
    return uci
