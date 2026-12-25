"""Core Perft validation driver and square algebraic map."""
import numba
import numpy as np

from .board_operations import make_move_undo, unmake_move_undo
from .engine_types import undo_entry_dtype
from .move_generator import generate_legal_moves_buffer, generate_legal_moves

PERFT_RESULTS = {
    "startpos": {1: 20, 2: 400, 3: 8902, 4: 197281, 5: 4865609, 6: 119060324},
    "kiwipete": {1: 48, 2: 2039, 3: 97862, 4: 4085603, 5: 193690690, 6: 8031647685},
    "Position 3": {1: 14, 2: 191, 3: 2812, 4: 43238, 5: 674624, 6: 11030083, 7: 178633661},
    "Position 4": {1: 6, 2: 264, 3: 9467, 4: 422333, 5: 15833292, 6: 706045033},
    "Position 5": {1: 44, 2: 1486, 3: 62379, 4: 2103487, 5: 89941194, 6: 3048196529},
}
SQUARE_TO_ALGEBRAIC = {i: f"{chr(ord('a') + i % 8)}{i // 8 + 1}" for i in range(64)}


# Recursive perft test driver uses cache=False to avoid `.numba.unresolved$` warm-load aborts.
@numba.njit(cache=False, nogil=True, boundscheck=False, fastmath=True)
def _perft_jit_rec(piece_bbs, occupancy_bbs, game_state, depth: int, undo_stack, ply: int):
    """Recursive perft kernel using a preallocated UndoStack."""
    if depth == 0:
        return np.uint64(1)
    moves = np.zeros((1, 256), dtype=np.uint16)
    count = generate_legal_moves_buffer(piece_bbs, occupancy_bbs, game_state, moves, 0)
    if depth == 1:
        return np.uint64(count)
    nodes = np.uint64(0)
    for i in range(count):
        move = moves[0, i]
        make_move_undo(piece_bbs, occupancy_bbs, game_state, move, undo_stack, ply)
        nodes += _perft_jit_rec(piece_bbs, occupancy_bbs, game_state, depth - 1, undo_stack, ply + 1)
        unmake_move_undo(piece_bbs, occupancy_bbs, game_state, move, undo_stack, ply)
    return nodes


@numba.njit(cache=False, nogil=True, boundscheck=False, fastmath=True)
def _perft_jit(piece_bbs, occupancy_bbs, game_state, depth: int):
    """Entry wrapper allocating the perft UndoStack."""
    undo_stack = np.empty(64, dtype=undo_entry_dtype)
    return _perft_jit_rec(piece_bbs, occupancy_bbs, game_state, depth, undo_stack, 0)


def perft(piece_bbs, occupancy_bbs, game_state, depth: int):
    """Count leaf nodes at depth from the given position."""
    return _perft_jit(piece_bbs, occupancy_bbs, game_state, depth)


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def _perft_divide_jit(piece_bbs, occupancy_bbs, game_state, depth: int):
    """JIT perft divide returning (move, nodes) pairs for each root legal move."""
    if depth == 0:
        return np.zeros((0, 2), dtype=np.uint64)
    moves = np.zeros((1, 256), dtype=np.uint16)
    count = generate_legal_moves_buffer(piece_bbs, occupancy_bbs, game_state, moves, 0)
    undo_stack = np.empty(64, dtype=undo_entry_dtype)
    results = np.zeros((count, 2), dtype=np.uint64)
    for i in range(count):
        move = moves[0, i]
        make_move_undo(piece_bbs, occupancy_bbs, game_state, move, undo_stack, 0)
        nodes = _perft_jit_rec(piece_bbs, occupancy_bbs, game_state, depth - 1, undo_stack, 1)
        unmake_move_undo(piece_bbs, occupancy_bbs, game_state, move, undo_stack, 0)
        results[i, 0] = move
        results[i, 1] = nodes
    return results


def _jit_perft_divide(piece_bbs, occupancy_bbs, game_state, depth: int):
    """Python wrapper for JIT perft divide."""
    return _perft_divide_jit(piece_bbs, occupancy_bbs, game_state, depth)
