"""ASCII board printer, move-list comparison, and UCI info logging."""
import sys
import numpy as np

PIECE_CHARS = ['P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k']


def print_board(piece_bbs, name: str = "Board State"):
    """Print an ASCII diagram of the board for debugging."""
    print(f"\n--- {name} ---\n   a b c d e f g h\n  +-----------------+")
    board_repr = ['.'] * 64
    for piece_idx, bb in enumerate(piece_bbs):
        while bb > 0:
            bb_int = int(bb)
            board_repr[(bb_int & -bb_int).bit_length() - 1] = PIECE_CHARS[piece_idx]
            bb &= bb - np.uint64(1)
    for rank in range(7, -1, -1):
        print(f"{rank + 1} | " + " ".join(board_repr[rank * 8 : rank * 8 + 8]) + " |")
    print("  +-----------------+")


def compare_move_lists(moves1, moves2, labels=("List 1", "List 2")):
    """Compare two move lists and print any differences."""
    set1, set2 = set(moves1), set(moves2)
    missing_from_2 = sorted(set1 - set2)
    extra_in_2 = sorted(set2 - set1)
    print(f"\n--- Comparing Move Lists: {labels[0]} vs {labels[1]} ---")
    if not missing_from_2 and not extra_in_2:
        print("✓ Lists match perfectly!")
        return
    if missing_from_2:
        print(f"✗ Moves in '{labels[0]}' but missing from '{labels[1]}':")
        for move in missing_from_2:
            print(f"  - {move}")
    if extra_in_2:
        print(f"✗ Moves in '{labels[1]}' but not in '{labels[0]}':")
        for move in extra_in_2:
            print(f"  - {move}")
    print("-------------------------------------------------")


def log_info(message):
    """Print debug info to stderr with a UCI 'info string' prefix."""
    print(f"info string {message}", file=sys.stderr, flush=True)
