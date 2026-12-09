"""FEN parser producing bitboards, occupancies, and 18-uint64 game_state."""
import numpy as np
from chess_engine.classical_old.constants import PST_PACKED
from chess_engine.classical_old.zobrist import PIECE_SQUARE_KEYS, compute_initial_hash, get_lsb_index

PIECE_MAP = {c: i for i, c in enumerate("PNBRQKpnbrqk")}
WHITE, BLACK = 0, 1
CASTLING_MAP = {'K': 1, 'Q': 2, 'k': 4, 'q': 8}
SQUARE_MAP = {chr(ord('a') + f) + str(r + 1): r * 8 + f for r in range(8) for f in range(8)}
_CASTLING_REQ = ((1, 5, 4, 3, 7), (2, 5, 4, 3, 0), (4, 11, 60, 9, 63), (8, 11, 60, 9, 56))


def parse_fen(fen_string: str):
    """Parse a FEN string into (piece_bbs, occupancy_bbs, game_state)."""
    parts = fen_string.split()
    piece_bbs = np.zeros(12, dtype=np.uint64)
    rank, file = 7, 0
    for ch in parts[0]:
        if ch == '/':
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            piece_bbs[PIECE_MAP[ch]] |= np.uint64(1) << (rank * 8 + file)
            file += 1

    side_to_move = np.uint64(WHITE if parts[1] == 'w' else BLACK)
    raw_castle = 0
    if len(parts) > 2 and parts[2] != '-':
        for ch in parts[2]:
            raw_castle |= CASTLING_MAP.get(ch, 0)

    def _has_piece(p_idx, sq):
        return bool((int(piece_bbs[p_idx]) >> sq) & 1)

    castling_rights = np.uint64(sum(
        r for r, ki, ks, ri, rs in _CASTLING_REQ
        if (raw_castle & r) and _has_piece(ki, ks) and _has_piece(ri, rs)
    ))

    en_passant_square = np.uint64(64)
    if len(parts) > 3 and parts[3] != '-':
        ep_idx = SQUARE_MAP.get(parts[3], 64)
        if ep_idx != 64:
            occ_all = 0
            for bb in piece_bbs:
                occ_all |= int(bb)
            ep_rank, ep_file = ep_idx >> 3, ep_idx & 7
            exp_rank, step, pushed_p, cap_p = (5, -8, 6, 0) if side_to_move == WHITE else (2, 8, 0, 6)
            pawn_sq = ep_idx + step
            has_cap = (ep_file > 0 and _has_piece(cap_p, pawn_sq - 1)) or (ep_file < 7 and _has_piece(cap_p, pawn_sq + 1))
            if (
                ep_rank == exp_rank
                and _has_piece(pushed_p, pawn_sq)
                and not ((occ_all >> ep_idx) & 1)
                and not ((occ_all >> (ep_idx - step)) & 1)
                and has_cap
            ):
                en_passant_square = np.uint64(ep_idx)

    halfmove_clock = np.uint64(0)
    if len(parts) > 4:
        try:
            halfmove_clock = np.uint64(min(max(0, int(parts[4])), 255))
        except (ValueError, IndexError):
            pass

    w_occ = piece_bbs[0] | piece_bbs[1] | piece_bbs[2] | piece_bbs[3] | piece_bbs[4] | piece_bbs[5]
    b_occ = piece_bbs[6] | piece_bbs[7] | piece_bbs[8] | piece_bbs[9] | piece_bbs[10] | piece_bbs[11]
    occupancy_bbs = np.array([w_occ, b_occ, w_occ | b_occ], dtype=np.uint64)

    tmp_gs = np.array([side_to_move, castling_rights, en_passant_square, halfmove_clock, np.uint64(0)], dtype=np.uint64)
    zobrist_key = compute_initial_hash(piece_bbs, tmp_gs)

    pawn_key = minor_key = np_w_key = np_b_key = np.uint64(0)
    psqt_score = 0
    mailbox = np.full(64, -1, dtype=np.int8)
    for p_idx in range(12):
        pt, is_white = p_idx % 6, p_idx < 6
        bb = piece_bbs[p_idx]
        while bb:
            sq = int(get_lsb_index(bb))
            mailbox[sq] = p_idx
            key = PIECE_SQUARE_KEYS[p_idx, sq]
            psqt_score = (psqt_score + int(PST_PACKED[p_idx, sq])) & 0xFFFFFFFFFFFFFFFF
            if pt == 0:
                pawn_key ^= key
            else:
                if pt in (1, 2):
                    minor_key ^= key
                if is_white:
                    np_w_key ^= key
                else:
                    np_b_key ^= key
            bb &= bb - np.uint64(1)

    game_state = np.zeros(18, dtype=np.uint64)
    game_state[0:10] = (
        side_to_move, castling_rights, en_passant_square, halfmove_clock, zobrist_key,
        pawn_key, minor_key, np_w_key, np_b_key, np.uint64(psqt_score),
    )
    game_state[10:18].view(np.int8)[:] = mailbox

    assert (occupancy_bbs[0] | occupancy_bbs[1]) == occupancy_bbs[2], "FEN Parser Error: Occupancy mismatch."
    assert np.count_nonzero(occupancy_bbs[0] & occupancy_bbs[1]) == 0, "FEN Parser Error: Overlapping occupancy."
    return piece_bbs, occupancy_bbs, game_state
