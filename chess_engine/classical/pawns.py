# chess_engine/classical/pawns.py

import numba
import numpy as np

from chess_engine.classical.constants import *
from chess_engine.classical.bitboard_utils import get_lsb_index, get_msb_index, count_bits, FILE_MASKS
from chess_engine.classical.material import _trunc_div
from chess_engine.classical.move_generator import PAWN_ATTACKS
from chess_engine.classical.engine_types import (
    piece_bbs_signature, piece_counts_signature
)

CENTER_FILES = np.uint64(0x3C3C3C3C3C3C3C3C)  # Files C, D, E, F

# --- Pre-computed Manhattan Distance Table / 預計算曼哈頓距離表 ---
def _create_manhattan_distance_table():
    table = np.zeros((64, 64), dtype=np.int32)
    for sq1 in range(64):
        rank1, file1 = sq1 // 8, sq1 % 8
        for sq2 in range(64):
            rank2, file2 = sq2 // 8, sq2 % 8
            table[sq1, sq2] = abs(rank1 - rank2) + abs(file1 - file2)
    return table

MANHATTAN_DISTANCE = _create_manhattan_distance_table()

def _create_chebyshev_distance_table():
    table = np.zeros((64, 64), dtype=np.int32)
    for sq1 in range(64):
        rank1, file1 = sq1 // 8, sq1 % 8
        for sq2 in range(64):
            rank2, file2 = sq2 // 8, sq2 % 8
            table[sq1, sq2] = max(abs(rank1 - rank2), abs(file1 - file2))
    return table

CHEBYSHEV_DISTANCE = _create_chebyshev_distance_table()


# --- Pre-computed Masks for Pawn Structure Evaluation / 兵型評估的預計算掩碼 ---
ADJACENT_FILES_MASKS = np.array([
    FILE_MASKS[1],  # File A
    FILE_MASKS[0] | FILE_MASKS[2],  # File B
    FILE_MASKS[1] | FILE_MASKS[3],  # File C
    FILE_MASKS[2] | FILE_MASKS[4],  # File D
    FILE_MASKS[3] | FILE_MASKS[5],  # File E
    FILE_MASKS[4] | FILE_MASKS[6],  # File F
    FILE_MASKS[5] | FILE_MASKS[7],  # File G
    FILE_MASKS[6],  # File H
], dtype=np.uint64)

WHITE_FORWARD_RANKS = np.zeros(64, dtype=np.uint64)
BLACK_FORWARD_RANKS = np.zeros(64, dtype=np.uint64)

for sq in range(64):
    rank = sq // 8
    # White forward: ranks > rank
    mask = np.uint64(0)
    for r in range(rank + 1, 8):
        mask |= RANK_MASKS[r]
    WHITE_FORWARD_RANKS[sq] = mask

    # Black forward: ranks < rank
    mask = np.uint64(0)
    for r in range(0, rank):
        mask |= RANK_MASKS[r]
    BLACK_FORWARD_RANKS[sq] = mask


def _create_passed_pawn_masks():
    white_masks = np.zeros(64, dtype=np.uint64)
    black_masks = np.zeros(64, dtype=np.uint64)
    for sq in range(64):
        file_idx = sq % 8
        rank_idx = sq // 8
        
        path_mask = FILE_MASKS[file_idx] | ADJACENT_FILES_MASKS[file_idx]
        
        white_front_span = np.uint64(0)
        for r in range(rank_idx + 1, 8):
            white_front_span |= (path_mask & (np.uint64(0xFF) << np.uint64(r * 8)))
        white_masks[sq] = white_front_span

        black_front_span = np.uint64(0)
        for r in range(rank_idx - 1, -1, -1):
            black_front_span |= (path_mask & (np.uint64(0xFF) << np.uint64(r * 8)))
        black_masks[sq] = black_front_span
        
    return white_masks, black_masks

WHITE_PASSED_PAWN_MASKS, BLACK_PASSED_PAWN_MASKS = _create_passed_pawn_masks()

# Precompute forward file masks
WHITE_FORWARD_FILE_MASKS = np.zeros(64, dtype=np.uint64)
BLACK_FORWARD_FILE_MASKS = np.zeros(64, dtype=np.uint64)

for sq in range(64):
    file_idx = sq % 8
    WHITE_FORWARD_FILE_MASKS[sq] = WHITE_FORWARD_RANKS[sq] & FILE_MASKS[file_idx]
    BLACK_FORWARD_FILE_MASKS[sq] = BLACK_FORWARD_RANKS[sq] & FILE_MASKS[file_idx]


# --- Pre-computed Pawn Structure Masks ---
PHALANX_MASK = np.zeros(64, dtype=np.uint64)
WHITE_SUPPORT_MASK = np.zeros(64, dtype=np.uint64)
BLACK_SUPPORT_MASK = np.zeros(64, dtype=np.uint64)
WHITE_BACKWARD_TEST_MASK = np.zeros(64, dtype=np.uint64)
BLACK_BACKWARD_TEST_MASK = np.zeros(64, dtype=np.uint64)

for sq in range(64):
    file_idx = sq % 8
    rank = sq // 8
    
    # Phalanx
    PHALANX_MASK[sq] = ADJACENT_FILES_MASKS[file_idx] & RANK_MASKS[rank]
    
    # Support
    if rank > 0:
        WHITE_SUPPORT_MASK[sq] = ADJACENT_FILES_MASKS[file_idx] & RANK_MASKS[rank - 1]
    if rank < 7:
        BLACK_SUPPORT_MASK[sq] = ADJACENT_FILES_MASKS[file_idx] & RANK_MASKS[rank + 1]
        
    # Backward Test Masks
    if sq < 56:
        WHITE_BACKWARD_TEST_MASK[sq] = ADJACENT_FILES_MASKS[file_idx] & BLACK_FORWARD_RANKS[sq + 8]
    if sq >= 8:
        BLACK_BACKWARD_TEST_MASK[sq] = ADJACENT_FILES_MASKS[file_idx] & WHITE_FORWARD_RANKS[sq - 8]


# Runtime weight indices (must match tune_eval_match.eval_weights A3)
_EW_SHELTER_BASE_MG = 22
_EW_SHELTER_BASE_EG = 23
_EW_BLOCKED_STORM = 24
_EW_BLOCKED_STORM_EG = 25


@numba.njit(numba.int64(numba.int64), cache=True, inline="never")
def _p_i64(x):
    return np.int64(x)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def evaluate_shelter_aligned(piece_bbs, king_sq, color, ew):
    """
    評估國王前方的兵盾（Friendly Shelter）與敵兵風暴（Enemy Storm）。
    使用 for 循環，LLVM 會自動展開以提高效能與可讀性。
    """
    base_mg = ew[_EW_SHELTER_BASE_MG]
    base_eg = ew[_EW_SHELTER_BASE_EG]
    blocked_mg = ew[_EW_BLOCKED_STORM]
    blocked_eg = ew[_EW_BLOCKED_STORM_EG]

    mg_score = base_mg
    eg_score = base_eg
    king_rank = king_sq >> 3
    if color == 0:
        rank_mask = WHITE_FORWARD_RANKS[king_sq] | RANK_MASKS[king_rank]
    else:
        rank_mask = BLACK_FORWARD_RANKS[king_sq] | RANK_MASKS[king_rank]

    friendly_pawns = (piece_bbs[0] if color == 0 else piece_bbs[6]) & rank_mask
    enemy_pawns = (piece_bbs[6] if color == 0 else piece_bbs[0]) & rank_mask
    
    # 決定國王所在的中心直行 (B-G 線)
    king_file = king_sq & 7
    center_file = max(1, min(6, king_file))

    # 迴圈遍歷三個直線：center_file - 1, center_file, center_file + 1
    for f in range(center_file - 1, center_file + 2):
        file_mask = FILE_MASKS[f]
        
        our_pawns_on_file = friendly_pawns & file_mask
        our_rank = 0
        if our_pawns_on_file:
            pawn_sq = get_lsb_index(our_pawns_on_file) if color == 0 else get_msb_index(our_pawns_on_file)
            our_rank = (pawn_sq >> 3) if color == 0 else (7 - (pawn_sq >> 3))
            
        their_pawns_on_file = enemy_pawns & file_mask
        their_rank = 0
        if their_pawns_on_file:
            pawn_sq = get_lsb_index(their_pawns_on_file) if color == 0 else get_msb_index(their_pawns_on_file)
            their_rank = (pawn_sq >> 3) if color == 0 else (7 - (pawn_sq >> 3))
            
        d = f if f < 4 else 7 - f
        mg_score += SHELTER_STRENGTH[d, our_rank]
        
        if our_rank > 0 and our_rank == their_rank - 1:
            if their_rank == 2:
                mg_score += blocked_mg
                eg_score += blocked_eg
        else:
            mg_score += UNBLOCKED_STORM[d, their_rank]
            
    return mg_score, eg_score


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline="always")
def _evaluate_side_shield(piece_bbs, king_sq, color, cr_int, ks_flag, qs_flag, ks_sq, qs_sq, ew):
    """Evaluate king shelter across current king square and virtual castling targets."""
    mg_raw, eg_raw = evaluate_shelter_aligned(piece_bbs, _p_i64(king_sq), _p_i64(color), ew)
    if (cr_int & ks_flag) != 0:
        mg, eg = evaluate_shelter_aligned(piece_bbs, _p_i64(ks_sq), _p_i64(color), ew)
        if mg > mg_raw:
            mg_raw, eg_raw = mg, eg
    if (cr_int & qs_flag) != 0:
        mg, eg = evaluate_shelter_aligned(piece_bbs, _p_i64(qs_sq), _p_i64(color), ew)
        if mg > mg_raw:
            mg_raw, eg_raw = mg, eg
    return np.int32(mg_raw), np.int32(eg_raw)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _evaluate_side_pawns(friendly_pawns, enemy_pawns, enemy_double_attacks, is_white):
    """Evaluate pawn structure terms, passed-pawn mask, and attack span for one color."""
    mg_score = np.int32(0)
    eg_score = np.int32(0)
    passed = np.uint64(0)
    attacks_span = np.uint64(0)
    enemy_side = 1 if is_white else 0

    temp = friendly_pawns
    while temp:
        sq = get_lsb_index(temp)
        rank = sq >> 3
        relative_rank = rank if is_white else (7 - rank)
        file_idx = sq & 7
        mask_sq = BB_SQUARES[sq]
        fwd_sq = (sq + 8) if is_white else (sq - 8)
        back_sq = (sq - 8) if is_white else (sq + 8)

        lever = enemy_pawns & PAWN_ATTACKS[enemy_side, sq]
        lever_push = enemy_pawns & PAWN_ATTACKS[enemy_side, fwd_sq]
        blocked = enemy_pawns & BB_SQUARES[fwd_sq]

        phalanx = friendly_pawns & PHALANX_MASK[sq]
        support = friendly_pawns & (WHITE_SUPPORT_MASK[sq] if is_white else BLACK_SUPPORT_MASK[sq])
        doubled = (friendly_pawns & BB_SQUARES[back_sq]) != 0

        bwd_mask = WHITE_BACKWARD_TEST_MASK[sq] if is_white else BLACK_BACKWARD_TEST_MASK[sq]
        backward = not (friendly_pawns & bwd_mask) and (lever_push | blocked)

        if not backward and not blocked:
            fwd_ranks = WHITE_FORWARD_RANKS[sq] if is_white else BLACK_FORWARD_RANKS[sq]
            attacks_span |= fwd_ranks & ADJACENT_FILES_MASKS[file_idx]

        fwd_file = WHITE_FORWARD_FILE_MASKS[sq] if is_white else BLACK_FORWARD_FILE_MASKS[sq]
        opposed = (enemy_pawns & fwd_file) != 0

        passed_mask = WHITE_PASSED_PAWN_MASKS[sq] if is_white else BLACK_PASSED_PAWN_MASKS[sq]
        stoppers = enemy_pawns & passed_mask
        cond_a = (stoppers ^ lever) == 0
        cond_b = False
        if (stoppers ^ lever_push) == 0:
            cond_b = count_bits(phalanx) >= count_bits(lever_push)

        cond_c = False
        if stoppers == blocked and relative_rank >= 4:
            shifted_support = (support << np.uint64(8)) if is_white else (support >> np.uint64(8))
            if (shifted_support & ~(enemy_pawns | enemy_double_attacks)) != 0:
                cond_c = True

        if cond_a or cond_b or cond_c:
            passed |= mask_sq

        if support or phalanx:
            v_mg = CONNECTED_BONUS[relative_rank] * (2 + (1 if phalanx else 0) - (1 if opposed else 0)) + CONNECTED_SUPPORT_WEIGHT * count_bits(support)
            v_eg = CONNECTED_BONUS_EG[relative_rank] * (2 + (1 if phalanx else 0) - (1 if opposed else 0)) + CONNECTED_SUPPORT_WEIGHT_EG * count_bits(support)
            mg_score += v_mg
            eg_score += _trunc_div(v_eg * (relative_rank - 2), 4)
        elif not (friendly_pawns & ADJACENT_FILES_MASKS[file_idx]):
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


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def evaluate_pawn_structure(piece_bbs, castling_rights, ew):
    """
    評估雙方的兵型結構（通路兵、孤兵、重疊兵、後兵、連結兵、弱對決、開放線弱兵）。
    同時計算並返回兵盾與兵風暴評估分數（已併入國王安全）。

    Returns:
        tuple: (mg_score, eg_score,
                white_mg_shield, white_eg_shield, black_mg_shield, black_eg_shield,
                w_passed, b_passed,
                white_pawn_attacks_span, black_pawn_attacks_span) 從白方視角。
    """
    white_pawns = piece_bbs[0]
    black_pawns = piece_bbs[6]

    white_king_sq = get_lsb_index(piece_bbs[5])
    black_king_sq = get_lsb_index(piece_bbs[11])

    # Precompute base pawn attacks and double attacks
    white_pawn_attacks = ((white_pawns & NOT_A_FILE) << np.uint64(7)) | ((white_pawns & NOT_H_FILE) << np.uint64(9))
    black_pawn_attacks = ((black_pawns & NOT_H_FILE) >> np.uint64(7)) | ((black_pawns & NOT_A_FILE) >> np.uint64(9))
    white_double_attacks = ((white_pawns & NOT_A_FILE) << np.uint64(7)) & ((white_pawns & NOT_H_FILE) << np.uint64(9))
    black_double_attacks = ((black_pawns & NOT_A_FILE) >> np.uint64(9)) & ((black_pawns & NOT_H_FILE) >> np.uint64(7))

    w_mg, w_eg, w_passed, w_proj = _evaluate_side_pawns(
        white_pawns, black_pawns, black_double_attacks, True
    )
    b_mg, b_eg, b_passed, b_proj = _evaluate_side_pawns(
        black_pawns, white_pawns, white_double_attacks, False
    )

    mg_score = np.int32(w_mg - b_mg)
    eg_score = np.int32(w_eg - b_eg)
    white_pawn_attacks_span = white_pawn_attacks | w_proj
    black_pawn_attacks_span = black_pawn_attacks | b_proj

    cr_int = int(castling_rights)
    white_mg_shield, white_eg_shield = _evaluate_side_shield(
        piece_bbs, white_king_sq, 0, cr_int, 1, 2, 6, 2, ew
    )
    black_mg_shield, black_eg_shield = _evaluate_side_shield(
        piece_bbs, black_king_sq, 1, cr_int, 4, 8, 62, 58, ew
    )

    return (mg_score, eg_score,
            white_mg_shield, white_eg_shield, black_mg_shield, black_eg_shield,
            w_passed, b_passed,
            white_pawn_attacks_span, black_pawn_attacks_span)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def evaluate_pawn_structure_cached(piece_bbs, pawn_key, castling_rights, search_context):
    """
    Cached version of evaluate_pawn_structure using Pawn Hash Table.
    Reuses pawn structure on pawn_key hits and recomputes king shelter only
    for sides whose king square or castling rights changed.
    """
    idx = int(pawn_key & np.uint64(0x3FFFF))
    white_king_sq = get_lsb_index(piece_bbs[5])
    black_king_sq = get_lsb_index(piece_bbs[11])
    pt = search_context.pawn_table
    entry = pt[idx]

    if (
        entry['keys'] == pawn_key
        and entry['w_king_sq'] >= 0
        and entry['b_king_sq'] >= 0
    ):
        old_wk = int(entry['w_king_sq'])
        old_bk = int(entry['b_king_sq'])
        old_cr = int(entry['castling_rights'])
        cr_int = int(castling_rights)

        if old_wk == white_king_sq and old_bk == black_king_sq and old_cr == cr_int:
            return (
                entry['mg'],
                entry['eg'],
                np.int32(entry['w_shield_mg']),
                np.int32(entry['w_shield_eg']),
                np.int32(entry['b_shield_mg']),
                np.int32(entry['b_shield_eg']),
                entry['w_passed'],
                entry['b_passed'],
                entry['w_attacks_span'],
                entry['b_attacks_span'],
            )

        ew = search_context.eval_weights
        if old_wk == white_king_sq and (old_cr & 3) == (cr_int & 3):
            w_mg_sh = np.int32(entry['w_shield_mg'])
            w_eg_sh = np.int32(entry['w_shield_eg'])
        else:
            w_mg_sh, w_eg_sh = _evaluate_side_shield(
                piece_bbs, white_king_sq, 0, cr_int, 1, 2, 6, 2, ew
            )
            pt[idx]['w_king_sq'] = np.int8(white_king_sq)
            pt[idx]['w_shield_mg'] = np.int16(w_mg_sh)
            pt[idx]['w_shield_eg'] = np.int16(w_eg_sh)

        if old_bk == black_king_sq and (old_cr & 12) == (cr_int & 12):
            b_mg_sh = np.int32(entry['b_shield_mg'])
            b_eg_sh = np.int32(entry['b_shield_eg'])
        else:
            b_mg_sh, b_eg_sh = _evaluate_side_shield(
                piece_bbs, black_king_sq, 1, cr_int, 4, 8, 62, 58, ew
            )
            pt[idx]['b_king_sq'] = np.int8(black_king_sq)
            pt[idx]['b_shield_mg'] = np.int16(b_mg_sh)
            pt[idx]['b_shield_eg'] = np.int16(b_eg_sh)

        pt[idx]['castling_rights'] = castling_rights
        return (
            entry['mg'],
            entry['eg'],
            w_mg_sh,
            w_eg_sh,
            b_mg_sh,
            b_eg_sh,
            entry['w_passed'],
            entry['b_passed'],
            entry['w_attacks_span'],
            entry['b_attacks_span'],
        )

    ew = search_context.eval_weights
    res = evaluate_pawn_structure(piece_bbs, castling_rights, ew)

    # Store computed values in cache (write-always)
    pt[idx]['keys'] = pawn_key
    pt[idx]['w_king_sq'] = np.int8(white_king_sq)
    pt[idx]['b_king_sq'] = np.int8(black_king_sq)
    pt[idx]['castling_rights'] = castling_rights
    pt[idx]['mg'] = res[0]
    pt[idx]['eg'] = res[1]
    pt[idx]['w_shield_mg'] = np.int16(res[2])
    pt[idx]['w_shield_eg'] = np.int16(res[3])
    pt[idx]['b_shield_mg'] = np.int16(res[4])
    pt[idx]['b_shield_eg'] = np.int16(res[5])
    pt[idx]['w_passed'] = res[6]
    pt[idx]['b_passed'] = res[7]
    pt[idx]['w_attacks_span'] = res[8]
    pt[idx]['b_attacks_span'] = res[9]

    return res


@numba.njit(numba.types.UniTuple(numba.int32, 2)(piece_bbs_signature, piece_counts_signature), cache=True, boundscheck=False, fastmath=True)
def evaluate_piece_coordination(piece_bbs, piece_counts):
    """
    評估棋子協同性特徵（雙象、車在開放線）。
    
    Args:
        piece_bbs (np.ndarray): 12 個棋子的位元棋盤。
        piece_counts (np.ndarray): 12 個棋子的數量。
        
    Returns:
        tuple: (mg_score, eg_score) 從白方視角。
    """
    mg_score = np.int32(0)
    eg_score = np.int32(0)

    white_pawns = piece_bbs[0]
    white_rooks = piece_bbs[3]
    black_pawns = piece_bbs[6]
    black_rooks = piece_bbs[9]

    # --- 1. Dynamic Bishop Pair / 動態雙象優勢 (隨盤面兵數縮放) ---
    total_pawns = piece_counts[0] + piece_counts[6]
    openness = np.int32(16 - total_pawns)

    if piece_counts[2] >= 2:
        mg_score += BISHOP_PAIR_BONUS[0] + (openness * BISHOP_PAIR_PAWN_SCALE[0]) // np.int32(16)
        eg_score += BISHOP_PAIR_BONUS[1] + (openness * BISHOP_PAIR_PAWN_SCALE[1]) // np.int32(16)

    if piece_counts[8] >= 2:
        mg_score -= BISHOP_PAIR_BONUS[0] + (openness * BISHOP_PAIR_PAWN_SCALE[0]) // np.int32(16)
        eg_score -= BISHOP_PAIR_BONUS[1] + (openness * BISHOP_PAIR_PAWN_SCALE[1]) // np.int32(16)

    # --- 2. Rooks on Open and Semi-Open Files (SF11: per-rook, not per-file) ---
    wr_temp = white_rooks
    while wr_temp:
        sq = get_lsb_index(wr_temp)
        file_mask = FILE_MASKS[sq & 7]
        if (white_pawns & file_mask) == np.uint64(0):
            if (black_pawns & file_mask) == np.uint64(0):
                mg_score += ROOK_ON_OPEN_FILE_BONUS[0]
                eg_score += ROOK_ON_OPEN_FILE_BONUS[1]
            else:
                mg_score += ROOK_ON_SEMI_OPEN_FILE_BONUS[0]
                eg_score += ROOK_ON_SEMI_OPEN_FILE_BONUS[1]
        wr_temp &= wr_temp - np.uint64(1)

    br_temp = black_rooks
    while br_temp:
        sq = get_lsb_index(br_temp)
        file_mask = FILE_MASKS[sq & 7]
        if (black_pawns & file_mask) == np.uint64(0):
            if (white_pawns & file_mask) == np.uint64(0):
                mg_score -= ROOK_ON_OPEN_FILE_BONUS[0]
                eg_score -= ROOK_ON_OPEN_FILE_BONUS[1]
            else:
                mg_score -= ROOK_ON_SEMI_OPEN_FILE_BONUS[0]
                eg_score -= ROOK_ON_SEMI_OPEN_FILE_BONUS[1]
        br_temp &= br_temp - np.uint64(1)

    # Rook-on-7th standalone bonus removed (not in SF11 evaluate.cpp;
    # covered by PST / mobility / threats).

    return mg_score, eg_score
