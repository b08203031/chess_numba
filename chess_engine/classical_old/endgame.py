"""Specialized endgame evaluators and scale factors aligned with Stockfish 11."""
import numba
import numpy as np
from chess_engine.classical_old.constants import (SCALE_FACTOR_NORMAL, SCALE_FACTOR_DRAW, EG_MATERIAL_VALUES, MG_MATERIAL_VALUES, VALUE_KNOWN_WIN, MATE_IN_MAX_PLY, DARK_SQUARES, LIGHT_SQUARES)
from chess_engine.classical_old.bitboard_utils import get_lsb_index, count_bits, FILE_MASKS, BB_SQUARES, _ld_file_mask
from chess_engine.classical_old.engine_types import (
    piece_bbs_signature, occupancy_bbs_signature, game_state_signature, _pb, _ob, _gs,
    array_data_ptr, njit_sig, register_shared_table, make_sym_loader_1d, make_direct_sym_caller,
    _ld_bb_sq, _ld_mg_mat, _ld_eg_mat,
)
from chess_engine.classical_old.move_generator import (
    get_bishop_attacks, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKS,
    _ld_king_att, _ld_knight_att, _ld_pawn_att, _call_is_sq_attacked_occ_sym,
)
from chess_engine.classical_old.pawns import (
    MANHATTAN_DISTANCE, CHEBYSHEV_DISTANCE, WHITE_PASSED_PAWN_MASKS, BLACK_PASSED_PAWN_MASKS,
    _ld_manhattan, _ld_cheb, _ld_w_passed_mask, _ld_b_passed_mask,
)

PUSH_TO_EDGES = np.array([100, 90, 80, 70, 70, 80, 90, 100, 90, 70, 60, 50, 50, 60, 70,  90, 80, 60, 40, 30, 30, 40, 60,  80, 70, 50, 30, 20, 20, 30, 50,  70, 70, 50, 30, 20, 20, 30, 50,  70, 80, 60, 40, 30, 30, 40, 60,  80, 90, 70, 60, 50, 50, 60, 70,  90, 100, 90, 80, 70, 70, 80, 90, 100,], dtype=np.int32)
PUSH_CLOSE = np.array([0, 0, 100, 80, 60, 40, 20, 10], dtype=np.int32)
PUSH_AWAY = np.array([0, 5, 20, 40, 60, 80, 90, 100], dtype=np.int32)
PUSH_TO_CORNERS = np.array([
    6400, 6080, 5760, 5440, 5120, 4800, 4480, 4160,
    6080, 5760, 5440, 5120, 4800, 4480, 4160, 4480,
    5760, 5440, 4960, 4480, 4480, 4000, 4480, 4800,
    5440, 5120, 4480, 3840, 3520, 4480, 4800, 5120,
    5120, 4800, 4480, 3520, 3840, 4480, 5120, 5440,
    4800, 4480, 4000, 4480, 4480, 4960, 5440, 5760,
    4480, 4160, 4480, 4800, 5120, 5440, 5760, 6080,
    4160, 4480, 4800, 5120, 5440, 5760, 6080, 6400,
], dtype=np.int32)

ACFH_FILES = np.uint64(0xA5A5A5A5A5A5A5A5)
_KRPPKRP_SCALE = np.array([0, 9, 10, 14, 21, 44, 0, 0], dtype=np.int32)
_KPK_MAX_INDEX = 2 * 24 * 64 * 64
_INVALID, _UNKNOWN, _DRAW, _WIN = 0, 1, 2, 4


@numba.njit(cache=True, inline='always')
def _kpk_index(us, bksq, wksq, psq):
    return (np.int64(wksq) | (np.int64(bksq) << np.int64(6)) | (np.int64(us) << np.int64(12)) | ((np.int64(psq) & np.int64(7)) << np.int64(13)) | ((np.int64(6) - (np.int64(psq) // np.int64(8))) << np.int64(15)))


@numba.njit(cache=True, inline='always')
def _kpk_white_pawn_attacks(psq):
    bb = np.uint64(0)
    f, r = np.int64(psq) & np.int64(7), np.int64(psq) // np.int64(8)
    if r < 7:
        if f > 0:
            bb |= np.uint64(1) << np.uint64((r + 1) * 8 + (f - 1))
        if f < 7:
            bb |= np.uint64(1) << np.uint64((r + 1) * 8 + (f + 1))
    return bb


@numba.njit(numba.uint32[::1](numba.uint64[::1]), cache=True, boundscheck=False, fastmath=True)
def _build_kpk_bitbase_jit(king_att):
    """Retrograde generation of KPK win bitbase (SF11-compatible, JIT-cached)."""
    db = np.empty(_KPK_MAX_INDEX, dtype=np.uint8)
    db[:] = _UNKNOWN
    for idx in range(_KPK_MAX_INDEX):
        wksq, bksq, us = idx & 0x3F, (idx >> 6) & 0x3F, (idx >> 12) & 1
        pfile, prank = (idx >> 13) & 3, 6 - ((idx >> 15) & 7)
        if prank < 1 or prank > 6:
            db[idx] = _INVALID
            continue
        psq = prank * 8 + pfile
        if ((abs((wksq // 8) - (bksq // 8)) <= 1 and abs((wksq & 7) - (bksq & 7)) <= 1) or wksq == psq or bksq == psq or (us == 0 and (_kpk_white_pawn_attacks(psq) & (np.uint64(1) << np.uint64(bksq))) != np.uint64(0))):
            db[idx] = _INVALID
            continue
        if us == 0 and prank == 6:
            promo = psq + 8
            if wksq != promo and (abs((bksq // 8) - (promo // 8)) > 1 or abs((bksq & 7) - (promo & 7)) > 1 or (king_att[wksq] & (np.uint64(1) << np.uint64(promo))) != np.uint64(0)):
                db[idx] = _WIN
        elif us == 1:
            safe = king_att[bksq] & ~(king_att[wksq] | _kpk_white_pawn_attacks(psq))
            psq_bit = np.uint64(1) << np.uint64(psq)
            if safe == np.uint64(0) or ((king_att[bksq] & psq_bit) != np.uint64(0) and (king_att[wksq] & psq_bit) == np.uint64(0)):
                db[idx] = _DRAW

    changed = True
    while changed:
        changed = False
        for idx in range(_KPK_MAX_INDEX):
            if db[idx] != _UNKNOWN: continue
            wksq, bksq, us = idx & 0x3F, (idx >> 6) & 0x3F, (idx >> 12) & 1
            prank = 6 - ((idx >> 15) & 7)
            psq = prank * 8 + ((idx >> 13) & 3)
            r = np.int64(_INVALID)
            if us == 0:
                good, bad = np.int64(_WIN), np.int64(_DRAW)
                b = king_att[wksq]
                while b != np.uint64(0):
                    r |= np.int64(db[_kpk_index(1, bksq, get_lsb_index(b), psq)])
                    b &= b - np.uint64(1)
                if prank < 6:
                    r |= np.int64(db[_kpk_index(1, bksq, wksq, psq + 8)])
                if prank == 1 and (psq + 8) != wksq and (psq + 8) != bksq:
                    r |= np.int64(db[_kpk_index(1, bksq, wksq, psq + 16)])
            else:
                good, bad = np.int64(_DRAW), np.int64(_WIN)
                b = king_att[bksq]
                while b != np.uint64(0):
                    r |= np.int64(db[_kpk_index(0, get_lsb_index(b), wksq, psq)])
                    b &= b - np.uint64(1)
            if (r & good) != 0:
                db[idx] = np.uint8(good)
                changed = True
            elif (r & _UNKNOWN) == 0:
                db[idx] = np.uint8(bad)
                changed = True

    bitbase = np.zeros(_KPK_MAX_INDEX // 32, dtype=np.uint32)
    for idx in range(_KPK_MAX_INDEX):
        if db[idx] == _WIN:
            bitbase[idx >> 5] |= np.uint32(1) << np.uint32(idx & 31)
    return bitbase


def _build_kpk_bitbase():
    return _build_kpk_bitbase_jit(KING_ATTACKS)


KPK_BITBASE = _build_kpk_bitbase_jit(KING_ATTACKS)

register_shared_table("chess_old_push_to_edges", PUSH_TO_EDGES)
register_shared_table("chess_old_push_close", PUSH_CLOSE)
register_shared_table("chess_old_push_away", PUSH_AWAY)
register_shared_table("chess_old_push_to_corners", PUSH_TO_CORNERS)
register_shared_table("chess_old_krppkrp_scale", _KRPPKRP_SCALE)
register_shared_table("chess_old_kpk_bitbase", KPK_BITBASE)

_ld_push_edges = make_sym_loader_1d("chess_old_push_to_edges", numba.int32)
_ld_push_close = make_sym_loader_1d("chess_old_push_close", numba.int32)
_ld_push_away = make_sym_loader_1d("chess_old_push_away", numba.int32)
_ld_push_corners = make_sym_loader_1d("chess_old_push_to_corners", numba.int32)
_ld_krppkrp = make_sym_loader_1d("chess_old_krppkrp_scale", numba.int32)
_ld_kpk_bit = make_sym_loader_1d("chess_old_kpk_bitbase", numba.uint32)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def kpk_bitbase_probe(wksq, psq, bksq, us):
    """Probe KPK bitbase for normalized squares (strong=White, pawn files A-D)."""
    idx = (np.int32(wksq) | (np.int32(bksq) << 6) | (np.int32(us) << 12) | ((np.int32(psq) & 7) << 13) | ((6 - (np.int32(psq) // 8)) << 15))
    return (_ld_kpk_bit(idx >> 5) & (np.uint32(1) << np.uint32(idx & 31))) != np.uint32(0)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def opposite_colors(sq1, sq2):
    return (((sq1 % 8) + (sq1 // 8)) & 1) != (((sq2 % 8) + (sq2 // 8)) & 1)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def normalize_square(sq, strong_side, p_sq):
    if (p_sq % 8) >= 4:
        sq ^= 7
    return (sq ^ 56) if strong_side == 1 else sq


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def relative_square(side, sq):
    """Flip rank if side is Black so side appears as White."""
    return sq ^ 56 if side == 1 else sq


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def mate_kbnk(strong_king_sq, weak_king_sq, bishop_sq, knight_sq, occ_all, weak_to_move):
    """KBN vs K evaluator with target-corner herding and weak-stm stalemate protection."""
    wk_bb = _ld_bb_sq(weak_king_sq)
    sk_bb = _ld_bb_sq(strong_king_sq)
    strong_attacks = (get_bishop_attacks(bishop_sq, occ_all ^ wk_bb) | _ld_knight_att(knight_sq) | _ld_king_att(strong_king_sq))
    weak_adj = _ld_king_att(weak_king_sq)
    safe_cnt = count_bits(weak_adj & ~strong_attacks & ~sk_bb)
    if weak_to_move and safe_cnt == 0:
        is_check = (strong_attacks & wk_bb) != np.uint64(0)
        return np.int32(MATE_IN_MAX_PLY - 1) if is_check else np.int32(0)

    is_opp = opposite_colors(bishop_sq, 0)
    idx = (weak_king_sq ^ 56) if is_opp else weak_king_sq
    c1, c2, w1, w2, opp_mask = (56, 7, 0, 63, DARK_SQUARES) if is_opp else (0, 63, 56, 7, LIGHT_SQUARES)

    score = (
        np.int32(VALUE_KNOWN_WIN)
        + _ld_push_close(_ld_cheb(strong_king_sq, weak_king_sq))
        + _ld_push_corners(idx)
        + np.int32((14 - min(_ld_manhattan(weak_king_sq, c1), _ld_manhattan(weak_king_sq, c2))) * 35)
        + np.int32(min(_ld_manhattan(weak_king_sq, w1), _ld_manhattan(weak_king_sq, w2)) * 25)
        + np.int32((8 - _ld_cheb(knight_sq, weak_king_sq)) * 20)
        + np.int32((8 - _ld_cheb(bishop_sq, weak_king_sq)) * 10)
        + np.int32((8 - safe_cnt) * 25)
        + np.int32(count_bits(weak_adj & opp_mask & (_ld_knight_att(knight_sq) | _ld_king_att(strong_king_sq))) * 20)
    )
    cap = np.int32(MATE_IN_MAX_PLY - 1)
    return score if score < cap else cap


_EVAL_KXK_ARGS = (numba.int64, numba.int64, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32)
_call_eval_kxk_sym = make_direct_sym_caller("chess_old_fn_eval_kxk", numba.int32, _EVAL_KXK_ARGS)


@njit_sig(numba.int32(*_EVAL_KXK_ARGS), fn_sym="chess_old_fn_eval_kxk", cache=True, boundscheck=False, fastmath=True, inline='never')
def _eval_kxk(strong_side, pb_ptr, side_to_move, pawn_eg, knight_eg, bishop_eg, rook_eg, queen_eg):
    """K + material vs lone king (SF11 Endgame<KXK>). Score from White's view."""
    piece_bbs = _pb(pb_ptr)
    s_off, w_off = (0, 6) if strong_side == 0 else (6, 0)
    wk_bb = piece_bbs[w_off + 5]
    wk = get_lsb_index(wk_bb)
    if side_to_move != strong_side:
        all_occ = np.uint64(0)
        for i in range(12):
            all_occ |= piece_bbs[i]
        occ_no_wk = all_occ ^ wk_bb
        has_flight = False
        adj = _ld_king_att(wk)
        while adj != np.uint64(0):
            if not _call_is_sq_attacked_occ_sym(pb_ptr, get_lsb_index(adj), occ_no_wk, strong_side):
                has_flight = True
                break
            adj &= adj - np.uint64(1)
        if not has_flight and not _call_is_sq_attacked_occ_sym(pb_ptr, wk, occ_no_wk, strong_side): return np.int32(0)

    sk = get_lsb_index(piece_bbs[s_off + 5])
    p, n, b, r, q = (count_bits(piece_bbs[s_off]), count_bits(piece_bbs[s_off + 1]), count_bits(piece_bbs[s_off + 2]), count_bits(piece_bbs[s_off + 3]), count_bits(piece_bbs[s_off + 4]))
    npm = n * knight_eg + b * bishop_eg + r * rook_eg + q * queen_eg
    result = np.int32(npm + p * pawn_eg + _ld_push_edges(wk) + _ld_push_close(_ld_cheb(sk, wk)))
    bishops = piece_bbs[s_off + 2]
    if q > 0 or r > 0 or (b > 0 and n > 0) or (((bishops & DARK_SQUARES) != 0) and ((bishops & LIGHT_SQUARES) != 0)):
        cap = np.int32(MATE_IN_MAX_PLY - 1)
        known = result + np.int32(VALUE_KNOWN_WIN)
        result = known if known < cap else cap
    return result if strong_side == 0 else -result


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_kpk(strong_side, piece_bbs, side_to_move, pawn_eg):
    """KP vs K via KPK bitbase (SF11). Score from White's view."""
    s_off, w_off = (0, 6) if strong_side == 0 else (6, 0)
    sk, wk, psq = get_lsb_index(piece_bbs[s_off + 5]), get_lsb_index(piece_bbs[w_off + 5]), get_lsb_index(piece_bbs[s_off])
    wksq = normalize_square(sk, strong_side, psq)
    bksq = normalize_square(wk, strong_side, psq)
    npsq = normalize_square(psq, strong_side, psq)
    if not kpk_bitbase_probe(wksq, npsq, bksq, np.int32(0) if strong_side == side_to_move else np.int32(1)): return np.int32(0)
    result = np.int32(VALUE_KNOWN_WIN) + pawn_eg + np.int32(npsq // 8)
    return result if strong_side == 0 else -result


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_krkp(strong_side, piece_bbs, side_to_move, rook_eg):
    """KR vs KP (SF11 Endgame<KRKP>). Score from White's view."""
    s_off, w_off = (0, 6) if strong_side == 0 else (6, 0)
    wksq = relative_square(strong_side, get_lsb_index(piece_bbs[s_off + 5]))
    bksq = relative_square(strong_side, get_lsb_index(piece_bbs[w_off + 5]))
    rsq = relative_square(strong_side, get_lsb_index(piece_bbs[s_off + 3]))
    psq = relative_square(strong_side, get_lsb_index(piece_bbs[w_off]))
    strong_stm = side_to_move == strong_side
    weak_stm = not strong_stm

    dist_wk_p, dist_bk_p, dist_bk_r = _ld_cheb(wksq, psq), _ld_cheb(bksq, psq), _ld_cheb(bksq, rsq)
    king_in_front = (wksq & 7) == (psq & 7) and (wksq // 8) < (psq // 8)
    if king_in_front or (dist_bk_p >= 3 + (1 if weak_stm else 0) and dist_bk_r >= 3):
        result = rook_eg - dist_wk_p
    elif (bksq // 8) <= 2 and dist_bk_p == 1 and (wksq // 8) >= 3 and dist_wk_p > 2 + (1 if strong_stm else 0):
        result = np.int32(80) - np.int32(8) * dist_wk_p
    else:
        psq_south = psq - 8 if psq >= 8 else psq
        result = np.int32(200) - np.int32(8) * (_ld_cheb(wksq, psq_south) - _ld_cheb(bksq, psq_south) - _ld_cheb(psq, psq & 7))
    return np.int32(result if strong_side == 0 else -result)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_kqkp(strong_side, piece_bbs, side_to_move, pawn_eg, queen_eg):
    """KQ vs KP (SF11 Endgame<KQKP>). Score from White's view."""
    s_off, w_off, weak_side = (0, 6, 1) if strong_side == 0 else (6, 0, 0)
    sk, wk, psq = get_lsb_index(piece_bbs[s_off + 5]), get_lsb_index(piece_bbs[w_off + 5]), get_lsb_index(piece_bbs[w_off])
    result = np.int32(_ld_push_close(_ld_cheb(sk, wk)))
    rel_rank = (psq // 8) if weak_side == 0 else (7 - (psq // 8))
    if not (rel_rank == 6 and _ld_cheb(wk, psq) == 1 and (_ld_bb_sq(psq) & ACFH_FILES) != np.uint64(0)):
        result += queen_eg - pawn_eg
    return result if strong_side == 0 else -result


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_krkb(strong_side, piece_bbs, side_to_move):
    """KR vs KB (SF11): PushToEdges on weak king."""
    weak_k = get_lsb_index(piece_bbs[11 if strong_side == 0 else 5])
    return np.int32(_ld_push_edges(weak_k) if strong_side == 0 else -_ld_push_edges(weak_k))


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_krkn(strong_side, piece_bbs, side_to_move):
    """KR vs KN (SF11): PushToEdges + PushAway(king, knight)."""
    w_off = 6 if strong_side == 0 else 0
    wk, wn = get_lsb_index(piece_bbs[w_off + 5]), get_lsb_index(piece_bbs[w_off + 1])
    res = np.int32(_ld_push_edges(wk) + _ld_push_away(_ld_cheb(wk, wn)))
    return res if strong_side == 0 else -res


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_kqkr(strong_side, piece_bbs, side_to_move, rook_eg, queen_eg):
    """KQ vs KR (SF11): Q-R + PushToEdges + PushClose."""
    s_off, w_off = (0, 6) if strong_side == 0 else (6, 0)
    sk, wk = get_lsb_index(piece_bbs[s_off + 5]), get_lsb_index(piece_bbs[w_off + 5])
    res = queen_eg - rook_eg + _ld_push_edges(wk) + _ld_push_close(_ld_cheb(sk, wk))
    return np.int32(res if strong_side == 0 else -res)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_knnkp(strong_side, piece_bbs, side_to_move, pawn_eg, knight_eg):
    """KNN vs KP (SF11): 2*N - P + PushToEdges."""
    weak_k = get_lsb_index(piece_bbs[11 if strong_side == 0 else 5])
    res = np.int32(2) * knight_eg - pawn_eg + _ld_push_edges(weak_k)
    return res if strong_side == 0 else -res


_SPECIAL_EG_RET = numba.types.Tuple([numba.boolean, numba.int32])
_SPECIAL_EG_ARGS = (numba.int64, numba.int64, numba.int64, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32)
_call_eval_special_eg_sym = make_direct_sym_caller("chess_old_fn_eval_special_eg", _SPECIAL_EG_RET, _SPECIAL_EG_ARGS)


@njit_sig(_SPECIAL_EG_RET(*_SPECIAL_EG_ARGS), fn_sym="chess_old_fn_eval_special_eg", cache=True, boundscheck=False, fastmath=True, inline='never')
def evaluate_special_endgame_with_material_ptr(pb_ptr, ob_ptr, gs_ptr, phase, pawn_mg, knight_mg, bishop_mg, rook_mg, queen_mg, pawn_eg, knight_eg, bishop_eg, rook_eg, queen_eg):
    """Zero-NRT SF11 specialized endgames operating on raw int64 pointers."""
    piece_bbs, occupancy_bbs, game_state = _pb(pb_ptr), _ob(ob_ptr), _gs(gs_ptr)
    w_nk = piece_bbs[0] | piece_bbs[1] | piece_bbs[2] | piece_bbs[3] | piece_bbs[4]
    b_nk = piece_bbs[6] | piece_bbs[7] | piece_bbs[8] | piece_bbs[9] | piece_bbs[10]
    if (w_nk & (w_nk - np.uint64(1))) != np.uint64(0) and (b_nk & (b_nk - np.uint64(1))) != np.uint64(0): return False, np.int32(0)

    wp, wn, wb, wr, wq = (count_bits(piece_bbs[0]), count_bits(piece_bbs[1]), count_bits(piece_bbs[2]), count_bits(piece_bbs[3]), count_bits(piece_bbs[4]))
    bp, bn, bb, br, bq = (count_bits(piece_bbs[6]), count_bits(piece_bbs[7]), count_bits(piece_bbs[8]), count_bits(piece_bbs[9]), count_bits(piece_bbs[10]))
    w_npm = wn * knight_mg + wb * bishop_mg + wr * rook_mg + wq * queen_mg
    b_npm = bn * knight_mg + bb * bishop_mg + br * rook_mg + bq * queen_mg
    wk_sq, bk_sq = get_lsb_index(piece_bbs[5]), get_lsb_index(piece_bbs[11])
    side_to_move = np.int32(game_state[0])

    if wp == 0 and bp == 0:
        if (wn == 2 and wb == wr == wq == bn == bb == br == bq == 0) or (bn == 2 and bb == br == bq == wn == wb == wr == wq == 0):
            return True, np.int32(0)
        if wn == 1 and wb == 1 and wr == wq == bn == bb == br == bq == 0:
            return True, np.int32(mate_kbnk(wk_sq, bk_sq, get_lsb_index(piece_bbs[2]), get_lsb_index(piece_bbs[1]), occupancy_bbs[2], side_to_move == 1))
        if bn == 1 and bb == 1 and br == bq == wn == wb == wr == wq == 0:
            return True, np.int32(-mate_kbnk(bk_sq, wk_sq, get_lsb_index(piece_bbs[8]), get_lsb_index(piece_bbs[7]), occupancy_bbs[2], side_to_move == 0))

    if w_npm == 0 and b_npm == 0:
        if wp == 1 and bp == 0: return True, _eval_kpk(0, piece_bbs, side_to_move, pawn_eg)
        if bp == 1 and wp == 0: return True, _eval_kpk(1, piece_bbs, side_to_move, pawn_eg)

    for strong, a_p, a_n, a_b, a_r, a_q, b_p, b_n, b_b, b_r, b_q in ((0, wp, wn, wb, wr, wq, bp, bn, bb, br, bq), (1, bp, bn, bb, br, bq, wp, wn, wb, wr, wq)):
        if a_p == 0 and a_n == 0 and a_b == 0 and a_r == 1 and a_q == 0 and b_q == 0 and b_r == 0:
            if b_n == 0 and b_b == 0 and b_p == 1: return True, _eval_krkp(strong, piece_bbs, side_to_move, rook_eg)
            if b_p == 0 and b_n == 0 and b_b == 1: return True, _eval_krkb(strong, piece_bbs, side_to_move)
            if b_p == 0 and b_b == 0 and b_n == 1: return True, _eval_krkn(strong, piece_bbs, side_to_move)
        if a_p == 0 and a_n == 0 and a_b == 0 and a_r == 0 and a_q == 1 and b_q == 0 and b_n == 0 and b_b == 0:
            if b_r == 0 and b_p == 1: return True, _eval_kqkp(strong, piece_bbs, side_to_move, pawn_eg, queen_eg)
            if b_r == 1 and b_p == 0: return True, _eval_kqkr(strong, piece_bbs, side_to_move, rook_eg, queen_eg)
        if a_p == 0 and a_n == 2 and a_b == 0 and a_r == 0 and a_q == 0 and b_n == b_b == b_r == b_q == 0 and b_p == 1:
            return True, _eval_knnkp(strong, piece_bbs, side_to_move, pawn_eg, knight_eg)

    if b_npm == 0 and bp == 0 and w_npm >= rook_mg:
        return True, _call_eval_kxk_sym(0, pb_ptr, side_to_move, pawn_eg, knight_eg, bishop_eg, rook_eg, queen_eg)
    if w_npm == 0 and wp == 0 and b_npm >= rook_mg:
        return True, _call_eval_kxk_sym(1, pb_ptr, side_to_move, pawn_eg, knight_eg, bishop_eg, rook_eg, queen_eg)
    return False, np.int32(0)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def evaluate_special_endgame_with_material(piece_bbs, occupancy_bbs, game_state, phase, pawn_mg, knight_mg, bishop_mg, rook_mg, queen_mg, pawn_eg, knight_eg, bishop_eg, rook_eg, queen_eg):
    """Evaluate SF11 specialized endgames (KNNK, KBNK, KPK, KRKP, KRKB, KRKN, KQKP, KQKR, KNNKP, KXK)."""
    return _call_eval_special_eg_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), phase, pawn_mg, knight_mg, bishop_mg, rook_mg, queen_mg, pawn_eg, knight_eg, bishop_eg, rook_eg, queen_eg)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def evaluate_special_endgame(piece_bbs, occupancy_bbs, game_state, phase):
    """Production wrapper using the active constants material scale."""
    return evaluate_special_endgame_with_material(piece_bbs, occupancy_bbs, game_state, phase, _ld_mg_mat(0), _ld_mg_mat(1), _ld_mg_mat(2), _ld_mg_mat(3), _ld_mg_mat(4), _ld_eg_mat(0), _ld_eg_mat(1), _ld_eg_mat(2), _ld_eg_mat(3), _ld_eg_mat(4))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def is_pawn_passed_on_the_fly(sq, side, enemy_pawns_bb):
    return ((_ld_w_passed_mask(sq) if side == 0 else _ld_b_passed_mask(sq)) & enemy_pawns_bb) == np.uint64(0)


_SPEC_SF_ARGS = (numba.int64, numba.int64, numba.int32, numba.int64, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int64, numba.int64)
_call_specialized_sf_sym = make_direct_sym_caller("chess_old_fn_specialized_sf", numba.int32, _SPEC_SF_ARGS)


@njit_sig(numba.int32(*_SPEC_SF_ARGS), fn_sym="chess_old_fn_specialized_sf", cache=True, boundscheck=False, fastmath=True, inline='never')
def _get_specialized_scale_factor(pb_ptr, ob_ptr, side_to_move, strong_side, wp, wn, wb, wr, wq, bp, bn, bb, br, bq, w_minor_major, b_minor_major, wk_sq, bk_sq):
    piece_bbs, occupancy_bbs = _pb(pb_ptr), _ob(ob_ptr)
    weak_side = 1 - strong_side
    if strong_side == 0:
        s_off, w_off, sk_sq, ek_sq = 0, 6, wk_sq, bk_sq
        sp, sn, sb, sr, s_q, s_mm = wp, wn, wb, wr, wq, w_minor_major
        ep, en, eb, er, w_mm = bp, bn, bb, br, b_minor_major
    else:
        s_off, w_off, sk_sq, ek_sq = 6, 0, bk_sq, wk_sq
        sp, sn, sb, sr, s_q, s_mm = bp, bn, bb, br, bq, b_minor_major
        ep, en, eb, er, w_mm = wp, wn, wb, wr, w_minor_major

    sp_bb, ep_bb = piece_bbs[s_off], piece_bbs[w_off]
    rel_sk_sq, rel_ek_sq = relative_square(strong_side, sk_sq), relative_square(strong_side, ek_sq)

    if s_mm == 1 and sb == 1 and w_mm == 0 and sp > 0:  # KBPsK
        sb_sq = get_lsb_index(piece_bbs[s_off + 2])
        rel_sb_sq = relative_square(strong_side, sb_sq)
        sb_color = ((rel_sb_sq % 8) + (rel_sb_sq // 8)) & 1
        all_on_a = (sp_bb & ~_ld_file_mask(0)) == np.uint64(0)
        all_on_h = (sp_bb & ~_ld_file_mask(7)) == np.uint64(0)
        wrong_corner = 56 if (all_on_a and sb_color == 0) else (63 if (all_on_h and sb_color == 1) else -1)
        if wrong_corner != -1:
            if _ld_cheb(rel_ek_sq, wrong_corner) <= 1: return SCALE_FACTOR_DRAW
            if ep == 0:
                p_temp, front_sp_rank = sp_bb, -1
                while p_temp != np.uint64(0):
                    front_sp_rank = max(front_sp_rank, relative_square(strong_side, get_lsb_index(p_temp)) // 8)
                    p_temp &= np.uint64(p_temp - 1)
                steps_to_6 = 3 if front_sp_rank == 1 else (5 - front_sp_rank)
                weak_tempo = 1 if side_to_move == weak_side else 0
                dist_weak = _ld_cheb(rel_ek_sq, wrong_corner) - weak_tempo
                dist_strong = _ld_cheb(rel_sk_sq, wrong_corner) - (1 - weak_tempo)
                weak_file_ok = (rel_ek_sq % 8 <= 1) if wrong_corner == 56 else (rel_ek_sq % 8 >= 6)
                if not (weak_file_ok and rel_ek_sq // 8 <= front_sp_rank) and dist_weak <= steps_to_6 and dist_weak < dist_strong - 1:
                    return SCALE_FACTOR_DRAW

        all_pawns = sp_bb | ep_bb
        if ((all_pawns & ~_ld_file_mask(1)) == np.uint64(0) or (all_pawns & ~_ld_file_mask(6)) == np.uint64(0)) and ep >= 1:
            p_temp, front_rank, front_sq = ep_bb, -1, 0
            while p_temp != np.uint64(0):
                sq = get_lsb_index(p_temp)
                r_rk = relative_square(strong_side, sq) // 8
                if r_rk > front_rank:
                    front_rank, front_sq = r_rk, sq
                p_temp &= np.uint64(p_temp - 1)
            if front_rank == 6:
                block_sq = front_sq - 8 if strong_side == 0 else front_sq + 8
                if (sp_bb & (np.uint64(1) << np.uint64(block_sq))) != np.uint64(0) and (opposite_colors(sb_sq, front_sq) or sp == 1):
                    if rel_ek_sq // 8 >= 6 and _ld_cheb(front_sq, ek_sq) <= 2 and _ld_cheb(front_sq, ek_sq) <= _ld_cheb(front_sq, sk_sq):
                        return SCALE_FACTOR_DRAW

    if s_mm == 1 and sb == 1 and sp == 1 and w_mm == 1 and eb == 1 and ep == 0:  # KBPKB
        sb_sq, eb_sq = get_lsb_index(piece_bbs[s_off + 2]), get_lsb_index(piece_bbs[w_off + 2])
        rel_p_sq = relative_square(strong_side, get_lsb_index(sp_bb))
        if rel_ek_sq % 8 == rel_p_sq % 8 and rel_p_sq // 8 < rel_ek_sq // 8 and (opposite_colors(ek_sq, sb_sq) or rel_ek_sq // 8 <= 5):
            return SCALE_FACTOR_DRAW
        if opposite_colors(sb_sq, eb_sq): return SCALE_FACTOR_DRAW

    if s_mm == 0 and sp >= 2 and w_mm == 0 and ep == 0:  # KPsK
        all_on_a = (sp_bb & ~_ld_file_mask(0)) == np.uint64(0)
        if all_on_a or (sp_bb & ~_ld_file_mask(7)) == np.uint64(0):
            if abs(rel_ek_sq % 8 - (0 if all_on_a else 7)) <= 1:
                p_temp, ok, ek_rk = sp_bb, True, rel_ek_sq // 8
                while p_temp:
                    if relative_square(strong_side, get_lsb_index(p_temp)) // 8 >= ek_rk:
                        ok = False
                        break
                    p_temp &= p_temp - np.uint64(1)
                if ok: return SCALE_FACTOR_DRAW

    if w_minor_major == 0 and b_minor_major == 0 and wp == 1 and bp == 1:  # KPKP
        psq = get_lsb_index(sp_bb)
        wksq, bksq, npsq = normalize_square(sk_sq, strong_side, psq), normalize_square(ek_sq, strong_side, psq), normalize_square(psq, strong_side, psq)
        us = np.int32(0) if int(side_to_move) == strong_side else np.int32(1)
        if (npsq // 8) >= 4 and (npsq % 8) != 0: return np.int32(-1)
        return np.int32(-1) if kpk_bitbase_probe(wksq, npsq, bksq, us) else SCALE_FACTOR_DRAW

    if s_mm == 1 and sn == 1 and sp == 1 and w_mm == 1 and eb == 1 and ep == 0:  # KNPKB
        p_sq, b_sq = get_lsb_index(sp_bb), get_lsb_index(piece_bbs[w_off + 2])
        p_file, p_rank = p_sq % 8, p_sq // 8
        fwd_mask = _ld_file_mask(p_file) & (~((np.uint64(1) << np.uint64((p_rank + 1) * 8)) - np.uint64(1)) if strong_side == 0 else ((np.uint64(1) << np.uint64(p_rank * 8)) - np.uint64(1)))
        if get_bishop_attacks(b_sq, occupancy_bbs[2]) & fwd_mask: return np.int32(_ld_cheb(ek_sq, p_sq))

    if s_mm == 1 and sb == 1 and sp == 2 and w_mm == 1 and eb == 1 and ep == 0:  # KBPPKB
        sb_sq, eb_sq = get_lsb_index(piece_bbs[s_off + 2]), get_lsb_index(piece_bbs[w_off + 2])
        if opposite_colors(sb_sq, eb_sq):
            p_temp = sp_bb
            psq1 = relative_square(strong_side, get_lsb_index(p_temp))
            p_temp &= p_temp - np.uint64(1)
            psq2 = relative_square(strong_side, get_lsb_index(p_temp))
            rblock1, rblock2 = (psq1 + 8, (psq2 % 8) + (psq1 // 8) * 8) if psq1 // 8 > psq2 // 8 else (psq2 + 8, (psq1 % 8) + (psq2 // 8) * 8)
            rel_eb_sq, file_dist = relative_square(strong_side, eb_sq), abs(psq1 % 8 - psq2 % 8)
            if file_dist == 0:
                if rel_ek_sq % 8 == rblock1 % 8 and rel_ek_sq // 8 >= rblock1 // 8 and opposite_colors(rel_ek_sq, sb_sq ^ (56 if strong_side == 1 else 0)):
                    return SCALE_FACTOR_DRAW
            elif file_dist == 1 and opposite_colors(ek_sq, sb_sq):
                eb_attacks = get_bishop_attacks(eb_sq, occupancy_bbs[2])
                block1_sq, block2_sq = relative_square(strong_side, rblock1), relative_square(strong_side, rblock2)
                if rel_ek_sq == rblock1 and (rel_eb_sq == rblock2 or (eb_attacks & (np.uint64(1) << np.uint64(block2_sq))) or abs(psq1 // 8 - psq2 // 8) >= 2):
                    return SCALE_FACTOR_DRAW
                if rel_ek_sq == rblock2 and (rel_eb_sq == rblock1 or (eb_attacks & (np.uint64(1) << np.uint64(block1_sq)))): return SCALE_FACTOR_DRAW

    if s_mm == 1 and sr == 1 and sp == 2 and w_mm == 1 and er == 1 and ep == 1:  # KRPPKRP
        p_temp = sp_bb
        psq1 = get_lsb_index(p_temp)
        p_temp &= p_temp - np.uint64(1)
        psq2 = get_lsb_index(p_temp)
        if not (is_pawn_passed_on_the_fly(psq1, strong_side, ep_bb) or is_pawn_passed_on_the_fly(psq2, strong_side, ep_bb)):
            r = max(relative_square(strong_side, psq1) // 8, relative_square(strong_side, psq2) // 8)
            if abs(ek_sq % 8 - psq1 % 8) <= 1 and abs(ek_sq % 8 - psq2 % 8) <= 1 and (rel_ek_sq // 8) > r and 0 < r < 6: return _ld_krppkrp(r)

    if s_mm == 1 and sb == 1 and sp == 1 and w_mm == 1 and en == 1 and ep == 0:  # KBPKN
        sb_sq, rel_p_sq = get_lsb_index(piece_bbs[s_off + 2]), relative_square(strong_side, get_lsb_index(sp_bb))
        if rel_ek_sq % 8 == rel_p_sq % 8 and rel_p_sq // 8 < rel_ek_sq // 8 and (opposite_colors(ek_sq, sb_sq) or rel_ek_sq // 8 <= 5):
            return SCALE_FACTOR_DRAW

    if s_mm == 1 and sn == 1 and sp == 1 and w_mm == 0 and ep == 0:  # KNPK
        sp_sq = get_lsb_index(sp_bb)
        if normalize_square(sp_sq, strong_side, sp_sq) == 48 and _ld_cheb(56, normalize_square(ek_sq, strong_side, sp_sq)) <= 1:
            return SCALE_FACTOR_DRAW

    if s_mm == 1 and sr == 1 and sp == 1 and w_mm == 1 and eb == 1 and ep == 0:  # KRPKB
        eb_orig, sp_orig = get_lsb_index(piece_bbs[w_off + 2]), get_lsb_index(sp_bb)
        if sp_orig % 8 == 0 or sp_orig % 8 == 7:
            wksq, ksq = normalize_square(sk_sq, strong_side, sp_orig), normalize_square(ek_sq, strong_side, sp_orig)
            bsq, psq = normalize_square(eb_orig, strong_side, sp_orig), normalize_square(sp_orig, strong_side, sp_orig)
            rk = psq // 8
            if rk == 4 and not opposite_colors(bsq, psq):
                d = _ld_cheb(psq + 24, ksq)
                return 24 if (d <= 2 and not (d == 0 and ksq == wksq + 16)) else 48
            if rk == 5 and _ld_cheb(psq + 16, ksq) <= 1 and abs(bsq // 8 - (psq + 8) // 8) == abs(bsq % 8 - (psq + 8) % 8) and abs(bsq % 8 - psq % 8) >= 2:
                return 8

    if s_mm == 1 and sr == 1 and sp == 1 and w_mm == 1 and er == 1 and ep == 0:  # KRPKR
        sp_orig = get_lsb_index(sp_bb)
        wksq, bksq = normalize_square(sk_sq, strong_side, sp_orig), normalize_square(ek_sq, strong_side, sp_orig)
        wrsq = normalize_square(get_lsb_index(piece_bbs[s_off + 3]), strong_side, sp_orig)
        wpsq = normalize_square(sp_orig, strong_side, sp_orig)
        brsq = normalize_square(get_lsb_index(piece_bbs[w_off + 3]), strong_side, sp_orig)
        f, r, qsq = wpsq % 8, wpsq // 8, (wpsq % 8) + 56
        tempo = 1 if side_to_move == strong_side else 0

        if r <= 4 and _ld_cheb(bksq, qsq) <= 1 and wksq <= 39 and (brsq // 8 == 5 or (r <= 2 and wrsq // 8 != 5)):
            return SCALE_FACTOR_DRAW
        if r == 5 and _ld_cheb(bksq, qsq) <= 1 and (wksq // 8) + tempo <= 5 and (brsq // 8 == 0 or (tempo == 0 and abs(brsq % 8 - f) >= 3)):
            return SCALE_FACTOR_DRAW
        if r >= 5 and bksq == qsq and brsq // 8 == 0 and (tempo == 0 or _ld_cheb(wksq, wpsq) >= 2): return SCALE_FACTOR_DRAW
        if wpsq == 48 and wrsq == 56 and (bksq == 55 or bksq == 54) and brsq % 8 == 0 and (brsq // 8 <= 2 or wksq % 8 >= 3 or wksq // 8 <= 4):
            return SCALE_FACTOR_DRAW
        if r <= 4 and bksq == wpsq + 8 and _ld_cheb(wksq, wpsq) - tempo >= 2 and _ld_cheb(wksq, brsq) - tempo >= 2:
            return SCALE_FACTOR_DRAW
        if r == 6 and f != 0 and wrsq % 8 == f and wrsq != qsq and _ld_cheb(wksq, qsq) < _ld_cheb(bksq, qsq) - 2 + tempo and _ld_cheb(wksq, qsq) < _ld_cheb(bksq, wrsq) + tempo:
            return max(0, 128 - 2 * _ld_cheb(wksq, qsq))
        if (
            f != 0 and wrsq % 8 == f and wrsq < wpsq
            and _ld_cheb(wksq, qsq) < _ld_cheb(bksq, qsq) - 2 + tempo
            and _ld_cheb(wksq, wpsq + 8) < _ld_cheb(bksq, wpsq + 8) - 2 + tempo
            and (_ld_cheb(bksq, wrsq) + tempo >= 3 or (_ld_cheb(wksq, qsq) < _ld_cheb(bksq, wrsq) + tempo and _ld_cheb(wksq, wpsq + 8) < _ld_cheb(bksq, wrsq) + tempo))
        ):
            return max(0, 128 - 8 * _ld_cheb(wpsq, qsq) - 2 * _ld_cheb(wksq, qsq))
        if r <= 3 and bksq > wpsq:
            if bksq % 8 == f: return 10
            if abs(bksq % 8 - f) == 1 and _ld_cheb(wksq, bksq) > 2: return max(0, 24 - 2 * _ld_cheb(wksq, bksq))

    if s_mm == 1 and s_q == 1 and sp == 0 and w_mm == 1 and er == 1 and ep >= 1:  # KQKRPs
        er_sq = get_lsb_index(piece_bbs[w_off + 3])
        if (rel_ek_sq // 8) >= 6 and (rel_sk_sq // 8) <= 4 and (relative_square(strong_side, er_sq) // 8) == 5:
            if (ep_bb & _ld_king_att(ek_sq) & _ld_pawn_att(weak_side, er_sq)) != np.uint64(0): return SCALE_FACTOR_DRAW

    return np.int32(-1)


_ENDGAME_SF_ARGS = (numba.int64, numba.int64, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int64, numba.int64)
_call_endgame_sf_sym = make_direct_sym_caller("chess_old_fn_endgame_sf", numba.int32, _ENDGAME_SF_ARGS)


@njit_sig(numba.int32(*_ENDGAME_SF_ARGS), fn_sym="chess_old_fn_endgame_sf", cache=True, boundscheck=False, fastmath=True, inline='never')
def _get_endgame_scale_factor_core(pb_ptr, ob_ptr, side_to_move, rule50, eg_score, wp, wn, wb, wr, wq, bp, bn, bb, br, bq, wk_sq, bk_sq):
    """Zero-NRT endgame scale factor (0..64) with 50-move rule decay."""
    piece_bbs = _pb(pb_ptr)
    w_mm, b_mm = wn + wb + wr + wq, bn + bb + br + bq
    strong_side = 0 if eg_score > 0 else 1
    pawn_cnt_strong = wp if strong_side == 0 else bp

    if w_mm <= 1 and b_mm <= 1:
        spec_sf = _call_specialized_sf_sym(pb_ptr, ob_ptr, side_to_move, strong_side, wp, wn, wb, wr, wq, bp, bn, bb, br, bq, w_mm, b_mm, wk_sq, bk_sq)
        if spec_sf >= 0: return spec_sf

    if pawn_cnt_strong == 0:
        npm_w = wn * 310 + wb * 340 + wr * 530 + wq * 950
        npm_b = bn * 310 + bb * 340 + br * 530 + bq * 950
        npm_strong = npm_w if strong_side == 0 else npm_b
        npm_weak = npm_b if strong_side == 0 else npm_w
        if npm_strong - npm_weak <= 340: return SCALE_FACTOR_DRAW if npm_strong < 530 else (4 if npm_weak <= 340 else 14)

    is_ocb = wb == 1 and bb == 1 and opposite_colors(get_lsb_index(piece_bbs[2]), get_lsb_index(piece_bbs[8]))
    sf = 22 if (is_ocb and wn == bn == wr == br == wq == bq == 0) else min(SCALE_FACTOR_NORMAL, 36 + (2 if is_ocb else 7) * pawn_cnt_strong)
    return max(0, sf - (int(rule50) - 12) // 4) if rule50 > 12 else sf


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def get_endgame_scale_factor_with_counts(piece_bbs, occupancy_bbs, game_state, phase, eg_score, wp, wn, wb, wr, wq, bp, bn, bb, br, bq, wk_sq, bk_sq):
    """Typed wrapper around `_get_endgame_scale_factor_core` for external callers (e.g. tuner)."""
    return _call_endgame_sf_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), np.int32(game_state[0]), np.int32(game_state[3]), np.int32(eg_score), np.int32(wp), np.int32(wn), np.int32(wb), np.int32(wr), np.int32(wq), np.int32(bp), np.int32(bn), np.int32(bb), np.int32(br), np.int32(bq), np.int64(wk_sq), np.int64(bk_sq))


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def get_endgame_scale_factor(piece_bbs, occupancy_bbs, game_state, phase, eg_score):
    """Wrapper extracting piece counts and king squares for endgame scaling."""
    return get_endgame_scale_factor_with_counts(
        piece_bbs, occupancy_bbs, game_state, phase, eg_score,
        count_bits(piece_bbs[0]), count_bits(piece_bbs[1]), count_bits(piece_bbs[2]), count_bits(piece_bbs[3]), count_bits(piece_bbs[4]),
        count_bits(piece_bbs[6]), count_bits(piece_bbs[7]), count_bits(piece_bbs[8]), count_bits(piece_bbs[9]), count_bits(piece_bbs[10]),
        get_lsb_index(piece_bbs[5]), get_lsb_index(piece_bbs[11]),
    )
