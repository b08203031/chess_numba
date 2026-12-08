# chess_engine/classical/endgame.py
# Specialized endgame evaluators aligned with Stockfish 11:
# Value: KXK, KPK, KRKP, KQKP, KBNK, KNNK, KRKB, KRKN, KQKR, KNNKP
# plus scale-factor catalog for other fortresses.
import numba
import numpy as np
from chess_engine.classical.constants import (
    SCALE_FACTOR_NORMAL, SCALE_FACTOR_DRAW,
    EG_MATERIAL_VALUES, MG_MATERIAL_VALUES, VALUE_KNOWN_WIN, MATE_IN_MAX_PLY,
    DARK_SQUARES, LIGHT_SQUARES,
)
from chess_engine.classical.bitboard_utils import get_lsb_index, count_bits, FILE_MASKS, BB_SQUARES
from chess_engine.classical.engine_types import (
    piece_bbs_signature, occupancy_bbs_signature, game_state_signature,
)
from chess_engine.classical.move_generator import (
    get_bishop_attacks, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKS, is_square_attacked_with_occ,
)
from chess_engine.classical.pawns import (
    MANHATTAN_DISTANCE, CHEBYSHEV_DISTANCE,
    WHITE_PASSED_PAWN_MASKS, BLACK_PASSED_PAWN_MASKS,
)

# PushToEdges: 8x8 table pushing enemy king to edges
PUSH_TO_EDGES = np.array([
    100, 90, 80, 70, 70, 80, 90, 100,
     90, 70, 60, 50, 50, 60, 70,  90,
     80, 60, 40, 30, 30, 40, 60,  80,
     70, 50, 30, 20, 20, 30, 50,  70,
     70, 50, 30, 20, 20, 30, 50,  70,
     80, 60, 40, 30, 30, 40, 60,  80,
     90, 70, 60, 50, 50, 60, 70,  90,
    100, 90, 80, 70, 70, 80, 90, 100
], dtype=np.int32)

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
     4160, 4480, 4800, 5120, 5440, 5760, 6080, 6400
], dtype=np.int32)

# A/C/F/H files for KQKP exception (SF11)
ACFH_FILES = np.uint64(0xA5A5A5A5A5A5A5A5)
_KRPPKRP_SCALE = np.array([0, 9, 10, 14, 21, 44, 0, 0], dtype=np.int32)

# =============================================================================
# KPK Bitbase (SF11 bitbase.cpp) — generated once at import
# Index: wksq | bksq<<6 | us<<12 | pawn_file<<13 | (7-rank)<<15
# =============================================================================
_KPK_MAX_INDEX = 2 * 24 * 64 * 64  # 196608
_INVALID, _UNKNOWN, _DRAW, _WIN = 0, 1, 2, 4


@numba.njit(cache=True, inline='always')
def _kpk_index(us, bksq, wksq, psq):
    # SF11: bits 15-17 store RANK_7 - rank (rank 2..7 -> 5..0), i.e. 6 - rank_index
    return (
        np.int64(wksq)
        | (np.int64(bksq) << np.int64(6))
        | (np.int64(us) << np.int64(12))
        | ((np.int64(psq) & np.int64(7)) << np.int64(13))
        | ((np.int64(6) - (np.int64(psq) // np.int64(8))) << np.int64(15))
    )


@numba.njit(cache=True, inline='always')
def _kpk_white_pawn_attacks(psq):
    bb = np.uint64(0)
    f = np.int64(psq) & np.int64(7)
    r = np.int64(psq) // np.int64(8)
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
        wksq = idx & 0x3F
        bksq = (idx >> 6) & 0x3F
        us = (idx >> 12) & 1
        pfile = (idx >> 13) & 3
        # rank = RANK_7 - encoded = 6 - encoded  (ranks 2..7 -> indices 1..6)
        prank = 6 - ((idx >> 15) & 7)
        if prank < 1 or prank > 6:
            db[idx] = _INVALID
            continue
        psq = prank * 8 + pfile

        if (abs((wksq // 8) - (bksq // 8)) <= 1 and abs((wksq & 7) - (bksq & 7)) <= 1
                or wksq == psq or bksq == psq
                or (us == 0 and (_kpk_white_pawn_attacks(psq) & (np.uint64(1) << np.uint64(bksq))) != np.uint64(0))):
            db[idx] = _INVALID
            continue

        if us == 0 and prank == 6:
            promo = psq + 8
            if (wksq != promo
                    and (abs((bksq // 8) - (promo // 8)) > 1 or abs((bksq & 7) - (promo & 7)) > 1
                         or (king_att[wksq] & (np.uint64(1) << np.uint64(promo))) != np.uint64(0))):
                db[idx] = _WIN
                continue

        if us == 1:
            # Black stalemate or captures undefended pawn
            safe = king_att[bksq] & ~(king_att[wksq] | _kpk_white_pawn_attacks(psq))
            psq_bit = np.uint64(1) << np.uint64(psq)
            if safe == np.uint64(0) or ((king_att[bksq] & psq_bit) != np.uint64(0) and (king_att[wksq] & psq_bit) == np.uint64(0)):
                db[idx] = _DRAW
                continue

    # Iterate until fixpoint (SF11 needs ~15 cycles)
    changed = True
    while changed:
        changed = False
        for idx in range(_KPK_MAX_INDEX):
            if db[idx] != _UNKNOWN:
                continue
            wksq = idx & 0x3F
            bksq = (idx >> 6) & 0x3F
            us = (idx >> 12) & 1
            pfile = (idx >> 13) & 3
            prank = 6 - ((idx >> 15) & 7)
            psq = prank * 8 + pfile

            r = np.int64(_INVALID)
            if us == 0:
                good = np.int64(_WIN)
                bad = np.int64(_DRAW)
                b = king_att[wksq]
                while b != np.uint64(0):
                    to = get_lsb_index(b)
                    b &= b - np.uint64(1)
                    r |= np.int64(db[_kpk_index(1, bksq, to, psq)])
                if prank < 6:
                    r |= np.int64(db[_kpk_index(1, bksq, wksq, psq + 8)])
                if prank == 1 and (psq + 8) != wksq and (psq + 8) != bksq:
                    r |= np.int64(db[_kpk_index(1, bksq, wksq, psq + 16)])
            else:
                good = np.int64(_DRAW)
                bad = np.int64(_WIN)
                b = king_att[bksq]
                while b != np.uint64(0):
                    to = get_lsb_index(b)
                    b &= b - np.uint64(1)
                    r |= np.int64(db[_kpk_index(0, to, wksq, psq)])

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


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def kpk_bitbase_probe(wksq, psq, bksq, us):
    """Probe KPK bitbase; squares must be normalized (strong=white, pawn files A-D)."""
    # SF11 encoding: (RANK_7 - rank) in bits 15-17 => (6 - rank_index)
    idx = (
        np.int32(wksq)
        | (np.int32(bksq) << 6)
        | (np.int32(us) << 12)
        | ((np.int32(psq) & 7) << 13)
        | ((6 - (np.int32(psq) // 8)) << 15)
    )
    return (KPK_BITBASE[idx // 32] & (np.uint32(1) << np.uint32(idx & 31))) != np.uint32(0)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def opposite_colors(sq1, sq2):
    return (((sq1 % 8) + (sq1 // 8)) & 1) != (((sq2 % 8) + (sq2 // 8)) & 1)

@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def normalize_square(sq, strong_side, p_sq):
    # SF11: horizontal flip by original pawn file, then vertical if black is strong
    if (p_sq % 8) >= 4:
        sq = sq ^ 7
    if strong_side == 1:
        sq = sq ^ 56
    return sq


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def relative_square(side, sq):
    """Map square so `side` appears as White (flip ranks if side is Black)."""
    return sq ^ 56 if side == 1 else sq


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def mate_kbnk(strong_king_sq, weak_king_sq, bishop_sq, knight_sq, occ_all, weak_to_move):
    """
    KBN vs K (King, Bishop, Knight vs lone King) specialized evaluator.
    Guides the attacking side to herd the defending king away from wrong corners
    (opposite color to bishop) and into target corners (matching bishop color),
    restricting flight squares, coordinating knight and bishop, and avoiding stalemate.

    ``weak_to_move``: stalemate / checkmate shortcuts are only valid when the lone king is the
    side to move (Bug #6); otherwise they would hallucinate a draw for a winning strong side.
    """
    # X-ray through the weak king: squares behind it along the bishop line are still covered.
    occ_xray = occ_all ^ BB_SQUARES[weak_king_sq]
    b_attacks = get_bishop_attacks(bishop_sq, occ_xray)
    n_attacks = KNIGHT_ATTACKS[knight_sq]
    k_attacks = KING_ATTACKS[strong_king_sq]
    # Attack sets include occupied squares, so a defended strong piece is "attacked" and cannot be
    # captured by the weak king, while an UNDEFENDED strong piece remains a legal flight square.
    strong_attacks = b_attacks | n_attacks | k_attacks

    weak_adj = KING_ATTACKS[weak_king_sq]
    flight = weak_adj & ~strong_attacks & ~BB_SQUARES[strong_king_sq]
    safe_sq_count = count_bits(flight)
    is_check = (strong_attacks & BB_SQUARES[weak_king_sq]) != np.uint64(0)

    if weak_to_move and safe_sq_count == 0:
        # Stalemate protection: 0 flight squares and not in check -> DRAW (0)
        if not is_check:
            return np.int32(0)
        # Immediate checkmate: 0 flight squares and in check -> near-mate win
        return np.int32(MATE_IN_MAX_PLY - 1)

    is_opposite = opposite_colors(bishop_sq, 0)  # 0 is SQ_A1
    idx = (weak_king_sq ^ 56) if is_opposite else weak_king_sq

    score = np.int32(VALUE_KNOWN_WIN) + PUSH_CLOSE[CHEBYSHEV_DISTANCE[strong_king_sq, weak_king_sq]] + PUSH_TO_CORNERS[idx]

    # 1. Target corners (mating corners matching bishop color) and wrong corners (opposite color)
    if is_opposite:
        c1, c2 = 56, 7  # Light corners (A8, H1)
        w1, w2 = 0, 63  # Dark corners (A1, H8)
        opp_color_mask = DARK_SQUARES
    else:
        c1, c2 = 0, 63  # Dark corners (A1, H8)
        w1, w2 = 56, 7  # Light corners (A8, H1)
        opp_color_mask = LIGHT_SQUARES

    dist_target = min(MANHATTAN_DISTANCE[weak_king_sq, c1], MANHATTAN_DISTANCE[weak_king_sq, c2])
    dist_wrong = min(MANHATTAN_DISTANCE[weak_king_sq, w1], MANHATTAN_DISTANCE[weak_king_sq, w2])

    # Reward driving defending king toward target corners
    score += np.int32((14 - dist_target) * 35)
    # Penalize defending king staying near wrong corners (reward driving away)
    score += np.int32(dist_wrong * 25)

    # 2. Piece proximity to weak king
    dist_knight = CHEBYSHEV_DISTANCE[knight_sq, weak_king_sq]
    dist_bishop = CHEBYSHEV_DISTANCE[bishop_sq, weak_king_sq]
    score += np.int32((8 - dist_knight) * 20)
    score += np.int32((8 - dist_bishop) * 10)

    # 3. King restriction (safe flight squares reduction)
    score += np.int32((8 - safe_sq_count) * 25)

    # 4. Control of opposite-color squares around weak king (neutralizing safe havens)
    opp_adj = weak_adj & opp_color_mask
    covered_opp = opp_adj & (n_attacks | k_attacks)
    score += np.int32(count_bits(covered_opp) * 20)

    cap = np.int32(MATE_IN_MAX_PLY - 1)
    return score if score < cap else cap


@numba.njit(
    numba.int32(
        numba.int64, piece_bbs_signature, numba.int32,
        numba.int32, numba.int32, numba.int32, numba.int32, numba.int32,
    ),
    cache=True, boundscheck=False, fastmath=True,
)
def _eval_kxk(
    strong_side, piece_bbs, side_to_move,
    pawn_eg, knight_eg, bishop_eg, rook_eg, queen_eg,
):
    """K + material vs lone king (SF11 Endgame<KXK>). Score from White's perspective."""
    # SF11 endgame.cpp:124: weak side to move with no legal move -> VALUE_DRAW. A lone king is
    # stalemated iff every adjacent square is attacked (x-ray through itself) and it is not in check.
    if side_to_move != strong_side:
        weak_king_bb = piece_bbs[11] if strong_side == 0 else piece_bbs[5]
        weak_ksq = get_lsb_index(weak_king_bb)
        all_occ = (piece_bbs[0] | piece_bbs[1] | piece_bbs[2] | piece_bbs[3] | piece_bbs[4] | piece_bbs[5]
                   | piece_bbs[6] | piece_bbs[7] | piece_bbs[8] | piece_bbs[9] | piece_bbs[10] | piece_bbs[11])
        occ_no_wk = all_occ ^ weak_king_bb
        has_flight = False
        adj = KING_ATTACKS[weak_ksq]
        while adj != np.uint64(0):
            esc_sq = get_lsb_index(adj)
            adj &= adj - np.uint64(1)
            if not is_square_attacked_with_occ(piece_bbs, esc_sq, occ_no_wk, strong_side):
                has_flight = True
                break
        if not has_flight and not is_square_attacked_with_occ(piece_bbs, weak_ksq, occ_no_wk, strong_side):
            return np.int32(0)

    if strong_side == 0:
        sk = get_lsb_index(piece_bbs[5])
        wk = get_lsb_index(piece_bbs[11])
        npm = (count_bits(piece_bbs[1]) * knight_eg
               + count_bits(piece_bbs[2]) * bishop_eg
               + count_bits(piece_bbs[3]) * rook_eg
               + count_bits(piece_bbs[4]) * queen_eg)
        pawns = count_bits(piece_bbs[0])
        q = count_bits(piece_bbs[4])
        r = count_bits(piece_bbs[3])
        b = count_bits(piece_bbs[2])
        n = count_bits(piece_bbs[1])
        bishops = piece_bbs[2]
    else:
        sk = get_lsb_index(piece_bbs[11])
        wk = get_lsb_index(piece_bbs[5])
        npm = (count_bits(piece_bbs[7]) * knight_eg
               + count_bits(piece_bbs[8]) * bishop_eg
               + count_bits(piece_bbs[9]) * rook_eg
               + count_bits(piece_bbs[10]) * queen_eg)
        pawns = count_bits(piece_bbs[6])
        q = count_bits(piece_bbs[10])
        r = count_bits(piece_bbs[9])
        b = count_bits(piece_bbs[8])
        n = count_bits(piece_bbs[7])
        bishops = piece_bbs[8]

    result = np.int32(npm + pawns * pawn_eg
                      + PUSH_TO_EDGES[wk]
                      + PUSH_CLOSE[CHEBYSHEV_DISTANCE[sk, wk]])

    both_bishop_colors = ((bishops & DARK_SQUARES) != 0) and ((bishops & LIGHT_SQUARES) != 0)
    if q > 0 or r > 0 or (b > 0 and n > 0) or both_bishop_colors:
        known = result + np.int32(VALUE_KNOWN_WIN)
        cap = np.int32(MATE_IN_MAX_PLY - 1)
        result = known if known < cap else cap

    # Return from White's perspective
    if strong_side == 0:
        return result
    return -result


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_kpk(strong_side, piece_bbs, side_to_move, pawn_eg):
    """KP vs K via KPK bitbase (SF11). Score from White's perspective."""
    if strong_side == 0:
        sk = get_lsb_index(piece_bbs[5])
        wk = get_lsb_index(piece_bbs[11])
        psq = get_lsb_index(piece_bbs[0])
    else:
        sk = get_lsb_index(piece_bbs[11])
        wk = get_lsb_index(piece_bbs[5])
        psq = get_lsb_index(piece_bbs[6])

    wksq = normalize_square(sk, strong_side, psq)
    bksq = normalize_square(wk, strong_side, psq)
    npsq = normalize_square(psq, strong_side, psq)
    us = np.int32(0) if strong_side == side_to_move else np.int32(1)

    if not kpk_bitbase_probe(wksq, npsq, bksq, us):
        return np.int32(0)  # draw

    result = np.int32(VALUE_KNOWN_WIN) + pawn_eg + np.int32(npsq // 8)
    if strong_side == 0:
        return result
    return -result


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_krkp(strong_side, piece_bbs, side_to_move, rook_eg):
    """KR vs KP (SF11 Endgame<KRKP>). Score from White's perspective."""
    if strong_side == 0:
        wksq = relative_square(0, get_lsb_index(piece_bbs[5]))
        bksq = relative_square(0, get_lsb_index(piece_bbs[11]))
        rsq = relative_square(0, get_lsb_index(piece_bbs[3]))
        psq = relative_square(0, get_lsb_index(piece_bbs[6]))
        weak_stm = (side_to_move == 1)
        strong_stm = (side_to_move == 0)
    else:
        wksq = relative_square(1, get_lsb_index(piece_bbs[11]))
        bksq = relative_square(1, get_lsb_index(piece_bbs[5]))
        rsq = relative_square(1, get_lsb_index(piece_bbs[9]))
        psq = relative_square(1, get_lsb_index(piece_bbs[0]))
        weak_stm = (side_to_move == 0)
        strong_stm = (side_to_move == 1)

    queening_sq = psq & 7  # RANK_1, same file
    dist_wk_p = CHEBYSHEV_DISTANCE[wksq, psq]
    dist_bk_p = CHEBYSHEV_DISTANCE[bksq, psq]
    dist_bk_r = CHEBYSHEV_DISTANCE[bksq, rsq]

    # Strong king in front of pawn on file? (pawn is north of strong king in relative coords)
    king_in_front = (wksq & 7) == (psq & 7) and (wksq // 8) < (psq // 8)

    if king_in_front:
        result = rook_eg - dist_wk_p
    elif dist_bk_p >= 3 + (1 if weak_stm else 0) and dist_bk_r >= 3:
        result = rook_eg - dist_wk_p
    elif ((bksq // 8) <= 2 and dist_bk_p == 1 and (wksq // 8) >= 3
          and dist_wk_p > 2 + (1 if strong_stm else 0)):
        result = np.int32(80) - np.int32(8) * dist_wk_p
    else:
        psq_south = psq - 8 if psq >= 8 else psq
        result = (np.int32(200)
                  - np.int32(8) * (CHEBYSHEV_DISTANCE[wksq, psq_south]
                                   - CHEBYSHEV_DISTANCE[bksq, psq_south]
                                   - CHEBYSHEV_DISTANCE[psq, queening_sq]))

    if strong_side == 0:
        return np.int32(result)
    return np.int32(-result)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_kqkp(strong_side, piece_bbs, side_to_move, pawn_eg, queen_eg):
    """KQ vs KP (SF11 Endgame<KQKP>). Score from White's perspective."""
    if strong_side == 0:
        sk = get_lsb_index(piece_bbs[5])
        wk = get_lsb_index(piece_bbs[11])
        psq = get_lsb_index(piece_bbs[6])
        weak_side = 1
    else:
        sk = get_lsb_index(piece_bbs[11])
        wk = get_lsb_index(piece_bbs[5])
        psq = get_lsb_index(piece_bbs[0])
        weak_side = 0

    result = np.int32(PUSH_CLOSE[CHEBYSHEV_DISTANCE[sk, wk]])

    # relative rank of pawn for weak side
    if weak_side == 0:
        rel_rank = psq // 8
    else:
        rel_rank = 7 - (psq // 8)

    pawn_bb = BB_SQUARES[psq]
    on_acfh = (pawn_bb & ACFH_FILES) != np.uint64(0)
    if not (rel_rank == 6 and CHEBYSHEV_DISTANCE[wk, psq] == 1 and on_acfh):
        result += queen_eg - pawn_eg

    if strong_side == 0:
        return result
    return -result


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_krkb(strong_side, piece_bbs, side_to_move):
    """KR vs KB (SF11): drawish; only PushToEdges on weak king. White POV."""
    if strong_side == 0:
        weak_k = get_lsb_index(piece_bbs[11])
        result = np.int32(PUSH_TO_EDGES[weak_k])
        return result
    weak_k = get_lsb_index(piece_bbs[5])
    return np.int32(-PUSH_TO_EDGES[weak_k])


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_krkn(strong_side, piece_bbs, side_to_move):
    """KR vs KN (SF11): PushToEdges + PushAway(king, knight). White POV."""
    if strong_side == 0:
        weak_k = get_lsb_index(piece_bbs[11])
        weak_n = get_lsb_index(piece_bbs[7])
        result = np.int32(PUSH_TO_EDGES[weak_k] + PUSH_AWAY[CHEBYSHEV_DISTANCE[weak_k, weak_n]])
        return result
    weak_k = get_lsb_index(piece_bbs[5])
    weak_n = get_lsb_index(piece_bbs[1])
    result = np.int32(PUSH_TO_EDGES[weak_k] + PUSH_AWAY[CHEBYSHEV_DISTANCE[weak_k, weak_n]])
    return -result


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_kqkr(strong_side, piece_bbs, side_to_move, rook_eg, queen_eg):
    """KQ vs KR (SF11): Q-R material + PushToEdges + PushClose. White POV."""
    if strong_side == 0:
        sk = get_lsb_index(piece_bbs[5])
        wk = get_lsb_index(piece_bbs[11])
    else:
        sk = get_lsb_index(piece_bbs[11])
        wk = get_lsb_index(piece_bbs[5])

    result = (queen_eg - rook_eg
              + PUSH_TO_EDGES[wk]
              + PUSH_CLOSE[CHEBYSHEV_DISTANCE[sk, wk]])
    if strong_side == 0:
        return np.int32(result)
    return np.int32(-result)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _eval_knnkp(strong_side, piece_bbs, side_to_move, pawn_eg, knight_eg):
    """KNN vs KP (SF11): 2*N - P + PushToEdges. White POV."""
    if strong_side == 0:
        weak_k = get_lsb_index(piece_bbs[11])
        result = (np.int32(2) * knight_eg
                  - pawn_eg
                  + PUSH_TO_EDGES[weak_k])
        return result
    weak_k = get_lsb_index(piece_bbs[5])
    result = (np.int32(2) * knight_eg
              - pawn_eg
              + PUSH_TO_EDGES[weak_k])
    return -result


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def evaluate_special_endgame_with_material(
    piece_bbs, occupancy_bbs, game_state, phase,
    pawn_mg, knight_mg, bishop_mg, rook_mg, queen_mg,
    pawn_eg, knight_eg, bishop_eg, rook_eg, queen_eg,
):
    """
    Specialized endgame evaluation (SF11 material-table subset).

    Handles: KBNK, KPK, KRKP, KQKP, KXK, KNNK, KRKB, KRKN, KQKR, KNNKP.
    Returns (hit, score_from_white) — caller converts to side-to-move perspective.
    """
    w_non_king = piece_bbs[0] | piece_bbs[1] | piece_bbs[2] | piece_bbs[3] | piece_bbs[4]
    b_non_king = piece_bbs[6] | piece_bbs[7] | piece_bbs[8] | piece_bbs[9] | piece_bbs[10]
    # All 10 specialized endgames require at least one side to have <= 1 non-king piece.
    if (w_non_king & (w_non_king - np.uint64(1))) != np.uint64(0) and (
        b_non_king & (b_non_king - np.uint64(1))
    ) != np.uint64(0):
        return False, np.int32(0)

    wp = count_bits(piece_bbs[0])
    wn = count_bits(piece_bbs[1])
    wb = count_bits(piece_bbs[2])
    wr = count_bits(piece_bbs[3])
    wq = count_bits(piece_bbs[4])
    
    bp = count_bits(piece_bbs[6])
    bn = count_bits(piece_bbs[7])
    bb = count_bits(piece_bbs[8])
    br = count_bits(piece_bbs[9])
    bq = count_bits(piece_bbs[10])
    
    w_npm = wn * knight_mg + wb * bishop_mg + wr * rook_mg + wq * queen_mg
    b_npm = bn * knight_mg + bb * bishop_mg + br * rook_mg + bq * queen_mg
    
    wk_sq = get_lsb_index(piece_bbs[5])
    bk_sq = get_lsb_index(piece_bbs[11])
    side_to_move = np.int32(game_state[0])

    # --- KNNK (always draw; must precede KXK — 2N npm can exceed Rook MG) ---
    if wp == 0 and bp == 0:
        if wn == 2 and wb == 0 and wr == 0 and wq == 0 and bn == 0 and bb == 0 and br == 0 and bq == 0:
            return True, np.int32(0)
        if bn == 2 and bb == 0 and br == 0 and bq == 0 and wn == 0 and wb == 0 and wr == 0 and wq == 0:
            return True, np.int32(0)

    # --- KBNK ---
    if wp == 0 and bp == 0:
        if wn == 1 and wb == 1 and wr == 0 and wq == 0 and bn == 0 and bb == 0 and br == 0 and bq == 0:
            bishop_sq = get_lsb_index(piece_bbs[2])
            knight_sq = get_lsb_index(piece_bbs[1])
            return True, np.int32(mate_kbnk(wk_sq, bk_sq, bishop_sq, knight_sq, occupancy_bbs[2], side_to_move == 1))
        if bn == 1 and bb == 1 and br == 0 and bq == 0 and wn == 0 and wb == 0 and wr == 0 and wq == 0:
            bishop_sq = get_lsb_index(piece_bbs[8])
            knight_sq = get_lsb_index(piece_bbs[7])
            return True, np.int32(-mate_kbnk(bk_sq, wk_sq, bishop_sq, knight_sq, occupancy_bbs[2], side_to_move == 0))

    # --- KPK (exactly one pawn, no other non-kings) ---
    if w_npm == 0 and b_npm == 0:
        if wp == 1 and bp == 0:
            return True, _eval_kpk(0, piece_bbs, side_to_move, pawn_eg)
        if bp == 1 and wp == 0:
            return True, _eval_kpk(1, piece_bbs, side_to_move, pawn_eg)

    # --- KRKP ---
    if wr == 1 and wq == 0 and wn == 0 and wb == 0 and wp == 0 and br == 0 and bq == 0 and bn == 0 and bb == 0 and bp == 1:
        return True, _eval_krkp(0, piece_bbs, side_to_move, rook_eg)
    if br == 1 and bq == 0 and bn == 0 and bb == 0 and bp == 0 and wr == 0 and wq == 0 and wn == 0 and wb == 0 and wp == 1:
        return True, _eval_krkp(1, piece_bbs, side_to_move, rook_eg)

    # --- KRKB ---
    if wr == 1 and wq == 0 and wn == 0 and wb == 0 and wp == 0 and br == 0 and bq == 0 and bn == 0 and bb == 1 and bp == 0:
        return True, _eval_krkb(0, piece_bbs, side_to_move)
    if br == 1 and bq == 0 and bn == 0 and bb == 0 and bp == 0 and wr == 0 and wq == 0 and wn == 0 and wb == 1 and wp == 0:
        return True, _eval_krkb(1, piece_bbs, side_to_move)

    # --- KRKN ---
    if wr == 1 and wq == 0 and wn == 0 and wb == 0 and wp == 0 and br == 0 and bq == 0 and bn == 1 and bb == 0 and bp == 0:
        return True, _eval_krkn(0, piece_bbs, side_to_move)
    if br == 1 and bq == 0 and bn == 0 and bb == 0 and bp == 0 and wr == 0 and wq == 0 and wn == 1 and wb == 0 and wp == 0:
        return True, _eval_krkn(1, piece_bbs, side_to_move)

    # --- KQKP ---
    if wq == 1 and wr == 0 and wn == 0 and wb == 0 and wp == 0 and bq == 0 and br == 0 and bn == 0 and bb == 0 and bp == 1:
        return True, _eval_kqkp(0, piece_bbs, side_to_move, pawn_eg, queen_eg)
    if bq == 1 and br == 0 and bn == 0 and bb == 0 and bp == 0 and wq == 0 and wr == 0 and wn == 0 and wb == 0 and wp == 1:
        return True, _eval_kqkp(1, piece_bbs, side_to_move, pawn_eg, queen_eg)

    # --- KQKR ---
    if wq == 1 and wr == 0 and wn == 0 and wb == 0 and wp == 0 and bq == 0 and br == 1 and bn == 0 and bb == 0 and bp == 0:
        return True, _eval_kqkr(0, piece_bbs, side_to_move, rook_eg, queen_eg)
    if bq == 1 and br == 0 and bn == 0 and bb == 0 and bp == 0 and wq == 0 and wr == 1 and wn == 0 and wb == 0 and wp == 0:
        return True, _eval_kqkr(1, piece_bbs, side_to_move, rook_eg, queen_eg)

    # --- KNNKP (two knights vs king + pawn) ---
    if wn == 2 and wb == 0 and wr == 0 and wq == 0 and wp == 0 and bn == 0 and bb == 0 and br == 0 and bq == 0 and bp == 1:
        return True, _eval_knnkp(0, piece_bbs, side_to_move, pawn_eg, knight_eg)
    if bn == 2 and bb == 0 and br == 0 and bq == 0 and bp == 0 and wn == 0 and wb == 0 and wr == 0 and wq == 0 and wp == 1:
        return True, _eval_knnkp(1, piece_bbs, side_to_move, pawn_eg, knight_eg)

    # --- KXK: weak side has only king; strong npm >= Rook ---
    if b_npm == 0 and bp == 0 and w_npm >= rook_mg:
        return True, _eval_kxk(
            0, piece_bbs, side_to_move,
            pawn_eg, knight_eg, bishop_eg, rook_eg, queen_eg,
        )
    if w_npm == 0 and wp == 0 and b_npm >= rook_mg:
        return True, _eval_kxk(
            1, piece_bbs, side_to_move,
            pawn_eg, knight_eg, bishop_eg, rook_eg, queen_eg,
        )

    return False, np.int32(0)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def evaluate_special_endgame(piece_bbs, occupancy_bbs, game_state, phase):
    """Production wrapper using the active constants material scale."""
    return evaluate_special_endgame_with_material(
        piece_bbs, occupancy_bbs, game_state, phase,
        MG_MATERIAL_VALUES[0], MG_MATERIAL_VALUES[1], MG_MATERIAL_VALUES[2],
        MG_MATERIAL_VALUES[3], MG_MATERIAL_VALUES[4],
        EG_MATERIAL_VALUES[0], EG_MATERIAL_VALUES[1], EG_MATERIAL_VALUES[2],
        EG_MATERIAL_VALUES[3], EG_MATERIAL_VALUES[4],
    )

@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def is_pawn_passed_on_the_fly(sq, side, enemy_pawns_bb):
    mask = WHITE_PASSED_PAWN_MASKS[sq] if side == 0 else BLACK_PASSED_PAWN_MASKS[sq]
    return (mask & enemy_pawns_bb) == np.uint64(0)

@numba.njit(
    numba.int32(
        piece_bbs_signature, occupancy_bbs_signature, game_state_signature,
        numba.int64,
        numba.int32, numba.int32, numba.int32, numba.int32, numba.int32,
        numba.int32, numba.int32, numba.int32, numba.int32, numba.int32,
        numba.int32, numba.int32, numba.int64, numba.int64,
    ),
    cache=True, boundscheck=False, fastmath=True, inline='never',
)
def _get_specialized_scale_factor(
    piece_bbs, occupancy_bbs, game_state, strong_side,
    wp, wn, wb, wr, wq, bp, bn, bb, br, bq,
    w_minor_major, b_minor_major, wk_sq, bk_sq,
):
    weak_side = 1 - strong_side
    if strong_side == 0:
        s_off, w_off = 0, 6
        sp, sn, sb, sr, s_q, s_mm = wp, wn, wb, wr, wq, w_minor_major
        ep, en, eb, er, w_mm = bp, bn, bb, br, b_minor_major
        sk_sq, ek_sq = wk_sq, bk_sq
    else:
        s_off, w_off = 6, 0
        sp, sn, sb, sr, s_q, s_mm = bp, bn, bb, br, bq, b_minor_major
        ep, en, eb, er, w_mm = wp, wn, wb, wr, w_minor_major
        sk_sq, ek_sq = bk_sq, wk_sq

    sp_bb = piece_bbs[s_off]
    ep_bb = piece_bbs[w_off]
    rel_sk_sq = relative_square(strong_side, sk_sq)
    rel_ek_sq = relative_square(strong_side, ek_sq)

    # 1. KBPsK (King + Bishop + Pawns vs King) - SF11 endgame.cpp lines 334-394
    if s_mm == 1 and sb == 1 and w_mm == 0 and sp > 0:
        sb_sq = get_lsb_index(piece_bbs[s_off + 2])
        rel_sb_sq = relative_square(strong_side, sb_sq)
        sb_color = ((rel_sb_sq % 8) + (rel_sb_sq // 8)) & 1
        all_on_a = (sp_bb & ~FILE_MASKS[0]) == np.uint64(0)
        all_on_h = (sp_bb & ~FILE_MASKS[7]) == np.uint64(0)

        # A/H rook pawn + wrong-colored bishop: defending king near queening square
        wrong_corner = -1
        if all_on_a and sb_color == 0:
            wrong_corner = 56
        elif all_on_h and sb_color == 1:
            wrong_corner = 63
        if wrong_corner != -1:
            if CHEBYSHEV_DISTANCE[rel_ek_sq, wrong_corner] <= 1:
                return SCALE_FACTOR_DRAW
            if ep == 0:
                p_temp = sp_bb
                front_sp_rank = -1
                while p_temp != np.uint64(0):
                    r_sq = relative_square(strong_side, get_lsb_index(p_temp))
                    if r_sq // 8 > front_sp_rank:
                        front_sp_rank = r_sq // 8
                    p_temp &= np.uint64(p_temp - 1)
                steps_to_6 = 3 if front_sp_rank == 1 else (5 - front_sp_rank)
                weak_tempo = 1 if game_state[0] == weak_side else 0
                dist_weak = CHEBYSHEV_DISTANCE[rel_ek_sq, wrong_corner] - weak_tempo
                dist_strong = CHEBYSHEV_DISTANCE[rel_sk_sq, wrong_corner] - (1 - weak_tempo)
                weak_file_ok = (rel_ek_sq % 8 <= 1) if wrong_corner == 56 else (rel_ek_sq % 8 >= 6)
                weak_not_behind = not (weak_file_ok and rel_ek_sq // 8 <= front_sp_rank)
                if weak_not_behind and dist_weak <= steps_to_6 and dist_weak < dist_strong - 1:
                    return SCALE_FACTOR_DRAW

        # B/G file case: weak pawn blocking on 7th rank with weak king nearby
        all_pawns = sp_bb | ep_bb
        all_on_b = (all_pawns & ~FILE_MASKS[1]) == np.uint64(0)
        all_on_g = (all_pawns & ~FILE_MASKS[6]) == np.uint64(0)
        if (all_on_b or all_on_g) and ep >= 1:
            p_temp = ep_bb
            front_rank = -1
            front_sq = 0
            while p_temp != np.uint64(0):
                sq = get_lsb_index(p_temp)
                r_rk = relative_square(strong_side, sq) // 8
                if r_rk > front_rank:
                    front_rank = r_rk
                    front_sq = sq
                p_temp &= np.uint64(p_temp - 1)
            if front_rank == 6:
                block_sq = front_sq - 8 if strong_side == 0 else front_sq + 8
                if (sp_bb & (np.uint64(1) << np.uint64(block_sq))) != np.uint64(0):
                    if opposite_colors(sb_sq, front_sq) or sp == 1:
                        strong_king_dist = CHEBYSHEV_DISTANCE[front_sq, sk_sq]
                        weak_king_dist = CHEBYSHEV_DISTANCE[front_sq, ek_sq]
                        if rel_ek_sq // 8 >= 6 and weak_king_dist <= 2 and weak_king_dist <= strong_king_dist:
                            return SCALE_FACTOR_DRAW

    # 2. KBPKB (King + Bishop + Pawn vs King + Bishop) - SF11 endgame.cpp lines 619-645
    if s_mm == 1 and sb == 1 and sp == 1 and w_mm == 1 and eb == 1 and ep == 0:
        sb_sq = get_lsb_index(piece_bbs[s_off + 2])
        eb_sq = get_lsb_index(piece_bbs[w_off + 2])
        rel_p_sq = relative_square(strong_side, get_lsb_index(sp_bb))
        if (rel_ek_sq % 8 == rel_p_sq % 8
                and rel_p_sq // 8 < rel_ek_sq // 8
                and (opposite_colors(ek_sq, sb_sq) or rel_ek_sq // 8 <= 5)):
            return SCALE_FACTOR_DRAW
        if opposite_colors(sb_sq, eb_sq):
            return SCALE_FACTOR_DRAW

    # KPsK (King + 2+ Pawns vs King on same rook file) - SF11 endgame.cpp lines 596-616
    if s_mm == 0 and sp >= 2 and w_mm == 0 and ep == 0:
        all_on_a = (sp_bb & ~FILE_MASKS[0]) == np.uint64(0)
        all_on_h = (sp_bb & ~FILE_MASKS[7]) == np.uint64(0)
        if all_on_a or all_on_h:
            p_file = 0 if all_on_a else 7
            if abs(rel_ek_sq % 8 - p_file) <= 1:
                p_temp = sp_bb
                ok = True
                ek_rk = rel_ek_sq // 8
                while p_temp:
                    if relative_square(strong_side, get_lsb_index(p_temp)) // 8 >= ek_rk:
                        ok = False
                        break
                    p_temp &= p_temp - np.uint64(1)
                if ok:
                    return SCALE_FACTOR_DRAW

    # KPKP (King + Pawn vs King + Pawn) - SF11 endgame.cpp lines 786-806
    if w_minor_major == 0 and b_minor_major == 0 and wp == 1 and bp == 1:
        psq = get_lsb_index(sp_bb)
        wksq = normalize_square(sk_sq, strong_side, psq)
        bksq = normalize_square(ek_sq, strong_side, psq)
        npsq = normalize_square(psq, strong_side, psq)
        us = np.int32(0) if int(game_state[0]) == strong_side else np.int32(1)
        if (npsq // 8) >= 4 and (npsq % 8) != 0:
            return np.int32(-1)
        return np.int32(-1) if kpk_bitbase_probe(wksq, npsq, bksq, us) else SCALE_FACTOR_DRAW

    # KNPKB (Knight + Pawn vs Bishop) - SF11 endgame.cpp lines 758-776
    if s_mm == 1 and sn == 1 and sp == 1 and w_mm == 1 and eb == 1 and ep == 0:
        p_sq = get_lsb_index(sp_bb)
        b_sq = get_lsb_index(piece_bbs[w_off + 2])
        b_attacks = get_bishop_attacks(b_sq, occupancy_bbs[2])
        p_file = p_sq % 8
        p_rank = p_sq // 8
        if strong_side == 0:
            forward_mask = FILE_MASKS[p_file] & ~((np.uint64(1) << np.uint64((p_rank + 1) * 8)) - np.uint64(1))
        else:
            forward_mask = FILE_MASKS[p_file] & ((np.uint64(1) << np.uint64(p_rank * 8)) - np.uint64(1))
        if b_attacks & forward_mask:
            return np.int32(CHEBYSHEV_DISTANCE[ek_sq, p_sq])

    # KBPPKB (Bishop + 2 Pawns vs Bishop, opposite-colored) - SF11 endgame.cpp lines 649-713
    if s_mm == 1 and sb == 1 and sp == 2 and w_mm == 1 and eb == 1 and ep == 0:
        sb_sq = get_lsb_index(piece_bbs[s_off + 2])
        eb_sq = get_lsb_index(piece_bbs[w_off + 2])
        if opposite_colors(sb_sq, eb_sq):
            p_temp = sp_bb
            psq1 = relative_square(strong_side, get_lsb_index(p_temp))
            p_temp &= p_temp - np.uint64(1)
            psq2 = relative_square(strong_side, get_lsb_index(p_temp))
            if psq1 // 8 > psq2 // 8:
                rblock1 = psq1 + 8
                rblock2 = (psq2 % 8) + (psq1 // 8) * 8
            else:
                rblock1 = psq2 + 8
                rblock2 = (psq1 % 8) + (psq2 // 8) * 8
            rel_eb_sq = relative_square(strong_side, eb_sq)
            file_dist = abs(psq1 % 8 - psq2 % 8)
            if file_dist == 0:
                if rel_ek_sq % 8 == rblock1 % 8 and rel_ek_sq // 8 >= rblock1 // 8 and opposite_colors(rel_ek_sq, sb_sq ^ (56 if strong_side == 1 else 0)):
                    return SCALE_FACTOR_DRAW
            elif file_dist == 1:
                eb_attacks = get_bishop_attacks(eb_sq, occupancy_bbs[2])
                block1_sq = relative_square(strong_side, rblock1)
                block2_sq = relative_square(strong_side, rblock2)
                rank_dist = abs(psq1 // 8 - psq2 // 8)
                if rel_ek_sq == rblock1 and opposite_colors(ek_sq, sb_sq):
                    if rel_eb_sq == rblock2 or (eb_attacks & (np.uint64(1) << np.uint64(block2_sq))) or rank_dist >= 2:
                        return SCALE_FACTOR_DRAW
                elif rel_ek_sq == rblock2 and opposite_colors(ek_sq, sb_sq):
                    if rel_eb_sq == rblock1 or (eb_attacks & (np.uint64(1) << np.uint64(block1_sq))):
                        return SCALE_FACTOR_DRAW

    # KRPPKRP (Rook + 2 Pawns vs Rook + Pawn) - SF11 endgame.cpp lines 567-593
    if s_mm == 1 and sr == 1 and sp == 2 and w_mm == 1 and er == 1 and ep == 1:
        p_temp = sp_bb
        psq1 = get_lsb_index(p_temp)
        p_temp &= p_temp - np.uint64(1)
        psq2 = get_lsb_index(p_temp)
        if not (is_pawn_passed_on_the_fly(psq1, strong_side, ep_bb) or is_pawn_passed_on_the_fly(psq2, strong_side, ep_bb)):
            r = max(relative_square(strong_side, psq1) // 8, relative_square(strong_side, psq2) // 8)
            if (abs(ek_sq % 8 - psq1 % 8) <= 1
                    and abs(ek_sq % 8 - psq2 % 8) <= 1
                    and (rel_ek_sq // 8) > r):
                if 0 < r < 6:
                    return _KRPPKRP_SCALE[r]

    # 3. KBPKN (King + Bishop + Pawn vs King + Knight) - SF11 endgame.cpp lines 716-736
    if s_mm == 1 and sb == 1 and sp == 1 and w_mm == 1 and en == 1 and ep == 0:
        sb_sq = get_lsb_index(piece_bbs[s_off + 2])
        rel_p_sq = relative_square(strong_side, get_lsb_index(sp_bb))
        if (rel_ek_sq % 8 == rel_p_sq % 8
                and rel_p_sq // 8 < rel_ek_sq // 8
                and (opposite_colors(ek_sq, sb_sq) or rel_ek_sq // 8 <= 5)):
            return SCALE_FACTOR_DRAW

    # 4. KNPK (King + Knight + Pawn vs King) - SF11 endgame.cpp lines 739-755
    if s_mm == 1 and sn == 1 and sp == 1 and w_mm == 0 and ep == 0:
        sp_sq = get_lsb_index(sp_bb)
        psq_norm = normalize_square(sp_sq, strong_side, sp_sq)
        eksq_norm = normalize_square(ek_sq, strong_side, sp_sq)
        if psq_norm == 48 and CHEBYSHEV_DISTANCE[56, eksq_norm] <= 1:
            return SCALE_FACTOR_DRAW

    # 5. KRPKB (Rook + Pawn vs Bishop)
    if s_mm == 1 and sr == 1 and sp == 1 and w_mm == 1 and eb == 1 and ep == 0:
        eb_sq_orig = get_lsb_index(piece_bbs[w_off + 2])
        sp_sq_orig = get_lsb_index(sp_bb)
        if sp_sq_orig % 8 == 0 or sp_sq_orig % 8 == 7:
            wksq = normalize_square(sk_sq, strong_side, sp_sq_orig)
            ksq = normalize_square(ek_sq, strong_side, sp_sq_orig)
            bsq = normalize_square(eb_sq_orig, strong_side, sp_sq_orig)
            psq = normalize_square(sp_sq_orig, strong_side, sp_sq_orig)
            rk = psq // 8
            if rk == 4 and not opposite_colors(bsq, psq):
                d = CHEBYSHEV_DISTANCE[psq + 24, ksq]
                if d <= 2 and not (d == 0 and ksq == wksq + 16):
                    return 24
                return 48
            elif rk == 5:
                prom_sq = psq + 16
                if CHEBYSHEV_DISTANCE[prom_sq, ksq] <= 1:
                    if abs(bsq // 8 - (psq + 8) // 8) == abs(bsq % 8 - (psq + 8) % 8):
                        if abs(bsq % 8 - psq % 8) >= 2:
                            return 8

    # 6. KRPKR (Rook + Pawn vs Rook) - PHILIDOR & GLAURUNG RULES
    if s_mm == 1 and sr == 1 and sp == 1 and w_mm == 1 and er == 1 and ep == 0:
        sr_sq_orig = get_lsb_index(piece_bbs[s_off + 3])
        er_sq_orig = get_lsb_index(piece_bbs[w_off + 3])
        sp_sq_orig = get_lsb_index(sp_bb)
        wksq = normalize_square(sk_sq, strong_side, sp_sq_orig)
        bksq = normalize_square(ek_sq, strong_side, sp_sq_orig)
        wrsq = normalize_square(sr_sq_orig, strong_side, sp_sq_orig)
        wpsq = normalize_square(sp_sq_orig, strong_side, sp_sq_orig)
        brsq = normalize_square(er_sq_orig, strong_side, sp_sq_orig)

        f = wpsq % 8
        r = wpsq // 8
        queening_sq = f + 56
        tempo = 1 if game_state[0] == strong_side else 0

        if (r <= 4
            and CHEBYSHEV_DISTANCE[bksq, queening_sq] <= 1
            and wksq <= 39
            and (brsq // 8 == 5 or (r <= 2 and wrsq // 8 != 5))):
            return SCALE_FACTOR_DRAW

        if (r == 5
            and CHEBYSHEV_DISTANCE[bksq, queening_sq] <= 1
            and (wksq // 8) + tempo <= 5
            and (brsq // 8 == 0 or (tempo == 0 and abs(brsq % 8 - f) >= 3))):
            return SCALE_FACTOR_DRAW

        if (r >= 5
            and bksq == queening_sq
            and brsq // 8 == 0
            and (tempo == 0 or CHEBYSHEV_DISTANCE[wksq, wpsq] >= 2)):
            return SCALE_FACTOR_DRAW

        if (wpsq == 48
            and wrsq == 56
            and (bksq == 55 or bksq == 54)
            and brsq % 8 == 0
            and (brsq // 8 <= 2 or wksq % 8 >= 3 or wksq // 8 <= 4)):
            return SCALE_FACTOR_DRAW

        if (r <= 4
            and bksq == wpsq + 8
            and CHEBYSHEV_DISTANCE[wksq, wpsq] - tempo >= 2
            and CHEBYSHEV_DISTANCE[wksq, brsq] - tempo >= 2):
            return SCALE_FACTOR_DRAW

        if (r == 6
            and f != 0
            and wrsq % 8 == f
            and wrsq != queening_sq
            and CHEBYSHEV_DISTANCE[wksq, queening_sq] < CHEBYSHEV_DISTANCE[bksq, queening_sq] - 2 + tempo
            and CHEBYSHEV_DISTANCE[wksq, queening_sq] < CHEBYSHEV_DISTANCE[bksq, wrsq] + tempo):
            return max(0, 128 - 2 * CHEBYSHEV_DISTANCE[wksq, queening_sq])

        if (f != 0
            and wrsq % 8 == f
            and wrsq < wpsq
            and CHEBYSHEV_DISTANCE[wksq, queening_sq] < CHEBYSHEV_DISTANCE[bksq, queening_sq] - 2 + tempo
            and CHEBYSHEV_DISTANCE[wksq, wpsq + 8] < CHEBYSHEV_DISTANCE[bksq, wpsq + 8] - 2 + tempo
            and (CHEBYSHEV_DISTANCE[bksq, wrsq] + tempo >= 3
                 or (CHEBYSHEV_DISTANCE[wksq, queening_sq] < CHEBYSHEV_DISTANCE[bksq, wrsq] + tempo
                     and CHEBYSHEV_DISTANCE[wksq, wpsq + 8] < CHEBYSHEV_DISTANCE[bksq, wrsq] + tempo))):
            val = 128 - 8 * CHEBYSHEV_DISTANCE[wpsq, queening_sq] - 2 * CHEBYSHEV_DISTANCE[wksq, queening_sq]
            return max(0, val)

        if r <= 3 and bksq > wpsq:
            if bksq % 8 == f:
                return 10
            if abs(bksq % 8 - f) == 1 and CHEBYSHEV_DISTANCE[wksq, bksq] > 2:
                val = 24 - 2 * CHEBYSHEV_DISTANCE[wksq, bksq]
                return max(0, val)

    # 7. KQKRPs (Queen vs Rook + Pawns)
    if s_mm == 1 and s_q == 1 and sp == 0 and w_mm == 1 and er == 1 and ep >= 1:
        er_sq = get_lsb_index(piece_bbs[w_off + 3])
        if (rel_ek_sq // 8) >= 6 and (rel_sk_sq // 8) <= 4 and (relative_square(strong_side, er_sq) // 8) == 5:
            if (ep_bb & KING_ATTACKS[ek_sq] & PAWN_ATTACKS[weak_side, er_sq]) != np.uint64(0):
                return SCALE_FACTOR_DRAW

    return np.int32(-1)


@numba.njit(
    numba.int32(
        piece_bbs_signature, occupancy_bbs_signature, game_state_signature,
        numba.int32, numba.int32,
        numba.int32, numba.int32, numba.int32, numba.int32, numba.int32,
        numba.int32, numba.int32, numba.int32, numba.int32, numba.int32,
        numba.int64, numba.int64,
    ),
    cache=True, boundscheck=False, fastmath=True,
)
def get_endgame_scale_factor_with_counts(
    piece_bbs, occupancy_bbs, game_state, phase, eg_score,
    wp, wn, wb, wr, wq, bp, bn, bb, br, bq, wk_sq, bk_sq,
):
    w_minor_major = wn + wb + wr + wq
    b_minor_major = bn + bb + br + bq

    # Pre-determine strong side for later generic scaling
    # SF11 uses WHITE only for a strictly positive EG score; a zero score selects BLACK.
    strong_side = 0 if eg_score > 0 else 1
    pawn_count_strong = wp if strong_side == 0 else bp

    # All specialized scale-factor cases (1-7) require w_minor_major <= 1 and b_minor_major <= 1
    if w_minor_major <= 1 and b_minor_major <= 1:
        spec_sf = _get_specialized_scale_factor(
            piece_bbs, occupancy_bbs, game_state, strong_side,
            wp, wn, wb, wr, wq, bp, bn, bb, br, bq,
            w_minor_major, b_minor_major, wk_sq, bk_sq,
        )
        if spec_sf >= 0:
            return spec_sf

    # 8. material.cpp GENERAL NO-PAWN SCALING
    # SF11 material.cpp: when stronger side has no pawns and advantage <= bishop value.
    # P3b MG-threshold rewrite was reverted after match regression in long games;
    # keep the battle-tested EG-ish npm numbers co-tuned with this engine.
    # KRKB/KRKN/KQKR still short-circuit via evaluate_special_endgame before scale.
    if pawn_count_strong == 0:
        npm_w = wn * 310 + wb * 340 + wr * 530 + wq * 950
        npm_b = bn * 310 + bb * 340 + br * 530 + bq * 950
        npm_strong = npm_w if strong_side == 0 else npm_b
        npm_weak = npm_b if strong_side == 0 else npm_w
        if npm_strong - npm_weak <= 340:  # advantage <= ~Bishop
            if npm_strong < 530:  # weaker than a rook: pure minor → draw
                return SCALE_FACTOR_DRAW
            elif npm_weak <= 340:  # weak side only a minor: sf=4
                return 4
            else:  # near-symmetric majors (e.g. KRKR): sf=14
                return 14

    # 9. GENERAL OCB & PAWN COUNT SCALING (Fall-through if no specialized scale factor was triggered)
    # SF11 evaluate.cpp scale_factor() lines 732-751
    is_ocb = False
    if wb == 1 and bb == 1:
        wb_sq = get_lsb_index(piece_bbs[2])
        bb_sq = get_lsb_index(piece_bbs[8])
        if opposite_colors(wb_sq, bb_sq):
            is_ocb = True

    sf = SCALE_FACTOR_NORMAL  # 64

    if is_ocb and wn == 0 and bn == 0 and wr == 0 and br == 0 and wq == 0 and bq == 0:
        # Pure OCB: no other pieces except kings, opposite-colored bishops and pawns
        sf = 22
    else:
        # General pawn count scaling: multiplier is 2 if opposite-colored bishops exist, 7 otherwise
        mult = 2 if is_ocb else 7
        sf = min(sf, 36 + mult * pawn_count_strong)

    # 50-move rule decay (halfmove clock is game_state[3])
    rule50 = int(game_state[3])
    if rule50 > 12:
        sf = max(0, sf - (rule50 - 12) // 4)

    return sf


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def get_endgame_scale_factor(piece_bbs, occupancy_bbs, game_state, phase, eg_score):
    return get_endgame_scale_factor_with_counts(
        piece_bbs, occupancy_bbs, game_state, phase, eg_score,
        count_bits(piece_bbs[0]), count_bits(piece_bbs[1]), count_bits(piece_bbs[2]),
        count_bits(piece_bbs[3]), count_bits(piece_bbs[4]),
        count_bits(piece_bbs[6]), count_bits(piece_bbs[7]), count_bits(piece_bbs[8]),
        count_bits(piece_bbs[9]), count_bits(piece_bbs[10]),
        get_lsb_index(piece_bbs[5]), get_lsb_index(piece_bbs[11]),
    )
