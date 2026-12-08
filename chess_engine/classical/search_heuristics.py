"""Search move ordering, gravity histories, LMR reduction, and repetition / Cuckoo detection."""
import numba
import numpy as np

from chess_engine.classical.move import (
    get_to_square, get_from_square, get_special_move_flag, get_promotion_piece,
    SPECIAL_MOVE_FLAG_EN_PASSANT, SPECIAL_MOVE_FLAG_PROMOTION,
)
from chess_engine.classical.constants import (
    SCORE_TT_MOVE, BB_SQUARES, NO_MOVE,
    CAPTURE_ORDER_VICTIM_MULT, CAPTURE_ORDER_AGGRESSOR_MULT,
    HISTORY_MAX_MAIN, HISTORY_MAX_BUTTERFLY, HISTORY_MAX_CAPTURE, HISTORY_MAX_CONTINUATION,
    HISTORY_MAX_PAWN, HISTORY_WEIGHT_MAIN, HISTORY_WEIGHT_CONT_1,
    HISTORY_WEIGHT_CONT_2, HISTORY_WEIGHT_CONT_3, HISTORY_WEIGHT_CONT_4, HISTORY_WEIGHT_CONT_5,
    ORDERING_WEIGHT_MAIN, ORDERING_WEIGHT_PAWN, ORDERING_WEIGHT_BUTTERFLY,
    ORDERING_WEIGHT_CONT_1, ORDERING_WEIGHT_CONT_2, ORDERING_WEIGHT_CONT_3,
    ORDERING_WEIGHT_CONT_4, ORDERING_WEIGHT_CONT_5,
    REDUCTIONS, CHECK_BONUS, WHITE, NOT_A_FILE, NOT_H_FILE,
    KNIGHT, BISHOP, ROOK, QUEEN, PAWN, MG_MATERIAL_VALUES,
    HISTORY_PAWN_BONUS_NUM, HISTORY_PAWN_MALUS_NUM, HISTORY_PAWN_SCALE_DEN,
    HISTORY_PAWN_MALUS_THRESHOLD, ENABLE_CHECK_SEE_GATE,
    LPH_ORDER_SCALE, QUIET_THREAT_BY_LESSER_MULT,
    QUIET_ORDER_KILLER_1, QUIET_ORDER_COUNTER, CHECK_SEE_THRESHOLD,
    LOW_PLY_HISTORY_SIZE, LOW_PLY_HISTORY_MASK, LOW_PLY_HISTORY_MAX,
    HISTORY_LPH_SCALE_NUM, HISTORY_LPH_SCALE_DEN,
    LMR_REDUCTION_BASE_ADD, LMR_NOT_IMP_DEN, LMR_NOT_IMP_NUM,
    LMR_TABLE_SCALE_PERCENT, PAWN_KEY_INDEX, PAWN_HISTORY_MASK,
    QS_EVASION_CAPTURE_BUCKET, QS_EVASION_QUIET_CLAMP,
)
from chess_engine.classical.see import _see_ge_jit
from chess_engine.classical.bitboard_utils import get_lsb_index, SQUARES_BETWEEN, mb_get
from chess_engine.classical.zobrist import CUCKOO_KEYS, CUCKOO_MOVES, SIDE_TO_MOVE_KEY
from chess_engine.classical.move_generator import KNIGHT_ATTACKS, get_bishop_attacks, get_rook_attacks, PAWN_ATTACKS
from chess_engine.classical.engine_types import (
    piece_bbs_signature, occupancy_bbs_signature, game_state_signature, search_context_type,
)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def trunc_div(n, d):
    return n // d if n >= 0 else -(-n // d)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _apply_gravity(cur, bonus, limit):
    cb = min(max(bonus, -limit), limit)
    return np.int32(cur) + cb - trunc_div(np.int32(cur) * abs(cb), limit)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def update_history(history_table, piece_type, to_square, bonus):
    """Apply gravity update to main butterfly-to history [12, 64]."""
    history_table[piece_type, to_square] = _apply_gravity(history_table[piece_type, to_square], bonus, HISTORY_MAX_MAIN)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def update_butterfly_history(butterfly_table, from_sq, to_sq, bonus):
    """Apply gravity update to from-to butterfly history [64, 64]."""
    butterfly_table[from_sq, to_sq] = _apply_gravity(butterfly_table[from_sq, to_sq], bonus, HISTORY_MAX_BUTTERFLY)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def update_capture_history(capture_history, piece_type, to_square, victim_type, bonus):
    """Apply gravity update to capture history [12, 64, 6]."""
    victim_rel = victim_type % 6
    capture_history[piece_type, to_square, victim_rel] = _apply_gravity(
        capture_history[piece_type, to_square, victim_rel], bonus, HISTORY_MAX_CAPTURE,
    )


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def capture_victim_index(victim_type):
    """Map absolute (0..11) or relative (0..5) piece id to capture-history slot 0..5."""
    return np.int8(-1) if victim_type < 0 else np.int8(victim_type % 6)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def update_pawn_history(pawn_history, pawn_key_idx, piece_type, to_square, bonus):
    """Apply asymmetric SF-scaled gravity update to pawn_history [8192, 12, 64]."""
    num = HISTORY_PAWN_BONUS_NUM if bonus > HISTORY_PAWN_MALUS_THRESHOLD else HISTORY_PAWN_MALUS_NUM
    scaled = trunc_div(bonus * num, HISTORY_PAWN_SCALE_DEN)
    pawn_history[pawn_key_idx, piece_type, to_square] = _apply_gravity(
        pawn_history[pawn_key_idx, piece_type, to_square], scaled, HISTORY_MAX_PAWN,
    )


@numba.njit(
    numba.void(search_context_type, numba.int64, numba.uint16, numba.int8, numba.uint16, numba.int8, numba.int64),
    cache=True, boundscheck=False, fastmath=True,
)
def update_continuation_history(context, ply_offset, prev_move, prev_piece, curr_move, curr_piece, bonus):
    """Apply gravity update to continuation_history [5, 12, 64, 12, 64]."""
    prev_to, curr_to = get_to_square(prev_move), get_to_square(curr_move)
    context.continuation_history[ply_offset, prev_piece, prev_to, curr_piece, curr_to] = _apply_gravity(
        context.continuation_history[ply_offset, prev_piece, prev_to, curr_piece, curr_to],
        bonus, HISTORY_MAX_CONTINUATION,
    )


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def update_continuation_histories_all(search_context, target_ply, move, piece_type, bonus):
    """Update all 5 continuation history slots (ply offsets 1, 2, 3, 4, 6) for move."""
    ss = search_context.search_stack
    for slot, back in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6)):
        if target_ply >= back:
            pm, pp = ss[target_ply - back]['move'], ss[target_ply - back]['piece']
            if pm != NO_MOVE and pp != -1:
                update_continuation_history(search_context, slot, pm, pp, move, piece_type, bonus)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def update_low_ply_history(low_ply_history, ply, move, raw_bonus):
    """Apply gravity bonus/malus to low_ply_history [5, 4096]."""
    if ply < LOW_PLY_HISTORY_SIZE:
        lph_idx = move & LOW_PLY_HISTORY_MASK
        scaled = trunc_div(raw_bonus * HISTORY_LPH_SCALE_NUM, HISTORY_LPH_SCALE_DEN)
        clamped = min(max(scaled, -LOW_PLY_HISTORY_MAX), LOW_PLY_HISTORY_MAX)
        curr = np.int32(low_ply_history[ply, lph_idx])
        low_ply_history[ply, lph_idx] = curr + clamped - trunc_div(curr * abs(clamped), LOW_PLY_HISTORY_MAX)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def update_quiet_stats_on_tt_hit(search_context, tt_move, tt_aggressor, tt_to, pawn_key_idx, tt_bonus, ply):
    """Update quiet history stats on a quiet TT fail-high cutoff."""
    update_history(search_context.history_table, tt_aggressor, tt_to, tt_bonus)
    update_butterfly_history(search_context.butterfly_history, get_from_square(tt_move), tt_to, tt_bonus)
    update_pawn_history(search_context.pawn_history, pawn_key_idx, tt_aggressor, tt_to, tt_bonus)
    update_low_ply_history(search_context.low_ply_history, ply, tt_move, tt_bonus)
    update_continuation_histories_all(search_context, ply, tt_move, tt_aggressor, tt_bonus)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _weighted_cont_sum(search_context, ply, aggressor_type, to_sq, w1, w2, w3, w4, w5, c1_floor):
    ss = search_context.search_stack
    ch = search_context.continuation_history
    s = np.int32(0)
    if ply > 0:
        pm, pp = ss[ply - 1]['move'], ss[ply - 1]['piece']
        if pm != NO_MOVE and pp != -1:
            c1 = ch[0, pp, get_to_square(pm), aggressor_type, to_sq] * w1
            s += c1_floor if c1 < c1_floor else c1
    for slot, min_p, w in ((1, 1, w2), (2, 2, w3), (3, 3, w4), (4, 5, w5)):
        if ply > min_p:
            back = slot + 1 if slot < 4 else 6
            pm, pp = ss[ply - back]['move'], ss[ply - back]['piece']
            if pm != NO_MOVE and pp != -1:
                s += ch[slot, pp, get_to_square(pm), aggressor_type, to_sq] * w
    return s


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def get_quiet_stat_score(search_context, ply, from_sq, to_sq, aggressor_type, pawn_key_idx, cont1_floor=-1000000000):
    """Compute weighted pruning quiet-stat score for (aggressor_type, from_sq, to_sq)."""
    return (
        search_context.history_table[aggressor_type, to_sq] * HISTORY_WEIGHT_MAIN
        + search_context.pawn_history[pawn_key_idx, aggressor_type, to_sq] * 2
        + search_context.butterfly_history[from_sq, to_sq]
        + _weighted_cont_sum(
            search_context, ply, aggressor_type, to_sq,
            HISTORY_WEIGHT_CONT_1, HISTORY_WEIGHT_CONT_2, HISTORY_WEIGHT_CONT_3,
            HISTORY_WEIGHT_CONT_4, HISTORY_WEIGHT_CONT_5, cont1_floor,
        )
    )


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def get_quiet_ordering_score(search_context, ply, from_sq, to_sq, aggressor_type, pawn_key_idx):
    """Compute decoupled MovePicker ordering score using ORDERING_WEIGHT_*."""
    return (
        search_context.history_table[aggressor_type, to_sq] * ORDERING_WEIGHT_MAIN
        + search_context.pawn_history[pawn_key_idx, aggressor_type, to_sq] * ORDERING_WEIGHT_PAWN
        + search_context.butterfly_history[from_sq, to_sq] * ORDERING_WEIGHT_BUTTERFLY
        + _weighted_cont_sum(
            search_context, ply, aggressor_type, to_sq,
            ORDERING_WEIGHT_CONT_1, ORDERING_WEIGHT_CONT_2, ORDERING_WEIGHT_CONT_3,
            ORDERING_WEIGHT_CONT_4, ORDERING_WEIGHT_CONT_5, -1000000000,
        )
    )


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def get_continuation_pruning_score(search_context, ply, see_piece, to_sq, pawn_key_idx):
    """Compute unweighted 1-ply + 2-ply continuation + pawn history for Step 14 pruning."""
    ss = search_context.search_stack
    ch = search_context.continuation_history
    s = np.int32(search_context.pawn_history[pawn_key_idx, see_piece, to_sq])
    if ply > 0:
        pm, pp = ss[ply - 1]['move'], ss[ply - 1]['piece']
        if pm != NO_MOVE and pp != -1:
            s += np.int32(ch[0, pp, get_to_square(pm), see_piece, to_sq])
    if ply > 1:
        pm, pp = ss[ply - 2]['move'], ss[ply - 2]['piece']
        if pm != NO_MOVE and pp != -1:
            s += np.int32(ch[1, pp, get_to_square(pm), see_piece, to_sq])
    return s


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _mvv_lva_base(game_state, opp_occ, move, to_square, from_sq, flag):
    victim_type = mb_get(game_state, to_square) if (opp_occ & BB_SQUARES[to_square]) != np.uint64(0) else np.int8(-1)
    aggressor_type = mb_get(game_state, from_sq)
    if victim_type == -1 and flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
        victim_type = np.int8(0)
    victim_rel = capture_victim_index(victim_type)
    mvv_lva = 0
    if victim_rel != -1:
        agg_rel = aggressor_type - 6 if aggressor_type >= 6 else aggressor_type
        mvv_lva = (
            CAPTURE_ORDER_VICTIM_MULT * MG_MATERIAL_VALUES[victim_rel]
            - CAPTURE_ORDER_AGGRESSOR_MULT * MG_MATERIAL_VALUES[agg_rel]
        )
    is_promo = flag == SPECIAL_MOVE_FLAG_PROMOTION
    if is_promo:
        mvv_lva += CAPTURE_ORDER_VICTIM_MULT * (MG_MATERIAL_VALUES[get_promotion_piece(move) + 1] - MG_MATERIAL_VALUES[PAWN])
    return mvv_lva, aggressor_type, victim_rel, is_promo


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def score_captures_lazy(piece_bbs, occupancy_bbs, game_state, moves, scores, start_idx, end_idx, search_context, pinned_white, pinned_black, ply):
    """Score non-evasion captures & queen promotions using MVV-LVA + capture_history."""
    opp_occ = occupancy_bbs[1 - game_state[0]]
    cap_hist = search_context.capture_history
    for i in range(start_idx, end_idx):
        move = moves[i]
        to_sq, from_sq, flag = get_to_square(move), get_from_square(move), get_special_move_flag(move)
        mvv, agg, vrel, _ = _mvv_lva_base(game_state, opp_occ, move, to_sq, from_sq, flag)
        scores[i] = mvv + cap_hist[agg, to_sq, vrel] if vrel != -1 else mvv


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def score_captures_with_tt_lazy(piece_bbs, occupancy_bbs, game_state, moves, scores, move_count, tt_move, pinned_white, pinned_black, search_context, ply):
    """Score QSearch/evasion moves (TT move, captures, promotions, clamped quiet evasions)."""
    opp_occ = occupancy_bbs[1 - game_state[0]]
    pawn_key_idx = game_state[PAWN_KEY_INDEX] & PAWN_HISTORY_MASK
    cap_hist = search_context.capture_history

    for i in range(move_count):
        move = moves[i]
        if move == tt_move:
            scores[i] = SCORE_TT_MOVE
            continue
        to_sq, from_sq, flag = get_to_square(move), get_from_square(move), get_special_move_flag(move)
        base_score, agg, vrel, is_promo = _mvv_lva_base(game_state, opp_occ, move, to_sq, from_sq, flag)
        if vrel != -1:
            base_score += QS_EVASION_CAPTURE_BUCKET + cap_hist[agg, to_sq, vrel]
        elif is_promo:
            base_score += QS_EVASION_CAPTURE_BUCKET
        elif agg >= 0:
            base_score = get_quiet_stat_score(search_context, ply, from_sq, to_sq, agg, pawn_key_idx)
            base_score = max(-QS_EVASION_QUIET_CLAMP, min(QS_EVASION_QUIET_CLAMP, base_score))
        scores[i] = base_score


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _compute_threat_by_lesser_masks(piece_bbs, side_to_move, all_occ):
    """Return (threat_pawn, threat_rook_lvl, threat_queen_lvl) opponent lesser-attacker bitboards."""
    stm_off = 0 if side_to_move == WHITE else 6
    enemy_side, enemy_off = 1 - side_to_move, 6 - stm_off
    threat_pawn = threat_rook_lvl = threat_queen_lvl = np.uint64(0)
    if (piece_bbs[stm_off + KNIGHT] | piece_bbs[stm_off + BISHOP] | piece_bbs[stm_off + ROOK] | piece_bbs[stm_off + QUEEN]) != 0:
        ep = piece_bbs[enemy_off + PAWN]
        if ep != 0:
            threat_pawn = (((ep & NOT_A_FILE) << np.uint64(7)) | ((ep & NOT_H_FILE) << np.uint64(9))) if enemy_side == WHITE else (
                ((ep & NOT_H_FILE) >> np.uint64(7)) | ((ep & NOT_A_FILE) >> np.uint64(9)))
        threat_rook_lvl = threat_pawn
        if (piece_bbs[stm_off + ROOK] | piece_bbs[stm_off + QUEEN]) != 0:
            bb = piece_bbs[enemy_off + KNIGHT]
            while bb:
                threat_rook_lvl |= KNIGHT_ATTACKS[get_lsb_index(bb)]
                bb &= bb - np.uint64(1)
            bb = piece_bbs[enemy_off + BISHOP]
            while bb:
                threat_rook_lvl |= get_bishop_attacks(get_lsb_index(bb), all_occ)
                bb &= bb - np.uint64(1)
            threat_queen_lvl = threat_rook_lvl
            if piece_bbs[stm_off + QUEEN] != 0:
                bb = piece_bbs[enemy_off + ROOK]
                while bb:
                    threat_queen_lvl |= get_rook_attacks(get_lsb_index(bb), all_occ)
                    bb &= bb - np.uint64(1)
    return threat_pawn, threat_rook_lvl, threat_queen_lvl


@numba.njit(cache=True, inline='always')
def _cont_ctx_at(ss, ply, back):
    if ply >= back:
        pm, pp = ss[ply - back]['move'], ss[ply - back]['piece']
        if pm != NO_MOVE and pp != -1:
            return True, pp, get_to_square(pm)
    return False, np.int8(0), np.uint8(0)


@numba.njit(
    numba.void(
        piece_bbs_signature, occupancy_bbs_signature, game_state_signature,
        numba.uint16[::1], numba.int32[::1], numba.int64, numba.int64,
        search_context_type, numba.int64, numba.uint16, numba.uint16, numba.uint16,
        numba.uint64, numba.uint64, numba.uint64,
        numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64,
    ),
    cache=True, boundscheck=False, fastmath=True, inline='never',
)
def _score_quiets_core(
    piece_bbs, occupancy_bbs, game_state, moves, scores, start_idx, end_idx,
    search_context, ply, killer_1, killer_2, counter_move, pawn_key_idx,
    pinned_white, pinned_black,
    check_sq_knight, check_sq_bishop, check_sq_rook, check_sq_queen, check_sq_pawn,
):
    """Score quiet moves into scores[start_idx:end_idx] using hoisted continuation/threat state."""
    if start_idx >= end_idx:
        return
    side_to_move, all_occ = game_state[0], occupancy_bbs[2]
    check_sq_computed = (
        check_sq_knight != np.uint64(0) or check_sq_bishop != np.uint64(0)
        or check_sq_rook != np.uint64(0) or check_sq_queen != np.uint64(0) or check_sq_pawn != np.uint64(0)
    )
    ss = search_context.search_stack
    has_c1, p1, to1 = _cont_ctx_at(ss, ply, 1)
    has_c2, p2, to2 = _cont_ctx_at(ss, ply, 2)
    has_c3, p3, to3 = _cont_ctx_at(ss, ply, 3)
    has_c4, p4, to4 = _cont_ctx_at(ss, ply, 4)
    has_c6, p6, to6 = _cont_ctx_at(ss, ply, 6)
    has_any_cont = has_c1 or has_c2 or has_c3 or has_c4 or has_c6

    threat_pawn, threat_rook_lvl, threat_queen_lvl = _compute_threat_by_lesser_masks(piece_bbs, side_to_move, all_occ)
    any_threat = (threat_pawn | threat_rook_lvl | threat_queen_lvl) != np.uint64(0)
    hist_tbl, pawn_hist = search_context.history_table, search_context.pawn_history
    bfly_hist, cont_hist, lph_tbl = search_context.butterfly_history, search_context.continuation_history, search_context.low_ply_history

    for i in range(start_idx, end_idx):
        move = moves[i]
        to_sq, from_sq = get_to_square(move), get_from_square(move)
        agg = mb_get(game_state, from_sq)
        rel_pt = agg - 6 if agg >= 6 else agg

        score = (
            hist_tbl[agg, to_sq] * ORDERING_WEIGHT_MAIN
            + pawn_hist[pawn_key_idx, agg, to_sq] * ORDERING_WEIGHT_PAWN
            + bfly_hist[from_sq, to_sq] * ORDERING_WEIGHT_BUTTERFLY
        )
        if has_any_cont:
            if has_c1: score += cont_hist[0, p1, to1, agg, to_sq] * ORDERING_WEIGHT_CONT_1
            if has_c2: score += cont_hist[1, p2, to2, agg, to_sq] * ORDERING_WEIGHT_CONT_2
            if has_c3: score += cont_hist[2, p3, to3, agg, to_sq] * ORDERING_WEIGHT_CONT_3
            if has_c4: score += cont_hist[3, p4, to4, agg, to_sq] * ORDERING_WEIGHT_CONT_4
            if has_c6: score += cont_hist[4, p6, to6, agg, to_sq] * ORDERING_WEIGHT_CONT_5

        if ply < LOW_PLY_HISTORY_SIZE:
            lph_score = lph_tbl[ply, move & LOW_PLY_HISTORY_MASK]
            if ply == 0:
                score += LPH_ORDER_SCALE * lph_score
            else:
                score += LPH_ORDER_SCALE * lph_score // (1 + ply)

        if move == killer_1:
            score += QUIET_ORDER_KILLER_1
        elif move == killer_2:
            score += (QUIET_ORDER_KILLER_1 + QUIET_ORDER_COUNTER) // 2
        elif move == counter_move:
            score += QUIET_ORDER_COUNTER
        else:
            if not check_sq_computed:
                enemy_king_sq = get_lsb_index(piece_bbs[11] if side_to_move == 0 else piece_bbs[5])
                check_sq_knight = KNIGHT_ATTACKS[enemy_king_sq]
                check_sq_bishop = get_bishop_attacks(enemy_king_sq, all_occ)
                check_sq_rook = get_rook_attacks(enemy_king_sq, all_occ)
                check_sq_queen = check_sq_bishop | check_sq_rook
                check_sq_pawn = PAWN_ATTACKS[side_to_move, enemy_king_sq]
                check_sq_computed = True
            to_bb = BB_SQUARES[to_sq]
            if rel_pt == KNIGHT: is_chk = (check_sq_knight & to_bb) != 0
            elif rel_pt == BISHOP: is_chk = (check_sq_bishop & to_bb) != 0
            elif rel_pt == ROOK: is_chk = (check_sq_rook & to_bb) != 0
            elif rel_pt == QUEEN: is_chk = (check_sq_queen & to_bb) != 0
            elif rel_pt == PAWN: is_chk = (check_sq_pawn & to_bb) != 0
            else: is_chk = False
            if is_chk and (
                (not ENABLE_CHECK_SEE_GATE)
                or _see_ge_jit(
                    piece_bbs, occupancy_bbs, int(side_to_move), int(from_sq), int(to_sq),
                    int(CHECK_SEE_THRESHOLD), pinned_white, pinned_black, int(agg), -2, int(QUEEN),
                )
            ):
                score += CHECK_BONUS

        if any_threat and KNIGHT <= rel_pt <= QUEEN:
            threat_bb = threat_rook_lvl if rel_pt == ROOK else (threat_queen_lvl if rel_pt == QUEEN else threat_pawn)
            if threat_bb != 0:
                from_t = 1 if (threat_bb & BB_SQUARES[from_sq]) != 0 else 0
                to_t = 1 if (threat_bb & BB_SQUARES[to_sq]) != 0 else 0
                if from_t != to_t:
                    score += int(MG_MATERIAL_VALUES[rel_pt]) * QUIET_THREAT_BY_LESSER_MULT * (from_t - to_t)

        scores[i] = score


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def score_quiets(
    piece_bbs, occupancy_bbs, game_state, moves, scores, start_idx, end_idx,
    search_context, ply, killer_1, killer_2, counter_move, pawn_key_idx,
    pinned_white, pinned_black,
    check_sq_knight=np.uint64(0), check_sq_bishop=np.uint64(0),
    check_sq_rook=np.uint64(0), check_sq_queen=np.uint64(0), check_sq_pawn=np.uint64(0),
):
    """Coercion stub delegating to single-overload _score_quiets_core."""
    _score_quiets_core(
        piece_bbs, occupancy_bbs, game_state, moves, scores,
        np.int64(start_idx), np.int64(end_idx), search_context, np.int64(ply),
        np.uint16(killer_1), np.uint16(killer_2), np.uint16(counter_move),
        np.uint64(pawn_key_idx), np.uint64(pinned_white), np.uint64(pinned_black),
        np.uint64(check_sq_knight), np.uint64(check_sq_bishop),
        np.uint64(check_sq_rook), np.uint64(check_sq_queen), np.uint64(check_sq_pawn),
    )


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def compute_lmr_reduction_1024(depth, move_count, improving, table_scale_pct=LMR_TABLE_SCALE_PERCENT, not_imp_num=LMR_NOT_IMP_NUM):
    """Compute 1024-scale base LMR reduction."""
    d, mc = min(depth, 255), min(move_count, 255)
    if d < 1 or mc < 1:
        return 0
    r_scale = REDUCTIONS[d] * REDUCTIONS[mc]
    if table_scale_pct != 100:
        r_scale = r_scale * table_scale_pct // 100
    r = r_scale + LMR_REDUCTION_BASE_ADD
    if not improving:
        r += r_scale * not_imp_num // LMR_NOT_IMP_DEN
    return r


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def get_lmr_stat_score(search_context, ply, from_sq, to_sq, aggressor_type):
    """Compute simplified SF statScore (2*mainHistory + cont[0] + cont[1]) for LMR."""
    ss = search_context.search_stack
    ch = search_context.continuation_history
    score = search_context.history_table[aggressor_type, to_sq] * 2
    for slot, min_p in ((0, 0), (1, 1)):
        if ply > min_p:
            pm, pp = ss[ply - slot - 1]['move'], ss[ply - slot - 1]['piece']
            if pm != NO_MOVE and pp != -1:
                score += ch[slot, pp, get_to_square(pm), aggressor_type, to_sq]
    return score


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def partial_insertion_sort_moves(moves, scores, start_idx, end_idx, limit):
    """Sort moves with score >= limit in descending order, returning partition end index."""
    sorted_end = start_idx - 1
    for p in range(start_idx, end_idx):
        if scores[p] >= limit:
            tmp_s, tmp_m = scores[p], moves[p]
            sorted_end += 1
            if p != sorted_end:
                scores[p], moves[p] = scores[sorted_end], moves[sorted_end]
            q = sorted_end
            while q > start_idx and scores[q - 1] < tmp_s:
                scores[q], moves[q] = scores[q - 1], moves[q - 1]
                q -= 1
            scores[q], moves[q] = tmp_s, tmp_m
    return sorted_end + 1


@numba.njit(numba.boolean(numba.uint64, numba.int32, numba.int32, search_context_type), cache=True, nogil=True, boundscheck=False, fastmath=True)
def _is_repetition_jit(zobrist_key, halfmove_clock, ply, search_context):
    """Stockfish Position::is_repetition(ply) alignment (2-fold in-tree, 3-fold across root)."""
    if halfmove_clock < 2:
        return False
    ss = search_context.search_stack
    min_ply = max(0, ply - halfmove_clock)
    root_hit, i = 0, ply - 2
    while i >= min_ply:
        if ss[i + 1]['move'] == NO_MOVE or ss[i]['move'] == NO_MOVE:
            return False
        if ss[i]['ply_hash'] == zobrist_key:
            if i > 0:
                return True
            root_hit += 1
        i -= 2

    hist_to_check = halfmove_clock - ply
    if hist_to_check < 1 or ((ply & 1) != 0 and ss[0]['move'] == NO_MOVE):
        return False
    prior_hits, count = root_hit, search_context.game_history_count
    start_idx = count - (2 if (ply & 1) != 0 else 3)
    end_idx = max(0, count - hist_to_check - 1)
    for j in range(start_idx, end_idx - 1, -2):
        if search_context.game_history[j] == zobrist_key:
            prior_hits += 1
            if prior_hits >= 2:
                return True
    return False


@numba.njit(
    numba.boolean(occupancy_bbs_signature, numba.uint64, numba.uint64, numba.int32, numba.int32, search_context_type),
    cache=True, nogil=True, boundscheck=False, fastmath=True,
)
def _has_upcoming_repetition_jit(occupancy_bbs, side_to_move, zobrist_key, halfmove_clock, ply, search_context):
    """Cuckoo upcoming repetition detection (SF19 Position::upcoming_repetition)."""
    if halfmove_clock < 3 or ply <= 0:
        return False
    count = min(int(search_context.game_history_count), len(search_context.game_history))
    max_dist = ply + (count - 1) if count > 1 else ply
    end = halfmove_clock if halfmove_clock < max_dist else max_dist
    if end < 3:
        return False

    ss = search_context.search_stack
    if ss[ply - 1]['move'] == NO_MOVE:
        return False
    other = zobrist_key ^ ss[ply - 1]['ply_hash'] ^ SIDE_TO_MOVE_KEY
    all_occ, our_occ = occupancy_bbs[0] | occupancy_bbs[1], occupancy_bbs[side_to_move]

    i = 3
    while i <= end:
        d1 = i - 1
        if d1 <= ply:
            if ss[ply - d1]['move'] == NO_MOVE:
                return False
            k1 = ss[ply - d1]['ply_hash']
        else:
            k1 = search_context.game_history[count - 1 - (d1 - ply)]
        if i <= ply:
            if ss[ply - i]['move'] == NO_MOVE:
                return False
            k2 = ss[ply - i]['ply_hash']
        else:
            k2 = search_context.game_history[count - 1 - (i - ply)]

        other ^= k1 ^ k2 ^ SIDE_TO_MOVE_KEY
        if other != np.uint64(0):
            i += 2
            continue

        move_key = zobrist_key ^ k2
        j = int(move_key & np.uint64(0x1FFF))
        if CUCKOO_KEYS[j] != move_key:
            j = int((move_key >> np.uint64(16)) & np.uint64(0x1FFF))
        if CUCKOO_KEYS[j] == move_key:
            mv = CUCKOO_MOVES[j]
            s1, s2 = get_from_square(mv), get_to_square(mv)
            if (SQUARES_BETWEEN[s1, s2] & all_occ) == np.uint64(0) and (our_occ & (BB_SQUARES[s1] | BB_SQUARES[s2])) != np.uint64(0):
                if ply > i:
                    return True
                if count > 0:
                    start_k = (count - 1) if ((i - ply) & 1) == 0 else (count - 2)
                    min_k = max(0, count - 1 - (halfmove_clock - ply))
                    hits = 0
                    for k in range(start_k, min_k - 1, -2):
                        if search_context.game_history[k] == k2:
                            hits += 1
                            if hits >= 2:
                                return True
        i += 2
    return False
