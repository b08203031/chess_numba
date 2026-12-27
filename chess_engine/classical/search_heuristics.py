"""Search move ordering, gravity histories, LMR reduction, and repetition / Cuckoo detection."""
import numba
import numpy as np

from chess_engine.classical.move import (get_to_square, get_from_square, get_special_move_flag, get_promotion_piece, SPECIAL_MOVE_FLAG_EN_PASSANT, SPECIAL_MOVE_FLAG_PROMOTION)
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
    TUNE_ORDER_KILLER_1, TUNE_ORDER_COUNTER, TUNE_CHECK_SEE_THR,
    LOW_PLY_HISTORY_SIZE, LOW_PLY_HISTORY_MOVE_SLOTS, LOW_PLY_HISTORY_MASK, LOW_PLY_HISTORY_MAX,
    HISTORY_LPH_SCALE_NUM, HISTORY_LPH_SCALE_DEN,
    LMR_REDUCTION_BASE_ADD, LMR_NOT_IMP_DEN, LMR_NOT_IMP_NUM,
    LMR_TABLE_SCALE_PERCENT, PAWN_KEY_INDEX, PAWN_HISTORY_MASK,
    QS_EVASION_CAPTURE_BUCKET, QS_EVASION_QUIET_CLAMP,
)
from chess_engine.classical.see import _see_ge_ptr
from chess_engine.classical.bitboard_utils import get_lsb_index, SQUARES_BETWEEN, mb_get_ptr, _ld_sq_between
from chess_engine.classical.zobrist import CUCKOO_KEYS, CUCKOO_MOVES, SIDE_TO_MOVE_KEY, _ld_cuckoo_key, _ld_cuckoo_move
from chess_engine.classical.move_generator import KNIGHT_ATTACKS, get_bishop_attacks, get_rook_attacks, PAWN_ATTACKS, _ld_knight_att, _ld_pawn_att
from chess_engine.classical.engine_types import (
    piece_bbs_signature, occupancy_bbs_signature, game_state_signature, search_context_type,
    _pb, _ob, _gs, _ptrs, _ctx_ss, _ctx_tune, int_to_ptr, array_data_ptr, as_ctx_ptr, njit_sig,
    make_direct_sym_caller, register_shared_table, make_sym_loader_1d, _ld_mg_mat, _ld_reduction, _ld_bb_sq,
    RP_HIST, RP_GHIST, RP_SS, RP_CONT_HIST, RP_LPH, RP_PAWN_HIST, RP_BFLY, RP_CAP_HIST,
    RP_GHIST_COUNT, RP_ZERO_CONT, RP_PAWN_DIRTY, RP_PAWN_BG, PAWN_HIST_UNINIT, FN_SCORE_QUIETS,
)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def trunc_div(n, d):
    return n // d if n >= 0 else -(-n // d)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _apply_gravity(cur, bonus, limit):
    cb = min(max(bonus, -limit), limit)
    return np.int32(cur) + cb - trunc_div(np.int32(cur) * abs(cb), limit)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def update_history(history_table, piece_type, to_square, bonus):
    """Apply gravity update to main butterfly-to history [12, 64]."""
    history_table[piece_type, to_square] = _apply_gravity(history_table[piece_type, to_square], bonus, HISTORY_MAX_MAIN)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def update_butterfly_history(butterfly_table, from_sq, to_sq, bonus):
    """Apply gravity update to from-to butterfly history [64, 64]."""
    butterfly_table[from_sq, to_sq] = _apply_gravity(butterfly_table[from_sq, to_sq], bonus, HISTORY_MAX_BUTTERFLY)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def update_capture_history(capture_history, piece_type, to_square, victim_type, bonus):
    """Apply gravity update to capture history [12, 64, 6]."""
    victim_rel = victim_type - 6 if victim_type >= 6 else victim_type
    capture_history[piece_type, to_square, victim_rel] = _apply_gravity(capture_history[piece_type, to_square, victim_rel], bonus, HISTORY_MAX_CAPTURE)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def capture_victim_index(victim_type):
    """Map absolute (0..11) or relative (0..5) piece id to capture-history slot 0..5."""
    return np.int8(-1) if victim_type < 0 else np.int8(victim_type - 6 if victim_type >= 6 else victim_type)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def update_pawn_history(pawn_history, pawn_key_idx, piece_type, to_square, bonus):
    """Apply asymmetric SF-scaled gravity update to pawn_history [8192, 12, 64]."""
    num = HISTORY_PAWN_BONUS_NUM if bonus > HISTORY_PAWN_MALUS_THRESHOLD else HISTORY_PAWN_MALUS_NUM
    scaled = trunc_div(bonus * num, HISTORY_PAWN_SCALE_DEN)
    pawn_history[pawn_key_idx, piece_type, to_square] = _apply_gravity(pawn_history[pawn_key_idx, piece_type, to_square], scaled, HISTORY_MAX_PAWN)


@numba.njit(numba.void(search_context_type, numba.int64, numba.uint16, numba.int8, numba.uint16, numba.int8, numba.int64), cache=True, boundscheck=False, fastmath=True)
def update_continuation_history(context, ply_offset, prev_move, prev_piece, curr_move, curr_piece, bonus):
    """Apply gravity update to continuation_history [5, 12, 64, 12, 64]."""
    prev_to, curr_to = get_to_square(prev_move), get_to_square(curr_move)
    context.continuation_history[ply_offset, prev_piece, prev_to, curr_piece, curr_to] = _apply_gravity(context.continuation_history[ply_offset, prev_piece, prev_to, curr_piece, curr_to], bonus, HISTORY_MAX_CONTINUATION)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _cont_idx(slot, pp, pto, pt, to_sq):
    return np.int64(slot) * np.int64(589824) + ((np.int64(pp) << 6) | np.int64(pto)) * np.int64(768) + ((np.int64(pt) << 6) | np.int64(to_sq))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _pawn_hist_idx(pawn_key_idx, pt, to_sq):
    return np.int64(pawn_key_idx) * np.int64(768) + ((np.int64(pt) << 6) | np.int64(to_sq))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def read_pawn_history_raw(ptrs, pawn_key_idx, piece_type, to_square):
    dirty_u8 = int_to_ptr(ptrs[RP_PAWN_DIRTY], np.uint8)
    bg = np.int32(ptrs[RP_PAWN_BG])
    if dirty_u8[pawn_key_idx] == np.uint8(0):
        return bg
    ph_p = int_to_ptr(ptrs[RP_PAWN_HIST], np.int16)
    raw = ph_p[_pawn_hist_idx(pawn_key_idx, piece_type, to_square)]
    return bg if raw == PAWN_HIST_UNINIT else np.int32(raw)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def update_pawn_history_raw(ptrs, pawn_key_idx, piece_type, to_square, bonus):
    """Apply asymmetric SF-scaled gravity update to pawn_history with dirty-bucket tracking."""
    num = HISTORY_PAWN_BONUS_NUM if bonus > HISTORY_PAWN_MALUS_THRESHOLD else HISTORY_PAWN_MALUS_NUM
    scaled = trunc_div(bonus * num, HISTORY_PAWN_SCALE_DEN)
    ph_p = int_to_ptr(ptrs[RP_PAWN_HIST], np.int16)
    idx = _pawn_hist_idx(pawn_key_idx, piece_type, to_square)
    raw = ph_p[idx]
    cur = np.int16(ptrs[RP_PAWN_BG]) if raw == PAWN_HIST_UNINIT else raw
    ph_p[idx] = _apply_gravity(cur, scaled, HISTORY_MAX_PAWN)
    dirty_u8 = int_to_ptr(ptrs[RP_PAWN_DIRTY], np.uint8)
    if dirty_u8[pawn_key_idx] == np.uint8(0):
        dirty_u8[pawn_key_idx] = np.uint8(1)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def update_pawn_history_ptr(ph_p, pawn_key_idx, piece_type, to_square, bonus):
    """Apply asymmetric SF-scaled gravity update to raw pawn_history int16* pointer."""
    num = HISTORY_PAWN_BONUS_NUM if bonus > HISTORY_PAWN_MALUS_THRESHOLD else HISTORY_PAWN_MALUS_NUM
    scaled = trunc_div(bonus * num, HISTORY_PAWN_SCALE_DEN)
    idx = _pawn_hist_idx(pawn_key_idx, piece_type, to_square)
    ph_p[idx] = _apply_gravity(ph_p[idx], scaled, HISTORY_MAX_PAWN)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def update_continuation_histories_all_raw(ctx_ptr, target_ply, move, piece_type, bonus):
    """Zero-NRT update of all 5 continuation history slots (ply offsets 1, 2, 3, 4, 6)."""
    ptrs = _ptrs(ctx_ptr)
    ss = _ctx_ss(ptrs)
    ch_p = int_to_ptr(ptrs[RP_CONT_HIST], np.int16)
    curr_to = get_to_square(move)
    for slot, back in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6)):
        if target_ply >= back:
            pm, pp = ss[target_ply - back]['move'], ss[target_ply - back]['piece']
            if pm != NO_MOVE and pp != -1:
                idx = _cont_idx(slot, pp, get_to_square(pm), piece_type, curr_to)
                ch_p[idx] = _apply_gravity(ch_p[idx], bonus, HISTORY_MAX_CONTINUATION)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def update_continuation_histories_all(search_context, target_ply, move, piece_type, bonus):
    """Update all 5 continuation history slots (ply offsets 1, 2, 3, 4, 6) for move."""
    update_continuation_histories_all_raw(as_ctx_ptr(search_context), target_ply, move, piece_type, bonus)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def update_low_ply_history(low_ply_history, ply, move, raw_bonus):
    """Apply gravity bonus/malus to low_ply_history [5, 4096]."""
    if ply < LOW_PLY_HISTORY_SIZE:
        lph_idx = move & LOW_PLY_HISTORY_MASK
        scaled = trunc_div(raw_bonus * HISTORY_LPH_SCALE_NUM, HISTORY_LPH_SCALE_DEN)
        clamped = min(max(scaled, -LOW_PLY_HISTORY_MAX), LOW_PLY_HISTORY_MAX)
        curr = np.int32(low_ply_history[ply, lph_idx])
        low_ply_history[ply, lph_idx] = curr + clamped - trunc_div(curr * abs(clamped), LOW_PLY_HISTORY_MAX)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def update_quiet_stats_on_tt_hit_raw(ctx_ptr, tt_move, tt_aggressor, tt_to, pawn_key_idx, tt_bonus, ply):
    """Zero-NRT update of quiet history stats on a quiet TT fail-high cutoff."""
    ptrs = _ptrs(ctx_ptr)
    hist_p = int_to_ptr(ptrs[RP_HIST], np.int32)
    bfly_p = int_to_ptr(ptrs[RP_BFLY], np.int32)
    h_idx = (np.int64(tt_aggressor) << 6) | np.int64(tt_to)
    b_idx = (np.int64(get_from_square(tt_move)) << 6) | np.int64(tt_to)
    hist_p[h_idx] = _apply_gravity(hist_p[h_idx], tt_bonus, HISTORY_MAX_MAIN)
    bfly_p[b_idx] = _apply_gravity(bfly_p[b_idx], tt_bonus, HISTORY_MAX_BUTTERFLY)
    update_pawn_history_raw(ptrs, pawn_key_idx, tt_aggressor, tt_to, tt_bonus)
    if ply < LOW_PLY_HISTORY_SIZE:
        lph_p = int_to_ptr(ptrs[RP_LPH], np.int16)
        l_idx = np.int64(ply) * np.int64(LOW_PLY_HISTORY_MOVE_SLOTS) + np.int64(tt_move & LOW_PLY_HISTORY_MASK)
        scaled = trunc_div(tt_bonus * HISTORY_LPH_SCALE_NUM, HISTORY_LPH_SCALE_DEN)
        clamped = min(max(scaled, -LOW_PLY_HISTORY_MAX), LOW_PLY_HISTORY_MAX)
        curr = np.int32(lph_p[l_idx])
        lph_p[l_idx] = curr + clamped - trunc_div(curr * abs(clamped), LOW_PLY_HISTORY_MAX)
    update_continuation_histories_all_raw(ctx_ptr, ply, tt_move, tt_aggressor, tt_bonus)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def update_quiet_stats_on_tt_hit(search_context, tt_move, tt_aggressor, tt_to, pawn_key_idx, tt_bonus, ply):
    """Update quiet history stats on a quiet TT fail-high cutoff."""
    update_quiet_stats_on_tt_hit_raw(as_ctx_ptr(search_context), tt_move, tt_aggressor, tt_to, pawn_key_idx, tt_bonus, ply)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _weighted_cont_sum_raw(ptrs, ply, aggressor_type, to_sq, w1, w2, w3, w4, w5, c1_floor):
    ss = _ctx_ss(ptrs)
    ch_p = int_to_ptr(ptrs[RP_CONT_HIST], np.int16)
    s = np.int32(0)
    if ply > 0:
        pm, pp = ss[ply - 1]['move'], ss[ply - 1]['piece']
        if pm != NO_MOVE and pp != -1:
            c1 = ch_p[_cont_idx(0, pp, get_to_square(pm), aggressor_type, to_sq)] * w1
            s += c1_floor if c1 < c1_floor else c1
    for slot, min_p, w in ((1, 1, w2), (2, 2, w3), (3, 3, w4), (4, 5, w5)):
        if ply > min_p:
            back = slot + 1 if slot < 4 else 6
            pm, pp = ss[ply - back]['move'], ss[ply - back]['piece']
            if pm != NO_MOVE and pp != -1:
                s += ch_p[_cont_idx(slot, pp, get_to_square(pm), aggressor_type, to_sq)] * w
    return s


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def get_quiet_stat_score_raw(ctx_ptr, ply, from_sq, to_sq, aggressor_type, pawn_key_idx, cont1_floor=-1000000000):
    """Zero-NRT weighted pruning quiet-stat score."""
    ptrs = _ptrs(ctx_ptr)
    hist_p = int_to_ptr(ptrs[RP_HIST], np.int32)
    bfly_p = int_to_ptr(ptrs[RP_BFLY], np.int32)
    ph_val = read_pawn_history_raw(ptrs, pawn_key_idx, aggressor_type, to_sq)
    return (hist_p[(np.int64(aggressor_type) << 6) | np.int64(to_sq)] * HISTORY_WEIGHT_MAIN + ph_val * 2 + bfly_p[(np.int64(from_sq) << 6) | np.int64(to_sq)] + _weighted_cont_sum_raw(ptrs, ply, aggressor_type, to_sq, HISTORY_WEIGHT_CONT_1, HISTORY_WEIGHT_CONT_2, HISTORY_WEIGHT_CONT_3, HISTORY_WEIGHT_CONT_4, HISTORY_WEIGHT_CONT_5, cont1_floor))


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def get_quiet_stat_score(search_context, ply, from_sq, to_sq, aggressor_type, pawn_key_idx, cont1_floor=-1000000000):
    """Compute weighted pruning quiet-stat score for (aggressor_type, from_sq, to_sq)."""
    return get_quiet_stat_score_raw(as_ctx_ptr(search_context), ply, from_sq, to_sq, aggressor_type, pawn_key_idx, cont1_floor)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def get_continuation_pruning_score_raw(ctx_ptr, ply, see_piece, to_sq, pawn_key_idx):
    """Zero-NRT unweighted 1-ply + 2-ply continuation + pawn history for Step 14 pruning."""
    ptrs = _ptrs(ctx_ptr)
    ss = _ctx_ss(ptrs)
    ch_p = int_to_ptr(ptrs[RP_CONT_HIST], np.int16)
    s = read_pawn_history_raw(ptrs, pawn_key_idx, see_piece, to_sq)
    if ply > 0:
        pm, pp = ss[ply - 1]['move'], ss[ply - 1]['piece']
        if pm != NO_MOVE and pp != -1:
            s += np.int32(ch_p[_cont_idx(0, pp, get_to_square(pm), see_piece, to_sq)])
    if ply > 1:
        pm, pp = ss[ply - 2]['move'], ss[ply - 2]['piece']
        if pm != NO_MOVE and pp != -1:
            s += np.int32(ch_p[_cont_idx(1, pp, get_to_square(pm), see_piece, to_sq)])
    return s


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def get_continuation_pruning_score(search_context, ply, see_piece, to_sq, pawn_key_idx):
    """Compute unweighted 1-ply + 2-ply continuation + pawn history for Step 14 pruning."""
    return get_continuation_pruning_score_raw(as_ctx_ptr(search_context), ply, see_piece, to_sq, pawn_key_idx)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _mvv_lva_base(gs_ptr, move, to_square, from_sq, flag):
    victim_type = mb_get_ptr(gs_ptr, to_square)
    aggressor_type = mb_get_ptr(gs_ptr, from_sq)
    if victim_type == -1 and flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
        victim_type = np.int8(0)
    victim_rel = capture_victim_index(victim_type)
    mvv_lva = 0
    if victim_rel != -1:
        agg_rel = aggressor_type - 6 if aggressor_type >= 6 else aggressor_type
        mvv_lva = (CAPTURE_ORDER_VICTIM_MULT * _ld_mg_mat(victim_rel) - CAPTURE_ORDER_AGGRESSOR_MULT * _ld_mg_mat(agg_rel))
    is_promo = flag == SPECIAL_MOVE_FLAG_PROMOTION
    if is_promo:
        mvv_lva += CAPTURE_ORDER_VICTIM_MULT * (_ld_mg_mat(get_promotion_piece(move) + 1) - _ld_mg_mat(PAWN))
    return mvv_lva, aggressor_type, victim_rel, is_promo


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def score_captures_lazy_raw(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr, scores_row_ptr, start_idx, end_idx, ctx_ptr):
    """Zero-NRT MVV-LVA + capture_history scoring on raw pointers."""
    ptrs = _ptrs(ctx_ptr)
    moves, scores = int_to_ptr(moves_row_ptr, np.uint16), int_to_ptr(scores_row_ptr, np.int32)
    cap_hist_p = int_to_ptr(ptrs[RP_CAP_HIST], np.int32)
    for i in range(start_idx, end_idx):
        move = moves[i]
        to_sq, from_sq, flag = get_to_square(move), get_from_square(move), get_special_move_flag(move)
        mvv, agg, vrel, _ = _mvv_lva_base(gs_ptr, move, to_sq, from_sq, flag)
        scores[i] = mvv + cap_hist_p[((np.int64(agg) << 6) | np.int64(to_sq)) * 6 + np.int64(vrel)] if vrel != -1 else mvv


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def score_captures_lazy(piece_bbs, occupancy_bbs, game_state, moves, scores, start_idx, end_idx, search_context, pinned_white, pinned_black, ply):
    """Score non-evasion captures & queen promotions using MVV-LVA + capture_history."""
    score_captures_lazy_raw(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), array_data_ptr(moves), array_data_ptr(scores), start_idx, end_idx, as_ctx_ptr(search_context))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def score_captures_with_tt_lazy_raw(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr, scores_row_ptr, move_count, tt_move, ctx_ptr, ply):
    """Zero-NRT QSearch/evasion move scoring on raw pointers."""
    game_state, ptrs = int_to_ptr(gs_ptr, np.uint64), _ptrs(ctx_ptr)
    moves, scores = int_to_ptr(moves_row_ptr, np.uint16), int_to_ptr(scores_row_ptr, np.int32)
    cap_hist_p = int_to_ptr(ptrs[RP_CAP_HIST], np.int32)

    for i in range(move_count):
        move = moves[i]
        if move == tt_move:
            scores[i] = SCORE_TT_MOVE
            continue
        to_sq, from_sq, flag = get_to_square(move), get_from_square(move), get_special_move_flag(move)
        base_score, agg, vrel, is_promo = _mvv_lva_base(gs_ptr, move, to_sq, from_sq, flag)
        if vrel != -1:
            base_score += QS_EVASION_CAPTURE_BUCKET + cap_hist_p[((np.int64(agg) << 6) | np.int64(to_sq)) * 6 + np.int64(vrel)]
        elif is_promo:
            base_score += QS_EVASION_CAPTURE_BUCKET
        elif agg >= 0:
            pawn_key_idx = game_state[PAWN_KEY_INDEX] & PAWN_HISTORY_MASK
            base_score = get_quiet_stat_score_raw(ctx_ptr, ply, from_sq, to_sq, agg, pawn_key_idx)
            base_score = max(-QS_EVASION_QUIET_CLAMP, min(QS_EVASION_QUIET_CLAMP, base_score))
        scores[i] = base_score


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def score_captures_with_tt_lazy(piece_bbs, occupancy_bbs, game_state, moves, scores, move_count, tt_move, pinned_white, pinned_black, search_context, ply):
    """Score QSearch/evasion moves (TT move, captures, promotions, clamped quiet evasions)."""
    score_captures_with_tt_lazy_raw(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), array_data_ptr(moves), array_data_ptr(scores), move_count, tt_move, as_ctx_ptr(search_context), ply)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def score_qs_captures_only_raw(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr, scores_row_ptr, move_count, tt_move, ctx_ptr):
    """Zero-NRT non-check QSearch capture/promotion scorer matching score_captures_with_tt_lazy_raw."""
    ptrs = _ptrs(ctx_ptr)
    moves, scores = int_to_ptr(moves_row_ptr, np.uint16), int_to_ptr(scores_row_ptr, np.int32)
    cap_hist_p = int_to_ptr(ptrs[RP_CAP_HIST], np.int32)

    for i in range(move_count):
        move = moves[i]
        if move == tt_move:
            scores[i] = SCORE_TT_MOVE
            continue
        to_sq, from_sq, flag = get_to_square(move), get_from_square(move), get_special_move_flag(move)
        base_score, agg, vrel, is_promo = _mvv_lva_base(gs_ptr, move, to_sq, from_sq, flag)
        if vrel != -1:
            base_score += QS_EVASION_CAPTURE_BUCKET + cap_hist_p[((np.int64(agg) << 6) | np.int64(to_sq)) * 6 + np.int64(vrel)]
        elif is_promo:
            base_score += QS_EVASION_CAPTURE_BUCKET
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
            threat_pawn = (((ep & NOT_A_FILE) << np.uint64(7)) | ((ep & NOT_H_FILE) << np.uint64(9))) if enemy_side == WHITE else (((ep & NOT_H_FILE) >> np.uint64(7)) | ((ep & NOT_A_FILE) >> np.uint64(9)))
        threat_rook_lvl = threat_pawn
        if (piece_bbs[stm_off + ROOK] | piece_bbs[stm_off + QUEEN]) != 0:
            bb = piece_bbs[enemy_off + KNIGHT]
            while bb:
                threat_rook_lvl |= _ld_knight_att(get_lsb_index(bb))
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
def _cont_ptr_at(ss, ch_base, zero_addr, ply, back, slot):
    if ply >= back:
        pm, pp = ss[ply - back]['move'], ss[ply - back]['piece']
        if pm != NO_MOVE and pp != -1:
            off = np.int64(slot) * np.int64(1179648) + ((np.int64(pp) << 6) | np.int64(get_to_square(pm))) * np.int64(1536)
            return int_to_ptr(ch_base + off, np.int16)
    return int_to_ptr(zero_addr, np.int16)


_SCORE_QUIET_CHK_ARGS = (
    numba.int64, numba.int64, numba.uint64, numba.int64, numba.int64, numba.int64, numba.int64,
    numba.uint64, numba.uint64,
    numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64,
    numba.int64,
)
_call_score_quiet_chk_sym = make_direct_sym_caller("chess_fn_score_quiet_chk", numba.int32, _SCORE_QUIET_CHK_ARGS)


@njit_sig(numba.int32(*_SCORE_QUIET_CHK_ARGS), fn_sym="chess_fn_score_quiet_chk", cache=True, boundscheck=False, fastmath=True, inline='never')
def _score_quiet_check_bonus_ptr(
    pb_ptr, ob_ptr, side_to_move, from_sq, to_sq, rel_pt, agg,
    pinned_white, pinned_black,
    check_sq_knight, check_sq_bishop, check_sq_rook, check_sq_queen, check_sq_pawn,
    check_see_thr,
):
    """Out-of-line check-giving quiet verification + SEE gate keeping main scorer call-free."""
    to_bb = np.uint64(1) << np.uint64(to_sq)
    if rel_pt == KNIGHT: is_chk = (check_sq_knight & to_bb) != 0
    elif rel_pt == BISHOP: is_chk = (check_sq_bishop & to_bb) != 0
    elif rel_pt == ROOK: is_chk = (check_sq_rook & to_bb) != 0
    elif rel_pt == QUEEN: is_chk = (check_sq_queen & to_bb) != 0
    elif rel_pt == PAWN: is_chk = (check_sq_pawn & to_bb) != 0
    else: is_chk = False
    if is_chk and ((not ENABLE_CHECK_SEE_GATE) or _see_ge_ptr(pb_ptr, ob_ptr, int(side_to_move), int(from_sq), int(to_sq), int(check_see_thr), pinned_white, pinned_black, int(agg), -2, int(QUEEN))):
        return np.int32(CHECK_BONUS)
    return np.int32(0)


# Exact floor-division magic constants for signed int16 LPH scaling:
# ((v * mul + bias) >> 24) == (LPH_ORDER_SCALE * v) // d for d in {1..5}.
_LPH_SHIFT = 24
_LPH_MAX_ABS = 32768 * abs(int(LPH_ORDER_SCALE))


def _lph_magic(divisor):
    k = _LPH_MAX_ABS // divisor + 1
    m = ((1 << _LPH_SHIFT) + divisor - 1) // divisor
    return int(LPH_ORDER_SCALE) * m, k * divisor * m - (k << _LPH_SHIFT)


_LPH_MUL_1, _LPH_BIAS_1 = _lph_magic(1)
_LPH_MUL_2, _LPH_BIAS_2 = _lph_magic(2)
_LPH_MUL_3, _LPH_BIAS_3 = _lph_magic(3)
_LPH_MUL_4, _LPH_BIAS_4 = _lph_magic(4)
_LPH_MUL_5, _LPH_BIAS_5 = _lph_magic(5)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _score_one_quiet_core(
    move, gs_ptr, hist_p, ph_p, ph_bg, ph_is_dirty, bfly_p, ch0_p, ch1_p, ch2_p, ch3_p, ch4_p,
    lph_score, killer_1, killer_2, counter_move,
    pb_ptr, ob_ptr, side_to_move, pinned_white, pinned_black,
    checks, threat_pawn, threat_rook_lvl, threat_queen_lvl, has_threat, t,
):
    """Score one quiet move with precomputed LPH bonus, inline check filter, and out-of-line check SEE."""
    check_sq_all, check_sq_knight, check_sq_bishop, check_sq_rook, check_sq_queen, check_sq_pawn = checks
    to_sq, from_sq = get_to_square(move), get_from_square(move)
    agg = mb_get_ptr(gs_ptr, from_sq)
    rel_pt = agg - 6 if agg >= 6 else agg
    agg_to = (np.int64(agg) << 6) | np.int64(to_sq)
    if ph_is_dirty:
        raw_ph = ph_p[agg_to]
        ph_val = ph_bg if raw_ph == PAWN_HIST_UNINIT else np.int32(raw_ph)
    else:
        ph_val = ph_bg
    score = (
        hist_p[agg_to] * ORDERING_WEIGHT_MAIN
        + ph_val * ORDERING_WEIGHT_PAWN
        + bfly_p[(np.int64(from_sq) << 6) | np.int64(to_sq)] * ORDERING_WEIGHT_BUTTERFLY
        + ch0_p[agg_to] * ORDERING_WEIGHT_CONT_1
        + ch1_p[agg_to] * ORDERING_WEIGHT_CONT_2
        + ch2_p[agg_to] * ORDERING_WEIGHT_CONT_3
        + ch3_p[agg_to] * ORDERING_WEIGHT_CONT_4
        + ch4_p[agg_to] * ORDERING_WEIGHT_CONT_5
        + lph_score
    )
    to_bb = np.uint64(1) << np.uint64(to_sq)
    if move == killer_1 or move == killer_2 or move == counter_move:
        if move == killer_1:
            score += int(t[TUNE_ORDER_KILLER_1])
        elif move == killer_2:
            score += (int(t[TUNE_ORDER_KILLER_1]) + int(t[TUNE_ORDER_COUNTER])) // 2
        else:
            score += int(t[TUNE_ORDER_COUNTER])
    elif (check_sq_all & to_bb) != np.uint64(0):
        if rel_pt == KNIGHT: is_chk = (check_sq_knight & to_bb) != np.uint64(0)
        elif rel_pt == BISHOP: is_chk = (check_sq_bishop & to_bb) != np.uint64(0)
        elif rel_pt == ROOK: is_chk = (check_sq_rook & to_bb) != np.uint64(0)
        elif rel_pt == QUEEN: is_chk = (check_sq_queen & to_bb) != np.uint64(0)
        elif rel_pt == PAWN: is_chk = (check_sq_pawn & to_bb) != np.uint64(0)
        else: is_chk = False
        if is_chk:
            score += _call_score_quiet_chk_sym(
                pb_ptr, ob_ptr, side_to_move, np.int64(from_sq), np.int64(to_sq), np.int64(rel_pt), np.int64(agg),
                pinned_white, pinned_black,
                check_sq_knight, check_sq_bishop, check_sq_rook, check_sq_queen, check_sq_pawn,
                np.int64(t[TUNE_CHECK_SEE_THR]),
            )
    if has_threat and KNIGHT <= rel_pt <= QUEEN:
        threat_bb = threat_rook_lvl if rel_pt == ROOK else (threat_queen_lvl if rel_pt == QUEEN else threat_pawn)
        from_bb = np.uint64(1) << np.uint64(from_sq)
        if (threat_bb & (from_bb | to_bb)) != np.uint64(0):
            from_t = 1 if (threat_bb & from_bb) != np.uint64(0) else 0
            to_t = 1 if (threat_bb & to_bb) != np.uint64(0) else 0
            if from_t != to_t:
                score += int(_ld_mg_mat(rel_pt)) * QUIET_THREAT_BY_LESSER_MULT * (from_t - to_t)
    return np.int32(score)


_SCORE_QUIETS_ARGS = (numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.uint16, numba.uint16, numba.uint16, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64)
_call_score_quiets_sym = make_direct_sym_caller("chess_fn_score_quiets", numba.void, _SCORE_QUIETS_ARGS)


@njit_sig(numba.void(*_SCORE_QUIETS_ARGS), fn_slot=FN_SCORE_QUIETS, fn_sym="chess_fn_score_quiets", cache=True, boundscheck=False, fastmath=True, inline='never')
def _score_quiets_raw(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr, scores_row_ptr, start_idx, end_idx, ctx_ptr, ply, killer_1, killer_2, counter_move, pawn_key_idx, pinned_white, pinned_black, check_sq_knight, check_sq_bishop, check_sq_rook, check_sq_queen, check_sq_pawn):
    """Zero-NRT quiet move scorer with hoisted continuation/threat pointers and division-free LPH."""
    if start_idx >= end_idx: return
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    moves, scores = int_to_ptr(moves_row_ptr, np.uint16), int_to_ptr(scores_row_ptr, np.int32)
    ptrs = _ptrs(ctx_ptr)
    side_to_move, all_occ = game_state[0], occupancy_bbs[2]
    check_sq_all = check_sq_knight | check_sq_bishop | check_sq_rook | check_sq_queen | check_sq_pawn
    if check_sq_all == np.uint64(0):
        enemy_king_sq = get_lsb_index(piece_bbs[11] if side_to_move == 0 else piece_bbs[5])
        check_sq_knight = _ld_knight_att(enemy_king_sq)
        check_sq_bishop = get_bishop_attacks(enemy_king_sq, all_occ)
        check_sq_rook = get_rook_attacks(enemy_king_sq, all_occ)
        check_sq_queen = check_sq_bishop | check_sq_rook
        check_sq_pawn = _ld_pawn_att(side_to_move, enemy_king_sq)
        check_sq_all = check_sq_knight | check_sq_bishop | check_sq_rook | check_sq_queen | check_sq_pawn

    ss, ch_base, zero_addr = _ctx_ss(ptrs), ptrs[RP_CONT_HIST], ptrs[RP_ZERO_CONT]
    ch0_p = _cont_ptr_at(ss, ch_base, zero_addr, ply, 1, 0)
    ch1_p = _cont_ptr_at(ss, ch_base, zero_addr, ply, 2, 1)
    ch2_p = _cont_ptr_at(ss, ch_base, zero_addr, ply, 3, 2)
    ch3_p = _cont_ptr_at(ss, ch_base, zero_addr, ply, 4, 3)
    ch4_p = _cont_ptr_at(ss, ch_base, zero_addr, ply, 6, 4)

    threat_pawn, threat_rook_lvl, threat_queen_lvl = _compute_threat_by_lesser_masks(piece_bbs, side_to_move, all_occ)
    has_threat = (threat_pawn | threat_rook_lvl | threat_queen_lvl) != np.uint64(0)
    hist_p = int_to_ptr(ptrs[RP_HIST], np.int32)
    bfly_p = int_to_ptr(ptrs[RP_BFLY], np.int32)
    ph_p = int_to_ptr(ptrs[RP_PAWN_HIST] + np.int64(pawn_key_idx) * np.int64(1536), np.int16)
    ph_is_dirty = int_to_ptr(ptrs[RP_PAWN_DIRTY], np.uint8)[pawn_key_idx] != np.uint8(0)
    ph_bg = np.int32(ptrs[RP_PAWN_BG])
    t = _ctx_tune(ptrs)
    in_lph = 0 <= ply < LOW_PLY_HISTORY_SIZE
    lph_p = int_to_ptr(ptrs[RP_LPH] + (np.int64(ply) * np.int64(LOW_PLY_HISTORY_MOVE_SLOTS * 2) if in_lph else np.int64(0)), np.int16)

    checks = (check_sq_all, check_sq_knight, check_sq_bishop, check_sq_rook, check_sq_queen, check_sq_pawn)
    if not in_lph:
        for i in range(start_idx, end_idx):
            scores[i] = _score_one_quiet_core(
                moves[i], gs_ptr, hist_p, ph_p, ph_bg, ph_is_dirty, bfly_p, ch0_p, ch1_p, ch2_p, ch3_p, ch4_p,
                np.int32(0), killer_1, killer_2, counter_move,
                pb_ptr, ob_ptr, side_to_move, pinned_white, pinned_black,
                checks, threat_pawn, threat_rook_lvl, threat_queen_lvl, has_threat, t,
            )
    else:
        if ply == 0:
            lph_mul, lph_bias = np.int64(_LPH_MUL_1), np.int64(_LPH_BIAS_1)
        elif ply == 1:
            lph_mul, lph_bias = np.int64(_LPH_MUL_2), np.int64(_LPH_BIAS_2)
        elif ply == 2:
            lph_mul, lph_bias = np.int64(_LPH_MUL_3), np.int64(_LPH_BIAS_3)
        elif ply == 3:
            lph_mul, lph_bias = np.int64(_LPH_MUL_4), np.int64(_LPH_BIAS_4)
        else:
            lph_mul, lph_bias = np.int64(_LPH_MUL_5), np.int64(_LPH_BIAS_5)
        for i in range(start_idx, end_idx):
            move = moves[i]
            lph_t = np.int32((np.int64(lph_p[move & LOW_PLY_HISTORY_MASK]) * lph_mul + lph_bias) >> np.int64(_LPH_SHIFT))
            scores[i] = _score_one_quiet_core(
                move, gs_ptr, hist_p, ph_p, ph_bg, ph_is_dirty, bfly_p, ch0_p, ch1_p, ch2_p, ch3_p, ch4_p,
                lph_t, killer_1, killer_2, counter_move,
                pb_ptr, ob_ptr, side_to_move, pinned_white, pinned_black,
                checks, threat_pawn, threat_rook_lvl, threat_queen_lvl, has_threat, t,
            )


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def score_quiets(piece_bbs, occupancy_bbs, game_state, moves, scores, start_idx, end_idx, search_context, ply, killer_1, killer_2, counter_move, pawn_key_idx, pinned_white, pinned_black, check_sq_knight=np.uint64(0), check_sq_bishop=np.uint64(0), check_sq_rook=np.uint64(0), check_sq_queen=np.uint64(0), check_sq_pawn=np.uint64(0)):
    """Coercion stub delegating to zero-NRT _score_quiets_raw."""
    _call_score_quiets_sym(
        array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state),
        array_data_ptr(moves), array_data_ptr(scores),
        np.int64(start_idx), np.int64(end_idx), as_ctx_ptr(search_context), np.int64(ply),
        np.uint16(killer_1), np.uint16(killer_2), np.uint16(counter_move),
        np.uint64(pawn_key_idx), np.uint64(pinned_white), np.uint64(pinned_black),
        np.uint64(check_sq_knight), np.uint64(check_sq_bishop),
        np.uint64(check_sq_rook), np.uint64(check_sq_queen), np.uint64(check_sq_pawn),
    )


def _build_lmr_table_flat() -> np.ndarray:
    tbl = np.zeros(2 * 64 * 64, dtype=np.int16)
    red = REDUCTIONS
    for imp in (0, 1):
        base = imp * 4096
        for d in range(1, 64):
            rd = int(red[d])
            for mc in range(1, 64):
                r_scale = rd * int(red[mc])
                if LMR_TABLE_SCALE_PERCENT != 100:
                    r_scale = r_scale * int(LMR_TABLE_SCALE_PERCENT) // 100
                r = r_scale + int(LMR_REDUCTION_BASE_ADD)
                if not imp:
                    r += r_scale * int(LMR_NOT_IMP_NUM) // int(LMR_NOT_IMP_DEN)
                tbl[base + (d << 6) + mc] = np.int16(max(-32768, min(32767, r)))
    return tbl


LMR_TABLE_FLAT = _build_lmr_table_flat()
register_shared_table("chess_lmr_table_flat", LMR_TABLE_FLAT)
_ld_lmr_tbl = make_sym_loader_1d("chess_lmr_table_flat", numba.int16)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def compute_lmr_reduction_1024(depth, move_count, improving, table_scale_pct=LMR_TABLE_SCALE_PERCENT, not_imp_num=LMR_NOT_IMP_NUM):
    """Compute 1024-scale base LMR reduction via 16 KiB L1d LUT with formula fallback."""
    if depth < 1 or move_count < 1: return 0
    if depth < 64 and move_count < 64 and table_scale_pct == LMR_TABLE_SCALE_PERCENT and not_imp_num == LMR_NOT_IMP_NUM:
        return np.int32(_ld_lmr_tbl(((1 if improving else 0) << 12) | (depth << 6) | move_count))
    d, mc = min(depth, 255), min(move_count, 255)
    r_scale = _ld_reduction(d) * _ld_reduction(mc)
    if table_scale_pct != 100:
        r_scale = r_scale * table_scale_pct // 100
    r = r_scale + LMR_REDUCTION_BASE_ADD
    if not improving:
        r += r_scale * not_imp_num // LMR_NOT_IMP_DEN
    return r


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def get_lmr_stat_score_raw(ctx_ptr, ply, from_sq, to_sq, aggressor_type):
    """Zero-NRT simplified SF statScore for LMR."""
    ptrs = _ptrs(ctx_ptr)
    ss = _ctx_ss(ptrs)
    hist_p = int_to_ptr(ptrs[RP_HIST], np.int32)
    ch_p = int_to_ptr(ptrs[RP_CONT_HIST], np.int16)
    score = hist_p[(np.int64(aggressor_type) << 6) | np.int64(to_sq)] * 2
    for slot, min_p in ((0, 0), (1, 1)):
        if ply > min_p:
            pm, pp = ss[ply - slot - 1]['move'], ss[ply - slot - 1]['piece']
            if pm != NO_MOVE and pp != -1:
                score += ch_p[_cont_idx(slot, pp, get_to_square(pm), aggressor_type, to_sq)]
    return score


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def get_lmr_stat_score(search_context, ply, from_sq, to_sq, aggressor_type):
    """Compute simplified SF statScore (2*mainHistory + cont[0] + cont[1]) for LMR."""
    return get_lmr_stat_score_raw(as_ctx_ptr(search_context), ply, from_sq, to_sq, aggressor_type)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def partial_insertion_sort_moves_raw(moves_row_ptr, scores_row_ptr, start_idx, end_idx, limit):
    """Zero-NRT insertion sort of moves with score >= limit in descending order."""
    moves, scores = int_to_ptr(moves_row_ptr, np.uint16), int_to_ptr(scores_row_ptr, np.int32)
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


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def partial_insertion_sort_moves(moves, scores, start_idx, end_idx, limit):
    """Sort moves with score >= limit in descending order, returning partition end index."""
    return partial_insertion_sort_moves_raw(array_data_ptr(moves), array_data_ptr(scores), start_idx, end_idx, limit)


_IS_REP_ARGS = (numba.uint64, numba.int32, numba.int32, numba.int64)
_call_is_rep_sym = make_direct_sym_caller("chess_fn_is_rep", numba.boolean, _IS_REP_ARGS)


@njit_sig(numba.boolean(*_IS_REP_ARGS), fn_sym="chess_fn_is_rep", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _is_repetition_raw(zobrist_key, halfmove_clock, ply, ctx_ptr):
    """Zero-NRT Stockfish Position::is_repetition(ply) alignment."""
    if halfmove_clock < 2: return False
    ptrs = _ptrs(ctx_ptr)
    ss = _ctx_ss(ptrs)
    min_ply = max(0, ply - halfmove_clock)
    root_hit, i = 0, ply - 2
    while i >= min_ply:
        if ss[i + 1]['move'] == NO_MOVE or ss[i]['move'] == NO_MOVE: return False
        if ss[i]['ply_hash'] == zobrist_key:
            if i > 0: return True
            root_hit += 1
        i -= 2

    hist_to_check = halfmove_clock - ply
    if hist_to_check < 1 or ((ply & 1) != 0 and ss[0]['move'] == NO_MOVE): return False
    prior_hits, count = root_hit, np.int32(ptrs[RP_GHIST_COUNT])
    ghist = int_to_ptr(ptrs[RP_GHIST], np.uint64)
    start_idx = count - (2 if (ply & 1) != 0 else 3)
    end_idx = max(0, count - hist_to_check - 1)
    for j in range(start_idx, end_idx - 1, -2):
        if ghist[j] == zobrist_key:
            prior_hits += 1
            if prior_hits >= 2: return True
    return False


@njit_sig(numba.boolean(numba.uint64, numba.int32, numba.int32, search_context_type), cache=True, nogil=True, boundscheck=False, fastmath=True)
def _is_repetition_jit(zobrist_key, halfmove_clock, ply, search_context):
    """Stockfish Position::is_repetition(ply) alignment (2-fold in-tree, 3-fold across root)."""
    return _call_is_rep_sym(zobrist_key, halfmove_clock, ply, as_ctx_ptr(search_context))


_UP_REP_ARGS = (numba.int64, numba.uint64, numba.uint64, numba.int32, numba.int32, numba.int64)
_call_has_up_rep_sym = make_direct_sym_caller("chess_fn_has_up_rep", numba.boolean, _UP_REP_ARGS)


@njit_sig(numba.boolean(*_UP_REP_ARGS), fn_sym="chess_fn_has_up_rep", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _has_upcoming_repetition_raw(ob_ptr, side_to_move, zobrist_key, halfmove_clock, ply, ctx_ptr):
    """Zero-NRT Cuckoo upcoming repetition detection (SF19 Position::upcoming_repetition)."""
    if halfmove_clock < 3 or ply <= 0: return False
    ptrs = _ptrs(ctx_ptr)
    count = min(int(ptrs[RP_GHIST_COUNT]), 1024)
    max_dist = ply + (count - 1) if count > 1 else ply
    end = halfmove_clock if halfmove_clock < max_dist else max_dist
    if end < 3: return False

    ss = _ctx_ss(ptrs)
    if ss[ply - 1]['move'] == NO_MOVE: return False
    other = zobrist_key ^ ss[ply - 1]['ply_hash'] ^ SIDE_TO_MOVE_KEY
    occupancy_bbs = _ob(ob_ptr)
    ghist = int_to_ptr(ptrs[RP_GHIST], np.uint64)
    all_occ, our_occ = occupancy_bbs[0] | occupancy_bbs[1], occupancy_bbs[side_to_move]

    i = 3
    while i <= end:
        d1 = i - 1
        if d1 <= ply:
            if ss[ply - d1]['move'] == NO_MOVE: return False
            k1 = ss[ply - d1]['ply_hash']
        else:
            k1 = ghist[count - 1 - (d1 - ply)]
        if i <= ply:
            if ss[ply - i]['move'] == NO_MOVE: return False
            k2 = ss[ply - i]['ply_hash']
        else:
            k2 = ghist[count - 1 - (i - ply)]

        other ^= k1 ^ k2 ^ SIDE_TO_MOVE_KEY
        if other != np.uint64(0):
            i += 2
            continue

        move_key = zobrist_key ^ k2
        j = int(move_key & np.uint64(0x1FFF))
        if _ld_cuckoo_key(j) != move_key:
            j = int((move_key >> np.uint64(16)) & np.uint64(0x1FFF))
        if _ld_cuckoo_key(j) == move_key:
            mv = _ld_cuckoo_move(j)
            s1, s2 = get_from_square(mv), get_to_square(mv)
            if (_ld_sq_between(s1, s2) & all_occ) == np.uint64(0) and (our_occ & ((np.uint64(1) << np.uint64(s1)) | (np.uint64(1) << np.uint64(s2)))) != np.uint64(0):
                if ply > i: return True
                if count > 0:
                    start_k = (count - 1) if ((i - ply) & 1) == 0 else (count - 2)
                    min_k = max(0, count - 1 - (halfmove_clock - ply))
                    hits = 0
                    for k in range(start_k, min_k - 1, -2):
                        if ghist[k] == k2:
                            hits += 1
                            if hits >= 2: return True
        i += 2
    return False


@njit_sig(numba.boolean(occupancy_bbs_signature, numba.uint64, numba.uint64, numba.int32, numba.int32, search_context_type), cache=True, nogil=True, boundscheck=False, fastmath=True)
def _has_upcoming_repetition_jit(occupancy_bbs, side_to_move, zobrist_key, halfmove_clock, ply, search_context):
    """Cuckoo upcoming repetition detection (SF19 Position::upcoming_repetition)."""
    return _call_has_up_rep_sym(array_data_ptr(occupancy_bbs), side_to_move, zobrist_key, halfmove_clock, ply, as_ctx_ptr(search_context))
