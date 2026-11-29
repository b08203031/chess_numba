# chess_engine/classical/search.py
from collections import OrderedDict
import time
import numba
import numpy as np
import threading

from chess_engine.classical_old.evaluation import _evaluate_position_jit

from chess_engine.classical_old.move_generator import (
    _is_in_check_jit, has_sufficient_material,
    generate_pseudo_legal_moves_buffer, generate_pseudo_legal_captures_buffer,
    generate_pseudo_legal_quiets_buffer, generate_legal_moves,
    is_square_attacked, is_square_attacked_with_occ, is_move_pseudo_legal,
    get_blockers_for_king,
    PAWN_ATTACKS, KNIGHT_ATTACKS, KING_ATTACKS, get_bishop_attacks, get_rook_attacks
)
from chess_engine.classical_old.bitboard_utils import (
    get_lsb_index, count_bits, LINE_BB, SQUARES_BETWEEN, ROOK_RAYS,
)
from chess_engine.classical_old.board_operations import make_move, unmake_move, make_null_move
from chess_engine.classical_old.move import (
    get_to_square, get_from_square, get_special_move_flag, get_promotion_piece,
    SPECIAL_MOVE_FLAG_PROMOTION, SPECIAL_MOVE_FLAG_EN_PASSANT, SPECIAL_MOVE_FLAG_CASTLING,
    PROMO_KNIGHT
)
from chess_engine.classical_old.constants import (
    BB_SQUARES, MG_MATERIAL_VALUES, INFINITY, MAX_QUIESCENCE_DEPTH,
    ASPIRATION_WINDOW_MIN, ASPIRATION_WINDOW_BASE, ASPIRATION_WINDOW_SCALE_DIV,
    ASPIRATION_WINDOW_GROW_NUM, ASPIRATION_EMA_SCALE, ASPIRATION_EMA_CHI_NUM,
    ASPIRATION_EMA_CHI_DEN, ASPIRATION_EMA_MIN_WEIGHT, ASPIRATION_EMA_MAX_WEIGHT,
    MAX_PLY, LMR_MIN_DEPTH, LMR_MIN_QUIET_MOVE_INDEX,
    ENABLE_SEE_IN_QUIESCENCE, MATE_SCORE, MATE_IN_MAX_PLY, VALUE_KNOWN_WIN, NO_MOVE,
    RFP_MAX_DEPTH, RFP_NO_TT_PENALTY, RFP_SCORE_BETA_WEIGHT,
    ENABLE_DELTA_PRUNING, QS_MOVE_COUNT_LIMIT, LMP_MOVE_COUNT,
    PROBCUT_R_IMPROVING, PROBCUT_R_NOT_IMPROVING,
    PROBCUT_SF_BASE, PROBCUT_SF_IMPROVING,
    ENABLE_PROBCUT_TT_SHORTCUT, PROBCUT_TT_SHORTCUT_MARGIN,
    ENABLE_IIR,
    ENABLE_ALPHA_RAISE_DEPTH_REDUCTION, ENABLE_FOLLOW_PV, ENABLE_HIST_LMR_DEPTH_PRUNING,
    ENABLE_CAPTURE_FUTILITY,
    CAP_FP_MAX_LMR_DEPTH, CAP_FP_BASE, CAP_FP_LMR_MULT, CAP_FP_CAPTHIST_NUM, CAP_FP_CAPTHIST_DEN,
    CAP_SEE_CAPTHIST_NUM, CAP_SEE_CAPTHIST_DEN,
    ALPHA_RAISE_DEPTH_LO, ALPHA_RAISE_DEPTH_HI, ALPHA_RAISE_DEPTH_DELTA,
    ALPHA_RAISE_MIN_IMPROVEMENT,
    STAGE_TT_MOVE, STAGE_GEN_CAPTURES, STAGE_GOOD_CAPTURES,
    STAGE_GEN_QUIETS, STAGE_GOOD_QUIETS, STAGE_BAD_CAPTURES,
    STAGE_BAD_QUIETS, STAGE_DONE,
    ENABLE_SINGULAR_EXTENSIONS, MIN_SINGULAR_DEPTH, SINGULAR_DOUBLE_EXT_MULTIPLIER,
    NMP_MIN_SIDE_NON_PAWNS, LOW_MATERIAL_PRUNING_PIECE_COUNT,
    ENABLE_HISTORY_PRUNING, PRUNING_SHALLOW_DEPTH, PRUNING_HISTORY_THRESHOLD,
    ENABLE_CONTINUATION_HISTORY_PRUNING, PRUNING_CONTINUATION_THRESHOLD,
    WHITE, BLACK, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, PAWN_KEY_INDEX, MINOR_KEY_INDEX, NON_PAWN_KEY_WHITE_INDEX, NON_PAWN_KEY_BLACK_INDEX, CORRECTION_HISTORY_MASK, CORRECTION_HISTORY_LIMIT, CORRECTION_HISTORY_DIVISOR,
    CORRECTION_HISTORY_PAWN_WEIGHT, CORRECTION_HISTORY_MINOR_WEIGHT, CORRECTION_HISTORY_NON_PAWN_WEIGHT, CORRECTION_HISTORY_UPDATE_DEPTH, SCORE_MIN, SCORE_MAX,
    CORRECTION_HISTORY_CNTCV_FALLBACK, CORRECTION_HISTORY_OUTER_SCALE,
    HISTORY_MAX_CONTINUATION, HISTORY_MAX_PAWN, PAWN_HISTORY_MASK, LOW_PLY_HISTORY_MAX,
    GOOD_QUIET_THRESHOLD, CAPTURE_GOOD_SEE_DIV,
    FIFTY_MOVE_RULE_LIMIT, FIFTY_MOVE_SCALE_THRESHOLD, FIFTY_MOVE_MAX_SCALE,
    HISTORY_QUIET_MALUS_SCALE_NUM, HISTORY_QUIET_MALUS_SCALE_DEN,
    HISTORY_QUIET_MALUS_DECAY_NUM, HISTORY_QUIET_MALUS_DECAY_DEN,
    HISTORY_LPH_SCALE_NUM, HISTORY_LPH_SCALE_DEN,
    ENABLE_MATE_DISTANCE_PRUNING,
    LMR_TTPV_INCREASE, LMR_TTPV_DECREASE_BASE, LMR_TTPV_PV_BONUS,
    LMR_CUTOFF_CNT_BASE, LMR_CUTOFF_CNT_EXTRA, LMR_ALLNODE_EXTRA,
    LMR_CORRECTION_DIVISOR, LMR_ALLNODE_SCALE_NUM, LMR_ALLNODE_SCALE_DENOM_BASE,
    LMR_ALLNODE_SCALE_DENOM_OFFSET,
    # Search internals (margins / formula coeffs)
    HCE_SCALE_NUM, HCE_SCALE_DEN,
    HINDSIGHT_REDUCE_MIN_PRIOR, HINDSIGHT_INCREASE_MIN_PRIOR, HINDSIGHT_EVAL_SUM_MARGIN,
    DISSONANCE_TT_DEPTH_SLACK, FP_DISSONANCE_THRESHOLD,
    RAZORING_MAX_DEPTH, RAZORING_COEFF,
    FULL_EVAL_KNOWN_WIN_MARGIN,
    TT_CUTOFF_HALFMOVE_MAX, TT_CONSISTENCY_MIN_DEPTH, TT_DEEP_VERIFY_DEPTH, TT_PENALIZE_MIN_DEPTH,
    HISTORY_BONUS_SCALE, HISTORY_BONUS_CAP, HISTORY_MALUS_CAP, HISTORY_NODE_WIDTH_DIV,
    CAPTURE_MALUS_SCALE_NUM, CAPTURE_MALUS_SCALE_DEN, FAIL_LOW_MIN_LEGAL_MOVES,
    NMP_MIN_DEPTH, NMP_BETA_FLOOR,
    NMP_EVAL_MARGIN_DIV, NMP_EVAL_MARGIN_MAX,
    IIR_MIN_DEPTH, FP_MAX_DEPTH, LMP_MIN_LIMIT, STOP_CHECK_MASK,
    SINGULAR_TT_DEPTH_SLACK, SINGULAR_MARGIN_BASE, SINGULAR_TTPV_BONUS, SINGULAR_MARGIN_DIV,
    SINGULAR_DOUBLE_EXT_MIN_DEPTH,
    LMR_TT_SCORE_GT_ALPHA, LMR_TT_DEPTH_GE, LMR_TT_DEPTH_GE_CUT,
    LMR_ADVANCED_PAWN_RELIEF, LMR_ADVANCED_PAWN_WHITE_RANK, LMR_ADVANCED_PAWN_BLACK_RANK,
    LMR_TTMOVE_CUTNODE_EXTRA,
    LMR_R_FLOOR, LMR_D_MAX_EXTRA, LMR_CAPTURE_VICTIM_SCALE, LMR_CAPTURE_VICTIM_DIV,
    LMR_STAT_SCORE_DIV, LMR_DIVISOR_MIN_DEPTH, LMR_DIVISOR_DEPTH_STEP,
    LMR_RESEARCH_DEEPER_MARGIN, LMR_RESEARCH_SHALLOWER_MARGIN,
    QS_STANDPAT_SMOOTH_A, QS_STANDPAT_SMOOTH_B, QS_FAILHIGH_SMOOTH_A, QS_FAILHIGH_SMOOTH_B, QS_SMOOTH_DIV,
    CORRECTION_CNTCV_WEIGHT, CORRECTION_BONUS_HAS_MOVE_DIV, CORRECTION_BONUS_NO_MOVE_DIV,
    CORRECTION_MINOR_SCALE_NUM, CORRECTION_MINOR_SCALE_DEN, CORRECTION_NP_SCALE_NUM, CORRECTION_NP_SCALE_DEN,
    CORRECTION_CONT_2PLY_NUM, CORRECTION_CONT_4PLY_NUM, CORRECTION_CONT_SCALE_DEN,
    DIAG_CUT_NODES, DIAG_CUT_FIRST, DIAG_CUT_MOVE_SUM, DIAG_LMR_TRY, DIAG_LMR_RESEARCH,
    DIAG_TT_CUT, DIAG_NMP_CUT, DIAG_RFP_CUT, DIAG_RAZOR_CUT, DIAG_LMP_SKIP, DIAG_FP_SKIP, DIAG_PROBCUT,
    DIAG_NMP_ELIGIBLE, DIAG_NMP_GATE_PASS, DIAG_NMP_NULL_TRY, DIAG_NMP_NULL_FH,
    DIAG_NMP_VERIFY_TRY, DIAG_NMP_VERIFY_FAIL,
    DIAG_HIST_QUIET_BONUS, DIAG_HIST_QUIET_MALUS, DIAG_HIST_CAP_BONUS, DIAG_HIST_CAP_MALUS,
    DIAG_HIST_CONT_UPD, DIAG_HIST_FAIL_LOW, DIAG_HIST_TT_HIT,
    DIAG_HIST_PRUNE, DIAG_HIST_AGE, DIAG_HIST_PIECE_TO_UPD,
    DIAG_HIST_PAWN_UPD, DIAG_HIST_LPH_UPD,
    DIAG_Q_TT_CUT, DIAG_Q_STANDPAT_CUT, DIAG_Q_IN_CHECK, DIAG_Q_MOVES,
    DIAG_Q_DELTA_SKIP, DIAG_Q_SEE_SKIP, DIAG_Q_ILLEGAL_SKIP, DIAG_Q_BETA_CUT,
    DIAG_SEE_CAP_SKIP, DIAG_SEE_QUIET_SKIP, DIAG_CHECK_EXT,
    DIAG_SINGULAR_TRY, DIAG_SINGULAR_EXT, DIAG_DOUBLE_EXT,
    DIAG_Q_SEE_TRY, DIAG_PICKER_SEE_TRY, DIAG_MAIN_CAP_SEE_TRY,
    DIAG_MAIN_QUIET_SEE_TRY, DIAG_LMR_CAP_SEE_TRY,
    DIAG_PROBCUT_SEE_TRY, DIAG_CHECK_GATE_SEE_TRY, DIAG_Q_CHECK_PROTECT,
    DIAG_Q_EVASION_PREFILTER, DIAG_MAIN_CHECK_SEE_ROUTE,
    DIAG_MAIN_QUIET_SEE_PRECHECK, DIAG_MAIN_QUIET_PRE_PIN_ILLEGAL,
    DIAG_MAIN_QUIET_PRE_KING_ILLEGAL, DIAG_MAIN_QUIET_SEE_PASS,
    DIAG_MAIN_QUIET_POST_PIN_ILLEGAL, DIAG_MAIN_QUIET_POST_KING_ILLEGAL,
    DIAG_MAIN_QUIET_FALLBACK_TRY, DIAG_MAIN_QUIET_FALLBACK_REJECT,
    DIAG_MAIN_GEOMETRY_NODE, DIAG_MAIN_SCORE_GEOMETRY_REBUILD,
    DIAG_ASPIRATION_DEPTH_SLOTS, DIAG_ASPIRATION_ITERATIONS_BASE,
    DIAG_ASPIRATION_FAIL_LOW_BASE, DIAG_ASPIRATION_FAIL_HIGH_BASE,
    DIAG_ASPIRATION_RESEARCH_BASE, DIAG_ASPIRATION_MAX_DELTA_BASE,
    DIAG_ASPIRATION_WASTED_NODES_BASE,
    DIAG_Q_CAP_NONCHECK, DIAG_Q_CAP_CHECK, DIAG_Q_CAP_FORCING,
    DIAG_Q_CAP_FORCING_MOVES, DIAG_MAIN_IN_CHECK_NODE,
    DIAG_MAIN_IN_CHECK_PICK_TRY, DIAG_MAIN_IN_CHECK_PRE_ILLEGAL,
    DIAG_MAIN_IN_CHECK_PRE_PASS, DIAG_MAIN_IN_CHECK_FALLBACK,
    DIAG_TT_VERIFY_TRY, DIAG_TT_VERIFY_PASS, DIAG_TT_VERIFY_REJECT,
    DIAG_TT_VERIFY_SAVED_CUT, DIAG_TT_VERIFY_SKIP,
    MOVE_ORDER_SOURCE_TT, MOVE_ORDER_SOURCE_GOOD_CAPTURE,
    MOVE_ORDER_SOURCE_GOOD_QUIET, MOVE_ORDER_SOURCE_BAD_CAPTURE,
    MOVE_ORDER_SOURCE_BAD_QUIET, MOVE_ORDER_SOURCE_OTHER,
    DIAG_ORDER_SOURCE_COUNT, DIAG_ORDER_TRY_BASE, DIAG_ORDER_CUT_BASE,
    DIAG_ORDER_KILLER1_TRY, DIAG_ORDER_KILLER1_CUT,
    DIAG_ORDER_KILLER2_TRY, DIAG_ORDER_KILLER2_CUT,
    DIAG_ORDER_COUNTER_TRY, DIAG_ORDER_COUNTER_CUT,
    DIAG_ORDER_QUIET_CUT, DIAG_ORDER_QUIET_CUT_RANK_SUM,
    DIAG_ORDER_NODES_BEFORE_CUT_SUM,
    DIAG_LMR_R1_TRY, DIAG_LMR_R2_TRY, DIAG_LMR_R3P_TRY,
    DIAG_LMR_R1_FAIL_HIGH, DIAG_LMR_R2_FAIL_HIGH,
    DIAG_LMR_R3P_FAIL_HIGH, DIAG_LMR_QUIET_TRY,
    DIAG_LMR_QUIET_FAIL_HIGH, DIAG_LMR_CAPTURE_TRY,
    DIAG_LMR_CAPTURE_FAIL_HIGH, DIAG_LMR_RESEARCH_KEEP,
    DIAG_LMR_RESEARCH_REJECT, DIAG_LMR_RESEARCH_DEEPER,
    DIAG_LMR_RESEARCH_SHALLOWER, DIAG_LMR_FAIL_HIGH_UNVERIFIED,
    DIAG_POST_LMR_BONUS_SAMPLE, DIAG_POST_LMR_MALUS_SAMPLE,
    DIAG_POST_LMR_UNVERIFIED_SAMPLE,
    DIAG_POST_LMR_BONUS_BUTTERFLY_NONNEG,
    DIAG_POST_LMR_MALUS_BUTTERFLY_NONNEG,
    DIAG_POST_LMR_BONUS_STAT_NONNEG,
    DIAG_POST_LMR_MALUS_STAT_NONNEG,
    HIST_PRUNE_LAYER_COUNT,
    DIAG_HP_NEG_COUNT_BASE, DIAG_HP_NEG_ABS_SUM_BASE,
    DIAG_HP_DECISIVE_BASE, DIAG_HP_DOMINANT_BASE,
    DIAG_HP_CONT_COALITION_DECISIVE, DIAG_HP_NONCONT_ALREADY_PRUNES,
    DIAG_HP_LMR_ELIGIBLE, DIAG_HP_MAIN_GATE_NEAR_ZERO,
    DIAG_HP_MARGIN_NEAR, DIAG_HP_MARGIN_MID, DIAG_HP_MARGIN_FAR,
    DIAG_HP_MARGIN_SUM, DIAG_HP_DEPTH_SUM, DIAG_HP_MOVE_INDEX_SUM,
    DIAG_HP_CONT1_CAP_HIT, DIAG_HP_CONT1_CAP_RELIEF_SUM,
    DIAG_HP_CONT1_CAP_RESCUE, HISTORY_PRUNE_CONT1_FLOOR,
    HISTORY_MAX_MAIN, HISTORY_MAX_BUTTERFLY, HISTORY_MAX_CAPTURE, HISTORY_MAX_CONTINUATION,
    HISTORY_MAX_PAWN,
    TUNE_RFP_MULT, TUNE_RAZOR_COEFF, TUNE_FP_BASE, TUNE_FP_MULT,
    TUNE_SEE_CAP_MARGIN, TUNE_SEE_QUIET_MARGIN, TUNE_LMR_BASE_OFFSET, TUNE_LMR_HIST_SCALE,
    TUNE_DELTA_MARGIN, TUNE_PROBCUT_MARGIN, TUNE_BAD_CAP_BONUS, TUNE_GOOD_CAP_RELIEF,
    TUNE_LMP_SCALE, TUNE_KILLER_RELIEF, TUNE_QS_SEE,
    TUNE_LMR_CUTNODE, TUNE_LMR_NO_TTMOVE, TUNE_LMR_TTCAP, TUNE_LMR_MC_FACTOR,
    TUNE_SINGULAR_MARGIN_BASE, TUNE_SINGULAR_TTPV_BONUS,
    TUNE_PROBCUT_STYLE,
    TUNE_LMR_TABLE_SCALE, TUNE_LMR_NOT_IMP,
    TUNE_NMP_BASE, TUNE_NMP_DEPTH_COEF, TUNE_NMP_IMP_COEF, TUNE_NMP_EVAL_DIV,
    TUNE_NMP_R_BASE, TUNE_NMP_R_DIV, TUNE_NMP_VERIFY_DEPTH,
    TUNE_HIST_BONUS_SCALE, TUNE_HIST_BONUS_CAP, TUNE_HIST_MALUS_CAP,
    TUNE_HIST_MALUS_DECAY, TUNE_LMR_DIV_STEP, TUNE_HIST_MALUS_SCALE,
    TUNE_CAP_SEE_HIST_NUM,
    TUNE_RFP_BLEND_BETA, TUNE_CONT_PRUNE_THR,
    PINNED_UNCOMPUTED_SENTINEL,
)
from chess_engine.classical_old.bitboard_utils import find_piece_type_on_square_side
from chess_engine.classical_old.debug_utils import log_info
from chess_engine.classical_old.see import _see_ge_jit, get_pinned_pieces, SEE_PIECE_VALUES
from chess_engine.classical_old.transposition_table import (
    probe_tt, probe_tt_snapshot, probe_tt_best_move, store_tt,
    TT_FLAG_NONE, TT_FLAG_EXACT, TT_FLAG_ALPHA, TT_FLAG_BETA,
    hashfull, penalize_tt
)
from chess_engine.classical_old.zobrist import get_tt_key  # GHI protection: halfmove-aware TT key
from chess_engine.classical_old.engine_types import (
    piece_bbs_signature, occupancy_bbs_signature, game_state_signature,
    SearchContext, search_context_type, create_smp_helper_context
)
from chess_engine.classical_old.move import move_to_uci

from chess_engine.classical_old.search_heuristics import (
    trunc_div,
    update_history, update_butterfly_history, update_capture_history,
    update_continuation_history, update_pawn_history,
    score_captures_lazy, score_captures_with_tt_lazy,
    score_quiets, update_quiet_stats_on_tt_hit, partial_insertion_sort_moves,
    get_quiet_stat_score, get_quiet_stat_components,
    get_continuation_pruning_score,
    compute_lmr_reduction_1024, get_lmr_stat_score,
    _is_repetition_jit, _has_upcoming_repetition_jit,
)


quiescence_search_return_type = numba.types.Tuple([
    numba.int32, numba.uint64
])


# ---------------------------------------------------------------------------
# Score-band helpers (SEARCH_EVAL_INTERFACE PR-A: P0)
# SF11: do not treat VALUE_KNOWN_WIN as proven; SF18: is_win / is_loss spirit.
# ---------------------------------------------------------------------------
@numba.njit(cache=True, inline='always')
def is_win(v):
    """Static / search score is a known-win band or stronger (incl. mate)."""
    return v >= VALUE_KNOWN_WIN


@numba.njit(cache=True, inline='always')
def is_loss(v):
    return v <= -VALUE_KNOWN_WIN


@numba.njit(cache=True, inline='always')
def is_decisive(v):
    """True mate-distance scores (search-proven line), not merely known-win eval."""
    return abs(v) >= MATE_IN_MAX_PLY


@numba.njit(cache=True, inline='always')
def compute_quiet_pruning_lmr_depth(
    depth, move_count, improving, search_context, ply, from_sq, to_sq, piece_type
):
    """
    History-influenced reduced depth for quiet FP / quiet SEE (SF Step 14 spirit).

    lmrDepth ≈ (depth - 1) - base_LMR_plies, then history reduces reduction
    (good history → higher lmrDepth → harder to prune). Falls back to depth if
    LMR would not apply. piece_type is 0..11 side-absolute (-1 → no hist term).
    """
    new_depth = depth - 1
    if new_depth < 0:
        new_depth = 0
    if (not ENABLE_HIST_LMR_DEPTH_PRUNING) or depth < LMR_MIN_DEPTH or piece_type < 0:
        return depth if depth > 0 else 0

    mc = move_count if move_count >= 1 else 1
    r = compute_lmr_reduction_1024(
        depth,
        mc,
        improving,
        search_context.tune[TUNE_LMR_TABLE_SCALE],
        search_context.tune[TUNE_LMR_NOT_IMP],
    )
    r += search_context.tune[TUNE_LMR_BASE_OFFSET]
    hist = get_lmr_stat_score(search_context, ply, from_sq, to_sq, piece_type)
    dyn_div = LMR_STAT_SCORE_DIV + (max(0, depth - LMR_DIVISOR_MIN_DEPTH) * search_context.tune[TUNE_LMR_DIV_STEP])
    r -= trunc_div(hist * search_context.tune[TUNE_LMR_HIST_SCALE], dyn_div)
    if r < 0:
        r = 0
    lmr_d = new_depth - trunc_div(r, 1024)
    if lmr_d < 0:
        lmr_d = 0
    return lmr_d


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def apply_correction_history_score(game_state, search_context, raw_static_eval, ply):
    pawn_key = game_state[PAWN_KEY_INDEX]
    minor_key = game_state[MINOR_KEY_INDEX]
    np_white_key = game_state[NON_PAWN_KEY_WHITE_INDEX]
    np_black_key = game_state[NON_PAWN_KEY_BLACK_INDEX]

    global_pawn = search_context.pawn_correction_history[pawn_key & CORRECTION_HISTORY_MASK]
    global_minor = search_context.minor_correction_history[minor_key & CORRECTION_HISTORY_MASK]
    side = game_state[0]

    # Pawn and Minor are stored in white-absolute perspective.
    # Non-Pawn is stored in side-exclusive tables (white table for WHITE, black table for BLACK) with side-relative values.
    if side == WHITE:
        correction_sum = (global_pawn * CORRECTION_HISTORY_PAWN_WEIGHT +
                         global_minor * CORRECTION_HISTORY_MINOR_WEIGHT +
                         search_context.non_pawn_correction_history_white[np_white_key & CORRECTION_HISTORY_MASK] * CORRECTION_HISTORY_NON_PAWN_WEIGHT)
    else:
        correction_sum = (-global_pawn * CORRECTION_HISTORY_PAWN_WEIGHT -
                         global_minor * CORRECTION_HISTORY_MINOR_WEIGHT +
                         search_context.non_pawn_correction_history_black[np_black_key & CORRECTION_HISTORY_MASK] * CORRECTION_HISTORY_NON_PAWN_WEIGHT)

    # Continuation Correction Heuristic (cntcv)
    # Fallback to 0 if previous move is invalid (matching old baseline)
    cntcv = CORRECTION_HISTORY_CNTCV_FALLBACK
    if ply > 0:
        m_prev = search_context.move_stack[ply - 1]
        pc_prev = search_context.piece_stack[ply - 1]
        if m_prev != NO_MOVE and pc_prev != -1:
            to_prev = get_to_square(m_prev)
            val_2 = 0
            if ply >= 2:
                m_2 = search_context.move_stack[ply - 2]
                pc_2 = search_context.piece_stack[ply - 2]
                if m_2 != NO_MOVE and pc_2 != -1:
                    val_2 = search_context.continuation_correction_history[pc_2, get_to_square(m_2), pc_prev, to_prev]

            val_4 = 0
            if ply >= 4:
                m_4 = search_context.move_stack[ply - 4]
                pc_4 = search_context.piece_stack[ply - 4]
                if m_4 != NO_MOVE and pc_4 != -1:
                    val_4 = search_context.continuation_correction_history[pc_4, get_to_square(m_4), pc_prev, to_prev]

            # HCE-specific tuning (larger than SF18's 8363)
            cntcv = CORRECTION_CNTCV_WEIGHT * (val_2 + val_4)


    correction_sum += cntcv

    # PR-C: do not apply correction onto already known-win / decisive static
    # (specialized EG, mate); mirrors SF18 clamp spirit for HCE scale.
    if is_win(raw_static_eval) or is_loss(raw_static_eval) or is_decisive(raw_static_eval):
        return np.int32(raw_static_eval)

    corrected = np.int32(raw_static_eval) + np.int32(trunc_div(correction_sum, CORRECTION_HISTORY_DIVISOR))
    # Clamp so correction cannot push ordinary scores into known-win band
    if corrected >= VALUE_KNOWN_WIN:
        corrected = VALUE_KNOWN_WIN - 1
    elif corrected <= -VALUE_KNOWN_WIN:
        corrected = -VALUE_KNOWN_WIN + 1
    return np.int32(min(max(corrected, SCORE_MIN), SCORE_MAX))

full_static_eval_return_type = numba.types.Tuple((numba.int32, numba.int32, numba.boolean, numba.uint64, numba.uint64))

@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def compute_full_corrected_static_eval(piece_bbs, occupancy_bbs, game_state, search_context, ply):
    raw_eval, pinned_white, pinned_black = _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, False, search_context)
    if pinned_white == PINNED_UNCOMPUTED_SENTINEL:
        pinned_white = get_pinned_pieces(piece_bbs, occupancy_bbs, WHITE)
        pinned_black = get_pinned_pieces(piece_bbs, occupancy_bbs, BLACK)
    corrected_eval = apply_correction_history_score(game_state, search_context, raw_eval, ply)
    search_context.static_eval_stack[ply] = corrected_eval

    improving = False
    if ply >= 2:
        ref_eval = search_context.static_eval_stack[ply - 2]
        # V3 3.5: Fallback to ply-4 when ply-2 was null move (static_eval = -INFINITY)
        if ref_eval == -INFINITY and ply >= 4:
            ref_eval = search_context.static_eval_stack[ply - 4]
        if ref_eval != -INFINITY and corrected_eval > ref_eval:
            improving = True

    return raw_eval, corrected_eval, improving, pinned_white, pinned_black

# Runtime typed constants for recursive search calls (defined before QS/_search).
# Literal[bool]/int64 specializations each clone ~5.5MB of IR.
# MUST NOT inline: inlining re-materializes literals / wider ints at the call site.
@numba.njit(numba.boolean(), cache=True, inline='never')
def _b_false():
    return False


@numba.njit(numba.boolean(), cache=True, inline='never')
def _b_true():
    return True


@numba.njit(numba.int32(numba.int64), cache=True, inline='never')
def _i32(x):
    return np.int32(x)


@numba.njit(numba.uint16(numba.int64), cache=True, inline='never')
def _u16(x):
    return np.uint16(x)


@numba.njit(cache=True, inline='always')
def _diag_add(search_context, index, value=1):
    """Increment an opt-in search diagnostic without taxing production writes."""
    if search_context.diag_enabled:
        search_context.diag_stats[index] += np.uint64(value)


@numba.njit(cache=True, inline='always')
def _diag_move_source(move, tt_move, picker_stage):
    """Map the returned picker state to a stable P4 diagnostic source."""
    if move == tt_move:
        return np.int32(MOVE_ORDER_SOURCE_TT)
    if picker_stage == STAGE_GOOD_CAPTURES:
        return np.int32(MOVE_ORDER_SOURCE_GOOD_CAPTURE)
    if picker_stage == STAGE_GOOD_QUIETS:
        return np.int32(MOVE_ORDER_SOURCE_GOOD_QUIET)
    if picker_stage == STAGE_BAD_CAPTURES:
        return np.int32(MOVE_ORDER_SOURCE_BAD_CAPTURE)
    if picker_stage == STAGE_BAD_QUIETS:
        return np.int32(MOVE_ORDER_SOURCE_BAD_QUIET)
    return np.int32(MOVE_ORDER_SOURCE_OTHER)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _qsearch_ordinary_move_gives_check(
    piece_bbs, move, side_to_move, their_king_bb,
    check_sq_pawn, check_sq_knight, check_sq_bishop,
    check_sq_rook, check_sq_queen, blockers_for_their_king,
    moved_piece=-1,
):
    """Pre-make gives-check test for non-EP, non-promotion qsearch moves."""
    from_sq = get_from_square(move)
    to_sq = get_to_square(move)
    if moved_piece < 0:
        moved_piece = find_piece_type_on_square_side(
            piece_bbs, from_sq, side_to_move,
        )
    if moved_piece < 0:
        return False

    to_bb = BB_SQUARES[to_sq]
    base_piece = moved_piece % 6
    if base_piece == PAWN:
        if check_sq_pawn & to_bb:
            return True
    elif base_piece == KNIGHT:
        if check_sq_knight & to_bb:
            return True
    elif base_piece == BISHOP:
        if check_sq_bishop & to_bb:
            return True
    elif base_piece == ROOK:
        if check_sq_rook & to_bb:
            return True
    elif base_piece == QUEEN:
        if check_sq_queen & to_bb:
            return True

    if blockers_for_their_king & BB_SQUARES[from_sq]:
        if not (LINE_BB[from_sq, to_sq] & their_king_bb):
            return True
    return False


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _classify_main_in_check_move(
    piece_bbs, occupancy_bbs, move, our_king_sq, our_king_bb,
    opponent_side, pinned_us, checker_count, evasion_targets,
):
    """Classify a main-search in-check picker candidate without make/unmake.

    Return values are intentionally small and stable for opt-in diagnostics:
      0 = conservative fallback (EP or unavailable checker geometry),
      1 = provably illegal from king/check-ray geometry,
      2 = passes the same pre-make geometry used by P0.

    P3 now uses this classifier only for opt-in shadow diagnostics.  The
    classification is deliberately conservative: EP/unknown geometry returns
    fallback, while production keeps the baseline picker and legality path.
    """
    from_sq = get_from_square(move)
    to_sq = get_to_square(move)
    special_flag = get_special_move_flag(move)

    if from_sq == our_king_sq:
        # Castling cannot evade an already active check.
        if special_flag == SPECIAL_MOVE_FLAG_CASTLING:
            return 1
        occ_without_king = occupancy_bbs[2] ^ our_king_bb
        if is_square_attacked_with_occ(
                piece_bbs, to_sq, occ_without_king, opponent_side):
            return 1
        return 2

    # EP changes the captured square and can reveal a discovered check.
    if special_flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
        return 0

    # A stale/ambiguous checker set is conservatively left for post-make.
    if checker_count <= 0:
        return 0
    # Double check permits king moves only.
    if checker_count > 1:
        return 1

    # A single-check evasion must capture the checker or interpose on its ray.
    if not (evasion_targets & BB_SQUARES[to_sq]):
        return 1
    from_bb = BB_SQUARES[from_sq]
    if (pinned_us & from_bb) and not (LINE_BB[from_sq, to_sq] & our_king_bb):
        return 1
    return 2


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _classify_and_diag_main_in_check_move(
    piece_bbs, occupancy_bbs, move, our_king_sq, our_king_bb,
    opponent_side, pinned_us, checker_count, evasion_targets, search_context,
):
    """Classify one picker candidate and publish the opt-in P3 funnel."""
    classification = _classify_main_in_check_move(
        piece_bbs, occupancy_bbs, move, our_king_sq, our_king_bb,
        opponent_side, pinned_us, checker_count, evasion_targets,
    )
    _diag_add(search_context, DIAG_MAIN_IN_CHECK_PICK_TRY)
    if classification == 1:
        _diag_add(search_context, DIAG_MAIN_IN_CHECK_PRE_ILLEGAL)
    elif classification == 2:
        _diag_add(search_context, DIAG_MAIN_IN_CHECK_PRE_PASS)
    else:
        _diag_add(search_context, DIAG_MAIN_IN_CHECK_FALLBACK)
    return classification


# Explicit signature forces one specialization and enables safe disk caching.
# See JIT_COMPILE_CACHE_REPORT.md.
@numba.njit(
    numba.boolean(piece_bbs_signature, occupancy_bbs_signature, numba.uint64),
    cache=True, nogil=True, boundscheck=False, fastmath=True,
)
def _is_qs_stalemate_jit(piece_bbs, occupancy_bbs, side_to_move):
    """Fast stalemate check in quiet QS leaves with zero non-pawn material (SF19 search.cpp:1864-1868)."""
    off = 0 if side_to_move == WHITE else 6
    if (piece_bbs[off + KNIGHT] | piece_bbs[off + BISHOP]
            | piece_bbs[off + ROOK] | piece_bbs[off + QUEEN]) != np.uint64(0):
        return False
    all_occ = occupancy_bbs[2]
    pawns = piece_bbs[off + PAWN]
    if side_to_move == WHITE:
        if ((pawns << np.uint64(8)) & ~all_occ) != np.uint64(0):
            return False
    else:
        if ((pawns >> np.uint64(8)) & ~all_occ) != np.uint64(0):
            return False
    king_bb = piece_bbs[off + KING]
    if king_bb == np.uint64(0):
        return False
    king_sq = get_lsb_index(king_bb)
    opp_side = np.uint8(1 - side_to_move)
    occ_without_king = all_occ ^ king_bb
    king_targets = KING_ATTACKS[king_sq] & ~all_occ
    while king_targets != np.uint64(0):
        sq = get_lsb_index(king_targets)
        if not is_square_attacked_with_occ(piece_bbs, sq, occ_without_king, opp_side):
            return False
        king_targets &= king_targets - np.uint64(1)
    return True


@numba.njit(quiescence_search_return_type(piece_bbs_signature, occupancy_bbs_signature, game_state_signature, numba.int32, numba.int32, numba.int32, search_context_type, numba.int32, numba.boolean), cache=True, nogil=True, boundscheck=False, fastmath=True)
def quiescence_search(piece_bbs, occupancy_bbs, game_state, alpha, beta, ply, search_context, q_ply, is_pv):
    q_nodes = np.uint64(1)
    search_context.nodes_searched += 1
    best_move = NO_MOVE
    stand_pat = np.int32(32767)
    best_eval = np.int32(-32767)
    futility_base = np.int32(-INFINITY)
    pinned_white = np.uint64(0)
    pinned_black = np.uint64(0)
    pinned_computed = False
    qs_check_info_computed = False
    their_king_bb_qs = np.uint64(0)
    check_sq_pawn_qs = np.uint64(0)
    check_sq_knight_qs = np.uint64(0)
    check_sq_bishop_qs = np.uint64(0)
    check_sq_rook_qs = np.uint64(0)
    check_sq_queen_qs = np.uint64(0)
    blockers_for_their_king_qs = np.uint64(0)

    # Publish progress and observe timer/node-limit stops at a bounded cadence.
    if (search_context.nodes_searched & STOP_CHECK_MASK) == 0:
        search_context.nodes_searched_array[0] = search_context.nodes_searched
        node_budget = search_context.nodes_searched_array[1]
        if node_budget > 0 and search_context.nodes_searched >= node_budget:
            search_context.stop_flag[0] = True
        if search_context.stop_flag[0]:
            return np.int32(0), q_nodes

    if ply >= MAX_PLY:
        eval_score, _, _ = _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, False, search_context)
        return np.int32(eval_score), q_nodes

    # Bug #12: update ply_path_stack and detect in-tree repetition draws (including
    # repeated check-evasion cycles) before TT probe so path-dependent draws never
    # return stale TT scores or hit q_ply cap with static eval.
    zobrist_key = game_state[4]
    search_context.ply_path_stack[ply] = zobrist_key
    halfmove_clock_qs = int(game_state[3])
    if ply > 0 and halfmove_clock_qs >= 2 and _is_repetition_jit(
        zobrist_key, np.int32(halfmove_clock_qs), np.int32(ply), search_context
    ):
        return np.int32(0), q_nodes

    if halfmove_clock_qs >= FIFTY_MOVE_RULE_LIMIT or not has_sufficient_material(piece_bbs):
        if not _is_in_check_jit(piece_bbs, occupancy_bbs, game_state):
            return np.int32(0), q_nodes

    # M4: TT Probe in QSearch — avoids re-evaluating positions already in TT
    tt_key = get_tt_key(zobrist_key, int(game_state[3]))  # GHI: halfmove-aware key for TT
    qs_tt_flag, _qs_tt_depth, qs_tt_score_raw, qs_tt_static_eval, qs_tt_is_pv, qs_tt_best_move = probe_tt_snapshot(
        search_context.transposition_table, tt_key
    )
    qs_tt_score = np.int32(0)
    if qs_tt_flag != TT_FLAG_NONE:
        qs_tt_score = np.int32(min(max(qs_tt_score_raw, -MATE_SCORE), MATE_SCORE))
        if qs_tt_score > MATE_IN_MAX_PLY: qs_tt_score -= ply
        elif qs_tt_score < -MATE_IN_MAX_PLY: qs_tt_score += ply

        if not is_pv:
            should_cutoff = False
            if qs_tt_flag == TT_FLAG_EXACT:
                should_cutoff = True
            elif qs_tt_flag == TT_FLAG_ALPHA and qs_tt_score <= alpha:
                should_cutoff = True
            elif qs_tt_flag == TT_FLAG_BETA and qs_tt_score >= beta:
                should_cutoff = True
            if should_cutoff:
                _diag_add(search_context, DIAG_Q_TT_CUT)
                return np.int32(qs_tt_score), q_nodes

    is_currently_in_check = _is_in_check_jit(piece_bbs, occupancy_bbs, game_state)

    move_count = 0
    if is_currently_in_check:
        _diag_add(search_context, DIAG_Q_IN_CHECK)
        # If in check, we must evade. No stand_pat (can't stand pat in check).
        # H9 Fix: Add depth limit for check evasion in QSearch to prevent infinite loops.
        # Check evasions are very forcing, so we allow them to go deeper than normal QSearch.
        # (e.g., 2x MAX_QUIESCENCE_DEPTH)
        if q_ply >= MAX_QUIESCENCE_DEPTH * 2:
            if search_context.diag_enabled:
                _diag_add(search_context, DIAG_Q_CAP_CHECK)
                # The cap currently returns before normal move generation.
                # Probe only in diagnostic mode so we can tell whether the
                # bound is truncating any pseudo evasion candidates.
                cap_probe_count = generate_pseudo_legal_moves_buffer(
                    piece_bbs, occupancy_bbs, game_state,
                    search_context.moves_buffer, ply,
                )
                if cap_probe_count > 0:
                    _diag_add(search_context, DIAG_Q_CAP_FORCING)
                    _diag_add(search_context, DIAG_Q_CAP_FORCING_MOVES, cap_probe_count)
            eval_score, _, _ = _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, False, search_context)
            return np.int32(eval_score), q_nodes

        # We must generate ALL legal moves (evasions).
        move_count = generate_pseudo_legal_moves_buffer(piece_bbs, occupancy_bbs, game_state, search_context.moves_buffer, ply)
        if move_count == 0:
            # Checkmate
            return np.int32(-MATE_SCORE + ply), q_nodes
    else:
        # If not in check, we can stand pat (static evaluation)
        if q_ply >= MAX_QUIESCENCE_DEPTH:
            if search_context.diag_enabled:
                _diag_add(search_context, DIAG_Q_CAP_NONCHECK)
                # The cap currently returns before normal move generation.
                # This is a pseudo-capture upper bound, not a legality claim.
                cap_probe_count = generate_pseudo_legal_captures_buffer(
                    piece_bbs, occupancy_bbs, game_state,
                    search_context.moves_buffer, ply,
                )
                if cap_probe_count > 0:
                    _diag_add(search_context, DIAG_Q_CAP_FORCING)
                    _diag_add(search_context, DIAG_Q_CAP_FORCING_MOVES, cap_probe_count)
            eval_score, _, _ = _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, False, search_context)
            return np.int32(eval_score), q_nodes

        # --- QSearch TT static_eval probe (E82: keep raw static eval unadjusted in QS) ---
        if qs_tt_flag != TT_FLAG_NONE and qs_tt_static_eval != 32767:
            stand_pat = np.int32(qs_tt_static_eval)
        else:
            stand_pat_val, p_w, p_b = _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, False, search_context)
            stand_pat = np.int32(stand_pat_val)
            if p_w != PINNED_UNCOMPUTED_SENTINEL:
                pinned_white = p_w
                pinned_black = p_b
                pinned_computed = True

        futility_base = np.int32(stand_pat + search_context.tune[TUNE_DELTA_MARGIN])
        best_eval = stand_pat
        if qs_tt_flag != TT_FLAG_NONE and not is_decisive(qs_tt_score):
            if qs_tt_flag == TT_FLAG_EXACT:
                best_eval = qs_tt_score
            elif qs_tt_flag == TT_FLAG_BETA and qs_tt_score > best_eval:
                best_eval = qs_tt_score
            elif qs_tt_flag == TT_FLAG_ALPHA and qs_tt_score < best_eval:
                best_eval = qs_tt_score

        if best_eval >= beta:
            _diag_add(search_context, DIAG_Q_STANDPAT_CUT)
            # B1: QSearch Stand-pat smoothing
            val = best_eval
            if abs(val) < MATE_IN_MAX_PLY and abs(beta) < MATE_IN_MAX_PLY:
                val = np.int32(trunc_div(QS_STANDPAT_SMOOTH_A * val + QS_STANDPAT_SMOOTH_B * beta, QS_SMOOTH_DIV))

            if qs_tt_flag == TT_FLAG_NONE:
                tt_score = val
                if tt_score > MATE_IN_MAX_PLY: tt_score += ply
                elif tt_score < -MATE_IN_MAX_PLY: tt_score -= ply
                store_tt(
                    search_context.transposition_table, tt_key, int(_i32(0)), int(tt_score),
                    np.int16(stand_pat), int(_i32(TT_FLAG_BETA)), np.uint16(NO_MOVE),
                    search_context.tt_generation, bool(qs_tt_is_pv),
                )
            return np.int32(val), q_nodes
        alpha = max(alpha, best_eval)

        move_count = generate_pseudo_legal_captures_buffer(piece_bbs, occupancy_bbs, game_state, search_context.moves_buffer, ply)
        if move_count == 0:
            if _is_qs_stalemate_jit(piece_bbs, occupancy_bbs, game_state[0]):
                best_eval = np.int32(0)
            tt_score = np.int32(best_eval)
            if tt_score > MATE_IN_MAX_PLY: tt_score += ply
            elif tt_score < -MATE_IN_MAX_PLY: tt_score -= ply
            store_tt(
                search_context.transposition_table, tt_key, int(_i32(0)), int(tt_score),
                np.int16(stand_pat), int(_i32(TT_FLAG_ALPHA)), np.uint16(NO_MOVE),
                search_context.tt_generation, bool(qs_tt_is_pv),
            )
            return np.int32(best_eval), q_nodes

    _diag_add(search_context, DIAG_Q_MOVES, move_count)

    # --- Sort moves in QSearch ---
    moves = search_context.moves_buffer[ply]
    scores = search_context.move_scores[ply]

    # B1: Use TT best move for QSearch ordering (since we already probe TT above)
    qs_tt_move = qs_tt_best_move if qs_tt_flag != TT_FLAG_NONE else NO_MOVE

    # P0 shadow diagnostics: classify the full pseudo-evasion set before
    # scoring, but never compact or reorder the production buffer.
    if is_currently_in_check and search_context.diag_enabled:
        shadow_side_qs = game_state[0]
        shadow_opponent_qs = np.uint8(1 - shadow_side_qs)
        shadow_king_bb_qs = (
            piece_bbs[5] if shadow_side_qs == WHITE else piece_bbs[11]
        )
        shadow_king_sq_qs = (
            get_lsb_index(shadow_king_bb_qs)
            if shadow_king_bb_qs else np.int8(0)
        )
        if not pinned_computed:
            pinned_white = get_pinned_pieces(
                piece_bbs, occupancy_bbs, WHITE
            )
            pinned_black = get_pinned_pieces(
                piece_bbs, occupancy_bbs, BLACK
            )
            pinned_computed = True
        shadow_pinned_qs = (
            pinned_white if shadow_side_qs == WHITE else pinned_black
        )
        shadow_offset_qs = 6 if shadow_opponent_qs == BLACK else 0
        shadow_occ_qs = occupancy_bbs[2]
        shadow_checkers_qs = np.uint64(0)
        shadow_checkers_qs |= (
            piece_bbs[shadow_offset_qs + PAWN]
            & PAWN_ATTACKS[shadow_opponent_qs, shadow_king_sq_qs]
        )
        shadow_checkers_qs |= (
            piece_bbs[shadow_offset_qs + KNIGHT]
            & KNIGHT_ATTACKS[shadow_king_sq_qs]
        )
        shadow_checkers_qs |= (
            (piece_bbs[shadow_offset_qs + BISHOP]
             | piece_bbs[shadow_offset_qs + QUEEN])
            & get_bishop_attacks(shadow_king_sq_qs, shadow_occ_qs)
        )
        shadow_checkers_qs |= (
            (piece_bbs[shadow_offset_qs + ROOK]
             | piece_bbs[shadow_offset_qs + QUEEN])
            & get_rook_attacks(shadow_king_sq_qs, shadow_occ_qs)
        )
        shadow_checkers_qs |= (
            piece_bbs[shadow_offset_qs + KING]
            & KING_ATTACKS[shadow_king_sq_qs]
        )
        shadow_checker_count_qs = count_bits(shadow_checkers_qs)
        shadow_targets_qs = np.uint64(0)
        if shadow_checker_count_qs == 1:
            shadow_checker_sq_qs = get_lsb_index(shadow_checkers_qs)
            shadow_targets_qs = (
                shadow_checkers_qs
                | SQUARES_BETWEEN[
                    shadow_king_sq_qs, shadow_checker_sq_qs
                ]
            )
        for shadow_idx_qs in range(move_count):
            shadow_class_qs = _classify_main_in_check_move(
                piece_bbs, occupancy_bbs, moves[shadow_idx_qs],
                shadow_king_sq_qs, shadow_king_bb_qs,
                shadow_opponent_qs, shadow_pinned_qs,
                shadow_checker_count_qs, shadow_targets_qs,
            )
            if shadow_class_qs == 1:
                _diag_add(search_context, DIAG_Q_EVASION_PREFILTER)

    # Delay and conditionally compute pinned pieces for non-evasion qsearch
    # nodes (only if we have moves that need SEE/history scoring).
    if move_count > 1 or (move_count == 1 and moves[0] != qs_tt_move):
        if not pinned_computed:
            pinned_white = get_pinned_pieces(piece_bbs, occupancy_bbs, WHITE)
            pinned_black = get_pinned_pieces(piece_bbs, occupancy_bbs, BLACK)
            pinned_computed = True

    score_captures_with_tt_lazy(
        piece_bbs, occupancy_bbs, game_state,
        moves,
        scores,
        move_count,
        qs_tt_move,
        pinned_white,
        pinned_black,
        search_context,
        ply
    )

    # Baseline qsearch legality geometry is constructed after scoring.  This
    # restores the pre-P0 production order while retaining the shadow counter.
    side_to_move_qs = game_state[0]
    opponent_side_qs = np.uint8(1 - side_to_move_qs)
    our_king_bb_qs = piece_bbs[5] if side_to_move_qs == WHITE else piece_bbs[11]
    our_king_sq_qs = (
        get_lsb_index(our_king_bb_qs) if our_king_bb_qs else np.int8(0)
    )
    pinned_us_qs = pinned_white if side_to_move_qs == WHITE else pinned_black
    qs_checkers = np.uint64(0)
    qs_evasion_targets = np.uint64(0)
    qs_checker_count = np.int32(0)
    if is_currently_in_check:
        if not pinned_computed:
            pinned_white = get_pinned_pieces(
                piece_bbs, occupancy_bbs, WHITE
            )
            pinned_black = get_pinned_pieces(
                piece_bbs, occupancy_bbs, BLACK
            )
            pinned_us_qs = (
                pinned_white if side_to_move_qs == WHITE else pinned_black
            )
            pinned_computed = True
        opponent_offset_qs = 6 if opponent_side_qs == BLACK else 0
        all_occ_qs_evasion = occupancy_bbs[2]
        qs_checkers |= (
            piece_bbs[opponent_offset_qs + PAWN]
            & PAWN_ATTACKS[opponent_side_qs, our_king_sq_qs]
        )
        qs_checkers |= (
            piece_bbs[opponent_offset_qs + KNIGHT]
            & KNIGHT_ATTACKS[our_king_sq_qs]
        )
        qs_checkers |= (
            (piece_bbs[opponent_offset_qs + BISHOP]
             | piece_bbs[opponent_offset_qs + QUEEN])
            & get_bishop_attacks(our_king_sq_qs, all_occ_qs_evasion)
        )
        qs_checkers |= (
            (piece_bbs[opponent_offset_qs + ROOK]
             | piece_bbs[opponent_offset_qs + QUEEN])
            & get_rook_attacks(our_king_sq_qs, all_occ_qs_evasion)
        )
        qs_checkers |= (
            piece_bbs[opponent_offset_qs + KING]
            & KING_ATTACKS[our_king_sq_qs]
        )
        qs_checker_count = count_bits(qs_checkers)
        if qs_checker_count == 1:
            qs_checker_sq = get_lsb_index(qs_checkers)
            qs_evasion_targets = (
                qs_checkers
                | SQUARES_BETWEEN[our_king_sq_qs, qs_checker_sq]
            )

    prev_sq = -1
    if ply > 0:
        prev_move_qs = search_context.move_stack[ply - 1]
        if prev_move_qs != NO_MOVE:
            prev_sq = int(get_to_square(prev_move_qs))

    qs_legal_moves_seen = 0
    for i in range(move_count):
        # Lazy Selection Sort: find the best remaining move
        best_idx = i
        for j in range(i + 1, move_count):
            if scores[j] > scores[best_idx]:
                best_idx = j

        # Swap moves and scores in the pre-allocated buffers
        moves[i], moves[best_idx] = moves[best_idx], moves[i]
        scores[i], scores[best_idx] = scores[best_idx], scores[i]

        move = moves[i]
        qs_from_sq = get_from_square(move)
        qs_to_sq = get_to_square(move)
        qs_special_flag = get_special_move_flag(move)
        qs_side = game_state[0]
        qs_opp = 1 - qs_side

        # --- Exact Pre-make Legality Check (SF19 search.cpp:1778 before moveCount++ & pruning) ---
        if is_currently_in_check:
            if qs_from_sq == our_king_sq_qs:
                if qs_special_flag == SPECIAL_MOVE_FLAG_CASTLING:
                    _diag_add(search_context, DIAG_Q_ILLEGAL_SKIP)
                    continue
                occ_without_king = occupancy_bbs[2] ^ our_king_bb_qs
                if is_square_attacked_with_occ(
                    piece_bbs, qs_to_sq, occ_without_king, opponent_side_qs,
                ):
                    _diag_add(search_context, DIAG_Q_ILLEGAL_SKIP)
                    continue
            elif qs_special_flag != SPECIAL_MOVE_FLAG_EN_PASSANT and qs_checker_count > 0:
                to_bb = BB_SQUARES[qs_to_sq]
                if qs_checker_count > 1 or not (qs_evasion_targets & to_bb):
                    _diag_add(search_context, DIAG_Q_ILLEGAL_SKIP)
                    continue
                from_bb = BB_SQUARES[qs_from_sq]
                if ((pinned_us_qs & from_bb)
                        and not (LINE_BB[qs_from_sq, qs_to_sq] & our_king_bb_qs)):
                    _diag_add(search_context, DIAG_Q_ILLEGAL_SKIP)
                    continue
            else:
                ep_leg_unmake = make_move(piece_bbs, occupancy_bbs, game_state, move)
                ep_leg_king_bb = piece_bbs[5] if (1 - game_state[0]) == 0 else piece_bbs[11]
                ep_leg_king_sq = get_lsb_index(ep_leg_king_bb) if ep_leg_king_bb else 0
                ep_illegal = is_square_attacked(
                    piece_bbs, occupancy_bbs, int(ep_leg_king_sq), int(game_state[0]),
                )
                unmake_move(piece_bbs, occupancy_bbs, game_state, move, ep_leg_unmake)
                if ep_illegal:
                    _diag_add(search_context, DIAG_Q_ILLEGAL_SKIP)
                    continue
        else:
            if qs_from_sq != our_king_sq_qs and qs_special_flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
                if not pinned_computed:
                    pinned_white = get_pinned_pieces(piece_bbs, occupancy_bbs, WHITE)
                    pinned_black = get_pinned_pieces(piece_bbs, occupancy_bbs, BLACK)
                    pinned_us_qs = pinned_white if side_to_move_qs == WHITE else pinned_black
                    pinned_computed = True
                from_bb = BB_SQUARES[qs_from_sq]
                if ((pinned_us_qs & from_bb)
                        and not (LINE_BB[qs_from_sq, qs_to_sq] & our_king_bb_qs)):
                    _diag_add(search_context, DIAG_Q_ILLEGAL_SKIP)
                    continue
            elif qs_from_sq == our_king_sq_qs:
                occ_without_king = occupancy_bbs[2] ^ our_king_bb_qs
                if is_square_attacked_with_occ(piece_bbs, qs_to_sq, occ_without_king, opponent_side_qs):
                    _diag_add(search_context, DIAG_Q_ILLEGAL_SKIP)
                    continue
            else:
                ep_cap_sq = (qs_from_sq & 56) | (qs_to_sq & 7)
                occ_ep = (occupancy_bbs[2] ^ BB_SQUARES[qs_from_sq] ^ BB_SQUARES[ep_cap_sq]) | BB_SQUARES[qs_to_sq]
                if is_square_attacked_with_occ(piece_bbs, our_king_sq_qs, occ_ep, opponent_side_qs):
                    _diag_add(search_context, DIAG_Q_ILLEGAL_SKIP)
                    continue

        qs_legal_moves_seen += 1

        qs_att_type = -1
        is_promotion = qs_special_flag == SPECIAL_MOVE_FLAG_PROMOTION
        if qs_special_flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
            qs_vic_type = -2
            qs_vic_val = MG_MATERIAL_VALUES[PAWN]
            is_capture = True
        else:
            qs_vic_type = find_piece_type_on_square_side(piece_bbs, qs_to_sq, qs_opp)
            if qs_vic_type != -1:
                qs_vic_val = MG_MATERIAL_VALUES[qs_vic_type % 6]
                is_capture = True
            else:
                qs_vic_val = 0
                is_capture = False
        is_capture_or_promo = is_capture or is_promotion

        # --- Step 6: SF19 QSearch Tactical Pruning (search.cpp:1787-1821) ---
        if not is_loss(best_eval):
            need_delta_prune = False
            delta_failsoft_val = np.int32(-INFINITY)

            if (ENABLE_DELTA_PRUNING and not is_loss(futility_base)
                    and qs_to_sq != prev_sq and not is_promotion):
                if qs_legal_moves_seen > QS_MOVE_COUNT_LIMIT:
                    need_delta_prune = True
                else:
                    futility_value = np.int32(futility_base + qs_vic_val)
                    if futility_value <= alpha:
                        need_delta_prune = True
                        delta_failsoft_val = futility_value
                    else:
                        see_alpha_thr = np.int32(alpha - futility_base)
                        if see_alpha_thr > search_context.tune[TUNE_QS_SEE]:
                            if qs_att_type < 0:
                                qs_att_type = find_piece_type_on_square_side(piece_bbs, qs_from_sq, qs_side)
                            if not pinned_computed:
                                pinned_white = get_pinned_pieces(piece_bbs, occupancy_bbs, WHITE)
                                pinned_black = get_pinned_pieces(piece_bbs, occupancy_bbs, BLACK)
                                pinned_us_qs = pinned_white if side_to_move_qs == WHITE else pinned_black
                                pinned_computed = True
                            if not _see_ge_jit(
                                piece_bbs, occupancy_bbs, int(qs_side), int(qs_from_sq), int(qs_to_sq),
                                int(_i32(see_alpha_thr)), pinned_white, pinned_black,
                                int(_i32(qs_att_type)), int(_i32(qs_vic_type)), int(_i32(get_promotion_piece(move) + 1)),
                            ):
                                need_delta_prune = True
                                delta_failsoft_val = np.int32(alpha if alpha < futility_base else futility_base)

            if need_delta_prune:
                move_flag = qs_special_flag
                gives_check = False

                if (move_flag == SPECIAL_MOVE_FLAG_EN_PASSANT
                        or move_flag == SPECIAL_MOVE_FLAG_PROMOTION):
                    original_side_qs = game_state[0]
                    check_unmake_info = make_move(
                        piece_bbs, occupancy_bbs, game_state, move,
                    )
                    their_king_bb_after_qs = (
                        piece_bbs[5] if game_state[0] == WHITE else piece_bbs[11]
                    )
                    their_king_sq_after_qs = (
                        get_lsb_index(their_king_bb_after_qs)
                        if their_king_bb_after_qs else np.int8(0)
                    )
                    gives_check = is_square_attacked(
                        piece_bbs, occupancy_bbs,
                        their_king_sq_after_qs, original_side_qs,
                    )
                    unmake_move(
                        piece_bbs, occupancy_bbs, game_state,
                        move, check_unmake_info,
                    )
                else:
                    if not qs_check_info_computed:
                        their_king_bb_qs = (
                            piece_bbs[11] if side_to_move_qs == WHITE else piece_bbs[5]
                        )
                        their_king_sq_qs = (
                            get_lsb_index(their_king_bb_qs)
                            if their_king_bb_qs else np.int8(0)
                        )
                        all_occ_qs = occupancy_bbs[2]
                        check_sq_pawn_qs = PAWN_ATTACKS[side_to_move_qs, their_king_sq_qs]
                        check_sq_knight_qs = KNIGHT_ATTACKS[their_king_sq_qs]
                        check_sq_bishop_qs = get_bishop_attacks(their_king_sq_qs, all_occ_qs)
                        check_sq_rook_qs = get_rook_attacks(their_king_sq_qs, all_occ_qs)
                        check_sq_queen_qs = check_sq_bishop_qs | check_sq_rook_qs
                        blockers_for_their_king_qs, _ = get_blockers_for_king(
                            piece_bbs, occupancy_bbs, opponent_side_qs,
                        )
                        qs_check_info_computed = True

                    if qs_att_type < 0:
                        qs_att_type = find_piece_type_on_square_side(piece_bbs, qs_from_sq, qs_side)
                    gives_check = _qsearch_ordinary_move_gives_check(
                        piece_bbs, move, side_to_move_qs, their_king_bb_qs,
                        check_sq_pawn_qs, check_sq_knight_qs, check_sq_bishop_qs,
                        check_sq_rook_qs, check_sq_queen_qs,
                        blockers_for_their_king_qs,
                        qs_att_type,
                    )

                if not gives_check:
                    if delta_failsoft_val > best_eval:
                        best_eval = delta_failsoft_val
                    _diag_add(search_context, DIAG_Q_DELTA_SKIP)
                    continue
                _diag_add(search_context, DIAG_Q_CHECK_PROTECT)

            if not is_capture_or_promo:
                continue

            if ENABLE_SEE_IN_QUIESCENCE and move != qs_tt_move:
                _diag_add(search_context, DIAG_Q_SEE_TRY)
                if qs_att_type < 0:
                    qs_att_type = find_piece_type_on_square_side(piece_bbs, qs_from_sq, qs_side)
                if not pinned_computed:
                    pinned_white = get_pinned_pieces(piece_bbs, occupancy_bbs, WHITE)
                    pinned_black = get_pinned_pieces(piece_bbs, occupancy_bbs, BLACK)
                    pinned_us_qs = pinned_white if side_to_move_qs == WHITE else pinned_black
                    pinned_computed = True
                if not _see_ge_jit(
                    piece_bbs, occupancy_bbs, int(qs_side), int(qs_from_sq), int(qs_to_sq),
                    int(_i32(search_context.tune[TUNE_QS_SEE])), pinned_white, pinned_black,
                    int(_i32(qs_att_type)), int(_i32(qs_vic_type)), int(_i32(get_promotion_piece(move) + 1)),
                ):
                    _diag_add(search_context, DIAG_Q_SEE_SKIP)
                    continue

        unmake_info = make_move(piece_bbs, occupancy_bbs, game_state, move)

        # Bug #12: maintain move_stack/piece_stack across QS recursion so child
        # _is_repetition_jit (null-move boundary) and quiet-evasion continuation
        # history scoring read accurate parent move context, then restore cleanly.
        saved_qs_stack_move = search_context.move_stack[ply]
        saved_qs_stack_piece = search_context.piece_stack[ply]
        qs_moved_piece_type = unmake_info[0]
        if qs_moved_piece_type != -1 and qs_side == BLACK:
            qs_moved_piece_type += 6
        search_context.move_stack[ply] = move
        search_context.piece_stack[ply] = qs_moved_piece_type

        score, child_q_nodes = quiescence_search(
            piece_bbs, occupancy_bbs, game_state,
            _i32(-beta), _i32(-alpha), _i32(ply + 1), search_context, _i32(q_ply + 1), is_pv,
        )
        search_context.move_stack[ply] = saved_qs_stack_move
        search_context.piece_stack[ply] = saved_qs_stack_piece
        unmake_move(piece_bbs, occupancy_bbs, game_state, move, unmake_info)

        # Preserve completed child telemetry even when the timer fired inside
        # that child.  Search result handling still stops immediately below.
        q_nodes += child_q_nodes

        if search_context.stop_flag[0]:
            return np.int32(0), q_nodes
        score = np.int32(-score)

        if score > best_eval:
            best_eval = score
            if score > alpha:
                best_move = move
                if score >= beta:
                    _diag_add(search_context, DIAG_Q_BETA_CUT)
                    break
                alpha = score

    if qs_legal_moves_seen == 0:
        if is_currently_in_check:
            return np.int32(-MATE_SCORE + ply), q_nodes
        elif _is_qs_stalemate_jit(piece_bbs, occupancy_bbs, game_state[0]):
            best_eval = np.int32(0)

    # C1: QSearch Move Loop fail-high smoothing
    if not is_currently_in_check and best_eval > beta and abs(best_eval) < MATE_IN_MAX_PLY and abs(beta) < MATE_IN_MAX_PLY:
        best_eval = np.int32(trunc_div(QS_FAILHIGH_SMOOTH_A * best_eval + QS_FAILHIGH_SMOOTH_B * beta, QS_SMOOTH_DIV))

    tt_score = np.int32(best_eval)
    if tt_score > MATE_IN_MAX_PLY: tt_score += ply
    elif tt_score < -MATE_IN_MAX_PLY: tt_score -= ply

    tt_flag = TT_FLAG_BETA if best_eval >= beta else TT_FLAG_ALPHA

    tt_static_eval_to_store = np.int16(32767)
    if not is_currently_in_check and stand_pat != 32767:
        tt_static_eval_to_store = np.int16(stand_pat)
    store_tt(
        search_context.transposition_table, tt_key, int(_i32(0)), int(tt_score),
        tt_static_eval_to_store, int(_i32(tt_flag)), np.uint16(best_move),
        search_context.tt_generation, bool(qs_tt_is_pv),
    )

    return np.int32(best_eval), q_nodes


get_next_move_return_type = numba.uint16

@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def get_next_move(
    piece_bbs, occupancy_bbs, game_state, search_context, ply, tt_move,
    excluded_move, killer_1, killer_2, counter_move, pinned_white,
    pinned_black, pawn_key_idx,
    is_in_check, in_check_our_king_sq, in_check_our_king_bb,
    in_check_opponent_side, in_check_pinned_us, in_check_checker_count,
    in_check_evasion_targets,
    check_sq_knight=np.uint64(0), check_sq_bishop=np.uint64(0),
    check_sq_rook=np.uint64(0), check_sq_queen=np.uint64(0),
    check_sq_pawn=np.uint64(0),
):
    moves = search_context.moves_buffer[ply]
    scores = search_context.move_scores[ply]
    bad_captures = search_context.bad_captures[ply]

    while search_context.mp_stage[ply] < STAGE_DONE:
        move = NO_MOVE
        mp_stage = search_context.mp_stage[ply]
        
        if mp_stage == STAGE_TT_MOVE:
            if tt_move != NO_MOVE and tt_move != excluded_move:
                if is_move_pseudo_legal(piece_bbs, occupancy_bbs, game_state, tt_move):
                    move = tt_move
            search_context.mp_stage[ply] = STAGE_GEN_CAPTURES
            if move != NO_MOVE:
                if is_in_check and search_context.diag_enabled:
                    _classify_and_diag_main_in_check_move(
                        piece_bbs, occupancy_bbs, move,
                        in_check_our_king_sq, in_check_our_king_bb,
                        in_check_opponent_side, in_check_pinned_us,
                        in_check_checker_count, in_check_evasion_targets,
                        search_context,
                    )
                return move
            
        elif mp_stage == STAGE_GEN_CAPTURES:
            search_context.mp_captures_end[ply] = generate_pseudo_legal_captures_buffer(piece_bbs, occupancy_bbs, game_state, search_context.moves_buffer, ply)
            if is_in_check and search_context.diag_enabled:
                generated_captures = search_context.mp_captures_end[ply]
                for capture_idx in range(generated_captures):
                    candidate_capture = moves[capture_idx]
                    _classify_and_diag_main_in_check_move(
                        piece_bbs, occupancy_bbs, candidate_capture,
                        in_check_our_king_sq, in_check_our_king_bb,
                        in_check_opponent_side, in_check_pinned_us,
                        in_check_checker_count, in_check_evasion_targets,
                        search_context,
                    )
            score_captures_lazy(piece_bbs, occupancy_bbs, game_state, moves, scores, 0, search_context.mp_captures_end[ply], search_context, pinned_white, pinned_black, ply)
            partial_insertion_sort_moves(moves, scores, 0, search_context.mp_captures_end[ply], -1000000)
            search_context.mp_current_idx[ply] = 0
            search_context.mp_stage[ply] = STAGE_GOOD_CAPTURES
            continue
            
        elif mp_stage == STAGE_GOOD_CAPTURES:
            captures_end = search_context.mp_captures_end[ply]
            current_idx = search_context.mp_current_idx[ply]
            if current_idx < captures_end:
                candidate_move = moves[current_idx]
                candidate_score = scores[current_idx]
                search_context.mp_current_idx[ply] += 1
                
                if candidate_move == tt_move or candidate_move == excluded_move:
                    continue
                    
                # Lazy SEE Evaluation with history-guided threshold
                c_from = get_from_square(candidate_move)
                c_to = get_to_square(candidate_move)
                sp_flag = get_special_move_flag(candidate_move)
                side_to_move = game_state[0]
                att_type = find_piece_type_on_square_side(piece_bbs, c_from, side_to_move)
                if sp_flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
                    vic_type = np.int8(-2)
                else:
                    vic_type = find_piece_type_on_square_side(piece_bbs, c_to, 1 - side_to_move)

                see_thr = np.int32(-trunc_div(np.int32(candidate_score), CAPTURE_GOOD_SEE_DIV))

                _diag_add(search_context, DIAG_PICKER_SEE_TRY)
                # Fast path: non-promotion captures where victim SEE value >= attacker SEE value always pass SEE >= 0 (only valid when see_thr <= 0)
                if (see_thr <= 0
                        and sp_flag != SPECIAL_MOVE_FLAG_PROMOTION
                        and att_type != -1 and vic_type >= 0
                        and SEE_PIECE_VALUES[vic_type % 6] >= SEE_PIECE_VALUES[att_type % 6]):
                    is_good = True
                else:
                    is_good = _see_ge_jit(
                        piece_bbs, occupancy_bbs, int(side_to_move), int(c_from), int(c_to),
                        int(_i32(see_thr)), pinned_white, pinned_black,
                        int(_i32(att_type)), int(_i32(vic_type)), int(_i32(get_promotion_piece(candidate_move) + 1)),
                    )
                
                if is_good:
                    move = candidate_move
                    return move
                else:
                    bad_captures[search_context.mp_bad_captures_count[ply]] = candidate_move
                    search_context.mp_bad_captures_count[ply] += 1
                    continue
            else:
                search_context.mp_stage[ply] = STAGE_GEN_QUIETS
                continue
                
        elif mp_stage == STAGE_GEN_QUIETS:
            captures_end = search_context.mp_captures_end[ply]
            search_context.mp_quiets_end[ply] = generate_pseudo_legal_quiets_buffer(piece_bbs, occupancy_bbs, game_state, search_context.moves_buffer, ply, captures_end)
            if is_in_check and search_context.diag_enabled:
                generated_quiets = search_context.mp_quiets_end[ply]
                for quiet_idx in range(captures_end, generated_quiets):
                    candidate_quiet = moves[quiet_idx]
                    _classify_and_diag_main_in_check_move(
                        piece_bbs, occupancy_bbs, candidate_quiet,
                        in_check_our_king_sq, in_check_our_king_bb,
                        in_check_opponent_side, in_check_pinned_us,
                        in_check_checker_count, in_check_evasion_targets,
                        search_context,
                    )
            score_quiets(
                piece_bbs, occupancy_bbs, game_state, moves, scores,
                captures_end, search_context.mp_quiets_end[ply], search_context,
                ply, killer_1, killer_2, counter_move, pawn_key_idx,
                pinned_white, pinned_black,
                check_sq_knight, check_sq_bishop, check_sq_rook,
                check_sq_queen, check_sq_pawn,
            )
            
            # Sort good quiets (score >= GOOD_QUIET_THRESHOLD) to the front. Bad quiets (score < GOOD_QUIET_THRESHOLD) remain at the back.
            partial_insertion_sort_moves(moves, scores, captures_end, search_context.mp_quiets_end[ply], GOOD_QUIET_THRESHOLD)
            
            search_context.mp_current_idx[ply] = captures_end
            search_context.mp_stage[ply] = STAGE_GOOD_QUIETS
            continue
            
        elif mp_stage == STAGE_GOOD_QUIETS:
            quiets_end = search_context.mp_quiets_end[ply]
            current_idx = search_context.mp_current_idx[ply]
            
            # Since Good Quiets are strictly sorted and have score >= GOOD_QUIET_THRESHOLD at the front, we just yield them.
            if current_idx < quiets_end and scores[current_idx] >= GOOD_QUIET_THRESHOLD:
                candidate_move = moves[current_idx]
                search_context.mp_current_idx[ply] += 1
                
                if candidate_move == tt_move or candidate_move == excluded_move:
                    continue
                move = candidate_move
                return move
            else:
                search_context.mp_stage[ply] = STAGE_BAD_CAPTURES
                continue
                
        elif mp_stage == STAGE_BAD_CAPTURES:
            if search_context.mp_bad_captures_idx[ply] < search_context.mp_bad_captures_count[ply]:
                move = bad_captures[search_context.mp_bad_captures_idx[ply]]
                search_context.mp_bad_captures_idx[ply] += 1
                return move
            else:
                search_context.mp_stage[ply] = STAGE_BAD_QUIETS
                continue
                
        elif mp_stage == STAGE_BAD_QUIETS:
            quiets_end = search_context.mp_quiets_end[ply]
            current_idx = search_context.mp_current_idx[ply]
            
            # These are the quiets with score < GOOD_QUIET_THRESHOLD that were left at the end of the array.
            if current_idx < quiets_end:
                candidate_move = moves[current_idx]
                search_context.mp_current_idx[ply] += 1
                
                if candidate_move == tt_move or candidate_move == excluded_move:
                    continue
                move = candidate_move
                return move
            else:
                search_context.mp_stage[ply] = STAGE_DONE
                continue


    return NO_MOVE

search_return_type = numba.types.Tuple([
    numba.int32, numba.uint16, numba.uint64, numba.uint64, numba.uint64
])


# Explicit signature forces one specialization and enables safe disk caching;
# recursive/root calls pass _i32/_u16/_b_true/_b_false to prevent Literal leaks.
@numba.njit(search_return_type(piece_bbs_signature, occupancy_bbs_signature, game_state_signature, numba.int32, numba.int32, numba.int32, search_context_type, numba.int32, numba.uint16, numba.boolean, numba.boolean), cache=True, nogil=True, boundscheck=False, fastmath=True)
def _search(piece_bbs, occupancy_bbs, game_state, depth, alpha, beta, search_context, ply, excluded_move, is_pv, cut_node):
    # ==========================================
    # PHASE 1: Initialize and Base Cases
    # ==========================================
    nodes_searched = np.uint64(1)
    search_context.nodes_searched += 1

    quiescence_nodes = np.uint64(0)
    tt_hits = np.uint64(0)
    is_exclusion_search = excluded_move != NO_MOVE

    # Bug #4: per-ply stack buffers (follow_pv/reduction/cutoff_cnt/...) have length MAX_PLY and
    # this function also touches [ply + 1] / [ply + 2]; boundscheck=False turns those into silent
    # OOB writes. Guard BEFORE any per-ply stack access; MAX_PLY - 1 keeps every child index valid.
    if ply >= MAX_PLY - 1:
        eval_score, _, _ = _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, False, search_context)
        return (np.int32(eval_score), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

    if ply == 0:
        search_context.cutoff_cnt[0] = 0
        search_context.cutoff_cnt[1] = 0

    if ply + 2 < MAX_PLY:
        search_context.cutoff_cnt[ply + 2] = 0

    # SF followPV: root always follows; deeper nodes follow if parent followed and
    # the move that led here matches last iteration's PV at this ply.
    if ENABLE_FOLLOW_PV:
        if ply == 0:
            follow_pv = True
        else:
            parent_follow = search_context.follow_pv_stack[ply - 1]
            prev_move = search_context.move_stack[ply - 1]
            lpv_len = search_context.last_iteration_pv_len
            follow_pv = (
                parent_follow
                and (ply - 1) < lpv_len
                and prev_move == search_context.last_iteration_pv[ply - 1]
            )
    else:
        follow_pv = False
    search_context.follow_pv_stack[ply] = follow_pv

    # Publish progress and observe timer/node-limit stops at a bounded cadence.
    if ply == 0 and search_context.stop_flag[0]:
        return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
    if (search_context.nodes_searched & STOP_CHECK_MASK) == 0:
        search_context.nodes_searched_array[0] = search_context.nodes_searched
        node_budget = search_context.nodes_searched_array[1]
        if node_budget > 0 and search_context.nodes_searched >= node_budget:
            search_context.stop_flag[0] = True
        if search_context.stop_flag[0]:
            return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

    search_context.pv_table[ply, ply] = NO_MOVE

    # --- Mate Distance Pruning ---
    if ENABLE_MATE_DISTANCE_PRUNING and ply > 0:
        # If we find a mate at 'ply', the score would be MATE_SCORE - ply.
        # We can't do better than mating at the current ply (MATE_SCORE - ply).
        # We can't do worse than being mated at the current ply (-MATE_SCORE + ply).
        
        # Lower bound: if we are mated in 'ply', score is -MATE_SCORE + ply.
        # Any score below this is impossible.
        alpha = max(alpha, -MATE_SCORE + ply)
        
        # Upper bound: if we mate in 'ply', score is MATE_SCORE - ply.
        # But we need to make a move to mate, so technically MATE_SCORE - (ply + 1)?
        # Actually standard logic is:
        # We are at ply. The best we can hope for is mate in 1 (at ply+1).
        # Score: MATE_SCORE - (ply + 1).
        beta = min(beta, MATE_SCORE - ply - 1)
        
        if alpha >= beta:
            return (np.int32(alpha), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

    # --- Repetition Detection (Stockfish Position::is_repetition alignment) ---
    zobrist_key = game_state[4]
    search_context.ply_path_stack[ply] = zobrist_key
    halfmove_clock = int(game_state[3])

    # Crucial fix: Do not prune at the root (ply 0).
    # For root/pre-root history, require 3-fold repetition (>= 2 prior hits);
    # only 2-fold cycles strictly inside the search tree cut off immediately.
    if ply > 0:
        if halfmove_clock >= 2 and _is_repetition_jit(
            zobrist_key, np.int32(halfmove_clock), np.int32(ply), search_context
        ):
            search_context.pv_table[ply, ply] = NO_MOVE
            return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

        # 50-move rule and insufficient material cannot override checkmate
        if halfmove_clock >= FIFTY_MOVE_RULE_LIMIT or not has_sufficient_material(piece_bbs):
            if not _is_in_check_jit(piece_bbs, occupancy_bbs, game_state):
                search_context.pv_table[ply, ply] = NO_MOVE
                return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

        # Wave 3-3 (S-3): Cuckoo upcoming repetition detection (SF19 search.cpp:737-742)
        if (not is_exclusion_search
                and alpha < 0 and halfmove_clock >= 3
                and _has_upcoming_repetition_jit(
                    occupancy_bbs, game_state[0], zobrist_key,
                    np.int32(halfmove_clock), np.int32(ply), search_context,
                )):
            alpha = np.int32(0)
            if alpha >= beta:
                search_context.pv_table[ply, ply] = NO_MOVE
                return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
    
    # M3: 50-move rule scale-down — gradually reduce eval towards draw as halfmove_clock approaches limit
    # This prevents the "cliff effect" where deep search sees halfmove_clock=limit at leaf nodes
    fifty_move_scale = FIFTY_MOVE_MAX_SCALE  # Full scale (no reduction)
    if halfmove_clock >= FIFTY_MOVE_SCALE_THRESHOLD and ply > 0:
        # Linear scale-down
        fifty_move_scale = max(0, (FIFTY_MOVE_RULE_LIMIT - halfmove_clock) * FIFTY_MOVE_MAX_SCALE // (FIFTY_MOVE_RULE_LIMIT - FIFTY_MOVE_SCALE_THRESHOLD))
    
    # Initialize PV for this ply to avoid ghost moves from previous searches
    search_context.pv_table[ply, ply] = NO_MOVE

    original_alpha = alpha
    
    # --- Initialization ---
    move_count = 0
    pawn_key_idx = game_state[PAWN_KEY_INDEX] & PAWN_HISTORY_MASK
    # ==========================================
    # PHASE 2: Transposition Table Probe
    # ==========================================
    tt_move = NO_MOVE
    tt_key = get_tt_key(zobrist_key, halfmove_clock)  # GHI: halfmove-aware key for TT
    tt_flag, tt_depth, tt_score_raw, tt_static_eval_raw, tt_is_pv, tt_move_raw = probe_tt_snapshot(
        search_context.transposition_table, tt_key
    )
    tt_hit = tt_flag != TT_FLAG_NONE
    tt_score_raw = np.int32(min(max(tt_score_raw, -MATE_SCORE), MATE_SCORE))
    tt_is_pv = bool(tt_is_pv) if tt_hit else False
    tt_move = tt_move_raw if tt_hit else NO_MOVE
    if ply == 0 and tt_move == NO_MOVE and search_context.last_iteration_pv_len > 0:
        tt_move = search_context.last_iteration_pv[0]
    search_context.tt_hit_stack[ply] = tt_hit

    # Initialize tt_pv flag (TT-PV Memory Heuristic)
    if is_exclusion_search:
        tt_pv = search_context.tt_pv_stack[ply]
    else:
        tt_pv = is_pv or (tt_hit and tt_is_pv)
    search_context.tt_pv_stack[ply] = tt_pv

    # 1. ALWAYS retrieve the best move if available (Critical for Move Ordering)
    tt_capture = False
    if tt_hit:
        if tt_move != NO_MOVE:
            tt_to = get_to_square(tt_move)
            tt_flag_special = get_special_move_flag(tt_move)
            enemy_side = 1 - game_state[0]
            tt_capture = ((occupancy_bbs[enemy_side] & BB_SQUARES[tt_to]) != 0) or (tt_flag_special == SPECIAL_MOVE_FLAG_EN_PASSANT)

        # 2. ONLY perform a Score Cutoff (Return) if:
        #    a. We are NOT at the Root Node (ply > 0)
        #    b. NOT a PV node (H9: PV nodes must not be cut off by TT bounds)
        #    c. The stored depth is sufficient
        #    d. The score bounds (Alpha/Beta) are valid for a cutoff
        #    e. We are NOT in a singular extension search (excluded_move == NO_MOVE)
        #       OR the TT move is NOT the excluded move.
        #    f. (P1) halfmove < TT_CUTOFF_HALFMOVE_MAX to avoid GHI pollution near 50-move rule.
        if ply > 0 and not is_pv and not is_exclusion_search and halfmove_clock < TT_CUTOFF_HALFMOVE_MAX:
            tt_score = tt_score_raw

            # Adjust mate scores relative to the current ply
            if tt_score > MATE_IN_MAX_PLY: tt_score -= ply
            elif tt_score < -MATE_IN_MAX_PLY: tt_score += ply

            # Apply 50-move scale down immediately to TT scores to avoid overlooking impending draws
            if fifty_move_scale < FIFTY_MOVE_MAX_SCALE and abs(tt_score) < MATE_IN_MAX_PLY:
                tt_score = tt_score * fifty_move_scale // FIFTY_MOVE_MAX_SCALE

            # Align with SF18 depth logic: ttData.depth > depth - (ttData.value <= beta)
            required_depth = depth + (0 if tt_score <= beta else 1)
            
            if tt_depth >= required_depth:
                # Align with SF18 cutNode consistency guard
                tt_score_ge_beta = tt_score >= beta
                consistency_guard = (cut_node == tt_score_ge_beta) or depth > TT_CONSISTENCY_MIN_DEPTH
                
                if consistency_guard:
                    should_cutoff = False
                    if tt_flag == TT_FLAG_EXACT:
                        should_cutoff = True
                    elif tt_flag == TT_FLAG_ALPHA and tt_score <= alpha:
                        should_cutoff = True
                    elif tt_flag == TT_FLAG_BETA and tt_score >= beta:
                        should_cutoff = True

                    if should_cutoff:
                        # Align with SF18 Step 4 (Deep Move Verification)
                        run_cutoff = True
                        tt_verify_attempted = False
                        tt_verify_rejected = False
                        tt_verify_skipped = False
                        if depth >= TT_DEEP_VERIFY_DEPTH and tt_move != NO_MOVE and abs(tt_score) < MATE_IN_MAX_PLY:
                            tt_verify_attempted = True
                            _diag_add(search_context, DIAG_TT_VERIFY_TRY)
                            if is_move_pseudo_legal(piece_bbs, occupancy_bbs, game_state, tt_move):
                                unmake_info = make_move(piece_bbs, occupancy_bbs, game_state, tt_move)
                                king_bb = piece_bbs[5] if (1 - game_state[0]) == 0 else piece_bbs[11]
                                king_sq = get_lsb_index(king_bb) if king_bb else 0
                                if not is_square_attacked(piece_bbs, occupancy_bbs, int(king_sq), int(game_state[0])):
                                    child_zobrist_key = game_state[4]
                                    child_halfmove_clock = int(game_state[3])
                                    child_tt_key = get_tt_key(child_zobrist_key, child_halfmove_clock)
                                    child_tt_flag, _child_tt_depth, child_tt_score_raw, _child_tt_se, _child_tt_pv, _child_tt_move = probe_tt_snapshot(
                                        search_context.transposition_table, child_tt_key
                                    )
                                    unmake_move(piece_bbs, occupancy_bbs, game_state, tt_move, unmake_info)
                                    
                                    if child_tt_flag != TT_FLAG_NONE:
                                        child_score = np.int32(min(max(child_tt_score_raw, -MATE_SCORE), MATE_SCORE))
                                        if child_score > MATE_IN_MAX_PLY: child_score -= (ply + 1)
                                        elif child_score < -MATE_IN_MAX_PLY: child_score += (ply + 1)
                                        
                                        if tt_score_ge_beta != (-child_score >= beta):
                                            run_cutoff = False
                                            tt_verify_rejected = True
                                    # A missing child entry is a valid
                                    # non-contradictory verification result.
                                else:
                                    unmake_move(piece_bbs, occupancy_bbs, game_state, tt_move, unmake_info)
                                    tt_verify_skipped = True
                            else:
                                # Preserve the legacy cutoff behavior, but
                                # record that deep verification could not
                                # validate its TT move.
                                tt_verify_skipped = True

                            if search_context.diag_enabled:
                                if tt_verify_rejected:
                                    _diag_add(search_context, DIAG_TT_VERIFY_REJECT)
                                elif tt_verify_skipped:
                                    _diag_add(search_context, DIAG_TT_VERIFY_SKIP)
                                else:
                                    _diag_add(search_context, DIAG_TT_VERIFY_PASS)

                        if run_cutoff:
                            if tt_verify_attempted:
                                _diag_add(search_context, DIAG_TT_VERIFY_SAVED_CUT)
                            tt_hits += np.uint64(1)
                            # --- P3-C: History Update on TT Fail-High ---
                            if tt_flag == TT_FLAG_BETA and tt_score >= beta and tt_move != NO_MOVE:
                                tt_from = get_from_square(tt_move)
                                tt_to = get_to_square(tt_move)
                                tt_flag_special = get_special_move_flag(tt_move)
                                
                                our_side = game_state[0]
                                enemy_side = 1 - our_side
                                
                                tt_is_capture = ((occupancy_bbs[enemy_side] & BB_SQUARES[tt_to]) != 0) or (tt_flag_special == SPECIAL_MOVE_FLAG_EN_PASSANT)
                                tt_is_promotion = tt_flag_special == SPECIAL_MOVE_FLAG_PROMOTION

                                if not tt_is_capture and not tt_is_promotion:
                                    tt_aggressor = find_piece_type_on_square_side(piece_bbs, tt_from, our_side)
                                    if tt_aggressor != -1 and ((occupancy_bbs[our_side] & BB_SQUARES[tt_to]) == 0):
                                        tt_bonus = min(search_context.tune[TUNE_HIST_BONUS_SCALE] * depth, search_context.tune[TUNE_HIST_BONUS_CAP])
                                        update_quiet_stats_on_tt_hit(search_context, tt_move, tt_aggressor, tt_to, pawn_key_idx, tt_bonus, ply)
                                        _diag_add(search_context, DIAG_HIST_TT_HIT)
                                        _diag_add(search_context, DIAG_HIST_QUIET_BONUS)
                                        _diag_add(search_context, DIAG_HIST_PIECE_TO_UPD)
                                        _diag_add(search_context, DIAG_HIST_PAWN_UPD)
                                        _diag_add(search_context, DIAG_HIST_CONT_UPD)

                            search_context.pv_table[ply, ply] = NO_MOVE
                            _diag_add(search_context, DIAG_TT_CUT)
                            return (np.int32(tt_score), tt_move, nodes_searched, quiescence_nodes, tt_hits)
                
                # Penalize TT depth if a window-bound mismatch is the only reason cutoff failed
                if depth > TT_PENALIZE_MIN_DEPTH:
                    if tt_flag == (TT_FLAG_ALPHA if tt_score >= beta else TT_FLAG_BETA):
                        penalize_tt(search_context.transposition_table, tt_key, 1)

    # ==========================================
    # PHASE 3: Static Evaluation and Pre-Search Pruning
    # ==========================================
    # --- H1: is_in_check MUST be computed before any node-level pruning/sub-searches ---
    is_currently_in_check = _is_in_check_jit(piece_bbs, occupancy_bbs, game_state)

    # --- Depth 0: drop into Quiescence Search ---
    if depth <= 0:
        search_context.pv_table[ply, ply] = NO_MOVE
        eval_score, q_nodes = quiescence_search(
            piece_bbs, occupancy_bbs, game_state, alpha, beta, ply, search_context, _i32(0), is_pv,
        )
        return (np.int32(eval_score), NO_MOVE, nodes_searched, q_nodes, tt_hits)

    # --- H2: Static Evaluation & Improving Flag (computed BEFORE any pruning) ---
    # static_score: 對應 SF19 ss->staticEval (純靜態評估 + Correction History，絕不被 tt_score 覆蓋)
    # tt_refined_eval: 對應 SF19 eval (套用可信 TT Bound 修正後的評估，專供 Razoring 與 RFP 使用)
    static_score = np.int32(-INFINITY)
    tt_refined_eval = np.int32(-INFINITY)
    improving = False
    
    # Correction History Adjustment
    raw_static_eval = np.int32(-INFINITY)
    static_eval_is_full = False
    cached_pinned_white = PINNED_UNCOMPUTED_SENTINEL
    cached_pinned_black = PINNED_UNCOMPUTED_SENTINEL

    trusted_tt_score = False
    trusted_exact_depth = False
    tt_score_adj = np.int32(0)

    if not is_currently_in_check:
        if tt_hit and tt_static_eval_raw != 32767:
            raw_static_eval = np.int32(tt_static_eval_raw)
            static_eval_is_full = True
        else:
            raw_static_eval, _, _ = _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, True, search_context)

        static_score = apply_correction_history_score(game_state, search_context, raw_static_eval, ply)
        tt_refined_eval = static_score
        
        # --- H2 Enhancement: Refine tt_refined_eval using trusted TT Score Bounds ---
        if tt_hit and not is_exclusion_search:
            tt_score_adj = tt_score_raw
            
            # Adjust mate scores relative to current ply
            if tt_score_adj > MATE_IN_MAX_PLY: tt_score_adj -= ply
            elif tt_score_adj < -MATE_IN_MAX_PLY: tt_score_adj += ply

            trusted_bound_depth = tt_depth >= max(1, depth - 2)
            trusted_exact_depth = tt_depth >= depth
            trusted_tt_score = trusted_bound_depth and abs(tt_score_adj) < MATE_IN_MAX_PLY

            if trusted_tt_score:
                # If TT says score is at least tt_score (LOWER), and tt_score > tt_refined_eval
                if tt_flag == TT_FLAG_BETA and tt_score_adj > tt_refined_eval:
                    tt_refined_eval = tt_score_adj
                # If TT says score is at most tt_score (UPPER), and tt_score < tt_refined_eval
                elif tt_flag == TT_FLAG_ALPHA and tt_score_adj < tt_refined_eval:
                    tt_refined_eval = tt_score_adj
                # Exact scores may replace static eval only when they are deep enough for this node.
                elif tt_flag == TT_FLAG_EXACT and trusted_exact_depth:
                    tt_refined_eval = tt_score_adj
        
        search_context.static_eval_stack[ply] = static_score

        # V3 3.5: Improved improving calculation — fallback to ply-4 when ply-2 was null move
        if ply >= 2:
            ref_eval = search_context.static_eval_stack[ply - 2]
            if ref_eval == -INFINITY and ply >= 4:
                ref_eval = search_context.static_eval_stack[ply - 4]
            if ref_eval != -INFINITY and static_score > ref_eval:
                improving = True
    else:
        search_context.static_eval_stack[ply] = -INFINITY

    # --- opponentWorsening & Hindsight Depth Adjustment ---
    opponent_worsening = False
    if not is_currently_in_check and ply > 0:
        parent_eval = search_context.static_eval_stack[ply - 1]
        if static_score != -INFINITY and parent_eval != -INFINITY:
            opponent_worsening = static_score > -parent_eval
            
            prior_reduction = search_context.reduction_stack[ply]
            if prior_reduction >= HINDSIGHT_REDUCE_MIN_PRIOR and not opponent_worsening:
                depth += 1
            if prior_reduction >= HINDSIGHT_INCREASE_MIN_PRIOR and depth >= 2:
                if static_score + parent_eval > HINDSIGHT_EVAL_SUM_MARGIN:
                    depth -= 1

    # --- Dissonance Calculation (DGP Algorithm) ---
    dissonance = 0
    if tt_hit and not is_currently_in_check and static_score != -INFINITY:
        # Check if depth is reasonably close to current depth to trust the TT score
        if tt_depth >= depth - DISSONANCE_TT_DEPTH_SLACK:
            tt_score_d = tt_score_raw
            if tt_score_d > MATE_IN_MAX_PLY: tt_score_d -= ply
            elif tt_score_d < -MATE_IN_MAX_PLY: tt_score_d += ply
            # Avoid using mate scores for dissonance calculation
            if abs(tt_score_d) < MATE_IN_MAX_PLY and abs(static_score) < MATE_IN_MAX_PLY:
                dissonance = abs(tt_score_d - static_score)

    total_piece_count = np.int32(0)
    side_non_pawn_count = np.int32(0)
    if not is_currently_in_check:
        total_piece_count = count_bits(occupancy_bbs[WHITE] | occupancy_bbs[BLACK])

        stm_piece_offset = 0 if game_state[0] == WHITE else 6
        side_non_pawn_count = count_bits(
            piece_bbs[stm_piece_offset + KNIGHT] |
            piece_bbs[stm_piece_offset + BISHOP] |
            piece_bbs[stm_piece_offset + ROOK] |
            piece_bbs[stm_piece_offset + QUEEN]
        )

    low_material_pruning_guard = total_piece_count <= LOW_MATERIAL_PRUNING_PIECE_COUNT

    # PR-C: if lazy/TT static is already near known-win band, force full HCE before pruning
    if (not is_currently_in_check and not static_eval_is_full
            and (is_win(static_score) or is_loss(static_score) or is_win(tt_refined_eval) or is_loss(tt_refined_eval)
                 or abs(static_score) >= (VALUE_KNOWN_WIN - FULL_EVAL_KNOWN_WIN_MARGIN))):
        raw_static_eval, static_score, improving, cached_pinned_white, cached_pinned_black = compute_full_corrected_static_eval(
            piece_bbs, occupancy_bbs, game_state, search_context, ply
        )
        static_eval_is_full = True
        tt_refined_eval = static_score
        if trusted_tt_score:
            if tt_flag == TT_FLAG_BETA and tt_score_adj > tt_refined_eval:
                tt_refined_eval = tt_score_adj
            elif tt_flag == TT_FLAG_ALPHA and tt_score_adj < tt_refined_eval:
                tt_refined_eval = tt_score_adj
            elif tt_flag == TT_FLAG_EXACT and trusted_exact_depth:
                tt_refined_eval = tt_score_adj

    # =====================================================================
    # --- Node-Level Pruning (H3: ALL guarded by not is_currently_in_check) ---
    # =====================================================================
    if not is_currently_in_check and not is_pv and not is_exclusion_search:
        # --- Step 8: Razoring (SF19 Step 8: eval < alpha - 482 * depth * depth) ---
        if (search_context.enable_razoring and depth <= RAZORING_MAX_DEPTH and not low_material_pruning_guard
                and not is_win(tt_refined_eval) and not is_loss(alpha)
                and abs(alpha) < VALUE_KNOWN_WIN):
            razor_margin = search_context.tune[TUNE_RAZOR_COEFF] * depth * depth
            if tt_refined_eval < alpha - razor_margin:
                if not static_eval_is_full:
                    raw_static_eval, static_score, improving, cached_pinned_white, cached_pinned_black = compute_full_corrected_static_eval(
                        piece_bbs, occupancy_bbs, game_state, search_context, ply
                    )
                    static_eval_is_full = True
                    tt_refined_eval = static_score
                    if trusted_tt_score:
                        if tt_flag == TT_FLAG_BETA and tt_score_adj > tt_refined_eval:
                            tt_refined_eval = tt_score_adj
                        elif tt_flag == TT_FLAG_ALPHA and tt_score_adj < tt_refined_eval:
                            tt_refined_eval = tt_score_adj
                        elif tt_flag == TT_FLAG_EXACT and trusted_exact_depth:
                            tt_refined_eval = tt_score_adj
                if (tt_refined_eval < alpha - razor_margin
                        and not is_win(tt_refined_eval) and not is_loss(alpha)):
                    search_context.pv_table[ply, ply] = NO_MOVE
                    razor_score, child_q_nodes = quiescence_search(
                        piece_bbs, occupancy_bbs, game_state, alpha, beta, ply, search_context, _i32(0), _b_false(),
                    )
                    quiescence_nodes += child_q_nodes
                    _diag_add(search_context, DIAG_RAZOR_CUT)
                    return (np.int32(razor_score), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

        # --- Step 9: Reverse Futility Pruning (SF19 Step 9: !tt_pv, !tt_move or tt_capture) ---
        # P2: never return known-win / loss-band static as a proven cutoff (SF11/18/19).
        if (search_context.enable_rfp and depth <= RFP_MAX_DEPTH and not low_material_pruning_guard
                and not tt_pv and (tt_move == NO_MOVE or tt_capture)
                and not is_win(tt_refined_eval) and not is_loss(beta)):
            # SF11: futility_margin = 217 * (depth - improving)
            # Larger margin when NOT improving → harder to RFP (safer). Do not invert this.
            rfp_multiplier = search_context.tune[TUNE_RFP_MULT]
            if not tt_hit:
                rfp_multiplier += RFP_NO_TT_PENALTY  # small safety when no TT
            rfp_depth_factor = depth - (1 if improving else 0)
            if rfp_depth_factor < 1:
                rfp_depth_factor = 1
            rfp_margin = rfp_multiplier * rfp_depth_factor
                
            if tt_refined_eval - rfp_margin >= beta:
                if not static_eval_is_full:
                    raw_static_eval, static_score, improving, cached_pinned_white, cached_pinned_black = compute_full_corrected_static_eval(
                        piece_bbs, occupancy_bbs, game_state, search_context, ply
                    )
                    static_eval_is_full = True
                    tt_refined_eval = static_score
                    if trusted_tt_score:
                        if tt_flag == TT_FLAG_BETA and tt_score_adj > tt_refined_eval:
                            tt_refined_eval = tt_score_adj
                        elif tt_flag == TT_FLAG_ALPHA and tt_score_adj < tt_refined_eval:
                            tt_refined_eval = tt_score_adj
                        elif tt_flag == TT_FLAG_EXACT and trusted_exact_depth:
                            tt_refined_eval = tt_score_adj
                    rfp_depth_factor = depth - (1 if improving else 0)
                    if rfp_depth_factor < 1:
                        rfp_depth_factor = 1
                    rfp_margin = rfp_multiplier * rfp_depth_factor
                # Re-check known-win after full eval (specialized EG may surface)
                if (tt_refined_eval - rfp_margin >= beta
                        and not is_win(tt_refined_eval) and not is_loss(beta)):
                    _diag_add(search_context, DIAG_RFP_CUT)
                    # SF19 Step 9: Fail-soft score blending via TUNE_RFP_BLEND_BETA
                    w_beta = np.int64(search_context.tune[TUNE_RFP_BLEND_BETA])
                    w_stat = np.int64(1024) - w_beta
                    rfp_score = np.int32(trunc_div(
                        w_beta * np.int64(beta) + w_stat * np.int64(tt_refined_eval),
                        np.int64(1024)
                    ))
                    return (rfp_score, NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

    # =========================================================================
    # Step 10. Null move search with verification search (aligned to SF19 Step 10)
    # SF19: cutNode && staticEval >= beta - 13*d - 47*imp + 365 && !excludedMove
    #       && non_pawn_material(us) && ply >= nmpMinPly && beta >= -2000
    # HCE deviations kept on purpose:
    #   * in-check / previous-null guards: SF reaches Step 10 only when not in
    #     check and asserts prev move != null; we keep them as explicit guards.
    #   * NMP_MIN_DEPTH = 1 and NMP_MIN_SIDE_NON_PAWNS = 1 (== SF semantics).
    #   * NMP_BETA_FLOOR: SF -2000 (NNUE units) scaled to HCE centipawns.
    # =========================================================================
    if (search_context.enable_nmp and cut_node and not is_exclusion_search
            and depth >= NMP_MIN_DEPTH and not is_currently_in_check
            and not (ply > 0 and search_context.move_stack[ply - 1] == NO_MOVE)
            and side_non_pawn_count >= NMP_MIN_SIDE_NON_PAWNS
            and ply >= search_context.nmp_min_ply
            and beta >= NMP_BETA_FLOOR):

        _diag_add(search_context, DIAG_NMP_ELIGIBLE)

        # 1. Linear gate with Lazy Evaluation (uses max(static_score, tt_refined_eval) for outer gate to detect positional advantage)
        nmp_threshold = (beta - search_context.tune[TUNE_NMP_DEPTH_COEF] * depth
                              - search_context.tune[TUNE_NMP_IMP_COEF] * (1 if improving else 0)
                              + search_context.tune[TUNE_NMP_BASE])

        if max(static_score, tt_refined_eval) >= nmp_threshold:
            if not static_eval_is_full:
                raw_static_eval, static_score, improving, cached_pinned_white, cached_pinned_black = compute_full_corrected_static_eval(
                    piece_bbs, occupancy_bbs, game_state, search_context, ply
                )
                static_eval_is_full = True
                tt_refined_eval = static_score
                if trusted_tt_score:
                    if tt_flag == TT_FLAG_BETA and tt_score_adj > tt_refined_eval:
                        tt_refined_eval = tt_score_adj
                    elif tt_flag == TT_FLAG_ALPHA and tt_score_adj < tt_refined_eval:
                        tt_refined_eval = tt_score_adj
                    elif tt_flag == TT_FLAG_EXACT and trusted_exact_depth:
                        tt_refined_eval = tt_score_adj
                nmp_threshold = (beta - search_context.tune[TUNE_NMP_DEPTH_COEF] * depth
                                      - search_context.tune[TUNE_NMP_IMP_COEF] * (1 if improving else 0)
                                      + search_context.tune[TUNE_NMP_BASE])

            if static_score >= nmp_threshold and not is_win(static_score):
                _diag_add(search_context, DIAG_NMP_GATE_PASS)

                nmp_saved_side = game_state[0]
                nmp_saved_ep   = game_state[2]
                nmp_saved_hmc  = game_state[3]
                nmp_saved_key  = game_state[4]

                search_context.move_stack[ply] = NO_MOVE
                search_context.piece_stack[ply] = -1

                make_null_move(game_state)
                _diag_add(search_context, DIAG_NMP_NULL_TRY)

                # 2. 動態減深 R (SF19: R_BASE + d//R_DIV + max(0, (static - beta)//EVAL_DIV))
                _eval_div = max(1, search_context.tune[TUNE_NMP_EVAL_DIV])
                _r_div = max(1, search_context.tune[TUNE_NMP_R_DIV])
                eval_margin = min(NMP_EVAL_MARGIN_MAX, max(0, (static_score - beta) // _eval_div))

                nmp_reduction = (search_context.tune[TUNE_NMP_R_BASE]
                                 + depth // _r_div
                                 + eval_margin)
                search_depth = max(0, depth - nmp_reduction)
                search_context.reduction_stack[ply + 1] = 0

                res_nm = _search(
                    piece_bbs, occupancy_bbs, game_state, _i32(search_depth),
                    _i32(-beta), _i32(-beta + 1), search_context, _i32(ply + 1),
                    _u16(NO_MOVE), _b_false(), not cut_node,
                )
                null_move_score = -res_nm[0]
                nodes_searched += res_nm[2]; quiescence_nodes += res_nm[3]; tt_hits += res_nm[4]

                game_state[0] = nmp_saved_side
                game_state[2] = nmp_saved_ep
                game_state[3] = nmp_saved_hmc
                game_state[4] = nmp_saved_key

                if search_context.stop_flag[0]:
                    return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

                # 3. SF19: Do not return unproven mate or TB scores (!is_win).
                #    HCE is_win also covers the KNOWN_WIN band (superset of mate).
                if null_move_score >= beta and not is_win(null_move_score):
                    _diag_add(search_context, DIAG_NMP_NULL_FH)

                    # 4. SF19: Verification search at high depths
                    _verify_threshold = search_context.tune[TUNE_NMP_VERIFY_DEPTH]
                    if search_context.nmp_min_ply == 0 and depth >= _verify_threshold:
                        _diag_add(search_context, DIAG_NMP_VERIFY_TRY)

                        # Save ply state to avoid polluting search context on verify fail
                        saved_v_reduction = search_context.reduction_stack[ply]
                        saved_v_cutoff_cnt = search_context.cutoff_cnt[ply]
                        saved_v_child_cutoff_cnt = search_context.cutoff_cnt[ply + 1] if (ply + 1 < MAX_PLY) else np.int32(0)
                        saved_v_grandchild_cutoff_cnt = search_context.cutoff_cnt[ply + 2] if (ply + 2 < MAX_PLY) else np.int32(0)
                        saved_v_static_eval = search_context.static_eval_stack[ply]
                        saved_v_tt_hit = search_context.tt_hit_stack[ply]
                        saved_v_tt_pv = search_context.tt_pv_stack[ply]
                        saved_v_follow_pv = search_context.follow_pv_stack[ply]

                        search_context.nmp_min_ply = max(1, ply + trunc_div(3 * max(1, depth - nmp_reduction), 4))
                        verification_depth = max(1, depth - nmp_reduction)
                        search_context.reduction_stack[ply] = 0

                        res_verify = _search(
                            piece_bbs, occupancy_bbs, game_state, _i32(verification_depth),
                            _i32(beta - 1), _i32(beta), search_context, _i32(ply),
                            _u16(NO_MOVE), _b_false(), _b_false(),
                        )
                        search_context.nmp_min_ply = 0

                        # Restore ply state
                        search_context.reduction_stack[ply] = saved_v_reduction
                        search_context.cutoff_cnt[ply] = saved_v_cutoff_cnt
                        if ply + 1 < MAX_PLY:
                            search_context.cutoff_cnt[ply + 1] = saved_v_child_cutoff_cnt
                        if ply + 2 < MAX_PLY:
                            search_context.cutoff_cnt[ply + 2] = saved_v_grandchild_cutoff_cnt
                        search_context.static_eval_stack[ply] = saved_v_static_eval
                        search_context.tt_hit_stack[ply] = saved_v_tt_hit
                        search_context.tt_pv_stack[ply] = saved_v_tt_pv
                        search_context.follow_pv_stack[ply] = saved_v_follow_pv
                        search_context.pv_table[ply, ply] = NO_MOVE

                        verify_score = res_verify[0]
                        nodes_searched += res_verify[2]; quiescence_nodes += res_verify[3]; tt_hits += res_verify[4]

                        if search_context.stop_flag[0]:
                            return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

                        if verify_score < beta:
                            _diag_add(search_context, DIAG_NMP_VERIFY_FAIL)
                            null_move_score = verify_score

                    if null_move_score >= beta:
                        search_context.pv_table[ply, ply] = NO_MOVE
                        _diag_add(search_context, DIAG_NMP_CUT)
                        return (np.int32(null_move_score), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

    # =========================================================================
    # Step 11. Internal Iterative Reduction (IIR) (SF19 Step 11)
    # =========================================================================
    if (tt_move == NO_MOVE and ENABLE_IIR and not is_exclusion_search
            and not is_currently_in_check and not follow_pv):
        if depth >= IIR_MIN_DEPTH:
            depth -= 1

    # =========================================================================
    # Step 12. ProbCut (aligned to SF19 Step 12: after NMP and IIR)
    # =========================================================================
    # PR-B: SF18 !is_decisive(beta); also skip known-win band (VALUE_KNOWN_WIN).
    # TUNE_PROBCUT_STYLE: 0=flat margin, 1=SF11-ish, 2=force off
    _pc_style = search_context.tune[TUNE_PROBCUT_STYLE]
    probcut_r = PROBCUT_R_IMPROVING if improving else PROBCUT_R_NOT_IMPROVING
    probcut_min_depth = probcut_r + 1
    if (search_context.enable_probcut and _pc_style != 2 and not is_pv and ply > 0
            and not is_exclusion_search and depth >= probcut_min_depth
            and abs(beta) < MATE_IN_MAX_PLY and abs(beta) < VALUE_KNOWN_WIN
            and not is_currently_in_check and not is_win(static_score) and not is_loss(beta)):
        # --- TT-based ProbCut Shortcut (SF 18 Step 12) ---
        # If a previous search at depth >= depth - 4 proved a lower bound >= probcut_beta,
        # we can prune immediately without capture generation, SEE, or recursive sub-search.
        if ENABLE_PROBCUT_TT_SHORTCUT and ply > 0:
            probcut_beta_s12 = beta + PROBCUT_TT_SHORTCUT_MARGIN
            if tt_flag == TT_FLAG_BETA or tt_flag == TT_FLAG_EXACT:
                if tt_depth >= depth - probcut_r:
                    tt_score_s12 = tt_score_raw
                    if tt_score_s12 > MATE_IN_MAX_PLY:
                        tt_score_s12 -= ply
                    elif tt_score_s12 < -MATE_IN_MAX_PLY:
                        tt_score_s12 += ply

                    if fifty_move_scale < FIFTY_MOVE_MAX_SCALE and abs(tt_score_s12) < MATE_IN_MAX_PLY:
                        tt_score_s12 = tt_score_s12 * fifty_move_scale // FIFTY_MOVE_MAX_SCALE

                    if (tt_score_s12 >= probcut_beta_s12
                            and not is_decisive(tt_score_s12) and not is_win(tt_score_s12)):
                        search_context.pv_table[ply, ply] = NO_MOVE
                        _diag_add(search_context, DIAG_PROBCUT)
                        tt_hits += np.uint64(1)
                        return (np.int32(probcut_beta_s12), tt_move, nodes_searched, quiescence_nodes, tt_hits)

        if _pc_style == 1:
            # SF11-ish raisedBeta; margins scaled by HCE_SCALE for our eval
            _pc_add = (PROBCUT_SF_BASE - PROBCUT_SF_IMPROVING * (1 if improving else 0)) * HCE_SCALE_NUM // HCE_SCALE_DEN
            if _pc_add < 1:
                _pc_add = 1
            probcut_beta = beta + _pc_add
        else:
            probcut_beta = beta + search_context.tune[TUNE_PROBCUT_MARGIN]
        
        # --- NEW: ProbCut TT Defense ---
        # If TT bound is UPPER (Alpha) or EXACT at sufficient depth and TT score is less than probcut_beta,
        # it is highly unlikely a reduced depth search will exceed probcut_beta. Skip ProbCut.
        skip_probcut = False
        if tt_hit:
            tt_score_pc = tt_score_raw
            if tt_score_pc > MATE_IN_MAX_PLY: tt_score_pc -= ply
            elif tt_score_pc < -MATE_IN_MAX_PLY: tt_score_pc += ply
            
            if ((tt_flag == TT_FLAG_ALPHA or tt_flag == TT_FLAG_EXACT)
                    and tt_depth >= depth - probcut_r
                    and tt_score_pc < probcut_beta):
                skip_probcut = True
                
        if not skip_probcut:
            # We must only try captures.
            pc_move_count = generate_pseudo_legal_captures_buffer(piece_bbs, occupancy_bbs, game_state, search_context.moves_buffer, ply)
            
            if cached_pinned_white != PINNED_UNCOMPUTED_SENTINEL:
                pc_pinned_w = cached_pinned_white
                pc_pinned_b = cached_pinned_black
            else:
                pc_pinned_w = get_pinned_pieces(piece_bbs, occupancy_bbs, WHITE)
                pc_pinned_b = get_pinned_pieces(piece_bbs, occupancy_bbs, BLACK)
                cached_pinned_white = pc_pinned_w
                cached_pinned_black = pc_pinned_b

            score_captures_lazy(
                piece_bbs, occupancy_bbs, game_state,
                search_context.moves_buffer[ply],
                search_context.move_scores[ply],
                0, pc_move_count, search_context,
                pc_pinned_w, pc_pinned_b,
                ply
            )

            pc_moves = search_context.moves_buffer[ply]
            pc_scores = search_context.move_scores[ply]
    
            for i in range(pc_move_count):
                # Selection sort
                best_idx = i
                for j in range(i + 1, pc_move_count):
                    if pc_scores[j] > pc_scores[best_idx]:
                        best_idx = j
                pc_moves[i], pc_moves[best_idx] = pc_moves[best_idx], pc_moves[i]
                pc_scores[i], pc_scores[best_idx] = pc_scores[best_idx], pc_scores[i]
    
                pc_move = pc_moves[i]
                if pc_move == excluded_move:
                    continue
                pc_from = get_from_square(pc_move)
                pc_to = get_to_square(pc_move)
    
                # SEE filter: only try captures whose SEE >= probcut_beta - static_eval
                see_threshold_pc = probcut_beta - static_score if static_score != -INFINITY else 0
                _diag_add(search_context, DIAG_PROBCUT_SEE_TRY)
                if not _see_ge_jit(
                    piece_bbs, occupancy_bbs, int(game_state[0]), int(pc_from), int(pc_to),
                    int(_i32(see_threshold_pc)), pc_pinned_w, pc_pinned_b,
                    int(_i32(-1)), int(_i32(-1)), int(_i32(get_promotion_piece(pc_move) + 1)),
                ):
                    continue
    
                pc_original_side = game_state[0]
                pc_unmake = make_move(piece_bbs, occupancy_bbs, game_state, pc_move)
    
                # Legality check
                pc_king_bb = piece_bbs[5] if (1 - game_state[0]) == 0 else piece_bbs[11]
                pc_king_sq = get_lsb_index(pc_king_bb) if pc_king_bb else 0
                if is_square_attacked(piece_bbs, occupancy_bbs, int(pc_king_sq), int(game_state[0])):
                    unmake_move(piece_bbs, occupancy_bbs, game_state, pc_move, pc_unmake)
                    continue
    
                pc_q_score, pc_q_nodes = quiescence_search(
                    piece_bbs, occupancy_bbs, game_state,
                    _i32(-probcut_beta), _i32(-probcut_beta + 1), _i32(ply + 1), search_context, _i32(0), _b_false(),
                )
                quiescence_nodes += pc_q_nodes
                pc_q_score = -pc_q_score

                if search_context.stop_flag[0]:
                    unmake_move(piece_bbs, occupancy_bbs, game_state, pc_move, pc_unmake)
                    return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

                if pc_q_score < probcut_beta:
                    unmake_move(piece_bbs, occupancy_bbs, game_state, pc_move, pc_unmake)
                    continue

                saved_pc_stack_move = search_context.move_stack[ply]
                saved_pc_stack_piece = search_context.piece_stack[ply]
                pc_moved_piece_type = pc_unmake[0]
                if pc_moved_piece_type != -1 and pc_original_side == BLACK:
                    pc_moved_piece_type += 6
                search_context.move_stack[ply] = pc_move
                search_context.piece_stack[ply] = pc_moved_piece_type
                search_context.reduction_stack[ply + 1] = 0
                res_pc = _search(
                    piece_bbs, occupancy_bbs, game_state, _i32(depth - probcut_r),
                    _i32(-probcut_beta), _i32(-probcut_beta + 1), search_context, _i32(ply + 1),
                    _u16(NO_MOVE), _b_false(), not cut_node,
                )
                search_context.move_stack[ply] = saved_pc_stack_move
                search_context.piece_stack[ply] = saved_pc_stack_piece
                pc_score = -res_pc[0]
                
                # IMPORTANT: Must aggregate the search stats from ProbCut back into the parent
                child_pc_nodes = res_pc[2]; child_pc_q_nodes = res_pc[3]
                child_pc_tth = res_pc[4]
                
                nodes_searched += child_pc_nodes; quiescence_nodes += child_pc_q_nodes
                tt_hits += child_pc_tth

                unmake_move(piece_bbs, occupancy_bbs, game_state, pc_move, pc_unmake)

                if search_context.stop_flag[0]:
                    return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
    
                if pc_score >= probcut_beta:
                    probcut_return_score = pc_score - (probcut_beta - beta)
                    # PR-B: do not propagate unproven known-win / mate from reduced ProbCut
                    if is_win(probcut_return_score) or is_decisive(probcut_return_score):
                        probcut_return_score = beta
                    # Store in TT for future use (aligned with SF19: probCutDepth + 1 = depth - probcut_r + 1)
                    tt_store_score_pc = probcut_return_score
                    if tt_store_score_pc > MATE_IN_MAX_PLY: tt_store_score_pc += ply
                    elif tt_store_score_pc < -MATE_IN_MAX_PLY: tt_store_score_pc -= ply
                    pc_tt_depth = max(1, depth - probcut_r + 1)
                    store_tt(
                        search_context.transposition_table, tt_key, int(_i32(pc_tt_depth)),
                        int(tt_store_score_pc), np.int16(32767), int(_i32(TT_FLAG_BETA)),
                        np.uint16(pc_move), search_context.tt_generation, bool(tt_pv),
                    )
                    _diag_add(search_context, DIAG_PROBCUT)
                    return (np.int32(probcut_return_score), pc_move, nodes_searched, quiescence_nodes, tt_hits)

    # --- Move Ordering ---
    # Retrieve Counter Move if available (SF: [prev_piece][prev_to])
    counter_move = NO_MOVE
    if ply > 0:
        prev_move = search_context.move_stack[ply - 1]
        prev_piece = search_context.piece_stack[ply - 1]
        if prev_move != NO_MOVE and prev_piece != -1:
            prev_to = get_to_square(prev_move)
            counter_move = search_context.counter_moves[prev_piece, prev_to]

    moves = search_context.moves_buffer[ply]
    scores = search_context.move_scores[ply]

    # Safe access to killers:
    safe_ply = min(ply, MAX_PLY - 1)
    killer_1 = search_context.killer_moves[safe_ply*2]
    killer_2 = search_context.killer_moves[safe_ply*2+1]

    # Optimization: Reuse pinned pieces from full evaluation or ProbCut if available;
    # otherwise compute only our pinned pieces now and defer opponent pin/check
    # geometry until a non-TT move is actually needed (skips TT-cutoff & Multi-Cut nodes).
    side_to_move_s = game_state[0]
    opponent_side_s = np.uint8(1 - side_to_move_s)
    if cached_pinned_white != PINNED_UNCOMPUTED_SENTINEL:
        pinned_white = cached_pinned_white
        pinned_black = cached_pinned_black
        their_pin_ready = True
    else:
        if side_to_move_s == WHITE:
            pinned_white = get_pinned_pieces(piece_bbs, occupancy_bbs, WHITE)
            pinned_black = np.uint64(0)
        else:
            pinned_white = np.uint64(0)
            pinned_black = get_pinned_pieces(piece_bbs, occupancy_bbs, BLACK)
        their_pin_ready = False

    # --- Phase 2: Pre-compute our king info now; defer opponent check info past Move 1 ---
    _diag_add(search_context, DIAG_MAIN_GEOMETRY_NODE)
    
    # Our king info (for pre-make legality)
    our_king_bb_s = piece_bbs[5] if side_to_move_s == WHITE else piece_bbs[11]
    our_king_sq_s = get_lsb_index(our_king_bb_s) if our_king_bb_s else np.int8(0)
    pinned_us_s = pinned_white if side_to_move_s == WHITE else pinned_black
    all_occ_s = occupancy_bbs[2]

    # P3 shadow diagnostics: build checker/evasion geometry only while
    # diagnostics are enabled.  Production ordering remains the baseline.
    main_checkers_s = np.uint64(0)
    main_evasion_targets_s = np.uint64(0)
    main_checker_count_s = np.int32(0)
    if is_currently_in_check and search_context.diag_enabled:
        _diag_add(search_context, DIAG_MAIN_IN_CHECK_NODE)
        opponent_offset_s = 6 if opponent_side_s == BLACK else 0
        main_checkers_s |= (
            piece_bbs[opponent_offset_s + PAWN]
            & PAWN_ATTACKS[opponent_side_s, our_king_sq_s]
        )
        main_checkers_s |= (
            piece_bbs[opponent_offset_s + KNIGHT]
            & KNIGHT_ATTACKS[our_king_sq_s]
        )
        main_checkers_s |= (
            (piece_bbs[opponent_offset_s + BISHOP]
             | piece_bbs[opponent_offset_s + QUEEN])
            & get_bishop_attacks(our_king_sq_s, all_occ_s)
        )
        main_checkers_s |= (
            (piece_bbs[opponent_offset_s + ROOK]
             | piece_bbs[opponent_offset_s + QUEEN])
            & get_rook_attacks(our_king_sq_s, all_occ_s)
        )
        main_checkers_s |= (
            piece_bbs[opponent_offset_s + KING]
            & KING_ATTACKS[our_king_sq_s]
        )
        main_checker_count_s = count_bits(main_checkers_s)
        if main_checker_count_s == 1:
            main_checker_sq_s = get_lsb_index(main_checkers_s)
            main_evasion_targets_s = (
                main_checkers_s | SQUARES_BETWEEN[our_king_sq_s, main_checker_sq_s]
            )
    
    # Opponent check info (populated lazily once we leave STAGE_TT_MOVE)
    their_king_bb_s = np.uint64(0)
    their_king_sq_s = np.int8(0)
    check_sq_pawn_s = np.uint64(0)
    check_sq_knight_s = np.uint64(0)
    check_sq_bishop_s = np.uint64(0)
    check_sq_rook_s = np.uint64(0)
    check_sq_queen_s = np.uint64(0)
    blockers_for_their_king_s = np.uint64(0)
    their_check_ready = False

    best_move, max_eval = NO_MOVE, np.int32(-INFINITY)
    root_cand_valid = False
    root_cand_move = NO_MOVE
    root_cand_score = np.int32(-INFINITY)
    best_moved_piece = np.int8(-1)
    best_is_capture = False
    best_victim_type = np.int8(-1)
    quiet_move_counter = 0
    legal_moves_tried = 0
    searched_legal_moves = 0
    pruned_moves = 0
    
    # Track tried quiet moves for history malus
    quiet_moves_tried = search_context.quiet_moves_tried[ply]
    quiet_pieces_tried = search_context.quiet_pieces_tried[ply]
    quiet_moves_tried_count = 0

    # Track tried capture moves for history malus
    capture_moves_tried = search_context.capture_moves_tried[ply]
    capture_aggressor_tried = search_context.capture_aggressor_tried[ply]
    capture_victim_tried = search_context.capture_victim_tried[ply]
    capture_tosq_tried = search_context.capture_tosq_tried[ply]
    capture_moves_tried_count = 0

    # Staged Move Generation State Init
    search_context.mp_stage[ply] = STAGE_TT_MOVE
    search_context.mp_current_idx[ply] = 0
    search_context.mp_captures_end[ply] = 0
    search_context.mp_quiets_end[ply] = 0
    search_context.mp_bad_captures_count[ply] = 0
    search_context.mp_bad_captures_idx[ply] = 0

    # opponent_pieces_bb is constant throughout this node (make/unmake restores occupancy)
    opponent_pieces_bb = occupancy_bbs[1] if game_state[0] == 0 else occupancy_bbs[0]

    while True:
        move = NO_MOVE
        if search_context.mp_stage[ply] == STAGE_TT_MOVE:
            if tt_move != NO_MOVE and tt_move != excluded_move:
                if is_move_pseudo_legal(piece_bbs, occupancy_bbs, game_state, tt_move):
                    move = tt_move
            search_context.mp_stage[ply] = STAGE_GEN_CAPTURES
            if move != NO_MOVE and is_currently_in_check and search_context.diag_enabled:
                _classify_and_diag_main_in_check_move(
                    piece_bbs, occupancy_bbs, move,
                    our_king_sq_s, our_king_bb_s,
                    opponent_side_s, pinned_us_s,
                    main_checker_count_s, main_evasion_targets_s,
                    search_context,
                )
        if move == NO_MOVE:
            if not their_pin_ready:
                if side_to_move_s == WHITE:
                    pinned_black = get_pinned_pieces(piece_bbs, occupancy_bbs, BLACK)
                else:
                    pinned_white = get_pinned_pieces(piece_bbs, occupancy_bbs, WHITE)
                their_pin_ready = True
            if not their_check_ready:
                their_king_bb_s = piece_bbs[11] if side_to_move_s == WHITE else piece_bbs[5]
                their_king_sq_s = get_lsb_index(their_king_bb_s) if their_king_bb_s else np.int8(0)
                check_sq_pawn_s = PAWN_ATTACKS[side_to_move_s, their_king_sq_s]
                check_sq_knight_s = KNIGHT_ATTACKS[their_king_sq_s]
                check_sq_bishop_s = get_bishop_attacks(their_king_sq_s, all_occ_s)
                check_sq_rook_s = get_rook_attacks(their_king_sq_s, all_occ_s)
                check_sq_queen_s = check_sq_bishop_s | check_sq_rook_s
                blockers_for_their_king_s, _ = get_blockers_for_king(piece_bbs, occupancy_bbs, opponent_side_s)
                their_check_ready = True
            move = get_next_move(
                piece_bbs, occupancy_bbs, game_state, search_context, ply,
                tt_move, excluded_move, killer_1, killer_2, counter_move,
                pinned_white, pinned_black, pawn_key_idx,
                is_currently_in_check, our_king_sq_s, our_king_bb_s,
                opponent_side_s, pinned_us_s, main_checker_count_s,
                main_evasion_targets_s,
                check_sq_knight_s, check_sq_bishop_s, check_sq_rook_s,
                check_sq_queen_s, check_sq_pawn_s,
            )
        if move == NO_MOVE:
            break
        diag_picker_source_s = np.int32(MOVE_ORDER_SOURCE_OTHER)
        diag_nodes_before_move_s = np.uint64(0)
        if search_context.diag_enabled:
            diag_picker_source_s = _diag_move_source(
                move, tt_move, search_context.mp_stage[ply],
            )
            # Node-local work already spent before this candidate's child.
            # It is only an ordering-cost proxy; it never enters search logic.
            diag_nodes_before_move_s = nodes_searched + quiescence_nodes
        # --- Pre-move checks for extensions and move type ---
        original_side = game_state[0]
        from_sq = get_from_square(move)
        to_sq = get_to_square(move)
        flag = get_special_move_flag(move)
        is_capture = ((opponent_pieces_bb & BB_SQUARES[to_sq]) != 0) or (flag == SPECIAL_MOVE_FLAG_EN_PASSANT)
        is_promotion = flag == SPECIAL_MOVE_FLAG_PROMOTION
        is_pseudo_quiet = not is_capture and not is_promotion
        is_bad_capture = False
        # P1 diagnostics: remember whether this quiet candidate passed the
        # shallow SEE gate before the legality fast path below.
        quiet_see_passed_s = False
        skip_post_legality_s = False
        quiet_counted = False
        singular_extension = 0

        # P1 shadow diagnostics: classify before SEE, but never reject or
        # reorder a production candidate here.  Baseline legality remains
        # after the shallow SEE gate below.
        if (ply > 0 and move != tt_move and search_context.enable_see_pruning and not is_loss(max_eval)
                and depth <= PRUNING_SHALLOW_DEPTH and not is_currently_in_check
                and not is_pv and is_pseudo_quiet
                and not low_material_pruning_guard and not follow_pv):
            if search_context.diag_enabled:
                _diag_add(search_context, DIAG_MAIN_QUIET_SEE_PRECHECK)
                if from_sq != our_king_sq_s and flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
                    if ((pinned_us_s & BB_SQUARES[from_sq])
                            and not (LINE_BB[from_sq, to_sq] & our_king_bb_s)):
                        _diag_add(search_context, DIAG_MAIN_QUIET_PRE_PIN_ILLEGAL)
                elif from_sq == our_king_sq_s and flag != SPECIAL_MOVE_FLAG_CASTLING:
                    occ_without_king_diag = occupancy_bbs[2] ^ our_king_bb_s
                    if is_square_attacked_with_occ(
                            piece_bbs, to_sq, occ_without_king_diag,
                            opponent_side_s):
                        _diag_add(search_context, DIAG_MAIN_QUIET_PRE_KING_ILLEGAL)

        # --- NEW: Shallow Depth Pruning (Stockfish Step 14) ---
        if (ply > 0 and move != tt_move and not is_loss(max_eval)
                and depth <= PRUNING_SHALLOW_DEPTH and not is_currently_in_check and not is_pv):
            side_to_move = original_side

            # Fast O(1) Pre-make Legality check before Step 14 pruning (prevents illegal moves from incrementing pruned_moves)
            if not skip_post_legality_s:
                if from_sq != our_king_sq_s and flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
                    from_bb_s = BB_SQUARES[from_sq]
                    if not (pinned_us_s & from_bb_s):
                        skip_post_legality_s = True
                    elif LINE_BB[from_sq, to_sq] & our_king_bb_s:
                        skip_post_legality_s = True
                    else:
                        continue
                elif from_sq == our_king_sq_s and flag != SPECIAL_MOVE_FLAG_CASTLING:
                    occ_without_king_s = occupancy_bbs[2] ^ our_king_bb_s
                    if is_square_attacked_with_occ(piece_bbs, to_sq, occ_without_king_s, opponent_side_s):
                        continue
                    skip_post_legality_s = True
                elif flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
                    ep_cap_sq_s = (from_sq & 56) | (to_sq & 7)
                    occ_ep_s = (occupancy_bbs[2] ^ BB_SQUARES[from_sq] ^ BB_SQUARES[ep_cap_sq_s]) | BB_SQUARES[to_sq]
                    if is_square_attacked_with_occ(piece_bbs, our_king_sq_s, occ_ep_s, opponent_side_s):
                        continue
                    skip_post_legality_s = True
                elif flag == SPECIAL_MOVE_FLAG_CASTLING:
                    mid_sq_s = (from_sq + to_sq) >> 1
                    if (is_square_attacked(piece_bbs, occupancy_bbs, int(mid_sq_s), int(opponent_side_s))
                            or is_square_attacked(piece_bbs, occupancy_bbs, int(to_sq), int(opponent_side_s))):
                        continue
                    skip_post_legality_s = True

            if is_capture:
                cap_piece = int(find_piece_type_on_square_side(piece_bbs, from_sq, side_to_move))
                if flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
                    cap_victim = PAWN
                else:
                    opp = 1 - side_to_move
                    v = int(find_piece_type_on_square_side(piece_bbs, to_sq, opp))
                    cap_victim = (v % 6) if v >= 0 else -1

                cap_hist = 0
                if cap_piece >= 0 and cap_victim >= 0:
                    cap_hist = int(search_context.capture_history[cap_piece, to_sq, cap_victim])

                # --- Stockfish 18 Step 14: Capture Futility Pruning (Pre-make) ---
                if ENABLE_CAPTURE_FUTILITY and tt_refined_eval != -INFINITY and cap_piece >= 0 and cap_victim >= 0 and not low_material_pruning_guard:
                    pre_move_gives_check = flag == SPECIAL_MOVE_FLAG_CASTLING or flag == SPECIAL_MOVE_FLAG_EN_PASSANT or is_promotion
                    if not pre_move_gives_check:
                        pre_move_gives_check = _qsearch_ordinary_move_gives_check(
                            piece_bbs, move, side_to_move_s, their_king_bb_s,
                            check_sq_pawn_s, check_sq_knight_s, check_sq_bishop_s,
                            check_sq_rook_s, check_sq_queen_s,
                            blockers_for_their_king_s,
                            cap_piece,
                        )
                    if not pre_move_gives_check:
                        lmr_r = compute_lmr_reduction_1024(
                            depth,
                            searched_legal_moves + 1,
                            improving,
                            search_context.tune[TUNE_LMR_TABLE_SCALE],
                            search_context.tune[TUNE_LMR_NOT_IMP],
                        )
                        cap_lmr_d = (depth - 1) - (lmr_r // 1024)
                        if cap_lmr_d < 0:
                            cap_lmr_d = 0
                        if cap_lmr_d < CAP_FP_MAX_LMR_DEPTH:
                            victim_val = int(MG_MATERIAL_VALUES[cap_victim])
                            futility_value = (
                                tt_refined_eval
                                + CAP_FP_BASE
                                + CAP_FP_LMR_MULT * cap_lmr_d
                                + victim_val
                                + (cap_hist * CAP_FP_CAPTHIST_NUM // CAP_FP_CAPTHIST_DEN)
                            )
                            if futility_value <= alpha:
                                pruned_moves += 1
                                _diag_add(search_context, DIAG_SEE_CAP_SKIP)
                                continue

                # --- Capture SEE Pruning ---
                if search_context.enable_see_pruning:
                    threshold = search_context.tune[TUNE_SEE_CAP_MARGIN] * depth
                    if ENABLE_CAPTURE_FUTILITY and cap_piece >= 0 and cap_victim >= 0:
                        threshold = threshold - cap_hist * search_context.tune[TUNE_CAP_SEE_HIST_NUM] // CAP_SEE_CAPTHIST_DEN
                    _diag_add(search_context, DIAG_MAIN_CAP_SEE_TRY)
                    cap_victim_see = -2 if flag == SPECIAL_MOVE_FLAG_EN_PASSANT else cap_victim
                    if not _see_ge_jit(
                        piece_bbs, occupancy_bbs, int(side_to_move), int(from_sq), int(to_sq),
                        int(_i32(threshold)), pinned_white, pinned_black,
                        int(_i32(cap_piece)), int(_i32(cap_victim_see)), int(_i32(get_promotion_piece(move) + 1)),
                    ):
                        pruned_moves += 1
                        _diag_add(search_context, DIAG_SEE_CAP_SKIP)
                        continue
            # Quiet SEE skip: also respect followPV (do not prune last-iter PV path)
            elif is_pseudo_quiet and not low_material_pruning_guard and not follow_pv:
                see_piece = int(find_piece_type_on_square_side(
                    piece_bbs, from_sq, side_to_move,
                ))
                if flag == SPECIAL_MOVE_FLAG_CASTLING:
                    rook_to_sq_s = (from_sq + to_sq) >> 1
                    occ_after_castle_s = (all_occ_s ^ BB_SQUARES[from_sq]) | BB_SQUARES[to_sq]
                    pre_move_gives_check = (
                        (ROOK_RAYS[their_king_sq_s] & BB_SQUARES[rook_to_sq_s]) != 0
                        and (get_rook_attacks(rook_to_sq_s, occ_after_castle_s) & their_king_bb_s) != 0
                    )
                else:
                    pre_move_gives_check = _qsearch_ordinary_move_gives_check(
                        piece_bbs, move, side_to_move_s, their_king_bb_s,
                        check_sq_pawn_s, check_sq_knight_s, check_sq_bishop_s,
                        check_sq_rook_s, check_sq_queen_s,
                        blockers_for_their_king_s,
                        see_piece,
                    )

                can_prune_quiet = not pre_move_gives_check
                if pre_move_gives_check:
                    if search_context.enable_see_pruning:
                        threshold = search_context.tune[TUNE_SEE_CAP_MARGIN] * depth
                        _diag_add(search_context, DIAG_MAIN_CHECK_SEE_ROUTE)
                        if flag != SPECIAL_MOVE_FLAG_CASTLING and not _see_ge_jit(
                            piece_bbs, occupancy_bbs, int(side_to_move), int(from_sq), int(to_sq),
                            int(_i32(threshold)), pinned_white, pinned_black,
                            int(_i32(see_piece)), int(_i32(-2)), int(_i32(QUEEN)),
                        ):
                            pruned_moves += 1
                            continue
                else:
                    quiet_move_counter += 1
                    quiet_counted = True

                    # --- Step 14a: Late Move Pruning (LMP) ---
                    if search_context.enable_lmp:
                        limit = LMP_MOVE_COUNT[min(depth, MAX_PLY - 1)] // (2 - (1 if improving else 0))
                        limit = (limit * search_context.tune[TUNE_LMP_SCALE]) // 100
                        limit = max(limit, LMP_MIN_LIMIT)

                        if quiet_move_counter >= limit:
                            _diag_add(search_context, DIAG_LMP_SKIP)
                            pruned_moves += 1
                            continue

                    # --- Step 14b: History Pruning ---
                    prune_quiet_move = False
                    history_score = np.int64(0)
                    main_history_score = np.int32(0)
                    if ENABLE_HISTORY_PRUNING and see_piece != -1:
                        # Continuation History Pruning (Stockfish 17 Step 14)
                        if ENABLE_CONTINUATION_HISTORY_PRUNING:
                            cont_prune_score = get_continuation_pruning_score(
                                search_context, ply, see_piece, to_sq, pawn_key_idx
                            )
                            if cont_prune_score < search_context.tune[TUNE_CONT_PRUNE_THR] * depth:
                                prune_quiet_move = True

                        if (not prune_quiet_move) or search_context.diag_enabled:
                            history_score = get_quiet_stat_score(
                                search_context, ply, from_sq, to_sq,
                                see_piece, pawn_key_idx,
                                HISTORY_PRUNE_CONT1_FLOOR,
                            )
                            main_history_score = search_context.history_table[see_piece, to_sq]
                        if search_context.diag_enabled:
                            hp_raw_terms = get_quiet_stat_components(
                                search_context, ply, from_sq, to_sq,
                                see_piece, pawn_key_idx,
                            )
                            hp_raw_cont1 = hp_raw_terms[3]
                            if hp_raw_cont1 < HISTORY_PRUNE_CONT1_FLOOR:
                                hp_raw_score = np.int64(0)
                                for hp_raw_i in range(HIST_PRUNE_LAYER_COUNT):
                                    hp_raw_score += hp_raw_terms[hp_raw_i]
                                _diag_add(search_context, DIAG_HP_CONT1_CAP_HIT)
                                _diag_add(
                                    search_context,
                                    DIAG_HP_CONT1_CAP_RELIEF_SUM,
                                    HISTORY_PRUNE_CONT1_FLOOR - hp_raw_cont1,
                                )
                                hp_threshold = PRUNING_HISTORY_THRESHOLD * depth
                                if (main_history_score < 0
                                        and hp_raw_score < hp_threshold
                                        and history_score >= hp_threshold):
                                    _diag_add(search_context, DIAG_HP_CONT1_CAP_RESCUE)
                        if not prune_quiet_move:
                            if history_score < PRUNING_HISTORY_THRESHOLD * depth and main_history_score < 0:
                                prune_quiet_move = True

                    if prune_quiet_move:
                        pruned_moves += 1
                        _diag_add(search_context, DIAG_HIST_PRUNE)
                        if search_context.diag_enabled:
                            # P5/P6 attribution: reconstruct the production pruning
                            hp_terms = get_quiet_stat_components(
                                search_context, ply, from_sq, to_sq,
                                see_piece, pawn_key_idx,
                            )
                            hp_threshold = PRUNING_HISTORY_THRESHOLD * depth
                            hp_dominant_idx = 0
                            hp_dominant_value = hp_terms[0]
                            hp_cont_sum = np.int64(0)
                            for hp_i in range(HIST_PRUNE_LAYER_COUNT):
                                hp_value = hp_terms[hp_i]
                                if hp_i == 3 and hp_value < HISTORY_PRUNE_CONT1_FLOOR:
                                    hp_value = HISTORY_PRUNE_CONT1_FLOOR
                                if hp_i >= 3:
                                    hp_cont_sum += hp_value
                                if hp_value < 0:
                                    _diag_add(search_context, DIAG_HP_NEG_COUNT_BASE + hp_i)
                                    _diag_add(
                                        search_context,
                                        DIAG_HP_NEG_ABS_SUM_BASE + hp_i,
                                        -hp_value,
                                    )
                                    if history_score - hp_value >= hp_threshold:
                                        _diag_add(search_context, DIAG_HP_DECISIVE_BASE + hp_i)
                                if hp_value < hp_dominant_value:
                                    hp_dominant_value = hp_value
                                    hp_dominant_idx = hp_i
                            _diag_add(search_context, DIAG_HP_DOMINANT_BASE + hp_dominant_idx)

                            if history_score - hp_cont_sum >= hp_threshold:
                                _diag_add(search_context, DIAG_HP_CONT_COALITION_DECISIVE)
                            if history_score - hp_cont_sum < hp_threshold:
                                _diag_add(search_context, DIAG_HP_NONCONT_ALREADY_PRUNES)
                            if (depth >= LMR_MIN_DEPTH
                                    and quiet_move_counter >= LMR_MIN_QUIET_MOVE_INDEX):
                                _diag_add(search_context, DIAG_HP_LMR_ELIGIBLE)
                            if main_history_score >= -512:
                                _diag_add(search_context, DIAG_HP_MAIN_GATE_NEAR_ZERO)

                            hp_margin = hp_threshold - history_score
                            if hp_margin > 0:
                                if hp_margin <= 1024:
                                    _diag_add(search_context, DIAG_HP_MARGIN_NEAR)
                                elif hp_margin <= 4096:
                                    _diag_add(search_context, DIAG_HP_MARGIN_MID)
                                else:
                                    _diag_add(search_context, DIAG_HP_MARGIN_FAR)
                                _diag_add(search_context, DIAG_HP_MARGIN_SUM, hp_margin)
                            _diag_add(search_context, DIAG_HP_DEPTH_SUM, depth)
                            _diag_add(
                                search_context,
                                DIAG_HP_MOVE_INDEX_SUM,
                                quiet_move_counter,
                            )
                        continue

                    # --- Step 14c: Futility Pruning (FP) ---
                    fp_lmr_d = np.int32(-1)
                    if (search_context.enable_fp and depth <= FP_MAX_DEPTH
                            and tt_refined_eval != -INFINITY):
                        fp_lmr_d = compute_quiet_pruning_lmr_depth(
                            depth, quiet_move_counter, improving, search_context, ply,
                            from_sq, to_sq, see_piece,
                        )
                        margin = search_context.tune[TUNE_FP_BASE] + search_context.tune[TUNE_FP_MULT] * fp_lmr_d
                        if dissonance > FP_DISSONANCE_THRESHOLD:
                            margin += dissonance // 2

                        if margin > 0 and tt_refined_eval + margin < alpha:
                            if not static_eval_is_full:
                                raw_static_eval, static_score, improving, cached_pinned_white, cached_pinned_black = compute_full_corrected_static_eval(
                                    piece_bbs, occupancy_bbs, game_state, search_context, ply
                                )
                                static_eval_is_full = True
                                tt_refined_eval = static_score
                                if trusted_tt_score:
                                    if tt_flag == TT_FLAG_BETA and tt_score_adj > tt_refined_eval:
                                        tt_refined_eval = tt_score_adj
                                    elif tt_flag == TT_FLAG_ALPHA and tt_score_adj < tt_refined_eval:
                                        tt_refined_eval = tt_score_adj
                                    elif tt_flag == TT_FLAG_EXACT and trusted_exact_depth:
                                        tt_refined_eval = tt_score_adj
                                fp_lmr_d = compute_quiet_pruning_lmr_depth(
                                    depth, quiet_move_counter, improving, search_context, ply,
                                    from_sq, to_sq, see_piece,
                                )
                                margin = search_context.tune[TUNE_FP_BASE] + search_context.tune[TUNE_FP_MULT] * fp_lmr_d
                                if dissonance > FP_DISSONANCE_THRESHOLD:
                                    margin += dissonance // 2
                            if margin > 0 and tt_refined_eval + margin < alpha:
                                _diag_add(search_context, DIAG_FP_SKIP)
                                pruned_moves += 1
                                continue

                    # --- Step 14d: Quiet SEE Pruning ---
                    if search_context.enable_see_pruning:
                        see_lmr_d = (
                            fp_lmr_d
                            if fp_lmr_d >= 0
                            else compute_quiet_pruning_lmr_depth(
                                depth, quiet_move_counter, improving, search_context, ply,
                                from_sq, to_sq, see_piece,
                            )
                        )
                        threshold = (
                            search_context.tune[TUNE_SEE_QUIET_MARGIN]
                            * see_lmr_d * see_lmr_d
                        )
                        _diag_add(search_context, DIAG_MAIN_QUIET_SEE_TRY)
                        if flag != SPECIAL_MOVE_FLAG_CASTLING and not _see_ge_jit(
                            piece_bbs, occupancy_bbs, int(side_to_move), int(from_sq), int(to_sq),
                            int(_i32(threshold)), pinned_white, pinned_black,
                            int(_i32(see_piece)), int(_i32(-2)), int(_i32(QUEEN)),
                        ):
                            pruned_moves += 1
                            _diag_add(search_context, DIAG_SEE_QUIET_SKIP)
                            continue
                quiet_see_passed_s = True
                _diag_add(search_context, DIAG_MAIN_QUIET_SEE_PASS)
                  
        # --- Pre-make Legality Fast Path (SF18-style Phase 2) ---
        if not skip_post_legality_s and not is_currently_in_check:
            if from_sq != our_king_sq_s and flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
                # Non-king, non-EP move: use pin-based O(1) legality
                from_bb_s = BB_SQUARES[from_sq]
                if not (pinned_us_s & from_bb_s):
                    # Not pinned → guaranteed legal
                    skip_post_legality_s = True
                elif LINE_BB[from_sq, to_sq] & our_king_bb_s:
                    # Pinned but moving along pin ray → still legal
                    skip_post_legality_s = True
                else:
                    # Pinned and moving off pin ray → illegal, skip make/unmake entirely
                    if quiet_see_passed_s:
                        _diag_add(search_context, DIAG_MAIN_QUIET_POST_PIN_ILLEGAL)
                    continue
            elif from_sq == our_king_sq_s and flag != SPECIAL_MOVE_FLAG_CASTLING:
                # King move (non-castling): check destination with king removed from occupancy
                occ_without_king_s = occupancy_bbs[2] ^ our_king_bb_s
                if is_square_attacked_with_occ(piece_bbs, to_sq, occ_without_king_s, opponent_side_s):
                    if quiet_see_passed_s:
                        _diag_add(search_context, DIAG_MAIN_QUIET_POST_KING_ILLEGAL)
                    continue  # King walks into attack
                skip_post_legality_s = True
            elif flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
                ep_cap_sq_s = (from_sq & 56) | (to_sq & 7)
                occ_ep_s = (occupancy_bbs[2] ^ BB_SQUARES[from_sq] ^ BB_SQUARES[ep_cap_sq_s]) | BB_SQUARES[to_sq]
                if is_square_attacked_with_occ(piece_bbs, our_king_sq_s, occ_ep_s, opponent_side_s):
                    continue
                skip_post_legality_s = True
            elif flag == SPECIAL_MOVE_FLAG_CASTLING:
                mid_sq_s = (from_sq + to_sq) >> 1
                if (is_square_attacked(piece_bbs, occupancy_bbs, int(mid_sq_s), int(opponent_side_s))
                        or is_square_attacked(piece_bbs, occupancy_bbs, int(to_sq), int(opponent_side_s))):
                    continue
                skip_post_legality_s = True

        if quiet_see_passed_s and not skip_post_legality_s:
            _diag_add(search_context, DIAG_MAIN_QUIET_FALLBACK_TRY)

        # Capture LMR consumes SEE(0), but SEE must inspect the parent board.
        # Avoid the old unconditional call for shallow/first captures that can
        # never enter LMR, while keeping the result available after make_move.
        # MovePicker has already partitioned non-TT captures via SEE(0).
        if (is_capture and search_context.enable_lmr and depth >= LMR_MIN_DEPTH
                and searched_legal_moves >= 1):
            if move == tt_move:
                _diag_add(search_context, DIAG_LMR_CAP_SEE_TRY)
                is_bad_capture = not _see_ge_jit(
                    piece_bbs, occupancy_bbs, int(original_side),
                    int(from_sq), int(to_sq), int(_i32(0)), pinned_white, pinned_black,
                    int(_i32(-1)), int(_i32(-1)), int(_i32(get_promotion_piece(move) + 1)),
                )
            else:
                is_bad_capture = (search_context.mp_stage[ply] == STAGE_BAD_CAPTURES)

        # --- Step 15: Singular Extensions & Multi-Cut (Pre-make, move == tt_move) ---
        if (ENABLE_SINGULAR_EXTENSIONS and ply > 0 and excluded_move == NO_MOVE
                and move == tt_move and depth >= MIN_SINGULAR_DEPTH
                and not is_currently_in_check and skip_post_legality_s):
            if ((tt_flag == TT_FLAG_BETA or tt_flag == TT_FLAG_EXACT)
                    and tt_depth >= depth - SINGULAR_TT_DEPTH_SLACK):
                se_tt_score = tt_score_raw
                if se_tt_score > MATE_IN_MAX_PLY:
                    se_tt_score -= ply
                elif se_tt_score < -MATE_IN_MAX_PLY:
                    se_tt_score += ply

                if abs(se_tt_score) < VALUE_KNOWN_WIN:
                    se_tt_pv_bonus = search_context.tune[TUNE_SINGULAR_TTPV_BONUS] if (tt_pv and not is_pv) else 0
                    singular_margin = (search_context.tune[TUNE_SINGULAR_MARGIN_BASE] + se_tt_pv_bonus) * depth // SINGULAR_MARGIN_DIV
                    exclusion_beta = se_tt_score - singular_margin

                    # Save MovePicker & Search Context State to prevent Singular Extension from clobbering the parent
                    saved_mp_stage = search_context.mp_stage[ply]
                    saved_mp_idx = search_context.mp_current_idx[ply]
                    saved_mp_captures = search_context.mp_captures_end[ply]
                    saved_mp_quiets = search_context.mp_quiets_end[ply]
                    saved_mp_bad_cap = search_context.mp_bad_captures_count[ply]
                    saved_mp_bad_idx = search_context.mp_bad_captures_idx[ply]
                    saved_follow_pv = search_context.follow_pv_stack[ply]
                    saved_static_eval = search_context.static_eval_stack[ply]
                    saved_tt_hit = search_context.tt_hit_stack[ply]
                    saved_tt_pv = search_context.tt_pv_stack[ply]
                    saved_reduction = search_context.reduction_stack[ply]
                    saved_cutoff_cnt = search_context.cutoff_cnt[ply]
                    saved_child_cutoff_cnt = search_context.cutoff_cnt[ply + 1] if (ply + 1 < MAX_PLY) else np.int32(0)
                    saved_grandchild_cutoff_cnt = search_context.cutoff_cnt[ply + 2] if (ply + 2 < MAX_PLY) else np.int32(0)

                    search_context.reduction_stack[ply] = 0
                    _diag_add(search_context, DIAG_SINGULAR_TRY)
                    res_ex = _search(
                        piece_bbs, occupancy_bbs, game_state, _i32((depth - 1) // 2),
                        _i32(exclusion_beta - 1), _i32(exclusion_beta), search_context, _i32(ply),
                        _u16(tt_move), _b_false(), cut_node,
                    )
                    exclusion_score = res_ex[0]
                    nodes_searched += res_ex[2]
                    quiescence_nodes += res_ex[3]
                    tt_hits += res_ex[4]

                    # Restore MovePicker & Search Context State
                    search_context.mp_stage[ply] = saved_mp_stage
                    search_context.mp_current_idx[ply] = saved_mp_idx
                    search_context.mp_captures_end[ply] = saved_mp_captures
                    search_context.mp_quiets_end[ply] = saved_mp_quiets
                    search_context.mp_bad_captures_count[ply] = saved_mp_bad_cap
                    search_context.mp_bad_captures_idx[ply] = saved_mp_bad_idx
                    search_context.follow_pv_stack[ply] = saved_follow_pv
                    search_context.static_eval_stack[ply] = saved_static_eval
                    search_context.tt_hit_stack[ply] = saved_tt_hit
                    search_context.tt_pv_stack[ply] = saved_tt_pv
                    search_context.reduction_stack[ply] = saved_reduction
                    search_context.cutoff_cnt[ply] = saved_cutoff_cnt
                    if ply + 1 < MAX_PLY:
                        search_context.cutoff_cnt[ply + 1] = saved_child_cutoff_cnt
                    if ply + 2 < MAX_PLY:
                        search_context.cutoff_cnt[ply + 2] = saved_grandchild_cutoff_cnt
                    search_context.pv_table[ply, ply] = NO_MOVE

                    # 15a. Search stop check (must precede multi-cut so timeout score 0 does not trigger multi-cut)
                    if search_context.stop_flag[0]:
                        return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

                    # 15b. Multi-cut pruning (SF19 Step 16: value >= beta && !is_decisive(value))
                    # If without ttMove another move still achieves score >= beta, prune immediately (zero make/unmake!)
                    if (search_context.enable_multicut and exclusion_score >= beta
                            and not is_win(exclusion_score) and not is_decisive(exclusion_score)):
                        return (np.int32(exclusion_score), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

                    # 15c. Extension calculation
                    if exclusion_score < exclusion_beta:
                        singular_extension = 1
                        _diag_add(search_context, DIAG_SINGULAR_EXT)
                        double_margin = SINGULAR_DOUBLE_EXT_MULTIPLIER * depth
                        if (not is_pv and depth >= SINGULAR_DOUBLE_EXT_MIN_DEPTH
                                and exclusion_score < exclusion_beta - double_margin):
                            singular_extension = 2
                            _diag_add(search_context, DIAG_DOUBLE_EXT)
                    elif not is_pv:
                        # Negative extensions when not singular (SF18/19 Step 16: check se_tt_score >= beta)
                        if se_tt_score >= beta:
                            singular_extension = -1
                        elif cut_node:
                            singular_extension = -1
                        elif se_tt_score <= exclusion_score:
                            singular_extension = -1

        # --- Make the move ---
        unmake_info = make_move(piece_bbs, occupancy_bbs, game_state, move)
        moved_piece_type = unmake_info[0]
        if moved_piece_type != -1 and original_side == BLACK:
            moved_piece_type += 6
        
        # --- Post-make Legality Fallback (in-check evasions, EP, Castling) ---
        if not skip_post_legality_s:
            post_king_bb = piece_bbs[5] if (1 - game_state[0]) == 0 else piece_bbs[11]
            post_king_sq = get_lsb_index(post_king_bb) if post_king_bb else 0
            if is_square_attacked(piece_bbs, occupancy_bbs, int(post_king_sq), int(game_state[0])):
                if quiet_see_passed_s:
                    _diag_add(search_context, DIAG_MAIN_QUIET_FALLBACK_REJECT)
                unmake_move(piece_bbs, occupancy_bbs, game_state, move, unmake_info)
                continue
            
        legal_moves_tried += 1

        search_context.move_stack[ply] = move # Record move in stack
        search_context.piece_stack[ply] = moved_piece_type # Record piece in stack
        
        # Final determination of quiet move
        is_quiet_move = is_pseudo_quiet
        if is_quiet_move and not quiet_counted:
            quiet_move_counter += 1

        # --- Determine total extension ---
        search_depth = max(0, depth - 1 + singular_extension)

        searched_legal_moves += 1
        search_context.move_count_stack[ply] = searched_legal_moves
        search_context.move_is_capture_stack[ply] = is_capture
        if search_context.diag_enabled:
            _diag_add(
                search_context,
                DIAG_ORDER_TRY_BASE + diag_picker_source_s,
            )
            if is_quiet_move:
                if move == killer_1:
                    _diag_add(search_context, DIAG_ORDER_KILLER1_TRY)
                elif move == killer_2:
                    _diag_add(search_context, DIAG_ORDER_KILLER2_TRY)
                elif move == counter_move:
                    _diag_add(search_context, DIAG_ORDER_COUNTER_TRY)

        if is_quiet_move:
            if quiet_moves_tried_count < 64:
                quiet_moves_tried[quiet_moves_tried_count] = move
                quiet_pieces_tried[quiet_moves_tried_count] = moved_piece_type
                quiet_moves_tried_count += 1
        elif is_capture and moved_piece_type != -1:
            victim_type = unmake_info[1]  # relative 0..5 or -1
            if victim_type != -1:
                if capture_moves_tried_count < 64:
                    capture_moves_tried[capture_moves_tried_count] = move
                    capture_aggressor_tried[capture_moves_tried_count] = moved_piece_type
                    capture_victim_tried[capture_moves_tried_count] = victim_type % 6
                    capture_tosq_tried[capture_moves_tried_count] = to_sq
                    capture_moves_tried_count += 1

        evaluation = 0
        if searched_legal_moves == 1:
            search_context.reduction_stack[ply + 1] = 0
            res = _search(
                piece_bbs, occupancy_bbs, game_state, _i32(search_depth),
                _i32(-beta), _i32(-alpha), search_context, _i32(ply + 1),
                _u16(NO_MOVE), is_pv, _b_false(),
            )
            evaluation = -res[0]
            child_nodes = res[2]; child_q_nodes = res[3]; child_tt_hits = res[4]
        else:
            # --- 1024-scale LMR (Phase B) ---
            lmr = 0
            lmr_stat_score = 0
            if search_context.enable_lmr and depth >= LMR_MIN_DEPTH:
                is_eligible = False
                if is_quiet_move and quiet_move_counter >= LMR_MIN_QUIET_MOVE_INDEX and moved_piece_type != -1:
                    is_eligible = True
                elif is_capture:
                    is_eligible = True

                if is_eligible:
                    # 1. Base LMR 1024-scale calculation:
                    r = compute_lmr_reduction_1024(
                        depth,
                        searched_legal_moves,
                        improving,
                        search_context.tune[TUNE_LMR_TABLE_SCALE],
                        search_context.tune[TUNE_LMR_NOT_IMP],
                    )

                    if tt_pv:
                        r += LMR_TTPV_INCREASE  # TT PV node increase (SF: 1006)
                        r -= LMR_TTPV_DECREASE_BASE  # TT PV decrease base (SF: 2766)
                        if is_pv:
                            r -= LMR_TTPV_PV_BONUS  # PV node bonus (SF: 1017)
                        if tt_hit:
                            tt_score = tt_score_raw
                            if tt_score > MATE_IN_MAX_PLY: tt_score -= ply
                            elif tt_score < -MATE_IN_MAX_PLY: tt_score += ply
                            if tt_score > alpha:
                                r -= LMR_TT_SCORE_GT_ALPHA
                            if tt_depth >= depth:
                                r -= (LMR_TT_DEPTH_GE + (LMR_TT_DEPTH_GE_CUT if cut_node else 0))

                    r += search_context.tune[TUNE_LMR_BASE_OFFSET]  # Base offset (SF: 714)
                    # Linear damping to log-scale LMR growth (SF: -mc*62); runtime-tunable
                    r -= searched_legal_moves * search_context.tune[TUNE_LMR_MC_FACTOR]

                    # Scale centipawn difference back to raw correction scale before dividing by LMR_CORRECTION_DIVISOR
                    correction_mag = abs(static_score - raw_static_eval)
                    r -= (correction_mag * CORRECTION_HISTORY_DIVISOR) // LMR_CORRECTION_DIVISOR

                    if cut_node:
                        r += search_context.tune[TUNE_LMR_CUTNODE]  # Cut node bonus (SF ~3995; default 2048)
                        if tt_move == NO_MOVE:
                            r += search_context.tune[TUNE_LMR_NO_TTMOVE]  # No TT move (SF: 1059)

                    if tt_capture:
                        r += search_context.tune[TUNE_LMR_TTCAP]  # TT capture bonus (SF: 1039)

                    if is_capture:
                        if not is_bad_capture:
                            r -= search_context.tune[TUNE_GOOD_CAP_RELIEF]
                        else:
                            r += search_context.tune[TUNE_BAD_CAP_BONUS]

                    is_pawn = (moved_piece_type % 6) == PAWN
                    if is_pawn:
                        to_rank = to_sq // 8
                        if ((original_side == WHITE and to_rank >= LMR_ADVANCED_PAWN_WHITE_RANK)
                                or (original_side == BLACK and to_rank <= LMR_ADVANCED_PAWN_BLACK_RANK)):
                            r -= LMR_ADVANCED_PAWN_RELIEF

                    if move == killer_1 or move == killer_2 or move == counter_move:
                        r -= search_context.tune[TUNE_KILLER_RELIEF]

                    child_cutoff_cnt = search_context.cutoff_cnt[ply + 1]
                    if child_cutoff_cnt > 1:
                        r += LMR_CUTOFF_CNT_BASE  # Cutoff count base (SF: 236)
                        if child_cutoff_cnt > 2:
                            r += LMR_CUTOFF_CNT_EXTRA  # Cutoff count extra (SF: 1079)
                        all_node = not is_pv and not cut_node
                        if all_node:
                            r += LMR_ALLNODE_EXTRA  # All-node extra (SF: 1143)

                    # History adjustment
                    if is_quiet_move:
                        lmr_stat_score = get_lmr_stat_score(search_context, ply, from_sq, to_sq, moved_piece_type)
                    else:
                        victim_type_lmr = unmake_info[1]
                        if victim_type_lmr >= 0:
                            victim_idx = victim_type_lmr % 6
                            cap_hist = search_context.capture_history[moved_piece_type, to_sq, victim_idx]
                        else:
                            cap_hist = 0
                            victim_idx = 0
                        # SF18: 809 * PieceValue[captured] / 128 + captHist
                        victim_piece_val = int(MG_MATERIAL_VALUES[victim_idx])
                        lmr_stat_score = (
                            LMR_CAPTURE_VICTIM_SCALE * victim_piece_val // LMR_CAPTURE_VICTIM_DIV + cap_hist
                        )

                    # SF19 Dynamic Depth Protection: scale up divisor at deeper plies to mitigate over-reduction
                    dyn_div = LMR_STAT_SCORE_DIV + (max(0, depth - LMR_DIVISOR_MIN_DEPTH) * search_context.tune[TUNE_LMR_DIV_STEP])
                    r -= trunc_div(
                        lmr_stat_score * search_context.tune[TUNE_LMR_HIST_SCALE], dyn_div
                    )

                    # Scale up reductions for expected ALL nodes
                    all_node = not is_pv and not cut_node
                    if all_node:
                        r += trunc_div(r * LMR_ALLNODE_SCALE_NUM, LMR_ALLNODE_SCALE_DENOM_BASE * depth + LMR_ALLNODE_SCALE_DENOM_OFFSET)

                    # Convert 1024-scale to integer ply
                    d = max(1, min(search_depth - trunc_div(r, 1024), search_depth + LMR_D_MAX_EXTRA))
                    lmr = search_depth - d

                    # Clamping & Safeguards (compute gives-check lazily ONLY when lmr > 0)
                    is_giving_check_after_move = False
                    if lmr > 0:
                        if not their_check_ready:
                            their_king_bb_s = piece_bbs[11] if side_to_move_s == WHITE else piece_bbs[5]
                            their_king_sq_s = get_lsb_index(their_king_bb_s) if their_king_bb_s else np.int8(0)
                            check_sq_pawn_s = PAWN_ATTACKS[side_to_move_s, their_king_sq_s]
                            check_sq_knight_s = KNIGHT_ATTACKS[their_king_sq_s]
                            check_sq_bishop_s = get_bishop_attacks(their_king_sq_s, all_occ_s)
                            check_sq_rook_s = get_rook_attacks(their_king_sq_s, all_occ_s)
                            check_sq_queen_s = check_sq_bishop_s | check_sq_rook_s
                            blockers_for_their_king_s, _ = get_blockers_for_king(piece_bbs, occupancy_bbs, opponent_side_s)
                            their_check_ready = True
                        to_bb_s = BB_SQUARES[to_sq]
                        base_piece_type = moved_piece_type % 6 if moved_piece_type != -1 else -1
                        if base_piece_type == PAWN:
                            if is_promotion:
                                promo_piece = get_promotion_piece(move)
                                if promo_piece == PROMO_KNIGHT:
                                    if check_sq_knight_s & to_bb_s:
                                        is_giving_check_after_move = True
                                else:
                                    their_king_bb_promo = piece_bbs[11] if original_side == WHITE else piece_bbs[5]
                                    their_king_sq_promo = get_lsb_index(their_king_bb_promo) if their_king_bb_promo else 0
                                    if is_square_attacked(piece_bbs, occupancy_bbs, int(their_king_sq_promo), int(original_side)):
                                        is_giving_check_after_move = True
                            else:
                                if check_sq_pawn_s & to_bb_s:
                                    is_giving_check_after_move = True
                        elif base_piece_type == KNIGHT:
                            if check_sq_knight_s & to_bb_s:
                                is_giving_check_after_move = True
                        elif base_piece_type == BISHOP:
                            if check_sq_bishop_s & to_bb_s:
                                is_giving_check_after_move = True
                        elif base_piece_type == ROOK:
                            if check_sq_rook_s & to_bb_s:
                                is_giving_check_after_move = True
                        elif base_piece_type == QUEEN:
                            if check_sq_queen_s & to_bb_s:
                                is_giving_check_after_move = True

                        if not is_giving_check_after_move:
                            if blockers_for_their_king_s & BB_SQUARES[from_sq]:
                                if not (LINE_BB[from_sq, to_sq] & their_king_bb_s):
                                    is_giving_check_after_move = True

                        if not is_giving_check_after_move and flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
                            their_king_bb_post = piece_bbs[11] if original_side == WHITE else piece_bbs[5]
                            their_king_sq_post = get_lsb_index(their_king_bb_post) if their_king_bb_post else 0
                            if is_square_attacked(piece_bbs, occupancy_bbs, int(their_king_sq_post), int(original_side)):
                                is_giving_check_after_move = True

                        if not is_giving_check_after_move and flag == SPECIAL_MOVE_FLAG_CASTLING:
                            their_king_bb_castle = piece_bbs[11] if original_side == WHITE else piece_bbs[5]
                            their_king_sq_castle = get_lsb_index(their_king_bb_castle) if their_king_bb_castle else 0
                            if is_square_attacked(piece_bbs, occupancy_bbs, int(their_king_sq_castle), int(original_side)):
                                is_giving_check_after_move = True

                    if is_giving_check_after_move:
                        lmr = max(0, lmr - 1)

                    lmr = max(0, min(lmr, search_depth - 1))

            search_context.reduction_stack[ply + 1] = lmr
            if lmr > 0:
                _diag_add(search_context, DIAG_LMR_TRY)
                if search_context.diag_enabled:
                    if lmr == 1:
                        _diag_add(search_context, DIAG_LMR_R1_TRY)
                    elif lmr == 2:
                        _diag_add(search_context, DIAG_LMR_R2_TRY)
                    else:
                        _diag_add(search_context, DIAG_LMR_R3P_TRY)
                    if is_quiet_move:
                        _diag_add(search_context, DIAG_LMR_QUIET_TRY)
                    else:
                        _diag_add(search_context, DIAG_LMR_CAPTURE_TRY)
            child_cut_node = _b_true() if lmr > 0 else (not cut_node)
            res = _search(
                piece_bbs, occupancy_bbs, game_state, _i32(search_depth - lmr),
                _i32(-alpha - 1), _i32(-alpha), search_context, _i32(ply + 1),
                _u16(NO_MOVE), _b_false(), child_cut_node,
            )
            evaluation = -res[0]
            child_nodes = res[2]; child_q_nodes = res[3]; child_tt_hits = res[4]

            if lmr > 0 and evaluation > alpha and search_context.diag_enabled:
                if lmr == 1:
                    _diag_add(search_context, DIAG_LMR_R1_FAIL_HIGH)
                elif lmr == 2:
                    _diag_add(search_context, DIAG_LMR_R2_FAIL_HIGH)
                else:
                    _diag_add(search_context, DIAG_LMR_R3P_FAIL_HIGH)
                if is_quiet_move:
                    _diag_add(search_context, DIAG_LMR_QUIET_FAIL_HIGH)
                else:
                    _diag_add(search_context, DIAG_LMR_CAPTURE_FAIL_HIGH)

            if (not search_context.stop_flag[0]) and evaluation > alpha:
                do_full_pv_search = is_pv and evaluation < beta
                adjusted_depth = search_depth
                
                if lmr > 0:
                    # LMR failed high on zero window. Verify with adjusted depth and zero window.
                    lmr_depth = search_depth - lmr
                    do_deeper = (lmr_depth < search_depth) and (evaluation > max_eval + LMR_RESEARCH_DEEPER_MARGIN)
                    do_shallower = (evaluation < max_eval + LMR_RESEARCH_SHALLOWER_MARGIN)
                    if search_context.diag_enabled:
                        if do_deeper:
                            _diag_add(search_context, DIAG_LMR_RESEARCH_DEEPER)
                        if do_shallower:
                            _diag_add(search_context, DIAG_LMR_RESEARCH_SHALLOWER)
                    adjusted_depth = search_depth + (1 if do_deeper else 0) - (1 if do_shallower else 0)
                    adjusted_depth = max(1, min(adjusted_depth, search_depth + 1))
                    
                    if adjusted_depth > lmr_depth:
                        # 只有在調整後深度大於先前已搜尋的 LMR 深度時，才進行重新搜尋
                        _diag_add(search_context, DIAG_LMR_RESEARCH)
                        search_context.reduction_stack[ply + 1] = 0
                        res = _search(
                            piece_bbs, occupancy_bbs, game_state, _i32(adjusted_depth),
                            _i32(-alpha - 1), _i32(-alpha), search_context, _i32(ply + 1),
                            _u16(NO_MOVE), _b_false(), not cut_node,
                        )
                        evaluation = -res[0]
                        child_nodes += res[2]; child_q_nodes += res[3]; child_tt_hits += res[4]
                        if evaluation > alpha:
                            if search_context.diag_enabled:
                                _diag_add(search_context, DIAG_LMR_RESEARCH_KEEP)
                                if is_quiet_move:
                                    _diag_add(search_context, DIAG_POST_LMR_BONUS_SAMPLE)
                                    if search_context.butterfly_history[from_sq, to_sq] >= 0:
                                        _diag_add(
                                            search_context,
                                            DIAG_POST_LMR_BONUS_BUTTERFLY_NONNEG,
                                        )
                                    if lmr_stat_score >= 0:
                                        _diag_add(
                                            search_context,
                                            DIAG_POST_LMR_BONUS_STAT_NONNEG,
                                        )
                        else:
                            if search_context.diag_enabled:
                                _diag_add(search_context, DIAG_LMR_RESEARCH_REJECT)
                                if is_quiet_move:
                                    _diag_add(search_context, DIAG_POST_LMR_MALUS_SAMPLE)
                                    if search_context.butterfly_history[from_sq, to_sq] >= 0:
                                        _diag_add(
                                            search_context,
                                            DIAG_POST_LMR_MALUS_BUTTERFLY_NONNEG,
                                        )
                                    if lmr_stat_score >= 0:
                                        _diag_add(
                                            search_context,
                                            DIAG_POST_LMR_MALUS_STAT_NONNEG,
                                        )
                    elif search_context.diag_enabled:
                        _diag_add(search_context, DIAG_LMR_FAIL_HIGH_UNVERIFIED)
                        if is_quiet_move:
                            _diag_add(search_context, DIAG_POST_LMR_UNVERIFIED_SAMPLE)
                    
                    if is_pv and evaluation > alpha and evaluation < beta:
                        do_full_pv_search = True
                    else:
                        do_full_pv_search = False
                
                if (not search_context.stop_flag[0]) and do_full_pv_search:
                    # Re-search with full window
                    search_context.reduction_stack[ply + 1] = 0
                    res = _search(
                        piece_bbs, occupancy_bbs, game_state, _i32(adjusted_depth),
                        _i32(-beta), _i32(-alpha), search_context, _i32(ply + 1),
                        _u16(NO_MOVE), is_pv, _b_false(),
                    )
                    evaluation = -res[0]
                    child_nodes += res[2]; child_q_nodes += res[3]; child_tt_hits += res[4]

        unmake_move(piece_bbs, occupancy_bbs, game_state, move, unmake_info)

        # Count the child before propagating a stop.  Otherwise fixed-node and
        # timed searches under-report the interrupted iteration while the
        # shared all-node timer correctly observed those nodes.
        nodes_searched += child_nodes; quiescence_nodes += child_q_nodes; tt_hits += child_tt_hits

        if search_context.stop_flag[0]:
            if ply == 0 and root_cand_valid:
                return (np.int32(root_cand_score), np.uint16(root_cand_move), nodes_searched, quiescence_nodes, tt_hits)
            return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

        if ply == 0:
            if searched_legal_moves == 1 or evaluation > alpha:
                root_cand_valid = True
                root_cand_move = np.uint16(move)
                root_cand_score = np.int32(evaluation)
                search_context.pv_table[0, 0] = move
                i = 1
                if 1 < MAX_PLY:
                    j = 1
                    while j < MAX_PLY and search_context.pv_table[1, j] != NO_MOVE:
                        search_context.pv_table[0, i] = search_context.pv_table[1, j]
                        i += 1
                        j += 1
                if i < MAX_PLY:
                    search_context.pv_table[0, i] = NO_MOVE

            if evaluation > max_eval:
                max_eval = np.int32(evaluation)
                if searched_legal_moves == 1 or evaluation > alpha:
                    best_move = move
                    best_moved_piece = np.int8(moved_piece_type)
                    best_is_capture = is_capture
                    best_victim_type = np.int8(unmake_info[1] % 6) if (is_capture and unmake_info[1] != -1) else np.int8(-1)
        else:
            if evaluation > max_eval:
                max_eval, best_move = np.int32(evaluation), move
                best_moved_piece = np.int8(moved_piece_type)
                best_is_capture = is_capture
                best_victim_type = np.int8(unmake_info[1] % 6) if (is_capture and unmake_info[1] != -1) else np.int8(-1)
                if is_pv:
                    search_context.pv_table[ply, ply] = move
                    i = ply + 1
                    if ply + 1 < MAX_PLY:
                        j = ply + 1
                        while j < MAX_PLY and search_context.pv_table[ply + 1, j] != NO_MOVE:
                            search_context.pv_table[ply, i] = search_context.pv_table[ply + 1, j]
                            i += 1; j += 1
                    if i < MAX_PLY:
                        search_context.pv_table[ply, i] = NO_MOVE

        # Alpha-raise depth reduction (SF18 spirit): after a non-fail-high improvement,
        # remaining siblings at this node use shallower depth. Applies on PV too
        # (null-window non-PV almost never has alpha < score < beta). HCE: skip root
        # (ply > 0) so bestmove ranking stays full-width; band/delta from constants.
        if evaluation > alpha + ALPHA_RAISE_MIN_IMPROVEMENT:
            if evaluation < beta:
                if (ENABLE_ALPHA_RAISE_DEPTH_REDUCTION and ply > 0
                        and depth > ALPHA_RAISE_DEPTH_LO and depth < ALPHA_RAISE_DEPTH_HI
                        and not is_decisive(evaluation)):
                    depth -= ALPHA_RAISE_DEPTH_DELTA
                    if depth < 1:
                        depth = 1
            alpha = evaluation
        elif evaluation > alpha:
            # Raised alpha but below min-improvement threshold: update window only
            alpha = evaluation
        if alpha >= beta:
            search_context.cutoff_cnt[ply] += 1
            _diag_add(search_context, DIAG_CUT_NODES)
            _diag_add(search_context, DIAG_CUT_MOVE_SUM, searched_legal_moves)
            if searched_legal_moves == 1:
                _diag_add(search_context, DIAG_CUT_FIRST)
            if search_context.diag_enabled:
                _diag_add(
                    search_context,
                    DIAG_ORDER_CUT_BASE + diag_picker_source_s,
                )
                _diag_add(
                    search_context,
                    DIAG_ORDER_NODES_BEFORE_CUT_SUM,
                    diag_nodes_before_move_s,
                )
                if is_quiet_move:
                    _diag_add(search_context, DIAG_ORDER_QUIET_CUT)
                    _diag_add(
                        search_context,
                        DIAG_ORDER_QUIET_CUT_RANK_SUM,
                        quiet_moves_tried_count,
                    )
                    if move == killer_1:
                        _diag_add(search_context, DIAG_ORDER_KILLER1_CUT)
                    elif move == killer_2:
                        _diag_add(search_context, DIAG_ORDER_KILLER2_CUT)
                    elif move == counter_move:
                        _diag_add(search_context, DIAG_ORDER_COUNTER_CUT)

            # Update killer moves on beta cutoff for quiet moves (SF18 Step 20)
            if is_quiet_move and not is_exclusion_search:
                if move != search_context.killer_moves[ply * 2]:
                    search_context.killer_moves[ply * 2 + 1] = search_context.killer_moves[ply * 2]
                    search_context.killer_moves[ply * 2] = move
            break

    if legal_moves_tried == 0 and pruned_moves == 0:
        # Singular verification excludes the TT move deliberately. If no
        # alternative legal move remains, this is a fail-low, not a real
        # mate/stalemate terminal (Stockfish 11/18 Step 20).
        if is_exclusion_search:
            return (np.int32(original_alpha), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
        if is_currently_in_check:
            return (np.int32(-MATE_SCORE + ply), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
        else:
            return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)

    if max_eval == -INFINITY:
        max_eval = original_alpha

    # M3: Apply 50-move scale-down to non-mate evaluations
    if fifty_move_scale < FIFTY_MOVE_MAX_SCALE and abs(max_eval) < MATE_IN_MAX_PLY:
        max_eval = max_eval * fifty_move_scale // FIFTY_MOVE_MAX_SCALE

    # A1: SF18 Fail-High Smoothing (主搜尋深度加權平滑)
    # 只有在 fail-high 且非 decisive (非將死分數) 時才進行平滑
    if max_eval >= beta and abs(max_eval) < MATE_IN_MAX_PLY and abs(alpha) < MATE_IN_MAX_PLY:
        max_eval = np.int32(trunc_div(max_eval * depth + beta, depth + 1))

    final_flag = TT_FLAG_ALPHA if max_eval <= original_alpha else (TT_FLAG_BETA if max_eval >= beta else TT_FLAG_EXACT)

    # ==========================================
    # STEP 21: Unified Move Stats Update (Stockfish 17/18 Step 21)
    # ==========================================
    # If a move improved alpha (PV node or beta cutoff), update all history tables
    # for best_move and penalize inferior searched moves with malus.
    if final_flag != TT_FLAG_ALPHA and best_move != NO_MOVE and not is_exclusion_search:
        # Phase 1a: linear bonus/malus
        bonus = min(search_context.tune[TUNE_HIST_BONUS_SCALE] * depth, search_context.tune[TUNE_HIST_BONUS_CAP])
        malus = min(search_context.tune[TUNE_HIST_BONUS_SCALE] * depth, search_context.tune[TUNE_HIST_MALUS_CAP])

        # Node Width Scaling
        if not is_pv:
            bonus += bonus * (quiet_moves_tried_count + capture_moves_tried_count) // HISTORY_NODE_WIDTH_DIV

        # --- Refutation Penalty ---
        if ply > 0:
            parent_was_capture = search_context.move_is_capture_stack[ply - 1]
            parent_move = search_context.move_stack[ply - 1]
            parent_aggressor = search_context.piece_stack[ply - 1]

            if (parent_move != NO_MOVE and parent_aggressor != -1
                    and not parent_was_capture
                    and get_special_move_flag(parent_move) != SPECIAL_MOVE_FLAG_PROMOTION):
                parent_move_count = search_context.move_count_stack[ply - 1]
                parent_tt_hit = search_context.tt_hit_stack[ply - 1]

                if parent_move_count == 1 + (1 if parent_tt_hit else 0):
                    refute_malus = malus

                    if ply > 1:
                        prev_move_1 = search_context.move_stack[ply - 2]
                        prev_piece_1 = search_context.piece_stack[ply - 2]
                        if prev_move_1 != NO_MOVE and prev_piece_1 != -1:
                            update_continuation_history(search_context, 0, prev_move_1, prev_piece_1, parent_move, parent_aggressor, -refute_malus)
                    if ply > 2:
                        prev_move_2 = search_context.move_stack[ply - 3]
                        prev_piece_2 = search_context.piece_stack[ply - 3]
                        if prev_move_2 != NO_MOVE and prev_piece_2 != -1:
                            update_continuation_history(search_context, 1, prev_move_2, prev_piece_2, parent_move, parent_aggressor, -refute_malus)
                    if ply > 3:
                        prev_move_3 = search_context.move_stack[ply - 4]
                        prev_piece_3 = search_context.piece_stack[ply - 4]
                        if prev_move_3 != NO_MOVE and prev_piece_3 != -1:
                            update_continuation_history(search_context, 2, prev_move_3, prev_piece_3, parent_move, parent_aggressor, -refute_malus)
                    if ply > 4:
                        prev_move_4 = search_context.move_stack[ply - 5]
                        prev_piece_4 = search_context.piece_stack[ply - 5]
                        if prev_move_4 != NO_MOVE and prev_piece_4 != -1:
                            update_continuation_history(search_context, 3, prev_move_4, prev_piece_4, parent_move, parent_aggressor, -refute_malus)
                    if ply > 6:
                        prev_move_6 = search_context.move_stack[ply - 7]
                        prev_piece_6 = search_context.piece_stack[ply - 7]
                        if prev_move_6 != NO_MOVE and prev_piece_6 != -1:
                            update_continuation_history(search_context, 4, prev_move_6, prev_piece_6, parent_move, parent_aggressor, -refute_malus)

        # --- Best Move Capture History Bonus ---
        if best_is_capture and best_moved_piece != -1:
            if best_victim_type != -1:
                best_to_sq = get_to_square(best_move)
                update_capture_history(search_context.capture_history, best_moved_piece, best_to_sq, best_victim_type, bonus)
                _diag_add(search_context, DIAG_HIST_CAP_BONUS)

        # --- Capture Malus to all previous capture moves that failed low ---
        cap_malus = malus * CAPTURE_MALUS_SCALE_NUM // CAPTURE_MALUS_SCALE_DEN
        for c_idx in range(capture_moves_tried_count):
            bad_cap_move = capture_moves_tried[c_idx]
            if bad_cap_move == best_move:
                continue
            bad_cap_agg = capture_aggressor_tried[c_idx]
            bad_cap_vic = capture_victim_tried[c_idx]
            bad_cap_to = capture_tosq_tried[c_idx]
            update_capture_history(search_context.capture_history, bad_cap_agg, bad_cap_to, bad_cap_vic, -cap_malus)
            _diag_add(search_context, DIAG_HIST_CAP_MALUS)

        # --- Best Move Quiet History Bonus & Malus ---
        if not best_is_capture and get_special_move_flag(best_move) != SPECIAL_MOVE_FLAG_PROMOTION and best_moved_piece != -1:
            aggressor_type = best_moved_piece
            best_to_sq = get_to_square(best_move)
            best_from_sq = get_from_square(best_move)

            # Apply Gravity Bonus to the best quiet move
            update_history(search_context.history_table, aggressor_type, best_to_sq, bonus)
            update_butterfly_history(search_context.butterfly_history, best_from_sq, best_to_sq, bonus)
            update_pawn_history(search_context.pawn_history, pawn_key_idx, aggressor_type, best_to_sq, bonus)
            _diag_add(search_context, DIAG_HIST_QUIET_BONUS)
            _diag_add(search_context, DIAG_HIST_PIECE_TO_UPD)
            _diag_add(search_context, DIAG_HIST_PAWN_UPD)
            _diag_add(search_context, DIAG_HIST_CONT_UPD)

            # Continuation History Update (Bonus)
            if ply > 0:
                prev_move_played = search_context.move_stack[ply - 1]
                prev_piece_played = search_context.piece_stack[ply - 1]
                if prev_move_played != NO_MOVE and prev_piece_played != -1:
                    update_continuation_history(search_context, 0, prev_move_played, prev_piece_played, best_move, aggressor_type, bonus)

            if ply > 1:
                prev_move_played = search_context.move_stack[ply - 2]
                prev_piece_played = search_context.piece_stack[ply - 2]
                if prev_move_played != NO_MOVE and prev_piece_played != -1:
                    update_continuation_history(search_context, 1, prev_move_played, prev_piece_played, best_move, aggressor_type, bonus)

            if ply > 2:
                prev_move_played = search_context.move_stack[ply - 3]
                prev_piece_played = search_context.piece_stack[ply - 3]
                if prev_move_played != NO_MOVE and prev_piece_played != -1:
                    update_continuation_history(search_context, 2, prev_move_played, prev_piece_played, best_move, aggressor_type, bonus)

            if ply > 3:
                prev_move_played = search_context.move_stack[ply - 4]
                prev_piece_played = search_context.piece_stack[ply - 4]
                if prev_move_played != NO_MOVE and prev_piece_played != -1:
                    update_continuation_history(search_context, 3, prev_move_played, prev_piece_played, best_move, aggressor_type, bonus)

            if ply > 5:
                prev_move_played = search_context.move_stack[ply - 6]
                prev_piece_played = search_context.piece_stack[ply - 6]
                if prev_move_played != NO_MOVE and prev_piece_played != -1:
                    update_continuation_history(search_context, 4, prev_move_played, prev_piece_played, best_move, aggressor_type, bonus)

            if ply < 5:
                lph_bonus = trunc_div(bonus * HISTORY_LPH_SCALE_NUM, HISTORY_LPH_SCALE_DEN)
                curr = np.int32(search_context.low_ply_history[ply, best_move])
                clamped = min(max(lph_bonus, -LOW_PLY_HISTORY_MAX), LOW_PLY_HISTORY_MAX)
                search_context.low_ply_history[ply, best_move] = curr + clamped - trunc_div(curr * abs(clamped), LOW_PLY_HISTORY_MAX)
                _diag_add(search_context, DIAG_HIST_LPH_UPD)

            # Update Counter Move (Phase 1a: prev_piece x prev_to)
            if ply > 0:
                prev_move_played = search_context.move_stack[ply - 1]
                prev_piece_cm = search_context.piece_stack[ply - 1]
                if prev_move_played != NO_MOVE and prev_piece_cm != -1:
                    search_context.counter_moves[prev_piece_cm, get_to_square(prev_move_played)] = best_move

            # Apply History Malus to all previous quiet moves that failed low
            actual_malus = malus * search_context.tune[TUNE_HIST_MALUS_SCALE] // HISTORY_QUIET_MALUS_SCALE_DEN
            for q_idx in range(quiet_moves_tried_count):
                bad_move = quiet_moves_tried[q_idx]
                if bad_move == best_move:
                    continue
                bad_from = get_from_square(bad_move)
                bad_to = get_to_square(bad_move)
                bad_aggressor = quiet_pieces_tried[q_idx]
                if bad_aggressor == -1:
                    continue
                update_history(search_context.history_table, bad_aggressor, bad_to, -actual_malus)
                update_butterfly_history(search_context.butterfly_history, bad_from, bad_to, -actual_malus)
                update_pawn_history(search_context.pawn_history, pawn_key_idx, bad_aggressor, bad_to, -actual_malus)
                _diag_add(search_context, DIAG_HIST_QUIET_MALUS)
                _diag_add(search_context, DIAG_HIST_PIECE_TO_UPD)
                _diag_add(search_context, DIAG_HIST_PAWN_UPD)
                _diag_add(search_context, DIAG_HIST_CONT_UPD)

                # Continuation History Update (Malus)
                if ply > 0:
                    prev_move_played = search_context.move_stack[ply - 1]
                    prev_piece_played = search_context.piece_stack[ply - 1]
                    if prev_move_played != NO_MOVE and prev_piece_played != -1:
                        update_continuation_history(search_context, 0, prev_move_played, prev_piece_played, bad_move, bad_aggressor, -actual_malus)

                if ply > 1:
                    prev_move_played = search_context.move_stack[ply - 2]
                    prev_piece_played = search_context.piece_stack[ply - 2]
                    if prev_move_played != NO_MOVE and prev_piece_played != -1:
                        update_continuation_history(search_context, 1, prev_move_played, prev_piece_played, bad_move, bad_aggressor, -actual_malus)

                if ply > 2:
                    prev_move_played = search_context.move_stack[ply - 3]
                    prev_piece_played = search_context.piece_stack[ply - 3]
                    if prev_move_played != NO_MOVE and prev_piece_played != -1:
                        update_continuation_history(search_context, 2, prev_move_played, prev_piece_played, bad_move, bad_aggressor, -actual_malus)

                if ply > 3:
                    prev_move_played = search_context.move_stack[ply - 4]
                    prev_piece_played = search_context.piece_stack[ply - 4]
                    if prev_move_played != NO_MOVE and prev_piece_played != -1:
                        update_continuation_history(search_context, 3, prev_move_played, prev_piece_played, bad_move, bad_aggressor, -actual_malus)

                if ply > 5:
                    prev_move_played = search_context.move_stack[ply - 6]
                    prev_piece_played = search_context.piece_stack[ply - 6]
                    if prev_move_played != NO_MOVE and prev_piece_played != -1:
                        update_continuation_history(search_context, 4, prev_move_played, prev_piece_played, bad_move, bad_aggressor, -actual_malus)

                if ply < 5:
                    lph_malus = trunc_div(actual_malus * HISTORY_LPH_SCALE_NUM, HISTORY_LPH_SCALE_DEN)
                    curr = np.int32(search_context.low_ply_history[ply, bad_move])
                    clamped = min(max(-lph_malus, -LOW_PLY_HISTORY_MAX), LOW_PLY_HISTORY_MAX)
                    search_context.low_ply_history[ply, bad_move] = curr + clamped - trunc_div(curr * abs(clamped), LOW_PLY_HISTORY_MAX)

                actual_malus = actual_malus * search_context.tune[TUNE_HIST_MALUS_DECAY] // HISTORY_QUIET_MALUS_DECAY_DEN

    # --- Opponent Move Bonus (Fail-Low / Alpha Flag Bonus) ---
    elif (final_flag == TT_FLAG_ALPHA and not is_exclusion_search
          and ply > 0 and legal_moves_tried > FAIL_LOW_MIN_LEGAL_MOVES):
        prev_move = search_context.move_stack[ply - 1]
        prev_piece = search_context.piece_stack[ply - 1]
        
        # Reward the opponent's previous quiet move if it successfully caused us to fail low
        if (prev_move != NO_MOVE and prev_piece != -1
                and not search_context.move_is_capture_stack[ply - 1]
                and get_special_move_flag(prev_move) != SPECIAL_MOVE_FLAG_PROMOTION):
            if (prev_piece % 6) != 0:
                prev_to = get_to_square(prev_move)
                prev_from = get_from_square(prev_move)
                pawn_key_idx = game_state[PAWN_KEY_INDEX] & PAWN_HISTORY_MASK
                
                base_bonus = min(search_context.tune[TUNE_HIST_BONUS_SCALE] * depth, search_context.tune[TUNE_HIST_BONUS_CAP])
                sub_bonus = base_bonus // 4
                
                update_pawn_history(search_context.pawn_history, pawn_key_idx, prev_piece, prev_to, sub_bonus)
                update_history(search_context.history_table, prev_piece, prev_to, sub_bonus)
                update_butterfly_history(search_context.butterfly_history, prev_from, prev_to, sub_bonus)
                _diag_add(search_context, DIAG_HIST_FAIL_LOW)
                _diag_add(search_context, DIAG_HIST_PIECE_TO_UPD)
                _diag_add(search_context, DIAG_HIST_PAWN_UPD)
                _diag_add(search_context, DIAG_HIST_CONT_UPD)
                
                if ply > 1:
                    our_prev_move = search_context.move_stack[ply - 2]
                    our_prev_piece = search_context.piece_stack[ply - 2]
                    if our_prev_move != NO_MOVE and our_prev_piece != -1:
                        update_continuation_history(search_context, 0, our_prev_move, our_prev_piece, prev_move, prev_piece, sub_bonus)

                if ply > 2:
                    opp_prev_move = search_context.move_stack[ply - 3]
                    opp_prev_piece = search_context.piece_stack[ply - 3]
                    if opp_prev_move != NO_MOVE and opp_prev_piece != -1:
                        update_continuation_history(search_context, 1, opp_prev_move, opp_prev_piece, prev_move, prev_piece, sub_bonus)

                if ply > 3:
                    our_prev_move_2 = search_context.move_stack[ply - 4]
                    our_prev_piece_2 = search_context.piece_stack[ply - 4]
                    if our_prev_move_2 != NO_MOVE and our_prev_piece_2 != -1:
                        update_continuation_history(search_context, 2, our_prev_move_2, our_prev_piece_2, prev_move, prev_piece, sub_bonus)

                if ply > 4:
                    opp_prev_move_2 = search_context.move_stack[ply - 5]
                    opp_prev_piece_2 = search_context.piece_stack[ply - 5]
                    if opp_prev_move_2 != NO_MOVE and opp_prev_piece_2 != -1:
                        update_continuation_history(search_context, 3, opp_prev_move_2, opp_prev_piece_2, prev_move, prev_piece, sub_bonus)
 
                if ply > 6:
                    opp_prev_move_3 = search_context.move_stack[ply - 7]
                    opp_prev_piece_3 = search_context.piece_stack[ply - 7]
                    if opp_prev_move_3 != NO_MOVE and opp_prev_piece_3 != -1:
                        update_continuation_history(search_context, 4, opp_prev_move_3, opp_prev_piece_3, prev_move, prev_piece, sub_bonus)

    # --- Update Correction History ---
    if (not is_exclusion_search and depth >= CORRECTION_HISTORY_UPDATE_DEPTH
            and not is_currently_in_check and abs(max_eval) < MATE_SCORE - MAX_PLY):
        # Only update if we have a valid static eval (raw_static_eval != -INFINITY)
        if raw_static_eval != -INFINITY:
            pawn_key = game_state[PAWN_KEY_INDEX]
            minor_key = game_state[MINOR_KEY_INDEX]
            np_white_key = game_state[NON_PAWN_KEY_WHITE_INDEX]
            np_black_key = game_state[NON_PAWN_KEY_BLACK_INDEX]
            side = game_state[0]
            
            # Bug #1 Part A: at ply > 0, best_move is set on move 1 even on fail-low
            # (TT_FLAG_ALPHA), which previously made `best_move != NO_MOVE` unconditionally
            # True and left negative correction history 100% dead code. Align with SF19
            # search.cpp:1631-1637: a proven best move exists only when alpha was raised.
            has_best_move = (final_flag != TT_FLAG_ALPHA) and (best_move != NO_MOVE)
            is_capture_or_promo = False
            if has_best_move:
                to_sq = get_to_square(best_move)
                move_flag = get_special_move_flag(best_move)
                enemy_side = 1 - side
                is_capture_or_promo = (
                    ((occupancy_bbs[enemy_side] & BB_SQUARES[to_sq]) != 0)
                    or (move_flag == SPECIAL_MOVE_FLAG_EN_PASSANT)
                    or (move_flag == SPECIAL_MOVE_FLAG_PROMOTION)
                )

            # Bug #2: never train correction history against a lazy=True crude eval
            # (missing tempo/pawns/king-safety/mobility/threats). Upgrade to full HCE
            # on quiet depth >= 4 nodes that haven't upgraded yet; this also lets TT
            # store the exact full static_eval below.
            if not is_capture_or_promo and not static_eval_is_full:
                raw_static_eval, _, _ = _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, False, search_context)
                static_score = apply_correction_history_score(game_state, search_context, raw_static_eval, ply)
                static_eval_is_full = True

            if not is_capture_or_promo and (max_eval > static_score) == has_best_move:
                # Based on static_score calculation of bonus
                diff = max_eval - static_score
                if diff != 0:
                    bonus = trunc_div(
                        diff * depth,
                        (CORRECTION_BONUS_HAS_MOVE_DIV if has_best_move else CORRECTION_BONUS_NO_MOVE_DIV),
                    )
                    
                    # Limit single bonus to 1/4 of the total limit
                    bonus = min(max(bonus, -CORRECTION_HISTORY_LIMIT // 4), CORRECTION_HISTORY_LIMIT // 4)

                    # Apply outer scaling (SF18: 1114 * bonus / 1024; we use OUTER_SCALE)
                    bonus = trunc_div(bonus * CORRECTION_HISTORY_OUTER_SCALE, 1024)

                    # Absolute White perspective for Pawn and Minor
                    white_bonus = bonus if side == WHITE else -bonus

                    # Update Pawn Correction (white-absolute)
                    idx_pawn = pawn_key & CORRECTION_HISTORY_MASK
                    curr_pawn = search_context.pawn_correction_history[idx_pawn]
                    search_context.pawn_correction_history[idx_pawn] = curr_pawn + white_bonus - trunc_div(curr_pawn * abs(white_bonus), CORRECTION_HISTORY_LIMIT)

                    # Update Minor Correction (white-absolute)
                    idx_minor = minor_key & CORRECTION_HISTORY_MASK
                    curr_minor = search_context.minor_correction_history[idx_minor]
                    scaled_minor_bonus = trunc_div(
                        white_bonus * CORRECTION_MINOR_SCALE_NUM, CORRECTION_MINOR_SCALE_DEN
                    )
                    search_context.minor_correction_history[idx_minor] = curr_minor + scaled_minor_bonus - trunc_div(curr_minor * abs(scaled_minor_bonus), CORRECTION_HISTORY_LIMIT)

                    # Update Non-Pawn Correction (side-exclusive, relative to Side to Move)
                    scaled_np_bonus = trunc_div(
                        bonus * CORRECTION_NP_SCALE_NUM, CORRECTION_NP_SCALE_DEN
                    )
                    if side == WHITE:
                        idx_np = np_white_key & CORRECTION_HISTORY_MASK
                        curr_np = search_context.non_pawn_correction_history_white[idx_np]
                        search_context.non_pawn_correction_history_white[idx_np] = curr_np + scaled_np_bonus - trunc_div(curr_np * abs(scaled_np_bonus), CORRECTION_HISTORY_LIMIT)
                    else:
                        idx_np = np_black_key & CORRECTION_HISTORY_MASK
                        curr_np = search_context.non_pawn_correction_history_black[idx_np]
                        search_context.non_pawn_correction_history_black[idx_np] = curr_np + scaled_np_bonus - trunc_div(curr_np * abs(scaled_np_bonus), CORRECTION_HISTORY_LIMIT)

                    # Update Continuation Correction History
                    if ply > 0:
                        m_prev = search_context.move_stack[ply - 1]
                        pc_prev = search_context.piece_stack[ply - 1]
                        if m_prev != NO_MOVE and pc_prev != -1:
                            to_prev = get_to_square(m_prev)
                            
                            # Update 2-ply offset
                            if ply >= 2:
                                m_2 = search_context.move_stack[ply - 2]
                                pc_2 = search_context.piece_stack[ply - 2]
                                if m_2 != NO_MOVE and pc_2 != -1:
                                    bonus_2 = trunc_div(
                                        bonus * CORRECTION_CONT_2PLY_NUM, CORRECTION_CONT_SCALE_DEN
                                    )
                                    curr_val = search_context.continuation_correction_history[pc_2, get_to_square(m_2), pc_prev, to_prev]
                                    search_context.continuation_correction_history[pc_2, get_to_square(m_2), pc_prev, to_prev] = \
                                        curr_val + bonus_2 - trunc_div(curr_val * abs(bonus_2), CORRECTION_HISTORY_LIMIT)
                                        
                            # Update 4-ply offset
                            if ply >= 4:
                                m_4 = search_context.move_stack[ply - 4]
                                pc_4 = search_context.piece_stack[ply - 4]
                                if m_4 != NO_MOVE and pc_4 != -1:
                                    bonus_4 = trunc_div(
                                        bonus * CORRECTION_CONT_4PLY_NUM, CORRECTION_CONT_SCALE_DEN
                                    )
                                    curr_val = search_context.continuation_correction_history[pc_4, get_to_square(m_4), pc_prev, to_prev]
                                    search_context.continuation_correction_history[pc_4, get_to_square(m_4), pc_prev, to_prev] = \
                                        curr_val + bonus_4 - trunc_div(curr_val * abs(bonus_4), CORRECTION_HISTORY_LIMIT)

    tt_score = max_eval
    if tt_score > MATE_IN_MAX_PLY: tt_score += ply
    elif tt_score < -MATE_IN_MAX_PLY: tt_score -= ply
    # Bug #2: only store full (lazy=False) HCE into TT.static_eval so QSearch never
    # reads a crude Material+PST+Imbalance lazy score as its leaf stand_pat.
    tt_static_eval_to_store = np.int16(32767)
    if static_eval_is_full and raw_static_eval != -INFINITY and abs(raw_static_eval) < MATE_SCORE - MAX_PLY:
        tt_static_eval_to_store = np.int16(raw_static_eval)

    # Propagate ttPv on fail-low (Alpha Flag)
    if final_flag == TT_FLAG_ALPHA and ply > 0:
        tt_pv = tt_pv or search_context.tt_pv_stack[ply - 1]
        search_context.tt_pv_stack[ply] = tt_pv

    if not is_exclusion_search:
        store_tt(
            search_context.transposition_table, tt_key, int(_i32(depth)), int(tt_score),
            tt_static_eval_to_store, int(final_flag), np.uint16(best_move),
            search_context.tt_generation, bool(tt_pv),
        )

    ret_best_move = root_cand_move if (ply == 0 and root_cand_valid) else best_move
    return (np.int32(max_eval), np.uint16(ret_best_move), nodes_searched, quiescence_nodes, tt_hits)

def reset_search_diagnostics(search_context):
    """Zero tree-efficiency counters (safe from pure Python)."""
    search_context.diag_stats[:] = 0


def _table_energy_stats(arr, ceiling):
    """Return mean|x|, p50|x|, % near ±ceiling for a history ndarray."""
    flat = np.asarray(arr, dtype=np.int64).ravel()
    if flat.size == 0:
        return {"mean_abs": 0.0, "p50_abs": 0.0, "sat_pct": 0.0, "n": 0}
    absv = np.abs(flat)
    thr = max(1, int(0.90 * abs(ceiling)))
    sat = float(np.mean(absv >= thr) * 100.0)
    return {
        "mean_abs": float(np.mean(absv)),
        "p50_abs": float(np.median(absv)),
        "sat_pct": sat,
        "n": int(flat.size),
    }


def format_history_table_stats(search_context) -> str:
    """Energy / saturation snapshot of history tables (Python-side)."""
    rows = [
        ("piece_to/history", search_context.history_table, HISTORY_MAX_MAIN),
        ("butterfly", search_context.butterfly_history, HISTORY_MAX_BUTTERFLY),
        ("capture", search_context.capture_history, HISTORY_MAX_CAPTURE),
        ("continuation", search_context.continuation_history, HISTORY_MAX_CONTINUATION),
        ("pawn", search_context.pawn_history, HISTORY_MAX_PAWN),
        ("low_ply", search_context.low_ply_history, LOW_PLY_HISTORY_MAX),
    ]
    lines = ["history_tables (mean|x|, p50|x|, sat%>=0.9*ceil):"]
    for name, arr, ceil in rows:
        st = _table_energy_stats(arr, ceil)
        lines.append(
            f"  {name}: mean_abs={st['mean_abs']:.1f} p50_abs={st['p50_abs']:.1f} "
            f"sat%={st['sat_pct']:.2f} (ceil={ceil})"
        )
    return "\n".join(lines)


def _collect_aspiration_diag(search_context, total_nodes):
    """Collect P2 aspiration counters, including a compact per-depth view.

    Aspiration counters are written by the Python iterative-deepening loop, so
    this reporting helper intentionally stays outside the Numba hot path.
    ``wasted_nodes`` means nodes spent by windows that failed low/high and had
    to be searched again; those searches may still warm the TT, so the label
    describes re-search overhead rather than provably useless work.
    """
    d = search_context.diag_stats
    iterations = 0
    fail_low = 0
    fail_high = 0
    research = 0
    wasted_nodes = 0
    max_delta = 0
    by_depth = []
    for depth in range(2, DIAG_ASPIRATION_DEPTH_SLOTS):
        i = int(d[DIAG_ASPIRATION_ITERATIONS_BASE + depth])
        low = int(d[DIAG_ASPIRATION_FAIL_LOW_BASE + depth])
        high = int(d[DIAG_ASPIRATION_FAIL_HIGH_BASE + depth])
        re = int(d[DIAG_ASPIRATION_RESEARCH_BASE + depth])
        delta = int(d[DIAG_ASPIRATION_MAX_DELTA_BASE + depth])
        waste = int(d[DIAG_ASPIRATION_WASTED_NODES_BASE + depth])
        if i or low or high or re or delta or waste:
            by_depth.append({
                "depth": depth,
                "iterations": i,
                "fail_low": low,
                "fail_high": high,
                "research": re,
                "max_delta": delta,
                "wasted_nodes": waste,
                "research_per_iteration": (re / i) if i else 0.0,
            })
        iterations += i
        fail_low += low
        fail_high += high
        research += re
        wasted_nodes += waste
        if delta > max_delta:
            max_delta = delta

    n = max(1, int(total_nodes))
    return {
        "aspiration_iterations": iterations,
        "aspiration_fail_low": fail_low,
        "aspiration_fail_high": fail_high,
        "aspiration_research": research,
        "aspiration_max_delta": max_delta,
        "aspiration_wasted_nodes": wasted_nodes,
        "aspiration_fail_low_per_iteration": (
            fail_low / iterations if iterations else 0.0
        ),
        "aspiration_fail_high_per_iteration": (
            fail_high / iterations if iterations else 0.0
        ),
        "aspiration_research_per_iteration": (
            research / iterations if iterations else 0.0
        ),
        "aspiration_research_search_pct": (
            100.0 * research / (iterations + research)
            if iterations + research else 0.0
        ),
        "aspiration_wasted_nodes_pct": 100.0 * wasted_nodes / n,
        "aspiration_by_depth": by_depth,
    }


_HIST_PRUNE_LAYER_NAMES = (
    "main", "butterfly", "pawn", "cont1", "cont2", "cont3", "cont4", "cont6",
)


def _collect_history_prune_attribution(diag_stats, prune_count: int) -> dict:
    """Decode P5 attribution counters into stable JSON-friendly fields."""
    prune_n = max(1, int(prune_count))
    out = {}
    for i, name in enumerate(_HIST_PRUNE_LAYER_NAMES):
        neg = int(diag_stats[DIAG_HP_NEG_COUNT_BASE + i])
        neg_abs = int(diag_stats[DIAG_HP_NEG_ABS_SUM_BASE + i])
        decisive = int(diag_stats[DIAG_HP_DECISIVE_BASE + i])
        dominant = int(diag_stats[DIAG_HP_DOMINANT_BASE + i])
        out[f"hist_prune_{name}_negative"] = neg
        out[f"hist_prune_{name}_negative_pct"] = 100.0 * neg / prune_n
        out[f"hist_prune_{name}_negative_abs_sum"] = neg_abs
        out[f"hist_prune_{name}_negative_mean_abs"] = neg_abs / neg if neg else 0.0
        out[f"hist_prune_{name}_decisive"] = decisive
        out[f"hist_prune_{name}_decisive_pct"] = 100.0 * decisive / prune_n
        out[f"hist_prune_{name}_dominant"] = dominant
        out[f"hist_prune_{name}_dominant_pct"] = 100.0 * dominant / prune_n

    cont_decisive = int(diag_stats[DIAG_HP_CONT_COALITION_DECISIVE])
    noncont_prunes = int(diag_stats[DIAG_HP_NONCONT_ALREADY_PRUNES])
    lmr_eligible = int(diag_stats[DIAG_HP_LMR_ELIGIBLE])
    main_near_zero = int(diag_stats[DIAG_HP_MAIN_GATE_NEAR_ZERO])
    near = int(diag_stats[DIAG_HP_MARGIN_NEAR])
    mid = int(diag_stats[DIAG_HP_MARGIN_MID])
    far = int(diag_stats[DIAG_HP_MARGIN_FAR])
    cap_hit = int(diag_stats[DIAG_HP_CONT1_CAP_HIT])
    cap_relief = int(diag_stats[DIAG_HP_CONT1_CAP_RELIEF_SUM])
    cap_rescue = int(diag_stats[DIAG_HP_CONT1_CAP_RESCUE])
    out.update({
        "hist_prune_cont_coalition_decisive": cont_decisive,
        "hist_prune_cont_coalition_decisive_pct": 100.0 * cont_decisive / prune_n,
        "hist_prune_noncont_already_prunes": noncont_prunes,
        "hist_prune_noncont_already_prunes_pct": 100.0 * noncont_prunes / prune_n,
        "hist_prune_lmr_eligible": lmr_eligible,
        "hist_prune_lmr_eligible_pct": 100.0 * lmr_eligible / prune_n,
        "hist_prune_main_gate_near_zero": main_near_zero,
        "hist_prune_main_gate_near_zero_pct": 100.0 * main_near_zero / prune_n,
        "hist_prune_margin_near": near,
        "hist_prune_margin_mid": mid,
        "hist_prune_margin_far": far,
        "hist_prune_margin_sum": int(diag_stats[DIAG_HP_MARGIN_SUM]),
        "hist_prune_depth_sum": int(diag_stats[DIAG_HP_DEPTH_SUM]),
        "hist_prune_move_index_sum": int(diag_stats[DIAG_HP_MOVE_INDEX_SUM]),
        "hist_prune_cont1_cap_hit": cap_hit,
        "hist_prune_cont1_cap_relief_sum": cap_relief,
        "hist_prune_cont1_cap_relief_mean": cap_relief / cap_hit if cap_hit else 0.0,
        "hist_prune_cont1_cap_rescue": cap_rescue,
        "hist_prune_cont1_cap_rescue_pct": 100.0 * cap_rescue / cap_hit if cap_hit else 0.0,
        "hist_prune_margin_mean": (
            int(diag_stats[DIAG_HP_MARGIN_SUM]) / prune_count if prune_count else 0.0
        ),
        "hist_prune_depth_mean": (
            int(diag_stats[DIAG_HP_DEPTH_SUM]) / prune_count if prune_count else 0.0
        ),
        "hist_prune_move_index_mean": (
            int(diag_stats[DIAG_HP_MOVE_INDEX_SUM]) / prune_count if prune_count else 0.0
        ),
    })
    return out


def collect_hist_diag_dict(search_context, total_nodes=0) -> dict:
    """Structured hist + mid/shallow prune counters for bench / experiment logs."""
    d = search_context.diag_stats
    n = max(1, int(total_nodes))
    q_bonus = int(d[DIAG_HIST_QUIET_BONUS])
    q_malus = int(d[DIAG_HIST_QUIET_MALUS])
    prune = int(d[DIAG_HIST_PRUNE])
    lmp_skip = int(d[DIAG_LMP_SKIP])
    fp_skip = int(d[DIAG_FP_SKIP])
    rfp_cut = int(d[DIAG_RFP_CUT])
    razor_cut = int(d[DIAG_RAZOR_CUT])
    nmp_cut = int(d[DIAG_NMP_CUT])
    nmp_el = int(d[DIAG_NMP_ELIGIBLE])
    nmp_gp = int(d[DIAG_NMP_GATE_PASS])
    nmp_try = int(d[DIAG_NMP_NULL_TRY])
    nmp_fh = int(d[DIAG_NMP_NULL_FH])
    nmp_vt = int(d[DIAG_NMP_VERIFY_TRY])
    nmp_vf = int(d[DIAG_NMP_VERIFY_FAIL])
    tt_cut = int(d[DIAG_TT_CUT])
    probcut = int(d[DIAG_PROBCUT])
    lmr_try = int(d[DIAG_LMR_TRY])
    lmr_re = int(d[DIAG_LMR_RESEARCH])
    cut_nodes = int(d[DIAG_CUT_NODES])
    cut_first = int(d[DIAG_CUT_FIRST])
    quiet_precheck = int(d[DIAG_MAIN_QUIET_SEE_PRECHECK])
    quiet_pre_pin = int(d[DIAG_MAIN_QUIET_PRE_PIN_ILLEGAL])
    quiet_pre_king = int(d[DIAG_MAIN_QUIET_PRE_KING_ILLEGAL])
    quiet_see_pass = int(d[DIAG_MAIN_QUIET_SEE_PASS])
    quiet_post_pin = int(d[DIAG_MAIN_QUIET_POST_PIN_ILLEGAL])
    quiet_post_king = int(d[DIAG_MAIN_QUIET_POST_KING_ILLEGAL])
    quiet_fallback_try = int(d[DIAG_MAIN_QUIET_FALLBACK_TRY])
    quiet_fallback_reject = int(d[DIAG_MAIN_QUIET_FALLBACK_REJECT])
    geometry_nodes = int(d[DIAG_MAIN_GEOMETRY_NODE])
    score_geometry_rebuild = int(d[DIAG_MAIN_SCORE_GEOMETRY_REBUILD])
    q_cap_noncheck = int(d[DIAG_Q_CAP_NONCHECK])
    q_cap_check = int(d[DIAG_Q_CAP_CHECK])
    q_cap_forcing = int(d[DIAG_Q_CAP_FORCING])
    q_cap_forcing_moves = int(d[DIAG_Q_CAP_FORCING_MOVES])
    main_in_check_nodes = int(d[DIAG_MAIN_IN_CHECK_NODE])
    main_in_check_pick_try = int(d[DIAG_MAIN_IN_CHECK_PICK_TRY])
    main_in_check_pre_illegal = int(d[DIAG_MAIN_IN_CHECK_PRE_ILLEGAL])
    main_in_check_pre_pass = int(d[DIAG_MAIN_IN_CHECK_PRE_PASS])
    main_in_check_fallback = int(d[DIAG_MAIN_IN_CHECK_FALLBACK])
    tt_verify_try = int(d[DIAG_TT_VERIFY_TRY])
    tt_verify_pass = int(d[DIAG_TT_VERIFY_PASS])
    tt_verify_reject = int(d[DIAG_TT_VERIFY_REJECT])
    tt_verify_saved_cut = int(d[DIAG_TT_VERIFY_SAVED_CUT])
    tt_verify_skip = int(d[DIAG_TT_VERIFY_SKIP])
    order_tries = [
        int(d[DIAG_ORDER_TRY_BASE + i])
        for i in range(DIAG_ORDER_SOURCE_COUNT)
    ]
    order_cuts = [
        int(d[DIAG_ORDER_CUT_BASE + i])
        for i in range(DIAG_ORDER_SOURCE_COUNT)
    ]
    lmr_r_tries = [
        int(d[DIAG_LMR_R1_TRY]),
        int(d[DIAG_LMR_R2_TRY]),
        int(d[DIAG_LMR_R3P_TRY]),
    ]
    lmr_r_fail_high = [
        int(d[DIAG_LMR_R1_FAIL_HIGH]),
        int(d[DIAG_LMR_R2_FAIL_HIGH]),
        int(d[DIAG_LMR_R3P_FAIL_HIGH]),
    ]
    lmr_quiet_try = int(d[DIAG_LMR_QUIET_TRY])
    lmr_quiet_fh = int(d[DIAG_LMR_QUIET_FAIL_HIGH])
    lmr_capture_try = int(d[DIAG_LMR_CAPTURE_TRY])
    lmr_capture_fh = int(d[DIAG_LMR_CAPTURE_FAIL_HIGH])
    lmr_keep = int(d[DIAG_LMR_RESEARCH_KEEP])
    lmr_reject = int(d[DIAG_LMR_RESEARCH_REJECT])
    post_bonus = int(d[DIAG_POST_LMR_BONUS_SAMPLE])
    post_malus = int(d[DIAG_POST_LMR_MALUS_SAMPLE])
    result = {
        "diagnostics_enabled": bool(search_context.diag_enabled),
        "nodes": int(total_nodes),
        "cut_nodes": cut_nodes,
        "cut_first": cut_first,
        "lmr_try": lmr_try,
        "lmr_research": lmr_re,
        # Mid / shallow prune family (n10k regime)
        "tt_cut": tt_cut,
        "lmp_skip": lmp_skip,
        "fp_skip": fp_skip,
        "rfp_cut": rfp_cut,
        "razor_cut": razor_cut,
        "nmp_cut": nmp_cut,
        "nmp_eligible": nmp_el,
        "nmp_gate_pass": nmp_gp,
        "nmp_null_try": nmp_try,
        "nmp_null_fh": nmp_fh,
        "nmp_verify_try": nmp_vt,
        "nmp_verify_fail": nmp_vf,
        "probcut": probcut,
        "lmp_skip_per_1k_nodes": 1000.0 * lmp_skip / n,
        "fp_skip_per_1k_nodes": 1000.0 * fp_skip / n,
        "rfp_cut_per_1k_nodes": 1000.0 * rfp_cut / n,
        "razor_cut_per_1k_nodes": 1000.0 * razor_cut / n,
        "nmp_cut_per_1k_nodes": 1000.0 * nmp_cut / n,
        "tt_cut_per_1k_nodes": 1000.0 * tt_cut / n,
        "probcut_per_1k_nodes": 1000.0 * probcut / n,
        "nmp_gate_pct": (100.0 * nmp_gp / nmp_el) if nmp_el else 0.0,
        "nmp_fh_pct": (100.0 * nmp_fh / nmp_try) if nmp_try else 0.0,
        "nmp_vfail_pct": (100.0 * nmp_vf / nmp_vt) if nmp_vt else 0.0,
        "hist_quiet_bonus": q_bonus,
        "hist_quiet_malus": q_malus,
        "hist_cap_bonus": int(d[DIAG_HIST_CAP_BONUS]),
        "hist_cap_malus": int(d[DIAG_HIST_CAP_MALUS]),
        "hist_cont_upd": int(d[DIAG_HIST_CONT_UPD]),
        "hist_tt_hit": int(d[DIAG_HIST_TT_HIT]),
        "hist_fail_low": int(d[DIAG_HIST_FAIL_LOW]),
        "hist_prune": prune,
        "hist_piece_to_upd": int(d[DIAG_HIST_PIECE_TO_UPD]),
        "hist_pawn_upd": int(d[DIAG_HIST_PAWN_UPD]),
        "hist_lph_upd": int(d[DIAG_HIST_LPH_UPD]),
        "hist_age": int(d[DIAG_HIST_AGE]),
        "hist_prune_per_1k_nodes": 1000.0 * prune / n,
        "hist_bonus_malus_ratio": (q_bonus / q_malus) if q_malus else float("inf") if q_bonus else 0.0,
        "lmr_research_pct": (100.0 * lmr_re / lmr_try) if lmr_try else 0.0,
        "cut_first_pct": (100.0 * cut_first / cut_nodes) if cut_nodes else 0.0,
        "order_quiet_cut": int(d[DIAG_ORDER_QUIET_CUT]),
        "order_quiet_cut_rank_sum": int(d[DIAG_ORDER_QUIET_CUT_RANK_SUM]),
        "order_nodes_before_cut_sum": int(d[DIAG_ORDER_NODES_BEFORE_CUT_SUM]),
        "order_source_try_total": sum(order_tries),
        "order_source_cut_total": sum(order_cuts),
        "order_source_cut_coverage_pct": (
            100.0 * sum(order_cuts) / cut_nodes if cut_nodes else 0.0
        ),
        "order_quiet_cut_avg_rank": (
            int(d[DIAG_ORDER_QUIET_CUT_RANK_SUM])
            / int(d[DIAG_ORDER_QUIET_CUT])
            if d[DIAG_ORDER_QUIET_CUT] else 0.0
        ),
        "order_avg_nodes_before_cut": (
            int(d[DIAG_ORDER_NODES_BEFORE_CUT_SUM]) / cut_nodes
            if cut_nodes else 0.0
        ),
        "order_killer1_try": int(d[DIAG_ORDER_KILLER1_TRY]),
        "order_killer1_cut": int(d[DIAG_ORDER_KILLER1_CUT]),
        "order_killer1_cut_pct": (
            100.0 * int(d[DIAG_ORDER_KILLER1_CUT])
            / int(d[DIAG_ORDER_KILLER1_TRY])
            if d[DIAG_ORDER_KILLER1_TRY] else 0.0
        ),
        "order_killer2_try": int(d[DIAG_ORDER_KILLER2_TRY]),
        "order_killer2_cut": int(d[DIAG_ORDER_KILLER2_CUT]),
        "order_killer2_cut_pct": (
            100.0 * int(d[DIAG_ORDER_KILLER2_CUT])
            / int(d[DIAG_ORDER_KILLER2_TRY])
            if d[DIAG_ORDER_KILLER2_TRY] else 0.0
        ),
        "order_counter_try": int(d[DIAG_ORDER_COUNTER_TRY]),
        "order_counter_cut": int(d[DIAG_ORDER_COUNTER_CUT]),
        "order_counter_cut_pct": (
            100.0 * int(d[DIAG_ORDER_COUNTER_CUT])
            / int(d[DIAG_ORDER_COUNTER_TRY])
            if d[DIAG_ORDER_COUNTER_TRY] else 0.0
        ),
        "lmr_r1_try": lmr_r_tries[0],
        "lmr_r2_try": lmr_r_tries[1],
        "lmr_r3p_try": lmr_r_tries[2],
        "lmr_r1_fail_high": lmr_r_fail_high[0],
        "lmr_r2_fail_high": lmr_r_fail_high[1],
        "lmr_r3p_fail_high": lmr_r_fail_high[2],
        "lmr_r1_fail_high_pct": (
            100.0 * lmr_r_fail_high[0] / lmr_r_tries[0]
            if lmr_r_tries[0] else 0.0
        ),
        "lmr_r2_fail_high_pct": (
            100.0 * lmr_r_fail_high[1] / lmr_r_tries[1]
            if lmr_r_tries[1] else 0.0
        ),
        "lmr_r3p_fail_high_pct": (
            100.0 * lmr_r_fail_high[2] / lmr_r_tries[2]
            if lmr_r_tries[2] else 0.0
        ),
        "lmr_quiet_try": lmr_quiet_try,
        "lmr_quiet_fail_high": lmr_quiet_fh,
        "lmr_quiet_fail_high_pct": (
            100.0 * lmr_quiet_fh / lmr_quiet_try if lmr_quiet_try else 0.0
        ),
        "lmr_capture_try": lmr_capture_try,
        "lmr_capture_fail_high": lmr_capture_fh,
        "lmr_capture_fail_high_pct": (
            100.0 * lmr_capture_fh / lmr_capture_try
            if lmr_capture_try else 0.0
        ),
        "lmr_research_keep": lmr_keep,
        "lmr_research_reject": lmr_reject,
        "lmr_research_reject_pct": (
            100.0 * lmr_reject / (lmr_keep + lmr_reject)
            if lmr_keep + lmr_reject else 0.0
        ),
        "lmr_research_deeper": int(d[DIAG_LMR_RESEARCH_DEEPER]),
        "lmr_research_shallower": int(d[DIAG_LMR_RESEARCH_SHALLOWER]),
        "lmr_fail_high_unverified": int(d[DIAG_LMR_FAIL_HIGH_UNVERIFIED]),
        "post_lmr_bonus_sample": post_bonus,
        "post_lmr_malus_sample": post_malus,
        "post_lmr_unverified_sample": int(d[DIAG_POST_LMR_UNVERIFIED_SAMPLE]),
        "post_lmr_bonus_butterfly_nonneg": int(
            d[DIAG_POST_LMR_BONUS_BUTTERFLY_NONNEG]
        ),
        "post_lmr_malus_butterfly_nonneg": int(
            d[DIAG_POST_LMR_MALUS_BUTTERFLY_NONNEG]
        ),
        "post_lmr_bonus_stat_nonneg": int(d[DIAG_POST_LMR_BONUS_STAT_NONNEG]),
        "post_lmr_malus_stat_nonneg": int(d[DIAG_POST_LMR_MALUS_STAT_NONNEG]),
        "post_lmr_bonus_butterfly_nonneg_pct": (
            100.0 * int(d[DIAG_POST_LMR_BONUS_BUTTERFLY_NONNEG]) / post_bonus
            if post_bonus else 0.0
        ),
        "post_lmr_malus_butterfly_nonneg_pct": (
            100.0 * int(d[DIAG_POST_LMR_MALUS_BUTTERFLY_NONNEG]) / post_malus
            if post_malus else 0.0
        ),
        "post_lmr_bonus_stat_nonneg_pct": (
            100.0 * int(d[DIAG_POST_LMR_BONUS_STAT_NONNEG]) / post_bonus
            if post_bonus else 0.0
        ),
        "post_lmr_malus_stat_nonneg_pct": (
            100.0 * int(d[DIAG_POST_LMR_MALUS_STAT_NONNEG]) / post_malus
            if post_malus else 0.0
        ),
        "q_tt_cut": int(d[DIAG_Q_TT_CUT]),
        "q_standpat_cut": int(d[DIAG_Q_STANDPAT_CUT]),
        "q_in_check": int(d[DIAG_Q_IN_CHECK]),
        "q_moves": int(d[DIAG_Q_MOVES]),
        "q_delta_skip": int(d[DIAG_Q_DELTA_SKIP]),
        "q_see_skip": int(d[DIAG_Q_SEE_SKIP]),
        "q_illegal_skip": int(d[DIAG_Q_ILLEGAL_SKIP]),
        "q_evasion_prefilter": int(d[DIAG_Q_EVASION_PREFILTER]),
        "q_beta_cut": int(d[DIAG_Q_BETA_CUT]),
        "see_capture_skip": int(d[DIAG_SEE_CAP_SKIP]),
        "see_quiet_skip": int(d[DIAG_SEE_QUIET_SKIP]),
        "check_extension": int(d[DIAG_CHECK_EXT]),
        "singular_try": int(d[DIAG_SINGULAR_TRY]),
        "singular_extension": int(d[DIAG_SINGULAR_EXT]),
        "double_extension": int(d[DIAG_DOUBLE_EXT]),
        "q_see_try": int(d[DIAG_Q_SEE_TRY]),
        "picker_see_try": int(d[DIAG_PICKER_SEE_TRY]),
        "main_capture_see_try": int(d[DIAG_MAIN_CAP_SEE_TRY]),
        "main_quiet_see_try": int(d[DIAG_MAIN_QUIET_SEE_TRY]),
        "lmr_capture_see_try": int(d[DIAG_LMR_CAP_SEE_TRY]),
        "probcut_see_try": int(d[DIAG_PROBCUT_SEE_TRY]),
        "check_gate_see_try": int(d[DIAG_CHECK_GATE_SEE_TRY]),
        "main_check_see_route": int(d[DIAG_MAIN_CHECK_SEE_ROUTE]),
        # P1 main quiet SEE / legality / geometry classification.
        "main_quiet_see_precheck": quiet_precheck,
        "main_quiet_pre_pin_illegal": quiet_pre_pin,
        "main_quiet_pre_king_illegal": quiet_pre_king,
        "main_quiet_see_pass": quiet_see_pass,
        "main_quiet_post_pin_illegal": quiet_post_pin,
        "main_quiet_post_king_illegal": quiet_post_king,
        "main_quiet_fallback_try": quiet_fallback_try,
        "main_quiet_fallback_reject": quiet_fallback_reject,
        "main_geometry_node": geometry_nodes,
        "main_score_geometry_rebuild": score_geometry_rebuild,
        "main_quiet_pre_illegal_per_see": (
            100.0 * (quiet_pre_pin + quiet_pre_king) / quiet_precheck
            if quiet_precheck else 0.0
        ),
        "main_quiet_post_illegal_per_see_pass": (
            100.0 * (quiet_post_pin + quiet_post_king + quiet_fallback_reject)
            / quiet_see_pass if quiet_see_pass else 0.0
        ),
        "main_quiet_fallback_reject_pct": (
            100.0 * quiet_fallback_reject / quiet_fallback_try
            if quiet_fallback_try else 0.0
        ),
        "main_score_geometry_per_node": (
            1000.0 * score_geometry_rebuild / geometry_nodes
            if geometry_nodes else 0.0
        ),
        # P3 qsearch cap / main in-check / TT deep-verify funnel.
        "q_cap_noncheck": q_cap_noncheck,
        "q_cap_check": q_cap_check,
        "q_cap_total": q_cap_noncheck + q_cap_check,
        "q_cap_forcing": q_cap_forcing,
        "q_cap_forcing_moves": q_cap_forcing_moves,
        "q_cap_forcing_pct": (
            100.0 * q_cap_forcing / (q_cap_noncheck + q_cap_check)
            if q_cap_noncheck + q_cap_check else 0.0
        ),
        "q_cap_forcing_moves_per_hit": (
            q_cap_forcing_moves / (q_cap_noncheck + q_cap_check)
            if q_cap_noncheck + q_cap_check else 0.0
        ),
        "main_in_check_nodes": main_in_check_nodes,
        "main_in_check_pick_try": main_in_check_pick_try,
        "main_in_check_pre_illegal": main_in_check_pre_illegal,
        "main_in_check_pre_pass": main_in_check_pre_pass,
        "main_in_check_fallback": main_in_check_fallback,
        "main_in_check_pre_illegal_pct": (
            100.0 * main_in_check_pre_illegal / main_in_check_pick_try
            if main_in_check_pick_try else 0.0
        ),
        "main_in_check_fallback_pct": (
            100.0 * main_in_check_fallback / main_in_check_pick_try
            if main_in_check_pick_try else 0.0
        ),
        "tt_verify_try": tt_verify_try,
        "tt_verify_pass": tt_verify_pass,
        "tt_verify_reject": tt_verify_reject,
        "tt_verify_saved_cut": tt_verify_saved_cut,
        "tt_verify_skip": tt_verify_skip,
        "tt_verify_pass_pct": (
            100.0 * tt_verify_pass / tt_verify_try if tt_verify_try else 0.0
        ),
        "tt_verify_reject_pct": (
            100.0 * tt_verify_reject / tt_verify_try if tt_verify_try else 0.0
        ),
        "tt_verify_skip_pct": (
            100.0 * tt_verify_skip / tt_verify_try if tt_verify_try else 0.0
        ),
        "tt_verify_saved_cut_pct": (
            100.0 * tt_verify_saved_cut / tt_verify_try if tt_verify_try else 0.0
        ),
        "tables": {
            "piece_to": _table_energy_stats(search_context.history_table, HISTORY_MAX_MAIN),
            "butterfly": _table_energy_stats(search_context.butterfly_history, HISTORY_MAX_BUTTERFLY),
            "capture": _table_energy_stats(search_context.capture_history, HISTORY_MAX_CAPTURE),
            "continuation": _table_energy_stats(
                search_context.continuation_history, HISTORY_MAX_CONTINUATION
            ),
            "pawn": _table_energy_stats(search_context.pawn_history, HISTORY_MAX_PAWN),
        },
    }
    source_names = (
        "tt", "good_capture", "good_quiet",
        "bad_capture", "bad_quiet", "other",
    )
    for i, name in enumerate(source_names):
        tries = order_tries[i]
        cuts = order_cuts[i]
        result[f"order_{name}_try"] = tries
        result[f"order_{name}_cut"] = cuts
        result[f"order_{name}_cut_pct"] = (
            100.0 * cuts / tries if tries else 0.0
        )
    result.update(_collect_aspiration_diag(search_context, total_nodes))
    result.update(_collect_history_prune_attribution(d, prune))
    return result


def format_search_diagnostics(search_context, total_nodes=0, q_nodes=0) -> str:
    """Human-readable summary of diag_stats after a search."""
    d = search_context.diag_stats
    cuts = int(d[DIAG_CUT_NODES])
    first = int(d[DIAG_CUT_FIRST])
    move_sum = int(d[DIAG_CUT_MOVE_SUM])
    lmr_try = int(d[DIAG_LMR_TRY])
    lmr_re = int(d[DIAG_LMR_RESEARCH])
    first_pct = (100.0 * first / cuts) if cuts else 0.0
    avg_cut_move = (move_sum / cuts) if cuts else 0.0
    lmr_re_pct = (100.0 * lmr_re / lmr_try) if lmr_try else 0.0
    q_pct = (100.0 * int(q_nodes) / int(total_nodes)) if total_nodes else 0.0
    nmp_el = int(d[DIAG_NMP_ELIGIBLE])
    nmp_gp = int(d[DIAG_NMP_GATE_PASS])
    nmp_try = int(d[DIAG_NMP_NULL_TRY])
    nmp_fh = int(d[DIAG_NMP_NULL_FH])
    nmp_vt = int(d[DIAG_NMP_VERIFY_TRY])
    nmp_vf = int(d[DIAG_NMP_VERIFY_FAIL])
    nmp_cut = int(d[DIAG_NMP_CUT])
    gate_pct = (100.0 * nmp_gp / nmp_el) if nmp_el else 0.0
    fh_pct = (100.0 * nmp_fh / nmp_try) if nmp_try else 0.0
    vf_pct = (100.0 * nmp_vf / nmp_vt) if nmp_vt else 0.0
    n = max(1, int(total_nodes))
    h_bonus = int(d[DIAG_HIST_QUIET_BONUS])
    h_malus = int(d[DIAG_HIST_QUIET_MALUS])
    h_prune = int(d[DIAG_HIST_PRUNE])
    bm_ratio = (h_bonus / h_malus) if h_malus else (float("inf") if h_bonus else 0.0)
    hp_attr = _collect_history_prune_attribution(d, h_prune)
    q_cap_nc = int(d[DIAG_Q_CAP_NONCHECK])
    q_cap_check = int(d[DIAG_Q_CAP_CHECK])
    q_cap_force = int(d[DIAG_Q_CAP_FORCING])
    q_cap_force_moves = int(d[DIAG_Q_CAP_FORCING_MOVES])
    q_cap_total = q_cap_nc + q_cap_check
    in_check_nodes = int(d[DIAG_MAIN_IN_CHECK_NODE])
    in_check_try = int(d[DIAG_MAIN_IN_CHECK_PICK_TRY])
    in_check_illegal = int(d[DIAG_MAIN_IN_CHECK_PRE_ILLEGAL])
    in_check_pass = int(d[DIAG_MAIN_IN_CHECK_PRE_PASS])
    in_check_fallback = int(d[DIAG_MAIN_IN_CHECK_FALLBACK])
    tt_verify_try = int(d[DIAG_TT_VERIFY_TRY])
    tt_verify_pass = int(d[DIAG_TT_VERIFY_PASS])
    tt_verify_reject = int(d[DIAG_TT_VERIFY_REJECT])
    tt_verify_saved = int(d[DIAG_TT_VERIFY_SAVED_CUT])
    tt_verify_skip = int(d[DIAG_TT_VERIFY_SKIP])
    aspiration = _collect_aspiration_diag(search_context, total_nodes)
    aspiration_fail_depths = " ".join(
        f"d{row['depth']}={row['fail_low']}/{row['fail_high']}/{row['research']}"
        for row in aspiration["aspiration_by_depth"]
        if row["research"]
    )
    order_try_fmt = [
        int(d[DIAG_ORDER_TRY_BASE + i])
        for i in range(DIAG_ORDER_SOURCE_COUNT)
    ]
    order_cut_fmt = [
        int(d[DIAG_ORDER_CUT_BASE + i])
        for i in range(DIAG_ORDER_SOURCE_COUNT)
    ]
    lmr_keep_fmt = int(d[DIAG_LMR_RESEARCH_KEEP])
    lmr_reject_fmt = int(d[DIAG_LMR_RESEARCH_REJECT])
    post_bonus_fmt = int(d[DIAG_POST_LMR_BONUS_SAMPLE])
    post_malus_fmt = int(d[DIAG_POST_LMR_MALUS_SAMPLE])
    lines = [
        f"cut_nodes={cuts}  cut_first={first} ({first_pct:.1f}%)  avg_move_at_cut={avg_cut_move:.2f}",
        f"lmr_try={lmr_try}  lmr_research={lmr_re} ({lmr_re_pct:.1f}%)",
        f"P4 order cut/try: tt={order_cut_fmt[0]}/{order_try_fmt[0]} "
        f"goodcap={order_cut_fmt[1]}/{order_try_fmt[1]} "
        f"goodquiet={order_cut_fmt[2]}/{order_try_fmt[2]} "
        f"badcap={order_cut_fmt[3]}/{order_try_fmt[3]} "
        f"badquiet={order_cut_fmt[4]}/{order_try_fmt[4]} "
        f"other={order_cut_fmt[5]}/{order_try_fmt[5]}",
        f"P4 quiet order: k1={int(d[DIAG_ORDER_KILLER1_CUT])}/"
        f"{int(d[DIAG_ORDER_KILLER1_TRY])} "
        f"k2={int(d[DIAG_ORDER_KILLER2_CUT])}/"
        f"{int(d[DIAG_ORDER_KILLER2_TRY])} "
        f"counter={int(d[DIAG_ORDER_COUNTER_CUT])}/"
        f"{int(d[DIAG_ORDER_COUNTER_TRY])} "
        f"avg_quiet_rank="
        f"{int(d[DIAG_ORDER_QUIET_CUT_RANK_SUM]) / int(d[DIAG_ORDER_QUIET_CUT]) if d[DIAG_ORDER_QUIET_CUT] else 0.0:.2f}",
        f"P4 LMR r1/r2/r3+ fh/try="
        f"{int(d[DIAG_LMR_R1_FAIL_HIGH])}/{int(d[DIAG_LMR_R1_TRY])} "
        f"{int(d[DIAG_LMR_R2_FAIL_HIGH])}/{int(d[DIAG_LMR_R2_TRY])} "
        f"{int(d[DIAG_LMR_R3P_FAIL_HIGH])}/{int(d[DIAG_LMR_R3P_TRY])} "
        f"verify keep/reject={lmr_keep_fmt}/{lmr_reject_fmt} "
        f"unverified={int(d[DIAG_LMR_FAIL_HIGH_UNVERIFIED])}",
        f"P4 post-LMR shadow: bonus={post_bonus_fmt} malus={post_malus_fmt} "
        f"unverified={int(d[DIAG_POST_LMR_UNVERIFIED_SAMPLE])} "
        f"butterfly_nonneg bonus/malus="
        f"{100.0 * int(d[DIAG_POST_LMR_BONUS_BUTTERFLY_NONNEG]) / post_bonus_fmt if post_bonus_fmt else 0.0:.1f}%/"
        f"{100.0 * int(d[DIAG_POST_LMR_MALUS_BUTTERFLY_NONNEG]) / post_malus_fmt if post_malus_fmt else 0.0:.1f}%",
        f"aspiration: iter={aspiration['aspiration_iterations']} "
        f"low={aspiration['aspiration_fail_low']} "
        f"high={aspiration['aspiration_fail_high']} "
        f"research={aspiration['aspiration_research']} "
        f"research/iter={aspiration['aspiration_research_per_iteration']:.3f} "
        f"wasted_nodes={aspiration['aspiration_wasted_nodes']} "
        f"({aspiration['aspiration_wasted_nodes_pct']:.2f}%) "
        f"max_delta={aspiration['aspiration_max_delta']}",
        f"tt_cut={int(d[DIAG_TT_CUT])}  nmp_cut={nmp_cut}  rfp_cut={int(d[DIAG_RFP_CUT])}  "
        f"razor_cut={int(d[DIAG_RAZOR_CUT])}  probcut={int(d[DIAG_PROBCUT])}",
        f"nmp_funnel: elig={nmp_el} gate={nmp_gp} ({gate_pct:.1f}%) try={nmp_try} "
        f"fh={nmp_fh} ({fh_pct:.1f}%) verify={nmp_vt} vfail={nmp_vf} ({vf_pct:.1f}%) cut={nmp_cut}",
        f"lmp_skip={int(d[DIAG_LMP_SKIP])}  fp_skip={int(d[DIAG_FP_SKIP])}",
        f"total_nodes={int(total_nodes)}  q_nodes={int(q_nodes)} ({q_pct:.1f}%)",
        f"qsearch: tt_cut={int(d[DIAG_Q_TT_CUT])} standpat_cut={int(d[DIAG_Q_STANDPAT_CUT])} "
        f"in_check={int(d[DIAG_Q_IN_CHECK])} moves={int(d[DIAG_Q_MOVES])} "
        f"delta_skip={int(d[DIAG_Q_DELTA_SKIP])} see_skip={int(d[DIAG_Q_SEE_SKIP])} "
        f"illegal={int(d[DIAG_Q_ILLEGAL_SKIP])} beta_cut={int(d[DIAG_Q_BETA_CUT])} "
        f"check_protect={int(d[DIAG_Q_CHECK_PROTECT])} "
        f"evasion_prefilter={int(d[DIAG_Q_EVASION_PREFILTER])}",
        f"P3 q_cap: noncheck={q_cap_nc} check={q_cap_check} forcing={q_cap_force} "
        f"({100.0 * q_cap_force / q_cap_total if q_cap_total else 0.0:.1f}%) "
        f"pseudo_moves={q_cap_force_moves} "
        f"avg_all_cap={q_cap_force_moves / q_cap_total if q_cap_total else 0.0:.2f}",
        f"P3 main_in_check: nodes={in_check_nodes} picker_try={in_check_try} "
        f"pre_illegal={in_check_illegal} "
        f"({100.0 * in_check_illegal / in_check_try if in_check_try else 0.0:.1f}%) "
        f"pre_pass={in_check_pass} fallback={in_check_fallback}",
        f"P3 tt_verify: try={tt_verify_try} pass={tt_verify_pass} "
        f"reject={tt_verify_reject} skip={tt_verify_skip} saved_cut={tt_verify_saved} "
        f"saved/try={100.0 * tt_verify_saved / tt_verify_try if tt_verify_try else 0.0:.1f}%",
        f"see/ext: cap_skip={int(d[DIAG_SEE_CAP_SKIP])} quiet_skip={int(d[DIAG_SEE_QUIET_SKIP])} "
        f"check_ext={int(d[DIAG_CHECK_EXT])} singular={int(d[DIAG_SINGULAR_EXT])}/"
        f"{int(d[DIAG_SINGULAR_TRY])} double={int(d[DIAG_DOUBLE_EXT])}",
        f"see_calls: q={int(d[DIAG_Q_SEE_TRY])} picker={int(d[DIAG_PICKER_SEE_TRY])} "
        f"main_cap={int(d[DIAG_MAIN_CAP_SEE_TRY])} main_quiet={int(d[DIAG_MAIN_QUIET_SEE_TRY])} "
        f"lmr_cap={int(d[DIAG_LMR_CAP_SEE_TRY])} probcut={int(d[DIAG_PROBCUT_SEE_TRY])} "
        f"check_gate={int(d[DIAG_CHECK_GATE_SEE_TRY])} "
        f"main_check_route={int(d[DIAG_MAIN_CHECK_SEE_ROUTE])}",
        f"P1 quiet: precheck={int(d[DIAG_MAIN_QUIET_SEE_PRECHECK])} "
        f"pre_pin={int(d[DIAG_MAIN_QUIET_PRE_PIN_ILLEGAL])} "
        f"pre_king={int(d[DIAG_MAIN_QUIET_PRE_KING_ILLEGAL])} "
        f"see_pass={int(d[DIAG_MAIN_QUIET_SEE_PASS])} "
        f"post_pin={int(d[DIAG_MAIN_QUIET_POST_PIN_ILLEGAL])} "
        f"post_king={int(d[DIAG_MAIN_QUIET_POST_KING_ILLEGAL])} "
        f"fallback={int(d[DIAG_MAIN_QUIET_FALLBACK_TRY])}/"
        f"{int(d[DIAG_MAIN_QUIET_FALLBACK_REJECT])} "
        f"geometry={int(d[DIAG_MAIN_GEOMETRY_NODE])}/"
        f"score_rebuild={int(d[DIAG_MAIN_SCORE_GEOMETRY_REBUILD])}",
        # History infrastructure (wired live path 2026-07-17)
        f"hist: q_bonus={h_bonus} q_malus={h_malus} ratio={bm_ratio:.3f}  "
        f"cap_b={int(d[DIAG_HIST_CAP_BONUS])} cap_m={int(d[DIAG_HIST_CAP_MALUS])}  "
        f"prune={h_prune} ({1000.0 * h_prune / n:.2f}/1k nodes)  "
        f"tt_hit={int(d[DIAG_HIST_TT_HIT])} fail_low={int(d[DIAG_HIST_FAIL_LOW])}  "
        f"cont_upd={int(d[DIAG_HIST_CONT_UPD])} piece_to={int(d[DIAG_HIST_PIECE_TO_UPD])}  "
        f"pawn={int(d[DIAG_HIST_PAWN_UPD])} lph={int(d[DIAG_HIST_LPH_UPD])}",
        f"P5 hist-prune attribution: cont_required="
        f"{hp_attr['hist_prune_cont_coalition_decisive_pct']:.1f}% "
        f"noncont_already={hp_attr['hist_prune_noncont_already_prunes_pct']:.1f}% "
        f"LMR_eligible={hp_attr['hist_prune_lmr_eligible_pct']:.1f}% "
        f"margin_mean={hp_attr['hist_prune_margin_mean']:.1f} "
        f"cont1_cap(hit/rescue/relief_mean)="
        f"{hp_attr['hist_prune_cont1_cap_hit']}/"
        f"{hp_attr['hist_prune_cont1_cap_rescue']}/"
        f"{hp_attr['hist_prune_cont1_cap_relief_mean']:.1f} "
        f"dominant(main/bf/pawn/c1/c2/c3/c4/c6)="
        f"{hp_attr['hist_prune_main_dominant']}/"
        f"{hp_attr['hist_prune_butterfly_dominant']}/"
        f"{hp_attr['hist_prune_pawn_dominant']}/"
        f"{hp_attr['hist_prune_cont1_dominant']}/"
        f"{hp_attr['hist_prune_cont2_dominant']}/"
        f"{hp_attr['hist_prune_cont3_dominant']}/"
        f"{hp_attr['hist_prune_cont4_dominant']}/"
        f"{hp_attr['hist_prune_cont6_dominant']}",
        format_history_table_stats(search_context),
    ]
    if aspiration_fail_depths:
        lines.insert(3, "aspiration_fail_depths (low/high/research): " + aspiration_fail_depths)
    return "\n".join(lines)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _age_history_tables_jit(search_context):
    """Age all history tables in-place using integer trunc_div(..., 2) without float64 temporaries."""
    ht = search_context.history_table
    for i in range(ht.shape[0]):
        for j in range(ht.shape[1]):
            ht[i, j] = np.int32(trunc_div(ht[i, j], 2))

    bh = search_context.butterfly_history
    for i in range(bh.shape[0]):
        for j in range(bh.shape[1]):
            bh[i, j] = np.int32(trunc_div(bh[i, j], 2))

    ch = search_context.capture_history
    for i in range(ch.shape[0]):
        for j in range(ch.shape[1]):
            for k in range(ch.shape[2]):
                ch[i, j, k] = np.int32(trunc_div(ch[i, j, k], 2))

    ph = search_context.pawn_history
    for i in range(ph.shape[0]):
        for j in range(ph.shape[1]):
            for k in range(ph.shape[2]):
                ph[i, j, k] = np.int16(trunc_div(ph[i, j, k], 2))

    conth = search_context.continuation_history
    for i0 in range(conth.shape[0]):
        for i1 in range(conth.shape[1]):
            for i2 in range(conth.shape[2]):
                for i3 in range(conth.shape[3]):
                    for i4 in range(conth.shape[4]):
                        conth[i0, i1, i2, i3, i4] = np.int16(
                            trunc_div(conth[i0, i1, i2, i3, i4], 2)
                        )

    lph = search_context.low_ply_history
    for i in range(lph.shape[0]):
        for j in range(lph.shape[1]):
            lph[i, j] = np.int16(trunc_div(lph[i, j], 2))


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _prepare_search_context_jit(search_context, game_history_arr, game_history_count, tt_generation):
    """Prepare a thread-local SearchContext for a new root search completely inside nogil JIT."""
    _age_history_tables_jit(search_context)

    if search_context.diag_enabled:
        search_context.diag_stats.fill(0)
        search_context.diag_stats[DIAG_HIST_AGE] += np.uint64(1)

    limit = min(int(game_history_count), 1024)
    for i in range(limit):
        search_context.game_history[i] = game_history_arr[i]
    search_context.game_history_count = np.int32(limit)
    search_context.tt_generation = np.uint8(tt_generation)
    search_context.move_stack.fill(NO_MOVE)
    search_context.piece_stack.fill(-1)
    search_context.nmp_min_ply = np.int32(0)
    search_context.last_iteration_pv_len = np.int32(0)
    search_context.nodes_searched = np.uint64(0)
    search_context.nodes_searched_array[0] = np.uint64(0)
    search_context.nodes_searched_array[1] = np.uint64(0)


lazy_smp_helper_return_type = numba.types.Tuple([
    numba.uint16,
    numba.int32,
    numba.uint64,
    numba.uint64,
    numba.uint64,
    numba.int32,
    numba.int32,
    numba.boolean,
    numba.boolean,
    numba.int32,
])


# Explicit signature forces one specialization matching warmup_search_jit and
# _helper_worker, and enables safe disk caching alongside _search.
@numba.njit(
    lazy_smp_helper_return_type(
        piece_bbs_signature,
        occupancy_bbs_signature,
        game_state_signature,
        numba.int32,
        search_context_type,
        numba.int32,
        numba.uint64[::1],
        numba.int32,
        numba.uint8,
    ),
    cache=True,
    nogil=True,
    boundscheck=False,
    fastmath=True,
)
def _lazy_smp_helper_loop_jit(
    piece_bbs,
    occupancy_bbs,
    game_state,
    max_depth,
    search_context,
    thread_idx,
    game_history_arr,
    game_history_count,
    tt_generation,
):
    """
    Full Iterative Deepening + Aspiration Window loop for Lazy SMP helper threads.
    Executes 100% inside nogil LLVM machine code without returning to the Python
    interpreter until stop_flag[0] is set or max_depth is reached.
    """
    _prepare_search_context_jit(
        search_context, game_history_arr, game_history_count, tt_generation
    )

    last_score = np.int32(0)
    average_score = np.int32(0)
    avg_effort = np.int64(0)
    has_average_score = False
    last_completed_depth = np.int32(0)
    cand_valid = False
    cand_move = np.uint16(NO_MOVE)
    cand_score = np.int32(-INFINITY)
    cand_uci_score = np.int32(-INFINITY)
    cand_depth = np.int32(0)
    cand_inexact_lower = False
    cand_inexact_upper = False
    cand_pv = np.zeros(MAX_PLY, dtype=np.uint16)
    cand_pv_len = np.int32(0)

    last_best_valid = False
    last_best_move = np.uint16(NO_MOVE)
    last_best_score = np.int32(-INFINITY)
    last_best_depth = np.int32(0)
    last_best_pv = np.zeros(MAX_PLY, dtype=np.uint16)
    last_best_pv_len = np.int32(0)

    total_search_nodes = np.uint64(0)
    total_q_nodes = np.uint64(0)
    total_tt_hits = np.uint64(0)
    # SF19 aspiration window diversification across threads without skipping depths
    asp_base = ASPIRATION_WINDOW_BASE + (int(thread_idx) & 7)

    for current_depth in range(1, max_depth + 1):
        if search_context.stop_flag[0]:
            break

        alpha = -INFINITY
        beta = INFINITY
        delta = ASPIRATION_WINDOW_MIN
        if current_depth > 1 and last_completed_depth > 0:
            center_score = int(average_score) if has_average_score else int(last_score)
            delta = max(
                ASPIRATION_WINDOW_MIN,
                asp_base + abs(center_score) // ASPIRATION_WINDOW_SCALE_DIV,
            )
            alpha = max(-INFINITY, center_score - delta)
            beta = min(INFINITY, center_score + delta)

        failed_high_cnt = 0
        score = np.int32(0)
        last_step_nodes = np.int64(0)
        stopped_in_iter = False

        while True:
            if search_context.stop_flag[0]:
                stopped_in_iter = True
                break
            search_context.reduction_stack[0] = 0
            adjusted_depth = max(1, current_depth - failed_high_cnt)
            res = _search(
                piece_bbs,
                occupancy_bbs,
                game_state,
                _i32(adjusted_depth),
                _i32(alpha),
                _i32(beta),
                search_context,
                _i32(0),
                _u16(NO_MOVE),
                _b_true(),
                _b_false(),
            )
            score = res[0]
            best_move_iter = res[1]
            last_step_nodes = np.int64(res[2]) + np.int64(res[3])
            total_search_nodes += res[2]
            total_q_nodes += res[3]
            total_tt_hits += res[4]
            search_context.nodes_searched_array[0] = total_search_nodes + total_q_nodes

            iter_stopped = bool(search_context.stop_flag[0])
            if best_move_iter != NO_MOVE:
                cand_valid = True
                cand_move = np.uint16(best_move_iter)
                cand_score = np.int32(score)
                cand_depth = np.int32(current_depth)
                if score >= beta:
                    cand_inexact_lower = True
                    cand_inexact_upper = False
                    cand_uci_score = np.int32(beta)
                elif score <= alpha:
                    cand_inexact_lower = False
                    cand_inexact_upper = True
                    cand_uci_score = np.int32(alpha)
                else:
                    cand_inexact_lower = False
                    cand_inexact_upper = False
                    cand_uci_score = np.int32(score)

                pv_len_i = 0
                for i in range(MAX_PLY):
                    m = search_context.pv_table[0, i]
                    if m == NO_MOVE:
                        break
                    cand_pv[i] = m
                    pv_len_i += 1
                if pv_len_i == 0:
                    cand_pv[0] = best_move_iter
                    pv_len_i = 1
                cand_pv_len = np.int32(pv_len_i)
            elif not iter_stopped:
                cand_valid = False
                cand_move = np.uint16(NO_MOVE)
                cand_score = np.int32(score)
                cand_uci_score = np.int32(score)
                cand_depth = np.int32(current_depth)
                cand_inexact_lower = False
                cand_inexact_upper = False
                cand_pv_len = np.int32(0)

            if iter_stopped:
                stopped_in_iter = True
                break

            if score <= alpha:
                beta = alpha
                alpha = max(-INFINITY, int(score) - delta)
                failed_high_cnt = 0
                delta += max(1, ASPIRATION_WINDOW_GROW_NUM * delta // 128)
            elif score >= beta:
                alpha = max(beta - delta, alpha)
                beta = min(INFINITY, int(score) + delta)
                failed_high_cnt += 1
                delta += max(1, ASPIRATION_WINDOW_GROW_NUM * delta // 128)
            else:
                break

        forgotten_mate = (
            last_best_valid
            and abs(int(last_best_score)) >= MATE_IN_MAX_PLY
            and (
                (not cand_valid)
                or abs(int(cand_score)) < abs(int(last_best_score))
                or cand_inexact_lower
                or cand_inexact_upper
            )
        )

        if not stopped_in_iter:
            last_completed_depth = np.int32(current_depth)
            if cand_valid and not forgotten_mate:
                last_best_valid = True
                last_best_move = cand_move
                last_best_score = cand_score
                last_best_depth = np.int32(current_depth)
                copy_len = min(int(cand_pv_len), MAX_PLY)
                for i in range(copy_len):
                    last_best_pv[i] = cand_pv[i]
                last_best_pv_len = np.int32(copy_len)

        aborted_loss_search = (
            stopped_in_iter
            and cand_valid
            and int(cand_score) <= -VALUE_KNOWN_WIN
            and (not cand_inexact_lower)
            and (not cand_inexact_upper)
        )

        if aborted_loss_search or (cand_valid and forgotten_mate):
            if last_best_valid:
                cand_move = last_best_move
                cand_score = last_best_score
                cand_uci_score = last_best_score
                cand_depth = np.int32(current_depth) if not stopped_in_iter else last_best_depth
                cand_inexact_lower = False
                cand_inexact_upper = False
                copy_len = min(int(last_best_pv_len), MAX_PLY)
                for i in range(copy_len):
                    cand_pv[i] = last_best_pv[i]
                cand_pv_len = np.int32(copy_len)
            elif aborted_loss_search:
                cand_inexact_lower = True

        if stopped_in_iter:
            break

        last_score = cand_score if cand_valid else np.int32(score)
        _sc64 = np.int64(last_score)
        _n_eff = last_step_nodes if last_step_nodes > np.int64(0) else np.int64(1)
        if (not has_average_score) or abs(_sc64) >= VALUE_KNOWN_WIN or abs(np.int64(average_score)) >= VALUE_KNOWN_WIN:
            average_score = np.int32(_sc64)
            avg_effort = _n_eff
            has_average_score = True
        else:
            _prev_e = avg_effort if avg_effort > np.int64(0) else np.int64(1)
            avg_effort = _prev_e + _n_eff
            _w = (np.int64(ASPIRATION_EMA_SCALE) * _n_eff * np.int64(ASPIRATION_EMA_CHI_DEN)) // (
                _n_eff * np.int64(ASPIRATION_EMA_CHI_DEN) + np.int64(ASPIRATION_EMA_CHI_NUM) * _prev_e
            )
            if _w < np.int64(ASPIRATION_EMA_MIN_WEIGHT):
                _w = np.int64(ASPIRATION_EMA_MIN_WEIGHT)
            elif _w > np.int64(ASPIRATION_EMA_MAX_WEIGHT):
                _w = np.int64(ASPIRATION_EMA_MAX_WEIGHT)
            _num = _sc64 * _w + np.int64(average_score) * (np.int64(ASPIRATION_EMA_SCALE) - _w)
            _scale = np.int64(ASPIRATION_EMA_SCALE)
            average_score = np.int32(_num // _scale if _num >= 0 else -((-_num) // _scale))
        if cand_valid:
            copy_len = min(int(cand_pv_len), MAX_PLY)
            for i in range(copy_len):
                search_context.last_iteration_pv[i] = cand_pv[i]
            search_context.last_iteration_pv_len = np.int32(copy_len)
        else:
            search_context.last_iteration_pv_len = np.int32(0)

    if cand_valid:
        copy_len = min(int(cand_pv_len), MAX_PLY)
        for i in range(copy_len):
            search_context.last_iteration_pv[i] = cand_pv[i]
        search_context.last_iteration_pv_len = np.int32(copy_len)
    else:
        search_context.last_iteration_pv_len = np.int32(0)

    return (
        np.uint16(cand_move),
        np.int32(cand_score),
        total_search_nodes,
        total_q_nodes,
        total_tt_hits,
        np.int32(cand_depth),
        np.int32(cand_uci_score),
        bool(cand_inexact_lower),
        bool(cand_inexact_upper),
        np.int32(cand_pv_len),
    )


_SMP_HELPER_CONTEXT_CACHE = OrderedDict()
_SMP_HELPER_CACHE_MAX_OWNERS = 4


def clear_smp_helper_cache():
    """Clear cached Lazy SMP helper contexts."""
    _SMP_HELPER_CONTEXT_CACHE.clear()


def _reset_cached_helper_contexts(search_context):
    """Reset any cached helper contexts owned by `search_context`."""
    ctx_id = id(search_context)
    entry = _SMP_HELPER_CONTEXT_CACHE.get(ctx_id)
    if entry is None:
        return
    tt_ptr, tt_len, stop_ptr, pool = entry
    if (
        tt_ptr != search_context.transposition_table.ctypes.data
        or tt_len != len(search_context.transposition_table)
        or stop_ptr != search_context.stop_flag.ctypes.data
    ):
        return
    from chess_engine.classical_old.engine_types import reset_search_context
    for hc in pool:
        reset_search_context(hc)


def _get_or_create_helper_contexts(search_context, needed_count, provided_helpers=None):
    """Return `needed_count` initialized Lazy SMP helper contexts synced to `search_context`."""
    if needed_count <= 0:
        return []
    main_tt_ptr = search_context.transposition_table.ctypes.data
    main_tt_len = len(search_context.transposition_table)
    main_stop_ptr = search_context.stop_flag.ctypes.data

    if provided_helpers is not None:
        pool = provided_helpers
    else:
        ctx_id = id(search_context)
        entry = _SMP_HELPER_CONTEXT_CACHE.get(ctx_id)
        if (
            entry is not None
            and entry[0] == main_tt_ptr
            and entry[1] == main_tt_len
            and entry[2] == main_stop_ptr
        ):
            pool = entry[3]
            _SMP_HELPER_CONTEXT_CACHE.move_to_end(ctx_id)
        else:
            pool = []
            _SMP_HELPER_CONTEXT_CACHE[ctx_id] = (main_tt_ptr, main_tt_len, main_stop_ptr, pool)
            _SMP_HELPER_CONTEXT_CACHE.move_to_end(ctx_id)
            while len(_SMP_HELPER_CONTEXT_CACHE) > _SMP_HELPER_CACHE_MAX_OWNERS:
                _SMP_HELPER_CONTEXT_CACHE.popitem(last=False)

    for idx in range(min(len(pool), needed_count)):
        hc = pool[idx]
        if (
            hc.transposition_table.ctypes.data != main_tt_ptr
            or len(hc.transposition_table) != main_tt_len
            or hc.stop_flag.ctypes.data != main_stop_ptr
        ):
            pool[idx] = create_smp_helper_context(search_context)

    while len(pool) < needed_count:
        pool.append(create_smp_helper_context(search_context))

    active_helpers = pool[:needed_count]
    for hc in active_helpers:
        hc.tune[:] = search_context.tune[:]
        hc.eval_weights[:] = search_context.eval_weights[:]
        hc.enable_nmp = bool(search_context.enable_nmp)
        hc.enable_rfp = bool(search_context.enable_rfp)
        hc.enable_razoring = bool(search_context.enable_razoring)
        hc.enable_lmr = bool(search_context.enable_lmr)
        hc.enable_see_pruning = bool(search_context.enable_see_pruning)
        hc.enable_lmp = bool(search_context.enable_lmp)
        hc.enable_fp = bool(search_context.enable_fp)
        hc.enable_probcut = bool(search_context.enable_probcut)
        hc.enable_multicut = bool(search_context.enable_multicut)
        hc.diag_enabled = False
        hc.nodes_searched = np.uint64(0)
        hc.nodes_searched_array[0] = np.uint64(0)
        hc.nodes_searched_array[1] = np.uint64(0)
    return active_helpers


def warmup_search_jit(search_context=None):
    """
    Warm up search/QS/Lazy SMP wrappers and lazy Python accessors on a tiny position.
    Call from UCI `isready` or tournament harness so the first timed go is hot.
    """
    from chess_engine.classical_old.fen_parser import parse_fen
    from chess_engine.classical_old.transposition_table import create_transposition_table
    from chess_engine.classical_old.engine_types import SearchContext

    p_bbs, o_bbs, g_state = parse_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    )
    if search_context is None:
        MAX_PLY_L = 128
        tt = create_transposition_table(1)
        search_context = SearchContext(
            tt,
            np.zeros(MAX_PLY_L * 2, dtype=np.uint16),
            np.zeros((MAX_PLY_L, MAX_PLY_L), dtype=np.uint16),
            np.zeros((12, 64), dtype=np.int32),
            np.zeros((64, 64), dtype=np.int32),
            np.zeros((5, 12, 64, 12, 64), dtype=np.int16),
            np.zeros((12, 64, 6), dtype=np.int32),
            np.full((8192, 12, 64), -1238, dtype=np.int16),
            np.zeros(16384, dtype=np.int16),
            np.zeros(16384, dtype=np.int16),
            np.zeros(16384, dtype=np.int16),
            np.zeros(16384, dtype=np.int16),
            np.zeros((12, 64, 12, 64), dtype=np.int16),
        )
    _lazy_smp_helper_loop_jit(
        p_bbs.copy(),
        o_bbs.copy(),
        g_state.copy(),
        np.int32(1),
        search_context,
        np.int32(1),
        search_context.game_history,
        np.int32(0),
        np.uint8(0),
    )
    iterative_deepening_search(
        p_bbs, o_bbs, g_state, 1,
        {"optimum_time": 0, "maximum_time": 0},
        search_context,
        verbose=False,
    )
    return True


class RootThreadResult:
    """Per-thread root search outcome used by SF19 get_best_thread voting."""

    __slots__ = (
        "thread_id",
        "move",
        "score",
        "uci_score",
        "depth",
        "pv",
        "pv_len",
        "inexact_lower",
        "inexact_upper",
    )

    def __init__(
        self,
        thread_id,
        move,
        score,
        uci_score=None,
        depth=0,
        pv=None,
        pv_len=None,
        inexact_lower=False,
        inexact_upper=False,
    ):
        self.thread_id = int(thread_id)
        self.move = int(move)
        self.score = int(score)
        self.uci_score = int(score if uci_score is None else uci_score)
        self.depth = int(depth)
        self.pv = list(pv) if pv is not None else ([int(move)] if int(move) != int(NO_MOVE) else [])
        self.pv_len = int(len(self.pv) if pv_len is None else pv_len)
        self.inexact_lower = bool(inexact_lower)
        self.inexact_upper = bool(inexact_upper)

    def is_inexact(self):
        return self.inexact_lower or self.inexact_upper

    def is_valid(self):
        return self.move != int(NO_MOVE) and self.score > -INFINITY

    def is_decisive(self):
        return abs(self.score) >= MATE_IN_MAX_PLY

    def is_exact_decisive(self):
        return self.is_valid() and self.is_decisive() and not self.is_inexact()

    def is_win(self):
        return self.score >= VALUE_KNOWN_WIN

    def is_loss(self):
        return self.score <= -VALUE_KNOWN_WIN


def apply_root_iteration_guards(
    cand_valid,
    cand_move,
    cand_score,
    cand_uci_score,
    cand_depth,
    cand_inexact_lower,
    cand_inexact_upper,
    cand_pv,
    last_best_valid,
    last_best_move,
    last_best_score,
    last_best_depth,
    last_best_pv,
    current_depth,
    stopped_in_iter,
):
    """
    Apply SF19 forgottenMate and abortedLossSearch rollback protection after a root iteration.
    """
    forgotten_mate = (
        bool(last_best_valid)
        and abs(int(last_best_score)) >= MATE_IN_MAX_PLY
        and (
            (not bool(cand_valid))
            or abs(int(cand_score)) < abs(int(last_best_score))
            or bool(cand_inexact_lower)
            or bool(cand_inexact_upper)
        )
    )

    if (not stopped_in_iter) and cand_valid and (not forgotten_mate):
        last_best_valid = True
        last_best_move = int(cand_move)
        last_best_score = int(cand_score)
        last_best_depth = int(current_depth)
        last_best_pv = list(cand_pv)

    aborted_loss_search = (
        bool(stopped_in_iter)
        and bool(cand_valid)
        and int(cand_score) <= -VALUE_KNOWN_WIN
        and (not bool(cand_inexact_lower))
        and (not bool(cand_inexact_upper))
    )

    rolled_back = False
    if aborted_loss_search or (bool(cand_valid) and forgotten_mate):
        if last_best_valid:
            cand_move = int(last_best_move)
            cand_score = int(last_best_score)
            cand_uci_score = int(last_best_score)
            cand_depth = int(current_depth) if not stopped_in_iter else int(last_best_depth)
            cand_inexact_lower = False
            cand_inexact_upper = False
            cand_pv = list(last_best_pv)
            rolled_back = True
        elif aborted_loss_search:
            cand_inexact_lower = True

    return (
        int(cand_move),
        int(cand_score),
        int(cand_uci_score),
        int(cand_depth),
        bool(cand_inexact_lower),
        bool(cand_inexact_upper),
        list(cand_pv),
        bool(last_best_valid),
        int(last_best_move),
        int(last_best_score),
        int(last_best_depth),
        list(last_best_pv),
        rolled_back,
    )


def select_best_thread(thread_results):
    """
    SF19 ThreadPool::get_best_thread() equivalent.
    Pools Thread 0 and all helper threads using score-weighted voting,
    exact decisive/mate priority, unconfirmed-loss rejection, and PV-length /
    score / depth tie-breaking.
    """
    if not thread_results:
        return None
    valid_threads = [th for th in thread_results if th is not None and th.is_valid()]
    if not valid_threads:
        return thread_results[0]

    best_thread = valid_threads[0]
    min_score = min(th.score for th in valid_threads)

    votes = {}
    for th in valid_threads:
        votes[th.move] = votes.get(th.move, 0) + (th.score - min_score + 14)

    for th in valid_threads[1:]:
        best_decisive = best_thread.is_exact_decisive()
        new_decisive = th.is_exact_decisive()

        if best_decisive:
            if new_decisive:
                if th.is_win() and best_thread.is_loss():
                    best_thread = th
                elif best_thread.is_win() and th.is_loss():
                    continue
                elif abs(th.score) > abs(best_thread.score):
                    best_thread = th
                elif abs(th.score) == abs(best_thread.score):
                    best_vote = votes[best_thread.move]
                    new_vote = votes[th.move]
                    if (
                        new_vote > best_vote
                        or (
                            new_vote == best_vote
                            and (th.pv_len, th.score, th.depth)
                            > (best_thread.pv_len, best_thread.score, best_thread.depth)
                        )
                    ):
                        best_thread = th
        else:
            if new_decisive:
                best_thread = th
            elif best_thread.is_loss() and not th.is_loss():
                best_thread = th
            elif (not th.is_loss()) or best_thread.is_loss():
                best_vote = votes[best_thread.move]
                new_vote = votes[th.move]
                if (
                    new_vote > best_vote
                    or (
                        new_vote == best_vote
                        and (th.pv_len, th.score, th.depth)
                        > (best_thread.pv_len, best_thread.score, best_thread.depth)
                    )
                ):
                    best_thread = th

    return best_thread


def _update_aspiration_average_score(score, avg_score, avg_effort, has_avg, step_nodes):
    """Update SF19 effort-weighted EMA aspiration center; reset across decisive bounds."""
    n_eff = max(1, int(step_nodes))
    sc_int = int(score)
    if (not has_avg) or abs(sc_int) >= VALUE_KNOWN_WIN or abs(int(avg_score)) >= VALUE_KNOWN_WIN:
        return sc_int, n_eff, True
    prev_e = max(1, int(avg_effort))
    new_effort = prev_e + n_eff
    w = (ASPIRATION_EMA_SCALE * n_eff * ASPIRATION_EMA_CHI_DEN) // (
        n_eff * ASPIRATION_EMA_CHI_DEN + ASPIRATION_EMA_CHI_NUM * prev_e
    )
    if w < ASPIRATION_EMA_MIN_WEIGHT:
        w = ASPIRATION_EMA_MIN_WEIGHT
    elif w > ASPIRATION_EMA_MAX_WEIGHT:
        w = ASPIRATION_EMA_MAX_WEIGHT
    num = sc_int * w + int(avg_score) * (ASPIRATION_EMA_SCALE - w)
    new_avg = num // ASPIRATION_EMA_SCALE if num >= 0 else -((-num) // ASPIRATION_EMA_SCALE)
    return new_avg, new_effort, True


def iterative_deepening_search(
    piece_bbs,
    occupancy_bbs,
    game_state,
    max_depth,
    time_config,
    search_context,
    game_history_list=None,
    tt_generation=0,
    verbose=True,
    num_threads=1,
    helper_contexts=None,
):
    start_time = time.time()
    
    # --- Age history tables (Phase 1a: ÷2 via JIT trunc_div; avoids float64 np.divide allocs) ---
    _age_history_tables_jit(search_context)
    # Fresh diagnostics each root search (not aged)
    if search_context.diag_enabled:
        search_context.diag_stats[:] = 0
        search_context.diag_stats[DIAG_HIST_AGE] += np.uint64(1)

    # --- Setup Game History ---
    if game_history_list is not None:
        count = len(game_history_list)
        limit = min(count, 1024)
        start_offset = count - limit
        for i in range(limit):
            search_context.game_history[i] = game_history_list[start_offset + i]
        search_context.game_history_count = limit
    else:
        search_context.game_history_count = 0
        
    # --- Setup TT Generation ---
    search_context.tt_generation = tt_generation

    maximum_time_ms = time_config.get('maximum_time', 0)
    optimum_time_ms = time_config.get('optimum_time', 0)
    
    transposition_table = search_context.transposition_table
    
    if maximum_time_ms > 0:
        search_context.end_time = start_time + (maximum_time_ms / 1000.0)
    else:
        search_context.end_time = 0.0
    
    search_context.stop_flag[0] = False

    nodes_limit = time_config.get('nodes_limit', 0)

    last_score = 0
    average_score = 0
    avg_effort = 0
    has_average_score = False
    # Init before timer thread so nodes_limit closure never races NameError
    # ``total_nodes`` is the all-node counter used by UCI and fixed-node
    # stopping.  The public return tuple historically exposes main-search
    # nodes and qnodes separately, so keep a distinct accumulator for res[2].
    # Callers may then compute total nodes exactly once as search + qnodes.
    total_nodes, total_search_nodes, total_q_nodes, total_tt_hits = (
        np.uint64(v) for v in [0] * 4
    )
    last_completed_depth = 0
    best_move_from_last_depth = NO_MOVE
    # Fresh root search: no previous-iteration PV until depth 1 completes
    search_context.last_iteration_pv_len = np.int32(0)

    cand_valid = False
    cand_move = int(NO_MOVE)
    cand_score = -INFINITY
    cand_uci_score = -INFINITY
    cand_depth = 0
    cand_inexact_lower = False
    cand_inexact_upper = False
    cand_pv = []

    last_best_valid = False
    last_best_move = int(NO_MOVE)
    last_best_score = -INFINITY
    last_best_depth = 0
    last_best_pv = []
    uci_pv_sent = False

    # Spawn a Python timer only for wall-clock limits. Fixed-node stopping is
    # checked directly in JIT through nodes_searched_array[1].
    timer_thread = None
    nodes_searched_array = search_context.nodes_searched_array
    # Slot 0 publishes per-iteration progress; slot 1 carries the remaining
    # fixed-node budget for direct checks in the JIT hot path.
    # Leaving the previous move's value here can make a fresh search stop
    # before depth 1 and return NO_MOVE (reported by tournament as failure).
    nodes_searched_array[0] = np.uint64(0)
    nodes_searched_array[1] = np.uint64(0)

    # Clear Counter Moves at start of search? Stockfish doesn't seem to reset them per search, 
    # but usually they are part of thread data. We can keep them or clear them.
    # Clearing them ensures no pollution from previous moves in different game contexts if not handled by generations.
    # However, for the same game, it might be useful. 
    # Let's clear them to be safe and consistent with "new search".
    # PRESERVED: search_context.counter_moves is NOT cleared here to prevent state pollution loss
    search_context.move_stack.fill(NO_MOVE)
    search_context.piece_stack.fill(-1)
    search_context.nmp_min_ply = np.int32(0)

    # --- Spawn Lazy SMP Helper Threads (when num_threads > 1) ---
    active_helpers = []
    helper_threads = []
    helper_results = []
    if num_threads > 1 and max_depth >= 1:
        active_helpers = _get_or_create_helper_contexts(
            search_context, int(num_threads) - 1, helper_contexts
        )
        helper_results = [None] * len(active_helpers)
        gh_arr = search_context.game_history.copy()
        gh_cnt = np.int32(search_context.game_history_count)
        tt_gen_u8 = np.uint8(tt_generation)
        helper_node_cap = np.uint64(max(1, int(nodes_limit))) if nodes_limit > 0 else np.uint64(0)
        for idx, hc in enumerate(active_helpers):
            hc.nodes_searched_array[1] = helper_node_cap
            p_copy = piece_bbs.copy()
            o_copy = occupancy_bbs.copy()
            g_copy = game_state.copy()
            t_idx = np.int32(idx + 1)

            def _helper_worker(slot=idx, p_b=p_copy, o_b=o_copy, g_s=g_copy, h_ctx=hc, tid=t_idx):
                helper_results[slot] = _lazy_smp_helper_loop_jit(
                    p_b,
                    o_b,
                    g_s,
                    np.int32(max_depth),
                    h_ctx,
                    tid,
                    gh_arr,
                    gh_cnt,
                    tt_gen_u8,
                )

            t = threading.Thread(target=_helper_worker, daemon=True)
            helper_threads.append(t)
            t.start()

    # [total_completed_nodes, cand_valid, last_completed_depth]
    monitor_state = [0, False, 0]
    if search_context.end_time > 0.0 or (nodes_limit > 0 and active_helpers):
        def timer_worker():
            end_time = search_context.end_time
            check_nodes = nodes_limit > 0 and len(active_helpers) > 0

            while True:
                if search_context.stop_flag[0]:
                    return
                if end_time > 0.0 and time.time() >= end_time:
                    search_context.stop_flag[0] = True
                    return
                if check_nodes and (monitor_state[1] or monitor_state[2] > 0):
                    combined = monitor_state[0] + int(nodes_searched_array[0])
                    for hc in active_helpers:
                        combined += int(hc.nodes_searched_array[0])
                    if combined >= nodes_limit:
                        search_context.stop_flag[0] = True
                        return
                time.sleep(0.002) # Polling interval of 2ms for high responsiveness

        timer_thread = threading.Thread(target=timer_worker, daemon=True)
        timer_thread.start()

    for current_depth in range(1, max_depth + 1):
        if search_context.stop_flag[0]:
            break

        uci_pv_sent = False

        # Aspiration Window Logic
        alpha = -INFINITY
        beta = INFINITY
        delta = ASPIRATION_WINDOW_MIN
        aspiration_depth_slot = min(current_depth, DIAG_ASPIRATION_DEPTH_SLOTS - 1)
        
        if current_depth > 1:
            # S-10: SF19 effort-weighted averageScore center + tightened linear delta
            center_score = average_score if has_average_score else last_score
            delta = max(
                ASPIRATION_WINDOW_MIN,
                ASPIRATION_WINDOW_BASE
                + abs(int(center_score)) // ASPIRATION_WINDOW_SCALE_DIV,
            )
            alpha = max(-INFINITY, int(center_score) - delta)
            beta = min(INFINITY, int(center_score) + delta)
            if search_context.diag_enabled:
                search_context.diag_stats[
                    DIAG_ASPIRATION_ITERATIONS_BASE + aspiration_depth_slot
                ] += np.uint64(1)
                max_delta_idx = (
                    DIAG_ASPIRATION_MAX_DELTA_BASE + aspiration_depth_slot
                )
                if delta > int(search_context.diag_stats[max_delta_idx]):
                    search_context.diag_stats[max_delta_idx] = np.uint64(delta)

        search_context.nodes_searched = np.uint64(0)
        # ``total_nodes`` already contains completed iterations; the shared
        # timer counter must start at zero for this new iteration.
        nodes_searched_array[0] = np.uint64(0)
        if nodes_limit > 0:
            helper_nodes_so_far = (
                sum(int(hc.nodes_searched_array[0]) for hc in active_helpers)
                if active_helpers
                else 0
            )
            remaining_nodes = int(nodes_limit) - (int(total_nodes) + helper_nodes_so_far)
            if remaining_nodes <= 0 and (cand_valid or last_completed_depth > 0):
                search_context.stop_flag[0] = True
                break
            nodes_searched_array[1] = np.uint64(max(1, remaining_nodes))
        else:
            nodes_searched_array[1] = np.uint64(0)
        failed_high_cnt = 0
        score = 0
        last_step_nodes = 0
        stopped_in_iter = False
        
        while True:
            if search_context.stop_flag[0]:
                stopped_in_iter = True
                break
            search_context.reduction_stack[0] = 0
            # Fail-High 降深重搜策略
            adjusted_depth = max(1, current_depth - failed_high_cnt)
            # Root entry: force signature types so only one _search specialization is built.
            res = _search(
                piece_bbs, occupancy_bbs, game_state,
                _i32(adjusted_depth), _i32(alpha), _i32(beta),
                search_context, _i32(0), _u16(NO_MOVE), _b_true(), _b_false(),
            )
            score = int(res[0])
            best_move_iter = res[1]
            last_step_nodes = int(res[2]) + int(res[3])
            
            # Always accumulate stats from the search (even if stopped or failed window)
            total_search_nodes += res[2]
            total_q_nodes += res[3]; total_tt_hits += res[4]

            iter_stopped = bool(search_context.stop_flag[0])
            if best_move_iter != NO_MOVE:
                cand_valid = True
                monitor_state[1] = True
                cand_move = int(best_move_iter)
                cand_score = score
                cand_depth = current_depth
                if score >= beta:
                    cand_inexact_lower = True
                    cand_inexact_upper = False
                    cand_uci_score = int(beta)
                elif score <= alpha:
                    cand_inexact_lower = False
                    cand_inexact_upper = True
                    cand_uci_score = int(alpha)
                else:
                    cand_inexact_lower = False
                    cand_inexact_upper = False
                    cand_uci_score = score

                extracted_pv = []
                for i in range(MAX_PLY):
                    m = search_context.pv_table[0, i]
                    if m == NO_MOVE:
                        break
                    extracted_pv.append(int(m))
                if not extracted_pv:
                    extracted_pv.append(int(best_move_iter))
                cand_pv = extracted_pv
            elif not iter_stopped:
                cand_valid = False
                cand_move = int(NO_MOVE)
                cand_score = score
                cand_uci_score = score
                cand_depth = current_depth
                cand_inexact_lower = False
                cand_inexact_upper = False
                cand_pv = []

            if iter_stopped:
                stopped_in_iter = True
                break
            
            if score <= alpha:
                # Fail-Low: Beta 鎖定至 alpha (已證偽不可能大於 alpha)，Alpha 基於回傳分數擴張 (對齊 SF17/18)
                if search_context.diag_enabled:
                    search_context.diag_stats[
                        DIAG_ASPIRATION_FAIL_LOW_BASE + aspiration_depth_slot
                    ] += np.uint64(1)
                    search_context.diag_stats[
                        DIAG_ASPIRATION_RESEARCH_BASE + aspiration_depth_slot
                    ] += np.uint64(1)
                    search_context.diag_stats[
                        DIAG_ASPIRATION_WASTED_NODES_BASE + aspiration_depth_slot
                    ] += np.uint64(int(res[2]) + int(res[3]))
                beta = alpha
                alpha = max(-INFINITY, score - delta)
                failed_high_cnt = 0
                delta += max(1, ASPIRATION_WINDOW_GROW_NUM * delta // 128)
                if search_context.diag_enabled:
                    max_delta_idx = (
                        DIAG_ASPIRATION_MAX_DELTA_BASE + aspiration_depth_slot
                    )
                    if delta > int(search_context.diag_stats[max_delta_idx]):
                        search_context.diag_stats[max_delta_idx] = np.uint64(delta)
                # log_info(f"depth {current_depth} fail low ({score} <= {alpha}), widening to [{alpha}, {beta}]")
            elif score >= beta:
                # Fail-High: Beta 基於回傳分數擴張，Alpha 向上拉升收窄視窗 (對齊 SF17/18)
                if search_context.diag_enabled:
                    search_context.diag_stats[
                        DIAG_ASPIRATION_FAIL_HIGH_BASE + aspiration_depth_slot
                    ] += np.uint64(1)
                    search_context.diag_stats[
                        DIAG_ASPIRATION_RESEARCH_BASE + aspiration_depth_slot
                    ] += np.uint64(1)
                    search_context.diag_stats[
                        DIAG_ASPIRATION_WASTED_NODES_BASE + aspiration_depth_slot
                    ] += np.uint64(int(res[2]) + int(res[3]))
                alpha = max(beta - delta, alpha)
                beta = min(INFINITY, score + delta)
                failed_high_cnt += 1
                delta += max(1, ASPIRATION_WINDOW_GROW_NUM * delta // 128)
                if search_context.diag_enabled:
                    max_delta_idx = (
                        DIAG_ASPIRATION_MAX_DELTA_BASE + aspiration_depth_slot
                    )
                    if delta > int(search_context.diag_stats[max_delta_idx]):
                        search_context.diag_stats[max_delta_idx] = np.uint64(delta)
                # log_info(f"depth {current_depth} fail high ({score} >= {beta}), widening to [{alpha}, {beta}]")
            else:
                # Score is within window, we are done with this depth
                break
        
        total_nodes += search_context.nodes_searched
        nodes_searched_array[0] = np.uint64(0)
        monitor_state[0] = int(total_nodes)
        helper_nodes_now = (
            sum(int(hc.nodes_searched_array[0]) for hc in active_helpers)
            if active_helpers
            else 0
        )

        if not stopped_in_iter and cand_move == int(NO_MOVE):
            # GHI: use halfmove-aware key to match the key used inside the search
            _id_tt_key = np.uint64(get_tt_key(game_state[4], int(game_state[3])))
            _id_tt_flag, _id_tt_best_move = probe_tt_best_move(transposition_table, _id_tt_key)
            if _id_tt_flag != TT_FLAG_NONE and _id_tt_best_move != NO_MOVE:
                cand_move = int(_id_tt_best_move)
                cand_valid = True
                cand_pv = [cand_move]
            elif search_context.pv_table[0, 0] != NO_MOVE:
                cand_move = int(search_context.pv_table[0, 0])
                cand_valid = True
                cand_pv = [cand_move]

        (
            cand_move,
            cand_score,
            cand_uci_score,
            cand_depth,
            cand_inexact_lower,
            cand_inexact_upper,
            cand_pv,
            last_best_valid,
            last_best_move,
            last_best_score,
            last_best_depth,
            last_best_pv,
            rolled_back,
        ) = apply_root_iteration_guards(
            cand_valid,
            cand_move,
            cand_score,
            cand_uci_score,
            cand_depth,
            cand_inexact_lower,
            cand_inexact_upper,
            cand_pv,
            last_best_valid,
            last_best_move,
            last_best_score,
            last_best_depth,
            last_best_pv,
            current_depth,
            stopped_in_iter,
        )
        if rolled_back:
            uci_pv_sent = False

        if stopped_in_iter:
            if verbose:
                log_info(f"Search stopped at depth {current_depth} due to limit.")
            break

        # --- This block only runs if the search for the current depth was fully completed ---
        last_completed_depth = current_depth
        monitor_state[2] = int(last_completed_depth)
        last_score = cand_score if cand_valid else score
        average_score, avg_effort, has_average_score = _update_aspiration_average_score(
            last_score, average_score, avg_effort, has_average_score, last_step_nodes
        )
        best_move_from_last_depth = np.uint16(cand_move)

        # Snapshot PV for next iteration's followPV tracking (SF lastIterationPV)
        lpv_len = min(len(cand_pv), MAX_PLY)
        for i in range(lpv_len):
            search_context.last_iteration_pv[i] = np.uint16(cand_pv[i])
        search_context.last_iteration_pv_len = np.int32(lpv_len)

        elapsed_time_ms = (time.time() - start_time) * 1000
        pv_string = " ".join(move_to_uci(np.uint16(m)) for m in cand_pv)
        uci_score_string = format_score_for_uci(cand_uci_score if cand_valid else score)

        if verbose:
            combined_nodes = int(total_nodes) + helper_nodes_now
            nps = int(combined_nodes / (elapsed_time_ms / 1000)) if elapsed_time_ms > 0 else 0
            hashfull_val = hashfull(transposition_table, search_context.tt_generation)
            print(f"info depth {current_depth} score {uci_score_string} nodes {combined_nodes} nps {nps} hashfull {hashfull_val / 10:.1f}% time {int(elapsed_time_ms)} pv {pv_string}")
            uci_pv_sent = True

        if nodes_limit > 0 and (int(total_nodes) + helper_nodes_now) >= nodes_limit:
            search_context.stop_flag[0] = True
            if verbose:
                log_info(f"Search stopped at depth {current_depth} due to limit.")
            break

        # Predictive soft time limit
        if maximum_time_ms > 0:
            if optimum_time_ms > 0 and elapsed_time_ms > optimum_time_ms:
                if verbose:
                    log_info(f"Optimum time reached at depth {current_depth}. Stopping.")
                break
            if elapsed_time_ms * 2.0 > maximum_time_ms:
                if verbose:
                    log_info(f"Predictive termination at depth {current_depth} to avoid timeout.")
                break

    # Signal timer thread and Lazy SMP helper threads to stop and clean up
    search_context.stop_flag[0] = True
    nodes_searched_array[1] = np.uint64(0)
    if timer_thread is not None:
        timer_thread.join()
    for t in helper_threads:
        t.join()
    for hc in active_helpers:
        hc.nodes_searched_array[1] = np.uint64(0)

    for h_res in helper_results:
        if h_res is not None:
            total_search_nodes += h_res[2]
            total_q_nodes += h_res[3]
            total_tt_hits += h_res[4]

    thread0_result = RootThreadResult(
        thread_id=0,
        move=cand_move if cand_valid else int(NO_MOVE),
        score=cand_score if cand_valid else -INFINITY,
        uci_score=cand_uci_score if cand_valid else -INFINITY,
        depth=cand_depth if cand_valid else int(last_completed_depth),
        pv=cand_pv if cand_valid else [],
        pv_len=len(cand_pv) if cand_valid else 0,
        inexact_lower=cand_inexact_lower if cand_valid else False,
        inexact_upper=cand_inexact_upper if cand_valid else False,
    )

    helper_thread_results = []
    for idx, h_res in enumerate(helper_results):
        if h_res is None:
            continue
        (
            h_move,
            h_score,
            _,
            _,
            _,
            h_depth,
            h_uci_score,
            h_inexact_lower,
            h_inexact_upper,
            h_pv_len,
        ) = h_res
        hc = active_helpers[idx]
        pv_count = max(0, min(int(h_pv_len), MAX_PLY))
        h_pv = [int(hc.last_iteration_pv[i]) for i in range(pv_count)]
        if int(h_move) != int(NO_MOVE) and not h_pv:
            h_pv = [int(h_move)]
            pv_count = 1
        helper_thread_results.append(
            RootThreadResult(
                thread_id=idx + 1,
                move=int(h_move),
                score=int(h_score),
                uci_score=int(h_uci_score),
                depth=int(h_depth),
                pv=h_pv,
                pv_len=pv_count,
                inexact_lower=bool(h_inexact_lower),
                inexact_upper=bool(h_inexact_upper),
            )
        )

    is_fixed_depth = (
        int(max_depth) < MAX_PLY
        and int(maximum_time_ms) <= 0
        and int(optimum_time_ms) <= 0
        and int(nodes_limit) <= 0
    )

    if not helper_thread_results:
        best_thread = thread0_result
    elif is_fixed_depth:
        # Match SF19 !limits.depth: preserve Thread 0's fixed-depth decision unless NO_MOVE
        if thread0_result.is_valid():
            best_thread = thread0_result
        else:
            best_thread = select_best_thread([thread0_result] + helper_thread_results)
    else:
        best_thread = select_best_thread([thread0_result] + helper_thread_results)

    if best_thread is not None and best_thread.is_valid():
        final_best_move = np.uint16(best_thread.move)
        last_score = int(best_thread.score)
        last_completed_depth = int(best_thread.depth)
        if verbose and (best_thread.thread_id != 0 or not uci_pv_sent):
            elapsed_time_ms = (time.time() - start_time) * 1000
            combined_nodes = int(total_search_nodes) + int(total_q_nodes)
            nps = int(combined_nodes / (elapsed_time_ms / 1000)) if elapsed_time_ms > 0 else 0
            hashfull_val = hashfull(transposition_table, search_context.tt_generation)
            out_pv = best_thread.pv if best_thread.pv else [int(best_thread.move)]
            pv_string = " ".join(move_to_uci(np.uint16(m)) for m in out_pv)
            uci_score_string = format_score_for_uci(int(best_thread.uci_score))
            bound_suffix = (
                " lowerbound"
                if best_thread.inexact_lower
                else (" upperbound" if best_thread.inexact_upper else "")
            )
            out_depth = max(1, int(best_thread.depth))
            print(
                f"info depth {out_depth} score {uci_score_string}{bound_suffix} "
                f"nodes {combined_nodes} nps {nps} hashfull {hashfull_val / 10:.1f}% "
                f"time {int(elapsed_time_ms)} pv {pv_string}"
            )
    else:
        final_best_move = best_move_from_last_depth
        if not cand_valid and cand_depth > 0:
            last_score = int(cand_score)

    if max_depth >= 1:
        legal_moves = generate_legal_moves(piece_bbs, occupancy_bbs, game_state)
        if len(legal_moves) > 0:
            is_legal = False
            for lm in legal_moves:
                if lm == final_best_move:
                    is_legal = True
                    break
            if not is_legal:
                final_best_move = legal_moves[0]

    return (final_best_move, last_score, total_search_nodes, total_q_nodes, total_tt_hits, last_completed_depth)

def format_score_for_uci(score):
    if abs(score) >= MATE_IN_MAX_PLY:
        if score > 0:
            moves_to_mate = (MATE_SCORE - score + 1) // 2
            return f"mate {moves_to_mate}"
        else:
            moves_to_mate = (MATE_SCORE + score + 1) // 2
            return f"mate {-moves_to_mate}"
    return f"cp {score}"
