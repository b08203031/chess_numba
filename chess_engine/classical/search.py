# chess_engine/classical/search.py
from collections import OrderedDict
import os
import threading
import time
import numba
from numba import types as _nb_types
from numba.extending import intrinsic
import numpy as np

from chess_engine.classical.bitboard_utils import (
    BISHOP_RAYS, LINE_BB, ROOK_RAYS, SQUARES_BETWEEN, count_bits, find_piece_type_on_square_side,
    get_lsb_index, mb_get, mb_get_ptr, _ld_bishop_ray, _ld_line_bb, _ld_rook_ray, _ld_sq_between,
)
from chess_engine.classical.board_operations import (
    make_move_undo_raw, make_null_move_raw, unmake_move_undo_raw,
    _call_make_move_undo_sym, _call_unmake_move_undo_sym,
)
from chess_engine.classical.constants import (
    ASPIRATION_EMA_CHI_DEN, ASPIRATION_EMA_CHI_NUM, ASPIRATION_EMA_MAX_WEIGHT, ASPIRATION_EMA_MIN_WEIGHT, ASPIRATION_EMA_SCALE, ASPIRATION_WINDOW_BASE, ASPIRATION_WINDOW_GROW_NUM, ASPIRATION_WINDOW_MIN, ASPIRATION_WINDOW_SCALE_DIV, BB_SQUARES, BISHOP, BLACK,
    CAPTURE_GOOD_SEE_DIV, CAPTURE_MALUS_SCALE_DEN, CAPTURE_MALUS_SCALE_NUM, CAP_FP_BASE, CAP_FP_CAPTHIST_DEN, CAP_FP_CAPTHIST_NUM, CAP_FP_LMR_MULT, CAP_FP_MAX_LMR_DEPTH, CAP_SEE_CAPTHIST_DEN, CAP_SEE_CAPTHIST_NUM, CORRECTION_BONUS_HAS_MOVE_DIV, CORRECTION_BONUS_NO_MOVE_DIV,
    CORRECTION_CNTCV_WEIGHT, CORRECTION_COLOR_MASK, CORRECTION_COLOR_SHIFT, CORRECTION_COLOR_SIZE, CORRECTION_CONT_2PLY_NUM, CORRECTION_CONT_4PLY_NUM, CORRECTION_CONT_SCALE_DEN, CORRECTION_HISTORY_CNTCV_FALLBACK, CORRECTION_HISTORY_DIVISOR, CORRECTION_HISTORY_LIMIT,
    CORRECTION_HISTORY_MASK, CORRECTION_HISTORY_MINOR_WEIGHT, CORRECTION_HISTORY_NON_PAWN_WEIGHT, CORRECTION_HISTORY_OUTER_SCALE, CORRECTION_HISTORY_PAWN_WEIGHT, CORRECTION_HISTORY_SIZE, CORRECTION_HISTORY_UPDATE_DEPTH, CORRECTION_MINOR_SCALE_DEN, CORRECTION_MINOR_SCALE_NUM,
    CORRECTION_NP_SCALE_DEN, CORRECTION_NP_SCALE_NUM, DELTA_PRUNING_MARGIN, DISSONANCE_TT_DEPTH_SLACK, ENABLE_CAPTURE_FUTILITY, ENABLE_CONTINUATION_HISTORY_PRUNING, ENABLE_DELTA_PRUNING, ENABLE_HISTORY_PRUNING, ENABLE_HIST_LMR_DEPTH_PRUNING, ENABLE_IIR,
    ENABLE_MATE_DISTANCE_PRUNING, ENABLE_PROBCUT_TT_SHORTCUT, ENABLE_SEE_IN_QUIESCENCE, ENABLE_SINGULAR_EXTENSIONS, FAIL_LOW_MIN_LEGAL_MOVES, FIFTY_MOVE_RULE_LIMIT, FP_BASE, FP_DISSONANCE_THRESHOLD, FP_MAX_LMR_DEPTH, FP_MULTIPLIER, GOOD_QUIET_THRESHOLD, HINDSIGHT_EVAL_SUM_MARGIN,
    HINDSIGHT_INCREASE_MIN_PRIOR, HINDSIGHT_REDUCE_MIN_PRIOR, HISTORY_AGE_MAIN_DEN, HISTORY_AGE_MAIN_NUM, HISTORY_BONUS_CAP, HISTORY_BONUS_SCALE, HISTORY_MALUS_CAP, HISTORY_MAX_BUTTERFLY, HISTORY_MAX_CAPTURE, HISTORY_MAX_MAIN, HISTORY_NODE_WIDTH_DIV, HISTORY_PRUNE_CONT1_FLOOR, HISTORY_QUIET_MALUS_DECAY_DEN,
    HISTORY_QUIET_MALUS_DECAY_NUM, HISTORY_QUIET_MALUS_SCALE_DEN, HISTORY_QUIET_MALUS_SCALE_NUM, HISTORY_WEIGHT_CONT_1, HISTORY_WEIGHT_CONT_2, HISTORY_WEIGHT_CONT_3, HISTORY_WEIGHT_CONT_4, HISTORY_WEIGHT_CONT_5, HISTORY_WEIGHT_MAIN, IIR_MIN_DEPTH, INFINITY, KING, KNIGHT, LMP_MIN_LIMIT, LMP_MOVE_COUNT, LMP_SCALE_PERCENT, LMR_ADVANCED_PAWN_BLACK_RANK, LMR_ADVANCED_PAWN_RELIEF, LMR_ADVANCED_PAWN_WHITE_RANK,
    LMR_ALLNODE_EXTRA, LMR_ALLNODE_SCALE_DENOM_BASE, LMR_ALLNODE_SCALE_DENOM_OFFSET, LMR_ALLNODE_SCALE_NUM, LMR_BAD_CAPTURE_BONUS, LMR_BASE_OFFSET, LMR_CAPTURE_VICTIM_DIV, LMR_CAPTURE_VICTIM_SCALE, LMR_CORRECTION_DIVISOR, LMR_CUTNODE_BONUS, LMR_CUTOFF_CNT_BASE,
    LMR_CUTOFF_CNT_EXTRA, LMR_DIVISOR_DEPTH_STEP, LMR_DIVISOR_MIN_DEPTH, LMR_D_MAX_EXTRA, LMR_GOOD_CAPTURE_RELIEF, LMR_HISTORY_SCALE, LMR_KILLER_COUNTER_RELIEF, LMR_MIN_DEPTH, LMR_MIN_QUIET_MOVE_INDEX, LMR_MOVECOUNT_FACTOR, LMR_NOT_IMP_NUM, LMR_NO_TTMOVE_BONUS,
    LMR_RESEARCH_DEEPER_MARGIN, LMR_RESEARCH_SHALLOWER_MARGIN, LMR_STAT_SCORE_DIV, LMR_TABLE_SCALE_PERCENT, LMR_TTCAPTURE_BONUS, LMR_TTPV_DECREASE_BASE, LMR_TTPV_INCREASE, LMR_TTPV_PV_BONUS, LMR_TT_DEPTH_GE, LMR_TT_DEPTH_GE_CUT, LMR_TT_SCORE_GT_ALPHA,
    LOW_PLY_HISTORY_AGE_RESET, LOW_PLY_HISTORY_MOVE_SLOTS, LOW_PLY_HISTORY_SIZE, MATE_IN_MAX_PLY, MATE_SCORE, MAX_PLY, MAX_QUIESCENCE_DEPTH, MG_MATERIAL_VALUES, MINOR_KEY_INDEX, MIN_SINGULAR_DEPTH, NMP_BASE, NMP_BETA_FLOOR, NMP_DEPTH_COEF, NMP_EVAL_MARGIN_DIV, NMP_EVAL_MARGIN_MAX, NMP_IMP_COEF,
    NMP_MIN_DEPTH, NMP_MIN_SIDE_NON_PAWNS, NMP_R_BASE, NMP_R_DIV, NMP_VERIFICATION_DEPTH, NON_PAWN_KEY_BLACK_INDEX, NON_PAWN_KEY_WHITE_INDEX, NO_MOVE, PAWN, PAWN_HISTORY_MASK, PAWN_KEY_INDEX, PINNED_UNCOMPUTED_SENTINEL, PRIOR_CAPTURE_FAIL_LOW_BONUS, PROBCUT_MARGIN,
    PROBCUT_R_IMPROVING, PROBCUT_R_NOT_IMPROVING, PROBCUT_TT_SHORTCUT_MARGIN, PRUNING_CAPTURE_SEE_MARGIN, PRUNING_CONTINUATION_THRESHOLD, PRUNING_HISTORY_THRESHOLD, PRUNING_QUIET_SEE_MARGIN, QS_FAILHIGH_SMOOTH_A, QS_FAILHIGH_SMOOTH_B,
    QS_MOVE_COUNT_LIMIT, QS_SEE_THRESHOLD, QS_SMOOTH_DIV, QS_STANDPAT_SMOOTH_A, QS_STANDPAT_SMOOTH_B, QUEEN, RAZORING_COEFF, RAZORING_MAX_DEPTH, RFP_BASE_MULT, RFP_MAX_DEPTH, RFP_NO_TT_PENALTY, RFP_SCORE_BETA_WEIGHT, ROOK, SCORE_MAX, SCORE_MIN, SCORE_TT_MOVE,
    SINGULAR_DOUBLE_EXT_MIN_DEPTH, SINGULAR_DOUBLE_EXT_MULTIPLIER, SINGULAR_MARGIN_BASE, SINGULAR_MARGIN_DIV, SINGULAR_TTPV_BONUS, SINGULAR_TT_DEPTH_SLACK, STAGE_BAD_CAPTURES, STAGE_BAD_QUIETS, STAGE_DONE, STAGE_GEN_CAPTURES, STAGE_GEN_QUIETS, STAGE_GOOD_CAPTURES,
    STAGE_GOOD_QUIETS, STAGE_TT_MOVE, STEP15_TTPV_REDUCTION, STOP_CHECK_MASK, TT_CONSISTENCY_MIN_DEPTH, TT_CUTOFF_HALFMOVE_MAX, TT_CUT_PRIOR_QUIET_MALUS, TT_CUT_PRIOR_QUIET_MAX_MC, TT_DEEP_VERIFY_DEPTH, TT_PENALIZE_MIN_DEPTH,
    TUNE_BAD_CAP_BONUS, TUNE_CAP_SEE_HIST_NUM, TUNE_CONT_PRUNE_THR, TUNE_DELTA_MARGIN, TUNE_FP_BASE, TUNE_FP_MULT, TUNE_GOOD_CAP_RELIEF, TUNE_HIST_BONUS_CAP, TUNE_HIST_BONUS_SCALE, TUNE_HIST_MALUS_CAP, TUNE_HIST_MALUS_DECAY, TUNE_HIST_MALUS_SCALE,
    TUNE_HIST_PRUNE_THR, TUNE_KILLER_RELIEF, TUNE_LMP_SCALE, TUNE_LMR_BASE_OFFSET, TUNE_LMR_CUTNODE, TUNE_LMR_DIV_STEP, TUNE_LMR_HIST_SCALE, TUNE_LMR_MC_FACTOR, TUNE_LMR_NOT_IMP, TUNE_LMR_NO_TTMOVE, TUNE_LMR_TABLE_SCALE, TUNE_LMR_TTCAP,
    TUNE_LMR_TTPV_DEC_BASE, TUNE_LMR_TTPV_PV_BONUS, TUNE_NMP_BASE, TUNE_NMP_DEPTH_COEF, TUNE_NMP_EVAL_DIV, TUNE_NMP_IMP_COEF, TUNE_NMP_R_BASE, TUNE_NMP_R_DIV, TUNE_NMP_VERIFY_DEPTH, TUNE_PROBCUT_MARGIN, TUNE_QS_SEE, TUNE_RAZOR_COEFF,
    TUNE_RFP_BLEND_BETA, TUNE_RFP_MAX_DEPTH, TUNE_RFP_MULT, TUNE_RFP_NO_TT_PENALTY, TUNE_SEE_CAP_MARGIN, TUNE_SEE_QUIET_MARGIN, TUNE_SINGULAR_MARGIN_BASE, TUNE_SINGULAR_TTPV_BONUS, TUNE_STEP15_TTPV_RED,
    VALUE_KNOWN_WIN, WHITE,
)
from chess_engine.classical.debug_utils import log_info
from chess_engine.classical.engine_types import (
    FN_EVAL, FN_LMR, FN_NEXT_MOVE, FN_NMP, FN_POST_HEUR, FN_PROBCUT, FN_PROBCUT_PREP, FN_PRUNE_CAP, FN_PRUNE_QUIET, FN_QS, FN_SCORE_QUIETS, FN_SEARCH, FN_SINGULAR, FN_TT_FH, FN_TT_VERIFY,
    RP_BAD_CAPS, RP_BFLY, RP_CAP_HIST, RP_CA_TRIED, RP_CCORR, RP_CM_TRIED, RP_CONT_HIST, RP_COUNTER, RP_CT_TRIED, RP_CV_TRIED,
    RP_EVAL_SCRATCH, RP_GHIST_COUNT, RP_HIST, RP_KILLER, RP_LIPV, RP_LIPV_LEN, RP_LPH, RP_MCORR, RP_MOVES, RP_NMP_MIN_PLY, RP_NODE_STATE, RP_NODES_ARR,
    RP_NODES_SEARCHED, RP_NPCORR_B, RP_NPCORR_W, RP_PAWN_HIST, RP_PAWN_DIRTY, RP_PAWN_BG, PAWN_HIST_UNINIT, RP_PCORR, RP_PV, RP_QM_TRIED, RP_QP_TRIED, RP_SCORES,
    RP_STOP, RP_TT, RP_TT_GEN, RP_TT_LEN, RP_UNDO, ROOT_EXCL_COUNT_IDX, ROOT_EXCL_MOVES_BYTE_OFF, SearchContext, _ctx_ss, _ctx_tune, _fn_addr, _gs, _ob, _pb, _ptrs, array_data_ptr,
    RP_NNUE_ACTIVE, RP_NNUE_FLAGS, RP_NNUE_HL, RP_NNUE_KB, RP_NNUE_KBMAP, RP_NNUE_L0B, RP_NNUE_L0W, RP_NNUE_L1B, RP_NNUE_L1W, RP_NNUE_OB, RP_NNUE_QA, RP_NNUE_QB, RP_NNUE_SCALE,
    _remember_ctx_net, get_context_network,
    as_ctx_ptr, carray_from_addr, compile_explicit, create_smp_helper_context, game_state_signature, int_to_ptr,
    make_indirect_caller, make_direct_sym_caller, njit_sig, occupancy_bbs_signature, piece_bbs_signature, search_context_type,
    _call_penalize_tt_sym, _call_store_tt_sym, _ld_lmp_cnt, _ld_mg_mat,
)
from chess_engine.classical.evaluation import _call_eval_pos, _call_eval_pos_sym, _evaluate_position_jit, _evaluate_position_raw
from chess_engine.nnue.evaluation import _call_eval_nnue_sym
from chess_engine.nnue.nnue_net import _call_init_root_sym, nnue_init_root_raw, nnue_record_move_dirty_raw, nnue_record_null_dirty_raw
from chess_engine.classical.material import _trunc_div_pow2
from chess_engine.classical.move import (PROMO_KNIGHT, SPECIAL_MOVE_FLAG_CASTLING, SPECIAL_MOVE_FLAG_EN_PASSANT, SPECIAL_MOVE_FLAG_NORMAL, SPECIAL_MOVE_FLAG_PROMOTION, get_from_square, get_promotion_piece, get_special_move_flag, get_to_square, move_to_uci)
from chess_engine.classical.move_generator import (
    KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKS, RANK_2, RANK_7, _is_in_check_raw, generate_evasion_captures_raw, generate_evasion_quiets_raw,
    generate_evasions_raw, generate_legal_moves, generate_pseudo_legal_captures_raw, generate_pseudo_legal_quiets_raw,
    get_bishop_attacks, get_blockers_for_king_ptr, get_pinned_pieces_ptr, get_rook_attacks, has_sufficient_material_raw,
    is_move_pseudo_legal_raw, is_square_attacked_with_occ_raw,
    _call_gen_caps_sym, _call_gen_evasion_caps_sym, _call_gen_evasion_quiets_sym, _call_gen_evasions_sym,
    _call_gen_quiets_sym, _call_get_blockers_sym, _call_get_pinned_sym, _call_is_pseudo_legal_sym,
    _call_is_sq_attacked_occ_sym, _ld_king_att, _ld_knight_att, _ld_pawn_att,
)
from chess_engine.classical.search_heuristics import (
    _apply_gravity, _cont_idx, _has_upcoming_repetition_raw, _is_repetition_raw, _pawn_hist_idx, _score_quiets_raw,
    capture_victim_index, compute_lmr_reduction_1024, get_lmr_stat_score_raw, partial_insertion_sort_moves_raw,
    score_captures_lazy_raw, score_captures_with_tt_lazy_raw, score_qs_captures_only_raw, trunc_div,
    read_pawn_history_raw, update_continuation_histories_all_raw, update_low_ply_history, update_pawn_history_raw, update_quiet_stats_on_tt_hit_raw,
    _call_has_up_rep_sym, _call_is_rep_sym, _call_score_quiets_sym,
)
from chess_engine.classical.see import SEE_PIECE_VALUES, _see_ge_ptr, _ld_see_val
from chess_engine.classical.transposition_table import (TT_FLAG_ALPHA, TT_FLAG_BETA, TT_FLAG_EXACT, TT_FLAG_NONE, hashfull, penalize_tt_raw, prefetch_tt_raw, probe_tt_best_move, probe_tt_snapshot_raw, store_tt_raw)
from chess_engine.classical.zobrist import get_tt_key

quiescence_search_return_type = numba.types.Tuple([numba.int32, numba.uint64])


@numba.njit(cache=True, inline='always')
def is_win(v): return v >= VALUE_KNOWN_WIN


@numba.njit(cache=True, inline='always')
def is_loss(v): return v <= -VALUE_KNOWN_WIN


@numba.njit(cache=True, inline='always')
def is_decisive(v): return abs(v) >= MATE_IN_MAX_PLY


@numba.njit(numba.boolean(numba.int32, numba.int32, numba.int32), cache=True, inline='always')
def _is_stalemate_last_piece_sac(alpha, side_non_pawn_count, piece_type):
    if alpha >= 0 or side_non_pawn_count != 1 or piece_type < 0: return False
    pt = piece_type - 6 if piece_type >= 6 else piece_type
    return KNIGHT <= pt <= QUEEN


_APPLY_CORR_ARGS = (numba.int64, numba.int64, numba.int32, numba.int32)
_call_apply_corr_sym = make_direct_sym_caller("chess_fn_apply_corr", numba.int32, _APPLY_CORR_ARGS)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def apply_correction_history_score(game_state, search_context, raw_static_eval, ply):
    """Compatibility wrapper forwarding arrays & SearchContext/ptr to zero-NRT _apply_correction_history_raw."""
    return _call_apply_corr_sym(array_data_ptr(game_state), as_ctx_ptr(search_context), np.int32(raw_static_eval), np.int32(ply))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _apply_corr_inline_raw(gs_ptr, ctx_ptr, raw_static_eval, ply):
    """Inline static-eval correction history adjustment (pawn, minor, non-pawn, cont)."""
    game_state, ptrs = int_to_ptr(gs_ptr, np.uint64), _ptrs(ctx_ptr)
    pawn_key, minor_key = game_state[PAWN_KEY_INDEX], game_state[MINOR_KEY_INDEX]
    np_key = game_state[NON_PAWN_KEY_WHITE_INDEX] if game_state[0] == WHITE else game_state[NON_PAWN_KEY_BLACK_INDEX]
    side = game_state[0]
    color_offset = np.uint64(side) << np.uint64(CORRECTION_COLOR_SHIFT)
    pawn_corr = int_to_ptr(ptrs[RP_PCORR], np.int16)[(pawn_key & np.uint64(CORRECTION_COLOR_MASK)) | color_offset]
    minor_corr = int_to_ptr(ptrs[RP_MCORR], np.int16)[(minor_key & np.uint64(CORRECTION_COLOR_MASK)) | color_offset]
    np_idx = np_key & CORRECTION_HISTORY_MASK
    if side == WHITE:
        np_corr = int_to_ptr(ptrs[RP_NPCORR_W], np.int16)[np_idx]
    else:
        np_corr = int_to_ptr(ptrs[RP_NPCORR_B], np.int16)[np_idx]
    correction_sum = (pawn_corr * CORRECTION_HISTORY_PAWN_WEIGHT + minor_corr * CORRECTION_HISTORY_MINOR_WEIGHT + np_corr * CORRECTION_HISTORY_NON_PAWN_WEIGHT)
    ss = _ctx_ss(ptrs)
    cntcv = CORRECTION_HISTORY_CNTCV_FALLBACK
    if ply > 0:
        m_prev, pc_prev = ss[ply - 1]['move'], ss[ply - 1]['piece']
        if m_prev != NO_MOVE and pc_prev != -1:
            p_prev = (np.int64(pc_prev) << 6) | np.int64(get_to_square(m_prev))
            cch_p = int_to_ptr(ptrs[RP_CCORR], np.int16)
            val_2 = val_4 = 0
            if ply >= 2:
                m_2, pc_2 = ss[ply - 2]['move'], ss[ply - 2]['piece']
                if m_2 != NO_MOVE and pc_2 != -1:
                    val_2 = cch_p[((np.int64(pc_2) << 6) | np.int64(get_to_square(m_2))) * np.int64(768) + p_prev]
            if ply >= 4:
                m_4, pc_4 = ss[ply - 4]['move'], ss[ply - 4]['piece']
                if m_4 != NO_MOVE and pc_4 != -1:
                    val_4 = cch_p[((np.int64(pc_4) << 6) | np.int64(get_to_square(m_4))) * np.int64(768) + p_prev]
            cntcv = CORRECTION_CNTCV_WEIGHT * (val_2 + val_4)
    correction_sum += cntcv
    if is_win(raw_static_eval) or is_loss(raw_static_eval) or is_decisive(raw_static_eval): return np.int32(raw_static_eval)
    corrected = np.int32(raw_static_eval) + np.int32(trunc_div(correction_sum, CORRECTION_HISTORY_DIVISOR))
    if corrected >= VALUE_KNOWN_WIN:
        corrected = VALUE_KNOWN_WIN - 1
    elif corrected <= -VALUE_KNOWN_WIN:
        corrected = -VALUE_KNOWN_WIN + 1
    return np.int32(min(max(corrected, SCORE_MIN), SCORE_MAX))


@njit_sig(numba.int32(*_APPLY_CORR_ARGS), fn_sym="chess_fn_apply_corr", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _apply_correction_history_raw(gs_ptr, ctx_ptr, raw_static_eval, ply):
    return _apply_corr_inline_raw(gs_ptr, ctx_ptr, raw_static_eval, ply)


full_static_eval_return_type = numba.types.Tuple((numba.int32, numba.int32, numba.boolean, numba.uint64, numba.uint64))


@numba.njit(cache=True, inline='always')
def _eval_for_search_raw(pb_ptr, ob_ptr, gs_ptr, ply, lazy, ctx_ptr):
    """Dispatch static evaluation to SCReLU NNUE when RP_NNUE_ACTIVE != 0, else Classical HCE."""
    if _ptrs(ctx_ptr)[RP_NNUE_ACTIVE] != 0:
        return _call_eval_nnue_sym(pb_ptr, ob_ptr, gs_ptr, np.int32(ply), ctx_ptr)
    return _call_eval_pos_sym(pb_ptr, ob_ptr, gs_ptr, lazy, ctx_ptr)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def compute_full_corrected_static_eval(piece_bbs, occupancy_bbs, game_state, search_context, ply):
    """Evaluate position statically with correction history and return improving/pin metadata."""
    pb_ptr, ob_ptr, gs_ptr, ctx_ptr = array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), as_ctx_ptr(search_context)
    raw_eval, pinned_white, pinned_black = _eval_for_search_raw(pb_ptr, ob_ptr, gs_ptr, np.int32(ply), False, ctx_ptr)
    if pinned_white == PINNED_UNCOMPUTED_SENTINEL:
        pinned_white, pinned_black = _call_get_pinned_sym(pb_ptr, ob_ptr, WHITE), _call_get_pinned_sym(pb_ptr, ob_ptr, BLACK)
    ss = _ctx_ss(_ptrs(ctx_ptr))
    corrected_eval = _call_apply_corr_sym(gs_ptr, ctx_ptr, np.int32(raw_eval), np.int32(ply))
    ss[ply]['static_eval'] = corrected_eval
    improving = False
    if ply >= 2:
        ref_eval = ss[ply - 2]['static_eval']
        if ref_eval == -INFINITY and ply >= 4:
            ref_eval = ss[ply - 4]['static_eval']
        if ref_eval != -INFINITY and corrected_eval > ref_eval:
            improving = True
    return raw_eval, corrected_eval, improving, pinned_white, pinned_black


@intrinsic
def _ul_bool(typingctx, val_t):
    return _nb_types.boolean(_nb_types.boolean), (lambda ctx, b, s, args: args[0])


@intrinsic
def _ul_i32(typingctx, val_t):
    return _nb_types.int32(_nb_types.int64), (lambda ctx, b, s, args: b.trunc(args[0], ctx.get_data_type(_nb_types.int32)))


@intrinsic
def _ul_u16(typingctx, val_t):
    return _nb_types.uint16(_nb_types.int64), (lambda ctx, b, s, args: b.trunc(args[0], ctx.get_data_type(_nb_types.uint16)))


@numba.njit(numba.boolean(), cache=True, inline='always')
def _b_false(): return _ul_bool(False)


@numba.njit(numba.boolean(), cache=True, inline='always')
def _b_true(): return _ul_bool(True)


@numba.njit(numba.int32(numba.int64), cache=True, inline='always')
def _i32(x): return _ul_i32(x)


@numba.njit(numba.uint16(numba.int64), cache=True, inline='always')
def _u16(x): return _ul_u16(x)


# Per-ply RP_NODE_STATE (256 B/ply, 32x uint64) layout shared across out-of-line helpers:
#   ns[0..1]   : pinned_white, pinned_black
#   ns[2..3]   : pawn_key_idx, main_evasion_targets
#   ns[4..10]  : their_king_bb, blockers_for_their_king, check_sq_{pawn,knight,bishop,rook,queen}
#   ns[11]     : tt_key
#   ns[12]     : tt_move | excluded_move<<16 | killer_1<<32 | killer_2<<48
#   ns[13]     : counter_move | side<<16 | their_king_sq<<24 | checker_cnt<<32 | flags<<48
#   ns[14..20] : packed int32 pairs (tt_score|tt_depth, tt_flag|hmc, static|raw_static,
#                tt_refined|dissonance, npm_cnt|depth, orig_alpha|alpha, beta|0)
#   ns[21..24] : preloop early-exit payload (score|best_move<<32, add_n, add_qn, add_th)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _fast_is_repetition_raw(zobrist_key, halfmove_clock, ply, ctx_ptr):
    """L1-resident contiguous ply_hashes fast repetition filter; falls back to _is_repetition_raw."""
    ptrs = _ptrs(ctx_ptr)
    ply_hashes = int_to_ptr(ptrs[RP_EVAL_SCRATCH], np.uint64)
    min_ply = ply - halfmove_clock
    if min_ply < 0:
        min_ply = 0
    i = ply - 2
    while i >= min_ply:
        if ply_hashes[i] == zobrist_key:
            return _call_is_rep_sym(zobrist_key, np.int32(halfmove_clock), np.int32(ply), ctx_ptr)
        i -= 2
    if halfmove_clock > ply and ptrs[RP_GHIST_COUNT] > 0:
        return _call_is_rep_sym(zobrist_key, np.int32(halfmove_clock), np.int32(ply), ctx_ptr)
    return False


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _qsearch_ordinary_move_gives_check_ptr(pb_ptr, move, side_to_move, their_king_bb, check_sq_pawn, check_sq_knight, check_sq_bishop, check_sq_rook, check_sq_queen, blockers_for_their_king, moved_piece=-1):
    from_sq, to_sq = get_from_square(move), get_to_square(move)
    if moved_piece < 0:
        moved_piece = find_piece_type_on_square_side(_pb(pb_ptr), from_sq, side_to_move)
    if moved_piece < 0: return False
    to_bb, base_piece = (np.uint64(1) << np.uint64(to_sq)), (moved_piece - 6 if moved_piece >= 6 else moved_piece)
    if ((base_piece == PAWN and (check_sq_pawn & to_bb)) or (base_piece == KNIGHT and (check_sq_knight & to_bb))
            or (base_piece == BISHOP and (check_sq_bishop & to_bb)) or (base_piece == ROOK and (check_sq_rook & to_bb))
            or (base_piece == QUEEN and (check_sq_queen & to_bb))):
        return True
    if (blockers_for_their_king & (np.uint64(1) << np.uint64(from_sq))) and not (_ld_line_bb(from_sq, to_sq) & their_king_bb): return True
    return False


_QS_STALEMATE_ARGS = (numba.int64, numba.int64, numba.uint64)
_call_qs_stalemate_sym = make_direct_sym_caller("chess_fn_qs_stalemate", numba.boolean, _QS_STALEMATE_ARGS)


@njit_sig(numba.boolean(*_QS_STALEMATE_ARGS), fn_sym="chess_fn_qs_stalemate", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _is_qs_stalemate_raw(pb_ptr, ob_ptr, side_to_move):
    piece_bbs, occupancy_bbs = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64)
    off = 0 if side_to_move == WHITE else 6
    if (piece_bbs[off + KNIGHT] | piece_bbs[off + BISHOP] | piece_bbs[off + ROOK] | piece_bbs[off + QUEEN]) != np.uint64(0): return False
    all_occ, pawns = occupancy_bbs[2], piece_bbs[off + PAWN]
    pushed = (pawns << np.uint64(8)) if side_to_move == WHITE else (pawns >> np.uint64(8))
    if (pushed & ~all_occ) != np.uint64(0): return False
    king_bb = piece_bbs[off + KING]
    if king_bb == np.uint64(0): return False
    king_sq, opp_side, occ_no_k = get_lsb_index(king_bb), np.int64(1 - side_to_move), all_occ ^ king_bb
    king_targets = _ld_king_att(king_sq) & ~all_occ
    while king_targets != np.uint64(0):
        sq = get_lsb_index(king_targets)
        if not _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(sq), occ_no_k, opp_side): return False
        king_targets &= king_targets - np.uint64(1)
    return True


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _is_qs_stalemate_jit(piece_bbs, occupancy_bbs, side_to_move):
    return _call_qs_stalemate_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), np.uint64(side_to_move))


@numba.njit(cache=True, inline='always')
def _value_from_tt(raw_score, ply, halfmove_clock):
    score = np.int32(min(max(np.int32(raw_score), np.int32(-MATE_SCORE)), np.int32(MATE_SCORE)))
    if score > MATE_IN_MAX_PLY:
        return np.int32(VALUE_KNOWN_WIN) if (MATE_SCORE - score) > (FIFTY_MOVE_RULE_LIMIT - halfmove_clock) else np.int32(score - ply)
    if score < -MATE_IN_MAX_PLY:
        return np.int32(-VALUE_KNOWN_WIN) if (MATE_SCORE + score) > (FIFTY_MOVE_RULE_LIMIT - halfmove_clock) else np.int32(score + ply)
    return score


@numba.njit(cache=True, inline='always')
def _score_to_tt(score, ply):
    if score > MATE_IN_MAX_PLY: return np.int32(score + ply)
    if score < -MATE_IN_MAX_PLY: return np.int32(score - ply)
    return np.int32(score)


_EVASION_INFO_RET = numba.types.Tuple([numba.int32, numba.uint64])
_EVASION_INFO_ARGS = (numba.int64, numba.uint64, numba.int64, numba.int64)
_call_evasion_info_sym = make_direct_sym_caller("chess_fn_evasion_info", _EVASION_INFO_RET, _EVASION_INFO_ARGS)


@njit_sig(_EVASION_INFO_RET(*_EVASION_INFO_ARGS), fn_sym="chess_fn_evasion_info", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _compute_in_check_evasion_info(pb_ptr, all_occ_s, our_king_sq_s, opponent_side_s):
    piece_bbs = int_to_ptr(pb_ptr, np.uint64)
    main_evasion_targets_s = np.uint64(0)
    opponent_offset_s = 6 if opponent_side_s == BLACK else 0
    main_checkers_s = ((piece_bbs[opponent_offset_s + PAWN] & _ld_pawn_att(opponent_side_s, our_king_sq_s)) | (piece_bbs[opponent_offset_s + KNIGHT] & _ld_knight_att(our_king_sq_s)) | (piece_bbs[opponent_offset_s + KING] & _ld_king_att(our_king_sq_s)))
    diag_checkers_s = piece_bbs[opponent_offset_s + BISHOP] | piece_bbs[opponent_offset_s + QUEEN]
    if diag_checkers_s & _ld_bishop_ray(our_king_sq_s):
        main_checkers_s |= get_bishop_attacks(our_king_sq_s, all_occ_s) & diag_checkers_s
    orth_checkers_s = piece_bbs[opponent_offset_s + ROOK] | piece_bbs[opponent_offset_s + QUEEN]
    if orth_checkers_s & _ld_rook_ray(our_king_sq_s):
        main_checkers_s |= get_rook_attacks(our_king_sq_s, all_occ_s) & orth_checkers_s
    main_checker_count_s = np.int32(count_bits(main_checkers_s))
    if main_checker_count_s == 1:
        main_checker_sq_s = get_lsb_index(main_checkers_s)
        # SQUARES_BETWEEN[our_king_sq_s, main_checker_sq_s]
        main_evasion_targets_s = main_checkers_s | _ld_sq_between(our_king_sq_s, main_checker_sq_s)
    return main_checker_count_s, main_evasion_targets_s


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _ensure_pinned_us_ptr(pb_ptr, ob_ptr, side, pinned_white, pinned_black, ready):
    if not ready:
        if side == WHITE:
            pinned_white = _call_get_pinned_sym(pb_ptr, ob_ptr, WHITE)
        else:
            pinned_black = _call_get_pinned_sym(pb_ptr, ob_ptr, BLACK)
        ready = True
    return pinned_white, pinned_black, (pinned_white if side == WHITE else pinned_black), ready


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _copy_pv_row_raw(pv_ptr, row, move):
    pv_p = int_to_ptr(pv_ptr, np.uint16)
    r_off = row * MAX_PLY
    pv_p[r_off + row] = move
    i = row + 1
    j = row + 1
    n_off = (row + 1) * MAX_PLY
    while j < MAX_PLY and pv_p[n_off + j] != NO_MOVE:
        pv_p[r_off + i] = pv_p[n_off + j]
        i += 1
        j += 1
    if i < MAX_PLY:
        pv_p[r_off + i] = NO_MOVE


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _qs_see_ge_fast_raw(pb_ptr, ob_ptr, qs_side, qs_from_sq, qs_to_sq, move, thr, allow_fast_path, qs_att_type, qs_vic_type, pinned_white, pinned_black, pinned_us_ready, pinned_them_ready):
    if allow_fast_path and 8 <= qs_to_sq < 56 and qs_vic_type != -1 and qs_att_type >= 0:
        vic_rel = PAWN if qs_vic_type == -2 else (qs_vic_type - 6 if qs_vic_type >= 6 else qs_vic_type)
        v_see, a_see = _ld_see_val(vic_rel), _ld_see_val(qs_att_type - 6 if qs_att_type >= 6 else qs_att_type)
        if v_see < thr: return False, pinned_white, pinned_black, pinned_us_ready, pinned_them_ready
        if v_see - a_see >= thr: return True, pinned_white, pinned_black, pinned_us_ready, pinned_them_ready
    if not pinned_us_ready:
        if qs_side == WHITE:
            pinned_white = _call_get_pinned_sym(pb_ptr, ob_ptr, WHITE)
        else:
            pinned_black = _call_get_pinned_sym(pb_ptr, ob_ptr, BLACK)
        pinned_us_ready = True
    if not pinned_them_ready:
        if qs_side == WHITE:
            pinned_black = _call_get_pinned_sym(pb_ptr, ob_ptr, BLACK)
        else:
            pinned_white = _call_get_pinned_sym(pb_ptr, ob_ptr, WHITE)
        pinned_them_ready = True
    ok = _see_ge_ptr(pb_ptr, ob_ptr, int(qs_side), int(qs_from_sq), int(qs_to_sq), int(_i32(thr)), pinned_white, pinned_black, int(_i32(qs_att_type)), int(_i32(qs_vic_type)), int(_i32(get_promotion_piece(move) + 1)))
    return ok, pinned_white, pinned_black, pinned_us_ready, pinned_them_ready


_NS_STRIDE_BYTES = np.int64(256)
_NSF_IN_CHECK = np.uint64(1)
_NSF_IS_PV = np.uint64(2)
_NSF_CUT_NODE = np.uint64(4)
_NSF_TT_HIT = np.uint64(8)
_NSF_TT_PV = np.uint64(16)
_NSF_TT_CAPTURE = np.uint64(32)
_NSF_IMPROVING = np.uint64(64)
_NSF_STATIC_FULL = np.uint64(128)
_NSF_EXCLUSION = np.uint64(256)
_NSF_THEIR_PIN_READY = np.uint64(512)
_NSF_THEIR_CHECK_READY = np.uint64(1024)


@numba.njit(cache=True, inline='always')
def _ns_ptr(ptrs, ply):
    """Return uint64 pointer to the per-ply RP_NODE_STATE slot frame (32 u64 words)."""
    return int_to_ptr(ptrs[RP_NODE_STATE] + np.int64(ply) * _NS_STRIDE_BYTES, np.uint64)


@numba.njit(cache=True, inline='always')
def _pack_i32(lo, hi):
    """Pack two signed int32 scalars into one uint64 word."""
    return np.uint64(np.uint32(lo)) | (np.uint64(np.uint32(hi)) << np.uint64(32))


@numba.njit(cache=True, inline='always')
def _unpack_lo_i32(w):
    return np.int32(np.uint32(w))


@numba.njit(cache=True, inline='always')
def _unpack_hi_i32(w):
    return np.int32(np.uint32(w >> np.uint64(32)))


@numba.njit(cache=True, inline='always')
def _preloop_ret(ns, score, move, add_n, add_qn, add_th):
    """Store early-exit payload in ns[21..24] and signal immediate return to _search_raw."""
    ns[21] = _pack_i32(score, np.uint16(move))
    ns[22] = add_n
    ns[23] = add_qn
    ns[24] = add_th
    return np.int32(1)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _ensure_their_pin_ns(pb_ptr, ob_ptr, side_to_move_s, ns):
    """Compute and cache opponent pinned bitboard into ns if not yet computed at this ply."""
    if (ns[13] & (_NSF_THEIR_PIN_READY << np.uint64(48))) == np.uint64(0):
        if side_to_move_s == WHITE:
            ns[1] = _call_get_pinned_sym(pb_ptr, ob_ptr, BLACK)
        else:
            ns[0] = _call_get_pinned_sym(pb_ptr, ob_ptr, WHITE)
        ns[13] |= (_NSF_THEIR_PIN_READY << np.uint64(48))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _ensure_their_check_ns(pb_ptr, ob_ptr, side_to_move_s, opponent_side_s, all_occ_s, ns):
    """Compute and cache opponent check squares + blockers into ns if not yet ready."""
    if (ns[13] & (_NSF_THEIR_CHECK_READY << np.uint64(48))) == np.uint64(0):
        tk_bb, tk_sq, cs_p, cs_n, cs_b, cs_r, cs_q, blk = _call_opp_check_info_sym(
            pb_ptr, ob_ptr, np.int32(side_to_move_s), np.int32(opponent_side_s), np.uint64(all_occ_s)
        )
        ns[4], ns[5] = tk_bb, blk
        ns[6], ns[7], ns[8], ns[9], ns[10] = cs_p, cs_n, cs_b, cs_r, cs_q
        ns[13] = (ns[13] & ~np.uint64(0xFF000000)) | (np.uint64(np.uint8(tk_sq)) << np.uint64(24)) | (_NSF_THEIR_CHECK_READY << np.uint64(48))


_QS_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int32, numba.int32, numba.int32, numba.int64, numba.int32, numba.boolean)
_call_qs = make_indirect_caller(quiescence_search_return_type, _QS_ARG_TYS)
_call_qs_sym = make_direct_sym_caller("chess_fn_qs_raw", quiescence_search_return_type, _QS_ARG_TYS)

_QS_INCHECK_ARG_TYS = (
    numba.int64, numba.int64, numba.int64, numba.int32, numba.int32, numba.int32,
    numba.int64, numba.int32, numba.boolean, numba.uint64, numba.uint8, numba.boolean, numba.uint16,
)
_call_qs_incheck_sym = make_direct_sym_caller("chess_fn_qs_incheck", quiescence_search_return_type, _QS_INCHECK_ARG_TYS)


@njit_sig(quiescence_search_return_type(*_QS_INCHECK_ARG_TYS), fn_sym="chess_fn_qs_incheck", defer=True, cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _qs_in_check_raw(pb_ptr, ob_ptr, gs_ptr, alpha, beta, ply, search_context, q_ply, is_pv, tt_key, qs_tt_flag, qs_tt_is_pv, qs_tt_best_move):
    """Out-of-line in-check QSearch evasion handler splitting cold evasion logic out of main QS."""
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    ptrs = _ptrs(search_context)
    stop_ptr, ss_qs = int_to_ptr(ptrs[RP_STOP], np.uint8), _ctx_ss(ptrs)
    q_nodes, best_move, best_eval = np.uint64(1), NO_MOVE, np.int32(-32767)
    if q_ply >= MAX_QUIESCENCE_DEPTH * 2:
        eval_score, _, _ = _eval_for_search_raw(pb_ptr, ob_ptr, gs_ptr, np.int32(ply), False, search_context)
        return np.int32(eval_score), q_nodes
    moves_row_ptr = ptrs[RP_MOVES] + np.int64(ply) * np.int64(512)
    scores_row_ptr = ptrs[RP_SCORES] + np.int64(ply) * np.int64(1024)
    move_count = int(_call_gen_evasions_sym(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr))
    if move_count == 0:
        return np.int32(-MATE_SCORE + ply), q_nodes
    moves_row, scores_row = int_to_ptr(moves_row_ptr, np.uint16), int_to_ptr(scores_row_ptr, np.int32)
    qs_tt_move = qs_tt_best_move if qs_tt_flag != TT_FLAG_NONE else NO_MOVE
    if move_count > 1:
        score_captures_with_tt_lazy_raw(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr, scores_row_ptr, move_count, qs_tt_move, search_context, ply)
    # Baseline qsearch legality geometry
    side_to_move_qs = game_state[0]
    opponent_side_qs = np.uint8(1 - side_to_move_qs)
    our_king_bb_qs = piece_bbs[5] if side_to_move_qs == WHITE else piece_bbs[11]
    our_king_sq_qs = get_lsb_index(our_king_bb_qs) if our_king_bb_qs else np.int8(0)
    pinned_white = pinned_black = np.uint64(0)
    pinned_us_ready = pinned_them_ready = False
    pinned_white, pinned_black, pinned_us_qs, pinned_us_ready = _ensure_pinned_us_ptr(pb_ptr, ob_ptr, side_to_move_qs, pinned_white, pinned_black, pinned_us_ready)
    qs_checker_count, qs_evasion_targets = _call_evasion_info_sym(pb_ptr, occupancy_bbs[2], np.int64(our_king_sq_qs), np.int64(opponent_side_qs))  # _compute_in_check_evasion_info()
    undo_ptr_qs, qs_legal_moves_seen = ptrs[RP_UNDO], 0
    for i in range(move_count):
        # Lazy Selection Sort: find the best remaining move
        if i + 1 < move_count and scores_row[i] < SCORE_TT_MOVE:
            best_idx, best_sc = i, scores_row[i]
            for j in range(i + 1, move_count):
                if scores_row[j] > best_sc:
                    best_sc, best_idx = scores_row[j], j
                    if best_sc >= SCORE_TT_MOVE:
                        break
            if best_idx != i:
                moves_row[i], moves_row[best_idx] = moves_row[best_idx], moves_row[i]
                scores_row[i], scores_row[best_idx] = scores_row[best_idx], scores_row[i]
        move = moves_row[i]
        qs_from_sq, qs_to_sq, qs_special_flag = get_from_square(move), get_to_square(move), get_special_move_flag(move)
        if qs_from_sq == our_king_sq_qs:
            if qs_special_flag == SPECIAL_MOVE_FLAG_CASTLING or _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(qs_to_sq), occupancy_bbs[2] ^ our_king_bb_qs, np.int64(opponent_side_qs)):
                continue
        elif qs_special_flag != SPECIAL_MOVE_FLAG_EN_PASSANT and qs_checker_count > 0:
            if qs_checker_count > 1 or not (qs_evasion_targets & (np.uint64(1) << np.uint64(qs_to_sq))):
                continue
            if (pinned_us_qs & (np.uint64(1) << np.uint64(qs_from_sq))) and not (_ld_line_bb(qs_from_sq, qs_to_sq) & our_king_bb_qs):
                continue
        else:
            # make_move_undo_raw(
            _call_make_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr_qs, np.int64(ply))
            ep_kbb = piece_bbs[5] if (1 - game_state[0]) == 0 else piece_bbs[11]
            ep_illegal = _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(get_lsb_index(ep_kbb) if ep_kbb else 0), occupancy_bbs[2], np.int64(game_state[0]))
            _call_unmake_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr_qs, np.int64(ply))
            if ep_illegal:
                continue
        qs_legal_moves_seen += 1
        qs_att_type = -1
        is_promotion = qs_special_flag == SPECIAL_MOVE_FLAG_PROMOTION
        if qs_special_flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
            qs_vic_type, is_capture = -2, True
        else:
            qs_vic_type = mb_get_ptr(gs_ptr, qs_to_sq)
            is_capture = qs_vic_type != -1
        is_capture_or_promo = is_capture or is_promotion
        if not is_loss(best_eval):
            if not is_capture_or_promo:
                continue
            if ENABLE_SEE_IN_QUIESCENCE and move != qs_tt_move:
                if qs_att_type < 0:
                    qs_att_type = mb_get_ptr(gs_ptr, qs_from_sq)
                qs_see_ok, pinned_white, pinned_black, pinned_us_ready, pinned_them_ready = _qs_see_ge_fast_raw(pb_ptr, ob_ptr, side_to_move_qs, qs_from_sq, qs_to_sq, move, _ctx_tune(ptrs)[TUNE_QS_SEE], not is_promotion, qs_att_type, qs_vic_type, pinned_white, pinned_black, pinned_us_ready, pinned_them_ready)
                pinned_us_qs = pinned_white if side_to_move_qs == WHITE else pinned_black
                if not qs_see_ok:
                    continue
        qs_moved_raw, qs_cap_raw = _call_make_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr_qs, np.int64(ply))
        if ptrs[RP_NNUE_ACTIVE] != 0:
            nnue_record_move_dirty_raw(gs_ptr, move, qs_moved_raw, qs_cap_raw, ply, search_context)
        prefetch_tt_raw(ptrs[RP_TT], ptrs[RP_TT_LEN], get_tt_key(game_state[4], int(game_state[3])))
        saved_qs_stack_move, saved_qs_stack_piece = ss_qs[ply]['move'], ss_qs[ply]['piece']
        qs_moved_piece_type = qs_moved_raw + (6 if (qs_moved_raw != -1 and side_to_move_qs == BLACK) else 0)
        ss_qs[ply]['move'], ss_qs[ply]['piece'] = move, qs_moved_piece_type
        score, child_q_nodes = _call_qs(_fn_addr(search_context, FN_QS), pb_ptr, ob_ptr, gs_ptr, _i32(-beta), _i32(-alpha), _i32(ply + 1), search_context, _i32(q_ply + 1), is_pv)
        ss_qs[ply]['move'], ss_qs[ply]['piece'] = saved_qs_stack_move, saved_qs_stack_piece
        _call_unmake_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr_qs, np.int64(ply))
        q_nodes += child_q_nodes
        if stop_ptr[0] != 0:
            return np.int32(0), q_nodes
        score = np.int32(-score)
        if score > best_eval:
            best_eval = score
            if score > alpha:
                best_move = move
                if score >= beta:
                    break
                alpha = score
    if qs_legal_moves_seen == 0:
        return np.int32(-MATE_SCORE + ply), q_nodes
    tt_score = _score_to_tt(best_eval, ply)
    tt_flag = TT_FLAG_BETA if best_eval >= beta else TT_FLAG_ALPHA
    _call_store_tt_sym(ptrs[RP_TT], ptrs[RP_TT_LEN], tt_key, 0, int(tt_score), np.int16(32767), tt_flag, np.uint16(best_move), np.uint8(ptrs[RP_TT_GEN]), bool(qs_tt_is_pv))
    return np.int32(best_eval), q_nodes


@njit_sig(quiescence_search_return_type(*_QS_ARG_TYS), fn_slot=FN_QS, fn_sym="chess_fn_qs_raw", defer=True, cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _quiescence_search_raw(pb_ptr, ob_ptr, gs_ptr, alpha, beta, ply, search_context, q_ply, is_pv):
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    ptrs = _ptrs(search_context)
    stop_ptr, nodes_arr_ptr = int_to_ptr(ptrs[RP_STOP], np.uint8), int_to_ptr(ptrs[RP_NODES_ARR], np.uint64)
    q_nodes = np.uint64(1)
    nodes_u64 = np.uint64(ptrs[RP_NODES_SEARCHED]) + np.uint64(1)
    ptrs[RP_NODES_SEARCHED] = np.int64(nodes_u64)
    best_move, stand_pat, best_eval, futility_base = NO_MOVE, np.int32(32767), np.int32(-32767), np.int32(-INFINITY)
    pinned_white = pinned_black = np.uint64(0)
    pinned_us_ready = pinned_them_ready = qs_check_info_computed = False
    their_king_bb_qs = check_sq_pawn_qs = check_sq_knight_qs = np.uint64(0)
    check_sq_bishop_qs = check_sq_rook_qs = check_sq_queen_qs = blockers_for_their_king_qs = np.uint64(0)
    ss_qs = _ctx_ss(ptrs)
    if (nodes_u64 & STOP_CHECK_MASK) == 0:
        nodes_arr_ptr[0] = nodes_u64
        node_budget = nodes_arr_ptr[1]
        if node_budget > 0 and nodes_u64 >= node_budget:
            stop_ptr[0] = np.uint8(1)
        if stop_ptr[0] != 0: return np.int32(0), q_nodes
    if ply >= MAX_PLY:
        eval_score, _, _ = _eval_for_search_raw(pb_ptr, ob_ptr, gs_ptr, np.int32(ply), False, search_context)
        return np.int32(eval_score), q_nodes
    zobrist_key = game_state[4]
    side_to_move_qs = game_state[0]
    ss_qs[ply]['ply_hash'] = zobrist_key
    int_to_ptr(ptrs[RP_EVAL_SCRATCH], np.uint64)[ply] = zobrist_key
    halfmove_clock_qs = int(game_state[3])
    if ply > 0 and halfmove_clock_qs >= 2 and _fast_is_repetition_raw(zobrist_key, np.int32(halfmove_clock_qs), np.int32(ply), search_context):
        return np.int32(0), q_nodes
    if halfmove_clock_qs >= FIFTY_MOVE_RULE_LIMIT or not has_sufficient_material_raw(pb_ptr):
        if not _is_in_check_raw(pb_ptr, ob_ptr, gs_ptr):
            return np.int32(0), q_nodes
    if (ply > 0 and alpha < 0 and halfmove_clock_qs >= 3 and _call_has_up_rep_sym(ob_ptr, side_to_move_qs, zobrist_key, np.int32(halfmove_clock_qs), np.int32(ply), search_context)):
        alpha = np.int32(0)
        if alpha >= beta: return np.int32(0), q_nodes
    tt_key = get_tt_key(zobrist_key, int(game_state[3]))
    qs_tt_flag, _qs_tt_depth, qs_tt_score_raw, qs_tt_static_eval, qs_tt_is_pv, qs_tt_best_move = probe_tt_snapshot_raw(ptrs[RP_TT], ptrs[RP_TT_LEN], tt_key)
    qs_tt_score = np.int32(0)
    if qs_tt_flag != TT_FLAG_NONE:
        qs_tt_score = _value_from_tt(qs_tt_score_raw, ply, halfmove_clock_qs)
        if not is_pv:
            if (qs_tt_flag == TT_FLAG_EXACT
                    or (qs_tt_flag == TT_FLAG_ALPHA and qs_tt_score <= alpha)
                    or (qs_tt_flag == TT_FLAG_BETA and qs_tt_score >= beta)):
                return np.int32(qs_tt_score), q_nodes
    is_currently_in_check = _is_in_check_raw(pb_ptr, ob_ptr, gs_ptr)
    if is_currently_in_check:
        ic_score, ic_nodes = _call_qs_incheck_sym(pb_ptr, ob_ptr, gs_ptr, alpha, beta, ply, search_context, q_ply, is_pv, tt_key, qs_tt_flag, bool(qs_tt_is_pv), np.uint16(qs_tt_best_move))
        return np.int32(ic_score), ic_nodes
    moves_row_ptr = ptrs[RP_MOVES] + np.int64(ply) * np.int64(512)
    scores_row_ptr = ptrs[RP_SCORES] + np.int64(ply) * np.int64(1024)
    if q_ply >= MAX_QUIESCENCE_DEPTH:
        eval_score, _, _ = _eval_for_search_raw(pb_ptr, ob_ptr, gs_ptr, np.int32(ply), False, search_context)
        return np.int32(eval_score), q_nodes
    if qs_tt_flag != TT_FLAG_NONE and qs_tt_static_eval != 32767:
        stand_pat = np.int32(qs_tt_static_eval)
    else:
        stand_pat_val, p_w, p_b = _eval_for_search_raw(pb_ptr, ob_ptr, gs_ptr, np.int32(ply), False, search_context)
        stand_pat = np.int32(stand_pat_val)
        if p_w != PINNED_UNCOMPUTED_SENTINEL:
            pinned_white, pinned_black = p_w, p_b
            pinned_us_ready = pinned_them_ready = True
    t_qs = _ctx_tune(ptrs)
    futility_base, best_eval = np.int32(stand_pat + t_qs[TUNE_DELTA_MARGIN]), stand_pat
    if qs_tt_flag != TT_FLAG_NONE and not is_win(qs_tt_score) and not is_loss(qs_tt_score):
        if (qs_tt_flag == TT_FLAG_EXACT
                or (qs_tt_flag == TT_FLAG_BETA and qs_tt_score > best_eval)
                or (qs_tt_flag == TT_FLAG_ALPHA and qs_tt_score < best_eval)):
            best_eval = qs_tt_score
    if best_eval >= beta:
        # B1: QSearch Stand-pat smoothing
        val = best_eval
        if abs(val) < MATE_IN_MAX_PLY and abs(beta) < MATE_IN_MAX_PLY:
            val = np.int32(trunc_div(QS_STANDPAT_SMOOTH_A * val + QS_STANDPAT_SMOOTH_B * beta, QS_SMOOTH_DIV))
        if qs_tt_flag == TT_FLAG_NONE:
            tt_score = _score_to_tt(val, ply)
            _call_store_tt_sym(ptrs[RP_TT], ptrs[RP_TT_LEN], tt_key, 0, int(tt_score), np.int16(stand_pat), TT_FLAG_BETA, np.uint16(NO_MOVE), np.uint8(ptrs[RP_TT_GEN]), bool(qs_tt_is_pv))
        return np.int32(val), q_nodes
    alpha = max(alpha, best_eval)
    move_count = int(_call_gen_caps_sym(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr))
    if move_count == 0:
        if _call_qs_stalemate_sym(pb_ptr, ob_ptr, side_to_move_qs):
            best_eval = np.int32(0)
        tt_score = _score_to_tt(best_eval, ply)
        _call_store_tt_sym(ptrs[RP_TT], ptrs[RP_TT_LEN], tt_key, 0, int(tt_score), np.int16(stand_pat), TT_FLAG_ALPHA, np.uint16(NO_MOVE), np.uint8(ptrs[RP_TT_GEN]), bool(qs_tt_is_pv))
        return np.int32(best_eval), q_nodes
    moves_row, scores_row = int_to_ptr(moves_row_ptr, np.uint16), int_to_ptr(scores_row_ptr, np.int32)
    qs_tt_move = qs_tt_best_move if qs_tt_flag != TT_FLAG_NONE else NO_MOVE
    if move_count > 1:
        score_qs_captures_only_raw(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr, scores_row_ptr, move_count, qs_tt_move, search_context)
    opponent_side_qs = np.uint8(1 - side_to_move_qs)
    our_king_bb_qs = piece_bbs[5] if side_to_move_qs == WHITE else piece_bbs[11]
    our_king_sq_qs = get_lsb_index(our_king_bb_qs) if our_king_bb_qs else np.int8(0)
    pinned_us_qs = pinned_white if side_to_move_qs == WHITE else pinned_black
    prev_sq = int(get_to_square(ss_qs[ply - 1]['move'])) if (ply > 0 and ss_qs[ply - 1]['move'] != NO_MOVE) else -1
    undo_ptr_qs, qs_legal_moves_seen = ptrs[RP_UNDO], 0
    for i in range(move_count):
        if i + 1 < move_count and scores_row[i] < SCORE_TT_MOVE:
            best_idx, best_sc = i, scores_row[i]
            for j in range(i + 1, move_count):
                if scores_row[j] > best_sc:
                    best_sc, best_idx = scores_row[j], j
                    if best_sc >= SCORE_TT_MOVE:
                        break
            if best_idx != i:
                moves_row[i], moves_row[best_idx] = moves_row[best_idx], moves_row[i]
                scores_row[i], scores_row[best_idx] = scores_row[best_idx], scores_row[i]
        move = moves_row[i]
        qs_from_sq, qs_to_sq, qs_special_flag = get_from_square(move), get_to_square(move), get_special_move_flag(move)
        qs_side = side_to_move_qs
        if qs_from_sq != our_king_sq_qs and qs_special_flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
            pinned_white, pinned_black, pinned_us_qs, pinned_us_ready = _ensure_pinned_us_ptr(pb_ptr, ob_ptr, side_to_move_qs, pinned_white, pinned_black, pinned_us_ready)
            if (pinned_us_qs & (np.uint64(1) << np.uint64(qs_from_sq))) and not (_ld_line_bb(qs_from_sq, qs_to_sq) & our_king_bb_qs): continue
        elif qs_from_sq == our_king_sq_qs:
            if _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(qs_to_sq), occupancy_bbs[2] ^ our_king_bb_qs, np.int64(opponent_side_qs)): continue
        else:
            ep_cap_sq = (qs_from_sq & 56) | (qs_to_sq & 7)
            occ_ep = (occupancy_bbs[2] ^ (np.uint64(1) << np.uint64(qs_from_sq)) ^ (np.uint64(1) << np.uint64(ep_cap_sq))) | (np.uint64(1) << np.uint64(qs_to_sq))
            if _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(our_king_sq_qs), occ_ep, np.int64(opponent_side_qs)): continue
        qs_legal_moves_seen += 1
        qs_att_type = -1
        is_promotion = qs_special_flag == SPECIAL_MOVE_FLAG_PROMOTION
        if qs_special_flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
            qs_vic_type, qs_vic_val, is_capture = -2, _ld_mg_mat(PAWN), True
        else:
            qs_vic_type = mb_get_ptr(gs_ptr, qs_to_sq)
            if qs_vic_type != -1:
                qs_vic_val, is_capture = _ld_mg_mat(qs_vic_type - 6 if qs_vic_type >= 6 else qs_vic_type), True
            else:
                qs_vic_val, is_capture = 0, False
        is_capture_or_promo = is_capture or is_promotion
        if not is_loss(best_eval):
            need_delta_prune, delta_failsoft_val = False, np.int32(-INFINITY)
            if ENABLE_DELTA_PRUNING and not is_loss(futility_base) and qs_to_sq != prev_sq and not is_promotion:
                if qs_legal_moves_seen > QS_MOVE_COUNT_LIMIT:
                    need_delta_prune = True
                else:
                    futility_value = np.int32(futility_base + qs_vic_val)
                    if futility_value <= alpha:
                        need_delta_prune, delta_failsoft_val = True, futility_value
                    else:
                        see_alpha_thr = np.int32(alpha - futility_base)
                        if see_alpha_thr > t_qs[TUNE_QS_SEE]:
                            if qs_att_type < 0:
                                qs_att_type = mb_get_ptr(gs_ptr, qs_from_sq)
                            delta_see_ok, pinned_white, pinned_black, pinned_us_ready, pinned_them_ready = _qs_see_ge_fast_raw(pb_ptr, ob_ptr, qs_side, qs_from_sq, qs_to_sq, move, see_alpha_thr, True, qs_att_type, qs_vic_type, pinned_white, pinned_black, pinned_us_ready, pinned_them_ready)
                            pinned_us_qs = pinned_white if side_to_move_qs == WHITE else pinned_black
                            if not delta_see_ok:
                                need_delta_prune = True
                                delta_failsoft_val = np.int32(alpha if alpha < futility_base else futility_base)
            if need_delta_prune:
                gives_check = False
                if qs_special_flag == SPECIAL_MOVE_FLAG_EN_PASSANT or qs_special_flag == SPECIAL_MOVE_FLAG_PROMOTION:
                    original_side_qs = game_state[0]
                    _call_make_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr_qs, np.int64(ply))
                    tk_bb = piece_bbs[5] if game_state[0] == WHITE else piece_bbs[11]
                    gives_check = _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(get_lsb_index(tk_bb) if tk_bb else 0), occupancy_bbs[2], np.int64(original_side_qs))
                    _call_unmake_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr_qs, np.int64(ply))
                else:
                    if not qs_check_info_computed:
                        their_king_bb_qs = piece_bbs[11] if side_to_move_qs == WHITE else piece_bbs[5]
                        tk_sq_qs = get_lsb_index(their_king_bb_qs) if their_king_bb_qs else np.int8(0)
                        all_occ_qs = occupancy_bbs[2]
                        check_sq_pawn_qs, check_sq_knight_qs = _ld_pawn_att(side_to_move_qs, tk_sq_qs), _ld_knight_att(tk_sq_qs)
                        check_sq_bishop_qs, check_sq_rook_qs = get_bishop_attacks(tk_sq_qs, all_occ_qs), get_rook_attacks(tk_sq_qs, all_occ_qs)
                        check_sq_queen_qs = check_sq_bishop_qs | check_sq_rook_qs
                        blockers_for_their_king_qs, _ = _call_get_blockers_sym(pb_ptr, ob_ptr, opponent_side_qs)
                        qs_check_info_computed = True
                    if qs_att_type < 0:
                        qs_att_type = mb_get_ptr(gs_ptr, qs_from_sq)
                    gives_check = _qsearch_ordinary_move_gives_check_ptr(pb_ptr, move, side_to_move_qs, their_king_bb_qs, check_sq_pawn_qs, check_sq_knight_qs, check_sq_bishop_qs, check_sq_rook_qs, check_sq_queen_qs, blockers_for_their_king_qs, qs_att_type)
                if not gives_check:
                    if delta_failsoft_val > best_eval:
                        best_eval = delta_failsoft_val
                    continue
            if not is_capture_or_promo: continue
            if ENABLE_SEE_IN_QUIESCENCE and move != qs_tt_move:
                if qs_att_type < 0:
                    qs_att_type = mb_get_ptr(gs_ptr, qs_from_sq)
                qs_see_ok, pinned_white, pinned_black, pinned_us_ready, pinned_them_ready = _qs_see_ge_fast_raw(pb_ptr, ob_ptr, qs_side, qs_from_sq, qs_to_sq, move, t_qs[TUNE_QS_SEE], not is_promotion, qs_att_type, qs_vic_type, pinned_white, pinned_black, pinned_us_ready, pinned_them_ready)
                pinned_us_qs = pinned_white if side_to_move_qs == WHITE else pinned_black
                if not qs_see_ok: continue
        qs_moved_raw, qs_cap_raw = _call_make_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr_qs, np.int64(ply))
        if ptrs[RP_NNUE_ACTIVE] != 0:
            nnue_record_move_dirty_raw(gs_ptr, move, qs_moved_raw, qs_cap_raw, ply, search_context)
        prefetch_tt_raw(ptrs[RP_TT], ptrs[RP_TT_LEN], get_tt_key(game_state[4], int(game_state[3])))
        saved_qs_stack_move, saved_qs_stack_piece = ss_qs[ply]['move'], ss_qs[ply]['piece']
        qs_moved_piece_type = qs_moved_raw + (6 if (qs_moved_raw != -1 and qs_side == BLACK) else 0)
        ss_qs[ply]['move'], ss_qs[ply]['piece'] = move, qs_moved_piece_type
        score, child_q_nodes = _quiescence_search_raw(pb_ptr, ob_ptr, gs_ptr, _i32(-beta), _i32(-alpha), _i32(ply + 1), search_context, _i32(q_ply + 1), is_pv)
        ss_qs[ply]['move'], ss_qs[ply]['piece'] = saved_qs_stack_move, saved_qs_stack_piece
        _call_unmake_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr_qs, np.int64(ply))
        q_nodes += child_q_nodes
        if stop_ptr[0] != 0: return np.int32(0), q_nodes
        score = np.int32(-score)
        if score > best_eval:
            best_eval = score
            if score > alpha:
                best_move = move
                if score >= beta: break
                alpha = score
    if qs_legal_moves_seen == 0:
        if _call_qs_stalemate_sym(pb_ptr, ob_ptr, game_state[0]):
            best_eval = np.int32(0)
    # C1: QSearch Move Loop fail-high smoothing
    if best_eval > beta and abs(best_eval) < MATE_IN_MAX_PLY and abs(beta) < MATE_IN_MAX_PLY:
        best_eval = np.int32(trunc_div(QS_FAILHIGH_SMOOTH_A * best_eval + QS_FAILHIGH_SMOOTH_B * beta, QS_SMOOTH_DIV))
    tt_score = _score_to_tt(best_eval, ply)
    tt_flag = TT_FLAG_BETA if best_eval >= beta else TT_FLAG_ALPHA
    tt_static_eval_to_store = np.int16(stand_pat) if stand_pat != 32767 else np.int16(32767)
    _call_store_tt_sym(ptrs[RP_TT], ptrs[RP_TT_LEN], tt_key, 0, int(tt_score), tt_static_eval_to_store, tt_flag, np.uint16(best_move), np.uint8(ptrs[RP_TT_GEN]), bool(qs_tt_is_pv))
    return np.int32(best_eval), q_nodes


if not os.environ.get("CHESS_NUMBA_DEFER_EAGER"):
    compile_explicit(_qs_in_check_raw, _quiescence_search_raw)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def quiescence_search(piece_bbs, occupancy_bbs, game_state, alpha, beta, ply, search_context, q_ply, is_pv):
    """Compatibility wrapper forwarding arrays & SearchContext to zero-NRT _quiescence_search_raw."""
    return _call_qs_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), alpha, beta, ply, as_ctx_ptr(search_context), q_ply, is_pv)


get_next_move_return_type = numba.uint16


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def get_next_move(
    piece_bbs, occupancy_bbs, game_state, search_context, ply, tt_move, excluded_move,
    killer_1, killer_2, counter_move, pinned_white, pinned_black, pawn_key_idx,
    is_in_check, in_check_checker_count, in_check_evasion_targets,
    check_sq_knight=np.uint64(0), check_sq_bishop=np.uint64(0), check_sq_rook=np.uint64(0),
    check_sq_queen=np.uint64(0), check_sq_pawn=np.uint64(0),
):
    """Compatibility wrapper populating RP_NODE_STATE and calling _get_next_move_jit."""
    ctx_ptr = as_ctx_ptr(search_context)
    ns = _ns_ptr(_ptrs(ctx_ptr), ply)
    ns[0], ns[1], ns[2], ns[3] = pinned_white, pinned_black, pawn_key_idx, in_check_evasion_targets
    ns[6], ns[7], ns[8], ns[9], ns[10] = check_sq_pawn, check_sq_knight, check_sq_bishop, check_sq_rook, check_sq_queen
    ns[12] = np.uint64(tt_move) | (np.uint64(excluded_move) << np.uint64(16)) | (np.uint64(killer_1) << np.uint64(32)) | (np.uint64(killer_2) << np.uint64(48))
    flags_u64 = _NSF_IN_CHECK if is_in_check else np.uint64(0)
    ns[13] = np.uint64(counter_move) | (np.uint64(np.uint16(in_check_checker_count)) << np.uint64(32)) | (flags_u64 << np.uint64(48))
    return _call_next_move_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), ctx_ptr, np.int32(ply))


_SCORE_QUIETS_ARG_TYS = (
    numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.int64,
    numba.uint16, numba.uint16, numba.uint16, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64,
)
_call_score_quiets_raw = make_indirect_caller(numba.void, _SCORE_QUIETS_ARG_TYS)

_NEXT_MOVE_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int64, numba.int32)
_call_next_move = make_indirect_caller(get_next_move_return_type, _NEXT_MOVE_ARG_TYS)
_call_next_move_sym = make_direct_sym_caller("chess_fn_next_move", get_next_move_return_type, _NEXT_MOVE_ARG_TYS)


@njit_sig(get_next_move_return_type(*_NEXT_MOVE_ARG_TYS), fn_slot=FN_NEXT_MOVE, fn_sym="chess_fn_next_move", defer=True, cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _get_next_move_jit(pb_ptr, ob_ptr, gs_ptr, ctx_ptr, ply):
    occupancy_bbs, game_state, ptrs = int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64), _ptrs(ctx_ptr)
    ss, ns = _ctx_ss(ptrs), _ns_ptr(ptrs, ply)
    w12, w13 = ns[12], ns[13]
    tt_move, excluded_move = np.uint16(w12), np.uint16(w12 >> np.uint64(16))
    killer_1, killer_2 = np.uint16(w12 >> np.uint64(32)), np.uint16(w12 >> np.uint64(48))
    counter_move = np.uint16(w13)
    side_to_move = np.uint64(np.uint8(w13 >> np.uint64(16)))
    in_check_checker_count = np.int32(np.uint16(w13 >> np.uint64(32)))
    is_in_check = (w13 & (_NSF_IN_CHECK << np.uint64(48))) != np.uint64(0)
    pawn_key_idx, in_check_evasion_targets = ns[2], ns[3]
    moves_row_ptr = ptrs[RP_MOVES] + np.int64(ply) * np.int64(512)
    scores_row_ptr = ptrs[RP_SCORES] + np.int64(ply) * np.int64(1024)
    moves_row, scores_row = int_to_ptr(moves_row_ptr, np.uint16), int_to_ptr(scores_row_ptr, np.int32)
    bad_caps_row = int_to_ptr(ptrs[RP_BAD_CAPS] + np.int64(ply) * np.int64(512), np.uint16)
    while ss[ply]['mp_stage'] < STAGE_DONE:
        move, mp_stage = NO_MOVE, ss[ply]['mp_stage']
        if mp_stage == STAGE_TT_MOVE:
            if tt_move != NO_MOVE and tt_move != excluded_move and _call_is_pseudo_legal_sym(pb_ptr, ob_ptr, gs_ptr, tt_move):
                move = tt_move
            ss[ply]['mp_stage'] = STAGE_GEN_CAPTURES
            if move != NO_MOVE: return move
        elif mp_stage == STAGE_GEN_CAPTURES:
            c_end = (_call_gen_evasion_caps_sym(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr, np.int64(in_check_checker_count), in_check_evasion_targets) if is_in_check else _call_gen_caps_sym(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr))
            ss[ply]['mp_captures_end'] = c_end
            if c_end == 0:
                ss[ply]['mp_current_idx'], ss[ply]['mp_stage'] = 0, STAGE_GEN_QUIETS
            else:
                score_captures_lazy_raw(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr, scores_row_ptr, 0, c_end, ctx_ptr)
                partial_insertion_sort_moves_raw(moves_row_ptr, scores_row_ptr, 0, c_end, -1000000)
                ss[ply]['mp_current_idx'], ss[ply]['mp_stage'] = 0, STAGE_GOOD_CAPTURES
        elif mp_stage == STAGE_GOOD_CAPTURES:
            captures_end, current_idx = ss[ply]['mp_captures_end'], ss[ply]['mp_current_idx']
            if current_idx < captures_end:
                candidate_move, candidate_score = moves_row[current_idx], scores_row[current_idx]
                ss[ply]['mp_current_idx'] += 1
                if candidate_move == tt_move or candidate_move == excluded_move: continue
                c_from, c_to, sp_flag = get_from_square(candidate_move), get_to_square(candidate_move), get_special_move_flag(candidate_move)
                att_type = mb_get_ptr(gs_ptr, c_from)
                vic_type = np.int8(-2) if sp_flag == SPECIAL_MOVE_FLAG_EN_PASSANT else mb_get_ptr(gs_ptr, c_to)
                see_thr = np.int32(-trunc_div(np.int32(candidate_score), CAPTURE_GOOD_SEE_DIV))
                if sp_flag != SPECIAL_MOVE_FLAG_EN_PASSANT and sp_flag != SPECIAL_MOVE_FLAG_PROMOTION and att_type != -1 and vic_type >= 0:
                    v_see = _ld_see_val(vic_type - 6 if vic_type >= 6 else vic_type)
                    a_see = _ld_see_val(att_type - 6 if att_type >= 6 else att_type)
                    if see_thr <= 0 and (v_see >= a_see or (8 <= c_to < 56 and v_see - a_see >= see_thr)):
                        is_good = True
                    elif 8 <= c_to < 56 and v_see < see_thr:
                        is_good = False
                    else:
                        _ensure_their_pin_ns(pb_ptr, ob_ptr, side_to_move, ns)
                        is_good = _see_ge_ptr(pb_ptr, ob_ptr, int(game_state[0]), int(c_from), int(c_to), int(_i32(see_thr)), ns[0], ns[1], int(_i32(att_type)), int(_i32(vic_type)), int(_i32(get_promotion_piece(candidate_move) + 1)))
                else:
                    _ensure_their_pin_ns(pb_ptr, ob_ptr, side_to_move, ns)
                    is_good = _see_ge_ptr(pb_ptr, ob_ptr, int(game_state[0]), int(c_from), int(c_to), int(_i32(see_thr)), ns[0], ns[1], int(_i32(att_type)), int(_i32(vic_type)), int(_i32(get_promotion_piece(candidate_move) + 1)))
                if is_good: return candidate_move
                bad_caps_row[ss[ply]['mp_bad_captures_count']] = candidate_move
                ss[ply]['mp_bad_captures_count'] += 1
            else:
                ss[ply]['mp_stage'] = STAGE_GEN_QUIETS
        elif mp_stage == STAGE_GEN_QUIETS:
            captures_end = ss[ply]['mp_captures_end']
            q_end = (_call_gen_evasion_quiets_sym(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr, np.int64(captures_end), np.int64(in_check_checker_count), in_check_evasion_targets) if is_in_check else _call_gen_quiets_sym(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr, np.int64(captures_end)))
            ss[ply]['mp_quiets_end'] = q_end
            if q_end <= captures_end:
                ss[ply]['mp_current_idx'], ss[ply]['mp_stage'] = captures_end, STAGE_BAD_CAPTURES
            else:
                _ensure_their_pin_ns(pb_ptr, ob_ptr, side_to_move, ns)
                _ensure_their_check_ns(pb_ptr, ob_ptr, side_to_move, np.uint8(1 - side_to_move), occupancy_bbs[2], ns)
                _call_score_quiets_sym(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr, scores_row_ptr, np.int64(captures_end), np.int64(q_end), ctx_ptr, np.int64(ply), np.uint16(killer_1), np.uint16(killer_2), np.uint16(counter_move), np.uint64(pawn_key_idx), np.uint64(ns[0]), np.uint64(ns[1]), np.uint64(ns[7]), np.uint64(ns[8]), np.uint64(ns[9]), np.uint64(ns[10]), np.uint64(ns[6]))
                partial_insertion_sort_moves_raw(moves_row_ptr, scores_row_ptr, captures_end, q_end, GOOD_QUIET_THRESHOLD)
                ss[ply]['mp_current_idx'], ss[ply]['mp_stage'] = captures_end, STAGE_GOOD_QUIETS
        elif mp_stage == STAGE_GOOD_QUIETS:
            quiets_end, current_idx = ss[ply]['mp_quiets_end'], ss[ply]['mp_current_idx']
            if current_idx < quiets_end and scores_row[current_idx] >= GOOD_QUIET_THRESHOLD:
                candidate_move = moves_row[current_idx]
                ss[ply]['mp_current_idx'] += 1
                if candidate_move != tt_move and candidate_move != excluded_move: return candidate_move
            else:
                ss[ply]['mp_stage'] = STAGE_BAD_CAPTURES
        elif mp_stage == STAGE_BAD_CAPTURES:
            if ss[ply]['mp_bad_captures_idx'] < ss[ply]['mp_bad_captures_count']:
                move = bad_caps_row[ss[ply]['mp_bad_captures_idx']]
                ss[ply]['mp_bad_captures_idx'] += 1
                return move
            ss[ply]['mp_stage'] = STAGE_BAD_QUIETS
        elif mp_stage == STAGE_BAD_QUIETS:
            quiets_end, current_idx = ss[ply]['mp_quiets_end'], ss[ply]['mp_current_idx']
            if current_idx < quiets_end:
                candidate_move = moves_row[current_idx]
                ss[ply]['mp_current_idx'] += 1
                if candidate_move != tt_move and candidate_move != excluded_move: return candidate_move
            else:
                ss[ply]['mp_stage'] = STAGE_DONE
    return NO_MOVE


_TT_FH_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int64, numba.uint16, numba.int32, numba.int32, numba.uint64)
_call_tt_fh = make_indirect_caller(numba.void, _TT_FH_ARG_TYS)
_call_tt_fh_sym = make_direct_sym_caller("chess_fn_tt_fh", numba.void, _TT_FH_ARG_TYS)


@njit_sig(numba.void(*_TT_FH_ARG_TYS), fn_slot=FN_TT_FH, fn_sym="chess_fn_tt_fh", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _update_tt_fail_high_history(pb_ptr, ob_ptr, gs_ptr, ctx_ptr, tt_move, depth, ply, pawn_key_idx):
    occupancy_bbs, game_state, ptrs = int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64), _ptrs(ctx_ptr)
    ss = _ctx_ss(ptrs)
    tt_from, tt_to, tt_flag_special = get_from_square(tt_move), get_to_square(tt_move), get_special_move_flag(tt_move)
    our_side = game_state[0]
    to_bb = np.uint64(1) << np.uint64(tt_to)
    tt_is_capture = ((occupancy_bbs[1 - our_side] & to_bb) != 0) or (tt_flag_special == SPECIAL_MOVE_FLAG_EN_PASSANT)
    if not tt_is_capture and tt_flag_special != SPECIAL_MOVE_FLAG_PROMOTION:
        pc_tt_s = int(mb_get_ptr(gs_ptr, tt_from))
        tt_off_s = 0 if our_side == WHITE else 6
        tt_aggressor = pc_tt_s if tt_off_s <= pc_tt_s < tt_off_s + 6 else -1
        if tt_aggressor != -1 and ((occupancy_bbs[our_side] & to_bb) == 0):
            t_tt = _ctx_tune(ptrs)
            update_quiet_stats_on_tt_hit_raw(ctx_ptr, tt_move, tt_aggressor, tt_to, pawn_key_idx, min(int(t_tt[TUNE_HIST_BONUS_SCALE]) * depth, int(t_tt[TUNE_HIST_BONUS_CAP])), ply)
    if ply > 0:
        tt_prev_m, tt_prev_pc = ss[ply - 1]['move'], ss[ply - 1]['piece']
        if (tt_prev_m != NO_MOVE and tt_prev_pc != -1 and ss[ply - 1]['move_count'] < TT_CUT_PRIOR_QUIET_MAX_MC
                and not ss[ply - 1]['move_is_capture'] and get_special_move_flag(tt_prev_m) != SPECIAL_MOVE_FLAG_PROMOTION):
            update_continuation_histories_all_raw(ctx_ptr, ply - 1, tt_prev_m, tt_prev_pc, -TT_CUT_PRIOR_QUIET_MALUS)


@numba.njit(cache=True, inline='always')
def _update_corr_entry(curr, bonus):
    return curr + bonus - trunc_div(curr * abs(bonus), CORRECTION_HISTORY_LIMIT)


_POST_HEUR_RET_TY = numba.types.Tuple([numba.int32, numba.boolean])
_POST_HEUR_ARG_TYS = (
    numba.int64, numba.int64, numba.int64, numba.int64, numba.int32,
    numba.uint16, numba.int32, numba.boolean, numba.int32, numba.int32,
    numba.int32, numba.int32, numba.int32, numba.int32,
)
_call_post_heur = make_indirect_caller(_POST_HEUR_RET_TY, _POST_HEUR_ARG_TYS)
_call_post_heur_sym = make_direct_sym_caller("chess_fn_post_heur", _POST_HEUR_RET_TY, _POST_HEUR_ARG_TYS)


@njit_sig(_POST_HEUR_RET_TY(*_POST_HEUR_ARG_TYS), fn_slot=FN_POST_HEUR, fn_sym="chess_fn_post_heur", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _update_post_search_heuristics(pb_ptr, ob_ptr, gs_ptr, ctx_ptr, ply, best_move, final_flag, best_is_capture, best_moved_piece, best_victim_type, quiet_moves_tried_count, capture_moves_tried_count, legal_moves_tried, max_eval):
    occupancy_bbs, game_state, ptrs = int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64), _ptrs(ctx_ptr)
    ss, ns = _ctx_ss(ptrs), _ns_ptr(ptrs, ply)
    pawn_key_idx = ns[2]
    flags = ns[13] >> np.uint64(48)
    is_currently_in_check = (flags & _NSF_IN_CHECK) != np.uint64(0)
    is_pv = (flags & _NSF_IS_PV) != np.uint64(0)
    is_exclusion_search = (flags & _NSF_EXCLUSION) != np.uint64(0)
    static_eval_is_full = (flags & _NSF_STATIC_FULL) != np.uint64(0)
    w16 = ns[16]
    static_score, raw_static_eval = _unpack_lo_i32(w16), _unpack_hi_i32(w16)
    depth = _unpack_hi_i32(ns[18])
    t = _ctx_tune(ptrs)
    h_scale, h_bcap = int(t[TUNE_HIST_BONUS_SCALE]), int(t[TUNE_HIST_BONUS_CAP])
    if final_flag != TT_FLAG_ALPHA and best_move != NO_MOVE and not is_exclusion_search:
        bonus, malus = min(h_scale * depth, h_bcap), min(h_scale * depth, int(t[TUNE_HIST_MALUS_CAP]))
        if not is_pv:
            bonus += bonus * (quiet_moves_tried_count + capture_moves_tried_count) // HISTORY_NODE_WIDTH_DIV
        # --- Refutation Penalty ---
        if ply > 0:
            parent_move, parent_aggressor = ss[ply - 1]['move'], ss[ply - 1]['piece']
            if (parent_move != NO_MOVE and parent_aggressor != -1 and not ss[ply - 1]['move_is_capture']
                    and get_special_move_flag(parent_move) != SPECIAL_MOVE_FLAG_PROMOTION
                    and ss[ply - 1]['move_count'] == 1 + (1 if ss[ply - 1]['tt_hit'] else 0)):
                update_continuation_histories_all_raw(ctx_ptr, ply - 1, parent_move, parent_aggressor, -malus)
        # --- Best Move Capture History Bonus ---
        if (best_is_capture and best_moved_piece != -1 and best_victim_type != -1) or capture_moves_tried_count > 0:
            cap_hist_p = int_to_ptr(ptrs[RP_CAP_HIST], np.int32)
            if best_is_capture and best_moved_piece != -1 and best_victim_type != -1:
                ch_i = ((np.int64(best_moved_piece) << 6) | np.int64(get_to_square(best_move))) * np.int64(6) + np.int64(capture_victim_index(best_victim_type))
                cap_hist_p[ch_i] = _apply_gravity(cap_hist_p[ch_i], bonus, HISTORY_MAX_CAPTURE)
            if capture_moves_tried_count > 0:
                cap_malus = malus * CAPTURE_MALUS_SCALE_NUM // CAPTURE_MALUS_SCALE_DEN
                cap_moves_p = int_to_ptr(ptrs[RP_CM_TRIED] + np.int64(ply) * np.int64(128), np.uint16)
                cap_agg_p = int_to_ptr(ptrs[RP_CA_TRIED] + np.int64(ply) * np.int64(64), np.int8)
                cap_vic_p = int_to_ptr(ptrs[RP_CV_TRIED] + np.int64(ply) * np.int64(64), np.int8)
                cap_to_p = int_to_ptr(ptrs[RP_CT_TRIED] + np.int64(ply) * np.int64(64), np.int8)
                for c_idx in range(capture_moves_tried_count):
                    if cap_moves_p[c_idx] != best_move:
                        ch_i = ((np.int64(cap_agg_p[c_idx]) << 6) | np.int64(cap_to_p[c_idx])) * np.int64(6) + np.int64(capture_victim_index(cap_vic_p[c_idx]))
                        cap_hist_p[ch_i] = _apply_gravity(cap_hist_p[ch_i], -cap_malus, HISTORY_MAX_CAPTURE)
        if not best_is_capture and get_special_move_flag(best_move) != SPECIAL_MOVE_FLAG_PROMOTION and best_moved_piece != -1:
            aggressor_type, best_to_sq, best_from_sq = best_moved_piece, get_to_square(best_move), get_from_square(best_move)
            hist_p = int_to_ptr(ptrs[RP_HIST], np.int32)
            bfly_p = int_to_ptr(ptrs[RP_BFLY], np.int32)
            lph_tbl = carray_from_addr(ptrs[RP_LPH], (LOW_PLY_HISTORY_SIZE, LOW_PLY_HISTORY_MOVE_SLOTS), np.int16)
            h_i = (np.int64(aggressor_type) << 6) | np.int64(best_to_sq)
            b_i = (np.int64(best_from_sq) << 6) | np.int64(best_to_sq)
            hist_p[h_i] = _apply_gravity(hist_p[h_i], bonus, HISTORY_MAX_MAIN)
            bfly_p[b_i] = _apply_gravity(bfly_p[b_i], bonus, HISTORY_MAX_BUTTERFLY)
            update_pawn_history_raw(ptrs, pawn_key_idx, aggressor_type, best_to_sq, bonus)
            update_continuation_histories_all_raw(ctx_ptr, ply, best_move, aggressor_type, bonus)
            if ply < LOW_PLY_HISTORY_SIZE:
                update_low_ply_history(lph_tbl, ply, best_move, bonus)
            if ply > 0 and ss[ply - 1]['move'] != NO_MOVE and ss[ply - 1]['piece'] != -1:
                int_to_ptr(ptrs[RP_COUNTER], np.uint16)[int(ss[ply - 1]['piece']) * 64 + int(get_to_square(ss[ply - 1]['move']))] = best_move
            if quiet_moves_tried_count > 0:
                actual_malus = malus * int(t[TUNE_HIST_MALUS_SCALE]) // HISTORY_QUIET_MALUS_SCALE_DEN
                hist_decay = int(t[TUNE_HIST_MALUS_DECAY])
                in_lph = ply < LOW_PLY_HISTORY_SIZE
                q_moves_p = int_to_ptr(ptrs[RP_QM_TRIED] + np.int64(ply) * np.int64(128), np.uint16)
                q_pieces_p = int_to_ptr(ptrs[RP_QP_TRIED] + np.int64(ply) * np.int64(64), np.int8)
                for q_idx in range(quiet_moves_tried_count):
                    bad_move, bad_aggressor = q_moves_p[q_idx], q_pieces_p[q_idx]
                    if bad_move == best_move or bad_aggressor == -1: continue
                    bad_from, bad_to = get_from_square(bad_move), get_to_square(bad_move)
                    qh_i = (np.int64(bad_aggressor) << 6) | np.int64(bad_to)
                    qb_i = (np.int64(bad_from) << 6) | np.int64(bad_to)
                    neg_malus = -actual_malus
                    hist_p[qh_i] = _apply_gravity(hist_p[qh_i], neg_malus, HISTORY_MAX_MAIN)
                    bfly_p[qb_i] = _apply_gravity(bfly_p[qb_i], neg_malus, HISTORY_MAX_BUTTERFLY)
                    update_pawn_history_raw(ptrs, pawn_key_idx, bad_aggressor, bad_to, neg_malus)
                    update_continuation_histories_all_raw(ctx_ptr, ply, bad_move, bad_aggressor, neg_malus)
                    if in_lph:
                        update_low_ply_history(lph_tbl, ply, bad_move, neg_malus)
                    actual_malus = actual_malus * hist_decay // HISTORY_QUIET_MALUS_DECAY_DEN
    elif final_flag == TT_FLAG_ALPHA and not is_exclusion_search and ply > 0 and legal_moves_tried > FAIL_LOW_MIN_LEGAL_MOVES:
        prev_move, prev_piece = ss[ply - 1]['move'], ss[ply - 1]['piece']
        if prev_move != NO_MOVE and prev_piece != -1:
            prev_to = get_to_square(prev_move)
            if not ss[ply - 1]['move_is_capture'] and get_special_move_flag(prev_move) != SPECIAL_MOVE_FLAG_PROMOTION:
                sub_bonus = min(h_scale * depth, h_bcap) // 4
                if (prev_piece - 6 if prev_piece >= 6 else prev_piece) != PAWN:
                    update_pawn_history_raw(ptrs, game_state[PAWN_KEY_INDEX] & PAWN_HISTORY_MASK, prev_piece, prev_to, sub_bonus)
                hist_p, bfly_p = int_to_ptr(ptrs[RP_HIST], np.int32), int_to_ptr(ptrs[RP_BFLY], np.int32)
                fh_i = (np.int64(prev_piece) << 6) | np.int64(prev_to)
                fb_i = (np.int64(get_from_square(prev_move)) << 6) | np.int64(prev_to)
                hist_p[fh_i] = _apply_gravity(hist_p[fh_i], sub_bonus, HISTORY_MAX_MAIN)
                bfly_p[fb_i] = _apply_gravity(bfly_p[fb_i], sub_bonus, HISTORY_MAX_BUTTERFLY)
                update_continuation_histories_all_raw(ctx_ptr, ply - 1, prev_move, prev_piece, sub_bonus)
            elif ss[ply - 1]['move_is_capture'] and ss[ply - 1]['captured_piece'] >= 0:
                cap_hist_p = int_to_ptr(ptrs[RP_CAP_HIST], np.int32)
                fc_i = ((np.int64(prev_piece) << 6) | np.int64(prev_to)) * np.int64(6) + np.int64(capture_victim_index(ss[ply - 1]['captured_piece']))
                cap_hist_p[fc_i] = _apply_gravity(cap_hist_p[fc_i], PRIOR_CAPTURE_FAIL_LOW_BONUS, HISTORY_MAX_CAPTURE)
    # --- Update Correction History ---
    if (not is_exclusion_search and depth >= CORRECTION_HISTORY_UPDATE_DEPTH
            and not is_currently_in_check and abs(max_eval) < MATE_SCORE - MAX_PLY and raw_static_eval != -INFINITY):
        pawn_key, minor_key = game_state[PAWN_KEY_INDEX], game_state[MINOR_KEY_INDEX]
        np_white_key, np_black_key = game_state[NON_PAWN_KEY_WHITE_INDEX], game_state[NON_PAWN_KEY_BLACK_INDEX]
        side = game_state[0]
        has_best_move = (final_flag != TT_FLAG_ALPHA) and (best_move != NO_MOVE)
        is_capture_or_promo = False
        if has_best_move:
            to_sq, move_flag, enemy_side = get_to_square(best_move), get_special_move_flag(best_move), 1 - side
            is_capture_or_promo = ((occupancy_bbs[enemy_side] & (np.uint64(1) << np.uint64(to_sq))) != 0) or (move_flag == SPECIAL_MOVE_FLAG_EN_PASSANT) or (move_flag == SPECIAL_MOVE_FLAG_PROMOTION)
        if not is_capture_or_promo and not static_eval_is_full:
            raw_static_eval, _, _ = _eval_for_search_raw(pb_ptr, ob_ptr, gs_ptr, np.int32(ply), False, ctx_ptr)
            static_score = _call_apply_corr_sym(gs_ptr, ctx_ptr, np.int32(raw_static_eval), np.int32(ply))
            static_eval_is_full = True
        if not is_capture_or_promo and (max_eval > static_score) == has_best_move:
            diff = max_eval - static_score
            if diff != 0:
                bonus = trunc_div(diff * depth, CORRECTION_BONUS_HAS_MOVE_DIV if has_best_move else CORRECTION_BONUS_NO_MOVE_DIV)
                bonus = trunc_div(min(max(bonus, -CORRECTION_HISTORY_LIMIT // 4), CORRECTION_HISTORY_LIMIT // 4) * CORRECTION_HISTORY_OUTER_SCALE, 1024)
                color_offset = np.uint64(side) << np.uint64(CORRECTION_COLOR_SHIFT)
                p_corr, m_corr = int_to_ptr(ptrs[RP_PCORR], np.int16), int_to_ptr(ptrs[RP_MCORR], np.int16)
                idx_pawn = (pawn_key & np.uint64(CORRECTION_COLOR_MASK)) | color_offset
                p_corr[idx_pawn] = np.int16(_update_corr_entry(np.int32(p_corr[idx_pawn]), bonus))
                idx_minor = (minor_key & np.uint64(CORRECTION_COLOR_MASK)) | color_offset
                m_corr[idx_minor] = np.int16(_update_corr_entry(np.int32(m_corr[idx_minor]), trunc_div(bonus * CORRECTION_MINOR_SCALE_NUM, CORRECTION_MINOR_SCALE_DEN)))
                # Update Non-Pawn Correction (side-exclusive
                s_np = trunc_div(bonus * CORRECTION_NP_SCALE_NUM, CORRECTION_NP_SCALE_DEN)
                if side == WHITE:
                    idx_np, np_p = np_white_key & CORRECTION_HISTORY_MASK, int_to_ptr(ptrs[RP_NPCORR_W], np.int16)
                    np_p[idx_np] = _update_corr_entry(np_p[idx_np], s_np)
                else:
                    idx_np, np_p = np_black_key & CORRECTION_HISTORY_MASK, int_to_ptr(ptrs[RP_NPCORR_B], np.int16)
                    np_p[idx_np] = _update_corr_entry(np_p[idx_np], s_np)
                # Update Continuation Correction History
                if ply > 0:
                    m_prev, pc_prev = ss[ply - 1]['move'], ss[ply - 1]['piece']
                    if m_prev != NO_MOVE and pc_prev != -1:
                        p_prev = (np.int64(pc_prev) << 6) | np.int64(get_to_square(m_prev))
                        cch_p = int_to_ptr(ptrs[RP_CCORR], np.int16)
                        if ply >= 2:
                            m_2, pc_2 = ss[ply - 2]['move'], ss[ply - 2]['piece']
                            if m_2 != NO_MOVE and pc_2 != -1:
                                b2 = trunc_div(bonus * CORRECTION_CONT_2PLY_NUM, CORRECTION_CONT_SCALE_DEN)
                                c_idx = ((np.int64(pc_2) << 6) | np.int64(get_to_square(m_2))) * np.int64(768) + p_prev
                                cch_p[c_idx] = _update_corr_entry(cch_p[c_idx], b2)
                        if ply >= 4:
                            m_4, pc_4 = ss[ply - 4]['move'], ss[ply - 4]['piece']
                            if m_4 != NO_MOVE and pc_4 != -1:
                                b4 = trunc_div(bonus * CORRECTION_CONT_4PLY_NUM, CORRECTION_CONT_SCALE_DEN)
                                c_idx = ((np.int64(pc_4) << 6) | np.int64(get_to_square(m_4))) * np.int64(768) + p_prev
                                cch_p[c_idx] = _update_corr_entry(cch_p[c_idx], b4)
    return np.int32(raw_static_eval), static_eval_is_full


_PRUNE_CAP_ARG_TYS = (
    numba.int64, numba.int64, numba.int64, numba.int64, numba.int32,
    numba.uint16, numba.int32, numba.int32, numba.int32, numba.int32,
)
_call_prune_cap = make_indirect_caller(numba.boolean, _PRUNE_CAP_ARG_TYS)
_call_prune_cap_sym = make_direct_sym_caller("chess_fn_prune_cap", numba.boolean, _PRUNE_CAP_ARG_TYS)


@njit_sig(numba.boolean(*_PRUNE_CAP_ARG_TYS), fn_slot=FN_PRUNE_CAP, fn_sym="chess_fn_prune_cap", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _prune_shallow_capture_jit(pb_ptr, ob_ptr, gs_ptr, ctx_ptr, ply, move, from_sq, to_sq, flag, searched_legal_moves):
    game_state, ptrs = _gs(gs_ptr), _ptrs(ctx_ptr)
    ns = _ns_ptr(ptrs, ply)
    pinned_white, pinned_black = ns[0], ns[1]
    their_king_bb_s, blockers_for_their_king_s = ns[4], ns[5]
    check_sq_pawn_s, check_sq_knight_s, check_sq_bishop_s, check_sq_rook_s, check_sq_queen_s = ns[6], ns[7], ns[8], ns[9], ns[10]
    w13 = ns[13]
    side_to_move_s = np.int32(np.uint8(w13 >> np.uint64(16)))
    improving = (w13 & (_NSF_IMPROVING << np.uint64(48))) != np.uint64(0)
    tt_pv = (w13 & (_NSF_TT_PV << np.uint64(48))) != np.uint64(0)
    tt_refined_eval = _unpack_lo_i32(ns[17])
    w18 = ns[18]
    side_non_pawn_count, depth = _unpack_lo_i32(w18), _unpack_hi_i32(w18)
    alpha = _unpack_hi_i32(ns[19])
    cap_piece = int(mb_get_ptr(gs_ptr, from_sq))
    if flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
        cap_victim = PAWN
    else:
        v = int(mb_get_ptr(gs_ptr, to_sq))
        cap_victim = (v - 6 if v >= 6 else v) if v >= 0 else -1
    cap_hist = int(int_to_ptr(ptrs[RP_CAP_HIST], np.int32)[(cap_piece * 64 + to_sq) * 6 + cap_victim]) if (cap_piece >= 0 and cap_victim >= 0) else 0
    t = _ctx_tune(ptrs)
    # --- Stockfish 18 Step 14: Capture Futility Pruning (Pre-make) ---
    if ENABLE_CAPTURE_FUTILITY and tt_refined_eval != -INFINITY and cap_piece >= 0 and cap_victim >= 0:
        pre_move_gives_check = flag == SPECIAL_MOVE_FLAG_CASTLING or flag == SPECIAL_MOVE_FLAG_EN_PASSANT or flag == SPECIAL_MOVE_FLAG_PROMOTION
        if not pre_move_gives_check:
            pre_move_gives_check = _qsearch_ordinary_move_gives_check_ptr(pb_ptr, move, side_to_move_s, their_king_bb_s, check_sq_pawn_s, check_sq_knight_s, check_sq_bishop_s, check_sq_rook_s, check_sq_queen_s, blockers_for_their_king_s, cap_piece)
        if not pre_move_gives_check:
            lmr_r = compute_lmr_reduction_1024(depth, searched_legal_moves + 1, improving, int(t[TUNE_LMR_TABLE_SCALE]), int(t[TUNE_LMR_NOT_IMP])) + (int(t[TUNE_STEP15_TTPV_RED]) if tt_pv else 0)
            cap_lmr_d = max(0, (depth - 1) - (lmr_r // 1024))
            if cap_lmr_d < CAP_FP_MAX_LMR_DEPTH and (tt_refined_eval + CAP_FP_BASE + CAP_FP_LMR_MULT * cap_lmr_d + int(_ld_mg_mat(cap_victim)) + (cap_hist * CAP_FP_CAPTHIST_NUM // CAP_FP_CAPTHIST_DEN)) <= alpha:
                return True
    # --- Capture SEE Pruning ---
    if not _is_stalemate_last_piece_sac(alpha, side_non_pawn_count, cap_piece):
        threshold = int(t[TUNE_SEE_CAP_MARGIN]) * depth - (cap_hist * int(t[TUNE_CAP_SEE_HIST_NUM]) // CAP_SEE_CAPTHIST_DEN if (ENABLE_CAPTURE_FUTILITY and cap_piece >= 0 and cap_victim >= 0) else 0)
        cap_victim_see = -2 if flag == SPECIAL_MOVE_FLAG_EN_PASSANT else cap_victim
        return not _see_ge_ptr(pb_ptr, ob_ptr, int(side_to_move_s), int(from_sq), int(to_sq), int(_i32(threshold)), pinned_white, pinned_black, int(_i32(cap_piece)), int(_i32(cap_victim_see)), int(_i32(get_promotion_piece(move) + 1)))
    return False


_PRUNE_QUIET_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32)
_call_prune_quiet = make_indirect_caller(numba.boolean, _PRUNE_QUIET_ARG_TYS)
_call_prune_quiet_sym = make_direct_sym_caller("chess_fn_prune_quiet", numba.boolean, _PRUNE_QUIET_ARG_TYS)


@njit_sig(numba.boolean(*_PRUNE_QUIET_ARG_TYS), fn_slot=FN_PRUNE_QUIET, fn_sym="chess_fn_prune_quiet", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _prune_shallow_quiet_noncheck_jit(pb_ptr, ob_ptr, ctx_ptr, ply, from_sq, to_sq, flag, see_piece, quiet_move_counter):
    ptrs = _ptrs(ctx_ptr)
    ns = _ns_ptr(ptrs, ply)
    pinned_white, pinned_black, pawn_key_idx = ns[0], ns[1], ns[2]
    w13 = ns[13]
    side_to_move_s = np.int32(np.uint8(w13 >> np.uint64(16)))
    improving = (w13 & (_NSF_IMPROVING << np.uint64(48))) != np.uint64(0)
    tt_pv = (w13 & (_NSF_TT_PV << np.uint64(48))) != np.uint64(0)
    w17 = ns[17]
    tt_refined_eval, dissonance = _unpack_lo_i32(w17), _unpack_hi_i32(w17)
    depth = _unpack_hi_i32(ns[18])
    alpha = _unpack_hi_i32(ns[19])
    t = _ctx_tune(ptrs)
    lmp_raw = _ld_lmp_cnt(min(depth, MAX_PLY - 1))
    limit = lmp_raw if improving else (lmp_raw >> 1)
    if quiet_move_counter >= max((limit * int(t[TUNE_LMP_SCALE])) // 100, LMP_MIN_LIMIT): return True
    hist_val = c1_raw = c2_raw = np.int32(0)
    if see_piece != -1:
        ss = _ctx_ss(ptrs)
        ch_p = int_to_ptr(ptrs[RP_CONT_HIST], np.int16)
        hist_p = int_to_ptr(ptrs[RP_HIST], np.int32)
        bfly_p = int_to_ptr(ptrs[RP_BFLY], np.int32)
        hist_val = hist_p[(np.int64(see_piece) << 6) | np.int64(to_sq)]
        ph_val = read_pawn_history_raw(ptrs, pawn_key_idx, see_piece, to_sq)
        if ply > 0:
            pm1, pp1 = ss[ply - 1]['move'], ss[ply - 1]['piece']
            if pm1 != NO_MOVE and pp1 != -1:
                c1_raw = np.int32(ch_p[_cont_idx(0, pp1, get_to_square(pm1), see_piece, to_sq)])
        if ply > 1:
            pm2, pp2 = ss[ply - 2]['move'], ss[ply - 2]['piece']
            if pm2 != NO_MOVE and pp2 != -1:
                c2_raw = np.int32(ch_p[_cont_idx(1, pp2, get_to_square(pm2), see_piece, to_sq)])
        if ENABLE_HISTORY_PRUNING:
            if ENABLE_CONTINUATION_HISTORY_PRUNING and (ph_val + c1_raw + c2_raw) < int(t[TUNE_CONT_PRUNE_THR]) * depth:
                return True
            c1_w = c1_raw * HISTORY_WEIGHT_CONT_1
            w_sum = (HISTORY_PRUNE_CONT1_FLOOR if c1_w < HISTORY_PRUNE_CONT1_FLOOR else c1_w) + c2_raw * HISTORY_WEIGHT_CONT_2
            for slot, min_p, w in ((2, 2, HISTORY_WEIGHT_CONT_3), (3, 3, HISTORY_WEIGHT_CONT_4), (4, 5, HISTORY_WEIGHT_CONT_5)):
                if ply > min_p:
                    pm, pp = ss[ply - (slot + 1 if slot < 4 else 6)]['move'], ss[ply - (slot + 1 if slot < 4 else 6)]['piece']
                    if pm != NO_MOVE and pp != -1:
                        w_sum += np.int32(ch_p[_cont_idx(slot, pp, get_to_square(pm), see_piece, to_sq)]) * w
            history_score = hist_val * HISTORY_WEIGHT_MAIN + ph_val * 2 + bfly_p[(np.int64(from_sq) << 6) | np.int64(to_sq)] + w_sum
            if history_score < int(t[TUNE_HIST_PRUNE_THR]) * depth and hist_val < 0:
                return True
    lmr_d = depth if depth > 0 else 0
    if ENABLE_HIST_LMR_DEPTH_PRUNING and depth >= 1 and see_piece >= 0:
        mc = quiet_move_counter if quiet_move_counter >= 1 else 1
        r = compute_lmr_reduction_1024(depth, mc, improving, int(t[TUNE_LMR_TABLE_SCALE]), int(t[TUNE_LMR_NOT_IMP])) + int(t[TUNE_LMR_BASE_OFFSET]) + (int(t[TUNE_STEP15_TTPV_RED]) if tt_pv else 0)
        dyn_div = LMR_STAT_SCORE_DIV + max(0, depth - LMR_DIVISOR_MIN_DEPTH) * int(t[TUNE_LMR_DIV_STEP])
        r_dyn = r - trunc_div((hist_val * 2 + c1_raw + c2_raw) * int(t[TUNE_LMR_HIST_SCALE]), dyn_div)
        lmr_d = (depth - 1) - _trunc_div_pow2(r_dyn, 10)
    if lmr_d < FP_MAX_LMR_DEPTH and tt_refined_eval != -INFINITY:
        margin = int(t[TUNE_FP_BASE]) + int(t[TUNE_FP_MULT]) * lmr_d + (dissonance // 2 if dissonance > FP_DISSONANCE_THRESHOLD else 0)
        if tt_refined_eval + margin < alpha: return True
    # --- Step 14d: Quiet SEE Pruning ---
    lmr_d_see = lmr_d if lmr_d > 0 else 0
    threshold = int(t[TUNE_SEE_QUIET_MARGIN]) * lmr_d_see * lmr_d_see
    return flag != SPECIAL_MOVE_FLAG_CASTLING and not _see_ge_ptr(pb_ptr, ob_ptr, int(side_to_move_s), int(from_sq), int(to_sq), int(_i32(threshold)), pinned_white, pinned_black, int(_i32(see_piece)), int(_i32(-2)), int(_i32(QUEEN)))


_LMR_RET_TY = numba.types.Tuple([numba.int32, numba.boolean])
_LMR_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int32, numba.uint16, numba.int32, numba.int32, numba.int32, numba.int32, numba.int32)
_call_lmr = make_indirect_caller(_LMR_RET_TY, _LMR_ARG_TYS)
_call_lmr_sym = make_direct_sym_caller("chess_fn_lmr", _LMR_RET_TY, _LMR_ARG_TYS)


@njit_sig(_LMR_RET_TY(*_LMR_ARG_TYS), fn_slot=FN_LMR, fn_sym="chess_fn_lmr", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _compute_lmr_reduction_jit(pb_ptr, ob_ptr, ctx_ptr, ply, move, lmr_flags, moved_piece_type, cap_raw, search_depth, searched_legal_moves):
    is_quiet_move, is_capture, is_bad_capture, is_promotion = (lmr_flags & 1) != 0, (lmr_flags & 2) != 0, (lmr_flags & 4) != 0, (lmr_flags & 8) != 0
    is_pv, cut_node, improving, tt_pv = (lmr_flags & 16) != 0, (lmr_flags & 32) != 0, (lmr_flags & 64) != 0, (lmr_flags & 128) != 0
    tt_hit, tt_capture, is_killer_counter = (lmr_flags & 256) != 0, (lmr_flags & 512) != 0, (lmr_flags & 1024) != 0
    from_sq, to_sq, flag = get_from_square(move), get_to_square(move), get_special_move_flag(move)
    occupancy_bbs, ptrs = _ob(ob_ptr), _ptrs(ctx_ptr)
    ss, ns = _ctx_ss(ptrs), _ns_ptr(ptrs, ply)
    tt_move = np.uint16(ns[12])
    w13 = ns[13]
    original_side = np.int32(np.uint8(w13 >> np.uint64(16)))
    their_king_sq_s = np.int32(np.uint8(w13 >> np.uint64(24)))
    blockers_for_their_king_s = ns[5]
    check_sq_pawn_s, check_sq_knight_s, check_sq_bishop_s, check_sq_rook_s, check_sq_queen_s = ns[6], ns[7], ns[8], ns[9], ns[10]
    w14 = ns[14]
    tt_score_raw, tt_depth = _unpack_lo_i32(w14), _unpack_hi_i32(w14)
    halfmove_clock = _unpack_hi_i32(ns[15])
    w16 = ns[16]
    static_score, raw_static_eval = _unpack_lo_i32(w16), _unpack_hi_i32(w16)
    depth = _unpack_hi_i32(ns[18])
    alpha = _unpack_hi_i32(ns[19])
    t = _ctx_tune(ptrs)
    r = compute_lmr_reduction_1024(depth, searched_legal_moves, improving, int(t[TUNE_LMR_TABLE_SCALE]), int(t[TUNE_LMR_NOT_IMP]))
    if tt_pv:
        r += LMR_TTPV_INCREASE - int(t[TUNE_LMR_TTPV_DEC_BASE])
        if is_pv:
            r -= int(t[TUNE_LMR_TTPV_PV_BONUS])
        if tt_hit:
            tt_score = _value_from_tt(tt_score_raw, ply, halfmove_clock)
            if tt_score > alpha:
                r -= LMR_TT_SCORE_GT_ALPHA
            if tt_depth >= depth:
                r -= LMR_TT_DEPTH_GE + (LMR_TT_DEPTH_GE_CUT if cut_node else 0)
    r += int(t[TUNE_LMR_BASE_OFFSET]) - searched_legal_moves * int(t[TUNE_LMR_MC_FACTOR])
    r -= (abs(static_score - raw_static_eval) * CORRECTION_HISTORY_DIVISOR) // LMR_CORRECTION_DIVISOR
    if cut_node:
        r += int(t[TUNE_LMR_CUTNODE]) + (int(t[TUNE_LMR_NO_TTMOVE]) if tt_move == NO_MOVE else 0)
    if tt_capture:
        r += int(t[TUNE_LMR_TTCAP])
    if is_capture:
        r += int(t[TUNE_BAD_CAP_BONUS]) if is_bad_capture else -int(t[TUNE_GOOD_CAP_RELIEF])
    if (moved_piece_type - 6 if moved_piece_type >= 6 else moved_piece_type) == PAWN:
        to_rank = to_sq // 8
        if (original_side == WHITE and to_rank >= LMR_ADVANCED_PAWN_WHITE_RANK) or (original_side == BLACK and to_rank <= LMR_ADVANCED_PAWN_BLACK_RANK):
            r -= LMR_ADVANCED_PAWN_RELIEF
    if is_killer_counter:
        r -= int(t[TUNE_KILLER_RELIEF])
    child_cutoff_cnt = ss[ply + 1]['cutoff_cnt']
    if child_cutoff_cnt > 1:
        r += LMR_CUTOFF_CNT_BASE + (LMR_CUTOFF_CNT_EXTRA if child_cutoff_cnt > 2 else 0)
        if not is_pv and not cut_node:
            r += LMR_ALLNODE_EXTRA
    if is_quiet_move:
        lmr_stat_score = get_lmr_stat_score_raw(ctx_ptr, ply, from_sq, to_sq, moved_piece_type)
    else:
        victim_idx = (cap_raw - 6 if cap_raw >= 6 else cap_raw) if cap_raw >= 0 else 0
        cap_hist = int_to_ptr(ptrs[RP_CAP_HIST], np.int32)[(moved_piece_type * 64 + to_sq) * 6 + victim_idx] if cap_raw >= 0 else 0
        lmr_stat_score = LMR_CAPTURE_VICTIM_SCALE * int(_ld_mg_mat(victim_idx)) // LMR_CAPTURE_VICTIM_DIV + cap_hist
    dyn_div = LMR_STAT_SCORE_DIV + max(0, depth - LMR_DIVISOR_MIN_DEPTH) * int(t[TUNE_LMR_DIV_STEP])
    r -= trunc_div(lmr_stat_score * int(t[TUNE_LMR_HIST_SCALE]), dyn_div)
    if not is_pv and not cut_node:
        r += trunc_div(r * LMR_ALLNODE_SCALE_NUM, LMR_ALLNODE_SCALE_DENOM_BASE * depth + LMR_ALLNODE_SCALE_DENOM_OFFSET)
    d = max(1, min(search_depth - _trunc_div_pow2(r, 10), search_depth + LMR_D_MAX_EXTRA))
    lmr = search_depth - d
    is_giving_check_after_move = False
    if lmr > 0:
        to_bb_s, from_bb_s = (np.uint64(1) << np.uint64(to_sq)), (np.uint64(1) << np.uint64(from_sq))
        their_king_bb_s = np.uint64(1) << np.uint64(their_king_sq_s)
        base_pt = (moved_piece_type - 6 if moved_piece_type >= 6 else moved_piece_type) if moved_piece_type != -1 else -1
        if base_pt == PAWN:
            if is_promotion:
                is_giving_check_after_move = get_promotion_piece(move) == PROMO_KNIGHT and bool(check_sq_knight_s & to_bb_s)
            elif check_sq_pawn_s & to_bb_s:
                is_giving_check_after_move = True
        elif ((base_pt == KNIGHT and (check_sq_knight_s & to_bb_s)) or (base_pt == BISHOP and (check_sq_bishop_s & to_bb_s))
              or (base_pt == ROOK and (check_sq_rook_s & to_bb_s)) or (base_pt == QUEEN and (check_sq_queen_s & to_bb_s))):
            is_giving_check_after_move = True
        if not is_giving_check_after_move and (blockers_for_their_king_s & from_bb_s) and not (_ld_line_bb(from_sq, to_sq) & their_king_bb_s):
            is_giving_check_after_move = True
        if not is_giving_check_after_move and ((is_promotion and get_promotion_piece(move) != PROMO_KNIGHT) or flag == SPECIAL_MOVE_FLAG_EN_PASSANT or flag == SPECIAL_MOVE_FLAG_CASTLING):
            is_giving_check_after_move = _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(their_king_sq_s), occupancy_bbs[2], np.int64(original_side))
    return np.int32(lmr), bool(is_giving_check_after_move)


_TT_VERIFY_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int64, numba.uint16, numba.int32, numba.int32, numba.boolean)
_call_tt_verify = make_indirect_caller(numba.boolean, _TT_VERIFY_ARG_TYS)
_call_tt_verify_sym = make_direct_sym_caller("chess_fn_tt_verify", numba.boolean, _TT_VERIFY_ARG_TYS)


@njit_sig(numba.boolean(*_TT_VERIFY_ARG_TYS), fn_slot=FN_TT_VERIFY, fn_sym="chess_fn_tt_verify", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _tt_deep_verify_jit(pb_ptr, ob_ptr, gs_ptr, ctx_ptr, tt_move, ply, beta, tt_score_ge_beta):
    if not _call_is_pseudo_legal_sym(pb_ptr, ob_ptr, gs_ptr, tt_move): return True
    piece_bbs, occupancy_bbs, game_state, ptrs = _pb(pb_ptr), _ob(ob_ptr), _gs(gs_ptr), _ptrs(ctx_ptr)
    undo_ptr_tt = ptrs[RP_UNDO]
    _call_make_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, tt_move, undo_ptr_tt, np.int64(ply))
    kbb = piece_bbs[5] if (1 - game_state[0]) == 0 else piece_bbs[11]
    run_cutoff = True
    if not _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(get_lsb_index(kbb) if kbb else 0), occupancy_bbs[2], np.int64(game_state[0])):
        c_hmc = int(game_state[3])
        c_flag, _, c_raw, _, _, _ = probe_tt_snapshot_raw(ptrs[RP_TT], ptrs[RP_TT_LEN], get_tt_key(game_state[4], c_hmc))
        _call_unmake_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, tt_move, undo_ptr_tt, np.int64(ply))
        if c_flag != TT_FLAG_NONE and tt_score_ge_beta != (-_value_from_tt(c_raw, ply + 1, c_hmc) >= beta):
            run_cutoff = False
    else:
        _call_unmake_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, tt_move, undo_ptr_tt, np.int64(ply))
    return run_cutoff


_PROBCUT_PREP_RET_TY = numba.types.Tuple([numba.int32, numba.uint64, numba.uint64])
_PROBCUT_PREP_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int64, numba.int32, numba.uint16, numba.int32, numba.int32, numba.uint64, numba.uint64)
_call_probcut_prep = make_indirect_caller(_PROBCUT_PREP_RET_TY, _PROBCUT_PREP_ARG_TYS)
_call_probcut_prep_sym = make_direct_sym_caller("chess_fn_probcut_prep", _PROBCUT_PREP_RET_TY, _PROBCUT_PREP_ARG_TYS)


@njit_sig(_PROBCUT_PREP_RET_TY(*_PROBCUT_PREP_ARG_TYS), fn_slot=FN_PROBCUT_PREP, fn_sym="chess_fn_probcut_prep", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _probcut_prepare_captures_jit(pb_ptr, ob_ptr, gs_ptr, ctx_ptr, ply, excluded_move, probcut_beta, static_score, cached_pinned_white, cached_pinned_black):
    piece_bbs, occupancy_bbs, game_state, ptrs = _pb(pb_ptr), _ob(ob_ptr), _gs(gs_ptr), _ptrs(ctx_ptr)
    see_thr_pc = probcut_beta - static_score if static_score != -INFINITY else 0
    pc_stm = game_state[0]
    pc_opp = 1 - pc_stm
    pc_opp_off = 6 if pc_stm == WHITE else 0
    pc_own_off = 6 - pc_opp_off
    pawn_see = _ld_see_val(PAWN)
    if see_thr_pc <= pawn_see:
        pc_valid_targets = occupancy_bbs[pc_opp]
    else:
        pc_valid_targets = np.uint64(0)
        if see_thr_pc <= _ld_see_val(KNIGHT):
            pc_valid_targets |= piece_bbs[pc_opp_off + KNIGHT]
        if see_thr_pc <= _ld_see_val(BISHOP):
            pc_valid_targets |= piece_bbs[pc_opp_off + BISHOP]
        if see_thr_pc <= _ld_see_val(ROOK):
            pc_valid_targets |= piece_bbs[pc_opp_off + ROOK]
        if see_thr_pc <= _ld_see_val(QUEEN):
            pc_valid_targets |= piece_bbs[pc_opp_off + QUEEN]
    pc_promo_pawns = piece_bbs[pc_own_off + PAWN] & (RANK_7 if pc_stm == WHITE else RANK_2)
    pc_max_promo_see = _ld_see_val(QUEEN) + _ld_see_val(QUEEN) - pawn_see
    if pc_valid_targets == np.uint64(0) and (pc_promo_pawns == np.uint64(0) or see_thr_pc > pc_max_promo_see):
        return np.int32(0), cached_pinned_white, cached_pinned_black
    moves_row_ptr = ptrs[RP_MOVES] + np.int64(ply) * np.int64(512)
    scores_row_ptr = ptrs[RP_SCORES] + np.int64(ply) * np.int64(1024)
    pc_move_count = int(_call_gen_caps_sym(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr))
    if pc_move_count <= 0:
        return np.int32(0), cached_pinned_white, cached_pinned_black
    pc_moves, pc_scores = int_to_ptr(moves_row_ptr, np.uint16), int_to_ptr(scores_row_ptr, np.int32)
    any_possible = False
    for i in range(pc_move_count):
        m_cand = pc_moves[i]
        if m_cand == excluded_move: continue
        m_flag = get_special_move_flag(m_cand)
        if m_flag == SPECIAL_MOVE_FLAG_NORMAL:
            if (pc_valid_targets & (np.uint64(1) << np.uint64(get_to_square(m_cand)))) == np.uint64(0): continue
        elif m_flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
            if see_thr_pc > pawn_see: continue
        elif see_thr_pc > pc_max_promo_see:
            continue
        any_possible = True
        break
    if not any_possible:
        return np.int32(0), cached_pinned_white, cached_pinned_black
    if cached_pinned_white != PINNED_UNCOMPUTED_SENTINEL:
        pc_pinned_w, pc_pinned_b = cached_pinned_white, cached_pinned_black
    else:
        pc_pinned_w, pc_pinned_b = _call_get_pinned_sym(pb_ptr, ob_ptr, WHITE), _call_get_pinned_sym(pb_ptr, ob_ptr, BLACK)
    if pc_move_count == 1:
        pc_move = pc_moves[0]
        if _see_ge_ptr(pb_ptr, ob_ptr, int(pc_stm), int(get_from_square(pc_move)), int(get_to_square(pc_move)), int(_i32(see_thr_pc)), pc_pinned_w, pc_pinned_b, int(_i32(-1)), int(_i32(-1)), int(_i32(get_promotion_piece(pc_move) + 1))):
            return np.int32(1), pc_pinned_w, pc_pinned_b
        return np.int32(0), pc_pinned_w, pc_pinned_b
    score_captures_lazy_raw(pb_ptr, ob_ptr, gs_ptr, moves_row_ptr, scores_row_ptr, 0, pc_move_count, ctx_ptr)
    out_idx = 0
    for i in range(pc_move_count):
        best_idx = i
        for j in range(i + 1, pc_move_count):
            if pc_scores[j] > pc_scores[best_idx]:
                best_idx = j
        pc_moves[i], pc_moves[best_idx] = pc_moves[best_idx], pc_moves[i]
        pc_scores[i], pc_scores[best_idx] = pc_scores[best_idx], pc_scores[i]
        pc_move = pc_moves[i]
        if pc_move == excluded_move: continue
        m_flag = get_special_move_flag(pc_move)
        if m_flag == SPECIAL_MOVE_FLAG_NORMAL:
            if (pc_valid_targets & (np.uint64(1) << np.uint64(get_to_square(pc_move)))) == np.uint64(0): continue
        elif m_flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
            if see_thr_pc > pawn_see: continue
        elif see_thr_pc > pc_max_promo_see:
            continue
        if _see_ge_ptr(pb_ptr, ob_ptr, int(pc_stm), int(get_from_square(pc_move)), int(get_to_square(pc_move)), int(_i32(see_thr_pc)), pc_pinned_w, pc_pinned_b, int(_i32(-1)), int(_i32(-1)), int(_i32(get_promotion_piece(pc_move) + 1))):
            pc_moves[out_idx] = pc_move
            out_idx += 1
    return np.int32(out_idx), pc_pinned_w, pc_pinned_b


_OPP_CHECK_RET = numba.types.Tuple([numba.uint64, numba.int8, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64])
_OPP_CHECK_ARGS = (numba.int64, numba.int64, numba.int32, numba.int32, numba.uint64)
_call_opp_check_info_sym = make_direct_sym_caller("chess_fn_opp_check_info", _OPP_CHECK_RET, _OPP_CHECK_ARGS)


@njit_sig(_OPP_CHECK_RET(*_OPP_CHECK_ARGS), fn_sym="chess_fn_opp_check_info", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _init_opponent_check_info_jit(pb_ptr, ob_ptr, side_to_move_s, opponent_side_s, all_occ_s):
    piece_bbs = _pb(pb_ptr)
    their_king_bb_s = piece_bbs[11] if side_to_move_s == WHITE else piece_bbs[5]
    their_king_sq_s = get_lsb_index(their_king_bb_s) if their_king_bb_s else np.int8(0)
    cs_b, cs_r = get_bishop_attacks(their_king_sq_s, all_occ_s), get_rook_attacks(their_king_sq_s, all_occ_s)
    blockers, _ = _call_get_blockers_sym(pb_ptr, ob_ptr, np.uint8(opponent_side_s))
    return (their_king_bb_s, their_king_sq_s, _ld_pawn_att(side_to_move_s, their_king_sq_s), _ld_knight_att(their_king_sq_s), cs_b, cs_r, cs_b | cs_r, blockers)


_SPECIAL_LEGAL_ARGS = (numba.int64, numba.int64, numba.int32, numba.int32, numba.int32, numba.int32, numba.uint64, numba.int32)
_call_special_legal_sym = make_direct_sym_caller("chess_fn_special_legal", numba.boolean, _SPECIAL_LEGAL_ARGS)


@njit_sig(numba.boolean(*_SPECIAL_LEGAL_ARGS), fn_sym="chess_fn_special_legal", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _is_special_move_legal_jit(pb_ptr, ob_ptr, from_sq, to_sq, flag, our_king_sq_s, our_king_bb_s, opponent_side_s):
    all_occ = _ob(ob_ptr)[2]
    if from_sq == our_king_sq_s and flag != SPECIAL_MOVE_FLAG_CASTLING:
        return not _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(to_sq), all_occ ^ our_king_bb_s, np.int64(opponent_side_s))
    if flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
        occ_ep_s = (all_occ ^ (np.uint64(1) << np.uint64(from_sq)) ^ (np.uint64(1) << np.uint64((from_sq & 56) | (to_sq & 7)))) | (np.uint64(1) << np.uint64(to_sq))
        return not _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(our_king_sq_s), occ_ep_s, np.int64(opponent_side_s))
    if flag == SPECIAL_MOVE_FLAG_CASTLING:
        return not (_call_is_sq_attacked_occ_sym(pb_ptr, np.int64((from_sq + to_sq) >> 1), all_occ, np.int64(opponent_side_s)) or _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(to_sq), all_occ, np.int64(opponent_side_s)))
    return True


search_return_type = numba.types.Tuple([numba.int32, numba.uint16, numba.uint64, numba.uint64, numba.uint64])
_SEARCH_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int32, numba.int32, numba.int32, numba.int64, numba.int32, numba.uint16, numba.boolean, numba.boolean)
_call_search = make_indirect_caller(search_return_type, _SEARCH_ARG_TYS)

_NMP_RET_TY = numba.types.Tuple([numba.boolean, numba.int32, numba.uint64, numba.uint64, numba.uint64])
_NMP_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int64, numba.int32, numba.int32, numba.int32, numba.int32, numba.boolean)
_call_nmp = make_indirect_caller(_NMP_RET_TY, _NMP_ARG_TYS)
_call_nmp_sym = make_direct_sym_caller("chess_fn_try_nmp", _NMP_RET_TY, _NMP_ARG_TYS)


@njit_sig(_NMP_RET_TY(*_NMP_ARG_TYS), fn_slot=FN_NMP, fn_sym="chess_fn_try_nmp", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _try_nmp_raw(pb_ptr, ob_ptr, gs_ptr, search_context, depth, beta, ply, static_score, cut_node):
    """Out-of-line Step 10 null-move pruning + verification search."""
    game_state, ptrs = int_to_ptr(gs_ptr, np.uint64), _ptrs(search_context)
    ss, pv_p, stop_ptr = _ctx_ss(ptrs), int_to_ptr(ptrs[RP_PV], np.uint16), int_to_ptr(ptrs[RP_STOP], np.uint8)
    nmp_s_side, nmp_s_ep, nmp_s_hmc, nmp_s_key = game_state[0], game_state[2], game_state[3], game_state[4]
    ss[ply]['move'], ss[ply]['piece'], ss[ply]['captured_piece'] = NO_MOVE, -1, -1
    make_null_move_raw(gs_ptr)
    if ptrs[RP_NNUE_ACTIVE] != 0:
        nnue_record_null_dirty_raw(ply, search_context)
    prefetch_tt_raw(ptrs[RP_TT], ptrs[RP_TT_LEN], get_tt_key(game_state[4], int(game_state[3])))
    t = _ctx_tune(ptrs)
    nmp_reduction = int(t[TUNE_NMP_R_BASE]) + depth // int(t[TUNE_NMP_R_DIV]) + min(NMP_EVAL_MARGIN_MAX, max(0, (static_score - beta) // int(t[TUNE_NMP_EVAL_DIV])))
    ss[ply + 1]['reduction'] = 0
    res_nm = _call_search(_fn_addr(search_context, FN_SEARCH), pb_ptr, ob_ptr, gs_ptr, _i32(max(0, depth - nmp_reduction)), _i32(-beta), _i32(-beta + 1), search_context, _i32(ply + 1), _u16(NO_MOVE), _b_false(), not cut_node)
    null_move_score = -res_nm[0]
    add_n, add_qn, add_th = res_nm[2], res_nm[3], res_nm[4]
    game_state[0], game_state[2], game_state[3], game_state[4] = nmp_s_side, nmp_s_ep, nmp_s_hmc, nmp_s_key
    if stop_ptr[0] != 0: return True, np.int32(0), add_n, add_qn, add_th
    if null_move_score >= beta and not is_win(null_move_score):
        if ptrs[RP_NMP_MIN_PLY] == 0 and depth >= int(t[TUNE_NMP_VERIFY_DEPTH]):
            sv_red, sv_cc, sv_se, sv_tth, sv_ttpv = ss[ply]['reduction'], ss[ply]['cutoff_cnt'], ss[ply]['static_eval'], ss[ply]['tt_hit'], ss[ply]['tt_pv']
            sv_cc1 = ss[ply + 1]['cutoff_cnt'] if (ply + 1 < MAX_PLY) else np.int32(0)
            sv_cc2 = ss[ply + 2]['cutoff_cnt'] if (ply + 2 < MAX_PLY) else np.int32(0)
            ptrs[RP_NMP_MIN_PLY] = np.int64(max(1, ply + trunc_div(3 * max(1, depth - nmp_reduction), 4)))
            ss[ply]['reduction'] = 0
            res_verify = _call_search(_fn_addr(search_context, FN_SEARCH), pb_ptr, ob_ptr, gs_ptr, _i32(max(1, depth - nmp_reduction)), _i32(beta - 1), _i32(beta), search_context, _i32(ply), _u16(NO_MOVE), _b_false(), _b_false())
            ptrs[RP_NMP_MIN_PLY] = np.int64(0)
            ss[ply]['reduction'], ss[ply]['cutoff_cnt'], ss[ply]['static_eval'], ss[ply]['tt_hit'], ss[ply]['tt_pv'] = sv_red, sv_cc, sv_se, sv_tth, sv_ttpv
            if ply + 1 < MAX_PLY: ss[ply + 1]['cutoff_cnt'] = sv_cc1
            if ply + 2 < MAX_PLY: ss[ply + 2]['cutoff_cnt'] = sv_cc2
            pv_p[ply * MAX_PLY + ply] = NO_MOVE
            add_n += res_verify[2]
            add_qn += res_verify[3]
            add_th += res_verify[4]
            if stop_ptr[0] != 0: return True, np.int32(0), add_n, add_qn, add_th
            if res_verify[0] < beta: null_move_score = res_verify[0]
        if null_move_score >= beta:
            pv_p[ply * MAX_PLY + ply] = NO_MOVE
            return True, np.int32(null_move_score), add_n, add_qn, add_th
    return False, np.int32(0), add_n, add_qn, add_th


_PROBCUT_RET_TY = numba.types.Tuple([numba.boolean, numba.int32, numba.uint16, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64])
_PROBCUT_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int64, numba.int32, numba.int32, numba.int32, numba.uint16, numba.int32, numba.int32, numba.int32, numba.boolean, numba.boolean, numba.uint64, numba.uint64, numba.uint64)
_call_probcut = make_indirect_caller(_PROBCUT_RET_TY, _PROBCUT_ARG_TYS)
_call_probcut_sym = make_direct_sym_caller("chess_fn_try_probcut", _PROBCUT_RET_TY, _PROBCUT_ARG_TYS)


@njit_sig(_PROBCUT_RET_TY(*_PROBCUT_ARG_TYS), fn_slot=FN_PROBCUT, fn_sym="chess_fn_try_probcut", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _try_probcut_raw(pb_ptr, ob_ptr, gs_ptr, search_context, depth, beta, ply, excluded_move, probcut_r, probcut_beta, static_score, cut_node, tt_pv, tt_key, cached_pinned_white, cached_pinned_black):
    """Out-of-line Step 12 ProbCut capture loop."""
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    ptrs = _ptrs(search_context)
    ss, stop_ptr, undo_ptr = _ctx_ss(ptrs), int_to_ptr(ptrs[RP_STOP], np.uint8), ptrs[RP_UNDO]
    pc_move_count, pc_pinned_w, pc_pinned_b = _call_probcut_prep_sym(pb_ptr, ob_ptr, gs_ptr, search_context, np.int32(ply), np.uint16(excluded_move), np.int32(probcut_beta), np.int32(static_score), np.uint64(cached_pinned_white), np.uint64(cached_pinned_black))
    pc_moves = int_to_ptr(ptrs[RP_MOVES] + np.int64(ply) * np.int64(512), np.uint16)
    add_n = add_qn = add_th = np.uint64(0)
    for i in range(pc_move_count):
        pc_move = pc_moves[i]
        pc_orig_side = game_state[0]
        pc_moved_raw, pc_cap_raw = _call_make_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, pc_move, undo_ptr, np.int64(ply))
        pc_kbb = piece_bbs[5] if (1 - game_state[0]) == 0 else piece_bbs[11]
        pc_score, pc_ran_search = np.int32(-INFINITY), False
        if not _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(get_lsb_index(pc_kbb) if pc_kbb else 0), occupancy_bbs[2], np.int64(game_state[0])):
            if ptrs[RP_NNUE_ACTIVE] != 0:
                nnue_record_move_dirty_raw(gs_ptr, pc_move, pc_moved_raw, pc_cap_raw, ply, search_context)
            pc_q_score, pc_q_nodes = _call_qs_sym(pb_ptr, ob_ptr, gs_ptr, _i32(-probcut_beta), _i32(-probcut_beta + 1), _i32(ply + 1), search_context, _i32(0), _b_false())
            add_qn += pc_q_nodes
            if stop_ptr[0] == 0 and (-pc_q_score) >= probcut_beta:
                sv_pm, sv_pp = ss[ply]['move'], ss[ply]['piece']
                ss[ply]['move'], ss[ply]['piece'] = pc_move, pc_moved_raw + (6 if (pc_moved_raw != -1 and pc_orig_side == BLACK) else 0)
                ss[ply + 1]['reduction'] = 0
                res_pc = _call_search(_fn_addr(search_context, FN_SEARCH), pb_ptr, ob_ptr, gs_ptr, _i32(depth - probcut_r), _i32(-probcut_beta), _i32(-probcut_beta + 1), search_context, _i32(ply + 1), _u16(NO_MOVE), _b_false(), not cut_node)
                ss[ply]['move'], ss[ply]['piece'] = sv_pm, sv_pp
                pc_score, pc_ran_search = -res_pc[0], True
                add_n += res_pc[2]
                add_qn += res_pc[3]
                add_th += res_pc[4]
        _call_unmake_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, pc_move, undo_ptr, np.int64(ply))
        if stop_ptr[0] != 0: return True, np.int32(0), NO_MOVE, add_n, add_qn, add_th, pc_pinned_w, pc_pinned_b
        if pc_ran_search and pc_score >= probcut_beta:
            probcut_ret = pc_score - (probcut_beta - beta)
            if is_win(probcut_ret) or is_decisive(probcut_ret): probcut_ret = beta
            _call_store_tt_sym(ptrs[RP_TT], ptrs[RP_TT_LEN], tt_key, int(_i32(max(1, depth - probcut_r + 1))), int(_score_to_tt(probcut_ret, ply)), np.int16(32767), TT_FLAG_BETA, np.uint16(pc_move), np.uint8(ptrs[RP_TT_GEN]), bool(tt_pv))
            return True, np.int32(probcut_ret), np.uint16(pc_move), add_n, add_qn, add_th, pc_pinned_w, pc_pinned_b
    return False, np.int32(0), NO_MOVE, add_n, add_qn, add_th, pc_pinned_w, pc_pinned_b


_SINGULAR_RET_TY = numba.types.Tuple([numba.boolean, numba.int32, numba.int32, numba.uint64, numba.uint64, numba.uint64])
_SINGULAR_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int64, numba.int32, numba.int32, numba.int32, numba.uint16, numba.int32, numba.boolean, numba.boolean, numba.boolean)
_call_singular = make_indirect_caller(_SINGULAR_RET_TY, _SINGULAR_ARG_TYS)
_call_singular_sym = make_direct_sym_caller("chess_fn_try_singular", _SINGULAR_RET_TY, _SINGULAR_ARG_TYS)


@njit_sig(_SINGULAR_RET_TY(*_SINGULAR_ARG_TYS), fn_slot=FN_SINGULAR, fn_sym="chess_fn_try_singular", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _try_singular_ext_raw(pb_ptr, ob_ptr, gs_ptr, search_context, depth, beta, ply, tt_move, se_tt_score, is_pv, tt_pv, cut_node):
    """Out-of-line singular extension & multi-cut exclusion search."""
    ptrs = _ptrs(search_context)
    ss, pv_p, stop_ptr = _ctx_ss(ptrs), int_to_ptr(ptrs[RP_PV], np.uint16), int_to_ptr(ptrs[RP_STOP], np.uint8)
    t = _ctx_tune(ptrs)
    exclusion_beta = se_tt_score - ((int(t[TUNE_SINGULAR_MARGIN_BASE]) + (int(t[TUNE_SINGULAR_TTPV_BONUS]) if (tt_pv and not is_pv) else 0)) * depth // SINGULAR_MARGIN_DIV)
    s_mp_stage, s_mp_idx, s_mp_cap, s_mp_qui = ss[ply]['mp_stage'], ss[ply]['mp_current_idx'], ss[ply]['mp_captures_end'], ss[ply]['mp_quiets_end']
    s_mp_bc, s_mp_bi, s_se, s_tth, s_ttpv = ss[ply]['mp_bad_captures_count'], ss[ply]['mp_bad_captures_idx'], ss[ply]['static_eval'], ss[ply]['tt_hit'], ss[ply]['tt_pv']
    s_red, s_cc = ss[ply]['reduction'], ss[ply]['cutoff_cnt']
    s_cc1 = ss[ply + 1]['cutoff_cnt'] if (ply + 1 < MAX_PLY) else np.int32(0)
    s_cc2 = ss[ply + 2]['cutoff_cnt'] if (ply + 2 < MAX_PLY) else np.int32(0)
    ss[ply]['reduction'] = 0
    ns = _ns_ptr(ptrs, ply)
    sv0, sv1, sv2, sv3, sv4, sv5, sv6 = ns[0], ns[1], ns[2], ns[3], ns[4], ns[5], ns[6]
    sv7, sv8, sv9, sv10, sv11, sv12, sv13 = ns[7], ns[8], ns[9], ns[10], ns[11], ns[12], ns[13]
    sv14, sv15, sv16, sv17, sv18, sv19, sv20 = ns[14], ns[15], ns[16], ns[17], ns[18], ns[19], ns[20]
    res_ex = _call_search(_fn_addr(search_context, FN_SEARCH), pb_ptr, ob_ptr, gs_ptr, _i32((depth - 1) // 2), _i32(exclusion_beta - 1), _i32(exclusion_beta), search_context, _i32(ply), _u16(tt_move), _b_false(), cut_node)
    ns[0], ns[1], ns[2], ns[3], ns[4], ns[5], ns[6] = sv0, sv1, sv2, sv3, sv4, sv5, sv6
    ns[7], ns[8], ns[9], ns[10], ns[11], ns[12], ns[13] = sv7, sv8, sv9, sv10, sv11, sv12, sv13
    ns[14], ns[15], ns[16], ns[17], ns[18], ns[19], ns[20] = sv14, sv15, sv16, sv17, sv18, sv19, sv20
    exclusion_score = res_ex[0]
    add_n, add_qn, add_th = res_ex[2], res_ex[3], res_ex[4]
    ss[ply]['mp_stage'], ss[ply]['mp_current_idx'], ss[ply]['mp_captures_end'], ss[ply]['mp_quiets_end'] = s_mp_stage, s_mp_idx, s_mp_cap, s_mp_qui
    ss[ply]['mp_bad_captures_count'], ss[ply]['mp_bad_captures_idx'], ss[ply]['static_eval'], ss[ply]['tt_hit'], ss[ply]['tt_pv'] = s_mp_bc, s_mp_bi, s_se, s_tth, s_ttpv
    ss[ply]['reduction'], ss[ply]['cutoff_cnt'] = s_red, s_cc
    if ply + 1 < MAX_PLY: ss[ply + 1]['cutoff_cnt'] = s_cc1
    if ply + 2 < MAX_PLY: ss[ply + 2]['cutoff_cnt'] = s_cc2
    pv_p[ply * MAX_PLY + ply] = NO_MOVE
    if stop_ptr[0] != 0: return True, np.int32(0), np.int32(0), add_n, add_qn, add_th
    if exclusion_score >= beta and not is_win(exclusion_score) and not is_decisive(exclusion_score):
        return True, np.int32(exclusion_score), np.int32(0), add_n, add_qn, add_th
    ext = 0
    if exclusion_score < exclusion_beta:
        ext = 2 if (not is_pv and depth >= SINGULAR_DOUBLE_EXT_MIN_DEPTH and exclusion_score < exclusion_beta - SINGULAR_DOUBLE_EXT_MULTIPLIER * depth) else 1
    elif not is_pv and (se_tt_score >= beta or cut_node or se_tt_score <= exclusion_score):
        ext = -1
    return False, np.int32(0), np.int32(ext), add_n, add_qn, add_th


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def _is_root_excluded_raw(ptrs, move):
    cnt = int(int_to_ptr(ptrs[RP_EVAL_SCRATCH], np.uint64)[ROOT_EXCL_COUNT_IDX])
    if cnt <= 0:
        return False
    excl_p = int_to_ptr(ptrs[RP_EVAL_SCRATCH] + np.int64(ROOT_EXCL_MOVES_BYTE_OFF), np.uint16)
    m_u16 = np.uint16(move)
    for i in range(cnt):
        if excl_p[i] == m_u16:
            return True
    return False


_PRELOOP_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int32, numba.int32, numba.int32, numba.int64, numba.int32, numba.uint16, numba.boolean, numba.boolean)
_call_preloop_prune_sym = make_direct_sym_caller("chess_fn_preloop_prune", numba.int32, _PRELOOP_ARG_TYS)


@njit_sig(numba.int32(*_PRELOOP_ARG_TYS), fn_sym="chess_fn_preloop_prune", defer=True, cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _search_preloop_prune_raw(pb_ptr, ob_ptr, gs_ptr, depth, alpha, beta, search_context, ply, excluded_move, is_pv, cut_node):
    """Out-of-line pre-loop node setup, TT probe/cutoff, eval, and pruning (returns 1 on early cutoff)."""
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    ptrs = _ptrs(search_context)
    ss, ns = _ctx_ss(ptrs), _ns_ptr(ptrs, ply)
    pv_p = int_to_ptr(ptrs[RP_PV], np.uint16)
    stop_ptr, nodes_arr_ptr = int_to_ptr(ptrs[RP_STOP], np.uint8), int_to_ptr(ptrs[RP_NODES_ARR], np.uint64)
    nodes_searched, quiescence_nodes, tt_hits = np.uint64(1), np.uint64(0), np.uint64(0)
    nodes_u64 = np.uint64(ptrs[RP_NODES_SEARCHED]) + np.uint64(1)
    ptrs[RP_NODES_SEARCHED] = np.int64(nodes_u64)
    is_exclusion_search = excluded_move != NO_MOVE
    if ply >= MAX_PLY - 1:
        eval_score, _, _ = _eval_for_search_raw(pb_ptr, ob_ptr, gs_ptr, np.int32(ply), False, search_context)
        return _preloop_ret(ns, eval_score, NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
    if ply == 0:
        ss[0]['cutoff_cnt'] = 0
        ss[1]['cutoff_cnt'] = 0
    if ply + 2 < MAX_PLY:
        ss[ply + 2]['cutoff_cnt'] = 0
    if ply == 0 and stop_ptr[0] != 0:
        return _preloop_ret(ns, 0, NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
    if (nodes_u64 & STOP_CHECK_MASK) == 0:
        nodes_arr_ptr[0] = nodes_u64
        node_budget = nodes_arr_ptr[1]
        if node_budget > 0 and nodes_u64 >= node_budget:
            stop_ptr[0] = np.uint8(1)
        if stop_ptr[0] != 0:
            return _preloop_ret(ns, 0, NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
    pv_p[ply * MAX_PLY + ply] = NO_MOVE
    if ENABLE_MATE_DISTANCE_PRUNING and ply > 0:
        alpha, beta = max(alpha, -MATE_SCORE + ply), min(beta, MATE_SCORE - ply - 1)
        if alpha >= beta:
            return _preloop_ret(ns, alpha, NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
    zobrist_key, halfmove_clock = game_state[4], int(game_state[3])
    ss[ply]['ply_hash'] = zobrist_key
    int_to_ptr(ptrs[RP_EVAL_SCRATCH], np.uint64)[ply] = zobrist_key
    if ply > 0:
        # _is_repetition_raw(
        if halfmove_clock >= 2 and _fast_is_repetition_raw(zobrist_key, np.int32(halfmove_clock), np.int32(ply), search_context):
            return _preloop_ret(ns, 0, NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
        if halfmove_clock >= FIFTY_MOVE_RULE_LIMIT or not has_sufficient_material_raw(pb_ptr):
            if not _is_in_check_raw(pb_ptr, ob_ptr, gs_ptr):
                return _preloop_ret(ns, 0, NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
        if (not is_exclusion_search and alpha < 0 and halfmove_clock >= 3 and _call_has_up_rep_sym(ob_ptr, game_state[0], zobrist_key, np.int32(halfmove_clock), np.int32(ply), search_context)):
            alpha = np.int32(0)
            if alpha >= beta:
                return _preloop_ret(ns, 0, NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
    original_alpha, pawn_key_idx = alpha, game_state[PAWN_KEY_INDEX] & PAWN_HISTORY_MASK
    tt_key = get_tt_key(zobrist_key, halfmove_clock)
    tt_flag, tt_depth, tt_score_raw, tt_static_eval_raw, tt_is_pv, tt_move_raw = probe_tt_snapshot_raw(ptrs[RP_TT], ptrs[RP_TT_LEN], tt_key)
    tt_hit = tt_flag != TT_FLAG_NONE
    tt_score_raw = np.int32(min(max(tt_score_raw, -MATE_SCORE), MATE_SCORE))
    tt_is_pv = bool(tt_is_pv) if tt_hit else False
    tt_move = tt_move_raw if tt_hit else NO_MOVE
    is_root_partial = (ply == 0) and (int(int_to_ptr(ptrs[RP_EVAL_SCRATCH], np.uint64)[ROOT_EXCL_COUNT_IDX]) > 0)
    if is_root_partial and tt_move != NO_MOVE and _is_root_excluded_raw(ptrs, tt_move):
        tt_move = NO_MOVE
    if ply == 0 and tt_move == NO_MOVE and ptrs[RP_LIPV_LEN] > 0:
        lipv0 = int_to_ptr(ptrs[RP_LIPV], np.uint16)[0]
        if (not is_root_partial) or (not _is_root_excluded_raw(ptrs, lipv0)):
            tt_move = lipv0
    ss[ply]['tt_hit'] = tt_hit
    tt_pv = ss[ply]['tt_pv'] if is_exclusion_search else (is_pv or (tt_hit and tt_is_pv))
    ss[ply]['tt_pv'] = tt_pv
    tt_capture = False
    if tt_hit:
        if tt_move != NO_MOVE:
            tt_capture = ((occupancy_bbs[1 - game_state[0]] & (np.uint64(1) << np.uint64(get_to_square(tt_move)))) != 0) or (get_special_move_flag(tt_move) == SPECIAL_MOVE_FLAG_EN_PASSANT)
        if ply > 0 and not is_pv and not is_exclusion_search and halfmove_clock < TT_CUTOFF_HALFMOVE_MAX:
            tt_score = _value_from_tt(tt_score_raw, ply, halfmove_clock)
            if tt_depth >= depth + (0 if tt_score <= beta else 1):
                tt_score_ge_beta = tt_score >= beta
                if (cut_node == tt_score_ge_beta) or depth > TT_CONSISTENCY_MIN_DEPTH:
                    if (tt_flag == TT_FLAG_EXACT or (tt_flag == TT_FLAG_ALPHA and tt_score <= alpha) or (tt_flag == TT_FLAG_BETA and tt_score >= beta)):
                        run_cutoff = True
                        if depth >= TT_DEEP_VERIFY_DEPTH and tt_move != NO_MOVE and abs(tt_score) < MATE_IN_MAX_PLY:
                            run_cutoff = _call_tt_verify_sym(pb_ptr, ob_ptr, gs_ptr, search_context, np.uint16(tt_move), np.int32(ply), np.int32(beta), bool(tt_score_ge_beta))
                        if run_cutoff:
                            tt_hits += np.uint64(1)
                            if tt_flag == TT_FLAG_BETA and tt_score >= beta and tt_move != NO_MOVE:
                                _call_tt_fh_sym(pb_ptr, ob_ptr, gs_ptr, search_context, np.uint16(tt_move), np.int32(depth), np.int32(ply), np.uint64(pawn_key_idx))
                            return _preloop_ret(ns, tt_score, tt_move, nodes_searched, quiescence_nodes, tt_hits)
                if depth > TT_PENALIZE_MIN_DEPTH and tt_flag == (TT_FLAG_ALPHA if tt_score >= beta else TT_FLAG_BETA):
                    _call_penalize_tt_sym(ptrs[RP_TT], ptrs[RP_TT_LEN], tt_key, 1)
    is_currently_in_check = _is_in_check_raw(pb_ptr, ob_ptr, gs_ptr)
    static_score = tt_refined_eval = raw_static_eval = np.int32(-INFINITY)
    improving = static_eval_is_full = False
    cached_pinned_white = cached_pinned_black = PINNED_UNCOMPUTED_SENTINEL
    if not is_currently_in_check:
        if tt_hit and tt_static_eval_raw != 32767:
            raw_static_eval = np.int32(tt_static_eval_raw)
            static_eval_is_full = True
        else:
            raw_static_eval, cached_pinned_white, cached_pinned_black = _eval_for_search_raw(
                pb_ptr, ob_ptr, gs_ptr, np.int32(ply), False, search_context
            )
            static_eval_is_full = True
        static_score = tt_refined_eval = _apply_corr_inline_raw(gs_ptr, search_context, np.int32(raw_static_eval), np.int32(ply))
        if tt_hit and not is_exclusion_search:
            tt_score_adj = _value_from_tt(tt_score_raw, ply, halfmove_clock)
            if tt_depth >= max(1, depth - 2) and abs(tt_score_adj) < MATE_IN_MAX_PLY:
                if (tt_flag == TT_FLAG_BETA and tt_score_adj > tt_refined_eval) or (tt_flag == TT_FLAG_ALPHA and tt_score_adj < tt_refined_eval) or (tt_flag == TT_FLAG_EXACT and tt_depth >= depth):
                    tt_refined_eval = tt_score_adj
        ss[ply]['static_eval'] = static_score
        if ply >= 2:
            ref_eval = ss[ply - 2]['static_eval']
            if ref_eval == -INFINITY and ply >= 4:
                ref_eval = ss[ply - 4]['static_eval']
            if ref_eval != -INFINITY and static_score > ref_eval:
                improving = True
    else:
        ss[ply]['static_eval'] = -INFINITY
    if not is_currently_in_check and ply > 0:
        parent_eval = ss[ply - 1]['static_eval']
        if static_score != -INFINITY and parent_eval != -INFINITY:
            prior_red = ss[ply]['reduction']
            if prior_red >= HINDSIGHT_REDUCE_MIN_PRIOR and not (static_score > -parent_eval):
                depth += 1
            if prior_red >= HINDSIGHT_INCREASE_MIN_PRIOR and depth >= 2 and static_score + parent_eval > HINDSIGHT_EVAL_SUM_MARGIN:
                depth -= 1
    dissonance = 0
    if tt_hit and not is_currently_in_check and static_score != -INFINITY and tt_depth >= depth - DISSONANCE_TT_DEPTH_SLACK:
        tt_score_d = _value_from_tt(tt_score_raw, ply, halfmove_clock)
        if abs(tt_score_d) < MATE_IN_MAX_PLY and abs(static_score) < MATE_IN_MAX_PLY:
            dissonance = abs(tt_score_d - static_score)
    side_non_pawn_count = np.int32(0)
    if not is_currently_in_check:
        stm_off = 0 if game_state[0] == WHITE else 6
        side_non_pawn_count = count_bits(piece_bbs[stm_off + KNIGHT] | piece_bbs[stm_off + BISHOP] | piece_bbs[stm_off + ROOK] | piece_bbs[stm_off + QUEEN])
    t = _ctx_tune(ptrs)
    if not is_currently_in_check and not is_pv and not is_exclusion_search:
        if depth <= RAZORING_MAX_DEPTH and not is_win(tt_refined_eval) and not is_loss(alpha) and abs(alpha) < VALUE_KNOWN_WIN and tt_refined_eval < alpha - int(t[TUNE_RAZOR_COEFF]) * depth * depth:
            pv_p[ply * MAX_PLY + ply] = NO_MOVE
            razor_score, child_q_nodes = _call_qs_sym(pb_ptr, ob_ptr, gs_ptr, np.int32(alpha), np.int32(beta), np.int32(ply), search_context, _i32(0), _b_false())
            return _preloop_ret(ns, razor_score, NO_MOVE, nodes_searched, quiescence_nodes + child_q_nodes, tt_hits)
        if depth <= int(t[TUNE_RFP_MAX_DEPTH]) and not tt_pv and (tt_move == NO_MOVE or tt_capture) and not is_win(tt_refined_eval) and not is_loss(beta):
            rfp_margin = (int(t[TUNE_RFP_MULT]) + (int(t[TUNE_RFP_NO_TT_PENALTY]) if not tt_hit else 0)) * max(0, depth - (1 if improving else 0))
            if tt_refined_eval - rfp_margin >= beta:
                w_beta = np.int64(t[TUNE_RFP_BLEND_BETA])
                rfp_val = np.int32(trunc_div(w_beta * np.int64(beta) + (np.int64(1024) - w_beta) * np.int64(tt_refined_eval), np.int64(1024)))
                return _preloop_ret(ns, rfp_val, NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
    # Step 10. Null move search
    if (cut_node and not is_exclusion_search and depth >= NMP_MIN_DEPTH and not is_currently_in_check
            and not (ply > 0 and ss[ply - 1]['move'] == NO_MOVE) and side_non_pawn_count >= NMP_MIN_SIDE_NON_PAWNS
            and ply >= ptrs[RP_NMP_MIN_PLY] and beta >= NMP_BETA_FLOOR):
        nmp_threshold = beta - int(t[TUNE_NMP_DEPTH_COEF]) * depth - int(t[TUNE_NMP_IMP_COEF]) * (1 if improving else 0) + int(t[TUNE_NMP_BASE])
        if max(static_score, tt_refined_eval) >= nmp_threshold and static_score >= nmp_threshold and not is_win(static_score):
            nmp_hit, nmp_val, nmp_n, nmp_qn, nmp_th = _call_nmp_sym(pb_ptr, ob_ptr, gs_ptr, search_context, np.int32(depth), np.int32(beta), np.int32(ply), np.int32(static_score), bool(cut_node))
            nodes_searched += nmp_n
            quiescence_nodes += nmp_qn
            tt_hits += nmp_th
            if nmp_hit:
                return _preloop_ret(ns, nmp_val, NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
    if not is_currently_in_check and static_score != -INFINITY and static_score >= beta:
        improving = True
    if tt_move == NO_MOVE and ENABLE_IIR and not is_exclusion_search and not is_root_partial and not is_currently_in_check and depth >= IIR_MIN_DEPTH:
        depth -= 1
    # Step 12. ProbCut
    probcut_r = PROBCUT_R_IMPROVING if improving else PROBCUT_R_NOT_IMPROVING
    if (not is_pv and ply > 0 and not is_exclusion_search and depth >= probcut_r + 1
            and abs(beta) < MATE_IN_MAX_PLY and abs(beta) < VALUE_KNOWN_WIN
            and not is_currently_in_check and not is_win(static_score) and not is_loss(beta)):
        # --- TT-based ProbCut Shortcut
        if ENABLE_PROBCUT_TT_SHORTCUT and ply > 0 and tt_hit:
            probcut_beta_s12 = beta + PROBCUT_TT_SHORTCUT_MARGIN
            if (tt_flag == TT_FLAG_BETA or tt_flag == TT_FLAG_EXACT) and tt_depth >= depth - probcut_r:
                tt_score_s12 = _value_from_tt(tt_score_raw, ply, halfmove_clock)
                if tt_score_s12 >= probcut_beta_s12 and not is_decisive(tt_score_s12) and not is_win(tt_score_s12):
                    pv_p[ply * MAX_PLY + ply] = NO_MOVE
                    return _preloop_ret(ns, probcut_beta_s12, tt_move, nodes_searched, quiescence_nodes, tt_hits + np.uint64(1))
        probcut_beta, skip_probcut = beta + int(t[TUNE_PROBCUT_MARGIN]), False
        if tt_hit and (tt_flag == TT_FLAG_ALPHA or tt_flag == TT_FLAG_EXACT) and tt_depth >= depth - probcut_r:
            if _value_from_tt(tt_score_raw, ply, halfmove_clock) < probcut_beta:
                skip_probcut = True
        if not skip_probcut:
            pc_hit, pc_val, pc_mv, pc_n, pc_qn, pc_th, cached_pinned_white, cached_pinned_black = _call_probcut_sym(pb_ptr, ob_ptr, gs_ptr, search_context, np.int32(depth), np.int32(beta), np.int32(ply), np.uint16(excluded_move), np.int32(probcut_r), np.int32(probcut_beta), np.int32(static_score), bool(cut_node), bool(tt_pv), np.uint64(tt_key), np.uint64(cached_pinned_white), np.uint64(cached_pinned_black))
            nodes_searched += pc_n
            quiescence_nodes += pc_qn
            tt_hits += pc_th
            if pc_hit:
                return _preloop_ret(ns, pc_val, pc_mv, nodes_searched, quiescence_nodes, tt_hits)
    counter_p = int_to_ptr(ptrs[RP_COUNTER], np.uint16)
    counter_move = counter_p[int(ss[ply - 1]['piece']) * 64 + int(get_to_square(ss[ply - 1]['move']))] if (ply > 0 and ss[ply - 1]['move'] != NO_MOVE and ss[ply - 1]['piece'] != -1) else NO_MOVE
    safe_ply, killers_p = min(ply, MAX_PLY - 1), int_to_ptr(ptrs[RP_KILLER], np.uint16)
    killer_1, killer_2 = killers_p[safe_ply * 2], killers_p[safe_ply * 2 + 1]
    side_to_move_s, opponent_side_s = game_state[0], np.uint8(1 - game_state[0])
    if cached_pinned_white != PINNED_UNCOMPUTED_SENTINEL:
        pinned_white, pinned_black, their_pin_ready = cached_pinned_white, cached_pinned_black, True
    else:
        if side_to_move_s == WHITE:
            pinned_white, pinned_black = _call_get_pinned_sym(pb_ptr, ob_ptr, WHITE), np.uint64(0)
        else:
            pinned_white, pinned_black = np.uint64(0), _call_get_pinned_sym(pb_ptr, ob_ptr, BLACK)
        their_pin_ready = False
    our_king_bb_s = piece_bbs[5] if side_to_move_s == WHITE else piece_bbs[11]
    our_king_sq_s = get_lsb_index(our_king_bb_s) if our_king_bb_s else np.int8(0)
    main_evasion_targets_s, main_checker_count_s = np.uint64(0), np.int32(0)
    if is_currently_in_check:
        main_checker_count_s, main_evasion_targets_s = _call_evasion_info_sym(pb_ptr, occupancy_bbs[2], np.int64(our_king_sq_s), np.int64(opponent_side_s))

    ns[0], ns[1], ns[2], ns[3] = pinned_white, pinned_black, pawn_key_idx, main_evasion_targets_s
    ns[4], ns[5], ns[6], ns[7], ns[8], ns[9], ns[10] = np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0)
    ns[11] = tt_key
    ns[12] = np.uint64(tt_move) | (np.uint64(excluded_move) << np.uint64(16)) | (np.uint64(killer_1) << np.uint64(32)) | (np.uint64(killer_2) << np.uint64(48))
    flags_u64 = (
        (_NSF_IN_CHECK if is_currently_in_check else np.uint64(0))
        | (_NSF_IS_PV if is_pv else np.uint64(0))
        | (_NSF_CUT_NODE if cut_node else np.uint64(0))
        | (_NSF_TT_HIT if tt_hit else np.uint64(0))
        | (_NSF_TT_PV if tt_pv else np.uint64(0))
        | (_NSF_TT_CAPTURE if tt_capture else np.uint64(0))
        | (_NSF_IMPROVING if improving else np.uint64(0))
        | (_NSF_STATIC_FULL if static_eval_is_full else np.uint64(0))
        | (_NSF_EXCLUSION if is_exclusion_search else np.uint64(0))
        | (_NSF_THEIR_PIN_READY if their_pin_ready else np.uint64(0))
    )
    ns[13] = np.uint64(counter_move) | (np.uint64(np.uint8(side_to_move_s)) << np.uint64(16)) | (np.uint64(np.uint16(main_checker_count_s)) << np.uint64(32)) | (flags_u64 << np.uint64(48))
    ns[14] = _pack_i32(tt_score_raw, tt_depth)
    ns[15] = _pack_i32(tt_flag, halfmove_clock)
    ns[16] = _pack_i32(static_score, raw_static_eval)
    ns[17] = _pack_i32(tt_refined_eval, dissonance)
    ns[18] = _pack_i32(side_non_pawn_count, depth)
    ns[19] = _pack_i32(original_alpha, alpha)
    ns[20] = _pack_i32(beta, 0)
    ns[22], ns[23], ns[24] = nodes_searched, quiescence_nodes, tt_hits
    return np.int32(0)


_RESEARCH_RET_TY = numba.types.Tuple([numba.int32, numba.uint64, numba.uint64, numba.uint64])
_RESEARCH_ARG_TYS = (
    numba.int64, numba.int64, numba.int64, numba.int64,
    numba.int32, numba.int32, numba.int32, numba.int32,
    numba.int32, numba.int32, numba.int32, numba.boolean, numba.boolean,
)
_call_search_research_sym = make_direct_sym_caller("chess_fn_search_research", _RESEARCH_RET_TY, _RESEARCH_ARG_TYS)


@njit_sig(_RESEARCH_RET_TY(*_RESEARCH_ARG_TYS), fn_sym="chess_fn_search_research", defer=True, cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _search_lmr_research_raw(pb_ptr, ob_ptr, gs_ptr, search_context, ply, search_depth, alpha, beta, evaluation, max_eval, lmr, is_pv, cut_node):
    """Out-of-line LMR confirmation & full-window PV re-search helper."""
    ptrs = _ptrs(search_context)
    ss, stop_ptr = _ctx_ss(ptrs), int_to_ptr(ptrs[RP_STOP], np.uint8)
    pv_p = int_to_ptr(ptrs[RP_PV], np.uint16)
    add_n = add_qn = add_th = np.uint64(0)
    do_full_pv_search, adjusted_depth = (is_pv and evaluation < beta), search_depth
    if lmr > 0:
        lmr_depth = search_depth - lmr
        do_deeper = (lmr_depth < search_depth) and (evaluation > max_eval + LMR_RESEARCH_DEEPER_MARGIN)
        do_shallower = evaluation < max_eval + LMR_RESEARCH_SHALLOWER_MARGIN
        adjusted_depth = max(1, min(search_depth + (1 if do_deeper else 0) - (1 if do_shallower else 0), search_depth + 1))
        if adjusted_depth > lmr_depth:
            ss[ply + 1]['reduction'] = 0
            res = _call_search(_fn_addr(search_context, FN_SEARCH), pb_ptr, ob_ptr, gs_ptr, _i32(adjusted_depth), _i32(-alpha - 1), _i32(-alpha), search_context, _i32(ply + 1), _u16(NO_MOVE), _b_false(), not cut_node)
            evaluation = -res[0]
            add_n += res[2]
            add_qn += res[3]
            add_th += res[4]
        do_full_pv_search = is_pv and evaluation > alpha and evaluation < beta
    if stop_ptr[0] == 0 and do_full_pv_search:
        ss[ply + 1]['reduction'] = 0
        if adjusted_depth <= 0:
            if ply + 1 < MAX_PLY:
                pv_p[(ply + 1) * MAX_PLY + (ply + 1)] = NO_MOVE
            q_sc, q_n = _call_qs_sym(pb_ptr, ob_ptr, gs_ptr, _i32(-beta), _i32(-alpha), _i32(ply + 1), search_context, _i32(0), bool(is_pv))
            evaluation = -q_sc
            add_qn += q_n
        else:
            res = _call_search(_fn_addr(search_context, FN_SEARCH), pb_ptr, ob_ptr, gs_ptr, _i32(adjusted_depth), _i32(-beta), _i32(-alpha), search_context, _i32(ply + 1), _u16(NO_MOVE), is_pv, _b_false())
            evaluation = -res[0]
            add_n += res[2]
            add_qn += res[3]
            add_th += res[4]
    return np.int32(evaluation), add_n, add_qn, add_th


_FINALIZE_RET_TY = numba.types.Tuple([numba.int32, numba.uint16])
_FINALIZE_ARG_TYS = (
    numba.int64, numba.int64, numba.int64, numba.int64, numba.int32, numba.int32,
    numba.int32, numba.int32, numba.int32, numba.uint16, numba.boolean,
    numba.int8, numba.int8, numba.int32, numba.int32, numba.boolean, numba.uint16,
)
_call_search_finalize_sym = make_direct_sym_caller("chess_fn_search_finalize", _FINALIZE_RET_TY, _FINALIZE_ARG_TYS)


@njit_sig(_FINALIZE_RET_TY(*_FINALIZE_ARG_TYS), fn_sym="chess_fn_search_finalize", defer=True, cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _search_finalize_node_raw(
    pb_ptr, ob_ptr, gs_ptr, search_context, ply, alpha,
    legal_moves_tried, pruned_moves, max_eval, best_move, best_is_capture,
    best_moved_piece, best_victim_type, quiet_moves_tried_count, capture_moves_tried_count,
    root_cand_valid, root_cand_move,
):
    """Out-of-line terminal check, fail-high smoothing, post-search history update, and TT store."""
    ptrs = _ptrs(search_context)
    ss, ns = _ctx_ss(ptrs), _ns_ptr(ptrs, ply)
    w13, tt_key = ns[13], ns[11]
    flags = w13 >> np.uint64(48)
    is_currently_in_check = (flags & _NSF_IN_CHECK) != np.uint64(0)
    tt_pv = (flags & _NSF_TT_PV) != np.uint64(0)
    static_eval_is_full = (flags & _NSF_STATIC_FULL) != np.uint64(0)
    is_exclusion_search = (flags & _NSF_EXCLUSION) != np.uint64(0)
    if (ply == 0) and (int(int_to_ptr(ptrs[RP_EVAL_SCRATCH], np.uint64)[ROOT_EXCL_COUNT_IDX]) > 0):
        is_exclusion_search = True
    raw_static_eval = _unpack_hi_i32(ns[16])
    depth = _unpack_hi_i32(ns[18])
    original_alpha = _unpack_lo_i32(ns[19])
    beta = _unpack_lo_i32(ns[20])
    if legal_moves_tried == 0 and pruned_moves == 0:
        if is_exclusion_search:
            return np.int32(original_alpha), NO_MOVE
        if is_currently_in_check:
            return np.int32(-MATE_SCORE + ply), NO_MOVE
        return np.int32(0), NO_MOVE
    if max_eval == -INFINITY:
        max_eval = original_alpha
    if max_eval >= beta and abs(max_eval) < MATE_IN_MAX_PLY and abs(alpha) < MATE_IN_MAX_PLY:
        max_eval = np.int32(trunc_div(max_eval * depth + beta, depth + 1))
    final_flag = TT_FLAG_ALPHA if max_eval <= original_alpha else (TT_FLAG_BETA if max_eval >= beta else TT_FLAG_EXACT)
    if not is_exclusion_search and ((final_flag != TT_FLAG_ALPHA and best_move != NO_MOVE) or (final_flag == TT_FLAG_ALPHA and ply > 0 and legal_moves_tried > FAIL_LOW_MIN_LEGAL_MOVES) or (depth >= CORRECTION_HISTORY_UPDATE_DEPTH and not is_currently_in_check and abs(max_eval) < MATE_SCORE - MAX_PLY and raw_static_eval != -INFINITY)):
        raw_static_eval, static_eval_is_full = _call_post_heur_sym(pb_ptr, ob_ptr, gs_ptr, search_context, np.int32(ply), np.uint16(best_move), np.int32(final_flag), bool(best_is_capture), np.int32(best_moved_piece), np.int32(best_victim_type), np.int32(quiet_moves_tried_count), np.int32(capture_moves_tried_count), np.int32(legal_moves_tried), np.int32(max_eval))
    tt_score = max_eval
    tt_score = _score_to_tt(tt_score, ply)
    tt_static_eval_to_store = np.int16(32767)
    if static_eval_is_full and raw_static_eval != -INFINITY and abs(raw_static_eval) < MATE_SCORE - MAX_PLY:
        tt_static_eval_to_store = np.int16(raw_static_eval)
    if final_flag == TT_FLAG_ALPHA and ply > 0:
        tt_pv = tt_pv or ss[ply - 1]['tt_pv']
        ss[ply]['tt_pv'] = tt_pv
    if not is_exclusion_search:
        _call_store_tt_sym(ptrs[RP_TT], ptrs[RP_TT_LEN], tt_key, int(_i32(depth)), int(tt_score), tt_static_eval_to_store, int(final_flag), np.uint16(best_move), np.uint8(ptrs[RP_TT_GEN]), bool(tt_pv))
    ret_best_move = root_cand_move if (ply == 0 and root_cand_valid) else best_move
    return np.int32(max_eval), np.uint16(ret_best_move)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def _call_child_search_or_qs(pb_ptr, ob_ptr, gs_ptr, child_depth, a, b, search_context, child_ply, is_pv, cut_node, pv_p):
    """Dispatch depth<=0 child searches directly to QSearch without entering _search_raw."""
    if child_depth <= 0:
        if child_ply < MAX_PLY:
            pv_p[child_ply * MAX_PLY + child_ply] = NO_MOVE
        q_sc, q_n = _call_qs_sym(pb_ptr, ob_ptr, gs_ptr, _i32(a), _i32(b), _i32(child_ply), search_context, _i32(0), bool(is_pv))
        return np.int32(q_sc), NO_MOVE, np.uint64(0), q_n, np.uint64(0)
    return _search_raw(pb_ptr, ob_ptr, gs_ptr, _i32(child_depth), _i32(a), _i32(b), search_context, _i32(child_ply), _u16(NO_MOVE), bool(is_pv), bool(cut_node))


@njit_sig(search_return_type(*_SEARCH_ARG_TYS), fn_slot=FN_SEARCH, defer=True, cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _search_raw(pb_ptr, ob_ptr, gs_ptr, depth, alpha, beta, search_context, ply, excluded_move, is_pv, cut_node):
    """Zero-NRT recursive PVS/LMR alpha-beta node search reading preloop state from RP_NODE_STATE."""
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    ptrs = _ptrs(search_context)
    ss, ns = _ctx_ss(ptrs), _ns_ptr(ptrs, ply)
    pv_ptr, pv_p = ptrs[RP_PV], int_to_ptr(ptrs[RP_PV], np.uint16)
    stop_ptr = int_to_ptr(ptrs[RP_STOP], np.uint8)
    if depth <= 0 and ply > 0:
        if ply < MAX_PLY:
            pv_p[ply * MAX_PLY + ply] = NO_MOVE
        eval_score, q_nodes = _call_qs_sym(pb_ptr, ob_ptr, gs_ptr, np.int32(alpha), np.int32(beta), np.int32(ply), search_context, _i32(0), bool(is_pv))
        return (np.int32(eval_score), NO_MOVE, np.uint64(0), q_nodes, np.uint64(0))
    if _call_preloop_prune_sym(pb_ptr, ob_ptr, gs_ptr, depth, alpha, beta, search_context, ply, excluded_move, is_pv, cut_node) != 0:
        w21 = ns[21]
        return (_unpack_lo_i32(w21), np.uint16(np.uint32(w21 >> np.uint64(32))), ns[22], ns[23], ns[24])

    nodes_searched, quiescence_nodes, tt_hits = ns[22], ns[23], ns[24]
    pinned_white, pinned_black, pawn_key_idx, tt_key = ns[0], ns[1], ns[2], ns[11]
    w12, w13 = ns[12], ns[13]
    tt_move = np.uint16(w12)
    killer_1, killer_2 = np.uint16(w12 >> np.uint64(32)), np.uint16(w12 >> np.uint64(48))
    counter_move = np.uint16(w13)
    side_to_move_s = np.uint64(np.uint8(w13 >> np.uint64(16)))
    opponent_side_s = np.uint8(1 - side_to_move_s)
    flags = w13 >> np.uint64(48)
    is_currently_in_check = (flags & _NSF_IN_CHECK) != np.uint64(0)
    tt_hit = (flags & _NSF_TT_HIT) != np.uint64(0)
    tt_pv = (flags & _NSF_TT_PV) != np.uint64(0)
    tt_capture = (flags & _NSF_TT_CAPTURE) != np.uint64(0)
    improving = (flags & _NSF_IMPROVING) != np.uint64(0)
    static_eval_is_full = (flags & _NSF_STATIC_FULL) != np.uint64(0)
    is_exclusion_search = (flags & _NSF_EXCLUSION) != np.uint64(0)
    their_pin_ready = (flags & _NSF_THEIR_PIN_READY) != np.uint64(0)
    their_check_ready = False
    w14, w15, w16, w17, w18, w19 = ns[14], ns[15], ns[16], ns[17], ns[18], ns[19]
    tt_score_raw, tt_depth = _unpack_lo_i32(w14), _unpack_hi_i32(w14)
    tt_flag, halfmove_clock = _unpack_lo_i32(w15), _unpack_hi_i32(w15)
    static_score, raw_static_eval = _unpack_lo_i32(w16), _unpack_hi_i32(w16)
    tt_refined_eval, dissonance = _unpack_lo_i32(w17), _unpack_hi_i32(w17)
    side_non_pawn_count, depth = _unpack_lo_i32(w18), _unpack_hi_i32(w18)
    original_alpha, alpha = _unpack_lo_i32(w19), _unpack_hi_i32(w19)
    beta = _unpack_lo_i32(ns[20])

    undo_ptr, killers_p = ptrs[RP_UNDO], int_to_ptr(ptrs[RP_KILLER], np.uint16)
    our_king_bb_s = piece_bbs[5] if side_to_move_s == WHITE else piece_bbs[11]
    our_king_sq_s = get_lsb_index(our_king_bb_s) if our_king_bb_s else np.int8(0)
    pinned_us_s, all_occ_s = (pinned_white if side_to_move_s == WHITE else pinned_black), occupancy_bbs[2]
    their_king_bb_s, their_king_sq_s = np.uint64(0), np.int8(0)
    check_sq_pawn_s = check_sq_knight_s = check_sq_bishop_s = check_sq_rook_s = check_sq_queen_s = blockers_for_their_king_s = np.uint64(0)
    best_move, max_eval = NO_MOVE, np.int32(-INFINITY)
    root_cand_valid, root_cand_move, root_cand_score = False, NO_MOVE, np.int32(-INFINITY)
    best_moved_piece, best_is_capture, best_victim_type = np.int8(-1), False, np.int8(-1)
    quiet_move_counter = legal_moves_tried = searched_legal_moves = pruned_moves = quiet_moves_tried_count = capture_moves_tried_count = 0
    moves_row_p = int_to_ptr(ptrs[RP_MOVES] + np.int64(ply) * np.int64(512), np.uint16)
    scores_row_p = int_to_ptr(ptrs[RP_SCORES] + np.int64(ply) * np.int64(1024), np.int32)
    ss[ply]['mp_stage'] = STAGE_TT_MOVE
    ss[ply]['mp_current_idx'] = ss[ply]['mp_captures_end'] = ss[ply]['mp_quiets_end'] = ss[ply]['mp_bad_captures_count'] = ss[ply]['mp_bad_captures_idx'] = 0
    opponent_pieces_bb = occupancy_bbs[1] if side_to_move_s == 0 else occupancy_bbs[0]
    t_search = _ctx_tune(ptrs)
    lmp_raw = _ld_lmp_cnt(min(depth, MAX_PLY - 1))
    lmp_base = lmp_raw if improving else (lmp_raw >> 1)
    lmp_limit = max((lmp_base * int(t_search[TUNE_LMP_SCALE])) // 100, LMP_MIN_LIMIT)
    skip_quiets = False
    is_root_partial = (ply == 0) and (int(int_to_ptr(ptrs[RP_EVAL_SCRATCH], np.uint64)[ROOT_EXCL_COUNT_IDX]) > 0)
    while True:
        move, mp_st = NO_MOVE, ss[ply]['mp_stage']
        if mp_st == STAGE_TT_MOVE:
            if tt_move != NO_MOVE and tt_move != excluded_move and _call_is_pseudo_legal_sym(pb_ptr, ob_ptr, gs_ptr, tt_move):
                move = tt_move
            ss[ply]['mp_stage'] = STAGE_GEN_CAPTURES
        elif mp_st == STAGE_GEN_QUIETS and skip_quiets:
            mp_st = STAGE_BAD_CAPTURES
            ss[ply]['mp_stage'] = mp_st
        elif STAGE_GOOD_QUIETS <= mp_st <= STAGE_BAD_QUIETS:
            if mp_st == STAGE_GOOD_QUIETS:
                if not skip_quiets:
                    cur_q, end_q = ss[ply]['mp_current_idx'], ss[ply]['mp_quiets_end']
                    while cur_q < end_q and scores_row_p[cur_q] >= GOOD_QUIET_THRESHOLD:
                        cand_q = moves_row_p[cur_q]
                        cur_q += 1
                        if cand_q != tt_move and cand_q != excluded_move:
                            move = cand_q
                            break
                    ss[ply]['mp_current_idx'] = cur_q
                if move == NO_MOVE:
                    mp_st = STAGE_BAD_CAPTURES
                    ss[ply]['mp_stage'] = mp_st
            if move == NO_MOVE and mp_st == STAGE_BAD_CAPTURES:
                bc_i, bc_n = ss[ply]['mp_bad_captures_idx'], ss[ply]['mp_bad_captures_count']
                if bc_i < bc_n:
                    move = int_to_ptr(ptrs[RP_BAD_CAPS] + np.int64(ply) * np.int64(512), np.uint16)[bc_i]
                    ss[ply]['mp_bad_captures_idx'] = bc_i + 1
                else:
                    mp_st = STAGE_BAD_QUIETS
                    ss[ply]['mp_stage'] = mp_st
            if move == NO_MOVE and mp_st == STAGE_BAD_QUIETS:
                if skip_quiets:
                    ss[ply]['mp_stage'] = STAGE_DONE
                    break
                cur_bq, end_bq = ss[ply]['mp_current_idx'], ss[ply]['mp_quiets_end']
                while cur_bq < end_bq:
                    cand_bq = moves_row_p[cur_bq]
                    cur_bq += 1
                    if cand_bq != tt_move and cand_bq != excluded_move:
                        move = cand_bq
                        break
                ss[ply]['mp_current_idx'] = cur_bq
                if move == NO_MOVE:
                    ss[ply]['mp_stage'] = STAGE_DONE
                    break
        if move == NO_MOVE:
            if skip_quiets and ss[ply]['mp_stage'] == STAGE_BAD_CAPTURES:
                bc_i, bc_n = ss[ply]['mp_bad_captures_idx'], ss[ply]['mp_bad_captures_count']
                if bc_i < bc_n:
                    move = int_to_ptr(ptrs[RP_BAD_CAPS] + np.int64(ply) * np.int64(512), np.uint16)[bc_i]
                    ss[ply]['mp_bad_captures_idx'] = bc_i + 1
                else:
                    ss[ply]['mp_stage'] = STAGE_DONE
                    break
            else:
                move = _call_next_move_sym(pb_ptr, ob_ptr, gs_ptr, search_context, np.int32(ply))
        if move == NO_MOVE: break
        if is_root_partial and _is_root_excluded_raw(ptrs, move):
            continue
        # --- Pre-move checks for extensions and move type ---
        original_side, from_sq, to_sq, flag = side_to_move_s, get_from_square(move), get_to_square(move), get_special_move_flag(move)
        to_bb, from_bb = (np.uint64(1) << np.uint64(to_sq)), (np.uint64(1) << np.uint64(from_sq))
        is_capture = ((opponent_pieces_bb & to_bb) != 0) or (flag == SPECIAL_MOVE_FLAG_EN_PASSANT)
        is_promotion = flag == SPECIAL_MOVE_FLAG_PROMOTION
        is_pseudo_quiet = not is_capture and not is_promotion
        is_bad_capture = skip_post_legality_s = quiet_counted = False
        singular_extension = 0
        if not is_currently_in_check:
            if from_sq != our_king_sq_s and flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
                if (pinned_us_s & from_bb) and not (_ld_line_bb(from_sq, to_sq) & our_king_bb_s): continue
                skip_post_legality_s = True
            else:
                if not _call_special_legal_sym(pb_ptr, ob_ptr, np.int32(from_sq), np.int32(to_sq), np.int32(flag), np.int32(our_king_sq_s), np.uint64(our_king_bb_s), np.int32(opponent_side_s)):
                    continue
                skip_post_legality_s = True
        # --- NEW: Shallow Depth Pruning (SF19 Step 14/15: no depth cap; LMP triggers skip_quiets) ---
        if (ply > 0 and move != tt_move and side_non_pawn_count > 0 and not is_loss(max_eval)
                and not is_currently_in_check and not is_pv):
            if not their_pin_ready:
                _ensure_their_pin_ns(pb_ptr, ob_ptr, side_to_move_s, ns)
                pinned_white, pinned_black, their_pin_ready = ns[0], ns[1], True
            if not their_check_ready:
                _ensure_their_check_ns(pb_ptr, ob_ptr, side_to_move_s, opponent_side_s, all_occ_s, ns)
                their_king_bb_s, blockers_for_their_king_s = ns[4], ns[5]
                check_sq_pawn_s, check_sq_knight_s, check_sq_bishop_s, check_sq_rook_s, check_sq_queen_s = ns[6], ns[7], ns[8], ns[9], ns[10]
                their_king_sq_s, their_check_ready = np.int8(np.uint8(ns[13] >> np.uint64(24))), True
            if is_capture:
                if _call_prune_cap_sym(pb_ptr, ob_ptr, gs_ptr, search_context, np.int32(ply), np.uint16(move), np.int32(from_sq), np.int32(to_sq), np.int32(flag), np.int32(searched_legal_moves)):
                    pruned_moves += 1
                    continue
            elif is_pseudo_quiet:
                see_piece = int(mb_get_ptr(gs_ptr, from_sq))
                if flag == SPECIAL_MOVE_FLAG_CASTLING:
                    rook_to_sq_s = (from_sq + to_sq) >> 1
                    pre_move_gives_check = (_ld_rook_ray(their_king_sq_s) & (np.uint64(1) << np.uint64(rook_to_sq_s))) != 0 and (get_rook_attacks(rook_to_sq_s, (all_occ_s ^ from_bb) | to_bb) & their_king_bb_s) != 0
                else:
                    pre_move_gives_check = _qsearch_ordinary_move_gives_check_ptr(pb_ptr, move, side_to_move_s, their_king_bb_s, check_sq_pawn_s, check_sq_knight_s, check_sq_bishop_s, check_sq_rook_s, check_sq_queen_s, blockers_for_their_king_s, see_piece)
                can_prune_quiet = not pre_move_gives_check
                if pre_move_gives_check:
                    if not _is_stalemate_last_piece_sac(alpha, side_non_pawn_count, see_piece):
                        threshold = int(t_search[TUNE_SEE_CAP_MARGIN]) * depth
                        if flag != SPECIAL_MOVE_FLAG_CASTLING and not _see_ge_ptr(pb_ptr, ob_ptr, int(side_to_move_s), int(from_sq), int(to_sq), int(_i32(threshold)), pinned_white, pinned_black, int(_i32(see_piece)), int(_i32(-2)), int(_i32(QUEEN))):
                            pruned_moves += 1
                            continue
                elif can_prune_quiet:
                    quiet_move_counter += 1
                    quiet_counted = True
                    if quiet_move_counter >= lmp_limit:
                        skip_quiets = True
                        pruned_moves += 1
                        continue
                    if _call_prune_quiet_sym(pb_ptr, ob_ptr, search_context, np.int32(ply), np.int32(from_sq), np.int32(to_sq), np.int32(flag), np.int32(see_piece), np.int32(quiet_move_counter)):
                        pruned_moves += 1
                        continue
        # Capture LMR consumes SEE(0)
        if is_capture and depth >= LMR_MIN_DEPTH and searched_legal_moves >= 1:
            if move == tt_move:
                if not their_pin_ready:
                    _ensure_their_pin_ns(pb_ptr, ob_ptr, side_to_move_s, ns)
                    pinned_white, pinned_black, their_pin_ready = ns[0], ns[1], True
                is_bad_capture = not _see_ge_ptr(pb_ptr, ob_ptr, int(original_side), int(from_sq), int(to_sq), int(_i32(0)), pinned_white, pinned_black, int(_i32(-1)), int(_i32(-1)), int(_i32(get_promotion_piece(move) + 1)))
            else:
                is_bad_capture = ss[ply]['mp_stage'] == STAGE_BAD_CAPTURES
        # Singular Extensions & Multi-Cut
        if (ENABLE_SINGULAR_EXTENSIONS and ply > 0 and excluded_move == NO_MOVE and move == tt_move and depth >= MIN_SINGULAR_DEPTH
                and not is_currently_in_check and skip_post_legality_s
                and (tt_flag == TT_FLAG_BETA or tt_flag == TT_FLAG_EXACT) and tt_depth >= depth - SINGULAR_TT_DEPTH_SLACK):
            se_tt_score = _value_from_tt(tt_score_raw, ply, halfmove_clock)
            if abs(se_tt_score) < VALUE_KNOWN_WIN:
                se_stop, se_val, singular_extension, se_n, se_qn, se_th = _call_singular_sym(pb_ptr, ob_ptr, gs_ptr, search_context, np.int32(depth), np.int32(beta), np.int32(ply), np.uint16(tt_move), np.int32(se_tt_score), bool(is_pv), bool(tt_pv), bool(cut_node))
                nodes_searched += se_n
                quiescence_nodes += se_qn
                tt_hits += se_th
                if se_stop: return (se_val, NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
        # --- Make the move ---
        moved_raw, cap_raw = _call_make_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr, np.int64(ply))
        prefetch_tt_raw(ptrs[RP_TT], ptrs[RP_TT_LEN], get_tt_key(game_state[4], int(game_state[3])))
        moved_piece_type = moved_raw + (6 if (moved_raw != -1 and original_side == BLACK) else 0)
        if not skip_post_legality_s:
            post_kbb = piece_bbs[5] if (1 - game_state[0]) == 0 else piece_bbs[11]
            if _call_is_sq_attacked_occ_sym(pb_ptr, np.int64(get_lsb_index(post_kbb) if post_kbb else 0), occupancy_bbs[2], np.int64(game_state[0])):
                _call_unmake_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr, np.int64(ply))
                continue
        legal_moves_tried += 1
        if ptrs[RP_NNUE_ACTIVE] != 0:
            nnue_record_move_dirty_raw(gs_ptr, move, moved_raw, cap_raw, ply, search_context)
        ss[ply]['move'], ss[ply]['piece'] = move, moved_piece_type
        ss[ply]['captured_piece'] = (cap_raw - 6 if cap_raw >= 6 else cap_raw) if (is_capture and cap_raw >= 0) else -1
        is_quiet_move = is_pseudo_quiet
        if is_quiet_move and not quiet_counted:
            quiet_move_counter += 1
        search_depth = max(0, depth - 1 + singular_extension)
        searched_legal_moves += 1
        ss[ply]['move_count'], ss[ply]['move_is_capture'] = searched_legal_moves, is_capture
        if is_quiet_move:
            if quiet_moves_tried_count < 64:
                int_to_ptr(ptrs[RP_QM_TRIED] + np.int64(ply) * np.int64(128), np.uint16)[quiet_moves_tried_count] = move
                int_to_ptr(ptrs[RP_QP_TRIED] + np.int64(ply) * np.int64(64), np.int8)[quiet_moves_tried_count] = moved_piece_type
                quiet_moves_tried_count += 1
        elif is_capture and moved_piece_type != -1 and cap_raw != -1 and capture_moves_tried_count < 64:
            int_to_ptr(ptrs[RP_CM_TRIED] + np.int64(ply) * np.int64(128), np.uint16)[capture_moves_tried_count] = move
            int_to_ptr(ptrs[RP_CA_TRIED] + np.int64(ply) * np.int64(64), np.int8)[capture_moves_tried_count] = moved_piece_type
            int_to_ptr(ptrs[RP_CV_TRIED] + np.int64(ply) * np.int64(64), np.int8)[capture_moves_tried_count] = cap_raw - 6 if cap_raw >= 6 else cap_raw
            int_to_ptr(ptrs[RP_CT_TRIED] + np.int64(ply) * np.int64(64), np.int8)[capture_moves_tried_count] = to_sq
            capture_moves_tried_count += 1
        evaluation = 0
        if searched_legal_moves == 1:
            ss[ply + 1]['reduction'] = 0
            res = _call_child_search_or_qs(pb_ptr, ob_ptr, gs_ptr, search_depth, -beta, -alpha, search_context, ply + 1, is_pv, _b_false(), pv_p)
            evaluation, child_nodes, child_q_nodes, child_tt_hits = -res[0], res[2], res[3], res[4]
        else:
            lmr = 0
            if depth >= LMR_MIN_DEPTH:
                is_eligible = (is_quiet_move and quiet_move_counter >= LMR_MIN_QUIET_MOVE_INDEX and moved_piece_type != -1) or is_capture
                if is_eligible:
                    if not their_check_ready:
                        _ensure_their_check_ns(pb_ptr, ob_ptr, side_to_move_s, opponent_side_s, all_occ_s, ns)
                        their_king_bb_s, blockers_for_their_king_s = ns[4], ns[5]
                        check_sq_pawn_s, check_sq_knight_s, check_sq_bishop_s, check_sq_rook_s, check_sq_queen_s = ns[6], ns[7], ns[8], ns[9], ns[10]
                        their_king_sq_s, their_check_ready = np.int8(np.uint8(ns[13] >> np.uint64(24))), True
                    lmr_flags = ((1 if is_quiet_move else 0) | (2 if is_capture else 0) | (4 if is_bad_capture else 0) | (8 if is_promotion else 0)
                                 | (16 if is_pv else 0) | (32 if cut_node else 0) | (64 if improving else 0) | (128 if tt_pv else 0)
                                 | (256 if tt_hit else 0) | (512 if tt_capture else 0) | (1024 if (move == killer_1 or move == killer_2 or move == counter_move) else 0))
                    lmr, is_giving_check_after_move = _call_lmr_sym(pb_ptr, ob_ptr, search_context, np.int32(ply), np.uint16(move), np.int32(lmr_flags), np.int32(moved_piece_type), np.int32(cap_raw), np.int32(search_depth), np.int32(searched_legal_moves))
                    if is_giving_check_after_move:
                        lmr = max(0, lmr - 1)
                    lmr = max(0, min(lmr, search_depth - 1))
            ss[ply + 1]['reduction'] = lmr
            res = _call_child_search_or_qs(pb_ptr, ob_ptr, gs_ptr, search_depth - lmr, -alpha - 1, -alpha, search_context, ply + 1, _b_false(), _b_true() if lmr > 0 else (not cut_node), pv_p)
            evaluation, child_nodes, child_q_nodes, child_tt_hits = -res[0], res[2], res[3], res[4]
            if stop_ptr[0] == 0 and evaluation > alpha and (lmr > 0 or (is_pv and evaluation < beta)):
                evaluation, r_n, r_qn, r_th = _call_search_research_sym(pb_ptr, ob_ptr, gs_ptr, search_context, ply, np.int32(search_depth), alpha, beta, np.int32(evaluation), np.int32(max_eval), np.int32(lmr), bool(is_pv), bool(cut_node))
                child_nodes += r_n
                child_q_nodes += r_qn
                child_tt_hits += r_th
        _call_unmake_move_undo_sym(pb_ptr, ob_ptr, gs_ptr, move, undo_ptr, np.int64(ply))
        nodes_searched += child_nodes
        quiescence_nodes += child_q_nodes
        tt_hits += child_tt_hits
        if stop_ptr[0] != 0:
            if ply == 0 and root_cand_valid:
                return (np.int32(root_cand_score), np.uint16(root_cand_move), nodes_searched, quiescence_nodes, tt_hits)
            return (np.int32(0), NO_MOVE, nodes_searched, quiescence_nodes, tt_hits)
        if ply == 0:
            if searched_legal_moves == 1 or evaluation > alpha:
                root_cand_valid, root_cand_move, root_cand_score = True, np.uint16(move), np.int32(evaluation)
                _copy_pv_row_raw(pv_ptr, 0, move)
            if evaluation > max_eval:
                max_eval = np.int32(evaluation)
                if searched_legal_moves == 1 or evaluation > alpha:
                    best_move, best_moved_piece, best_is_capture = move, np.int8(moved_piece_type), is_capture
                    best_victim_type = np.int8(cap_raw - 6 if cap_raw >= 6 else cap_raw) if (is_capture and cap_raw != -1) else np.int8(-1)
        elif evaluation > max_eval:
            max_eval, best_move = np.int32(evaluation), move
            best_moved_piece, best_is_capture = np.int8(moved_piece_type), is_capture
            best_victim_type = np.int8(cap_raw - 6 if cap_raw >= 6 else cap_raw) if (is_capture and cap_raw != -1) else np.int8(-1)
            if is_pv:
                _copy_pv_row_raw(pv_ptr, ply, move)
        if evaluation > alpha:
            alpha = evaluation
            ns[19] = _pack_i32(original_alpha, alpha)
        if alpha >= beta:
            ss[ply]['cutoff_cnt'] += 1
            if is_quiet_move and not is_exclusion_search and move != killers_p[ply * 2]:
                killers_p[ply * 2 + 1], killers_p[ply * 2] = killers_p[ply * 2], move
            break
    ret_eval, ret_best_move = _call_search_finalize_sym(
        pb_ptr, ob_ptr, gs_ptr, search_context, ply, alpha,
        np.int32(legal_moves_tried), np.int32(pruned_moves), np.int32(max_eval), np.uint16(best_move), bool(best_is_capture),
        np.int8(best_moved_piece), np.int8(best_victim_type), np.int32(quiet_moves_tried_count), np.int32(capture_moves_tried_count),
        bool(root_cand_valid), np.uint16(root_cand_move),
    )
    return (ret_eval, ret_best_move, nodes_searched, quiescence_nodes, tt_hits)


if not os.environ.get("CHESS_NUMBA_DEFER_EAGER"):
    compile_explicit(_get_next_move_jit, _search_preloop_prune_raw, _search_lmr_research_raw, _search_finalize_node_raw, _search_raw)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _search(piece_bbs, occupancy_bbs, game_state, depth, alpha, beta, search_context, ply, excluded_move, is_pv, cut_node):
    """Compatibility wrapper forwarding arrays & SearchContext to zero-NRT _search_raw."""
    return _search_raw(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), depth, alpha, beta, as_ctx_ptr(search_context), ply, excluded_move, is_pv, cut_node)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _age_helper_private_histories_jit(search_context):
    ht, bh = search_context.history_table, search_context.butterfly_history
    for i in range(ht.shape[0]):
        for j in range(ht.shape[1]):
            ht[i, j] = np.int32(trunc_div(ht[i, j] * HISTORY_AGE_MAIN_NUM, HISTORY_AGE_MAIN_DEN))
    for i in range(bh.shape[0]):
        for j in range(bh.shape[1]):
            bh[i, j] = np.int32(trunc_div(bh[i, j] * HISTORY_AGE_MAIN_NUM, HISTORY_AGE_MAIN_DEN))
    search_context.low_ply_history.fill(LOW_PLY_HISTORY_AGE_RESET)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _age_history_tables_jit(search_context):
    """Age quiet, butterfly, low-ply, and dirty-bucket 4x int16 pawn histories."""
    _age_helper_private_histories_jit(search_context)
    ptrs = search_context.raw_ptrs
    bg = np.int32(ptrs[RP_PAWN_BG])
    if bg != 0:
        bg = (bg + np.int32(bg < 0)) >> np.int32(1)
        ptrs[RP_PAWN_BG] = np.int64(bg)
    bg_i16 = np.int16(bg)
    n_buckets = search_context.pawn_history.shape[0]
    ph_addr = ptrs[RP_PAWN_HIST]
    dirty_addr = ptrs[RP_PAWN_DIRTY]
    dirty_u8 = int_to_ptr(dirty_addr, np.uint8)
    dirty_u64 = int_to_ptr(dirty_addr, np.uint64)
    ph_p = int_to_ptr(ph_addr, np.int16)
    ph_u64 = int_to_ptr(ph_addr, np.uint64)
    uninit_word = np.uint64(0x8000800080008000)
    n_qwords = n_buckets >> 3
    for q in range(n_qwords):
        if dirty_u64[q] == np.uint64(0):
            continue
        base_pk = q << 3
        for b in range(8):
            pk = base_pk + b
            if dirty_u8[pk] == np.uint8(0):
                continue
            slot_base = np.int64(pk) * np.int64(768)
            any_diff = False
            for i in range(768):
                raw = ph_p[slot_base + i]
                if raw == PAWN_HIST_UNINIT:
                    continue
                v = np.int32(raw)
                nv = np.int16((v + np.int32(v < 0)) >> np.int32(1))
                ph_p[slot_base + i] = nv
                if nv != bg_i16:
                    any_diff = True
            if not any_diff:
                if bg_i16 != 0:
                    u64_base = slot_base >> 2
                    for k in range(192):
                        ph_u64[u64_base + k] = uninit_word
                dirty_u8[pk] = np.uint8(0)
    for pk in range(n_qwords << 3, n_buckets):
        if dirty_u8[pk] == np.uint8(0):
            continue
        slot_base = np.int64(pk) * np.int64(768)
        any_diff = False
        for i in range(768):
            raw = ph_p[slot_base + i]
            if raw == PAWN_HIST_UNINIT:
                continue
            v = np.int32(raw)
            nv = np.int16((v + np.int32(v < 0)) >> np.int32(1))
            ph_p[slot_base + i] = nv
            if nv != bg_i16:
                any_diff = True
        if not any_diff:
            if bg_i16 != 0:
                u64_base = slot_base >> 2
                for k in range(192):
                    ph_u64[u64_base + k] = uninit_word
            dirty_u8[pk] = np.uint8(0)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _prepare_search_context_jit(search_context, game_history_arr, game_history_count, tt_generation):
    _age_helper_private_histories_jit(search_context)
    limit = min(int(game_history_count), 1024)
    for i in range(limit): search_context.game_history[i] = game_history_arr[i]
    ptrs = search_context.raw_ptrs
    ptrs[RP_GHIST_COUNT], ptrs[RP_TT_GEN] = np.int64(limit), np.int64(tt_generation)
    ptrs[RP_NMP_MIN_PLY] = ptrs[RP_LIPV_LEN] = ptrs[RP_NODES_SEARCHED] = np.int64(0)
    ss = search_context.search_stack
    for _ss_i in range(len(ss)): ss[_ss_i]['move'], ss[_ss_i]['piece'] = NO_MOVE, -1
    search_context.eval_scratch[ROOT_EXCL_COUNT_IDX] = np.uint64(0)
    search_context.nodes_searched_array[0] = search_context.nodes_searched_array[1] = np.uint64(0)


lazy_smp_helper_return_type = numba.types.Tuple([numba.uint16, numba.int32, numba.uint64, numba.uint64, numba.uint64, numba.int32, numba.int32, numba.boolean, numba.boolean, numba.int32,])


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _copy_pv_buf_jit(src, n, dst):
    copy_len = min(int(n), MAX_PLY)
    for i in range(copy_len):
        dst[i] = src[i]
    return np.int32(copy_len)


@njit_sig(lazy_smp_helper_return_type(piece_bbs_signature, occupancy_bbs_signature, game_state_signature, numba.int32, search_context_type, numba.int32, numba.uint64[::1], numba.int32, numba.uint8), cache=True, nogil=True, boundscheck=False, fastmath=True)
def _lazy_smp_helper_loop_jit(piece_bbs, occupancy_bbs, game_state, max_depth, search_context, thread_idx, game_history_arr, game_history_count, tt_generation):
    _prepare_search_context_jit(search_context, game_history_arr, game_history_count, tt_generation)
    pb_ptr, ob_ptr, gs_ptr, ctx_ptr = array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), search_context.raw_ptrs_addr
    if search_context.raw_ptrs[RP_NNUE_ACTIVE] != 0:
        _call_init_root_sym(pb_ptr, ctx_ptr)
    last_score = average_score = last_completed_depth = cand_depth = cand_pv_len = last_best_depth = last_best_pv_len = np.int32(0)
    avg_effort = np.int64(0)
    has_average_score = cand_valid = cand_inexact_lower = cand_inexact_upper = last_best_valid = False
    cand_move = last_best_move = np.uint16(NO_MOVE)
    cand_score = cand_uci_score = last_best_score = np.int32(-INFINITY)
    cand_pv, last_best_pv = np.zeros(MAX_PLY, dtype=np.uint16), np.zeros(MAX_PLY, dtype=np.uint16)
    total_search_nodes = total_q_nodes = total_tt_hits = np.uint64(0)
    asp_base = ASPIRATION_WINDOW_BASE + (int(thread_idx) & 7)
    for current_depth in range(1, max_depth + 1):
        if search_context.stop_flag[0]: break
        alpha, beta, delta = -INFINITY, INFINITY, ASPIRATION_WINDOW_MIN
        if current_depth > 1 and last_completed_depth > 0:
            center_score = int(average_score) if has_average_score else int(last_score)
            delta = max(ASPIRATION_WINDOW_MIN, asp_base + abs(center_score) // ASPIRATION_WINDOW_SCALE_DIV)
            alpha, beta = max(-INFINITY, center_score - delta), min(INFINITY, center_score + delta)
        failed_high_cnt, score, last_step_nodes, stopped_in_iter = 0, np.int32(0), np.int64(0), False
        while True:
            if search_context.stop_flag[0]:
                stopped_in_iter = True
                break
            search_context.search_stack[0]['reduction'] = 0
            res = _call_search(_fn_addr(ctx_ptr, FN_SEARCH), pb_ptr, ob_ptr, gs_ptr, _i32(max(1, current_depth - failed_high_cnt)), _i32(alpha), _i32(beta), ctx_ptr, _i32(0), _u16(NO_MOVE), _b_true(), _b_false())
            score, best_move_iter = res[0], res[1]
            last_step_nodes = np.int64(res[2]) + np.int64(res[3])
            total_search_nodes += res[2]
            total_q_nodes += res[3]
            total_tt_hits += res[4]
            search_context.nodes_searched_array[0] = total_search_nodes + total_q_nodes
            iter_stopped = bool(search_context.stop_flag[0])
            if best_move_iter != NO_MOVE:
                cand_valid, cand_move, cand_score, cand_depth = True, np.uint16(best_move_iter), np.int32(score), np.int32(current_depth)
                if score >= beta: cand_inexact_lower, cand_inexact_upper, cand_uci_score = True, False, np.int32(beta)
                elif score <= alpha: cand_inexact_lower, cand_inexact_upper, cand_uci_score = False, True, np.int32(alpha)
                else: cand_inexact_lower, cand_inexact_upper, cand_uci_score = False, False, np.int32(score)
                pv_len_i = 0
                for i in range(MAX_PLY):
                    m = search_context.pv_table[0, i]
                    if m == NO_MOVE: break
                    cand_pv[i] = m
                    pv_len_i += 1
                if pv_len_i == 0: cand_pv[0], pv_len_i = best_move_iter, 1
                cand_pv_len = np.int32(pv_len_i)
            elif not iter_stopped:
                cand_valid, cand_move, cand_score, cand_uci_score = False, np.uint16(NO_MOVE), np.int32(score), np.int32(score)
                cand_depth, cand_pv_len, cand_inexact_lower, cand_inexact_upper = np.int32(current_depth), np.int32(0), False, False
            if iter_stopped:
                stopped_in_iter = True
                break
            if score <= alpha:
                beta, alpha, failed_high_cnt = alpha, max(-INFINITY, int(score) - delta), 0
                delta += max(1, ASPIRATION_WINDOW_GROW_NUM * delta // 128)
            elif score >= beta:
                alpha, beta, failed_high_cnt = max(beta - delta, alpha), min(INFINITY, int(score) + delta), failed_high_cnt + 1
                delta += max(1, ASPIRATION_WINDOW_GROW_NUM * delta // 128)
            else: break
        forgotten_mate = last_best_valid and abs(int(last_best_score)) >= MATE_IN_MAX_PLY and ((not cand_valid) or abs(int(cand_score)) < abs(int(last_best_score)) or cand_inexact_lower or cand_inexact_upper)
        if not stopped_in_iter:
            last_completed_depth = np.int32(current_depth)
            if cand_valid and not forgotten_mate:
                last_best_valid, last_best_move, last_best_score, last_best_depth = True, cand_move, cand_score, np.int32(current_depth)
                last_best_pv_len = _copy_pv_buf_jit(cand_pv, cand_pv_len, last_best_pv)
        aborted_loss = stopped_in_iter and cand_valid and int(cand_score) <= -VALUE_KNOWN_WIN and not cand_inexact_lower and not cand_inexact_upper
        if aborted_loss or (cand_valid and forgotten_mate):
            if last_best_valid:
                cand_move, cand_score, cand_uci_score = last_best_move, last_best_score, last_best_score
                cand_depth = np.int32(current_depth) if not stopped_in_iter else last_best_depth
                cand_inexact_lower = cand_inexact_upper = False
                cand_pv_len = _copy_pv_buf_jit(last_best_pv, last_best_pv_len, cand_pv)
            elif aborted_loss:
                cand_inexact_lower = True
        if stopped_in_iter: break
        last_score = cand_score if cand_valid else np.int32(score)
        _sc64, _n_eff = np.int64(last_score), max(np.int64(1), last_step_nodes)
        if (not has_average_score) or abs(_sc64) >= VALUE_KNOWN_WIN or abs(np.int64(average_score)) >= VALUE_KNOWN_WIN:
            average_score, avg_effort, has_average_score = np.int32(_sc64), _n_eff, True
        else:
            _prev_e = max(np.int64(1), avg_effort)
            avg_effort = _prev_e + _n_eff
            _w = min(max((np.int64(ASPIRATION_EMA_SCALE) * _n_eff * np.int64(ASPIRATION_EMA_CHI_DEN)) // (_n_eff * np.int64(ASPIRATION_EMA_CHI_DEN) + np.int64(ASPIRATION_EMA_CHI_NUM) * _prev_e), np.int64(ASPIRATION_EMA_MIN_WEIGHT)), np.int64(ASPIRATION_EMA_MAX_WEIGHT))
            _num = _sc64 * _w + np.int64(average_score) * (np.int64(ASPIRATION_EMA_SCALE) - _w)
            average_score = np.int32(_num // np.int64(ASPIRATION_EMA_SCALE) if _num >= 0 else -((-_num) // np.int64(ASPIRATION_EMA_SCALE)))
        search_context.raw_ptrs[RP_LIPV_LEN] = np.int64(_copy_pv_buf_jit(cand_pv, cand_pv_len, search_context.last_iteration_pv) if cand_valid else 0)
    search_context.raw_ptrs[RP_LIPV_LEN] = np.int64(_copy_pv_buf_jit(cand_pv, cand_pv_len, search_context.last_iteration_pv) if cand_valid else 0)
    return (np.uint16(cand_move), np.int32(cand_score), total_search_nodes, total_q_nodes, total_tt_hits, np.int32(cand_depth), np.int32(cand_uci_score), bool(cand_inexact_lower), bool(cand_inexact_upper), np.int32(cand_pv_len))


_SMP_HELPER_CONTEXT_CACHE = OrderedDict()
_SMP_HELPER_CACHE_MAX_OWNERS = 4


def clear_smp_helper_cache():
    """Clear cached Lazy SMP helper contexts."""
    _SMP_HELPER_CONTEXT_CACHE.clear()


class _LazySMPWorker:
    """Persistent OS worker thread running _lazy_smp_helper_loop_jit without per-move spawn."""
    __slots__ = ("_wake", "_done", "_thread", "_args", "result", "_exc", "p_b", "o_b", "g_s", "gh_arr")

    def __init__(self, idx):
        self._wake = threading.Event()
        self._done = threading.Event()
        self._done.set()
        self._args = None
        self.result = None
        self._exc = None
        self.p_b = np.empty(12, dtype=np.uint64)
        self.o_b = np.empty(3, dtype=np.uint64)
        self.g_s = np.empty(18, dtype=np.uint64)
        self.gh_arr = np.empty(1024, dtype=np.uint64)
        self._thread = threading.Thread(target=self._run, name=f"LazySMP-{idx + 1}", daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            args = self._args
            self._args = None
            self.result = None
            self._exc = None
            try:
                self.result = _lazy_smp_helper_loop_jit(*args)
            except BaseException as exc:
                self._exc = exc
            finally:
                self._done.set()

    def submit(self, piece_bbs, occupancy_bbs, game_state, max_depth, helper_ctx, thread_id, gh_buf, gh_cnt, tt_gen_u8):
        self._done.wait()
        self._done.clear()
        np.copyto(self.p_b, piece_bbs)
        np.copyto(self.o_b, occupancy_bbs)
        np.copyto(self.g_s, game_state)
        cnt = int(gh_cnt)
        if cnt > 0:
            self.gh_arr[:cnt] = gh_buf[:cnt]
        self._args = (self.p_b, self.o_b, self.g_s, max_depth, helper_ctx, thread_id, self.gh_arr, gh_cnt, tt_gen_u8)
        self._wake.set()

    def wait(self):
        self._done.wait()
        if self._exc is not None:
            raise self._exc
        return self.result


_SMP_WORKER_POOL = []
_SMP_WORKER_LOCK = threading.Lock()
_SMP_WORKER_BUSY = set()


def _acquire_smp_workers(count):
    if count <= 0:
        return []
    acquired = []
    with _SMP_WORKER_LOCK:
        for w in _SMP_WORKER_POOL:
            if id(w) not in _SMP_WORKER_BUSY:
                _SMP_WORKER_BUSY.add(id(w))
                acquired.append(w)
                if len(acquired) == count:
                    return acquired
        while len(acquired) < count:
            w = _LazySMPWorker(len(_SMP_WORKER_POOL))
            _SMP_WORKER_POOL.append(w)
            _SMP_WORKER_BUSY.add(id(w))
            acquired.append(w)
    return acquired


def _release_smp_workers(workers):
    if not workers:
        return
    with _SMP_WORKER_LOCK:
        for w in workers:
            _SMP_WORKER_BUSY.discard(id(w))


def _reset_cached_helper_contexts(search_context):
    entry = _SMP_HELPER_CONTEXT_CACHE.get(id(search_context))
    if entry is None: return
    tt_ptr, tt_len, stop_ptr, pool = entry
    if (tt_ptr != search_context.transposition_table.ctypes.data or tt_len != len(search_context.transposition_table) or stop_ptr != search_context.stop_flag.ctypes.data):
        return
    from chess_engine.classical.engine_types import reset_search_context
    for hc in pool:
        reset_search_context(hc, reset_shared=False)
        hc.raw_ptrs[RP_PAWN_BG] = search_context.raw_ptrs[RP_PAWN_BG]


def _helper_shares_main_buffers(hc, search_context):
    buf_attrs = ("transposition_table", "stop_flag", "pawn_history", "pawn_dirty", "continuation_history", "pawn_correction_history", "minor_correction_history", "non_pawn_correction_history_white", "non_pawn_correction_history_black")
    return len(hc.transposition_table) == len(search_context.transposition_table) and all(getattr(hc, a).ctypes.data == getattr(search_context, a).ctypes.data for a in buf_attrs)


def _get_or_create_helper_contexts(search_context, needed_count, provided_helpers=None):
    if needed_count <= 0: return []
    main_tt_ptr, main_tt_len, main_stop_ptr = search_context.transposition_table.ctypes.data, len(search_context.transposition_table), search_context.stop_flag.ctypes.data
    if provided_helpers is not None:
        pool = provided_helpers
    else:
        ctx_id = id(search_context)
        entry = _SMP_HELPER_CONTEXT_CACHE.get(ctx_id)
        if entry is not None and entry[:3] == (main_tt_ptr, main_tt_len, main_stop_ptr):
            pool = entry[3]
            _SMP_HELPER_CONTEXT_CACHE.move_to_end(ctx_id)
        else:
            pool = []
            _SMP_HELPER_CONTEXT_CACHE[ctx_id] = (main_tt_ptr, main_tt_len, main_stop_ptr, pool)
            _SMP_HELPER_CONTEXT_CACHE.move_to_end(ctx_id)
            while len(_SMP_HELPER_CONTEXT_CACHE) > _SMP_HELPER_CACHE_MAX_OWNERS:
                _SMP_HELPER_CONTEXT_CACHE.popitem(last=False)
    for idx in range(min(len(pool), needed_count)):
        if not _helper_shares_main_buffers(pool[idx], search_context): pool[idx] = create_smp_helper_context(search_context)
    while len(pool) < needed_count: pool.append(create_smp_helper_context(search_context))
    active_helpers = pool[:needed_count]
    bound_net = get_context_network(search_context)
    from chess_engine.classical.engine_types import (
        RP_NNUE_DIV_QAB_M, RP_NNUE_DIV_QAB_S, RP_NNUE_DIV_QA_M, RP_NNUE_DIV_QA_S,
        RP_NNUE_KBHM, RP_NNUE_L0W_BK, RP_NNUE_L0W_WK, RP_NNUE_OB_LUT, RP_NNUE_XOR_BK, RP_NNUE_XOR_WK,
        _ensure_ctx_finny_buffers,
    )
    nnue_slots = (
        RP_NNUE_L0W, RP_NNUE_L0B, RP_NNUE_L1W, RP_NNUE_L1B, RP_NNUE_KBMAP,
        RP_NNUE_HL, RP_NNUE_OB, RP_NNUE_KB, RP_NNUE_FLAGS, RP_NNUE_QA, RP_NNUE_QB, RP_NNUE_SCALE, RP_NNUE_ACTIVE,
        RP_NNUE_L0W_WK, RP_NNUE_L0W_BK, RP_NNUE_XOR_WK, RP_NNUE_XOR_BK, RP_NNUE_KBHM, RP_NNUE_OB_LUT,
        RP_NNUE_DIV_QA_M, RP_NNUE_DIV_QA_S, RP_NNUE_DIV_QAB_M, RP_NNUE_DIV_QAB_S,
    )
    for hc in active_helpers:
        hc.eval_weights[:] = search_context.eval_weights[:]
        hc.tune[:] = search_context.tune[:]
        for slot in nnue_slots:
            hc.raw_ptrs[slot] = search_context.raw_ptrs[slot]
        hc.nnue_acc_valid.fill(0)
        hc.nnue_dirty.fill(0)
        if bound_net is not None:
            _ensure_ctx_finny_buffers(hc, bound_net)
            _remember_ctx_net(hc, bound_net)
        hc.nodes_searched = hc.nodes_searched_array[0] = hc.nodes_searched_array[1] = np.uint64(0)
    return active_helpers


def warmup_search_jit(search_context=None):
    """Warm up search/QS/Lazy SMP wrappers on a tiny position (both HCE and NNUE)."""
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.engine_types import bind_network_to_context, set_context_use_nnue
    from chess_engine.classical.transposition_table import create_transposition_table
    from chess_engine.nnue.nnue_net import create_fallback_network
    p_bbs, o_bbs, g_state = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    created_default = search_context is None
    if created_default:
        max_p = 128
        search_context = SearchContext(create_transposition_table(1), np.zeros(max_p * 2, dtype=np.uint16), np.zeros((max_p, max_p), dtype=np.uint16), np.zeros((12, 64), dtype=np.int32), np.zeros((64, 64), dtype=np.int32), np.zeros((5, 12, 64, 12, 64), dtype=np.int16), np.zeros((12, 64, 6), dtype=np.int32), np.full((8192, 12, 64), PAWN_HIST_UNINIT, dtype=np.int16), np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16), np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16), np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16), np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16), np.zeros((12, 64, 12, 64), dtype=np.int16))
    iterative_deepening_search(p_bbs, o_bbs, g_state, 1, {"optimum_time": 0, "maximum_time": 0}, search_context, verbose=False)
    _lazy_smp_helper_loop_jit(p_bbs.copy(), o_bbs.copy(), g_state.copy(), np.int32(1), search_context, np.int32(1), search_context.game_history, np.int32(0), np.uint8(0))
    if created_default:
        bind_network_to_context(search_context, create_fallback_network(), enable=True)
        iterative_deepening_search(p_bbs, o_bbs, g_state, 1, {"optimum_time": 0, "maximum_time": 0}, search_context, verbose=False)
        _lazy_smp_helper_loop_jit(p_bbs.copy(), o_bbs.copy(), g_state.copy(), np.int32(1), search_context, np.int32(1), search_context.game_history, np.int32(0), np.uint8(0))
        set_context_use_nnue(search_context, False)
    return True


class RootThreadResult:
    """Per-thread root search outcome used by SF19 get_best_thread voting."""
    __slots__ = ("thread_id", "move", "score", "uci_score", "depth", "pv", "pv_len", "inexact_lower", "inexact_upper")

    def __init__(self, thread_id, move, score, uci_score=None, depth=0, pv=None, pv_len=None, inexact_lower=False, inexact_upper=False):
        self.thread_id, self.move, self.score = int(thread_id), int(move), int(score)
        self.uci_score, self.depth = int(score if uci_score is None else uci_score), int(depth)
        self.pv = list(pv) if pv is not None else ([int(move)] if int(move) != int(NO_MOVE) else [])
        self.pv_len, self.inexact_lower, self.inexact_upper = int(len(self.pv) if pv_len is None else pv_len), bool(inexact_lower), bool(inexact_upper)

    def is_inexact(self): return self.inexact_lower or self.inexact_upper
    def is_valid(self): return self.move != int(NO_MOVE) and self.score > -INFINITY
    def is_decisive(self): return abs(self.score) >= MATE_IN_MAX_PLY
    def is_exact_decisive(self): return self.is_valid() and self.is_decisive() and not self.is_inexact()
    def is_win(self): return self.score >= VALUE_KNOWN_WIN
    def is_loss(self): return self.score <= -VALUE_KNOWN_WIN


def apply_root_iteration_guards(cand_valid, cand_move, cand_score, cand_uci_score, cand_depth, cand_inexact_lower, cand_inexact_upper, cand_pv, last_best_valid, last_best_move, last_best_score, last_best_depth, last_best_pv, current_depth, stopped_in_iter):
    """Apply SF19 forgottenMate and abortedLossSearch rollback protection after a root iteration."""
    forgotten_mate = bool(last_best_valid) and abs(int(last_best_score)) >= MATE_IN_MAX_PLY and ((not bool(cand_valid)) or abs(int(cand_score)) < abs(int(last_best_score)) or bool(cand_inexact_lower) or bool(cand_inexact_upper))
    if (not stopped_in_iter) and cand_valid and (not forgotten_mate):
        last_best_valid, last_best_move, last_best_score, last_best_depth, last_best_pv = True, int(cand_move), int(cand_score), int(current_depth), list(cand_pv)
    aborted_loss = bool(stopped_in_iter) and bool(cand_valid) and int(cand_score) <= -VALUE_KNOWN_WIN and not bool(cand_inexact_lower) and not bool(cand_inexact_upper)
    rolled_back = False
    if aborted_loss or (bool(cand_valid) and forgotten_mate):
        if last_best_valid:
            cand_move, cand_score, cand_uci_score = int(last_best_move), int(last_best_score), int(last_best_score)
            cand_depth = int(current_depth) if not stopped_in_iter else int(last_best_depth)
            cand_inexact_lower = cand_inexact_upper = False
            cand_pv, rolled_back = list(last_best_pv), True
        elif aborted_loss:
            cand_inexact_lower = True
    return (int(cand_move), int(cand_score), int(cand_uci_score), int(cand_depth), bool(cand_inexact_lower), bool(cand_inexact_upper), list(cand_pv), bool(last_best_valid), int(last_best_move), int(last_best_score), int(last_best_depth), list(last_best_pv), rolled_back)


def select_best_thread(thread_results):
    """SF19 ThreadPool::get_best_thread() voting across main and helper threads."""
    if not thread_results: return None
    valid_threads = [th for th in thread_results if th is not None and th.is_valid()]
    if not valid_threads: return thread_results[0]
    best_thread, min_score, votes = valid_threads[0], min(th.score for th in valid_threads), {}
    for th in valid_threads: votes[th.move] = votes.get(th.move, 0) + (th.score - min_score + 14)
    for th in valid_threads[1:]:
        tie_win = (votes[th.move], th.pv_len, th.score, th.depth) > (votes[best_thread.move], best_thread.pv_len, best_thread.score, best_thread.depth)
        if best_thread.is_exact_decisive():
            if th.is_exact_decisive() and ((th.is_win() and best_thread.is_loss()) or (not (best_thread.is_win() and th.is_loss()) and (abs(th.score) > abs(best_thread.score) or (abs(th.score) == abs(best_thread.score) and tie_win)))): best_thread = th
        elif th.is_exact_decisive() or (best_thread.is_loss() and not th.is_loss()) or (((not th.is_loss()) or best_thread.is_loss()) and tie_win): best_thread = th
    return best_thread


def _update_aspiration_average_score(score, avg_score, avg_effort, has_avg, step_nodes):
    n_eff, sc_int = max(1, int(step_nodes)), int(score)
    if (not has_avg) or abs(sc_int) >= VALUE_KNOWN_WIN or abs(int(avg_score)) >= VALUE_KNOWN_WIN: return sc_int, n_eff, True
    prev_e = max(1, int(avg_effort))
    w = min(max((ASPIRATION_EMA_SCALE * n_eff * ASPIRATION_EMA_CHI_DEN) // (n_eff * ASPIRATION_EMA_CHI_DEN + ASPIRATION_EMA_CHI_NUM * prev_e), ASPIRATION_EMA_MIN_WEIGHT), ASPIRATION_EMA_MAX_WEIGHT)
    num = sc_int * w + int(avg_score) * (ASPIRATION_EMA_SCALE - w)
    return (num // ASPIRATION_EMA_SCALE if num >= 0 else -((-num) // ASPIRATION_EMA_SCALE)), prev_e + n_eff, True


def _print_uci_info(depth, score_str, bound_suffix, nodes, elapsed_ms, tt, tt_gen, pv_moves, multipv_idx=0):
    nps = int(nodes / (elapsed_ms / 1000)) if elapsed_ms > 0 else 0
    hf = hashfull(tt, tt_gen)
    pv_str = " ".join(move_to_uci(np.uint16(m)) for m in pv_moves)
    if multipv_idx > 0:
        print(f"info depth {depth} multipv {multipv_idx} score {score_str}{bound_suffix} nodes {nodes} nps {nps} hashfull {hf / 10:.1f}% time {int(elapsed_ms)} pv {pv_str}", flush=True)
    else:
        print(f"info depth {depth} score {score_str}{bound_suffix} nodes {nodes} nps {nps} hashfull {hf / 10:.1f}% time {int(elapsed_ms)} pv {pv_str}", flush=True)


def _set_root_excluded(eval_scratch, excluded_moves):
    cnt = min(len(excluded_moves), 256)
    if cnt > 0:
        excl_u16 = eval_scratch[141:205].view(np.uint16)
        for i in range(cnt):
            excl_u16[i] = np.uint16(excluded_moves[i])
    eval_scratch[ROOT_EXCL_COUNT_IDX] = np.uint64(cnt)


def _iterative_deepening_multipv(piece_bbs, occupancy_bbs, game_state, max_depth, time_config, search_context, game_history_list, tt_generation, verbose, num_threads, helper_contexts, multi_pv, multi_pv_out):
    """MultiPV iterative deepening (Stockfish-style root exclusion loop with per-move aspiration & TT reuse)."""
    start_time = time.perf_counter()
    _age_history_tables_jit(search_context)
    raw_ptrs, stop_flag, pv_table, last_iter_pv, ss0, gh_buf = (
        search_context.raw_ptrs, search_context.stop_flag, search_context.pv_table,
        search_context.last_iteration_pv, search_context.search_stack, search_context.game_history,
    )
    eval_scratch = search_context.eval_scratch
    eval_scratch[ROOT_EXCL_COUNT_IDX] = np.uint64(0)
    if game_history_list is not None:
        count = len(game_history_list)
        limit = min(count, 1024)
        start_offset = count - limit
        for i in range(limit):
            gh_buf[i] = game_history_list[start_offset + i]
        raw_ptrs[RP_GHIST_COUNT] = np.int64(limit)
    else:
        raw_ptrs[RP_GHIST_COUNT] = np.int64(0)
    raw_ptrs[RP_TT_GEN] = np.int64(int(tt_generation) & 0xFF)
    maximum_time_ms, optimum_time_ms, nodes_limit = time_config.get('maximum_time', 0), time_config.get('optimum_time', 0), time_config.get('nodes_limit', 0)
    transposition_table = search_context.transposition_table
    end_time_val = start_time + (maximum_time_ms / 1000.0) if maximum_time_ms > 0 else 0.0
    search_context.end_time = end_time_val
    stop_flag[0] = False
    raw_ptrs[RP_LIPV_LEN] = np.int64(0)
    raw_ptrs[RP_NMP_MIN_PLY] = np.int64(0)
    nodes_searched_array = search_context.nodes_searched_array
    nodes_searched_array[0] = nodes_searched_array[1] = np.uint64(0)
    search_context.move_stack.fill(NO_MOVE)
    search_context.piece_stack.fill(-1)
    pb_ptr, ob_ptr, gs_ptr, ctx_ptr = (
        np.int64(piece_bbs.ctypes.data), np.int64(occupancy_bbs.ctypes.data),
        np.int64(game_state.ctypes.data), np.int64(search_context.raw_ptrs_addr),
    )
    if int(raw_ptrs[RP_NNUE_ACTIVE]) != 0:
        nnue_init_root_raw(pb_ptr, ctx_ptr)

    root_legal = [int(m) for m in generate_legal_moves(piece_bbs, occupancy_bbs, game_state)]
    if not root_legal:
        term_sc = -MATE_SCORE if _is_in_check_raw(pb_ptr, ob_ptr, gs_ptr) else 0
        if multi_pv_out is not None:
            multi_pv_out.clear()
        return (NO_MOVE, term_sc, np.uint64(0), np.uint64(0), np.uint64(0), 0)

    eff_multipv = max(1, min(int(multi_pv), len(root_legal)))
    total_nodes = total_search_nodes = total_q_nodes = total_tt_hits = np.uint64(0)
    last_completed_depth = 0
    last_best_valid = False
    last_best_move, last_best_score, last_best_depth, last_best_pv = int(NO_MOVE), -INFINITY, 0, []
    committed_lines = []  # list of dicts: move, score, uci_score, depth, pv, inexact_lower, inexact_upper
    asp_stats = {}  # move -> (avg_score, avg_effort, has_avg)

    active_helpers, helper_workers, helper_results = [], [], []
    helpers_started = False
    if num_threads > 1 and max_depth >= 2:
        active_helpers = _get_or_create_helper_contexts(search_context, int(num_threads) - 1, helper_contexts)
        helper_node_cap = np.uint64(max(1, int(nodes_limit))) if nodes_limit > 0 else np.uint64(0)
        bg_i64 = raw_ptrs[RP_PAWN_BG]
        for hc in active_helpers:
            hc.nodes_searched_array[1] = helper_node_cap
            hc.raw_ptrs[RP_PAWN_BG] = bg_i64
    monitor_state = [0, False, 0]
    timer_thread, timer_stop_event = None, None

    def _start_timer_if_needed(check_helper_nodes):
        nonlocal timer_thread, timer_stop_event
        if timer_thread is not None:
            return
        if end_time_val > 0.0 or (check_helper_nodes and nodes_limit > 0 and active_helpers):
            timer_stop_event = threading.Event()
            ev = timer_stop_event
            def timer_worker():
                end_time, check_nodes = end_time_val, nodes_limit > 0 and len(active_helpers) > 0
                while not stop_flag[0]:
                    if end_time > 0.0 and time.perf_counter() >= end_time:
                        stop_flag[0] = True
                        return
                    if check_nodes and (monitor_state[1] or monitor_state[2] > 0) and monitor_state[0] + int(nodes_searched_array[0]) + sum(int(hc.nodes_searched_array[0]) for hc in active_helpers) >= nodes_limit:
                        stop_flag[0] = True
                        return
                    if ev.wait(0.002):
                        return
            timer_thread = threading.Thread(target=timer_worker, daemon=True)
            timer_thread.start()

    def _apply_forgotten_mate(lines, depth_tag, stopped_now):
        if (not last_best_valid) or abs(int(last_best_score)) < MATE_IN_MAX_PLY:
            return
        lost_mate = (not lines) or abs(int(lines[0]["score"])) < abs(int(last_best_score)) or lines[0]["inexact_lower"] or lines[0]["inexact_upper"]
        if not lost_mate:
            return
        restored = {
            "move": int(last_best_move),
            "score": int(last_best_score),
            "uci_score": int(last_best_score),
            "depth": int(last_best_depth if stopped_now else depth_tag),
            "pv": list(last_best_pv),
            "inexact_lower": False,
            "inexact_upper": False,
        }
        lines[:] = [ln for ln in lines if ln["move"] != restored["move"]]
        lines.insert(0, restored)
        if len(lines) > eff_multipv:
            del lines[eff_multipv:]

    def _emit_lines(lines, node_count):
        if (not verbose) or (not lines):
            return
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        tt_gen_u8 = np.uint8(raw_ptrs[RP_TT_GEN])
        for rank_idx, ln in enumerate(lines, start=1):
            bs = " lowerbound" if ln["inexact_lower"] else (" upperbound" if ln["inexact_upper"] else "")
            pv_out = ln["pv"] if ln["pv"] else [ln["move"]]
            _print_uci_info(max(1, int(ln["depth"])), format_score_for_uci(int(ln["uci_score"])), bs, int(node_count), elapsed_ms, transposition_table, tt_gen_u8, pv_out, multipv_idx=rank_idx)

    if end_time_val > 0.0:
        _start_timer_if_needed(False)
    try:
        for current_depth in range(1, max_depth + 1):
            if stop_flag[0]:
                break
            cur_lines = []
            excluded_moves = []
            excluded_set = set()
            _set_root_excluded(eval_scratch, excluded_moves)
            depth_aborted = False

            for pv_idx in range(eff_multipv):
                if stop_flag[0]:
                    depth_aborted = True
                    break
                raw_ptrs[RP_NODES_SEARCHED] = np.int64(0)
                nodes_searched_array[0] = np.uint64(0)
                if nodes_limit > 0:
                    helper_nodes_so_far = sum(int(hc.nodes_searched_array[0]) for hc in active_helpers) if (helpers_started and active_helpers) else 0
                    remaining_nodes = int(nodes_limit) - (int(total_nodes) + helper_nodes_so_far)
                    have_any = bool(committed_lines) or bool(cur_lines) or last_completed_depth > 0
                    if remaining_nodes <= 0 and have_any:
                        stop_flag[0] = True
                        depth_aborted = True
                        break
                    nodes_searched_array[1] = np.uint64(max(1, remaining_nodes))
                else:
                    nodes_searched_array[1] = np.uint64(0)

                hint = None
                for pl in committed_lines:
                    if pl["move"] not in excluded_set:
                        hint = pl
                        break
                if hint is not None:
                    lpv = hint["pv"]
                    lpv_len = min(len(lpv), MAX_PLY)
                    for i in range(lpv_len):
                        last_iter_pv[i] = np.uint16(lpv[i])
                    raw_ptrs[RP_LIPV_LEN] = np.int64(lpv_len)
                else:
                    raw_ptrs[RP_LIPV_LEN] = np.int64(0)

                alpha, beta, delta = -INFINITY, INFINITY, ASPIRATION_WINDOW_MIN
                if current_depth > 1 and hint is not None:
                    avg_sc, _, has_avg = asp_stats.get(hint["move"], (0, 0, False))
                    center_score = avg_sc if has_avg else int(hint["score"])
                    delta = max(ASPIRATION_WINDOW_MIN, ASPIRATION_WINDOW_BASE + abs(int(center_score)) // ASPIRATION_WINDOW_SCALE_DIV)
                    alpha, beta = max(-INFINITY, int(center_score) - delta), min(INFINITY, int(center_score) + delta)

                failed_high_cnt = score = last_step_nodes = 0
                pv_cand_valid = pv_cand_il = pv_cand_iu = False
                pv_cand_move = int(NO_MOVE)
                pv_cand_score = pv_cand_uci_score = -INFINITY
                pv_cand_pv = []
                while True:
                    if stop_flag[0]:
                        depth_aborted = True
                        break
                    ss0[0]['reduction'] = 0
                    res = _search_raw(pb_ptr, ob_ptr, gs_ptr, np.int32(max(1, current_depth - failed_high_cnt)), np.int32(alpha), np.int32(beta), ctx_ptr, np.int32(0), np.uint16(NO_MOVE), True, False)
                    score, best_move_iter = int(res[0]), int(res[1])
                    last_step_nodes = int(res[2]) + int(res[3])
                    total_search_nodes += res[2]
                    total_q_nodes += res[3]
                    total_tt_hits += res[4]
                    iter_stopped = bool(stop_flag[0])
                    if best_move_iter != int(NO_MOVE) and best_move_iter not in excluded_set:
                        pv_cand_valid = monitor_state[1] = True
                        pv_cand_move, pv_cand_score = best_move_iter, score
                        if score >= beta:
                            pv_cand_il, pv_cand_iu, pv_cand_uci_score = True, False, int(beta)
                        elif score <= alpha:
                            pv_cand_il, pv_cand_iu, pv_cand_uci_score = False, True, int(alpha)
                        else:
                            pv_cand_il, pv_cand_iu, pv_cand_uci_score = False, False, score
                        extracted_pv, pv_row0 = [], pv_table[0]
                        for i in range(MAX_PLY):
                            m = int(pv_row0[i])
                            if m == int(NO_MOVE):
                                break
                            extracted_pv.append(m)
                        pv_cand_pv = extracted_pv if extracted_pv else [best_move_iter]
                    if iter_stopped:
                        depth_aborted = True
                        break
                    if score <= alpha:
                        beta, alpha, failed_high_cnt = alpha, max(-INFINITY, score - delta), 0
                        delta += max(1, ASPIRATION_WINDOW_GROW_NUM * delta // 128)
                    elif score >= beta:
                        alpha, beta, failed_high_cnt = max(beta - delta, alpha), min(INFINITY, score + delta), failed_high_cnt + 1
                        delta += max(1, ASPIRATION_WINDOW_GROW_NUM * delta // 128)
                    else:
                        break

                total_nodes += np.uint64(raw_ptrs[RP_NODES_SEARCHED])
                raw_ptrs[RP_NODES_SEARCHED] = np.int64(0)
                nodes_searched_array[0] = np.uint64(0)
                monitor_state[0] = int(total_nodes)

                if depth_aborted:
                    if current_depth == 1 and not cur_lines and pv_cand_valid:
                        ab_loss = pv_cand_score <= -VALUE_KNOWN_WIN and not pv_cand_il and not pv_cand_iu
                        cur_lines.append({
                            "move": pv_cand_move, "score": pv_cand_score, "uci_score": pv_cand_uci_score,
                            "depth": current_depth, "pv": pv_cand_pv,
                            "inexact_lower": pv_cand_il or ab_loss, "inexact_upper": pv_cand_iu,
                        })
                    break

                if (not pv_cand_valid) or pv_cand_move == int(NO_MOVE):
                    for lm in root_legal:
                        if lm not in excluded_set:
                            pv_cand_move, pv_cand_score, pv_cand_uci_score, pv_cand_pv, pv_cand_valid = lm, score, score, [lm], True
                            break

                if pv_cand_valid and pv_cand_move != int(NO_MOVE):
                    prev_avg, prev_eff, prev_has = asp_stats.get(pv_cand_move, (0, 0, False))
                    asp_stats[pv_cand_move] = _update_aspiration_average_score(pv_cand_score, prev_avg, prev_eff, prev_has, last_step_nodes)
                    cur_lines.append({
                        "move": pv_cand_move, "score": pv_cand_score, "uci_score": pv_cand_uci_score,
                        "depth": current_depth, "pv": pv_cand_pv, "inexact_lower": False, "inexact_upper": False,
                    })
                    excluded_moves.append(pv_cand_move)
                    excluded_set.add(pv_cand_move)
                    _set_root_excluded(eval_scratch, excluded_moves)

            eval_scratch[ROOT_EXCL_COUNT_IDX] = np.uint64(0)
            helper_nodes_now = sum(int(hc.nodes_searched_array[0]) for hc in active_helpers) if (helpers_started and active_helpers) else 0

            if not depth_aborted:
                cur_lines.sort(key=lambda ln: ln["score"], reverse=True)
                _apply_forgotten_mate(cur_lines, current_depth, False)
                if cur_lines:
                    lost_mate = last_best_valid and abs(int(last_best_score)) >= MATE_IN_MAX_PLY and (abs(int(cur_lines[0]["score"])) < abs(int(last_best_score)) or cur_lines[0]["inexact_lower"] or cur_lines[0]["inexact_upper"])
                    if not lost_mate:
                        last_best_valid = True
                        last_best_move, last_best_score, last_best_depth, last_best_pv = cur_lines[0]["move"], cur_lines[0]["score"], current_depth, list(cur_lines[0]["pv"])
                committed_lines = cur_lines
                last_completed_depth = monitor_state[2] = current_depth
                _emit_lines(committed_lines, int(total_nodes) + helper_nodes_now)
            else:
                if cur_lines:
                    cur_lines.sort(key=lambda ln: ln["score"], reverse=True)
                    _apply_forgotten_mate(cur_lines, current_depth, True)
                    merged = list(cur_lines)
                    seen_moves = {ln["move"] for ln in merged}
                    for prev_ln in committed_lines:
                        if len(merged) >= eff_multipv:
                            break
                        if prev_ln["move"] not in seen_moves:
                            merged.append(prev_ln)
                            seen_moves.add(prev_ln["move"])
                    committed_lines = merged
                    _emit_lines(committed_lines, int(total_nodes) + helper_nodes_now)
                break

            if nodes_limit > 0 and (int(total_nodes) + helper_nodes_now) >= nodes_limit:
                stop_flag[0] = True
                break
            if maximum_time_ms > 0:
                elapsed_time_ms = (time.perf_counter() - start_time) * 1000.0
                is_fixed_movetime = optimum_time_ms <= 0 or optimum_time_ms >= maximum_time_ms
                if optimum_time_ms > 0 and elapsed_time_ms > optimum_time_ms:
                    break
                if not is_fixed_movetime and elapsed_time_ms * 2.0 > maximum_time_ms:
                    break
                if elapsed_time_ms >= maximum_time_ms:
                    break
            if not helpers_started and active_helpers and current_depth < max_depth and not stop_flag[0]:
                helpers_started = True
                gh_cnt, tt_gen_u8, max_d_i32 = np.int32(raw_ptrs[RP_GHIST_COUNT]), np.uint8(tt_generation), np.int32(max_depth)
                helper_workers = _acquire_smp_workers(len(active_helpers))
                for idx, (w, hc) in enumerate(zip(helper_workers, active_helpers)):
                    w.submit(piece_bbs, occupancy_bbs, game_state, max_d_i32, hc, np.int32(idx + 1), gh_buf, gh_cnt, tt_gen_u8)
                _start_timer_if_needed(True)
    finally:
        stop_flag[0] = True
        eval_scratch[ROOT_EXCL_COUNT_IDX] = np.uint64(0)
        if timer_stop_event is not None:
            timer_stop_event.set()
        nodes_searched_array[1] = np.uint64(0)
        if timer_thread is not None:
            timer_thread.join()
        if helper_workers:
            try:
                helper_results = [w.wait() for w in helper_workers]
            finally:
                _release_smp_workers(helper_workers)
        for hc in active_helpers:
            hc.nodes_searched_array[1] = np.uint64(0)

    for h_res in helper_results:
        if h_res is not None:
            total_search_nodes += h_res[2]
            total_q_nodes += h_res[3]
            total_tt_hits += h_res[4]

    if not committed_lines:
        fb = root_legal[0]
        committed_lines = [{"move": fb, "score": 0, "uci_score": 0, "depth": max(1, last_completed_depth), "pv": [fb], "inexact_lower": False, "inexact_upper": False}]
        _emit_lines(committed_lines, int(total_search_nodes) + int(total_q_nodes))

    if multi_pv_out is not None:
        multi_pv_out.clear()
        for rank_idx, ln in enumerate(committed_lines, start=1):
            multi_pv_out.append({
                "multipv": rank_idx, "depth": int(ln["depth"]), "score": int(ln["score"]),
                "uci_score": int(ln["uci_score"]), "move": np.uint16(ln["move"]),
                "pv": [np.uint16(m) for m in ln["pv"]],
                "inexact_lower": bool(ln["inexact_lower"]), "inexact_upper": bool(ln["inexact_upper"]),
            })

    best_ln = committed_lines[0]
    final_best_move = np.uint16(best_ln["move"])
    if max_depth >= 1 and int(final_best_move) not in root_legal:
        final_best_move = np.uint16(root_legal[0])
    return (final_best_move, int(best_ln["score"]), total_search_nodes, total_q_nodes, total_tt_hits, max(last_completed_depth, int(best_ln["depth"])))


def iterative_deepening_search(piece_bbs, occupancy_bbs, game_state, max_depth, time_config, search_context, game_history_list=None, tt_generation=0, verbose=True, num_threads=1, helper_contexts=None, multi_pv=1, multi_pv_out=None):
    """Run iterative-deepening aspiration search with optional Lazy SMP helper threads and MultiPV."""
    if int(multi_pv) > 1:
        return _iterative_deepening_multipv(
            piece_bbs, occupancy_bbs, game_state, max_depth, time_config, search_context,
            game_history_list, tt_generation, verbose, num_threads, helper_contexts,
            int(multi_pv), multi_pv_out,
        )
    search_context.eval_scratch[ROOT_EXCL_COUNT_IDX] = np.uint64(0)
    start_time = time.perf_counter()
    _age_history_tables_jit(search_context)
    raw_ptrs, stop_flag, pv_table, last_iter_pv, ss0, gh_buf = search_context.raw_ptrs, search_context.stop_flag, search_context.pv_table, search_context.last_iteration_pv, search_context.search_stack, search_context.game_history
    if game_history_list is not None:
        count = len(game_history_list)
        limit = min(count, 1024)
        start_offset = count - limit
        for i in range(limit): gh_buf[i] = game_history_list[start_offset + i]
        raw_ptrs[RP_GHIST_COUNT] = np.int64(limit)
    else: raw_ptrs[RP_GHIST_COUNT] = np.int64(0)
    raw_ptrs[RP_TT_GEN] = np.int64(int(tt_generation) & 0xFF)
    maximum_time_ms, optimum_time_ms, nodes_limit = time_config.get('maximum_time', 0), time_config.get('optimum_time', 0), time_config.get('nodes_limit', 0)
    transposition_table = search_context.transposition_table
    end_time_val = start_time + (maximum_time_ms / 1000.0) if maximum_time_ms > 0 else 0.0
    search_context.end_time = end_time_val
    stop_flag[0] = False
    last_score = average_score = avg_effort = last_completed_depth = cand_depth = last_best_depth = 0
    has_average_score = cand_valid = cand_inexact_lower = cand_inexact_upper = last_best_valid = uci_pv_sent = False
    total_nodes = total_search_nodes = total_q_nodes = total_tt_hits = np.uint64(0)
    best_move_from_last_depth, raw_ptrs[RP_LIPV_LEN] = NO_MOVE, np.int64(0)
    cand_move = last_best_move = int(NO_MOVE)
    cand_score = cand_uci_score = last_best_score = -INFINITY
    cand_pv, last_best_pv = [], []
    # Fixed-node stopping is checked directly in JIT through nodes_searched_array[1].
    timer_thread, timer_stop_event, nodes_searched_array = None, None, search_context.nodes_searched_array
    nodes_searched_array[0] = nodes_searched_array[1] = np.uint64(0)
    search_context.move_stack.fill(NO_MOVE)
    search_context.piece_stack.fill(-1)
    raw_ptrs[RP_NMP_MIN_PLY] = np.int64(0)
    pb_ptr, ob_ptr, gs_ptr, ctx_ptr = np.int64(piece_bbs.ctypes.data), np.int64(occupancy_bbs.ctypes.data), np.int64(game_state.ctypes.data), np.int64(search_context.raw_ptrs_addr)
    if int(raw_ptrs[RP_NNUE_ACTIVE]) != 0:
        nnue_init_root_raw(pb_ptr, ctx_ptr)
    active_helpers, helper_workers, helper_results = [], [], []
    helpers_started = False
    if num_threads > 1 and max_depth >= 2:
        active_helpers = _get_or_create_helper_contexts(search_context, int(num_threads) - 1, helper_contexts)
        helper_node_cap = np.uint64(max(1, int(nodes_limit))) if nodes_limit > 0 else np.uint64(0)
        bg_i64 = raw_ptrs[RP_PAWN_BG]
        for hc in active_helpers:
            hc.nodes_searched_array[1] = helper_node_cap
            hc.raw_ptrs[RP_PAWN_BG] = bg_i64
    monitor_state = [0, False, 0]

    def _start_timer_if_needed(check_helper_nodes):
        nonlocal timer_thread, timer_stop_event
        if timer_thread is not None:
            return
        if end_time_val > 0.0 or (check_helper_nodes and nodes_limit > 0 and active_helpers):
            timer_stop_event = threading.Event()
            ev = timer_stop_event
            def timer_worker():
                end_time, check_nodes = end_time_val, nodes_limit > 0 and len(active_helpers) > 0
                while not stop_flag[0]:
                    if end_time > 0.0 and time.perf_counter() >= end_time:
                        stop_flag[0] = True
                        return
                    if check_nodes and (monitor_state[1] or monitor_state[2] > 0) and monitor_state[0] + int(nodes_searched_array[0]) + sum(int(hc.nodes_searched_array[0]) for hc in active_helpers) >= nodes_limit:
                        stop_flag[0] = True
                        return
                    if ev.wait(0.002):
                        return
            timer_thread = threading.Thread(target=timer_worker, daemon=True)
            timer_thread.start()

    if end_time_val > 0.0:
        _start_timer_if_needed(False)
    try:
        for current_depth in range(1, max_depth + 1):
            if stop_flag[0]: break
            uci_pv_sent = False
            alpha, beta, delta = -INFINITY, INFINITY, ASPIRATION_WINDOW_MIN
            if current_depth > 1:
                center_score = average_score if has_average_score else last_score
                delta = max(ASPIRATION_WINDOW_MIN, ASPIRATION_WINDOW_BASE + abs(int(center_score)) // ASPIRATION_WINDOW_SCALE_DIV)
                alpha, beta = max(-INFINITY, int(center_score) - delta), min(INFINITY, int(center_score) + delta)
            raw_ptrs[RP_NODES_SEARCHED] = np.int64(0)
            nodes_searched_array[0] = np.uint64(0)
            if nodes_limit > 0:
                helper_nodes_so_far = sum(int(hc.nodes_searched_array[0]) for hc in active_helpers) if (helpers_started and active_helpers) else 0
                remaining_nodes = int(nodes_limit) - (int(total_nodes) + helper_nodes_so_far)
                if remaining_nodes <= 0 and (cand_valid or last_completed_depth > 0):
                    stop_flag[0] = True
                    break
                nodes_searched_array[1] = np.uint64(max(1, remaining_nodes))
            else:
                nodes_searched_array[1] = np.uint64(0)
            failed_high_cnt = score = last_step_nodes = 0
            stopped_in_iter = False
            while True:
                if stop_flag[0]:
                    stopped_in_iter = True
                    break
                ss0[0]['reduction'] = 0
                res = _search_raw(pb_ptr, ob_ptr, gs_ptr, np.int32(max(1, current_depth - failed_high_cnt)), np.int32(alpha), np.int32(beta), ctx_ptr, np.int32(0), np.uint16(NO_MOVE), True, False)
                score, best_move_iter = int(res[0]), res[1]
                last_step_nodes = int(res[2]) + int(res[3])
                total_search_nodes += res[2]
                total_q_nodes += res[3]
                total_tt_hits += res[4]
                iter_stopped = bool(stop_flag[0])
                if best_move_iter != NO_MOVE:
                    cand_valid, monitor_state[1], cand_move, cand_score, cand_depth = True, True, int(best_move_iter), score, current_depth
                    if score >= beta: cand_inexact_lower, cand_inexact_upper, cand_uci_score = True, False, int(beta)
                    elif score <= alpha: cand_inexact_lower, cand_inexact_upper, cand_uci_score = False, True, int(alpha)
                    else: cand_inexact_lower, cand_inexact_upper, cand_uci_score = False, False, score
                    extracted_pv, pv_row0 = [], pv_table[0]
                    for i in range(MAX_PLY):
                        m = pv_row0[i]
                        if m == NO_MOVE: break
                        extracted_pv.append(int(m))
                    cand_pv = extracted_pv if extracted_pv else [int(best_move_iter)]
                elif not iter_stopped:
                    cand_valid, cand_move, cand_score, cand_uci_score, cand_depth = False, int(NO_MOVE), score, score, current_depth
                    cand_inexact_lower = cand_inexact_upper = False
                    cand_pv = []
                if iter_stopped:
                    stopped_in_iter = True
                    break
                if score <= alpha:
                    beta, alpha, failed_high_cnt = alpha, max(-INFINITY, score - delta), 0
                    delta += max(1, ASPIRATION_WINDOW_GROW_NUM * delta // 128)
                elif score >= beta:
                    alpha, beta, failed_high_cnt = max(beta - delta, alpha), min(INFINITY, score + delta), failed_high_cnt + 1
                    delta += max(1, ASPIRATION_WINDOW_GROW_NUM * delta // 128)
                else: break
            total_nodes += np.uint64(raw_ptrs[RP_NODES_SEARCHED])
            nodes_searched_array[0] = np.uint64(0)
            monitor_state[0] = int(total_nodes)
            helper_nodes_now = sum(int(hc.nodes_searched_array[0]) for hc in active_helpers) if (helpers_started and active_helpers) else 0
            if not stopped_in_iter and cand_move == int(NO_MOVE):
                _id_tt_key = np.uint64(get_tt_key(game_state[4], int(game_state[3])))
                _id_tt_flag, _id_tt_best_move = probe_tt_best_move(transposition_table, _id_tt_key)
                if _id_tt_flag != TT_FLAG_NONE and _id_tt_best_move != NO_MOVE:
                    cand_move, cand_valid, cand_pv = int(_id_tt_best_move), True, [int(_id_tt_best_move)]
                elif pv_table[0, 0] != NO_MOVE:
                    cand_move, cand_valid, cand_pv = int(pv_table[0, 0]), True, [int(pv_table[0, 0])]
            (cand_move, cand_score, cand_uci_score, cand_depth, cand_inexact_lower, cand_inexact_upper, cand_pv, last_best_valid, last_best_move, last_best_score, last_best_depth, last_best_pv, rolled_back) = apply_root_iteration_guards(cand_valid, cand_move, cand_score, cand_uci_score, cand_depth, cand_inexact_lower, cand_inexact_upper, cand_pv, last_best_valid, last_best_move, last_best_score, last_best_depth, last_best_pv, current_depth, stopped_in_iter)
            if rolled_back:
                uci_pv_sent = False
            if stopped_in_iter:
                if verbose: log_info(f"Search stopped at depth {current_depth} due to limit.")
                break
            last_completed_depth = monitor_state[2] = current_depth
            last_score = cand_score if cand_valid else score
            average_score, avg_effort, has_average_score = _update_aspiration_average_score(last_score, average_score, avg_effort, has_average_score, last_step_nodes)
            best_move_from_last_depth = np.uint16(cand_move)
            lpv_len = min(len(cand_pv), MAX_PLY)
            for i in range(lpv_len): last_iter_pv[i] = np.uint16(cand_pv[i])
            raw_ptrs[RP_LIPV_LEN] = np.int64(lpv_len)
            elapsed_time_ms = (time.perf_counter() - start_time) * 1000
            if verbose:
                _print_uci_info(current_depth, format_score_for_uci(cand_uci_score if cand_valid else score), "", int(total_nodes) + helper_nodes_now, elapsed_time_ms, transposition_table, np.uint8(raw_ptrs[RP_TT_GEN]), cand_pv)
                uci_pv_sent = True
            if nodes_limit > 0 and (int(total_nodes) + helper_nodes_now) >= nodes_limit:
                stop_flag[0] = True
                if verbose: log_info(f"Search stopped at depth {current_depth} due to limit.")
                break
            if maximum_time_ms > 0:
                is_fixed_movetime = optimum_time_ms <= 0 or optimum_time_ms >= maximum_time_ms
                if optimum_time_ms > 0 and elapsed_time_ms > optimum_time_ms:
                    if verbose: log_info(f"Optimum time reached at depth {current_depth}. Stopping.")
                    break
                if not is_fixed_movetime and elapsed_time_ms * 2.0 > maximum_time_ms:
                    if verbose: log_info(f"Predictive termination at depth {current_depth} to avoid timeout.")
                    break
                if elapsed_time_ms >= maximum_time_ms:
                    if verbose: log_info(f"Maximum time reached at depth {current_depth}. Stopping.")
                    break
            if not helpers_started and active_helpers and current_depth < max_depth and not stop_flag[0]:
                helpers_started = True
                gh_cnt, tt_gen_u8, max_d_i32 = np.int32(raw_ptrs[RP_GHIST_COUNT]), np.uint8(tt_generation), np.int32(max_depth)
                helper_workers = _acquire_smp_workers(len(active_helpers))
                for idx, (w, hc) in enumerate(zip(helper_workers, active_helpers)):
                    w.submit(piece_bbs, occupancy_bbs, game_state, max_d_i32, hc, np.int32(idx + 1), gh_buf, gh_cnt, tt_gen_u8)
                _start_timer_if_needed(True)
    finally:
        stop_flag[0] = True
        if timer_stop_event is not None: timer_stop_event.set()
        nodes_searched_array[1] = np.uint64(0)
        if timer_thread is not None: timer_thread.join()
        if helper_workers:
            try:
                helper_results = [w.wait() for w in helper_workers]
            finally:
                _release_smp_workers(helper_workers)
        for hc in active_helpers: hc.nodes_searched_array[1] = np.uint64(0)
    for h_res in helper_results:
        if h_res is not None:
            total_search_nodes += h_res[2]
            total_q_nodes += h_res[3]
            total_tt_hits += h_res[4]
    thread0_result = RootThreadResult(0, cand_move if cand_valid else int(NO_MOVE), cand_score if cand_valid else -INFINITY, cand_uci_score if cand_valid else -INFINITY, cand_depth if cand_valid else int(last_completed_depth), cand_pv if cand_valid else [], len(cand_pv) if cand_valid else 0, cand_inexact_lower if cand_valid else False, cand_inexact_upper if cand_valid else False)
    def _helper_result(idx, h_res):
        h_move, h_score, _, _, _, h_depth, h_uci_score, h_il, h_iu, h_pv_len = h_res
        hc, pv_count = active_helpers[idx], max(0, min(int(h_pv_len), MAX_PLY))
        h_pv = [int(hc.last_iteration_pv[i]) for i in range(pv_count)] or ([int(h_move)] if int(h_move) != int(NO_MOVE) else [])
        return RootThreadResult(idx + 1, h_move, h_score, h_uci_score, h_depth, h_pv, len(h_pv), h_il, h_iu)
    helper_thread_results = [_helper_result(idx, h_res) for idx, h_res in enumerate(helper_results) if h_res is not None]
    is_fixed_depth = int(max_depth) < MAX_PLY and int(maximum_time_ms) <= 0 and int(optimum_time_ms) <= 0 and int(nodes_limit) <= 0
    best_thread = thread0_result if (not helper_thread_results or (is_fixed_depth and thread0_result.is_valid())) else select_best_thread([thread0_result] + helper_thread_results)
    if best_thread is not None and best_thread.is_valid():
        final_best_move, last_score, last_completed_depth = np.uint16(best_thread.move), int(best_thread.score), int(best_thread.depth)
        if verbose and (best_thread.thread_id != 0 or not uci_pv_sent):
            bound_suffix = " lowerbound" if best_thread.inexact_lower else (" upperbound" if best_thread.inexact_upper else "")
            _print_uci_info(max(1, int(best_thread.depth)), format_score_for_uci(int(best_thread.uci_score)), bound_suffix, int(total_search_nodes) + int(total_q_nodes), (time.perf_counter() - start_time) * 1000, transposition_table, np.uint8(raw_ptrs[RP_TT_GEN]), best_thread.pv or [int(best_thread.move)])
    else:
        final_best_move = best_move_from_last_depth
        if not cand_valid and cand_depth > 0: last_score = int(cand_score)
    if max_depth >= 1:
        legal_moves = generate_legal_moves(piece_bbs, occupancy_bbs, game_state)
        if len(legal_moves) > 0 and final_best_move not in legal_moves: final_best_move = legal_moves[0]
    return (final_best_move, last_score, total_search_nodes, total_q_nodes, total_tt_hits, last_completed_depth)


def format_score_for_uci(score):
    if abs(score) >= MATE_IN_MAX_PLY:
        return f"mate {(MATE_SCORE - score + 1) // 2}" if score > 0 else f"mate {-(MATE_SCORE + score + 1) // 2}"
    return f"cp {score}"
