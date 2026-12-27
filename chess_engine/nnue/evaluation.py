"""NNUE evaluation wrapper (SCReLU + specialized endgame short-circuit + SF19 rule50 damping)."""

import numba
import numpy as np

from chess_engine.classical.constants import (
    PINNED_UNCOMPUTED_SENTINEL,
    VALUE_KNOWN_WIN,
)
from chess_engine.classical.endgame import _call_eval_special_eg_sym
from chess_engine.classical.engine_types import (
    RP_EW,
    RP_NNUE_L0W,
    _ld_eg_mat,
    _ld_mg_mat,
    _ptrs,
    array_data_ptr,
    as_ctx_ptr,
    bind_network_to_context,
    create_default_search_context,
    int_to_ptr,
    make_direct_sym_caller,
    njit_sig,
)
from chess_engine.classical.material import _trunc_div
from chess_engine.nnue.nnue_net import _call_nnue_forward_sym, get_active_network

_DEFAULT_EVAL_CTX = None
_EW_MAT_N_MG, _EW_MAT_N_EG, _EW_MAT_B_MG, _EW_MAT_B_EG = 36, 37, 38, 39
_EW_MAT_R_MG, _EW_MAT_R_EG, _EW_MAT_Q_MG, _EW_MAT_Q_EG = 40, 41, 42, 43


@numba.njit(cache=True, inline="always")
def _material_mg_eg(pt, ew):
    if pt == 1:
        return ew[_EW_MAT_N_MG], ew[_EW_MAT_N_EG]
    if pt == 2:
        return ew[_EW_MAT_B_MG], ew[_EW_MAT_B_EG]
    if pt == 3:
        return ew[_EW_MAT_R_MG], ew[_EW_MAT_R_EG]
    if pt == 4:
        return ew[_EW_MAT_Q_MG], ew[_EW_MAT_Q_EG]
    return _ld_mg_mat(pt), _ld_eg_mat(pt)


from chess_engine.nnue.nnue_simd import fast_trunc_div_i64, make_fast_div_params

_RULE50_DIV_M, _RULE50_DIV_S = make_fast_div_params(199)
_RULE50_M_U64 = np.uint64(_RULE50_DIV_M)
_RULE50_S_U64 = np.uint64(_RULE50_DIV_S)


@numba.njit(cache=True, inline="always")
def _apply_rule50_damping(val, rule50):
    """SF19 smooth linear 50-move damping matching classical/evaluation.py (0 idiv)."""
    r = np.int64(rule50)
    if r <= np.int64(0):
        return np.int32(val)
    v = np.int64(val)
    return np.int32(v - fast_trunc_div_i64(v * r, _RULE50_M_U64, _RULE50_S_U64))


eval_return_type = numba.types.Tuple([numba.int32, numba.uint64, numba.uint64])
_EVAL_POS_ARG_TYS = (numba.int64, numba.int64, numba.int64, numba.int32, numba.int64)
_call_eval_nnue_sym = make_direct_sym_caller("nnue_fn_eval_pos", eval_return_type, _EVAL_POS_ARG_TYS)
_call_eval_pos_sym = _call_eval_nnue_sym


@njit_sig(eval_return_type(*_EVAL_POS_ARG_TYS), fn_sym="nnue_fn_eval_pos", cache=True, nogil=True, boundscheck=False, fastmath=True, inline="never")
def _evaluate_position_raw(pb_ptr, ob_ptr, gs_ptr, ply, ctx_ptr):
    """Zero-NRT NNUE evaluation with specialized endgame override and rule50 damping."""
    piece_bbs = int_to_ptr(pb_ptr, np.uint64)
    game_state = int_to_ptr(gs_ptr, np.uint64)
    side_to_move = game_state[0]
    r50 = game_state[3]

    wp, wn, wb, wr, wq = piece_bbs[0], piece_bbs[1], piece_bbs[2], piece_bbs[3], piece_bbs[4]
    bp, bn, bb, br, bq = piece_bbs[6], piece_bbs[7], piece_bbs[8], piece_bbs[9], piece_bbs[10]
    w_nk = wp | wn | wb | wr | wq
    b_nk = bp | bn | bb | br | bq
    if (w_nk & (w_nk - np.uint64(1))) == np.uint64(0) or (b_nk & (b_nk - np.uint64(1))) == np.uint64(0):
        ew = int_to_ptr(_ptrs(ctx_ptr)[RP_EW], np.int32)
        m1_m, m1_e = _material_mg_eg(1, ew)
        m2_m, m2_e = _material_mg_eg(2, ew)
        m3_m, m3_e = _material_mg_eg(3, ew)
        m4_m, m4_e = _material_mg_eg(4, ew)
        hit, sp_sc = _call_eval_special_eg_sym(
            pb_ptr, ob_ptr, gs_ptr, np.int32(0),
            _ld_mg_mat(0), m1_m, m2_m, m3_m, m4_m,
            _ld_eg_mat(0), m1_e, m2_e, m3_e, m4_e,
        )
        if hit:
            return (
                np.int32(sp_sc if side_to_move == 0 else -sp_sc),
                PINNED_UNCOMPUTED_SENTINEL,
                PINNED_UNCOMPUTED_SENTINEL,
            )

    val = _call_nnue_forward_sym(pb_ptr, ob_ptr, gs_ptr, np.int32(ply), ctx_ptr)
    val = _apply_rule50_damping(val, r50)
    if val >= VALUE_KNOWN_WIN:
        val = np.int32(VALUE_KNOWN_WIN - 1)
    elif val <= -VALUE_KNOWN_WIN:
        val = np.int32(-VALUE_KNOWN_WIN + 1)
    return np.int32(val), PINNED_UNCOMPUTED_SENTINEL, PINNED_UNCOMPUTED_SENTINEL


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline="always")
def _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, ply, search_context):
    """Compatibility wrapper forwarding arrays & SearchContext/ptr to zero-NRT _evaluate_position_raw."""
    ctx_p = as_ctx_ptr(search_context)
    return _call_eval_nnue_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), np.int32(ply), ctx_p)


def evaluate_position(piece_bbs, occupancy_bbs, game_state, lazy: bool = False, ctx=None):
    """Pure-Python convenience wrapper (always forces root refresh at ply=0)."""
    global _DEFAULT_EVAL_CTX
    if ctx is None:
        if _DEFAULT_EVAL_CTX is None:
            _DEFAULT_EVAL_CTX = create_default_search_context(tt_mb=1, net=get_active_network())
        ctx = _DEFAULT_EVAL_CTX
    elif int(ctx.raw_ptrs[RP_NNUE_L0W]) == 0:
        bind_network_to_context(ctx, get_active_network(), enable=False)
    ctx.nnue_acc_valid[0] = np.uint8(0)
    return _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, np.int32(0), ctx)
