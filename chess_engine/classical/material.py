"""Material hash table and polynomial material imbalance evaluation (SF11 style)."""
import numba
import numpy as np

from chess_engine.classical.constants import (
    IMBALANCE_QUADRATIC_OURS, IMBALANCE_QUADRATIC_THEIRS, IMBALANCE_DIVISOR,
    IMBALANCE_SCALE_MG, IMBALANCE_SCALE_EG,
    MG_MATERIAL_VALUES, EG_MATERIAL_VALUES,
    PHASE_MIDGAME, PHASE_ENDGAME_RATIO_NUM, PHASE_ENDGAME_RATIO_DEN,
    MATERIAL_TABLE_MASK,
)

# Must match tune_eval_match.eval_weights
_EW_IMB_SCALE_MG, _EW_IMB_SCALE_EG, _EW_IMB_DIV = 44, 45, 63
_MAT_EW_N_MG, _MAT_EW_N_EG = 36, 37
_MAT_EW_B_MG, _MAT_EW_B_EG = 38, 39
_MAT_EW_R_MG, _MAT_EW_R_EG = 40, 41
_MAT_EW_Q_MG, _MAT_EW_Q_EG = 42, 43


@numba.njit(cache=True, inline="always")
def _trunc_div(n, d):
    return n // d if n >= 0 else -((-n) // d)


@numba.njit(cache=True, inline="always")
def _imbalance_side(ours, theirs):
    bonus = np.int32(0)
    for pt1 in range(6):
        if ours[pt1] == 0:
            continue
        v = np.int32(0)
        for pt2 in range(pt1 + 1):
            v += IMBALANCE_QUADRATIC_OURS[pt1, pt2] * ours[pt2]
            v += IMBALANCE_QUADRATIC_THEIRS[pt1, pt2] * theirs[pt2]
        bonus += ours[pt1] * v
    return bonus


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def compute_imbalance(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew):
    """Compute SF11-style polynomial material imbalance using runtime ew scales."""
    if cnt_0 == cnt_6 and cnt_1 == cnt_7 and cnt_2 == cnt_8 and cnt_3 == cnt_9 and cnt_4 == cnt_10:
        return np.int32(0), np.int32(0)

    scale_mg = ew[_EW_IMB_SCALE_MG]
    scale_eg = ew[_EW_IMB_SCALE_EG]
    imb_div = max(np.int32(1), ew[_EW_IMB_DIV])
    w = (np.int32(1) if cnt_2 > 1 else np.int32(0), np.int32(cnt_0), np.int32(cnt_1), np.int32(cnt_2), np.int32(cnt_3), np.int32(cnt_4))
    b = (np.int32(1) if cnt_8 > 1 else np.int32(0), np.int32(cnt_6), np.int32(cnt_7), np.int32(cnt_8), np.int32(cnt_9), np.int32(cnt_10))
    raw = _trunc_div(_imbalance_side(w, b) - _imbalance_side(b, w), imb_div)
    return _trunc_div(raw * scale_mg, np.int32(100)), _trunc_div(raw * scale_eg, np.int32(100))


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _probe_material_table_raw(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew, mt):
    """Per-thread Material Hash Table lookup/fill on raw ndarray without StructRef NRT."""
    cnts = (cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10)
    mat_key = np.uint64(0)
    for i in range(10):
        mat_key |= (np.uint64(cnts[i]) & np.uint64(0x3F)) << np.uint64(i * 6)

    ew_sig = np.uint64(0x517CC1B727220A95)
    for ew_i in range(36, 46):
        ew_sig = (ew_sig ^ np.uint64(np.uint32(ew[ew_i]))) * np.uint64(0x9E3779B97F4A7C15)
    ew_sig = (ew_sig ^ np.uint64(np.uint32(ew[_EW_IMB_DIV]))) * np.uint64(0x9E3779B97F4A7C15)
    ew_sig ^= ew_sig >> np.uint64(29)

    idx = int(((mat_key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(51)) & MATERIAL_TABLE_MASK)
    if mt[idx]['key'] == mat_key and mt[idx]['ew_sig'] == ew_sig:
        return mt[idx]['mg_val'], mt[idx]['eg_val'], mt[idx]['npm'], mt[idx]['phase']

    mat_1_mg, mat_1_eg = ew[_MAT_EW_N_MG], ew[_MAT_EW_N_EG]
    mat_2_mg, mat_2_eg = ew[_MAT_EW_B_MG], ew[_MAT_EW_B_EG]
    mat_3_mg, mat_3_eg = ew[_MAT_EW_R_MG], ew[_MAT_EW_R_EG]
    mat_4_mg, mat_4_eg = ew[_MAT_EW_Q_MG], ew[_MAT_EW_Q_EG]

    mat_mg = (
        np.int32(cnt_0 - cnt_6) * MG_MATERIAL_VALUES[0]
        + np.int32(cnt_1 - cnt_7) * mat_1_mg + np.int32(cnt_2 - cnt_8) * mat_2_mg
        + np.int32(cnt_3 - cnt_9) * mat_3_mg + np.int32(cnt_4 - cnt_10) * mat_4_mg
    )
    mat_eg = (
        np.int32(cnt_0 - cnt_6) * EG_MATERIAL_VALUES[0]
        + np.int32(cnt_1 - cnt_7) * mat_1_eg + np.int32(cnt_2 - cnt_8) * mat_2_eg
        + np.int32(cnt_3 - cnt_9) * mat_3_eg + np.int32(cnt_4 - cnt_10) * mat_4_eg
    )
    w_npm = np.int32(cnt_1) * mat_1_mg + np.int32(cnt_2) * mat_2_mg + np.int32(cnt_3) * mat_3_mg + np.int32(cnt_4) * mat_4_mg
    b_npm = np.int32(cnt_7) * mat_1_mg + np.int32(cnt_8) * mat_2_mg + np.int32(cnt_9) * mat_3_mg + np.int32(cnt_10) * mat_4_mg
    npm = np.int32(w_npm + b_npm)

    mid_lim = np.int32(2 * (2 * mat_1_mg + 2 * mat_2_mg + 2 * mat_3_mg + mat_4_mg))
    end_lim = np.int32((mid_lim * PHASE_ENDGAME_RATIO_NUM + PHASE_ENDGAME_RATIO_DEN // 2) // PHASE_ENDGAME_RATIO_DEN)
    npm_clamped = min(mid_lim, max(end_lim, npm))
    phase_den = mid_lim - end_lim
    phase = PHASE_MIDGAME if phase_den <= 0 else np.int32(((npm_clamped - end_lim) * PHASE_MIDGAME) // phase_den)

    mg_imb, eg_imb = compute_imbalance(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew)
    mg_val, eg_val = np.int32(mat_mg + mg_imb), np.int32(mat_eg + eg_imb)

    mt[idx]['key'], mt[idx]['ew_sig'] = mat_key, ew_sig
    mt[idx]['mg_val'], mt[idx]['eg_val'] = mg_val, eg_val
    mt[idx]['npm'], mt[idx]['phase'] = npm, phase
    return mg_val, eg_val, npm, phase


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def probe_material_table(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew, search_context):
    """Per-thread Material Hash Table wrapper accepting SearchContext."""
    return _probe_material_table_raw(
        cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew, search_context.material_table
    )
