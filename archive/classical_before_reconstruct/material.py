# chess_engine/classical/material.py

import numba
import numpy as np

from chess_engine.classical_old.constants import (
    IMBALANCE_QUADRATIC_OURS, IMBALANCE_QUADRATIC_THEIRS, IMBALANCE_DIVISOR,
    IMBALANCE_SCALE_MG, IMBALANCE_SCALE_EG,
    MG_MATERIAL_VALUES, EG_MATERIAL_VALUES,
    PHASE_MIDGAME, PHASE_ENDGAME_RATIO_NUM, PHASE_ENDGAME_RATIO_DEN,
    MATERIAL_TABLE_MASK,
)

# Must match tune_eval_match.eval_weights
_EW_IMB_SCALE_MG = 44
_EW_IMB_SCALE_EG = 45
_EW_IMB_DIV = 63
_MAT_EW_N_MG = 36
_MAT_EW_N_EG = 37
_MAT_EW_B_MG = 38
_MAT_EW_B_EG = 39
_MAT_EW_R_MG = 40
_MAT_EW_R_EG = 41
_MAT_EW_Q_MG = 42
_MAT_EW_Q_EG = 43


@numba.njit(cache=True, inline="always")
def _ew_get_mat(ew, use_ew, idx, default):
    if use_ew:
        return ew[idx]
    return np.int32(default)


@numba.njit(cache=True, inline="always")
def _trunc_div(n, d):
    return n // d if n >= 0 else -((-n) // d)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def compute_imbalance(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10,
                      ew, use_ew):
    """
    Compute polynomial material imbalance (SF11 material.cpp style).
    Scale MG/EG are runtime-tunable via ew (match-SPSA). Quadratic tables fixed.
    """
    if cnt_0 == cnt_6 and cnt_1 == cnt_7 and cnt_2 == cnt_8 and cnt_3 == cnt_9 and cnt_4 == cnt_10:
        return np.int32(0), np.int32(0)

    scale_mg = _ew_get_mat(ew, use_ew, _EW_IMB_SCALE_MG, IMBALANCE_SCALE_MG)
    scale_eg = _ew_get_mat(ew, use_ew, _EW_IMB_SCALE_EG, IMBALANCE_SCALE_EG)
    imb_div = max(np.int32(1), _ew_get_mat(ew, use_ew, _EW_IMB_DIV, IMBALANCE_DIVISOR))

    w_bp = np.int32(1) if cnt_2 > 1 else np.int32(0)
    b_bp = np.int32(1) if cnt_8 > 1 else np.int32(0)

    w = (w_bp, np.int32(cnt_0), np.int32(cnt_1), np.int32(cnt_2),
         np.int32(cnt_3), np.int32(cnt_4))
    b = (b_bp, np.int32(cnt_6), np.int32(cnt_7), np.int32(cnt_8),
         np.int32(cnt_9), np.int32(cnt_10))

    w_bonus = np.int32(0)
    for pt1 in range(6):
        if w[pt1] == 0:
            continue
        v = np.int32(0)
        for pt2 in range(pt1 + 1):
            v += IMBALANCE_QUADRATIC_OURS[pt1, pt2] * w[pt2]
            v += IMBALANCE_QUADRATIC_THEIRS[pt1, pt2] * b[pt2]
        w_bonus += w[pt1] * v

    b_bonus = np.int32(0)
    for pt1 in range(6):
        if b[pt1] == 0:
            continue
        v = np.int32(0)
        for pt2 in range(pt1 + 1):
            v += IMBALANCE_QUADRATIC_OURS[pt1, pt2] * b[pt2]
            v += IMBALANCE_QUADRATIC_THEIRS[pt1, pt2] * w[pt2]
        b_bonus += b[pt1] * v

    raw = _trunc_div(w_bonus - b_bonus, imb_div)
    mg_imbalance = _trunc_div(raw * scale_mg, np.int32(100))
    eg_imbalance = _trunc_div(raw * scale_eg, np.int32(100))
    return mg_imbalance, eg_imbalance


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def probe_material_table(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10,
                         ew, search_context):
    """
    Per-thread 8,192-entry Material Hash Table (SF11 material.cpp style).
    Caches material MG/EG balance, imbalance, npm, and game phase keyed by
    all 10 non-king piece counts + runtime material/imbalance ew signature.
    """
    mat_key = (
        (np.uint64(cnt_0) & np.uint64(0x3F))
        | ((np.uint64(cnt_1) & np.uint64(0x3F)) << np.uint64(6))
        | ((np.uint64(cnt_2) & np.uint64(0x3F)) << np.uint64(12))
        | ((np.uint64(cnt_3) & np.uint64(0x3F)) << np.uint64(18))
        | ((np.uint64(cnt_4) & np.uint64(0x3F)) << np.uint64(24))
        | ((np.uint64(cnt_6) & np.uint64(0x3F)) << np.uint64(30))
        | ((np.uint64(cnt_7) & np.uint64(0x3F)) << np.uint64(36))
        | ((np.uint64(cnt_8) & np.uint64(0x3F)) << np.uint64(42))
        | ((np.uint64(cnt_9) & np.uint64(0x3F)) << np.uint64(48))
        | ((np.uint64(cnt_10) & np.uint64(0x3F)) << np.uint64(54))
    )

    ew_sig = np.uint64(0x517CC1B727220A95)
    for ew_i in range(36, 46):
        ew_sig = (ew_sig ^ np.uint64(np.uint32(ew[ew_i]))) * np.uint64(0x9E3779B97F4A7C15)
    ew_sig = (ew_sig ^ np.uint64(np.uint32(ew[_EW_IMB_DIV]))) * np.uint64(0x9E3779B97F4A7C15)
    ew_sig ^= ew_sig >> np.uint64(29)

    idx = int(((mat_key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(51)) & MATERIAL_TABLE_MASK)
    mt = search_context.material_table
    entry = mt[idx]
    if entry['key'] == mat_key and entry['ew_sig'] == ew_sig:
        return entry['mg_val'], entry['eg_val'], entry['npm'], entry['phase']

    mat_1_mg = ew[_MAT_EW_N_MG]
    mat_1_eg = ew[_MAT_EW_N_EG]
    mat_2_mg = ew[_MAT_EW_B_MG]
    mat_2_eg = ew[_MAT_EW_B_EG]
    mat_3_mg = ew[_MAT_EW_R_MG]
    mat_3_eg = ew[_MAT_EW_R_EG]
    mat_4_mg = ew[_MAT_EW_Q_MG]
    mat_4_eg = ew[_MAT_EW_Q_EG]

    mat_mg = (
        np.int32(cnt_0 - cnt_6) * MG_MATERIAL_VALUES[0]
        + np.int32(cnt_1 - cnt_7) * mat_1_mg
        + np.int32(cnt_2 - cnt_8) * mat_2_mg
        + np.int32(cnt_3 - cnt_9) * mat_3_mg
        + np.int32(cnt_4 - cnt_10) * mat_4_mg
    )
    mat_eg = (
        np.int32(cnt_0 - cnt_6) * EG_MATERIAL_VALUES[0]
        + np.int32(cnt_1 - cnt_7) * mat_1_eg
        + np.int32(cnt_2 - cnt_8) * mat_2_eg
        + np.int32(cnt_3 - cnt_9) * mat_3_eg
        + np.int32(cnt_4 - cnt_10) * mat_4_eg
    )

    w_npm = np.int32(cnt_1) * mat_1_mg + np.int32(cnt_2) * mat_2_mg + np.int32(cnt_3) * mat_3_mg + np.int32(cnt_4) * mat_4_mg
    b_npm = np.int32(cnt_7) * mat_1_mg + np.int32(cnt_8) * mat_2_mg + np.int32(cnt_9) * mat_3_mg + np.int32(cnt_10) * mat_4_mg
    npm = np.int32(w_npm + b_npm)

    midgame_limit = np.int32(2 * (2 * mat_1_mg + 2 * mat_2_mg + 2 * mat_3_mg + mat_4_mg))
    endgame_limit = np.int32(
        (midgame_limit * PHASE_ENDGAME_RATIO_NUM + PHASE_ENDGAME_RATIO_DEN // 2)
        // PHASE_ENDGAME_RATIO_DEN
    )
    npm_clamped = npm
    if npm_clamped < endgame_limit:
        npm_clamped = endgame_limit
    elif npm_clamped > midgame_limit:
        npm_clamped = midgame_limit
    phase_denominator = midgame_limit - endgame_limit
    if phase_denominator <= 0:
        phase = PHASE_MIDGAME
    else:
        phase = np.int32(((npm_clamped - endgame_limit) * PHASE_MIDGAME) // phase_denominator)

    mg_imb, eg_imb = compute_imbalance(
        cnt_0, cnt_1, cnt_2, cnt_3, cnt_4,
        cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew, True,
    )
    mg_val = np.int32(mat_mg + mg_imb)
    eg_val = np.int32(mat_eg + eg_imb)

    mt[idx]['key'] = mat_key
    mt[idx]['ew_sig'] = ew_sig
    mt[idx]['mg_val'] = mg_val
    mt[idx]['eg_val'] = eg_val
    mt[idx]['npm'] = npm
    mt[idx]['phase'] = phase
    return mg_val, eg_val, npm, phase
