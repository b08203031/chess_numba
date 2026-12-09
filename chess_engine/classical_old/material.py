"""Material hash table and polynomial material imbalance evaluation (SF11 style)."""
import numba
import numpy as np

from chess_engine.classical_old.constants import (
    IMBALANCE_QUADRATIC_OURS, IMBALANCE_QUADRATIC_THEIRS, IMBALANCE_DIVISOR,
    IMBALANCE_SCALE_MG, IMBALANCE_SCALE_EG,
    MG_MATERIAL_VALUES, EG_MATERIAL_VALUES,
    PHASE_MIDGAME, PHASE_ENDGAME_RATIO_NUM, PHASE_ENDGAME_RATIO_DEN,
    MATERIAL_TABLE_MASK, MATERIAL_TABLE_SIZE,
)
from chess_engine.classical_old.engine_types import (
    int_to_ptr, carray_from_addr, array_data_ptr, numba_material_table_entry_type, njit_sig,
    make_direct_sym_caller,
)

# Must match tune_eval_match.eval_weights
_EW_IMB_SCALE_MG, _EW_IMB_SCALE_EG, _EW_IMB_DIV = 44, 45, 63
_MAT_EW_N_MG, _MAT_EW_N_EG = 36, 37
_MAT_EW_B_MG, _MAT_EW_B_EG = 38, 39
_MAT_EW_R_MG, _MAT_EW_R_EG = 40, 41
_MAT_EW_Q_MG, _MAT_EW_Q_EG = 42, 43


@numba.njit(cache=True, inline="always")
def _trunc_div(n, d):
    if d > 0 and (d & (d - 1)) == 0:
        x = np.int64(n)
        d64 = np.int64(d)
        adj = (x >> np.int64(63)) & (d64 - np.int64(1))
        # Exact shift loop constant-folded when d is literal
        val = x + adj
        s = val // d64 if d64 == 0 else val
        k = 0
        t = d64
        while t > 1:
            t >>= np.int64(1)
            k += 1
        return s >> np.int64(k)
    return n // d if n >= 0 else -((-n) // d)


@numba.njit(cache=True, inline="always")
def _trunc_div_pow2(n, k):
    """Branchless signed truncation division by 2**k (exact for all int64)."""
    x = np.int64(n)
    k64 = np.int64(k)
    mask = (np.int64(1) << k64) - np.int64(1)
    return (x + ((x >> np.int64(63)) & mask)) >> k64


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


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline="always")
def compute_imbalance_ptr(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew_ptr):
    """Compute SF11 polynomial material imbalance on raw ew int32* pointer."""
    if cnt_0 == cnt_6 and cnt_1 == cnt_7 and cnt_2 == cnt_8 and cnt_3 == cnt_9 and cnt_4 == cnt_10:
        return np.int32(0), np.int32(0)
    ew = int_to_ptr(ew_ptr, np.int32)
    scale_mg, scale_eg, imb_div = ew[_EW_IMB_SCALE_MG], ew[_EW_IMB_SCALE_EG], max(np.int32(1), ew[_EW_IMB_DIV])
    w = (np.int32(1) if cnt_2 > 1 else np.int32(0), np.int32(cnt_0), np.int32(cnt_1), np.int32(cnt_2), np.int32(cnt_3), np.int32(cnt_4))
    b = (np.int32(1) if cnt_8 > 1 else np.int32(0), np.int32(cnt_6), np.int32(cnt_7), np.int32(cnt_8), np.int32(cnt_9), np.int32(cnt_10))
    raw = _trunc_div(_imbalance_side(w, b) - _imbalance_side(b, w), imb_div)
    return _trunc_div(raw * scale_mg, np.int32(100)), _trunc_div(raw * scale_eg, np.int32(100))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline="always")
def compute_imbalance(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew):
    """Compute SF11-style polynomial material imbalance using runtime ew scales."""
    return compute_imbalance_ptr(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, array_data_ptr(ew))


_FILL_MAT_RET_TY = numba.types.UniTuple(numba.int32, 4)
_FILL_MAT_ARG_TYS = (
    numba.int32, numba.int32, numba.int32, numba.int32, numba.int32,
    numba.int32, numba.int32, numba.int32, numba.int32, numba.int32,
    numba.int64, numba.int64, numba.uint64, numba.uint64, numba.int64,
)
_call_fill_mat_tbl_sym = make_direct_sym_caller("chess_old_fn_fill_mat_tbl", _FILL_MAT_RET_TY, _FILL_MAT_ARG_TYS)


@njit_sig(_FILL_MAT_RET_TY(*_FILL_MAT_ARG_TYS), fn_sym="chess_old_fn_fill_mat_tbl", cache=True, boundscheck=False, fastmath=True, inline='never')
def _fill_material_table_ptr(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew_ptr, mt_ptr, mat_key, ew_sig, idx):
    """Out-of-line material table miss fill (imbalance + phase calculation)."""
    ew = int_to_ptr(ew_ptr, np.int32)
    mt = carray_from_addr(mt_ptr, (MATERIAL_TABLE_SIZE,), numba_material_table_entry_type)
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

    mg_imb, eg_imb = compute_imbalance_ptr(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew_ptr)
    mg_val, eg_val = np.int32(mat_mg + mg_imb), np.int32(mat_eg + eg_imb)

    mt[idx]['key'], mt[idx]['ew_sig'] = mat_key, ew_sig
    mt[idx]['mg_val'], mt[idx]['eg_val'] = mg_val, eg_val
    mt[idx]['npm'], mt[idx]['phase'] = npm, phase
    return mg_val, eg_val, npm, phase


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _probe_material_table_ptr(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew_ptr, mt_ptr):
    """Inline exact-hit Material Hash Table lookup delegating misses to _fill_material_table_ptr."""
    ew = int_to_ptr(ew_ptr, np.int32)
    mt = carray_from_addr(mt_ptr, (MATERIAL_TABLE_SIZE,), numba_material_table_entry_type)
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

    ew64 = int_to_ptr(ew_ptr, np.uint64)
    ew_sig = (
        (ew64[18] * np.uint64(0x9E3779B97F4A7C15) + ew64[19] * np.uint64(0xBF58476D1CE4E5B9))
        ^ (ew64[20] * np.uint64(0x94D049BB133111EB) + ew64[21] * np.uint64(0xD6E8FEB86659FD93))
        ^ (ew64[22] * np.uint64(0xA0761D6478BD642F) + np.uint64(np.uint32(ew[_EW_IMB_DIV])) * np.uint64(0xE7037ED1A0B428DB))
    )
    ew_sig ^= ew_sig >> np.uint64(29)

    idx = int(((mat_key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(51)) & MATERIAL_TABLE_MASK)
    entry = mt[idx]
    if entry['key'] == mat_key and entry['ew_sig'] == ew_sig:
        return entry['mg_val'], entry['eg_val'], entry['npm'], entry['phase']
    return _call_fill_mat_tbl_sym(np.int32(cnt_0), np.int32(cnt_1), np.int32(cnt_2), np.int32(cnt_3), np.int32(cnt_4), np.int32(cnt_6), np.int32(cnt_7), np.int32(cnt_8), np.int32(cnt_9), np.int32(cnt_10), np.int64(ew_ptr), np.int64(mt_ptr), mat_key, ew_sig, np.int64(idx))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline="always")
def _probe_material_table_raw(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew, mt):
    """Compatibility wrapper forwarding arrays to zero-NRT _probe_material_table_ptr."""
    return _probe_material_table_ptr(
        np.int32(cnt_0), np.int32(cnt_1), np.int32(cnt_2), np.int32(cnt_3), np.int32(cnt_4),
        np.int32(cnt_6), np.int32(cnt_7), np.int32(cnt_8), np.int32(cnt_9), np.int32(cnt_10),
        array_data_ptr(ew), array_data_ptr(mt),
    )


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def probe_material_table(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew, search_context):
    """Per-thread Material Hash Table wrapper accepting SearchContext."""
    return _probe_material_table_raw(
        cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew, search_context.material_table
    )
