"""Transposition table layout, lockless XOR checksum verification, and 4-way replacement."""
import numpy as np
import numba as nb
from chess_engine.classical.constants import TT_SIZE_MB, MATE_IN_MAX_PLY

TT_FLAG_NONE = 0
TT_FLAG_EXACT = 1
TT_FLAG_ALPHA = 2
TT_FLAG_BETA = 3

# 16-byte aligned TT entry
tt_entry_dtype = np.dtype([
    ('key', np.uint32), ('score', np.int16), ('static_eval', np.int16),
    ('depth', np.uint8), ('flag', np.uint8), ('generation', np.uint8),
    ('is_pv', np.bool_), ('best_move', np.uint16), ('padding', np.uint8, 2),
])
numba_tt_entry_type = nb.from_dtype(tt_entry_dtype)

_EMPTY_TT_ENTRY = np.zeros(1, dtype=tt_entry_dtype)[0]
_EMPTY_TT_ENTRY['flag'] = TT_FLAG_NONE
_EMPTY_TT_ENTRY['static_eval'] = 32767
_EMPTY_TT_ENTRY['is_pv'] = False


def create_transposition_table(size_mb):
    """Allocate a power-of-two 4-way associative TT bounded by size_mb."""
    max_entries = (size_mb * 1024 * 1024) // tt_entry_dtype.itemsize
    num_entries = 0 if max_entries <= 0 else (1 << (max_entries.bit_length() - 1))
    tt = np.zeros(num_entries, dtype=tt_entry_dtype)
    tt['static_eval'] = 32767
    return tt


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def _compute_tt_checksum(key32, score, static_eval, depth, flag, best_move, is_pv):
    """Compute 16-bit lockless XOR checksum stored in padding[0..1]."""
    k = np.uint32(key32)
    k_fold = np.uint16(k & np.uint32(0xFFFF)) ^ np.uint16(k >> np.uint32(16))
    df_u16 = np.uint16(np.uint8(depth)) | (np.uint16(np.uint8(flag)) << np.uint16(8))
    pv_u16 = np.uint16(1) if is_pv else np.uint16(0)
    return k_fold ^ np.uint16(np.int16(score)) ^ np.uint16(np.int16(static_eval)) ^ df_u16 ^ np.uint16(best_move) ^ pv_u16 ^ np.uint16(0x9E37)


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def _read_verified_slot(tt, idx, key32):
    """Read slot fields and verify flag range + 16-bit lockless XOR checksum."""
    e_flag = np.uint8(tt[idx]['flag'])
    e_score = np.int16(tt[idx]['score'])
    e_se = np.int16(tt[idx]['static_eval'])
    e_depth = np.uint8(tt[idx]['depth'])
    e_gen = np.uint8(tt[idx]['generation'])
    e_bm = np.uint16(tt[idx]['best_move'])
    e_pv = bool(tt[idx]['is_pv'])
    chk = np.uint16(tt[idx]['padding'][0]) | (np.uint16(tt[idx]['padding'][1]) << np.uint16(8))
    valid = (e_flag <= TT_FLAG_BETA) and (
        chk == _compute_tt_checksum(key32, e_score, e_se, e_depth, e_flag, e_bm, e_pv)
    )
    return valid, e_flag, e_depth, e_score, e_se, e_gen, e_bm, e_pv


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def _write_tt_entry(tt, idx, key32, depth_u8, score_i16, static_eval_i16, flag_u8, gen_u8, best_move_u16, is_pv_b):
    """Write a 16B TT slot together with its 16-bit XOR checksum."""
    chk = _compute_tt_checksum(key32, score_i16, static_eval_i16, depth_u8, flag_u8, best_move_u16, is_pv_b)
    tt[idx]['key'] = key32
    tt[idx]['depth'] = depth_u8
    tt[idx]['score'] = score_i16
    tt[idx]['static_eval'] = static_eval_i16
    tt[idx]['flag'] = flag_u8
    tt[idx]['generation'] = gen_u8
    tt[idx]['best_move'] = best_move_u16
    tt[idx]['is_pv'] = is_pv_b
    tt[idx]['padding'][0] = np.uint8(chk & np.uint16(0xFF))
    tt[idx]['padding'][1] = np.uint8(chk >> np.uint16(8))


@nb.njit(cache=True, nogil=True)
def clear_transposition_table(tt):
    """Reset all TT slots to empty (static_eval = 32767)."""
    for i in range(len(tt)):
        tt[i]['key'] = np.uint32(0)
        tt[i]['score'] = np.int16(0)
        tt[i]['static_eval'] = np.int16(32767)
        tt[i]['depth'] = np.uint8(0)
        tt[i]['flag'] = np.uint8(0)
        tt[i]['generation'] = np.uint8(0)
        tt[i]['best_move'] = np.uint16(0)
        tt[i]['is_pv'] = False
        tt[i]['padding'][0] = np.uint8(0)
        tt[i]['padding'][1] = np.uint8(0)


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def hashfull(tt, current_generation):
    """Return TT fill rate (per-mille, 0..1000) across first 1000 4-entry buckets."""
    scan_buckets = min(1000, len(tt) >> 2)
    if scan_buckets <= 0:
        return 0
    cnt = 0
    for i in range(scan_buckets):
        base = i << 2
        for j in range(4):
            slot = base + j
            if tt[slot]['flag'] != TT_FLAG_NONE and tt[slot]['generation'] == current_generation:
                cnt += 1
    return (cnt * 1000) // (scan_buckets << 2)


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def penalize_tt(tt, zobrist_key, penalty):
    """Reduce stored TT depth for zobrist_key by penalty (clamped at 0)."""
    if len(tt) < 4:
        return
    base = np.int64(((zobrist_key >> np.uint64(32)) & np.uint64((len(tt) >> 2) - 1)) << np.uint64(2))
    key32 = np.uint32(zobrist_key)
    for i in range(4):
        idx = base + i
        if np.uint32(tt[idx]['key']) == key32:
            if np.uint8(tt[idx]['flag']) == TT_FLAG_NONE:
                continue
            valid, e_flag, e_depth, e_score, e_se, e_gen, e_bm, e_pv = _read_verified_slot(tt, idx, key32)
            if valid:
                new_depth = np.uint8(max(0, int(e_depth) - int(penalty)))
                if new_depth != e_depth:
                    _write_tt_entry(tt, idx, key32, new_depth, e_score, e_se, e_flag, e_gen, e_bm, e_pv)
            break


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def probe_tt(tt, zobrist_key):
    """Probe 4-way TT bucket; returns matching entry record or _EMPTY_TT_ENTRY."""
    if len(tt) < 4:
        return _EMPTY_TT_ENTRY
    base = np.int64(((zobrist_key >> np.uint64(32)) & np.uint64((len(tt) >> 2) - 1)) << np.uint64(2))
    key32 = np.uint32(zobrist_key)
    for i in range(4):
        idx = base + i
        entry = tt[idx]
        if entry['key'] == key32:
            if entry['flag'] == TT_FLAG_NONE:
                return entry
            valid, _, _, _, _, _, _, _ = _read_verified_slot(tt, idx, key32)
            return entry if valid else _EMPTY_TT_ENTRY
    return _EMPTY_TT_ENTRY


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def probe_tt_snapshot(tt, zobrist_key):
    """Lockless scalar-snapshot TT probe with XOR checksum check."""
    if len(tt) >= 4:
        zk = np.uint64(zobrist_key)
        base = np.int64(((zk >> np.uint64(32)) & np.uint64((len(tt) >> 2) - 1)) << np.uint64(2))
        key32 = np.uint32(zk)
        for i in range(4):
            idx = base + i
            if np.uint32(tt[idx]['key']) == key32:
                if np.uint8(tt[idx]['flag']) == TT_FLAG_NONE:
                    continue
                valid, e_flag, e_depth, e_score, e_se, _, e_bm, e_pv = _read_verified_slot(tt, idx, key32)
                if not valid:
                    break
                return e_flag, np.int32(e_depth), np.int32(e_score), e_se, e_pv, e_bm
    return np.uint8(TT_FLAG_NONE), np.int32(0), np.int32(0), np.int16(32767), False, np.uint16(0)


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def probe_tt_best_move(tt, zobrist_key):
    """Pure-Python-safe TT lookup returning (flag, best_move) without np.record boxing."""
    if len(tt) >= 4:
        zk = np.uint64(zobrist_key)
        base = np.int64(((zk >> np.uint64(32)) & np.uint64((len(tt) >> 2) - 1)) << np.uint64(2))
        key32 = np.uint32(zk)
        for i in range(4):
            idx = base + i
            if np.uint32(tt[idx]['key']) == key32:
                e_flag = np.uint8(tt[idx]['flag'])
                e_bm = np.uint16(tt[idx]['best_move'])
                if e_flag == TT_FLAG_NONE:
                    return np.uint8(TT_FLAG_NONE), e_bm
                valid, e_flag, _, _, _, _, e_bm, _ = _read_verified_slot(tt, idx, key32)
                return (e_flag, e_bm) if valid else (np.uint8(TT_FLAG_NONE), np.uint16(0))
    return np.uint8(TT_FLAG_NONE), np.uint16(0)


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def store_tt(tt, zobrist_key, depth, score, static_eval, flag, best_move, current_generation, is_pv=False):
    """Store search/qsearch result in 4-way TT using Stockfish-style replacement and aging."""
    if len(tt) < 4:
        return
    base = np.int64(((zobrist_key >> np.uint64(32)) & np.uint64((len(tt) >> 2) - 1)) << np.uint64(2))
    key32 = np.uint32(zobrist_key)
    gen_u8 = np.uint8(current_generation)

    for i in range(4):
        idx = base + i
        if np.uint32(tt[idx]['key']) == key32 and np.uint8(tt[idx]['flag']) != TT_FLAG_NONE:
            e_valid, e_flag, e_depth, e_score, e_se, e_gen, e_bm, e_pv = _read_verified_slot(tt, idx, key32)
            bm_u16 = np.uint16(best_move)
            if not e_valid:
                replace, final_bm = True, bm_u16
            else:
                final_bm = e_bm if bm_u16 == 0 else bm_u16
                replace = (
                    (flag == TT_FLAG_EXACT and (depth > 0 or e_depth == 0))
                    or e_gen != gen_u8
                    or (int(depth) + (2 if is_pv else 0) > int(e_depth) + (2 if e_pv else 0) - 4)
                )
            if replace:
                se_i16 = np.int16(static_eval) if static_eval != 32767 else (e_se if e_valid else np.int16(32767))
                _write_tt_entry(tt, idx, key32, np.uint8(depth), np.int16(score), se_i16, np.uint8(flag), gen_u8, final_bm, bool(is_pv))
            else:
                new_se, new_depth, new_bm, updated = e_se, e_depth, e_bm, False
                if static_eval != 32767 and e_se == 32767:
                    new_se, updated = np.int16(static_eval), True
                if bm_u16 != 0 and flag != TT_FLAG_ALPHA and (e_bm == 0 or (depth > 0 and e_flag == TT_FLAG_ALPHA)) and new_bm != bm_u16:
                    new_bm, updated = bm_u16, True
                if e_depth >= 8 and e_flag != TT_FLAG_EXACT and abs(np.int32(e_score)) >= MATE_IN_MAX_PLY:
                    aged_depth = np.uint8(int(e_depth) - 1)
                    if aged_depth != new_depth:
                        new_depth, updated = aged_depth, True
                if updated:
                    _write_tt_entry(tt, idx, key32, new_depth, e_score, new_se, e_flag, e_gen, new_bm, e_pv)
            return

    replace_idx, min_val = base, 999999
    for i in range(4):
        idx = base + i
        if np.uint8(tt[idx]['flag']) == TT_FLAG_NONE:
            replace_idx = idx
            break
        age = min(15, (int(gen_u8) - int(np.uint8(tt[idx]['generation'])) + 256) & 255)
        rv = int(tt[idx]['depth']) + (2 if bool(tt[idx]['is_pv']) else 0) - age * 8
        if rv < min_val:
            min_val, replace_idx = rv, idx

    _write_tt_entry(tt, replace_idx, key32, np.uint8(depth), np.int16(score), np.int16(static_eval), np.uint8(flag), gen_u8, np.uint16(best_move), bool(is_pv))
