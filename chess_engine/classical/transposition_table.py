"""Transposition table layout, lockless XOR checksum verification, and 4-way replacement."""
import llvmlite.binding as _llvm_binding
import numpy as np
import numba as nb
from llvmlite import ir as _llvm_ir
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic
from numba.np.arrayobj import make_array
from chess_engine.classical.constants import TT_SIZE_MB, MATE_IN_MAX_PLY


def _resolve_elem_ty(dtype_t):
    return dtype_t.dtype if isinstance(dtype_t, types.DTypeSpec) else dtype_t.instance_type


@intrinsic
def int_to_ptr(typingctx, addr_t, dtype_t):
    """Cast an int64/uint64 address to a Numba CPointer without NRT."""
    ptr_ty = types.CPointer(_resolve_elem_ty(dtype_t))
    sig = ptr_ty(addr_t, dtype_t)
    def codegen(context, builder, sig, args):
        i64 = context.get_value_type(types.int64)
        addr = args[0] if args[0].type == i64 else builder.sext(args[0], i64)
        return builder.inttoptr(addr, context.get_value_type(ptr_ty))
    return sig, codegen


@intrinsic
def carray_from_addr(typingctx, addr_t, shape_t, dtype_t):
    """Construct an unmanaged C-contiguous Array (meminfo=NULL) for scalar or record dtypes."""
    elem_ty = _resolve_elem_ty(dtype_t)
    ary_ty = types.Array(elem_ty, len(shape_t), "C")
    sig = ary_ty(addr_t, shape_t, dtype_t)
    def codegen(context, builder, sig, args):
        addr, shape_val, _ = args
        ary = make_array(ary_ty)(context, builder)
        ll_elem = context.get_data_type(elem_ty)
        data_ptr = builder.inttoptr(addr, ll_elem.as_pointer())
        shapes = cgutils.unpack_tuple(builder, shape_val)
        itemsize = context.get_abi_sizeof(ll_elem)
        intp_t = context.get_value_type(types.intp)
        strides, cur = [], intp_t(itemsize)
        for s in reversed(shapes):
            strides.append(cur)
            cur = builder.mul(cur, s)
        strides.reverse()
        context.populate_array(ary, data=data_ptr, shape=shapes, strides=strides, itemsize=intp_t(itemsize), meminfo=cgutils.get_null_value(ary.meminfo.type), parent=cgutils.get_null_value(ary.parent.type))
        return ary._getvalue()
    return sig, codegen


@intrinsic
def array_data_ptr(typingctx, arr_t):
    """Extract raw data pointer of an Array or CPointer as int64 with zero NRT refcounting."""
    sig = types.int64(arr_t)
    if isinstance(arr_t, types.CPointer):
        def codegen(context, builder, sig, args):
            return builder.ptrtoint(args[0], context.get_value_type(types.int64))
        return sig, codegen
    def codegen(context, builder, sig, args):
        return builder.ptrtoint(make_array(arr_t)(context, builder, args[0]).data, context.get_value_type(types.int64))
    return sig, codegen


@intrinsic
def _prefetch_r0(typingctx, addr_t):
    """Emit hardware prefetcht0 (read, temporal locality 3, data cache) for int64 address."""
    sig = types.void(addr_t)
    def codegen(context, builder, sig, args):
        i8p, i32, mod = _llvm_ir.IntType(8).as_pointer(), _llvm_ir.IntType(32), builder.module
        fn = mod.globals.get("llvm.prefetch.p0i8") or _llvm_ir.Function(mod, _llvm_ir.FunctionType(_llvm_ir.VoidType(), [i8p, i32, i32, i32]), name="llvm.prefetch.p0i8")
        builder.call(fn, [builder.inttoptr(args[0], i8p), _llvm_ir.Constant(i32, 0), _llvm_ir.Constant(i32, 3), _llvm_ir.Constant(i32, 1)])
        return context.get_dummy_value()
    return sig, codegen


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def prefetch_tt_raw(tt_ptr, tt_len, zobrist_key):
    """Prefetch the 64-byte 4-way TT bucket cache line for zobrist_key."""
    if tt_len >= 4:
        base = np.int64(((np.uint64(zobrist_key) >> np.uint64(32)) & np.uint64((tt_len >> 2) - 1)) << np.uint64(2))
        _prefetch_r0(tt_ptr + (base << np.int64(4)))

TT_FLAG_NONE = 0
TT_FLAG_EXACT = 1
TT_FLAG_ALPHA = 2
TT_FLAG_BETA = 3

# 16-byte aligned TT entry
tt_entry_dtype = np.dtype([('key', np.uint32), ('score', np.int16), ('static_eval', np.int16), ('depth', np.int8), ('flag', np.uint8), ('generation', np.uint8), ('is_pv', np.bool_), ('best_move', np.uint16), ('padding', np.uint8, 2),])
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
    e_depth = np.int8(tt[idx]['depth'])
    e_gen = np.uint8(tt[idx]['generation'])
    e_bm = np.uint16(tt[idx]['best_move'])
    e_pv = bool(tt[idx]['is_pv'])
    chk = np.uint16(tt[idx]['padding'][0]) | (np.uint16(tt[idx]['padding'][1]) << np.uint16(8))
    valid = (e_flag <= TT_FLAG_BETA) and (chk == _compute_tt_checksum(key32, e_score, e_se, e_depth, e_flag, e_bm, e_pv))
    return valid, e_flag, e_depth, e_score, e_se, e_gen, e_bm, e_pv


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def _write_tt_entry(tt, idx, key32, depth_i8, score_i16, static_eval_i16, flag_u8, gen_u8, best_move_u16, is_pv_b):
    """Write a 16B TT slot together with its 16-bit XOR checksum."""
    chk = _compute_tt_checksum(key32, score_i16, static_eval_i16, depth_i8, flag_u8, best_move_u16, is_pv_b)
    tt[idx]['key'], tt[idx]['depth'], tt[idx]['score'], tt[idx]['static_eval'] = key32, depth_i8, score_i16, static_eval_i16
    tt[idx]['flag'], tt[idx]['generation'], tt[idx]['best_move'], tt[idx]['is_pv'] = flag_u8, gen_u8, best_move_u16, is_pv_b
    tt[idx]['padding'][0], tt[idx]['padding'][1] = np.uint8(chk & np.uint16(0xFF)), np.uint8(chk >> np.uint16(8))


@nb.njit(cache=True, nogil=True)
def clear_transposition_table(tt):
    """Reset all TT slots to empty (static_eval = 32767)."""
    for i in range(len(tt)):
        tt[i]['key'], tt[i]['score'], tt[i]['static_eval'] = np.uint32(0), np.int16(0), np.int16(32767)
        tt[i]['depth'], tt[i]['flag'], tt[i]['generation'], tt[i]['best_move'], tt[i]['is_pv'] = np.int8(0), np.uint8(0), np.uint8(0), np.uint16(0), False
        tt[i]['padding'][0] = tt[i]['padding'][1] = np.uint8(0)


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def hashfull(tt, current_generation):
    """Return TT fill rate (per-mille, 0..1000) across first 1000 4-entry buckets."""
    scan_buckets = min(1000, len(tt) >> 2)
    if scan_buckets <= 0: return 0
    cnt = 0
    for i in range(scan_buckets):
        base = i << 2
        for j in range(4):
            slot = base + j
            if tt[slot]['flag'] != TT_FLAG_NONE and tt[slot]['generation'] == current_generation:
                cnt += 1
    return (cnt * 1000) // (scan_buckets << 2)


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def _pack_tt_words(key32, depth_i8, score_i16, se_i16, flag_u8, gen_u8, bm_u16, is_pv_b):
    """Pack a 16B little-endian TT entry into two uint64 words with XOR checksum."""
    chk = _compute_tt_checksum(key32, score_i16, se_i16, depth_i8, flag_u8, bm_u16, is_pv_b)
    lo = (np.uint64(np.uint32(key32)) | (np.uint64(np.uint16(score_i16)) << np.uint64(32)) | (np.uint64(np.uint16(se_i16)) << np.uint64(48)))
    pv_b = np.uint64(1) if is_pv_b else np.uint64(0)
    hi = (np.uint64(np.uint8(depth_i8)) | (np.uint64(np.uint8(flag_u8)) << np.uint64(8)) | (np.uint64(np.uint8(gen_u8)) << np.uint64(16)) | (pv_b << np.uint64(24)) | (np.uint64(np.uint16(bm_u16)) << np.uint64(32)) | (np.uint64(chk) << np.uint64(48)))
    return lo, hi


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def _verify_tt_words(lo, hi, key32):
    """Unpack two uint64 TT words and verify flag range and XOR checksum."""
    e_score = np.int16(np.uint16((lo >> np.uint64(32)) & np.uint64(0xFFFF)))
    e_se = np.int16(np.uint16(lo >> np.uint64(48)))
    e_depth = np.int8(np.uint8(hi & np.uint64(0xFF)))
    e_flag = np.uint8((hi >> np.uint64(8)) & np.uint64(0xFF))
    e_gen = np.uint8((hi >> np.uint64(16)) & np.uint64(0xFF))
    e_pv = ((hi >> np.uint64(24)) & np.uint64(0xFF)) != np.uint64(0)
    e_bm = np.uint16((hi >> np.uint64(32)) & np.uint64(0xFFFF))
    chk = np.uint16(hi >> np.uint64(48))
    valid = (e_flag <= TT_FLAG_BETA) and (chk == _compute_tt_checksum(key32, e_score, e_se, e_depth, e_flag, e_bm, e_pv))
    return valid, e_flag, e_depth, e_score, e_se, e_gen, e_bm, e_pv


@nb.njit(nb.void(nb.int64, nb.int64, nb.uint64, nb.int64), cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def penalize_tt_raw(tt_ptr, tt_len, zobrist_key, penalty):
    """Zero-NRT two-word register TT depth penalty for zobrist_key (clamped at 0 for depth > 0)."""
    if tt_len < 4: return
    tt_u64 = int_to_ptr(tt_ptr, np.uint64)
    zk = np.uint64(zobrist_key)
    base = np.int64(((zk >> np.uint64(32)) & np.uint64((tt_len >> 2) - 1)) << np.uint64(2))
    key32 = np.uint32(zk)
    for i in range(4):
        w = (base + i) << 1
        lo = tt_u64[w]
        if np.uint32(lo) == key32:
            hi = tt_u64[w + 1]
            if np.uint8((hi >> np.uint64(8)) & np.uint64(0xFF)) == TT_FLAG_NONE: continue
            valid, e_flag, e_depth, e_score, e_se, e_gen, e_bm, e_pv = _verify_tt_words(lo, hi, key32)
            if valid:
                e_depth_i = int(e_depth)
                if e_depth_i > 0:
                    new_depth = np.int8(max(0, e_depth_i - int(penalty)))
                    if new_depth != e_depth:
                        tt_u64[w], tt_u64[w + 1] = _pack_tt_words(key32, new_depth, e_score, e_se, e_flag, e_gen, e_bm, e_pv)
            break


if penalize_tt_raw.signatures:
    _pt_cres = penalize_tt_raw.overloads[penalize_tt_raw.signatures[0]]
    _llvm_binding.add_symbol("chess_fn_penalize_tt", int(_pt_cres.library.get_pointer_to_function(_pt_cres.fndesc.llvm_func_name)))


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def penalize_tt(tt, zobrist_key, penalty):
    """Reduce stored TT depth for zobrist_key by penalty (clamped at 0)."""
    penalize_tt_raw(array_data_ptr(tt), len(tt), np.uint64(zobrist_key), np.int64(penalty))


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def probe_tt(tt, zobrist_key):
    """Probe 4-way TT bucket; returns matching entry record or _EMPTY_TT_ENTRY."""
    if len(tt) < 4: return _EMPTY_TT_ENTRY
    base = np.int64(((zobrist_key >> np.uint64(32)) & np.uint64((len(tt) >> 2) - 1)) << np.uint64(2))
    key32 = np.uint32(zobrist_key)
    for i in range(4):
        idx = base + i
        entry = tt[idx]
        if entry['key'] == key32:
            if entry['flag'] == TT_FLAG_NONE: return entry
            valid, _, _, _, _, _, _, _ = _read_verified_slot(tt, idx, key32)
            return entry if valid else _EMPTY_TT_ENTRY
    return _EMPTY_TT_ENTRY


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def probe_tt_snapshot_raw(tt_ptr, tt_len, zobrist_key):
    """Zero-NRT lockless unrolled 4-way scalar-snapshot TT probe."""
    if tt_len >= 4:
        tt_u64 = int_to_ptr(tt_ptr, np.uint64)
        zk = np.uint64(zobrist_key)
        base = np.int64(((zk >> np.uint64(32)) & np.uint64((tt_len >> 2) - 1)) << np.uint64(2))
        key32 = np.uint32(zk)
        for i in nb.literal_unroll((0, 1, 2, 3)):
            w = (base + i) << 1
            lo = tt_u64[w]
            if np.uint32(lo) == key32:
                hi = tt_u64[w + 1]
                if np.uint8((hi >> np.uint64(8)) & np.uint64(0xFF)) == TT_FLAG_NONE: continue
                valid, e_flag, e_depth, e_score, e_se, _, e_bm, e_pv = _verify_tt_words(lo, hi, key32)
                if not valid: break
                return e_flag, np.int32(e_depth), np.int32(e_score), e_se, e_pv, e_bm
    return np.uint8(TT_FLAG_NONE), np.int32(0), np.int32(0), np.int16(32767), False, np.uint16(0)


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def probe_tt_snapshot(tt, zobrist_key):
    """Lockless scalar-snapshot TT probe with XOR checksum check."""
    return probe_tt_snapshot_raw(array_data_ptr(tt), len(tt), zobrist_key)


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
                if e_flag == TT_FLAG_NONE: return np.uint8(TT_FLAG_NONE), e_bm
                valid, e_flag, _, _, _, _, e_bm, _ = _read_verified_slot(tt, idx, key32)
                return (e_flag, e_bm) if valid else (np.uint8(TT_FLAG_NONE), np.uint16(0))
    return np.uint8(TT_FLAG_NONE), np.uint16(0)


@nb.njit(nb.void(nb.int64, nb.int64, nb.uint64, nb.int64, nb.int64, nb.int16, nb.int64, nb.uint16, nb.uint8, nb.boolean), cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def store_tt_raw(tt_ptr, tt_len, zobrist_key, depth, score, static_eval, flag, best_move, current_generation, is_pv):
    """Zero-NRT two-word register 4-way TT store with Stockfish-style replacement and aging."""
    if tt_len < 4: return
    tt_u64 = int_to_ptr(tt_ptr, np.uint64)
    base = np.int64(((zobrist_key >> np.uint64(32)) & np.uint64((tt_len >> 2) - 1)) << np.uint64(2))
    key32 = np.uint32(zobrist_key)
    gen_u8 = np.uint8(current_generation)
    d_clamped = max(-1, min(127, int(depth)))
    d_i8 = np.int8(d_clamped)

    empty_w, replace_w, min_val = np.int64(-1), base << 1, 999999
    for i in nb.literal_unroll((0, 1, 2, 3)):
        w = (base + i) << 1
        lo, hi = tt_u64[w], tt_u64[w + 1]
        e_flag_raw = np.uint8((hi >> np.uint64(8)) & np.uint64(0xFF))
        if e_flag_raw == TT_FLAG_NONE:
            if empty_w < 0:
                empty_w = w
            continue
        if np.uint32(lo) == key32:
            e_valid, e_flag, e_depth, e_score, e_se, e_gen, e_bm, e_pv = _verify_tt_words(lo, hi, key32)
            bm_u16 = np.uint16(best_move)
            if not e_valid:
                replace, final_bm = True, bm_u16
            else:
                e_depth_i = int(e_depth)
                final_bm = e_bm if bm_u16 == 0 else bm_u16
                replace = ((flag == TT_FLAG_EXACT and (d_clamped > 0 or e_depth_i <= 0)) or e_gen != gen_u8 or (d_clamped + (2 if is_pv else 0) > e_depth_i + (2 if e_pv else 0) - 4))
            if replace:
                se_i16 = np.int16(static_eval) if static_eval != 32767 else (e_se if e_valid else np.int16(32767))
                tt_u64[w], tt_u64[w + 1] = _pack_tt_words(key32, d_i8, np.int16(score), se_i16, np.uint8(flag), gen_u8, final_bm, bool(is_pv))
            else:
                new_se, new_depth, new_bm, updated = e_se, e_depth, e_bm, False
                if static_eval != 32767 and e_se == 32767:
                    new_se, updated = np.int16(static_eval), True
                if bm_u16 != 0 and flag != TT_FLAG_ALPHA and (e_bm == 0 or (d_clamped > 0 and e_flag == TT_FLAG_ALPHA)) and new_bm != bm_u16:
                    new_bm, updated = bm_u16, True
                if int(e_depth) >= 8 and e_flag != TT_FLAG_EXACT and abs(np.int32(e_score)) >= MATE_IN_MAX_PLY:
                    aged_depth = np.int8(int(e_depth) - 1)
                    if aged_depth != new_depth:
                        new_depth, updated = aged_depth, True
                if updated:
                    tt_u64[w], tt_u64[w + 1] = _pack_tt_words(key32, new_depth, e_score, new_se, e_flag, e_gen, new_bm, e_pv)
            return
        if empty_w < 0:
            e_depth_i = int(np.int8(np.uint8(hi & np.uint64(0xFF))))
            e_gen_i = int((hi >> np.uint64(16)) & np.uint64(0xFF))
            e_pv_b = ((hi >> np.uint64(24)) & np.uint64(0xFF)) != np.uint64(0)
            age = min(15, (int(gen_u8) - e_gen_i + 256) & 255)
            rv = e_depth_i + (2 if e_pv_b else 0) - age * 8
            if rv < min_val:
                min_val, replace_w = rv, w

    dst_w = empty_w if empty_w >= 0 else replace_w
    tt_u64[dst_w], tt_u64[dst_w + 1] = _pack_tt_words(key32, d_i8, np.int16(score), np.int16(static_eval), np.uint8(flag), gen_u8, np.uint16(best_move), bool(is_pv))


if store_tt_raw.signatures:
    _st_cres = store_tt_raw.overloads[store_tt_raw.signatures[0]]
    _llvm_binding.add_symbol("chess_fn_store_tt", int(_st_cres.library.get_pointer_to_function(_st_cres.fndesc.llvm_func_name)))


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def store_tt(tt, zobrist_key, depth, score, static_eval, flag, best_move, current_generation, is_pv=False):
    """Store search/qsearch result in 4-way TT delegating to zero-NRT store_tt_raw."""
    store_tt_raw(array_data_ptr(tt), len(tt), np.uint64(zobrist_key), np.int64(depth), np.int64(score), np.int16(static_eval), np.int64(flag), np.uint16(best_move), np.uint8(current_generation), bool(is_pv))
