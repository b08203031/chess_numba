"""64B 6-way associative SOA Transposition Table with SSE2 SIMD key16 matching."""
import llvmlite.binding as _llvm_binding
import numpy as np
import numba as nb
from llvmlite import ir as _llvm_ir
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic
from numba.np.arrayobj import make_array
from chess_engine.classical_old.constants import TT_SIZE_MB, MATE_IN_MAX_PLY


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


@intrinsic
def _simd_match_key16(typingctx, cluster_ptr_t, k16_t):
    """Match all 6 uint16 keys in a 64B TTCluster in one SSE2 pcmpeqw + pmovmskb (mask & 0x0FFF)."""
    sig = types.uint32(types.int64, types.uint16)

    def codegen(context, builder, sig, args):
        i8, i16, i32, i64 = _llvm_ir.IntType(8), _llvm_ir.IntType(16), _llvm_ir.IntType(32), _llvm_ir.IntType(64)
        v8i16 = _llvm_ir.VectorType(i16, 8)
        v16i8 = _llvm_ir.VectorType(i8, 16)
        ptr = builder.inttoptr(args[0], v8i16.as_pointer())
        keys = builder.load(ptr, align=2)
        k_undef = _llvm_ir.Constant(v8i16, _llvm_ir.Undefined)
        k_ins = builder.insert_element(k_undef, args[1], _llvm_ir.Constant(i32, 0))
        target = builder.shuffle_vector(k_ins, k_undef, _llvm_ir.Constant(_llvm_ir.VectorType(i32, 8), [0] * 8))
        cmp = builder.icmp_signed("==", keys, target)
        mask_i8 = builder.bitcast(builder.sext(cmp, v8i16), v16i8)
        mod = builder.module
        pmov = mod.globals.get("llvm.x86.sse2.pmovmskb.128") or _llvm_ir.Function(
            mod, _llvm_ir.FunctionType(i32, [v16i8]), name="llvm.x86.sse2.pmovmskb.128"
        )
        return builder.and_(builder.call(pmov, [mask_i8]), _llvm_ir.Constant(i32, 0x0FFF))

    return sig, codegen


@intrinsic
def _ctz_u32(typingctx, val_t):
    """Count trailing zeros in a non-zero uint32."""
    sig = types.uint32(types.uint32)

    def codegen(context, builder, sig, args):
        i1, i32 = _llvm_ir.IntType(1), _llvm_ir.IntType(32)
        mod = builder.module
        fn = mod.globals.get("llvm.cttz.i32") or _llvm_ir.Function(
            mod, _llvm_ir.FunctionType(i32, [i32, i1]), name="llvm.cttz.i32"
        )
        return builder.call(fn, [args[0], _llvm_ir.Constant(i1, 0)])

    return sig, codegen


TT_FLAG_NONE = 0
TT_FLAG_EXACT = 1
TT_FLAG_ALPHA = 2
TT_FLAG_BETA = 3
TT_EVAL_NONE = np.int16(32767)
TT_PV_BIT = np.uint8(0x04)
TT_GEN_SHIFT = np.uint8(3)
TT_GEN_MASK = np.uint8(0x1F)
TT_CLUSTER_SIZE = 6

# 64-byte 6-way SOA cluster (matching cpp_engine/src/tt.h):
#   offset  0..11: uint16 key16[6]
#   offset 12..15: uint32 pad
#   offset 16..63: uint64 data[6] (each entry 8B-aligned single atomic word!)
tt_cluster_dtype = np.dtype([
    ('key16', np.uint16, 6),
    ('pad', np.uint32),
    ('data', np.uint64, 6),
])
assert tt_cluster_dtype.itemsize == 64
tt_entry_dtype = tt_cluster_dtype
numba_tt_entry_type = nb.from_dtype(tt_entry_dtype)

_EMPTY_TT_ENTRY = np.zeros(1, dtype=tt_entry_dtype)[0]


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def prefetch_tt_raw(tt_ptr, tt_len, zobrist_key):
    """Prefetch the 64-byte 6-way TT cluster cache line for zobrist_key."""
    if tt_len >= 1:
        idx = np.int64((np.uint64(zobrist_key) >> np.uint64(32)) & np.uint64(tt_len - 1))
        _prefetch_r0(tt_ptr + (idx << np.int64(6)))


def create_transposition_table(size_mb):
    """Allocate a power-of-two 64B 6-way associative SOA TT bounded by size_mb (+50% capacity/MB)."""
    max_clusters = (int(size_mb) * 1024 * 1024) // 64
    num_clusters = 0 if max_clusters <= 0 else (1 << (max_clusters.bit_length() - 1))
    return np.zeros(num_clusters, dtype=tt_cluster_dtype)


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def _pack_tt_entry_u64(depth_u8, score_i16, static_eval_i16, flag_u8, gen5_u8, best_move_u16, is_pv_b):
    """Pack one TTEntryData into a single 64-bit word (move16 | score16 | eval16 | depth8 | gen_bound8)."""
    pv_bit = TT_PV_BIT if is_pv_b else np.uint8(0)
    gb = (np.uint8(flag_u8) & np.uint8(3)) | pv_bit | ((np.uint8(gen5_u8) & TT_GEN_MASK) << TT_GEN_SHIFT)
    return (
        np.uint64(np.uint16(best_move_u16))
        | (np.uint64(np.uint16(score_i16)) << np.uint64(16))
        | (np.uint64(np.uint16(static_eval_i16)) << np.uint64(32))
        | (np.uint64(np.uint8(depth_u8)) << np.uint64(48))
        | (np.uint64(gb) << np.uint64(56))
    )


@nb.njit(cache=True, nogil=True)
def clear_transposition_table(tt):
    """Reset all 64B TT clusters to empty (zeroed)."""
    u64_view = tt.view(np.uint64)
    for i in range(len(u64_view)):
        u64_view[i] = np.uint64(0)


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def hashfull(tt, current_generation):
    """Return TT fill rate (per-mille, 0..1000) across first 1000 6-entry clusters."""
    scan_clusters = min(1000, len(tt))
    if scan_clusters <= 0:
        return 0
    cur_gen5 = np.uint8(current_generation) & TT_GEN_MASK
    tt_u64 = int_to_ptr(array_data_ptr(tt), np.uint64)
    cnt = 0
    for i in range(scan_clusters):
        data_base = (i << 3) + 2
        for j in range(6):
            gb = np.uint8(tt_u64[data_base + j] >> np.uint64(56))
            if (gb & np.uint8(3)) != TT_FLAG_NONE and (gb >> TT_GEN_SHIFT) == cur_gen5:
                cnt += 1
    return (cnt * 1000) // (scan_clusters * 6)


@nb.njit(nb.void(nb.int64, nb.int64, nb.uint64, nb.int64), cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def penalize_tt_raw(tt_ptr, tt_len, zobrist_key, penalty):
    """Zero-NRT SIMD 6-way TT depth penalty for zobrist_key (clamped at 0)."""
    if tt_len < 1:
        return
    zk = np.uint64(zobrist_key)
    c_idx = np.int64((zk >> np.uint64(32)) & np.uint64(tt_len - 1))
    c_ptr = tt_ptr + (c_idx << np.int64(6))
    k16 = np.uint16(zk)
    match_mask = _simd_match_key16(c_ptr, k16)
    if match_mask == np.uint32(0):
        return
    data_p = int_to_ptr(c_ptr + np.int64(16), np.uint64)
    pen = int(penalty)
    while match_mask != np.uint32(0):
        idx = int(_ctz_u32(match_mask) >> np.uint32(1))
        match_mask &= ~(np.uint32(3) << np.uint32(idx * 2))
        raw = data_p[idx]
        gb = np.uint8(raw >> np.uint64(56))
        if (gb & np.uint8(3)) == TT_FLAG_NONE:
            continue
        e_depth = int(np.uint8(raw >> np.uint64(48)))
        new_depth = e_depth - pen
        if new_depth < 0:
            new_depth = 0
        if new_depth != e_depth:
            data_p[idx] = (raw & ~(np.uint64(0xFF) << np.uint64(48))) | (np.uint64(np.uint8(new_depth)) << np.uint64(48))
        break


if penalize_tt_raw.signatures:
    _pt_cres = penalize_tt_raw.overloads[penalize_tt_raw.signatures[0]]
    _llvm_binding.add_symbol("chess_old_fn_penalize_tt", int(_pt_cres.library.get_pointer_to_function(_pt_cres.fndesc.llvm_func_name)))


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def penalize_tt(tt, zobrist_key, penalty):
    """Reduce stored TT depth for zobrist_key by penalty (clamped at 0)."""
    penalize_tt_raw(array_data_ptr(tt), len(tt), np.uint64(zobrist_key), np.int64(penalty))


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def probe_tt_snapshot_raw(tt_ptr, tt_len, zobrist_key):
    """Zero-NRT SSE2 SIMD 6-way SOA TT probe with immediate miss exit."""
    if tt_len >= 1:
        zk = np.uint64(zobrist_key)
        c_idx = np.int64((zk >> np.uint64(32)) & np.uint64(tt_len - 1))
        c_ptr = tt_ptr + (c_idx << np.int64(6))
        k16 = np.uint16(zk)
        match_mask = _simd_match_key16(c_ptr, k16)
        if match_mask != np.uint32(0):
            data_p = int_to_ptr(c_ptr + np.int64(16), np.uint64)
            while match_mask != np.uint32(0):
                idx = int(_ctz_u32(match_mask) >> np.uint32(1))
                match_mask &= ~(np.uint32(3) << np.uint32(idx * 2))
                raw = data_p[idx]
                gb = np.uint8(raw >> np.uint64(56))
                e_flag = gb & np.uint8(3)
                if e_flag != TT_FLAG_NONE:
                    e_bm = np.uint16(raw & np.uint64(0xFFFF))
                    e_score = np.int32(np.int16(np.uint16(raw >> np.uint64(16))))
                    e_se = np.int16(np.uint16(raw >> np.uint64(32)))
                    e_depth = np.int32(np.uint8(raw >> np.uint64(48)))
                    e_pv = (gb & TT_PV_BIT) != np.uint8(0)
                    return e_flag, e_depth, e_score, e_se, e_pv, e_bm
    return np.uint8(TT_FLAG_NONE), np.int32(0), np.int32(0), TT_EVAL_NONE, False, np.uint16(0)


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def probe_tt_snapshot(tt, zobrist_key):
    """Atomic 64-bit scalar-snapshot TT probe."""
    return probe_tt_snapshot_raw(array_data_ptr(tt), len(tt), np.uint64(zobrist_key))


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def probe_tt_best_move(tt, zobrist_key):
    """Pure-Python-safe TT lookup returning (flag, best_move) without np.record boxing."""
    e_flag, _, _, _, _, e_bm = probe_tt_snapshot_raw(array_data_ptr(tt), len(tt), np.uint64(zobrist_key))
    return e_flag, e_bm


@nb.njit(nb.void(nb.int64, nb.int64, nb.uint64, nb.int64, nb.int64, nb.int16, nb.int64, nb.uint16, nb.uint8, nb.boolean), cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def store_tt_raw(tt_ptr, tt_len, zobrist_key, depth, score, static_eval, flag, best_move, current_generation, is_pv):
    """Zero-NRT SIMD 6-way SOA TT store with Stockfish-style replacement and 5-bit aging."""
    if tt_len < 1:
        return
    zk = np.uint64(zobrist_key)
    c_idx = np.int64((zk >> np.uint64(32)) & np.uint64(tt_len - 1))
    c_ptr = tt_ptr + (c_idx << np.int64(6))
    k16 = np.uint16(zk)
    cur_gen5 = np.uint8(current_generation) & TT_GEN_MASK
    d_clamped = int(depth)
    if d_clamped < 0:
        d_clamped = 0
    elif d_clamped > 255:
        d_clamped = 255
    bm_u16 = np.uint16(best_move)
    flag_u8 = np.uint8(flag) & np.uint8(3)
    data_p = int_to_ptr(c_ptr + np.int64(16), np.uint64)
    keys_p = int_to_ptr(c_ptr, np.uint16)

    match_mask = _simd_match_key16(c_ptr, k16)
    while match_mask != np.uint32(0):
        idx = int(_ctz_u32(match_mask) >> np.uint32(1))
        match_mask &= ~(np.uint32(3) << np.uint32(idx * 2))
        raw = data_p[idx]
        gb = np.uint8(raw >> np.uint64(56))
        e_flag = gb & np.uint8(3)
        if e_flag == TT_FLAG_NONE:
            continue
        e_depth = np.uint8(raw >> np.uint64(48))
        e_gen5 = gb >> TT_GEN_SHIFT
        e_score = np.int16(np.uint16(raw >> np.uint64(16)))
        e_se = np.int16(np.uint16(raw >> np.uint64(32)))
        e_bm = np.uint16(raw & np.uint64(0xFFFF))
        e_pv = (gb & TT_PV_BIT) != np.uint8(0)
        final_bm = e_bm if bm_u16 == 0 else bm_u16
        replace = (
            (flag_u8 == TT_FLAG_EXACT and (d_clamped > 0 or e_depth == 0))
            or e_gen5 != cur_gen5
            or (d_clamped + (2 if is_pv else 0) > int(e_depth) + (2 if e_pv else 0) - 4)
        )
        if replace:
            se_i16 = np.int16(static_eval) if static_eval != TT_EVAL_NONE else e_se
            data_p[idx] = _pack_tt_entry_u64(np.uint8(d_clamped), np.int16(score), se_i16, flag_u8, cur_gen5, final_bm, bool(is_pv))
        else:
            new_se, new_depth, new_bm, updated = e_se, e_depth, e_bm, False
            if static_eval != TT_EVAL_NONE and e_se == TT_EVAL_NONE:
                new_se, updated = np.int16(static_eval), True
            if bm_u16 != 0 and flag_u8 != TT_FLAG_ALPHA and (e_bm == 0 or (d_clamped > 0 and e_flag == TT_FLAG_ALPHA)) and new_bm != bm_u16:
                new_bm, updated = bm_u16, True
            if e_depth >= 8 and e_flag != TT_FLAG_EXACT and abs(np.int32(e_score)) >= MATE_IN_MAX_PLY:
                aged_depth = np.uint8(int(e_depth) - 1)
                if aged_depth != new_depth:
                    new_depth, updated = aged_depth, True
            if updated:
                data_p[idx] = _pack_tt_entry_u64(new_depth, e_score, new_se, e_flag, e_gen5, new_bm, e_pv)
        return

    dst = 0
    min_val = 999999
    for i in nb.literal_unroll((0, 1, 2, 3, 4, 5)):
        raw = data_p[i]
        gb = np.uint8(raw >> np.uint64(56))
        if (gb & np.uint8(3)) == TT_FLAG_NONE:
            dst = i
            break
        e_depth_i = int(np.uint8(raw >> np.uint64(48)))
        e_gen_i = int(gb >> TT_GEN_SHIFT)
        e_pv_b = (gb & TT_PV_BIT) != np.uint8(0)
        age = (int(cur_gen5) - e_gen_i) & 0x1F
        if age > 15:
            age = 15
        rv = e_depth_i + (2 if e_pv_b else 0) - age * 8
        if rv < min_val:
            min_val = rv
            dst = i

    data_p[dst] = _pack_tt_entry_u64(np.uint8(d_clamped), np.int16(score), np.int16(static_eval), flag_u8, cur_gen5, bm_u16, bool(is_pv))
    keys_p[dst] = k16


if store_tt_raw.signatures:
    _st_cres = store_tt_raw.overloads[store_tt_raw.signatures[0]]
    _llvm_binding.add_symbol("chess_old_fn_store_tt", int(_st_cres.library.get_pointer_to_function(_st_cres.fndesc.llvm_func_name)))


@nb.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='always')
def store_tt(tt, zobrist_key, depth, score, static_eval, flag, best_move, current_generation, is_pv=False):
    """Store search/qsearch result in 64B 6-way SOA TT delegating to zero-NRT store_tt_raw."""
    store_tt_raw(array_data_ptr(tt), len(tt), np.uint64(zobrist_key), np.int64(depth), np.int64(score), np.int16(static_eval), np.int64(flag), np.uint16(best_move), np.uint8(current_generation), bool(is_pv))
