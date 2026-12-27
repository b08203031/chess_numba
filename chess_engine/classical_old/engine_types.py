"""Numba StructRef definitions, stable type signatures, and zero-copy LLVM symbol dispatch."""
from collections import OrderedDict
import os
import sys
import weakref
import llvmlite.binding as _llvm_binding
from llvmlite import ir as _llvm_ir
import numba
import numpy as np
from numba import types
from numba.core import cgutils, debuginfo
from numba.extending import intrinsic
from numba.experimental import structref
from chess_engine.classical_old.transposition_table import (
    tt_entry_dtype,
    numba_tt_entry_type,
    int_to_ptr,
    carray_from_addr,
    array_data_ptr,
)
from chess_engine.classical_old.constants import (
    MAX_PLY,
    CORRECTION_HISTORY_SIZE,
    CORRECTION_COLOR_SIZE,
    MATERIAL_TABLE_SIZE,
    LOW_PLY_HISTORY_SIZE,
    LOW_PLY_HISTORY_MOVE_SLOTS,
    BB_SQUARES,
    RANK_MASKS,
    KING_FLANKS,
    MG_MATERIAL_VALUES,
    EG_MATERIAL_VALUES,
    LMP_MOVE_COUNT,
    PST_PACKED,
    REDUCTIONS,
    default_search_tune_array,
)

# Global table of compiled native function pointers indexed by FN_* slot ids.
_GLOBAL_FN_PTRS = np.zeros(20, dtype=np.int64)

# Strong references keeping shared read-only NumPy buffers alive for LLVM MCJIT symbols.
_SHARED_TABLE_REFS = {}


# Single consolidated read-only constant blob (1 external LLVM symbol for all LUTs).
_RO_BLOB_SIZE = 262144
_RO_BLOB = np.zeros(_RO_BLOB_SIZE, dtype=np.uint8)
_llvm_binding.add_symbol("chess_old_ro_blob", int(_RO_BLOB.ctypes.data))

_RO_LAYOUT = (
    ("chess_old_bb_squares", 512), ("chess_old_rank_masks", 64), ("chess_old_king_flanks", 64),
    ("chess_old_mg_mat_vals", 64), ("chess_old_eg_mat_vals", 64), ("chess_old_see_piece_values", 64),
    ("chess_old_file_masks", 64), ("chess_old_knight_attacks", 512), ("chess_old_king_attacks", 512),
    ("chess_old_pawn_attacks", 1024), ("chess_old_bishop_row_ptrs", 512), ("chess_old_rook_row_ptrs", 512),
    ("chess_old_bishop_masks", 512), ("chess_old_rook_masks", 512), ("chess_old_bishop_magics", 512),
    ("chess_old_rook_magics", 512), ("chess_old_bishop_rel_bits", 64), ("chess_old_rook_rel_bits", 64),
    ("chess_old_rook_rays", 512), ("chess_old_bishop_rays", 512), ("chess_old_king_zones", 512),
    ("chess_old_king_ring_masks", 4096), ("chess_old_lmp_move_count", 512), ("chess_old_reductions", 1024),
    ("chess_old_pst_packed", 6144), ("chess_old_psq_keys", 6144), ("chess_old_rule50_keys", 128),
    ("chess_old_ep_keys", 64), ("chess_old_castle_keys", 128), ("chess_old_castling_update_mask", 512),
    ("chess_old_adjacent_sq_mask", 512), ("chess_old_adj_files", 64), ("chess_old_w_fwd_ranks", 512),
    ("chess_old_b_fwd_ranks", 512), ("chess_old_w_passed_masks", 512), ("chess_old_b_passed_masks", 512),
    ("chess_old_w_fwd_file", 512), ("chess_old_b_fwd_file", 512), ("chess_old_phalanx_mask", 512),
    ("chess_old_w_support_mask", 512), ("chess_old_b_support_mask", 512), ("chess_old_w_bwd_mask", 512),
    ("chess_old_b_bwd_mask", 512), ("chess_old_push_to_edges", 256), ("chess_old_push_close", 64),
    ("chess_old_push_away", 64), ("chess_old_push_to_corners", 256), ("chess_old_krppkrp_scale", 64),
    ("chess_old_sq_between", 32768), ("chess_old_line_bb", 32768), ("chess_old_manhattan_dist", 16384),
    ("chess_old_manhattan_dist", 16384), ("chess_old_chebyshev_dist", 16384), ("chess_old_kpk_bitbase", 24576),
    ("chess_old_cuckoo_keys", 65536), ("chess_old_cuckoo_moves", 16384),
    ("chess_old_knight_mob_p", 128), ("chess_old_bishop_mob_p", 128), ("chess_old_rook_mob_p", 128),
    ("chess_old_queen_mob_p", 256), ("chess_old_outpost_kn_p", 128), ("chess_old_outpost_bi_p", 128),
    ("chess_old_passed_p", 128),
)

_RO_OFFSETS = {}
_RO_CAPS = {}
_ro_cur = 0
for _nm, _cap in _RO_LAYOUT:
    _RO_OFFSETS[_nm] = _ro_cur
    _RO_CAPS[_nm] = _cap
    _ro_cur += _cap
assert _ro_cur <= _RO_BLOB_SIZE, f"RO_BLOB overflow: {_ro_cur} > {_RO_BLOB_SIZE}"


def register_shared_table(sym_name: str, arr: np.ndarray) -> np.ndarray:
    """Pin a C-contiguous NumPy array into chess_ro_blob (or bind standalone LLVM symbol)."""
    c_arr = arr if arr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(arr)
    _SHARED_TABLE_REFS[sym_name] = c_arr
    off = _RO_OFFSETS.get(sym_name)
    if off is not None:
        cap = _RO_CAPS[sym_name]
        if c_arr.nbytes > cap:
            raise RuntimeError(f"RO_BLOB slot {sym_name} overflow: {c_arr.nbytes} > {cap}")
        _RO_BLOB[off : off + c_arr.nbytes] = np.frombuffer(c_arr, dtype=np.uint8)
    else:
        _llvm_binding.add_symbol(sym_name, int(c_arr.ctypes.data))
    return c_arr


def _extend_idx_i64(builder, val, numba_ty):
    """Cast any integer value to LLVM i64 preserving signedness."""
    i64 = _llvm_ir.IntType(64)
    width = val.type.width
    if width == 64:
        return val
    unlit_ty = types.unliteral(numba_ty)
    is_signed = getattr(unlit_ty, "signed", True)
    if width < 64:
        return builder.sext(val, i64) if is_signed else builder.zext(val, i64)
    return builder.trunc(val, i64)


def make_sym_loader_1d(sym_name: str, elem_ty):
    """Build a zero-copy @intrinsic loader from chess_ro_blob (or standalone symbol)."""
    blob_off = _RO_OFFSETS.get(sym_name, -1)
    ns = {
        "intrinsic": intrinsic,
        "types": types,
        "_llvm_ir": _llvm_ir,
        "_extend_idx_i64": _extend_idx_i64,
        "sym_name": sym_name,
        "blob_off": blob_off,
        "elem_ty": elem_ty,
    }
    if blob_off >= 0:
        src = """
@intrinsic
def _load_1d(typingctx, idx_t):
    if not isinstance(idx_t, types.Integer):
        return None
    sig = elem_ty(types.unliteral(idx_t))

    def codegen(context, builder, sig, args):
        mod = builder.module
        i8 = _llvm_ir.IntType(8)
        i64 = _llvm_ir.IntType(64)
        ll_elem = context.get_data_type(elem_ty)
        gv = mod.globals.get("chess_old_ro_blob")
        if gv is None:
            gv = _llvm_ir.GlobalVariable(mod, _llvm_ir.ArrayType(i8, 0), name="chess_old_ro_blob")
            gv.linkage = "external"
            gv.global_constant = True
        base = builder.bitcast(gv, i8.as_pointer())
        idx64 = _extend_idx_i64(builder, args[0], sig.args[0])
        elem_sz = context.get_abi_sizeof(ll_elem)
        byte_off = builder.add(_llvm_ir.Constant(i64, blob_off), builder.mul(idx64, _llvm_ir.Constant(i64, elem_sz)))
        return builder.load(builder.bitcast(builder.gep(base, [byte_off], inbounds=True), ll_elem.as_pointer()))

    return sig, codegen
"""
    else:
        src = """
@intrinsic
def _load_1d(typingctx, idx_t):
    if not isinstance(idx_t, types.Integer):
        return None
    sig = elem_ty(types.unliteral(idx_t))

    def codegen(context, builder, sig, args):
        mod = builder.module
        ll_elem = context.get_data_type(elem_ty)
        gv = mod.globals.get(sym_name)
        if gv is None:
            gv = _llvm_ir.GlobalVariable(mod, _llvm_ir.ArrayType(ll_elem, 0), name=sym_name)
            gv.linkage = "external"
            gv.global_constant = True
        ptr = builder.bitcast(gv, ll_elem.as_pointer())
        idx64 = _extend_idx_i64(builder, args[0], sig.args[0])
        return builder.load(builder.gep(ptr, [idx64], inbounds=True))

    return sig, codegen
"""
    exec(src, ns)
    return ns["_load_1d"]


def make_sym_loader_2d(sym_name: str, cols: int, elem_ty):
    """Build a zero-copy @intrinsic loader for a 2D table via chess_ro_blob (or standalone symbol)."""
    blob_off = _RO_OFFSETS.get(sym_name, -1)
    ns = {
        "intrinsic": intrinsic,
        "types": types,
        "_llvm_ir": _llvm_ir,
        "_extend_idx_i64": _extend_idx_i64,
        "sym_name": sym_name,
        "blob_off": blob_off,
        "cols": int(cols),
        "elem_ty": elem_ty,
    }
    if blob_off >= 0:
        src = """
@intrinsic
def _load_2d(typingctx, row_t, col_t):
    if not (isinstance(row_t, types.Integer) and isinstance(col_t, types.Integer)):
        return None
    sig = elem_ty(types.unliteral(row_t), types.unliteral(col_t))

    def codegen(context, builder, sig, args):
        mod = builder.module
        i8 = _llvm_ir.IntType(8)
        i64 = _llvm_ir.IntType(64)
        ll_elem = context.get_data_type(elem_ty)
        gv = mod.globals.get("chess_old_ro_blob")
        if gv is None:
            gv = _llvm_ir.GlobalVariable(mod, _llvm_ir.ArrayType(i8, 0), name="chess_old_ro_blob")
            gv.linkage = "external"
            gv.global_constant = True
        base = builder.bitcast(gv, i8.as_pointer())
        r64 = _extend_idx_i64(builder, args[0], sig.args[0])
        c64 = _extend_idx_i64(builder, args[1], sig.args[1])
        flat = builder.add(builder.mul(r64, _llvm_ir.Constant(i64, cols)), c64)
        elem_sz = context.get_abi_sizeof(ll_elem)
        byte_off = builder.add(_llvm_ir.Constant(i64, blob_off), builder.mul(flat, _llvm_ir.Constant(i64, elem_sz)))
        return builder.load(builder.bitcast(builder.gep(base, [byte_off], inbounds=True), ll_elem.as_pointer()))

    return sig, codegen
"""
    else:
        src = """
@intrinsic
def _load_2d(typingctx, row_t, col_t):
    if not (isinstance(row_t, types.Integer) and isinstance(col_t, types.Integer)):
        return None
    sig = elem_ty(types.unliteral(row_t), types.unliteral(col_t))

    def codegen(context, builder, sig, args):
        mod = builder.module
        i64 = _llvm_ir.IntType(64)
        ll_elem = context.get_data_type(elem_ty)
        gv = mod.globals.get(sym_name)
        if gv is None:
            gv = _llvm_ir.GlobalVariable(mod, _llvm_ir.ArrayType(ll_elem, 0), name=sym_name)
            gv.linkage = "external"
            gv.global_constant = True
        ptr = builder.bitcast(gv, ll_elem.as_pointer())
        r64 = _extend_idx_i64(builder, args[0], sig.args[0])
        c64 = _extend_idx_i64(builder, args[1], sig.args[1])
        flat = builder.add(builder.mul(r64, _llvm_ir.Constant(i64, cols)), c64)
        return builder.load(builder.gep(ptr, [flat], inbounds=True))

    return sig, codegen
"""
    exec(src, ns)
    return ns["_load_2d"]


def _alloca_uninit_entry(builder, ty):
    """Allocate an uninitialized stack slot in the function entry block (no dead zero-fill)."""
    with debuginfo.suspend_emission(builder):
        with builder.goto_entry_block():
            return builder.alloca(ty)


def _emit_lifetime(builder, ptr, size_bytes, is_start):
    """Emit llvm.lifetime.start/end.p0i8 so LLVM StackSlotColoring reuses disjoint return slots."""
    mod = builder.module
    i64 = _llvm_ir.IntType(64)
    i8p = _llvm_ir.IntType(8).as_pointer()
    name = "llvm.lifetime.start.p0i8" if is_start else "llvm.lifetime.end.p0i8"
    fn = mod.globals.get(name)
    if fn is None:
        fn = _llvm_ir.Function(mod, _llvm_ir.FunctionType(_llvm_ir.VoidType(), [i64, i8p]), name=name)
    p8 = builder.bitcast(ptr, i8p)
    builder.call(fn, [_llvm_ir.Constant(i64, int(size_bytes)), p8])


def make_direct_sym_caller(sym_name: str, resty, argtys):
    """Build a zero-NRT, zero-exception @intrinsic calling an exported @njit_sig LLVM symbol."""
    n = len(argtys)
    pnames = ", ".join(f"a{i}" for i in range(n))
    ns = {
        "intrinsic": intrinsic,
        "types": types,
        "cgutils": cgutils,
        "_llvm_ir": _llvm_ir,
        "_alloca_uninit_entry": _alloca_uninit_entry,
        "_emit_lifetime": _emit_lifetime,
        "sym_name": sym_name,
        "resty": resty,
        "argtys": tuple(argtys),
    }
    src = (
        f"@intrinsic\n"
        f"def _sym_call(typingctx{', ' + pnames if n else ''}):\n"
        f"    call_sig = resty(*argtys)\n"
        f"    def codegen(context, builder, sig, args):\n"
        f"        mod = builder.module\n"
        f"        cc = context.call_conv\n"
        f"        fnty = cc.get_function_type(resty, argtys)\n"
        f"        fn = mod.globals.get(sym_name)\n"
        f"        if fn is None:\n"
        f"            fn = _llvm_ir.Function(mod, fnty, name=sym_name)\n"
        f"            fn.linkage = 'external'\n"
        f"            fn.attributes.add('nounwind')\n"
        f"        exc_ptr = _llvm_ir.Constant(fnty.args[1], None)\n"
        f"        arginfo = cc._get_arg_packer(argtys)\n"
        f"        packed = list(arginfo.as_arguments(builder, args))\n"
        f"        ret_ll_ty = cc.get_return_type(resty).pointee\n"
        f"        ret_sz = context.get_abi_sizeof(ret_ll_ty)\n"
        f"        ret_ptr = _alloca_uninit_entry(builder, ret_ll_ty)\n"
        f"        _emit_lifetime(builder, ret_ptr, ret_sz, True)\n"
        f"        builder.call(fn, [ret_ptr, exc_ptr] + packed, attrs=('nounwind',))\n"
        f"        if resty == types.void:\n"
        f"            _emit_lifetime(builder, ret_ptr, ret_sz, False)\n"
        f"            return context.get_dummy_value()\n"
        f"        raw_ret = builder.load(ret_ptr)\n"
        f"        _emit_lifetime(builder, ret_ptr, ret_sz, False)\n"
        f"        return context.get_returned_value(builder, resty, raw_ret)\n"
        f"    return call_sig, codegen\n"
    )
    exec(src, ns)
    return ns["_sym_call"]


def _register_fn_slot(disp):
    slot = getattr(disp, "_fn_slot", None)
    sym = getattr(disp, "_fn_sym", None)
    if (slot is not None or sym is not None) and disp.signatures:
        cres = disp.overloads[disp.signatures[0]]
        ptr = cres.library.get_pointer_to_function(cres.fndesc.llvm_func_name)
        if slot is not None:
            _GLOBAL_FN_PTRS[slot] = np.int64(ptr)
        if sym is not None:
            _llvm_binding.add_symbol(sym, int(ptr))


def make_indirect_caller(resty, argtys):
    """Build a zero-NRT, zero-exception @intrinsic calling a Numba native-ABI function pointer."""
    n = len(argtys)
    pnames = ", ".join(f"a{i}" for i in range(n))
    ns = {
        "intrinsic": intrinsic,
        "types": types,
        "cgutils": cgutils,
        "_llvm_ir": _llvm_ir,
        "_alloca_uninit_entry": _alloca_uninit_entry,
        "_emit_lifetime": _emit_lifetime,
        "resty": resty,
        "argtys": tuple(argtys),
    }
    src = (
        f"@intrinsic\n"
        f"def _call(typingctx, addr_t{', ' + pnames if n else ''}):\n"
        f"    call_sig = resty(types.int64, *argtys)\n"
        f"    def codegen(context, builder, sig, args):\n"
        f"        cc = context.call_conv\n"
        f"        fnty = cc.get_function_type(resty, argtys)\n"
        f"        callee = builder.inttoptr(args[0], fnty.as_pointer())\n"
        f"        exc_ptr = _llvm_ir.Constant(fnty.args[1], None)\n"
        f"        arginfo = cc._get_arg_packer(argtys)\n"
        f"        packed = list(arginfo.as_arguments(builder, args[1:]))\n"
        f"        ret_ll_ty = cc.get_return_type(resty).pointee\n"
        f"        ret_sz = context.get_abi_sizeof(ret_ll_ty)\n"
        f"        ret_ptr = _alloca_uninit_entry(builder, ret_ll_ty)\n"
        f"        _emit_lifetime(builder, ret_ptr, ret_sz, True)\n"
        f"        builder.call(callee, [ret_ptr, exc_ptr] + packed, attrs=('nounwind',))\n"
        f"        if resty == types.void:\n"
        f"            _emit_lifetime(builder, ret_ptr, ret_sz, False)\n"
        f"            return context.get_dummy_value()\n"
        f"        raw_ret = builder.load(ret_ptr)\n"
        f"        _emit_lifetime(builder, ret_ptr, ret_sz, False)\n"
        f"        return context.get_returned_value(builder, resty, raw_ret)\n"
        f"    return call_sig, codegen\n"
    )
    exec(src, ns)
    return ns["_call"]


def njit_sig(sig, fn_slot=None, fn_sym=None, defer=False, **kwargs):
    """Explicit-signature @numba.njit registering slot & symbol pointers; defers when requested."""
    def decorator(fn):
        disp = numba.njit(**kwargs)(fn)
        disp._explicit_sig = sig
        disp._fn_slot = fn_slot
        disp._fn_sym = fn_sym
        if not defer and not os.environ.get("CHESS_NUMBA_DEFER_EAGER"):
            disp.compile(sig)
            disp.disable_compile()
            _register_fn_slot(disp)
        return disp
    return decorator


def compile_explicit(*dispatchers):
    """Compile (or load from disk cache), register slot/symbol pointers, and lock dispatchers."""
    for disp in dispatchers:
        sig = getattr(disp, "_explicit_sig", None)
        if sig is not None and not disp.overloads:
            disp.compile(sig)
            disp.disable_compile()
        _register_fn_slot(disp)


# Register shared constant lookup tables (zero .rodata duplication across .nbc caches).
register_shared_table("chess_old_bb_squares", BB_SQUARES)
register_shared_table("chess_old_rank_masks", RANK_MASKS)
register_shared_table("chess_old_king_flanks", KING_FLANKS)
register_shared_table("chess_old_mg_mat_vals", MG_MATERIAL_VALUES)
register_shared_table("chess_old_eg_mat_vals", EG_MATERIAL_VALUES)
register_shared_table("chess_old_lmp_move_count", LMP_MOVE_COUNT)
register_shared_table("chess_old_pst_packed", PST_PACKED)
register_shared_table("chess_old_reductions", REDUCTIONS)

_ld_bb_sq = make_sym_loader_1d("chess_old_bb_squares", types.uint64)
_ld_rank_mask = make_sym_loader_1d("chess_old_rank_masks", types.uint64)
_ld_king_flank = make_sym_loader_1d("chess_old_king_flanks", types.uint64)
_ld_mg_mat = make_sym_loader_1d("chess_old_mg_mat_vals", types.int32)
_ld_eg_mat = make_sym_loader_1d("chess_old_eg_mat_vals", types.int32)
_ld_lmp_cnt = make_sym_loader_1d("chess_old_lmp_move_count", types.int32)
_ld_pst_packed = make_sym_loader_2d("chess_old_pst_packed", 64, types.uint64)
_ld_reduction = make_sym_loader_1d("chess_old_reductions", types.int32)

_call_penalize_tt_sym = make_direct_sym_caller(
    "chess_old_fn_penalize_tt",
    types.void,
    (types.int64, types.int64, types.uint64, types.int64),
)
_call_store_tt_sym = make_direct_sym_caller(
    "chess_old_fn_store_tt",
    types.void,
    (types.int64, types.int64, types.uint64, types.int64, types.int64, types.int16, types.int64, types.uint16, types.uint8, types.boolean),
)


@intrinsic
def as_ctx_ptr(typingctx, ctx_t):
    """Extract raw_ptrs_addr int64 from a SearchContext StructRef or pass through int64 with zero NRT."""
    if isinstance(ctx_t, types.Integer):
        sig = types.int64(ctx_t)
        def codegen(context, builder, sig, args):
            i64 = context.get_value_type(types.int64)
            return args[0] if args[0].type == i64 else builder.sext(args[0], i64)
        return sig, codegen
    if isinstance(ctx_t, types.StructRef):
        sig = types.int64(ctx_t)
        f_idx = list(ctx_t.get_data_type().field_dict).index("raw_ptrs_addr")
        def codegen(context, builder, sig, args):
            mi_wrap = cgutils.create_struct_proxy(ctx_t)(context, builder, args[0])
            voidptr = context.nrt.meminfo_data(builder, mi_wrap.meminfo)
            dptr = builder.bitcast(voidptr, context.get_data_type(ctx_t.get_data_type()).as_pointer())
            return builder.load(cgutils.gep_inbounds(builder, dptr, 0, f_idx))
        return sig, codegen


EVAL_CACHE_SIZE = 16384
EVAL_CACHE_MASK = EVAL_CACHE_SIZE - 1
MAX_NNUE_HL = 1024
NNUE_ACC_LEN = (MAX_PLY + 4) * 2 * MAX_NNUE_HL
NNUE_DIRTY_NULL_FLAG = 4
RAW_PTRS_LEN = 79
RP_TT, RP_TT_LEN, RP_TT_MASK, RP_KILLER, RP_PV, RP_HIST = 0, 1, 2, 3, 4, 5
RP_NODES_ARR, RP_STOP, RP_GHIST, RP_COUNTER, RP_SS, RP_UNDO = 6, 7, 8, 9, 10, 11
RP_SCORES, RP_MOVES, RP_QM_TRIED, RP_QP_TRIED, RP_BAD_CAPS, RP_CONT_HIST = 12, 13, 14, 15, 16, 17
RP_LPH, RP_PAWN_HIST, RP_PCORR, RP_MCORR, RP_NPCORR_W, RP_NPCORR_B = 18, 19, 20, 21, 22, 23
RP_CCORR, RP_BFLY, RP_CAP_HIST, RP_CM_TRIED, RP_CA_TRIED, RP_CV_TRIED = 24, 25, 26, 27, 28, 29
RP_CT_TRIED, RP_LIPV, RP_PAWN_TBL, RP_MAT_TBL, RP_EW = 30, 31, 32, 33, 34
RP_NODES_SEARCHED, RP_GHIST_COUNT, RP_TT_GEN, RP_NMP_MIN_PLY, RP_LIPV_LEN, RP_EW_LEN = 35, 36, 37, 38, 39, 40
RP_ZERO_CONT, RP_FN_TABLE, RP_EVAL_SCRATCH, RP_NODE_STATE, RP_EVAL_CACHE = 41, 42, 43, 44, 45
RP_PAWN_DIRTY, RP_PAWN_BG, RP_TUNE = 46, 47, 48
RP_NNUE_L0W, RP_NNUE_L0B, RP_NNUE_L1W, RP_NNUE_L1B, RP_NNUE_KBMAP = 49, 50, 51, 52, 53
RP_NNUE_ACC, RP_NNUE_VALID, RP_NNUE_DIRTY = 54, 55, 56
RP_NNUE_HL, RP_NNUE_OB, RP_NNUE_KB, RP_NNUE_FLAGS = 57, 58, 59, 60
RP_NNUE_QA, RP_NNUE_QB, RP_NNUE_SCALE, RP_NNUE_ACTIVE = 61, 62, 63, 64
RP_NNUE_L0W_WK, RP_NNUE_L0W_BK, RP_NNUE_XOR_WK, RP_NNUE_XOR_BK = 65, 66, 67, 68
RP_NNUE_KBHM, RP_NNUE_OB_LUT, RP_NNUE_FINNY_ACC, RP_NNUE_FINNY_PCS = 69, 70, 71, 72
RP_NNUE_ACC_SLOT, RP_NNUE_FINNY_SLOTS = 73, 74
RP_NNUE_DIV_QA_M, RP_NNUE_DIV_QA_S, RP_NNUE_DIV_QAB_M, RP_NNUE_DIV_QAB_S = 75, 76, 77, 78
# RP_NNUE_FLAGS bit layout (bits 0..1 preserved for external tests/compat)
NNUE_RFLAG_HM = 1
NNUE_RFLAG_SIMD = 2
NNUE_RFLAG_ISA_SHIFT = 2
NNUE_RFLAG_ISA_MASK = 0x7 << 2
NNUE_RFLAG_MADD16 = 1 << 5
NNUE_RFLAG_STD_QUANT = 1 << 6
NNUE_RFLAG_KING_REFRESH = 1 << 7
NNUE_ISA_SCALAR, NNUE_ISA_AVX2, NNUE_ISA_AVXVNNI, NNUE_ISA_AVX512, NNUE_ISA_AVX512VNNI = 0, 1, 2, 3, 4
ROOT_EXCL_COUNT_IDX = 140
ROOT_EXCL_MOVES_BYTE_OFF = 141 * 8
PAWN_HIST_UNINIT = np.int16(-32768)
FN_EVAL, FN_EVAL_AMT_KS, FN_EVAL_PASSED, FN_QS, FN_NEXT_MOVE, FN_POST_HEUR = 0, 1, 2, 3, 4, 5
FN_PRUNE_QUIET, FN_PRUNE_CAP, FN_TT_FH, FN_TT_VERIFY, FN_PROBCUT_PREP, FN_SEARCH, FN_SCORE_QUIETS = 6, 7, 8, 9, 10, 11, 12
FN_LMR, FN_NMP, FN_PROBCUT, FN_SINGULAR = 13, 14, 15, 16


WHITE, BLACK = 0, 1
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 0, 1, 2, 3, 4, 5

piece_bbs_signature = numba.uint64[::1]
occupancy_bbs_signature = numba.uint64[::1]
game_state_signature = numba.uint64[::1]
piece_counts_signature = numba.types.UniTuple(numba.int32, 12)
unmake_info_signature = numba.types.Tuple([numba.int8, numba.int8, numba.uint8, numba.uint8, numba.uint16, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64,])

undo_entry_dtype = np.dtype([('zobrist_key', np.uint64), ('pawn_key', np.uint64), ('minor_key', np.uint64), ('np_white_key', np.uint64), ('np_black_key', np.uint64), ('psqt_score', np.uint64), ('halfmove_clock', np.uint16), ('moving_piece', np.int8), ('captured_piece', np.int8), ('castling_rights', np.uint8), ('ep_square', np.uint8), ('pad', np.uint8, 10),])
numba_undo_entry_type = numba.from_dtype(undo_entry_dtype)
undo_stack_signature = numba.types.Array(numba_undo_entry_type, 1, 'C')

search_stack_entry_dtype = np.dtype([
    ('ply_hash', np.uint64), ('static_eval', np.int32), ('reduction', np.int32),
    ('cutoff_cnt', np.int32), ('move_count', np.int32), ('mp_stage', np.int32),
    ('mp_current_idx', np.int32), ('mp_captures_end', np.int32), ('mp_quiets_end', np.int32),
    ('mp_bad_captures_count', np.int32), ('mp_bad_captures_idx', np.int32),
    ('move', np.uint16), ('piece', np.int8), ('captured_piece', np.int8),
    ('tt_hit', np.bool_), ('move_is_capture', np.bool_), ('tt_pv', np.bool_),
    ('pad', np.uint8, 9),
])
numba_search_stack_entry_type = numba.from_dtype(search_stack_entry_dtype)
search_stack_signature = numba.types.Array(numba_search_stack_entry_type, 1, 'C')

pawn_table_entry_dtype = np.dtype([
    ('keys', np.uint64), ('w_passed', np.uint64), ('b_passed', np.uint64),
    ('w_attacks_span', np.uint64), ('b_attacks_span', np.uint64),
    ('mg', np.int32), ('eg', np.int32),
    ('w_shield_mg', np.int16), ('w_shield_eg', np.int16),
    ('b_shield_mg', np.int16), ('b_shield_eg', np.int16),
    ('w_king_sq', np.int8), ('b_king_sq', np.int8),
    ('castling_rights', np.uint8), ('padding', np.uint8, 5),
])
numba_pawn_table_entry_type = numba.from_dtype(pawn_table_entry_dtype)

material_table_entry_dtype = np.dtype([('key', np.uint64), ('ew_sig', np.uint64), ('mg_val', np.int32), ('eg_val', np.int32), ('npm', np.int32), ('phase', np.int32),])
numba_material_table_entry_type = numba.from_dtype(material_table_entry_dtype)

# Field order is part of the StructRef cache key; keep C-contiguous layouts exact.
search_context_spec = [
    ('transposition_table', numba.types.Array(numba_tt_entry_type, 1, 'C')),
    ('killer_moves', numba.uint16[::1]),
    ('pv_table', numba.uint16[:, ::1]),
    ('history_table', numba.int32[:, ::1]),
    ('nodes_searched', numba.uint64),
    ('nodes_searched_array', numba.uint64[::1]),
    ('end_time', numba.float64),
    ('stop_flag', numba.boolean[::1]),
    ('game_history', numba.uint64[::1]),
    ('game_history_count', numba.int32),
    ('tt_generation', numba.uint8),
    ('counter_moves', numba.uint16[:, ::1]),
    ('search_stack', search_stack_signature),
    ('undo_stack', undo_stack_signature),
    ('move_scores', numba.int32[:, ::1]),
    ('moves_buffer', numba.uint16[:, ::1]),
    ('quiet_moves_tried', numba.uint16[:, ::1]),
    ('quiet_pieces_tried', numba.int8[:, ::1]),
    ('bad_captures', numba.uint16[:, ::1]),
    ('continuation_history', numba.int16[:, :, :, :, ::1]),
    ('low_ply_history', numba.int16[:, ::1]),
    ('pawn_history', numba.int16[:, :, ::1]),
    ('pawn_correction_history', numba.int16[::1]),
    ('minor_correction_history', numba.int16[::1]),
    ('non_pawn_correction_history_white', numba.int16[::1]),
    ('non_pawn_correction_history_black', numba.int16[::1]),
    ('continuation_correction_history', numba.int16[:, :, :, ::1]),
    ('butterfly_history', numba.int32[:, ::1]),
    ('capture_history', numba.int32[:, :, ::1]),
    ('capture_moves_tried', numba.uint16[:, ::1]),
    ('capture_aggressor_tried', numba.int8[:, ::1]),
    ('capture_victim_tried', numba.int8[:, ::1]),
    ('capture_tosq_tried', numba.int8[:, ::1]),
    ('nmp_min_ply', numba.int32),
    ('last_iteration_pv', numba.uint16[::1]),
    ('last_iteration_pv_len', numba.int32),
    ('pawn_table', numba.types.Array(numba_pawn_table_entry_type, 1, 'C')),
    ('material_table', numba.types.Array(numba_material_table_entry_type, 1, 'C')),
    ('eval_weights', numba.int32[::1]),
    ('raw_ptrs', numba.int64[::1]),
    ('raw_ptrs_addr', numba.int64),
    ('zero_cont', numba.int16[::1]),
    ('eval_scratch', numba.uint64[::1]),
    ('node_state', numba.uint64[:, ::1]),
    ('eval_cache', numba.uint64[:, ::1]),
    ('pawn_dirty', numba.uint8[::1]),
    ('tune', numba.int32[::1]),
    ('nnue_acc', numba.int16[::1]),
    ('nnue_acc_valid', numba.uint8[::1]),
    ('nnue_dirty', numba.int16[:, ::1]),
]
_SEARCH_CONTEXT_FIELD_NAMES = [name for name, _ in search_context_spec]


class SearchContextProxy(structref.StructRefProxy):
    """Python-side proxy for the disk-cached SearchContext StructRef."""

    def __new__(cls, *args):
        if cls is SearchContextProxy and len(args) == len(_SEARCH_CONTEXT_FIELD_NAMES): return _construct_search_context_proxy(*args)
        return structref.StructRefProxy.__new__(cls, *args)


@structref.register
class SearchContextType(types.StructRef):
    """StructRef type dropping literal specializations for stable disk-cache keys."""

    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(typ)) for name, typ in fields)


structref.define_proxy(SearchContextProxy, SearchContextType, _SEARCH_CONTEXT_FIELD_NAMES)
search_context_type = SearchContextType(tuple(search_context_spec))


@numba.njit(cache=True)
def _construct_search_context_proxy(
    transposition_table, killer_moves, pv_table, history_table, nodes_searched, nodes_searched_array,
    end_time, stop_flag, game_history, game_history_count, tt_generation, counter_moves,
    search_stack, undo_stack, move_scores, moves_buffer, quiet_moves_tried, quiet_pieces_tried,
    bad_captures, continuation_history, low_ply_history, pawn_history, pawn_correction_history,
    minor_correction_history, non_pawn_correction_history_white, non_pawn_correction_history_black,
    continuation_correction_history, butterfly_history, capture_history, capture_moves_tried,
    capture_aggressor_tried, capture_victim_tried, capture_tosq_tried, nmp_min_ply,
    last_iteration_pv, last_iteration_pv_len, pawn_table, material_table, eval_weights,
    raw_ptrs, raw_ptrs_addr, zero_cont, eval_scratch, node_state, eval_cache, pawn_dirty, tune,
    nnue_acc, nnue_acc_valid, nnue_dirty,
):
    """Disk-cached StructRef constructor matching search_context_spec field order."""
    return SearchContextProxy(
        transposition_table, killer_moves, pv_table, history_table, nodes_searched, nodes_searched_array,
        end_time, stop_flag, game_history, game_history_count, tt_generation, counter_moves,
        search_stack, undo_stack, move_scores, moves_buffer, quiet_moves_tried, quiet_pieces_tried,
        bad_captures, continuation_history, low_ply_history, pawn_history, pawn_correction_history,
        minor_correction_history, non_pawn_correction_history_white, non_pawn_correction_history_black,
        continuation_correction_history, butterfly_history, capture_history, capture_moves_tried,
        capture_aggressor_tried, capture_victim_tried, capture_tosq_tried, nmp_min_ply,
        last_iteration_pv, last_iteration_pv_len, pawn_table, material_table, eval_weights,
        raw_ptrs, raw_ptrs_addr, zero_cont, eval_scratch, node_state, eval_cache, pawn_dirty, tune,
        nnue_acc, nnue_acc_valid, nnue_dirty,
    )


_SCALAR_FIELDS = {
    "nodes_searched", "end_time", "game_history_count", "tt_generation",
    "nmp_min_ply", "last_iteration_pv_len",
}


@numba.njit(cache=True, nogil=True)
def _sc_get_u64(self): return np.uint64(self.raw_ptrs[35])
@numba.njit(cache=True, nogil=True)
def _sc_set_u64(self, value): self.raw_ptrs[35] = np.int64(value)
@numba.njit(cache=True, nogil=True)
def _sc_get_f64(self): return self.end_time
@numba.njit(cache=True, nogil=True)
def _sc_set_f64(self, value): self.end_time = value
@numba.njit(cache=True, nogil=True)
def _sc_get_u8(self): return np.uint8(self.raw_ptrs[37])
@numba.njit(cache=True, nogil=True)
def _sc_set_u8(self, value): self.raw_ptrs[37] = np.int64(value)
@numba.njit(cache=True, nogil=True)
def _sc_get_i32(self, idx):
    return np.int32(self.raw_ptrs[36 if idx == 0 else (38 if idx == 1 else 39)])
@numba.njit(cache=True, nogil=True)
def _sc_set_i32(self, idx, value):
    self.raw_ptrs[36 if idx == 0 else (38 if idx == 1 else 39)] = np.int64(value)
@numba.njit(cache=True, nogil=True)
def _sc_get_tt(self): return self.transposition_table
@numba.njit(cache=True, nogil=True)
def _sc_get_pawn_table(self): return self.pawn_table
@numba.njit(cache=True, nogil=True)
def _sc_get_material_table(self): return self.material_table
@numba.njit(cache=True, nogil=True)
def _sc_get_search_stack(self): return self.search_stack
@numba.njit(cache=True, nogil=True)
def _sc_get_undo_stack(self): return self.undo_stack
@numba.njit(cache=True, nogil=True)
def _sc_get_i8_2d(self, idx):
    if idx == 0: return self.quiet_pieces_tried
    if idx == 1: return self.capture_aggressor_tried
    return self.capture_victim_tried if idx == 2 else self.capture_tosq_tried
@numba.njit(cache=True, nogil=True)
def _sc_get_u16_1d(self, idx): return self.killer_moves if idx == 0 else self.last_iteration_pv
@numba.njit(cache=True, nogil=True)
def _sc_get_u16_2d(self, idx):
    if idx == 0: return self.pv_table
    if idx == 1: return self.counter_moves
    if idx == 2: return self.moves_buffer
    if idx == 3: return self.quiet_moves_tried
    return self.bad_captures if idx == 4 else self.capture_moves_tried
@numba.njit(cache=True, nogil=True)
def _sc_get_i16_1d(self, idx):
    if idx == 0: return self.pawn_correction_history
    if idx == 1: return self.minor_correction_history
    if idx == 2: return self.non_pawn_correction_history_white
    if idx == 3: return self.non_pawn_correction_history_black
    return self.zero_cont if idx == 4 else self.nnue_acc
@numba.njit(cache=True, nogil=True)
def _sc_get_i16_2d(self, idx): return self.low_ply_history if idx == 0 else self.nnue_dirty
@numba.njit(cache=True, nogil=True)
def _sc_get_i16_3d(self): return self.pawn_history
@numba.njit(cache=True, nogil=True)
def _sc_get_i16_4d(self): return self.continuation_correction_history
@numba.njit(cache=True, nogil=True)
def _sc_get_i16_5d(self): return self.continuation_history
@numba.njit(cache=True, nogil=True)
def _sc_get_i32_1d(self, idx): return self.eval_weights if idx == 0 else self.tune
@numba.njit(cache=True, nogil=True)
def _sc_get_i32_2d(self, idx):
    return self.history_table if idx == 0 else (self.move_scores if idx == 1 else self.butterfly_history)
@numba.njit(cache=True, nogil=True)
def _sc_get_i32_3d(self): return self.capture_history
@numba.njit(cache=True, nogil=True)
def _sc_get_u64_1d(self, idx):
    if idx == 0: return self.nodes_searched_array
    return self.game_history if idx == 1 else self.eval_scratch
@numba.njit(cache=True, nogil=True)
def _sc_get_u64_2d(self, idx): return self.node_state if idx == 0 else self.eval_cache
@numba.njit(cache=True, nogil=True)
def _sc_get_raw_ptrs(self): return self.raw_ptrs
@numba.njit(cache=True, nogil=True)
def _sc_get_raw_ptrs_addr(self): return self.raw_ptrs_addr
@numba.njit(cache=True, nogil=True)
def _sc_get_u8_1d(self, idx): return self.pawn_dirty if idx == 0 else self.nnue_acc_valid
@numba.njit(cache=True, nogil=True)
def _sc_get_bool_1d(self): return self.stop_flag


@numba.njit(cache=True, inline='always')
def _pb(p): return carray_from_addr(p, (12,), np.uint64)
@numba.njit(cache=True, inline='always')
def _ob(p): return carray_from_addr(p, (3,), np.uint64)
@numba.njit(cache=True, inline='always')
def _gs(p): return carray_from_addr(p, (18,), np.uint64)
@numba.njit(cache=True, inline='always')
def _ptrs(ctx_ptr): return int_to_ptr(ctx_ptr, np.int64)
@numba.njit(cache=True, inline='always')
def _ctx_ss(ptrs): return carray_from_addr(ptrs[RP_SS], (MAX_PLY + 4,), numba_search_stack_entry_type)
@numba.njit(cache=True, inline='always')
def _ctx_undo(ptrs): return carray_from_addr(ptrs[RP_UNDO], (MAX_PLY + 4,), numba_undo_entry_type)
@numba.njit(cache=True, inline='always')
def _ctx_tt(ptrs): return carray_from_addr(ptrs[RP_TT], (ptrs[RP_TT_LEN],), numba_tt_entry_type)
@numba.njit(cache=True, inline='always')
def _ctx_ew(ptrs): return int_to_ptr(ptrs[RP_EW], np.int32)
@numba.njit(cache=True, inline='always')
def _ctx_tune(ptrs): return int_to_ptr(ptrs[RP_TUNE], np.int32)
@numba.njit(cache=True, inline='always')
def _fn_addr(ctx_ptr, slot): return int_to_ptr(_ptrs(ctx_ptr)[RP_FN_TABLE], np.int64)[slot]


def _coerce_u64(v): return v if type(v) is np.uint64 else np.uint64(int(v) & 0xFFFFFFFFFFFFFFFF)
def _coerce_f64(v): return v if type(v) is float else float(v)
def _coerce_i32(v): return v if type(v) is np.int32 else np.int32(((int(v) + 0x80000000) & 0xFFFFFFFF) - 0x80000000)
def _coerce_u8(v): return v if type(v) is np.uint8 else np.uint8(int(v) & 0xFF)


_SCALAR_ACCESSOR_GROUPS = (
    (_sc_get_u64, _sc_set_u64, _coerce_u64, ("nodes_searched",)),
    (_sc_get_f64, _sc_set_f64, _coerce_f64, ("end_time",)),
    (_sc_get_u8, _sc_set_u8, _coerce_u8, ("tt_generation",)),
    (_sc_get_i32, _sc_set_i32, _coerce_i32, ("game_history_count", "nmp_min_ply", "last_iteration_pv_len")),
)
_ARRAY_ACCESSOR_GROUPS = (
    (_sc_get_tt, ("transposition_table",)),
    (_sc_get_pawn_table, ("pawn_table",)),
    (_sc_get_material_table, ("material_table",)),
    (_sc_get_search_stack, ("search_stack",)),
    (_sc_get_undo_stack, ("undo_stack",)),
    (_sc_get_i8_2d, ("quiet_pieces_tried", "capture_aggressor_tried", "capture_victim_tried", "capture_tosq_tried")),
    (_sc_get_u16_1d, ("killer_moves", "last_iteration_pv")),
    (_sc_get_u16_2d, ("pv_table", "counter_moves", "moves_buffer", "quiet_moves_tried", "bad_captures", "capture_moves_tried")),
    (_sc_get_i16_1d, ("pawn_correction_history", "minor_correction_history", "non_pawn_correction_history_white", "non_pawn_correction_history_black", "zero_cont", "nnue_acc")),
    (_sc_get_i16_2d, ("low_ply_history", "nnue_dirty")),
    (_sc_get_i16_3d, ("pawn_history",)),
    (_sc_get_i16_4d, ("continuation_correction_history",)),
    (_sc_get_i16_5d, ("continuation_history",)),
    (_sc_get_i32_1d, ("eval_weights", "tune")),
    (_sc_get_i32_2d, ("history_table", "move_scores", "butterfly_history")),
    (_sc_get_i32_3d, ("capture_history",)),
    (_sc_get_u64_1d, ("nodes_searched_array", "game_history", "eval_scratch")),
    (_sc_get_u64_2d, ("node_state", "eval_cache")),
    (_sc_get_bool_1d, ("stop_flag",)),
    (_sc_get_raw_ptrs, ("raw_ptrs",)),
    (_sc_get_raw_ptrs_addr, ("raw_ptrs_addr",)),
    (_sc_get_u8_1d, ("pawn_dirty", "nnue_acc_valid")),
)


def _make_prop(getter, idx=None, setter=None, coercer=None):
    if idx is None:
        if setter is None: return property(lambda self, _g=getter: _g(self))
        return property(lambda self, _g=getter: _g(self), lambda self, v, _s=setter, _c=coercer: _s(self, _c(v)))
    idx_i32 = np.int32(idx)
    if setter is None: return property(lambda self, _g=getter, _i=idx_i32: _g(self, _i))
    return property(lambda self, _g=getter, _i=idx_i32: _g(self, _i), lambda self, v, _s=setter, _i=idx_i32, _c=coercer: _s(self, _i, _c(v)))


def _install_python_field_accessors():
    """Bind cached StructRef property accessors onto SearchContextProxy."""
    reg_scalars, reg_arrays = set(), set()
    for getter, setter, coercer, names in _SCALAR_ACCESSOR_GROUPS:
        use_idx = len(names) > 1
        for idx, name in enumerate(names):
            reg_scalars.add(name)
            setattr(SearchContextProxy, name, _make_prop(getter, idx if use_idx else None, setter, coercer))
    for getter, names in _ARRAY_ACCESSOR_GROUPS:
        use_idx = len(names) > 1
        for idx, name in enumerate(names):
            reg_arrays.add(name)
            setattr(SearchContextProxy, name, _make_prop(getter, idx if use_idx else None))
    if reg_scalars != _SCALAR_FIELDS or (reg_scalars | reg_arrays) != set(_SEARCH_CONTEXT_FIELD_NAMES):
        raise RuntimeError("SearchContext accessor mismatch")

    for _f in ("keys", "w_king_sq", "b_king_sq", "castling_rights", "mg", "eg", "w_shield_mg", "w_shield_eg", "b_shield_mg", "b_shield_eg", "w_passed", "b_passed", "w_attacks_span", "b_attacks_span"):
        setattr(SearchContextProxy, f"pawn_table_{_f}", property(lambda self, _f=_f: _sc_get_pawn_table(self)[_f]))
    for _attr, _ssf in (
        ("ply_path_stack", "ply_hash"), ("static_eval_stack", "static_eval"),
        ("reduction_stack", "reduction"), ("cutoff_cnt", "cutoff_cnt"),
        ("move_count_stack", "move_count"), ("mp_stage", "mp_stage"),
        ("mp_current_idx", "mp_current_idx"), ("mp_captures_end", "mp_captures_end"),
        ("mp_quiets_end", "mp_quiets_end"), ("mp_bad_captures_count", "mp_bad_captures_count"),
        ("mp_bad_captures_idx", "mp_bad_captures_idx"), ("move_stack", "move"),
        ("piece_stack", "piece"), ("captured_piece_stack", "captured_piece"),
        ("tt_hit_stack", "tt_hit"), ("move_is_capture_stack", "move_is_capture"),
        ("tt_pv_stack", "tt_pv"),
    ):
        setattr(SearchContextProxy, _attr, property(lambda self, _f=_ssf: _sc_get_search_stack(self)[_f]))


_install_python_field_accessors()


def _pad_1d(arr, target_len):
    if arr.shape[0] < target_len:
        out = np.zeros(target_len, dtype=arr.dtype)
        out[0:arr.shape[0]] = arr
        return out
    return np.ascontiguousarray(arr)


_CTX_NET_REFS = {}
_CTX_NET_LRU = OrderedDict()
_CTX_NET_LRU_MAX = 256


def _remember_ctx_net(ctx, net):
    """Pin net weights alive for the lifetime of ctx without leaking unbounded test contexts."""
    addr = int(ctx.raw_ptrs_addr)
    try:
        weakref.finalize(ctx, _CTX_NET_REFS.pop, addr, None)
        _CTX_NET_REFS[addr] = net
    except TypeError:
        _CTX_NET_LRU[addr] = net
        _CTX_NET_LRU.move_to_end(addr)
        while len(_CTX_NET_LRU) > _CTX_NET_LRU_MAX:
            _CTX_NET_LRU.popitem(last=False)


def get_context_network(ctx):
    """Return the Python NNUENetwork currently bound to ctx, if tracked."""
    addr = int(ctx.raw_ptrs_addr)
    net = _CTX_NET_REFS.get(addr)
    if net is None:
        net = _CTX_NET_LRU.get(addr)
    return net


_CTX_FINNY_REFS = {}


def _ensure_ctx_finny_buffers(ctx, net):
    """Ensure per-context private Finny cache & acc_slot arrays match net (initialized cleanly)."""
    addr = int(ctx.raw_ptrs_addr)
    raw_ptrs = ctx.raw_ptrs
    slots = int(getattr(net, "finny_slots_per_persp", 0)) if net is not None else 0
    hl = int(net.hidden_size) if net is not None else 0
    prev = _CTX_FINNY_REFS.get(addr)
    if prev is not None:
        f_acc, f_pcs, acc_slot, p_slots, p_hl, p_l0b_id = prev
    else:
        acc_slot = np.zeros((MAX_PLY + 4) * 2, dtype=np.uint8)
        f_acc = np.zeros(0, dtype=np.int16)
        f_pcs = np.zeros(0, dtype=np.uint64)
        p_slots, p_hl, p_l0b_id = 0, 0, None
    l0b_id = (int(net.l0b.ctypes.data), net.sha256) if net is not None else None
    if slots > 0 and hl > 0:
        need_len = 2 * slots * hl
        need_pcs = 2 * slots * 12
        if f_acc.size < need_len or p_hl != hl or p_slots != slots:
            f_acc = np.empty(need_len, dtype=np.int16)
            f_pcs = np.zeros(need_pcs, dtype=np.uint64)
            p_l0b_id = None
        if p_l0b_id != l0b_id:
            # Initialize every Finny slot to l0b matching empty board (0 bitboards).
            f_acc.reshape(2 * slots, hl)[:] = net.l0b
            f_pcs.fill(0)
        p_slots, p_hl, p_l0b_id = slots, hl, l0b_id
    else:
        p_slots, p_hl, p_l0b_id = 0, 0, None
    _CTX_FINNY_REFS[addr] = (f_acc, f_pcs, acc_slot, p_slots, p_hl, p_l0b_id)
    raw_ptrs[RP_NNUE_FINNY_ACC] = np.int64(f_acc.ctypes.data) if f_acc.size else np.int64(0)
    raw_ptrs[RP_NNUE_FINNY_PCS] = np.int64(f_pcs.ctypes.data) if f_pcs.size else np.int64(0)
    raw_ptrs[RP_NNUE_ACC_SLOT] = np.int64(acc_slot.ctypes.data)
    raw_ptrs[RP_NNUE_FINNY_SLOTS] = np.int64(slots)
    acc_slot.fill(0)


def _reset_ctx_finny_slots(ctx):
    """Reset acc_slot aliasing array on search/context reset (Finny stays valid across searches!)."""
    entry = _CTX_FINNY_REFS.get(int(ctx.raw_ptrs_addr))
    if entry is not None:
        entry[2].fill(0)


_CTX_CUSTOM_TUNE = {}


def mark_context_custom_tune(ctx, custom: bool = True):
    """Record whether ctx.tune has been customized and should ignore eval-mode auto-switching."""
    _CTX_CUSTOM_TUNE[int(ctx.raw_ptrs_addr)] = bool(custom)
    return ctx


def is_context_custom_tune(ctx) -> bool:
    """Return True if ctx.tune was explicitly overridden via SearchTune/runtime_apply."""
    return bool(_CTX_CUSTOM_TUNE.get(int(ctx.raw_ptrs_addr), False))


def set_context_search_tune(ctx, tune_arr, custom: bool = True):
    """Copy a 50-slot search tune vector into ctx.tune and mark custom state."""
    arr = np.asarray(tune_arr, dtype=np.int32)
    if arr.shape != ctx.tune.shape:
        raise ValueError(f"Expected search tune shape {ctx.tune.shape}, got {arr.shape}")
    ctx.tune[:] = arr
    _CTX_CUSTOM_TUNE[int(ctx.raw_ptrs_addr)] = bool(custom)
    return ctx


def reset_context_search_tune(ctx):
    """Clear custom tune flag and restore default HCE/NNUE search tune matching RP_NNUE_ACTIVE."""
    _CTX_CUSTOM_TUNE[int(ctx.raw_ptrs_addr)] = False
    use_nnue = bool(int(ctx.raw_ptrs[RP_NNUE_ACTIVE]))
    ctx.tune[:] = default_search_tune_array(use_nnue=use_nnue)
    return ctx


def _sync_context_default_search_tune(ctx, use_nnue: bool):
    """Auto-switch ctx.tune to HCE/NNUE defaults when not overridden by custom tuning."""
    if not _CTX_CUSTOM_TUNE.get(int(ctx.raw_ptrs_addr), False):
        ctx.tune[:] = default_search_tune_array(use_nnue=bool(use_nnue))


def bind_network_to_context(ctx, net, use_simd=True, enable=True):
    """Bind an NNUENetwork's contiguous weight buffers and derived LUTs into ctx.raw_ptrs in-place."""
    if net.hidden_size > MAX_NNUE_HL or (net.hidden_size % 16) != 0:
        raise ValueError(f"Unsupported hidden_size={net.hidden_size} (must be multiple of 16 and <= {MAX_NNUE_HL})")
    from chess_engine.nnue.nnue_simd import detect_nnue_isa
    raw_ptrs = ctx.raw_ptrs
    raw_ptrs[RP_NNUE_L0W] = np.int64(net.l0w.ctypes.data)
    raw_ptrs[RP_NNUE_L0B] = np.int64(net.l0b.ctypes.data)
    raw_ptrs[RP_NNUE_L1W] = np.int64(net.l1w.ctypes.data)
    raw_ptrs[RP_NNUE_L1B] = np.int64(net.l1b.ctypes.data)
    raw_ptrs[RP_NNUE_KBMAP] = np.int64(net.kb_map64.ctypes.data)
    raw_ptrs[RP_NNUE_L0W_WK] = np.int64(net.l0w_wk.ctypes.data)
    raw_ptrs[RP_NNUE_L0W_BK] = np.int64(net.l0w_bk.ctypes.data)
    raw_ptrs[RP_NNUE_XOR_WK] = np.int64(net.xor_wk.ctypes.data)
    raw_ptrs[RP_NNUE_XOR_BK] = np.int64(net.xor_bk.ctypes.data)
    raw_ptrs[RP_NNUE_KBHM] = np.int64(net.kb_hm_map64.ctypes.data)
    raw_ptrs[RP_NNUE_OB_LUT] = np.int64(net.out_bucket_lut.ctypes.data)
    raw_ptrs[RP_NNUE_DIV_QA_M] = np.int64(np.uint64(net.div_qa_m).view(np.int64))
    raw_ptrs[RP_NNUE_DIV_QA_S] = np.int64(net.div_qa_s)
    raw_ptrs[RP_NNUE_DIV_QAB_M] = np.int64(np.uint64(net.div_qab_m).view(np.int64))
    raw_ptrs[RP_NNUE_DIV_QAB_S] = np.int64(net.div_qab_s)
    raw_ptrs[RP_NNUE_HL] = np.int64(net.hidden_size)
    raw_ptrs[RP_NNUE_OB] = np.int64(net.output_buckets)
    raw_ptrs[RP_NNUE_KB] = np.int64(net.input_buckets)
    isa_tier = detect_nnue_isa() if use_simd else NNUE_ISA_SCALAR
    flags = int(net.flags) & NNUE_RFLAG_HM
    if use_simd:
        flags |= NNUE_RFLAG_SIMD
        flags |= (isa_tier & 0x7) << NNUE_RFLAG_ISA_SHIFT
    if net.l1w_fits_madd16:
        flags |= NNUE_RFLAG_MADD16
    if net.is_standard_quant:
        flags |= NNUE_RFLAG_STD_QUANT
    if net.needs_king_refresh:
        flags |= NNUE_RFLAG_KING_REFRESH
    raw_ptrs[RP_NNUE_FLAGS] = np.int64(flags)
    raw_ptrs[RP_NNUE_QA] = np.int64(net.qa)
    raw_ptrs[RP_NNUE_QB] = np.int64(net.qb)
    raw_ptrs[RP_NNUE_SCALE] = np.int64(net.scale)
    raw_ptrs[RP_NNUE_ACTIVE] = np.int64(1 if enable else 0)
    _sync_context_default_search_tune(ctx, bool(enable))
    ctx.nnue_acc_valid.fill(0)
    ctx.nnue_dirty.fill(0)
    _ensure_ctx_finny_buffers(ctx, net)
    _remember_ctx_net(ctx, net)
    return ctx


def set_context_use_nnue(ctx, enable: bool):
    """Toggle NNUE evaluation on ctx without reallocating buffers."""
    if enable and int(ctx.raw_ptrs[RP_NNUE_L0W]) == 0:
        raise ValueError("Cannot enable NNUE on a SearchContext with no network bound")
    ctx.raw_ptrs[RP_NNUE_ACTIVE] = np.int64(1 if enable else 0)
    _sync_context_default_search_tune(ctx, bool(enable))
    ctx.nnue_acc_valid.fill(0)
    ctx.nnue_dirty.fill(0)
    _reset_ctx_finny_slots(ctx)
    return ctx


def SearchContext(transposition_table, killer_moves, pv_table, history_table, butterfly_history, continuation_history, capture_history, pawn_history, pawn_correction_history, minor_correction_history, non_pawn_correction_history_white, non_pawn_correction_history_black, continuation_correction_history=None, stop_flag=None, pawn_dirty=None, pawn_bg=None, net=None, use_simd=True):
    """Allocate C-contiguous buffers and construct a SearchContext StructRef."""
    pawn_correction_history = _pad_1d(pawn_correction_history, CORRECTION_COLOR_SIZE)
    minor_correction_history = _pad_1d(minor_correction_history, CORRECTION_COLOR_SIZE)
    if continuation_correction_history is None:
        continuation_correction_history = np.zeros((12, 64, 12, 64), dtype=np.int16)
    stop_flag = np.array([False], dtype=np.bool_) if stop_flag is None else np.ascontiguousarray(stop_flag)

    search_stack = np.zeros(MAX_PLY + 4, dtype=search_stack_entry_dtype)
    search_stack['piece'].fill(-1)
    search_stack['captured_piece'].fill(-1)

    pawn_table = np.zeros(262144, dtype=pawn_table_entry_dtype)
    pawn_table['keys'].fill(np.uint64(0xFFFFFFFFFFFFFFFF))
    pawn_table['w_king_sq'].fill(-1)
    pawn_table['b_king_sq'].fill(-1)
    material_table = np.zeros(MATERIAL_TABLE_SIZE, dtype=material_table_entry_dtype)
    material_table['key'].fill(np.uint64(0xFFFFFFFFFFFFFFFF))

    try:
        from chess_engine.classical_old import constants as _classical_constants
        from tune_eval_match.eval_weights import default_eval_weights
        eval_weights = np.ascontiguousarray(default_eval_weights(_classical_constants), dtype=np.int32)
    except Exception as exc:
        raise RuntimeError("SearchContext requires tune_eval_match.eval_weights.default_eval_weights()") from exc
    if eval_weights.shape[0] < 128:
        raise RuntimeError(f"eval_weights table too short ({eval_weights.shape[0]} < 128)")

    nodes_searched_array = np.zeros(2, dtype=np.uint64)
    tt_c = np.ascontiguousarray(transposition_table)
    km_c = np.ascontiguousarray(killer_moves)
    pv_c = np.ascontiguousarray(pv_table)
    hi_c = np.ascontiguousarray(history_table)
    gh_c = np.zeros(1024, dtype=np.uint64)
    cm_c = np.zeros((12, 64), dtype=np.uint16)
    un_c = np.zeros(MAX_PLY + 4, dtype=undo_entry_dtype)
    ms_c = np.zeros((MAX_PLY, 256), dtype=np.int32)
    mb_c = np.zeros((MAX_PLY, 256), dtype=np.uint16)
    qm_c = np.zeros((MAX_PLY, 64), dtype=np.uint16)
    qp_c = np.zeros((MAX_PLY, 64), dtype=np.int8)
    bc_c = np.zeros((MAX_PLY, 256), dtype=np.uint16)
    ch_c = np.ascontiguousarray(continuation_history)
    lph_c = np.zeros((LOW_PLY_HISTORY_SIZE, LOW_PLY_HISTORY_MOVE_SLOTS), dtype=np.int16)
    ph_c = np.ascontiguousarray(pawn_history)
    npw_c = np.ascontiguousarray(non_pawn_correction_history_white)
    npb_c = np.ascontiguousarray(non_pawn_correction_history_black)
    cch_c = np.ascontiguousarray(continuation_correction_history)
    bf_c = np.ascontiguousarray(butterfly_history)
    caph_c = np.ascontiguousarray(capture_history)
    cmt_c = np.zeros((MAX_PLY, 64), dtype=np.uint16)
    cat_c = np.zeros((MAX_PLY, 64), dtype=np.int8)
    cvt_c = np.zeros((MAX_PLY, 64), dtype=np.int8)
    ctt_c = np.zeros((MAX_PLY, 64), dtype=np.int8)
    lipv_c = np.zeros(MAX_PLY, dtype=np.uint16)
    zero_cont = np.zeros(12 * 64, dtype=np.int16)
    eval_scratch = np.zeros(208, dtype=np.uint64)
    node_state = np.zeros((MAX_PLY + 4, 32), dtype=np.uint64)
    eval_cache = np.zeros((EVAL_CACHE_SIZE, 4), dtype=np.uint64)
    nnue_acc = np.zeros(NNUE_ACC_LEN, dtype=np.int16)
    nnue_acc_valid = np.zeros(MAX_PLY + 4, dtype=np.uint8)
    nnue_dirty = np.zeros((MAX_PLY + 4, 8), dtype=np.int16)
    if pawn_dirty is not None:
        pd_c = np.ascontiguousarray(pawn_dirty)
        bg_init = np.int64(-1238 if pawn_bg is None else int(pawn_bg))
    elif ph_c.size > 0 and int(ph_c.flat[0]) == -32768:
        pd_c = np.zeros(ph_c.shape[0], dtype=np.uint8)
        bg_init = np.int64(-1238)
    else:
        pd_c = np.ones(ph_c.shape[0], dtype=np.uint8)
        bg_init = np.int64(-1238 if (ph_c.size > 0 and int(ph_c.flat[0]) == -1238) else 0)
    tune_c = np.ascontiguousarray(default_search_tune_array(), dtype=np.int32)
    raw_ptrs = np.array([
        tt_c.ctypes.data, len(tt_c), len(tt_c) - 1, km_c.ctypes.data, pv_c.ctypes.data, hi_c.ctypes.data,
        nodes_searched_array.ctypes.data, stop_flag.ctypes.data, gh_c.ctypes.data, cm_c.ctypes.data,
        search_stack.ctypes.data, un_c.ctypes.data, ms_c.ctypes.data, mb_c.ctypes.data, qm_c.ctypes.data,
        qp_c.ctypes.data, bc_c.ctypes.data, ch_c.ctypes.data, lph_c.ctypes.data, ph_c.ctypes.data,
        pawn_correction_history.ctypes.data, minor_correction_history.ctypes.data, npw_c.ctypes.data, npb_c.ctypes.data,
        cch_c.ctypes.data, bf_c.ctypes.data, caph_c.ctypes.data, cmt_c.ctypes.data, cat_c.ctypes.data,
        cvt_c.ctypes.data, ctt_c.ctypes.data, lipv_c.ctypes.data, pawn_table.ctypes.data,
        material_table.ctypes.data, eval_weights.ctypes.data, 0, 0, 0, 0, 0, len(eval_weights), zero_cont.ctypes.data,
        _GLOBAL_FN_PTRS.ctypes.data, eval_scratch.ctypes.data, node_state.ctypes.data, eval_cache.ctypes.data, pd_c.ctypes.data, bg_init,
        tune_c.ctypes.data,
        0, 0, 0, 0, 0,
        nnue_acc.ctypes.data, nnue_acc_valid.ctypes.data, nnue_dirty.ctypes.data,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ], dtype=np.int64)
    ctx = SearchContextProxy(
        tt_c, km_c, pv_c, hi_c, np.uint64(0), nodes_searched_array, 0.0, stop_flag, gh_c, np.int32(0), np.uint8(0),
        cm_c, search_stack, un_c, ms_c, mb_c, qm_c, qp_c, bc_c, ch_c, lph_c, ph_c, pawn_correction_history,
        minor_correction_history, npw_c, npb_c, cch_c, bf_c, caph_c, cmt_c, cat_c, cvt_c, ctt_c, np.int32(0),
        lipv_c, np.int32(0), pawn_table, material_table, eval_weights, raw_ptrs, np.int64(raw_ptrs.ctypes.data),
        zero_cont, eval_scratch, node_state, eval_cache, pd_c, tune_c,
        nnue_acc, nnue_acc_valid, nnue_dirty,
    )
    _CTX_CUSTOM_TUNE[int(ctx.raw_ptrs_addr)] = False
    if net is not None:
        bind_network_to_context(ctx, net, use_simd=use_simd, enable=True)
    else:
        _ensure_ctx_finny_buffers(ctx, None)
    return ctx


def create_smp_helper_context(main_context):
    """Create a thread-private SearchContext sharing TT, stop_flag, SharedHistories, and read-only NNUE weights."""
    def _alias(arr): return np.frombuffer(arr.data, dtype=arr.dtype).reshape(arr.shape)
    bound_net = get_context_network(main_context)
    main_use_simd = bool(int(main_context.raw_ptrs[RP_NNUE_FLAGS]) & 2)
    helper_ctx = SearchContext(
        np.frombuffer(main_context.transposition_table.data, dtype=tt_entry_dtype),
        np.zeros(MAX_PLY * 2, dtype=np.uint16), np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
        np.zeros((12, 64), dtype=np.int32), np.zeros((64, 64), dtype=np.int32),
        _alias(main_context.continuation_history), np.zeros((12, 64, 6), dtype=np.int32),
        _alias(main_context.pawn_history), _alias(main_context.pawn_correction_history),
        _alias(main_context.minor_correction_history),
        _alias(main_context.non_pawn_correction_history_white),
        _alias(main_context.non_pawn_correction_history_black),
        np.zeros((12, 64, 12, 64), dtype=np.int16),
        stop_flag=np.frombuffer(main_context.stop_flag.data, dtype=np.bool_),
        pawn_dirty=_alias(main_context.pawn_dirty),
        pawn_bg=int(main_context.raw_ptrs[RP_PAWN_BG]),
        net=bound_net,
        use_simd=main_use_simd,
    )
    helper_ctx.eval_weights[:] = main_context.eval_weights[:]
    helper_ctx.tune[:] = main_context.tune[:]
    _CTX_CUSTOM_TUNE[int(helper_ctx.raw_ptrs_addr)] = is_context_custom_tune(main_context)
    for slot in (
        RP_NNUE_L0W, RP_NNUE_L0B, RP_NNUE_L1W, RP_NNUE_L1B, RP_NNUE_KBMAP,
        RP_NNUE_HL, RP_NNUE_OB, RP_NNUE_KB, RP_NNUE_FLAGS, RP_NNUE_QA, RP_NNUE_QB, RP_NNUE_SCALE, RP_NNUE_ACTIVE,
        RP_NNUE_L0W_WK, RP_NNUE_L0W_BK, RP_NNUE_XOR_WK, RP_NNUE_XOR_BK, RP_NNUE_KBHM, RP_NNUE_OB_LUT,
        RP_NNUE_DIV_QA_M, RP_NNUE_DIV_QA_S, RP_NNUE_DIV_QAB_M, RP_NNUE_DIV_QAB_S,
    ):
        helper_ctx.raw_ptrs[slot] = main_context.raw_ptrs[slot]
    return helper_ctx


def reset_search_context(ctx, reset_shared=True):
    """Reset per-game/thread histories, stacks, NNUE dirty flags, and hash tables on ctx (ucinewgame)."""
    for arr in (ctx.killer_moves, ctx.pv_table, ctx.history_table, ctx.butterfly_history, ctx.capture_history, ctx.continuation_correction_history, ctx.counter_moves, ctx.low_ply_history, ctx.last_iteration_pv, ctx.nodes_searched_array, ctx.game_history, ctx.eval_scratch, ctx.node_state, ctx.eval_cache, ctx.nnue_acc_valid, ctx.nnue_dirty):
        arr.fill(0)
    _reset_ctx_finny_slots(ctx)
    if reset_shared:
        for arr in (ctx.continuation_history, ctx.pawn_correction_history, ctx.minor_correction_history, ctx.non_pawn_correction_history_white, ctx.non_pawn_correction_history_black):
            arr.fill(0)
        ctx.pawn_history.fill(-1238)
        ctx.pawn_dirty.fill(0)
        ctx.raw_ptrs[RP_PAWN_BG] = np.int64(-1238)
    ss = ctx.search_stack
    ss.view(np.uint8).fill(0)
    ss['piece'].fill(-1)
    ss['captured_piece'].fill(-1)
    ctx.last_iteration_pv_len = np.int32(0)
    ctx.nodes_searched = np.uint64(0)
    ctx.game_history_count = np.int32(0)
    ctx.tt_generation = np.uint8(0)
    ctx.nmp_min_ply = np.int32(0)
    ctx.pawn_table_keys.fill(np.uint64(0xFFFFFFFFFFFFFFFF))
    ctx.pawn_table_w_king_sq.fill(-1)
    ctx.pawn_table_b_king_sq.fill(-1)
    ctx.material_table['key'].fill(np.uint64(0xFFFFFFFFFFFFFFFF))
    ctx.stop_flag[0] = False
    search_mod = sys.modules.get(__package__ + ".search")
    if search_mod is not None and hasattr(search_mod, "_reset_cached_helper_contexts"):
        search_mod._reset_cached_helper_contexts(ctx)


def create_default_search_context(tt_mb: int = 1, net=None, use_simd: bool = True):
    """Allocate default buffers and build a SearchContext for tests/eval."""
    from chess_engine.classical_old.transposition_table import create_transposition_table
    return SearchContext(
        create_transposition_table(tt_mb),
        np.zeros(MAX_PLY * 2, dtype=np.uint16), np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
        np.zeros((12, 64), dtype=np.int32), np.zeros((64, 64), dtype=np.int32),
        np.zeros((1, 12, 64, 12, 64), dtype=np.int16), np.zeros((12, 64, 6), dtype=np.int32),
        np.full((512, 12, 64), -1238, dtype=np.int16),
        np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16), np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16), np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        net=net,
        use_simd=use_simd,
    )
