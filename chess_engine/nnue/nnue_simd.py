"""Runtime CPUID-dispatched llvmlite.ir SIMD kernels (AVX-512VNNI/AVX-512/AVX-VNNI/AVX2/Portable) and scalar reference."""

import os

from llvmlite import binding as _llvm_binding
from llvmlite import ir as _ir
import numba
import numpy as np
from numba import types
from numba.extending import intrinsic

from chess_engine.classical.engine_types import (
    NNUE_ISA_AVX2,
    NNUE_ISA_AVX512,
    NNUE_ISA_AVX512VNNI,
    NNUE_ISA_AVXVNNI,
    NNUE_ISA_SCALAR,
)
from chess_engine.classical.transposition_table import int_to_ptr


def detect_nnue_isa() -> int:
    """Detect the highest supported x86-64 SIMD tier (honors optional CHESS_NNUE_FORCE_ISA)."""
    forced = os.environ.get("CHESS_NNUE_FORCE_ISA", "").strip().lower()
    if forced:
        mapping = {
            "scalar": NNUE_ISA_SCALAR,
            "portable": NNUE_ISA_SCALAR,
            "avx2": NNUE_ISA_AVX2,
            "avx_vnni": NNUE_ISA_AVXVNNI,
            "avx-vnni": NNUE_ISA_AVXVNNI,
            "vnni": NNUE_ISA_AVXVNNI,
            "avx512": NNUE_ISA_AVX512,
            "avx512bw": NNUE_ISA_AVX512,
            "avx512vnni": NNUE_ISA_AVX512VNNI,
            "avx512_vnni": NNUE_ISA_AVX512VNNI,
        }
        if forced in mapping:
            return mapping[forced]
    try:
        feats = _llvm_binding.get_host_cpu_features()
    except Exception:
        return NNUE_ISA_SCALAR
    if (
        feats.get("avx512f")
        and feats.get("avx512bw")
        and feats.get("avx512vl")
        and feats.get("avx512vnni")
    ):
        return NNUE_ISA_AVX512VNNI
    if feats.get("avx512f") and feats.get("avx512bw") and feats.get("avx512vl"):
        return NNUE_ISA_AVX512
    if feats.get("avx2") and feats.get("avx_vnni"):
        return NNUE_ISA_AVXVNNI
    if feats.get("avx2"):
        return NNUE_ISA_AVX2
    return NNUE_ISA_SCALAR


def isa_name(tier: int) -> str:
    return {
        NNUE_ISA_SCALAR: "portable",
        NNUE_ISA_AVX2: "AVX2",
        NNUE_ISA_AVXVNNI: "AVX-VNNI",
        NNUE_ISA_AVX512: "AVX-512",
        NNUE_ISA_AVX512VNNI: "AVX-512VNNI",
    }.get(int(tier), "portable")


# ---------------------------------------------------------------------------
# LLVM IR helpers
# ---------------------------------------------------------------------------

def _as_i64(builder, val, numba_ty):
    i64 = _ir.IntType(64)
    if val.type == i64:
        return val
    unlit = types.unliteral(numba_ty)
    is_signed = getattr(unlit, "signed", True)
    if val.type.width < 64:
        return builder.sext(val, i64) if is_signed else builder.zext(val, i64)
    return builder.trunc(val, i64)


def _as_i16(builder, val, numba_ty):
    i16 = _ir.IntType(16)
    if val.type == i16:
        return val
    if val.type.width < 16:
        unlit = types.unliteral(numba_ty)
        return builder.sext(val, i16) if getattr(unlit, "signed", True) else builder.zext(val, i16)
    return builder.trunc(val, i16)


def _load_v_i16(builder, base_i16_ptr, idx_i64, vec_ty, align=2):
    elem_ptr = builder.gep(base_i16_ptr, [idx_i64], inbounds=True)
    return builder.load(builder.bitcast(elem_ptr, vec_ty.as_pointer()), align=align)


def _load_v_i16_c(builder, base_i16_ptr, idx_int, vec_ty, align=2):
    if idx_int == 0:
        return builder.load(builder.bitcast(base_i16_ptr, vec_ty.as_pointer()), align=align)
    elem_ptr = builder.gep(base_i16_ptr, [_ir.Constant(_ir.IntType(64), idx_int)], inbounds=True)
    return builder.load(builder.bitcast(elem_ptr, vec_ty.as_pointer()), align=align)


def _store_v_i16(builder, val, base_i16_ptr, idx_i64, vec_ty, align=2):
    elem_ptr = builder.gep(base_i16_ptr, [idx_i64], inbounds=True)
    builder.store(val, builder.bitcast(elem_ptr, vec_ty.as_pointer()), align=align)


def _store_v_i16_c(builder, val, base_i16_ptr, idx_int, vec_ty, align=2):
    if idx_int == 0:
        builder.store(val, builder.bitcast(base_i16_ptr, vec_ty.as_pointer()), align=align)
        return
    elem_ptr = builder.gep(base_i16_ptr, [_ir.Constant(_ir.IntType(64), idx_int)], inbounds=True)
    builder.store(val, builder.bitcast(elem_ptr, vec_ty.as_pointer()), align=align)


def _splat_i16(builder, val_i16, lanes):
    i32 = _ir.IntType(32)
    vec_ty = _ir.VectorType(_ir.IntType(16), lanes)
    undef = _ir.Constant(vec_ty, _ir.Undefined)
    ins = builder.insert_element(undef, val_i16, _ir.Constant(i32, 0))
    return builder.shuffle_vector(ins, undef, _ir.Constant(_ir.VectorType(i32, lanes), [0] * lanes))


def _decl_intrinsic(mod, name, ret_ty, arg_tys):
    fn = mod.globals.get(name)
    if fn is None:
        fn = _ir.Function(mod, _ir.FunctionType(ret_ty, arg_tys), name=name)
    return fn


def _build_vec_acc_loop(builder, hl_val, step, emit_body):
    i64 = _ir.IntType(64)
    step_c = _ir.Constant(i64, step)
    zero_c = _ir.Constant(i64, 0)
    pre_bb = builder.block
    cond_bb = builder.append_basic_block("nnue_acc_cond")
    body_bb = builder.append_basic_block("nnue_acc_body")
    exit_bb = builder.append_basic_block("nnue_acc_exit")
    builder.branch(cond_bb)

    builder.position_at_end(cond_bb)
    i_phi = builder.phi(i64, name="i")
    i_phi.add_incoming(zero_c, pre_bb)
    builder.cbranch(builder.icmp_signed("<", i_phi, hl_val), body_bb, exit_bb)

    builder.position_at_end(body_bb)
    emit_body(builder, i_phi)
    i_next = builder.add(i_phi, step_c)
    i_phi.add_incoming(i_next, builder.block)
    builder.branch(cond_bb)

    builder.position_at_end(exit_bb)


def _clamp_generic_vec(builder, a, zero_v, qa_v, lanes):
    i16 = _ir.IntType(16)
    vec_ty = _ir.VectorType(i16, lanes)
    smax = _decl_intrinsic(builder.module, f"llvm.smax.v{lanes}i16", vec_ty, [vec_ty, vec_ty])
    smin = _decl_intrinsic(builder.module, f"llvm.smin.v{lanes}i16", vec_ty, [vec_ty, vec_ty])
    return builder.call(smin, [builder.call(smax, [a, zero_v]), qa_v])


def _make_unpack_masks(n_bytes):
    # Interleave each 128-bit lane's low/high 8 bytes with zero vector element at index n_bytes.
    lo_mask = []
    hi_mask = []
    for base in range(0, n_bytes, 16):
        for k in range(8):
            lo_mask.append(base + k)
            lo_mask.append(n_bytes)
            hi_mask.append(base + 8 + k)
            hi_mask.append(n_bytes)
    i32 = _ir.IntType(32)
    return (
        _ir.Constant(_ir.VectorType(i32, n_bytes), lo_mask),
        _ir.Constant(_ir.VectorType(i32, n_bytes), hi_mask),
    )


_MASK_LO_32, _MASK_HI_32 = _make_unpack_masks(32)
_MASK_LO_64, _MASK_HI_64 = _make_unpack_masks(64)


def _clamp_pair_255_avx512(builder, a0, a1):
    i8, i16 = _ir.IntType(8), _ir.IntType(16)
    v32i16 = _ir.VectorType(i16, 32)
    v64i8 = _ir.VectorType(i8, 64)
    zero_b = _ir.Constant(v64i8, [0] * 64)
    pack = _decl_intrinsic(builder.module, "llvm.x86.avx512.packuswb.512", v64i8, [v32i16, v32i16])
    p = builder.call(pack, [a0, a1])
    c0 = builder.bitcast(builder.shuffle_vector(p, zero_b, _MASK_LO_64), v32i16)
    c1 = builder.bitcast(builder.shuffle_vector(p, zero_b, _MASK_HI_64), v32i16)
    return c0, c1


def _clamp_pair_255_avx2(builder, a0, a1):
    i8, i16 = _ir.IntType(8), _ir.IntType(16)
    v16i16 = _ir.VectorType(i16, 16)
    v32i8 = _ir.VectorType(i8, 32)
    zero_b = _ir.Constant(v32i8, [0] * 32)
    pack = _decl_intrinsic(builder.module, "llvm.x86.avx2.packuswb", v32i8, [v16i16, v16i16])
    p = builder.call(pack, [a0, a1])
    c0 = builder.bitcast(builder.shuffle_vector(p, zero_b, _MASK_LO_32), v16i16)
    c1 = builder.bitcast(builder.shuffle_vector(p, zero_b, _MASK_HI_32), v16i16)
    return c0, c1


def _madd_acc_avx512(builder, acc, c, w, use_vnni):
    i16, i32 = _ir.IntType(16), _ir.IntType(32)
    v32i16 = _ir.VectorType(i16, 32)
    v16i32 = _ir.VectorType(i32, 16)
    cw = builder.mul(c, w)
    if use_vnni:
        fn = _decl_intrinsic(builder.module, "llvm.x86.avx512.vpdpwssd.512", v16i32, [v16i32, v32i16, v32i16])
        return builder.call(fn, [acc, cw, c])
    fn = _decl_intrinsic(builder.module, "llvm.x86.avx512.pmaddw.d.512", v16i32, [v32i16, v32i16])
    return builder.add(acc, builder.call(fn, [cw, c]))


def _madd_acc_avx2(builder, acc, c, w, use_vnni):
    i16, i32 = _ir.IntType(16), _ir.IntType(32)
    v16i16 = _ir.VectorType(i16, 16)
    v8i32 = _ir.VectorType(i32, 8)
    cw = builder.mul(c, w)
    if use_vnni:
        fn = _decl_intrinsic(builder.module, "llvm.x86.avx512.vpdpwssd.256", v8i32, [v8i32, v16i16, v16i16])
        return builder.call(fn, [acc, cw, c])
    fn = _decl_intrinsic(builder.module, "llvm.x86.avx2.pmadd.wd", v8i32, [v16i16, v16i16])
    return builder.add(acc, builder.call(fn, [cw, c]))


def _hsum_v_i32_to_i64(builder, vec, lanes):
    i64 = _ir.IntType(64)
    v_i64 = _ir.VectorType(i64, lanes)
    ext = builder.sext(vec, v_i64)
    half = lanes // 2
    cur = ext
    while half >= 1:
        v_half = _ir.VectorType(i64, half)
        lo_m = _ir.Constant(_ir.VectorType(_ir.IntType(32), half), list(range(half)))
        hi_m = _ir.Constant(_ir.VectorType(_ir.IntType(32), half), list(range(half, half * 2)))
        lo = builder.shuffle_vector(cur, _ir.Constant(cur.type, _ir.Undefined), lo_m)
        hi = builder.shuffle_vector(cur, _ir.Constant(cur.type, _ir.Undefined), hi_m)
        if half == 1:
            return builder.add(
                builder.extract_element(lo, _ir.Constant(_ir.IntType(32), 0)),
                builder.extract_element(hi, _ir.Constant(_ir.IntType(32), 0)),
            )
        cur = builder.add(lo, hi)
        half //= 2
    return builder.extract_element(cur, _ir.Constant(_ir.IntType(32), 0))


# ---------------------------------------------------------------------------
# Fast exact truncating-toward-0 signed 64-bit multiplier/divider (0 idiv!)
# ---------------------------------------------------------------------------

@intrinsic
def _mulhi_u64(typingctx, a_t, b_t):
    """Return high 64 bits of unsigned 64x64 -> 128-bit multiplication (single mulq)."""
    sig = types.uint64(types.uint64, types.uint64)

    def codegen(context, builder, sig, args):
        i64, i128 = _ir.IntType(64), _ir.IntType(128)
        a = builder.zext(args[0], i128)
        b = builder.zext(args[1], i128)
        prod = builder.mul(a, b)
        return builder.trunc(builder.lshr(prod, _ir.Constant(i128, 64)), i64)

    return sig, codegen


def make_fast_div_params(d: int) -> tuple[int, int]:
    """Compute exact unsigned magic (mult, shift) for signed trunc-toward-0 division by d in [2, 2^31-1]."""
    d_i = int(d)
    if d_i < 2 or d_i > 2147483647:
        return 0, -1
    l = (d_i - 1).bit_length()
    mult = ((1 << (63 + l)) + d_i - 1) // d_i
    return int(mult), int(l - 1)


@numba.njit(cache=True, inline="always")
def fast_trunc_div_i64(n, mult, shift):
    """Exact signed trunc-toward-0 division using precomputed magic (mult, shift)."""
    n_i = np.int64(n)
    s = np.uint64(0xFFFFFFFFFFFFFFFF) if n_i < np.int64(0) else np.uint64(0)
    u = (np.uint64(n_i) ^ s) - s
    q = _mulhi_u64(u, np.uint64(mult)) >> np.uint64(shift)
    return np.int64((q ^ s) - s)


# ---------------------------------------------------------------------------
# Portable <16 x i16> / <8 x i32> intrinsics (preserved for Stage 1 / fallback)
# ---------------------------------------------------------------------------

@intrinsic
def _simd_copy_i16(typingctx, dst_t, src_t, hl_t):
    sig = types.void(types.int64, types.int64, types.int64)

    def codegen(context, builder, sig, args):
        i16 = _ir.IntType(16)
        v16 = _ir.VectorType(i16, 16)
        dst = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
        src = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
        hl = _as_i64(builder, args[2], sig.args[2])

        def body(b, i):
            _store_v_i16(b, _load_v_i16(b, src, i, v16), dst, i, v16)

        _build_vec_acc_loop(builder, hl, 16, body)
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def _simd_add_i16(typingctx, dst_t, row_t, hl_t):
    sig = types.void(types.int64, types.int64, types.int64)

    def codegen(context, builder, sig, args):
        i16 = _ir.IntType(16)
        v16 = _ir.VectorType(i16, 16)
        dst = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
        row = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
        hl = _as_i64(builder, args[2], sig.args[2])

        def body(b, i):
            _store_v_i16(b, b.add(_load_v_i16(b, dst, i, v16), _load_v_i16(b, row, i, v16)), dst, i, v16)

        _build_vec_acc_loop(builder, hl, 16, body)
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def _simd_sub1_add1_i16(typingctx, dst_t, src_t, r0_t, a0_t, hl_t):
    sig = types.void(types.int64, types.int64, types.int64, types.int64, types.int64)

    def codegen(context, builder, sig, args):
        i16 = _ir.IntType(16)
        v16 = _ir.VectorType(i16, 16)
        dst = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
        src = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
        r0 = builder.inttoptr(_as_i64(builder, args[2], sig.args[2]), i16.as_pointer())
        a0 = builder.inttoptr(_as_i64(builder, args[3], sig.args[3]), i16.as_pointer())
        hl = _as_i64(builder, args[4], sig.args[4])

        def body(b, i):
            v = b.add(b.sub(_load_v_i16(b, src, i, v16), _load_v_i16(b, r0, i, v16)), _load_v_i16(b, a0, i, v16))
            _store_v_i16(b, v, dst, i, v16)

        _build_vec_acc_loop(builder, hl, 16, body)
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def _simd_sub2_add1_i16(typingctx, dst_t, src_t, r0_t, r1_t, a0_t, hl_t):
    sig = types.void(types.int64, types.int64, types.int64, types.int64, types.int64, types.int64)

    def codegen(context, builder, sig, args):
        i16 = _ir.IntType(16)
        v16 = _ir.VectorType(i16, 16)
        dst = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
        src = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
        r0 = builder.inttoptr(_as_i64(builder, args[2], sig.args[2]), i16.as_pointer())
        r1 = builder.inttoptr(_as_i64(builder, args[3], sig.args[3]), i16.as_pointer())
        a0 = builder.inttoptr(_as_i64(builder, args[4], sig.args[4]), i16.as_pointer())
        hl = _as_i64(builder, args[5], sig.args[5])

        def body(b, i):
            v = b.sub(_load_v_i16(b, src, i, v16), _load_v_i16(b, r0, i, v16))
            v = b.add(b.sub(v, _load_v_i16(b, r1, i, v16)), _load_v_i16(b, a0, i, v16))
            _store_v_i16(b, v, dst, i, v16)

        _build_vec_acc_loop(builder, hl, 16, body)
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def _simd_sub2_add2_i16(typingctx, dst_t, src_t, r0_t, r1_t, a0_t, a1_t, hl_t):
    sig = types.void(types.int64, types.int64, types.int64, types.int64, types.int64, types.int64, types.int64)

    def codegen(context, builder, sig, args):
        i16 = _ir.IntType(16)
        v16 = _ir.VectorType(i16, 16)
        dst = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
        src = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
        r0 = builder.inttoptr(_as_i64(builder, args[2], sig.args[2]), i16.as_pointer())
        r1 = builder.inttoptr(_as_i64(builder, args[3], sig.args[3]), i16.as_pointer())
        a0 = builder.inttoptr(_as_i64(builder, args[4], sig.args[4]), i16.as_pointer())
        a1 = builder.inttoptr(_as_i64(builder, args[5], sig.args[5]), i16.as_pointer())
        hl = _as_i64(builder, args[6], sig.args[6])

        def body(b, i):
            v = b.sub(_load_v_i16(b, src, i, v16), _load_v_i16(b, r0, i, v16))
            v = b.sub(v, _load_v_i16(b, r1, i, v16))
            v = b.add(b.add(v, _load_v_i16(b, a0, i, v16)), _load_v_i16(b, a1, i, v16))
            _store_v_i16(b, v, dst, i, v16)

        _build_vec_acc_loop(builder, hl, 16, body)
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def _simd_screlu_dot_i16(typingctx, stm_t, ntm_t, w_stm_t, w_ntm_t, hl_t, qa_t):
    sig = types.int64(types.int64, types.int64, types.int64, types.int64, types.int64, types.int64)

    def codegen(context, builder, sig, args):
        i16, i32, i64 = _ir.IntType(16), _ir.IntType(32), _ir.IntType(64)
        v8_i16, v8_i32 = _ir.VectorType(i16, 8), _ir.VectorType(i32, 8)
        stm = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
        ntm = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
        w_stm = builder.inttoptr(_as_i64(builder, args[2], sig.args[2]), i16.as_pointer())
        w_ntm = builder.inttoptr(_as_i64(builder, args[3], sig.args[3]), i16.as_pointer())
        hl = _as_i64(builder, args[4], sig.args[4])
        qa_v = _splat_i16(builder, _as_i16(builder, args[5], sig.args[5]), 8)
        zero_v = _ir.Constant(v8_i16, [0] * 8)
        zero_acc = _ir.Constant(v8_i32, [0] * 8)

        pre_bb = builder.block
        cond_bb = builder.append_basic_block("nnue_dot_cond")
        body_bb = builder.append_basic_block("nnue_dot_body")
        exit_bb = builder.append_basic_block("nnue_dot_exit")
        builder.branch(cond_bb)

        builder.position_at_end(cond_bb)
        i_phi = builder.phi(i64, name="i")
        sum_s_phi = builder.phi(v8_i32, name="sum_stm")
        sum_n_phi = builder.phi(v8_i32, name="sum_ntm")
        i_phi.add_incoming(_ir.Constant(i64, 0), pre_bb)
        sum_s_phi.add_incoming(zero_acc, pre_bb)
        sum_n_phi.add_incoming(zero_acc, pre_bb)
        builder.cbranch(builder.icmp_signed("<", i_phi, hl), body_bb, exit_bb)

        builder.position_at_end(body_bb)
        c_s = _clamp_generic_vec(builder, _load_v_i16(builder, stm, i_phi, v8_i16), zero_v, qa_v, 8)
        cs32 = builder.zext(c_s, v8_i32)
        ws32 = builder.sext(_load_v_i16(builder, w_stm, i_phi, v8_i16), v8_i32)
        sum_s_next = builder.add(sum_s_phi, builder.mul(builder.mul(cs32, ws32), cs32))

        c_n = _clamp_generic_vec(builder, _load_v_i16(builder, ntm, i_phi, v8_i16), zero_v, qa_v, 8)
        cn32 = builder.zext(c_n, v8_i32)
        wn32 = builder.sext(_load_v_i16(builder, w_ntm, i_phi, v8_i16), v8_i32)
        sum_n_next = builder.add(sum_n_phi, builder.mul(builder.mul(cn32, wn32), cn32))

        i_next = builder.add(i_phi, _ir.Constant(i64, 8))
        i_phi.add_incoming(i_next, builder.block)
        sum_s_phi.add_incoming(sum_s_next, builder.block)
        sum_n_phi.add_incoming(sum_n_next, builder.block)
        builder.branch(cond_bb)

        builder.position_at_end(exit_bb)
        total = _ir.Constant(i64, 0)
        for lane in range(8):
            idx = _ir.Constant(i32, lane)
            total = builder.add(
                total,
                builder.add(
                    builder.sext(builder.extract_element(sum_s_phi, idx), i64),
                    builder.sext(builder.extract_element(sum_n_phi, idx), i64),
                ),
            )
        return total

    return sig, codegen


# ---------------------------------------------------------------------------
# Specialized HL=512 AVX-512 / AVX-512VNNI kernels (<32 x i16> / <16 x i32>)
# ---------------------------------------------------------------------------

def _make_avx512_dot_both_512_intrinsic(use_vnni: bool, qa255: bool):
    @intrinsic
    def _fn(typingctx, stm_t, ntm_t, w_stm_t, w_ntm_t, qa_t):
        sig = types.int64(types.int64, types.int64, types.int64, types.int64, types.int64)

        def codegen(context, builder, sig, args):
            i16, i32, i64 = _ir.IntType(16), _ir.IntType(32), _ir.IntType(64)
            v32i16, v16i32 = _ir.VectorType(i16, 32), _ir.VectorType(i32, 16)
            stm = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
            ntm = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
            w_stm = builder.inttoptr(_as_i64(builder, args[2], sig.args[2]), i16.as_pointer())
            w_ntm = builder.inttoptr(_as_i64(builder, args[3], sig.args[3]), i16.as_pointer())
            zero_v = _ir.Constant(v32i16, [0] * 32)
            qa_v = None if qa255 else _splat_i16(builder, _as_i16(builder, args[4], sig.args[4]), 32)
            z_acc = _ir.Constant(v16i32, [0] * 16)

            pre_bb = builder.block
            cond_bb = builder.append_basic_block("z_dot_c")
            body_bb = builder.append_basic_block("z_dot_b")
            exit_bb = builder.append_basic_block("z_dot_e")
            builder.branch(cond_bb)
            builder.position_at_end(cond_bb)
            i_phi = builder.phi(i64)
            i_phi.add_incoming(_ir.Constant(i64, 0), pre_bb)
            s_phis = [builder.phi(v16i32) for _ in range(4)]
            for p in s_phis:
                p.add_incoming(z_acc, pre_bb)
            builder.cbranch(builder.icmp_signed("<", i_phi, _ir.Constant(i64, 512)), body_bb, exit_bb)

            builder.position_at_end(body_bb)
            i_hi = builder.add(i_phi, _ir.Constant(i64, 32))
            a0 = _load_v_i16(builder, stm, i_phi, v32i16)
            a1 = _load_v_i16(builder, stm, i_hi, v32i16)
            if qa255:
                c0, c1 = _clamp_pair_255_avx512(builder, a0, a1)
            else:
                c0 = _clamp_generic_vec(builder, a0, zero_v, qa_v, 32)
                c1 = _clamp_generic_vec(builder, a1, zero_v, qa_v, 32)
            s0 = _madd_acc_avx512(builder, s_phis[0], c0, _load_v_i16(builder, w_stm, i_phi, v32i16), use_vnni)
            s1 = _madd_acc_avx512(builder, s_phis[1], c1, _load_v_i16(builder, w_stm, i_hi, v32i16), use_vnni)

            b0 = _load_v_i16(builder, ntm, i_phi, v32i16)
            b1 = _load_v_i16(builder, ntm, i_hi, v32i16)
            if qa255:
                d0, d1 = _clamp_pair_255_avx512(builder, b0, b1)
            else:
                d0 = _clamp_generic_vec(builder, b0, zero_v, qa_v, 32)
                d1 = _clamp_generic_vec(builder, b1, zero_v, qa_v, 32)
            s2 = _madd_acc_avx512(builder, s_phis[2], d0, _load_v_i16(builder, w_ntm, i_phi, v32i16), use_vnni)
            s3 = _madd_acc_avx512(builder, s_phis[3], d1, _load_v_i16(builder, w_ntm, i_hi, v32i16), use_vnni)

            i_next = builder.add(i_phi, _ir.Constant(i64, 64))
            i_phi.add_incoming(i_next, builder.block)
            for p, nv in zip(s_phis, (s0, s1, s2, s3)):
                p.add_incoming(nv, builder.block)
            builder.branch(cond_bb)

            builder.position_at_end(exit_bb)
            total_v = builder.add(builder.add(s_phis[0], s_phis[1]), builder.add(s_phis[2], s_phis[3]))
            return _hsum_v_i32_to_i64(builder, total_v, 16)

        return sig, codegen

    return _fn


def _make_avx512_dot_half_512_intrinsic(use_vnni: bool, qa255: bool):
    @intrinsic
    def _fn(typingctx, acc_t, w_t, qa_t):
        sig = types.int64(types.int64, types.int64, types.int64)

        def codegen(context, builder, sig, args):
            i16, i32, i64 = _ir.IntType(16), _ir.IntType(32), _ir.IntType(64)
            v32i16, v16i32 = _ir.VectorType(i16, 32), _ir.VectorType(i32, 16)
            acc = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
            w = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
            zero_v = _ir.Constant(v32i16, [0] * 32)
            qa_v = None if qa255 else _splat_i16(builder, _as_i16(builder, args[2], sig.args[2]), 32)
            z_acc = _ir.Constant(v16i32, [0] * 16)

            pre_bb = builder.block
            cond_bb = builder.append_basic_block("z_dh_c")
            body_bb = builder.append_basic_block("z_dh_b")
            exit_bb = builder.append_basic_block("z_dh_e")
            builder.branch(cond_bb)
            builder.position_at_end(cond_bb)
            i_phi = builder.phi(i64)
            i_phi.add_incoming(_ir.Constant(i64, 0), pre_bb)
            s_phis = [builder.phi(v16i32) for _ in range(4)]
            for p in s_phis:
                p.add_incoming(z_acc, pre_bb)
            builder.cbranch(builder.icmp_signed("<", i_phi, _ir.Constant(i64, 512)), body_bb, exit_bb)

            builder.position_at_end(body_bb)
            o1 = builder.add(i_phi, _ir.Constant(i64, 32))
            o2 = builder.add(i_phi, _ir.Constant(i64, 64))
            o3 = builder.add(i_phi, _ir.Constant(i64, 96))
            a0 = _load_v_i16(builder, acc, i_phi, v32i16)
            a1 = _load_v_i16(builder, acc, o1, v32i16)
            if qa255:
                c0, c1 = _clamp_pair_255_avx512(builder, a0, a1)
            else:
                c0 = _clamp_generic_vec(builder, a0, zero_v, qa_v, 32)
                c1 = _clamp_generic_vec(builder, a1, zero_v, qa_v, 32)
            s0 = _madd_acc_avx512(builder, s_phis[0], c0, _load_v_i16(builder, w, i_phi, v32i16), use_vnni)
            s1 = _madd_acc_avx512(builder, s_phis[1], c1, _load_v_i16(builder, w, o1, v32i16), use_vnni)

            b0 = _load_v_i16(builder, acc, o2, v32i16)
            b1 = _load_v_i16(builder, acc, o3, v32i16)
            if qa255:
                d0, d1 = _clamp_pair_255_avx512(builder, b0, b1)
            else:
                d0 = _clamp_generic_vec(builder, b0, zero_v, qa_v, 32)
                d1 = _clamp_generic_vec(builder, b1, zero_v, qa_v, 32)
            s2 = _madd_acc_avx512(builder, s_phis[2], d0, _load_v_i16(builder, w, o2, v32i16), use_vnni)
            s3 = _madd_acc_avx512(builder, s_phis[3], d1, _load_v_i16(builder, w, o3, v32i16), use_vnni)

            i_next = builder.add(i_phi, _ir.Constant(i64, 128))
            i_phi.add_incoming(i_next, builder.block)
            for p, nv in zip(s_phis, (s0, s1, s2, s3)):
                p.add_incoming(nv, builder.block)
            builder.branch(cond_bb)

            builder.position_at_end(exit_bb)
            total_v = builder.add(builder.add(s_phis[0], s_phis[1]), builder.add(s_phis[2], s_phis[3]))
            return _hsum_v_i32_to_i64(builder, total_v, 16)

        return sig, codegen

    return _fn


def _make_avx512_fused_1ply_screlu_half_512(n_rem: int, n_add: int, use_vnni: bool):
    @intrinsic
    def _fn(typingctx, dst_t, src_t, r0_t, r1_t, a0_t, a1_t, w_t):
        sig = types.int64(types.int64, types.int64, types.int64, types.int64, types.int64, types.int64, types.int64)

        def codegen(context, builder, sig, args):
            i16, i32, i64 = _ir.IntType(16), _ir.IntType(32), _ir.IntType(64)
            v32i16, v16i32 = _ir.VectorType(i16, 32), _ir.VectorType(i32, 16)
            dst = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
            src = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
            r0 = builder.inttoptr(_as_i64(builder, args[2], sig.args[2]), i16.as_pointer())
            r1 = builder.inttoptr(_as_i64(builder, args[3], sig.args[3]), i16.as_pointer()) if n_rem == 2 else None
            a0 = builder.inttoptr(_as_i64(builder, args[4], sig.args[4]), i16.as_pointer())
            a1 = builder.inttoptr(_as_i64(builder, args[5], sig.args[5]), i16.as_pointer()) if n_add == 2 else None
            w = builder.inttoptr(_as_i64(builder, args[6], sig.args[6]), i16.as_pointer())
            z_acc = _ir.Constant(v16i32, [0] * 16)

            pre_bb = builder.block
            cond_bb = builder.append_basic_block("z_f1_c")
            body_bb = builder.append_basic_block("z_f1_b")
            exit_bb = builder.append_basic_block("z_f1_e")
            builder.branch(cond_bb)
            builder.position_at_end(cond_bb)
            i_phi = builder.phi(i64)
            i_phi.add_incoming(_ir.Constant(i64, 0), pre_bb)
            s_phis = [builder.phi(v16i32) for _ in range(4)]
            for p in s_phis:
                p.add_incoming(z_acc, pre_bb)
            builder.cbranch(builder.icmp_signed("<", i_phi, _ir.Constant(i64, 512)), body_bb, exit_bb)

            builder.position_at_end(body_bb)
            def upd_store(idx_v):
                v = builder.sub(_load_v_i16(builder, src, idx_v, v32i16), _load_v_i16(builder, r0, idx_v, v32i16))
                if n_rem == 2:
                    v = builder.sub(v, _load_v_i16(builder, r1, idx_v, v32i16))
                v = builder.add(v, _load_v_i16(builder, a0, idx_v, v32i16))
                if n_add == 2:
                    v = builder.add(v, _load_v_i16(builder, a1, idx_v, v32i16))
                _store_v_i16(builder, v, dst, idx_v, v32i16)
                return v

            o1 = builder.add(i_phi, _ir.Constant(i64, 32))
            o2 = builder.add(i_phi, _ir.Constant(i64, 64))
            o3 = builder.add(i_phi, _ir.Constant(i64, 96))
            c0, c1 = _clamp_pair_255_avx512(builder, upd_store(i_phi), upd_store(o1))
            s0 = _madd_acc_avx512(builder, s_phis[0], c0, _load_v_i16(builder, w, i_phi, v32i16), use_vnni)
            s1 = _madd_acc_avx512(builder, s_phis[1], c1, _load_v_i16(builder, w, o1, v32i16), use_vnni)
            c2, c3 = _clamp_pair_255_avx512(builder, upd_store(o2), upd_store(o3))
            s2 = _madd_acc_avx512(builder, s_phis[2], c2, _load_v_i16(builder, w, o2, v32i16), use_vnni)
            s3 = _madd_acc_avx512(builder, s_phis[3], c3, _load_v_i16(builder, w, o3, v32i16), use_vnni)

            i_next = builder.add(i_phi, _ir.Constant(i64, 128))
            i_phi.add_incoming(i_next, builder.block)
            for p, nv in zip(s_phis, (s0, s1, s2, s3)):
                p.add_incoming(nv, builder.block)
            builder.branch(cond_bb)

            builder.position_at_end(exit_bb)
            total_v = builder.add(builder.add(s_phis[0], s_phis[1]), builder.add(s_phis[2], s_phis[3]))
            return _hsum_v_i32_to_i64(builder, total_v, 16)

        return sig, codegen

    return _fn


def _make_avx512_apply_diff_512(with_screlu: bool, write_second: bool, use_vnni: bool):
    """Apply arbitrary rem_rows/add_rows over HL=512 in 2x256-i16 register tiles (optional dual-store & SCReLU)."""
    @intrinsic
    def _fn(typingctx, dst_t, dst2_t, base_t, rem_arr_t, n_rem_t, add_arr_t, n_add_t, w_t):
        sig = types.int64(types.int64, types.int64, types.int64, types.int64, types.int64, types.int64, types.int64, types.int64)

        def codegen(context, builder, sig, args):
            i16, i32, i64 = _ir.IntType(16), _ir.IntType(32), _ir.IntType(64)
            v32i16, v16i32 = _ir.VectorType(i16, 32), _ir.VectorType(i32, 16)
            dst = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
            dst2 = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer()) if write_second else None
            base_p = builder.inttoptr(_as_i64(builder, args[2], sig.args[2]), i16.as_pointer())
            rem_arr = builder.inttoptr(_as_i64(builder, args[3], sig.args[3]), i64.as_pointer())
            n_rem = _as_i64(builder, args[4], sig.args[4])
            add_arr = builder.inttoptr(_as_i64(builder, args[5], sig.args[5]), i64.as_pointer())
            n_add = _as_i64(builder, args[6], sig.args[6])
            w = builder.inttoptr(_as_i64(builder, args[7], sig.args[7]), i16.as_pointer()) if with_screlu else None

            s0 = _ir.Constant(v16i32, [0] * 16)
            s1 = _ir.Constant(v16i32, [0] * 16)
            s2 = _ir.Constant(v16i32, [0] * 16)
            s3 = _ir.Constant(v16i32, [0] * 16)
            zero_c = _ir.Constant(i64, 0)
            one_c = _ir.Constant(i64, 1)

            for base_off in (0, 256):
                regs = [_load_v_i16_c(builder, base_p, base_off + k * 32, v32i16) for k in range(8)]
                # Sub rem_rows
                r_pre = builder.block
                r_cond = builder.append_basic_block(f"dr_rc_{base_off}")
                r_body = builder.append_basic_block(f"dr_rb_{base_off}")
                r_exit = builder.append_basic_block(f"dr_re_{base_off}")
                builder.branch(r_cond)
                builder.position_at_end(r_cond)
                ri = builder.phi(i64, name="ri")
                ri.add_incoming(zero_c, r_pre)
                r_phis = [builder.phi(v32i16) for _ in range(8)]
                for p, rv in zip(r_phis, regs):
                    p.add_incoming(rv, r_pre)
                builder.cbranch(builder.icmp_signed("<", ri, n_rem), r_body, r_exit)

                builder.position_at_end(r_body)
                rp = builder.inttoptr(builder.load(builder.gep(rem_arr, [ri], inbounds=True)), i16.as_pointer())
                r_next = [builder.sub(p, _load_v_i16_c(builder, rp, base_off + k * 32, v32i16)) for k, p in enumerate(r_phis)]
                ri_n = builder.add(ri, one_c)
                ri.add_incoming(ri_n, builder.block)
                for p, nv in zip(r_phis, r_next):
                    p.add_incoming(nv, builder.block)
                builder.branch(r_cond)

                builder.position_at_end(r_exit)
                # Add add_rows
                a_pre = builder.block
                a_cond = builder.append_basic_block(f"dr_ac_{base_off}")
                a_body = builder.append_basic_block(f"dr_ab_{base_off}")
                a_exit = builder.append_basic_block(f"dr_ae_{base_off}")
                builder.branch(a_cond)
                builder.position_at_end(a_cond)
                ai = builder.phi(i64, name="ai")
                ai.add_incoming(zero_c, a_pre)
                a_phis = [builder.phi(v32i16) for _ in range(8)]
                for p, rv in zip(a_phis, r_phis):
                    p.add_incoming(rv, a_pre)
                builder.cbranch(builder.icmp_signed("<", ai, n_add), a_body, a_exit)

                builder.position_at_end(a_body)
                ap = builder.inttoptr(builder.load(builder.gep(add_arr, [ai], inbounds=True)), i16.as_pointer())
                a_next = [builder.add(p, _load_v_i16_c(builder, ap, base_off + k * 32, v32i16)) for k, p in enumerate(a_phis)]
                ai_n = builder.add(ai, one_c)
                ai.add_incoming(ai_n, builder.block)
                for p, nv in zip(a_phis, a_next):
                    p.add_incoming(nv, builder.block)
                builder.branch(a_cond)

                builder.position_at_end(a_exit)
                for k, v in enumerate(a_phis):
                    _store_v_i16_c(builder, v, dst, base_off + k * 32, v32i16)
                    if write_second:
                        _store_v_i16_c(builder, v, dst2, base_off + k * 32, v32i16)
                if with_screlu:
                    c0, c1 = _clamp_pair_255_avx512(builder, a_phis[0], a_phis[1])
                    s0 = _madd_acc_avx512(builder, s0, c0, _load_v_i16_c(builder, w, base_off, v32i16), use_vnni)
                    s1 = _madd_acc_avx512(builder, s1, c1, _load_v_i16_c(builder, w, base_off + 32, v32i16), use_vnni)
                    c2, c3 = _clamp_pair_255_avx512(builder, a_phis[2], a_phis[3])
                    s2 = _madd_acc_avx512(builder, s2, c2, _load_v_i16_c(builder, w, base_off + 64, v32i16), use_vnni)
                    s3 = _madd_acc_avx512(builder, s3, c3, _load_v_i16_c(builder, w, base_off + 96, v32i16), use_vnni)
                    c4, c5 = _clamp_pair_255_avx512(builder, a_phis[4], a_phis[5])
                    s0 = _madd_acc_avx512(builder, s0, c4, _load_v_i16_c(builder, w, base_off + 128, v32i16), use_vnni)
                    s1 = _madd_acc_avx512(builder, s1, c5, _load_v_i16_c(builder, w, base_off + 160, v32i16), use_vnni)
                    c6, c7 = _clamp_pair_255_avx512(builder, a_phis[6], a_phis[7])
                    s2 = _madd_acc_avx512(builder, s2, c6, _load_v_i16_c(builder, w, base_off + 192, v32i16), use_vnni)
                    s3 = _madd_acc_avx512(builder, s3, c7, _load_v_i16_c(builder, w, base_off + 224, v32i16), use_vnni)

            if with_screlu:
                return _hsum_v_i32_to_i64(builder, builder.add(builder.add(s0, s1), builder.add(s2, s3)), 16)
            return _ir.Constant(i64, 0)

        return sig, codegen

    return _fn


@intrinsic
def _avx512_copy_512_i16(typingctx, dst_t, src_t):
    sig = types.void(types.int64, types.int64)

    def codegen(context, builder, sig, args):
        i16 = _ir.IntType(16)
        v32i16 = _ir.VectorType(i16, 32)
        dst = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
        src = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
        for off in range(0, 512, 32):
            _store_v_i16_c(builder, _load_v_i16_c(builder, src, off, v32i16), dst, off, v32i16)
        return context.get_dummy_value()

    return sig, codegen


def _make_avx512_1ply_512(n_rem: int, n_add: int):
    @intrinsic
    def _fn(typingctx, dst_t, src_t, r0_t, r1_t, a0_t, a1_t):
        sig = types.void(types.int64, types.int64, types.int64, types.int64, types.int64, types.int64)

        def codegen(context, builder, sig, args):
            i16 = _ir.IntType(16)
            v32i16 = _ir.VectorType(i16, 32)
            dst = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
            src = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
            r0 = builder.inttoptr(_as_i64(builder, args[2], sig.args[2]), i16.as_pointer())
            r1 = builder.inttoptr(_as_i64(builder, args[3], sig.args[3]), i16.as_pointer()) if n_rem == 2 else None
            a0 = builder.inttoptr(_as_i64(builder, args[4], sig.args[4]), i16.as_pointer())
            a1 = builder.inttoptr(_as_i64(builder, args[5], sig.args[5]), i16.as_pointer()) if n_add == 2 else None
            for off in range(0, 512, 32):
                v = builder.sub(_load_v_i16_c(builder, src, off, v32i16), _load_v_i16_c(builder, r0, off, v32i16))
                if n_rem == 2:
                    v = builder.sub(v, _load_v_i16_c(builder, r1, off, v32i16))
                v = builder.add(v, _load_v_i16_c(builder, a0, off, v32i16))
                if n_add == 2:
                    v = builder.add(v, _load_v_i16_c(builder, a1, off, v32i16))
                _store_v_i16_c(builder, v, dst, off, v32i16)
            return context.get_dummy_value()

        return sig, codegen

    return _fn


# ---------------------------------------------------------------------------
# Specialized HL=512 AVX2 / AVX-VNNI kernels (<16 x i16> / <8 x i32>)
# ---------------------------------------------------------------------------

def _make_avx2_dot_both_512_intrinsic(use_vnni: bool, qa255: bool):
    @intrinsic
    def _fn(typingctx, stm_t, ntm_t, w_stm_t, w_ntm_t, qa_t):
        sig = types.int64(types.int64, types.int64, types.int64, types.int64, types.int64)

        def codegen(context, builder, sig, args):
            i16, i32, i64 = _ir.IntType(16), _ir.IntType(32), _ir.IntType(64)
            v16i16, v8i32 = _ir.VectorType(i16, 16), _ir.VectorType(i32, 8)
            stm = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
            ntm = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
            w_stm = builder.inttoptr(_as_i64(builder, args[2], sig.args[2]), i16.as_pointer())
            w_ntm = builder.inttoptr(_as_i64(builder, args[3], sig.args[3]), i16.as_pointer())
            zero_v = _ir.Constant(v16i16, [0] * 16)
            qa_v = None if qa255 else _splat_i16(builder, _as_i16(builder, args[4], sig.args[4]), 16)
            z_acc = _ir.Constant(v8i32, [0] * 8)

            pre_bb = builder.block
            cond_bb = builder.append_basic_block("a2_dot_c")
            body_bb = builder.append_basic_block("a2_dot_b")
            exit_bb = builder.append_basic_block("a2_dot_e")
            builder.branch(cond_bb)
            builder.position_at_end(cond_bb)
            i_phi = builder.phi(i64)
            i_phi.add_incoming(_ir.Constant(i64, 0), pre_bb)
            s_phis = [builder.phi(v8i32) for _ in range(4)]
            for p in s_phis:
                p.add_incoming(z_acc, pre_bb)
            builder.cbranch(builder.icmp_signed("<", i_phi, _ir.Constant(i64, 512)), body_bb, exit_bb)

            builder.position_at_end(body_bb)
            s0, s1, s2, s3 = s_phis
            for grp, (base_p, w_p, acc0, acc1, p01) in enumerate((
                (stm, w_stm, 0, 1, False),
                (stm, w_stm, 2, 3, False),
                (ntm, w_ntm, 0, 1, False),
                (ntm, w_ntm, 2, 3, use_vnni),
            )):
                off0 = builder.add(i_phi, _ir.Constant(i64, (grp & 1) * 32))
                off1 = builder.add(i_phi, _ir.Constant(i64, (grp & 1) * 32 + 16))
                a0 = _load_v_i16(builder, base_p, off0, v16i16)
                a1 = _load_v_i16(builder, base_p, off1, v16i16)
                if qa255 and not p01:
                    c0, c1 = _clamp_pair_255_avx2(builder, a0, a1)
                else:
                    qv = _splat_i16(builder, _ir.Constant(i16, 255), 16) if qa255 else qa_v
                    c0 = _clamp_generic_vec(builder, a0, zero_v, qv, 16)
                    c1 = _clamp_generic_vec(builder, a1, zero_v, qv, 16)
                w0 = _load_v_i16(builder, w_p, off0, v16i16)
                w1 = _load_v_i16(builder, w_p, off1, v16i16)
                if grp in (0, 2):
                    s0 = _madd_acc_avx2(builder, s0, c0, w0, use_vnni)
                    s1 = _madd_acc_avx2(builder, s1, c1, w1, use_vnni)
                else:
                    s2 = _madd_acc_avx2(builder, s2, c0, w0, use_vnni)
                    s3 = _madd_acc_avx2(builder, s3, c1, w1, use_vnni)

            i_next = builder.add(i_phi, _ir.Constant(i64, 64))
            i_phi.add_incoming(i_next, builder.block)
            for p, nv in zip(s_phis, (s0, s1, s2, s3)):
                p.add_incoming(nv, builder.block)
            builder.branch(cond_bb)

            builder.position_at_end(exit_bb)
            total_v = builder.add(builder.add(s_phis[0], s_phis[1]), builder.add(s_phis[2], s_phis[3]))
            return _hsum_v_i32_to_i64(builder, total_v, 8)

        return sig, codegen

    return _fn


# Instantiate concrete intrinsic callables (separate ISA tiers -> zero cross-CPU SIGILL in cache!)
_avx512vnni_dot_both_512_q255 = _make_avx512_dot_both_512_intrinsic(True, True)
_avx512vnni_dot_both_512_gen = _make_avx512_dot_both_512_intrinsic(True, False)
_avx512_dot_both_512_q255 = _make_avx512_dot_both_512_intrinsic(False, True)
_avx512_dot_both_512_gen = _make_avx512_dot_both_512_intrinsic(False, False)

_avx512vnni_dot_half_512_q255 = _make_avx512_dot_half_512_intrinsic(True, True)
_avx512_dot_half_512_q255 = _make_avx512_dot_half_512_intrinsic(False, True)

_avx512vnni_f11_512 = _make_avx512_fused_1ply_screlu_half_512(1, 1, True)
_avx512vnni_f21_512 = _make_avx512_fused_1ply_screlu_half_512(2, 1, True)
_avx512vnni_f22_512 = _make_avx512_fused_1ply_screlu_half_512(2, 2, True)
_avx512_f11_512 = _make_avx512_fused_1ply_screlu_half_512(1, 1, False)
_avx512_f21_512 = _make_avx512_fused_1ply_screlu_half_512(2, 1, False)
_avx512_f22_512 = _make_avx512_fused_1ply_screlu_half_512(2, 2, False)

_avx512_diff_512_dual = _make_avx512_apply_diff_512(False, True, False)
_avx512_diff_512_single = _make_avx512_apply_diff_512(False, False, False)
_avx512vnni_diff_screlu_512_dual = _make_avx512_apply_diff_512(True, True, True)
_avx512vnni_diff_screlu_512_single = _make_avx512_apply_diff_512(True, False, True)
_avx512_diff_screlu_512_dual = _make_avx512_apply_diff_512(True, True, False)
_avx512_diff_screlu_512_single = _make_avx512_apply_diff_512(True, False, False)

_avx512_1ply_11_512 = _make_avx512_1ply_512(1, 1)
_avx512_1ply_21_512 = _make_avx512_1ply_512(2, 1)
_avx512_1ply_22_512 = _make_avx512_1ply_512(2, 2)

_avxvnni_dot_both_512_q255 = _make_avx2_dot_both_512_intrinsic(True, True)
_avxvnni_dot_both_512_gen = _make_avx2_dot_both_512_intrinsic(True, False)
_avx2_dot_both_512_q255 = _make_avx2_dot_both_512_intrinsic(False, True)
_avx2_dot_both_512_gen = _make_avx2_dot_both_512_intrinsic(False, False)


# ---------------------------------------------------------------------------
# Generic AVX2 / AVX-VNNI / AVX-512 wrappers (separate cached funcs per ISA!)
# ---------------------------------------------------------------------------

@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline="never")
def _jit_avx512_dot_both_512(stm_p, ntm_p, ws_p, wn_p, qa, use_vnni, qa255):
    if qa255:
        if use_vnni:
            return _avx512vnni_dot_both_512_q255(stm_p, ntm_p, ws_p, wn_p, qa)
        return _avx512_dot_both_512_q255(stm_p, ntm_p, ws_p, wn_p, qa)
    if use_vnni:
        return _avx512vnni_dot_both_512_gen(stm_p, ntm_p, ws_p, wn_p, qa)
    return _avx512_dot_both_512_gen(stm_p, ntm_p, ws_p, wn_p, qa)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline="never")
def _jit_avx512_dot_half_512(acc_p, w_p, qa, use_vnni):
    if use_vnni:
        return _avx512vnni_dot_half_512_q255(acc_p, w_p, qa)
    return _avx512_dot_half_512_q255(acc_p, w_p, qa)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline="never")
def _jit_avx512_fused_1ply_half_512(dst_p, src_p, r0_p, r1_p, a0_p, a1_p, n_rem, n_add, w_p, use_vnni):
    if use_vnni:
        if n_rem == 1 and n_add == 1:
            return _avx512vnni_f11_512(dst_p, src_p, r0_p, r1_p, a0_p, a1_p, w_p)
        if n_rem == 2 and n_add == 1:
            return _avx512vnni_f21_512(dst_p, src_p, r0_p, r1_p, a0_p, a1_p, w_p)
        return _avx512vnni_f22_512(dst_p, src_p, r0_p, r1_p, a0_p, a1_p, w_p)
    if n_rem == 1 and n_add == 1:
        return _avx512_f11_512(dst_p, src_p, r0_p, r1_p, a0_p, a1_p, w_p)
    if n_rem == 2 and n_add == 1:
        return _avx512_f21_512(dst_p, src_p, r0_p, r1_p, a0_p, a1_p, w_p)
    return _avx512_f22_512(dst_p, src_p, r0_p, r1_p, a0_p, a1_p, w_p)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline="never")
def _jit_avx512_apply_diff_512(dst_p, dst2_p, write_second, base_p, rem_arr_p, n_rem, add_arr_p, n_add):
    if write_second:
        _avx512_diff_512_dual(dst_p, dst2_p, base_p, rem_arr_p, n_rem, add_arr_p, n_add, np.int64(0))
    else:
        _avx512_diff_512_single(dst_p, dst2_p, base_p, rem_arr_p, n_rem, add_arr_p, n_add, np.int64(0))


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline="never")
def _jit_avx512_apply_diff_screlu_512(dst_p, dst2_p, write_second, base_p, rem_arr_p, n_rem, add_arr_p, n_add, w_p, use_vnni):
    if use_vnni:
        if write_second:
            return _avx512vnni_diff_screlu_512_dual(dst_p, dst2_p, base_p, rem_arr_p, n_rem, add_arr_p, n_add, w_p)
        return _avx512vnni_diff_screlu_512_single(dst_p, dst2_p, base_p, rem_arr_p, n_rem, add_arr_p, n_add, w_p)
    if write_second:
        return _avx512_diff_screlu_512_dual(dst_p, dst2_p, base_p, rem_arr_p, n_rem, add_arr_p, n_add, w_p)
    return _avx512_diff_screlu_512_single(dst_p, dst2_p, base_p, rem_arr_p, n_rem, add_arr_p, n_add, w_p)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline="never")
def _jit_avx512_copy_512(dst_p, src_p):
    _avx512_copy_512_i16(dst_p, src_p)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline="never")
def _jit_avx512_1ply_512(dst_p, src_p, r0_p, r1_p, a0_p, a1_p, n_rem, n_add):
    if n_rem == 1 and n_add == 1:
        _avx512_1ply_11_512(dst_p, src_p, r0_p, r1_p, a0_p, a1_p)
    elif n_rem == 2 and n_add == 1:
        _avx512_1ply_21_512(dst_p, src_p, r0_p, r1_p, a0_p, a1_p)
    else:
        _avx512_1ply_22_512(dst_p, src_p, r0_p, r1_p, a0_p, a1_p)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline="never")
def _jit_avx2_dot_both_512(stm_p, ntm_p, ws_p, wn_p, qa, use_vnni, qa255):
    if qa255:
        if use_vnni:
            return _avxvnni_dot_both_512_q255(stm_p, ntm_p, ws_p, wn_p, qa)
        return _avx2_dot_both_512_q255(stm_p, ntm_p, ws_p, wn_p, qa)
    if use_vnni:
        return _avxvnni_dot_both_512_gen(stm_p, ntm_p, ws_p, wn_p, qa)
    return _avx2_dot_both_512_gen(stm_p, ntm_p, ws_p, wn_p, qa)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _simd_apply_diff_rows_generic(dst_ptr, dst2_ptr, write_second, base_ptr, rem_arr_ptr, n_rem, add_arr_ptr, n_add, hl):
    dst = int_to_ptr(dst_ptr, np.int16)
    base_p = int_to_ptr(base_ptr, np.int16)
    rem_arr = int_to_ptr(rem_arr_ptr, np.int64)
    add_arr = int_to_ptr(add_arr_ptr, np.int64)
    _simd_copy_i16(dst_ptr, base_ptr, hl)
    for f in range(n_rem):
        row = int_to_ptr(rem_arr[f], np.int16)
        for i in range(hl):
            dst[i] = np.int16(dst[i] - row[i])
    for f in range(n_add):
        _simd_add_i16(dst_ptr, add_arr[f], hl)
    if write_second:
        _simd_copy_i16(dst2_ptr, dst_ptr, hl)


# ---------------------------------------------------------------------------
# Scalar reference kernels (kept bit-exact for parity tests)
# ---------------------------------------------------------------------------

@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _scalar_copy_i16(dst_ptr, src_ptr, hl):
    dst, src = int_to_ptr(dst_ptr, np.int16), int_to_ptr(src_ptr, np.int16)
    for i in range(hl):
        dst[i] = src[i]


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _scalar_add_i16(dst_ptr, row_ptr, hl):
    dst, row = int_to_ptr(dst_ptr, np.int16), int_to_ptr(row_ptr, np.int16)
    for i in range(hl):
        dst[i] = np.int16(dst[i] + row[i])


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _scalar_sub1_add1_i16(dst_ptr, src_ptr, r0_ptr, a0_ptr, hl):
    dst, src = int_to_ptr(dst_ptr, np.int16), int_to_ptr(src_ptr, np.int16)
    r0, a0 = int_to_ptr(r0_ptr, np.int16), int_to_ptr(a0_ptr, np.int16)
    for i in range(hl):
        dst[i] = np.int16(src[i] - r0[i] + a0[i])


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _scalar_sub2_add1_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, hl):
    dst, src = int_to_ptr(dst_ptr, np.int16), int_to_ptr(src_ptr, np.int16)
    r0, r1, a0 = int_to_ptr(r0_ptr, np.int16), int_to_ptr(r1_ptr, np.int16), int_to_ptr(a0_ptr, np.int16)
    for i in range(hl):
        dst[i] = np.int16(src[i] - r0[i] - r1[i] + a0[i])


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _scalar_sub2_add2_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, a1_ptr, hl):
    dst, src = int_to_ptr(dst_ptr, np.int16), int_to_ptr(src_ptr, np.int16)
    r0, r1 = int_to_ptr(r0_ptr, np.int16), int_to_ptr(r1_ptr, np.int16)
    a0, a1 = int_to_ptr(a0_ptr, np.int16), int_to_ptr(a1_ptr, np.int16)
    for i in range(hl):
        dst[i] = np.int16(src[i] - r0[i] - r1[i] + a0[i] + a1[i])


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True)
def _scalar_screlu_dot_i16(stm_ptr, ntm_ptr, w_stm_ptr, w_ntm_ptr, hl, qa):
    stm, ntm = int_to_ptr(stm_ptr, np.int16), int_to_ptr(ntm_ptr, np.int16)
    w_stm, w_ntm = int_to_ptr(w_stm_ptr, np.int16), int_to_ptr(w_ntm_ptr, np.int16)
    total = np.int64(0)
    qa_i64 = np.int64(qa)
    for i in range(hl):
        cs = np.int64(stm[i])
        if cs < 0:
            cs = np.int64(0)
        elif cs > qa_i64:
            cs = qa_i64
        total += cs * np.int64(w_stm[i]) * cs
        cn = np.int64(ntm[i])
        if cn < 0:
            cn = np.int64(0)
        elif cn > qa_i64:
            cn = qa_i64
        total += cn * np.int64(w_ntm[i]) * cn
    return total
