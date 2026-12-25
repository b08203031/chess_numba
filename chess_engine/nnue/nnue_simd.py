"""Portable llvmlite.ir SIMD intrinsics (<16 x i16> / <8 x i32>) and scalar reference NNUE kernels."""

from llvmlite import ir as _ir
import numba
import numpy as np
from numba import types
from numba.extending import intrinsic

from chess_engine.classical.transposition_table import int_to_ptr


def _as_i64(builder, val, numba_ty):
    """Cast an integer LLVM value to i64 preserving signedness."""
    i64 = _ir.IntType(64)
    if val.type == i64:
        return val
    unlit = types.unliteral(numba_ty)
    is_signed = getattr(unlit, "signed", True)
    if val.type.width < 64:
        return builder.sext(val, i64) if is_signed else builder.zext(val, i64)
    return builder.trunc(val, i64)


def _as_i16(builder, val, numba_ty):
    """Cast an integer LLVM value to i16."""
    i16 = _ir.IntType(16)
    if val.type == i16:
        return val
    if val.type.width < 16:
        unlit = types.unliteral(numba_ty)
        return builder.sext(val, i16) if getattr(unlit, "signed", True) else builder.zext(val, i16)
    return builder.trunc(val, i16)


def _load_v_i16(builder, base_i16_ptr, idx_i64, vec_ty):
    elem_ptr = builder.gep(base_i16_ptr, [idx_i64], inbounds=True)
    return builder.load(builder.bitcast(elem_ptr, vec_ty.as_pointer()), align=2)


def _store_v_i16(builder, val, base_i16_ptr, idx_i64, vec_ty):
    elem_ptr = builder.gep(base_i16_ptr, [idx_i64], inbounds=True)
    builder.store(val, builder.bitcast(elem_ptr, vec_ty.as_pointer()), align=2)


def _build_vec_acc_loop(builder, hl_val, step, emit_body):
    """Emit a simple counted loop i = 0, step, ..., < hl with vector body."""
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
    cond = builder.icmp_signed("<", i_phi, hl_val)
    builder.cbranch(cond, body_bb, exit_bb)

    builder.position_at_end(body_bb)
    emit_body(builder, i_phi)
    i_next = builder.add(i_phi, step_c)
    i_phi.add_incoming(i_next, builder.block)
    builder.branch(cond_bb)

    builder.position_at_end(exit_bb)


@intrinsic
def _simd_copy_i16(typingctx, dst_t, src_t, hl_t):
    """Copy hl int16 elements using portable <16 x i16> vector loads/stores (hl % 16 == 0)."""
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
    """In-place dst += row over hl int16 elements using <16 x i16> vector ops."""
    sig = types.void(types.int64, types.int64, types.int64)

    def codegen(context, builder, sig, args):
        i16 = _ir.IntType(16)
        v16 = _ir.VectorType(i16, 16)
        dst = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
        row = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
        hl = _as_i64(builder, args[2], sig.args[2])

        def body(b, i):
            d = _load_v_i16(b, dst, i, v16)
            r = _load_v_i16(b, row, i, v16)
            _store_v_i16(b, b.add(d, r), dst, i, v16)

        _build_vec_acc_loop(builder, hl, 16, body)
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def _simd_sub1_add1_i16(typingctx, dst_t, src_t, r0_t, a0_t, hl_t):
    """Fused dst = src - r0 + a0 over hl int16 elements using <16 x i16> vector ops."""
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
            s = _load_v_i16(b, src, i, v16)
            vr0 = _load_v_i16(b, r0, i, v16)
            va0 = _load_v_i16(b, a0, i, v16)
            _store_v_i16(b, b.add(b.sub(s, vr0), va0), dst, i, v16)

        _build_vec_acc_loop(builder, hl, 16, body)
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def _simd_sub2_add1_i16(typingctx, dst_t, src_t, r0_t, r1_t, a0_t, hl_t):
    """Fused dst = src - r0 - r1 + a0 over hl int16 elements using <16 x i16> vector ops."""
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
            s = _load_v_i16(b, src, i, v16)
            vr0 = _load_v_i16(b, r0, i, v16)
            vr1 = _load_v_i16(b, r1, i, v16)
            va0 = _load_v_i16(b, a0, i, v16)
            _store_v_i16(b, b.add(b.sub(b.sub(s, vr0), vr1), va0), dst, i, v16)

        _build_vec_acc_loop(builder, hl, 16, body)
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def _simd_sub2_add2_i16(typingctx, dst_t, src_t, r0_t, r1_t, a0_t, a1_t, hl_t):
    """Fused dst = src - r0 - r1 + a0 + a1 over hl int16 elements using <16 x i16> vector ops."""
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
            s = _load_v_i16(b, src, i, v16)
            vr0 = _load_v_i16(b, r0, i, v16)
            vr1 = _load_v_i16(b, r1, i, v16)
            va0 = _load_v_i16(b, a0, i, v16)
            va1 = _load_v_i16(b, a1, i, v16)
            _store_v_i16(b, b.add(b.add(b.sub(b.sub(s, vr0), vr1), va0), va1), dst, i, v16)

        _build_vec_acc_loop(builder, hl, 16, body)
        return context.get_dummy_value()

    return sig, codegen


@intrinsic
def _simd_screlu_dot_i16(typingctx, stm_t, ntm_t, w_stm_t, w_ntm_t, hl_t, qa_t):
    """Dual-perspective SCReLU dot product returning int64 via <8 x i32> accumulators.

    Accumulates stm and ntm halves into separate <8 x i32> lane vectors, then widens
    every lane to i64 for final horizontal reduction. Overflow-free for HL <= 1024,
    QA = 255, and |w| <= 127 (max lane sum ~1.06e9 < INT32_MAX).
    """
    sig = types.int64(types.int64, types.int64, types.int64, types.int64, types.int64, types.int64)

    def codegen(context, builder, sig, args):
        i16 = _ir.IntType(16)
        i32 = _ir.IntType(32)
        i64 = _ir.IntType(64)
        v8_i16 = _ir.VectorType(i16, 8)
        v8_i32 = _ir.VectorType(i32, 8)

        stm = builder.inttoptr(_as_i64(builder, args[0], sig.args[0]), i16.as_pointer())
        ntm = builder.inttoptr(_as_i64(builder, args[1], sig.args[1]), i16.as_pointer())
        w_stm = builder.inttoptr(_as_i64(builder, args[2], sig.args[2]), i16.as_pointer())
        w_ntm = builder.inttoptr(_as_i64(builder, args[3], sig.args[3]), i16.as_pointer())
        hl = _as_i64(builder, args[4], sig.args[4])
        qa_s = _as_i16(builder, args[5], sig.args[5])

        zero_v = _ir.Constant(v8_i16, [0] * 8)
        zero_acc = _ir.Constant(v8_i32, [0] * 8)
        qa_splat = builder.insert_element(_ir.Constant(v8_i16, _ir.Undefined), qa_s, _ir.Constant(i32, 0))
        qa_v = builder.shuffle_vector(qa_splat, _ir.Constant(v8_i16, _ir.Undefined), _ir.Constant(_ir.VectorType(i32, 8), [0] * 8))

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
        a_s = _load_v_i16(builder, stm, i_phi, v8_i16)
        w_s = _load_v_i16(builder, w_stm, i_phi, v8_i16)
        c_s = builder.select(builder.icmp_signed(">", a_s, zero_v), a_s, zero_v)
        c_s = builder.select(builder.icmp_signed("<", c_s, qa_v), c_s, qa_v)
        cs32 = builder.zext(c_s, v8_i32)
        ws32 = builder.sext(w_s, v8_i32)
        sum_s_next = builder.add(sum_s_phi, builder.mul(builder.mul(cs32, ws32), cs32))

        a_n = _load_v_i16(builder, ntm, i_phi, v8_i16)
        w_n = _load_v_i16(builder, w_ntm, i_phi, v8_i16)
        c_n = builder.select(builder.icmp_signed(">", a_n, zero_v), a_n, zero_v)
        c_n = builder.select(builder.icmp_signed("<", c_n, qa_v), c_n, qa_v)
        cn32 = builder.zext(c_n, v8_i32)
        wn32 = builder.sext(w_n, v8_i32)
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
            ls = builder.sext(builder.extract_element(sum_s_phi, idx), i64)
            ln = builder.sext(builder.extract_element(sum_n_phi, idx), i64)
            total = builder.add(total, builder.add(ls, ln))
        return total

    return sig, codegen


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
