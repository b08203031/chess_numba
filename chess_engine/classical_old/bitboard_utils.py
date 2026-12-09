"""Hardware bitboard intrinsics, packed mailbox accessors, and ray/zone tables."""
import sys
import numpy as np
import numba as nb
import llvmlite.binding as _llvm_binding
from llvmlite import ir as _llvm_ir
from numba.extending import intrinsic
from numba import types
from chess_engine.classical_old.constants import BB_SQUARES
from chess_engine.classical_old.engine_types import (
    piece_bbs_signature,
    game_state_signature,
    register_shared_table,
    make_sym_loader_1d,
    make_sym_loader_2d,
)
from chess_engine.classical_old.transposition_table import array_data_ptr, int_to_ptr

_IS_LITTLE_ENDIAN = sys.byteorder == "little"

_CPU_NAME = _llvm_binding.get_host_cpu_name()
_CPU_FEATS = _llvm_binding.get_host_cpu_features()
HAS_FAST_BMI2 = bool(_CPU_FEATS.get("bmi2", False)) and not _CPU_NAME.startswith(("znver1", "znver2"))


@intrinsic
def count_leading_zeros(typingctx, val):
    """LLVM ctlz.i64 hardware intrinsic."""
    def codegen(context, builder, signature, args):
        return builder.ctlz(args[0], context.get_constant(types.boolean, False))
    return types.int64(types.uint64), codegen


@intrinsic
def count_trailing_zeros(typingctx, val):
    """LLVM cttz.i64 hardware intrinsic (nonzero fast path)."""
    def codegen(context, builder, signature, args):
        return builder.cttz(args[0], context.get_constant(types.boolean, True))
    return types.int64(types.uint64), codegen


@intrinsic
def count_set_bits(typingctx, val):
    """LLVM ctpop.i64 hardware popcount intrinsic returning int32."""
    def codegen(context, builder, signature, args):
        return builder.trunc(builder.ctpop(args[0]), context.get_data_type(types.int32))
    return types.int32(types.uint64), codegen


@intrinsic
def pext_u64(typingctx, src, mask):
    """LLVM x86-64 BMI2 pextq intrinsic."""
    def codegen(context, builder, signature, args):
        i64 = _llvm_ir.IntType(64)
        mod = builder.module
        fn = mod.globals.get("llvm.x86.bmi.pext.64")
        if fn is None:
            fn = _llvm_ir.Function(mod, _llvm_ir.FunctionType(i64, [i64, i64]), name="llvm.x86.bmi.pext.64")
        return builder.call(fn, [args[0], args[1]])
    return types.uint64(types.uint64, types.uint64), codegen


@nb.njit(nb.int64(nb.uint64), cache=True, inline='always')
def get_lsb_index(bitboard: np.uint64) -> int:
    """Return index of least-significant set bit (undefined for 0)."""
    return count_trailing_zeros(bitboard)


@nb.njit(nb.int64(nb.uint64), cache=True, inline='always')
def get_msb_index(bitboard: np.uint64) -> int:
    """Return index of most-significant set bit, or -1 if bitboard is 0."""
    if bitboard == 0:
        return nb.int64(-1)
    return nb.int64(63 - count_leading_zeros(bitboard))


def _init_king_attack_zones(color):
    """Precompute SF11 3x3 king zones clamped to B2-G7 (including king square)."""
    zones = np.zeros(64, dtype=np.uint64)
    for sq in range(64):
        cr, cf = max(1, min(6, sq // 8)), max(1, min(6, sq % 8))
        bb = np.uint64(0)
        for r in range(cr - 1, cr + 2):
            for f in range(cf - 1, cf + 2):
                bb |= BB_SQUARES[r * 8 + f]
        zones[sq] = bb
    return zones


WHITE_KING_ZONES = _init_king_attack_zones(0)
BLACK_KING_ZONES = WHITE_KING_ZONES
FILE_MASKS = np.array([sum(BB_SQUARES[r * 8 + f] for r in range(8)) for f in range(8)], dtype=np.uint64)


def _init_geometry_tables():
    """Precompute ROOK_RAYS, BISHOP_RAYS, SQUARES_BETWEEN, and LINE_BB tables."""
    rook_rays = np.zeros(64, dtype=np.uint64)
    bishop_rays = np.zeros(64, dtype=np.uint64)
    sq_between = np.zeros((64, 64), dtype=np.uint64)
    line_bb = np.zeros((64, 64), dtype=np.uint64)

    for sq in range(64):
        r, f = sq // 8, sq % 8
        for k in range(8):
            if k != r:
                rook_rays[sq] |= BB_SQUARES[k * 8 + f]
            if k != f:
                rook_rays[sq] |= BB_SQUARES[r * 8 + k]
        for dr, df in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            rr, ff = r + dr, f + df
            while 0 <= rr < 8 and 0 <= ff < 8:
                bishop_rays[sq] |= BB_SQUARES[rr * 8 + ff]
                rr += dr
                ff += df

    for s1 in range(64):
        r1, f1 = s1 // 8, s1 % 8
        for s2 in range(64):
            if s1 == s2:
                continue
            r2, f2 = s2 // 8, s2 % 8
            if r1 == r2:
                df = 1 if f2 > f1 else -1
                for f in range(f1 + df, f2, df):
                    sq_between[s1, s2] |= BB_SQUARES[r1 * 8 + f]
                line_bb[s1, s2] = np.uint64(0xFF) << np.uint64(r1 * 8)
            elif f1 == f2:
                dr = 1 if r2 > r1 else -1
                for r in range(r1 + dr, r2, dr):
                    sq_between[s1, s2] |= BB_SQUARES[r * 8 + f1]
                line_bb[s1, s2] = FILE_MASKS[f1]
            elif abs(r1 - r2) == abs(f1 - f2):
                dr, df = (1 if r2 > r1 else -1), (1 if f2 > f1 else -1)
                for i in range(1, abs(r1 - r2)):
                    sq_between[s1, s2] |= BB_SQUARES[(r1 + i * dr) * 8 + (f1 + i * df)]
                line = BB_SQUARES[s1]
                for sign in (1, -1):
                    r, f = r1 + sign * dr, f1 + sign * df
                    while 0 <= r < 8 and 0 <= f < 8:
                        line |= BB_SQUARES[r * 8 + f]
                        r += sign * dr
                        f += sign * df
                line_bb[s1, s2] = line
    return rook_rays, bishop_rays, sq_between, line_bb


ROOK_RAYS, BISHOP_RAYS, SQUARES_BETWEEN, LINE_BB = _init_geometry_tables()


def _init_king_ring_masks():
    """Precompute bitmasks of squares at each Chebyshev distance d (0..7) from king_sq."""
    rings = np.zeros((64, 8), dtype=np.uint64)
    for ksq in range(64):
        kr, kf = ksq >> 3, ksq & 7
        for sq in range(64):
            d = max(abs((sq >> 3) - kr), abs((sq & 7) - kf))
            rings[ksq, d] |= BB_SQUARES[sq]
    return rings


KING_RING_MASKS = _init_king_ring_masks()

register_shared_table("chess_old_rook_rays", ROOK_RAYS)
register_shared_table("chess_old_bishop_rays", BISHOP_RAYS)
register_shared_table("chess_old_sq_between", SQUARES_BETWEEN)
register_shared_table("chess_old_line_bb", LINE_BB)
register_shared_table("chess_old_king_zones", WHITE_KING_ZONES)
register_shared_table("chess_old_file_masks", FILE_MASKS)
register_shared_table("chess_old_king_ring_masks", KING_RING_MASKS)

_ld_rook_ray = make_sym_loader_1d("chess_old_rook_rays", types.uint64)
_ld_bishop_ray = make_sym_loader_1d("chess_old_bishop_rays", types.uint64)
_ld_sq_between = make_sym_loader_2d("chess_old_sq_between", 64, types.uint64)
_ld_line_bb = make_sym_loader_2d("chess_old_line_bb", 64, types.uint64)
_ld_king_zone = make_sym_loader_1d("chess_old_king_zones", types.uint64)
_ld_file_mask = make_sym_loader_1d("chess_old_file_masks", types.uint64)
_ld_king_ring = make_sym_loader_2d("chess_old_king_ring_masks", 8, types.uint64)


@nb.njit(nb.int8(piece_bbs_signature, nb.uint8, nb.uint8), cache=True, inline='always')
def find_piece_type_on_square_side(piece_bbs, square, side):
    """Return piece index (0-5 or 6-11) on square for side, or -1 if absent."""
    bb_square = BB_SQUARES[square]
    start = 0 if side == 0 else 6
    for piece_type in range(start, start + 6):
        if piece_bbs[piece_type] & bb_square:
            return nb.int8(piece_type)
    return nb.int8(-1)


@nb.njit(nb.int32(nb.uint64), cache=True, inline='always')
def count_bits(bb: np.uint64) -> np.int32:
    """Return population count of bb via hardware popcnt."""
    return count_set_bits(bb)


@nb.njit(nb.int8(nb.int64, nb.int64), cache=True, inline='always', boundscheck=False)
def mb_get_ptr(gs_ptr, sq):
    """Single-byte Zero-NRT read of int8 mailbox[sq] packed at game_state + 80."""
    if _IS_LITTLE_ENDIAN:
        return int_to_ptr(gs_ptr + np.int64(80), np.int8)[sq]
    gs_u64 = int_to_ptr(gs_ptr, np.uint64)
    return nb.int8((gs_u64[10 + (sq >> 3)] >> np.uint64((sq & 7) << 3)) & np.uint64(0xFF))


@nb.njit(nb.void(nb.int64, nb.int64, nb.int8), cache=True, inline='always', boundscheck=False)
def mb_set_ptr(gs_ptr, sq, val):
    """Single-byte Zero-NRT write of int8 mailbox[sq] packed at game_state + 80."""
    if _IS_LITTLE_ENDIAN:
        int_to_ptr(gs_ptr + np.int64(80), np.int8)[sq] = val
        return
    gs_u64 = int_to_ptr(gs_ptr, np.uint64)
    idx = 10 + (sq >> 3)
    sh = np.uint64((sq & 7) << 3)
    gs_u64[idx] = (gs_u64[idx] & ~(np.uint64(0xFF) << sh)) | (np.uint64(np.uint8(val)) << sh)


@nb.njit(nb.int8(game_state_signature, nb.int64), cache=True, inline='always', boundscheck=False)
def mb_get(game_state, sq):
    """Zero-NRT register read of int8 mailbox[sq] packed inside game_state[10:18]."""
    if _IS_LITTLE_ENDIAN:
        return int_to_ptr(array_data_ptr(game_state) + np.int64(80), np.int8)[sq]
    return nb.int8((game_state[10 + (sq >> 3)] >> np.uint64((sq & 7) << 3)) & np.uint64(0xFF))


@nb.njit(nb.void(game_state_signature, nb.int64, nb.int8), cache=True, inline='always', boundscheck=False)
def mb_set(game_state, sq, val):
    """Zero-NRT register write of int8 mailbox[sq] packed inside game_state[10:18]."""
    if _IS_LITTLE_ENDIAN:
        int_to_ptr(array_data_ptr(game_state) + np.int64(80), np.int8)[sq] = val
        return
    idx = 10 + (sq >> 3)
    sh = np.uint64((sq & 7) << 3)
    game_state[idx] = (game_state[idx] & ~(np.uint64(0xFF) << sh)) | (np.uint64(np.uint8(val)) << sh)
