"""Self-describing net.nnue binary format, loader, Bullet packer, and zero-NRT SCReLU JIT kernels."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct

from llvmlite import ir as _ir
import numba
import numpy as np
from numba import types as _nb_types
from numba.extending import intrinsic

from chess_engine.classical.bitboard_utils import count_bits, get_lsb_index
from chess_engine.classical.debug_utils import log_info
from chess_engine.classical.engine_types import (
    MAX_NNUE_HL,
    NNUE_DIRTY_NULL_FLAG,
    NNUE_ISA_AVX2,
    NNUE_ISA_AVX512,
    NNUE_ISA_AVX512VNNI,
    NNUE_ISA_AVXVNNI,
    NNUE_RFLAG_HM,
    NNUE_RFLAG_ISA_MASK,
    NNUE_RFLAG_ISA_SHIFT,
    NNUE_RFLAG_KING_REFRESH,
    NNUE_RFLAG_MADD16,
    NNUE_RFLAG_SIMD,
    NNUE_RFLAG_STD_QUANT,
    RP_NNUE_ACC,
    RP_NNUE_ACC_SLOT,
    RP_NNUE_DIRTY,
    RP_NNUE_DIV_QAB_M,
    RP_NNUE_DIV_QAB_S,
    RP_NNUE_DIV_QA_M,
    RP_NNUE_DIV_QA_S,
    RP_NNUE_FINNY_ACC,
    RP_NNUE_FINNY_PCS,
    RP_NNUE_FINNY_SLOTS,
    RP_NNUE_FLAGS,
    RP_NNUE_HL,
    RP_NNUE_KB,
    RP_NNUE_KBHM,
    RP_NNUE_KBMAP,
    RP_NNUE_L0B,
    RP_NNUE_L0W,
    RP_NNUE_L0W_BK,
    RP_NNUE_L0W_WK,
    RP_NNUE_L1B,
    RP_NNUE_L1W,
    RP_NNUE_OB,
    RP_NNUE_OB_LUT,
    RP_NNUE_QA,
    RP_NNUE_QB,
    RP_NNUE_SCALE,
    RP_NNUE_VALID,
    RP_NNUE_XOR_BK,
    RP_NNUE_XOR_WK,
    _gs,
    _ob,
    _pb,
    _ptrs,
    int_to_ptr,
    make_direct_sym_caller,
    njit_sig,
)
from chess_engine.classical.move import (
    SPECIAL_MOVE_FLAG_CASTLING,
    SPECIAL_MOVE_FLAG_EN_PASSANT,
    SPECIAL_MOVE_FLAG_PROMOTION,
    get_from_square,
    get_promotion_piece,
    get_special_move_flag,
    get_to_square,
)
from chess_engine.nnue.nnue_simd import (
    _jit_avx2_dot_both_512,
    _jit_avx512_1ply_512,
    _jit_avx512_apply_diff_512,
    _jit_avx512_apply_diff_screlu_512,
    _jit_avx512_copy_512,
    _jit_avx512_dot_both_512,
    _jit_avx512_dot_half_512,
    _jit_avx512_fused_1ply_half_512,
    _scalar_add_i16,
    _scalar_copy_i16,
    _scalar_screlu_dot_i16,
    _scalar_sub1_add1_i16,
    _scalar_sub2_add1_i16,
    _scalar_sub2_add2_i16,
    _simd_add_i16,
    _simd_apply_diff_rows_generic,
    _simd_copy_i16,
    _simd_screlu_dot_i16,
    _simd_sub1_add1_i16,
    _simd_sub2_add1_i16,
    _simd_sub2_add2_i16,
    fast_trunc_div_i64,
    make_fast_div_params,
)

_STD_DIV_255_M, _STD_DIV_255_S = make_fast_div_params(255)
_STD_DIV_255_M_U64, _STD_DIV_255_S_U64 = np.uint64(_STD_DIV_255_M), np.uint64(_STD_DIV_255_S)
_STD_DIV_204_M, _STD_DIV_204_S = make_fast_div_params(204)
_STD_DIV_204_M_U64, _STD_DIV_204_S_U64 = np.uint64(_STD_DIV_204_M), np.uint64(_STD_DIV_204_S)

NNUE_MAGIC = b"CNNNUE01"
NNUE_FORMAT_VERSION = 1
NNUE_HEADER_FMT = "<8s8I32s32s24s"
NNUE_HEADER_SIZE = struct.calcsize(NNUE_HEADER_FMT)
assert NNUE_HEADER_SIZE == 128

NNUE_FLAG_HORIZONTAL_MIRROR = 1
DEFAULT_QA = 255
DEFAULT_QB = 64
DEFAULT_SCALE = 400
DEFAULT_HIDDEN_SIZE = 256
DEFAULT_OUTPUT_BUCKETS = 8
DEFAULT_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "weights", "net.nnue")

# Bullet 3_input_buckets.rs 10-bucket mirrored half-board layout (a..d files, ranks 1..8).
STAGE1_LAYOUT32 = np.zeros(32, dtype=np.uint8)
STAGE2_LAYOUT32 = np.array(
    [
        0, 1, 2, 3,
        4, 4, 5, 5,
        6, 6, 6, 6,
        7, 7, 7, 7,
        8, 8, 8, 8,
        8, 8, 8, 8,
        9, 9, 9, 9,
        9, 9, 9, 9,
    ],
    dtype=np.uint8,
)


def expand_layout32_to_64(layout32) -> np.ndarray:
    """Expand a 32-entry half-board king bucket layout to a 64-square map matching Bullet ChessBucketsMirrored."""
    src = np.asarray(layout32, dtype=np.uint8)
    if src.shape != (32,):
        raise ValueError(f"layout32 must have shape (32,), got {src.shape}")
    out = np.zeros(64, dtype=np.uint8)
    for sq in range(64):
        file_idx = sq & 7
        hm_file = file_idx if file_idx < 4 else (7 - file_idx)
        out[sq] = src[(sq >> 3) * 4 + hm_file]
    return np.ascontiguousarray(out, dtype=np.uint8)


def _compute_payload_bytes(l0w: np.ndarray, l0b: np.ndarray, l1w: np.ndarray, l1b: np.ndarray) -> bytes:
    return (
        np.ascontiguousarray(l0w, dtype="<i2").tobytes()
        + np.ascontiguousarray(l0b, dtype="<i2").tobytes()
        + np.ascontiguousarray(l1w, dtype="<i2").tobytes()
        + np.ascontiguousarray(l1b, dtype="<i2").tobytes()
    )


def _validate_shapes(input_buckets: int, hidden_size: int, output_buckets: int, qa: int, qb: int, scale: int, layout32: np.ndarray) -> None:
    if input_buckets < 1 or input_buckets > 64:
        raise ValueError(f"Invalid input_buckets={input_buckets}")
    if hidden_size < 16 or hidden_size > MAX_NNUE_HL or (hidden_size % 16) != 0:
        raise ValueError(f"Invalid hidden_size={hidden_size} (must be multiple of 16 in [16, {MAX_NNUE_HL}])")
    if output_buckets < 1 or output_buckets > 32:
        raise ValueError(f"Invalid output_buckets={output_buckets}")
    if qa <= 0 or qb <= 0 or scale <= 0:
        raise ValueError(f"Invalid quantization params qa={qa}, qb={qb}, scale={scale}")
    if int(layout32.max()) >= input_buckets:
        raise ValueError(f"layout32 max bucket {int(layout32.max())} >= input_buckets {input_buckets}")


@dataclass
class NNUENetwork:
    """In-memory container holding C-contiguous int16 SCReLU weights and header metadata."""

    version: int
    input_buckets: int
    hidden_size: int
    output_buckets: int
    qa: int
    qb: int
    scale: int
    flags: int
    layout32: np.ndarray
    kb_map64: np.ndarray
    l0w: np.ndarray
    l0b: np.ndarray
    l1w: np.ndarray
    l1b: np.ndarray
    sha256: str
    source_path: str = ""
    is_fallback: bool = False
    kb_hm_map64: np.ndarray = None
    out_bucket_lut: np.ndarray = None
    l0w_wk: np.ndarray = None
    l0w_bk: np.ndarray = None
    xor_wk: np.ndarray = None
    xor_bk: np.ndarray = None
    finny_slots_per_persp: int = 0
    needs_king_refresh: bool = False
    l1w_fits_madd16: bool = False
    is_standard_quant: bool = False
    div_qa_m: int = 0
    div_qa_s: int = -1
    div_qab_m: int = 0
    div_qab_s: int = -1

    def __post_init__(self) -> None:
        hm = (int(self.flags) & NNUE_FLAG_HORIZONTAL_MIRROR) != 0
        self.needs_king_refresh = (int(self.input_buckets) > 1) or hm
        self.finny_slots_per_persp = (int(self.input_buckets) * (2 if hm else 1)) if self.needs_king_refresh else 0
        hl = int(self.hidden_size)
        base_l0w = int(self.l0w.ctypes.data)
        row_stride_kb = 768 * hl * 2
        kb_hm = np.zeros(64, dtype=np.uint8)
        l0w_wk = np.zeros(64, dtype=np.int64)
        l0w_bk = np.zeros(64, dtype=np.int64)
        xor_wk = np.zeros(64, dtype=np.uint8)
        xor_bk = np.zeros(64, dtype=np.uint8)
        for sq in range(64):
            kb_w = int(self.kb_map64[sq])
            if hm:
                flip = 1 if (sq & 7) > 3 else 0
                kb_hm[sq] = np.uint8((kb_w << 1) | flip)
            else:
                kb_hm[sq] = np.uint8(kb_w)
            flip_w = 7 if (hm and (sq & 7) > 3) else 0
            l0w_wk[sq] = np.int64(base_l0w + kb_w * row_stride_kb)
            xor_wk[sq] = np.uint8(flip_w)
            sq_b = sq ^ 56
            kb_b = int(self.kb_map64[sq_b])
            flip_b = 7 if (hm and (sq_b & 7) > 3) else 0
            l0w_bk[sq] = np.int64(base_l0w + kb_b * row_stride_kb)
            xor_bk[sq] = np.uint8(56 ^ flip_b)
        self.kb_hm_map64 = np.ascontiguousarray(kb_hm, dtype=np.uint8)
        self.l0w_wk = np.ascontiguousarray(l0w_wk, dtype=np.int64)
        self.l0w_bk = np.ascontiguousarray(l0w_bk, dtype=np.int64)
        self.xor_wk = np.ascontiguousarray(xor_wk, dtype=np.uint8)
        self.xor_bk = np.ascontiguousarray(xor_bk, dtype=np.uint8)

        ob = int(self.output_buckets)
        divisor = (32 + ob - 1) // ob
        ob_lut = np.zeros(65, dtype=np.uint8)
        for pc in range(65):
            b = (pc - 2) // divisor if pc > 2 else 0
            if b >= ob:
                b = ob - 1
            ob_lut[pc] = np.uint8(b)
        self.out_bucket_lut = np.ascontiguousarray(ob_lut, dtype=np.uint8)

        self.l1w_fits_madd16 = (0 < int(self.qa) <= 255) and (int(np.max(np.abs(self.l1w.astype(np.int32)))) <= 128)
        self.is_standard_quant = (int(self.qa) == DEFAULT_QA and int(self.qb) == DEFAULT_QB and int(self.scale) == DEFAULT_SCALE)
        self.div_qa_m, self.div_qa_s = make_fast_div_params(int(self.qa))
        self.div_qab_m, self.div_qab_s = make_fast_div_params(int(self.qa) * int(self.qb))

    def summary(self) -> str:
        hm = "hm" if (self.flags & NNUE_FLAG_HORIZONTAL_MIRROR) else "plain"
        kind = "fallback" if self.is_fallback else (os.path.basename(self.source_path) or "memory")
        return (
            f"SCReLU({self.input_buckets}x768->{self.hidden_size})x2->{self.output_buckets} "
            f"[{hm}, QA={self.qa}, QB={self.qb}, SCALE={self.scale}, src={kind}]"
        )


def make_nnue_network(
    l0w: np.ndarray,
    l0b: np.ndarray,
    l1w: np.ndarray,
    l1b: np.ndarray,
    *,
    input_buckets: int = 1,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    output_buckets: int = DEFAULT_OUTPUT_BUCKETS,
    qa: int = DEFAULT_QA,
    qb: int = DEFAULT_QB,
    scale: int = DEFAULT_SCALE,
    flags: int = 0,
    layout32=None,
    source_path: str = "",
    is_fallback: bool = False,
) -> NNUENetwork:
    """Validate shapes, coerce contiguous little-endian int16 arrays, and build an NNUENetwork."""
    lay = STAGE1_LAYOUT32.copy() if layout32 is None else np.ascontiguousarray(layout32, dtype=np.uint8)
    _validate_shapes(input_buckets, hidden_size, output_buckets, qa, qb, scale, lay)
    l0w_c = np.ascontiguousarray(l0w, dtype=np.int16)
    l0b_c = np.ascontiguousarray(l0b, dtype=np.int16)
    l1w_c = np.ascontiguousarray(l1w, dtype=np.int16)
    l1b_c = np.ascontiguousarray(l1b, dtype=np.int16)
    if l0w_c.shape != (input_buckets * 768, hidden_size):
        raise ValueError(f"l0w shape {l0w_c.shape} != {(input_buckets * 768, hidden_size)}")
    if l0b_c.shape != (hidden_size,):
        raise ValueError(f"l0b shape {l0b_c.shape} != {(hidden_size,)}")
    if l1w_c.shape != (output_buckets, 2 * hidden_size):
        raise ValueError(f"l1w shape {l1w_c.shape} != {(output_buckets, 2 * hidden_size)}")
    if l1b_c.shape != (output_buckets,):
        raise ValueError(f"l1b shape {l1b_c.shape} != {(output_buckets,)}")
    digest = hashlib.sha256(_compute_payload_bytes(l0w_c, l0b_c, l1w_c, l1b_c)).hexdigest()
    return NNUENetwork(
        version=NNUE_FORMAT_VERSION,
        input_buckets=int(input_buckets),
        hidden_size=int(hidden_size),
        output_buckets=int(output_buckets),
        qa=int(qa),
        qb=int(qb),
        scale=int(scale),
        flags=int(flags),
        layout32=lay,
        kb_map64=expand_layout32_to_64(lay),
        l0w=l0w_c,
        l0b=l0b_c,
        l1w=l1w_c,
        l1b=l1b_c,
        sha256=digest,
        source_path=str(source_path),
        is_fallback=bool(is_fallback),
    )


def save_nnue_network(path: str | os.PathLike, net: NNUENetwork) -> str:
    """Write a self-describing 128-byte header + contiguous int16 payload to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _compute_payload_bytes(net.l0w, net.l0b, net.l1w, net.l1b)
    digest_bytes = hashlib.sha256(payload).digest()
    header = struct.pack(
        NNUE_HEADER_FMT,
        NNUE_MAGIC,
        int(net.version),
        int(net.input_buckets),
        int(net.hidden_size),
        int(net.output_buckets),
        int(net.qa),
        int(net.qb),
        int(net.scale),
        int(net.flags),
        np.ascontiguousarray(net.layout32, dtype=np.uint8).tobytes(),
        digest_bytes,
        b"\x00" * 24,
    )
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(payload)
    return str(out_path)


def load_nnue_network(path: str | os.PathLike) -> NNUENetwork:
    """Load and SHA-256 verify a self-describing net.nnue file."""
    in_path = Path(path)
    data = in_path.read_bytes()
    if len(data) < NNUE_HEADER_SIZE:
        raise ValueError(f"{in_path}: file too small ({len(data)} < {NNUE_HEADER_SIZE})")
    magic, version, kb, hl, ob, qa, qb, scale, flags, layout32_bytes, expected_sha, _ = struct.unpack(
        NNUE_HEADER_FMT, data[:NNUE_HEADER_SIZE]
    )
    if magic != NNUE_MAGIC:
        raise ValueError(f"{in_path}: bad magic {magic!r} != {NNUE_MAGIC!r}")
    if version != NNUE_FORMAT_VERSION:
        raise ValueError(f"{in_path}: unsupported version {version}")
    layout32 = np.frombuffer(layout32_bytes, dtype=np.uint8).copy()
    _validate_shapes(kb, hl, ob, qa, qb, scale, layout32)

    n_l0w = kb * 768 * hl
    n_l0b = hl
    n_l1w = ob * 2 * hl
    n_l1b = ob
    expected_bytes = (n_l0w + n_l0b + n_l1w + n_l1b) * 2
    payload = data[NNUE_HEADER_SIZE:]
    if len(payload) != expected_bytes:
        raise ValueError(f"{in_path}: payload size {len(payload)} != expected {expected_bytes}")
    actual_sha = hashlib.sha256(payload).digest()
    if actual_sha != expected_sha:
        raise ValueError(f"{in_path}: payload SHA-256 mismatch (corrupted or tampered file)")

    arr = np.frombuffer(payload, dtype="<i2").astype(np.int16, copy=True)
    off = 0
    l0w = np.ascontiguousarray(arr[off : off + n_l0w].reshape((kb * 768, hl)))
    off += n_l0w
    l0b = np.ascontiguousarray(arr[off : off + n_l0b])
    off += n_l0b
    l1w = np.ascontiguousarray(arr[off : off + n_l1w].reshape((ob, 2 * hl)))
    off += n_l1w
    l1b = np.ascontiguousarray(arr[off : off + n_l1b])
    return NNUENetwork(
        version=int(version),
        input_buckets=int(kb),
        hidden_size=int(hl),
        output_buckets=int(ob),
        qa=int(qa),
        qb=int(qb),
        scale=int(scale),
        flags=int(flags),
        layout32=layout32,
        kb_map64=expand_layout32_to_64(layout32),
        l0w=l0w,
        l0b=l0b,
        l1w=l1w,
        l1b=l1b,
        sha256=actual_sha.hex(),
        source_path=str(in_path),
        is_fallback=False,
    )


def pack_bullet_quantised_bin(
    bullet_bin_path: str | os.PathLike,
    out_nnue_path: str | os.PathLike,
    *,
    input_buckets: int = 1,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    output_buckets: int = DEFAULT_OUTPUT_BUCKETS,
    qa: int = DEFAULT_QA,
    qb: int = DEFAULT_QB,
    scale: int = DEFAULT_SCALE,
    flags: int = 0,
    layout32=None,
) -> NNUENetwork:
    """Wrap Bullet's raw quantised.bin tensor dump in a validated self-describing net.nnue file."""
    lay = STAGE1_LAYOUT32.copy() if layout32 is None else np.ascontiguousarray(layout32, dtype=np.uint8)
    _validate_shapes(input_buckets, hidden_size, output_buckets, qa, qb, scale, lay)
    raw = Path(bullet_bin_path).read_bytes()
    n_l0w = input_buckets * 768 * hidden_size
    n_l0b = hidden_size
    n_l1w = output_buckets * 2 * hidden_size
    n_l1b = output_buckets
    expected_bytes = (n_l0w + n_l0b + n_l1w + n_l1b) * 2
    if len(raw) < expected_bytes:
        raise ValueError(f"{bullet_bin_path}: truncated ({len(raw)} < {expected_bytes} bytes)")
    if len(raw) > expected_bytes:
        trailing = raw[expected_bytes:]
        bullet_pad = (b"bullet" * ((len(trailing) + 5) // 6))[: len(trailing)]
        is_valid_pad = len(trailing) < 64 and (not any(trailing) or trailing == bullet_pad)
        if not is_valid_pad:
            raise ValueError(
                f"{bullet_bin_path}: unexpected trailing size {len(trailing)} bytes "
                f"(expected {expected_bytes} bytes for KB={input_buckets}, HL={hidden_size}, OB={output_buckets})"
            )
    arr = np.frombuffer(raw[:expected_bytes], dtype="<i2").astype(np.int16, copy=True)
    off = 0
    l0w = arr[off : off + n_l0w].reshape((input_buckets * 768, hidden_size))
    off += n_l0w
    l0b = arr[off : off + n_l0b]
    off += n_l0b
    l1w = arr[off : off + n_l1w].reshape((output_buckets, 2 * hidden_size))
    off += n_l1w
    l1b = arr[off : off + n_l1b]
    net = make_nnue_network(
        l0w, l0b, l1w, l1b,
        input_buckets=input_buckets,
        hidden_size=hidden_size,
        output_buckets=output_buckets,
        qa=qa,
        qb=qb,
        scale=scale,
        flags=flags,
        layout32=lay,
        source_path=str(out_nnue_path),
    )
    save_nnue_network(out_nnue_path, net)
    return net


def create_fallback_network(hidden_size: int = DEFAULT_HIDDEN_SIZE, output_buckets: int = DEFAULT_OUTPUT_BUCKETS) -> NNUENetwork:
    """Build a deterministic linear-material SCReLU network used when no trained net.nnue is present.

    Places 5 balanced neurons around bias=128 so (128+d)^2 - (128-d)^2 = 512*d is
    strictly linear in material delta and perfectly color-symmetric.
    """
    l0w = np.zeros((768, hidden_size), dtype=np.int16)
    l0b = np.zeros((hidden_size,), dtype=np.int16)
    l1w = np.zeros((output_buckets, 2 * hidden_size), dtype=np.int16)
    l1b = np.zeros((output_buckets,), dtype=np.int16)
    mat_vals = (3, 10, 10, 15, 27, 0)
    for n in range(5):
        l0b[n] = 128
        for pt, val in enumerate(mat_vals):
            if val:
                l0w[pt * 64 : (pt + 1) * 64, n] = val
                l0w[384 + pt * 64 : 384 + (pt + 1) * 64, n] = -val
        l1w[:, n] = 127
        l1w[:, hidden_size + n] = -127
    # Gentle centralization bonus on neuron 5 (linear around bias=128).
    l0b[5] = 128
    for sq in range(64):
        r, f = sq >> 3, sq & 7
        dist_center = abs(2 * r - 7) + abs(2 * f - 7)
        bonus = max(0, (14 - dist_center) // 4)
        for pt in (0, 1, 2):
            l0w[pt * 64 + sq, 5] = bonus
            l0w[384 + pt * 64 + sq, 5] = -bonus
    l1w[:, 5] = 24
    l1w[:, hidden_size + 5] = -24
    return make_nnue_network(
        l0w, l0b, l1w, l1b,
        input_buckets=1,
        hidden_size=hidden_size,
        output_buckets=output_buckets,
        qa=DEFAULT_QA,
        qb=DEFAULT_QB,
        scale=DEFAULT_SCALE,
        flags=0,
        layout32=STAGE1_LAYOUT32,
        source_path="",
        is_fallback=True,
    )


def create_random_network(
    input_buckets: int = 1,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    output_buckets: int = DEFAULT_OUTPUT_BUCKETS,
    flags: int = 0,
    layout32=None,
    seed: int = 42,
) -> NNUENetwork:
    """Create a random quantized network inside safe Bullet ranges for unit tests."""
    rng = np.random.default_rng(seed)
    l0w = rng.integers(-200, 201, size=(input_buckets * 768, hidden_size), dtype=np.int16)
    l0b = rng.integers(-200, 201, size=(hidden_size,), dtype=np.int16)
    l1w = rng.integers(-127, 128, size=(output_buckets, 2 * hidden_size), dtype=np.int16)
    l1b = rng.integers(-2000, 2001, size=(output_buckets,), dtype=np.int16)
    return make_nnue_network(
        l0w, l0b, l1w, l1b,
        input_buckets=input_buckets,
        hidden_size=hidden_size,
        output_buckets=output_buckets,
        qa=DEFAULT_QA,
        qb=DEFAULT_QB,
        scale=DEFAULT_SCALE,
        flags=flags,
        layout32=layout32,
    )


_ACTIVE_NETWORK: NNUENetwork | None = None


def set_active_network(net: NNUENetwork) -> NNUENetwork:
    """Set the module-level default NNUENetwork used by new SearchContexts."""
    global _ACTIVE_NETWORK
    _ACTIVE_NETWORK = net
    return net


def load_active_network(path: str | os.PathLike | None = None) -> NNUENetwork:
    """Load net.nnue from explicit path, CHESS_NNUE_EVAL_FILE, or default path; fallback safely."""
    env_path = os.environ.get("CHESS_NNUE_EVAL_FILE", "").strip()
    target = str(path).strip() if path else (env_path or DEFAULT_WEIGHTS_PATH)
    if target and os.path.isfile(target):
        net = load_nnue_network(target)
        log_info(f"Loaded NNUE: {net.summary()}")
        return set_active_network(net)
    if path:
        raise FileNotFoundError(f"NNUE weights file not found: {target}")
    net = create_fallback_network()
    log_info(f"NNUE weights not found at {target}; using built-in material fallback: {net.summary()}")
    return set_active_network(net)


def get_active_network() -> NNUENetwork:
    """Return the active default NNUENetwork, loading lazily once."""
    if _ACTIVE_NETWORK is None:
        return load_active_network()
    return _ACTIVE_NETWORK


def _trunc_div_py(a: int, b: int) -> int:
    return (a // b) if a >= 0 else -((-a) // b)


def _piece_feature_index_py(persp: int, p_idx: int, sq: int, flip_h: int, kb_off: int) -> int:
    pt = p_idx if p_idx < 6 else (p_idx - 6)
    is_opp = (0 if p_idx < 6 else 1) if persp == 0 else (1 if p_idx < 6 else 0)
    sq_o = sq if persp == 0 else (sq ^ 56)
    return kb_off + is_opp * 384 + pt * 64 + (sq_o ^ flip_h)


def evaluate_numpy_reference(piece_bbs, side_to_move: int, net: NNUENetwork) -> int:
    """Pure Python/NumPy reference SCReLU forward pass (exact int64 math, before rule50 damping)."""
    wk_bb = int(piece_bbs[5])
    bk_bb = int(piece_bbs[11])
    wk_sq = (wk_bb & -wk_bb).bit_length() - 1 if wk_bb else 0
    bk_sq = (bk_bb & -bk_bb).bit_length() - 1 if bk_bb else 0
    hm = (net.flags & NNUE_FLAG_HORIZONTAL_MIRROR) != 0

    acc = np.empty((2, net.hidden_size), dtype=np.int16)
    piece_count = 0
    for persp, ksq_o in ((0, wk_sq), (1, bk_sq ^ 56)):
        flip_h = 7 if (hm and (ksq_o & 7) > 3) else 0
        kb_off = int(net.kb_map64[ksq_o]) * 768
        vec = net.l0b.astype(np.int64).copy()
        for p_idx in range(12):
            bb = int(piece_bbs[p_idx])
            if persp == 0:
                piece_count += bb.bit_count()
            while bb:
                lsb = bb & -bb
                sq = lsb.bit_length() - 1
                feat = _piece_feature_index_py(persp, p_idx, sq, flip_h, kb_off)
                vec += net.l0w[feat].astype(np.int64)
                bb ^= lsb
        acc[persp] = vec.astype(np.int16)

    ob = net.output_buckets
    divisor = (32 + ob - 1) // ob
    bucket = max(0, min(ob - 1, (piece_count - 2) // divisor))
    stm = int(side_to_move)
    ntm = stm ^ 1
    hl = net.hidden_size
    c_stm = np.clip(acc[stm].astype(np.int64), 0, net.qa)
    c_ntm = np.clip(acc[ntm].astype(np.int64), 0, net.qa)
    w_stm = net.l1w[bucket, :hl].astype(np.int64)
    w_ntm = net.l1w[bucket, hl:].astype(np.int64)
    dot = int(np.sum(c_stm * w_stm * c_stm) + np.sum(c_ntm * w_ntm * c_ntm))
    raw = _trunc_div_py(dot, net.qa) + int(net.l1b[bucket])
    return _trunc_div_py(raw * net.scale, net.qa * net.qb)


@intrinsic
def _stack_i64_64(typingctx):
    """Allocate a thread-safe 64-element int64 array on the function entry stack (zero NRT/heap)."""
    sig = _nb_types.int64()

    def codegen(context, builder, sig, args):
        i64 = _ir.IntType(64)
        with builder.goto_entry_block():
            arr_ptr = builder.alloca(i64, size=64, name="nnue_row_ptrs")
        return builder.ptrtoint(arr_ptr, i64)

    return sig, codegen


@numba.njit(cache=True, inline='always')
def _trunc_div_i64(a, b):
    a64, b64 = np.int64(a), np.int64(b)
    if a64 >= np.int64(0):
        return a64 // b64
    return -((-a64) // b64)


@numba.njit(cache=True, inline='always')
def _nnue_feature_idx(persp, raw_feat, flip_h, kb_off):
    p_idx = raw_feat >> 6
    sq = raw_feat & 63
    pt = p_idx if p_idx < 6 else (p_idx - 6)
    is_opp = (0 if p_idx < 6 else 1) if persp == 0 else (1 if p_idx < 6 else 0)
    sq_o = sq if persp == 0 else (sq ^ 56)
    return kb_off + is_opp * 384 + pt * 64 + (sq_o ^ flip_h)


@numba.njit(cache=True, inline='always')
def _nnue_persp_setup_fast(pb_ptr, persp, ptrs):
    """Return (l0w_kb_base_ptr, sq_xor) using precomputed king-square LUTs."""
    flags = int(ptrs[RP_NNUE_FLAGS])
    if (flags & NNUE_RFLAG_KING_REFRESH) == 0:
        return ptrs[RP_NNUE_L0W], (0 if persp == 0 else 56)
    piece_bbs = _pb(pb_ptr)
    kbb = piece_bbs[5] if persp == 0 else piece_bbs[11]
    ksq = int(get_lsb_index(kbb)) if kbb else 0
    if persp == 0:
        return int_to_ptr(ptrs[RP_NNUE_L0W_WK], np.int64)[ksq], int(int_to_ptr(ptrs[RP_NNUE_XOR_WK], np.uint8)[ksq])
    return int_to_ptr(ptrs[RP_NNUE_L0W_BK], np.int64)[ksq], int(int_to_ptr(ptrs[RP_NNUE_XOR_BK], np.uint8)[ksq])


@numba.njit(cache=True, inline='always')
def _feat_row_ptr(l0w_kb, persp, raw_feat, sq_xor, row_bytes):
    if persp == 0:
        return l0w_kb + np.int64(raw_feat ^ sq_xor) * row_bytes
    swapped = (raw_feat + 384) if raw_feat < 384 else (raw_feat - 384)
    return l0w_kb + np.int64(swapped ^ sq_xor) * row_bytes


@numba.njit(cache=True, inline='always')
def _decode_dirty_u64(entry):
    """Decode an 8-byte packed NnueDirtyEntry uint64 into (n_rem, n_add, rem0, rem1, add0, add1, kflags)."""
    e = np.uint64(entry)
    move = np.uint16(e & np.uint64(0xFFFF))
    piece12 = np.int64((e >> np.uint64(16)) & np.uint64(0xFF))
    cap_u8 = np.int64((e >> np.uint64(24)) & np.uint64(0xFF))
    cpt = np.int64(-1) if cap_u8 == np.int64(0xFF) else cap_u8
    kflags = np.int64((e >> np.uint64(32)) & np.uint64(0xFF))
    from_sq = np.int64(get_from_square(move))
    to_sq = np.int64(get_to_square(move))
    flag = np.int64(get_special_move_flag(move))
    base = piece12 << np.int64(6)
    side_before = np.int64(1) if piece12 >= np.int64(6) else np.int64(0)
    opp_base0 = np.int64(0) if side_before == np.int64(1) else np.int64(384)
    n_rem = np.int64(1)
    n_add = np.int64(1)
    rem0 = base + from_sq
    rem1 = np.int64(0)
    add0 = base + to_sq
    add1 = np.int64(0)
    if flag == np.int64(0):
        if cpt >= np.int64(0):
            n_rem = np.int64(2)
            rem1 = opp_base0 + (cpt << np.int64(6)) + to_sq
    elif flag == np.int64(SPECIAL_MOVE_FLAG_PROMOTION):
        promo_pt = np.int64(get_promotion_piece(move)) + np.int64(1)
        own_base0 = np.int64(384) if side_before == np.int64(1) else np.int64(0)
        rem0 = own_base0 + from_sq
        add0 = own_base0 + (promo_pt << np.int64(6)) + to_sq
        if cpt >= np.int64(0):
            n_rem = np.int64(2)
            rem1 = opp_base0 + (cpt << np.int64(6)) + to_sq
    elif flag == np.int64(SPECIAL_MOVE_FLAG_EN_PASSANT):
        cap_pawn_sq = to_sq + (np.int64(8) if side_before == np.int64(1) else np.int64(-8))
        n_rem = np.int64(2)
        rem1 = opp_base0 + cap_pawn_sq
    elif flag == np.int64(SPECIAL_MOVE_FLAG_CASTLING):
        ks = to_sq > from_sq
        r_from = (np.int64(63) if ks else np.int64(56)) if side_before == np.int64(1) else (np.int64(7) if ks else np.int64(0))
        r_to = (np.int64(61) if ks else np.int64(59)) if side_before == np.int64(1) else (np.int64(5) if ks else np.int64(3))
        r_base = (np.int64(384) if side_before == np.int64(1) else np.int64(0)) + np.int64(3 << 6)
        n_rem = np.int64(2)
        n_add = np.int64(2)
        rem1 = r_base + r_from
        add1 = r_base + r_to
    return n_rem, n_add, rem0, rem1, add0, add1, kflags


@numba.njit(cache=True, inline='always')
def nnue_record_move_dirty_raw(gs_ptr, move, moved_pt, cap_pt, ply, ctx_ptr):
    """Record an 8-byte packed move diff with same-(kb,hm) king-bucket skip and invalidate ply+1."""
    ptrs = _ptrs(ctx_ptr)
    side_before = 1 - int(_gs(gs_ptr)[0])
    mpt = int(moved_pt)
    cpt = int(cap_pt)
    kflags = 0
    if mpt == 5 and (int(ptrs[RP_NNUE_FLAGS]) & NNUE_RFLAG_KING_REFRESH) != 0:
        from_sq = np.int64(get_from_square(move))
        to_sq = np.int64(get_to_square(move))
        f_o = from_sq if side_before == 0 else (from_sq ^ np.int64(56))
        t_o = to_sq if side_before == 0 else (to_sq ^ np.int64(56))
        kb_hm = int_to_ptr(ptrs[RP_NNUE_KBHM], np.uint8)
        if kb_hm[f_o] != kb_hm[t_o]:
            kflags = 1 if side_before == 0 else 2
    piece12 = side_before * 6 + mpt
    cap_u8 = 0xFF if cpt < 0 else (cpt & 0xFF)
    packed = (
        np.uint64(np.uint16(move))
        | (np.uint64(piece12) << np.uint64(16))
        | (np.uint64(cap_u8) << np.uint64(24))
        | (np.uint64(kflags) << np.uint64(32))
    )
    int_to_ptr(ptrs[RP_NNUE_DIRTY], np.uint64)[ply + 1] = packed
    int_to_ptr(ptrs[RP_NNUE_VALID], np.uint8)[ply + 1] = np.uint8(0)


@numba.njit(cache=True, inline='always')
def nnue_record_null_dirty_raw(ply, ctx_ptr):
    """Record a null-move alias marker into nnue_dirty[ply + 1] and invalidate accumulator."""
    ptrs = _ptrs(ctx_ptr)
    int_to_ptr(ptrs[RP_NNUE_DIRTY], np.uint64)[ply + 1] = np.uint64(NNUE_DIRTY_NULL_FLAG) << np.uint64(32)
    int_to_ptr(ptrs[RP_NNUE_VALID], np.uint8)[ply + 1] = np.uint8(0)


@numba.njit(cache=True, inline='always')
def _copy_vec_i16(dst_ptr, src_ptr, hl, isa_tier):
    if hl == 512 and isa_tier >= NNUE_ISA_AVX512:
        _jit_avx512_copy_512(dst_ptr, src_ptr)
    elif isa_tier >= NNUE_ISA_AVX2:
        _simd_copy_i16(dst_ptr, src_ptr, hl)
    else:
        _scalar_copy_i16(dst_ptr, src_ptr, hl)


@numba.njit(cache=True, inline='always')
def _apply_1ply_vec_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, a1_ptr, n_rem, n_add, hl, isa_tier):
    if hl == 512 and isa_tier >= NNUE_ISA_AVX512:
        _jit_avx512_1ply_512(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, a1_ptr, n_rem, n_add)
    elif n_rem == 1 and n_add == 1:
        if isa_tier >= NNUE_ISA_AVX2:
            _simd_sub1_add1_i16(dst_ptr, src_ptr, r0_ptr, a0_ptr, hl)
        else:
            _scalar_sub1_add1_i16(dst_ptr, src_ptr, r0_ptr, a0_ptr, hl)
    elif n_rem == 2 and n_add == 1:
        if isa_tier >= NNUE_ISA_AVX2:
            _simd_sub2_add1_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, hl)
        else:
            _scalar_sub2_add1_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, hl)
    else:
        if isa_tier >= NNUE_ISA_AVX2:
            _simd_sub2_add2_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, a1_ptr, hl)
        else:
            _scalar_sub2_add2_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, a1_ptr, hl)


@numba.njit(cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _finny_refresh_impl(pb_ptr, ply, persp, ptrs, w_ptr, do_screlu):
    """Finny-cached (or l0b) perspective refresh with optional fused AVX-512 SCReLU dot."""
    hl = np.int64(ptrs[RP_NNUE_HL])
    row_bytes = hl * np.int64(2)
    flags = int(ptrs[RP_NNUE_FLAGS])
    use_simd = (flags & NNUE_RFLAG_SIMD) != 0
    isa_tier = ((flags & NNUE_RFLAG_ISA_MASK) >> NNUE_RFLAG_ISA_SHIFT) if use_simd else 0
    needs_kr = (flags & NNUE_RFLAG_KING_REFRESH) != 0
    can_avx512_screlu = do_screlu and hl == 512 and isa_tier >= NNUE_ISA_AVX512 and (flags & NNUE_RFLAG_MADD16) != 0 and int(ptrs[RP_NNUE_QA]) == 255
    use_vnni = isa_tier == NNUE_ISA_AVX512VNNI

    dst_ptr = ptrs[RP_NNUE_ACC] + np.int64(int(ply) * 2 + int(persp)) * row_bytes
    l0b_ptr = ptrs[RP_NNUE_L0B]
    piece_bbs = _pb(pb_ptr)
    n_active = 0
    for pi in range(12):
        n_active += int(count_bits(piece_bbs[pi]))

    l0w_kb, sq_xor = _nnue_persp_setup_fast(pb_ptr, persp, ptrs)
    valid = int_to_ptr(ptrs[RP_NNUE_VALID], np.uint8)
    acc_slot = int_to_ptr(ptrs[RP_NNUE_ACC_SLOT], np.uint8)
    mask = np.uint8(1 << int(persp))
    dot = np.int64(0)

    if (not needs_kr) or n_active > 32:
        if hl == 512 and isa_tier >= NNUE_ISA_AVX512 and n_active <= 32:
            buf_p = _stack_i64_64()
            add_arr = int_to_ptr(buf_p + np.int64(256), np.int64)
            n_add = 0
            for p_idx in range(12):
                bb = piece_bbs[p_idx]
                if not bb:
                    continue
                p_chan = p_idx if persp == 0 else ((p_idx + 6) if p_idx < 6 else (p_idx - 6))
                p_base = p_chan * 64
                while bb:
                    sq = int(get_lsb_index(bb))
                    add_arr[n_add] = l0w_kb + np.int64(p_base + (sq ^ sq_xor)) * row_bytes
                    n_add += 1
                    bb &= bb - np.uint64(1)
            if can_avx512_screlu:
                dot = _jit_avx512_apply_diff_screlu_512(dst_ptr, np.int64(0), False, l0b_ptr, buf_p, np.int64(0), buf_p + np.int64(256), np.int64(n_add), w_ptr, use_vnni)
            else:
                _jit_avx512_apply_diff_512(dst_ptr, np.int64(0), False, l0b_ptr, buf_p, np.int64(0), buf_p + np.int64(256), np.int64(n_add))
        else:
            if use_simd:
                _simd_copy_i16(dst_ptr, l0b_ptr, hl)
            else:
                _scalar_copy_i16(dst_ptr, l0b_ptr, hl)
            for p_idx in range(12):
                bb = piece_bbs[p_idx]
                if not bb:
                    continue
                p_chan = p_idx if persp == 0 else ((p_idx + 6) if p_idx < 6 else (p_idx - 6))
                p_base = p_chan * 64
                while bb:
                    sq = int(get_lsb_index(bb))
                    rp = l0w_kb + np.int64(p_base + (sq ^ sq_xor)) * row_bytes
                    if use_simd:
                        _simd_add_i16(dst_ptr, rp, hl)
                    else:
                        _scalar_add_i16(dst_ptr, rp, hl)
                    bb &= bb - np.uint64(1)
        acc_slot[int(ply) * 2 + int(persp)] = np.uint8(ply)
        valid[ply] = np.uint8(valid[ply] | mask)
        return dot, can_avx512_screlu and (n_active <= 32)

    # Finny cache lookup keyed by (persp, kb_hm)
    kbb = piece_bbs[5] if persp == 0 else piece_bbs[11]
    ksq = np.int64(get_lsb_index(kbb)) if kbb else np.int64(0)
    ksq_o = ksq if persp == 0 else (ksq ^ np.int64(56))
    kb_hm = int_to_ptr(ptrs[RP_NNUE_KBHM], np.uint8)
    slot = int(persp) * int(ptrs[RP_NNUE_FINNY_SLOTS]) + int(kb_hm[ksq_o])
    f_acc_ptr = ptrs[RP_NNUE_FINNY_ACC] + np.int64(slot) * row_bytes
    f_pcs = int_to_ptr(ptrs[RP_NNUE_FINNY_PCS] + np.int64(slot) * np.int64(96), np.uint64)

    buf_p = _stack_i64_64()
    rem_arr = int_to_ptr(buf_p, np.int64)
    add_arr = int_to_ptr(buf_p + np.int64(256), np.int64)
    n_rem = 0
    n_add = 0
    rebuild = False
    for p_idx in range(12):
        old_bb = f_pcs[p_idx]
        new_bb = piece_bbs[p_idx]
        diff = old_bb ^ new_bb
        if not diff:
            continue
        if n_rem + n_add + int(count_bits(diff)) >= n_active:
            rebuild = True
            break
        p_chan = p_idx if persp == 0 else ((p_idx + 6) if p_idx < 6 else (p_idx - 6))
        p_base = p_chan * 64
        r = diff & old_bb
        while r:
            sq = int(get_lsb_index(r))
            rem_arr[n_rem] = l0w_kb + np.int64(p_base + (sq ^ sq_xor)) * row_bytes
            n_rem += 1
            r &= r - np.uint64(1)
        a = diff & new_bb
        while a:
            sq = int(get_lsb_index(a))
            add_arr[n_add] = l0w_kb + np.int64(p_base + (sq ^ sq_xor)) * row_bytes
            n_add += 1
            a &= a - np.uint64(1)

    fused_done = False
    if (not rebuild) and n_rem == 0 and n_add == 0:
        _copy_vec_i16(dst_ptr, f_acc_ptr, hl, isa_tier)
        if can_avx512_screlu:
            dot = _jit_avx512_dot_half_512(f_acc_ptr, w_ptr, np.int64(255), use_vnni)
            fused_done = True
    else:
        if rebuild:
            n_rem = 0
            n_add = 0
            for p_idx in range(12):
                bb = piece_bbs[p_idx]
                if not bb:
                    continue
                p_chan = p_idx if persp == 0 else ((p_idx + 6) if p_idx < 6 else (p_idx - 6))
                p_base = p_chan * 64
                while bb:
                    sq = int(get_lsb_index(bb))
                    add_arr[n_add] = l0w_kb + np.int64(p_base + (sq ^ sq_xor)) * row_bytes
                    n_add += 1
                    bb &= bb - np.uint64(1)
            base_in = l0b_ptr
        else:
            base_in = f_acc_ptr

        if hl == 512 and isa_tier >= NNUE_ISA_AVX512:
            if can_avx512_screlu:
                dot = _jit_avx512_apply_diff_screlu_512(dst_ptr, f_acc_ptr, True, base_in, buf_p, np.int64(n_rem), buf_p + np.int64(256), np.int64(n_add), w_ptr, use_vnni)
                fused_done = True
            else:
                _jit_avx512_apply_diff_512(dst_ptr, f_acc_ptr, True, base_in, buf_p, np.int64(n_rem), buf_p + np.int64(256), np.int64(n_add))
        elif isa_tier >= NNUE_ISA_AVX2:
            _simd_apply_diff_rows_generic(dst_ptr, f_acc_ptr, True, base_in, buf_p, np.int64(n_rem), buf_p + np.int64(256), np.int64(n_add), hl)
        else:
            _scalar_copy_i16(dst_ptr, base_in, hl)
            dst_i16 = int_to_ptr(dst_ptr, np.int16)
            for f in range(n_rem):
                rp = int_to_ptr(rem_arr[f], np.int16)
                for i in range(hl):
                    dst_i16[i] = np.int16(dst_i16[i] - rp[i])
            for f in range(n_add):
                _scalar_add_i16(dst_ptr, add_arr[f], hl)
            _scalar_copy_i16(f_acc_ptr, dst_ptr, hl)
        for p_idx in range(12):
            f_pcs[p_idx] = piece_bbs[p_idx]

    acc_slot[int(ply) * 2 + int(persp)] = np.uint8(ply)
    valid[ply] = np.uint8(valid[ply] | mask)
    return dot, fused_done


_REFRESH_ARGS = (numba.int64, numba.int32, numba.int32, numba.int64)
_call_refresh_persp_sym = make_direct_sym_caller("nnue_fn_refresh_persp", numba.void, _REFRESH_ARGS)


@njit_sig(numba.void(*_REFRESH_ARGS), fn_sym="nnue_fn_refresh_persp", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _nnue_refresh_perspective_raw(pb_ptr, ply, persp, ctx_ptr):
    """Full (Finny-cached) refresh of one perspective accumulator at ply."""
    _finny_refresh_impl(pb_ptr, int(ply), int(persp), _ptrs(ctx_ptr), np.int64(0), False)


_INIT_ROOT_ARGS = (numba.int64, numba.int64)
_call_init_root_sym = make_direct_sym_caller("nnue_fn_init_root", numba.void, _INIT_ROOT_ARGS)


@njit_sig(numba.void(*_INIT_ROOT_ARGS), fn_sym="nnue_fn_init_root", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def nnue_init_root_raw(pb_ptr, ctx_ptr):
    """Initialize both perspectives of the root accumulator (ply=0) cleanly via Finny cache."""
    ptrs = _ptrs(ctx_ptr)
    valid = int_to_ptr(ptrs[RP_NNUE_VALID], np.uint8)
    acc_slot = int_to_ptr(ptrs[RP_NNUE_ACC_SLOT], np.uint8)
    valid[0] = np.uint8(0)
    acc_slot[0] = np.uint8(0)
    acc_slot[1] = np.uint8(0)
    _finny_refresh_impl(pb_ptr, 0, 0, ptrs, np.int64(0), False)
    _finny_refresh_impl(pb_ptr, 0, 1, ptrs, np.int64(0), False)


@numba.njit(cache=True, inline='always')
def _ensure_one_persp_inline(pb_ptr, ply_i, persp, ptrs, w_ptr, try_fuse_screlu):
    """Ensure perspective `persp` at `ply_i`; optionally fuse final op into SCReLU dot.

    Returns (acc_ptr, dot64, fused_done).
    """
    hl = np.int64(ptrs[RP_NNUE_HL])
    row_bytes = hl * np.int64(2)
    acc_base = ptrs[RP_NNUE_ACC]
    valid = int_to_ptr(ptrs[RP_NNUE_VALID], np.uint8)
    acc_slot = int_to_ptr(ptrs[RP_NNUE_ACC_SLOT], np.uint8)
    dirty_u64 = int_to_ptr(ptrs[RP_NNUE_DIRTY], np.uint64)
    flags = int(ptrs[RP_NNUE_FLAGS])
    use_simd = (flags & NNUE_RFLAG_SIMD) != 0
    isa_tier = ((flags & NNUE_RFLAG_ISA_MASK) >> NNUE_RFLAG_ISA_SHIFT) if use_simd else 0
    needs_kr = (flags & NNUE_RFLAG_KING_REFRESH) != 0
    can_fuse = try_fuse_screlu and hl == 512 and isa_tier >= NNUE_ISA_AVX512 and (flags & NNUE_RFLAG_MADD16) != 0 and int(ptrs[RP_NNUE_QA]) == 255
    use_vnni = isa_tier == NNUE_ISA_AVX512VNNI

    mask = 1 << persp
    if (int(valid[ply_i]) & mask) != 0:
        slot = int(acc_slot[ply_i * 2 + persp])
        return acc_base + np.int64(slot * 2 + persp) * row_bytes, np.int64(0), False

    # Fast 1-ply null-move alias
    if ply_i > 0 and (int(valid[ply_i - 1]) & mask) != 0:
        e_top = dirty_u64[ply_i]
        kf_top = int((e_top >> np.uint64(32)) & np.uint64(0xFF))
        if (kf_top & NNUE_DIRTY_NULL_FLAG) != 0:
            src_slot = acc_slot[(ply_i - 1) * 2 + persp]
            acc_slot[ply_i * 2 + persp] = src_slot
            valid[ply_i] = np.uint8(valid[ply_i] | np.uint8(mask))
            return acc_base + np.int64(int(src_slot) * 2 + persp) * row_bytes, np.int64(0), False
        if (not needs_kr) or ((kf_top & mask) == 0):
            # Fast 1-ply incremental (fused directly into SCReLU when eligible!)
            l0w_kb, sq_xor = _nnue_persp_setup_fast(pb_ptr, persp, ptrs)
            n_rem, n_add, rem0, rem1, add0, add1, _ = _decode_dirty_u64(e_top)
            src_slot = int(acc_slot[(ply_i - 1) * 2 + persp])
            src_ptr = acc_base + np.int64(src_slot * 2 + persp) * row_bytes
            dst_ptr = acc_base + np.int64(ply_i * 2 + persp) * row_bytes
            r0_ptr = _feat_row_ptr(l0w_kb, persp, rem0, sq_xor, row_bytes)
            a0_ptr = _feat_row_ptr(l0w_kb, persp, add0, sq_xor, row_bytes)
            r1_ptr = _feat_row_ptr(l0w_kb, persp, rem1, sq_xor, row_bytes) if n_rem == 2 else np.int64(0)
            a1_ptr = _feat_row_ptr(l0w_kb, persp, add1, sq_xor, row_bytes) if n_add == 2 else np.int64(0)
            if can_fuse:
                dot = _jit_avx512_fused_1ply_half_512(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, a1_ptr, n_rem, n_add, w_ptr, use_vnni)
                acc_slot[ply_i * 2 + persp] = np.uint8(ply_i)
                valid[ply_i] = np.uint8(valid[ply_i] | np.uint8(mask))
                return dst_ptr, dot, True
            _apply_1ply_vec_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, a1_ptr, n_rem, n_add, hl, isa_tier)
            acc_slot[ply_i * 2 + persp] = np.uint8(ply_i)
            valid[ply_i] = np.uint8(valid[ply_i] | np.uint8(mask))
            return dst_ptr, np.int64(0), False

    # General walk-back to find clean ancestor or king-bucket change
    clean = ply_i - 1
    must_refresh = False
    while clean >= 0 and (int(valid[clean]) & mask) == 0:
        if needs_kr:
            kf_c = int((dirty_u64[clean] >> np.uint64(32)) & np.uint64(0xFF))
            if (kf_c & mask) != 0:
                must_refresh = True
                break
        clean -= 1
    if (not must_refresh) and needs_kr and clean >= 0:
        kf_t = int((dirty_u64[ply_i] >> np.uint64(32)) & np.uint64(0xFF))
        if (kf_t & mask) != 0:
            must_refresh = True

    if must_refresh or clean < 0:
        dot, fused_done = _finny_refresh_impl(pb_ptr, ply_i, persp, ptrs, w_ptr, can_fuse)
        return acc_base + np.int64(ply_i * 2 + persp) * row_bytes, dot, fused_done

    l0w_kb, sq_xor = _nnue_persp_setup_fast(pb_ptr, persp, ptrs)
    for p in range(clean + 1, ply_i + 1):
        ep = dirty_u64[p]
        kf_p = int((ep >> np.uint64(32)) & np.uint64(0xFF))
        if (kf_p & NNUE_DIRTY_NULL_FLAG) != 0:
            acc_slot[p * 2 + persp] = acc_slot[(p - 1) * 2 + persp]
        else:
            n_rem, n_add, rem0, rem1, add0, add1, _ = _decode_dirty_u64(ep)
            src_slot = int(acc_slot[(p - 1) * 2 + persp])
            src_ptr = acc_base + np.int64(src_slot * 2 + persp) * row_bytes
            dst_ptr = acc_base + np.int64(p * 2 + persp) * row_bytes
            r0_ptr = _feat_row_ptr(l0w_kb, persp, rem0, sq_xor, row_bytes)
            a0_ptr = _feat_row_ptr(l0w_kb, persp, add0, sq_xor, row_bytes)
            r1_ptr = _feat_row_ptr(l0w_kb, persp, rem1, sq_xor, row_bytes) if n_rem == 2 else np.int64(0)
            a1_ptr = _feat_row_ptr(l0w_kb, persp, add1, sq_xor, row_bytes) if n_add == 2 else np.int64(0)
            if p == ply_i and can_fuse:
                dot = _jit_avx512_fused_1ply_half_512(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, a1_ptr, n_rem, n_add, w_ptr, use_vnni)
                acc_slot[p * 2 + persp] = np.uint8(p)
                valid[p] = np.uint8(valid[p] | np.uint8(mask))
                return dst_ptr, dot, True
            _apply_1ply_vec_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, a1_ptr, n_rem, n_add, hl, isa_tier)
            acc_slot[p * 2 + persp] = np.uint8(p)
        valid[p] = np.uint8(valid[p] | np.uint8(mask))

    slot_end = int(acc_slot[ply_i * 2 + persp])
    return acc_base + np.int64(slot_end * 2 + persp) * row_bytes, np.int64(0), False


_ENSURE_ARGS = (numba.int64, numba.int32, numba.int64)
_call_ensure_acc_sym = make_direct_sym_caller("nnue_fn_ensure_acc", numba.void, _ENSURE_ARGS)


@njit_sig(numba.void(*_ENSURE_ARGS), fn_sym="nnue_fn_ensure_acc", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _nnue_ensure_accumulators_raw(pb_ptr, ply, ctx_ptr):
    """Materialize dirty lazy accumulator entries up to ply (Finny + zero-copy null aliasing)."""
    ptrs = _ptrs(ctx_ptr)
    ply_i = int(ply)
    if int(int_to_ptr(ptrs[RP_NNUE_VALID], np.uint8)[ply_i]) == 3:
        return
    _ensure_one_persp_inline(pb_ptr, ply_i, 0, ptrs, np.int64(0), False)
    _ensure_one_persp_inline(pb_ptr, ply_i, 1, ptrs, np.int64(0), False)


_FORWARD_ARGS = (numba.int64, numba.int64, numba.int64, numba.int32, numba.int64)
_call_nnue_forward_sym = make_direct_sym_caller("nnue_fn_forward", numba.int32, _FORWARD_ARGS)


@numba.njit(cache=True, inline='always')
def _nnue_forward_inline(pb_ptr, ob_ptr, gs_ptr, ply, ctx_ptr):
    """Fused lazy accumulator ensure + quantized SCReLU forward returning centipawns (0 hot idiv)."""
    ptrs = _ptrs(ctx_ptr)
    ply_i = int(ply)
    stm = int(_gs(gs_ptr)[0])
    ntm = stm ^ 1
    hl = np.int64(ptrs[RP_NNUE_HL])
    flags = int(ptrs[RP_NNUE_FLAGS])
    use_simd = (flags & NNUE_RFLAG_SIMD) != 0
    isa_tier = ((flags & NNUE_RFLAG_ISA_MASK) >> NNUE_RFLAG_ISA_SHIFT) if use_simd else 0
    madd16 = (flags & NNUE_RFLAG_MADD16) != 0
    std_quant = (flags & NNUE_RFLAG_STD_QUANT) != 0
    qa = np.int64(ptrs[RP_NNUE_QA])

    piece_count = int(count_bits(_ob(ob_ptr)[2]))
    bucket = int(int_to_ptr(ptrs[RP_NNUE_OB_LUT], np.uint8)[piece_count])

    row_bytes = hl * np.int64(2)
    w_stm_ptr = ptrs[RP_NNUE_L1W] + np.int64(bucket) * row_bytes * np.int64(2)
    w_ntm_ptr = w_stm_ptr + row_bytes

    valid = int_to_ptr(ptrs[RP_NNUE_VALID], np.uint8)
    acc_slot = int_to_ptr(ptrs[RP_NNUE_ACC_SLOT], np.uint8)
    acc_base = ptrs[RP_NNUE_ACC]
    fast_512_512 = hl == 512 and isa_tier >= NNUE_ISA_AVX512 and madd16
    use_vnni = isa_tier == NNUE_ISA_AVX512VNNI

    if int(valid[ply_i]) == 3:
        s_slot = int(acc_slot[ply_i * 2 + stm])
        n_slot = int(acc_slot[ply_i * 2 + ntm])
        stm_ptr = acc_base + np.int64(s_slot * 2 + stm) * row_bytes
        ntm_ptr = acc_base + np.int64(n_slot * 2 + ntm) * row_bytes
        if fast_512_512:
            dot64 = _jit_avx512_dot_both_512(stm_ptr, ntm_ptr, w_stm_ptr, w_ntm_ptr, qa, use_vnni, qa == 255)
        elif hl == 512 and isa_tier >= NNUE_ISA_AVX2 and madd16:
            dot64 = _jit_avx2_dot_both_512(stm_ptr, ntm_ptr, w_stm_ptr, w_ntm_ptr, qa, isa_tier == NNUE_ISA_AVXVNNI, qa == 255)
        elif use_simd:
            dot64 = _simd_screlu_dot_i16(stm_ptr, ntm_ptr, w_stm_ptr, w_ntm_ptr, hl, qa)
        else:
            dot64 = _scalar_screlu_dot_i16(stm_ptr, ntm_ptr, w_stm_ptr, w_ntm_ptr, hl, qa)
    elif fast_512_512 and qa == 255:
        stm_ptr, dot_s, fused_s = _ensure_one_persp_inline(pb_ptr, ply_i, stm, ptrs, w_stm_ptr, True)
        ntm_ptr, dot_n, fused_n = _ensure_one_persp_inline(pb_ptr, ply_i, ntm, ptrs, w_ntm_ptr, True)
        if fused_s and fused_n:
            dot64 = dot_s + dot_n
        elif fused_s:
            dot64 = dot_s + _jit_avx512_dot_half_512(ntm_ptr, w_ntm_ptr, qa, use_vnni)
        elif fused_n:
            dot64 = dot_n + _jit_avx512_dot_half_512(stm_ptr, w_stm_ptr, qa, use_vnni)
        else:
            dot64 = _jit_avx512_dot_both_512(stm_ptr, ntm_ptr, w_stm_ptr, w_ntm_ptr, qa, use_vnni, True)
    else:
        stm_ptr, _, _ = _ensure_one_persp_inline(pb_ptr, ply_i, stm, ptrs, np.int64(0), False)
        ntm_ptr, _, _ = _ensure_one_persp_inline(pb_ptr, ply_i, ntm, ptrs, np.int64(0), False)
        if fast_512_512:
            dot64 = _jit_avx512_dot_both_512(stm_ptr, ntm_ptr, w_stm_ptr, w_ntm_ptr, qa, use_vnni, qa == 255)
        elif hl == 512 and isa_tier >= NNUE_ISA_AVX2 and madd16:
            dot64 = _jit_avx2_dot_both_512(stm_ptr, ntm_ptr, w_stm_ptr, w_ntm_ptr, qa, isa_tier == NNUE_ISA_AVXVNNI, qa == 255)
        elif use_simd:
            dot64 = _simd_screlu_dot_i16(stm_ptr, ntm_ptr, w_stm_ptr, w_ntm_ptr, hl, qa)
        else:
            dot64 = _scalar_screlu_dot_i16(stm_ptr, ntm_ptr, w_stm_ptr, w_ntm_ptr, hl, qa)

    l1b = int_to_ptr(ptrs[RP_NNUE_L1B], np.int16)
    bias = np.int64(l1b[bucket])
    if std_quant:
        raw = fast_trunc_div_i64(dot64, _STD_DIV_255_M_U64, _STD_DIV_255_S_U64) + bias
        return np.int32(fast_trunc_div_i64(raw * np.int64(5), _STD_DIV_204_M_U64, _STD_DIV_204_S_U64))
    qa_s = ptrs[RP_NNUE_DIV_QA_S]
    if qa_s >= 0:
        raw = fast_trunc_div_i64(dot64, np.uint64(ptrs[RP_NNUE_DIV_QA_M]), np.uint64(qa_s)) + bias
    else:
        raw = _trunc_div_i64(dot64, qa) + bias
    scale = np.int64(ptrs[RP_NNUE_SCALE])
    qab_s = ptrs[RP_NNUE_DIV_QAB_S]
    if qab_s >= 0:
        return np.int32(fast_trunc_div_i64(raw * scale, np.uint64(ptrs[RP_NNUE_DIV_QAB_M]), np.uint64(qab_s)))
    return np.int32(_trunc_div_i64(raw * scale, qa * np.int64(ptrs[RP_NNUE_QB])))


@njit_sig(numba.int32(*_FORWARD_ARGS), fn_sym="nnue_fn_forward", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def nnue_forward_raw(pb_ptr, ob_ptr, gs_ptr, ply, ctx_ptr):
    """Exported nnue_fn_forward entry delegating to inlined _nnue_forward_inline."""
    return _nnue_forward_inline(pb_ptr, ob_ptr, gs_ptr, ply, ctx_ptr)

