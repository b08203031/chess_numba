"""Self-describing net.nnue binary format, loader, Bullet packer, and zero-NRT SCReLU JIT kernels."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct

import numba
import numpy as np

from chess_engine.classical.bitboard_utils import count_bits, get_lsb_index
from chess_engine.classical.debug_utils import log_info
from chess_engine.classical.engine_types import (
    MAX_NNUE_HL,
    NNUE_DIRTY_NULL_FLAG,
    RP_NNUE_ACC,
    RP_NNUE_DIRTY,
    RP_NNUE_FLAGS,
    RP_NNUE_HL,
    RP_NNUE_KB,
    RP_NNUE_KBMAP,
    RP_NNUE_L0B,
    RP_NNUE_L0W,
    RP_NNUE_L1B,
    RP_NNUE_L1W,
    RP_NNUE_OB,
    RP_NNUE_QA,
    RP_NNUE_QB,
    RP_NNUE_SCALE,
    RP_NNUE_VALID,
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
    _scalar_add_i16,
    _scalar_copy_i16,
    _scalar_screlu_dot_i16,
    _scalar_sub1_add1_i16,
    _scalar_sub2_add1_i16,
    _scalar_sub2_add2_i16,
    _simd_add_i16,
    _simd_copy_i16,
    _simd_screlu_dot_i16,
    _simd_sub1_add1_i16,
    _simd_sub2_add1_i16,
    _simd_sub2_add2_i16,
)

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
def _nnue_persp_setup(pb_ptr, persp, ptrs):
    piece_bbs = _pb(pb_ptr)
    kbb = piece_bbs[5] if persp == 0 else piece_bbs[11]
    ksq = int(get_lsb_index(kbb)) if kbb else 0
    ksq_o = ksq if persp == 0 else (ksq ^ 56)
    flags = int(ptrs[RP_NNUE_FLAGS])
    flip_h = 7 if ((flags & 1) != 0 and (ksq_o & 7) > 3) else 0
    kb_map = int_to_ptr(ptrs[RP_NNUE_KBMAP], np.uint8)
    kb_off = int(kb_map[ksq_o]) * 768
    return flip_h, kb_off, (flags & 2) != 0


@numba.njit(cache=True, inline='always')
def nnue_record_move_dirty_raw(gs_ptr, move, moved_pt, cap_pt, ply, ctx_ptr):
    """Record minimal raw piece-square diffs into nnue_dirty[ply + 1] and invalidate accumulator."""
    ptrs = _ptrs(ctx_ptr)
    game_state = _gs(gs_ptr)
    side_before = int(1 - game_state[0])
    opp_side = int(game_state[0])
    from_sq = int(get_from_square(move))
    to_sq = int(get_to_square(move))
    flag = int(get_special_move_flag(move))
    mpt = int(moved_pt)
    cpt = int(cap_pt)
    d = int_to_ptr(ptrs[RP_NNUE_DIRTY] + np.int64(ply + 1) * np.int64(16), np.int16)

    n_rem = np.int16(1)
    n_add = np.int16(1)
    rem0 = np.int16((side_before * 6 + mpt) * 64 + from_sq)
    rem1 = np.int16(0)
    add0 = np.int16((side_before * 6 + mpt) * 64 + to_sq)
    add1 = np.int16(0)

    if flag == 0:
        if cpt != -1:
            n_rem = np.int16(2)
            rem1 = np.int16((opp_side * 6 + cpt) * 64 + to_sq)
    elif flag == SPECIAL_MOVE_FLAG_PROMOTION:
        promo_pt = int(get_promotion_piece(move)) + 1
        rem0 = np.int16((side_before * 6) * 64 + from_sq)
        add0 = np.int16((side_before * 6 + promo_pt) * 64 + to_sq)
        if cpt != -1:
            n_rem = np.int16(2)
            rem1 = np.int16((opp_side * 6 + cpt) * 64 + to_sq)
    elif flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
        cap_pawn_sq = to_sq + (8 if side_before == 1 else -8)
        n_rem = np.int16(2)
        rem1 = np.int16((opp_side * 6) * 64 + cap_pawn_sq)
    elif flag == SPECIAL_MOVE_FLAG_CASTLING:
        ks = to_sq > from_sq
        r_from = (7 if ks else 0) if side_before == 0 else (63 if ks else 56)
        r_to = (5 if ks else 3) if side_before == 0 else (61 if ks else 59)
        n_rem = np.int16(2)
        n_add = np.int16(2)
        rem1 = np.int16((side_before * 6 + 3) * 64 + r_from)
        add1 = np.int16((side_before * 6 + 3) * 64 + r_to)

    kflags = np.int16((1 if side_before == 0 else 2) if mpt == 5 else 0)
    d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7] = n_rem, n_add, rem0, rem1, add0, add1, kflags, np.int16(0)
    int_to_ptr(ptrs[RP_NNUE_VALID], np.uint8)[ply + 1] = np.uint8(0)


@numba.njit(cache=True, inline='always')
def nnue_record_null_dirty_raw(ply, ctx_ptr):
    """Record a null-move copy marker into nnue_dirty[ply + 1] and invalidate accumulator."""
    ptrs = _ptrs(ctx_ptr)
    d = int_to_ptr(ptrs[RP_NNUE_DIRTY] + np.int64(ply + 1) * np.int64(16), np.int16)
    d[0] = np.int16(0)
    d[1] = np.int16(0)
    d[6] = np.int16(NNUE_DIRTY_NULL_FLAG)
    int_to_ptr(ptrs[RP_NNUE_VALID], np.uint8)[ply + 1] = np.uint8(0)


_REFRESH_ARGS = (numba.int64, numba.int32, numba.int32, numba.int64)
_call_refresh_persp_sym = make_direct_sym_caller("nnue_fn_refresh_persp", numba.void, _REFRESH_ARGS)


@njit_sig(numba.void(*_REFRESH_ARGS), fn_sym="nnue_fn_refresh_persp", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _nnue_refresh_perspective_raw(pb_ptr, ply, persp, ctx_ptr):
    """Full refresh of one perspective accumulator at ply."""
    ptrs = _ptrs(ctx_ptr)
    hl = np.int64(ptrs[RP_NNUE_HL])
    row_bytes = hl * np.int64(2)
    l0w_base = ptrs[RP_NNUE_L0W]
    l0b_ptr = ptrs[RP_NNUE_L0B]
    dst_ptr = ptrs[RP_NNUE_ACC] + np.int64(int(ply) * 2 + int(persp)) * row_bytes
    flip_h, kb_off, use_simd = _nnue_persp_setup(pb_ptr, int(persp), ptrs)

    if use_simd:
        _simd_copy_i16(dst_ptr, l0b_ptr, hl)
    else:
        _scalar_copy_i16(dst_ptr, l0b_ptr, hl)

    piece_bbs = _pb(pb_ptr)
    for p_idx in range(12):
        bb = piece_bbs[p_idx]
        while bb:
            sq = int(get_lsb_index(bb))
            feat = _nnue_feature_idx(int(persp), p_idx * 64 + sq, flip_h, kb_off)
            row_ptr = l0w_base + np.int64(feat) * row_bytes
            if use_simd:
                _simd_add_i16(dst_ptr, row_ptr, hl)
            else:
                _scalar_add_i16(dst_ptr, row_ptr, hl)
            bb &= bb - np.uint64(1)

    valid = int_to_ptr(ptrs[RP_NNUE_VALID], np.uint8)
    valid[ply] = np.uint8(valid[ply] | np.uint8(1 << int(persp)))


_INIT_ROOT_ARGS = (numba.int64, numba.int64)
_call_init_root_sym = make_direct_sym_caller("nnue_fn_init_root", numba.void, _INIT_ROOT_ARGS)


@njit_sig(numba.void(*_INIT_ROOT_ARGS), fn_sym="nnue_fn_init_root", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def nnue_init_root_raw(pb_ptr, ctx_ptr):
    """Initialize both perspectives of the root accumulator (ply=0) cleanly."""
    ptrs = _ptrs(ctx_ptr)
    valid = int_to_ptr(ptrs[RP_NNUE_VALID], np.uint8)
    valid[0] = np.uint8(0)
    _call_refresh_persp_sym(pb_ptr, np.int32(0), np.int32(0), ctx_ptr)
    _call_refresh_persp_sym(pb_ptr, np.int32(0), np.int32(1), ctx_ptr)


_ENSURE_ARGS = (numba.int64, numba.int32, numba.int64)
_call_ensure_acc_sym = make_direct_sym_caller("nnue_fn_ensure_acc", numba.void, _ENSURE_ARGS)


@njit_sig(numba.void(*_ENSURE_ARGS), fn_sym="nnue_fn_ensure_acc", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def _nnue_ensure_accumulators_raw(pb_ptr, ply, ctx_ptr):
    """Materialize dirty lazy accumulator entries up to ply (full refresh on king-bucket/mirror change)."""
    ptrs = _ptrs(ctx_ptr)
    valid = int_to_ptr(ptrs[RP_NNUE_VALID], np.uint8)
    ply_i = int(ply)
    v_cur = int(valid[ply_i])
    if v_cur == 3:
        return

    hl = np.int64(ptrs[RP_NNUE_HL])
    row_bytes = hl * np.int64(2)
    l0w_base = ptrs[RP_NNUE_L0W]
    acc_base = ptrs[RP_NNUE_ACC]
    dirty_base = ptrs[RP_NNUE_DIRTY]
    needs_king_refresh = (int(ptrs[RP_NNUE_KB]) > 1) or ((int(ptrs[RP_NNUE_FLAGS]) & 1) != 0)

    for persp in range(2):
        mask = 1 << persp
        if (v_cur & mask) != 0:
            continue
        clean = ply_i - 1
        must_refresh = False
        while clean >= 0 and (int(valid[clean]) & mask) == 0:
            if needs_king_refresh:
                d_chk = int_to_ptr(dirty_base + np.int64(clean) * np.int64(16), np.int16)
                if (int(d_chk[6]) & mask) != 0:
                    must_refresh = True
                    break
            clean -= 1
        if (not must_refresh) and needs_king_refresh and clean >= 0:
            # Check ply_i itself as well (clean loop above skipped ply_i).
            d_top = int_to_ptr(dirty_base + np.int64(ply_i) * np.int64(16), np.int16)
            if (int(d_top[6]) & mask) != 0:
                must_refresh = True
        if must_refresh or clean < 0:
            _call_refresh_persp_sym(pb_ptr, np.int32(ply_i), np.int32(persp), ctx_ptr)
            continue

        flip_h, kb_off, use_simd = _nnue_persp_setup(pb_ptr, persp, ptrs)
        for p in range(clean + 1, ply_i + 1):
            d = int_to_ptr(dirty_base + np.int64(p) * np.int64(16), np.int16)
            src_ptr = acc_base + np.int64((p - 1) * 2 + persp) * row_bytes
            dst_ptr = acc_base + np.int64(p * 2 + persp) * row_bytes
            if (int(d[6]) & NNUE_DIRTY_NULL_FLAG) != 0:
                if use_simd:
                    _simd_copy_i16(dst_ptr, src_ptr, hl)
                else:
                    _scalar_copy_i16(dst_ptr, src_ptr, hl)
            else:
                n_rem = int(d[0])
                n_add = int(d[1])
                r0_ptr = l0w_base + np.int64(_nnue_feature_idx(persp, int(d[2]), flip_h, kb_off)) * row_bytes
                a0_ptr = l0w_base + np.int64(_nnue_feature_idx(persp, int(d[4]), flip_h, kb_off)) * row_bytes
                if n_rem == 1 and n_add == 1:
                    if use_simd:
                        _simd_sub1_add1_i16(dst_ptr, src_ptr, r0_ptr, a0_ptr, hl)
                    else:
                        _scalar_sub1_add1_i16(dst_ptr, src_ptr, r0_ptr, a0_ptr, hl)
                elif n_rem == 2 and n_add == 1:
                    r1_ptr = l0w_base + np.int64(_nnue_feature_idx(persp, int(d[3]), flip_h, kb_off)) * row_bytes
                    if use_simd:
                        _simd_sub2_add1_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, hl)
                    else:
                        _scalar_sub2_add1_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, hl)
                elif n_rem == 2 and n_add == 2:
                    r1_ptr = l0w_base + np.int64(_nnue_feature_idx(persp, int(d[3]), flip_h, kb_off)) * row_bytes
                    a1_ptr = l0w_base + np.int64(_nnue_feature_idx(persp, int(d[5]), flip_h, kb_off)) * row_bytes
                    if use_simd:
                        _simd_sub2_add2_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, a1_ptr, hl)
                    else:
                        _scalar_sub2_add2_i16(dst_ptr, src_ptr, r0_ptr, r1_ptr, a0_ptr, a1_ptr, hl)
                else:
                    _call_refresh_persp_sym(pb_ptr, np.int32(p), np.int32(persp), ctx_ptr)
                    continue
            valid[p] = np.uint8(valid[p] | np.uint8(mask))


_FORWARD_ARGS = (numba.int64, numba.int64, numba.int64, numba.int32, numba.int64)
_call_nnue_forward_sym = make_direct_sym_caller("nnue_fn_forward", numba.int32, _FORWARD_ARGS)


@njit_sig(numba.int32(*_FORWARD_ARGS), fn_sym="nnue_fn_forward", cache=True, nogil=True, boundscheck=False, fastmath=True, inline='never')
def nnue_forward_raw(pb_ptr, ob_ptr, gs_ptr, ply, ctx_ptr):
    """Ensure lazy accumulators and execute quantized SCReLU forward returning centipawns (stm-relative)."""
    _call_ensure_acc_sym(pb_ptr, np.int32(ply), ctx_ptr)
    ptrs = _ptrs(ctx_ptr)
    game_state = _gs(gs_ptr)
    stm = int(game_state[0])
    ntm = stm ^ 1
    hl = np.int64(ptrs[RP_NNUE_HL])
    ob = int(ptrs[RP_NNUE_OB])
    qa = np.int64(ptrs[RP_NNUE_QA])
    qb = np.int64(ptrs[RP_NNUE_QB])
    scale = np.int64(ptrs[RP_NNUE_SCALE])
    use_simd = (int(ptrs[RP_NNUE_FLAGS]) & 2) != 0

    piece_count = int(count_bits(_ob(ob_ptr)[2]))
    divisor = (32 + ob - 1) // ob
    bucket = (piece_count - 2) // divisor
    if bucket < 0:
        bucket = 0
    elif bucket >= ob:
        bucket = ob - 1

    row_bytes = hl * np.int64(2)
    acc_base = ptrs[RP_NNUE_ACC]
    stm_ptr = acc_base + np.int64(int(ply) * 2 + stm) * row_bytes
    ntm_ptr = acc_base + np.int64(int(ply) * 2 + ntm) * row_bytes
    w_stm_ptr = ptrs[RP_NNUE_L1W] + np.int64(bucket) * row_bytes * np.int64(2)
    w_ntm_ptr = w_stm_ptr + row_bytes

    if use_simd:
        dot64 = _simd_screlu_dot_i16(stm_ptr, ntm_ptr, w_stm_ptr, w_ntm_ptr, hl, qa)
    else:
        dot64 = _scalar_screlu_dot_i16(stm_ptr, ntm_ptr, w_stm_ptr, w_ntm_ptr, hl, qa)

    l1b = int_to_ptr(ptrs[RP_NNUE_L1B], np.int16)
    raw = _trunc_div_i64(dot64, qa) + np.int64(l1b[bucket])
    return np.int32(_trunc_div_i64(raw * scale, qa * qb))
