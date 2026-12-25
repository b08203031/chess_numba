"""Convert a Bullet raw quantised.bin dump into a self-describing net.nnue file and verify parity."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chess_engine.classical.fen_parser import parse_fen
from chess_engine.nnue.nnue_net import (
    DEFAULT_OUTPUT_BUCKETS,
    DEFAULT_QA,
    DEFAULT_QB,
    DEFAULT_SCALE,
    NNUE_FLAG_HORIZONTAL_MIRROR,
    STAGE1_LAYOUT32,
    STAGE2_LAYOUT32,
    evaluate_numpy_reference,
    load_nnue_network,
    pack_bullet_quantised_bin,
)


def _verify_parity_file(net_path: Path, parity_path: Path, tol_cp: float) -> None:
    """Compare Bullet float cp outputs (PARITY\\tidx\\tcp\\tfen) against NumPy and Numba kernels."""
    from chess_engine.classical.engine_types import create_default_search_context
    from chess_engine.nnue.nnue_net import nnue_forward_raw, nnue_init_root_raw
    import numpy as np

    net = load_nnue_network(net_path)
    ctx_simd = create_default_search_context(tt_mb=1, net=net, use_simd=True)
    ctx_scalar = create_default_search_context(tt_mb=1, net=net, use_simd=False)

    max_bullet_err = 0.0
    checked = 0
    for line in parity_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("PARITY\t"):
            continue
        parts = line.split("\t", 3)
        if len(parts) < 4:
            continue
        bullet_cp = float(parts[2])
        fen = parts[3].strip()
        p_bbs, o_bbs, g_state = parse_fen(fen)
        np_cp = evaluate_numpy_reference(p_bbs, int(g_state[0]), net)

        nnue_init_root_raw(np.int64(p_bbs.ctypes.data), np.int64(ctx_simd.raw_ptrs_addr))
        simd_cp = int(nnue_forward_raw(np.int64(p_bbs.ctypes.data), np.int64(o_bbs.ctypes.data), np.int64(g_state.ctypes.data), np.int32(0), np.int64(ctx_simd.raw_ptrs_addr)))
        nnue_init_root_raw(np.int64(p_bbs.ctypes.data), np.int64(ctx_scalar.raw_ptrs_addr))
        scalar_cp = int(nnue_forward_raw(np.int64(p_bbs.ctypes.data), np.int64(o_bbs.ctypes.data), np.int64(g_state.ctypes.data), np.int32(0), np.int64(ctx_scalar.raw_ptrs_addr)))

        if not (np_cp == simd_cp == scalar_cp):
            raise AssertionError(f"Kernel mismatch on {fen}: numpy={np_cp}, simd={simd_cp}, scalar={scalar_cp}")
        err = abs(bullet_cp - simd_cp)
        max_bullet_err = max(max_bullet_err, err)
        checked += 1

    print(f"Parity verified on {checked} FENs: numpy==simd==scalar (0 cp diff) | max |bullet - quant| = {max_bullet_err:.2f} cp")
    if checked > 0 and max_bullet_err > tol_cp:
        print(f"WARNING: max error {max_bullet_err:.2f} cp exceeded tolerance {tol_cp:.2f} cp (check quantisation/scale/hm flags).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack Bullet quantised.bin into self-describing net.nnue.")
    parser.add_argument("bullet_bin", help="Path to Bullet quantised.bin")
    parser.add_argument("output_nnue", help="Output .nnue file path")
    parser.add_argument("--stage", type=int, choices=(1, 2), default=1, help="Architecture preset (1 or 2)")
    parser.add_argument("--input-buckets", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--output-buckets", type=int, default=DEFAULT_OUTPUT_BUCKETS)
    parser.add_argument("--qa", type=int, default=DEFAULT_QA)
    parser.add_argument("--qb", type=int, default=DEFAULT_QB)
    parser.add_argument("--scale", type=int, default=DEFAULT_SCALE)
    parser.add_argument("--hm", action="store_true", help="Enable horizontal king mirroring flag")
    parser.add_argument("--layout", type=str, default=None, help="Comma-separated 32 ints for king bucket layout")
    parser.add_argument("--verify-parity", type=str, default=None, help="Optional PARITY_FENS stdout file from Bullet")
    parser.add_argument("--tol-cp", type=float, default=15.0, help="Advisory float-vs-quantized tolerance in cp")
    args = parser.parse_args()

    if args.stage == 1:
        kb = 1 if args.input_buckets is None else args.input_buckets
        hl = 256 if args.hidden_size is None else args.hidden_size
        flags = NNUE_FLAG_HORIZONTAL_MIRROR if args.hm else 0
        layout32 = STAGE1_LAYOUT32
    else:
        kb = 10 if args.input_buckets is None else args.input_buckets
        hl = 512 if args.hidden_size is None else args.hidden_size
        flags = NNUE_FLAG_HORIZONTAL_MIRROR
        layout32 = STAGE2_LAYOUT32

    if args.layout:
        layout32 = [int(x.strip()) for x in args.layout.split(",") if x.strip()]

    net = pack_bullet_quantised_bin(
        args.bullet_bin,
        args.output_nnue,
        input_buckets=kb,
        hidden_size=hl,
        output_buckets=args.output_buckets,
        qa=args.qa,
        qb=args.qb,
        scale=args.scale,
        flags=flags,
        layout32=layout32,
    )
    print(f"Packed {args.output_nnue}: {net.summary()} | sha256={net.sha256[:16]}...")

    if args.verify_parity:
        _verify_parity_file(Path(args.output_nnue), Path(args.verify_parity), args.tol_cp)


if __name__ == "__main__":
    main()
