"""Benchmark modernized SCReLU NNUE eval throughput (Scalar vs SIMD) and search NPS."""

import time

import numba
import numpy as np

from chess_engine.classical.engine_types import create_default_search_context, reset_search_context
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.search import iterative_deepening_search
from chess_engine.nnue.nnue_net import (
    NNUE_FLAG_HORIZONTAL_MIRROR,
    STAGE2_LAYOUT32,
    _call_nnue_forward_sym,
    create_fallback_network,
    make_nnue_network,
    nnue_init_root_raw,
)

STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def _forward_bench_loop(pb_p, ob_p, gs_p, ctx_p, iters):
    """Tight in-JIT loop isolating SCReLU forward throughput without Python call overhead."""
    sink = np.int64(0)
    for _ in range(iters):
        sink += np.int64(_call_nnue_forward_sym(pb_p, ob_p, gs_p, np.int32(0), ctx_p))
    return sink


def _make_bounded_stage2_network(seed: int = 2):
    """Build deterministic Stage 2 (10x768 HM->512x2->8) net with realistic bounded evals."""
    rng = np.random.default_rng(seed)
    l0w = rng.integers(-40, 41, size=(10 * 768, 512), dtype=np.int16)
    l0b = rng.integers(-40, 41, size=(512,), dtype=np.int16)
    l1w = rng.integers(-16, 17, size=(8, 1024), dtype=np.int16)
    l1b = rng.integers(-200, 201, size=(8,), dtype=np.int16)
    return make_nnue_network(
        l0w,
        l0b,
        l1w,
        l1b,
        input_buckets=10,
        hidden_size=512,
        output_buckets=8,
        flags=NNUE_FLAG_HORIZONTAL_MIRROR,
        layout32=STAGE2_LAYOUT32,
    )


def bench_eval(label, net, use_simd, iters=500000):
    ctx = create_default_search_context(tt_mb=1, net=net, use_simd=use_simd)
    p_bbs, o_bbs, g_state = parse_fen(KIWIPETE)
    pb_p = np.int64(p_bbs.ctypes.data)
    ob_p = np.int64(o_bbs.ctypes.data)
    gs_p = np.int64(g_state.ctypes.data)
    ctx_p = np.int64(ctx.raw_ptrs_addr)
    nnue_init_root_raw(pb_p, ctx_p)
    _forward_bench_loop(pb_p, ob_p, gs_p, ctx_p, np.int64(16))
    t0 = time.perf_counter()
    sink = int(_forward_bench_loop(pb_p, ob_p, gs_p, ctx_p, np.int64(iters)))
    dt = max(1e-9, time.perf_counter() - t0)
    rate = iters / dt
    print(
        f"  [{label}] in-JIT forward: {iters:,} evals in {dt * 1000:.1f} ms "
        f"({int(rate):,} evals/s, sink={sink})",
        flush=True,
    )
    return rate, sink


def bench_search(label, net, depth=10, nodes_limit=300000):
    ctx = create_default_search_context(tt_mb=64, net=net, use_simd=True)
    time_cfg = {"optimum_time": 0, "maximum_time": 0, "nodes_limit": int(nodes_limit)}
    for name, fen in (("Startpos", STARTPOS), ("Kiwipete", KIWIPETE)):
        reset_search_context(ctx, reset_shared=True)
        ctx.transposition_table.view(np.uint8).fill(0)
        p_bbs, o_bbs, g_state = parse_fen(fen)
        iterative_deepening_search(
            p_bbs, o_bbs, g_state, 3, {"optimum_time": 0, "maximum_time": 0}, ctx, verbose=False
        )
        reset_search_context(ctx, reset_shared=True)
        ctx.transposition_table.view(np.uint8).fill(0)
        t0 = time.perf_counter()
        _, _, nodes, qnodes, _, d_done = iterative_deepening_search(
            p_bbs, o_bbs, g_state, depth, time_cfg, ctx, verbose=False
        )
        dt = max(1e-9, time.perf_counter() - t0)
        total = int(nodes) + int(qnodes)
        print(
            f"  [{label}] {name} d={int(d_done)}/{depth} (cap={nodes_limit:,}): "
            f"{total:,} nodes in {dt:.3f}s ({int(total / dt):,} NPS)",
            flush=True,
        )


def main():
    s1 = create_fallback_network(hidden_size=256)
    s2 = _make_bounded_stage2_network(seed=2)
    print("=== In-JIT SCReLU Forward Throughput (Scalar vs llvmlite.ir SIMD) ===", flush=True)
    r1_sc, sum1_sc = bench_eval("Stage1 HL=256 Scalar", s1, False)
    r1_si, sum1_si = bench_eval("Stage1 HL=256 SIMD  ", s1, True)
    assert sum1_sc == sum1_si, f"Stage1 Scalar vs SIMD sum mismatch: {sum1_sc} != {sum1_si}"
    print(f"  -> Stage1 HL=256 SIMD speedup: {r1_si / r1_sc:.2f}x (bit-exact sum={sum1_si})", flush=True)

    r2_sc, sum2_sc = bench_eval("Stage2 HL=512 Scalar", s2, False)
    r2_si, sum2_si = bench_eval("Stage2 HL=512 SIMD  ", s2, True)
    assert sum2_sc == sum2_si, f"Stage2 Scalar vs SIMD sum mismatch: {sum2_sc} != {sum2_si}"
    print(f"  -> Stage2 HL=512 SIMD speedup: {r2_si / r2_sc:.2f}x (bit-exact sum={sum2_si})", flush=True)

    print("=== Bounded 1T Search NPS (SIMD, nodes_limit=300,000) ===", flush=True)
    bench_search("Stage1 HL=256 fallback", s1, depth=10, nodes_limit=300000)
    bench_search("Stage2 HL=512 bounded ", s2, depth=10, nodes_limit=300000)


if __name__ == "__main__":
    main()
