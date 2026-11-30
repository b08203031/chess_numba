"""Long-game TT-retaining warm-sequence & tactical solve-rate benchmark for history aging diagnostics."""
from __future__ import annotations

import argparse
import concurrent.futures
import math
import sys
import time
from pathlib import Path

import numba
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_engine.classical import search as _search_mod
from chess_engine.classical.board_operations import make_move
from chess_engine.classical.constants import (
    CORRECTION_HISTORY_SIZE,
    HISTORY_MAX_CAPTURE,
    HISTORY_MAX_CONTINUATION,
    HISTORY_MAX_MAIN,
    HISTORY_MAX_PAWN,
    MAX_PLY,
    NO_MOVE,
    PAWN_HISTORY_SIZE,
)
from chess_engine.classical.engine_types import SearchContext, reset_search_context
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.move import move_to_uci
from chess_engine.classical.search_heuristics import trunc_div
from chess_engine.classical.transposition_table import clear_transposition_table, create_transposition_table

from chess_engine.classical_old import search as _old_search_mod
from chess_engine.classical_old.board_operations import make_move as make_move_old
from chess_engine.classical_old.engine_types import (
    SearchContext as SearchContextOld,
    reset_search_context as reset_search_context_old,
)
from chess_engine.classical_old.fen_parser import parse_fen as parse_fen_old
from chess_engine.classical_old.transposition_table import (
    clear_transposition_table as clear_tt_old,
    create_transposition_table as create_tt_old,
)

from diagnostics.epd_loader import load_epd_file

ROOT = Path(__file__).resolve().parents[1]


def _make_new_ctx(tt_mb: int = 32):
    tt = create_transposition_table(tt_mb)
    ctx = SearchContext(
        tt,
        np.zeros(MAX_PLY * 2, dtype=np.uint16),
        np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
        np.zeros((12, 64), dtype=np.int32),
        np.zeros((64, 64), dtype=np.int32),
        np.zeros((5, 12, 64, 12, 64), dtype=np.int16),
        np.zeros((12, 64, 6), dtype=np.int32),
        np.full((PAWN_HISTORY_SIZE, 12, 64), -1238, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        np.zeros((12, 64, 12, 64), dtype=np.int16),
    )
    return tt, ctx


def _make_old_ctx(tt_mb: int = 32):
    tt = create_tt_old(tt_mb)
    ctx = SearchContextOld(
        tt,
        np.zeros(MAX_PLY * 2, dtype=np.uint16),
        np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
        np.zeros((12, 64), dtype=np.int32),
        np.zeros((64, 64), dtype=np.int32),
        np.zeros((5, 12, 64, 12, 64), dtype=np.int16),
        np.zeros((12, 64, 6), dtype=np.int32),
        np.full((PAWN_HISTORY_SIZE, 12, 64), -1238, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        np.zeros((12, 64, 12, 64), dtype=np.int16),
    )
    return tt, ctx


@numba.njit(cache=False, nogil=True, boundscheck=False, fastmath=True)
def _age_decay_cont78_lph2(ctx):
    ht = ctx.history_table
    bh = ctx.butterfly_history
    ch = ctx.capture_history
    ph = ctx.pawn_history
    conth = ctx.continuation_history
    lph = ctx.low_ply_history
    for i in range(ht.shape[0]):
        for j in range(ht.shape[1]):
            ht[i, j] = np.int32(trunc_div(ht[i, j] * 729, 1024))
    for i in range(bh.shape[0]):
        for j in range(bh.shape[1]):
            bh[i, j] = np.int32(trunc_div(bh[i, j] * 729, 1024))
    for i in range(ch.shape[0]):
        for j in range(ch.shape[1]):
            for k in range(ch.shape[2]):
                ch[i, j, k] = np.int32(trunc_div(ch[i, j, k] * 7, 8))
    for i in range(ph.shape[0]):
        for j in range(ph.shape[1]):
            for k in range(ph.shape[2]):
                ph[i, j, k] = np.int16(trunc_div(np.int32(ph[i, j, k]) * 7, 8))
    for i0 in range(conth.shape[0]):
        for i1 in range(conth.shape[1]):
            for i2 in range(conth.shape[2]):
                for i3 in range(conth.shape[3]):
                    for i4 in range(conth.shape[4]):
                        conth[i0, i1, i2, i3, i4] = np.int16(
                            trunc_div(np.int32(conth[i0, i1, i2, i3, i4]) * 7, 8)
                        )
    for i in range(lph.shape[0]):
        for j in range(lph.shape[1]):
            lph[i, j] = np.int16(trunc_div(lph[i, j], 2))


@numba.njit(cache=False, nogil=True, boundscheck=False, fastmath=True)
def _age_decay_cont1516_lph2(ctx):
    ht = ctx.history_table
    bh = ctx.butterfly_history
    ch = ctx.capture_history
    ph = ctx.pawn_history
    conth = ctx.continuation_history
    lph = ctx.low_ply_history
    for i in range(ht.shape[0]):
        for j in range(ht.shape[1]):
            ht[i, j] = np.int32(trunc_div(ht[i, j] * 729, 1024))
    for i in range(bh.shape[0]):
        for j in range(bh.shape[1]):
            bh[i, j] = np.int32(trunc_div(bh[i, j] * 729, 1024))
    for i in range(ch.shape[0]):
        for j in range(ch.shape[1]):
            for k in range(ch.shape[2]):
                ch[i, j, k] = np.int32(trunc_div(ch[i, j, k] * 15, 16))
    for i in range(ph.shape[0]):
        for j in range(ph.shape[1]):
            for k in range(ph.shape[2]):
                ph[i, j, k] = np.int16(trunc_div(np.int32(ph[i, j, k]) * 15, 16))
    for i0 in range(conth.shape[0]):
        for i1 in range(conth.shape[1]):
            for i2 in range(conth.shape[2]):
                for i3 in range(conth.shape[3]):
                    for i4 in range(conth.shape[4]):
                        conth[i0, i1, i2, i3, i4] = np.int16(
                            trunc_div(np.int32(conth[i0, i1, i2, i3, i4]) * 15, 16)
                        )
    for i in range(lph.shape[0]):
        for j in range(lph.shape[1]):
            lph[i, j] = np.int16(trunc_div(lph[i, j], 2))


@numba.njit(cache=False, nogil=True, boundscheck=False, fastmath=True)
def _age_keep_lph2(ctx):
    ht = ctx.history_table
    bh = ctx.butterfly_history
    lph = ctx.low_ply_history
    for i in range(ht.shape[0]):
        for j in range(ht.shape[1]):
            ht[i, j] = np.int32(trunc_div(ht[i, j] * 729, 1024))
    for i in range(bh.shape[0]):
        for j in range(bh.shape[1]):
            bh[i, j] = np.int32(trunc_div(bh[i, j] * 729, 1024))
    for i in range(lph.shape[0]):
        for j in range(lph.shape[1]):
            lph[i, j] = np.int16(trunc_div(lph[i, j], 2))


def _load_long_positions(games: int) -> list[str]:
    openings = load_epd_file(ROOT / "data" / "hist_diag_openings_500.epd")
    mids = load_epd_file(ROOT / "data" / "hist_diag_puzzles_500.epd")
    half = games // 2
    step_o = len(openings) / max(1, half)
    step_m = len(mids) / max(1, games - half)
    chosen = [openings[int(i * step_o)].fen for i in range(half)]
    chosen.extend(mids[int(i * step_m)].fen for i in range(games - half))
    return chosen


def _sat_metrics(ctx) -> dict[str, tuple[float, float]]:
    specs = (
        ("main", ctx.history_table, HISTORY_MAX_MAIN),
        ("cap", ctx.capture_history, HISTORY_MAX_CAPTURE),
        ("cont", ctx.continuation_history, HISTORY_MAX_CONTINUATION),
        ("pawn", ctx.pawn_history, HISTORY_MAX_PAWN),
    )
    res: dict[str, tuple[float, float]] = {}
    for name, arr, ceil_v in specs:
        a = np.abs(np.asarray(arr, dtype=np.int64))
        thr = int(0.9 * ceil_v)
        res[name] = (float(np.mean(a)), float(np.mean(a >= thr) * 100.0))
    return res


def run_long_warm_sequence(
    fens: list[str],
    is_new: bool,
    plies: int = 24,
    depth: int = 13,
    workers: int = 12,
    ctx_hook=None,
):
    """Run plies consecutive searches per FEN retaining TT with tt_generation++."""
    t0 = time.perf_counter()

    def _one(item):
        idx, fen = item
        tt, ctx = _make_new_ctx(32) if is_new else _make_old_ctx(32)
        if is_new:
            clear_transposition_table(tt)
            reset_search_context(ctx)
            if ctx_hook is not None:
                ctx_hook(ctx)
            pb, ob, gs = parse_fen(fen)
        else:
            clear_tt_old(tt)
            reset_search_context_old(ctx)
            pb, ob, gs = parse_fen_old(fen)
        gh = [int(gs[4])]
        ply_nodes: list[int] = []
        for p in range(plies):
            tt_gen = p % 256
            if is_new:
                mv, _sc, ns, qs, _, _ = _search_mod.iterative_deepening_search(
                    pb, ob, gs, depth, {"optimum_time": 0, "maximum_time": 0},
                    ctx, game_history_list=gh, tt_generation=tt_gen, verbose=False, num_threads=1,
                )
                ply_nodes.append(int(ns) + int(qs))
                if mv == NO_MOVE:
                    break
                make_move(pb, ob, gs, mv)
            else:
                mv, _sc, ns, qs, _, _ = _old_search_mod.iterative_deepening_search(
                    pb, ob, gs, depth, {"optimum_time": 0, "maximum_time": 0},
                    ctx, game_history_list=gh, tt_generation=tt_gen, verbose=False, num_threads=1,
                )
                ply_nodes.append(int(ns) + int(qs))
                if mv == NO_MOVE:
                    break
                make_move_old(pb, ob, gs, mv)
            gh.append(int(gs[4]))
        return idx, ply_nodes, _sat_metrics(ctx)

    per_game: list[list[int]] = [[] for _ in fens]
    sats: list[dict[str, tuple[float, float]]] = [{} for _ in fens]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, pnodes, sat in ex.map(_one, enumerate(fens)):
            per_game[idx] = pnodes
            sats[idx] = sat
    return per_game, sats, time.perf_counter() - t0


def _bucket_sum(per_game: list[list[int]], lo: int, hi: int) -> list[int]:
    return [sum(g[lo:hi]) for g in per_game if len(g) > lo]


def _print_comparison(label: str, new_games, new_sats, old_games, elapsed: float, plies: int) -> None:
    new_tot = [sum(g) for g in new_games]
    old_tot = [sum(g) for g in old_games]
    s_n, s_o = sum(new_tot), sum(old_tot)
    gm_all = math.exp(sum(math.log(max(1, a) / max(1, b)) for a, b in zip(new_tot, old_tot)) / len(old_tot))

    seg = plies // 3
    b_parts: list[str] = []
    for tag, lo, hi in (("Early", 0, seg), ("Mid", seg, 2 * seg), ("Late", 2 * seg, plies)):
        bn = _bucket_sum(new_games, lo, hi)
        bo = _bucket_sum(old_games, lo, hi)
        if bn and bo:
            pct = (sum(bn) - sum(bo)) / sum(bo) * 100.0
            gm = math.exp(sum(math.log(max(1, a) / max(1, b)) for a, b in zip(bn, bo)) / min(len(bn), len(bo)))
            b_parts.append(f"{tag}={pct:+5.2f}%({gm:.3f})")

    sat_main = sum(s["main"][1] for s in new_sats) / len(new_sats)
    sat_cont = sum(s["cont"][1] for s in new_sats) / len(new_sats)
    mean_cont = sum(s["cont"][0] for s in new_sats) / len(new_sats)
    mean_pawn = sum(s["pawn"][0] for s in new_sats) / len(new_sats)
    print(
        f"{label:20s} | Total={(s_n - s_o)/s_o*100:+6.2f}% gm={gm_all:.4f} ({elapsed:5.1f}s) | "
        + " ".join(b_parts)
        + f" | sat90(m={sat_main:.2f}%,c={sat_cont:.2f}%) |abs|(c={mean_cont:.0f},p={mean_pawn:.0f})",
        flush=True,
    )


def run_tactical_solve_check(depth: int = 12, workers: int = 12) -> None:
    tac_names = (
        "bratko-kopec.epd",
        "kaufman.epd",
        "lct2.epd",
        "nolot.epd",
        "silent-but-deadly.epd",
        "hard-mates-blass-uri.epd",
    )
    end_names = ("fortresses.epd",)
    tac_puzzles = []
    for name in tac_names:
        p = ROOT / "data" / "epd" / name
        if p.exists():
            tac_puzzles.extend(x for x in load_epd_file(p, category=name) if x.best_moves_uci)
    end_puzzles = []
    for name in end_names:
        p = ROOT / "data" / "epd" / name
        if p.exists():
            end_puzzles.extend(x for x in load_epd_file(p, category=name) if x.best_moves_uci)

    def _solve(is_new: bool, puzzles):
        def _one(pos):
            tt, ctx = _make_new_ctx(16) if is_new else _make_old_ctx(16)
            if is_new:
                clear_transposition_table(tt)
                reset_search_context(ctx)
                pb, ob, gs = parse_fen(pos.fen)
                mv, _sc, ns, qs, _, _ = _search_mod.iterative_deepening_search(
                    pb, ob, gs, depth, {"optimum_time": 0, "maximum_time": 0}, ctx, verbose=False, num_threads=1
                )
            else:
                clear_tt_old(tt)
                reset_search_context_old(ctx)
                pb, ob, gs = parse_fen_old(pos.fen)
                mv, _sc, ns, qs, _, _ = _old_search_mod.iterative_deepening_search(
                    pb, ob, gs, depth, {"optimum_time": 0, "maximum_time": 0}, ctx, verbose=False, num_threads=1
                )
            solved = move_to_uci(int(mv)) in set(pos.best_moves_uci)
            return solved, int(ns) + int(qs)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_one, puzzles))
        return sum(1 for ok, _ in res if ok), sum(n for _, n in res)

    for label, pset in (("Tactical Solve", tac_puzzles), ("Fortress Solve", end_puzzles)):
        if not pset:
            continue
        old_ok, old_nodes = _solve(False, pset)
        new_ok, new_nodes = _solve(True, pset)
        print(
            f"{label} ({len(pset)} EPDs @ D{depth}): "
            f"Old={old_ok}/{len(pset)} ({old_nodes:,} n) -> "
            f"New S-9a={new_ok}/{len(pset)} ({new_nodes:,} n, {(new_nodes-old_nodes)/old_nodes*100:+.2f}%)",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Long TT-retaining warm sequence & tactical benchmark.")
    p.add_argument("--games", type=int, default=32)
    p.add_argument("--plies", type=int, default=24)
    p.add_argument("--depth", type=int, default=13)
    p.add_argument("--puzzle-depth", type=int, default=12)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()

    # Warmup both engines and all aging variants on single thread to avoid JIT compile races
    _, c_n = _make_new_ctx(16)
    pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    _search_mod.iterative_deepening_search(pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0}, c_n, verbose=False, num_threads=1)
    _age_keep_lph2(c_n)
    _age_decay_cont78_lph2(c_n)
    _age_decay_cont1516_lph2(c_n)
    _, c_o = _make_old_ctx(16)
    pb_o, ob_o, gs_o = parse_fen_old("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    _old_search_mod.iterative_deepening_search(pb_o, ob_o, gs_o, 5, {"optimum_time": 0, "maximum_time": 0}, c_o, verbose=False, num_threads=1)

    fens = _load_long_positions(args.games)
    old_games, old_sats, t_old = run_long_warm_sequence(fens, False, plies=args.plies, depth=args.depth, workers=args.workers)
    print(f"OLD BASE ({args.games}x{args.plies} @ D{args.depth}, TT retained): {sum(sum(g) for g in old_games):,} nodes ({t_old:.1f}s)", flush=True)

    orig_age = _search_mod._age_history_tables_jit
    try:
        variants = (
            ("s9a_prod", orig_age),
            ("s9a_keep_lph2", _age_keep_lph2),
            ("s9a_decay78_lph2", _age_decay_cont78_lph2),
            ("s9a_decay1516_lph2", _age_decay_cont1516_lph2),
        )
        for label, fn in variants:
            _search_mod._age_history_tables_jit = fn
            ng, ns, el = run_long_warm_sequence(fens, True, plies=args.plies, depth=args.depth, workers=args.workers)
            _print_comparison(label, ng, ns, old_games, el, args.plies)
    finally:
        _search_mod._age_history_tables_jit = orig_age

    run_tactical_solve_check(depth=args.puzzle_depth, workers=args.workers)


if __name__ == "__main__":
    main()
