"""Isolated ablation and McNemar significance bench for S-9a aging and continuation pruning."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numba
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_engine.classical import search as _search_mod
from chess_engine.classical.constants import (
    DIAG_FP_SKIP,
    DIAG_HIST_PRUNE,
    DIAG_LMP_SKIP,
    DIAG_LMR_TRY,
    DIAG_SEE_QUIET_SKIP,
    HISTORY_AGE_MAIN_DEN,
    HISTORY_AGE_MAIN_NUM,
    TUNE_CONT_PRUNE_THR,
)
from chess_engine.classical.engine_types import reset_search_context
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.move import move_to_uci
from chess_engine.classical.search_heuristics import trunc_div
from chess_engine.classical.transposition_table import clear_transposition_table
from chess_engine.classical_old import search as _old_search_mod
from chess_engine.classical_old.engine_types import reset_search_context as reset_search_context_old
from chess_engine.classical_old.fen_parser import parse_fen as parse_fen_old
from chess_engine.classical_old.transposition_table import clear_transposition_table as clear_tt_old
from diagnostics.long_warm_bench import (
    ROOT,
    _bucket_sum,
    _load_long_positions,
    _make_new_ctx,
    _make_old_ctx,
    _matched_ply_stats,
    load_epd_file,
    run_long_warm_sequence,
)


@numba.njit(cache=False, nogil=True, boundscheck=False, fastmath=True)
def _age_old_full(ctx):
    """Exact replica of classical_old full halving across all history tables."""
    ht = ctx.history_table
    for i in range(ht.shape[0]):
        for j in range(ht.shape[1]):
            ht[i, j] = np.int32(trunc_div(ht[i, j], 2))

    bh = ctx.butterfly_history
    for s in range(bh.shape[0]):
        for i in range(bh.shape[1]):
            for j in range(bh.shape[2]):
                bh[s, i, j] = np.int16(trunc_div(np.int32(bh[s, i, j]), 2))

    ch = ctx.capture_history
    for i in range(ch.shape[0]):
        for j in range(ch.shape[1]):
            for k in range(ch.shape[2]):
                ch[i, j, k] = np.int32(trunc_div(ch[i, j, k], 2))

    ph = ctx.pawn_history
    for i in range(ph.shape[0]):
        for j in range(ph.shape[1]):
            for k in range(ph.shape[2]):
                ph[i, j, k] = np.int16(trunc_div(np.int32(ph[i, j, k]), 2))

    conth = ctx.continuation_history
    for i0 in range(conth.shape[0]):
        for i1 in range(conth.shape[1]):
            for i2 in range(conth.shape[2]):
                for i3 in range(conth.shape[3]):
                    for i4 in range(conth.shape[4]):
                        conth[i0, i1, i2, i3, i4] = np.int16(
                            trunc_div(np.int32(conth[i0, i1, i2, i3, i4]), 2)
                        )

    lph = ctx.low_ply_history
    for i in range(lph.shape[0]):
        for j in range(lph.shape[1]):
            lph[i, j] = np.int16(trunc_div(np.int32(lph[i, j]), 2))


@numba.njit(cache=False, nogil=True, boundscheck=False, fastmath=True)
def _age_s9a_exact(ctx):
    """Exact replica of Wave 3-7 S-9a (729/1024 main/bf, keep ph/cont/cap, lph=102)."""
    ht = ctx.history_table
    for i in range(ht.shape[0]):
        for j in range(ht.shape[1]):
            ht[i, j] = np.int32(trunc_div(ht[i, j] * HISTORY_AGE_MAIN_NUM, HISTORY_AGE_MAIN_DEN))

    bh = ctx.butterfly_history
    for s in range(bh.shape[0]):
        for i in range(bh.shape[1]):
            for j in range(bh.shape[2]):
                bh[s, i, j] = np.int16(trunc_div(np.int32(bh[s, i, j]) * HISTORY_AGE_MAIN_NUM, HISTORY_AGE_MAIN_DEN))

    ctx.low_ply_history.fill(102)


@numba.njit(cache=False, nogil=True, boundscheck=False, fastmath=True)
def _age_s9a_pawn_half(ctx):
    """S-9a main/butterfly aging + lph=102, restoring pawn_history halving."""
    ht = ctx.history_table
    for i in range(ht.shape[0]):
        for j in range(ht.shape[1]):
            ht[i, j] = np.int32(trunc_div(ht[i, j] * HISTORY_AGE_MAIN_NUM, HISTORY_AGE_MAIN_DEN))

    bh = ctx.butterfly_history
    for s in range(bh.shape[0]):
        for i in range(bh.shape[1]):
            for j in range(bh.shape[2]):
                bh[s, i, j] = np.int16(trunc_div(np.int32(bh[s, i, j]) * HISTORY_AGE_MAIN_NUM, HISTORY_AGE_MAIN_DEN))

    ph = ctx.pawn_history
    for i in range(ph.shape[0]):
        for j in range(ph.shape[1]):
            for k in range(ph.shape[2]):
                ph[i, j, k] = np.int16(trunc_div(np.int32(ph[i, j, k]), 2))

    ctx.low_ply_history.fill(102)


@numba.njit(cache=False, nogil=True, boundscheck=False, fastmath=True)
def _age_s9a_lph0(ctx):
    """S-9a main/butterfly aging, zeroing low_ply_history instead of 102."""
    ht = ctx.history_table
    for i in range(ht.shape[0]):
        for j in range(ht.shape[1]):
            ht[i, j] = np.int32(trunc_div(ht[i, j] * HISTORY_AGE_MAIN_NUM, HISTORY_AGE_MAIN_DEN))

    bh = ctx.butterfly_history
    for s in range(bh.shape[0]):
        for i in range(bh.shape[1]):
            for j in range(bh.shape[2]):
                bh[s, i, j] = np.int16(trunc_div(np.int32(bh[s, i, j]) * HISTORY_AGE_MAIN_NUM, HISTORY_AGE_MAIN_DEN))

    ctx.low_ply_history.fill(0)


@numba.njit(cache=False, nogil=True, boundscheck=False, fastmath=True)
def _age_s9a_pawn_half_lph0(ctx):
    """S-9a main/butterfly aging + pawn_history halving + lph=0."""
    ht = ctx.history_table
    for i in range(ht.shape[0]):
        for j in range(ht.shape[1]):
            ht[i, j] = np.int32(trunc_div(ht[i, j] * HISTORY_AGE_MAIN_NUM, HISTORY_AGE_MAIN_DEN))

    bh = ctx.butterfly_history
    for s in range(bh.shape[0]):
        for i in range(bh.shape[1]):
            for j in range(bh.shape[2]):
                bh[s, i, j] = np.int16(trunc_div(np.int32(bh[s, i, j]) * HISTORY_AGE_MAIN_NUM, HISTORY_AGE_MAIN_DEN))

    ph = ctx.pawn_history
    for i in range(ph.shape[0]):
        for j in range(ph.shape[1]):
            for k in range(ph.shape[2]):
                ph[i, j, k] = np.int16(trunc_div(np.int32(ph[i, j, k]), 2))

    ctx.low_ply_history.fill(0)


VARIANTS: dict[str, tuple] = {
    "old_aging": (_age_old_full, {}),
    "s9a_prod": (_age_s9a_exact, {}),
    "s9a_pawn_half": (_age_s9a_pawn_half, {}),
    "s9a_lph0": (_age_s9a_lph0, {}),
    "s9a_pawn_half_lph0": (_age_s9a_pawn_half_lph0, {}),
    "s9a_contthr_m2000": (_age_s9a_exact, {TUNE_CONT_PRUNE_THR: -2000}),
    "s9a_contthr_m2600": (_age_s9a_exact, {TUNE_CONT_PRUNE_THR: -2600}),
    "live_prod": (None, {}),
}


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    lo = min(b, c)
    tail = sum(math.comb(n, k) for k in range(lo + 1))
    return min(1.0, 2.0 * math.ldexp(float(tail), -n))


def _load_puzzle_sets():
    tac_names = (
        "bratko-kopec.epd",
        "kaufman.epd",
        "lct2.epd",
        "nolot.epd",
        "silent-but-deadly.epd",
        "hard-mates-blass-uri.epd",
    )
    tactical = []
    for name in tac_names:
        p = ROOT / "data" / "epd" / name
        if p.exists():
            tactical.extend(x for x in load_epd_file(p, category=name) if x.best_moves_uci)
    fortress = []
    fp = ROOT / "data" / "epd" / "fortresses.epd"
    if fp.exists():
        fortress.extend(x for x in load_epd_file(fp, category="fortresses.epd") if x.best_moves_uci)
    return tactical, fortress


def _make_tune_hook(overrides: dict[int, int]):
    if not overrides:
        return None
    items = tuple(overrides.items())

    def _hook(ctx) -> None:
        for idx, val in items:
            ctx.tune[idx] = val

    return _hook


def _run_solve_set(puzzles, depth: int, workers: int, is_new: bool, ctx_hook=None) -> dict[str, tuple[bool, int]]:
    def _one(pos):
        tt, ctx = _make_new_ctx(16) if is_new else _make_old_ctx(16)
        if is_new:
            clear_transposition_table(tt)
            reset_search_context(ctx)
            if ctx_hook is not None:
                ctx_hook(ctx)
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
        return pos.epd_id, bool(move_to_uci(int(mv)) in set(pos.best_moves_uci)), int(ns) + int(qs)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_one, puzzles))
    return {eid: (ok, nodes) for eid, ok, nodes in res}


def _run_pruning_counters(puzzles, depth: int, workers: int, ctx_hook=None) -> dict[str, float]:
    diag_indices = (
        ("hist_prune", DIAG_HIST_PRUNE),
        ("lmp_skip", DIAG_LMP_SKIP),
        ("lmr_try", DIAG_LMR_TRY),
        ("fp_skip", DIAG_FP_SKIP),
        ("see_quiet_skip", DIAG_SEE_QUIET_SKIP),
    )

    def _one(pos):
        tt, ctx = _make_new_ctx(16)
        clear_transposition_table(tt)
        reset_search_context(ctx)
        if ctx_hook is not None:
            ctx_hook(ctx)
        ctx.diag_enabled = True
        ctx.diag_stats[:] = 0
        pb, ob, gs = parse_fen(pos.fen)
        _mv, _sc, ns, qs, _, _ = _search_mod.iterative_deepening_search(
            pb, ob, gs, depth, {"optimum_time": 0, "maximum_time": 0}, ctx, verbose=False, num_threads=1
        )
        return int(ns) + int(qs), tuple(int(ctx.diag_stats[idx]) for _, idx in diag_indices)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_one, puzzles))

    tot_nodes = sum(n for n, _ in rows)
    denom = max(1.0, tot_nodes / 1000.0)
    out: dict[str, float] = {"nodes": float(tot_nodes)}
    for k_i, (label, _) in enumerate(diag_indices):
        cnt = sum(vals[k_i] for _, vals in rows)
        out[f"{label}_cnt"] = float(cnt)
        out[f"{label}_per_1k"] = cnt / denom
    return out


def _compare_discordant(var_res: dict[str, tuple[bool, int]], ref_res: dict[str, tuple[bool, int]]) -> dict:
    # b = solved by reference only, c = solved by variant only
    b_ids: list[str] = []
    c_ids: list[str] = []
    for eid, (ref_ok, _) in ref_res.items():
        var_ok = var_res[eid][0]
        if ref_ok and not var_ok:
            b_ids.append(eid)
        elif var_ok and not ref_ok:
            c_ids.append(eid)
    b, c = len(b_ids), len(c_ids)
    return {
        "b_ref_only": b,
        "c_var_only": c,
        "p": mcnemar_exact_p(b, c),
        "ref_only_ids": b_ids,
        "var_only_ids": c_ids,
    }


def _warmup_all(fn_list) -> None:
    _, c_n = _make_new_ctx(16)
    pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    _search_mod.iterative_deepening_search(
        pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0}, c_n, verbose=False, num_threads=1
    )
    for fn in fn_list:
        if fn is not None:
            fn(c_n)
    _, c_o = _make_old_ctx(16)
    pb_o, ob_o, gs_o = parse_fen_old("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    _old_search_mod.iterative_deepening_search(
        pb_o, ob_o, gs_o, 5, {"optimum_time": 0, "maximum_time": 0}, c_o, verbose=False, num_threads=1
    )


def _render_markdown(payload: dict) -> str:
    tac_n = payload["counts"]["tactical"]
    frt_n = payload["counts"]["fortress"]
    lines = [
        "# S-9a Component & Continuation-Pruning Ablation Report",
        "",
        f"* **Timestamp**: `{payload['timestamp']}`",
        f"* **Warm Sequence**: `{payload['config']['games']}x{payload['config']['plies']} @ D{payload['config']['depth']}` (fixed replay)",
        f"* **Solve Check**: `Tactical = {tac_n}`, `Fortress = {frt_n}` `@ D{payload['config']['puzzle_depth']}`",
        f"* **Pruning Counters**: First `{payload['config']['diag_puzzles']}` tactical EPDs `@ D{payload['config']['puzzle_depth']}` (`per 1k nodes`)",
        "",
        "## External Reference & Harness Validity (`classical_old` vs `old_aging`)",
        "",
    ]
    ext = payload["classical_old"]
    oa = payload["variants"].get("old_aging")
    lines.append(
        f"* `classical_old` (real module): Tactical=`{ext['tac_solved']}/{tac_n}` (`{ext['tac_nodes']:,} n`), "
        f"Fortress=`{ext['frt_solved']}/{frt_n}` (`{ext['frt_nodes']:,} n`), "
        f"Warm=`{ext['warm_total']:,} n` (`Early={ext['warm_buckets']['Early']:,}`, `Mid={ext['warm_buckets']['Mid']:,}`, `Late={ext['warm_buckets']['Late']:,}`)"
    )
    if oa:
        delta_pct = (oa["warm_total"] - ext["warm_total"]) / ext["warm_total"] * 100.0
        lines.append(
            f"* `old_aging` (monkeypatch): Tactical=`{oa['tac_solved']}/{tac_n}`, Fortress=`{oa['frt_solved']}/{frt_n}`, "
            f"Warm=`{oa['warm_total']:,} n` (`{delta_pct:+.3f}%` vs `classical_old`, gm_ply=`{oa.get('warm_gm_ply_vs_ext', 1.0):.4f}`)"
        )
    lines.extend([
        "",
        "## Variant Summary (`McNemar b=ref_only, c=var_only`, `fixed replay`)",
        "",
        "| Variant | Tac Solved | vs old_aging (b/c, p) | vs s9a_prod (b/c, p) | Frt Solved | Warm Nodes (vs old_aging, gm_ply) | E / M / L (%) | hist /1k | lmp /1k | lmr /1k | fp /1k | seeQ /1k |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for name in payload["variant_order"]:
        v = payload["variants"][name]
        vs_old = v.get("vs_old_aging", {})
        vs_s9a = v.get("vs_s9a_prod", {})
        to = vs_old.get("tactical")
        ts9 = vs_s9a.get("tactical")
        to_str = f"{to['b_ref_only']}/{to['c_var_only']} ({to['p']:.4f})" if to else "ref"
        ts9_str = f"{ts9['b_ref_only']}/{ts9['c_var_only']} ({ts9['p']:.4f})" if ts9 else "ref"
        wb = v["warm_buckets"]
        w_pct = (v["warm_total"] - oa["warm_total"]) / oa["warm_total"] * 100.0 if oa else 0.0
        gm_ply = v.get("warm_gm_ply", 1.0)
        eml = (
            f"{(wb['Early']-oa['warm_buckets']['Early'])/oa['warm_buckets']['Early']*100:+.1f} / "
            f"{(wb['Mid']-oa['warm_buckets']['Mid'])/oa['warm_buckets']['Mid']*100:+.1f} / "
            f"{(wb['Late']-oa['warm_buckets']['Late'])/oa['warm_buckets']['Late']*100:+.1f}"
            if oa else "—"
        )
        pc = v["pruning"]
        lines.append(
            f"| `{name}` | `{v['tac_solved']}/{tac_n}` | `{to_str}` | `{ts9_str}` | `{v['frt_solved']}/{frt_n}` | "
            f"`{v['warm_total']:,}` (`{w_pct:+.2f}%`, `{gm_ply:.4f}`) | `{eml}` | "
            f"`{pc['hist_prune_per_1k']:.2f}` | `{pc['lmp_skip_per_1k']:.2f}` | `{pc['lmr_try_per_1k']:.2f}` | "
            f"`{pc['fp_skip_per_1k']:.2f}` | `{pc['see_quiet_skip_per_1k']:.2f}` |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def run_ablation(args: argparse.Namespace) -> tuple[Path, Path, dict]:
    selected = [x.strip() for x in args.variants.split(",") if x.strip()] if args.variants.strip() else list(VARIANTS.keys())
    for name in selected:
        if name not in VARIANTS:
            raise ValueError(f"Unknown variant {name!r}; choose from {list(VARIANTS)}")

    tactical, fortress = _load_puzzle_sets()
    diag_subset = tactical[: args.diag_puzzles]
    warm_fens = _load_long_positions(args.games)
    seg = args.plies // 3

    _warmup_all([VARIANTS[n][0] for n in selected])

    # External reference: real classical_old (also captures shared fixed replay trajectories)
    t0 = time.perf_counter()
    ext_tac = _run_solve_set(tactical, args.puzzle_depth, args.workers, is_new=False)
    ext_frt = _run_solve_set(fortress, args.puzzle_depth, args.workers, is_new=False)
    ext_warm, _, ext_warm_t, ext_moves = run_long_warm_sequence(
        warm_fens, False, plies=args.plies, depth=args.depth, workers=args.workers, return_moves=True
    )
    ext_info = {
        "tac_solved": sum(1 for ok, _ in ext_tac.values() if ok),
        "tac_nodes": sum(n for _, n in ext_tac.values()),
        "frt_solved": sum(1 for ok, _ in ext_frt.values() if ok),
        "frt_nodes": sum(n for _, n in ext_frt.values()),
        "warm_total": sum(sum(g) for g in ext_warm),
        "warm_buckets": {
            "Early": sum(_bucket_sum(ext_warm, 0, seg)),
            "Mid": sum(_bucket_sum(ext_warm, seg, 2 * seg)),
            "Late": sum(_bucket_sum(ext_warm, 2 * seg, args.plies)),
        },
        "elapsed_s": time.perf_counter() - t0,
    }
    print(
        f"classical_old    | Tac={ext_info['tac_solved']}/{len(tactical)} Frt={ext_info['frt_solved']}/{len(fortress)} | Warm={ext_info['warm_total']:,} (fixed replay)",
        flush=True,
    )

    orig_age = _search_mod._age_history_tables_jit
    var_results: dict[str, dict] = {}
    tac_maps: dict[str, dict[str, tuple[bool, int]]] = {}
    frt_maps: dict[str, dict[str, tuple[bool, int]]] = {}
    warm_maps: dict[str, list[list[int]]] = {}

    try:
        for name in selected:
            t_v = time.perf_counter()
            fn, overrides = VARIANTS[name]
            _search_mod._age_history_tables_jit = fn if fn is not None else orig_age
            hook = _make_tune_hook(overrides)

            tac_res = _run_solve_set(tactical, args.puzzle_depth, args.workers, is_new=True, ctx_hook=hook)
            frt_res = _run_solve_set(fortress, args.puzzle_depth, args.workers, is_new=True, ctx_hook=hook)
            warm_g, _, _ = run_long_warm_sequence(
                warm_fens, True, plies=args.plies, depth=args.depth, workers=args.workers, ctx_hook=hook, replay_moves=ext_moves
            )
            pruning = _run_pruning_counters(diag_subset, args.puzzle_depth, args.workers, ctx_hook=hook)

            gm_ext, w_ext, l_ext = _matched_ply_stats(warm_g, ext_warm)
            tac_maps[name] = tac_res
            frt_maps[name] = frt_res
            warm_maps[name] = warm_g
            var_results[name] = {
                "tac_solved": sum(1 for ok, _ in tac_res.values() if ok),
                "tac_nodes": sum(n for _, n in tac_res.values()),
                "frt_solved": sum(1 for ok, _ in frt_res.values() if ok),
                "frt_nodes": sum(n for _, n in frt_res.values()),
                "warm_total": sum(sum(g) for g in warm_g),
                "warm_gm_ply_vs_ext": gm_ext,
                "warm_gm_ply": gm_ext,
                "warm_wl_vs_ext": [w_ext, l_ext],
                "warm_buckets": {
                    "Early": sum(_bucket_sum(warm_g, 0, seg)),
                    "Mid": sum(_bucket_sum(warm_g, seg, 2 * seg)),
                    "Late": sum(_bucket_sum(warm_g, 2 * seg, args.plies)),
                },
                "pruning": pruning,
                "elapsed_s": time.perf_counter() - t_v,
                "tactical_per_puzzle": {k: {"solved": ok, "nodes": n} for k, (ok, n) in tac_res.items()},
                "fortress_per_puzzle": {k: {"solved": ok, "nodes": n} for k, (ok, n) in frt_res.items()},
            }
            print(
                f"{name:18s} | Tac={var_results[name]['tac_solved']:3d}/{len(tactical)} Frt={var_results[name]['frt_solved']:2d}/{len(fortress)} "
                f"| Warm={var_results[name]['warm_total']:,} gm_ext={gm_ext:.4f} ({w_ext}W/{l_ext}L) "
                f"| hist={pruning['hist_prune_per_1k']:.2f}/1k lmp={pruning['lmp_skip_per_1k']:.2f}/1k ({var_results[name]['elapsed_s']:.1f}s)",
                flush=True,
            )
    finally:
        _search_mod._age_history_tables_jit = orig_age

    if "old_aging" in warm_maps:
        oa_warm = warm_maps["old_aging"]
        for name in selected:
            gm_oa, w_oa, l_oa = _matched_ply_stats(warm_maps[name], oa_warm)
            var_results[name]["warm_gm_ply"] = gm_oa
            var_results[name]["warm_wl_vs_old_aging"] = [w_oa, l_oa]

    # Compute McNemar exact tests vs old_aging and vs s9a_prod
    for ref_name, field in (("old_aging", "vs_old_aging"), ("s9a_prod", "vs_s9a_prod")):
        if ref_name not in var_results:
            continue
        for name in selected:
            if name == ref_name:
                continue
            var_results[name][field] = {
                "tactical": _compare_discordant(tac_maps[name], tac_maps[ref_name]),
                "fortress": _compare_discordant(frt_maps[name], frt_maps[ref_name]),
            }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {
        "timestamp": ts,
        "config": {
            "games": args.games,
            "plies": args.plies,
            "depth": args.depth,
            "puzzle_depth": args.puzzle_depth,
            "diag_puzzles": len(diag_subset),
            "workers": args.workers,
        },
        "counts": {"tactical": len(tactical), "fortress": len(fortress)},
        "variant_order": selected,
        "classical_old": ext_info,
        "variants": var_results,
    }
    md_text = _render_markdown(payload)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"variant_ab_{ts}.json"
    md_path = out_dir / f"variant_ab_{ts}.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    md_path.write_text(md_text, encoding="utf-8", newline="\n")
    return json_path, md_path, payload


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Isolated ablation and McNemar bench for S-9a.")
    p.add_argument("--variants", type=str, default="", help="Comma-separated variants from VARIANTS (default: all).")
    p.add_argument("--games", type=int, default=48)
    p.add_argument("--plies", type=int, default=24)
    p.add_argument("--depth", type=int, default=13)
    p.add_argument("--puzzle-depth", type=int, default=12)
    p.add_argument("--diag-puzzles", type=int, default=60)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out-dir", type=str, default="tournament_analysis/diagnostics")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    json_path, md_path, _ = run_ablation(args)
    print(f"Wrote JSON: {json_path}", flush=True)
    print(f"Wrote Markdown: {md_path}", flush=True)


if __name__ == "__main__":
    main()
