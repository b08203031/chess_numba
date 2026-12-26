"""Topological parallel Numba JIT cold compiler & disk-cache prewarmer."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib import import_module
import multiprocessing
import os
from pathlib import Path
import time
import warnings

STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
KIWIPETE_FEN = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


def _iter_cache_files():
    pkg_root = Path(__file__).resolve().parent.parent
    for sub in ("classical", "nnue"):
        cache_dir = pkg_root / sub / "__pycache__"
        if cache_dir.is_dir():
            for pattern in ("*.nbi", "*.nbc"):
                yield from cache_dir.glob(pattern)


def clear_classical_numba_cache() -> int:
    """Remove all classical `.nbi`/`.nbc` cache files and return count removed."""
    removed = 0
    for fp in _iter_cache_files():
        try:
            fp.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def inspect_classical_cache_stats() -> tuple[int, int]:
    """Return `(file_count, total_bytes)` for classical `.nbi`/`.nbc` cache files."""
    count = total_bytes = 0
    for fp in _iter_cache_files():
        try:
            total_bytes += fp.stat().st_size
            count += 1
        except OSError:
            pass
    return (count, total_bytes)


def _init_defer_worker() -> None:
    os.environ["CHESS_NUMBA_DEFER_EAGER"] = "1"


def _run_timed_task(fn, *args):
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        detail = fn(*args)
    warn_msgs = [f"{type(w.message).__name__}: {w.message}" for w in caught if "numba" in str(w.category).lower() or "cache" in str(w.message).lower()]
    return time.perf_counter() - t0, detail, warn_msgs


_ALL_CHESS_FN_SYMS = (
    "chess_old_fn_apply_corr", "chess_old_fn_endgame_sf", "chess_old_fn_eval_amt_ks", "chess_old_fn_eval_kp_eg",
    "chess_old_fn_eval_kxk", "chess_old_fn_eval_passed", "chess_old_fn_eval_pos", "chess_old_fn_eval_special_eg",
    "chess_old_fn_evasion_info", "chess_old_fn_fill_mat_tbl", "chess_old_fn_gen_all", "chess_old_fn_gen_caps",
    "chess_old_fn_gen_evasion_caps", "chess_old_fn_gen_evasion_quiets", "chess_old_fn_gen_evasions", "chess_old_fn_gen_quiets",
    "chess_old_fn_get_blockers", "chess_old_fn_get_pinned", "chess_old_fn_has_up_rep", "chess_old_fn_is_pseudo_legal",
    "chess_old_fn_is_rep", "chess_old_fn_is_sq_attacked_occ", "chess_old_fn_lmr", "chess_old_fn_make_move_undo",
    "chess_old_fn_make_special", "chess_old_fn_next_move", "chess_old_fn_opp_check_info", "chess_old_fn_pawn_miss",
    "chess_old_fn_penalize_tt", "chess_old_fn_post_heur", "chess_old_fn_preloop_prune", "chess_old_fn_probcut_prep",
    "chess_old_fn_prune_cap", "chess_old_fn_prune_quiet", "chess_old_fn_qs_incheck", "chess_old_fn_qs_raw",
    "chess_old_fn_qs_stalemate", "chess_old_fn_score_quiet_chk", "chess_old_fn_score_quiets", "chess_old_fn_search_finalize",
    "chess_old_fn_search_research", "chess_old_fn_see_core",
    "chess_old_fn_see_ge_core", "chess_old_fn_special_legal", "chess_old_fn_specialized_sf", "chess_old_fn_store_tt",
    "chess_old_fn_try_nmp", "chess_old_fn_try_probcut", "chess_old_fn_try_singular", "chess_old_fn_tt_fh",
    "chess_old_fn_tt_verify", "chess_old_fn_unmake_move_undo", "chess_old_fn_unmake_special",
    "nnue_fn_refresh_persp", "nnue_fn_init_root", "nnue_fn_ensure_acc", "nnue_fn_forward", "nnue_fn_eval_pos",
)


def _register_placeholder_fn_syms() -> None:
    """Bind placeholder addresses for deferred LLVM symbols during pure-compile worker runs."""
    import llvmlite.binding as _lb
    for sym in _ALL_CHESS_FN_SYMS:
        _lb.add_symbol(sym, 1)


def _w_compile_explicit(label: str, batches):
    from chess_engine.classical_old.engine_types import compile_explicit
    for batch in batches:
        fns = [
            getattr(import_module(m if "." in m else f"chess_engine.classical_old.{m}"), s)
            for m, syms in batch
            for s in ((syms,) if isinstance(syms, str) else syms)
        ]
        compile_explicit(*fns)
    return label


def _w_compile_explicit_parallel(label: str, batches):
    """Compile explicit dispatchers independently in parallel using placeholder symbols."""
    _register_placeholder_fn_syms()
    return _w_compile_explicit(label, batches)


def _w_transposition_table():
    import numpy as np
    from chess_engine.classical_old import transposition_table as m
    tt = m.create_transposition_table(1)
    m.clear_transposition_table(tt)
    m.probe_tt_best_move(tt, np.uint64(1))
    m.hashfull(tt, np.uint8(1))
    return "transposition_table"


def _w_bitboard_utils():
    import numpy as np
    from chess_engine.classical_old import bitboard_utils as m
    p_bbs, g_state = np.zeros(12, dtype=np.uint64), np.zeros(18, dtype=np.uint64)
    p_bbs[0] = np.uint64(1 << 8)
    m.get_lsb_index(np.uint64(0x80))
    m.get_msb_index(np.uint64(0x80))
    m.count_bits(np.uint64(0xFF))
    m.mb_set(g_state, 8, 0)
    m.mb_get(g_state, 8)
    m.find_piece_type_on_square_side(p_bbs, 8, 0)
    return "bitboard_utils"


def _w_material():
    from chess_engine.classical_old.engine_types import compile_explicit
    from chess_engine.classical_old.material import _fill_material_table_ptr
    compile_explicit(_fill_material_table_ptr)
    return "material"


def _w_move():
    import numpy as np
    from chess_engine.classical_old import move as m
    mv = np.uint16(m.encode_move(12, 28, 0, 0))
    m.get_from_square(mv)
    m.get_to_square(mv)
    m.get_promotion_piece(mv)
    m.get_special_move_flag(mv)
    return "move"


def _w_engine_types():
    from chess_engine.classical_old.engine_types import create_default_search_context
    create_default_search_context(1)
    return "engine_types"


def _w_zobrist():
    import numpy as np
    from chess_engine.classical_old.fen_parser import parse_fen
    from chess_engine.classical_old.zobrist import compute_initial_hash, get_tt_key
    p_bbs, _, g_state = parse_fen(STARTPOS_FEN)
    get_tt_key(np.uint64(compute_initial_hash(p_bbs, g_state)), np.int32(0))
    return "zobrist"


def _w_movegen_init():
    import chess_engine.classical_old.move_generator  # noqa: F401
    return "movegen_init"


def _w_movegen_attacks():
    import numpy as np
    from chess_engine.classical_old.engine_types import compile_explicit
    from chess_engine.classical_old.fen_parser import parse_fen
    from chess_engine.classical_old import move_generator as mg
    compile_explicit(mg.is_square_attacked_with_occ_raw, mg.is_move_pseudo_legal_raw, mg.get_pinned_pieces_ptr, mg.get_blockers_for_king_ptr)
    compile_explicit(mg.get_pinned_pieces)
    p_bbs, o_bbs, g_state = parse_fen(KIWIPETE_FEN)
    mg.is_square_attacked(p_bbs, o_bbs, np.int32(4), np.int32(1))
    mg._is_in_check_jit(p_bbs, o_bbs, g_state)
    mg.has_sufficient_material(p_bbs)
    mg.get_queen_attacks(np.int64(27), o_bbs[2])
    return "movegen_attacks"


def _w_search_leaf():
    import numpy as np
    from chess_engine.classical_old.engine_types import compile_explicit, create_default_search_context
    from chess_engine.classical_old.move_generator import is_square_attacked_with_occ_raw
    from chess_engine.classical_old import search as s
    compile_explicit(is_square_attacked_with_occ_raw)
    compile_explicit(s._compute_in_check_evasion_info, s._is_qs_stalemate_raw, s._apply_correction_history_raw)
    sc = create_default_search_context(1)
    s._age_history_tables_jit(sc)
    s._prepare_search_context_jit(sc, sc.game_history, np.int32(0), np.uint8(1))
    return "search_leaf"


def _w_load_and_warmup():
    from chess_engine.classical_old.search import warmup_search_jit
    _w_compile_explicit("load_all", _LOAD_ALL_BATCHES)
    warmup_search_jit()
    return "warmup_search_jit"


_COMPILE_DEPS = ("etypes", "bb", "mv", "zobrist", "mgen_init")

_TASK_PRIORITY = (
    "tt", "bb", "mv", "etypes", "zobrist", "mgen_init", "mat",
    "main_search", "preloop_prune", "qs", "qs_incheck", "eval_amt", "eval_kp_pass", "eval", "nnue_net", "nnue_eval", "endgame", "heur", "pawns",
    "mgen_evasions", "mgen_pseudo", "mgen_atk", "search_helpers", "search_tail", "prune_lmr",
    "post_heur", "search_cold", "next_move", "see", "search_leaf", "smp", "mgen_legal", "board_ops",
)

DAG_TASKS = {
    "tt": ((_w_transposition_table,), ()),
    "bb": ((_w_bitboard_utils,), ()),
    "mat": ((_w_material,), ()),
    "mv": ((_w_move,), ()),
    "etypes": ((_w_engine_types,), ()),
    "zobrist": ((_w_zobrist,), ("bb",)),
    "board_ops": ((_w_compile_explicit_parallel, "board_operations", ((("board_operations", ("_make_special_move_raw", "_unmake_special_move_raw", "make_move_undo_raw", "unmake_move_undo_raw")),),)), _COMPILE_DEPS),
    "mgen_init": ((_w_movegen_init,), ("bb",)),
    "mgen_atk": ((_w_movegen_attacks,), ("mgen_init", "mv")),
    "mgen_pseudo": ((_w_compile_explicit_parallel, "movegen_pseudo", ((("move_generator", ("generate_pseudo_legal_moves_raw", "generate_pseudo_legal_captures_raw", "generate_pseudo_legal_quiets_raw")),),)), _COMPILE_DEPS),
    "mgen_evasions": ((_w_compile_explicit_parallel, "movegen_evasions", ((("move_generator", ("generate_evasions_raw", "generate_evasion_captures_raw", "generate_evasion_quiets_raw")),),)), _COMPILE_DEPS),
    "mgen_legal": ((_w_compile_explicit_parallel, "movegen_legal", ((("move_generator", "generate_legal_moves_buffer"),),)), _COMPILE_DEPS),
    "pawns": ((_w_compile_explicit_parallel, "pawns", ((("pawns", "_evaluate_pawn_structure_miss_ptr"),),)), _COMPILE_DEPS),
    "see": ((_w_compile_explicit_parallel, "see", ((("see", ("_see_core_raw", "_see_ge_core_raw")),),)), _COMPILE_DEPS),
    "endgame": ((_w_compile_explicit_parallel, "endgame", ((("endgame", ("_eval_kxk", "_get_specialized_scale_factor", "_get_endgame_scale_factor_core", "evaluate_special_endgame_with_material_ptr")),),)), _COMPILE_DEPS),
    "heur": ((_w_compile_explicit_parallel, "search_heuristics", ((("search_heuristics", ("_score_quiet_check_bonus_ptr", "_score_quiets_raw", "_is_repetition_raw", "_has_upcoming_repetition_raw")),),)), _COMPILE_DEPS),
    "search_leaf": ((_w_search_leaf,), ("mgen_atk", "etypes")),
    "eval_amt": ((_w_compile_explicit_parallel, "eval_amt", ((("evaluation", "_evaluate_amt_ks_ptr"),),)), _COMPILE_DEPS),
    "eval_kp_pass": ((_w_compile_explicit_parallel, "eval_kp_pass", ((("evaluation", ("evaluate_passed_pawns_ptr", "_evaluate_king_pawn_endgame_ptr")),),)), _COMPILE_DEPS),
    "eval": ((_w_compile_explicit_parallel, "evaluation", ((("evaluation", "_evaluate_position_raw"),),)), _COMPILE_DEPS),
    "nnue_net": ((_w_compile_explicit_parallel, "nnue_net", ((("chess_engine.nnue.nnue_net", ("_nnue_refresh_perspective_raw", "nnue_init_root_raw", "_nnue_ensure_accumulators_raw", "nnue_forward_raw")),),)), _COMPILE_DEPS),
    "nnue_eval": ((_w_compile_explicit_parallel, "nnue_eval", ((("chess_engine.nnue.evaluation", "_evaluate_position_raw"),),)), _COMPILE_DEPS),
    "search_helpers": ((_w_compile_explicit_parallel, "search_helpers", ((("search", ("_tt_deep_verify_jit", "_update_tt_fail_high_history", "_probcut_prepare_captures_jit", "_init_opponent_check_info_jit", "_is_special_move_legal_jit")),),)), _COMPILE_DEPS),
    "next_move": ((_w_compile_explicit_parallel, "_get_next_move_jit", ((("search", "_get_next_move_jit"),),)), _COMPILE_DEPS),
    "prune_lmr": ((_w_compile_explicit_parallel, "prune_lmr", ((("search", ("_prune_shallow_capture_jit", "_prune_shallow_quiet_noncheck_jit", "_compute_lmr_reduction_jit")),),)), _COMPILE_DEPS),
    "qs_incheck": ((_w_compile_explicit_parallel, "qs_incheck", ((("search", "_qs_in_check_raw"),),)), _COMPILE_DEPS),
    "qs": ((_w_compile_explicit_parallel, "_quiescence_search_raw", ((("search", "_quiescence_search_raw"),),)), _COMPILE_DEPS),
    "post_heur": ((_w_compile_explicit_parallel, "post_heuristics", ((("search", "_update_post_search_heuristics"),),)), _COMPILE_DEPS),
    "search_tail": ((_w_compile_explicit_parallel, "search_tail", ((("search", ("_search_lmr_research_raw", "_search_finalize_node_raw")),),)), _COMPILE_DEPS),
    "search_cold": ((_w_compile_explicit_parallel, "search_cold", ((("search", ("_try_nmp_raw", "_try_probcut_raw", "_try_singular_ext_raw")),),)), _COMPILE_DEPS),
    "preloop_prune": ((_w_compile_explicit_parallel, "preloop_prune", ((("search", "_search_preloop_prune_raw"),),)), _COMPILE_DEPS),
    "main_search": ((_w_compile_explicit_parallel, "_search_raw", ((("search", "_search_raw"),),)), _COMPILE_DEPS),
    "smp": ((_w_compile_explicit_parallel, "_lazy_smp_helper_loop_jit", ((("search", "_lazy_smp_helper_loop_jit"),),)), _COMPILE_DEPS),
}

_LOAD_ALL_BATCHES = (
    (
        ("board_operations", ("_make_special_move_raw", "_unmake_special_move_raw")),
        ("move_generator", ("get_pinned_pieces_ptr", "get_blockers_for_king_ptr", "is_square_attacked_with_occ_raw", "is_move_pseudo_legal_raw", "generate_pseudo_legal_moves_raw", "generate_evasions_raw", "generate_evasion_captures_raw", "generate_evasion_quiets_raw", "generate_pseudo_legal_quiets_raw", "generate_pseudo_legal_captures_raw")),
        ("pawns", "_evaluate_pawn_structure_miss_ptr"),
        ("material", "_fill_material_table_ptr"),
        ("see", ("_see_core_raw", "_see_ge_core_raw")),
        ("search_heuristics", ("_is_repetition_raw", "_has_upcoming_repetition_raw")),
    ),
    (
        ("board_operations", ("make_move_undo_raw", "unmake_move_undo_raw")),
        ("move_generator", "generate_legal_moves_buffer"),
        ("endgame", ("_eval_kxk", "_get_specialized_scale_factor")),
        ("search_heuristics", "_score_quiet_check_bonus_ptr"),
        ("search", ("_is_qs_stalemate_raw", "_compute_in_check_evasion_info", "_apply_correction_history_raw", "_update_tt_fail_high_history", "_prune_shallow_capture_jit", "_prune_shallow_quiet_noncheck_jit", "_compute_lmr_reduction_jit", "_tt_deep_verify_jit", "_probcut_prepare_captures_jit", "_init_opponent_check_info_jit", "_is_special_move_legal_jit")),
    ),
    (
        ("endgame", ("_get_endgame_scale_factor_core", "evaluate_special_endgame_with_material_ptr")),
        ("evaluation", ("evaluate_passed_pawns_ptr", "_evaluate_amt_ks_ptr", "_evaluate_king_pawn_endgame_ptr")),
        ("search_heuristics", "_score_quiets_raw"),
        ("search", "_get_next_move_jit"),
    ),
    (
        ("evaluation", "_evaluate_position_raw"),
        ("chess_engine.nnue.nnue_net", ("_nnue_refresh_perspective_raw", "nnue_init_root_raw", "_nnue_ensure_accumulators_raw", "nnue_forward_raw")),
        ("chess_engine.nnue.evaluation", "_evaluate_position_raw"),
    ),
    (
        ("search", ("_qs_in_check_raw", "_update_post_search_heuristics", "_try_nmp_raw", "_try_singular_ext_raw", "_search_finalize_node_raw")),
    ),
    (
        ("search", ("_quiescence_search_raw",)),
    ),
    (
        ("search", ("_try_probcut_raw", "_search_lmr_research_raw")),
    ),
    (
        ("search", ("_search_preloop_prune_raw",)),
    ),
    (
        ("search", ("_search_raw", "_lazy_smp_helper_loop_jit")),
    ),
)
_SEARCH_MAIN_BATCHES = _LOAD_ALL_BATCHES


DEFAULT_COMPILE_WORKERS = 8


def warmup_classical_parallel(max_workers: int = DEFAULT_COMPILE_WORKERS, clear_cache: bool = False, verbose: bool = True) -> dict:
    """Execute topological parallel cold JIT compilation across all classical kernels."""
    t_total = time.perf_counter()
    removed = clear_classical_numba_cache() if clear_cache else 0
    if verbose and clear_cache:
        print(f"Cleared {removed} classical Numba cache files.")
    wave_reports, all_warnings, completed, in_flight, pending = [], [], set(), {}, set(DAG_TASKS)
    preimported = False
    with ProcessPoolExecutor(max_workers=max(1, int(max_workers)), mp_context=multiprocessing.get_context("spawn"), initializer=_init_defer_worker) as pool:
        while pending or in_flight:
            ordered = [n for n in _TASK_PRIORITY if n in pending] + sorted(n for n in pending if n not in _TASK_PRIORITY)
            for name in ordered:
                if all(dep in completed for dep in DAG_TASKS[name][1]):
                    in_flight[pool.submit(_run_timed_task, *DAG_TASKS[name][0])] = name
            pending.difference_update(in_flight.values())
            if not preimported and in_flight:
                preimported = True
                import numba as _nb_pre, numpy as _np_pre  # noqa: F401
            if in_flight:
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    name = in_flight.pop(fut)
                    dt, detail, warn_msgs = fut.result()
                    completed.add(name)
                    wave_reports.append((name, dt, [(detail, dt)]))
                    all_warnings.extend(f"[{name}:{detail}] {m}" for m in warn_msgs)
                    if verbose:
                        print(f"DAG [{detail}]: {dt:.2f}s")

    prev_defer = os.environ.get("CHESS_NUMBA_DEFER_EAGER")
    os.environ["CHESS_NUMBA_DEFER_EAGER"] = "1"
    try:
        dt_s, detail_s, warn_s = _run_timed_task(_w_load_and_warmup)
        all_warnings.extend(f"[Verify:{detail_s}] {m}" for m in warn_s)
        wave_reports.append(("Verify (load_and_warmup)", dt_s, [(detail_s, dt_s)]))
        if verbose:
            print(f"Verify (load_and_warmup): {dt_s:.2f}s")
    finally:
        if prev_defer is None:
            os.environ.pop("CHESS_NUMBA_DEFER_EAGER", None)
        else:
            os.environ["CHESS_NUMBA_DEFER_EAGER"] = prev_defer

    total_elapsed = time.perf_counter() - t_total
    cache_count, cache_bytes = inspect_classical_cache_stats()
    if verbose:
        print(f"TOTAL: {total_elapsed:.2f}s | cache_files={cache_count} ({cache_bytes / (1024 * 1024):.2f} MiB) | warnings={len(all_warnings)}")
        for w_msg in all_warnings:
            print(f"  WARNING: {w_msg}")
    return {"total_seconds": total_elapsed, "cleared_files": removed, "waves": wave_reports, "cache_files": cache_count, "cache_bytes": cache_bytes, "warnings": all_warnings}


def _main() -> None:
    parser = argparse.ArgumentParser(description="Topological parallel JIT warmup for chess_engine.classical_old")
    parser.add_argument("--workers", type=int, default=DEFAULT_COMPILE_WORKERS, help=f"Max worker processes (default: {DEFAULT_COMPILE_WORKERS})")
    parser.add_argument("--clear-cache", action="store_true", help="Delete classical .nbi/.nbc files before compiling")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args()
    warmup_classical_parallel(max_workers=args.workers, clear_cache=args.clear_cache, verbose=not args.quiet)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _main()
