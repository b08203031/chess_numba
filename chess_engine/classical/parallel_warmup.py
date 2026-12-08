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
    cache_dir = Path(__file__).resolve().parent / "__pycache__"
    if cache_dir.is_dir():
        for pattern in ("*.nbi", "*.nbc"):
            yield from cache_dir.glob(pattern)


def clear_classical_numba_cache() -> int:
    removed = 0
    for fp in _iter_cache_files():
        try:
            fp.unlink(); removed += 1
        except OSError:
            pass
    return removed


def inspect_classical_cache_stats() -> tuple[int, int]:
    count = total_bytes = 0
    for fp in _iter_cache_files():
        try:
            total_bytes += fp.stat().st_size; count += 1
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


def _w_compile_explicit(label: str, batches):
    from chess_engine.classical.engine_types import compile_explicit
    for batch in batches:
        fns = [getattr(import_module(f"chess_engine.classical.{m}"), s) for m, syms in batch for s in ((syms,) if isinstance(syms, str) else syms)]
        compile_explicit(*fns)
    return label


def _w_transposition_table():
    import numpy as np
    from chess_engine.classical import transposition_table as m
    tt = m.create_transposition_table(1); m.clear_transposition_table(tt)
    m.store_tt(tt, np.uint64(1), np.int32(1), np.int32(10), np.int16(10), np.int32(0), np.uint16(100), np.uint8(1), True)
    m.probe_tt(tt, np.uint64(1)); m.probe_tt_snapshot(tt, np.uint64(1)); m.probe_tt_best_move(tt, np.uint64(1))
    m.penalize_tt(tt, np.uint64(1), np.int32(50)); m.hashfull(tt, np.uint8(1))
    return "transposition_table"


def _w_bitboard_utils():
    import numpy as np
    from chess_engine.classical import bitboard_utils as m
    p_bbs, g_state = np.zeros(12, dtype=np.uint64), np.zeros(18, dtype=np.uint64); p_bbs[0] = np.uint64(1 << 8)
    m.get_lsb_index(np.uint64(0x80)); m.get_msb_index(np.uint64(0x80)); m.count_bits(np.uint64(0xFF))
    m.mb_set(g_state, 8, 0); m.mb_get(g_state, 8); m.find_piece_type_on_square_side(p_bbs, 8, 0)
    return "bitboard_utils"


def _w_material():
    import numpy as np
    import chess_engine.classical.constants as c
    from chess_engine.classical.material import _probe_material_table_raw, _trunc_div, compute_imbalance
    from tune_eval_match.eval_weights import default_eval_weights
    ew = np.ascontiguousarray(default_eval_weights(c), dtype=np.int32)
    mt = np.zeros(8192, dtype=np.dtype([("key", np.uint64), ("ew_sig", np.uint64), ("mg_val", np.int32), ("eg_val", np.int32), ("npm", np.int32), ("phase", np.int32)]))
    args10 = (np.int32(8), np.int32(2), np.int32(2), np.int32(2), np.int32(1)) * 2
    _trunc_div(np.int32(-10), np.int32(3)); compute_imbalance(*args10, ew); _probe_material_table_raw(*args10, ew, mt)
    return "material"


def _w_move():
    import numpy as np
    from chess_engine.classical import move as m
    mv = np.uint16(m.encode_move(12, 28, 0, 0))
    m.get_from_square(mv); m.get_to_square(mv); m.get_promotion_piece(mv); m.get_special_move_flag(mv)
    return "move"


def _w_engine_types():
    from chess_engine.classical.engine_types import create_default_search_context
    create_default_search_context(1); return "engine_types"


def _w_zobrist():
    import numpy as np
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.zobrist import compute_initial_hash, get_tt_key
    p_bbs, _, g_state = parse_fen(STARTPOS_FEN)
    get_tt_key(np.uint64(compute_initial_hash(p_bbs, g_state)), np.int32(0)); return "zobrist"


def _w_board_operations():
    import numpy as np
    from chess_engine.classical import board_operations as b
    from chess_engine.classical.engine_types import create_default_search_context
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.move import encode_move
    sc, (p_bbs, o_bbs, g_state), mv = create_default_search_context(1), parse_fen(STARTPOS_FEN), np.uint16(encode_move(12, 28, 0, 0))
    b.find_piece_type_for_square(p_bbs, 12, 0); b.make_move_undo(p_bbs, o_bbs, g_state, mv, sc.undo_stack, np.int32(0)); b.unmake_move_undo(p_bbs, o_bbs, g_state, mv, sc.undo_stack, np.int32(0))
    info = b.make_move(p_bbs, o_bbs, g_state, mv); b.unmake_move(p_bbs, o_bbs, g_state, mv, info); b.make_null_move(g_state)
    return "board_operations"


def _w_movegen_init():
    import chess_engine.classical.move_generator  # noqa: F401
    return "movegen_init"


def _w_movegen_attacks():
    import numpy as np
    from chess_engine.classical.engine_types import compile_explicit
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical import move_generator as mg
    compile_explicit(mg.is_square_attacked_with_occ, mg.is_move_pseudo_legal)
    p_bbs, o_bbs, g_state = parse_fen(KIWIPETE_FEN)
    mg.is_square_attacked(p_bbs, o_bbs, np.int32(4), np.int32(1)); mg.get_pinned_pieces(p_bbs, o_bbs, np.int32(0)); mg.get_blockers_for_king(p_bbs, o_bbs, np.uint8(0))
    mg._is_in_check_jit(p_bbs, o_bbs, g_state); mg.has_sufficient_material(p_bbs); mg.get_queen_attacks(np.int64(27), o_bbs[2])
    return "movegen_attacks"


def _w_pawns():
    import numpy as np
    from chess_engine.classical.constants import PAWN_KEY_INDEX
    from chess_engine.classical.engine_types import create_default_search_context
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.pawns import evaluate_pawn_structure, evaluate_pawn_structure_raw, evaluate_piece_coordination
    sc, (p_bbs, _, g_state) = create_default_search_context(1), parse_fen(KIWIPETE_FEN)
    evaluate_pawn_structure(p_bbs, np.uint8(g_state[1]), sc.eval_weights); evaluate_pawn_structure_raw(p_bbs, g_state[PAWN_KEY_INDEX], np.uint8(g_state[1]), sc.pawn_table, sc.eval_weights)
    evaluate_piece_coordination(p_bbs, (np.int32(8), np.int32(2), np.int32(2), np.int32(2), np.int32(1), np.int32(1)) * 2); return "pawns"


def _w_see():
    import numpy as np
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.see import _see_ge_jit, _see_jit
    p_bbs, o_bbs, _ = parse_fen(KIWIPETE_FEN)
    _see_jit(p_bbs, o_bbs, 0, 28, 35, np.uint64(0), np.uint64(0), 1, 0, 5); _see_ge_jit(p_bbs, o_bbs, 0, 28, 35, 0, np.uint64(0), np.uint64(0), 1, 0, 5); return "see"


def _w_endgame():
    import numpy as np
    from chess_engine.classical.constants import EG_MATERIAL_VALUES, MG_MATERIAL_VALUES
    from chess_engine.classical.endgame import _eval_kxk, _get_endgame_scale_factor_core, _get_specialized_scale_factor, evaluate_special_endgame_with_material
    from chess_engine.classical.engine_types import compile_explicit
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.move_generator import is_square_attacked_with_occ
    compile_explicit(is_square_attacked_with_occ); compile_explicit(_eval_kxk, _get_specialized_scale_factor, _get_endgame_scale_factor_core)
    p_bbs, o_bbs, g_state = parse_fen("4k3/4P3/4K3/8/8/8/8/8 w - - 0 1")
    evaluate_special_endgame_with_material(p_bbs, o_bbs, g_state, np.int32(0), *[MG_MATERIAL_VALUES[i] for i in range(5)], *[EG_MATERIAL_VALUES[i] for i in range(5)])
    return "endgame"


def _w_search_heuristics():
    import numpy as np
    from chess_engine.classical.constants import NO_MOVE, PAWN_HISTORY_MASK, PAWN_KEY_INDEX
    from chess_engine.classical.engine_types import compile_explicit, create_default_search_context
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.move_generator import generate_pseudo_legal_captures_buffer, generate_pseudo_legal_quiets_buffer
    from chess_engine.classical import search_heuristics as sh
    compile_explicit(generate_pseudo_legal_captures_buffer, generate_pseudo_legal_quiets_buffer)
    sc, (p_bbs, o_bbs, g_state) = create_default_search_context(1), parse_fen(KIWIPETE_FEN)
    pk, moves, scores = np.uint64(g_state[PAWN_KEY_INDEX] & PAWN_HISTORY_MASK), sc.moves_buffer[0], sc.move_scores[0]
    cap_end = generate_pseudo_legal_captures_buffer(p_bbs, o_bbs, g_state, sc.moves_buffer, np.int32(0)); q_end = generate_pseudo_legal_quiets_buffer(p_bbs, o_bbs, g_state, sc.moves_buffer, np.int32(0), cap_end)
    sh.score_captures_lazy(p_bbs, o_bbs, g_state, moves, scores, np.int32(0), np.int32(cap_end), sc, np.uint64(0), np.uint64(0), np.int32(0))
    sh.score_captures_with_tt_lazy(p_bbs, o_bbs, g_state, moves, scores, np.int32(cap_end), np.uint16(NO_MOVE), np.uint64(0), np.uint64(0), sc, np.int32(0))
    sh._score_quiets_core(p_bbs, o_bbs, g_state, moves, scores, np.int64(cap_end), np.int64(q_end), sc, np.int64(0), np.uint16(NO_MOVE), np.uint16(NO_MOVE), np.uint16(NO_MOVE), pk, *([np.uint64(0)] * 7))
    sh.partial_insertion_sort_moves(moves, scores, np.int32(cap_end), np.int32(q_end), np.int32(-32768)); sh.compute_lmr_reduction_1024(np.int32(4), np.int32(2), False, 100, 1024)
    sh.get_lmr_stat_score(sc, np.int32(0), 12, 28, 0); sh.get_quiet_stat_score(sc, np.int32(0), 12, 28, 0, pk); sh.get_continuation_pruning_score(sc, np.int32(0), 0, 28, pk)
    if q_end > cap_end:
        sh.update_quiet_stats_on_tt_hit(sc, moves[cap_end], np.int8(0), np.int64(28), pk, np.int32(10), np.int32(0)); sh.update_continuation_histories_all(sc, np.int32(0), moves[cap_end], np.int8(0), np.int32(10))
    sh._is_repetition_jit(g_state[4], np.int32(0), np.int32(0), sc); sh._has_upcoming_repetition_jit(o_bbs, g_state[0], g_state[4], np.int32(0), np.int32(0), sc)
    return "search_heuristics"


def _w_search_leaf():
    import numpy as np
    from chess_engine.classical.engine_types import compile_explicit, create_default_search_context
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.move_generator import is_square_attacked_with_occ
    from chess_engine.classical import search as s
    compile_explicit(is_square_attacked_with_occ); compile_explicit(s._compute_in_check_evasion_info, s._update_tt_fail_high_history, s._is_qs_stalemate_jit)
    sc = create_default_search_context(1)
    s.apply_correction_history_score(parse_fen(STARTPOS_FEN)[2], sc, np.int32(50), np.int32(1))
    s._age_history_tables_jit(sc); s._prepare_search_context_jit(sc, sc.game_history, np.int32(0), np.uint8(1)); return "search_leaf"


def _w_eval_amt():
    import numpy as np
    from chess_engine.classical.bitboard_utils import get_lsb_index
    from chess_engine.classical.engine_types import create_default_search_context
    from chess_engine.classical.evaluation import _evaluate_attacks_mobility_threats_ew, evaluate_passed_pawns
    from chess_engine.classical.fen_parser import parse_fen
    sc, (p_bbs, o_bbs, g_state) = create_default_search_context(1), parse_fen(KIWIPETE_FEN)
    w_ksq, b_ksq, cr = get_lsb_index(p_bbs[5]), get_lsb_index(p_bbs[11]), np.uint8(g_state[1])
    res = _evaluate_attacks_mobility_threats_ew(p_bbs, o_bbs, w_ksq, b_ksq, np.uint64(0), np.uint64(0), cr, sc.eval_weights)
    evaluate_passed_pawns(p_bbs, o_bbs, np.uint64(res[0]), np.uint64(res[1]), np.uint64(0), np.uint64(0), np.int8(w_ksq), np.int8(b_ksq), sc.eval_weights)
    return "eval_amt"


def _w_warmup_verify():
    from chess_engine.classical.search import warmup_search_jit
    warmup_search_jit(); return "warmup_search_jit"


DAG_TASKS = {
    "tt": ((_w_transposition_table,), ()), "bb": ((_w_bitboard_utils,), ()), "mat": ((_w_material,), ()), "mv": ((_w_move,), ()),
    "etypes": ((_w_engine_types,), ("tt", "mat")), "zobrist": ((_w_zobrist,), ("bb",)),
    "board_ops": ((_w_board_operations,), ("etypes", "bb", "mv", "zobrist")), "mgen_init": ((_w_movegen_init,), ("bb",)), "mgen_atk": ((_w_movegen_attacks,), ("mgen_init", "mv")),
    "mgen_pseudo": ((_w_compile_explicit, "movegen_pseudo", ((("move_generator", ("generate_pseudo_legal_moves_buffer", "generate_pseudo_legal_captures_buffer", "generate_pseudo_legal_quiets_buffer")),),)), ("mgen_init", "mv")),
    "mgen_evasions": ((_w_compile_explicit, "movegen_evasions", ((("move_generator", ("generate_evasions_buffer", "generate_evasion_captures_buffer", "generate_evasion_quiets_buffer")),),)), ("mgen_init", "mv")),
    "mgen_legal": ((_w_compile_explicit, "movegen_legal", ((("move_generator", ("is_square_attacked_with_occ", "generate_pseudo_legal_moves_buffer")),), (("move_generator", "generate_legal_moves_buffer"),))), ("mgen_atk", "mgen_pseudo")),
    "pawns": ((_w_pawns,), ("etypes", "bb")), "see": ((_w_see,), ("mgen_atk", "etypes")), "endgame": ((_w_endgame,), ("mgen_atk", "pawns", "etypes")),
    "heur": ((_w_search_heuristics,), ("mgen_pseudo", "etypes")), "search_leaf": ((_w_search_leaf,), ("mgen_atk", "heur", "board_ops")),
    "eval_amt": ((_w_eval_amt,), ("mgen_atk", "etypes")),
    "eval": ((_w_compile_explicit, "evaluation", ((("endgame", ("_eval_kxk", "_get_specialized_scale_factor", "_get_endgame_scale_factor_core")),), (("evaluation", "_evaluate_position_jit"),))), ("endgame", "pawns", "mat", "eval_amt")),
    "search_helpers": ((_w_compile_explicit, "search_helpers", ((("move_generator", ("is_square_attacked_with_occ", "generate_pseudo_legal_captures_buffer")),), (("search", ("_tt_deep_verify_jit", "_probcut_prepare_captures_jit", "_init_opponent_check_info_jit", "_is_special_move_legal_jit")),))), ("mgen_atk", "mgen_pseudo", "board_ops", "heur", "see")),
    "next_move": ((_w_compile_explicit, "_get_next_move_jit", ((("move_generator", ("is_move_pseudo_legal", "generate_pseudo_legal_captures_buffer", "generate_pseudo_legal_quiets_buffer", "generate_evasion_captures_buffer", "generate_evasion_quiets_buffer")),), (("search", "_get_next_move_jit"),))), ("mgen_atk", "mgen_pseudo", "mgen_evasions", "heur", "see")),
    "prune_lmr": ((_w_compile_explicit, "prune_lmr", ((("move_generator", "is_square_attacked_with_occ"),), (("search", ("_prune_shallow_capture_jit", "_prune_shallow_quiet_noncheck_jit", "_compute_lmr_reduction_jit")),))), ("heur", "see", "mgen_atk")),
    "qs": ((_w_compile_explicit, "quiescence_search", ((("evaluation", "_evaluate_position_jit"), ("search", ("_compute_in_check_evasion_info", "_is_qs_stalemate_jit")), ("move_generator", ("is_square_attacked_with_occ", "generate_evasions_buffer", "generate_pseudo_legal_captures_buffer"))), (("search", "quiescence_search"),))), ("eval", "mgen_evasions", "mgen_pseudo", "mgen_atk", "search_leaf", "heur", "see")),
    "post_heur": ((_w_compile_explicit, "post_heuristics", ((("evaluation", "_evaluate_position_jit"),), (("search", "_update_post_search_heuristics"),))), ("eval", "search_leaf", "heur")),
}

_SEARCH_MAIN_BATCHES = (
    (("move_generator", ("is_square_attacked_with_occ", "is_move_pseudo_legal", "generate_pseudo_legal_moves_buffer", "generate_evasions_buffer", "generate_evasion_captures_buffer", "generate_evasion_quiets_buffer", "generate_legal_moves_buffer", "generate_pseudo_legal_quiets_buffer", "generate_pseudo_legal_captures_buffer")), ("endgame", ("_eval_kxk", "_get_specialized_scale_factor", "_get_endgame_scale_factor_core")), ("evaluation", "_evaluate_position_jit"), ("search", ("_is_qs_stalemate_jit", "_compute_in_check_evasion_info", "_get_next_move_jit", "quiescence_search", "_update_tt_fail_high_history", "_update_post_search_heuristics", "_prune_shallow_capture_jit", "_prune_shallow_quiet_noncheck_jit", "_compute_lmr_reduction_jit", "_tt_deep_verify_jit", "_probcut_prepare_captures_jit", "_init_opponent_check_info_jit", "_is_special_move_legal_jit"))),
    (("search", "_search"),),
)


def warmup_classical_parallel(max_workers: int = 4, clear_cache: bool = False, verbose: bool = True) -> dict:
    t_total = time.perf_counter()
    removed = clear_classical_numba_cache() if clear_cache else 0
    if verbose and clear_cache:
        print(f"Cleared {removed} classical Numba cache files.")
    wave_reports, all_warnings, completed, in_flight, pending = [], [], set(), {}, set(DAG_TASKS)
    with ProcessPoolExecutor(max_workers=max(1, int(max_workers)), mp_context=multiprocessing.get_context("spawn"), initializer=_init_defer_worker) as pool:
        while pending or in_flight:
            for name in sorted(pending):
                if all(dep in completed for dep in DAG_TASKS[name][1]):
                    in_flight[pool.submit(_run_timed_task, *DAG_TASKS[name][0])] = name
            pending.difference_update(in_flight.values())
            if in_flight:
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    name = in_flight.pop(fut); dt, detail, warn_msgs = fut.result()
                    completed.add(name); wave_reports.append((name, dt, [(detail, dt)]))
                    all_warnings.extend(f"[{name}:{detail}] {m}" for m in warn_msgs)
                    if verbose:
                        print(f"DAG [{detail}]: {dt:.2f}s")

    prev_defer = os.environ.get("CHESS_NUMBA_DEFER_EAGER"); os.environ["CHESS_NUMBA_DEFER_EAGER"] = "1"
    try:
        for sub_name, spec in (
            ("Main (_search)", (_w_compile_explicit, "_search", _SEARCH_MAIN_BATCHES)),
            ("SMP (_lazy_smp)", (_w_compile_explicit, "_lazy_smp_helper_loop_jit", ((("search", "_lazy_smp_helper_loop_jit"),),))),
            ("Verify (warmup_jit)", (_w_warmup_verify,)),
        ):
            dt_s, detail_s, warn_s = _run_timed_task(*spec)
            all_warnings.extend(f"[{sub_name}:{detail_s}] {m}" for m in warn_s); wave_reports.append((sub_name, dt_s, [(detail_s, dt_s)]))
            if verbose:
                print(f"{sub_name}: {dt_s:.2f}s")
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
    parser = argparse.ArgumentParser(description="Topological parallel JIT warmup for chess_engine.classical")
    parser.add_argument("--workers", type=int, default=4, help="Max worker processes (default: 4)")
    parser.add_argument("--clear-cache", action="store_true", help="Delete classical .nbi/.nbc files before compiling")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args()
    warmup_classical_parallel(max_workers=args.workers, clear_cache=args.clear_cache, verbose=not args.quiet)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _main()
