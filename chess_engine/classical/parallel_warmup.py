"""
Topological parallel Numba JIT cold compiler & disk-cache prewarmer.

Splits `chess_engine/classical` cold compilation into 8 dependency-ordered waves
using `ProcessPoolExecutor` (`spawn` context on Windows) so independent
leaf/mid modules compile concurrently into `chess_engine/classical/__pycache__`
without competing writes to `.nbi`/`.nbc` cache entries before `search` compiles.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import time
import warnings


STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
EVASION_FEN = "4k3/8/8/8/8/8/4R3/4K3 b - - 0 1"
KIWIPETE_FEN = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


def clear_classical_numba_cache() -> int:
    """Remove all Numba `.nbi`/`.nbc` disk-cache files for `chess_engine/classical`."""
    cache_dir = Path(__file__).resolve().parent / "__pycache__"
    if not cache_dir.is_dir():
        return 0
    removed = 0
    for pattern in ("*.nbi", "*.nbc"):
        for fp in cache_dir.glob(pattern):
            try:
                fp.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def inspect_classical_cache_stats() -> tuple[int, int]:
    """Return `(file_count, total_bytes)` of cached `.nbi`/`.nbc` artifacts."""
    cache_dir = Path(__file__).resolve().parent / "__pycache__"
    if not cache_dir.is_dir():
        return (0, 0)
    count = 0
    total_bytes = 0
    for pattern in ("*.nbi", "*.nbc"):
        for fp in cache_dir.glob(pattern):
            try:
                total_bytes += fp.stat().st_size
                count += 1
            except OSError:
                pass
    return (count, total_bytes)


def _run_timed_task(fn):
    """Execute one compilation task with timing & Numba warning capture."""
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        detail = fn()
    dt = time.perf_counter() - t0
    warn_msgs = [
        f"{type(w.message).__name__}: {w.message}"
        for w in caught
        if "numba" in str(w.category).lower() or "cache" in str(w.message).lower()
    ]
    return dt, detail, warn_msgs


# ---------------------------------------------------------------------------
# Wave 1–7 workers (strictly top-level picklable callables for Windows spawn)
# ---------------------------------------------------------------------------

def _w_transposition_table():
    import numpy as np
    from chess_engine.classical.transposition_table import (
        clear_transposition_table,
        create_transposition_table,
        hashfull,
        penalize_tt,
        probe_tt,
        probe_tt_best_move,
        probe_tt_snapshot,
        store_tt,
    )

    tt = create_transposition_table(1)
    clear_transposition_table(tt)
    store_tt(
        tt, np.uint64(1), np.int32(1), np.int32(10), np.int16(10),
        np.int32(0), np.uint16(100), np.uint8(1), True,
    )
    probe_tt(tt, np.uint64(1))
    probe_tt_snapshot(tt, np.uint64(1))
    probe_tt_best_move(tt, np.uint64(1))
    penalize_tt(tt, np.uint64(1), np.int32(50))
    hashfull(tt, np.uint8(1))
    return "transposition_table"


def _w_bitboard_utils():
    import numpy as np
    from chess_engine.classical.bitboard_utils import (
        count_bits,
        find_piece_type_on_square_side,
        get_lsb_index,
        get_msb_index,
        mb_get,
        mb_set,
    )

    p_bbs = np.zeros(12, dtype=np.uint64)
    p_bbs[0] = np.uint64(1 << 8)
    g_state = np.zeros(18, dtype=np.uint64)
    get_lsb_index(np.uint64(0x80))
    get_msb_index(np.uint64(0x80))
    count_bits(np.uint64(0xFF))
    mb_set(g_state, 8, 0)
    mb_get(g_state, 8)
    find_piece_type_on_square_side(p_bbs, 8, 0)
    return "bitboard_utils"


def _w_material():
    import numpy as np
    import chess_engine.classical.constants as _classical_constants
    from chess_engine.classical.material import _trunc_div, compute_imbalance
    from tune_eval_match.eval_weights import default_eval_weights

    ew = np.ascontiguousarray(default_eval_weights(_classical_constants), dtype=np.int32)
    _trunc_div(np.int32(-10), np.int32(3))
    compute_imbalance(
        np.int32(8), np.int32(2), np.int32(2), np.int32(2), np.int32(1),
        np.int32(8), np.int32(2), np.int32(2), np.int32(2), np.int32(1),
        ew,
    )
    return "material"


def _w_move():
    import numpy as np
    from chess_engine.classical.move import (
        encode_move,
        get_from_square,
        get_promotion_piece,
        get_special_move_flag,
        get_to_square,
    )

    m = encode_move(12, 28, 0, 0)
    get_from_square(np.uint16(m))
    get_to_square(np.uint16(m))
    get_promotion_piece(np.uint16(m))
    get_special_move_flag(np.uint16(m))
    return "move"


def _w_engine_types():
    from chess_engine.classical.engine_types import create_default_search_context

    create_default_search_context(1)
    return "engine_types"


def _w_zobrist():
    import numpy as np
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.zobrist import compute_initial_hash, get_tt_key

    p_bbs, _, g_state = parse_fen(STARTPOS_FEN)
    raw = compute_initial_hash(p_bbs, g_state)
    get_tt_key(np.uint64(raw), np.int32(0))
    return "zobrist"


def _w_board_operations():
    import numpy as np
    from chess_engine.classical.board_operations import (
        find_piece_type_for_square,
        make_move,
        make_move_undo,
        make_null_move,
        unmake_move,
        unmake_move_undo,
    )
    from chess_engine.classical.engine_types import create_default_search_context
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.move import encode_move

    sc = create_default_search_context(1)
    p_bbs, o_bbs, g_state = parse_fen(STARTPOS_FEN)
    mv = np.uint16(encode_move(12, 28, 0, 0))
    undo_stack = sc.undo_stack
    find_piece_type_for_square(p_bbs, 12, 0)
    make_move_undo(p_bbs, o_bbs, g_state, mv, undo_stack, np.int32(0))
    unmake_move_undo(p_bbs, o_bbs, g_state, mv, undo_stack, np.int32(0))
    info = make_move(p_bbs, o_bbs, g_state, mv)
    unmake_move(p_bbs, o_bbs, g_state, mv, info)
    make_null_move(g_state)
    return "board_operations"


def _w_move_generator():
    import numpy as np
    from chess_engine.classical.engine_types import create_default_search_context
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.move_generator import (
        _is_in_check_jit,
        generate_evasion_captures_buffer,
        generate_evasion_quiets_buffer,
        generate_evasions_buffer,
        generate_legal_moves_buffer,
        generate_pseudo_legal_captures_buffer,
        generate_pseudo_legal_moves_buffer,
        generate_pseudo_legal_quiets_buffer,
        get_blockers_for_king,
        get_pinned_pieces,
        get_queen_attacks,
        has_sufficient_material,
        is_move_pseudo_legal,
        is_square_attacked,
        is_square_attacked_with_occ,
    )

    sc = create_default_search_context(1)
    buf = sc.moves_buffer

    p_bbs, o_bbs, g_state = parse_fen(KIWIPETE_FEN)
    cnt = generate_legal_moves_buffer(p_bbs, o_bbs, g_state, buf, np.int32(0))
    generate_pseudo_legal_moves_buffer(p_bbs, o_bbs, g_state, buf, np.int32(1))
    cap_end = generate_pseudo_legal_captures_buffer(p_bbs, o_bbs, g_state, buf, np.int32(2))
    generate_pseudo_legal_quiets_buffer(p_bbs, o_bbs, g_state, buf, np.int32(2), cap_end)
    if cnt > 0:
        is_move_pseudo_legal(p_bbs, o_bbs, g_state, buf[0, 0])
    is_square_attacked(p_bbs, o_bbs, np.int32(4), np.int32(1))
    is_square_attacked_with_occ(p_bbs, np.int32(4), o_bbs[2], np.int32(1))
    get_pinned_pieces(p_bbs, o_bbs, np.int32(0))
    get_blockers_for_king(p_bbs, o_bbs, np.uint8(0))
    _is_in_check_jit(p_bbs, o_bbs, g_state)
    has_sufficient_material(p_bbs)
    get_queen_attacks(np.int64(27), o_bbs[2])

    ep_bbs, eo_bbs, eg_state = parse_fen(EVASION_FEN)
    generate_evasions_buffer(ep_bbs, eo_bbs, eg_state, buf, np.int32(3))
    ev_cap_end = generate_evasion_captures_buffer(
        ep_bbs, eo_bbs, eg_state, buf, np.int32(4), np.int32(1), np.uint64(0x1010101010101000)
    )
    generate_evasion_quiets_buffer(
        ep_bbs, eo_bbs, eg_state, buf, np.int32(4), ev_cap_end, np.int32(1), np.uint64(0x1010101010101000)
    )
    return "move_generator"


def _w_pawns():
    import numpy as np
    from chess_engine.classical.constants import PAWN_KEY_INDEX
    from chess_engine.classical.engine_types import create_default_search_context
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.pawns import (
        evaluate_pawn_structure,
        evaluate_pawn_structure_cached,
        evaluate_piece_coordination,
    )

    sc = create_default_search_context(1)
    p_bbs, _, g_state = parse_fen(KIWIPETE_FEN)
    evaluate_pawn_structure(p_bbs, np.uint8(g_state[1]), sc.eval_weights)
    evaluate_pawn_structure_cached(p_bbs, g_state[PAWN_KEY_INDEX], np.uint8(g_state[1]), sc)
    counts = (
        np.int32(8), np.int32(2), np.int32(2), np.int32(2), np.int32(1), np.int32(1),
        np.int32(8), np.int32(2), np.int32(2), np.int32(2), np.int32(1), np.int32(1),
    )
    evaluate_piece_coordination(p_bbs, counts)
    return "pawns"


def _w_see():
    import numpy as np
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.see import _see_ge_jit, _see_jit

    p_bbs, o_bbs, _ = parse_fen(KIWIPETE_FEN)
    _see_jit(p_bbs, o_bbs, 0, 28, 35, np.uint64(0), np.uint64(0), 1, 0, 5)
    _see_ge_jit(p_bbs, o_bbs, 0, 28, 35, 0, np.uint64(0), np.uint64(0), 1, 0, 5)
    return "see"


def _w_endgame():
    import numpy as np
    from chess_engine.classical.constants import EG_MATERIAL_VALUES, MG_MATERIAL_VALUES
    from chess_engine.classical.endgame import (
        evaluate_special_endgame_with_material,
        get_endgame_scale_factor_with_counts,
    )
    from chess_engine.classical.fen_parser import parse_fen

    p_bbs, o_bbs, g_state = parse_fen("4k3/4P3/4K3/8/8/8/8/8 w - - 0 1")
    evaluate_special_endgame_with_material(
        p_bbs, o_bbs, g_state, np.int32(0),
        MG_MATERIAL_VALUES[0], MG_MATERIAL_VALUES[1], MG_MATERIAL_VALUES[2],
        MG_MATERIAL_VALUES[3], MG_MATERIAL_VALUES[4],
        EG_MATERIAL_VALUES[0], EG_MATERIAL_VALUES[1], EG_MATERIAL_VALUES[2],
        EG_MATERIAL_VALUES[3], EG_MATERIAL_VALUES[4],
    )
    get_endgame_scale_factor_with_counts(
        p_bbs, o_bbs, g_state, np.int32(0), np.int32(200),
        np.int32(1), np.int32(0), np.int32(0), np.int32(0), np.int32(0),
        np.int32(0), np.int32(0), np.int32(0), np.int32(0), np.int32(0),
        np.int8(20), np.int8(4),
    )
    return "endgame"


def _w_search_heuristics():
    import numpy as np
    from chess_engine.classical.constants import NO_MOVE, PAWN_HISTORY_MASK, PAWN_KEY_INDEX
    from chess_engine.classical.engine_types import create_default_search_context
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.move_generator import (
        generate_pseudo_legal_captures_buffer,
        generate_pseudo_legal_quiets_buffer,
    )
    from chess_engine.classical.search_heuristics import (
        _has_upcoming_repetition_jit,
        _is_repetition_jit,
        _score_quiets_core,
        compute_lmr_reduction_1024,
        get_continuation_pruning_score,
        get_lmr_stat_score,
        get_quiet_stat_score,
        partial_insertion_sort_moves,
        score_captures_lazy,
        score_captures_with_tt_lazy,
        update_continuation_histories_all,
        update_quiet_stats_on_tt_hit,
    )

    sc = create_default_search_context(1)
    p_bbs, o_bbs, g_state = parse_fen(KIWIPETE_FEN)
    pawn_key_idx = np.uint64(g_state[PAWN_KEY_INDEX] & PAWN_HISTORY_MASK)
    moves = sc.moves_buffer[0]
    scores = sc.move_scores[0]

    cap_end = generate_pseudo_legal_captures_buffer(p_bbs, o_bbs, g_state, sc.moves_buffer, np.int32(0))
    q_end = generate_pseudo_legal_quiets_buffer(p_bbs, o_bbs, g_state, sc.moves_buffer, np.int32(0), cap_end)

    score_captures_lazy(
        p_bbs, o_bbs, g_state, moves, scores,
        np.int32(0), np.int32(cap_end), sc,
        np.uint64(0), np.uint64(0), np.int32(0),
    )
    score_captures_with_tt_lazy(
        p_bbs, o_bbs, g_state, moves, scores,
        np.int32(cap_end), np.uint16(NO_MOVE),
        np.uint64(0), np.uint64(0), sc, np.int32(0),
    )
    _score_quiets_core(
        p_bbs, o_bbs, g_state, moves, scores,
        np.int64(cap_end), np.int64(q_end), sc, np.int64(0),
        np.uint16(NO_MOVE), np.uint16(NO_MOVE), np.uint16(NO_MOVE),
        pawn_key_idx, np.uint64(0), np.uint64(0),
        np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0),
    )
    partial_insertion_sort_moves(moves, scores, np.int32(cap_end), np.int32(q_end), np.int32(-32768))
    compute_lmr_reduction_1024(np.int32(4), np.int32(2), False, 100, 1024)
    get_lmr_stat_score(sc, np.int32(0), 12, 28, 0)
    get_quiet_stat_score(sc, np.int32(0), 12, 28, 0, pawn_key_idx)
    get_continuation_pruning_score(sc, np.int32(0), 0, 28, pawn_key_idx)
    if q_end > cap_end:
        mv = moves[cap_end]
        update_quiet_stats_on_tt_hit(sc, mv, np.int8(0), np.int64(28), pawn_key_idx, np.int32(10), np.int32(0))
        update_continuation_histories_all(sc, np.int32(0), mv, np.int8(0), np.int32(10))
    _is_repetition_jit(g_state[4], np.int32(0), np.int32(0), sc)
    _has_upcoming_repetition_jit(o_bbs, g_state[0], g_state[4], np.int32(0), np.int32(0), sc)
    return "search_heuristics"


def _w_evaluation():
    from chess_engine.classical.engine_types import create_default_search_context
    from chess_engine.classical.evaluation import _evaluate_position_jit
    from chess_engine.classical.fen_parser import parse_fen

    sc = create_default_search_context(1)
    p_bbs, o_bbs, g_state = parse_fen(KIWIPETE_FEN)
    _evaluate_position_jit(p_bbs, o_bbs, g_state, False, sc)
    _evaluate_position_jit(p_bbs, o_bbs, g_state, True, sc)
    return "evaluation"


# ---------------------------------------------------------------------------
# Wave 8 (search, in caller process): timed across import, IDS, SMP
# ---------------------------------------------------------------------------

def _w_search_import():
    import chess_engine.classical.search  # noqa: F401 (compiles eager explicit sigs)

    return "search_import"


def _w_search_main():
    from chess_engine.classical.engine_types import create_default_search_context
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.search import iterative_deepening_search

    sc = create_default_search_context(1)
    p_bbs, o_bbs, g_state = parse_fen(STARTPOS_FEN)
    iterative_deepening_search(
        p_bbs, o_bbs, g_state, 1,
        {"optimum_time": 0, "maximum_time": 0},
        sc, verbose=False,
    )
    return "search_main"


def _w_search_smp():
    import numpy as np
    from chess_engine.classical.engine_types import create_default_search_context
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.search import _lazy_smp_helper_loop_jit

    sc = create_default_search_context(1)
    p_bbs, o_bbs, g_state = parse_fen(STARTPOS_FEN)
    _lazy_smp_helper_loop_jit(
        p_bbs, o_bbs, g_state,
        np.int32(1), sc, np.int32(1), sc.game_history, np.int32(0), np.uint8(0),
    )
    return "search_smp"


TOPOLOGICAL_WAVES = (
    ("Wave 1 (leaves)", (_w_transposition_table, _w_bitboard_utils, _w_material, _w_move)),
    ("Wave 2 (state/hash)", (_w_engine_types, _w_zobrist)),
    ("Wave 3 (board_ops)", (_w_board_operations,)),
    ("Wave 4 (movegen)", (_w_move_generator,)),
    ("Wave 5 (pawns+see)", (_w_pawns, _w_see)),
    ("Wave 6 (endgame+heuristics)", (_w_endgame, _w_search_heuristics)),
    ("Wave 7 (evaluation)", (_w_evaluation,)),
)


def warmup_classical_parallel(
    max_workers: int = 4,
    clear_cache: bool = False,
    verbose: bool = True,
) -> dict:
    """
    Cold- or warm-compile `chess_engine/classical` across 8 dependency-ordered waves.

    Waves 1–7 run leaf/mid/eval modules across worker processes before Wave 8
    compiles `search` (`import`, `iterative_deepening_search`, `_lazy_smp_helper_loop_jit`)
    in the caller process with zero eager-import cache contention.
    """
    t_total = time.perf_counter()
    removed = clear_classical_numba_cache() if clear_cache else 0
    if verbose and clear_cache:
        print(f"Cleared {removed} classical Numba cache files.")

    wave_reports = []
    all_warnings = []
    mp_ctx = multiprocessing.get_context("spawn")
    workers = max(1, int(max_workers))

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        for wave_name, tasks in TOPOLOGICAL_WAVES:
            t_w = time.perf_counter()
            futures = [pool.submit(_run_timed_task, fn) for fn in tasks]
            task_results = [fut.result() for fut in futures]
            w_elapsed = time.perf_counter() - t_w
            details = []
            for dt, detail, warn_msgs in task_results:
                details.append((detail, dt))
                for msg in warn_msgs:
                    all_warnings.append(f"[{wave_name}:{detail}] {msg}")
            wave_reports.append((wave_name, w_elapsed, details))
            if verbose:
                parts = ", ".join(f"{name}={dt:.2f}s" for name, dt in details)
                print(f"{wave_name}: {w_elapsed:.2f}s ({parts})")

    for sub_name, sub_fn in (
        ("Wave 8a (search_import)", _w_search_import),
        ("Wave 8b (search_main)", _w_search_main),
        ("Wave 8c (search_smp)", _w_search_smp),
    ):
        dt_s, detail_s, warn_s = _run_timed_task(sub_fn)
        for msg in warn_s:
            all_warnings.append(f"[{sub_name}:{detail_s}] {msg}")
        wave_reports.append((sub_name, dt_s, [(detail_s, dt_s)]))
        if verbose:
            print(f"{sub_name}: {dt_s:.2f}s")

    total_elapsed = time.perf_counter() - t_total
    cache_count, cache_bytes = inspect_classical_cache_stats()
    if verbose:
        print(
            f"TOTAL: {total_elapsed:.2f}s | cache_files={cache_count} "
            f"({cache_bytes / (1024 * 1024):.2f} MiB) | warnings={len(all_warnings)}"
        )
        for w_msg in all_warnings:
            print(f"  WARNING: {w_msg}")

    return {
        "total_seconds": total_elapsed,
        "cleared_files": removed,
        "waves": wave_reports,
        "cache_files": cache_count,
        "cache_bytes": cache_bytes,
        "warnings": all_warnings,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Topological parallel JIT warmup for chess_engine.classical")
    parser.add_argument("--workers", type=int, default=4, help="Max worker processes per wave (default: 4)")
    parser.add_argument("--clear-cache", action="store_true", help="Delete classical .nbi/.nbc files before compiling")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-wave progress output")
    args = parser.parse_args()
    warmup_classical_parallel(
        max_workers=args.workers,
        clear_cache=args.clear_cache,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _main()
