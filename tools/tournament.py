"""Tournament runner for the current and baseline Classical engines.

Default mode imports ``classical`` and ``classical_old`` in one Python process.
Each worker owns two independent SearchContexts, while the compiled Numba code
is shared by every worker in the same backend namespace.
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, Optional, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.match_core import (
    InProcessEngineFactory,
    SearchLimit,
    StageResult,
    UciEngine,
    UciEngineFactory,
    SPRTTest,
    calculate_elo_statistics,
    clear_numba_cache,
    close_engine_pairs,
    create_engine_pairs,
    load_openings,
    resolve_default_openings_epd,
    parse_info_line,
    parse_limit_token,
    run_stage,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENGINE1 = ROOT / "main.py"
DEFAULT_ENGINE2 = ROOT / "main_old.py"
DEFAULT_CPP_EXE = ROOT / "cpp_engine" / ("chess_cpp.exe" if os.name == "nt" else "chess_cpp")
DEFAULT_NODES = 50_000
DEFAULT_TT_MB = 128
DEFAULT_COMPILE_WORKERS = 8

# Backwards-compatible name for scripts that imported the old UCI wrapper.
Engine = UciEngine


def _compute_pcore_masks(concurrency: int) -> list[int]:
    """Return per-worker P-core affinity masks (both engines in worker w share one mask)."""
    physical_pcores = [0x01, 0x04, 0x10, 0x40]
    logical_pcores = [0x01, 0x04, 0x10, 0x40, 0x02, 0x08, 0x20, 0x80]
    pool = physical_pcores if concurrency <= len(physical_pcores) else logical_pcores
    return [pool[i % len(pool)] for i in range(max(1, int(concurrency)))]


def _load_param_dict(path_str: Optional[str]) -> dict[str, float]:
    if not path_str:
        return {}
    obj = json.loads(Path(path_str).read_text(encoding="utf-8"))
    for key in (
        "params_int",
        "mean_params_int",
        "best_l2_params",
        "ema_params",
        "theta_int",
        "best_theta_int",
        "current_params",
        "theta",
    ):
        if isinstance(obj, dict) and isinstance(obj.get(key), dict):
            return {k: float(v) for k, v in obj[key].items()}
    if isinstance(obj, dict):
        return {k: float(v) for k, v in obj.items() if isinstance(v, (int, float))}
    raise ValueError(f"Unsupported param JSON structure in {path_str}")


def _format_param_uci_option(mode: str, params: Mapping[str, float]) -> tuple[str, str]:
    if mode == "eval":
        from tune_eval_match.eval_weights import EVAL_PARAM_INDEX

        index_map: Mapping[str, int] = EVAL_PARAM_INDEX
        opt_name = "EvalWeights"
    elif mode == "search":
        from tune_search.search_param_registry import get_spec

        search_map: dict[str, int] = {}
        for k in params:
            spec = get_spec(k)
            if not spec.is_runtime or spec.runtime_index is None:
                raise ValueError(f"Search parameter {k!r} is compile-time, not runtime.")
            search_map[k] = int(spec.runtime_index)
        index_map = search_map
        opt_name = "SearchTune"
    else:
        raise ValueError(f"Unsupported --param-mode: {mode!r}")

    if not params:
        return opt_name, "default"
    parts = []
    for name, val in params.items():
        if name not in index_map:
            raise KeyError(f"Unknown {mode} parameter name: {name!r}")
        parts.append(f"{int(index_map[name])}={int(round(val))}")
    return opt_name, ",".join(parts)


def _resolve_nnue_uci_options(raw: Optional[str]) -> dict[str, object]:
    if raw is None:
        return {}
    s = raw.strip()
    low = s.lower()
    if low in ("", "off", "none", "<empty>"):
        return {"UseNNUE": False, "EvalFile": "<empty>"}
    if low == "fallback":
        return {"EvalFile": "fallback", "UseNNUE": True}
    p = Path(s)
    if p.is_file():
        return {"EvalFile": str(p.resolve()), "UseNNUE": True}
    cand = ROOT / p
    if cand.is_file():
        return {"EvalFile": str(cand.resolve()), "UseNNUE": True}
    raise FileNotFoundError(f"NNUE weights file not found: {raw}")


def _parse_sprt_pair(raw: str) -> tuple[float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"--sprt must be ELO0,ELO1, got {raw!r}")
    e0, e1 = float(parts[0]), float(parts[1])
    if e1 <= e0:
        raise ValueError("--sprt requires ELO1 > ELO0")
    return e0, e1


def _parse_env(items: Sequence[str], option: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"{option} expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"{option} contains an empty key")
        values[key] = value
    return values


def parse_limit(limit_str: str) -> dict[str, Optional[int]]:
    """Compatibility wrapper around the validated shared limit parser."""
    limit = parse_limit_token(limit_str)
    return {"time": limit.time_ms, "depth": limit.depth, "nodes": limit.nodes}


def parse_stages(stages_str: str) -> list[dict[str, object]]:
    """Parse ``games:limit`` or ``games:limit1:limit2`` stages; every stage must contain full color pairs."""
    stages: list[dict[str, object]] = []
    for raw in stages_str.split(","):
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(
                f"Invalid stage {raw!r}; expected games:limit or games:limit1:limit2"
            )
        games = int(parts[0])
        if games < 2 or games % 2:
            raise ValueError(f"Stage games must be an even integer >= 2, got {games}")
        limit1 = parse_limit_token(parts[1])
        limit2 = parse_limit_token(parts[2]) if len(parts) == 3 else limit1
        limit_str = (
            limit1.token()
            if limit1 == limit2
            else f"{limit1.token()}_vs_{limit2.token()}"
        )
        stages.append({
            "games": games,
            "limit": limit1,
            "limit1": limit1,
            "limit2": limit2,
            "limit_str": limit_str,
        })
    if not stages:
        raise ValueError("No stages were parsed")
    return stages


def _safe_token(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)


def _stage_pgn_path(
    base: Optional[str],
    stage_number: int,
    limit: SearchLimit,
    multi: bool,
    *,
    second_limit: Optional[SearchLimit] = None,
) -> str:
    output_dir = ROOT / "tournament_analysis"
    token = (
        limit.token()
        if second_limit is None or second_limit == limit
        else f"{limit.token()}_vs_{second_limit.token()}"
    )
    if base:
        path = Path(base).resolve()
        if not multi:
            return str(path)
        suffix = path.suffix or ".pgn"
        return str(path.with_name(f"{path.stem}_stage{stage_number}_{_safe_token(token)}{suffix}"))
    if multi:
        return str(output_dir / f"tournament_results_stage{stage_number}_{_safe_token(token)}.pgn")
    return str(output_dir / "tournament_results.pgn")


def _is_default_pair(engine1_path: str, engine2_path: str) -> bool:
    return (
        Path(engine1_path).resolve() == DEFAULT_ENGINE1.resolve()
        and Path(engine2_path).resolve() == DEFAULT_ENGINE2.resolve()
    )


def _select_backend(
    requested: str,
    engine1_path: str,
    engine2_path: str,
    own_book1: bool,
    own_book2: bool,
    has_uci_options: bool = False,
) -> str:
    if requested != "auto":
        selected = requested
    else:
        selected = (
            "inprocess"
            if (_is_default_pair(engine1_path, engine2_path) and not has_uci_options)
            else "uci"
        )
    if selected == "inprocess" and (own_book1 or own_book2 or has_uci_options):
        raise ValueError(
            "In-process matches do not support OwnBook or custom UCI options; use --backend uci"
        )
    return selected


def _print_result(result: StageResult, first_name: str, second_name: str) -> None:
    elo, error = calculate_elo_statistics(result.wins, result.draws, result.losses)
    print("\n=== Stage Finished ===")
    print(f"Games: {result.games}")
    print(
        f"{first_name}: {result.points:.1f} "
        f"({result.wins}W {result.draws}D {result.losses}L)"
    )
    print(f"{second_name}: {result.games - result.points:.1f}")
    if math.isinf(elo):
        print("Elo difference: beyond finite estimate (perfect or zero score)")
    else:
        print(f"Elo difference: {elo:+.2f} ±{error:.2f} (95% CI)")
    print(f"Status: {result.status}; LLR={result.llr:.2f}")
    print(f"PGN: {result.pgn_path}")


def _validate_positive_int(value: object, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer >= 1, got {value!r}")
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer >= 1, got {value!r}") from exc
    if parsed < 1:
        raise ValueError(f"{label} must be >= 1")
    return parsed


def _has_parallel_warmup(namespace: str) -> bool:
    try:
        return importlib.util.find_spec(f"{namespace}.parallel_warmup") is not None
    except (ModuleNotFoundError, ValueError, AttributeError):
        return False


def _resolve_uci_namespace(engine_path: str) -> Optional[str]:
    try:
        resolved = Path(engine_path).resolve()
    except OSError:
        return None
    if resolved == DEFAULT_ENGINE1.resolve():
        return "chess_engine.classical"
    if resolved == DEFAULT_ENGINE2.resolve():
        return "chess_engine.classical_old"
    return None


def _precompile_modules_parallel(
    targets: Sequence[tuple[str, Optional[Mapping[str, object]]]],
    compile_workers: int,
) -> None:
    """Pre-compile and warm Numba disk caches via parallel_warmup subprocesses."""
    seen: set[tuple[str, str]] = set()
    for namespace, env_extra in targets:
        ns = namespace.rstrip(".")
        if not ns or not _has_parallel_warmup(ns):
            continue
        extra = {str(k): str(v) for k, v in (env_extra or {}).items()}
        cache_key = (ns, extra.get("NUMBA_CACHE_DIR", ""))
        if cache_key in seen:
            continue
        seen.add(cache_key)
        env = dict(os.environ)
        env.update(extra)
        print(
            f"[compile] {ns}.parallel_warmup --workers {compile_workers}...",
            flush=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                f"{ns}.parallel_warmup",
                "--workers",
                str(compile_workers),
            ],
            cwd=str(ROOT),
            env=env,
            check=True,
        )


def run_tournament(
    engine1_path: str,
    engine2_path: str,
    games_count: int,
    time_ms: Optional[int],
    engine1_name: str = "Engine_A",
    engine2_name: str = "Engine_B",
    depth: Optional[int] = None,
    nodes: Optional[int] = None,
    concurrency: int = 1,
    pgn_file: Optional[str] = None,
    engine1_env: Optional[Mapping[str, object]] = None,
    engine2_env: Optional[Mapping[str, object]] = None,
    engine1_options: Optional[Mapping[str, object]] = None,
    engine2_options: Optional[Mapping[str, object]] = None,
    external_barriers: object = None,
    early_trash: bool = True,
    early_trash_min_games: int = 80,
    early_trash_max_score_pct: float = 40.0,
    early_trash_max_elo: object = None,
    own_book1: bool = False,
    own_book2: bool = False,
    use_openings: bool = True,
    use_sprt: bool = True,
    openings_epd: Optional[str] = None,
    openings_pgn: Optional[str] = None,
    opening_plies: int = 16,
    stages: Optional[Sequence[Mapping[str, object]]] = None,
    *,
    backend: str = "auto",
    engine1_module: str = "chess_engine.classical",
    engine2_module: str = "chess_engine.classical_old",
    tt_mb: int = DEFAULT_TT_MB,
    threads1: int = 1,
    threads2: int = 1,
    nodes1: Optional[int] = None,
    depth1: Optional[int] = None,
    time1_ms: Optional[int] = None,
    nodes2: Optional[int] = None,
    depth2: Optional[int] = None,
    time2_ms: Optional[int] = None,
    max_plies: int = 400,
    search_timeout_s: float = 300.0,
    sprt_elo0: float = 0.0,
    sprt_elo1: float = 10.0,
    seed: int = 0,
    compile_workers: int = DEFAULT_COMPILE_WORKERS,
    adjudicate: bool = True,
    adjudicate_win_score: int = 500,
    adjudicate_win_plies: int = 10,
    adjudicate_draw_score: int = 8,
    adjudicate_draw_min_move: int = 40,
    adjudicate_draw_plies: int = 12,
    pin_pcores: bool = False,
) -> list[StageResult]:
    """Run one or more stages while keeping the same worker pool alive."""
    del early_trash_max_elo  # Kept in the public signature for compatibility.
    if external_barriers is not None:
        raise ValueError("external_barriers belonged to the removed subprocess-JIT design")
    concurrency = _validate_positive_int(concurrency, "concurrency")
    tt_mb = _validate_positive_int(tt_mb, "tt_mb")
    threads1 = _validate_positive_int(threads1, "threads1")
    threads2 = _validate_positive_int(threads2, "threads2")
    max_plies = _validate_positive_int(max_plies, "max_plies")
    compile_workers = _validate_positive_int(compile_workers, "compile_workers")
    if float(search_timeout_s) <= 0.0:
        raise ValueError("search_timeout_s must be > 0")
    if adjudicate_win_score < 0 or adjudicate_draw_score < 0:
        raise ValueError("adjudicate scores must be >= 0")
    _validate_positive_int(adjudicate_win_plies, "adjudicate_win_plies")
    _validate_positive_int(adjudicate_draw_min_move, "adjudicate_draw_min_move")
    _validate_positive_int(adjudicate_draw_plies, "adjudicate_draw_plies")

    if stages:
        normalized: list[dict[str, object]] = []
        for stage in stages:
            if (
                "limit1" in stage
                or "limit2" in stage
                or "first_limit" in stage
                or "second_limit" in stage
            ):
                raw_l1 = stage.get("limit1", stage.get("first_limit", stage.get("limit")))
                raw_l2 = stage.get("limit2", stage.get("second_limit", raw_l1))
                limit1 = (
                    raw_l1
                    if isinstance(raw_l1, SearchLimit)
                    else SearchLimit.from_mapping(raw_l1)  # type: ignore[arg-type]
                )
                limit2 = (
                    raw_l2
                    if isinstance(raw_l2, SearchLimit)
                    else SearchLimit.from_mapping(raw_l2)  # type: ignore[arg-type]
                )
            elif isinstance(stage.get("limit"), SearchLimit):
                limit1 = limit2 = stage["limit"]
            else:
                limit1 = limit2 = SearchLimit.from_mapping(stage)
            normalized.append({
                "games": int(stage["games"]),
                "limit1": limit1,
                "limit2": limit2,
                "pgn_file": stage.get("pgn_file"),
            })
    else:
        if nodes is not None:
            shared_limit: Optional[SearchLimit] = SearchLimit(nodes=nodes)
        elif depth is not None:
            shared_limit = SearchLimit(depth=depth)
        elif time_ms is not None:
            shared_limit = SearchLimit(time_ms=time_ms)
        else:
            shared_limit = None

        def _resolve_side_limit(
            side_nodes: Optional[int],
            side_depth: Optional[int],
            side_time_ms: Optional[int],
        ) -> SearchLimit:
            if sum(value is not None for value in (side_nodes, side_depth, side_time_ms)) > 1:
                raise ValueError("Per-side limit must specify at most one of nodes/depth/time")
            if side_nodes is not None:
                return SearchLimit(nodes=side_nodes)
            if side_depth is not None:
                return SearchLimit(depth=side_depth)
            if side_time_ms is not None:
                return SearchLimit(time_ms=side_time_ms)
            if shared_limit is not None:
                return shared_limit
            return SearchLimit(nodes=DEFAULT_NODES)

        limit1 = _resolve_side_limit(nodes1, depth1, time1_ms)
        limit2 = _resolve_side_limit(nodes2, depth2, time2_ms)
        normalized = [{
            "games": int(games_count),
            "limit1": limit1,
            "limit2": limit2,
            "pgn_file": pgn_file,
        }]

    for stage in normalized:
        games = int(stage["games"])
        if games < 2 or games % 2:
            raise ValueError("Every stage must use an even game count >= 2")

    selected = _select_backend(
        backend,
        engine1_path,
        engine2_path,
        own_book1,
        own_book2,
        has_uci_options=bool(engine1_options or engine2_options),
    )
    if selected == "inprocess":
        _precompile_modules_parallel(
            [(engine1_module, engine1_env), (engine2_module, engine2_env)],
            compile_workers,
        )
        factory1 = InProcessEngineFactory(
            engine1_name,
            engine1_module,
            tt_mb=tt_mb,
            env_extra=engine1_env,
            threads=threads1,
        )
        factory2 = InProcessEngineFactory(
            engine2_name,
            engine2_module,
            tt_mb=tt_mb,
            env_extra=engine2_env,
            threads=threads2,
        )
    else:
        for path in (engine1_path, engine2_path):
            if not os.path.exists(path):
                raise FileNotFoundError(path)
        uci_targets: list[tuple[str, Optional[Mapping[str, object]]]] = []
        for path, env_extra in ((engine1_path, engine1_env), (engine2_path, engine2_env)):
            ns = _resolve_uci_namespace(path)
            if ns is not None:
                uci_targets.append((ns, env_extra))
        if uci_targets:
            _precompile_modules_parallel(uci_targets, compile_workers)
        options1: dict[str, object] = {"OwnBook": own_book1, "Hash": tt_mb, "Threads": threads1}
        if engine1_options:
            options1.update(engine1_options)
        options2: dict[str, object] = {"OwnBook": own_book2, "Hash": tt_mb, "Threads": threads2}
        if engine2_options:
            options2.update(engine2_options)
        pcore_masks = _compute_pcore_masks(concurrency) if pin_pcores else None
        factory1 = UciEngineFactory(
            engine1_name,
            engine1_path,
            options=options1,
            env_extra=engine1_env,
            search_timeout_s=search_timeout_s,
            affinity_masks=pcore_masks,
        )
        factory2 = UciEngineFactory(
            engine2_name,
            engine2_path,
            options=options2,
            env_extra=engine2_env,
            search_timeout_s=search_timeout_s,
            affinity_masks=pcore_masks,
        )

    max_pairs = max(int(stage["games"]) // 2 for stage in normalized)
    epd = resolve_default_openings_epd(ROOT, openings_epd) if (use_openings and not openings_pgn) else None
    openings = load_openings(
        epd_path=epd,
        pgn_path=openings_pgn,
        pgn_plies=opening_plies,
        enabled=use_openings,
        limit=max(max_pairs + 1024, 50_000),
        seed=seed,
    )
    random.Random(seed).shuffle(openings)
    actual_concurrency = min(int(concurrency), max_pairs)
    book_label = (
        "startpos"
        if not use_openings
        else (Path(openings_pgn).name if openings_pgn else (Path(epd).name if epd else "none"))
    )
    print(
        f"Backend: {selected}; workers={actual_concurrency}; "
        f"threads={engine1_name}:{threads1} vs {engine2_name}:{threads2}; "
        f"TT={tt_mb} MB/context; openings={len(openings)} ({book_label}); seed={seed}",
        flush=True,
    )
    if engine1_name == engine2_name:
        print(
            f"[warning] engine1_name and engine2_name are both {engine1_name!r}; "
            "PGN White/Black headers will be indistinguishable.",
            flush=True,
        )
    cpu_count = os.cpu_count()
    peak_threads = actual_concurrency * max(threads1, threads2)
    if cpu_count is not None and peak_threads > cpu_count:
        print(
            f"[warning] Requested concurrency * max_threads ({actual_concurrency} * {max(threads1, threads2)} = "
            f"{peak_threads}) exceeds CPU count ({cpu_count}); CPU contention may affect timing and NPS.",
            flush=True,
        )
    if adjudicate:
        print(
            f"Adjudication: win >= {adjudicate_win_score} cp ({adjudicate_win_plies} plies), "
            f"draw <= {adjudicate_draw_score} cp ({adjudicate_draw_plies} plies after move {adjudicate_draw_min_move})",
            flush=True,
        )
    else:
        print("Adjudication: disabled (games play until game-over or max plies)", flush=True)
    if selected == "inprocess":
        if engine1_module == engine2_module:
            print(
                f"JIT plan: {engine1_module} once; worker contexts for both sides share compiled code.",
                flush=True,
            )
        else:
            print(
                f"JIT plan: {engine1_module} once + {engine2_module} once; worker contexts share compiled code.",
                flush=True,
            )
    print(
        "Warm-up: Kiwipete depth 14 for each Python/Numba backend, then one "
        "complete startpos game at depth 1 (all results discarded).",
        flush=True,
    )

    if "warmup_workers" in inspect.signature(create_engine_pairs).parameters:
        pool = create_engine_pairs(
            factory1,
            factory2,
            actual_concurrency,
            warmup_workers=compile_workers,
        )
    else:
        pool = create_engine_pairs(factory1, factory2, actual_concurrency)
    results: list[StageResult] = []
    try:
        multi = len(normalized) > 1
        for number, stage in enumerate(normalized, 1):
            limit1 = stage["limit1"]
            limit2 = stage["limit2"]
            output = stage.get("pgn_file") or _stage_pgn_path(
                pgn_file, number, limit1, multi, second_limit=limit2
            )
            limit_summary = (
                f"limit={limit1.describe()}"
                if limit1 == limit2
                else f"{engine1_name}={limit1.describe()}; {engine2_name}={limit2.describe()}"
            )
            print(
                f"\n>>> Stage {number}/{len(normalized)}: games={stage['games']}, "
                f"{limit_summary}",
                flush=True,
            )
            result = run_stage(
                pool,
                openings,
                games=int(stage["games"]),
                first_limit=limit1,
                second_limit=limit2,
                first_name=engine1_name,
                second_name=engine2_name,
                pgn_path=str(output),
                event="Engine Tournament",
                use_sprt=use_sprt,
                sprt_elo0=sprt_elo0,
                sprt_elo1=sprt_elo1,
                early_trash=early_trash,
                early_trash_min_games=early_trash_min_games,
                early_trash_max_score_pct=early_trash_max_score_pct,
                max_plies=max_plies,
                adjudicate=adjudicate,
                adjudicate_win_score=adjudicate_win_score,
                adjudicate_win_plies=adjudicate_win_plies,
                adjudicate_draw_score=adjudicate_draw_score,
                adjudicate_draw_min_move=adjudicate_draw_min_move,
                adjudicate_draw_plies=adjudicate_draw_plies,
            )
            results.append(result)
            _print_result(result, engine1_name, engine2_name)
    finally:
        close_engine_pairs(pool)
    return results


class _SharedThreadsAction(argparse.Action):
    """Apply --threads N to both sides unless overridden by --threads1/--threads2."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        if not getattr(namespace, "_threads1_explicit", False):
            namespace.threads1 = values
        if not getattr(namespace, "_threads2_explicit", False):
            namespace.threads2 = values


class _SideThreadsAction(argparse.Action):
    """Record explicit per-side thread count so --threads cannot overwrite it."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a paired tournament between current and baseline engines.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Limits: nN=fixed nodes, dN=fixed depth, plain N=movetime ms.\n"
            "Default without a limit option: n50000.\n"
            "Examples:\n"
            "  python tools/tournament.py -c 8 --nodes 100000\n"
            "  python tools/tournament.py -c 8 --stages 200:n20000,400:n100000\n"
            "  python tools/tournament.py --engine2 main.py --name1 SMP4 --name2 SMP1 --threads1 4 --threads2 1 --nodes 50000\n"
            "  python tools/tournament.py --depth 12\n"
            "  python tools/tournament.py --time 1000"
        ),
    )
    parser.add_argument("--engine1", default=str(DEFAULT_ENGINE1))
    parser.add_argument("--engine2", default=str(DEFAULT_ENGINE2))
    parser.add_argument("--name1", default="New")
    parser.add_argument("--name2", default="Old")
    parser.add_argument("--games", type=int, default=100)
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--nodes", type=int, help=f"fixed nodes/move (default: {DEFAULT_NODES})")
    limits.add_argument("--depth", type=int, help="fixed depth/move")
    limits.add_argument("--time", type=int, help="fixed movetime in ms/move")
    limits1 = parser.add_mutually_exclusive_group()
    limits1.add_argument("--nodes1", type=int, help="override fixed nodes/move for engine 1")
    limits1.add_argument("--depth1", type=int, help="override fixed depth/move for engine 1")
    limits1.add_argument("--time1", type=int, help="override fixed movetime in ms/move for engine 1")
    limits2 = parser.add_mutually_exclusive_group()
    limits2.add_argument("--nodes2", type=int, help="override fixed nodes/move for engine 2")
    limits2.add_argument("--depth2", type=int, help="override fixed depth/move for engine 2")
    limits2.add_argument("--time2", type=int, help="override fixed movetime in ms/move for engine 2")
    parser.add_argument("--stages", metavar="SPEC", help="games:limit or games:limit1:limit2 list, e.g. 200:n20000,400:n100000")
    parser.add_argument("--concurrency", "-c", type=int, default=1, help="parallel games/independent contexts")
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        action=_SharedThreadsAction,
        help="threads for both engines unless overridden by --threads1/--threads2",
    )
    parser.add_argument(
        "--threads1",
        type=int,
        default=1,
        action=_SideThreadsAction,
        help="search threads for engine 1 (default: 1)",
    )
    parser.add_argument(
        "--threads2",
        type=int,
        default=1,
        action=_SideThreadsAction,
        help="search threads for engine 2 (default: 1)",
    )
    parser.add_argument("--backend", choices=("auto", "inprocess", "uci"), default="auto")
    parser.add_argument("--engine1-module", default="chess_engine.classical")
    parser.add_argument("--engine2-module", default="chess_engine.classical_old")
    parser.add_argument("--tt-mb", type=int, default=DEFAULT_TT_MB, help="TT MB per engine context (default: 128)")
    parser.add_argument("--pgn", help="output PGN; multi-stage adds a stage suffix")
    parser.add_argument("--engine1-env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--engine2-env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--engine1-opt",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="UCI setoption override for engine 1, e.g. EvalFile=/path/to/net.nnue (UCI backend only)",
    )
    parser.add_argument(
        "--engine2-opt",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="UCI setoption override for engine 2 (UCI backend only)",
    )
    parser.add_argument(
        "--cpp",
        action="store_true",
        help="use C++ engine (cpp_engine/chess_cpp) with UCI backend unless --engine1/--engine2 override",
    )
    parser.add_argument(
        "--nnue1",
        default=None,
        help="NNUE spec for engine 1 (candidate): off, fallback, or .nnue path (UCI backend)",
    )
    parser.add_argument(
        "--nnue2",
        default=None,
        help="NNUE spec for engine 2 (baseline): off, fallback, or .nnue path (UCI backend)",
    )
    parser.add_argument(
        "--param-mode",
        choices=("eval", "search"),
        default="search",
        help="JSON parameter type for --cand-json/--base-json (default: search)",
    )
    parser.add_argument(
        "--cand-json",
        default=None,
        help="candidate param JSON applied to engine 1 (New) via UCI EvalWeights/SearchTune",
    )
    parser.add_argument(
        "--base-json",
        default=None,
        help="baseline param JSON applied to engine 2 (Old) via UCI EvalWeights/SearchTune",
    )
    parser.add_argument(
        "--pin-pcores",
        action="store_true",
        help="pin both engines in each UCI worker to the same physical P-core mask (reduces timing noise)",
    )
    parser.add_argument("--own-book1", action="store_true", help="UCI backend only")
    parser.add_argument("--own-book2", action="store_true", help="UCI backend only")
    parser.add_argument("--no-openings", action="store_true")
    parser.add_argument(
        "--openings-epd",
        metavar="PATH",
        default=None,
        help="custom openings EPD file (default: auto data/UHO_Lichess_4852_v1.epd -> data/uho_30k.epd -> data/openings.epd)",
    )
    parser.add_argument("--openings-pgn", metavar="PATH")
    parser.add_argument("--opening-moves", type=int, default=8)
    parser.add_argument("--seed", type=int, default=time.time_ns(), help="deterministic opening shuffle seed")
    parser.add_argument("--no-sprt", action="store_true")
    parser.add_argument("--sprt", metavar="ELO0,ELO1", default=None, help="shorthand for --sprt-elo0 ELO0 --sprt-elo1 ELO1")
    parser.add_argument("--sprt-elo0", type=float, default=0.0)
    parser.add_argument("--sprt-elo1", type=float, default=10.0)
    parser.add_argument("--no-early-trash", action="store_true")
    parser.add_argument("--early-trash-min-games", type=int, default=80)
    parser.add_argument("--early-trash-max-score-pct", type=float, default=40.0)
    parser.add_argument("--max-plies", type=int, default=400)
    parser.add_argument("--search-timeout", type=float, default=300.0, metavar="SECONDS")
    parser.add_argument("--clear-cache", action="store_true", help="explicitly clear Numba caches before startup")
    parser.add_argument(
        "--compile-workers",
        type=int,
        default=DEFAULT_COMPILE_WORKERS,
        help=f"worker processes/threads for parallel JIT precompile and warm-up (default: {DEFAULT_COMPILE_WORKERS})",
    )
    parser.add_argument("--no-clear-cache", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--adjudicate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="toggle early adjudication (default: enabled; --no-adjudicate disables)",
    )
    parser.add_argument(
        "--adjudicate-win-score",
        type=int,
        default=500,
        help="centipawn threshold for win adjudication (default: 500)",
    )
    parser.add_argument(
        "--adjudicate-win-moves",
        type=int,
        default=5,
        help="consecutive full moves for win adjudication (default: 5, i.e. 10 plies)",
    )
    parser.add_argument(
        "--adjudicate-draw-score",
        type=int,
        default=8,
        help="centipawn threshold for draw adjudication (default: 8)",
    )
    parser.add_argument(
        "--adjudicate-draw-min-move",
        type=int,
        default=40,
        help="minimum move number to enable draw adjudication (default: 40)",
    )
    parser.add_argument(
        "--adjudicate-draw-moves",
        type=int,
        default=6,
        help="consecutive full moves for draw adjudication (default: 6, i.e. 12 plies)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.clear_cache and args.no_clear_cache:
            parser.error("--clear-cache conflicts with --no-clear-cache")
        if args.clear_cache:
            clear_numba_cache(str(ROOT))
        if args.no_openings and (args.openings_pgn or args.openings_epd):
            parser.error("--no-openings conflicts with --openings-epd/--openings-pgn")
        if args.openings_epd and args.openings_pgn:
            parser.error("--openings-epd conflicts with --openings-pgn")
        if args.opening_moves < 0:
            parser.error("--opening-moves must be >= 0")
        if args.stages and any(
            value is not None
            for value in (
                args.nodes, args.depth, args.time,
                args.nodes1, args.depth1, args.time1,
                args.nodes2, args.depth2, args.time2,
            )
        ):
            parser.error("--stages conflicts with --nodes/--depth/--time")
        if args.threads is not None and args.threads < 1:
            raise ValueError("--threads must be >= 1")
        if args.threads1 < 1:
            raise ValueError("--threads1 must be >= 1")
        if args.threads2 < 1:
            raise ValueError("--threads2 must be >= 1")
        engine1_env = _parse_env(args.engine1_env, "--engine1-env")
        engine2_env = _parse_env(args.engine2_env, "--engine2-env")
        engine1_options: dict[str, object] = {}
        engine2_options: dict[str, object] = {}
        engine1_options.update(_resolve_nnue_uci_options(args.nnue1))
        engine2_options.update(_resolve_nnue_uci_options(args.nnue2))
        if args.cand_json:
            opt_name, opt_val = _format_param_uci_option(args.param_mode, _load_param_dict(args.cand_json))
            engine1_options[opt_name] = opt_val
        if args.base_json:
            opt_name, opt_val = _format_param_uci_option(args.param_mode, _load_param_dict(args.base_json))
            engine2_options[opt_name] = opt_val
        engine1_options.update(_parse_env(args.engine1_opt, "--engine1-opt"))
        engine2_options.update(_parse_env(args.engine2_opt, "--engine2-opt"))

        engine1_path = args.engine1
        engine2_path = args.engine2
        backend = args.backend
        if args.cpp:
            if engine1_path == str(DEFAULT_ENGINE1):
                engine1_path = str(DEFAULT_CPP_EXE)
            if engine2_path == str(DEFAULT_ENGINE2):
                engine2_path = str(DEFAULT_CPP_EXE)
            if backend == "auto":
                backend = "uci"
        sprt_elo0, sprt_elo1 = args.sprt_elo0, args.sprt_elo1
        if args.sprt is not None:
            sprt_elo0, sprt_elo1 = _parse_sprt_pair(args.sprt)
        stages = parse_stages(args.stages) if args.stages else None
        if args.nodes is not None:
            nodes, depth, time_ms = args.nodes, None, None
        elif args.depth is not None:
            nodes, depth, time_ms = None, args.depth, None
        elif args.time is not None:
            nodes, depth, time_ms = None, None, args.time
        elif any(
            value is not None
            for value in (args.nodes1, args.depth1, args.time1, args.nodes2, args.depth2, args.time2)
        ):
            nodes, depth, time_ms = None, None, None
        else:
            nodes, depth, time_ms = DEFAULT_NODES, None, None
        run_tournament(
            engine1_path,
            engine2_path,
            args.games,
            time_ms,
            args.name1,
            args.name2,
            depth=depth,
            nodes=nodes,
            concurrency=args.concurrency,
            pgn_file=args.pgn,
            engine1_env=engine1_env,
            engine2_env=engine2_env,
            engine1_options=engine1_options,
            engine2_options=engine2_options,
            early_trash=not args.no_early_trash,
            early_trash_min_games=args.early_trash_min_games,
            early_trash_max_score_pct=args.early_trash_max_score_pct,
            own_book1=args.own_book1,
            own_book2=args.own_book2,
            use_openings=not args.no_openings,
            use_sprt=not args.no_sprt,
            openings_epd=args.openings_epd,
            openings_pgn=args.openings_pgn,
            opening_plies=args.opening_moves * 2,
            stages=stages,
            backend=backend,
            engine1_module=args.engine1_module,
            engine2_module=args.engine2_module,
            tt_mb=args.tt_mb,
            threads1=args.threads1,
            threads2=args.threads2,
            nodes1=args.nodes1,
            depth1=args.depth1,
            time1_ms=args.time1,
            nodes2=args.nodes2,
            depth2=args.depth2,
            time2_ms=args.time2,
            max_plies=args.max_plies,
            search_timeout_s=args.search_timeout,
            sprt_elo0=sprt_elo0,
            sprt_elo1=sprt_elo1,
            seed=args.seed,
            compile_workers=args.compile_workers,
            adjudicate=args.adjudicate,
            adjudicate_win_score=args.adjudicate_win_score,
            adjudicate_win_plies=args.adjudicate_win_moves * 2,
            adjudicate_draw_score=args.adjudicate_draw_score,
            adjudicate_draw_min_move=args.adjudicate_draw_min_move,
            adjudicate_draw_plies=args.adjudicate_draw_moves * 2,
            pin_pcores=args.pin_pcores,
        )
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
