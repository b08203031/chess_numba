#!/usr/bin/env python3
"""Drop-in C++-accelerated Async HCE SPSA runner compatible with chess_numba.

Uses `chess_cpp match-worker` subprocess pools (zero Numba JIT, zero GIL)
while importing parameter specs/optimizer from chess_numba and writing the
exact same `spsa_state.json` and `spsa_log.jsonl` schema for
`tools/analyze_spsa_log.py`.

Supports both fixed-nodes (`--nodes N`) and fixed-movetime (`--movetime-ms MS`)
per move.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import List, Optional

CPP_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from cpp_match_backend import (  # noqa: E402
    DEFAULT_ADJUDICATION,
    CppWorkerPool,
    format_overrides,
    resolve_cpp_exe,
)


def _resolve_repo(repo_arg: Optional[str]) -> Path:
    if repo_arg:
        p = Path(repo_arg).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"chess_numba repo not found: {p}")
        return p
    for cand in (
        CPP_ROOT.parent,
        CPP_ROOT.parent / "chess_numba" / "chess_numba",
        CPP_ROOT.parent / "chess_numba",
    ):
        if (cand / "tune_eval_match" / "spsa_match.py").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate chess_numba repo automatically; pass --repo <path>."
    )


def _load_openings_fallback(repo: Path, path: Optional[Path], limit: int) -> List[str]:
    if path is None or not path.exists():
        for cand in (
            CPP_ROOT / "data" / "openings.epd",
            repo / "data" / "openings.epd",
            repo / "data" / "hist_diag_openings_500.epd",
            repo / "data" / "hist_diag_puzzles_500.epd",
        ):
            if cand.exists():
                path = cand
                break
    if path is None or not path.exists():
        return [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",
        ][: max(1, limit) if limit > 0 else 5]

    fens: List[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 4:
            fen = " ".join(parts[:4])
            if len(parts) >= 6 and parts[4].isdigit():
                fen = " ".join(parts[:6])
            fens.append(fen)
        if limit > 0 and len(fens) >= limit:
            break
    return fens or ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="C++-accelerated Async HCE SPSA tuner")
    ap.add_argument("--repo", default="", help="Path to chess_numba repo (auto-detected)")
    ap.add_argument("--exe", default="", help="Path to chess_cpp binary (auto-detected)")
    ap.add_argument("--block", default="hce_pieces")
    ap.add_argument("--params", default="", help="Comma-separated custom parameter list")
    ap.add_argument("--list-blocks", action="store_true")
    ap.add_argument("--iters", type=int, default=20000, help="Pairs to run in this invocation")
    ap.add_argument("--schedule-iterations", type=int, default=0, help="Total schedule pairs (default=--iters)")
    ap.add_argument("--nodes", type=int, default=100000, help="Fixed nodes per move (0 to disable)")
    ap.add_argument("--movetime-ms", type=int, default=0, help="Fixed movetime ms per move (0 to disable)")
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("-c", "--concurrency", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--tt-mb", type=int, default=16)
    ap.add_argument("--threads", type=int, default=1, help="Lazy SMP threads per engine instance")
    ap.add_argument("--r-scale", type=float, default=1.5)
    ap.add_argument("--spsa-a-ratio", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=0.602)
    ap.add_argument("--gamma", type=float, default=0.101)
    ap.add_argument("--seed", type=int, default=401)
    ap.add_argument("--opening-seed", type=int, default=20261224)
    ap.add_argument("--openings", default="")
    ap.add_argument("--openings-limit", type=int, default=0)
    ap.add_argument("--adjudicate", action="store_true", default=True)
    ap.add_argument("--no-adjudicate", dest="adjudicate", action="store_false")
    ap.add_argument("--checkpoint-every", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--state", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--resume", nargs="?", const="__USE_STATE__", default="")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    repo = _resolve_repo(args.repo or None)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from tune_eval_match.eval_weights import EVAL_PARAM_INDEX  # noqa: E402
    from tune_eval_match.param_config import (  # noqa: E402
        BLOCKS,
        default_params,
        param_names,
        quantize_params,
        select_custom_params,
        set_active_block,
    )
    from tune_eval_match.spsa_match import (  # noqa: E402
        ASYNC_OPENING_SHUFFLE_SEED,
        ASYNC_SPSA_UPDATE_MODE,
        HCEAsyncSPSAOptimizer,
        _append_jsonl,
        _restore_rng,
        _rng_state_to_json,
        load_checkpoint,
        save_json,
    )

    if args.list_blocks:
        for bname, spec_map in BLOCKS.items():
            set_active_block(bname)
            live = default_params()
            print(f"\n[{bname}] ({len(spec_map)} params)")
            for pname, (_, lo, hi, c, r) in spec_map.items():
                print(f"  {pname:32s} cur={int(live[pname]):6d}  bounds=[{lo:g}, {hi:g}]  c={c:g}  r_end={r:g}")
        print(f"\nTotal runtime-wired eval params in EVAL_PARAM_INDEX: {len(EVAL_PARAM_INDEX)}")
        return 0

    exe_path = resolve_cpp_exe(args.exe or None)

    if args.params.strip():
        block_name = select_custom_params(args.params.split(","))
    else:
        block_name = set_active_block(args.block)
    names = param_names()

    if args.smoke:
        args.iters = 4
        if not args.schedule_iterations:
            args.schedule_iterations = 8
        if args.movetime_ms <= 0:
            args.nodes = 800
        args.concurrency = max(1, min(int(args.concurrency), 2))
        args.tt_mb = min(int(args.tt_mb), 2)
        args.checkpoint_every = 1
        args.log_every = 1

    if args.nodes <= 0 and args.movetime_ms <= 0:
        raise ValueError("Specify --nodes > 0 and/or --movetime-ms > 0")

    args.concurrency = max(1, int(args.concurrency))
    args.tt_mb = max(1, int(args.tt_mb))
    args.threads = max(1, int(args.threads))

    out_dir = Path(args.out_dir) if args.out_dir else (CPP_ROOT / "spsa_runs" / f"async_spsa_eval_{block_name}")
    if not out_dir.is_absolute():
        out_dir = CPP_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    resume_arg = str(args.resume or "").strip()
    is_resume = bool(resume_arg)
    if resume_arg and resume_arg != "__USE_STATE__":
        state_path = Path(resume_arg)
    elif args.state:
        state_path = Path(args.state)
    else:
        state_path = out_dir / "spsa_state.json"
    if not state_path.is_absolute():
        state_path = CPP_ROOT / state_path

    log_path = Path(args.log) if args.log else None
    if is_resume and log_path is None and state_path.exists():
        try:
            saved_log = load_checkpoint(state_path).get("log")
            if saved_log:
                log_path = Path(saved_log)
        except (OSError, ValueError, TypeError):
            log_path = None
    if log_path is None:
        log_path = out_dir / "spsa_log.jsonl"
    elif not log_path.is_absolute():
        log_path = CPP_ROOT / log_path

    schedule_pairs = int(args.schedule_iterations) if args.schedule_iterations else None
    if is_resume and schedule_pairs is None:
        if not state_path.exists():
            raise FileNotFoundError(f"--resume requires an existing state file: {state_path}")
        schedule_pairs = int(load_checkpoint(state_path)["schedule_total_pairs"])
    if schedule_pairs is None:
        schedule_pairs = int(args.iters) if int(args.iters) > 0 else 20000

    rng = random.Random(int(args.seed))
    optimizer = HCEAsyncSPSAOptimizer(
        names,
        default_params(),
        total_pairs=schedule_pairs,
        A_ratio=float(args.spsa_a_ratio),
        alpha=float(args.alpha),
        gamma=float(args.gamma),
        r_scale=float(args.r_scale),
        rng=rng,
    )

    if is_resume:
        if not state_path.exists():
            raise FileNotFoundError(f"--resume requires an existing state file: {state_path}")
        ck = load_checkpoint(state_path)
        if not bool(ck.get("async_spsa", False)):
            raise ValueError("checkpoint is batch-mode (not async_spsa)")
        if ck.get("spsa_update_mode") != ASYNC_SPSA_UPDATE_MODE:
            raise ValueError("checkpoint spsa_update_mode differs")
        if tuple(ck.get("params", ())) != tuple(names):
            raise ValueError("checkpoint parameter list differs")
        if ck.get("block") != block_name:
            raise ValueError(f"checkpoint block={ck.get('block')!r} differs from {block_name!r}")
        if int(ck.get("schedule_total_pairs", 0)) != int(schedule_pairs):
            raise ValueError("checkpoint schedule_total_pairs differs")
        if not math.isclose(float(ck.get("A_ratio", float("nan"))), float(args.spsa_a_ratio), abs_tol=1e-12):
            raise ValueError("checkpoint A_ratio differs")
        if not math.isclose(float(ck.get("r_scale", float("nan"))), float(args.r_scale), abs_tol=1e-12):
            raise ValueError("checkpoint r_scale differs")
        for n in names:
            optimizer.theta[n] = float(ck["theta"][n])
        optimizer.current_params = quantize_params(optimizer.theta)
        optimizer.iteration = int(ck.get("iteration", 0))
        optimizer.spsa_iteration = int(ck.get("spsa_iteration", optimizer.iteration))
        _restore_rng(optimizer.rng, ck, int(args.seed), optimizer.iteration)
        print(
            f"[async-hce-spsa-cpp] resumed iter={optimizer.iteration}/{optimizer.total_pairs} "
            f"from {state_path}",
            flush=True,
        )

    openings_path = Path(args.openings) if args.openings else None
    openings = list(_load_openings_fallback(repo, openings_path, int(args.openings_limit)))
    openings_seed = int(args.opening_seed) if int(args.opening_seed) != 20261119 else ASYNC_OPENING_SHUFFLE_SEED
    random.Random(openings_seed).shuffle(openings)

    adjudicate = DEFAULT_ADJUDICATION if args.adjudicate else None
    pairs_to_run = max(0, int(args.iters))
    target_iterations = optimizer.iteration + pairs_to_run
    checkpoint_every = max(1, int(args.checkpoint_every))
    log_every = max(1, int(args.log_every))

    def _persist_all() -> None:
        save_json(
            state_path,
            {
                "async_spsa": True,
                "spsa_update_mode": ASYNC_SPSA_UPDATE_MODE,
                "spsa_schedule": "fishtest_classic",
                "iteration": int(optimizer.iteration),
                "spsa_iteration": int(optimizer.spsa_iteration),
                "schedule_total_pairs": int(optimizer.total_pairs),
                "block": str(block_name),
                "params": list(names),
                "theta": {n: float(v) for n, v in optimizer.theta.items()},
                "current_params": dict(optimizer.current_params),
                "nodes": int(args.nodes),
                "movetime_ms": int(args.movetime_ms),
                "concurrency": int(args.concurrency),
                "tt_mb": int(args.tt_mb),
                "threads": int(args.threads),
                "r_scale": float(optimizer.r_scale),
                "A_ratio": float(optimizer.A_ratio),
                "A": float(optimizer.A),
                "alpha": float(optimizer.alpha),
                "gamma": float(optimizer.gamma),
                "opening_seed": int(openings_seed),
                "log": str(log_path),
                "rng_state": _rng_state_to_json(optimizer.rng),
            },
        )
        save_json(
            out_dir / "latest_params.json",
            {
                "block": block_name,
                "async_spsa": True,
                "backend": "cpp_match_worker",
                "iter": int(optimizer.iteration),
                "spsa_iteration": int(optimizer.spsa_iteration),
                "theta": dict(optimizer.theta),
                "theta_int": dict(optimizer.current_params),
            },
        )

    with CppWorkerPool(
        concurrency=args.concurrency,
        tt_mb=args.tt_mb,
        threads=args.threads,
        exe_path=exe_path,
    ) as pool:
        if not args.no_verify and not pool.verify_live():
            print("ERROR: C++ EvalWeights live mutation check failed — abort.", flush=True)
            return 2

        _append_jsonl(
            log_path,
            {
                "event": "resume" if is_resume else "start",
                "timestamp": time.time(),
                "iteration": int(optimizer.iteration),
                "backend": "cpp_match_worker",
                "async_spsa": True,
                "profile": block_name,
                "block": block_name,
                "params": list(names),
                "games": 2,
                "nodes": int(args.nodes),
                "movetime_ms": int(args.movetime_ms),
                "concurrency": int(args.concurrency),
                "threads": int(args.threads),
                "r_scale": float(optimizer.r_scale),
                "spsa_update_mode": ASYNC_SPSA_UPDATE_MODE,
                "spsa_schedule": "fishtest_classic",
                "schedule_total_pairs": int(optimizer.total_pairs),
                "spsa_iteration": int(optimizer.spsa_iteration),
                "total_pairs": int(optimizer.total_pairs),
                "A_ratio": float(optimizer.A_ratio),
                "A": float(optimizer.A),
                "alpha": float(optimizer.alpha),
                "gamma": float(optimizer.gamma),
                "tt_mb": int(args.tt_mb),
                "opening_seed": int(openings_seed),
                "seed": int(args.seed),
                "state": str(state_path),
                "log": str(log_path),
                "current_params": dict(optimizer.current_params),
            },
        )
        tc_desc = f"nodes={args.nodes}" if args.movetime_ms <= 0 else (
            f"movetime={args.movetime_ms}ms" if args.nodes <= 0 else f"nodes={args.nodes},movetime={args.movetime_ms}ms"
        )
        print(
            f"[async-hce-spsa-cpp] exe={exe_path.name} block={block_name} ({len(names)} params) "
            f"pairs={pairs_to_run} schedule={optimizer.total_pairs} {tc_desc} "
            f"c={args.concurrency} thr={args.threads} tt={args.tt_mb}MB openings={len(openings)} "
            f"r_scale={optimizer.r_scale} adjudicate={bool(args.adjudicate)}",
            flush=True,
        )

        state_lock = threading.Lock()
        stop_event = threading.Event()
        base_spsa_iter = int(optimizer.spsa_iteration)
        dispatched = {"count": 0}
        completed = {"count": 0, "nodes": 0}
        errors: list = []
        recent_scores: list[float] = []
        start_time = time.time()

        def _worker_loop(worker_id: int) -> None:
            worker = pool.workers[worker_id]
            while not stop_event.is_set():
                with state_lock:
                    if stop_event.is_set() or dispatched["count"] >= pairs_to_run:
                        return
                    dispatched["count"] += 1
                    pair_idx = base_spsa_iter + dispatched["count"]
                    opening_idx = (pair_idx - 1) % len(openings)
                    opening = openings[opening_idx]
                    probe = optimizer.sample_pair_probe(k_pair=pair_idx)

                try:
                    ew_a = format_overrides(EVAL_PARAM_INDEX, probe["theta_minus"])
                    ew_b = format_overrides(EVAL_PARAM_INDEX, probe["theta_plus"])
                    pts_minus, pts_plus, g1_plies, g2_plies, pair_nodes, elapsed_pair = worker.play_pair(
                        opening,
                        ew_a=ew_a,
                        ew_b=ew_b,
                        nodes=int(args.nodes),
                        movetime_ms=int(args.movetime_ms),
                        max_plies=int(args.max_plies),
                        adjudicate=adjudicate,
                    )
                except Exception as exc:
                    stop_event.set()
                    tb = traceback.format_exc()
                    with state_lock:
                        errors.append((worker_id, pair_idx, exc, tb))
                    return

                penta_idx = min(4, max(0, int(round(pts_plus * 2.0))))
                penta = [1 if i == penta_idx else 0 for i in range(5)]
                match_meta = {
                    "games": 2,
                    "pairs": 1,
                    "score_a": float(pts_minus / 2.0),
                    "score_b": float(pts_plus / 2.0),
                    "pts_a": float(pts_minus),
                    "pts_b": float(pts_plus),
                    "penta": penta,
                    "opening_idx": int(opening_idx),
                    "worker_id": int(worker_id),
                    "elapsed_s": round(elapsed_pair, 4),
                    "nodes": int(pair_nodes),
                    "plies": [int(g1_plies), int(g2_plies)],
                }

                with state_lock:
                    step_record = optimizer.apply_pair_outcome(
                        probe, pts_plus, match_metadata=match_meta
                    )
                    _append_jsonl(
                        log_path,
                        {
                            "event": "iteration",
                            "timestamp": time.time(),
                            "backend": "cpp_match_worker",
                            "async_spsa": True,
                            "profile": block_name,
                            "block": block_name,
                            "params": list(names),
                            "games": 2,
                            "nodes": int(args.nodes),
                            "movetime_ms": int(args.movetime_ms),
                            "concurrency": int(args.concurrency),
                            **step_record,
                        },
                    )
                    completed["count"] += 1
                    completed["nodes"] += pair_nodes
                    done_now = completed["count"]
                    recent_scores.append(step_record["score_plus"])
                    if len(recent_scores) > 100:
                        del recent_scores[0]
                    if done_now % checkpoint_every == 0 or optimizer.iteration >= target_iterations:
                        _persist_all()
                    if done_now % log_every == 0 or done_now == pairs_to_run:
                        elapsed = max(1e-6, time.time() - start_time)
                        rate_ps = done_now / elapsed
                        agg_nps = completed["nodes"] / elapsed
                        eta_m = ((pairs_to_run - done_now) / rate_ps) / 60.0 if rate_ps > 0 else 0.0
                        mean_recent = sum(recent_scores) / len(recent_scores)
                        diffs = {
                            n: int(optimizer.current_params[n]) - int(optimizer.specs[n].default)
                            for n in names
                            if int(optimizer.current_params[n]) != int(optimizer.specs[n].default)
                        }
                        top_diffs = dict(
                            sorted(diffs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
                        )
                        print(
                            f"[async-hce-spsa-cpp] pair {optimizer.iteration}/{target_iterations} "
                            f"(schedule {optimizer.spsa_iteration}/{optimizer.total_pairs}) "
                            f"rate={rate_ps:.2f} p/s ({rate_ps * 2:.2f} g/s) "
                            f"nps={agg_nps:.0f} ETA={eta_m:.1f}m "
                            f"score+={step_record['score_plus']:.2f} "
                            f"recent100={mean_recent:.3f} top_deltas={top_diffs}",
                            flush=True,
                        )

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = [ex.submit(_worker_loop, wid) for wid in range(args.concurrency)]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
        except KeyboardInterrupt:
            stop_event.set()
            print("\n[async-hce-spsa-cpp] interrupted; saving checkpoint...", flush=True)
            raise
        finally:
            with state_lock:
                _persist_all()

        if errors:
            wid, pair_idx, exc, tb = errors[0]
            raise RuntimeError(
                f"async HCE SPSA C++ worker {wid} failed on pair {pair_idx}: {exc}\n{tb}"
            ) from exc

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
