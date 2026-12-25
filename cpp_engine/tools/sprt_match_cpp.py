#!/usr/bin/env python3
"""Fast C++-backed paired-opening SPRT / fixed-games matcher.

Supports fixed nodes (`--nodes N`) and fixed movetime (`--movetime-ms MS`) per
move, HCE eval weight JSONs (`--mode eval`), runtime search tune JSONs
(`--mode search`), and NNUE networks (`--mode nnue` or `--nnue-a` / `--nnue-b`).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, Optional

CPP_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from cpp_match_backend import (  # noqa: E402
    DEFAULT_ADJUDICATION,
    CppWorkerPool,
    format_overrides,
    resolve_cpp_exe,
    run_match_cpp,
)
from spsa_match_cpp import _load_openings_fallback, _resolve_repo  # noqa: E402


def _load_param_dict(path_str: str) -> Dict[str, float]:
    if not path_str:
        return {}
    obj = json.loads(Path(path_str).read_text(encoding="utf-8"))
    for key in ("theta_int", "best_theta_int", "current_params", "theta"):
        if isinstance(obj, dict) and isinstance(obj.get(key), dict):
            return {k: float(v) for k, v in obj[key].items()}
    if isinstance(obj, dict):
        return {k: float(v) for k, v in obj.items() if isinstance(v, (int, float))}
    raise ValueError(f"Unsupported param JSON structure in {path_str}")


def _parse_sprt(raw: str):
    if not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"--sprt must be ELO0,ELO1, got {raw!r}")
    e0, e1 = float(parts[0]), float(parts[1])
    if e1 <= e0:
        raise ValueError("--sprt requires ELO1 > ELO0")
    return (e0, e1)


def _resolve_nnue_arg(raw: Optional[str]) -> Optional[str]:
    """Resolve `--nnue-a` / `--nnue-b` to `'off'`, `'fallback'`, or an absolute path."""
    if raw is None:
        return None
    s = raw.strip()
    low = s.lower()
    if low in ("", "off", "none", "<empty>"):
        return "off"
    if low == "fallback":
        return "fallback"
    p = Path(s)
    if p.is_file():
        return str(p.resolve())
    cand = CPP_ROOT / p
    if cand.is_file():
        return str(cand.resolve())
    raise FileNotFoundError(f"NNUE weights file not found: {p}")


def _format_nnue_label(spec: Optional[str]) -> str:
    if spec is None or spec == "off":
        return "off"
    if spec == "fallback":
        return "fallback"
    return Path(spec).name


def main() -> int:
    ap = argparse.ArgumentParser(description="C++-accelerated SPRT / match runner")
    ap.add_argument("--repo", default="", help="Path to chess_numba repo (auto-detected)")
    ap.add_argument("--exe", default="", help="Path to chess_cpp binary (auto-detected)")
    ap.add_argument("--mode", choices=("eval", "search", "nnue"), default="eval")
    ap.add_argument("--base-json", default="", help="Baseline param JSON (empty = engine defaults)")
    ap.add_argument("--cand-json", default="", help="Candidate param JSON (empty = engine defaults)")
    ap.add_argument(
        "--nnue-a",
        default=None,
        help="Side A (baseline) NNUE spec: off, fallback, or path to .nnue file (default: HCE/off)",
    )
    ap.add_argument(
        "--nnue-b",
        default=None,
        help="Side B (candidate) NNUE spec: off, fallback, or path to .nnue file (default: HCE/off)",
    )
    ap.add_argument("--nodes", type=int, default=100000, help="Fixed nodes per move (0 to disable)")
    ap.add_argument("--movetime-ms", type=int, default=0, help="Fixed movetime ms per move (0 to disable)")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--batch-games", type=int, default=40)
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("-c", "--concurrency", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--tt-mb", type=int, default=16)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--openings", default="")
    ap.add_argument("--openings-limit", type=int, default=0)
    ap.add_argument("--opening-seed", type=int, default=20261224)
    ap.add_argument("--sprt", default="", help="Optional ELO0,ELO1 for early stopping")
    ap.add_argument("--sprt-alpha", type=float, default=0.05)
    ap.add_argument("--sprt-beta", type=float, default=0.05)
    ap.add_argument("--adjudicate", action="store_true", default=True)
    ap.add_argument("--no-adjudicate", dest="adjudicate", action="store_false")
    args = ap.parse_args()

    if args.nodes <= 0 and args.movetime_ms <= 0:
        raise ValueError("Specify --nodes > 0 and/or --movetime-ms > 0")

    nnue_a = _resolve_nnue_arg(args.nnue_a)
    nnue_b = _resolve_nnue_arg(args.nnue_b)

    repo = _resolve_repo(args.repo or None)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from tune_search.stats import (  # noqa: E402
        elo_estimate,
        merge_penta,
        sprt_bounds,
        sprt_decision,
        sprt_llr,
    )

    base_d = _load_param_dict(args.base_json)
    cand_d = _load_param_dict(args.cand_json)
    if args.mode == "nnue":
        if base_d or cand_d:
            raise ValueError(
                "--mode nnue does not accept --base-json/--cand-json; "
                "use --mode eval or --mode search to combine JSON overrides with --nnue-a/--nnue-b."
            )
        ew_a = "-"
        ew_b = "-"
        tune_a = "-"
        tune_b = "-"
    elif not base_d and not cand_d:
        ew_a = "-"
        ew_b = "-"
        tune_a = "-"
        tune_b = "-"
    elif args.mode == "eval":
        from tune_eval_match.eval_weights import EVAL_PARAM_INDEX  # noqa: E402

        ew_a = format_overrides(EVAL_PARAM_INDEX, base_d)
        ew_b = format_overrides(EVAL_PARAM_INDEX, cand_d)
        tune_a = "-"
        tune_b = "-"
    else:
        from tune_search.search_param_registry import get_spec  # noqa: E402

        search_map: Dict[str, int] = {}
        for k in set(base_d) | set(cand_d):
            spec = get_spec(k)
            if not spec.is_runtime or spec.runtime_index is None:
                raise ValueError(f"Search parameter {k!r} is compile-time, not runtime.")
            search_map[k] = int(spec.runtime_index)
        ew_a = "-"
        ew_b = "-"
        tune_a = format_overrides(search_map, base_d)
        tune_b = format_overrides(search_map, cand_d)

    openings_path = Path(args.openings) if args.openings else None
    openings = list(_load_openings_fallback(repo, openings_path, int(args.openings_limit)))
    random.Random(int(args.opening_seed)).shuffle(openings)

    sprt = _parse_sprt(args.sprt)
    exe_path = resolve_cpp_exe(args.exe or None)
    adj = DEFAULT_ADJUDICATION if args.adjudicate else None
    total_target = int(args.games)
    if total_target % 2:
        total_target += 1
    batch = max(2, int(args.batch_games))
    if batch % 2:
        batch += 1

    nnue_info = ""
    if nnue_a is not None or nnue_b is not None or args.mode == "nnue":
        nnue_info = f" nnue_a={_format_nnue_label(nnue_a)} nnue_b={_format_nnue_label(nnue_b)}"

    print(
        f"[sprt-cpp] exe={exe_path.name} mode={args.mode}{nnue_info} games<={total_target} "
        f"nodes={args.nodes} movetime={args.movetime_ms}ms c={args.concurrency} "
        f"thr={args.threads} tt={args.tt_mb}MB openings={len(openings)} sprt={sprt}",
        flush=True,
    )

    games_done = 0
    opening_offset = 0
    penta_parts = []
    total_nodes = 0
    total_time = 0.0

    with CppWorkerPool(
        concurrency=args.concurrency,
        tt_mb=args.tt_mb,
        threads=args.threads,
        exe_path=exe_path,
        nnue_a=nnue_a,
        nnue_b=nnue_b,
    ) as pool:
        while games_done < total_target:
            this_batch = min(batch, total_target - games_done)
            res = run_match_cpp(
                ew_a,
                ew_b,
                openings,
                this_batch,
                nodes=args.nodes,
                movetime_ms=args.movetime_ms,
                tune_a=tune_a,
                tune_b=tune_b,
                worker_pool=pool,
                concurrency=args.concurrency,
                opening_offset=opening_offset,
                max_plies=args.max_plies,
                adjudicate=adj,
                log_every=0,
            )
            opening_offset += res["pairs"]
            games_done += res["games"]
            total_nodes += res["total_nodes"]
            total_time += res["elapsed_s"]
            penta_parts.append(res["penta_b"])
            merged = merge_penta(penta_parts)
            est = elo_estimate(merged)
            msg = (
                f"  games={games_done}/{total_target}  score={est['score']:.3f}  "
                f"elo={est['elo']:+.1f}±{est['elo_err']:.1f}  penta={merged}  "
                f"rate={games_done / max(1e-6, total_time):.2f} g/s  "
                f"nps={total_nodes / max(1e-6, total_time):.0f}"
            )
            if sprt is not None:
                llr = sprt_llr(merged, sprt[0], sprt[1])
                lo_b, hi_b = sprt_bounds(args.sprt_alpha, args.sprt_beta)
                dec = sprt_decision(llr, args.sprt_alpha, args.sprt_beta)
                msg += f"  LLR={llr:+.2f} [{lo_b:.2f},{hi_b:.2f}] -> {dec}"
                print(msg, flush=True)
                if dec != "continue":
                    break
            else:
                print(msg, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
