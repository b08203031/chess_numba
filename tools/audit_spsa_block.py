#!/usr/bin/env python3
"""Empirical sensitivity, coverage, variance-share, and bound-headroom auditor for HCE SPSA blocks.

Uses live ``SearchContext.eval_weights`` via ``_evaluate_position_jit`` without
importing ``search.py`` (zero search recompile; fast warm JIT load).

Default dataset (~1,600 deduplicated legal positions, deterministic):
  * ``openings``       — up to 600 evenly sampled FENs from ``data/openings.epd``
  * ``blindspot_sf11`` — all unique FENs from ``data/epd/blindspot_sf11.epd``
  * ``fortresses``     — all valid unique FENs from ``data/epd/fortresses.epd``
  * ``endgame_passed`` — up to 400 passed-pawn/endgame FENs (LCT2 + STS v6)
  * ``sts_diverse``    — up to 400 remaining evenly sampled STS v6 FENs
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import chess
import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chess_engine.classical.engine_types import create_default_search_context  # noqa: E402
from chess_engine.classical.evaluation import _evaluate_position_jit  # noqa: E402
from chess_engine.classical.fen_parser import parse_fen  # noqa: E402
from diagnostics.epd_loader import (  # noqa: E402
    DATA_DIR,
    EPD_DIR,
    load_endgame_passed_pawns,
    load_epd_file,
)
from tune_eval_match.eval_weights import EVAL_PARAM_INDEX, default_eval_weights  # noqa: E402
from tune_eval_match.param_config import BLOCKS, get_spec  # noqa: E402

BOMB_STD1_THRESHOLD_CP = 1.5
DEAD_STDC_THRESHOLD_CP = 0.5
VAR_SHARE_ALERT_PCT = 30.0
TIGHT_HEADROOM_RATIO = 2.0


@njit(cache=False, boundscheck=False)
def _eval_batch_jit(
    piece_bbs_arr: np.ndarray,
    occ_bbs_arr: np.ndarray,
    gs_arr: np.ndarray,
    lazy: bool,
    ctx: Any,
    out_scores: np.ndarray,
) -> None:
    """Evaluate a pre-parsed batch of positions against live ``ctx.eval_weights``."""
    n = piece_bbs_arr.shape[0]
    for i in range(n):
        out_scores[i] = _evaluate_position_jit(
            piece_bbs_arr[i],
            occ_bbs_arr[i],
            gs_arr[i],
            lazy,
            ctx,
        )[0]


def _invalidate_eval_caches(ctx: Any) -> None:
    ctx.material_table["key"][:] = np.uint64(0xFFFFFFFFFFFFFFFF)
    if hasattr(ctx, "pawn_table_keys"):
        ctx.pawn_table_keys.fill(np.uint64(0xFFFFFFFFFFFFFFFF))
    if hasattr(ctx, "pawn_table_w_king_sq"):
        ctx.pawn_table_w_king_sq.fill(-1)
    if hasattr(ctx, "pawn_table_b_king_sq"):
        ctx.pawn_table_b_king_sq.fill(-1)


def _sample_indices(total: int, count: int, seed: int) -> list[int]:
    if count <= 0 or total <= 0:
        return []
    if total <= count:
        return list(range(total))
    rng = random.Random(seed)
    return sorted(rng.sample(range(total), count))


def _phase_bucket(board: chess.Board) -> tuple[str, int]:
    """Classify board into MG / MID / EG using non-pawn, non-king piece count."""
    non_pawn = 0
    for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        non_pawn += len(board.pieces(pt, chess.WHITE)) + len(board.pieces(pt, chess.BLACK))
    if non_pawn >= 11:
        return "MG", non_pawn
    if non_pawn <= 6:
        return "EG", non_pawn
    return "MID", non_pawn


def _dedup_key(fen: str) -> str:
    return " ".join(fen.split()[:4])


def load_audit_dataset(
    *,
    target_total: int = 1600,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build a diverse, deduplicated, legal FEN dataset across openings/tactics/endgames."""
    seen: set[str] = set()
    items: list[dict[str, Any]] = []

    def _try_add(fen: str, source: str) -> bool:
        try:
            board = chess.Board(fen)
        except ValueError:
            return False
        if not board.is_valid():
            return False
        key = _dedup_key(board.fen())
        if key in seen:
            return False
        seen.add(key)
        bucket, non_pawn = _phase_bucket(board)
        items.append(
            {
                "fen": board.fen(),
                "source": source,
                "phase_bucket": bucket,
                "non_pawn_pieces": non_pawn,
            }
        )
        return True

    # Proportional quotas anchored at 1,600 (keeps all blindspot_sf11 & fortresses when >= 600)
    scale = max(0.1, float(target_total) / 1600.0)
    q_openings = max(1, int(round(600 * scale)))
    q_endgame = max(1, int(round(400 * scale)))
    q_sts = max(1, int(round(400 * scale)))

    # 1. All blindspot_sf11 positions (highest priority real-loss diagnostics)
    bs_path = EPD_DIR / "blindspot_sf11.epd"
    if bs_path.exists():
        for pos in load_epd_file(bs_path, category="blindspot_sf11"):
            _try_add(pos.fen, "blindspot_sf11")

    # 2. All fortresses (conversion / endgame resistance)
    fort_path = EPD_DIR / "fortresses.epd"
    if fort_path.exists():
        for pos in load_epd_file(fort_path, category="fortresses"):
            _try_add(pos.fen, "fortresses")

    # 3. Openings / middlegames from data/openings.epd
    open_path = DATA_DIR / "openings.epd"
    if open_path.exists():
        raw_lines = [ln.strip() for ln in open_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        for idx in _sample_indices(len(raw_lines), q_openings + 50, seed):
            if sum(1 for x in items if x["source"] == "openings") >= q_openings:
                break
            toks = raw_lines[idx].split()
            if len(toks) >= 4:
                fen = " ".join(toks[:6]) if len(toks) >= 6 and toks[4].isdigit() and toks[5].isdigit() else " ".join(toks[:4]) + " 0 1"
                _try_add(fen, "openings")

    # 4. Passed-pawn & endgame suite (LCT2 + STS v6 advancement/passed-pawn themes)
    eg_candidates = load_endgame_passed_pawns(limit=None)
    eg_indices = _sample_indices(len(eg_candidates), len(eg_candidates), seed + 1)
    # Prefer non-fortress additions (fortresses already added above)
    rng = random.Random(seed + 1)
    eg_shuffled = list(eg_candidates)
    rng.shuffle(eg_shuffled)
    for pos in eg_shuffled:
        if sum(1 for x in items if x["source"] == "endgame_passed") >= q_endgame:
            break
        _try_add(pos.fen, "endgame_passed")
    del eg_indices

    # 5. Diverse STS v6 positions (open files, outposts, king activity, simplifications, etc.)
    sts_path = DATA_DIR / "sts" / "STS1-STS15_LAN_v6.epd"
    if sts_path.exists():
        sts_all = load_epd_file(sts_path, category="sts_diverse")
        rng_sts = random.Random(seed + 2)
        rng_sts.shuffle(sts_all)
        for pos in sts_all:
            if sum(1 for x in items if x["source"] == "sts_diverse") >= q_sts:
                break
            _try_add(pos.fen, "sts_diverse")

    # 6. Top up from openings if total fell short of target_total
    if len(items) < target_total and open_path.exists():
        raw_lines = [ln.strip() for ln in open_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        order = list(range(len(raw_lines)))
        random.Random(seed + 3).shuffle(order)
        for idx in order:
            if len(items) >= target_total:
                break
            toks = raw_lines[idx].split()
            if len(toks) >= 4:
                fen = " ".join(toks[:6]) if len(toks) >= 6 and toks[4].isdigit() and toks[5].isdigit() else " ".join(toks[:4]) + " 0 1"
                _try_add(fen, "openings")

    return items[:target_total] if len(items) > target_total else items


def _prepare_arrays(dataset: Sequence[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(dataset)
    pb_arr = np.empty((n, 12), dtype=np.uint64)
    ob_arr = np.empty((n, 3), dtype=np.uint64)
    gs_arr = np.empty((n, 18), dtype=np.uint64)
    mg_mask = np.zeros(n, dtype=np.bool_)
    eg_mask = np.zeros(n, dtype=np.bool_)
    for i, item in enumerate(dataset):
        pb, ob, gs = parse_fen(item["fen"])
        pb_arr[i] = pb
        ob_arr[i] = ob
        gs_arr[i] = gs
        if item["phase_bucket"] == "MG":
            mg_mask[i] = True
        elif item["phase_bucket"] == "EG":
            eg_mask[i] = True
    return pb_arr, ob_arr, gs_arr, mg_mask, eg_mask


def audit_block(
    block_name: str,
    *,
    ctx: Any,
    base_weights: np.ndarray,
    base_scores: np.ndarray,
    pb_arr: np.ndarray,
    ob_arr: np.ndarray,
    gs_arr: np.ndarray,
    mg_mask: np.ndarray,
    eg_mask: np.ndarray,
    lazy: bool = False,
) -> dict[str, Any]:
    """Audit every parameter in ``BLOCKS[block_name]`` using live ``ctx.eval_weights``."""
    bkey = block_name.strip().lower()
    if bkey not in BLOCKS:
        raise ValueError(f"Unknown block {block_name!r}; choose from {sorted(BLOCKS)}")

    n = pb_arr.shape[0]
    buf_a = np.empty(n, dtype=np.int32)
    buf_b = np.empty(n, dtype=np.int32)
    base_f = base_scores.astype(np.float64)

    def _eval_with_slot(slot: int, value: int) -> np.ndarray:
        if value == int(base_weights[slot]):
            return base_f
        ctx.eval_weights[:] = base_weights
        ctx.eval_weights[slot] = np.int32(value)
        _invalidate_eval_caches(ctx)
        out = buf_a if value >= int(base_weights[slot]) else buf_b
        _eval_batch_jit(pb_arr, ob_arr, gs_arr, lazy, ctx, out)
        return out.astype(np.float64, copy=True)

    rows: list[dict[str, Any]] = []
    for pname in BLOCKS[bkey]:
        spec = get_spec(pname, block=bkey)
        slot = int(EVAL_PARAM_INDEX[pname])
        cur = int(base_weights[slot])
        lo = int(round(spec.minimum))
        hi = int(round(spec.maximum))
        c_end = float(spec.step)

        headroom_lo = cur - lo
        headroom_hi = hi - cur
        ratio_lo = headroom_lo / c_end if c_end > 0 else float("inf")
        ratio_hi = headroom_hi / c_end if c_end > 0 else float("inf")
        min_ratio = min(ratio_lo, ratio_hi)

        # Clipped ±c_end pair matching spsa_match.py quantization & bounds
        c_lo = max(lo, int(round(cur - c_end)))
        c_hi = min(hi, int(round(cur + c_end)))
        e_clo = _eval_with_slot(slot, c_lo)
        e_chi = _eval_with_slot(slot, c_hi)
        diff_c = e_chi - e_clo
        abs_diff_c = np.abs(diff_c)
        half_c = 0.5 * diff_c

        coverage_pct = 100.0 * float(np.mean(abs_diff_c > 0.0))
        cov_mg_pct = 100.0 * float(np.mean(abs_diff_c[mg_mask] > 0.0)) if np.any(mg_mask) else 0.0
        cov_eg_pct = 100.0 * float(np.mean(abs_diff_c[eg_mask] > 0.0)) if np.any(eg_mask) else 0.0

        std_c = float(np.sqrt(np.mean(half_c * half_c)))
        std_c_mg = float(np.sqrt(np.mean(half_c[mg_mask] ** 2))) if np.any(mg_mask) else 0.0
        std_c_eg = float(np.sqrt(np.mean(half_c[eg_mask] ** 2))) if np.any(eg_mask) else 0.0
        p95_c = float(np.percentile(np.abs(half_c), 95))
        max_c = float(np.max(np.abs(half_c)))
        asym_clipped = (c_hi - c_lo) < (2 * int(round(c_end)))
        span_c = float(max(1, c_hi - c_lo))
        std_c_full_span = std_c * (2.0 * c_end / span_c) if asym_clipped else std_c

        # ±1 integer step (centered in interior, one-sided when pinned at a bound)
        lo1 = max(lo, cur - 1)
        hi1 = min(hi, cur + 1)
        if hi1 > lo1:
            e_lo1 = _eval_with_slot(slot, lo1)
            e_hi1 = _eval_with_slot(slot, hi1)
            diff_1 = e_hi1 - e_lo1
            step_1 = diff_1 / float(hi1 - lo1)
            std_1 = float(np.sqrt(np.mean(step_1 * step_1)))
            std_1_mg = float(np.sqrt(np.mean(step_1[mg_mask] ** 2))) if np.any(mg_mask) else 0.0
            std_1_eg = float(np.sqrt(np.mean(step_1[eg_mask] ** 2))) if np.any(eg_mask) else 0.0
            p95_1 = float(np.percentile(np.abs(step_1), 95))
            max_1 = float(np.max(np.abs(step_1)))
            cov_1_pct = 100.0 * float(np.mean(np.abs(diff_1) > 0.0))
        else:
            std_1 = std_1_mg = std_1_eg = p95_1 = max_1 = cov_1_pct = 0.0

        flags: list[str] = []
        if std_1 >= BOMB_STD1_THRESHOLD_CP:
            flags.append("BOMB")
        if std_c < DEAD_STDC_THRESHOLD_CP:
            flags.append("DEAD")
        if min(headroom_lo, headroom_hi) == 0:
            flags.append("PINNED")
        elif min_ratio < TIGHT_HEADROOM_RATIO:
            flags.append("TIGHT")
        if asym_clipped and "PINNED" not in flags:
            flags.append("ASYM_CLIP")

        rows.append(
            {
                "name": pname,
                "slot": slot,
                "cur": cur,
                "min": lo,
                "max": hi,
                "c_end": c_end,
                "c_lo": c_lo,
                "c_hi": c_hi,
                "asym_clipped": bool(asym_clipped),
                "headroom_lo": headroom_lo,
                "headroom_hi": headroom_hi,
                "ratio_lo": round(ratio_lo, 2),
                "ratio_hi": round(ratio_hi, 2),
                "min_headroom_ratio": round(min_ratio, 2),
                "coverage_pct": round(coverage_pct, 2),
                "coverage_mg_pct": round(cov_mg_pct, 2),
                "coverage_eg_pct": round(cov_eg_pct, 2),
                "coverage_1_pct": round(cov_1_pct, 2),
                "std_1": round(std_1, 4),
                "std_1_mg": round(std_1_mg, 4),
                "std_1_eg": round(std_1_eg, 4),
                "p95_1": round(p95_1, 3),
                "max_1": round(max_1, 3),
                "std_c": round(std_c, 4),
                "std_c_full_span": round(std_c_full_span, 4),
                "std_c_mg": round(std_c_mg, 4),
                "std_c_eg": round(std_c_eg, 4),
                "p95_c": round(p95_c, 3),
                "max_c": round(max_c, 3),
                "flags": flags,
            }
        )

    # Restore baseline weights cleanly
    ctx.eval_weights[:] = base_weights
    _invalidate_eval_caches(ctx)

    total_var = sum(r["std_c"] ** 2 for r in rows)
    total_rms = math.sqrt(total_var)
    active_stds = [r["std_c"] for r in rows if r["std_c"] >= DEAD_STDC_THRESHOLD_CP]
    median_active_std_c = float(np.median(active_stds)) if active_stds else float(np.median([r["std_c"] for r in rows]))
    target_std_c = median_active_std_c if median_active_std_c > 0 else 1.0

    for r in rows:
        vs = 100.0 * (r["std_c"] ** 2) / total_var if total_var > 0 else 0.0
        r["var_share_pct"] = round(vs, 2)
        if vs > VAR_SHARE_ALERT_PCT and "HIGH_VAR" not in r["flags"]:
            r["flags"].append("HIGH_VAR")
        # Suggested balanced integer c_end aiming toward median active std(±c_end)
        if r["std_1"] >= BOMB_STD1_THRESHOLD_CP:
            r["suggested_c_end"] = None
            r["suggestion"] = "DROP_OR_REPARAM (std(±1) >= 1.5 cp bomb)"
        elif r["std_1"] <= 1e-6:
            r["suggested_c_end"] = int(round(r["c_end"]))
            r["suggestion"] = "ZERO_SLOPE (check coverage / drop)"
        else:
            raw_c = target_std_c / r["std_1"]
            # Cap so balanced share stays well under 30%
            max_share_std = math.sqrt(0.20 * total_var) if total_var > 0 else target_std_c
            capped_c = min(raw_c, max_share_std / r["std_1"])
            sug = max(1, int(round(capped_c)))
            r["suggested_c_end"] = sug
            if r["var_share_pct"] > VAR_SHARE_ALERT_PCT:
                r["suggestion"] = f"SHRINK c_end {r['c_end']:.0f}->{sug}"
            elif r["std_c"] < DEAD_STDC_THRESHOLD_CP:
                r["suggestion"] = f"DEAD (<0.5 cp); raise c_end->{sug} or DROP"
            elif r["min_headroom_ratio"] < TIGHT_HEADROOM_RATIO:
                r["suggestion"] = f"WIDEN_BOUNDS (headroom {r['min_headroom_ratio']:.1f}x c_end)"
            else:
                r["suggestion"] = "OK"

    rows.sort(key=lambda r: r["var_share_pct"], reverse=True)
    top_row = rows[0] if rows else None
    return {
        "block": bkey,
        "dim": len(rows),
        "total_rms_cp": round(total_rms, 4),
        "median_std_c_cp": round(float(np.median([r["std_c"] for r in rows])), 4) if rows else 0.0,
        "median_active_std_c_cp": round(median_active_std_c, 4),
        "median_coverage_pct": round(float(np.median([r["coverage_pct"] for r in rows])), 2) if rows else 0.0,
        "max_var_share_pct": top_row["var_share_pct"] if top_row else 0.0,
        "max_var_param": top_row["name"] if top_row else None,
        "bomb_params": [r["name"] for r in rows if "BOMB" in r["flags"]],
        "dead_params": [r["name"] for r in rows if "DEAD" in r["flags"]],
        "high_var_params": [r["name"] for r in rows if "HIGH_VAR" in r["flags"]],
        "tight_bound_params": [r["name"] for r in rows if ("TIGHT" in r["flags"] or "PINNED" in r["flags"])],
        "params": rows,
    }


def format_audit_text(report: dict[str, Any]) -> str:
    ds = report["dataset"]
    lines = [
        "=== SPSA Block Pre-Flight Sensitivity Audit ===",
        f"Positions  : {ds['count']} unique legal FENs (seed={ds['seed']}, lazy={ds['lazy']}, eval_time={report['eval_elapsed_s']:.2f}s)",
        f"Sources    : {ds['by_source']}",
        f"Phases     : {ds['by_phase']}  (MG: non_pawn>=11, MID: 7..10, EG: <=6)",
        "",
        "--- Block Comparison Summary ---",
        f"{'block':22s} {'D':>3s} {'totRMS':>7s} {'medStdC':>8s} {'medCov%':>8s} {'maxVar%':>8s} {'bombs':>5s} {'dead':>5s} {'tight':>5s} {'top_axis'}",
    ]
    for blk in report["blocks"]:
        lines.append(
            f"{blk['block']:22s} {blk['dim']:3d} {blk['total_rms_cp']:7.2f} {blk['median_std_c_cp']:8.2f} "
            f"{blk['median_coverage_pct']:7.1f}% {blk['max_var_share_pct']:7.1f}% "
            f"{len(blk['bomb_params']):5d} {len(blk['dead_params']):5d} {len(blk['tight_bound_params']):5d} {blk['max_var_param']}"
        )

    for blk in report["blocks"]:
        lines += [
            "",
            f"=== Block: {blk['block']} (D={blk['dim']}, total_RMS={blk['total_rms_cp']:.2f} cp) ===",
            (
                f"{'param':30s} {'cur':>6s} {'[min,max]':>13s} {'c':>4s} {'cov%':>6s} "
                f"{'std±1':>6s} {'std±c':>6s} {'var%':>6s} {'hrLo':>5s} {'hrHi':>5s} {'flags':>16s}"
            ),
        ]
        for r in blk["params"]:
            rng_s = f"[{r['min']},{r['max']}]"
            flags_s = ",".join(r["flags"]) if r["flags"] else "OK"
            lines.append(
                f"{r['name']:30s} {r['cur']:6d} {rng_s:>13s} {r['c_end']:4.0f} {r['coverage_pct']:5.1f}% "
                f"{r['std_1']:6.2f} {r['std_c']:6.2f} {r['var_share_pct']:5.1f}% "
                f"{r['ratio_lo']:5.1f} {r['ratio_hi']:5.1f} {flags_s:>16s}"
            )
    return "\n".join(lines)


def format_audit_markdown(report: dict[str, Any]) -> str:
    ds = report["dataset"]
    lines = [
        "# SPSA Block Pre-Flight Sensitivity Audit",
        "",
        f"- **Dataset**: {ds['count']} unique legal FENs (`seed={ds['seed']}`, `lazy={ds['lazy']}`, `elapsed={report['eval_elapsed_s']:.2f}s`)",
        f"- **Sources**: `{ds['by_source']}`",
        f"- **Phases**: `{ds['by_phase']}` (`MG`: non-pawn >= 11, `MID`: 7..10, `EG`: <= 6)",
        "",
        "## Block Comparison Summary",
        "",
        "| Block | D | Total RMS (cp) | Median std(±c) | Median Cov% | Max Var% | Bombs | Dead | Tight/Pinned | Top Variance Axis |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for blk in report["blocks"]:
        lines.append(
            f"| `{blk['block']}` | {blk['dim']} | {blk['total_rms_cp']:.2f} | {blk['median_std_c_cp']:.2f} | "
            f"{blk['median_coverage_pct']:.1f}% | {blk['max_var_share_pct']:.1f}% | "
            f"{len(blk['bomb_params'])} | {len(blk['dead_params'])} | {len(blk['tight_bound_params'])} | `{blk['max_var_param']}` |"
        )
    for blk in report["blocks"]:
        lines += [
            "",
            f"## `{blk['block']}` (D={blk['dim']}, total RMS={blk['total_rms_cp']:.2f} cp)",
            "",
            "| Param | cur | [min, max] | c_end | Cov% | MG/EG Cov% | std(±1) | std(±c) | Var% | Headroom (lo/hi × c) | Flags | Suggestion |",
            "| :--- | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :--- | :--- |",
        ]
        for r in blk["params"]:
            flags_s = ", ".join(r["flags"]) if r["flags"] else "OK"
            lines.append(
                f"| `{r['name']}` | {r['cur']} | `[{r['min']}, {r['max']}]` | {r['c_end']:.0f} | "
                f"{r['coverage_pct']:.1f}% | {r['coverage_mg_pct']:.0f}/{r['coverage_eg_pct']:.0f}% | "
                f"{r['std_1']:.2f} | {r['std_c']:.2f} | {r['var_share_pct']:.1f}% | "
                f"{r['ratio_lo']:.1f} / {r['ratio_hi']:.1f} | `{flags_s}` | {r['suggestion']} |"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--blocks",
        nargs="+",
        default=["endgame_passed_clean", "threats_core_v1", "ks_danger_v2"],
        help="Block name(s) from tune_eval_match.param_config.BLOCKS",
    )
    ap.add_argument("--limit", type=int, default=1600, help="Target number of deduplicated FENs")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed")
    ap.add_argument("--lazy", action="store_true", help="Enable lazy eval cutoff during audit")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--out-md", type=Path, default=None, help="Optional Markdown output path")
    args = ap.parse_args(list(argv) if argv is not None else None)

    t0 = time.perf_counter()
    dataset = load_audit_dataset(target_total=args.limit, seed=args.seed)
    pb_arr, ob_arr, gs_arr, mg_mask, eg_mask = _prepare_arrays(dataset)

    ctx = create_default_search_context(tt_mb=1)
    base_weights = default_eval_weights().copy()
    ctx.eval_weights[:] = base_weights
    _invalidate_eval_caches(ctx)
    base_scores = np.empty(len(dataset), dtype=np.int32)
    _eval_batch_jit(pb_arr, ob_arr, gs_arr, bool(args.lazy), ctx, base_scores)

    t_eval_start = time.perf_counter()
    block_reports = [
        audit_block(
            bname,
            ctx=ctx,
            base_weights=base_weights,
            base_scores=base_scores,
            pb_arr=pb_arr,
            ob_arr=ob_arr,
            gs_arr=gs_arr,
            mg_mask=mg_mask,
            eg_mask=eg_mask,
            lazy=bool(args.lazy),
        )
        for bname in args.blocks
    ]
    eval_elapsed_s = time.perf_counter() - t_eval_start

    by_source = dict(Counter(x["source"] for x in dataset))
    by_phase = dict(Counter(x["phase_bucket"] for x in dataset))
    report = {
        "dataset": {
            "count": len(dataset),
            "seed": args.seed,
            "lazy": bool(args.lazy),
            "by_source": by_source,
            "by_phase": by_phase,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
        "eval_elapsed_s": round(eval_elapsed_s, 3),
        "blocks": block_reports,
    }

    print(format_audit_text(report), flush=True)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(format_audit_markdown(report) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
